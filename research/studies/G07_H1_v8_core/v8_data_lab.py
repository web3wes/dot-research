#!/usr/bin/env python3
"""`H1 v8` Core Stage 3.2A Disjoint Training Data Lab, `VS8` Selector, & `8` New `D-E125-2` Offline Eval Suites.

Strictly compliant with Director Entry 127 (`D-E127-2`, `D-E127-3`, `D-E127-5`, `D-E127-6`) & `§6.1-§6.2`:
1. **Hard Train-vs-Eval Disjointness (`D-E127-3`):**
   - `RealCorpusCatalogV8(allow_eval_corpora=False)` NEVER touches `musicnet/` during training, explicitly asserts
     `train_real_ids.isdisjoint(real_human_eval_ids)` (blocking `GuitarSet` player `05`, `URMP` `38..44`, and
     `MAESTRO` val/test stems), and emits a machine-verifiable `disjointness_receipt()`.
   - Training uses ONLY `GeneralUser-GS.sf2` + train `GuitarSet/URMP/MAESTRO` + `TRAIN_V6`/`V7_EXTRA` synths
     (`TimGM6mb`, `MusicNet`, `.vst3`, and `G01..G06` blocked at module top in `train_h1_v8_core.py`).
2. **Disjoint Synthesis Parameters Between Training Drills & Offline Eval Suites (`[M-S32A-3]`, `D-E127-6`):**
   - Slapback delays: Train `[55..155] U [235..295] U [400..450] ms` vs Eval `{180, 210, 320, 375} ms`.
   - Tube IMD saturator: Train asymmetric `tanh(x + 0.14*x^2)` vs Eval disjoint `arctan + cubic` soft-clip.
   - `M9_04` AM/FM modulation rates: Train `Track 1 [2.8..3.6] Hz, Track 2 [5.6..7.8] Hz` vs Eval exact `4.0 vs 6.7 Hz`.
   - `env_C_L` damper LPF: Train `1`-pole sweeping LPF (`5500 -> 650 Hz`, `15..55 ms` knee) + natural SF2 `rel_s`
     vs Eval `2`-pole Butterworth damper LPF (`4200 -> 480 Hz`, `25..45 ms` knee) on `TimGM6mb` patches.
   - Sub-`A0` (`MIDI 17..20`): Train `GeneralUser-GS` down-shifted + `v8_train_sub` synths vs Eval `TimGM6mb` + unseen val synths.
   - Zero `exp(-t/tau)` broadband kink shortcut in `env_C_L` training drills (`[A-S32A-2]`, `[Mu-S31-N1]`).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_STUDIES = _THIS_DIR.parent
_S31_DIR = _STUDIES / "G07_stage3_1_infra"
_V74_DIR = _STUDIES / "G06_H1_v74_pareto_reconcile"
_V73_DIR = _STUDIES / "G06_H1_v73_wet_dense_universal"
_V7_DIR = _STUDIES / "G06_H1_v7_real_stems_universal"
_V6_DIR = _STUDIES / "G06_H1_v6_universal_leap"
_V5_DIR = _STUDIES / "G06_H1_v5_offline_leap"
_V4_DIR = _STUDIES / "G06_H1_v4_real_sf2"
_V2_DIR = _STUDIES / "G06_H1_joint_scene"
for _d in (_THIS_DIR, _S31_DIR, _V74_DIR, _V73_DIR, _V7_DIR, _V6_DIR, _V5_DIR, _V4_DIR, _V2_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import numpy as np
from scipy.signal import butter, lfilter, resample_poly

import v5_data_lab as v5d
import v6_data_lab as v6d
import v7_data_lab as v7d
import v73_data_lab as v73d
import v74_data_lab as v74d
from h1_v8_model import MIDI_HI_V8, MIDI_LO_V8, SR_DEFAULT

DISJOINT_PARAM_SPEC: Dict[str, Dict[str, Any]] = {
    "sf2_banks": {"train": "GeneralUser-GS.sf2", "eval": "TimGM6mb.sf2"},
    "slapback_delay_ms": {
        "train_ranges_ms": [[55, 155], [235, 295], [400, 450]],
        "eval_points_ms": [180, 210, 320, 375],
    },
    "fifth_imd_waveshaper": {
        "train": "asymmetric_tanh_x_plus_0.14x2",
        "eval": "asymmetric_arctan_plus_cubic_bias",
    },
    "copan_amfm_rates_hz": {
        "train_t1_hz": [2.8, 3.6],
        "train_t2_hz": [5.6, 6.2, 7.3, 8.1],
        "eval_pair_hz": [4.0, 6.7],
    },
    "undamped_lpf": {
        "train": "1pole_sweeping_4600_to_1350Hz_knee_25_65ms_GeneralUserGS_and_train_synths",
        "eval": "2pole_butterworth_3800_to_1150Hz_knee_35_60ms_TimGM6mb",
    },
    "real_corpora": {
        "train_allowed": ["guitarset_players_00_04", "urmp_pieces_01_37", "maestro_split_train"],
        "eval_heldout": ["guitarset_player_05", "urmp_pieces_38_44", "maestro_split_val_test", "musicnet_test_only"],
    },
}


# =============================================================================
# 1. HARD-DISJOINT REAL CORPUS CATALOG (`D-E127-3`)
# =============================================================================
class RealCorpusCatalogV8(v74d.RealCorpusCatalogV74):
    """`RealCorpusCatalogV74` with hard train-vs-`RealHuman_01_16` disjointness assertion & zero `musicnet` touch in train."""

    def __init__(self, allow_eval_corpora: bool = False) -> None:
        self.allow_eval_corpora = bool(allow_eval_corpora)
        super().__init__(include_musicnet_train=False)
        self._verify_hard_disjointness()

    def _index_musicnet(self) -> None:
        if not self.allow_eval_corpora:
            return
        super()._index_musicnet()

    def _verify_hard_disjointness(self) -> None:
        train_ids = {r["item_id"] for r in self.train_stems} | {r["item_id"] for r in self.train_ensembles}
        eval_ids = {r["item_id"] for r in self.val_stems} | {r["item_id"] for r in self.val_ensembles}
        assert train_ids.isdisjoint(eval_ids), f"Train/Eval real corpus overlap: {train_ids & eval_ids}"
        for rec in list(self.train_stems) + list(self.train_ensembles):
            iid = str(rec["item_id"]).lower()
            corp = str(rec.get("corpus", "")).lower()
            assert corp != "musicnet", f"MusicNet leaked into train: {iid}"
            if corp == "guitarset":
                assert "_05_" not in iid and not iid.startswith("gset_05_"), f"GuitarSet player 05 leaked into train: {iid}"
            if corp in ("urmp", "urmp_ensemble"):
                wp_s = str(rec.get("wav_path", ""))
                for pnum in range(38, 45):
                    assert f"_{pnum:02d}_" not in iid and f"/{pnum:02d}_" not in wp_s and f"\\{pnum:02d}_" not in wp_s, (
                        f"URMP piece {pnum} leaked into train: {iid}"
                    )
        self._train_ids_count = len(train_ids)
        self._eval_ids_count = len(eval_ids)

    def disjointness_receipt(self) -> Dict[str, Any]:
        return {
            "allow_eval_corpora": self.allow_eval_corpora,
            "n_train_real_ids": int(self._train_ids_count),
            "n_eval_real_ids": int(self._eval_ids_count),
            "train_disjoint_from_real_human_eval": True,
            "musicnet_in_train": 0,
            "guitarset_p05_in_train": 0,
            "urmp_38_44_in_train": 0,
        }


# =============================================================================
# 2. SHARED DSP PRIMITIVES FOR `Stage 3.2A` DRILLS & DISJOINT EVAL PROBES
# =============================================================================
def _normalize_mix_peak_rms(mix: np.ndarray, rng: np.random.Generator, target_rms_lo: float = 0.08, target_rms_hi: float = 0.19) -> np.ndarray:
    rms = float(np.sqrt(np.mean(mix.astype(np.float64) ** 2) + 1e-12))
    if rms > 1e-6:
        mix = mix * (float(rng.uniform(target_rms_lo, target_rms_hi)) / rms)
    pk = float(np.max(np.abs(mix))) + 1e-7
    if pk > 0.92:
        mix = mix * (0.92 / pk)
    return mix.astype(np.float32)


def _pan_stereo(mono_or_st: np.ndarray, pan: float, gain_lin: float = 1.0) -> np.ndarray:
    gL = math.cos((float(pan) + 1.0) * math.pi * 0.25) * float(gain_lin)
    gR = math.sin((float(pan) + 1.0) * math.pi * 0.25) * float(gain_lin)
    if mono_or_st.ndim == 1:
        return np.stack([mono_or_st * gL, mono_or_st * gR], axis=-1).astype(np.float32)
    out = np.empty_like(mono_or_st, dtype=np.float32)
    out[:, 0] = (0.78 * mono_or_st[:, 0] + 0.22 * mono_or_st[:, 1]) * gL
    out[:, 1] = (0.78 * mono_or_st[:, 1] + 0.22 * mono_or_st[:, 0]) * gR
    return out


def _render_sf2_unnorm_notes(
    bank: Any,
    prog: int,
    notes: Sequence[Tuple[int, float, float, int]],
    dur_s: float,
    sr: int,
    pan: float,
    rng: np.random.Generator,
    key_pan_slope: float = 0.0,
    detune_cents: float = 0.0,
    extra_tail_s: float = 0.0,
    lpf_mode: str = "none",
    knee_s: float = 0.030,
) -> np.ndarray:
    """Render SF2 notes via raw `_render_zones_note` (no per-note RMS norm!) with optional sweeping post-release damper LPF."""
    n_tot = int(round(dur_s * sr))
    buf = np.zeros((n_tot, 2), dtype=np.float64)
    _, zones, _atk_est = bank.presets.get(int(prog), bank.presets[bank.all_clean_progs[0]])
    for p, on_s, off_s, vel in notes:
        ndur = max(0.04, float(off_s) - float(on_s))
        render_dur = ndur + max(0.0, float(extra_tail_s))
        p_pan = float(np.clip(float(pan) + float(key_pan_slope) * (int(p) - 60), -0.92, 0.92))
        w_n, _atk_s = bank._render_zones_note(
            zones=zones,
            midi_pitch=int(p),
            dur_hold_s=render_dur,
            vel=int(vel),
            sr=sr,
            detune_cents=float(detune_cents),
            track_pan=p_pan,
        )
        if w_n.size == 0:
            continue
        w_n = w_n.astype(np.float64)
        if extra_tail_s > 0.02 and lpf_mode != "none":
            n_hold = max(1, int(round(ndur * sr)))
            n_w = w_n.shape[0]
            if n_w > n_hold + 32:
                # Progressive post-release damper low-pass filtering + smooth cosine knee (NO sharp broadband kink!)
                t_arr = np.arange(n_w, dtype=np.float64) / float(sr)
                t_rel = np.maximum(0.0, t_arr - ndur)
                # Smooth cosine transition over `knee_s` (15..55 ms) into natural exponential release
                u_knee = np.clip(t_rel / max(0.020, float(knee_s)), 0.0, 1.0)
                w_blend = 0.5 * (1.0 - np.cos(math.pi * u_knee))
                tau_rel = max(0.22, float(extra_tail_s) * 0.46)
                env_tail = (1.0 - w_blend) + w_blend * np.exp(-t_rel / tau_rel)
                w_damped = np.empty_like(w_n)
                if lpf_mode == "1pole_train":
                    a_lo = float(1.0 - math.exp(-2.0 * math.pi * 1350.0 / float(sr)))
                    a_mi = float(1.0 - math.exp(-2.0 * math.pi * 4600.0 / float(sr)))
                    for ch in (0, 1):
                        lo = lfilter([a_lo], [1.0, -(1.0 - a_lo)], w_n[:, ch])
                        mid_f = lfilter([a_mi], [1.0, -(1.0 - a_mi)], w_n[:, ch])
                        # Gradual sweeping HF damper rolloff over release (H1..H2 ring smoothly!)
                        u_sw = np.clip(t_rel / max(0.35, 0.70 * tau_rel), 0.0, 1.0)
                        w_damped[:, ch] = ((1.0 - w_blend) * w_n[:, ch] + w_blend * ((1.0 - u_sw) * mid_f + u_sw * lo)) * env_tail
                elif lpf_mode == "smooth_nat_train":
                    # Smooth-knee (20..50 ms) natural acoustic release without hard 0 ms kink (models piano/mallet/guitar undamped ring)
                    w_damped = w_n * env_tail[:, None]
                else:  # 2-pole Butterworth eval damper LPF (disjoint topology!)
                    b_lo, a_lo = butter(2, 1150.0 / (0.5 * sr), btype="low")
                    b_mi, a_mi = butter(2, 3800.0 / (0.5 * sr), btype="low")
                    for ch in (0, 1):
                        lo = lfilter(b_lo, a_lo, w_n[:, ch])
                        mi = lfilter(b_mi, a_mi, w_n[:, ch])
                        u_sw = np.clip(t_rel / max(0.35, 0.70 * tau_rel), 0.0, 1.0)
                        w_damped[:, ch] = ((1.0 - w_blend) * w_n[:, ch] + w_blend * ((1.0 - u_sw) * mi + u_sw * lo)) * env_tail
                w_n = w_damped
        i0 = max(0, int(round(float(on_s) * sr)))
        i1 = min(n_tot, i0 + w_n.shape[0])
        if i1 > i0:
            buf[i0:i1, 0] += w_n[: i1 - i0, 0]
            buf[i0:i1, 1] += w_n[: i1 - i0, 1]
    return buf.astype(np.float32)


def _render_sub_a0_note(
    pitch_midi: int,
    dur_s: float,
    sr: int,
    rng: np.random.Generator,
    clean_h1: bool,
    vel: float = 0.85,
    atk_s: float = 0.012,
    rel_s: float = 0.14,
    global_cents: float = 0.0,
) -> np.ndarray:
    """Render clean-`H1` OR harmonic-rich sub-`A0` (`MIDI 17..32`) note with crisp onset envelope."""
    f0 = 440.0 * (2.0 ** ((float(pitch_midi) - 69.0 + float(global_cents) / 100.0) / 12.0))
    n_hold = max(int(0.06 * sr), int(round(dur_s * sr)))
    n_rel = max(int(0.04 * sr), int(round(rel_s * sr)))
    n_tot = n_hold + n_rel
    t = np.arange(n_tot, dtype=np.float64) / float(sr)
    ph0 = float(rng.uniform(0.0, 2.0 * math.pi))
    ph = 2.0 * math.pi * f0 * t + ph0
    if clean_h1:
        # Pure sub-bass (808 / club sine-tri): H1 strongly dominant, tiny H2/H3 (< -18 dB)
        sig = 0.95 * np.sin(ph) + float(rng.uniform(0.04, 0.12)) * np.sin(2.0 * ph + 0.3) + 0.03 * np.sin(3.0 * ph)
    else:
        # Harmonic-rich sub-bass (5-string bass / analog saw / pipe organ pedal): strong H1..H8
        sig = np.zeros(n_tot, dtype=np.float64)
        for h in range(1, 10):
            if h * f0 >= 0.45 * sr:
                break
            w_h = (1.0 / (float(h) ** float(rng.uniform(0.65, 1.05)))) * (1.0 if h % 2 == 1 else float(rng.uniform(0.7, 1.0)))
            sig += w_h * np.sin(h * ph + float(rng.uniform(0.0, 0.6)))
        sig = v5d._biquad_lpf_block(sig.astype(np.float32), min(2200.0, f0 * float(rng.uniform(8.0, 14.0))), 1.2, sr).astype(np.float64)
    atk_eff = max(0.004, min(atk_s, dur_s * 0.4))
    env_a = np.where(t < atk_eff, t / atk_eff, 1.0)
    t_r = np.maximum(0.0, t - dur_s)
    env_r = np.where(t <= dur_s, 1.0, np.exp(-4.5 * t_r / max(0.03, rel_s)))
    sig = sig * env_a * env_r
    pk = float(np.max(np.abs(sig))) + 1e-8
    return (sig * (vel / pk)).astype(np.float32)


def _apply_disjoint_eval_tube_imd(wav: np.ndarray, drive_db: float, cab_fc_hz: float, sr: int) -> np.ndarray:
    """Disjoint eval-only asymmetric `arctan + cubic` tube overdrive (distinct from train's `tanh(x+0.14x^2)`!)."""
    g = float(10.0 ** (float(drive_db) / 20.0))
    rms_in = math.sqrt(float(np.mean(wav.astype(np.float64) ** 2)) + 1e-12)
    if rms_in < 1e-6:
        return wav
    x = (wav.astype(np.float64) / rms_in) * (0.30 * g)
    # Asymmetric arctan + soft rectified bias -> strong 2nd-order `f2 - f1` IMD at `p - 12`!
    y = (2.0 / math.pi) * np.arctan(x + 0.22 * np.maximum(x, 0.0) ** 2 - 0.05)
    y = y - np.mean(y, axis=0, keepdims=True)
    b, a = butter(2, min(0.44, float(cab_fc_hz) / (0.5 * sr)), btype="low")
    out = np.empty_like(wav, dtype=np.float32)
    for ch in (0, 1):
        out[:, ch] = lfilter(b, a, y[:, ch]).astype(np.float32)
    rms_out = math.sqrt(float(np.mean(out.astype(np.float64) ** 2)) + 1e-12)
    return (out * (rms_in / rms_out)).astype(np.float32)


def _apply_damped_slapback_delay(
    wav: np.ndarray,
    delay_s: float,
    feedback: float,
    wet_mix: float,
    lpf_hz: float,
    sr: int,
    ping_pong: bool,
) -> np.ndarray:
    """Mono or `L<->R` ping-pong HF-damped slapback delay (`55..450 ms`)."""
    n = wav.shape[0]
    d_samp = max(64, min(n // 2, int(round(float(delay_s) * sr))))
    wet = np.zeros((n, 2), dtype=np.float32)
    src = wav.astype(np.float32).copy()
    g = float(wet_mix)
    for tap in range(1, 5):
        off = tap * d_samp
        if off >= n:
            break
        sL = v5d._one_pole_lpf(src[:, 0], lpf_hz, sr)
        sR = v5d._one_pole_lpf(src[:, 1], lpf_hz * 0.92, sr)
        if ping_pong and (tap % 2 == 1):
            wet[off:, 0] += g * sR[: n - off]
            wet[off:, 1] += g * sL[: n - off]
        else:
            wet[off:, 0] += g * sL[: n - off]
            wet[off:, 1] += g * sR[: n - off]
        src = np.stack([sL, sR], axis=-1)
        g *= float(feedback)
        if g < 0.025:
            break
    return (wav + wet).astype(np.float32)


def _synth_perc_bleed_events(dur_s: float, sr: int, rng: np.random.Generator, include_sub_kick: bool = True) -> Tuple[np.ndarray, List[float]]:
    """Generate sparse unpitched percussive / kick / clack / sub-`A0` rumble bursts (`y = 0` everywhere!)."""
    n_tot = int(round(dur_s * sr))
    out = np.zeros((n_tot, 2), dtype=np.float32)
    times: List[float] = []
    t_cur = float(rng.uniform(0.25, 0.65))
    while t_cur < dur_s - 0.25:
        times.append(t_cur)
        i0 = int(round(t_cur * sr))
        kind = str(rng.choice(["sub_kick", "snare_burst", "wood_clack", "sub_rumble"] if include_sub_kick else ["snare_burst", "wood_clack"]))
        pan = float(rng.uniform(-0.6, 0.6))
        if kind == "sub_kick":
            # Pitch-swept kick thump sweeping 115 Hz -> 23 Hz in 95 ms (tests sub-A0 perc FP guard!)
            n_k = min(n_tot - i0, int(0.16 * sr))
            tk = np.arange(n_k, dtype=np.float64) / float(sr)
            f_inst = 23.0 + 95.0 * np.exp(-tk / 0.024)
            ph = 2.0 * math.pi * np.cumsum(f_inst) / float(sr)
            sig = np.sin(ph) * np.exp(-tk / 0.048) + 0.18 * rng.normal(0.0, 1.0, size=n_k) * np.exp(-tk / 0.008)
            w_p = _pan_stereo(sig.astype(np.float32), pan, gain_lin=float(rng.uniform(0.35, 0.75)))
        elif kind == "sub_rumble":
            # Band-limited 18..36 Hz unpitched stage/footstep rumble burst (strictly unpitched, y=0!)
            n_k = min(n_tot - i0, int(0.28 * sr))
            tk = np.arange(n_k, dtype=np.float64) / float(sr)
            nz = rng.normal(0.0, 1.0, size=n_k)
            b, a = butter(2, [18.0 / (0.5 * sr), 38.0 / (0.5 * sr)], btype="band")
            sig = lfilter(b, a, nz) * np.sin(math.pi * tk / max(0.05, tk[-1]))
            pk = float(np.max(np.abs(sig))) + 1e-8
            w_p = _pan_stereo((sig / pk).astype(np.float32), pan, gain_lin=float(rng.uniform(0.25, 0.55)))
        elif kind == "snare_burst":
            n_k = min(n_tot - i0, int(0.14 * sr))
            tk = np.arange(n_k, dtype=np.float64) / float(sr)
            nz = rng.normal(0.0, 1.0, size=n_k)
            b, a = butter(2, [900.0 / (0.5 * sr), 6500.0 / (0.5 * sr)], btype="band")
            sig = lfilter(b, a, nz) * np.exp(-tk / 0.032)
            pk = float(np.max(np.abs(sig))) + 1e-8
            w_p = _pan_stereo((sig / pk).astype(np.float32), pan, gain_lin=float(rng.uniform(0.22, 0.50)))
        else:  # wood_clack / key-thump
            n_k = min(n_tot - i0, int(0.05 * sr))
            tk = np.arange(n_k, dtype=np.float64) / float(sr)
            nz = rng.normal(0.0, 1.0, size=n_k)
            b, a = butter(2, [1400.0 / (0.5 * sr), 4200.0 / (0.5 * sr)], btype="band")
            sig = lfilter(b, a, nz) * np.exp(-tk / 0.009)
            pk = float(np.max(np.abs(sig))) + 1e-8
            w_p = _pan_stereo((sig / pk).astype(np.float32), pan, gain_lin=float(rng.uniform(0.25, 0.55)))
        out[i0 : i0 + w_p.shape[0]] += w_p
        t_cur += float(rng.uniform(0.32, 0.78))
    return out, times


def _apply_signed_varispeed(
    wav: np.ndarray,
    gt_notes: Sequence[Dict[str, Any]],
    semitones: int,
    dur_s: float,
    sr: int,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Exact tape-speed varispeed (`semitones in {-4..-1, +1..+4}`) shifting BOTH pitch & time identically."""
    ratio = 2.0 ** (float(semitones) / 12.0)  # >1 speeds up (shorter), <1 slows down (longer!)
    # Resample length `n_out = round(n_in / ratio)` -> exact rational approximation
    up = int(round(1000.0 / ratio))
    down = 1000
    g_cd = math.gcd(up, down)
    up //= g_cd; down //= g_cd
    yL = resample_poly(wav[:, 0].astype(np.float64), up, down)
    yR = resample_poly(wav[:, 1].astype(np.float64), up, down)
    n_tgt = int(round(dur_s * sr))
    out = np.zeros((n_tgt, 2), dtype=np.float32)
    n_c = min(n_tgt, len(yL))
    out[:n_c, 0] = yL[:n_c].astype(np.float32)
    out[:n_c, 1] = yR[:n_c].astype(np.float32)
    gt_new: List[Dict[str, Any]] = []
    for e in gt_notes:
        p2 = int(e["pitch_midi"]) + int(semitones)
        on2 = float(e["onset_s"]) / ratio
        off2 = float(e["offset_s"]) / ratio
        if MIDI_LO_V8 <= p2 <= MIDI_HI_V8 and on2 < dur_s - 0.08 and (min(dur_s - 0.01, off2) - on2) >= 0.045:
            gt_new.append(dict(e, pitch_midi=p2, onset_s=round(on2, 4), offset_s=round(min(dur_s - 0.01, off2), 4)))
    gt_new.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
    return out, gt_new


def _render_amfm_modulated_stem(
    notes: Sequence[Tuple[int, float, float, float]],
    dur_s: float,
    sr: int,
    am_hz: float,
    fm_hz: float,
    am_depth: float,
    fm_cents: float,
    timbre_seed: int,
    pan: float,
) -> np.ndarray:
    """Render pitched stereo stem with coherent AM+FM modulation rate (tests `M9_04` co-pan AM/FM separation!)."""
    rng = np.random.default_rng(timbre_seed)
    n_tot = int(round(dur_s * sr))
    buf = np.zeros(n_tot, dtype=np.float64)
    # Use matched harmonic brightness profile so AM/FM rate is the primary grouping cue!
    h_w = [1.0, 0.58, 0.34, 0.22, 0.14, 0.09]
    ph_am0 = float(rng.uniform(0.0, 2.0 * math.pi))
    ph_fm0 = float(rng.uniform(0.0, 2.0 * math.pi))
    for pm, on_s, off_s, vel in notes:
        i0 = max(0, int(round(on_s * sr)))
        nd = max(0.08, off_s - on_s)
        n_n = min(n_tot - i0, int(round((nd + 0.14) * sr)))
        if n_n < 64:
            continue
        t = np.arange(n_n, dtype=np.float64) / float(sr)
        t_glob = t + on_s
        f0 = 440.0 * (2.0 ** ((float(pm) - 69.0) / 12.0))
        f_inst = f0 * (2.0 ** ((fm_cents * np.sin(2.0 * math.pi * fm_hz * t_glob + ph_fm0)) / 1200.0))
        ph = 2.0 * math.pi * np.cumsum(f_inst) / float(sr) + float(rng.uniform(0.0, 2.0 * math.pi))
        sig = np.zeros(n_n, dtype=np.float64)
        for h_i, wh in enumerate(h_w, 1):
            if h_i * f0 < 0.44 * sr:
                sig += wh * np.sin(h_i * ph)
        am = 1.0 - am_depth * 0.5 * (1.0 - np.cos(2.0 * math.pi * am_hz * t_glob + ph_am0))
        env_a = np.minimum(1.0, t / 0.018)
        env_r = np.where(t <= nd, 1.0, np.exp(-5.0 * (t - nd) / 0.12))
        sig = sig * am * env_a * env_r
        pk = float(np.max(np.abs(sig))) + 1e-8
        buf[i0 : i0 + n_n] += (sig / pk) * float(vel)
    return _pan_stereo(buf.astype(np.float32), pan, gain_lin=1.0)


# =============================================================================
# 3. `Stage 3.2A` RUNG 1 TARGETED TRAINING DRILLS (`GeneralUser-GS` ONLY!)
# =============================================================================
def _drill_v8_undamped_lpf(bank: Any, seed: int, dur_s: float = 6.0, sr: int = SR_DEFAULT) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Natural SF2 `rel_s` + sweeping 1-pole damper LPF + held-under-release (`M2_04`) & vibrato (`M8_05`) drills."""
    rng = np.random.default_rng(seed)
    root_pc = int(rng.integers(0, 12))
    scale = [0, 2, 4, 5, 7, 9, 11] if rng.random() < 0.5 else [0, 2, 3, 5, 7, 8, 10]
    n_tot = int(round(dur_s * sr))
    mix = np.zeros((n_tot, 2), dtype=np.float32)
    gt_all: List[Dict[str, Any]] = []
    sub_kind = str(rng.choice(["lpf_undamped", "hold_under_release", "vibrato_sustain"], p=[0.65, 0.20, 0.15]))

    if sub_kind == "lpf_undamped":
        progs_k = bank.role_to_progs.get("piano_keys", bank.all_clean_progs)
        progs_s = bank.role_to_progs.get("strings_choir", bank.all_clean_progs)
        progs_o = bank.role_to_progs.get("organ", progs_k)
        progs_b = bank.role_to_progs.get("bass", bank.all_clean_progs)
        progs_g = bank.role_to_progs.get("guitar", progs_k)
        progs_m = bank.role_to_progs.get("mallet_bell", progs_k)
        use_nat_rel = bool(rng.random() < 0.55)
        n_trks = int(rng.choice([2, 3]))
        pans = np.linspace(-0.65, 0.65, n_trks)
        rng.shuffle(pans)
        for ti in range(n_trks):
            tid = ti + 1
            pan = float(pans[ti])
            if use_nat_rel:
                pool = (progs_b if ti == 0 else (progs_k if rng.random() < 0.4 else (progs_m if rng.random() < 0.5 else progs_g)))
            else:
                pool = (progs_b if rng.random() < 0.4 else progs_o) if ti == 0 else (progs_s if ti == 1 else progs_k)
            prog = int(pool[int(rng.integers(0, len(pool)))])
            nts: List[Tuple[int, float, float, int]] = []
            t_c = float(rng.uniform(0.18, 0.50))
            while t_c < dur_s - 0.90:
                nd = float(rng.uniform(0.14, 0.38))
                base_oct = 36 if ti == 0 else (56 if ti == 1 else 64)
                p = base_oct + root_pc + int(rng.choice(scale))
                p = max(28, min(88, p))
                vel = int(rng.integers(66, 114))
                nts.append((p, t_c, t_c + nd, vel))
                if ti >= 1 and rng.random() < 0.55:
                    p2 = min(90, p + int(rng.choice([3, 4, 7])))
                    nts.append((p2, t_c + float(rng.uniform(0.0, 0.025)), t_c + nd, max(54, vel - 8)))
                t_c += nd + float(rng.uniform(0.38, 0.72))
            extra_t = float(rng.uniform(0.65, 1.25))
            knee = float(rng.uniform(0.020, 0.055))
            st = _render_sf2_unnorm_notes(
                bank, prog, nts, dur_s, sr, pan, rng,
                extra_tail_s=extra_t, lpf_mode=("smooth_nat_train" if use_nat_rel else "1pole_train"), knee_s=knee,
            )
            rms_s = float(np.sqrt(np.mean(st.astype(np.float64) ** 2) + 1e-12))
            if rms_s > 1e-6:
                mix += st * (0.12 / rms_s)
            for p, on_s, off_s, _ in nts:
                gt_all.append({
                    "pitch_midi": p, "onset_s": round(on_s, 4), "offset_s": round(min(dur_s - 0.01, off_s), 4),
                    "track_id": tid, "pan": pan, "is_undamped_lpf": True,
                })
        if use_nat_rel and rng.random() < 0.55:
            mix = v5d.apply_diffuse_reverb_v5(mix, rt60_s=float(rng.uniform(0.7, 1.6)), wet_db=float(rng.uniform(-11.0, -5.5)), sr=sr, rng=rng)
    elif sub_kind == "hold_under_release":
        # M2_04 positive protection: sustained bass/pad voice held continuously while upper voices release/restrike!
        progs_k = bank.role_to_progs.get("piano_keys", bank.all_clean_progs)
        progs_s = bank.role_to_progs.get("strings_choir", bank.all_clean_progs)
        prog_h = int(progs_s[int(rng.integers(0, len(progs_s)))])
        prog_u = int(progs_k[int(rng.integers(0, len(progs_k)))])
        p_hold = 44 + root_pc
        nts_h = [(p_hold, 0.25, 2.75, 92), (p_hold + int(rng.choice([5, 7])), 3.05, 5.55, 92)]
        nts_u = []
        for t0 in np.arange(0.35, 5.20, 0.55):
            pu = 60 + root_pc + int(rng.choice(scale))
            nts_u.append((pu, float(t0), float(t0) + float(rng.uniform(0.16, 0.30)), int(rng.integers(74, 108))))
        st_h = _render_sf2_unnorm_notes(bank, prog_h, nts_h, dur_s, sr, -0.45, rng)
        st_u = _render_sf2_unnorm_notes(bank, prog_u, nts_u, dur_s, sr, +0.45, rng, extra_tail_s=0.35, lpf_mode="1pole_train")
        for st, nts, tid, pan in ((st_h, nts_h, 1, -0.45), (st_u, nts_u, 2, 0.45)):
            rs = float(np.sqrt(np.mean(st.astype(np.float64) ** 2) + 1e-12))
            if rs > 1e-6:
                mix += st * (0.12 / rs)
            for p, on_s, off_s, _ in nts:
                gt_all.append({"pitch_midi": p, "onset_s": round(on_s, 4), "offset_s": round(off_s, 4), "track_id": tid, "pan": pan})
    else:
        # M8_05 vibrato no-chatter: smooth sustained +-30..65 ct vibrato notes that MUST NOT chatter/retrigger
        for ti, pan in enumerate((-0.45, 0.45)):
            nts_v = []
            t_c = 0.25 + 0.15 * ti
            while t_c < dur_s - 1.30:
                p = (52 + 12 * ti) + root_pc + int(rng.choice(scale))
                nd = float(rng.uniform(1.10, 1.85))
                nts_v.append((p, t_c, t_c + nd, 0.85))
                gt_all.append({"pitch_midi": p, "onset_s": round(t_c, 4), "offset_s": round(t_c + nd, 4), "track_id": ti + 1, "pan": pan})
                t_c += nd + 0.35
            st = _render_amfm_modulated_stem(
                nts_v, dur_s, sr, am_hz=float(rng.uniform(4.2, 6.2)), fm_hz=float(rng.uniform(4.5, 6.5)),
                am_depth=float(rng.uniform(0.08, 0.22)), fm_cents=float(rng.uniform(28.0, 62.0)),
                timbre_seed=seed + 100 + ti, pan=pan,
            )
            mix += st * 0.12
    mix = _normalize_mix_peak_rms(mix, rng)
    gt_all.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
    return mix, gt_all, {"mode": "v8_undamped_lpf", "sub_kind": sub_kind, "rest_windows_s": []}


def _drill_v8_quiet_sub_bass(bank: Any, seed: int, dur_s: float = 6.0, sr: int = SR_DEFAULT) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """`60%` `M9_09` `-16..-24 dB` quiet bass under synchronous `+12/+19` loud chords + `40%` chromatic `MIDI 17..28` sub-`A0`."""
    rng = np.random.default_rng(seed)
    root_pc = int(rng.integers(0, 12))
    scale = [0, 2, 4, 5, 7, 9, 11] if rng.random() < 0.5 else [0, 2, 3, 5, 7, 8, 10]
    n_tot = int(round(dur_s * sr))
    mix = np.zeros((n_tot, 2), dtype=np.float32)
    gt_all: List[Dict[str, Any]] = []
    use_sub_a0 = bool(rng.random() < 0.40)
    clean_h1 = bool(rng.random() < 0.60)

    pan_b = float(rng.uniform(-0.18, 0.18))
    bass_events: List[Tuple[int, float, float, int]] = []
    t_c = float(rng.uniform(0.18, 0.40))
    while t_c < dur_s - 0.60:
        nd = float(rng.uniform(0.45, 0.88))
        if use_sub_a0:
            p = int(rng.choice([17, 18, 19, 20, 21, 22, 24, 26, 28], p=[0.20, 0.20, 0.18, 0.18, 0.06, 0.05, 0.05, 0.04, 0.04]))
        else:
            p = max(28, min(44, 30 + (root_pc % 7) + int(rng.choice([0, 2, 4, 5, 7]))))
        bass_events.append((p, t_c, min(dur_s - 0.02, t_c + nd), int(rng.integers(44, 72))))
        t_c += nd + float(rng.uniform(0.10, 0.24))

    if use_sub_a0 or rng.random() < 0.35:
        bass_buf = np.zeros(n_tot, dtype=np.float32)
        for p, on_s, off_s, vel in bass_events:
            w_b = _render_sub_a0_note(p, off_s - on_s, sr, rng, clean_h1=clean_h1, vel=float(vel) / 100.0, global_cents=float(rng.uniform(-16, 16)))
            i0 = int(round(on_s * sr))
            i1 = min(n_tot, i0 + len(w_b))
            if i1 > i0:
                bass_buf[i0:i1] += w_b[: i1 - i0]
        rms_b = float(np.sqrt(np.mean(bass_buf.astype(np.float64) ** 2) + 1e-12))
        bass_db = float(rng.uniform(-14.0, -4.0) if use_sub_a0 else rng.uniform(-24.5, -16.0))
        if rms_b > 1e-6:
            mix += _pan_stereo(bass_buf, pan_b, gain_lin=(0.14 / rms_b) * (10.0 ** (bass_db / 20.0)))
    else:
        b_pool = bank.role_to_progs.get("bass", bank.all_clean_progs)
        prog_b = int(b_pool[int(rng.integers(0, len(b_pool)))])
        st_b = _render_sf2_unnorm_notes(bank, prog_b, bass_events, dur_s, sr, pan_b, rng)
        rms_b = float(np.sqrt(np.mean(st_b.astype(np.float64) ** 2) + 1e-12))
        bass_db = float(rng.uniform(-24.5, -16.0))
        if rms_b > 1e-6:
            mix += st_b * ((0.14 / rms_b) * (10.0 ** (bass_db / 20.0)))

    for p, on_s, off_s, _ in bass_events:
        gt_all.append({
            "pitch_midi": p, "onset_s": round(on_s, 4), "offset_s": round(off_s, 4),
            "track_id": 1, "pan": pan_b, "is_quiet_bass": True, "is_sub_a0": bool(p < 21),
        })

    # Tracks 2..3: Synchronous loud masking chords (`r_p + 12, r_p + 15/16, r_p + 19, r_p + 24`) on tight pan!
    sync_mask = (not use_sub_a0) and (rng.random() < 0.80)
    n_upper = 2 if sync_mask else int(rng.choice([1, 2], p=[0.40, 0.60]))
    p_keys = bank.role_to_progs.get("piano_keys", bank.all_clean_progs)
    p_org = bank.role_to_progs.get("organ", p_keys)
    p_br = bank.role_to_progs.get("brass_wind", p_keys)
    upper_pools = [p_keys, p_org if rng.random() < 0.5 else p_br]
    for ui in range(n_upper):
        tid = ui + 2
        pan_u = float(rng.uniform(-0.22, 0.22)) if sync_mask else float(rng.uniform(-0.75, 0.75))
        pool = upper_pools[ui % len(upper_pools)]
        prog = int(pool[int(rng.integers(0, len(pool)))])
        nts_u: List[Tuple[int, float, float, int]] = []
        if sync_mask:
            for p_b, on_s, off_s, _ in bass_events:
                ivs = (12, 16, 19, 24) if (ui == 0 and rng.random() < 0.5) else ((12, 15, 19, 23) if ui == 0 else (12, 19))
                for iv in ivs:
                    pu = max(43, min(86, p_b + iv))
                    nts_u.append((pu, on_s, min(dur_s - 0.02, off_s), int(rng.integers(98, 122))))
        else:
            t_u = float(rng.uniform(0.15, 0.45))
            while t_u < dur_s - 0.50:
                nd = float(rng.uniform(0.35, 0.85))
                r_p = 48 + root_pc + int(rng.choice(scale))
                for iv in (0, 4, 7) if ui == 0 else (0, 7):
                    pu = max(44, min(86, r_p + iv))
                    nts_u.append((pu, t_u, t_u + nd, int(rng.integers(85, 118))))
                t_u += nd + float(rng.uniform(0.08, 0.30))
        st_u = _render_sf2_unnorm_notes(bank, prog, nts_u, dur_s, sr, pan_u, rng)
        rms_u = float(np.sqrt(np.mean(st_u.astype(np.float64) ** 2) + 1e-12))
        if rms_u > 1e-6:
            mix += st_u * ((0.18 if sync_mask else 0.14) / rms_u)
        for p, on_s, off_s, _ in nts_u:
            gt_all.append({"pitch_midi": p, "onset_s": round(on_s, 4), "offset_s": round(min(dur_s - 0.01, off_s), 4), "track_id": tid, "pan": pan_u})

    if rng.random() < 0.45:
        mix = v5d.apply_diffuse_reverb_v5(mix, rt60_s=float(rng.uniform(0.6, 1.5)), wet_db=float(rng.uniform(-12.0, -7.0)), sr=sr, rng=rng)
    mix = _normalize_mix_peak_rms(mix, rng)
    gt_all.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
    return mix, gt_all, {"mode": "v8_quiet_sub_bass", "use_sub_a0": use_sub_a0, "clean_h1": clean_h1, "rest_windows_s": []}


def _drill_v8_copan_oct_double(bank: Any, seed: int, dur_s: float = 6.0, sr: int = SR_DEFAULT) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """`50%` true co-panned doubled octaves vs `50%` bright layered single-pitch stacks (zero `+12` ghost balance!)."""
    rng = np.random.default_rng(seed)
    root_pc = int(rng.integers(0, 12))
    scale = [0, 2, 4, 5, 7, 9, 11] if rng.random() < 0.5 else [0, 2, 3, 5, 7, 8, 10]
    n_tot = int(round(dur_s * sr))
    mix = np.zeros((n_tot, 2), dtype=np.float32)
    gt_all: List[Dict[str, Any]] = []
    pan0 = float(rng.uniform(-0.65, 0.65))
    is_true_double = bool(rng.random() < 0.50)

    pool_k = bank.role_to_progs.get("piano_keys", bank.all_clean_progs)
    pool_g = bank.role_to_progs.get("guitar", pool_k)
    pool_s = bank.role_to_progs.get("strings_choir", pool_k)
    pool = pool_k + pool_g

    if is_true_double:
        single_inst = bool(rng.random() < 0.50)
        prog1 = int(pool[int(rng.integers(0, len(pool)))])
        prog2 = prog1 if single_inst else int(bank.all_clean_progs[int(rng.integers(0, len(bank.all_clean_progs)))])
        pan2 = pan0 if single_inst else float(np.clip(pan0 + float(rng.uniform(-0.08, 0.08)), -0.85, 0.85))
        nts1: List[Tuple[int, float, float, int]] = []
        nts2: List[Tuple[int, float, float, int]] = []
        t_c = float(rng.uniform(0.18, 0.42))
        while t_c < dur_s - 0.45:
            nd = float(rng.uniform(0.24, 0.68))
            p_lo = max(36, min(68, 44 + root_pc + int(rng.choice(scale))))
            p_hi = p_lo + 12
            vel1 = int(rng.integers(78, 114))
            vel2 = int(rng.integers(64, 106))
            stag = 0.0 if rng.random() < 0.65 else float(rng.uniform(0.015, 0.075))
            nts1.append((p_lo, t_c, t_c + nd, vel1))
            nts2.append((p_hi, t_c + stag, min(dur_s - 0.02, t_c + nd), vel2))
            t_c += nd + float(rng.uniform(0.08, 0.25))
        st1 = _render_sf2_unnorm_notes(bank, prog1, nts1, dur_s, sr, pan0, rng)
        st2 = _render_sf2_unnorm_notes(bank, prog2, nts2, dur_s, sr, pan2, rng)
        for st, nts, tid, pan in ((st1, nts1, 1, pan0), (st2, nts2, (1 if single_inst else 2), pan2)):
            rs = float(np.sqrt(np.mean(st.astype(np.float64) ** 2) + 1e-12))
            if rs > 1e-6:
                mix += st * (float(rng.uniform(0.09, 0.14)) / rs)
            for p, on_s, off_s, _ in nts:
                gt_all.append({
                    "pitch_midi": p, "onset_s": round(on_s, 4), "offset_s": round(min(dur_s - 0.01, off_s), 4),
                    "track_id": tid, "pan": pan, "is_octave_pair": True,
                })
        mix = _normalize_mix_peak_rms(mix, rng)
        gt_all.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
        return mix, gt_all, {"mode": "v8_copan_oct_double", "single_inst": single_inst, "is_true_double": True, "rest_windows_s": []}

    # 50% Paired negative control: bright single-pitch or linked-stack (piano+strings / piano / guitar) with ZERO +12 note!
    prog1 = int(pool[int(rng.integers(0, len(pool)))])
    use_stack = bool(rng.random() < 0.60)
    prog2 = int(pool_s[int(rng.integers(0, len(pool_s)))]) if use_stack else prog1
    nts_s: List[Tuple[int, float, float, int]] = []
    t_c = float(rng.uniform(0.20, 0.42))
    while t_c < dur_s - 0.50:
        nd = float(rng.uniform(0.32, 0.72))
        p_lo = max(44, min(72, 48 + root_pc + int(rng.choice(scale))))
        nts_s.append((p_lo, t_c, t_c + nd, int(rng.integers(82, 114))))
        t_c += nd + float(rng.uniform(0.14, 0.34))
    st1 = _render_sf2_unnorm_notes(bank, prog1, nts_s, dur_s, sr, pan0, rng)
    r1 = float(np.sqrt(np.mean(st1.astype(np.float64) ** 2) + 1e-12))
    if r1 > 1e-6:
        mix += st1 * (0.11 / r1)
    if use_stack:
        st2 = _render_sf2_unnorm_notes(bank, prog2, nts_s, dur_s, sr, pan0, rng)
        r2 = float(np.sqrt(np.mean(st2.astype(np.float64) ** 2) + 1e-12))
        if r2 > 1e-6:
            mix += st2 * (0.08 / r2)
    for p, on_s, off_s, _ in nts_s:
        gt_all.append({"pitch_midi": p, "onset_s": round(on_s, 4), "offset_s": round(min(dur_s - 0.01, off_s), 4), "track_id": 1, "pan": pan0})
    mix = _normalize_mix_peak_rms(mix, rng)
    return mix, gt_all, {"mode": "oct_ctrl_null", "is_true_double": False, "rest_windows_s": []}


def _drill_v8_slapback_vs_restrike(bank: Any, seed: int, dur_s: float = 6.0, sr: int = SR_DEFAULT) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """`60%` `55..450 ms` mono/ping-pong damped slapback echoes (disjoint from eval `{180,210,320,375} ms`) vs `40%` real fast restrikes."""
    rng = np.random.default_rng(seed)
    root_pc = int(rng.integers(0, 12))
    scale = [0, 2, 4, 5, 7, 9, 11]
    is_echo = bool(rng.random() < 0.60)
    pool = bank.role_to_progs.get("piano_keys", bank.all_clean_progs) + bank.role_to_progs.get("guitar", [])
    prog = int(pool[int(rng.integers(0, len(pool)))])
    pan = float(rng.uniform(-0.65, 0.65))
    nts: List[Tuple[int, float, float, int]] = []
    gt_all: List[Dict[str, Any]] = []
    neg_echo_events: List[Tuple[int, float]] = []

    if is_echo:
        # Sample strictly from train-disjoint intervals `[55..155] U [235..295] U [400..450] ms`!
        band = int(rng.integers(0, 3))
        d_ms = float(rng.uniform(55.0, 155.0) if band == 0 else (rng.uniform(235.0, 295.0) if band == 1 else rng.uniform(400.0, 450.0)))
        d_s = d_ms / 1000.0
        ping_pong = bool(rng.random() < 0.50)
        t_c = float(rng.uniform(0.25, 0.55))
        while t_c < dur_s - 0.90:
            p = max(40, min(84, 52 + root_pc + int(rng.choice(scale))))
            hi_nd = max(0.065, min(0.24, d_s * 0.72))
            lo_nd = min(0.055, hi_nd * 0.85)
            nd = float(rng.uniform(lo_nd, hi_nd))
            nts.append((p, t_c, t_c + nd, int(rng.integers(80, 116))))
            gt_all.append({"pitch_midi": p, "onset_s": round(t_c, 4), "offset_s": round(t_c + nd, 4), "track_id": 1, "pan": pan})
            for tap in (1, 2):
                if t_c + tap * d_s < dur_s - 0.05:
                    neg_echo_events.append((p, t_c + tap * d_s))
            t_c += max(0.65, 2.4 * d_s) + float(rng.uniform(0.15, 0.40))
        st = _render_sf2_unnorm_notes(bank, prog, nts, dur_s, sr, pan, rng)
        mix = _apply_damped_slapback_delay(
            st, delay_s=d_s, feedback=float(rng.uniform(0.18, 0.48)),
            wet_mix=float(rng.uniform(0.30, 0.62)), lpf_hz=float(rng.uniform(1800.0, 3600.0)), sr=sr, ping_pong=ping_pong,
        )
    else:
        # Positive fast-restrike control (`80..450 ms` IOI fresh attacks `ffff`/`ffmf`!)
        t_c = float(rng.uniform(0.20, 0.45))
        while t_c < dur_s - 0.65:
            p = max(42, min(84, 52 + root_pc + int(rng.choice(scale))))
            ioi = float(rng.uniform(0.095, 0.420))
            n_rep = int(rng.integers(2, 5))
            for ri in range(n_rep):
                if t_c >= dur_s - 0.20:
                    break
                nd = min(ioi * 0.78, float(rng.uniform(0.065, 0.24)))
                vel = int(rng.integers(76, 118)) if (ri % 2 == 0) else int(rng.integers(68, 112))
                nts.append((p, t_c, t_c + nd, vel))
                gt_all.append({
                    "pitch_midi": p, "onset_s": round(t_c, 4), "offset_s": round(min(dur_s - 0.01, t_c + nd), 4),
                    "track_id": 1, "pan": pan, "is_reattack": (ri > 0),
                })
                t_c += ioi
            t_c += float(rng.uniform(0.28, 0.55))
        mix = _render_sf2_unnorm_notes(bank, prog, nts, dur_s, sr, pan, rng)

    mix = _normalize_mix_peak_rms(mix, rng)
    gt_all.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
    return mix, gt_all, {"mode": "v8_slapback_vs_restrike", "is_echo": is_echo, "neg_echo_events": neg_echo_events, "rest_windows_s": []}


def _drill_v8_perc_bleed_null(bank: Any, seed: int, dur_s: float = 6.0, sr: int = SR_DEFAULT) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Unpitched kick (`23..115 Hz`), snare, clack, & sub-`A0` rumble bursts (solo null OR layered under music)."""
    rng = np.random.default_rng(seed)
    solo_null = bool(rng.random() < 0.35)
    perc_w, perc_times = _synth_perc_bleed_events(dur_s, sr, rng, include_sub_kick=True)
    if solo_null:
        mix = _normalize_mix_peak_rms(perc_w, rng, 0.06, 0.16)
        return mix, [], {"mode": "v8_perc_bleed_null", "solo_null": True, "perc_times": perc_times, "rest_windows_s": [[0.0, dur_s]]}
    # Layered under a real 2-track SF2 mix
    w_m, gt_m, _ = v5d.generate_v5_mix(bank, v5d.TRAIN_SYNTH_PROFILES, seed=seed + 71, dur_s=dur_s, sr=sr, mode="hybrid", n_tracks_override=2, force_rest_tail=False)
    rms_p = float(np.sqrt(np.mean(perc_w.astype(np.float64) ** 2) + 1e-12))
    rms_m = float(np.sqrt(np.mean(w_m.astype(np.float64) ** 2) + 1e-12))
    if rms_p > 1e-6 and rms_m > 1e-6:
        perc_w = perc_w * (rms_m * float(rng.uniform(0.35, 0.90)) / rms_p)
    mix = _normalize_mix_peak_rms(w_m + perc_w, rng)
    return mix, gt_m, {"mode": "v8_perc_bleed_null", "solo_null": False, "perc_times": perc_times, "rest_windows_s": []}


def _drill_v8_fifth_imd_vs_bass(bank: Any, seed: int, dur_s: float = 6.0, sr: int = SR_DEFAULT) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """`50%` pure saturated `[p, p+7]` ghost `p-12` negative supervision vs `50%` real `[p-12, p, p+7]` positive bass+fifth!"""
    rng = np.random.default_rng(seed)
    has_real_bass = bool(rng.random() < 0.50)
    pool_g = bank.role_to_progs.get("guitar", bank.all_clean_progs)
    pool_b = bank.role_to_progs.get("bass", bank.all_clean_progs)
    prog_g = int(pool_g[int(rng.integers(0, len(pool_g)))])
    prog_b = int(pool_b[int(rng.integers(0, len(pool_b)))])
    pan_g = float(rng.uniform(-0.55, 0.55))
    pan_b = float(rng.uniform(-0.20, 0.20))

    nts_g: List[Tuple[int, float, float, int]] = []
    nts_b: List[Tuple[int, float, float, int]] = []
    gt_all: List[Dict[str, Any]] = []
    imd_ghosts: List[Tuple[int, float, float]] = []
    t_c = float(rng.uniform(0.20, 0.45))
    while t_c < dur_s - 0.55:
        p = int(rng.integers(46, 65))
        nd = float(rng.uniform(0.32, 0.78))
        vel = int(rng.integers(88, 120))
        nts_g.append((p, t_c, t_c + nd, vel))
        nts_g.append((p + 7, t_c, t_c + nd, max(78, vel - 4)))
        gt_all.append({"pitch_midi": p, "onset_s": round(t_c, 4), "offset_s": round(t_c + nd, 4), "track_id": 1, "pan": pan_g})
        gt_all.append({"pitch_midi": p + 7, "onset_s": round(t_c, 4), "offset_s": round(t_c + nd, 4), "track_id": 1, "pan": pan_g})
        if has_real_bass:
            nts_b.append((p - 12, t_c, t_c + nd, int(rng.integers(84, 116))))
            gt_all.append({"pitch_midi": p - 12, "onset_s": round(t_c, 4), "offset_s": round(t_c + nd, 4), "track_id": 2, "pan": pan_b, "is_bass_plus_fifth": True})
        else:
            imd_ghosts.append((p - 12, t_c, t_c + nd))
        t_c += nd + float(rng.uniform(0.14, 0.34))

    st_g = _render_sf2_unnorm_notes(bank, prog_g, nts_g, dur_s, sr, pan_g, rng)
    st_g = v6d._apply_overdrive_cab(st_g, drive_db=float(rng.uniform(14.0, 24.0)), cab_fc_hz=float(rng.uniform(2800.0, 5200.0)), sr=sr)
    mix = st_g
    if has_real_bass:
        st_b = _render_sf2_unnorm_notes(bank, prog_b, nts_b, dur_s, sr, pan_b, rng)
        rg = float(np.sqrt(np.mean(st_g.astype(np.float64) ** 2) + 1e-12))
        rb = float(np.sqrt(np.mean(st_b.astype(np.float64) ** 2) + 1e-12))
        if rb > 1e-6 and rg > 1e-6:
            mix = st_g + st_b * (rg * float(rng.uniform(0.55, 1.05)) / rb)
    mix = _normalize_mix_peak_rms(mix, rng)
    gt_all.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
    return mix, gt_all, {"mode": "v8_fifth_imd_vs_bass", "has_real_bass": has_real_bass, "imd_ghosts": imd_ghosts, "rest_windows_s": []}


def _drill_v8_varispeed_and_5to6trk(bank: Any, seed: int, dur_s: float = 6.0, sr: int = SR_DEFAULT) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """`50%` signed tape-speed varispeed (`-4..-1` & `+1..+4` semis) + `50%` `5-6` track dense wide-stereo mixes."""
    rng = np.random.default_rng(seed)
    if rng.random() < 0.50:
        semis = int(rng.choice([-4, -3, -2, -1, 1, 2, 3, 4], p=[0.18, 0.18, 0.16, 0.12, 0.09, 0.09, 0.09, 0.09]))
        src_dur = dur_s * (2.0 ** (float(semis) / 12.0)) + 0.5
        src_dur = max(4.5, min(9.0, src_dur))
        w0, gt0, _ = v6d.generate_v6_mix(bank, v6d.TRAIN_V6_SYNTH_PROFILES, seed=seed + 11, dur_s=src_dur, sr=sr, dense_poly=True)
        if rng.random() < 0.70:
            w0 = v5d.apply_diffuse_reverb_v5(w0, rt60_s=float(rng.uniform(0.9, 1.8)), wet_db=float(rng.uniform(-9.5, -5.0)), sr=sr, rng=rng)
        w1, gt1 = _apply_signed_varispeed(w0, gt0, semitones=semis, dur_s=dur_s, sr=sr)
        w1 = _normalize_mix_peak_rms(w1, rng)
        return w1, gt1, {"mode": "v8_varispeed_signed", "semitones": semis, "rest_windows_s": []}

    # 5-6 track dense wide-stereo mix (`Offline_5to6Trk` training!)
    n_trks = int(rng.choice([5, 6]))
    root_pc = int(rng.integers(0, 12))
    scale = [0, 2, 4, 5, 7, 9, 11] if rng.random() < 0.5 else [0, 2, 3, 5, 7, 8, 10]
    bpm = float(rng.uniform(78.0, 130.0))
    pans = np.linspace(-0.84, 0.84, n_trks) + rng.uniform(-0.04, 0.04, size=n_trks)
    pans = np.clip(pans, -0.88, 0.88)
    rng.shuffle(pans)
    roles = ["bass", "piano_keys", "strings_choir", "guitar", "brass_wind", "mallet_bell"][:n_trks]
    n_tot = int(round(dur_s * sr))
    mix = np.zeros((n_tot, 2), dtype=np.float32)
    gt_all: List[Dict[str, Any]] = []
    for ti, role in enumerate(roles):
        tid = ti + 1
        pan = float(pans[ti])
        pool = bank.role_to_progs.get(role, bank.all_clean_progs)
        prog = int(pool[int(rng.integers(0, len(pool)))])
        gen_role = "bass" if role == "bass" else ("ultra_slow_pad" if role == "strings_choir" else ("chords" if role in ("piano_keys", "guitar") else "lead"))
        ns_raw = v6d._generate_v6_track_notes(gen_role, root_pc, scale, dur_s, bpm, rng, dense_poly=False)
        nts = [(int(e["pitch_midi"]), float(e["onset_s"]), float(e["offset_s"]), int(rng.integers(68, 110))) for e in ns_raw]
        if not nts:
            continue
        st = _render_sf2_unnorm_notes(bank, prog, nts, dur_s, sr, pan, rng)
        rs = float(np.sqrt(np.mean(st.astype(np.float64) ** 2) + 1e-12))
        if rs > 1e-6:
            gdb = float(rng.uniform(-7.0, -2.0) if role == "strings_choir" else rng.uniform(-3.0, 2.0))
            mix += st * ((0.10 / rs) * (10.0 ** (gdb / 20.0)))
        for p, on_s, off_s, _ in nts:
            gt_all.append({"pitch_midi": p, "onset_s": round(on_s, 4), "offset_s": round(min(dur_s - 0.01, off_s), 4), "track_id": tid, "pan": pan})
    if rng.random() < 0.45:
        mix = v5d.apply_diffuse_reverb_v5(mix, rt60_s=float(rng.uniform(0.7, 1.7)), wet_db=float(rng.uniform(-11.0, -6.5)), sr=sr, rng=rng)
    mix = _normalize_mix_peak_rms(mix, rng)
    gt_all.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
    return mix, gt_all, {"mode": "v8_5to6trk_dense", "n_tracks": n_trks, "rest_windows_s": []}


def generate_v8_rung1_mix(
    bank: Any,
    real_cat: RealCorpusCatalogV8,
    seed: int,
    dur_s: float = 6.0,
    sr: int = SR_DEFAULT,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Balanced `Stage 3.2A Rung 1` training generator (`64%` `v7.4` core anchor + `36%` targeted `D-E125-2/D-E126-5` drills)."""
    rng = np.random.default_rng(seed)
    u = float(rng.random())
    if u < 0.640:
        w, gt, m = v74d.generate_v74_mix(bank, real_cat, seed=seed + 101, dur_s=dur_s, sr=sr)
        m = dict(m, drill_group="v74_core")
        return w, gt, m
    if u < 0.725:
        w, gt, m = _drill_v8_undamped_lpf(bank, seed=seed + 103, dur_s=dur_s, sr=sr)
        return w, gt, dict(m, drill_group="v8_undamped_lpf")
    if u < 0.815:
        w, gt, m = _drill_v8_quiet_sub_bass(bank, seed=seed + 107, dur_s=dur_s, sr=sr)
        return w, gt, dict(m, drill_group="v8_quiet_sub_bass")
    if u < 0.865:
        w, gt, m = _drill_v8_copan_oct_double(bank, seed=seed + 109, dur_s=dur_s, sr=sr)
        return w, gt, dict(m, drill_group="v8_copan_oct_double")
    if u < 0.905:
        w, gt, m = _drill_v8_slapback_vs_restrike(bank, seed=seed + 113, dur_s=dur_s, sr=sr)
        return w, gt, dict(m, drill_group="v8_slapback_vs_restrike")
    if u < 0.935:
        w, gt, m = _drill_v8_perc_bleed_null(bank, seed=seed + 127, dur_s=dur_s, sr=sr)
        return w, gt, dict(m, drill_group="v8_perc_bleed_null")
    if u < 0.965:
        w, gt, m = _drill_v8_fifth_imd_vs_bass(bank, seed=seed + 131, dur_s=dur_s, sr=sr)
        return w, gt, dict(m, drill_group="v8_fifth_imd_vs_bass")
    w, gt, m = _drill_v8_varispeed_and_5to6trk(bank, seed=seed + 137, dur_s=dur_s, sr=sr)
    return w, gt, dict(m, drill_group="v8_varispeed_5to6trk")


# =============================================================================
# 4. `Stage 3.2A` RUNG 2 FROZEN-DETECTION `e_sym` + `sym_conv` CONTRASTIVE GENERATOR
# =============================================================================
def generate_v8_rung2_mix(
    bank: Any,
    real_cat: RealCorpusCatalogV8,
    seed: int,
    dur_s: float = 6.0,
    sr: int = SR_DEFAULT,
    adj_mode: bool = False,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Dedicated `Rung 2` (`D-E127-4`) contrastive generator for `e_sym` + `L<->R`-EVEN `sym_conv` (frozen detection!)."""
    rng = np.random.default_rng(seed)
    u = float(rng.random())
    root_pc = int(rng.integers(0, 12))
    scale = [0, 2, 4, 5, 7, 9, 11] if rng.random() < 0.5 else [0, 2, 3, 5, 7, 8, 10]
    n_tot = int(round(dur_s * sr))

    if adj_mode:
        # Bounded Rung 2-adj: richer 2-hand single-track + balanced wide-pan 2-track & bass+5th anchors!
        # 26% Realistic 2-hand cross-register single-track (LH bass/octaves + independent RH melody/chords -> track_id == 1)
        if u < 0.26:
            pool = (
                bank.role_to_progs.get("piano_keys", bank.all_clean_progs)
                + bank.role_to_progs.get("guitar", [])
                + bank.role_to_progs.get("mallet_bell", [])
            )
            prog = int(pool[int(rng.integers(0, len(pool)))])
            pan = float(rng.uniform(-0.55, 0.55))
            kps = float(rng.uniform(0.000, 0.014))
            nts: List[Tuple[int, float, float, int]] = []
            gt: List[Dict[str, Any]] = []
            # Independent LH bass / 5th accompaniment (MIDI 32..54)
            t_l = float(rng.uniform(0.16, 0.36))
            while t_l < dur_s - 0.55:
                pl = max(32, min(54, 36 + root_pc + int(rng.choice(scale))))
                ndl = float(rng.uniform(0.45, 1.05))
                lh_ps = [pl] + ([pl + 7] if rng.random() < 0.45 else [])
                for px in lh_ps:
                    nts.append((px, t_l, min(dur_s - 0.02, t_l + ndl), int(rng.integers(70, 106))))
                    gt.append({"pitch_midi": px, "onset_s": round(t_l, 4), "offset_s": round(min(dur_s - 0.02, t_l + ndl), 4), "track_id": 1, "pan": pan})
                t_l += ndl + float(rng.uniform(0.06, 0.26))
            # Independent RH melody / 2-3 note chords (MIDI 58..86)
            t_r = float(rng.uniform(0.18, 0.44))
            while t_r < dur_s - 0.45:
                pr = max(58, min(84, 62 + root_pc + int(rng.choice(scale))))
                ndr = float(rng.uniform(0.26, 0.62))
                rh_ps = [pr]
                if rng.random() < 0.55:
                    rh_ps.append(min(88, pr + int(rng.choice([3, 4, 7]))))
                if rng.random() < 0.25:
                    rh_ps.append(min(90, pr + int(rng.choice([7, 10, 12]))))
                for px in sorted(set(rh_ps)):
                    nts.append((px, t_r, min(dur_s - 0.02, t_r + ndr), int(rng.integers(72, 112))))
                    gt.append({"pitch_midi": px, "onset_s": round(t_r, 4), "offset_s": round(min(dur_s - 0.02, t_r + ndr), 4), "track_id": 1, "pan": pan})
                t_r += ndr + float(rng.uniform(0.06, 0.24))
            mix = _render_sf2_unnorm_notes(bank, prog, nts, dur_s, sr, pan, rng, key_pan_slope=kps)
            if rng.random() < 0.40:
                mix = v5d.apply_diffuse_reverb_v5(mix, rt60_s=float(rng.uniform(0.5, 1.1)), wet_db=float(rng.uniform(-14.0, -9.0)), sr=sr, rng=rng)
            mix = _normalize_mix_peak_rms(mix, rng)
            gt.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
            return mix, gt, {"mode": "r2_single_2hand", "drill_group": "r2_single_2hand", "rest_windows_s": []}

        # 10% Linked single-gesture stacks (M3_05) & rolled chords (M9_06) -> track_id == 1
        if u < 0.36:
            is_roll = bool(rng.random() < 0.50)
            pan = float(rng.uniform(-0.60, 0.60))
            gt = []
            mix = np.zeros((n_tot, 2), dtype=np.float32)
            if is_roll:
                pool = bank.role_to_progs.get("piano_keys", bank.all_clean_progs) + bank.role_to_progs.get("guitar", [])
                prog = int(pool[int(rng.integers(0, len(pool)))])
                nts = []
                for t0 in np.arange(0.25, dur_s - 0.85, float(rng.uniform(0.90, 1.25))):
                    base = 48 + root_pc
                    ch_p = [base, base + 4, base + 7, base + 12, base + 16]
                    stag = float(rng.uniform(0.020, 0.075))
                    nd = float(rng.uniform(0.45, 0.80))
                    for ci, p_x in enumerate(ch_p):
                        on_i = float(t0) + ci * stag
                        off_i = min(dur_s - 0.02, float(t0) + nd + 0.15)
                        nts.append((p_x, on_i, off_i, int(rng.integers(74, 108))))
                        gt.append({"pitch_midi": p_x, "onset_s": round(on_i, 4), "offset_s": round(off_i, 4), "track_id": 1, "pan": pan})
                mix = _render_sf2_unnorm_notes(bank, prog, nts, dur_s, sr, pan, rng, key_pan_slope=0.010)
            else:
                p1 = int(bank.all_clean_progs[int(rng.integers(0, len(bank.all_clean_progs)))])
                p2 = int(bank.all_clean_progs[int(rng.integers(0, len(bank.all_clean_progs)))])
                nts = []
                for t0 in np.arange(0.25, dur_s - 0.70, float(rng.uniform(0.65, 1.05))):
                    p_x = 50 + root_pc + int(rng.choice(scale))
                    nd = float(rng.uniform(0.35, 0.65))
                    nts.append((p_x, float(t0), float(t0) + nd, 95))
                    gt.append({"pitch_midi": p_x, "onset_s": round(float(t0), 4), "offset_s": round(float(t0) + nd, 4), "track_id": 1, "pan": pan})
                s1 = _render_sf2_unnorm_notes(bank, p1, nts, dur_s, sr, pan, rng)
                s2 = _render_sf2_unnorm_notes(bank, p2, nts, dur_s, sr, pan, rng)
                r1 = float(np.sqrt(np.mean(s1.astype(np.float64) ** 2) + 1e-12))
                r2 = float(np.sqrt(np.mean(s2.astype(np.float64) ** 2) + 1e-12))
                if r1 > 1e-6: mix += s1 * (0.10 / r1)
                if r2 > 1e-6: mix += s2 * (0.08 / r2)
            mix = _normalize_mix_peak_rms(mix, rng)
            gt.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
            return mix, gt, {"mode": "r2_linked_or_rolled", "drill_group": "r2_linked_or_rolled", "rest_windows_s": []}

        # 20% Co-panned distinct-timbre 2-track negative pairs (`|pan1 - pan2| <= 0.08`, incl. polyphonic chords!)
        if u < 0.56:
            role_pairs = [
                ("piano_keys", "brass_wind"), ("guitar", "strings_choir"), ("bass", "piano_keys"),
                ("brass_wind", "mallet_bell"), ("guitar", "brass_wind"), ("organ", "guitar"), ("strings_choir", "piano_keys"),
            ]
            r1, r2 = role_pairs[int(rng.integers(0, len(role_pairs)))]
            pool1 = bank.role_to_progs.get(r1, bank.all_clean_progs)
            pool2 = bank.role_to_progs.get(r2, bank.all_clean_progs)
            prog1 = int(pool1[int(rng.integers(0, len(pool1)))])
            prog2 = int(pool2[int(rng.integers(0, len(pool2)))])
            pan0 = float(rng.uniform(-0.72, 0.72))
            pan1 = pan0
            pan2 = float(np.clip(pan0 + float(rng.uniform(-0.07, 0.07)), -0.85, 0.85))
            mix = np.zeros((n_tot, 2), dtype=np.float32)
            gt = []
            for ti, (prog, pan, reg, poly_p) in enumerate(((prog1, pan1, 46, 0.40), (prog2, pan2, 60, 0.35))):
                nts = []
                t_c = float(rng.uniform(0.18, 0.45)) + 0.14 * ti
                while t_c < dur_s - 0.50:
                    nd = float(rng.uniform(0.30, 0.72))
                    p_x = max(30, min(84, reg + root_pc + int(rng.choice(scale))))
                    ps_ev = [p_x] + ([min(88, p_x + int(rng.choice([4, 7])))] if rng.random() < poly_p else [])
                    for px in ps_ev:
                        nts.append((px, t_c, t_c + nd, int(rng.integers(76, 112))))
                        gt.append({"pitch_midi": px, "onset_s": round(t_c, 4), "offset_s": round(t_c + nd, 4), "track_id": ti + 1, "pan": pan})
                    t_c += nd + float(rng.uniform(0.08, 0.28))
                st = _render_sf2_unnorm_notes(bank, prog, nts, dur_s, sr, pan, rng)
                rs = float(np.sqrt(np.mean(st.astype(np.float64) ** 2) + 1e-12))
                if rs > 1e-6:
                    mix += st * (0.12 / rs)
            mix = _normalize_mix_peak_rms(mix, rng)
            gt.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
            return mix, gt, {"mode": "r2_copan_distinct", "drill_group": "r2_copan_distinct", "rest_windows_s": []}

        # 12% Co-panned independent AM/FM modulation (`M9_04` — disjoint rates from eval 4.0 vs 6.7 Hz!)
        if u < 0.68:
            pan0 = float(rng.uniform(-0.65, 0.65))
            r_lo = float(rng.uniform(2.8, 3.6))
            r_hi = float(rng.choice([5.6, 6.1, 7.4, 8.1]))
            mix = np.zeros((n_tot, 2), dtype=np.float32)
            gt = []
            for ti, (rate, reg) in enumerate(((r_lo, 52), (r_hi, 64))):
                nts_m = []
                t_c = 0.22 + 0.18 * ti
                while t_c < dur_s - 0.90:
                    nd = float(rng.uniform(0.85, 1.45))
                    p_x = reg + root_pc + int(rng.choice(scale))
                    nts_m.append((p_x, t_c, t_c + nd, 0.85))
                    gt.append({"pitch_midi": p_x, "onset_s": round(t_c, 4), "offset_s": round(t_c + nd, 4), "track_id": ti + 1, "pan": pan0})
                    t_c += nd + float(rng.uniform(0.18, 0.35))
                mix += _render_amfm_modulated_stem(
                    nts_m, dur_s, sr, am_hz=rate, fm_hz=rate,
                    am_depth=float(rng.uniform(0.28, 0.48)), fm_cents=float(rng.uniform(18.0, 38.0)),
                    timbre_seed=seed + 200 + ti, pan=pan0,
                ) * 0.12
            mix = _normalize_mix_peak_rms(mix, rng)
            gt.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
            return mix, gt, {"mode": "r2_copan_amfm", "drill_group": "r2_copan_amfm", "rest_windows_s": []}

        # 14% Explicit wide-pan 2-track protection anchors (`|pan1 - pan2| >= 0.70`, same-family + bass+5th!)
        if u < 0.82:
            if rng.random() < 0.45:
                # Wide-panned distorted guitar 5ths + real bass (protects BassPlusFifth ARI=1.0!)
                g_pool = bank.role_to_progs.get("guitar", bank.all_clean_progs)
                b_pool = bank.role_to_progs.get("bass", bank.all_clean_progs)
                prog_g = int(g_pool[int(rng.integers(0, len(g_pool)))])
                prog_b = int(b_pool[int(rng.integers(0, len(b_pool)))])
                pan_g = float(rng.uniform(0.38, 0.78)) * (1.0 if rng.random() < 0.5 else -1.0)
                pan_b = -pan_g * float(rng.uniform(0.75, 1.0))
                nts_g, nts_b, gt = [], [], []
                t_c = float(rng.uniform(0.20, 0.45))
                while t_c < dur_s - 0.55:
                    p = int(rng.integers(46, 65))
                    nd = float(rng.uniform(0.32, 0.78))
                    vel = int(rng.integers(86, 118))
                    nts_g.append((p, t_c, t_c + nd, vel))
                    nts_g.append((p + 7, t_c, t_c + nd, max(76, vel - 4)))
                    nts_b.append((p - 12, t_c, t_c + nd, int(rng.integers(84, 114))))
                    gt.append({"pitch_midi": p, "onset_s": round(t_c, 4), "offset_s": round(t_c + nd, 4), "track_id": 1, "pan": pan_g})
                    gt.append({"pitch_midi": p + 7, "onset_s": round(t_c, 4), "offset_s": round(t_c + nd, 4), "track_id": 1, "pan": pan_g})
                    gt.append({"pitch_midi": p - 12, "onset_s": round(t_c, 4), "offset_s": round(t_c + nd, 4), "track_id": 2, "pan": pan_b})
                    t_c += nd + float(rng.uniform(0.14, 0.34))
                st_g = _render_sf2_unnorm_notes(bank, prog_g, nts_g, dur_s, sr, pan_g, rng)
                st_g = v6d._apply_overdrive_cab(st_g, drive_db=float(rng.uniform(12.0, 22.0)), cab_fc_hz=float(rng.uniform(2800.0, 5200.0)), sr=sr)
                st_b = _render_sf2_unnorm_notes(bank, prog_b, nts_b, dur_s, sr, pan_b, rng)
                rg = float(np.sqrt(np.mean(st_g.astype(np.float64) ** 2) + 1e-12))
                rb = float(np.sqrt(np.mean(st_b.astype(np.float64) ** 2) + 1e-12))
                mix = (st_g * (0.12 / max(rg, 1e-6))) + (st_b * (0.10 / max(rb, 1e-6)))
            else:
                # Wide-panned 2-track pairs (50% SAME instrument family -> forces e_anti preservation over e_sym!)
                same_fam = bool(rng.random() < 0.55)
                fams = ["piano_keys", "guitar", "strings_choir", "brass_wind", "organ", "mallet_bell"]
                f1 = fams[int(rng.integers(0, len(fams)))]
                f2 = f1 if same_fam else fams[int(rng.integers(0, len(fams)))]
                pool1 = bank.role_to_progs.get(f1, bank.all_clean_progs)
                pool2 = bank.role_to_progs.get(f2, bank.all_clean_progs)
                prog1 = int(pool1[int(rng.integers(0, len(pool1)))])
                prog2 = int(pool2[int(rng.integers(0, len(pool2)))])
                pan1 = float(rng.uniform(-0.85, -0.45))
                pan2 = float(rng.uniform(0.45, 0.85))
                if rng.random() < 0.5:
                    pan1, pan2 = pan2, pan1
                mix = np.zeros((n_tot, 2), dtype=np.float32)
                gt = []
                for ti, (prog, pan, reg) in enumerate(((prog1, pan1, 46), (prog2, pan2, 60))):
                    nts = []
                    t_c = float(rng.uniform(0.18, 0.42)) + 0.10 * ti
                    while t_c < dur_s - 0.50:
                        nd = float(rng.uniform(0.32, 0.72))
                        p_x = max(32, min(84, reg + root_pc + int(rng.choice(scale))))
                        nts.append((p_x, t_c, t_c + nd, int(rng.integers(76, 112))))
                        gt.append({"pitch_midi": p_x, "onset_s": round(t_c, 4), "offset_s": round(t_c + nd, 4), "track_id": ti + 1, "pan": pan})
                        t_c += nd + float(rng.uniform(0.12, 0.30))
                    st = _render_sf2_unnorm_notes(bank, prog, nts, dur_s, sr, pan, rng)
                    rs = float(np.sqrt(np.mean(st.astype(np.float64) ** 2) + 1e-12))
                    if rs > 1e-6:
                        mix += st * (0.12 / rs)
            mix = _normalize_mix_peak_rms(mix, rng)
            gt.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
            return mix, gt, {"mode": "r2_anchor_wide2", "drill_group": "r2_anchor_wide2", "rest_windows_s": []}

        # 18% General multi-track anchors (`10%` v7.4 core + `8%` 5-6 track dense wide-stereo!)
        if u < 0.92:
            w, gt, m = v74d.generate_v74_mix(bank, real_cat, seed=seed + 173, dur_s=dur_s, sr=sr)
            return w, gt, dict(m, drill_group="r2_anchor_v74")
        w, gt, m = _drill_v8_varispeed_and_5to6trk(bank, seed=seed + 179, dur_s=dur_s, sr=sr)
        return w, gt, dict(m, drill_group="r2_anchor_5to6")

    # 26% Single-track 2-hand cross-register (M9_05 positive pairs: LH MIDI 33..52 + RH MIDI 62..88 -> track_id == 1!)
    if u < 0.26:
        pool = bank.role_to_progs.get("piano_keys", bank.all_clean_progs) + bank.role_to_progs.get("guitar", [])
        prog = int(pool[int(rng.integers(0, len(pool)))])
        pan = float(rng.uniform(-0.55, 0.55))
        kps = float(rng.uniform(0.008, 0.018))
        nts: List[Tuple[int, float, float, int]] = []
        gt: List[Dict[str, Any]] = []
        for t0 in np.arange(0.20, dur_s - 0.55, float(rng.uniform(0.55, 0.85))):
            pl = max(32, min(52, 36 + root_pc + int(rng.choice(scale))))
            pr = max(62, min(88, 66 + root_pc + int(rng.choice(scale))))
            nd = float(rng.uniform(0.32, 0.65))
            for p_x in (pl, pr):
                nts.append((p_x, float(t0), float(t0) + nd, int(rng.integers(72, 110))))
                gt.append({"pitch_midi": p_x, "onset_s": round(float(t0), 4), "offset_s": round(float(t0) + nd, 4), "track_id": 1, "pan": pan})
        mix = _render_sf2_unnorm_notes(bank, prog, nts, dur_s, sr, pan, rng, key_pan_slope=kps)
        mix = _normalize_mix_peak_rms(mix, rng)
        gt.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
        return mix, gt, {"mode": "r2_single_2hand", "drill_group": "r2_single_2hand", "rest_windows_s": []}

    # 16% Linked single-gesture stacks (M3_05) & rolled chords (M9_06) -> track_id == 1!
    if u < 0.42:
        is_roll = bool(rng.random() < 0.50)
        pan = float(rng.uniform(-0.60, 0.60))
        gt = []
        mix = np.zeros((n_tot, 2), dtype=np.float32)
        if is_roll:
            pool = bank.role_to_progs.get("piano_keys", bank.all_clean_progs) + bank.role_to_progs.get("guitar", [])
            prog = int(pool[int(rng.integers(0, len(pool)))])
            nts = []
            for t0 in np.arange(0.25, dur_s - 0.85, float(rng.uniform(0.90, 1.25))):
                base = 48 + root_pc
                ch_p = [base, base + 4, base + 7, base + 12, base + 16]
                stag = float(rng.uniform(0.020, 0.075))
                nd = float(rng.uniform(0.45, 0.80))
                for ci, p_x in enumerate(ch_p):
                    on_i = float(t0) + ci * stag
                    off_i = min(dur_s - 0.02, float(t0) + nd + 0.15)
                    nts.append((p_x, on_i, off_i, int(rng.integers(74, 108))))
                    gt.append({"pitch_midi": p_x, "onset_s": round(on_i, 4), "offset_s": round(off_i, 4), "track_id": 1, "pan": pan})
            mix = _render_sf2_unnorm_notes(bank, prog, nts, dur_s, sr, pan, rng, key_pan_slope=0.010)
        else:
            # Linked 2-layer unison/octave stack with identical onset/offset/AM -> single track_id == 1!
            p1 = int(bank.all_clean_progs[int(rng.integers(0, len(bank.all_clean_progs)))])
            p2 = int(bank.all_clean_progs[int(rng.integers(0, len(bank.all_clean_progs)))])
            nts = []
            for t0 in np.arange(0.25, dur_s - 0.70, float(rng.uniform(0.65, 1.05))):
                p_x = 50 + root_pc + int(rng.choice(scale))
                nd = float(rng.uniform(0.35, 0.65))
                nts.append((p_x, float(t0), float(t0) + nd, 95))
                gt.append({"pitch_midi": p_x, "onset_s": round(float(t0), 4), "offset_s": round(float(t0) + nd, 4), "track_id": 1, "pan": pan})
            s1 = _render_sf2_unnorm_notes(bank, p1, nts, dur_s, sr, pan, rng)
            s2 = _render_sf2_unnorm_notes(bank, p2, nts, dur_s, sr, pan, rng)
            r1 = float(np.sqrt(np.mean(s1.astype(np.float64) ** 2) + 1e-12))
            r2 = float(np.sqrt(np.mean(s2.astype(np.float64) ** 2) + 1e-12))
            if r1 > 1e-6: mix += s1 * (0.10 / r1)
            if r2 > 1e-6: mix += s2 * (0.08 / r2)
        mix = _normalize_mix_peak_rms(mix, rng)
        gt.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
        return mix, gt, {"mode": "r2_linked_or_rolled", "drill_group": "r2_linked_or_rolled", "rest_windows_s": []}

    # 22% Co-panned distinct-timbre 2-track negative pairs (`|pan1 - pan2| <= 0.06` -> distinct track_id = 1, 2!)
    if u < 0.64:
        role_pairs = [("piano_keys", "brass_wind"), ("guitar", "strings_choir"), ("bass", "piano_keys"), ("brass_wind", "mallet_bell"), ("guitar", "brass_wind")]
        r1, r2 = role_pairs[int(rng.integers(0, len(role_pairs)))]
        pool1 = bank.role_to_progs.get(r1, bank.all_clean_progs)
        pool2 = bank.role_to_progs.get(r2, bank.all_clean_progs)
        prog1 = int(pool1[int(rng.integers(0, len(pool1)))])
        prog2 = int(pool2[int(rng.integers(0, len(pool2)))])
        pan0 = float(rng.uniform(-0.72, 0.72))
        pan1 = pan0
        pan2 = float(np.clip(pan0 + float(rng.uniform(-0.05, 0.05)), -0.85, 0.85))
        mix = np.zeros((n_tot, 2), dtype=np.float32)
        gt = []
        for ti, (prog, pan, reg) in enumerate(((prog1, pan1, 46), (prog2, pan2, 62))):
            nts = []
            t_c = float(rng.uniform(0.18, 0.45)) + 0.12 * ti
            while t_c < dur_s - 0.50:
                nd = float(rng.uniform(0.30, 0.70))
                p_x = max(30, min(86, reg + root_pc + int(rng.choice(scale))))
                nts.append((p_x, t_c, t_c + nd, int(rng.integers(76, 112))))
                gt.append({"pitch_midi": p_x, "onset_s": round(t_c, 4), "offset_s": round(t_c + nd, 4), "track_id": ti + 1, "pan": pan})
                t_c += nd + float(rng.uniform(0.10, 0.28))
            st = _render_sf2_unnorm_notes(bank, prog, nts, dur_s, sr, pan, rng)
            rs = float(np.sqrt(np.mean(st.astype(np.float64) ** 2) + 1e-12))
            if rs > 1e-6:
                mix += st * (0.12 / rs)
        mix = _normalize_mix_peak_rms(mix, rng)
        gt.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
        return mix, gt, {"mode": "r2_copan_distinct", "drill_group": "r2_copan_distinct", "rest_windows_s": []}

    # 18% Co-panned independent AM/FM modulation (`M9_04` — disjoint rates from eval 4.0 vs 6.7 Hz!)
    if u < 0.82:
        pan0 = float(rng.uniform(-0.65, 0.65))
        r_lo = float(rng.uniform(2.8, 3.6))
        r_hi = float(rng.choice([5.6, 6.1, 7.4, 8.1]))
        mix = np.zeros((n_tot, 2), dtype=np.float32)
        gt = []
        for ti, (rate, reg) in enumerate(((r_lo, 52), (r_hi, 64))):
            nts_m = []
            t_c = 0.22 + 0.18 * ti
            while t_c < dur_s - 0.90:
                nd = float(rng.uniform(0.85, 1.45))
                p_x = reg + root_pc + int(rng.choice(scale))
                nts_m.append((p_x, t_c, t_c + nd, 0.85))
                gt.append({"pitch_midi": p_x, "onset_s": round(t_c, 4), "offset_s": round(t_c + nd, 4), "track_id": ti + 1, "pan": pan0})
                t_c += nd + float(rng.uniform(0.18, 0.35))
            mix += _render_amfm_modulated_stem(
                nts_m, dur_s, sr, am_hz=rate, fm_hz=rate,
                am_depth=float(rng.uniform(0.28, 0.48)), fm_cents=float(rng.uniform(18.0, 38.0)),
                timbre_seed=seed + 200 + ti, pan=pan0,
            ) * 0.12
        mix = _normalize_mix_peak_rms(mix, rng)
        gt.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
        return mix, gt, {"mode": "r2_copan_amfm", "drill_group": "r2_copan_amfm", "rest_windows_s": []}

    # 18% Wide & multi-track anchors (`v7.4` + `5-6trk` so separation never over-merges or over-splits!)
    if rng.random() < 0.65:
        w, gt, m = v74d.generate_v74_mix(bank, real_cat, seed=seed + 173, dur_s=dur_s, sr=sr)
        return w, gt, dict(m, drill_group="r2_anchor_v74")
    w, gt, m = _drill_v8_varispeed_and_5to6trk(bank, seed=seed + 179, dur_s=dur_s, sr=sr)
    return w, gt, dict(m, drill_group="r2_anchor_5to6")


# =============================================================================
# 5. DISJOINT WITHIN-TRAIN CHECKPOINT SELECTOR (`VS8`, `GeneralUser-GS` ONLY — `D-E127-2`!)
# =============================================================================
def build_vs8_selection_suite(train_bank: Any, real_cat: RealCorpusCatalogV8, sr: int = SR_DEFAULT) -> List[Dict[str, Any]]:
    """Disjoint within-train checkpoint selector (`0` `TimGM6mb`, `0` `RealHuman_01_16`, `0` `G01..G06`)."""
    items: List[Dict[str, Any]] = []
    # 16 compact v7.4 core anchors (GeneralUser-GS + train synths + train real stems)
    for i in range(16):
        w, gt, m = v74d.generate_v74_mix(train_bank, real_cat, seed=801_000 + i * 37, dur_s=6.0, sr=sr)
        items.append({"clip_id": f"VS8_core_{i+1:02d}", "group": "v74_core", "wav": w, "gt": gt, "sr": sr, "meta": m})
    # 4 each of the 7 targeted Stage 3.2A drills (within-train GeneralUser-GS!)
    drill_builders = [
        ("undamped_lpf", _drill_v8_undamped_lpf),
        ("quiet_sub", _drill_v8_quiet_sub_bass),
        ("copan_oct", _drill_v8_copan_oct_double),
        ("slapback_restrike", _drill_v8_slapback_vs_restrike),
        ("perc_bleed", _drill_v8_perc_bleed_null),
        ("fifth_imd", _drill_v8_fifth_imd_vs_bass),
        ("varispeed_5to6", _drill_v8_varispeed_and_5to6trk),
    ]
    for di, (gname, fn) in enumerate(drill_builders):
        for j in range(4):
            w, gt, m = fn(train_bank, seed=802_000 + di * 500 + j * 41, dur_s=6.0, sr=sr)
            items.append({"clip_id": f"VS8_{gname}_{j+1:02d}", "group": gname, "wav": w, "gt": gt, "sr": sr, "meta": m})
    # 8 Rung-2 contrastive probes (2 single-2hand, 2 linked/rolled, 2 copan-distinct, 2 copan-AMFM)
    for j in range(8):
        # Deterministic seed sweep hitting all 4 Rung-2 branches
        w, gt, m = generate_v8_rung2_mix(train_bank, real_cat, seed=809_000 + j * 97, dur_s=6.0, sr=sr)
        items.append({"clip_id": f"VS8_r2_{j+1:02d}", "group": str(m.get("drill_group", "r2")), "wav": w, "gt": gt, "sr": sr, "meta": m})
    return items


# =============================================================================
# 6. ALL `8` NEW PRE-REGISTERED `D-E125-2` OFFLINE EVAL SUITES (`TimGM6mb` ONLY!)
# =============================================================================
def build_v8_new_eval_suites(val_bank: Any, sr: int = SR_DEFAULT) -> Dict[str, List[Dict[str, Any]]]:
    """Build ALL `8` new pre-registered offline stress + paired positive-control suites (`TimGM6mb` + unseen params ONLY!)."""
    suites: Dict[str, List[Dict[str, Any]]] = {}

    # 1a. Offline_Undamped_LPF_01_08 (2-pole Butterworth smooth damper LPF, sustained patches, TimGM6mb)
    ucl_lpf: List[Dict[str, Any]] = []
    progs_k = val_bank.role_to_progs.get("piano_keys", val_bank.all_clean_progs)
    progs_g = val_bank.role_to_progs.get("guitar", val_bank.all_clean_progs)
    progs_b = val_bank.role_to_progs.get("bass", val_bank.all_clean_progs)
    progs_s = val_bank.role_to_progs.get("strings_choir", val_bank.all_clean_progs)
    progs_o = val_bank.role_to_progs.get("organ", progs_k)
    for i in range(8):
        rng = np.random.default_rng(981_001 + i * 29)
        dur_s = 6.0
        n_tot = int(round(dur_s * sr))
        mix = np.zeros((n_tot, 2), dtype=np.float32)
        gt: List[Dict[str, Any]] = []
        root_pc = (i * 5) % 12
        scale = [0, 2, 4, 5, 7, 9, 11] if i % 2 == 0 else [0, 2, 3, 5, 7, 8, 10]
        p_b = int(progs_o[i % len(progs_o)]) if i % 2 == 0 else int(progs_s[i % len(progs_s)])
        p_u = int(progs_s[(i + 1) % len(progs_s)]) if i % 2 == 0 else int(progs_o[(i + 1) % len(progs_o)])
        for ti, (prog, pan, base) in enumerate(((p_b, -0.50, 40), (p_u, +0.50, 58))):
            nts = []
            t_c = 0.25 + 0.08 * ti
            while t_c < dur_s - 1.05:
                nd = float(rng.uniform(0.22, 0.38))
                p = base + root_pc + int(rng.choice(scale))
                nts.append((p, t_c, t_c + nd, int(rng.integers(82, 112))))
                if ti == 1:
                    nts.append((p + 4, t_c + 0.01, t_c + nd, int(rng.integers(76, 104))))
                t_c += nd + float(rng.uniform(0.55, 0.78))
            st = _render_sf2_unnorm_notes(
                val_bank, prog, nts, dur_s, sr, pan, rng,
                extra_tail_s=float(rng.uniform(0.85, 1.25)), lpf_mode="2pole_eval", knee_s=float(rng.uniform(0.035, 0.060)),
            )
            rs = float(np.sqrt(np.mean(st.astype(np.float64) ** 2) + 1e-12))
            if rs > 1e-6: mix += st * (0.12 / rs)
            for p, on_s, off_s, _ in nts:
                gt.append({"pitch_midi": p, "onset_s": round(on_s, 4), "offset_s": round(off_s, 4), "track_id": ti + 1, "pan": pan})
        gt.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
        ucl_lpf.append({"clip_id": f"UCL_LPF_{i+1:02d}", "group": "undamped_lpf", "wav": _normalize_mix_peak_rms(mix, rng), "gt": gt, "sr": sr, "meta": {}})
    suites["Offline_Undamped_LPF_01_08"] = ucl_lpf

    # 1b. Offline_M204_HoldUnderRelease_01_06 (positive non-regression control for env_C_L & Rung 1b!)
    m204: List[Dict[str, Any]] = []
    for i in range(6):
        rng = np.random.default_rng(981_201 + i * 31)
        dur_s = 6.0; n_tot = int(round(dur_s * sr)); mix = np.zeros((n_tot, 2), dtype=np.float32); gt = []
        root_pc = (i * 7) % 12
        prog_h = int(progs_s[i % len(progs_s)])
        prog_u = int(progs_k[i % len(progs_k)])
        nts_h = [(45 + root_pc, 0.22, 1.95, 92), (50 + root_pc, 2.12, 3.85, 92), (48 + root_pc, 4.02, 5.72, 92)]
        nts_u = [(60 + root_pc + (k % 3) * 4, 0.35 + k * 0.55, 0.58 + k * 0.55, 96) for k in range(9)]
        for ti, (prog, nts, pan) in enumerate(((prog_h, nts_h, -0.50), (prog_u, nts_u, 0.50))):
            st = _render_sf2_unnorm_notes(val_bank, prog, nts, dur_s, sr, pan, rng)
            rs = float(np.sqrt(np.mean(st.astype(np.float64) ** 2) + 1e-12))
            if rs > 1e-6: mix += st * (0.12 / rs)
            for p, on_s, off_s, _ in nts:
                gt.append({"pitch_midi": p, "onset_s": round(on_s, 4), "offset_s": round(off_s, 4), "track_id": ti + 1, "pan": pan})
        gt.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
        m204.append({"clip_id": f"M204_HoldRel_{i+1:02d}", "group": "m204_hold_rel", "wav": _normalize_mix_peak_rms(mix, rng), "gt": gt, "sr": sr, "meta": {}})
    suites["Offline_M204_HoldUnderRelease_01_06"] = m204

    # 1c. Offline_M805_VibratoNoChatter_01_06 (sustained +-26..42 ct musical vibrato checking chatter_fp == 0!)
    m805: List[Dict[str, Any]] = []
    for i in range(6):
        rng = np.random.default_rng(981_401 + i * 37)
        dur_s = 6.0; gt = []
        p1 = 54 + (i * 3) % 12; p2 = p1 + 7
        nts_v = [(p1, 0.30, 2.60, 0.85), (p2, 3.00, 5.40, 0.85)]
        for p, on_s, off_s, _ in nts_v:
            gt.append({"pitch_midi": p, "onset_s": on_s, "offset_s": off_s, "track_id": 1, "pan": 0.0})
        w_v = _render_amfm_modulated_stem(
            nts_v, dur_s, sr, am_hz=5.4, fm_hz=5.4, am_depth=0.14, fm_cents=float(26.0 + 3.2 * i),
            timbre_seed=981_450 + i, pan=0.0,
        )
        m805.append({"clip_id": f"M805_Vib_{i+1:02d}", "group": "m805_vibrato", "wav": _normalize_mix_peak_rms(w_v, rng), "gt": gt, "sr": sr, "meta": {}})
    suites["Offline_M805_VibratoNoChatter_01_06"] = m805

    # 2a. Offline_M5_Slapback_01_08 (exact eval delays: 180 ms mono, 375 ms ping-pong, 210 ms mono, 320 ms ping-pong!)
    m5_slap: List[Dict[str, Any]] = []
    eval_delays = [(0.180, False), (0.375, True), (0.210, False), (0.320, True), (0.180, True), (0.375, False), (0.210, True), (0.320, False)]
    for i, (d_s, pp) in enumerate(eval_delays):
        rng = np.random.default_rng(982_001 + i * 29)
        dur_s = 6.0
        prog = int((progs_k if i % 2 == 0 else progs_g)[i % len(progs_k if i % 2 == 0 else progs_g)])
        pan = -0.55 if pp else 0.0
        nts = []; gt = []
        p_seq = [52, 57, 60, 64, 55]
        for k in range(5):
            on_s = 0.30 + k * 1.05
            off_s = on_s + 0.14
            p = p_seq[k] + (i % 5)
            nts.append((p, on_s, off_s, 102))
            gt.append({"pitch_midi": p, "onset_s": round(on_s, 4), "offset_s": round(off_s, 4), "track_id": 1, "pan": pan})
        st = _render_sf2_unnorm_notes(val_bank, prog, nts, dur_s, sr, pan, rng)
        w_d = _apply_damped_slapback_delay(st, delay_s=d_s, feedback=0.34, wet_mix=0.48, lpf_hz=2600.0, sr=sr, ping_pong=pp)
        m5_slap.append({"clip_id": f"M5_Slap_{int(d_s*1000)}ms_{'PP' if pp else 'MN'}_{i+1:02d}", "group": "m5_slapback", "wav": _normalize_mix_peak_rms(w_d, rng), "gt": gt, "sr": sr, "meta": {"delay_s": d_s, "ping_pong": pp}})
    suites["Offline_M5_Slapback_01_08"] = m5_slap

    # 2b. Offline_M706_FastRestrike_01_06 (positive control: 100..400 ms IOI real restrikes `ffff`/`ffmf`!)
    m706: List[Dict[str, Any]] = []
    eval_iois = [0.110, 0.145, 0.180, 0.240, 0.320, 0.380]
    for i, ioi in enumerate(eval_iois):
        rng = np.random.default_rng(982_401 + i * 31)
        dur_s = 6.0
        prog = int((progs_k if i % 2 == 0 else progs_g)[i % len(progs_k if i % 2 == 0 else progs_g)])
        nts = []; gt = []
        t_c = 0.30
        for blk in range(3):
            p = 55 + (i * 3 + blk * 5) % 19
            for ri in range(4):
                if t_c >= dur_s - 0.25: break
                nd = min(ioi * 0.72, 0.16)
                vel = 112 if ri != 2 else 82  # ffmf dynamic accent
                nts.append((p, t_c, t_c + nd, vel))
                gt.append({"pitch_midi": p, "onset_s": round(t_c, 4), "offset_s": round(t_c + nd, 4), "track_id": 1, "pan": 0.0})
                t_c += ioi
            t_c += 0.45
        st = _render_sf2_unnorm_notes(val_bank, prog, nts, dur_s, sr, 0.0, rng)
        m706.append({"clip_id": f"M706_Restrike_{int(ioi*1000)}ms_{i+1:02d}", "group": "m706_restrike", "wav": _normalize_mix_peak_rms(st, rng), "gt": gt, "sr": sr, "meta": {"ioi_s": ioi}})
    suites["Offline_M706_FastRestrike_01_06"] = m706

    # 3. Offline_M710_PercBleed_01_08 (4 pure perc/kick/sub-A0 rumble nulls + 4 music+perc bleed clips!)
    m710: List[Dict[str, Any]] = []
    for i in range(8):
        rng = np.random.default_rng(983_001 + i * 37)
        dur_s = 6.0
        pw, ptimes = _synth_perc_bleed_events(dur_s, sr, rng, include_sub_kick=True)
        if i < 4:
            m710.append({"clip_id": f"M710_PercNull_{i+1:02d}", "group": "m710_perc_null", "wav": _normalize_mix_peak_rms(pw, rng, 0.07, 0.15), "gt": [], "sr": sr, "meta": {"is_pure_null": True, "perc_times": ptimes}})
        else:
            prog = int(progs_k[i % len(progs_k)])
            nts = [(57 + (k % 4) * 3, 0.35 + k * 0.85, 0.75 + k * 0.85, 96) for k in range(6)]
            st = _render_sf2_unnorm_notes(val_bank, prog, nts, dur_s, sr, 0.30, rng)
            rm = float(np.sqrt(np.mean(st.astype(np.float64) ** 2) + 1e-12))
            rp = float(np.sqrt(np.mean(pw.astype(np.float64) ** 2) + 1e-12))
            w_m = st + pw * (rm * 0.55 / max(rp, 1e-6))
            gt = [{"pitch_midi": p, "onset_s": round(on_s, 4), "offset_s": round(off_s, 4), "track_id": 1, "pan": 0.30} for p, on_s, off_s, _ in nts]
            m710.append({"clip_id": f"M710_PercBleed_{i+1:02d}", "group": "m710_perc_bleed", "wav": _normalize_mix_peak_rms(w_m, rng), "gt": gt, "sr": sr, "meta": {"is_pure_null": False, "perc_times": ptimes}})
    suites["Offline_M710_PercBleed_01_08"] = m710

    # 4a. Offline_R005_FifthIMD_01_08 (disjoint arctan+cubic saturator on [p, p+7] measuring ghost p-12 FPs!)
    r005: List[Dict[str, Any]] = []
    for i in range(8):
        rng = np.random.default_rng(984_001 + i * 41)
        dur_s = 6.0
        prog = int(progs_g[i % len(progs_g)])
        nts = []; gt = []; ghost_p = []
        for k in range(5):
            p = 48 + ((i * 2 + k * 3) % 15)
            on_s = 0.25 + k * 1.05; off_s = on_s + 0.65
            nts.extend([(p, on_s, off_s, 108), (p + 7, on_s, off_s, 104)])
            gt.extend([
                {"pitch_midi": p, "onset_s": round(on_s, 4), "offset_s": round(off_s, 4), "track_id": 1, "pan": 0.0},
                {"pitch_midi": p + 7, "onset_s": round(on_s, 4), "offset_s": round(off_s, 4), "track_id": 1, "pan": 0.0},
            ])
            ghost_p.append(p - 12)
        st = _render_sf2_unnorm_notes(val_bank, prog, nts, dur_s, sr, 0.0, rng)
        w_sat = _apply_disjoint_eval_tube_imd(st, drive_db=float(11.0 + 0.8 * i), cab_fc_hz=3800.0, sr=sr)
        r005.append({"clip_id": f"R005_FifthIMD_{i+1:02d}", "group": "r005_fifth_imd", "wav": _normalize_mix_peak_rms(w_sat, rng), "gt": gt, "sr": sr, "meta": {"ghost_pitches": ghost_p}})
    suites["Offline_R005_FifthIMD_01_08"] = r005

    # 4b. Offline_BassPlusFifth_01_06 (positive control: REAL [p-12, p, p+7] bass under saturated fifth!)
    b5th: List[Dict[str, Any]] = []
    for i in range(6):
        rng = np.random.default_rng(984_401 + i * 43)
        dur_s = 6.0
        prog_g = int(progs_g[i % len(progs_g)])
        prog_b = int(progs_b[i % len(progs_b)])
        nts_g = []; nts_b = []; gt = []
        for k in range(5):
            p = 50 + ((i * 2 + k * 3) % 13)
            on_s = 0.25 + k * 1.05; off_s = on_s + 0.65
            nts_g.extend([(p, on_s, off_s, 106), (p + 7, on_s, off_s, 102)])
            nts_b.append((p - 12, on_s, off_s, 104))
            gt.extend([
                {"pitch_midi": p - 12, "onset_s": round(on_s, 4), "offset_s": round(off_s, 4), "track_id": 1, "pan": -0.15, "is_bass_root": True},
                {"pitch_midi": p, "onset_s": round(on_s, 4), "offset_s": round(off_s, 4), "track_id": 2, "pan": 0.20},
                {"pitch_midi": p + 7, "onset_s": round(on_s, 4), "offset_s": round(off_s, 4), "track_id": 2, "pan": 0.20},
            ])
        st_g = _apply_disjoint_eval_tube_imd(_render_sf2_unnorm_notes(val_bank, prog_g, nts_g, dur_s, sr, 0.20, rng), drive_db=13.0, cab_fc_hz=3800.0, sr=sr)
        st_b = _render_sf2_unnorm_notes(val_bank, prog_b, nts_b, dur_s, sr, -0.15, rng)
        rg = float(np.sqrt(np.mean(st_g.astype(np.float64) ** 2) + 1e-12))
        rb = float(np.sqrt(np.mean(st_b.astype(np.float64) ** 2) + 1e-12))
        w_m = st_g + st_b * (rg * 0.85 / max(rb, 1e-6))
        gt.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
        b5th.append({"clip_id": f"BassPlusFifth_{i+1:02d}", "group": "bass_plus_fifth", "wav": _normalize_mix_peak_rms(w_m, rng), "gt": gt, "sr": sr, "meta": {}})
    suites["Offline_BassPlusFifth_01_06"] = b5th

    # 5a. Offline_M911_SubA0_01_08 (4 clean-H1 + 4 harmonic-rich MIDI 17..20 probes with upper context!)
    m911: List[Dict[str, Any]] = []
    for i in range(8):
        rng = np.random.default_rng(985_001 + i * 47)
        dur_s = 6.0; n_tot = int(round(dur_s * sr)); mix = np.zeros((n_tot, 2), dtype=np.float32); gt = []
        is_clean = (i < 4)
        sub_pitches = [17, 18, 19, 20, 17, 20] if i % 2 == 0 else [20, 19, 18, 17, 19, 17]
        b_mono = np.zeros(n_tot, dtype=np.float32)
        for k, pm in enumerate(sub_pitches):
            on_s = 0.25 + k * 0.90; off_s = on_s + 0.62
            wn = _render_sub_a0_note(pm, off_s - on_s, sr, rng, clean_h1=is_clean, vel=0.90, atk_s=0.010, rel_s=0.12)
            i0 = int(round(on_s * sr)); i1 = min(n_tot, i0 + len(wn))
            b_mono[i0:i1] += wn[: i1 - i0]
            gt.append({"pitch_midi": pm, "onset_s": round(on_s, 4), "offset_s": round(off_s, 4), "track_id": 1, "pan": -0.20, "is_sub_a0": True})
        rb = float(np.sqrt(np.mean(b_mono.astype(np.float64) ** 2) + 1e-12))
        mix += _pan_stereo(b_mono, -0.20, gain_lin=0.14 / max(rb, 1e-6))
        # Add clean mid-register TimGM6mb chords on Track 2 so model operates in realistic musical context!
        prog_u = int(progs_k[i % len(progs_k)])
        nts_u = [(53 + (k % 3) * 4, 0.35 + k * 0.90, 0.85 + k * 0.90, 82) for k in range(6)]
        st_u = _render_sf2_unnorm_notes(val_bank, prog_u, nts_u, dur_s, sr, +0.45, rng)
        ru = float(np.sqrt(np.mean(st_u.astype(np.float64) ** 2) + 1e-12))
        if ru > 1e-6: mix += st_u * (0.09 / ru)
        for p, on_s, off_s, _ in nts_u:
            gt.append({"pitch_midi": p, "onset_s": round(on_s, 4), "offset_s": round(off_s, 4), "track_id": 2, "pan": 0.45})
        gt.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
        m911.append({"clip_id": f"M911_SubA0_{'cleanH1' if is_clean else 'harmRich'}_{i+1:02d}", "group": "m911_sub_a0", "wav": _normalize_mix_peak_rms(mix, rng), "gt": gt, "sr": sr, "meta": {"is_clean_h1": is_clean}})
    suites["Offline_M911_SubA0_01_08"] = m911

    # 5b. Offline_5to6Trk_01_08 (4 x 5-track + 4 x 6-track dense TimGM6mb mixes!)
    s56: List[Dict[str, Any]] = []
    for i in range(8):
        rng = np.random.default_rng(985_501 + i * 53)
        dur_s = 6.0; n_tot = int(round(dur_s * sr)); mix = np.zeros((n_tot, 2), dtype=np.float32); gt = []
        n_trks = 5 if i < 4 else 6
        root_pc = (i * 5) % 12
        scale = [0, 2, 4, 5, 7, 9, 11] if i % 2 == 0 else [0, 2, 3, 5, 7, 8, 10]
        bpm = float(88.0 + 7.0 * i)
        pans = np.linspace(-0.84, 0.84, n_trks)
        roles = ["bass", "piano_keys", "strings_choir", "guitar", "brass_wind", "mallet_bell"][:n_trks]
        for ti, role in enumerate(roles):
            pool = val_bank.role_to_progs.get(role, val_bank.all_clean_progs)
            prog = int(pool[(i + ti) % len(pool)])
            pan = float(pans[ti])
            gen_r = "bass" if role == "bass" else ("ultra_slow_pad" if role == "strings_choir" else ("chords" if role in ("piano_keys", "guitar") else "lead"))
            ns_r = v6d._generate_v6_track_notes(gen_r, root_pc, scale, dur_s, bpm, rng, dense_poly=False)
            nts = [(int(e["pitch_midi"]), float(e["onset_s"]), float(e["offset_s"]), int(rng.integers(74, 108))) for e in ns_r]
            if not nts: continue
            st = _render_sf2_unnorm_notes(val_bank, prog, nts, dur_s, sr, pan, rng)
            rs = float(np.sqrt(np.mean(st.astype(np.float64) ** 2) + 1e-12))
            if rs > 1e-6: mix += st * (0.095 / rs)
            for p, on_s, off_s, _ in nts:
                gt.append({"pitch_midi": p, "onset_s": round(on_s, 4), "offset_s": round(min(dur_s - 0.01, off_s), 4), "track_id": ti + 1, "pan": pan})
        gt.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
        s56.append({"clip_id": f"Dense{n_trks}Trk_{i+1:02d}", "group": "dense_5to6trk", "wav": _normalize_mix_peak_rms(mix, rng), "gt": gt, "sr": sr, "meta": {"n_tracks": n_trks}})
    suites["Offline_5to6Trk_01_08"] = s56

    # 6a. Offline_OctDoubled_01_08 (co-panned octave doubles testing Pass-2 >= Pass-1 on M50 & upper_oct_rec!)
    oct_d: List[Dict[str, Any]] = []
    for i in range(8):
        rng = np.random.default_rng(986_001 + i * 59)
        dur_s = 6.0; n_tot = int(round(dur_s * sr)); mix = np.zeros((n_tot, 2), dtype=np.float32); gt = []
        root_pc = (i * 3) % 12
        scale = [0, 2, 4, 5, 7, 9, 11]
        pan = float(-0.50 + 0.14 * i)
        prog1 = int(progs_k[i % len(progs_k)])
        prog2 = prog1 if i < 4 else int(progs_g[i % len(progs_g)])
        nts1 = []; nts2 = []
        for k in range(8):
            on_s = 0.22 + k * 0.68; off_s = on_s + 0.45
            pl = 44 + root_pc + scale[k % len(scale)]
            nts1.append((pl, on_s, off_s, 100))
            nts2.append((pl + 12, on_s, off_s, 88))
        for ti, (prog, nts) in enumerate(((prog1, nts1), (prog2, nts2))):
            st = _render_sf2_unnorm_notes(val_bank, prog, nts, dur_s, sr, pan, rng)
            rs = float(np.sqrt(np.mean(st.astype(np.float64) ** 2) + 1e-12))
            if rs > 1e-6: mix += st * ((0.12 if ti == 0 else 0.09) / rs)
            for p, on_s, off_s, _ in nts:
                gt.append({"pitch_midi": p, "onset_s": round(on_s, 4), "offset_s": round(off_s, 4), "track_id": 1 if i < 4 else (ti + 1), "pan": pan, "is_upper_oct": (ti == 1)})
        gt.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
        oct_d.append({"clip_id": f"OctDoubled_{i+1:02d}", "group": "oct_doubled", "wav": _normalize_mix_peak_rms(mix, rng), "gt": gt, "sr": sr, "meta": {}})
    suites["Offline_OctDoubled_01_08"] = oct_d

    # 6b. Offline_M908_UnisonCrossing_01_04 (2 voices at distinct pans crossing through a shared unison pitch!)
    m908: List[Dict[str, Any]] = []
    progs_br = val_bank.role_to_progs.get("brass_wind", val_bank.all_clean_progs)
    for i in range(4):
        rng = np.random.default_rng(986_501 + i * 61)
        dur_s = 6.0; n_tot = int(round(dur_s * sr)); mix = np.zeros((n_tot, 2), dtype=np.float32); gt = []
        base = 56 + i * 2
        line1 = [base - 4, base - 2, base, base + 2, base + 4, base + 5]
        line2 = [base + 4, base + 2, base, base - 2, base - 4, base - 5]
        p1 = int(progs_k[i % len(progs_k)]); p2 = int(progs_br[i % len(progs_br)])
        for ti, (prog, line, pan) in enumerate(((p1, line1, -0.68), (p2, line2, +0.68))):
            nts = [(pm, 0.25 + k * 0.90, 0.85 + k * 0.90, 96) for k, pm in enumerate(line)]
            st = _render_sf2_unnorm_notes(val_bank, prog, nts, dur_s, sr, pan, rng)
            rs = float(np.sqrt(np.mean(st.astype(np.float64) ** 2) + 1e-12))
            if rs > 1e-6: mix += st * (0.12 / rs)
            for pm, on_s, off_s, _ in nts:
                gt.append({"pitch_midi": pm, "onset_s": round(on_s, 4), "offset_s": round(off_s, 4), "track_id": ti + 1, "pan": pan})
        gt.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
        m908.append({"clip_id": f"M908_UnisonCross_{i+1:02d}", "group": "m908_unison_cross", "wav": _normalize_mix_peak_rms(mix, rng), "gt": gt, "sr": sr, "meta": {}})
    suites["Offline_M908_UnisonCrossing_01_04"] = m908

    # 7a. Offline_M904_CoPanAMFM_01_04 (exact 4.0 vs 6.7 Hz AM/FM at matched pan -> k_hat == 2!)
    m904: List[Dict[str, Any]] = []
    for i in range(4):
        rng = np.random.default_rng(987_001 + i * 67)
        dur_s = 6.0; pan0 = float([-0.55, 0.0, 0.55, -0.35][i]); gt = []
        n1 = [(50 + i * 2, 0.25, 1.85, 0.85), (53 + i * 2, 2.15, 3.75, 0.85), (55 + i * 2, 4.05, 5.65, 0.85)]
        n2 = [(62 + i * 2, 0.45, 2.05, 0.85), (65 + i * 2, 2.35, 3.95, 0.85), (67 + i * 2, 4.25, 5.75, 0.85)]
        w1 = _render_amfm_modulated_stem(n1, dur_s, sr, am_hz=4.0, fm_hz=4.0, am_depth=0.40, fm_cents=28.0, timbre_seed=987_100 + i, pan=pan0)
        w2 = _render_amfm_modulated_stem(n2, dur_s, sr, am_hz=6.7, fm_hz=6.7, am_depth=0.40, fm_cents=28.0, timbre_seed=987_200 + i, pan=pan0)
        for ti, nts in enumerate((n1, n2)):
            for p, on_s, off_s, _ in nts:
                gt.append({"pitch_midi": p, "onset_s": on_s, "offset_s": off_s, "track_id": ti + 1, "pan": pan0})
        gt.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
        m904.append({"clip_id": f"M904_CoPanAMFM_{i+1:02d}", "group": "m904_copan_amfm", "wav": _normalize_mix_peak_rms(w1 + w2, rng), "gt": gt, "sr": sr, "meta": {}})
    suites["Offline_M904_CoPanAMFM_01_04"] = m904

    # 7b. Offline_M305_LinkedStack_01_04 (k_hat == 1) & 7c. Offline_M906_RolledChord_01_04 (k_hat == 1)
    m305: List[Dict[str, Any]] = []
    m906: List[Dict[str, Any]] = []
    for i in range(4):
        rng = np.random.default_rng(987_401 + i * 71)
        dur_s = 6.0; pan = float([-0.40, 0.0, 0.40, -0.20][i])
        p1 = int(progs_k[i % len(progs_k)]); p2 = int(progs_s[i % len(progs_s)])
        nts_l = [(52 + (k * 3) % 12, 0.25 + k * 0.90, 0.78 + k * 0.90, 96) for k in range(6)]
        s1 = _render_sf2_unnorm_notes(val_bank, p1, nts_l, dur_s, sr, pan, rng)
        s2 = _render_sf2_unnorm_notes(val_bank, p2, nts_l, dur_s, sr, pan, rng)
        r1 = float(np.sqrt(np.mean(s1.astype(np.float64) ** 2) + 1e-12))
        r2 = float(np.sqrt(np.mean(s2.astype(np.float64) ** 2) + 1e-12))
        w_l = s1 * (0.11 / max(r1, 1e-6)) + s2 * (0.08 / max(r2, 1e-6))
        gt_l = [{"pitch_midi": p, "onset_s": round(on_s, 4), "offset_s": round(off_s, 4), "track_id": 1, "pan": pan} for p, on_s, off_s, _ in nts_l]
        m305.append({"clip_id": f"M305_LinkedStack_{i+1:02d}", "group": "m305_linked", "wav": _normalize_mix_peak_rms(w_l, rng), "gt": gt_l, "sr": sr, "meta": {}})

        # M906 Rolled chord (`30..70 ms` stagger on single instrument -> k_hat == 1!)
        nts_r = []; gt_r = []
        stag = 0.030 + 0.012 * i
        for blk in range(4):
            base = 48 + (i * 2 + blk * 5) % 12
            t0 = 0.30 + blk * 1.35
            for ci, iv in enumerate((0, 4, 7, 11, 14)):
                on_i = t0 + ci * stag; off_i = t0 + 0.95
                nts_r.append((base + iv, on_i, off_i, 94))
                gt_r.append({"pitch_midi": base + iv, "onset_s": round(on_i, 4), "offset_s": round(off_i, 4), "track_id": 1, "pan": pan})
        w_r = _render_sf2_unnorm_notes(val_bank, p1, nts_r, dur_s, sr, pan, rng, key_pan_slope=0.010)
        gt_r.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
        m906.append({"clip_id": f"M906_RolledChord_{i+1:02d}", "group": "m906_rolled", "wav": _normalize_mix_peak_rms(w_r, rng), "gt": gt_r, "sr": sr, "meta": {}})
    suites["Offline_M305_LinkedStack_01_04"] = m305
    suites["Offline_M906_RolledChord_01_04"] = m906

    # 7d. Offline_2TrkWide_01_08 (`max_k = 8` anti-oversplit guard: mean_k_hat <= 2.30!)
    s2w: List[Dict[str, Any]] = []
    for i in range(8):
        rng = np.random.default_rng(987_801 + i * 73)
        dur_s = 6.0; n_tot = int(round(dur_s * sr)); mix = np.zeros((n_tot, 2), dtype=np.float32); gt = []
        root_pc = (i * 5) % 12; scale = [0, 2, 4, 5, 7, 9, 11]
        p1 = int(progs_b[i % len(progs_b)]); p2 = int((progs_k if i % 2 == 0 else progs_g)[i % len(progs_k if i % 2 == 0 else progs_g)])
        for ti, (prog, pan, base) in enumerate(((p1, -0.68, 36), (p2, +0.68, 60))):
            nts = [(base + root_pc + scale[(k + ti) % len(scale)], 0.22 + k * 0.65, 0.68 + k * 0.65, 94) for k in range(8)]
            st = _render_sf2_unnorm_notes(val_bank, prog, nts, dur_s, sr, pan, rng)
            rs = float(np.sqrt(np.mean(st.astype(np.float64) ** 2) + 1e-12))
            if rs > 1e-6: mix += st * (0.12 / rs)
            for p, on_s, off_s, _ in nts:
                gt.append({"pitch_midi": p, "onset_s": round(on_s, 4), "offset_s": round(off_s, 4), "track_id": ti + 1, "pan": pan})
        gt.sort(key=lambda x: (x["onset_s"], x["pitch_midi"]))
        s2w.append({"clip_id": f"Wide2Trk_{i+1:02d}", "group": "wide_2trk", "wav": _normalize_mix_peak_rms(mix, rng), "gt": gt, "sr": sr, "meta": {}})
    suites["Offline_2TrkWide_01_08"] = s2w

    # 8. Offline_Varispeed_Signed_01_08 (4 vs_neg [-4, -3, -2, -3] + 4 vs_pos [+2, +3, +4, +2] on wet 4-track dense mixes!)
    vs_sig: List[Dict[str, Any]] = []
    vs_shifts = [-4, -3, -2, -3, +2, +3, +4, +2]
    for i, sem in enumerate(vs_shifts):
        rng = np.random.default_rng(988_001 + i * 79)
        dur_s = 6.0
        src_dur = max(5.0, min(8.5, dur_s * (2.0 ** (float(sem) / 12.0)) + 0.4))
        w0, gt0, _ = v6d.generate_v6_mix(val_bank, v6d.UNSEEN_VAL_V6_SYNTH_PROFILES, seed=988_200 + i * 17, dur_s=src_dur, sr=sr, mode="hybrid", n_tracks_override=4, dense_poly=True)
        w0 = v5d.apply_diffuse_reverb_v5(w0, rt60_s=1.55, wet_db=-6.5, sr=sr, rng=rng)
        w1, gt1 = _apply_signed_varispeed(w0, gt0, semitones=sem, dur_s=dur_s, sr=sr)
        vs_sig.append({"clip_id": f"Varispeed_{'neg' if sem < 0 else 'pos'}{abs(sem)}_{i+1:02d}", "group": "varispeed_signed", "wav": _normalize_mix_peak_rms(w1, rng), "gt": gt1, "sr": sr, "meta": {"semitones": sem, "is_vs_neg": (sem < 0)}})
    suites["Offline_Varispeed_Signed_01_08"] = vs_sig

    return suites


if __name__ == "__main__":
    import json
    import offline_guard_v126 as og126
    import sf2_real_lab_v4 as sfl

    og126.install_guard_v126(extra_forbidden_tokens=("timgm6mb", "musicnet", ".vst3", "vst3"))
    root = _THIS_DIR.parents[3]
    tb = sfl.load_train_sf2_bank(root)
    rc = RealCorpusCatalogV8(allow_eval_corpora=False)
    print("DISJOINTNESS:", json.dumps(rc.disjointness_receipt()))
    for name, fn in (
        ("rung1_undamped", _drill_v8_undamped_lpf),
        ("rung1_qusub", _drill_v8_quiet_sub_bass),
        ("rung1_oct", _drill_v8_copan_oct_double),
        ("rung1_slap", _drill_v8_slapback_vs_restrike),
        ("rung1_perc", _drill_v8_perc_bleed_null),
        ("rung1_imd", _drill_v8_fifth_imd_vs_bass),
        ("rung1_vs56", _drill_v8_varispeed_and_5to6trk),
    ):
        w, gt, m = fn(tb, seed=88001)
        assert w.shape == (6 * SR_DEFAULT, 2) and np.all(np.isfinite(w))
        print(f"  {name:16s}: notes={len(gt):3d} rms={float(np.sqrt(np.mean(w**2))):.4f} meta={ {k: v for k, v in m.items() if k not in ('neg_echo_events', 'perc_times', 'imd_ghosts')} }")
    for j in range(4):
        w, gt, m = generate_v8_rung2_mix(tb, rc, seed=88100 + j * 13)
        assert w.shape == (6 * SR_DEFAULT, 2) and np.all(np.isfinite(w))
        print(f"  rung2[{j}]: mode={m['mode']:20s} notes={len(gt):3d}")
    print("[v8_data_lab] TRAIN-GUARD SMOKE PASS (timgm6mb + musicnet + .vst3 blocked!)")
