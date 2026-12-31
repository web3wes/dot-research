#!/usr/bin/env python3
"""
Standalone Audio-to-MIDI Transcriber & Pure-DSP Acoustic Hygiene CLI (`dot-research`).

Runs the 100%-synthetic-trained `B4-DA v3` (`StereoHarmNetV7Universal`, MIDI 21..108,
exact `c^0` gain invariance and `L <-> R` stereo equivariance) with the G08 living
survival-threshold sustained-bond decoder (`v6_survival_bond`) and pure-math acoustic
hygiene (`audio_midi_pro.py`), on CPU or CUDA, with zero commercial DAW/VST dependencies.

Usage examples:
  # 1. Polyphonic melodic stem (keys, synth, guitar, strings, vocals, bass):
  python transcribe.py my_keys_stem.wav -o out.mid

  # 2. Bass stem (adds bass pluck-lock & monophonic hygiene):
  python transcribe.py my_bass_stem.wav -o bass.mid --is-bass

  # 3. Drum stem (pure-DSP multi-band GM drum onset transcription, no PyTorch needed):
  python transcribe.py my_drums_stem.wav -o drums.mid --mode drums

  # 4. Clean/verify any existing MIDI against its reference audio (no PyTorch needed):
  python transcribe.py my_stem.wav --clean-only --in-mid raw.mid -o clean.mid

  # 5. Multi-track instrument clustering from stereo panning + timbre embeddings:
  python transcribe.py stereo_duet.wav -o duet.mid --multi-track

Status:
  Early research preview. Default weights (`b4_da_pathc_v3_best.pt`, 39.6 MB) were trained
  exclusively on synthetic + open academic data (0 commercial recordings) and are
  downloaded automatically on first melodic run from the `v0.1.0-preview` GitHub Release
  with strict SHA-256 verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent
DSP_DIR = REPO_ROOT / "dsp_synthesis"
STUDIES_DIR = REPO_ROOT / "research" / "studies"

for _p in (
    DSP_DIR,
    STUDIES_DIR / "G06_H1_v7_real_stems_universal",
    STUDIES_DIR / "G06_H1_v6_universal_leap",
    STUDIES_DIR / "G06_H1_v5_offline_leap",
    STUDIES_DIR / "G06_H1_v31_clean_bridge",
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mido
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR_MODEL = 44100
HOP_S = 0.010
MIDI_LO = 21
N_KEYS = 88

DEFAULT_CKPT_NAME = "b4_da_pathc_v3_best.pt"
DEFAULT_CKPT_URL = (
    "https://github.com/web3wes/dot-research/releases/download/"
    "v0.1.0-preview/b4_da_pathc_v3_best.pt"
)
DEFAULT_CKPT_SHA256 = "1c523eb2ad6534eecabe85e29c93134bbfa146d415ecc51ee93c18fb2f8ba824"

# Stage 4B-1b guarded soft-attack / swell thresholds (0 phantom FPs on reverb rests,
# sidechain pump rebounds, and noise percussion controls).
GUARDED_SOFT_DECODE_CFG: Dict[str, Any] = {
    "soft_on_thr": 0.32,
    "soft_fr_peak": 0.40,
    "soft_fr_hold": 0.26,
    "soft_min_frames": 10,
    "soft_rise_margin": 0.14,
    "soft_pre_max": 0.22,
    "soft_snr_min_db": 5.5,
    "sw_fr_start": 0.34,
    "sw_fr_hold": 0.26,
    "sw_fr_peak": 0.44,
    "sw_min_frames": 18,
    "sw_rise_margin": 0.18,
    "sw_pre_max": 0.16,
    "sw_snr_min_db": 6.0,
    "fr_hold_soft": 0.24,
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _default_cache_dir() -> Path:
    env_override = os.environ.get("DOT_RESEARCH_CACHE")
    if env_override:
        return Path(env_override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg).expanduser() / "dot-research"
    return Path.home() / ".cache" / "dot-research"


def resolve_checkpoint(
    checkpoint_arg: Optional[str],
    *,
    release_url: str = DEFAULT_CKPT_URL,
    expected_sha256: str = DEFAULT_CKPT_SHA256,
    skip_sha_check: bool = False,
) -> Tuple[Path, str]:
    """Return `(local_checkpoint_path, sha256)`, downloading from GitHub Releases if needed."""
    if checkpoint_arg:
        p = Path(checkpoint_arg).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        return p, _sha256_file(p)

    local_cand = REPO_ROOT / "models" / DEFAULT_CKPT_NAME
    if local_cand.is_file():
        sha = _sha256_file(local_cand)
        if skip_sha_check or sha == expected_sha256:
            return local_cand, sha

    cache_path = _default_cache_dir() / "models" / DEFAULT_CKPT_NAME
    if cache_path.is_file():
        sha = _sha256_file(cache_path)
        if skip_sha_check or sha == expected_sha256:
            return cache_path, sha
        print(
            f"[dot-research] Cached checkpoint SHA mismatch ({sha[:12]}... != {expected_sha256[:12]}...); re-downloading.",
            file=sys.stderr,
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".pt.part")
    print(f"[dot-research] Downloading preview weights ({DEFAULT_CKPT_NAME}, ~39.6 MB)...", file=sys.stderr)
    print(f"  URL: {release_url}", file=sys.stderr)

    req = urllib.request.Request(
        release_url,
        headers={"User-Agent": "dot-research-transcribe/0.1.0-preview"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out_f:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            last_pct = -1
            while True:
                buf = resp.read(1 << 18)
                if not buf:
                    break
                out_f.write(buf)
                downloaded += len(buf)
                if total > 0:
                    pct = int((100 * downloaded) // total)
                    if pct >= last_pct + 20 or pct == 100:
                        print(f"  ... {pct}% ({downloaded / 1e6:.1f} / {total / 1e6:.1f} MB)", file=sys.stderr)
                        last_pct = pct
    except (urllib.error.URLError, OSError) as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download default checkpoint from {release_url}: {exc}\n"
            f"You can also download `{DEFAULT_CKPT_NAME}` manually and pass `--checkpoint /path/to/{DEFAULT_CKPT_NAME}`."
        ) from exc

    sha = _sha256_file(tmp_path)
    if (not skip_sha_check) and expected_sha256 and sha != expected_sha256:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Downloaded checkpoint failed SHA-256 verification!\n"
            f"  Expected: {expected_sha256}\n"
            f"  Actual:   {sha}"
        )

    tmp_path.replace(cache_path)
    print(f"[dot-research] Verified SHA-256 ({sha[:16]}...) -> {cache_path}", file=sys.stderr)
    return cache_path, sha


def load_stereo_audio(audio_path: Path, target_sr: int = SR_MODEL) -> Tuple[np.ndarray, int, int]:
    """Load audio preserving native stereo channels and resample cleanly to `target_sr` if needed.

    Returns `(wav_stereo_f64, sr_out, orig_channels)`.
    """
    y, sr_in = sf.read(str(audio_path), dtype="float64", always_2d=True)
    orig_ch = int(y.shape[1])
    if orig_ch == 1:
        y_st = np.column_stack([y[:, 0], y[:, 0]])
    elif orig_ch == 2:
        y_st = y[:, :2].copy()
    else:
        print(
            f"[dot-research] Note: input has {orig_ch} channels; using channels 0..1 for stereo transcription.",
            file=sys.stderr,
        )
        y_st = y[:, :2].copy()

    y_st = np.nan_to_num(y_st, nan=0.0, posinf=0.0, neginf=0.0)
    sr_in = int(sr_in)
    if sr_in != int(target_sr):
        g = math.gcd(sr_in, int(target_sr))
        up = int(target_sr) // g
        down = sr_in // g
        ch_l = resample_poly(y_st[:, 0], up, down)
        ch_r = resample_poly(y_st[:, 1], up, down)
        y_st = np.column_stack([ch_l, ch_r])
        sr_in = int(target_sr)
    return y_st.astype(np.float64, copy=False), sr_in, orig_ch


def _resample_for_tuning(wav_st: np.ndarray, tune_cents: float) -> Tuple[np.ndarray, float]:
    """Shift a detuned stem toward `A4 = 440 Hz` prior to neural inference; returns `(wav_tuned, r_tune)`."""
    if not math.isfinite(tune_cents) or abs(tune_cents) < 6.0:
        return wav_st, 1.0
    r_tune = 2.0 ** (float(tune_cents) / 1200.0)
    n_in = int(wav_st.shape[0])
    n_out = max(128, int(round(n_in * r_tune)))
    x_old = np.linspace(0.0, 1.0, n_in, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
    ch_l = np.interp(x_new, x_old, wav_st[:, 0])
    ch_r = np.interp(x_new, x_old, wav_st[:, 1])
    return np.column_stack([ch_l, ch_r]), float(r_tune)


def _stitch_overlapped_events(
    window_event_lists: Sequence[Sequence[Dict[str, Any]]],
    window_bounds: Sequence[Tuple[float, float]],
    *,
    onset_dedup_tol_s: float = 0.08,
    seam_join_tol_s: float = 0.08,
) -> List[Dict[str, Any]]:
    """Deterministically stitch note events across overlapped macro-windows without chopping sustained chords."""
    if not window_event_lists:
        return []
    merged: List[Dict[str, Any]] = [dict(ev) for ev in window_event_lists[0]]
    for w_idx in range(1, len(window_event_lists)):
        cur_lo, _cur_hi = window_bounds[w_idx]
        _prev_lo, prev_hi = window_bounds[w_idx - 1]
        seam_lo = float(cur_lo)
        seam_hi = float(max(seam_lo, prev_hi))
        has_overlap = (seam_hi - seam_lo) > 1e-3

        by_pitch: Dict[int, List[int]] = {}
        for idx, ev in enumerate(merged):
            if float(ev["offset_s"]) >= seam_lo - seam_join_tol_s:
                by_pitch.setdefault(int(ev["pitch_midi"]), []).append(idx)

        for raw_ev in window_event_lists[w_idx]:
            ev = dict(raw_ev)
            pm = int(ev["pitch_midi"])
            on_b = float(ev["onset_s"])
            off_b = float(ev["offset_s"])
            matched_idx: Optional[int] = None

            if has_overlap and on_b <= seam_hi + seam_join_tol_s:
                for idx in reversed(by_pitch.get(pm) or ()):
                    a = merged[idx]
                    on_a = float(a["onset_s"])
                    off_a = float(a["offset_s"])
                    if abs(on_a - on_b) <= onset_dedup_tol_s:
                        matched_idx = idx
                        break
                    if (
                        off_a >= seam_lo - seam_join_tol_s
                        and on_b <= off_a + seam_join_tol_s
                        and on_b >= on_a - onset_dedup_tol_s
                    ):
                        matched_idx = idx
                        break

            if matched_idx is not None:
                a = merged[matched_idx]
                a["onset_s"] = round(min(float(a["onset_s"]), on_b), 5)
                a["offset_s"] = round(max(float(a["offset_s"]), off_b), 5)
                if "conf" in ev and "conf" in a:
                    a["conf"] = round(max(float(a["conf"]), float(ev["conf"])), 4)
            else:
                new_idx = len(merged)
                merged.append(ev)
                if off_b >= seam_lo - seam_join_tol_s:
                    by_pitch.setdefault(pm, []).append(new_idx)

    merged.sort(key=lambda z: (float(z["onset_s"]), int(z["pitch_midi"]), float(z["offset_s"])))
    return merged


def _decode_v6_notes_k1_exact(
    p_on: np.ndarray,
    p_off: np.ndarray,
    p_fr: np.ndarray,
    s0_med: np.ndarray,
    s0_long: np.ndarray,
    dur_clip: float,
) -> List[Dict[str, Any]]:
    from h1_v31_model import _enforce_structural_invariants_r1, _parabolic_peak_offset
    from h1_v6_model import DECODE_PARAMS_V6, compute_body_measured_snr_db

    on_thr = float(DECODE_PARAMS_V6["on_thr"])
    fr_thr = float(DECODE_PARAMS_V6["fr_thr"])
    off_thr = float(DECODE_PARAMS_V6["off_thr"])
    min_dur_s = float(DECODE_PARAMS_V6["min_dur_s"])
    snr_gate_db = float(DECODE_PARAMS_V6["snr_gate_db"])
    slow_fr_start = float(DECODE_PARAMS_V6["slow_fr_start"])
    slow_fr_peak = float(DECODE_PARAMS_V6["slow_fr_peak"])
    slow_min_frames = int(DECODE_PARAMS_V6["slow_min_frames"])
    slow_rise_margin = float(DECODE_PARAMS_V6["slow_rise_margin"])

    T, n_keys = int(p_on.shape[0]), int(p_on.shape[1])
    raw_events: List[Dict[str, Any]] = []
    dummy_embs: List[np.ndarray] = []
    z_emb = np.zeros(1, dtype=np.float32)

    for ki in range(n_keys):
        on_k = p_on[:, ki]
        off_k = p_off[:, ki]
        fr_k = p_fr[:, ki]

        peaks: List[int] = []
        for t in range(T):
            v = float(on_k[t])
            if v < on_thr:
                continue
            v_l = float(on_k[t - 1]) if t > 0 else -1.0
            v_r = float(on_k[t + 1]) if t + 1 < T else -1.0
            if v >= v_l and v > v_r:
                if float(np.max(fr_k[t : min(T, t + 12)])) >= fr_thr * 0.75:
                    if not peaks:
                        peaks.append(t)
                    else:
                        dt_p = t - peaks[-1]
                        trough = float(np.min(on_k[peaks[-1] : t + 1]))
                        if dt_p >= 6 and trough < 0.45 * min(v, float(on_k[peaks[-1]])):
                            peaks.append(t)
                        elif v > float(on_k[peaks[-1]]):
                            peaks[-1] = t

        t_scan = 0
        while t_scan < T:
            if float(fr_k[t_scan]) >= slow_fr_start and (t_scan == 0 or float(fr_k[t_scan - 1]) < slow_fr_start):
                t_end = t_scan
                while t_end < T and float(fr_k[t_end]) >= 0.44:
                    t_end += 1
                if (t_end - t_scan) >= slow_min_frames and float(np.max(fr_k[t_scan:t_end])) >= slow_fr_peak:
                    if not any(t_scan - 22 <= pk <= min(t_end, t_scan + 16) for pk in peaks):
                        # REDUCTION_OK: axis=100ms_pre_window | risk=short_pre_spike_masked | preserved=framewise_fr_k_and_on_k_peak_pass
                        pre_m = float(np.mean(fr_k[max(0, t_scan - 10) : t_scan])) if t_scan > 0 else 0.0
                        # REDUCTION_OK: axis=160ms_body_window | risk=narrow_dip_masked | preserved=framewise_fr_k_max_and_duration_gate
                        body_m = float(np.mean(fr_k[t_scan : min(t_end, t_scan + 16)]))
                        if (body_m - pre_m) >= slow_rise_margin:
                            w0 = max(0, t_scan - 22)
                            w1 = min(T, min(t_end, t_scan + 10))
                            pk_sub = w0 + int(np.argmax(on_k[w0:w1]))
                            if float(on_k[pk_sub]) >= 0.16:
                                pk_pick = pk_sub
                            else:
                                bt = t_scan
                                while bt > w0 and float(fr_k[bt - 1]) >= 0.25:
                                    bt -= 1
                                pk_pick = bt
                            peaks.append(pk_pick)
                t_scan = max(t_scan + 1, t_end)
            else:
                t_scan += 1
        peaks.sort()

        for pi, t_on in enumerate(peaks):
            dt_on = (
                _parabolic_peak_offset(float(on_k[t_on - 1]), float(on_k[t_on]), float(on_k[t_on + 1]))
                if (0 < t_on < T - 1 and float(on_k[t_on]) >= 0.25)
                else 0.0
            )
            on_s = max(0.0, (float(t_on) + dt_on) * HOP_S)
            t_lim = peaks[pi + 1] if (pi + 1 < len(peaks)) else T
            t_off = t_lim
            min_f = min(t_lim, t_on + max(4, int(round(min_dur_s / HOP_S))))
            low_run = 0
            for t in range(min_f, t_lim):
                vo = float(off_k[t])
                vf = float(fr_k[t])
                vo_l = float(off_k[t - 1]) if t > 0 else -1.0
                vo_r = float(off_k[t + 1]) if t + 1 < T else -1.0
                if vo >= off_thr and vo >= vo_l and vo > vo_r and vf < 0.65:
                    dt_off = _parabolic_peak_offset(vo_l, vo, vo_r) if 0 < t < T - 1 else 0.0
                    t_off = t
                    off_s = min(dur_clip, (float(t) + dt_off) * HOP_S)
                    break
                if vf < fr_thr:
                    low_run += 1
                    if low_run >= 2:
                        t_off = max(min_f, t - 1)
                        off_s = min(dur_clip, float(t_off) * HOP_S)
                        break
                else:
                    low_run = 0
            else:
                off_s = min(dur_clip, float(t_lim) * HOP_S)

            if snr_gate_db > -99.0:
                snr_db = compute_body_measured_snr_db(s0_med, s0_long, ki, t_on, max(t_on + 2, t_off))
                if snr_db < snr_gate_db:
                    continue

            raw_events.append({
                "pitch_midi": int(MIDI_LO + ki),
                "onset_s": float(on_s),
                "offset_s": float(off_s),
                "conf": round(float(max(on_k[t_on], fr_k[min(T - 1, t_on + 2)])), 4),
                "track_id": 1,
            })
            dummy_embs.append(z_emb)

    if not raw_events:
        return []
    clean_ev, _ = _enforce_structural_invariants_r1(raw_events, dummy_embs, min_dur_s=min_dur_s)
    clean_ev.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["offset_s"]))
    return clean_ev


def _decode_v6_guarded_soft_k1(
    p_on: np.ndarray,
    p_off: np.ndarray,
    p_fr: np.ndarray,
    s0_med: np.ndarray,
    s0_long: np.ndarray,
    dur_clip: float,
) -> List[Dict[str, Any]]:
    from h1_v31_model import _enforce_structural_invariants_r1, _parabolic_peak_offset
    from h1_v6_model import DECODE_PARAMS_V6, compute_body_measured_snr_db

    cfg = GUARDED_SOFT_DECODE_CFG
    on_thr = float(DECODE_PARAMS_V6["on_thr"])
    fr_thr = float(DECODE_PARAMS_V6["fr_thr"])
    off_thr = float(DECODE_PARAMS_V6["off_thr"])
    min_dur_s = float(DECODE_PARAMS_V6["min_dur_s"])
    snr_gate_db = float(DECODE_PARAMS_V6["snr_gate_db"])
    slow_fr_start = float(DECODE_PARAMS_V6["slow_fr_start"])
    slow_fr_peak = float(DECODE_PARAMS_V6["slow_fr_peak"])
    slow_min_frames = int(DECODE_PARAMS_V6["slow_min_frames"])
    slow_rise_margin = float(DECODE_PARAMS_V6["slow_rise_margin"])

    soft_on_thr = float(cfg["soft_on_thr"])
    soft_fr_peak = float(cfg["soft_fr_peak"])
    soft_fr_hold = float(cfg["soft_fr_hold"])
    soft_min_frames = int(cfg["soft_min_frames"])
    soft_rise_margin = float(cfg["soft_rise_margin"])
    soft_pre_max = float(cfg["soft_pre_max"])
    soft_snr_min_db = float(cfg["soft_snr_min_db"])
    sw_fr_start = float(cfg["sw_fr_start"])
    sw_fr_hold = float(cfg["sw_fr_hold"])
    sw_fr_peak = float(cfg["sw_fr_peak"])
    sw_min_frames = int(cfg["sw_min_frames"])
    sw_rise_margin = float(cfg["sw_rise_margin"])
    sw_pre_max = float(cfg["sw_pre_max"])
    sw_snr_min_db = float(cfg["sw_snr_min_db"])
    fr_hold_soft = float(cfg["fr_hold_soft"])

    T, n_keys = int(p_on.shape[0]), int(p_on.shape[1])
    raw_events: List[Dict[str, Any]] = []
    dummy_embs: List[np.ndarray] = []
    z_emb = np.zeros(1, dtype=np.float32)

    for ki in range(n_keys):
        on_k = p_on[:, ki]
        off_k = p_off[:, ki]
        fr_k = p_fr[:, ki]

        peaks: List[int] = []
        peak_kind: Dict[int, str] = {}
        for t in range(T):
            v = float(on_k[t])
            if v < on_thr:
                continue
            v_l = float(on_k[t - 1]) if t > 0 else -1.0
            v_r = float(on_k[t + 1]) if t + 1 < T else -1.0
            if v >= v_l and v > v_r:
                if float(np.max(fr_k[t : min(T, t + 12)])) >= fr_thr * 0.75:
                    if not peaks:
                        peaks.append(t)
                    else:
                        dt_p = t - peaks[-1]
                        trough = float(np.min(on_k[peaks[-1] : t + 1]))
                        if dt_p >= 6 and trough < 0.45 * min(v, float(on_k[peaks[-1]])):
                            peaks.append(t)
                        elif v > float(on_k[peaks[-1]]):
                            peaks[-1] = t

        t_scan = 0
        while t_scan < T:
            if float(fr_k[t_scan]) >= slow_fr_start and (t_scan == 0 or float(fr_k[t_scan - 1]) < slow_fr_start):
                t_end = t_scan
                while t_end < T and float(fr_k[t_end]) >= 0.44:
                    t_end += 1
                if (t_end - t_scan) >= slow_min_frames and float(np.max(fr_k[t_scan:t_end])) >= slow_fr_peak:
                    if not any(t_scan - 22 <= pk <= min(t_end, t_scan + 16) for pk in peaks):
                        # REDUCTION_OK: axis=100ms_pre_window | risk=short_pre_spike_masked | preserved=framewise_fr_k_and_survival_bond_pass
                        pre_m = float(np.mean(fr_k[max(0, t_scan - 10) : t_scan])) if t_scan > 0 else 0.0
                        # REDUCTION_OK: axis=160ms_body_window | risk=narrow_dip_masked | preserved=framewise_fr_k_max_and_duration_gate
                        body_m = float(np.mean(fr_k[t_scan : min(t_end, t_scan + 16)]))
                        if (body_m - pre_m) >= slow_rise_margin:
                            w0 = max(0, t_scan - 22)
                            w1 = min(T, min(t_end, t_scan + 10))
                            pk_sub = w0 + int(np.argmax(on_k[w0:w1]))
                            if float(on_k[pk_sub]) >= 0.16:
                                pk_pick = pk_sub
                            else:
                                bt = t_scan
                                while bt > w0 and float(fr_k[bt - 1]) >= 0.25:
                                    bt -= 1
                                pk_pick = bt
                            peaks.append(pk_pick)
                t_scan = max(t_scan + 1, t_end)
            else:
                t_scan += 1

        for t in range(T):
            v = float(on_k[t])
            if v < soft_on_thr or v >= on_thr:
                continue
            v_l = float(on_k[t - 1]) if t > 0 else -1.0
            v_r = float(on_k[t + 1]) if t + 1 < T else -1.0
            if not (v >= v_l and v > v_r):
                continue
            if any(abs(t - pk) <= 14 for pk in peaks):
                continue
            pre_w = fr_k[max(0, t - 14) : max(0, t - 1)]
            # REDUCTION_OK: axis=130ms_pre_window | risk=brief_reverb_bump | preserved=on_k_local_peak_and_snr_gate
            pre_m = float(np.mean(pre_w)) if len(pre_w) else 0.0
            if pre_m >= soft_pre_max:
                continue
            body_sl = fr_k[t : min(T, t + 26)]
            if len(body_sl) < soft_min_frames or float(np.max(body_sl)) < soft_fr_peak:
                continue
            n_hold = int(np.sum(body_sl >= soft_fr_hold))
            # REDUCTION_OK: axis=160ms_body_window | risk=body_dip | preserved=n_hold_frame_count_and_peak_gate
            body_m = float(np.mean(fr_k[t : min(T, t + 16)]))
            if n_hold >= soft_min_frames and (body_m - pre_m) >= soft_rise_margin:
                peaks.append(t)
                peak_kind[t] = "soft_on"

        t_scan = 0
        while t_scan < T:
            if float(fr_k[t_scan]) >= sw_fr_start and (t_scan == 0 or float(fr_k[t_scan - 1]) < sw_fr_start):
                t_end = t_scan
                while t_end < T and float(fr_k[t_end]) >= sw_fr_hold:
                    t_end += 1
                if (t_end - t_scan) >= sw_min_frames and float(np.max(fr_k[t_scan:t_end])) >= sw_fr_peak:
                    if not any(t_scan - 26 <= pk <= min(t_end, t_scan + 20) for pk in peaks):
                        pre_short = fr_k[max(0, t_scan - 12) : t_scan]
                        pre_long = fr_k[max(0, t_scan - 28) : t_scan]
                        # REDUCTION_OK: axis=120ms_pre_window | risk=reverb_rebound | preserved=pre_p90_percentile_and_snr_gate
                        pre_m = float(np.mean(pre_short)) if len(pre_short) else 0.0
                        pre_p90 = float(np.percentile(pre_long, 90)) if len(pre_long) else 0.0
                        # REDUCTION_OK: axis=180ms_body_window | risk=swell_ramp_slope | preserved=framewise_max_and_survival_bond_pass
                        body_m = float(np.mean(fr_k[t_scan : min(t_end, t_scan + 18)]))
                        if pre_m <= sw_pre_max and pre_p90 <= (sw_pre_max + 0.14) and (body_m - pre_m) >= sw_rise_margin:
                            w0 = max(0, t_scan - 20)
                            w1 = min(T, min(t_end, t_scan + 10))
                            pk_sub = w0 + int(np.argmax(on_k[w0:w1]))
                            if float(on_k[pk_sub]) >= 0.16:
                                pk_pick = pk_sub
                            else:
                                bt = t_scan
                                while bt > w0 and float(fr_k[bt - 1]) >= 0.22:
                                    bt -= 1
                                pk_pick = bt
                            peaks.append(pk_pick)
                            peak_kind[pk_pick] = "soft_swell"
                t_scan = max(t_scan + 1, t_end)
            else:
                t_scan += 1

        peaks.sort()
        for pi, t_on in enumerate(peaks):
            pk_k = peak_kind.get(t_on, "v6")
            is_soft = (pk_k != "v6")
            dt_on = (
                _parabolic_peak_offset(float(on_k[t_on - 1]), float(on_k[t_on]), float(on_k[t_on + 1]))
                if (0 < t_on < T - 1 and float(on_k[t_on]) >= 0.25)
                else 0.0
            )
            on_s = max(0.0, (float(t_on) + dt_on) * HOP_S)
            t_lim = peaks[pi + 1] if (pi + 1 < len(peaks)) else T
            t_off = t_lim
            min_f = min(t_lim, t_on + max(4, int(round(min_dur_s / HOP_S))))
            eff_fr_thr = fr_hold_soft if is_soft else fr_thr
            low_run = 0
            for t in range(min_f, t_lim):
                vo = float(off_k[t])
                vf = float(fr_k[t])
                vo_l = float(off_k[t - 1]) if t > 0 else -1.0
                vo_r = float(off_k[t + 1]) if t + 1 < T else -1.0
                if vo >= off_thr and vo >= vo_l and vo > vo_r and vf < 0.65:
                    dt_off = _parabolic_peak_offset(vo_l, vo, vo_r) if 0 < t < T - 1 else 0.0
                    t_off = t
                    off_s = min(dur_clip, (float(t) + dt_off) * HOP_S)
                    break
                if vf < eff_fr_thr:
                    low_run += 1
                    if low_run >= 2:
                        t_off = max(min_f, t - 1)
                        off_s = min(dur_clip, float(t_off) * HOP_S)
                        break
                else:
                    low_run = 0
            else:
                off_s = min(dur_clip, float(t_lim) * HOP_S)

            snr_req = max(
                snr_gate_db,
                soft_snr_min_db if pk_k == "soft_on" else (sw_snr_min_db if pk_k == "soft_swell" else snr_gate_db),
            )
            if snr_req > -99.0:
                snr_db = compute_body_measured_snr_db(s0_med, s0_long, ki, t_on, max(t_on + 2, t_off))
                if snr_db < snr_req:
                    continue

            raw_events.append({
                "pitch_midi": int(MIDI_LO + ki),
                "onset_s": float(on_s),
                "offset_s": float(off_s),
                "conf": round(float(max(on_k[t_on], fr_k[min(T - 1, t_on + 2)])), 4),
                "track_id": 1,
            })
            dummy_embs.append(z_emb)

    if not raw_events:
        return []
    clean_ev, _ = _enforce_structural_invariants_r1(raw_events, dummy_embs, min_dur_s=min_dur_s)
    clean_ev.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["offset_s"]))
    return clean_ev


def _decode_v6_survival_bond_k1(
    p_on: np.ndarray,
    p_off: np.ndarray,
    p_fr: np.ndarray,
    s0_med: np.ndarray,
    s0_long: np.ndarray,
    dur_clip: float,
) -> List[Dict[str, Any]]:
    """G08 Living Survival-Threshold Sustained-Bond Decoder (additive atop `v6_guarded_soft`)."""
    from h1_v31_model import _enforce_structural_invariants_r1, _parabolic_peak_offset
    from h1_v6_model import DECODE_PARAMS_V6, compute_body_measured_snr_db

    base_ev = _decode_v6_guarded_soft_k1(p_on, p_off, p_fr, s0_med, s0_long, dur_clip)
    T, n_keys = int(p_fr.shape[0]), int(p_fr.shape[1])

    bond_hold = 0.30
    bond_peak = 0.46
    bond_p75 = 0.38
    bond_min_frames = 24
    bond_valley_rise = 0.22
    bond_valley_lookback = 80
    bond_snr_min_db = 6.5
    bond_max_decay_db = -4.5
    bond_active_margin_db = 2.0

    cov_by_ki: Dict[int, List[Tuple[int, int]]] = {}
    for ev in base_ev:
        ki = int(ev["pitch_midi"]) - MIDI_LO
        t0 = max(0, int(round(float(ev["onset_s"]) / HOP_S)))
        t1 = min(T, int(round(float(ev["offset_s"]) / HOP_S)))
        cov_by_ki.setdefault(ki, []).append((t0, t1))

    added_ev: List[Dict[str, Any]] = []
    z_emb = np.zeros(1, dtype=np.float32)

    for ki in range(n_keys):
        fr_k = p_fr[:, ki]
        on_k = p_on[:, ki]
        s0_k = s0_med[:, ki]
        covs = cov_by_ki.get(ki, [])

        t = 0
        while t < T:
            if float(fr_k[t]) < bond_hold:
                t += 1
                continue
            t_lo = t
            while t < T and float(fr_k[t]) >= bond_hold:
                t += 1
            t_hi = t
            span = t_hi - t_lo
            if span < bond_min_frames:
                continue

            overlaps_existing = False
            just_after_ended = False
            prev_end_t = -999
            for c0, c1 in covs:
                if min(t_hi, c1) > max(t_lo, c0) - 8:
                    overlaps_existing = True
                    break
                if c1 <= t_lo and (t_lo - c1) <= 45:
                    just_after_ended = True
                    prev_end_t = max(prev_end_t, c1)
            if overlaps_existing:
                continue

            sl_fr = fr_k[t_lo:t_hi]
            pk_fr = float(np.max(sl_fr))
            p75_fr = float(np.percentile(sl_fr, 75))
            if pk_fr < bond_peak or p75_fr < bond_p75:
                continue

            lb_start = max(0, t_lo - bond_valley_lookback)
            if just_after_ended:
                lb_start = max(lb_start, prev_end_t)
            if t_lo > lb_start:
                pre_sl = fr_k[lb_start:t_lo]
                valley_fr = float(np.min(pre_sl))
                valley_idx = lb_start + int(np.argmin(pre_sl))
                if (pk_fr - valley_fr) < bond_valley_rise:
                    continue
                if just_after_ended:
                    e_val = 10.0 * math.log10(max(float(s0_k[valley_idx]), 1e-12))
                    e_plat = 10.0 * math.log10(max(float(np.percentile(s0_k[t_lo:t_hi], 75)), 1e-12))
                    if (e_plat - e_val) < 1.5:
                        continue
            elif t_lo == 0:
                if pk_fr < max(bond_peak, 0.55):
                    continue
            else:
                continue

            snr_db = float(compute_body_measured_snr_db(s0_med, s0_long, ki, t_lo, t_hi))
            if snr_db < bond_snr_min_db:
                continue

            half = max(3, span // 2)
            e_early = 10.0 * math.log10(max(float(np.percentile(s0_k[t_lo : t_lo + half], 75)), 1e-12))
            e_late = 10.0 * math.log10(max(float(np.percentile(s0_k[t_lo + half : t_hi], 75)), 1e-12))
            if (e_late - e_early) < bond_max_decay_db:
                continue

            if t_lo > lb_start:
                e_pre_min = 10.0 * math.log10(max(float(np.percentile(s0_k[lb_start:t_lo], 25)), 1e-12))
                e_body_p75 = 10.0 * math.log10(max(float(np.percentile(s0_k[t_lo:t_hi], 75)), 1e-12))
                if (e_body_p75 - e_pre_min) < bond_active_margin_db:
                    continue

            is_harm_echo = False
            s0_self_p75 = float(np.percentile(s0_k[t_lo:t_hi], 75))
            pk_on_self = float(np.max(on_k[max(0, t_lo - 10) : min(T, t_lo + 12)]))
            if pk_fr < 0.78:
                for d_rel in (-12, -19, -24, +12):
                    p_ki = ki + d_rel
                    if not (0 <= p_ki < n_keys):
                        continue
                    for c0, c1 in cov_by_ki.get(p_ki) or ():
                        ov = min(t_hi, c1) - max(t_lo, c0)
                        if ov >= max(12, int(0.45 * span)):
                            s0_par_p75 = float(np.percentile(s0_med[max(t_lo, c0) : min(t_hi, c1), p_ki], 75))
                            fr_par_p75 = float(np.percentile(p_fr[max(t_lo, c0) : min(t_hi, c1), p_ki], 75))
                            if d_rel < 0 and fr_par_p75 >= p75_fr - 0.05 and s0_par_p75 >= s0_self_p75 * 0.25 and pk_on_self < 0.42:
                                is_harm_echo = True
                                break
                            if d_rel > 0 and s0_par_p75 >= s0_self_p75 * 2.5 and pk_on_self < 0.42:
                                is_harm_echo = True
                                break
                    if is_harm_echo:
                        break
            if is_harm_echo:
                continue

            w0 = max(lb_start, t_lo - 18)
            w1 = min(t_hi, t_lo + 10)
            pk_sub = w0 + int(np.argmax(on_k[w0:w1]))
            if float(on_k[pk_sub]) >= 0.16:
                t_on = pk_sub
            else:
                bt = t_lo
                while bt > w0 and float(fr_k[bt - 1]) >= 0.22:
                    bt -= 1
                t_on = bt

            dt_on = (
                _parabolic_peak_offset(float(on_k[t_on - 1]), float(on_k[t_on]), float(on_k[t_on + 1]))
                if (0 < t_on < T - 1 and float(on_k[t_on]) >= 0.25)
                else 0.0
            )
            on_s = max(0.0, (float(t_on) + dt_on) * HOP_S)
            off_s = min(dur_clip, float(t_hi) * HOP_S)
            if (off_s - on_s) < float(DECODE_PARAMS_V6["min_dur_s"]):
                continue

            added_ev.append({
                "pitch_midi": int(MIDI_LO + ki),
                "onset_s": float(on_s),
                "offset_s": float(off_s),
                "conf": round(float(pk_fr), 4),
                "track_id": 1,
            })
            covs.append((t_on, t_hi))

    if not added_ev:
        return base_ev
    all_ev = list(base_ev) + added_ev
    clean_ev, _ = _enforce_structural_invariants_r1(
        all_ev, [z_emb] * len(all_ev), min_dur_s=float(DECODE_PARAMS_V6["min_dur_s"])
    )
    clean_ev.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["offset_s"]))
    return clean_ev


def _run_b4_segment_probs(
    model: Any,
    wav_stereo: np.ndarray,
    device: Any,
    *,
    chunk_s: float = 12.0,
    long_chunk_s: float = 6.0,
    long_overlap_s: float = 1.2,
) -> Optional[Dict[str, Any]]:
    import torch

    w = np.asarray(wav_stereo, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] != 2 or w.shape[0] < 128 or float(np.max(np.abs(w))) <= 1e-10:
        return None
    # REDUCTION_OK: axis=segment_rms_scalar | risk=absolute_level_discarded_in_nn_input | preserved=unscaled_wav_st_used_for_hygiene_and_velocity_and_separate_LR_preserved
    rms = math.sqrt(0.5 * (float(np.mean(w[:, 0] ** 2)) + float(np.mean(w[:, 1] ** 2))))
    if rms <= 1e-10:
        return None
    w_norm = (w / rms).astype(np.float32)

    with torch.no_grad():
        wt = torch.from_numpy(w_norm).unsqueeze(0).to(device)
        xs, xa, s0a = model.frontend.extract(wt)
        T = int(xs.shape[2])
        short_f = int(round(float(chunk_s) / HOP_S))
        if T <= short_f:
            out = model.forward_features(xs, xa)
            p_on = torch.sigmoid(out["onset_logit"][0]).cpu().numpy()
            p_off = torch.sigmoid(out["offset_logit"][0]).cpu().numpy()
            p_fr = torch.sigmoid(out["frame_logit"][0]).cpu().numpy()
            emb_t = out["track_emb"][0].cpu().numpy()
            del out
        else:
            cf = int(round(float(long_chunk_s) / HOP_S))
            of = int(round(float(long_overlap_s) / HOP_S))
            step_f = max(120, cf - 2 * of)
            p_on = np.zeros((T, N_KEYS), dtype=np.float32)
            p_off = np.zeros((T, N_KEYS), dtype=np.float32)
            p_fr = np.zeros((T, N_KEYS), dtype=np.float32)
            emb_t = np.zeros((T, N_KEYS, int(model.n_emb_sym + model.n_emb_anti)), dtype=np.float32)
            wt_arr = np.zeros((T, 1), dtype=np.float32)
            s_i = 0
            while s_i < T:
                e_i = min(T, s_i + cf)
                oc = model.forward_features(xs[:, :, s_i:e_i, :], xa[:, :, s_i:e_i, :])
                L_c = e_i - s_i
                wc = np.ones((L_c, 1), dtype=np.float32)
                if s_i > 0:
                    r = min(of, L_c // 2)
                    wc[:r, 0] = np.linspace(0.05, 1.0, r, dtype=np.float32)
                if e_i < T:
                    r = min(of, L_c // 2)
                    wc[-r:, 0] = np.linspace(1.0, 0.05, r, dtype=np.float32)
                p_on[s_i:e_i] += wc * torch.sigmoid(oc["onset_logit"][0]).cpu().numpy()
                p_off[s_i:e_i] += wc * torch.sigmoid(oc["offset_logit"][0]).cpu().numpy()
                p_fr[s_i:e_i] += wc * torch.sigmoid(oc["frame_logit"][0]).cpu().numpy()
                emb_t[s_i:e_i] += wc[:, :, None] * oc["track_emb"][0].cpu().numpy()
                wt_arr[s_i:e_i] += wc
                del oc
                if e_i >= T:
                    break
                s_i += step_f
            p_on /= np.maximum(wt_arr, 1e-6)
            p_off /= np.maximum(wt_arr, 1e-6)
            p_fr /= np.maximum(wt_arr, 1e-6)
            emb_t /= np.maximum(wt_arr[:, :, None], 1e-6)
            emb_t /= np.maximum(np.linalg.norm(emb_t, axis=-1, keepdims=True), 1e-6)
        s0_med = s0a[0, 1].cpu().numpy()
        s0_long = s0a[0, 2].cpu().numpy()
        del wt, xs, xa, s0a

    return {
        "p_on": p_on,
        "p_off": p_off,
        "p_fr": p_fr,
        "emb_t": emb_t,
        "s0_med": s0_med,
        "s0_long": s0_long,
        "dur_s": float(w.shape[0]) / float(SR_MODEL),
    }


def _trim_decaying_m2_tail_leaks(
    notes: List[Dict[str, Any]],
    ref_stereo: np.ndarray,
    sr: int,
    tune_st: float = 0.0,
) -> Tuple[List[Dict[str, Any]], int]:
    """Trim decaying minor-2nd tail overhangs while protecting balanced simultaneous `Maj7`/`add9` clusters."""
    import audio_midi_pro as _amp

    notes.sort(key=lambda z: (float(z["start"]), int(z["pitch"])))
    n_trimmed = 0
    for i_a, na in enumerate(notes):
        st_a, en_a, p_a = float(na["start"]), float(na["end"]), int(na["pitch"])
        dur_a = en_a - st_a
        if dur_a < 0.08:
            continue
        new_en = en_a
        for j_b in range(i_a + 1, len(notes)):
            nb = notes[j_b]
            st_b, en_b = float(nb["start"]), float(nb["end"])
            if st_b >= new_en - 0.044:
                break
            if st_b < st_a + 0.055:
                continue
            if abs(int(nb["pitch"]) - p_a) == 1:
                ov_t1 = min(new_en, en_b)
                ov_ab = ov_t1 - st_b
                if ov_ab < 0.045:
                    continue
                dur_min_ab = max(0.05, min(dur_a, en_b - st_b))
                is_tail_ab = ((st_b - st_a) > 0.180) and (ov_ab < 0.55 * dur_min_ab)
                if is_tail_ab:
                    do_trim = True
                elif len(ref_stereo) >= 512:
                    av = 1 if int(nb["pitch"]) > p_a else -1
                    h1_ons, _ = _amp._nb_f0_h2_signal_db(
                        ref_stereo, sr, p_a, st_a, min(en_a, st_a + 0.14), tune_st,
                        scan_cents=24.0, avoid_dir=av,
                    )
                    h1_ov, h2_ov = _amp._nb_f0_h2_signal_db(
                        ref_stereo, sr, p_a, st_b, ov_t1, tune_st,
                        scan_cents=24.0, avoid_dir=av,
                    )
                    h1_b_ov, h2_b_ov = _amp._nb_f0_h2_signal_db(
                        ref_stereo, sr, int(nb["pitch"]), st_b, ov_t1, tune_st,
                        scan_cents=24.0, avoid_dir=-av,
                    )
                    is_balanced_cluster = (
                        (h1_ons - h1_ov) < 2.2
                        and abs(h1_ov - h1_b_ov) <= 6.5
                        and abs(h2_ov - h2_b_ov) <= 7.5
                        and min(h1_ov, h1_b_ov) > -60.0
                    )
                    do_trim = not is_balanced_cluster
                else:
                    do_trim = True
                if not do_trim:
                    continue
                cand_en = max(st_a + 0.050, st_b - 0.015)
                if cand_en < new_en:
                    new_en = cand_en
                    break
        if new_en < en_a - 1e-4:
            na["end"] = new_en
            n_trimmed += 1
    return notes, n_trimmed


def _apply_acoustic_hygiene_and_velocities(
    notes: List[Dict[str, Any]],
    wav_stereo: np.ndarray,
    sr: int,
    out_midi: Path,
    *,
    is_bass: bool = False,
    tune_cents: float = 0.0,
    apply_hygiene: bool = True,
    calibrate_velocities: bool = True,
    tempo_bpm: float = 120.0,
) -> Dict[str, Any]:
    import audio_midi_pro as _amp

    tempo_us = int(round(60_000_000.0 / max(20.0, float(tempo_bpm))))
    n_raw = len(notes)
    prune_stats: Dict[str, Any] = {}
    bass_stats: Dict[str, Any] = {}
    n_tail_trimmed = 0

    work_notes = [
        {
            "pitch": int(n["pitch"]),
            "start": max(0.0, float(n["start"])),
            "end": max(float(n["start"]) + 0.035, float(n["end"])),
            "vel": int(np.clip(int(round(n.get("vel", 88))), 1, 127)),
        }
        for n in notes
    ]

    if apply_hygiene and work_notes:
        work_notes, prune_stats = _amp.prune_acoustic_midi_ghosts(
            work_notes,
            wav_stereo,
            sr=sr,
            is_bass=bool(is_bass),
            pre_tune_cents=float(tune_cents),
        )
        if is_bass and work_notes:
            mono = 0.5 * (wav_stereo[:, 0] + wav_stereo[:, 1])
            work_notes, bass_stats = _amp.pluck_lock_and_prune_bass(work_notes, mono, sr)
        elif work_notes:
            work_notes, n_tail_trimmed = _trim_decaying_m2_tail_leaks(
                work_notes, wav_stereo, sr, tune_st=float(tune_cents) / 100.0
            )

    _amp.write_midi_notes(
        out_midi,
        work_notes,
        tempo=tempo_us,
        channel=0,
        backup_orig=False,
    )

    vel_stats: Dict[str, Any] = {}
    if calibrate_velocities and work_notes:
        with tempfile.TemporaryDirectory(prefix="dot_vel_") as td:
            tmp_mid = Path(td) / "pre_vel.mid"
            _amp.write_midi_notes(tmp_mid, work_notes, tempo=tempo_us, channel=0, backup_orig=False)
            vel_stats = _amp.calibrate_polyphonic_midi_velocities_to_ref(
                tmp_mid,
                wav_stereo,
                out_midi,
                sr=sr,
                is_bass=bool(is_bass),
                min_vel=34,
                max_vel=122,
                allow_extend=False,
            )

    return {
        "notes_raw": n_raw,
        "notes_final": len(work_notes),
        "hygiene_applied": bool(apply_hygiene),
        "prune_stats": prune_stats,
        "bass_stats": bass_stats,
        "m2_tails_trimmed": int(n_tail_trimmed),
        "velocity_stats": vel_stats,
    }


def _write_multitrack_midi(
    events: Sequence[Dict[str, Any]],
    out_midi: Path,
    *,
    tempo_bpm: float = 120.0,
    tpb: int = 480,
) -> int:
    """Write clustered multi-track MIDI (one track/channel per `track_id`)."""
    tempo_us = int(round(60_000_000.0 / max(20.0, float(tempo_bpm))))
    by_tid: Dict[int, List[Dict[str, Any]]] = {}
    for ev in events:
        by_tid.setdefault(int(ev.get("track_id", 1)), []).append(dict(ev))

    mid = mido.MidiFile(type=1, ticks_per_beat=tpb)
    meta_tr = mido.MidiTrack()
    meta_tr.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=0))
    meta_tr.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta_tr)

    def sec_to_tick(t_s: float) -> int:
        return max(0, int(round(mido.second2tick(max(0.0, float(t_s)), tpb, tempo_us))))

    for idx, tid in enumerate(sorted(by_tid.keys())):
        ch = idx if idx < 9 else (idx + 1) % 16
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=f"Voice {tid}", time=0))
        msgs: List[Tuple[int, int, mido.Message]] = []
        for ev in sorted(by_tid[tid], key=lambda z: (float(z["onset_s"]), int(z["pitch_midi"]))):
            p = int(np.clip(int(ev["pitch_midi"]), 0, 127))
            v = int(np.clip(int(round(ev.get("vel", 88))), 1, 127))
            st_tk = sec_to_tick(float(ev["onset_s"]))
            en_tk = max(st_tk + 1, sec_to_tick(max(float(ev["offset_s"]), float(ev["onset_s"]) + 0.04)))
            msgs.append((st_tk, 1, mido.Message("note_on", channel=ch, note=p, velocity=v, time=0)))
            msgs.append((en_tk, 0, mido.Message("note_off", channel=ch, note=p, velocity=0, time=0)))
        msgs.sort(key=lambda x: (x[0], x[1]))
        prev_tk = 0
        for tk, _, msg in msgs:
            msg.time = max(0, tk - prev_tk)
            tr.append(msg)
            prev_tk = tk
        tr.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(tr)

    out_midi.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(out_midi))
    return len(by_tid)


def transcribe_melodic(
    audio_path: Path,
    out_midi: Path,
    *,
    checkpoint: Optional[str] = None,
    device_str: str = "auto",
    decode_mode: str = "v6_survival_bond",
    is_bass: bool = False,
    tune_cents: float = 0.0,
    auto_tune: bool = False,
    apply_hygiene: bool = True,
    calibrate_velocities: bool = True,
    multi_track: bool = False,
    tempo_bpm: float = 120.0,
    skip_sha_check: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    import torch
    from h1_v6_model import decode_v6_probs
    from h1_v7_model import StereoHarmNetV7Universal

    wav_st, sr, orig_ch = load_stereo_audio(audio_path, target_sr=SR_MODEL)
    dur_s = float(wav_st.shape[0]) / float(sr)

    eff_tune_cents = float(tune_cents)
    if auto_tune and abs(eff_tune_cents) < 1e-6:
        import audio_diagnostics_pro as _adp

        mono_det = 0.5 * (wav_st[:, 0] + wav_st[:, 1])
        a4_hz, _ = _adp.resolve_ref_a4_hz(mono_det, sr, is_bass=bool(is_bass))
        det_cents = 1200.0 * math.log2(max(float(a4_hz), 100.0) / 440.0)
        if abs(det_cents) >= 10.0:
            eff_tune_cents = round(det_cents, 2)

    ckpt_path, ckpt_sha = resolve_checkpoint(checkpoint, skip_sha_check=skip_sha_check)

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "tier2_cfg" in ck:
        from b4_tier2_model import load_b4_tier2_from_checkpoint

        model = load_b4_tier2_from_checkpoint(ckpt_path, device)
    else:
        d_model = int(ck.get("d_model", 256)) if isinstance(ck, dict) else 256
        n_heads = int(ck.get("n_heads", 8)) if isinstance(ck, dict) else 8
        n_emb_sym = int(ck.get("n_emb_sym", 16)) if isinstance(ck, dict) else 16
        n_emb_anti = int(ck.get("n_emb_anti", 12)) if isinstance(ck, dict) else 12
        model = StereoHarmNetV7Universal(
            d_model=d_model,
            n_heads=n_heads,
            n_emb_sym=n_emb_sym,
            n_emb_anti=n_emb_anti,
            sr=SR_MODEL,
        ).to(device).eval()
        sd = ck["model_state"] if isinstance(ck, dict) and "model_state" in ck else ck
        model.load_state_dict(sd, strict=True)
    for p in model.parameters():
        p.requires_grad_(False)
    del ck

    wav_nn, r_tune = _resample_for_tuning(wav_st, eff_tune_cents)

    def _run_seg(seg_arr: np.ndarray) -> List[Dict[str, Any]]:
        raw = _run_b4_segment_probs(model, seg_arr, device)
        if raw is None:
            return []
        if multi_track:
            return decode_v6_probs(
                raw["p_on"], raw["p_off"], raw["p_fr"], raw["emb_t"],
                raw["s0_med"], raw["s0_long"], float(raw["dur_s"]),
                use_merge=True, use_v6_slow_body=True, return_both_clust=False,
            )
        if decode_mode == "v6_default":
            return _decode_v6_notes_k1_exact(
                raw["p_on"], raw["p_off"], raw["p_fr"], raw["s0_med"], raw["s0_long"], float(raw["dur_s"])
            )
        if decode_mode == "v6_guarded_soft":
            return _decode_v6_guarded_soft_k1(
                raw["p_on"], raw["p_off"], raw["p_fr"], raw["s0_med"], raw["s0_long"], float(raw["dur_s"])
            )
        return _decode_v6_survival_bond_k1(
            raw["p_on"], raw["p_off"], raw["p_fr"], raw["s0_med"], raw["s0_long"], float(raw["dur_s"])
        )

    n_samp = int(wav_nn.shape[0])
    dur_nn = float(n_samp) / float(SR_MODEL)
    if dur_nn <= 60.0 or multi_track:
        events = _run_seg(wav_nn)
        n_windows = 1
    else:
        win_n = int(round(36.0 * SR_MODEL))
        ov_n = int(round(3.0 * SR_MODEL))
        step_n = win_n - ov_n
        win_lists: List[List[Dict[str, Any]]] = []
        win_bounds: List[Tuple[float, float]] = []
        pos = 0
        while pos < n_samp:
            end = min(n_samp, pos + win_n)
            if (n_samp - end) < int(round(4.0 * SR_MODEL)) and end < n_samp:
                end = n_samp
            seg = wav_nn[pos:end]
            t_off = float(pos) / float(SR_MODEL)
            t_end = float(end) / float(SR_MODEL)
            seg_evs: List[Dict[str, Any]] = []
            for ev in _run_seg(seg):
                seg_evs.append({
                    "pitch_midi": int(ev["pitch_midi"]),
                    "onset_s": float(ev["onset_s"]) + t_off,
                    "offset_s": float(ev["offset_s"]) + t_off,
                    "conf": float(ev.get("conf", 0.5)),
                    "track_id": int(ev.get("track_id", 1)),
                })
            win_lists.append(seg_evs)
            win_bounds.append((t_off, t_end))
            if end >= n_samp:
                break
            pos += step_n
        events = _stitch_overlapped_events(win_lists, win_bounds)
        n_windows = len(win_lists)

    if r_tune != 1.0:
        for ev in events:
            ev["onset_s"] = max(0.0, float(ev["onset_s"]) / r_tune)
            ev["offset_s"] = min(dur_s, max(float(ev["onset_s"]) + 0.04, float(ev["offset_s"]) / r_tune))

    if multi_track:
        n_tracks = _write_multitrack_midi(events, out_midi, tempo_bpm=tempo_bpm)
        return {
            "mode": "melodic_multitrack",
            "input": str(audio_path),
            "output": str(out_midi),
            "duration_s": round(dur_s, 3),
            "sr": sr,
            "orig_channels": orig_ch,
            "device": str(device),
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": ckpt_sha,
            "decode_mode": "v6_multitrack_cluster",
            "tune_cents": eff_tune_cents,
            "notes_final": len(events),
            "n_tracks": n_tracks,
            "n_macro_windows": n_windows,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }

    notes_daw = [
        {
            "pitch": int(ev["pitch_midi"]),
            "start": max(0.0, float(ev["onset_s"])),
            "end": min(dur_s, max(float(ev["onset_s"]) + 0.04, float(ev["offset_s"]))),
            "vel": 88,
        }
        for ev in events
    ]
    hyg = _apply_acoustic_hygiene_and_velocities(
        notes_daw,
        wav_st,
        sr,
        out_midi,
        is_bass=bool(is_bass),
        tune_cents=eff_tune_cents,
        apply_hygiene=bool(apply_hygiene),
        calibrate_velocities=bool(calibrate_velocities),
        tempo_bpm=tempo_bpm,
    )

    return {
        "mode": "melodic",
        "input": str(audio_path),
        "output": str(out_midi),
        "duration_s": round(dur_s, 3),
        "sr": sr,
        "orig_channels": orig_ch,
        "device": str(device),
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "decode_mode": decode_mode,
        "is_bass": bool(is_bass),
        "tune_cents": eff_tune_cents,
        "n_macro_windows": n_windows,
        **hyg,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def transcribe_drums(
    audio_path: Path,
    out_midi: Path,
    *,
    tempo_bpm: float = 120.0,
) -> Dict[str, Any]:
    """Pure-DSP stereo drum stem onset & band-based GM drum transcriber (zero PyTorch needed)."""
    t0 = time.perf_counter()
    import audio_midi_pro as _amp

    wav_st, sr, orig_ch = load_stereo_audio(audio_path, target_sr=SR_MODEL)
    dur_s = float(wav_st.shape[0]) / float(sr)
    mono = 0.5 * (wav_st[:, 0] + wav_st[:, 1])
    # REDUCTION_OK: axis=phase_cancel_guard_rms | risk=hard_panned_or_inverted_drum_mono_cancel | preserved=falls_back_to_unsummed_channel_L_when_out_of_phase
    mono_rms = float(np.sqrt(np.mean(mono * mono) + 1e-18))
    # REDUCTION_OK: axis=phase_cancel_guard_rms | risk=stereo_energy_reference | preserved=separate_LR_preserved_in_wav_st
    st_rms = float(np.sqrt(0.5 * np.mean(wav_st ** 2) + 1e-18))
    if mono_rms < 0.25 * st_rms:
        mono = wav_st[:, 0]

    kick_hits = _amp._detect_drum_hits_clean(
        mono, sr, bp_lo=32.0, bp_hi=135.0, min_gap_ms=85.0, rel_floor_db=22.0, rise_db_min=4.0, anti_ripple_ms=110.0
    )
    snare_hits = _amp._detect_drum_hits_clean(
        mono, sr, bp_lo=170.0, bp_hi=4200.0, min_gap_ms=75.0, rel_floor_db=22.0, rise_db_min=4.2,
        min_mid_to_lo_ratio=0.55, anti_ripple_ms=95.0,
    )
    hh_hits = _amp._detect_drum_hits_clean(
        mono, sr, bp_lo=5200.0, bp_hi=15500.0, min_gap_ms=50.0, rel_floor_db=24.0, rise_db_min=3.5,
        min_mid_to_lo_ratio=0.80, env_win_ms=8.0,
    )
    tom_hits_raw = _amp._detect_drum_hits_clean(
        mono, sr, bp_lo=85.0, bp_hi=420.0, min_gap_ms=95.0, rel_floor_db=20.0, rise_db_min=4.5, anti_ripple_ms=120.0
    )

    kick_ts = np.array([h["t"] for h in kick_hits], dtype=np.float64)
    snare_ts = np.array([h["t"] for h in snare_hits], dtype=np.float64)

    notes: List[Dict[str, Any]] = []
    counts = {"kick_36": 0, "snare_38": 0, "clap_39": 0, "hh_closed_42": 0, "hh_open_46": 0, "tom": 0}

    def _band_ratios(t_hit: float) -> Tuple[float, float, float]:
        s0 = max(0, int(round(t_hit * sr)))
        s1 = min(len(mono), s0 + int(round(0.050 * sr)))
        seg = mono[s0:s1]
        if len(seg) < 64:
            return 0.0, 0.0, 0.0
        sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=4096)) ** 2
        fr = np.fft.rfftfreq(4096, 1.0 / sr)
        e_sub = float(np.sum(sp[(fr >= 32.0) & (fr <= 135.0)])) + 1e-18
        e_mid = float(np.sum(sp[(fr >= 180.0) & (fr <= 4200.0)])) + 1e-18
        e_hi = float(np.sum(sp[(fr >= 6000.0) & (fr <= 16000.0)])) + 1e-18
        return e_sub, e_mid, e_hi

    confirmed_kicks: List[float] = []
    for h in kick_hits:
        e_sub, e_mid, _ = _band_ratios(h["t"])
        near_sn = bool(len(snare_ts) and float(np.min(np.abs(snare_ts - h["t"]))) < 0.028)
        # Broadband snare noise can leak weak sub energy into 32-135 Hz; require real low-end dominance if coincident with snare
        if near_sn and (e_sub / e_mid) < 0.85:
            continue
        notes.append({"pitch": 36, "start": h["t"], "end": min(dur_s, h["t"] + 0.12), "vel": int(h["vel"])})
        counts["kick_36"] += 1
        confirmed_kicks.append(h["t"])

    kick_ts_ok = np.array(confirmed_kicks, dtype=np.float64)
    confirmed_snares: List[float] = []
    for h in snare_hits:
        if len(kick_ts_ok) and float(np.min(np.abs(kick_ts_ok - h["t"]))) < 0.025 and h["cent"] < 420.0:
            continue
        is_clap = (h["cent"] > 1850.0 and h["tonality"] < 9.0)
        gm = 39 if is_clap else 38
        notes.append({"pitch": gm, "start": h["t"], "end": min(dur_s, h["t"] + 0.14), "vel": int(h["vel"])})
        counts["clap_39" if is_clap else "snare_38"] += 1
        confirmed_snares.append(h["t"])

    snare_ts_ok = np.array(confirmed_snares, dtype=np.float64)
    for h in hh_hits:
        _, e_mid, e_hi = _band_ratios(h["t"])
        near_sn = bool(len(snare_ts_ok) and float(np.min(np.abs(snare_ts_ok - h["t"]))) < 0.024)
        # Snare wire white-noise bursts contain flat broadband HF; require distinct HF dominance over snare mid body
        if near_sn and (e_hi / e_mid) < 2.2:
            continue
        is_open = h["tail_ratio"] >= 0.42
        gm = 46 if is_open else 42
        notes.append({"pitch": gm, "start": h["t"], "end": min(dur_s, h["t"] + (0.28 if is_open else 0.07)), "vel": int(h["vel"])})
        counts["hh_open_46" if is_open else "hh_closed_42"] += 1

    for h in tom_hits_raw:
        near_k = bool(len(kick_ts_ok) and float(np.min(np.abs(kick_ts_ok - h["t"]))) < 0.038)
        near_s = bool(len(snare_ts_ok) and float(np.min(np.abs(snare_ts_ok - h["t"]))) < 0.038)
        if near_k or near_s or h["tonality"] < 8.0:
            continue
        dom = float(h["dom_hz"])
        gm = 41 if dom < 120.0 else (45 if dom < 185.0 else 48)
        notes.append({"pitch": gm, "start": h["t"], "end": min(dur_s, h["t"] + 0.18), "vel": int(h["vel"])})
        counts["tom"] += 1

    notes.sort(key=lambda z: (z["start"], z["pitch"]))
    tempo_us = int(round(60_000_000.0 / max(20.0, float(tempo_bpm))))
    _amp.write_midi_notes(out_midi, notes, tempo=tempo_us, channel=9, backup_orig=False)

    return {
        "mode": "drums",
        "input": str(audio_path),
        "output": str(out_midi),
        "duration_s": round(dur_s, 3),
        "sr": sr,
        "orig_channels": orig_ch,
        "notes_final": len(notes),
        "drum_counts": counts,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def clean_existing_midi(
    audio_path: Path,
    in_midi: Path,
    out_midi: Path,
    *,
    is_bass: bool = False,
    tune_cents: float = 0.0,
    calibrate_velocities: bool = True,
    tempo_bpm: float = 120.0,
) -> Dict[str, Any]:
    """Run pure-DSP acoustic ghost pruning & velocity calibration on any existing MIDI (no PyTorch needed)."""
    t0 = time.perf_counter()
    import audio_midi_pro as _amp

    wav_st, sr, orig_ch = load_stereo_audio(audio_path, target_sr=SR_MODEL)
    notes_in, _tpb, _tempo = _amp.parse_midi_notes(in_midi)
    hyg = _apply_acoustic_hygiene_and_velocities(
        notes_in,
        wav_st,
        sr,
        out_midi,
        is_bass=bool(is_bass),
        tune_cents=float(tune_cents),
        apply_hygiene=True,
        calibrate_velocities=bool(calibrate_velocities),
        tempo_bpm=tempo_bpm,
    )
    return {
        "mode": "clean_only",
        "input_audio": str(audio_path),
        "input_midi": str(in_midi),
        "output": str(out_midi),
        "duration_s": round(float(wav_st.shape[0]) / float(sr), 3),
        "sr": sr,
        "orig_channels": orig_ch,
        **hyg,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="transcribe.py",
        description=(
            "dot-research standalone Audio-to-MIDI Transcriber & Pure-DSP Acoustic Hygiene CLI "
            "(early research preview; CPU or CUDA)."
        ),
    )
    p.add_argument("input_audio", type=Path, help="Input audio file (WAV/FLAC/OGG/AIFF; stereo preserved).")
    p.add_argument("-o", "--output", type=Path, default=None, help="Output .mid path (default: <input>.mid).")
    p.add_argument(
        "--mode",
        choices=("melodic", "drums"),
        default="melodic",
        help="Transcription mode: `melodic` (B4-DA v3 neural polyphonic) or `drums` (pure-DSP GM drums).",
    )
    p.add_argument(
        "--decode",
        choices=("v6_survival_bond", "v6_guarded_soft", "v6_default"),
        default="v6_survival_bond",
        help="Melodic decoder head (default: `v6_survival_bond`).",
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional local .pt checkpoint path (default: auto-downloads `b4_da_pathc_v3_best.pt` from GitHub Releases).",
    )
    p.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="PyTorch inference device for melodic mode (default: auto).",
    )
    p.add_argument("--is-bass", action="store_true", help="Enable bass-specific pluck-lock & low-end hygiene.")
    p.add_argument(
        "--tune-cents",
        type=float,
        default=0.0,
        help="Known stem tuning offset in cents vs A4=440 Hz (e.g. -35 for tape-slowed stems).",
    )
    p.add_argument(
        "--auto-tune",
        action="store_true",
        help="Automatically estimate A4 tuning offset from audio and pre-tune neural inference if |detune| >= 10 ct.",
    )
    p.add_argument("--no-hygiene", action="store_true", help="Skip post-neural acoustic ghost pruning (raw B4 output).")
    p.add_argument("--flat-vel", action="store_true", help="Keep constant MIDI velocity (88) instead of audio-calibrated velocities.")
    p.add_argument(
        "--multi-track",
        action="store_true",
        help="Cluster decoded notes into separate MIDI tracks using B4 stereo + timbre embeddings.",
    )
    p.add_argument("--tempo", type=float, default=120.0, help="MIDI tempo metadata in BPM (default: 120.0).")
    p.add_argument(
        "--clean-only",
        action="store_true",
        help="Pure-DSP mode: clean an existing `--in-mid` against `input_audio` (no PyTorch required).",
    )
    p.add_argument("--in-mid", type=Path, default=None, help="Existing MIDI file to clean (required with `--clean-only`).")
    p.add_argument("--report", type=Path, default=None, help="Optional JSON path to save detailed transcription diagnostics.")
    p.add_argument("--skip-sha-check", action="store_true", help="Skip SHA-256 verification for custom/local checkpoints.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    in_audio = args.input_audio.expanduser().resolve()
    if not in_audio.is_file():
        print(f"ERROR: Input audio not found: {in_audio}", file=sys.stderr)
        return 2

    out_midi = (
        args.output.expanduser().resolve()
        if args.output is not None
        else in_audio.with_suffix(".mid")
    )

    if args.clean_only:
        if args.in_mid is None or not args.in_mid.expanduser().is_file():
            print("ERROR: `--clean-only` requires a valid `--in-mid <file.mid>`.", file=sys.stderr)
            return 2
        res = clean_existing_midi(
            in_audio,
            args.in_mid.expanduser().resolve(),
            out_midi,
            is_bass=bool(args.is_bass),
            tune_cents=float(args.tune_cents),
            calibrate_velocities=(not args.flat_vel),
            tempo_bpm=float(args.tempo),
        )
    elif args.mode == "drums":
        res = transcribe_drums(in_audio, out_midi, tempo_bpm=float(args.tempo))
    else:
        res = transcribe_melodic(
            in_audio,
            out_midi,
            checkpoint=args.checkpoint,
            device_str=args.device,
            decode_mode=args.decode,
            is_bass=bool(args.is_bass),
            tune_cents=float(args.tune_cents),
            auto_tune=bool(args.auto_tune),
            apply_hygiene=(not args.no_hygiene),
            calibrate_velocities=(not args.flat_vel),
            multi_track=bool(args.multi_track),
            tempo_bpm=float(args.tempo),
            skip_sha_check=bool(args.skip_sha_check),
        )

    if args.report is not None:
        rep_p = args.report.expanduser().resolve()
        rep_p.parent.mkdir(parents=True, exist_ok=True)
        rep_p.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print(
        f"[dot-research] Done ({res['mode']}): {res['notes_final']} notes -> {out_midi} "
        f"({res['duration_s']:.1f}s audio in {res['elapsed_s']:.2f}s)"
    )
    if "prune_stats" in res and isinstance(res["prune_stats"], dict) and res["prune_stats"]:
        ps = res["prune_stats"]
        print(
            f"  Hygiene: raw={res.get('notes_raw')} -> final={res['notes_final']} | "
            f"silent={ps.get('pruned_silent_rest', 0)} zero_e={ps.get('pruned_zero_energy', 0)} "
            f"chord_ghost={ps.get('pruned_chord_ghost', 0)} h1_ghost={ps.get('pruned_h1_ghosts', 0)} "
            f"m2_tails={res.get('m2_tails_trimmed', 0)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
