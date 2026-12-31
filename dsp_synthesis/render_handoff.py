# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2,<3", "scipy>=1.14,<2", "mido>=1.3,<2", "soundfile>=0.13,<1", "pedalboard>=0.9.26,<1", "pyloudnorm>=0.1.1,<1"]
# ///
"""
Universal Song-Agnostic Handoff Renderer, Anti-Soupiness Auto-Mixer & Commercial Masterer (`render_handoff.py`).

Replaces per-song bespoke scripts (`songs/render_*_vst.py`) with ONE standardized pipeline that works on
ANY `soul-midi-pipeline` handoff package — with or without a song-specific JSON recipe:

  1. Reads `<handoff>/manifest.json` (plus optional `--recipe songs/recipes/<song>.json` for custom pins/FX).
  2. Reuses cached dry VST renders (`--work`) automatically so iterating on FX/mixing/anti-soupiness NEVER
     re-renders unmodified Trilian, Keyscape, or Surge XT tracks!
  3. When a track has no recipe pin, auto-selects a verified zero-drift patch from `master_catalog.json`
     based on the track's role (bass -> Trilian +12st, keys -> Keyscape/Surge, guitar/lead/brass -> Surge XT).
  4. Applies standardized Anti-Soupiness mixing rules via `fx_chains.py`:
       - Single-reverb budget (ZERO extra bus reverb stacked on top of per-stem / instrument room reverbs)
       - Reverb return HPF >= 220 Hz + capped RT60 so tails never pool in the 120-400 Hz mud band
       - Transient-preserving dynamics (`punch_comp` + `midi_tail_damper` / `groove_expander`)
       - Unity vocals + active-window `stems_wet` RMS calibration
  5. Exports all rendered stems (`stems_rendered/`), `render_manifest.json` (for Ardour & Web Stem Desk),
     clean un-limited 24-bit stereo premaster, commercial master via `auto_master.py`, FULL 9-category
     `mix_audit.py` report (including Category 8 inter-stem masking & Category 9 phantom-note/lag/dropout checks),
     section A/B WAVs, optional 320 kbps MP3 bundle, and interactive `index.html`.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import html
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


def _sf_write_chunked(
    file: Path | str,
    data: np.ndarray,
    samplerate: int,
    subtype: str | None = None,
    endian: str | None = None,
    format: str | None = None,
    chunk_frames: int = 262144,
) -> None:
    """Write WAV files in bounded <= 262,144-frame (~1.5 MiB) chunks with atomic rename + retry.

    Eliminates transient Windows/cloud-sync `libsndfile` single-shot >100 MiB `System error.`
    failures on long (> 5 min) 24-bit stereo stems while producing bit-identical PCM WAV files.
    """
    dst = Path(file)
    dst.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(data)
    ch = 1 if arr.ndim == 1 else int(arr.shape[1])
    fmt = format or "WAV"
    sub = subtype or "PCM_16"
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp.wav")
    for attempt in range(4):
        try:
            with sf.SoundFile(
                str(tmp), mode="w", samplerate=int(samplerate), channels=ch,
                subtype=sub, endian=endian, format=fmt,
            ) as f_out:
                n_fr = int(arr.shape[0])
                for off in range(0, n_fr, chunk_frames):
                    f_out.write(arr[off : off + chunk_frames])
                f_out.flush()
            os.replace(tmp, dst)
            return
        except (sf.LibsndfileError, OSError):
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
            if attempt == 3:
                raise
            time.sleep(0.35 * (attempt + 1))

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import auto_master as am
import audio_diagnostics_pro as adp
import audio_midi_pro as amp
import audio_patch_matcher as apm
import drum_matcher_pro as dmp
import fx_chains as fx
import mix_audit as ma
import refine_gauntlet as rg
import vst_host as vh

RATE = fx.RATE


# =============================================================================
# 1. PURE NET-NEW MIDI FALLBACK (USED ONLY WHEN ZERO REFERENCE AUDIO EXISTS!)
# =============================================================================
FALLBACK_NEUTRAL_PATCH: dict[str, Any] = {
    "engine": "surge",
    "patch": "patches_3rdparty/LinnStrument MPE/Strings/Bowed String.fxp",
}


# =============================================================================
# 2. SYNTHESIS LAYER RENDERER (100% CACHE-REUSING — ZERO REDUNDANT VST RENDERS!)
# =============================================================================
def _render_single_layer(
    layer: dict[str, Any],
    midi_path: Path,
    n_samples: int,
    work_dir: Path,
    cache_dir: Path,
    use_keyscape: bool,
    song_slug: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    eng = layer["engine"].lower()

    if eng == "keyscape" and not use_keyscape and layer.get("fallback"):
        return _render_single_layer(layer["fallback"], midi_path, n_samples, work_dir, cache_dir, use_keyscape, song_slug)

    if eng == "trilian":
        db = layer.get("db", "Trilian Library.db")
        patch = layer["patch"]
        transpose_st = int(layer.get("transpose_st", 12))
        wait_s = float(layer.get("wait_s", 3.5))
        cache_name = layer.get("cache_file")
        if cache_name:
            cache_wav = work_dir / cache_name
        else:
            mid_sig = hashlib.md5(midi_path.read_bytes()).hexdigest()[:10] if midi_path.is_file() else "nomid"
            k = hashlib.md5(f"trilian|{db}|{patch}|{midi_path.name}|{mid_sig}|{transpose_st}|{n_samples}".encode()).hexdigest()[:12]
            cache_wav = work_dir / f"{song_slug}_trilian_{k}.wav"
        cache_hit = cache_wav.exists()
        audio = vh.render_spectrasonics_midi(
            "trilian", db, patch, midi_path, n_samples,
            transpose_st=transpose_st, wait_s=wait_s, cache_wav=cache_wav, isolate=True,
        )
        return audio, {"engine": "trilian", "db": db, "patch": patch, "transpose_st": transpose_st, "cache_hit": cache_hit, "cache_wav": str(cache_wav)}

    if eng == "keyscape":
        db = layer.get("db", "Keyscape Library.db")
        patch = layer["patch"]
        wait_s = float(layer.get("wait_s", 2.5))
        if layer.get("cache_file"):
            cache_wav = work_dir / layer["cache_file"]
        else:
            mid_sig = hashlib.md5(midi_path.read_bytes()).hexdigest()[:10] if midi_path.is_file() else "nomid"
            k = hashlib.md5(f"keyscape|{db}|{patch}|{midi_path.name}|{mid_sig}|{n_samples}".encode()).hexdigest()[:12]
            prefix = layer.get("cache_prefix", song_slug)
            cache_wav = work_dir / f"{prefix}_keyscape_{k}.wav"
        cache_hit = cache_wav.exists()
        audio = vh.render_spectrasonics_midi(
            "keyscape", db, patch, midi_path, n_samples,
            transpose_st=0, wait_s=wait_s, cache_wav=cache_wav, isolate=True,
        )
        return audio, {"engine": "keyscape", "db": db, "patch": patch, "cache_hit": cache_hit, "cache_wav": str(cache_wav)}

    if eng == "surge":
        patch = layer["patch"]
        po = layer.get("param_overrides")
        audio = vh.render_surge_midi(
            Path(patch),
            midi_path,
            n_samples,
            pb_range=float(layer.get("pb_range", 2.0)),
            portamento=layer.get("portamento"),
            cutoff_shift=layer.get("cutoff_shift"),
            atk_override=layer.get("atk_override"),
            smooth_pb=bool(layer.get("smooth_pb", False)),
            de_echo=bool(layer.get("de_echo", False)),
            min_dur_s=float(layer.get("min_dur_s", 0.14)),
            min_vel_keep=int(layer.get("min_vel_keep", 85)),
            merge_gap_s=float(layer.get("merge_gap_s", 0.22)),
            param_overrides=po,
            param_automation=layer.get("param_automation"),
            cc_automation=layer.get("cc_automation"),
            cache_dir=cache_dir,
        )
        return audio, {
            "engine": "surge",
            "patch": patch,
            "param_overrides": po,
            "param_automation": layer.get("param_automation"),
            "cc_automation": layer.get("cc_automation"),
        }

    if eng == "sfz":
        import sfz_melodic_engine as _sfz_m
        sfz_rel = layer.get("sfz") or layer.get("patch") or ""
        sfz_p = Path(sfz_rel)
        if not sfz_p.is_absolute():
            cand_root = REPO.parent / sfz_rel
            sfz_p = cand_root if cand_root.exists() else (REPO / sfz_rel)
        audio = _sfz_m.render_sfz_midi(
            sfz_p,
            midi_path,
            n_samples,
            sr=RATE,
            transpose_st=int(layer.get("transpose_st", 0)),
            pb_range=float(layer.get("pb_range", 2.0)),
            attack_s=float(layer["attack_s"]) if layer.get("attack_s") is not None else None,
            release_s=float(layer["release_s"]) if layer.get("release_s") is not None else None,
            vel_exp=float(layer.get("vel_exp", 1.45)),
            t_start_s=float(layer["t_start_s"]) if layer.get("t_start_s") is not None else None,
            t_end_s=float(layer["t_end_s"]) if layer.get("t_end_s") is not None else None,
        )
        hpf_l = float(layer.get("hpf_hz", 0.0))
        lpf_l = float(layer.get("lpf_hz", 0.0))
        if hpf_l > 0.0 or lpf_l > 0.0:
            audio = fx.filt_band(audio, hpf=hpf_l if hpf_l > 0 else None, lpf=lpf_l if lpf_l > 0 else None, order=2, sr=RATE)
        audio = audio * float(layer.get("gain", 1.0))
        return audio, {"engine": "sfz", "patch": str(sfz_p.name)}

    if eng in ("kontakt", "vst3"):
        plugin_name = str(layer.get("plugin") or layer.get("plugin_name") or ("Kontakt 8" if eng == "kontakt" else ""))
        state_rel = layer.get("state") or layer.get("state_path") or layer.get("patch")
        if not state_rel:
            raise ValueError(f"Missing 'state' (.vststate) path for {eng} layer")
        state_p = vh.resolve_vst_state_path(state_rel)
        transpose_st = int(layer.get("transpose_st", 0))
        wait_s = float(layer.get("wait_s", 3.5))
        pb_r = int(layer["pb_range"]) if layer.get("pb_range") is not None else None
        vel_rng = layer.get("vel_range")
        eff_mid_p = midi_path
        if isinstance(vel_rng, (list, tuple)) and len(vel_rng) == 2 and midi_path.is_file():
            import hybrid_step3_patch_retriever as _s3vr
            _ns_v, _pbs_v, _ccs_v, _tpb_v, _tmp_v = amp.parse_midi_notes(midi_path)
            _ns_vm = [{**nt, "vel": _s3vr.apply_layer_vel_range(int(nt.get("vel", 90)), vel_rng)} for nt in _ns_v]
            _vr_tag = f"{int(vel_rng[0])}_{int(vel_rng[1])}"
            eff_mid_p = work_dir / f"{midi_path.stem}_vr{_vr_tag}.mid"
            amp.write_midi_notes(eff_mid_p, _ns_vm, pitch_bends=_pbs_v, ccs=_ccs_v, tpb=_tpb_v, tempo=_tmp_v, backup_orig=False)
        if layer.get("cache_file"):
            cache_wav = work_dir / layer["cache_file"]
        else:
            mid_sig = hashlib.md5(eff_mid_p.read_bytes()).hexdigest()[:10] if eff_mid_p.is_file() else "nomid"
            st_sig = hashlib.md5(f"{state_p.name}|{state_p.stat().st_size}".encode()).hexdigest()[:8]
            k = hashlib.md5(f"{eng}|{plugin_name}|{st_sig}|{eff_mid_p.name}|{mid_sig}|{transpose_st}|{vel_rng}|{n_samples}".encode()).hexdigest()[:12]
            prefix = layer.get("cache_prefix", song_slug)
            cache_wav = work_dir / f"{prefix}_{eng}_{k}.wav"
        cache_hit = cache_wav.exists()
        audio = vh.render_vst3_midi(
            plugin_name=plugin_name,
            midi_path=eff_mid_p,
            n_samples=n_samples,
            state_path=state_p,
            transpose_st=transpose_st,
            pb_range=pb_r,
            wait_s=wait_s,
            cache_wav=cache_wav,
            isolate=True,
        )
        hpf_l = float(layer.get("hpf_hz", 0.0))
        lpf_l = float(layer.get("lpf_hz", 0.0))
        if hpf_l > 0.0 or lpf_l > 0.0:
            audio = fx.filt_band(audio, hpf=hpf_l if hpf_l > 0 else None, lpf=lpf_l if lpf_l > 0 else None, order=2, sr=RATE)
        audio = audio * float(layer.get("gain", 1.0))
        return audio, {"engine": eng, "plugin": plugin_name, "state": str(state_rel), "patch": str(state_rel), "transpose_st": transpose_st, "cache_hit": cache_hit, "cache_wav": str(cache_wav)}

    raise ValueError(f"Unsupported layer engine: {eng}")


def render_adaptive_drums(
    handoff: Path,
    work_dir: Path,
    midi_rel: str,
    n_samples: int,
    drum_cfg: dict[str, Any],
    ctx: dict[str, Any],
    refine: bool = False,
    fx_measured_by_stem: dict[str, Any] | None = None,
    gauntlet_reports: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Render clean studio SFZ drums (`drum_matcher_pro`) or legacy GM one-shots with exact RMS matching."""
    # Preferred path: clean studio SFZ drum recipe (`drum_cfg["tracks"]` + `.sfz` kit)
    tracks_cfg = drum_cfg.get("tracks")
    default_sfz = str(drum_cfg.get("sfz") or "")
    if isinstance(tracks_cfg, dict) and tracks_cfg and default_sfz:
        midi_abs = handoff / midi_rel
        if midi_abs.is_file():
            rendered_sfz: dict[str, np.ndarray] = {}
            refs_sfz: dict[str, np.ndarray] = {}
            piece_specs = drum_cfg.get("pieces", {})
            for pk, tcfg in tracks_cfg.items():
                if not isinstance(tcfg, dict):
                    continue
                spec = piece_specs.get(pk, {})
                ref_rel = spec.get("ref_wet", f"stems_wet/{pk}.wav")
                ref_path = handoff / ref_rel
                use_crest = bool(tcfg.get("crest_match", True))
                _pk_mid_abs = _resolve_drum_piece_midi_path(
                    str(pk), tcfg, drum_cfg, handoff, None,
                ) or midi_abs
                proc = dmp.render_sfz_piece_full(
                    _pk_mid_abs, pk, tcfg, default_sfz, n_samples, sr=RATE,
                    ref_wav=ref_path if (ref_path.exists() and use_crest) else None,
                )
                if float(np.max(np.abs(proc))) < 1e-6 and not ref_path.exists():
                    continue
                if ref_path.exists():
                    if use_crest:
                        # Hit-window RMS + clip_ceil already matched inside render_sfz_piece_full (zero bleed inflation!)
                        ref_arr = fx.load_44k(ref_path, sr_target=RATE)
                        if len(ref_arr) < n_samples:
                            ref_arr = np.vstack([ref_arr, np.zeros((n_samples - len(ref_arr), 2))])
                        ref_arr = ref_arr[:n_samples]
                        trim_db = float(spec.get("trim_db", 0.0))
                        matched = proc * (10.0 ** (trim_db / 20.0)) if abs(trim_db) > 1e-4 else proc
                    else:
                        matched, ref_arr = fx.exact_stem_rms_match(
                            proc, ref_path, n_samples,
                            trim_db=float(spec.get("trim_db", 0.0)),
                            window_s=spec.get("window_s"),
                            sr=RATE,
                        )
                    rendered_sfz[pk] = matched
                    refs_sfz[pk] = ref_arr
                else:
                    rendered_sfz[pk] = proc
            if rendered_sfz:
                return rendered_sfz, refs_sfz

    shots_dir = handoff / "drum_oneshots"
    clean_dir = work_dir / "clean_kit"

    def load_shot(*names: str) -> np.ndarray | None:
        for name in names:
            p = shots_dir / name
            if p.exists():
                return fx.load_44k(p)
        return None

    kit_kicks = []
    k0 = load_shot("gm36_kick.wav")
    if k0 is not None:
        kit_kicks.append(k0)
    for i in (1, 2, 3):
        kp = clean_dir / f"kick_0{i}.wav"
        if kp.exists():
            kit_kicks.append(fx.load_44k(kp))

    s_rim = load_shot("gm37_snare_rimshot.wav")
    s_snare = load_shot("gm38_snare_full.wav", "gm38_snare.wav")
    s_t_fl = load_shot("gm41_tom_floor.wav", "gm45_tom_mid.wav")
    s_hh_cl = load_shot("gm42_hihat_closed.wav")
    s_t_mid = load_shot("gm45_tom_mid.wav", "gm41_tom_floor.wav")
    s_hh_op = load_shot("gm46_hihat_open.wav", "gm42_hihat_closed.wav")
    s_t_hi = load_shot("gm48_tom_high.wav", "gm45_tom_mid.wav")
    s_crash = load_shot("gm49_crash_cymbal.wav", "gm49_crash.wav")
    s_ride = load_shot("gm51_ride_cymbal.wav", "gm49_crash_cymbal.wav")
    s_perc = load_shot("gm54_perc_residual.wav")

    raw_pieces = {
        "01_kick": np.zeros((n_samples, 2), dtype=np.float64),
        "02_snare": np.zeros((n_samples, 2), dtype=np.float64),
        "03_toms": np.zeros((n_samples, 2), dtype=np.float64),
        "04_hh": np.zeros((n_samples, 2), dtype=np.float64),
        "05_crash": np.zeros((n_samples, 2), dtype=np.float64),
        "05_ride": np.zeros((n_samples, 2), dtype=np.float64),
    }

    evs = sorted([e for e in fx.parse_midi_full(handoff / midi_rel) if e[1] == "on"], key=lambda x: x[0])

    # Pre-collect per-voice hit times for clean monophonic choke/retrigger (prevents rapid 16th-note smearing!)
    def _voice_for_pitch(p: int) -> str | None:
        if p in (35, 36):
            return "01_kick"
        if p in (37, 38, 39, 40):
            return "02_snare"
        if p in (41, 43, 45, 47, 48, 50):
            return "03_toms"
        if p in (42, 44, 46):
            return "04_hh"
        if p in (51, 53):
            return "05_ride"
        if p in (49, 52, 55, 57):
            return "05_crash"
        return None

    voice_times: dict[str, list[float]] = {k: [] for k in raw_pieces}
    for t_s, _, p, _ in evs:
        vk = _voice_for_pitch(p)
        if vk:
            voice_times[vk].append(t_s)

    def _humanize_hit(sample: np.ndarray, vel: int, hit_idx: int, allow_pitch_rr: bool) -> np.ndarray:
        """Eliminate single-sample machine-gun feel: velocity-linked warmth LPF + subtle +-0.6% micro-pitch RR."""
        seg = sample.copy()
        # 1. Velocity-to-timbre warmth: softer ghost hits naturally roll off bright upper transients
        if vel < 108 and len(seg) > 32:
            v_norm = max(0.0, min(1.0, vel / 115.0))
            # 1-pole smoothing factor: 0.0 (accent, untouched) -> 0.58 (very soft ghost, warm & dark)
            a_lp = 0.58 * ((1.0 - v_norm) ** 1.35)
            if a_lp > 0.04:
                b_lp = 1.0 - a_lp
                # Fast vectorized IIR 1-pole LPF along sample axis
                from scipy.signal import lfilter
                seg[:, 0] = lfilter([b_lp], [1.0, -a_lp], seg[:, 0])
                seg[:, 1] = lfilter([b_lp], [1.0, -a_lp], seg[:, 1])
        # 2. Subtle deterministic round-robin micro-pitch (+-0.65%) so rapid 16ths/congas sound alive
        if allow_pitch_rr and len(seg) > 64:
            offsets = (1.0, 1.0055, 0.9945, 1.0030, 0.9970)
            ratio = offsets[hit_idx % len(offsets)]
            if abs(ratio - 1.0) > 1e-4:
                n_s = len(seg)
                pos = np.arange(n_s, dtype=np.float64) * ratio
                valid = pos < (n_s - 1)
                idx = np.arange(n_s, dtype=np.float64)
                out_p = np.zeros_like(seg)
                out_p[valid, 0] = np.interp(pos[valid], idx, seg[:, 0])
                out_p[valid, 1] = np.interp(pos[valid], idx, seg[:, 1])
                seg = out_p
        return seg

    def _add_hit(
        buf: np.ndarray,
        sample: np.ndarray,
        t_s: float,
        gain: float,
        voice_key: str,
        vel: int = 100,
        hit_idx: int = 0,
        allow_pitch_rr: bool = False,
        choke: bool = True,
        max_cap_s: float | None = None,
    ) -> None:
        i0 = max(0, int(round(t_s * RATE)))
        if i0 >= n_samples:
            return
        max_len = min(len(sample), n_samples - i0)
        if max_cap_s is not None:
            max_len = min(max_len, max(int(0.04 * RATE), int(round(max_cap_s * RATE))))
        choked = False
        if choke:
            vt = voice_times[voice_key]
            nxt_idx = bisect_right(vt, t_s + 0.018)
            if nxt_idx < len(vt):
                gap_n = int(round((vt[nxt_idx] - t_s + 0.005) * RATE))
                if 32 < gap_n < max_len:
                    max_len = gap_n
                    choked = True
        if max_len <= 16:
            return
        seg = _humanize_hit(sample[:max_len], vel=vel, hit_idx=hit_idx, allow_pitch_rr=allow_pitch_rr)
        if choked:
            f_n = min(int(0.010 * RATE), max_len // 3)
            if f_n > 4:
                seg[-f_n:] *= np.linspace(1.0, 0.0, f_n)[:, None]
        buf[i0 : i0 + max_len] += seg * gain

    k_rr = 0
    hit_counter = 0
    for t_s, _, p, vel in evs:
        hit_counter += 1
        # True GM velocity-to-amplitude curve (vel/127)^2 matches Stage 4 vel = 127*sqrt(lin_amp) with 0 dB dynamic distortion!
        gain = max(0.015, (vel / 127.0) ** 2.0)
        if p in (35, 36) and kit_kicks:
            s = kit_kicks[k_rr % len(kit_kicks)]
            k_rr += 1
            _add_hit(raw_pieces["01_kick"], s, t_s, gain, "01_kick", vel=vel, hit_idx=hit_counter, allow_pitch_rr=False, choke=True)
        elif p == 37 and s_rim is not None:
            _add_hit(raw_pieces["02_snare"], s_rim, t_s, gain * 0.95, "02_snare", vel=vel, hit_idx=hit_counter, allow_pitch_rr=True, choke=True)
        elif p in (38, 39, 40) and s_snare is not None:
            _add_hit(raw_pieces["02_snare"], s_snare, t_s, gain, "02_snare", vel=vel, hit_idx=hit_counter, allow_pitch_rr=True, choke=True)
        elif p in (41, 43, 45, 47, 48, 50):
            s = s_t_fl if p <= 43 else (s_t_mid if p <= 47 else s_t_hi)
            if s is not None:
                _add_hit(raw_pieces["03_toms"], s, t_s, gain, "03_toms", vel=vel, hit_idx=hit_counter, allow_pitch_rr=True, choke=True)
        elif p in (42, 44) and s_hh_cl is not None:
            _add_hit(raw_pieces["04_hh"], s_hh_cl, t_s, gain, "04_hh", vel=vel, hit_idx=hit_counter, allow_pitch_rr=True, choke=True)
        elif p == 46 and s_hh_op is not None:
            _add_hit(raw_pieces["04_hh"], s_hh_op, t_s, gain * 1.08, "04_hh", vel=vel, hit_idx=hit_counter, allow_pitch_rr=True, choke=True, max_cap_s=0.45)
        elif p in (49, 52, 55, 57) and s_crash is not None:
            _add_hit(raw_pieces["05_crash"], s_crash, t_s, gain, "05_crash", vel=vel, hit_idx=hit_counter, allow_pitch_rr=False, choke=False)
        elif p in (51, 53) and s_ride is not None:
            _add_hit(raw_pieces["05_ride"], s_ride, t_s, gain, "05_ride", vel=vel, hit_idx=hit_counter, allow_pitch_rr=False, choke=False)
        elif p == 54 and s_perc is not None:
            _add_hit(raw_pieces["03_toms"], s_perc, t_s, gain, "03_toms", vel=vel, hit_idx=hit_counter, allow_pitch_rr=True, choke=True)

    rendered: dict[str, np.ndarray] = {}
    refs: dict[str, np.ndarray] = {}
    piece_specs = drum_cfg.get("pieces", {})
    for pk, raw in raw_pieces.items():
        spec = piece_specs.get(pk, {})
        ref_rel = spec.get("ref_wet", f"stems_wet/{pk}.wav")
        ref_path = handoff / ref_rel
        if not ref_path.exists() and float(np.max(np.abs(raw))) < 1e-6:
            continue
        steps = spec.get("fx", [])
        if refine and ref_path.exists() and float(np.max(np.abs(raw))) >= 1e-6:
            ir_cand = handoff / "fx_irs" / f"{pk}_ir.wav"
            proc, chosen_fx, d_rep = rg.run_drum_piece_gauntlet(
                piece_key=pk,
                raw_piece_audio=raw,
                ref_wet_path=ref_path,
                ir_path=ir_cand if ir_cand.exists() else None,
                fx_measured=(fx_measured_by_stem or {}).get(pk),
                base_fx=steps,
                ctx=ctx,
                n_samples=n_samples,
                sr=RATE,
            )
            spec["fx"] = chosen_fx
            if gauntlet_reports is not None:
                gauntlet_reports.append(d_rep)
        else:
            proc = fx.apply_fx_chain(raw, steps, ctx=ctx, sr=RATE) if steps else raw
        if ref_path.exists():
            matched, ref_arr = fx.exact_stem_rms_match(
                proc, ref_path, n_samples, trim_db=float(spec.get("trim_db", 0.0)), window_s=spec.get("window_s"), sr=RATE
            )
            rendered[pk] = matched
            refs[pk] = ref_arr
        else:
            rendered[pk] = proc
    return rendered, refs


# =============================================================================
# 3. ZERO-KEYWORD AUDIO-FIRST AUTO-RECIPE GENERATOR (WHEN NO --recipe IS GIVEN!)
# =============================================================================
def auto_build_recipe_from_manifest(
    handoff: Path,
    manifest: dict[str, Any],
    work_dir: Path,
    use_keyscape: bool = True,
    use_trilian: bool = True,
    live_host: str | None = None,
    retranscribe_drums: bool = True,
) -> dict[str, Any]:
    """
    Generate an anti-soupiness recipe purely from audio acoustics + structural track category
    (`drum`, `vocal`, `melodic`) — ZERO text/substring role matching on melodic instruments!
    """
    tracks_out: list[dict[str, Any]] = []
    audio_pass: list[dict[str, Any]] = []
    drum_cfg: dict[str, Any] | None = None
    bed_stems: list[str] = []

    for tr in manifest.get("tracks", []):
        tid = tr["id"]
        cat = str(tr.get("category") or "").lower()
        midi_rel = tr.get("midi")
        wet_list = tr.get("wet_stems") or []
        dry_list = tr.get("dry_stems") or []
        wet_rel = wet_list[0] if wet_list else None
        dry_rel = dry_list[0] if dry_list else None
        stem_key = Path(wet_rel).stem if wet_rel else tid

        # Structural pipeline lane routing ONLY: drum -> kit, vocal/no-midi -> unity audio passthrough
        is_drum = (cat == "drum") or (not cat and "drum" in tid.lower())
        is_vocal = (cat == "vocal") or (not cat and ("vocal" in tid.lower() or "harmon" in tid.lower()))

        if is_drum and midi_rel:
            wet_by_piece: dict[str, str] = {}
            for wrel in wet_list:
                wl = Path(wrel).stem.lower()
                for tag, slot in (
                    ("kick", "01_kick"),
                    ("clap", "03_drum_clap"),
                    ("rim", "04_drum_rimshot"),
                    ("stick", "04_drum_rimshot"),
                    ("snare", "02_snare"),
                    ("tom", "03_toms"),
                    ("hh", "04_hh"),
                    ("ride", "05_ride"),
                    ("crash", "05_crash"),
                ):
                    if tag in wl and slot not in wet_by_piece:
                        wet_by_piece[slot] = wrel
            drum_midi_abs = handoff / midi_rel
            # Preserve Voronoi-demuxed macro-firewall drum MIDIs (`piece_midis` / `voronoi_demux` / dedicated
            # clap or rimshot wet stems) instead of destructively overwriting `01_drums_adaptive_kit.mid`
            # with 4-piece `transcribe_drums_pro` (which would wipe GM 37 rimshot & GM 39 clap hits!).
            _has_demux_piece_midis = bool(tr.get("piece_midis")) or bool(
                ((tr.get("midi_metrics") or {}).get("voronoi_demux") or {}).get("engaged", False)
            ) or ("03_drum_clap" in wet_by_piece) or ("04_drum_rimshot" in wet_by_piece)
            # Stage 1: Bleed-subtracted, lag-locked universal drum MIDI transcription (only when not Voronoi-demuxed)
            if retranscribe_drums and (handoff / "stems_wet").is_dir() and (not (_has_demux_piece_midis and drum_midi_abs.is_file())):
                try:
                    t_rep = amp.transcribe_drums_pro(
                        handoff,
                        drum_midi_abs,
                        bpm=manifest.get("bpm"),
                        backup_orig=True,
                    )
                    print(f"  [DrumPro] Transcribed bleed-cleaned drum MIDI ({t_rep['n_total']} notes, {t_rep['elapsed_s']}s)", flush=True)
                except Exception as exc:
                    print(f"  [DrumPro] WARN transcribe_drums_pro fallback to existing MIDI ({exc})", flush=True)
            elif _has_demux_piece_midis and drum_midi_abs.is_file():
                print(
                    f"  [DrumPro] Preserved Voronoi/per-piece drum MIDIs ({sorted(wet_by_piece.keys())}) without destructive overwrite",
                    flush=True,
                )
            # Stage 3: Universal clean studio SFZ (+ optional live SSD5) drum kit matcher & shaper
            matched_drums: dict[str, Any] | None = None
            if drum_midi_abs.is_file() and (handoff / "stems_wet").is_dir():
                try:
                    dm_rep = dmp.match_drums_for_handoff(handoff, drum_midi_abs, live_host=live_host)
                    matched_drums = dm_rep.get("drums_recipe")
                    print(
                        f"  [DrumMatcher] Matched clean studio kit ({matched_drums.get('mode')}, "
                        f"{len(matched_drums.get('tracks', {}))} pieces, {dm_rep['elapsed_s']}s)",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"  [DrumMatcher] WARN match_drums_for_handoff fallback ({exc})", flush=True)

            # Ref-driven kick mono gate (Audit Item #25): NEVER hardcode `to_mono` on true-stereo commercial kicks!
            _kick_ref_rel = wet_by_piece.get("01_kick", "stems_wet/01_kick.wav")
            _kick_ref_abs = handoff / _kick_ref_rel
            _kick_side_pct = 0.0
            if _kick_ref_abs.is_file():
                _kr_a = fx.load_44k(_kick_ref_abs)
                _km = 0.5 * (_kr_a[:, 0] + _kr_a[:, 1])
                _ks = 0.5 * (_kr_a[:, 0] - _kr_a[:, 1])
                _kick_side_pct = 100.0 * float(np.sum(_ks ** 2) / (np.sum(_km ** 2) + np.sum(_ks ** 2) + 1e-18))
            _kick_fx = ([{"op": "to_mono"}] if _kick_side_pct < 0.5 else []) + [
                {"op": "filt_band", "hpf": 32, "lpf": 3200, "order": 2},
                {"op": "bell_eq", "freq_hz": 58, "gain_db": 2.4, "q": 0.95},
                {"op": "bell_eq", "freq_hz": 175, "gain_db": -3.2, "q": 1.1},
            ]
            drum_cfg = {
                "midi": midi_rel,
                "pieces": {
                    "01_kick": {"ref_wet": _kick_ref_rel, "width": 0.0 if _kick_side_pct < 0.5 else round(min(1.0, _kick_side_pct / 25.0), 2), "fx": _kick_fx},
                    "02_snare": {"ref_wet": wet_by_piece.get("02_snare", "stems_wet/02_snare.wav"), "width": 0.24, "fx": [{"op": "filt_band", "hpf": 95, "lpf": 14000, "order": 2}, {"op": "bell_eq", "freq_hz": 250, "gain_db": -2.4, "q": 1.0}, {"op": "bell_eq", "freq_hz": 1800, "gain_db": 2.2, "q": 1.0}, {"op": "hall_reverb", "rt60_s": 1.35, "wet": 0.06, "predelay_ms": 14, "hpf": 280, "lpf": 4200, "seed": 1}]},
                    "03_toms": {"ref_wet": wet_by_piece.get("03_toms", "stems_wet/03_toms.wav"), "width": 0.38, "fx": [{"op": "filt_band", "hpf": 60, "lpf": 5500, "order": 2}, {"op": "hall_reverb", "rt60_s": 1.15, "wet": 0.04, "predelay_ms": 12, "hpf": 260, "lpf": 3400, "seed": 2}]},
                    "04_hh": {"ref_wet": wet_by_piece.get("04_hh", "stems_wet/04_hh.wav"), "width": 0.30, "fx": [{"op": "filt_band", "hpf": 320, "order": 2}]},
                    "05_crash": {"ref_wet": wet_by_piece.get("05_crash", "stems_wet/05_crash.wav"), "width": 0.50, "fx": [{"op": "filt_band", "hpf": 650, "order": 2}]},
                    "05_ride": {"ref_wet": wet_by_piece.get("05_ride", "stems_wet/05_ride.wav"), "width": 0.50, "fx": [{"op": "filt_band", "hpf": 800, "order": 2}]},
                },
            }
            if matched_drums:
                drum_cfg.update(matched_drums)
                for pk, tcfg in (matched_drums.get("tracks") or {}).items():
                    if pk in drum_cfg["pieces"] and isinstance(tcfg, dict):
                        drum_cfg["pieces"][pk]["width"] = 0.0 if tcfg.get("mono_out") else float(tcfg.get("width", drum_cfg["pieces"][pk]["width"]))
            continue

        if not midi_rel or is_vocal:
            if wet_rel:
                _sk_l = stem_key.lower()
                _role_l = str(tr.get("role") or "").lower()
                _is_lead_v = ("lead" in _sk_l) and ("vox" in _sk_l or "vocal" in _sk_l)
                _is_back_v = (not _is_lead_v) and ("back" in _sk_l or "harmon" in _sk_l or is_vocal)
                if _is_lead_v:
                    _v_role = "lead_vocal"
                    _v_mode = "mono"
                elif _is_back_v:
                    if "adlib" in _sk_l or "mono" in _role_l:
                        _v_role = "backing_vocal_adlib"
                        _v_mode = "mono"
                    elif "chop" in _sk_l:
                        _v_role = "backing_vocal_chops"
                        _v_mode = "mono" if "mono" in _role_l else "poly"
                    elif "choir" in _sk_l or "harmon" in _sk_l:
                        _v_role = "backing_vocal_harmony_choir"
                        _v_mode = "poly"
                    else:
                        _v_role = "backing_harmonies"
                        _v_mode = "poly"
                else:
                    _v_role = "audio_fx"
                    _v_mode = "audio"
                audio_pass.append({
                    "key": stem_key,
                    "path": wet_rel,
                    "ref_wet": wet_rel,
                    "midi": midi_rel,
                    "is_lead_vocal": _is_lead_v,
                    "is_backing_vocal": _is_back_v,
                    "vocal_role": _v_role,
                    "vocal_mode": _v_mode,
                })
            continue

        # Melodic / Pitched track -> ZERO-KEYWORD acoustic patch selection!
        # When `live_host` is running (Rust VST3 host), bypass legacy `pedalboard`-based
        # `select_best_patch_closed_loop` completely and delegate directly to Stage A-0
        # (`_resolve_generic_synth_tracks_via_vector_and_neural`: 4,538-patch vector index +
        # Neural Inverse-Synth + live Rust VST3 audition across Trilian / Keyscape / Surge XT)!
        midi_abs = handoff / midi_rel
        wet_abs = (handoff / wet_rel) if wet_rel else None
        dry_abs = (handoff / dry_rel) if dry_rel else None
        if wet_abs and wet_abs.exists() and midi_abs.exists():
            if live_host:
                prof_src = dry_abs if (dry_abs and dry_abs.exists()) else wet_abs
                tprof = apm.analyze_target_track(midi_abs, prof_src, sr=RATE)
                is_bass = bool(tprof["is_bass"])
                hpf_auto = 26.0 if is_bass else max(35.0, min(140.0, float(tprof["f_lo98_hz"]) * 0.72))
                lpf_auto = max(14000.0, min(18000.0, float(tprof["f_hi98_hz"]) * 1.15))
                layer = {
                    "engine": "trilian" if (is_bass and use_trilian) else "surge",
                    "patch": "__INIT__",
                    "transpose_st": 12 if (is_bass and use_trilian) else 0,
                    "weight": 1.0,
                    "hpf_hz": round(hpf_auto, 1),
                    "lpf_hz": round(lpf_auto, 1),
                }
                fx_steps = []
                # Ref-driven bass mono gate (Audit Item #25): preserve stereo synth/chorus basses!
                _b_ref_a = fx.load_44k(wet_abs)
                _bm_r = 0.5 * (_b_ref_a[:, 0] + _b_ref_a[:, 1])
                _bs_r = 0.5 * (_b_ref_a[:, 0] - _b_ref_a[:, 1])
                _b_side_pct = 100.0 * float(np.sum(_bs_r ** 2) / (np.sum(_bm_r ** 2) + np.sum(_bs_r ** 2) + 1e-18))
                if is_bass and _b_side_pct < 0.5:
                    fx_steps.append({"op": "to_mono"})
                fx_steps.append({"op": "filt_band", "hpf": round(hpf_auto, 1), "lpf": round(lpf_auto, 1), "order": 1})
                sel = {"winner_match_pct": 0.0, "auditions": []}
            else:
                sel = apm.select_best_patch_closed_loop(
                    track_key=stem_key,
                    midi_path=midi_abs,
                    ref_dry_path=dry_abs,
                    ref_wet_path=wet_abs,
                    work_dir=work_dir,
                    use_keyscape=use_keyscape,
                    use_trilian=use_trilian,
                    top_surge=12,
                    top_keyscape=2,
                    top_trilian=8,
                    sr=RATE,
                )
                layer = sel["layer"]
                fx_steps = sel["fx"]
                tprof = sel["target_profile"]
                is_bass = bool(tprof["is_bass"])
            # Measure original wet stereo Side share AND active 25 ms L/R pan variance so mono-source
            # stems fold dry core to mono while genuinely stereo/panned stems (including stereo synth bass!)
            # preserve their true stereo image without hardcoded role lockouts.
            _ref_auto = fx.load_44k(wet_abs)
            _m_ra = 0.5 * (_ref_auto[:, 0] + _ref_auto[:, 1])
            _s_ra = 0.5 * (_ref_auto[:, 0] - _ref_auto[:, 1])
            _ref_side_pct = 100.0 * float(np.sum(_s_ra ** 2) / (np.sum(_m_ra ** 2) + np.sum(_s_ra ** 2) + 1e-18))
            _blk_ra = max(128, int(round(0.025 * RATE)))
            _n_ra = len(_ref_auto) // _blk_ra
            _ref_lr_std_db = 0.0
            if _n_ra >= 8:
                _rl_w = np.sqrt(np.mean(_ref_auto[: _n_ra * _blk_ra, 0].reshape(_n_ra, _blk_ra) ** 2, axis=1) + 1e-12)
                _rr_w = np.sqrt(np.mean(_ref_auto[: _n_ra * _blk_ra, 1].reshape(_n_ra, _blk_ra) ** 2, axis=1) + 1e-12)
                _rt_w = 0.5 * (_rl_w + _rr_w)
                _act_ra = _rt_w > max(1e-4, float(np.percentile(_rt_w, 95)) * 0.10)
                if int(np.sum(_act_ra)) >= 4:
                    _ref_lr_std_db = float(np.std(20.0 * np.log10((_rl_w[_act_ra] + 1e-9) / (_rr_w[_act_ra] + 1e-9))))
            _is_stereo_ref = (_ref_side_pct >= 2.2) or (_ref_lr_std_db >= 1.5)
            fx_m = tr.get("fx_measured") or {}
            _has_s4_rev = (not is_bass) and (bool(fx_m.get("has_wet_fx")) or float(fx_m.get("wet_mix_est_pct", 0.0) or 0.0) >= 14.0)
            _s4_wet_p = float(fx_m.get("wet_mix_est_pct", 0.0) or 0.0)
            _s4_rt60 = float(fx_m.get("rt60_s", 1.8) or 1.8)
            width = 1.0 if _has_s4_rev else ((0.38 if tprof["is_staccato"] else 0.52) if _is_stereo_ref else 0.0)
            # Route non-bass sustained polyphonic beds into the vocal-ducked anti-soup bed bus
            if (not is_bass) and (not tprof["is_staccato"]):
                bed_stems.append(stem_key)
            auto_pfx: dict[str, Any] = {
                "mono_out": (not _is_stereo_ref),
                "preserve_stereo_reverb": True if _has_s4_rev else False,
                "width_match_ref": bool(_is_stereo_ref or _has_s4_rev),
                "auto_lag_align": True,
                "stem_match_eq": {"max_db": 9.5, "section_aware": True},
                "multiband_dyn_eq": {
                    "mode": "bark_stft",
                    "sub_bark": 2,
                    "smooth_ms": 48.0,
                    "cut_thresh_db": 1.25,
                    "boost_thresh_db": 1.5,
                    "max_cut_db": 18.0,
                    "max_boost_db": 9.0,
                },
            }
            if is_bass:
                auto_pfx["kick_sub_carve"] = True
            # Seed Stage-4 measured reverb directly into both live post_fx AND offline fx_steps (non-bass only)
            if _has_s4_rev:
                _rw_cap = 0.20 if tprof["is_staccato"] else 0.36
                rev_wet = min(_rw_cap, max(0.06, _s4_wet_p / 100.0))
                rt60_m = min(2.65, max(0.95, _s4_rt60))
                auto_pfx["room_wet"] = round(rev_wet, 3)
                auto_pfx["room_rt60_s"] = round(rt60_m, 2)
                fx_steps.append({
                    "op": "hall_reverb",
                    "rt60_s": round(rt60_m, 2),
                    "wet": round(rev_wet, 3),
                    "predelay_ms": 18.0,
                    "hpf": max(240.0, float(tprof["f_lo98_hz"])),
                    "lpf": min(3600.0, float(tprof["f_hi98_hz"])),
                    "seed": (abs(hash(stem_key)) % 97) + 3,
                })
            tracks_out.append({
                "key": stem_key,
                "label": tr.get("role", stem_key),
                "midi": midi_rel,
                "ref_wet": wet_rel,
                "width": width,
                "layers": [layer],
                "fx": fx_steps,
                "post_fx": auto_pfx,
                "apply_stem_match_eq": True,
                "auto_resolve_patch": True if live_host else ((not is_bass) and str(layer.get("engine", "")).lower() == "surge"),
                "auto_resolve_patch_force": True if live_host else ((not is_bass) and str(layer.get("engine", "")).lower() == "surge"),
                "audition_summary": {
                    "winner_match_pct": sel["winner_match_pct"],
                    "target_profile": tprof,
                    "top_candidates": sel["auditions"][:10],
                },
            })
        else:
            # Rare fallback only when no reference audio exists at all (e.g. pure net-new MIDI)
            default_patch = FALLBACK_NEUTRAL_PATCH
            tracks_out.append({
                "key": stem_key,
                "label": tr.get("role", stem_key),
                "midi": midi_rel,
                "ref_wet": wet_rel,
                "width": 0.45,
                "layers": [{"engine": default_patch["engine"], "patch": default_patch["patch"], "weight": 1.0}],
                "fx": [{"op": "filt_band", "hpf": 120, "lpf": 4800, "order": 2}],
            })

    return {
        "song_slug": manifest.get("track_name", handoff.name),
        "title": f"{manifest.get('track_name', handoff.name)} (Unified Audio-Matched Auto-Recipe)",
        "handoff_dir": str(handoff.resolve()),
        "channel_strip_mode": "ddsp_v2",
        "auto_invert_fx": True,
        "auto_calibrate_midi_vel": True,
        "anti_soupiness": {
            "reverb_wet_scale": 0.65,
            "reverb_rt60_cap_s": 2.1,
            "reverb_hpf_min_hz": 250.0,
            "bed_bus_vocal_duck_db": 1.8,
            "bed_bus_mud_carve_db": -1.6,
        },
        "drums": drum_cfg,
        "tracks": tracks_out,
        "audio_passthrough": audio_pass,
        "bed_bus_stems": bed_stems,
        "sections": [],
        "solo_abs": [],
    }


# =============================================================================
# 4. MAIN UNIFIED PIPELINE EXECUTION
# =============================================================================
def _detect_live_rust_host(args_live_host: str | None, no_live_host: bool) -> str | None:
    if no_live_host:
        return None
    import urllib.request as _ur
    # Prefer dedicated pipeline render host (:8767) so background pipeline bounces NEVER
    # hijack or interrupt the user's interactive Stem Desk playback on :8766!
    cands = [args_live_host] if args_live_host else ["http://127.0.0.1:8767", "http://127.0.0.1:8766"]
    for cand in cands:
        if not cand:
            continue
        url_st = f"{cand.rstrip('/')}/api/native/status"
        for _attempt in range(3):
            try:
                with _ur.urlopen(url_st, timeout=2.5) as _resp:
                    if _resp.status == 200:
                        return cand.rstrip("/")
            except Exception:
                if _attempt < 2:
                    time.sleep(0.4)
                continue
    return None


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    import urllib.error as _ue
    import urllib.request as _ur
    req = _ur.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _ur.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except _ue.HTTPError as e:
        body_txt = ""
        try:
            body_txt = e.read().decode("utf-8", errors="ignore").strip()
        except Exception:
            pass
        raise RuntimeError(f"HTTP {e.code} POST {url}: {body_txt or e.reason}") from e


def _is_host_disconnect_exc(exc: BaseException) -> bool:
    """Return True if `exc` indicates a crashed/disconnected local Rust VST3 host (never HTTP 4xx/5xx)."""
    import http.client as _hc
    import urllib.error as _ue

    if isinstance(exc, _ue.HTTPError):
        return False
    cur: BaseException | None = exc
    seen: set[int] = set()
    for _ in range(5):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        if isinstance(cur, _ue.HTTPError):
            return False
        if isinstance(
            cur,
            (
                ConnectionResetError,
                ConnectionRefusedError,
                ConnectionAbortedError,
                BrokenPipeError,
                _hc.RemoteDisconnected,
            ),
        ):
            return True
        if isinstance(cur, _ue.URLError):
            rsn = getattr(cur, "reason", None)
            if isinstance(rsn, BaseException):
                cur = rsn
                continue
            return True
        if isinstance(cur, OSError):
            if getattr(cur, "winerror", None) in (10053, 10054, 10061) or getattr(cur, "errno", None) in (32, 104, 111):
                return True
        txt = str(cur)
        if ("10054" in txt) or ("10061" in txt) or ("RemoteDisconnected" in txt):
            return True
        nxt = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
        cur = nxt if isinstance(nxt, BaseException) else None
    return False


def _get_local_rust_host_ram_mb(live_host: str, timeout_s: float = 2.0) -> float | None:
    """Query `/api/native/status` for current Rust host RSS (`ram_mb`), or None if unreachable."""
    import urllib.request as _ur

    try:
        url = f"{str(live_host).rstrip('/')}/api/native/status"
        with _ur.urlopen(url, timeout=float(timeout_s)) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                val = data.get("ram_mb")
                return float(val) if val is not None else None
    except Exception:
        return None
    return None


def _is_host_timeout_exc(exc: BaseException) -> bool:
    """Return True if `exc` indicates a socket/HTTP read timeout on a wedged render thread."""
    import socket as _sock
    import urllib.error as _ue

    cur: BaseException | None = exc
    seen: set[int] = set()
    for _ in range(5):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        if isinstance(cur, (TimeoutError, _sock.timeout)):
            return True
        if isinstance(cur, _ue.URLError) and isinstance(getattr(cur, "reason", None), (TimeoutError, _sock.timeout)):
            return True
        txt = str(cur).lower()
        if ("timed out" in txt) or ("timeout" in txt):
            return True
        nxt = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
        cur = nxt if isinstance(nxt, BaseException) else None
    return False


def _recycle_local_rust_host(
    live_host: str,
    reason: str = "",
    allow_interactive_port: bool = False,
    timeout_s: float = 30.0,
) -> bool:
    """Cleanly recycle a local `stem-desk-host.exe` render daemon on 127.0.0.1:<port>.

    Clears accumulated third-party closed-source VST3 heap fragmentation (e.g., Spectrasonics
    STEAM Keyscape/Trilian 0xc0000005 or render-thread deadlocks after 100+ audition loads)
    and auto-recovers without changing audio DSP.
    For background render ports (`port != 8766`), launches with `--headless` (zero WASAPI /
    null-audio mode) so offline renders never touch the user's audio hardware or headset.
    Leaves the interactive `:8766` Stem Desk untouched unless `allow_interactive_port=True`.
    """
    import socket as _sock
    import urllib.parse as _up
    import urllib.request as _ur

    parsed = _up.urlparse(str(live_host or "").strip())
    host = (parsed.hostname or "").lower()
    port = parsed.port
    if host not in ("127.0.0.1", "localhost") or port is None or not (1 <= int(port) <= 65535):
        return False
    port_i = int(port)
    if port_i == 8766 and (not allow_interactive_port):
        return False
    exe_p = REPO.parent / "stem-desk-host" / "target" / "release" / "stem-desk-host.exe"
    if not exe_p.is_file():
        return False

    t0_rec = time.perf_counter()
    # 1. Stop ONLY a `stem-desk-host` process currently bound to `port_i` (never kills unrelated ports!)
    if os.name == "nt":
        ps_kill = (
            f"$pids = @(Get-NetTCPConnection -LocalPort {port_i} -State Listen -ErrorAction SilentlyContinue "
            f"| Select-Object -ExpandProperty OwningProcess -Unique); "
            f"foreach ($p in $pids) {{ "
            f"$pr = Get-Process -Id $p -ErrorAction SilentlyContinue; "
            f"if ($pr -and $pr.ProcessName -eq 'stem-desk-host') {{ "
            f"Stop-Process -Id $p -Force -ErrorAction SilentlyContinue }} }}"
        )
        try:
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_kill],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10.0,
                check=False,
            )
        except Exception:
            pass
    # Wait briefly for port release
    for _ in range(20):
        try:
            with _sock.create_connection((host, port_i), timeout=0.15):
                pass
            time.sleep(0.15)
        except OSError:
            break

    # 2. Spawn clean daemon: `--headless` (zero WASAPI) on non-8766 background render ports!
    cmd = [str(exe_p), "--serve", "--host", host, "--port", str(port_i)]
    if port_i != 8766:
        cmd.append("--headless")
    popen_kw: dict[str, Any] = {
        "cwd": str(exe_p.parent),
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if os.name == "nt":
        popen_kw["creationflags"] = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )
    try:
        subprocess.Popen(cmd, **popen_kw)
    except Exception as _sp_exc:
        print(f"  [LiveRust-Recycle] WARN failed to spawn stem-desk-host on :{port_i}: {_sp_exc}", flush=True)
        return False

    # 3. Wait for HTTP readiness on `/api/native/status`
    url_st = f"{live_host.rstrip('/')}/api/native/status"
    deadline = time.perf_counter() + float(timeout_s)
    while time.perf_counter() < deadline:
        try:
            with _ur.urlopen(url_st, timeout=1.5) as _resp:
                if _resp.status == 200:
                    dt_rec = time.perf_counter() - t0_rec
                    rsn_s = f" ({reason})" if reason else ""
                    print(
                        f"  [LiveRust-Recycle] Recycled local stem-desk-host on :{port_i} cleanly in {dt_rec:.1f}s{rsn_s}",
                        flush=True,
                    )
                    return True
        except Exception:
            time.sleep(0.25)
    print(f"  [LiveRust-Recycle] WARN stem-desk-host on :{port_i} did not pass status check within {timeout_s:.0f}s", flush=True)
    return False


def _measure_ref_spectral_edges(audio: np.ndarray, sr: int = RATE) -> tuple[float, float]:
    """Return (edge95_hz, edge99_hz) cumulative spectral power rolloff frequencies above 40 Hz."""
    from scipy.signal import welch as _welch_re
    arr = np.asarray(audio, dtype=np.float64)
    m = arr.mean(axis=1) if arr.ndim == 2 else arr
    if len(m) < 4096 or float(np.sqrt(np.mean(m * m))) < 1e-6:
        return 8000.0, 14000.0
    f, P = _welch_re(m, fs=sr, nperseg=4096, noverlap=2048)
    bm = f >= 40.0
    if not np.any(bm):
        return 8000.0, 14000.0
    fb = f[bm]
    pb = np.maximum(P[bm], 0.0)
    cs = np.cumsum(pb)
    tot = float(cs[-1])
    if tot <= 1e-18:
        return 8000.0, 14000.0
    e95 = float(fb[min(len(fb) - 1, int(np.searchsorted(cs, 0.95 * tot)))])
    e99 = float(fb[min(len(fb) - 1, int(np.searchsorted(cs, 0.99 * tot)))])
    return round(e95, 1), round(e99, 1)


def _dry_cache_sha16(key_obj: dict[str, Any], midi_path: Path | None) -> str:
    """Deterministic 16-hex SHA-256 cache key for a content-addressed Rust dry VST/SFZ bounce."""
    h = hashlib.sha256()
    h.update(json.dumps(key_obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8"))
    h.update(b"|MID|")
    if midi_path is not None and midi_path.is_file():
        h.update(midi_path.read_bytes())
    return h.hexdigest()[:16]


def _build_auto_tier4_synth_automation(
    tk: str,
    layer0: dict[str, Any],
    ref_arr: np.ndarray,
    dur_s: float,
    sr: int = RATE,
) -> dict[str, list[list[float]]]:
    """
    General, song-agnostic, bidirectional Tier-4 Time-Varying Filter & Noise Automation Generator
    for non-bass Surge XT stems.

    Analyzes `ref_arr` across contiguous 4.0 s windows from 0.0 s to `dur_s`:
      - Measures active-window 4.0-16.0 kHz HF energy share and 60-16000 Hz spectral centroid.
      - Dark sections (low HF share < 0.04 or low centroid): smoothly closes cutoff down toward
        `max(0.28, base_f - 0.22)` and scales `a_noise_volume` down (0.35x..0.60x) so dark intros
        never emit harsh HF static.
      - Bright sections (high HF share >= 0.12 or high centroid): smoothly opens `a_filter_1_cutoff`
        up toward `min(0.92, base_f1 + 0.24)`, `a_filter_2_cutoff` up toward `min(0.95, base_f2 + 0.26)`,
        and lifts `a_noise_volume` so bright passages carry genuine air right out of Surge XT.
      - Smooths knots with Gaussian sigma=1.0 windows and emits curves only when span >= 0.06.
    """
    from scipy.ndimage import gaussian_filter1d as _gf1d_t4

    n_samp = len(ref_arr)
    if n_samp < sr:
        return {}
    mono_ref = ref_arr.mean(axis=1) if ref_arr.ndim == 2 else np.asarray(ref_arr, dtype=np.float64)
    hf_ref = fx.filt_band(ref_arr, hpf=4000.0, lpf=16000.0, order=2, sr=sr)
    hf_mono = hf_ref.mean(axis=1) if hf_ref.ndim == 2 else hf_ref

    win_n = int(round(4.0 * sr))
    n_win = max(1, int(math.ceil(n_samp / float(win_n))))
    t_mid = np.zeros(n_win, dtype=np.float64)
    rms_db = np.full(n_win, -120.0, dtype=np.float64)
    hf_share = np.zeros(n_win, dtype=np.float64)
    centroid = np.full(n_win, 1000.0, dtype=np.float64)

    for i in range(n_win):
        a = i * win_n
        b = min(n_samp, a + win_n)
        t_mid[i] = 0.5 * (a + b) / float(sr)
        seg = mono_ref[a:b]
        if len(seg) < 512:
            continue
        e_tot = float(np.mean(seg * seg)) + 1e-18
        rms_db[i] = 10.0 * math.log10(e_tot)
        e_hf = float(np.mean(hf_mono[a:b] * hf_mono[a:b]))
        hf_share[i] = e_hf / e_tot
        sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
        freqs = np.fft.rfftfreq(len(seg), 1.0 / float(sr))
        fmask = (freqs >= 60.0) & (freqs <= 16000.0)
        p_sum = float(np.sum(sp[fmask]))
        if p_sum > 1e-18:
            centroid[i] = float(np.sum(freqs[fmask] * sp[fmask]) / p_sum)

    pk_db = float(np.max(rms_db))
    if pk_db < -62.0:
        return {}
    act_mask = rms_db > max(-62.0, pk_db - 26.0)
    idx_act = np.where(act_mask)[0]
    if len(idx_act) < 2:
        return {}

    med_hf = float(np.median(hf_share[act_mask]))
    med_cent = float(np.median(centroid[act_mask]))
    u_raw = np.zeros(n_win, dtype=np.float64)
    for i in idx_act:
        rel_hf = float(np.clip(math.log2((hf_share[i] + 5e-4) / (med_hf + 5e-4)) / 1.4, -1.0, 1.0))
        rel_c = float(np.clip(math.log2((centroid[i] + 100.0) / (med_cent + 100.0)) / 0.55, -1.0, 1.0))
        u_rel = 0.65 * rel_hf + 0.35 * rel_c
        if hf_share[i] < 0.04 and centroid[i] < 1400.0:
            u_abs = (
                -0.65 * float(np.clip((0.04 - hf_share[i]) / 0.035, 0.0, 1.0))
                - 0.35 * float(np.clip((1400.0 - centroid[i]) / 700.0, 0.0, 1.0))
            )
        elif hf_share[i] >= 0.08 or centroid[i] >= 1750.0:
            u_abs = (
                0.65 * float(np.clip((hf_share[i] - 0.05) / 0.07, 0.0, 1.0))
                + 0.35 * float(np.clip((centroid[i] - 1500.0) / 700.0, 0.0, 1.0))
            )
        else:
            u_abs = 0.0
        u_raw[i] = float(np.clip(0.60 * u_rel + 0.40 * u_abs, -1.0, 1.0))

    u_interp = np.interp(np.arange(n_win, dtype=np.float64), idx_act.astype(np.float64), u_raw[idx_act])
    u_sm = np.clip(_gf1d_t4(u_interp, sigma=1.0, mode="nearest"), -1.0, 1.0)

    po = dict(layer0.get("param_overrides") or {})
    base_f1 = float(po.get("a_filter_1_cutoff", 0.65) or 0.65)
    fcfg_l = str(po.get("a_filter_configuration", "Serial 1") or "Serial 1").lower()
    noise_route_l = str(po.get("a_noise_route", "") or "").lower()
    uses_f2 = ("dual" in fcfg_l) or ("filter 2" in noise_route_l) or ("a_filter_2_cutoff" in po)
    base_f2 = float(po.get("a_filter_2_cutoff", 0.68) or 0.68)
    noise_muted = float(po.get("a_noise_mute", 1.0)) >= 0.5
    base_nv = float(po.get("a_noise_volume", 0.0) or 0.0)
    uses_noise = (not noise_muted) and (base_nv >= 0.02)

    def _to_knots(vals: np.ndarray, lo: float, hi: float) -> list[list[float]]:
        vc = np.clip(vals, lo, hi)
        pts: list[list[float]] = [[0.0, round(float(vc[0]), 4)]]
        for i_k in range(len(vc)):
            tk_s = round(float(t_mid[i_k]), 2)
            vk = round(float(vc[i_k]), 4)
            if tk_s - pts[-1][0] >= 0.05:
                pts.append([tk_s, vk])
            else:
                pts[-1][1] = vk
        end_t = round(float(dur_s), 2)
        if end_t - pts[-1][0] >= 0.05:
            pts.append([end_t, round(float(vc[-1]), 4)])
        else:
            pts[-1][1] = round(float(vc[-1]), 4)
        return pts

    curves: dict[str, list[list[float]]] = {}

    # Physics-calibrated Surge XT exponential cutoff bounds:
    # Surge raw 0.50 ~= 440 Hz, 0.68 ~= 1.6 kHz, 0.80 ~= 4.4 kHz, 0.88 ~= 8.8 kHz.
    # For airy dual-filter shimmer synths (Filter 2 + noise carrying the sparkle), keep Filter 1
    # warm/moderate (~0.60..0.72) so sawtooth harmonics don't spike Bark 19, while opening Filter 2 up to 0.96!
    _is_bright_t4 = (med_cent >= 1800.0) or (med_hf >= 0.08)
    _is_airy_dual = bool(_is_bright_t4 and uses_f2 and uses_noise and base_nv >= 0.40)
    if _is_airy_dual:
        f1_lo = max(0.82, base_f1 - 0.04)
        f1_hi = min(0.95, base_f1 + 0.07)
        f1_vals = np.where(u_sm >= 0.0, base_f1 + u_sm * (f1_hi - base_f1), base_f1 + u_sm * (base_f1 - f1_lo))
        if float(np.max(f1_vals) - np.min(f1_vals)) >= 0.06:
            curves["a_filter_1_cutoff"] = _to_knots(f1_vals, 0.82, 0.95)
    else:
        f1_lo = max(0.68 if _is_bright_t4 else 0.45, base_f1 - (0.06 if _is_bright_t4 else 0.10))
        f1_hi = min(0.88 if _is_bright_t4 else 0.83, base_f1 + (0.16 if _is_bright_t4 else 0.14))
        f1_vals = np.where(u_sm >= 0.0, base_f1 + u_sm * (f1_hi - base_f1), base_f1 + u_sm * (base_f1 - f1_lo))
        if float(np.max(f1_vals) - np.min(f1_vals)) >= 0.06:
            curves["a_filter_1_cutoff"] = _to_knots(f1_vals, 0.66 if _is_bright_t4 else 0.42, 0.88 if _is_bright_t4 else 0.84)

    if uses_f2:
        f2_lo = max(0.84 if _is_airy_dual else 0.62, base_f2 - 0.08)
        f2_hi = min(0.96 if _is_airy_dual else 0.92, base_f2 + 0.22)
        f2_vals = np.where(u_sm >= 0.0, base_f2 + u_sm * (f2_hi - base_f2), base_f2 + u_sm * (base_f2 - f2_lo))
        if float(np.max(f2_vals) - np.min(f2_vals)) >= 0.06:
            curves["a_filter_2_cutoff"] = _to_knots(f2_vals, 0.82 if _is_airy_dual else 0.60, 0.96 if _is_airy_dual else 0.93)

    if uses_noise:
        _nv_cap = 0.98 if (_is_airy_dual or base_nv >= 0.50) else 0.75
        nv_vals = np.where(u_sm >= 0.0, base_nv * (1.0 + 0.35 * u_sm), base_nv * (1.0 + 0.18 * u_sm))
        nv_vals = np.clip(nv_vals, 0.0, _nv_cap)
        if float(np.max(nv_vals) - np.min(nv_vals)) >= 0.06:
            curves["a_noise_volume"] = _to_knots(nv_vals, 0.0, _nv_cap)

    return curves


def _apply_stage0_surge_guards_to_track(
    tr_s: dict[str, Any],
    ref_wet_arr: np.ndarray | None,
    *,
    sr: int = RATE,
) -> None:
    """Shared Stage-0 Surge XT Guard (pitch-bend +-2 st, drift/chorus lock, dark-stem tine mute, anti-click EG).
    Called identically by BOTH `run_unified_handoff` AND `--simulate-stem --sim-bounce-vst` for 1:1 parity!"""
    import re as _re_sg

    _tk_s = str(tr_s.get("key") or "")
    _surge_root = Path(r"C:\ProgramData\Surge XT")
    _is_mel_nb = (ref_wet_arr is not None) and ("bass" not in _tk_s.lower())
    if _is_mel_nb:
        _ref_sl = ref_wet_arr[: min(len(ref_wet_arr), 120 * sr)]
        _, _, _sp_flo, _sp_fhi = adp.infer_acoustic_pitch_band(
            _ref_sl, sr, default_f_lo=130.0, default_f_hi=1600.0,
        )
        _orig_sp = adp.measure_spectral_pitch_spread_cents(
            _ref_sl, sr, f_lo=_sp_flo, f_hi=_sp_fhi,
        )
        _stem_e95_hz, _ = _measure_ref_spectral_edges(_ref_sl, sr)
    else:
        _orig_sp = {"available": False, "fwhm_ct": 0.0}
        _stem_e95_hz = 8000.0
    _stem_is_pitch_tight = bool(_orig_sp.get("available") and float(_orig_sp.get("fwhm_ct", 99.0)) <= 28.0)
    _stem_is_dark = _is_mel_nb and (_stem_e95_hz <= 2600.0)
    for _lyr_s in tr_s.get("layers", []):
        if str(_lyr_s.get("engine", "")).lower() != "surge":
            continue
        _po_s = dict(_lyr_s.get("param_overrides") or {})
        _po_s.pop("a_pitch", None)
        _po_s.pop("b_pitch", None)
        _pb_r_str = f"{int(round(max(2.0, float(_lyr_s.get('pb_range', 2.0) or 2.0))))} semitones"
        _po_s["a_pitch_bend_up_range"] = _pb_r_str
        _po_s["a_pitch_bend_down_range"] = _pb_r_str
        _po_s["b_pitch_bend_up_range"] = _pb_r_str
        _po_s["b_pitch_bend_down_range"] = _pb_r_str
        _pat_s = str(_lyr_s.get("patch") or "")
        _fxp_path = _surge_root / _pat_s if _pat_s and _pat_s != "__INIT__" else None
        if _fxp_path is not None and not _fxp_path.is_file():
            print(f"  [Surge-Guard] WARN {_tk_s}: patch '{_pat_s}' does NOT exist at {_fxp_path}!", flush=True)
        _fxp_txt = ""
        if _fxp_path is not None and _fxp_path.is_file():
            try:
                _fxp_txt = _fxp_path.read_bytes().decode("latin1", errors="ignore")
            except Exception:
                _fxp_txt = ""
        if _stem_is_pitch_tight and not bool(_lyr_s.get("allow_synth_drift", False)):
            _po_s.setdefault("a_osc_drift", 0.0)
            _po_s.setdefault("b_osc_drift", 0.0)
            if '<fx5_type type="0" value="2"' in _fxp_txt or '<fx6_type type="0" value="2"' in _fxp_txt:
                _po_s.setdefault("a_send_fx_1_level", 0.0)
                _po_s.setdefault("b_send_fx_1_level", 0.0)
        if _stem_is_dark and _fxp_txt and not bool(_lyr_s.get("allow_high_tine", False)):
            for _sc_l in ("a", "b"):
                for _oi in (2, 3):
                    _mm = _re_sg.search(rf'<{_sc_l}_mute_o{_oi}\s+[^>]*value="([^"]+)"', _fxp_txt)
                    _mo = _re_sg.search(rf'<{_sc_l}_osc{_oi}_octave\s+[^>]*value="([^"]+)"', _fxp_txt)
                    _mp = _re_sg.search(rf'<{_sc_l}_osc{_oi}_pitch\s+[^>]*value="([^"]+)"', _fxp_txt)
                    if _mm and float(_mm.group(1)) == 0.0:
                        _tot_st = (float(_mo.group(1)) * 12.0 if _mo else 0.0) + (float(_mp.group(1)) if _mp else 0.0)
                        if _tot_st >= 19.0:
                            _po_s.setdefault(f"{_sc_l}_osc_{_oi}_mute", 1.0)
                            _po_s.setdefault(f"{_sc_l}_osc_{_oi}_volume", 0.0)
                            print(
                                f"  [Surge-TineGuard] {_tk_s} ({Path(_pat_s).name}): dark ref_95%={_stem_e95_hz:.0f}Hz -> muted {_sc_l}_osc_{_oi} (+{_tot_st:.1f}st metallic tine)",
                                flush=True,
                            )
        if not bool(_lyr_s.get("allow_zero_attack", False)):
            for _atk_k in ("a_amp_eg_attack", "b_amp_eg_attack"):
                if _atk_k in _po_s:
                    try:
                        if float(_po_s[_atk_k]) < 0.04:
                            _po_s[_atk_k] = 0.04
                    except (TypeError, ValueError):
                        pass
            if _pat_s == "__INIT__" and "a_amp_eg_attack" not in _po_s:
                _po_s["a_amp_eg_attack"] = 0.04
        _lyr_s["param_overrides"] = _po_s


def _safe_load_dry_or_wet_44k(
    ref_dry_p: Path | None,
    ref_wet_p: Path,
    n_samples: int,
) -> tuple[np.ndarray, Path]:
    """Load `ref_dry_p` if readable at 44.1 kHz, falling back cleanly to `ref_wet_p` on corrupt/unreadable dry WAVs."""
    if ref_dry_p is not None and ref_dry_p.is_file():
        try:
            arr_d = fx.load_44k(ref_dry_p)[:n_samples]
            if len(arr_d) > 0:
                return arr_d, ref_dry_p
        except Exception:
            pass
    return fx.load_44k(ref_wet_p)[:n_samples], ref_wet_p


def _stage2_melodic_parent_family(tk: str) -> str | None:
    """Return Stage-1 parent family (`other`/`piano`/`guitar`) for melodic Stage-2 sibling grouping (never bass/drums/vocals)."""
    import re as _re_fam  # noqa: PLC0415
    s = _re_fam.sub(r"^\d+_", "", str(tk or "").strip().lower())
    for fam in ("other", "piano", "guitar"):
        if s == fam or s.startswith(fam + "_"):
            return fam
    return None


def _resolve_stem_pre_tune_cents(
    tk: str,
    tun_ct_global: float,
    tun_ct_engaged: bool,
    tun_consensus: dict[str, Any] | None = None,
    *,
    is_bass: bool = False,
) -> float:
    """Resolve per-stem concert A4 offset (cents) without cross-stem averaging loss.

    When a multi-track song mixes an out-of-440 chopped sample or sharp live instrument with an in-tune
    sibling (e.g. `+28.7 ct` pad vs `-18.0 ct` bass, or `+24.3 ct` bass / `+22.9 ct` guitar vs `+0.3 ct`
    keys), preserves each stem's own high-confidence A4 offset (`n_pks >= 12` harmonic / `>= 6` bass,
    `|ct_s| <= 55 ct`, `|ct_s - base_ct| >= 10 ct`), while keeping tightly aligned songs untouched.
    """
    base_ct = float(tun_ct_global) if bool(tun_ct_engaged) else 0.0
    if not isinstance(tun_consensus, dict):
        return base_ct
    by_ct = tun_consensus.get("by_stem_ct") or {}
    by_pks = tun_consensus.get("by_stem_peaks") or {}
    ct_raw = by_ct.get(tk)
    if ct_raw is None:
        return base_ct
    try:
        ct_s = float(ct_raw)
        n_pks = int(by_pks.get(tk, 0))
    except Exception:
        return base_ct
    min_pks = 6 if is_bass else 12
    if math.isfinite(ct_s) and n_pks >= min_pks and abs(ct_s) <= 55.0 and abs(ct_s - base_ct) >= 10.0:
        return round(ct_s, 1) if abs(ct_s) >= 8.0 else 0.0
    return base_ct


def _audit_neutral_harmonic_midi_h1(
    ref_mono: np.ndarray,
    midi_notes: list[dict[str, Any]] | None,
    sr: int = RATE,
    *,
    ref_mix_mono: np.ndarray | None = None,
    is_bass: bool = False,
    a4_ref_hz: float | None = None,
) -> dict[str, Any]:
    """Deterministic pure-harmonic MIDI-truth Gate H1 probe (`H1 + 0.25*H2 + 0.10*H3`, zero VST coloration).

    Runs strictly in memory (~0.2 s) whenever a colored VST patch fails `Dry-VST Gate H1` so
    `training_admission_v2` can cleanly separate true MIDI pitch errors from VST overtone/release mismatch
    without AutoSFZ chord-bleed contamination or silent `{}` skips.
    """
    n_s = len(ref_mono)
    if (not midi_notes) or n_s < int(0.8 * sr):
        return {"passed": False, "p05": 0.0, "wrong": 0, "m2x": 0, "miss": 0, "tun_ct": 0.0, "n_regions": 0, "source": "neutral_harmonic_midi_probe"}
    if a4_ref_hz is not None and float(a4_ref_hz) > 300.0:
        a4_hz = float(a4_ref_hz)
        a4_ct = round(1200.0 * math.log2(a4_hz / 440.0), 1)
    else:
        a4_hz, a4_ct = adp.resolve_ref_a4_hz(ref_mono, int(sr), is_bass=bool(is_bass))
    y = np.zeros(n_s, dtype=np.float64)
    nyq_lim = 0.45 * float(sr)
    for mn in midi_notes:
        pm = int(mn.get("pitch", 60))
        s0 = max(0, int(round(float(mn.get("start", 0.0)) * sr)))
        s1 = min(n_s, int(round(float(mn.get("end", 0.0)) * sr)))
        if s1 - s0 < 64:
            continue
        f0 = a4_hz * (2.0 ** ((pm - 69.0) / 12.0))
        if f0 <= 16.0 or f0 >= nyq_lim:
            continue
        vel = max(1, min(127, int(mn.get("vel", mn.get("velocity", 80)))))
        amp_v = (vel / 127.0) ** 1.5
        t = np.arange(s1 - s0, dtype=np.float64) / float(sr)
        env = np.exp(-t / 1.4)
        atk = min(len(t), int(0.010 * sr))
        rel = min(len(t), int(0.025 * sr))
        if atk > 1:
            env[:atk] *= np.linspace(0.0, 1.0, atk)
        if rel > 1:
            env[-rel:] *= np.linspace(1.0, 0.0, rel)
        sig = np.sin(2.0 * np.pi * f0 * t)
        if 2.0 * f0 < nyq_lim:
            sig += 0.25 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
        if 3.0 * f0 < nyq_lim:
            sig += 0.10 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
        y[s0:s1] += amp_v * env * sig
    # REDUCTION_OK: axis=full_stem_rms_gain_match | risk=level_offset | preserved=strictly_for_in_memory_neutral_probe_matching_worker_dry_vst_audit_scale
    rms_y = float(np.sqrt(np.mean(y ** 2) + 1e-18))
    rms_r = float(np.sqrt(np.mean(np.asarray(ref_mono, dtype=np.float64) ** 2) + 1e-18))
    if rms_y > 1e-7 and rms_r > 1e-7:
        y = y * (rms_r / rms_y)
    h1_n = adp.audit_bar_level_harmony_h1(
        np.asarray(ref_mono, dtype=np.float32),
        y.astype(np.float32),
        int(sr),
        ref_mix_mono=ref_mix_mono,
        is_bass=bool(is_bass),
        dry_mode=True,
        midi_notes=midi_notes,
        a4_ref_hz=a4_hz,
    )
    return {
        "passed": bool(h1_n.get("passed", False)),
        "p05": round(float(h1_n.get("p05_1s_chroma_cos", 0.0)), 4),
        "min_cos": round(float(h1_n.get("min_1s_chroma_cos", 0.0)), 4),
        "wrong": int(h1_n.get("wrong_tone_events", 0)),
        "m2x": int(h1_n.get("cross_oct_m2_events", 0)),
        "miss": int(h1_n.get("missing_tone_events", 0)),
        "tun_ct": round(float(a4_ct), 2),
        "n_regions": 0,
        "source": "neutral_harmonic_midi_probe",
    }


def _resolve_family_pre_tune_cents(
    items: list[tuple[str, Path]],
    tun_ct_global: float,
    tun_ct_engaged: bool,
    tun_consensus: dict[str, Any] | None,
) -> float:
    base_ct = float(tun_ct_global) if bool(tun_ct_engaged) else 0.0
    cts = [_resolve_stem_pre_tune_cents(tk_f, tun_ct_global, tun_ct_engaged, tun_consensus, is_bass=False) for tk_f, _ in items]
    # REDUCTION_OK: axis=sibling_family_pre_tune_cents | risk=divergent_sibling_tuning | preserved=only_applied_when_max_minus_min_le_8ct_else_fallback
    return float(np.median(cts)) if (cts and (max(cts) - min(cts)) <= 8.0) else base_ct


def _compute_sepfree_parent_context(
    recipe: dict[str, Any],
    handoff: Path,
    n_samples: int,
    *,
    tun_ct_global: float = 0.0,
    tun_ct_engaged: bool = False,
    tun_consensus: dict[str, Any] | None = None,
    target_families: set[str] | None = None,
    b4_decode_mode: str = "v6_default",
    b4_model_variant: str = "b4_sepfree_6b",
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[np.ndarray]]]:
    """Stage 6B Arm 3 (`D-S6B-P3`) + Tier 2: Run separator-free B4 on exact unsplit Stage-2 sibling sums."""
    import hybrid_b4_step3_bridge as hb4  # noqa: PLC0415

    fam_tracks: dict[str, list[tuple[str, Path]]] = {}
    for tr in recipe.get("tracks", []):
        tk = str(tr.get("key") or "")
        fam = _stage2_melodic_parent_family(tk)
        if not fam or (target_families is not None and fam not in target_families):
            continue
        ref_rel = tr.get("ref_wet") or f"stems_wet/{tk}.wav"
        ref_p = handoff / ref_rel
        if not ref_p.is_file():
            ref_p = handoff / "stems_wet" / f"{tk}.wav"
        if ref_p.is_file():
            fam_tracks.setdefault(fam, []).append((tk, ref_p))

    parent_events_by_tk: dict[str, list[dict[str, Any]]] = {}
    other_refs_by_tk: dict[str, list[np.ndarray]] = {}
    pre_ct = float(tun_ct_global) if tun_ct_engaged else 0.0

    for fam, items in fam_tracks.items():
        if len(items) < 2:
            continue
        loaded: list[tuple[str, np.ndarray]] = []
        ref_sum = np.zeros((n_samples, 2), dtype=np.float32)
        for tk, rp in items:
            rw = fx.load_44k(rp)[:n_samples]
            if len(rw) < n_samples:
                rw = np.vstack([rw, np.zeros((n_samples - len(rw), 2), dtype=rw.dtype)])
            rw_f = np.ascontiguousarray(rw[:, :2], dtype=np.float32)
            loaded.append((tk, rw_f))
            ref_sum += rw_f
        _fam_pre_ct = _resolve_family_pre_tune_cents(items, tun_ct_global, tun_ct_engaged, tun_consensus)
        ref_440, r_tune = hb4.varispeed_center_audio_to_a440(ref_sum, _fam_pre_ct, sr=RATE)
        _dec_par = str(b4_decode_mode or "v6_default").strip().lower()
        p_res = hb4.transcribe_isolated_stem_b4(
            ref_440,
            sr=RATE,
            is_bass=False,
            macro_window_s=36.0,
            overlap_s=3.0,
            b4_model_variant=str(b4_model_variant or "b4_sepfree_6b"),
            b4_decode_mode=_dec_par,
        )
        p_evs = list(p_res.get("events_k1") or [])
        if r_tune != 1.0:
            p_evs = [
                dict(ev, onset_s=round(float(ev["onset_s"]) / r_tune, 5), offset_s=round(float(ev["offset_s"]) / r_tune, 5))
                for ev in p_evs
            ]
        print(
            f"  [StageA-SepFreeParent] family={fam} dec={_dec_par} siblings={[k for k, _ in loaded]} -> "
            f"unsplit_events={len(p_evs)} | VRAM={float(p_res.get('peak_vram_mb', 0.0))/1024.0:.2f}GB Wall={p_res.get('b4_wall_s', 0.0):.1f}s",
            flush=True,
        )
        for i, (tk, _) in enumerate(loaded):
            parent_events_by_tk[tk] = p_evs
            other_refs_by_tk[tk] = [arr for j, (_, arr) in enumerate(loaded) if j != i]

    return parent_events_by_tk, other_refs_by_tk


def _transcribe_recipe_melodic_midis_b4(
    recipe: dict[str, Any],
    handoff: Path,
    work_dir: Path,
    n_samples: int,
    *,
    melodic_midi_source: str = "b4_hygiene",
    b4_model_variant: str = "b4_frozen",
    b4_decode_mode: str = "v6_default",
    only_stems: set[str] | None = None,
    tun_ct_global: float = 0.0,
    tun_ct_engaged: bool = False,
    tun_consensus: dict[str, Any] | None = None,
    song_dur_s: float = 0.0,
    orig_mix_mono: np.ndarray | None = None,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Stage A-B4 (`Part B-2A-1` / `Stage 4B-1` / `Stage 6B Arm 3`): Canonical byte-frozen `B4`, `B4-DA v3`, or
    `b4_sepfree_6b` + `Step 3` velocity melodic MIDI cutover. Writes strictly under `work_dir / "b4_midi"`."""
    import hybrid_b4_step3_bridge as hb4  # noqa: PLC0415

    apply_hygiene = (str(melodic_midi_source).strip().lower() != "b4_raw")
    b4_dir = work_dir / "b4_midi"
    b4_dir.mkdir(parents=True, exist_ok=True)
    cal_map: dict[str, Path] = {}
    reports: dict[str, Any] = {}
    sepfree_parent_by_tk: dict[str, list[dict[str, Any]]] = {}
    sepfree_others_by_tk: dict[str, list[np.ndarray]] = {}
    try:
        if str(b4_model_variant).strip().lower() in ("b4_sepfree_6b", "b4_tier2_ewald", "b4_tier2_zeeman"):
            tgt_fams: set[str] | None = None
            if only_stems:
                tgt_fams = {f for tk_s in only_stems for f in (_stage2_melodic_parent_family(tk_s),) if f}
            sepfree_parent_by_tk, sepfree_others_by_tk = _compute_sepfree_parent_context(
                recipe, handoff, n_samples,
                tun_ct_global=tun_ct_global, tun_ct_engaged=tun_ct_engaged,
                tun_consensus=tun_consensus,
                target_families=tgt_fams, b4_decode_mode=b4_decode_mode,
                b4_model_variant=str(b4_model_variant).strip().lower(),
            )
        for tr in recipe.get("tracks", []):
            tk = str(tr.get("key") or "")
            if not tk:
                continue
            mid_rel = tr.get("midi")
            src_mp = (Path(mid_rel) if Path(mid_rel).is_absolute() else (handoff / mid_rel)) if mid_rel else None
            _var_sfx = f"_{b4_model_variant}" if b4_model_variant != "b4_frozen" else ""
            _dec_sfx = f"_{b4_decode_mode}" if b4_decode_mode != "v6_default" else ""
            out_mp = b4_dir / f"{tk}_{melodic_midi_source}{_var_sfx}{_dec_sfx}.mid"
            if only_stems and tk not in only_stems:
                if out_mp.is_file():
                    cal_map[tk] = out_mp
                    reports[tk] = {"reused_frozen": True, "out_midi_path": str(out_mp)}
                continue
            ref_rel = tr.get("ref_wet") or f"stems_wet/{tk}.wav"
            ref_wet_p = handoff / ref_rel
            if not ref_wet_p.is_file():
                ref_wet_p = handoff / "stems_wet" / f"{tk}.wav"
            if not ref_wet_p.is_file():
                continue
            ref_w = fx.load_44k(ref_wet_p)[:n_samples]
            if len(ref_w) < n_samples:
                ref_w = np.vstack([ref_w, np.zeros((n_samples - len(ref_w), 2), dtype=ref_w.dtype)])
            is_bass = "bass" in tk.lower()
            _pb_secs = [
                (
                    float(ly.get("t_start_s", 0.0)),
                    float(ly.get("t_end_s", max(song_dur_s, n_samples / float(RATE)) + 5.0)),
                    float(ly.get("midi_pb_range", ly.get("pb_range", 2.0))),
                )
                for ly in (tr.get("layers") or [])
                if isinstance(ly, dict)
            ]
            _tun_secs = [
                (
                    float(ly.get("t_start_s", 0.0)),
                    float(ly.get("t_end_s", max(song_dur_s, n_samples / float(RATE)) + 5.0)),
                    float(ly["tuning_cents"]),
                )
                for ly in (tr.get("layers") or [])
                if isinstance(ly, dict) and ly.get("tuning_cents") is not None
            ]
            _tk_pre_tune_b4 = _resolve_stem_pre_tune_cents(
                tk, tun_ct_global, tun_ct_engaged, tun_consensus, is_bass=is_bass,
            )
            b4_rep = hb4.transcribe_melodic_stem_to_b4_midi(
                ref_w,
                out_mp,
                sr=RATE,
                stem_key=tk,
                is_bass=is_bass,
                legacy_midi_path=(src_mp if (src_mp is not None and src_mp.is_file()) else None),
                ref_mix_mono=orig_mix_mono,
                pre_tune_cents=_tk_pre_tune_b4,
                pb_range_sections=_pb_secs or None,
                section_tuning_cents=_tun_secs or None,
                apply_hygiene=apply_hygiene,
                macro_window_s=36.0,
                overlap_s=3.0,
                b4_model_variant=b4_model_variant,
                b4_decode_mode=b4_decode_mode,
                sepfree_parent_events=sepfree_parent_by_tk.get(tk),
                sepfree_other_sibling_refs=sepfree_others_by_tk.get(tk),
            )
            if out_mp.is_file() and out_mp.stat().st_size > 0:
                cal_map[tk] = out_mp
                reports[tk] = b4_rep
                vp_s = (b4_rep.get("velocity_policy") or {}).get("policy", "n/a")
                cov_s = b4_rep.get("coverage_audit") or {}
                ap_s = b4_rep.get("acoustic_prune_stats") or {}
                sf_s = b4_rep.get("sepfree_parent_stats") or {}
                sf_tag = (
                    f" sepPar(m2P={sf_s.get('n_pruned_m2_ghost', 0)},flutP={sf_s.get('n_pruned_flutter', 0)},rec={sf_s.get('n_recovered_notch', 0)})"
                    if sf_s else ""
                )
                print(
                    f"  [StageA-B4-MIDI] {tk:26s} -> {out_mp.name} | src={melodic_midi_source} model={b4_model_variant} dec={b4_decode_mode} "
                    f"preTune={b4_rep.get('pre_tune_cents_applied', 0.0):+.1f}ct "
                    f"raw={b4_rep['b4_n_events_raw']}->out={b4_rep['n_notes_out']} "
                    f"(lt29={b4_rep['n_lt29_preserved']},rest={ap_s.get('pruned_silent_rest', 0)},chd={ap_s.get('pruned_chord_ghost', 0)},subP={ap_s.get('pruned_subharmonic', 0)},subU={ap_s.get('promoted_subharmonic', 0)},ov={ap_s.get('pruned_overtone', 0)},m2={ap_s.get('pruned_m2_ghost', 0)},df0={ap_s.get('pruned_dead_f0', 0)},h1={ap_s.get('pruned_h1_ghosts', 0)},trim={b4_rep['n_tail_trimmed']},drop4s={cov_s.get('n_dropout_windows', 0)}){sf_tag} | "
                    f"vel={vp_s}({b4_rep['vel_min']}..{b4_rep['vel_max']},std={b4_rep['vel_std']:.1f}) | "
                    f"VRAM={b4_rep['peak_vram_gb']:.2f}GB Wall={b4_rep['wall_s']:.1f}s NF={b4_rep['nonfinite_count']}",
                    flush=True,
                )
    finally:
        # Release worker VRAM immediately before Rust VST bounce + GPU FX-Invert/DDSP!
        hb4.release_hybrid_bridge()
    return cal_map, reports


def _drum_piece_gm_pitches(
    dk: str,
    all_drum_keys: set[str] | list[str] | None = None,
) -> set[int] | None:
    """Canonical SSOT GM drum pitch map per track key (separates snare/clap/rimshot when dedicated tracks exist)."""
    kl = str(dk).lower()
    keys_lo = {str(k).lower() for k in (all_drum_keys or ())}
    has_sep_clap = any("clap" in k for k in keys_lo)
    has_sep_rim = any(("rim" in k or "stick" in k) for k in keys_lo)
    has_sep_ride = any("ride" in k for k in keys_lo)
    if "kick" in kl or "bd" in kl:
        return {35, 36}
    if "clap" in kl:
        return {39}
    if "rim" in kl or "stick" in kl:
        return {37}
    if "snare" in kl:
        p_set = {38, 40}
        if not has_sep_clap:
            p_set.add(39)
        if not has_sep_rim:
            p_set.add(37)
        return p_set
    if "tom" in kl:
        return {41, 43, 45, 47, 48, 50, 62, 63, 64}
    if "_hh" in kl or "hihat" in kl or "hat" in kl:
        return {42, 44, 46}
    if "ride" in kl:
        return {51, 53}
    if "crash" in kl or "cym" in kl:
        return {49, 52, 55, 57} if has_sep_ride else {49, 51, 52, 53, 55, 57}
    return None


def _resolve_drum_piece_midi_path(
    dk: str,
    dcfg: dict[str, Any] | None,
    drum_cfg: dict[str, Any] | None,
    handoff: Path,
    calibrated_midi_map: dict[str, Path] | None = None,
) -> Path | None:
    """
    Canonical SSOT MIDI path resolver for a drum track `dk`.
    Strictly preserves per-piece dedicated drum MIDIs (`dcfg['midi']` / `calibrated_midi_map[dk]`,
    e.g. `01_02_snare.mid`, `01_03_drum_clap.mid`, `01_04_drum_rimshot.mid`) so shared multi-piece
    kit calibration (`__drums__`) NEVER overwrites dedicated per-piece tracks!
    """
    cal_m = calibrated_midi_map or {}
    c_piece = cal_m.get(dk)
    if c_piece is not None and Path(c_piece).is_file():
        return Path(c_piece)
    piece_rel = (dcfg.get("midi") if isinstance(dcfg, dict) else None) or None
    if piece_rel:
        pp = Path(str(piece_rel))
        if not pp.is_absolute():
            pp = handoff / pp
        if pp.is_file():
            return pp
    c_shared = cal_m.get("__drums__")
    if c_shared is not None and Path(c_shared).is_file():
        return Path(c_shared)
    shared_rel = (drum_cfg.get("midi") if isinstance(drum_cfg, dict) else None) or None
    if shared_rel:
        sp = Path(str(shared_rel))
        if not sp.is_absolute():
            sp = handoff / sp
        if sp.is_file():
            return sp
    return None


def _auto_calibrate_recipe_midis(
    recipe: dict[str, Any],
    handoff: Path,
    work_dir: Path,
    n_samples: int,
    *,
    only_stems: set[str] | None = None,
    pre_cal_map: dict[str, Path] | None = None,
    run_cross_stem_hygiene: bool = True,
    orig_mix_mono: np.ndarray | None = None,
    tun_ct_global: float = 0.0,
    tun_ct_engaged: bool = False,
    tun_consensus: dict[str, Any] | None = None,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """
    Stage A Automated Dynamic MIDI Velocity & Drum Articulation Calibration (non-destructive!).
    Writes calibrated MIDIs strictly under `work_dir / "calibrated_midi"` (NEVER mutates
    `handoff/midi/tracks/*.mid`) so Rust `/api/native/render_clip` & `_dry_cache_sha16` consume
    the calibrated performances cleanly while keeping `handoff/` immutable.
    """
    global_cal = bool(recipe.get("auto_calibrate_midi_vel", False))
    cal_map: dict[str, Path] = dict(pre_cal_map or {})
    reports: dict[str, Any] = {}
    cal_dir = work_dir / "calibrated_midi"

    drum_cfg = recipe.get("drums")
    if isinstance(drum_cfg, dict) and (drum_cfg.get("midi") or drum_cfg.get("tracks")):
        drum_midi_rel = str(drum_cfg.get("midi") or "")
        _pre_d = (pre_cal_map or {}).get("__drums__")
        drum_cal_en = bool(drum_cfg.get("auto_calibrate_midi_vel", global_cal or (_pre_d is not None)))
        src_drum_p = (
            Path(_pre_d)
            if (_pre_d is not None and Path(_pre_d).is_file())
            else (
                (Path(drum_midi_rel) if Path(drum_midi_rel).is_absolute() else (handoff / drum_midi_rel))
                if drum_midi_rel
                else None
            )
        )
        if _pre_d is not None and Path(_pre_d).is_file():
            cal_map["__drums__"] = Path(_pre_d)
        drum_tracks = drum_cfg.get("tracks") or {}
        if drum_cal_en and ((src_drum_p is not None and src_drum_p.is_file()) or any(isinstance(dc, dict) and dc.get("midi") for dc in drum_tracks.values())):
            cal_dir.mkdir(parents=True, exist_ok=True)
            drum_ref_map: dict[str, np.ndarray] = {}
            vel_exp_map: dict[str, float] = {}
            _loaded_drefs = False

            def _ensure_drum_refs() -> None:
                nonlocal _loaded_drefs
                if _loaded_drefs:
                    return
                _loaded_drefs = True
                piece_specs = drum_cfg.get("pieces") or {}
                for dk, dcfg in drum_tracks.items():
                    if isinstance(dcfg, dict) and dcfg.get("vel_exp") is not None:
                        vel_exp_map[str(dk)] = float(dcfg["vel_exp"])
                    ref_rel = (
                        (dcfg.get("ref_wet") if isinstance(dcfg, dict) else None)
                        or (piece_specs.get(dk, {}).get("ref_wet") if isinstance(piece_specs.get(dk), dict) else None)
                        or f"stems_wet/{dk}.wav"
                    )
                    rp = handoff / ref_rel
                    if not rp.is_file():
                        rp = handoff / "stems_wet" / f"{dk}.wav"
                    if rp.is_file():
                        ra = fx.load_44k(rp)[:n_samples]
                        if len(ra) < n_samples:
                            ra = np.vstack([ra, np.zeros((n_samples - len(ra), 2))])
                        drum_ref_map[str(dk)] = ra

            # 1) Calibrate shared kit MIDI (`drums.midi`) if present
            if src_drum_p is not None and src_drum_p.is_file():
                out_drum_p = cal_dir / f"drums_{src_drum_p.name}"
                drums_frozen = bool(only_stems) and bool(drum_tracks) and all(dk not in only_stems for dk in drum_tracks)
                if drums_frozen and out_drum_p.is_file():
                    cal_map["__drums__"] = out_drum_p
                    reports["__drums__"] = {"reused_frozen": True, "out_midi": str(out_drum_p)}
                else:
                    try:
                        import dynamic_instrument_pro as _dip
                        if hasattr(_dip, "calibrate_drum_midi_articulations_to_ref"):
                            _ensure_drum_refs()
                            if drum_ref_map:
                                d_rep = _dip.calibrate_drum_midi_articulations_to_ref(
                                    src_drum_p, drum_ref_map, out_drum_p, sr=RATE,
                                    vel_exp_by_piece=vel_exp_map,
                                )
                                if out_drum_p.is_file() and out_drum_p.stat().st_size > 0:
                                    cal_map["__drums__"] = out_drum_p
                                    reports["__drums__"] = d_rep if isinstance(d_rep, dict) else {"ok": True}
                                    print(
                                        f"  [AutoMidiCal-Drums] {src_drum_p.name} -> {out_drum_p.name} | {d_rep}",
                                        flush=True,
                                    )
                        else:
                            print("  [AutoMidiCal-Drums] WARN dynamic_instrument_pro missing calibrate_drum_midi_articulations_to_ref", flush=True)
                    except Exception as _dc_exc:
                        print(f"  [AutoMidiCal-Drums] WARN skipped ({_dc_exc})", flush=True)

            # 2) Calibrate each dedicated per-piece drum MIDI (`dcfg['midi']`) strictly against its OWN reference stem
            for dk, dcfg in drum_tracks.items():
                if not isinstance(dcfg, dict) or not dcfg.get("midi"):
                    continue
                _p_rel = str(dcfg["midi"])
                _p_src = Path(_p_rel) if Path(_p_rel).is_absolute() else (handoff / _p_rel)
                if not _p_src.is_file():
                    continue
                if src_drum_p is not None and src_drum_p.is_file():
                    try:
                        if _p_src.resolve() == src_drum_p.resolve():
                            continue
                    except Exception:
                        pass
                _out_dp = cal_dir / f"drums_{dk}_{_p_src.name}"
                _dk_frozen = bool(only_stems) and (dk not in only_stems)
                if _dk_frozen and _out_dp.is_file():
                    cal_map[str(dk)] = _out_dp
                    reports[str(dk)] = {"reused_frozen": True, "out_midi": str(_out_dp)}
                    continue
                try:
                    import dynamic_instrument_pro as _dip
                    if hasattr(_dip, "calibrate_drum_midi_articulations_to_ref"):
                        _ensure_drum_refs()
                        if str(dk) in drum_ref_map:
                            _dp_rep = _dip.calibrate_drum_midi_articulations_to_ref(
                                _p_src, {str(dk): drum_ref_map[str(dk)]}, _out_dp, sr=RATE,
                                vel_exp_by_piece={str(dk): vel_exp_map.get(str(dk), float(dcfg.get("vel_exp", 1.0)))},
                            )
                            if _out_dp.is_file() and _out_dp.stat().st_size > 0:
                                cal_map[str(dk)] = _out_dp
                                reports[str(dk)] = _dp_rep if isinstance(_dp_rep, dict) else {"ok": True}
                                print(
                                    f"  [AutoMidiCal-DrumPiece] {dk}: {_p_src.name} -> {_out_dp.name} | {_dp_rep}",
                                    flush=True,
                                )
                except Exception as _dpc_exc:
                    print(f"  [AutoMidiCal-DrumPiece] WARN {dk} skipped ({_dpc_exc})", flush=True)

    _mix_mono_cal: np.ndarray | None = (
        np.asarray(orig_mix_mono[:n_samples], dtype=np.float32) if orig_mix_mono is not None else None
    )
    if _mix_mono_cal is None:
        for _cand_om in (handoff / "reference" / "original_mix.wav", handoff / "orig_mix.wav"):
            if _cand_om.is_file():
                try:
                    _om_c = fx.load_44k(_cand_om)[:n_samples]
                    _mix_mono_cal = (0.5 * (_om_c[:, 0] + _om_c[:, 1])).astype(np.float32)
                    break
                except Exception:
                    _mix_mono_cal = None

    for tr in recipe.get("tracks", []):
        tk = str(tr.get("key") or "")
        mid_rel = tr.get("midi")
        if not tk or not mid_rel:
            continue
        if tk in cal_map and cal_map[tk].is_file():
            # Already populated upstream (e.g. Stage A-B4 canonical melodic cutover): preserve exact B4 + Step 3 velocities!
            continue
        if not bool(tr.get("auto_calibrate_midi_vel", global_cal)):
            continue
        src_mp = Path(mid_rel) if Path(mid_rel).is_absolute() else (handoff / mid_rel)
        ref_rel = tr.get("ref_wet") or f"stems_wet/{tk}.wav"
        ref_dry_p = handoff / "stems_dry" / f"{tk}.wav"
        ref_wet_p = handoff / ref_rel
        if not src_mp.is_file() or (not ref_dry_p.is_file() and not ref_wet_p.is_file()):
            continue
        cal_dir.mkdir(parents=True, exist_ok=True)
        out_mp = cal_dir / f"{tk}.mid"
        if only_stems and tk not in only_stems:
            # Always load frozen sibling MIDI as a read-only anchor so cross-stem living-bond pruning
            # compares newly re-transcribed active stems against ALL frozen siblings (zero blind clashes!).
            _frozen_cand_ps = (
                out_mp,
                work_dir / "b4_midi" / f"{tk}.mid",
                work_dir.parent / "calibrated_midi" / f"{tk}.mid",
                src_mp,
            )
            _anc_mp = next((p for p in _frozen_cand_ps if p is not None and p.is_file()), None)
            if _anc_mp is not None:
                cal_map[tk] = _anc_mp
                reports[tk] = {"reused_frozen": True, "out_midi": str(_anc_mp)}
            continue
        try:
            if hasattr(amp, "calibrate_polyphonic_midi_velocities_to_ref"):
                ref_a, ref_p = _safe_load_dry_or_wet_44k(ref_dry_p, ref_wet_p, n_samples)
                if len(ref_a) < n_samples:
                    ref_a = np.vstack([ref_a, np.zeros((n_samples - len(ref_a), 2))])
                ref_wet_a = None
                if ref_wet_p.is_file() and ref_wet_p.resolve() != ref_p.resolve():
                    ref_wet_a = fx.load_44k(ref_wet_p)[:n_samples]
                    if len(ref_wet_a) < n_samples:
                        ref_wet_a = np.vstack([ref_wet_a, np.zeros((n_samples - len(ref_wet_a), 2))])
                m_rep = amp.calibrate_polyphonic_midi_velocities_to_ref(
                    src_mp, ref_a, out_mp, sr=RATE,
                    is_bass=("bass" in tk.lower()),
                    min_vel=32, max_vel=124,
                    allow_extend=False,
                    ref_wet_audio=ref_wet_a,
                    ref_mix_audio=_mix_mono_cal,
                )
                if out_mp.is_file() and out_mp.stat().st_size > 0:
                    cal_map[tk] = out_mp
                    reports[tk] = m_rep if isinstance(m_rep, dict) else {"ok": True}
                    print(f"  [AutoMidiCal] {tk:26s} -> {out_mp.name} | {m_rep}", flush=True)
            else:
                print(f"  [AutoMidiCal] WARN audio_midi_pro missing calibrate_polyphonic_midi_velocities_to_ref ({tk})", flush=True)
        except Exception as _mc_exc:
            print(f"  [AutoMidiCal] WARN {tk} skipped ({_mc_exc})", flush=True)

    # Universal Acoustic-Aligned Intra-Stem & Cross-Stem Minor-2nd Cleanup (1:1 with mix_audit.py Cat 12):
    # (1) Tail-leak trim: trims any sustaining note tail bleeding a dissonant semitone (|pA - pB| == 1,
    #     ov >= 45 ms, |stA - stB| >= 55 ms) whenever its own wet-stem fundamental has acoustically decayed
    #     by >= 2.2 dB from onset (`h1_ons - h1_ov >= 2.2`, 0.6 dB safety margin inside Cat 12's 2.8 dB gate!).
    # (2) Simultaneous ghost pruning: removes simultaneous (|stA - stB| < 55 ms) cross-stem minor-2nd ghosts
    #     flagged `overtone_ghost` or `audio_unsupported` by the exact Cat 12 acoustic margin formula,
    #     while ALWAYS preserving genuine simultaneous jazz/neo-soul clusters where both notes have real support!
    try:
        mel_tracks_t = (
            [
                tr for tr in (recipe.get("tracks") or [])
                if str(tr.get("key", "")) in cal_map and cal_map[str(tr["key"])].is_file()
            ]
            if run_cross_stem_hygiene
            else []
        )
        mel_keys_t = [str(tr["key"]) for tr in mel_tracks_t]
        if mel_keys_t:
            loaded_m: dict[str, tuple[list[dict[str, Any]], list[tuple[float, int]], list[tuple[float, int, int]], int, int]] = {}
            chan_prog_m: dict[str, tuple[int, int | None]] = {}
            wet_mono_m: dict[str, np.ndarray] = {}
            for _tr_t in mel_tracks_t:
                _mk = str(_tr_t["key"])
                loaded_m[_mk] = amp._load_midi_full_events(cal_map[_mk])
                chan_prog_m[_mk] = amp._detect_midi_channel_and_program(cal_map[_mk])
                _wr = _tr_t.get("ref_wet") or f"stems_wet/{_mk}.wav"
                _wp = handoff / _wr
                if not _wp.is_file():
                    _wp = handoff / "stems_wet" / f"{_mk}.wav"
                if _wp.is_file():
                    _wa = fx.load_44k(_wp)[:n_samples]
                    wet_mono_m[_mk] = np.ascontiguousarray(_wa, dtype=np.float32)
            if _mix_mono_cal is not None:
                _mix_mono_t = _mix_mono_cal
            elif wet_mono_m:
                _mix_mono_t = np.sum(list(wet_mono_m.values()), axis=0).astype(np.float32)
            else:
                _mix_mono_t = None

            # Resolve exact song/section tuning coordinate (`tun_ct_global` first; NEVER pool un-scaled raw
            # pitch-wheel integers across stems with mixed RPN bend ranges like bass ±4st vs keys ±2st!).
            _sec_tun_by_key: dict[str, list[tuple[float, float, float]]] = {}
            _pb_range_by_key: dict[str, float] = {}
            for _tr_t in mel_tracks_t:
                _mk_r = str(_tr_t["key"])
                _pb_r = 4.0 if ("bass" in _mk_r.lower()) else 2.0
                if _tr_t.get("pb_range") is not None:
                    try:
                        _pb_r = float(_tr_t["pb_range"])
                    except Exception:
                        pass
                _pb_range_by_key[_mk_r] = max(0.5, _pb_r)
                _st_list = _tr_t.get("section_tuning_cents") or []
                if isinstance(_st_list, (list, tuple)) and _st_list:
                    _parsed_st: list[tuple[float, float, float]] = []
                    for _si in _st_list:
                        if isinstance(_si, (list, tuple)) and len(_si) >= 3:
                            _parsed_st.append((float(_si[0]), float(_si[1]), float(_si[2])))
                    if _parsed_st:
                        _sec_tun_by_key[_mk_r] = _parsed_st

            _tun_st_t = 0.0
            if math.isfinite(float(tun_ct_global)) and (bool(tun_ct_engaged) or abs(float(tun_ct_global)) >= 4.0):
                _tun_st_t = float(np.clip(float(tun_ct_global) / 100.0, -1.0, 1.0))
            else:
                # Fallback when caller omits `tun_ct_global`: scale EACH stem's constant pitch-wheel lock
                # by its OWN RPN bend range BEFORE consensus so mixed ±2st/±4st stems never collapse std!
                _per_stem_tun_st: list[float] = []
                for _mk, (_, _pbs, _, _, _) in loaded_m.items():
                    if not _pbs:
                        continue
                    _pvals = [float(v) for _, v in _pbs]
                    if float(np.std(_pvals)) < 250.0:
                        # REDUCTION_OK: axis=per_stem_constant_pitch_bend_events | risk=hiding_dynamic_bends | preserved=guarded_by_std_lt_250_and_per_stem_RPN_scaling
                        _med_k = float(np.median(_pvals))
                        if abs(_med_k) > 20.0:
                            _per_stem_tun_st.append(
                                float(np.clip((_med_k / 8192.0) * _pb_range_by_key.get(_mk, 2.0), -1.0, 1.0))
                            )
                if _per_stem_tun_st and float(np.std(_per_stem_tun_st)) < 0.15:
                    # REDUCTION_OK: axis=per_stem_rpn_normalized_tuning | risk=cross_stem_drift | preserved=guarded_by_std_lt_15ct
                    _tun_st_t = float(np.median(_per_stem_tun_st))

            _stem_tun_st_by_key: dict[str, float] = {}
            for _tr_t in mel_tracks_t:
                _mk_t = str(_tr_t["key"])
                _ct_mk = _resolve_stem_pre_tune_cents(
                    _mk_t, tun_ct_global, tun_ct_engaged, tun_consensus, is_bass=("bass" in _mk_t.lower()),
                )
                if math.isfinite(_ct_mk) and abs(_ct_mk) >= 4.0:
                    _stem_tun_st_by_key[_mk_t] = float(np.clip(_ct_mk / 100.0, -1.0, 1.0))

            def _tun_st_at_tl(mk_q: str, t_q: float) -> float:
                for _s0_q, _s1_q, _ct_q in _sec_tun_by_key.get(mk_q, ()):
                    if _s0_q <= t_q <= _s1_q and math.isfinite(_ct_q):
                        return float(np.clip(_ct_q / 100.0, -1.0, 1.0))
                if mk_q in _stem_tun_st_by_key:
                    return _stem_tun_st_by_key[mk_q]
                return _tun_st_t

            all_onsets: list[tuple[float, float, int, str, int]] = []
            for _mk, (_ns, _, _, _, _) in loaded_m.items():
                for _ni, _n in enumerate(_ns):
                    all_onsets.append((float(_n["start"]), float(_n["end"]), int(_n["pitch"]), _mk, _ni))
            all_onsets.sort(key=lambda z: z[0])
            import bisect as _bisect_tl
            onset_times = [z[0] for z in all_onsets]

            changed_keys: set[str] = set()
            tot_trimmed = 0
            tot_pruned_ghost = 0
            tot_protected_dom = 0

            # Pass 1: Acoustic-verified intra-stem & cross-stem tail-leak trim
            for _mk, (_ns, _pbs, _ccs, _tpb, _tmp) in loaded_m.items():
                _wa_mk = wet_mono_m.get(_mk)
                for _n in _ns:
                    st_a = float(_n["start"])
                    en_a = float(_n["end"])
                    dur_a = en_a - st_a
                    p_a = int(_n["pitch"])
                    if dur_a < 0.08:
                        continue
                    idx_lo = _bisect_tl.bisect_left(onset_times, st_a + 0.055)
                    idx_hi = _bisect_tl.bisect_left(onset_times, en_a - 0.044)
                    new_en = en_a
                    for _j in range(idx_lo, idx_hi):
                        st_b, en_b, p_b, _mk_b, _ = all_onsets[_j]
                        if abs(p_b - p_a) != 1:
                            continue
                        ov_t0 = max(st_a, st_b)
                        ov_t1 = min(new_en, en_b)
                        if (ov_t1 - ov_t0) < 0.045:
                            continue
                        dur_min_tl = max(0.05, min(dur_a, en_b - st_b))
                        is_tail_tl = ((st_b - st_a) > 0.180) and (
                            ((ov_t1 - ov_t0) < 0.55 * dur_min_tl)
                            or ((ov_t1 - ov_t0) < 0.35 * dur_a)
                        )
                        _av_pa1 = 1 if p_b > p_a else -1
                        _tun_a_ons = _tun_st_at_tl(_mk, st_a)
                        _tun_a_ov = _tun_st_at_tl(_mk, ov_t0)
                        if _mk_b == _mk:
                            if is_tail_tl:
                                should_trim_intra = True
                            elif _wa_mk is not None and len(_wa_mk) >= 512:
                                h1_ons_i, _ = amp._nb_f0_h2_signal_db(
                                    _wa_mk, RATE, p_a, st_a, min(en_a, st_a + 0.14), _tun_a_ons,
                                    scan_cents=24.0, avoid_dir=_av_pa1,
                                )
                                h1_ov_i, h2_ov_i = amp._nb_f0_h2_signal_db(
                                    _wa_mk, RATE, p_a, ov_t0, ov_t1, _tun_a_ov,
                                    scan_cents=24.0, avoid_dir=_av_pa1,
                                )
                                h1_b_i, h2_b_i = amp._nb_f0_h2_signal_db(
                                    _wa_mk, RATE, p_b, ov_t0, ov_t1, _tun_a_ov,
                                    scan_cents=24.0, avoid_dir=-_av_pa1,
                                )
                                _bal_cl_i = (
                                    (h1_ons_i - h1_ov_i) < 2.2
                                    and abs(h1_ov_i - h1_b_i) <= 6.5
                                    and abs(h2_ov_i - h2_b_i) <= 7.5
                                    and min(h1_ov_i, h1_b_i) > -60.0
                                )
                                should_trim_intra = not _bal_cl_i
                            else:
                                should_trim_intra = True
                            if should_trim_intra:
                                cand_en = max(st_a + 0.050, st_b - 0.015)
                                if cand_en < new_en:
                                    new_en = cand_en
                                    break
                        else:
                            should_trim = is_tail_tl
                            if (not should_trim) and _wa_mk is not None and len(_wa_mk) >= 512:
                                h1_ons, _ = amp._nb_f0_h2_signal_db(
                                    _wa_mk, RATE, p_a, st_a, min(en_a, st_a + 0.14), _tun_a_ons,
                                    scan_cents=24.0, avoid_dir=_av_pa1,
                                )
                                h1_ov, _ = amp._nb_f0_h2_signal_db(
                                    _wa_mk, RATE, p_a, ov_t0, ov_t1, _tun_a_ov,
                                    scan_cents=24.0, avoid_dir=_av_pa1,
                                )
                                if (h1_ons - h1_ov) >= 2.2:
                                    should_trim = True
                            elif (not should_trim) and dur_a >= 0.35 and (en_a - st_b) <= 0.28 and (en_b - st_b) >= 0.22:
                                should_trim = True
                            if should_trim:
                                cand_en = max(st_a + 0.055, st_b - 0.015)
                                if cand_en < new_en:
                                    new_en = cand_en
                                    break
                    if new_en < en_a - 0.004:
                        _n["end"] = round(new_en, 4)
                        changed_keys.add(_mk)
                        tot_trimmed += 1

            # Pass 2: Simultaneous cross-stem M2 `overtone_ghost` / `audio_unsupported` pruning
            if _mix_mono_t is not None and len(mel_keys_t) >= 2:
                drop_by_key: dict[str, set[int]] = {k: set() for k in mel_keys_t}

                def _act_pitches_tl(t_q: float) -> set[int]:
                    ps_q: set[int] = set()
                    for _mk_q, (_ns_q, _, _, _, _) in loaded_m.items():
                        for _nq in _ns_q:
                            if float(_nq["start"]) > t_q:
                                break
                            if float(_nq["end"]) >= t_q:
                                ps_q.add(int(_nq["pitch"]))
                    return ps_q

                def _act_pitches_own_tl(mk_q: str, t_q: float) -> set[int]:
                    ps_q: set[int] = set()
                    _ns_q = loaded_m[mk_q][0]
                    for _nq in _ns_q:
                        if float(_nq["start"]) > t_q:
                            break
                        if float(_nq["end"]) >= t_q:
                            ps_q.add(int(_nq["pitch"]))
                    return ps_q

                for _ia in range(len(mel_keys_t)):
                    for _ib in range(_ia + 1, len(mel_keys_t)):
                        ka, kb = mel_keys_t[_ia], mel_keys_t[_ib]
                        wa, wb = wet_mono_m.get(ka), wet_mono_m.get(kb)
                        if wa is None or wb is None:
                            continue
                        na_list = loaded_m[ka][0]
                        nb_list = loaded_m[kb][0]
                        j0 = 0
                        for idx_na, na in enumerate(na_list):
                            if idx_na in drop_by_key[ka]:
                                continue
                            while j0 < len(nb_list) and float(nb_list[j0]["end"]) <= float(na["start"]):
                                j0 += 1
                            for idx_nb in range(j0, len(nb_list)):
                                if idx_nb in drop_by_key[kb]:
                                    continue
                                nb = nb_list[idx_nb]
                                if float(nb["start"]) >= float(na["end"]):
                                    break
                                _dp_tl = abs(int(na["pitch"]) - int(nb["pitch"]))
                                _is_xoct_tl = (_dp_tl > 1) and ((_dp_tl % 12) in (1, 11))
                                if _dp_tl != 1 and (not _is_xoct_tl):
                                    continue
                                ov_t0 = max(float(na["start"]), float(nb["start"]))
                                ov_t1 = min(float(na["end"]), float(nb["end"]))
                                if (ov_t1 - ov_t0) < 0.045:
                                    continue
                                pa, pb = int(na["pitch"]), int(nb["pitch"])
                                _is_bass_ka = "bass" in ka.lower()
                                _is_bass_kb = "bass" in kb.lower()
                                t_mid = 0.5 * (ov_t0 + ov_t1)
                                act_p = _act_pitches_tl(t_mid)
                                a_par = (pa - 12) if (pa - 12) in act_p else ((pa - 19) if (pa - 19) in act_p else None)
                                b_par = (pb - 12) if (pb - 12) in act_p else ((pb - 19) if (pb - 19) in act_p else None)
                                _av_a2 = (1 if pb > pa else -1) if _dp_tl == 1 else 0
                                _av_b2 = -_av_a2
                                _tun_a2 = _tun_st_at_tl(ka, ov_t0)
                                _tun_b2 = _tun_st_at_tl(kb, ov_t0)
                                h1_a_own, h2_a_own, _h3_a_own, surv_a_own = amp._nb_coprime_h123_signal_db(wa, RATE, pa, ov_t0, ov_t1, _tun_a2, scan_cents=24.0, avoid_dir=_av_a2)
                                h1_b_in_a, h2_b_in_a, _, surv_b_in_a = amp._nb_coprime_h123_signal_db(wa, RATE, pb, ov_t0, ov_t1, _tun_a2, scan_cents=24.0, avoid_dir=_av_b2)
                                h1_b_own, h2_b_own, _h3_b_own, surv_b_own = amp._nb_coprime_h123_signal_db(wb, RATE, pb, ov_t0, ov_t1, _tun_b2, scan_cents=24.0, avoid_dir=_av_b2)
                                h1_a_in_b, h2_a_in_b, _, surv_a_in_b = amp._nb_coprime_h123_signal_db(wb, RATE, pa, ov_t0, ov_t1, _tun_b2, scan_cents=24.0, avoid_dir=_av_a2)
                                h1_a_mix, h2_a_mix, _, surv_a_mix = amp._nb_coprime_h123_signal_db(_mix_mono_t, RATE, pa, ov_t0, ov_t1, _tun_st_t, scan_cents=24.0, avoid_dir=_av_a2)
                                h1_b_mix, h2_b_mix, _, surv_b_mix = amp._nb_coprime_h123_signal_db(_mix_mono_t, RATE, pb, ov_t0, ov_t1, _tun_st_t, scan_cents=24.0, avoid_dir=_av_b2)
                                sc_a_mix = h1_a_mix + 0.5 * h2_a_mix
                                sc_b_mix = h1_b_mix + 0.5 * h2_b_mix
                                # Blend classic H1+0.5*H2 margin with coprime {H1,H2,H3} living-bond survival
                                # so missing-fundamental voices with strong {H2,H3} are preserved while single-partial bleed dies!
                                own_margin_a = max(
                                    (h1_a_own + 0.5 * h2_a_own) - (h1_b_in_a + 0.5 * h2_b_in_a),
                                    (surv_a_own - surv_b_in_a) * 1.5,
                                )
                                own_margin_b = max(
                                    (h1_b_own + 0.5 * h2_b_own) - (h1_a_in_b + 0.5 * h2_a_in_b),
                                    (surv_b_own - surv_a_in_b) * 1.5,
                                )
                                mix_diff = sc_a_mix - sc_b_mix
                                a_frozen = bool(only_stems and ka not in only_stems)
                                b_frozen = bool(only_stems and kb not in only_stems)
                                a_ghost = False
                                b_ghost = False
                                if (a_par is not None) != (b_par is not None):
                                    par_p = a_par if a_par is not None else b_par
                                    h1_par, _ = amp._nb_f0_h2_signal_db(_mix_mono_t, RATE, int(par_p), ov_t0, ov_t1, _tun_st_t, scan_cents=24.0)
                                    if (not _is_bass_ka) and a_par is not None and h1_a_mix < h1_par + 2.5 and (sc_a_mix < sc_b_mix - 2.0 or own_margin_a < 1.5):
                                        a_ghost = True
                                    elif (not _is_bass_kb) and b_par is not None and h1_b_mix < h1_par + 2.5 and (sc_b_mix < sc_a_mix - 2.0 or own_margin_b < 1.5):
                                        b_ghost = True
                                if not (a_ghost or b_ghost):
                                    # Stricter threshold for cross-octave m2 (`(pa-pb)%12 in (1,11)`) so real Maj7 voicings stay intact!
                                    # Use true Hann-DFT silence floor (-74 dB ~ -65 dBFS RMS) + >=18 dB cross-stem gap
                                    # so quiet `-52 dBFS` intro pads never violate `c^0` scale invariance!
                                    _o_thr = -6.0 if _is_xoct_tl else -4.2
                                    _m_thr = -9.0 if _is_xoct_tl else -7.2
                                    _om_cap = 1.0 if _is_xoct_tl else 2.2
                                    a_weak = (not _is_bass_ka) and ((own_margin_a < _o_thr) or (mix_diff < _m_thr and own_margin_a < _om_cap) or (surv_a_own < -74.0 and surv_b_own > -56.0 and surv_a_own < surv_b_own - 18.0))
                                    b_weak = (not _is_bass_kb) and ((own_margin_b < _o_thr) or (mix_diff > (-_m_thr) and own_margin_b < _om_cap) or (surv_b_own < -74.0 and surv_a_own > -56.0 and surv_b_own < surv_a_own - 18.0))
                                    if a_weak and not b_weak:
                                        a_ghost = True
                                    elif b_weak and not a_weak:
                                        b_ghost = True
                                    elif a_weak and b_weak:
                                        if (not a_frozen) and (b_frozen or surv_a_own < surv_b_own):
                                            a_ghost = True
                                        elif not b_frozen:
                                            b_ghost = True
                                # Freeze-aware living-bond fallback: when the weaker note lives on an immutable frozen sibling,
                                # prune the active stem's colliding note ONLY if it fails living-bond survival (< 1.5 dB own margin)!
                                if b_ghost and b_frozen and (not a_frozen) and (not _is_bass_ka):
                                    if own_margin_a < 1.5 or surv_a_own < -72.0:
                                        a_ghost = True
                                        b_ghost = False
                                elif a_ghost and a_frozen and (not b_frozen) and (not _is_bass_kb):
                                    if own_margin_b < 1.5 or surv_b_own < -72.0:
                                        b_ghost = True
                                        a_ghost = False
                                # Own-Stem Loudness & Tonal-SNR Protection (`c^0` scale-invariant down to -74 dB Hann silence!):
                                # NEVER let cross-stem M2 pruning delete a sharp tonal chord fundamental in its OWN separated
                                # stem (`within 6 dB of stem peak & SNR >= 8 dB`, OR `within 8.5 dB & SNR >= 10 dB`,
                                # with `own_margin >= 0 dB` and no own-stem overtone parent)!
                                if a_ghost and not a_frozen:
                                    _hd_a, _sn_a, _pk_a = amp._nb_own_stem_peak_and_snr_db(
                                        wa, RATE, pa, ov_t0, ov_t1, _tun_a2, scan_cents=24.0, avoid_dir=_av_a2,
                                    )
                                    _own_par_a = (a_par is not None) and (a_par in _act_pitches_own_tl(ka, t_mid))
                                    _dom_a = (((_hd_a >= _pk_a - 6.0) and (_sn_a >= 8.0)) or ((_hd_a >= _pk_a - 8.5) and (_sn_a >= 10.0)))
                                    if (not _own_par_a) and _dom_a and (_hd_a > -74.0) and (own_margin_a >= 0.0):
                                        a_ghost = False
                                        tot_protected_dom += 1
                                if b_ghost and not b_frozen:
                                    _hd_b, _sn_b, _pk_b = amp._nb_own_stem_peak_and_snr_db(
                                        wb, RATE, pb, ov_t0, ov_t1, _tun_b2, scan_cents=24.0, avoid_dir=_av_b2,
                                    )
                                    _own_par_b = (b_par is not None) and (b_par in _act_pitches_own_tl(kb, t_mid))
                                    _dom_b = (((_hd_b >= _pk_b - 6.0) and (_sn_b >= 8.0)) or ((_hd_b >= _pk_b - 8.5) and (_sn_b >= 10.0)))
                                    if (not _own_par_b) and _dom_b and (_hd_b > -74.0) and (own_margin_b >= 0.0):
                                        b_ghost = False
                                        tot_protected_dom += 1
                                if a_ghost and not a_frozen:
                                    drop_by_key[ka].add(idx_na)
                                    changed_keys.add(ka)
                                    tot_pruned_ghost += 1
                                    break
                                elif b_ghost and not b_frozen:
                                    drop_by_key[kb].add(idx_nb)
                                    changed_keys.add(kb)
                                    tot_pruned_ghost += 1

                for _mk, _dset in drop_by_key.items():
                    if _dset:
                        _ns_o, _pbs_o, _ccs_o, _tpb_o, _tmp_o = loaded_m[_mk]
                        _ns_kept = [_n for _idx, _n in enumerate(_ns_o) if _idx not in _dset]
                        if _ns_kept:
                            loaded_m[_mk] = (_ns_kept, _pbs_o, _ccs_o, _tpb_o, _tmp_o)

            for _mk in sorted(changed_keys):
                if only_stems and _mk not in only_stems:
                    continue
                _ns, _pbs, _ccs, _tpb, _tmp = loaded_m[_mk]
                _ch_k, _prog_k = chan_prog_m[_mk]
                amp.write_midi_notes(
                    cal_map[_mk], _ns, pitch_bends=_pbs, ccs=_ccs, tpb=_tpb, tempo=_tmp,
                    channel=_ch_k, backup_orig=False, program=_prog_k,
                )
            if tot_trimmed > 0 or tot_pruned_ghost > 0 or tot_protected_dom > 0:
                print(
                    f"  [AutoMidiCal-TailTrim] Acoustic-aligned cleanup (tun={_tun_st_t * 100.0:+.1f}ct): "
                    f"trimmed {tot_trimmed} tail leak(s), pruned {tot_pruned_ghost} simultaneous unsupported M2 ghost(s), "
                    f"protected {tot_protected_dom} own-stem dominant note(s)",
                    flush=True,
                )
    except Exception as _tl_exc:
        print(f"  [AutoMidiCal-TailTrim] WARN skipped ({_tl_exc})", flush=True)

    return cal_map, reports


def _apply_resolved_layers_to_track(
    tr_obj: dict[str, Any],
    winner_layers: list[dict[str, Any]],
    tk_name: str,
    song_slug: str,
) -> None:
    """Replace a generic track's layers with an arbitrary-N resolved VST/Neural multi-layer stack (preserving timing/tuning/HPF)."""
    import copy as _cp_rl
    layers_list = tr_obj.get("layers") or []
    if not layers_list or not winner_layers:
        return
    old_l0 = dict(layers_list[0])
    old_hpf = old_l0.get("hpf_hz")
    old_lpf = max(float(old_l0.get("lpf_hz") or 14000.0), 14000.0)
    new_layers: list[dict[str, Any]] = []
    for li, w_lyr in enumerate(winner_layers):
        if not isinstance(w_lyr, dict) or not w_lyr.get("engine"):
            continue
        # Respect explicit complementary crossover bounds (`sub_body` LPF or `upper_attack` HPF)
        w_hpf = w_lyr.get("hpf_hz")
        eff_hpf = float(w_hpf) if (w_hpf is not None) else old_hpf
        w_lpf = w_lyr.get("lpf_hz")
        eff_lpf = float(w_lpf) if (w_lpf is not None) else old_lpf
        default_g = float(old_l0.get("gain", 1.0)) if (li == 0 and len(winner_layers) == 1) else 1.0
        new_l: dict[str, Any] = {
            "engine": w_lyr["engine"],
            "patch": w_lyr["patch"],
            "transpose_st": int(w_lyr.get("transpose_st", old_l0.get("transpose_st", 0))),
            "gain": float(w_lyr.get("gain", default_g)),
            "hpf_hz": eff_hpf,
            "lpf_hz": eff_lpf,
            "pb_range": float(old_l0.get("pb_range", 2.0)),
            "tuning_cents": float(old_l0.get("tuning_cents", 0.0)),
        }
        for _opt_k in ("db", "plugin", "state", "sfz", "stack_role", "stack_rms_share", "articulation", "vel_range", "note_min", "note_max"):
            if w_lyr.get(_opt_k) is not None:
                new_l[_opt_k] = w_lyr[_opt_k]
        if w_lyr.get("param_overrides"):
            new_l["param_overrides"] = dict(w_lyr["param_overrides"])
        if w_lyr.get("param_automation"):
            new_l["param_automation"] = _cp_rl.deepcopy(w_lyr["param_automation"])
        if old_l0.get("cc_automation"):
            new_l["cc_automation"] = _cp_rl.deepcopy(old_l0["cc_automation"])
        if old_l0.get("t_start_s") is not None:
            new_l["t_start_s"] = old_l0["t_start_s"]
        if old_l0.get("t_end_s") is not None:
            new_l["t_end_s"] = old_l0["t_end_s"]
        new_l["auto_tier4_filter"] = bool(str(new_l.get("patch", "")).strip() == "__INIT__" and not new_l.get("param_automation"))
        new_layers.append({k: v for k, v in new_l.items() if v is not None})
    if not new_layers:
        return
    tr_obj["layers"] = new_layers
    _stale_cal = REPO / ".stem_desk_cache" / f"stem_cal_{song_slug}_{tk_name}.json"
    if _stale_cal.is_file():
        try:
            _stale_cal.unlink()
        except Exception:
            pass


def _apply_resolved_layer_to_track(
    tr_obj: dict[str, Any],
    winner_layer: dict[str, Any],
    tk_name: str,
    song_slug: str,
) -> None:
    """Replace a generic track's primary layer with a single resolved VST/Neural layer."""
    _apply_resolved_layers_to_track(tr_obj, [winner_layer], tk_name, song_slug)


def _infer_acoustic_midi_bounds(
    midi_path: Path | None,
    wav_path: Path | None,
    *,
    sr: int = RATE,
) -> tuple[int, int, int, bool]:
    """
    Pure physics/MIDI register & polyphony estimator (ZERO instrument-name / keyword matching!).
    Returns `(p_lo, p_hi, max_poly, is_sub_register)` directly from actual MIDI notes & waveform spectrum.
    """
    notes_p: list[dict[str, Any]] = []
    if midi_path is not None and midi_path.is_file():
        try:
            notes_p, _, _ = amp.parse_midi_notes(midi_path)
        except Exception:
            notes_p = []
    p_lo = 36
    p_hi = 96
    max_poly = 6
    is_sub = False
    if notes_p:
        ps = sorted(int(n["pitch"]) for n in notes_p)
        p_med = float(np.median(ps))
        p_lo_src = ps[max(0, int(0.02 * len(ps)))]
        p_hi_src = ps[-1]
        is_sub = (p_med < 50.0) and (ps[min(len(ps) - 1, int(0.90 * len(ps)))] <= 60)
        p_lo = max(21, min(55, p_lo_src - 4))
        p_hi = min(108, max(64 if is_sub else 84, p_hi_src + 3))
        # Measure actual 95th-percentile simultaneous polyphony directly from note intervals
        ev_pts: list[tuple[float, int]] = []
        for n in notes_p:
            ev_pts.append((float(n["start"]), 1))
            ev_pts.append((float(n["end"]), -1))
        ev_pts.sort(key=lambda z: (z[0], z[1]))
        cur_p = 0
        act_counts: list[int] = []
        for _, dv in ev_pts:
            cur_p += dv
            if cur_p > 0:
                act_counts.append(cur_p)
        if act_counts:
            p95_poly = int(round(float(np.percentile(act_counts, 95))))
            # Preserve strictly monophonic stems (p95_poly <= 1 & <= 3% overlapping notes) so refine_polyphonic_midi_pro
            # refines timing/velocities without flooding clean monophonic synth/lead riffs with polyphonic overtone ghosts!
            _ov_frac = sum(1 for c in act_counts if c >= 2) / float(max(1, len(act_counts)))
            if len(notes_p) >= 12 and p95_poly <= 1 and _ov_frac <= 0.03:
                max_poly = 1
            else:
                max_poly = max(5, min(10, p95_poly + 2))
    # Cross-verify upper/lower register directly against active harmonic audio energy (zero truncation!)
    if wav_path is not None and wav_path.is_file():
        try:
            arr_w = fx.load_44k(wav_path)
            m_w = arr_w.mean(axis=1) if arr_w.ndim == 2 else arr_w
            if len(m_w) >= 4096:
                from scipy.signal import welch as _welch_mb
                f_w, P_w = _welch_mb(m_w[: min(len(m_w), 90 * sr)].astype(np.float32), fs=sr, nperseg=8192)
                m_band = (f_w >= 28.0) & (f_w <= 4200.0)
                if np.any(m_band):
                    fb = f_w[m_band]
                    Pb = P_w[m_band]
                    tot_p = float(np.sum(Pb)) + 1e-18
                    cdf = np.cumsum(Pb) / tot_p
                    f05 = float(fb[min(len(fb) - 1, int(np.searchsorted(cdf, 0.05)))])
                    f95 = float(fb[min(len(fb) - 1, int(np.searchsorted(cdf, 0.95)))])
                    p_aud_lo = int(round(69.0 + 12.0 * math.log2(max(27.5, f05) / 440.0)))
                    p_aud_hi = int(round(69.0 + 12.0 * math.log2(max(27.5, f95) / 440.0)))
                    if not notes_p:
                        is_sub = f95 < 320.0
                        p_lo = max(21, min(55, p_aud_lo - 4))
                        p_hi = min(108, max(64 if is_sub else 84, p_aud_hi + 2))
                    else:
                        p_lo = max(21, min(p_lo, p_aud_lo - 3))
                        if not is_sub:
                            p_hi = min(108, max(p_hi, min(104, p_aud_hi)))
        except Exception:
            pass
    return int(p_lo), int(p_hi), int(max_poly), bool(is_sub)


_AUDITION_BARK_EDGES = np.array(
    [20, 100, 200, 300, 400, 510, 630, 770, 920, 1080, 1270, 1480, 1720, 2000, 2320, 2700, 3150, 3700, 4400, 5300, 6400, 7700, 9500, 12000, 15500],
    dtype=np.float64,
)


def score_audition_clip_physics(
    cand_st: np.ndarray,
    ref_st: np.ndarray,
    *,
    sr: int = RATE,
    mix_slice: np.ndarray | None = None,
    mert_cos: float | None = None,
    ref_fwhm_ct: float | None = None,
    fwhm_band: tuple[float, float] | None = None,
) -> dict[str, float]:
    """
    Pure first-principles physical + perceptual audition scorer (ZERO keywords, ZERO category rules!):
      1. 2D `(time x 24-Bark)` framewise log-magnitude L1 across ALL reference-active frames
         (directly measures joint timbral + sustain/decay match without disguising mid-chord dropouts!).
      2. `20 ms` amplitude envelope dB L1 across ALL reference-active frames (penalizes fast-decay
         percussive patches dying mid-bar on held chords AND sluggish swells missing sharp plucks).
      3. Perceptual ear-aligned music-timbre similarity (`perceptual_timbre_pro.py`):
         batched GPU `MERT-v1-95M` 768-d cosine + 20-band MFCC cosine + `H1..H6` harmonic-ratio L1
         + 25 ms positive onset-flux correlation (distinguishes warm analog body vs glassy/thin FM!).
      4. Exact Gate D1 (step clicks), Gate D2 (HF sizzle spikes), Gate H1 (3rd-harmonic wrong tones,
         cross-octave M2 clashes, missing tones, min 1s chroma cosine), and un-removable dry unison/chorus
         detune FWHM excess (`> 9.5 ct`) aligned 1:1 with Dry-VST QA and Cat-12!
    """
    from scipy.signal import stft as _stft_ph
    import perceptual_timbre_pro as _ptp_sc
    _empty_sc = {
        "score": -99.0, "bark_l1_db": 99.0, "env_db_l1": 99.0, "env_r": 0.0, "flux_err": 9.0,
        "ch_cos": 0.0, "cqt84_cos": 0.0, "flat_err": 9.0, "hf_err": 1.0, "d1_ok": 0.0, "d2_spk": 1.0, "h1_bad": 0.0,
        "mert_cos": -1.0, "mfcc_cos": 0.0, "harm_sim": 0.0, "harm_l1_db": 24.0, "onset_r": 0.0,
        "det_exc_ct": 0.0,
        "perceptual_score_0_100": 0.0,
    }
    n_c = min(len(cand_st), len(ref_st))
    if n_c < 4096:
        return dict(_empty_sc)
    cm = 0.5 * (cand_st[:n_c, 0] + cand_st[:n_c, 1]) if cand_st.ndim == 2 else cand_st[:n_c]
    rm = 0.5 * (ref_st[:n_c, 0] + ref_st[:n_c, 1]) if ref_st.ndim == 2 else ref_st[:n_c]
    rc = float(np.sqrt(np.mean(cm * cm) + 1e-18))
    rr_s = float(np.sqrt(np.mean(rm * rm) + 1e-18))
    if rc < 1e-5 or rr_s < 1e-5:
        return dict(_empty_sc)
    # Fast active-frame attack-lag alignment (+-45 ms, 5 ms grid, <0.4 ms CPU):
    # Prevents breathy flutes, bowed strings, and slow-attack pads from losing to instant-attack
    # electric pianos purely due to 25-40 ms attack rise time (Stage 2 LagAlign removes up to +-55 ms!).
    try:
        b5 = max(32, int(round(0.005 * sr)))
        n5 = n_c // b5
        if n5 >= 40:
            er5 = np.sqrt(np.mean(rm[: n5 * b5].reshape(n5, b5) ** 2, axis=1) + 1e-14)
            ec5 = np.sqrt(np.mean(cm[: n5 * b5].reshape(n5, b5) ** 2, axis=1) + 1e-14)
            thr5 = max(1e-4, float(np.percentile(er5, 95)) * 0.06)
            max_lg5 = min(9, n5 // 8)
            best_lg5 = 0
            best_r5 = -2.0
            for lg5 in range(-max_lg5, max_lg5 + 1):
                if lg5 == 0:
                    a5, b5v = er5, ec5
                elif lg5 > 0:
                    a5, b5v = er5[:-lg5], ec5[lg5:]
                else:
                    a5, b5v = er5[-lg5:], ec5[:lg5]
                m5 = (a5 > thr5) | (b5v > thr5 * 0.5)
                if int(np.sum(m5)) < 12:
                    continue
                aa = a5[m5] - float(np.mean(a5[m5]))
                bb = b5v[m5] - float(np.mean(b5v[m5]))
                r5 = float(np.dot(aa, bb) / (np.linalg.norm(aa) * np.linalg.norm(bb) + 1e-12))
                if r5 > best_r5 + (0.008 if lg5 != 0 else 0.0):
                    best_r5 = r5
                    best_lg5 = lg5
            if best_lg5 != 0:
                sh_s = best_lg5 * b5
                if sh_s > 0:
                    cm = np.concatenate([cm[sh_s:], np.zeros(sh_s, dtype=cm.dtype)])
                else:
                    cm = np.concatenate([np.zeros(-sh_s, dtype=cm.dtype), cm[:sh_s]])
    except Exception:
        pass
    # Align gain on active reference frames (so sustained decay gaps in candidate remain physically exposed!)
    b20 = max(64, int(round(0.020 * sr)))
    n20 = n_c // b20
    er = np.sqrt(np.mean(rm[: n20 * b20].reshape(n20, b20) ** 2, axis=1) + 1e-14)
    ec_raw = np.sqrt(np.mean(cm[: n20 * b20].reshape(n20, b20) ** 2, axis=1) + 1e-14)
    act20 = er > max(1e-4, float(np.percentile(er, 95)) * 0.08)
    if int(np.sum(act20)) >= 8:
        g_align = float(np.percentile(er[act20], 90) / max(float(np.percentile(ec_raw[act20], 90)), 1e-7))
    else:
        g_align = rr_s / rc
    g_align = float(np.clip(g_align, 1e-3, 1e3))
    cm = cm * g_align
    ec = ec_raw * g_align

    if int(np.sum(act20)) >= 8:
        a0 = er[act20] - np.mean(er[act20])
        b0 = ec[act20] - np.mean(ec[act20])
        env_r = float(np.dot(a0, b0) / (np.linalg.norm(a0) * np.linalg.norm(b0) + 1e-12))
        e_fl = max(float(np.percentile(er[act20], 95)) * 1e-2, 1e-5)
        er_db = 20.0 * np.log10(er[act20] + e_fl)
        ec_db = 20.0 * np.log10(ec[act20] + e_fl)
        env_db_l1 = float(np.mean(np.abs(er_db - ec_db)))
        flux_r = float(np.mean(np.maximum(0.0, np.diff(er))) / (float(np.mean(er)) + 1e-9))
        flux_c = float(np.mean(np.maximum(0.0, np.diff(ec))) / (float(np.mean(ec)) + 1e-9))
        flux_err = float(abs(math.log((flux_c + 1e-4) / (flux_r + 1e-4))))
    else:
        env_r = 0.0
        env_db_l1 = 12.0
        flux_err = 0.0

    # 2D (time x 24-Bark) log-magnitude L1 + 65-4200 Hz chroma + flatness + HF share
    f_b, _, Zr = _stft_ph(rm.astype(np.float32), fs=sr, nperseg=2048, noverlap=1024)
    _, _, Zc = _stft_ph(cm.astype(np.float32), fs=sr, nperseg=2048, noverlap=1024)
    Pr = (Zr.real ** 2 + Zr.imag ** 2).astype(np.float64) + 1e-16
    Pc = (Zc.real ** 2 + Zc.imag ** 2).astype(np.float64) + 1e-16
    m_sp = (f_b >= 40.0) & (f_b <= 16000.0)
    ef_r = Pr[m_sp].sum(axis=0)
    act_f = ef_r > max(1e-10, float(np.percentile(ef_r, 95)) * 0.04)
    if int(np.sum(act_f)) < 4:
        res_s = dict(_empty_sc)
        res_s.update({"env_db_l1": env_db_l1, "env_r": env_r, "d1_ok": 1.0})
        return res_s
    Pr_a = Pr[:, act_f]
    Pc_a = Pc[:, act_f]
    bark_r = np.zeros((24, Pr_a.shape[1]), dtype=np.float64)
    bark_c = np.zeros((24, Pc_a.shape[1]), dtype=np.float64)
    for bi in range(24):
        mb = (f_b >= _AUDITION_BARK_EDGES[bi]) & (f_b < _AUDITION_BARK_EDGES[bi + 1])
        if np.any(mb):
            bark_r[bi] = Pr_a[mb].sum(axis=0)
            bark_c[bi] = Pc_a[mb].sum(axis=0)
    b_fl = max(float(np.max(bark_r)) * 1e-5, 1e-14)
    bark_r_db = 10.0 * np.log10(bark_r + b_fl)
    bark_c_db = 10.0 * np.log10(bark_c + b_fl)
    # Weight bands by perceptual audibility so silent extreme bands don't dilute active timbre/sustain!
    aud_w = np.where(bark_r_db > (float(np.max(bark_r_db)) - 38.0), 1.0, 0.15)
    bark_l1_db = float(np.sum(np.abs(bark_r_db - bark_c_db) * aud_w) / max(float(np.sum(aud_w)), 1e-9))
    mid_aud = bark_r_db[3:16] > (float(np.max(bark_r_db)) - 34.0)
    mid_miss_frac = float(np.mean((bark_r_db[3:16] - bark_c_db[3:16] > 6.0) & mid_aud))

    C_b = np.zeros((12, len(f_b)), dtype=np.float64)
    # Exact 72-bin octave-aware semitone filterbank (C2..B7, MIDI 36..107): catches +-12 st octave-shifted
    # presets and wrong-register harmonics that 12-bin octave-folded chroma completely hides!
    S_oct = np.zeros((72, len(f_b)), dtype=np.float64)
    for fi, fv in enumerate(f_b):
        if 40.0 <= fv <= 4200.0:
            m_f = 69.0 + 12.0 * math.log2(float(fv) / 440.0)
            mi = int(round(m_f))
            C_b[mi % 12, fi] = 1.0
            if 36 <= mi <= 107:
                S_oct[mi - 36, fi] = 1.0
    cr_v = C_b @ Pr_a
    cc_v = C_b @ Pc_a
    ch_cos = float(np.median(np.sum(cr_v * cc_v, axis=0) / (np.linalg.norm(cr_v, axis=0) * np.linalg.norm(cc_v, axis=0) + 1e-12)))

    sr_oct = 10.0 * np.log10((S_oct @ Pr_a) + 1e-16)
    sc_oct = 10.0 * np.log10((S_oct @ Pc_a) + 1e-16)
    sr_pk = np.maximum(np.max(sr_oct, axis=0, keepdims=True), -80.0)
    sc_pk = np.maximum(np.max(sc_oct, axis=0, keepdims=True), -80.0)
    nr_oct = np.clip((sr_oct - (sr_pk - 30.0)) / 30.0, 0.0, 1.0)
    nc_oct = np.clip((sc_oct - (sc_pk - 30.0)) / 30.0, 0.0, 1.0)
    c_live = (np.max(sc_oct, axis=0) > -80.0).astype(np.float64)
    cqt84_cos = float(
        np.mean(
            (np.sum(nr_oct * nc_oct, axis=0) * c_live)
            / (np.linalg.norm(nr_oct, axis=0) * np.linalg.norm(nc_oct, axis=0) + 1e-12)
        )
    )

    m_fl = (f_b >= 220.0) & (f_b <= 6000.0)
    fl_r = float(np.median(np.exp(np.mean(np.log(Pr_a[m_fl]), axis=0)) / np.mean(Pr_a[m_fl], axis=0)))
    fl_c = float(np.median(np.exp(np.mean(np.log(Pc_a[m_fl]), axis=0)) / np.mean(Pc_a[m_fl], axis=0)))
    flat_err = float(abs(math.log((fl_c + 1e-4) / (fl_r + 1e-4))))

    m_hf = (f_b >= 4000.0) & (f_b <= 16000.0)
    hf_r = float(np.sum(Pr_a[m_hf]) / (np.sum(Pr_a[m_sp]) + 1e-14))
    hf_c = float(np.sum(Pc_a[m_hf]) / (np.sum(Pc_a[m_sp]) + 1e-14))
    hf_err = float(abs(hf_c - hf_r))

    # Perceptual music-timbre descriptors (MFCC + H1..H6 harmonic ratios + 25 ms onset flux + optional GPU MERT)
    pt_m = _ptp_sc.compute_perceptual_timbre_metrics(cm, rm, sr=sr, mert_cos=mert_cos, use_mert=False)
    mfcc_cos = float(pt_m["mfcc_cos"])
    harm_sim = float(pt_m["harm_sim"])
    harm_l1_db = float(pt_m["harm_l1_db"])
    onset_r = float(pt_m["onset_r"])
    eff_mert = float(pt_m["mert_cos"])
    # Balanced MERT weight (4.20 instead of 6.50) so MERT music-timbre cannot override terrible envelope
    # correlation (e.g. envR=-0.06 staccato lead winning on a sustained pad) or wrong-octave presets!
    mert_term = (4.20 * eff_mert) if eff_mert >= -0.5 else 0.0

    # Exact Gate D1 (step clicks), Gate D2 (HF spikes), & Gate H1 (wrong/M2/missing tones -> catches 3rd-harmonic Clavinet leakage!)
    d1_res = adp.audit_step_clicks_d1(rm, cm, sr, max_excess_clicks=0)
    d1_ok = 1.0 if bool(d1_res.get("passed", True)) else 0.0
    d2_res = adp.audit_hf_static_sizzle_d2(rm, cm, sr, is_drum=False, local_rms_norm=True)
    d2_spk = float(d2_res.get("worst_hf_spike_ratio", 1.0) or 1.0)
    h1_res = adp.audit_bar_level_harmony_h1(rm, cm, sr, ref_mix_mono=mix_slice, dry_mode=True)
    h1_miss = float(h1_res.get("missing_tone_events", 0))
    h1_min_cos = float(h1_res.get("min_1s_chroma_cos", ch_cos))
    h1_p05_cos = float(h1_res.get("p05_1s_chroma_cos", ch_cos))
    h1_bad = (
        1.5 * float(h1_res.get("wrong_tone_events", 0))
        + 2.0 * float(h1_res.get("cross_oct_m2_events", 0))
        + 1.0 * h1_miss
        + 6.0 * max(0.0, 0.72 - h1_min_cos)
        + 4.0 * max(0.0, 0.80 - h1_p05_cos)
    )
    # Un-removable built-in unison/chorus detune FWHM guard (1:1 aligned with DryVST-FastGate <= 9.5 ct & Cat-12 <= 12.0 ct):
    # You can add chorus in post-FX, but you can never un-detune an inherently wide unison/chorus synth preset!
    det_exc_ct = 0.0
    try:
        if fwhm_band is not None:
            _df_lo, _df_hi = float(fwhm_band[0]), float(fwhm_band[1])
        else:
            _, _, _df_lo, _df_hi = adp.infer_acoustic_pitch_band(rm, sr, default_f_lo=130.0, default_f_hi=1600.0)
        _r_fwhm = ref_fwhm_ct
        if _r_fwhm is None:
            _sp_r_a = adp.measure_spectral_pitch_spread_cents(rm, sr, f_lo=_df_lo, f_hi=_df_hi, max_dur_s=None)
            if _sp_r_a.get("available"):
                _r_fwhm = float(_sp_r_a["fwhm_ct"])
        if _r_fwhm is not None:
            _sp_c_a = adp.measure_spectral_pitch_spread_cents(cm, sr, f_lo=_df_lo, f_hi=_df_hi, max_dur_s=None)
            if _sp_c_a.get("available"):
                det_exc_ct = max(0.0, float(_sp_c_a["fwhm_ct"]) - float(_r_fwhm))
    except Exception:
        det_exc_ct = 0.0
    det_pen = (3.50 + 0.50 * (det_exc_ct - 9.5)) if det_exc_ct > 9.5 else 0.0
    # Hard envelope-correlation barrier: patches with env_r < 0.25 (uncorrelated or anti-correlated
    # amplitude envelope vs reference) incur a steep physical penalty and cannot win via MERT alone!
    env_r_pen = 12.0 * max(0.0, 0.25 - env_r)
    score = (
        -1.00 * bark_l1_db
        - 0.70 * env_db_l1
        + 5.00 * cqt84_cos
        + 2.00 * ch_cos
        + 4.20 * env_r
        - env_r_pen
        + mert_term
        + 3.00 * mfcc_cos
        - 0.35 * harm_l1_db
        + 3.00 * onset_r
        - 8.00 * mid_miss_frac
        - 3.00 * max(0.0, d2_spk - 1.25)
        - 1.20 * h1_bad
        - det_pen
        - (8.00 if d1_ok < 0.5 else 0.0)
    )
    return {
        "score": float(score),
        "bark_l1_db": bark_l1_db,
        "env_db_l1": env_db_l1,
        "env_r": env_r,
        "flux_err": flux_err,
        "ch_cos": ch_cos,
        "cqt84_cos": cqt84_cos,
        "flat_err": flat_err,
        "hf_err": hf_err,
        "d1_ok": d1_ok,
        "d2_spk": d2_spk,
        "h1_bad": h1_bad,
        "mert_cos": eff_mert,
        "mfcc_cos": mfcc_cos,
        "harm_sim": harm_sim,
        "harm_l1_db": harm_l1_db,
        "onset_r": onset_r,
        "det_exc_ct": float(det_exc_ct),
        "perceptual_score_0_100": float(pt_m["perceptual_score_0_100"]),
    }


def _resolve_generic_synth_tracks_via_vector_and_neural(
    live_host: str,
    song_slug: str,
    recipe: dict[str, Any],
    handoff: Path,
    stems_out_dir: Path,
    base_work_dir: Path,
    n_samples: int,
    only_stems: set[str] | None = None,
    calibrated_midi_map: dict[str, Path] | None = None,
    orig_mix_mono: np.ndarray | None = None,
    stop_on_reject: bool = False,
    lock_patches: bool = False,
    step3_retrieval_reports: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Path | None, set[str], dict[str, dict[str, Any]]]:
    """
    Stage A-0 — Automatic Vectorized Patch Retrieval (`patch_embeddings_v2.npz`) + Neural Inverse-Synth Resolution.

    Eliminates generic blank Surge XT `__INIT__` fallbacks across ANY song without modifying the
    user's recipe JSON on disk, and returns the ranked Top-5 candidate queue per track so Stage A-2b
    can autonomously escalate on full-song Dry-VST gate failures without human intervention.
    """
    import copy
    import hashlib
    from scipy.signal import stft as _stft_pr

    resolved = copy.deepcopy(recipe)
    dur_s = n_samples / float(RATE)
    orig_generic_keys: set[str] = set()
    resolved_candidates_map: dict[str, dict[str, Any]] = {}
    any_resolved = False

    cache_path = base_work_dir / "resolved_patch_cache.json"
    cache_data: dict[str, Any] = {}
    if cache_path.is_file():
        try:
            cache_data = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache_data = {}

    def _file_sha16(p: Path | None) -> str:
        if p is None or not p.is_file():
            return "none"
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()[:16]

    def _apply_winner_to_track(tr_obj: dict[str, Any], winner_layer: dict[str, Any], tk_name: str) -> None:
        _apply_resolved_layer_to_track(tr_obj, winner_layer, tk_name, song_slug)

    def _apply_winners_to_track(tr_obj: dict[str, Any], winner_layers: list[dict[str, Any]], tk_name: str) -> None:
        _apply_resolved_layers_to_track(tr_obj, winner_layers, tk_name, song_slug)

    pending_tracks: list[dict[str, Any]] = []
    for ti, tr in enumerate(resolved.get("tracks", [])):
        tk = str(tr.get("key", ""))
        if not tk:
            continue
        layers_tr = tr.get("layers") or []
        if not layers_tr:
            continue
        l0 = layers_tr[0]
        eng0 = str(l0.get("engine", "")).lower()
        pat0 = str(l0.get("patch", "")).strip()
        # Stage 4B-3b Arm 1 (D-E140-2, [Mu-S4B2-N2]/[A-S4B2-N3]/[M-S4B2-N3]):
        # Enforce strict Step 3 patch ownership & `--lock-patches` paired A/B invariance!
        if bool(lock_patches) or bool(tr.get("step3_patch_locked", False)):
            continue
        force_res = bool(tr.get("auto_resolve_patch_force", False))
        is_bass_tr = ("bass" in tk.lower()) or (eng0 == "trilian")
        # Preserve explicitly pinned Trilian bass patches unless `auto_resolve_patch_force` or `__INIT__`
        if is_bass_tr and (not force_res) and pat0 and pat0.upper() != "__INIT__":
            continue
        if (not force_res) and (eng0 == "sfz" or (pat0 and pat0.upper() != "__INIT__")):
            continue
        if not bool(tr.get("auto_resolve_patch", resolved.get("auto_resolve_patch", True))):
            continue

        orig_generic_keys.add(tk)
        out_w = stems_out_dir / f"{tk}.wav"
        is_frozen = bool(only_stems) and (tk not in only_stems) and out_w.is_file()
        cal_mp = (calibrated_midi_map or {}).get(tk)
        mel_mid_p = cal_mp if (cal_mp is not None and cal_mp.is_file()) else ((handoff / tr["midi"]) if tr.get("midi") else None)
        ref_rel = tr.get("ref_wet")
        ref_wet_p = (handoff / ref_rel) if (ref_rel and (handoff / ref_rel).is_file()) else None
        ref_dry_p = handoff / "stems_dry" / f"{tk}.wav"
        ref_src_p = ref_dry_p if ref_dry_p.is_file() else ref_wet_p
        if ref_src_p is None or mel_mid_p is None or not mel_mid_p.is_file():
            continue

        # Content-addressed H1 acoustic band tag: mid-register (36..84) retains cache parity, while
        # sub-bass & high-register stems automatically bind to their exact acoustic pitch band.
        _h1_tag = ""
        try:
            _ref_peek_p = ref_wet_p if (ref_wet_p is not None and ref_wet_p.is_file()) else ref_src_p
            _ref_peek = fx.load_44k(_ref_peek_p)
            _plo_ck, _phi_ck, _, _ = adp.infer_acoustic_pitch_band(_ref_peek.mean(axis=1), RATE, is_bass=is_bass_tr)
            if (_plo_ck, _phi_ck) != (36, 84):
                _h1_tag = f"|h1={_plo_ck}-{_phi_ck}"
            del _ref_peek
        except Exception:
            _h1_tag = ""
        ckey = hashlib.sha256(
            f"vec_mert_stack_v17_k32_det|{tk}{_h1_tag}|{_file_sha16(ref_src_p)}|{_file_sha16(ref_wet_p)}|{_file_sha16(mel_mid_p)}".encode("utf-8")
        ).hexdigest()[:16]
        cached_ent = cache_data.get(ckey)
        if isinstance(cached_ent, dict) and (isinstance(cached_ent.get("layers"), list) or isinstance(cached_ent.get("layer"), dict)):
            _use_layers = (
                [
                    ly for ly in cached_ent["layers"]
                    if isinstance(ly, dict)
                    and (str(ly.get("patch", "")).strip().upper() != "__INIT__" or bool(ly.get("param_overrides")))
                ]
                if isinstance(cached_ent.get("layers"), list) and cached_ent["layers"]
                else [cached_ent["layer"]]
            )
            if not _use_layers and isinstance(cached_ent.get("layer"), dict):
                _use_layers = [cached_ent["layer"]]
            _crank = cached_ent.get("candidates_ranked")
            if not isinstance(_crank, list) or not _crank:
                _crank = [{"label": cached_ent.get("label", ""), "score": cached_ent.get("score", 0.0), "layer": _use_layers[0]}]
            _use_label = str(cached_ent.get("label", _use_layers[0].get("patch", "")))
            if (not is_frozen) and cached_ent.get("escalated_from") and int(cached_ent.get("esc_v", 1)) < 4 and isinstance(_crank[0].get("layer"), dict):
                _use_layers = [_crank[0]["layer"]]
                _use_label = str(_crank[0].get("label", _use_layers[0].get("patch", "")))
            # Universal Surge `.fxp` XML harmonic & polyphony integrity guard across ALL stacked layers!
            _fxp_bad_reasons: list[str] = []
            _allow_mono_ck = True
            try:
                _pns_ck = amp.parse_midi_notes(mel_mid_p)
                _pns_ck = _pns_ck[0] if isinstance(_pns_ck, tuple) else _pns_ck
                if len(_pns_ck) >= 6:
                    _pns_s = sorted(_pns_ck, key=lambda z: float(z["start"]))
                    _ov_n = sum(1 for _i in range(1, len(_pns_s)) if float(_pns_s[_i]["start"]) < float(_pns_s[_i - 1]["end"]) - 0.04)
                    if (_ov_n / float(len(_pns_s))) >= 0.14:
                        _allow_mono_ck = False
            except Exception:
                _allow_mono_ck = True
            try:
                import patch_embedding_index as _pei_chk
                for _ul in _use_layers:
                    if str(_ul.get("engine", "")).lower() == "surge":
                        _fxp_chk = _pei_chk.inspect_surge_fxp_pitch_integrity(str(_ul.get("patch", "")), allow_mono=_allow_mono_ck)
                        if not _fxp_chk["ok"]:
                            _fxp_bad_reasons.extend(list(_fxp_chk["reasons"]))
                _crank = [
                    _rc for _rc in _crank
                    if str((_rc.get("layer") or {}).get("engine", "")).lower() != "surge"
                    or _pei_chk.inspect_surge_fxp_pitch_integrity(str((_rc.get("layer") or {}).get("patch", "")), allow_mono=_allow_mono_ck)["ok"]
                ]
            except Exception:
                _fxp_bad_reasons = []
            if _fxp_bad_reasons and (not is_frozen):
                print(
                    f"  [PatchResolve-INVALIDATED] {tk:28s} ({_use_label}) -> {', '.join(_fxp_bad_reasons)} (re-resolving clean preset!)",
                    flush=True,
                )
            else:
                _apply_winners_to_track(tr, _use_layers, tk)
                any_resolved = True
                resolved_candidates_map[tk] = {
                    "ckey": ckey,
                    "label": _use_label,
                    "ranked": _crank,
                }
                print(
                    f"  [PatchResolve-HIT] {tk:28s} -> {_use_label} [{len(_use_layers)}L] "
                    f"(score={cached_ent.get('score', 0.0):.3f}, barkL1={cached_ent.get('bark_l1_db', 0.0):.2f}dB, "
                    f"mert={cached_ent.get('mert_cos', -1.0):.3f}, backups={max(0, len(_crank)-1)})",
                    flush=True,
                )
                continue

        if is_frozen:
            continue

        ref_dry_arr = fx.load_44k(ref_src_p)[:n_samples]
        if len(ref_dry_arr) < n_samples:
            ref_dry_arr = np.vstack([ref_dry_arr, np.zeros((n_samples - len(ref_dry_arr), 2))])
        ref_wet_arr = None
        if ref_wet_p is not None and ref_wet_p.is_file():
            ref_wet_arr = fx.load_44k(ref_wet_p)[:n_samples]
            if len(ref_wet_arr) < n_samples:
                ref_wet_arr = np.vstack([ref_wet_arr, np.zeros((n_samples - len(ref_wet_arr), 2))])
        ref_query = ref_dry_arr
        # Over-Dry HF guard: if Stage 3 UVR stripped >=4.5 dB of genuine >=4 kHz air, score against wet stem!
        if ref_wet_arr is not None and ref_dry_p.is_file():
            _hf_d = fx.filt_band(ref_dry_arr, hpf=4000.0, lpf=16000.0, order=2, sr=RATE)
            _hf_w = fx.filt_band(ref_wet_arr, hpf=4000.0, lpf=16000.0, order=2, sr=RATE)
            _ed = float(np.mean(_hf_d ** 2)) + 1e-18
            _ew = float(np.mean(_hf_w ** 2)) + 1e-18
            _td = float(np.mean(ref_dry_arr ** 2)) + 1e-18
            _tw = float(np.mean(ref_wet_arr ** 2)) + 1e-18
            if (_ew / _tw) >= 0.04 and (10.0 * math.log10((_ew / _tw) / max(_ed / _td, 1e-9))) >= 4.5:
                ref_query = ref_wet_arr

        # 1) Query 4,538-patch / 32,981-probe vectorized embedding index on BOTH dry & wet stems (union!)
        #    so Stage-3 UVR drying never hides genuine pads/bells/shimmers sitting in `stems_wet`!
        cands: list[dict[str, Any]] = []
        windows: list[tuple[float, float]] = []
        try:
            import patch_embedding_index as _pei
            qres_dry = _pei.query_patch_index(
                ref_dry_arr,
                sr=RATE,
                midi_path=mel_mid_p,
                engines=["surge", "keyscape", "trilian", "sfz", "kontakt"],
                top_k_per_engine=12,
                top_k_overall=18,
            )
            qres_wet = (
                _pei.query_patch_index(
                    ref_wet_arr,
                    sr=RATE,
                    midi_path=mel_mid_p,
                    engines=["surge", "keyscape", "trilian", "sfz", "kontakt"],
                    top_k_per_engine=12,
                    top_k_overall=18,
                )
                if (ref_wet_arr is not None and ref_dry_p.is_file())
                else None
            )
            qres = qres_wet if (ref_query is ref_wet_arr and qres_wet is not None) else qres_dry
            unc = qres.get("uncertainty") or {}
            print(
                f"  [PatchResolve-Vec] {tk:28s} | {qres.get('query_latency_ms', 0.0):.2f}ms | "
                f"tier={unc.get('confidence_tier')} top1={unc.get('top1_sim', 0.0):.3f} "
                f"spread={unc.get('cross_regime_spread', 0.0):.3f}",
                flush=True,
            )
            # Interleave dry + wet candidates per engine (Trilian + Surge for bass; Surge + Keyscape + SFZ + Kontakt for melodic!)
            surge_pool: list[dict[str, Any]] = []
            ks_pool: list[dict[str, Any]] = []
            tril_pool: list[dict[str, Any]] = []
            sfz_pool: list[dict[str, Any]] = []
            kontakt_pool: list[dict[str, Any]] = []
            q_sources = [q for q in (qres_dry, qres_wet) if q is not None]
            for rank_i in range(12):
                for qs in q_sources:
                    by_e = qs.get("candidates_by_engine") or {}
                    s_list = by_e.get("surge") or []
                    if rank_i < len(s_list):
                        surge_pool.append(s_list[rank_i])
                    k_list = by_e.get("keyscape") or []
                    if rank_i < len(k_list):
                        ks_pool.append(k_list[rank_i])
                    t_list = by_e.get("trilian") or []
                    if rank_i < len(t_list):
                        tril_pool.append(t_list[rank_i])
                    z_list = by_e.get("sfz") or []
                    if rank_i < len(z_list):
                        sfz_pool.append(z_list[rank_i])
                    kn_list = by_e.get("kontakt") or []
                    if rank_i < len(kn_list):
                        kontakt_pool.append(kn_list[rank_i])
            seen_patches: set[str] = set()
            # Pure acoustic register routing (ZERO `"bass"` string matching!): derive median MIDI pitch directly from query audio!
            _q_regs = qres.get("regimes") or []
            _q_med_p = float(np.median([float(rg.get("med_pitch", 60.0)) for rg in _q_regs])) if _q_regs else 60.0
            _include_tril = (_q_med_p <= 54.0)
            _include_ks = (_q_med_p >= 44.0)
            _include_sfz = (_q_med_p >= 42.0)
            _include_kontakt = (_q_med_p >= 40.0)
            if _include_tril:
                tril_pool.sort(key=lambda z: float(z.get("score", 0.0)), reverse=True)
                n_tril_added = 0
                for tc in tril_pool:
                    if n_tril_added >= 6:
                        break
                    p_str = str(tc.get("patch") or "").strip()
                    if p_str and p_str not in seen_patches:
                        seen_patches.add(p_str)
                        n_tril_added += 1
                        cands.append({
                            "label": f"trilian:{tc.get('name', Path(p_str).stem)}",
                            "vec_sim": float(tc.get("score", 0.0)),
                            "layer": {
                                "engine": "trilian",
                                "db": str(tc.get("db") or "Trilian Library.db"),
                                "patch": p_str,
                                "transpose_st": int(tc.get("transpose_st", 12)),
                            },
                        })
            _q_allow_mono = not (bool(_q_regs) and float(np.mean([float(rg.get("chord_frac", 0.0) or (1.0 if rg.get("is_chord") else 0.0)) for rg in _q_regs])) >= 0.14)
            max_surge_cands = 6 if (_q_med_p <= 44.0) else 14
            n_surge_added = 0
            for sc in surge_pool:
                if n_surge_added >= max_surge_cands:
                    break
                p_str = str(sc.get("patch") or "").strip()
                if p_str and p_str.upper() != "__INIT__" and p_str not in seen_patches:
                    if p_str.lower().endswith(".fxp") and not _pei.inspect_surge_fxp_pitch_integrity(p_str, allow_mono=_q_allow_mono)["ok"]:
                        continue
                    seen_patches.add(p_str)
                    n_surge_added += 1
                    cands.append({
                        "label": f"surge:{sc.get('name', Path(p_str).stem)}",
                        "vec_sim": float(sc.get("score", 0.0)),
                        "layer": {"engine": "surge", "patch": p_str, "transpose_st": 0},
                    })
            if _include_ks:
                ks_pool.sort(key=lambda z: float(z.get("score", 0.0)), reverse=True)
                n_ks_added = 0
                for kc in ks_pool:
                    if n_ks_added >= 5:
                        break
                    p_str = str(kc.get("patch") or "").strip()
                    k_sim = float(kc.get("score", 0.0))
                    # Lower starvation floor (0.22 instead of 0.45): Keyscape's probe embedding distribution sits
                    # lower than Surge's, so 0.45 starved real Rhodes/Wurlitzer patches before auditioning!
                    if p_str and k_sim >= 0.22 and p_str not in seen_patches:
                        seen_patches.add(p_str)
                        n_ks_added += 1
                        cands.append({
                            "label": f"keyscape:{kc.get('name', Path(p_str).stem)}",
                            "vec_sim": k_sim,
                            "layer": {
                                "engine": "keyscape",
                                "db": str(kc.get("db") or "Keyscape Library.db"),
                                "patch": p_str,
                                "transpose_st": int(kc.get("transpose_st", 0)),
                            },
                        })
            if _include_sfz:
                sfz_pool.sort(key=lambda z: float(z.get("score", 0.0)), reverse=True)
                n_sfz_added = 0
                for zc in sfz_pool:
                    if n_sfz_added >= 4:
                        break
                    z_lyr = zc.get("layer") or {}
                    p_str = str(zc.get("sfz") or zc.get("patch") or z_lyr.get("sfz") or z_lyr.get("patch") or "").strip()
                    z_sim = float(zc.get("score", 0.0))
                    if p_str and z_sim >= 0.28 and p_str not in seen_patches:
                        seen_patches.add(p_str)
                        n_sfz_added += 1
                        cands.append({
                            "label": f"sfz:{zc.get('name', Path(p_str).stem)}",
                            "vec_sim": z_sim,
                            "layer": {
                                "engine": "sfz",
                                "sfz": p_str,
                                "patch": p_str,
                                "transpose_st": int(zc.get("transpose_st", z_lyr.get("transpose_st", 0))),
                            },
                        })
            if _include_kontakt:
                # Stage 6B Arm 1: Bridge H1_V8_STEP3_6B Top-12 Kontakt matches into PatchResolve's
                # OS-isolated Kontakt pool (`<= 2` loads/batch, zero Omnisphere!) whenever Step 3
                # already evaluated this stem (`step3_retrieval_reports`), so `H1_V8_STEP3_6B`'s #1/#2
                # Electri6ity guitar competes head-to-head in MERT+CQT+Bark audition!
                _s3_rep_tk = (step3_retrieval_reports or {}).get(tk) or {}
                for _s3_sp in (_s3_rep_tk.get("spans") or []):
                    _s3_id = _s3_sp.get("index_diagnostics") or {}
                    _s3_k_hints = []
                    _bk_raw = (_s3_id.get("best_raw_cos_by_engine") or {}).get("kontakt")
                    if isinstance(_bk_raw, dict) and int(_bk_raw.get("rank", 999)) <= 12 and _bk_raw.get("layer"):
                        _s3_k_hints.append(_bk_raw)
                    for _t12_k in (_s3_id.get("top12_raw_cos") or []):
                        if str(_t12_k.get("engine", "")).lower() == "kontakt" and _t12_k.get("layer"):
                            _s3_k_hints.append(_t12_k)
                    for _kh in _s3_k_hints:
                        _kh_lyr = dict(_kh.get("layer") or {})
                        _kh_pat = str(_kh.get("patch") or _kh_lyr.get("patch") or _kh_lyr.get("state") or "").strip()
                        if _kh_pat:
                            _kh_lbl = str(_kh.get("label", ""))
                            _kh_nm = _kh_lbl.split(":", 1)[1] if ":" in _kh_lbl else _kh_lbl
                            kontakt_pool.append({
                                "name": _kh_nm or Path(_kh_pat.split("#", 1)[0]).stem,
                                "patch": _kh_pat,
                                "score": max(0.75, float(_kh.get("fused_sim", 0.50) or 0.50)),
                                "articulation": str(_kh_lyr.get("articulation", "sustain")).lower(),
                                "transpose_st": int(_kh_lyr.get("transpose_st", 0) or 0),
                                "layer": _kh_lyr,
                            })
            if _include_kontakt and kontakt_pool:
                # Stage 6B Arm 1 + D1: OS-isolated Kontakt 8 (`<= 2` loads/batch) in PatchResolve (zero Omnisphere!).
                # Symmetric articulation-diverse 2-slot selection (zero forced Pass-1 sustain bias!):
                #   Slot 1: strictly highest-scoring Kontakt candidate (`sustain` OR `palm_mute`).
                #   Slot 2: highest-scoring complementary `(articulation, is_amped)` candidate, else #2 overall.
                kontakt_pool.sort(key=lambda z: float(z.get("score", 0.0)), reverse=True)
                n_k8_added = 0
                _first_k_sig: tuple[str, bool] | None = None
                for _kpass in (0, 1, 2):
                    for knc in kontakt_pool:
                        if n_k8_added >= 2:
                            break
                        kn_lyr = dict(knc.get("layer") or {})
                        p_str = str(knc.get("patch") or kn_lyr.get("patch") or kn_lyr.get("state") or "").strip()
                        k_sim = float(knc.get("score", 0.0))
                        k_art = str(kn_lyr.get("articulation") or knc.get("articulation") or "sustain").lower()
                        k_amped = bool(kn_lyr.get("is_amped", knc.get("is_amped", "amped" in p_str.lower())))
                        if _kpass == 1 and _first_k_sig is not None and (k_art, k_amped) == _first_k_sig:
                            continue
                        if p_str and k_sim >= 0.22 and p_str not in seen_patches:
                            seen_patches.add(p_str)
                            n_k8_added += 1
                            st_path = str(kn_lyr.get("state") or p_str.split("#", 1)[0])
                            lyr_out_k = {
                                "engine": "kontakt",
                                "state": st_path,
                                "patch": p_str,
                                "transpose_st": int(knc.get("transpose_st", kn_lyr.get("transpose_st", 0))),
                                "articulation": k_art,
                                "is_amped": k_amped,
                            }
                            _vr_k = kn_lyr.get("vel_range") if kn_lyr.get("vel_range") is not None else knc.get("vel_range")
                            if _vr_k is not None:
                                lyr_out_k["vel_range"] = list(_vr_k)
                            cands.append({
                                "label": f"kontakt:{knc.get('name', Path(st_path).stem)}",
                                "vec_sim": k_sim,
                                "layer": lyr_out_k,
                            })
                            if _kpass == 0:
                                _first_k_sig = (k_art, k_amped)
                                break
                    if n_k8_added >= 2:
                        break
            # Pick up to 2 contrasting active windows (prefer earliest active + loudest active so intros & choruses both match!)
            _reg_sorted = sorted(
                [rg for rg in _q_regs if float(rg.get("end_s", 0.0)) - float(rg.get("start_s", 0.0)) >= 2.5],
                key=lambda rg: float(rg.get("start_s", 0.0)),
            )
            _chosen_regs = []
            if _reg_sorted:
                _chosen_regs.append(_reg_sorted[0])
                if len(_reg_sorted) >= 2:
                    # Pick the most contrasting later regime (preferring non-overlapping loudest/mid-song!)
                    _lat = [rg for rg in _reg_sorted[1:] if abs(float(rg.get("start_s", 0.0)) - float(_reg_sorted[0].get("start_s", 0.0))) >= 8.0]
                    _chosen_regs.append(_lat[-1] if _lat else _reg_sorted[-1])
            for rg in _chosen_regs:
                r0 = float(rg.get("start_s", 0.0))
                r1 = float(rg.get("end_s", min(dur_s, r0 + 8.0)))
                w0 = max(0.0, r0)
                w1 = min(dur_s, max(r1, r0 + 10.0))
                if (w1 - w0) >= 3.0:
                    windows.append((round(w0, 2), round(w1, 2)))
        except Exception as _q_exc:
            print(f"  [PatchResolve-Vec] WARN {tk}: {_q_exc}", flush=True)

        # 1b) Physics-Driven Custom Surge XT Wavetable Instrument Creator (first-class Batch #1 candidate!):
        #     Analytically builds a real playable 16-frame morphing Surge XT `.fxp` patch directly from
        #     the stem's harmonic evolution, 5 ms ADSR, flatness-gated breath noise, and unison FWHM (~0.3s).
        #     Competes head-to-head against factory Surge/Keyscape/Trilian/SFZ presets so we NEVER settle
        #     for a wrong "least-bad" library preset when the song uses a bespoke synth timbre!
        try:
            import surge_wavetable_creator as _swc_pr
            _created_wt_dir = REPO / "songs" / "created_patches" / song_slug
            _wt_fxp_p = _created_wt_dir / f"{tk}_created_wt.fxp"
            _wt_meta = _swc_pr.create_surge_wavetable_patch_from_stem(
                ref_query, mel_mid_p, _wt_fxp_p, sr=RATE, patch_name=f"{song_slug}_{tk}_WT",
            )
            _wt_phys = _wt_meta.get("phys") or {}
            _wt_fd = _wt_phys.get("formant_deconv") or {}
            _wt_fd_s = (
                f" fd={_wt_fd.get('mode')}(hp={float(_wt_fd.get('hpf_hz',0)):.0f},lp={float(_wt_fd.get('lpf_hz',0)):.0f},imp={float(_wt_fd.get('val_improv_p50_pct',0)):+.0f}%)"
                if _wt_fd.get("engaged") else ""
            )
            print(
                f"  [PatchResolve-CreateWT] {tk:24s} -> {_wt_fxp_p.name} ({_wt_meta.get('bytes', 0)}B | "
                f"atk={float(_wt_phys.get('attack_s', 0.0))*1e3:.0f}ms sus={float(_wt_phys.get('sustain_lvl', 0.0)):.2f} "
                f"rel={float(_wt_phys.get('release_s', 0.0))*1e3:.0f}ms f95={float(_wt_phys.get('f95_hz', 0.0)):.0f}Hz{_wt_fd_s})",
                flush=True,
            )
            cands.insert(0, {
                "label": f"created_surge_wt:{tk}",
                "vec_sim": 0.99,
                "is_created_wt": True,
                "layer": {
                    "engine": "surge",
                    "patch": str(_wt_fxp_p.resolve()),
                    "transpose_st": 0,
                    "created_wt": True,
                },
            })
        except Exception as _wt_exc:
            print(f"  [PatchResolve-CreateWT] WARN {tk}: {_wt_exc}", flush=True)

        # 2) Run trained PyTorch Neural Inverse-Synth (`data/surge_inverse_model.pt`) as an auxiliary candidate
        #    (strictly guarded against unstable HF-spike explosions during scoring!)
        try:
            import inverse_synth_surge as _iss_nn
            pred = _iss_nn.predict_surge_params_from_audio(ref_query, sr=RATE, time_varying=True)
            nn_ov = dict(pred.get("param_overrides") or {})
            pb_r = int(round(float(l0.get("pb_range", 2.0))))
            pb_lbl = f"{pb_r} semitones"
            nn_ov["a_pitch_bend_up_range"] = pb_lbl
            nn_ov["a_pitch_bend_down_range"] = pb_lbl
            nn_ov["b_pitch_bend_up_range"] = pb_lbl
            nn_ov["b_pitch_bend_down_range"] = pb_lbl
            nn_pa = dict(pred.get("param_automation") or {})
            cands.append({
                "label": f"neural_surge(conf={pred.get('confidence', 0.0):.2f},auto={len(nn_pa)})",
                "vec_sim": float(pred.get("confidence", 0.0)),
                "layer": {
                    "engine": "surge",
                    "patch": "__INIT__",
                    "transpose_st": 0,
                    "param_overrides": nn_ov,
                    "param_automation": nn_pa,
                },
            })
        except Exception as _nn_exc:
            print(f"  [PatchResolve-Neural] WARN {tk}: {_nn_exc}", flush=True)

        if not windows:
            windows = [(0.0, min(dur_s, 12.0))]
        if cands:
            pending_tracks.append({
                "ti": ti,
                "tk": tk,
                "tr": tr,
                "ckey": ckey,
                "mel_mid_p": mel_mid_p,
                "ref_query": ref_query,
                "windows": windows,
                "cands": cands,
            })

    if pending_tracks:
        import perceptual_timbre_pro as _ptp_aud
        aud_dir = base_work_dir / "_patch_audition"
        if aud_dir.exists():
            shutil.rmtree(aud_dir, ignore_errors=True)
        aud_handoff = aud_dir / "handoff"
        aud_out = aud_dir / "out"
        aud_clips = aud_dir / "clips"
        aud_handoff.mkdir(parents=True, exist_ok=True)
        aud_out.mkdir(parents=True, exist_ok=True)
        aud_clips.mkdir(parents=True, exist_ok=True)

        def _score_audition_clip(
            cand_st: np.ndarray,
            ref_st: np.ndarray,
            mix_slice: np.ndarray | None = None,
            mert_cos: float | None = None,
            ref_fwhm_ct: float | None = None,
            fwhm_band: tuple[float, float] | None = None,
        ) -> dict[str, float]:
            return score_audition_clip_physics(
                cand_st,
                ref_st,
                sr=RATE,
                mix_slice=mix_slice,
                mert_cos=mert_cos,
                ref_fwhm_ct=ref_fwhm_ct,
                fwhm_band=fwhm_band,
            )

        # Per-track sub-batched auditioning: caps heavy sample engines (Kontakt <= 2/batch, Keyscape/Trilian <= 3/batch;
        # Omnisphere permanently excluded) and total VST3 instances (<= 16/batch) so arbitrary-N songs never OOM!
        _MAX_HEAVY_PER_BATCH = 3
        _MAX_KONTAKT_PER_BATCH = 2
        _MAX_TOTAL_PER_BATCH = 16
        _HEAVY_ENGINES = {"trilian", "keyscape", "kontakt"}
        _tot_cands_all = sum(len(it["cands"]) for it in pending_tracks)
        _t_aud_all0 = time.time()
        print(
            f"  [PatchResolve] Auditioning {_tot_cands_all} real VST3/Neural candidate(s) across "
            f"{len(pending_tracks)} track(s) with GPU MERT-v1-95M + Arbitrary-N Multi-Layer Stacking...",
            flush=True,
        )
        try:
            for p_idx, item in enumerate(pending_tracks):
                _t_tr0 = time.time()
                tk = item["tk"]
                ref_q = item["ref_query"]
                wins = item["windows"]
                mid_str = str(item["mel_mid_p"].resolve())
                orig_l0 = (item["tr"].get("layers") or [{}])[0]
                hpf_v = float(orig_l0.get("hpf_hz") or 40.0)
                lpf_v = max(float(orig_l0.get("lpf_hz") or 14000.0), 14000.0)

                # Reference window slices + mix slices + precomputed pitch-spread FWHM for this track
                ref_clips_tr: list[np.ndarray] = []
                mix_slices_tr: list[np.ndarray | None] = []
                win_bounds_tr: list[tuple[int, int]] = []
                ref_fwhm_tr: list[float | None] = []
                fwhm_band_tr: tuple[float, float] = (130.0, 1600.0)
                try:
                    _rq_m = 0.5 * (ref_q[:, 0] + ref_q[:, 1]) if ref_q.ndim == 2 else ref_q
                    _, _, _rflo, _rfhi = adp.infer_acoustic_pitch_band(_rq_m, RATE, default_f_lo=130.0, default_f_hi=1600.0)
                    fwhm_band_tr = (float(_rflo), float(_rfhi))
                except Exception:
                    fwhm_band_tr = (130.0, 1600.0)
                for w0, w1 in wins:
                    i0 = int(round(w0 * RATE))
                    i1 = min(len(ref_q), int(round(w1 * RATE)))
                    win_bounds_tr.append((i0, i1))
                    _rw_sl = ref_q[i0:i1].astype(np.float32, copy=False)
                    ref_clips_tr.append(_rw_sl)
                    mix_slices_tr.append(
                        orig_mix_mono[i0:i1] if (orig_mix_mono is not None and len(orig_mix_mono) >= i1) else None
                    )
                    _rw_fwhm: float | None = None
                    try:
                        _rw_m = 0.5 * (_rw_sl[:, 0] + _rw_sl[:, 1]) if _rw_sl.ndim == 2 else _rw_sl
                        _sp_rw = adp.measure_spectral_pitch_spread_cents(_rw_m, RATE, f_lo=fwhm_band_tr[0], f_hi=fwhm_band_tr[1], max_dur_s=None)
                        if _sp_rw.get("available"):
                            _rw_fwhm = float(_sp_rw["fwhm_ct"])
                    except Exception:
                        _rw_fwhm = None
                    ref_fwhm_tr.append(_rw_fwhm)

                # Separate in-process melodic SFZ and OS-isolated Kontakt 8 candidates from Rust VST3 candidates!
                sfz_cands: list[tuple[int, dict[str, Any]]] = []
                kontakt_cands: list[tuple[int, dict[str, Any]]] = []
                vst_cands: list[tuple[int, dict[str, Any]]] = []
                for c_idx, cand in enumerate(item["cands"]):
                    eng_c = str((cand.get("layer") or {}).get("engine", "")).lower()
                    if eng_c == "sfz":
                        sfz_cands.append((c_idx, cand))
                    elif eng_c == "kontakt":
                        kontakt_cands.append((c_idx, cand))
                    else:
                        vst_cands.append((c_idx, cand))

                # Split this track's VST3 candidates into RAM-safe sub-batches (`<= 2` Kontakt, `<= 3` heavy)
                sub_batches: list[list[tuple[int, dict[str, Any]]]] = []
                cur_batch: list[tuple[int, dict[str, Any]]] = []
                cur_heavy = 0
                cur_kontakt = 0
                for c_idx, cand in vst_cands:
                    _eng_c = str((cand.get("layer") or {}).get("engine", "")).lower()
                    is_heavy = _eng_c in _HEAVY_ENGINES
                    is_kontakt = _eng_c == "kontakt"
                    if cur_batch and (
                        len(cur_batch) >= _MAX_TOTAL_PER_BATCH
                        or (is_heavy and cur_heavy >= _MAX_HEAVY_PER_BATCH)
                        or (is_kontakt and cur_kontakt >= _MAX_KONTAKT_PER_BATCH)
                    ):
                        sub_batches.append(cur_batch)
                        cur_batch = []
                        cur_heavy = 0
                        cur_kontakt = 0
                    cur_batch.append((c_idx, cand))
                    if is_heavy:
                        cur_heavy += 1
                    if is_kontakt:
                        cur_kontakt += 1
                if cur_batch:
                    sub_batches.append(cur_batch)

                # Render all candidate clips first & hold lightweight f32 clips for batched MERT + Arbitrary-N Stacking!
                cand_clips_map: dict[str, list[np.ndarray]] = {}
                rendered_cands: list[dict[str, Any]] = []
                last_loaded_keys: set[str] = set()

                # (A) Render melodic SFZ candidates directly in-process (~0.3s each, zero VST3 reload!)
                if sfz_cands:
                    try:
                        import sfz_melodic_engine as _sfz_aud
                        for c_idx, cand in sfz_cands:
                            ak = f"aud_{p_idx:02d}_{c_idx:02d}"
                            cand["aud_key"] = ak
                            lyr_z = cand["layer"]
                            sfz_rel = str(lyr_z.get("sfz") or lyr_z.get("patch") or "")
                            sfz_p = Path(sfz_rel)
                            if not sfz_p.is_absolute():
                                cand_r = REPO.parent / sfz_rel
                                sfz_p = cand_r if cand_r.exists() else (REPO / sfz_rel)
                            if not sfz_p.is_file():
                                continue
                            ak_clips: list[np.ndarray] = []
                            ok_z = True
                            for wi, (w0, w1) in enumerate(wins):
                                i0, i1 = win_bounds_tr[wi]
                                n_w = i1 - i0
                                pre_s = min(2.0, float(w0))
                                try:
                                    s_full = _sfz_aud.render_sfz_midi(
                                        sfz_p,
                                        item["mel_mid_p"],
                                        min(n_samples, i1 + RATE),
                                        sr=RATE,
                                        transpose_st=int(lyr_z.get("transpose_st", 0)),
                                        pb_range=float(orig_l0.get("pb_range", 2.0)),
                                        tune_ct=float(orig_l0.get("tuning_cents", 0.0)),
                                        t_start_s=max(0.0, float(w0) - pre_s),
                                        t_end_s=min(dur_s, float(w1) + 0.15),
                                    )
                                    c_arr = s_full[i0:i1].astype(np.float32)
                                    if len(c_arr) < n_w:
                                        c_arr = np.vstack([c_arr, np.zeros((n_w - len(c_arr), 2), dtype=np.float32)])
                                    if hpf_v > 20.0 or lpf_v < 20000.0:
                                        c_arr = fx.filt_band(c_arr, hpf=hpf_v if hpf_v > 20.0 else None, lpf=lpf_v if lpf_v < 20000.0 else None, order=2, sr=RATE).astype(np.float32)
                                    ak_clips.append(c_arr[:n_w])
                                except Exception as _z_exc:
                                    ok_z = False
                                    print(f"    [PatchResolve] WARN SFZ clip {cand['label']}: {_z_exc}", flush=True)
                                    break
                            if ok_z and len(ak_clips) == len(wins):
                                cand_clips_map[ak] = ak_clips
                                rendered_cands.append(cand)
                    except Exception as _sfz_all_exc:
                        print(f"    [PatchResolve] WARN melodic SFZ audition skipped: {_sfz_all_exc}", flush=True)

                # (A2) Render Kontakt 8 candidates in OS-isolated <=2-load subprocesses (zero NI DoVMUnLock Rust deadlock!)
                if kontakt_cands:
                    try:
                        import subprocess as _sp_prk8
                        import soundfile as _sf_prk8
                        import hybrid_step3_patch_retriever as _s3prk8
                        _venv_prk8 = REPO / ".venv" / "Scripts" / "python.exe"
                        _notes_prk8 = amp.parse_midi_notes(item["mel_mid_p"])[0] if item["mel_mid_p"].is_file() else []
                        if _venv_prk8.is_file() and _notes_prk8:
                            with tempfile.TemporaryDirectory(prefix=f"prk8_{tk}_") as _td_prk8:
                                _td_prp = Path(_td_prk8)
                                for _kb0 in range(0, len(kontakt_cands), _MAX_KONTAKT_PER_BATCH):
                                    _kb_sl = kontakt_cands[_kb0 : _kb0 + _MAX_KONTAKT_PER_BATCH]
                                    _kj_list = []
                                    for c_idx, cand in _kb_sl:
                                        ak = f"aud_{p_idx:02d}_{c_idx:02d}"
                                        cand["aud_key"] = ak
                                        lyr_k = cand["layer"]
                                        st_rel = str(lyr_k.get("state") or lyr_k.get("state_path") or lyr_k.get("patch") or "").split("#", 1)[0]
                                        st_p = Path(st_rel)
                                        if not st_p.is_absolute():
                                            st_p = REPO / st_rel
                                        if not st_p.is_file() and (REPO / "states" / "kontakt" / st_p.name).is_file():
                                            st_p = REPO / "states" / "kontakt" / st_p.name
                                        if not st_p.is_file():
                                            continue
                                        t_st_k = int(lyr_k.get("transpose_st") or 0)
                                        pb_r_k = max(0.5, float(orig_l0.get("pb_range", 2.0) or 2.0))
                                        eff_tun_k = float(orig_l0.get("tuning_cents", 0.0) or 0.0)
                                        vr_k = lyr_k.get("vel_range")
                                        is_e6_k = "electri6ity" in str(st_p.name).lower()
                                        det_st_k = _s3prk8.compute_electri6ity_detune_shift(_notes_prk8, t_st=t_st_k, eff_tune_ct=eff_tun_k, pb_range=pb_r_k) if is_e6_k else 0
                                        t_st_k_eff = t_st_k + det_st_k
                                        eff_tun_k_eff = eff_tun_k - 100.0 * float(det_st_k)
                                        pb_v_k = int(max(0, min(16383, round(8192.0 + (eff_tun_k_eff / (100.0 * pb_r_k)) * 8192.0))))
                                        pmin_k = int(lyr_k.get("note_min", 40 if is_e6_k else 0))
                                        pmax_k = int(lyr_k.get("note_max", 86 if is_e6_k else 127))
                                        w_specs_k = []
                                        for wi, (w0, w1) in enumerate(wins):
                                            pre_s = min(2.0, float(w0))
                                            wn_k = _s3prk8._slice_notes_window(_notes_prk8, max(0.0, float(w0) - pre_s), float(w1))
                                            dur_wk = float(w1) - max(0.0, float(w0) - pre_s)
                                            _kn_list = []
                                            for nt in wn_k:
                                                if float(nt["start"]) >= dur_wk - 0.03:
                                                    continue
                                                pk_m = _s3prk8.fold_kontakt_playable_pitch(
                                                    int(nt["pitch"]) + t_st_k_eff, is_electri6ity=is_e6_k, p_min=pmin_k, p_max=pmax_k,
                                                )
                                                if pk_m is None:
                                                    continue
                                                _kn_list.append({
                                                    "pitch": int(pk_m),
                                                    "start": float(nt["start"]),
                                                    "end": min(dur_wk - 0.02, float(nt["end"])),
                                                    "vel": _s3prk8.apply_layer_vel_range(int(nt.get("vel", 90)), vr_k),
                                                })
                                            w_specs_k.append({
                                                "wi": wi, "pre_s": pre_s, "dur_s": dur_wk,
                                                "lookahead_comp_s": (0.032 if is_e6_k else 0.0),
                                                "treble_split_midi": (_s3prk8.ELECTRI6ITY_TREBLE_SPLIT_MIDI if is_e6_k else 0),
                                                "treble_boost_db": (_s3prk8.ELECTRI6ITY_TREBLE_PICKUP_BOOST_DB if is_e6_k else 0.0),
                                                "pb_val": pb_v_k,
                                                "notes": _kn_list, "out_wav": str(_td_prp / f"{ak}_w{wi}.wav"),
                                            })
                                        _kj_list.append({"ak": ak, "cand": cand, "state": str(st_p.resolve()), "wins": w_specs_k})
                                    if not _kj_list:
                                        continue
                                    _sp_prp = _td_prp / f"kb_{_kb0}.json"
                                    _sp_prp.write_text(
                                        json.dumps([{"ak": x["ak"], "state": x["state"], "wins": x["wins"]} for x in _kj_list]),
                                        encoding="utf-8",
                                    )
                                    _wk_prk8 = _s3prk8.build_kontakt_isolated_worker_script(REPO, multi_job=True)
                                    _sp_prk8.run(
                                        [str(_venv_prk8), "-u", "-B", "-c", _wk_prk8, str(_sp_prp)],
                                        check=True, timeout=180, stdout=_sp_prk8.DEVNULL, stderr=_sp_prk8.DEVNULL,
                                    )
                                    for xj in _kj_list:
                                        ak_clips_k: list[np.ndarray] = []
                                        ok_k = True
                                        for ws in xj["wins"]:
                                            wp = Path(ws["out_wav"])
                                            if not wp.is_file():
                                                ok_k = False
                                                break
                                            c_raw, _ = _sf_prk8.read(str(wp), dtype="float32", always_2d=True)
                                            if c_raw.shape[1] == 1:
                                                c_raw = np.repeat(c_raw, 2, axis=1)
                                            pre_n = int(round(float(ws["pre_s"]) * RATE))
                                            c_arr = c_raw[pre_n:, :2] if len(c_raw) > pre_n else c_raw[:, :2]
                                            i0, i1 = win_bounds_tr[int(ws["wi"])]
                                            n_w = i1 - i0
                                            if len(c_arr) < n_w:
                                                c_arr = np.vstack([c_arr, np.zeros((n_w - len(c_arr), 2), dtype=np.float32)])
                                            c_arr = c_arr[:n_w].astype(np.float32)
                                            if hpf_v > 20.0 or lpf_v < 20000.0:
                                                c_arr = fx.filt_band(c_arr, hpf=hpf_v if hpf_v > 20.0 else None, lpf=lpf_v if lpf_v < 20000.0 else None, order=2, sr=RATE).astype(np.float32)
                                            ak_clips_k.append(c_arr[:n_w])
                                        if ok_k and len(ak_clips_k) == len(wins):
                                            cand_clips_map[xj["ak"]] = ak_clips_k
                                            rendered_cands.append(xj["cand"])
                    except Exception as _k8_pr_exc:
                        print(f"    [PatchResolve] WARN Kontakt isolated audition skipped: {_k8_pr_exc}", flush=True)

                # (B) Render VST3 candidates via RAM-safe Rust sub-batches
                for b_idx, batch in enumerate(sub_batches):
                    aud_tracks_rec: list[dict[str, Any]] = []
                    aud_tracks_rm: list[dict[str, Any]] = []
                    batch_keys: set[str] = set()
                    for c_idx, cand in batch:
                        aud_key = f"aud_{p_idx:02d}_{c_idx:02d}"
                        cand["aud_key"] = aud_key
                        batch_keys.add(aud_key)
                        lyr_aud = dict(cand["layer"])
                        lyr_aud["gain"] = 1.0
                        lyr_aud["pb_range"] = float(orig_l0.get("pb_range", 2.0))
                        lyr_aud["tuning_cents"] = float(orig_l0.get("tuning_cents", 0.0))
                        lyr_aud["hpf_hz"] = hpf_v
                        lyr_aud["lpf_hz"] = lpf_v
                        aud_tracks_rec.append({
                            "key": aud_key,
                            "midi": mid_str,
                            "width": 1.0,
                            "layers": [lyr_aud],
                            "post_fx": {"hpf_hz": hpf_v, "lpf_hz": lpf_v, "room_wet": 0.0, "mono_out": False},
                        })
                        aud_tracks_rm.append({"key": aud_key})

                    aud_slug = f"{song_slug}__aud_{p_idx:02d}_{b_idx:02d}"
                    aud_rec_p = aud_dir / f"audition_recipe_{p_idx:02d}_{b_idx:02d}.json"
                    aud_rm_p = aud_out / "render_manifest.json"
                    aud_rec_p.write_text(json.dumps({"song_slug": aud_slug, "tracks": aud_tracks_rec}, indent=2), encoding="utf-8")
                    aud_rm_p.write_text(json.dumps({"duration_s": dur_s, "bpm": 115.0, "tracks": aud_tracks_rm}, indent=2), encoding="utf-8")

                    _batch_loaded = False
                    for _bl_try in range(2):
                        try:
                            _http_post_json(
                                f"{live_host}/api/native/load_song",
                                {
                                    "slug": aud_slug,
                                    "sync": True,
                                    "force": True,
                                    "handoff_dir": str(aud_handoff.resolve()),
                                    "out_dir": str(aud_out.resolve()),
                                    "recipe_path": str(aud_rec_p.resolve()),
                                },
                                timeout=180.0,
                            )
                            last_loaded_keys = batch_keys
                            _batch_loaded = True
                            break
                        except Exception as _bl_exc:
                            if _bl_try == 0 and _is_host_disconnect_exc(_bl_exc) and _recycle_local_rust_host(
                                live_host,
                                reason=f"PatchResolve batch load_song disconnect on {tk} b{b_idx}",
                                allow_interactive_port=True,
                            ):
                                continue
                            print(f"    [PatchResolve] WARN batch load_song failed for {tk} b{b_idx} ({_bl_exc}); skipping batch", flush=True)
                            break
                    if not _batch_loaded:
                        continue

                    _consec_pr_timeouts = 0
                    for _, cand in batch:
                        ak = cand["aud_key"]
                        ak_clips: list[np.ndarray] = []
                        ok_all_w = True
                        for wi, (w0, w1) in enumerate(wins):
                            clip_w = aud_clips / f"{ak}_w{wi}.wav"
                            pre_s = min(2.0, float(w0))
                            pre_n = int(round(pre_s * RATE))
                            try:
                                _http_post_json(
                                    f"{live_host}/api/native/render_clip",
                                    {"track_key": ak, "t_start": max(0.0, float(w0) - pre_s), "t_end": float(w1), "out_wav": str(clip_w), "midi_path": mid_str},
                                    timeout=60.0,
                                )
                                _consec_pr_timeouts = 0
                                if clip_w.is_file():
                                    c_raw = fx.load_44k(clip_w).astype(np.float32)
                                    c_arr = c_raw[pre_n:] if len(c_raw) > pre_n else c_raw
                                    i0, i1 = win_bounds_tr[wi]
                                    n_w = i1 - i0
                                    if len(c_arr) < n_w:
                                        c_arr = np.vstack([c_arr, np.zeros((n_w - len(c_arr), 2), dtype=np.float32)])
                                    ak_clips.append(c_arr[:n_w])
                                else:
                                    ok_all_w = False
                            except Exception as _rc_exc:
                                ok_all_w = False
                                print(f"    [PatchResolve] WARN render_clip {ak} [{w0}-{w1}s]: {_rc_exc}", flush=True)
                                if _is_host_disconnect_exc(_rc_exc) or _is_host_timeout_exc(_rc_exc):
                                    _consec_pr_timeouts += 1
                                    if _consec_pr_timeouts >= 3:
                                        if _recycle_local_rust_host(
                                            live_host,
                                            reason=f"PatchResolve {_consec_pr_timeouts} consecutive render_clip timeouts/disconnects on {tk} b{b_idx}",
                                            allow_interactive_port=True,
                                        ):
                                            _consec_pr_timeouts = 0
                                            try:
                                                _http_post_json(
                                                    f"{live_host}/api/native/load_song",
                                                    {
                                                        "slug": aud_slug,
                                                        "sync": True,
                                                        "force": True,
                                                        "handoff_dir": str(aud_handoff.resolve()),
                                                        "out_dir": str(aud_out.resolve()),
                                                        "recipe_path": str(aud_rec_p.resolve()),
                                                    },
                                                    timeout=180.0,
                                                )
                                            except Exception:
                                                pass
                                        break
                        if ok_all_w and len(ak_clips) == len(wins):
                            cand_clips_map[ak] = ak_clips
                            rendered_cands.append(cand)

                # ONE batched GPU MERT-v1-95M pass per window across all rendered candidates!
                mert_by_ak: dict[str, list[float | None]] = {c["aud_key"]: [None] * len(wins) for c in rendered_cands}
                if rendered_cands:
                    for wi in range(len(wins)):
                        w_cands_audio = [cand_clips_map[c["aud_key"]][wi] for c in rendered_cands]
                        mert_sims_w = _ptp_aud.compute_mert_batch_similarities(w_cands_audio, ref_clips_tr[wi], sr=RATE)
                        for ci_m, c_m in enumerate(rendered_cands):
                            mert_by_ak[c_m["aud_key"]][wi] = mert_sims_w[ci_m]

                board: list[dict[str, Any]] = []
                for cand in rendered_cands:
                    ak = cand["aud_key"]
                    m_list = [
                        _score_audition_clip(
                            cand_clips_map[ak][wi],
                            ref_clips_tr[wi],
                            mix_slice=mix_slices_tr[wi],
                            mert_cos=mert_by_ak[ak][wi],
                            ref_fwhm_ct=ref_fwhm_tr[wi],
                            fwhm_band=fwhm_band_tr,
                        )
                        for wi in range(len(wins))
                    ]
                    agg = {k: float(np.mean([m[k] for m in m_list])) for k in m_list[0]}
                    # Stability guard on `neural_surge` (__INIT__): block unstable HF-spike explosions from beating real VSTs!
                    if str((cand.get("layer") or {}).get("patch", "")).strip().upper() == "__INIT__":
                        if agg.get("d2_spk", 1.0) > 1.40 or agg.get("bark_l1_db", 0.0) > 14.0:
                            agg["score"] -= 12.0
                    board.append({**cand, **agg})

                board.sort(key=lambda z: z["score"], reverse=True)
                print(
                    f"  [PatchResolve] Leaderboard for {tk} (windows={wins}, {len(sub_batches)} VST batch(es) + {len(sfz_cands)} SFZ + {len(kontakt_cands)} Kontakt, "
                    f"{(time.time() - _t_tr0):.1f}s / total {(time.time() - _t_aud_all0):.1f}s):",
                    flush=True,
                )
                for rank_i, b in enumerate(board[:12], 1):
                    mark = "WINNER" if rank_i == 1 else f"#{rank_i}"
                    print(
                        f"    [{mark:6s}] {b['label']:40s} | sc={b['score']:+6.2f} | "
                        f"cqt={b.get('cqt84_cos', 0.0):.3f} envR={b.get('env_r', 0.0):+.2f} mert={b.get('mert_cos', -1.0):+.3f} "
                        f"hL1={b.get('harm_l1_db', 0.0):4.1f} onR={b.get('onset_r', 0.0):+.2f} | "
                        f"bark={b['bark_l1_db']:5.2f}dB ch={b['ch_cos']:.3f} d2={b.get('d2_spk', 1.0):.2f}x det={b.get('det_exc_ct', 0.0):+.1f}ct",
                        flush=True,
                    )
                if board and board[0]["score"] > -50.0:
                    # Live Rust-host Surge XT parameter fine-tuning on the winning Surge preset (AND on
                    # `created_surge_wt` when within striking distance!) BEFORE multi-layer stacking.
                    # Tunes cutoff, click-free ADSR + release, & resonance in ~2s via `/api/native/vst_live`!
                    def _tune_surge_board_entry(_entry: dict[str, Any], _tag_suffix: str = "") -> None:
                        nonlocal last_loaded_keys
                        _e_lyr = _entry.get("layer") or {}
                        if (
                            str(_e_lyr.get("engine", "")).lower() != "surge"
                            or str(_e_lyr.get("patch", "")).strip().upper() == "__INIT__"
                        ):
                            return
                        try:
                            tune_ak = str(_entry["aud_key"])
                            if tune_ak not in last_loaded_keys:
                                t_lyr_aud = dict(_e_lyr)
                                t_lyr_aud.update({
                                    "gain": 1.0,
                                    "pb_range": float(orig_l0.get("pb_range", 2.0)),
                                    "tuning_cents": float(orig_l0.get("tuning_cents", 0.0)),
                                    "hpf_hz": hpf_v,
                                    "lpf_hz": lpf_v,
                                })
                                t_slug = f"{song_slug}__tune_{p_idx:02d}{_tag_suffix}"
                                t_rec_p = aud_dir / f"tune_recipe_{p_idx:02d}{_tag_suffix}.json"
                                t_rec_p.write_text(json.dumps({
                                    "song_slug": t_slug,
                                    "tracks": [{
                                        "key": tune_ak, "midi": mid_str, "width": 1.0,
                                        "layers": [t_lyr_aud],
                                        "post_fx": {"hpf_hz": hpf_v, "lpf_hz": lpf_v, "room_wet": 0.0, "mono_out": False},
                                    }],
                                }, indent=2), encoding="utf-8")
                                (aud_out / "render_manifest.json").write_text(
                                    json.dumps({"duration_s": dur_s, "bpm": 115.0, "tracks": [{"key": tune_ak}]}, indent=2),
                                    encoding="utf-8",
                                )
                                _http_post_json(
                                    f"{live_host}/api/native/load_song",
                                    {
                                        "slug": t_slug, "sync": True, "force": True,
                                        "handoff_dir": str(aud_handoff.resolve()),
                                        "out_dir": str(aud_out.resolve()),
                                        "recipe_path": str(t_rec_p.resolve()),
                                    },
                                    timeout=90.0,
                                )
                                last_loaded_keys = {tune_ak}

                            base_sc_t = float(_entry["score"])
                            base_mert_t = [mert_by_ak[tune_ak][wi] for wi in range(len(wins))]
                            best_ov: dict[str, float] = dict(_e_lyr.get("param_overrides") or {})
                            best_sc_t = base_sc_t
                            best_clips_t = list(cand_clips_map[tune_ak])
                            # Coordinate sweep across the 6 highest-leverage physical synth knobs (click-free min atk 0.04!)
                            # On staccato/percussive riffs (med_dur < 0.22s or is_staccato), cap attack <= 0.11 (~18ms)
                            # so slow 80-250ms swell attacks can NEVER destroy rhythmic crispness or Gate 2 EnvCorr!
                            _tp_tune = (item["tr"].get("audition_summary") or {}).get("target_profile") or {}
                            _is_stacc_tune = bool(_tp_tune.get("is_staccato", False)) or (float(_tp_tune.get("med_dur_s", 0.5) or 0.5) < 0.22)
                            _atk_grid_t = [0.03, 0.06, 0.11] if _is_stacc_tune else [0.04, 0.12, 0.28, 0.44]
                            _tune_grid: list[tuple[str, list[float]]] = [
                                ("a_filter_1_cutoff", [0.24, 0.42, 0.60, 0.78, 0.90]),
                                ("a_amp_eg_attack", _atk_grid_t),
                                ("a_amp_eg_sustain", [0.05, 0.18, 0.52, 0.88]),
                                ("a_amp_eg_decay", [0.16, 0.34, 0.55, 0.76]),
                                ("a_amp_eg_release", [0.10, 0.26, 0.46]),
                                ("a_filter_1_resonance", [0.00, 0.22, 0.42]),
                            ]
                            for p_key, p_vals in _tune_grid:
                                best_val_k: float | None = None
                                for pv in p_vals:
                                    trial_ov = dict(best_ov)
                                    trial_ov[p_key] = float(pv)
                                    _http_post_json(
                                        f"{live_host}/api/native/vst_live/{tune_ak}",
                                        {"param_overrides": trial_ov},
                                        timeout=15.0,
                                    )
                                    tr_clips: list[np.ndarray] = []
                                    ok_tr = True
                                    for wi, (w0, w1) in enumerate(wins):
                                        cw = aud_clips / f"{tune_ak}_tune_w{wi}.wav"
                                        pre_s_t = min(2.0, float(w0))
                                        pre_n_t = int(round(pre_s_t * RATE))
                                        _http_post_json(
                                            f"{live_host}/api/native/render_clip",
                                            {"track_key": tune_ak, "t_start": max(0.0, float(w0) - pre_s_t), "t_end": float(w1), "out_wav": str(cw), "midi_path": mid_str},
                                            timeout=30.0,
                                        )
                                        if cw.is_file():
                                            ca_raw = fx.load_44k(cw).astype(np.float32)
                                            ca = ca_raw[pre_n_t:] if len(ca_raw) > pre_n_t else ca_raw
                                            i0, i1 = win_bounds_tr[wi]
                                            nw = i1 - i0
                                            if len(ca) < nw:
                                                ca = np.vstack([ca, np.zeros((nw - len(ca), 2), dtype=np.float32)])
                                            tr_clips.append(ca[:nw])
                                        else:
                                            ok_tr = False
                                            break
                                    if not ok_tr or len(tr_clips) != len(wins):
                                        continue
                                    tm_list = [
                                        _score_audition_clip(
                                            tr_clips[wi], ref_clips_tr[wi], mix_slice=mix_slices_tr[wi],
                                            mert_cos=base_mert_t[wi], ref_fwhm_ct=ref_fwhm_tr[wi], fwhm_band=fwhm_band_tr,
                                        )
                                        for wi in range(len(wins))
                                    ]
                                    t_agg = {k: float(np.mean([m[k] for m in tm_list])) for k in tm_list[0]}
                                    if t_agg["d1_ok"] >= 0.5 and t_agg["d2_spk"] <= max(1.35, float(_entry.get("d2_spk", 1.0)) + 0.12):
                                        if t_agg["score"] > best_sc_t + 0.15:
                                            best_sc_t = float(t_agg["score"])
                                            best_val_k = float(pv)
                                            best_clips_t = tr_clips
                                if best_val_k is not None:
                                    best_ov[p_key] = best_val_k
                            if best_ov and (best_sc_t >= base_sc_t + 0.25):
                                tuned_mert = [
                                    (_ptp_aud.compute_mert_batch_similarities([best_clips_t[wi]], ref_clips_tr[wi], sr=RATE)[0])
                                    for wi in range(len(wins))
                                ]
                                exact_tm = [
                                    _score_audition_clip(
                                        best_clips_t[wi], ref_clips_tr[wi], mix_slice=mix_slices_tr[wi],
                                        mert_cos=tuned_mert[wi], ref_fwhm_ct=ref_fwhm_tr[wi], fwhm_band=fwhm_band_tr,
                                    )
                                    for wi in range(len(wins))
                                ]
                                exact_agg = {k: float(np.mean([m[k] for m in exact_tm])) for k in exact_tm[0]}
                                if exact_agg["score"] >= base_sc_t + 0.20:
                                    _entry["layer"] = dict(_e_lyr)
                                    _entry["layer"]["param_overrides"] = dict(best_ov)
                                    for _ek, _ev in exact_agg.items():
                                        _entry[_ek] = _ev
                                    cand_clips_map[tune_ak] = best_clips_t
                                    print(
                                        f"    [PatchResolve-Tune] {tk} tuned {_entry['label']} | "
                                        f"sc {base_sc_t:+.2f}->{exact_agg['score']:+.2f} "
                                        f"(cqt={exact_agg['cqt84_cos']:.3f}, envR={exact_agg['env_r']:+.2f}, bark={exact_agg['bark_l1_db']:.2f}dB) | "
                                        f"overrides={best_ov}",
                                        flush=True,
                                    )
                        except Exception as _tn_exc:
                            print(f"    [PatchResolve-Tune] WARN {tk} ({_entry.get('label')}): {_tn_exc}", flush=True)

                    _tune_surge_board_entry(board[0], "_top0")
                    # Always give our physics-created Surge XT wavetable a fair tuned shot if it sits in top 6!
                    if not bool(board[0].get("is_created_wt", False)):
                        _wt_cand_b = next((b for b in board[1:6] if bool(b.get("is_created_wt", False))), None)
                        if _wt_cand_b is not None and (
                            float(_wt_cand_b["score"]) >= float(board[0]["score"]) - 3.5
                            or float(board[0].get("env_r", 1.0)) < 0.55
                        ):
                            _tune_surge_board_entry(_wt_cand_b, "_wt")
                            board.sort(key=lambda z: z["score"], reverse=True)

                    # Arbitrary-N Greedy Residual Multi-Layer VST+SFZ Stacking (Layer 1 -> 2 -> 3 -> 4 -> ... up to 6!)
                    stacked_layers, stack_metrics, stack_trace = _ptp_aud.solve_arbitrary_n_multilayer_stack(
                        cand_clips_map,
                        ref_clips_tr,
                        mix_slices_tr,
                        board,
                        lambda cs, rs, ms, mc: _score_audition_clip(
                            cs, rs, mix_slice=ms, mert_cos=mc, fwhm_band=fwhm_band_tr
                        ),
                        sr=RATE,
                        max_layers=6,
                        min_score_gain=0.16,
                        min_layer_weight=0.10,
                    )
                    if not stacked_layers:
                        stacked_layers = [board[0]["layer"]]
                        stack_metrics = board[0]
                    win_label = (
                        " + ".join(
                            f"{ly.get('engine')}:{Path(str(ly.get('patch', ''))).stem}"
                            + (f"[{ly['stack_role']}]" if ly.get("stack_role", "full") != "full" else "")
                            for ly in stacked_layers
                        )
                        if len(stacked_layers) > 1
                        else board[0]["label"]
                    )
                    if len(stacked_layers) > 1:
                        print(f"    [PatchResolve-Stack] {tk} -> {len(stacked_layers)}-LAYER STACK ({win_label}):", flush=True)
                        for _st_ln in stack_trace:
                            print(f"      {_st_ln}", flush=True)
                    _apply_winners_to_track(item["tr"], stacked_layers, tk)
                    any_resolved = True
                    _top_ranked = [
                        {
                            "label": b["label"],
                            "score": round(float(b["score"]), 4),
                            "bark_l1_db": round(float(b["bark_l1_db"]), 3),
                            "env_r": round(float(b["env_r"]), 4),
                            "ch_cos": round(float(b["ch_cos"]), 4),
                            "mert_cos": round(float(b.get("mert_cos", -1.0)), 4),
                            "mfcc_cos": round(float(b.get("mfcc_cos", 0.0)), 4),
                            "onset_r": round(float(b.get("onset_r", 0.0)), 4),
                            "layer": b["layer"],
                        }
                        for b in board[:10]
                        if b.get("score", -99.0) > -50.0
                    ]
                    cache_data[item["ckey"]] = {
                        "tk": tk,
                        "label": win_label,
                        "score": round(float(stack_metrics.get("score", board[0]["score"])), 4),
                        "bark_l1_db": round(float(stack_metrics.get("bark_l1_db", board[0]["bark_l1_db"])), 3),
                        "env_r": round(float(stack_metrics.get("env_r", board[0]["env_r"])), 4),
                        "ch_cos": round(float(stack_metrics.get("ch_cos", board[0]["ch_cos"])), 4),
                        "mert_cos": round(float(stack_metrics.get("mert_cos", board[0].get("mert_cos", -1.0))), 4),
                        "mfcc_cos": round(float(stack_metrics.get("mfcc_cos", board[0].get("mfcc_cos", 0.0))), 4),
                        "onset_r": round(float(stack_metrics.get("onset_r", board[0].get("onset_r", 0.0))), 4),
                        "layer": stacked_layers[0],
                        "layers": stacked_layers,
                        "candidates_ranked": _top_ranked,
                    }
                    resolved_candidates_map[tk] = {
                        "ckey": item["ckey"],
                        "label": win_label,
                        "ranked": _top_ranked,
                    }
                    # Persist cache incrementally after each resolved track so retries never re-audition!
                    cache_path.write_text(json.dumps(cache_data, indent=2), encoding="utf-8")
                    # Publish real-time Stage-1 Live Approval A/B audio immediately so the user can audition
                    # this instrument while the remaining stems resolve (ZERO waiting until end of song!).
                    try:
                        import live_approval_feed as _laf_s1
                        _pub_clip0: np.ndarray | None = None
                        if len(stacked_layers) == 1:
                            _pub_clip0 = cand_clips_map.get(str(board[0]["aud_key"]), [None])[0]
                        else:
                            _acc_c0 = np.zeros_like(ref_clips_tr[0], dtype=np.float64)
                            _any_c0 = False
                            for _sl_p in stacked_layers:
                                _sl_sig = (str(_sl_p.get("engine", "")).lower(), str(_sl_p.get("patch", "")).strip())
                                _mb_p = next(
                                    (b for b in board if (str((b.get("layer") or {}).get("engine", "")).lower(), str((b.get("layer") or {}).get("patch", "")).strip()) == _sl_sig),
                                    None,
                                )
                                if _mb_p is not None and str(_mb_p.get("aud_key", "")) in cand_clips_map:
                                    _cl_a = cand_clips_map[str(_mb_p["aud_key"])][0].astype(np.float64)
                                    _rc_a = float(np.sqrt(np.mean(_cl_a ** 2) + 1e-18))
                                    _w_a = float(_sl_p.get("stack_rms_share", _sl_p.get("gain", 1.0)))
                                    if _rc_a > 1e-7:
                                        _acc_c0 += (_cl_a / _rc_a) * _w_a
                                        _any_c0 = True
                            if _any_c0:
                                _pub_clip0 = _acc_c0.astype(np.float32)
                        if _pub_clip0 is not None and len(ref_clips_tr) > 0:
                            _s1_sc = float(stack_metrics.get("score", board[0]["score"]))
                            _s1_er = float(stack_metrics.get("env_r", board[0]["env_r"]))
                            _s1_cqt = float(stack_metrics.get("cqt84_cos", board[0].get("cqt84_cos", 0.0)))
                            _s1_has_wt = any(bool(ly.get("created_wt")) or "_created_wt.fxp" in str(ly.get("patch", "")) for ly in stacked_layers)
                            _s1_stat = (
                                "CREATED_WT_PICK" if _s1_has_wt
                                else ("PATCH_APPROVED" if (_s1_sc >= -2.0 and _s1_er >= 0.35 and _s1_cqt >= 0.55) else "LOW_CONFIDENCE_CHECK")
                            )
                            _laf_s1.publish_approval_audio(
                                out_dir=stems_out_dir.parent,
                                song_slug=song_slug,
                                stem_key=tk,
                                stage="01_patch_resolve",
                                label=win_label,
                                ref_audio=ref_clips_tr[0],
                                rend_audio=_pub_clip0,
                                sr=RATE,
                                metrics={
                                    "score": round(_s1_sc, 2),
                                    "cqt84": round(_s1_cqt, 3),
                                    "mert_cos": round(float(stack_metrics.get("mert_cos", board[0].get("mert_cos", -1.0))), 3),
                                    "mfcc_cos": round(float(stack_metrics.get("mfcc_cos", board[0].get("mfcc_cos", 0.0))), 3),
                                    "bark_l1_db": round(float(stack_metrics.get("bark_l1_db", board[0]["bark_l1_db"])), 2),
                                    "env_r": round(_s1_er, 2),
                                    "ch_cos": round(float(stack_metrics.get("ch_cos", board[0]["ch_cos"])), 3),
                                },
                                layers=stacked_layers,
                                status=_s1_stat,
                                window_hint=wins[0],
                                source_origin="pipeline_direct",
                            )
                            print(f"    [LiveApproval] Published Stage-1 A/B -> {tk} ({_s1_stat} | {win_label})", flush=True)
                        if stop_on_reject:
                            _rej1 = _laf_s1.check_human_rejection(stems_out_dir.parent, tk)
                            if _rej1 is not None:
                                print(f"  [STOP-ON-REJECT] Human rejected {tk} ({_rej1.get('note', '')}) — halting run cleanly!", flush=True)
                                raise SystemExit(4)
                    except SystemExit:
                        raise
                    except Exception as _laf1_exc:
                        print(f"    [LiveApproval] WARN Stage-1 publish skipped for {tk}: {_laf1_exc}", flush=True)
                else:
                    # Safety guard: NEVER allow `trilian`/`keyscape` placeholder `__INIT__` to leak into main load_song!
                    _l0_chk = (item["tr"].get("layers") or [{}])[0]
                    if str(_l0_chk.get("engine", "")).lower() in _HEAVY_ENGINES and str(_l0_chk.get("patch", "")).strip().upper() == "__INIT__":
                        _fb_cand = next(
                            (c for c in item["cands"] if str((c.get("layer") or {}).get("patch", "")).strip().upper() != "__INIT__"),
                            item["cands"][0] if item["cands"] else None,
                        )
                        if _fb_cand is not None:
                            print(f"    [PatchResolve] FALLBACK {tk}: audition yielded no scored winner; applying top vector candidate {_fb_cand['label']}", flush=True)
                            _apply_winner_to_track(item["tr"], _fb_cand["layer"], tk)
                            any_resolved = True
                cand_clips_map.clear()
        finally:
            shutil.rmtree(aud_clips, ignore_errors=True)

    if any_resolved:
        resolved_recipe_path = base_work_dir / "resolved_recipe.json"
        resolved_recipe_path.write_text(json.dumps(resolved, indent=2), encoding="utf-8")
        return resolved, resolved_recipe_path, orig_generic_keys, resolved_candidates_map
    return recipe, None, orig_generic_keys, resolved_candidates_map


AUTO_ESCALATE_MAX_CANDIDATES: int = 3


def _dry_fastgate_patch_physics_clean(fe: dict[str, Any] | None) -> bool:
    """Return True when all patch-fixable DryVST-FastGate physical checks pass
    (clicks, tuning, unison detune, unintended tremolo, local grit, HF spikes),
    leaving only MIDI-driven H1 or downstream-shapeable D2_b17."""
    if not isinstance(fe, dict):
        return False
    return bool(
        int(fe.get("d1_clicks", 0)) == 0
        and bool(fe.get("tun_ok", True))
        and bool(fe.get("det_ok", True))
        and bool(fe.get("trem_ok", True))
        and bool(fe.get("grit_ok", True))
        and float(fe.get("d2_spk", 1.0)) <= 1.85
    )


def _should_hoist_microtune_before_escalate(fe: dict[str, Any] | None) -> bool:
    """Return True when #1 failed DryVST-FastGate with clean non-tuning patch physics
    (0 clicks, no unison detune, no tremolo, no grit deficit, no HF spikes) and a
    MIDI-PB-fixable constant pitch offset (`2.5 <= |tun_ct| <= 55.0 ct`) so
    `DryVST-MicroTune` runs BEFORE `AutoEscalate` instead of wasting 3 full-song VST bounces."""
    if not isinstance(fe, dict) or bool(fe.get("passed", False)):
        return False
    return bool(
        (not bool(fe.get("tun_ok", True)))
        and int(fe.get("d1_clicks", 0)) == 0
        and bool(fe.get("det_ok", True))
        and bool(fe.get("trem_ok", True))
        and bool(fe.get("grit_ok", True))
        and float(fe.get("d2_spk", 1.0)) <= 1.85
        and 2.5 <= abs(float(fe.get("tun_ct", 0.0) or 0.0)) <= 55.0
    )


def _extract_baseline_pb_at_time(
    pbs: list[tuple[float, int]],
    t_query: float,
) -> int:
    """Exact MIDI pitch-wheel state at `t_query`: value of the last event at `pt <= t_query + 1e-4`, else 0."""
    val = 0
    for pt, pv in sorted(pbs, key=lambda z: float(z[0])):
        if float(pt) <= float(t_query) + 1e-4:
            val = int(pv)
        else:
            break
    return val


def _build_section_tuned_pitch_bends(
    pbs_orig: list[tuple[float, int]],
    best_pb_d: int,
    tile_dpb_list: list[tuple[float, float, int]],
) -> list[tuple[float, int]]:
    """Apply incremental per-16s-tile pitch-bend corrections (`tile_dpb_list`) ON TOP OF
    existing MIDI pitch-wheel state (`pbs_orig`) + any unapplied constant offset (`best_pb_d`).

    Preserves:
      1. `t=0` baseline PB from `DryVST-MicroTune-PreEsc` or `_auto_calibrate_recipe_midis`,
      2. Mid-song `section_tuning_cents` PB jumps in `pbs_orig`, and
      3. Expressive bends at `pt > 0.01`, without ever dropping or double-counting baseline PB.
    """
    pbs_sorted = sorted([(float(pt), int(pv)) for pt, pv in (pbs_orig or [])], key=lambda z: z[0])

    def _dpb_at(tq: float) -> int:
        if not tile_dpb_list:
            return 0
        for a_t, b_t, dpb_v in tile_dpb_list:
            if float(a_t) <= tq < float(b_t):
                return int(dpb_v)
        best_p = 0
        best_d = 1e9
        for a_t, b_t, dpb_v in tile_dpb_list:
            d = min(abs(tq - float(a_t)), abs(tq - float(b_t)))
            if d < best_d:
                best_d = d
                best_p = int(dpb_v)
        return best_p

    out: list[tuple[float, int]] = []
    # 1. t=0.0 anchor preserving any existing t<=0.01 PB + constant delta + tile delta
    base_0 = _extract_baseline_pb_at_time(pbs_sorted, 0.0)
    out.append((0.0, int(np.clip(base_0 + int(best_pb_d) + _dpb_at(0.0), -8192, 8191))))

    # 2. Active tile start boundaries (preserving pre-existing PB state at each boundary!)
    tile_starts: list[float] = []
    for a_t, _b_t, dpb_v in tile_dpb_list:
        a_f = float(a_t)
        if a_f > 0.01:
            base_a = _extract_baseline_pb_at_time(pbs_sorted, a_f)
            out.append((a_f, int(np.clip(base_a + int(best_pb_d) + int(dpb_v), -8192, 8191))))
            tile_starts.append(a_f)

    # 3. Preserve all pre-existing pt > 0.01 events (expressive bends / section jumps)
    for pt, pv in pbs_sorted:
        if pt > 0.01 and not any(abs(pt - ts) <= 1e-4 for ts in tile_starts):
            out.append((pt, int(np.clip(pv + int(best_pb_d) + _dpb_at(pt), -8192, 8191))))

    out.sort(key=lambda z: z[0])
    # Deduplicate identical timestamps (later event wins)
    dedup: list[tuple[float, int]] = []
    for pt, pv in out:
        if dedup and abs(pt - dedup[-1][0]) <= 1e-5:
            dedup[-1] = (pt, pv)
        else:
            dedup.append((pt, pv))
    return dedup


def _should_accept_section_tune(
    before_abs_errs: list[float],
    after_abs_errs: list[float],
    *,
    gate14_limit_ct: float = 16.0,
    sec_trem_bad: bool = False,
) -> tuple[bool, dict[str, float | int]]:
    """Per-tile non-regression acceptance guard for `DryVST-SectionTune` and `AutoSFZ-SectionTune`.

    Never allows a max-tile improvement on 1 outlier tile to excuse breaking healthy Gate-14-passing
    tiles (`<= 16 ct`) or blowing up stem median tuning (eliminating single-aggregate `max`-only masking).
    """
    if sec_trem_bad or (not before_abs_errs) or len(before_abs_errs) != len(after_abs_errs):
        return False, {
            "n_tiles": len(before_abs_errs),
            "n_regressed_g14": 0,
            "n_bad_before": 0,
            "n_bad_after": 0,
            "med_before": 0.0,
            "med_after": 0.0,
            "worst_before": max(before_abs_errs, default=0.0),
            "worst_after": max(after_abs_errs, default=0.0),
        }
    bef = [abs(float(x)) for x in before_abs_errs]
    aft = [abs(float(x)) for x in after_abs_errs]
    n_reg_g14 = sum(1 for eb, ea in zip(bef, aft) if eb <= gate14_limit_ct and ea > gate14_limit_ct)
    n_bad_bef = sum(1 for eb in bef if eb > gate14_limit_ct)
    n_bad_aft = sum(1 for ea in aft if ea > gate14_limit_ct)
    # REDUCTION_OK: axis=per_tile_guard_median | risk=outlier_masking | preserved=individual_tile_n_regressed_g14_and_max_checked_alongside
    med_bef = float(np.median(bef))
    # REDUCTION_OK: axis=per_tile_guard_median | risk=outlier_masking | preserved=individual_tile_n_regressed_g14_and_max_checked_alongside
    med_aft = float(np.median(aft))
    worst_bef = max(bef)
    worst_aft = max(aft)
    strictly_better = (n_bad_aft < n_bad_bef) or (worst_aft < worst_bef - 2.0 and med_aft <= med_bef + 1.5)
    ok = (
        n_reg_g14 == 0
        and n_bad_aft <= n_bad_bef
        and med_aft <= max(med_bef + 2.5, 8.0)
        and strictly_better
    )
    return bool(ok), {
        "n_tiles": len(bef),
        "n_regressed_g14": int(n_reg_g14),
        "n_bad_before": int(n_bad_bef),
        "n_bad_after": int(n_bad_aft),
        "med_before": round(med_bef, 2),
        "med_after": round(med_aft, 2),
        "worst_before": round(worst_bef, 2),
        "worst_after": round(worst_aft, 2),
    }


def _should_stop_auto_escalate_early(
    cur_fe: dict[str, Any],
    bk_fe: dict[str, Any],
    *,
    is_created_wt: bool,
    adopted_this_step: bool,
) -> tuple[bool, str]:
    """Decide whether continuing to bounce more full-song AutoEscalate dry VST presets
    has zero physical value and should proceed straight into sound shaping:
      1. MIDI-bound H1 short-circuit: `#1` already has clean patch physics (no clicks,
         tuning/detune/tremolo/grit/HF-spike clean) and failed only on H1 / shapeable B17,
         AND the `#2` backup ALSO has clean clicks/tuning/detune yet STILL fails H1 on the
         identical MIDI -> swapping more dry VSTs cannot cure MIDI-driven H1 failures.
      2. Clean physics-wavetable lock: `created_surge_wt` was just adopted AND has clean
         patch physics (failing only H1 / shapeable B17) -> go straight to shaping.
    """
    bk_clean_core = bool(
        int(bk_fe.get("d1_clicks", 0)) == 0
        and bool(bk_fe.get("tun_ok", True))
        and bool(bk_fe.get("det_ok", True))
    )
    if (
        _dry_fastgate_patch_physics_clean(cur_fe)
        and (not bool(cur_fe.get("h1_pass", True)))
        and bk_clean_core
        and (not bool(bk_fe.get("h1_pass", True)))
    ):
        return True, "MIDI_BOUND_H1_BOTH_CLEAN_PATCHES_FAIL_H1"
    if (
        adopted_this_step
        and is_created_wt
        and _dry_fastgate_patch_physics_clean(bk_fe)
        and (not bool(bk_fe.get("h1_pass", True)))
    ):
        return True, "CREATED_WT_ADOPTED_PATCH_CLEAN"
    return False, ""


def _should_adopt_auto_escalate_candidate(
    cur_fe: dict[str, Any],
    best_fe: dict[str, Any],
    bk_fe: dict[str, Any],
    *,
    is_created_wt: bool,
) -> tuple[bool, bool]:
    """Principled non-regression & adoption rule for AutoEscalate dry-VST backups.

    Returns `(adopt, break_loop)`:
      - Hard non-regression guards: NEVER downgrade `H1 PASS->FAIL`, `Det PASS->FAIL`,
        `Tun PASS->FAIL`, or `D1==0 -> D1>0`.
      - Full `bk_fe["passed"]`: adopt (keeping non-WT timbre guard unless incumbent had
        catastrophic tuning `|tun_ct| > 55 ct` where incumbent's own CQT84 is pitch-invalid).
      - Still-failing `created_surge_wt`: adopt when strictly lower penalty (`-5.0`) AND
        either preserves raw dry timbre OR delivers a decisive clean physical improvement
        (`pen < best_pen - 40.0`, `D1==0`, `Tun=OK`, `Det=OK`, AND cuts `h1_wrong` by `>= 5`
        or flips `d2_b17_ok` `FAIL->PASS`, e.g. Fix B Source-Filter WT on `09_other_lead_hook`!).
      - Still-failing non-WT backup: adopt only on genuine major musical/tuning rescue
        (`D1==0`, `Det=OK`, `pen < best_pen - 5.0`), never minor least-bad preset jitter:
          (a) Flips `H1 FAIL->PASS` with `Tun=OK` (or PB-microtunable `|tun_ct| <= 50 ct`
              rescuing a broken `|tun_ct| > 55 ct` incumbent) while preserving timbre, OR
          (b) Fixes catastrophic tuning (`not best_tun_ok` with `tun_w16 > 55 ct` -> `Tun=OK`)
              while cutting penalty `>= 40%` and not adding `> 2` wrong tones.
    """
    if bool(best_fe.get("h1_pass", False)) and (not bool(bk_fe.get("h1_pass", False))):
        return False, False
    if bool(best_fe.get("det_ok", True)) and (not bool(bk_fe.get("det_ok", True))):
        return False, False
    if bool(best_fe.get("tun_ok", True)) and (not bool(bk_fe.get("tun_ok", True))):
        return False, False
    if int(best_fe.get("d1_clicks", 0)) == 0 and int(bk_fe.get("d1_clicks", 0)) > 0:
        return False, False

    cur_tun_broken = abs(float(cur_fe.get("tun_ct", 0.0) or 0.0)) > 55.0 or float(cur_fe.get("tun_w16", 0.0) or 0.0) > 55.0
    cur_pen = float(cur_fe.get("penalty", 1e9))
    bk_pen = float(bk_fe.get("penalty", 1e9))
    if bool(bk_fe.get("passed", False)):
        # Contract 100 (Bug B): When incumbent failed H1 and backup achieves a FULL Dry-VST FastGate PASS
        # with decisive penalty reduction (`<= 0.65 * cur_pen`, e.g. sub-bass `f95=108 Hz` patch rescuing
        # `H1 FAIL -> PASS` with `pen 247.9 -> 87.7`), relax raw dry `cqt84` tolerance from `-0.045` to `-0.12`
        # (and `env_r` from `-0.07` to `-0.10`), while still blocking wild wrong-octave/timbre swaps and
        # keeping strict `-0.045 / -0.07` whenever incumbent already passed H1.
        _h1_pass_rescue = (not bool(cur_fe.get("h1_pass", False))) and (bk_pen <= 0.65 * cur_pen)
        _cqt_tol_pass = 0.12 if _h1_pass_rescue else 0.045
        _env_tol_pass = 0.10 if _h1_pass_rescue else 0.07
        if (not is_created_wt) and (not cur_tun_broken) and (
            float(bk_fe.get("cqt84", 1.0)) < float(cur_fe.get("cqt84", 0.0)) - _cqt_tol_pass
            or float(bk_fe.get("env_r", 1.0)) < float(cur_fe.get("env_r", 0.0)) - _env_tol_pass
        ):
            return False, False
        return True, True

    best_pen = float(best_fe.get("penalty", 1e9))
    if bk_pen >= best_pen - 5.0:
        return False, False

    bk_d1_ok = int(bk_fe.get("d1_clicks", 0)) == 0
    bk_det_ok = bool(bk_fe.get("det_ok", True))
    bk_tun_ok = bool(bk_fe.get("tun_ok", True))
    timbre_ok = bool(
        cur_tun_broken
        or (
            float(bk_fe.get("cqt84", 1.0)) >= float(cur_fe.get("cqt84", 0.0)) - 0.025
            and float(bk_fe.get("env_r", 1.0)) >= float(cur_fe.get("env_r", 0.0)) - 0.045
        )
    )
    if is_created_wt:
        decisive_wt_gain = bool(
            bk_pen < best_pen - 40.0
            and bk_d1_ok
            and bk_tun_ok
            and bk_det_ok
            and (
                int(bk_fe.get("h1_wrong", 0)) <= int(cur_fe.get("h1_wrong", 0)) - 5
                or ((not bool(cur_fe.get("d2_b17_ok", True))) and bool(bk_fe.get("d2_b17_ok", True)))
            )
        )
        return bool(timbre_ok or decisive_wt_gain), False

    if not (bk_d1_ok and bk_det_ok):
        return False, False

    best_tun_broken = (not bool(best_fe.get("tun_ok", True))) and (
        abs(float(best_fe.get("tun_ct", 0.0) or 0.0)) > 55.0 or float(best_fe.get("tun_w16", 0.0) or 0.0) > 55.0
    )
    bk_tun_microtunable = bk_tun_ok or (best_tun_broken and abs(float(bk_fe.get("tun_ct", 0.0) or 0.0)) <= 50.0)
    flips_h1 = bool((not bool(best_fe.get("h1_pass", False))) and bool(bk_fe.get("h1_pass", False)) and bk_tun_microtunable)
    fixes_catastrophic_tun = bool(
        best_tun_broken
        and bk_tun_ok
        and bk_pen <= 0.60 * best_pen
        and int(bk_fe.get("h1_wrong", 0)) <= int(best_fe.get("h1_wrong", 0)) + 2
    )
    return bool((flips_h1 and timbre_ok) or fixes_catastrophic_tun), False


def _bounce_recipe_via_live_rust_host(
    live_host: str,
    song_slug: str,
    recipe: dict[str, Any],
    handoff: Path,
    stems_out_dir: Path,
    n_samples: int,
    only_stems: set[str] | None = None,
    fx_measured_by_stem: dict[str, Any] | None = None,
    recipe_path_override: Path | None = None,
    stage_snapshots_out: dict[str, dict[str, np.ndarray]] | None = None,
    fx_budget_out: dict[str, list[dict[str, Any]]] | None = None,
    executor: Any | None = None,
    work_dir: Path | None = None,
    calibrated_midi_map: dict[str, Path] | None = None,
    orig_mix_mono: np.ndarray | None = None,
    stop_on_reject: bool = False,
    hybrid_step3_out: dict[str, Any] | None = None,
    pre_tune_cents: float = 0.0,
    pre_tune_cents_by_stem: dict[str, float] | None = None,
    b4_model_variant: str = "b4_frozen",
    b4_decode_mode: str = "v6_default",
    lock_patches: bool = False,
    step3_retrieval_reports: dict[str, Any] | None = None,
    neutral_sfz_h1_out: dict[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[dict[str, Any]]]:
    """
    Canonical bit-identical stem bounce directly from the running Rust VST3/SFZ host (`stem-desk-host`).
    Phase 1: Content-addressed Dry-VST bounce cache + Tier-4 auto synth automation + lazy Rust VST3/SFZ bounce.
    Phase 2: 01_kick post-FX first (dependency for bass kick_sub_carve & kick_sidechain tracks).
    Phase 3: Parallel per-stem Python post-FX via `live_post_fx_workers` (`ddsp_v2` 4-stage GPU channel strip).
    Phase 4: Deterministic reassembly strictly in original recipe order.
    """
    from concurrent.futures import wait as _wait_pfx, FIRST_COMPLETED as _FC_PFX
    import live_post_fx_workers as _lpfx

    _caller_recipe = recipe
    dur_s = n_samples / float(RATE)
    channel_strip_mode = str(recipe.get("channel_strip_mode", "ddsp_v2"))
    base_work_dir = work_dir if work_dir is not None else stems_out_dir.parent
    dry_cache_dir = base_work_dir / "dry_vst_cache"
    dry_cache_dir.mkdir(parents=True, exist_ok=True)

    # Stage A-0: Automatically resolve generic blank `__INIT__` synth tracks via our 4,538-patch
    # vectorized embedding index (`data/patch_embeddings_v2.npz`) + GPU MERT-v1-95M perceptual scoring
    # + Arbitrary-N Greedy Residual Multi-Layer VST Stacking + live batched Rust VST3 audition!
    recipe, _resolved_rec_p, _orig_generic_keys, _resolved_cands_map = _resolve_generic_synth_tracks_via_vector_and_neural(
        live_host=live_host,
        song_slug=song_slug,
        recipe=recipe,
        handoff=handoff,
        stems_out_dir=stems_out_dir,
        base_work_dir=base_work_dir,
        n_samples=n_samples,
        only_stems=only_stems,
        calibrated_midi_map=calibrated_midi_map,
        orig_mix_mono=orig_mix_mono,
        stop_on_reject=stop_on_reject,
        lock_patches=lock_patches,
        step3_retrieval_reports=step3_retrieval_reports,
    )
    if _resolved_rec_p is not None and _resolved_rec_p.is_file():
        recipe_path_override = _resolved_rec_p
        # Sync resolved multi-layer tracks back into caller's `recipe` so `songs/recipes/<song>.json`
        # NEVER persists placeholder `__INIT__` tracks!
        _caller_recipe["tracks"] = copy.deepcopy(recipe.get("tracks", []))

    # Preventive STEAM/VST3 heap hygiene: if Stage A-0 (`PatchResolve`) auditioned VST3 candidates
    # or Step 3 ran on a dedicated local render host (`:8767`), cleanly recycle the daemon once
    # BEFORE full-song bouncing (~0.8s, resets ~5 GB accumulated Keyscape/Trilian heap -> <60 MB!).
    if _resolved_cands_map or _orig_generic_keys or (hybrid_step3_out is not None):
        _recycle_local_rust_host(
            live_host,
            reason=f"post-PatchResolve VST3 heap reset before '{song_slug}'",
            allow_interactive_port=False,
        )

    _rust_loaded = False

    def _ensure_rust_song_loaded() -> None:
        nonlocal _rust_loaded
        if _rust_loaded:
            return
        print(f"Loading '{song_slug}' into live Rust VST3/SFZ host ({live_host}) for bit-identical bounce...", flush=True)
        # Filter out Python-rendered melodic `sfz` & OS-isolated `kontakt` layers from the recipe sent to Rust VST3 host
        # (prevents NI Kontakt 8 `DoVMUnLock` reload deadlock inside long-lived `stem-desk-host.exe` and supports `vel_range`!)
        _rust_rec_src = copy.deepcopy(recipe)
        _rust_tracks_clean: list[dict[str, Any]] = []
        for _rt in _rust_rec_src.get("tracks", []):
            _non_sfz = [
                _ly for _ly in (_rt.get("layers") or [])
                if str(_ly.get("engine", "")).lower() not in ("sfz", "kontakt")
            ]
            if _non_sfz:
                _rt_c = copy.deepcopy(_rt)
                _rt_c["layers"] = _non_sfz
                _rust_tracks_clean.append(_rt_c)
        _rust_rec_src["tracks"] = _rust_tracks_clean
        _rust_only_rec_p = base_work_dir / f"{song_slug}_rust_vst3_live_recipe.json"
        _rust_only_rec_p.write_text(json.dumps(_rust_rec_src, indent=2), encoding="utf-8")
        load_payload: dict[str, Any] = {
            "slug": song_slug,
            "sync": True,
            "force": True,
            "handoff_dir": str(handoff.resolve()),
            "out_dir": str(stems_out_dir.parent.resolve()),
            "recipe_path": str(_rust_only_rec_p.resolve()),
        }
        res_load: dict[str, Any] = {}
        for _ld_try in range(3):
            try:
                res_load = _http_post_json(
                    f"{live_host}/api/native/load_song",
                    load_payload,
                    timeout=150.0,
                )
                break
            except Exception as _ld_exc:
                if _ld_try < 2 and _is_host_disconnect_exc(_ld_exc):
                    print(
                        f"  [LiveRust-Recover] load_song '{song_slug}' hit host disconnect ({_ld_exc}); "
                        f"respawning clean host ({_ld_try + 1}/2)...",
                        flush=True,
                    )
                    if _recycle_local_rust_host(
                        live_host,
                        reason=f"load_song disconnect on '{song_slug}'",
                        allow_interactive_port=True,
                    ):
                        continue
                raise
        print(f"  [LiveRust] load_song -> {res_load}", flush=True)
        try:
            _http_post_json(f"{live_host}/api/native/stop", {}, timeout=5.0)
        except Exception:
            pass
        # Push any non-destructive calibrated MIDIs to live Rust tracks (so even Rust's internal
        # kick_sidechain uses calibrated kick notes, per-piece drum MIDIs stay strictly isolated,
        # and live Stem Desk playback stays in sync!)
        if calibrated_midi_map:
            _dr_cfg_ml = recipe.get("drums") or {}
            _dr_tracks_ml = _dr_cfg_ml.get("tracks") or {}
            for _dk_ml, _dcfg_ml in _dr_tracks_ml.items():
                _dk_ml_p = _resolve_drum_piece_midi_path(
                    str(_dk_ml), _dcfg_ml if isinstance(_dcfg_ml, dict) else None, _dr_cfg_ml, handoff, calibrated_midi_map,
                )
                if _dk_ml_p is None or (not _dk_ml_p.is_file()):
                    continue
                try:
                    _http_post_json(
                        f"{live_host}/api/native/midi_live/{_dk_ml}",
                        {"midi_path": str(_dk_ml_p.resolve())},
                        timeout=20.0,
                    )
                except Exception as _ml_exc:
                    print(f"  [LiveRust-MidiLive] WARN {_dk_ml}: {_ml_exc}", flush=True)
            for _tk_ml, _cp_ml in calibrated_midi_map.items():
                if _tk_ml == "__drums__" or (_tk_ml in _dr_tracks_ml) or (not _cp_ml.is_file()):
                    continue
                try:
                    _http_post_json(
                        f"{live_host}/api/native/midi_live/{_tk_ml}",
                        {"midi_path": str(_cp_ml.resolve())},
                        timeout=20.0,
                    )
                except Exception as _ml_exc:
                    print(f"  [LiveRust-MidiLive] WARN {_tk_ml}: {_ml_exc}", flush=True)
        _rust_loaded = True

    def _rust_render_clip_resilient(
        rc_payload: dict[str, Any],
        *,
        timeout: float = 360.0,
        vst_live_tk: str | None = None,
        vst_live_pl: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Render a full-song clip via the live Rust host with automatic clean-host recovery on native VST3 crashes."""
        nonlocal _rust_loaded
        _tk_lbl = str(rc_payload.get("track_key") or "track")
        for _rc_try in range(3):
            try:
                _ensure_rust_song_loaded()
                if vst_live_tk and vst_live_pl:
                    _http_post_json(
                        f"{live_host}/api/native/vst_live/{vst_live_tk}",
                        vst_live_pl,
                        timeout=20.0,
                    )
                return _http_post_json(
                    f"{live_host}/api/native/render_clip",
                    rc_payload,
                    timeout=timeout,
                )
            except Exception as _rc_exc:
                if _rc_try < 2 and _is_host_disconnect_exc(_rc_exc):
                    print(
                        f"  [LiveRust-Recover] {_tk_lbl} hit native VST3 host disconnect ({_rc_exc}); "
                        f"respawning clean host & retrying ({_rc_try + 1}/2)...",
                        flush=True,
                    )
                    _rust_loaded = False
                    if _recycle_local_rust_host(
                        live_host,
                        reason=f"render_clip disconnect on {_tk_lbl}",
                        allow_interactive_port=True,
                    ):
                        continue
                raise
        raise RuntimeError(f"Unreachable resilient render_clip exit for {_tk_lbl}")

    ipc_dir = base_work_dir / "_pfx_ipc"
    if ipc_dir.exists():
        shutil.rmtree(ipc_dir, ignore_errors=True)
    ipc_dir.mkdir(parents=True, exist_ok=True)

    stems_rendered: dict[str, np.ndarray] = {}
    stems_ref: dict[str, np.ndarray] = {}
    render_meta: list[dict[str, Any]] = []
    want_snaps = stage_snapshots_out is not None

    drum_cfg = recipe.get("drums") or {}
    drum_tracks = drum_cfg.get("tracks") or {}
    drum_midi_rel = drum_cfg.get("midi")
    _cal_drum_mid_p = (calibrated_midi_map or {}).get("__drums__")
    drum_midi_path = (
        _cal_drum_mid_p
        if (_cal_drum_mid_p is not None and _cal_drum_mid_p.is_file())
        else ((handoff / drum_midi_rel) if drum_midi_rel else None)
    )
    drum_render_info: dict[str, dict[str, Any]] = {}
    drum_tasks: dict[str, dict[str, Any]] = {}
    melodic_render_info: dict[str, dict[str, Any]] = {}
    melodic_tasks: dict[str, dict[str, Any]] = {}

    # --- PHASE 1A: CONTENT-ADDRESSED CACHE + SEQUENTIAL RUST DRUM BOUNCE ---
    for dk, dcfg in drum_tracks.items():
        out_w = stems_out_dir / f"{dk}.wav"
        is_frozen = bool(only_stems) and (dk not in only_stems) and out_w.is_file()
        _dref_rel = dcfg.get("ref_wet") or (drum_cfg.get("pieces") or {}).get(dk, {}).get("ref_wet") or f"stems_wet/{dk}.wav"
        ref_p = handoff / _dref_rel
        if not ref_p.exists():
            ref_p = handoff / "stems_wet" / f"{dk}.wav"
        if ref_p.exists():
            ref_a = fx.load_44k(ref_p)[:n_samples].astype(np.float32)
            if len(ref_a) < n_samples:
                ref_a = np.vstack([ref_a, np.zeros((n_samples - len(ref_a), 2), dtype=np.float32)])
            stems_ref[dk] = ref_a
        if is_frozen:
            arr = fx.load_44k(out_w).astype(np.float32)
            if len(arr) < n_samples:
                arr = np.vstack([arr, np.zeros((n_samples - len(arr), 2), dtype=np.float32)])
            arr = arr[:n_samples]
            stems_rendered[dk] = arr
            rr = {"render_ms": 0.0, "rms_db": float(20.0 * np.log10(np.sqrt(np.mean(arr ** 2)) + 1e-12))}
            drum_render_info[dk] = {"rr": rr, "frozen": True}
        else:
            _d_key_obj = {
                "v": 2,
                "kind": "drum_rust_dry",
                "dk": dk,
                "engine": dcfg.get("engine", drum_cfg.get("mode", "sfz")),
                "sfz": dcfg.get("sfz", drum_cfg.get("sfz")),
                "patch": dcfg.get("patch"),
                "kit": dcfg.get("kit", drum_cfg.get("kit")),
                "pitch_st": dcfg.get("pitch_st", 0.0),
                "tuning_cents": dcfg.get("tuning_cents", 0.0),
                "hpf_hz": dcfg.get("hpf_hz"),
                "lpf_hz": dcfg.get("lpf_hz"),
                "bell1": [dcfg.get("bell1_hz"), dcfg.get("bell1_db"), dcfg.get("bell1_q")],
                "bell2": [dcfg.get("bell2_hz"), dcfg.get("bell2_db"), dcfg.get("bell2_q")],
                "match_eq": dcfg.get("match_eq"),
                "hold_ms": dcfg.get("hold_ms", 0.0),
                "decay_ms": dcfg.get("decay_ms", 0.0),
                "open_decay_ms": dcfg.get("open_decay_ms", 0.0),
                "vel_exp": dcfg.get("vel_exp", 1.05),
                "width": dcfg.get("width"),
                "room_wet": dcfg.get("room_wet", 0.0),
                "room_rt60_s": dcfg.get("room_rt60_s", 0.0),
                "gain_mult": dcfg.get("gain_mult", 1.0),
                "clip_ceil": dcfg.get("clip_ceil", 0.0),
                "crest_match": dcfg.get("crest_match"),
                "mono_out": dcfg.get("mono_out"),
                "n_samples": n_samples,
            }
            _dk_mid_p = _resolve_drum_piece_midi_path(
                str(dk), dcfg if isinstance(dcfg, dict) else None, drum_cfg, handoff, calibrated_midi_map,
            )
            _d_sha16 = _dry_cache_sha16(_d_key_obj, _dk_mid_p)
            _d_cache_wav = dry_cache_dir / f"{dk}_{_d_sha16}.wav"
            _d_hit = False
            if _d_cache_wav.is_file():
                try:
                    _ci = sf.info(_d_cache_wav)
                    if _ci.frames >= n_samples and _ci.samplerate == RATE:
                        _d_hit = True
                except Exception:
                    _d_hit = False
            if _d_hit:
                dry_w = _d_cache_wav
                rr = {"render_ms": 0.0, "cache_hit": True}
                print(f"  [DryCache-HIT] {dk:26s} | reused {_d_cache_wav.name}", flush=True)
            else:
                dry_w = ipc_dir / f"{dk}_dry.wav"
                _rc_d_pl: dict[str, Any] = {"track_key": dk, "t_start": 0.0, "t_end": dur_s, "out_wav": str(dry_w)}
                if _dk_mid_p is not None and _dk_mid_p.is_file():
                    _rc_d_pl["midi_path"] = str(_dk_mid_p.resolve())
                rr = _rust_render_clip_resilient(_rc_d_pl, timeout=360.0)
                try:
                    if dry_w.is_file() and sf.info(dry_w).frames >= n_samples:
                        _tmp_dc = _d_cache_wav.with_suffix(".wav.tmp")
                        shutil.copy2(dry_w, _tmp_dc)
                        _tmp_dc.replace(_d_cache_wav)
                except Exception:
                    pass
            drum_render_info[dk] = {"rr": rr, "frozen": False}
            drum_tasks[dk] = {
                "dk": dk,
                "dcfg": dcfg,
                "drum_midi_rel": str(_dk_mid_p.resolve()) if (_dk_mid_p is not None and _dk_mid_p.is_file()) else drum_midi_rel,
                "handoff_str": str(handoff),
                "dry_wav_str": str(dry_w),
                "ref_p_str": str(ref_p) if ref_p.exists() else None,
                "n_samples": n_samples,
                "ipc_dir_str": str(ipc_dir),
                "want_snaps": want_snaps,
                "channel_strip_mode": channel_strip_mode,
                "fx_measured": (fx_measured_by_stem or {}).get(dk),
            }

    # --- PHASE 1B: TIER-4 AUTO-FILTER + DRY CACHE + SEQUENTIAL RUST + MELODIC SFZ BOUNCE ---
    bed_set = set(recipe.get("bed_bus_stems", []))
    for tr in recipe.get("tracks", []):
        tk = tr["key"]
        _tk_pre_tune_ct = float((pre_tune_cents_by_stem or {}).get(tk, pre_tune_cents))
        out_w = stems_out_dir / f"{tk}.wav"
        is_frozen_t = bool(only_stems) and (tk not in only_stems) and out_w.is_file()
        ref_rel = tr.get("ref_wet") or f"stems_wet/{tk}.wav"
        ref_arr = None
        if ref_rel and (handoff / ref_rel).exists():
            ref_arr = fx.load_44k(handoff / ref_rel)[:n_samples].astype(np.float32)
            if len(ref_arr) < n_samples:
                ref_arr = np.vstack([ref_arr, np.zeros((n_samples - len(ref_arr), 2), dtype=np.float32)])
            stems_ref[tk] = ref_arr
        if is_frozen_t:
            arr = fx.load_44k(out_w).astype(np.float32)
            if len(arr) < n_samples:
                arr = np.vstack([arr, np.zeros((n_samples - len(arr), 2), dtype=np.float32)])
            arr = arr[:n_samples]
            stems_rendered[tk] = arr
            melodic_render_info[tk] = {"tr": tr, "rr": {"render_ms": 0.0}, "frozen": True, "out_w": out_w}
            continue
        layers_tr = tr.get("layers") or []
        sfz_layers = [l for l in layers_tr if str(l.get("engine", "")).lower() == "sfz"] + list(tr.get("sfz_layers") or [])
        kontakt_layers = [l for l in layers_tr if str(l.get("engine", "")).lower() == "kontakt"]
        non_sfz_layers = [l for l in layers_tr if str(l.get("engine", "")).lower() not in ("sfz", "kontakt")]
        rr: dict[str, Any] = {"render_ms": 0.0}
        _dry_fe_last: dict[str, Any] | None = None
        _prune_stats_last: dict[str, Any] = {}
        _autosfz_adopted = False
        _cal_mel_mid_p = (calibrated_midi_map or {}).get(tk)
        _mel_mid_p = (
            _cal_mel_mid_p
            if (_cal_mel_mid_p is not None and _cal_mel_mid_p.is_file())
            else ((handoff / tr["midi"]) if tr.get("midi") else None)
        )
        if non_sfz_layers:
            # Stage A — 1. Real VST3 / Neural Inverse-Synth patch already resolved in Stage A-0 (ZERO handwritten knob formulas!)
            _lyr0 = non_sfz_layers[0]
            _lyr0_eff = dict(_lyr0)

            # Stage A — 2. General Song-Agnostic Bidirectional Tier-4 Time-Varying Synth Filter & Noise Automation:
            # Only runs on unresolved `__INIT__` Surge layers that don't already have neural `param_automation`
            # (never clobbers real factory `.fxp` patches or neural inverse-synth automation!).
            auto_t4_curves: dict[str, list[list[float]]] = {}
            _auto_t4_en = bool(_lyr0.get("auto_tier4_filter", tr.get("auto_tier4_filter", True)))
            if (
                _auto_t4_en
                and ref_arr is not None
                and ("bass" not in tk.lower())
                and str(_lyr0.get("engine", "")).lower() == "surge"
                and str(_lyr0.get("patch", "")).strip().upper() == "__INIT__"
                and (not _lyr0.get("param_automation"))
            ):
                try:
                    auto_t4_curves = _build_auto_tier4_synth_automation(tk, _lyr0_eff, ref_arr, dur_s, sr=RATE)
                    if auto_t4_curves:
                        _rng_t4 = ", ".join(
                            f"{ck}=[{min(pt[1] for pt in cv):.2f}..{max(pt[1] for pt in cv):.2f}]"
                            for ck, cv in auto_t4_curves.items()
                        )
                        print(
                            f"    [AutoT4-Synth] {tk}: emitted Tier-4 curves {list(auto_t4_curves.keys())} (range {_rng_t4})",
                            flush=True,
                        )
                except Exception as _t4_exc:
                    print(f"    [AutoT4-Synth] WARN {tk}: {_t4_exc}", flush=True)
                    auto_t4_curves = {}

            _m_layers_sig = []
            for _li, _ly in enumerate(non_sfz_layers):
                _eff_po = _ly.get("param_overrides")
                _eff_pa = auto_t4_curves if (_li == 0 and auto_t4_curves) else _ly.get("param_automation")
                _p_ly_str = str(_ly.get("patch") or "").strip()
                _p_ly_sha = ""
                if _p_ly_str and _p_ly_str.upper() != "__INIT__":
                    _p_ly_fp = Path(_p_ly_str)
                    if _p_ly_fp.is_file():
                        try:
                            import hashlib as _hl_ply
                            _p_ly_sha = _hl_ply.sha256(_p_ly_fp.read_bytes()).hexdigest()[:12]
                        except Exception:
                            _p_ly_sha = ""
                _m_layers_sig.append({
                    "engine": str(_ly.get("engine", "")).lower(),
                    "db": _ly.get("db"),
                    "patch": _ly.get("patch"),
                    "patch_sha": _p_ly_sha,
                    "state": _ly.get("state") or _ly.get("state_path"),
                    "plugin": _ly.get("plugin") or _ly.get("plugin_name"),
                    "transpose_st": _ly.get("transpose_st", 0),
                    "tuning_cents": _ly.get("tuning_cents", 0.0),
                    "pb_range": _ly.get("pb_range", 2.0),
                    "gain": _ly.get("gain", 1.0),
                    "hpf_hz": _ly.get("hpf_hz"),
                    "lpf_hz": _ly.get("lpf_hz"),
                    "t_start_s": _ly.get("t_start_s"),
                    "t_end_s": _ly.get("t_end_s"),
                    "param_overrides": _eff_po,
                    "param_automation": _eff_pa,
                    "cc_automation": _ly.get("cc_automation"),
                })
            _pfx_sig = tr.get("post_fx") or {}
            _m_key_obj = {
                "v": 3,
                "kind": "melodic_rust_dry",
                "tk": tk,
                "layers": _m_layers_sig,
                "rust_room_wet": _pfx_sig.get("room_wet", 0.0),
                "rust_room_rt60_s": _pfx_sig.get("room_rt60_s", 0.0),
                "rust_hpf_hz": _pfx_sig.get("hpf_hz"),
                "rust_lpf_hz": _pfx_sig.get("lpf_hz"),
                "n_samples": n_samples,
            }
            _m_sha16 = _dry_cache_sha16(_m_key_obj, _mel_mid_p)
            _m_cache_wav = dry_cache_dir / f"{tk}_{_m_sha16}.wav"
            _m_hit = False
            if _m_cache_wav.is_file():
                try:
                    _ci_m = sf.info(_m_cache_wav)
                    if _ci_m.frames >= n_samples and _ci_m.samplerate == RATE:
                        _m_hit = True
                except Exception:
                    _m_hit = False

            if _m_hit:
                _t_hit0 = time.time()
                arr = fx.load_44k(_m_cache_wav)[:n_samples]
                if len(arr) < n_samples:
                    arr = np.vstack([arr, np.zeros((n_samples - len(arr), 2))])
                rr = {"render_ms": 0.0, "cache_hit": True}
                print(
                    f"  [DryCache-HIT] {tk:26s} | reused {_m_cache_wav.name} ({(time.time() - _t_hit0) * 1000:.0f}ms)",
                    flush=True,
                )
            else:
                _vst_live_pl: dict[str, Any] = {}
                if auto_t4_curves:
                    _vst_live_pl["param_automation"] = auto_t4_curves
                dry_mw = ipc_dir / f"{tk}_dry.wav"
                _rc_m_pl: dict[str, Any] = {"track_key": tk, "t_start": 0.0, "t_end": dur_s, "out_wav": str(dry_mw)}
                if _cal_mel_mid_p is not None and _cal_mel_mid_p.is_file():
                    _rc_m_pl["midi_path"] = str(_cal_mel_mid_p.resolve())
                rr = _rust_render_clip_resilient(
                    _rc_m_pl,
                    timeout=360.0,
                    vst_live_tk=(tk if _vst_live_pl else None),
                    vst_live_pl=(_vst_live_pl if _vst_live_pl else None),
                )
                arr = fx.load_44k(dry_mw)
                if len(arr) < n_samples:
                    arr = np.vstack([arr, np.zeros((n_samples - len(arr), 2))])
                arr = arr[:n_samples]
                try:
                    if dry_mw.is_file() and sf.info(dry_mw).frames >= n_samples:
                        _tmp_mc = _m_cache_wav.with_suffix(".wav.tmp")
                        shutil.copy2(dry_mw, _tmp_mc)
                        _tmp_mc.replace(_m_cache_wav)
                except Exception:
                    pass
        else:
            arr = np.zeros((n_samples, 2), dtype=np.float64)

        # Shared constant-offset `DryVST-MicroTune` helper (used BOTH pre-escalation when `#1` has clean
        # non-tuning physics + constant PB-fixable pitch offset, AND post-escalation if a new patch is adopted).
        _pre_esc_microtuned_l0_sig: tuple[str, str] | None = None
        _pre_esc_ct_per_pb_cal: float | None = None

        def _contiguous_16s_bounds_mt(_n_samp: int) -> list[tuple[int, int]]:
            _ts = max(int(round(6.0 * RATE)), int(round(16.0 * RATE)))
            _tail_min = int(round(6.0 * RATE))
            _b: list[tuple[int, int]] = []
            _p = 0
            while _p < _n_samp:
                _e = min(_n_samp, _p + _ts)
                if _n_samp - _e < _tail_min and _e < _n_samp:
                    _e = _n_samp
                _b.append((_p, _e))
                _p = _e
            return _b

        def _run_constant_microtune_pb_pass(_tag_pfx: str = "") -> tuple[bool, float | None]:
            nonlocal arr, _mel_mid_p, _rust_loaded
            if (
                not non_sfz_layers
                or ref_arr is None
                or _mel_mid_p is None
                or not _mel_mid_p.is_file()
            ):
                return False, None
            # REDUCTION_OK: axis=samples+channels | risk=energy_only_silence_check | preserved=arr_untouched
            if float(np.sqrt(np.mean(arr ** 2) + 1e-18)) <= 1e-6:
                return False, None
            # REDUCTION_OK: axis=stereo_to_mono_tuning_projection | risk=anti_phase_cancel | preserved=stereo_arr_untouched_and_unwrapped_cents_preserved
            _ref_tm_h = (0.5 * (ref_arr[:n_samples, 0] + ref_arr[:n_samples, 1])).astype(np.float32)
            _rnd_tm_h = (0.5 * (arr[:n_samples, 0] + arr[:n_samples, 1])).astype(np.float32)
            _, _, _flo_h, _fhi_h = adp.infer_acoustic_pitch_band(_ref_tm_h, RATE)
            _t_dry_ct_h, _t_dry_r_h = adp.measure_unwrapped_tuning_cents(
                _ref_tm_h, _rnd_tm_h, RATE, f_lo=_flo_h, f_hi=_fhi_h, max_cents=50.0,
            )
            _t_target_ct_h = _t_dry_ct_h if _t_dry_r_h >= 0.36 else 0.0
            _t16_h = _contiguous_16s_bounds_mt(n_samples)
            if abs(_t_target_ct_h) < 3.5:
                _t_tiles_h: list[tuple[float, float]] = []
                for _s0_t, _s1_t in _t16_h:
                    _rs_t = _ref_tm_h[_s0_t:_s1_t]
                    _ds_t = _rnd_tm_h[_s0_t:_s1_t]
                    # REDUCTION_OK: axis=tile_rms_activity_gate | risk=none_activity_gate | preserved=per_16s_tile_cents_evaluated_individually
                    _er_t = float(np.sqrt(np.mean(_rs_t ** 2) + 1e-18))
                    # REDUCTION_OK: axis=tile_rms_activity_gate | risk=none_activity_gate | preserved=per_16s_tile_cents_evaluated_individually
                    _ed_t = float(np.sqrt(np.mean(_ds_t ** 2) + 1e-18))
                    if max(_er_t, _ed_t) >= 0.0008 and min(_er_t, _ed_t) >= 3e-4:
                        _tc_t, _tr_t = adp.measure_unwrapped_tuning_cents(
                            _rs_t, _ds_t, RATE, f_lo=_flo_h, f_hi=_fhi_h, max_cents=50.0,
                        )
                        if _tr_t >= 0.38:
                            _t_tiles_h.append((_tc_t, _er_t))
                if _t_tiles_h:
                    _ct_vals_h = np.array([z[0] for z in _t_tiles_h], dtype=np.float64)
                    # REDUCTION_OK: axis=constant_global_pb_estimate | risk=drift_across_tiles | preserved=stage_a2d_per_section_drift_tracking_runs_separately
                    _med_t_ct_h = float(np.median(_ct_vals_h))
                    # REDUCTION_OK: axis=sign_agreement_fraction | risk=none_consistency_gate | preserved=individual_tile_signs_checked
                    if abs(_med_t_ct_h) >= 4.0 and float(np.mean(np.sign(_ct_vals_h) == np.sign(_med_t_ct_h))) >= 0.60:
                        _t_target_ct_h = _med_t_ct_h
                        _t_dry_r_h = max(_t_dry_r_h, 0.45)
            if not (_t_dry_r_h >= 0.36 and 2.5 <= abs(_t_target_ct_h) <= 55.0):
                return False, None

            _tune_loaded_h = False
            _tune_dir_h = base_work_dir / "_patch_tune"
            _tune_key_h = f"tune_{tk}"
            _tuned_mid_h = base_work_dir / "calibrated_midi" / f"{tk}_tuned.mid"
            _pb_rng_h = float(((tr.get("layers") or [{}])[0]).get("pb_range", 2.0) or 2.0)
            _ns_h, _pbs_h, _ccs_h, _tpb_h, _tmp_h = amp._load_midi_full_events(_mel_mid_p)
            _ch_h, _prog_h = amp._detect_midi_channel_and_program(_mel_mid_p)

            def _bounce_tm_h(_t_mid_p: Path, _tag: str) -> np.ndarray:
                nonlocal _tune_loaded_h, _rust_loaded
                _t_ck = {
                    "v": 1, "kind": "melodic_tuned_dry", "tk": tk,
                    "layers": _m_layers_sig, "cur_l0": (tr.get("layers") or [{}])[0],
                    "n_samples": n_samples,
                }
                _t_sha = _dry_cache_sha16(_t_ck, _t_mid_p)
                _t_cw = dry_cache_dir / f"{tk}_tune_{_t_sha}.wav"
                if _t_cw.is_file() and sf.info(_t_cw).frames >= n_samples:
                    return fx.load_44k(_t_cw)[:n_samples]
                _out_tw = ipc_dir / f"{tk}_tune_{_tag_pfx}{_tag}.wav"
                if _rust_loaded:
                    _rust_render_clip_resilient(
                        {"track_key": tk, "t_start": 0.0, "t_end": dur_s, "out_wav": str(_out_tw), "midi_path": str(_t_mid_p.resolve())},
                        timeout=200.0,
                    )
                else:
                    if not _tune_loaded_h:
                        _tune_dir_h.mkdir(parents=True, exist_ok=True)
                        _th = _tune_dir_h / "handoff"
                        _to = _tune_dir_h / "out"
                        _th.mkdir(parents=True, exist_ok=True)
                        _to.mkdir(parents=True, exist_ok=True)
                        _tr_t1 = copy.deepcopy(tr)
                        _tr_t1["layers"] = [
                            _ly for _ly in (_tr_t1.get("layers") or [])
                            if str(_ly.get("engine", "")).lower() != "sfz"
                        ]
                        _tr_t1["key"] = _tune_key_h
                        _tr_t1["midi"] = str(_t_mid_p.resolve())
                        _t_rec_p = _tune_dir_h / f"tune_{tk}.json"
                        _t_rec_p.write_text(json.dumps({"song_slug": f"{song_slug}__tune", "tracks": [_tr_t1]}, indent=2), encoding="utf-8")
                        (_to / "render_manifest.json").write_text(json.dumps({"duration_s": dur_s, "bpm": 115.0, "tracks": [{"key": _tune_key_h}]}, indent=2), encoding="utf-8")
                        for _t1_try in range(2):
                            try:
                                _http_post_json(
                                    f"{live_host}/api/native/load_song",
                                    {
                                        "slug": f"{song_slug}__tune", "sync": True, "force": True,
                                        "handoff_dir": str(_th.resolve()), "out_dir": str(_to.resolve()),
                                        "recipe_path": str(_t_rec_p.resolve()),
                                    },
                                    timeout=180.0,
                                )
                                break
                            except Exception as _t1_exc:
                                if _t1_try == 0 and _is_host_disconnect_exc(_t1_exc) and _recycle_local_rust_host(
                                    live_host, reason=f"tune load_song disconnect on {tk}", allow_interactive_port=True
                                ):
                                    continue
                                raise
                        _rust_loaded = False
                        _tune_loaded_h = True
                    _http_post_json(
                        f"{live_host}/api/native/render_clip",
                        {"track_key": _tune_key_h, "t_start": 0.0, "t_end": dur_s, "out_wav": str(_out_tw), "midi_path": str(_t_mid_p.resolve())},
                        timeout=200.0,
                    )
                _ta = fx.load_44k(_out_tw)[:n_samples]
                if len(_ta) < n_samples:
                    _ta = np.vstack([_ta, np.zeros((n_samples - len(_ta), 2))])
                try:
                    _tmp_tc = _t_cw.with_suffix(".wav.tmp")
                    shutil.copy2(_out_tw, _tmp_tc)
                    _tmp_tc.replace(_t_cw)
                except Exception:
                    pass
                return _ta

            def _write_pb_h(_dst_p: Path, _pb_delta_v: int) -> None:
                _new_pbs: list[tuple[float, int]] = []
                _has_t0 = False
                for _pt, _pv in _pbs_h:
                    _nv = int(np.clip(int(_pv) + int(_pb_delta_v), -8192, 8191))
                    if _pt <= 0.01:
                        _has_t0 = True
                    _new_pbs.append((float(_pt), _nv))
                if not _has_t0:
                    _new_pbs.insert(0, (0.0, int(np.clip(int(_pb_delta_v), -8192, 8191))))
                amp.write_midi_notes(
                    _dst_p, _ns_h, pitch_bends=_new_pbs, ccs=_ccs_h,
                    tpb=_tpb_h, tempo=_tmp_h, channel=_ch_h,
                    backup_orig=False, program=_prog_h,
                )

            def _meas_ct_h(_cand_a: np.ndarray) -> float:
                _cm_a = (0.5 * (_cand_a[:n_samples, 0] + _cand_a[:n_samples, 1])).astype(np.float32)
                _c_g, _r_g = adp.measure_unwrapped_tuning_cents(_ref_tm_h, _cm_a, RATE, f_lo=_flo_h, f_hi=_fhi_h, max_cents=50.0)
                if _r_g >= 0.36 and abs(_t_dry_ct_h) >= 3.5:
                    return float(_c_g)
                _vals2: list[float] = []
                for _s0_t, _s1_t in _t16_h:
                    # REDUCTION_OK: axis=tile_rms_activity_gate | risk=none_activity_gate | preserved=per_16s_tile_cents_evaluated_individually
                    _er2 = float(np.sqrt(np.mean(_ref_tm_h[_s0_t:_s1_t] ** 2) + 1e-18))
                    # REDUCTION_OK: axis=tile_rms_activity_gate | risk=none_activity_gate | preserved=per_16s_tile_cents_evaluated_individually
                    _ed2 = float(np.sqrt(np.mean(_cm_a[_s0_t:_s1_t] ** 2) + 1e-18))
                    if max(_er2, _ed2) >= 0.0008 and min(_er2, _ed2) >= 3e-4:
                        _tc2, _tr2 = adp.measure_unwrapped_tuning_cents(_ref_tm_h[_s0_t:_s1_t], _cm_a[_s0_t:_s1_t], RATE, f_lo=_flo_h, f_hi=_fhi_h, max_cents=50.0)
                        if _tr2 >= 0.38:
                            _vals2.append(float(_tc2))
                # REDUCTION_OK: axis=constant_global_pb_verification | risk=drift_across_tiles | preserved=stage_a2d_per_section_drift_tracking_runs_separately
                return float(np.median(_vals2)) if _vals2 else float(_c_g)

            _tuned_mid_h.parent.mkdir(parents=True, exist_ok=True)
            _pb_d1 = int(round((-_t_target_ct_h / (_pb_rng_h * 100.0)) * 8192.0))
            _write_pb_h(_tuned_mid_h, _pb_d1)
            _arr_t1 = _bounce_tm_h(_tuned_mid_h, "p1")
            _ct_1 = _meas_ct_h(_arr_t1)
            _best_t_arr, _best_t_ct, _best_pb_d = arr, _t_target_ct_h, 0
            if abs(_ct_1) < abs(_best_t_ct) - 1.5:
                _best_t_arr, _best_t_ct, _best_pb_d = _arr_t1, _ct_1, _pb_d1
            _cal_h: float | None = None
            _delta_ct = _ct_1 - _t_target_ct_h
            if abs(_delta_ct) >= 2.0 and _pb_d1 != 0:
                _cal_h = float(_delta_ct / float(_pb_d1))
            if abs(_delta_ct) >= 2.0 and abs(_ct_1) >= 3.5 and _pb_d1 != 0:
                _ct_per_pb = _delta_ct / float(_pb_d1)
                _pb_d2 = int(np.clip(round(_pb_d1 - (_ct_1 / _ct_per_pb)), -4096, 4096))
                if abs(_pb_d2 - _pb_d1) >= 16 and _pb_d2 != 0:
                    _write_pb_h(_tuned_mid_h, _pb_d2)
                    _arr_t2 = _bounce_tm_h(_tuned_mid_h, "p2")
                    _ct_2 = _meas_ct_h(_arr_t2)
                    if abs(_ct_2) < abs(_best_t_ct) - 1.0:
                        _best_t_arr, _best_t_ct, _best_pb_d = _arr_t2, _ct_2, _pb_d2
                    else:
                        _write_pb_h(_tuned_mid_h, _best_pb_d)
            if _best_pb_d != 0:
                arr = _best_t_arr
                _mel_mid_p = _tuned_mid_h
                if calibrated_midi_map is not None:
                    calibrated_midi_map[tk] = _tuned_mid_h
                print(
                    f"  [DryVST-MicroTune{'-PreEsc' if _tag_pfx else ''}] {tk:26s}: {_t_target_ct_h:+.1f}ct -> {_best_t_ct:+.1f}ct "
                    f"(pb_delta={_best_pb_d:+d} @ {_pb_rng_h:.1f}st, band={_flo_h:.0f}-{_fhi_h:.0f}Hz)",
                    flush=True,
                )
                return True, _cal_h
            print(
                f"  [DryVST-MicroTune{'-PreEsc' if _tag_pfx else ''}] {tk:26s}: skipped (raw={_t_target_ct_h:+.1f}ct, p1={_ct_1:+.1f}ct, no PB improvement)",
                flush=True,
            )
            return False, _cal_h

        # Stage A — 2b. Fast Fail-Early Full-Song Dry-VST Gate & Autonomous Closed-Loop Escalation:
        # Runs in < 2 s BEFORE FX-Invert / DDSP-Strip / MixOpt / 110 s full QA. If Candidate #1 fails
        # ANY full-song Dry-VST gate (D1 clicks, H1 bar harmony/miss/wrong/M2, D2 HF spikes, or
        # 250-2700 Hz midrange drop), automatically steps through Stage A-0's ranked backup candidates
        # (#2 -> #4) via a lightweight 1-track Rust hot-swap and commits the first full-song PASS!
        _esc_info = _resolved_cands_map.get(tk)
        if (
            _esc_info is not None
            and (not sfz_layers)
            and (not kontakt_layers)
            and ref_arr is not None
            and _mel_mid_p is not None
            and _mel_mid_p.is_file()
            and float(np.sqrt(np.mean(arr ** 2) + 1e-18)) > 1e-6
        ):
            try:
                _t_fe0 = time.time()
                # Exact 1:1 alignment with canonical `_worker_dry_vst_audit`:
                # Compare against `stems_wet` (`ref_arr`), lag-align, and pass `ref_mix_mono` + `midi_notes`!
                _ref_fe = ref_arr[:n_samples]
                if len(_ref_fe) < n_samples:
                    _ref_fe = np.vstack([_ref_fe, np.zeros((n_samples - len(_ref_fe), 2))])
                _fe_midi_notes: list[dict[str, Any]] | None = None
                try:
                    _fe_mn = amp.parse_midi_notes(_mel_mid_p)
                    _fe_midi_notes = _fe_mn[0] if isinstance(_fe_mn, tuple) else _fe_mn
                except Exception:
                    _fe_midi_notes = None

                _BARK_FE = np.array(
                    [20, 100, 200, 300, 400, 510, 630, 770, 920, 1080, 1270, 1480, 1720, 2000, 2320, 2700, 3150, 3700, 4400, 5300, 6400, 7700, 9500, 12000, 15500],
                    dtype=np.float64,
                )
                # Precompute reference acoustic band-floor HPF (`f_01 >= 280 Hz -> 0.80*f_01`) and pitch-spread
                # detune FWHM ONCE per stem so `_eval_dry_vst_fast` is 1:1 aligned with canonical Dry-VST H1
                # AND immediately rejects un-removable unison-detuned synth patches (excess FWHM > 9.5 ct)!
                _ref_m_fe = 0.5 * (_ref_fe[:n_samples, 0] + _ref_fe[:n_samples, 1])
                _fe_bf_hpf_hz = 0.0
                _fe_bf_lpf_hz = 0.0
                _fe_ref_fwhm: float | None = None
                _fe_flo, _fe_fhi = 130.0, 1800.0
                _fe_ref_trem_present = False
                try:
                    _f01_fe = fx.estimate_robust_band_floor_hz(_ref_m_fe, sr=RATE)
                    if (not ("bass" in tk.lower())) and _f01_fe >= 165.0:
                        _fe_bf_hpf_hz = float(np.clip(0.78 * _f01_fe, 135.0, 2200.0))
                    # Symmetric acoustic band-ceiling LPF (mirror of `_fe_bf_hpf_hz`, aligned 1:1 with DDSP-Strip's
                    # 24 dB/oct studio LPF via f99 so clean full-bandwidth synths on LPF-dark ref stems like f99 <= 6 kHz
                    # aren't falsely rejected by raw open-filter B17-23 excess that DDSP-Strip rolls off to +0.0 dB!)
                    from scipy.signal import welch as _welch_fe
                    _fr_c, _P_c = _welch_fe(_ref_m_fe.astype(np.float32), fs=RATE, nperseg=4096)
                    _mc_fe = (_fr_c >= 40.0) & (_fr_c <= 18000.0)
                    if np.any(_mc_fe) and float(np.sum(_P_c[_mc_fe])) > 1e-16:
                        _cs_c = np.cumsum(_P_c[_mc_fe]) / float(np.sum(_P_c[_mc_fe]))
                        _f99_fe = float(_fr_c[_mc_fe][min(int(np.searchsorted(_cs_c, 0.99)), int(np.sum(_mc_fe)) - 1)])
                        if _f99_fe <= 6000.0:
                            _fe_bf_lpf_hz = float(np.clip(1.18 * _f99_fe, 2000.0, 11000.0))
                    _, _, _fe_flo, _fe_fhi = adp.infer_acoustic_pitch_band(_ref_m_fe, RATE, default_f_lo=130.0, default_f_hi=1600.0)
                    _sp_fe_r = adp.measure_spectral_pitch_spread_cents(_ref_m_fe, RATE, f_lo=_fe_flo, f_hi=_fe_fhi, max_dur_s=None)
                    if _sp_fe_r.get("available"):
                        _fe_ref_fwhm = float(_sp_fe_r["fwhm_ct"])
                    _fe_ref_trem_present = bool((fx.detect_stem_fx_profile(_ref_fe, RATE).get("tremolo") or {}).get("present", False))
                except Exception:
                    pass

                def _has_surge_heavy_abs_unison_beat(_lyr_chk: dict[str, Any] | None) -> bool:
                    """Detect Surge XT presets with >=6 unison voices + absolute-Hz detune (`absolute="1"`).
                    On clean non-tremolo sustained stems, 6+ free-running absolute-Hz voices produce
                    random-phase 1.5-4.5 Hz amplitude beating tremolo (up to 4 dB!) across bounces."""
                    if not isinstance(_lyr_chk, dict):
                        return False
                    if str(_lyr_chk.get("engine", "")).lower() != "surge":
                        return False
                    _pp_u = str(_lyr_chk.get("patch", "")).strip()
                    if not _pp_u or _pp_u == "__INIT__":
                        return False
                    try:
                        import re as _re_u
                        _fp_u = Path(r"C:\ProgramData\Surge XT") / _pp_u
                        if not _fp_u.is_file():
                            _fp_u = Path(_pp_u)
                        if not _fp_u.is_file():
                            return False
                        _xml_u = _fp_u.read_bytes().decode("latin1", errors="ignore")
                        _has_abs = bool(_re_u.search(r'a_osc\d+_param5[^>]*absolute="1"', _xml_u))
                        _uni_vs = [int(v) for v in _re_u.findall(r'a_osc\d+_param6[^>]*value="(\d+)"', _xml_u)]
                        return bool(_has_abs and max(_uni_vs, default=1) >= 6)
                    except Exception:
                        return False

                def _eval_dry_vst_fast(cand_st: np.ndarray, ref_st: np.ndarray, cand_layer: dict[str, Any] | None = None) -> dict[str, Any]:
                    from scipy.signal import stft as _stft_fe
                    cm = 0.5 * (cand_st[:n_samples, 0] + cand_st[:n_samples, 1])
                    rm = 0.5 * (ref_st[:n_samples, 0] + ref_st[:n_samples, 1])
                    rc = float(np.sqrt(np.mean(cm * cm) + 1e-18))
                    rr_s = float(np.sqrt(np.mean(rm * rm) + 1e-18))
                    if rc < 1e-6 or rr_s < 1e-6:
                        return {"passed": False, "penalty": 999.0, "d1_clicks": 99, "h1_pass": False, "h1_wrong": 99, "h1_m2x": 99, "h1_miss": 99, "h1_min": 0.0, "d2_spk": 9.9, "d2_fails": 99, "mid_miss": 1.0, "det_exc": 0.0, "det_ok": True}
                    # Exact lag-alignment, acoustic band-floor HPF & RMS match identical to canonical `_worker_dry_vst_audit`!
                    _al_fe, _ = apm.auto_align_stem_lag(
                        np.column_stack([cm, cm]), np.column_stack([rm, rm]),
                        sr=int(RATE), max_lag_ms=60.0, min_improve=0.005,
                    )
                    cm_h1_in = _al_fe[:, 0]
                    if _fe_bf_hpf_hz > 20.0:
                        cm_h1_in = fx.filt_band(np.column_stack([cm_h1_in, cm_h1_in]), hpf=_fe_bf_hpf_hz, lpf=None, order=4, sr=RATE)[:, 0]
                    cm_n = cm_h1_in * (rr_s / max(float(np.sqrt(np.mean(cm_h1_in ** 2) + 1e-18)), 1e-7))
                    # Apply symmetric studio band-ceiling LPF strictly for Gate-D2 B17-23 audit (matches DDSP-Strip LPF)
                    cm_d2_in = (
                        fx.filt_band(np.column_stack([cm_n, cm_n]), hpf=None, lpf=_fe_bf_lpf_hz, order=4, sr=RATE)[:, 0]
                        if _fe_bf_lpf_hz > 0.0
                        else cm_n
                    )
                    d1_r = adp.audit_step_clicks_d1(rm, cm, RATE, max_excess_clicks=0)
                    h1_r = adp.audit_bar_level_harmony_h1(
                        rm, cm_n, RATE,
                        ref_mix_mono=orig_mix_mono,
                        is_bass=("bass" in tk.lower()),
                        dry_mode=True,
                        midi_notes=_fe_midi_notes,
                    )
                    d2_r = adp.audit_hf_static_sizzle_d2(rm, cm_d2_in, RATE, is_drum=False, local_rms_norm=True)
                    # Check +-650 ct unwrapped tuning integrity directly (BOTH global AND 16s-tile worst drift!
                    # Blocks -200..-500 ct harmonic/overtone-mismatch patches 1:1 with canonical 16s-tile QA!)
                    tun_ct_fe, tun_r_fe, tun_w16_fe, tun_bad16_fe = 0.0, 0.0, 0.0, 0
                    try:
                        tun_ct_fe, tun_r_fe = adp.measure_unwrapped_tuning_cents(
                            rm, cm_n, RATE, f_lo=_fe_flo, f_hi=_fe_fhi, max_cents=650.0,
                        )
                        _ts_fe = int(round(16.0 * RATE))
                        _tail_fe = int(round(6.0 * RATE))
                        _p_fe = 0
                        while _p_fe < n_samples:
                            _e_fe = min(n_samples, _p_fe + _ts_fe)
                            if n_samples - _e_fe < _tail_fe and _e_fe < n_samples:
                                _e_fe = n_samples
                            _rm_t, _cm_t = rm[_p_fe:_e_fe], cm_n[_p_fe:_e_fe]
                            _p_fe = _e_fe
                            if max(float(np.sqrt(np.mean(_rm_t ** 2) + 1e-18)), float(np.sqrt(np.mean(_cm_t ** 2) + 1e-18))) < 0.0008:
                                continue
                            _tc_t, _tr_t = adp.measure_unwrapped_tuning_cents(_rm_t, _cm_t, RATE, f_lo=_fe_flo, f_hi=_fe_fhi, max_cents=650.0)
                            if float(_tr_t) >= 0.40:
                                _ac_t = abs(float(_tc_t))
                                if _ac_t > tun_w16_fe:
                                    tun_w16_fe = _ac_t
                                if _ac_t > 16.0:
                                    tun_bad16_fe += 1
                    except Exception:
                        tun_ct_fe, tun_r_fe, tun_w16_fe, tun_bad16_fe = 0.0, 0.0, 0.0, 0
                    tun_ok = bool(((float(tun_r_fe) < 0.40) or (abs(float(tun_ct_fe)) <= 16.0)) and tun_bad16_fe == 0)
                    # Check un-removable built-in unison/chorus detune FWHM excess (you can add chorus in FX, never un-detune a synth!)
                    det_exc = 0.0
                    if _fe_ref_fwhm is not None:
                        try:
                            _sp_fe_c = adp.measure_spectral_pitch_spread_cents(cm_n, RATE, f_lo=_fe_flo, f_hi=_fe_fhi, max_dur_s=None)
                            if _sp_fe_c.get("available"):
                                det_exc = max(0.0, float(_sp_fe_c["fwhm_ct"]) - _fe_ref_fwhm)
                        except Exception:
                            det_exc = 0.0
                    det_ok = bool(det_exc <= 9.5)
                    # Check un-removable built-in dry-VST tremolo/LFO wobble (e.g. "with MIDI Pad" 2.5 Hz LFO on clean bass!)
                    # Aligned 1:1 with Cat-11 (`fx_chains.py` L3963/4007: ratio >= 5.0..6.0, depth >= 2.4..2.8 dB)
                    # with a clean pre-DDSP safety margin (`peak_ratio >= 5.0 and depth_db >= 1.95 dB`) so patches sitting
                    # right below 2.8 dB on dry VST never cross 2.8 dB after DDSP EQ/compression!
                    trem_ok = True
                    trem_exc_db = 0.0
                    if not _fe_ref_trem_present:
                        try:
                            _c_tr_fe = (fx.detect_stem_fx_profile(cand_st[:n_samples], RATE).get("tremolo") or {})
                            _tr_pr_fe = float(_c_tr_fe.get("peak_ratio", 0.0) or 0.0)
                            _tr_dp_fe = float(_c_tr_fe.get("depth_db", 0.0) or 0.0)
                            if bool(_c_tr_fe.get("present", False)) or (_tr_pr_fe >= 5.0 and _tr_dp_fe >= 1.95):
                                trem_ok = False
                                trem_exc_db = _tr_dp_fe
                            elif (_fe_ref_fwhm is None or _fe_ref_fwhm <= 22.0) and _has_surge_heavy_abs_unison_beat(cand_layer):
                                trem_ok = False
                                trem_exc_db = max(trem_exc_db, 3.0)
                        except Exception:
                            trem_ok = True
                    # Strided 4x STFT for ultra-fast full-song 250-2700 Hz midrange coverage & rolling-4s 1.4-6.5 kHz grit check
                    f_fe, t_fe, Zr_fe = _stft_fe(rm.astype(np.float32), fs=RATE, nperseg=2048, noverlap=0)
                    _, _, Zc_fe = _stft_fe(cm_n.astype(np.float32), fs=RATE, nperseg=2048, noverlap=0)
                    Pr_fe = (Zr_fe.real ** 2 + Zr_fe.imag ** 2).astype(np.float64) + 1e-16
                    Pc_fe = (Zc_fe.real ** 2 + Zc_fe.imag ** 2).astype(np.float64) + 1e-16
                    m_sp_fe = (f_fe >= 80.0) & (f_fe <= 16000.0)
                    ef_fe = Pr_fe[m_sp_fe].sum(axis=0)
                    act_fe = ef_fe > max(1e-10, float(np.percentile(ef_fe, 95)) * 0.04)
                    if int(np.sum(act_fe)) >= 4:
                        Pr_a = Pr_fe[:, act_fe]
                        Pc_a = Pc_fe[:, act_fe]
                        br_mid = np.zeros((13, Pr_a.shape[1]), dtype=np.float64)
                        bc_mid = np.zeros((13, Pc_a.shape[1]), dtype=np.float64)
                        for bi in range(13):
                            mb = (f_fe >= _BARK_FE[bi + 3]) & (f_fe < _BARK_FE[bi + 4])
                            if np.any(mb):
                                br_mid[bi] = Pr_a[mb].sum(axis=0)
                                bc_mid[bi] = Pc_a[mb].sum(axis=0)
                        fl_m = max(float(np.max(br_mid)) * 1e-5, 1e-14)
                        br_db = 10.0 * np.log10(br_mid + fl_m)
                        bc_db = 10.0 * np.log10(bc_mid + fl_m)
                        aud_m = br_db > (float(np.max(br_db)) - 34.0)
                        mid_miss = float(np.mean((br_db - bc_db > 6.0) & aud_m))
                    else:
                        mid_miss = 0.0
                    # Rolling-4s 1.4-6.5 kHz harmonic grit deficit check (1:1 aligned with Cat-11 GRIT_DRIFT):
                    # Catches dead-dark lo-fi patches (< 5% dry energy in 1.4-6.5 kHz) on stems that have bright
                    # high-register passages (>= 30% ref grit), which slow global EQ cannot rescue locally!
                    grit_def_4s = 0.0
                    grit_cand_at_worst = 100.0
                    grit_ok = True
                    try:
                        _tot_r_fe = Pr_fe.sum(axis=0) + 1e-18
                        _tot_c_fe = Pc_fe.sum(axis=0) + 1e-18
                        _gb_fe = (f_fe >= 1400.0) & (f_fe <= 6500.0)
                        _fb_fe = (f_fe >= 220.0) & (f_fe <= 6000.0)
                        _gr_fe = 100.0 * (Pr_fe[_gb_fe].sum(axis=0) / _tot_r_fe)
                        _gc_fe = 100.0 * (Pc_fe[_gb_fe].sum(axis=0) / _tot_c_fe)
                        _hf220_fe = Pr_fe[_fb_fe].sum(axis=0) / _tot_r_fe
                        _act_b_fe = (
                            (_tot_r_fe > max(1e-10, float(np.percentile(_tot_r_fe, 95)) * 0.015))
                            & (_tot_c_fe > max(1e-10, float(np.percentile(_tot_c_fe, 95)) * 0.015))
                        )
                        _dur_fe = float(t_fe[-1]) if len(t_fe) else 0.0
                        _tw = 0.0
                        while _tw + 2.0 <= _dur_fe:
                            _mw = (t_fe >= _tw) & (t_fe < _tw + 4.0) & _act_b_fe
                            if int(np.sum(_mw)) >= 4 and float(np.median(_hf220_fe[_mw])) >= 0.08:
                                _g_ref_w = float(np.median(_gr_fe[_mw]))
                                _g_cnd_w = float(np.median(_gc_fe[_mw]))
                                _def_w = _g_ref_w - _g_cnd_w
                                if _def_w > grit_def_4s:
                                    grit_def_4s = _def_w
                                    grit_cand_at_worst = _g_cnd_w
                            _tw += 2.0
                        if (grit_def_4s >= 24.5 and grit_cand_at_worst < 5.0) or (
                            grit_def_4s >= 38.0 and grit_cand_at_worst < 0.45 * (grit_cand_at_worst + grit_def_4s)
                        ):
                            grit_ok = False
                    except Exception:
                        grit_ok = True
                    # Fast octave-aware 72-semitone pitch-register cosine (`cqt84_fe`) & 20 ms envelope correlation (`env_r_fe`)
                    # so AutoEscalate NEVER trades a matched timbre/sustain patch for a wrong-octave organ or decaying clavinet!
                    cqt84_fe = 0.78
                    env_r_fe = 0.55
                    try:
                        if int(np.sum(act_fe)) >= 4:
                            _m_semi = (f_fe >= 65.0) & (f_fe <= 4186.0)
                            _f_sm = f_fe[_m_semi]
                            _sb_idx = np.clip(np.round(69.0 + 12.0 * np.log2(np.maximum(_f_sm, 1.0) / 440.0)).astype(np.int64) - 36, 0, 71)
                            _pr_sm = Pr_a[_m_semi]
                            _pc_sm = Pc_a[_m_semi]
                            _sr72 = np.zeros((72, _pr_sm.shape[1]), dtype=np.float64)
                            _sc72 = np.zeros((72, _pc_sm.shape[1]), dtype=np.float64)
                            np.add.at(_sr72, _sb_idx, _pr_sm)
                            np.add.at(_sc72, _sb_idx, _pc_sm)
                            _lr72 = np.log1p(1e4 * _sr72 / max(float(np.max(_sr72)), 1e-12))
                            _lc72 = np.log1p(1e4 * _sc72 / max(float(np.max(_sc72)), 1e-12))
                            cqt84_fe = float(np.sum(_lr72 * _lc72) / (np.linalg.norm(_lr72) * np.linalg.norm(_lc72) + 1e-12))
                        _w20_fe = max(64, int(round(0.020 * RATE)))
                        _nb20 = min(len(rm), len(cm_n)) // _w20_fe
                        if _nb20 >= 20:
                            _er20 = np.sqrt(np.mean(rm[: _nb20 * _w20_fe].reshape(_nb20, _w20_fe) ** 2, axis=1) + 1e-14)
                            _ec20 = np.sqrt(np.mean(cm_n[: _nb20 * _w20_fe].reshape(_nb20, _w20_fe) ** 2, axis=1) + 1e-14)
                            _a20 = np.maximum(_er20, _ec20) > max(1e-5, float(np.percentile(_er20, 95)) * 0.04)
                            if int(np.sum(_a20)) >= 12:
                                _dr20 = 20.0 * np.log10(_er20[_a20] + 1e-7)
                                _dc20 = 20.0 * np.log10(_ec20[_a20] + 1e-7)
                                if float(np.std(_dr20)) > 1e-4 and float(np.std(_dc20)) > 1e-4:
                                    env_r_fe = float(np.corrcoef(_dr20, _dc20)[0, 1])
                    except Exception:
                        pass
                    d1_ok = bool(d1_r.get("passed", True))
                    d1_clk = int(d1_r.get("excess_clicks", 0))
                    h1_ok = bool(h1_r.get("passed", True))
                    h1_w = int(h1_r.get("wrong_tone_events", 0))
                    h1_m2 = int(h1_r.get("cross_oct_m2_events", 0))
                    h1_ms = int(h1_r.get("missing_tone_events", 0))
                    h1_mc = float(h1_r.get("min_1s_chroma_cos", 1.0))
                    h1_p05 = float(h1_r.get("p05_1s_chroma_cos", 1.0))
                    d2_spk = float(d2_r.get("worst_hf_spike_ratio", 1.0) or 1.0)
                    d2_b17 = float(d2_r.get("worst_active_bark17_23_db", 0.0) or 0.0)
                    d2_fails = int(d2_r.get("n_failing_windows", 0))
                    # Physics-derived dry-source B17-23 ceiling: DDSP-Strip max cut is -10.5 dB and Gate D2 ceiling
                    # is +12.5 dB -> any dry patch exceeding +20.5 dB in B17-23 (e.g. FM bell tine) cannot pass Gate D2
                    # without slamming EQ to -10.5 dB and crushing 4-16 kHz flatness!
                    d2_b17_ok = bool(d2_b17 <= 20.5)
                    # Exact 1:1 alignment with canonical Dry-VST QA (`D1 + H1(with P05>=0.75 safety margin) + +-650ct Tuning + D2 spikes/B17-23 + un-removable detune FWHM + unintended tremolo + local 1.4-6.5k harmonic grit presence`)
                    passed = bool(d1_ok and h1_ok and (h1_p05 >= 0.75) and tun_ok and det_ok and trem_ok and grit_ok and (d2_spk <= 1.85) and d2_b17_ok)
                    pen = (
                        (100.0 if not d1_ok else 0.0)
                        + 8.0 * d1_clk
                        + (140.0 if not h1_ok else 0.0)
                        + ((450.0 + 2.0 * max(abs(float(tun_ct_fe)), float(tun_w16_fe)) + 100.0 * tun_bad16_fe) if not tun_ok else 0.0)
                        + (140.0 + 6.0 * max(0.0, det_exc - 9.5) if not det_ok else 0.0)
                        + ((350.0 + 20.0 * trem_exc_db) if not trem_ok else 0.0)
                        + ((110.0 + 2.5 * max(0.0, grit_def_4s - 20.0)) if not grit_ok else 0.0)
                        + 6.0 * h1_w
                        + 10.0 * h1_m2
                        + 1.5 * h1_ms
                        + 160.0 * max(0.0, 0.78 - h1_p05)
                        + 25.0 * max(0.0, 0.72 - h1_mc)
                        + 18.0 * max(0.0, d2_spk - 1.50)
                        + ((65.0 + 3.0 * max(0.0, d2_b17 - 15.0)) if not d2_b17_ok else 2.0 * max(0.0, d2_b17 - 12.5))
                        + 3.0 * d2_fails
                        + 45.0 * max(0.0, mid_miss - 0.12)
                        + 220.0 * max(0.0, 0.78 - cqt84_fe)
                        + 240.0 * max(0.0, 0.55 - env_r_fe)
                    )
                    return {
                        "passed": passed,
                        "penalty": float(pen),
                        "cqt84": round(float(cqt84_fe), 3),
                        "env_r": round(float(env_r_fe), 3),
                        "d1_clicks": d1_clk,
                        "h1_pass": h1_ok,
                        "h1_wrong": h1_w,
                        "h1_m2x": h1_m2,
                        "h1_miss": h1_ms,
                        "h1_p05": h1_p05,
                        "h1_min": h1_mc,
                        "d2_spk": d2_spk,
                        "d2_b17": round(d2_b17, 1),
                        "d2_b17_ok": d2_b17_ok,
                        "d2_fails": d2_fails,
                        "mid_miss": mid_miss,
                        "det_exc": round(det_exc, 1),
                        "det_ok": det_ok,
                        "trem_ok": trem_ok,
                        "trem_exc_db": round(trem_exc_db, 1),
                        "grit_ok": grit_ok,
                        "grit_def_4s": round(float(grit_def_4s), 1),
                        "tun_ct": round(float(tun_ct_fe), 1),
                        "tun_w16": round(float(tun_w16_fe), 1),
                        "tun_bad16": int(tun_bad16_fe),
                        "tun_ok": tun_ok,
                    }

                _cur_l0_fe = (tr.get("layers") or [{}])[0] if isinstance(tr.get("layers"), list) and tr.get("layers") else None
                _fe_cur = _eval_dry_vst_fast(arr, _ref_fe, cand_layer=_cur_l0_fe)
                _dry_fe_last = _fe_cur
                _cur_lbl = str(_esc_info.get("label", ""))
                print(
                    f"  [DryVST-FastGate] {tk:26s} ({_cur_lbl[:32]}): {'PASS' if _fe_cur['passed'] else 'FAIL'} | "
                    f"D1={_fe_cur['d1_clicks']} H1={'OK' if _fe_cur['h1_pass'] else 'FAIL'}(w={_fe_cur['h1_wrong']},m2={_fe_cur['h1_m2x']},miss={_fe_cur['h1_miss']},p05={_fe_cur['h1_p05']:.2f},minC={_fe_cur['h1_min']:.2f}) "
                    f"Tun={'OK' if _fe_cur.get('tun_ok', True) else 'FAIL'}(g={_fe_cur.get('tun_ct', 0.0):+.1f}ct,w16={_fe_cur.get('tun_w16', 0.0):.1f}ct,bad={_fe_cur.get('tun_bad16', 0)}) "
                    f"D2_spk={_fe_cur['d2_spk']:.2f}x D2_b17={_fe_cur.get('d2_b17', 0.0):+.1f}dB DetExc={_fe_cur['det_exc']:+.1f}ct TremOk={_fe_cur.get('trem_ok', True)} GritOk={_fe_cur.get('grit_ok', True)}(-{_fe_cur.get('grit_def_4s', 0.0):.1f}%) MidMiss={_fe_cur['mid_miss']*100:.1f}% ({time.time() - _t_fe0:.2f}s)",
                    flush=True,
                )
                # Hoist constant-offset DryVST-MicroTune BEFORE AutoEscalate when `#1` has clean non-tuning
                # patch physics and a constant PB-fixable pitch offset (`2.5..55 ct`): fixes `+6/-40 ct` in 1 bounce
                # instead of wasting 3 full-song AutoEscalate bounces on an already-clean patch!
                if _should_hoist_microtune_before_escalate(_fe_cur):
                    try:
                        _pre_mt_ok, _pre_esc_ct_per_pb_cal = _run_constant_microtune_pb_pass(_tag_pfx="pre_")
                        _pre_esc_microtuned_l0_sig = (
                            str((_cur_l0_fe or {}).get("engine", "")).lower(),
                            str((_cur_l0_fe or {}).get("patch", "")).strip(),
                        )
                        if _pre_mt_ok:
                            _fe_cur = _eval_dry_vst_fast(arr, _ref_fe, cand_layer=_cur_l0_fe)
                            _dry_fe_last = _fe_cur
                            print(
                                f"  [DryVST-FastGate-PostMicroTune] {tk:18s}: {'PASS' if _fe_cur['passed'] else 'FAIL'} | "
                                f"H1={'OK' if _fe_cur['h1_pass'] else 'FAIL'} "
                                f"Tun={'OK' if _fe_cur.get('tun_ok', True) else 'FAIL'}(g={_fe_cur.get('tun_ct', 0.0):+.1f}ct,w16={_fe_cur.get('tun_w16', 0.0):.1f}ct,bad={_fe_cur.get('tun_bad16', 0)})",
                                flush=True,
                            )
                    except Exception as _pre_mt_exc:
                        print(f"  [DryVST-MicroTune-PreEsc] WARN {tk}: {_pre_mt_exc}", flush=True)
                _ranked_cands = list(_esc_info.get("ranked") or [])
                _pre_fault_allow_esc = True
                if (not _fe_cur["passed"]) and (not bool(tr.get("step3_patch_locked", False))) and (not bool(lock_patches)):
                    # Tier-1 7-Fiber Pre-Escalation Fault Gate: skip wasted VST bounces when dry patch physics
                    # are already clean and the sole failure is MIDI notes, tuning offset, or post-dry FX space!
                    if _dry_fastgate_patch_physics_clean(_fe_cur):
                        try:
                            import fault_attribution as _fa_pre_esc
                            _pre_fg = {
                                "h1_missing_tones": int(_fe_cur.get("h1_miss", 0) or 0),
                                "h1_wrong_tones": int(_fe_cur.get("h1_wrong", 0) or 0),
                                "h1_m2x": int(_fe_cur.get("h1_m2x", 0) or 0),
                                "d2_worst_b17_23_db": float(_fe_cur.get("d2_b17", 0.0) or 0.0),
                            }
                            _pre_fault = _fa_pre_esc.classify_dry_pre_escalation_fault(
                                arr, _ref_fe, sr=RATE, dry_fastgate_rep=_pre_fg,
                            )
                            if not bool(_pre_fault.get("allow_patch_escalate", True)):
                                _pre_fault_allow_esc = False
                                print(
                                    f"  [AutoEscalate-PreGate] {tk:22s}: SKIPPED patch escalation "
                                    f"(fault={_pre_fault.get('fault')} | F1={_pre_fault.get('f1_s1_cos'):.3f} "
                                    f"F3={_pre_fault.get('f3_s2_freq_cos'):.3f} atkRatio={_pre_fault.get('f2_atk_sharp_ratio'):.2f})",
                                    flush=True,
                                )
                        except Exception:
                            _pre_fault_allow_esc = True
                if (not _fe_cur["passed"]) and _pre_fault_allow_esc and (not bool(tr.get("step3_patch_locked", False))) and (not bool(lock_patches)):
                    _best_arr = arr
                    _best_fe = _fe_cur
                    _best_cand = None
                    _esc_dir = base_work_dir / "_patch_escalate"
                    _esc_dir.mkdir(parents=True, exist_ok=True)
                    _esc_handoff = _esc_dir / "handoff"
                    _esc_out = _esc_dir / "out"
                    _esc_handoff.mkdir(parents=True, exist_ok=True)
                    _esc_out.mkdir(parents=True, exist_ok=True)
                    _cur_l0_e = (tr.get("layers") or [{}])[0]
                    _cur_sig_e = (str(_cur_l0_e.get("engine", "")).lower(), str(_cur_l0_e.get("patch", "")).strip())
                    _cur_is_wt_e = bool(_cur_l0_e.get("created_wt")) or ("_created_wt.fxp" in _cur_sig_e[1])
                    # Escalation pool capped at <= AUTO_ESCALATE_MAX_CANDIDATES (3):
                    # Slot 1 (`#2`) = physics-created Surge XT wavetable (`created_surge_wt`),
                    # Slot 2 (`#3`) = top ranked Stage A-0 runner-up,
                    # Slot 3 (`#4`) = top high-purity cosine match (or 2nd runner-up if high-purity unused).
                    _esc_pool: list[dict[str, Any]] = []
                    if not _cur_is_wt_e:
                        try:
                            import surge_wavetable_creator as _swc_esc
                            _wt_esc_p = REPO / "songs" / "created_patches" / song_slug / f"{tk}_created_wt.fxp"
                            _ref_wt_esc_p = handoff / "stems_dry" / f"{tk}.wav"
                            _ref_wt_esc = fx.load_44k(_ref_wt_esc_p)[:n_samples] if _ref_wt_esc_p.is_file() else _ref_fe
                            _swc_esc.create_surge_wavetable_patch_from_stem(
                                _ref_wt_esc, _mel_mid_p, _wt_esc_p, sr=RATE, patch_name=f"{song_slug}_{tk}_WT",
                            )
                            if _wt_esc_p.is_file():
                                _esc_pool.append({
                                    "label": f"created_surge_wt:{tk}",
                                    "is_created_wt": True,
                                    "layer": {"engine": "surge", "patch": str(_wt_esc_p.resolve()), "transpose_st": 0, "created_wt": True},
                                })
                        except Exception:
                            pass
                    for _rc_e in _ranked_cands[1:5]:
                        _rc_lyr = _rc_e.get("layer") or {}
                        _rc_sig = (str(_rc_lyr.get("engine", "")).lower(), str(_rc_lyr.get("patch", "")).strip())
                        if _rc_sig != _cur_sig_e and not any(
                            (str((x.get("layer") or {}).get("engine", "")).lower(), str((x.get("layer") or {}).get("patch", "")).strip()) == _rc_sig
                            for x in _esc_pool
                        ):
                            _esc_pool.append(_rc_e)
                        if len(_esc_pool) >= max(2, AUTO_ESCALATE_MAX_CANDIDATES - 1):
                            break
                    # Pure-physics 50-d Cosine + Fundamental-Purity Escalation Basis (ZERO keyword matching!):
                    # When harmonic overtones / HF sizzle / unison detune / 16s-tile tuning / dry clicks / grit deficit
                    # fail DryVST-FastGate, append top 7 timbre-matched clean polyphonic Surge/Keyscape patches
                    # (`probe_fund_ratio >= 0.76`) ranked by REAL 50-d acoustic embedding cosine similarity + fundamental purity!
                    if (
                        (not _fe_cur.get("d2_b17_ok", True))
                        or int(_fe_cur.get("h1_wrong", 0)) >= 3
                        or (not _fe_cur.get("h1_pass", True))
                        or (not _fe_cur.get("det_ok", True))
                        or (not _fe_cur.get("tun_ok", True))
                        or (not _fe_cur.get("trem_ok", True))
                        or (not _fe_cur.get("grit_ok", True))
                        or int(_fe_cur.get("d1_clicks", 0)) > 0
                    ):
                        try:
                            import patch_embedding_index as _pei_fp
                            _idx_fp = _pei_fp.load_patch_embedding_index()
                            _seen_sigs = {_cur_sig_e} | {
                                (str((c.get("layer") or {}).get("engine", "")).lower(), str((c.get("layer") or {}).get("patch", "")).strip())
                                for c in _esc_pool
                            }
                            _vec_fp, _ = _idx_fp.embed_audio_regime(
                                _ref_fe, sr=RATE, midi_notes=_fe_midi_notes,
                                t_start=0.0, t_end=len(_ref_fe) / float(RATE), return_features=True,
                            )
                            _S_fp = _idx_fp.embeddings @ _vec_fp
                            # Measure ACTUAL acoustic pluck vs sustain character from audio crest + MIDI duration
                            # (prevents fast legato flute/synth leads like 0.20s notes from banning sustained winds/leads!)
                            _med_ndur = float(np.median([max(0.03, float(n["end"]) - float(n["start"])) for n in _fe_midi_notes])) if _fe_midi_notes else 0.40
                            _rm_pool = 0.5 * (_ref_fe[:, 0] + _ref_fe[:, 1]) if _ref_fe.ndim == 2 else _ref_fe
                            _a_pk_p = float(np.percentile(np.abs(_rm_pool), 99.5))
                            _a_act_p = _rm_pool[np.abs(_rm_pool) > max(1e-5, _a_pk_p * 0.08)]
                            _crest_pool_db = float(20.0 * np.log10((_a_pk_p + 1e-12) / (float(np.sqrt(np.mean(_a_act_p ** 2) + 1e-14)) + 1e-12))) if len(_a_act_p) >= 256 else 10.0
                            _want_short = (_med_ndur <= 0.16) and (_crest_pool_db >= 11.5)
                            _pool_allow_mono = True
                            if _fe_midi_notes and len(_fe_midi_notes) >= 6:
                                _pm_ns = sorted(_fe_midi_notes, key=lambda z: float(z["start"]))
                                _pm_ov = sum(1 for _pi in range(1, len(_pm_ns)) if float(_pm_ns[_pi]["start"]) < float(_pm_ns[_pi - 1]["end"]) - 0.04)
                                if (_pm_ov / float(len(_pm_ns))) >= 0.14:
                                    _pool_allow_mono = False
                            _fp_surge: list[tuple[float, dict[str, Any]]] = []
                            _fp_keyscape: list[tuple[float, dict[str, Any]]] = []
                            _fp_pure_surge: list[tuple[float, dict[str, Any]]] = []
                            for _pi_f, _p_f in enumerate(_idx_fp.patches):
                                _eng_f = str(_p_f.get("engine", "")).lower()
                                if _eng_f not in ("surge", "keyscape") or _p_f.get("excluded") or ((not _pool_allow_mono) and _p_f.get("monophonic")):
                                    continue
                                _lyr_f = dict(_p_f.get("layer") or {})
                                _sig_f = (str(_lyr_f.get("engine", "")).lower(), str(_lyr_f.get("patch", "")).strip())
                                if not _sig_f[1] or _sig_f in _seen_sigs:
                                    continue
                                _o0, _o1 = int(_idx_fp.patch_probe_offsets[_pi_f]), int(_idx_fp.patch_probe_ends[_pi_f])
                                if _o1 <= _o0:
                                    continue
                                _fp_v = float(np.median(_idx_fp.probe_fund_ratio[_o0:_o1]))
                                _atk_v = float(np.median(_idx_fp.probe_attack_s[_o0:_o1]))
                                _sus_v = float(np.median(_idx_fp.probe_sustain_duty[_o0:_o1]))
                                _tail_v = float(np.median(_idx_fp.probe_tail_s[_o0:_o1]))
                                if _fp_v < 0.76:
                                    continue
                                if _want_short and (_atk_v > 0.030 or _sus_v > 0.60 or _tail_v < 0.08 or _tail_v > 0.75):
                                    continue
                                if (not _want_short) and _sus_v < 0.35:
                                    continue
                                _cos_f = float(np.max(_S_fp[_o0:_o1]))
                                _env_pen = (0.20 * abs(_tail_v - 0.35) + 0.15 * abs(_sus_v - 0.38)) if _want_short else (0.12 * abs(_sus_v - 0.80))
                                _sc_f = _cos_f + 0.25 * _fp_v - _env_pen
                                _cand_f = {"label": f"{_eng_f}:{_p_f.get('name', _sig_f[1])}", "layer": _lyr_f}
                                if _eng_f == "surge":
                                    _fp_surge.append((_sc_f, _cand_f))
                                    if _fp_v >= 0.88 and ((not _want_short and _sus_v >= 0.65) or (_want_short and _tail_v >= 0.15)):
                                        _fp_pure_surge.append((_fp_v + 0.5 * _cos_f - _env_pen, _cand_f))
                                else:
                                    _fp_keyscape.append((_sc_f, _cand_f))
                            _fp_surge.sort(key=lambda z: z[0], reverse=True)
                            _fp_keyscape.sort(key=lambda z: z[0], reverse=True)
                            _fp_pure_surge.sort(key=lambda z: z[0], reverse=True)
                            # Balanced cross-engine clean escalation pool: interleave top 4 timbre-matched Surge +
                            # top 3 timbre-matched Keyscape + top 2 ultra-pure fundamental Surge synths (`fp>=0.88`)!
                            _sel_s: list[dict[str, Any]] = []
                            for _, _c_s in _fp_surge:
                                if not _pei_fp.inspect_surge_fxp_pitch_integrity(str(_c_s["layer"].get("patch", "")), allow_mono=False)["ok"]:
                                    continue
                                _sel_s.append(_c_s)
                                if len(_sel_s) >= 4:
                                    break
                            _sel_k: list[dict[str, Any]] = [z[1] for z in _fp_keyscape[:3]]
                            _sel_p: list[dict[str, Any]] = []
                            _sel_sigs = {(str(c["layer"]["engine"]).lower(), str(c["layer"]["patch"]).strip()) for c in _sel_s}
                            for _, _c_p in _fp_pure_surge:
                                _sg_p = (str(_c_p["layer"]["engine"]).lower(), str(_c_p["layer"]["patch"]).strip())
                                if _sg_p in _sel_sigs:
                                    continue
                                if not _pei_fp.inspect_surge_fxp_pitch_integrity(str(_c_p["layer"].get("patch", "")), allow_mono=False)["ok"]:
                                    continue
                                _sel_p.append(_c_p)
                                _sel_sigs.add(_sg_p)
                                if len(_sel_p) >= 2:
                                    break
                            for _ii_e in range(max(len(_sel_s), len(_sel_k))):
                                if _ii_e < len(_sel_s):
                                    _esc_pool.append(_sel_s[_ii_e])
                                if _ii_e < len(_sel_k):
                                    _esc_pool.append(_sel_k[_ii_e])
                            _esc_pool.extend(_sel_p)
                        except Exception:
                            pass
                    # Strict cap at AUTO_ESCALATE_MAX_CANDIDATES (3: created_surge_wt + top runner-up + top high-purity)
                    _esc_pool = _esc_pool[:AUTO_ESCALATE_MAX_CANDIDATES]
                    for _ci, _bk in enumerate(_esc_pool, 2):
                        _bk_lbl = str(_bk.get("label", f"cand#{_ci}"))
                        _bk_lyr = dict(_bk.get("layer") or {})
                        if not _bk_lyr.get("engine"):
                            continue
                        if (str(_bk_lyr.get("engine", "")).lower(), str(_bk_lyr.get("patch", "")).strip()) == _cur_sig_e:
                            continue
                        if str(_bk_lyr.get("engine", "")).lower() == "surge":
                            try:
                                import patch_embedding_index as _pei_esc
                                _esc_allow_mono = True
                                if _fe_midi_notes and len(_fe_midi_notes) >= 6:
                                    _es_ns = sorted(_fe_midi_notes, key=lambda z: float(z["start"]))
                                    _es_ov = sum(1 for _ei in range(1, len(_es_ns)) if float(_es_ns[_ei]["start"]) < float(_es_ns[_ei - 1]["end"]) - 0.04)
                                    if (_es_ov / float(len(_es_ns))) >= 0.14:
                                        _esc_allow_mono = False
                                if not _pei_esc.inspect_surge_fxp_pitch_integrity(str(_bk_lyr.get("patch", "")), allow_mono=_esc_allow_mono)["ok"]:
                                    continue
                            except Exception:
                                pass
                        _bk_eng = str(_bk_lyr.get("engine", "")).lower()
                        if _bk_eng == "sfz":
                            continue
                        # Build content-addressed cache key for backup full-song dry bounce
                        _bk_key = {"v": 3, "kind": "melodic_esc_dry", "tk": tk, "layer": _bk_lyr, "n_samples": n_samples}
                        _bk_sha = _dry_cache_sha16(_bk_key, _mel_mid_p)
                        _bk_cw = dry_cache_dir / f"{tk}_esc_{_bk_sha}.wav"
                        if _bk_cw.is_file() and sf.info(_bk_cw).frames >= n_samples:
                            _bk_arr = fx.load_44k(_bk_cw)[:n_samples]
                        elif _bk_eng == "kontakt":
                            # D1: Render Kontakt 8 backup (e.g. Electri6ity) in OS-isolated 1-load subprocess
                            # instead of hard-skipping Kontakt during AutoEscalate!
                            import subprocess as _sp_ek8
                            import hybrid_step3_patch_retriever as _s3ek8
                            _venv_ek8 = REPO / ".venv" / "Scripts" / "python.exe"
                            _st_rel_ek = str(_bk_lyr.get("state") or _bk_lyr.get("state_path") or _bk_lyr.get("patch") or "").split("#", 1)[0]
                            _st_p_ek = Path(_st_rel_ek)
                            if not _st_p_ek.is_absolute():
                                _st_p_ek = REPO / _st_rel_ek
                            if not _st_p_ek.is_file() and (REPO / "states" / "kontakt" / _st_p_ek.name).is_file():
                                _st_p_ek = REPO / "states" / "kontakt" / _st_p_ek.name
                            if not (_venv_ek8.is_file() and _st_p_ek.is_file() and _fe_midi_notes):
                                continue
                            _orig_l0_ek = dict((tr.get("layers") or [{}])[0])
                            _t_st_ek = int(_bk_lyr.get("transpose_st") or 0)
                            _pb_r_ek = max(0.5, float(_bk_lyr.get("pb_range", _orig_l0_ek.get("pb_range", 2.0)) or 2.0))
                            _eff_tun_ek = float(_tk_pre_tune_ct) + float(_bk_lyr.get("tuning_cents", _orig_l0_ek.get("tuning_cents", 0.0)) or 0.0)
                            _is_e6_ek = "electri6ity" in str(_st_p_ek.name).lower()
                            _det_st_ek = _s3ek8.compute_electri6ity_detune_shift(_fe_midi_notes, t_st=_t_st_ek, eff_tune_ct=_eff_tun_ek, pb_range=_pb_r_ek) if _is_e6_ek else 0
                            _t_st_ek_eff = _t_st_ek + _det_st_ek
                            _eff_tun_ek_eff = _eff_tun_ek - 100.0 * float(_det_st_ek)
                            _pb_val_ek = int(max(0, min(16383, round(8192.0 + (_eff_tun_ek_eff / (100.0 * _pb_r_ek)) * 8192.0))))
                            _vr_ek = _bk_lyr.get("vel_range")
                            _pmin_ek = int(_bk_lyr.get("note_min", 40 if _is_e6_ek else 0))
                            _pmax_ek = int(_bk_lyr.get("note_max", 86 if _is_e6_ek else 127))
                            _ek_notes = []
                            for _nt_ek in _fe_midi_notes:
                                _pk_ek = _s3ek8.fold_kontakt_playable_pitch(
                                    int(_nt_ek["pitch"]) + _t_st_ek_eff, is_electri6ity=_is_e6_ek, p_min=_pmin_ek, p_max=_pmax_ek,
                                )
                                if _pk_ek is not None:
                                    _ek_notes.append({
                                        "pitch": int(_pk_ek),
                                        "start": float(_nt_ek["start"]),
                                        "end": min(float(dur_s) - 0.02, float(_nt_ek["end"])),
                                        "vel": _s3ek8.apply_layer_vel_range(int(_nt_ek.get("vel", 90)), _vr_ek),
                                    })
                            _bk_mw = ipc_dir / f"{tk}_esc_k8_{_ci}.wav"
                            _ek_spec_p = ipc_dir / f"{tk}_esc_k8_{_ci}.json"
                            _ek_spec_p.write_text(
                                json.dumps({
                                    "state": str(_st_p_ek.resolve()),
                                    "dur_s": float(dur_s),
                                    "lookahead_comp_s": (0.032 if _is_e6_ek else 0.0),
                                    "treble_split_midi": (_s3ek8.ELECTRI6ITY_TREBLE_SPLIT_MIDI if _is_e6_ek else 0),
                                    "treble_boost_db": (_s3ek8.ELECTRI6ITY_TREBLE_PICKUP_BOOST_DB if _is_e6_ek else 0.0),
                                    "pb_val": int(_pb_val_ek),
                                    "notes": _ek_notes,
                                    "out_wav": str(_bk_mw),
                                }),
                                encoding="utf-8",
                            )
                            _wk_ek8 = _s3ek8.build_kontakt_isolated_worker_script(REPO, multi_job=False)
                            _sp_ek8.run(
                                [str(_venv_ek8), "-u", "-B", "-c", _wk_ek8, str(_ek_spec_p)],
                                check=True, timeout=360, stdout=_sp_ek8.DEVNULL, stderr=_sp_ek8.DEVNULL,
                            )
                            _bk_arr = fx.load_44k(_bk_mw)[:n_samples]
                            if len(_bk_arr) < n_samples:
                                _bk_arr = np.vstack([_bk_arr, np.zeros((n_samples - len(_bk_arr), 2))])
                            try:
                                _tmp_bc = _bk_cw.with_suffix(".wav.tmp")
                                shutil.copy2(_bk_mw, _tmp_bc)
                                _tmp_bc.replace(_bk_cw)
                            except Exception:
                                pass
                        else:
                            _orig_l0_e = dict((tr.get("layers") or [{}])[0])
                            _tmp_tr = copy.deepcopy(tr)
                            _apply_resolved_layer_to_track(_tmp_tr, _bk_lyr, tk, song_slug)
                            _esc_key_t = f"esc_{tk}"
                            _esc_rec_p = _esc_dir / f"esc_{tk}_{_ci}.json"
                            _esc_rm_p = _esc_out / "render_manifest.json"
                            _tmp_tr_e = dict(_tmp_tr)
                            _tmp_tr_e["key"] = _esc_key_t
                            _tmp_tr_e["midi"] = str(_mel_mid_p.resolve())
                            _esc_rec_p.write_text(json.dumps({"song_slug": f"{song_slug}__escalate", "tracks": [_tmp_tr_e]}, indent=2), encoding="utf-8")
                            _esc_rm_p.write_text(json.dumps({"duration_s": dur_s, "bpm": 115.0, "tracks": [{"key": _esc_key_t}]}, indent=2), encoding="utf-8")
                            _bk_mw = ipc_dir / f"{tk}_esc_{_ci}.wav"
                            for _esc_try in range(2):
                                try:
                                    _http_post_json(
                                        f"{live_host}/api/native/load_song",
                                        {
                                            "slug": f"{song_slug}__escalate",
                                            "sync": True,
                                            "force": True,
                                            "handoff_dir": str(_esc_handoff.resolve()),
                                            "out_dir": str(_esc_out.resolve()),
                                            "recipe_path": str(_esc_rec_p.resolve()),
                                        },
                                        timeout=180.0,
                                    )
                                    _rust_loaded = False
                                    _http_post_json(
                                        f"{live_host}/api/native/render_clip",
                                        {"track_key": _esc_key_t, "t_start": 0.0, "t_end": dur_s, "out_wav": str(_bk_mw), "midi_path": str(_mel_mid_p.resolve())},
                                        timeout=200.0,
                                    )
                                    break
                                except Exception as _esc_exc:
                                    if _esc_try == 0 and _is_host_disconnect_exc(_esc_exc) and _recycle_local_rust_host(
                                        live_host, reason=f"AutoEscalate disconnect on {tk} #{_ci}", allow_interactive_port=True
                                    ):
                                        _rust_loaded = False
                                        continue
                                    raise
                            _bk_arr = fx.load_44k(_bk_mw)[:n_samples]
                            if len(_bk_arr) < n_samples:
                                _bk_arr = np.vstack([_bk_arr, np.zeros((n_samples - len(_bk_arr), 2))])
                            try:
                                _tmp_bc = _bk_cw.with_suffix(".wav.tmp")
                                shutil.copy2(_bk_mw, _tmp_bc)
                                _tmp_bc.replace(_bk_cw)
                            except Exception:
                                pass
                        _bk_fe = _eval_dry_vst_fast(_bk_arr, _ref_fe, cand_layer=_bk_lyr)
                        print(
                            f"    [AutoEscalate #{_ci}] {tk} -> {_bk_lbl[:34]}: {'PASS' if _bk_fe['passed'] else 'FAIL'} | "
                            f"pen={_bk_fe['penalty']:.1f} (vs {_best_fe['penalty']:.1f}) | "
                            f"D1={_bk_fe['d1_clicks']} H1={'OK' if _bk_fe['h1_pass'] else 'FAIL'}(w={_bk_fe['h1_wrong']},m2={_bk_fe['h1_m2x']},miss={_bk_fe['h1_miss']},p05={_bk_fe.get('h1_p05', 0.0):.2f},minC={_bk_fe['h1_min']:.2f}) "
                            f"Tun={'OK' if _bk_fe.get('tun_ok', True) else 'FAIL'}(g={_bk_fe.get('tun_ct', 0.0):+.1f}ct,w16={_bk_fe.get('tun_w16', 0.0):.1f}ct,bad={_bk_fe.get('tun_bad16', 0)}) "
                            f"D2={_bk_fe['d2_spk']:.2f}x D2_b17={_bk_fe.get('d2_b17', 0.0):+.1f}dB DetExc={_bk_fe['det_exc']:+.1f}ct GritOk={_bk_fe.get('grit_ok', True)}(-{_bk_fe.get('grit_def_4s', 0.0):.1f}%) MidMiss={_bk_fe['mid_miss']*100:.1f}%",
                            flush=True,
                        )
                        # Hard non-regression & principled adoption rule (`_should_adopt_auto_escalate_candidate`):
                        _is_created_wt_bk = bool(_bk.get("is_created_wt") or _bk_lyr.get("created_wt") or "_created_wt.fxp" in str(_bk_lyr.get("patch", "")))
                        _adopted_now, _break_now = _should_adopt_auto_escalate_candidate(
                            _fe_cur, _best_fe, _bk_fe, is_created_wt=_is_created_wt_bk,
                        )
                        if _adopted_now:
                            _best_arr = _bk_arr
                            _best_fe = _bk_fe
                            _best_cand = _bk
                        if _break_now:
                            break
                        if not _bk_fe["passed"]:
                            _stop_esc, _stop_esc_why = _should_stop_auto_escalate_early(
                                _fe_cur,
                                _bk_fe,
                                is_created_wt=_is_created_wt_bk,
                                adopted_this_step=_adopted_now,
                            )
                            if _stop_esc:
                                print(
                                    f"    [AutoEscalate-EARLY-EXIT] {tk} after #{_ci} -> shaping directly ({_stop_esc_why})",
                                    flush=True,
                                )
                                break
                    _dry_fe_last = _best_fe
                    if _best_cand is not None:
                        arr = _best_arr
                        _apply_resolved_layer_to_track(tr, _best_cand["layer"], tk, song_slug)
                        _new_lbl = str(_best_cand.get("label", ""))
                        print(
                            f"  [AutoEscalate-ADOPTED] {tk}: {_cur_lbl} -> {_new_lbl} "
                            f"(full-song Dry-VST {'PASS' if _best_fe['passed'] else 'IMPROVED'}, pen {_fe_cur['penalty']:.1f}->{_best_fe['penalty']:.1f})",
                            flush=True,
                        )
                        # Persist escalated winner to resolved_recipe.json, caller recipe, & resolved_patch_cache.json
                        try:
                            _caller_recipe["tracks"] = copy.deepcopy(recipe.get("tracks", []))
                            (base_work_dir / "resolved_recipe.json").write_text(json.dumps(recipe, indent=2), encoding="utf-8")
                            _cp_e = base_work_dir / "resolved_patch_cache.json"
                            if _cp_e.is_file():
                                _cd_e = json.loads(_cp_e.read_text(encoding="utf-8"))
                                _ek_c = str(_esc_info.get("ckey", ""))
                                if _ek_c in _cd_e and isinstance(_cd_e[_ek_c], dict):
                                    _cd_e[_ek_c]["escalated_from"] = _cur_lbl
                                    _cd_e[_ek_c]["esc_v"] = 4
                                    _cd_e[_ek_c]["label"] = _new_lbl
                                    _cd_e[_ek_c]["layer"] = _best_cand["layer"]
                                    _cd_e[_ek_c]["layers"] = [_best_cand["layer"]]
                                    _cp_e.write_text(json.dumps(_cd_e, indent=2), encoding="utf-8")
                        except Exception:
                            pass
            except Exception as _fe_exc:
                print(f"  [DryVST-FastGate] WARN {tk}: {_fe_exc}", flush=True)

        # Stage A — 2c. Closed-Loop Per-Stem Dry-VST Micro-Tuning via MIDI Pitch Bend:
        # Eliminates intrinsic VST3 preset/oscillator/chorus tuning offsets AND tape-varispeed section
        # offsets (e.g. -46 ct beat-switch outros, +41.6 ct records) AT THE PLAYABLE MIDI SOURCE before
        # FX/MixOpt — works identically on BOTH pure-VST AND hybrid VST+SFZ stacks (Rust renders
        # `non_sfz_layers` cleanly, and `sfz_layers` at Stage A-4 inherits `_mel_mid_p` pitch bends!).
        if (
            non_sfz_layers
            and ref_arr is not None
            and _mel_mid_p is not None
            and _mel_mid_p.is_file()
            and float(np.sqrt(np.mean(arr ** 2) + 1e-18)) > 1e-6  # REDUCTION_OK: axis=samples+channels | risk=energy_only_silence_check | preserved=arr_untouched
        ):
            try:
                _ref_tm = ref_arr[:n_samples].mean(axis=1).astype(np.float32)
                _rnd_tm = arr[:n_samples].mean(axis=1).astype(np.float32)
                _, _, _flo_tm, _fhi_tm = adp.infer_acoustic_pitch_band(_ref_tm, RATE)
                _t_dry_ct, _t_dry_r = adp.measure_unwrapped_tuning_cents(
                    _ref_tm, _rnd_tm, RATE, f_lo=_flo_tm, f_hi=_fhi_tm, max_cents=50.0,
                )
                # Aligned directly with Gate 14 (r >= 0.40) with safety margin (0.36) + A4-peak vocal-sync check!
                _t_target_ct = _t_dry_ct if _t_dry_r >= 0.36 else 0.0
                _t_mode_a4 = False
                # For sparse/localized stems (e.g. swells active only in a few tiles), also inspect active 16 s tiles
                # using exact 1:1 `prepare_stem_contiguous_tiles` bounds (<6s tail merge) & Gate 14 -62 dB floor!
                def _contiguous_16s_bounds(_n_samp: int) -> list[tuple[int, int]]:
                    _ts = max(int(round(6.0 * RATE)), int(round(16.0 * RATE)))
                    _tail_min = int(round(6.0 * RATE))
                    _b: list[tuple[int, int]] = []
                    _p = 0
                    while _p < _n_samp:
                        _e = min(_n_samp, _p + _ts)
                        if _n_samp - _e < _tail_min and _e < _n_samp:
                            _e = _n_samp
                        _b.append((_p, _e))
                        _p = _e
                    return _b

                _t16_bounds = _contiguous_16s_bounds(n_samples)
                if abs(_t_target_ct) < 3.5:
                    _t_tiles: list[tuple[float, float]] = []
                    for _s0_t, _s1_t in _t16_bounds:
                        _rs_t = _ref_tm[_s0_t:_s1_t]
                        _ds_t = _rnd_tm[_s0_t:_s1_t]
                        _er_t = float(np.sqrt(np.mean(_rs_t ** 2) + 1e-18))
                        _ed_t = float(np.sqrt(np.mean(_ds_t ** 2) + 1e-18))
                        if max(_er_t, _ed_t) >= 0.0008 and min(_er_t, _ed_t) >= 3e-4:
                            _tc_t, _tr_t = adp.measure_unwrapped_tuning_cents(
                                _rs_t, _ds_t, RATE, f_lo=_flo_tm, f_hi=_fhi_tm, max_cents=50.0,
                            )
                            if _tr_t >= 0.38:
                                _t_tiles.append((_tc_t, _er_t))
                    if _t_tiles:
                        _ct_vals = np.array([z[0] for z in _t_tiles], dtype=np.float64)
                        _med_t_ct = float(np.median(_ct_vals))
                        if abs(_med_t_ct) >= 4.0 and float(np.mean(np.sign(_ct_vals) == np.sign(_med_t_ct))) >= 0.60:
                            _t_target_ct = _med_t_ct
                            _t_dry_r = max(_t_dry_r, 0.45)
                # Direct unwrapped-tuning alignment ONLY (never let noisy wrapped A4 peak estimators falsely
                # detune an already in-tune VST preset!). Trigger at >= 2.5 ct so marginal +3 ct presets
                # (whose worst tile hits +18 ct) lock tightly to 0.0 ct!
                _best_pb_d = 0
                _ct_per_pb_cal: float | None = _pre_esc_ct_per_pb_cal
                _tune_loaded_1tr = False
                _tune_dir = base_work_dir / "_patch_tune"
                _tune_key_t = f"tune_{tk}"
                _tuned_mid_p = base_work_dir / "calibrated_midi" / f"{tk}_tuned.mid"
                _pb_rng_t = float(((tr.get("layers") or [{}])[0]).get("pb_range", 2.0) or 2.0)
                _cur_l0_post_esc = (tr.get("layers") or [{}])[0] if isinstance(tr.get("layers"), list) and tr.get("layers") else {}
                _cur_l0_post_sig = (
                    str(_cur_l0_post_esc.get("engine", "")).lower(),
                    str(_cur_l0_post_esc.get("patch", "")).strip(),
                )
                _already_pre_microtuned = (_pre_esc_microtuned_l0_sig is not None and _pre_esc_microtuned_l0_sig == _cur_l0_post_sig)
                _tm_loaded_events: tuple[Any, ...] | None = None

                def _ensure_tm_events():
                    nonlocal _tm_loaded_events
                    if _tm_loaded_events is None:
                        _ns_e, _pbs_e, _ccs_e, _tpb_e, _tmp_e = amp._load_midi_full_events(_mel_mid_p)
                        _ch_e, _prog_e = amp._detect_midi_channel_and_program(_mel_mid_p)
                        _tm_loaded_events = (_ns_e, _pbs_e, _ccs_e, _tpb_e, _tmp_e, _ch_e, _prog_e)
                    return _tm_loaded_events

                def _bounce_tuned_mid(_t_mid_p: Path, _tag: str) -> np.ndarray:
                    nonlocal _tune_loaded_1tr, _rust_loaded
                    _t_ck = {
                        "v": 1, "kind": "melodic_tuned_dry", "tk": tk,
                        "layers": _m_layers_sig, "cur_l0": (tr.get("layers") or [{}])[0],
                        "n_samples": n_samples,
                    }
                    _t_sha = _dry_cache_sha16(_t_ck, _t_mid_p)
                    _t_cw = dry_cache_dir / f"{tk}_tune_{_t_sha}.wav"
                    if _t_cw.is_file() and sf.info(_t_cw).frames >= n_samples:
                        return fx.load_44k(_t_cw)[:n_samples]
                    _out_tw = ipc_dir / f"{tk}_tune_{_tag}.wav"
                    if _rust_loaded:
                        _rust_render_clip_resilient(
                            {"track_key": tk, "t_start": 0.0, "t_end": dur_s, "out_wav": str(_out_tw), "midi_path": str(_t_mid_p.resolve())},
                            timeout=200.0,
                        )
                    else:
                        if not _tune_loaded_1tr:
                            _tune_dir.mkdir(parents=True, exist_ok=True)
                            _th = _tune_dir / "handoff"
                            _to = _tune_dir / "out"
                            _th.mkdir(parents=True, exist_ok=True)
                            _to.mkdir(parents=True, exist_ok=True)
                            _tr_t1 = copy.deepcopy(tr)
                            _tr_t1["layers"] = [
                                _ly for _ly in (_tr_t1.get("layers") or [])
                                if str(_ly.get("engine", "")).lower() != "sfz"
                            ]
                            _tr_t1["key"] = _tune_key_t
                            _tr_t1["midi"] = str(_t_mid_p.resolve())
                            _t_rec_p = _tune_dir / f"tune_{tk}.json"
                            _t_rec_p.write_text(json.dumps({"song_slug": f"{song_slug}__tune", "tracks": [_tr_t1]}, indent=2), encoding="utf-8")
                            (_to / "render_manifest.json").write_text(json.dumps({"duration_s": dur_s, "bpm": 115.0, "tracks": [{"key": _tune_key_t}]}, indent=2), encoding="utf-8")
                            for _t1_try in range(2):
                                try:
                                    _http_post_json(
                                        f"{live_host}/api/native/load_song",
                                        {
                                            "slug": f"{song_slug}__tune", "sync": True, "force": True,
                                            "handoff_dir": str(_th.resolve()), "out_dir": str(_to.resolve()),
                                            "recipe_path": str(_t_rec_p.resolve()),
                                        },
                                        timeout=180.0,
                                    )
                                    break
                                except Exception as _t1_exc:
                                    if _t1_try == 0 and _is_host_disconnect_exc(_t1_exc) and _recycle_local_rust_host(
                                        live_host, reason=f"tune load_song disconnect on {tk}", allow_interactive_port=True
                                    ):
                                        continue
                                    raise
                            _rust_loaded = False
                            _tune_loaded_1tr = True
                        _http_post_json(
                            f"{live_host}/api/native/render_clip",
                            {"track_key": _tune_key_t, "t_start": 0.0, "t_end": dur_s, "out_wav": str(_out_tw), "midi_path": str(_t_mid_p.resolve())},
                            timeout=200.0,
                        )
                    _ta = fx.load_44k(_out_tw)[:n_samples]
                    if len(_ta) < n_samples:
                        _ta = np.vstack([_ta, np.zeros((n_samples - len(_ta), 2))])
                    try:
                        _tmp_tc = _t_cw.with_suffix(".wav.tmp")
                        shutil.copy2(_out_tw, _tmp_tc)
                        _tmp_tc.replace(_t_cw)
                    except Exception:
                        pass
                    return _ta

                if (not _already_pre_microtuned) and _t_dry_r >= 0.36 and 2.5 <= abs(_t_target_ct) <= 55.0:
                    _ns_tm, _pbs_tm, _ccs_tm, _tpb_tm, _tmp_tm, _ch_tm, _prog_tm = _ensure_tm_events()

                    def _write_shifted_pb_midi(_dst_p: Path, _pb_delta_v: int) -> None:
                        _new_pbs: list[tuple[float, int]] = []
                        _has_t0 = False
                        for _pt, _pv in _pbs_tm:
                            _nv = int(np.clip(int(_pv) + int(_pb_delta_v), -8192, 8191))
                            if _pt <= 0.01:
                                _has_t0 = True
                            _new_pbs.append((float(_pt), _nv))
                        if not _has_t0:
                            _new_pbs.insert(0, (0.0, int(np.clip(int(_pb_delta_v), -8192, 8191))))
                        amp.write_midi_notes(
                            _dst_p, _ns_tm, pitch_bends=_new_pbs, ccs=_ccs_tm,
                            tpb=_tpb_tm, tempo=_tmp_tm, channel=_ch_tm,
                            backup_orig=False, program=_prog_tm,
                        )

                    def _meas_ct(_cand_a: np.ndarray) -> float:
                        _cm_a = _cand_a[:n_samples].mean(axis=1).astype(np.float32)
                        _c_g, _r_g = adp.measure_unwrapped_tuning_cents(_ref_tm, _cm_a, RATE, f_lo=_flo_tm, f_hi=_fhi_tm, max_cents=50.0)
                        if _r_g >= 0.36 and abs(_t_dry_ct) >= 3.5:
                            return float(_c_g)
                        # Measure on the same active 16 s tiles when triggered by tile median
                        _vals2: list[float] = []
                        for _s0_t, _s1_t in _t16_bounds:
                            _er2 = float(np.sqrt(np.mean(_ref_tm[_s0_t:_s1_t] ** 2) + 1e-18))
                            _ed2 = float(np.sqrt(np.mean(_cm_a[_s0_t:_s1_t] ** 2) + 1e-18))
                            if max(_er2, _ed2) >= 0.0008 and min(_er2, _ed2) >= 3e-4:
                                _tc2, _tr2 = adp.measure_unwrapped_tuning_cents(_ref_tm[_s0_t:_s1_t], _cm_a[_s0_t:_s1_t], RATE, f_lo=_flo_tm, f_hi=_fhi_tm, max_cents=50.0)
                                if _tr2 >= 0.38:
                                    _vals2.append(float(_tc2))
                        return float(np.median(_vals2)) if _vals2 else float(_c_g)

                    _tuned_mid_p.parent.mkdir(parents=True, exist_ok=True)
                    _pb_d1 = int(round((-_t_target_ct / (_pb_rng_t * 100.0)) * 8192.0))
                    _write_shifted_pb_midi(_tuned_mid_p, _pb_d1)
                    _arr_t1 = _bounce_tuned_mid(_tuned_mid_p, "p1")
                    _ct_1 = _meas_ct(_arr_t1)
                    _best_t_arr, _best_t_ct, _best_pb_d = arr, _t_target_ct, 0
                    if abs(_ct_1) < abs(_best_t_ct) - 1.5:
                        _best_t_arr, _best_t_ct, _best_pb_d = _arr_t1, _ct_1, _pb_d1
                    # 1-step secant calibration if VST3 patch had a different internal pitch-bend range (e.g. 7st or 12st)
                    _delta_ct = _ct_1 - _t_target_ct
                    if abs(_delta_ct) >= 2.0 and _pb_d1 != 0:
                        _ct_per_pb_cal = float(_delta_ct / float(_pb_d1))
                    if abs(_delta_ct) >= 2.0 and abs(_ct_1) >= 3.5 and _pb_d1 != 0:
                        _ct_per_pb = _delta_ct / float(_pb_d1)
                        _pb_d2 = int(np.clip(round(_pb_d1 - (_ct_1 / _ct_per_pb)), -4096, 4096))
                        if abs(_pb_d2 - _pb_d1) >= 16 and _pb_d2 != 0:
                            _write_shifted_pb_midi(_tuned_mid_p, _pb_d2)
                            _arr_t2 = _bounce_tuned_mid(_tuned_mid_p, "p2")
                            _ct_2 = _meas_ct(_arr_t2)
                            if abs(_ct_2) < abs(_best_t_ct) - 1.0:
                                _best_t_arr, _best_t_ct, _best_pb_d = _arr_t2, _ct_2, _pb_d2
                            else:
                                _write_shifted_pb_midi(_tuned_mid_p, _best_pb_d)
                    if _best_pb_d != 0:
                        arr = _best_t_arr
                        _mel_mid_p = _tuned_mid_p
                        if calibrated_midi_map is not None:
                            calibrated_midi_map[tk] = _tuned_mid_p
                        print(
                            f"  [DryVST-MicroTune] {tk:26s}: {_t_target_ct:+.1f}ct -> {_best_t_ct:+.1f}ct "
                            f"(pb_delta={_best_pb_d:+d} @ {_pb_rng_t:.1f}st, band={_flo_tm:.0f}-{_fhi_tm:.0f}Hz)",
                            flush=True,
                        )
                    else:
                        print(
                            f"  [DryVST-MicroTune] {tk:26s}: skipped (raw={_t_target_ct:+.1f}ct, p1={_ct_1:+.1f}ct, no PB improvement)",
                            flush=True,
                        )

                # Stage A — 2d. Layer-3 Per-Section Vintage Tape/Synth Pitch-Drift MIDI Pitch-Bend Tracking:
                # Some vintage analog/tape stems swing +-20..35 ct across sections (e.g. +24 ct in chorus, -12 ct in outro)
                # so no fixed global tuning offset can keep every 16 s tile inside Gate 14's +-16 ct / Cat-12 6.0 ct limit.
                # Uses exact 1:1 `prepare_stem_contiguous_tiles` bounds (<6s tail merge) & Gate 14 -62 dB floor (`rms >= 0.0008`)!
                _rnd_sec = arr[:n_samples].mean(axis=1).astype(np.float32)
                _tile_errs: list[tuple[int, int, float, float]] = []
                for _s0_s, _s1_s in _t16_bounds:
                    _rs_s = _ref_tm[_s0_s:_s1_s]
                    _ds_s = _rnd_sec[_s0_s:_s1_s]
                    _er_s = float(np.sqrt(np.mean(_rs_s ** 2) + 1e-18))
                    _ed_s = float(np.sqrt(np.mean(_ds_s ** 2) + 1e-18))
                    if max(_er_s, _ed_s) >= 0.0008 and min(_er_s, _ed_s) >= 3e-4:
                        _tc_s, _tr_s = adp.measure_unwrapped_tuning_cents(_rs_s, _ds_s, RATE, f_lo=_flo_tm, f_hi=_fhi_tm, max_cents=90.0)
                        if _tr_s >= 0.40:
                            _tile_errs.append((_s0_s, _s1_s, float(_tc_s), float(_tr_s)))
                _worst_tile_before = max((abs(z[2]) for z in _tile_errs), default=0.0)
                if _tile_errs and _worst_tile_before >= 6.0:
                    _ns_tm, _pbs_tm, _ccs_tm, _tpb_tm, _tmp_tm, _ch_tm, _prog_tm = _ensure_tm_events()
                    _slope_pb = _ct_per_pb_cal if (_ct_per_pb_cal is not None and abs(_ct_per_pb_cal) >= 1e-4) else ((_pb_rng_t * 100.0) / 8192.0)
                    # Build per-tile INCREMENTAL PB deltas (piecewise constant inside each 16 s tile -> zero
                    # mid-tile glide, preserving any existing t=0 PreEsc/song baseline PB & mid-song jumps!).
                    _tile_dpb_list: list[tuple[float, float, int]] = []
                    for _s0_s, _s1_s, _tc_s, _tr_s in _tile_errs:
                        _adj_ct = float(np.clip(_tc_s, -75.0, 75.0)) if abs(_tc_s) >= 5.0 else 0.0
                        _dpb_t = int(round(-_adj_ct / _slope_pb))
                        _tile_dpb_list.append((_s0_s / float(RATE), _s1_s / float(RATE), _dpb_t))

                    _sec_pbs = _build_section_tuned_pitch_bends(_pbs_tm, _best_pb_d, _tile_dpb_list)
                    _sec_mid_p = base_work_dir / "calibrated_midi" / f"{tk}_sec_tuned.mid"
                    _sec_mid_p.parent.mkdir(parents=True, exist_ok=True)
                    amp.write_midi_notes(
                        _sec_mid_p, _ns_tm, pitch_bends=_sec_pbs, ccs=_ccs_tm,
                        tpb=_tpb_tm, tempo=_tmp_tm, channel=_ch_tm,
                        backup_orig=False, program=_prog_tm,
                    )
                    _arr_sec = _bounce_tuned_mid(_sec_mid_p, "sec")
                    _rnd_sec_after = _arr_sec[:n_samples].mean(axis=1).astype(np.float32)
                    _before_abs_errs: list[float] = [abs(float(z[2])) for z in _tile_errs]
                    _after_abs_errs: list[float] = []
                    for _s0_s, _s1_s, _tc_b, _ in _tile_errs:
                        _tc_a, _tr_a = adp.measure_unwrapped_tuning_cents(_ref_tm[_s0_s:_s1_s], _rnd_sec_after[_s0_s:_s1_s], RATE, f_lo=_flo_tm, f_hi=_fhi_tm, max_cents=90.0)
                        if _tr_a >= 0.40:
                            _after_abs_errs.append(abs(float(_tc_a)))
                        else:
                            _after_abs_errs.append(max(abs(float(_tc_a)), abs(float(_tc_b))))
                    _worst_tile_after = max(_after_abs_errs, default=_worst_tile_before)
                    _sec_trem_bad = False
                    try:
                        _ref_tr_sc = bool((fx.detect_stem_fx_profile(ref_arr[:n_samples], RATE).get("tremolo") or {}).get("present", False))
                        if not _ref_tr_sc:
                            _cand_tr_sc = (fx.detect_stem_fx_profile(_arr_sec[:n_samples], RATE).get("tremolo") or {})
                            if bool(_cand_tr_sc.get("present", False)) or (
                                float(_cand_tr_sc.get("peak_ratio", 0.0) or 0.0) >= 5.0
                                and float(_cand_tr_sc.get("depth_db", 0.0) or 0.0) >= 1.95
                            ):
                                _sec_trem_bad = True
                    except Exception:
                        _sec_trem_bad = False
                    _sec_ok, _sec_diag = _should_accept_section_tune(
                        _before_abs_errs, _after_abs_errs, sec_trem_bad=_sec_trem_bad,
                    )
                    if _sec_ok:
                        arr = _arr_sec
                        _mel_mid_p = _sec_mid_p
                        if calibrated_midi_map is not None:
                            calibrated_midi_map[tk] = _sec_mid_p
                        print(
                            f"  [DryVST-SectionTune] {tk:24s}: worst_16s_tile {_worst_tile_before:.1f}ct -> {_worst_tile_after:.1f}ct "
                            f"(bad16 {_sec_diag['n_bad_before']}->{_sec_diag['n_bad_after']}, med {_sec_diag['med_before']:.1f}->{_sec_diag['med_after']:.1f}ct, "
                            f"{len(_tile_dpb_list)} tiles tracked via MIDI PB @ slope={_slope_pb:.4f}ct/pb)",
                            flush=True,
                        )
                    else:
                        print(
                            f"  [DryVST-SectionTune] {tk:24s}: skipped (worst_16s {_worst_tile_before:.1f}ct -> {_worst_tile_after:.1f}ct, "
                            f"bad16 {_sec_diag['n_bad_before']}->{_sec_diag['n_bad_after']}, regG14={_sec_diag['n_regressed_g14']}, "
                            f"med {_sec_diag['med_before']:.1f}->{_sec_diag['med_after']:.1f}ct)",
                            flush=True,
                        )
            except Exception as _mt_exc:
                print(f"  [DryVST-MicroTune] WARN {tk}: {_mt_exc}", flush=True)
                if _is_host_disconnect_exc(_mt_exc):
                    _rust_loaded = False
                    _recycle_local_rust_host(
                        live_host,
                        reason=f"DryVST-MicroTune post-crash safety reset on {tk}",
                        allow_interactive_port=True,
                    )

        # Stage A — 2d. Closed-Loop Post-Dry-Bounce Extra-Note Pruner:
        # After the dry VST timbre & micro-tuning are locked, compare the actual rendered dry bounce
        # note-by-note against `stems_dry` at each note's narrowband `f0` (+-38 ct). Prunes verified
        # extra notes (Rend > Ref + 11 dB while Ref has no fundamental) & trims phantom tails, then
        # re-bounces JUST this 1 stem under a strict H1 + CQT84 non-regression guard!
        if (
            non_sfz_layers
            and (not sfz_layers)
            and ref_arr is not None
            and _mel_mid_p is not None
            and _mel_mid_p.is_file()
            and float(np.sqrt(np.mean(arr ** 2) + 1e-18)) > 1e-6  # REDUCTION_OK: axis=samples+channels | risk=energy-only silence check | preserved=arr untouched
        ):
            try:
                _ref_pr_p = handoff / "stems_dry" / f"{tk}.wav"
                _ref_pr_arr = fx.load_44k(_ref_pr_p)[:n_samples] if _ref_pr_p.is_file() else ref_arr[:n_samples]
                if len(_ref_pr_arr) < n_samples:
                    _ref_pr_arr = np.vstack([_ref_pr_arr, np.zeros((n_samples - len(_ref_pr_arr), 2))])
                _pruned_mp = base_work_dir / "calibrated_midi" / f"{tk}_post_pruned.mid"
                _pruned_mp.parent.mkdir(parents=True, exist_ok=True)
                _pr_rep = amp.prune_verified_extra_notes_post_bounce(
                    _mel_mid_p, _ref_pr_arr, arr[:n_samples], _pruned_mp, sr=RATE,
                )
                if _pr_rep.get("modified") and _pruned_mp.is_file():
                    _pr_ck = {
                        "v": 1, "kind": "melodic_pruned_dry", "tk": tk,
                        "layers": _m_layers_sig, "cur_l0": (tr.get("layers") or [{}])[0],
                        "n_samples": n_samples,
                    }
                    _pr_sha = _dry_cache_sha16(_pr_ck, _pruned_mp)
                    _pr_cw = dry_cache_dir / f"{tk}_pruned_{_pr_sha}.wav"
                    if _pr_cw.is_file() and sf.info(_pr_cw).frames >= n_samples:
                        _arr_pr = fx.load_44k(_pr_cw)[:n_samples]
                    else:
                        _out_prw = ipc_dir / f"{tk}_post_pruned.wav"
                        if _rust_loaded:
                            _rust_render_clip_resilient(
                                {"track_key": tk, "t_start": 0.0, "t_end": dur_s, "out_wav": str(_out_prw), "midi_path": str(_pruned_mp.resolve())},
                                timeout=200.0,
                            )
                        else:
                            _pr_dir = base_work_dir / "_patch_prune"
                            _pr_h = _pr_dir / "handoff"
                            _pr_o = _pr_dir / "out"
                            _pr_h.mkdir(parents=True, exist_ok=True)
                            _pr_o.mkdir(parents=True, exist_ok=True)
                            _pr_key = f"prune_{tk}"
                            _pr_tr = copy.deepcopy(tr)
                            _pr_tr["key"] = _pr_key
                            _pr_tr["midi"] = str(_pruned_mp.resolve())
                            _pr_rec_p = _pr_dir / f"prune_{tk}.json"
                            _pr_rec_p.write_text(json.dumps({"song_slug": f"{song_slug}__prune", "tracks": [_pr_tr]}, indent=2), encoding="utf-8")
                            (_pr_o / "render_manifest.json").write_text(json.dumps({"duration_s": dur_s, "bpm": 115.0, "tracks": [{"key": _pr_key}]}, indent=2), encoding="utf-8")
                            _http_post_json(
                                f"{live_host}/api/native/load_song",
                                {
                                    "slug": f"{song_slug}__prune", "sync": True, "force": True,
                                    "handoff_dir": str(_pr_h.resolve()), "out_dir": str(_pr_o.resolve()),
                                    "recipe_path": str(_pr_rec_p.resolve()),
                                },
                                timeout=180.0,
                            )
                            _rust_loaded = False
                            _http_post_json(
                                f"{live_host}/api/native/render_clip",
                                {"track_key": _pr_key, "t_start": 0.0, "t_end": dur_s, "out_wav": str(_out_prw), "midi_path": str(_pruned_mp.resolve())},
                                timeout=200.0,
                            )
                        _arr_pr = fx.load_44k(_out_prw)[:n_samples]
                        if len(_arr_pr) < n_samples:
                            _arr_pr = np.vstack([_arr_pr, np.zeros((n_samples - len(_arr_pr), 2))])
                        try:
                            _tmp_pc = _pr_cw.with_suffix(".wav.tmp")
                            shutil.copy2(_out_prw, _tmp_pc)
                            _tmp_pc.replace(_pr_cw)
                        except Exception:
                            pass
                    # Strict H1 + CQT84 non-regression verification before adopting pruned MIDI!
                    _rf_pm = ref_arr[:n_samples].mean(axis=1).astype(np.float64)
                    _rr_pm = float(np.sqrt(np.mean(_rf_pm ** 2) + 1e-18))

                    def _eval_pr_h1(_cand_a: np.ndarray, _mid_p: Path) -> tuple[dict[str, Any], float]:
                        _cm_p = _cand_a[:n_samples].mean(axis=1).astype(np.float64)
                        _al_p, _ = apm.auto_align_stem_lag(
                            np.column_stack([_cm_p, _cm_p]), np.column_stack([_rf_pm, _rf_pm]),
                            sr=int(RATE), max_lag_ms=60.0, min_improve=0.005,
                        )
                        _cm_n = _al_p[:, 0] * (_rr_pm / max(float(np.sqrt(np.mean(_al_p[:, 0] ** 2) + 1e-18)), 1e-7))
                        _mnp = amp.parse_midi_notes(_mid_p)
                        _mnp = _mnp[0] if isinstance(_mnp, tuple) else _mnp
                        _h1p = adp.audit_bar_level_harmony_h1(
                            _rf_pm, _cm_n, RATE, ref_mix_mono=orig_mix_mono,
                            is_bass=("bass" in tk.lower()), dry_mode=True, midi_notes=_mnp,
                        )
                        _sc_p = score_audition_clip_physics(_cand_a[:n_samples], _ref_pr_arr[:n_samples], sr=RATE, mert_cos=None)
                        return _h1p, float(_sc_p.get("cqt84_cos", 0.0))

                    _h1_b, _cqt_b = _eval_pr_h1(arr, _mel_mid_p)
                    _h1_a, _cqt_a = _eval_pr_h1(_arr_pr, _pruned_mp)
                    _wb, _m2b, _msb, _p05b = int(_h1_b.get("wrong_tone_events", 0)), int(_h1_b.get("cross_oct_m2_events", 0)), int(_h1_b.get("missing_tone_events", 0)), float(_h1_b.get("p05_1s_chroma_cos", 0.0))
                    _wa, _m2a, _msa, _p05a = int(_h1_a.get("wrong_tone_events", 0)), int(_h1_a.get("cross_oct_m2_events", 0)), int(_h1_a.get("missing_tone_events", 0)), float(_h1_a.get("p05_1s_chroma_cos", 0.0))
                    _pr_improved = (
                        ((_wa + _m2a) < (_wb + _m2b))
                        or (_cqt_a >= _cqt_b + 0.006)
                        or (_p05a >= _p05b + 0.010)
                        or (bool(_h1_a.get("passed", False)) and not bool(_h1_b.get("passed", False)))
                    )
                    _pr_safe = (_msa <= _msb + 1) and (_cqt_a >= _cqt_b - 0.012) and (_wa <= _wb)
                    if _pr_improved and _pr_safe:
                        arr = _arr_pr
                        _mel_mid_p = _pruned_mp
                        if calibrated_midi_map is not None:
                            calibrated_midi_map[tk] = _pruned_mp
                        _prune_stats_last = {"pruned_notes": int(_pr_rep["pruned"]), "trimmed_notes": int(_pr_rep["trimmed"])}
                        if _dry_fe_last is not None:
                            _dry_fe_last = dict(_dry_fe_last)
                            _dry_fe_last["h1_pass"] = bool(_h1_a.get("passed", _dry_fe_last.get("h1_pass", True)))
                            _dry_fe_last["h1_wrong"] = _wa
                            _dry_fe_last["h1_m2x"] = _m2a
                            _dry_fe_last["h1_miss"] = _msa
                            _dry_fe_last["cqt84"] = round(_cqt_a, 3)
                        print(
                            f"  [PostBounce-ExtraNotePrune] {tk:24s}: ADOPTED (-{_pr_rep['pruned']} extra, {_pr_rep['trimmed']} trimmed | "
                            f"{_pr_rep['n_before']}->{_pr_rep['n_after']}) | H1 w={_wb}->{_wa} m2={_m2b}->{_m2a} miss={_msb}->{_msa} cqt={_cqt_b:.3f}->{_cqt_a:.3f}",
                            flush=True,
                        )
                    else:
                        print(
                            f"  [PostBounce-ExtraNotePrune] {tk:24s}: SKIPPED (-{_pr_rep['pruned']}/{_pr_rep['trimmed']}) | "
                            f"H1 w={_wb}->{_wa} m2={_m2b}->{_m2a} miss={_msb}->{_msa} cqt={_cqt_b:.3f}->{_cqt_a:.3f}",
                            flush=True,
                        )
            except Exception as _pr_exc:
                print(f"  [PostBounce-ExtraNotePrune] WARN {tk}: {_pr_exc}", flush=True)

        # Stage A — 3. Automatic #3 Playable Multisample SFZ Basis Upgrade for Out-of-Library Synths:
        # When a generic synth layer (`surge` / `__INIT__`) has poor dry timbre/chord parity against
        # `stems_dry` (e.g. a unique vintage analog brass/pluck synth not modeled by classic sawtooth),
        # automatically extracts a real playable DAW-portable `.sfz` multisample instrument from clean
        # notes, renders the MIDI through `sfz_melodic_engine`, and adopts it (or a clean hybrid blend)
        # ONLY if it objectively beats the stock VST on dry Bark + 20 ms envelope + 1 s chroma fidelity!
        _auto_sfz_en = bool(tr.get("auto_multisample_sfz", recipe.get("auto_multisample_sfz", True)))
        _has_synth_init = (tk in _orig_generic_keys) or any(
            str(l.get("engine", "")).lower() == "surge" or str(l.get("patch", "")) == "__INIT__"
            for l in non_sfz_layers
        )
        if (
            _auto_sfz_en
            and (not sfz_layers)
            and (not kontakt_layers)
            and _has_synth_init
            and ("bass" not in tk.lower())
            and ref_arr is not None
            and _mel_mid_p is not None
            and _mel_mid_p.is_file()
        ):
            try:
                _ref_dry_sfz_p = handoff / "stems_dry" / f"{tk}.wav"
                _ref_basis = fx.load_44k(_ref_dry_sfz_p)[:n_samples] if _ref_dry_sfz_p.is_file() else ref_arr
                if len(_ref_basis) < n_samples:
                    _ref_basis = np.vstack([_ref_basis, np.zeros((n_samples - len(_ref_basis), 2))])
                # If UVR Stage-3 drying stripped genuine >=4 kHz shimmer texture by >= 5 dB vs wet stem
                # (e.g. airy high-register shimmer drones/chimes), extract SFZ multisamples from wet ref!
                if ref_arr is not None and _ref_dry_sfz_p.is_file():
                    _hf_dry = fx.filt_band(_ref_basis, hpf=4000.0, lpf=16000.0, order=2, sr=RATE)
                    _hf_wet = fx.filt_band(ref_arr[:n_samples], hpf=4000.0, lpf=16000.0, order=2, sr=RATE)
                    _e_hd = float(np.mean(_hf_dry ** 2)) + 1e-18
                    _e_hw = float(np.mean(_hf_wet ** 2)) + 1e-18
                    _e_wd = float(np.mean(_ref_basis ** 2)) + 1e-18
                    _e_ww = float(np.mean(ref_arr[:n_samples] ** 2)) + 1e-18
                    if (_e_hw / _e_ww) >= 0.04 and (10.0 * math.log10((_e_hw / _e_ww) / max(_e_hd / _e_wd, 1e-9))) >= 4.5:
                        _ref_basis = ref_arr[:n_samples].copy()

                def _score_dry_basis(cand_st: np.ndarray, ref_st: np.ndarray) -> tuple[float, float, float]:
                    from scipy.signal import stft as _stft_b
                    cm = 0.5 * (cand_st[:, 0] + cand_st[:, 1])
                    rm = 0.5 * (ref_st[:, 0] + ref_st[:, 1])
                    rc = float(np.sqrt(np.mean(cm * cm) + 1e-18))
                    rr_s = float(np.sqrt(np.mean(rm * rm) + 1e-18))
                    if rc < 1e-6 or rr_s < 1e-6:
                        return 99.0, 0.0, 0.0
                    cm = cm * (rr_s / rc)
                    # Fast 20 ms RMS correlation
                    b20 = max(64, int(round(0.020 * RATE)))
                    n20 = len(rm) // b20
                    er = np.sqrt(np.mean(rm[: n20 * b20].reshape(n20, b20) ** 2, axis=1) + 1e-14)
                    ec = np.sqrt(np.mean(cm[: n20 * b20].reshape(n20, b20) ** 2, axis=1) + 1e-14)
                    act20 = er > max(1e-4, float(np.percentile(er, 95)) * 0.08)
                    if int(np.sum(act20)) >= 8:
                        a0 = er[act20] - np.mean(er[act20])
                        b0 = ec[act20] - np.mean(ec[act20])
                        env_r = float(np.dot(a0, b0) / (np.linalg.norm(a0) * np.linalg.norm(b0) + 1e-12))
                    else:
                        env_r = 0.0
                    # Perceptual 24-band Zwicker Bark log-spectral L1 on audible bands (ZERO linear-bin ultrasonic
                    # noise-floor dilution!) + 12-bin chroma cosine on active frames (65-4200 Hz).
                    f_b, _, Zr = _stft_b(rm.astype(np.float32), fs=RATE, nperseg=2048, noverlap=1024)
                    _, _, Zc = _stft_b(cm.astype(np.float32), fs=RATE, nperseg=2048, noverlap=1024)
                    Pr = (Zr.real ** 2 + Zr.imag ** 2)
                    Pc = (Zc.real ** 2 + Zc.imag ** 2)
                    m_sp = (f_b >= 100.0) & (f_b <= 15000.0)
                    ef_r = Pr[m_sp].sum(axis=0)
                    act_f = ef_r > max(1e-10, float(np.percentile(ef_r, 95)) * 0.04)
                    if int(np.sum(act_f)) < 4:
                        return 99.0, env_r, 0.0
                    _BARK_SB = (
                        20.0, 100.0, 200.0, 300.0, 400.0, 510.0, 630.0, 770.0, 920.0, 1080.0, 1270.0,
                        1480.0, 1720.0, 2000.0, 2320.0, 2700.0, 3150.0, 3700.0, 4400.0, 5300.0, 6400.0,
                        7700.0, 9500.0, 12000.0, 15500.0,
                    )
                    Pr_a_sb = Pr[:, act_f]
                    Pc_a_sb = Pc[:, act_f]
                    br_sb = np.zeros((24, Pr_a_sb.shape[1]), dtype=np.float64)
                    bc_sb = np.zeros((24, Pc_a_sb.shape[1]), dtype=np.float64)
                    for _bi_sb in range(24):
                        _mb_sb = (f_b >= _BARK_SB[_bi_sb]) & (f_b < _BARK_SB[_bi_sb + 1])
                        if np.any(_mb_sb):
                            br_sb[_bi_sb] = Pr_a_sb[_mb_sb].sum(axis=0)
                            bc_sb[_bi_sb] = Pc_a_sb[_mb_sb].sum(axis=0)
                    fl_v = max(float(np.max(br_sb)) * 1e-5, 1e-14)
                    br_db_sb = 10.0 * np.log10(br_sb + fl_v)
                    bc_db_sb = 10.0 * np.log10(bc_sb + fl_v)
                    _aud_sb = (br_db_sb > (float(np.max(br_db_sb)) - 36.0)) | (bc_db_sb > (float(np.max(br_db_sb)) - 36.0))
                    spec_l1 = float(np.mean(np.abs(br_db_sb[_aud_sb] - bc_db_sb[_aud_sb]))) if np.any(_aud_sb) else float(np.mean(np.abs(br_db_sb - bc_db_sb)))
                    # 12-bin chroma cosine on active frames (65-4200 Hz so high-register shimmers are scored accurately!)
                    C_b = np.zeros((12, len(f_b)), dtype=np.float32)
                    for fi, fv in enumerate(f_b):
                        if 65.0 <= fv <= 4200.0:
                            pc = int(round(69.0 + 12.0 * math.log2(float(fv) / 440.0))) % 12
                            C_b[pc, fi] = 1.0
                    cr_v = (C_b @ Pr[:, act_f])
                    cc_v = (C_b @ Pc[:, act_f])
                    dots = np.sum(cr_v * cc_v, axis=0)
                    nrms = np.linalg.norm(cr_v, axis=0) * np.linalg.norm(cc_v, axis=0) + 1e-12
                    ch_cos = float(np.median(dots / nrms))
                    return spec_l1, env_r, ch_cos

                import perceptual_timbre_pro as _ptp_asfz
                _vst_l1, _vst_env, _vst_ch = _score_dry_basis(arr, _ref_basis)
                _vst_pt = _ptp_asfz.compute_perceptual_timbre_metrics(arr, _ref_basis, sr=RATE, use_mert=True)
                _vst_mert = float(_vst_pt.get("mert_cos", -1.0))
                _vst_mfcc = float(_vst_pt.get("mfcc_cos", 0.0))
                _vst_onset = float(_vst_pt.get("onset_r", 0.0))
                # Unlock AutoSFZ Sound Creation whenever DryVST-FastGate failed OR the resolved VST has
                # weak timbre/envelope match (`L1 > 9.5 dB` or `envR < 0.40` or `MERT < 0.72`) — never
                # trap failing/wrong presets behind the old `MERT < 0.68` lockout!
                _dry_gate_failed_sfz = bool(_dry_fe_last is not None and (not bool(_dry_fe_last.get("passed", True))))
                _vst_timbre_poor = (
                    (_vst_mert >= -0.5 and _vst_mert < 0.72)
                    or (_vst_mert < -0.5 and _vst_mfcc < 0.66)
                    or (_vst_l1 > 9.5)
                    or (_vst_env < 0.40)
                )
                _need_exotic_sfz = bool(
                    _dry_gate_failed_sfz
                    or (_vst_timbre_poor and ((_vst_l1 > 9.5) or (_vst_env < 0.40) or (_vst_ch < 0.76)))
                )
                if not _need_exotic_sfz:
                    print(
                        f"    [AutoSFZ-Basis] {tk}: skipped (real VST passed perceptual guard: "
                        f"mert={_vst_mert:.3f}, mfcc={_vst_mfcc:.3f}, onset={_vst_onset:.3f}, L1={_vst_l1:.2f}dB, env={_vst_env:.2f}, ch={_vst_ch:.3f})",
                        flush=True,
                    )
                if _need_exotic_sfz:
                    import dynamic_instrument_pro as _dip_sfz
                    import sfz_melodic_engine as _sfz_auto
                    _auto_sfz_dir = base_work_dir / "auto_multisample_sfz" / tk
                    _sfz_info = _dip_sfz.extract_auto_multisample_sfz(
                        _ref_basis, _mel_mid_p, _auto_sfz_dir, name=tk, sr=RATE,
                    )
                    _sfz_file = Path(_sfz_info["sfz_path"])
                    _n_uniq_p_sfz = 3
                    try:
                        _mn_up = amp.parse_midi_notes(_mel_mid_p)
                        _mn_up = _mn_up[0] if isinstance(_mn_up, tuple) else _mn_up
                        if _mn_up:
                            _n_uniq_p_sfz = max(1, len({int(n["pitch"]) for n in _mn_up}))
                    except Exception:
                        _n_uniq_p_sfz = 3
                    if _sfz_file.is_file() and int(_sfz_info.get("n_regions", 0)) >= min(3, _n_uniq_p_sfz):
                        # Reference-adaptive SFZ release envelope: tight plucks/rapid arpeggios keep <= 0.24s so
                        # dry notes never smear across chord boundaries (FX-Invert adds the hall reverb tail!),
                        # while truly long-held pad chords (median MIDI dur >= 0.45s) bridge smoothly up to 0.85s!
                        _pfx_rt_hint = float((tr.get("post_fx") or {}).get("room_rt60_s", 0.0) or 0.0)
                        _sfz_rel_s = 0.16
                        _med_mid_dur = 0.50
                        try:
                            _mns_rel = amp.parse_midi_notes(_mel_mid_p)
                            _mns_rel = _mns_rel[0] if isinstance(_mns_rel, tuple) else _mns_rel
                            if _mns_rel:
                                _med_mid_dur = float(np.median([max(0.02, float(n["end"]) - float(n["start"])) for n in _mns_rel]))
                        except Exception:
                            _med_mid_dur = 0.50
                        try:
                            _ref_prof_sfz = fx.detect_stem_fx_profile(_ref_basis, RATE)
                            _rt_m = float((_ref_prof_sfz.get("reverb") or {}).get("rt60_s", 0.0) or 0.0)
                            _gap_m = float((_ref_prof_sfz.get("reverb") or {}).get("tail_duty_db", -50.0) or -50.0)
                            if _med_mid_dur < 0.45:
                                _sfz_rel_s = 0.30 if (_rt_m >= 2.5 and _gap_m >= -24.0) else (0.22 if (_rt_m >= 2.0 or _gap_m >= -18.0) else 0.16)
                            elif _rt_m >= 2.2 or _pfx_rt_hint >= 3.0 or _gap_m >= -18.0:
                                _sfz_rel_s = float(np.clip(0.28 * max(_rt_m, _pfx_rt_hint), 0.35, 0.85))
                            elif _rt_m >= 1.2:
                                _sfz_rel_s = 0.24
                        except Exception:
                            _sfz_rel_s = 0.18
                        _sfz_arr = _sfz_auto.render_sfz_midi(
                            _sfz_file, _mel_mid_p, n_samples, sr=RATE,
                            transpose_st=0, pb_range=2.0, tune_ct=0.0,
                            attack_s=0.008, release_s=_sfz_rel_s, vel_exp=1.08,
                        )
                        # Micro-cent align auto-SFZ directly against audited wet reference `ref_arr` (with
                        # closed-loop sign verification so sparse leads lock cleanly to 0.0 +- 2.0 ct!).
                        _sfz_ref_m = (ref_arr[:n_samples] if ref_arr is not None else _ref_basis[:n_samples]).mean(axis=1).astype(np.float32)
                        _sfz_rnd_m = _sfz_arr.mean(axis=1).astype(np.float32)
                        _, _, _sfz_flo, _sfz_fhi = adp.infer_acoustic_pitch_band(_sfz_ref_m, RATE)

                        def _measure_sfz_tun_ct(_cand_m: np.ndarray) -> tuple[float, float]:
                            _e0, _r0 = adp.measure_unwrapped_tuning_cents(
                                _sfz_ref_m, _cand_m, RATE, f_lo=_sfz_flo, f_hi=_sfz_fhi, max_cents=45.0,
                            )
                            if _r0 >= 0.34 and abs(_e0) >= 2.5:
                                return _e0, _r0
                            _w_st = int(round(16.0 * RATE))
                            _st_tiles: list[float] = []
                            _st_pk = max(float(np.sqrt(np.mean(_sfz_ref_m ** 2) + 1e-18)), 1e-6)
                            for _s0_st in range(0, len(_sfz_ref_m) - _w_st // 2, _w_st):
                                _s1_st = min(len(_sfz_ref_m), _s0_st + _w_st)
                                _rs_st = _sfz_ref_m[_s0_st:_s1_st]
                                _ds_st = _cand_m[_s0_st:_s1_st]
                                if float(np.sqrt(np.mean(_rs_st ** 2) + 1e-18)) >= max(5e-4, 0.35 * _st_pk) and float(np.sqrt(np.mean(_ds_st ** 2) + 1e-18)) >= 5e-4:
                                    _tc_st, _tr_st = adp.measure_unwrapped_tuning_cents(
                                        _rs_st, _ds_st, RATE, f_lo=_sfz_flo, f_hi=_sfz_fhi, max_cents=45.0,
                                    )
                                    if _tr_st >= 0.36:
                                        _st_tiles.append(_tc_st)
                            if _st_tiles:
                                _ct_st_a = np.array(_st_tiles, dtype=np.float64)
                                _med_st = float(np.median(_ct_st_a))
                                if abs(_med_st) >= 2.5 and float(np.mean(np.sign(_ct_st_a) == np.sign(_med_st))) >= 0.60:
                                    return _med_st, max(_r0, 0.45)
                            return _e0, _r0

                        _best_sfz_tune = 0.0
                        _s_tgt_ct, _s_r = _measure_sfz_tun_ct(_sfz_rnd_m)
                        if _s_r >= 0.34 and 2.5 <= abs(_s_tgt_ct) <= 55.0:
                            _best_sfz_arr = _sfz_arr
                            _best_sfz_err = float(_s_tgt_ct)
                            _best_sfz_tune = 0.0
                            _sfz_try1 = _sfz_auto.render_sfz_midi(
                                _sfz_file, _mel_mid_p, n_samples, sr=RATE,
                                transpose_st=0, pb_range=2.0, tune_ct=float(-_s_tgt_ct),
                                attack_s=0.008, release_s=_sfz_rel_s, vel_exp=1.08,
                            )
                            _e1, _ = _measure_sfz_tun_ct(_sfz_try1.mean(axis=1).astype(np.float32))
                            _t1 = float(-_s_tgt_ct)
                            if abs(_e1) < abs(_best_sfz_err):
                                _best_sfz_arr, _best_sfz_err, _best_sfz_tune = _sfz_try1, float(_e1), _t1
                            else:
                                _sfz_try2 = _sfz_auto.render_sfz_midi(
                                    _sfz_file, _mel_mid_p, n_samples, sr=RATE,
                                    transpose_st=0, pb_range=2.0, tune_ct=float(+_s_tgt_ct),
                                    attack_s=0.008, release_s=_sfz_rel_s, vel_exp=1.08,
                                )
                                _e2, _ = _measure_sfz_tun_ct(_sfz_try2.mean(axis=1).astype(np.float32))
                                _e1, _t1 = float(_e2), float(+_s_tgt_ct)
                                if abs(_e2) < abs(_best_sfz_err):
                                    _best_sfz_arr, _best_sfz_err, _best_sfz_tune = _sfz_try2, float(_e2), float(+_s_tgt_ct)
                            # 2nd convergent secant step if step-1 overshot (e.g. -18ct -> +12ct -> ~0ct!)
                            if abs(_best_sfz_err) >= 4.0 and abs(_e1 - float(_s_tgt_ct)) >= 3.0 and abs(_t1) >= 1.0:
                                _slope_s = (_e1 - float(_s_tgt_ct)) / _t1
                                _t_sec = float(np.clip(-float(_s_tgt_ct) / _slope_s, -55.0, 55.0))
                                if abs(_t_sec - _best_sfz_tune) >= 1.5:
                                    _sfz_try3 = _sfz_auto.render_sfz_midi(
                                        _sfz_file, _mel_mid_p, n_samples, sr=RATE,
                                        transpose_st=0, pb_range=2.0, tune_ct=_t_sec,
                                        attack_s=0.008, release_s=_sfz_rel_s, vel_exp=1.08,
                                    )
                                    _e3, _ = _measure_sfz_tun_ct(_sfz_try3.mean(axis=1).astype(np.float32))
                                    if abs(_e3) < abs(_best_sfz_err):
                                        _best_sfz_arr, _best_sfz_err, _best_sfz_tune = _sfz_try3, float(_e3), _t_sec
                            if abs(_best_sfz_tune) > 0.1:
                                _sfz_arr = _best_sfz_arr
                                print(f"    [AutoSFZ-MicroTune] {tk:24s}: {_s_tgt_ct:+.1f}ct -> {_best_sfz_err:+.1f}ct (tune_ct={_best_sfz_tune:+.1f})", flush=True)
                        # Per-16s-tile SectionTune for AutoSFZ (1:1 parity with DryVST-SectionTune & Gate 14 -62 dB floor!):
                        # Fixes analog tape/section pitch drift or single-region offset on isolated 16 s tiles (e.g. breakdown!).
                        try:
                            _ts_sf = max(int(round(6.0 * RATE)), int(round(16.0 * RATE)))
                            _tail_sf = int(round(6.0 * RATE))
                            _n_sf_len = len(_sfz_ref_m)
                            _sf_bounds: list[tuple[int, int]] = []
                            _p_sf = 0
                            while _p_sf < _n_sf_len:
                                _e_sf = min(_n_sf_len, _p_sf + _ts_sf)
                                if _n_sf_len - _e_sf < _tail_sf and _e_sf < _n_sf_len:
                                    _e_sf = _n_sf_len
                                _sf_bounds.append((_p_sf, _e_sf))
                                _p_sf = _e_sf
                            _sfz_sec_m0 = _sfz_arr[:n_samples].mean(axis=1).astype(np.float32)
                            _sfz_tile_errs: list[tuple[int, int, float, float]] = []
                            for _s0_sf, _s1_sf in _sf_bounds:
                                _rs_sf = _sfz_ref_m[_s0_sf:_s1_sf]
                                _ds_sf = _sfz_sec_m0[_s0_sf:_s1_sf]
                                _er_sf = float(np.sqrt(np.mean(_rs_sf ** 2) + 1e-18))
                                _ed_sf = float(np.sqrt(np.mean(_ds_sf ** 2) + 1e-18))
                                if max(_er_sf, _ed_sf) >= 0.0008 and min(_er_sf, _ed_sf) >= 3e-4:
                                    _tc_sf, _tr_sf = adp.measure_unwrapped_tuning_cents(
                                        _rs_sf, _ds_sf, RATE, f_lo=_sfz_flo, f_hi=_sfz_fhi, max_cents=60.0,
                                    )
                                    if _tr_sf >= 0.40:
                                        _sfz_tile_errs.append((_s0_sf, _s1_sf, float(_tc_sf), float(_tr_sf)))
                            _sfz_worst_before = max((abs(z[2]) for z in _sfz_tile_errs), default=0.0)
                            if _sfz_tile_errs and _sfz_worst_before >= 6.0:
                                _ns_sf, _pbs_sf, _ccs_sf, _tpb_sf, _tmp_sf = amp._load_midi_full_events(_mel_mid_p)
                                _ch_sf, _prog_sf = amp._detect_midi_channel_and_program(_mel_mid_p)
                                _g_sf_before, _ = _measure_sfz_tun_ct(_sfz_sec_m0)
                                _before_sf_errs = [abs(float(z[2])) for z in _sfz_tile_errs]
                                _slope_sf_pb = 200.0 / 8192.0  # exact pb_range=2.0 in sfz_melodic_engine
                                _best_sf_sec_arr = None
                                _best_sf_sec_w = _sfz_worst_before
                                for _sgn_sf in (-1.0, +1.0):
                                    _sf_pb_map: list[tuple[float, float, int]] = []
                                    for _s0_sf, _s1_sf, _tc_sf, _ in _sfz_tile_errs:
                                        _adj_sf = float(np.clip(_tc_sf, -36.0, 36.0)) if abs(_tc_sf) >= 4.5 else 0.0
                                        _dpb_sf = int(round(_sgn_sf * _adj_sf / _slope_sf_pb))
                                        _sf_pb_map.append((_s0_sf / float(RATE), _s1_sf / float(RATE), _dpb_sf))

                                    _sf_sec_pbs = _build_section_tuned_pitch_bends(_pbs_sf, 0, _sf_pb_map)
                                    _sf_sec_mid_p = base_work_dir / "calibrated_midi" / f"{tk}_sfz_sec_tuned.mid"
                                    _sf_sec_mid_p.parent.mkdir(parents=True, exist_ok=True)
                                    amp.write_midi_notes(
                                        _sf_sec_mid_p, _ns_sf, pitch_bends=_sf_sec_pbs, ccs=_ccs_sf,
                                        tpb=_tpb_sf, tempo=_tmp_sf, channel=_ch_sf,
                                        backup_orig=False, program=_prog_sf,
                                    )
                                    _cand_sf_sec = _sfz_auto.render_sfz_midi(
                                        _sfz_file, _sf_sec_mid_p, n_samples, sr=RATE,
                                        transpose_st=0, pb_range=2.0, tune_ct=float(_best_sfz_tune),
                                        attack_s=0.008, release_s=_sfz_rel_s, vel_exp=1.08,
                                    )
                                    _cand_sf_m = _cand_sf_sec[:n_samples].mean(axis=1).astype(np.float32)
                                    _after_sf_errs: list[float] = []
                                    for _s0_sf, _s1_sf, _tc_b_sf, _ in _sfz_tile_errs:
                                        _tca_sf, _tra_sf = adp.measure_unwrapped_tuning_cents(
                                            _sfz_ref_m[_s0_sf:_s1_sf], _cand_sf_m[_s0_sf:_s1_sf],
                                            RATE, f_lo=_sfz_flo, f_hi=_sfz_fhi, max_cents=60.0,
                                        )
                                        if _tra_sf >= 0.40:
                                            _after_sf_errs.append(abs(float(_tca_sf)))
                                        else:
                                            _after_sf_errs.append(max(abs(float(_tca_sf)), abs(float(_tc_b_sf))))
                                    _w_sf_a = max(_after_sf_errs, default=_sfz_worst_before)
                                    _g_sf_after, _ = _measure_sfz_tun_ct(_cand_sf_m)
                                    _sf_sec_ok, _ = _should_accept_section_tune(_before_sf_errs, _after_sf_errs)
                                    if _sf_sec_ok and _w_sf_a < _best_sf_sec_w and abs(_g_sf_after) <= max(abs(_g_sf_before) + 2.0, 3.5):
                                        _best_sf_sec_w = _w_sf_a
                                        _best_sf_sec_arr = _cand_sf_sec
                                        break
                                if _best_sf_sec_arr is not None:
                                    _sfz_arr = _best_sf_sec_arr
                                    print(
                                        f"    [AutoSFZ-SectionTune] {tk:24s}: worst_16s_tile {_sfz_worst_before:.1f}ct -> {_best_sf_sec_w:.1f}ct "
                                        f"({len(_sfz_tile_errs)} tiles tracked via SFZ MIDI PB)",
                                        flush=True,
                                    )
                        except Exception as _sft_exc:
                            print(f"    [AutoSFZ-SectionTune] WARN {tk}: {_sft_exc}", flush=True)
                        # Enforce #5 DSP safety invariants on SFZ dry render (zero step clicks on dry bounce!)
                        import dsp_invariants as _dspi_sfz
                        _sfz_arr = _dspi_sfz.enforce_dc_block(_sfz_arr, sr=RATE, fc_hz=18.0)
                        _sfz_arr = _dspi_sfz.enforce_anti_click_guard(
                            _sfz_arr, sr=RATE, min_fade_ms=5.0, max_step_ratio=5.5, abs_step_floor=0.012,
                        )
                        # RMS-normalize candidate to stock VST scale and compare pure SFZ vs 78/22 hybrid vs stock VST
                        _r_vst = float(np.sqrt(np.mean(arr ** 2) + 1e-18))
                        _r_sfz = float(np.sqrt(np.mean(_sfz_arr ** 2) + 1e-18))
                        if _r_sfz > 1e-7:
                            _sfz_n = _sfz_arr * (_r_vst / _r_sfz) if _r_vst > 1e-7 else _sfz_arr
                            _hyb_n = 0.78 * _sfz_n + 0.22 * arr
                            _s_l1, _s_env, _s_ch = _score_dry_basis(_sfz_n, _ref_basis)
                            _h_l1, _h_env, _h_ch = _score_dry_basis(_hyb_n, _ref_basis)

                            def _comb_q(l1: float, ev: float, ch: float) -> float:
                                return 2.8 * ch + 1.8 * ev - 0.12 * l1

                            _q_vst = _comb_q(_vst_l1, _vst_env, _vst_ch)
                            _q_sfz = _comb_q(_s_l1, _s_env, _s_ch)
                            _q_hyb = _comb_q(_h_l1, _h_env, _h_ch)
                            # Adoption guard (exact 1:1 with canonical `_worker_dry_vst_audit` Gate D1 + Gate H1!):
                            # Uses audited wet `ref_arr`, lag-alignment, acoustic BandFloor-HPF, `ref_mix_mono`,
                            # and `midi_notes` so AutoSFZ is judged by the EXACT same physical Dry-VST Gate H1!
                            _asfz_ref_w = ref_arr[:n_samples] if ref_arr is not None else _ref_basis[:n_samples]
                            _asfz_rf_m = _asfz_ref_w.mean(axis=1).astype(np.float64)
                            _asfz_rms_rf = float(np.sqrt(np.mean(_asfz_rf_m ** 2) + 1e-18))
                            _asfz_bf_hpf = 0.0
                            try:
                                _f01_as = fx.estimate_robust_band_floor_hz(_asfz_rf_m, sr=RATE)
                                if (not ("bass" in tk.lower())) and _f01_as >= 165.0:
                                    _asfz_bf_hpf = float(np.clip(0.78 * _f01_as, 135.0, 2200.0))
                            except Exception:
                                _asfz_bf_hpf = 0.0
                            _asfz_midi_notes: list[dict[str, Any]] | None = None
                            try:
                                _amn_r = amp.parse_midi_notes(_mel_mid_p)
                                _asfz_midi_notes = _amn_r[0] if isinstance(_amn_r, tuple) else _amn_r
                            except Exception:
                                _asfz_midi_notes = None

                            def _eval_asfz_h1(_cand_st: np.ndarray) -> dict[str, Any]:
                                _cm_a = _cand_st[:n_samples].mean(axis=1).astype(np.float64)
                                _al_a, _ = apm.auto_align_stem_lag(
                                    np.column_stack([_cm_a, _cm_a]),
                                    np.column_stack([_asfz_rf_m, _asfz_rf_m]),
                                    sr=int(RATE), max_lag_ms=60.0, min_improve=0.005,
                                )
                                _cm_h = _al_a[:, 0]
                                if _asfz_bf_hpf > 20.0:
                                    _cm_h = fx.filt_band(np.column_stack([_cm_h, _cm_h]), hpf=_asfz_bf_hpf, lpf=None, order=4, sr=RATE)[:, 0]
                                _rc_h = float(np.sqrt(np.mean(_cm_h ** 2) + 1e-18))
                                if _rc_h > 1e-7:
                                    _cm_h = _cm_h * (_asfz_rms_rf / _rc_h)
                                return adp.audit_bar_level_harmony_h1(
                                    _asfz_rf_m, _cm_h, RATE,
                                    ref_mix_mono=orig_mix_mono,
                                    is_bass=("bass" in tk.lower()),
                                    dry_mode=True,
                                    midi_notes=_asfz_midi_notes,
                                )

                            _vst_h1 = _eval_asfz_h1(arr)
                            _vst_h1_wrong = int(_vst_h1.get("wrong_tone_events", 0))
                            _vst_h1_m2x = int(_vst_h1.get("cross_oct_m2_events", 0))
                            _vst_h1_miss = int(_vst_h1.get("missing_tone_events", 0))
                            _vst_h1_min = float(_vst_h1.get("min_1s_chroma_cos", 0.0))
                            _vst_h1_p05 = float(_vst_h1.get("p05_1s_chroma_cos", 0.0))
                            _vst_h1_pass = bool(_vst_h1.get("passed", True))
                            _cand_opts: list[tuple[float, np.ndarray, str, float, float, float]] = []
                            _d1_sfz_ok = True
                            _h1_sfz_ok = True
                            _sfz_h1_dbg = ""
                            for _qc, _ac, _lblc, _l1c, _evc, _chc in (
                                (_q_sfz, _sfz_n, f"auto_sfz({_sfz_info['n_regions']}reg)", _s_l1, _s_env, _s_ch),
                                (_q_hyb, _hyb_n, f"hybrid_78sfz_22vst({_sfz_info['n_regions']}reg)", _h_l1, _h_env, _h_ch),
                            ):
                                _ok_chroma_upgrade = (_qc > _q_vst + 0.12) and (_chc >= _vst_ch + 0.015) and (_l1c <= _vst_l1 + 0.30)
                                _ok_timbre_upgrade = (
                                    (_vst_ch >= 0.72)
                                    and (_vst_l1 >= 7.0)
                                    and (_l1c <= _vst_l1 - 1.5)
                                    and (_chc >= max(0.76, _vst_ch - 0.14))
                                    and (_evc >= _vst_env - 0.08)
                                )
                                _ok_env_timbre_upgrade = (
                                    (int(_sfz_info.get("n_regions", 0)) >= 2)
                                    and (_vst_l1 >= 10.5)
                                    and (_vst_env < 0.55)
                                    and (_chc >= min(0.76, _vst_ch - 0.04))
                                    and (
                                        ((_evc >= _vst_env + 0.015) and (_l1c <= _vst_l1 - 0.25))
                                        or ((_evc >= _vst_env + 0.10) and (_l1c <= _vst_l1 + 0.20))
                                    )
                                )
                                _ok_env_h1_upgrade = (
                                    (not _vst_h1_pass)
                                    and (_l1c <= _vst_l1 + 1.5)
                                )
                                _ok_h1_audit_candidate = (
                                    (_vst_h1_miss >= 10 or _vst_h1_min < 0.65)
                                    and (_l1c <= _vst_l1 + 1.0)
                                    and (_evc >= _vst_env - 0.05)
                                )
                                if _ok_chroma_upgrade or _ok_timbre_upgrade or _ok_env_timbre_upgrade or _ok_env_h1_upgrade or _ok_h1_audit_candidate:
                                    _d1_c = adp.audit_step_clicks_d1(
                                        _asfz_rf_m, _ac.mean(axis=1), RATE, max_excess_clicks=0,
                                    )
                                    _d1_ok = bool(_d1_c.get("passed", True))
                                    _h1_c = _eval_asfz_h1(_ac)
                                    _c_wrong = int(_h1_c.get("wrong_tone_events", 0))
                                    _c_m2x = int(_h1_c.get("cross_oct_m2_events", 0))
                                    _c_miss = int(_h1_c.get("missing_tone_events", 0))
                                    _c_min = float(_h1_c.get("min_1s_chroma_cos", 0.0))
                                    _c_p05 = float(_h1_c.get("p05_1s_chroma_cos", 0.0))
                                    _c_pass = bool(_h1_c.get("passed", True))
                                    # Also verify SFZ did not introduce a severe global OR per-16s-tile Gate-14 tuning offset!
                                    _ac_m_t = _ac.mean(axis=1).astype(np.float32)
                                    _sfz_tun_e, _sfz_tun_r = _measure_sfz_tun_ct(_ac_m_t)
                                    _worst_sfz_tile_ct = 0.0
                                    _worst_vst_tile_ct = 0.0
                                    _vst_m_t = arr[:n_samples].mean(axis=1).astype(np.float32)
                                    _ts_t = max(int(round(6.0 * RATE)), int(round(16.0 * RATE)))
                                    _tail_t = int(round(6.0 * RATE))
                                    _n_tl = len(_sfz_ref_m)
                                    _p_tl = 0
                                    while _p_tl < _n_tl:
                                        _s0_t = _p_tl
                                        _s1_t = min(_n_tl, _p_tl + _ts_t)
                                        if _n_tl - _s1_t < _tail_t and _s1_t < _n_tl:
                                            _s1_t = _n_tl
                                        _p_tl = _s1_t
                                        _r_tl = _sfz_ref_m[_s0_t:_s1_t]
                                        if float(np.sqrt(np.mean(_r_tl ** 2) + 1e-18)) < 0.0008:
                                            continue
                                        _ec_tl, _rc_tl = adp.measure_unwrapped_tuning_cents(_r_tl, _ac_m_t[_s0_t:_s1_t], RATE, f_lo=_sfz_flo, f_hi=_sfz_fhi, max_cents=650.0)
                                        if _rc_tl >= 0.40:
                                            _worst_sfz_tile_ct = max(_worst_sfz_tile_ct, abs(float(_ec_tl)))
                                        _ev_tl, _rv_tl = adp.measure_unwrapped_tuning_cents(_r_tl, _vst_m_t[_s0_t:_s1_t], RATE, f_lo=_sfz_flo, f_hi=_sfz_fhi, max_cents=650.0)
                                        if _rv_tl >= 0.40:
                                            _worst_vst_tile_ct = max(_worst_vst_tile_ct, abs(float(_ev_tl)))
                                    _tile_tun_ok = (_worst_sfz_tile_ct <= 14.0) or (_worst_sfz_tile_ct <= _worst_vst_tile_ct + 1.0)
                                    _tun_ok = (not (_sfz_tun_r >= 0.40 and abs(_sfz_tun_e) > 9.0)) and _tile_tun_ok
                                    _h1_strictly_better = (
                                        (_c_pass and not _vst_h1_pass)
                                        or ((_c_wrong + _c_m2x + _c_miss) <= (_vst_h1_wrong + _vst_h1_m2x + _vst_h1_miss) and _c_p05 >= _vst_h1_p05 + 0.03)
                                        or ((_c_wrong + _c_m2x + _c_miss) < (_vst_h1_wrong + _vst_h1_m2x + _vst_h1_miss) and _c_p05 >= _vst_h1_p05 - 0.01)
                                    )
                                    _h1_miss_win = (
                                        _ok_h1_audit_candidate
                                        and _c_pass
                                        and (
                                            ((_c_wrong + _c_m2x + _c_miss) <= (_vst_h1_wrong + _vst_h1_m2x + _vst_h1_miss) - 5 and _c_p05 >= _vst_h1_p05 + 0.015)
                                            or (_vst_h1_min < 0.65 and _c_min >= _vst_h1_min + 0.08 and _c_p05 >= _vst_h1_p05)
                                        )
                                    )
                                    _qualifies_upgrade = _ok_chroma_upgrade or _ok_timbre_upgrade or _ok_env_timbre_upgrade or _ok_env_h1_upgrade or _h1_miss_win
                                    # Strict Perceptual Non-Granular Guard: AutoSFZ must strictly raise perceptual timbre
                                    # likeness (`MERT +0.05` / `MFCC +0.05`) WITHOUT degrading attack sharpness (`onset_r`)!
                                    _c_pt = _ptp_asfz.compute_perceptual_timbre_metrics(_ac, _ref_basis, sr=RATE, use_mert=True)
                                    _c_mert = float(_c_pt.get("mert_cos", -1.0))
                                    _c_mfcc = float(_c_pt.get("mfcc_cos", 0.0))
                                    _c_onset = float(_c_pt.get("onset_r", 0.0))
                                    _perc_gain_ok = (
                                        (_c_onset >= _vst_onset - 0.06)
                                        and (
                                            (_c_mert >= _vst_mert + 0.04 if (_c_mert >= -0.5 and _vst_mert >= -0.5) else _c_mfcc >= _vst_mfcc + 0.04)
                                            or ((not _vst_h1_pass or _dry_gate_failed_sfz) and _c_pass and (_c_mert >= _vst_mert - 0.02 if (_c_mert >= -0.5 and _vst_mert >= -0.5) else _c_mfcc >= _vst_mfcc - 0.02))
                                            or (_vst_env < 0.42 and _evc >= _vst_env + 0.08 and _l1c <= _vst_l1 - 1.0 and (_c_mert >= _vst_mert - 0.02 if (_c_mert >= -0.5 and _vst_mert >= -0.5) else _c_mfcc >= _vst_mfcc - 0.02))
                                        )
                                    )
                                    # Strict Non-Smear Guard: NEVER adopt AutoSFZ if it worsens spectral L1 timbre!
                                    # On crisp staccato/percussive stems (med_dur < 0.22s), AutoSFZ chopping separated
                                    # stems smears tight rhythms into a muddy wash unless it strictly improves BOTH
                                    # Bark spectral L1 (>= 0.5 dB cleaner) AND 20ms envelope correlation (>= 0.55)!
                                    _stacc_sfz_ok = (
                                        (_l1c <= _vst_l1 - 0.50 and _evc >= max(0.55, _vst_env + 0.05))
                                        if (_med_mid_dur < 0.22)
                                        else (_l1c <= _vst_l1 - 0.15 or (not _vst_h1_pass and _c_pass and _l1c <= _vst_l1 + 0.35))
                                    )
                                    _h1_ok = (
                                        _tun_ok
                                        and _perc_gain_ok
                                        and _stacc_sfz_ok
                                        and _qualifies_upgrade
                                        and (_c_pass or (not _vst_h1_pass and _h1_strictly_better))
                                        and (_c_m2x <= _vst_h1_m2x)
                                        and (_c_wrong <= (_vst_h1_wrong if _vst_h1_pass else max(_vst_h1_wrong, 1)))
                                    )
                                    if _lblc.startswith("auto_sfz"):
                                        _d1_sfz_ok = _d1_ok
                                        _h1_sfz_ok = _h1_ok
                                        if neutral_sfz_h1_out is not None:
                                            neutral_sfz_h1_out[tk] = {
                                                "passed": bool(_c_pass),
                                                "p05": round(float(_c_p05), 4),
                                                "wrong": int(_c_wrong),
                                                "m2x": int(_c_m2x),
                                                "miss": int(_c_miss),
                                                "tun_ct": round(float(_sfz_tun_e), 2),
                                                "n_regions": int(_sfz_info.get("n_regions", 0)),
                                            }
                                        _sfz_h1_dbg = (
                                            f"h1_pass={_c_pass}(p05={_c_p05:.2f},w={_c_wrong},m2={_c_m2x},ms={_c_miss},tun={_sfz_tun_e:+.1f}ct vs vst p05={_vst_h1_p05:.2f}) "
                                            f"mert={_vst_mert:.3f}->{_c_mert:.3f} onR={_vst_onset:.2f}->{_c_onset:.2f}"
                                        )
                                    if _d1_ok and _h1_ok:
                                        _h1_bonus = (4.0 if _c_pass else 0.0) - 1.25 * (_c_wrong + _c_m2x) - 0.08 * _c_miss + 1.5 * _c_p05
                                        # When stock VST has severe Bark timbre+envelope mismatch (>10.5 dB L1, <0.55 env),
                                        # prefer pure extracted AutoSFZ over blending 22% mismatched VST overtones!
                                        _pure_sfz_bonus = 0.25 if (_ok_env_timbre_upgrade and _lblc.startswith("auto_sfz") and _c_wrong == 0 and _c_m2x == 0) else 0.0
                                        _rank_score = _qc + _h1_bonus + _pure_sfz_bonus + (0.25 * (_vst_l1 - _l1c) if _ok_timbre_upgrade else 0.0)
                                        _cand_opts.append((_rank_score, _ac, _lblc, _l1c, _evc, _chc))
                            if _cand_opts:
                                _cand_opts.sort(key=lambda z: z[0], reverse=True)
                                _, arr, _chosen, _c_l1, _c_env, _c_ch = _cand_opts[0]
                                _autosfz_adopted = True
                                print(
                                    f"    [AutoSFZ-Basis] {tk}: upgraded dry basis -> {_chosen} "
                                    f"| ch={_vst_ch:.3f}->{_c_ch:.3f}, env={_vst_env:.3f}->{_c_env:.3f}, specL1={_vst_l1:.2f}->{_c_l1:.2f}dB ({_sfz_h1_dbg})",
                                    flush=True,
                                )
                            else:
                                print(
                                    f"    [AutoSFZ-Basis] {tk}: kept resolved VST "
                                    f"(vst: ch={_vst_ch:.3f}, env={_vst_env:.3f}, L1={_vst_l1:.2f}dB | "
                                    f"sfz({_sfz_info['n_regions']}reg): ch={_s_ch:.3f}, env={_s_env:.3f}, L1={_s_l1:.2f}dB, d1_ok={_d1_sfz_ok}, h1_ok={_h1_sfz_ok}, {_sfz_h1_dbg})",
                                    flush=True,
                                )
            except Exception as _asfz_exc:
                print(f"    [AutoSFZ-Basis] WARN {tk}: {_asfz_exc}", flush=True)

        # Canonical hybrid melodic SFZ layer rendering (real multi-sampled orchestral strings/brass!)
        # Replaces/blends any `"engine": "sfz"` section layers (`t_start_s..t_end_s`) cleanly with Rust VST3 layers!
        if sfz_layers:
            import sfz_melodic_engine as _sfz_m
            t_sfz0 = time.time()
            mid_p_sfz = _mel_mid_p if (_mel_mid_p is not None and _mel_mid_p.is_file()) else (handoff / tr["midi"])
            pfx_sfz = tr.get("post_fx") or {}
            ref_rel_sfz = tr.get("ref_wet") or f"stems_wet/{tk}.wav"
            ref_sfz = fx.load_44k(handoff / ref_rel_sfz)[:n_samples] if (ref_rel_sfz and (handoff / ref_rel_sfz).exists()) else None
            if ref_sfz is not None and len(ref_sfz) < n_samples:
                ref_sfz = np.vstack([ref_sfz, np.zeros((n_samples - len(ref_sfz), 2))])
            _vst_base_rms_sfz = float(np.sqrt(np.mean(arr ** 2) + 1e-18)) if non_sfz_layers else 0.0
            _vst_share_sum = max(
                sum(float(l.get("stack_rms_share", 0.5)) for l in non_sfz_layers),
                1e-3,
            ) if non_sfz_layers else 1.0
            for lyr_s in sfz_layers:
                sfz_rel = lyr_s.get("sfz") or lyr_s.get("patch") or ""
                sfz_p = Path(sfz_rel)
                if not sfz_p.is_absolute():
                    cand_r = REPO.parent / sfz_rel
                    sfz_p = cand_r if cand_r.exists() else (REPO / sfz_rel)
                ts0 = float(lyr_s["t_start_s"]) if lyr_s.get("t_start_s") is not None else 0.0
                ts1 = float(lyr_s["t_end_s"]) if lyr_s.get("t_end_s") is not None else dur_s
                sfz_tune_ct = float(lyr_s.get("tune_ct", 0.0))
                s_arr = _sfz_m.render_sfz_midi(
                    sfz_p, mid_p_sfz, n_samples, sr=RATE,
                    transpose_st=int(lyr_s.get("transpose_st", 0)),
                    pb_range=float(lyr_s.get("pb_range", 2.0)),
                    tune_ct=sfz_tune_ct,
                    attack_s=float(lyr_s["attack_s"]) if lyr_s.get("attack_s") is not None else None,
                    release_s=float(lyr_s["release_s"]) if lyr_s.get("release_s") is not None else None,
                    vel_exp=float(lyr_s.get("vel_exp", 1.55)),
                    t_start_s=ts0, t_end_s=ts1,
                )
                # Automatic micro-cent calibration for SFZ sample libraries (e.g. orchestral samples recorded at A=441/442 Hz!)
                a_t = max(0, int(round(ts0 * RATE)))
                b_t = min(n_samples, int(round(ts1 * RATE)))
                if ref_sfz is not None and bool(lyr_s.get("auto_tune_sfz", True)) and b_t > a_t + RATE:
                    _, _, _sfz_flo, _sfz_fhi = adp.infer_acoustic_pitch_band(
                        ref_sfz[a_t:b_t].mean(axis=1), RATE, default_f_lo=130.0, default_f_hi=1800.0,
                    )
                    _sfz_err, _sfz_r = adp.measure_unwrapped_tuning_cents(
                        ref_sfz[a_t:b_t].mean(axis=1), s_arr[a_t:b_t].mean(axis=1), RATE,
                        f_lo=_sfz_flo, f_hi=_sfz_fhi, max_cents=60.0,
                    )
                    if _sfz_r >= 0.55 and 3.0 <= abs(_sfz_err) <= 55.0:
                        sfz_tune_ct -= float(_sfz_err)
                        s_arr = _sfz_m.render_sfz_midi(
                            sfz_p, mid_p_sfz, n_samples, sr=RATE,
                            transpose_st=int(lyr_s.get("transpose_st", 0)),
                            pb_range=float(lyr_s.get("pb_range", 2.0)),
                            tune_ct=sfz_tune_ct,
                            attack_s=float(lyr_s["attack_s"]) if lyr_s.get("attack_s") is not None else None,
                            release_s=float(lyr_s["release_s"]) if lyr_s.get("release_s") is not None else None,
                            vel_exp=float(lyr_s.get("vel_exp", 1.55)),
                            t_start_s=ts0, t_end_s=ts1,
                        )
                        print(f"    [MelodicSFZ-Tune] {tk} [{ts0:.1f}-{ts1:.1f}s]: auto-trimmed {(-_sfz_err):+.1f} ct (was {_sfz_err:+.1f}ct, r={_sfz_r:.3f})", flush=True)
                hpf_l = float(lyr_s.get("hpf_hz", pfx_sfz.get("hpf_hz", 0.0)))
                lpf_l = float(lyr_s.get("lpf_hz", pfx_sfz.get("lpf_hz", 0.0)))
                if hpf_l > 0.0 or lpf_l > 0.0:
                    s_arr = fx.filt_band(s_arr, hpf=hpf_l if hpf_l > 0 else None, lpf=lpf_l if lpf_l > 0 else None, order=2, sr=RATE)
                # On mono-source original stems (<2.5% Side), fold dry SFZ orchestral panning to mono BEFORE stereo hall reverb
                # so dry strings sit dead-center (zero L/R skew or +40% WIDTH_DRIFT) while keeping lush stereo hall ambiance!
                if ref_sfz is not None:
                    _ms_r = 0.5 * (ref_sfz[:, 0] + ref_sfz[:, 1])
                    _ss_r = 0.5 * (ref_sfz[:, 0] - ref_sfz[:, 1])
                    _sp_sfz_ref = 100.0 * float(np.sum(_ss_r ** 2) / (np.sum(_ms_r ** 2) + np.sum(_ss_r ** 2) + 1e-18))
                    if _sp_sfz_ref < 2.5:
                        s_arr = fx.to_mono(s_arr)
                _is_additive_sfz_stack = bool(non_sfz_layers) and (lyr_s.get("stack_rms_share") is not None)
                if _is_additive_sfz_stack:
                    # Resolved multi-layer VST3+SFZ stack: blend dry SFZ additively at the exact solved RMS share
                    # relative to the Rust VST3 base (invariant to Rust track gain & SFZ library gain)!
                    _sfz_cur_rms = float(np.sqrt(np.mean(s_arr ** 2) + 1e-18))
                    _sfz_share_w = float(lyr_s.get("stack_rms_share", 0.25))
                    if _vst_base_rms_sfz > 1e-7 and _sfz_cur_rms > 1e-7:
                        s_arr = s_arr * ((_vst_base_rms_sfz / _vst_share_sum) * (_sfz_share_w / _sfz_cur_rms))
                    else:
                        s_arr = s_arr * float(lyr_s.get("gain", 1.0))
                    arr = arr + s_arr
                    continue
                rev_w = float(lyr_s.get("room_wet", pfx_sfz.get("room_wet", 0.24)))
                rev_rt = float(lyr_s.get("room_rt60_s", pfx_sfz.get("room_rt60_s", 2.1)))
                if rev_w > 1e-4:
                    _sec_e95_sfz = _measure_ref_spectral_edges(ref_sfz[a_t:b_t], RATE)[0] if (ref_sfz is not None and b_t > a_t + RATE) else 4000.0
                    _default_rlpf = min(2400.0, max(1250.0, _sec_e95_sfz * 0.75))
                    if lpf_l > 0.0:
                        _default_rlpf = min(_default_rlpf, max(1100.0, lpf_l * 0.85))
                    _sfz_rlpf = float(lyr_s.get("room_lpf_hz", _default_rlpf))
                    s_arr = fx.hall_reverb(s_arr, rt60_s=rev_rt, wet=rev_w, predelay_ms=22.0, hpf=240.0, lpf=_sfz_rlpf, seed=41, sr=RATE)
                # Zero out any Rust fallback audio strictly inside this SFZ section window (with 80ms cosine fade)
                a_i = max(0, int(round(ts0 * RATE)))
                b_i = min(n_samples, int(round(ts1 * RATE)))
                fn_i = min(int(round(0.08 * RATE)), max(1, (b_i - a_i) // 4))
                # Section-level exact RMS calibration against reference stem inside [ts0..ts1] (preserves internal crescendo!)
                if ref_sfz is not None and bool(lyr_s.get("match_section_rms", True)) and b_i > a_i + RATE:
                    r_ref_s = float(np.sqrt(np.mean(ref_sfz[a_i:b_i] ** 2) + 1e-14))
                    r_rnd_s = float(np.sqrt(np.mean(s_arr[a_i:b_i] ** 2) + 1e-14))
                    if r_ref_s > 1e-6 and r_rnd_s > 1e-8:
                        s_arr *= (r_ref_s / r_rnd_s) * float(lyr_s.get("gain", 1.0))
                else:
                    s_arr *= float(lyr_s.get("gain", 1.0))
                mask = np.zeros(n_samples, dtype=np.float64)
                mask[a_i:b_i] = 1.0
                if a_i > 0 and fn_i > 1 and a_i + fn_i < b_i:
                    mask[a_i : a_i + fn_i] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fn_i)))
                if b_i < n_samples and fn_i > 1 and b_i - fn_i > a_i:
                    mask[b_i - fn_i : b_i] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fn_i)))
                # Match outer Rust stem scale so exact_stem_rms_match below preserves the SFZ section's true level!
                if non_sfz_layers and ref_sfz is not None:
                    # Measure Rust stem vs ref outside this SFZ section
                    out_m = mask < 0.05
                    if np.any(out_m):
                        r_out_ref = float(np.sqrt(np.mean(ref_sfz[out_m] ** 2) + 1e-14))
                        r_out_arr = float(np.sqrt(np.mean(arr[out_m] ** 2) + 1e-14))
                        if r_out_ref > 1e-6 and r_out_arr > 1e-8:
                            s_arr *= (r_out_arr / r_out_ref)
                arr = arr * (1.0 - mask[:, None]) + s_arr * mask[:, None]
            rr["render_ms"] = float(rr.get("render_ms", 0.0)) + (time.time() - t_sfz0) * 1000.0
            print(f"    [MelodicSFZ] {tk}: blended {len(sfz_layers)} real sampled SFZ orchestral layer(s)", flush=True)

        # Canonical OS-isolated Kontakt 8 full-song layer rendering (e.g. Electri6ity Pure-DI SO/SMO with `vel_range`!)
        # Zero Rust `stem-desk-host` reload deadlocks & full affine velocity articulation mapping (`D-E141-2`)!
        if kontakt_layers:
            import subprocess as _sp_k8f
            import hybrid_step3_patch_retriever as _s3k8
            t_k8_0 = time.time()
            _venv_k8f = REPO / ".venv" / "Scripts" / "python.exe"
            mid_p_k8 = _mel_mid_p if (_mel_mid_p is not None and _mel_mid_p.is_file()) else (handoff / tr["midi"])
            if _venv_k8f.is_file() and mid_p_k8.is_file():
                _ns_k8_all = amp.parse_midi_notes(mid_p_k8)[0]
                for _ki_l, lyr_k in enumerate(kontakt_layers):
                    st_rel_k = str(lyr_k.get("state") or lyr_k.get("state_path") or lyr_k.get("patch") or "").split("#", 1)[0]
                    st_p_k = Path(st_rel_k)
                    if not st_p_k.is_absolute():
                        st_p_k = REPO / st_rel_k
                    if not st_p_k.is_file() and (REPO / "states" / "kontakt" / st_p_k.name).is_file():
                        st_p_k = REPO / "states" / "kontakt" / st_p_k.name
                    if not st_p_k.is_file():
                        continue
                    ts0_k = float(lyr_k["t_start_s"]) if lyr_k.get("t_start_s") is not None else 0.0
                    ts1_k = float(lyr_k["t_end_s"]) if lyr_k.get("t_end_s") is not None else dur_s
                    t_st_k = int(lyr_k.get("transpose_st") or 0)
                    pb_r_k = max(0.5, float(lyr_k.get("pb_range", 2.0) or 2.0))
                    eff_tune_k = float(_tk_pre_tune_ct) + float(lyr_k.get("tuning_cents") or 0.0)
                    is_e6_f = "electri6ity" in str(st_p_k.name).lower()
                    det_st_kf = _s3k8.compute_electri6ity_detune_shift(_ns_k8_all, t_st=t_st_k, eff_tune_ct=eff_tune_k, pb_range=pb_r_k) if is_e6_f else 0
                    t_st_kf_eff = t_st_k + det_st_kf
                    eff_tune_kf_eff = eff_tune_k - 100.0 * float(det_st_kf)
                    pb_val_k = int(max(0, min(16383, round(8192.0 + (eff_tune_kf_eff / (100.0 * pb_r_k)) * 8192.0))))
                    vel_rng_k = lyr_k.get("vel_range")
                    _k_key = {
                        "v": 1,
                        "kind": "kontakt_isolated_dry",
                        "tk": tk,
                        "state": str(st_p_k.name),
                        "state_sz": int(st_p_k.stat().st_size),
                        "t_st": t_st_kf_eff,
                        "detune_st": det_st_kf,
                        "pb_val": pb_val_k,
                        "vel_range": vel_rng_k,
                        "ts0": round(ts0_k, 3),
                        "ts1": round(ts1_k, 3),
                        "n_samples": n_samples,
                        "lookahead_comp_ms": (32 if is_e6_f else 0),
                        "treble_boost_db": (_s3k8.ELECTRI6ITY_TREBLE_PICKUP_BOOST_DB if is_e6_f else 0.0),
                    }
                    _k_sha16 = _dry_cache_sha16(_k_key, mid_p_k8)
                    _k_cache_wav = dry_cache_dir / f"{tk}_k8_{_k_sha16}.wav"
                    _k_hit = False
                    if _k_cache_wav.is_file():
                        try:
                            _cik = sf.info(_k_cache_wav)
                            if _cik.frames >= n_samples and _cik.samplerate == RATE:
                                _k_hit = True
                        except Exception:
                            _k_hit = False
                    if _k_hit:
                        k_arr = fx.load_44k(_k_cache_wav)[:n_samples]
                        print(f"  [DryCache-HIT] {tk:26s} | reused Kontakt {_k_cache_wav.name}", flush=True)
                    else:
                        _k_spec_p = ipc_dir / f"{tk}_k8_{_ki_l}.json"
                        _k_out_w = ipc_dir / f"{tk}_k8_{_ki_l}.wav"
                        _k_notes = []
                        p_min_kf = int(lyr_k.get("note_min", 40 if is_e6_f else 0))
                        p_max_kf = int(lyr_k.get("note_max", 86 if is_e6_f else 127))
                        for nt in _ns_k8_all:
                            if float(nt["end"]) > ts0_k and float(nt["start"]) < ts1_k:
                                pk_f = _s3k8.fold_kontakt_playable_pitch(
                                    int(nt["pitch"]) + t_st_kf_eff, is_electri6ity=is_e6_f, p_min=p_min_kf, p_max=p_max_kf,
                                )
                                if pk_f is not None:
                                    _k_notes.append({
                                        "pitch": int(pk_f),
                                        "start": float(nt["start"]),
                                        "end": min(float(dur_s) - 0.02, float(nt["end"])),
                                        "vel": _s3k8.apply_layer_vel_range(int(nt.get("vel", 90)), vel_rng_k),
                                    })
                        _k_spec_p.write_text(
                            json.dumps({
                                "state": str(st_p_k.resolve()),
                                "dur_s": float(dur_s),
                                "lookahead_comp_s": (0.032 if is_e6_f else 0.0),
                                "treble_split_midi": (_s3k8.ELECTRI6ITY_TREBLE_SPLIT_MIDI if is_e6_f else 0),
                                "treble_boost_db": (_s3k8.ELECTRI6ITY_TREBLE_PICKUP_BOOST_DB if is_e6_f else 0.0),
                                "pb_val": int(pb_val_k),
                                "notes": _k_notes,
                                "out_wav": str(_k_out_w),
                            }),
                            encoding="utf-8",
                        )
                        _wk_k8f = _s3k8.build_kontakt_isolated_worker_script(REPO, multi_job=False)
                        _sp_k8f.run(
                            [str(_venv_k8f), "-u", "-B", "-c", _wk_k8f, str(_k_spec_p)],
                            check=True, timeout=360, stdout=_sp_k8f.DEVNULL, stderr=_sp_k8f.DEVNULL,
                        )
                        k_arr = fx.load_44k(_k_out_w)[:n_samples]
                        try:
                            if _k_out_w.is_file() and sf.info(_k_out_w).frames >= n_samples:
                                _tmp_kc = _k_cache_wav.with_suffix(".wav.tmp")
                                shutil.copy2(_k_out_w, _tmp_kc)
                                _tmp_kc.replace(_k_cache_wav)
                        except Exception:
                            pass
                    if len(k_arr) < n_samples:
                        k_arr = np.vstack([k_arr, np.zeros((n_samples - len(k_arr), 2))])
                    k_arr = k_arr[:n_samples]
                    hpf_k = float(lyr_k.get("hpf_hz", 0.0) or 0.0)
                    lpf_k = float(lyr_k.get("lpf_hz", 0.0) or 0.0)
                    if hpf_k > 0.0 or lpf_k > 0.0:
                        k_arr = fx.filt_band(k_arr, hpf=hpf_k if hpf_k > 0 else None, lpf=lpf_k if lpf_k > 0 else None, order=2, sr=RATE)
                    _is_additive_k8_stack = bool(non_sfz_layers) and (lyr_k.get("stack_rms_share") is not None)
                    if _is_additive_k8_stack:
                        # REDUCTION_OK: axis=full_stem_rms_gain_ratio | risk=section_gain_tilt | preserved=exact_per_layer_waveform_and_stack_rms_share_from_solver
                        _vst_base_rms_k8 = float(np.sqrt(np.mean(arr ** 2) + 1e-18))
                        _vst_share_sum_k8 = max(
                            sum(float(l.get("stack_rms_share", 0.5)) for l in non_sfz_layers),
                            1e-3,
                        )
                        # REDUCTION_OK: axis=full_stem_rms_gain_ratio | risk=section_gain_tilt | preserved=exact_per_layer_waveform_and_stack_rms_share_from_solver
                        _k8_cur_rms = float(np.sqrt(np.mean(k_arr ** 2) + 1e-18))
                        _k8_share_w = float(lyr_k.get("stack_rms_share", 0.25))
                        if _vst_base_rms_k8 > 1e-7 and _k8_cur_rms > 1e-7:
                            k_arr = k_arr * ((_vst_base_rms_k8 / _vst_share_sum_k8) * (_k8_share_w / _k8_cur_rms))
                        else:
                            k_arr = k_arr * float(lyr_k.get("gain", 1.0))
                        arr = arr + k_arr
                        continue
                    k_arr = k_arr * float(lyr_k.get("gain", 1.0))
                    a_k = max(0, int(round(ts0_k * RATE)))
                    b_k = min(n_samples, int(round(ts1_k * RATE)))
                    if (not non_sfz_layers) and a_k == 0 and b_k >= n_samples - RATE and len(kontakt_layers) == 1:
                        arr = k_arr
                    elif (not non_sfz_layers) and (lyr_k.get("stack_rms_share") is not None) and _ki_l > 0:
                        # REDUCTION_OK: axis=full_stem_rms_gain_ratio | risk=section_gain_tilt | preserved=exact_per_layer_waveform_and_stack_rms_share_from_solver
                        _prev_rms_k8 = float(np.sqrt(np.mean(arr ** 2) + 1e-18))
                        # REDUCTION_OK: axis=full_stem_rms_gain_ratio | risk=section_gain_tilt | preserved=exact_per_layer_waveform_and_stack_rms_share_from_solver
                        _k8_cur_rms = float(np.sqrt(np.mean(k_arr ** 2) + 1e-18))
                        _k8_share_w = float(lyr_k.get("stack_rms_share", 0.25))
                        if _prev_rms_k8 > 1e-7 and _k8_cur_rms > 1e-7:
                            k_arr = k_arr * (_prev_rms_k8 * (_k8_share_w / _k8_cur_rms))
                        arr = arr + k_arr
                    else:
                        fn_k = min(int(round(0.08 * RATE)), max(1, (b_k - a_k) // 4))
                        mask_k = np.zeros(n_samples, dtype=np.float64)
                        mask_k[a_k:b_k] = 1.0
                        if a_k > 0 and fn_k > 1 and a_k + fn_k < b_k:
                            mask_k[a_k : a_k + fn_k] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fn_k)))
                        if b_k < n_samples and fn_k > 1 and b_k - fn_k > a_k:
                            mask_k[b_k - fn_k : b_k] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fn_k)))
                        arr = arr * (1.0 - mask_k[:, None]) + k_arr * mask_k[:, None]
                rr["render_ms"] = float(rr.get("render_ms", 0.0)) + (time.time() - t_k8_0) * 1000.0
                print(f"    [IsolatedKontakt] {tk}: rendered {len(kontakt_layers)} Kontakt 8 layer(s) in {time.time() - t_k8_0:.1f}s", flush=True)

        # Publish Stage-2 (`02_dry_approved`) Live Approval A/B immediately with HONEST pass/fail badge!
        try:
            import live_approval_feed as _laf_s2
            _ref_s2_dry_p = handoff / "stems_dry" / f"{tk}.wav"
            _ref_s2_arr = fx.load_44k(_ref_s2_dry_p)[:n_samples] if _ref_s2_dry_p.is_file() else (ref_arr[:n_samples] if ref_arr is not None else None)
            if _ref_s2_arr is not None and float(np.sqrt(np.mean(arr ** 2) + 1e-18)) > 1e-6:
                _cur_lyrs_s2 = tr.get("layers") or []
                _has_wt_s2 = any(bool(ly.get("created_wt")) or "_created_wt.fxp" in str(ly.get("patch", "")) for ly in _cur_lyrs_s2 if isinstance(ly, dict))
                _s2_lbl = " + ".join(
                    f"{ly.get('engine')}:{Path(str(ly.get('patch', ''))).stem}"
                    for ly in _cur_lyrs_s2 if isinstance(ly, dict)
                ) or tk
                if _autosfz_adopted:
                    _s2_lbl = f"created_autosfz:{tk} (upgraded from {_s2_lbl})"
                _s2_passed = bool((_dry_fe_last is None) or _dry_fe_last.get("passed", True) or _autosfz_adopted)
                _s2_status = (
                    "DRY_FAIL_NEEDS_REVIEW" if (not _s2_passed)
                    else ("CREATED_SOUND_PASS" if (_has_wt_s2 or _autosfz_adopted) else "DRY_PASS")
                )
                _s2_mets: dict[str, Any] = {}
                if _dry_fe_last is not None:
                    for _mk in ("cqt84", "env_r", "h1_pass", "h1_wrong", "h1_miss", "tun_ct", "d1_clicks", "d2_spk"):
                        if _mk in _dry_fe_last:
                            _s2_mets[_mk] = _dry_fe_last[_mk]
                _s2_mets.update(_prune_stats_last)
                _laf_s2.publish_approval_audio(
                    out_dir=stems_out_dir.parent,
                    song_slug=song_slug,
                    stem_key=tk,
                    stage="02_dry_approved",
                    label=_s2_lbl,
                    ref_audio=_ref_s2_arr,
                    rend_audio=arr[:n_samples],
                    sr=RATE,
                    metrics=_s2_mets,
                    layers=_cur_lyrs_s2,
                    status=_s2_status,
                    source_origin="pipeline_direct",
                )
                print(f"    [LiveApproval] Published Stage-2 Dry A/B -> {tk} ({_s2_status} | {_s2_lbl})", flush=True)
            if stop_on_reject:
                _rej2 = _laf_s2.check_human_rejection(stems_out_dir.parent, tk)
                if _rej2 is not None:
                    print(f"  [STOP-ON-REJECT] Human rejected {tk} ({_rej2.get('note', '')}) — halting run cleanly!", flush=True)
                    raise SystemExit(4)
        except SystemExit:
            raise
        except Exception as _laf2_exc:
            print(f"    [LiveApproval] WARN Stage-2 publish skipped for {tk}: {_laf2_exc}", flush=True)

        dry_npy = ipc_dir / f"{tk}_dry_blend.npy"
        _lpfx.save_npy_chunked(dry_npy, arr.astype(np.float32))
        melodic_render_info[tk] = {"tr": tr, "rr": rr, "frozen": False, "out_w": out_w}
        _cal_tk_mp = (calibrated_midi_map or {}).get(tk)
        melodic_tasks[tk] = {
            "tr": tr,
            "handoff_str": str(handoff),
            "dry_npy_str": str(dry_npy),
            "ref_p_str": str(handoff / ref_rel) if (ref_rel and (handoff / ref_rel).exists()) else None,
            "calibrated_midi_p_str": str(_cal_tk_mp) if (_cal_tk_mp is not None and Path(_cal_tk_mp).is_file()) else None,
            "kick_npy_str": None,
            "fxm_tr": (fx_measured_by_stem or {}).get(tk) or {},
            "n_samples": n_samples,
            "ipc_dir_str": str(ipc_dir),
            "want_snaps": want_snaps,
            "channel_strip_mode": channel_strip_mode,
            "auto_invert_fx": bool(tr.get("auto_invert_fx", recipe.get("auto_invert_fx", True))),
            "pre_tune_cents": float(_tk_pre_tune_ct),
            "b4_model_variant": str(b4_model_variant),
            "b4_decode_mode": str(b4_decode_mode),
        }

    # --- PHASE 2-4: KICK-FIRST DEPENDENCY + PARALLEL PYTHON POST-FX + DETERMINISTIC REASSEMBLY ---
    pfx_results: dict[str, dict[str, Any]] = {}
    try:
        _t_pfx0 = time.time()
        # Phase 2: Finish 01_kick first (needed by bass kick_sub_carve & kick_sidechain)
        _kick_key = "01_kick" if "01_kick" in drum_tracks else next(
            (dk for dk in drum_tracks if "kick" in dk.lower()), None
        )
        kick_npy_str: str | None = None
        if _kick_key is not None:
            if _kick_key in drum_tasks:
                _k_res = _lpfx.worker_drum_post_fx(drum_tasks.pop(_kick_key))
                pfx_results[_kick_key] = _k_res
                kick_npy_str = str(_k_res["out_npy"])
            elif _kick_key in stems_rendered:
                _fk_npy = ipc_dir / "_frozen_kick.npy"
                _lpfx.save_npy_chunked(_fk_npy, stems_rendered[_kick_key].astype(np.float32))
                kick_npy_str = str(_fk_npy)

        for _mt in melodic_tasks.values():
            _mt["kick_npy_str"] = kick_npy_str

        # Phase 3: Parallel per-stem Python post-FX.
        # When RTX CUDA is available in MainProcess, run via ThreadPoolExecutor so every stem hits
        # the 13.8x faster zero-PCIe-copy GPU `multiband_dynamic_eq_bark_gpu` (132 dB exact parity)
        # with zero subprocess spawn overhead; otherwise fall back to bounded ProcessPoolExecutor (3).
        pending_jobs: list[tuple[str, str, dict[str, Any]]] = (
            [("drum", dk, payload) for dk, payload in drum_tasks.items()]
            + [("melodic", tk, payload) for tk, payload in melodic_tasks.items()]
        )
        if pending_jobs:
            import gc as _gc_pre_pfx
            _gc_pre_pfx.collect()
            _use_gpu_pfx = False
            try:
                import gpu_dsp as _gdsp_pfx
                _use_gpu_pfx = _gdsp_pfx.cuda_available()
            except Exception:
                _use_gpu_pfx = False
            if _use_gpu_pfx and len(pending_jobs) >= 1:
                # Single-stream sequential GPU Post-FX: RTX CUDA kernels already saturate the GPU 95-100%,
                # while keeping CPU + VRAM strictly O(1) (1 stem in memory at a time, gc+empty_cache after each!).
                print(
                    f"  [LiveRust-PFX] Running {len(pending_jobs)} post-FX worker(s) on GPU (sequential O(1)-RAM)...",
                    flush=True,
                )
                def _run_pfx_one(job_t: tuple[str, str, dict[str, Any]]) -> dict[str, Any]:
                    kind_j, _, pl_j = job_t
                    fn_j = _lpfx.worker_drum_post_fx if kind_j == "drum" else _lpfx.worker_melodic_post_fx
                    try:
                        return fn_j(pl_j)
                    finally:
                        import gc as _gc_pfx
                        _gc_pfx.collect()
                        try:
                            import torch as _t_pfx
                            if _t_pfx.cuda.is_available():
                                _t_pfx.cuda.empty_cache()
                        except Exception:
                            pass
                for job_t in pending_jobs:
                    res_j = _run_pfx_one(job_t)
                    pfx_results[str(res_j["key"])] = res_j
            elif executor is not None and len(pending_jobs) > 1:
                max_conc = min(3, len(pending_jobs))
                print(
                    f"  [LiveRust-PFX] Running {len(pending_jobs)} post-FX worker(s) in parallel (max_conc={max_conc})...",
                    flush=True,
                )
                job_iter = iter(pending_jobs)
                in_flight: dict[Any, str] = {}

                def _submit_next() -> bool:
                    try:
                        kind_j, key_j, pl_j = next(job_iter)
                    except StopIteration:
                        return False
                    fn_j = _lpfx.worker_drum_post_fx if kind_j == "drum" else _lpfx.worker_melodic_post_fx
                    in_flight[executor.submit(fn_j, pl_j)] = key_j
                    return True

                for _ in range(max_conc):
                    if not _submit_next():
                        break
                while in_flight:
                    done_set, _ = _wait_pfx(set(in_flight.keys()), return_when=_FC_PFX)
                    for fut in done_set:
                        _ = in_flight.pop(fut)
                        res_j = fut.result()
                        pfx_results[str(res_j["key"])] = res_j
                        _submit_next()
            else:
                for kind_j, key_j, pl_j in pending_jobs:
                    fn_j = _lpfx.worker_drum_post_fx if kind_j == "drum" else _lpfx.worker_melodic_post_fx
                    res_j = fn_j(pl_j)
                    pfx_results[str(res_j["key"])] = res_j
        print(
            f"  [Timing] Parallel Python post-FX ({len(pfx_results)} stem(s)) finished in {time.time() - _t_pfx0:.1f}s",
            flush=True,
        )

        # Phase 4: Deterministic ordered reassembly (strictly in recipe order!)
        # O(1)-RAM streaming snapshot export: in `ddsp_v2` mode, stream each `.npy` snapshot directly
        # to disk WAV one stem at a time (~87 MiB peak instead of hoarding ~3.7 GB in MainProcess RAM!).
        _stream_snaps_to_disk = bool(want_snaps and channel_strip_mode == "ddsp_v2")
        _p4_out_root = stems_out_dir.parent
        _p4_dry_dir = _p4_out_root / "stems_dry_vst"
        _p4_sf_dir = base_work_dir / "static_filter_snapshots"
        _p4_prog_dir = _p4_out_root / "study_bundle" / "stems_progression"
        if _stream_snaps_to_disk:
            _p4_dry_dir.mkdir(parents=True, exist_ok=True)
            _p4_sf_dir.mkdir(parents=True, exist_ok=True)

        def _handle_stage_snapshots(_k_s: str, _sp_map: dict[str, str]) -> None:
            if not (want_snaps and _sp_map):
                return
            for _sn, _sp in _sp_map.items():
                _s_arr = np.load(Path(_sp)).astype(np.float32)
                if _stream_snaps_to_disk:
                    _sc = np.clip(_s_arr, -0.995, 0.995)
                    if _sn == "01_dry_vst":
                        _sf_write_chunked(_p4_dry_dir / f"{_k_s}.wav", _sc, RATE, subtype="PCM_24")
                    elif _sn == "02_static_filter_eq":
                        _sf_write_chunked(_p4_sf_dir / f"{_k_s}.wav", _sc, RATE, subtype="PCM_24")
                        (_p4_prog_dir / _k_s).mkdir(parents=True, exist_ok=True)
                        _sf_write_chunked(_p4_prog_dir / _k_s / "02_static_filter_eq.wav", _sc, RATE, subtype="PCM_24")
                    elif _sn == "03_space_reverb_width":
                        (_p4_prog_dir / _k_s).mkdir(parents=True, exist_ok=True)
                        _sf_write_chunked(_p4_prog_dir / _k_s / "03_space_reverb_width.wav", _sc, RATE, subtype="PCM_24")
                    del _sc, _s_arr
                elif stage_snapshots_out is not None:
                    stage_snapshots_out.setdefault(_k_s, {})[_sn] = _s_arr

        for dk, dcfg in drum_tracks.items():
            info_d = drum_render_info[dk]
            rr_d = info_d["rr"]
            w_d = 0.0 if dcfg.get("mono_out") else float(dcfg.get("width", 0.3))
            if info_d["frozen"]:
                print(
                    f"  [LiveRust-FROZEN] {dk:20s} | reused {stems_out_dir / f'{dk}.wav'} | rms={rr_d.get('rms_db', 0):5.1f}dB",
                    flush=True,
                )
            else:
                res_d = pfx_results[dk]
                for _ln in res_d.get("logs") or []:
                    print(_ln, flush=True)
                arr_d = np.load(Path(res_d["out_npy"])).astype(np.float32)
                if len(arr_d) < n_samples:
                    arr_d = np.vstack([arr_d, np.zeros((n_samples - len(arr_d), 2), dtype=np.float32)])
                stems_rendered[dk] = arr_d[:n_samples]
                _handle_stage_snapshots(dk, res_d.get("snap_paths") or {})
                if fx_budget_out is not None and res_d.get("fx_budget"):
                    fx_budget_out.setdefault(dk, []).extend(res_d["fx_budget"])
                _d_src_tag = "cache=HIT" if rr_d.get("cache_hit") else f"render={rr_d.get('render_ms', 0):5.0f}ms"
                _d_rms_val = rr_d.get("rms_db")
                if _d_rms_val is None:
                    _d_rms_val = float(20.0 * np.log10(np.sqrt(np.mean(stems_rendered[dk] ** 2)) + 1e-12))
                print(
                    f"  [LiveRust] {dk:26s} | {_d_src_tag} | rms={_d_rms_val:5.1f}dB",
                    flush=True,
                )
            _dk_meta_mid = _resolve_drum_piece_midi_path(
                str(dk), dcfg if isinstance(dcfg, dict) else None, drum_cfg, handoff, calibrated_midi_map,
            )
            _dm_entry: dict[str, Any] = {"key": dk, "engine": "live_rust_host", "width": w_d}
            if isinstance(dcfg, dict) and dcfg.get("midi"):
                _dm_entry["midi"] = str(dcfg["midi"])
            elif drum_midi_rel:
                _dm_entry["midi"] = str(drum_midi_rel)
            if _dk_meta_mid is not None and _dk_meta_mid.is_file():
                _dm_entry["calibrated_midi"] = str(_dk_meta_mid.resolve())
            render_meta.append(_dm_entry)

        for tr in recipe.get("tracks", []):
            tk = tr["key"]
            info_m = melodic_render_info[tk]
            rr_m = info_m["rr"]
            pfx_m = tr.get("post_fx") or {}
            if info_m["frozen"]:
                _is_b = "bass" in tk.lower()
                _fxm_f = (fx_measured_by_stem or {}).get(tk) or {}
                _em_f = pfx_m.get("mono_out")
                _hsr_f = (float(pfx_m.get("room_wet", 0.0) or 0.0) > 0.01) or (float(_fxm_f.get("wet_mix_est_pct", 0.0) or 0.0) >= 14.0)
                # Respect true-stereo bass (`mono_out: false`) & actual stereo content in the frozen WAV on disk!
                _frz_arr = stems_rendered.get(tk)
                _frz_is_stereo = False
                if _frz_arr is not None and _frz_arr.ndim == 2 and _frz_arr.shape[1] == 2:
                    _fm_s = 0.5 * (_frz_arr[:, 0] + _frz_arr[:, 1])
                    _fs_s = 0.5 * (_frz_arr[:, 0] - _frz_arr[:, 1])
                    if float(np.sum(_fs_s ** 2) / (np.sum(_fm_s ** 2) + np.sum(_fs_s ** 2) + 1e-18)) >= 0.004:
                        _frz_is_stereo = True
                _ksr_f = bool(pfx_m.get("preserve_stereo_reverb", _hsr_f)) and (not _is_b or _em_f is False or _frz_is_stereo)
                _fm_f = (
                    (_is_b and _em_f is not False and not _frz_is_stereo)
                    or ((_em_f is True) and (not _ksr_f))
                    or (_em_f is None and float(tr.get("width", 0.0)) <= 0.01 and not _hsr_f and not _frz_is_stereo)
                )
                _eff_w = 0.0 if _fm_f else (1.0 if _frz_is_stereo else (float(tr.get("width", 1.0)) if float(tr.get("width", 1.0)) > 0.01 else 1.0))
                print(f"  [LiveRust-FROZEN] {tk:20s} | reused {info_m['out_w']}", flush=True)
            else:
                res_m = pfx_results[tk]
                for _ln in res_m.get("logs") or []:
                    print(_ln, flush=True)
                arr_m = np.load(Path(res_m["out_npy"])).astype(np.float32)
                if len(arr_m) < n_samples:
                    arr_m = np.vstack([arr_m, np.zeros((n_samples - len(arr_m), 2), dtype=np.float32)])
                stems_rendered[tk] = arr_m[:n_samples]
                # Publish Stage-3 (`03_wet_fx`) Live Approval A/B immediately as FX+DDSP finishes!
                try:
                    if tk in stems_ref and stems_ref[tk] is not None:
                        import live_approval_feed as _laf_s3
                        _cur_lyrs_s3 = tr.get("layers") or []
                        _s3_lbl = " + ".join(
                            f"{ly.get('engine')}:{Path(str(ly.get('patch', ''))).stem}"
                            for ly in _cur_lyrs_s3 if isinstance(ly, dict)
                        ) or tk
                        _laf_s3.publish_approval_audio(
                            out_dir=stems_out_dir.parent,
                            song_slug=song_slug,
                            stem_key=tk,
                            stage="03_wet_fx",
                            label=_s3_lbl,
                            ref_audio=stems_ref[tk][:n_samples],
                            rend_audio=stems_rendered[tk][:n_samples],
                            sr=RATE,
                            layers=_cur_lyrs_s3,
                            status="WET_FX_READY",
                            source_origin="pipeline_direct",
                        )
                except Exception:
                    pass
                _handle_stage_snapshots(tk, res_m.get("snap_paths") or {})
                if fx_budget_out is not None and res_m.get("fx_budget"):
                    fx_budget_out.setdefault(tk, []).extend(res_m["fx_budget"])
                if hybrid_step3_out is not None and isinstance(res_m.get("hybrid_step3"), dict):
                    _hs3_m = dict(res_m["hybrid_step3"])
                    if isinstance(res_m.get("fx_invert_report"), dict):
                        _hs3_m["fx_invert_drive_guard_action"] = res_m["fx_invert_report"].get("hybrid_drive_guard_action")
                        _hs3_m["fx_invert_overdrive_learned"] = (res_m["fx_invert_report"].get("learned_fx") or {}).get("overdrive_fuzz")
                    hybrid_step3_out[tk] = _hs3_m
                _eff_w = float(res_m.get("eff_meta_w", tr.get("width", 1.0)))
                _m_src_tag = "cache=HIT" if rr_m.get("cache_hit") else f"render={rr_m.get('render_ms', 0):5.0f}ms"
                print(
                    f"  [LiveRust] {tk:26s} | {_m_src_tag} | post_fx={list(pfx_m.keys())}",
                    flush=True,
                )
            _rm_entry: dict[str, Any] = {
                "key": tk,
                "label": tr.get("label", tk),
                "midi": tr["midi"],
                "width": _eff_w,
                "layers": tr.get("layers", []),
                "post_fx": pfx_m,
                "in_bed_bus": bool(tr.get("in_bed_bus", tk in bed_set)),
            }
            _cm_rm = (calibrated_midi_map or {}).get(tk)
            if _cm_rm is not None and _cm_rm.is_file():
                _rm_entry["calibrated_midi"] = str(_cm_rm)
            render_meta.append(_rm_entry)
    finally:
        shutil.rmtree(ipc_dir, ignore_errors=True)

    return stems_rendered, stems_ref, render_meta


# =============================================================================
# PARALLEL WORKER FUNCTIONS (TOP-LEVEL PICKLABLE FOR WINDOWS SPAWN POOL)
# =============================================================================
def _worker_refine_melodic_midi(task: tuple[Any, ...]) -> tuple[str, dict[str, Any]]:
    (
        tk, src_m_str, wet_p_str, mp_str, p_lo, p_hi, mpoly,
        tun_ct_global, _st_tun_ct, _pb_secs_s, _tun_secs_s, tun_ct_engaged, song_dur_s,
    ) = task
    mp = Path(mp_str)
    rep_m = amp.refine_polyphonic_midi_pro(
        Path(src_m_str), Path(wet_p_str), midi_out=mp, p_min=p_lo, p_max=p_hi, max_poly=mpoly,
        override_tuning_cents=tun_ct_global,
    )
    stm = dict(rep_m["stats"])
    if _tun_secs_s and mp.exists():
        amp.sync_midi_tuning_lock(
            mp, float(_st_tun_ct if _st_tun_ct is not None else tun_ct_global),
            pb_range_sections=_pb_secs_s,
            section_tuning_cents=_tun_secs_s,
            dur_s=song_dur_s,
            backup_orig=False,
        )
        stm["tuning_cents"] = round(float(_tun_secs_s[0][2]), 1)
    elif (
        (not tun_ct_engaged)
        and (_st_tun_ct is not None)
        and (12.0 <= abs(float(_st_tun_ct)) <= 45.0)
        and mp.exists()
    ):
        amp.sync_midi_tuning_lock(
            mp, float(_st_tun_ct), pb_range_sections=_pb_secs_s, dur_s=song_dur_s, backup_orig=False,
        )
        stm["tuning_cents"] = round(float(_st_tun_ct), 1)
    return str(tk), stm


def compute_training_admission(
    stem_keys: list[str],
    blocking_failures: list[dict[str, Any]],
    deep_diag_reports: dict[str, Any],
    *,
    bypassed: bool = False,
    stage2_purity_passed: bool | None = True,
    stage2_impure_stems: list[str] | None = None,
    provenance_consistent: bool = True,
    dry_vst_audit: dict[str, Any] | None = None,
    neutral_sfz_h1_by_stem: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Separate MIDI/musical training-corpus eligibility (`training_admission_v2`) from commercial
    audio-mastering perfection (`admission_tier`) without admitting corrupted transcriptions.

    - Song-wide quarantine applies strictly to bypass runs, provenance mismatch, or unattributed
      Stage-2 purity failures. Named `stage2_impure_stems` quarantine ONLY the matching impure stem(s)
      (`sk == imp or sk.endswith("_" + imp)`) so verified pure sibling stems remain trainable!
    - Hard-quarantines stems with verified transcription/harmony/articulation failures (`Gate H3`,
      `Cat-12`, `Cat-9 Drum Onset`, `Gate 14`, `Gate 6b`, severe `Gate 16` dropout, or unverified
      `Dry-VST H1`).
    - De-conflates MIDI truth from VST overtone/envelope mismatch: when `Dry-VST H1` fails solely on
      a locked/mismatched VST patch while neutral-SFZ `H1` (`neutral_sfz_h1_by_stem`) passes with
      `wrong == 0, m2x == 0`, OR when a `Dry-VST H1` / neutral-SFZ `H1`-verified stem has moderate
      post-FX CQT overtone/velocity disagreement (NOT catastrophic `prec < 0.25` or `missed > 75% &
      wrong > 75%`), records `cqt_timbre_warn_tiles` visibly without falsely discarding clean MIDI!
    """
    import re as _re_ta

    song_hard_reasons: list[str] = []
    if bypassed:
        song_hard_reasons.append("BYPASS_FLAG_USED")
    impure_list = [str(x).strip() for x in (stage2_impure_stems or []) if str(x).strip()]
    if stage2_purity_passed is False and len(impure_list) == 0:
        song_hard_reasons.append("STAGE2_IMPURE(unattributed)")
    if not provenance_consistent:
        song_hard_reasons.append("PROVENANCE_MISMATCH")

    def _stem_matches_impure(sk_q: str) -> bool:
        for _imp in impure_list:
            if sk_q == _imp or sk_q.endswith(f"_{_imp}"):
                return True
        return False

    hard_musical_sources = {
        "GATE_H3_MIDI_SANITY",
        "ANTI_GOODHART_DRY_VST_H1",
        "CAT12_CROSS_STEM_HARMONY_TUNING",
        "CAT9_DRUM_ONSET",
        "STAGE2_INSTRUMENT_PURITY",
    }
    always_musical_tile_tokens = (
        "Gate 14",
        "Gate 6b",
    )
    cqt_tile_tokens = (
        "Gate 12",
        "Octave-Aware Pitch Precision",
    )

    def _is_catastrophic_cqt_fail(bf: dict[str, Any]) -> bool:
        g_name = str(bf.get("gate") or "")
        meas = str(bf.get("measured") or "")
        if "Octave-Aware Pitch Precision" in g_name:
            m_p = _re_ta.search(r"(\d+(?:\.\d+)?)", meas)
            if m_p is not None and float(m_p.group(1)) < 0.25:
                return True
        if "Gate 12" in g_name:
            m_ms = _re_ta.search(r"missed\s+(\d+(?:\.\d+)?)%", meas)
            m_wr = _re_ta.search(r"wrong\s+(\d+(?:\.\d+)?)%", meas)
            if m_ms is not None and m_wr is not None:
                if float(m_ms.group(1)) > 75.0 and float(m_wr.group(1)) > 75.0:
                    return True
        return False

    def _classify_tile_fail(bf: dict[str, Any], h1_verified: bool) -> str:
        """Returns `'musical'`, `'cqt_timbre_warn'`, or `'polish'`."""
        g_name = str(bf.get("gate") or "")
        if any(tok in g_name for tok in always_musical_tile_tokens):
            return "musical"
        if any(tok in g_name for tok in cqt_tile_tokens):
            if (not h1_verified) or _is_catastrophic_cqt_fail(bf):
                return "musical"
            return "cqt_timbre_warn"
        if "Gate 16" in g_name:
            # Severe level dropout (|rms_d| > 12 dB) is a dropped section, not timbre polish
            meas = str(bf.get("measured") or "")
            m_rd = _re_ta.search(r"rms_d=([+-]?\d+(?:\.\d+)?)dB", meas)
            if m_rd is not None and abs(float(m_rd.group(1))) > 12.0:
                return "musical"
        return "polish"

    per_stem: dict[str, dict[str, Any]] = {}
    ordered_keys = sorted({str(k) for k in stem_keys if str(k) and str(k) != "premaster_mix"})
    for sk in ordered_keys:
        drep = deep_diag_reports.get(sk) or {}
        tiles = drep.get("tiles") or []
        n_active = sum(1 for t in tiles if t.get("status") != "SILENT_OK")
        n_active_eff = max(1, int(n_active))
        sk_bfs = [f for f in blocking_failures if str(f.get("stem") or "") == sk]
        dry_h1 = ((dry_vst_audit or {}).get(sk) or {}).get("gate_h1_bar_harmony") or {}
        neu_h1 = (neutral_sfz_h1_by_stem or {}).get(sk) or {}
        neutral_h1_passed = (
            bool(neu_h1.get("passed"))
            and int(neu_h1.get("m2x", 0)) == 0
        )
        dry_h1_passed = bool(dry_h1.get("available")) and bool(dry_h1.get("passed"))
        h1_midi_verified = dry_h1_passed or neutral_h1_passed
        dry_h1_rescued_by_neutral = False

        hard_mus: list[str] = []
        mus_tile_wins: set[str] = set()
        cqt_warn_wins: set[str] = set()
        mus_tile_cnt = 0
        polish_cnt = 0
        for bf in sk_bfs:
            src = str(bf.get("source") or "")
            if src == "ANTI_GOODHART_DRY_VST_H1" and neutral_h1_passed:
                dry_h1_rescued_by_neutral = True
                polish_cnt += 1
            elif src in hard_musical_sources:
                hard_mus.append(f"{src}:{str(bf.get('measured') or '')[:80]}")
            elif src == "STEP3B_CONTIGUOUS_TILE":
                cls = _classify_tile_fail(bf, h1_midi_verified)
                if cls == "musical":
                    mus_tile_cnt += 1
                    mus_tile_wins.add(str(bf.get("window") or f"idx_{mus_tile_cnt}"))
                elif cls == "cqt_timbre_warn":
                    cqt_warn_wins.add(str(bf.get("window") or f"cqt_{len(cqt_warn_wins)}"))
                    polish_cnt += 1
                else:
                    polish_cnt += 1
            else:
                polish_cnt += 1
        mus_tile_rate = len(mus_tile_wins) / float(n_active_eff)
        reasons_sk: list[str] = list(song_hard_reasons)
        if _stem_matches_impure(sk):
            reasons_sk.append(f"STEM_STAGE2_IMPURE({sk})")
        if hard_mus:
            reasons_sk.extend(hard_mus[:4])
        if mus_tile_rate > 0.20:
            reasons_sk.append(f"MUSICAL_TILE_FAIL_RATE({len(mus_tile_wins)}/{n_active_eff}={mus_tile_rate*100:.1f}%)")
        if reasons_sk:
            sk_tier = "MIDI_QUARANTINE"
        elif len(mus_tile_wins) == 0 and len(cqt_warn_wins) == 0 and (not dry_h1_rescued_by_neutral):
            sk_tier = "MIDI_GOLD"
        else:
            sk_tier = "MIDI_SILVER"
        per_stem[sk] = {
            "tier": sk_tier,
            "active_tiles": int(n_active),
            "musical_fail_tiles": int(len(mus_tile_wins)),
            "cqt_timbre_warn_tiles": int(len(cqt_warn_wins)),
            "h1_midi_verified": bool(h1_midi_verified),
            "dry_h1_neutral_sfz_verified": bool(dry_h1_rescued_by_neutral),
            "musical_fail_count": int(len(hard_mus) + mus_tile_cnt),
            "musical_tile_fail_rate": round(mus_tile_rate, 4),
            "audio_polish_fail_count": int(polish_cnt),
            "reasons": reasons_sk,
        }

    admitted = [sk for sk in ordered_keys if per_stem[sk]["tier"] in ("MIDI_GOLD", "MIDI_SILVER")]
    quarantined = [sk for sk in ordered_keys if per_stem[sk]["tier"] == "MIDI_QUARANTINE"]
    retention_pct = round(100.0 * len(admitted) / max(1, len(ordered_keys)), 1) if ordered_keys else 0.0
    if song_hard_reasons or (not ordered_keys):
        song_tier = "MIDI_QUARANTINE"
    elif (not quarantined) and all(per_stem[sk]["tier"] == "MIDI_GOLD" for sk in ordered_keys):
        song_tier = "MIDI_GOLD"
    elif retention_pct >= 75.0:
        song_tier = "MIDI_SILVER"
    elif retention_pct >= 50.0:
        song_tier = "MIDI_PARTIAL"
    else:
        song_tier = "MIDI_QUARANTINE"

    return {
        "schema_version": "training_admission_v2",
        "song_tier": song_tier,
        "stem_retention_pct": retention_pct,
        "n_stems_total": len(ordered_keys),
        "n_stems_admitted": len(admitted),
        "n_stems_quarantined": len(quarantined),
        "admitted_stems": admitted,
        "quarantined_stems": quarantined,
        "song_hard_reasons": song_hard_reasons,
        "per_stem": per_stem,
    }


def _worker_gate_h3(task: tuple[Any, ...]) -> tuple[str, dict[str, Any]]:
    _tk_h3, _mp_h3_str, _bak_h3_str, _wp_h3_str, n_samples, _is_pad_h3, _p_lo_h3, _p_hi_h3 = task
    _mp_h3 = Path(_mp_h3_str)
    _bak_h3 = Path(_bak_h3_str)
    _ref_n_h3, _, _ = amp.parse_midi_notes(_mp_h3)
    _orig_n_h3 = amp.parse_midi_notes(_bak_h3)[0] if _bak_h3.is_file() else None
    if _ref_n_h3:
        _p_lo_eff = min(int(_p_lo_h3), max(17, min(int(n["pitch"]) for n in _ref_n_h3)))
        _p_hi_eff = max(int(_p_hi_h3), min(108, max(int(n["pitch"]) for n in _ref_n_h3)))
    else:
        _p_lo_eff, _p_hi_eff = int(_p_lo_h3), int(_p_hi_h3)
    _wet_h3 = fx.load_44k(Path(_wp_h3_str))[:n_samples].mean(axis=1)
    _h3_rep = adp.audit_midi_sanity_h3(
        _ref_n_h3, _orig_n_h3, _wet_h3, RATE,
        is_perc_keyboard=(not _is_pad_h3), p_min=_p_lo_eff, p_max=_p_hi_eff,
    )
    return str(_tk_h3), _h3_rep


def _worker_cat11_fx_audit(task: tuple[Any, ...]) -> tuple[str, dict[str, Any], dict[str, Any]]:
    sk_fx, ref_f32, rend_f32, sr, png_path_str, title, kick_m_f32, fx_measured, is_drum_fx, midi_notes = task
    ref_a = np.asarray(ref_f32, dtype=np.float64)
    rnd_a = np.asarray(rend_f32, dtype=np.float64)
    km = np.asarray(kick_m_f32, dtype=np.float64) if kick_m_f32 is not None else None
    tl_stat = fx.render_fx_timelines_png(
        ref_a, rnd_a, int(sr), Path(png_path_str),
        title=title, kick_mono=km, is_drum=is_drum_fx,
    )
    frep = fx.compare_stem_fx_parity(
        ref_a, rnd_a, int(sr),
        kick_mono=km, fx_measured=fx_measured,
        rolling_audit=tl_stat, is_drum=is_drum_fx, midi_notes=midi_notes,
    )
    frep["frame_timelines"] = tl_stat
    return str(sk_fx), frep, tl_stat


def _worker_dry_vst_audit(task: tuple[Any, ...]) -> tuple[str, dict[str, Any], dict[str, Any]]:
    _sk_dv, _dv_m_f32, _h1_m_f32, _rf_m_f32, _orig_mix_m_f32, sr, _is_drum_dv, _midi_path_str = task
    _dv_m = np.asarray(_dv_m_f32, dtype=np.float64)
    _rf_m = np.asarray(_rf_m_f32, dtype=np.float64)
    _dv_d1 = adp.audit_step_clicks_d1(_rf_m, _dv_m, int(sr), max_excess_clicks=0, is_drum=bool(_is_drum_dv))
    _dv_h1: dict[str, Any] = {"available": False, "passed": True}
    if not _is_drum_dv:
        _h1_m = np.asarray(_h1_m_f32, dtype=np.float64) if _h1_m_f32 is not None else _dv_m
        _orig_m = np.asarray(_orig_mix_m_f32, dtype=np.float64)
        _dv_al, _ = apm.auto_align_stem_lag(
            np.column_stack([_h1_m, _h1_m]), np.column_stack([_rf_m, _rf_m]),
            sr=int(sr), max_lag_ms=60.0, min_improve=0.005,
        )
        _dv_al_m = _dv_al[:, 0]
        # Exact 1:1 alignment with `_eval_dry_vst_fast`: apply reference acoustic band-floor HPF
        # (`f01 >= 165 Hz -> 0.78*f01`) on non-bass melodic stems so sub-band thump never diverges DryVST-FastGate vs Audit!
        if not ("bass" in _sk_dv.lower()):
            try:
                _f01_dv = fx.estimate_robust_band_floor_hz(_rf_m, sr=int(sr))
                if _f01_dv >= 165.0:
                    _dv_hpf = float(np.clip(0.78 * _f01_dv, 135.0, 2200.0))
                    _dv_al_m = fx.filt_band(np.column_stack([_dv_al_m, _dv_al_m]), hpf=_dv_hpf, lpf=None, order=4, sr=int(sr))[:, 0]
            except Exception:
                pass
        _rms_rf = float(np.sqrt(np.mean(_rf_m ** 2) + 1e-18))
        _rms_dv = float(np.sqrt(np.mean(_dv_al_m ** 2) + 1e-18))
        if _rms_dv > 1e-7:
            _dv_al_m = _dv_al_m * (_rms_rf / _rms_dv)
        _dv_midi_notes: list[dict[str, Any]] | None = None
        if _midi_path_str and Path(_midi_path_str).is_file():
            _mn_res = amp.parse_midi_notes(Path(_midi_path_str))
            _dv_midi_notes = _mn_res[0] if isinstance(_mn_res, tuple) else _mn_res
        _dv_h1 = adp.audit_bar_level_harmony_h1(
            _rf_m, _dv_al_m, int(sr), ref_mix_mono=_orig_m, is_bass=("bass" in _sk_dv.lower()),
            dry_mode=True, midi_notes=_dv_midi_notes,
        )
    return str(_sk_dv), _dv_d1, _dv_h1


def _worker_mid_side_audit(task: tuple[Any, ...]) -> tuple[str, dict[str, Any]]:
    sk_ms, ref_f32, rend_f32, sr = task
    return str(sk_ms), adp.compute_mid_side_stereo_audit(
        np.asarray(ref_f32, dtype=np.float64),
        np.asarray(rend_f32, dtype=np.float64),
        sr=int(sr),
    )


def _worker_premaster_task(task: tuple[Any, ...]) -> tuple[str, Any]:
    kind, payload = task
    if kind == "mid_side":
        orig_f32, pm_f32, sr = payload
        return kind, adp.compute_mid_side_stereo_audit(
            np.asarray(orig_f32, dtype=np.float64),
            np.asarray(pm_f32, dtype=np.float64),
            sr=int(sr),
        )
    if kind == "spec":
        L_f32, R_f32, sr, png_str, title, song_dur_s = payload
        ma.render_split_ear_spectrogram(
            np.asarray(L_f32, dtype=np.float64), np.asarray(R_f32, dtype=np.float64), int(sr),
            Path(png_str), title=title, t_offset=0.0, fmax=6000.0, song_duration_s=float(song_dur_s),
        )
        return kind, png_str
    if kind == "audit_mix":
        pm_f32, orig_f32, sr = payload
        return kind, ma.audit_mix(
            np.asarray(pm_f32, dtype=np.float64), int(sr),
            ref_audio=np.asarray(orig_f32, dtype=np.float64), ref_sr=int(sr), is_commercial_master=False,
        )
    if kind == "rolling_4s":
        orig_f32, pm_f32, sr = payload
        return kind, fx.audit_mix_rolling_4s(
            np.asarray(orig_f32, dtype=np.float64), np.asarray(pm_f32, dtype=np.float64), int(sr),
        )
    if kind == "h1":
        L_f32, R_f32, sr = payload
        return kind, adp.audit_bar_level_harmony_h1(
            np.asarray(L_f32, dtype=np.float64), np.asarray(R_f32, dtype=np.float64), int(sr),
            t_offset=0.0, is_bass=False,
        )
    if kind == "d2":
        L_f32, R_f32, sr = payload
        import inspect as _insp_d2
        _d2_kw: dict[str, Any] = {"t_offset": 0.0, "is_drum": False, "local_rms_norm": True}
        if "strict_mix_mode" in _insp_d2.signature(adp.audit_hf_static_sizzle_d2).parameters:
            _d2_kw["strict_mix_mode"] = True
        return kind, adp.audit_hf_static_sizzle_d2(
            np.asarray(L_f32, dtype=np.float64), np.asarray(R_f32, dtype=np.float64), int(sr),
            **_d2_kw,
        )
    raise ValueError(f"Unknown premaster worker task kind: {kind}")


def _run_canonical_simulation(args: argparse.Namespace) -> None:
    """
    Canonical Read-Only Pre-Change Real-Signal Simulator (`--simulate-stem` & `--simulate-mix`):
    Runs the EXACT canonical DSP chain (MIDI -> Dry VST/SFZ -> Lag -> FX-Invert -> DDSP-Strip ->
    WidthMatch -> SilenceGate -> Stage-5 MixOpt) on the ACTUAL failing stem/mix audio in ~5-15s
    with ZERO overwrites to `stems_rendered/` or MIDIs, printing exact per-stage Gate D2, Gate H1,
    Cat-11 FX, Mid/Side, and 16s-Tile Tuning metrics so every change is proven BEFORE full render!
    """
    import tempfile
    import fx_chain_inverter as _fxi_s
    import ddsp_joint_optimizer as _ddsp_s
    import dsp_invariants as _dspi_s

    t0_s = time.perf_counter()
    handoff = Path(args.handoff).expanduser().resolve()
    manifest = json.loads((handoff / "manifest.json").read_text(encoding="utf-8"))
    song_slug = manifest.get("track_name") or handoff.name
    work_dir = Path(args.work).expanduser().resolve() if args.work else (REPO / f".work_{song_slug}")
    out_dir = Path(args.out).expanduser().resolve() if args.out else (REPO / f"auditions_{song_slug}_unified")

    rec_p = None
    for cand_rp in (
        Path(args.recipe).expanduser().resolve() if args.recipe else None,
        REPO / "songs" / "recipes" / f"{song_slug}.json",
        out_dir / "auto_matched_recipe.json",
    ):
        if cand_rp is not None and cand_rp.is_file():
            rec_p = cand_rp
            break
    if rec_p is None:
        raise FileNotFoundError(f"No existing recipe found for {song_slug}; run canonical render_handoff.py once first.")
    recipe = json.loads(rec_p.read_text(encoding="utf-8"))

    ref_mix_rel = manifest.get("reference_files", {}).get("original_mix", "reference/original_mix.wav")
    orig_mix_path = handoff / ref_mix_rel
    orig_mix = fx.load_44k(orig_mix_path)
    n_samples = len(orig_mix)
    dur_s = n_samples / float(RATE)

    fx_measured_by_stem: dict[str, Any] = {}
    for m_tr in manifest.get("tracks", []):
        fxm = m_tr.get("fx_measured")
        for wrel in (m_tr.get("wet_stems") or []):
            if fxm and (m_tr.get("fx_key") == Path(wrel).stem or len(m_tr.get("wet_stems") or []) == 1):
                fx_measured_by_stem[Path(wrel).stem] = fxm

    def _fmt_d2(label: str, ref_m: np.ndarray, cur_st: np.ndarray, is_drum_f: bool = False) -> dict[str, Any]:
        d2 = adp.audit_hf_static_sizzle_d2(
            ref_m, cur_st.mean(axis=1).astype(np.float32), RATE,
            t_offset=0.0, is_drum=is_drum_f, strict_mix_mode=False,
        )
        fw = "; ".join(f"[{w['window']}:{','.join(w['reasons'])}]" for w in (d2.get("failing_windows") or [])[:4])
        ww = "; ".join(f"[{w['window']}:{','.join(w['reasons'])}]" for w in (d2.get("warn_windows") or [])[:3])
        print(
            f"  [SIM-D2] {label:18s} | {'PASS' if d2['passed'] else 'FAIL'} | "
            f"B17-23={d2.get('worst_active_bark17_23_db', 0.0):+.1f}dB 10-20k={d2.get('worst_10_20k_excess_db', 0.0):+.1f}dB "
            f"| fails={fw or 'none'} | warns={ww or 'none'}",
            flush=True,
        )
        return d2

    sim_stem = getattr(args, "simulate_stem", None)
    if sim_stem:
        tk = str(sim_stem).strip()
        tr = next((t for t in recipe.get("tracks", []) if t.get("key") == tk), None)
        _is_drum_rec = False
        if tr is None:
            _d_tr = ((recipe.get("drums") or {}).get("tracks") or {}).get(tk)
            if isinstance(_d_tr, dict):
                tr = dict(_d_tr)
                tr["key"] = tk
                _is_drum_rec = True
            elif tk in ("01_kick", "02_snare", "03_toms", "04_hh", "05_crash", "05_ride") and (handoff / "stems_wet" / f"{tk}.wav").is_file():
                tr = {"key": tk, "ref_wet": f"stems_wet/{tk}.wav", "width": 0.45, "mono_out": False}
                _is_drum_rec = True
        if tr is None:
            raise ValueError(f"Track '{tk}' not found in recipe {rec_p}")
        is_bass_s = "bass" in tk.lower()
        is_drum_s = _is_drum_rec or any(tok in tk.lower() for tok in ("kick", "snare", "hh", "hihat", "tom", "crash", "ride", "drum", "perc"))
        ref_wet_p = handoff / (tr.get("ref_wet") or f"stems_wet/{tk}.wav")
        ref_dry_p = handoff / "stems_dry" / f"{tk}.wav"
        dry_vst_p = out_dir / "stems_dry_vst" / f"{tk}.wav"
        ref_arr = fx.load_44k(ref_wet_p)[:n_samples]
        if len(ref_arr) < n_samples:
            ref_arr = np.vstack([ref_arr, np.zeros((n_samples - len(ref_arr), 2))])
        ref_m = ref_arr.mean(axis=1).astype(np.float32)

        print(f"\n=== CANONICAL READ-ONLY REAL-SIGNAL SIMULATION: {tk} ({dur_s:.2f}s) ===", flush=True)
        # Compute universal song consensus A4 tuning ONCE inside --simulate-stem (1:1 parity with run_unified_handoff!)
        _sim_tun_ct = 0.0
        _sim_tun_eng = False
        _sim_tc: dict[str, Any] = {}
        _sim_stem_tun_ct = 0.0
        if not is_drum_s:
            try:
                _sim_vox_p = handoff / "stems_wet" / "09_lead_vocal.wav"
                _sim_vox = fx.load_44k(_sim_vox_p)[: min(n_samples, 120 * RATE)] if _sim_vox_p.is_file() else None
                _sim_wets: dict[str, np.ndarray] = {}
                for _tr_st in recipe.get("tracks", []):
                    _k_st = str(_tr_st.get("key") or "")
                    _wp_st = handoff / (_tr_st.get("ref_wet") or f"stems_wet/{_k_st}.wav")
                    if _k_st and _wp_st.is_file():
                        _sim_wets[_k_st] = fx.load_44k(_wp_st)[: min(n_samples, 120 * RATE)]
                _sim_tc = adp.estimate_song_consensus_tuning_cents(_sim_vox, _sim_wets, RATE, engage_threshold_ct=8.0)
                _sim_tun_eng = bool(_sim_tc.get("engaged", False))
                _sim_tun_ct = float(_sim_tc.get("consensus_ct", 0.0)) if _sim_tun_eng else 0.0
                _sim_stem_tun_ct = _resolve_stem_pre_tune_cents(
                    tk, _sim_tun_ct, _sim_tun_eng, _sim_tc, is_bass=is_bass_s,
                )
                if _sim_tun_eng or abs(_sim_stem_tun_ct) >= 8.0 or abs(_sim_stem_tun_ct - _sim_tun_ct) >= 1.0:
                    print(
                        f"  [SIM-Layer3-Tuning] Consensus A4 = {_sim_tun_ct:+.1f} ct -> stem({tk})={_sim_stem_tun_ct:+.1f} ct "
                        f"(engaged={_sim_tun_eng}, vocal={_sim_tc.get('vocal_ct')}ct, inst_med={_sim_tc.get('inst_median_ct')}ct, "
                        f"stem_raw={(_sim_tc.get('by_stem_ct') or {}).get(tk)}ct/pks={(_sim_tc.get('by_stem_peaks') or {}).get(tk)})",
                        flush=True,
                    )
            except Exception as _st_exc:
                print(f"  [SIM-Layer3-Tuning] WARN: {_st_exc}", flush=True)

        # Stage 0: MIDI Calibration dry-run (temp file only, ZERO workspace writes!)
        _ns_sim: list[dict[str, Any]] = []
        _pbs_sim: list[tuple[float, int]] | None = None
        _ccs_sim: list[tuple[float, int, int]] | None = None
        _tpb_sim: int = 480
        _tmp_sim: int = 500000
        _sim_cov_audit: dict[str, Any] | None = None
        _mel_midi_src_sim = str(getattr(args, "melodic_midi_source", "legacy") or "legacy").strip().lower()
        _b4_model_sim = str(getattr(args, "b4_model", "b4_frozen") or "b4_frozen").strip().lower()
        _b4_decode_sim = str(getattr(args, "b4_decode_mode", "v6_default") or "v6_default").strip().lower()
        mid_rel = tr.get("midi")
        src_mp = (Path(mid_rel) if Path(mid_rel).is_absolute() else (handoff / mid_rel)) if mid_rel else None
        if (not is_drum_s) and _mel_midi_src_sim in ("b4_raw", "b4_hygiene"):
            import hybrid_b4_step3_bridge as _hb4_s0  # noqa: PLC0415
            ref_cal_a, _ = _safe_load_dry_or_wet_44k(ref_dry_p, ref_wet_p, n_samples)
            _pb_secs_sim = [
                (
                    float(ly.get("t_start_s", 0.0)),
                    float(ly.get("t_end_s", dur_s + 5.0)),
                    float(ly.get("midi_pb_range", ly.get("pb_range", 2.0))),
                )
                for ly in (tr.get("layers") or [])
                if isinstance(ly, dict)
            ]
            _tun_secs_sim = [
                (
                    float(ly.get("t_start_s", 0.0)),
                    float(ly.get("t_end_s", dur_s + 5.0)),
                    float(ly["tuning_cents"]),
                )
                for ly in (tr.get("layers") or [])
                if isinstance(ly, dict) and ly.get("tuning_cents") is not None
            ]
            _sf_par_sim: dict[str, list[dict[str, Any]]] = {}
            _sf_oth_sim: dict[str, list[np.ndarray]] = {}
            if _b4_model_sim in ("b4_sepfree_6b", "b4_tier2_ewald", "b4_tier2_zeeman") and (not is_bass_s):
                _fam_sim = _stage2_melodic_parent_family(tk)
                if _fam_sim:
                    _sf_par_sim, _sf_oth_sim = _compute_sepfree_parent_context(
                        recipe, handoff, n_samples,
                        tun_ct_global=_sim_tun_ct, tun_ct_engaged=_sim_tun_eng,
                        tun_consensus=_sim_tc,
                        target_families={_fam_sim}, b4_decode_mode=_b4_decode_sim,
                        b4_model_variant=_b4_model_sim,
                    )
            with tempfile.TemporaryDirectory() as _td_m:
                _tmp_m = Path(_td_m) / f"{tk}_{_mel_midi_src_sim}_sim.mid"
                _b4_s0_rep = _hb4_s0.transcribe_melodic_stem_to_b4_midi(
                    ref_arr,
                    _tmp_m,
                    sr=RATE,
                    stem_key=tk,
                    is_bass=is_bass_s,
                    legacy_midi_path=(src_mp if (src_mp is not None and src_mp.is_file()) else None),
                    ref_mix_mono=orig_mix[:n_samples].mean(axis=1).astype(np.float32),
                    pre_tune_cents=float(_sim_stem_tun_ct),
                    pb_range_sections=_pb_secs_sim or None,
                    section_tuning_cents=_tun_secs_sim or None,
                    apply_hygiene=(_mel_midi_src_sim == "b4_hygiene"),
                    macro_window_s=36.0,
                    overlap_s=3.0,
                    b4_model_variant=_b4_model_sim,
                    b4_decode_mode=_b4_decode_sim,
                    sepfree_parent_events=_sf_par_sim.get(tk),
                    sepfree_other_sibling_refs=_sf_oth_sim.get(tk),
                )
                _vp_s0 = (_b4_s0_rep.get("velocity_policy") or {}).get("policy", "n/a")
                _sim_cov_audit = _b4_s0_rep.get("coverage_audit")
                _ap_s0 = _b4_s0_rep.get("acoustic_prune_stats") or {}
                _sf_s0 = _b4_s0_rep.get("sepfree_parent_stats") or {}
                _sf_t0 = (
                    f" sepPar(m2P={_sf_s0.get('n_pruned_m2_ghost', 0)},flutP={_sf_s0.get('n_pruned_flutter', 0)},rec={_sf_s0.get('n_recovered_notch', 0)})"
                    if _sf_s0 else ""
                )
                _pb_s0 = _b4_s0_rep.get("pitch_bend_stats") or {}
                _pb_t0 = (
                    f" pb(n={_pb_s0.get('n_bends', 0)},span={_pb_s0.get('span_p90_p10_ct', 0)}ct,r1={_pb_s0.get('r_lag1', 0)})"
                    if _pb_s0.get("engaged") else ""
                )
                print(
                    f"  [SIM-Stage0 B4-MIDI] src={_mel_midi_src_sim} model={_b4_model_sim} dec={_b4_decode_sim} preTune={_b4_s0_rep.get('pre_tune_cents_applied', 0.0):+.1f}ct "
                    f"raw={_b4_s0_rep['b4_n_events_raw']}->out={_b4_s0_rep['n_notes_out']} "
                    f"(lt29={_b4_s0_rep['n_lt29_preserved']},rest={_ap_s0.get('pruned_silent_rest', 0)},chd={_ap_s0.get('pruned_chord_ghost', 0)},subP={_ap_s0.get('pruned_subharmonic', 0)},subU={_ap_s0.get('promoted_subharmonic', 0)},ov={_ap_s0.get('pruned_overtone', 0)},m2={_ap_s0.get('pruned_m2_ghost', 0)},df0={_ap_s0.get('pruned_dead_f0', 0)},h1={_ap_s0.get('pruned_h1_ghosts', 0)},trim={_b4_s0_rep['n_tail_trimmed']},short={_b4_s0_rep['n_dropped_short']}){_sf_t0}{_pb_t0} | "
                    f"vel={_vp_s0}({_b4_s0_rep['vel_min']}..{_b4_s0_rep['vel_max']},std={_b4_s0_rep['vel_std']:.1f}) | "
                    f"VRAM={_b4_s0_rep['peak_vram_gb']:.2f}GB Wall={_b4_s0_rep['wall_s']:.1f}s NF={_b4_s0_rep['nonfinite_count']}",
                    flush=True,
                )
                _ns_raw_s0, _pbs_sim, _ccs_sim, _tpb_sim, _tmp_sim = amp._load_midi_full_events(_tmp_m)
                _ns_sim = sorted(_ns_raw_s0, key=lambda z: (float(z["start"]), int(z["pitch"])))
        elif (not is_drum_s) and src_mp is not None and src_mp.is_file():
            ref_cal_a, _ = _safe_load_dry_or_wet_44k(ref_dry_p, ref_wet_p, n_samples)
            with tempfile.TemporaryDirectory() as _td_m:
                _in_mp = src_mp
                if bool(getattr(args, "sim_refine", False)):
                    _bak_s = src_mp.with_suffix(src_mp.suffix + ".orig.bak")
                    _raw_s = _bak_s if _bak_s.is_file() else src_mp
                    _p_lo_s, _p_hi_s, _mp_s, _sub_s = _infer_acoustic_midi_bounds(_raw_s, ref_wet_p, sr=RATE)
                    _ref_tmp = Path(_td_m) / f"{tk}_sim_ref.mid"
                    _ref_out = amp.refine_polyphonic_midi_pro(
                        _raw_s, ref_wet_p, _ref_tmp, p_min=_p_lo_s, p_max=_p_hi_s, max_poly=_mp_s,
                    )
                    _ref_stats = _ref_out.get("stats", _ref_out) if isinstance(_ref_out, dict) else {}
                    print(
                        f"  [SIM-Stage0 Refine] bounds={_p_lo_s}..{_p_hi_s} max_poly={_mp_s} | "
                        f"n={_ref_stats.get('n_in')}->{_ref_stats.get('n_out')} "
                        f"pruned_ov={_ref_stats.get('pruned_overtones')} rec={_ref_stats.get('missing_recovered')} "
                        f"regime={_ref_stats.get('articulation_regime')} fam={_ref_stats.get('dominant_scale_family')} "
                        f"scale={_ref_stats.get('scale_pcs')} tun={_ref_stats.get('tuning_ct')}ct",
                        flush=True,
                    )
                    _in_mp = _ref_tmp
                _tmp_m = Path(_td_m) / f"{tk}_sim.mid"
                m_rep = amp.calibrate_polyphonic_midi_velocities_to_ref(
                    _in_mp, ref_cal_a, _tmp_m, sr=RATE, is_bass=is_bass_s,
                    min_vel=32, max_vel=124, allow_extend=False,
                    ref_wet_audio=ref_arr, ref_mix_audio=orig_mix.mean(axis=1).astype(np.float32),
                )
                print(f"  [SIM-Stage0 MIDI] {src_mp.name} -> {m_rep}", flush=True)
                # Diagnostics on same-pitch gaps so we see exact stereo_dip / onset_jump / f0_dip!
                _ns_raw_s0, _pbs_sim, _ccs_sim, _tpb_sim, _tmp_sim = amp._load_midi_full_events(_tmp_m)
                _ns_sim = sorted(_ns_raw_s0, key=lambda z: (float(z["start"]), int(z["pitch"])))
                _sp_gaps = []
                _by_p_s: dict[int, list[dict[str, Any]]] = {}
                for _nn in _ns_sim:
                    _by_p_s.setdefault(int(_nn["pitch"]), []).append(_nn)
                _blk20 = max(64, int(round(0.020 * RATE)))
                _n20 = len(ref_cal_a) // _blk20
                _st20 = 10.0 * np.log10(
                    np.mean(0.5 * (ref_cal_a[: _n20 * _blk20, 0] ** 2 + ref_cal_a[: _n20 * _blk20, 1] ** 2).reshape(_n20, _blk20), axis=1, dtype=np.float64) + 1e-16
                )
                for _pp, _lst in _by_p_s.items():
                    for _i in range(len(_lst) - 1):
                        _g = float(_lst[_i + 1]["start"]) - float(_lst[_i]["end"])
                        if -0.02 <= _g <= 0.40:
                            _ea, _sb = float(_lst[_i]["end"]), float(_lst[_i + 1]["start"])
                            _bpre = int(np.clip(round(max(float(_lst[_i]["start"]), _ea - 0.12) * RATE / _blk20), 0, _n20 - 1))
                            _bg0 = int(np.clip(round(min(_ea, _sb) * RATE / _blk20), 0, _n20 - 1))
                            _bg1 = int(np.clip(round(max(_ea, _sb) * RATE / _blk20) + 1, _bg0 + 1, _n20))
                            _bpos = int(np.clip(round(_sb * RATE / _blk20), 0, _n20 - 1))
                            _bpos1 = int(np.clip(round((_sb + 0.045) * RATE / _blk20) + 1, _bpos + 1, _n20))
                            _bpre_at = int(np.clip(round((_sb - 0.045) * RATE / _blk20), 0, _n20 - 1))
                            _gap_min = float(np.min(_st20[_bg0:_bg1]))
                            _anc = min(float(_st20[_bpre]), float(_st20[_bpos]))
                            _oj = float(np.max(_st20[_bpos:_bpos1]) - np.min(_st20[_bpre_at:_bpos + 1]))
                            _sp_gaps.append((round(_ea, 2), round(_g * 1000.0, 0), round(_gap_min, 1), round(_anc - _gap_min, 1), round(_oj, 1)))
                if _sp_gaps:
                    print(f"  [SIM-Stage0 SamePitchGaps] count={len(_sp_gaps)} sample(t,gap_ms,min_dB,dip_dB,jump_dB)={_sp_gaps[:8]}", flush=True)
        if is_drum_s and not _ns_sim:
            try:
                _dm_ro = _resolve_drum_piece_midi_path(
                    tk, tr if isinstance(tr, dict) else None, recipe.get("drums") or {}, handoff, None,
                )
                if _dm_ro is not None and _dm_ro.is_file():
                    _ns_ro_raw = amp.parse_midi_notes(_dm_ro)
                    _ns_ro_all = _ns_ro_raw[0] if isinstance(_ns_ro_raw, tuple) else _ns_ro_raw
                    _all_dk_ro = set(((recipe.get("drums") or {}).get("tracks") or {}).keys())
                    _pa_ro = _drum_piece_gm_pitches(tk, _all_dk_ro)
                    _ns_sim = [n for n in _ns_ro_all if (_pa_ro is None or int(n["pitch"]) in _pa_ro)]
            except Exception:
                pass
        if not is_drum_s:
            try:
                import hybrid_b4_step3_bridge as _hb4_cov  # noqa: PLC0415
                if _sim_cov_audit is None:
                    _sim_cov_audit = _hb4_cov.audit_midi_audio_coverage(ref_arr, _ns_sim, sr=RATE, win_s=4.0, active_rms_db=-55.0)
                print(
                    f"  [SIM-Coverage]    active_4s={_sim_cov_audit['n_active_windows']} | "
                    f"zero_note_dropouts={_sim_cov_audit['n_dropout_windows']} ({100.0*_sim_cov_audit['dropout_frac']:.1f}%) | "
                    f"wins={[w['window'] for w in (_sim_cov_audit.get('dropout_windows') or [])[:6]]}",
                    flush=True,
                )
            except Exception:
                pass

        # Stage 1: Dry VST / SFZ (cached dry bounce, OR fresh in-memory AutoSFZ if --sim-autosfz, OR live Rust bounce if --sim-bounce-vst)
        if bool(getattr(args, "sim_autosfz", False)):
            import dynamic_instrument_pro as _dip_sim
            import sfz_melodic_engine as _sfz_sim
            _ref_sfz_src, _ = _safe_load_dry_or_wet_44k(ref_dry_p, ref_wet_p, n_samples)
            with tempfile.TemporaryDirectory() as _td_sfz:
                _sfz_res = _dip_sim.extract_auto_multisample_sfz(
                    _ref_sfz_src, _ns_sim if _ns_sim else (work_dir / "calibrated_midi" / f"{tk}.mid"),
                    Path(_td_sfz), name=tk, sr=RATE,
                )
                _sfz_p = Path(_sfz_res["sfz_path"])
                _cal_m = Path(_td_sfz) / f"{tk}_sim_cal.mid"
                if _ns_sim:
                    amp.write_midi_notes(
                        _cal_m, _ns_sim, pitch_bends=_pbs_sim, ccs=_ccs_sim, tpb=_tpb_sim, tempo=_tmp_sim, backup_orig=False,
                    )
                else:
                    _cal_m = work_dir / "calibrated_midi" / f"{tk}.mid"
                arr = _sfz_sim.render_sfz_midi(
                    _sfz_p, _cal_m, n_samples, sr=RATE,
                    transpose_st=0, pb_range=2.0, tune_ct=0.0,
                    attack_s=0.008, release_s=0.14, vel_exp=1.08,
                )
            print(f"  [SIM-Stage1 DryVST] Fresh AutoSFZ ({_sfz_res.get('n_regions')}reg, zero disk writes)", flush=True)
        elif is_drum_s and (bool(getattr(args, "sim_bounce_vst", False)) or bool(getattr(args, "rematch_drums", False)) or bool(getattr(args, "retranscribe_drums", False))) and isinstance(recipe.get("drums"), dict):
            live_host_u = _detect_live_rust_host(getattr(args, "live_host", None), bool(getattr(args, "no_live_host", False)))
            if not live_host_u:
                raise RuntimeError("--sim-bounce-vst requested but no live Rust VST3 host is running.")
            with tempfile.TemporaryDirectory() as _td_v:
                _bw = Path(_td_v) / f"{tk}_sim_dry.wav"
                _sp_h = Path(_td_v) / "handoff"
                _sp_o = Path(_td_v) / "out"
                _sp_h.mkdir(parents=True, exist_ok=True)
                _sp_o.mkdir(parents=True, exist_ok=True)
                _d_mid_sim = Path(_td_v) / "sim_drums.mid"
                if bool(getattr(args, "retranscribe_drums", False)) or bool(getattr(args, "rematch_drums", False)):
                    _dr_sim_rep = amp.transcribe_drums_pro(
                        handoff / "stems_wet",
                        midi_out=_d_mid_sim,
                        dry_dir=handoff / "stems_dry",
                        bpm=manifest.get("bpm"),
                        backup_orig=False,
                    )
                    print(f"  [SIM-Stage0 DrumRetranscribe] {tk} -> {(_dr_sim_rep.get('pieces') or {}).get(tk)} | prune={(_dr_sim_rep.get('prune_report') or {}).get(tk)}", flush=True)
                else:
                    _orig_dm = _resolve_drum_piece_midi_path(
                        tk, tr if isinstance(tr, dict) else None, recipe.get("drums") or {}, handoff, None,
                    ) or (handoff / str((recipe.get("drums") or {}).get("midi") or "midi/tracks/01_drums_adaptive_kit.mid"))
                    shutil.copy2(_orig_dm, _d_mid_sim)
                _d_cfg_sim = copy.deepcopy(recipe["drums"])
                if bool(getattr(args, "rematch_drums", False)) or (tk not in (_d_cfg_sim.get("tracks") or {})):
                    _dm_sim_rep = dmp.match_drums_for_handoff(handoff, _d_mid_sim, live_host=live_host_u, only_pieces={tk})
                    _dm_sim_rec = _dm_sim_rep.get("drums_recipe") or {}
                    if tk in (_dm_sim_rec.get("tracks") or {}):
                        _d_cfg_sim = copy.deepcopy(_dm_sim_rec)
                        tr.update(copy.deepcopy(_dm_sim_rec["tracks"][tk]))
                        _w_rep_sim = ((_dm_sim_rep.get("pieces") or {}).get(tk) or {}).get("winner") or {}
                        print(
                            f"  [SIM-Stage0 DrumRematch] {tk} -> {_w_rep_sim.get('label')} score={_w_rep_sim.get('score')} "
                            f"hpf={tr.get('hpf_hz')} lpf={tr.get('lpf_hz')} pitch={tr.get('pitch_st')}",
                            flush=True,
                        )
                try:
                    import dynamic_instrument_pro as _dip_dsim
                    _dref_sim = {tk: ref_arr}
                    _dvel_sim = {tk: float(((_d_cfg_sim.get("tracks") or {}).get(tk) or {}).get("vel_exp", 1.0))}
                    _dcal_sim = _dip_dsim.calibrate_drum_midi_articulations_to_ref(
                        _d_mid_sim, _dref_sim, _d_mid_sim, sr=RATE, vel_exp_by_piece=_dvel_sim,
                    )
                    _vcbp = _dcal_sim.get("vel_calibrated_by_piece") or {}
                    _vcbp_v = _vcbp.get(tk) or (_vcbp.get("03_hh") if "_hh" in tk else None)
                    print(f"  [SIM-Stage0 DrumVelCal] {tk} -> {_vcbp_v}", flush=True)
                except Exception as _dc_exc:
                    print(f"  [SIM-Stage0 DrumVelCal] WARN: {_dc_exc}", flush=True)
                try:
                    _ns_re = amp.parse_midi_notes(_d_mid_sim)
                    _all_dn_s = _ns_re[0] if isinstance(_ns_re, tuple) else _ns_re
                    _all_dkeys_sim = set(((recipe.get("drums") or {}).get("tracks") or {}).keys())
                    _p_allow_s = _drum_piece_gm_pitches(tk, _all_dkeys_sim)
                    _ns_sim = [n for n in _all_dn_s if (_p_allow_s is None or int(n["pitch"]) in _p_allow_s)]
                except Exception:
                    pass
                _d_cfg_sim["midi"] = str(_d_mid_sim.resolve())
                _tr_sim_d = copy.deepcopy((_d_cfg_sim.get("tracks") or {})[tk])
                if isinstance(_tr_sim_d, dict) and _tr_sim_d.get("midi"):
                    _tr_sim_d["midi"] = str(_d_mid_sim.resolve())
                _d_cfg_sim["tracks"] = {tk: _tr_sim_d}
                _sp_rp = Path(_td_v) / "sim_drum_recipe.json"
                _sp_rp.write_text(json.dumps({"song_slug": f"{song_slug}__sim", "drums": _d_cfg_sim, "tracks": []}, indent=2), encoding="utf-8")
                (_sp_o / "render_manifest.json").write_text(json.dumps({"duration_s": dur_s, "bpm": 115.0, "tracks": [{"key": tk}]}, indent=2), encoding="utf-8")
                _http_post_json(
                    f"{live_host_u}/api/native/load_song",
                    {"slug": f"{song_slug}__sim", "sync": True, "force": True, "handoff_dir": str(handoff.resolve()), "out_dir": str(_sp_o.resolve()), "recipe_path": str(_sp_rp.resolve())},
                    timeout=180.0,
                )
                _http_post_json(
                    f"{live_host_u}/api/native/render_clip",
                    {"track_key": tk, "t_start": 0.0, "t_end": dur_s, "out_wav": str(_bw), "midi_path": str(_d_mid_sim.resolve())},
                    timeout=360.0,
                )
                arr = fx.load_44k(_bw)[:n_samples]
                if len(arr) < n_samples:
                    arr = np.vstack([arr, np.zeros((n_samples - len(arr), 2))])
            print(f"  [SIM-Stage1 DryDrum] Fresh live Rust SFZ bounce ({live_host_u})", flush=True)
        elif bool(getattr(args, "sim_bounce_vst", False)):
            live_host_u = _detect_live_rust_host(getattr(args, "live_host", None), bool(getattr(args, "no_live_host", False)))
            if not live_host_u:
                raise RuntimeError("--sim-bounce-vst requested but no live Rust VST3 host is running.")
            with tempfile.TemporaryDirectory() as _td_v:
                _bw = Path(_td_v) / f"{tk}_sim_dry.wav"
                _cal_m = Path(_td_v) / f"{tk}_sim_cal.mid"
                if _ns_sim:
                    amp.write_midi_notes(
                        _cal_m, _ns_sim, pitch_bends=_pbs_sim, ccs=_ccs_sim, tpb=_tpb_sim, tempo=_tmp_sim, backup_orig=False,
                    )
                else:
                    _cal_m = work_dir / "calibrated_midi" / f"{tk}_sec_tuned.mid"
                    if not _cal_m.is_file():
                        _cal_m = work_dir / "calibrated_midi" / f"{tk}.mid"
                _sim_patch = getattr(args, "sim_patch", None)
                if bool(getattr(args, "sim_create_wt", False)):
                    import surge_wavetable_creator as _swc_sim
                    _wt_tmp_p = Path(_td_v) / f"{tk}_sim_created_wt.fxp"
                    _wt_ref_src, _ = _safe_load_dry_or_wet_44k(ref_dry_p, ref_wet_p, n_samples)
                    _wt_meta = _swc_sim.create_surge_wavetable_patch_from_stem(
                        _wt_ref_src, _cal_m if _cal_m.is_file() else _ns_sim, _wt_tmp_p, sr=RATE, patch_name=f"SimWT_{tk}",
                    )
                    _sim_patch = f"surge:{_wt_tmp_p.resolve()}"
                    _sim_fd = _wt_meta["phys"].get("formant_deconv") or {}
                    _sim_fd_s = (
                        f" fd={_sim_fd.get('mode')}(hp={float(_sim_fd.get('hpf_hz',0)):.0f}Hz,lp={float(_sim_fd.get('lpf_hz',0)):.0f}Hz,imp={float(_sim_fd.get('val_improv_p50_pct',0)):+.1f}%)"
                        if _sim_fd.get("engaged") else " fd=abstain"
                    )
                    print(
                        f"  [SIM-Stage1 CreateWT] {_wt_tmp_p.name} | atk={_wt_meta['phys']['attack_s']*1000:.0f}ms "
                        f"dec={_wt_meta['phys']['decay_s']*1000:.0f}ms sus={_wt_meta['phys']['sustain_lvl']:.2f} "
                        f"rel={_wt_meta['phys']['release_s']*1000:.0f}ms f01={_wt_meta['phys']['f01_hz']:.0f}Hz "
                        f"f05={_wt_meta['phys'].get('f05_hz', 0.0):.0f}Hz f95={_wt_meta['phys']['f95_hz']:.0f}Hz{_sim_fd_s} "
                        f"H1..8={_wt_meta.get('wt_info', {}).get('h1_h8_atk', [])}",
                        flush=True,
                    )
                _sp_h = Path(_td_v) / "handoff"
                _sp_o = Path(_td_v) / "out"
                _sp_h.mkdir(parents=True, exist_ok=True)
                _sp_o.mkdir(parents=True, exist_ok=True)
                _sp_tr = copy.deepcopy(tr)
                _sp_tr["key"] = f"sim_{tk}"
                if _cal_m.is_file():
                    _sp_tr["midi"] = str(_cal_m.resolve())
                if (not _sim_patch) and (not is_drum_s) and bool(getattr(args, "step3_patch_retrieval", False)):
                    import hybrid_step3_patch_retriever as _s3ret_sim
                    _ref_dry_sim_p = handoff / "stems_dry" / f"{tk}.wav"
                    _ref_dry_sim_arr = (
                        fx.load_44k(_ref_dry_sim_p)[:n_samples]
                        if _ref_dry_sim_p.is_file() else None
                    )
                    _sim_s3_a4_hz = float(440.0 * (2.0 ** (_sim_stem_tun_ct / 1200.0))) if abs(_sim_stem_tun_ct) >= 8.0 else 440.0
                    _s3_sim_rep = _s3ret_sim.retrieve_step3_dry_patch_for_track(
                        tr=_sp_tr,
                        song_slug=f"{song_slug}__sim",
                        live_host_url=live_host_u,
                        ref_wet_st=ref_arr[:n_samples],
                        midi_path=(_cal_m if _cal_m.is_file() else (handoff / tr["midi"])),
                        song_dur_s=dur_s,
                        ref_dry_st=_ref_dry_sim_arr,
                        orig_mix_mono=orig_mix[:n_samples].mean(axis=1).astype(np.float32),
                        pre_tune_cents=float(_sim_stem_tun_ct),
                        a4_ref_hz=_sim_s3_a4_hz,
                        sr=RATE,
                        apply_surge_guards_fn=_apply_stage0_surge_guards_to_track,
                        step3_model_variant=str(getattr(args, "step3_model", "h1_v8_step3_factorized")),
                    )
                    if _s3_sim_rep.get("any_adopted"):
                        _sp_tr["layers"] = _s3_sim_rep["updated_layers"]
                        # Re-sync per-span `tuning_cents` into `--simulate-stem` MIDI if Step 3 adopted span-tuned layers!
                        _s3_sim_tsecs = [
                            (
                                float(_ly.get("t_start_s", 0.0)),
                                float(_ly.get("t_end_s", dur_s + 5.0)),
                                float(_ly["tuning_cents"]),
                            )
                            for _ly in (_sp_tr.get("layers") or [])
                            if _ly.get("tuning_cents") is not None and abs(float(_ly["tuning_cents"])) >= 4.0
                        ]
                        if _s3_sim_tsecs and _cal_m.is_file():
                            _s3_sim_pbsecs = [
                                (
                                    float(_ly.get("t_start_s", 0.0)),
                                    float(_ly.get("t_end_s", dur_s + 5.0)),
                                    float(_ly.get("midi_pb_range", _ly.get("pb_range", 2.0))),
                                )
                                for _ly in (_sp_tr.get("layers") or [])
                            ]
                            amp.sync_midi_tuning_lock(
                                _cal_m, float(_sim_tun_ct if _sim_tun_eng else 0.0),
                                pb_range_sections=_s3_sim_pbsecs,
                                section_tuning_cents=_s3_sim_tsecs,
                                dur_s=dur_s,
                                backup_orig=False,
                            )
                    print(
                        f"  [SIM-Stage1 Step3-PatchRet] any_adopted={_s3_sim_rep.get('any_adopted')} | "
                        f"decisions={_s3_sim_rep.get('decisions')} | VRAM={_s3_sim_rep.get('peak_vram_gb', 0.0):.2f}GB "
                        f"Wall={_s3_sim_rep.get('wall_s', 0.0):.1f}s NF={_s3_sim_rep.get('nonfinite_count', 0)}",
                        flush=True,
                    )
                    for _s3_sp in (_s3_sim_rep.get("spans") or []):
                        _idg = _s3_sp.get("index_diagnostics") or {}
                        _braw = _idg.get("best_raw_cos_by_engine") or {}
                        _bcsls = _idg.get("best_csls_by_engine") or {}
                        if _braw:
                            _eng_s = ", ".join(
                                f"{ek}:raw#{ev['rank']}({ev['fused_sim']:.3f})/csls#{(_bcsls.get(ek) or {}).get('rank', '?')}"
                                for ek, ev in sorted(_braw.items())
                            )
                            print(f"    [SIM-Step3-IndexRanks/{_idg.get('index_total_patches', '?')}] {_eng_s}", flush=True)
                            if "kontakt" in _braw:
                                print(
                                    f"    [SIM-Step3-IndexKontakt] raw#{_braw['kontakt']['rank']}={_braw['kontakt']['label']} ({_braw['kontakt']['fused_sim']:.4f}) | "
                                    f"csls#{(_bcsls.get('kontakt') or {}).get('rank', '?')}={(_bcsls.get('kontakt') or {}).get('label', '?')} ({(_bcsls.get('kontakt') or {}).get('fused_pre', 0.0):.4f})",
                                    flush=True,
                                )
                        _inc_d = _s3_sp.get("incumbent") or {}
                        print(
                            f"    [SIM-Step3-Inc] {_inc_d.get('label')} | cos={_inc_d.get('rank_cos')} byw={_inc_d.get('cos_e_by_win')} | "
                            f"rms={_inc_d.get('rms_db')} bark={_inc_d.get('bark_l1_db')} p05={_inc_d.get('dry_h1_p05_cos')} "
                            f"g7={_inc_d.get('g7_octave_prec')} tun={_inc_d.get('tun_err_ct')}({_inc_d.get('tun_r')}) dg={_inc_d.get('drive_guard_status')}",
                            flush=True,
                        )
                        for _rc_d in (_s3_sp.get("ranked_candidates") or []):
                            _ag_d = _rc_d.get("acoustic_guard") or {}
                            print(
                                f"    [SIM-Step3-Cand #{_rc_d.get('step3_rank', 0):2d}] idxR={_rc_d.get('index_raw_cos_rank')}/C={_rc_d.get('index_csls_rank')} "
                                f"{str(_rc_d.get('label', ''))[:44]:44s} cos={float(_rc_d.get('rank_cos', 0.0)):.4f} byw={_rc_d.get('cos_e_by_win')} "
                                f"rms={float(_rc_d.get('rms_db', -120.0)):5.1f} bark={float(_rc_d.get('bark_l1_db', 24.0)):.2f} "
                                f"p05={float(_rc_d.get('dry_h1_p05_cos', 0.0)):.3f} g7={_rc_d.get('g7_octave_prec')} lag={_rc_d.get('applied_lag_ms')}ms "
                                f"tun={float(_rc_d.get('tun_err_ct', 0.0)):+.1f}({float(_rc_d.get('tun_r', 0.0)):.2f}) "
                                f"p90={_rc_d.get('tun_abs_p90_ct')} sp={_rc_d.get('tun_spread_ct')} "
                                f"pass={_ag_d.get('passed')} blks={_ag_d.get('blocks')}",
                                flush=True,
                            )
                _sim_all_layers_eff = list(_sp_tr.get("layers") or [])
                if _sim_patch:
                    _sp_eng, _sp_pat = ("surge", str(_sim_patch))
                    if ":" in str(_sim_patch) and str(_sim_patch).split(":", 1)[0].lower() in ("surge", "keyscape", "trilian", "serum", "omnisphere", "kontakt"):
                        _sp_eng, _sp_pat = str(_sim_patch).split(":", 1)[0].lower(), str(_sim_patch).split(":", 1)[1]
                    _sp_lyr = {"engine": _sp_eng, "patch": _sp_pat, "weight": 1.0, "transpose_st": 0, "pb_range": 2.0}
                    if _sp_eng == "keyscape":
                        _sp_lyr["db"] = "Keyscape Library.db"
                    elif _sp_eng == "trilian":
                        _sp_lyr["db"] = "Trilian Library.db"
                    elif _sp_eng == "kontakt":
                        _sp_lyr["state"] = _sp_pat.split("#", 1)[0]
                        if "#palm_mute" in _sp_pat.lower():
                            _sp_lyr["articulation"] = "palm_mute"
                            _sp_lyr["vel_range"] = [22, 42]
                        elif "#sustain" in _sp_pat.lower():
                            _sp_lyr["articulation"] = "sustain"
                            _sp_lyr["vel_range"] = [68, 122]
                    if _sp_eng == "kontakt":
                        _sp_tr["layers"] = []
                        _sim_sfz_layers = []
                        _sim_kontakt_layers = [_sp_lyr]
                    else:
                        _sp_tr["layers"] = [_sp_lyr]
                        _sim_sfz_layers = []
                        _sim_kontakt_layers = []
                else:
                    _sim_sfz_layers = [
                        _ly for _ly in _sim_all_layers_eff
                        if str(_ly.get("engine", "")).lower() == "sfz"
                    ] + list(_sp_tr.get("sfz_layers") or [])
                    _sim_kontakt_layers = [
                        _ly for _ly in _sim_all_layers_eff
                        if str(_ly.get("engine", "")).lower() == "kontakt"
                    ]
                    _sp_tr["layers"] = [
                        _ly for _ly in _sim_all_layers_eff
                        if str(_ly.get("engine", "")).lower() not in ("sfz", "kontakt")
                    ]
                # 1:1 Simulator-vs-Pipeline Stage-0 Surge-Guard Parity (`a_osc_drift=0`, `+-2 st` PB range, tine/attack guards!)
                if _sp_tr["layers"]:
                    _apply_stage0_surge_guards_to_track(_sp_tr, ref_arr, sr=RATE)
                    _sp_rp = Path(_td_v) / "sim_recipe.json"
                    _sp_rp.write_text(json.dumps({"song_slug": f"{song_slug}__sim", "tracks": [_sp_tr]}, indent=2), encoding="utf-8")
                    (_sp_o / "render_manifest.json").write_text(json.dumps({"duration_s": dur_s, "bpm": 115.0, "tracks": [{"key": f"sim_{tk}"}]}, indent=2), encoding="utf-8")
                    _http_post_json(
                        f"{live_host_u}/api/native/load_song",
                        {"slug": f"{song_slug}__sim", "sync": True, "force": True, "handoff_dir": str(_sp_h.resolve()), "out_dir": str(_sp_o.resolve()), "recipe_path": str(_sp_rp.resolve())},
                        timeout=180.0,
                    )
                    _http_post_json(
                        f"{live_host_u}/api/native/render_clip",
                        {"track_key": f"sim_{tk}", "t_start": 0.0, "t_end": dur_s, "out_wav": str(_bw), "midi_path": str(_cal_m.resolve()) if _cal_m.is_file() else None},
                        timeout=360.0,
                    )
                    arr = fx.load_44k(_bw)[:n_samples]
                    if len(arr) < n_samples:
                        arr = np.vstack([arr, np.zeros((n_samples - len(arr), 2))])
                    # 1:1 Simulator-vs-Pipeline DryVST-MicroTune Parity (works on BOTH pure-VST & hybrid VST+SFZ!)
                    if (not is_drum_s) and _cal_m.is_file() and float(np.sqrt(np.dot(arr.reshape(-1), arr.reshape(-1)) / max(arr.size, 1) + 1e-18)) > 1e-6:
                        try:
                            _sim_rm_t = ref_arr[:n_samples].mean(axis=1).astype(np.float32)  # REDUCTION_OK: axis=stereo_mid_for_pitch | risk=anti_phase_cancel | preserved=stereo_arr_untouched
                            _sim_dm_t = arr[:n_samples].mean(axis=1).astype(np.float32)      # REDUCTION_OK: axis=stereo_mid_for_pitch | risk=anti_phase_cancel | preserved=stereo_arr_untouched
                            _, _, _s_flo, _s_fhi = adp.infer_acoustic_pitch_band(_sim_rm_t, RATE)
                            _s_ct0, _s_r0 = adp.measure_unwrapped_tuning_cents(_sim_rm_t, _sim_dm_t, RATE, f_lo=_s_flo, f_hi=_s_fhi, max_cents=55.0)
                            if _s_r0 >= 0.36 and 2.5 <= abs(_s_ct0) <= 55.0:
                                _pb_rng_s = float((_sp_tr["layers"][0]).get("pb_range", 2.0) or 2.0)
                                _ns_s, _pbs_s, _ccs_s, _tpb_s, _tmp_s = amp._load_midi_full_events(_cal_m)
                                _ch_s, _prog_s = amp._detect_midi_channel_and_program(_cal_m)
                                _pb_ds = int(round((-_s_ct0 / (_pb_rng_s * 100.0)) * 8192.0))
                                _new_pbs_s = [(float(_pt), int(np.clip(int(_pv) + _pb_ds, -8192, 8191))) for _pt, _pv in _pbs_s]
                                if not any(_pt <= 0.01 for _pt, _ in _new_pbs_s):
                                    _new_pbs_s.insert(0, (0.0, int(np.clip(_pb_ds, -8192, 8191))))
                                _sim_tm_p = Path(_td_v) / f"{tk}_sim_tuned.mid"
                                amp.write_midi_notes(_sim_tm_p, _ns_s, pitch_bends=_new_pbs_s, ccs=_ccs_s, tpb=_tpb_s, tempo=_tmp_s, channel=_ch_s, backup_orig=False, program=_prog_s)
                                _bw_t1 = Path(_td_v) / f"{tk}_sim_tune_p1.wav"
                                _http_post_json(
                                    f"{live_host_u}/api/native/render_clip",
                                    {"track_key": f"sim_{tk}", "t_start": 0.0, "t_end": dur_s, "out_wav": str(_bw_t1), "midi_path": str(_sim_tm_p.resolve())},
                                    timeout=360.0,
                                )
                                _arr_st1 = fx.load_44k(_bw_t1)[:n_samples]
                                if len(_arr_st1) < n_samples:
                                    _arr_st1 = np.vstack([_arr_st1, np.zeros((n_samples - len(_arr_st1), 2))])
                                _s_ct1, _ = adp.measure_unwrapped_tuning_cents(_sim_rm_t, _arr_st1[:n_samples].mean(axis=1).astype(np.float32), RATE, f_lo=_s_flo, f_hi=_s_fhi, max_cents=55.0)  # REDUCTION_OK: axis=stereo_mid_for_pitch | risk=anti_phase_cancel | preserved=stereo_arr_untouched
                                if abs(_s_ct1) < abs(_s_ct0) - 1.5:
                                    arr = _arr_st1
                                    _cal_m = _sim_tm_p
                                    print(f"  [SIM-Stage1 DryVST-MicroTune] {tk}: {_s_ct0:+.1f}ct -> {_s_ct1:+.1f}ct (pb_delta={_pb_ds:+d} @ {_pb_rng_s:.1f}st)", flush=True)
                            # 1:1 Simulator-vs-Pipeline DryVST-SectionTune Parity (uses shared baseline-PB & per-tile guard!)
                            _sim_sec_m0 = arr[:n_samples].mean(axis=1).astype(np.float32)  # REDUCTION_OK: axis=stereo_mid_for_pitch | risk=anti_phase_cancel | preserved=stereo_arr_untouched
                            _s_ts = int(round(16.0 * RATE))
                            _s_tail = int(round(6.0 * RATE))
                            _s_bounds: list[tuple[int, int]] = []
                            _sp_i = 0
                            while _sp_i < n_samples:
                                _sp_e = min(n_samples, _sp_i + _s_ts)
                                if n_samples - _sp_e < _s_tail and _sp_e < n_samples:
                                    _sp_e = n_samples
                                _s_bounds.append((_sp_i, _sp_e))
                                _sp_i = _sp_e
                            _s_tile_errs: list[tuple[int, int, float, float]] = []
                            for _s0_s, _s1_s in _s_bounds:
                                # REDUCTION_OK: axis=tile_rms_activity_gate | risk=none_activity_gate | preserved=per_16s_tile_cents_evaluated_individually
                                _er_s = float(np.sqrt(np.mean(_sim_rm_t[_s0_s:_s1_s] ** 2) + 1e-18))
                                # REDUCTION_OK: axis=tile_rms_activity_gate | risk=none_activity_gate | preserved=per_16s_tile_cents_evaluated_individually
                                _ed_s = float(np.sqrt(np.mean(_sim_sec_m0[_s0_s:_s1_s] ** 2) + 1e-18))
                                if max(_er_s, _ed_s) >= 0.0008 and min(_er_s, _ed_s) >= 3e-4:
                                    _tc_s, _tr_s = adp.measure_unwrapped_tuning_cents(_sim_rm_t[_s0_s:_s1_s], _sim_sec_m0[_s0_s:_s1_s], RATE, f_lo=_s_flo, f_hi=_s_fhi, max_cents=90.0)
                                    if _tr_s >= 0.40:
                                        _s_tile_errs.append((_s0_s, _s1_s, float(_tc_s), float(_tr_s)))
                            _s_worst_bef = max((abs(z[2]) for z in _s_tile_errs), default=0.0)
                            if _s_tile_errs and _s_worst_bef >= 6.0:
                                _pb_rng_st = float((_sp_tr["layers"][0]).get("pb_range", 2.0) or 2.0)
                                _slope_st = (_pb_rng_st * 100.0) / 8192.0
                                _ns_st, _pbs_st, _ccs_st, _tpb_st, _tmp_st = amp._load_midi_full_events(_cal_m)
                                _ch_st, _prog_st = amp._detect_midi_channel_and_program(_cal_m)
                                _s_dpb_list = [
                                    (_s0_s / float(RATE), _s1_s / float(RATE), int(round(-float(np.clip(_tc_s, -75.0, 75.0)) / _slope_st)) if abs(_tc_s) >= 5.0 else 0)
                                    for _s0_s, _s1_s, _tc_s, _ in _s_tile_errs
                                ]
                                _s_sec_pbs = _build_section_tuned_pitch_bends(_pbs_st, 0, _s_dpb_list)
                                _sim_sec_p = Path(_td_v) / f"{tk}_sim_sec_tuned.mid"
                                amp.write_midi_notes(_sim_sec_p, _ns_st, pitch_bends=_s_sec_pbs, ccs=_ccs_st, tpb=_tpb_st, tempo=_tmp_st, channel=_ch_st, backup_orig=False, program=_prog_st)
                                _bw_sec = Path(_td_v) / f"{tk}_sim_tune_sec.wav"
                                _http_post_json(
                                    f"{live_host_u}/api/native/render_clip",
                                    {"track_key": f"sim_{tk}", "t_start": 0.0, "t_end": dur_s, "out_wav": str(_bw_sec), "midi_path": str(_sim_sec_p.resolve())},
                                    timeout=360.0,
                                )
                                _arr_ssec = fx.load_44k(_bw_sec)[:n_samples]
                                if len(_arr_ssec) < n_samples:
                                    _arr_ssec = np.vstack([_arr_ssec, np.zeros((n_samples - len(_arr_ssec), 2))])
                                _sim_sec_ma = _arr_ssec[:n_samples].mean(axis=1).astype(np.float32)  # REDUCTION_OK: axis=stereo_mid_for_pitch | risk=anti_phase_cancel | preserved=stereo_arr_untouched
                                _s_bef_errs = [abs(z[2]) for z in _s_tile_errs]
                                _s_aft_errs: list[float] = []
                                for _s0_s, _s1_s, _tc_b, _ in _s_tile_errs:
                                    _tc_a, _tr_a = adp.measure_unwrapped_tuning_cents(_sim_rm_t[_s0_s:_s1_s], _sim_sec_ma[_s0_s:_s1_s], RATE, f_lo=_s_flo, f_hi=_s_fhi, max_cents=90.0)
                                    _s_aft_errs.append(abs(float(_tc_a)) if _tr_a >= 0.40 else max(abs(float(_tc_a)), abs(float(_tc_b))))
                                _s_sec_ok, _s_sec_d = _should_accept_section_tune(_s_bef_errs, _s_aft_errs)
                                if _s_sec_ok:
                                    arr = _arr_ssec
                                    _cal_m = _sim_sec_p
                                    print(f"  [SIM-Stage1 DryVST-SectionTune] {tk}: worst_16s {_s_sec_d['worst_before']:.1f}ct -> {_s_sec_d['worst_after']:.1f}ct (bad16 {_s_sec_d['n_bad_before']}->{_s_sec_d['n_bad_after']}, med {_s_sec_d['med_before']:.1f}->{_s_sec_d['med_after']:.1f}ct)", flush=True)
                                else:
                                    print(f"  [SIM-Stage1 DryVST-SectionTune] {tk}: skipped (worst_16s {_s_sec_d['worst_before']:.1f}ct -> {_s_sec_d['worst_after']:.1f}ct, regG14={_s_sec_d['n_regressed_g14']})", flush=True)
                        except Exception as _smt_exc:
                            print(f"  [SIM-Stage1 DryVST-MicroTune] WARN {tk}: {_smt_exc}", flush=True)
                else:
                    arr = np.zeros((n_samples, 2), dtype=np.float64)
                if _sim_kontakt_layers:
                    import subprocess as _sp_k8sim
                    import hybrid_step3_patch_retriever as _s3k8sim
                    _venv_k8s = REPO / ".venv" / "Scripts" / "python.exe"
                    _mid_k8s = _cal_m if _cal_m.is_file() else (handoff / tr["midi"])
                    if _venv_k8s.is_file() and _mid_k8s.is_file():
                        _ns_k8s = amp.parse_midi_notes(_mid_k8s)[0]
                        for _ki_s, _lyr_ks in enumerate(_sim_kontakt_layers):
                            _st_ks = str(_lyr_ks.get("state") or _lyr_ks.get("state_path") or _lyr_ks.get("patch") or "").split("#", 1)[0]
                            _st_pk = Path(_st_ks)
                            if not _st_pk.is_absolute():
                                _st_pk = REPO / _st_ks
                            if not _st_pk.is_file():
                                continue
                            _ts0_ks = float(_lyr_ks["t_start_s"]) if _lyr_ks.get("t_start_s") is not None else 0.0
                            _ts1_ks = float(_lyr_ks["t_end_s"]) if _lyr_ks.get("t_end_s") is not None else dur_s
                            _tst_ks = int(_lyr_ks.get("transpose_st") or 0)
                            _pbr_ks = max(0.5, float(_lyr_ks.get("pb_range", 2.0) or 2.0))
                            _etun_ks = float(_sim_tun_ct if _sim_tun_eng else 0.0) + float(_lyr_ks.get("tuning_cents") or 0.0)
                            _vr_ks = _lyr_ks.get("vel_range")
                            _is_e6s = "electri6ity" in str(_st_pk.name).lower()
                            _det_ks = _s3k8sim.compute_electri6ity_detune_shift(_ns_k8s, t_st=_tst_ks, eff_tune_ct=_etun_ks, pb_range=_pbr_ks) if _is_e6s else 0
                            _tst_ks_eff = _tst_ks + _det_ks
                            _etun_ks_eff = _etun_ks - 100.0 * float(_det_ks)
                            _pbv_ks = int(max(0, min(16383, round(8192.0 + (_etun_ks_eff / (100.0 * _pbr_ks)) * 8192.0))))
                            _pmin_ks = int(_lyr_ks.get("note_min", 40 if _is_e6s else 0))
                            _pmax_ks = int(_lyr_ks.get("note_max", 86 if _is_e6s else 127))
                            _k8s_notes = []
                            for nt in _ns_k8s:
                                if float(nt["end"]) > _ts0_ks and float(nt["start"]) < _ts1_ks:
                                    _pk_s = _s3k8sim.fold_kontakt_playable_pitch(
                                        int(nt["pitch"]) + _tst_ks_eff, is_electri6ity=_is_e6s, p_min=_pmin_ks, p_max=_pmax_ks,
                                    )
                                    if _pk_s is not None:
                                        _k8s_notes.append({
                                            "pitch": int(_pk_s),
                                            "start": float(nt["start"]),
                                            "end": min(float(dur_s) - 0.02, float(nt["end"])),
                                            "vel": _s3k8sim.apply_layer_vel_range(int(nt.get("vel", 90)), _vr_ks),
                                        })
                            _ks_spec = Path(_td_v) / f"sim_k8_{_ki_s}.json"
                            _ks_wav = Path(_td_v) / f"sim_k8_{_ki_s}.wav"
                            _ks_spec.write_text(json.dumps({"state": str(_st_pk.resolve()), "dur_s": float(dur_s), "lookahead_comp_s": (0.032 if _is_e6s else 0.0), "treble_split_midi": (_s3k8sim.ELECTRI6ITY_TREBLE_SPLIT_MIDI if _is_e6s else 0), "treble_boost_db": (_s3k8sim.ELECTRI6ITY_TREBLE_PICKUP_BOOST_DB if _is_e6s else 0.0), "pb_val": _pbv_ks, "notes": _k8s_notes, "out_wav": str(_ks_wav)}), encoding="utf-8")
                            _wk_k8s = _s3k8sim.build_kontakt_isolated_worker_script(REPO, multi_job=False)
                            _sp_k8sim.run([str(_venv_k8s), "-u", "-B", "-c", _wk_k8s, str(_ks_spec)], check=True, timeout=360, stdout=_sp_k8sim.DEVNULL, stderr=_sp_k8sim.DEVNULL)
                            _k_s_arr = fx.load_44k(_ks_wav)[:n_samples]
                            if len(_k_s_arr) < n_samples:
                                _k_s_arr = np.vstack([_k_s_arr, np.zeros((n_samples - len(_k_s_arr), 2))])
                            arr = arr + _k_s_arr * float(_lyr_ks.get("gain", 1.0))
                        print(f"  [SIM-Stage1 Kontakt8] Rendered {len(_sim_kontakt_layers)} OS-isolated Kontakt 8 layer(s)", flush=True)
                if (not _sim_patch) and _sim_sfz_layers:
                    import sfz_melodic_engine as _sfz_m
                    _sim_non_sfz = list(_sp_tr.get("layers") or [])
                    _sim_mid_sfz = _cal_m if _cal_m.is_file() else (handoff / tr["midi"])
                    _sim_pfx_sfz = tr.get("post_fx") or {}
                    _sim_vst_rms = float(np.sqrt(np.mean(arr ** 2) + 1e-18)) if _sim_non_sfz else 0.0
                    _sim_vst_share = max(
                        sum(float(_l.get("stack_rms_share", 0.5)) for _l in _sim_non_sfz),
                        1e-3,
                    ) if _sim_non_sfz else 1.0
                    for _lyr_s in _sim_sfz_layers:
                        _sfz_rel = _lyr_s.get("sfz") or _lyr_s.get("patch") or ""
                        _sfz_p = Path(_sfz_rel)
                        if not _sfz_p.is_absolute():
                            _cand_r = REPO.parent / _sfz_rel
                            _sfz_p = _cand_r if _cand_r.exists() else (REPO / _sfz_rel)
                        _ts0 = float(_lyr_s["t_start_s"]) if _lyr_s.get("t_start_s") is not None else 0.0
                        _ts1 = float(_lyr_s["t_end_s"]) if _lyr_s.get("t_end_s") is not None else dur_s
                        _sfz_ct = float(_lyr_s.get("tune_ct", 0.0))
                        _s_arr = _sfz_m.render_sfz_midi(
                            _sfz_p, _sim_mid_sfz, n_samples, sr=RATE,
                            transpose_st=int(_lyr_s.get("transpose_st", 0)),
                            pb_range=float(_lyr_s.get("pb_range", 2.0)),
                            tune_ct=_sfz_ct,
                            attack_s=float(_lyr_s["attack_s"]) if _lyr_s.get("attack_s") is not None else None,
                            release_s=float(_lyr_s["release_s"]) if _lyr_s.get("release_s") is not None else None,
                            vel_exp=float(_lyr_s.get("vel_exp", 1.55)),
                            t_start_s=_ts0, t_end_s=_ts1,
                        )
                        _a_t = max(0, int(round(_ts0 * RATE)))
                        _b_t = min(n_samples, int(round(_ts1 * RATE)))
                        if bool(_lyr_s.get("auto_tune_sfz", True)) and _b_t > _a_t + RATE:
                            _, _, _sfz_flo, _sfz_fhi = adp.infer_acoustic_pitch_band(
                                ref_arr[_a_t:_b_t].mean(axis=1), RATE, default_f_lo=130.0, default_f_hi=1800.0,
                            )
                            _sfz_err, _sfz_r = adp.measure_unwrapped_tuning_cents(
                                ref_arr[_a_t:_b_t].mean(axis=1), _s_arr[_a_t:_b_t].mean(axis=1), RATE,
                                f_lo=_sfz_flo, f_hi=_sfz_fhi, max_cents=60.0,
                            )
                            if _sfz_r >= 0.55 and 3.0 <= abs(_sfz_err) <= 55.0:
                                _sfz_ct -= float(_sfz_err)
                                _s_arr = _sfz_m.render_sfz_midi(
                                    _sfz_p, _sim_mid_sfz, n_samples, sr=RATE,
                                    transpose_st=int(_lyr_s.get("transpose_st", 0)),
                                    pb_range=float(_lyr_s.get("pb_range", 2.0)),
                                    tune_ct=_sfz_ct,
                                    attack_s=float(_lyr_s["attack_s"]) if _lyr_s.get("attack_s") is not None else None,
                                    release_s=float(_lyr_s["release_s"]) if _lyr_s.get("release_s") is not None else None,
                                    vel_exp=float(_lyr_s.get("vel_exp", 1.55)),
                                    t_start_s=_ts0, t_end_s=_ts1,
                                )
                        _hpf_l = float(_lyr_s.get("hpf_hz", _sim_pfx_sfz.get("hpf_hz", 0.0)))
                        _lpf_l = float(_lyr_s.get("lpf_hz", _sim_pfx_sfz.get("lpf_hz", 0.0)))
                        if _hpf_l > 0.0 or _lpf_l > 0.0:
                            _s_arr = fx.filt_band(_s_arr, hpf=_hpf_l if _hpf_l > 0 else None, lpf=_lpf_l if _lpf_l > 0 else None, order=2, sr=RATE)
                        _ms_r = 0.5 * (ref_arr[:, 0] + ref_arr[:, 1])
                        _ss_r = 0.5 * (ref_arr[:, 0] - ref_arr[:, 1])
                        if (100.0 * float(np.sum(_ss_r ** 2) / (np.sum(_ms_r ** 2) + np.sum(_ss_r ** 2) + 1e-18))) < 2.5:
                            _s_arr = fx.to_mono(_s_arr)
                        if bool(_sim_non_sfz) and (_lyr_s.get("stack_rms_share") is not None):
                            _sfz_cur_rms = float(np.sqrt(np.mean(_s_arr ** 2) + 1e-18))
                            _sfz_share_w = float(_lyr_s.get("stack_rms_share", 0.25))
                            if _sim_vst_rms > 1e-7 and _sfz_cur_rms > 1e-7:
                                _s_arr = _s_arr * ((_sim_vst_rms / _sim_vst_share) * (_sfz_share_w / _sfz_cur_rms))
                            else:
                                _s_arr = _s_arr * float(_lyr_s.get("gain", 1.0))
                            arr = arr + _s_arr
                            continue
                        _rev_w = float(_lyr_s.get("room_wet", _sim_pfx_sfz.get("room_wet", 0.24)))
                        _rev_rt = float(_lyr_s.get("room_rt60_s", _sim_pfx_sfz.get("room_rt60_s", 2.1)))
                        if _rev_w > 1e-4:
                            _sec_e95 = _measure_ref_spectral_edges(ref_arr[_a_t:_b_t], RATE)[0] if (_b_t > _a_t + RATE) else 4000.0
                            _def_rlpf = min(2400.0, max(1250.0, _sec_e95 * 0.75))
                            if _lpf_l > 0.0:
                                _def_rlpf = min(_def_rlpf, max(1100.0, _lpf_l * 0.85))
                            _sfz_rlpf = float(_lyr_s.get("room_lpf_hz", _def_rlpf))
                            _s_arr = fx.hall_reverb(_s_arr, rt60_s=_rev_rt, wet=_rev_w, predelay_ms=22.0, hpf=240.0, lpf=_sfz_rlpf, seed=41, sr=RATE)
                        _a_i, _b_i = _a_t, _b_t
                        _fn_i = min(int(round(0.08 * RATE)), max(1, (_b_i - _a_i) // 4))
                        if bool(_lyr_s.get("match_section_rms", True)) and _b_i > _a_i + RATE:
                            _r_ref_s = float(np.sqrt(np.mean(ref_arr[_a_i:_b_i] ** 2) + 1e-14))
                            _r_rnd_s = float(np.sqrt(np.mean(_s_arr[_a_i:_b_i] ** 2) + 1e-14))
                            if _r_ref_s > 1e-6 and _r_rnd_s > 1e-8:
                                _s_arr *= (_r_ref_s / _r_rnd_s) * float(_lyr_s.get("gain", 1.0))
                        else:
                            _s_arr *= float(_lyr_s.get("gain", 1.0))
                        _mask = np.zeros(n_samples, dtype=np.float64)
                        _mask[_a_i:_b_i] = 1.0
                        if _a_i > 0 and _fn_i > 1 and _a_i + _fn_i < _b_i:
                            _mask[_a_i : _a_i + _fn_i] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, _fn_i)))
                        if _b_i < n_samples and _fn_i > 1 and _b_i - _fn_i > _a_i:
                            _mask[_b_i - _fn_i : _b_i] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, _fn_i)))
                        if _sim_non_sfz:
                            _out_m = _mask < 0.05
                            if np.any(_out_m):
                                _r_out_ref = float(np.sqrt(np.mean(ref_arr[_out_m] ** 2) + 1e-14))
                                _r_out_arr = float(np.sqrt(np.mean(arr[_out_m] ** 2) + 1e-14))
                                if _r_out_ref > 1e-6 and _r_out_arr > 1e-8:
                                    _s_arr *= (_r_out_arr / _r_out_ref)
                        arr = arr * (1.0 - _mask[:, None]) + _s_arr * _mask[:, None]
                    print(f"  [SIM-Stage1 MelodicSFZ] Blended {len(_sim_sfz_layers)} SFZ layer(s) into dry bounce", flush=True)
            print(f"  [SIM-Stage1 DryVST] Fresh live Rust host bounce ({live_host_u}{f' patch={_sim_patch}' if _sim_patch else ''})", flush=True)
        elif dry_vst_p.is_file():
            arr = fx.load_44k(dry_vst_p)[:n_samples]
            print(f"  [SIM-Stage1 DryVST] Loaded cached dry bounce -> {dry_vst_p.name}", flush=True)
        else:
            raise FileNotFoundError(f"Cached dry VST bounce not found at {dry_vst_p}; pass --sim-bounce-vst")
        if len(arr) < n_samples:
            arr = np.vstack([arr, np.zeros((n_samples - len(arr), 2))])

        _fmt_d2("1_DryVST", ref_m, arr, is_drum_s)
        _pcs_s = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        _orig_mix_m_s = orig_mix[:n_samples].mean(axis=1).astype(np.float32)
        _sim_a4_hz = float(440.0 * (2.0 ** (_sim_stem_tun_ct / 1200.0))) if ((not is_drum_s) and abs(_sim_stem_tun_ct) >= 8.0) else 440.0

        def _fmt_h1_detail(lbl_h1: str, cur_st: np.ndarray, max_wins: int = 8) -> dict[str, Any]:
            _cm_h = cur_st.mean(axis=1).astype(np.float32)
            _rms_rf_h = float(np.sqrt(np.mean(ref_m.astype(np.float64) ** 2) + 1e-18))
            _rms_cm_h = float(np.sqrt(np.mean(_cm_h.astype(np.float64) ** 2) + 1e-18))
            if _rms_cm_h > 1e-7 and lbl_h1.startswith("1_"):
                _cm_h = (_cm_h * (_rms_rf_h / _rms_cm_h)).astype(np.float32)
            _h1_r = adp.audit_bar_level_harmony_h1(ref_m, _cm_h, RATE, ref_mix_mono=_orig_mix_m_s, is_bass=is_bass_s, a4_ref_hz=_sim_a4_hz)
            print(
                f"  [SIM-H1] {lbl_h1:18s} | {'PASS' if _h1_r.get('passed', True) else 'FAIL'} | "
                f"minCos={_h1_r.get('min_1s_chroma_cos', 1.0):.3f} P05={_h1_r.get('p05_1s_chroma_cos', 1.0):.3f} "
                f"miss={_h1_r.get('missing_tone_events', 0)} wrong={_h1_r.get('wrong_tone_events', 0)} m2x={_h1_r.get('cross_oct_m2_events', 0)} "
                f"n_fail={_h1_r.get('n_failing_windows', 0)}",
                flush=True,
            )
            for _fw in (_h1_r.get("failing_windows") or [])[:max_wins]:
                _ws = str(_fw.get("window", ""))
                print(f"    H1 FAIL {lbl_h1}: {_fw}", flush=True)
                try:
                    _ta, _tb = [float(z.replace("s", "")) for z in _ws.split("-")]
                    _ia, _ib = int(round(_ta * RATE)), min(n_samples, int(round(_tb * RATE)))
                    _nff = 16384
                    _ff = np.fft.rfftfreq(_nff, 1.0 / RATE)
                    _zo = np.abs(np.fft.rfft(ref_m[_ia:_ib] * np.hanning(_ib - _ia), n=_nff)) ** 2
                    _zr = np.abs(np.fft.rfft(_cm_h[_ia:_ib] * np.hanning(_ib - _ia), n=_nff)) ** 2
                    _co, _cr = np.zeros(12), np.zeros(12)
                    _oct_o: list[tuple[float, str]] = []
                    for _m in range(36, 108):
                        _f0 = _sim_a4_hz * (2.0 ** ((_m - 69.0) / 12.0))
                        _mb = (_ff >= _f0 * (2.0 ** (-0.5 / 12.0))) & (_ff <= _f0 * (2.0 ** (0.5 / 12.0)))
                        if np.any(_mb):
                            _eo = float(np.sum(_zo[_mb]))
                            _er = float(np.sum(_zr[_mb]))
                            _co[_m % 12] += _eo
                            _cr[_m % 12] += _er
                            _oct_o.append((_eo, f"{_pcs_s[_m % 12]}{_m // 12 - 1}"))
                    _co = np.sqrt(_co) / max(float(np.max(np.sqrt(_co))), 1e-12)
                    _cr = np.sqrt(_cr) / max(float(np.max(np.sqrt(_cr))), 1e-12)
                    _oct_o.sort(reverse=True)
                    _top_ref_p = ", ".join(nm for _, nm in _oct_o[:6])
                    _w_rms_db = 10.0 * math.log10(float(np.mean(ref_m[_ia:_ib] ** 2)) + 1e-16)
                    _df = sorted(((abs(float(_cr[p] - _co[p])), _pcs_s[p], float(_co[p]), float(_cr[p])) for p in range(12)), reverse=True)[:5]
                    _mnotes = [
                        f"{_pcs_s[int(nn['pitch']) % 12]}{int(nn['pitch']) // 12 - 1}({float(nn['start']):.2f}-{float(nn['end']):.2f} v{int(nn.get('vel', 0))})"
                        for nn in _ns_sim
                        if float(nn["end"]) > _ta and float(nn["start"]) < _tb
                    ]
                    print(
                        f"      refRMS={_w_rms_db:.1f}dB TopRefOct=[{_top_ref_p}] | "
                        + "PC(ref->rend): " + ", ".join(f"{nm}:{ro:.2f}->{rr:.2f}" for _, nm, ro, rr in _df)
                        + " | MIDI: " + (", ".join(_mnotes[:12]) if _mnotes else "NONE"),
                        flush=True,
                    )
                except Exception:
                    pass
            return _h1_r

        _fmt_h1_detail("1_DryVST", arr, max_wins=6)
        # Exact 1:1 parity with canonical `_worker_dry_vst_audit` (BandFloor-HPF + LagAlign + RMS-match + ref_mix_mono!)
        import audio_patch_matcher as _apm_s
        _dv_sim_m = arr.mean(axis=1).astype(np.float64)
        if (not is_bass_s) and (not is_drum_s):
            try:
                _rf01_dv = fx.estimate_robust_band_floor_hz(ref_arr[:n_samples], sr=RATE)
                if _rf01_dv >= 280.0:
                    _dv_sim_m = fx.filt_band(
                        np.column_stack([_dv_sim_m, _dv_sim_m]),
                        hpf=float(np.clip(0.80 * _rf01_dv, 220.0, 2200.0)),
                        lpf=None, order=4, sr=RATE,
                    )[:, 0]
            except Exception:
                pass
        _dv_al_s, _ = _apm_s.auto_align_stem_lag(
            np.column_stack([_dv_sim_m, _dv_sim_m]), np.column_stack([ref_m, ref_m]),
            sr=RATE, max_lag_ms=60.0, min_improve=0.005,
        )
        _dv_al_ms = _dv_al_s[:, 0]
        _rms_rf_dv = float(np.sqrt(np.mean(ref_m.astype(np.float64) ** 2) + 1e-18))
        _rms_dv_dv = float(np.sqrt(np.mean(_dv_al_ms ** 2) + 1e-18))
        if _rms_dv_dv > 1e-7:
            _dv_al_ms = _dv_al_ms * (_rms_rf_dv / _rms_dv_dv)
        _dry_h1_s = adp.audit_bar_level_harmony_h1(
            ref_m, _dv_al_ms.astype(np.float32), RATE,
            ref_mix_mono=_orig_mix_m_s, is_bass=is_bass_s, dry_mode=True, midi_notes=_ns_sim if _ns_sim else None,
            a4_ref_hz=_sim_a4_hz,
        )
        print(
            f"  [SIM-DryH1] 1_DryVST(dry_mode) | {'PASS' if _dry_h1_s.get('passed', True) else 'FAIL'} | "
            f"minCos={_dry_h1_s.get('min_1s_chroma_cos', 1.0):.3f} P05={_dry_h1_s.get('p05_1s_chroma_cos', 1.0):.3f} "
            f"miss={_dry_h1_s.get('missing_tone_events', 0)} wrong={_dry_h1_s.get('wrong_tone_events', 0)} "
            f"m2x={_dry_h1_s.get('cross_oct_m2_events', 0)} n_fail={_dry_h1_s.get('n_failing_windows', 0)}",
            flush=True,
        )
        for _dfw in (_dry_h1_s.get("failing_windows") or [])[:8]:
            _dws = str(_dfw.get("window", ""))
            _dta, _dtb = [float(z.replace("s", "")) for z in _dws.split("-")]
            _dmnotes = [
                f"{_pcs_s[int(nn['pitch']) % 12]}{int(nn['pitch']) // 12 - 1}({float(nn['start']):.2f}-{float(nn['end']):.2f} v{int(nn.get('vel', 0))})"
                for nn in _ns_sim
                if float(nn["end"]) > _dta and float(nn["start"]) < _dtb
            ]
            print(f"    DryH1 FAIL: {_dfw} | MIDI: {', '.join(_dmnotes[:10]) if _dmnotes else 'NONE'}", flush=True)
        if (not is_drum_s) and _dry_h1_s.get("available") and (not bool(_dry_h1_s.get("passed", True))) and _ns_sim:
            _neu_sim_h1 = _audit_neutral_harmonic_midi_h1(
                ref_m, _ns_sim, RATE, ref_mix_mono=_orig_mix_m_s, is_bass=is_bass_s, a4_ref_hz=_sim_a4_hz,
            )
            print(
                f"  [SIM-Neutral-MIDI-H1] {'PASS' if _neu_sim_h1.get('passed') else 'FAIL'} | "
                f"minCos={_neu_sim_h1.get('min_cos', 0.0):.3f} P05={_neu_sim_h1.get('p05', 0.0):.3f} "
                f"miss={_neu_sim_h1.get('miss', 0)} wrong={_neu_sim_h1.get('wrong', 0)} m2x={_neu_sim_h1.get('m2x', 0)}",
                flush=True,
            )

        # Stage 2: BandFloor-HPF + Lag-Align + FX-Invert (100% bit-identical to live_post_fx_workers.py!)
        import audio_patch_matcher as _apm_s
        pfx = tr.get("post_fx") if isinstance(tr.get("post_fx"), dict) else (tr if is_drum_s else {})
        _mhpf_s = float(pfx.get("hpf_hz", tr.get("hpf_hz", 0.0)) or 0.0)
        _mhpf_ord_s = int(pfx.get("hpf_order", tr.get("hpf_order", 2)) or 2)
        if (not is_bass_s) and (not is_drum_s):
            try:
                _ref_f01_s = fx.estimate_robust_band_floor_hz(ref_arr[:n_samples], sr=RATE)
                if _ref_f01_s >= 165.0:
                    _auto_hpf_s = float(np.clip(0.78 * _ref_f01_s, 135.0, 2200.0))
                    if _auto_hpf_s > _mhpf_s:
                        _mhpf_s = _auto_hpf_s
                        _mhpf_ord_s = max(4, _mhpf_ord_s)
                        print(f"  [SIM-Stage2 BandFloorHPF] ref f01={_ref_f01_s:.0f}Hz -> HPF {_mhpf_s:.0f}Hz", flush=True)
            except Exception:
                pass
        if _mhpf_s > 20.0:
            arr = fx.filt_band(arr, hpf=_mhpf_s, lpf=None, order=max(2, _mhpf_ord_s), sr=RATE)
        if (not is_drum_s) and bool(pfx.get("auto_lag_align", True)):
            arr, _sh = _apm_s.auto_align_stem_lag(arr, ref_arr, sr=RATE, max_lag_ms=float(pfx.get("max_lag_ms", 55.0)), min_improve=float(pfx.get("lag_min_improve", 0.012)))
            print(f"  [SIM-Stage2 LagAlign] shift={_sh:+.1f} ms", flush=True)
        elif is_drum_s:
            _sbp_sim = tr.get("sub_boom_pitches")
            if isinstance(_sbp_sim, dict) and bool(_sbp_sim.get("enabled", True)):
                _dm_rel_s0 = (recipe.get("drums") or {}).get("midi")
                _dm_sim_p0 = (Path(_dm_rel_s0) if (_dm_rel_s0 and Path(_dm_rel_s0).is_absolute()) else (handoff / _dm_rel_s0)) if _dm_rel_s0 else None
                _cal_dm_s0 = work_dir / "calibrated_midi" / "drums_calibrated.mid"
                _dm_use_s0 = _cal_dm_s0 if _cal_dm_s0.is_file() else _dm_sim_p0
                if _dm_use_s0 is not None and _dm_use_s0.is_file():
                    _dn_sim_res = amp.parse_midi_notes(_dm_use_s0)
                    _dn_sim_list = _dn_sim_res[0] if isinstance(_dn_sim_res, tuple) else _dn_sim_res
                    arr = fx.apply_drum_sub_boom_split(arr, ref_arr, _dn_sim_list, _sbp_sim, sr=RATE)
                    print(f"  [SIM-Stage2 SubBoomSplit] applied MIDI-driven sub-boom split ({len(_dn_sim_list)} hits)", flush=True)
            if bool(tr.get("auto_lag_align", ("tom" in tk.lower()))):
                arr, _sh_d = _apm_s.auto_align_stem_lag(
                    arr, ref_arr, sr=RATE,
                    max_lag_ms=float(tr.get("max_lag_ms", 35.0 if "tom" in tk.lower() else 28.0)),
                    min_improve=float(tr.get("lag_min_improve", 0.015)),
                )
                print(f"  [SIM-Stage2 DrumLagAlign] shift={_sh_d:+.1f} ms", flush=True)
        _sim_hs3_rep: dict[str, Any] | None = None
        if not is_drum_s:
            try:
                import hybrid_b4_step3_bridge as _hb4_sim  # noqa: PLC0415
                _lyrs_sim = tr.get("layers") or []
                _tr_st_sim = int(_lyrs_sim[0].get("transpose_st", 0) or 0) if (_lyrs_sim and isinstance(_lyrs_sim[0], dict)) else 0
                _sim_hs3_rep = _hb4_sim.analyze_isolated_stem(
                    ref_arr,
                    dry_ref_stereo=arr,
                    midi_notes=_ns_sim or None,
                    sr=RATE,
                    stem_key=tk,
                    is_bass=is_bass_s,
                    transpose_st=_tr_st_sim,
                    pre_tune_cents=float(_sim_stem_tun_ct),
                    run_b4_transcribe=True,
                    b4_model_variant=_b4_model_sim,
                    b4_decode_mode=_b4_decode_sim,
                )
                print(f"  [SIM-Hybrid-B4-Step3] {_hb4_sim.format_hybrid_stem_brief(_sim_hs3_rep)}", flush=True)
                _dg_b4_s = _sim_hs3_rep.get("drive_guard_b4_notes") or {}
                _dg_md_s = _sim_hs3_rep.get("drive_guard_midi_notes") or {}
                print(
                    f"    [SIM-Hybrid-DriveGuard] B4={_dg_b4_s.get('status')}(dOdd={_dg_b4_s.get('delta_tilt_odd_db')},dMid={_dg_b4_s.get('delta_mid_db')},aln={_dg_b4_s.get('aligned_note_frac')},n={_dg_b4_s.get('n_notes_used')}) | "
                    f"MIDI={_dg_md_s.get('status')}(dOdd={_dg_md_s.get('delta_tilt_odd_db')},dMid={_dg_md_s.get('delta_mid_db')},aln={_dg_md_s.get('aligned_note_frac')},n={_dg_md_s.get('n_notes_used')})",
                    flush=True,
                )
            except Exception as _hb4_sim_e:
                print(f"  [SIM-Hybrid-B4-Step3] WARN: {_hb4_sim_e}", flush=True)
        _sim_formant_rep: dict[str, Any] = {}
        if (not is_drum_s) and (not is_bass_s) and _ns_sim:
            try:
                _lyrs_fb_s = tr.get("layers") or []
                _tr_st_fb_s = int(_lyrs_fb_s[0].get("transpose_st", 0) or 0) if (_lyrs_fb_s and isinstance(_lyrs_fb_s[0], dict)) else 0
                _pre_tun_fb_s = float(_sim_tun_ct) if _sim_tun_eng else 0.0
                _fb_notes_s = (
                    [{"pitch": int(n["pitch"]) + _tr_st_fb_s, "start": n["start"], "end": n["end"]} for n in _ns_sim]
                    if _tr_st_fb_s != 0
                    else _ns_sim
                )
                arr, _sim_formant_rep = fx.detect_and_apply_matched_note_formant_filter(
                    arr,
                    ref_arr,
                    _fb_notes_s,
                    sr=RATE,
                    a4_ref_hz=440.0 * (2.0 ** (_pre_tun_fb_s / 1200.0)),
                )
                if _sim_formant_rep.get("engaged"):
                    print(
                        f"  [SIM-Stage2 FormantFilter] ENGAGED ctr={_sim_formant_rep.get('formant_contrast_db')}dB "
                        f"refHInv={_sim_formant_rep.get('ref_h_inv_db', 0.0):+.1f}dB "
                        f"dip={_sim_formant_rep.get('dip_hz', 0.0):.0f}Hz pk={_sim_formant_rep.get('peak_hz', 0.0):.0f}Hz "
                        f"curve={_sim_formant_rep.get('applied_curve')}",
                        flush=True,
                    )
                else:
                    print(
                        f"  [SIM-Stage2 FormantFilter] BYPASS ({_sim_formant_rep.get('reason')}) "
                        f"ctr={_sim_formant_rep.get('formant_contrast_db', 0.0)}dB "
                        f"refHInv={_sim_formant_rep.get('ref_h_inv_db', 0.0):+.1f}dB",
                        flush=True,
                    )
            except Exception as _fb_sim_e:
                print(f"  [SIM-Stage2 FormantFilter] WARN: {_fb_sim_e}", flush=True)
        if (not is_drum_s) and (not is_bass_s):
            _ir_sim_p = handoff / "fx_irs" / f"{tk}_ir.wav"
            _kick_sim_p = handoff / "stems_wet" / "01_kick.wav"
            _kick_sim_arr = fx.load_44k(_kick_sim_p)[:n_samples] if _kick_sim_p.is_file() else None
            import live_post_fx_workers as _lpfx_fxi_s
            _fxi_mono_s = bool(_lpfx_fxi_s.compute_ref_side_share_pct(ref_arr, n_samples) < 0.25)
            arr_fx, _fx_rep = _fxi_s.invert_stem_fx_chain_gpu(
                arr, ref_arr, sr=RATE, stem_key=tk, init_fx=pfx, fx_measured=fx_measured_by_stem.get(tk),
                is_drum=is_drum_s, is_bass=is_bass_s, midi_notes=_ns_sim or None,
                ref_ir_wav_path=_ir_sim_p if _ir_sim_p.is_file() else None,
                kick_audio=_kick_sim_arr,
                hybrid_drive_guard=(_sim_hs3_rep.get("drive_guard_active") if isinstance(_sim_hs3_rep, dict) else None),
                hybrid_step3_readout=(_sim_hs3_rep.get("step3_summary") if isinstance(_sim_hs3_rep, dict) else None),
                mono_out=_fxi_mono_s,
            )
            print(
                f"  [SIM-Stage2 FX-Invert] {_fxi_s.format_learned_fx_brief(_fx_rep)} | "
                f"dg={_fx_rep.get('hybrid_drive_guard_action', 'none')} | "
                f"loss {_fx_rep['loss_before']:.2f}->{_fx_rep['loss_after']:.2f} ({_fx_rep['opt_s']:.2f}s)",
                flush=True,
            )
            print(f"    [SIM-Stage2 FX-Dict] {_fx_rep.get('learned_fx')}", flush=True)
            # Per-pedal tuning ablation if FX-Invert shifted global tuning >= 4 ct!
            try:
                _, _, _ab_flo, _ab_fhi = adp.infer_acoustic_pitch_band(ref_m, RATE)
                _t_dry_ab, _ = adp.measure_unwrapped_tuning_cents(ref_m, arr[:n_samples].mean(axis=1).astype(np.float32), RATE, f_lo=_ab_flo, f_hi=_ab_fhi, max_cents=650.0)
                _t_fx_ab, _ = adp.measure_unwrapped_tuning_cents(ref_m, arr_fx[:n_samples].mean(axis=1).astype(np.float32), RATE, f_lo=_ab_flo, f_hi=_ab_fhi, max_cents=650.0)
                if abs(_t_fx_ab - _t_dry_ab) >= 4.0:
                    import torch as _t_ab
                    _lfx_ab = _fx_rep.get("learned_fx") or {}
                    _xt_ab = _t_ab.from_numpy(np.ascontiguousarray(arr[:n_samples].T, dtype=np.float32)).unsqueeze(0).to("cuda" if _t_ab.cuda.is_available() else "cpu")
                    _ch_ab = _lfx_ab.get("chorus") or {}
                    if float(_ch_ab.get("mix", 0.0)) >= 0.015:
                        _yc_ab = _fxi_s._stereo_chorus_gpu(_t_ab, _xt_ab, _ch_ab["mix"], _ch_ab["rate_hz"], _ch_ab["depth_ms"], RATE, stereo_spread=float(_ch_ab.get("stereo_spread", 1.0)), micro_detune=bool(_ch_ab.get("micro_detune", False)))[0].t().detach().cpu().numpy().mean(axis=1).astype(np.float32)
                        _tc_ab, _rc_ab = adp.measure_unwrapped_tuning_cents(ref_m, _yc_ab, RATE, f_lo=_ab_flo, f_hi=_ab_fhi, max_cents=650.0)
                        print(f"    [SIM-FX-TuneAbl] chorus-only -> {_tc_ab:+.1f}ct (r={_rc_ab:.2f})", flush=True)
                    _rv_ab = _lfx_ab.get("hall_reverb") or {}
                    if float(_rv_ab.get("wet", 0.0)) >= 0.015:
                        _yr_ab = _fxi_s._stereo_hall_reverb_gpu(_t_ab, _xt_ab, _rv_ab["wet"], _rv_ab["rt60_s"], _rv_ab["lpf_hz"], RATE, ir_sec=float(_rv_ab.get("ir_sec", 2.6)), hpf_hz=float(_rv_ab.get("hpf_hz", 200.0)))[0].t().detach().cpu().numpy().mean(axis=1).astype(np.float32)
                        _tr_ab, _rr_ab = adp.measure_unwrapped_tuning_cents(ref_m, _yr_ab, RATE, f_lo=_ab_flo, f_hi=_ab_fhi, max_cents=650.0)
                        print(f"    [SIM-FX-TuneAbl] reverb-only -> {_tr_ab:+.1f}ct (r={_rr_ab:.2f})", flush=True)
                        # Also test pure reverb at wet=0.15, rt60=1.2s, lpf=4000Hz!
                        _yr2_ab = _fxi_s._stereo_hall_reverb_gpu(_t_ab, _xt_ab, 0.15, 1.2, 4000.0, RATE, ir_sec=2.0, hpf_hz=float(_rv_ab.get("hpf_hz", 200.0)))[0].t().detach().cpu().numpy().mean(axis=1).astype(np.float32)
                        _tr2_ab, _rr2_ab = adp.measure_unwrapped_tuning_cents(ref_m, _yr2_ab, RATE, f_lo=_ab_flo, f_hi=_ab_fhi, max_cents=650.0)
                        print(f"    [SIM-FX-TuneAbl] reverb-light(0.15,1.2s) -> {_tr2_ab:+.1f}ct (r={_rr2_ab:.2f})", flush=True)
                    del _xt_ab
            except Exception as _ab_e:
                print(f"    [SIM-FX-TuneAbl] WARN: {_ab_e}", flush=True)
            _fmt_d2("2_PostFXInvert", ref_m, arr_fx, is_drum_s)
            _par_fx2 = fx.compare_stem_fx_parity(
                ref_arr, arr_fx, sr=RATE, fx_measured=fx_measured_by_stem.get(tk),
                is_drum=is_drum_s, midi_notes=_ns_sim or None,
            )
            print(f"  [SIM-Cat11 2_FX]  {'PASS' if _par_fx2['passed'] else 'FAIL'} | missing={_par_fx2.get('missing_fx')} | excess={_par_fx2.get('excess_fx')}", flush=True)
        else:
            arr_fx = arr
            print(f"  [SIM-Stage2 FX-Invert] skipped (canonical drum/bass path)", flush=True)

        # Stage 3: DDSP-Strip (symmetric reference-adaptive stereo/mono parity with live_post_fx_workers.py!)
        import live_post_fx_workers as _lpfx_sim_m
        _ddsp_cfg = pfx.get("ddsp_channel_strip") if isinstance(pfx.get("ddsp_channel_strip"), dict) else {}
        _ddsp_hpf = float(pfx.get("hpf_hz", tr.get("hpf_hz", 0.0)) or 0.0)
        _ref_side_pct_sim = _lpfx_sim_m.compute_ref_side_share_pct(ref_arr, n_samples)
        _mono_s = bool(pfx.get("mono_out", tr.get("mono_out", False)))
        if _ref_side_pct_sim < 0.25:
            _mono_s = True
        elif is_drum_s and _mono_s and _ref_side_pct_sim >= 3.0 and (tr.get("width_match_ref", True) is not False):
            _mono_s = False
            print(f"  [SIM-StereoDrum] ref Side={_ref_side_pct_sim:.1f}% >= 3.0% -> preserving true stereo", flush=True)
        arr_ddsp, _st_rep = _ddsp_s.optimize_stem_channel_strip_gpu(
            arr_fx, ref_arr, sr=RATE, stem_key=tk, is_drum=is_drum_s, is_bass=is_bass_s,
            hpf_hz=_ddsp_hpf if _ddsp_hpf > 20.0 else 0.0,
            max_eq_db=float(_ddsp_cfg.get("max_eq_db", 10.5)),
            max_gain_db=float(_ddsp_cfg.get("max_gain_db", 8.5)),
            section_s=float(_ddsp_cfg.get("section_s", 4.0)),
            n_steps=int(_ddsp_cfg.get("n_steps", 75)),
            enable_width_match=False, mono_out=_mono_s,
            midi_notes=(None if (is_drum_s or is_bass_s) else (_ns_sim or None)),
        )
        _mb = _st_rep.get("mb_comp") or {}
        _td_r = _st_rep.get("transient_designer") or {}
        _td_str = (
            f" | TD(atk={_td_r.get('attack_db'):+.1f},sus={_td_r.get('sustain_db'):+.1f},mk={_td_r.get('makeup_db', 0.0):+.1f},pk={_td_r.get('hit_pk_before_db'):+.1f}->{_td_r.get('hit_pk_after_db'):+.1f},tail={_td_r.get('tail_exc_before_pct')}->{_td_r.get('tail_exc_after_pct')}%)"
            if _td_r.get("enabled")
            else (f" | TD_skip({_td_r.get('skip_reason')})" if _td_r.get("skip_reason") else "")
        )
        print(
            f"  [SIM-Stage3 DDSP-Strip] loss {_st_rep['loss_before']:.2f}->{_st_rep['loss_after']:.2f} | "
            f"P95={_st_rep['p95_abs_gain_db']:.2f}dB | eq[17..20]={(_st_rep.get('eq_mean_db') or [])[17:21]} | "
            f"mb_makeup={_mb.get('makeup_db')} | mb_max_gr={_mb.get('max_gr_db_by_band')}{_td_str}",
            flush=True,
        )
        _fmt_d2("3_PostDDSPStrip", ref_m, arr_ddsp, is_drum_s)
        _r4_s3 = fx.audit_fx_timelines_rolling(ref_arr, arr_ddsp, sr=RATE, is_drum=is_drum_s)
        _par_s3 = fx.compare_stem_fx_parity(
            ref_arr, arr_ddsp, sr=RATE, fx_measured=fx_measured_by_stem.get(tk),
            rolling_audit=_r4_s3, is_drum=is_drum_s, midi_notes=_ns_sim or None,
        )
        _rf_s3 = [f"[{w['t0_s']:.0f}-{w['t1_s']:.0f}s]:{','.join(w['reasons'])}" for w in (_r4_s3.get("failing_windows") or [])[:4]]
        print(f"  [SIM-Cat11 3_DDSP] {'PASS' if (_par_s3['passed'] and not _rf_s3) else 'FAIL'} | missing={_par_s3.get('missing_fx')} | excess={_par_s3.get('excess_fx')} | rolling={_rf_s3}", flush=True)

        # Stage 3B: DrumReverb-Parity (1:1 shared call with live_post_fx_workers.py!)
        arr_ddsp_pre_rev = arr_ddsp
        _dr_sim_log = None
        if is_drum_s:
            import live_post_fx_workers as _lpfx_sim
            _dm_rel_s = (recipe.get("drums") or {}).get("midi")
            arr_ddsp, _dr_sim_log = _lpfx_sim.apply_drum_reverb_parity(
                arr_ddsp, ref_arr, tk, sr=RATE, drum_midi_rel=_dm_rel_s, handoff=handoff,
                mono_out=_mono_s, fx_measured=fx_measured_by_stem.get(tk),
                midi_notes=_ns_sim or None,
            )
            if _dr_sim_log:
                print(f"  [SIM-Stage3B]{_dr_sim_log}", flush=True)
                _fmt_d2("3B_PostDrumRev", ref_m, arr_ddsp, is_drum_s)

        # Stage 4: WidthMatch
        arr_wm = fx.to_mono(arr_ddsp) if _mono_s else fx.match_stereo_width_to_ref(arr_ddsp, ref_arr, sr=RATE, is_drum=is_drum_s)
        _fmt_d2("4_PostWidthMatch", ref_m, arr_wm, is_drum_s)
        _r4_s4 = fx.audit_fx_timelines_rolling(ref_arr, arr_wm, sr=RATE, is_drum=is_drum_s)
        _par_s4 = fx.compare_stem_fx_parity(
            ref_arr, arr_wm, sr=RATE, fx_measured=fx_measured_by_stem.get(tk),
            rolling_audit=_r4_s4, is_drum=is_drum_s, midi_notes=_ns_sim or None,
        )
        _rf_s4 = [f"[{w['t0_s']:.0f}-{w['t1_s']:.0f}s]:{','.join(w['reasons'])}" for w in (_r4_s4.get("failing_windows") or [])[:4]]
        print(f"  [SIM-Cat11 4_WM]   {'PASS' if (_par_s4['passed'] and not _rf_s4) else 'FAIL'} | missing={_par_s4.get('missing_fx')} | excess={_par_s4.get('excess_fx')} | rolling={_rf_s4}", flush=True)

        # Stage 5: SilenceGate + DC + AntiClick (EXACT final output — 1:1 parity with live_post_fx_workers.py!)
        _fxm_sim_sg = fx_measured_by_stem.get(tk) or {}
        _ref_wet_sim = float(_fxm_sim_sg.get("wet_ratio", 0.0) or 0.0)
        _ref_wet_pct_sim = float(_fxm_sim_sg.get("wet_mix_est_pct", 0.0) or 0.0)
        if is_bass_s and _ref_wet_sim < 0.05:
            arr_fin = fx.apply_ref_true_silence_gate(
                arr_wm, ref_arr, sr=RATE, win_ms=110.0, abs_floor_db=-48.0, rel_floor_db=28.0, fade_ms=35.0,
            )
        elif is_drum_s and ((_dr_sim_log is not None) or (_ref_wet_pct_sim >= 8.0) or (_ref_wet_sim >= 0.08)):
            arr_fin = fx.apply_ref_true_silence_gate(
                arr_wm, ref_arr, sr=RATE, abs_floor_db=-66.5, rel_floor_db=46.0,
            )
        else:
            arr_fin = fx.apply_ref_true_silence_gate(arr_wm, ref_arr, sr=RATE)
        arr_fin = _dspi_s.enforce_dc_block(arr_fin, sr=RATE, fc_hz=18.0)
        arr_fin = _dspi_s.enforce_anti_click_guard(arr_fin, sr=RATE, min_fade_ms=4.0)
        if _mono_s:
            arr_fin = fx.to_mono(arr_fin)
        _rend_side_pct_sim = _lpfx_sim_m.compute_ref_side_share_pct(arr_fin, n_samples)
        _rend_s_sig = 0.5 * (arr_fin[:n_samples, 0].astype(np.float64) - arr_fin[:n_samples, 1].astype(np.float64))
        _rend_s_dbfs = 20.0 * math.log10(float(np.sqrt(np.mean(_rend_s_sig * _rend_s_sig) + 1e-30)) + 1e-15)
        print(
            f"  [SIM-Stereo] 5_FinalStem | mono_out={_mono_s} | refSide={_ref_side_pct_sim:.2f}% -> rendSide={_rend_side_pct_sim:.2f}% (sideRMS={_rend_s_dbfs:.1f}dBFS)",
            flush=True,
        )
        _d2_fin = _fmt_d2("5_FinalStem", ref_m, arr_fin, is_drum_s)
        # Gate D1 strict (is_drum=False) click trace across stages + cached rendered stem on disk
        for _d1l, _d1a in [("1_DryVST", arr), ("3_DDSP+Rev", arr_ddsp), ("5_FinalStem", arr_fin)]:
            _r_d1 = adp.audit_step_clicks_d1(ref_arr, _d1a[:n_samples], RATE, max_excess_clicks=0, is_drum=False)
            if _r_d1["rend_clicks"] > 0 or _r_d1["excess_clicks"] > 0:
                print(f"  [SIM-D1-Strict] {_d1l:12s} | rend={_r_d1['rend_clicks']} exc={_r_d1['excess_clicks']} max={_r_d1['max_excess_step_amp']:.4f} top={_r_d1.get('top_excess_clicks', [])[:4]}", flush=True)
        _disk_st = out_dir / "stems_rendered" / f"{tk}.wav"
        if _disk_st.is_file():
            _da = fx.load_44k(_disk_st)[:n_samples]
            _r_d1d = adp.audit_step_clicks_d1(ref_arr, _da, RATE, max_excess_clicks=0, is_drum=False)
            print(f"  [SIM-D1-Strict] {'DiskPostStg5':12s} | rend={_r_d1d['rend_clicks']} exc={_r_d1d['excess_clicks']} max={_r_d1d['max_excess_step_amp']:.4f} top={_r_d1d.get('top_excess_clicks', [])[:4]}", flush=True)
        _fmt_h1_detail("5_FinalStem", arr_fin, max_wins=8)
        # Exact Step-3B 16s-tile Gate D2 check (1:1 with Step-3B tiles so quiet outro tiles like [240-260s] are verified!)
        _sim_g27_fin: dict[str, Any] = {}
        try:
            _fin_m = arr_fin.mean(axis=1).astype(np.float32)
            _ts_sim = max(int(round(6.0 * RATE)), int(round(16.0 * RATE)))
            _tail_sim = int(round(6.0 * RATE))
            _p_sim = 0
            _act_t_cnt = 0
            _t_fails = []
            while _p_sim < n_samples:
                _s0_t = _p_sim
                _s1_t = min(n_samples, _p_sim + _ts_sim)
                if n_samples - _s1_t < _tail_sim and _s1_t < n_samples:
                    _s1_t = n_samples
                _p_sim = _s1_t
                _rm_t = ref_m[_s0_t:_s1_t]
                _fm_t = _fin_m[_s0_t:_s1_t]
                if max(float(np.sqrt(np.mean(_rm_t ** 2) + 1e-18)), float(np.sqrt(np.mean(_fm_t ** 2) + 1e-18))) < 0.0008:
                    continue
                _act_t_cnt += 1
                _d2_t = adp.audit_hf_static_sizzle_d2(
                    _rm_t, _fm_t, RATE,
                    t_offset=_s0_t / float(RATE), is_drum=is_drum_s, strict_mix_mode=False,
                )
                if not _d2_t.get("passed", True):
                    _fw_t = "; ".join(f"[{w['window']}:{','.join(w['reasons'])}]" for w in (_d2_t.get("failing_windows") or [])[:3])
                    _t_fails.append(f"[{_s0_t/RATE:.0f}-{_s1_t/RATE:.0f}s B17={_d2_t.get('worst_active_bark17_23_db', 0.0):+.1f}dB {_fw_t}]")
            # Also check Step-3B Gate 16 flatness parity per 16s tile (catches 01_kick drum <= 2.80x!)
            _g16_fails = []
            _p_sim16 = 0
            while _p_sim16 < n_samples:
                _s0_16 = _p_sim16
                _s1_16 = min(n_samples, _p_sim16 + _ts_sim)
                if n_samples - _s1_16 < _tail_sim and _s1_16 < n_samples:
                    _s1_16 = n_samples
                _p_sim16 = _s1_16
                _La16, _Ra16 = ref_m[_s0_16:_s1_16], _fin_m[_s0_16:_s1_16]
                _rl16 = float(20.0 * math.log10(float(np.sqrt(np.mean(_La16 * _La16))) + 1e-12))
                _rr16 = float(20.0 * math.log10(float(np.sqrt(np.mean(_Ra16 * _Ra16))) + 1e-12))
                if max(_rl16, _rr16) <= -48.0:
                    continue
                from scipy.signal import stft as _stft_s16
                _f16, _, _ZL16 = _stft_s16(_La16, fs=RATE, nperseg=2048, noverlap=1024)
                _, _, _ZR16 = _stft_s16(_Ra16, fs=RATE, nperseg=2048, noverlap=1024)
                _fb16 = (_f16 >= 220.0) & (_f16 <= 6000.0)
                _pL16 = np.abs(_ZL16[_fb16]) ** 2 + 1e-18
                _pR16 = np.abs(_ZR16[_fb16]) ** 2 + 1e-18
                _hfsh16 = float(np.sum(_pL16) / max(float(np.sum(np.abs(_ZL16) ** 2 + 1e-18)), 1e-18))
                _eL16, _eR16 = _pL16.mean(axis=0), _pR16.mean(axis=0)
                _aL16 = _eL16 > max(float(np.percentile(_eL16, 90)) * 0.05, (float(np.percentile(_eL16, 99)) * 0.03) if is_drum_s else 0.0)
                _aR16 = _eR16 > max(float(np.percentile(_eR16, 90)) * 0.05, (float(np.percentile(_eR16, 99)) * 0.03) if is_drum_s else 0.0)
                if is_drum_s and int(np.sum(_aL16 & _aR16)) >= 6:
                    _aL16 = _aR16 = _aL16 & _aR16
                _flL16 = float(np.median(np.exp(np.mean(np.log(_pL16[:, _aL16]), axis=0)) / _eL16[_aL16])) if np.any(_aL16) else 0.0
                _flR16 = float(np.median(np.exp(np.mean(np.log(_pR16[:, _aR16]), axis=0)) / _eR16[_aR16])) if np.any(_aR16) else 0.0
                _rat16 = (_flR16 / max(_flL16, 1e-6)) if (_hfsh16 >= 0.08 or (is_drum_s and _flL16 >= 0.002)) else 1.0
                _bad_fl16 = (is_drum_s and _rl16 > -48.0 and _flL16 >= 0.002 and _rat16 > 2.8) or ((not is_drum_s) and _hfsh16 >= 0.08 and _rl16 > -46.0 and _rr16 > -46.0 and _flL16 >= 0.012 and (_rat16 < 0.20 or _rat16 > 4.5))
                if abs(_rr16 - _rl16) > 6.0 or _bad_fl16:
                    _g16_fails.append(f"[{_s0_16/RATE:.0f}-{_s1_16/RATE:.0f}s rmsD={_rr16-_rl16:+.1f}dB flat={_flR16:.4f}/{_flL16:.4f}({_rat16:.2f}x)]")
                if is_drum_s and _flL16 >= 0.002 and _rat16 > 2.2:
                    print(f"    [SIM-G16-Margin] [{_s0_16/RATE:.0f}-{_s1_16/RATE:.0f}s] rmsD={_rr16-_rl16:+.1f}dB flat={_flR16:.4f}/{_flL16:.4f}({_rat16:.2f}x)", flush=True)
                if is_drum_s and (_s0_16 / RATE) >= 230.0:
                    _d2_tail = adp.audit_hf_static_sizzle_d2(_La16, _Ra16, RATE, t_offset=_s0_16 / float(RATE), is_drum=True, strict_mix_mode=False)
                    _d2_tail_hi = adp.audit_hf_static_sizzle_d2(_La16, _Ra16 * (10.0 ** (1.5 / 20.0)), RATE, t_offset=_s0_16 / float(RATE), is_drum=True, strict_mix_mode=False)
                    _d2_t_dd = adp.audit_hf_static_sizzle_d2(_La16, arr_ddsp_pre_rev[_s0_16:_s1_16].mean(axis=1).astype(np.float32) * (10.0 ** (1.5 / 20.0)), RATE, t_offset=_s0_16 / float(RATE), is_drum=True, strict_mix_mode=False)
                    print(
                        f"    [SIM-D2-Tail] [{_s0_16/RATE:.0f}-{_s1_16/RATE:.0f}s] 5_Fin={_d2_tail.get('worst_active_bark17_23_db', 0.0):+.1f}dB "
                        f"| +1.5dB: 3_PreRev={_d2_t_dd.get('worst_active_bark17_23_db', 0.0):+.1f}dB ({[w['window']+':'+','.join(w['reasons']) for w in (_d2_t_dd.get('failing_windows') or [])[:2]]}) "
                        f"5_Fin={_d2_tail_hi.get('worst_active_bark17_23_db', 0.0):+.1f}dB ({[w['window']+':'+','.join(w['reasons']) for w in (_d2_tail_hi.get('failing_windows') or [])[:2]]})",
                        flush=True,
                    )
            print(
                f"  [SIM-Step3B-D2]   {'PASS' if not _t_fails else 'FAIL'} | "
                f"active_tiles={_act_t_cnt} | tile_fails={'; '.join(_t_fails) if _t_fails else 'none'}",
                flush=True,
            )
            print(
                f"  [SIM-Step3B-G16]  {'PASS' if not _g16_fails else 'FAIL'} | "
                f"tile_fails={'; '.join(_g16_fails[:6]) if _g16_fails else 'none'}",
                flush=True,
            )
            # Exact Gate 2 (20ms EnvCorr), Gate 7 (Octave-Aware Pitch Precision C2-C7), & Gate 12 (CQT Semitone Voicing)
            # across all active 16s tiles on BOTH 1_DryVST and 5_FinalStem (1:1 parity with audio_diagnostics_pro!)
            if not is_drum_s:
                for _g27_lbl, _g27_sig in [("1_DryVST", arr.mean(axis=1).astype(np.float32)), ("5_FinalStem", _fin_m)]:
                    _g2_vals, _g7_vals, _g12m_vals, _g12w_vals = [], [], [], []
                    _g2_fails, _g7_fails, _g12_fails = [], [], []
                    _ex_agg: dict[str, int] = {}
                    _ms_agg: dict[str, int] = {}
                    _p_27 = 0
                    _song_rms_27 = float(np.sqrt(np.mean(ref_m.astype(np.float64) ** 2) + 1e-18))
                    while _p_27 < n_samples:
                        _a0 = _p_27
                        _a1 = min(n_samples, _p_27 + _ts_sim)
                        if n_samples - _a1 < _tail_sim and _a1 < n_samples:
                            _a1 = n_samples
                        _p_27 = _a1
                        _La = ref_m[_a0:_a1].astype(np.float64)
                        _Ra = _g27_sig[_a0:_a1].astype(np.float64)
                        if float(np.sqrt(np.mean(_La * _La) + 1e-18)) < max(0.0008, _song_rms_27 * 0.08):
                            continue
                        _r_l_a = float(np.sqrt(np.mean(_La * _La) + 1e-18))
                        _r_r_a = float(np.sqrt(np.mean(_Ra * _Ra) + 1e-18))
                        if _r_r_a > 1e-7 and _g27_lbl == "1_DryVST":
                            _Ra = _Ra * (_r_l_a / _r_r_a)
                        _nd_t = adp.compute_null_and_decay(_La, _Ra, RATE)
                        _ev_t = float(_nd_t.get("env_corr_20ms", 0.0))
                        _cq_t = adp.compute_octave_aware_pitch_confusion(
                            _La, _Ra, RATE, t_offset=_a0 / float(RATE), song_ref_rms=_song_rms_27,
                            a4_ref_hz=_sim_a4_hz, is_drum=is_drum_s,
                        )
                        _pr_t = float(_cq_t.get("octave_aware_precision", 0.0))
                        for _ep in (_cq_t.get("top_extra_pitches") or [])[:6]:
                            _ex_agg[str(_ep["note"])] = _ex_agg.get(str(_ep["note"]), 0) + int(_ep.get("extra_frames", 0))
                        for _mp_i in (_cq_t.get("top_missing_pitches") or [])[:6]:
                            _ms_agg[str(_mp_i["note"])] = _ms_agg.get(str(_mp_i["note"]), 0) + int(_mp_i.get("missing_frames", 0))
                        _Ldb = _cq_t["db_l"]
                        _Rdb = _cq_t["db_r"]
                        _aL = _Ldb > -28.0
                        _aR = _Rdb > -28.0
                        _df = _Rdb - _Ldb
                        _ms_p = float(100.0 * np.sum(_aL & (_df < -10.0)) / max(1, int(np.sum(_aL)))) if int(np.sum(_aL)) >= 45 else 0.0
                        _wr_p = float(100.0 * np.sum(_aR & (_df > 10.0)) / max(1, int(np.sum(_aR)))) if int(np.sum(_aR)) >= 45 else 0.0
                        _g2_vals.append(_ev_t)
                        _g7_vals.append(_pr_t)
                        _g12m_vals.append(_ms_p)
                        _g12w_vals.append(_wr_p)
                        _wtag = f"{_a0/RATE:.0f}-{_a1/RATE:.0f}s"
                        if _ev_t < 0.45:
                            _g2_fails.append(f"[{_wtag}:{_ev_t:.3f}]")
                        if _pr_t < 0.64:
                            _g7_fails.append(f"[{_wtag}:{_pr_t:.3f}]")
                        if _ms_p > 36.0 or _wr_p > 36.0:
                            _g12_fails.append(f"[{_wtag}:m={_ms_p:.0f}%/w={_wr_p:.0f}%]")
                    if _g7_vals:
                        _top_ex = sorted(_ex_agg.items(), key=lambda z: -z[1])[:6]
                        _top_ms = sorted(_ms_agg.items(), key=lambda z: -z[1])[:6]
                        print(
                            f"  [SIM-G2/G7/G12] {_g27_lbl:11s} | "
                            f"G2_Env={'PASS' if not _g2_fails else 'FAIL'}(med={float(np.median(_g2_vals)):.3f},min={min(_g2_vals):.3f},fail={len(_g2_fails)}/{len(_g2_vals)}) | "
                            f"G7_Prec={'PASS' if not _g7_fails else 'FAIL'}(med={float(np.median(_g7_vals)):.3f},min={min(_g7_vals):.3f},fail={len(_g7_fails)}/{len(_g7_vals)}) | "
                            f"G12_CQT={'PASS' if not _g12_fails else 'FAIL'}(medM={float(np.median(_g12m_vals)):.1f}%,medW={float(np.median(_g12w_vals)):.1f}%,maxM={max(_g12m_vals):.1f}%,maxW={max(_g12w_vals):.1f}%,fail={len(_g12_fails)}/{len(_g12m_vals)})",
                            flush=True,
                        )
                        print(
                            f"    [SIM-G7/G12-Top] {_g27_lbl:11s} | extra={_top_ex} | missing={_top_ms}",
                            flush=True,
                        )
                        if _g27_lbl == "5_FinalStem":
                            _sim_g27_fin = {
                                "g2_env_med": float(np.median(_g2_vals)),
                                "g2_env_fail": int(len(_g2_fails)),
                                "g7_prec_med": float(np.median(_g7_vals)),
                                "g7_prec_fail": int(len(_g7_fails)),
                                "g12_med_miss_pct": float(np.median(_g12m_vals)),
                                "g12_med_wrong_pct": float(np.median(_g12w_vals)),
                                "g12_fail": int(len(_g12_fails)),
                                "g12_total": int(len(_g12m_vals)),
                            }
            else:
                # Stage 6A Arm 2: Read-only tightened-QA drum tile audit (EXACT 1:1 with prepare_stem_contiguous_tiles / --rescore-dir!)
                _dr_sim_fails: dict[str, int] = {}
                _dr_sim_tot = 0
                _dr_sim_tiles = 0
                _dr_sim_g6b: list[str] = []
                _dr_sim_examples: list[str] = []
                with tempfile.TemporaryDirectory(prefix="sim_dqa_") as _td_dq:
                    _td_dqp = Path(_td_dq)
                    _, _dq_tasks = adp.prepare_stem_contiguous_tiles(
                        ref_m, _fin_m, RATE, _td_dqp, tk,
                        midi_notes=_ns_sim or None,
                        ref_mix_mono=_orig_mix_m_s,
                        ref_stereo_full=ref_arr[:n_samples],
                    )
                    for _dq_tk in _dq_tasks:
                        _rep_dq = adp._run_contiguous_tile_worker(_dq_tk)
                        if _rep_dq.get("status") == "SILENT_OK":
                            continue
                        _dr_sim_tiles += 1
                        _t0_dq = float(_rep_dq.get("t0_s", 0.0))
                        for _g_dq in (_rep_dq.get("gates") or []):
                            if str(_g_dq.get("status", "")).upper() == "FAIL":
                                _gn = str(_g_dq.get("gate", ""))
                                _dr_sim_fails[_gn] = _dr_sim_fails.get(_gn, 0) + 1
                                _dr_sim_tot += 1
                                if len(_dr_sim_examples) < 6:
                                    _dr_sim_examples.append(f"{_rep_dq.get('prefix')}:{_gn[:22]}={_g_dq.get('measured')}")
                        for _df6b in ((_rep_dq.get("drum_articulation_continuity") or {}).get("defects") or []):
                            _dr_sim_g6b.append(f"{_t0_dq + float(_df6b['t1_s']):.2f}->{_t0_dq + float(_df6b['t2_s']):.2f}s(val={_df6b['valley_ratio_db']:.1f}dB)")
                import true_mix_residual_bridge as _tmrb_dq
                _tm_dq = _tmrb_dq.evaluate_true_mix_residual_bridge(
                    ref_arr[:n_samples], {tk: arr_fin[:n_samples]}, stems_ref={tk: ref_arr[:n_samples]}, sr=RATE,
                )
                _stk_dq = (_tm_dq.get("full_mix_vs_orig") or {}).get("stokes") or {}
                print(
                    f"  [SIM-DrumQA-Strict] {'PASS' if _dr_sim_tot == 0 else 'FAIL'} | hard_fails={_dr_sim_tot} across {_dr_sim_tiles} tiles | "
                    f"by_gate={_dr_sim_fails} | G6b={_dr_sim_g6b[:4]} | "
                    f"S3(<180Hz={_stk_dq.get('s3_lt180_rend_signed_mean')}, 1-12k={_stk_dq.get('s3_1_12k_rend_signed_mean')})",
                    flush=True,
                )
                if _dr_sim_examples:
                    print(f"    [SIM-DrumQA-Examples] {_dr_sim_examples}", flush=True)
            if _g16_fails:
                # Print 3_PostDDSPStrip vs 5_FinalStem Gate-16 diagnostic + section LPF knots for failing tiles
                _ddsp_m = arr_ddsp.mean(axis=1).astype(np.float32)
                _lpf_k = _st_rep.get("lpf_hz_by_section") or _st_rep.get("section_lpf_hz") or []
                print(f"    [SIM-G16-Info] DDSP lpf_min={min(_lpf_k) if _lpf_k else -1:.0f}Hz lpf_tail={_lpf_k[-6:] if _lpf_k else []} | eq_lo_hi={(_st_rep.get('eq_mean_db') or [])}", flush=True)
                for _g16_lbl, _g16_sig in [("1_DryVST", arr.mean(axis=1).astype(np.float32)), ("3_DDSP", _ddsp_m)]:
                    _gf_s = []
                    _p_s = 0
                    while _p_s < n_samples:
                        _a0 = _p_s
                        _a1 = min(n_samples, _p_s + _ts_sim)
                        if n_samples - _a1 < _tail_sim and _a1 < n_samples:
                            _a1 = n_samples
                        _p_s = _a1
                        _La_s, _Ra_s = ref_m[_a0:_a1], _g16_sig[_a0:_a1]
                        _rl_s = float(20.0 * math.log10(float(np.sqrt(np.mean(_La_s * _La_s))) + 1e-12))
                        _rr_s = float(20.0 * math.log10(float(np.sqrt(np.mean(_Ra_s * _Ra_s))) + 1e-12))
                        if max(_rl_s, _rr_s) <= -48.0:
                            continue
                        from scipy.signal import stft as _stft_s16b
                        _f_s, _, _ZL_s = _stft_s16b(_La_s, fs=RATE, nperseg=2048, noverlap=1024)
                        _, _, _ZR_s = _stft_s16b(_Ra_s, fs=RATE, nperseg=2048, noverlap=1024)
                        _fb_s = (_f_s >= 220.0) & (_f_s <= 6000.0)
                        _pL_s = np.abs(_ZL_s[_fb_s]) ** 2 + 1e-18
                        _pR_s = np.abs(_ZR_s[_fb_s]) ** 2 + 1e-18
                        _eL_s, _eR_s = _pL_s.mean(axis=0), _pR_s.mean(axis=0)
                        _aL_s = _eL_s > max(float(np.percentile(_eL_s, 90)) * 0.05, (float(np.percentile(_eL_s, 99)) * 0.03) if is_drum_s else 0.0)
                        _aR_s = _eR_s > max(float(np.percentile(_eR_s, 90)) * 0.05, (float(np.percentile(_eR_s, 99)) * 0.03) if is_drum_s else 0.0)
                        if is_drum_s and int(np.sum(_aL_s & _aR_s)) >= 6:
                            _aL_s = _aR_s = _aL_s & _aR_s
                        _flL_s = float(np.median(np.exp(np.mean(np.log(_pL_s[:, _aL_s]), axis=0)) / _eL_s[_aL_s])) if np.any(_aL_s) else 0.0
                        _flR_s = float(np.median(np.exp(np.mean(np.log(_pR_s[:, _aR_s]), axis=0)) / _eR_s[_aR_s])) if np.any(_aR_s) else 0.0
                        _rt_s = _flR_s / max(_flL_s, 1e-6)
                        if is_drum_s and _flL_s >= 0.002 and _rt_s > 2.8:
                            _gf_s.append(f"[{_a0/RATE:.0f}-{_a1/RATE:.0f}s ref={_rl_s:.1f}dB flat={_flR_s:.4f}/{_flL_s:.4f}({_rt_s:.2f}x)]")
                    print(f"    [SIM-G16-{_g16_lbl}] fails={'; '.join(_gf_s[:6]) if _gf_s else 'none'}", flush=True)
        except Exception as _te_s:
            print(f"  [SIM-Step3B-D2]   WARN: {_te_s}", flush=True)

        # Cat 11 FX + Rolling 4s + Mid/Side on final simulated output
        _r4_fin = fx.audit_fx_timelines_rolling(ref_arr, arr_fin, sr=RATE, is_drum=is_drum_s)
        _par_fin = fx.compare_stem_fx_parity(
            ref_arr, arr_fin, sr=RATE, fx_measured=fx_measured_by_stem.get(tk),
            rolling_audit=_r4_fin, is_drum=is_drum_s, midi_notes=_ns_sim or None,
        )
        _ms_fin = adp.compute_mid_side_stereo_audit(ref_arr, arr_fin, RATE)
        _rev_r_s = (_par_fin.get("ref") or {}).get("reverb") or {}
        _rev_y_s = (_par_fin.get("rend") or {}).get("reverb") or {}
        _dgap_s = float(_rev_y_s.get("gap_tail_rel_db", 0.0) or 0.0) - float(_rev_r_s.get("gap_tail_rel_db", 0.0) or 0.0)
        print(
            f"  [SIM-Cat11 FX]    {'PASS' if _par_fin['passed'] else 'FAIL'} | "
            f"missing={_par_fin.get('missing_fx')} | excess={_par_fin.get('excess_fx')} | "
            f"rolling_fails={(_par_fin.get('rolling_fails') or [])[:4]} | "
            f"GapD={_dgap_s:+.2f}dB (ref={_rev_r_s.get('gap_tail_rel_db', 0.0):.1f}/rnd={_rev_y_s.get('gap_tail_rel_db', 0.0):.1f} n={_rev_r_s.get('n_release_gaps', 0)}/{_rev_y_s.get('n_release_gaps', 0)} wet={_rev_r_s.get('wet_pct', 0.0):.0f}%)",
            flush=True,
        )
        print(
            f"  [SIM-MidSide]     {'PASS' if _ms_fin.get('passed', True) else 'FAIL'} | "
            f"Side={_ms_fin.get('ref_side_pct', 0.0):.1f}%->{_ms_fin.get('rend_side_pct', 0.0):.1f}% "
            f"PanR={_ms_fin.get('pan_corr', 0.0):+.2f} Phase={_ms_fin.get('phase_corr_overall', 0.0):+.3f} "
            f"Fold={_ms_fin.get('mono_fold_loss_db', 0.0):.2f}dB",
            flush=True,
        )
        if is_drum_s:
            try:
                import mix_audit as _ma_sim  # noqa: PLC0415
                _, _, _c9_sim = _ma_sim._audit_single_stem_worker((tk, arr_fin[:n_samples].mean(axis=1).astype(np.float32), ref_m, RATE))
                _oc_s = float(_c9_sim.get("onset_corr", 0.0) or 0.0)
                _olag_s = float(_c9_sim.get("onset_best_lag_ms", 0.0) or 0.0)
                _orms_s = float(_c9_sim.get("overall_rms_delta_vs_ref_db", 0.0) or 0.0)
                _sdrift_s = float(_c9_sim.get("max_section_rms_drift_db", 0.0) or 0.0)
                _ph_s = float(_c9_sim.get("phantom_leak_energy_pct", 0.0) or 0.0)
                _lsd_s = float(_c9_sim.get("log_spec_dist_db", 0.0) or 0.0)
                _tm_s = float(_c9_sim.get("timbre_match_pct", 0.0) or 0.0)
                _r4_f = list(_par_fin.get("rolling_fails") or [])
                _c9_ok = (_oc_s >= 0.45) and (abs(_orms_s) <= 2.50) and (_sdrift_s <= 4.0) and (_ph_s <= 12.0) and (len(_r4_f) == 0)
                print(
                    f"  [SIM-Cat9-Drum]   {'PASS' if _c9_ok else 'FAIL'} | "
                    f"onset={_oc_s:.3f} (best_lag={_olag_s:+.1f}ms, >=0.450) | "
                    f"RMS_bias={_orms_s:+.2f}dB (<=+-2.50dB) | secDrift={_sdrift_s:.2f}dB (<=4.0) | "
                    f"phantom={_ph_s:.1f}% (<=12%) | lsd={_lsd_s:.1f}dB match={_tm_s:.1f}% | "
                    f"rolling4s_fails={len(_r4_f)} {_r4_f[:4]}",
                    flush=True,
                )
            except Exception as _c9_exc:
                print(f"  [SIM-Cat9-Drum]   WARN: {_c9_exc}", flush=True)
        # Per-stage Gate-14 unwrapped tuning X-ray (exact 1:1 with Step-3B & Cat-12 band-tuning!)
        _dry_tune_glob_s, _dry_tune_med16_s = 0.0, 0.0
        if not is_drum_s:
            try:
                _, _, _t_flo, _t_fhi = adp.infer_acoustic_pitch_band(ref_m, RATE)
                for _tlbl, _tarr in [("1_DryVST", arr), ("2_PostFX", arr_fx), ("3_PostDDSP", arr_ddsp), ("5_FinalStem", arr_fin)]:
                    _tm = _tarr[:n_samples].mean(axis=1).astype(np.float32)
                    _tg_c, _tg_r = adp.measure_unwrapped_tuning_cents(ref_m, _tm, RATE, f_lo=_t_flo, f_hi=_t_fhi, max_cents=650.0)
                    _t16_vals = []
                    _t16_bad = []
                    _p_t14 = 0
                    while _p_t14 < n_samples:
                        _a0 = _p_t14
                        _a1 = min(n_samples, _p_t14 + _ts_sim)
                        if n_samples - _a1 < _tail_sim and _a1 < n_samples:
                            _a1 = n_samples
                        _p_t14 = _a1
                        _rm14, _tm14 = ref_m[_a0:_a1], _tm[_a0:_a1]
                        if max(float(np.sqrt(np.mean(_rm14 ** 2) + 1e-18)), float(np.sqrt(np.mean(_tm14 ** 2) + 1e-18))) < 0.0008:
                            continue
                        _tc14, _tr14 = adp.measure_unwrapped_tuning_cents(_rm14, _tm14, RATE, f_lo=_t_flo, f_hi=_t_fhi, max_cents=650.0)
                        if _tr14 >= 0.40:
                            _t16_vals.append(float(_tc14))
                            if abs(_tc14) > 16.0:
                                _t16_bad.append(f"[{_a0/RATE:.0f}-{_a1/RATE:.0f}s:{_tc14:+.1f}ct(r={_tr14:.2f})]")
                    _med14 = float(np.median(_t16_vals)) if _t16_vals else 0.0
                    _w14 = max((abs(z) for z in _t16_vals), default=0.0)
                    if _tlbl == "1_DryVST":
                        _dry_tune_glob_s, _dry_tune_med16_s = float(_tg_c), float(_med14)
                    print(
                        f"  [SIM-G14-Tune] {_tlbl:12s} | band={_t_flo:.0f}-{_t_fhi:.0f}Hz | glob={_tg_c:+.1f}ct(r={_tg_r:.2f}) "
                        f"med16={_med14:+.1f}ct worst16={_w14:.1f}ct (n={len(_t16_vals)}) | bad={_t16_bad[:5]}",
                        flush=True,
                    )
            except Exception as _g14_exc:
                print(f"  [SIM-G14-Tune] WARN: {_g14_exc}", flush=True)
        # Automated 4-way DryH1 root-cause triage + optional 7-axis baseline differential regression gate!
        _sim_reg_blocked = False
        if not is_drum_s:
            try:
                import hybrid_b4_step3_bridge as _hb4_tr  # noqa: PLC0415
                _tr_dh = _hb4_tr.classify_dry_h1_root_cause(
                    _dry_h1_s,
                    glob_tune_ct=_dry_tune_glob_s,
                    med16_tune_ct=_dry_tune_med16_s,
                    coverage_audit=_sim_cov_audit,
                    midi_notes=_ns_sim,
                    is_bass=is_bass_s,
                )
                print(
                    f"  [SIM-DryH1-Triage] primary={_tr_dh['primary_cause']} | causes={_tr_dh['causes']} | details={_tr_dh['details']}",
                    flush=True,
                )
                _cand_sim_m: dict[str, Any] = {
                    "dry_tune_glob_ct": _dry_tune_glob_s,
                    "dry_tune_med16_ct": _dry_tune_med16_s,
                    "dry_h1": {
                        "passed": bool(_dry_h1_s.get("passed", True)),
                        "min_cos": float(_dry_h1_s.get("min_1s_chroma_cos", 1.0)),
                        "p05_cos": float(_dry_h1_s.get("p05_1s_chroma_cos", 1.0)),
                        "miss": int(_dry_h1_s.get("missing_tone_events", 0)),
                        "wrong": int(_dry_h1_s.get("wrong_tone_events", 0)),
                        "m2x": int(_dry_h1_s.get("cross_oct_m2_events", 0)),
                        "n_fail": int(_dry_h1_s.get("n_failing_windows", 0)),
                    },
                    "dry_d2_passed": bool(_d2_fin.get("passed", True)),
                    "cat11_passed": bool(_par_fin.get("passed", True)),
                    "cat11_has_rolling_fails": bool(_par_fin.get("rolling_fails")),
                    "nonfinite_count": int((_sim_hs3_rep or {}).get("nonfinite_count", 0)),
                    "peak_vram_gb": float(((_sim_hs3_rep or {}).get("timing_and_vram") or {}).get("peak_vram_gb", 0.0)),
                    **_sim_g27_fin,
                }
                if isinstance(_sim_hs3_rep, dict):
                    _dgb = _sim_hs3_rep.get("drive_guard_b4_notes") or {}
                    _dgm = _sim_hs3_rep.get("drive_guard_midi_notes") or {}
                    if _dgb:
                        _cand_sim_m["dg_b4_status"] = _dgb.get("status")
                        _cand_sim_m["dg_b4_dodd"] = _dgb.get("delta_tilt_odd_db")
                        _cand_sim_m["dg_b4_aln"] = _dgb.get("aligned_note_frac")
                    if _dgm:
                        _cand_sim_m["dg_midi_status"] = _dgm.get("status")
                try:
                    _lfx_v = (_fx_rep.get("learned_fx") or {}) if isinstance(locals().get("_fx_rep"), dict) else {}
                    _cand_sim_m["fx_od_mix"] = float((_lfx_v.get("overdrive_fuzz") or {}).get("mix", 0.0) or 0.0)
                except Exception:
                    pass
                _cmp_p_arg = getattr(args, "sim_compare", None)
                _base_sim_m = _hb4_tr.parse_sim_log_metrics(Path(_cmp_p_arg)) if (_cmp_p_arg and Path(_cmp_p_arg).is_file()) else None
                _verd = _hb4_tr.evaluate_sim_regression_verdict(_base_sim_m, _cand_sim_m)
                print(
                    f"  [SIM-VERDICT]     {_verd['verdict']} | passed={_verd['passed']} | "
                    f"blocks={_verd['blocks']} | gains={_verd['gains']}",
                    flush=True,
                )
                if not _verd["passed"]:
                    _sim_reg_blocked = True
            except Exception as _tr_exc:
                print(f"  [SIM-DryH1-Triage] WARN: {_tr_exc}", flush=True)
        print(f"=== SIMULATION COMPLETE ({tk}) in {time.perf_counter() - t0_s:.2f}s (ZERO files overwritten) ===\n", flush=True)
        try:
            import hybrid_b4_step3_bridge as _hb4_rel  # noqa: PLC0415
            _hb4_rel.release_hybrid_bridge()
        except Exception:
            pass
        import gc as _gc_sim
        _gc_sim.collect()
        if _sim_reg_blocked and bool(getattr(args, "sim_fail_on_regression", False)):
            raise SystemExit(5)

    if bool(getattr(args, "simulate_mix", False)):
        print(f"\n=== CANONICAL READ-ONLY FULL-MIX STAGE-5 SIMULATION ({song_slug}, {dur_s:.2f}s) ===", flush=True)
        stems_dir = out_dir / "stems_rendered"
        stems_rend: dict[str, np.ndarray] = {}
        stems_ref: dict[str, np.ndarray] = {}
        for wp in sorted(stems_dir.glob("*.wav")):
            sk = wp.stem
            a = fx.load_44k(wp)[:n_samples]
            if len(a) < n_samples:
                a = np.vstack([a, np.zeros((n_samples - len(a), 2))])
            stems_rend[sk] = a.astype(np.float32)
            rw = handoff / "stems_wet" / f"{sk}.wav"
            if rw.is_file():
                ra = fx.load_44k(rw)[:n_samples]
                if len(ra) < n_samples:
                    ra = np.vstack([ra, np.zeros((n_samples - len(ra), 2))])
                stems_ref[sk] = ra.astype(np.float32)

        def _sum_st(d_st: dict[str, np.ndarray]) -> np.ndarray:
            acc = np.zeros((n_samples, 2), dtype=np.float64)
            for v in d_st.values():
                acc += v[:n_samples]
            return acc

        orig_m = orig_mix[:n_samples].mean(axis=1).astype(np.float32)
        mix_pre = _sum_st(stems_rend)
        _pk_pre = float(np.max(np.abs(mix_pre)))
        mix_pre_norm = mix_pre * (0.85 / _pk_pre) if _pk_pre > 0.85 else mix_pre
        _d1_pre = adp.audit_step_clicks_d1(orig_mix[:n_samples], mix_pre_norm, RATE, max_excess_clicks=2)
        print(
            f"  [SIM-Mix-D1] BEFORE Stage5: {'PASS' if _d1_pre['passed'] else 'FAIL'} | "
            f"excess={_d1_pre['excess_clicks']} (rend={_d1_pre['rend_clicks']}, ref={_d1_pre['ref_clicks']}, max={_d1_pre['max_excess_step_amp']:.4f}) | "
            f"top={_d1_pre.get('top_excess_clicks', [])[:6]}",
            flush=True,
        )
        for _ev_c in (_d1_pre.get("top_excess_clicks") or [])[:6]:
            _tc = float(_ev_c["t_s"])
            _ic = max(16, min(n_samples - 16, int(round(_tc * RATE))))
            _culprits = []
            for _skc, _arr_c in stems_rend.items():
                _d_c = float(np.max(np.abs(np.diff(_arr_c[_ic - 8 : _ic + 9], axis=0))))
                if _d_c >= 0.012:
                    _culprits.append((_d_c, _skc))
            _culprits.sort(reverse=True)
            print(f"    [SIM-Mix-D1 @ {_tc:.4f}s amp={_ev_c['step_amp']:.4f}] top stem steps: " + ", ".join(f"{s}:{v:.4f}" for v, s in _culprits[:5]), flush=True)
        h1_pre = adp.audit_bar_level_harmony_h1(orig_m, mix_pre.mean(axis=1).astype(np.float32), RATE)
        d2_pre = adp.audit_hf_static_sizzle_d2(orig_m, mix_pre.mean(axis=1).astype(np.float32), RATE, local_rms_norm=True, strict_mix_mode=True)
        r4_pre = fx.audit_mix_rolling_4s(orig_mix[:n_samples], mix_pre, RATE)
        print(
            f"  [SIM-Mix BEFORE Stage5] H1={'PASS' if h1_pre['passed'] else 'FAIL'} | "
            f"minCos={h1_pre.get('min_1s_chroma_cos', 0.0):.3f} P05={h1_pre.get('p05_1s_chroma_cos', 0.0):.3f} "
            f"miss={h1_pre.get('missing_tone_events', 0)} wrong={h1_pre.get('wrong_tone_events', 0)} "
            f"m2x={h1_pre.get('cross_oct_m2_events', 0)} | D2={'PASS' if d2_pre['passed'] else 'FAIL'} "
            f"| Rolling4s={'PASS' if r4_pre['passed'] else 'FAIL'} (RMS={r4_pre.get('worst_4s_rms_abs_db')}dB Band={r4_pre.get('worst_4s_band_db')}dB {r4_pre.get('worst_4s_band_detail')})",
            flush=True,
        )

        # Un-frozen Stage 5 MixOpt (ALL non-vocal / non-passthrough stems mutable — exact canonical config!)
        anc_keys = {
            sk for sk in stems_rend.keys()
            if any(tok in sk.lower() for tok in ("vocal", "harmon", "choir", "aux_perc"))
        }
        mut_keys = sorted(set(stems_rend.keys()) - anc_keys)
        opt_st, mo_rep = _ddsp_s.optimize_full_mix_to_orig_gpu(
            stems_rend,
            orig_mix[:n_samples].astype(np.float32),
            anchor_keys=anc_keys,
            stems_ref=stems_ref,
            sr=RATE,
            max_fader_db=0.45,
            max_eq_db=1.2,
            max_section_ride_db=0.85,
            section_s=4.0,
            n_steps=45,
        )
        for _sk_o in list(opt_st.keys()):
            if _sk_o not in anc_keys:
                _oa_s = opt_st[_sk_o][:n_samples]
                if _sk_o in stems_ref:
                    _oa_s = fx.apply_ref_true_silence_gate(_oa_s, stems_ref[_sk_o][:n_samples], sr=RATE)
                opt_st[_sk_o] = _dspi_s.enforce_anti_click_guard(_oa_s, sr=RATE, min_fade_ms=4.0).astype(np.float32)
        mix_post = _sum_st(opt_st)
        _pk_post = float(np.max(np.abs(mix_post)))
        mix_post_norm = mix_post * (0.85 / _pk_post) if _pk_post > 0.85 else mix_post
        mix_post_norm = _dspi_s.enforce_anti_click_guard(mix_post_norm, sr=RATE, min_fade_ms=4.0)
        _d1_post = adp.audit_step_clicks_d1(orig_mix[:n_samples], mix_post_norm, RATE, max_excess_clicks=2)
        print(
            f"  [SIM-Mix-D1] AFTER  Stage5: {'PASS' if _d1_post['passed'] else 'FAIL'} | "
            f"excess={_d1_post['excess_clicks']} (rend={_d1_post['rend_clicks']}, ref={_d1_post['ref_clicks']}, max={_d1_post['max_excess_step_amp']:.4f})",
            flush=True,
        )
        print(f"  [SIM-Mix-EQ] 02_snare eq_db={((mo_rep.get('eq_db_by_stem') or {}).get('02_snare'))} fader={(mo_rep.get('faders_db') or {}).get('02_snare')}", flush=True)
        h1_post = adp.audit_bar_level_harmony_h1(orig_m, mix_post.mean(axis=1).astype(np.float32), RATE)
        d2_post = adp.audit_hf_static_sizzle_d2(orig_m, mix_post.mean(axis=1).astype(np.float32), RATE, local_rms_norm=True, strict_mix_mode=True)
        r4_post = fx.audit_mix_rolling_4s(orig_mix[:n_samples], mix_post, RATE)
        print(
            f"  [SIM-Mix AFTER  Stage5] loss {mo_rep.get('loss_before', 0.0):.4f}->{mo_rep.get('loss_after', 0.0):.4f} "
            f"({mo_rep.get('opt_s', 0.0):.2f}s, mutable={len(mut_keys)} stems)",
            flush=True,
        )
        print(
            f"  [SIM-Mix AFTER  Stage5] H1={'PASS' if h1_post['passed'] else 'FAIL'} | "
            f"minCos={h1_post.get('min_1s_chroma_cos', 0.0):.3f} P05={h1_post.get('p05_1s_chroma_cos', 0.0):.3f} "
            f"miss={h1_post.get('missing_tone_events', 0)} wrong={h1_post.get('wrong_tone_events', 0)} "
            f"m2x={h1_post.get('cross_oct_m2_events', 0)} | D2={'PASS' if d2_post['passed'] else 'FAIL'}"
            + (f" ({[(w['window'], w['reasons']) for w in (d2_post.get('failing_windows') or [])[:3]]})" if not d2_post['passed'] else "")
            + f" | Rolling4s={'PASS' if r4_post['passed'] else 'FAIL'} (RMS={r4_post.get('worst_4s_rms_abs_db')}dB Band={r4_post.get('worst_4s_band_db')}dB {r4_post.get('worst_4s_band_detail')})",
            flush=True,
        )
        # Part B-1 (`Entry 134`): K >= 2 Mix-Bus Deterministic Acoustic Crest/PSR/PLR Bus-Comp Sidecar
        try:
            import hybrid_b4_step3_bridge as _hb4_mix_sim  # noqa: PLC0415
            _mbc_sim = _hb4_mix_sim.evaluate_mix_bus_comp_sidecar_v34b(
                orig_mix[:n_samples], rendered_mix_stereo=mix_post_norm[:n_samples], sr=RATE,
            )
            _fo_m = (_mbc_sim.get("orig_mix") or {}).get("features_query") or {}
            _fr_m = (_mbc_sim.get("rendered_mix") or {}).get("features_query") or {}
            print(
                f"  [SIM-Hybrid-MixBusComp K>=2] caution={_mbc_sim['recommended_bus_comp_caution']} | "
                f"orig(score={(_mbc_sim['orig_mix'] or {}).get('standalone_score')}, PLR={_fo_m.get('plr_db')}dB, PSR={_fo_m.get('psr_db')}dB, PLR-PSR={_fo_m.get('plr_minus_psr_db')}dB, P98-50={_fo_m.get('p98_p50_db')}dB) | "
                f"rend(score={(_mbc_sim['rendered_mix'] or {}).get('standalone_score')}, PLR={_fr_m.get('plr_db')}dB, PSR={_fr_m.get('psr_db')}dB, PLR-PSR={_fr_m.get('plr_minus_psr_db')}dB)",
                flush=True,
            )
        except Exception as _mbc_sim_e:
            print(f"  [SIM-Hybrid-MixBusComp K>=2] WARN: {_mbc_sim_e}", flush=True)
        # Stage 4B-2 Arm 3: True-Mix 4-View Complementary Residual Bridge (Stokes + Bark M/S + CQT60 + Mod + Counterfactuals)
        try:
            import true_mix_residual_bridge as _tmrb_sim  # noqa: PLC0415
            _a4_tmrb_sim, _ = adp.resolve_ref_a4_hz(orig_m, RATE, is_bass=False)
            _tmrb_rep = _tmrb_sim.evaluate_true_mix_residual_bridge(
                orig_mix[:n_samples],
                opt_st,
                stems_ref=stems_ref,
                sr=RATE,
                a4_ref_hz=float(_a4_tmrb_sim) if 380.0 <= float(_a4_tmrb_sim) <= 500.0 else 440.0,
                anchor_keys=anc_keys,
            )
            if _tmrb_rep.get("available"):
                _fv = _tmrb_rep["full_mix_vs_orig"]
                _st_v = _fv["stokes"]
                _bk_v = _fv["bark"]
                _cq_v = _fv["cqt60"]
                _md_v = _fv["modulation_1_25hz"]
                _top_c = ", ".join(
                    f"{c['stem']}({c['composite_attribution_score']:+.2f})"
                    for c in (_tmrb_rep.get("ranked_attribution_culprits") or [])[:4]
                )
                print(
                    f"  [SIM-TrueMix-Bridge] Side={_st_v['ref_side_share_pct']:.1f}%->{_st_v['rend_side_share_pct']:.1f}% "
                    f"(worst={_st_v['worst_side_band']}:{_st_v['worst_side_band_delta_pct']:+.1f}%) | "
                    f"S3_1-12k={_st_v['s3_1_12k_ref_signed_mean']:+.3f}->{_st_v['s3_1_12k_rend_signed_mean']:+.3f} (MAE={_st_v['s3_1_12k_mae']:.3f}) | "
                    f"BarkL1(Tot={_bk_v['total']['bark_l1_db']:.2f},Mid={_bk_v['mid']['bark_l1_db']:.2f},Side={_bk_v['side']['bark_l1_db']:.2f}dB) | "
                    f"CQT60(L1={_cq_v['cqt60_l1_db']:.2f}dB,prec={_cq_v['octave_aware_precision']:.3f}) | "
                    f"ModMAE={_md_v['mod_mae_db']:.3f}dB | CancelPairs={_tmrb_rep['n_opposing_cancellation_pairs']} | "
                    f"NF={_tmrb_rep['nonfinite_count']} ({_tmrb_rep['wall_s']:.2f}s)",
                    flush=True,
                )
                if _top_c:
                    print(f"    [SIM-TrueMix-Culprits] {_top_c}", flush=True)
                if _tmrb_rep.get("opposing_cancellation_pairs"):
                    print(f"    [SIM-TrueMix-CancelPairs] {_tmrb_rep['opposing_cancellation_pairs'][:3]}", flush=True)
                if _tmrb_rep.get("stage1_drum_bleed_audit"):
                    for _dbk, _dbv in _tmrb_rep["stage1_drum_bleed_audit"].items():
                        print(
                            f"    [SIM-DrumBleed {_dbk}] bleedWins={_dbv['n_separator_bleed_windows']}/{_dbv['n_windows_scanned']} "
                            f"({_dbv['bleed_window_share_pct']}%) | cfMixImpact={_dbv['cf_true_mix_bark_impact_db']:+.3f}dB | "
                            f"retire={_dbv['retire_dirty_sep_bleed_recommended']}",
                            flush=True,
                        )
        except Exception as _tmrb_sim_e:
            print(f"  [SIM-TrueMix-Bridge] WARN: {_tmrb_sim_e}", flush=True)
        for fw in (h1_post.get("failing_windows") or [])[:8]:
            w_str = str(fw.get("window", ""))
            print(f"    H1 FAIL WIN: {fw}", flush=True)
            try:
                t_a, t_b = [float(z.replace("s", "")) for z in w_str.split("-")]
                ia, ib = int(round(t_a * RATE)), min(n_samples, int(round(t_b * RATE)))
                # Top stems by RMS in this exact 1s window + ref vs rend 12-PC chroma!
                st_rms = sorted(
                    ((float(np.sqrt(np.mean(opt_st[sk][ia:ib] ** 2) + 1e-18)), sk) for sk in opt_st),
                    reverse=True,
                )[:6]
                top_s = ", ".join(f"{sk}({20*math.log10(r+1e-12):.1f}dB)" for r, sk in st_rms if r > 1e-4)
                print(f"      Active stems: {top_s}", flush=True)
                # Also compare ref vs rend per-stem chroma discrepancy in [ia:ib]
                _pcs = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
                _sl_o = orig_m[ia:ib]
                _sl_r = mix_post[ia:ib].mean(axis=1).astype(np.float32)
                _nfft_c = 16384
                _ff = np.fft.rfftfreq(_nfft_c, 1.0 / RATE)
                _Z_o = np.abs(np.fft.rfft(_sl_o * np.hanning(len(_sl_o)), n=_nfft_c)) ** 2
                _Z_r = np.abs(np.fft.rfft(_sl_r * np.hanning(len(_sl_r)), n=_nfft_c)) ** 2
                _co, _cr = np.zeros(12), np.zeros(12)
                for _m in range(36, 96):
                    _f0 = 440.0 * (2.0 ** ((_m - 69.0) / 12.0))
                    _mb = (_ff >= _f0 * (2.0 ** (-0.5 / 12.0))) & (_ff <= _f0 * (2.0 ** (0.5 / 12.0)))
                    if np.any(_mb):
                        _co[_m % 12] += float(np.sum(_Z_o[_mb]))
                        _cr[_m % 12] += float(np.sum(_Z_r[_mb]))
                _co = np.sqrt(_co) / max(float(np.max(np.sqrt(_co))), 1e-12)
                _cr = np.sqrt(_cr) / max(float(np.max(np.sqrt(_cr))), 1e-12)
                _diffs = sorted(
                    ((abs(float(_cr[p] - _co[p])), _pcs[p], float(_co[p]), float(_cr[p])) for p in range(12)),
                    reverse=True,
                )[:5]
                print("      Top PC diffs (ref->rend): " + ", ".join(f"{nm}:{ro:.2f}->{rr:.2f}" for _, nm, ro, rr in _diffs), flush=True)
            except Exception:
                pass
        print(f"=== MIX SIMULATION COMPLETE in {time.perf_counter() - t0_s:.2f}s (ZERO files overwritten) ===\n", flush=True)


def run_unified_handoff(args: argparse.Namespace) -> None:
    if getattr(args, "simulate_stem", None) or bool(getattr(args, "simulate_mix", False)):
        _run_canonical_simulation(args)
        return
    # Cap per-worker BLAS/OMP thread arenas BEFORE spawning ProcessPoolExecutor so Windows virtual commit
    # never balloons by ~12+ GB across 6 spawned Python workers!
    for _env_t in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(_env_t, "2")
    _cpu_cnt = os.cpu_count() or 8
    _n_pool_w = min(3, max(2, _cpu_cnt // 4))
    print(f"  [ParallelPool] Using shared ProcessPoolExecutor with {_n_pool_w} workers (CPU threads={_cpu_cnt})", flush=True)
    with ProcessPoolExecutor(max_workers=_n_pool_w) as _shared_pool:
        _run_unified_handoff_impl(args, _shared_pool, _n_pool_w)


def _run_unified_handoff_impl(args: argparse.Namespace, shared_pool: ProcessPoolExecutor, n_pool_workers: int) -> None:
    t0 = time.time()
    handoff = Path(args.handoff).expanduser().resolve()
    manifest_path = handoff / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.json not found in {handoff}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    base_slug = manifest.get("track_name") or handoff.name
    use_keyscape = (
        (not args.no_keyscape)
        and (vh.find_vst3(["Keyscape.vst3", "Keyscape"]) is not None)
        and (vh.find_spectrasonics_factory_dir("keyscape") is not None)
    )
    use_trilian = (
        (vh.find_vst3(["Trilian.vst3", "Trilian"]) is not None)
        and (vh.find_spectrasonics_factory_dir("trilian") is not None)
    )

    if args.recipe:
        recipe = json.loads(Path(args.recipe).expanduser().resolve().read_text(encoding="utf-8"))
        song_slug = recipe.get("song_slug") or base_slug
        work_dir = Path(args.work).expanduser().resolve() if args.work else (REPO / f".work_{song_slug}")
        cache_dir = work_dir / "surge_cache"
        out_dir = Path(args.out).expanduser().resolve() if args.out else (REPO / f"auditions_{song_slug}_unified")
        stems_out_dir = out_dir / "stems_rendered"
        for d in (work_dir, cache_dir, out_dir, stems_out_dir):
            d.mkdir(parents=True, exist_ok=True)
        print(f"Loaded declarative recipe: {args.recipe}", flush=True)
    else:
        song_slug = base_slug
        work_dir = Path(args.work).expanduser().resolve() if args.work else (REPO / f".work_{song_slug}")
        cache_dir = work_dir / "surge_cache"
        out_dir = Path(args.out).expanduser().resolve() if args.out else (REPO / f"auditions_{song_slug}_unified")
        stems_out_dir = out_dir / "stems_rendered"
        for d in (work_dir, cache_dir, out_dir, stems_out_dir):
            d.mkdir(parents=True, exist_ok=True)
        print(f"Auto-matching patches via ZERO-KEYWORD closed-loop acoustic audition from {manifest_path.name}...", flush=True)
        resolved_live_host = _detect_live_rust_host(
            getattr(args, "live_host", None), bool(getattr(args, "no_live_host", False))
        )
        if resolved_live_host:
            print(f"  [AutoDetect] Live Rust VST3 host detected at {resolved_live_host} -> enabling SSD5 + SFZ drum matching", flush=True)
        recipe = auto_build_recipe_from_manifest(
            handoff,
            manifest,
            work_dir=work_dir,
            use_keyscape=use_keyscape,
            use_trilian=use_trilian,
            live_host=resolved_live_host,
            retranscribe_drums=not bool(getattr(args, "skip_drum_retranscribe", False)),
        )
        (out_dir / "auto_matched_recipe.json").write_text(json.dumps(recipe, indent=2), encoding="utf-8")
        print(f"Saved zero-keyword acoustic auto-recipe -> {out_dir / 'auto_matched_recipe.json'}", flush=True)

    ref_mix_rel = manifest.get("reference_files", {}).get("original_mix", "reference/original_mix.wav")
    orig_mix_path = handoff / ref_mix_rel
    # Resolve Target Loudness: default `"auto"` honors `recipe.target_lufs` -> original reference LUFS
    # so verse-to-chorus macro dynamic arc is NEVER squashed by an arbitrary hardcoded `-10.5` override!
    _raw_tl = str(getattr(args, "target_lufs", "auto") or "auto").strip().lower()
    if _raw_tl == "auto":
        _rec_tl = recipe.get("target_lufs")
        if _rec_tl is not None and str(_rec_tl).strip().lower() != "auto":
            effective_target_lufs_str = f"{float(_rec_tl):.2f}"
            effective_target_lufs_val: float | str = float(_rec_tl)
        else:
            effective_target_lufs_str = "auto"
            effective_target_lufs_val = "auto"
    else:
        effective_target_lufs_val = float(_raw_tl)
        effective_target_lufs_str = f"{effective_target_lufs_val:.2f}"
    print(f"  [LoudnessTarget] Master target_lufs={effective_target_lufs_str} (CLI={args.target_lufs}, recipe={recipe.get('target_lufs', 'auto')})", flush=True)
    orig_mix = fx.load_44k(orig_mix_path).astype(np.float32)
    n_samples = len(orig_mix)

    # Load unity-gain audio passthrough stems (lead vocal, backing vocal, audio FX) in float32 (144 dB SNR, half RAM!)
    passthrough_audio: dict[str, np.ndarray] = {}
    lead_vox: np.ndarray | None = None
    back_vox: np.ndarray | None = None
    vocal_key: str | None = None
    for ap in recipe.get("audio_passthrough", []):
        ap_rel = ap.get("path") or ap.get("ref_wet")
        if not ap_rel:
            continue
        p = handoff / ap_rel
        if not p.exists():
            continue
        arr = fx.load_44k(p).astype(np.float32)
        n_samples = min(n_samples, len(arr))
        passthrough_audio[ap["key"]] = arr
    orig_mix = orig_mix[:n_samples]
    # Stage 4B-3b Arm 1 (D-E140-2): On strict `0.0%`-Side mono references (`orig_mix` Side RMS <= -90.0 dBFS),
    # collapse untouched pass-through stems (e.g. BS-RoFormer vocal stems carrying -68 dBFS neural stereo noise)
    # to exact digital mono (`L == R`) so the full premaster Side honors `<= -90 dBFS`!
    _orig_s_chk = 0.5 * (orig_mix[:, 0].astype(np.float64) - orig_mix[:, 1].astype(np.float64))
    _orig_side_dbfs = float(20.0 * np.log10(float(np.sqrt(np.mean(_orig_s_chk * _orig_s_chk))) + 1e-15))
    _strict_mono_ref_passthrough = bool(_orig_side_dbfs <= -90.0)
    del _orig_s_chk
    for ap in recipe.get("audio_passthrough", []):
        k = ap["key"]
        if k in passthrough_audio:
            _pa_arr = passthrough_audio[k][:n_samples]
            if _strict_mono_ref_passthrough and _pa_arr.ndim == 2 and _pa_arr.shape[1] == 2:
                _pa_m = (0.5 * (_pa_arr[:, 0] + _pa_arr[:, 1])).astype(np.float32)
                _pa_arr = np.stack([_pa_m, _pa_m], axis=1)
                print(f"  [MonoRef-Passthrough] {k:26s} -> exact digital mono (orig_mix Side={_orig_side_dbfs:.2f} dBFS <= -90 dBFS)", flush=True)
            passthrough_audio[k] = _pa_arr
            if ap.get("is_lead_vocal"):
                lead_vox = passthrough_audio[k]
                vocal_key = k
            if ap.get("is_backing_vocal"):
                back_vox = passthrough_audio[k]

    anti_soup_cfg = recipe.get("anti_soupiness", {})
    song_dur_s = float(n_samples) / float(RATE)
    print(f"=== render_handoff.py : {recipe.get('title', song_slug)} ===", flush=True)
    print(f"  Duration: {n_samples / RATE:.2f}s @ {RATE} Hz | Work/Cache: {work_dir}", flush=True)
    print(f"  Anti-Soupiness: {anti_soup_cfg}", flush=True)

    stems_rendered: dict[str, np.ndarray] = {}
    stems_ref: dict[str, np.ndarray] = {}
    render_meta: list[dict[str, Any]] = []
    ctx: dict[str, Any] = {"stems": stems_rendered, "anti_soupiness": anti_soup_cfg}

    do_refine = not bool(getattr(args, "no_refine", False))
    gauntlet_reports: list[dict[str, Any]] = []
    fx_measured_by_stem: dict[str, Any] = {}
    for m_tr in manifest.get("tracks", []):
        fxm = m_tr.get("fx_measured")
        for wrel in (m_tr.get("wet_stems") or []):
            if fxm and (m_tr.get("fx_key") == Path(wrel).stem or len(m_tr.get("wet_stems") or []) == 1):
                fx_measured_by_stem[Path(wrel).stem] = fxm

    # Determine whether to route full-song stem bounces directly through the live Rust VST3/SFZ host!
    live_host_url = _detect_live_rust_host(getattr(args, "live_host", None), bool(getattr(args, "no_live_host", False)))
    # Pre-song VST3 heap hygiene guard: recycle bloated non-8766 render hosts (>= 1800 MB) between songs
    # so heavy samplers (Keyscape/Trilian/Kontakt) from prior songs never accumulate into a render deadlock!
    if live_host_url:
        _pre_ram_mb = _get_local_rust_host_ram_mb(live_host_url)
        if _pre_ram_mb is not None and _pre_ram_mb >= 1800.0:
            _recycle_local_rust_host(
                live_host_url,
                reason=f"pre-song VST3 heap reset ({_pre_ram_mb:.0f} MB >= 1800 MB before '{song_slug}')",
            )
    has_section_or_live_recipe = any(
        isinstance(tr.get("post_fx"), dict) or any(("t_start_s" in lyr or "t_end_s" in lyr) for lyr in tr.get("layers", []))
        for tr in recipe.get("tracks", [])
    )
    use_live_rust_bounce = bool(live_host_url) and (
        bool(getattr(args, "live_rust_bounce", False))
        or (bool(args.recipe) and has_section_or_live_recipe and (not do_refine))
    )

    only_stems_arg = getattr(args, "only_stems", None)
    only_stems_set: set[str] | None = (
        {s.strip() for s in str(only_stems_arg).split(",") if s.strip()}
        if only_stems_arg else None
    )
    if only_stems_set:
        print(f"  [Incremental Pipeline Freeze] Re-rendering & re-auditing ONLY: {sorted(only_stems_set)} (other stems frozen from prior canonical run)", flush=True)

    refined_tracks_out: list[dict[str, Any]] = []
    stage_snapshots: dict[str, dict[str, np.ndarray]] = {}
    fx_budget_path = out_dir / "fx_budget_audit.json"
    fx_budget_by_stem: dict[str, list[dict[str, Any]]] = (
        json.loads(fx_budget_path.read_text(encoding="utf-8"))
        if (only_stems_set and fx_budget_path.is_file()) else {}
    )
    hybrid_step3_by_stem: dict[str, dict[str, Any]] = {}
    neutral_sfz_h1_by_stem: dict[str, dict[str, Any]] = {}
    b4_midi_cutover_reports: dict[str, Any] = {}
    step3_patch_retrieval_reports: dict[str, Any] = {}
    melodic_midi_source = str(getattr(args, "melodic_midi_source", "legacy") or "legacy").strip().lower()
    b4_model_variant = str(getattr(args, "b4_model", "b4_frozen") or "b4_frozen").strip().lower()
    b4_decode_mode = str(getattr(args, "b4_decode_mode", "v6_default") or "v6_default").strip().lower()
    step3_patch_retrieval = bool(getattr(args, "step3_patch_retrieval", False))
    midi_sanity_h3_reports: dict[str, dict[str, Any]] = {}
    drum_cfg = recipe.get("drums")
    drum_midi_rel = drum_cfg.get("midi") if isinstance(drum_cfg, dict) else None

    # Detect universal song-agnostic A4 tuning consensus ONCE across 09_lead_vocal AND all original wet melodic stems!
    # Standard A=440 Hz songs (< 8 ct) stay untouched (0.0 ct); varispeed/non-440 songs get exact consensus lock.
    _wet_for_tun: dict[str, np.ndarray] = {}
    for _tr_t in recipe.get("tracks", []):
        _tk_t = _tr_t["key"]
        _wp_t = handoff / (_tr_t.get("ref_wet") or f"stems_wet/{_tk_t}.wav")
        if _wp_t.exists():
            _wet_for_tun[_tk_t] = fx.load_44k(_wp_t)[: min(n_samples, 120 * RATE)]
    tun_consensus = adp.estimate_song_consensus_tuning_cents(lead_vox, _wet_for_tun, RATE, engage_threshold_ct=8.0)
    # Always pass an explicit consensus tuning target (0.0 ct on standard A=440 Hz songs) into MIDI refinement
    # so a single vibrato flute/synth stem can NEVER go rogue (+40 ct) against a 0.0 ct vocal consensus!
    tun_ct_global: float = float(tun_consensus["consensus_ct"]) if tun_consensus["engaged"] else 0.0
    tun_ct_engaged: bool = bool(tun_consensus["engaged"])
    pre_tune_cents_by_stem: dict[str, float] = {
        str(_tr_pt["key"]): _resolve_stem_pre_tune_cents(
            str(_tr_pt["key"]), tun_ct_global, tun_ct_engaged, tun_consensus,
            is_bass=("bass" in str(_tr_pt["key"]).lower()),
        )
        for _tr_pt in recipe.get("tracks", [])
        if _tr_pt.get("key")
    }
    _stem_ct_str = ", ".join(
        f"{k}={v:+.1f}ct(pks={(tun_consensus.get('by_stem_peaks') or {}).get(k, 0)}->eff={pre_tune_cents_by_stem.get(k, tun_ct_global if tun_ct_engaged else 0.0):+.1f}ct)"
        for k, v in sorted((tun_consensus.get("by_stem_ct") or {}).items())
    )
    print(
        f"  [Layer3-Tuning] Consensus A4 = {tun_consensus['raw_consensus_ct']:+.1f} ct "
        f"(engaged={tun_consensus['engaged']}, vocal={tun_consensus.get('vocal_ct')}ct, "
        f"inst_med={tun_consensus.get('inst_median_ct')}ct, vox-inst={tun_consensus.get('vocal_minus_inst_ct')}ct | {_stem_ct_str})",
        flush=True,
    )

    if use_live_rust_bounce and live_host_url:
        # Optional canonical drum MIDI re-transcription & physics kit rematch (Stage 5 Arm 3)
        # Also auto-reconciles any audible manifest drum wet stem (e.g. `05_ride`) omitted by a legacy recipe!
        # Writes into work_dir (NEVER mutates soul-midi-pipeline handoff MIDI in place!)
        _retrans_drum_p: Path | None = None
        _want_rematch_drums = bool(getattr(args, "rematch_drums", False))
        _missing_manifest_drums: list[str] = []
        if isinstance(recipe.get("drums"), dict):
            _cur_d_trks = set((recipe["drums"].get("tracks") or {}).keys())
            for _mtr_d in manifest.get("tracks", []):
                if str(_mtr_d.get("category", "")).lower() == "drum":
                    for _wrel_d in (_mtr_d.get("wet_stems") or []):
                        _dk_m = Path(_wrel_d).stem
                        if _dk_m not in _cur_d_trks and (handoff / _wrel_d).is_file():
                            _missing_manifest_drums.append(_dk_m)
        _want_retrans_drums = bool(getattr(args, "retranscribe_drums", False))
        if (_want_retrans_drums or _want_rematch_drums or _missing_manifest_drums) and drum_midi_rel:
            _dm_midi_src = handoff / drum_midi_rel
            if _want_retrans_drums or (not _dm_midi_src.is_file()):
                _d_dir = work_dir / "retranscribed_drums"
                _d_dir.mkdir(parents=True, exist_ok=True)
                _d_out = _d_dir / Path(drum_midi_rel).name
                _bpm_m = manifest.get("bpm") or (manifest.get("song_meta") or {}).get("bpm")
                _dr_rep = amp.transcribe_drums_pro(
                    handoff / "stems_wet",
                    midi_out=_d_out,
                    dry_dir=handoff / "stems_dry",
                    bpm=float(_bpm_m) if _bpm_m else None,
                    backup_orig=False,
                )
                _retrans_drum_p = _d_out
                _dm_midi_src = _d_out
                print(f"  [DrumRetranscribe] {_d_out.name} -> {_dr_rep.get('pieces')} | prune={_dr_rep.get('prune_report')}", flush=True)
            if _want_rematch_drums or _missing_manifest_drums:
                _dm_rep_r = dmp.match_drums_for_handoff(
                    handoff,
                    _dm_midi_src,
                    live_host=live_host_url,
                    only_pieces=(None if _want_rematch_drums else set(_missing_manifest_drums)),
                )
                _dm_rec_r = _dm_rep_r.get("drums_recipe")
                if isinstance(_dm_rec_r, dict) and _dm_rec_r.get("tracks"):
                    if _want_rematch_drums:
                        _old_d_trks = copy.deepcopy((recipe.get("drums") or {}).get("tracks") or {})
                        recipe["drums"] = copy.deepcopy(_dm_rec_r)
                        recipe["drums"]["midi"] = drum_midi_rel
                        for _dk_p, _old_cfg_p in _old_d_trks.items():
                            if _dk_p in (recipe["drums"].get("tracks") or {}) and isinstance(_old_cfg_p, dict):
                                for _keep_k in ("midi", "sub_boom_pitches", "auto_lag_align", "lag_shift_ms", "peak_shave", "ddsp_channel_strip"):
                                    if _keep_k in _old_cfg_p and _keep_k not in recipe["drums"]["tracks"][_dk_p]:
                                        recipe["drums"]["tracks"][_dk_p][_keep_k] = copy.deepcopy(_old_cfg_p[_keep_k])
                            elif isinstance(_old_cfg_p, dict) and (handoff / str(_old_cfg_p.get("ref_wet") or f"stems_wet/{_dk_p}.wav")).is_file():
                                recipe["drums"].setdefault("tracks", {})[_dk_p] = copy.deepcopy(_old_cfg_p)
                        drum_cfg = recipe["drums"]
                        print(
                            f"  [DrumRematch] Full zero-magic-number physics rematch ({_dm_rec_r.get('mode')}, "
                            f"{sorted((_dm_rec_r.get('tracks') or {}).keys())}, {_dm_rep_r.get('elapsed_s')}s)",
                            flush=True,
                        )
                    else:
                        recipe["drums"].setdefault("tracks", {})
                        _actually_added: list[str] = []
                        _still_missing: list[str] = []
                        for _mk_d in _missing_manifest_drums:
                            if _mk_d in (_dm_rec_r.get("tracks") or {}):
                                recipe["drums"]["tracks"][_mk_d] = copy.deepcopy(_dm_rec_r["tracks"][_mk_d])
                                _actually_added.append(_mk_d)
                            else:
                                _still_missing.append(_mk_d)
                        drum_cfg = recipe["drums"]
                        if _actually_added:
                            print(
                                f"  [DrumReconcile] Added missing manifest drum stem(s) {_actually_added} cleanly",
                                flush=True,
                            )
                        if _still_missing:
                            print(
                                f"  [DrumReconcile] WARN still missing manifest drum stem(s) {_still_missing} (no notes/match found)",
                                flush=True,
                            )
        # Optional canonical MIDI re-refinement before loading into Rust host (--refine-midis)
        _mel_mid_results: dict[str, dict[str, Any]] = {}
        _sub_reg_keys: set[str] = set()
        if bool(getattr(args, "refine_midis", False)):
            _t_mid_ref = time.time()
            # Prepare melodic MIDI-Pro tasks (executed at concurrency <= 4 to cap full-song STFT RAM cleanly!)
            _mel_mid_tasks: list[tuple[str, tuple[Any, ...]]] = []
            for tr in recipe.get("tracks", []):
                tk = tr["key"]
                if only_stems_set and tk not in only_stems_set:
                    continue
                mp = handoff / tr["midi"]
                bak = mp.with_suffix(mp.suffix + ".orig.bak")
                src_m = bak if bak.exists() else mp
                wet_p = handoff / (tr.get("ref_wet") or f"stems_wet/{tk}.wav")
                dry_p = handoff / "stems_dry" / f"{tk}.wav"
                if src_m.exists() and wet_p.exists():
                    # Preserve expressive monophonic pitch-bent melodic leads (e.g. Stage 4 3-state Viterbi leads
                    # with hundreds of continuous pitch bends!): NEVER pass them into polyphonic chord refiner
                    # (which strips all pitch bends and turns monophonic melodies into polyphonic overtone chords!).
                    _is_mono_bent_lead = False
                    try:
                        _mn_chk, _pb_chk, _, _, _ = amp._load_midi_full_events(src_m)
                        if len(_pb_chk) >= 20 and len(_mn_chk) >= 5:
                            _mn_s = sorted(_mn_chk, key=lambda z: float(z["start"]))
                            _ov_m = sum(1 for _ii in range(1, len(_mn_s)) if float(_mn_s[_ii]["start"]) < float(_mn_s[_ii - 1]["end"]) - 0.04)
                            if (_ov_m / float(len(_mn_s))) < 0.08:
                                _is_mono_bent_lead = True
                                print(
                                    f"  [MIDI-MonoProtect] {tk}: preserving monophonic expressive Stage-4 MIDI "
                                    f"({len(_mn_chk)} notes, {len(_pb_chk)} pitch bends) intact!",
                                    flush=True,
                                )
                    except Exception:
                        _is_mono_bent_lead = False
                    if _is_mono_bent_lead:
                        if bak.exists() and bak != mp:
                            shutil.copy2(bak, mp)
                        continue
                    # Pure acoustic/MIDI register & polyphony bounds (ZERO instrument-name word matching!)
                    # Prefer dry stem when available and not over-dried so 6s hall reverb doesn't hallucinate fake notes!
                    ref_mid_wav = wet_p
                    if dry_p.is_file():
                        try:
                            _dm = fx.load_44k(dry_p)[: min(n_samples, RATE * 60)].mean(axis=1)
                            _wm = fx.load_44k(wet_p)[: min(n_samples, RATE * 60)].mean(axis=1)
                            if float(np.sqrt(np.mean(_dm ** 2))) >= float(np.sqrt(np.mean(_wm ** 2))) * 0.45:
                                ref_mid_wav = dry_p
                        except Exception:
                            ref_mid_wav = wet_p
                    p_lo, p_hi, mpoly, _is_sub_m = _infer_acoustic_midi_bounds(src_m, ref_mid_wav, sr=RATE)
                    if _is_sub_m:
                        _sub_reg_keys.add(tk)
                        continue
                    _st_tun_ct = (tun_consensus.get("by_stem_ct") or {}).get(tk)
                    _pb_secs_s = [
                        (
                            float(ly.get("t_start_s", 0.0)),
                            float(ly.get("t_end_s", song_dur_s + 5.0)),
                            float(ly.get("midi_pb_range", ly.get("pb_range", 2.0))),
                        )
                        for ly in (tr.get("layers") or [])
                    ]
                    _tun_secs_s = [
                        (
                            float(ly.get("t_start_s", 0.0)),
                            float(ly.get("t_end_s", song_dur_s + 5.0)),
                            float(ly["tuning_cents"]),
                        )
                        for ly in (tr.get("layers") or [])
                        if ly.get("tuning_cents") is not None
                    ]
                    _mel_mid_tasks.append((
                        tk,
                        (
                            tk, str(src_m), str(ref_mid_wav), str(mp), p_lo, p_hi, mpoly,
                            tun_ct_global, _st_tun_ct, _pb_secs_s, _tun_secs_s, tun_ct_engaged, song_dur_s,
                        ),
                    ))
            # Run melodic MIDI refinement in a scoped short-lived pool (<=3 workers) so worker virtual commit RAM
            # is returned to Windows IMMEDIATELY after MIDI refinement before Rust VST bounce + GPU Post-FX!
            _midi_pool_cm = ProcessPoolExecutor(max_workers=min(3, max(1, len(_mel_mid_tasks)))) if _mel_mid_tasks else None
            _mel_mid_inflight: dict[Any, str] = {}
            _mel_q_i = 0
            if _midi_pool_cm is not None:
                while _mel_q_i < len(_mel_mid_tasks) and len(_mel_mid_inflight) < 3:
                    _tk_q, _arg_q = _mel_mid_tasks[_mel_q_i]
                    _mel_q_i += 1
                    _mel_mid_inflight[_midi_pool_cm.submit(_worker_refine_melodic_midi, _arg_q)] = _tk_q

            from concurrent.futures import ThreadPoolExecutor as _TPE_VOX
            _man_tracks = (manifest.get("tracks") or []) if isinstance(manifest, dict) else []
            _song_bpm_v = float(
                (manifest.get("bpm") if isinstance(manifest, dict) else None)
                or ((manifest.get("song_meta") or {}).get("bpm") if isinstance(manifest, dict) else None)
                or 120.0
            )
            _vox_exp_dir = out_dir / "vocal_expression"
            _vox_jobs: list[tuple[str, Any]] = []
            for _ap_v in recipe.get("audio_passthrough", []):
                _vk = _ap_v.get("key", "")
                _vkl = _vk.lower()
                _is_lead_v = bool(_ap_v.get("is_lead_vocal") or ("lead_vocal" in _vkl))
                _is_back_v = bool(_ap_v.get("is_backing_vocal") or ("backing" in _vkl) or ("harmon" in _vkl))
                if not (_is_lead_v or _is_back_v):
                    continue
                if only_stems_set and _vk not in only_stems_set:
                    continue
                _v_mid_rel = _ap_v.get("midi")
                if not _v_mid_rel:
                    for _mt in _man_tracks:
                        _w_stems_mt = {Path(w).stem for w in (_mt.get("wet_stems") or [])}
                        if str(_mt.get("fx_key") or "") == _vk or str(_mt.get("id") or "") == _vk or (_vk in _w_stems_mt):
                            _v_mid_rel = _mt.get("midi")
                            break
                if not _v_mid_rel:
                    _slug_suf_v = _vk.split("_", 1)[-1] if "_" in _vk else _vk
                    _cand_m = sorted((handoff / "midi" / "tracks").glob(f"*{_slug_suf_v}.mid"))
                    if (not _cand_m) and _is_lead_v:
                        _cand_m = sorted((handoff / "midi" / "tracks").glob("*lead_vocal*.mid"))
                    if _cand_m:
                        _v_mid_rel = str(_cand_m[0].relative_to(handoff))
                if not _v_mid_rel:
                    continue
                _v_mp = handoff / _v_mid_rel
                _v_bak = _v_mp.with_suffix(_v_mp.suffix + ".orig.bak")
                _v_src = _v_bak if _v_bak.exists() else _v_mp
                _v_dry_p = handoff / "stems_dry" / f"{_vk}.wav"
                _v_wet_p = handoff / (_ap_v.get("ref_wet") or _ap_v.get("path") or f"stems_wet/{_vk}.wav")
                _v_ref_wav = _v_dry_p if _v_dry_p.is_file() else _v_wet_p
                _v_mode_ap = str(_ap_v.get("vocal_mode") or "").lower()
                _use_poly_back = bool(_is_back_v) and (_v_mode_ap != "mono") and ("adlib" not in _vkl)
                if _v_ref_wav.is_file():
                    _vox_jobs.append((_vk, (_v_src if _v_src.is_file() else None, _v_ref_wav, _v_mp, _use_poly_back)))
            _vox_pool = _TPE_VOX(max_workers=max(1, min(2, len(_vox_jobs)))) if _vox_jobs else None
            _vox_futs = [
                (
                    _vk,
                    _vox_pool.submit(
                        amp.refine_vocal_midi_pro,
                        _v_args[0], _v_args[1],
                        midi_out=_v_args[2], is_backing=_v_args[3],
                        p_min=45, p_max=90 if _v_args[3] else 88,
                        override_tuning_cents=tun_ct_global, bpm=_song_bpm_v,
                        expression_json_out=_vox_exp_dir / f"{_vk}_expression.json",
                        backup_orig=True,
                    ),
                )
                for _vk, _v_args in _vox_jobs
            ] if _vox_pool is not None else []
            # Universal Reference-Audio Drum MIDI Phantom-Hit Pruner (cleans silent-outro/bleed ghost drum hits!)
            if drum_midi_rel and (handoff / drum_midi_rel).is_file():
                _dtrks_pr = (recipe.get("drums") or {}).get("tracks") or {}
                if (not only_stems_set) or any(dk in only_stems_set for dk in _dtrks_pr):
                    _dpr = amp.prune_phantom_drum_midi_hits(
                        handoff / drum_midi_rel, handoff, _dtrks_pr, midi_out=handoff / drum_midi_rel, backup_orig=True,
                    )
                    if _dpr.get("pruned", 0) > 0 or _dpr.get("added", 0) > 0:
                        print(f"  [Drum-MIDI-Sync] {Path(drum_midi_rel).name} | pruned={_dpr.get('pruned', 0)} added={_dpr.get('added', 0)} kept={_dpr['kept']} p_ex={_dpr.get('pruned_examples', [])[:4]} a_ex={_dpr.get('added_examples', [])[:4]}", flush=True)
            for tr in recipe.get("tracks", []):
                tk = tr["key"]
                if (only_stems_set and tk not in only_stems_set) or (tk not in _sub_reg_keys):
                    continue
                mp = handoff / tr["midi"]
                bak_b = mp.with_suffix(mp.suffix + ".orig.bak")
                src_b = bak_b if bak_b.exists() else mp
                wet_b = handoff / (tr.get("ref_wet") or f"stems_wet/{tk}.wav")
                if src_b.exists() and wet_b.exists():
                    _br = amp.refine_bass_midi_onset_and_tails(src_b, wet_b, midi_out=mp, backup_orig=True)
                    if _br.get("modified"):
                        print(
                            f"  [Bass-MIDI-Lock] {tk:25s} | shift={_br['lag_shift_ms']:+.1f}ms "
                            f"(r {_br['r_before']:.3f}->{_br['r_after']:.3f}) | snapped={_br['snapped']} tails_ext={_br['tails_extended']}",
                            flush=True,
                        )
                _pb_secs = [
                    (
                        float(ly.get("t_start_s", 0.0)),
                        float(ly.get("t_end_s", song_dur_s + 5.0)),
                        float(ly.get("midi_pb_range", ly.get("pb_range", 2.0))),
                    )
                    for ly in (tr.get("layers") or [])
                ]
                _tun_secs_b = [
                    (
                        float(ly.get("t_start_s", 0.0)),
                        float(ly.get("t_end_s", song_dur_s + 5.0)),
                        float(ly["tuning_cents"]),
                    )
                    for ly in (tr.get("layers") or [])
                    if ly.get("tuning_cents") is not None
                ]
                if (tun_ct_engaged or _tun_secs_b) and mp.exists():
                    _b_sync = amp.sync_midi_tuning_lock(
                        mp, tun_ct_global,
                        pb_range_sections=_pb_secs,
                        section_tuning_cents=_tun_secs_b or None,
                        dur_s=song_dur_s,
                        backup_orig=True,
                    )
                    print(f"  [Bass-TuningLock] {tk:26s} | tun={tun_ct_global:+.1f}ct sec_tun={_tun_secs_b} | pbs={_b_sync.get('n_pitchwheels')} secs={_b_sync.get('sections')}", flush=True)
            try:
                while _mel_mid_inflight or _mel_q_i < len(_mel_mid_tasks):
                    while _midi_pool_cm is not None and _mel_q_i < len(_mel_mid_tasks) and len(_mel_mid_inflight) < 3:
                        _tk_q, _arg_q = _mel_mid_tasks[_mel_q_i]
                        _mel_q_i += 1
                        _mel_mid_inflight[_midi_pool_cm.submit(_worker_refine_melodic_midi, _arg_q)] = _tk_q
                    if _mel_mid_inflight:
                        _done_m, _ = wait(list(_mel_mid_inflight.keys()), return_when=FIRST_COMPLETED)
                        for _fm in _done_m:
                            _tk_d = _mel_mid_inflight.pop(_fm)
                            _, _stm_d = _fm.result()
                            _mel_mid_results[_tk_d] = _stm_d
            finally:
                if _midi_pool_cm is not None:
                    _midi_pool_cm.shutdown(wait=True)
            for _tk_m, _ in _mel_mid_tasks:
                stm = _mel_mid_results[_tk_m]
                print(f"  [MIDI-Pro] {_tk_m:26s} | regime={stm['articulation_regime']} fam={stm['dominant_scale_family']} tun={stm['tuning_cents']:+.1f}ct | n={stm['n_in']}->{stm['n_out']}", flush=True)
            # Neural CUDA `torchfcpe` 10 ms F0 Lock for Monophonic Melodic Leads:
            # 100% acoustically self-gated inside `refine_monophonic_lead_fcpe` (measured overlap <= 1.22,
            # physical pitch range [38, 94], and strict non-regressing score + octave_aware_f1 — ZERO keyword lists!).
            for _tr_fc in recipe.get("tracks", []):
                _tk_fc = str(_tr_fc.get("key") or "")
                if only_stems_set and _tk_fc not in only_stems_set:
                    continue
                if not _tr_fc.get("midi"):
                    continue
                _mp_fc = handoff / _tr_fc["midi"]
                _dry_fc = handoff / "stems_dry" / f"{_tk_fc}.wav"
                _wet_fc = handoff / (_tr_fc.get("ref_wet") or f"stems_wet/{_tk_fc}.wav")
                _ref_fc = _dry_fc if _dry_fc.is_file() else _wet_fc
                if _mp_fc.is_file() and _ref_fc.is_file():
                    _fc_rep = amp.refine_monophonic_lead_fcpe(
                        _mp_fc, _ref_fc, midi_out=_mp_fc,
                        override_tuning_cents=tun_ct_global,
                        bpm=_song_bpm_v,
                        backup_orig=False,
                    )
                    if _fc_rep.get("modified"):
                        print(
                            f"  [Lead-FCPE-Pro] {_tk_fc:23s} | n={_fc_rep['n_before']}->{_fc_rep['n_after']} "
                            f"(fixes={_fc_rep['spikes_fixed']}, ghosts={_fc_rep['ghosts_pruned']}, pb={_fc_rep['n_pitch_bends']}) | "
                            f"score={_fc_rep['score_before']}->{_fc_rep['score_after']}% | "
                            f"chroma={_fc_rep['chroma_before']}->{_fc_rep['chroma_after']} ({_fc_rep['elapsed_s']}s)",
                            flush=True,
                        )
            print(f"  [Timing] Parallel MIDI refinement finished in {time.time() - _t_mid_ref:.1f}s", flush=True)
            # Stage A: Universal Cross-Instrument MIDI-to-MIDI Collision Cleaner (all melodic stems together!)
            _x_midis = {
                tr["key"]: (handoff / tr["midi"])
                for tr in recipe.get("tracks", [])
                if tr.get("midi") and (handoff / tr["midi"]).exists()
            }
            _x_wets = {
                tr["key"]: (handoff / (tr.get("ref_wet") or f"stems_wet/{tr['key']}.wav"))
                for tr in recipe.get("tracks", [])
                if tr.get("key") in _x_midis
            }
            _x_prot = {k for k in _x_midis if only_stems_set and k not in only_stems_set}
            if len(_x_midis) >= 2:
                _x_rep = amp.clean_cross_stem_midi_clashes(
                    _x_midis, _x_wets, orig_mix_path,
                    tuning_cents=float(tun_ct_global or 0.0),
                    protected_stems=_x_prot,
                )
                print(
                    f"  [CrossStem-MIDI] scanned={_x_rep['overlaps_scanned']} | "
                    f"tails={_x_rep['tails_trimmed']}, overtone={_x_rep['overtone_ghosts_pruned']}, "
                    f"tiebreak={_x_rep['audio_tiebreak_pruned']} | preserved_musical={_x_rep['preserved_musical']} | "
                    f"modified={_x_rep['modified_stems']} ({_x_rep['elapsed_s']}s)",
                    flush=True,
                )
            # Collect concurrent Vocal Melody & Backing Vocal Harmony MIDI Refinement results
            if _vox_pool is not None:
                try:
                    for _vk, _vfut in _vox_futs:
                        _v_rep = _vfut.result()
                        print(
                            f"  [Vocal-MIDI-Pro] {_vk:24s} ({_v_rep.get('mode')}) | "
                            f"n={_v_rep.get('n_before')}->{_v_rep.get('n_after')} "
                            f"(pb={_v_rep.get('n_pitch_bends', 0)}) | "
                            f"score={_v_rep.get('score_before')}->{_v_rep.get('score_after')}% | "
                            f"chroma={_v_rep.get('chroma_before')}->{_v_rep.get('chroma_after')} | "
                            f"onset={_v_rep.get('onset_recall_before')}->{_v_rep.get('onset_recall_after')}% "
                            f"| accepted={_v_rep.get('modified')} ({_v_rep.get('elapsed_s')}s)",
                            flush=True,
                        )
                finally:
                    _vox_pool.shutdown(wait=True)
        # Stage-0 Surge XT Guard (shared 1:1 with --simulate-stem --sim-bounce-vst!)
        for _tr_s in recipe.get("tracks", []):
            _apply_stage0_surge_guards_to_track(_tr_s, _wet_for_tun.get(str(_tr_s.get("key") or "")), sr=RATE)
        # Stage A-B4 (Part B-2A-1, Entry 135): Optional canonical byte-frozen B4 + Step 3 melodic MIDI cutover!
        _orig_mix_m_cal = orig_mix[:n_samples].mean(axis=1).astype(np.float32)
        _b4_pre_cal: dict[str, Path] = {}
        if melodic_midi_source in ("b4_raw", "b4_hygiene"):
            _b4_pre_cal, b4_midi_cutover_reports = _transcribe_recipe_melodic_midis_b4(
                recipe, handoff, work_dir, n_samples,
                melodic_midi_source=melodic_midi_source,
                b4_model_variant=b4_model_variant,
                b4_decode_mode=b4_decode_mode,
                only_stems=only_stems_set,
                tun_ct_global=tun_ct_global,
                tun_ct_engaged=tun_ct_engaged,
                tun_consensus=tun_consensus,
                song_dur_s=song_dur_s,
                orig_mix_mono=_orig_mix_m_cal,
            )
        if _retrans_drum_p is not None and _retrans_drum_p.is_file():
            _b4_pre_cal["__drums__"] = _retrans_drum_p
        # Stage A — Automated Dynamic MIDI Velocity & Drum Articulation Calibration (BEFORE Gate H3, Dry Cache & Rust Load!)
        calibrated_midi_map, midi_vel_cal_reports = _auto_calibrate_recipe_midis(
            recipe, handoff, work_dir, n_samples,
            only_stems=only_stems_set,
            pre_cal_map=_b4_pre_cal,
            run_cross_stem_hygiene=(melodic_midi_source != "b4_raw"),
            orig_mix_mono=_orig_mix_m_cal,
            tun_ct_global=float(tun_ct_global or 0.0),
            tun_ct_engaged=bool(tun_ct_engaged),
            tun_consensus=tun_consensus,
        )
        # Persist finalized calibrated melodic MIDIs under `out_dir/calibrated_midi/` so future incremental
        # `--only-stems` runs against a copied `out_dir` always anchor cross-stem pruning on exact frozen sibling MIDIs!
        _out_cal_mid_dir = out_dir / "calibrated_midi"
        for _cmk, _cmp in calibrated_midi_map.items():
            if _cmk == "__drums__" or (not Path(_cmp).is_file()):
                continue
            if only_stems_set and _cmk not in only_stems_set and (_out_cal_mid_dir / f"{_cmk}.mid").is_file():
                continue
            try:
                _out_cal_mid_dir.mkdir(parents=True, exist_ok=True)
                _dst_cm = _out_cal_mid_dir / f"{_cmk}.mid"
                if Path(_cmp).resolve() != _dst_cm.resolve():
                    shutil.copy2(Path(_cmp), _dst_cm)
            except Exception:
                pass
        # Stage 6B Arm 1 ([M-S6A-N2]): persist finalized calibrated drum MIDI directly inside `out_dir/`
        # so offline `audio_diagnostics_pro.py --rescore-dir` matches live `stem_gate_audit.json` 1:1!
        _persisted_drum_mid_rel: str | None = None
        _final_dm_src = calibrated_midi_map.get("__drums__")
        if _final_dm_src is None or (not Path(_final_dm_src).is_file()):
            _dm_rel_fb = (recipe.get("drums") or {}).get("midi")
            if _dm_rel_fb and (handoff / _dm_rel_fb).is_file():
                _final_dm_src = handoff / _dm_rel_fb
        if _final_dm_src is not None and Path(_final_dm_src).is_file():
            _dm_persist_p = out_dir / "drums_01_drums_adaptive_kit.mid"
            shutil.copy2(Path(_final_dm_src), _dm_persist_p)
            _persisted_drum_mid_rel = _dm_persist_p.name
        # Pre-Render Gate H3 (MIDI Velocity-Collapse & Chord-Recall Regression Sanity Check across ALL melodic tracks!)
        _h3_futs: list[tuple[str, Any]] = []
        for _tr_h3 in recipe.get("tracks", []):
            _tk_h3 = _tr_h3["key"]
            _orig_mp_h3 = (handoff / _tr_h3["midi"]) if _tr_h3.get("midi") else None
            _mp_h3 = calibrated_midi_map.get(_tk_h3) or _orig_mp_h3
            _wp_h3 = handoff / (_tr_h3.get("ref_wet") or f"stems_wet/{_tk_h3}.wav")
            if _mp_h3 is not None and _mp_h3.is_file() and _wp_h3.is_file():
                # When B4 melodic cutover (`b4_raw`/`b4_hygiene`) is active, anchor Gate H3 against
                # B4's own pre-calibration MIDI (`_b4_pre_cal[_tk_h3]`) instead of legacy Basic-Pitch `.orig.bak`,
                # so B4 is never penalized for dropping Basic-Pitch ghost chords!
                _b4_base_h3 = _b4_pre_cal.get(_tk_h3) if melodic_midi_source in ("b4_raw", "b4_hygiene") else None
                if _b4_base_h3 is not None and Path(_b4_base_h3).is_file():
                    _bak_h3 = Path(_b4_base_h3)
                else:
                    _bak_cand = _orig_mp_h3.with_suffix(_orig_mp_h3.suffix + ".orig.bak") if _orig_mp_h3 is not None else _mp_h3.with_suffix(_mp_h3.suffix + ".orig.bak")
                    _bak_h3 = _bak_cand if _bak_cand.is_file() else (_orig_mp_h3 if (_orig_mp_h3 is not None and _orig_mp_h3 != _mp_h3 and _orig_mp_h3.is_file()) else _bak_cand)
                _h3_src_p = _bak_h3 if _bak_h3.is_file() else _mp_h3
                _p_lo_h3, _p_hi_h3, _, _ = _infer_acoustic_midi_bounds(_h3_src_p, _wp_h3, sr=RATE)
                _is_pad_h3 = str((_mel_mid_results.get(_tk_h3) or {}).get("articulation_regime", "")) == "swelled_legato"
                _h3_futs.append((
                    _tk_h3,
                    shared_pool.submit(
                        _worker_gate_h3,
                        (_tk_h3, str(_mp_h3), str(_bak_h3), str(_wp_h3), n_samples, _is_pad_h3, _p_lo_h3, _p_hi_h3),
                    ),
                ))
        for _tk_h3, _fut_h3 in _h3_futs:
            _, _h3_rep = _fut_h3.result()
            midi_sanity_h3_reports[_tk_h3] = _h3_rep
            print(
                f"  [Gate-H3] {'PASS' if _h3_rep['passed'] else 'FAIL'} {_tk_h3:26s} | "
                f"n={_h3_rep.get('n_notes', 0)} vel<=20={_h3_rep.get('pct_vel_le_20', 0.0):.1f}% "
                f"recall_drop={_h3_rep.get('chord_recall_drop_vs_orig_pct', 0.0):.1f}% "
                f"prec={_h3_rep.get('chord_precision_pct', 100.0):.1f}%"
                + (f" | {'; '.join(_h3_rep['reasons'])}" if _h3_rep.get("reasons") else ""),
                flush=True,
            )
        # Stage B-Step3 (Part B-2A-2, Entry 135): Optional read-only `Step 3 e_timbre_dry_64` dry-patch retrieval/ranking!
        _lock_patches_flag = bool(getattr(args, "lock_patches", False))
        if step3_patch_retrieval and (not _lock_patches_flag):
            import hybrid_step3_patch_retriever as _s3ret_full
            _full_s3_a4_hz = float(440.0 * (2.0 ** (tun_ct_global / 1200.0))) if tun_ct_engaged else 440.0
            for _tr_s3r in recipe.get("tracks", []):
                _tk_s3r = str(_tr_s3r.get("key") or "")
                if only_stems_set and _tk_s3r not in only_stems_set:
                    continue
                _mp_s3r = calibrated_midi_map.get(_tk_s3r) or ((handoff / _tr_s3r["midi"]) if _tr_s3r.get("midi") else None)
                _wp_s3r = handoff / (_tr_s3r.get("ref_wet") or f"stems_wet/{_tk_s3r}.wav")
                if _mp_s3r is None or (not _mp_s3r.is_file()) or (not _wp_s3r.is_file()):
                    continue
                _w_arr_s3r = fx.load_44k(_wp_s3r)[:n_samples]
                if len(_w_arr_s3r) < n_samples:
                    _w_arr_s3r = np.vstack([_w_arr_s3r, np.zeros((n_samples - len(_w_arr_s3r), 2))])
                _dp_s3r = handoff / "stems_dry" / f"{_tk_s3r}.wav"
                _d_arr_s3r = fx.load_44k(_dp_s3r)[:n_samples] if _dp_s3r.is_file() else None
                _s3_pre_ct = float(pre_tune_cents_by_stem.get(_tk_s3r, tun_ct_global if tun_ct_engaged else 0.0))
                _s3_a4_hz = float(440.0 * (2.0 ** (_s3_pre_ct / 1200.0))) if abs(_s3_pre_ct) >= 8.0 else 440.0
                _rep_s3r = _s3ret_full.retrieve_step3_dry_patch_for_track(
                    tr=_tr_s3r,
                    song_slug=song_slug,
                    live_host_url=live_host_url,
                    ref_wet_st=_w_arr_s3r,
                    midi_path=_mp_s3r,
                    song_dur_s=song_dur_s,
                    ref_dry_st=_d_arr_s3r,
                    orig_mix_mono=_orig_mix_m_cal,
                    pre_tune_cents=_s3_pre_ct,
                    a4_ref_hz=_s3_a4_hz,
                    sr=RATE,
                    apply_surge_guards_fn=_apply_stage0_surge_guards_to_track,
                    step3_model_variant=str(getattr(args, "step3_model", "h1_v8_step3_factorized")),
                )
                if _rep_s3r.get("any_adopted"):
                    _tr_s3r["layers"] = _rep_s3r["updated_layers"]
                    # Stage 4B-3b Arm 1 (D-E140-2): lock Step 3 adoption against downstream PatchResolve-Stack / AutoEscalate
                    # overwrites ONLY when adopted span(s) genuinely cleared the strict catalog similarity floor (>= 0.72);
                    # sub-threshold `__INIT__` rescues (e.g. `0.6828 < 0.72` Uni Saw FB on piano) stay unlocked as soft seeds!
                    _s3_ad_spans = [
                        sp for sp in (_rep_s3r.get("spans") or [])
                        if str(sp.get("decision") or "") == "adopted_step3_patch"
                    ]
                    _s3_all_cleared_cat = bool(_s3_ad_spans) and all(
                        float(sp.get("best_catalog_cos", 0.0)) >= float(sp.get("min_catalog_cos_thresh", 0.72)) - 1e-6
                        for sp in _s3_ad_spans
                    )
                    if _s3_all_cleared_cat:
                        _tr_s3r["step3_patch_locked"] = True
                        _tr_s3r["auto_resolve_patch"] = False
                        _tr_s3r["auto_resolve_patch_force"] = False
                    else:
                        print(
                            f"  [Step3-PatchRet-SoftSeed] {_tk_s3r:24s} | adopted below catalog floor (<0.72 vs __INIT__); "
                            f"keeping PatchResolve/AutoEscalate unlocked",
                            flush=True,
                        )
                    _apply_stage0_surge_guards_to_track(_tr_s3r, _w_arr_s3r, sr=RATE)
                    # Stage 5 Arm 1: Re-sync per-span `tuning_cents` into track calibrated MIDI if Step 3 detected a span-local tape offset!
                    _s3_tsecs = [
                        (
                            float(_ly.get("t_start_s", 0.0)),
                            float(_ly.get("t_end_s", song_dur_s + 5.0)),
                            float(_ly["tuning_cents"]),
                        )
                        for _ly in (_tr_s3r.get("layers") or [])
                        if _ly.get("tuning_cents") is not None and abs(float(_ly["tuning_cents"])) >= 4.0
                    ]
                    if _s3_tsecs and _mp_s3r.is_file():
                        _s3_pbsecs = [
                            (
                                float(_ly.get("t_start_s", 0.0)),
                                float(_ly.get("t_end_s", song_dur_s + 5.0)),
                                float(_ly.get("midi_pb_range", _ly.get("pb_range", 2.0))),
                            )
                            for _ly in (_tr_s3r.get("layers") or [])
                        ]
                        _s3_mid_dst = work_dir / "calibrated_midi" / f"{_tk_s3r}_s3_span_tuned.mid"
                        _s3_mid_dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(_mp_s3r, _s3_mid_dst)
                        amp.sync_midi_tuning_lock(
                            _s3_mid_dst,
                            float(_s3_pre_ct),
                            pb_range_sections=_s3_pbsecs,
                            section_tuning_cents=_s3_tsecs,
                            dur_s=song_dur_s,
                            backup_orig=False,
                        )
                        calibrated_midi_map[_tk_s3r] = _s3_mid_dst
                        print(f"  [Step3-SpanTuneLock] {_tk_s3r:24s} | synced section_tuning_cents={_s3_tsecs}", flush=True)
                step3_patch_retrieval_reports[_tk_s3r] = {
                    k: v for k, v in _rep_s3r.items() if k != "updated_layers"
                }
        eff_live_recipe_p = work_dir / f"{song_slug}_live_effective_recipe.json"
        eff_live_recipe_p.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
        # Clear fx_budget entries for stems being re-rendered now (preserve frozen stems cleanly!)
        if only_stems_set:
            for _rk in list(fx_budget_by_stem.keys()):
                if _rk in only_stems_set:
                    fx_budget_by_stem.pop(_rk, None)
        else:
            fx_budget_by_stem.clear()
        _t_lr_0 = time.time()
        lr_stems, lr_refs, lr_meta = _bounce_recipe_via_live_rust_host(
            live_host_url, song_slug, recipe, handoff, stems_out_dir, n_samples,
            only_stems=only_stems_set,
            fx_measured_by_stem=fx_measured_by_stem,
            recipe_path_override=eff_live_recipe_p,
            stage_snapshots_out=stage_snapshots,
            fx_budget_out=fx_budget_by_stem,
            executor=shared_pool,
            work_dir=work_dir,
            calibrated_midi_map=calibrated_midi_map,
            orig_mix_mono=orig_mix[:n_samples].mean(axis=1),
            stop_on_reject=bool(getattr(args, "stop_on_reject", False)),
            hybrid_step3_out=hybrid_step3_by_stem,
            pre_tune_cents=(tun_ct_global if tun_ct_engaged else 0.0),
            pre_tune_cents_by_stem=pre_tune_cents_by_stem,
            b4_model_variant=b4_model_variant,
            b4_decode_mode=b4_decode_mode,
            lock_patches=_lock_patches_flag,
            step3_retrieval_reports=step3_patch_retrieval_reports,
            neutral_sfz_h1_out=neutral_sfz_h1_by_stem,
        )
        print(f"  [Timing] LiveRust + Python post-FX finished in {time.time() - _t_lr_0:.1f}s", flush=True)
        # Re-sync finalized post-Stage-A calibrated MIDIs (DryVST-MicroTune, DryVST-SectionTune,
        # PostDryBounce-ExtraNotePruner, Step3-SpanTuneLock) into `out_dir/calibrated_midi/` so
        # persisted training MIDIs match `dataset_record.json` hashes 1:1 after `.work_*` cleanup!
        for _cmk2, _cmp2 in calibrated_midi_map.items():
            if _cmk2 == "__drums__" or (not Path(_cmp2).is_file()):
                continue
            if only_stems_set and _cmk2 not in only_stems_set:
                continue
            try:
                _out_cal_mid_dir.mkdir(parents=True, exist_ok=True)
                _dst_cm2 = _out_cal_mid_dir / f"{_cmk2}.mid"
                if Path(_cmp2).resolve() != _dst_cm2.resolve():
                    shutil.copy2(Path(_cmp2), _dst_cm2)
            except Exception:
                pass
        fx_budget_path.write_text(json.dumps(fx_budget_by_stem, indent=2), encoding="utf-8")
        stems_rendered.update(lr_stems)
        stems_ref.update(lr_refs)
        render_meta.extend(lr_meta)
        refined_tracks_out = list(recipe.get("tracks", []))
    else:
        _orig_mix_m_off = orig_mix[:n_samples].mean(axis=1).astype(np.float32)
        _b4_pre_cal_off: dict[str, Path] = {}
        if melodic_midi_source in ("b4_raw", "b4_hygiene"):
            _b4_pre_cal_off, b4_midi_cutover_reports = _transcribe_recipe_melodic_midis_b4(
                recipe, handoff, work_dir, n_samples,
                melodic_midi_source=melodic_midi_source,
                b4_model_variant=b4_model_variant,
                b4_decode_mode=b4_decode_mode,
                only_stems=only_stems_set,
                tun_ct_global=tun_ct_global,
                tun_ct_engaged=tun_ct_engaged,
                tun_consensus=tun_consensus,
                song_dur_s=song_dur_s,
                orig_mix_mono=_orig_mix_m_off,
            )
        calibrated_midi_map, midi_vel_cal_reports = _auto_calibrate_recipe_midis(
            recipe, handoff, work_dir, n_samples,
            only_stems=only_stems_set,
            pre_cal_map=_b4_pre_cal_off,
            run_cross_stem_hygiene=(melodic_midi_source != "b4_raw"),
            orig_mix_mono=_orig_mix_m_off,
            tun_ct_global=float(tun_ct_global or 0.0),
            tun_ct_engaged=bool(tun_ct_engaged),
            tun_consensus=tun_consensus,
        )
        # 1. Adaptive Drums
        if drum_cfg:
            if not drum_midi_rel:
                for m_tr in manifest.get("tracks", []):
                    if str(m_tr.get("category", "")).lower() == "drum" and m_tr.get("midi"):
                        drum_midi_rel = m_tr["midi"]
                        break
            if drum_midi_rel:
                _eff_drum_midi_rel = str(calibrated_midi_map["__drums__"]) if "__drums__" in calibrated_midi_map else drum_midi_rel
                print(f"Mixing Clean Studio / Adaptive Drum Kit ({'with Closed-Loop Gauntlet Refinement' if do_refine else 'standard'})...", flush=True)
                d_rend, d_refs = render_adaptive_drums(
                    handoff, work_dir, _eff_drum_midi_rel, n_samples, drum_cfg, ctx,
                    refine=do_refine, fx_measured_by_stem=fx_measured_by_stem, gauntlet_reports=gauntlet_reports,
                )
                stems_rendered.update(d_rend)
                stems_ref.update(d_refs)
                for pk in d_rend:
                    w_val = drum_cfg.get("pieces", {}).get(pk, {}).get(
                        "width",
                        0.0 if drum_cfg.get("tracks", {}).get(pk, {}).get("mono_out") else drum_cfg.get("tracks", {}).get(pk, {}).get("width", 0.3),
                    )
                    eng_lbl = "sfz_studio_kit" if drum_cfg.get("tracks") and drum_cfg.get("sfz") else "drum_oneshots"
                    render_meta.append({"key": pk, "engine": eng_lbl, "width": w_val})

        # 2. Pitched / VST Tracks (Closed-Loop Refinement Gauntlet: Stage A MIDI -> Stage B VST Knobs -> Stage C FX!)
        for tr in recipe.get("tracks", []):
            key = tr["key"]
            midi_path = calibrated_midi_map.get(key) or (handoff / tr["midi"])
            if not midi_path.exists():
                print(f"  [SKIP] Missing MIDI: {midi_path}", flush=True)
                continue
            ref_rel = tr.get("ref_wet")
            has_ref = bool(ref_rel and (handoff / ref_rel).exists())

            if do_refine and has_ref:
                ir_cand = handoff / "fx_irs" / f"{key}_ir.wav"
                proc, updated_tr, g_rep = rg.run_melodic_track_gauntlet(
                    track_cfg=tr,
                    handoff=handoff,
                    work_dir=work_dir,
                    out_dir=out_dir,
                    cache_dir=cache_dir,
                    n_samples=n_samples,
                    use_keyscape=use_keyscape,
                    fx_measured=fx_measured_by_stem.get(key),
                    ir_path=ir_cand if ir_cand.exists() else None,
                    ctx=ctx,
                )
                gauntlet_reports.append(g_rep)
                refined_tracks_out.append(updated_tr)
                layer_infos = [
                    {"engine": lyr["engine"], "patch": lyr["patch"], "param_overrides": lyr.get("param_overrides")}
                    for lyr in updated_tr.get("layers", [])
                ]
                matched, ref_arr = fx.exact_stem_rms_match(
                    proc, handoff / ref_rel, n_samples,
                    trim_db=float(updated_tr.get("trim_db", 0.0)),
                    window_s=updated_tr.get("window_s"),
                    sr=RATE,
                )
                stems_rendered[key] = matched
                stems_ref[key] = ref_arr
                render_meta.append({
                    "key": key,
                    "label": updated_tr.get("label", key),
                    "midi": updated_tr["midi"],
                    "refined_midi": updated_tr.get("refined_midi"),
                    "width": float(updated_tr.get("width", 0.4)),
                    "layers": layer_infos,
                    "in_bed_bus": key in set(recipe.get("bed_bus_stems", [])),
                    "audition_summary": updated_tr.get("audition_summary"),
                    "gauntlet": g_rep,
                })
                continue

            refined_tracks_out.append(tr)
            layer_arrays: list[tuple[np.ndarray, float]] = []
            layer_infos = []
            for lyr in tr["layers"]:
                arr, info = _render_single_layer(
                    lyr, midi_path, n_samples, work_dir, cache_dir, use_keyscape,
                    recipe.get("cache_prefix", song_slug),
                )
                layer_arrays.append((arr, float(lyr.get("weight", 1.0))))
                layer_infos.append(info)
            dry_blend = layer_arrays[0][0] if len(layer_arrays) == 1 else fx.blend_norm(layer_arrays)
            cache_note = "CACHED" if all(i.get("cache_hit", True) for i in layer_infos if i["engine"] in ("trilian", "keyscape")) else "RENDERED"
            print(f"  [{cache_note:8s}] {key:30s} ({', '.join(i['engine'] + ':' + Path(i['patch']).stem for i in layer_infos)})", flush=True)

            ctx["midi_path"] = midi_path
            proc = fx.apply_fx_chain(dry_blend, tr.get("fx", []), ctx=ctx, sr=RATE)
            if has_ref:
                ref_for_eq = fx.load_44k(handoff / ref_rel)
                if len(ref_for_eq) < n_samples:
                    ref_for_eq = np.vstack([ref_for_eq, np.zeros((n_samples - len(ref_for_eq), 2))])
                ref_for_eq = ref_for_eq[:n_samples]
                # Auto sub-sample lag alignment (fixes consistent MIDI/VST timing offsets up to +-35 ms!)
                proc, shift_ms = apm.auto_align_stem_lag(proc, ref_for_eq, sr=RATE, max_lag_ms=35.0)
                if abs(shift_ms) >= 2.0:
                    print(f"    [LAG-ALIGN] {key:28s}: shifted {shift_ms:+.1f} ms to lock reference pocket", flush=True)
                if tr.get("apply_stem_match_eq"):
                    proc = apm.apply_bounded_stem_match_eq(proc, ref_for_eq, sr=RATE, max_eq_db=8.5)
                matched, ref_arr = fx.exact_stem_rms_match(
                    proc, handoff / ref_rel, n_samples,
                    trim_db=float(tr.get("trim_db", 0.0)),
                    window_s=tr.get("window_s"),
                    sr=RATE,
                )
                stems_rendered[key] = matched
                stems_ref[key] = ref_arr
            else:
                stems_rendered[key] = proc

            render_meta.append({
                "key": key,
                "label": tr.get("label", key),
                "midi": tr["midi"],
                "width": float(tr.get("width", 0.4)),
                "layers": layer_infos,
                "in_bed_bus": key in set(recipe.get("bed_bus_stems", [])),
                "audition_summary": tr.get("audition_summary"),
            })

    # Include passthrough audio stems in stem dictionary for Category 8/9 audit & export
    for k, arr in passthrough_audio.items():
        stems_rendered[k] = arr
        stems_ref[k] = arr

    # =========================================================================
    # STAGE 5 (PILLARS 2 & 3): GPU JOINT FULL-MIX OPTIMIZER AGAINST TRUE `orig_mix`
    #   Runs right after per-stem 4-stage `ddsp_v2` post-FX and BEFORE Step 3B,
    #   WAV export, and Premaster assembly so Step 3B tiles, Step 3B full-song visuals,
    #   exported `stems_rendered/*.wav`, Solo Split-Ear WAVs, Cat 8/9/11/12, AND
    #   Premaster ALL evaluate the exact same mix-optimized stems (`sum(stems)==premaster` GOLD!).
    # =========================================================================
    channel_strip_mode = str(recipe.get("channel_strip_mode", "ddsp_v2")).lower()
    mix_opt_report: dict[str, Any] = {"applied": False, "mode": channel_strip_mode}
    if recipe.get("auto_fader_calibrate", True) is not False:
        _anc_keys_mix = set(passthrough_audio.keys())
        if only_stems_set:
            _anc_keys_mix |= {k for k in stems_rendered.keys() if k not in only_stems_set}
        _t_mixopt0 = time.time()
        if channel_strip_mode == "ddsp_v2":
            try:
                import ddsp_joint_optimizer as _ddsp_opt
                _opt_stems, mix_opt_report = _ddsp_opt.optimize_full_mix_to_orig_gpu(
                    stems_rendered,
                    orig_mix[:n_samples],
                    anchor_keys=_anc_keys_mix,
                    stems_ref=stems_ref,
                    vocal_key=vocal_key,
                    sr=RATE,
                    max_fader_db=0.55,
                    max_eq_db=1.2,
                    max_section_ride_db=0.85,
                    section_s=4.0,
                    n_steps=45,
                )
                if isinstance(_opt_stems, dict):
                    import dsp_invariants as _dspi_st5
                    for _ok, _oarr in _opt_stems.items():
                        if _ok in stems_rendered and _ok not in _anc_keys_mix:
                            _oa = np.asarray(_oarr, dtype=np.float32)
                            if len(_oa) < n_samples:
                                _oa = np.vstack([_oa, np.zeros((n_samples - len(_oa), 2), dtype=np.float32)])
                            _oa = _oa[:n_samples]
                            # Re-enforce silence gate + anti-click after Stage-5 4096-pt ISTFT so zero
                            # STFT window-smear leaks into silent outro tails (e.g. 02_snare 256-260s) or clicks!
                            if _ok in stems_ref and stems_ref[_ok] is not None:
                                _oa = fx.apply_ref_true_silence_gate(_oa, stems_ref[_ok][:n_samples], sr=RATE)
                            _oa = _dspi_st5.enforce_anti_click_guard(_oa, sr=RATE, min_fade_ms=4.0)
                            stems_rendered[_ok] = np.ascontiguousarray(_oa, dtype=np.float32)
                    _opt_stems.clear()
                try:
                    import torch as _t_mopt
                    if _t_mopt.cuda.is_available():
                        _t_mopt.cuda.empty_cache()
                except Exception:
                    pass
                import gc as _gc_mopt
                _gc_mopt.collect()
                _fader_map = (
                    (mix_opt_report or {}).get("fader_db")
                    or (mix_opt_report or {}).get("faders_db")
                    or {}
                )
                _fader_str = (
                    ", ".join(f"{k}:{float(v):+.2f}dB" for k, v in sorted(_fader_map.items()) if abs(float(v)) >= 0.02)
                    if isinstance(_fader_map, dict) else ""
                )
                _loss_b = (mix_opt_report or {}).get("loss_before")
                _loss_a = (mix_opt_report or {}).get("loss_after")
                _loss_str = f" | loss {float(_loss_b):.4f}->{float(_loss_a):.4f}" if (_loss_b is not None and _loss_a is not None) else ""
                print(
                    f"  [Stage5-MixOpt-GPU] Optimized full mix against TRUE orig_mix ({time.time() - _t_mixopt0:.2f}s)"
                    f"{_loss_str}" + (f" | {_fader_str}" if _fader_str else ""),
                    flush=True,
                )
            except Exception as _mixopt_exc:
                print(f"  [Stage5-MixOpt-GPU] WARN fallback to scalar FaderCalib ({_mixopt_exc})", flush=True)
                _cal_trims, _fcal_rep = fx.calibrate_premaster_stem_faders(
                    stems_rendered, orig_mix[:n_samples],
                    anchor_keys=_anc_keys_mix, stems_ref=stems_ref, vocal_key=vocal_key,
                    sr=RATE, max_trim_db=0.40, ridge_lambda=1.60,
                )
                mix_opt_report = {
                    "applied": bool(_fcal_rep.get("applied")),
                    "mode": "fader_calib_fallback",
                    "error": str(_mixopt_exc),
                    "fader_calib": _fcal_rep,
                }
                if _fcal_rep.get("applied"):
                    for _ck, _cdb in _cal_trims.items():
                        if abs(_cdb) >= 0.01 and _ck in stems_rendered:
                            stems_rendered[_ck] = stems_rendered[_ck] * float(10.0 ** (_cdb / 20.0))
        else:
            _cal_trims, mix_opt_report = fx.calibrate_premaster_stem_faders(
                stems_rendered, orig_mix[:n_samples],
                anchor_keys=_anc_keys_mix, stems_ref=stems_ref, vocal_key=vocal_key,
                sr=RATE, max_trim_db=0.40, ridge_lambda=1.60,
            )
            if mix_opt_report.get("applied"):
                for _ck, _cdb in _cal_trims.items():
                    if abs(_cdb) >= 0.01 and _ck in stems_rendered:
                        stems_rendered[_ck] = stems_rendered[_ck] * float(10.0 ** (_cdb / 20.0))
                _tr_str = ", ".join(f"{k}:{v:+.2f}dB" for k, v in _cal_trims.items() if abs(v) >= 0.02)
                print(
                    f"  [FaderCalib] Applied wet-anchored mix faders ({time.time() - _t_mixopt0:.2f}s) | {_tr_str}",
                    flush=True,
                )

    # 3B. MANDATORY ZERO-GAP 100% FULL-SONG CONTIGUOUS 24-MODALITY DEEP DIAGNOSTICS + AUTO-REPAIR!
    #     NO silent try/except wrapper, NO single-16s-window skip: audits EVERY contiguous 16s tile from 0.0s to end
    #     across EVERY rendered stem BEFORE premaster assembly & commercial mastering!
    # (audio_diagnostics_pro imported at module level as `adp`)
    deep_diag_reports: dict[str, Any] = {}
    diag_dir = out_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    _drum_tracks_qa = (drum_cfg.get("tracks") or {}) if isinstance(drum_cfg, dict) else {}
    _all_drum_keys_qa = set(_drum_tracks_qa.keys()) | {
        k for k in stems_rendered.keys()
        if any(t in str(k).lower() for t in ("kick", "snare", "clap", "rim", "tom", "_hh", "hihat", "crash", "ride"))
    }
    _drum_gm_map: dict[str, set[int]] = {}
    for _dk_qa in _all_drum_keys_qa:
        _gmf_qa = _drum_piece_gm_pitches(_dk_qa, _all_drum_keys_qa)
        if _gmf_qa is not None:
            _drum_gm_map[_dk_qa] = _gmf_qa
    _meta_midi_by_key: dict[str, Path] = {}
    for _rm in render_meta:
        _mk = _rm.get("key")
        _mp_s = _rm.get("calibrated_midi") or _rm.get("refined_midi") or _rm.get("midi")
        if _mk and _mp_s:
            _mp = Path(_mp_s) if Path(_mp_s).is_absolute() else (handoff / _mp_s)
            if _mp.is_file():
                _meta_midi_by_key[_mk] = _mp
    _track_cfg_by_key: dict[str, dict[str, Any]] = {t["key"]: t for t in refined_tracks_out if isinstance(t, dict) and "key" in t}
    _drum_midi_p = calibrated_midi_map.get("__drums__") or ((handoff / drum_midi_rel) if (drum_cfg and drum_midi_rel) else None)
    _drum_notes_all = adp._parse_midi_notes(_drum_midi_p) if (_drum_midi_p and _drum_midi_p.is_file()) else []

    def _re_render_melodic_track(tcfg_in: dict[str, Any], midi_p_in: Path) -> np.ndarray:
        l_arrs: list[tuple[np.ndarray, float]] = []
        for lyr in tcfg_in.get("layers", []):
            a_l, _ = _render_single_layer(
                lyr, midi_p_in, n_samples, work_dir, cache_dir, use_keyscape,
                recipe.get("cache_prefix", song_slug),
            )
            l_arrs.append((a_l, float(lyr.get("weight", 1.0))))
        dry_b = l_arrs[0][0] if len(l_arrs) == 1 else fx.blend_norm(l_arrs)
        ctx_r = dict(ctx)
        ctx_r["midi_path"] = midi_p_in
        p_out = fx.apply_fx_chain(dry_b, tcfg_in.get("fx", []), ctx=ctx_r, sr=RATE)
        ref_r = tcfg_in.get("ref_wet")
        if ref_r and (handoff / ref_r).exists():
            if tcfg_in.get("apply_stem_match_eq", True):
                ref_eq = fx.load_44k(handoff / ref_r)[:n_samples]
                if len(ref_eq) < n_samples:
                    ref_eq = np.vstack([ref_eq, np.zeros((n_samples - len(ref_eq), 2))])
                p_out = apm.apply_bounded_stem_match_eq(p_out, ref_eq, sr=RATE, max_eq_db=8.5)
            p_out, _ = fx.exact_stem_rms_match(
                p_out, handoff / ref_r, n_samples,
                trim_db=float(tcfg_in.get("trim_db", 0.0)),
                window_s=tcfg_in.get("window_s"),
                sr=RATE,
            )
        return p_out

    # O(1) Memory Scaling for Arbitrary-N Songs:
    # 1. Stream-flush any remaining `stage_snapshots` & `stems/*.wav` one stem at a time (~87 MiB peak,
    #    ZERO 21-stem `soft_limit` list duplication!) and clear CUDA cache FIRST.
    # 2. Downcast any non-float32 stem buffers one-by-one (`pop` -> cast -> assign) so RAM never spikes!
    _stems_flushed_pre_3b = False
    if channel_strip_mode == "ddsp_v2" and (not args.skip_stem_export):
        for old_w in stems_out_dir.glob("*.wav"):
            if old_w.stem not in stems_rendered:
                old_w.unlink(missing_ok=True)
        import dsp_invariants as _dspi_exp
        for _k_w in list(stems_rendered.keys()):
            if only_stems_set and (_k_w not in only_stems_set) and (stems_out_dir / f"{_k_w}.wav").is_file():
                continue
            _arr_w = stems_rendered[_k_w]
            _lim_w = fx.soft_limit(_arr_w, 0.95, 0.99)
            _lim_w = _dspi_exp.enforce_anti_click_guard(_lim_w, sr=RATE, min_fade_ms=0.0).astype(np.float32)
            stems_rendered[_k_w] = _lim_w
            _sf_write_chunked(stems_out_dir / f"{_k_w}.wav", _lim_w, RATE, subtype="PCM_16")
            del _lim_w
        if stage_snapshots:
            dry_vst_dir = out_dir / "stems_dry_vst"
            dry_vst_dir.mkdir(parents=True, exist_ok=True)
            _sf_snap_dir = work_dir / "static_filter_snapshots"
            _sf_snap_dir.mkdir(parents=True, exist_ok=True)
            _sb_prog_dir = out_dir / "study_bundle" / "stems_progression"
            for _k_sn in list(stage_snapshots.keys()):
                _snaps = stage_snapshots.pop(_k_sn)
                if _snaps.get("01_dry_vst") is not None:
                    _sf_write_chunked(dry_vst_dir / f"{_k_sn}.wav", np.clip(_snaps["01_dry_vst"], -0.995, 0.995), RATE, subtype="PCM_24")
                if _snaps.get("02_static_filter_eq") is not None:
                    _sf_c = np.clip(_snaps["02_static_filter_eq"], -0.995, 0.995)
                    _sf_write_chunked(_sf_snap_dir / f"{_k_sn}.wav", _sf_c, RATE, subtype="PCM_24")
                    (_sb_prog_dir / _k_sn).mkdir(parents=True, exist_ok=True)
                    _sf_write_chunked(_sb_prog_dir / _k_sn / "02_static_filter_eq.wav", _sf_c, RATE, subtype="PCM_24")
                    del _sf_c
                if _snaps.get("03_space_reverb_width") is not None:
                    (_sb_prog_dir / _k_sn).mkdir(parents=True, exist_ok=True)
                    _sf_write_chunked(_sb_prog_dir / _k_sn / "03_space_reverb_width.wav", np.clip(_snaps["03_space_reverb_width"], -0.995, 0.995), RATE, subtype="PCM_24")
                _snaps.clear()
        stage_snapshots.clear()
        try:
            import torch as _t_mem0
            if _t_mem0.cuda.is_available():
                _t_mem0.cuda.empty_cache()
        except Exception:
            pass
        import gc as _gc_pre3b
        _gc_pre3b.collect()
        _stems_flushed_pre_3b = True
    for _dict_f32 in (stems_rendered, stems_ref):
        for _k_f32 in list(_dict_f32.keys()):
            _v_f32 = _dict_f32[_k_f32]
            if isinstance(_v_f32, np.ndarray) and _v_f32.dtype != np.float32:
                _dict_f32[_k_f32] = np.ascontiguousarray(_v_f32, dtype=np.float32)
                del _v_f32

    # Build reference WAV path lookup for zero-IPC path-based visual workers (0 bytes pickled audio!)
    _ref_wav_path_by_stem: dict[str, Path] = {}
    for _dk_rp, _dc_rp in ((recipe.get("drums") or {}).get("tracks") or {}).items():
        _rrel_d = _dc_rp.get("ref_wet") or f"stems_wet/{_dk_rp}.wav"
        if (handoff / _rrel_d).is_file():
            _ref_wav_path_by_stem[_dk_rp] = (handoff / _rrel_d).resolve()
    for _tr_rp in recipe.get("tracks", []):
        _tk_rp = str(_tr_rp.get("key") or "")
        _rrel_m = _tr_rp.get("ref_wet") or f"stems_wet/{_tk_rp}.wav"
        if _tk_rp and (handoff / _rrel_m).is_file():
            _ref_wav_path_by_stem[_tk_rp] = (handoff / _rrel_m).resolve()

    print("\n=== STEP 3B: MANDATORY 100% FULL-SONG CONTIGUOUS 24-MODALITY DEEP DIAGNOSTICS (16 GATES + FULL-SONG VISUALS) ===", flush=True)
    song_dur_s = n_samples / float(RATE)
    solo_review_dir = out_dir / "solo_review"
    solo_review_dir.mkdir(parents=True, exist_ok=True)
    # Purge ALL legacy/stale non-canonical PNGs & subdirectories in diagnostics/ (outside explicit `targeted/`)
    # so ZERO 16-second tiled PNGs or old partial forensic subfolders ever linger!
    for _sub_d in list(diag_dir.iterdir()):
        if _sub_d.is_dir() and _sub_d.name.lower() != "targeted":
            shutil.rmtree(_sub_d, ignore_errors=True)
    _allowed_diag_pngs: set[str] = {"master_full_song_4panel.png", "premaster_full_song_4panel.png", "master_03_goniometer_and_bark.png"}
    for _sk_a in stems_rendered.keys():
        if _sk_a in stems_ref and not any(t in _sk_a.lower() for t in ("vocal", "harmon")):
            for _suf_a in (
                "_spectrogram.png",
                "_01_waveform_zoom_and_null.png",
                "_02_cqt_pianoroll_and_flux.png",
                "_03_goniometer_and_bark.png",
                "_04_fx_timelines.png",
            ):
                _allowed_diag_pngs.add(f"{_sk_a}{_suf_a}")
    for _old_png in list(diag_dir.glob("*.png")):
        if _old_png.name not in _allowed_diag_pngs:
            _old_png.unlink(missing_ok=True)
    for _old_try in diag_dir.glob("*_try*"):
        _old_try.unlink(missing_ok=True)

    # Parse optional explicit `--target-window START:END` (ONLY case where a zoomed sub-window PNG is allowed!)
    target_win: tuple[float, float] | None = None
    tw_raw = getattr(args, "target_window", None)
    if tw_raw and ":" in str(tw_raw):
        _p0, _p1 = str(tw_raw).split(":", 1)
        target_win = (max(0.0, float(_p0)), min(song_dur_s, float(_p1)))
        print(f"  [Targeted Zoom Enabled] Will also write explicit targeted visuals for [{target_win[0]:.1f}s - {target_win[1]:.1f}s] -> diagnostics/targeted/", flush=True)

    prev_dd_path = out_dir / "deep_diag_v3.json"
    prev_dd_cache: dict[str, Any] = json.loads(prev_dd_path.read_text(encoding="utf-8")) if (only_stems_set and prev_dd_path.is_file()) else {}
    sk_notes_by_key: dict[str, list[dict[str, Any]] | None] = {}
    _t_3b_start = time.time()
    _ref_mix_mono_3b = orig_mix[:n_samples].mean(axis=1).astype(np.float32)

    # Pre-scan all eligible stems: separate frozen cache hits vs active stems to audit
    _eligible_3b: list[dict[str, Any]] = []
    for sk in sorted(list(stems_rendered.keys())):
        arr = stems_rendered[sk]
        if sk not in stems_ref or any(t in sk.lower() for t in ("vocal", "harmon")):
            continue
        rm = stems_ref[sk][:n_samples].mean(axis=1) if stems_ref[sk].ndim == 2 else stems_ref[sk][:n_samples]
        mm = arr[:n_samples].mean(axis=1) if arr.ndim == 2 else arr[:n_samples]
        if min(len(rm), len(mm)) < 4 * RATE:
            continue
        sk_notes = None
        is_drum_piece = sk in _drum_gm_map
        if is_drum_piece:
            gmf = _drum_gm_map[sk]
            _sk_dcfg = _drum_tracks_qa.get(sk) if isinstance(_drum_tracks_qa, dict) else None
            _sk_dm_p = _resolve_drum_piece_midi_path(
                sk, _sk_dcfg if isinstance(_sk_dcfg, dict) else None, drum_cfg, handoff, calibrated_midi_map,
            )
            _use_own_dm = (
                _sk_dm_p is not None
                and _sk_dm_p.is_file()
                and (_drum_midi_p is None or (not _drum_midi_p.is_file()) or _sk_dm_p.resolve() != _drum_midi_p.resolve())
            )
            if _use_own_dm:
                _own_dn = adp._parse_midi_notes(_sk_dm_p)
                sk_notes = [n for n in _own_dn if int(n["pitch"]) in gmf] or _own_dn
            elif _drum_notes_all:
                sk_notes = [n for n in _drum_notes_all if int(n["pitch"]) in gmf]
        elif sk in _meta_midi_by_key:
            sk_notes = adp._parse_midi_notes(_meta_midi_by_key[sk])
        sk_notes_by_key[sk] = sk_notes
        is_frozen = bool(
            only_stems_set
            and (sk not in only_stems_set)
            and (sk in prev_dd_cache)
            and isinstance(prev_dd_cache[sk], dict)
            and ("tiles" in prev_dd_cache[sk])
        )
        _eligible_3b.append({
            "sk": sk, "arr": arr, "rm": rm, "mm": mm,
            "sk_notes": sk_notes, "is_drum_piece": is_drum_piece, "is_frozen": is_frozen,
        })

    # Fast parallel batch path when offline auto-repair is NOT active (Live Rust mode or --no-refine):
    # Pools ALL 16s tiles across ALL unfrozen stems into ONE shared worker queue (zero inter-stem stragglers!)
    # AND renders ALL full-song visual suites (4 PNGs + 2 diff WAVs per stem) concurrently across all CPU cores!
    _batch_tile_reports: dict[str, list[dict[str, Any]]] = {}
    _batch_dur_by_stem: dict[str, float] = {}
    _batch_fs_outputs: dict[str, dict[str, str]] = {}
    _frozen_needs_fs: dict[str, bool] = {}

    if use_live_rust_bounce or (not do_refine):
        _flat_tile_queue: list[tuple[str, int, tuple[Any, ...]]] = []
        _vis_tasks: list[tuple[Any, ...]] = []
        for item in _eligible_3b:
            sk = item["sk"]
            rm = item["rm"]
            mm = item["mm"]
            sk_notes = item["sk_notes"]
            if item["is_frozen"]:
                needs_fs_png = False
                for _suf in ("_spectrogram.png", "_01_waveform_zoom_and_null.png", "_02_cqt_pianoroll_and_flux.png", "_03_goniometer_and_bark.png"):
                    _fp = diag_dir / f"{sk}{_suf}"
                    if (not _fp.is_file()) or (adp.read_png_text_metadata(_fp).get("is_full_song") != "true"):
                        needs_fs_png = True
                        break
                for _wsuf in ("_RIGHT_EXCESS_ONLY.wav", "_LEFT_MISSING_ONLY.wav"):
                    if not (diag_dir / f"{sk}{_wsuf}").is_file():
                        needs_fs_png = True
                        break
                _frozen_needs_fs[sk] = needs_fs_png
                if needs_fs_png:
                    _rw_v = _ref_wav_path_by_stem.get(sk)
                    _mw_v = stems_out_dir / f"{sk}.wav"
                    if _stems_flushed_pre_3b and _rw_v is not None and _rw_v.is_file() and _mw_v.is_file():
                        _vis_tasks.append((str(_rw_v), str(_mw_v.resolve()), RATE, str(diag_dir), sk, sk_notes, fx_measured_by_stem.get(sk), None, None, n_samples))
                    else:
                        _ref_st_v = stems_ref[sk][:n_samples].astype(np.float32) if stems_ref[sk].ndim == 2 else None
                        _rnd_st_v = item["arr"][:n_samples].astype(np.float32) if item["arr"].ndim == 2 else None
                        _vis_tasks.append((rm.astype(np.float32), mm.astype(np.float32), RATE, str(diag_dir), sk, sk_notes, fx_measured_by_stem.get(sk), _ref_st_v, _rnd_st_v))
            else:
                dur_sk, tasks_sk = adp.prepare_stem_contiguous_tiles(
                    rm, mm, RATE, diag_dir, sk,
                    midi_notes=sk_notes,
                    fx_measured=fx_measured_by_stem.get(sk),
                    ref_mix_mono=_ref_mix_mono_3b,
                    ref_stereo_full=(stems_ref[sk][:n_samples] if stems_ref[sk].ndim == 2 else None),
                    tile_s=16.0,
                )
                _batch_dur_by_stem[sk] = dur_sk
                _batch_tile_reports[sk] = [None] * len(tasks_sk)  # type: ignore[list-item]
                for idx_tk, tk_arg in enumerate(tasks_sk):
                    _flat_tile_queue.append((sk, idx_tk, tk_arg))
                _rw_v = _ref_wav_path_by_stem.get(sk)
                _mw_v = stems_out_dir / f"{sk}.wav"
                if _stems_flushed_pre_3b and _rw_v is not None and _rw_v.is_file() and _mw_v.is_file():
                    _vis_tasks.append((str(_rw_v), str(_mw_v.resolve()), RATE, str(diag_dir), sk, sk_notes, fx_measured_by_stem.get(sk), None, None, n_samples))
                else:
                    _ref_st_v = stems_ref[sk][:n_samples].astype(np.float32) if stems_ref[sk].ndim == 2 else None
                    _rnd_st_v = item["arr"][:n_samples].astype(np.float32) if item["arr"].ndim == 2 else None
                    _vis_tasks.append((rm.astype(np.float32), mm.astype(np.float32), RATE, str(diag_dir), sk, sk_notes, fx_measured_by_stem.get(sk), _ref_st_v, _rnd_st_v))

        # Fast Single-Pass Step 3B Execution:
        # In `ddsp_v2` mode (no whack-a-mole post-hoc solver!), overlap full-song visual suites
        # (capped at <= 3 concurrent workers for RAM safety) with all 16s tile evaluations in ONE
        # shared sliding-window queue on `shared_pool` (LPT scheduling: visuals start first, tiles
        # fill remaining worker slots -> ZERO inter-stage barrier!).
        _t_tiles_0 = time.time()
        _t_vis_s = 0.0
        if channel_strip_mode == "ddsp_v2":
            _max_vis_if = min(3, n_pool_workers)
            _max_tot_if = max(4, n_pool_workers * 2)
            _vis_i = 0
            _q_idx = 0
            _vis_inflight_cnt = 0
            _in_flight_all: dict[Any, tuple[str, Any]] = {}
            while _vis_i < len(_vis_tasks) or _q_idx < len(_flat_tile_queue) or _in_flight_all:
                while _vis_i < len(_vis_tasks) and _vis_inflight_cnt < _max_vis_if and len(_in_flight_all) < _max_tot_if:
                    _fut_v = shared_pool.submit(adp._render_full_song_visual_suite_worker, _vis_tasks[_vis_i])
                    _in_flight_all[_fut_v] = ("vis", _vis_i)
                    _vis_i += 1
                    _vis_inflight_cnt += 1
                while _q_idx < len(_flat_tile_queue) and len(_in_flight_all) < _max_tot_if:
                    _sk_q, _ti_q, _arg_q = _flat_tile_queue[_q_idx]
                    _q_idx += 1
                    _in_flight_all[shared_pool.submit(adp._run_contiguous_tile_worker, _arg_q)] = ("tile", (_sk_q, _ti_q))
                if _in_flight_all:
                    _done_set, _ = wait(list(_in_flight_all.keys()), return_when=FIRST_COMPLETED)
                    for _df in _done_set:
                        _kind_d, _meta_d = _in_flight_all.pop(_df)
                        if _kind_d == "vis":
                            _vis_inflight_cnt -= 1
                            _sk_v, _outs_v = _df.result()
                            _batch_fs_outputs[_sk_v] = _outs_v
                        else:
                            _sk_d, _ti_d = _meta_d
                            _batch_tile_reports[_sk_d][_ti_d] = _df.result()
            _t_tiles_s = time.time() - _t_tiles_0
            print(
                f"  [Timing] Step 3B single-pass overlapped batch: {len(_flat_tile_queue)} tiles + "
                f"{len(_vis_tasks)} full-song visual suites in {_t_tiles_s:.1f}s (total {time.time() - _t_3b_start:.1f}s)",
                flush=True,
            )
            # Track 4: Always run 6-Class Causal Fault Attribution + <=50ms Competing-Note Verifier
            # + repeat-render/velocity identifiability reporting in ddsp_v2 mode too!
            if _batch_tile_reports:
                try:
                    import fault_attribution as _fa_v2
                    _drum_keys_v2 = set(((recipe.get("drums") or {}).get("tracks") or {}).keys())
                    _midi_notes_v2: dict[str, list[tuple[float, float, int, int]]] = {}
                    for _it_v2 in _eligible_3b:
                        _sk_v2 = _it_v2.get("sk")
                        if not _sk_v2 or _sk_v2 in _drum_keys_v2:
                            continue
                        _parsed_v2: list[tuple[float, float, int, int]] = []
                        for _nev in (_it_v2.get("sk_notes") or []):
                            if hasattr(_nev, "start"):
                                _parsed_v2.append((float(_nev.start), float(_nev.end), int(_nev.pitch), int(getattr(_nev, "velocity", 90))))
                            elif isinstance(_nev, (list, tuple)) and len(_nev) >= 3:
                                _parsed_v2.append((float(_nev[0]), float(_nev[1]), int(_nev[2]), int(_nev[3]) if len(_nev) > 3 else 90))
                        if _parsed_v2:
                            _midi_notes_v2[_sk_v2] = _parsed_v2
                    _mem_v2 = handoff / "instrument_memory.json"
                    _fa_rep_v2 = _fa_v2.run_song_fault_attribution(
                        out_dir=diag_dir.parent,
                        stems_rendered=stems_rendered,
                        stems_ref=stems_ref,
                        stage_snapshots=stage_snapshots,
                        batch_tile_reports=_batch_tile_reports,
                        midi_notes_by_track=_midi_notes_v2,
                        instrument_memory_path=_mem_v2 if _mem_v2.is_file() else None,
                        recipe=recipe,
                        sr=RATE,
                    )
                    for _sk_fa, _info_fa in (_fa_rep_v2.get("stems") or {}).items():
                        if int(_info_fa.get("failing_tiles", 0)) > 0:
                            print(
                                f"  [FaultAttr] {_sk_fa:26s} | primary={_info_fa['primary_fault']} ({_info_fa['primary_confidence']:.2f}) "
                                f"| PathB={_info_fa['identifiability']['path_b_functional']} "
                                f"| PathA={_info_fa['identifiability']['path_a_forensic']}",
                                flush=True,
                            )
                except Exception as _fa_v2_exc:
                    print(f"  [FaultAttr] Warning (ddsp_v2): {_fa_v2_exc}", flush=True)
        else:
            # Legacy non-ddsp_v2 sequential path (tiles -> optional solver -> visuals)
            _max_in_flight = max(4, n_pool_workers * 2)
            _q_idx = 0
            _in_flight: dict[Any, tuple[str, int]] = {}
            while _q_idx < len(_flat_tile_queue) or _in_flight:
                while _q_idx < len(_flat_tile_queue) and len(_in_flight) < _max_in_flight:
                    _sk_q, _ti_q, _arg_q = _flat_tile_queue[_q_idx]
                    _q_idx += 1
                    _in_flight[shared_pool.submit(adp._run_contiguous_tile_worker, _arg_q)] = (_sk_q, _ti_q)
                if _in_flight:
                    _done_set, _ = wait(list(_in_flight.keys()), return_when=FIRST_COMPLETED)
                    for _df in _done_set:
                        _sk_d, _ti_d = _in_flight.pop(_df)
                        _batch_tile_reports[_sk_d][_ti_d] = _df.result()
            _t_tiles_s = time.time() - _t_tiles_0

            if do_refine and _batch_tile_reports:
                try:
                    import closed_loop_stem_solver as _clss
                    _solver_rep = _clss.solve_failing_stems_in_ram(
                        recipe=recipe,
                        stems_rendered=stems_rendered,
                        stems_ref=stems_ref,
                        stage_snapshots=stage_snapshots,
                        fx_budget_by_stem=fx_budget_by_stem,
                        batch_tile_reports=_batch_tile_reports,
                        batch_dur_by_stem=_batch_dur_by_stem,
                        eligible_items=_eligible_3b,
                        handoff=handoff,
                        diag_dir=diag_dir,
                        fx_measured_by_stem=fx_measured_by_stem,
                        ref_mix_mono=_ref_mix_mono_3b,
                        drum_midi_rel=drum_midi_rel,
                        n_samples=n_samples,
                        executor=shared_pool,
                    )
                    _repaired_keys = {k for k, v in _solver_rep.items() if v.get("committed")}
                    if _repaired_keys:
                        _item_map_r = {it["sk"]: it for it in _eligible_3b}
                        _vis_tasks = [
                            (
                                _item_map_r[vt[4]]["rm"].astype(np.float32),
                                _item_map_r[vt[4]]["mm"].astype(np.float32),
                                vt[2], vt[3], vt[4], vt[5], vt[6],
                                stems_ref[vt[4]][:n_samples].astype(np.float32) if stems_ref[vt[4]].ndim == 2 else None,
                                stems_rendered[vt[4]][:n_samples].astype(np.float32) if stems_rendered[vt[4]].ndim == 2 else None,
                            )
                            if vt[4] in _repaired_keys else vt
                            for vt in _vis_tasks
                        ]
                except Exception as _clss_exc:
                    print(f"  [Solver] WARN closed-loop solver skipped: {_clss_exc}", flush=True)

            _t_vis_0 = time.time()
            if _vis_tasks:
                _vis_if: set[Any] = set()
                _vis_i = 0
                _max_vis_if = min(3, n_pool_workers)
                while _vis_i < len(_vis_tasks) or _vis_if:
                    while _vis_i < len(_vis_tasks) and len(_vis_if) < _max_vis_if:
                        _vis_if.add(shared_pool.submit(adp._render_full_song_visual_suite_worker, _vis_tasks[_vis_i]))
                        _vis_i += 1
                    if _vis_if:
                        _done_v, _vis_if = wait(_vis_if, return_when=FIRST_COMPLETED)
                        for _vf in _done_v:
                            _sk_v, _outs_v = _vf.result()
                            _batch_fs_outputs[_sk_v] = _outs_v
            _t_vis_s = time.time() - _t_vis_0
            print(
                f"  [Timing] Step 3B parallel batch: {len(_flat_tile_queue)} tiles in {_t_tiles_s:.1f}s + "
                f"{len(_vis_tasks)} full-song visual suites in {_t_vis_s:.1f}s (total {time.time() - _t_3b_start:.1f}s)",
                flush=True,
            )

    for item in _eligible_3b:
        sk = item["sk"]
        arr = item["arr"]
        rm = item["rm"]
        mm = item["mm"]
        sk_notes = item["sk_notes"]
        is_drum_piece = item["is_drum_piece"]

        if item["is_frozen"]:
            rep_d = prev_dd_cache[sk]
            needs_fs_png = _frozen_needs_fs.get(sk, False)
            if not (use_live_rust_bounce or (not do_refine)):
                for _suf in ("_spectrogram.png", "_01_waveform_zoom_and_null.png", "_02_cqt_pianoroll_and_flux.png", "_03_goniometer_and_bark.png"):
                    _fp = diag_dir / f"{sk}{_suf}"
                    if (not _fp.is_file()) or (adp.read_png_text_metadata(_fp).get("is_full_song") != "true"):
                        needs_fs_png = True
                        break
                for _wsuf in ("_RIGHT_EXCESS_ONLY.wav", "_LEFT_MISSING_ONLY.wav"):
                    if not (diag_dir / f"{sk}{_wsuf}").is_file():
                        needs_fs_png = True
                        break
                if needs_fs_png:
                    _ref_st_f = stems_ref[sk][:n_samples] if stems_ref[sk].ndim == 2 else None
                    _rnd_st_f = arr[:n_samples] if arr.ndim == 2 else None
                    _batch_fs_outputs[sk] = adp.render_full_song_visual_suite(rm, mm, RATE, diag_dir, sk, midi_notes=sk_notes, fx_measured=fx_measured_by_stem.get(sk), ref_stereo=_ref_st_f, rend_stereo=_rnd_st_f)
            if needs_fs_png and sk in _batch_fs_outputs:
                rep_d["full_song_outputs"] = _batch_fs_outputs[sk]
                rep_d["visual_span_s"] = round(song_dur_s, 2)
            deep_diag_reports[sk] = rep_d
            print(f"  [FROZ] {sk:26s} | Cov={rep_d.get('coverage_pct',100.0):.1f}% Windows={rep_d.get('passed_tiles',0)}/{rep_d.get('active_tiles',0)} PASS (frozen prior audit{' + upgraded full-song visuals' if needs_fs_png else ''})", flush=True)
            continue

        if sk in _batch_tile_reports:
            rep_d = adp.finalize_stem_contiguous_summary(
                sk, _batch_dur_by_stem[sk], 16.0, diag_dir,
                _batch_tile_reports[sk], _batch_fs_outputs.get(sk, {}),
            )
        else:
            # 100% CONTIGUOUS FULL-SONG AUDIT (offline path using shared_pool — zero cold process spawns!)
            rep_d = adp.audit_stem_full_song_contiguous(
                rm, mm, RATE, diag_dir, sk,
                midi_notes=sk_notes,
                fx_measured=fx_measured_by_stem.get(sk),
                ref_mix_mono=_ref_mix_mono_3b,
                tile_s=16.0, executor=shared_pool,
            )

        # Closed-Loop Auto-Repair targeted on the worst failing tile (offline path; live Rust uses recipe post_fx)
        repair_notes: list[str] = []
        if do_refine and (not use_live_rust_bounce) and rep_d.get("failed_tiles", 0) > 0:
            causes = set(rep_d.get("root_cause_types") or [])
            cur_fails = int(rep_d["total_hard_fails"])
            wt = rep_d.get("worst_tile") or {}
            t0_w = float(wt.get("t0_s", 0.0))
            t1_w = float(wt.get("t1_s", min(16.0, len(rm) / float(RATE))))
            wi0, wi1 = int(round(t0_w * RATE)), min(min(len(rm), len(mm)), int(round(t1_w * RATE)))
            Ls_w = rm[wi0:wi1]
            cur_env_r = float((rep_d.get("modality_12_19_null_and_decay") or {}).get("env_corr_20ms", 0.0))

            if is_drum_piece and "TRANSIENT_CREST_ERROR" in causes and sk_notes:
                _g_c, ceil_c, cand_arr = dmp.solve_hit_window_gain_and_crest(arr, stems_ref[sk], sk_notes, sr=RATE)
                cand_mm = cand_arr[:n_samples].mean(axis=1) if cand_arr.ndim == 2 else cand_arr[:n_samples]
                rep_try = adp.audit_stem_full_song_contiguous(rm, cand_mm, RATE, diag_dir, f"{sk}_try", midi_notes=sk_notes, tile_s=16.0, executor=shared_pool, skip_visuals=True)
                if rep_try["total_hard_fails"] < cur_fails or (
                    rep_try["total_hard_fails"] == cur_fails and float((rep_try.get("modality_12_19_null_and_decay") or {}).get("env_corr_20ms", 0.0)) > cur_env_r + 0.01
                ):
                    stems_rendered[sk] = cand_arr
                    arr = cand_arr
                    mm = cand_mm
                    rep_d = adp.audit_stem_full_song_contiguous(rm, mm, RATE, diag_dir, sk, midi_notes=sk_notes, tile_s=16.0, executor=shared_pool)
                    if isinstance(drum_cfg, dict) and isinstance(drum_cfg.get("tracks"), dict) and sk in drum_cfg["tracks"]:
                        drum_cfg["tracks"][sk]["crest_match"] = True
                        drum_cfg["tracks"][sk]["clip_ceil"] = round(ceil_c, 5)
                    repair_notes.append(f"crest_clip({ceil_c:.4f})")

            elif (not is_drum_piece) and sk in _track_cfg_by_key:
                tcfg_k = _track_cfg_by_key[sk]
                is_bass_k = "bass" in sk.lower()
                cur_mid_p = _meta_midi_by_key.get(sk) or (handoff / tcfg_k["midi"])
                repaired_mid_p = cur_mid_p
                midi_changed = False

                if (not is_bass_k) and (causes & {"MIDI_TIMING_ERROR", "MIDI_NOTE_ERROR"}):
                    wet_p = handoff / (tcfg_k.get("ref_wet") or f"stems_wet/{sk}.wav")
                    if wet_p.is_file():
                        out_m = out_dir / "midi_refined" / f"{sk}_pro_repaired.mid"
                        out_m.parent.mkdir(parents=True, exist_ok=True)
                        amp.refine_polyphonic_midi_pro(handoff / tcfg_k["midi"], wet_p, out_m)
                        repaired_mid_p = out_m
                        midi_changed = True

                cand_tcfg = copy.deepcopy(tcfg_k)
                env_changed = False
                if (causes & {"SYNTH_ENVELOPE_TIMING_ERROR", "SYNTH_ENVELOPE_ERROR"}) and cand_tcfg.get("layers"):
                    if str(cand_tcfg["layers"][0].get("engine", "")).lower() == "surge":
                        new_lyr, sw_info = rg.refine_surge_attack_and_shape_offline(
                            cand_tcfg["layers"][0], repaired_mid_p, stems_ref[sk],
                            work_dir, cache_dir, use_keyscape, list(cand_tcfg.get("fx", [])), ctx,
                        )
                        cand_tcfg["layers"][0] = new_lyr
                        env_changed = True
                        repair_notes.append(f"atk={sw_info.get('attack')}/sh={sw_info.get('attack_shape')}")

                if midi_changed or env_changed:
                    cand_arr = _re_render_melodic_track(cand_tcfg, repaired_mid_p)
                    cand_mm = cand_arr[:n_samples].mean(axis=1) if cand_arr.ndim == 2 else cand_arr[:n_samples]
                    cand_notes = adp._parse_midi_notes(repaired_mid_p)
                    rep_try = adp.audit_stem_full_song_contiguous(rm, cand_mm, RATE, diag_dir, f"{sk}_try", midi_notes=cand_notes, tile_s=16.0, executor=shared_pool, skip_visuals=True)
                    if rep_try["total_hard_fails"] < cur_fails or (
                        rep_try["total_hard_fails"] == cur_fails and float((rep_try.get("modality_12_19_null_and_decay") or {}).get("env_corr_20ms", 0.0)) > cur_env_r + 0.015
                    ):
                        stems_rendered[sk] = cand_arr
                        arr = cand_arr
                        mm = cand_mm
                        sk_notes = cand_notes
                        rep_d = adp.audit_stem_full_song_contiguous(rm, mm, RATE, diag_dir, sk, midi_notes=sk_notes, tile_s=16.0, executor=shared_pool)
                        _track_cfg_by_key[sk].update(cand_tcfg)
                        if midi_changed:
                            _track_cfg_by_key[sk]["refined_midi"] = str(repaired_mid_p)
                            _meta_midi_by_key[sk] = repaired_mid_p
                            repair_notes.insert(0, "poly_pro_midi")
                    else:
                        repair_notes = []
                for _old_try in diag_dir.glob(f"{sk}_try*"):
                    _old_try.unlink(missing_ok=True)

        # Optional explicit `--target-window START:END` targeted zoom visuals (stored ONLY in diagnostics/targeted/)
        if target_win is not None:
            tw0, tw1 = target_win
            ia_t, ib_t = int(round(tw0 * RATE)), min(min(len(rm), len(mm)), int(round(tw1 * RATE)))
            if ib_t - ia_t > RATE:
                targ_dir = diag_dir / "targeted"
                targ_dir.mkdir(parents=True, exist_ok=True)
                t_pref = f"{sk}_t{int(round(tw0)):03d}_{int(round(tw1)):03d}s"
                ma.render_split_ear_spectrogram(
                    rm[ia_t:ib_t], mm[ia_t:ib_t], RATE,
                    targ_dir / f"{t_pref}_spectrogram.png",
                    title=f"TARGETED ZOOM {sk} ({tw0:.1f}-{tw1:.1f}s) | Left=Wet vs Right=Rendered",
                    t_offset=tw0, midi_notes=sk_notes, song_duration_s=song_dur_s,
                )
                adp.render_deep_diagnostic_suite(
                    rm[ia_t:ib_t], mm[ia_t:ib_t], RATE, targ_dir, t_pref,
                    t_offset=tw0, midi_notes=sk_notes, render_plots=True, write_excess_wav=True, song_duration_s=song_dur_s,
                )

        # Remove stale 16-second worst-tile clip files; full-song & musical-section listening WAVs are written below
        wt_f = rep_d.get("worst_tile") or {}
        t0_f = float(wt_f.get("t0_s", 0.0))
        t1_f = float(wt_f.get("t1_s", min(16.0, len(rm) / float(RATE))))
        for _old_16 in (solo_review_dir / f"{sk}_solo.wav", solo_review_dir / f"{sk}_split_ear.wav"):
            _old_16.unlink(missing_ok=True)

        deep_diag_reports[sk] = rep_d
        rc_tags = rep_d.get("root_cause_types") or []
        tf_w = rep_d.get("timbre_flatness") or {}
        tf_str = f" | WorstTile=[{t0_f:.0f}-{t1_f:.0f}s] RmsD={tf_w.get('rms_delta_db', 0):+.1f}dB Flat={tf_w.get('flatness_ratio', 1.0):.2f}x" if tf_w.get("available") else ""
        rep_tag = f" [AUTO-REPAIRED: {','.join(repair_notes)}]" if repair_notes else ""
        print(
            f"  [{rep_d['overall']:4s}] {sk:26s} | Cov={rep_d['coverage_pct']:.1f}% Tiles={rep_d['passed_tiles']}/{rep_d['active_tiles']} PASS "
            f"(FailTiles={rep_d['failed_tiles']}, HardFails={rep_d['total_hard_fails']}){tf_str}"
            f"{rep_tag}{' | CAUSES=' + ','.join(rc_tags) if rc_tags else ''}",
            flush=True,
        )
    (out_dir / "deep_diag_v3.json").write_text(json.dumps(deep_diag_reports, indent=2), encoding="utf-8")

    # 3C. Automatic Persistent Song Recipe Export (`songs/recipes/<song_slug>.json`, Gap #5!)
    #     Enables instant live Rust VST3/SFZ playback in Stem Desk for any brand-new song without clobbering
    #     existing hand-tuned recipes unless `--save-recipe` is explicitly requested!
    def _derive_live_post_fx(tcfg_in: dict[str, Any]) -> dict[str, Any]:
        if isinstance(tcfg_in.get("post_fx"), dict) and tcfg_in["post_fx"]:
            return dict(tcfg_in["post_fx"])
        pfx: dict[str, Any] = {"hpf_hz": 30.0, "lpf_hz": 18000.0, "room_wet": 0.0, "room_rt60_s": 0.9, "mono_out": float(tcfg_in.get("width", 0.4)) <= 0.01}
        for step in (tcfg_in.get("fx") or []):
            op = step.get("op")
            if op == "to_mono":
                pfx["mono_out"] = True
            elif op == "filt_band":
                if step.get("hpf"):
                    pfx["hpf_hz"] = float(step["hpf"])
                if step.get("lpf"):
                    pfx["lpf_hz"] = float(step["lpf"])
            elif op == "hall_reverb":
                pfx["room_wet"] = round(float(step.get("wet", 0.0)), 3)
                pfx["room_rt60_s"] = round(float(step.get("rt60_s", 0.9)), 2)
            elif op == "chorus_fx":
                pfx["chorus_mix"] = round(float(step.get("mix", 0.0)), 3)
        return pfx

    if do_refine and gauntlet_reports:
        (out_dir / "gauntlet_report.json").write_text(json.dumps(gauntlet_reports, indent=2), encoding="utf-8")
        refined_recipe = dict(recipe)
        refined_recipe["handoff_dir"] = str(handoff)
        if effective_target_lufs_val != "auto":
            refined_recipe["target_lufs"] = float(effective_target_lufs_val)
        refined_recipe["tracks"] = refined_tracks_out
        if drum_cfg:
            refined_recipe["drums"] = drum_cfg
        (out_dir / "refined_recipe.json").write_text(json.dumps(refined_recipe, indent=2), encoding="utf-8")
        print(f"Saved Closed-Loop Gauntlet Report -> {out_dir / 'gauntlet_report.json'}", flush=True)

    persistent_recipe_path = REPO / "songs" / "recipes" / f"{song_slug}.json"
    _existing_has_init = False
    if persistent_recipe_path.is_file():
        try:
            _ex_rec = json.loads(persistent_recipe_path.read_text(encoding="utf-8"))
            _existing_has_init = any(
                str((ly or {}).get("patch", "")).strip().upper() == "__INIT__"
                for _tr_ex in (_ex_rec.get("tracks") or [])
                for ly in (_tr_ex.get("layers") or [])
            )
        except Exception:
            _existing_has_init = False
    _resolved_is_clean = bool(refined_tracks_out) and not any(
        str((ly or {}).get("patch", "")).strip().upper() == "__INIT__" and not (ly or {}).get("param_overrides")
        for _tr_r in refined_tracks_out
        for ly in (_tr_r.get("layers") or [])
    )
    should_export_recipe = (
        bool(getattr(args, "save_recipe", False))
        or (not args.recipe and not persistent_recipe_path.exists())
        or (_existing_has_init and _resolved_is_clean)
    )
    if should_export_recipe:
        export_tracks: list[dict[str, Any]] = []
        bed_set = set(recipe.get("bed_bus_stems", []))
        for tr_e in refined_tracks_out:
            t_copy = copy.deepcopy(tr_e)
            t_copy["in_bed_bus"] = tr_e.get("key") in bed_set
            t_copy["post_fx"] = _derive_live_post_fx(tr_e)
            # If Stage A / Auto-Repair produced a verified refined MIDI, persist it into handoff/midi/tracks/
            # (backing up the original .orig.bak once!) so Rust host & DAW load the clean MIDI automatically!
            rmid = tr_e.get("refined_midi")
            if rmid and Path(rmid).is_file() and tr_e.get("midi"):
                dst_m = handoff / tr_e["midi"]
                bak_m = dst_m.with_suffix(dst_m.suffix + ".orig.bak")
                if dst_m.is_file() and not bak_m.exists():
                    shutil.copy2(dst_m, bak_m)
                shutil.copy2(rmid, dst_m)
            export_tracks.append(t_copy)
        live_recipe_obj: dict[str, Any] = {
            "song_slug": song_slug,
            "title": recipe.get("title", f"{song_slug} (Auto-Calibrated V9 Live Recipe)"),
            "handoff_dir": str(handoff),
            "channel_strip_mode": str(recipe.get("channel_strip_mode", "ddsp_v2")),
            "auto_invert_fx": bool(recipe.get("auto_invert_fx", True)),
            "auto_calibrate_midi_vel": bool(recipe.get("auto_calibrate_midi_vel", False)),
            "target_lufs": (float(effective_target_lufs_val) if effective_target_lufs_val != "auto" else "auto"),
            "drums": drum_cfg or {},
            "tracks": export_tracks,
            "audio_passthrough": recipe.get("audio_passthrough", []),
            "bed_bus_stems": recipe.get("bed_bus_stems", []),
            "anti_soupiness": anti_soup_cfg,
        }
        persistent_recipe_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_rec = persistent_recipe_path.with_suffix(".json.tmp")
        tmp_rec.write_text(json.dumps(live_recipe_obj, indent=2) + "\n", encoding="utf-8")
        tmp_rec.replace(persistent_recipe_path)
        print(f"Exported live Stem Desk / Rust VST3 recipe -> {persistent_recipe_path}", flush=True)

    # 3. Export all individual rendered stems (16-bit WAV) for Web Stem Desk & Category 8/9 audit
    #    PLUS raw dry VST3/SFZ bounces (`stems_dry_vst/`, 24-bit WAV) for hand-reproducible DAW study!
    if (not args.skip_stem_export) and (not _stems_flushed_pre_3b):
        for old_w in stems_out_dir.glob("*.wav"):
            if old_w.stem not in stems_rendered:
                old_w.unlink(missing_ok=True)
        for _k_w1, _arr_w1 in stems_rendered.items():
            if only_stems_set and (_k_w1 not in only_stems_set) and (stems_out_dir / f"{_k_w1}.wav").is_file():
                continue
            _lim_w1 = fx.soft_limit(_arr_w1, 0.95, 0.99).astype(np.float32)
            _sf_write_chunked(stems_out_dir / f"{_k_w1}.wav", _lim_w1, RATE, subtype="PCM_16")
            del _lim_w1
        if stage_snapshots:
            dry_vst_dir = out_dir / "stems_dry_vst"
            dry_vst_dir.mkdir(parents=True, exist_ok=True)
            _sf_snap_dir = work_dir / "static_filter_snapshots"
            _sf_snap_dir.mkdir(parents=True, exist_ok=True)
            _sb_prog_dir = out_dir / "study_bundle" / "stems_progression"
            for _k_sn1 in list(stage_snapshots.keys()):
                _snaps1 = stage_snapshots.pop(_k_sn1)
                if _snaps1.get("01_dry_vst") is not None:
                    _sf_write_chunked(dry_vst_dir / f"{_k_sn1}.wav", np.clip(_snaps1["01_dry_vst"], -0.995, 0.995), RATE, subtype="PCM_24")
                if _snaps1.get("02_static_filter_eq") is not None:
                    _sf_c1 = np.clip(_snaps1["02_static_filter_eq"], -0.995, 0.995)
                    _sf_write_chunked(_sf_snap_dir / f"{_k_sn1}.wav", _sf_c1, RATE, subtype="PCM_24")
                    (_sb_prog_dir / _k_sn1).mkdir(parents=True, exist_ok=True)
                    _sf_write_chunked(_sb_prog_dir / _k_sn1 / "02_static_filter_eq.wav", _sf_c1, RATE, subtype="PCM_24")
                    del _sf_c1
                if _snaps1.get("03_space_reverb_width") is not None:
                    (_sb_prog_dir / _k_sn1).mkdir(parents=True, exist_ok=True)
                    _sf_write_chunked(_sb_prog_dir / _k_sn1 / "03_space_reverb_width.wav", np.clip(_snaps1["03_space_reverb_width"], -0.995, 0.995), RATE, subtype="PCM_24")
                _snaps1.clear()
        stage_snapshots.clear()
        try:
            import torch as _t_mem
            if _t_mem.cuda.is_available():
                _t_mem.cuda.empty_cache()
        except Exception:
            pass
        import gc as _gc_snap
        _gc_snap.collect()

    # 4. Assemble Stereo Mix via Reference-Delta Safe Drum Bus + Anti-Soupiness Bed Bus (ZERO double reverb or stereo squash!)
    bed_keys = set(recipe.get("bed_bus_stems", []))
    _drum_tr_map = (recipe.get("drums") or {}).get("tracks") or {}
    drum_keys = {"01_kick", "02_snare", "03_toms", "03_hh", "04_hh", "05_crash", "05_ride"} | set(_drum_tr_map.keys())
    width_map = {m["key"]: float(m.get("width", 1.0)) for m in render_meta}
    # Identify stems that already ran reference true-stereo panning/width lock so mixdown NEVER re-squashes them!
    _width_matched_keys: set[str] = set()
    for _dk_w, _dc_w in _drum_tr_map.items():
        if (not _dc_w.get("mono_out")) and (_dc_w.get("width_match_ref", True) is not False):
            _width_matched_keys.add(_dk_w)
    for _tr_w in recipe.get("tracks", []):
        _pfx_w = _tr_w.get("post_fx") or {}
        if (not _pfx_w.get("mono_out")) and (_pfx_w.get("width_match_ref", True) is not False):
            _width_matched_keys.add(str(_tr_w["key"]))
    bed_raw = np.zeros((n_samples, 2), dtype=np.float64)
    drum_raw = np.zeros((n_samples, 2), dtype=np.float64)
    core_stereo = np.zeros((n_samples, 2), dtype=np.float64)
    passthru_keys = set(passthrough_audio.keys())

    for k, arr in stems_rendered.items():
        if k in passthru_keys:
            continue
        w = width_map.get(k, 1.0)
        # Stage 4B-2 Arm 3: Reference-driven True-Stereo Mixdown Preservation.
        # Prevents stale `mono_out=True` / `width=0.0` recipe flags from squashing already width-matched
        # true-stereo drums/pads (`ref_side_pct >= 2.0% & arr_side_pct >= 1.0%`), while enforcing strict
        # `0.000%` Side on mono controls (`ref_side_pct < 0.25%`)!
        _arr_s_chk = np.asarray(arr, dtype=np.float32)
        _arr_side_pct = 0.0
        if _arr_s_chk.ndim == 2 and _arr_s_chk.shape[1] >= 2:
            _am_c = 0.5 * (_arr_s_chk[::8, 0] + _arr_s_chk[::8, 1])
            _as_c = 0.5 * (_arr_s_chk[::8, 0] - _arr_s_chk[::8, 1])
            _ea_m = float(np.mean(_am_c.astype(np.float64) ** 2))
            _ea_s = float(np.mean(_as_c.astype(np.float64) ** 2))
            _arr_side_pct = 100.0 * _ea_s / max(_ea_m + _ea_s, 1e-18)
        _ref_src_k = stems_ref.get(k) if isinstance(stems_ref, dict) else None
        if _ref_src_k is None:
            _ref_src_k = orig_mix
        _ref_s_chk = np.asarray(_ref_src_k[:n_samples], dtype=np.float32)
        _ref_side_pct = 0.0
        if _ref_s_chk.ndim == 2 and _ref_s_chk.shape[1] >= 2:
            _rm_c = 0.5 * (_ref_s_chk[::8, 0] + _ref_s_chk[::8, 1])
            _rs_c = 0.5 * (_ref_s_chk[::8, 0] - _ref_s_chk[::8, 1])
            _er_m = float(np.mean(_rm_c.astype(np.float64) ** 2))
            _er_s = float(np.mean(_rs_c.astype(np.float64) ** 2))
            _ref_side_pct = 100.0 * _er_s / max(_er_m + _er_s, 1e-18)

        if _ref_side_pct < 0.25:
            shaped = fx.to_mono(arr)
        elif (_arr_side_pct >= 1.0 and _ref_side_pct >= 2.0) or (k in _width_matched_keys and w > 0.01):
            # Preserve exact true-stereo L/R panning & diffuse width locked by `match_stereo_width_to_ref` & Stage 5!
            shaped = arr
        else:
            shaped = fx.to_mono(arr) if w <= 0.01 else (arr if abs(w - 1.0) <= 1e-3 else fx.set_stereo_width(arr, w))
        if k in bed_keys:
            bed_raw += shaped
        elif k in drum_keys:
            drum_raw += shaped
        else:
            core_stereo += shaped

    # Reference-Delta Safe Drum Bus: skip redundant punch_comp / tape_glue when individual drums are already
    # wet-locked via `ddsp_v2` / `per_hit_transient_match` / `swell_pedal_follow`!
    _is_ddsp_v2 = (channel_strip_mode == "ddsp_v2")
    _drums_wet_locked = _is_ddsp_v2 or (
        bool(_drum_tr_map) and all(
            bool(dc.get("per_hit_transient_match") or dc.get("swell_pedal_follow"))
            for dc in _drum_tr_map.values()
        )
    )
    _use_drum_bus_glue = bool(recipe.get("drum_bus_glue", not _drums_wet_locked))
    drum_rms_in = float(np.sqrt(np.mean(drum_raw ** 2)))
    if drum_rms_in > 1e-6:
        drum_glued = drum_raw.copy()
        if _use_drum_bus_glue:
            drum_glued = fx.punch_comp(drum_glued, thresh_pct=76.0, ratio=1.85, atk_ms=16.0, rel_ms=78.0, max_gr_db=3.0, sr=RATE)
            drum_glued = fx.analog_tape_glue(drum_glued, drive=1.14, mix=0.20)
        db_rev_wet = float(recipe.get("drum_bus_reverb_wet", 0.0 if _drums_wet_locked else 0.055))
        if db_rev_wet > 1e-4:
            drum_glued = fx.hall_reverb(drum_glued, rt60_s=0.72, wet=db_rev_wet, predelay_ms=11.0, hpf=300.0, lpf=4800.0, seed=19, sr=RATE)
        if _use_drum_bus_glue or db_rev_wet > 1e-4:
            drum_rms_out = float(np.sqrt(np.mean(drum_glued ** 2)))
            if drum_rms_out > 1e-8:
                drum_glued = drum_glued * (drum_rms_in / drum_rms_out)
        core_stereo += drum_glued

    # Reference-Delta Safe Bed Bus: skip double-compression / double-ducking when harmonic bed stems are already wet-locked!
    _bed_tr_cfgs = [tr for tr in recipe.get("tracks", []) if str(tr.get("key")) in bed_keys]
    _bed_wet_locked = _is_ddsp_v2 or (
        bool(_bed_tr_cfgs) and all(
            bool((tr.get("post_fx") or {}).get("swell_pedal_follow") or (tr.get("post_fx") or {}).get("multiband_dyn_eq"))
            for tr in _bed_tr_cfgs
        )
    )
    _use_bed_bus_glue = bool(anti_soup_cfg.get("bed_bus_glue", not _bed_wet_locked))
    bed_glued = fx.anti_soup_bed_bus(
        bed_raw,
        lead_vox=lead_vox,
        vocal_duck_db=float(anti_soup_cfg.get("bed_bus_vocal_duck_db", 0.0 if _bed_wet_locked else 1.8)),
        mud_carve_db=float(anti_soup_cfg.get("bed_bus_mud_carve_db", 0.0 if _bed_wet_locked else -1.6)),
        hpf_hz=float(anti_soup_cfg.get("bed_bus_hpf_hz", 70.0 if _bed_wet_locked else 135.0)),
        sr=RATE,
        glue_enabled=_use_bed_bus_glue,
    )

    vox_and_fx = np.zeros((n_samples, 2), dtype=np.float64)
    for ap in recipe.get("audio_passthrough", []):
        k = ap["key"]
        if k not in passthrough_audio:
            continue
        arr = passthrough_audio[k]
        _ap_m = 0.5 * (arr[:, 0] + arr[:, 1])
        _ap_s = 0.5 * (arr[:, 0] - arr[:, 1])
        _ap_side_pct = 100.0 * float(np.sum(_ap_s ** 2) / (np.sum(_ap_m ** 2) + np.sum(_ap_s ** 2) + 1e-18))
        if ap.get("is_lead_vocal"):
            vox_and_fx += fx.to_mono(arr) if (bool(ap.get("force_mono", False)) or _ap_side_pct < 0.5) else arr
        elif ap.get("is_backing_vocal"):
            if _strict_mono_ref_passthrough:
                vox_and_fx += fx.to_mono(arr)
            else:
                _def_cmix = 0.0 if _ap_side_pct >= 2.5 else 0.12
                _cmix = float(ap.get("chorus_mix", _def_cmix))
                vox_and_fx += fx.chorus_fx(arr, mix=_cmix, rate_hz=0.4, depth_ms=1.1, sr=RATE) if _cmix > 1e-4 else arr
        else:
            vox_and_fx += fx.to_mono(arr) if (bool(ap.get("force_mono", False)) or _ap_side_pct < 0.5) else arr

    full_stereo_raw = core_stereo + bed_glued + vox_and_fx
    full_stereo_raw = full_stereo_raw - np.mean(full_stereo_raw, axis=0, keepdims=True)
    premaster_pk = float(np.max(np.abs(full_stereo_raw)))
    premaster_out = full_stereo_raw * (0.85 / premaster_pk) if premaster_pk > 0.85 else full_stereo_raw
    import dsp_invariants as _dspi_pm
    premaster_out = _dspi_pm.enforce_anti_click_guard(premaster_out, sr=RATE, min_fade_ms=4.0)
    premaster_wav = out_dir / f"{song_slug}_premaster_stereo.wav"
    _sf_write_chunked(premaster_wav, premaster_out, RATE, subtype="PCM_24")
    print(f"Exported clean 24-bit premaster -> {premaster_wav} (peak {20*np.log10(max(premaster_pk,1e-9)):+.2f} dBFS)", flush=True)
    del bed_raw, drum_raw, core_stereo, bed_glued, vox_and_fx, full_stereo_raw

    # =========================================================================
    # 5. UNIFIED CONCURRENT QA DISPATCH (Cat 8/9 + Cat 11 + Premaster Cat 1-7 + Dry-VST)
    #    Feeds all ~31 independent worker jobs into ONE bounded queue on `shared_pool`
    #    (zero inter-stage barriers or tail stragglers!) while the main thread concurrently
    #    exports Solo/Section/HarmonicBus/Premaster WAVs, runs Recipe Completeness, AND
    #    computes Category 12 cross-stem harmony/tuning (~50-60s faster per run!).
    # =========================================================================
    _t_qa_all_0 = time.time()
    import gc as _gc_pm
    import threading as _thr_qa

    _gc_pm.collect()
    kick_key = "01_kick" if "01_kick" in stems_rendered else None
    bass_key = next((k for k in stems_rendered if "bass" in k.lower()), None)
    diag_dir_fx = out_dir / "diagnostics"
    diag_dir_fx.mkdir(parents=True, exist_ok=True)
    ro_pm = float(np.sqrt(np.mean(orig_mix ** 2) + 1e-14))
    rp_pm = float(np.sqrt(np.mean(premaster_out ** 2) + 1e-14))
    orig_pm_eq = orig_mix * (rp_pm / max(ro_pm, 1e-9))
    _pm_L_m = orig_pm_eq.mean(axis=1)
    _pm_R_m = premaster_out.mean(axis=1)
    _pm_L_f32 = _pm_L_m.astype(np.float32)
    _pm_R_f32 = _pm_R_m.astype(np.float32)
    _pm_out_f32 = premaster_out.astype(np.float32)
    _orig_mix_f32 = orig_mix.astype(np.float32)

    # Build lightweight task descriptors (0 bytes of duplicate audio arrays upfront!) and construct
    # each worker's float32 payload LAZILY only for the 3 active in-flight workers (cuts peak RAM ~20x!).
    # Tier-1 Freeze-Aware Content-Hashed Per-Stem QA Cache: reuses per-stem QA (`cat11`, `mid_side`,
    # `cat89`, `dry_vst`) strictly for cryptographically unchanged frozen stems when full-song PNGs exist,
    # while Premaster (`pm`), Cross-Stem (`Cat 12`), and EVERY active stem ALWAYS run 100% fresh!
    def _qa_fast_sig(fp_q: Path | None) -> str:
        import hashlib as _hl_qa
        if fp_q is None or (not Path(fp_q).is_file()):
            return "missing"
        p_q = Path(fp_q)
        sz_q = int(p_q.stat().st_size)
        h_q = _hl_qa.sha256()
        h_q.update(f"{sz_q}:".encode("utf-8"))
        ck_q = 65536
        with p_q.open("rb") as fh_q:
            h_q.update(fh_q.read(ck_q))
            if sz_q > 2 * ck_q:
                fh_q.seek(sz_q // 2)
                h_q.update(fh_q.read(ck_q))
            if sz_q > ck_q:
                fh_q.seek(max(0, sz_q - ck_q))
                h_q.update(fh_q.read(ck_q))
        return h_q.hexdigest()[:20]

    _qa_cache_p = out_dir / ".qa_stem_cache.json"
    _qa_cache_prev: dict[str, Any] = {}
    if only_stems_set and _qa_cache_p.is_file():
        try:
            _qa_cache_prev = json.loads(_qa_cache_p.read_text(encoding="utf-8"))
        except Exception:
            _qa_cache_prev = {}

    _qa_specs: list[tuple[str, str]] = [
        ("pm", "audit_mix"),
        ("pm", "rolling_4s"),
        ("pm", "spec"),
        ("pm", "h1"),
        ("pm", "d2"),
        ("pm", "mid_side"),
    ]
    _qa_res: dict[str, dict[str, Any]] = {"pm": {}, "cat11": {}, "cat89": {}, "dry_vst": {}, "mid_side": {}}
    _qa_stem_sigs: dict[str, str] = {}
    _qa_cache_hits = 0

    _dry_vst_dir_ag = out_dir / "stems_dry_vst"
    _sf_snap_dir_ag = work_dir / "static_filter_snapshots"

    for _sk_sig in sorted(stems_rendered.keys()):
        _m_sig_p = calibrated_midi_map.get(_sk_sig) or _meta_midi_by_key.get(_sk_sig)
        _qa_stem_sigs[_sk_sig] = "|".join([
            _qa_fast_sig(stems_out_dir / f"{_sk_sig}.wav"),
            _qa_fast_sig(_ref_wav_path_by_stem.get(_sk_sig)),
            _qa_fast_sig(_dry_vst_dir_ag / f"{_sk_sig}.wav"),
            _qa_fast_sig(_m_sig_p),
        ])

    def _qa_frozen_cache_entry(sk_c: str) -> dict[str, Any] | None:
        if (not only_stems_set) or (sk_c in only_stems_set):
            return None
        ent_c = _qa_cache_prev.get(sk_c)
        if not isinstance(ent_c, dict) or str(ent_c.get("sig", "")) != _qa_stem_sigs.get(sk_c, ""):
            return None
        return ent_c

    kick_m_fx = stems_ref[kick_key][:n_samples].mean(axis=1).astype(np.float32) if (kick_key and kick_key in stems_ref) else None
    _cat11_keys: list[str] = []
    for sk_fx in sorted(stems_rendered.keys()):
        if sk_fx not in stems_ref:
            continue
        if any(t in sk_fx.lower() for t in ("vocal", "harmon")) and np.allclose(stems_rendered[sk_fx][:n_samples], stems_ref[sk_fx][:n_samples], atol=1e-5):
            continue
        _cat11_keys.append(sk_fx)
        _ce_fx = _qa_frozen_cache_entry(sk_fx)
        _png_04 = diag_dir_fx / f"{sk_fx}_04_fx_timelines.png"
        _png_04_ok = _png_04.is_file() and (str(adp.read_png_text_metadata(_png_04).get("is_full_song", "")).lower() == "true")
        if _ce_fx is not None and _png_04_ok and isinstance(_ce_fx.get("cat11"), list) and len(_ce_fx["cat11"]) == 2:
            _qa_res["cat11"][sk_fx] = (_ce_fx["cat11"][0], _ce_fx["cat11"][1])
            _qa_cache_hits += 1
        else:
            _qa_specs.append(("cat11", sk_fx))
        if _ce_fx is not None and isinstance(_ce_fx.get("mid_side"), dict):
            _qa_res["mid_side"][sk_fx] = _ce_fx["mid_side"]
            _qa_cache_hits += 1
        else:
            _qa_specs.append(("mid_side", sk_fx))

    for _sk_c89 in stems_rendered.keys():
        _ce_89 = _qa_frozen_cache_entry(_sk_c89)
        if _ce_89 is not None and isinstance(_ce_89.get("cat89"), list) and len(_ce_89["cat89"]) == 2:
            _qa_res["cat89"][_sk_c89] = (_ce_89["cat89"][0], _ce_89["cat89"][1])
            _qa_cache_hits += 1
        else:
            _qa_specs.append(("cat89", _sk_c89))

    # REDUCTION_OK: axis=stereo_to_mono_mix_ref_for_dry_vst_worker | risk=anti_phase_cancel | preserved=parallel_mid_side_and_stokes_audits_keep_full_stereo
    _orig_mix_m_ag = orig_mix[:n_samples].mean(axis=1).astype(np.float32)
    _dv_keys: list[str] = []
    for _sk_dv in sorted(stems_rendered.keys()):
        if _sk_dv not in stems_ref or any(t in _sk_dv.lower() for t in ("vocal", "harmon")):
            continue
        if (stage_snapshots.get(_sk_dv) or {}).get("01_dry_vst") is not None or (_dry_vst_dir_ag / f"{_sk_dv}.wav").is_file():
            _dv_keys.append(_sk_dv)
            _ce_dv = _qa_frozen_cache_entry(_sk_dv)
            if _ce_dv is not None and isinstance(_ce_dv.get("dry_vst"), list) and len(_ce_dv["dry_vst"]) == 2:
                _qa_res["dry_vst"][_sk_dv] = (_ce_dv["dry_vst"][0], _ce_dv["dry_vst"][1])
                _qa_cache_hits += 1
            else:
                _qa_specs.append(("dry_vst", _sk_dv))

    def _build_qa_task(_kd: str, _ky: str) -> tuple[Any, Any]:
        if _kd == "pm":
            if _ky == "audit_mix":
                return _worker_premaster_task, ("audit_mix", (_pm_out_f32, _orig_mix_f32, RATE))
            if _ky == "rolling_4s":
                return _worker_premaster_task, ("rolling_4s", (_orig_mix_f32, _pm_out_f32, RATE))
            if _ky == "spec":
                return _worker_premaster_task, ("spec", (_pm_L_f32, _pm_R_f32, RATE, str(diag_dir / "premaster_full_song_4panel.png"), f"Premaster Mix FULL-SONG 4-Panel Spectrogram (0.0-{song_dur_s:.1f}s) | Left=Orig, Right=Premaster", song_dur_s))
            if _ky == "h1":
                return _worker_premaster_task, ("h1", (_pm_L_f32, _pm_R_f32, RATE))
            if _ky == "mid_side":
                return _worker_premaster_task, ("mid_side", (_orig_mix_f32, _pm_out_f32, RATE))
            return _worker_premaster_task, ("d2", (_pm_L_f32, _pm_R_f32, RATE))
        if _kd == "mid_side":
            return _worker_mid_side_audit, (
                _ky,
                stems_ref[_ky][:n_samples].astype(np.float32),
                stems_rendered[_ky][:n_samples].astype(np.float32),
                RATE,
            )
        if _kd == "cat11":
            _is_d_fx = any(t in _ky.lower() for t in ("kick", "snare", "tom", "_hh", "crash", "ride", "drum", "perc", "clap", "rim", "stick"))
            return _worker_cat11_fx_audit, (
                _ky,
                stems_ref[_ky][:n_samples].astype(np.float32),
                stems_rendered[_ky][:n_samples].astype(np.float32),
                RATE,
                str(diag_dir_fx / f"{_ky}_04_fx_timelines.png"),
                f"{_ky} — Frame-by-Frame 8-Family FX Audit",
                kick_m_fx,
                fx_measured_by_stem.get(_ky),
                _is_d_fx,
                sk_notes_by_key.get(_ky),
            )
        if _kd == "cat89":
            _a89 = stems_rendered[_ky]
            _m89 = (_a89.mean(axis=1) if _a89.ndim == 2 else _a89).astype(np.float32)
            _rm89 = None
            if stems_ref and _ky in stems_ref:
                _r89 = stems_ref[_ky]
                _rm89 = (_r89.mean(axis=1) if _r89.ndim == 2 else _r89)[: len(_m89)].astype(np.float32)
            return ma._audit_single_stem_worker, (_ky, _m89, _rm89, int(RATE))
        # dry_vst
        _sn_d = stage_snapshots.get(_ky) or {}
        _dv_a = _sn_d.get("01_dry_vst")
        if _dv_a is None and (_dry_vst_dir_ag / f"{_ky}.wav").is_file():
            _dv_a = fx.load_44k(_dry_vst_dir_ag / f"{_ky}.wav")[:n_samples]
        _dv_m = (_dv_a[:n_samples].mean(axis=1) if _dv_a.ndim == 2 else _dv_a[:n_samples]).astype(np.float32)
        _rf_m = (stems_ref[_ky][:n_samples].mean(axis=1) if stems_ref[_ky].ndim == 2 else stems_ref[_ky][:n_samples]).astype(np.float32)
        _is_d_dv = any(t in _ky.lower() for t in ("kick", "snare", "tom", "_hh", "crash", "ride", "drum", "perc"))
        _h1_m: np.ndarray | None = None
        _mp_s: str | None = None
        if not _is_d_dv:
            _sf_a = _sn_d.get("02_static_filter_eq")
            if _sf_a is None and (_sf_snap_dir_ag / f"{_ky}.wav").is_file():
                _sf_a = fx.load_44k(_sf_snap_dir_ag / f"{_ky}.wav")[:n_samples]
            _h1_src = _sf_a if _sf_a is not None else _dv_a
            _h1_m = (_h1_src[:n_samples].mean(axis=1) if _h1_src.ndim == 2 else _h1_src[:n_samples]).astype(np.float32)
            _dv_tr = next((t for t in (recipe.get("tracks") or []) if t.get("key") == _ky), None)
            _dv_cal_p = calibrated_midi_map.get(_ky)
            if _dv_cal_p is not None and _dv_cal_p.is_file():
                _mp_s = str(_dv_cal_p)
            elif _dv_tr and _dv_tr.get("midi") and (handoff / _dv_tr["midi"]).is_file():
                _mp_s = str(handoff / _dv_tr["midi"])
        return _worker_dry_vst_audit, (_ky, _dv_m, _h1_m, _rf_m, _orig_mix_m_ag, RATE, _is_d_dv, _mp_s)

    _qa_errs: list[BaseException] = []
    _n_qa_jobs = len(_qa_specs)
    if _qa_cache_hits > 0:
        print(f"  [FreezeQA-Cache] Reused {_qa_cache_hits} content-verified frozen-stem QA receipts (queued {_n_qa_jobs} fresh jobs)", flush=True)
    _max_qa_if = 2 if n_samples > RATE * 240 else min(3, max(2, n_pool_workers))
    import gc as _gc_pre_qa
    _gc_pre_qa.collect()

    def _qa_dispatcher_fn() -> None:
        _qi = 0
        _in_fl: dict[Any, tuple[str, str]] = {}
        try:
            while _qi < len(_qa_specs) or _in_fl:
                while _qi < len(_qa_specs) and len(_in_fl) < _max_qa_if:
                    _kd, _ky = _qa_specs[_qi]
                    _qi += 1
                    _fn, _ag = _build_qa_task(_kd, _ky)
                    _in_fl[shared_pool.submit(_fn, _ag)] = (_kd, _ky)
                    del _ag
                if _in_fl:
                    _done_q, _ = wait(list(_in_fl.keys()), return_when=FIRST_COMPLETED)
                    for _fq in _done_q:
                        _kd, _ky = _in_fl.pop(_fq)
                        _rval = _fq.result()
                        if _kd == "cat89":
                            _nm_r, _be_r, _en_r = _rval
                            _qa_res["cat89"][_nm_r] = (_be_r, _en_r)
                        elif _kd == "cat11":
                            _sk_r, _fr_r, _tl_r = _rval
                            _qa_res["cat11"][_sk_r] = (_fr_r, _tl_r)
                        elif _kd == "mid_side":
                            _sk_mr, _ms_r = _rval
                            _qa_res["mid_side"][_sk_mr] = _ms_r
                        elif _kd == "dry_vst":
                            _sk_dr, _d1_r, _h1_r = _rval
                            _qa_res["dry_vst"][_sk_dr] = (_d1_r, _h1_r)
                        else:
                            _qa_res["pm"][_ky] = _rval
        except BaseException as _exc_qa:
            _qa_errs.append(_exc_qa)

    _qa_thread = _thr_qa.Thread(target=_qa_dispatcher_fn, name="qa_concurrent_dispatch", daemon=True)
    _qa_thread.start()

    # --- MAIN THREAD CONCURRENT WORK (runs in parallel with the 5 worker processes above!) ---
    # 5A. Full-song (100% scrubbable) Solo Split-Ear & Solo Rendered WAVs + 100% ZERO-GAP Contiguous Listening Sections
    solo_review_dir = out_dir / "solo_review"
    solo_review_dir.mkdir(parents=True, exist_ok=True)
    sec_listen_dir = solo_review_dir / "sections"
    if sec_listen_dir.exists() and (not only_stems_set):
        shutil.rmtree(sec_listen_dir, ignore_errors=True)
    sec_listen_dir.mkdir(parents=True, exist_ok=True)
    # Build 100.0% ZERO-GAP contiguous listening sections partitioning [0.0 .. song_dur_s] cleanly (~32 s each)
    listen_sections: list[dict[str, Any]] = []
    _sec_step = 32.0
    _sp = 0.0
    _si = 1
    while _sp < song_dur_s - 0.1:
        _se = min(song_dur_s, _sp + _sec_step)
        if song_dur_s - _se < 10.0 and _se < song_dur_s:
            _se = song_dur_s
        listen_sections.append({
            "slug": f"sec{_si:02d}_{int(round(_sp)):03d}_{int(round(_se)):03d}s",
            "start_s": round(_sp, 2),
            "end_s": round(_se, 2),
            "title": f"Section {_si} ({_sp:.0f}-{_se:.0f}s)",
        })
        _sp = _se
        _si += 1

    from concurrent.futures import ThreadPoolExecutor as _TPE_SE
    import gc as _gc_se
    full_se_items: list[tuple[str, str]] = []
    section_wav_map: dict[str, list[dict[str, str]]] = {}
    stem_true_stereo_ab_paths: dict[str, Path] = {}
    with _TPE_SE(max_workers=4) as _ex_se:
        for sk_f in sorted(stems_rendered.keys()):
            if sk_f not in stems_ref:
                continue
            _se_stem_jobs: list[tuple[Path, np.ndarray]] = []
            Lf = stems_ref[sk_f][:n_samples].mean(axis=1, dtype=np.float32)
            Rf = stems_rendered[sk_f][:n_samples].mean(axis=1, dtype=np.float32)
            pk_f = max(float(np.max(np.abs(Lf))), float(np.max(np.abs(Rf))), 1e-6)
            sc_f = np.float32(min(1.0, 0.92 / pk_f))
            _se_stem_jobs.append((
                solo_review_dir / f"{sk_f}_full_split_ear.wav",
                np.clip(np.column_stack([Lf * sc_f, Rf * sc_f]), -0.98, 0.98),
            ))
            pk_rf = max(float(np.max(np.abs(Rf))), 1e-6)
            sc_rf = np.float32(min(1.0, 0.92 / pk_rf))
            _se_stem_jobs.append((
                solo_review_dir / f"{sk_f}_full_solo_rendered.wav",
                np.clip(Rf * sc_rf, -0.98, 0.98),
            ))
            full_se_items.append((f"{sk_f} — Full-Song Solo Split-Ear", f"solo_review/{sk_f}_full_split_ear.wav"))
            # Export full-song 100%-duration true-stereo A/B flip WAV (`{sk}_true_stereo_ab.wav`, 4s Orig / 4s Rend,
            # 15 ms cosine crossfade) for every stereo rendered stem (not mono-collapsed & not passthrough vocal)!
            if sk_f not in passthru_keys:
                _rs_ab = stems_ref[sk_f][:n_samples]
                _ds_ab = stems_rendered[sk_f][:n_samples]
                _is_stereo_ab = False
                if _ds_ab.ndim == 2 and _ds_ab.shape[1] == 2:
                    _d0 = _ds_ab[::8, 0].astype(np.float32, copy=False)
                    _d1 = _ds_ab[::8, 1].astype(np.float32, copy=False)
                    _dm_e = float(np.sum((0.5 * (_d0 + _d1)) ** 2, dtype=np.float64))
                    _ds_e = float(np.sum((0.5 * (_d0 - _d1)) ** 2, dtype=np.float64))
                    _rend_sp_ab = 100.0 * (_ds_e / (_dm_e + _ds_e + 1e-18))
                    _ref_sp_ab = 0.0
                    if _rs_ab.ndim == 2 and _rs_ab.shape[1] == 2:
                        _r0 = _rs_ab[::8, 0].astype(np.float32, copy=False)
                        _r1 = _rs_ab[::8, 1].astype(np.float32, copy=False)
                        _rm_e = float(np.sum((0.5 * (_r0 + _r1)) ** 2, dtype=np.float64))
                        _rs_e = float(np.sum((0.5 * (_r0 - _r1)) ** 2, dtype=np.float64))
                        _ref_sp_ab = 100.0 * (_rs_e / (_rm_e + _rs_e + 1e-18))
                    if _rend_sp_ab >= 0.25 or _ref_sp_ab >= 1.5:
                        _is_stereo_ab = True
                _p_ts_ab = solo_review_dir / f"{sk_f}_true_stereo_ab.wav"
                if _is_stereo_ab:
                    adp.write_true_stereo_ab_flip_wav(_rs_ab, _ds_ab, _p_ts_ab, sr=RATE, flip_s=4.0, fade_ms=15.0)
                    stem_true_stereo_ab_paths[sk_f] = _p_ts_ab
                    full_se_items.append((f"{sk_f} — Full-Song TRUE-STEREO A/B Flip (4s Orig / 4s Rend)", f"solo_review/{sk_f}_true_stereo_ab.wav"))
                else:
                    _p_ts_ab.unlink(missing_ok=True)
            if sk_f in deep_diag_reports:
                sec_entries: list[dict[str, str]] = []
                for sec_l in listen_sections:
                    a_l = max(0, int(round(float(sec_l["start_s"]) * RATE)))
                    b_l = min(n_samples, int(round(float(sec_l["end_s"]) * RATE)))
                    if b_l - a_l < RATE:
                        continue
                    Ls_l, Rs_l = Lf[a_l:b_l], Rf[a_l:b_l]
                    pk_l = max(float(np.max(np.abs(Ls_l))), float(np.max(np.abs(Rs_l))), 1e-6)
                    g_l = np.float32(min(0.88 / pk_l, 12.0))
                    p_se_l = sec_listen_dir / f"{sk_f}_{sec_l['slug']}_split_ear.wav"
                    _se_stem_jobs.append((p_se_l, np.clip(np.column_stack([Ls_l * g_l, Rs_l * g_l]), -0.98, 0.98)))
                    sec_entries.append({
                        "slug": str(sec_l["slug"]),
                        "title": str(sec_l["title"]),
                        "window": f"{float(sec_l['start_s']):.0f}-{float(sec_l['end_s']):.0f}s",
                        "split_ear_wav": str(p_se_l),
                    })
                section_wav_map[sk_f] = sec_entries
            if _se_stem_jobs:
                list(_ex_se.map(lambda j: _sf_write_chunked(j[0], j[1], RATE, subtype="PCM_16"), _se_stem_jobs))
                _se_stem_jobs.clear()
            del Lf, Rf
    _gc_se.collect()

    # 5B. Universal Harmonic / Chordal Bus Comparison Export
    _bed_keys_cfg = [
        tr["key"] for tr in recipe.get("tracks", [])
        if tr.get("key") in stems_rendered and tr.get("key") in stems_ref
        and (
            bool(tr.get("in_bed_bus", False))
            or not any(t in tr["key"].lower() for t in ("bass", "kick", "snare", "tom", "_hh", "crash", "ride", "drum", "perc", "vocal", "harmon"))
        )
    ]
    harmonic_bus_keys = sorted(set(_bed_keys_cfg))
    harmonic_bus_info: dict[str, Any] = {"stems": harmonic_bus_keys, "available": False}
    _hb_pair: tuple[np.ndarray, np.ndarray] | None = None
    if len(harmonic_bus_keys) >= 2:
        _hb_L = np.sum([stems_ref[k][:n_samples].mean(axis=1) for k in harmonic_bus_keys], axis=0)
        _hb_R = np.sum([stems_rendered[k][:n_samples].mean(axis=1) for k in harmonic_bus_keys], axis=0)
        _hb_pair = (_hb_L, _hb_R)
        _hb_pk = max(float(np.max(np.abs(_hb_L))), float(np.max(np.abs(_hb_R))), 1e-6)
        _hb_sc = min(1.0, 0.92 / _hb_pk)
        _hb_split_wav = solo_review_dir / "harmonic_bus_full_split_ear.wav"
        _hb_orig_wav = solo_review_dir / "harmonic_bus_full_solo_original.wav"
        _hb_rend_wav = solo_review_dir / "harmonic_bus_full_solo_rendered.wav"
        _sf_write_chunked(_hb_split_wav, np.clip(np.column_stack([_hb_L * _hb_sc, _hb_R * _hb_sc]), -0.98, 0.98), RATE, subtype="PCM_16")
        _sf_write_chunked(_hb_orig_wav, np.clip(_hb_L * _hb_sc, -0.98, 0.98), RATE, subtype="PCM_16")
        _sf_write_chunked(_hb_rend_wav, np.clip(_hb_R * _hb_sc, -0.98, 0.98), RATE, subtype="PCM_16")
        _hb_sec_entries: list[dict[str, str]] = []
        for sec_l in listen_sections:
            a_l = max(0, int(round(float(sec_l["start_s"]) * RATE)))
            b_l = min(n_samples, int(round(float(sec_l["end_s"]) * RATE)))
            if b_l - a_l >= RATE:
                Ls_hb, Rs_hb = _hb_L[a_l:b_l], _hb_R[a_l:b_l]
                pk_hb = max(float(np.max(np.abs(Ls_hb))), float(np.max(np.abs(Rs_hb))), 1e-6)
                g_hb = min(0.90 / pk_hb, 6.0)
                p_hb_sec = sec_listen_dir / f"harmonic_bus_{sec_l['slug']}_split_ear.wav"
                _sf_write_chunked(p_hb_sec, np.clip(np.column_stack([Ls_hb * g_hb, Rs_hb * g_hb]), -0.98, 0.98), RATE, subtype="PCM_16")
                _hb_sec_entries.append({
                    "slug": str(sec_l["slug"]),
                    "title": str(sec_l["title"]),
                    "window": f"{float(sec_l['start_s']):.0f}-{float(sec_l['end_s']):.0f}s",
                    "split_ear_wav": str(p_hb_sec),
                })
        _hb_lbl = "+".join(k.split("_")[0] for k in harmonic_bus_keys)
        ma.render_split_ear_spectrogram(
            _hb_L, _hb_R, RATE,
            diag_dir / "harmonic_bus_full_song_4panel.png",
            title=f"Harmonic Bus ({_hb_lbl}) FULL-SONG 4-Panel Spectrogram (0.0-{song_dur_s:.1f}s) | Left=Orig Bus, Right=Rendered Bus",
            t_offset=0.0, fmax=6000.0, song_duration_s=song_dur_s,
        )
        full_se_items.insert(0, (f"HARMONIC BUS ({_hb_lbl}) Solo Rendered (Standalone Chord Bus)", "solo_review/harmonic_bus_full_solo_rendered.wav"))
        full_se_items.insert(0, (f"HARMONIC BUS ({_hb_lbl}) Solo Original (Standalone Orig Bus)", "solo_review/harmonic_bus_full_solo_original.wav"))
        full_se_items.insert(0, (f"HARMONIC BUS ({_hb_lbl}) Split-Ear (L=Orig Bus | R=Rendered Bus)", "solo_review/harmonic_bus_full_split_ear.wav"))
        harmonic_bus_info = {
            "available": True,
            "stems": harmonic_bus_keys,
            "label": _hb_lbl,
            "split_ear_wav": str(_hb_split_wav),
            "solo_original_wav": str(_hb_orig_wav),
            "solo_rendered_wav": str(_hb_rend_wav),
            "spectrogram_png": str(diag_dir / "harmonic_bus_full_song_4panel.png"),
            "sections": _hb_sec_entries,
        }
        print(f"Exported Harmonic Bus ({_hb_lbl}) Split-Ear + Solo Original/Rendered + {len(_hb_sec_entries)} sections -> {_hb_split_wav}", flush=True)

    # 5C. Premaster Split-Ear + True-Stereo A/B Flip + Contiguous Listening Sections WAV export
    pk_pm_se = max(float(np.max(np.abs(orig_pm_eq))), float(np.max(np.abs(premaster_out))), 1e-6)
    g_pm_se = min(0.92 / pk_pm_se, 3.0)
    _sf_write_chunked(
        solo_review_dir / "premaster_full_split_ear.wav",
        np.clip(np.column_stack([_pm_L_m * g_pm_se, _pm_R_m * g_pm_se]), -0.98, 0.98),
        RATE, subtype="PCM_16",
    )
    adp.write_true_stereo_ab_flip_wav(
        orig_mix[:n_samples], premaster_out[:n_samples],
        solo_review_dir / "premaster_true_stereo_ab.wav",
        sr=RATE, flip_s=4.0, fade_ms=15.0,
    )
    for sec_l in listen_sections:
        a_l = max(0, int(round(float(sec_l["start_s"]) * RATE)))
        b_l = min(n_samples, int(round(float(sec_l["end_s"]) * RATE)))
        if b_l - a_l >= RATE:
            pk_pl = max(float(np.max(np.abs(_pm_L_m[a_l:b_l]))), float(np.max(np.abs(_pm_R_m[a_l:b_l]))), 1e-6)
            g_pl = min(0.90 / pk_pl, 3.0)
            _sf_write_chunked(
                sec_listen_dir / f"premaster_{sec_l['slug']}_split_ear.wav",
                np.clip(np.column_stack([_pm_L_m[a_l:b_l] * g_pl, _pm_R_m[a_l:b_l] * g_pl]), -0.98, 0.98),
                RATE, subtype="PCM_16",
            )
    full_se_items.insert(0, ("FULL SONG PREMASTER True-Stereo A/B Flip (4s Orig / 4s Premaster)", "solo_review/premaster_true_stereo_ab.wav"))
    full_se_items.insert(0, ("FULL SONG PREMASTER Split-Ear (L=Orig | R=Premaster Mix)", "solo_review/premaster_full_split_ear.wav"))
    full_se_items.insert(0, ("FULL SONG PREMASTER Stereo (Standalone Mix — Not Split-Ear)", premaster_wav.name))

    # 5D. Recipe Stem-Completeness & Handoff Conservation Check
    manifest_wet_keys: set[str] = set()
    for _mt in manifest.get("tracks", []):
        for _wrel in (_mt.get("wet_stems") or []):
            manifest_wet_keys.add(Path(_wrel).stem)
    recipe_keys_all = set(stems_rendered.keys())
    omitted_manifest_stems = sorted(manifest_wet_keys - recipe_keys_all)
    unmapped_disk_stems: list[dict[str, Any]] = []
    if (handoff / "stems_wet").is_dir():
        for _dw in sorted((handoff / "stems_wet").glob("*.wav")):
            if _dw.stem not in recipe_keys_all:
                _da = fx.load_44k(_dw)[:n_samples]
                _drms = float(20.0 * np.log10(np.sqrt(np.mean(_da ** 2)) + 1e-12))
                if _drms > -42.0:
                    unmapped_disk_stems.append({"stem": _dw.stem, "rms_dbfs": round(_drms, 1)})
    ref_sum_arr = sum(
        (stems_ref[k][:n_samples] for k in sorted(stems_ref.keys())),
        np.zeros((n_samples, 2), dtype=np.float64),
    )
    _orig_e = float(np.mean(orig_mix[:n_samples] ** 2) + 1e-16)
    _res_e = float(np.mean((orig_mix[:n_samples] - ref_sum_arr) ** 2) + 1e-16)
    conservation_snr_db = round(float(10.0 * np.log10(_orig_e / _res_e)), 2)
    multi_patch_time_sliced_tracks: list[dict[str, Any]] = []
    for _tr_chk in recipe.get("tracks", []):
        _lyrs_chk = _tr_chk.get("layers") or []
        _timed_patches = sorted({
            f"{l.get('engine', '')}:{l.get('patch') or l.get('sfz') or ''}"
            + (f"|ov={json.dumps(l.get('param_overrides'), sort_keys=True)}" if l.get("param_overrides") else "")
            for l in _lyrs_chk
            if l.get("t_start_s") is not None or l.get("t_end_s") is not None
        })
        if len(_timed_patches) >= 2:
            multi_patch_time_sliced_tracks.append({
                "track": _tr_chk.get("key"),
                "distinct_time_sliced_patches": _timed_patches,
            })
    recipe_completeness = {
        "passed": (len(omitted_manifest_stems) == 0) and (len(unmapped_disk_stems) == 0),
        "manifest_wet_count": len(manifest_wet_keys),
        "recipe_stem_count": len(recipe_keys_all),
        "omitted_manifest_stems": omitted_manifest_stems,
        "unmapped_audible_disk_stems": unmapped_disk_stems,
        "handoff_conservation_snr_db": conservation_snr_db,
        "one_instrument_per_track_clean": len(multi_patch_time_sliced_tracks) == 0,
        "multi_patch_time_sliced_tracks": multi_patch_time_sliced_tracks,
        "stage2_instrument_purity_passed": (manifest.get("instrument_purity_audit") or {}).get("overall_purity_passed"),
    }

    # 5E. Category 12 — Cross-Instrument MIDI Collision & Band Tuning Consensus Audit (overlaps 100% with workers!)
    melodic_midi_map = {
        tr["key"]: (calibrated_midi_map.get(tr["key"]) or (handoff / tr["midi"]))
        for tr in recipe.get("tracks", [])
        if tr.get("midi") and (calibrated_midi_map.get(tr["key"]) or (handoff / tr["midi"])).exists()
    }
    import gc as _gc_c12
    _gc_c12.collect()
    _t_cat12_0 = time.time()
    cross_stem_audit = ma.audit_cross_stem_harmony_and_tuning(
        melodic_midi_map,
        stems_rendered,
        stems_ref,
        orig_mix[:n_samples],
        sr=RATE,
        tuning_cents=float(tun_ct_global or 0.0),
        deep_diag_reports=deep_diag_reports,
        lead_vox=lead_vox,
        harmonic_bus=_hb_pair,
    )
    _t_cat12_s = time.time() - _t_cat12_0

    # --- JOIN CONCURRENT QA DISPATCHER & RUN FINAL POOL-ACCELERATED MISSING-INSTRUMENT AUDIT ---
    _qa_thread.join()
    if _qa_errs:
        raise _qa_errs[0]
    # Persist content-hashed per-stem QA cache for future incremental `--only-stems` runs
    try:
        def _qa_json_norm(v: Any) -> Any:
            if isinstance(v, dict):
                return {str(k): _qa_json_norm(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [_qa_json_norm(x) for x in v]
            if isinstance(v, np.generic):
                return v.item()
            if isinstance(v, np.ndarray):
                return v.tolist()
            return v
        _qa_cache_out: dict[str, Any] = {}
        for _sk_sv, _sig_sv in _qa_stem_sigs.items():
            _ent_sv: dict[str, Any] = {"sig": _sig_sv}
            if _sk_sv in _qa_res["cat11"]:
                _ent_sv["cat11"] = list(_qa_res["cat11"][_sk_sv])
            if _sk_sv in _qa_res["mid_side"]:
                _ent_sv["mid_side"] = _qa_res["mid_side"][_sk_sv]
            if _sk_sv in _qa_res["cat89"]:
                _ent_sv["cat89"] = list(_qa_res["cat89"][_sk_sv])
            if _sk_sv in _qa_res["dry_vst"]:
                _ent_sv["dry_vst"] = list(_qa_res["dry_vst"][_sk_sv])
            _qa_cache_out[_sk_sv] = _qa_json_norm(_ent_sv)
        _qa_cache_p.write_text(json.dumps(_qa_cache_out), encoding="utf-8")
    except Exception:
        pass
    stem_audit = ma.audit_stems(
        stems_rendered, stems_ref, RATE,
        vocal_key=vocal_key, kick_key=kick_key, bass_key=bass_key,
        precomputed_per_stem=_qa_res["cat89"],
    )
    _cat11_res: dict[str, tuple[dict[str, Any], dict[str, Any]]] = _qa_res["cat11"]
    _dv_res: dict[str, tuple[dict[str, Any], dict[str, Any]]] = _qa_res["dry_vst"]
    stem_mid_side_audits: dict[str, dict[str, Any]] = dict(_qa_res["mid_side"])
    premaster_audit = _qa_res["pm"]["audit_mix"][1]
    premaster_rolling = _qa_res["pm"]["rolling_4s"][1]
    premaster_h1_harmony = _qa_res["pm"]["h1"][1]
    premaster_d2_hf = _qa_res["pm"]["d2"][1]
    premaster_mid_side = _qa_res["pm"]["mid_side"][1]
    premaster_missing = adp.audit_mix_missing_instruments(
        orig_mix.mean(axis=1), premaster_out.mean(axis=1), RATE, diag_dir, prefix="premaster", executor=shared_pool,
    )
    print(
        f"  [Timing] Unified Concurrent QA Dispatch ({_n_qa_jobs} worker jobs + Cat 12 [{_t_cat12_s:.1f}s] + WAVs + MissingInst) "
        f"finished in {time.time() - _t_qa_all_0:.1f}s",
        flush=True,
    )

    print("\n=== CATEGORY 8: INTER-STEM FREQUENCY OWNERSHIP SPOTLIGHT ===", flush=True)
    for band, items in stem_audit["cat8_ownership_spotlight"].items():
        top_s = ", ".join(f"{it['stem']}={it['pct']}%" for it in items[:5])
        print(f"  {band:15s} : {top_s}", flush=True)
    if stem_audit["cat8_interactions"]:
        print(f"  Interactions    : {stem_audit['cat8_interactions']}", flush=True)
    print("\n=== CATEGORY 9: PER-STEM ALIGNMENT, TIMBRE MATCH & PHANTOM AUDIT ===", flush=True)
    for sk, se in stem_audit.get("cat9_per_stem", {}).items():
        tm = se.get("timbre_match_pct")
        lsd = se.get("log_spec_dist_db")
        mfcc = se.get("mfcc_sim")
        tm_s = f"match={tm:4.1f}% lsd={lsd:4.1f}dB mfcc={mfcc:.2f}" if (tm is not None and lsd is not None and mfcc is not None) else "match=n/a"
        oc = se.get("onset_corr")
        oc_s = f"onset={oc:.3f} ({se.get('onset_best_lag_ms', 0):+.1f}ms)" if oc is not None else "onset=n/a"
        ch = se.get("chroma_sim")
        ch_s = f"ch={ch:.2f}" if ch is not None else ""
        ph = se.get("phantom_leak_energy_pct")
        ph_s = f"ph={ph:.1f}%" if ph is not None else ""
        is_drum_s = any(t in sk.lower() for t in ("kick", "snare", "tom", "_hh", "crash", "ride", "drum", "perc", "clap", "rim", "stick"))
        flags = []
        if is_drum_s and oc is not None and oc < 0.72:
            flags.append("LOW_DRUM_ONSET")
        if (not is_drum_s) and tm is not None and tm < 62.0:
            flags.append("PATCH_MISMATCH")
        tf_r = se.get("cat10_tf_residual") or {}
        if tf_r.get("tf_upper_excess_10db_pct", 0.0) > 6.0:
            flags.append(f"UPPER_EXCESS({tf_r['tf_upper_excess_10db_pct']}%)")
        if se.get("max_section_rms_drift_db", 0.0) > 2.5:
            flags.append(f"SEC_RMS_DRIFT({se['max_section_rms_drift_db']}dB)")
        flag = f" [WARN: {', '.join(flags)}]" if flags else ""
        print(f"  {sk:28s}: {tm_s:32s} {oc_s:24s} {ch_s:8s} {ph_s}{flag}", flush=True)

    # Category 11 summary
    print("\n=== CATEGORY 11: CONTINUOUS 25 ms 8-FAMILY FX & ROLLING 4s GATE (ALL RENDERED/PROCESSED STEMS) ===", flush=True)
    fx_parity_summary: dict[str, Any] = {}
    for sk_fx in _cat11_keys:
        frep, tl_stat = _cat11_res[sk_fx]
        fx_parity_summary[sk_fx] = frep
        if frep.get("available"):
            orig_fx = ", ".join(frep["ref"].get("detected_fx") or ["clean/dry"])
            miss_fx = frep.get("missing_fx") or []
            exc_fx = frep.get("excess_fx") or []
            r_fails = frep.get("rolling_fails") or []
            st_fx = "PASS" if frep.get("passed") else "FAIL"
            print(
                f"  [{st_fx}] {sk_fx:26s} | OrigFX=[{orig_fx}] | GapD={frep.get('gap_tail_delta_db', 0.0):+.1f}dB | 25ms[EnvMiss={tl_stat['env_miss_pct']}%,EnvExc={tl_stat['env_exc_pct']}%,Cent={tl_stat['cent_diff_pct']}%,Worst4sRMS={tl_stat['worst_4s_rms_abs_db']}dB,Flat={tl_stat['worst_4s_flatness_ratio']:.2f}x]"
                f"{' | MISSING=' + str(miss_fx) if miss_fx else ''}{' | EXCESS=' + str(exc_fx) if exc_fx else ''}{' | ROLLING_FAIL=' + '; '.join(r_fails) if r_fails else ''}",
                flush=True,
            )

    # True-Stereo Mid+Side (`M` & `S`) Audit Summary (eliminates mono Split-Ear stereo blind spot!)
    if stem_mid_side_audits:
        print("\n=== TRUE-STEREO MID+SIDE (M & S) BARK, PAN & PHASE AUDIT (PER STEM) ===", flush=True)
        for _sk_ms in sorted(stem_mid_side_audits.keys()):
            _ms = stem_mid_side_audits[_sk_ms]
            _ms_tag = "PASS" if _ms.get("passed", True) else "FAIL"
            _ms_fr = f" | FAIL={','.join(_ms['fail_reasons'])}" if _ms.get("fail_reasons") else ""
            print(
                f"  [{_ms_tag}] {_sk_ms:26s} | MidExc={_ms.get('mid_bark_right_excess_pct', 0.0):4.1f}% "
                f"SideExc={_ms.get('side_bark_right_excess_pct', 0.0):4.1f}% SideMiss={_ms.get('side_bark_left_missing_pct', 0.0):4.1f}% | "
                f"Side={_ms.get('ref_side_share_pct', 0.0):4.1f}%->{_ms.get('rend_side_share_pct', 0.0):4.1f}% (x{_ms.get('side_share_ratio', 1.0):.2f}) | "
                f"PanR={_ms.get('pan_corr_100ms', 1.0):+.2f} LRd={_ms.get('lr_balance_delta_db', 0.0):+.2f}dB "
                f"Phase={_ms.get('phase_corr_overall', 1.0):+.3f} Fold={_ms.get('mono_fold_loss_db', 0.0):.2f}dB{_ms_fr}",
                flush=True,
            )

    print("\n=== CATEGORY 1-7 + ROLLING 4s: FULL-SONG PREMASTER MIXING AUDIT ===", flush=True)
    _tun_str = ", ".join(
        f"{k}={v['median_err_ct']:+.1f}ct"
        + (f"(det{v['excess_detune_ct']:+.1f})" if v.get("excess_detune_ct") is not None else "")
        for k, v in sorted(cross_stem_audit["tuning_by_stem"].items())
    )
    _hbt = cross_stem_audit.get("harmonic_bus_tuning") or {}
    _hbt_str = (
        f" | HarmBus={_hbt.get('bus_err_ct'):+.1f}ct(det{_hbt.get('bus_excess_detune_ct'):+.1f}ct,"
        f"upTF={_hbt.get('worst_upper_tf_excess_pct', 0.0):.1f}%,"
        f"upBark={_hbt.get('worst_upper_bark_excess_pct', 0.0):.2f}%,"
        f"lowMid={_hbt.get('worst_lowmid_130_392_delta_db', 0.0):+.1f}dB)"
        if _hbt.get("available") else ""
    )
    print(
        f"\n=== CATEGORY 12: CROSS-INSTRUMENT MIDI COLLISION, VOCAL-CONSENSUS TUNING & DETUNE WIDTH ===\n"
        f"  [{'PASS' if cross_stem_audit['passed'] else 'FAIL'}] Cross-Stem Audit | "
        f"UnverifiedClashes={cross_stem_audit['total_unverified_cross_clashes']} "
        f"(FailWins={len(cross_stem_audit['failing_windows'])}, VerifiedMusical={cross_stem_audit['total_verified_musical_cross_overlaps']}) | "
        f"BandTuningSpread={cross_stem_audit['band_tuning_spread_ct']:.1f}ct ({_tun_str}){_hbt_str}",
        flush=True,
    )

    # Stage 4B-2 Arm 3: True-Mix 4-View Complementary Residual Bridge (Stokes + Bark Total/Mid/Side +
    # Non-Folded CQT60 + 1-25 Hz Modulation + Leave-One-Out Counterfactuals + Opposing Cancellation + Drum-Bleed Audit)
    true_mix_residual_bridge: dict[str, Any] = {"available": False, "nonfinite_count": 0}
    try:
        import true_mix_residual_bridge as _tmrb_pm  # noqa: PLC0415
        _a4_pm_tm, _ = adp.resolve_ref_a4_hz(orig_mix[:n_samples].mean(axis=1).astype(np.float32), RATE, is_bass=False)
        true_mix_residual_bridge = _tmrb_pm.evaluate_true_mix_residual_bridge(
            orig_mix[:n_samples],
            stems_rendered,
            stems_ref=stems_ref,
            sr=RATE,
            a4_ref_hz=float(_a4_pm_tm) if 380.0 <= float(_a4_pm_tm) <= 500.0 else 440.0,
            anchor_keys=set(passthrough_audio.keys()),
        )
        if true_mix_residual_bridge.get("available"):
            _fv_p = true_mix_residual_bridge["full_mix_vs_orig"]
            _st_p = _fv_p["stokes"]
            _bk_p = _fv_p["bark"]
            _cq_p = _fv_p["cqt60"]
            _md_p = _fv_p["modulation_1_25hz"]
            print(
                f"  [TrueMix-Bridge] Side={_st_p['ref_side_share_pct']:.1f}%->{_st_p['rend_side_share_pct']:.1f}% "
                f"(worst={_st_p['worst_side_band']}:{_st_p['worst_side_band_delta_pct']:+.1f}%) | "
                f"S3_1-12k={_st_p['s3_1_12k_ref_signed_mean']:+.3f}->{_st_p['s3_1_12k_rend_signed_mean']:+.3f} | "
                f"BarkL1(Tot={_bk_p['total']['bark_l1_db']:.2f},Mid={_bk_p['mid']['bark_l1_db']:.2f},Side={_bk_p['side']['bark_l1_db']:.2f}dB) | "
                f"CQT60(L1={_cq_p['cqt60_l1_db']:.2f}dB,prec={_cq_p['octave_aware_precision']:.3f}) | "
                f"ModMAE={_md_p['mod_mae_db']:.3f}dB | CancelPairs={true_mix_residual_bridge['n_opposing_cancellation_pairs']} | "
                f"NF={true_mix_residual_bridge['nonfinite_count']} ({true_mix_residual_bridge['wall_s']:.2f}s)",
                flush=True,
            )
    except Exception as _tmrb_pm_e:
        print(f"  [TrueMix-Bridge] WARN: {_tmrb_pm_e}", flush=True)

    pm_hard_fails = [g for g in premaster_audit.get("gates", []) if g.get("status") == "FAIL"]
    pm_passed = (
        (len(pm_hard_fails) == 0)
        and bool(premaster_rolling.get("passed", False))
        and bool(premaster_missing.get("passed", False))
        and bool(cross_stem_audit.get("passed", False))
        and bool(premaster_h1_harmony.get("passed", True))
        and bool(premaster_d2_hf.get("passed", True))
    )
    premaster_mix_report = {
        "overall_status": "PASS" if pm_passed else "FAIL",
        "passed": pm_passed,
        "cat1_7_hard_fails": pm_hard_fails,
        "rolling_4s": premaster_rolling,
        "missing_instrument_audit": premaster_missing,
        "mid_side_stereo_audit": premaster_mid_side,
        "true_mix_residual_bridge": true_mix_residual_bridge,
        "gate_h1_bar_harmony": premaster_h1_harmony,
        "gate_d2_hf_static_sizzle": premaster_d2_hf,
        "cross_stem_harmony_tuning": cross_stem_audit,
        "recipe_completeness": recipe_completeness,
        "exhaustive_audit": premaster_audit,
    }
    (out_dir / "premaster_mix_audit.json").write_text(json.dumps(premaster_mix_report, indent=2), encoding="utf-8")
    print(
        f"  [{'PASS' if pm_passed else 'FAIL'}] Premaster Mix | Cat1-7 HardFails={len(pm_hard_fails)} | "
        f"Rolling4s={'PASS' if premaster_rolling['passed'] else 'FAIL'} "
        f"(Worst4sRMS={premaster_rolling['worst_4s_rms_abs_db']}dB, Band={premaster_rolling.get('worst_4s_band_db', 0)}dB, MinPhase={premaster_rolling['worst_4s_phase_corr']}) | "
        f"MissingInst={'PASS' if premaster_missing['passed'] else 'FAIL'} "
        f"(BarkMiss={premaster_missing['worst_bark_left_missing_pct']}%, MidMiss={premaster_missing['worst_midrange_left_missing_pct']}% @{premaster_missing['worst_missing_hz']}Hz [{premaster_missing['worst_window']}]) | "
        f"MidSide={'PASS' if premaster_mid_side.get('passed', True) else 'FAIL'}"
        f"(MidExc={premaster_mid_side.get('mid_bark_right_excess_pct', 0.0):.1f}%,SideExc={premaster_mid_side.get('side_bark_right_excess_pct', 0.0):.1f}%,"
        f"Side={premaster_mid_side.get('ref_side_share_pct', 0.0):.1f}%->{premaster_mid_side.get('rend_side_share_pct', 0.0):.1f}%,"
        f"PanR={premaster_mid_side.get('pan_corr_100ms', 1.0):+.2f},Phase={premaster_mid_side.get('phase_corr_overall', 1.0):+.3f},Fold={premaster_mid_side.get('mono_fold_loss_db', 0.0):.2f}dB) | "
        f"H1Chord={'PASS' if premaster_h1_harmony.get('passed', True) else 'FAIL'}(minCos={premaster_h1_harmony.get('min_1s_chroma_cos', 1.0):.3f}) | "
        f"D2HF={'PASS' if premaster_d2_hf.get('passed', True) else 'FAIL'}(10-20k={premaster_d2_hf.get('worst_10_20k_excess_db', 0.0):+.1f}dB) | "
        f"Completeness={'PASS' if recipe_completeness['passed'] else 'FAIL'} (SNR={conservation_snr_db}dB)",
        flush=True,
    )

    def _json_safe_rh(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {str(k): _json_safe_rh(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_json_safe_rh(v) for v in obj]
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    # Part B-1 / Stage 4B-1 (`[P-PB3A-N4]`): Flush current-run `hybrid_step3_audit.json` STRICTLY BEFORE
    # `PerceptionPro` visualizer suite so `V4` ALWAYS renders the current run's freshly computed audit!
    hybrid_step3_audit: dict[str, Any] = {}
    try:
        import hybrid_b4_step3_bridge as _hb4_aud  # noqa: PLC0415
        _pins_pre_hb = _hb4_aud.verify_frozen_r71_pins(
            include_stage34b=True, include_partb1=True, include_partb2=True,
            include_partb3a=True, include_stage4a=True,
        )
        _prev_hs3_stems: dict[str, Any] = {}
        _prev_hs3_p = out_dir / "hybrid_step3_audit.json"
        if only_stems_set and _prev_hs3_p.is_file():
            try:
                _prev_hs3_j = json.loads(_prev_hs3_p.read_text(encoding="utf-8"))
                if isinstance(_prev_hs3_j.get("stems"), dict):
                    _prev_hs3_stems = _prev_hs3_j["stems"]
            except Exception:
                _prev_hs3_stems = {}
        for _tr_hb in recipe.get("tracks", []):
            _tk_hb = str(_tr_hb.get("key") or "")
            if not _tk_hb or _tk_hb in hybrid_step3_by_stem:
                continue
            if only_stems_set and (_tk_hb not in only_stems_set) and isinstance(_prev_hs3_stems.get(_tk_hb), dict):
                hybrid_step3_by_stem[_tk_hb] = _prev_hs3_stems[_tk_hb]
                continue
            _ref_hb_a = stems_ref.get(_tk_hb)
            if _ref_hb_a is None:
                _ref_hb_p = handoff / (_tr_hb.get("ref_wet") or f"stems_wet/{_tk_hb}.wav")
                if _ref_hb_p.is_file():
                    _ref_hb_a = fx.load_44k(_ref_hb_p)[:n_samples].astype(np.float32)
            if _ref_hb_a is None:
                continue
            _dry_hb_p = out_dir / "stems_dry_vst" / f"{_tk_hb}.wav"
            _dry_hb_a = fx.load_44k(_dry_hb_p)[:n_samples] if _dry_hb_p.is_file() else None
            _mid_hb_p = calibrated_midi_map.get(_tk_hb) or ((handoff / _tr_hb["midi"]) if _tr_hb.get("midi") else None)
            _ns_hb = adp._parse_midi_notes(_mid_hb_p) if (_mid_hb_p and _mid_hb_p.is_file()) else None
            _lyrs_hb = _tr_hb.get("layers") or []
            _tst_hb = int(_lyrs_hb[0].get("transpose_st", 0) or 0) if (_lyrs_hb and isinstance(_lyrs_hb[0], dict)) else 0
            hybrid_step3_by_stem[_tk_hb] = _hb4_aud.analyze_isolated_stem(
                _ref_hb_a[:n_samples],
                dry_ref_stereo=_dry_hb_a,
                midi_notes=_ns_hb,
                sr=RATE,
                stem_key=_tk_hb,
                is_bass=("bass" in _tk_hb.lower()),
                transpose_st=_tst_hb,
                pre_tune_cents=float(pre_tune_cents_by_stem.get(_tk_hb, tun_ct_global if tun_ct_engaged else 0.0)),
                run_b4_transcribe=(not bool(_ns_hb)),
                b4_model_variant=b4_model_variant,
                b4_decode_mode=b4_decode_mode,
            )
        _mix_bc_premaster = _hb4_aud.evaluate_mix_bus_comp_sidecar_v34b(
            orig_mix[:n_samples], rendered_mix_stereo=premaster_out[:n_samples], sr=RATE,
        )
        _pins_post_hb = _hb4_aud.verify_frozen_r71_pins(
            include_stage34b=True, include_partb1=True, include_partb2=True,
            include_partb3a=True, include_stage4a=True,
        )
        _pins_unchanged_hb = bool(_pins_pre_hb == _pins_post_hb)
        _hb_nf_total = (
            sum(int(v.get("nonfinite_count", 0)) for v in hybrid_step3_by_stem.values() if isinstance(v, dict))
            + sum(int(v.get("nonfinite_count", 0)) for v in b4_midi_cutover_reports.values() if isinstance(v, dict))
            + sum(int(v.get("nonfinite_count", 0)) for v in step3_patch_retrieval_reports.values() if isinstance(v, dict))
            + int(_mix_bc_premaster.get("nonfinite_count", 0))
        )
        _hb_peak_vram_gb = max(
            [float((v.get("timing_and_vram") or {}).get("peak_vram_gb", 0.0)) for v in hybrid_step3_by_stem.values() if isinstance(v, dict)]
            + [float(v.get("peak_vram_gb", 0.0)) for v in b4_midi_cutover_reports.values() if isinstance(v, dict)]
            + [float(v.get("peak_vram_gb", 0.0)) for v in step3_patch_retrieval_reports.values() if isinstance(v, dict)],
            default=0.0,
        )
        hybrid_step3_audit = {
            "contract": _hb4_aud.PART_B1_PRODUCTION_CONTRACT,
            "song_slug": song_slug,
            "song_duration_s": round(song_dur_s, 2),
            "melodic_midi_source": melodic_midi_source,
            "b4_model_variant": b4_model_variant,
            "b4_decode_mode": b4_decode_mode,
            "step3_patch_retrieval_enabled": bool(step3_patch_retrieval),
            "b4_midi_cutover": b4_midi_cutover_reports,
            "step3_patch_retrieval": step3_patch_retrieval_reports,
            "frozen_pins_verified_count": int(_pins_post_hb["n_verified"]),
            "frozen_entry134_anchors_count": int(_pins_post_hb["n_entry134_anchors"]),
            "frozen_pins_pre_eq_post": _pins_unchanged_hb,
            "peak_cuda_vram_gb": round(_hb_peak_vram_gb, 4),
            "nonfinite_total": int(_hb_nf_total),
            "stems": hybrid_step3_by_stem,
            "mix_bus_comp_premaster_k2": _mix_bc_premaster,
            "mix_bus_comp_master_k2": None,
        }
        (out_dir / "hybrid_step3_audit.json").write_text(json.dumps(_json_safe_rh(hybrid_step3_audit), indent=2), encoding="utf-8")
        print(
            f"  [PartB-HybridAudit] midi={melodic_midi_source} model={b4_model_variant} dec={b4_decode_mode} s3ret={step3_patch_retrieval} stems={len(hybrid_step3_by_stem)} | "
            f"pins={_pins_post_hb['n_verified']}/{len(_pins_post_hb['pins'])} PRE==POST={_pins_unchanged_hb} | "
            f"peakVRAM={_hb_peak_vram_gb:.2f}GB | NF={_hb_nf_total} | MixBusComp(K>=2) caution={_mix_bc_premaster['recommended_bus_comp_caution']}",
            flush=True,
        )
        _hb4_aud.release_hybrid_bridge()
    except Exception as _hb4_aud_exc:
        print(f"  [PartB-HybridAudit] WARN: {_hb4_aud_exc}", flush=True)
        hybrid_step3_audit = {"status": "error", "error": str(_hb4_aud_exc)}

    # =========================================================================
    # SCIENTIFIC PERCEPTION & BLIND-SPOT VISUALIZER SUITE (V1-V9 + HTML EXPLORER)
    # =========================================================================
    try:
        import perception_visualizers_pro as _pvp  # noqa: PLC0415
        _pvp_frozen = sorted(k for k in stems_rendered.keys() if only_stems_set and k not in only_stems_set) if only_stems_set else None
        _pvp_rep = _pvp.run_perception_visualizer_suite(
            out_dir,
            handoff_dir=handoff,
            song_slug=song_slug,
            song_duration_s=song_dur_s,
            work_dir=work_dir,
            midi_map=_meta_midi_by_key,
            frozen_stems=_pvp_frozen,
        )
        print(
            f"  [PerceptionPro] Generated {_pvp_rep['png_count']} full-song blind-spot PNGs "
            f"(reused={_pvp_rep.get('frozen_stems_reused_count', 0)}, tEXt={'PASS' if _pvp_rep['full_song_text_verified'] else 'FAIL'}, {_pvp_rep['elapsed_s']}s) "
            f"-> {_pvp_rep['explorer_html']}",
            flush=True,
        )
    except Exception as _pvp_exc:
        print(f"  [PerceptionPro] WARN: {_pvp_exc}", flush=True)

    # =========================================================================
    # HARD FULL-SONG ARTIFACT ASSERTION + HARD STEM/FX/MIXING GATE ENFORCEMENT!
    # =========================================================================
    blocking_failures: list[dict[str, Any]] = []
    full_song_assertions = adp.verify_full_song_visual_assertions(
        diag_dir, sorted(deep_diag_reports.keys()), song_dur_s,
        solo_review_dir=solo_review_dir, require_premaster=True, require_master=False,
    )
    print(
        f"\n=== FULL-SONG VISUAL & SPLIT-EAR ASSERTION: {'PASS' if full_song_assertions['passed'] else 'FAIL'} "
        f"(Checked={full_song_assertions['checked_png_count']} PNGs + {full_song_assertions['checked_wav_count']} WAVs, "
        f"RequiredSpan>={full_song_assertions['min_required_span_s']}s / {song_dur_s:.2f}s, "
        f"Violations={full_song_assertions['violation_count']}) ===",
        flush=True,
    )
    if not full_song_assertions["passed"]:
        for viol in full_song_assertions["violations"]:
            blocking_failures.append({
                "stem": Path(viol["file"]).stem,
                "source": "FULL_SONG_VISUAL_ASSERTION",
                "window": "full-song",
                "gate": viol["type"],
                "measured": viol["detail"],
                "threshold": f"100% full-song PNG/WAV (span >= {full_song_assertions['min_required_span_s']}s, ZERO 16s tiles & ZERO gaps)",
            })
    for pm_fg in pm_hard_fails:
        blocking_failures.append({
            "stem": "premaster_mix",
            "source": "PREMASTER_MIX_CAT1_7",
            "window": "full-song",
            "gate": f"Mixing ({pm_fg.get('category', '')}) — {pm_fg.get('gate', '')}",
            "measured": str(pm_fg.get("measured", "")),
            "threshold": str(pm_fg.get("threshold", "")),
        })
    for pm_rf in premaster_rolling.get("hard_fail_reasons") or []:
        blocking_failures.append({
            "stem": "premaster_mix",
            "source": "PREMASTER_MIX_ROLLING_4S",
            "window": pm_rf.split("]:")[0].lstrip("[") if "]:" in pm_rf else "rolling-4s",
            "gate": "Premaster Mixing Rolling 4s RMS / Band / Harshness / Phase / Width / MonoLoss / LR Gate",
            "measured": pm_rf,
            "threshold": "abs(RMS)<=4.5dB, Band<=6.5dB, Harsh<=5.5dB, Phase>=+0.10, MonoLoss<=2.2dB, LR<=2.2dB",
        })
    for pm_mf in premaster_missing.get("hard_fail_reasons") or []:
        blocking_failures.append({
            "stem": "premaster_mix",
            "source": "PREMASTER_MISSING_INSTRUMENT",
            "window": pm_mf.split("]:")[0].lstrip("[") if "]:" in pm_mf else "full-song",
            "gate": "Premaster Symmetric Missing-Instrument Audit (Bark Left-Missing & Midrange 250-2.7kHz)",
            "measured": pm_mf,
            "threshold": "BarkLeftMiss<=10.0%, MidLeftMiss<=11.5% (audition premaster_LEFT_MISSING_ONLY.wav!)",
        })
    for cx_rf in cross_stem_audit.get("hard_fail_reasons") or []:
        blocking_failures.append({
            "stem": "cross_stem_band",
            "source": "CAT12_CROSS_STEM_HARMONY_TUNING",
            "window": cx_rf.split("]:")[0].lstrip("[") if "]:" in cx_rf else "full-song",
            "gate": "Category 12 Cross-Instrument MIDI Collision & Band Tuning Consensus",
            "measured": cx_rf,
            "threshold": f"unverified_cross_clashes <= {cross_stem_audit['max_unverified_per_window_limit']}/16s, stem_tun <= +-8ct, band_spread <= 10ct",
        })
    if not recipe_completeness["passed"]:
        blocking_failures.append({
            "stem": "recipe_inventory",
            "source": "RECIPE_STEM_COMPLETENESS",
            "window": "full-song",
            "gate": "Manifest Wet-Stem Completeness & Conservation Audit",
            "measured": f"omitted={omitted_manifest_stems}, unmapped={unmapped_disk_stems}, SNR={conservation_snr_db}dB",
            "threshold": "0 omitted manifest wet stems & 0 unmapped audible disk stems",
        })
    c8_int = stem_audit.get("cat8_interactions") or {}
    _ref_vtb = c8_int.get("ref_vocal_to_bed_1_4khz_db")
    if "vocal_to_bed_1_4khz_db" in c8_int:
        _vtb_val = float(c8_int["vocal_to_bed_1_4khz_db"])
        _vtb_lo = round(float(_ref_vtb) - 1.15, 2) if _ref_vtb is not None else -2.0
        _vtb_hi = round(float(_ref_vtb) + 0.55, 2) if _ref_vtb is not None else 6.0
        if _vtb_val < _vtb_lo:
            blocking_failures.append({
                "stem": "premaster_mix",
                "source": "CAT8_MASKING",
                "window": "full-song",
                "gate": "Category 8 Vocal-to-Bed Balance (1-4 kHz — Vocals Buried)",
                "measured": f"{_vtb_val:+.2f} dB (ref={_ref_vtb} dB)",
                "threshold": f"[{_vtb_lo:+.2f}, {_vtb_hi:+.2f}] dB",
            })
        elif (_ref_vtb is not None) and (_vtb_val > _vtb_hi):
            blocking_failures.append({
                "stem": "premaster_mix",
                "source": "CAT8_VOCAL_TOO_LOUD",
                "window": "full-song",
                "gate": "Category 8 Vocal-to-Bed Balance (1-4 kHz — Vocals Detached / Too Loud)",
                "measured": f"{_vtb_val:+.2f} dB (ref={_ref_vtb} dB, delta {_vtb_val - float(_ref_vtb):+.2f} dB)",
                "threshold": f"[{_vtb_lo:+.2f}, {_vtb_hi:+.2f}] dB (<= ref + 0.55 dB)",
            })
    if "kick_bass_40_140hz_overlap_pct" in c8_int and float(c8_int["kick_bass_40_140hz_overlap_pct"]) > 75.0:
        blocking_failures.append({
            "stem": "premaster_mix",
            "source": "CAT8_MASKING",
            "window": "full-song",
            "gate": "Category 8 Kick-vs-Bass Low-End Collision (40-140 Hz)",
            "measured": f"{c8_int['kick_bass_40_140hz_overlap_pct']}%",
            "threshold": "<= 75.0%",
        })
    for sk_g, drep in sorted(deep_diag_reports.items()):
        for tr_tile in drep.get("tiles", []):
            if tr_tile.get("status") == "ACTIVE_FAIL":
                f_gates = [g for g in tr_tile.get("gates", []) if g.get("status") == "FAIL"]
                for fg in f_gates:
                    blocking_failures.append({
                        "stem": sk_g,
                        "source": "STEP3B_CONTIGUOUS_TILE",
                        "window": f"{tr_tile.get('t0_s', 0):.0f}-{tr_tile.get('t1_s', 0):.0f}s",
                        "gate": fg.get("gate", ""),
                        "measured": str(fg.get("measured", "")),
                        "threshold": str(fg.get("threshold", "")),
                    })
    retired_stage1_drum_bleed_windows: list[dict[str, Any]] = []
    _drum_bleed_map = (true_mix_residual_bridge.get("stage1_drum_bleed_audit") or {}) if isinstance(true_mix_residual_bridge, dict) else {}

    def _is_verified_drum_bleed_stereo_fail(sk_name: str, rf_text: str) -> bool:
        _dba = _drum_bleed_map.get(sk_name)
        if not isinstance(_dba, dict) or not bool(_dba.get("retire_dirty_sep_bleed_recommended")):
            return False
        # Strictly retire ONLY separator-bleed WIDTH_DRIFT / PAN_DRIFT windows (NEVER real tom hits or RMS_DELTA!)
        _has_stereo_only = ("WIDTH_DRIFT" in rf_text or "PAN_DRIFT" in rf_text) and not any(
            tok in rf_text for tok in ("RMS_DELTA", "FLATNESS", "CENTROID", "GRIT_DRIFT")
        )
        if not _has_stereo_only:
            return False
        _w_tok = rf_text.split("]:")[0].lstrip("[") if "]:" in rf_text else ""
        try:
            _p0, _p1 = [float(z.replace("s", "").strip()) for z in _w_tok.split("-")]
        except Exception:
            return False
        for _sp in (_dba.get("bleed_window_spans") or []):
            if len(_sp) >= 2 and (_p0 < float(_sp[1]) and _p1 > float(_sp[0])):
                return True
        return False

    _retired_rolling_by_stem: dict[str, int] = {}
    for sk_fx, frep in sorted(fx_parity_summary.items()):
        if frep.get("available") and not frep.get("passed", True):
            for mf in frep.get("missing_fx") or []:
                blocking_failures.append({
                    "stem": sk_fx,
                    "source": "CAT11_FX_PARITY",
                    "window": "full-song",
                    "gate": "Missing Audible Reference FX",
                    "measured": mf,
                    "threshold": "0 missing FX",
                })
            for ef in frep.get("excess_fx") or []:
                blocking_failures.append({
                    "stem": sk_fx,
                    "source": "CAT11_FX_EXCESS",
                    "window": "full-song",
                    "gate": "Excess Unintended FX",
                    "measured": ef,
                    "threshold": "0 excess FX",
                })
            _n_ret_fx = 0
            for rf_s in frep.get("rolling_fails") or []:
                if _is_verified_drum_bleed_stereo_fail(sk_fx, rf_s):
                    _n_ret_fx += 1
                    retired_stage1_drum_bleed_windows.append({
                        "stem": sk_fx,
                        "window": rf_s.split("]:")[0].lstrip("[") if "]:" in rf_s else "rolling-4s",
                        "measured": rf_s,
                        "reason": "VERIFIED_STAGE1_SEPARATOR_BLEED_WINDOW_CONFIRMED_BY_ORIG_MIX_COUNTERFACTUAL",
                        "cf_true_mix_bark_impact_db": (_drum_bleed_map.get(sk_fx) or {}).get("cf_true_mix_bark_impact_db"),
                    })
                    continue
                blocking_failures.append({
                    "stem": sk_fx,
                    "source": "CAT11_ROLLING_4S",
                    "window": rf_s.split("]:")[0].lstrip("[") if "]:" in rf_s else "rolling-4s",
                    "gate": "Non-Dilutable Rolling 4s RMS / Flatness / Centroid / Width / Pan / Grit Gate",
                    "measured": rf_s,
                    "threshold": "abs(RMS)<=6.0dB, Flat in [0.25,4.2], abs(Cent)<=700Hz, abs(Width)<=14%, abs(Pan)<=3.5dB, PanCorr>=0.25, abs(Grit)<=25%",
                })
            if _n_ret_fx > 0:
                _retired_rolling_by_stem[sk_fx] = _n_ret_fx
                print(
                    f"  [Stage1-DrumBleed-Audit] Retired {_n_ret_fx} verified dirty separator-bleed WIDTH/PAN rolling-4s false positive(s) on {sk_fx} "
                    f"(confirmed by untouched orig_mix counterfactual impact={(_drum_bleed_map.get(sk_fx) or {}).get('cf_true_mix_bark_impact_db'):+.3f}dB)",
                    flush=True,
                )
    for sk_c9, se in sorted(stem_audit.get("cat9_per_stem", {}).items()):
        is_drum_c9 = any(t in sk_c9.lower() for t in ("kick", "snare", "tom", "_hh", "crash", "ride", "drum", "perc", "clap", "rim", "stick"))
        if any(t in sk_c9.lower() for t in ("vocal", "harmon")):
            continue
        tm_c9 = se.get("timbre_match_pct")
        if (not is_drum_c9) and tm_c9 is not None and float(tm_c9) < 62.0:
            blocking_failures.append({
                "stem": sk_c9, "source": "CAT9_TIMBRE", "window": "full-song",
                "gate": "Category 9 Timbre Match", "measured": f"{tm_c9}%", "threshold": ">= 62.0%",
            })
        if float(se.get("max_section_rms_drift_db", 0.0)) > 4.0:
            blocking_failures.append({
                "stem": sk_c9, "source": "CAT9_SEC_DRIFT", "window": "sections",
                "gate": "Category 9 Max Section RMS Drift",
                "measured": f"{se['max_section_rms_drift_db']} dB", "threshold": "<= 4.0 dB",
            })
        _ov_rms_d = se.get("overall_rms_delta_vs_ref_db")
        if _ov_rms_d is not None and abs(float(_ov_rms_d)) > 2.50:
            blocking_failures.append({
                "stem": sk_c9, "source": "CAT9_OVERALL_RMS_BIAS", "window": "full-song",
                "gate": "Category 9 Per-Stem Mix-Level Parity vs Wet Ref",
                "measured": f"{float(_ov_rms_d):+.2f} dB", "threshold": "within +-2.50 dB",
            })
        _bw5 = se.get("bands5_wet_pct")
        _br5 = se.get("bands5_rend_pct")
        if isinstance(_bw5, list) and isinstance(_br5, list) and len(_bw5) >= 5 and len(_br5) >= 5:
            _w_air, _r_air = float(_bw5[4]), float(_br5[4])
            _w_hi, _r_hi = float(_bw5[3]) + _w_air, float(_br5[3]) + _r_air
            if _w_air >= 6.0 and _r_air < 0.22 * _w_air:
                blocking_failures.append({
                    "stem": sk_c9, "source": "CAT9_HF_AIR_COLLAPSE", "window": "full-song",
                    "gate": "Category 9 Upper-Band (4-12 kHz) Collapse vs Wet Ref",
                    "measured": f"rend={_r_air:.1f}% vs wet={_w_air:.1f}% ({_r_air / max(_w_air, 0.1):.2f}x)",
                    "threshold": ">= 0.22x of wet when wet >= 6.0% (check LPF / HF cuts!)",
                })
            elif _w_hi >= 12.0 and _r_hi < 0.45 * _w_hi:
                blocking_failures.append({
                    "stem": sk_c9, "source": "CAT9_PRESENCE_COLLAPSE", "window": "full-song",
                    "gate": "Category 9 Presence+Air (1.8-12 kHz) Collapse vs Wet Ref",
                    "measured": f"rend={_r_hi:.1f}% vs wet={_w_hi:.1f}% ({_r_hi / max(_w_hi, 0.1):.2f}x)",
                    "threshold": ">= 0.45x of wet when wet >= 12.0%",
                })
        ph_c9 = se.get("phantom_leak_energy_pct")
        if ph_c9 is not None and float(ph_c9) > 12.0:
            blocking_failures.append({
                "stem": sk_c9, "source": "CAT9_PHANTOM_LEAK", "window": "silent-ref-windows",
                "gate": "Category 9 Phantom / Extra-Note Leak",
                "measured": f"{ph_c9:.1f}%", "threshold": "<= 12.0%",
            })
        oc_c9 = se.get("onset_corr")
        if is_drum_c9 and oc_c9 is not None and float(oc_c9) < 0.45:
            blocking_failures.append({
                "stem": sk_c9, "source": "CAT9_DRUM_ONSET", "window": "full-song",
                "gate": "Category 9 Drum Onset Correlation",
                "measured": f"{oc_c9:.3f}", "threshold": ">= 0.450",
            })

    # Premaster Gate H1 (Bar-Level 1.0s Chord Fidelity) & Gate D2 (8-20 kHz Static/Sizzle)
    if premaster_h1_harmony.get("available") and not bool(premaster_h1_harmony.get("passed", True)):
        _pmh1_ex = "; ".join(f"[{w['window']}:{','.join(w['reasons'])}]" for w in (premaster_h1_harmony.get("failing_windows") or [])[:3])
        blocking_failures.append({
            "stem": "premaster_mix", "source": "PREMASTER_GATE_H1_HARMONY", "window": "full-song",
            "gate": "Premaster Gate H1 — Bar-Level (1.0s) Non-Dilutable Chord Fidelity",
            "measured": f"min_cos={premaster_h1_harmony['min_1s_chroma_cos']:.3f}, P05={premaster_h1_harmony['p05_1s_chroma_cos']:.3f}, miss={premaster_h1_harmony['missing_tone_events']}, wrong={premaster_h1_harmony['wrong_tone_events']}, m2x={premaster_h1_harmony['cross_oct_m2_events']} {_pmh1_ex}",
            "threshold": "1s cos >= 0.88 (P05 >= 0.92), 0 missing/wrong tones, 0 cross-oct M2",
        })
    if premaster_d2_hf.get("available") and not bool(premaster_d2_hf.get("passed", True)):
        _pmd2_ex = "; ".join(f"[{w['window']}:{','.join(w['reasons'])}]" for w in (premaster_d2_hf.get("failing_windows") or [])[:3])
        blocking_failures.append({
            "stem": "premaster_mix", "source": "PREMASTER_GATE_D2_HF_SIZZLE", "window": "full-song",
            "gate": "Premaster Gate D2 — High-Frequency Static & Sizzle Parity (8-20 kHz)",
            "measured": f"10-20k={premaster_d2_hf['worst_10_20k_excess_db']:+.1f}dB, B17-23={premaster_d2_hf['worst_active_bark17_23_db']:+.1f}dB, flat={premaster_d2_hf['worst_hf_flat_ratio']:.2f}x, spk={premaster_d2_hf['worst_hf_spike_ratio']:.2f}x {_pmd2_ex}",
            "threshold": "10-20k <= +2.5dB, active B17-23 <= +9.0dB, HF flat <= 1.35x, d2 spikes <= 1.30x",
        })

    # Pre-Render Gate H3 — MIDI Velocity Collapse & Chord-Recall Regression Gate
    for _sk_h3, _h3r in sorted(midi_sanity_h3_reports.items()):
        if _h3r.get("available") and not bool(_h3r.get("passed", True)):
            blocking_failures.append({
                "stem": _sk_h3, "source": "GATE_H3_MIDI_SANITY", "window": "pre-render",
                "gate": "Gate H3 — Pre-Render MIDI Velocity-Collapse & Chord-Recall Guard",
                "measured": "; ".join(_h3r.get("reasons") or []),
                "threshold": "vel<=20 <= 3.0% (perc/keys/bass/synth) & chord recall drop <= 20.0% vs orig.bak",
            })

    # Anti-Goodhart Dry-VST Gate: Audit raw 01_dry_vst clicks (Gate D1) + pre-dynamic-FX 02_static_filter_eq chords (Gate H1)!
    # (Already executed concurrently inside Unified QA Dispatch above — zero extra wall-clock wait!)
    print("\n=== ANTI-GOODHART DRY-VST AUDIT (BEFORE DYNAMIC POST-FX: GATE D1 CLICKS + GATE H1 CHORDS) ===", flush=True)
    dry_vst_audit: dict[str, Any] = {}
    for _sk_dv in _dv_keys:
        _dv_d1, _dv_h1 = _dv_res[_sk_dv]
        dry_vst_audit[_sk_dv] = {"gate_d1_step_clicks": _dv_d1, "gate_h1_bar_harmony": _dv_h1}
        _dv_ok = bool(_dv_d1["passed"]) and bool(_dv_h1.get("passed", True))
        print(
            f"  [{'PASS' if _dv_ok else 'FAIL'}] {_sk_dv:26s} | DryD1 excess={_dv_d1['excess_clicks']} "
            f"(rend={_dv_d1['rend_clicks']}, ref={_dv_d1['ref_clicks']})"
            + (f" | DryH1 minCos={_dv_h1['min_1s_chroma_cos']:.3f} miss={_dv_h1['missing_tone_events']} wrong={_dv_h1['wrong_tone_events']} m2x={_dv_h1['cross_oct_m2_events']}" if _dv_h1.get("available") else ""),
            flush=True,
        )
        if not _dv_d1["passed"]:
            blocking_failures.append({
                "stem": _sk_dv, "source": "ANTI_GOODHART_DRY_VST_D1", "window": "dry-vst",
                "gate": "Anti-Goodhart Dry-VST Gate D1 — Pre-FX Step-Discontinuity Clicks",
                "measured": f"excess={_dv_d1['excess_clicks']} (rend={_dv_d1['rend_clicks']}, ref={_dv_d1['ref_clicks']}, max_step={_dv_d1['max_excess_step_amp']:.4f})",
                "threshold": "excess_step_clicks == 0 on raw 01_dry_vst BEFORE post-FX",
            })
        if _dv_h1.get("available") and not bool(_dv_h1.get("passed", True)):
            _dvh1_ex = "; ".join(f"[{w['window']}:{','.join(w['reasons'])}]" for w in (_dv_h1.get("failing_windows") or [])[:3])
            blocking_failures.append({
                "stem": _sk_dv, "source": "ANTI_GOODHART_DRY_VST_H1", "window": "dry-vst",
                "gate": "Anti-Goodhart Dry-VST Gate H1 — Pre-FX Bar-Level Chord Fidelity",
                "measured": f"min_cos={_dv_h1['min_1s_chroma_cos']:.3f} (P05={_dv_h1['p05_1s_chroma_cos']:.3f}), miss={_dv_h1['missing_tone_events']}, wrong={_dv_h1['wrong_tone_events']}, m2x={_dv_h1['cross_oct_m2_events']} {_dvh1_ex}",
                "threshold": "1s cos >= 0.72 (P05 >= 0.80), 0 dropped/wrong chord tones, 0 cross-oct M2 on 02_static_filter_eq BEFORE dynamic FX",
            })
            # Guaranteed deterministic pure-harmonic MIDI-truth probe whenever Dry-VST Gate H1 fails
            # and AutoSFZ either did not run or did not pass cleanly — separates MIDI truth from VST overtone coloration!
            _cur_neu = neutral_sfz_h1_by_stem.get(_sk_dv) or {}
            _cur_neu_ok = bool(_cur_neu.get("passed")) and int(_cur_neu.get("wrong", 0)) == 0 and int(_cur_neu.get("m2x", 0)) == 0
            if not _cur_neu_ok:
                try:
                    _neu_mp = calibrated_midi_map.get(_sk_dv)
                    if _neu_mp is None:
                        _tr_neu = next((t for t in recipe.get("tracks", []) if str(t.get("key") or "") == _sk_dv), None)
                        if _tr_neu and _tr_neu.get("midi"):
                            _neu_mp = handoff / _tr_neu["midi"]
                    _neu_ref_st = stems_ref.get(_sk_dv)
                    if _neu_mp is not None and Path(_neu_mp).is_file() and _neu_ref_st is not None:
                        _mn_neu_r = amp.parse_midi_notes(Path(_neu_mp))
                        _mn_neu = _mn_neu_r[0] if isinstance(_mn_neu_r, tuple) else _mn_neu_r
                        if _mn_neu:
                            _neu_ct_sk = float(pre_tune_cents_by_stem.get(_sk_dv, tun_ct_global if tun_ct_engaged else 0.0))
                            _neu_a4_sk = float(440.0 * (2.0 ** (_neu_ct_sk / 1200.0))) if abs(_neu_ct_sk) >= 8.0 else None
                            # REDUCTION_OK: axis=stereo_to_mono_for_h1_probe | risk=anti_phase_cancel | preserved=matches_worker_dry_vst_audit_mono_input_1to1
                            _neu_ref_m = np.asarray(_neu_ref_st[:n_samples], dtype=np.float32).mean(axis=1)
                            _neu_mix_m = np.asarray(orig_mix[:n_samples], dtype=np.float32).mean(axis=1)
                            _neu_probe = _audit_neutral_harmonic_midi_h1(
                                _neu_ref_m, _mn_neu, RATE,
                                ref_mix_mono=_neu_mix_m,
                                is_bass=("bass" in _sk_dv.lower()),
                                a4_ref_hz=_neu_a4_sk,
                            )
                            neutral_sfz_h1_by_stem[_sk_dv] = _neu_probe
                            print(
                                f"  [Neutral-MIDI-H1] {_sk_dv:24s} | {'PASS' if _neu_probe.get('passed') else 'FAIL'} | "
                                f"minCos={_neu_probe.get('min_cos', 0.0):.3f} P05={_neu_probe.get('p05', 0.0):.3f} "
                                f"miss={_neu_probe.get('miss', 0)} wrong={_neu_probe.get('wrong', 0)} m2x={_neu_probe.get('m2x', 0)}",
                                flush=True,
                            )
                except Exception as _neu_exc:
                    print(f"  [Neutral-MIDI-H1] WARN {_sk_dv}: {_neu_exc}", flush=True)

    # Anti-Goodhart Post-FX Work-Budget Gate: blocks surgical rescue FX (`P95 |gain_db| > 12 dB` or `smooth_ms < 15 ms`)!
    print("\n=== ANTI-GOODHART POST-FX WORK-BUDGET AUDIT (P95 |GAIN| <= 12.0 dB & SMOOTH >= 15.0 ms) ===", flush=True)
    fx_budget_audit_summary: dict[str, Any] = {}
    for _sk_fb, _fb_list in sorted(fx_budget_by_stem.items()):
        _fb_fails: list[str] = []
        for _fbe in (_fb_list or []):
            _mod = str(_fbe.get("module", "fx"))
            _p95g = float(_fbe.get("p95_abs_gain_db", 0.0))
            _smms = float(_fbe.get("smooth_ms", 99.0))
            if _p95g > 12.0:
                _fb_fails.append(f"{_mod}:P95|gain|={_p95g:.1f}dB>12.0dB")
            if _smms < 15.0:
                _fb_fails.append(f"{_mod}:smooth={_smms:.1f}ms<15.0ms")
        fx_budget_audit_summary[_sk_fb] = {"passed": len(_fb_fails) == 0, "entries": _fb_list, "violations": _fb_fails}
        _sum_txt = ", ".join(f"{e.get('module')}(P95={e.get('p95_abs_gain_db')}dB,sm={e.get('smooth_ms')}ms)" for e in (_fb_list or []))
        print(f"  [{'PASS' if not _fb_fails else 'FAIL'}] {_sk_fb:26s} | {_sum_txt or 'none'}", flush=True)
        for _fv in _fb_fails:
            blocking_failures.append({
                "stem": _sk_fb, "source": "ANTI_GOODHART_FX_BUDGET", "window": "post-fx",
                "gate": "Anti-Goodhart FX Work-Budget Gate (UPSTREAM_PATCH_OR_MIDI_DEFECT)",
                "measured": _fv,
                "threshold": "P95 |gain_db| <= 12.0 dB AND smooth_ms >= 15.0 ms (fix patch/MIDI, not surgical FX!)",
            })

    # Fail-Closed Stage 2 + Independent Cross-Regime 1-Instrument-Per-Track Purity Gate (Corpus Poisoning Guard!)
    _s2_purity_audit = manifest.get("instrument_purity_audit") or {}
    _s2_purity_passed = _s2_purity_audit.get("overall_purity_passed")
    _s2_impure_list = [
        str(hs.get("slug") or "unknown")
        for hs in ((_s2_purity_audit.get("harmonic_stems") or []) + (_s2_purity_audit.get("backing_vocal_stems") or []))
        if isinstance(hs, dict) and (hs.get("pure") is False)
    ]
    if _s2_purity_passed is False or len(_s2_impure_list) > 0:
        print(
            f"\n=== [FAIL] STAGE 2 1-INSTRUMENT-PER-TRACK PURITY GATE: "
            f"{len(_s2_impure_list)} impure fused stem(s): {', '.join(_s2_impure_list)} ===",
            flush=True,
        )
        for _imp_slug in (_s2_impure_list or ["stage2_harmonic"]):
            blocking_failures.append({
                "stem": _imp_slug,
                "source": "STAGE2_INSTRUMENT_PURITY",
                "window": "full-song",
                "gate": "Stage 2 Dual-Axis 1-Instrument-Per-Track Purity Gate (Multi-Instrument Fusion Guard)",
                "measured": f"overall_purity_passed={_s2_purity_passed}, impure_stem={_imp_slug}",
                "threshold": "Every harmonic stem must pass Dual-Axis Purity (sequential + simultaneous) with zero waivers",
            })

    # Independent downstream cross-window timbre-fusion audit on melodic `stems_ref` (catches legacy/stale handoffs too!)
    _downstream_fusion_suspects: list[str] = []
    _s2_is_v2_pure = (_s2_purity_audit.get("schema_version") == "dual_axis_purity_v2") and (_s2_purity_passed is True)
    try:
        from scipy.signal import stft as _stft_pf
        _BARK_E_PF = np.array([20, 100, 200, 300, 400, 510, 630, 770, 920, 1080, 1270, 1480, 1720, 2000, 2320, 2700, 3150, 3700, 4400, 5300, 6400, 7700, 9500, 12000, 15500], dtype=np.float64)
        for _tr_pf in recipe.get("tracks", []):
            _tk_pf = str(_tr_pf.get("key", ""))
            if not _tk_pf or ("bass" in _tk_pf.lower()) or (_tk_pf not in stems_ref):
                continue
            _rm_pf = 0.5 * (stems_ref[_tk_pf][:n_samples, 0] + stems_ref[_tk_pf][:n_samples, 1])
            _win_pf = int(4.0 * RATE)
            _hop_pf = int(2.0 * RATE)
            if len(_rm_pf) < _win_pf * 3:
                continue
            _w_vecs, _w_cents, _w_flux = [], [], []
            _rms_list = [float(20.0 * math.log10(math.sqrt(float(np.mean(_rm_pf[s : s + _win_pf] ** 2)) + 1e-16))) for s in range(0, len(_rm_pf) - _win_pf + 1, _hop_pf)]
            _aud_db = [d for d in _rms_list if d > -60.0]
            if len(_aud_db) < 4:
                continue
            _thr_pf = max(-50.0, float(np.percentile(_aud_db, 95)) - 18.0)
            for _wi_pf, _db_pf in enumerate(_rms_list):
                if _db_pf < _thr_pf:
                    continue
                _s0_pf = _wi_pf * _hop_pf
                _seg_pf = _rm_pf[_s0_pf : _s0_pf + _win_pf].astype(np.float32)
                _f_pf, _, _Z_pf = _stft_pf(_seg_pf, fs=RATE, nperseg=2048, noverlap=1024)
                _P_pf = (_Z_pf.real ** 2 + _Z_pf.imag ** 2).astype(np.float64)
                _ps = _P_pf.mean(axis=1) + 1e-16
                _bv = np.array([_ps[(_f_pf >= _BARK_E_PF[bi]) & (_f_pf < _BARK_E_PF[bi + 1])].sum() for bi in range(24)], dtype=np.float64)
                _bv_l = np.log1p(_bv / (float(np.sum(_bv)) + 1e-14) * 100.0)
                _bv_l /= (float(np.linalg.norm(_bv_l)) + 1e-12)
                _cent_w = float(np.sum(_f_pf * _ps) / (np.sum(_ps) + 1e-14))
                _e20 = np.sqrt(np.mean(_seg_pf[: (len(_seg_pf) // 882) * 882].reshape(-1, 882).astype(np.float64) ** 2, axis=1) + 1e-14)
                _flx_w = float(np.mean(np.maximum(0.0, np.diff(_e20))) / (float(np.mean(_e20)) + 1e-9))
                _w_vecs.append(_bv_l)
                _w_cents.append(_cent_w)
                _w_flux.append(_flx_w)
            if len(_w_vecs) >= 4:
                _V_pf = np.vstack(_w_vecs)
                _S_pf = _V_pf @ _V_pf.T
                _min_cos_pf = float(np.percentile(_S_pf[np.triu_indices(len(_V_pf), k=2)], 5))
                _cent_r_pf = float(np.percentile(_w_cents, 90) / max(float(np.percentile(_w_cents, 10)), 40.0))
                _flux_r_pf = float(np.percentile(_w_flux, 90) / max(float(np.percentile(_w_flux, 10)), 0.02))
                if (_min_cos_pf < 0.62) and (_cent_r_pf >= 2.15) and (_flux_r_pf >= 2.40):
                    _downstream_fusion_suspects.append(
                        f"{_tk_pf}(barkCosP05={_min_cos_pf:.2f},centR={_cent_r_pf:.2f}x,fluxR={_flux_r_pf:.2f}x)"
                    )
    except Exception:
        pass
    if _downstream_fusion_suspects and not _s2_is_v2_pure:
        print(
            f"  [CorpusGuard-FusionSuspect] Unverified multi-instrument spread detected: {', '.join(_downstream_fusion_suspects)}",
            flush=True,
        )

    # Auxiliary telemetry summary (no noisy WARN-tile hard blocks — real harmony/tuning/clicks are
    # strictly enforced by Dry-VST D1/H1, per-tile Gate D1/14/16/D2, Cat 12, and Premaster Mix gates!)
    harmonic_warn_counts: dict[str, int] = {}
    hf_or_click_warn_count = 0

    # Helper to compute cryptographic SHA-256 provenance manifest (`dataset_record.json`) + GOLD/SILVER/QUARANTINE tier
    def _sha256_file_rh(path_f: Path) -> str | None:
        if not path_f.is_file():
            return None
        _hh = hashlib.sha256()
        with path_f.open("rb") as _fh:
            while True:
                _ch = _fh.read(1 << 20)
                if not _ch:
                    break
                _hh.update(_ch)
        return _hh.hexdigest()

    def _write_dataset_record(
        *,
        commercial_wav_p: Path | None,
        master_passed_flag: bool,
        study_bundle_p: Path | None,
    ) -> dict[str, Any]:
        # Energy & waveform consistency check: sum(stems_rendered) vs premaster_out
        _raw_sum_p = np.zeros((n_samples, 2), dtype=np.float64)
        for _sk_p, _arr_p in stems_rendered.items():
            _raw_sum_p += _arr_p[:n_samples]
        _rs_pk = float(np.max(np.abs(_raw_sum_p)))
        _rs_norm = _raw_sum_p * (0.85 / _rs_pk) if _rs_pk > 0.85 else _raw_sum_p
        _rms_sum = float(np.sqrt(np.mean(_rs_norm ** 2) + 1e-18))
        _rms_pm = float(np.sqrt(np.mean(premaster_out[:n_samples] ** 2) + 1e-18))
        _rms_delta_db = round(float(20.0 * np.log10((_rms_pm + 1e-12) / (_rms_sum + 1e-12))), 2)
        _corr_pm = float(np.corrcoef(_rs_norm.mean(axis=1), premaster_out[:n_samples].mean(axis=1))[0, 1]) if _rms_sum > 1e-7 else 0.0
        _prov_consistent = (abs(_rms_delta_db) <= 4.0) and (_corr_pm >= 0.80) and premaster_wav.is_file()

        _midi_hashes: dict[str, str | None] = {}
        _eff_dr_h = calibrated_midi_map.get("__drums__") or ((handoff / drum_midi_rel) if drum_midi_rel else None)
        if drum_midi_rel and _eff_dr_h is not None and _eff_dr_h.is_file():
            _midi_hashes[drum_midi_rel] = _sha256_file_rh(_eff_dr_h)
        for _dk_h, _dcfg_h in (((recipe.get("drums") or {}).get("tracks") or {}).items()):
            if isinstance(_dcfg_h, dict) and _dcfg_h.get("midi"):
                _eff_dk_h = _resolve_drum_piece_midi_path(
                    str(_dk_h), _dcfg_h, recipe.get("drums") or {}, handoff, calibrated_midi_map,
                )
                if _eff_dk_h is not None and _eff_dk_h.is_file():
                    _midi_hashes[str(_dcfg_h["midi"])] = _sha256_file_rh(_eff_dk_h)
        for _tr_p in recipe.get("tracks", []):
            _eff_mp_h = calibrated_midi_map.get(_tr_p.get("key", "")) or ((handoff / _tr_p["midi"]) if _tr_p.get("midi") else None)
            if _tr_p.get("midi") and _eff_mp_h is not None and _eff_mp_h.is_file():
                _midi_hashes[_tr_p["midi"]] = _sha256_file_rh(_eff_mp_h)
        for _ap_h in recipe.get("audio_passthrough", []):
            _vm_rel = _ap_h.get("midi")
            if _vm_rel and (handoff / _vm_rel).is_file():
                _midi_hashes[_vm_rel] = _sha256_file_rh(handoff / _vm_rel)
        _vox_expr_hashes: dict[str, str | None] = {}
        _sft_hashes: dict[str, str | None] = {}
        if study_bundle_p is not None:
            _ve_dir_h = Path(study_bundle_p) / "midi_llm_training" / "vocal_expression"
            if _ve_dir_h.is_dir():
                for _vef in sorted(_ve_dir_h.iterdir()):
                    if _vef.is_file():
                        _vox_expr_hashes[_vef.name] = _sha256_file_rh(_vef)
            _ml_dir_h = Path(study_bundle_p) / "midi_llm_training"
            for _sft_fn in ("midi_llm_sft_records.jsonl", "midi_llm_compositional_sft.jsonl", "combined_gm_for_amt.mid"):
                if (_ml_dir_h / _sft_fn).is_file():
                    _sft_hashes[_sft_fn] = _sha256_file_rh(_ml_dir_h / _sft_fn)
        _dry_hashes = {w.name: _sha256_file_rh(w) for w in sorted((out_dir / "stems_dry_vst").glob("*.wav"))} if (out_dir / "stems_dry_vst").is_dir() else {}
        _rend_hashes = {w.name: _sha256_file_rh(w) for w in sorted(stems_out_dir.glob("*.wav"))} if stems_out_dir.is_dir() else {}

        _tier_reasons: list[str] = []
        _bypassed = bool(getattr(args, "allow_failing_stems", False)) or bool(getattr(args, "no_refine", False))
        if _bypassed:
            _tier_reasons.append("BYPASS_FLAG_USED")
        if _s2_purity_passed is False or len(_s2_impure_list) > 0:
            _tier_reasons.append(f"STAGE2_IMPURE_MULTI_INSTRUMENT_STEMS({','.join(_s2_impure_list) or 'fail'})")
        if _downstream_fusion_suspects and not _s2_is_v2_pure:
            _tier_reasons.append(f"DOWNSTREAM_MULTI_INSTRUMENT_FUSION_SUSPECT({','.join(_downstream_fusion_suspects)})")
        if len(blocking_failures) > 0:
            _tier_reasons.append(f"BLOCKING_FAILURES({len(blocking_failures)})")
        if not master_passed_flag:
            _tier_reasons.append("MASTER_GATE_NOT_PASSED")
        if not _prov_consistent:
            _tier_reasons.append(f"PROVENANCE_MISMATCH(rms_delta={_rms_delta_db}dB,corr={_corr_pm:.3f})")

        _tot_harm_warns = sum(harmonic_warn_counts.values())
        if _tier_reasons:
            _tier = "QUARANTINE"
        elif _tot_harm_warns == 0 and hf_or_click_warn_count == 0:
            _tier = "GOLD"
        else:
            _tier = "SILVER"
            if _tot_harm_warns > 0:
                _tier_reasons.append(f"HARMONIC_WARNS({_tot_harm_warns})")
            if hf_or_click_warn_count > 0:
                _tier_reasons.append(f"HF_OR_CLICK_WARNS({hf_or_click_warn_count})")

        _training_adm = compute_training_admission(
            list(deep_diag_reports.keys()),
            blocking_failures,
            deep_diag_reports,
            bypassed=_bypassed,
            stage2_purity_passed=_s2_purity_passed,
            stage2_impure_stems=_s2_impure_list,
            provenance_consistent=_prov_consistent,
            dry_vst_audit=dry_vst_audit,
            neutral_sfz_h1_by_stem=neutral_sfz_h1_by_stem,
        )
        _rec = {
            "schema_version": "dataset_record_v2",
            "song_slug": song_slug,
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "admission_tier": _tier,
            "tier_reasons": _tier_reasons,
            "training_admission": _training_adm,
            "stage2_purity_passed": _s2_purity_passed,
            "stage2_purity_schema": _s2_purity_audit.get("schema_version"),
            "stage2_impure_stems": _s2_impure_list,
            "downstream_fusion_suspects": _downstream_fusion_suspects,
            "provenance_consistent": _prov_consistent,
            "stems_to_premaster_rms_delta_db": _rms_delta_db,
            "stems_to_premaster_corr": round(_corr_pm, 4),
            "blocking_failure_count": len(blocking_failures),
            "harmonic_warn_counts": harmonic_warn_counts,
            "hf_or_click_warn_count": hf_or_click_warn_count,
            "master_all_passed": bool(master_passed_flag),
            "hashes": {
                "original_mix_wav": _sha256_file_rh(orig_mix_path),
                "recipe_json": _sha256_file_rh(work_dir / f"{song_slug}_live_effective_recipe.json"),
                "midis": _midi_hashes,
                "vocal_expression_and_lyrics": _vox_expr_hashes,
                "midi_llm_sft_packs": _sft_hashes,
                "stems_dry_vst": _dry_hashes,
                "stems_rendered": _rend_hashes,
                "premaster_stereo_wav": _sha256_file_rh(premaster_wav),
                "commercial_master_wav": _sha256_file_rh(commercial_wav_p) if commercial_wav_p else None,
                "stem_gate_audit_json": _sha256_file_rh(out_dir / "stem_gate_audit.json"),
                "premaster_mix_audit_json": _sha256_file_rh(out_dir / "premaster_mix_audit.json"),
                "master_gate_audit_json": _sha256_file_rh(out_dir / "master_gate_audit.json"),
                "commercial_master_qa_json": _sha256_file_rh(commercial_wav_p.with_suffix(".qa.json")) if commercial_wav_p else None,
                "fx_budget_audit_json": _sha256_file_rh(fx_budget_path),
            },
        }
        _tmp_ds = out_dir / "dataset_record.json.tmp"
        _tmp_ds.write_text(json.dumps(_rec, indent=2) + "\n", encoding="utf-8")
        _tmp_ds.replace(out_dir / "dataset_record.json")
        if study_bundle_p is not None and Path(study_bundle_p).is_dir():
            shutil.copy2(out_dir / "dataset_record.json", Path(study_bundle_p) / "dataset_record.json")
        return _rec

    tier2_perceptual_by_stem: dict[str, Any] = {}
    _t2_vals: list[float] = []
    # Step 5 — Real Perceptual Music-Timbre & Articulation Audit (`MERT-v1-95M` + MFCC + H1..H6 + 25 ms Onset Flux):
    # Evaluates every rendered stem directly against its real reference stem so thin/glassy/granular stems
    # cannot hide behind time-averaged PSD metrics!
    _t2_mert_map: dict[str, dict[str, float]] = {}
    try:
        import perceptual_timbre_pro as _ptp_t2
        _t2_keys = [
            _k for _k in sorted(deep_diag_reports.keys())
            if _k in stems_rendered and _k in stems_ref
        ]
        if _t2_keys:
            # Batch-encode all rendered + ref active excerpts in ONE GPU MERT-v1-95M pass (< 1.5 s total!)
            _rnd_list_t2 = [stems_rendered[_k] for _k in _t2_keys]
            _ref_list_t2 = [stems_ref[_k] for _k in _t2_keys]
            _embs_all_t2 = _ptp_t2.encode_mert_batch(_ref_list_t2 + _rnd_list_t2, sr=RATE, max_sec=10.0)
            _n_t2k = len(_t2_keys)
            for _idx_t2, _k_t2 in enumerate(_t2_keys):
                _m_cos = (
                    float(np.clip(float(np.dot(_embs_all_t2[_idx_t2], _embs_all_t2[_n_t2k + _idx_t2])), -1.0, 1.0))
                    if (_embs_all_t2 is not None and len(_embs_all_t2) == 2 * _n_t2k)
                    else None
                )
                _t2_mert_map[_k_t2] = _ptp_t2.compute_perceptual_timbre_metrics(
                    stems_rendered[_k_t2], stems_ref[_k_t2], sr=RATE, mert_cos=_m_cos, use_mert=False,
                )
    except Exception as _t2_exc:
        print(f"  [Tier2-Perceptual] WARN MERT batch skipped ({_t2_exc})", flush=True)

    for _sk_t2, _drep_t2 in sorted(deep_diag_reports.items()):
        _se_t2 = (stem_audit.get("cat9_per_stem") or {}).get(_sk_t2) or {}
        _tm_t2 = _se_t2.get("timbre_match_pct")
        _bk_t2 = [
            float((tl.get("modality_21_bark_perceptual") or {}).get("audible_right_excess_pct", 0.0))
            for tl in (_drep_t2.get("tiles") or [])
            if tl.get("status") != "SILENT_OK"
        ]
        _bk_mean = float(np.mean(_bk_t2)) if _bk_t2 else 0.0
        if _sk_t2 in _t2_mert_map:
            _pm_t2 = _t2_mert_map[_sk_t2]
            _p_sc = round(float(_pm_t2["perceptual_score_0_100"]), 2)
            tier2_perceptual_by_stem[_sk_t2] = {
                "score": _p_sc,
                "mert_cos": float(_pm_t2["mert_cos"]),
                "mfcc_cos": float(_pm_t2["mfcc_cos"]),
                "harm_sim": float(_pm_t2["harm_sim"]),
                "harm_l1_db": float(_pm_t2["harm_l1_db"]),
                "onset_r": float(_pm_t2["onset_r"]),
                "timbre_match_pct": _tm_t2,
                "mean_bark_right_excess_pct": round(_bk_mean, 2),
                "source": "mert_v1_95m_pro" if float(_pm_t2["mert_cos"]) >= -0.5 else "mfcc_harm_onset_pro",
            }
            _t2_vals.append(_p_sc)
            continue
        _t2_obj = (
            _drep_t2.get("tier2_perceptual")
            or _drep_t2.get("tier2_perceptual_score")
            or _drep_t2.get("perceptual_score")
        )
        if isinstance(_t2_obj, dict):
            _sc = _t2_obj.get("score")
            if _sc is None:
                _sc = _t2_obj.get("mean_score")
            if _sc is None:
                _sc = _t2_obj.get("overall_score")
            tier2_perceptual_by_stem[_sk_t2] = _json_safe_rh(_t2_obj)
            if _sc is not None:
                _t2_vals.append(float(_sc))
        elif isinstance(_t2_obj, (int, float, np.floating, np.integer)):
            _fsc = round(float(_t2_obj), 2)
            tier2_perceptual_by_stem[_sk_t2] = {"score": _fsc}
            _t2_vals.append(_fsc)
        else:
            _tile_t2s: list[float] = []
            for _tl_t2 in (_drep_t2.get("tiles") or []):
                if _tl_t2.get("status") == "SILENT_OK":
                    continue
                _tv = _tl_t2.get("tier2_perceptual_score")
                if _tv is None and isinstance(_tl_t2.get("tier2_perceptual"), dict):
                    _tv = _tl_t2["tier2_perceptual"].get("score")
                if _tv is None:
                    _tv = _tl_t2.get("perceptual_score")
                if isinstance(_tv, (int, float, np.floating, np.integer)):
                    _tile_t2s.append(float(_tv))
            if _tile_t2s:
                _m_t2 = round(float(np.mean(_tile_t2s)), 2)
                tier2_perceptual_by_stem[_sk_t2] = {
                    "score": _m_t2,
                    "min_tile_score": round(float(min(_tile_t2s)), 2),
                    "n_active_tiles": len(_tile_t2s),
                }
                _t2_vals.append(_m_t2)
            else:
                _est_sc = round(
                    float(
                        np.clip(
                            (float(_tm_t2) if _tm_t2 is not None else 85.0) * 0.6
                            + max(0.0, 100.0 - 2.5 * _bk_mean) * 0.4,
                            0.0,
                            100.0,
                        )
                    ),
                    2,
                )
                tier2_perceptual_by_stem[_sk_t2] = {
                    "score": _est_sc,
                    "timbre_match_pct": _tm_t2,
                    "mean_bark_right_excess_pct": round(_bk_mean, 2),
                    "source": "fallback_cat9_bark",
                }
                _t2_vals.append(_est_sc)
    tier2_perceptual_scores = {
        "mean_score": round(float(np.mean(_t2_vals)), 2) if _t2_vals else None,
        "by_stem": tier2_perceptual_by_stem,
    }
    if tier2_perceptual_by_stem:
        print(
            f"  [Tier2-Perceptual] Mean MERT/MFCC/Onset Score = {tier2_perceptual_scores['mean_score']} / 100 "
            f"({len(tier2_perceptual_by_stem)} stems):",
            flush=True,
        )
        for _sk_p, _pv in sorted(tier2_perceptual_by_stem.items()):
            if "mert_cos" in _pv:
                print(
                    f"    {_sk_p:28s} | score={_pv['score']:5.1f}/100 | mert={_pv['mert_cos']:+.3f} "
                    f"mfcc={_pv['mfcc_cos']:+.3f} hL1={_pv['harm_l1_db']:4.1f}dB onset={_pv['onset_r']:+.3f}",
                    flush=True,
                )

    _hybrid_sga_summary = {
        "contract_version": (hybrid_step3_audit.get("contract") or {}).get("contract_version"),
        "melodic_midi_source": melodic_midi_source,
        "b4_model_variant": b4_model_variant,
        "b4_decode_mode": b4_decode_mode,
        "step3_patch_retrieval_enabled": bool(step3_patch_retrieval),
        "step3_patch_retrieval_adopted_stems": [
            _sk for _sk, _sv in sorted(step3_patch_retrieval_reports.items())
            if isinstance(_sv, dict) and _sv.get("any_adopted")
        ],
        "frozen_pins_pre_eq_post": hybrid_step3_audit.get("frozen_pins_pre_eq_post"),
        "frozen_pins_verified_count": hybrid_step3_audit.get("frozen_pins_verified_count"),
        "peak_cuda_vram_gb": hybrid_step3_audit.get("peak_cuda_vram_gb"),
        "nonfinite_total": hybrid_step3_audit.get("nonfinite_total"),
        "mix_bus_comp_premaster_caution": (hybrid_step3_audit.get("mix_bus_comp_premaster_k2") or {}).get("recommended_bus_comp_caution"),
        "by_stem": {
            _hk: {
                "b4_notes": (_hv.get("b4_transcription") or {}).get("n_events"),
                "sub_f1_lt29_delegated": (_hv.get("b4_transcription") or {}).get("sub_f1_lt29_delegated"),
                "step3_insert_top": (_hv.get("step3_summary") or {}).get("insert_fam_top"),
                "step3_bus_rt60_s": (_hv.get("step3_summary") or {}).get("bus_rt60_s"),
                "drive_guard_status": (_hv.get("drive_guard_active") or {}).get("status"),
                "drive_guard_abstain": (_hv.get("drive_guard_active") or {}).get("abstain_pitch_mismatch"),
                "fx_invert_drive_guard_action": _hv.get("fx_invert_drive_guard_action"),
                "velocity_policy": (_hv.get("velocity_policy") or {}).get("policy"),
            }
            for _hk, _hv in sorted(hybrid_step3_by_stem.items())
            if isinstance(_hv, dict)
        },
        "audit_json": str(out_dir / "hybrid_step3_audit.json"),
    }

    stem_gate_audit = {
        "overall_status": "PASS" if len(blocking_failures) == 0 else "BLOCKED_STEM_GATE_FAIL",
        "blocking_failure_count": len(blocking_failures),
        "allow_failing_stems_override": bool(getattr(args, "allow_failing_stems", False)),
        "channel_strip_mode": channel_strip_mode,
        "song_duration_s": round(song_dur_s, 2),
        "mix_opt_report": _json_safe_rh(mix_opt_report),
        "tier2_perceptual_scores": tier2_perceptual_scores,
        "hybrid_b4_step3": _hybrid_sga_summary,
        "full_song_assertions": full_song_assertions,
        "recipe_completeness": recipe_completeness,
        "cross_stem_harmony_tuning": cross_stem_audit,
        "midi_sanity_h3": midi_sanity_h3_reports,
        "dry_vst_audit": dry_vst_audit,
        "neutral_sfz_h1_audit": neutral_sfz_h1_by_stem,
        "fx_budget_audit": fx_budget_audit_summary,
        "harmonic_warn_counts": harmonic_warn_counts,
        "mid_side_stereo_audit": {
            "premaster": premaster_mid_side,
            "by_stem": stem_mid_side_audits,
        },
        "true_mix_residual_bridge": true_mix_residual_bridge,
        "retired_stage1_drum_bleed_windows": retired_stage1_drum_bleed_windows,
        "premaster_mix_audit": {
            "passed": pm_passed,
            "cat1_7_hard_fail_count": len(pm_hard_fails),
            "rolling_4s_passed": bool(premaster_rolling.get("passed", False)),
            "missing_instrument_passed": bool(premaster_missing.get("passed", False)),
            "mid_side_stereo_passed": bool(premaster_mid_side.get("passed", True)),
            "worst_bark_left_missing_pct": premaster_missing.get("worst_bark_left_missing_pct"),
            "worst_midrange_left_missing_pct": premaster_missing.get("worst_midrange_left_missing_pct"),
            "worst_4s_rms_abs_db": premaster_rolling.get("worst_4s_rms_abs_db"),
            "worst_4s_band_db": premaster_rolling.get("worst_4s_band_db"),
            "worst_4s_phase_corr": premaster_rolling.get("worst_4s_phase_corr"),
            "report_json": str(out_dir / "premaster_mix_audit.json"),
        },
        "per_stem_summary": {
            sk_s: {
                "coverage_pct": deep_diag_reports[sk_s]["coverage_pct"],
                "visual_span_s": deep_diag_reports[sk_s].get("visual_span_s", round(song_dur_s, 2)),
                "tiles_passed": deep_diag_reports[sk_s]["passed_tiles"],
                "tiles_active": deep_diag_reports[sk_s]["active_tiles"],
                "tiles_failed": deep_diag_reports[sk_s]["failed_tiles"],
                "total_hard_fails": deep_diag_reports[sk_s]["total_hard_fails"],
                "fx_rolling_passed": (
                    bool((fx_parity_summary.get(sk_s) or {}).get("passed", True))
                    or (
                        not (fx_parity_summary.get(sk_s) or {}).get("missing_fx")
                        and not (fx_parity_summary.get(sk_s) or {}).get("excess_fx")
                        and len((fx_parity_summary.get(sk_s) or {}).get("rolling_fails") or []) <= int(_retired_rolling_by_stem.get(sk_s, 0))
                    )
                ),
                "retired_drum_bleed_windows": int(_retired_rolling_by_stem.get(sk_s, 0)),
                "mid_side_stereo_audit": stem_mid_side_audits.get(sk_s),
                "overall": "PASS" if (
                    deep_diag_reports[sk_s]["failed_tiles"] == 0
                    and (
                        bool((fx_parity_summary.get(sk_s) or {}).get("passed", True))
                        or (
                            not (fx_parity_summary.get(sk_s) or {}).get("missing_fx")
                            and not (fx_parity_summary.get(sk_s) or {}).get("excess_fx")
                            and len((fx_parity_summary.get(sk_s) or {}).get("rolling_fails") or []) <= int(_retired_rolling_by_stem.get(sk_s, 0))
                        )
                    )
                ) else "FAIL",
            }
            for sk_s in sorted(deep_diag_reports.keys())
        },
        "blocking_failures": blocking_failures,
    }
    (out_dir / "stem_gate_audit.json").write_text(json.dumps(stem_gate_audit, indent=2), encoding="utf-8")

    # Canonical Structured Inspection Report (`inspection_report.md`):
    # Emits 100% FULL-SONG diagnostic visuals, non-dilutable window gate tables, per-second L/R RMS profiles,
    # and clickable full-song + musical-section listening WAV links directly from the pipeline!
    from collections import Counter as _Ctr_ir, defaultdict as _dd_ir
    _by_stem_ir: dict[str, _Ctr_ir] = _dd_ir(_Ctr_ir)
    _ex_ir: dict[tuple[str, str], tuple[str, str]] = {}
    for _bf in blocking_failures:
        _by_stem_ir[_bf["stem"]][_bf["gate"]] += 1
        if (_bf["stem"], _bf["gate"]) not in _ex_ir:
            _ex_ir[(_bf["stem"], _bf["gate"])] = (_bf["window"], _bf["measured"])
    ir_lines: list[str] = [
        f"# Canonical Pipeline Inspection Report — {song_slug}",
        f"- **Overall Status:** `{stem_gate_audit['overall_status']}` ({len(blocking_failures)} blocking failures)",
        f"- **Full-Song Visual & Split-Ear Assertion:** `{'PASS' if full_song_assertions['passed'] else 'FAIL'}` ({full_song_assertions['checked_png_count']} full-song PNGs + {full_song_assertions['checked_wav_count']} full-song/zero-gap WAVs covering `0.0 s → {song_dur_s:.2f} s`, `0` forbidden 16s spectrograms)",
        f"- **Premaster Mixing Audit (Cat 1–7 + Rolling 4s + Missing-Instrument + True-Stereo Mid/Side):** `{'PASS' if pm_passed else 'FAIL'}` (Cat1–7 Fails={len(pm_hard_fails)}, Worst4sRMS=`{premaster_rolling['worst_4s_rms_abs_db']} dB`, Band=`{premaster_rolling.get('worst_4s_band_db', 0)} dB`, BarkMiss=`{premaster_missing['worst_bark_left_missing_pct']}%`, MidMiss=`{premaster_missing['worst_midrange_left_missing_pct']}%`, SideExc=`{premaster_mid_side.get('side_bark_right_excess_pct', 0.0)}%`, PanR=`{premaster_mid_side.get('pan_corr_100ms', 1.0):+.2f}`) | [Premaster Spectrogram](file:///{str(diag_dir / 'premaster_full_song_4panel.png').replace(chr(92), '/')}) | [Premaster True-Stereo A/B](file:///{str(solo_review_dir / 'premaster_true_stereo_ab.wav').replace(chr(92), '/')}) | [Premaster Split-Ear](file:///{str(solo_review_dir / 'premaster_full_split_ear.wav').replace(chr(92), '/')}) | [Premaster LEFT-MISSING ONLY](file:///{str(diag_dir / 'premaster_LEFT_MISSING_ONLY.wav').replace(chr(92), '/')}) | [Premaster RIGHT-EXCESS ONLY](file:///{str(diag_dir / 'premaster_RIGHT_EXCESS_ONLY.wav').replace(chr(92), '/')})",
        f"- **Recipe Completeness & Conservation:** `{'PASS' if recipe_completeness['passed'] else 'FAIL'}` ({recipe_completeness['recipe_stem_count']}/{recipe_completeness['manifest_wet_count']} manifest wet stems, Conservation SNR=`{conservation_snr_db} dB`, Omitted=`{omitted_manifest_stems}`)",
        f"- **Quantitative Coverage:** `100.0%` contiguous non-dilutable full-song analysis (`0.0 s → {song_dur_s:.2f} s`)",
        f"- **Visual & Audio Hub:** [index.html](file:///{str(out_dir / 'index.html').replace(chr(92), '/')})",
        "",
        "## Per-Stem Full-Song Visuals, Failure Breakdown & Structured Audio",
    ]
    for sk_ir in sorted(deep_diag_reports.keys()):
        d_ir = deep_diag_reports[sk_ir]
        fx_ir = fx_parity_summary.get(sk_ir) or {}
        fx_tl = fx_ir.get("frame_timelines") or {}
        p_sp_fs = diag_dir / f"{sk_ir}_spectrogram.png"
        p_wf_fs = diag_dir / f"{sk_ir}_01_waveform_zoom_and_null.png"
        p_cq_fs = diag_dir / f"{sk_ir}_02_cqt_pianoroll_and_flux.png"
        p_gb_fs = diag_dir / f"{sk_ir}_03_goniometer_and_bark.png"
        p_fx_png = diag_dir_fx / f"{sk_ir}_04_fx_timelines.png"
        p_exc_fs = diag_dir / f"{sk_ir}_RIGHT_EXCESS_ONLY.wav"
        p_mis_fs = diag_dir / f"{sk_ir}_LEFT_MISSING_ONLY.wav"
        p_full_se = solo_review_dir / f"{sk_ir}_full_split_ear.wav"
        p_full_so = solo_review_dir / f"{sk_ir}_full_solo_rendered.wav"
        ir_lines.append(
            f"### `{sk_ir}` — `{stem_gate_audit['per_stem_summary'][sk_ir]['overall']}` "
            f"(Cov={d_ir['coverage_pct']:.1f}%, Windows={d_ir['passed_tiles']}/{d_ir['active_tiles']} PASS, HardFails={d_ir['total_hard_fails']})"
        )
        ir_lines.append(
            f"- **Full-Song Visuals (`0.0–{song_dur_s:.1f}s`):** "
            f"[Spectrogram](file:///{str(p_sp_fs).replace(chr(92), '/')}) | "
            f"[Waveform/Null](file:///{str(p_wf_fs).replace(chr(92), '/')}) | "
            f"[CQT/Flux](file:///{str(p_cq_fs).replace(chr(92), '/')}) | "
            f"[Goniometer/Bark](file:///{str(p_gb_fs).replace(chr(92), '/')}) | "
            f"[FX Timelines](file:///{str(p_fx_png).replace(chr(92), '/')})"
        )
        sec_links = " | ".join(
            f"[{se_e['slug']} ({se_e['window']})](file:///{se_e['split_ear_wav'].replace(chr(92), '/')})"
            for se_e in section_wav_map.get(sk_ir, [])
        )
        _p_ts_ir = stem_true_stereo_ab_paths.get(sk_ir)
        _ts_link_ir = (
            f" | [True-Stereo A/B Flip](file:///{str(_p_ts_ir).replace(chr(92), '/')})"
            if (_p_ts_ir is not None and _p_ts_ir.is_file()) else ""
        )
        ir_lines.append(
            f"- **Full-Song Audio:** [Full Split-Ear](file:///{str(p_full_se).replace(chr(92), '/')}) | "
            f"[Full Solo](file:///{str(p_full_so).replace(chr(92), '/')}){_ts_link_ir} | "
            f"[Full Left-Missing](file:///{str(p_mis_fs).replace(chr(92), '/')}) | "
            f"[Full Right-Excess](file:///{str(p_exc_fs).replace(chr(92), '/')})"
            + (f"\n- **Section Listening WAVs:** {sec_links}" if sec_links else "")
        )
        if fx_tl:
            ir_lines.append(
                f"- **Rolling 4s FX:** `passed={fx_tl.get('passed')}` | Worst4sRMS=`{fx_tl.get('worst_4s_rms_abs_db')} dB` | "
                f"WorstFlatRatio=`{fx_tl.get('worst_4s_flatness_ratio')}x` | Failing4s=`{fx_tl.get('n_failing_4s_windows')}`"
            )
        if _by_stem_ir.get(sk_ir):
            ir_lines.append("| Count | Failed Gate | Example Window & Measured |")
            ir_lines.append("|---:|---|---|")
            for _gn, _cnt in _by_stem_ir[sk_ir].most_common():
                _ew, _em = _ex_ir[(sk_ir, _gn)]
                ir_lines.append(f"| {_cnt} | {_gn} | `[{_ew}]` `{_em[:90]}` |")
        ir_lines.append("")
        ir_lines.append("| Analysis Window | Status | Fails | 1s RMS Delta Range | Failing Gates |")
        ir_lines.append("|---|---|---:|---|---|")
        for tl_ir in d_ir.get("tiles", []):
            if tl_ir.get("status") == "SILENT_OK":
                continue
            srms = tl_ir.get("per_sec_rms_db") or []
            dr_rng = (
                f"{min(x['delta_db'] for x in srms):+.1f}..{max(x['delta_db'] for x in srms):+.1f} dB"
                if srms else "n/a"
            )
            fg_names = ", ".join(g.get("gate", "").split("—")[0].strip()[:34] for g in tl_ir.get("gates", []) if g.get("status") == "FAIL")
            ir_lines.append(
                f"| `{tl_ir.get('t0_s',0):.0f}-{tl_ir.get('t1_s',0):.0f}s` | `{tl_ir.get('status')}` | "
                f"{tl_ir.get('hard_fail_count',0)} | `{dr_rng}` | {fg_names or 'PASS'} |"
            )
        ir_lines.append("")
    (out_dir / "inspection_report.md").write_text("\n".join(ir_lines), encoding="utf-8")

    # Helper to render diagnostic HTML (used BOTH on hard-block abort AND on full passing completion!)
    def _write_review_index_html(
        *,
        blocked: bool,
        commercial_wav_p: Path | None,
        qa_data_in: dict[str, Any],
        sec_cards_in: list[dict[str, Any]],
        full_se_in: list[tuple[str, str]],
    ) -> None:
        banner_html = (
            f"<div class='card' style='border:2px solid #ef4444;background:#2a1215;'>"
            f"<h2 style='color:#f87171;margin:0 0 6px;'>PIPELINE BLOCKED — {len(blocking_failures)} HARD STEM GATE FAILURE(S)</h2>"
            f"<p style='color:#fecaca;margin:0;font-size:13px;'>Commercial mastering &amp; final MP3 delivery were HALTED automatically. Fix every failing stem &amp; tile below and re-run <code>render_handoff.py</code>.</p>"
            f"</div>"
            if blocked else
            f"<div class='card' style='border:2px solid #22c55e;background:#0f2419;'>"
            f"<h2 style='color:#4ade80;margin:0;'>ALL 100% FULL-SONG STEM GATES &amp; MASTER QA PASSED</h2></div>"
        )
        # Stem x Contiguous Time-Tile Gate Matrix
        tile_matrix_rows = ""
        for sk_m in sorted(deep_diag_reports.keys()):
            d_m = deep_diag_reports[sk_m]
            cells = ""
            for tl_m in d_m.get("tiles", []):
                st_m = tl_m.get("status", "")
                t_lbl = f"{int(round(tl_m.get('t0_s',0)))}-{int(round(tl_m.get('t1_s',0)))}s"
                rel_sp = f"diagnostics/{sk_m}_spectrogram.png"
                if st_m == "SILENT_OK":
                    cells += f"<span style='display:inline-block;padding:2px 6px;margin:2px;border-radius:4px;background:#1e293b;color:#64748b;font-size:11px;'>{t_lbl}:SIL</span>"
                elif st_m == "ACTIVE_PASS":
                    cells += f"<a href='{html.escape(rel_sp)}' target='_blank' style='display:inline-block;padding:2px 6px;margin:2px;border-radius:4px;background:#14532d;color:#86efac;font-size:11px;text-decoration:none;'>{t_lbl}:PASS</a>"
                else:
                    n_hf = tl_m.get("hard_fail_count", 1)
                    cells += f"<a href='{html.escape(rel_sp)}' target='_blank' style='display:inline-block;padding:2px 6px;margin:2px;border-radius:4px;background:#7f1d1d;color:#fecaca;font-size:11px;font-weight:700;text-decoration:none;'>{t_lbl}:FAIL({n_hf})</a>"
            fx_ok = bool((fx_parity_summary.get(sk_m) or {}).get("passed", True))
            fx_tag = "<span style='color:#4ade80;'>FX:PASS</span>" if fx_ok else "<span style='color:#f87171;font-weight:700;'>FX:FAIL</span>"
            tile_matrix_rows += f"<tr><td><b>{html.escape(sk_m)}</b><br><small>{d_m['coverage_pct']:.0f}% cov | {fx_tag}</small></td><td>{cells}</td></tr>"
        fail_rows_html = "".join(
            f"<tr class='fail'><td>FAIL</td><td>{html.escape(bf['stem'])}</td><td>{html.escape(bf['window'])}</td>"
            f"<td>{html.escape(bf['gate'])}</td><td>{html.escape(bf['measured'])}</td><td>{html.escape(bf['threshold'])}</td></tr>"
            for bf in blocking_failures[:80]
        )
        stem_gate_html = (
            f"<div class='card' id='full-song-matrix'><h2>100% Full-Song Contiguous Stem × Time-Window Gate Matrix (Zero Gaps — Click Any Badge for Full-Song Spectrogram)</h2>"
            f"<p style='color:#9aa4b2;font-size:13px;margin:4px 0 8px;'>Full-Song Visual Assertion: <b style='color:{'#4ade80' if full_song_assertions['passed'] else '#f87171'};'>{'PASS' if full_song_assertions['passed'] else 'FAIL'}</b> ({full_song_assertions['checked_png_count']} full-song 0.0→{song_dur_s:.1f}s PNGs verified; 0 forbidden 16s spectrograms).</p>"
            f"<table><thead><tr><th>Stem</th><th>Non-Dilutable Contiguous Full-Song Analysis Windows (0.0s → {song_dur_s:.1f}s)</th></tr></thead><tbody>{tile_matrix_rows}</tbody></table>"
            + (
                f"<h3 style='color:#f87171;margin-top:16px;'>Blocking Hard Failures ({len(blocking_failures)} total{', showing first 80' if len(blocking_failures) > 80 else ''})</h3>"
                f"<table><thead><tr><th>Status</th><th>Stem</th><th>Window</th><th>Gate</th><th>Measured</th><th>Threshold</th></tr></thead><tbody>{fail_rows_html}</tbody></table>"
                if blocking_failures else ""
            )
            + "</div>"
        )
        ex_gates_in = qa_data_in.get("exhaustive_audit", {}).get("gates", [])
        gate_rows_in = "".join(
            f"<tr class='{g['status'].lower()}'><td>{html.escape(g['status'])}</td><td>{html.escape(g['category'])}</td>"
            f"<td>{html.escape(g['gate'])}</td><td>{html.escape(g['measured'])}</td><td>{html.escape(g['threshold'])}</td></tr>"
            for g in ex_gates_in
        )
        sec_html_in = "".join(
            f"<div class='card'><h2>{html.escape(s['title'])}</h2><div class='grid2'>"
            f"<div class='box'><label>Original Reference</label><audio controls src='{s['slug']}_orig.wav'></audio></div>"
            f"<div class='box'><label>Unified Anti-Soupiness Commercial Master</label><audio controls src='{s['slug']}_master.wav'></audio></div>"
            f"</div></div>"
            for s in sec_cards_in
        )
        solo_se_html_in = (
            "<div class='card' id='solo-split-ear'><h2>Solo Split-Ear Hub (Left = Original Wet Stem | Right = Rendered Stem)</h2>"
            "<p style='color:#9aa4b2;font-size:13px;margin:4px 0 12px;'>Headphones recommended: Left ear is the untouched original wet stem, Right ear is our rendered VST stem.</p>"
            "<div class='grid2'>"
            + "".join(
                f"<div class='box'><label>{html.escape(lbl)}</label><audio controls src='{html.escape(src)}'></audio></div>"
                for lbl, src in full_se_in
            )
            + "</div></div>"
        )
        diag_gallery_items_in: list[tuple[str, str]] = []
        diag_dir_g = out_dir / "diagnostics"
        p_ms_full = diag_dir_g / "master_full_song_4panel.png"
        if p_ms_full.exists():
            diag_gallery_items_in.append((f"FULL-SONG Master 4-Panel Spectrogram (0.0–{song_dur_s:.1f}s)", f"diagnostics/{p_ms_full.name}"))
        p_ms_gon = diag_dir_g / "master_03_goniometer_and_bark.png"
        if p_ms_gon.exists():
            diag_gallery_items_in.append((f"FULL-SONG Master True-Stereo Goniometer & Bark Residual (0.0–{song_dur_s:.1f}s)", f"diagnostics/{p_ms_gon.name}"))
        p_pm_full = diag_dir_g / "premaster_full_song_4panel.png"
        if p_pm_full.exists():
            diag_gallery_items_in.append((f"FULL-SONG Premaster Mix 4-Panel Spectrogram (0.0–{song_dur_s:.1f}s)", f"diagnostics/{p_pm_full.name}"))
        for sk_g in sorted(stems_rendered.keys()):
            if any(tok in sk_g.lower() for tok in ("vocal", "harmon")):
                continue
            for suf, lbl_s in (
                ("_spectrogram.png", f"FULL-SONG 4-Panel Spectrogram (0.0–{song_dur_s:.1f}s)"),
                ("_04_fx_timelines.png", f"FULL-SONG 25 ms 8-Family FX Timelines (0.0–{song_dur_s:.1f}s)"),
                ("_02_cqt_pianoroll_and_flux.png", f"FULL-SONG CQT Piano-Roll & Onset Flux (0.0–{song_dur_s:.1f}s)"),
                ("_01_waveform_zoom_and_null.png", f"FULL-SONG Waveform, 20ms RMS & Null Residual (0.0–{song_dur_s:.1f}s)"),
                ("_03_goniometer_and_bark.png", f"FULL-SONG Phase Goniometer & Bark Masking (0.0–{song_dur_s:.1f}s)"),
            ):
                p_sg = diag_dir_g / f"{sk_g}{suf}"
                if p_sg.exists():
                    diag_gallery_items_in.append((f"{sk_g} — {lbl_s}", f"diagnostics/{p_sg.name}"))
        spec_gallery_html_in = (
            "<div class='card' id='visual-spectrograms'><h2>Visual Forensic Spectrogram &amp; 24-Modality Gallery</h2>"
            "<p style='color:#9aa4b2;font-size:13px;margin:4px 0 12px;'>Click any image to open full resolution. Blue in Diff (R-L) = missing; Red = excess.</p>"
            "<div class='grid2'>"
            + "".join(
                f"<div class='box'><label>{html.escape(lbl)}</label>"
                f"<a href='{html.escape(src)}' target='_blank'><img src='{html.escape(src)}' loading='lazy' style='width:100%;border-radius:6px;border:1px solid #2a3140;'/></a></div>"
                for lbl, src in diag_gallery_items_in
            )
            + "</div></div>"
        ) if diag_gallery_items_in else ""
        _m_lufs_lbl = f"{float(effective_target_lufs_val):.1f} LUFS" if effective_target_lufs_val != "auto" else "Ref-Matched Auto LUFS"
        master_card_html = (
            f"<div class='card'><h2>Full Song Commercial Master ({_m_lufs_lbl})</h2><audio controls src='{commercial_wav_p.name}'></audio></div>"
            if (commercial_wav_p and commercial_wav_p.exists() and not blocked) else ""
        )
        qa_card_html = (
            f"<div class='card'><h2>Exhaustive 9-Category Master QA Audit ({html.escape(qa_data_in.get('exhaustive_audit', {}).get('overall', 'BLOCKED'))})</h2>"
            f"<table><thead><tr><th>Status</th><th>Category</th><th>Gate</th><th>Measured</th><th>Threshold</th></tr></thead><tbody>{gate_rows_in}</tbody></table></div>"
            if gate_rows_in else ""
        )
        idx_html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(recipe.get('title', song_slug))}</title>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 1180px; margin: 28px auto; padding: 0 20px; background: #111318; color: #e8ecf1; }}
  .card {{ background: #191d26; border: 1px solid #2a3140; border-radius: 10px; padding: 16px 18px; margin: 16px 0; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 10px; }}
  .box {{ background: #131720; border: 1px solid #252b38; border-radius: 8px; padding: 10px 12px; }}
  label {{ display: block; font-size: 12px; font-weight: 600; margin-bottom: 6px; }}
  audio {{ width: 100%; height: 34px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; margin-top: 10px; }}
  th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid #262b36; vertical-align: top; }}
  tr.pass td:first-child {{ color: #4ade80; font-weight: 700; }}
  tr.warn td:first-child {{ color: #facc15; font-weight: 700; }}
  tr.fail td:first-child {{ color: #f87171; font-weight: 700; }}
</style></head><body>
<h1>{html.escape(recipe.get('title', song_slug))}</h1>
{banner_html}
{master_card_html}
{stem_gate_html}
{solo_se_html_in}
{sec_html_in}
{spec_gallery_html_in}
{qa_card_html}
<script>
document.addEventListener('play', e => {{ document.querySelectorAll('audio').forEach(a => {{ if (a !== e.target) a.pause(); }}); }}, true);
</script></body></html>"""
        (out_dir / "index.html").write_text(idx_html, encoding="utf-8")

    if blocking_failures and not bool(getattr(args, "allow_failing_stems", False)):
        print("\n" + "=" * 92, flush=True)
        print(f"  [PIPELINE BLOCKED] {len(blocking_failures)} HARD STEM GATE FAILURE(S) ACROSS FULL-SONG AUDIT!", flush=True)
        print("  Mastering & final MP3 delivery HALTED. Fix every failing stem/tile and re-run.", flush=True)
        print("=" * 92, flush=True)
        for bf in blocking_failures[:40]:
            print(f"  [FAIL] {bf['stem']:25s} [{bf['window']:9s}] {bf['gate']}: {bf['measured']} (need {bf['threshold']})", flush=True)
        if len(blocking_failures) > 40:
            print(f"  ... (+{len(blocking_failures) - 40} more failures — see {out_dir / 'stem_gate_audit.json'})", flush=True)
        blocked_manifest = {
            "song_slug": song_slug,
            "title": recipe.get("title", song_slug),
            "overall_status": "BLOCKED_STEM_GATE_FAIL",
            "handoff_dir": str(handoff),
            "work_dir": str(work_dir),
            "out_dir": str(out_dir),
            "duration_s": round(n_samples / RATE, 2),
            "sample_rate": RATE,
            "premaster_wav": str(premaster_wav),
            "calibrated_drum_midi": _persisted_drum_mid_rel,
            "step3_model_variant": str(getattr(args, "step3_model", "h1_v8_step3_factorized")),
            "tracks": render_meta,
            "stem_gate_audit": stem_gate_audit,
            "stem_audit": stem_audit,
            "master_qa_overall": "BLOCKED_BY_STEM_GATES",
            "elapsed_s": round(time.time() - t0, 2),
        }
        (out_dir / "render_manifest.json").write_text(json.dumps(blocked_manifest, indent=2), encoding="utf-8")
        _write_dataset_record(commercial_wav_p=None, master_passed_flag=False, study_bundle_p=out_dir / "study_bundle")
        _write_review_index_html(
            blocked=True, commercial_wav_p=None, qa_data_in={}, sec_cards_in=[], full_se_in=full_se_items,
        )
        print(f"  Diagnostic failure report & visual matrix written -> {out_dir / 'index.html'}", flush=True)
        raise SystemExit(2)

    # 6. Launch VocalExpr-AI prefetch (Whisper+SOFA+torchfcpe+WavLM) in background while Mastering runs (-45s wall-clock!)
    _vocal_expr_prefetch = None
    try:
        import study_bundle_exporter as _sbe_pf
        _vocal_expr_prefetch = _sbe_pf.start_vocal_expr_prefetch(
            song_slug=song_slug,
            handoff_dir=handoff,
            out_dir=out_dir,
            recipe=recipe,
            manifest=manifest,
        )
    except Exception:
        _vocal_expr_prefetch = None

    # Automated Commercial Mastering (`auto_master.py`) IN-PROCESS (shares warm RTX 5070 Ti CUDA context, zero cold spawn!)
    ref_prof = work_dir / f"{song_slug}_ref_profile.json"
    _need_ref_prof = not ref_prof.exists()
    if not _need_ref_prof:
        try:
            _rp_chk = json.loads(ref_prof.read_text(encoding="utf-8"))
            if ("mean_side_share_by_band" not in _rp_chk) or ("mean_lr_balance_by_band_db" not in _rp_chk):
                _need_ref_prof = True
        except Exception:
            _need_ref_prof = True
    if _need_ref_prof:
        am.cmd_profile_refs(argparse.Namespace(
            paths=[str(orig_mix_path)],
            out=str(ref_prof),
            name=f"{song_slug} Reference",
        ))

    commercial_wav = out_dir / f"{song_slug}_commercial_master.wav"
    ab_dir = out_dir / "ab_master"
    am.cmd_master(argparse.Namespace(
        input=str(premaster_wav),
        out=str(commercial_wav),
        profile=str(ref_prof),
        preset="neo-soul-rnb",
        ref=str(orig_mix_path),
        target_lufs=effective_target_lufs_str,
        ceiling_dbtp=-1.05,
        hpf_hz=28.0,
        mono_below_hz=-1.0,
        max_eq_db=2.5,
        max_harsh_cut_db=2.2,
        no_match_eq=False,
        no_soft_clip=False,
        no_dither=False,
        bit_depth="24",
        ab_out=str(ab_dir),
        strict=False,
    ))

    # 7. Export Section A/B WAVs + 100% CONTIGUOUS Master 4-Panel Spectrograms (ZERO GAPS from 0.0s to end!)
    master_audio = fx.load_44k(commercial_wav)[:n_samples]
    orig_norm = np.clip(orig_mix, -0.97, 0.97)
    sec_cards = []
    sections = recipe.get("sections") or [
        {
            "slug": f"sec{i+1}",
            "start_s": round(i * (n_samples / RATE) / 4.0, 1),
            "end_s": round((i + 1) * (n_samples / RATE) / 4.0, 1),
            "title": f"Section {i+1} ({round(i * (n_samples / RATE) / 4.0, 1):.1f}-{round((i + 1) * (n_samples / RATE) / 4.0, 1):.1f}s)",
        }
        for i in range(4)
    ]
    diag_dir_m = out_dir / "diagnostics"
    diag_dir_m.mkdir(parents=True, exist_ok=True)
    for sec in sections:
        slug = sec["slug"]
        a = max(0, int(float(sec["start_s"]) * RATE))
        b = min(n_samples, int(float(sec["end_s"]) * RATE))
        _sf_write_chunked(out_dir / f"{slug}_orig.wav", orig_norm[a:b], RATE, subtype="PCM_16")
        _sf_write_chunked(out_dir / f"{slug}_master.wav", master_audio[a:b], RATE, subtype="PCM_16")
        _sf_write_chunked(solo_review_dir / f"master_{slug}_solo.wav", np.clip(master_audio[a:b], -0.98, 0.98), RATE, subtype="PCM_16")
        o_seg, m_seg = orig_mix[a:b], master_audio[a:b]
        ro = float(np.sqrt(np.mean(o_seg ** 2) + 1e-12))
        rm = float(np.sqrt(np.mean(m_seg ** 2) + 1e-12))
        o_eq = o_seg * (rm / max(ro, 1e-6))
        pk_s = max(float(np.max(np.abs(o_eq))), float(np.max(np.abs(m_seg))), 1e-6)
        g_s = min(0.92 / pk_s, 3.0)
        _sf_write_chunked(
            solo_review_dir / f"master_{slug}_split_ear.wav",
            np.clip(np.column_stack([o_eq.mean(axis=1) * g_s, m_seg.mean(axis=1) * g_s]), -0.98, 0.98),
            RATE, subtype="PCM_16",
        )
        sec_cards.append(sec)

    # Render TRUE 100% FULL-SONG Master 4-Panel Spectrogram (`0.0 -> dur_s`, ZERO 16-second tiles!)
    # PLUS Full-Song Master True-Stereo Lissajous Goniometer & Bark Residual (`master_03_goniometer_and_bark.png`)!
    ro_full = float(np.sqrt(np.mean(orig_mix ** 2) + 1e-12))
    rm_full = float(np.sqrt(np.mean(master_audio ** 2) + 1e-12))
    o_full_eq = orig_mix * (rm_full / max(ro_full, 1e-6))
    ma.render_split_ear_spectrogram(
        o_full_eq.mean(axis=1), master_audio.mean(axis=1), RATE,
        diag_dir_m / "master_full_song_4panel.png",
        title=f"Master FULL-SONG 4-Panel Spectrogram (0.0-{song_dur_s:.1f}s) | Left=Orig, Right=Master",
        t_offset=0.0, fmax=6000.0, song_duration_s=song_dur_s,
    )
    try:
        adp.render_master_stereo_goniometer_png(
            o_full_eq, master_audio, RATE, diag_dir_m / "master_03_goniometer_and_bark.png",
            song_duration_s=song_dur_s,
            title=f"Master FULL-SONG True-Stereo Lissajous Goniometer & Bark Residual (0.0-{song_dur_s:.1f}s)",
        )
    except Exception as _mg_exc:
        print(f"  [WARN] Master stereo goniometer plot skipped: {_mg_exc}", flush=True)

    pk_full = max(float(np.max(np.abs(o_full_eq))), float(np.max(np.abs(master_audio))), 1e-6)
    g_full = min(0.92 / pk_full, 3.0)
    _sf_write_chunked(
        solo_review_dir / "master_full_split_ear.wav",
        np.clip(np.column_stack([o_full_eq.mean(axis=1) * g_full, master_audio.mean(axis=1) * g_full]), -0.98, 0.98),
        RATE, subtype="PCM_16",
    )
    adp.write_true_stereo_ab_flip_wav(
        orig_mix[:n_samples], master_audio[:n_samples],
        solo_review_dir / "master_true_stereo_ab.wav",
        sr=RATE, flip_s=4.0, fade_ms=15.0,
    )
    # Also export 100% zero-gap contiguous listening sections for Commercial Master (`split_ear` AND true-stereo A/B!)
    _ms_L_m = o_full_eq.mean(axis=1)
    _ms_R_m = master_audio.mean(axis=1)
    for sec_l in listen_sections:
        a_l = max(0, int(round(float(sec_l["start_s"]) * RATE)))
        b_l = min(n_samples, int(round(float(sec_l["end_s"]) * RATE)))
        if b_l - a_l >= RATE:
            pk_ml = max(float(np.max(np.abs(_ms_L_m[a_l:b_l]))), float(np.max(np.abs(_ms_R_m[a_l:b_l]))), 1e-6)
            g_ml = min(0.90 / pk_ml, 3.0)
            _sf_write_chunked(
                sec_listen_dir / f"master_{sec_l['slug']}_split_ear.wav",
                np.clip(np.column_stack([_ms_L_m[a_l:b_l] * g_ml, _ms_R_m[a_l:b_l] * g_ml]), -0.98, 0.98),
                RATE, subtype="PCM_16",
            )
            _sf_write_chunked(
                sec_listen_dir / f"master_{sec_l['slug']}_orig_stereo.wav",
                np.clip(o_full_eq[a_l:b_l], -0.98, 0.98),
                RATE, subtype="PCM_16",
            )
            _sf_write_chunked(
                sec_listen_dir / f"master_{sec_l['slug']}_master_stereo.wav",
                np.clip(master_audio[a_l:b_l], -0.98, 0.98),
                RATE, subtype="PCM_16",
            )
    full_se_items.insert(0, ("FULL SONG MASTER True-Stereo A/B Flip (4s Orig / 4s Master)", "solo_review/master_true_stereo_ab.wav"))
    full_se_items.insert(0, ("FULL SONG MASTER Split-Ear (L=Orig | R=Master)", "solo_review/master_full_split_ear.wav"))
    for sec in sec_cards:
        full_se_items.append((f"Master Split-Ear: {sec['title']}", f"solo_review/master_{sec['slug']}_split_ear.wav"))

    for solo in recipe.get("solo_abs", []):
        k = solo["key"]
        if k not in stems_rendered or k not in stems_ref:
            continue
        a, b = int(float(solo["start_s"]) * RATE), min(n_samples, int(float(solo["end_s"]) * RATE))
        boost = float(solo.get("boost", 2.4))
        _sf_write_chunked(out_dir / f"{solo['slug']}_orig.wav", fx.soft_limit(stems_ref[k][a:b] * boost, 0.92, 0.97), RATE, subtype="PCM_16")
        _sf_write_chunked(out_dir / f"{solo['slug']}_vst.wav", fx.soft_limit(stems_rendered[k][a:b] * boost, 0.92, 0.97), RATE, subtype="PCM_16")

    # 8. Post-Master Non-Dilutable Rolling 4s Audit + True-Stereo Mid+Side Audit + Post-Master Full-Song Assertion!
    qa_report_path = commercial_wav.with_suffix(".qa.json")
    qa_data = json.loads(qa_report_path.read_text(encoding="utf-8")) if qa_report_path.exists() else {}
    master_qa_overall = qa_data.get("exhaustive_audit", {}).get("overall", "UNKNOWN")
    master_rolling = fx.audit_mix_rolling_4s(orig_mix, master_audio, RATE, is_commercial_master=True)
    master_missing = adp.audit_mix_missing_instruments(
        orig_mix.mean(axis=1), master_audio.mean(axis=1), RATE, diag_dir_m, prefix="master", executor=shared_pool,
    )
    master_mid_side = adp.compute_mid_side_stereo_audit(orig_mix[:n_samples], master_audio[:n_samples], sr=RATE)
    master_fs_assert = adp.verify_full_song_visual_assertions(
        diag_dir, sorted(deep_diag_reports.keys()), song_dur_s,
        solo_review_dir=solo_review_dir, require_premaster=True, require_master=True,
    )
    master_all_passed = (
        (master_qa_overall == "PASS")
        and bool(master_rolling.get("passed", False))
        and bool(master_missing.get("passed", False))
        and bool(master_fs_assert.get("passed", False))
    )
    master_gate_audit = {
        "overall_status": "PASS" if master_all_passed else "FAIL",
        "passed": master_all_passed,
        "master_qa_overall": master_qa_overall,
        "rolling_4s": master_rolling,
        "missing_instrument_audit": master_missing,
        "mid_side_stereo_audit": master_mid_side,
        "full_song_assertions": master_fs_assert,
    }
    # Update `hybrid_step3_audit.json` with post-master `K >= 2` bus-comp sidecar aligned against Master QA `PLR/PSR`
    try:
        import hybrid_b4_step3_bridge as _hb4_ma  # noqa: PLC0415
        _mix_bc_master = _hb4_ma.evaluate_mix_bus_comp_sidecar_v34b(
            orig_mix[:n_samples], rendered_mix_stereo=master_audio[:n_samples], master_qa_data=qa_data, sr=RATE,
        )
        master_gate_audit["hybrid_mix_bus_comp_k2"] = _mix_bc_master
        if isinstance(hybrid_step3_audit, dict) and "stems" in hybrid_step3_audit:
            hybrid_step3_audit["mix_bus_comp_master_k2"] = _mix_bc_master
            (out_dir / "hybrid_step3_audit.json").write_text(json.dumps(_json_safe_rh(hybrid_step3_audit), indent=2), encoding="utf-8")
    except Exception as _hb4_ma_exc:
        print(f"  [PartB1-MasterBusComp] WARN: {_hb4_ma_exc}", flush=True)
    (out_dir / "master_gate_audit.json").write_text(json.dumps(master_gate_audit, indent=2), encoding="utf-8")
    print(
        f"\n=== POST-MASTER FULL-SONG AUDIT: {'PASS' if master_all_passed else 'FAIL'} | "
        f"MasterQA={master_qa_overall} | Rolling4s={'PASS' if master_rolling['passed'] else 'FAIL'} "
        f"(Worst4sRMS={master_rolling['worst_4s_rms_abs_db']}dB, Band={master_rolling.get('worst_4s_band_db', 0)}dB, MinPhase={master_rolling['worst_4s_phase_corr']}) | "
        f"MissingInst={'PASS' if master_missing['passed'] else 'FAIL'} (BarkMiss={master_missing['worst_bark_left_missing_pct']}%, MidMiss={master_missing['worst_midrange_left_missing_pct']}%) | "
        f"MidSide={'PASS' if master_mid_side.get('passed', True) else 'FAIL'}"
        f"(MidExc={master_mid_side.get('mid_bark_right_excess_pct', 0.0):.1f}%,SideExc={master_mid_side.get('side_bark_right_excess_pct', 0.0):.1f}%,"
        f"Side={master_mid_side.get('ref_side_share_pct', 0.0):.1f}%->{master_mid_side.get('rend_side_share_pct', 0.0):.1f}%,"
        f"PanR={master_mid_side.get('pan_corr_100ms', 1.0):+.2f},Phase={master_mid_side.get('phase_corr_overall', 1.0):+.3f},Fold={master_mid_side.get('mono_fold_loss_db', 0.0):.2f}dB) | "
        f"FullSongAssert={'PASS' if master_fs_assert['passed'] else 'FAIL'} ===",
        flush=True,
    )
    # Export complete hand-reproducible DAW Study Bundle + MIDI-LLM SFT Training Pack (`study_bundle/`)!
    study_bundle_dir = None
    try:
        import study_bundle_exporter as sbe
        study_bundle_dir = sbe.export_study_bundle(
            song_slug=song_slug,
            handoff_dir=handoff,
            out_dir=out_dir,
            recipe=recipe,
            manifest=manifest,
            stage_snapshots=stage_snapshots,
            stems_rendered=stems_rendered,
            premaster_wav=premaster_wav,
            commercial_wav=commercial_wav,
            qa_data=qa_data,
            sr=RATE,
            vocal_expr_prefetch=_vocal_expr_prefetch,
        )
    except Exception as _sbe_exc:
        print(f"  [StudyBundle] WARN export failed: {_sbe_exc}", flush=True)

    dataset_record = _write_dataset_record(
        commercial_wav_p=commercial_wav,
        master_passed_flag=master_all_passed,
        study_bundle_p=study_bundle_dir,
    )
    print(
        f"  [Provenance] dataset_record.json -> tier={dataset_record['admission_tier']} "
        f"(consistent={dataset_record['provenance_consistent']}, stems->pm={dataset_record['stems_to_premaster_rms_delta_db']:+.2f}dB, "
        f"corr={dataset_record['stems_to_premaster_corr']:.3f}, reasons={dataset_record['tier_reasons']})",
        flush=True,
    )

    render_manifest = {
        "song_slug": song_slug,
        "title": recipe.get("title", song_slug),
        "overall_status": "PASS" if (len(blocking_failures) == 0 and master_all_passed) else "BLOCKED_MASTER_GATE_FAIL",
        "admission_tier": dataset_record["admission_tier"],
        "dataset_record_json": str(out_dir / "dataset_record.json"),
        "handoff_dir": str(handoff),
        "work_dir": str(work_dir),
        "out_dir": str(out_dir),
        "duration_s": round(n_samples / RATE, 2),
        "sample_rate": RATE,
        "anti_soupiness": anti_soup_cfg,
        "tracks": render_meta,
        "calibrated_drum_midi": _persisted_drum_mid_rel,
        "step3_model_variant": str(getattr(args, "step3_model", "h1_v8_step3_factorized")),
        "premaster_wav": str(premaster_wav),
        "commercial_master_wav": str(commercial_wav),
        "stems_rendered_dir": str(stems_out_dir),
        "stems_dry_vst_dir": str(out_dir / "stems_dry_vst"),
        "study_bundle_dir": (str(study_bundle_dir) if study_bundle_dir is not None else None),
        "stem_gate_audit": stem_gate_audit,
        "premaster_mix_audit": premaster_mix_report,
        "master_gate_audit": master_gate_audit,
        "stem_audit": stem_audit,
        "master_qa_overall": "PASS" if master_all_passed else "FAIL",
        "elapsed_s": round(time.time() - t0, 2),
    }
    (out_dir / "render_manifest.json").write_text(json.dumps(render_manifest, indent=2), encoding="utf-8")

    # 9. Build clean interactive HTML review page
    _write_review_index_html(
        blocked=not master_all_passed, commercial_wav_p=commercial_wav, qa_data_in=qa_data, sec_cards_in=sec_cards, full_se_in=full_se_items,
    )

    if (not master_all_passed) and not bool(getattr(args, "allow_failing_stems", False)):
        print(
            f"\n  [PIPELINE BLOCKED] Commercial Master Gate FAILED! "
            f"(MasterQA={master_qa_overall}, Rolling4s={master_rolling['passed']}, FullSongAssert={master_fs_assert['passed']}). Refusing MP3 ZIP export.",
            flush=True,
        )
        raise SystemExit(3)

    # 10. Optional MP3 Comparison Zip Bundle (Original + Unified Anti-Soupiness Commercial Master)
    if args.mp3_zip:
        ff = am._find_ffmpeg()
        if ff:
            zip_out = Path(args.mp3_zip).expanduser().resolve()
            tmp_mp3 = out_dir / "_tmp_mp3_zip"
            tmp_mp3.mkdir(parents=True, exist_ok=True)
            orig_mp3 = tmp_mp3 / f"01_{song_slug}_original.mp3"
            mst_mp3 = tmp_mp3 / f"02_{song_slug}_anti_soup_master.mp3"
            # Copy lossless original MP3 if available in sibling input/, else encode both 320k MP3s in parallel!
            from concurrent.futures import ThreadPoolExecutor as _TPE_MP3
            _mp3_cmds: list[list[str]] = []
            src_mp3_cand = handoff.parent / "input" / f"{song_slug}.mp3"
            if src_mp3_cand.exists():
                shutil.copy2(src_mp3_cand, orig_mp3)
            else:
                _mp3_cmds.append([ff, "-y", "-v", "error", "-i", str(orig_mix_path), "-codec:a", "libmp3lame", "-b:a", "320k", str(orig_mp3)])
            _mp3_cmds.append([ff, "-y", "-v", "error", "-i", str(commercial_wav), "-codec:a", "libmp3lame", "-b:a", "320k", str(mst_mp3)])
            with _TPE_MP3(max_workers=len(_mp3_cmds)) as _ex_mp3:
                list(_ex_mp3.map(lambda c: subprocess.run(c, check=True), _mp3_cmds))
            import zipfile
            with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.write(orig_mp3, orig_mp3.name)
                zf.write(mst_mp3, mst_mp3.name)
            shutil.rmtree(tmp_mp3, ignore_errors=True)
            print(f"Wrote MP3 comparison zip -> {zip_out}", flush=True)

    print(f"\nUnified handoff render complete in {time.time() - t0:.1f}s -> {out_dir / 'index.html'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Universal song-agnostic VST handoff renderer, anti-soupiness mixer & commercial masterer")
    ap.add_argument("--handoff", required=False, default=None, help="Path to any soul-midi-pipeline handoff_<song>_v6 directory")
    ap.add_argument("--compose-recipe", default=None, help="Optional original-composition studio recipe JSON (renders real VST3/SFZ stems, studio FX & auto_master.py without a reference handoff)")
    ap.add_argument("--recipe", default=None, help="Optional declarative song recipe JSON (auto-generated from manifest.json if omitted)")
    ap.add_argument("--work", default=None, help="Cache directory for dry VST renders (reuses existing cached WAV/NPY files!)")
    ap.add_argument("--out", default=None, help="Output directory for unified mix, stems, QA reports, and HTML player")
    ap.add_argument("--target-lufs", type=str, default="auto", help="Target integrated LUFS for auto_master.py ('auto' honors recipe.target_lufs -> original reference LUFS)")
    ap.add_argument("--no-keyscape", action="store_true", help="Force Surge XT fallback instead of Spectrasonics Keyscape")
    ap.add_argument("--no-refine", action="store_true", help="Skip closed-loop Refine Gauntlet (MIDI surgery + VST knob + FX optimization)")
    ap.add_argument("--live-host", default=None, help="Optional running stem-desk-host URL (auto-detects http://127.0.0.1:8766 if omitted)")
    ap.add_argument("--no-live-host", action="store_true", help="Disable automatic live Rust host SSD5 detection (pure offline SFZ drums)")
    ap.add_argument("--live-rust-bounce", action="store_true", help="Bounce all recipe stems directly via running Rust host /api/native/render_clip (supports section layers & live post_fx)")
    ap.add_argument("--refine-midis", action="store_true", help="Re-refine melodic MIDIs via audio_midi_pro before live Rust bounce (locks global lead-vocal tuning)")
    ap.add_argument(
        "--melodic-midi-source",
        choices=("legacy", "b4_raw", "b4_hygiene"),
        default="b4_hygiene",
        help="Melodic MIDI producer: 'b4_hygiene' (default, B4 Tier-2 Zeeman + pure-acoustic hygiene), 'b4_raw', or 'legacy' (Arm 0 ablation only)",
    )
    ap.add_argument(
        "--b4-model",
        choices=("b4_frozen", "b4_da_v3", "b4_sepfree_6b", "b4_tier2_ewald", "b4_tier2_zeeman"),
        default="b4_tier2_zeeman",
        help="B4 checkpoint selector: 'b4_tier2_zeeman' (default, Tier 2 Ewald+Zeeman-Huginn), 'b4_tier2_ewald', 'b4_sepfree_6b', 'b4_da_v3', or 'b4_frozen'",
    )
    ap.add_argument(
        "--b4-decode-mode",
        choices=("v6_default", "v6_guarded_soft", "v6_survival_bond"),
        default="v6_survival_bond",
        help="B4 decoder mode: 'v6_survival_bond' (default, G08 living survival-threshold sustained bond + harmonic-echo exclusion), 'v6_guarded_soft', or 'v6_default'",
    )
    ap.add_argument(
        "--step3-patch-retrieval",
        action="store_true",
        help="Part B-2A-2 (Arm 2): enable read-only Step 3 e_timbre_dry_64 dry-patch retrieval/ranking atop Arm 1 with explicit abstention and dry-acoustic non-regression rollback",
    )
    ap.add_argument(
        "--step3-model",
        choices=("h1_v8_step3_factorized", "h1_v8_step3_6b"),
        default="h1_v8_step3_6b",
        help="Stage 6B Arm 1 Step 3 timbre checkpoint selector: 'h1_v8_step3_6b' (default, 42-song + Electri6ity pitch-register-invariant checkpoint) or 'h1_v8_step3_factorized'",
    )
    ap.add_argument(
        "--lock-patches",
        action="store_true",
        help="Stage 4B-3b Arm 1 ([M-S4B2-N3]): freeze all recipe patches identically (disables Step 3 retrieval, PatchResolve-Stack, and AutoEscalate) for clean paired A/B transcription ablations",
    )
    ap.add_argument("--retranscribe-drums", action="store_true", help="Re-transcribe bleed-subtracted drum MIDI via audio_midi_pro before live Rust bounce")
    ap.add_argument("--rematch-drums", action="store_true", help="Re-transcribe and re-match drums via zero-magic-number physics drum_matcher_pro (leaving melodic recipe tracks untouched)")
    ap.add_argument("--skip-drum-retranscribe", action="store_true", help="Skip automatic bleed-subtracted drum MIDI re-transcription when building auto-recipes")
    ap.add_argument("--skip-stem-export", action="store_true", help="Skip writing individual WAV files to stems_rendered/")
    ap.add_argument("--save-recipe", action="store_true", help="Always write/overwrite persistent songs/recipes/<song>.json for live Rust VST3/SFZ playback")
    ap.add_argument("--only-stems", default=None, help="Canonical incremental freeze: comma-separated stem keys to re-render & re-audit while keeping unchanged stems frozen from prior canonical run")
    ap.add_argument("--simulate-stem", default=None, help="Canonical read-only pre-change real-signal simulator: traces MIDI -> Dry VST -> FX-Invert -> DDSP-Strip -> WidthMatch -> SilenceGate on one stem in ~10s with ZERO file overwrites")
    ap.add_argument("--sim-bounce-vst", action="store_true", help="With --simulate-stem: bounce fresh dry VST audio via live Rust host instead of reusing cached stems_dry_vst/<stem>.wav")
    ap.add_argument("--sim-patch", default=None, help="With --simulate-stem --sim-bounce-vst: test a specific Surge .fxp patch path read-only in temp memory")
    ap.add_argument("--sim-create-wt", action="store_true", help="With --simulate-stem --sim-bounce-vst: synthesize a fresh temporary surge_wavetable_creator .fxp from simulated MIDI + dry ref in temp memory")
    ap.add_argument("--sim-autosfz", action="store_true", help="With --simulate-stem: render existing AutoSFZ dry basis in memory")
    ap.add_argument("--sim-refine", action="store_true", help="With --simulate-stem: run refine_polyphonic_midi_pro from .orig.bak in memory")
    ap.add_argument("--sim-compare", default=None, help="With --simulate-stem: path to baseline simulation log for automated 7-axis differential regression verdict")
    ap.add_argument("--sim-fail-on-regression", action="store_true", help="With --simulate-stem: exit code 5 if automated 7-axis check emits REGRESSION_BLOCK")
    ap.add_argument("--simulate-mix", action="store_true", help="Canonical read-only pre-change full-mix Stage-5 MixOpt simulator: verifies Gate H1, D2 & Rolling-4s on ALL stems in ~10s with ZERO file overwrites")
    ap.add_argument("--target-window", default=None, help="Optional explicit targeted zoom window START:END (e.g. 0:16) written to diagnostics/targeted/ (default: 100%% full-song visuals ONLY)")
    ap.add_argument("--allow-failing-stems", action="store_true", help="Debug override: allow mastering even when full-song stem gates fail (default: HARD STOP exit 2)")
    ap.add_argument("--stop-on-reject", action="store_true", help="Halt cleanly (exit 4) if a stem is voted 'Wrong Sound' in the Live Approval Deck during the run")
    ap.add_argument("--mp3-zip", default=None, help="Optional path to output a comparison .zip with Original + Master 320k MP3s")
    args = ap.parse_args()
    if args.compose_recipe:
        import studio_compose_renderer as scr

        out_p = Path(args.out) if args.out else Path(args.compose_recipe).resolve().parent / f"{Path(args.compose_recipe).stem}_bounce"
        scr.run_studio_compose_recipe(Path(args.compose_recipe).resolve(), out_p.resolve())
        return
    if not args.handoff:
        ap.error("--handoff is required unless --compose-recipe is supplied")
    run_unified_handoff(args)


if __name__ == "__main__":
    main()
