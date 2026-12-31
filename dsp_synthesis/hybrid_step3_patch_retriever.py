#!/usr/bin/env python3
"""Part B-2A-2 (Arm 2, Director Entry 135): Read-Only `Step 3 e_timbre_dry_64` Dry-Patch Retrieval & Ranking.

Authoritative Scientific Scope (`D-PB2-P2`, `D-E135-2 / Arm 2`, `D-E135-4`):
1. Runs strictly atop Arm 1 (`B4` melodic MIDI cutover fixed, non-melodic stems unchanged).
2. Uses byte-frozen `H1_V8_STEP3_FACTORIZED` (`ab4881f1...`) EXCLUSIVELY in read-only mode via the
   `offline_guard_v126(allow_subprocess=False)`-sandboxed persistent child worker
   (`hybrid_b4_step3_bridge.extract_step3_k1_readout`), with ZERO retraining and ZERO frozen pin mutations.
3. Ranks canonical installed VST3/SFZ dry catalog candidates (retrieved via pure-acoustic
   `patch_embedding_index.query_patch_index`, zero melodic instrument word-matching) directly against the
   incumbent dry patch/layer stack using L2-normalized `e_timbre_dry_64` cosine similarity on real-signal
   dry bounces played with the exact Arm 1 `B4` MIDI inside `<= 12.0 s` exact-parity windows.
4. Enforces BOTH:
   - Explicit catalog-distance abstention (`abstain_out_of_catalog` / `keep_incumbent_within_margin`), and
   - Strict dry-acoustic non-regression rollback guard (`rollback_acoustic_guard`) verified directly on
     `DryH1`, 24-band Bark L1 spectral residual, `arm_c1_3` matched-note `|dOdd|` timbre delta, and
     unwrapped tuning integrity so passing stems NEVER regress.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import shutil
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# CRITICAL CUSTODY INVARIANT: never write `__pycache__` into `R71-Branch-G/branch/studies/`!
sys.dont_write_bytecode = True

import numpy as np
from scipy.signal import stft as _scipy_stft

ASS_ROOT = Path(__file__).resolve().parent
DOT_ROOT = ASS_ROOT.parent
RATE = 44100

# 24 critical Bark band edges (Hz) matching audio_diagnostics_pro / render_handoff
_BARK_EDGES_HZ: Tuple[float, ...] = (
    20.0, 100.0, 200.0, 300.0, 400.0, 510.0, 630.0, 770.0, 920.0, 1080.0, 1270.0, 1480.0,
    1720.0, 2000.0, 2320.0, 2700.0, 3150.0, 3700.0, 4400.0, 5300.0, 6400.0, 7700.0, 9500.0,
    12000.0, 15500.0,
)

# Default read-only `e_timbre_dry_64` catalog-distance & rollback policy thresholds
DEFAULT_MIN_CATALOG_COS: float = 0.72
DEFAULT_MIN_COS_GAIN: float = 0.015
DEFAULT_MAX_TUN_ERR_CT: float = 14.0
DEFAULT_MAX_TUN_SPREAD_CT: float = 18.0
DEFAULT_MAX_HEAVY_PER_BATCH: int = 3
DEFAULT_MAX_KONTAKT_PER_BATCH: int = 2
DEFAULT_MAX_TOTAL_PER_BATCH: int = 12
ELECTRI6ITY_TREBLE_SPLIT_MIDI: int = 62
ELECTRI6ITY_TREBLE_PICKUP_BOOST_DB: float = 0.0
_HEAVY_ENGINES = {"trilian", "keyscape", "kontakt"}


def build_kontakt_isolated_worker_script(ass_root: Path, *, multi_job: bool = True) -> str:
    """Return canonical OS-isolated Kontakt 8 worker script with 32 ms lookahead & pickup string balance.

    Physical pickup pole-piece balance (`ELECTRI6ITY_TREBLE_SPLIT_MIDI = 62`, `+11.0 dB` treble strings):
    Electri6ity's raw DI wound bass strings (`MIDI 40..57`) measure `+12..+17 dB` hotter than unwound
    treble strings (`MIDI 64..86`). When a track spans both registers, rendering the low & treble strings
    in two passes inside the SAME already-loaded Kontakt instance (ZERO extra VST loads/RAM!) restores
    flat `+-2 dB` fretboard balance across `SO`, `SMO Sustain`, `SMO Palm Mute`, and `Amped SO`.
    """
    hdr = (
        "import json, pathlib, sys\n"
        "import numpy as np\n"
        "import soundfile as sf\n"
        f"sys.path.insert(0, {str(ass_root)!r})\n"
        "import vst_host as vh\n"
        "from pedalboard import load_plugin\n"
        "def _render_pass(plg, notes, dur_ws, lc_s, pbv):\n"
        "    lc_n = int(round(max(0.0, float(lc_s)) * 44100))\n"
        "    evs = [(bytes((0xB0, 123, 0)), 0.0), (bytes((0xB0, 64, 0)), 0.0), (bytes((0xE0, pbv & 0x7F, (pbv >> 7) & 0x7F)), 0.0)]\n"
        "    for nt in notes:\n"
        "        p = max(0, min(127, int(nt['pitch']))); v = max(1, min(127, int(nt.get('vel', 90))))\n"
        "        st_t = max(0.0, float(nt['start'])); en_t = max(st_t + 0.015, min(dur_ws - 0.015, float(nt['end'])))\n"
        "        evs.append((bytes((0x90, p, v)), st_t)); evs.append((bytes((0x80, p, 0)), en_t))\n"
        "    evs.append((bytes((0xB0, 123, 0)), max(0.05, dur_ws + lc_s - 0.005)))\n"
        "    evs.sort(key=lambda z: (z[1], 0 if z[0][0] in (0x80, 0xB0) else 1))\n"
        "    y = plg(evs, duration=dur_ws + lc_s, sample_rate=44100, reset=False, buffer_size=512).T.astype(np.float32)\n"
        "    if float(np.max(np.abs(y))) < 1e-4 and len(notes) > 0:\n"
        "        vh._pump_host_events(2.5)\n"
        "        y = plg(evs, duration=dur_ws + lc_s, sample_rate=44100, reset=False, buffer_size=512).T.astype(np.float32)\n"
        "    if lc_n > 0 and len(y) > lc_n:\n"
        "        y = y[lc_n:]\n"
        "    _ = plg([(bytes((0xB0, 123, 0)), 0.0)], duration=0.12, sample_rate=44100, reset=False, buffer_size=512)\n"
        "    return y\n"
        "def _render_balanced(plg, ws):\n"
        "    pbv = int(ws.get('pb_val', 8192)); dur_ws = max(0.2, float(ws['dur_s']))\n"
        "    lc_s = max(0.0, float(ws.get('lookahead_comp_s', 0.0)))\n"
        "    t_split = int(ws.get('treble_split_midi', 0) or 0)\n"
        "    t_db = float(ws.get('treble_boost_db', 0.0) or 0.0)\n"
        "    ns = ws.get('notes') or []\n"
        "    if t_split > 0 and t_db > 0.1 and ns:\n"
        "        ns_lo = [n for n in ns if int(n['pitch']) < t_split]\n"
        "        ns_hi = [n for n in ns if int(n['pitch']) >= t_split]\n"
        "        if ns_lo and ns_hi:\n"
        "            y_lo = _render_pass(plg, ns_lo, dur_ws, lc_s, pbv)\n"
        "            y_hi = _render_pass(plg, ns_hi, dur_ws, lc_s, pbv)\n"
        "            n_m = min(len(y_lo), len(y_hi))\n"
        "            g_hi = float(10.0 ** (t_db / 20.0))\n"
        "            return (y_lo[:n_m] + np.float32(g_hi) * y_hi[:n_m]).astype(np.float32)\n"
        "    return _render_pass(plg, ns, dur_ws, lc_s, pbv)\n"
        "plg = load_plugin(str(vh.find_vst3('Kontakt 8.vst3')))\n"
        "vh._pump_host_events(1.0)\n"
    )
    if multi_job:
        return hdr + (
            "jobs = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
            "for j in jobs:\n"
            "    plg.raw_state = pathlib.Path(j['state']).read_bytes()\n"
            "    vh._pump_host_events(2.5)\n"
            "    _ = plg([(bytes((0x90, 57, 80)), 0.02), (bytes((0x80, 57, 0)), 0.15)], duration=0.25, sample_rate=44100, reset=False, buffer_size=512)\n"
            "    vh._pump_host_events(0.4)\n"
            "    for ws in j['wins']:\n"
            "        y = _render_balanced(plg, ws)\n"
            "        sf.write(ws['out_wav'], y, 44100, subtype='FLOAT')\n"
        )
    return hdr + (
        "j = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
        "plg.raw_state = pathlib.Path(j['state']).read_bytes()\n"
        "vh._pump_host_events(2.5)\n"
        "_ = plg([(bytes((0x90, 57, 80)), 0.02), (bytes((0x80, 57, 0)), 0.15)], duration=0.25, sample_rate=44100, reset=False, buffer_size=512)\n"
        "vh._pump_host_events(0.5)\n"
        "y = _render_balanced(plg, j)\n"
        "sf.write(j['out_wav'], y, 44100, subtype='FLOAT')\n"
    )


def apply_layer_vel_range(vel: int, vel_range: Any) -> int:
    """Affine-map MIDI velocity `[1..127]` into layer `vel_range = [lo, hi]` preserving dynamic contrast."""
    v_in = max(1, min(127, int(vel)))
    if not isinstance(vel_range, (list, tuple)) or len(vel_range) != 2:
        return v_in
    v_lo = max(1, min(127, int(vel_range[0])))
    v_hi = max(v_lo, min(127, int(vel_range[1])))
    mapped = int(round(v_lo + ((v_in - 1.0) / 126.0) * (v_hi - v_lo)))
    return max(v_lo, min(v_hi, mapped))


def fold_kontakt_playable_pitch(
    pitch: int,
    *,
    is_electri6ity: bool = True,
    p_min: int = 40,
    p_max: int = 86,
) -> Optional[int]:
    """Map MIDI pitch into Kontakt/Electri6ity's physical playable guitar range (`E2=40..D6=86`) without silent drops.

    - Prevents out-of-range notes `< 40` from triggering live Kontakt keyswitches (`24..39`) or `> 86` FX keys.
    - Octave-folds high-fret/harmonic detections (`> 86`) down into `[40..86]` and drop-D/C# low notes (`36..39`)
      up by `+12` instead of silently deleting phrases (preventing digital-silence eval windows like `Still Sound`
      `224-230 s`), while still dropping sub-`36` bass bleed.
    """
    p = int(pitch)
    if not is_electri6ity:
        return p if (p_min <= p <= p_max) else None
    if p < 36:
        return None
    while p > p_max:
        p -= 12
    while p < p_min:
        p += 12
    return p if (p_min <= p <= p_max) else None


def compute_electri6ity_detune_shift(
    notes: Sequence[Dict[str, Any]],
    *,
    t_st: int = 0,
    eff_tune_ct: float = 0.0,
    pb_range: float = 2.0,
) -> int:
    """Detect Eb-Standard (`Eb2=39`) or Drop-D (`D2=38`) guitar roots below Electri6ity's `E2=40` floor.

    When a guitar track plays real `Eb2`/`D2` roots (`>= max(2, 1.5%)` of notes), shifting MIDI up by
    `+1` or `+2` semitones and bending pitch down `-100` / `-200 ct` renders exact physical `Eb2` (`77.78 Hz`)
    / `D2` (`73.42 Hz`) without hitting Kontakt keyswitches (`< 40`) OR octave-folding roots up to `Eb3`/`D3`!
    """
    if not notes:
        return 0
    ps = [int(round(float(n.get("pitch", n.get("pitch_midi", 60))))) + int(t_st) for n in notes]
    n_39 = sum(1 for p in ps if p == 39)
    n_38 = sum(1 for p in ps if p == 38)
    n_low = n_38 + n_39
    min_cnt = max(2, int(math.ceil(0.015 * len(ps))))
    if n_low < min_cnt:
        return 0
    req = 2 if n_38 >= max(2, int(math.ceil(0.01 * len(ps)))) else 1
    max_pb_ct = max(0.0, 100.0 * float(pb_range) - 2.0)
    while req > 0 and abs(float(eff_tune_ct) - 100.0 * float(req)) > max_pb_ct:
        req -= 1
    return int(req)


def plan_ram_safe_vst_subbatches(
    all_entries: Sequence[Dict[str, Any]],
    vst_indices: Sequence[int],
    *,
    max_heavy: int = DEFAULT_MAX_HEAVY_PER_BATCH,
    max_kontakt: int = DEFAULT_MAX_KONTAKT_PER_BATCH,
    max_total: int = DEFAULT_MAX_TOTAL_PER_BATCH,
) -> List[List[int]]:
    """Partition VST3 audition indices into RAM-safe sub-batches (`<= 2` Kontakt, `<= 3` heavy, `<= 12` total)."""
    sub_batches: List[List[int]] = []
    cur_b: List[int] = []
    cur_heavy = 0
    cur_kontakt = 0
    for idx_e in vst_indices:
        engs_e = {str(l.get("engine", "")).lower() for l in (all_entries[idx_e].get("layers") or [])}
        if not engs_e and all_entries[idx_e].get("engine"):
            engs_e = {str(all_entries[idx_e]["engine"]).lower()}
        is_k = "kontakt" in engs_e
        is_h = bool(engs_e & _HEAVY_ENGINES)
        if cur_b and (
            len(cur_b) >= int(max_total)
            or (is_h and cur_heavy >= int(max_heavy))
            or (is_k and cur_kontakt >= int(max_kontakt))
        ):
            sub_batches.append(cur_b)
            cur_b = []
            cur_heavy = 0
            cur_kontakt = 0
        cur_b.append(int(idx_e))
        if is_h:
            cur_heavy += 1
        if is_k:
            cur_kontakt += 1
    if cur_b:
        sub_batches.append(cur_b)
    return sub_batches


def _l2_unit(vec: Sequence[float] | np.ndarray) -> Tuple[np.ndarray, float]:
    """Return `(unit_vec_f32, l2_norm)` with finite safety."""
    a = np.asarray(vec, dtype=np.float64).reshape(-1)
    if a.size == 0 or not np.all(np.isfinite(a)):
        return np.zeros(max(1, a.size), dtype=np.float32), 0.0
    nrm = float(np.linalg.norm(a))
    if nrm <= 1e-12 or not math.isfinite(nrm):
        return np.zeros_like(a, dtype=np.float32), 0.0
    return (a / nrm).astype(np.float32), nrm


def cosine_and_l2_distance(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> Tuple[float, float]:
    """Compute `(cosine_similarity, l2_distance_on_unit_sphere)` between two `e_timbre_dry_64` vectors."""
    ua, na = _l2_unit(a)
    ub, nb = _l2_unit(b)
    if na <= 1e-12 or nb <= 1e-12 or ua.size != ub.size:
        return 0.0, 2.0
    cos_v = float(np.clip(float(np.dot(ua.astype(np.float64), ub.astype(np.float64))), -1.0, 1.0))
    dist_v = float(np.linalg.norm(ua.astype(np.float64) - ub.astype(np.float64)))
    return cos_v, dist_v


def compute_bark_l1_db(ref_st: np.ndarray, cand_st: np.ndarray, sr: int = RATE) -> float:
    """Compute RMS-matched 24-band Bark spectral L1 distance (dB) on active frames using stereo power `0.5*(P_L+P_R)`."""
    r_arr = np.asarray(ref_st, dtype=np.float64)
    c_arr = np.asarray(cand_st, dtype=np.float64)
    if r_arr.ndim == 1:
        r_arr = np.column_stack([r_arr, r_arr])
    if c_arr.ndim == 1:
        c_arr = np.column_stack([c_arr, c_arr])
    n = min(len(r_arr), len(c_arr))
    if n < 2048:
        return 24.0
    r_arr = r_arr[:n, :2]
    c_arr = c_arr[:n, :2]
    r_rms = float(np.sqrt(0.5 * (np.mean(r_arr[:, 0] ** 2) + np.mean(r_arr[:, 1] ** 2)) + 1e-18))
    c_rms = float(np.sqrt(0.5 * (np.mean(c_arr[:, 0] ** 2) + np.mean(c_arr[:, 1] ** 2)) + 1e-18))
    if r_rms < 1e-6 or c_rms < 1e-6:
        return 24.0
    c_arr = c_arr * (r_rms / c_rms)

    f, _, ZrL = _scipy_stft(r_arr[:, 0].astype(np.float32), fs=sr, nperseg=2048, noverlap=1024)
    _, _, ZrR = _scipy_stft(r_arr[:, 1].astype(np.float32), fs=sr, nperseg=2048, noverlap=1024)
    _, _, ZcL = _scipy_stft(c_arr[:, 0].astype(np.float32), fs=sr, nperseg=2048, noverlap=1024)
    _, _, ZcR = _scipy_stft(c_arr[:, 1].astype(np.float32), fs=sr, nperseg=2048, noverlap=1024)
    Pr = 0.5 * ((ZrL.real ** 2 + ZrL.imag ** 2) + (ZrR.real ** 2 + ZrR.imag ** 2)).astype(np.float64)
    Pc = 0.5 * ((ZcL.real ** 2 + ZcL.imag ** 2) + (ZcR.real ** 2 + ZcR.imag ** 2)).astype(np.float64)
    ef = Pr.sum(axis=0)
    act = ef > max(1e-12, float(np.percentile(ef, 95)) * 0.02)
    if int(np.sum(act)) < 2:
        act = np.ones_like(ef, dtype=bool)
    Pr_m = Pr[:, act].mean(axis=1)
    Pc_m = Pc[:, act].mean(axis=1)

    br = np.zeros(len(_BARK_EDGES_HZ) - 1, dtype=np.float64)
    bc = np.zeros(len(_BARK_EDGES_HZ) - 1, dtype=np.float64)
    for bi in range(len(_BARK_EDGES_HZ) - 1):
        m = (f >= _BARK_EDGES_HZ[bi]) & (f < _BARK_EDGES_HZ[bi + 1])
        if np.any(m):
            br[bi] = float(Pr_m[m].sum())
            bc[bi] = float(Pc_m[m].sum())
    peak_r = max(float(np.max(br)), 1e-14)
    aud = br > peak_r * 1e-4  # within 40 dB of loudest Bark band
    if not np.any(aud):
        return 24.0
    floor = peak_r * 1e-6
    br_db = 10.0 * np.log10(br[aud] + floor)
    bc_db = 10.0 * np.log10(bc[aud] + floor)
    return float(np.mean(np.abs(br_db - bc_db)))


def _slice_notes_window(
    notes: Sequence[Dict[str, Any]],
    t0: float,
    t1: float,
) -> List[Dict[str, Any]]:
    """Slice and re-anchor notes strictly within `[t0, t1]` (`[0.0, t1 - t0]`)."""
    dur = max(0.0, float(t1) - float(t0))
    out: List[Dict[str, Any]] = []
    for n in notes:
        s = float(n.get("start", 0.0))
        e = float(n.get("end", s + 0.05))
        if e <= t0 + 0.02 or s >= t1 - 0.02:
            continue
        ns = max(0.0, s - t0)
        ne = min(dur, e - t0)
        if ne - ns < 0.02:
            continue
        out.append({
            "pitch": int(n.get("pitch", 60)),
            "start": round(ns, 5),
            "end": round(ne, 5),
            "vel": int(n.get("vel", n.get("velocity", 90))),
        })
    out.sort(key=lambda z: (z["start"], z["pitch"]))
    return out


def discover_timbre_changepoint_spans(
    ref_st: np.ndarray,
    notes: Sequence[Dict[str, Any]],
    *,
    span_start_s: float,
    span_end_s: float,
    sr: int = RATE,
    win_s: float = 6.0,
    hop_s: float = 3.0,
    min_side_s: float = 24.0,
    min_r2: float = 0.55,
    min_l1_db: float = 4.0,
    min_purity: float = 0.92,
    max_spans: int = 4,
) -> List[Dict[str, Any]]:
    """Detect genuine mid-song contiguous instrument/timbre switches using unaveraged stereo-power Bark24 trajectories.

    Uses exact variance reduction (`R^2 = 1 - SSE_split / SSE_total`) on active, MIDI-backed windows
    (`0.5*(|STFT_L|^2 + |STFT_R|^2)`, within `24 dB` of track `P90` so quiet fade-ins/outs never trigger false cuts).
    Splits only when BOTH sides are sustained (`>= min_side_s`), separated by `L1 >= min_l1_db`, explain
    `R^2 >= min_r2` of full-span spectral variance, and classify `>= min_purity` of windows cleanly on each side
    (e.g. `the_internet_girl / 06_bass` synth->plucked switch at `318 s`: `R^2=0.886, L1=6.77 dB, purity=100%/100%`,
    vs single-instrument controls `R^2 <= 0.34`).
    """
    t_lo = max(0.0, float(span_start_s))
    t_hi = min(len(ref_st) / float(sr), float(span_end_s))
    if t_hi - t_lo < 2.0 * float(min_side_s) + 4.0:
        return [{"t_start_s": round(t_lo, 2), "t_end_s": round(t_hi, 2), "auto_split": False}]

    arr = np.asarray(ref_st, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    elif arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    else:
        arr = arr[:, :2]

    i_lo = max(0, int(round(t_lo * sr)))
    i_hi = min(len(arr), int(round(t_hi * sr)))
    seg = arr[i_lo:i_hi]
    if len(seg) < 4096:
        return [{"t_start_s": round(t_lo, 2), "t_end_s": round(t_hi, 2), "auto_split": False}]

    n_fft, hop = 2048, 512
    f, t_rel, ZL = _scipy_stft(seg[:, 0], fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    _, _, ZR = _scipy_stft(seg[:, 1], fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    P = (0.5 * ((ZL.real ** 2 + ZL.imag ** 2) + (ZR.real ** 2 + ZR.imag ** 2))).astype(np.float64)
    t_abs = t_rel + t_lo

    n_b = len(_BARK_EDGES_HZ) - 1
    B = np.zeros((n_b, len(f)), dtype=np.float64)
    for bi in range(n_b):
        mb = (f >= _BARK_EDGES_HZ[bi]) & (f < _BARK_EDGES_HZ[bi + 1])
        if np.any(mb):
            B[bi, mb] = 1.0 / float(np.sum(mb))
    Bp = B @ P  # (24, T)
    tot_p = P.sum(axis=0)
    nz = tot_p[tot_p > 1e-12]
    if len(nz) < 40:
        return [{"t_start_s": round(t_lo, 2), "t_end_s": round(t_hi, 2), "auto_split": False}]
    p90_p = float(np.percentile(nz, 90))
    act = tot_p >= p90_p * (10.0 ** (-2.4))

    ws: List[Tuple[float, float]] = []
    vecs: List[np.ndarray] = []
    cur = t_lo
    while cur + win_s <= t_hi + 0.5:
        w1 = min(t_hi, cur + win_s)
        m = (t_abs >= cur) & (t_abs < w1) & act
        if int(np.sum(m)) >= 40 and len(_slice_notes_window(notes, cur, w1)) >= 1:
            bv = 10.0 * np.log10(Bp[:, m].mean(axis=1) + 1e-15)
            bv_rel = np.clip(bv - float(np.max(bv)), -36.0, 0.0)
            ws.append((cur, w1))
            vecs.append(bv_rel)
        cur += hop_s

    if len(vecs) < 12:
        return [{"t_start_s": round(t_lo, 2), "t_end_s": round(t_hi, 2), "auto_split": False}]
    V_all = np.stack(vecs, axis=0)

    def _snap_cut_to_note_gap(t_raw: float, lo_b: float, hi_b: float) -> float:
        """Snap split timestamp to the cleanest low-energy / MIDI-gap point within +-4.0s."""
        w_a = max(lo_b + 1.0, t_raw - 4.0)
        w_b = min(hi_b - 1.0, t_raw + 4.0)
        if w_b <= w_a:
            return round(t_raw, 2)
        grid = np.linspace(w_a, w_b, 33)
        best_t = t_raw
        best_cost = float("inf")
        for gt in grid:
            # Count notes crossing gt + local frame power
            cross = sum(1 for nt in notes if float(nt.get("start", 0.0)) < gt - 0.02 and float(nt.get("end", 0.0)) > gt + 0.02)
            mf = (t_abs >= gt - 0.15) & (t_abs <= gt + 0.15)
            loc_e = float(np.mean(tot_p[mf])) / max(p90_p, 1e-12) if np.any(mf) else 0.0
            cost = float(cross) * 2.0 + loc_e + 0.03 * abs(float(gt) - t_raw)
            if cost < best_cost:
                best_cost = cost
                best_t = float(gt)
        return round(best_t, 2)

    def _find_best_split(idxs: List[int]) -> Optional[Dict[str, Any]]:
        if len(idxs) < 12:
            return None
        V_sub = V_all[idxs]
        bm = np.percentile(V_sub, 90, axis=0) > -28.0
        if int(np.sum(bm)) < 2:
            return None
        Va = V_sub[:, bm]
        mu_all = Va.mean(axis=0)
        sse_all = float(np.sum((Va - mu_all) ** 2)) + 1e-9
        best_cand: Optional[Dict[str, Any]] = None
        for k in range(5, len(idxs) - 5):
            dur_l = ws[idxs[k - 1]][1] - ws[idxs[0]][0]
            dur_r = ws[idxs[-1]][1] - ws[idxs[k]][0]
            if dur_l < min_side_s or dur_r < min_side_s:
                continue
            mu1 = Va[:k].mean(axis=0)
            mu2 = Va[k:].mean(axis=0)
            sse_sp = float(np.sum((Va[:k] - mu1) ** 2) + np.sum((Va[k:] - mu2) ** 2))
            r2 = 1.0 - sse_sp / sse_all
            if r2 < min_r2:
                continue
            l1_b = float(np.mean(np.abs(mu1 - mu2)))
            if l1_b < min_l1_db:
                continue
            d1_l = np.mean(np.abs(Va[:k] - mu1), axis=1)
            d2_l = np.mean(np.abs(Va[:k] - mu2), axis=1)
            d1_r = np.mean(np.abs(Va[k:] - mu1), axis=1)
            d2_r = np.mean(np.abs(Va[k:] - mu2), axis=1)
            pur_l = float(np.mean(d1_l < d2_l))
            pur_r = float(np.mean(d2_r < d1_r))
            if min(pur_l, pur_r) < min_purity:
                continue
            if best_cand is None or r2 > best_cand["r2"]:
                best_cand = {
                    "k": k,
                    "t_raw": float(ws[idxs[k]][0]),
                    "r2": round(r2, 4),
                    "l1_db": round(l1_b, 3),
                    "purity_left": round(pur_l, 4),
                    "purity_right": round(pur_r, 4),
                }
        return best_cand

    def _find_best_2cut(idxs: List[int]) -> Optional[Dict[str, Any]]:
        """Exact O(n^2) 2-cut (3-regime A->B->C or A->B->A) changepoint solver when 1-cut merges two regimes."""
        m_n = len(idxs)
        if m_n < 18:
            return None
        V_sub = V_all[idxs]
        bm = np.percentile(V_sub, 90, axis=0) > -28.0
        if int(np.sum(bm)) < 2:
            return None
        Va = V_sub[:, bm]
        # Prefix sums for exact O(1) segment SSE & centroid evaluation (no cross-regime averaging!)
        cs1 = np.vstack([np.zeros((1, Va.shape[1]), dtype=np.float64), np.cumsum(Va, axis=0)])
        cs2 = np.vstack([np.zeros((1, Va.shape[1]), dtype=np.float64), np.cumsum(Va * Va, axis=0)])

        def _seg_mu_sse(a: int, b: int) -> Tuple[np.ndarray, float]:
            cnt = float(b - a)
            s1 = cs1[b] - cs1[a]
            s2 = cs2[b] - cs2[a]
            mu = s1 / cnt
            sse = float(np.sum(np.maximum(0.0, s2 - (s1 * s1) / cnt)))
            return mu, sse

        _, sse_all = _seg_mu_sse(0, m_n)
        sse_all = sse_all + 1e-9
        min_r2_3 = max(float(min_r2), 0.70)
        best_c2: Optional[Dict[str, Any]] = None
        for k1 in range(5, m_n - 10):
            if ws[idxs[k1 - 1]][1] - ws[idxs[0]][0] < min_side_s:
                continue
            mu1, sse1 = _seg_mu_sse(0, k1)
            for k2 in range(k1 + 5, m_n - 5):
                if ws[idxs[k2 - 1]][1] - ws[idxs[k1]][0] < min_side_s:
                    continue
                if ws[idxs[-1]][1] - ws[idxs[k2]][0] < min_side_s:
                    continue
                mu2, sse2 = _seg_mu_sse(k1, k2)
                mu3, sse3 = _seg_mu_sse(k2, m_n)
                r2_3 = 1.0 - (sse1 + sse2 + sse3) / sse_all
                if r2_3 < min_r2_3:
                    continue
                # REDUCTION_OK: axis=audible_bark_bands_L1_separation | risk=single_band_switch | preserved=each_adjacent_regime_pair_verified_independently
                l1_12 = float(np.mean(np.abs(mu1 - mu2)))
                # REDUCTION_OK: axis=audible_bark_bands_L1_separation | risk=single_band_switch | preserved=each_adjacent_regime_pair_verified_independently
                l1_23 = float(np.mean(np.abs(mu2 - mu3)))
                if min(l1_12, l1_23) < min_l1_db:
                    continue
                # Check per-window purity of all 3 regimes against their adjacent centroids
                # REDUCTION_OK: axis=audible_bark_bands_per_window_dist | risk=single_band_outlier | preserved=per_window_classification_purity_checked_per_regime
                d_1_1 = np.mean(np.abs(Va[:k1] - mu1), axis=1)
                # REDUCTION_OK: axis=audible_bark_bands_per_window_dist | risk=single_band_outlier | preserved=per_window_classification_purity_checked_per_regime
                d_1_2 = np.mean(np.abs(Va[:k1] - mu2), axis=1)
                # REDUCTION_OK: axis=audible_bark_bands_per_window_dist | risk=single_band_outlier | preserved=per_window_classification_purity_checked_per_regime
                d_2_1 = np.mean(np.abs(Va[k1:k2] - mu1), axis=1)
                # REDUCTION_OK: axis=audible_bark_bands_per_window_dist | risk=single_band_outlier | preserved=per_window_classification_purity_checked_per_regime
                d_2_2 = np.mean(np.abs(Va[k1:k2] - mu2), axis=1)
                # REDUCTION_OK: axis=audible_bark_bands_per_window_dist | risk=single_band_outlier | preserved=per_window_classification_purity_checked_per_regime
                d_2_3 = np.mean(np.abs(Va[k1:k2] - mu3), axis=1)
                # REDUCTION_OK: axis=audible_bark_bands_per_window_dist | risk=single_band_outlier | preserved=per_window_classification_purity_checked_per_regime
                d_3_2 = np.mean(np.abs(Va[k2:] - mu2), axis=1)
                # REDUCTION_OK: axis=audible_bark_bands_per_window_dist | risk=single_band_outlier | preserved=per_window_classification_purity_checked_per_regime
                d_3_3 = np.mean(np.abs(Va[k2:] - mu3), axis=1)
                pur1 = float(np.sum(d_1_1 < d_1_2)) / float(k1)
                pur2 = float(np.sum((d_2_2 < d_2_1) & (d_2_2 < d_2_3))) / float(k2 - k1)
                pur3 = float(np.sum(d_3_3 < d_3_2)) / float(m_n - k2)
                if min(pur1, pur2, pur3) < min_purity:
                    continue
                if best_c2 is None or r2_3 > best_c2["r2"]:
                    best_c2 = {
                        "k1": k1,
                        "k2": k2,
                        "t_raw1": float(ws[idxs[k1]][0]),
                        "t_raw2": float(ws[idxs[k2]][0]),
                        "r2": round(r2_3, 4),
                        "l1_db": round(min(l1_12, l1_23), 3),
                        "purity_min": round(min(pur1, pur2, pur3), 4),
                    }
        return best_c2

    segments: List[Dict[str, Any]] = [{
        "t_start_s": round(t_lo, 2),
        "t_end_s": round(t_hi, 2),
        "idxs": list(range(len(ws))),
        "auto_split": False,
        "split_evidence": None,
    }]
    while len(segments) < max(1, int(max_spans)):
        best_seg_i = -1
        best_sp: Optional[Dict[str, Any]] = None
        for si, sg in enumerate(segments):
            sp = _find_best_split(sg["idxs"])
            if sp is not None and (best_sp is None or sp["r2"] > best_sp["r2"]):
                best_sp = sp
                best_seg_i = si
        if best_sp is not None and best_seg_i >= 0:
            sg = segments[best_seg_i]
            k = int(best_sp["k"])
            t_cut = _snap_cut_to_note_gap(best_sp["t_raw"], sg["t_start_s"], sg["t_end_s"])
            if t_cut - sg["t_start_s"] < min_side_s or sg["t_end_s"] - t_cut < min_side_s:
                break
            ev = {
                "t_cut_s": t_cut,
                "r2": best_sp["r2"],
                "l1_db": best_sp["l1_db"],
                "purity_left": best_sp["purity_left"],
                "purity_right": best_sp["purity_right"],
            }
            left_sg = {
                "t_start_s": sg["t_start_s"],
                "t_end_s": t_cut,
                "idxs": sg["idxs"][:k],
                "auto_split": True,
                "split_evidence": ev,
            }
            right_sg = {
                "t_start_s": t_cut,
                "t_end_s": sg["t_end_s"],
                "idxs": sg["idxs"][k:],
                "auto_split": True,
                "split_evidence": ev,
            }
            segments[best_seg_i : best_seg_i + 1] = [left_sg, right_sg]
            continue
        # Fallback to exact 2-cut (3-regime A->B->C / A->B->A) when 1-cut cannot isolate a 3-way split!
        if len(segments) + 2 <= max(1, int(max_spans)):
            best_s2_i = -1
            best_sp2: Optional[Dict[str, Any]] = None
            for si, sg in enumerate(segments):
                sp2 = _find_best_2cut(sg["idxs"])
                if sp2 is not None and (best_sp2 is None or sp2["r2"] > best_sp2["r2"]):
                    best_sp2 = sp2
                    best_s2_i = si
            if best_sp2 is not None and best_s2_i >= 0:
                sg = segments[best_s2_i]
                k1, k2 = int(best_sp2["k1"]), int(best_sp2["k2"])
                tc1 = _snap_cut_to_note_gap(best_sp2["t_raw1"], sg["t_start_s"], sg["t_end_s"])
                tc2 = _snap_cut_to_note_gap(best_sp2["t_raw2"], tc1 + 1.0, sg["t_end_s"])
                if (tc1 - sg["t_start_s"] >= min_side_s) and (tc2 - tc1 >= min_side_s) and (sg["t_end_s"] - tc2 >= min_side_s):
                    ev2 = {
                        "t_cuts_s": [tc1, tc2],
                        "r2": best_sp2["r2"],
                        "l1_db": best_sp2["l1_db"],
                        "purity_min": best_sp2["purity_min"],
                    }
                    segments[best_s2_i : best_s2_i + 1] = [
                        {"t_start_s": sg["t_start_s"], "t_end_s": tc1, "idxs": sg["idxs"][:k1], "auto_split": True, "split_evidence": ev2},
                        {"t_start_s": tc1, "t_end_s": tc2, "idxs": sg["idxs"][k1:k2], "auto_split": True, "split_evidence": ev2},
                        {"t_start_s": tc2, "t_end_s": sg["t_end_s"], "idxs": sg["idxs"][k2:], "auto_split": True, "split_evidence": ev2},
                    ]
                    continue
        break

    return [
        {
            "t_start_s": round(float(s["t_start_s"]), 2),
            "t_end_s": round(float(s["t_end_s"]), 2),
            "auto_split": bool(s["auto_split"]),
            "split_evidence": s.get("split_evidence"),
        }
        for s in segments
    ]


def discover_active_eval_windows(
    ref_st: np.ndarray,
    notes: Sequence[Dict[str, Any]],
    *,
    span_start_s: float,
    span_end_s: float,
    sr: int = RATE,
    win_s: float = 10.0,
    max_windows: int = 4,
) -> List[Tuple[float, float]]:
    """Select up to `max_windows` contrasting, non-overlapping `<= 12.0 s` active windows inside `[span_start_s, span_end_s]`.

    Covers peak-energy, earliest active, brightest-centroid (catches HF/tine spikes), and most temporally/spectrally
    contrasting sections across the full span using stereo power `0.5*(P_L + P_R)`.
    """
    total_s = len(ref_st) / float(sr)
    t_lo = max(0.0, float(span_start_s))
    t_hi = min(total_s, float(span_end_s))
    eff_win = min(12.0, float(win_s))
    if t_hi - t_lo <= eff_win + 0.5:
        if t_hi - t_lo >= 1.5 and len(_slice_notes_window(notes, t_lo, t_hi)) >= 1:
            return [(round(t_lo, 2), round(t_hi, 2))]
        return [(round(t_lo, 2), round(min(total_s, max(t_hi, t_lo + 2.0)), 2))]

    # Stereo power `0.5 * (L^2 + R^2)` so anti-phase stereo pads/chorus never cancel out!
    if ref_st.ndim == 2 and ref_st.shape[1] >= 2:
        ref_l = ref_st[:, 0].astype(np.float64)
        ref_r = ref_st[:, 1].astype(np.float64)
        ref_pwr = 0.5 * (ref_l ** 2 + ref_r ** 2)
    else:
        ref_l = ref_st.reshape(-1).astype(np.float64)
        ref_r = ref_l
        ref_pwr = ref_l ** 2

    # Fast coarse stereo-power spectral centroid on 1s blocks so brightest/darkest contrasting windows are visible
    blk_n = max(1024, int(sr))
    n_blk = max(1, len(ref_l) // blk_n)
    f_blk = np.fft.rfftfreq(blk_n, d=1.0 / float(sr))
    blk_cent = np.zeros(n_blk, dtype=np.float64)
    for bi in range(n_blk):
        s0, s1 = bi * blk_n, (bi + 1) * blk_n
        if s1 <= int(t_lo * sr) - blk_n or s0 >= int(t_hi * sr) + blk_n:
            continue
        p_b = 0.5 * (np.abs(np.fft.rfft(ref_l[s0:s1])) ** 2 + np.abs(np.fft.rfft(ref_r[s0:s1])) ** 2)
        blk_cent[bi] = float(np.sum(f_blk * p_b) / (np.sum(p_b) + 1e-18))

    hop_s = 2.0
    cands: List[Tuple[float, float, float, int, float]] = []
    cur = t_lo
    while cur + eff_win <= t_hi + 1e-6:
        w0 = cur
        w1 = min(t_hi, cur + eff_win)
        wn = _slice_notes_window(notes, w0, w1)
        if len(wn) >= 2:
            i0 = int(round(w0 * sr))
            i1 = min(len(ref_pwr), int(round(w1 * sr)))
            rms = float(np.sqrt(np.mean(ref_pwr[i0:i1]) + 1e-18)) if i1 > i0 else 0.0
            if rms > 1e-4:
                b0 = max(0, min(n_blk - 1, int(w0)))
                b1 = max(b0 + 1, min(n_blk, int(math.ceil(w1))))
                # P90 centroid preserves short bright/HF bursts inside a window (never flattened by median!)
                cent = float(np.percentile(blk_cent[b0:b1], 90)) if b1 > b0 else 0.0
                cands.append((w0, w1, rms, len(wn), cent))
        cur += hop_s

    if not cands:
        # Relax to >= 1 note
        cur = t_lo
        while cur + eff_win <= t_hi + 1e-6:
            w0 = cur
            w1 = min(t_hi, cur + eff_win)
            wn = _slice_notes_window(notes, w0, w1)
            i0 = int(round(w0 * sr))
            i1 = min(len(ref_pwr), int(round(w1 * sr)))
            # REDUCTION_OK: axis=within_single_window_rms | risk=sub_window_quiet | preserved=all_candidate_windows_kept_for_4win_selection
            rms = float(np.sqrt(np.mean(ref_pwr[i0:i1]) + 1e-18)) if i1 > i0 else 0.0
            if len(wn) >= 1 and rms > 1e-5:
                b0 = max(0, min(n_blk - 1, int(w0)))
                b1 = max(b0 + 1, min(n_blk, int(math.ceil(w1))))
                cent = float(np.percentile(blk_cent[b0:b1], 90)) if b1 > b0 else 0.0
                cands.append((w0, w1, rms, len(wn), cent))
            cur += hop_s

    if not cands:
        return [(round(t_lo, 2), round(min(t_hi, t_lo + eff_win), 2))]

    def _non_overlapping(pool: List[Tuple[float, float, float, int, float]], picked: List[Tuple[float, float]], min_rms: float) -> List[Tuple[float, float, float, int, float]]:
        out_p = []
        for c in pool:
            if c[2] < min_rms:
                continue
            if all((c[1] <= p[0] + 0.5 or c[0] >= p[1] - 0.5) for p in picked):
                out_p.append(c)
        return out_p

    # Window 1: peak-energy active window (strongest SNR for timbre matching)
    best_peak = max(cands, key=lambda z: (z[2] * math.sqrt(min(z[3], 24)), z[2]))
    chosen: List[Tuple[float, float]] = [(round(best_peak[0], 2), round(best_peak[1], 2))]
    min_aud_rms = best_peak[2] * 0.25

    if max_windows >= 2:
        # Window 2: earliest non-overlapping audible window (captures intros / opening chords cleanly!)
        non_ov = _non_overlapping(cands, chosen, min_aud_rms)
        if non_ov:
            earliest = min(non_ov, key=lambda z: z[0])
            chosen.append((round(earliest[0], 2), round(earliest[1], 2)))

    if max_windows >= 3:
        # Window 3: brightest-centroid non-overlapping window (catches HF/tine/attack sizzle spikes!)
        non_ov = _non_overlapping(cands, chosen, min_aud_rms)
        if non_ov:
            brightest = max(non_ov, key=lambda z: (z[4], z[2]))
            chosen.append((round(brightest[0], 2), round(brightest[1], 2)))

    while len(chosen) < max_windows:
        # Additional contrasting windows: maximize temporal spread across remaining span
        non_ov = _non_overlapping(cands, chosen, min_aud_rms)
        if not non_ov:
            break
        farthest = max(
            non_ov,
            key=lambda z: (min(abs(0.5 * (z[0] + z[1]) - 0.5 * (p[0] + p[1])) for p in chosen), z[2]),
        )
        chosen.append((round(farthest[0], 2), round(farthest[1], 2)))

    chosen.sort(key=lambda z: z[0])
    return chosen


def group_non_sfz_layer_spans(
    layers: Sequence[Dict[str, Any]],
    song_dur_s: float,
) -> List[Dict[str, Any]]:
    """Group non-SFZ layers by their active time span `(t_start_s, t_end_s)` cleanly."""
    non_sfz = [dict(l) for l in (layers or []) if str(l.get("engine", "")).lower() != "sfz"]
    if not non_sfz:
        return []
    groups: Dict[Tuple[float, float], List[Dict[str, Any]]] = {}
    order: List[Tuple[float, float]] = []
    for lyr in non_sfz:
        ts0 = float(lyr["t_start_s"]) if lyr.get("t_start_s") is not None else 0.0
        ts1 = float(lyr["t_end_s"]) if lyr.get("t_end_s") is not None else float(song_dur_s)
        key = (round(ts0, 2), round(ts1, 2))
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(lyr)
    spans: List[Dict[str, Any]] = []
    for (ts0, ts1) in order:
        has_explicit_bounds = any(
            (l.get("t_start_s") is not None or l.get("t_end_s") is not None)
            for l in groups[(ts0, ts1)]
        )
        spans.append({
            "t_start_s": ts0,
            "t_end_s": ts1,
            "explicit_bounds": has_explicit_bounds,
            "layers": groups[(ts0, ts1)],
        })
    return spans


def measure_framewise_f0_pitch_instability_ct(
    wav_st: np.ndarray,
    notes: Sequence[Dict[str, Any]],
    *,
    sr: int = RATE,
    a4_ref_hz: float = 440.0,
) -> Dict[str, Any]:
    """Pure, exact `c^0` & `L<->R` swap-invariant sustained-note `f0` glissando / pitch-drift detector (`[P-PB3A-N1]`).

    Tracks the local spectral peak within `+-1.5 st` around each sustained note's nominal `f0` (falling back
    to `2*f0` when `H1` is weak) across `4096`-pt Hann STFT frames (`hop=512`, `~11.6 ms`), excluding the first
    `60 ms` attack transient and last `40 ms` release tail, using stereo power `0.5*(|STFT_L|^2 + |STFT_R|^2)`.
    Catches pitch-gliding / heavy-LFO-detune synth presets (e.g. `surge:Pads/Gliss Movement`) that pass static
    time-averaged tuning checks.
    """
    x = np.asarray(wav_st, dtype=np.float32)
    if x.ndim == 1:
        x = np.column_stack([x, x]).astype(np.float32)
    elif x.ndim == 2 and x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1).astype(np.float32)
    else:
        x = x[:, :2].astype(np.float32)
    n_s = int(x.shape[0])
    n_fft = 4096
    nfft_zp = 16384  # 4x zero-padded frequency grid (df=2.69 Hz) prevents 300-500ct bin quantization on <160Hz guitar/bass roots!
    hop = 512
    if n_s < n_fft or not notes:
        return {
            "n_sustained_notes_tracked": 0,
            "median_pitch_span_ct": 0.0,
            "p90_pitch_span_ct": 0.0,
            "max_pitch_span_ct": 0.0,
        }
    from scipy.signal import stft as _stft_g  # noqa: PLC0415

    freqs, times, z_l = _stft_g(x[:, 0].astype(np.float64), fs=float(sr), nperseg=n_fft, noverlap=n_fft - hop, nfft=nfft_zp, boundary=None, padded=False)
    _, _, z_r = _stft_g(x[:, 1].astype(np.float64), fs=float(sr), nperseg=n_fft, noverlap=n_fft - hop, nfft=nfft_zp, boundary=None, padded=False)
    P = 0.5 * (np.abs(z_l) ** 2 + np.abs(z_r) ** 2)  # exact c^0 ratio & L<->R invariant
    if P.shape[1] < 4:
        return {
            "n_sustained_notes_tracked": 0,
            "median_pitch_span_ct": 0.0,
            "p90_pitch_span_ct": 0.0,
            "max_pitch_span_ct": 0.0,
        }
    df = float(freqs[1] - freqs[0]) if len(freqs) >= 2 else (float(sr) / float(nfft_zp))
    dt = float(times[1] - times[0]) if len(times) >= 2 else (float(hop) / float(sr))
    t0_grid = float(times[0])
    n_bins, n_frames = P.shape
    spans_ct: List[float] = []

    parsed_notes = [
        (
            int(round(float(n.get("pitch", n.get("pitch_midi", 60))))),
            float(n.get("start", n.get("onset_s", 0.0))),
            float(n.get("end", n.get("offset_s", float(n.get("start", n.get("onset_s", 0.0)))))),
        )
        for n in notes
    ]

    for idx_nt, (pm, st_s, en_s) in enumerate(parsed_notes):
        dur = en_s - st_s
        if dur < 0.28 or pm < 24 or pm > 104:
            continue
        b0_s = st_s + 0.060
        b1_s = min(en_s - 0.035, st_s + 1.80)
        if b1_s - b0_s < 0.16:
            continue
        f_idx0 = max(0, int(round((b0_s - t0_grid) / max(dt, 1e-6))))
        f_idx1 = min(n_frames, int(round((b1_s - t0_grid) / max(dt, 1e-6))))
        if f_idx1 - f_idx0 < 8:
            continue
        f0_nom = float(a4_ref_hz) * (2.0 ** ((pm - 69.0) / 12.0))
        # Collect overlapping chord-neighbor fundamentals to avoid measuring polyphonic chord-tone
        # intervals (`+-1..2 st` inside the `+-1.5 st` search band) as single-note pitch glissando!
        ov_f0s = [
            float(a4_ref_hz) * (2.0 ** ((pm2 - 69.0) / 12.0))
            for j_nt, (pm2, st2, en2) in enumerate(parsed_notes)
            if j_nt != idx_nt and pm2 != pm and en2 > b0_s and st2 < b1_s
        ]
        # Choose stronger uncontaminated harmonic (prefer >=130 Hz H2/H3 on low guitar/bass roots for crisp cents precision!)
        best_f_nom = f0_nom
        best_e = -1.0
        mult_cand = (2.0, 3.0, 1.0) if f0_nom < 150.0 else (1.0, 2.0)
        for mult in mult_cand:
            ft = f0_nom * mult
            if ft < 55.0 or ft > 0.42 * float(sr):
                continue
            if f0_nom < 150.0 and mult == 1.0 and best_e > 1e-24:
                break
            f_lo_chk = ft * (2.0 ** (-1.75 / 12.0))
            f_hi_chk = ft * (2.0 ** (1.75 / 12.0))
            contaminated = False
            for f2 in ov_f0s:
                for h2 in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0):
                    fh2 = f2 * h2
                    if f_lo_chk <= fh2 <= f_hi_chk:
                        contaminated = True
                        break
                    if fh2 > f_hi_chk:
                        break
                if contaminated:
                    break
            if contaminated:
                continue
            k_lo = max(1, int(math.floor((ft * (2.0 ** (-1.5 / 12.0))) / df)))
            k_hi = min(n_bins - 2, int(math.ceil((ft * (2.0 ** (1.5 / 12.0))) / df)))
            if k_hi <= k_lo + 1:
                continue
            sub_e = float(np.mean(np.max(P[k_lo : k_hi + 1, f_idx0:f_idx1], axis=0)))
            if sub_e > best_e:
                best_e = sub_e
                best_f_nom = ft
        if best_e <= 1e-24:
            continue
        k_lo = max(1, int(math.floor((best_f_nom * (2.0 ** (-1.5 / 12.0))) / df)))
        k_hi = min(n_bins - 2, int(math.ceil((best_f_nom * (2.0 ** (1.5 / 12.0))) / df)))
        sub_P = P[k_lo : k_hi + 1, f_idx0:f_idx1]
        frame_pks = np.max(sub_P, axis=0)
        pk_max = float(np.max(frame_pks))
        if pk_max <= 1e-24:
            continue
        active_cols = np.where(frame_pks >= pk_max * (10.0 ** (-18.0 / 10.0)))[0]
        if len(active_cols) < 8:
            continue
        cts: List[float] = []
        for ci in active_cols:
            col = sub_P[:, int(ci)]
            loc_k = int(np.argmax(col))
            g_k = k_lo + loc_k
            # Log-power parabolic sub-bin refinement
            if 1 <= g_k < n_bins - 1:
                y_m = math.log(float(P[g_k - 1, f_idx0 + int(ci)]) + 1e-30)
                y_0 = math.log(float(P[g_k, f_idx0 + int(ci)]) + 1e-30)
                y_p = math.log(float(P[g_k + 1, f_idx0 + int(ci)]) + 1e-30)
                denom = (y_m - 2.0 * y_0 + y_p)
                delta = float(np.clip(0.5 * (y_m - y_p) / denom, -0.5, 0.5)) if abs(denom) > 1e-12 else 0.0
            else:
                delta = 0.0
            f_est = max(1.0, (float(g_k) + delta) * df)
            ct = 1200.0 * math.log2(f_est / best_f_nom)
            cts.append(ct)
        if len(cts) >= 8:
            arr_ct = np.asarray(cts, dtype=np.float64)
            spans_ct.append(float(np.percentile(arr_ct, 90) - np.percentile(arr_ct, 10)))

    if not spans_ct:
        return {
            "n_sustained_notes_tracked": 0,
            "median_pitch_span_ct": 0.0,
            "p90_pitch_span_ct": 0.0,
            "max_pitch_span_ct": 0.0,
        }
    sp = np.asarray(spans_ct, dtype=np.float64)
    return {
        "n_sustained_notes_tracked": int(len(spans_ct)),
        # REDUCTION_OK: axis=across_sustained_notes_summary | risk=hides_single_gliss_note | preserved=p90_and_max_pitch_span_ct_kept_alongside_median
        "median_pitch_span_ct": round(float(np.median(sp)), 2),
        "p90_pitch_span_ct": round(float(np.percentile(sp, 90)), 2),
        "max_pitch_span_ct": round(float(np.max(sp)), 2),
    }


def measure_harmonic_beating_fwhm_ct(
    wav_st: np.ndarray,
    notes: Sequence[Dict[str, Any]],
    *,
    sr: int = RATE,
    a4_ref_hz: float = 440.0,
) -> Dict[str, Any]:
    """Pure, exact `c^0` gain-invariant & `L<->R` swap-invariant harmonic beating / dual-oscillator detune detector.

    Measures window-deconvolved partial FWHM (cents) and split-peak incidence (`>= -6 dB` secondary lobe
    10..65 ct away) on stereo power `0.5*(|FFT_L|^2 + |FFT_R|^2)` over sustained note bodies (`>= 0.24 s`),
    catching dual-oscillator detuned patches (e.g. `trilian:Growling Juno Saw`) before full-song adoption.
    """
    x = np.asarray(wav_st, dtype=np.float64)
    if x.ndim == 1:
        x = np.column_stack([x, x])
    elif x.ndim == 2 and x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    else:
        x = x[:, :2]
    n_s = int(x.shape[0])
    if n_s < 4096 or not notes:
        return {
            "n_notes_tracked": 0,
            "excess_fwhm_p90_ct": 0.0,
            "excess_fwhm_max_ct": 0.0,
            "split_peak_frac": 0.0,
        }

    excess_fwhms: List[float] = []
    n_split = 0
    ct_grid = np.linspace(-70.0, 70.0, 141, dtype=np.float64)  # 1 ct resolution

    for nt in notes:
        pm = int(round(float(nt.get("pitch", nt.get("pitch_midi", 60)))))
        st_s = float(nt.get("start", nt.get("onset_s", 0.0)))
        en_s = float(nt.get("end", nt.get("offset_s", st_s)))
        if (en_s - st_s) < 0.24 or pm < 24 or pm > 96:
            continue
        i0 = max(0, int(round((st_s + 0.055) * sr)))
        i1 = min(n_s, int(round(min(en_s - 0.030, st_s + 1.50) * sr)))
        seg_len = i1 - i0
        if seg_len < 4096:
            continue
        # Never truncate seg_len! Zero-pad to >= max(65536, next_pow2(seg_len)) so df <= 0.67 Hz
        # and Hann mainlobe FWHM `1.44 * sr / seg_len` matches the actual FFT resolution 1:1.
        n_fft = max(65536, 1 << (seg_len - 1).bit_length())
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
        w_h = np.hanning(seg_len)
        zl = np.fft.rfft(x[i0:i1, 0] * w_h, n=n_fft)
        zr = np.fft.rfft(x[i0:i1, 1] * w_h, n=n_fft)
        P = 0.5 * ((zl.real ** 2 + zl.imag ** 2) + (zr.real ** 2 + zr.imag ** 2))
        f0_nom = float(a4_ref_hz) * (2.0 ** ((pm - 69.0) / 12.0))

        # Prefer H2/H3 for bass/mid notes (sharp relative resolution) and H1/H2 for upper notes
        cand_harm = (2.0, 3.0, 1.0) if f0_nom < 180.0 else (1.0, 2.0, 3.0)
        best_fh = 0.0
        best_pk = 0.0
        for mult in cand_harm:
            fh = f0_nom * mult
            if fh < 130.0 or fh > 3600.0 or fh > 0.40 * float(sr):
                continue
            f_q = fh * (2.0 ** (ct_grid / 1200.0))
            p_q = np.interp(f_q, freqs, P)
            pk_v = float(np.max(p_q))
            if pk_v > best_pk:
                best_pk = pk_v
                best_fh = fh
        if best_fh <= 0.0 or best_pk <= 1e-24:
            continue

        f_q = best_fh * (2.0 ** (ct_grid / 1200.0))
        p_q = np.interp(f_q, freqs, P)
        pk_idx = int(np.argmax(p_q))
        pk_v = float(p_q[pk_idx])
        if pk_v <= 1e-24:
            continue
        p_rel = p_q / pk_v

        # Outer -3 dB span (FWHM) including any split dual-oscillator doublet >= 0.50 peak!
        above_half = np.where(p_rel >= 0.50)[0]
        if len(above_half) < 2:
            raw_fwhm_ct = 0.0
        else:
            raw_fwhm_ct = float(ct_grid[int(above_half[-1])] - ct_grid[int(above_half[0])])

        # Subtract theoretical Hann mainlobe FWHM (`1.44 * sr / seg_len` Hz); ONLY on genuinely fast-decaying
        # plucks/palm-mutes (`last_quarter_rms < 0.25 * first_quarter_rms`), also account for the physical
        # Lorentzian exponential-decay linewidth so sustained beating synths (`Contract 67`) NEVER lose sensitivity!
        win_bw_hz = 1.44 * float(sr) / float(seg_len)
        b20 = max(1, int(round(0.020 * sr)))
        n_b20 = seg_len // b20
        if n_b20 >= 6:
            seg_p = 0.5 * (x[i0 : i0 + n_b20 * b20, 0] ** 2 + x[i0 : i0 + n_b20 * b20, 1] ** 2).reshape(n_b20, b20)
            # REDUCTION_OK: axis=20ms_frame_envelope_energy | risk=sub_20ms_transient | preserved=full_fft_fwhm_and_split_peak_computed_on_raw_samples
            blk_e = np.sum(seg_p, axis=1)
            q_n = max(1, n_b20 // 4)
            e_first = float(np.max(blk_e[:q_n]))
            e_last = float(np.max(blk_e[-q_n:]))
            if e_first > 1e-20 and e_last < 0.0625 * e_first:  # RMS decayed > 4x (< -12 dB) across note body = fast pluck
                t_eff_s = float(np.sum(blk_e) / max(float(np.max(blk_e)), 1e-24)) * (float(b20) / float(sr))
                t_eff_s = float(np.clip(t_eff_s, 0.025, float(seg_len) / float(sr)))
                win_bw_hz = max(win_bw_hz, 0.65 / t_eff_s)
        win_fwhm_ct = 1200.0 * math.log2((best_fh + 0.5 * win_bw_hz) / max(1.0, best_fh - 0.5 * win_bw_hz))
        exc_ct = max(0.0, raw_fwhm_ct - win_fwhm_ct)
        excess_fwhms.append(exc_ct)

        # Split-peak check: local maximum >= -6 dB (`0.25`) separated by >= 10 ct with a >= 1.5 dB valley between
        has_split = False
        for ki in range(2, len(p_rel) - 2):
            if abs(ki - pk_idx) < 10:
                continue
            if p_rel[ki] >= 0.25 and p_rel[ki] >= p_rel[ki - 1] and p_rel[ki] >= p_rel[ki + 1]:
                lo_i, hi_i = (pk_idx, ki) if pk_idx < ki else (ki, pk_idx)
                valley = float(np.min(p_rel[lo_i : hi_i + 1]))
                if valley <= p_rel[ki] * 0.72:
                    has_split = True
                    break
        if has_split:
            n_split += 1

    if not excess_fwhms:
        return {
            "n_notes_tracked": 0,
            "excess_fwhm_p90_ct": 0.0,
            "excess_fwhm_max_ct": 0.0,
            "split_peak_frac": 0.0,
        }
    arr_f = np.asarray(excess_fwhms, dtype=np.float64)
    return {
        "n_notes_tracked": int(len(excess_fwhms)),
        "excess_fwhm_p90_ct": round(float(np.percentile(arr_f, 90)), 2),
        "excess_fwhm_max_ct": round(float(np.max(arr_f)), 2),
        "split_peak_frac": round(float(n_split) / float(len(excess_fwhms)), 3),
    }


def is_candidate_tuning_valid_against_ref_and_inc(
    inc: Dict[str, Any],
    cand: Dict[str, Any],
    *,
    max_tun_err_ct: float = DEFAULT_MAX_TUN_ERR_CT,
    max_tun_spread_ct: float = DEFAULT_MAX_TUN_SPREAD_CT,
) -> Tuple[bool, str]:
    """Verify full-span multi-tile unwrapped tuning integrity with expressive-bend incumbent corroboration.

    1. Direct strict check: requires `r >= 0.40`, `|worst_ct| <= max_tun_err_ct`, `P90(|ct|) <= max_tun_err_ct`,
       and `spread <= max_tun_spread_ct`.
    2. Incumbent-corroborated expressive-bend exception (zero averaging — strictly per-window checks!):
       when a real live guitarist bends sharp/flat on 1-2 windows (`-26 ct` on `[4-10s]`, `0 ct` on 4 other windows),
       EVERY in-tune A=440 VST patch matches the exact same per-window offset as the A=440 incumbent.
       Admits the candidate ONLY when:
         - `r >= 0.40`, `>= 4` reliable windows, `>= 60%` of individual reliable windows pass `|cand_ct[w]| <= 10.0 ct`,
           `max_w |cand_ct[w]| <= 32.0 ct`, AND
         - `>= 3` paired reliable windows (`r >= 0.45` on both cand & audible inc) ALL agree within `<= 10.0 ct`!
       Genuinely detuned or drifting patches fail `max_w |cand_ct[w] - inc_ct[w]| <= 10.0 ct` and remain 100% blocked.
    """
    c_tun = abs(float(cand.get("tun_err_ct", 0.0)))
    c_tun_r = float(cand.get("tun_r", 0.0))
    c_tun_p90 = float(cand.get("tun_abs_p90_ct", c_tun) or c_tun)
    c_tun_spread = float(cand.get("tun_spread_ct", 0.0) or 0.0)
    if c_tun_r < 0.40:
        return False, f"TUNING_UNRELIABLE(r={c_tun_r:.2f}<0.40,err={c_tun:.1f}ct)"
    if (
        c_tun <= float(max_tun_err_ct)
        and c_tun_p90 <= float(max_tun_err_ct)
        and c_tun_spread <= float(max_tun_spread_ct)
    ):
        return True, "ok"

    # Check incumbent-corroborated reference expressive-bend match (strictly per-window, zero reduction!)
    c_bw = cand.get("tun_errs_by_win")
    i_bw = inc.get("tun_errs_by_win")
    inc_audible = float(inc.get("rms_db", -120.0)) >= -62.0
    if (
        inc_audible
        and isinstance(c_bw, (list, tuple))
        and isinstance(i_bw, (list, tuple))
        and len(c_bw) == len(i_bw)
        and len(c_bw) >= 4
    ):
        c_rel = [abs(float(x[0])) for x in c_bw if len(x) >= 2 and float(x[1]) >= 0.40]
        paired_d = [
            abs(float(cx[0]) - float(ix[0]))
            for cx, ix in zip(c_bw, i_bw)
            if len(cx) >= 2 and len(ix) >= 2 and float(cx[1]) >= 0.45 and float(ix[1]) >= 0.45
        ]
        n_c_in_tune = sum(1 for x in c_rel if x <= 10.0)
        if (
            len(c_rel) >= 4
            and n_c_in_tune >= int(math.ceil(0.60 * len(c_rel)))
            and max(c_rel) <= 32.0
            and len(paired_d) >= 3
            and max(paired_d) <= 10.0
        ):
            return True, "ok_ref_bend_corroborated"

    if c_tun > float(max_tun_err_ct) or c_tun_p90 > float(max_tun_err_ct):
        return False, f"TUNING_ERR(worst={c_tun:.1f}ct,p90={c_tun_p90:.1f}ct>{max_tun_err_ct:.1f}ct,r={c_tun_r:.2f})"
    return False, f"TUNING_TILE_SPREAD({c_tun_spread:.1f}ct>{max_tun_spread_ct:.1f}ct)"


def _check_causal_attack_lag_block(
    inc: Dict[str, Any],
    cand: Dict[str, Any],
    *,
    inc_is_broken: bool,
) -> Optional[str]:
    """Unified 7-Fiber JTFS causal attack-flux lag guard (zero instrument-name words).

    Blocks candidates whose causal positive onset slope `max(0, dU1/dt)` arrives unrecoverably late
    beyond Stage-2 `LAG-ALIGN`'s 55 ms reach (e.g. `140 ms` bowed swells on crisp staccato references),
    while permitting slow patches on slow references (`atk_lag ~ 0 ms`), periodic pulses (`gain < 0.08`),
    and constant `<= 55 ms` sampler lookahead buffers!
    """
    c_atk_lag = float(cand.get("causal_atk_lag_ms_med", 0.0) or 0.0)
    c_atk_gain = float(cand.get("causal_atk_gain_med", 0.0) or 0.0)
    c_sh55 = float(cand.get("applied_lag_ms", 0.0) or 0.0)
    slow_clamped = (c_sh55 <= -45.0 and c_atk_lag >= 65.0 and c_atk_gain >= 0.08)
    slow_extreme = (c_atk_lag >= 85.0 and c_atk_gain >= 0.10)
    if not (slow_clamped or slow_extreme):
        return None
    if not inc_is_broken:
        i_atk_lag = float(inc.get("causal_atk_lag_ms_med", 0.0) or 0.0)
        i_atk_gain = float(inc.get("causal_atk_gain_med", 0.0) or 0.0)
        if i_atk_gain >= 0.08 and i_atk_lag >= c_atk_lag - 15.0:
            return None
    return f"CAUSAL_SLOW_ATTACK_LAG(atkLag={c_atk_lag:+.1f}ms,gain={c_atk_gain:.3f},sh55={c_sh55:+.1f}ms)"


def evaluate_acoustic_non_regression_guard(
    inc: Dict[str, Any],
    cand: Dict[str, Any],
    *,
    max_tun_err_ct: float = DEFAULT_MAX_TUN_ERR_CT,
) -> Dict[str, Any]:
    """Pure-function strict dry-acoustic non-regression + genuine-improvement guard.

    Guarantees ZERO regressions on passing dry stems (`DryH1`, Bark L1, `arm_c1_3 |dOdd|`, tuning,
    false overdrive prevention) while allowing genuine dry-timbre improvements ranked by `e_timbre_dry_64`.
    """
    blocks: List[str] = []
    improvements: List[str] = []

    # 1. Silent / invalid bounce check
    if float(cand.get("rms_db", -120.0)) < -62.0:
        blocks.append(f"SILENT_BOUNCE({cand.get('rms_db', -120.0):.1f}dB)")
    if int(cand.get("nonfinite_count", 0)) > 0:
        blocks.append(f"NONFINITE({cand.get('nonfinite_count')})")

    # 2. Full-span multi-tile unwrapped tuning integrity check (shared exact rule with `valid_pool`!)
    c_tun = abs(float(cand.get("tun_err_ct", 0.0)))
    tun_ok, tun_msg = is_candidate_tuning_valid_against_ref_and_inc(
        inc, cand, max_tun_err_ct=max_tun_err_ct, max_tun_spread_ct=DEFAULT_MAX_TUN_SPREAD_CT,
    )
    if not tun_ok:
        blocks.append(tun_msg)

    # 3. DryH1 non-regression (guard against silent `-180 dB` OR audible `__INIT__` sawtooth placeholder!)
    inc_rms = float(inc.get("rms_db", -120.0))
    inc_is_silent = bool(inc_rms < -62.0)
    inc_is_init = bool("__INIT__" in str(inc.get("label", "")).upper())
    cand_h1_pass = bool(cand.get("dry_h1_passed", False))
    cand_p05 = float(cand.get("dry_h1_p05_cos", 0.0))
    cand_bark = float(cand.get("bark_l1_db", 24.0))
    cand_dg_status = str(cand.get("drive_guard_status", ""))

    if inc_is_silent or inc_is_init:
        # Placeholder incumbent (`trilian:__INIT__` silent OR `surge:__INIT__` raw sawtooth):
        # require strict standalone physical quality (tuning already verified above, zero false-OD vs silent/clean,
        # reference-feasible P05 floor, Bark L1 <= 10 dB [<= 12 if silent] and non-regressing vs audible __INIT__,
        # Bark17-23 HF excess guard, pitch-stability & beating FWHM guards, non-degenerate G7)!
        inc_p05_pl = float(inc.get("dry_h1_p05_cos", 0.70))
        p05_floor_pl = 0.72 if inc_is_silent else min(0.70, max(0.56, inc_p05_pl - 0.04))
        if cand_p05 < p05_floor_pl:
            blocks.append(f"PLACEHOLDER_INC_CAND_P05_LOW({cand_p05:.3f}<{p05_floor_pl:.2f})")
        bark_cap_pl = 12.0 if inc_is_silent else 10.0
        if cand_bark > bark_cap_pl:
            blocks.append(f"PLACEHOLDER_INC_CAND_BARK_HIGH({cand_bark:.2f}dB>{bark_cap_pl:.1f}dB)")
        inc_bark_pl = float(inc.get("bark_l1_db", 24.0))
        if (not inc_is_silent) and cand_bark > inc_bark_pl - 0.50:
            blocks.append(f"INIT_BARK_NO_IMPROVEMENT({inc_bark_pl:.2f}->{cand_bark:.2f}dB)")
        cand_b17_pl = cand.get("bark17_23_max_exc_db")
        inc_b17_pl = inc.get("bark17_23_max_exc_db")
        if cand_b17_pl is not None:
            _b17_c_pl = float(cand_b17_pl)
            _b17_i_pl = float(inc_b17_pl) if inc_b17_pl is not None else 0.0
            # Standalone physical Gate D2 HF cap (8.5 dB): never let a sizzly patch hide behind raw sawtooth __INIT__ spikes!
            if _b17_c_pl > 8.5:
                blocks.append(f"BARK17_23_HF_EXCESS_SPIKE({_b17_i_pl:+.1f}->{_b17_c_pl:+.1f}dB)")
        inc_dg_pl = str(inc.get("drive_guard_status", ""))
        if cand_dg_status == "overdrive_detected" and (inc_is_silent or inc_dg_pl == "clean_dry"):
            blocks.append("DRIVE_GUARD_CLEAN_TO_OVERDRIVE")
        cand_g7_pl = cand.get("g7_octave_prec")
        inc_g7_pl = inc.get("g7_octave_prec")
        if (not inc_is_silent) and cand_g7_pl is not None and inc_g7_pl is not None:
            g7_floor_pl = min(0.26, max(0.18, float(inc_g7_pl) - 0.10))
            if float(cand_g7_pl) < g7_floor_pl:
                blocks.append(f"INIT_G7_COLLAPSE({float(inc_g7_pl):.3f}->{float(cand_g7_pl):.3f})")
        c_ps_n_s = int(cand.get("pitch_span_n_tracked", 0) or 0)
        if c_ps_n_s >= 2:
            c_ps_p90_s = float(cand.get("pitch_span_p90_ct", 0.0) or 0.0)
            r_ps_p90_s = float(cand.get("ref_pitch_span_p90_ct", 0.0) or 0.0)
            if c_ps_p90_s > max(55.0, r_ps_p90_s + 30.0):
                blocks.append(f"PITCH_GLISSANDO_INSTABILITY(p90={c_ps_p90_s:.1f}ct,ref={r_ps_p90_s:.1f}ct,inc=placeholder)")
        c_bf_n_s = int(cand.get("beating_n_tracked", 0) or 0)
        if c_bf_n_s >= 2:
            c_bf_s = float(cand.get("beating_fwhm_p90_ct", 0.0) or 0.0)
            r_bf_s = float(cand.get("ref_beating_fwhm_p90_ct", 0.0) or 0.0)
            c_sp_s = float(cand.get("beating_split_frac", 0.0) or 0.0)
            r_sp_s = float(cand.get("ref_beating_split_frac", 0.0) or 0.0)
            if c_bf_s > max(24.0, r_bf_s + 14.0) or (c_sp_s >= 0.40 and r_sp_s <= 0.15 and c_bf_s > 18.0):
                blocks.append(f"HARMONIC_BEATING_DETUNE(fwhm={c_bf_s:.1f}ct,ref={r_bf_s:.1f}ct,split={c_sp_s:.2f},inc=placeholder)")
        _atk_blk_pl = _check_causal_attack_lag_block(inc, cand, inc_is_broken=True)
        if _atk_blk_pl is not None:
            blocks.append(_atk_blk_pl)
        if not blocks:
            tag_pl = "RESCUED_SILENT_INCUMBENT" if inc_is_silent else "RESCUED_INIT_PLACEHOLDER"
            improvements.append(f"{tag_pl}(bark={inc_bark_pl:.2f}->{cand_bark:.2f}dB,p05={cand_p05:.3f})")
        return {
            "passed": bool(len(blocks) == 0),
            "blocks": blocks,
            "improvements": improvements,
        }

    inc_h1_pass = bool(inc.get("dry_h1_passed", False))
    if inc_h1_pass and (not cand_h1_pass):
        blocks.append("DRY_H1_PASS_TO_FAIL")

    inc_w = int(inc.get("dry_h1_wrong", 0))
    cand_w = int(cand.get("dry_h1_wrong", 0))
    if cand_w > inc_w:
        blocks.append(f"DRY_H1_WRONG_INCREASE({inc_w}->{cand_w})")

    inc_m2 = int(inc.get("dry_h1_m2x", 0))
    cand_m2 = int(cand.get("dry_h1_m2x", 0))
    if cand_m2 > inc_m2:
        blocks.append(f"DRY_H1_M2X_INCREASE({inc_m2}->{cand_m2})")

    inc_nf = int(inc.get("dry_h1_n_fail", 0))
    cand_nf = int(cand.get("dry_h1_n_fail", 0))
    if cand_nf > inc_nf + 1:
        blocks.append(f"DRY_H1_NFAIL_REGRESSION({inc_nf}->{cand_nf})")

    inc_p05 = float(inc.get("dry_h1_p05_cos", 0.0))
    if cand_p05 < inc_p05 - 0.035:
        blocks.append(f"DRY_H1_P05_DROP({inc_p05:.3f}->{cand_p05:.3f})")

    # 4. Non-folded octave-aware `G7_Prec` non-regression (blocks sub-octave / MPE fifth-oscillator presets that pass folded chroma,
    #    while still allowing healthy `>= 0.72` candidates to rescue failing pure-sine/broken incumbents whose precision is artificially high!)
    inc_g7 = inc.get("g7_octave_prec")
    cand_g7 = cand.get("g7_octave_prec")
    if inc_g7 is not None and cand_g7 is not None:
        if float(cand_g7) < float(inc_g7) - 0.045 and (float(cand_g7) < 0.72 or inc_h1_pass):
            blocks.append(f"G7_OCTAVE_PREC_REGRESSION({float(inc_g7):.3f}->{float(cand_g7):.3f})")

    # 4B. 24-band Bark spectral L1 non-regression (BOTH mean AND worst-window so one bad section cannot hide!)
    inc_bark = float(inc.get("bark_l1_db", 24.0))
    if cand_bark > inc_bark + 0.75:
        blocks.append(f"BARK_L1_REGRESSION({inc_bark:.2f}->{cand_bark:.2f}dB)")
    inc_bark_max = inc.get("bark_l1_max_db")
    cand_bark_max = cand.get("bark_l1_max_db")
    if inc_bark_max is not None and cand_bark_max is not None:
        if float(cand_bark_max) > float(inc_bark_max) + 1.25:
            blocks.append(f"BARK_L1_WORST_WIN_REGRESSION({float(inc_bark_max):.2f}->{float(cand_bark_max):.2f}dB)")

    # 4C. Worst-window `Bark17-23` HF sizzle/excess guard (exact same Gate D2 ceiling; blocks metallic/vibrato spikes!)
    cand_b17 = cand.get("bark17_23_max_exc_db")
    inc_b17 = inc.get("bark17_23_max_exc_db")
    if cand_b17 is not None:
        _b17_c = float(cand_b17)
        _b17_i = float(inc_b17) if inc_b17 is not None else 0.0
        if _b17_c > max(8.5, _b17_i + 2.5):
            blocks.append(f"BARK17_23_HF_EXCESS_SPIKE({_b17_i:+.1f}->{_b17_c:+.1f}dB)")

    # 5. Matched-note `arm_c1_3` physical odd-harmonic tilt non-regression (prevents false overdrive & pitch-mismatch drift!)
    inc_dodd = inc.get("abs_dodd_db")
    cand_dodd = cand.get("abs_dodd_db")
    inc_dg_status = str(inc.get("drive_guard_status", ""))
    if inc_dg_status == "clean_dry" and cand_dg_status == "overdrive_detected":
        blocks.append("DRIVE_GUARD_CLEAN_TO_OVERDRIVE")
    if inc_h1_pass and inc_dg_status in ("clean_dry", "overdrive_detected") and cand_dg_status == "abstain_pitch_mismatch":
        blocks.append("DRIVE_GUARD_PITCH_MISMATCH_REGRESSION")
    if (
        inc_h1_pass
        and inc_nf == 0
        and float(inc.get("tun_r", 0.0)) >= 0.80
        and abs(float(inc.get("tun_err_ct", 0.0))) <= 6.0
        and c_tun > 10.0
    ):
        blocks.append(f"TUNING_DEGRADED_ON_PASSING_STEM({float(inc.get('tun_err_ct', 0.0)):+.1f}->{float(cand.get('tun_err_ct', 0.0)):+.1f}ct)")
    if inc_dodd is not None and cand_dodd is not None:
        if float(cand_dodd) > float(inc_dodd) + 1.5:
            blocks.append(f"ABS_DODD_REGRESSION({float(inc_dodd):.2f}->{float(cand_dodd):.2f}dB)")
    inc_dodd_max = inc.get("abs_dodd_max_db")
    cand_dodd_max = cand.get("abs_dodd_max_db")
    if inc_dodd_max is not None and cand_dodd_max is not None:
        if float(cand_dodd_max) > float(inc_dodd_max) + 2.0:
            blocks.append(f"ABS_DODD_WORST_WIN_REGRESSION({float(inc_dodd_max):.2f}->{float(cand_dodd_max):.2f}dB)")

    # 5B. Sustained-note `f0`-glissando / pitch-instability guard (`[P-PB3A-N1]`, Stage 5 `D-E141-2`):
    #     NEVER let a broken incumbent's pitch instability excuse adopting an unstable replacement (`Growling Juno Saw`)!
    c_ps_n = int(cand.get("pitch_span_n_tracked", 0) or 0)
    if c_ps_n >= 2:
        c_ps_p90 = float(cand.get("pitch_span_p90_ct", 0.0) or 0.0)
        r_ps_p90 = float(cand.get("ref_pitch_span_p90_ct", 0.0) or 0.0)
        if cand_dg_status == "abstain_pitch_mismatch" and c_ps_p90 > max(35.0, r_ps_p90 + 20.0):
            blocks.append(
                f"PITCH_GLISSANDO_INSTABILITY(p90={c_ps_p90:.1f}ct,ref={r_ps_p90:.1f}ct,dg=abstain_pitch_mismatch)"
            )
        elif c_ps_p90 > max(55.0, r_ps_p90 + 30.0):
            blocks.append(
                f"PITCH_GLISSANDO_INSTABILITY(p90={c_ps_p90:.1f}ct,ref={r_ps_p90:.1f}ct)"
            )

    # 5C. Harmonic beating / dual-oscillator detune FWHM guard (Stage 5 `D-E141-2`):
    #     Blocks wide detuned dual-oscillator sawtooths whose split/broadened partials cause `G7`/`G12` excess!
    c_bf_n = int(cand.get("beating_n_tracked", 0) or 0)
    if c_bf_n >= 2:
        c_bf_p90 = float(cand.get("beating_fwhm_p90_ct", 0.0) or 0.0)
        r_bf_p90 = float(cand.get("ref_beating_fwhm_p90_ct", 0.0) or 0.0)
        c_bf_sp = float(cand.get("beating_split_frac", 0.0) or 0.0)
        r_bf_sp = float(cand.get("ref_beating_split_frac", 0.0) or 0.0)
        if c_bf_p90 > max(24.0, r_bf_p90 + 14.0) or (c_bf_sp >= 0.40 and r_bf_sp <= 0.15 and c_bf_p90 > 18.0):
            blocks.append(
                f"HARMONIC_BEATING_DETUNE(fwhm={c_bf_p90:.1f}ct,ref={r_bf_p90:.1f}ct,split={c_bf_sp:.2f})"
            )

    # 5D. Unified 7-Fiber JTFS causal attack-flux lag guard (blocks unrecoverable >65ms slow-attack swells on crisp stems!)
    _atk_blk = _check_causal_attack_lag_block(inc, cand, inc_is_broken=False)
    if _atk_blk is not None:
        blocks.append(_atk_blk)

    # 6. Genuine objective dry-acoustic improvement check (must improve >= 1 physical metric!)
    if (not inc_h1_pass) and cand_h1_pass:
        improvements.append("DRY_H1_FAIL_TO_PASS")
    if cand_nf < inc_nf:
        improvements.append(f"DRY_H1_NFAIL({inc_nf}->{cand_nf})")
    if cand_w < inc_w:
        improvements.append(f"DRY_H1_WRONG({inc_w}->{cand_w})")
    if cand_p05 >= inc_p05 + 0.03:
        improvements.append(f"DRY_H1_P05({inc_p05:.3f}->{cand_p05:.3f})")
    inc_min = float(inc.get("dry_h1_min_cos", 0.0))
    cand_min = float(cand.get("dry_h1_min_cos", 0.0))
    if cand_min >= inc_min + 0.03:
        improvements.append(f"DRY_H1_MINCOS({inc_min:.3f}->{cand_min:.3f})")
    if cand_bark <= inc_bark - 0.60:
        improvements.append(f"BARK_L1({inc_bark:.2f}->{cand_bark:.2f}dB)")
    if inc_dodd is not None and cand_dodd is not None and float(cand_dodd) <= float(inc_dodd) - 0.80:
        improvements.append(f"ABS_DODD({float(inc_dodd):.2f}->{float(cand_dodd):.2f}dB)")
    if inc_g7 is not None and cand_g7 is not None and float(cand_g7) >= float(inc_g7) + 0.045:
        improvements.append(f"G7_OCTAVE_PREC({float(inc_g7):.3f}->{float(cand_g7):.3f})")

    if not improvements:
        blocks.append("NO_DRY_ACOUSTIC_IMPROVEMENT")

    return {
        "passed": bool(len(blocks) == 0),
        "blocks": blocks,
        "improvements": improvements,
    }


def _step3_cand_in_catalog(
    c: Dict[str, Any],
    *,
    inc_rank: float,
    inc_is_broken: bool,
    min_catalog_cos: float,
) -> bool:
    """Exact catalog-admissibility predicate shared by selection and lossless Stage-1/Stage-3 pruning."""
    if bool(c.get("pruned_stage1_w0", False)):
        return False
    cmin = float(c.get("cos_e_min", c.get("rank_cos", 0.0)))
    if cmin >= float(min_catalog_cos):
        return True
    # Sorted-window catalog admissibility (ZERO mean shortcut!): admit when at least 75% of
    # individual contrasting windows pass `>= min_catalog_cos` AND worst window stays `>= 0.56`
    # (so a single noisy/bleed window cannot falsely trigger out-of-catalog while weak windows stay visible!).
    by_w = c.get("cos_e_by_win")
    min_floor = min(float(min_catalog_cos) - 0.16, 0.56)
    if isinstance(by_w, (list, tuple)) and len(by_w) >= 2:
        n_ok = sum(1 for x in by_w if float(x) >= float(min_catalog_cos))
        if n_ok >= int(math.ceil(0.75 * len(by_w))) and cmin >= min_floor:
            return True
        # Broken-incumbent acoustic rescue (`__INIT__` placeholder or `inc_cos < 0.15`):
        # admit genuine catalog matches that substantially outperform the broken incumbent (`delta >= +0.40`,
        # >= 60% of windows >= 0.65, worst window >= 0.50) — STILL gated by 100% of `evaluate_acoustic_non_regression_guard`!
        if inc_is_broken and (cmin - inc_rank) >= 0.40 and cmin >= 0.50:
            n_ok65 = sum(1 for x in by_w if float(x) >= 0.65)
            if n_ok65 >= int(math.ceil(0.60 * len(by_w))):
                return True
        return False
    if inc_is_broken and (cmin - inc_rank) >= 0.40 and cmin >= 0.55:
        return True
    return bool(float(c.get("rank_cos", cmin)) >= float(min_catalog_cos) and cmin >= min_floor)


def _compute_exact_stage1_w0_floor(
    incumbent: Dict[str, Any],
    *,
    min_catalog_cos: float = DEFAULT_MIN_CATALOG_COS,
    n_wins: int = 6,
    lag_safety_margin: float = 0.03,
) -> float:
    """Mathematically exact lower bound on Window-0 `cos(w0)` required for `_step3_cand_in_catalog` to be True.

    Because `cos_e_min = min_w cos(w) <= cos(w0)`, ANY candidate with `cos(w0) < exact_floor` is
    mathematically guaranteed to fail `_step3_cand_in_catalog`. Subtracting `lag_safety_margin` (0.03)
    conservatively absorbs any tiny difference between Window-0 lag and the multi-window median lag.
    """
    inc_rank = float(incumbent.get("rank_cos", incumbent.get("cos_e_mean", 0.0)))
    inc_is_broken = bool(
        ("__INIT__" in str(incumbent.get("label", "")).upper())
        or (inc_rank < 0.15)
        or (float(incumbent.get("rms_db", -120.0)) < -62.0)
    )
    min_floor = min(float(min_catalog_cos) - 0.16, 0.56)
    if int(n_wins) >= 2:
        exact_floor = min(min_floor, max(0.50, inc_rank + 0.40)) if inc_is_broken else min_floor
    else:
        exact_floor = min(float(min_catalog_cos), max(0.55, inc_rank + 0.40)) if inc_is_broken else float(min_catalog_cos)
    return max(0.0, float(exact_floor) - float(lag_safety_margin))


def _lex_rank_key_step3(z: Dict[str, Any]) -> Tuple[float, Tuple[float, ...]]:
    cmin = float(z.get("cos_e_min", z.get("rank_cos", -1.0)))
    by_w = z.get("cos_e_by_win")
    if isinstance(by_w, (list, tuple)) and by_w:
        sv = tuple(sorted(float(x) for x in by_w))
    else:
        sv = (float(z.get("rank_cos", cmin)),)
    return (cmin, sv)


def _find_step3_eligible_candidates(
    incumbent: Dict[str, Any],
    catalog_candidates: Sequence[Dict[str, Any]],
    *,
    min_catalog_cos: float = DEFAULT_MIN_CATALOG_COS,
    min_cos_gain: float = DEFAULT_MIN_COS_GAIN,
    max_tun_err_ct: float = DEFAULT_MAX_TUN_ERR_CT,
    top_n_guard_check: int = 12,
) -> List[Dict[str, Any]]:
    """Return the exact ordered subset of candidates that clear `valid_pool`, `_step3_cand_in_catalog`,
    and `min_cos_gain` — the ONLY candidates whose heavy acoustic guards can affect adoption!"""
    inc_rank = float(incumbent.get("rank_cos", incumbent.get("cos_e_mean", 0.0)))
    inc_is_broken = bool(
        ("__INIT__" in str(incumbent.get("label", "")).upper())
        or (inc_rank < 0.15)
        or (float(incumbent.get("rms_db", -120.0)) < -62.0)
    )
    ranked = sorted(list(catalog_candidates), key=_lex_rank_key_step3, reverse=True)
    valid_pool = [
        c for c in ranked
        if float(c.get("rms_db", -120.0)) >= -62.0
        and is_candidate_tuning_valid_against_ref_and_inc(
            incumbent, c, max_tun_err_ct=max_tun_err_ct, max_tun_spread_ct=DEFAULT_MAX_TUN_SPREAD_CT,
        )[0]
    ]
    in_cat_pool = [
        c for c in valid_pool
        if _step3_cand_in_catalog(c, inc_rank=inc_rank, inc_is_broken=inc_is_broken, min_catalog_cos=min_catalog_cos)
    ]
    if (not valid_pool) or (not in_cat_pool):
        return []
    best_cos = float(valid_pool[0].get("rank_cos", 0.0))
    if (best_cos - inc_rank) < float(min_cos_gain):
        return []
    return [
        c for c in in_cat_pool
        if (float(c.get("rank_cos", 0.0)) - inc_rank) >= float(min_cos_gain)
    ][:max(1, int(top_n_guard_check))]


def select_step3_dry_patch_candidate(
    incumbent: Dict[str, Any],
    catalog_candidates: Sequence[Dict[str, Any]],
    *,
    min_catalog_cos: float = DEFAULT_MIN_CATALOG_COS,
    min_cos_gain: float = DEFAULT_MIN_COS_GAIN,
    max_tun_err_ct: float = DEFAULT_MAX_TUN_ERR_CT,
    top_n_guard_check: int = 12,
) -> Dict[str, Any]:
    """Rank catalog candidates strictly by read-only `e_timbre_dry_64` cosine similarity with
    explicit catalog-distance abstention and strict dry-acoustic non-regression rollback.
    """
    inc_rank = float(incumbent.get("rank_cos", incumbent.get("cos_e_mean", 0.0)))

    # Sort all catalog candidates strictly by worst-window-first `rank_cos` + lexicographic sorted per-window cosines
    # (ZERO mean-blended ranking hiding a weak contrasting window!)
    ranked = sorted(
        [dict(c) for c in catalog_candidates],
        key=_lex_rank_key_step3,
        reverse=True,
    )
    inc_deferred = bool(incumbent.get("heavy_guards_deferred", False))
    for idx_r, cand in enumerate(ranked):
        cand["step3_rank"] = idx_r + 1
        cand["delta_cos_vs_inc"] = round(float(cand.get("rank_cos", 0.0)) - inc_rank, 5)
        if inc_deferred or bool(cand.get("heavy_guards_deferred", False)):
            cand["acoustic_guard"] = {
                "passed": False,
                "blocks": ["DEFERRED_OUT_OF_ELIGIBLE_POOL"],
                "improvements": [],
            }
        else:
            g = evaluate_acoustic_non_regression_guard(incumbent, cand, max_tun_err_ct=max_tun_err_ct)
            cand["acoustic_guard"] = g

    if not ranked:
        return {
            "decision": "abstain_out_of_catalog",
            "reason": "no_valid_catalog_candidates_rendered",
            "adopted_candidate": None,
            "best_catalog_cos": 0.0,
            "incumbent_cos": round(inc_rank, 5),
            "delta_cos_best_vs_inc": round(-inc_rank, 5),
            "min_catalog_cos_thresh": float(min_catalog_cos),
            "min_cos_gain_thresh": float(min_cos_gain),
            "ranked_candidates": [],
        }

    # Filter tuning-valid / audible candidates for catalog-distance assessment (exact shared tuning validator!)
    valid_pool = [
        c for c in ranked
        if float(c.get("rms_db", -120.0)) >= -62.0
        and is_candidate_tuning_valid_against_ref_and_inc(
            incumbent, c, max_tun_err_ct=max_tun_err_ct, max_tun_spread_ct=DEFAULT_MAX_TUN_SPREAD_CT,
        )[0]
    ]
    best_cat = valid_pool[0] if valid_pool else ranked[0]
    best_cos = float(best_cat.get("rank_cos", 0.0))
    delta_best = best_cos - inc_rank

    inc_is_broken = bool(
        ("__INIT__" in str(incumbent.get("label", "")).upper())
        or (inc_rank < 0.15)
        or (float(incumbent.get("rms_db", -120.0)) < -62.0)
    )

    in_cat_pool = [
        c for c in valid_pool
        if _step3_cand_in_catalog(c, inc_rank=inc_rank, inc_is_broken=inc_is_broken, min_catalog_cos=min_catalog_cos)
    ]
    if (not valid_pool) or (not in_cat_pool):
        return {
            "decision": "abstain_out_of_catalog",
            "reason": (
                f"best_catalog_e_timbre_cos={best_cos:.4f} < min_catalog_cos={min_catalog_cos:.4f}"
                if valid_pool else "no_tuning_valid_catalog_candidate"
            ),
            "adopted_candidate": None,
            "best_catalog_label": best_cat.get("label"),
            "best_catalog_cos": round(best_cos, 5),
            "incumbent_cos": round(inc_rank, 5),
            "delta_cos_best_vs_inc": round(delta_best, 5),
            "min_catalog_cos_thresh": float(min_catalog_cos),
            "min_cos_gain_thresh": float(min_cos_gain),
            "ranked_candidates": ranked,
        }

    if delta_best < float(min_cos_gain):
        return {
            "decision": "keep_incumbent_within_margin",
            "reason": (
                f"delta_cos={delta_best:+.4f} < min_cos_gain={min_cos_gain:.4f} "
                f"(inc={inc_rank:.4f}, best_cat={best_cos:.4f} [{best_cat.get('label')}])"
            ),
            "adopted_candidate": None,
            "best_catalog_label": best_cat.get("label"),
            "best_catalog_cos": round(best_cos, 5),
            "incumbent_cos": round(inc_rank, 5),
            "delta_cos_best_vs_inc": round(delta_best, 5),
            "min_catalog_cos_thresh": float(min_catalog_cos),
            "min_cos_gain_thresh": float(min_cos_gain),
            "ranked_candidates": ranked,
        }

    # Eligible catalog candidates clearing BOTH catalog-distance and margin thresholds, in strict `e_timbre_dry_64` rank order
    eligible = [
        c for c in in_cat_pool
        if (float(c.get("rank_cos", 0.0)) - inc_rank) >= float(min_cos_gain)
    ][:max(1, int(top_n_guard_check))]

    for cand in eligible:
        if bool((cand.get("acoustic_guard") or {}).get("passed", False)):
            return {
                "decision": "adopted_step3_patch",
                "reason": (
                    f"rank#{cand['step3_rank']} {cand.get('label')} | "
                    f"cos={float(cand['rank_cos']):.4f} (inc={inc_rank:.4f}, delta={float(cand['delta_cos_vs_inc']):+.4f}) | "
                    f"gains={','.join(cand['acoustic_guard']['improvements'])}"
                ),
                "adopted_candidate": cand,
                "best_catalog_label": best_cat.get("label"),
                "best_catalog_cos": round(best_cos, 5),
                "incumbent_cos": round(inc_rank, 5),
                "delta_cos_best_vs_inc": round(delta_best, 5),
                "min_catalog_cos_thresh": float(min_catalog_cos),
                "min_cos_gain_thresh": float(min_cos_gain),
                "ranked_candidates": ranked,
            }

    rb_reasons = [
        f"{c.get('label')}:{'|'.join((c.get('acoustic_guard') or {}).get('blocks') or [])}"
        for c in eligible
    ]
    return {
        "decision": "rollback_acoustic_guard",
        "reason": f"top {len(eligible)} e_timbre candidate(s) blocked by dry-acoustic guard: {'; '.join(rb_reasons)}",
        "adopted_candidate": None,
        "best_catalog_label": best_cat.get("label"),
        "best_catalog_cos": round(best_cos, 5),
        "incumbent_cos": round(inc_rank, 5),
        "delta_cos_best_vs_inc": round(delta_best, 5),
        "min_catalog_cos_thresh": float(min_catalog_cos),
        "min_cos_gain_thresh": float(min_cos_gain),
        "ranked_candidates": ranked,
    }


def _http_post_json_local(url: str, payload: Dict[str, Any], timeout: float = 180.0) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _build_catalog_candidates_for_span(
    ref_span_audio: np.ndarray,
    midi_path: Path,
    incumbent_layers: Sequence[Dict[str, Any]],
    *,
    sr: int = RATE,
    max_candidates: int = 8,
    engines_only: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Query `patch_embedding_index` purely acoustically (ZERO instrument word-matching) for dry VST/SFZ candidates."""
    import patch_embedding_index as pei

    eng_list = [str(e).lower() for e in (engines_only or ["surge", "keyscape", "trilian", "sfz"])]
    qres = pei.query_patch_index(
        ref_span_audio,
        sr=sr,
        midi_path=midi_path,
        engines=eng_list,
        top_k_per_engine=10,
        top_k_overall=16,
    )
    by_e = qres.get("candidates_by_engine") or {}
    q_regs = qres.get("regimes") or []
    q_med_p = float(np.median([float(rg.get("med_pitch", 60.0)) for rg in q_regs])) if q_regs else 60.0
    q_chord_share = float(np.mean([float(rg.get("chord_share", 0.0)) for rg in q_regs])) if q_regs else 0.0
    allow_mono = bool(q_chord_share < 0.14)

    # Pure acoustic register routing (exact same numeric boundaries as PatchResolve — zero word matching!)
    include_tril = ("trilian" in eng_list) and (q_med_p <= 54.0)
    include_ks = ("keyscape" in eng_list) and (q_med_p >= 44.0)
    include_sfz = ("sfz" in eng_list) and (q_med_p >= 42.0)

    # Track already-present incumbent patches to avoid duplicate bounces
    inc_sigs = {
        (str(l.get("engine", "")).lower(), str(l.get("patch") or l.get("sfz") or "").strip())
        for l in incumbent_layers
    }
    inc_l0 = incumbent_layers[0] if incumbent_layers else {}
    inc_surge_t_st = int(inc_l0.get("transpose_st") or 0) if str(inc_l0.get("engine", "")).lower() == "surge" else 0

    cands: List[Dict[str, Any]] = []
    seen: set[Tuple[str, str]] = set(inc_sigs)

    def _add_cand(eng: str, patch_str: str, label: str, vec_sim: float, layer: Dict[str, Any]) -> None:
        sig = (eng, patch_str)
        if not patch_str or patch_str.upper() == "__INIT__" or sig in seen:
            return
        seen.add(sig)
        cands.append({
            "label": label,
            "engine": eng,
            "patch": patch_str,
            "vec_sim": round(float(vec_sim), 4),
            "layer": layer,
        })

    if include_tril:
        n_tril = 0
        for tc in (by_e.get("trilian") or []):
            if n_tril >= 3:
                break
            p_str = str(tc.get("patch") or "").strip()
            if not p_str:
                continue
            _add_cand(
                "trilian",
                p_str,
                f"trilian:{tc.get('name', Path(p_str).stem)}",
                float(tc.get("score", 0.0)),
                {
                    "engine": "trilian",
                    "db": str(tc.get("db") or "Trilian Library.db"),
                    "patch": p_str,
                    "transpose_st": int(tc.get("transpose_st", 12)),
                },
            )
            n_tril += 1

    if include_ks:
        n_ks = 0
        for kc in (by_e.get("keyscape") or []):
            if n_ks >= 3:
                break
            p_str = str(kc.get("patch") or "").strip()
            k_sim = float(kc.get("score", 0.0))
            if not p_str or k_sim < 0.20:
                continue
            _add_cand(
                "keyscape",
                p_str,
                f"keyscape:{kc.get('name', Path(p_str).stem)}",
                k_sim,
                {
                    "engine": "keyscape",
                    "db": str(kc.get("db") or "Keyscape Library.db"),
                    "patch": p_str,
                    "transpose_st": int(kc.get("transpose_st", 0)),
                },
            )
            n_ks += 1

    if include_sfz:
        n_sfz = 0
        for zc in (by_e.get("sfz") or []):
            if n_sfz >= 2:
                break
            z_lyr = zc.get("layer") or {}
            p_str = str(zc.get("sfz") or zc.get("patch") or z_lyr.get("sfz") or z_lyr.get("patch") or "").strip()
            z_sim = float(zc.get("score", 0.0))
            if not p_str or z_sim < 0.25:
                continue
            _add_cand(
                "sfz",
                p_str,
                f"sfz:{zc.get('name', Path(p_str).stem)}",
                z_sim,
                {
                    "engine": "sfz",
                    "sfz": p_str,
                    "patch": p_str,
                    "transpose_st": int(zc.get("transpose_st", z_lyr.get("transpose_st", 0))),
                },
            )
            n_sfz += 1

    n_surge = 0
    max_surge = max(3, max_candidates - len(cands))
    for sc in (by_e.get("surge") or []) if ("surge" in eng_list) else []:
        if n_surge >= max_surge:
            break
        p_str = str(sc.get("patch") or "").strip()
        if not p_str or p_str.upper() == "__INIT__":
            continue
        if p_str.lower().endswith(".fxp") and not pei.inspect_surge_fxp_pitch_integrity(p_str, allow_mono=allow_mono)["ok"]:
            continue
        _add_cand(
            "surge",
            p_str,
            f"surge:{sc.get('name', Path(p_str).stem)}",
            float(sc.get("score", 0.0)),
            {
                "engine": "surge",
                "patch": p_str,
                "transpose_st": inc_surge_t_st if q_med_p <= 44.0 else 0,
            },
        )
        n_surge += 1

    return cands[:max_candidates]


def _stereo_safe_1d_s3(_st: np.ndarray) -> np.ndarray:
    """Stereo-safe 1D projection: Mid when L/R coherent; dominant L/R channel under anti-phase cancellation."""
    if _st.ndim != 2 or _st.shape[1] < 2:
        return _st.reshape(-1).astype(np.float32)
    _l = _st[:, 0].astype(np.float32)
    _r = _st[:, 1].astype(np.float32)
    _m = np.float32(0.5) * (_l + _r)
    _em = float(np.dot(_m.astype(np.float64), _m.astype(np.float64)))
    _el = float(np.dot(_l.astype(np.float64), _l.astype(np.float64)))
    _er = float(np.dot(_r.astype(np.float64), _r.astype(np.float64)))
    if _em < 0.35 * 0.5 * (_el + _er):
        return _l if _el >= _er else _r
    return _m


def _stereo_power_rms_s3(_arr: np.ndarray) -> float:
    # REDUCTION_OK: axis=clip_samples_stereo_power_rms | risk=hides_silence_gaps_within_window | preserved=raw_stereo_clips_and_per_window_rms_dbs_preserved
    if _arr.ndim == 2 and _arr.shape[1] >= 2:
        l_f64 = _arr[:, 0].astype(np.float64)
        r_f64 = _arr[:, 1].astype(np.float64)
        p_l = float(np.dot(l_f64, l_f64)) / max(len(l_f64), 1)
        p_r = float(np.dot(r_f64, r_f64)) / max(len(r_f64), 1)
        return float(math.sqrt(0.5 * (p_l + p_r) + 1e-18))
    x_f64 = _arr.reshape(-1).astype(np.float64)
    return float(math.sqrt(float(np.dot(x_f64, x_f64)) / max(len(x_f64), 1) + 1e-18))


def _build_ref_window_cache(
    ref_clips_raw: Sequence[np.ndarray],
    *,
    is_bass: bool,
    sr: int = RATE,
    precomputed_ref_jtfs: Optional[Sequence[Optional[Dict[str, Any]]]] = None,
) -> List[Dict[str, Any]]:
    """Precompute reference-only window invariants ONCE per span (reused across incumbent + all candidates)."""
    import audio_diagnostics_pro as adp

    cache: List[Dict[str, Any]] = []
    for wi, r_raw in enumerate(ref_clips_raw):
        r_f32 = np.asarray(r_raw, dtype=np.float32)
        rm = _stereo_safe_1d_s3(r_f32)
        r_rms_st = _stereo_power_rms_s3(r_f32)
        f_lo = 35.0 if is_bass else 130.0
        f_hi = 500.0 if is_bass else 1800.0
        try:
            _, _, f_lo, f_hi = adp.infer_acoustic_pitch_band(
                rm, sr, default_f_lo=f_lo, default_f_hi=f_hi,
            )
        except Exception:
            pass
        pj = None
        if precomputed_ref_jtfs is not None and wi < len(precomputed_ref_jtfs):
            pj = precomputed_ref_jtfs[wi]
        cache.append({
            "n_ref": int(len(r_f32)),
            "rm": rm,
            "r_rms_st": float(r_rms_st),
            "f_lo": float(f_lo),
            "f_hi": float(f_hi),
            "ref_jtfs": pj,
            "ref_comp": None,
            "ref_pitch_instability": None,
            "ref_beating": None,
        })
    return cache


def _probe_window0_fast_screen(
    *,
    c_w0: np.ndarray,
    r_raw0: np.ndarray,
    r_440_0: np.ndarray,
    wn0: List[Dict[str, Any]],
    q_e0: np.ndarray,
    alt_q_e0: Optional[np.ndarray],
    ref_cache0: Optional[Dict[str, Any]],
    is_bass: bool,
    pre_tune_cents: float,
    sr: int = RATE,
    step3_model_variant: str = "h1_v8_step3_factorized",
) -> Tuple[float, Dict[str, Any], Dict[str, Any]]:
    """Stage-1 Window-0 fast screen (`e_timbre_dry_64` + `rms_db` + `tuning`) for exact lossless pruning."""
    import audio_diagnostics_pro as adp
    import hybrid_b4_step3_bridge as hb4

    n = min(len(c_w0), len(r_raw0))
    c_pre = np.asarray(c_w0[:n], dtype=np.float32)
    r_raw = np.asarray(r_raw0[:n], dtype=np.float32)
    r_440 = np.asarray(r_440_0[:n], dtype=np.float32)

    w0_lag_ms = 0.0
    try:
        import audio_patch_matcher as _apm_s3lag  # noqa: PLC0415
        if n >= int(0.8 * sr):
            _, _sh0 = _apm_s3lag.auto_align_stem_lag(c_pre, r_raw, sr=sr, max_lag_ms=55.0, min_improve=0.012)
            if abs(float(_sh0)) >= 2.0:
                w0_lag_ms = float(_sh0)
    except Exception:
        w0_lag_ms = 0.0

    w0_lag_samp = int(round(w0_lag_ms * float(sr) / 1000.0))
    c_st = c_pre
    if w0_lag_samp != 0 and abs(w0_lag_samp) < n // 4:
        _sh_out = np.zeros_like(c_st)
        if w0_lag_samp > 0:
            _sh_out[w0_lag_samp:] = c_st[:-w0_lag_samp]
        else:
            _k_s = -w0_lag_samp
            _sh_out[:-_k_s] = c_st[_k_s:]
        c_st = _sh_out

    c_rms = _stereo_power_rms_s3(c_st)
    rms_db = 20.0 * math.log10(c_rms + 1e-12)
    if ref_cache0 is not None and int(ref_cache0.get("n_ref", -1)) == n:
        r_rms_st = float(ref_cache0["r_rms_st"])
        rm = ref_cache0["rm"]
        f_lo = float(ref_cache0["f_lo"])
        f_hi = float(ref_cache0["f_hi"])
    else:
        r_rms_st = _stereo_power_rms_s3(r_raw)
        rm = _stereo_safe_1d_s3(r_raw)
        f_lo, f_hi = (35.0 if is_bass else 130.0), (500.0 if is_bass else 1800.0)
        try:
            _, _, f_lo, f_hi = adp.infer_acoustic_pitch_band(rm, sr, default_f_lo=f_lo, default_f_hi=f_hi)
        except Exception:
            pass

    if abs(float(pre_tune_cents)) >= 8.0:
        c_for_s3, r_var_c = hb4.varispeed_center_audio_to_a440(c_st, pre_tune_cents, sr=sr)
        wn_s3 = [
            {
                "pitch": int(nt["pitch"]),
                "start": round(float(nt["start"]) * r_var_c, 5),
                "end": round(float(nt["end"]) * r_var_c, 5),
                "vel": int(nt.get("vel", 90)),
            }
            for nt in wn0
        ]
    else:
        c_for_s3 = c_st
        wn_s3 = wn0
    n_440 = min(len(r_440), len(c_for_s3))
    s3 = hb4.extract_step3_k1_readout(c_for_s3[:n_440], wn_s3, sr=sr, step3_model_variant=step3_model_variant)
    pk_vram = float(s3.get("peak_vram_mb", 0.0))
    nf_cnt = int(s3.get("nonfinite_count", 0))
    c_e = (s3.get("summary") or {}).get("e_timbre_dry_64")
    if c_e is not None and q_e0 is not None:
        cv, dv = cosine_and_l2_distance(q_e0, c_e)
    else:
        cv, dv = 0.0, 2.0
    acv = None
    if alt_q_e0 is not None:
        acv = cosine_and_l2_distance(alt_q_e0, c_e)[0] if c_e is not None else 0.0

    c_st_n = (c_st * (r_rms_st / max(c_rms, 1e-7))).astype(np.float32) if c_rms > 1e-7 else c_st
    cm_n = _stereo_safe_1d_s3(c_st_n)
    t_ct, t_r = 0.0, 0.0
    try:
        tc, tr_v = adp.measure_unwrapped_tuning_cents(rm, cm_n, sr, f_lo=f_lo, f_hi=f_hi, max_cents=650.0)
        t_ct, t_r = float(tc), float(tr_v)
    except Exception:
        pass

    pruned_rec: Dict[str, Any] = {
        "cos_e_mean": round(float(cv), 5),
        "cos_e_min": round(float(cv), 5),
        "rank_cos": round(float(cv), 5),
        "cos_e_by_win": [round(float(cv), 5)],
        "dist_e_mean": round(float(dv), 5),
        "rms_db": round(float(rms_db), 2),
        "tun_err_ct": round(float(t_ct), 2),
        "tun_r": round(float(t_r), 3),
        "tun_abs_p90_ct": round(abs(float(t_ct)), 2),
        "tun_spread_ct": 0.0,
        "tun_errs_by_win": [[round(float(t_ct), 2), round(float(t_r), 3)]],
        "peak_vram_mb": round(pk_vram, 2),
        "nonfinite_count": int(nf_cnt),
        "applied_lag_ms": round(float(w0_lag_ms), 2),
        "pruned_stage1_w0": True,
        "heavy_guards_deferred": True,
    }
    if acv is not None:
        pruned_rec["alt_cos_e_mean"] = round(float(acv), 5)
        pruned_rec["alt_cos_e_min"] = round(float(acv), 5)
        pruned_rec["alt_rank_cos"] = round(float(acv), 5)
        pruned_rec["alt_cos_e_by_win"] = [round(float(acv), 5)]

    w0_cache = {
        "lag_samp": int(w0_lag_samp),
        "w0_lag_ms": float(w0_lag_ms),
        "c_e": c_e,
        "cos": float(cv),
        "dist": float(dv),
        "alt_cos": acv,
        "rms_db": float(rms_db),
        "tun_err": (float(t_ct), float(t_r)),
        "peak_vram_mb": pk_vram,
        "nf": nf_cnt,
    }
    return float(cv), pruned_rec, w0_cache


def _score_candidate_windows(
    *,
    cand_clips: Sequence[np.ndarray],
    ref_clips_raw: Sequence[np.ndarray],
    ref_clips_a440: Sequence[np.ndarray],
    mix_clips: Sequence[Optional[np.ndarray]],
    win_notes_list: Sequence[List[Dict[str, Any]]],
    query_e_list: Sequence[np.ndarray],
    is_bass: bool,
    a4_ref_hz: float,
    pre_tune_cents: float,
    sr: int = RATE,
    alt_query_e_list: Optional[Sequence[np.ndarray]] = None,
    step3_model_variant: str = "h1_v8_step3_factorized",
    ref_cache: Optional[List[Dict[str, Any]]] = None,
    fast_screen_only: bool = False,
    precomputed_screen: Optional[Dict[str, Any]] = None,
    w0_embed_cache: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Extract read-only `e_timbre_dry_64` and compute objective dry-acoustic metrics for one candidate.

    Supports lossless 2-pass scoring:
      - `fast_screen_only=True`: computes ONLY `cand_lag_ms`, `rms_db`, `e_timbre_dry_64`, and `tuning`
        (sufficient to determine exact ranking, `valid_pool`, `_step3_cand_in_catalog`, and `min_cos_gain`!).
      - `fast_screen_only=False` with `precomputed_screen=<fast_dict>`: reuses the fast-screen outputs and
        computes ONLY the heavy acoustic guards (`JTFS`, `H1`, `Bark`, `D2`, `G7`, `DriveGuard`, `f0`, `beating`)
        with `ref_cache` reuse -> 100% bit-identical to single-pass full scoring!
    """
    import audio_diagnostics_pro as adp
    import hybrid_b4_step3_bridge as hb4

    _scr_raw = (precomputed_screen or {}).get("_screen_raw") if (not fast_screen_only and precomputed_screen) else None

    cos_list: List[float] = list(_scr_raw["cos_list"]) if _scr_raw is not None else []
    alt_cos_list: List[float] = list(_scr_raw["alt_cos_list"]) if _scr_raw is not None else []
    dist_list: List[float] = list(_scr_raw["dist_list"]) if _scr_raw is not None else []
    bark_list: List[float] = []
    dodd_list: List[float] = []
    dg_statuses: List[str] = []
    tun_errs: List[Tuple[float, float]] = list(_scr_raw["tun_errs"]) if _scr_raw is not None else []
    h1_min_list: List[float] = []
    h1_p05_list: List[float] = []
    h1_nfail_tot = 0
    h1_miss_tot = 0
    h1_wrong_tot = 0
    h1_m2x_tot = 0
    h1_all_pass = True
    g7_prec_list: List[float] = []
    bark17_23_exc_list: List[float] = []
    rms_dbs: List[float] = list(_scr_raw["rms_dbs"]) if _scr_raw is not None else []
    cand_pitch_p90_list: List[float] = []
    cand_pitch_med_list: List[float] = []
    ref_pitch_p90_list: List[float] = []
    cand_pitch_n_tot = 0
    cand_beat_p90_list: List[float] = []
    ref_beat_p90_list: List[float] = []
    cand_beat_split_list: List[float] = []
    ref_beat_split_list: List[float] = []
    cand_beat_n_tot = 0
    jtfs_full_cos_list: List[float] = []
    jtfs_s2_time_cos_list: List[float] = []
    jtfs_s2_joint_cos_list: List[float] = []
    causal_atk_lag_list: List[float] = []
    causal_atk_gain_list: List[float] = []
    dom_fiber_list: List[str] = []
    peak_vram_mb = float(_scr_raw["peak_vram_mb"]) if _scr_raw is not None else 0.0
    nf_tot = int(_scr_raw["nf_tot"]) if _scr_raw is not None else 0

    # Stage 6B Arm 1: 1:1 parity with `render_handoff.py` Stage-2 LagAlign (`auto_align_stem_lag`):
    # Estimate ONE constant sampler/lookahead latency across all windows (e.g. Vir2 Electri6ity Kontakt 8
    # chord-detection buffer) and apply that exact constant shift uniformly across all windows of this candidate
    # before scoring `e_timbre_dry_64`, `DryH1`, `G7`, `DriveGuard`, and `f0_pitch_instability`!
    if _scr_raw is not None:
        cand_lag_ms = float(_scr_raw["cand_lag_ms"])
    else:
        cand_lag_ms = 0.0
        try:
            import audio_patch_matcher as _apm_s3lag  # noqa: PLC0415
            _win_lags: List[float] = []
            for _wi_l, _c_l in enumerate(cand_clips):
                if _wi_l == 0 and w0_embed_cache is not None and "w0_lag_ms" in w0_embed_cache:
                    _sh_l = float(w0_embed_cache["w0_lag_ms"])
                    if abs(_sh_l) >= 2.0:
                        _win_lags.append(_sh_l)
                    continue
                _r_l = ref_clips_raw[_wi_l]
                _n_l = min(len(_c_l), len(_r_l))
                if _n_l >= int(0.8 * sr):
                    _, _sh_l = _apm_s3lag.auto_align_stem_lag(
                        np.asarray(_c_l[:_n_l], dtype=np.float32),
                        np.asarray(_r_l[:_n_l], dtype=np.float32),
                        sr=sr,
                        max_lag_ms=55.0,
                        min_improve=0.012,
                    )
                    if abs(float(_sh_l)) >= 2.0:
                        _win_lags.append(float(_sh_l))
            if _win_lags and len(_win_lags) >= max(1, len(cand_clips) // 2):
                # REDUCTION_OK: axis=candidate_eval_windows_constant_lag | risk=per_window_drift | preserved=single_constant_sampler_latency_matches_stage2_lagalign_1to1
                cand_lag_ms = float(np.median(np.asarray(_win_lags, dtype=np.float64)))
        except Exception:
            cand_lag_ms = 0.0
    _lag_samp_cand = int(round(cand_lag_ms * float(sr) / 1000.0))

    for wi, c_st in enumerate(cand_clips):
        r_raw = ref_clips_raw[wi]
        r_440 = ref_clips_a440[wi]
        wn = win_notes_list[wi]
        q_e = query_e_list[wi]
        n = min(len(c_st), len(r_raw))
        c_st_pre_lag = np.asarray(c_st[:n], dtype=np.float32)
        c_st = c_st_pre_lag
        if _lag_samp_cand != 0 and abs(_lag_samp_cand) < n // 4:
            _sh_out = np.zeros_like(c_st)
            if _lag_samp_cand > 0:
                _sh_out[_lag_samp_cand:] = c_st[:-_lag_samp_cand]
            else:
                _k_s = -_lag_samp_cand
                _sh_out[:-_k_s] = c_st[_k_s:]
            c_st = _sh_out
        r_raw = np.asarray(r_raw[:n], dtype=np.float32)
        r_440 = np.asarray(r_440[:n], dtype=np.float32)

        rc_w = (ref_cache[wi] if (ref_cache is not None and wi < len(ref_cache) and int(ref_cache[wi].get("n_ref", -1)) == n) else None)

        # Stereo-power RMS `0.5*(L^2 + R^2)` (preserves wide/anti-phase stereo patches without mono cancellation!)
        c_rms = _stereo_power_rms_s3(c_st)
        r_rms_st = float(rc_w["r_rms_st"]) if rc_w is not None else _stereo_power_rms_s3(r_raw)
        rm = rc_w["rm"] if rc_w is not None else _stereo_safe_1d_s3(r_raw)
        c_st_n = (c_st * (r_rms_st / max(c_rms, 1e-7))).astype(np.float32) if c_rms > 1e-7 else c_st
        cm_n = _stereo_safe_1d_s3(c_st_n)

        # Center candidate audio to A=440.00 Hz when track MIDI carries Layer-3 PB offset (so `e_timbre_dry_64`
        # and DriveGuard compare A=440 ref vs A=440 candidate on identical frequency & time grid!)
        need_a440_c = (_scr_raw is None) or (not fast_screen_only)
        if need_a440_c:
            if abs(float(pre_tune_cents)) >= 8.0:
                c_for_s3, r_var_c = hb4.varispeed_center_audio_to_a440(c_st, pre_tune_cents, sr=sr)
                wn_s3 = [
                    {
                        "pitch": int(nt["pitch"]),
                        "start": round(float(nt["start"]) * r_var_c, 5),
                        "end": round(float(nt["end"]) * r_var_c, 5),
                        "vel": int(nt.get("vel", 90)),
                    }
                    for nt in wn
                ]
            else:
                c_for_s3 = c_st
                wn_s3 = wn
            n_440 = min(len(r_440), len(c_for_s3))
            r_440_c = r_440[:n_440]
            c_for_s3 = c_for_s3[:n_440]

        if _scr_raw is None:
            _use_w0_hit = (
                wi == 0
                and w0_embed_cache is not None
                and int(w0_embed_cache.get("lag_samp", -999999)) == _lag_samp_cand
                and (alt_query_e_list is None or w0_embed_cache.get("alt_cos") is not None)
            )
            if _use_w0_hit:
                rms_dbs.append(float(w0_embed_cache["rms_db"]))
                cos_list.append(float(w0_embed_cache["cos"]))
                dist_list.append(float(w0_embed_cache["dist"]))
                if alt_query_e_list is not None and wi < len(alt_query_e_list):
                    alt_cos_list.append(float(w0_embed_cache["alt_cos"]))
                tun_errs.append(tuple(w0_embed_cache["tun_err"]))  # type: ignore[arg-type]
                peak_vram_mb = max(peak_vram_mb, float(w0_embed_cache.get("peak_vram_mb", 0.0)))
                nf_tot += int(w0_embed_cache.get("nf", 0))
            else:
                rms_dbs.append(20.0 * math.log10(c_rms + 1e-12))
                s3 = hb4.extract_step3_k1_readout(c_for_s3, wn_s3, sr=sr, step3_model_variant=step3_model_variant)
                peak_vram_mb = max(peak_vram_mb, float(s3.get("peak_vram_mb", 0.0)))
                nf_tot += int(s3.get("nonfinite_count", 0))
                c_e = (s3.get("summary") or {}).get("e_timbre_dry_64")
                if c_e is not None and q_e is not None:
                    cv, dv = cosine_and_l2_distance(q_e, c_e)
                else:
                    cv, dv = 0.0, 2.0
                cos_list.append(cv)
                dist_list.append(dv)
                if alt_query_e_list is not None and wi < len(alt_query_e_list):
                    aq_e = alt_query_e_list[wi]
                    acv = cosine_and_l2_distance(aq_e, c_e)[0] if (c_e is not None and aq_e is not None) else 0.0
                    alt_cos_list.append(acv)
                try:
                    if rc_w is not None:
                        f_lo, f_hi = float(rc_w["f_lo"]), float(rc_w["f_hi"])
                    else:
                        _, _, f_lo, f_hi = adp.infer_acoustic_pitch_band(
                            rm, sr,
                            default_f_lo=(35.0 if is_bass else 130.0),
                            default_f_hi=(500.0 if is_bass else 1800.0),
                        )
                    t_ct, t_r = adp.measure_unwrapped_tuning_cents(rm, cm_n, sr, f_lo=f_lo, f_hi=f_hi, max_cents=650.0)
                    tun_errs.append((float(t_ct), float(t_r)))
                except Exception:
                    tun_errs.append((0.0, 0.0))

        if fast_screen_only:
            continue

        # Unified 7-Fiber JTFS + Causal Attack-Flux audit (computed on pre-lag audio so true attack delay
        # is never erased by the +-55 ms Stage-2 clamp, reusing cached reference JTFS/comp with 0.0 diff!)
        try:
            import acoustic_fiber_jtfs as _jtfs_s3  # noqa: PLC0415
            _r_jtfs_c = None
            _r_comp_c = None
            if rc_w is not None:
                if rc_w.get("ref_jtfs") is None:
                    rc_w["ref_jtfs"] = _jtfs_s3.compute_jtfs_descriptor(r_raw, sr=sr, use_gpu=False)
                if rc_w.get("ref_comp") is None:
                    rc_w["ref_comp"] = _jtfs_s3.compute_complementary_fibers(r_raw, sr=sr)
                _r_jtfs_c = rc_w["ref_jtfs"]
                _r_comp_c = rc_w["ref_comp"]
            _jf = _jtfs_s3.compute_7fiber_residual(
                r_raw, c_st_pre_lag, sr=sr, use_gpu=False, compute_timing_and_tuning=False,
                ref_jtfs=_r_jtfs_c, ref_comp=_r_comp_c,
            )
            if _jf.get("valid"):
                jtfs_full_cos_list.append(float(_jf["jtfs_full_cos"]))
                jtfs_s2_time_cos_list.append(float(_jf["f2_s2_time_cos"]))
                jtfs_s2_joint_cos_list.append(float(_jf["f4_s2_joint_cos"]))
                causal_atk_lag_list.append(float(_jf["f5_causal_atk_lag_ms"]))
                causal_atk_gain_list.append(float(_jf["f5_causal_atk_gain"]))
                dom_fiber_list.append(str(_jf["dominant_broken_fiber"]))
        except Exception:
            pass

        # Objective dry-acoustic checks (1:1 aligned with canonical DryH1, Bark L1, Gate D2 BARK17-23, Tuning, arm_c1_3)
        mix_sl = mix_clips[wi]
        h1 = adp.audit_bar_level_harmony_h1(
            rm, cm_n, sr,
            ref_mix_mono=(mix_sl[:n].astype(np.float32) if mix_sl is not None else None),
            is_bass=bool(is_bass),
            dry_mode=True,
            a4_ref_hz=float(a4_ref_hz),
        )
        h1_all_pass = h1_all_pass and bool(h1.get("passed", True))
        h1_min_list.append(float(h1.get("min_1s_chroma_cos", 1.0)))
        h1_p05_list.append(float(h1.get("p05_1s_chroma_cos", 1.0)))
        h1_nfail_tot += int(h1.get("n_failing_windows", 0))
        h1_miss_tot += int(h1.get("missing_tone_events", 0))
        h1_wrong_tot += int(h1.get("wrong_tone_events", 0))
        h1_m2x_tot += int(h1.get("cross_oct_m2_events", 0))

        bark_list.append(compute_bark_l1_db(r_raw, c_st, sr=sr))

        try:
            _d2_w = adp.audit_hf_static_sizzle_d2(
                rm, cm_n, sr, is_drum=False, strict_mix_mode=False, local_rms_norm=True,
            )
            bark17_23_exc_list.append(float(_d2_w.get("active_bark17_23_max_excess_db", 0.0) or 0.0))
        except Exception:
            pass

        try:
            _g7_p_lo = 24 if is_bass else None
            _g7_p_hi = 72 if is_bass else None
            _g7_res = adp.compute_octave_aware_pitch_confusion(
                rm, cm_n, sr,
                p_min=_g7_p_lo, p_max=_g7_p_hi,
                a4_ref_hz=float(a4_ref_hz),
                is_drum=False,
            )
            g7_prec_list.append(float(_g7_res.get("octave_aware_precision", 1.0)))
        except Exception:
            pass

        try:
            dg = hb4.evaluate_drive_guard_v34b(r_440_c, c_for_s3, wn_s3, sr=sr, transpose_st=0)
            dg_statuses.append(str(dg.get("status", "")))
            if (not bool(dg.get("abstain_pitch_mismatch", False))) and (dg.get("delta_tilt_odd_db") is not None):
                dodd_list.append(abs(float(dg["delta_tilt_odd_db"])))
        except Exception:
            pass

        try:
            _ps_c = measure_framewise_f0_pitch_instability_ct(c_st, wn, sr=sr, a4_ref_hz=float(a4_ref_hz))
            if rc_w is not None:
                if rc_w.get("ref_pitch_instability") is None:
                    rc_w["ref_pitch_instability"] = measure_framewise_f0_pitch_instability_ct(r_raw, wn, sr=sr, a4_ref_hz=float(a4_ref_hz))
                _ps_r = rc_w["ref_pitch_instability"]
            else:
                _ps_r = measure_framewise_f0_pitch_instability_ct(r_raw, wn, sr=sr, a4_ref_hz=float(a4_ref_hz))
            if int(_ps_c.get("n_sustained_notes_tracked", 0)) > 0:
                cand_pitch_n_tot += int(_ps_c["n_sustained_notes_tracked"])
                cand_pitch_p90_list.append(float(_ps_c["p90_pitch_span_ct"]))
                cand_pitch_med_list.append(float(_ps_c["median_pitch_span_ct"]))
            if int(_ps_r.get("n_sustained_notes_tracked", 0)) > 0:
                ref_pitch_p90_list.append(float(_ps_r["p90_pitch_span_ct"]))
        except Exception:
            pass

        try:
            _bf_c = measure_harmonic_beating_fwhm_ct(c_st, wn, sr=sr, a4_ref_hz=float(a4_ref_hz))
            if rc_w is not None:
                if rc_w.get("ref_beating") is None:
                    rc_w["ref_beating"] = measure_harmonic_beating_fwhm_ct(r_raw, wn, sr=sr, a4_ref_hz=float(a4_ref_hz))
                _bf_r = rc_w["ref_beating"]
            else:
                _bf_r = measure_harmonic_beating_fwhm_ct(r_raw, wn, sr=sr, a4_ref_hz=float(a4_ref_hz))
            if int(_bf_c.get("n_notes_tracked", 0)) > 0:
                cand_beat_n_tot += int(_bf_c["n_notes_tracked"])
                cand_beat_p90_list.append(float(_bf_c["excess_fwhm_p90_ct"]))
                cand_beat_split_list.append(float(_bf_c["split_peak_frac"]))
            if int(_bf_r.get("n_notes_tracked", 0)) > 0:
                ref_beat_p90_list.append(float(_bf_r["excess_fwhm_p90_ct"]))
                ref_beat_split_list.append(float(_bf_r["split_peak_frac"]))
        except Exception:
            pass

    # REDUCTION_OK: axis=diagnostic_telemetry_mean_only | risk=hides_weak_window | preserved=rank_cos_uses_strict_worst_window_cos_min_and_full_cos_e_by_win_preserved
    cos_mean = float(np.mean(cos_list)) if cos_list else 0.0
    cos_min = float(np.min(cos_list)) if cos_list else 0.0
    # Strict worst-window-first ranking (ZERO mean blending — lexicographic sorted per-window vector breaks ties!)
    rank_cos = cos_min

    # Keep every individual window's tuning error (`tun_errs_by_win`) alongside worst-case reliable check (`worst_t`),
    # P90(|ct|), and inter-window spread (`tun_spread_ct`) — NEVER collapse disagreeing tiles into a scalar mean!
    rel_tuns = [t for t in tun_errs if t[1] >= 0.40]
    if rel_tuns:
        worst_t = max(rel_tuns, key=lambda z: abs(z[0]))
        rel_cts = np.asarray([float(z[0]) for z in rel_tuns], dtype=np.float64)
        tun_abs_p90 = float(np.percentile(np.abs(rel_cts), 90))
        tun_spread = float(np.max(rel_cts) - np.min(rel_cts)) if len(rel_cts) >= 2 else 0.0
    elif tun_errs:
        worst_t = max(tun_errs, key=lambda z: z[1])
        tun_abs_p90 = abs(float(worst_t[0]))
        tun_spread = 0.0
    else:
        worst_t = (0.0, 0.0)
        tun_abs_p90 = 0.0
        tun_spread = 0.0

    dg_stat = "overdrive_detected" if "overdrive_detected" in dg_statuses else (
        "clean_dry" if "clean_dry" in dg_statuses else (dg_statuses[0] if dg_statuses else "")
    )
    out_d: Dict[str, Any] = {
        "cos_e_mean": round(cos_mean, 5),
        "cos_e_min": round(cos_min, 5),
        "rank_cos": round(rank_cos, 5),
        "cos_e_by_win": [round(float(x), 5) for x in cos_list],
        "dist_e_mean": round(float(np.mean(dist_list)) if dist_list else 2.0, 5),
        "rms_db": round(float(max(rms_dbs)) if rms_dbs else -120.0, 2),
        "dry_h1_passed": bool(h1_all_pass),
        "dry_h1_min_cos": round(float(min(h1_min_list)) if h1_min_list else 1.0, 4),
        "dry_h1_p05_cos": round(float(min(h1_p05_list)) if h1_p05_list else 1.0, 4),
        "dry_h1_n_fail": int(h1_nfail_tot),
        "dry_h1_miss": int(h1_miss_tot),
        "dry_h1_wrong": int(h1_wrong_tot),
        "dry_h1_m2x": int(h1_m2x_tot),
        "g7_octave_prec": round(float(min(g7_prec_list)), 4) if g7_prec_list else None,
        "g7_prec_by_win": [round(float(x), 4) for x in g7_prec_list],
        "bark_l1_db": round(float(np.mean(bark_list)) if bark_list else 24.0, 3),
        "bark_l1_max_db": round(float(max(bark_list)) if bark_list else 24.0, 3),
        "bark_l1_by_win": [round(float(x), 3) for x in bark_list],
        "bark17_23_max_exc_db": round(float(max(bark17_23_exc_list)), 2) if bark17_23_exc_list else 0.0,
        "bark17_23_exc_by_win": [round(float(x), 2) for x in bark17_23_exc_list],
        "abs_dodd_db": round(float(np.mean(dodd_list)), 3) if dodd_list else None,
        "abs_dodd_max_db": round(float(max(dodd_list)), 3) if dodd_list else None,
        "dodd_by_win": [round(float(x), 3) for x in dodd_list],
        "drive_guard_status": dg_stat,
        "tun_err_ct": round(float(worst_t[0]), 2),
        "tun_r": round(float(worst_t[1]), 3),
        "tun_abs_p90_ct": round(float(tun_abs_p90), 2),
        "tun_spread_ct": round(float(tun_spread), 2),
        "tun_errs_by_win": [[round(float(a), 2), round(float(b), 3)] for (a, b) in tun_errs],
        "pitch_span_n_tracked": int(cand_pitch_n_tot),
        # REDUCTION_OK: axis=across_eval_windows_telemetry | risk=hides_worst_window | preserved=pitch_span_p90_ct_uses_strict_max_across_windows
        "pitch_span_med_ct": round(float(np.median(cand_pitch_med_list)), 2) if cand_pitch_med_list else 0.0,
        "pitch_span_p90_ct": round(float(max(cand_pitch_p90_list)), 2) if cand_pitch_p90_list else 0.0,
        "ref_pitch_span_p90_ct": round(float(max(ref_pitch_p90_list)), 2) if ref_pitch_p90_list else 0.0,
        "beating_n_tracked": int(cand_beat_n_tot),
        "beating_fwhm_p90_ct": round(float(max(cand_beat_p90_list)), 2) if cand_beat_p90_list else 0.0,
        "ref_beating_fwhm_p90_ct": round(float(max(ref_beat_p90_list)), 2) if ref_beat_p90_list else 0.0,
        "beating_split_frac": round(float(max(cand_beat_split_list)), 3) if cand_beat_split_list else 0.0,
        "ref_beating_split_frac": round(float(max(ref_beat_split_list)), 3) if ref_beat_split_list else 0.0,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "nonfinite_count": int(nf_tot),
        "applied_lag_ms": round(float(cand_lag_ms), 2),
        "jtfs_full_cos_min": round(float(min(jtfs_full_cos_list)), 4) if jtfs_full_cos_list else None,
        "jtfs_full_cos_by_win": [round(float(x), 4) for x in jtfs_full_cos_list],
        "jtfs_s2_time_cos_min": round(float(min(jtfs_s2_time_cos_list)), 4) if jtfs_s2_time_cos_list else None,
        "jtfs_s2_joint_cos_min": round(float(min(jtfs_s2_joint_cos_list)), 4) if jtfs_s2_joint_cos_list else None,
        # REDUCTION_OK: axis=eval_windows_causal_attack_lag | risk=hides_single_window | preserved=full_causal_atk_lag_ms_by_win_and_gain_by_win_preserved
        "causal_atk_lag_ms_med": round(float(np.median(causal_atk_lag_list)), 1) if causal_atk_lag_list else 0.0,
        "causal_atk_lag_ms_by_win": [round(float(x), 1) for x in causal_atk_lag_list],
        # REDUCTION_OK: axis=eval_windows_causal_attack_gain | risk=hides_single_window | preserved=full_causal_atk_gain_by_win_preserved
        "causal_atk_gain_med": round(float(np.median(causal_atk_gain_list)), 3) if causal_atk_gain_list else 0.0,
        "causal_atk_gain_by_win": [round(float(x), 3) for x in causal_atk_gain_list],
        "dominant_broken_fiber_by_win": list(dom_fiber_list),
        "heavy_guards_deferred": bool(fast_screen_only),
    }
    if fast_screen_only:
        out_d["_screen_raw"] = {
            "cand_lag_ms": float(cand_lag_ms),
            "cos_list": list(cos_list),
            "alt_cos_list": list(alt_cos_list),
            "dist_list": list(dist_list),
            "rms_dbs": list(rms_dbs),
            "tun_errs": list(tun_errs),
            "peak_vram_mb": float(peak_vram_mb),
            "nf_tot": int(nf_tot),
        }
    if alt_cos_list:
        # REDUCTION_OK: axis=diagnostic_telemetry_mean_only | risk=hides_weak_window | preserved=alt_rank_cos_uses_strict_ac_min_and_full_alt_cos_e_by_win_preserved
        ac_mean = float(np.mean(alt_cos_list))
        ac_min = float(np.min(alt_cos_list))
        out_d["alt_cos_e_mean"] = round(ac_mean, 5)
        out_d["alt_cos_e_min"] = round(ac_min, 5)
        out_d["alt_rank_cos"] = round(ac_min, 5)
        out_d["alt_cos_e_by_win"] = [round(float(x), 5) for x in alt_cos_list]
    return out_d


def estimate_span_ref_tuning_vs_a440_ct(
    ref_wet_st: np.ndarray,
    notes_all: Sequence[Dict[str, Any]],
    wins: Sequence[Tuple[float, float]],
    *,
    is_bass: bool,
    sr: int = RATE,
) -> Dict[str, Any]:
    """Pure physical A=440.00 Hz harmonic reference probe measuring a span's own uniform tape/varispeed tuning shift.

    Independent of every VST candidate: detects spans (such as beat-switch outros pitched -45 ct flat of A=440)
    ONLY when `>= 3` contrasting windows agree with `r >= 0.65`, inter-window spread `<= 14.0 ct`, and
    `8.0 <= |offset| <= 75.0 ct`. Returns exact per-window offsets alongside the engaged span offset (0.0 ct on A=440).
    """
    import audio_diagnostics_pro as adp

    n_samples = len(ref_wet_st)
    f_lo = 45.0 if is_bass else 130.0
    f_hi = 420.0 if is_bass else 1800.0
    per_win: List[Tuple[float, float]] = []
    rel_offsets: List[float] = []

    for (w0, w1) in wins:
        i0 = max(0, int(round(w0 * sr)))
        i1 = min(n_samples, int(round(w1 * sr)))
        if i1 - i0 < sr:
            continue
        wn = _slice_notes_window(notes_all, w0, w1)
        if len(wn) < 2:
            continue
        n_w = i1 - i0
        t = np.arange(n_w, dtype=np.float64) / float(sr)
        syn = np.zeros(n_w, dtype=np.float64)
        for nt in wn:
            f0 = 440.0 * (2.0 ** ((int(nt["pitch"]) - 69.0) / 12.0))
            a_s = max(0, int(round(float(nt["start"]) * sr)))
            b_s = min(n_w, int(round(float(nt["end"]) * sr)))
            if b_s > a_s + 200:
                ts = t[a_s:b_s] - t[a_s]
                syn[a_s:b_s] += (
                    np.sin(2.0 * math.pi * f0 * ts)
                    + 0.5 * np.sin(4.0 * math.pi * f0 * ts)
                    + 0.25 * np.sin(6.0 * math.pi * f0 * ts)
                )
        if float(np.max(np.abs(syn))) < 1e-4:
            continue
        seg_r = ref_wet_st[i0:i1]
        rm = (0.5 * (seg_r[:, 0] + seg_r[:, 1])).astype(np.float32) if (seg_r.ndim == 2 and seg_r.shape[1] >= 2) else seg_r.reshape(-1).astype(np.float32)
        try:
            ct, r = adp.measure_unwrapped_tuning_cents(rm, syn.astype(np.float32), sr, f_lo=f_lo, f_hi=f_hi, max_cents=95.0)
            # `measure_unwrapped_tuning_cents(ref, syn_a440)` returns `syn - ref`, so `ref_vs_a440 = -ct`!
            ref_off = -float(ct)
            per_win.append((round(ref_off, 2), round(float(r), 3)))
            if float(r) >= 0.65 and abs(ref_off) <= 78.0:
                rel_offsets.append(ref_off)
        except Exception:
            continue

    if len(rel_offsets) < 3:
        return {"engaged": False, "offset_ct": 0.0, "spread_ct": 0.0, "n_reliable": len(rel_offsets), "per_win": per_win}
    spread_ct = float(max(rel_offsets) - min(rel_offsets))
    # REDUCTION_OK: axis=uniform_span_tape_offset_check | risk=hides_pitch_drift | preserved=strict_spread_le_14ct_and_full_per_win_list_preserved
    med_off = float(np.median(np.asarray(rel_offsets, dtype=np.float64)))
    engaged = bool(spread_ct <= 14.0 and 8.0 <= abs(med_off) <= 75.0)
    return {
        "engaged": engaged,
        "offset_ct": round(med_off, 1) if engaged else 0.0,
        "spread_ct": round(spread_ct, 2),
        "n_reliable": int(len(rel_offsets)),
        "per_win": per_win,
    }


def retrieve_step3_dry_patch_for_track(
    *,
    tr: Dict[str, Any],
    song_slug: str,
    live_host_url: str,
    ref_wet_st: np.ndarray,
    midi_path: Path,
    song_dur_s: float,
    ref_dry_st: Optional[np.ndarray] = None,
    orig_mix_mono: Optional[np.ndarray] = None,
    pre_tune_cents: float = 0.0,
    a4_ref_hz: float = 440.0,
    sr: int = RATE,
    max_candidates_per_span: int = 12,
    min_catalog_cos: float = DEFAULT_MIN_CATALOG_COS,
    min_cos_gain: float = DEFAULT_MIN_COS_GAIN,
    apply_surge_guards_fn: Optional[Callable[[Dict[str, Any], Optional[np.ndarray], int], None]] = None,
    query_mode: str = "ref_wet",
    use_direct_step3_index: bool = True,
    fixed_candidates_override: Optional[List[Dict[str, Any]]] = None,
    record_wet_vs_dry_ablation: bool = False,
    step3_model_variant: str = "h1_v8_step3_factorized",
) -> Dict[str, Any]:
    """Run read-only `Step 3 e_timbre_dry_64` dry-patch retrieval & ranking for one melodic track.

    Evaluates each active non-SFZ section span independently against the Arm 1 incumbent, leaving
    any section-windowed `sfz_layers` completely intact, and returns `(updated_layers, report)`.
    """
    import audio_midi_pro as amp
    import fx_chains as fx
    import hybrid_b4_step3_bridge as hb4

    t0_all = time.time()
    tk = str(tr.get("key") or "track")
    n_samples = len(ref_wet_st)
    notes_all = amp.parse_midi_notes(midi_path)[0] if midi_path.is_file() else []
    if not notes_all:
        return {
            "stem_key": tk,
            "status": "skipped_no_midi_notes",
            "spans": [],
            "updated_layers": list(tr.get("layers") or []),
            "any_adopted": False,
            "wall_s": round(time.time() - t0_all, 3),
            "peak_vram_mb": 0.0,
            "nonfinite_count": 0,
        }

    # Pure acoustic sub-register flag (median MIDI pitch <= 48)
    med_pitch = float(np.median([int(n.get("pitch", 60)) for n in notes_all]))
    is_bass = bool(med_pitch <= 48.0)

    # Query audio source (`query_mode`: `"ref_dry"`, `"ref_wet"`, or `"auto"` = prefer clean dry if available)
    qm = str(query_mode or "auto").strip().lower()
    use_dry_q = False
    if qm != "ref_wet" and ref_dry_st is not None and len(ref_dry_st) >= min(n_samples, sr):
        d_rms = float(np.sqrt(np.mean(ref_dry_st[:n_samples].astype(np.float64) ** 2) + 1e-18))
        if d_rms > 1e-4:
            use_dry_q = True
    ref_q_full = (ref_dry_st[:n_samples] if use_dry_q else ref_wet_st[:n_samples]).astype(np.float32, copy=False)
    query_src_lbl = "ref_dry" if use_dry_q else "ref_wet"

    sfz_kept = [dict(l) for l in (tr.get("layers") or []) if str(l.get("engine", "")).lower() == "sfz"]
    raw_spans = group_non_sfz_layer_spans(tr.get("layers") or [], song_dur_s)
    if not raw_spans:
        return {
            "stem_key": tk,
            "status": "skipped_no_non_sfz_layers",
            "spans": [],
            "updated_layers": list(tr.get("layers") or []),
            "any_adopted": False,
            "wall_s": round(time.time() - t0_all, 3),
            "peak_vram_mb": 0.0,
            "nonfinite_count": 0,
        }

    # Auto-detect mid-song contiguous timbre/instrument switches on unsplit spans (NEVER average across a beat switch!)
    spans: List[Dict[str, Any]] = []
    for sp0 in raw_spans:
        if (not sp0["explicit_bounds"]) and (float(sp0["t_end_s"]) - float(sp0["t_start_s"]) >= 52.0):
            sub_segs = discover_timbre_changepoint_spans(
                ref_q_full, notes_all,
                span_start_s=float(sp0["t_start_s"]),
                span_end_s=float(sp0["t_end_s"]),
                sr=sr,
            )
            if len(sub_segs) > 1:
                ev0 = sub_segs[0].get("split_evidence") or {}
                _seg_str = ", ".join(f"[{s['t_start_s']}-{s['t_end_s']}s]" for s in sub_segs)
                print(
                    f"  [Step3-Changepoint] {tk}: auto-split unaveraged span into {len(sub_segs)} timbre regimes "
                    f"({_seg_str} | R2={ev0.get('r2')}, L1={ev0.get('l1_db')}dB, "
                    f"pur={ev0.get('purity_left')}/{ev0.get('purity_right')})",
                    flush=True,
                )
                for sg in sub_segs:
                    sub_lyrs = copy.deepcopy(sp0["layers"])
                    for sl in sub_lyrs:
                        sl["t_start_s"] = float(sg["t_start_s"])
                        sl["t_end_s"] = float(sg["t_end_s"])
                    spans.append({
                        "t_start_s": float(sg["t_start_s"]),
                        "t_end_s": float(sg["t_end_s"]),
                        "explicit_bounds": True,
                        "auto_split_timbre": True,
                        "split_evidence": sg.get("split_evidence"),
                        "layers": sub_lyrs,
                    })
                continue
        sp_keep = dict(sp0)
        sp_keep["auto_split_timbre"] = False
        sp_keep["split_evidence"] = None
        spans.append(sp_keep)

    new_non_sfz_layers: List[Dict[str, Any]] = []
    span_reports: List[Dict[str, Any]] = []
    any_adopted = False
    peak_vram_all = 0.0
    nf_all = 0

    for sp_i, sp in enumerate(spans):
        t_sp0 = time.time()
        ts0, ts1 = float(sp["t_start_s"]), float(sp["t_end_s"])
        inc_layers = sp["layers"]
        inc_l0 = inc_layers[0]
        inc_label = " + ".join(
            f"{l.get('engine', '')}:{Path(str(l.get('patch') or '')).stem}"
            for l in inc_layers
        )

        # Pick up to 6 contrasting <= 6.0s active windows on spans > 60s (4 on shorter spans) covering early,
        # peak, brightest-centroid, and distributed mid/late tiles sequentially (<= 2.8 GB VRAM, zero full-span blind spots!)
        _n_eval_wins = 6 if (ts1 - ts0) > 60.0 else 4
        wins = discover_active_eval_windows(
            ref_wet_st, notes_all, span_start_s=ts0, span_end_s=ts1, sr=sr, win_s=6.0, max_windows=_n_eval_wins,
        )
        # Diagnostic telemetry only (NEVER blind-shift VST3 patches with uncalibrated PB ranges during Step 3!
        # Canonical `DryVST-MicroTune` + `Stage A-2d` performs secant-calibrated PB locking AFTER dry bounce.)
        span_pre_tune_ct = float(pre_tune_cents)
        span_tune_override = False
        span_a4_hz = float(a4_ref_hz)

        ref_clips_raw: List[np.ndarray] = []
        ref_clips_a440: List[np.ndarray] = []
        mix_clips: List[Optional[np.ndarray]] = []
        win_notes_list: List[List[Dict[str, Any]]] = []
        query_e_list: List[np.ndarray] = []
        alt_query_e_list: List[np.ndarray] = []
        alt_query_lbl = "ref_wet" if use_dry_q else "ref_dry"
        ref_alt_full = (ref_wet_st[:n_samples] if use_dry_q else (ref_dry_st[:n_samples] if (ref_dry_st is not None and len(ref_dry_st) >= n_samples) else ref_wet_st[:n_samples])).astype(np.float32, copy=False)
        win_bounds: List[Tuple[int, int]] = []

        for (w0, w1) in wins:
            i0 = max(0, int(round(w0 * sr)))
            i1 = min(n_samples, int(round(w1 * sr)))
            win_bounds.append((i0, i1))
            r_raw = ref_wet_st[i0:i1].astype(np.float32, copy=False)
            r_q = ref_q_full[i0:i1].astype(np.float32, copy=False)
            wn = _slice_notes_window(notes_all, w0, w1)
            if abs(float(span_pre_tune_ct)) >= 8.0:
                r_440, r_var_q = hb4.varispeed_center_audio_to_a440(r_q, span_pre_tune_ct, sr=sr)
                wn_q = [
                    {
                        "pitch": int(nt["pitch"]),
                        "start": round(float(nt["start"]) * r_var_q, 5),
                        "end": round(float(nt["end"]) * r_var_q, 5),
                        "vel": int(nt.get("vel", 90)),
                    }
                    for nt in wn
                ]
            else:
                r_440 = r_q
                wn_q = wn
            s3_q = hb4.extract_step3_k1_readout(r_440, wn_q, sr=sr, step3_model_variant=step3_model_variant)
            peak_vram_all = max(peak_vram_all, float(s3_q.get("peak_vram_mb", 0.0)))
            nf_all += int(s3_q.get("nonfinite_count", 0))
            q_e_raw = (s3_q.get("summary") or {}).get("e_timbre_dry_64")
            q_u, _ = _l2_unit(q_e_raw if q_e_raw is not None else np.zeros(64, dtype=np.float32))

            if bool(record_wet_vs_dry_ablation):
                r_alt = ref_alt_full[i0:i1].astype(np.float32, copy=False)
                if abs(float(span_pre_tune_ct)) >= 8.0:
                    r_alt_440, _ = hb4.varispeed_center_audio_to_a440(r_alt, span_pre_tune_ct, sr=sr)
                else:
                    r_alt_440 = r_alt
                s3_alt = hb4.extract_step3_k1_readout(r_alt_440, wn_q, sr=sr, step3_model_variant=step3_model_variant)
                peak_vram_all = max(peak_vram_all, float(s3_alt.get("peak_vram_mb", 0.0)))
                nf_all += int(s3_alt.get("nonfinite_count", 0))
                aq_raw = (s3_alt.get("summary") or {}).get("e_timbre_dry_64")
                aq_u, _ = _l2_unit(aq_raw if aq_raw is not None else np.zeros(64, dtype=np.float32))
                alt_query_e_list.append(aq_u)

            ref_clips_raw.append(r_raw)
            ref_clips_a440.append(r_440)
            mix_clips.append(orig_mix_mono[i0:i1] if (orig_mix_mono is not None and len(orig_mix_mono) >= i1) else None)
            win_notes_list.append(wn)
            query_e_list.append(q_u)

        # Build catalog candidates: prefer direct read-only `Step 3 e_timbre_dry_64` index (`Part B-3A` Block 3B),
        # querying EACH contrasting window unaveraged (ZERO `np.mean(query_e_list)` collapse!) and fusing by worst-window score!
        ia_sp = max(0, int(round(ts0 * sr)))
        ib_sp = min(n_samples, int(round(ts1 * sr)))
        ref_span_arr = ref_q_full[ia_sp:ib_sp] if ib_sp > ia_sp + sr else ref_q_full
        cand_source = "legacy_patch_embedding_index"
        index_diag_sp: Dict[str, Any] = {}
        ref_jtfs_list: List[Optional[Dict[str, Any]]] = []
        if fixed_candidates_override is not None:
            cat_cands = copy.deepcopy(list(fixed_candidates_override))[:max_candidates_per_span]
            cand_source = "fixed_candidates_override"
        else:
            cat_cands = []
            if bool(use_direct_step3_index) and query_e_list:
                try:
                    import step3_timbre_index as _s3idx
                    sp_notes = [
                        n for n in notes_all
                        if float(n.get("start", 0.0)) < ts1 and float(n.get("end", 0.0)) > ts0
                    ] or notes_all
                    sp_med_p = float(np.median([int(n.get("pitch", 60)) for n in sp_notes]))
                    # Pure acoustic chord-share estimate (fraction of notes with >=1 simultaneous overlap >= 40ms)
                    n_ch_ov = 0
                    for i_c, na in enumerate(sp_notes):
                        sa, ea = float(na.get("start", 0.0)), float(na.get("end", 0.0))
                        for j_c in range(max(0, i_c - 6), min(len(sp_notes), i_c + 7)):
                            if j_c == i_c:
                                continue
                            sb, eb = float(sp_notes[j_c].get("start", 0.0)), float(sp_notes[j_c].get("end", 0.0))
                            if min(ea, eb) - max(sa, sb) >= 0.04:
                                n_ch_ov += 1
                                break
                    sp_chord_share = float(n_ch_ov) / float(max(1, len(sp_notes)))

                    # All-patch multi-window direct-index retrieval (scores ALL 887/897 indexed patches across ALL contrasting
                    # windows simultaneously — ZERO per-window top-k truncation dropping genuine Pure-DI guitars/basses!).
                    # Under `h1_v8_step3_6b`, `step3_timbre_index_v2` ALREADY embeds all 120 Keyscape + 126 Trilian + 32 Kontakt
                    # states directly in `H1_V8_STEP3_6B` space, so use all `max_candidates_per_span` slots cleanly (ZERO un-indexed
                    # legacy `heavy_library_acoustic_union` overrides stealing slots or injecting un-ranked Keyscape presets!).
                    _is_s3_6b = (str(step3_model_variant or "").strip().lower() == "h1_v8_step3_6b")
                    n_dir_cap = int(max_candidates_per_span) if _is_s3_6b else max(10, int(max_candidates_per_span) - 2)
                    ref_b24_list: List[Optional[np.ndarray]] = []
                    ref_todd_list: List[Optional[float]] = []
                    ref_jtfs_list = []
                    try:
                        import acoustic_fiber_jtfs as _jtfs_ret
                    except Exception:
                        _jtfs_ret = None
                    for _rc_raw, _wn_r in zip(ref_clips_raw, win_notes_list):
                        _w_b24, _w_todd, _w_jtfs = None, None, None
                        try:
                            _rd = _s3idx.compute_probe_acoustic_descriptors(_rc_raw, _wn_r, sr=sr, a4_ref_hz=float(span_a4_hz))
                            _w_b24 = np.asarray(_rd["bark24_db"], dtype=np.float32)
                            _w_todd = float(_rd["tilt_odd_db"])
                        except Exception:
                            pass
                        if _jtfs_ret is not None:
                            try:
                                _w_jtfs = _jtfs_ret.compute_jtfs_descriptor(_rc_raw, sr=sr, use_gpu=False, max_dur_s=12.0)
                            except Exception:
                                _w_jtfs = None
                        ref_b24_list.append(_w_b24)
                        ref_todd_list.append(_w_todd)
                        ref_jtfs_list.append(_w_jtfs)
                    _s3_npz_p, _s3_meta_p = _s3idx.resolve_step3_index_paths(step3_model_variant)
                    if not (_s3_npz_p.is_file() and _s3_meta_p.is_file()):
                        _s3_npz_p, _s3_meta_p = _s3idx.DEFAULT_STEP3_INDEX_NPZ, _s3idx.DEFAULT_STEP3_INDEX_META
                    index_diag_sp: Dict[str, Any] = {}
                    direct_cands = _s3idx.query_step3_timbre_index_multiwindow(
                        query_e_list,
                        med_pitch=sp_med_p,
                        chord_share=sp_chord_share,
                        incumbent_layers=inc_layers,
                        max_candidates=n_dir_cap,
                        ref_bark24_list=ref_b24_list,
                        ref_tilt_odd_list=ref_todd_list,
                        ref_jtfs_list=ref_jtfs_list,
                        npz_path=_s3_npz_p,
                        meta_path=_s3_meta_p,
                        diagnostics_out=index_diag_sp,
                    )
                    if direct_cands:
                        cat_cands = list(direct_cands)
                        cand_source = "direct_step3_e_timbre_dry_64_index_unaveraged"
                        # Supplement strictly subsampled heavy libraries (`trilian`/`keyscape`) from full acoustic index
                        # ONLY on legacy factorized index (ZERO un-indexed pollution on `h1_v8_step3_6b`!).
                        n_rem = max(0, int(max_candidates_per_span) - len(cat_cands))
                        if (not _is_s3_6b) and n_rem > 0:
                            try:
                                heavy_sup = _build_catalog_candidates_for_span(
                                    ref_span_arr, midi_path, inc_layers, sr=sr,
                                    max_candidates=n_rem + 2,
                                    engines_only=("trilian", "keyscape"),
                                )
                                seen_dir = {(str(c.get("engine", "")).lower(), str(c.get("patch", "")).strip()) for c in cat_cands}
                                added_h = 0
                                for hc in heavy_sup:
                                    sig_h = (str(hc.get("engine", "")).lower(), str(hc.get("patch", "")).strip())
                                    if sig_h not in seen_dir:
                                        seen_dir.add(sig_h)
                                        hc["retrieval_source"] = "heavy_library_acoustic_union"
                                        cat_cands.append(hc)
                                        added_h += 1
                                        if len(cat_cands) >= int(max_candidates_per_span):
                                            break
                                if added_h > 0:
                                    cand_source = "direct_step3_e_timbre_dry_64_index_plus_heavy_union"
                            except Exception:
                                pass
                except Exception as _exc_s3i:
                    print(f"    [Step3-PatchRet] WARN direct e_timbre_dry_64 index query failed ({_exc_s3i}); using legacy shortlist", flush=True)
            if not cat_cands:
                cat_cands = _build_catalog_candidates_for_span(
                    ref_span_arr, midi_path, inc_layers, sr=sr, max_candidates=max_candidates_per_span,
                )

        # Build unified candidate list: index 0 is ALWAYS the Arm 1 incumbent!
        inc_entry: Dict[str, Any] = {
            "is_incumbent": True,
            "label": f"incumbent({inc_label})",
            "engine": str(inc_l0.get("engine", "")).lower(),
            "patch": str(inc_l0.get("patch") or ""),
            "vec_sim": 1.0,
            "layers": copy.deepcopy(inc_layers),
        }
        all_entries: List[Dict[str, Any]] = [inc_entry]
        for cc in cat_cands:
            c_lyr = copy.deepcopy(cc["layer"])
            # Preserve track's physical PB range, tuning, band limits, and section bounds
            c_lyr["gain"] = 1.0
            c_lyr["pb_range"] = float(inc_l0.get("pb_range", 2.0))
            if span_tune_override:
                c_lyr["tuning_cents"] = round(float(span_pre_tune_ct), 1)
            elif inc_l0.get("tuning_cents") is not None:
                c_lyr["tuning_cents"] = float(inc_l0["tuning_cents"])
            if inc_l0.get("hpf_hz") is not None:
                c_lyr["hpf_hz"] = float(inc_l0["hpf_hz"])
            if inc_l0.get("lpf_hz") is not None:
                c_lyr["lpf_hz"] = float(inc_l0["lpf_hz"])
            if sp["explicit_bounds"]:
                c_lyr["t_start_s"] = ts0
                c_lyr["t_end_s"] = ts1
            all_entries.append({
                "is_incumbent": False,
                "label": cc["label"],
                "engine": cc["engine"],
                "patch": cc["patch"],
                "vec_sim": cc["vec_sim"],
                "csls_pre_score": cc.get("csls_pre_score"),
                "index_raw_cos_rank": cc.get("index_raw_cos_rank"),
                "index_csls_rank": cc.get("index_csls_rank"),
                "layers": [c_lyr],
            })

        # Precompute per-window reference cache ONCE per span (reusing `ref_jtfs_list` from direct-index query!)
        ref_cache = _build_ref_window_cache(
            ref_clips_raw,
            is_bass=is_bass,
            sr=sr,
            precomputed_ref_jtfs=(ref_jtfs_list if ref_jtfs_list else None),
        )

        # Bounce clips with exact lossless 2-stage Window-0 coarse-to-fine pruning:
        #   - Incumbent (`idx_e == 0`) ALWAYS bounces & fast-screens all `W` windows first so `stage1_w0_floor`
        #     is mathematically exact before any catalog candidate is screened.
        #   - Rust VST3 sub-batches (already loaded in RAM!) & SFZ bounce Window 0 first and skip Windows `1..W-1`
        #     whenever `cos(w0) < stage1_w0_floor` (guaranteed `_step3_cand_in_catalog == False`!).
        #   - Kontakt bounces all `W` windows inside its single isolated subprocess (zero extra NI reload cost)
        #     and still prunes Windows `1..W-1` neural Step 3 calls via Window-0 screening.
        clips_by_idx: Dict[int, List[np.ndarray]] = {}
        pruned_stage1_by_idx: Dict[int, Dict[str, Any]] = {}
        w0_cache_by_idx: Dict[int, Dict[str, Any]] = {}
        inc_metrics_fast: Optional[Dict[str, Any]] = None
        inc_scored: Optional[Dict[str, Any]] = None
        stage1_w0_floor: Optional[float] = None
        n_stage1_pruned = 0
        n_heavy_guard_evals = 0

        vst_indices: List[int] = []
        sfz_indices: List[int] = []
        kontakt_indices: List[int] = []
        for idx_e, ent in enumerate(all_entries):
            _single_k8 = (len(ent.get("layers") or []) == 1) and str((ent["layers"][0]).get("engine", "")).lower() == "kontakt"
            if (not ent["is_incumbent"]) and ent["engine"] == "sfz":
                sfz_indices.append(idx_e)
            elif ((not ent["is_incumbent"]) and ent["engine"] == "kontakt") or _single_k8:
                kontakt_indices.append(idx_e)
            else:
                vst_indices.append(idx_e)

        def _finalize_incumbent_fast_screen() -> None:
            nonlocal inc_metrics_fast, inc_scored, stage1_w0_floor, peak_vram_all, nf_all
            if inc_scored is not None or 0 not in clips_by_idx:
                return
            inc_metrics_fast = _score_candidate_windows(
                cand_clips=clips_by_idx[0],
                ref_clips_raw=ref_clips_raw,
                ref_clips_a440=ref_clips_a440,
                mix_clips=mix_clips,
                win_notes_list=win_notes_list,
                query_e_list=query_e_list,
                is_bass=is_bass,
                a4_ref_hz=span_a4_hz,
                pre_tune_cents=span_pre_tune_ct,
                sr=sr,
                alt_query_e_list=(alt_query_e_list if alt_query_e_list else None),
                step3_model_variant=step3_model_variant,
                ref_cache=ref_cache,
                fast_screen_only=True,
            )
            inc_scored = {
                "label": inc_entry["label"],
                "engine": inc_entry["engine"],
                "patch": inc_entry["patch"],
                "layers": inc_entry["layers"],
                **inc_metrics_fast,
            }
            peak_vram_all = max(peak_vram_all, float(inc_metrics_fast["peak_vram_mb"]))
            nf_all += int(inc_metrics_fast["nonfinite_count"])
            stage1_w0_floor = _compute_exact_stage1_w0_floor(
                inc_scored, min_catalog_cos=min_catalog_cos, n_wins=len(wins),
            )

        def _screen_candidate_w0(idx_e: int, c_w0: np.ndarray) -> bool:
            """Return True if candidate survives Stage-1 Window-0 exact admissibility floor, False if pruned."""
            nonlocal n_stage1_pruned, peak_vram_all, nf_all
            if stage1_w0_floor is None or len(wins) < 2:
                return True
            cos_w0, pruned_rec, w0_c = _probe_window0_fast_screen(
                c_w0=c_w0,
                r_raw0=ref_clips_raw[0],
                r_440_0=ref_clips_a440[0],
                wn0=win_notes_list[0],
                q_e0=query_e_list[0],
                alt_q_e0=(alt_query_e_list[0] if alt_query_e_list else None),
                ref_cache0=ref_cache[0],
                is_bass=is_bass,
                pre_tune_cents=span_pre_tune_ct,
                sr=sr,
                step3_model_variant=step3_model_variant,
            )
            peak_vram_all = max(peak_vram_all, float(w0_c.get("peak_vram_mb", 0.0)))
            nf_all += int(w0_c.get("nf", 0))
            w0_cache_by_idx[idx_e] = w0_c
            if cos_w0 < stage1_w0_floor:
                pruned_stage1_by_idx[idx_e] = pruned_rec
                n_stage1_pruned += 1
                return False
            return True

        def _run_kontakt_bounces() -> None:
            if not kontakt_indices:
                return
            import subprocess as _sp_k8
            import soundfile as _sf_k8
            _venv_k8 = ASS_ROOT / ".venv" / "Scripts" / "python.exe"
            if not _venv_k8.is_file():
                return
            k8_batches = plan_ram_safe_vst_subbatches(
                all_entries, kontakt_indices, max_heavy=2, max_kontakt=DEFAULT_MAX_KONTAKT_PER_BATCH, max_total=2,
            )
            with tempfile.TemporaryDirectory(prefix=f"s3k8_{tk}_") as _td_k8:
                _td_kp = Path(_td_k8)
                for kb_i, kb in enumerate(k8_batches):
                    k_jobs = []
                    for idx_e in kb:
                        lyr_k = all_entries[idx_e]["layers"][0]
                        st_rel = str(lyr_k.get("state") or lyr_k.get("patch") or "").split("#", 1)[0]
                        st_p = Path(st_rel)
                        if not st_p.is_absolute():
                            st_p = ASS_ROOT / st_rel
                        if not st_p.is_file():
                            continue
                        t_st_k = int(lyr_k.get("transpose_st") or 0)
                        pb_r_k = max(0.5, float(lyr_k.get("pb_range", 2.0) or 2.0))
                        eff_tune_k = float(span_pre_tune_ct) if span_tune_override else (float(pre_tune_cents) + float(lyr_k.get("tuning_cents") or 0.0))
                        vel_rng_k = lyr_k.get("vel_range")
                        # Physical playable guitar range guard (`E2=40..D6=86` for Electri6ity):
                        # prevents out-of-range bleed notes from firing live Kontakt keyswitches (`<40`) or stuck-D6 FX keys (`>86`)!
                        is_e6 = "electri6ity" in str(st_p.name).lower()
                        det_st_k = compute_electri6ity_detune_shift(notes_all, t_st=t_st_k, eff_tune_ct=eff_tune_k, pb_range=pb_r_k) if is_e6 else 0
                        t_st_k_eff = t_st_k + det_st_k
                        eff_tune_k_eff = eff_tune_k - 100.0 * float(det_st_k)
                        pb_val_k = int(max(0, min(16383, round(8192.0 + (eff_tune_k_eff / (100.0 * pb_r_k)) * 8192.0))))
                        p_min_k = int(lyr_k.get("note_min", 40 if is_e6 else 0))
                        p_max_k = int(lyr_k.get("note_max", 86 if is_e6 else 127))
                        w_specs = []
                        for wi, (w0, w1) in enumerate(wins):
                            pre_s = min(2.0, float(w0))
                            wn_k = _slice_notes_window(notes_all, max(0.0, float(w0) - pre_s), float(w1))
                            dur_w_k = float(w1) - max(0.0, float(w0) - pre_s)
                            _k_w_notes = []
                            for nt in wn_k:
                                if float(nt["start"]) >= dur_w_k - 0.03:
                                    continue
                                pk_m = fold_kontakt_playable_pitch(
                                    int(nt["pitch"]) + t_st_k_eff,
                                    is_electri6ity=is_e6,
                                    p_min=p_min_k,
                                    p_max=p_max_k,
                                )
                                if pk_m is None:
                                    continue
                                _k_w_notes.append({
                                    "pitch": int(pk_m),
                                    "start": float(nt["start"]),
                                    "end": min(dur_w_k - 0.02, float(nt["end"])),
                                    "vel": apply_layer_vel_range(int(nt.get("vel", 90)), vel_rng_k),
                                })
                            w_specs.append({
                                "wi": wi,
                                "pre_s": pre_s,
                                "dur_s": dur_w_k,
                                "lookahead_comp_s": (0.032 if is_e6 else 0.0),
                                "treble_split_midi": (ELECTRI6ITY_TREBLE_SPLIT_MIDI if is_e6 else 0),
                                "treble_boost_db": (ELECTRI6ITY_TREBLE_PICKUP_BOOST_DB if is_e6 else 0.0),
                                "pb_val": pb_val_k,
                                "notes": _k_w_notes,
                                "out_wav": str(_td_kp / f"k8_{idx_e}_w{wi}.wav"),
                            })
                        k_jobs.append({"idx_e": idx_e, "state": str(st_p.resolve()), "wins": w_specs})
                    if not k_jobs:
                        continue
                    spec_kp = _td_kp / f"kb_{kb_i}.json"
                    spec_kp.write_text(json.dumps(k_jobs), encoding="utf-8")
                    wk_k8 = build_kontakt_isolated_worker_script(ASS_ROOT, multi_job=True)
                    try:
                        _sp_k8.run(
                            [str(_venv_k8), "-u", "-B", "-c", wk_k8, str(spec_kp)],
                            check=True, timeout=180, stdout=_sp_k8.DEVNULL, stderr=_sp_k8.DEVNULL,
                        )
                    except Exception as _exc_k8:
                        print(f"    [Step3-PatchRet] WARN Kontakt isolated batch {kb_i} failed: {_exc_k8}", flush=True)
                        continue
                    for j in k_jobs:
                        e_clips_k = []
                        ok_k = True
                        for ws in j["wins"]:
                            wp = Path(ws["out_wav"])
                            if not wp.is_file():
                                ok_k = False
                                break
                            c_raw, _ = _sf_k8.read(str(wp), dtype="float32", always_2d=True)
                            if c_raw.shape[1] == 1:
                                c_raw = np.repeat(c_raw, 2, axis=1)
                            pre_n = int(round(float(ws["pre_s"]) * sr))
                            c_arr = c_raw[pre_n:, :2] if len(c_raw) > pre_n else c_raw[:, :2]
                            i0, i1 = win_bounds[int(ws["wi"])]
                            n_w = i1 - i0
                            if len(c_arr) < n_w:
                                c_arr = np.vstack([c_arr, np.zeros((n_w - len(c_arr), 2), dtype=np.float32)])
                            e_clips_k.append(np.ascontiguousarray(c_arr[:n_w], dtype=np.float32))
                        if ok_k and len(e_clips_k) == len(wins):
                            clips_by_idx[int(j["idx_e"])] = e_clips_k
                            if int(j["idx_e"]) == 0:
                                _finalize_incumbent_fast_screen()

        def _run_sfz_bounces() -> None:
            if not sfz_indices:
                return
            try:
                import sfz_melodic_engine as _sfz_m
                for idx_e in sfz_indices:
                    lyr_z = all_entries[idx_e]["layers"][0]
                    sfz_rel = str(lyr_z.get("sfz") or lyr_z.get("patch") or "")
                    sfz_p = Path(sfz_rel)
                    if not sfz_p.is_absolute():
                        cand_r = DOT_ROOT / sfz_rel
                        sfz_p = cand_r if cand_r.exists() else (ASS_ROOT / sfz_rel)
                    if not sfz_p.is_file():
                        continue
                    e_clips: List[np.ndarray] = []
                    ok_z = True
                    pruned_z = False
                    for wi, (w0, w1) in enumerate(wins):
                        i0, i1 = win_bounds[wi]
                        n_w = i1 - i0
                        pre_s = min(2.0, float(w0))
                        try:
                            s_full = _sfz_m.render_sfz_midi(
                                sfz_p, midi_path, min(n_samples, i1 + sr), sr=sr,
                                transpose_st=int(lyr_z.get("transpose_st", 0)),
                                pb_range=float(lyr_z.get("pb_range", 2.0)),
                                tune_ct=float(span_pre_tune_ct if span_tune_override else lyr_z.get("tuning_cents", 0.0)),
                                t_start_s=max(0.0, float(w0) - pre_s),
                                t_end_s=min(song_dur_s, float(w1) + 0.15),
                            )
                            c_arr = s_full[i0:i1].astype(np.float32)
                            if len(c_arr) < n_w:
                                c_arr = np.vstack([c_arr, np.zeros((n_w - len(c_arr), 2), dtype=np.float32)])
                            c_arr = c_arr[:n_w]
                            e_clips.append(c_arr)
                            if wi == 0 and idx_e != 0 and (not _screen_candidate_w0(idx_e, c_arr)):
                                pruned_z = True
                                break
                        except Exception:
                            ok_z = False
                            break
                    if (not pruned_z) and ok_z and len(e_clips) == len(wins):
                        clips_by_idx[idx_e] = e_clips
            except Exception:
                pass

        def _run_vst_bounces() -> None:
            if not vst_indices:
                return
            # (B) Live Rust VST3 sub-batched dry bounces (RAM-safe: <=2 Kontakt, <=3 heavy engines, <=12 total per batch)
            sub_batches = plan_ram_safe_vst_subbatches(
                all_entries,
                vst_indices,
                max_heavy=DEFAULT_MAX_HEAVY_PER_BATCH,
                max_kontakt=DEFAULT_MAX_KONTAKT_PER_BATCH,
                max_total=DEFAULT_MAX_TOTAL_PER_BATCH,
            )
            # Ensure incumbent (`0`) runs in the very first batch at position 0 so `stage1_w0_floor` is exact!
            for _sb_i, _sb in enumerate(sub_batches):
                if 0 in _sb:
                    sub_batches[_sb_i] = [0] + [x for x in _sb if x != 0]
                    if _sb_i > 0:
                        sub_batches.insert(0, sub_batches.pop(_sb_i))
                    break

            mid_str = str(midi_path.resolve())
            with tempfile.TemporaryDirectory(prefix=f"s3ret_{tk}_") as td_s3:
                td_p = Path(td_s3)
                h_dir = td_p / "handoff"
                o_dir = td_p / "out"
                c_dir = td_p / "clips"
                h_dir.mkdir(parents=True, exist_ok=True)
                o_dir.mkdir(parents=True, exist_ok=True)
                c_dir.mkdir(parents=True, exist_ok=True)
                if span_tune_override:
                    try:
                        span_mid_p = td_p / f"span_{sp_i:02d}_tuned.mid"
                        shutil.copy2(midi_path, span_mid_p)
                        amp.sync_midi_tuning_lock(
                            span_mid_p,
                            float(span_pre_tune_ct),
                            pb_range_sections=[(0.0, song_dur_s + 5.0, float(inc_l0.get("pb_range", 2.0)))],
                            dur_s=song_dur_s,
                            backup_orig=False,
                        )
                        mid_str = str(span_mid_p.resolve())
                    except Exception as _exc_st:
                        print(f"    [Step3-SpanTune] WARN sync_midi_tuning_lock failed ({_exc_st}); using raw MIDI", flush=True)

                for b_i, batch in enumerate(sub_batches):
                    rec_tracks: List[Dict[str, Any]] = []
                    rm_tracks: List[Dict[str, Any]] = []
                    for idx_e in batch:
                        ak = f"s3_{sp_i:02d}_{idx_e:02d}"
                        all_entries[idx_e]["aud_key"] = ak
                        tr_b: Dict[str, Any] = {
                            "key": ak,
                            "midi": mid_str,
                            "width": 1.0,
                            "layers": copy.deepcopy(all_entries[idx_e]["layers"]),
                            "post_fx": {"room_wet": 0.0, "mono_out": False},
                        }
                        if apply_surge_guards_fn is not None:
                            try:
                                apply_surge_guards_fn(tr_b, ref_wet_st, sr)
                            except Exception:
                                pass
                        rec_tracks.append(tr_b)
                        rm_tracks.append({"key": ak})

                    slug_b = f"{song_slug}__s3ret_{tk}_{sp_i}_{b_i}"
                    rec_p = td_p / f"rec_{sp_i}_{b_i}.json"
                    rm_p = o_dir / "render_manifest.json"
                    rec_p.write_text(json.dumps({"song_slug": slug_b, "tracks": rec_tracks}, indent=2), encoding="utf-8")
                    rm_p.write_text(json.dumps({"duration_s": song_dur_s, "bpm": 115.0, "tracks": rm_tracks}, indent=2), encoding="utf-8")

                    def _try_recycle_s3_host(rsn: str) -> bool:
                        try:
                            import render_handoff as _rh_rec
                            return bool(_rh_rec._recycle_local_rust_host(live_host_url, reason=rsn, allow_interactive_port=True))
                        except Exception:
                            return False

                    def _is_s3_timeout_or_disc(exc_v: BaseException) -> bool:
                        s_low = str(exc_v).lower()
                        return (
                            ("timed out" in s_low)
                            or ("timeout" in s_low)
                            or ("10054" in s_low)
                            or ("10061" in s_low)
                            or ("remotedisconnected" in s_low)
                            or isinstance(exc_v, (TimeoutError, ConnectionError))
                        )

                    _s3_batch_loaded = False
                    for _ls_try in range(2):
                        try:
                            _http_post_json_local(
                                f"{live_host_url}/api/native/load_song",
                                {
                                    "slug": slug_b,
                                    "sync": True,
                                    "force": True,
                                    "handoff_dir": str(h_dir.resolve()),
                                    "out_dir": str(o_dir.resolve()),
                                    "recipe_path": str(rec_p.resolve()),
                                },
                                timeout=180.0,
                            )
                            _s3_batch_loaded = True
                            break
                        except Exception as exc_ls:
                            if _ls_try == 0 and _is_s3_timeout_or_disc(exc_ls) and _try_recycle_s3_host(
                                f"Step3-PatchRet load_song failure on {tk} sp{sp_i} b{b_i}"
                            ):
                                continue
                            print(f"    [Step3-PatchRet] WARN load_song failed ({tk} sp{sp_i} b{b_i}): {exc_ls}", flush=True)
                            break
                    if not _s3_batch_loaded:
                        continue

                    _consec_s3_timeouts = 0
                    for idx_e in batch:
                        ak = all_entries[idx_e]["aud_key"]
                        eng_b = str(all_entries[idx_e].get("engine", "")).lower()
                        e_clips = []
                        ok_w = True
                        pruned_v = False
                        for wi, (w0, w1) in enumerate(wins):
                            clip_w = c_dir / f"{ak}_w{wi}.wav"
                            pre_s = min(2.0, float(w0))
                            pre_n = int(round(pre_s * sr))
                            try:
                                _http_post_json_local(
                                    f"{live_host_url}/api/native/render_clip",
                                    {
                                        "track_key": ak,
                                        "t_start": max(0.0, float(w0) - pre_s),
                                        "t_end": float(w1),
                                        "out_wav": str(clip_w),
                                        "midi_path": mid_str,
                                    },
                                    timeout=90.0,
                                )
                                _consec_s3_timeouts = 0
                                if clip_w.is_file():
                                    c_raw = fx.load_44k(clip_w).astype(np.float32)
                                    c_arr = c_raw[pre_n:] if len(c_raw) > pre_n else c_raw
                                    # Guard against async Spectrasonics disk-sample streaming race right after `load_song`:
                                    # if a Keyscape/Trilian candidate emits silence (< -75 dB) on its first render_clip,
                                    # wait 2.5 s for disk preload to finish and retry once!
                                    if eng_b in ("keyscape", "trilian"):
                                        # REDUCTION_OK: axis=single_clip_silence_check | risk=short_attack_averaging | preserved=full_waveform_checked_downstream
                                        _rms_chk = float(np.sqrt(np.mean(c_arr.astype(np.float64) ** 2) + 1e-18))
                                        if 20.0 * math.log10(_rms_chk + 1e-12) < -75.0:
                                            time.sleep(2.5)
                                            _http_post_json_local(
                                                f"{live_host_url}/api/native/render_clip",
                                                {
                                                    "track_key": ak,
                                                    "t_start": max(0.0, float(w0) - pre_s),
                                                    "t_end": float(w1),
                                                    "out_wav": str(clip_w),
                                                    "midi_path": mid_str,
                                                },
                                                timeout=90.0,
                                            )
                                            if clip_w.is_file():
                                                c_raw = fx.load_44k(clip_w).astype(np.float32)
                                                c_arr = c_raw[pre_n:] if len(c_raw) > pre_n else c_raw
                                    i0, i1 = win_bounds[wi]
                                    n_w = i1 - i0
                                    if len(c_arr) < n_w:
                                        c_arr = np.vstack([c_arr, np.zeros((n_w - len(c_arr), 2), dtype=np.float32)])
                                    c_arr = c_arr[:n_w]
                                    e_clips.append(c_arr)
                                    # Lossless Stage-1 Window-0 prune right inside the already-loaded VST batch!
                                    if wi == 0 and idx_e != 0 and (not _screen_candidate_w0(idx_e, c_arr)):
                                        pruned_v = True
                                        break
                                else:
                                    ok_w = False
                            except Exception as exc_rc:
                                ok_w = False
                                print(f"    [Step3-PatchRet] WARN render_clip {ak} [{w0}-{w1}s]: {exc_rc}", flush=True)
                                if _is_s3_timeout_or_disc(exc_rc):
                                    _consec_s3_timeouts += 1
                                    if _consec_s3_timeouts >= 3:
                                        if _try_recycle_s3_host(
                                            f"Step3-PatchRet {_consec_s3_timeouts} consecutive render_clip timeouts on {tk} sp{sp_i} b{b_i}"
                                        ):
                                            _consec_s3_timeouts = 0
                                            try:
                                                _http_post_json_local(
                                                    f"{live_host_url}/api/native/load_song",
                                                    {
                                                        "slug": slug_b,
                                                        "sync": True,
                                                        "force": True,
                                                        "handoff_dir": str(h_dir.resolve()),
                                                        "out_dir": str(o_dir.resolve()),
                                                        "recipe_path": str(rec_p.resolve()),
                                                    },
                                                    timeout=180.0,
                                                )
                                            except Exception:
                                                pass
                                        break
                        if (not pruned_v) and ok_w and len(e_clips) == len(wins):
                            clips_by_idx[idx_e] = e_clips
                            if idx_e == 0:
                                _finalize_incumbent_fast_screen()

        # Always bounce incumbent (`0`) engine family FIRST so `stage1_w0_floor` is exact before screening candidates!
        if 0 in kontakt_indices:
            _run_kontakt_bounces()
            _run_vst_bounces()
            _run_sfz_bounces()
        else:
            _run_vst_bounces()
            _run_sfz_bounces()
            _run_kontakt_bounces()

        # Score incumbent + every rendered catalog candidate via read-only `e_timbre_dry_64` + lazy dry-acoustic guard
        if 0 not in clips_by_idx:
            new_non_sfz_layers.extend(inc_layers)
            span_reports.append({
                "span_index": sp_i,
                "t_start_s": ts0,
                "t_end_s": ts1,
                "eval_windows": [[w0, w1] for (w0, w1) in wins],
                "decision": "abstain_incumbent_bounce_failed",
                "reason": "incumbent dry bounce unavailable",
                "wall_s": round(time.time() - t_sp0, 3),
            })
            continue

        _finalize_incumbent_fast_screen()
        assert inc_scored is not None and inc_metrics_fast is not None

        cat_scored_list: List[Dict[str, Any]] = []
        cat_fast_raw_by_idx: Dict[int, Dict[str, Any]] = {}
        for idx_e in range(1, len(all_entries)):
            ent = all_entries[idx_e]
            if idx_e in pruned_stage1_by_idx:
                pr_rec = pruned_stage1_by_idx[idx_e]
                cat_scored_list.append({
                    "_cand_idx": idx_e,
                    "label": ent["label"],
                    "engine": ent["engine"],
                    "patch": ent["patch"],
                    "vec_sim": ent["vec_sim"],
                    "csls_pre_score": ent.get("csls_pre_score"),
                    "index_raw_cos_rank": ent.get("index_raw_cos_rank"),
                    "index_csls_rank": ent.get("index_csls_rank"),
                    "layers": ent["layers"],
                    **pr_rec,
                })
                continue
            if idx_e not in clips_by_idx:
                continue
            # For Kontakt candidates (bounced all W clips in 1 load), still apply Window-0 neural pruning!
            if idx_e not in w0_cache_by_idx and stage1_w0_floor is not None and len(wins) >= 2:
                if not _screen_candidate_w0(idx_e, clips_by_idx[idx_e][0]):
                    pr_rec = pruned_stage1_by_idx[idx_e]
                    cat_scored_list.append({
                        "_cand_idx": idx_e,
                        "label": ent["label"],
                        "engine": ent["engine"],
                        "patch": ent["patch"],
                        "vec_sim": ent["vec_sim"],
                        "csls_pre_score": ent.get("csls_pre_score"),
                        "index_raw_cos_rank": ent.get("index_raw_cos_rank"),
                        "index_csls_rank": ent.get("index_csls_rank"),
                        "layers": ent["layers"],
                        **pr_rec,
                    })
                    continue
            cm = _score_candidate_windows(
                cand_clips=clips_by_idx[idx_e],
                ref_clips_raw=ref_clips_raw,
                ref_clips_a440=ref_clips_a440,
                mix_clips=mix_clips,
                win_notes_list=win_notes_list,
                query_e_list=query_e_list,
                is_bass=is_bass,
                a4_ref_hz=span_a4_hz,
                pre_tune_cents=span_pre_tune_ct,
                sr=sr,
                alt_query_e_list=(alt_query_e_list if alt_query_e_list else None),
                step3_model_variant=step3_model_variant,
                ref_cache=ref_cache,
                fast_screen_only=True,
                w0_embed_cache=w0_cache_by_idx.get(idx_e),
            )
            cat_fast_raw_by_idx[idx_e] = cm
            peak_vram_all = max(peak_vram_all, float(cm["peak_vram_mb"]))
            nf_all += int(cm["nonfinite_count"])
            cat_scored_list.append({
                "_cand_idx": idx_e,
                "label": ent["label"],
                "engine": ent["engine"],
                "patch": ent["patch"],
                "vec_sim": ent["vec_sim"],
                "csls_pre_score": ent.get("csls_pre_score"),
                "index_raw_cos_rank": ent.get("index_raw_cos_rank"),
                "index_csls_rank": ent.get("index_csls_rank"),
                "layers": ent["layers"],
                **cm,
            })

        # Stage 3 (Exact Lazy Heavy Acoustic Guards): compute heavy guards (`JTFS`, `H1`, `D2`, `G7`, `Bark`,
        # `DriveGuard`, `f0_instability`, `beating_FWHM`) ONLY on `incumbent` + candidates that ACTUALLY clear
        # `valid_pool & _step3_cand_in_catalog & min_cos_gain` (0 heavy guards on out-of-catalog / within-margin stems!).
        eligible_fast = _find_step3_eligible_candidates(
            inc_scored,
            cat_scored_list,
            min_catalog_cos=min_catalog_cos,
            min_cos_gain=min_cos_gain,
        )
        if eligible_fast:
            inc_full = _score_candidate_windows(
                cand_clips=clips_by_idx[0],
                ref_clips_raw=ref_clips_raw,
                ref_clips_a440=ref_clips_a440,
                mix_clips=mix_clips,
                win_notes_list=win_notes_list,
                query_e_list=query_e_list,
                is_bass=is_bass,
                a4_ref_hz=span_a4_hz,
                pre_tune_cents=span_pre_tune_ct,
                sr=sr,
                alt_query_e_list=(alt_query_e_list if alt_query_e_list else None),
                step3_model_variant=step3_model_variant,
                ref_cache=ref_cache,
                fast_screen_only=False,
                precomputed_screen=inc_metrics_fast,
            )
            inc_scored = {
                "label": inc_entry["label"],
                "engine": inc_entry["engine"],
                "patch": inc_entry["patch"],
                "layers": inc_entry["layers"],
                **inc_full,
            }
            n_heavy_guard_evals += 1
            elig_ids = {int(c["_cand_idx"]) for c in eligible_fast if "_cand_idx" in c}
            for c_pos, c_obj in enumerate(cat_scored_list):
                cid = int(c_obj.get("_cand_idx", -1))
                if cid in elig_ids and cid in clips_by_idx:
                    cm_full = _score_candidate_windows(
                        cand_clips=clips_by_idx[cid],
                        ref_clips_raw=ref_clips_raw,
                        ref_clips_a440=ref_clips_a440,
                        mix_clips=mix_clips,
                        win_notes_list=win_notes_list,
                        query_e_list=query_e_list,
                        is_bass=is_bass,
                        a4_ref_hz=span_a4_hz,
                        pre_tune_cents=span_pre_tune_ct,
                        sr=sr,
                        alt_query_e_list=(alt_query_e_list if alt_query_e_list else None),
                        step3_model_variant=step3_model_variant,
                        ref_cache=ref_cache,
                        fast_screen_only=False,
                        precomputed_screen=cat_fast_raw_by_idx.get(cid),
                    )
                    ent_c = all_entries[cid]
                    cat_scored_list[c_pos] = {
                        "_cand_idx": cid,
                        "label": ent_c["label"],
                        "engine": ent_c["engine"],
                        "patch": ent_c["patch"],
                        "vec_sim": ent_c["vec_sim"],
                        "csls_pre_score": ent_c.get("csls_pre_score"),
                        "index_raw_cos_rank": ent_c.get("index_raw_cos_rank"),
                        "index_csls_rank": ent_c.get("index_csls_rank"),
                        "layers": ent_c["layers"],
                        **cm_full,
                    }
                    n_heavy_guard_evals += 1

        sel = select_step3_dry_patch_candidate(
            inc_scored,
            cat_scored_list,
            min_catalog_cos=min_catalog_cos,
            min_cos_gain=min_cos_gain,
        )
        decision = str(sel["decision"])
        adopted = sel.get("adopted_candidate")
        if decision == "adopted_step3_patch" and adopted is not None:
            any_adopted = True
            new_non_sfz_layers.extend(copy.deepcopy(adopted["layers"]))
        else:
            new_non_sfz_layers.extend(copy.deepcopy(inc_layers))

        # Compact per-candidate telemetry (strip raw `layers` and private `_screen_raw`/`_cand_idx` for clean JSON)
        _strip_keys = {"layers", "_screen_raw", "_cand_idx"}
        ranked_clean = [
            {k: v for k, v in c.items() if k not in _strip_keys}
            for c in (sel.get("ranked_candidates") or [])
        ]
        inc_clean = {k: v for k, v in inc_scored.items() if k not in _strip_keys}
        sp_rep = {
            "span_index": sp_i,
            "t_start_s": ts0,
            "t_end_s": ts1,
            "auto_split_timbre": bool(sp.get("auto_split_timbre", False)),
            "split_evidence": sp.get("split_evidence"),
            "query_source": query_src_lbl,
            "candidate_source": cand_source,
            "step3_model_variant": str(step3_model_variant),
            "index_diagnostics": index_diag_sp,
            "pre_tune_cents": round(float(pre_tune_cents), 2),
            "eval_windows": [[w0, w1] for (w0, w1) in wins],
            "decision": decision,
            "reason": sel.get("reason"),
            "incumbent": inc_clean,
            "best_catalog_label": sel.get("best_catalog_label"),
            "best_catalog_cos": sel.get("best_catalog_cos"),
            "incumbent_cos": sel.get("incumbent_cos"),
            "delta_cos_best_vs_inc": sel.get("delta_cos_best_vs_inc"),
            "min_catalog_cos_thresh": sel.get("min_catalog_cos_thresh"),
            "min_cos_gain_thresh": sel.get("min_cos_gain_thresh"),
            "adopted_label": adopted.get("label") if adopted is not None else None,
            "adopted_layer": copy.deepcopy(adopted["layers"][0]) if adopted is not None else None,
            "n_candidates_evaluated": len(cat_scored_list),
            "n_stage1_pruned": int(n_stage1_pruned),
            "n_heavy_guard_evals": int(n_heavy_guard_evals),
            "stage1_w0_floor": round(float(stage1_w0_floor), 4) if stage1_w0_floor is not None else None,
            "ranked_candidates": ranked_clean,
            "wall_s": round(time.time() - t_sp0, 3),
        }
        span_reports.append(sp_rep)
        print(
            f"  [Step3-PatchRet] {tk:24s} [{ts0:5.1f}-{ts1:5.1f}s] | {decision:28s} | "
            f"inc_cos={sel['incumbent_cos']:.4f} best_cat={sel['best_catalog_cos']:.4f} "
            f"(d={sel['delta_cos_best_vs_inc']:+.4f}, n={len(cat_scored_list)}, s1_pruned={n_stage1_pruned}, guards={n_heavy_guard_evals}, {sp_rep['wall_s']:.1f}s) | {sel['reason']}",
            flush=True,
        )

    # Coalesce adjacent auto-split sub-spans ONLY if both resolved to the exact same `(engine, patch)`
    if any(bool(s.get("auto_split_timbre", False)) for s in spans) and len(new_non_sfz_layers) >= 2:
        merged_non_sfz: List[Dict[str, Any]] = []
        for lyr in new_non_sfz_layers:
            if merged_non_sfz:
                prev = merged_non_sfz[-1]
                same_patch = (
                    str(prev.get("engine", "")).lower() == str(lyr.get("engine", "")).lower()
                    and str(prev.get("patch", "")).strip() == str(lyr.get("patch", "")).strip()
                    and str(prev.get("state", "")).strip() == str(lyr.get("state", "")).strip()
                    and prev.get("vel_range") == lyr.get("vel_range")
                    and prev.get("t_end_s") is not None
                    and lyr.get("t_start_s") is not None
                    and abs(float(prev["t_end_s"]) - float(lyr["t_start_s"])) <= 0.1
                )
                if same_patch:
                    prev["t_end_s"] = lyr.get("t_end_s")
                    continue
            merged_non_sfz.append(lyr)
        # If every auto-split span collapsed back to 1 full-song layer, remove synthetic bounds
        if len(merged_non_sfz) == 1 and not any(sp0["explicit_bounds"] for sp0 in raw_spans):
            merged_non_sfz[0].pop("t_start_s", None)
            merged_non_sfz[0].pop("t_end_s", None)
        new_non_sfz_layers = merged_non_sfz

    # Reassemble full layers preserving SFZ layers untouched
    final_layers = new_non_sfz_layers + sfz_kept
    return {
        "stem_key": tk,
        "status": "ok",
        "query_source": query_src_lbl,
        "any_adopted": bool(any_adopted),
        "decisions": [srp["decision"] for srp in span_reports],
        "spans": span_reports,
        "updated_layers": final_layers,
        "wall_s": round(time.time() - t0_all, 3),
        "peak_vram_mb": round(peak_vram_all, 2),
        "peak_vram_gb": round(peak_vram_all / 1024.0, 4),
        "nonfinite_count": int(nf_all),
    }
