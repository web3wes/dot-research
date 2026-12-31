"""
Canonical Study & Hand-Reproducibility Bundle Exporter (`study_bundle_exporter.py`)
===================================================================================
Automatically generates a self-contained, human-reproducible production tutorial bundle
(`<out_dir>/study_bundle/`) on every canonical `render_handoff.py` run so any producer
or student can inspect, solo, and recreate every stage by hand in any DAW:

  1. Raw & Refined MIDI (`midi/original_raw/`, `midi/refined/`, `midi/combined/`)
  2. Raw Untouched Dry VST/SFZ Bounces (`stems_dry_vst/*.wav`)
  3. Stage-by-Stage Progression WAVs (`stems_progression/<stem>/`:
       01_dry_vst.wav -> 02_static_filter_eq.wav -> 03_space_reverb_width.wav -> 04_final_mix_ready.wav)
  4. Fitted Human-Reproducible Parametric EQ Tables (`[Hz, gain_dB, Q]` + dynamic swing)
  5. DAW Volume Automation Curves (`automation/<stem>_volume_automation.json`) AND
     drag-and-drop MIDI CC#11 Expression Lanes (`automation/<stem>_cc11_expression.mid`)
  6. Exact 6-Stage Mastering Knob Sheet (`MASTERING_KNOBS.md` + `mastering_chain_knobs.json`)
  7. Unified Step-by-Step Walkthrough (`PRODUCTION_STUDY_GUIDE.md`) + `recipe.json` + `DAW_FX_GUIDE.md` + `fx_irs/`
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import mido
import numpy as np
import soundfile as sf
from scipy.signal import welch

THIRD_OCT_HZ = np.array(
    [
        20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160,
        200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600,
        2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000, 18000,
    ],
    dtype=np.float64,
)

# 8 musical mastering/mixing anchor frequencies for human parametric EQ fitting
HUMAN_EQ_ANCHORS_HZ = [35.0, 80.0, 180.0, 400.0, 900.0, 2200.0, 5200.0, 11000.0]


def _to_mono(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    return a.mean(axis=1) if a.ndim == 2 else a


def _active_samples_mask(mono: np.ndarray, sr: int, gate_db: float = 28.0) -> np.ndarray:
    hop = max(1, int(round(0.05 * sr)))
    n_fr = max(1, len(mono) // hop)
    frames = mono[: n_fr * hop].reshape(n_fr, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-18)
    db = 20.0 * np.log10(rms + 1e-12)
    nz = db[db > -68.0]
    if len(nz) < 4:
        return np.ones(len(mono), dtype=bool)
    thr = max(-62.0, float(np.percentile(nz, 90)) - gate_db)
    fr_ok = db >= thr
    mask = np.repeat(fr_ok, hop)
    if len(mask) < len(mono):
        mask = np.pad(mask, (0, len(mono) - len(mask)), mode="edge")
    return mask[: len(mono)]


def _stereo_side_pct(x: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] < 2:
        return 0.0
    mid = 0.5 * (a[:, 0] + a[:, 1])
    side = 0.5 * (a[:, 0] - a[:, 1])
    em = float(np.mean(mid ** 2))
    es = float(np.mean(side ** 2))
    tot = em + es
    return round(100.0 * es / tot, 1) if tot > 1e-16 else 0.0


def _crest_db(mono: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(mono ** 2) + 1e-18))
    if rms < 1e-7:
        return 0.0
    p995 = float(np.percentile(np.abs(mono), 99.5))
    return round(float(20.0 * np.log10(max(p995, 1e-9) / rms)), 2)


def fit_human_parametric_eq_from_curve(
    freqs_hz: np.ndarray,
    delta_db: np.ndarray,
    *,
    max_bands: int = 7,
    min_gain_db: float = 0.65,
) -> list[dict[str, Any]]:
    """
    Convert a continuous 1/3-octave transfer curve (`delta_db` over `freqs_hz`) into a practical
    6-to-7 band human-reproducible parametric EQ knob table (`Low Shelf`, `Bell`, `High Shelf`)
    that can be dialed directly into FabFilter Pro-Q 3 / Logic Channel EQ / Ableton EQ Eight.
    """
    f = np.asarray(freqs_hz, dtype=np.float64)
    d = np.asarray(delta_db, dtype=np.float64)
    if len(f) != len(d) or len(f) < 4:
        return []
    log_f = np.log2(np.maximum(f, 1.0))

    # Greedy peak/dip fitting with smooth Gaussian-in-log-freq bell prototypes
    residual = d.copy()
    bands: list[dict[str, Any]] = []
    # 1. Check for coherent low-shelf or high-shelf tilt first
    low_m = f <= 90.0
    if np.any(low_m):
        low_med = float(np.median(residual[low_m]))
        if abs(low_med) >= min_gain_db * 1.4:
            g_ls = float(np.clip(low_med, -15.0, 15.0))
            shape = 1.0 / (1.0 + (f / 85.0) ** 2.4)
            residual -= g_ls * shape
            bands.append({
                "type": "Low Shelf",
                "freq_hz": 85.0,
                "gain_db": round(g_ls, 1),
                "q": 0.71,
            })

    hi_m = f >= 6000.0
    if np.any(hi_m):
        hi_med = float(np.median(residual[hi_m]))
        if abs(hi_med) >= min_gain_db * 1.4:
            g_hs = float(np.clip(hi_med, -15.0, 15.0))
            shape = 1.0 / (1.0 + (6500.0 / np.maximum(f, 1.0)) ** 2.4)
            residual -= g_hs * shape
            bands.append({
                "type": "High Shelf",
                "freq_hz": 6500.0,
                "gain_db": round(g_hs, 1),
                "q": 0.71,
            })

    # 2. Fit up to `max_bands - len(bands)` parametric bell bands to the remaining residual
    while len(bands) < max_bands:
        # Restrict bells to musical 40 Hz..14 kHz range
        valid = (f >= 40.0) & (f <= 14000.0)
        if not np.any(valid):
            break
        res_v = np.where(valid, np.abs(residual), 0.0)
        idx = int(np.argmax(res_v))
        pk = float(residual[idx])
        if abs(pk) < min_gain_db:
            break
        fc = float(f[idx])
        lfc = float(log_f[idx])
        # Choose best Q in {0.7, 1.1, 1.8, 2.8} that reduces residual L2 norm the most
        best_q = 1.2
        best_shape = np.zeros_like(f)
        best_err = float(np.sum(residual ** 2))
        for q_cand in (0.7, 1.1, 1.8, 2.8):
            bw_oct = 1.44 / q_cand
            sigma = max(0.18, bw_oct * 0.5)
            sh = np.exp(-0.5 * ((log_f - lfc) / sigma) ** 2)
            # Optimal gain for this Q
            g_opt = float(np.dot(residual, sh) / (np.dot(sh, sh) + 1e-12))
            g_opt = float(np.clip(g_opt, -15.0, 15.0))
            err = float(np.sum((residual - g_opt * sh) ** 2))
            if err < best_err:
                best_err = err
                best_q = q_cand
                best_shape = sh
                pk = g_opt
        if abs(pk) < min_gain_db:
            break
        residual -= pk * best_shape
        bands.append({
            "type": "Bell",
            "freq_hz": round(fc, 1) if fc < 1000.0 else round(fc, 0),
            "gain_db": round(pk, 1),
            "q": best_q,
        })

    bands.sort(key=lambda b: float(b["freq_hz"]))
    return bands


def analyze_stem_dry_to_final(
    dry_arr: np.ndarray,
    final_arr: np.ndarray,
    sr: int,
    bpm: float = 120.0,
) -> dict[str, Any]:
    """
    Compare a stem's raw untouched dry VST/SFZ bounce (`dry_arr`) against its final mix-ready
    stem (`final_arr`) and extract human-reproducible EQ bands, dynamic-EQ swing, crest reduction,
    stereo width change, and a 250 ms macro DAW volume automation lane.
    """
    n = min(len(dry_arr), len(final_arr))
    if n < sr // 2:
        return {"available": False}
    d_st = np.asarray(dry_arr[:n], dtype=np.float64)
    f_st = np.asarray(final_arr[:n], dtype=np.float64)
    d_m = _to_mono(d_st)
    f_m = _to_mono(f_st)
    act = _active_samples_mask(f_m, sr, gate_db=28.0)
    if int(np.sum(act)) < 4096:
        act = np.ones(n, dtype=bool)

    rms_d = float(np.sqrt(np.mean(d_m[act] ** 2) + 1e-18))
    rms_f = float(np.sqrt(np.mean(f_m[act] ** 2) + 1e-18))
    avg_gain_db = float(20.0 * np.log10(max(rms_f, 1e-12) / max(rms_d, 1e-12)))

    # 1. Active-sample 31-band 1/3-octave transfer function (Final / Dry, RMS-normalized!)
    d_norm = d_m[act] * (rms_f / max(rms_d, 1e-12))
    f_act = f_m[act]
    nper = min(8192, max(1024, len(f_act) // 4))
    fw, Pd = welch(d_norm, fs=sr, nperseg=nper, noverlap=nper // 2)
    _, Pf = welch(f_act, fs=sr, nperseg=nper, noverlap=nper // 2)
    delta_31 = np.zeros(len(THIRD_OCT_HZ), dtype=np.float64)
    tot_f = float(np.sum(Pf)) + 1e-18
    for i, fc in enumerate(THIRD_OCT_HZ):
        lo, hi = fc / (2.0 ** (1.0 / 6.0)), fc * (2.0 ** (1.0 / 6.0))
        bm = (fw >= lo) & (fw < hi)
        if not np.any(bm):
            continue
        ef = float(np.sum(Pf[bm]))
        ed = float(np.sum(Pd[bm]))
        # Ignore dead ultra-quiet noise bands (< -55 dB below total) so fit focuses on audible content
        if max(ef, ed) < tot_f * 3e-6:
            delta_31[i] = 0.0
        else:
            delta_31[i] = float(np.clip(10.0 * np.log10((ef + 1e-18) / (ed + 1e-18)), -18.0, 18.0))

    eq_bands = fit_human_parametric_eq_from_curve(THIRD_OCT_HZ, delta_31, max_bands=7, min_gain_db=0.9)

    # 2. Macro DAW volume automation lane (250 ms RMS gain ride relative to avg_gain_db)
    step = max(1, int(round(0.25 * sr)))
    n_pts = n // step
    auto_pts: list[dict[str, Any]] = []
    ride_vals: list[float] = []
    beats_per_s = max(40.0, float(bpm)) / 60.0
    for k in range(n_pts):
        sl = slice(k * step, (k + 1) * step)
        rd = float(np.sqrt(np.mean(d_m[sl] ** 2) + 1e-18))
        rf = float(np.sqrt(np.mean(f_m[sl] ** 2) + 1e-18))
        if rf < rms_f * 0.04 or rd < rms_d * 0.04:
            continue
        g_rel = float(np.clip(20.0 * np.log10((rf + 1e-12) / (rd + 1e-12)) - avg_gain_db, -18.0, 18.0))
        t_s = round(k * 0.25, 2)
        tot_b = t_s * beats_per_s
        bar = int(tot_b // 4) + 1
        beat = round((tot_b % 4) + 1.0, 2)
        ride_vals.append(g_rel)
        auto_pts.append({"time_s": t_s, "bar_beat": f"{bar}.{beat:.1f}", "gain_db": round(g_rel, 2)})

    ride_p10 = round(float(np.percentile(ride_vals, 10)), 2) if ride_vals else 0.0
    ride_p90 = round(float(np.percentile(ride_vals, 90)), 2) if ride_vals else 0.0
    crest_dry = _crest_db(d_m[act])
    crest_fin = _crest_db(f_m[act])

    return {
        "available": True,
        "dry_rms_dbfs": round(float(20.0 * np.log10(rms_d + 1e-12)), 2),
        "final_rms_dbfs": round(float(20.0 * np.log10(rms_f + 1e-12)), 2),
        "avg_makeup_gain_db": round(avg_gain_db, 2),
        "dry_crest_db": crest_dry,
        "final_crest_db": crest_fin,
        "crest_shave_db": round(crest_dry - crest_fin, 2),
        "dry_stereo_side_pct": _stereo_side_pct(d_st[act]),
        "final_stereo_side_pct": _stereo_side_pct(f_st[act]),
        "macro_ride_p10_db": ride_p10,
        "macro_ride_p90_db": ride_p90,
        "macro_ride_span_db": round(ride_p90 - ride_p10, 2),
        "parametric_eq_bands": eq_bands,
        "third_oct_delta_db": [round(float(v), 2) for v in delta_31],
        "volume_automation": auto_pts,
    }


def write_cc11_automation_midi(
    auto_pts: list[dict[str, Any]],
    out_mid: Path,
    bpm: float = 120.0,
    cc_num: int = 11,
) -> None:
    """Export DAW volume/expression ride breakpoints as a drag-and-drop Standard MIDI CC#11 lane."""
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tempo = mido.bpm2tempo(max(40.0, float(bpm)))
    tr.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
    tr.append(mido.MetaMessage("track_name", name=out_mid.stem, time=0))

    last_tick = 0
    last_val = -1
    for pt in auto_pts:
        # Map [-12 dB .. +12 dB] -> CC [24 .. 127] with 0 dB = 90 (musical headroom)
        g_db = float(pt.get("gain_db", 0.0))
        val = int(round(np.clip(90.0 + g_db * 3.1, 12, 127)))
        if val == last_val:
            continue
        tick = max(last_tick, int(round(mido.second2tick(float(pt["time_s"]), 480, tempo))))
        tr.append(mido.Message("control_change", channel=0, control=cc_num, value=val, time=tick - last_tick))
        last_tick = tick
        last_val = val
    tr.append(mido.MetaMessage("end_of_track", time=0))
    out_mid.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(out_mid))


def build_mastering_knobs_payload(
    qa_report: dict[str, Any],
    *,
    hpf_hz: float = 28.0,
    mono_below_hz: float = 120.0,
) -> dict[str, Any]:
    """Convert `auto_master.py` telemetry into a structured 6-stage human-reproducible knob sheet."""
    stages = qa_report.get("stages") or {}
    st1 = stages.get("stage1_hpf") or {"cutoff_hz": hpf_hz, "slope_db_oct": 24, "phase": "minimum-phase"}
    st2 = stages.get("stage2_ms") or {}
    st3 = stages.get("stage3_eq_harsh") or {}
    st4 = stages.get("stage4_vca") or {}
    st56 = stages.get("stage5_6_limit") or {}
    before = qa_report.get("before") or {}
    after = qa_report.get("after") or {}

    eq_curve = st3.get("applied_third_oct_db") or []
    human_master_eq = (
        fit_human_parametric_eq_from_curve(THIRD_OCT_HZ, np.array(eq_curve, dtype=np.float64), max_bands=7, min_gain_db=0.35)
        if len(eq_curve) == len(THIRD_OCT_HZ) else []
    )
    return {
        "profile": qa_report.get("profile", ""),
        "target_lufs": qa_report.get("target_lufs"),
        "before_lufs": before.get("integrated_lufs"),
        "after_lufs": after.get("integrated_lufs"),
        "after_true_peak_dbtp": after.get("true_peak_dbtp"),
        "after_lra_lu": after.get("lra_lu"),
        "after_plr_db": after.get("plr_db"),
        "stage1_sub_hpf": {
            "cutoff_hz": st1.get("cutoff_hz", hpf_hz),
            "slope_db_oct": st1.get("slope_db_oct", 24),
            "filter_type": "4th-order Minimum-Phase High-Pass + DC Offset Removal",
        },
        "stage2_ms_imaging": {
            "mono_bass_below_hz": st2.get("mono_below_hz", mono_below_hz),
            "side_level_scale": st2.get("side_trim", 1.0),
            "side_air_shelf_hz": 7500.0,
            "side_air_shelf_db": st2.get("side_air_db_applied", 0.0),
        },
        "stage3_master_eq_and_deharsh": {
            "match_eq_applied": bool(st3.get("match_eq_applied", False)),
            "min_cut_db": st3.get("max_cut_db", 0.0),
            "max_boost_db": st3.get("max_boost_db", 0.0),
            "human_parametric_eq_bands": human_master_eq,
            "dynamic_harshness_tamer": {
                "band_hz": [2500.0, 6500.0],
                "attack_ms": 8.0,
                "release_ms": 70.0,
                "ratio": "2.0:1",
                "p95_gr_db": st3.get("harshness_tamer_p95_gr_db", 0.0),
                "max_gr_db": st3.get("harshness_tamer_max_gr_db", 0.0),
            },
        },
        "stage4_vca_bus_glue": {
            "style": "SSL G-Bus VCA Glue + 12% Analog Console Warmth",
            "sidechain_hpf_hz": 95.0,
            "attack_ms": 24.0,
            "release_ms": 150.0,
            "ratio": "1.55:1",
            "p90_gr_db": st4.get("vca_p90_gr_db", 0.0),
            "max_gr_db": st4.get("vca_max_gr_db", 0.0),
            "analog_console_wet_pct": 12.0,
        },
        "stage5_soft_clipper_4x": {
            "oversampling": "4x",
            "threshold_below_ceiling_db": -2.2,
            "engaged_samples_pct": st56.get("soft_clip_engaged_pct", 0.0),
        },
        "stage6_true_peak_limiter_4x": {
            "oversampling": "4x",
            "input_drive_db": st56.get("drive_db", 0.0),
            "lookahead_ms": 1.5,
            "dual_release_ms": [38.0, 175.0],
            "ceiling_dbtp": st56.get("effective_ceiling_dbtp", -1.05),
            "p95_gr_db": st56.get("limiter_p95_gr_db", 0.0),
            "max_gr_db": st56.get("limiter_max_gr_db", 0.0),
            "final_safety_trim_db": st56.get("final_safety_trim_db", 0.0),
        },
    }


def render_mastering_knobs_markdown(knobs: dict[str, Any], song_label: str = "") -> str:
    s1 = knobs["stage1_sub_hpf"]
    s2 = knobs["stage2_ms_imaging"]
    s3 = knobs["stage3_master_eq_and_deharsh"]
    dh = s3["dynamic_harshness_tamer"]
    s4 = knobs["stage4_vca_bus_glue"]
    s5 = knobs["stage5_soft_clipper_4x"]
    s6 = knobs["stage6_true_peak_limiter_4x"]
    lines = [
        f"# Human-Reproducible 6-Stage Mastering Knob Sheet{(' — ' + song_label) if song_label else ''}",
        "",
        f"- **Profile:** `{knobs.get('profile')}`",
        f"- **Loudness Transformation:** `{knobs.get('before_lufs')} LUFS` (Premaster) → **`{knobs.get('after_lufs')} LUFS`** (Target `{knobs.get('target_lufs')} LUFS`), True Peak **`{knobs.get('after_true_peak_dbtp')} dBTP`**, LRA `{knobs.get('after_lra_lu')} LU`, PLR `{knobs.get('after_plr_db')} dB`",
        "",
        "## Signal Chain (Dial In Order in Any DAW)",
        "",
        f"### Stage 1 — Sub-Rumble High-Pass & DC Removal",
        f"- **Filter:** `{s1['filter_type']}` at **`{s1['cutoff_hz']} Hz`** (`{s1['slope_db_oct']} dB/oct`)",
        "",
        f"### Stage 2 — Mid/Side Stereo Imaging",
        f"- **Mono Maker (Bass Mono Crossover):** `< {s2['mono_bass_below_hz']} Hz` mono",
        f"- **Side Level Scale:** `{s2['side_level_scale']}x` (`{round(20.0 * math.log10(max(float(s2['side_level_scale'] or 1.0), 1e-4)), 2):+.2f} dB`)",
        f"- **Side Air High-Shelf:** `{s2['side_air_shelf_db']:+.2f} dB` above `{s2['side_air_shelf_hz']:.0f} Hz`",
        "",
        "### Stage 3A — Mastering Parametric EQ (Fitted From Minimum-Phase Match Curve)",
    ]
    eq_b = s3.get("human_parametric_eq_bands") or []
    if eq_b:
        lines.append("| Band | Type | Frequency | Gain | Q |")
        lines.append("|---:|---|---:|---:|---:|")
        for bi, b in enumerate(eq_b, 1):
            lines.append(f"| {bi} | {b['type']} | `{b['freq_hz']} Hz` | `{b['gain_db']:+.1f} dB` | `{b['q']}` |")
    else:
        lines.append("- Transparent (all EQ bands within `±0.35 dB` — bypass mastering EQ).")
    lines.extend([
        "",
        "### Stage 3B — Dynamic Harshness Tamer (Dynamic EQ / De-Esser Band)",
        f"- **Band:** `{dh['band_hz'][0]:.0f}–{dh['band_hz'][1]:.0f} Hz` | **Ratio:** `{dh['ratio']}` | **Attack / Release:** `{dh['attack_ms']} ms / {dh['release_ms']} ms`",
        f"- **Target Gain Reduction:** `P95 = {dh['p95_gr_db']:+.2f} dB` (max `{dh['max_gr_db']:+.2f} dB` on loudest peaks)",
        "",
        "### Stage 4 — SSL-Style VCA Bus Glue + Console Warmth",
        f"- **Sidechain HPF:** `{s4['sidechain_hpf_hz']} Hz` | **Ratio:** `{s4['ratio']}` | **Attack / Release:** `{s4['attack_ms']} ms / {s4['release_ms']} ms`",
        f"- **Target Gain Reduction:** `P90 = {s4['p90_gr_db']:+.2f} dB` (max `{s4['max_gr_db']:+.2f} dB`)",
        f"- **Analog Console Saturation:** `{s4['analog_console_wet_pct']}%` parallel gentle even+odd warmth",
        "",
        "### Stage 5 — 4× Oversampled Pre-Limiter Soft Clipper",
        f"- **Threshold:** `{s5['threshold_below_ceiling_db']} dB` below limiter ceiling | **Samples Engaged:** `{s5['engaged_samples_pct']:.3f}%` (transient tips only)",
        "",
        "### Stage 6 — 4× Oversampled Lookahead Brickwall True-Peak Limiter",
        f"- **Input Drive:** **`{s6['input_drive_db']:+.2f} dB`** | **Ceiling:** **`{s6['ceiling_dbtp']} dBTP`**",
        f"- **Lookahead:** `{s6['lookahead_ms']} ms` | **Dual Release:** `{s6['dual_release_ms'][0]} ms` (transients) / `{s6['dual_release_ms'][1]} ms` (sustains)",
        f"- **Target Gain Reduction:** `P95 = {s6['p95_gr_db']:+.2f} dB` (max `{s6['max_gr_db']:+.2f} dB`)",
        "",
    ])
    return "\n".join(lines)


def _resolve_vocal_track_spec(
    ap_vx: dict[str, Any],
    manifest: dict[str, Any],
    handoff_dir: Path,
    midi_search_dir: Path,
) -> dict[str, Any] | None:
    """Resolve exact role, mono/poly mode, audio path, and MIDI path for ANY lead or backing vocal passthrough track."""
    vk = str(ap_vx.get("key") or "")
    vkl = vk.lower()
    is_lead = bool(ap_vx.get("is_lead_vocal") or ("lead_vocal" in vkl))
    is_back = bool(ap_vx.get("is_backing_vocal") or ("backing" in vkl) or ("harmon" in vkl))
    if not (is_lead or is_back):
        return None
    if is_lead:
        v_role = "lead_vocal"
        is_poly = False
    else:
        v_role = str(ap_vx.get("vocal_role") or "")
        if not v_role:
            if "adlib" in vkl:
                v_role = "backing_vocal_adlib"
            elif "chop" in vkl:
                v_role = "backing_vocal_chops"
            elif "choir" in vkl or "harmon" in vkl:
                v_role = "backing_vocal_harmony_choir"
            else:
                v_role = "backing_harmonies"
        v_mode = str(ap_vx.get("vocal_mode") or "").lower()
        is_poly = (v_mode != "mono") and ("adlib" not in vkl)

    dry_v = handoff_dir / "stems_dry" / f"{vk}.wav"
    wet_v = handoff_dir / str(ap_vx.get("ref_wet") or ap_vx.get("path") or f"stems_wet/{vk}.wav")
    aud_v = dry_v if dry_v.is_file() else wet_v
    if not aud_v.is_file():
        return None

    # Resolve exact per-stem MIDI (NEVER collide multiple backing_* vocal stems!)
    mid_rel = ap_vx.get("midi")
    if not mid_rel:
        for mt in (manifest.get("tracks") or []):
            wet_names = {Path(w).stem for w in (mt.get("wet_stems") or [])}
            if str(mt.get("fx_key") or "") == vk or str(mt.get("id") or "") == vk or (vk in wet_names):
                mid_rel = mt.get("midi")
                if mid_rel:
                    break
    mid_p: Path | None = None
    if mid_rel:
        cand_in_search = midi_search_dir / Path(str(mid_rel)).name
        cand_in_ho = handoff_dir / str(mid_rel)
        if cand_in_search.is_file():
            mid_p = cand_in_search
        elif cand_in_ho.is_file():
            mid_p = cand_in_ho
    if mid_p is None and midi_search_dir.is_dir():
        slug_suf = vk.split("_", 1)[-1] if "_" in vk else vk
        exact_cands = sorted(midi_search_dir.glob(f"*{slug_suf}.mid"))
        if exact_cands:
            mid_p = exact_cands[0]
        elif is_lead:
            lead_cands = sorted(midi_search_dir.glob("*lead_vocal*.mid"))
            if lead_cands:
                mid_p = lead_cands[0]

    return {
        "stem_key": vk,
        "is_lead": is_lead,
        "is_backing": is_back,
        "vocal_role": v_role,
        "is_poly": is_poly,
        "audio_path": aud_v,
        "midi_path": mid_p,
    }


def start_vocal_expr_prefetch(
    *,
    song_slug: str,
    handoff_dir: Path,
    out_dir: Path,
    recipe: dict[str, Any],
    manifest: dict[str, Any],
) -> dict[str, Any] | None:
    """Run Whisper + SOFA + torchfcpe + WavLM on lead + ALL backing vocals sequentially in one background thread during Mastering."""
    songgen_py = Path(r"<PYTHON_VENV>/python")
    vox_pro_script = Path(__file__).resolve().parent / "vocal_expression_pro.py"
    if not (songgen_py.is_file() and vox_pro_script.is_file()):
        return None
    import subprocess as _sub_pf
    import threading as _thr_pf

    bundle_dir = out_dir / "study_bundle"
    midi_ref_dir = bundle_dir / "midi" / "refined"
    vox_exp_dst = bundle_dir / "midi_llm_training" / "vocal_expression"
    midi_ref_dir.mkdir(parents=True, exist_ok=True)
    vox_exp_dst.mkdir(parents=True, exist_ok=True)
    bpm = float(manifest.get("bpm") or (manifest.get("song_meta") or {}).get("bpm") or 120.0)
    artist_tag = str(recipe.get("artist_id") or "")

    specs: list[dict[str, Any]] = []
    for _ap_vx in (recipe.get("audio_passthrough") or []):
        spec = _resolve_vocal_track_spec(_ap_vx, manifest, handoff_dir, handoff_dir / "midi" / "tracks")
        if spec is None:
            continue
        mid_dst: Path | None = None
        if spec["midi_path"] is not None and spec["midi_path"].is_file():
            mid_dst = midi_ref_dir / spec["midi_path"].name
            shutil.copy2(spec["midi_path"], mid_dst)
        spec["midi_dst"] = mid_dst
        specs.append(spec)

    if not specs:
        return None

    results: dict[str, dict[str, Any]] = {}

    def _run_seq() -> None:
        for sp in specs:
            vk = sp["stem_key"]
            cmd = [
                str(songgen_py),
                str(vox_pro_script),
                "--dry-vocal", str(sp["audio_path"]),
                "--out-dir", str(vox_exp_dst),
                "--stem-key", vk,
                "--song-slug", song_slug,
                "--bpm", f"{bpm:.2f}",
                "--artist-id", artist_tag,
                "--vocal-role", sp["vocal_role"],
            ]
            if sp["is_poly"]:
                cmd.extend(["--polyphonic", "--no-update-midi"])
            if sp["midi_dst"] is not None and sp["midi_dst"].is_file():
                cmd.extend(["--midi", str(sp["midi_dst"])])
            try:
                res = _sub_pf.run(cmd, capture_output=True, text=True, timeout=240)
                results[vk] = {
                    "stdout": res.stdout or "",
                    "stderr": res.stderr or "",
                    "rc": int(res.returncode),
                    "midi_path": sp["midi_dst"],
                    "is_poly": sp["is_poly"],
                    "vocal_role": sp["vocal_role"],
                }
            except Exception as _exc_pf:
                results[vk] = {
                    "stdout": "",
                    "stderr": str(_exc_pf),
                    "rc": 1,
                    "midi_path": sp["midi_dst"],
                    "is_poly": sp["is_poly"],
                    "vocal_role": sp["vocal_role"],
                }

    th = _thr_pf.Thread(target=_run_seq, name="vocal_expr_prefetch", daemon=True)
    th.start()
    return {"thread": th, "results": results, "vox_exp_dst": vox_exp_dst}


def export_study_bundle(
    *,
    song_slug: str,
    handoff_dir: Path,
    out_dir: Path,
    recipe: dict[str, Any],
    manifest: dict[str, Any],
    stage_snapshots: dict[str, dict[str, np.ndarray]],
    stems_rendered: dict[str, np.ndarray],
    premaster_wav: Path,
    commercial_wav: Path | None,
    qa_data: dict[str, Any] | None,
    sr: int = 44100,
    vocal_expr_prefetch: dict[str, Any] | None = None,
) -> Path:
    """
    Build the complete self-contained `<out_dir>/study_bundle/` folder for hand-reproducible learning:
      - `PRODUCTION_STUDY_GUIDE.md`
      - `recipe.json`, `manifest.json`, `DAW_FX_GUIDE.md`
      - `midi/original_raw/`, `midi/refined/`, `midi/combined/`
      - `fx_irs/`
      - `stems_dry_vst/*.wav` (also mirrored to `<out_dir>/stems_dry_vst/`)
      - `stems_progression/<stem>/01_dry_vst.wav .. 04_final_mix_ready.wav`
      - `automation/<stem>_volume_automation.json` + `<stem>_cc11_expression.mid`
      - `mix_and_master/` (`MASTERING_KNOBS.md`, `mastering_chain_knobs.json`, premaster & master copies)
    """
    bundle_dir = out_dir / "study_bundle"
    midi_raw_dir = bundle_dir / "midi" / "original_raw"
    midi_ref_dir = bundle_dir / "midi" / "refined"
    midi_comb_dir = bundle_dir / "midi" / "combined"
    dry_vst_top = out_dir / "stems_dry_vst"
    dry_vst_b = bundle_dir / "stems_dry_vst"
    prog_dir = bundle_dir / "stems_progression"
    auto_dir = bundle_dir / "automation"
    mm_dir = bundle_dir / "mix_and_master"
    for d in (midi_raw_dir, midi_ref_dir, midi_comb_dir, dry_vst_top, dry_vst_b, prog_dir, auto_dir, mm_dir):
        d.mkdir(parents=True, exist_ok=True)

    bpm = float(manifest.get("bpm") or (manifest.get("song_meta") or {}).get("bpm") or 120.0)
    key_str = str(manifest.get("key") or (manifest.get("song_meta") or {}).get("key") or "Unknown")

    # 1. Copy canonical metadata, recipe, DAW_FX_GUIDE, FX IRs, and Raw + Refined MIDIs
    (bundle_dir / "recipe.json").write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    for fname in ("manifest.json", "DAW_FX_GUIDE.md", "AGENT_HANDOFF.md", "instrument_purity_audit.json"):
        src_f = handoff_dir / fname
        if src_f.is_file():
            shutil.copy2(src_f, bundle_dir / fname)
    irs_src = handoff_dir / "fx_irs"
    if irs_src.is_dir():
        irs_dst = bundle_dir / "fx_irs"
        irs_dst.mkdir(parents=True, exist_ok=True)
        for wf in sorted(irs_src.glob("*.wav")):
            shutil.copy2(wf, irs_dst / wf.name)

    midi_tracks_dir = handoff_dir / "midi" / "tracks"
    if midi_tracks_dir.is_dir():
        for mf in sorted(midi_tracks_dir.glob("*.mid")):
            shutil.copy2(mf, midi_ref_dir / mf.name)
            bak = mf.with_suffix(mf.suffix + ".orig.bak")
            if bak.is_file():
                shutil.copy2(bak, midi_raw_dir / mf.name)
    midi_root = handoff_dir / "midi"
    if midi_root.is_dir():
        for mf in sorted(midi_root.glob("*.mid")):
            shutil.copy2(mf, midi_comb_dir / mf.name)

    # 2. Export stage-by-stage progression WAVs, Dry VST WAVs, Parametric EQ fits, & DAW Automation lanes!
    stem_analyses: dict[str, dict[str, Any]] = {}
    drum_tracks = (recipe.get("drums") or {}).get("tracks") or {}
    mel_by_key = {tr["key"]: tr for tr in (recipe.get("tracks") or [])}
    pass_by_key = {ap["key"]: ap for ap in (recipe.get("audio_passthrough") or [])}

    for sk in sorted(stems_rendered.keys()):
        fin_arr = stems_rendered[sk]
        snaps = stage_snapshots.get(sk) or {}
        s_prog = prog_dir / sk
        s_prog.mkdir(parents=True, exist_ok=True)
        if sk in pass_by_key:
            # Vocals & Backing Vocals: preserve full Dry -> Isolated FX Tail -> Wet progression,
            # fitted Dry->Wet parametric EQ, dynamics/width deltas, Stage-4 reverb/delay/IR blueprint,
            # DAW volume automation + CC#11 lane, and proposed vocal MIDI!
            dry_v_p = handoff_dir / "stems_dry" / f"{sk}.wav"
            fx_v_p = handoff_dir / "stems_fx_only" / f"{sk}_fx_only.wav"
            wet_v_p = handoff_dir / "stems_wet" / f"{sk}.wav"
            dry_v_arr = None
            if dry_v_p.is_file():
                shutil.copy2(dry_v_p, s_prog / "01_dry_vocal.wav")
                shutil.copy2(dry_v_p, dry_vst_top / f"{sk}.wav")
                shutil.copy2(dry_v_p, dry_vst_b / f"{sk}.wav")
                dry_v_arr, _ = sf.read(str(dry_v_p), dtype="float64")
                if dry_v_arr.ndim == 1:
                    dry_v_arr = np.column_stack([dry_v_arr, dry_v_arr])
            if fx_v_p.is_file():
                shutil.copy2(fx_v_p, s_prog / "02_fx_tail_only.wav")
            if wet_v_p.is_file():
                shutil.copy2(wet_v_p, s_prog / "03_wet_vocal.wav")
            else:
                sf.write(s_prog / "03_wet_vocal.wav", np.clip(fin_arr, -0.995, 0.995), sr, subtype="PCM_24")
            if dry_v_arr is not None:
                ana = analyze_stem_dry_to_final(dry_v_arr, fin_arr, sr=sr, bpm=bpm)
                stem_analyses[sk] = ana
                if ana.get("available"):
                    auto_payload = {
                        "stem": sk,
                        "role": "vocal_passthrough",
                        "bpm": bpm,
                        "avg_makeup_gain_db": ana["avg_makeup_gain_db"],
                        "macro_ride_p10_db": ana["macro_ride_p10_db"],
                        "macro_ride_p90_db": ana["macro_ride_p90_db"],
                        "parametric_eq_bands": ana["parametric_eq_bands"],
                        "breakpoints": ana["volume_automation"],
                    }
                    (auto_dir / f"{sk}_volume_automation.json").write_text(
                        json.dumps(auto_payload, indent=2), encoding="utf-8"
                    )
                    if ana["volume_automation"]:
                        write_cc11_automation_midi(
                            ana["volume_automation"],
                            auto_dir / f"{sk}_cc11_expression.mid",
                            bpm=bpm,
                            cc_num=11,
                        )
            continue
        dry_arr = snaps.get("01_dry_vst")
        if dry_arr is None and (dry_vst_top / f"{sk}.wav").is_file():
            try:
                _cached_dry, _ = sf.read(str(dry_vst_top / f"{sk}.wav"), dtype="float64")
                if _cached_dry.ndim == 1:
                    _cached_dry = np.column_stack([_cached_dry, _cached_dry])
                dry_arr = _cached_dry
            except Exception:
                dry_arr = None
        if dry_arr is not None:
            dry_c = np.clip(dry_arr, -0.995, 0.995)
            sf.write(dry_vst_top / f"{sk}.wav", dry_c, sr, subtype="PCM_24")
            sf.write(dry_vst_b / f"{sk}.wav", dry_c, sr, subtype="PCM_24")
            sf.write(s_prog / "01_dry_vst.wav", dry_c, sr, subtype="PCM_24")
        for st_name in ("02_static_filter_eq", "03_space_reverb_width"):
            if snaps.get(st_name) is not None:
                sf.write(s_prog / f"{st_name}.wav", np.clip(snaps[st_name], -0.995, 0.995), sr, subtype="PCM_24")
        sf.write(s_prog / "04_final_mix_ready.wav", np.clip(fin_arr, -0.995, 0.995), sr, subtype="PCM_24")

        if dry_arr is not None:
            ana = analyze_stem_dry_to_final(dry_arr, fin_arr, sr=sr, bpm=bpm)
            stem_analyses[sk] = ana
            if ana.get("available"):
                auto_payload = {
                    "stem": sk,
                    "bpm": bpm,
                    "avg_makeup_gain_db": ana["avg_makeup_gain_db"],
                    "macro_ride_p10_db": ana["macro_ride_p10_db"],
                    "macro_ride_p90_db": ana["macro_ride_p90_db"],
                    "parametric_eq_bands": ana["parametric_eq_bands"],
                    "breakpoints": ana["volume_automation"],
                }
                (auto_dir / f"{sk}_volume_automation.json").write_text(
                    json.dumps(auto_payload, indent=2), encoding="utf-8"
                )
                if ana["volume_automation"]:
                    write_cc11_automation_midi(
                        ana["volume_automation"],
                        auto_dir / f"{sk}_cc11_expression.mid",
                        bpm=bpm,
                        cc_num=11,
                    )

    # 3. Copy premaster & commercial master + export 6-Stage Mastering Knob Sheet
    if premaster_wav.is_file():
        shutil.copy2(premaster_wav, mm_dir / premaster_wav.name)
    master_knobs: dict[str, Any] | None = None
    if commercial_wav is not None and commercial_wav.is_file():
        shutil.copy2(commercial_wav, mm_dir / commercial_wav.name)
    if qa_data:
        master_knobs = build_mastering_knobs_payload(qa_data)
        knobs_json_txt = json.dumps(master_knobs, indent=2)
        knobs_md_txt = render_mastering_knobs_markdown(master_knobs, song_label=song_slug)
        (out_dir / "mastering_chain_knobs.json").write_text(knobs_json_txt, encoding="utf-8")
        (out_dir / "MASTERING_KNOBS.md").write_text(knobs_md_txt, encoding="utf-8")
        (mm_dir / "mastering_chain_knobs.json").write_text(knobs_json_txt, encoding="utf-8")
        (mm_dir / "MASTERING_KNOBS.md").write_text(knobs_md_txt, encoding="utf-8")

    # 4. Write Unified Human-Readable `PRODUCTION_STUDY_GUIDE.md`
    md: list[str] = [
        f"# Complete Production & Mixing Study Guide — `{song_slug}`",
        "",
        "Everything needed to recreate this track **100% by hand in any DAW** (Ableton, Logic, FL Studio, Reaper, Ardour, Pro Tools):",
        f"- **Tempo / Key:** `{bpm:.2f} BPM` | `{key_str}`",
        "- **Audio Provenance:** Every drum, bass, guitar, piano, and synth stem in this bundle is **100% synthesized from scratch from MIDI** using real VST3/SFZ instruments (zero original instrument audio copied). Only the separated vocal tracks (`audio_passthrough`) are original audio.",
        "- **Folder Map:**",
        "  - `midi/original_raw/` & `midi/refined/` — raw vs. cleaned MIDI files (+ `midi/combined/` full multi-track MIDI)",
        "  - `stems_dry_vst/` — raw untouched VST3/SFZ output before any EQ, reverb, or dynamics",
        "  - `stems_progression/<stem>/` — listen in sequence: `01_dry_vst.wav` → `02_static_filter_eq.wav` → `03_space_reverb_width.wav` → `04_final_mix_ready.wav`",
        "  - `automation/` — DAW volume automation `.json` + drag-and-drop MIDI CC#11 Expression lanes",
        "  - `fx_irs/` — extracted room/hall convolution impulse responses",
        "  - `mix_and_master/` — Premaster WAV, Commercial Master WAV, and 6-Stage `MASTERING_KNOBS.md`",
        "",
        "---",
        "",
        "## 1. Per-Stem Instrument, Sound Design, EQ, Space & Automation Recipe",
        "",
    ]

    # Map Stage-4 FX measurements by stem key for vocal & instrument FX blueprints
    fx_by_stem: dict[str, dict[str, Any]] = {}
    for m_tr in (manifest.get("tracks") or []):
        fxm = m_tr.get("fx_measured")
        for wrel in (m_tr.get("wet_stems") or []):
            if fxm and (m_tr.get("fx_key") == Path(wrel).stem or len(m_tr.get("wet_stems") or []) == 1):
                fx_by_stem[Path(wrel).stem] = fxm

    for sk in sorted(stems_rendered.keys()):
        if sk in pass_by_key:
            ap = pass_by_key[sk]
            md.append(f"### `{sk}` — Vocal Dry → Wet Blueprint (Original Separated Vocal)")
            # Find exact matching proposed vocal MIDI file for this stem
            _vspec_md = _resolve_vocal_track_spec(ap, manifest, handoff_dir, midi_ref_dir)
            if _vspec_md and _vspec_md.get("midi_path") is not None:
                md.append(f"- **Proposed Vocal MIDI:** `midi/refined/{_vspec_md['midi_path'].name}` (raw backup in `midi/original_raw/`)")
            md.append(
                f"- **Stage Progression WAVs:** `stems_progression/{sk}/01_dry_vocal.wav` (UVR-dried) "
                f"→ `02_fx_tail_only.wav` (isolated reverb/delay tail) → `03_wet_vocal.wav` (full wet)"
            )
            fxv = fx_by_stem.get(sk) or {}
            if fxv:
                taps = fxv.get("delay_taps") or []
                tap_s = ", ".join(
                    f"`{float(t.get('ms', t.get('delay_ms', 0))):.1f} ms` ({t.get('nearest_grid', t.get('subdivision', 'free'))})"
                    for t in taps[:3]
                ) or "none"
                wet_pct = float(fxv.get("wet_mix_est_pct", fxv.get("est_wet_pct", 0.0)) or 0.0)
                rt60_v = float(fxv.get("rt60_s", 0.0) or 0.0)
                pred_v = float(fxv.get("predelay_ms", 0.0) or 0.0)
                fader_v = float(fxv.get("daw_fader_vs_lead_vocal_db", 0.0) or 0.0)
                fx_dry_v = float(fxv.get("fx_vs_dry_db", 0.0) or 0.0)
                eqb = fxv.get("eq_bands") or {}
                md.append(
                    f"- **Measured Vocal Space & FX Chain (Stage 4):** Est. Wet Mix **`{wet_pct:.1f}%`** (`FX vs Dry {fx_dry_v:+.1f} dB`) | "
                    f"Reverb **`RT60 = {rt60_v:.2f} s`**, Pre-Delay **`{pred_v:.1f} ms`** | "
                    f"Fader vs Lead Vox **`{fader_v:+.1f} dB`** | Delay Taps: {tap_s} | "
                    f"Convolution IR: `fx_irs/{fxv.get('ir_file') or (sk + '_ir.wav')}`"
                )
                if eqb:
                    md.append(
                        f"- **Vocal Tonal Balance (`Sub/LowMid/HiMid/Air`):** "
                        f"`{eqb.get('sub_lt120hz_pct', 0):.1f}%` / `{eqb.get('lowmid_120_500hz_pct', 0):.1f}%` / "
                        f"`{eqb.get('himid_500_3khz_pct', 0):.1f}%` / `{eqb.get('air_gt3khz_pct', 0):.1f}%`"
                    )
            ana = stem_analyses.get(sk)
            if ana and ana.get("available"):
                md.append(
                    f"- **Dry Vocal → Wet Vocal Delta:** RMS `{ana['dry_rms_dbfs']} dBFS → {ana['final_rms_dbfs']} dBFS` "
                    f"| Crest `{ana['dry_crest_db']} dB → {ana['final_crest_db']} dB` "
                    f"| Stereo Side `{ana['dry_stereo_side_pct']}% → {ana['final_stereo_side_pct']}%` "
                    f"| Volume Ride `P10..P90 = {ana['macro_ride_p10_db']:+.1f}..{ana['macro_ride_p90_db']:+.1f} dB` "
                    f"(`automation/{sk}_cc11_expression.mid`)"
                )
                eq_b = ana.get("parametric_eq_bands") or []
                if eq_b:
                    md.append("- **Fitted Dry → Wet Vocal Parametric EQ:**")
                    md.append("  | Band | Type | Freq | Gain | Q |")
                    md.append("  |---:|---|---:|---:|---:|")
                    for bi, b in enumerate(eq_b, 1):
                        md.append(f"  | {bi} | {b['type']} | `{b['freq_hz']} Hz` | `{b['gain_db']:+.1f} dB` | `{b['q']}` |")
            md.append("")
            continue
        md.append(f"### `{sk}`")
        if sk in drum_tracks:
            dc = drum_tracks[sk]
            md.append(
                f"- **Instrument / Kit:** `{dc.get('engine', 'sfz').upper()}` — `{dc.get('sfz') or dc.get('ssd5_kit') or 'studio kit'}` "
                f"| Pitch `{dc.get('pitch_st', 0.0):+.1f} st` | Decay `{dc.get('decay_ms', 0)} ms` | Vel Curve `{dc.get('vel_exp', 1.0)}` | Clip Ceiling `{dc.get('clip_ceil', 0)}`"
            )
            md.append(
                f"- **Manual Filter & Space:** HPF `{dc.get('hpf_hz', 0)} Hz` (ord `{dc.get('hpf_order', 2)}`), "
                f"LPF `{dc.get('lpf_hz', 0)} Hz` (ord `{dc.get('lpf_order', 2)}`), "
                f"Room Reverb `{float(dc.get('room_wet', 0))*100:.0f}%` (`RT60={dc.get('room_rt60_s', 0)}s`), Width `{dc.get('width', 0)}`"
            )
            if dc.get("match_eq"):
                meq_s = ", ".join(f"`{b[0]:.0f}Hz {b[1]:+.1f}dB (Q {b[2]})`" for b in dc["match_eq"])
                md.append(f"- **Pre-Bounce Static EQ (`match_eq`):** {meq_s}")
        elif sk in mel_by_key:
            tr = mel_by_key[sk]
            md.append(f"- **Role:** {tr.get('label', sk)} | **MIDI:** `midi/refined/{Path(tr.get('midi', '')).name}`")
            for li, lyr in enumerate(tr.get("layers") or [], 1):
                win_s = f" [{lyr.get('t_start_s', 0):.1f}–{lyr.get('t_end_s', 0):.1f}s]" if ("t_start_s" in lyr or "t_end_s" in lyr) else ""
                md.append(
                    f"  - **Layer {li}{win_s}:** `{lyr.get('engine', '').upper()}` — `{lyr.get('patch') or lyr.get('sfz')}` "
                    f"(DB: `{lyr.get('db', 'factory')}`, transpose `{lyr.get('transpose_st', 0):+d} st`, gain `{lyr.get('gain', 1.0)}`, "
                    f"HPF `{lyr.get('hpf_hz', 0)} Hz`, LPF `{lyr.get('lpf_hz', 0)} Hz`)"
                )
            pfx = tr.get("post_fx") or {}
            md.append(
                f"- **Post-FX Chain:** HPF `{pfx.get('hpf_hz', 0)} Hz` (ord `{pfx.get('hpf_order', 2)}`), "
                f"LPF `{pfx.get('lpf_hz', 0)} Hz` (ord `{pfx.get('lpf_order', 2)}`), "
                f"Stereo Hall Reverb `{float(pfx.get('room_wet', 0))*100:.0f}%` (`RT60={pfx.get('room_rt60_s', 0)}s`)"
            )
            if pfx.get("kick_sub_carve"):
                kc = pfx["kick_sub_carve"] if isinstance(pfx["kick_sub_carve"], dict) else {}
                md.append(
                    f"- **Kick-Keyed Sidechain Sub Carve:** `{kc.get('lo_hz', 40)}–{kc.get('hi_hz', 120)} Hz`, "
                    f"`-{kc.get('duck_db', 3.0)} dB` duck (`atk {kc.get('atk_ms', 5)} ms / rel {kc.get('rel_ms', 80)} ms`)"
                )

        ana = stem_analyses.get(sk)
        if ana and ana.get("available"):
            md.append(
                f"- **Dry VST → Final Mix Delta:** RMS `{ana['dry_rms_dbfs']} dBFS → {ana['final_rms_dbfs']} dBFS` "
                f"(makeup `{ana['avg_makeup_gain_db']:+.1f} dB`) | Crest `{ana['dry_crest_db']} dB → {ana['final_crest_db']} dB` "
                f"(transient shave `{ana['crest_shave_db']:+.1f} dB`) | Stereo Side `{ana['dry_stereo_side_pct']}% → {ana['final_stereo_side_pct']}%` "
                f"| Macro Volume Ride `P10..P90 = {ana['macro_ride_p10_db']:+.1f}..{ana['macro_ride_p90_db']:+.1f} dB` "
                f"(exported to `automation/{sk}_cc11_expression.mid`)"
            )
            eq_b = ana.get("parametric_eq_bands") or []
            if eq_b:
                md.append("- **Fitted Human-Reproducible Parametric EQ (Dial on Top of `01_dry_vst.wav`):**")
                md.append("  | Band | Type | Freq | Gain | Q |")
                md.append("  |---:|---|---:|---:|---:|")
                for bi, b in enumerate(eq_b, 1):
                    md.append(f"  | {bi} | {b['type']} | `{b['freq_hz']} Hz` | `{b['gain_db']:+.1f} dB` | `{b['q']}` |")
        md.append("")

    # Bus / Anti-Soupiness Section
    asoup = recipe.get("anti_soupiness") or {}
    md.extend([
        "---",
        "",
        "## 2. Mix Bus & Anti-Soupiness Vocal Pocket Settings",
        f"- **Bed Bus Stems:** `{', '.join(recipe.get('bed_bus_stems') or [])}`",
        f"- **Bed Bus HPF:** `{asoup.get('bed_bus_hpf_hz', 45.0)} Hz`",
        f"- **Vocal-Keyed Midrange Ducking (`1–4 kHz`):** `-{asoup.get('bed_bus_vocal_duck_db', 1.2)} dB`",
        f"- **Low-Mid Mud Carve (`180–450 Hz`):** `{asoup.get('bed_bus_mud_carve_db', -0.9)} dB`",
        "",
    ])

    if master_knobs is not None:
        md.extend(["---", "", render_mastering_knobs_markdown(master_knobs, song_label=song_slug)])

    (bundle_dir / "PRODUCTION_STUDY_GUIDE.md").write_text("\n".join(md), encoding="utf-8")

    # 5. Export ready-to-train `slseanwu/MIDI-LLM_Llama-3.2-1B` artifacts (`midi_llm_training/`):
    #    - `combined_gm_for_amt.mid` (multi-layer accurate GM Program #s + Ch 10 Drums + refined vocals!)
    #    - `sections/*.mid` (8-bar section chunks INCLUDING sparse/vocal-led intros + 4-bar continuation context!)
    #    - `vocal_expression/*.json` (SynthV / OpenUtau-DiffSinger pitchDelta + loudness sidecars!)
    #    - `midi_llm_sft_records.jsonl` (fleshed-out musical prompts + chords + sections + production recipe!)
    ml_dir = bundle_dir / "midi_llm_training"
    ml_sec_dir = ml_dir / "sections"
    ml_sec_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale section MIDI chunks from earlier runs before writing fresh chunks
    for _old_m in ml_sec_dir.glob("chunk_*.mid"):
        try:
            _old_m.unlink()
        except Exception:
            pass

    # Mirror SynthV / OpenUtau-ready vocal expression sidecars (if generated during vocal MIDI refinement)
    vox_exp_rel_map: dict[str, str] = {}
    vox_pitch_expr_datasets: dict[str, dict[str, Any]] = {}
    vox_exp_dst = ml_dir / "vocal_expression"
    vox_exp_dst.mkdir(parents=True, exist_ok=True)
    vox_exp_src = out_dir / "vocal_expression"
    if vox_exp_src.is_dir():
        for jf in sorted(vox_exp_src.glob("*_expression.json")):
            shutil.copy2(jf, vox_exp_dst / jf.name)
            vox_exp_rel_map[jf.stem.replace("_expression", "")] = str(
                (vox_exp_dst / jf.name).relative_to(bundle_dir)
            ).replace("\\", "/")

    # Run Canonical Neural Vocal Expression Stack (`faster-whisper-large-v3-turbo` -> `SOFA tgm_en_v100`
    # -> `torchfcpe` CUDA 10ms F0 + breathiness/tension -> `WavLM-SV` 512-d artist embedding) on
    # BOTH lead vocals AND EVERY sub-split backing vocal track (`backing_vocal_adlib`, `backing_vocal_chops`,
    # `backing_vocal_harmony_choir`, etc.)! Monophonic vocals get FCPE neural MIDI pitch lock; polyphonic
    # harmony choirs preserve all simultaneous chord voices verbatim while attaching word/phoneme alignment!
    songgen_py = Path(r"<PYTHON_VENV>/python")
    vox_pro_script = Path(__file__).resolve().parent / "vocal_expression_pro.py"
    mert_style_rel: str | None = None
    song_lyrics_combined_rel: str | None = None
    combined_lyrics_timeline: list[dict[str, Any]] = []
    _mix_for_mert = commercial_wav if (commercial_wav is not None and commercial_wav.is_file()) else premaster_wav
    if songgen_py.is_file() and vox_pro_script.is_file():
        import subprocess as _sub_vx
        _artist_tag = str(recipe.get("artist_id") or "")
        if vocal_expr_prefetch and vocal_expr_prefetch.get("thread") is not None:
            try:
                vocal_expr_prefetch["thread"].join(timeout=420)
            except Exception:
                pass
        _pf_results = (vocal_expr_prefetch or {}).get("results") or {}
        for _ap_vx in (recipe.get("audio_passthrough") or []):
            _vsp = _resolve_vocal_track_spec(_ap_vx, manifest, handoff_dir, midi_ref_dir)
            if _vsp is None:
                continue
            _vk_vx = _vsp["stem_key"]
            _aud_v = _vsp["audio_path"]
            _mid_v = _vsp["midi_path"]
            _is_poly_v = bool(_vsp["is_poly"])
            _vrole_v = str(_vsp["vocal_role"])
            _pf_entry = _pf_results.get(_vk_vx)
            try:
                if _pf_entry is not None:
                    _vx_out = str(_pf_entry.get("stdout") or "")
                    _vx_err = str(_pf_entry.get("stderr") or "")
                    _vx_rc = int(_pf_entry.get("rc", 0))
                    _pf_mid = _pf_entry.get("midi_path")
                    if _vx_rc == 0 and _pf_mid is not None and Path(_pf_mid).is_file():
                        _mid_v = Path(_pf_mid)
                    # Run lightweight ~3s --mert-only on commercial_wav once now that mastering finished
                    if _vx_rc == 0 and _mix_for_mert is not None and _mix_for_mert.is_file() and mert_style_rel is None:
                        _cmd_mert = [
                            str(songgen_py), str(vox_pro_script),
                            "--dry-vocal", str(_aud_v), "--out-dir", str(vox_exp_dst),
                            "--stem-key", _vk_vx, "--song-slug", song_slug,
                            "--artist-id", _artist_tag, "--mix-wav", str(_mix_for_mert), "--mert-only",
                        ]
                        _res_m = _sub_vx.run(_cmd_mert, capture_output=True, text=True, timeout=90)
                        for _mln in (_res_m.stdout or "").splitlines():
                            if _mln.startswith("MERT_ONLY_REPORT_JSON:"):
                                _mrep = json.loads(_mln.split("MERT_ONLY_REPORT_JSON:", 1)[1].strip())
                                if _mrep.get("mert_style_json"):
                                    mert_style_rel = str(Path(_mrep["mert_style_json"]).relative_to(bundle_dir)).replace("\\", "/")
                else:
                    _cmd_vx = [
                        str(songgen_py),
                        str(vox_pro_script),
                        "--dry-vocal", str(_aud_v),
                        "--out-dir", str(vox_exp_dst),
                        "--stem-key", _vk_vx,
                        "--song-slug", song_slug,
                        "--bpm", f"{bpm:.2f}",
                        "--artist-id", _artist_tag,
                        "--vocal-role", _vrole_v,
                    ]
                    if _is_poly_v:
                        _cmd_vx.extend(["--polyphonic", "--no-update-midi"])
                    if _mix_for_mert is not None and _mix_for_mert.is_file() and mert_style_rel is None:
                        _cmd_vx.extend(["--mix-wav", str(_mix_for_mert)])
                    if _mid_v is not None and _mid_v.is_file():
                        _cmd_vx.extend(["--midi", str(_mid_v)])
                    _res_vx = _sub_vx.run(_cmd_vx, capture_output=True, text=True, timeout=240)
                    _vx_out, _vx_err, _vx_rc = (_res_vx.stdout or ""), (_res_vx.stderr or ""), int(_res_vx.returncode)
                for _ln in (_vx_out or "").splitlines():
                    if _ln.startswith("VOCAL_EXPR_REPORT_JSON:"):
                        _vrep = json.loads(_ln.split("VOCAL_EXPR_REPORT_JSON:", 1)[1].strip())
                        if _vrep.get("mert_style_json") and mert_style_rel is None:
                            mert_style_rel = str(Path(_vrep["mert_style_json"]).relative_to(bundle_dir)).replace("\\", "/")
                        _lyr_p = Path(_vrep["lyrics_json"]) if _vrep.get("lyrics_json") else None
                        vox_pitch_expr_datasets[_vk_vx] = {
                            "vocal_role": _vrep.get("vocal_role", _vrole_v),
                            "is_monophonic": bool(_vrep.get("is_monophonic", not _is_poly_v)),
                            "dataset_json": str(Path(_vrep["dataset_json"]).relative_to(bundle_dir)).replace("\\", "/"),
                            "expression_json": str(Path(_vrep["expression_json"]).relative_to(bundle_dir)).replace("\\", "/"),
                            "textgrid": (str(Path(_vrep["textgrid"]).relative_to(bundle_dir)).replace("\\", "/") if _vrep.get("textgrid") else None),
                            "diffsinger_csv": str(Path(_vrep["diffsinger_csv"]).relative_to(bundle_dir)).replace("\\", "/"),
                            "lyrics_json": (str(_lyr_p.relative_to(bundle_dir)).replace("\\", "/") if (_lyr_p and _lyr_p.is_file()) else None),
                            "lyrics_srt": (str(Path(_vrep["lyrics_srt"]).relative_to(bundle_dir)).replace("\\", "/") if _vrep.get("lyrics_srt") else None),
                            "n_phrases": _vrep.get("n_phrases", 0),
                            "n_words": _vrep.get("n_words", 0),
                            "n_whisper_words": _vrep.get("n_whisper_words", _vrep.get("n_words", 0)),
                            "n_words_note_aligned": _vrep.get("n_words_note_aligned", 0),
                            "word_note_alignment_pct": _vrep.get("word_note_alignment_pct", 0.0),
                            "n_phonemes": _vrep.get("n_phonemes", 0),
                            "n_breaths_ap": _vrep.get("n_breaths_ap", 0),
                            "n_notes_cleaned": _vrep.get("n_notes_cleaned", 0),
                            "fcpe_pitch_corrections": _vrep.get("fcpe_pitch_corrections", 0),
                            "has_speaker_embedding": _vrep.get("has_speaker_embedding", False),
                            "has_mert_embedding": bool(_vrep.get("has_mert_embedding", False) or (mert_style_rel is not None)),
                            "timings_s": _vrep.get("timings_s", {}),
                        }
                        vox_exp_rel_map[_vk_vx] = vox_pitch_expr_datasets[_vk_vx]["expression_json"]
                        if _lyr_p and _lyr_p.is_file():
                            try:
                                _ld = json.loads(_lyr_p.read_text(encoding="utf-8"))
                                for _seg in (_ld.get("segments") or []):
                                    _txt_s = str(_seg.get("text") or "").strip()
                                    if _txt_s:
                                        combined_lyrics_timeline.append({
                                            "stem_key": _vk_vx,
                                            "vocal_role": _vrole_v,
                                            "is_monophonic": not _is_poly_v,
                                            "start_s": float(_seg.get("start_s", 0.0)),
                                            "end_s": float(_seg.get("end_s", 0.0)),
                                            "text": _txt_s,
                                            "words": _seg.get("words") or [],
                                        })
                            except Exception:
                                pass
                    elif "[VocalExpr-AI]" in _ln or "[VocalExpr/" in _ln:
                        print(_ln, flush=True)
                if _vx_rc == 0 and (not _is_poly_v) and _mid_v is not None and _mid_v.is_file():
                    # Keep handoff refined monophonic vocal MIDI synced with FCPE-cleaned notes & pitch bends
                    _ho_mid = handoff_dir / "midi" / "tracks" / _mid_v.name
                    if _ho_mid.is_file():
                        shutil.copy2(_mid_v, _ho_mid)
                elif _vx_rc != 0:
                    print(f"  [VocalExpr-AI] WARN ({_vk_vx}) exit={_vx_rc}: {(_vx_err or '')[-350:]}", flush=True)
            except Exception as _exc_vx:
                print(f"  [VocalExpr-AI] WARN ({_vk_vx}): {_exc_vx}", flush=True)

        if combined_lyrics_timeline:
            combined_lyrics_timeline.sort(key=lambda x: (x["start_s"], x["stem_key"]))
            comb_lyr_p = vox_exp_dst / "song_lyrics_combined.json"
            comb_lyr_p.write_text(
                json.dumps(
                    {
                        "song_slug": song_slug,
                        "n_vocal_tracks": len(vox_pitch_expr_datasets),
                        "n_segments": len(combined_lyrics_timeline),
                        "timeline": combined_lyrics_timeline,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            song_lyrics_combined_rel = str(comb_lyr_p.relative_to(bundle_dir)).replace("\\", "/")

    # Map refined MIDI filenames -> recipe track configs so multi-layer stems split into accurate GM programs!
    recipe_by_midi_name: dict[str, dict[str, Any]] = {}
    for _tr_r in (recipe.get("tracks") or []):
        _mrel = str(_tr_r.get("midi") or "")
        if _mrel:
            recipe_by_midi_name[Path(_mrel).name.lower()] = _tr_r

    def _gm_for_layer(
        patch_s: str,
        engine_s: str,
        label_s: str,
        fname_s: str,
        med_pitch: float = 60.0,
        param_ov: dict[str, Any] | None = None,
        hpf_hz: float = 0.0,
    ) -> tuple[int, int, str, str]:
        """Map a layer/track timbre to `(gm_channel, gm_program, role_tag, human_timbre_desc)` with zero channel clashes."""
        pl = patch_s.lower()
        ll = label_s.lower()
        fl = fname_s.lower()
        po = param_ov or {}
        if "drum" in fl:
            return 9, 0, "drums", "drums"
        if "lead_vocal" in fl:
            return 5, 54, "lead_vocal", "expressive lead vocal melody"
        if ("backing" in fl or "harmon" in fl) and "adlib" in fl:
            return 6, 54, "backing_vocal_adlib", "expressive backing vocal ad-lib and call-and-response"
        if ("backing" in fl or "harmon" in fl) and "chop" in fl:
            return 11, 53, "backing_vocal_chops", "rhythmic backing vocal chops and hooks"
        if "backing" in fl or "harmon" in fl:
            return 12, 52, "backing_vocals", "lush multi-part backing vocal harmonies"
        if "bass" in fl or "bass" in pl or "trilian" in engine_s.lower():
            if any(k in (pl + " " + ll) for k in ("808", "sine", "sub", "moog", "synth")) or med_pitch < 38.0:
                return 1, 38, "sub_bass", "deep 808 sub-bass"
            if any(k in (pl + " " + ll) for k in ("upright", "acoustic")):
                return 1, 32, "bass", "warm upright acoustic bass"
            return 1, 33, "bass", "fingered electric bass"
        # Detect single-osc high whistle / flute counter-melodies BEFORE falling back to generic EP/pad!
        is_whistle_like = (
            ("whistle" in pl)
            or ("whistle" in ll and (med_pitch >= 69.0 or float(po.get("a_osc_2_mute", 0.0)) >= 0.5 or hpf_hz >= 200.0))
        )
        if is_whistle_like:
            return 7, 78, "whistle_lead", "floating high sine whistle counter-melody"
        if "flute" in pl:
            return 7, 73, "flute_lead", "airy flute melody"
        if any(k in (pl + " " + ll + " " + fl) for k in ("fiddle", "solo violin")):
            return 7, 110, "fiddle", "expressive solo fiddle / violin"
        if "harmonica" in (pl + " " + ll + " " + fl):
            return 7, 22, "harmonica", "bluesy harmonica"
        if any(k in (pl + " " + ll + " " + fl) for k in ("pedal steel", "steel guitar", "dobro", "slide guitar")):
            return 8, 26, "pedal_steel", "gliding pedal steel / slide guitar"
        if any(k in (pl + " " + ll + " " + fl) for k in ("banjo", "mandolin")):
            return 3, 105, "banjo", "picked banjo / mandolin"
        if any(k in (pl + " " + ll + " " + fl) for k in ("nylon", "classical guitar")):
            return 3, 24, "acoustic_guitar", "fingerpicked nylon acoustic guitar"
        if any(k in (pl + " " + ll + " " + fl) for k in ("acoustic guitar", "steel string", "dreadnought", "martin", "taylor")):
            return 3, 25, "acoustic_guitar", "strummed steel-string acoustic guitar"
        if any(k in (pl + " " + ll) for k in ("distort", "overdrive", "crunch", "rock guitar")):
            return 3, 29, "overdrive_guitar", "overdriven electric guitar"
        if any(k in pl for k in ("e-guitar", "guitar", "pluck")):
            desc_g = "plucked ambient electric guitar arpeggio" if ("ambient" in pl or "arp" in ll) else "clean electric guitar"
            return 3, 27, "clean_guitar", desc_g
        if any(k in (pl + " " + ll) for k in ("c7", "grand", "steinway", "acoustic piano")):
            return 2, 0, "acoustic_piano", "warm concert-hall acoustic grand piano"
        if any(k in pl for k in ("rhodes", "suitcase", "wurl", "electric piano", "ep")):
            return 2, 4, "electric_piano", "warm electric piano"
        if "piano" in fl:
            return 2, 0, "acoustic_piano", "acoustic grand piano"
        if "rhodes" in fl:
            return 2, 4, "electric_piano", "warm electric piano"
        if "guitar" in fl:
            return 3, 27, "clean_guitar", "clean electric guitar"
        if any(k in (pl + " " + fl) for k in ("organ", "b3")):
            return 8, 16, "organ", "soulful drawbar organ"
        if any(k in (pl + " " + fl) for k in ("brass", "horn", "trumpet", "sax")):
            return 8, 61, "brass", "warm horn section"
        if any(k in (pl + " " + fl) for k in ("string", "violin", "cello")):
            return 4, 48, "strings", "lush ensemble strings"
        if "pad" in pl or "pad" in fl:
            return 4, 89, "synth_pad", "atmospheric warm synth pad"
        if "lead" in pl or "synth" in pl or "synth" in fl:
            return 7, 81, "synth_lead", "expressive synth lead"
        return 8, 80, "synth_aux", "melodic synth layer"

    comb_mid = mido.MidiFile(ticks_per_beat=480)
    tempo_us = mido.bpm2tempo(max(40.0, bpm))
    all_notes_flat: list[dict[str, Any]] = []
    gm_track_buckets: dict[tuple[int, int, str], list[dict[str, Any]]] = {}
    timbre_by_role: dict[str, str] = {}

    for mf_p in sorted(midi_ref_dir.glob("*.mid")):
        fl_name = mf_p.name.lower()
        is_vox = ("vocal" in fl_name) or ("backing" in fl_name)
        is_lead_v = "lead_vocal" in fl_name
        is_back_v = ("backing" in fl_name) or ("harmon" in fl_name)
        try:
            sm = mido.MidiFile(str(mf_p))
        except Exception:
            continue
        tpb_s = sm.ticks_per_beat or 480
        tmp_s = 500000
        t_s = 0.0
        act_n: dict[int, tuple[float, int]] = {}
        t_notes: list[tuple[float, float, int, int]] = []
        for msg in mido.merge_tracks(sm.tracks):
            t_s += mido.tick2second(msg.time, tpb_s, tmp_s)
            if msg.type == "set_tempo":
                tmp_s = msg.tempo
            elif msg.type == "note_on" and msg.velocity > 0:
                act_n[int(msg.note)] = (t_s, int(msg.velocity))
            elif (msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0)) and int(msg.note) in act_n:
                s0, v0 = act_n.pop(int(msg.note))
                t_notes.append((s0, max(s0 + 0.03, t_s), int(msg.note), v0))
        if not t_notes:
            continue

        rec_tr = recipe_by_midi_name.get(fl_name)
        layers_r = list((rec_tr or {}).get("layers") or [])
        has_time_layers = len(layers_r) >= 2 and any(("t_start_s" in ly or "t_end_s" in ly) for ly in layers_r)
        lbl_tr = str((rec_tr or {}).get("label") or mf_p.stem)

        # Group notes by active layer when a multi-timbre stem has time-windowed layers!
        layer_groups: list[tuple[dict[str, Any], list[tuple[float, float, int, int]]]] = []
        if has_time_layers:
            by_li: dict[int, list[tuple[float, float, int, int]]] = {}
            for nt in t_notes:
                s0 = nt[0]
                matched_li = 0
                for li, ly in enumerate(layers_r):
                    ts_l = float(ly.get("t_start_s", 0.0))
                    te_l = float(ly.get("t_end_s", 1e9))
                    if ts_l - 0.05 <= s0 < te_l:
                        matched_li = li
                        break
                by_li.setdefault(matched_li, []).append(nt)
            for li, grp_notes in sorted(by_li.items()):
                layer_groups.append((layers_r[li], grp_notes))
        else:
            ly0 = layers_r[0] if layers_r else {}
            layer_groups.append((ly0, t_notes))

        for ly_cfg, grp_notes in layer_groups:
            med_p = float(np.median([x[2] for x in grp_notes]))
            ch_u, prog_u, role_u, timbre_u = _gm_for_layer(
                patch_s=str(ly_cfg.get("patch") or ly_cfg.get("sfz") or ""),
                engine_s=str(ly_cfg.get("engine") or ""),
                label_s=lbl_tr,
                fname_s=mf_p.name,
                med_pitch=med_p,
                param_ov=ly_cfg.get("param_overrides"),
                hpf_hz=float(ly_cfg.get("hpf_hz", 0.0) or 0.0),
            )
            is_dr = (ch_u == 9)
            if is_dr:
                hh_cnt = sum(1 for x in grp_notes if x[2] in (42, 44, 46))
                if hh_cnt >= max(40, int(0.45 * len(grp_notes))):
                    timbre_u = "crisp trap drums with intricate hi-hat rolls"
                else:
                    timbre_u = "punchy studio drums"
            timbre_by_role[role_u] = timbre_u
            bkey = (ch_u, prog_u, role_u)
            bucket = gm_track_buckets.setdefault(bkey, [])
            for s0, e0, p_n, v_n in grp_notes:
                nd = {
                    "start": s0, "end": e0, "pitch": p_n, "vel": v_n,
                    "ch": ch_u, "prog": prog_u, "role": role_u, "timbre": timbre_u,
                    "stem_id": mf_p.stem, "track_label": lbl_tr,
                    "is_drum": is_dr, "is_vocal": is_vox,
                    "is_lead_vocal": is_lead_v, "is_backing_vocal": is_back_v,
                }
                all_notes_flat.append(nd)
                bucket.append(nd)

    for (ch_u, prog_u, role_u), nlist in sorted(gm_track_buckets.items()):
        tr_out = mido.MidiTrack()
        comb_mid.tracks.append(tr_out)
        if len(comb_mid.tracks) == 1:
            tr_out.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=0))
        tr_out.append(mido.MetaMessage("track_name", name=role_u, time=0))
        if ch_u != 9:
            tr_out.append(mido.Message("program_change", channel=ch_u, program=prog_u, time=0))
        evs: list[tuple[int, int, mido.Message]] = []
        for nn in nlist:
            tk0 = max(0, int(round(mido.second2tick(nn["start"], 480, tempo_us))))
            tk1 = max(tk0 + 10, int(round(mido.second2tick(nn["end"], 480, tempo_us))))
            evs.append((tk0, 1, mido.Message("note_on", channel=ch_u, note=nn["pitch"], velocity=max(1, nn["vel"]), time=0)))
            evs.append((tk1, 0, mido.Message("note_off", channel=ch_u, note=nn["pitch"], velocity=0, time=0)))
        evs.sort(key=lambda x: (x[0], x[1]))
        prev_tk = 0
        for tk_e, _, m_e in evs:
            tr_out.append(m_e.copy(time=max(0, tk_e - prev_tk)))
            prev_tk = tk_e
        tr_out.append(mido.MetaMessage("end_of_track", time=0))

    comb_gm_path = ml_dir / "combined_gm_for_amt.mid"
    comb_mid.save(str(comb_gm_path))

    def _write_window_mid(win_notes: list[dict[str, Any]], t_origin: float, out_p: Path) -> int:
        wm = mido.MidiFile(ticks_per_beat=480)
        by_ch: dict[tuple[int, int, str], list[dict[str, Any]]] = {}
        for nn in win_notes:
            by_ch.setdefault((nn["ch"], nn["prog"], nn["role"]), []).append(nn)
        cnt_n = 0
        for ti, ((ch_k, pr_k, rk), nlist) in enumerate(sorted(by_ch.items())):
            tr_w = mido.MidiTrack()
            wm.tracks.append(tr_w)
            if ti == 0:
                tr_w.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=0))
            tr_w.append(mido.MetaMessage("track_name", name=rk, time=0))
            if ch_k != 9:
                tr_w.append(mido.Message("program_change", channel=ch_k, program=pr_k, time=0))
            evs_w: list[tuple[int, int, mido.Message]] = []
            for nn in nlist:
                s_rel = max(0.0, float(nn["start"]) - t_origin)
                e_rel = max(s_rel + 0.03, float(nn["end"]) - t_origin)
                tk0 = int(round(mido.second2tick(s_rel, 480, tempo_us)))
                tk1 = max(tk0 + 10, int(round(mido.second2tick(e_rel, 480, tempo_us))))
                evs_w.append((tk0, 1, mido.Message("note_on", channel=ch_k, note=nn["pitch"], velocity=nn["vel"], time=0)))
                evs_w.append((tk1, 0, mido.Message("note_off", channel=ch_k, note=nn["pitch"], velocity=0, time=0)))
                cnt_n += 1
            evs_w.sort(key=lambda x: (x[0], x[1]))
            ptk = 0
            for tk_e, _, m_e in evs_w:
                tr_w.append(m_e.copy(time=max(0, tk_e - ptk)))
                ptk = tk_e
            tr_w.append(mido.MetaMessage("end_of_track", time=0))
        if cnt_n > 0:
            wm.save(str(out_p))
        return cnt_n

    # Automatic Chord Progression Detector (purely data-driven from MIDI notes — zero song hardcoding!)
    _PC_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    _CHORD_TEMPLATES = [
        ("maj7", (0, 4, 7, 11)),
        ("m7", (0, 3, 7, 10)),
        ("7", (0, 4, 7, 10)),
        ("", (0, 4, 7)),
        ("m", (0, 3, 7)),
        ("sus2", (0, 2, 7)),
        ("sus4", (0, 5, 7)),
        ("5", (0, 7)),
    ]

    def _detect_chunk_chords(win_notes: list[dict[str, Any]], t0: float, t1: float, bar_len: float) -> list[str]:
        harm_n = [n for n in win_notes if (not n["is_drum"]) and (not n["is_lead_vocal"])]
        if len(harm_n) < 3:
            return []
        step_s = max(bar_len, 2.0 * bar_len if (t1 - t0) >= 6.0 * bar_len else bar_len)
        chords_seq: list[str] = []
        ts = t0
        while ts < t1 - 0.5 * bar_len:
            te = min(t1, ts + step_s)
            pc_w = np.zeros(12, dtype=np.float64)
            bass_pc_w = np.zeros(12, dtype=np.float64)
            for n in harm_n:
                ov = max(0.0, min(float(n["end"]), te) - max(float(n["start"]), ts))
                if ov <= 0.0:
                    continue
                pc = int(n["pitch"]) % 12
                w = ov * (float(n["vel"]) / 100.0)
                if n["role"] in ("sub_bass", "bass"):
                    pc_w[pc] += w * 1.5
                    bass_pc_w[pc] += w * 2.0
                else:
                    pc_w[pc] += w
            tot_w = float(np.sum(pc_w))
            if tot_w > 0.08:
                pc_n = pc_w / tot_w
                best_sc = -1e9
                best_lbl = ""
                b_root = int(np.argmax(bass_pc_w)) if float(np.sum(bass_pc_w)) > 0.05 else -1
                for r_i in range(12):
                    for suf, ivs in _CHORD_TEMPLATES:
                        tpl = np.zeros(12, dtype=np.float64)
                        for iv in ivs:
                            tpl[(r_i + iv) % 12] = 1.0
                        in_e = float(np.sum(pc_n * tpl))
                        out_e = float(np.sum(pc_n * (1.0 - tpl)))
                        sc = in_e - 0.55 * out_e - 0.04 * len(ivs)
                        if r_i == b_root:
                            sc += 0.22
                        elif pc_n[r_i] >= 0.22:
                            sc += 0.10
                        if sc > best_sc:
                            best_sc = sc
                            best_lbl = f"{_PC_NAMES[r_i]}{suf}"
                if best_lbl and (not chords_seq or chords_seq[-1] != best_lbl):
                    chords_seq.append(best_lbl)
            ts += step_s
        return chords_seq[:6]

    def _infer_genres_and_style() -> tuple[list[str], list[str], list[str]]:
        roles_all = set(timbre_by_role.keys())
        rec_genres = [str(g).strip().lower().replace(" ", "_") for g in (recipe.get("genres") or []) if str(g).strip()]
        rec_vibes = [str(v).strip() for v in (recipe.get("vibe_tags") or []) if str(v).strip()]
        tags: list[str] = []
        if rec_genres:
            g_label = " / ".join(g.replace("_", " ") for g in rec_genres[:2])
            if rec_vibes:
                tags.append(f"{rec_vibes[0]} {g_label}")
            else:
                tags.append(f"modern {g_label}")
            genres_out = rec_genres
        elif any(r in roles_all for r in ("pedal_steel", "fiddle", "banjo")):
            tags.append("authentic roots / americana / country")
            genres_out = ["country", "americana"]
        elif "overdrive_guitar" in roles_all:
            tags.append("modern rock / indie")
            genres_out = ["rock"]
        elif "acoustic_guitar" in roles_all and "sub_bass" not in roles_all:
            tags.append("organic acoustic singer-songwriter")
            genres_out = ["acoustic", "folk_pop"]
        elif "sub_bass" in roles_all and any("trap" in v for v in timbre_by_role.values()):
            tags.append("atmospheric R&B / trap")
            genres_out = ["rnb", "trap"]
        elif "electric_piano" in roles_all and "bass" in roles_all:
            tags.append("warm neo-soul / R&B")
            genres_out = ["rnb", "neo_soul"]
        elif "acoustic_piano" in roles_all and ("drums" not in roles_all):
            tags.append("cinematic solo piano")
            genres_out = ["ballad", "piano"]
        else:
            tags.append("modern studio pop / R&B")
            genres_out = ["pop", "rnb"]
        if bpm <= 82.0:
            tags.append("slow-burning ballad pocket")
        elif bpm <= 108.0:
            tags.append("mid-tempo laid-back groove")
        else:
            tags.append("uptempo driving groove")
        avg_rt60 = float(np.mean([float((fx_by_stem.get(k) or {}).get("rt60_s", 0.0) or 0.0) for k in fx_by_stem])) if fx_by_stem else 0.0
        if avg_rt60 >= 2.0:
            tags.append("lush wide concert-hall space")
        elif avg_rt60 >= 1.0:
            tags.append("warm studio room ambience")
        else:
            tags.append("tight dry studio pocket")
        return genres_out, rec_vibes, tags

    song_genres, song_vibe_tags, style_tags = _infer_genres_and_style()
    song_artist_id = str(recipe.get("artist_id") or "").strip()
    recipe_sections = list(recipe.get("sections") or [])

    # Cross-check manifest key mode (major vs minor) against actual refined MIDI pitch classes when confidence < 0.80
    # so MIDI-LLM never gets trained on a major-key text prompt paired with clearly minor-key MIDI chords!
    _key_conf = float(manifest.get("key_confidence") or 1.0)
    if _key_conf < 0.80 and ("major" in key_str.lower() or "minor" in key_str.lower()):
        _kparts = key_str.strip().split()
        _kroot_s = _kparts[0] if _kparts else ""
        _root_map = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}
        if _kroot_s in _root_map:
            _kr = _root_map[_kroot_s]
            _pc_tot = np.zeros(12, dtype=np.float64)
            for _nn in all_notes_flat:
                if not _nn["is_drum"]:
                    _pc_tot[int(_nn["pitch"]) % 12] += max(0.05, float(_nn["end"]) - float(_nn["start"]))
            _maj_3rd = float(_pc_tot[(_kr + 4) % 12])
            _min_3rd = float(_pc_tot[(_kr + 3) % 12])
            _maj_6th = float(_pc_tot[(_kr + 9) % 12])
            _min_6th = float(_pc_tot[(_kr + 8) % 12])
            if "major" in key_str.lower() and _min_3rd > _maj_3rd * 2.2 and _min_6th >= _maj_6th * 0.8:
                key_str = f"{_kroot_s} minor"
            elif "minor" in key_str.lower() and _maj_3rd > _min_3rd * 2.2 and _maj_6th >= _min_6th * 0.8:
                key_str = f"{_kroot_s} major"

    def _infer_section_label(
        t0: float, t1: float, song_dur: float, n_dr: int, n_bs: int, n_lv: int, n_bv: int, n_ky: int, idx: int
    ) -> str:
        # Match recipe-defined sections first when significant overlap exists
        best_ov = 0.0
        best_title = ""
        for sec in recipe_sections:
            ov = max(0.0, min(t1, float(sec.get("end_s", 0.0))) - max(t0, float(sec.get("start_s", 0.0))))
            if ov > best_ov:
                best_ov = ov
                best_title = str(sec.get("title") or sec.get("slug") or "")
        if best_ov >= 4.0 and best_title:
            tl = best_title.lower()
            if "intro" in tl:
                return "intro"
            if "outro" in tl:
                return "outro"
            if "chorus" in tl or "hook" in tl:
                return "chorus"
            if "bridge" in tl:
                return "bridge"
            if "verse" in tl:
                return "verse"
        if t0 < 2.0 and (n_dr < 8 or idx == 1):
            return "intro"
        if t1 >= song_dur - 12.0 and n_dr == 0:
            return "outro"
        if n_dr == 0 and (n_ky > 0 or n_bv > 0):
            return "bridge breakdown"
        if n_dr >= 60 and n_bs >= 16 and (n_lv + n_bv) >= 35:
            return "chorus"
        if n_dr >= 25:
            return "verse"
        return "transitional section"

    bar_s = 4.0 * (60.0 / max(40.0, bpm))
    chunk_bars = 8
    chunk_s = chunk_bars * bar_s
    ctx_s = 4 * bar_s
    song_max_t = max((float(n["end"]) for n in all_notes_flat), default=0.0)
    sft_records: list[dict[str, Any]] = []
    # Reference-free production summary for Stage-2 Recipe-Brain LoRA
    ref_free_production = {
        "bpm": round(bpm, 2),
        "key": key_str,
        "style_tags": style_tags,
        "anti_soupiness": recipe.get("anti_soupiness") or {},
        "stems": {
            sk_p: {
                "parametric_eq_bands": stem_analyses[sk_p].get("parametric_eq_bands", []),
                "avg_makeup_gain_db": stem_analyses[sk_p].get("avg_makeup_gain_db", 0.0),
                "crest_shave_db": stem_analyses[sk_p].get("crest_shave_db", 0.0),
                "final_stereo_side_pct": stem_analyses[sk_p].get("final_stereo_side_pct", 0.0),
                "fx_measured": fx_by_stem.get(sk_p, {}),
            }
            for sk_p in sorted(stem_analyses.keys())
        },
        "mastering_knobs": master_knobs,
    }
    sys_prompt_midillm = "You are a world-class composer. Please compose some music according to the following description: "
    ci = 0
    t_c = 0.0
    while t_c < song_max_t - bar_s:
        t_e = min(song_max_t + 0.5, t_c + chunk_s)
        w_inst = [n for n in all_notes_flat if (not n["is_vocal"]) and t_c <= n["start"] < t_e]
        w_all = [n for n in all_notes_flat if t_c <= n["start"] < t_e]
        # Include BOTH instrumental-rich chunks AND vocal-led intros/breakdowns (>= 12 total notes)!
        if len(w_inst) >= 12 or len(w_all) >= 12:
            ci += 1
            m_inst_p = ml_sec_dir / f"chunk_{ci:02d}_inst.mid"
            m_all_p = ml_sec_dir / f"chunk_{ci:02d}_with_vocal_melody.mid"
            n_i = _write_window_mid(w_inst, t_c, m_inst_p) if len(w_inst) > 0 else 0
            n_all = _write_window_mid(w_all, t_c, m_all_p)
            ctx_p = None
            ctx_vox_p = None
            if t_c >= ctx_s * 0.5:
                w_ctx = [n for n in all_notes_flat if (not n["is_vocal"]) and (t_c - ctx_s) <= n["start"] < t_c]
                w_ctx_all = [n for n in all_notes_flat if (t_c - ctx_s) <= n["start"] < t_c]
                if len(w_ctx) >= 4:
                    ctx_p = ml_sec_dir / f"chunk_{ci:02d}_prev4bar_ctx.mid"
                    _write_window_mid(w_ctx, max(0.0, t_c - ctx_s), ctx_p)
                if len(w_ctx_all) >= 4:
                    ctx_vox_p = ml_sec_dir / f"chunk_{ci:02d}_prev4bar_ctx_with_vocal.mid"
                    _write_window_mid(w_ctx_all, max(0.0, t_c - ctx_s), ctx_vox_p)

            active_roles = sorted({n["role"] for n in w_inst})
            active_roles_all = sorted({n["role"] for n in w_all})
            # Only describe instrumental timbres in prose if they contribute >= 3 notes in this 8-bar section
            # (prevents 1 stray pickup kick/bass hit at bar 8.9 from describing a sparse vocal intro as full trap drums!)
            role_cnts_i: dict[str, int] = {}
            for _ni in w_inst:
                role_cnts_i[_ni["role"]] = role_cnts_i.get(_ni["role"], 0) + 1
            inst_timbres = list(dict.fromkeys(
                n["timbre"] for n in w_inst if role_cnts_i.get(n["role"], 0) >= 3
            ))
            if not inst_timbres and w_inst:
                inst_timbres = list(dict.fromkeys(n["timbre"] for n in w_inst))
            n_dr = sum(1 for n in w_inst if n["is_drum"])
            n_bs = sum(1 for n in w_inst if n["role"] in ("sub_bass", "bass"))
            n_ky = sum(1 for n in w_inst if n["role"] in ("acoustic_piano", "electric_piano"))
            n_lv = sum(1 for n in w_all if n["is_lead_vocal"])
            n_bv = sum(1 for n in w_all if n["is_backing_vocal"])
            chords = _detect_chunk_chords(w_all, t_c, t_e, bar_s)
            sec_lbl = _infer_section_label(t_c, t_e, song_max_t, n_dr, n_bs, n_lv, n_bv, n_ky, ci)

            # Build rich, natural-language musical prompts for both instrumental-only and full vocal+inst SFT!
            art_s = "An" if style_tags[0][:1].lower() in "aeiou" else "A"
            cont_clause = (
                f" continuing seamlessly from the previous 4 bars in the exact same {bpm:.1f} BPM {key_str} pocket"
                if (ctx_p is not None or ctx_vox_p is not None)
                else f" establishing the {bpm:.1f} BPM {key_str} groove from the opening bar"
            )
            chord_clause = f" moving over {', '.join(chords)}" if chords else ""
            inst_list_s = ", ".join(inst_timbres) if inst_timbres else "sparse atmospheric instrumental accompaniment"
            if n_lv > 0 and n_bv > 0:
                vox_clause = ", topped by an expressive lead vocal melody layered with lush multi-part backing vocal harmonies"
                vox_pocket_hint = ", leaving warm midrange clarity for lead and backing vocals"
                vox_activity = "lead_and_backing"
            elif n_lv > 0:
                vox_clause = ", topped by an intimate lead vocal melody"
                vox_pocket_hint = ", leaving clean midrange space for a lead vocal"
                vox_activity = "lead_only"
            elif n_bv > 0:
                vox_clause = ", topped by ethereal multi-part backing vocal choir harmonies"
                vox_pocket_hint = ", supporting airy backing vocal swells"
                vox_activity = "backing_only"
            else:
                vox_clause = ", with no vocals (pure instrumental focus)"
                vox_pocket_hint = " as an expressive standalone instrumental passage"
                vox_activity = "instrumental_only"

            prompt_inst = (
                f"{art_s} {style_tags[0]} {sec_lbl} in {key_str} at {bpm:.1f} BPM (4/4 time, {style_tags[1]}),{cont_clause}. "
                f"Features {inst_list_s}{chord_clause}, shaped with {style_tags[2]} and human microtiming{vox_pocket_hint}."
            )
            prompt_with_vox = (
                f"{art_s} {style_tags[0]} {sec_lbl} in {key_str} at {bpm:.1f} BPM (4/4 time, {style_tags[1]}),{cont_clause}. "
                f"Features {inst_list_s}{chord_clause}{vox_clause}, shaped with {style_tags[2]} and expressive human phrasing."
            )
            gm_tracks_chunk = sorted({f"ch{n['ch']}_prog{n['prog']}_{n['role']}" for n in w_all})
            chunk_lyrics = [
                {
                    "stem_key": seg_l["stem_key"],
                    "vocal_role": seg_l["vocal_role"],
                    "start_s": seg_l["start_s"],
                    "end_s": seg_l["end_s"],
                    "text": seg_l["text"],
                }
                for seg_l in combined_lyrics_timeline
                if seg_l["end_s"] > t_c and seg_l["start_s"] < t_e
            ]

            sft_records.append({
                "song_slug": song_slug,
                "artist_id": song_artist_id,
                "genres": song_genres,
                "vibe_tags": song_vibe_tags,
                "chunk_idx": ci,
                "section_label": sec_lbl,
                "start_s": round(t_c, 2),
                "end_s": round(t_e, 2),
                "bpm": round(bpm, 2),
                "key": key_str,
                "style_tags": style_tags,
                "detected_chords": chords,
                "vocal_activity": vox_activity,
                "chunk_lyrics": chunk_lyrics,
                "system_prompt": sys_prompt_midillm,
                "prompt": prompt_inst if n_i >= 12 else prompt_with_vox,
                "prompt_instrumental": prompt_inst,
                "prompt_with_vocal_melody": prompt_with_vox,
                "midi_instrumental": (str(m_inst_p.relative_to(bundle_dir)).replace("\\", "/") if n_i > 0 else None),
                "midi_with_vocal_melody": str(m_all_p.relative_to(bundle_dir)).replace("\\", "/"),
                "prev_4bar_context_midi": (str(ctx_p.relative_to(bundle_dir)).replace("\\", "/") if ctx_p else None),
                "prev_4bar_context_with_vocal_midi": (str(ctx_vox_p.relative_to(bundle_dir)).replace("\\", "/") if ctx_vox_p else None),
                "vocal_expression_files": vox_exp_rel_map,
                "vocal_pitch_expr_datasets": vox_pitch_expr_datasets,
                "song_lyrics_combined_json": song_lyrics_combined_rel,
                "mert_style_embedding_json": mert_style_rel,
                "n_notes_inst": n_i,
                "n_notes_all": n_all,
                "n_notes_lead_vocal": n_lv,
                "n_notes_backing_vocal": n_bv,
                "active_roles": active_roles,
                "active_roles_all": active_roles_all,
                "gm_tracks": gm_tracks_chunk,
                "reference_free_production_target": ref_free_production,
            })
        t_c += chunk_s

    sft_jsonl = ml_dir / "midi_llm_sft_records.jsonl"
    sft_jsonl.write_text("\n".join(json.dumps(r) for r in sft_records) + ("\n" if sft_records else ""), encoding="utf-8")

    # 5b. Universal Arbitrary-Instrument Compositional SFT Pack (`midi_llm_compositional_sft.jsonl`):
    #     Enables strictly steerable generation of ANY single instrument X in isolation (`solo_instrument`),
    #     granular drum-element isolation (`sub_drum_element`), ANY arbitrary instrument combination (`instrument_combination`),
    #     and ANY conditional stem-overdub (`conditional_overdub`: given context tracks C -> generate ONLY target T)!
    import random as _rand_comp
    import re as _re_comp

    comp_dir = ml_sec_dir / "compositional"
    comp_dir.mkdir(parents=True, exist_ok=True)
    for _old_cm in comp_dir.glob("*.mid"):
        try:
            _old_cm.unlink()
        except Exception:
            pass

    def _safe_slug(s_in: str) -> str:
        return _re_comp.sub(r"[^a-z0-9_]+", "_", s_in.lower()).strip("_")[:48] or "track"

    comp_records: list[dict[str, Any]] = []
    comp_counts: dict[str, int] = {
        "solo_instrument": 0,
        "sub_drum_element": 0,
        "instrument_combination": 0,
        "conditional_overdub": 0,
    }
    _SUB_DRUM_SPECS = [
        ("kick_and_snare_backbeat", "kick and snare backbeat", {35, 36, 37, 38, 39, 40}),
        ("kick_only", "kick drum pattern", {35, 36}),
        ("snare_only", "snare backbeat pattern", {37, 38, 39, 40}),
        ("hihat_groove_only", "hi-hat rhythmic groove", {42, 44, 46}),
    ]

    for rec_sft in sft_records:
        ci_c = int(rec_sft["chunk_idx"])
        t_c0 = float(rec_sft["start_s"])
        t_c1 = float(rec_sft["end_s"])
        sec_c = str(rec_sft["section_label"])
        chords_c = list(rec_sft.get("detected_chords") or [])
        c_lyr = list(rec_sft.get("chunk_lyrics") or [])
        w_chunk = [n for n in all_notes_flat if t_c0 <= n["start"] < t_c1]
        if not w_chunk:
            continue

        # Partition chunk notes by exact individual separated stem (`stem_id`) so every instrument is 100% isolated!
        by_stem: dict[str, list[dict[str, Any]]] = {}
        for _nn in w_chunk:
            sid = str(_nn.get("stem_id") or _nn["role"])
            by_stem.setdefault(sid, []).append(_nn)

        active_stems: list[dict[str, Any]] = []
        for sid, nlist_s in sorted(by_stem.items()):
            is_dr_s = bool(nlist_s[0]["is_drum"])
            min_n_req = 8 if is_dr_s else 5
            if len(nlist_s) < min_n_req:
                continue
            active_stems.append({
                "stem_id": sid,
                "slug": _safe_slug(sid),
                "role": str(nlist_s[0]["role"]),
                "timbre": str(nlist_s[0]["timbre"]),
                "label": str(nlist_s[0].get("track_label") or sid),
                "is_drum": is_dr_s,
                "is_vocal": bool(nlist_s[0]["is_vocal"]),
                "notes": nlist_s,
            })
        if not active_stems:
            continue

        all_roles_in_chunk = sorted({s["role"] for s in active_stems})
        art_c = "An" if style_tags[0][:1].lower() in "aeiou" else "A"
        chord_cl = f" moving over {', '.join(chords_c)}" if chords_c else ""
        base_meta_c = {
            "song_slug": song_slug,
            "artist_id": song_artist_id,
            "genres": song_genres,
            "vibe_tags": song_vibe_tags,
            "chunk_idx": ci_c,
            "section_label": sec_c,
            "start_s": round(t_c0, 2),
            "end_s": round(t_c1, 2),
            "bpm": round(bpm, 2),
            "key": key_str,
            "style_tags": style_tags,
            "detected_chords": chords_c,
            "system_prompt": sys_prompt_midillm,
        }

        # (A) Universal X_only Solo-Instrument isolation for EVERY active instrument X in this chunk!
        solo_mid_by_sid: dict[str, str] = {}
        for st_info in active_stems:
            sid = st_info["stem_id"]
            role_s = st_info["role"]
            timbre_s = st_info["timbre"]
            solo_p = comp_dir / f"chunk_{ci_c:02d}_solo_{st_info['slug']}.mid"
            n_w = _write_window_mid(st_info["notes"], t_c0, solo_p)
            if n_w <= 0:
                continue
            solo_rel = str(solo_p.relative_to(bundle_dir)).replace("\\", "/")
            solo_mid_by_sid[sid] = solo_rel
            excl_roles = sorted(r for r in all_roles_in_chunk if r != role_s)
            excl_txt = (
                f"no {', no '.join(excl_roles)}" if excl_roles else "zero other instruments"
            )
            if st_info["is_drum"]:
                pr_solo = (
                    f"{art_c} {style_tags[0]} {timbre_s} beat ONLY ({excl_txt}) at {bpm:.1f} BPM "
                    f"(4/4 time, {style_tags[1]}). Output strictly the solo drum kit track in isolation with human microtiming."
                )
            else:
                pr_solo = (
                    f"{art_c} {style_tags[0]} solo {timbre_s} ({role_s}) ONLY ({excl_txt}) "
                    f"in {key_str} at {bpm:.1f} BPM (4/4 time, {style_tags[1]}){chord_cl}. "
                    f"Play strictly this single {role_s} instrument in isolation."
                )
            comp_records.append({
                **base_meta_c,
                "task_type": "solo_instrument",
                "requested_stems": [sid],
                "requested_roles": [role_s],
                "context_stems": [],
                "context_roles": [],
                "excluded_roles": excl_roles,
                "chunk_lyrics": [x for x in c_lyr if x["stem_key"] in sid or role_s in x["vocal_role"]] if st_info["is_vocal"] else [],
                "prompt": pr_solo,
                "context_midi": None,
                "target_midi": solo_rel,
                "n_notes_target": n_w,
            })
            comp_counts["solo_instrument"] += 1

            # (B) Granular Sub-Drum Element isolation (kick+snare backbeat, kick only, snare only, hi-hat only)
            if st_info["is_drum"]:
                for sd_slug, sd_desc, sd_pitches in _SUB_DRUM_SPECS:
                    sd_notes = [nn for nn in st_info["notes"] if int(nn["pitch"]) in sd_pitches]
                    if len(sd_notes) < 6 or len(sd_notes) == len(st_info["notes"]):
                        continue
                    sd_p = comp_dir / f"chunk_{ci_c:02d}_subdrum_{sd_slug}.mid"
                    n_sd = _write_window_mid(sd_notes, t_c0, sd_p)
                    if n_sd <= 0:
                        continue
                    sd_rel = str(sd_p.relative_to(bundle_dir)).replace("\\", "/")
                    pr_sd = (
                        f"{art_c} {style_tags[0]} {sd_desc} ONLY (strictly {sd_desc}, no other drums, no bass, no instruments) "
                        f"at {bpm:.1f} BPM (4/4 time, {style_tags[1]})."
                    )
                    comp_records.append({
                        **base_meta_c,
                        "task_type": "sub_drum_element",
                        "requested_stems": [f"{sid}:{sd_slug}"],
                        "requested_roles": [sd_slug],
                        "context_stems": [],
                        "context_roles": [],
                        "excluded_roles": sorted(r for r in all_roles_in_chunk if r != "drums") + ["other_drum_pieces"],
                        "chunk_lyrics": [],
                        "prompt": pr_sd,
                        "context_midi": None,
                        "target_midi": sd_rel,
                        "n_notes_target": n_sd,
                    })
                    comp_counts["sub_drum_element"] += 1

        # (C) Arbitrary Instrument Combinations (`2 <= |S| < |active_stems|`)
        if len(active_stems) >= 3:
            rng_c = _rand_comp.Random(f"{song_slug}:{ci_c}:combo")
            cand_combos: list[tuple[str, list[dict[str, Any]]]] = []
            seen_combo_keys: set[tuple[str, ...]] = set()

            def _add_combo(tag_c: str, subset_s: list[dict[str, Any]]) -> None:
                if not (2 <= len(subset_s) < len(active_stems)):
                    return
                ckey = tuple(sorted(s["stem_id"] for s in subset_s))
                if ckey in seen_combo_keys:
                    return
                seen_combo_keys.add(ckey)
                cand_combos.append((tag_c, subset_s))

            dr_list = [s for s in active_stems if s["is_drum"]]
            bs_list = [s for s in active_stems if s["role"] in ("bass", "sub_bass")]
            ky_list = [s for s in active_stems if s["role"] in ("electric_piano", "acoustic_piano", "synth_pad")]
            nodr_list = [s for s in active_stems if (not s["is_drum"]) and (not s["is_vocal"])]
            vox_list = [s for s in active_stems if s["is_vocal"]]
            if dr_list and bs_list:
                _add_combo("rhythm_section", dr_list + bs_list)
            if dr_list and ky_list:
                _add_combo("drums_and_keys", dr_list + ky_list[:1])
            if nodr_list:
                _add_combo("harmonic_bed_no_drums", nodr_list)
            if len(vox_list) >= 2:
                _add_combo("vocals_only", vox_list)
            # Sample arbitrary 2-track and 3-track combinations across ALL separated instruments in this chunk!
            for _sample_i in range(8):
                if len(cand_combos) >= 6:
                    break
                k_sz = rng_c.choice([2, 3]) if len(active_stems) >= 4 else 2
                picked = rng_c.sample(active_stems, k=k_sz)
                _add_combo(f"subset_{len(cand_combos)+1}", picked)

            for idx_cb, (cb_tag, cb_stems) in enumerate(cand_combos, 1):
                cb_notes = [nn for s in cb_stems for nn in s["notes"]]
                cb_p = comp_dir / f"chunk_{ci_c:02d}_combo_{idx_cb:02d}_{cb_tag}.mid"
                n_cb = _write_window_mid(cb_notes, t_c0, cb_p)
                if n_cb <= 0:
                    continue
                cb_rel = str(cb_p.relative_to(bundle_dir)).replace("\\", "/")
                req_sids = [s["stem_id"] for s in cb_stems]
                req_roles = sorted({s["role"] for s in cb_stems})
                excl_roles = sorted(r for r in all_roles_in_chunk if r not in req_roles)
                req_desc = " + ".join(f"{s['timbre']} ({s['role']})" for s in cb_stems)
                excl_s = f" ONLY (exclude {', '.join(excl_roles)})" if excl_roles else " ONLY"
                pr_cb = (
                    f"{art_c} {style_tags[0]} {sec_c} featuring {req_desc}{excl_s} "
                    f"in {key_str} at {bpm:.1f} BPM (4/4 time, {style_tags[1]}){chord_cl}."
                )
                comp_records.append({
                    **base_meta_c,
                    "task_type": "instrument_combination",
                    "requested_stems": req_sids,
                    "requested_roles": req_roles,
                    "context_stems": [],
                    "context_roles": [],
                    "excluded_roles": excl_roles,
                    "chunk_lyrics": c_lyr if any(s["is_vocal"] for s in cb_stems) else [],
                    "prompt": pr_cb,
                    "context_midi": None,
                    "target_midi": cb_rel,
                    "n_notes_target": n_cb,
                })
                comp_counts["instrument_combination"] += 1

        # (D) Arbitrary Conditional Stem-Overdub / Infill (`given context C -> generate ONLY target T`)
        if len(active_stems) >= 2:
            # 1) Leave-one-out overdub for EVERY active instrument T in this chunk!
            for tgt in active_stems:
                t_sid = tgt["stem_id"]
                if t_sid not in solo_mid_by_sid:
                    continue
                ctx_stems = [s for s in active_stems if s["stem_id"] != t_sid]
                ctx_notes_o = [nn for s in ctx_stems for nn in s["notes"]]
                ctx_o_p = comp_dir / f"chunk_{ci_c:02d}_ctx_without_{tgt['slug']}.mid"
                n_co = _write_window_mid(ctx_notes_o, t_c0, ctx_o_p)
                if n_co <= 0:
                    continue
                ctx_o_rel = str(ctx_o_p.relative_to(bundle_dir)).replace("\\", "/")
                ctx_roles_o = sorted({s["role"] for s in ctx_stems})
                ctx_desc_o = ", ".join(dict.fromkeys(s["role"] for s in ctx_stems))
                pr_ov = (
                    f"Conditional overdub: given the provided {ctx_desc_o} context tracks in {key_str} at {bpm:.1f} BPM "
                    f"({style_tags[0]}{chord_cl}), compose and output ONLY a locked {tgt['timbre']} ({tgt['role']}) track on top. "
                    f"Do not regenerate or alter the context tracks."
                )
                comp_records.append({
                    **base_meta_c,
                    "task_type": "conditional_overdub",
                    "overdub_mode": "leave_one_out",
                    "requested_stems": [t_sid],
                    "requested_roles": [tgt["role"]],
                    "context_stems": [s["stem_id"] for s in ctx_stems],
                    "context_roles": ctx_roles_o,
                    "excluded_roles": ctx_roles_o,
                    "chunk_lyrics": [x for x in c_lyr if x["stem_key"] in t_sid or tgt["role"] in x["vocal_role"]] if tgt["is_vocal"] else [],
                    "prompt": pr_ov,
                    "context_midi": ctx_o_rel,
                    "target_midi": solo_mid_by_sid[t_sid],
                    "n_notes_context": n_co,
                    "n_notes_target": len(tgt["notes"]),
                })
                comp_counts["conditional_overdub"] += 1

            # 2) Progressive single-seed overdub (`given drums ONLY -> add X`, `given keys ONLY -> add drums`)!
            dr_only_s = [s for s in active_stems if s["is_drum"] and s["stem_id"] in solo_mid_by_sid]
            non_dr_s = [s for s in active_stems if (not s["is_drum"]) and s["stem_id"] in solo_mid_by_sid]
            if dr_only_s and non_dr_s:
                dr0 = dr_only_s[0]
                rng_o = _rand_comp.Random(f"{song_slug}:{ci_c}:ov")
                # Pick up to 2 non-drum targets to overdub directly onto drums-only context!
                for tgt_d in rng_o.sample(non_dr_s, k=min(2, len(non_dr_s))):
                    pr_ov_d = (
                        f"Conditional overdub: given ONLY the provided {dr0['timbre']} drum beat at {bpm:.1f} BPM "
                        f"({style_tags[0]}), compose and output ONLY a locked {tgt_d['timbre']} ({tgt_d['role']}) part "
                        f"in {key_str}{chord_cl}. Do not emit drums or any other instruments."
                    )
                    comp_records.append({
                        **base_meta_c,
                        "task_type": "conditional_overdub",
                        "overdub_mode": "from_drums_seed",
                        "requested_stems": [tgt_d["stem_id"]],
                        "requested_roles": [tgt_d["role"]],
                        "context_stems": [dr0["stem_id"]],
                        "context_roles": ["drums"],
                        "excluded_roles": sorted(r for r in all_roles_in_chunk if r != tgt_d["role"]),
                        "chunk_lyrics": [],
                        "prompt": pr_ov_d,
                        "context_midi": solo_mid_by_sid[dr0["stem_id"]],
                        "target_midi": solo_mid_by_sid[tgt_d["stem_id"]],
                        "n_notes_context": len(dr0["notes"]),
                        "n_notes_target": len(tgt_d["notes"]),
                    })
                    comp_counts["conditional_overdub"] += 1

    comp_jsonl = ml_dir / "midi_llm_compositional_sft.jsonl"
    comp_jsonl.write_text("\n".join(json.dumps(r) for r in comp_records) + ("\n" if comp_records else ""), encoding="utf-8")

    (bundle_dir / "study_bundle_summary.json").write_text(
        json.dumps(
            {
                "song_slug": song_slug,
                "artist_id": song_artist_id,
                "genres": song_genres,
                "vibe_tags": song_vibe_tags,
                "bpm": bpm,
                "key": key_str,
                "stems_exported": sorted(stem_analyses.keys()),
                "midi_llm_sft_chunks": len(sft_records),
                "midi_llm_compositional_sft_records": len(comp_records),
                "midi_llm_compositional_breakdown": comp_counts,
                "midi_llm_combined_gm": str(comb_gm_path),
                "midi_llm_sft_jsonl": str(sft_jsonl),
                "midi_llm_compositional_sft_jsonl": str(comp_jsonl),
                "mert_style_embedding_json": mert_style_rel,
                "vocal_expression_files": vox_exp_rel_map,
                "vocal_pitch_expr_datasets": vox_pitch_expr_datasets,
                "song_lyrics_combined_json": song_lyrics_combined_rel,
                "stem_analyses": {
                    k: {kk: vv for kk, vv in v.items() if kk != "volume_automation"}
                    for k, v in stem_analyses.items()
                },
                "mastering_knobs": master_knobs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"  [StudyBundle] Exported complete hand-reproducible DAW study bundle + "
        f"{len(sft_records)} full SFT chunks + {len(comp_records)} compositional SFT records "
        f"(solo={comp_counts['solo_instrument']}, subdrum={comp_counts['sub_drum_element']}, "
        f"combo={comp_counts['instrument_combination']}, overdub={comp_counts['conditional_overdub']}) -> {bundle_dir}",
        flush=True,
    )
    return bundle_dir
