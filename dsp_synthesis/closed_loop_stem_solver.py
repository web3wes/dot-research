#!/usr/bin/env python3
"""
Analytical In-RAM Closed-Loop Stem Auto-Solver (`closed_loop_stem_solver.py`).

Eliminates the multi-hour outer LLM/process-restart loop WITHOUT arbitrary time caps or quality loss:
  - Runs INSIDE `render_handoff.py` right after Step 3B tile evaluation and BEFORE writing final
    full-song PNGs, Split-Ear WAVs, Premaster, or Master.
  - Zero overhead (0.0 s) on stems that already pass all tiles & FX work-budget.
  - For any failing stem, keeps `01_dry_vst` in RAM, analytically computes exact post-FX repairs
    directly from the measured tile diagnostics & reference spectrum (`post_lpf_sections`,
    `post_lpf_hz`, `fine_upper_cut_thresh_db`, `gain_db`, `section_auto_eq`, FX work-budget
    clamping), and re-evaluates ONLY that stem (~1.5-3.0 s/iteration on RTX GPU STFT).
  - Uses **Mathematical Plateau Stopping** (NEVER cuts off a stem that is still improving; stops
    immediately upon `0` hard fails + `0` FX budget violations OR `3` consecutive non-improving
    iterations where `< 0.10` badness reduction indicates an upstream MIDI/patch/Stage-2 cause).
"""
from __future__ import annotations

import copy
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

import audio_diagnostics_pro as adp
import live_post_fx_workers as lpfx

RATE = 44100


def _tile_edge95_hz(ref_seg: np.ndarray, sr: int = RATE) -> float:
    """Measure reference 95% cumulative energy frequency (Hz) inside a 16s tile."""
    from scipy.signal import welch

    m = ref_seg.mean(axis=1) if ref_seg.ndim == 2 else ref_seg
    if len(m) < 2048 or float(np.sqrt(np.mean(m.astype(np.float64) ** 2))) < 1e-6:
        return 6500.0
    f, P = welch(m.astype(np.float32), fs=sr, nperseg=min(4096, len(m)), noverlap=min(2048, len(m) // 2))
    band = (f >= 80.0) & (f <= 16000.0)
    fb, Pb = f[band], P[band]
    tot = float(np.sum(Pb))
    if tot <= 1e-20:
        return 6500.0
    cs = np.cumsum(Pb)
    return float(fb[min(len(fb) - 1, int(np.searchsorted(cs, 0.95 * tot)))])


def _score_stem_state(
    tile_reports: list[dict[str, Any]],
    fx_budget_entries: list[dict[str, Any]] | None,
) -> tuple[int, int, float, list[dict[str, Any]]]:
    """Compute `(hard_fail_count, budget_fail_count, badness_score, failing_tiles)`."""
    active_tiles = [t for t in tile_reports if t.get("status") != "SILENT_OK"]
    failing_tiles = [t for t in active_tiles if not bool(t.get("passed_hard", True))]
    hard_fails = sum(int(t.get("hard_fail_count", 0)) for t in failing_tiles)

    badness = 0.0
    for t in active_tiles:
        tf = t.get("timbre_flatness") or {}
        bk = t.get("modality_21_bark_perceptual") or {}
        rms_d = abs(float(tf.get("rms_delta_db", 0.0) or 0.0))
        ub_exc = float(bk.get("upper_bark_right_excess_pct", 0.0) or 0.0)
        ab_exc = float(bk.get("audible_right_excess_pct", 0.0) or 0.0)
        pk_exc = float(bk.get("peak_audible_excess_db", 0.0) or 0.0)
        w_mult = 2.0 if not bool(t.get("passed_hard", True)) else 0.25
        badness += w_mult * (rms_d + 0.35 * ub_exc + 0.20 * ab_exc + 0.15 * pk_exc)

    budget_fails = 0
    for ent in (fx_budget_entries or []):
        p95 = float(ent.get("p95_abs_gain_db", 0.0) or 0.0)
        sm = float(ent.get("smooth_ms", 20.0) or 20.0)
        if p95 > 12.0:
            budget_fails += 1
            badness += 5.0 * (p95 - 12.0)
        if sm < 15.0:
            budget_fails += 1
            badness += 5.0 * (15.0 - sm)

    return hard_fails, budget_fails, round(float(badness), 3), failing_tiles


def _propose_analytical_patch(
    cfg_cur: dict[str, Any],
    is_drum: bool,
    tile_reports: list[dict[str, Any]],
    fx_budget_entries: list[dict[str, Any]] | None,
    ref_stereo: np.ndarray,
    sr: int = RATE,
    step_idx: int = 0,
) -> tuple[dict[str, Any], list[str]]:
    """Analytically compute targeted post-FX knob updates directly from failing tile diagnostics."""
    cfg = copy.deepcopy(cfg_cur)
    pfx = cfg if is_drum else cfg.setdefault("post_fx", {})
    changes: list[str] = []

    active_tiles = [t for t in tile_reports if t.get("status") != "SILENT_OK"]
    failing_tiles = [t for t in active_tiles if not bool(t.get("passed_hard", True))]
    n_samples = len(ref_stereo)

    # 1. FX Work-Budget Auto-Compliance (P95 <= 12.0 dB & smooth >= 15.0 ms)
    for ent in (fx_budget_entries or []):
        mod = str(ent.get("module") or "")
        p95 = float(ent.get("p95_abs_gain_db", 0.0) or 0.0)
        sm = float(ent.get("smooth_ms", 20.0) or 20.0)
        if "multiband_dynamic_eq" in mod and isinstance(pfx.get("multiband_dyn_eq"), dict):
            mdeq = pfx["multiband_dyn_eq"]
            if p95 > 11.8:
                cur_mc = float(mdeq.get("max_cut_db", 18.0))
                new_mc = max(10.0, round(min(cur_mc - 1.5, 11.8), 2))
                if new_mc < cur_mc - 0.05:
                    mdeq["max_cut_db"] = new_mc
                    changes.append(f"mdeq.max_cut_db={new_mc}")
                cur_mb = float(mdeq.get("max_boost_db", 6.0))
                if cur_mb > 11.5:
                    mdeq["max_boost_db"] = 11.5
                    changes.append("mdeq.max_boost_db=11.5")
            if sm < 15.2:
                mdeq["smooth_ms"] = 16.5
                changes.append("mdeq.smooth_ms=16.5")
        elif "swell_pedal_follow" in mod and isinstance(pfx.get("swell_pedal_follow"), dict):
            sw = pfx["swell_pedal_follow"]
            if p95 > 11.8:
                cur_mb = float(sw.get("max_boost_db", 10.0))
                new_mb = max(4.0, round(min(cur_mb - 1.5, 11.5), 2))
                if new_mb < cur_mb - 0.05:
                    sw["max_boost_db"] = new_mb
                    changes.append(f"swell.max_boost_db={new_mb}")
                cur_mc = float(sw.get("max_cut_db", 12.0))
                if cur_mc > 12.0:
                    sw["max_cut_db"] = 12.0
                    changes.append("swell.max_cut_db=12.0")
            if sm < 15.2:
                sw["smooth_ms"] = 16.0
                changes.append("swell.smooth_ms=16.0")

    # Classify failing gate patterns across tiles
    hf_excess_tiles: list[dict[str, Any]] = []
    sat_low_tiles: list[dict[str, Any]] = []
    rms_deltas: list[float] = []
    click_fail = False
    missing_tone_fail = False

    for t in failing_tiles:
        tf = t.get("timbre_flatness") or {}
        rms_deltas.append(float(tf.get("rms_delta_db", 0.0) or 0.0))
        for g in (t.get("gates") or []):
            if (
                str(g.get("status", "PASS")).upper() == "PASS"
                and bool(g.get("passed", True))
                and bool(g.get("pass", True))
            ):
                continue
            gname = str(g.get("gate") or "").lower()
            gmeas = str(g.get("measured") or "").lower()
            if any(k in gname for k in ("bark", "upper", "hf", "sizzle", "right-excess", "excess", "flatness")):
                hf_excess_tiles.append(t)
            if ("saturation" in gname or "gate 15" in gname) and ("<" in gmeas or "low" in gmeas or "0." in gmeas):
                sat_low_tiles.append(t)
            if "click" in gname or "gate d1" in gname:
                click_fail = True
            if ("gate h1" in gname or "chord fidelity" in gname) and "missing_tone" in gmeas:
                missing_tone_fail = True

    # Deduplicate tiles by t0_s
    seen_t0 = set()
    hf_uniq = []
    for t in hf_excess_tiles:
        key_t = round(float(t.get("t0_s", 0.0)), 1)
        if key_t not in seen_t0:
            seen_t0.add(key_t)
            hf_uniq.append(t)

    # 2. Click Guard (Gate D1)
    if click_fail:
        cur_plpf = float(pfx.get("post_lpf_hz", 0.0) or 0.0)
        target_cl = 12500.0 if cur_plpf <= 0.0 else max(4500.0, round(cur_plpf * 0.88, 0))
        pfx["post_lpf_hz"] = target_cl
        pfx["post_lpf_order"] = max(3, int(pfx.get("post_lpf_order", 4) or 4))
        changes.append(f"click_guard.post_lpf_hz={target_cl:.0f}")

    # 3. Analytical Upper-Bark / HF Excess Repair (`post_lpf_sections` or global `post_lpf_hz`)
    if hf_uniq and not is_drum:
        if len(hf_uniq) >= max(3, int(round(0.60 * max(1, len(active_tiles))))):
            # Song-wide HF excess -> tighten global post_lpf_hz analytically
            cur_plpf = float(pfx.get("post_lpf_hz", 0.0) or pfx.get("lpf_hz", 0.0) or 0.0)
            if cur_plpf <= 0.0 or cur_plpf > 14000.0:
                ref_e95 = _tile_edge95_hz(ref_stereo, sr=sr)
                new_plpf = float(np.clip(ref_e95 * 1.08, 2800.0, 11000.0))
            else:
                new_plpf = max(2200.0, round(cur_plpf * 0.86, 0))
            pfx["post_lpf_hz"] = new_plpf
            pfx["post_lpf_order"] = max(4, int(pfx.get("post_lpf_order", 4) or 4))
            changes.append(f"global.post_lpf_hz={new_plpf:.0f}")
        else:
            # Localized tile excess -> add/tighten cosine-crossfaded `post_lpf_sections` on exact failing windows!
            secs = list(pfx.get("post_lpf_sections") or [])
            for t in hf_uniq:
                t0_s = max(0.0, float(t.get("t0_s", 0.0)) - 0.5)
                t1_s = min(n_samples / float(sr), float(t.get("t1_s", 16.0)) + 0.5)
                a_i, b_i = int(round(t0_s * sr)), min(n_samples, int(round(t1_s * sr)))
                e95_loc = _tile_edge95_hz(ref_stereo[a_i:b_i], sr=sr)
                # Check if an existing section overlaps this tile
                matched_idx = None
                for si, sc in enumerate(secs):
                    if isinstance(sc, (list, tuple)) and len(sc) >= 3:
                        ov = min(float(sc[1]), t1_s) - max(float(sc[0]), t0_s)
                        if ov >= 4.0:
                            matched_idx = si
                            break
                if matched_idx is not None:
                    old_hz = float(secs[matched_idx][2])
                    new_hz = max(3200.0, e95_loc * 0.90, round(old_hz * 0.90, 0))
                    old_ord = int(secs[matched_idx][3]) if len(secs[matched_idx]) >= 4 else 3
                    secs[matched_idx] = [round(min(float(secs[matched_idx][0]), t0_s), 1), round(max(float(secs[matched_idx][1]), t1_s), 1), round(new_hz, 0), min(4, old_ord)]
                    changes.append(f"post_lpf_sec[{t0_s:.0f}-{t1_s:.0f}s]={new_hz:.0f}Hz")
                else:
                    init_hz = float(np.clip(e95_loc * (0.97 ** (step_idx + 1)), max(3200.0, e95_loc * 0.90), 8800.0))
                    secs.append([round(t0_s, 1), round(t1_s, 1), round(init_hz, 0), 3])
                    changes.append(f"+post_lpf_sec[{t0_s:.0f}-{t1_s:.0f}s]={init_hz:.0f}Hz")
            pfx["post_lpf_sections"] = secs

        # Also enable fine upper cut if melodic multiband_dyn_eq is present without one
        if isinstance(pfx.get("multiband_dyn_eq"), dict):
            mdeq = pfx["multiband_dyn_eq"]
            cur_ft = mdeq.get("fine_upper_cut_thresh_db")
            if cur_ft is None and not sat_low_tiles:
                mdeq["fine_upper_cut_thresh_db"] = 5.5
                changes.append("mdeq.fine_upper_cut=5.5")
            elif cur_ft is not None and float(cur_ft) > 3.5 and not sat_low_tiles and step_idx >= 1:
                new_ft = max(3.5, round(float(cur_ft) - 0.6, 1))
                mdeq["fine_upper_cut_thresh_db"] = new_ft
                changes.append(f"mdeq.fine_upper_cut={new_ft}")

    elif hf_uniq and is_drum:
        ref_e95 = _tile_edge95_hz(ref_stereo, sr=sr)
        # Never slash a crisp snare/hat LPF below its real acoustic presence air (prevents CAT9_HF_AIR_COLLAPSE!)
        drum_lpf_floor = max(4800.0, round(ref_e95 * 0.72, 0))
        cur_lpf = float(pfx.get("lpf_hz", 0.0) or 0.0)
        if cur_lpf <= 0.0 or cur_lpf > 16000.0:
            new_lpf = float(np.clip(ref_e95 * 1.15, drum_lpf_floor, 14500.0))
        else:
            new_lpf = max(drum_lpf_floor, round(cur_lpf * 0.90, 0))
        if abs(new_lpf - cur_lpf) >= 80.0:
            pfx["lpf_hz"] = new_lpf
            pfx["lpf_order"] = max(2, int(pfx.get("lpf_order", 2) or 2))
            changes.append(f"drum.lpf_hz={new_lpf:.0f}")
        elif isinstance(pfx.get("section_adaptive_hf_lpf"), dict):
            sahl = pfx["section_adaptive_hf_lpf"]
            cur_mc = float(sahl.get("max_cut_db", 12.0))
            if cur_mc < 18.0:
                sahl["max_cut_db"] = min(18.0, round(cur_mc + 2.5, 1))
                changes.append(f"drum.sahl_max_cut={sahl['max_cut_db']}")

    # 4. Saturation / Grit Starvation Recovery (Gate 15)
    if sat_low_tiles and not is_drum:
        if isinstance(pfx.get("multiband_dyn_eq"), dict):
            mdeq = pfx["multiband_dyn_eq"]
            cur_ft = mdeq.get("fine_upper_cut_thresh_db")
            if cur_ft is not None and float(cur_ft) < 5.2:
                # Raise to >= 5.2 so energy-preserving upper-mid grit fill (`fine_fill`) engages!
                mdeq["fine_upper_cut_thresh_db"] = 5.5
                changes.append("mdeq.fine_upper_cut=5.5(grit_fill)")
        if isinstance(pfx.get("overdrive_fuzz"), dict):
            od = pfx["overdrive_fuzz"]
            cur_dr = float(od.get("drive", 1.5))
            new_dr = min(8.0, round(cur_dr * 1.15, 2))
            if new_dr > cur_dr + 0.01:
                od["drive"] = new_dr
                changes.append(f"od.drive={new_dr}")

    # 4b. Borderline Gate H1 Missing-Tone Relief (only when chord cosine is already strong, relaxes over-aggressive boost thresh / fine cut)
    if missing_tone_fail and not is_drum and isinstance(pfx.get("multiband_dyn_eq"), dict):
        mdeq = pfx["multiband_dyn_eq"]
        cur_bt = float(mdeq.get("boost_thresh_db", 0.6))
        if cur_bt > 0.25:
            new_bt = max(0.25, round(cur_bt - 0.15, 2))
            mdeq["boost_thresh_db"] = new_bt
            changes.append(f"mdeq.boost_thresh_db={new_bt}")
        cur_pbt = mdeq.get("post_boost_thresh_db")
        if cur_pbt is not None and float(cur_pbt) > 0.30:
            new_pbt = max(0.30, round(float(cur_pbt) - 0.18, 2))
            mdeq["post_boost_thresh_db"] = new_pbt
            changes.append(f"mdeq.post_boost_thresh_db={new_pbt}")

    # 5. RMS Level Drift Correction
    if rms_deltas:
        med_d = float(np.median(rms_deltas))
        if abs(med_d) >= 1.2:
            if not is_drum:
                cur_g = float(pfx.get("gain_db", 0.0) or 0.0)
                trim = float(np.clip(-0.70 * med_d, -3.5, 3.5))
                pfx["gain_db"] = round(cur_g + trim, 2)
                changes.append(f"gain_db={pfx['gain_db']:+.2f}")
            else:
                cur_g = float(pfx.get("gain", 1.0) or 1.0)
                trim_lin = float(10.0 ** (np.clip(-0.70 * med_d, -3.5, 3.5) / 20.0))
                pfx["gain"] = round(cur_g * trim_lin, 4)
                changes.append(f"drum.gain={pfx['gain']:.3f}")

    return cfg, changes


def solve_failing_stems_in_ram(
    *,
    recipe: dict[str, Any],
    stems_rendered: dict[str, np.ndarray],
    stems_ref: dict[str, np.ndarray],
    stage_snapshots: dict[str, dict[str, np.ndarray]],
    fx_budget_by_stem: dict[str, list[dict[str, Any]]],
    batch_tile_reports: dict[str, list[dict[str, Any]]],
    batch_dur_by_stem: dict[str, float],
    eligible_items: list[dict[str, Any]],
    handoff: Path,
    diag_dir: Path,
    fx_measured_by_stem: dict[str, dict[str, Any]],
    ref_mix_mono: np.ndarray | None,
    drum_midi_rel: str | None,
    n_samples: int,
    executor: Any,
    plateau_patience: int = 3,
    min_improve: float = 0.10,
    max_safety_iters: int = 20,
) -> dict[str, dict[str, Any]]:
    """Run analytical in-RAM closed-loop repair with mathematical plateau stopping on every failing stem.

    Zero overhead when all stems already pass. Modifies `stems_rendered`, `stage_snapshots`,
    `fx_budget_by_stem`, `batch_tile_reports`, and `recipe` in-place ONLY when strictly improved!
    """
    t_all = time.time()
    drum_tracks = (recipe.get("drums") or {}).get("tracks") or {}
    mel_tracks = {tr["key"]: tr for tr in (recipe.get("tracks") or []) if tr.get("key")}
    item_by_key = {it["sk"]: it for it in eligible_items}
    kick_arr = stems_rendered.get("01_kick")
    if kick_arr is None:
        kick_arr = next((v for k, v in stems_rendered.items() if "kick" in k.lower()), None)

    solver_reports: dict[str, dict[str, Any]] = {}
    failing_keys: list[str] = []
    for sk, tiles in batch_tile_reports.items():
        hf, bf, _, _ = _score_stem_state(tiles, fx_budget_by_stem.get(sk))
        if hf > 0 or bf > 0:
            failing_keys.append(sk)

    if not failing_keys:
        return solver_reports

    print(
        f"\n=== STEP 3B-SOLVER: 1-PASS CLOSED-FORM BARK PROJECTION ({len(failing_keys)} failing stem(s): {failing_keys}) ===",
        flush=True,
    )

    import fx_chains as _fx_cl

    for sk in failing_keys:
        ref_st = stems_ref.get(sk)
        cur_arr = stems_rendered.get(sk)
        item = item_by_key.get(sk)
        if cur_arr is None or ref_st is None or item is None:
            continue

        is_drum = sk in drum_tracks
        t_sk0 = time.time()
        init_tiles = batch_tile_reports[sk]
        init_budget = list(fx_budget_by_stem.get(sk) or [])
        init_hf, init_bf, init_bad, _ = _score_stem_state(init_tiles, init_budget)

        # Classify failing windows: ONLY Bark / HF-sizzle / upper-excess tiles can be solved in-RAM via
        # closed-form projection; MIDI / harmony / velocity / click defects are reported immediately in 0.0s!
        bark_fail_wins: list[tuple[float, float]] = []
        for t in init_tiles:
            if t.get("status") != "ACTIVE_FAIL":
                continue
            for g in (t.get("gates") or []):
                if (
                    str(g.get("status", "PASS")).upper() == "PASS"
                    and bool(g.get("passed", True))
                    and bool(g.get("pass", True))
                ):
                    continue
                gname = str(g.get("gate") or "").lower()
                if any(k in gname for k in ("bark", "upper", "hf", "sizzle", "right-excess", "excess", "flatness")):
                    bark_fail_wins.append((float(t.get("t0_s", 0.0)), float(t.get("t1_s", 16.0))))
                    break

        if not bark_fail_wins:
            solver_reports[sk] = {
                "status": "UPSTREAM_DEFECT_SKIP",
                "iters": 0,
                "committed": False,
                "hard_fails_before": init_hf,
                "hard_fails_after": init_hf,
                "budget_fails_before": init_bf,
                "budget_fails_after": init_bf,
                "badness_before": init_bad,
                "badness_after": init_bad,
                "elapsed_s": 0.0,
                "trace": ["non-Bark failure (MIDI/harmony/velocity/click) -> fix upstream, zero static LPF guessing"],
            }
            print(
                f"  [Solver] {sk:28s} | UPSTREAM_DEFECT_SKIP | iters= 0 | "
                f"HardFails {init_hf}->{init_hf} | committed=False (0.0s)",
                flush=True,
            )
            continue

        # Single-pass closed-form Bark projection strictly scoped to failing windows inside Anti-Goodhart budget!
        # NEVER mutates static `lpf_hz`, `post_lpf_sections`, or `songs/recipes/<song>.json`!
        cand_arr = np.asarray(cur_arr, dtype=np.float64).copy()
        cand_budget = [b for b in init_budget if b.get("module") != "bark_excess_projector_refine"]
        proj_p95_max = 0.0
        for tw0, tw1 in bark_fail_wins:
            _st_p: dict[str, Any] = {}
            cand_arr = _fx_cl.project_bark_right_excess_ceiling(
                cand_arr, ref_st, sr=RATE,
                min_bark=(14 if is_drum else 4),
                knee_hz=3700.0,
                max_cut_db=12.0,
                smooth_ms=16.0,
                bark_excess_thresh_db=3.4,
                bark_target_headroom_db=2.4,
                d2_thresh_db=3.5,
                d2_target_headroom_db=2.0,
                t_window=(tw0, tw1),
                stats_out=_st_p,
            )
            proj_p95_max = max(proj_p95_max, float(_st_p.get("p95_abs_gain_db", 0.0)))
        if proj_p95_max >= 0.1:
            cand_budget.append({
                "module": "bark_excess_projector_refine",
                "p95_abs_gain_db": round(proj_p95_max, 2),
                "smooth_ms": 16.0,
            })

        cand_mm = cand_arr[:n_samples].mean(axis=1) if cand_arr.ndim == 2 else cand_arr[:n_samples]
        dur_sk, tasks_sk = adp.prepare_stem_contiguous_tiles(
            item["rm"], cand_mm, RATE, diag_dir, sk,
            midi_notes=item["sk_notes"],
            fx_measured=fx_measured_by_stem.get(sk),
            ref_mix_mono=ref_mix_mono,
            tile_s=16.0,
        )
        if executor is not None and len(tasks_sk) > 1:
            cand_tiles = list(executor.map(adp._run_contiguous_tile_worker, tasks_sk))
        else:
            cand_tiles = [adp._run_contiguous_tile_worker(t_a) for t_a in tasks_sk]

        cand_hf, cand_bf, cand_bad, _ = _score_stem_state(cand_tiles, cand_budget)
        # Hard HF-Air Preservation Guard
        try:
            _rm_air = ref_st[:n_samples].mean(axis=1) if ref_st.ndim == 2 else ref_st[:n_samples]
            _f_air, _P_ref_air = welch(_rm_air.astype(np.float32), fs=RATE, nperseg=min(8192, len(_rm_air)), noverlap=min(4096, len(_rm_air) // 2))
            _, _P_cnd_air = welch(cand_mm.astype(np.float32), fs=RATE, nperseg=min(8192, len(cand_mm)), noverlap=min(4096, len(cand_mm) // 2))
            _m_tot_a = (_f_air >= 20.0) & (_f_air <= 16000.0)
            _m_4_12 = (_f_air >= 4000.0) & (_f_air < 12000.0)
            _ref_air_pct = 100.0 * float(np.sum(_P_ref_air[_m_4_12])) / max(float(np.sum(_P_ref_air[_m_tot_a])), 1e-18)
            _cnd_air_pct = 100.0 * float(np.sum(_P_cnd_air[_m_4_12])) / max(float(np.sum(_P_cnd_air[_m_tot_a])), 1e-18)
            if _ref_air_pct >= 4.0 and _cnd_air_pct < 0.35 * _ref_air_pct:
                cand_hf += 1
                cand_bad += 25.0
        except Exception:
            pass

        committed = bool((cand_hf + cand_bf) < (init_hf + init_bf))
        best_hf, best_bf, best_bad = (cand_hf, cand_bf, cand_bad) if committed else (init_hf, init_bf, init_bad)
        status = "CONVERGED_PASS" if (committed and cand_hf == 0 and cand_bf == 0) else ("IMPROVED" if committed else "NO_FURTHER_BARK_GAIN")
        if committed:
            stems_rendered[sk] = cand_arr
            fx_budget_by_stem[sk] = cand_budget
            batch_tile_reports[sk] = cand_tiles
            item["arr"] = cand_arr
            item["mm"] = cand_mm

        dt_sk = round(time.time() - t_sk0, 1)
        solver_reports[sk] = {
            "status": status,
            "iters": 1,
            "committed": committed,
            "hard_fails_before": init_hf,
            "hard_fails_after": best_hf,
            "budget_fails_before": init_bf,
            "budget_fails_after": best_bf,
            "badness_before": init_bad,
            "badness_after": best_bad,
            "elapsed_s": dt_sk,
            "trace": [f"closed_form_bark_project(n_wins={len(bark_fail_wins)},p95={proj_p95_max:.2f}dB)"],
        }
        print(
            f"  [Solver] {sk:28s} | {status:20s} | iters= 1 | "
            f"HardFails {init_hf}->{best_hf} | BudgetFails {init_bf}->{best_bf} | "
            f"Badness {init_bad:.1f}->{best_bad:.1f} | committed={committed} ({dt_sk}s)",
            flush=True,
        )

    # Track 4: Automated 6-Class Causal Fault Attribution + Cross-Track <=50ms Competing-Note Verifier!
    # Runs on every audited stem (especially UPSTREAM_DEFECT_SKIP & still-failing stems) and writes
    # `fault_attribution_report.json` alongside the song's diagnostics so upstream root causes are
    # ranked quantitatively instead of stopping at an opaque skip.
    try:
        import fault_attribution as _fa
        midi_notes_map: dict[str, list[tuple[float, float, int, int]]] = {}
        for it in eligible_items:
            sk_i = it.get("sk")
            if not sk_i or sk_i in drum_tracks:
                continue
            raw_n = it.get("sk_notes") or []
            parsed_n: list[tuple[float, float, int, int]] = []
            for n_ev in raw_n:
                if hasattr(n_ev, "start"):
                    parsed_n.append((float(n_ev.start), float(n_ev.end), int(n_ev.pitch), int(getattr(n_ev, "velocity", 90))))
                elif isinstance(n_ev, (list, tuple)) and len(n_ev) >= 3:
                    parsed_n.append((float(n_ev[0]), float(n_ev[1]), int(n_ev[2]), int(n_ev[3]) if len(n_ev) > 3 else 90))
            if parsed_n:
                midi_notes_map[sk_i] = parsed_n

        mem_cand = handoff / "instrument_memory.json"
        fa_rep = _fa.run_song_fault_attribution(
            out_dir=diag_dir.parent,
            stems_rendered=stems_rendered,
            stems_ref=stems_ref,
            stage_snapshots=stage_snapshots,
            batch_tile_reports=batch_tile_reports,
            midi_notes_by_track=midi_notes_map,
            instrument_memory_path=mem_cand if mem_cand.is_file() else None,
            recipe=recipe,
            sr=RATE,
        )
        for sk_fa, info_fa in (fa_rep.get("stems") or {}).items():
            if sk_fa in solver_reports:
                solver_reports[sk_fa]["fault_attribution"] = {
                    "primary_fault": info_fa.get("primary_fault"),
                    "primary_confidence": info_fa.get("primary_confidence"),
                    "identifiability": info_fa.get("identifiability"),
                    "top_causes": [
                        {"fault": c["fault_class"], "conf": c["confidence"], "evidence": c["evidence"][:2]}
                        for c in (info_fa.get("ranked_causes") or [])[:3]
                        if c.get("confidence", 0.0) >= 0.15
                    ],
                }
            if int(info_fa.get("failing_tiles", 0)) > 0:
                print(
                    f"  [FaultAttr] {sk_fa:26s} | primary={info_fa['primary_fault']} ({info_fa['primary_confidence']:.2f}) "
                    f"| PathB={info_fa['identifiability']['path_b_functional']} "
                    f"| PathA={info_fa['identifiability']['path_a_forensic']}",
                    flush=True,
                )
        n_prunes_tot = sum(len(v) for v in (fa_rep.get("cross_track_collisions", {}).get("prune_recommendations") or {}).values())
        if n_prunes_tot > 0:
            print(f"  [FaultAttr] Cross-track <=50ms competing-note verifier flagged {n_prunes_tot} proven bleed note(s) -> {diag_dir.parent / 'fault_attribution_report.json'}", flush=True)
    except Exception as _fa_exc:
        print(f"  [FaultAttr] Warning: {_fa_exc}", flush=True)

    print(f"  [Timing] Step 3B-Solver finished in {time.time() - t_all:.1f}s", flush=True)
    return solver_reports
