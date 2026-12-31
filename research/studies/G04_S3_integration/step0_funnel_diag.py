#!/usr/bin/env python3
"""Read-only G04-S3 Step 0 pre-protocol funnel + C9 R0 + M7_07/08 diagnostic.

Authorized by Director Entry 067 (#516, Ruling 6 & Addendum D.3).
- Strictly dev-only: 0 blind_v4 queries, 0 retired blind reads, 0 enrollment,
  0 general_separator_bank reads (enforced by eval_g04_s2.install_audit_guard).
- Re-runs ONLY already-evaluated G04-S2b representations (s2_0_f3kron_ref,
  s2a_1_skirt, plus C9 R0 Phase A check on s2b_hybrid_prop) with an in-memory
  instrumented copy of frozen g04_s1.track_notes_g04s1.
- Asserts exact 0-diff event parity against dev_run_s2b/g04_s2b_phase_b_events.json
  and exact m50_snd_tp parity against dev_run_s2b/g04_s2b_phase_b_results.json.
"""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import importlib.util
import inspect
import json
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
BR = Path(__file__).resolve().parents[2]
ROOT = BR.parent.parent


def load_mod(name: str, p: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _replace_once(src: str, old: str, new: str, tag: str) -> str:
    n = src.count(old)
    assert n == 1, f"Hook {tag}: expected 1 match, got {n}"
    return src.replace(old, new, 1)


def build_instrumented_tracker(g04_s1: Any) -> Tuple[Any, Dict[str, Any]]:
    src = inspect.getsource(g04_s1.track_notes_g04s1)
    src = _replace_once(
        src,
        "        t_pre_lo = max(0, t - 3)\n",
        "        t_pre_lo = max(0, t - 3)\n"
        "        _tr = {'t': int(t), 't_s': float(t_s), 'is_disc': bool(is_disc), 'first_act': int(first_act),\n"
        "               'active_pre': sorted(active.keys()), 'sf_tot': float(sf_tot[t]), 'frame_db': float(frame_db[t]),\n"
        "               's7a_called': False, 's7_called': False, 's7a_skip_nonew': False, 's7_skip_nonew': False,\n"
        "               'S_solved': None, 'S_ck': None, 'S_res': None, 'async_nov': [], 'res_cand': [],\n"
        "               'async_nov_p1': [], 'stag_d': [], 'stag_found': [], 'has_res_trig': False, 'need_ckpt': False,\n"
        "               'just_closed': [], 'just_restruck': [], 's7b': {}, 's8': {}, 's8_rem': [], 's8_pre_rem': []}\n"
        "        if _TRACE_SINK is not None: _TRACE_SINK.append(_tr)\n",
        "loop_init",
    )
    src = _replace_once(
        src,
        "            if (t == first_act) or has_new_pre:\n"
        "                ex_loc_pack = _extract_causal_s3a(t, t_s, t_next)\n",
        "            if (t == first_act) or has_new_pre:\n"
        "                _tr['s7a_called'] = True\n"
        "                ex_loc_pack = _extract_causal_s3a(t, t_s, t_next)\n",
        "s7a_call",
    )
    src = _replace_once(
        src,
        "                if stag_d:\n"
        "                    last_stag_f = t\n"
        "            # `Step 5B`: use solved `S_new_admit | recent_admit | (res_peak_keys - {k})`!\n",
        "                if stag_d:\n"
        "                    last_stag_f = t\n"
        "                _tr['S_solved'] = list(S_solved)\n"
        "                _tr['async_nov'] = sorted(async_nov_pre)\n"
        "            else:\n"
        "                _tr['s7a_skip_nonew'] = True\n"
        "            # `Step 5B`: use solved `S_new_admit | recent_admit | (res_peak_keys - {k})`!\n",
        "s7a_res",
    )
    src = _replace_once(
        src,
        "        if need_checkpoint:\n",
        "        _tr['stag_found'] = sorted(stag_found); _tr['stag_d'] = sorted(stag_d)\n"
        "        _tr['has_res_trig'] = bool(has_res_trig); _tr['need_ckpt'] = bool(need_checkpoint)\n"
        "        _tr['just_closed'] = sorted(just_closed); _tr['just_restruck'] = sorted(just_restruck)\n"
        "        _tr['res_cand'] = sorted(res_cand); _tr['async_nov_p1'] = sorted(async_nov_p1)\n"
        "        if need_checkpoint:\n",
        "s6_vars",
    )
    src = _replace_once(
        src,
        "            last_solve_f = t\n"
        "            for k in list(active.keys()):\n",
        "            last_solve_f = t\n"
        "            _tr['S_ck'] = list(S_ck)\n"
        "            for k in list(active.keys()):\n",
        "s6_ck",
    )
    src = _replace_once(
        src,
        "            if (t > first_act) and (not has_new_sust_tonal):\n"
        "                just_closed_prev = just_closed\n"
        "                is_am_prev = is_am_map\n"
        "                continue\n"
        "            if ex_loc_pack is None:\n",
        "            if (t > first_act) and (not has_new_sust_tonal):\n"
        "                _tr['s7_skip_nonew'] = True\n"
        "                just_closed_prev = just_closed\n"
        "                is_am_prev = is_am_map\n"
        "                continue\n"
        "            if ex_loc_pack is None:\n",
        "s7_skip_fp4",
    )
    src = _replace_once(
        src,
        "            for k_new in sorted(S_solved):\n"
        "                if k_new in just_closed:\n"
        "                    continue\n"
        "                if k_new in active:\n"
        "                    if (k_new not in just_restruck) and (k_new in fit_loc[\"pol6_by_k\"]):\n"
        "                        active[k_new][\"pol6\"] = _norm_pol6(0.7 * active[k_new][\"pol6\"] + 0.3 * _norm_pol6(fit_loc[\"pol6_by_k\"][k_new]))\n"
        "                    continue\n"
        "                if (t > first_act) and (k_new not in async_nov):\n"
        "                    continue\n"
        "                if c.use_fp4_order and is_disc and ((k_new - 12) in just_restruck) and (k_new in stag_d):\n"
        "                    continue\n"
        "                tot_n, hi_n, vl_n, vr_n, dop_n, _ = _key_stats(t_ref_f, k_new)\n"
        "                rev_n = 2.0 * float(np.sum(V_rev[key_h6[k_new]]))\n"
        "                if (t > first_act + 3) and (rev_n > 0.65 * tot_n) and (dop_n < 0.55):\n"
        "                    continue\n",
        "            for k_new in sorted(S_solved):\n"
        "                if k_new in just_closed:\n"
        "                    _tr['s7b'][int(k_new)] = 'just_closed'; continue\n"
        "                if k_new in active:\n"
        "                    _tr['s7b'][int(k_new)] = 'already_active'\n"
        "                    if (k_new not in just_restruck) and (k_new in fit_loc[\"pol6_by_k\"]):\n"
        "                        active[k_new][\"pol6\"] = _norm_pol6(0.7 * active[k_new][\"pol6\"] + 0.3 * _norm_pol6(fit_loc[\"pol6_by_k\"][k_new]))\n"
        "                    continue\n"
        "                if (t > first_act) and (k_new not in async_nov):\n"
        "                    _tr['s7b'][int(k_new)] = 'not_in_async_nov'; continue\n"
        "                if c.use_fp4_order and is_disc and ((k_new - 12) in just_restruck) and (k_new in stag_d):\n"
        "                    _tr['s7b'][int(k_new)] = 'fp4_order'; continue\n"
        "                tot_n, hi_n, vl_n, vr_n, dop_n, _ = _key_stats(t_ref_f, k_new)\n"
        "                rev_n = 2.0 * float(np.sum(V_rev[key_h6[k_new]]))\n"
        "                if (t > first_act + 3) and (rev_n > 0.65 * tot_n) and (dop_n < 0.55):\n"
        "                    _tr['s7b'][int(k_new)] = 'rev_dop'; continue\n",
        "s7b_guards",
    )
    src = _replace_once(
        src,
        "                if _wallach_echo_veto_g04s1(\n"
        "                    k_new, t_s, tot_n, hi_n, vl_n, vr_n, pol_try, w_try[key_h6[k_new]],\n"
        "                    cd_k_n, last_tap, floor_hom, _cos_dist, is_active_restrike=False, use_fp3=c.use_fp3_wallach,\n"
        "                    use_r1=g4.use_r1_plate, use_r1_v2=g4.use_r1_v2, vr_ratio_k=vr_ratio_n, dop_n=dop_n, disp_n=disp_n_w,\n"
        "                    fast_jump_db=fj_n, has_shared_other_new=shared_7b,\n"
        "                    p_h1_post=ph1_post_n, p_h1_pre=ph1_pre_n, diag_out=diag,\n"
        "                ):\n"
        "                    continue\n"
        "                _admit_note(k_new, t, t_ref_f, t_next, fit_loc, v6_mix[:, :N_B], len(S_solved), k_new in async_sub_set)\n",
        "                if _wallach_echo_veto_g04s1(\n"
        "                    k_new, t_s, tot_n, hi_n, vl_n, vr_n, pol_try, w_try[key_h6[k_new]],\n"
        "                    cd_k_n, last_tap, floor_hom, _cos_dist, is_active_restrike=False, use_fp3=c.use_fp3_wallach,\n"
        "                    use_r1=g4.use_r1_plate, use_r1_v2=g4.use_r1_v2, vr_ratio_k=vr_ratio_n, dop_n=dop_n, disp_n=disp_n_w,\n"
        "                    fast_jump_db=fj_n, has_shared_other_new=shared_7b,\n"
        "                    p_h1_post=ph1_post_n, p_h1_pre=ph1_pre_n, diag_out=diag,\n"
        "                ):\n"
        "                    _tr['s7b'][int(k_new)] = 'wallach'; continue\n"
        "                _tr['s7b'][int(k_new)] = 'admitted'\n"
        "                _admit_note(k_new, t, t_ref_f, t_next, fit_loc, v6_mix[:, :N_B], len(S_solved), k_new in async_sub_set)\n",
        "s7b_wallach",
    )
    src = _replace_once(
        src,
        "            if is_disc or stag_found or (t == first_act):\n"
        "                S_solved, _, fit_loc = _call_s3a(\n",
        "            if is_disc or stag_found or (t == first_act):\n"
        "                _tr['s7_called'] = True\n"
        "                S_solved, _, fit_loc = _call_s3a(\n",
        "s7_else_call",
    )
    src = _replace_once(
        src,
        "                last_solve_f = t\n"
        "                last_res_trig_f = t\n\n"
        "        # 7b. Admit & update",
        "                last_solve_f = t\n"
        "                last_res_trig_f = t\n"
        "                _tr['S_solved'] = list(S_solved)\n"
        "                _tr['async_nov'] = sorted(async_nov)\n\n"
        "        # 7b. Admit & update",
        "s7_else_res",
    )
    src = _replace_once(
        src,
        "        rem_res = {k for k in res_cand if (k not in active) and (k not in just_closed) and (k not in S_solved)}\n",
        "        rem_res = {k for k in res_cand if (k not in active) and (k not in just_closed) and (k not in S_solved)}\n"
        "        _tr['s8_pre_rem'] = sorted(rem_res)\n",
        "s8_pre",
    )
    src = _replace_once(
        src,
        "                last_res_trig_f = t\n"
        "                last_solve_f = t\n"
        "                if fit_res is not None:\n",
        "                last_res_trig_f = t\n"
        "                last_solve_f = t\n"
        "                _tr['S_res'] = list(S_res); _tr['s8_rem'] = sorted(rem_res)\n"
        "                if fit_res is not None:\n",
        "s8_res_call",
    )
    src = _replace_once(
        src,
        "                        if float(np.max(p_raw_res[ki_r, :4])) < (p_mix_frame_max - 28.0):\n"
        "                            continue\n"
        "                        w_r, _, pol_r, _ = _build_note_template(k_r, fit_res, v6_res_h, cal, key_h6[k_r])\n"
        "                        b1_r = h1_band[k_r]\n"
        "                        g_pars = [parent_pool[ka] for ka in parent_pool if bool(bmask_guard[ka][b1_r]) or _is_harmonic_subset_r234(k_r, [ka])]\n"
        "                        if g_pars and not _harm_guard_allows(\n"
        "                            k_r, t, pol_r,\n"
        "                            res_p_h1_map.get(k_r, float(tot_rh[b1_r])),\n"
        "                            res_p_h1_pre3_map.get(k_r, 0.0),\n"
        "                            res_r3_map.get(k_r, 0.0),\n"
        "                            g_pars, is_am_map,\n"
        "                        ):\n"
        "                            continue\n"
        "                        if _is_fifth_imd_ghost_against(k_r, union_ref | accepted_res, p_raw_mix, tb_mix, ex_loc[\"f_peak_h1\"]):\n"
        "                            continue\n",
        "                        if float(np.max(p_raw_res[ki_r, :4])) < (p_mix_frame_max - 28.0):\n"
        "                            _tr['s8'][int(k_r)] = 'low_db'; continue\n"
        "                        w_r, _, pol_r, _ = _build_note_template(k_r, fit_res, v6_res_h, cal, key_h6[k_r])\n"
        "                        b1_r = h1_band[k_r]\n"
        "                        g_pars = [parent_pool[ka] for ka in parent_pool if bool(bmask_guard[ka][b1_r]) or _is_harmonic_subset_r234(k_r, [ka])]\n"
        "                        if g_pars and not _harm_guard_allows(\n"
        "                            k_r, t, pol_r,\n"
        "                            res_p_h1_map.get(k_r, float(tot_rh[b1_r])),\n"
        "                            res_p_h1_pre3_map.get(k_r, 0.0),\n"
        "                            res_r3_map.get(k_r, 0.0),\n"
        "                            g_pars, is_am_map,\n"
        "                        ):\n"
        "                            _tr['s8'][int(k_r)] = 'harm_guard'; continue\n"
        "                        if _is_fifth_imd_ghost_against(k_r, union_ref | accepted_res, p_raw_mix, tb_mix, ex_loc[\"f_peak_h1\"]):\n"
        "                            _tr['s8'][int(k_r)] = 'fifth_imd'; continue\n",
        "s8_guards",
    )
    src = _replace_once(
        src,
        "                        if _wallach_echo_veto_g04s1(\n"
        "                            k_r, t_s, tot_r, hi_r, vl_r, vr_r, pol_r, w_r[bnds_r],\n"
        "                            cd_k_r, last_tap, floor_hom, _cos_dist, is_active_restrike=False, use_fp3=c.use_fp3_wallach,\n"
        "                            use_r1=g4.use_r1_plate, use_r1_v2=g4.use_r1_v2, vr_ratio_k=vr_ratio_r, dop_n=dop_r_w, disp_n=disp_r_w,\n"
        "                            fast_jump_db=fj_r, has_shared_other_new=shared_8,\n"
        "                            p_h1_post=ph1_post_r, p_h1_pre=ph1_pre_r, diag_out=diag,\n"
        "                        ):\n"
        "                            continue\n"
        "                        _admit_note(k_r, t, t_ref_f, t_next, fit_res, v6_res_h, len(S_res), False, use_res_snap=True, best_ch=res_best_ch.get(k_r, 0))\n",
        "                        if _wallach_echo_veto_g04s1(\n"
        "                            k_r, t_s, tot_r, hi_r, vl_r, vr_r, pol_r, w_r[bnds_r],\n"
        "                            cd_k_r, last_tap, floor_hom, _cos_dist, is_active_restrike=False, use_fp3=c.use_fp3_wallach,\n"
        "                            use_r1=g4.use_r1_plate, use_r1_v2=g4.use_r1_v2, vr_ratio_k=vr_ratio_r, dop_n=dop_r_w, disp_n=disp_r_w,\n"
        "                            fast_jump_db=fj_r, has_shared_other_new=shared_8,\n"
        "                            p_h1_post=ph1_post_r, p_h1_pre=ph1_pre_r, diag_out=diag,\n"
        "                        ):\n"
        "                            _tr['s8'][int(k_r)] = 'wallach'; continue\n"
        "                        _tr['s8'][int(k_r)] = 'admitted'\n"
        "                        _admit_note(k_r, t, t_ref_f, t_next, fit_res, v6_res_h, len(S_res), False, use_res_snap=True, best_ch=res_best_ch.get(k_r, 0))\n",
        "s8_wallach",
    )
    ns = dict(g04_s1.__dict__)
    ns["_TRACE_SINK"] = None
    exec(compile(src, "<inst_track_notes_g04s1>", "exec"), ns)
    return ns["track_notes_g04s1"], ns


def greedy_match_1to1(
    gt_notes: Sequence[Dict[str, Any]],
    pred_events: Sequence[Dict[str, Any]],
    tol_s: float,
) -> Tuple[Set[int], Set[int], List[Tuple[int, int, float]]]:
    """Exact replica of eval_g02_dev.match_mirex_events greedy 1-to-1 matching (onset-only)."""
    pairs = []
    for gi, g in enumerate(gt_notes):
        gp = int(g["pitch_midi"])
        gon = float(g["onset_s"])
        for pi, p in enumerate(pred_events):
            if int(p["pitch_midi"]) != gp:
                continue
            don = abs(float(p["onset_s"]) - gon)
            if don <= tol_s + 1e-9:
                pairs.append((don, gi, pi, float(p["onset_s"]) - gon))
    pairs.sort(key=lambda x: x[0])
    ug: Set[int] = set()
    up: Set[int] = set()
    matched: List[Tuple[int, int, float]] = []
    for _, gi, pi, sd in pairs:
        if gi not in ug and pi not in up:
            ug.add(gi); up.add(pi); matched.append((gi, pi, sd))
    return ug, up, matched


def _worker_tb(
    wid: int,
    job_list: List[Dict[str, Any]],
    cal48: Dict[str, Any],
    cal441: Dict[str, Any],
    ref_ev_map: Dict[str, Any],
    out_q: Any,
) -> None:
    try:
        ev_s2 = load_mod("ev_s2_st0", BR / "studies/G04_S2_representation/eval_g04_s2.py")
        ev_s2.install_audit_guard(f"S3_STEP0_W{wid}", allow_ret_receipts=False)
        obs = load_mod("obs_s2_st0", BR / "studies/G04_S2_representation/g04_s2_observer.py")
        par = obs.load_parents(verify_sha=True)
        inst_fn, inst_ns = build_instrumented_tracker(par["g04_s1"])
        bank48 = par["s3a"].MultiResParsevalBankS3(48000)
        bank441 = par["s3a"].MultiResParsevalBankS3(44100)
        win_s3b = par["g03_s2"].make_winner_s3b_cfg(par["s3b"], use_s3a_c1=False, max_poly=8)
        g4_c12 = par["g04_s1"].G04S1Config(use_r1_plate=True, use_r1_v2=True, use_r2a_restrike=True, max_poly=8, f1_variant="D15")
        f3_cfg = par["g03_s2"].make_f3_frame_cfg(par["g03_s1"], max_poly=8)
        arms = [
            ("s2_0_f3kron_ref__c12", obs.G04S2Config(family="f3kron", s2a_mode="none")),
            ("s2a_1_skirt__c12", obs.G04S2Config(family="f3kron", s2a_mode="skirt")),
        ]
        for it in job_list:
            key = it["key"]; sr = int(it["sr"])
            bank = bank48 if sr == 48000 else bank441
            cal = cal48 if sr == 48000 else cal441
            wav = ev_s2._load_wav(it["audio_abs"], float(it["scale"]), sr_exp=sr)
            fe = par["s1b"].extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)
            fe10 = par["s3b"].extract_10ms_stereo_front_end(bank, wav, par["b1"]._bloch6_from_z, int(par["b1"].N_B), hop_s=0.010)
            ora_sets: Dict[str, List[List[int]]] = {}
            if it.get("clusters"):
                frs = ev_s2._extract_frames_a(wav, sr, it["clusters"], bank, is_g01_sync=False)
                for aid, s2_cfg in arms:
                    sl: List[List[int]] = []
                    for fr in frs:
                        S_o, _, _ = obs.infer_frame_g04s2(
                            fr["v6"], fr["p_raw_db"], fr["tbcr_db"], fr["f_peak_h1"], cal,
                            cfg=s2_cfg, f3_cfg=f3_cfg, h1_is_peak=fr["h1_is_peak"], mod_band_db=fr["mod_band_db"],
                            n_frames=fr["n_frames"], t_span=fr["t_span"], parents=par, return_meta=False,
                        )
                        sl.append(sorted(int(x) for x in S_o))
                    ora_sets[aid] = sl

            traces: Dict[str, Any] = {}
            events_out: Dict[str, Any] = {}
            for aid, s2_cfg in arms:
                trace: List[Dict[str, Any]] = []
                inst_ns["_TRACE_SINK"] = trace
                proxy = obs.S3aProxyG04S2(par, s2_cfg=s2_cfg, f3_cfg=f3_cfg, nmf_model=None, proxy_cache=None)
                call_par = {"b1": par["b1"], "s1b": par["s1b"], "s2b": par["s2b"], "s3a": proxy, "s3b": par["s3b"]}
                ev_raw, _, tr_diag = inst_fn(
                    wav, bank, cal, cfg=win_s3b, return_frame_grid_100ms=False,
                    parents=call_par, fe_in=fe, fe10_in=fe10, s3a_cache={}, return_diagnostics=True, g4_cfg=g4_c12,
                )
                inst_ns["_TRACE_SINK"] = None
                ev_str = par["g03_s2"].strip_events(ev_raw)
                ref_evs = ref_ev_map[key][aid]
                got_t = [(int(e["pitch_midi"]), float(e["onset_s"]), float(e["offset_s"])) for e in ev_str]
                ref_t = [(int(e["pitch_midi"]), float(e["onset_s"]), float(e["offset_s"])) for e in ref_evs]
                if len(got_t) != len(ref_t) or any(
                    a[0] != b[0] or abs(a[1] - b[1]) > 1e-12 or abs(a[2] - b[2]) > 1e-12 for a, b in zip(got_t, ref_t)
                ):
                    assert sorted(got_t) == sorted(ref_t), f"PARITY FAIL on {key} {aid}: len {len(got_t)} vs {len(ref_t)}"
                events_out[aid] = ref_evs
                traces[aid] = {"n_frames": len(trace), "diag": tr_diag, "frames": trace}
            out_q.put(("OK", key, {"events": events_out, "traces": traces, "ora": ora_sets}))
        out_q.put(("DONE", wid))
    except Exception:
        out_q.put(("ERR", wid, traceback.format_exc()))
        raise


def classify_mix(
    eid: str,
    gt: Sequence[Dict[str, Any]],
    clusters: Sequence[float],
    ev: Sequence[Dict[str, Any]],
    frames: Sequence[Dict[str, Any]],
    ora_sets: Sequence[Sequence[int]],
    exp_tp: int,
) -> Dict[str, Any]:
    gt_snd = [{**n, "pitch_midi": int(n.get("sounding_pitch_midi", n["pitch_midi"]))} for n in gt]
    ug50, up50, _ = greedy_match_1to1(gt_snd, ev, 0.050)
    assert len(ug50) == exp_tp, f"{eid}: tp {len(ug50)} != {exp_tp}"

    u_gt_idx = [i for i in range(len(gt_snd)) if i not in ug50]
    u_pr_idx = [i for i in range(len(ev)) if i not in up50]
    u_gt_sub = [gt_snd[i] for i in u_gt_idx]
    u_pr_sub = [ev[i] for i in u_pr_idx]
    _, up_lag_s, m_lag = greedy_match_1to1(u_gt_sub, u_pr_sub, 0.150)
    lag_gt_map: Dict[int, float] = {u_gt_idx[gi]: sd for gi, _, sd in m_lag}
    lag_pr_set: Set[int] = {u_pr_idx[pi] for pi in up_lag_s}

    t_arr = np.array([f["t_s"] for f in frames], dtype=np.float64)
    cl_arr = np.array(clusters, dtype=np.float64)

    buckets = collections.Counter()
    sub = collections.Counter()
    by_sc = collections.defaultdict(collections.Counter)

    for gi in u_gt_idx:
        g = gt_snd[gi]
        k_gt = int(g["pitch_midi"])
        k_raw = int(gt[gi]["pitch_midi"])
        t_gt = float(g["onset_s"])
        sc = str(gt[gi].get("sounding_class", "faithful_0"))
        ci = int(np.argmin(np.abs(cl_arr - t_gt)))
        in_ora = (abs(float(cl_arr[ci]) - t_gt) <= 0.025) and (k_gt in ora_sets[ci])

        if gi in lag_gt_map:
            sd_ms = lag_gt_map[gi] * 1000.0
            buckets["c_lag_50_150"] += 1
            by_sc[sc]["c_lag_50_150"] += 1
            ad = abs(sd_ms)
            tag_b = ("early_" if sd_ms < 0 else "late_") + ("50_100" if ad <= 100.0 else "100_150")
            sub[f"c_{tag_b}"] += 1
            continue

        lo = int(np.searchsorted(t_arr, t_gt - 0.050 - 1e-9, side="left"))
        hi = int(np.searchsorted(t_arr, t_gt + 0.050 + 1e-9, side="right"))
        win = [frames[j] for j in range(lo, hi)]
        near_f = frames[min(len(frames) - 1, int(np.argmin(np.abs(t_arr - t_gt))))]
        act_at_near = k_gt in near_f["active_pre"]

        s_calls = [f for f in win if f["s7a_called"] or f["s7_called"]]
        s_hits = [f for f in s_calls if f["S_solved"] is not None and k_gt in f["S_solved"]]
        s8_hits = [f for f in win if f["S_res"] is not None and k_gt in f["S_res"]]

        if s_hits:
            decs = {f["s7b"].get(k_gt, "no_s7b") for f in s_hits}
            if "admitted" in decs:
                bkt = "e_veto_act_other"
                sub["e_admitted_consumed_or_far"] += 1
            elif decs & {"wallach", "rev_dop", "fp4_order", "just_closed"}:
                bkt = "e_veto_act_other"
                for r in ("wallach", "rev_dop", "fp4_order", "just_closed"):
                    if r in decs:
                        sub[f"e_s7b_{r}"] += 1
                        break
            elif "not_in_async_nov" in decs:
                bkt = "b_async_nov"
                sub["b_in_ora" if in_ora else "b_not_in_ora"] += 1
                sub["b_k_in_res_cand" if any(k_gt in f["res_cand"] for f in s_hits) else "b_k_not_res_cand"] += 1
                sub["b_k_in_anp1" if any(k_gt in f["async_nov_p1"] for f in s_hits) else "b_k_not_anp1"] += 1
            elif "already_active" in decs:
                bkt = "e_veto_act_other"
                sub["e_already_active_in_S"] += 1
                sub["e_aa_restruck_elsewhere" if any(k_gt in f["just_restruck"] for f in win) else "e_aa_no_restrike"] += 1
            else:
                bkt = "e_veto_act_other"
                sub["e_s7a_solved_s7_skipped"] += 1
        elif s_calls:
            if s8_hits:
                d8 = {f["s8"].get(k_gt, "no_s8") for f in s8_hits}
                bkt = "e_veto_act_other"
                for r in ("admitted", "wallach", "harm_guard", "fifth_imd", "low_db", "no_s8"):
                    if r in d8:
                        sub[f"e_s8_{r}"] += 1
                        break
            elif act_at_near:
                bkt = "a_not_in_S"
                sub["a_already_active"] += 1
                sub["a_aa_in_ora" if in_ora else "a_aa_not_in_ora"] += 1
            else:
                bkt = "a_not_in_S"
                sub["a_not_active_in_ora" if in_ora else "a_not_active_not_in_ora"] += 1
                sub["a_in_res_cand" if any(k_gt in f["res_cand"] for f in win) else "a_not_in_res_cand"] += 1
                sub["a_in_anp1" if any(k_gt in f["async_nov_p1"] for f in win) else "a_not_in_anp1"] += 1
                if any(f["S_solved"] is not None and k_raw != k_gt and k_raw in f["S_solved"] for f in s_calls):
                    sub["a_raw_pitch_in_S_instead"] += 1
        else:
            if s8_hits:
                d8 = {f["s8"].get(k_gt, "no_s8") for f in s8_hits}
                bkt = "e_veto_act_other"
                for r in ("admitted", "wallach", "harm_guard", "fifth_imd", "low_db", "no_s8"):
                    if r in d8:
                        sub[f"e_s8_only_{r}"] += 1
                        break
            else:
                bkt = "d_no_trigger"
                any_disc = any(f["is_disc"] for f in win)
                any_s7a_sk = any(f["s7a_skip_nonew"] for f in win)
                any_res = any(f["has_res_trig"] for f in win)
                any_ck_hit = any(f["S_ck"] is not None and k_gt in f["S_ck"] for f in win)
                if act_at_near:
                    sub["d_already_active"] += 1
                else:
                    sub["d_not_active"] += 1
                if any_disc and any_s7a_sk:
                    sub["d_disc_skipped_nonew"] += 1
                elif any_disc:
                    sub["d_disc_other"] += 1
                elif any_res:
                    sub["d_res_only_step8_no_hit"] += 1
                else:
                    sub["d_no_cand_at_all"] += 1
                sub["d_in_ora" if in_ora else "d_not_in_ora"] += 1
                if any_ck_hit:
                    sub["d_in_ckpt_S_ck"] += 1
        buckets[bkt] += 1
        by_sc[sc][bkt] += 1

    fp_sub = collections.Counter()
    for pi in u_pr_idx:
        if pi in lag_pr_set:
            fp_sub["fp_lag_50_150"] += 1
            continue
        pe = ev[pi]
        kp = int(pe["pitch_midi"]); tp_s = float(pe["onset_s"])
        near_gt = [gt_snd[gi] for gi in range(len(gt_snd)) if abs(float(gt_snd[gi]["onset_s"]) - tp_s) <= 0.050 + 1e-9]
        act_gt = [gt_snd[gi] for gi in range(len(gt_snd)) if float(gt_snd[gi]["onset_s"]) - 0.050 <= tp_s <= float(gt_snd[gi]["offset_s"]) + 0.050]
        near_raw = {int(gt[gi]["pitch_midi"]) for gi in range(len(gt)) if abs(float(gt[gi]["onset_s"]) - tp_s) <= 0.050 + 1e-9}
        near_snd = {int(g["pitch_midi"]) for g in near_gt}
        act_snd = {int(g["pitch_midi"]) for g in act_gt}
        if kp in near_raw and kp not in near_snd:
            fp_sub["fp_raw_not_snd"] += 1
        elif kp in act_snd:
            fp_sub["fp_same_pitch_retrig_gt_active"] += 1
        elif any(abs(kp - kg) in (12, 24) for kg in act_snd):
            fp_sub["fp_octave_of_active_gt"] += 1
        elif any((kp - kg) in (7, -7, 19, -19) for kg in act_snd):
            fp_sub["fp_fifth_12th_of_active_gt"] += 1
        elif any(abs(kp - kg) in (1, 2) for kg in act_snd):
            fp_sub["fp_semitone_1_2_of_active_gt"] += 1
        else:
            fp_sub["fp_other"] += 1

    ora_tp = ora_fn = 0
    ora_on_tp = ora_on_fn = 0
    for ci, tc in enumerate(clusters):
        gset = {int(n.get("sounding_pitch_midi", n["pitch_midi"])) for n in gt if float(n["onset_s"]) <= tc + 0.015 and float(n["offset_s"]) > tc + 0.030}
        on_set = {int(n.get("sounding_pitch_midi", n["pitch_midi"])) for n in gt if abs(float(n["onset_s"]) - tc) <= 0.015}
        pset = set(ora_sets[ci])
        ora_tp += len(gset & pset); ora_fn += len(gset - pset)
        ora_on_tp += len(on_set & pset); ora_on_fn += len(on_set - pset)

    # Also check how many s7b 'not_in_async_nov' pairs across the whole song are GT-active/GT-onset vs pure FP!
    anov_gt_on = anov_gt_act = anov_fp = 0
    for f in frames:
        ts = f["t_s"]
        for k_n, dec in f["s7b"].items():
            if dec != "not_in_async_nov":
                continue
            if any(int(g["pitch_midi"]) == k_n and abs(float(g["onset_s"]) - ts) <= 0.050 + 1e-9 for g in gt_snd):
                anov_gt_on += 1
            elif any(int(g["pitch_midi"]) == k_n and float(g["onset_s"]) - 0.050 <= ts <= float(g["offset_s"]) + 0.050 for g in gt_snd):
                anov_gt_act += 1
            else:
                anov_fp += 1

    assert sum(buckets.values()) == len(gt_snd) - len(ug50)
    assert sum(fp_sub.values()) == len(ev) - len(up50)
    return {
        "n_gt": len(gt_snd), "n_pred": len(ev), "tp": len(ug50), "fn": len(gt_snd) - len(ug50), "fp": len(ev) - len(up50),
        "buckets": dict(sorted(buckets.items())),
        "sub": dict(sorted(sub.items())),
        "by_sc": {k: dict(sorted(v.items())) for k, v in sorted(by_sc.items())},
        "fp_sub": dict(sorted(fp_sub.items())),
        "ora_cluster_tp": ora_tp, "ora_cluster_fn": ora_fn,
        "ora_onset_tp": ora_on_tp, "ora_onset_fn": ora_on_fn,
        "song_stats": {
            "n_frames": len(frames),
            "n_disc": sum(1 for f in frames if f["is_disc"]),
            "n_s7a": sum(1 for f in frames if f["s7a_called"]),
            "n_s7a_sk": sum(1 for f in frames if f["s7a_skip_nonew"]),
            "n_s7": sum(1 for f in frames if f["s7_called"]),
            "n_s8": sum(1 for f in frames if f["S_res"] is not None),
            "n_s7b_adm": sum(1 for f in frames for v in f["s7b"].values() if v == "admitted"),
            "n_s7b_anov": sum(1 for f in frames for v in f["s7b"].values() if v == "not_in_async_nov"),
            "n_s7b_anov_gt_on": anov_gt_on,
            "n_s7b_anov_gt_act": anov_gt_act,
            "n_s7b_anov_fp": anov_fp,
            "n_s7b_aa": sum(1 for f in frames for v in f["s7b"].values() if v == "already_active"),
            "n_s7b_wal": sum(1 for f in frames for v in f["s7b"].values() if v == "wallach"),
        },
    }


def run_c9_r0_check(
    ev_s2: Any, obs: Any, par: Dict[str, Any], cal48: Dict[str, Any],
    items: Sequence[Dict[str, Any]], meta_store: Dict[str, Any],
) -> Dict[str, Any]:
    bank48 = par["s3a"].MultiResParsevalBankS3(48000)
    f3_cfg = par["g03_s2"].make_f3_frame_cfg(par["g03_s1"], max_poly=8)
    r0_items = sorted([it for it in items if it["suite"] == "G04_TA" and it["eid"].startswith("R0_")], key=lambda d: d["eid"])
    out: Dict[str, Any] = {}
    cfg_ref = obs.G04S2Config(family="f3kron", s2a_mode="none")
    cfg_hyb = obs.G04S2Config(family="hybrid", s2a_mode="skirt", hybrid_top_k=12)
    cfg_nmf = obs.make_hybrid_nmf_cfg(cfg_hyb)
    N_B = int(par["b1"].N_B)
    for it in r0_items:
        eid = it["eid"]; key = it["key"]
        wav = ev_s2._load_wav(it["audio_abs"], float(it["scale"]), sr_exp=int(it["sr"]))
        gt = list(meta_store[key]["gt"])
        cl = ev_s2._clusters_from_notes(gt, 0.015)
        frs = ev_s2._extract_frames_a(wav, int(it["sr"]), cl, bank48, is_g01_sync=False)
        _, _, _, model = obs.infer_song_f3_nmf_v2(frs, cal48, cfg=cfg_nmf, parents=par, fit_only=True)
        tau_p = float(cal48.get("g04s2_nmf_ls_tau", 0.25))
        lam_ls_p = float(cal48.get("g04s2_nmf_ls_lam", 30.0))
        s_ref = max(float(model.get("s_ref", 1e-300)), 1e-300) if model is not None else 1e-300
        per_cl = []
        tp_r = fp_r = fn_r = tp_h = fp_h = fn_h = 0
        for ci, (tc, fr) in enumerate(zip(cl, frs)):
            gset = {int(n["pitch_midi"]) for n in gt if float(n["onset_s"]) <= tc + 0.015 and float(n["offset_s"]) > tc + 0.030}
            s1c: Dict[str, Any] = {}
            Sr, _, _ = obs.infer_frame_g04s2(
                fr["v6"], fr["p_raw_db"], fr["tbcr_db"], fr["f_peak_h1"], cal48,
                cfg=cfg_ref, f3_cfg=f3_cfg, h1_is_peak=fr["h1_is_peak"], mod_band_db=fr["mod_band_db"],
                n_frames=fr["n_frames"], t_span=fr["t_span"], step1_cache=s1c, parents=par, return_meta=False,
            )
            props = []
            if model is not None and not bool(model.get("empty", True)):
                vh = np.asarray(fr["v6"], dtype=np.float64)[:, :N_B]
                s_q = max(float(np.mean(vh)), obs.SILENT_RT_THR * s_ref, 1e-300)
                Vt = np.maximum(vh / s_q, 0.0) + obs.EPS_FL
                Wb_t = par["b1"]._build_frame_w_noise(np.asarray(fr["v6"], dtype=np.float64))[:N_B] / s_q
                H_t, _ = obs._solve_h_abg_t1(
                    Vt, Wb_t, np.asarray(model["g_b"], dtype=np.float64),
                    np.asarray(model["W"], dtype=np.float64)[0], np.asarray(model["Q"], dtype=np.float64),
                    0.0, int(cfg_nmf.nmf_query_iter), use_logsum=True, lam_ls=lam_ls_p, eps_ls=float(cfg_nmf.eps_ls),
                )
                props = obs.extract_nmf_ls_proposals(H_t, tau_p, top_k=12, thr=-0.5)
            f3_sk = dataclasses.replace(cfg_hyb, family="f3kron")
            Sh, _, _ = obs.infer_frame_g04s2(
                fr["v6"], fr["p_raw_db"], fr["tbcr_db"], fr["f_peak_h1"], cal48,
                cfg=f3_sk, f3_cfg=f3_cfg, h1_is_peak=fr["h1_is_peak"], mod_band_db=fr["mod_band_db"],
                n_frames=fr["n_frames"], t_span=fr["t_span"], step1_cache=s1c, parents=par, return_meta=False,
                extra_cands=props,
            )
            sr_s, sh_s = set(Sr), set(Sh)
            tp_r += len(sr_s & gset); fp_r += len(sr_s - gset); fn_r += len(gset - sr_s)
            tp_h += len(sh_s & gset); fp_h += len(sh_s - gset); fn_h += len(gset - sh_s)
            if sr_s != sh_s:
                per_cl.append({"ci": ci, "tc": tc, "gt": sorted(gset), "ref": sorted(sr_s), "hyb": sorted(sh_s), "props": props, "s1_empty": bool(s1c.get("empty", False))})
        f1_r = 2 * tp_r / max(1, 2 * tp_r + fp_r + fn_r)
        f1_h = 2 * tp_h / max(1, 2 * tp_h + fp_h + fn_h)
        out[eid] = {"f1_ref": round(f1_r, 4), "f1_hyb": round(f1_h, 4), "diff": round(f1_h - f1_r, 4), "n_cl": len(cl), "diffs": per_cl}
    return out


def main() -> int:
    t0 = time.perf_counter()
    ev_s2 = load_mod("ev_s2_main", BR / "studies/G04_S2_representation/eval_g04_s2.py")
    ev_s2.install_audit_guard("S3_STEP0_MAIN", allow_ret_receipts=False)
    obs = load_mod("obs_s2_main", BR / "studies/G04_S2_representation/g04_s2_observer.py")
    par = obs.load_parents(verify_sha=True)
    cals = obs.build_calibrations(par)
    cal48, cal441 = cals["cal48"], cals["cal441"]
    print(f"[cal] built in {time.perf_counter()-t0:.2f}s | cal441 drel={cal441['g04s2_nmf_ls_drel']} cal48 drel={cal48['g04s2_nmf_ls_drel']}", flush=True)

    pb = json.loads((BR / "studies/G04_S2_representation/dev_run_s2b/g04_s2b_phase_b_results.json").read_text(encoding="utf-8"))
    ref_ev = json.loads((BR / "studies/G04_S2_representation/dev_run_s2b/g04_s2b_phase_b_events.json").read_text(encoding="utf-8"))

    ev_g04 = load_mod("ev_g04_main", BR / "benchmarks/G04/eval_g04_dev.py")
    helpers = load_mod("g01_ad_main", BR / "benchmarks/G01/g01_s04_adapter.py")
    items, meta_store, _ = ev_g04._build_catalog(BR, ROOT, helpers, False, False)
    tb_items = [it for it in items if it["suite"] == "G04_TB"]
    ta_trace = [it for it in items if it["suite"] == "G04_TA" and it["eid"].startswith(("M7_07", "M7_08"))]
    print(f"[items] TB={len(tb_items)} TA_trace={[x['eid'] for x in ta_trace]}", flush=True)

    all_jobs = tb_items + ta_trace
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    nw = min(8, len(all_jobs))
    buckets_j: List[List[Dict[str, Any]]] = [[] for _ in range(nw)]
    for i, it in enumerate(sorted(all_jobs, key=lambda d: (-float(d["dur_s"]), d["key"]))):
        buckets_j[i % nw].append(it)
    procs = [ctx.Process(target=_worker_tb, args=(w, buckets_j[w], cal48, cal441, {it["key"]: ref_ev[it["key"]] for it in buckets_j[w]}, out_q)) for w in range(nw)]
    for p in procs:
        p.start()

    c9 = run_c9_r0_check(ev_s2, obs, par, cal48, items, meta_store)
    print(f"[C9 R0] done in {time.perf_counter()-t0:.2f}s", flush=True)

    res_map: Dict[str, Any] = {}
    done = 0
    while done < nw:
        msg = out_q.get(timeout=600)
        if msg[0] == "ERR":
            raise RuntimeError(msg[2])
        elif msg[0] == "OK":
            res_map[msg[1]] = msg[2]
            print(f"  [OK] {msg[1]} ({time.perf_counter()-t0:.1f}s)", flush=True)
        elif msg[0] == "DONE":
            done += 1
    for p in procs:
        p.join(timeout=30)

    summary: Dict[str, Any] = {}
    for aid in ("s2_0_f3kron_ref__c12", "s2a_1_skirt__c12"):
        per_item = {}
        pb_tp = {r["arrangement_id"]: int(r["m50_snd_tp"]) for r in pb["arms"][aid]["g04_tb_per_item"]}
        pb_meta = {r["arrangement_id"]: r for r in pb["arms"][aid]["g04_tb_per_item"]}
        tot_b = collections.Counter(); tot_sub = collections.Counter(); tot_fp = collections.Counter()
        tot_sc = collections.defaultdict(collections.Counter)
        slices_b = collections.defaultdict(collections.Counter)
        slices_sub = collections.defaultdict(collections.Counter)
        slices_n = collections.defaultdict(collections.Counter)
        for it in sorted(tb_items, key=lambda d: d["eid"]):
            eid = it["eid"]; key = it["key"]
            c = classify_mix(
                eid, meta_store[key]["gt"], meta_store[key]["clusters"],
                res_map[key]["events"][aid], res_map[key]["traces"][aid]["frames"],
                res_map[key]["ora"][aid], pb_tp[eid],
            )
            per_item[eid] = c
            tot_b.update(c["buckets"]); tot_sub.update(c["sub"]); tot_fp.update(c["fp_sub"])
            for sc, d in c["by_sc"].items():
                tot_sc[sc].update(d)
            nt = f"{pb_meta[eid]['n_tracks']}trk"
            smr = "smr_T" if pb_meta[eid]["is_short_med_release"] else "smr_F"
            for sl in ("all_8", nt, smr):
                slices_b[sl].update(c["buckets"])
                slices_sub[sl].update(c["sub"])
                slices_n[sl]["gt"] += c["n_gt"]; slices_n[sl]["tp"] += c["tp"]; slices_n[sl]["fn"] += c["fn"]; slices_n[sl]["pred"] += c["n_pred"]; slices_n[sl]["fp"] += c["fp"]
        summary[aid] = {
            "per_item": per_item,
            "totals": {"buckets": dict(sorted(tot_b.items())), "sub": dict(sorted(tot_sub.items())), "fp_sub": dict(sorted(tot_fp.items())), "by_sc": {k: dict(sorted(v.items())) for k, v in sorted(tot_sc.items())}},
            "slices": {sl: {"n": dict(slices_n[sl]), "buckets": dict(sorted(slices_b[sl].items())), "sub": dict(sorted(slices_sub[sl].items()))} for sl in sorted(slices_n)},
        }

    ta_out: Dict[str, Any] = {}
    for it in ta_trace:
        key = it["key"]; eid = it["eid"]
        gt = meta_store[key]["gt"]
        ta_out[eid] = {"gt": [(int(n["pitch_midi"]), round(float(n["onset_s"]), 4), round(float(n["offset_s"]), 4)) for n in gt]}
        for aid in ("s2_0_f3kron_ref__c12", "s2a_1_skirt__c12"):
            frs = res_map[key]["traces"][aid]["frames"]
            evs = res_map[key]["events"][aid]
            interesting = [
                {k: f[k] for k in ("t", "t_s", "is_disc", "s7a_called", "s7_called", "s7a_skip_nonew", "S_solved", "S_res", "async_nov", "s7b", "s8", "active_pre", "just_restruck", "just_closed")}
                for f in frs if f["s7a_called"] or f["s7_called"] or f["S_res"] is not None or f["is_disc"] or f["just_restruck"]
            ]
            ta_out[eid][aid] = {"events": evs, "interesting": interesting[:40]}

    out_p = THIS_DIR / "step0_funnel_results.json"
    out_p.write_text(json.dumps({
        "schema": "g04_s3_step0_funnel_v1",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "blind_v4_queries_opened": 0,
        "parity_exact_0_diff": True,
        "wall_s": round(time.perf_counter() - t0, 2),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "c9_r0": c9,
        "funnel": summary,
        "ta_trace": ta_out,
    }, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p} ({out_p.stat().st_size} B, sha={sha256_file(out_p)}) in {time.perf_counter()-t0:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
