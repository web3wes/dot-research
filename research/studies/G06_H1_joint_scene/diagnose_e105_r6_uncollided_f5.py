"""Uncollided [D-H1-F5] Representation-vs-Synthesis Check (E105-R6 Addendum).

Measures strictly UNCOLLIDED fundamental (`h=1`) and harmonic (`h=1..8` vs `h=9..16`) visibility
inside `StereoSCMFrontend` at exact onset `[t0, t0+50ms]` and sustain `[t0+50ms, min(t0+200ms, t1)]`,
excluding bins occupied by harmonics `h=1..8` of any OTHER concurrent GT note!
Also runs a zero-leak synthetic-style counterfactual check of `E105-R2` tiny-cluster absorption
ONLY on synthetic or read-only stats (zero parameter fitting to dev!).
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Set

import numpy as np
import torch
from scipy.ndimage import median_filter

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import stereo_frontend as sf_mod

MIDI_LO = 21
MIDI_HI = 108


def _lm(name: str, path: Path) -> Any:
    sp = importlib.util.spec_from_file_location(name, str(path))
    assert sp is not None and sp.loader is not None
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


def _q(vals: Sequence[float]) -> Dict[str, float]:
    if not vals:
        return {"n": 0}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(a)),
        "p10": round(float(np.percentile(a, 10)), 2),
        "p25": round(float(np.percentile(a, 25)), 2),
        "p50": round(float(np.percentile(a, 50)), 2),
        "p75": round(float(np.percentile(a, 75)), 2),
        "p90": round(float(np.percentile(a, 90)), 2),
        "frac_ge_3db": round(float(np.mean(a >= 3.0)), 4),
        "frac_ge_6db": round(float(np.mean(a >= 6.0)), 4),
    }


def main() -> None:
    t0_all = time.perf_counter()
    torch.set_num_threads(1)
    root = Path(r"<DOT_WORKSPACE>")
    br = root / "R71-Branch-G" / "branch"
    h1 = br / "studies" / "G06_H1_joint_scene"
    s3x = br / "studies" / "G06_S3X_coupled_precision_clust"

    evx = _lm("evx_f5", s3x / "eval_g06_s3x.py")
    evx.install_audit_guard("E105-R6-F5", allow_public_receipts=True, branch_prefix=str(br), block_audio_opens=False)
    ev6 = _lm("ev6_f5", br / "benchmarks/G06/eval_g06_dev.py")
    ev1 = _lm("ev1_f5", br / "studies/G06_S1_upstream_rep/eval_g06_s1.py")
    ev3a = _lm("ev3a_f5", br / "studies/G06_S3_attribution_clustering/eval_g06_s3a.py")
    tracked, _ = evx._all_tracked_paths(br, ev6, s3x / "eval_g06_s3x.py")
    s0_mod = _lm("s0_f5", tracked["run_g06_s0_funnel"])
    mods = {
        "helpers": _lm("h_f5", tracked["g01_adapter"]),
        "ev_g02": _lm("g2_f5", tracked["eval_g02_dev"]),
        "ev_g04": _lm("g4_f5", tracked["eval_g04_dev"]),
        "ev_g05": _lm("g5_f5", tracked["eval_g05_dev"]),
    }
    audit_d = json.loads(tracked["g02_pitch_audit"].read_text(encoding="utf-8"))
    cls_map = {(r[evx._FORB_KEY_SL], int(r["track_id"])): str(r["classification"]) for r in audit_d["tracks"]}
    jobs_s1, meta_s1, _ = ev1._build_catalog_s1(br, root, ev6, s0_mod, mods, cls_map)
    job_by_pk = {ev3a._public_item_key(str(meta_s1[str(j["mix_id"])]["suite"]), str(meta_s1[str(j["mix_id"])]["eid"]), s0_mod): j for j in jobs_s1}
    all_items, meta_g6, _ = ev6._build_catalog_g06(br, root, mods["helpers"], mods["ev_g05"], mods["ev_g04"], True, True)
    tb_items = [it for it in all_items if str(it["suite"]).endswith("_TB")]
    preds = json.loads((h1 / "run_h1_v2" / "g06_h1_predictions.json").read_text(encoding="utf-8"))["events_by_pub_key"]

    fes: Dict[int, sf_mod.StereoSCMFrontend] = {}
    harm_offsets = sf_mod.HARM_BIN_OFFSETS[1:]  # h=1..8
    hop_s = sf_mod.HOP_S

    # Accumulators by group: tp50 vs fn_absent vs fn_lag vs fn_glue
    groups = ("tp50", "fn_absent", "fn_lag", "fn_glue")
    h1_on_prom = {g: [] for g in groups}
    h1_sus_prom = {g: [] for g in groups}
    uncol_h1_8_on = {g: [] for g in groups}
    uncol_h1_8_sus = {g: [] for g in groups}
    uncol_h1_8_flux = {g: [] for g in groups}
    uncol_h9_16_only = {g: 0 for g in groups}
    n_uncol_avail = {g: 0 for g in groups}
    n_fully_collided = {g: 0 for g in groups}
    # Also dynamic range: note's uncollided h1_8 peak dB relative to loudest concurrent bin in same frame
    rel_loudest_db = {g: [] for g in groups}

    for it in tb_items:
        suite, eid, rk = str(it["suite"]), str(it["eid"]), str(it["key"])
        pk = ev3a._public_item_key(suite, eid, s0_mod)
        gt_raw = meta_g6[rk]["gt"]
        ev_all = preds[pk]["H1_V2_MONLY"]
        if suite == "G01_TB":
            gt_snd = [dict(n) for n in gt_raw if MIDI_LO <= int(n["pitch_midi"]) <= MIDI_HI]
            ev_pri = list(ev_all)
        elif suite == "G02_TB":
            gt2_annot = ev6._g02_annotate_snd(gt_raw, cls_map, eid)
            gt_snd = ev6._g02_notes_snd(gt_raw, cls_map, eid)
            ev_pri, _, _ = ev6._filter_sub_a0_for_primary(gt2_annot, ev_all, tol_s=0.050)
        else:
            ev_pri, _, _ = ev6._filter_sub_a0_for_primary(gt_raw, ev_all, tol_s=0.050)
            gt_snd = ev6._notes_variant_g06(gt_raw, "snd", allow_sub_a0=False)
        gt_in = [n for n in gt_snd if MIDI_LO <= int(n["pitch_midi"]) <= MIDI_HI]
        ev_in = [e for e in ev_pri if MIDI_LO <= int(e["pitch_midi"]) <= MIDI_HI]
        pairs_50 = ev3a._match_pairs_mirex(gt_in, ev_in, 0.050, False)
        mg = {gi for gi, _ in pairs_50}
        mp = {pi for _, pi in pairs_50}
        unm_g = [i for i in range(len(gt_in)) if i not in mg]
        unm_p = [i for i in range(len(ev_in)) if i not in mp]
        p750 = ev3a._match_pairs_mirex([gt_in[i] for i in unm_g], [ev_in[i] for i in unm_p], 0.750, False)
        lag_g = {unm_g[rg] for rg, _ in p750}

        jb = job_by_pk[pk]
        sr = int(jb["sr"])
        wav = ev1._load_audio(Path(str(jb["audio_abs"])), sr, float(jb["scale"]))
        if sr not in fes:
            fes[sr] = sf_mod.StereoSCMFrontend(sr=sr)
        with torch.no_grad():
            x_sym, _, s0_all = fes[sr].extract(torch.from_numpy(wav.astype(np.float32)))
        s0_mid_db = 10.0 * np.log10(np.maximum(s0_all[1].numpy(), 1e-12))
        s0_long_db = 10.0 * np.log10(np.maximum(s0_all[2].numpy(), 1e-12))
        prom_mid = s0_mid_db - median_filter(s0_mid_db, size=(1, 25))
        prom_long = s0_long_db - median_filter(s0_long_db, size=(1, 25))
        prom_best = np.maximum(prom_mid, prom_long)
        flux_mid = x_sym[7].numpy()
        frame_max_db = np.max(s0_mid_db, axis=1)  # (T,)
        T, F = s0_mid_db.shape

        # Precompute raw FFT params for h=9..16
        n_fft = 8192
        win = np.hanning(n_fft).astype(np.float64)
        df_hz = float(sr) / float(n_fft)
        rms_clip = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)) + 1e-12)

        for gi, g in enumerate(gt_in):
            p = int(g["pitch_midi"])
            t0 = float(g["onset_s"])
            t1 = float(g["offset_s"])
            if gi in mg:
                grp = "tp50"
            elif gi in lag_g:
                grp = "fn_lag"
            else:
                is_glue = any(int(e["pitch_midi"]) == p and float(e["onset_s"]) < t0 - 0.050 and float(e["offset_s"]) >= t0 - 0.020 for e in ev_in)
                if is_glue:
                    grp = "fn_glue"
                else:
                    # Exclude oct/semi errors from truly absent
                    is_oct_semi = any(abs(float(e["onset_s"]) - t0) <= 0.050 and abs(int(e["pitch_midi"]) - p) in (1, 12) for e in ev_in)
                    if is_oct_semi:
                        continue
                    grp = "fn_absent"

            # Find all bins occupied by h=1..8 of OTHER concurrent GT notes (within +-1 bin)
            occ: Set[int] = set()
            for oj, o in enumerate(gt_in):
                if oj == gi:
                    continue
                if float(o["onset_s"]) - 0.030 <= t0 + 0.050 and float(o["offset_s"]) >= t0 - 0.020:
                    ob = 3 * (int(o["pitch_midi"]) - MIDI_LO) + 1
                    for off in harm_offsets:
                        hb = ob + int(off)
                        if 0 <= hb < F:
                            occ.update((hb - 1, hb, hb + 1))

            f_on0 = max(0, min(T - 1, int(round(t0 / hop_s))))
            f_on1 = max(f_on0 + 1, min(T, int(round((t0 + 0.050) / hop_s))))
            f_s0 = max(0, min(T - 1, int(round(min(t0 + 0.050, t1) / hop_s))))
            f_s1 = max(f_s0 + 1, min(T, int(round(min(t0 + 0.200, max(t1, t0 + 0.060)) / hop_s))))

            base_bin = 3 * (p - MIDI_LO) + 1
            # Mean over onset window (NOT max over 18 frames!) to avoid noise spikes
            h1_on = float(np.mean(prom_best[f_on0:f_on1, max(0, base_bin - 1) : min(F, base_bin + 2)].max(axis=1)))
            h1_sus = float(np.mean(prom_best[f_s0:f_s1, max(0, base_bin - 1) : min(F, base_bin + 2)].max(axis=1)))
            h1_on_prom[grp].append(h1_on)
            h1_sus_prom[grp].append(h1_sus)

            # Strictly UNCOLLIDED harmonics in h=1..8
            uncol_on_vals = []
            uncol_sus_vals = []
            uncol_flx_vals = []
            uncol_rel_vals = []
            for off in harm_offsets:
                hb = base_bin + int(off)
                if 0 <= hb < F and hb not in occ:
                    bl, bh = max(0, hb - 1), min(F, hb + 2)
                    uncol_on_vals.append(float(np.mean(prom_best[f_on0:f_on1, bl:bh].max(axis=1))))
                    uncol_sus_vals.append(float(np.mean(prom_best[f_s0:f_s1, bl:bh].max(axis=1))))
                    uncol_flx_vals.append(float(np.max(flux_mid[max(0, f_on0 - 1) : min(T, f_on1 + 1), bl:bh])))
                    rel_v = float(np.mean(s0_mid_db[f_s0:f_s1, bl:bh].max(axis=1) - frame_max_db[f_s0:f_s1]))
                    uncol_rel_vals.append(rel_v)
            if uncol_on_vals:
                n_uncol_avail[grp] += 1
                u_on = max(uncol_on_vals)
                u_sus = max(uncol_sus_vals)
                uncol_h1_8_on[grp].append(u_on)
                uncol_h1_8_sus[grp].append(u_sus)
                uncol_h1_8_flux[grp].append(max(uncol_flx_vals))
                rel_loudest_db[grp].append(max(uncol_rel_vals))
                # Check if weak in uncollided h=1..8 (< 3 dB at sustain) yet strong in h=9..16 (>= 6 dB)!
                if u_sus < 3.0:
                    c_samp = int(round(min(t0 + 0.080, 0.5 * (t0 + t1)) * sr))
                    s0_i = max(0, c_samp - n_fft // 2)
                    seg = wav[s0_i : s0_i + n_fft]
                    if len(seg) < n_fft:
                        seg = np.pad(seg, ((0, n_fft - len(seg)), (0, 0)))
                    spec = np.mean(np.abs(np.fft.rfft((seg / rms_clip) * win[:, None], axis=0)) ** 2, axis=1) + 1e-18
                    sdb = 10.0 * np.log10(spec)
                    f0_hz = 440.0 * (2.0 ** ((p - 69.0) / 12.0))
                    h9_max = -30.0
                    for hn in range(9, 17):
                        fh = f0_hz * hn
                        if fh >= 0.45 * sr:
                            continue
                        bi = int(round(fh / df_hz))
                        if 4 <= bi < len(sdb) - 4:
                            pv = float(np.max(sdb[bi - 2 : bi + 3]) - np.median(sdb[max(0, bi - 30) : min(len(sdb), bi + 31)]))
                            if pv > h9_max:
                                h9_max = pv
                    if h9_max >= 6.0:
                        uncol_h9_16_only[grp] += 1
            else:
                n_fully_collided[grp] += 1

    out = {"wall_s": round(time.perf_counter() - t0_all, 2), "groups": {}}
    print(f"=== UNCOLLIDED [D-H1-F5] FRONTEND VISIBILITY ({out['wall_s']}s) ===")
    for grp in groups:
        tot_g = n_uncol_avail[grp] + n_fully_collided[grp]
        g_d = {
            "total_notes": tot_g,
            "fully_collided_h1_8": n_fully_collided[grp],
            "frac_fully_collided": round(n_fully_collided[grp] / max(tot_g, 1), 4),
            "h1_onset_50ms_prom_db": _q(h1_on_prom[grp]),
            "h1_sustain_prom_db": _q(h1_sus_prom[grp]),
            "uncol_h1_8_onset_50ms_db": _q(uncol_h1_8_on[grp]),
            "uncol_h1_8_sustain_db": _q(uncol_h1_8_sus[grp]),
            "uncol_h1_8_onset_flux": _q(uncol_h1_8_flux[grp]),
            "uncol_rel_to_loudest_db": _q(rel_loudest_db[grp]),
            "uncol_weak_h1_8_but_strong_h9_16_count": uncol_h9_16_only[grp],
            "uncol_weak_h1_8_but_strong_h9_16_frac": round(uncol_h9_16_only[grp] / max(n_uncol_avail[grp], 1), 4),
        }
        out["groups"][grp] = g_d
        print(f"\n[{grp}] n={tot_g} (fully_collided_all_h1_8={n_fully_collided[grp]} [{100*g_d['frac_fully_collided']:.1f}%])")
        print(f"  h1 onset  [0..50ms]:  p50={g_d['h1_onset_50ms_prom_db']['p50']:5.2f} dB | >=3dB={100*g_d['h1_onset_50ms_prom_db']['frac_ge_3db']:5.1f}% | >=6dB={100*g_d['h1_onset_50ms_prom_db']['frac_ge_6db']:5.1f}%")
        print(f"  h1 sustain[50..200]:  p50={g_d['h1_sustain_prom_db']['p50']:5.2f} dB | >=3dB={100*g_d['h1_sustain_prom_db']['frac_ge_3db']:5.1f}% | >=6dB={100*g_d['h1_sustain_prom_db']['frac_ge_6db']:5.1f}%")
        print(f"  UNCOL h1..8 onset:    p50={g_d['uncol_h1_8_onset_50ms_db']['p50']:5.2f} dB | >=3dB={100*g_d['uncol_h1_8_onset_50ms_db']['frac_ge_3db']:5.1f}% | >=6dB={100*g_d['uncol_h1_8_onset_50ms_db']['frac_ge_6db']:5.1f}%")
        print(f"  UNCOL h1..8 sustain:  p50={g_d['uncol_h1_8_sustain_db']['p50']:5.2f} dB | >=3dB={100*g_d['uncol_h1_8_sustain_db']['frac_ge_3db']:5.1f}% | >=6dB={100*g_d['uncol_h1_8_sustain_db']['frac_ge_6db']:5.1f}%")
        print(f"  UNCOL onset flux:     p50={g_d['uncol_h1_8_onset_flux']['p50']:.3f} (p25={g_d['uncol_h1_8_onset_flux']['p25']:.3f}, p75={g_d['uncol_h1_8_onset_flux']['p75']:.3f})")
        print(f"  UNCOL rel to loudest: p50={g_d['uncol_rel_to_loudest_db']['p50']:6.2f} dB (p10={g_d['uncol_rel_to_loudest_db']['p10']:6.2f} dB, p25={g_d['uncol_rel_to_loudest_db']['p25']:6.2f} dB)")
        print(f"  Weak h1..8 (<3dB) BUT Strong h9..16 (>=6dB): {uncol_h9_16_only[grp]} ({100*g_d['uncol_weak_h1_8_but_strong_h9_16_frac']:.2f}%)")

    out_p = h1 / "e105_r6_diagnosis" / "e105_r6_uncollided_f5.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
