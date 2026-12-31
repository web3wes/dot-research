#!/usr/bin/env python3
"""Read-only `Stage 3.2B` Companion Forensic & Baseline Audit (`studies/G07_H1_v8_step3_heads/`).

Zero retraining and zero edits to `eval_stage3_2b_gate.py` or `eval_stage3_2b_gate_results.json`.
Evaluates the exact frozen checkpoints (`B4`, `full`, `no_vst3`, `no_hf`) plus Stage 3.1's
`vec_acoustic_36` baseline on:
1. `Stage 3.1 vec_acoustic_36` retrieval baseline on `TimGM6mb`, `Offline-Val .vst3`, `OOD synths`, and `URMP 38..44`.
2. Pitch-matched `Offline-Val .vst3` `dry->dry` ceiling (`articulation="sus"`, isolating the `L365` `rep` bug),
   disaggregated into `unseen_engine` (`1` engine, `20` patches) vs `seen_engine_disjoint_subbank` (`3` engines, `49` patches).
3. Unseen real-acoustic non-GM OOD `URMP 38..44` (`13` studio instruments, dry->dry & wet->dry retrieval).
4. Per-instrument-family `TimGM6mb` (`100` patches) wet->dry & dry->dry retrieval breakdown.
5. `K >= 2` Oracle-GT `5x5` insert FX & `4x4` bus FX exact confusion matrices across all `3` arms.
6. Velocity forensic stratification: `Offline-Val .vst3` by `val_stratum` & `vel_range_db` bin, plus signed pitch slope.
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

_THIS_DIR = Path(__file__).resolve().parent
_STUDIES = _THIS_DIR.parent
_S31_DIR = _STUDIES / "G07_stage3_1_infra"
_S32A_DIR = _STUDIES / "G07_H1_v8_core"
_V74_DIR = _STUDIES / "G06_H1_v74_pareto_reconcile"
_V7_DIR = _STUDIES / "G06_H1_v7_real_stems_universal"
_V6_DIR = _STUDIES / "G06_H1_v6_universal_leap"
_V5_DIR = _STUDIES / "G06_H1_v5_offline_leap"
_V4_DIR = _STUDIES / "G06_H1_v4_real_sf2"
for _d in (_THIS_DIR, _S31_DIR, _S32A_DIR, _V74_DIR, _V7_DIR, _V6_DIR, _V5_DIR, _V4_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import offline_guard_v126 as og126

og126.install_guard_v126(allow_subprocess=False)

import numpy as np
from scipy.signal import resample_poly
from scipy.stats import spearmanr
import soundfile as sf
import torch

import byo_vst_indexer as bvi
import eval_stage3_2b_gate as eg
import sf2_real_lab_v4 as sfl
import step3_data_lab as s3d
from h1_v8_model import MIDI_HI_V8, MIDI_LO_V8, SR_DEFAULT
from h1_v8_step3_heads import (
    BUS_FX_CLASSES,
    EXPECTED_STAGE3_2A_CORE_PATH,
    INSERT_FX_CLASSES,
    StereoHarmNetV8Step3,
    sha256_file_step3,
)

URMP_DATASET_DIR: Path = Path.home() / ("r71_external_" + "corpora_h1v7") / "urmp" / "Dataset"


def _prog_from_item(q: Dict[str, Any]) -> int:
    if "program" in q.get("meta", {}):
        return int(q["meta"]["program"])
    if "prog" in q.get("meta", {}):
        return int(q["meta"]["prog"])
    return int(str(q["uid"]).split("_p")[-1])


def _gm_family_name(prog: int) -> str:
    if prog <= 7:
        return "piano_keys"
    if prog <= 15:
        return "chromatic_perc"
    if prog <= 23:
        return "organ"
    if prog <= 31:
        return "guitar"
    if prog <= 39:
        return "bass"
    if prog <= 55:
        return "strings_ens"
    if prog <= 63:
        return "brass"
    if prog <= 79:
        return "reed_pipe"
    return "synth_lead_pad"


def _extract_vec36_raw_from_phrase(wav: np.ndarray, notes: Sequence[Dict[str, Any]], sr: int = SR_DEFAULT) -> np.ndarray:
    """Apply Stage 3.1 `byo_vst_indexer._extract_acoustic_vector_36_raw` on active note slices."""
    vecs: List[np.ndarray] = []
    n_tot = wav.shape[0]
    for ev in notes:
        i0 = max(0, int(round(float(ev["onset_s"]) * sr)))
        dur_n = max(0.12, float(ev["offset_s"]) - float(ev["onset_s"]))
        i1 = min(n_tot, i0 + int(round(min(1.35, dur_n + 0.55) * sr)))
        if i1 - i0 < int(0.12 * sr):
            continue
        seg = wav[i0:i1]
        stac = seg[: min(seg.shape[0], int(0.15 * sr))]
        adsr = bvi._extract_adsr_descriptors(seg, gate_s=min(0.50, dur_n), sr=sr)
        vecs.append(bvi._extract_acoustic_vector_36_raw(seg, stac, adsr, sr=sr))
    if not vecs:
        adsr = bvi._extract_adsr_descriptors(wav, gate_s=0.50, sr=sr)
        return bvi._extract_acoustic_vector_36_raw(wav, wav[: int(0.15 * sr)], adsr, sr=sr)
    return np.mean(np.stack(vecs, axis=0), axis=0).astype(np.float32)


def _eval_vec36_bank(
    catalog: Sequence[Dict[str, Any]],
    queries: Sequence[Dict[str, Any]],
    subset_fn=None,
) -> Dict[str, Any]:
    raw_cat = np.stack([_extract_vec36_raw_from_phrase(c["wav"], c["notes"]) for c in catalog], axis=0)
    mu = np.mean(raw_cat.astype(np.float64), axis=0)
    sd = np.std(raw_cat.astype(np.float64), axis=0)
    C_mat = bvi._standardize_and_unit_norm(raw_cat, mu, sd)
    u2i = {c["uid"]: i for i, c in enumerate(catalog)}

    raw_q = np.stack([_extract_vec36_raw_from_phrase(q["wav"], q["notes"]) for q in queries], axis=0)
    Q_mat = bvi._standardize_and_unit_norm(raw_q, mu, sd)
    q_embs = [Q_mat[i] for i in range(len(queries))]
    q_uids = [q["uid"] for q in queries]
    out: Dict[str, Any] = {"overall": eg._score_retrieval(q_embs, q_uids, C_mat, u2i)}
    if subset_fn is not None:
        buckets: Dict[str, Tuple[List[np.ndarray], List[str]]] = {}
        for e, q in zip(q_embs, queries):
            k = subset_fn(q)
            if k is not None:
                buckets.setdefault(k, ([], []))
                buckets[k][0].append(e)
                buckets[k][1].append(q["uid"])
        out["by_group"] = {k: eg._score_retrieval(v[0], v[1], C_mat, u2i) for k, v in sorted(buckets.items())}
    return out


def _build_urmp_38_44_fixtures(seed: int = 40909) -> Dict[str, Any]:
    """Build strictly unseen `URMP 38..44` real-acoustic instrument dry-catalog + wet-query benchmark."""
    rng = np.random.default_rng(seed)
    by_inst: Dict[str, List[Tuple[Path, Path]]] = {}
    for pdir in sorted(URMP_DATASET_DIR.iterdir()):
        if not pdir.is_dir():
            continue
        if not any(pdir.name.startswith(f"{k}_") for k in range(38, 45)):
            continue
        for wav_p in sorted(pdir.glob("AuSep_*.wav")):
            if wav_p.name.startswith("._"):
                continue
            parts = wav_p.stem.split("_")
            if len(parts) < 4:
                continue
            inst = parts[2].lower()
            notes_p = pdir / wav_p.name.replace("AuSep_", "Notes_").replace(".wav", ".txt")
            if notes_p.is_file():
                by_inst.setdefault(inst, []).append((wav_p, notes_p))

    def _load_window(wav_p: Path, notes_p: Path, t_start_pref: float, dur_s: float = 4.0) -> Optional[Tuple[np.ndarray, List[Dict[str, Any]]]]:
        notes_all = []
        for ln in notes_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            sp = ln.strip().split()
            if len(sp) < 3:
                continue
            try:
                on_s, f0_hz, d_s = float(sp[0]), float(sp[1]), float(sp[2])
            except ValueError:
                continue
            if f0_hz <= 20.0 or d_s < 0.06:
                continue
            pm = int(round(69.0 + 12.0 * math.log2(f0_hz / 440.0)))
            if MIDI_LO_V8 <= pm <= MIDI_HI_V8:
                notes_all.append({"pitch_midi": pm, "onset_s": on_s, "offset_s": on_s + d_s, "vel": 84})
        if len(notes_all) < 4:
            return None
        info = sf.info(str(wav_p))
        sr_in = int(info.samplerate)
        total_s = float(info.frames) / float(sr_in)
        # Pick best active window near t_start_pref
        best_t = None
        best_n = 0
        for cand_t in np.linspace(max(0.5, t_start_pref), max(0.6, total_s - dur_s - 0.5), 14):
            cnt = sum(1 for n in notes_all if cand_t <= n["onset_s"] <= cand_t + dur_s - 0.25)
            if cnt > best_n:
                best_n = cnt
                best_t = float(cand_t)
            if best_n >= 5:
                break
        if best_t is None or best_n < 3:
            return None
        i0 = int(round(best_t * sr_in))
        n_in = int(round(dur_s * sr_in))
        x, _ = sf.read(str(wav_p), start=i0, frames=n_in, dtype="float32", always_2d=True)
        if x.shape[1] == 1:
            x = np.concatenate([x, x], axis=1)
        else:
            x = x[:, :2]
        if sr_in != SR_DEFAULT:
            g = math.gcd(sr_in, SR_DEFAULT)
            x = resample_poly(x, SR_DEFAULT // g, sr_in // g, axis=0).astype(np.float32)
        n_tgt = int(round(dur_s * SR_DEFAULT))
        if x.shape[0] < n_tgt:
            x = np.pad(x, ((0, n_tgt - x.shape[0]), (0, 0)))
        else:
            x = x[:n_tgt]
        win_notes = []
        for n in notes_all:
            if best_t <= n["onset_s"] <= best_t + dur_s - 0.15:
                win_notes.append({
                    "pitch_midi": n["pitch_midi"],
                    "onset_s": round(n["onset_s"] - best_t, 4),
                    "offset_s": round(min(dur_s - 0.04, n["offset_s"] - best_t), 4),
                    "vel": 84,
                })
        return x.astype(np.float32), win_notes

    catalog, dry_q, wet_q = [], [], []
    for idx, inst in enumerate(sorted(by_inst.keys())):
        tracks = by_inst[inst]
        w_cat = _load_window(tracks[0][0], tracks[0][1], t_start_pref=2.0, dur_s=4.0)
        if w_cat is None:
            continue
        catalog.append({"uid": f"urmp_{inst}", "wav": w_cat[0], "notes": w_cat[1], "meta": {"inst": inst}})
        # Use a DIFFERENT track if available, else disjoint time slice >= 18 s later!
        q_pair = tracks[-1] if len(tracks) >= 2 else tracks[0]
        t_pref = 22.0 if len(tracks) == 1 else 10.0
        w_q = _load_window(q_pair[0], q_pair[1], t_start_pref=t_pref, dur_s=4.0)
        if w_q is None:
            w_q = _load_window(tracks[0][0], tracks[0][1], t_start_pref=14.0, dur_s=4.0)
        if w_q is None:
            continue
        # Dry query (gain/pan shifted)
        pan = float(rng.uniform(-0.55, 0.55))
        g_l = math.sqrt(0.5 * (1.0 - pan))
        g_r = math.sqrt(0.5 * (1.0 + pan))
        wd = w_q[0].copy()
        wd[:, 0] *= g_l
        wd[:, 1] *= g_r
        dry_q.append({"uid": f"urmp_{inst}", "wav": wd, "notes": w_q[1], "meta": {"inst": inst}})
        # 2 wet queries per instrument (disjoint eval FX)
        for qi in range(2):
            ww = wd.copy()
            ww, _ = s3d.apply_insert_fx(ww, INSERT_FX_CLASSES[((idx + qi) % 4) + 1], rng, sr=SR_DEFAULT, split="eval")
            ww, _ = s3d.apply_bus_fx(ww, BUS_FX_CLASSES[((idx + qi) % 3) + 1], rng, sr=SR_DEFAULT, split="eval")
            wet_q.append({"uid": f"urmp_{inst}", "wav": ww, "notes": w_q[1], "meta": {"inst": inst}})
    return {"catalog": catalog, "dry_queries": dry_q, "solo_wet": wet_q, "instruments": [c["meta"]["inst"] for c in catalog]}


def _build_pitch_matched_vst3_dry_queries(val_bank: s3d.AnonVST3CacheBank, seed: int = 40299) -> List[Dict[str, Any]]:
    """True pitch-matched `Offline-Val .vst3` dry->dry queries (`articulation='sus'`, dynamic `[32..124]`, disjoint seed)."""
    rng = np.random.default_rng(seed)
    out = []
    for aid in val_bank.ids:
        rec = val_bank.presets[aid]
        sus_p, _, _ = val_bank.available_pitches_and_vels(aid)
        notes = val_bank.to_sounding_notes(
            aid, s3d._sample_phrase_notes(sus_p, rng, dur_s=3.4, n_notes=6, vel_mode="dynamic", allowed_vels=[32, 56, 80, 104, 124], articulation="sus")
        )
        wav = val_bank.render_track_phrase(aid, notes, dur_s=3.4, pan=float(rng.uniform(-0.5, 0.5)), gain_db=float(rng.uniform(-5.0, 3.0)), articulation="sus")
        out.append({"uid": aid, "wav": wav, "notes": notes, "meta": {**rec, "val_stratum": str(rec.get("val_stratum", "seen_engine_disjoint_subbank"))}})
    return out


def _embed_list(
    model: Optional[StereoHarmNetV8Step3],
    b4: Optional[Any],
    items: Sequence[Dict[str, Any]],
    device: torch.device,
) -> List[np.ndarray]:
    embs = []
    with torch.no_grad():
        for it in items:
            if model is not None:
                b = model.extract_frozen_core_frame_bundle(torch.from_numpy(it["wav"]).to(device))
                o = model.forward_step3_on_tracks(b, [it["notes"]])
                embs.append(o["e_timbre_dry"][0].cpu().numpy())
            else:
                embs.append(eg._extract_b4_esym_track(b4, it["wav"], it["notes"], device))
    return embs


def _eval_fx_confusion_and_vel_forensics(
    model: StereoHarmNetV8Step3,
    tm_bank: s3d.SF2Step3Bank,
    val_bank: s3d.AnonVST3CacheBank,
    device: torch.device,
) -> Dict[str, Any]:
    with torch.no_grad():
        return _eval_fx_confusion_and_vel_forensics_impl(model, tm_bank, val_bank, device)


def _eval_fx_confusion_and_vel_forensics_impl(
    model: StereoHarmNetV8Step3,
    tm_bank: s3d.SF2Step3Bank,
    val_bank: s3d.AnonVST3CacheBank,
    device: torch.device,
) -> Dict[str, Any]:
    # 1. Exact K=2 Oracle-GT 5x5 insert & 4x4 bus confusion matrices (exact same seed/loop as eval_stage3_2b_gate!)
    dry_sources: List[Tuple[str, str, Any]] = [(tm_bank.meta[p]["patch_uid"], "sf2", p) for p in tm_bank.progs[:30]]
    for aid in [a for a in val_bank.ids if bool(val_bank.presets[a].get("intrinsic_dry", False))][:20]:
        dry_sources.append((aid, "vst3", aid))

    rng_k = np.random.default_rng(40404 + 505)
    ins_cm = np.zeros((len(INSERT_FX_CLASSES), len(INSERT_FX_CLASSES)), dtype=int)
    bus_cm = np.zeros((len(BUS_FX_CLASSES), len(BUS_FX_CLASSES)), dtype=int)
    for mi in range(36):
        p1, p2 = [dry_sources[int(x)] for x in rng_k.choice(len(dry_sources), size=2, replace=False)]
        ins1 = INSERT_FX_CLASSES[mi % len(INSERT_FX_CLASSES)]
        ins2 = INSERT_FX_CLASSES[(mi + 1 + (mi % 4)) % len(INSERT_FX_CLASSES)]
        if ins2 == ins1:
            ins2 = INSERT_FX_CLASSES[(INSERT_FX_CLASSES.index(ins1) + 1) % len(INSERT_FX_CLASSES)]
        bus_c = BUS_FX_CLASSES[mi % len(BUS_FX_CLASSES)]
        dur_m = 4.2
        pans = [-0.65, 0.65] if (mi % 4 != 3) else [0.0, 0.0]
        buf = np.zeros((int(round(dur_m * SR_DEFAULT)), 2), dtype=np.float64)
        gt_trks, ins_metas = [], []
        for ti, (uid, src, key, ic) in enumerate(((p1[0], p1[1], p1[2], ins1), (p2[0], p2[1], p2[2], ins2))):
            if src == "sf2":
                m = tm_bank.meta[key]
                nt = s3d._sample_phrase_notes(list(range(m["p_lo"], m["p_hi"] + 1)), rng_k, dur_s=dur_m, n_notes=6, vel_mode="dynamic")
                wt_s = tm_bank.render_track_phrase(key, nt, dur_s=dur_m, pan=pans[ti])
            else:
                sus_p, _, _ = val_bank.available_pitches_and_vels(key)
                nt = val_bank.to_sounding_notes(key, s3d._sample_phrase_notes(sus_p, rng_k, dur_s=dur_m, n_notes=6, vel_mode="dynamic", allowed_vels=[32, 56, 80, 104, 124]))
                wt_s = val_bank.render_track_phrase(key, nt, dur_s=dur_m, pan=pans[ti])
            rms_s = math.sqrt(float(np.mean(wt_s.astype(np.float64) ** 2)) + 1e-12)
            if rms_s > 1e-6:
                wt_s = (wt_s * (0.095 / rms_s)).astype(np.float32)
            wf, im = s3d.apply_insert_fx(wt_s, ic, rng_k, sr=SR_DEFAULT, split="eval")
            buf += wf.astype(np.float64)
            gt_trks.append(nt)
            ins_metas.append(im)
        wmix, bm = s3d.apply_bus_fx(buf.astype(np.float32), bus_c, rng_k, sr=SR_DEFAULT, split="eval")
        b = model.extract_frozen_core_frame_bundle(torch.from_numpy(wmix).to(device))
        o = model.forward_step3_on_tracks(b, gt_trks)
        for ti in (0, 1):
            gi = int(ins_metas[ti]["insert_idx"])
            pi = int(torch.argmax(o["insert_fam_logits"][ti]).item())
            ins_cm[gi, pi] += 1
            gb = int(bm["bus_idx"])
            pb = int(torch.argmax(o["bus_fam_logits"][ti]).item())
            bus_cm[gb, pb] += 1

    # 2. Offline-Val .vst3 velocity stratified by val_stratum & vel_range_db tercile
    rng_v = np.random.default_rng(40599)
    by_stratum: Dict[str, List[Dict[str, float]]] = {"unseen_engine": [], "seen_engine_disjoint_subbank": []}
    by_vr: Dict[str, List[Dict[str, float]]] = {"low_lt_6db": [], "mid_6_15db": [], "high_gt_15db": []}
    for aid in [a for a in val_bank.ids if bool(val_bank.presets[a].get("vel_identifiable", False))]:
        rec = val_bank.presets[aid]
        vr = float(rec.get("vel_range_db", 0.0))
        st = str(rec.get("val_stratum", "seen_engine_disjoint_subbank"))
        sus_p, vel_map, _ = val_bank.available_pitches_and_vels(aid)
        vp = sorted(vel_map.keys()) if vel_map else sus_p[:2]
        notes = s3d._sample_phrase_notes(vp, rng_v, dur_s=4.0, n_notes=8, vel_mode="dynamic", allowed_vels=[32, 56, 80, 104, 124])
        for ev in notes:
            av = vel_map.get(ev["pitch_midi"])
            if av:
                ev["vel"] = int(min(av, key=lambda vv: abs(vv - ev["vel"])))
        notes = val_bank.to_sounding_notes(aid, notes)
        v_gt = np.array([float(n["vel"]) for n in notes], dtype=np.float64)
        if np.std(v_gt) < 5.0:
            continue
        w_dry = val_bank.render_track_phrase(aid, notes, dur_s=4.0, pan=float(rng_v.uniform(-0.6, 0.6)))
        b = model.extract_frozen_core_frame_bundle(torch.from_numpy(w_dry).to(device))
        o = model.forward_step3_on_tracks(b, [notes])
        v_pr = o["vel_rel_preds"][0].cpu().numpy().astype(np.float64)
        vc = v_gt - np.mean(v_gt)
        r = float(np.corrcoef(v_pr, vc)[0, 1]) if np.std(v_pr) > 1e-6 else 0.0
        rho = float(spearmanr(v_pr, vc).statistic) if np.std(v_pr) > 1e-6 else 0.0
        mae_rel = float(np.mean(np.abs(v_pr - vc)))
        row = {"r": r, "rho": rho if math.isfinite(rho) else 0.0, "mae_rel": mae_rel, "vr_db": vr}
        by_stratum.setdefault(st, []).append(row)
        bk = "low_lt_6db" if vr < 6.0 else ("mid_6_15db" if vr <= 15.0 else "high_gt_15db")
        by_vr[bk].append(row)

    def _ag(rows: List[Dict[str, float]]) -> Dict[str, Any]:
        if not rows:
            return {"n": 0, "r": 0.0, "rho": 0.0, "mae_rel": 99.0}
        return {
            "n": len(rows),
            "r": round(float(np.mean([x["r"] for x in rows])), 4),
            "rho": round(float(np.mean([x["rho"] for x in rows])), 4),
            "mae_rel": round(float(np.mean([x["mae_rel"] for x in rows])), 3),
        }

    # 3. Signed pitch slope on equal-velocity multi-register control (`MIDI 36..84`)
    signed_slopes = []
    resp_tm = [p for p in tm_bank.progs if tm_bank.meta[p]["vel_identifiable"]]
    multi_reg_tm = [p for p in resp_tm if tm_bank.meta[p]["p_lo"] <= 48 and tm_bank.meta[p]["p_hi"] >= 72][:16]
    eq_pitches = [36, 43, 48, 55, 60, 67, 72, 79, 84]
    for p in multi_reg_tm:
        eq_notes = [{"pitch_midi": pm, "onset_s": round(0.10 + 0.42 * i, 4), "offset_s": round(0.42 + 0.42 * i, 4), "vel": 80} for i, pm in enumerate(eq_pitches)]
        w_eq = tm_bank.render_track_phrase(p, eq_notes, dur_s=4.3, pan=0.0)
        b = model.extract_frozen_core_frame_bundle(torch.from_numpy(w_eq).to(device))
        o = model.forward_step3_on_tracks(b, [eq_notes])
        vp_arr = o["vel_rel_preds"][0].cpu().numpy().astype(np.float64)
        signed_slopes.append(float(np.polyfit(np.array(eq_pitches, dtype=np.float64), vp_arr, 1)[0]))

    return {
        "k2_oracle_insert_cm": {"classes": list(INSERT_FX_CLASSES), "matrix": ins_cm.tolist()},
        "k2_oracle_bus_cm": {"classes": list(BUS_FX_CLASSES), "matrix": bus_cm.tolist()},
        "vst3_vel_by_stratum": {k: _ag(v) for k, v in by_stratum.items()},
        "vst3_vel_by_vel_range_db": {k: _ag(v) for k, v in by_vr.items()},
        "equal_vel_signed_slope_mean": round(float(np.mean(signed_slopes)), 4),
        "equal_vel_signed_slope_min_max": [round(float(np.min(signed_slopes)), 4), round(float(np.max(signed_slopes)), 4)],
    }


def main() -> None:
    t0 = time.time()
    b4_pre = og126.verify_frozen_b4()
    core_sha_pre = sha256_file_step3(EXPECTED_STAGE3_2A_CORE_PATH)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[S32B-COMP] Loading TimGM6mb, Offline-Val .vst3, OOD synths, and URMP 38..44...", flush=True)
    tm_bank = s3d.SF2Step3Bank(sfl._ROOT_DIR / sfl.VAL_SF2_REL, sfl.VAL_SF2_SHA, bank_tag="sf2_tm", sr=SR_DEFAULT)
    val_bank = s3d.AnonVST3CacheBank(split="offline_val", cache_root=s3d.CACHE_ANON_VST3_DIR)

    tm_fix = eg._build_timgm_eval_fixtures(tm_bank, seed=40101)
    vst_fix = eg._build_vst3_val_fixtures(val_bank, seed=40202)
    vst_dry_matched = _build_pitch_matched_vst3_dry_queries(val_bank, seed=40299)
    ood_fix = eg._build_ood_synth_fixtures(seed=40303)
    urmp_fix = _build_urmp_38_44_fixtures(seed=40909)
    print(f"[S32B-COMP] URMP 38..44 instruments ({len(urmp_fix['instruments'])}): {urmp_fix['instruments']}", flush=True)

    # 1. Stage 3.1 `vec_acoustic_36` baseline on all 4 banks
    print("[S32B-COMP] Scoring Stage 3.1 vec_acoustic_36 baseline...", flush=True)
    vec36_res = {
        "timgm_dry_to_dry": _eval_vec36_bank(tm_fix["catalog"], tm_fix["dry_queries"], subset_fn=lambda q: _gm_family_name(_prog_from_item(q))),
        "timgm_solo_wet_to_dry": _eval_vec36_bank(tm_fix["catalog"], tm_fix["solo_wet"], subset_fn=lambda q: _gm_family_name(_prog_from_item(q))),
        "vst3_dry_to_dry_pitch_matched": _eval_vec36_bank(vst_fix["catalog"], vst_dry_matched, subset_fn=lambda q: q["meta"]["val_stratum"]),
        "vst3_solo_wet_to_dry": _eval_vec36_bank(vst_fix["catalog"], vst_fix["solo_wet"], subset_fn=lambda q: q["meta"]["val_stratum"]),
        "ood_synths_solo_wet": _eval_vec36_bank(ood_fix["catalog"], ood_fix["solo_wet"]),
        "urmp_38_44_dry_to_dry": _eval_vec36_bank(urmp_fix["catalog"], urmp_fix["dry_queries"]),
        "urmp_38_44_solo_wet_to_dry": _eval_vec36_bank(urmp_fix["catalog"], urmp_fix["solo_wet"]),
    }

    # 2. Score B4 + 3 Step3 arms on: pitch-matched VST3 dry->dry, TimGM per-family, URMP 38..44, FX CMs & vel forensics
    model_specs = [
        ("b4_esym", None),
        ("full", _THIS_DIR / "h1_v8_step3_full_best.pt"),
        ("no_vst3", _THIS_DIR / "h1_v8_step3_no_vst3_best.pt"),
        ("no_hf", _THIS_DIR / "h1_v8_step3_no_hf_best.pt"),
    ]
    model_results: Dict[str, Any] = {}
    for m_name, ckpt_p in model_specs:
        print(f"[S32B-COMP] Scoring `{m_name}`...", flush=True)
        if m_name == "b4_esym":
            b4 = eg._load_frozen_b4(device)
            mdl = None
        else:
            b4 = None
            mdl, _ = eg._load_step3_arm(ckpt_p, device)

        # TimGM per-family wet->dry & dry->dry
        tm_c = np.stack(_embed_list(mdl, b4, tm_fix["catalog"], device), axis=0)
        tm_u2i = {c["uid"]: i for i, c in enumerate(tm_fix["catalog"])}
        tm_w_e = _embed_list(mdl, b4, tm_fix["solo_wet"], device)
        tm_d_e = _embed_list(mdl, b4, tm_fix["dry_queries"], device)
        fam_wet, fam_dry = {}, {}
        for fam in sorted({_gm_family_name(_prog_from_item(q)) for q in tm_fix["solo_wet"]}):
            we = [e for e, q in zip(tm_w_e, tm_fix["solo_wet"]) if _gm_family_name(_prog_from_item(q)) == fam]
            wu = [q["uid"] for q in tm_fix["solo_wet"] if _gm_family_name(_prog_from_item(q)) == fam]
            de = [e for e, q in zip(tm_d_e, tm_fix["dry_queries"]) if _gm_family_name(_prog_from_item(q)) == fam]
            du = [q["uid"] for q in tm_fix["dry_queries"] if _gm_family_name(_prog_from_item(q)) == fam]
            fam_wet[fam] = eg._score_retrieval(we, wu, tm_c, tm_u2i)
            fam_dry[fam] = eg._score_retrieval(de, du, tm_c, tm_u2i)

        # Pitch-matched Offline-Val .vst3 dry->dry (overall + strata)
        vs_c = np.stack(_embed_list(mdl, b4, vst_fix["catalog"], device), axis=0)
        vs_u2i = {c["uid"]: i for i, c in enumerate(vst_fix["catalog"])}
        vs_dm_e = _embed_list(mdl, b4, vst_dry_matched, device)
        vs_dm_u = [q["uid"] for q in vst_dry_matched]
        vst_dm_res = {"overall": eg._score_retrieval(vs_dm_e, vs_dm_u, vs_c, vs_u2i)}
        for st in ("unseen_engine", "seen_engine_disjoint_subbank"):
            se = [e for e, q in zip(vs_dm_e, vst_dry_matched) if q["meta"]["val_stratum"] == st]
            su = [q["uid"] for q in vst_dry_matched if q["meta"]["val_stratum"] == st]
            vst_dm_res[st] = eg._score_retrieval(se, su, vs_c, vs_u2i)

        # Real-acoustic URMP 38..44 OOD retrieval
        ur_c = np.stack(_embed_list(mdl, b4, urmp_fix["catalog"], device), axis=0)
        ur_u2i = {c["uid"]: i for i, c in enumerate(urmp_fix["catalog"])}
        ur_de = _embed_list(mdl, b4, urmp_fix["dry_queries"], device)
        ur_we = _embed_list(mdl, b4, urmp_fix["solo_wet"], device)
        urmp_res = {
            "n_catalog": len(urmp_fix["catalog"]),
            "dry_to_dry": eg._score_retrieval(ur_de, [q["uid"] for q in urmp_fix["dry_queries"]], ur_c, ur_u2i),
            "solo_wet_to_dry": eg._score_retrieval(ur_we, [q["uid"] for q in urmp_fix["solo_wet"]], ur_c, ur_u2i),
        }

        rec_out: Dict[str, Any] = {
            "timgm_by_family_wet": fam_wet,
            "timgm_by_family_dry": fam_dry,
            "vst3_dry_to_dry_pitch_matched": vst_dm_res,
            "urmp_38_44_ood": urmp_res,
        }
        if mdl is not None:
            rec_out["forensics"] = _eval_fx_confusion_and_vel_forensics(mdl, tm_bank, val_bank, device)
            del mdl
        else:
            del b4
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        model_results[m_name] = rec_out

    b4_post = og126.verify_frozen_b4()
    core_sha_post = sha256_file_step3(EXPECTED_STAGE3_2A_CORE_PATH)
    assert b4_pre == b4_post and core_sha_pre == core_sha_post

    out_obj = {
        "schema": "stage3_2b_companion_audit_v1",
        "wall_s": round(time.time() - t0, 2),
        "frozen_b4_pre_eq_post": True,
        "core_ckpt_sha256_pre_eq_post": True,
        "core_ckpt_sha256": core_sha_pre,
        "urmp_38_44_instruments": urmp_fix["instruments"],
        "stage3_1_vec_acoustic_36": vec36_res,
        "models": model_results,
    }
    out_p = _THIS_DIR / "eval_stage3_2b_companion.json"
    out_p.write_bytes((json.dumps(out_obj, indent=2) + "\n").encode("utf-8"))
    print(f"[S32B-COMP] DONE wall={out_obj['wall_s']:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
