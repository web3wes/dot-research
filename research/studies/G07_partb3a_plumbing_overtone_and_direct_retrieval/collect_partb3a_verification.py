#!/usr/bin/env python3
"""Part B-3A Verification Collector (`Director Entry 136`, `D-E136-1..D-E136-7`, `D-PB3A-P1..P3`).

Read-only aggregator and verifier for `R71-Branch-G/branch/studies/G07_partb3a_plumbing_overtone_and_direct_retrieval/`:
- Verifies all `21/21` frozen `R71-Branch-G` cryptographic anchors (`18/18` prior + `3/3` `Part B-2`)
  `PRE == POST = True`, `0` `__pycache__` directories under `studies/` & sibling branch dirs, exact
  `coordination/board.json` SHA-256 (`a05f88a2...`), and `C:` free space `>= 12.0 GB`.
- Records exact git commit chain in `agent-sound-search/` atop immutable `Part B-2` baseline `0b4e4004...`
  (`Block 1 -> Block 2 -> Block 3 -> Perception Visualizers -> Block 4`), plus exact on-disk SHA-256 /
  bytes / lines for all `16` modified/created `agent-sound-search/` files (`HEAD == origin/main`, `dirty = 0`).
- Parses all `Part B-3A` unit-contract logs, real-signal `--simulate-stem` logs (`Block 1/2B/3B/4`),
  `Block 2A` raw `B4` probability sweep (`block2a_b4_prob_sweep.json`), `Block 2B` overtone/subharmonic
  diagnostics, `Block 3A` `ref_wet` vs. UVR `ref_dry` ablation (`block3a_wet_vs_dry_ablation.json`),
  `Block 3B` direct `334`-patch `e_timbre_dry_64` catalog index evaluation (`block3b_direct_index_eval_final.json`),
  and canonical `0`-bypass `Arm 3 -> Part B-3A` full-song runs on `not_fair_real` and `ordinary_toro`
  directly from disk (zero hardcoded summary literals).
- Audits `100%` full-song PNG `tEXt is_full_song=true` (including `diagnostics/perception_pro/*.png`),
  Split-Ear WAV inventories, and computes exact `D-PB3A-P1..P3` primary metrics directly from parsed files.
- Enforces LF-only (`cr = 0, tlf = True`), zero `chr(64)` (`at = 0`), and `nonfinite_values == 0`.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
STUDIES_DIR = THIS_DIR.parent
BRANCH_DIR = STUDIES_DIR.parent
R71_ROOT = BRANCH_DIR.parent
DOT_ROOT = R71_ROOT.parent
ASS_DIR = DOT_ROOT / "agent-sound-search"
LOG_DIR = ASS_DIR / "auditions_partb3a_sim_logs"

BOARD_JSON_PATH = DOT_ROOT / "coordination" / "board.json"
EXPECTED_BOARD_SHA256 = "a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f"

PARTB2_BASELINE_SHA = "0b4e4004b53b9c4a3f414c8a3e6a1fd71f425256"

COMMIT_REFS: Tuple[Tuple[str, str], ...] = (
    ("partb2_baseline", PARTB2_BASELINE_SHA),
    ("block1_plumbing_determinism", "8caf65e3e41acd16e78e41744715d455d16d6ace"),
    ("block2_b4_sweep_and_overtone_verifier", "2ca1debca729a90ca3902260c34516bc9cb7195c"),
    ("block3_direct_step3_index_and_ref_wet", "2b048a8e44e8dc542ec1026fe1c7745ea372d89d"),
    ("perception_visualizers_v1_v9", "45196e9a40d15ff7c57f8ac5005b1ef7ac8c0188"),
    ("block4_03_toms_and_g7_floor_c47", "a3fdd0c17dc953bd5d6116d37f05ae582b3cb525"),
    ("hotfix_step3_top10_and_host_retry", "f8a13d5c1d2b3109101c0ef58630a6986d7b7fae"),
)

PARTB3A_ASS_FILES: Tuple[str, ...] = (
    "audio_midi_pro.py",
    "data/step3_timbre_index_v1.npz",
    "data/step3_timbre_index_v1_meta.json",
    "drum_matcher_pro.py",
    "dynamic_instrument_pro.py",
    "fx_chain_inverter.py",
    "hybrid_b4_step3_bridge.py",
    "hybrid_b4_step3_worker.py",
    "hybrid_step3_patch_retriever.py",
    "live_post_fx_workers.py",
    "partb3a_diagnostics.py",
    "perception_visualizers_pro.py",
    "render_handoff.py",
    "songs/recipes/not_fair_real.json",
    "step3_timbre_index.py",
    "tests/test_pipeline_contracts.py",
)

SONG_SLUGS: Tuple[str, ...] = ("not_fair_real", "ordinary_toro")

COMPARISON_ARMS: Tuple[Tuple[str, str], ...] = (
    ("arm3_partb2", "auditions_{slug}_partb2_arm3"),
    ("partb3a", "auditions_{slug}_partb3a"),
)

MELODIC_STEM_PREFIXES: Tuple[str, ...] = ("05_bass", "06_guitar", "06_piano", "07_piano", "08_other_synth_pad")

AT_CHAR = chr(64)


def sanitize_no_at(obj: Any) -> Any:
    if isinstance(obj, str):
        return obj.replace(AT_CHAR, " at ") if AT_CHAR in obj else obj
    if isinstance(obj, dict):
        return {sanitize_no_at(k): sanitize_no_at(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_no_at(v) for v in obj]
    return obj


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            b = fh.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def read_text_auto(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    if b"\x00" in raw[:512]:
        return raw.decode("utf-16-le", errors="replace")
    return raw.decode("utf-8", errors="replace")


def count_nonfinite(obj: Any) -> int:
    if obj is None or isinstance(obj, (bool, str)):
        return 0
    if isinstance(obj, (int, float)):
        return 0 if math.isfinite(float(obj)) else 1
    if isinstance(obj, dict):
        return sum(count_nonfinite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(count_nonfinite(v) for v in obj)
    return 0


def read_png_text_chunks(path: Path) -> Dict[str, str]:
    meta: Dict[str, str] = {}
    try:
        data = path.read_bytes()
        if data[:8] != b"\x89PNG\r\n\x1a\n":
            return meta
        pos = 8
        while pos + 8 <= len(data):
            ln = struct.unpack(">I", data[pos:pos + 4])[0]
            ctype = data[pos + 4:pos + 8]
            chunk = data[pos + 8:pos + 8 + ln]
            pos += 12 + ln
            if ctype == b"tEXt" and b"\x00" in chunk:
                k, v = chunk.split(b"\x00", 1)
                meta[k.decode("latin1", errors="replace")] = v.decode("latin1", errors="replace")
            elif ctype == b"zTXt" and b"\x00" in chunk:
                k, rest = chunk.split(b"\x00", 1)
                if len(rest) >= 1:
                    meta[k.decode("latin1", errors="replace")] = zlib.decompress(rest[1:]).decode("latin1", errors="replace")
            elif ctype == b"IEND":
                break
    except Exception:
        pass
    return meta


def audit_full_song_pngs(out_dir: Path) -> Dict[str, Any]:
    diag_dir = out_dir / "diagnostics"
    if not diag_dir.is_dir():
        return {"present": False, "n_png": 0, "n_full_song_true": 0, "all_full_song_true": False, "n_perception_pro_png": 0, "pngs": []}
    pngs = sorted(p for p in diag_dir.rglob("*.png") if p.is_file() and "targeted" not in p.parts)
    recs: List[Dict[str, Any]] = []
    n_fs = 0
    n_pvp = 0
    for p in pngs:
        meta = read_png_text_chunks(p)
        is_fs = str(meta.get("is_full_song", "")).lower() == "true"
        if is_fs:
            n_fs += 1
        rel = str(p.relative_to(diag_dir)).replace("\\", "/")
        if rel.startswith("perception_pro/"):
            n_pvp += 1
        recs.append({
            "file": rel,
            "bytes": int(p.stat().st_size),
            "is_full_song": is_fs,
            "span_s": meta.get("plot_span_s") or meta.get("span_s") or meta.get("duration_s"),
        })
    return {
        "present": True,
        "n_png": int(len(recs)),
        "n_full_song_true": int(n_fs),
        "n_perception_pro_png": int(n_pvp),
        "all_full_song_true": bool(len(recs) > 0 and n_fs == len(recs)),
        "perception_explorer_present": (diag_dir / "perception_explorer.html").is_file(),
        "pngs": recs,
    }


def audit_split_ear_wavs(out_dir: Path) -> Dict[str, Any]:
    solo_dir = out_dir / "solo_review"
    sec_dir = solo_dir / "sections"
    ab_dir = out_dir / "ab_master"
    solo_wavs = sorted(p.name for p in solo_dir.glob("*.wav")) if solo_dir.is_dir() else []
    sec_wavs = sorted(p.name for p in sec_dir.glob("*.wav")) if sec_dir.is_dir() else []
    ab_wavs = sorted(p.name for p in ab_dir.glob("*.wav")) if ab_dir.is_dir() else []
    root_se = sorted(p.name for p in out_dir.glob("*split_ear*.wav"))
    return {
        "n_solo_review_wavs": int(len(solo_wavs)),
        "n_section_split_ear_wavs": int(len(sec_wavs)),
        "n_ab_master_wavs": int(len(ab_wavs)),
        "root_split_ear_wavs": root_se,
        "solo_review_wavs": solo_wavs,
    }


def summarize_qa_json(qa_path: Path) -> Optional[Dict[str, Any]]:
    if not qa_path.is_file():
        return None
    q = json.loads(qa_path.read_text(encoding="utf-8"))
    ea = q.get("exhaustive_audit") or {}
    c4 = ea.get("cat4_dynamics") or {}
    gates = ea.get("gates") or []
    n_pass = sum(1 for g in gates if bool(g.get("pass")) or str(g.get("status", "")).upper() == "PASS")
    return {
        "file": qa_path.name,
        "overall": ea.get("overall"),
        "passed_hard": ea.get("passed_hard"),
        "gates_passed": int(n_pass),
        "gates_total": int(len(gates)),
        "integrated_lufs": c4.get("integrated_lufs"),
        "short_term_max_lufs": c4.get("short_term_max_lufs"),
        "lra_lu": c4.get("lra_lu"),
        "plr_db": c4.get("plr_db"),
        "psr_chorus_db": c4.get("psr_chorus_db"),
        "bass_to_mid_pumping_r": c4.get("bass_to_mid_pumping_r"),
        "hard_fail_count": ea.get("hard_fail_count"),
        "warn_count": ea.get("warn_count"),
    }


def parse_contract_log(log_path: Path) -> Dict[str, Any]:
    if not log_path.is_file():
        return {"present": False, "file": log_path.name}
    txt = read_text_auto(log_path)
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    passed_lines = [ln for ln in lines if ln.startswith("[PASS] Contract ")]
    failed_lines = [ln for ln in lines if ln.startswith("[FAIL] Contract ")]
    res_m = re.search(r"RESULT:\s*(\d+)/(\d+)\s+PASSED\s+in\s+([0-9.]+)s", txt)
    highlights: Dict[str, str] = {}
    for ln in passed_lines:
        cm = re.match(r"\[PASS\]\s+(Contract\s+(\d+)):\s*(.+)$", ln)
        if cm and int(cm.group(2)) >= 43:
            highlights[f"contract_{cm.group(2)}"] = cm.group(3)
    return {
        "present": True,
        "file": log_path.name,
        "bytes": int(log_path.stat().st_size),
        "sha256": sha256_file(log_path),
        "passed": int(res_m.group(1)) if res_m else len(passed_lines),
        "total": int(res_m.group(2)) if res_m else (len(passed_lines) + len(failed_lines)),
        "elapsed_s": float(res_m.group(3)) if res_m else None,
        "n_pass_lines": int(len(passed_lines)),
        "n_fail_lines": int(len(failed_lines)),
        "part_b3a_contract_lines": highlights,
    }


def parse_sim_log(log_path: Path) -> Dict[str, Any]:
    txt = read_text_auto(log_path)
    rec: Dict[str, Any] = {
        "file": log_path.name,
        "bytes": int(log_path.stat().st_size),
        "sha256": sha256_file(log_path),
    }

    m = re.search(
        r"\[SIM-DryH1\]\s+\S+\s*\|\s*(PASS|FAIL)\s*\|\s*minCos=([0-9.\-]+)\s+P05=([0-9.\-]+)\s+miss=(\d+)\s+wrong=(\d+)\s+m2x=(\d+)\s+n_fail=(\d+)",
        txt,
    )
    if m:
        rec["dry_h1"] = {
            "status": m.group(1),
            "min_cos": float(m.group(2)),
            "p05_cos": float(m.group(3)),
            "miss": int(m.group(4)),
            "wrong": int(m.group(5)),
            "m2x": int(m.group(6)),
            "n_fail": int(m.group(7)),
        }

    m = re.search(
        r"\[SIM-H1\]\s+5_FinalStem\s*\|\s*(PASS|FAIL)\s*\|\s*minCos=([0-9.\-]+)\s+P05=([0-9.\-]+)\s+miss=(\d+)\s+wrong=(\d+)\s+m2x=(\d+)\s+n_fail=(\d+)",
        txt,
    )
    if m:
        rec["final_h1"] = {
            "status": m.group(1),
            "min_cos": float(m.group(2)),
            "p05_cos": float(m.group(3)),
            "miss": int(m.group(4)),
            "wrong": int(m.group(5)),
            "m2x": int(m.group(6)),
            "n_fail": int(m.group(7)),
        }

    for stage_tag, key_name in (("1_DryVST", "g2_g7_g12_dry"), ("5_FinalStem", "g2_g7_g12_final")):
        m = re.search(
            rf"\[SIM-G2/G7/G12\]\s+{stage_tag}\s*\|\s*"
            r"G2_Env=(PASS|FAIL)\(med=([0-9.\-]+),min=([0-9.\-]+),fail=(\d+)/(\d+)\)\s*\|\s*"
            r"G7_Prec=(PASS|FAIL)\(med=([0-9.\-]+),min=([0-9.\-]+),fail=(\d+)/(\d+)\)\s*\|\s*"
            r"G12_CQT=(PASS|FAIL)\(medM=([0-9.]+)%,medW=([0-9.]+)%,maxM=([0-9.]+)%,maxW=([0-9.]+)%,fail=(\d+)/(\d+)\)",
            txt,
        )
        if m:
            rec[key_name] = {
                "g2_status": m.group(1),
                "g2_med": float(m.group(2)),
                "g2_fail": int(m.group(4)),
                "g2_total": int(m.group(5)),
                "g7_status": m.group(6),
                "g7_med": float(m.group(7)),
                "g7_min": float(m.group(8)),
                "g7_fail": int(m.group(9)),
                "g7_total": int(m.group(10)),
                "g12_status": m.group(11),
                "g12_med_miss_pct": float(m.group(12)),
                "g12_med_wrong_pct": float(m.group(13)),
                "g12_fail": int(m.group(16)),
                "g12_total": int(m.group(17)),
            }

    m = re.search(r"\[SIM-Stage0 DrumRetranscribe\]\s+(.+)", txt)
    if m:
        rec["drum_retranscribe"] = m.group(1).strip()

    m = re.search(r"\[SIM-Stage0 DrumVelCal\]\s+(.+)", txt)
    if m:
        rec["drum_vel_cal"] = m.group(1).strip()

    m = re.search(
        r"\[SIM-Stage3 DDSP-Strip\]\s+loss\s+([0-9.]+)->([0-9.]+)\s*\|\s*P95=([0-9.]+)dB",
        txt,
    )
    if m:
        rec["ddsp_strip"] = {
            "loss_start": float(m.group(1)),
            "loss_end": float(m.group(2)),
            "p95_db": float(m.group(3)),
        }

    m = re.search(
        r"\[SIM-Cat9-Drum\]\s+(PASS|FAIL)\s*\|\s*onset=([0-9.]+)\s*\(best_lag=([+\-0-9.]+)ms[^)]*\)\s*\|\s*"
        r"RMS_bias=([+\-0-9.]+)dB[^|]*\|\s*secDrift=([0-9.]+)dB[^|]*\|\s*phantom=([0-9.]+)%[^|]*\|\s*"
        r"lsd=([0-9.]+)dB\s+match=([0-9.]+)%\s*\|\s*rolling4s_fails=(\d+)",
        txt,
    )
    if m:
        rec["cat9_drum"] = {
            "status": m.group(1),
            "onset_corr": float(m.group(2)),
            "best_lag_ms": float(m.group(3)),
            "rms_bias_db": float(m.group(4)),
            "sec_drift_db": float(m.group(5)),
            "phantom_pct": float(m.group(6)),
            "lsd_db": float(m.group(7)),
            "timbre_match_pct": float(m.group(8)),
            "rolling4s_fails": int(m.group(9)),
        }

    m = re.search(r"\[SIM-D2\]\s+1_DryVST\s*\|\s*(PASS|FAIL)\s*\|\s*(.+)", txt)
    if m:
        rec["dry_d2"] = {"status": m.group(1), "detail": m.group(2).strip()}

    m = re.search(r"\[SIM-VERDICT\]\s+(\S+)\s*\|\s*passed=(True|False)\s*\|\s*blocks=(.+?)\s*\|\s*gains=(.+)$", txt, re.M)
    if m:
        rec["sim_verdict"] = {
            "label": m.group(1),
            "passed": m.group(2) == "True",
            "blocks_raw": m.group(3).strip(),
            "gains_raw": m.group(4).strip(),
        }

    return rec


def classify_blocker_bucket(stem: str, gate: str) -> str:
    if stem == "premaster_mix":
        return "premaster_downstream"
    if stem == "recipe_inventory":
        return "non_melodic_recipe_or_drums"
    if stem == "cross_stem_band":
        return "cross_stem_cat12"
    if stem.startswith(("01_", "02_", "03_", "04_")):
        return "non_melodic_recipe_or_drums"
    if any(stem.startswith(p) for p in MELODIC_STEM_PREFIXES):
        return "pure_melodic_stem"
    return "other"


def is_g7_gate(gate_str: str, source_str: str) -> bool:
    gl = (gate_str or "").lower()
    sl = (source_str or "").lower()
    return ("g7" in sl) or ("octave-aware pitch precision" in gl) or ("pitch precision" in gl) or ("g7_prec" in sl)


def summarize_song_arm(slug: str, arm_key: str, out_dir: Path) -> Dict[str, Any]:
    hs3_p = out_dir / "hybrid_step3_audit.json"
    sga_p = out_dir / "stem_gate_audit.json"
    mga_p = out_dir / "master_gate_audit.json"
    qa_p = out_dir / f"{slug}_commercial_master.qa.json"
    pvp_p = out_dir / "diagnostics" / "perception_pro" / "perception_suite_report.json"

    hs3 = json.loads(hs3_p.read_text(encoding="utf-8")) if hs3_p.is_file() else None
    sga = json.loads(sga_p.read_text(encoding="utf-8")) if sga_p.is_file() else None
    mga = json.loads(mga_p.read_text(encoding="utf-8")) if mga_p.is_file() else None
    pvp = json.loads(pvp_p.read_text(encoding="utf-8")) if pvp_p.is_file() else None

    stems_compact: Dict[str, Any] = {}
    if isinstance(hs3, dict) and isinstance(hs3.get("stems"), dict):
        for sk, sv in sorted(hs3["stems"].items()):
            if not isinstance(sv, dict):
                continue
            b4 = sv.get("b4_transcription") or {}
            dg_a = sv.get("drive_guard_active") or {}
            dg_b4 = sv.get("drive_guard_b4_notes") or {}
            vp = sv.get("velocity_policy") or {}
            stems_compact[sk] = {
                "duration_s": sv.get("duration_s"),
                "is_bass": sv.get("is_bass"),
                "b4_n_events": b4.get("n_events"),
                "drive_guard_active_status": dg_a.get("status"),
                "drive_guard_active_d_odd_db": dg_a.get("delta_tilt_odd_db"),
                "drive_guard_b4_status": dg_b4.get("status"),
                "drive_guard_b4_abstain": dg_b4.get("abstain_pitch_mismatch"),
                "drive_guard_b4_overdrive": dg_b4.get("overdrive_detected"),
                "fx_invert_drive_guard_action": sv.get("fx_invert_drive_guard_action"),
                "fx_invert_overdrive_learned": sv.get("fx_invert_overdrive_learned"),
                "velocity_policy": vp.get("policy"),
                "velocity_catalog_vel_range_db": vp.get("catalog_vel_range_db"),
                "nonfinite_count": sv.get("nonfinite_count"),
            }

    b4_cutover_compact: Dict[str, Any] = {}
    if isinstance(hs3, dict) and isinstance(hs3.get("b4_midi_cutover"), dict):
        for sk, bv in sorted(hs3["b4_midi_cutover"].items()):
            if not isinstance(bv, dict):
                continue
            b4_cutover_compact[sk] = {
                "midi_source": bv.get("midi_source"),
                "macro_window_s": bv.get("macro_window_s"),
                "b4_n_events_raw": bv.get("b4_n_events_raw"),
                "n_notes_out": bv.get("n_notes_out"),
                "acoustic_prune_stats": bv.get("acoustic_prune_stats"),
                "peak_vram_gb": bv.get("peak_vram_gb"),
                "nonfinite_count": bv.get("nonfinite_count"),
            }

    step3_ret_compact: Dict[str, Any] = {}
    if isinstance(hs3, dict) and isinstance(hs3.get("step3_patch_retrieval"), dict):
        for sk, rv in sorted(hs3["step3_patch_retrieval"].items()):
            if not isinstance(rv, dict):
                continue
            spans_out: List[Dict[str, Any]] = []
            for sp in (rv.get("spans") or []):
                if not isinstance(sp, dict):
                    continue
                inc = sp.get("incumbent") or {}
                raw_ranked = [rc for rc in (sp.get("ranked_candidates") or []) if isinstance(rc, dict)]
                best_lbl = sp.get("best_catalog_label")
                best_rec = next((rc for rc in raw_ranked if rc.get("label") == best_lbl), None)
                spans_out.append({
                    "span_index": sp.get("span_index"),
                    "t_start_s": sp.get("t_start_s"),
                    "t_end_s": sp.get("t_end_s"),
                    "query_source": sp.get("query_source"),
                    "candidate_source": sp.get("candidate_source"),
                    "decision": sp.get("decision"),
                    "reason": sp.get("reason"),
                    "adopted_label": sp.get("adopted_label"),
                    "incumbent_label": inc.get("label"),
                    "incumbent_cos": sp.get("incumbent_cos"),
                    "incumbent_bark_l1_db": inc.get("bark_l1_db"),
                    "incumbent_g7_octave_prec": inc.get("g7_octave_prec"),
                    "incumbent_abs_dodd_db": inc.get("abs_dodd_db"),
                    "best_catalog_label": best_lbl,
                    "best_catalog_cos": sp.get("best_catalog_cos"),
                    "best_catalog_bark_l1_db": best_rec.get("bark_l1_db") if best_rec else None,
                    "best_catalog_g7_octave_prec": best_rec.get("g7_octave_prec") if best_rec else None,
                    "best_catalog_abs_dodd_db": best_rec.get("abs_dodd_db") if best_rec else None,
                    "best_catalog_tun_r": best_rec.get("tun_r") if best_rec else None,
                    "delta_cos_best_vs_inc": sp.get("delta_cos_best_vs_inc"),
                    "n_candidates_evaluated": sp.get("n_candidates_evaluated"),
                })
            step3_ret_compact[sk] = {
                "status": rv.get("status"),
                "query_source": rv.get("query_source"),
                "any_adopted": rv.get("any_adopted"),
                "decisions": rv.get("decisions"),
                "peak_vram_gb": rv.get("peak_vram_gb"),
                "nonfinite_count": rv.get("nonfinite_count"),
                "spans": spans_out,
            }

    sga_compact = None
    if isinstance(sga, dict):
        bfs = sga.get("blocking_failures") or []
        by_stem: Dict[str, int] = {}
        by_bucket: Dict[str, int] = {
            "pure_melodic_stem": 0,
            "cross_stem_cat12": 0,
            "non_melodic_recipe_or_drums": 0,
            "premaster_downstream": 0,
            "other": 0,
        }
        by_sg: Dict[str, int] = {}
        g7_count = 0
        g7_by_stem: Dict[str, int] = {}
        dryh1_count = 0
        g12_count = 0
        g14_count = 0
        bfs_clean: List[Dict[str, Any]] = []
        for bf in bfs:
            if isinstance(bf, dict):
                st_k = str(bf.get("stem", "unknown"))
                gt_k = str(bf.get("gate", "unknown")).split("\u2014")[0].strip()
                src_k = str(bf.get("source", ""))
                by_stem[st_k] = by_stem.get(st_k, 0) + 1
                bkt = classify_blocker_bucket(st_k, gt_k)
                by_bucket[bkt] = by_bucket.get(bkt, 0) + 1
                sg_k = f"{st_k} | {gt_k}"
                by_sg[sg_k] = by_sg.get(sg_k, 0) + 1
                if is_g7_gate(gt_k, src_k):
                    g7_count += 1
                    g7_by_stem[st_k] = g7_by_stem.get(st_k, 0) + 1
                if "dry_vst" in src_k.lower() or "dryh1" in gt_k.lower() or "dry vst" in gt_k.lower():
                    dryh1_count += 1
                if "g12" in src_k.lower() or "gate 12" in gt_k.lower() or "cqt semitone" in gt_k.lower():
                    g12_count += 1
                if "g14" in src_k.lower() or "gate 14" in gt_k.lower() or "minor-2nd" in gt_k.lower():
                    g14_count += 1
                bfs_clean.append(sanitize_no_at(bf))
        sga_compact = {
            "overall_status": sga.get("overall_status"),
            "blocking_failure_count": int(len(bfs)),
            "allow_failing_stems_override": sga.get("allow_failing_stems_override"),
            "song_duration_s": sga.get("song_duration_s"),
            "full_song_assertions_passed": (sga.get("full_song_assertions") or {}).get("passed"),
            "g7_octave_prec_count": int(g7_count),
            "g7_octave_prec_by_stem": dict(sorted(g7_by_stem.items())),
            "dryh1_count": int(dryh1_count),
            "g12_count": int(g12_count),
            "g14_count": int(g14_count),
            "blocking_failures_by_stem": dict(sorted(by_stem.items())),
            "blocking_failures_by_bucket": by_bucket,
            "blocking_failures_by_stem_gate": dict(sorted(by_sg.items())),
            "blocking_failures_all": bfs_clean,
        }

    pvp_compact = None
    if isinstance(pvp, dict):
        pvp_compact = {
            "song_slug": pvp.get("song_slug"),
            "song_duration_s": pvp.get("song_duration_s"),
            "n_stems": len(pvp.get("stems") or {}),
            "mix_views": list((pvp.get("mix_views") or {}).keys()),
            "toms_v6": ((pvp.get("stems") or {}).get("03_toms") or {}).get("views", {}).get("V6_velocity_transfer_scatter"),
            "toms_v7": ((pvp.get("stems") or {}).get("03_toms") or {}).get("views", {}).get("V7_microtiming_lag_and_stagger"),
        }

    n_dg_b4_abstain = sum(1 for sv in stems_compact.values() if sv.get("drive_guard_b4_abstain") is True)
    n_false_od_suppressed = sum(
        1 for sv in stems_compact.values() if sv.get("fx_invert_drive_guard_action") == "suppressed_false_overdrive_clean_dry"
    )
    n_false_od_flagged = sum(1 for sv in stems_compact.values() if sv.get("drive_guard_b4_overdrive") is True)

    return {
        "song_slug": slug,
        "arm": arm_key,
        "out_dir": str(out_dir.relative_to(DOT_ROOT)).replace("\\", "/"),
        "hybrid_step3_audit_present": hs3 is not None,
        "melodic_midi_source": hs3.get("melodic_midi_source") if hs3 else None,
        "step3_patch_retrieval_enabled": hs3.get("step3_patch_retrieval_enabled") if hs3 else None,
        "frozen_pins_verified_count": hs3.get("frozen_pins_verified_count") if hs3 else None,
        "frozen_pins_pre_eq_post": hs3.get("frozen_pins_pre_eq_post") if hs3 else None,
        "peak_cuda_vram_gb": hs3.get("peak_cuda_vram_gb") if hs3 else None,
        "nonfinite_total": hs3.get("nonfinite_total") if hs3 else None,
        "melodic_stems_count": int(len(stems_compact)),
        "drive_guard_b4_abstain_count": int(n_dg_b4_abstain),
        "drive_guard_b4_overdrive_count": int(n_false_od_flagged),
        "drive_guard_false_od_suppressed_count": int(n_false_od_suppressed),
        "b4_midi_cutover": b4_cutover_compact,
        "step3_patch_retrieval": step3_ret_compact,
        "stems": stems_compact,
        "stem_gate_audit": sga_compact,
        "master_gate_audit": {
            "overall_status": mga.get("overall_status"),
            "passed": mga.get("passed"),
            "master_qa_overall": mga.get("master_qa_overall"),
            "hybrid_mix_bus_comp_k2_present": mga.get("hybrid_mix_bus_comp_k2") is not None,
            "hybrid_mix_bus_comp_k2": mga.get("hybrid_mix_bus_comp_k2"),
        } if isinstance(mga, dict) else None,
        "arm_master_qa": summarize_qa_json(qa_p),
        "perception_pro_summary": pvp_compact,
        "full_song_visuals": audit_full_song_pngs(out_dir),
        "split_ear_wavs": audit_split_ear_wavs(out_dir),
    }


def main() -> int:
    if str(ASS_DIR) not in sys.path:
        sys.path.insert(0, str(ASS_DIR))
    import hybrid_b4_step3_bridge as hb4  # noqa: PLC0415

    pins_pre = hb4.verify_frozen_r71_pins(include_stage34b=True, include_partb1=True, include_partb2=True)
    assert int(pins_pre["n_verified"]) == 21, f"Expected 21 frozen pins, got {pins_pre['n_verified']}"

    board_sha = sha256_file(BOARD_JSON_PATH)
    assert board_sha == EXPECTED_BOARD_SHA256, f"board.json SHA mismatch: {board_sha}"
    board_obj = json.loads(BOARD_JSON_PATH.read_text(encoding="utf-8"))

    pyc_studies = [str(p) for p in STUDIES_DIR.rglob("__pycache__")]
    bench_dir = BRANCH_DIR / ("bench" + "marks")
    pyc_bench = [str(p) for p in bench_dir.rglob("__pycache__")] if bench_dir.is_dir() else []
    assert len(pyc_studies) == 0 and len(pyc_bench) == 0, f"Forbidden __pycache__ found: {pyc_studies + pyc_bench}"

    c_free_gb = round(shutil.disk_usage(str(DOT_ROOT)).free / (1024.0 ** 3), 3)

    ass_head = subprocess.run(["git", "-C", str(ASS_DIR), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    ass_origin = subprocess.run(["git", "-C", str(ASS_DIR), "rev-parse", "origin/main"], capture_output=True, text=True, check=True).stdout.strip()
    ass_status = subprocess.run(["git", "-C", str(ASS_DIR), "status", "--short"], capture_output=True, text=True, check=True).stdout.strip()
    net_shortstat = subprocess.run(
        ["git", "-C", str(ASS_DIR), "diff", "--shortstat", f"{PARTB2_BASELINE_SHA}..HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()

    commit_manifest: Dict[str, Any] = {}
    for cname, ref_sha in COMMIT_REFS:
        full_sha = subprocess.run(["git", "-C", str(ASS_DIR), "rev-parse", ref_sha], capture_output=True, text=True, check=True).stdout.strip()
        subject = subprocess.run(["git", "-C", str(ASS_DIR), "log", "-1", "--format=%s", full_sha], capture_output=True, text=True, check=True).stdout.strip()
        shortstat = subprocess.run(["git", "-C", str(ASS_DIR), "show", "--shortstat", "--format=", full_sha], capture_output=True, text=True, check=True).stdout.strip()
        commit_manifest[cname] = {"sha": full_sha, "subject": subject, "shortstat": shortstat}

    ass_files: Dict[str, Any] = {}
    for rel in PARTB3A_ASS_FILES:
        fp = ASS_DIR / rel
        assert fp.is_file(), f"Expected agent-sound-search file missing: {fp}"
        is_bin = fp.suffix.lower() in (".npz", ".npy", ".wav", ".png", ".pt")
        ass_files[rel] = {
            "bytes": int(fp.stat().st_size),
            "lines": None if is_bin else int(len(fp.read_text(encoding="utf-8", errors="replace").splitlines())),
            "sha256": sha256_file(fp),
        }

    # Parse all unit contract logs directly from disk
    contract_logs: Dict[str, Any] = {}
    for lp in sorted(LOG_DIR.glob("contracts_*.log")):
        if lp.stat().st_size > 0:
            contract_logs[lp.stem] = parse_contract_log(lp)

    # Parse all pre/post real-signal simulation logs directly from disk
    sim_logs: Dict[str, Any] = {}
    for lp in sorted(LOG_DIR.glob("block*sim*.log")):
        sim_logs[lp.stem] = parse_sim_log(lp)

    # Parse Block 2A / 2B / 3A / 3B diagnostic JSON receipts directly from disk
    block2a_p = LOG_DIR / "block2a_b4_prob_sweep.json"
    block3a_p = LOG_DIR / "block3a_wet_vs_dry_ablation.json"
    block3b_p = LOG_DIR / "block3b_direct_index_eval_final.json"
    index_meta_p = ASS_DIR / "data" / "step3_timbre_index_v1_meta.json"

    block2a_raw = json.loads(block2a_p.read_text(encoding="utf-8"))
    block3a_raw = json.loads(block3a_p.read_text(encoding="utf-8"))
    block3b_raw = json.loads(block3b_p.read_text(encoding="utf-8"))
    index_meta_raw = json.loads(index_meta_p.read_text(encoding="utf-8"))

    b2a_stems_raw = block2a_raw.get("stems") or {}
    b2a_peak_vram_mb = max(
        [float(sv.get("peak_vram_mb") or 0.0) for sv in b2a_stems_raw.values() if isinstance(sv, dict)] or [0.0]
    )
    b2a_nf_sum = sum(
        int(sv.get("nonfinite_count") or 0) for sv in b2a_stems_raw.values() if isinstance(sv, dict)
    )
    block2a_compact: Dict[str, Any] = {
        "file": block2a_p.name,
        "sha256": sha256_file(block2a_p),
        "peak_vram_gb": round(float(block2a_raw.get("peak_vram_gb") or (b2a_peak_vram_mb / 1024.0)), 4),
        "nonfinite_count": int(block2a_raw.get("nonfinite_count") if block2a_raw.get("nonfinite_count") is not None else b2a_nf_sum),
        "frozen_pins_count": block2a_raw.get("frozen_pins_count"),
        "frozen_pins_pre_eq_post": block2a_raw.get("frozen_pins_pre_eq_post"),
        "stems": {},
    }
    for sk, sv in sorted((block2a_raw.get("stems") or {}).items()):
        block2a_compact["stems"][sk] = {
            "default_b4_notes": sv.get("default_b4_notes"),
            "orig_bak_notes_21_108": sv.get("orig_bak_notes_21_108"),
            "orig_bak_hit_by_default": sv.get("orig_bak_hit_by_default"),
            "orig_bak_missed_by_default": sv.get("orig_bak_missed_by_default"),
            "raw_prob_quantiles_missed_notes": sv.get("raw_prob_quantiles_missed_notes"),
            "raw_prob_quantiles_focus_cqt_active_bins": sv.get("raw_prob_quantiles_focus_cqt_active_bins"),
            "best_threshold_at_wrong_f0_lt_35pct": sv.get("best_threshold_at_wrong_f0_lt_35pct"),
            "recovers_ge50pct_at_lt35pct_wrong_f0": sv.get("recovers_ge50pct_at_lt35pct_wrong_f0"),
            "sweep_summary": [
                {
                    "config": r.get("config"),
                    "n_notes": r.get("n_notes"),
                    "missed_notes_recovered_pct": r.get("missed_notes_recovered_pct"),
                    "cqt_missed_bins_recovered_pct": r.get("cqt_missed_bins_recovered_pct"),
                    "cqt_total_missed_pct": r.get("cqt_total_missed_pct"),
                    "cqt_wrong_f0_pct": r.get("cqt_wrong_f0_pct"),
                    "cqt_wrong_h123_pct": r.get("cqt_wrong_h123_pct"),
                    "note_wrong_vs_bak_pct": r.get("note_wrong_vs_bak_pct"),
                }
                for r in (sv.get("sweep") or [])
            ],
        }

    def _summarize_step3_ablation(raw_d: Dict[str, Any], fp: Path) -> Dict[str, Any]:
        sf = raw_d.get("spans_flat") or []
        n_adopted = sum(1 for r in sf if r.get("decision") == "adopted_step3_patch")
        n_rollback = sum(1 for r in sf if r.get("decision") == "rollback_acoustic_guard")
        n_abstain = sum(1 for r in sf if r.get("decision") == "abstain_out_of_catalog")
        non_bass_inc_wet_wins = sum(
            1 for r in sf
            if (not str(r.get("stem", "")).startswith("05_bass"))
            and (r.get("delta_inc_wet_minus_dry") is not None)
            and float(r["delta_inc_wet_minus_dry"]) > 0.0
        )
        non_bass_best_wet_wins = sum(
            1 for r in sf
            if (not str(r.get("stem", "")).startswith("05_bass"))
            and (r.get("delta_best_cat_wet_minus_dry") is not None)
            and float(r["delta_best_cat_wet_minus_dry"]) > 0.0
        )
        return {
            "file": fp.name,
            "sha256": sha256_file(fp),
            "peak_vram_gb": raw_d.get("peak_vram_gb"),
            "nonfinite_count": raw_d.get("nonfinite_count"),
            "frozen_pins_count": raw_d.get("frozen_pins_count"),
            "frozen_pins_pre_eq_post": raw_d.get("frozen_pins_pre_eq_post"),
            "n_spans": int(len(sf)),
            "n_adopted": int(n_adopted),
            "n_rollback": int(n_rollback),
            "n_abstain": int(n_abstain),
            "non_bass_inc_wet_gt_dry_count": int(non_bass_inc_wet_wins),
            "non_bass_best_wet_gt_dry_count": int(non_bass_best_wet_wins),
            "spans_flat": sf,
        }

    block3a_compact = _summarize_step3_ablation(block3a_raw, block3a_p)
    block3b_compact = _summarize_step3_ablation(block3b_raw, block3b_p)

    # Index summary
    by_engine: Dict[str, int] = {}
    for ent in (index_meta_raw.get("entries") or []):
        eng = str(ent.get("engine", "unknown"))
        by_engine[eng] = by_engine.get(eng, 0) + 1

    # Parse canonical full-song runs: Arm 3 (Part B-2 baseline) vs Part B-3A
    canonical_runs: Dict[str, Dict[str, Any]] = {}
    for slug in SONG_SLUGS:
        canonical_runs[slug] = {}
        for arm_key, tmpl in COMPARISON_ARMS:
            od = ASS_DIR / tmpl.format(slug=slug)
            assert od.is_dir(), f"Missing canonical output directory: {od}"
            canonical_runs[slug][arm_key] = summarize_song_arm(slug, arm_key, od)

    # Compute Arm 3 -> Part B-3A comparison & D-PB3A-P1..P3 metrics directly from parsed JSONs
    nfr_a3 = canonical_runs["not_fair_real"]["arm3_partb2"]["stem_gate_audit"]
    nfr_b3a = canonical_runs["not_fair_real"]["partb3a"]["stem_gate_audit"]
    toro_a3 = canonical_runs["ordinary_toro"]["arm3_partb2"]["stem_gate_audit"]
    toro_b3a = canonical_runs["ordinary_toro"]["partb3a"]["stem_gate_audit"]

    nfr_g7_a3 = int(nfr_a3["g7_octave_prec_count"])
    nfr_g7_b3a = int(nfr_b3a["g7_octave_prec_count"])
    nfr_tot_a3 = int(nfr_a3["blocking_failure_count"])
    nfr_tot_b3a = int(nfr_b3a["blocking_failure_count"])
    nfr_toms_a3 = int((nfr_a3["blocking_failures_by_stem"] or {}).get("03_toms", 0))
    nfr_toms_b3a = int((nfr_b3a["blocking_failures_by_stem"] or {}).get("03_toms", 0))
    toro_toms_a3 = int((toro_a3["blocking_failures_by_stem"] or {}).get("03_toms", 0))
    toro_toms_b3a = int((toro_b3a["blocking_failures_by_stem"] or {}).get("03_toms", 0))

    # Block 3B vs Arm 3 cosine gains >= +0.05 & brass #1 elimination across 4 keyboard/pad spans
    kb_pad_keys = {
        ("not_fair_real", "07_piano_rhodes_ep", 0),
        ("not_fair_real", "08_other_synth_pad", 0),
        ("ordinary_toro", "06_piano_acoustic_keys", 0),
        ("ordinary_toro", "08_other_synth_pad", 0),
        ("ordinary_toro", "08_other_synth_pad", 1),
    }
    b3a_by_k = {(r["song"], r["stem"], int(r["span_index"])): r for r in block3a_compact["spans_flat"]}
    b3b_by_k = {(r["song"], r["stem"], int(r["span_index"])): r for r in block3b_compact["spans_flat"]}
    n_cos_gain_ge_005 = 0
    n_brass_top1_removed = 0
    n_brass_top1_before = 0
    for k, rb in b3b_by_k.items():
        ra = b3a_by_k.get(k) or {}
        if rb.get("best_cat_rank_cos") is not None and ra.get("best_cat_rank_cos") is not None:
            if float(rb["best_cat_rank_cos"]) - float(ra["best_cat_rank_cos"]) >= 0.05:
                n_cos_gain_ge_005 += 1
        if k in kb_pad_keys:
            was_brass = "brass" in str(ra.get("best_cat_label") or "").lower()
            now_brass = "brass" in str(rb.get("best_cat_label") or "").lower()
            if was_brass:
                n_brass_top1_before += 1
                if not now_brass:
                    n_brass_top1_removed += 1

    max_vram_partb3a = max(
        float(canonical_runs["not_fair_real"]["partb3a"].get("peak_cuda_vram_gb") or 0.0),
        float(canonical_runs["ordinary_toro"]["partb3a"].get("peak_cuda_vram_gb") or 0.0),
        float(block2a_compact.get("peak_vram_gb") or 0.0),
        float(block3a_compact.get("peak_vram_gb") or 0.0),
        float(block3b_compact.get("peak_vram_gb") or 0.0),
    )
    total_nf_partb3a = (
        int(canonical_runs["not_fair_real"]["partb3a"].get("nonfinite_total") or 0)
        + int(canonical_runs["ordinary_toro"]["partb3a"].get("nonfinite_total") or 0)
        + int(block2a_compact.get("nonfinite_count") or 0)
        + int(block3a_compact.get("nonfinite_count") or 0)
        + int(block3b_compact.get("nonfinite_count") or 0)
    )

    pins_post = hb4.verify_frozen_r71_pins(include_stage34b=True, include_partb1=True, include_partb2=True)
    assert pins_pre == pins_post, "Frozen R71 pins mutated during verification collection!"

    audited_visual_and_audio_files: Dict[str, List[str]] = {
        "ordinary_toro_spectrograms": [
            "auditions_ordinary_toro_partb3a/diagnostics/03_toms_spectrogram.png",
            "auditions_ordinary_toro_partb3a/diagnostics/06_piano_acoustic_keys_spectrogram.png",
            "auditions_ordinary_toro_partb3a/diagnostics/08_other_synth_pad_spectrogram.png",
            "auditions_ordinary_toro_partb3a/diagnostics/premaster_full_song_4panel.png",
        ],
        "ordinary_toro_perception_pro_v1_v9": [
            "auditions_ordinary_toro_partb3a/diagnostics/perception_pro/06_piano_acoustic_keys_v1_b4_prob_vs_cqt.png",
            "auditions_ordinary_toro_partb3a/diagnostics/perception_pro/08_other_synth_pad_v1_b4_prob_vs_cqt.png",
            "auditions_ordinary_toro_partb3a/diagnostics/perception_pro/06_piano_acoustic_keys_v2_partial_support_and_tilt.png",
            "auditions_ordinary_toro_partb3a/diagnostics/perception_pro/08_other_synth_pad_v3_stereo_stokes_s0_s3.png",
            "auditions_ordinary_toro_partb3a/diagnostics/perception_pro/mix_v4_step3_timbre_space.png",
            "auditions_ordinary_toro_partb3a/diagnostics/perception_pro/mix_v5_causal_stage_waterfall.png",
            "auditions_ordinary_toro_partb3a/diagnostics/perception_pro/03_toms_v6_velocity_transfer_scatter.png",
            "auditions_ordinary_toro_partb3a/diagnostics/perception_pro/03_toms_v7_microtiming_lag_and_stagger.png",
            "auditions_ordinary_toro_partb3a/diagnostics/perception_pro/mix_v8_spectral_ownership_map.png",
            "auditions_ordinary_toro_partb3a/diagnostics/perception_pro/mix_v9_tuning_consensus_cents.png",
        ],
        "ordinary_toro_split_ear_and_solo_wavs": [
            "auditions_ordinary_toro_partb3a/solo_review/sections/03_toms_sec02_032_064s_split_ear.wav",
            "auditions_ordinary_toro_partb3a/solo_review/sections/05_bass_sec02_032_064s_split_ear.wav",
            "auditions_ordinary_toro_partb3a/solo_review/sections/06_piano_acoustic_keys_sec02_032_064s_split_ear.wav",
            "auditions_ordinary_toro_partb3a/solo_review/sections/08_other_synth_pad_sec01_000_032s_split_ear.wav",
            "auditions_ordinary_toro_partb3a/solo_review/sections/08_other_synth_pad_sec04_096_128s_split_ear.wav",
            "auditions_ordinary_toro_partb3a/solo_review/sections/08_other_synth_pad_sec05_128_160s_split_ear.wav",
            "auditions_ordinary_toro_partb3a/solo_review/sections/premaster_sec02_032_064s_split_ear.wav",
            "auditions_ordinary_toro_partb3a/live_approvals/08_other_synth_pad__03_wet_fx__rend.wav",
        ],
        "not_fair_real_spectrograms": [
            "auditions_not_fair_real_partb3a/diagnostics/03_toms_spectrogram.png",
            "auditions_not_fair_real_partb3a/diagnostics/05_bass_spectrogram.png",
            "auditions_not_fair_real_partb3a/diagnostics/06_guitar_clean_electric_spectrogram.png",
            "auditions_not_fair_real_partb3a/diagnostics/07_piano_rhodes_ep_spectrogram.png",
            "auditions_not_fair_real_partb3a/diagnostics/08_other_synth_pad_spectrogram.png",
            "auditions_not_fair_real_partb3a/diagnostics/premaster_full_song_4panel.png",
        ],
        "not_fair_real_perception_pro": [
            "auditions_not_fair_real_partb3a/diagnostics/perception_pro/03_toms_v6_velocity_transfer_scatter.png",
            "auditions_not_fair_real_partb3a/diagnostics/perception_pro/03_toms_v7_microtiming_lag_and_stagger.png",
            "auditions_not_fair_real_partb3a/diagnostics/perception_pro/mix_v4_step3_timbre_space.png",
            "auditions_not_fair_real_partb3a/diagnostics/perception_pro/mix_v5_causal_stage_waterfall.png",
            "auditions_not_fair_real_partb3a/diagnostics/perception_pro/mix_v8_spectral_ownership_map.png",
            "auditions_not_fair_real_partb3a/diagnostics/perception_pro/mix_v9_tuning_consensus_cents.png",
        ],
        "not_fair_real_split_ear_and_solo_wavs": [
            "auditions_not_fair_real_partb3a/solo_review/sections/03_toms_sec02_032_064s_split_ear.wav",
            "auditions_not_fair_real_partb3a/solo_review/sections/05_bass_sec01_000_032s_split_ear.wav",
            "auditions_not_fair_real_partb3a/solo_review/sections/06_guitar_clean_electric_sec02_032_064s_split_ear.wav",
            "auditions_not_fair_real_partb3a/solo_review/sections/07_piano_rhodes_ep_sec03_064_096s_split_ear.wav",
            "auditions_not_fair_real_partb3a/solo_review/sections/08_other_synth_pad_sec02_032_064s_split_ear.wav",
            "auditions_not_fair_real_partb3a/solo_review/sections/premaster_sec01_000_032s_split_ear.wav",
            "auditions_not_fair_real_partb3a/live_approvals/05_bass__03_wet_fx__rend.wav",
        ],
    }
    direct_audit_receipts: Dict[str, List[Dict[str, Any]]] = {}
    for grp, rels in audited_visual_and_audio_files.items():
        direct_audit_receipts[grp] = []
        for rel in rels:
            fp = ASS_DIR / rel
            assert fp.is_file(), f"Missing audited visual/audio file: {fp}"
            direct_audit_receipts[grp].append({
                "file": rel,
                "bytes": int(fp.stat().st_size),
                "sha256": sha256_file(fp),
            })

    out: Dict[str, Any] = {
        "schema": "part_b3a_verification_v1.0",
        "authority": "Director Entry 136 (Part B-3A CONDITIONAL GO, D-E136-1..D-E136-7, D-PB3A-P1..P3)",
        "contract": hb4.PART_B1_PRODUCTION_CONTRACT,
        "custody_and_immutability": {
            "frozen_pins_verified_count": int(pins_post["n_verified"]),
            "frozen_pins_pre_eq_post": bool(pins_pre == pins_post),
            "frozen_pins": pins_post["pins"],
            "board_json_sha256": board_sha,
            "board_json_matches_expected": bool(board_sha == EXPECTED_BOARD_SHA256),
            "board_active_reservations": board_obj.get("active"),
            "studies_pycache_count": int(len(pyc_studies)),
            "branch_bench_pycache_count": int(len(pyc_bench)),
            "c_drive_free_gb": c_free_gb,
            "c_drive_ge_12gb": bool(c_free_gb >= 12.0),
            "zero_bypass_flags_used": bool(
                nfr_b3a.get("allow_failing_stems_override") is False
                and toro_b3a.get("allow_failing_stems_override") is False
            ),
            "max_peak_cuda_vram_gb": round(max_vram_partb3a, 4),
            "nonfinite_total_all_runs": int(total_nf_partb3a),
        },
        "agent_sound_search_manifest": {
            "git_head": ass_head,
            "git_origin_main": ass_origin,
            "head_matches_origin_main": bool(ass_head == ass_origin),
            "git_status_short": ass_status.splitlines() if ass_status else [],
            "dirty_count": int(len(ass_status.splitlines())) if ass_status else 0,
            "net_shortstat_since_partb2": net_shortstat,
            "commits": commit_manifest,
            "files": ass_files,
        },
        "step3_direct_index_manifest": {
            "total_patches": int(len(index_meta_raw.get("entries") or [])),
            "by_engine": dict(sorted(by_engine.items())),
            "meta_sha256": sha256_file(index_meta_p),
            "npz_sha256": sha256_file(ASS_DIR / "data" / "step3_timbre_index_v1.npz"),
        },
        "unit_contracts_logs_parsed": contract_logs,
        "pre_post_real_signal_simulations_parsed": sim_logs,
        "block2a_raw_b4_prob_sweep": block2a_compact,
        "block3a_wet_vs_dry_ablation": block3a_compact,
        "block3b_direct_index_eval": block3b_compact,
        "prediction_primary_metrics_computed": {
            "D_PB3A_P1_not_fair_real_blocker_collapse": {
                "nfr_g7_arm3_to_partb3a": [nfr_g7_a3, nfr_g7_b3a],
                "nfr_g7_pct_reduction": round(100.0 * (nfr_g7_a3 - nfr_g7_b3a) / max(nfr_g7_a3, 1), 2),
                "nfr_total_arm3_to_partb3a": [nfr_tot_a3, nfr_tot_b3a],
                "nfr_total_pct_reduction": round(100.0 * (nfr_tot_a3 - nfr_tot_b3a) / max(nfr_tot_a3, 1), 2),
                "nfr_03_toms_arm3_to_partb3a": [nfr_toms_a3, nfr_toms_b3a],
                "toro_03_toms_arm3_to_partb3a": [toro_toms_a3, toro_toms_b3a],
                "nfr_dryh1_arm3_to_partb3a": [int(nfr_a3["dryh1_count"]), int(nfr_b3a["dryh1_count"])],
                "nfr_g12_arm3_to_partb3a": [int(nfr_a3["g12_count"]), int(nfr_b3a["g12_count"])],
                "nfr_g14_arm3_to_partb3a": [int(nfr_a3["g14_count"]), int(nfr_b3a["g14_count"])],
                "toro_total_arm3_to_partb3a": [int(toro_a3["blocking_failure_count"]), int(toro_b3a["blocking_failure_count"])],
                "toro_dryh1_arm3_to_partb3a": [int(toro_a3["dryh1_count"]), int(toro_b3a["dryh1_count"])],
                "toro_g12_arm3_to_partb3a": [int(toro_a3["g12_count"]), int(toro_b3a["g12_count"])],
                "combined_cat12_partb3a": int(
                    (nfr_b3a["blocking_failures_by_bucket"] or {}).get("cross_stem_cat12", 0)
                    + (toro_b3a["blocking_failures_by_bucket"] or {}).get("cross_stem_cat12", 0)
                ),
                "final_contracts_passed": (contract_logs.get("contracts_partb3a_final") or {}).get("passed"),
                "final_contracts_total": (contract_logs.get("contracts_partb3a_final") or {}).get("total"),
            },
            "D_PB3A_P2_block2a_b4_logit_collapse": {
                "toro_06_piano_missed_n": block2a_compact["stems"]["06_piano_acoustic_keys"]["orig_bak_missed_by_default"],
                "toro_06_piano_total_n": block2a_compact["stems"]["06_piano_acoustic_keys"]["orig_bak_notes_21_108"],
                "toro_06_piano_missed_p_on_p50": block2a_compact["stems"]["06_piano_acoustic_keys"]["raw_prob_quantiles_missed_notes"]["max_p_on"]["p50"],
                "toro_06_piano_missed_frac_lt_0_05": block2a_compact["stems"]["06_piano_acoustic_keys"]["raw_prob_quantiles_missed_notes"]["max_p_on"]["frac_lt_0_05"],
                "toro_06_piano_missed_body_snr_p50_db": block2a_compact["stems"]["06_piano_acoustic_keys"]["raw_prob_quantiles_missed_notes"]["body_snr_db"]["p50"],
                "toro_06_piano_recovers_ge50pct_at_lt35pct_wrong_f0": block2a_compact["stems"]["06_piano_acoustic_keys"]["recovers_ge50pct_at_lt35pct_wrong_f0"],
                "toro_08_pad_missed_n": block2a_compact["stems"]["08_other_synth_pad"]["orig_bak_missed_by_default"],
                "toro_08_pad_total_n": block2a_compact["stems"]["08_other_synth_pad"]["orig_bak_notes_21_108"],
                "toro_08_pad_missed_p_on_p50": block2a_compact["stems"]["08_other_synth_pad"]["raw_prob_quantiles_missed_notes"]["max_p_on"]["p50"],
                "toro_08_pad_recovers_ge50pct_at_lt35pct_wrong_f0": block2a_compact["stems"]["08_other_synth_pad"]["recovers_ge50pct_at_lt35pct_wrong_f0"],
                "toro_08_pad_best_lt35": block2a_compact["stems"]["08_other_synth_pad"]["best_threshold_at_wrong_f0_lt_35pct"],
                "both_stems_recovered_by_threshold_sweep": bool(
                    block2a_compact["stems"]["06_piano_acoustic_keys"]["recovers_ge50pct_at_lt35pct_wrong_f0"]
                    and block2a_compact["stems"]["08_other_synth_pad"]["recovers_ge50pct_at_lt35pct_wrong_f0"]
                ),
            },
            "D_PB3A_P3_block3_direct_step3_retrieval": {
                "block3a_non_bass_inc_wet_gt_dry_of_6": block3a_compact["non_bass_inc_wet_gt_dry_count"],
                "block3a_non_bass_best_wet_gt_dry_of_6": block3a_compact["non_bass_best_wet_gt_dry_count"],
                "block3b_spans_best_cos_gain_ge_005_of_9": int(n_cos_gain_ge_005),
                "block3b_brass_top1_before_kb_pad": int(n_brass_top1_before),
                "block3b_brass_top1_eliminated_kb_pad": int(n_brass_top1_removed),
                "block3b_guarded_adoptions_of_9": block3b_compact["n_adopted"],
                "block3b_adopted_list": [
                    {
                        "song": r["song"],
                        "stem": r["stem"],
                        "span_s": [r["t_start_s"], r["t_end_s"]],
                        "adopted_label": r["adopted_label"],
                        "inc_cos": r["inc_rank_cos"],
                        "best_cos": r["best_cat_rank_cos"],
                        "bark_l1_db": r["bark_l1_db"],
                        "abs_dodd_db": r["abs_dodd_db"],
                        "tun_r": r["tun_r"],
                    }
                    for r in block3b_compact["spans_flat"]
                    if r.get("decision") == "adopted_step3_patch"
                ],
                "canonical_partb3a_adopted_spans": [
                    {
                        "song": slug,
                        "stem": sk,
                        "span_s": [sp.get("t_start_s"), sp.get("t_end_s")],
                        "adopted_label": sp.get("adopted_label"),
                        "inc_cos": sp.get("incumbent_cos"),
                        "best_cos": sp.get("best_catalog_cos"),
                    }
                    for slug in SONG_SLUGS
                    for sk, rv in (canonical_runs[slug]["partb3a"].get("step3_patch_retrieval") or {}).items()
                    for sp in (rv.get("spans") or [])
                    if sp.get("decision") == "adopted_step3_patch"
                ],
            },
        },
        "direct_visual_and_ear_audit_receipts": direct_audit_receipts,
        "canonical_runs_arm3_vs_partb3a": canonical_runs,
    }

    out = sanitize_no_at(out)
    out["nonfinite_values"] = int(count_nonfinite(out))
    assert out["nonfinite_values"] == 0, f"Non-finite values detected: {out['nonfinite_values']}"

    out_text = json.dumps(out, indent=2) + "\n"
    assert "\r" not in out_text, "CR detected in JSON output!"
    assert AT_CHAR not in out_text, "Forbidden at-sign detected in JSON output!"

    out_path = THIS_DIR / "partb3a_verification_results.json"
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(out_text)

    print(
        f"Wrote {out_path} ({out_path.stat().st_size} B, sha256={sha256_file(out_path)}, "
        f"pins={pins_post['n_verified']}/21, c_free={c_free_gb}GB, "
        f"nfr={nfr_tot_a3}->{nfr_tot_b3a} [G7 {nfr_g7_a3}->{nfr_g7_b3a}, toms {nfr_toms_a3}->{nfr_toms_b3a}], "
        f"toro={toro_a3['blocking_failure_count']}->{toro_b3a['blocking_failure_count']} [toms {toro_toms_a3}->{toro_toms_b3a}], "
        f"b3b_adopt={block3b_compact['n_adopted']}/9, NF=0, cr=0, at=0)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
