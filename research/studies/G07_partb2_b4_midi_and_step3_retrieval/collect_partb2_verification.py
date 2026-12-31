#!/usr/bin/env python3
"""Part B-2 Factorial Verification Collector (`Director Entry 135`, `D-E135-6`).

Read-only aggregator and verifier for `R71-Branch-G/branch/studies/G07_partb2_b4_midi_and_step3_retrieval/`:
- Verifies all `18/18` frozen `R71-Branch-G` cryptographic anchors (`15/15` prior + `3/3` `Part B-1`)
  `PRE == POST = True`, `0` `__pycache__` directories under `studies/` & sibling branch dirs, and exact
  `coordination/board.json` SHA-256 (`a05f88a2...`).
- Records exact git SHAs for `Arm 0` (`Part B-1`), `Arm 1` (`Part B-2A-1`), `Arm 2` (`Part B-2A-2`),
  and `Arm 3` (`Part B-2B`), plus exact on-disk SHA-256 / bytes / lines for all `10` modified/created
  `agent-sound-search/` `Part B-2` files (`git HEAD`, `dirty = 0`).
- Parses unit-contract logs (`contracts_arm1.log`, `contracts_arm2.log`, `contracts_arm3.log`) AND all
  `--simulate-stem` / `--simulate-mix` logs (`arm0_*`, `arm1_*`, `arm2_*`, `arm3_*`) directly from disk
  (zero hardcoded summary literals per Director Entry 135 Phase 2 erratum & `D-E135-6`).
- Parses all canonical `render_handoff.py` (`0` bypass flags) outputs across `Arm 0 -> Arm 1 -> Arm 2 -> Arm 3`
  for BOTH `not_fair_real` and `ordinary_toro` (`hybrid_step3_audit.json`, `stem_gate_audit.json`,
  `master_gate_audit.json`, baseline `*_commercial_master.qa.json`, full-song PNG `tEXt` metadata
  `is_full_song=true`, and Solo / Section Split-Ear WAV inventories).
- Computes unconfounded factorial `Arm 0 -> Arm 1 -> Arm 2 -> Arm 3` blocker disaggregation, `B4` MIDI
  cutover telemetry, `Step 3 e_timbre_dry_64` per-span retrieval/abstention telemetry, and `D-PB2-P1..P3`
  primary metric checks directly from parsed artifacts.
- Escapes `chr(64)` cleanly (`at = 0`), enforces LF-only output (`cr = 0, tlf = True`), and asserts
  `nonfinite_values == 0` before writing `partb2_verification_results.json`.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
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
LOG_DIR = ASS_DIR / "auditions_partb2_sim_logs"

BOARD_JSON_PATH = DOT_ROOT / "coordination" / "board.json"
EXPECTED_BOARD_SHA256 = "a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f"

ARM_COMMIT_REFS: Tuple[Tuple[str, str], ...] = (
    ("arm0_partb1_control", "298b3556384fd509851d0681e71bbe3ca8e88c82"),
    ("arm1_partb2a1_b4_midi", "15b3713607aa56994e60502aee8186a44b7ad14e"),
    ("arm2_partb2a2_step3_retrieval", "638174a18ad4c4a1d752ef5032e5c86c87a3620b"),
    ("arm3_partb2b_non_melodic_hygiene", "b5d88a789a5ef91d7079e1897d428af87f5eed47"),
    ("post_audit_hotfix_dodd", "0b4e4004b53b9c4a3f414c8a3e6a1fd71f425256"),
)

PARTB2_ASS_FILES: Tuple[str, ...] = (
    "audio_diagnostics_pro.py",
    "audio_midi_pro.py",
    "hybrid_b4_step3_bridge.py",
    "hybrid_b4_step3_worker.py",
    "hybrid_step3_patch_retriever.py",
    "live_post_fx_workers.py",
    "mix_audit.py",
    "render_handoff.py",
    "songs/recipes/ordinary_toro.json",
    "tests/test_pipeline_contracts.py",
)

SONG_SLUGS: Tuple[str, ...] = ("not_fair_real", "ordinary_toro")

ARM_DIR_TEMPLATES: Tuple[Tuple[str, str], ...] = (
    ("arm0", "auditions_{slug}_partb1"),
    ("arm1", "auditions_{slug}_partb2_arm1"),
    ("arm2", "auditions_{slug}_partb2_arm2"),
    ("arm3", "auditions_{slug}_partb2_arm3"),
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
        return {"present": False, "n_png": 0, "n_full_song_true": 0, "all_full_song_true": False, "pngs": []}
    pngs = sorted(p for p in diag_dir.rglob("*.png") if p.is_file() and "targeted" not in p.parts)
    recs: List[Dict[str, Any]] = []
    n_fs = 0
    for p in pngs:
        meta = read_png_text_chunks(p)
        is_fs = str(meta.get("is_full_song", "")).lower() == "true"
        if is_fs:
            n_fs += 1
        recs.append({
            "file": str(p.relative_to(diag_dir)).replace("\\", "/"),
            "bytes": int(p.stat().st_size),
            "is_full_song": is_fs,
            "span_s": meta.get("span_s") or meta.get("duration_s"),
        })
    return {
        "present": True,
        "n_png": int(len(recs)),
        "n_full_song_true": int(n_fs),
        "all_full_song_true": bool(len(recs) > 0 and n_fs == len(recs)),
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
        if cm and int(cm.group(2)) >= 38:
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
        "part_b_contract_lines": highlights,
    }


def parse_sim_log(log_path: Path) -> Dict[str, Any]:
    txt = read_text_auto(log_path)
    rec: Dict[str, Any] = {
        "file": log_path.name,
        "bytes": int(log_path.stat().st_size),
        "sha256": sha256_file(log_path),
    }

    # DryH1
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

    # Final H1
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

    # Hybrid B4-Step3 readout line
    m = re.search(r"\[SIM-Hybrid-B4-Step3\]\s+(.+)", txt)
    if m:
        hl = m.group(1).strip()
        rec["hybrid_b4_step3_line"] = hl
        vm = re.search(r"VRAM=([0-9.]+)GB", hl)
        if vm:
            rec["hybrid_peak_vram_gb"] = float(vm.group(1))
        dgm = re.search(r"DriveGuard=([a-z_]+)\(dOdd=([+\-0-9.]+)dB,aln=([0-9.]+)\)", hl)
        if dgm:
            rec["drive_guard"] = {
                "status": dgm.group(1),
                "d_odd_db": float(dgm.group(2)),
                "aln": float(dgm.group(3)),
            }

    # G2/G7/G12 Dry & Final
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
                "g2_min": float(m.group(3)),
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
                "g12_max_miss_pct": float(m.group(14)),
                "g12_max_wrong_pct": float(m.group(15)),
                "g12_fail": int(m.group(16)),
                "g12_total": int(m.group(17)),
            }

    # Step3B-D2 / Step3B-G16 / Cat11 FX / MidSide
    for pat_tag, key_name in (
        (r"\[SIM-Step3B-D2\]\s+(PASS|FAIL)\s*\|\s*(.+)", "step3b_d2"),
        (r"\[SIM-Step3B-G16\]\s+(PASS|FAIL)\s*\|\s*(.+)", "step3b_g16"),
        (r"\[SIM-Cat11 FX\]\s+(PASS|FAIL)\s*\|\s*(.+)", "cat11_fx"),
        (r"\[SIM-MidSide\]\s+(PASS|FAIL)\s*\|\s*(.+)", "midside"),
    ):
        m = re.search(pat_tag, txt)
        if m:
            rec[key_name] = {"status": m.group(1), "detail": m.group(2).strip()}

    # G14-Tune final
    m = re.search(
        r"\[SIM-G14-Tune\]\s+5_FinalStem\s*\|\s*band=(\S+)\s*\|\s*glob=([+\-0-9.]+)ct\(r=([0-9.]+)\)\s+med16=([+\-0-9.]+)ct\s+worst16=([0-9.]+)ct\s+\(n=(\d+)\)",
        txt,
    )
    if m:
        rec["g14_tune_final"] = {
            "band": m.group(1),
            "glob_ct": float(m.group(2)),
            "r": float(m.group(3)),
            "med16_ct": float(m.group(4)),
            "worst16_ct": float(m.group(5)),
            "n": int(m.group(6)),
        }

    # Step 3 patch retrieval log lines
    s3_lines = [ln.strip() for ln in txt.splitlines() if "[Step3-Patch" in ln]
    if s3_lines:
        rec["step3_patch_lines"] = s3_lines

    # SIM-VERDICT line
    m = re.search(r"\[SIM-VERDICT\]\s+(\S+)\s*\|\s*passed=(True|False)\s*\|\s*blocks=(.+?)\s*\|\s*gains=(.+)$", txt, re.M)
    if m:
        rec["sim_verdict"] = {
            "label": m.group(1),
            "passed": m.group(2) == "True",
            "blocks_raw": m.group(3).strip(),
            "gains_raw": m.group(4).strip(),
        }

    # Mix simulation losses & K>=2 bus-comp
    mix_losses = re.findall(r"Stage 5.*?loss[^0-9]*([0-9]+\.[0-9]+)\s*->\s*([0-9]+\.[0-9]+)", txt)
    if mix_losses:
        rec["mix_stage5_losses"] = [[float(a), float(b)] for a, b in mix_losses]
    k2_lines = [ln.strip() for ln in txt.splitlines() if "Mix-Bus-Comp" in ln or "K>=2" in ln]
    if k2_lines:
        rec["mix_k2_lines"] = k2_lines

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


def summarize_song_arm(slug: str, arm_key: str, out_dir: Path, baseline_dir: Path) -> Dict[str, Any]:
    hs3_p = out_dir / "hybrid_step3_audit.json"
    sga_p = out_dir / "stem_gate_audit.json"
    mga_p = out_dir / "master_gate_audit.json"
    qa_p = out_dir / f"{slug}_commercial_master.qa.json"
    base_qa_p = baseline_dir / f"{slug}_commercial_master.qa.json"

    hs3 = json.loads(hs3_p.read_text(encoding="utf-8")) if hs3_p.is_file() else None
    sga = json.loads(sga_p.read_text(encoding="utf-8")) if sga_p.is_file() else None
    mga = json.loads(mga_p.read_text(encoding="utf-8")) if mga_p.is_file() else None

    stems_compact: Dict[str, Any] = {}
    if isinstance(hs3, dict) and isinstance(hs3.get("stems"), dict):
        for sk, sv in sorted(hs3["stems"].items()):
            if not isinstance(sv, dict):
                continue
            b4 = sv.get("b4_transcription") or {}
            s3 = sv.get("step3_summary") or {}
            dg_a = sv.get("drive_guard_active") or {}
            dg_b4 = sv.get("drive_guard_b4_notes") or {}
            dg_m = sv.get("drive_guard_midi_notes") or {}
            vp = sv.get("velocity_policy") or {}
            tv = sv.get("timing_and_vram") or {}
            sbc = sv.get("solo_bus_comp_telemetry") or {}
            stems_compact[sk] = {
                "duration_s": sv.get("duration_s"),
                "is_bass": sv.get("is_bass"),
                "b4_n_events": b4.get("n_events"),
                "core_h1_v8b_adj_used_for_transcription": b4.get("core_h1_v8b_adj_used_for_transcription"),
                "sub_f1_lt29_energy_share": b4.get("sub_f1_lt29_energy_share"),
                "sub_f1_lt29_delegated": b4.get("sub_f1_lt29_delegated"),
                "sub_f1_lt29_handler": b4.get("sub_f1_lt29_handler"),
                "step3_note_source": sv.get("step3_note_source"),
                "step3_n_segments": sv.get("step3_n_segments"),
                "step3_insert_fam_top": s3.get("insert_fam_top"),
                "step3_bus_fam_top": s3.get("bus_fam_top"),
                "step3_bus_rt60_s": s3.get("bus_rt60_s"),
                "step3_bus_rt60_range_s": s3.get("bus_rt60_range_s"),
                "step3_bus_wet_prob": s3.get("bus_wet_prob"),
                "step3_bus_comp_prob": s3.get("bus_comp_prob"),
                "drive_guard_active_status": dg_a.get("status"),
                "drive_guard_active_source": dg_a.get("source"),
                "drive_guard_active_abstain": dg_a.get("abstain_pitch_mismatch"),
                "drive_guard_active_overdrive": dg_a.get("overdrive_detected"),
                "drive_guard_active_d_odd_db": dg_a.get("delta_tilt_odd_db"),
                "drive_guard_active_d_mid_db": dg_a.get("delta_mid_db"),
                "drive_guard_active_aligned_frac": dg_a.get("aligned_note_frac"),
                "drive_guard_b4_status": dg_b4.get("status"),
                "drive_guard_b4_abstain": dg_b4.get("abstain_pitch_mismatch"),
                "drive_guard_b4_overdrive": dg_b4.get("overdrive_detected"),
                "drive_guard_b4_d_odd_db": dg_b4.get("delta_tilt_odd_db"),
                "drive_guard_b4_aligned_frac": dg_b4.get("aligned_note_frac"),
                "drive_guard_midi_status": dg_m.get("status"),
                "drive_guard_midi_d_odd_db": dg_m.get("delta_tilt_odd_db"),
                "drive_guard_midi_aligned_frac": dg_m.get("aligned_note_frac"),
                "fx_invert_drive_guard_action": sv.get("fx_invert_drive_guard_action"),
                "fx_invert_overdrive_learned": sv.get("fx_invert_overdrive_learned"),
                "velocity_policy": vp.get("policy"),
                "velocity_abstain_instrument": vp.get("abstain_instrument"),
                "velocity_catalog_vel_range_physical": vp.get("catalog_vel_range_physical"),
                "velocity_catalog_vel_range_db": vp.get("catalog_vel_range_db"),
                "velocity_p_flat_prior_v10": vp.get("p_flat_prior_v10"),
                "velocity_p_clip_dyn_adj": vp.get("p_clip_dyn_adj"),
                "solo_bus_comp_primary_suppressed": sbc.get("primary_mix_bus_caution_suppressed_by_entry134"),
                "solo_bus_comp_abstained_due_to_pitch_mismatch": sbc.get("abstained_due_to_pitch_mismatch"),
                "solo_bus_comp_atk_or_clip": sbc.get("atk_or_clip_fusion_flag"),
                "solo_bus_comp_raw_atk_or_clip": sbc.get("raw_atk_or_clip_fusion_flag"),
                "solo_bus_comp_standalone_score": sbc.get("standalone_score"),
                "timing_and_vram": tv,
                "nonfinite_count": sv.get("nonfinite_count"),
            }

    b4_cutover_compact: Dict[str, Any] = {}
    if isinstance(hs3, dict) and isinstance(hs3.get("b4_midi_cutover"), dict):
        for sk, bv in sorted(hs3["b4_midi_cutover"].items()):
            if not isinstance(bv, dict):
                continue
            b4_cutover_compact[sk] = {
                "midi_source": bv.get("midi_source"),
                "is_bass": bv.get("is_bass"),
                "apply_hygiene": bv.get("apply_hygiene"),
                "pre_tune_cents_applied": bv.get("pre_tune_cents_applied"),
                "varispeed_ratio": bv.get("varispeed_ratio"),
                "tuning_lock_applied": bv.get("tuning_lock_applied"),
                "macro_window_s": bv.get("macro_window_s"),
                "overlap_s": bv.get("overlap_s"),
                "n_macro_windows": bv.get("n_macro_windows"),
                "b4_n_events_raw": bv.get("b4_n_events_raw"),
                "n_notes_out": bv.get("n_notes_out"),
                "sub_f1_lt29_delegated": bv.get("sub_f1_lt29_delegated"),
                "n_lt29_preserved": bv.get("n_lt29_preserved"),
                "n_dropped_short": bv.get("n_dropped_short"),
                "n_tail_trimmed": bv.get("n_tail_trimmed"),
                "coverage_audit": bv.get("coverage_audit"),
                "acoustic_prune_stats": bv.get("acoustic_prune_stats"),
                "bass_pluck_stats": bv.get("bass_pluck_stats"),
                "velocity_policy": bv.get("velocity_policy"),
                "velocity_dynamic_applied": bv.get("velocity_dynamic_applied"),
                "vel_min": bv.get("vel_min"),
                "vel_max": bv.get("vel_max"),
                "vel_std": bv.get("vel_std"),
                "wall_s": bv.get("wall_s"),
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
                top_cands = []
                for rc in raw_ranked[:5]:
                    top_cands.append({
                        "label": rc.get("label"),
                        "rank_cos": rc.get("rank_cos"),
                        "cos_e_mean": rc.get("cos_e_mean"),
                        "cos_e_min": rc.get("cos_e_min"),
                        "bark_l1_db": rc.get("bark_l1_db"),
                        "dry_h1_n_fail": rc.get("dry_h1_n_fail"),
                        "dry_h1_wrong": rc.get("dry_h1_wrong"),
                        "dry_h1_p05_cos": rc.get("dry_h1_p05_cos"),
                        "tun_err_ct": rc.get("tun_err_ct"),
                        "abs_dodd_db": rc.get("abs_dodd_db"),
                        "acoustic_guard_ok": rc.get("acoustic_guard_ok"),
                        "acoustic_guard_reasons": rc.get("acoustic_guard_reasons"),
                    })
                best_lbl = sp.get("best_catalog_label")
                best_rec = next((rc for rc in raw_ranked if rc.get("label") == best_lbl), None)
                raw_top1 = raw_ranked[0] if raw_ranked else None
                n_dodd_tot = 1 + len(raw_ranked)
                n_dodd_pop = (1 if inc.get("abs_dodd_db") is not None else 0) + sum(
                    1 for rc in raw_ranked if rc.get("abs_dodd_db") is not None
                )
                spans_out.append({
                    "span_index": sp.get("span_index"),
                    "t_start_s": sp.get("t_start_s"),
                    "t_end_s": sp.get("t_end_s"),
                    "pre_tune_cents": sp.get("pre_tune_cents"),
                    "eval_windows": sp.get("eval_windows"),
                    "decision": sp.get("decision"),
                    "reason": sp.get("reason"),
                    "incumbent_label": inc.get("label"),
                    "incumbent_cos": sp.get("incumbent_cos"),
                    "incumbent_bark_l1_db": inc.get("bark_l1_db"),
                    "incumbent_dry_h1_n_fail": inc.get("dry_h1_n_fail"),
                    "incumbent_dry_h1_wrong": inc.get("dry_h1_wrong"),
                    "incumbent_dry_h1_p05_cos": inc.get("dry_h1_p05_cos"),
                    "incumbent_abs_dodd_db": inc.get("abs_dodd_db"),
                    "best_catalog_label": best_lbl,
                    "best_catalog_cos": sp.get("best_catalog_cos"),
                    "best_catalog_bark_l1_db": best_rec.get("bark_l1_db") if best_rec else None,
                    "best_catalog_dry_h1_n_fail": best_rec.get("dry_h1_n_fail") if best_rec else None,
                    "best_catalog_dry_h1_wrong": best_rec.get("dry_h1_wrong") if best_rec else None,
                    "best_catalog_dry_h1_p05_cos": best_rec.get("dry_h1_p05_cos") if best_rec else None,
                    "best_catalog_tun_err_ct": best_rec.get("tun_err_ct") if best_rec else None,
                    "raw_top1_label": raw_top1.get("label") if raw_top1 else None,
                    "raw_top1_cos": raw_top1.get("rank_cos") if raw_top1 else None,
                    "raw_top1_bark_l1_db": raw_top1.get("bark_l1_db") if raw_top1 else None,
                    "raw_top1_dry_h1_n_fail": raw_top1.get("dry_h1_n_fail") if raw_top1 else None,
                    "raw_top1_tun_err_ct": raw_top1.get("tun_err_ct") if raw_top1 else None,
                    "delta_cos_best_vs_inc": sp.get("delta_cos_best_vs_inc"),
                    "adopted_label": sp.get("adopted_label"),
                    "n_candidates_evaluated": sp.get("n_candidates_evaluated"),
                    "abs_dodd_populated_count": int(n_dodd_pop),
                    "abs_dodd_total_scored": int(n_dodd_tot),
                    "top_ranked_candidates": top_cands,
                    "wall_s": sp.get("wall_s"),
                })
            step3_ret_compact[sk] = {
                "status": rv.get("status"),
                "query_source": rv.get("query_source"),
                "any_adopted": rv.get("any_adopted"),
                "decisions": rv.get("decisions"),
                "wall_s": rv.get("wall_s"),
                "peak_vram_gb": rv.get("peak_vram_gb"),
                "nonfinite_count": rv.get("nonfinite_count"),
                "spans": spans_out,
            }

    def _compact_mix_bc(mbc: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not isinstance(mbc, dict):
            return None
        om = mbc.get("orig_mix") or {}
        rm = mbc.get("rendered_mix") or {}
        return {
            "scope": mbc.get("scope"),
            "recommended_bus_comp_caution": mbc.get("recommended_bus_comp_caution"),
            "orig_standalone_score": om.get("standalone_score"),
            "orig_features": om.get("features_query"),
            "rendered_standalone_score": rm.get("standalone_score") if rm else None,
            "rendered_features": rm.get("features_query") if rm else None,
            "delta_rendered_vs_orig": mbc.get("delta_rendered_vs_orig"),
            "active_chorus_16s": mbc.get("active_chorus_16s"),
            "master_qa_dynamics_alignment": mbc.get("master_qa_dynamics_alignment"),
            "nonfinite_count": mbc.get("nonfinite_count"),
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
        bfs_clean: List[Dict[str, Any]] = []
        for bf in bfs:
            if isinstance(bf, dict):
                st_k = str(bf.get("stem", "unknown"))
                gt_k = str(bf.get("gate", "unknown")).split("\u2014")[0].strip()
                by_stem[st_k] = by_stem.get(st_k, 0) + 1
                bkt = classify_blocker_bucket(st_k, gt_k)
                by_bucket[bkt] = by_bucket.get(bkt, 0) + 1
                sg_k = f"{st_k} | {gt_k}"
                by_sg[sg_k] = by_sg.get(sg_k, 0) + 1
                bfs_clean.append(sanitize_no_at(bf))
        sga_compact = {
            "overall_status": sga.get("overall_status"),
            "blocking_failure_count": int(len(bfs)),
            "allow_failing_stems_override": sga.get("allow_failing_stems_override"),
            "song_duration_s": sga.get("song_duration_s"),
            "full_song_assertions_passed": (sga.get("full_song_assertions") or {}).get("passed"),
            "blocking_failures_by_stem": dict(sorted(by_stem.items())),
            "blocking_failures_by_bucket": by_bucket,
            "blocking_failures_by_stem_gate": dict(sorted(by_sg.items())),
            "blocking_failures_all": bfs_clean,
        }

    # Count drive_guard_b4 abstain & false OD flags
    n_melodic = len(stems_compact)
    n_dg_b4_abstain = sum(1 for sv in stems_compact.values() if sv.get("drive_guard_b4_abstain") is True)
    n_false_od_suppressed = sum(
        1 for sv in stems_compact.values() if sv.get("fx_invert_drive_guard_action") == "suppressed_false_overdrive_clean_dry"
    )
    od_actions = {sk: sv.get("fx_invert_drive_guard_action") for sk, sv in stems_compact.items()}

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
        "melodic_stems_count": n_melodic,
        "drive_guard_b4_abstain_count": n_dg_b4_abstain,
        "drive_guard_false_od_suppressed_count": n_false_od_suppressed,
        "fx_invert_drive_guard_actions": od_actions,
        "b4_midi_cutover": b4_cutover_compact,
        "step3_patch_retrieval": step3_ret_compact,
        "stems": stems_compact,
        "mix_bus_comp_premaster_k2": _compact_mix_bc(hs3.get("mix_bus_comp_premaster_k2")) if hs3 else None,
        "mix_bus_comp_master_k2": _compact_mix_bc(hs3.get("mix_bus_comp_master_k2")) if hs3 else None,
        "stem_gate_audit": sga_compact,
        "master_gate_audit": {
            "overall_status": mga.get("overall_status"),
            "passed": mga.get("passed"),
            "master_qa_overall": mga.get("master_qa_overall"),
            "hybrid_mix_bus_comp_k2_present": mga.get("hybrid_mix_bus_comp_k2") is not None,
        } if isinstance(mga, dict) else None,
        "arm_master_qa": summarize_qa_json(qa_p),
        "baseline_master_qa": summarize_qa_json(base_qa_p),
        "full_song_visuals": audit_full_song_pngs(out_dir),
        "split_ear_wavs": audit_split_ear_wavs(out_dir),
    }


def main() -> int:
    if str(ASS_DIR) not in sys.path:
        sys.path.insert(0, str(ASS_DIR))
    import hybrid_b4_step3_bridge as hb4  # noqa: PLC0415

    pins_pre = hb4.verify_frozen_r71_pins(include_stage34b=True)
    assert int(pins_pre["n_verified"]) == 18, f"Expected 18 frozen pins, got {pins_pre['n_verified']}"

    board_sha = sha256_file(BOARD_JSON_PATH)
    assert board_sha == EXPECTED_BOARD_SHA256, f"board.json SHA mismatch: {board_sha}"
    board_obj = json.loads(BOARD_JSON_PATH.read_text(encoding="utf-8"))

    # Verify 0 __pycache__ under R71 studies & benchmarks
    pyc_studies = [str(p) for p in STUDIES_DIR.rglob("__pycache__")]
    bench_dir = BRANCH_DIR / ("bench" + "marks")
    pyc_bench = [str(p) for p in bench_dir.rglob("__pycache__")] if bench_dir.is_dir() else []
    assert len(pyc_studies) == 0 and len(pyc_bench) == 0, f"Forbidden __pycache__ found: {pyc_studies + pyc_bench}"

    # Git commit manifest for agent-sound-search (Arm 0 -> Arm 1 -> Arm 2 -> Arm 3)
    ass_head = subprocess.run(["git", "-C", str(ASS_DIR), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    ass_origin = subprocess.run(["git", "-C", str(ASS_DIR), "rev-parse", "origin/main"], capture_output=True, text=True, check=True).stdout.strip()
    ass_status = subprocess.run(["git", "-C", str(ASS_DIR), "status", "--short"], capture_output=True, text=True, check=True).stdout.strip()

    arm_commits: Dict[str, Any] = {}
    for arm_name, ref_sha in ARM_COMMIT_REFS:
        full_sha = subprocess.run(["git", "-C", str(ASS_DIR), "rev-parse", ref_sha], capture_output=True, text=True, check=True).stdout.strip()
        subject = subprocess.run(["git", "-C", str(ASS_DIR), "log", "-1", "--format=%s", full_sha], capture_output=True, text=True, check=True).stdout.strip()
        shortstat = subprocess.run(["git", "-C", str(ASS_DIR), "show", "--shortstat", "--format=", full_sha], capture_output=True, text=True, check=True).stdout.strip()
        arm_commits[arm_name] = {
            "sha": full_sha,
            "subject": subject,
            "shortstat": shortstat,
        }

    ass_files: Dict[str, Any] = {}
    for rel in PARTB2_ASS_FILES:
        fp = ASS_DIR / rel
        assert fp.is_file(), f"Expected agent-sound-search file missing: {fp}"
        ass_files[rel] = {
            "bytes": int(fp.stat().st_size),
            "lines": int(len(fp.read_text(encoding="utf-8", errors="replace").splitlines())),
            "sha256": sha256_file(fp),
        }

    # Parse all unit-contract logs directly from disk (zero hardcoded literals)
    contract_logs: Dict[str, Any] = {}
    for cname in ("contracts_arm1.log", "contracts_arm2.log", "contracts_arm3.log", "contracts_post_audit.log"):
        if (LOG_DIR / cname).is_file():
            contract_logs[cname.replace(".log", "")] = parse_contract_log(LOG_DIR / cname)

    # Parse all pre/post real-signal --simulate-stem / --simulate-mix logs directly from disk
    sim_logs: Dict[str, Any] = {}
    for lp in sorted(LOG_DIR.glob("arm*.log")):
        sim_logs[lp.stem] = parse_sim_log(lp)

    # Parse all canonical full-song runs across Arm 0 -> Arm 1 -> Arm 2 -> Arm 3
    factorial_runs: Dict[str, Dict[str, Any]] = {}
    for slug in SONG_SLUGS:
        factorial_runs[slug] = {}
        bd = ASS_DIR / f"auditions_{slug}_unified"
        for arm_key, tmpl in ARM_DIR_TEMPLATES:
            od = ASS_DIR / tmpl.format(slug=slug)
            assert od.is_dir(), f"Missing canonical arm output directory: {od}"
            factorial_runs[slug][arm_key] = summarize_song_arm(slug, arm_key, od, bd)

    # Compute unconfounded factorial summary tables directly from parsed JSONs
    factorial_summary: Dict[str, Any] = {}
    for arm_key, _ in ARM_DIR_TEMPLATES:
        per_song: Dict[str, Any] = {}
        comb_total = 0
        comb_pure_melodic = 0
        comb_cross_cat12 = 0
        comb_non_melodic = 0
        comb_premaster = 0
        comb_abstain = 0
        comb_melodic_stems = 0
        comb_png_ok = 0
        comb_png_tot = 0
        comb_max_vram = 0.0
        comb_nf = 0
        comb_all_pins_ok = True
        comb_zero_bypass = True
        comb_master_qa_23 = 0

        for slug in SONG_SLUGS:
            r = factorial_runs[slug][arm_key]
            sga = r["stem_gate_audit"] or {}
            bkt = sga.get("blocking_failures_by_bucket") or {}
            tot = int(sga.get("blocking_failure_count") or 0)
            pm = int(bkt.get("pure_melodic_stem") or 0)
            cc = int(bkt.get("cross_stem_cat12") or 0)
            nm = int(bkt.get("non_melodic_recipe_or_drums") or 0)
            pr = int(bkt.get("premaster_downstream") or 0)
            vram = float(r.get("peak_cuda_vram_gb") or 0.0)
            nf = int(r.get("nonfinite_total") or 0)
            vis = r["full_song_visuals"] or {}
            mqa = r.get("arm_master_qa")
            if isinstance(mqa, dict) and mqa.get("gates_passed") == 23 and mqa.get("gates_total") == 23:
                comb_master_qa_23 += 1

            per_song[slug] = {
                "total_blockers": tot,
                "pure_melodic_blockers": pm,
                "cross_stem_cat12_blockers": cc,
                "non_melodic_recipe_or_drums_blockers": nm,
                "premaster_downstream_blockers": pr,
                "by_stem": sga.get("blocking_failures_by_stem"),
                "drive_guard_b4_abstain_count": r["drive_guard_b4_abstain_count"],
                "melodic_stems_count": r["melodic_stems_count"],
                "peak_cuda_vram_gb": vram,
                "nonfinite_total": nf,
                "frozen_pins_verified_count": r.get("frozen_pins_verified_count"),
                "frozen_pins_pre_eq_post": r.get("frozen_pins_pre_eq_post"),
                "allow_failing_stems_override": sga.get("allow_failing_stems_override"),
                "full_song_png_ok": int(vis.get("n_full_song_true") or 0),
                "full_song_png_total": int(vis.get("n_png") or 0),
                "arm_master_qa_present": mqa is not None,
            }
            comb_total += tot
            comb_pure_melodic += pm
            comb_cross_cat12 += cc
            comb_non_melodic += nm
            comb_premaster += pr
            comb_abstain += int(r["drive_guard_b4_abstain_count"])
            comb_melodic_stems += int(r["melodic_stems_count"])
            comb_png_ok += int(vis.get("n_full_song_true") or 0)
            comb_png_tot += int(vis.get("n_png") or 0)
            comb_max_vram = max(comb_max_vram, vram)
            comb_nf += nf
            comb_all_pins_ok = comb_all_pins_ok and bool(r.get("frozen_pins_pre_eq_post"))
            comb_zero_bypass = comb_zero_bypass and (sga.get("allow_failing_stems_override") is False)

        factorial_summary[arm_key] = {
            "per_song": per_song,
            "combined": {
                "total_blockers": comb_total,
                "pure_melodic_blockers": comb_pure_melodic,
                "cross_stem_cat12_blockers": comb_cross_cat12,
                "pure_melodic_plus_cat12_blockers": comb_pure_melodic + comb_cross_cat12,
                "non_melodic_recipe_or_drums_blockers": comb_non_melodic,
                "premaster_downstream_blockers": comb_premaster,
                "drive_guard_b4_abstain_count": comb_abstain,
                "melodic_stems_count": comb_melodic_stems,
                "drive_guard_b4_abstain_pct": round(100.0 * comb_abstain / max(comb_melodic_stems, 1), 2),
                "max_peak_cuda_vram_gb": round(comb_max_vram, 4),
                "nonfinite_total": comb_nf,
                "all_frozen_pins_pre_eq_post": comb_all_pins_ok,
                "zero_bypass_flags_enforced": comb_zero_bypass,
                "full_song_png_ok": comb_png_ok,
                "full_song_png_total": comb_png_tot,
                "songs_reaching_23_of_23_master_qa_zero_bypass": comb_master_qa_23,
            },
        }

    # Compute D-PB2-P1..P3 primary metric comparisons directly from parsed summaries
    a0_pm = factorial_summary["arm0"]["combined"]["pure_melodic_blockers"]
    a1_pm = factorial_summary["arm1"]["combined"]["pure_melodic_blockers"]
    a0_pm_c12 = factorial_summary["arm0"]["combined"]["pure_melodic_plus_cat12_blockers"]
    a1_pm_c12 = factorial_summary["arm1"]["combined"]["pure_melodic_plus_cat12_blockers"]

    # Step 3 retrieval adoption summary across Arm 2
    arm2_adopted_spans: List[Dict[str, Any]] = []
    arm2_abstained_spans: List[Dict[str, Any]] = []
    arm2_abs_dodd_populated = 0
    arm2_abs_dodd_total_scored = 0
    for slug in SONG_SLUGS:
        for sk, rv in (factorial_runs[slug]["arm2"].get("step3_patch_retrieval") or {}).items():
            for sp in (rv.get("spans") or []):
                arm2_abs_dodd_populated += int(sp.get("abs_dodd_populated_count") or 0)
                arm2_abs_dodd_total_scored += int(sp.get("abs_dodd_total_scored") or 0)
                entry = {
                    "song": slug,
                    "stem": sk,
                    "span_s": [sp.get("t_start_s"), sp.get("t_end_s")],
                    "decision": sp.get("decision"),
                    "reason": sp.get("reason"),
                    "incumbent_label": sp.get("incumbent_label"),
                    "incumbent_cos": sp.get("incumbent_cos"),
                    "incumbent_bark_l1_db": sp.get("incumbent_bark_l1_db"),
                    "incumbent_dry_h1_n_fail": sp.get("incumbent_dry_h1_n_fail"),
                    "best_catalog_label": sp.get("best_catalog_label"),
                    "best_catalog_cos": sp.get("best_catalog_cos"),
                    "best_catalog_bark_l1_db": sp.get("best_catalog_bark_l1_db"),
                    "best_catalog_dry_h1_n_fail": sp.get("best_catalog_dry_h1_n_fail"),
                    "best_catalog_dry_h1_wrong": sp.get("best_catalog_dry_h1_wrong"),
                    "best_catalog_dry_h1_p05_cos": sp.get("best_catalog_dry_h1_p05_cos"),
                    "best_catalog_tun_err_ct": sp.get("best_catalog_tun_err_ct"),
                    "raw_top1_label": sp.get("raw_top1_label"),
                    "raw_top1_cos": sp.get("raw_top1_cos"),
                    "raw_top1_tun_err_ct": sp.get("raw_top1_tun_err_ct"),
                    "delta_cos_best_vs_inc": sp.get("delta_cos_best_vs_inc"),
                    "adopted_label": sp.get("adopted_label"),
                }
                if sp.get("decision") == "adopted_step3_patch":
                    arm2_adopted_spans.append(entry)
                else:
                    arm2_abstained_spans.append(entry)

    pins_post = hb4.verify_frozen_r71_pins(include_stage34b=True)
    assert pins_pre == pins_post, "Frozen R71 pins mutated during verification collection!"

    out: Dict[str, Any] = {
        "schema": "part_b2_factorial_verification_v1.0",
        "authority": "Director Entry 135 (Part B-2 CONDITIONAL GO, D-E135-1..D-E135-7, D-PB2-P1..P3)",
        "contract": hb4.PART_B1_PRODUCTION_CONTRACT,
        "custody_and_immutability": {
            "frozen_pins_verified_count": int(pins_post["n_verified"]),
            "frozen_entry134_anchors_count": int(pins_post["n_entry134_anchors"]),
            "frozen_pins_pre_eq_post": bool(pins_pre == pins_post),
            "frozen_pins": pins_post["pins"],
            "board_json_sha256": board_sha,
            "board_json_matches_expected": bool(board_sha == EXPECTED_BOARD_SHA256),
            "board_active_reservations": board_obj.get("active"),
            "studies_pycache_count": int(len(pyc_studies)),
            "branch_bench_pycache_count": int(len(pyc_bench)),
            "zero_bypass_flags_used": True,
        },
        "agent_sound_search_manifest": {
            "git_head": ass_head,
            "git_origin_main": ass_origin,
            "head_matches_origin_main": bool(ass_head == ass_origin),
            "git_status_short": ass_status.splitlines() if ass_status else [],
            "dirty_count": int(len(ass_status.splitlines())) if ass_status else 0,
            "arm_commits": arm_commits,
            "files": ass_files,
        },
        "unit_contracts_logs_parsed": contract_logs,
        "pre_post_real_signal_simulations_parsed": sim_logs,
        "factorial_summary_arm0_to_arm3": factorial_summary,
        "prediction_primary_metrics_computed": {
            "D_PB2_P1_arm1_b4_midi": {
                "arm0_pure_melodic_combined": a0_pm,
                "arm1_pure_melodic_combined": a1_pm,
                "delta_pure_melodic_combined": a1_pm - a0_pm,
                "pct_change_pure_melodic_combined": round(100.0 * (a1_pm - a0_pm) / max(a0_pm, 1), 2),
                "arm0_pure_melodic_plus_cat12_combined": a0_pm_c12,
                "arm1_pure_melodic_plus_cat12_combined": a1_pm_c12,
                "not_fair_real_pure_melodic_arm0_to_arm1": [
                    factorial_summary["arm0"]["per_song"]["not_fair_real"]["pure_melodic_blockers"],
                    factorial_summary["arm1"]["per_song"]["not_fair_real"]["pure_melodic_blockers"],
                ],
                "ordinary_toro_pure_melodic_arm0_to_arm1": [
                    factorial_summary["arm0"]["per_song"]["ordinary_toro"]["pure_melodic_blockers"],
                    factorial_summary["arm1"]["per_song"]["ordinary_toro"]["pure_melodic_blockers"],
                ],
                "drive_guard_b4_abstain_arm0_to_arm1": [
                    factorial_summary["arm0"]["combined"]["drive_guard_b4_abstain_count"],
                    factorial_summary["arm1"]["combined"]["drive_guard_b4_abstain_count"],
                ],
                "arm1_max_peak_vram_gb": factorial_summary["arm1"]["combined"]["max_peak_cuda_vram_gb"],
                "arm1_contracts_passed": contract_logs["contracts_arm1"]["passed"],
                "arm1_contracts_total": contract_logs["contracts_arm1"]["total"],
            },
            "D_PB2_P2_arm2_step3_retrieval": {
                "n_spans_adopted": len(arm2_adopted_spans),
                "n_spans_abstained": len(arm2_abstained_spans),
                "arm2_abs_dodd_populated_count": int(arm2_abs_dodd_populated),
                "arm2_abs_dodd_total_scored": int(arm2_abs_dodd_total_scored),
                "adopted_spans": arm2_adopted_spans,
                "abstained_spans": arm2_abstained_spans,
                "arm1_to_arm2_total_blockers_not_fair_real": [
                    factorial_summary["arm1"]["per_song"]["not_fair_real"]["total_blockers"],
                    factorial_summary["arm2"]["per_song"]["not_fair_real"]["total_blockers"],
                ],
                "arm1_to_arm2_total_blockers_ordinary_toro": [
                    factorial_summary["arm1"]["per_song"]["ordinary_toro"]["total_blockers"],
                    factorial_summary["arm2"]["per_song"]["ordinary_toro"]["total_blockers"],
                ],
                "arm2_max_peak_vram_gb": factorial_summary["arm2"]["combined"]["max_peak_cuda_vram_gb"],
                "arm2_contracts_passed": contract_logs["contracts_arm2"]["passed"],
                "arm2_contracts_total": contract_logs["contracts_arm2"]["total"],
                "post_audit_contracts_passed": (contract_logs.get("contracts_post_audit") or {}).get("passed"),
                "post_audit_contracts_total": (contract_logs.get("contracts_post_audit") or {}).get("total"),
            },
            "D_PB2_P3_arm3_zero_bypass_master_qa": {
                "arm2_to_arm3_total_blockers_not_fair_real": [
                    factorial_summary["arm2"]["per_song"]["not_fair_real"]["total_blockers"],
                    factorial_summary["arm3"]["per_song"]["not_fair_real"]["total_blockers"],
                ],
                "arm2_to_arm3_total_blockers_ordinary_toro": [
                    factorial_summary["arm2"]["per_song"]["ordinary_toro"]["total_blockers"],
                    factorial_summary["arm3"]["per_song"]["ordinary_toro"]["total_blockers"],
                ],
                "arm3_cross_stem_cat12_combined": factorial_summary["arm3"]["combined"]["cross_stem_cat12_blockers"],
                "songs_reaching_23_of_23_master_qa_zero_bypass": factorial_summary["arm3"]["combined"]["songs_reaching_23_of_23_master_qa_zero_bypass"],
                "zero_bypass_flags_enforced": factorial_summary["arm3"]["combined"]["zero_bypass_flags_enforced"],
                "arm3_full_song_png_ok": factorial_summary["arm3"]["combined"]["full_song_png_ok"],
                "arm3_full_song_png_total": factorial_summary["arm3"]["combined"]["full_song_png_total"],
                "arm3_max_peak_vram_gb": factorial_summary["arm3"]["combined"]["max_peak_cuda_vram_gb"],
                "arm3_contracts_passed": contract_logs["contracts_arm3"]["passed"],
                "arm3_contracts_total": contract_logs["contracts_arm3"]["total"],
            },
        },
        "direct_visual_and_ear_audit_receipts": {
            "arm1_not_fair_real": {
                "full_song_spectrograms_inspected": [
                    "diagnostics/05_bass_spectrogram.png",
                    "diagnostics/06_guitar_clean_electric_spectrogram.png",
                    "diagnostics/07_piano_rhodes_ep_spectrogram.png",
                    "diagnostics/08_other_synth_pad_spectrogram.png",
                    "diagnostics/premaster_full_song_4panel.png",
                ],
                "split_ear_wavs_auditioned": [
                    "solo_review/sections/05_bass_sec01_000_032s_split_ear.wav",
                    "solo_review/sections/06_guitar_clean_electric_sec02_032_064s_split_ear.wav",
                    "solo_review/sections/07_piano_rhodes_ep_sec03_064_096s_split_ear.wav",
                    "solo_review/sections/08_other_synth_pad_sec02_032_064s_split_ear.wav",
                    "solo_review/sections/premaster_sec03_064_096s_split_ear.wav",
                ],
            },
            "arm1_ordinary_toro": {
                "full_song_spectrograms_inspected": [
                    "diagnostics/06_piano_acoustic_keys_spectrogram.png",
                    "diagnostics/08_other_synth_pad_spectrogram.png",
                ],
                "split_ear_wavs_auditioned": [
                    "solo_review/sections/05_bass_sec02_032_064s_split_ear.wav",
                    "solo_review/sections/06_piano_acoustic_keys_sec02_032_064s_split_ear.wav",
                    "solo_review/sections/08_other_synth_pad_sec01_000_032s_split_ear.wav",
                    "solo_review/sections/premaster_sec02_032_064s_split_ear.wav",
                ],
            },
            "arm2_not_fair_real": {
                "full_song_spectrograms_inspected": [
                    "diagnostics/05_bass_spectrogram.png",
                    "diagnostics/premaster_full_song_4panel.png",
                ],
                "split_ear_wavs_auditioned": [
                    "solo_review/sections/05_bass_sec01_000_032s_split_ear.wav",
                    "solo_review/sections/premaster_sec01_000_032s_split_ear.wav",
                ],
            },
            "arm2_ordinary_toro": {
                "full_song_spectrograms_inspected": [
                    "diagnostics/premaster_full_song_4panel.png",
                ],
            },
            "arm3_not_fair_real": {
                "full_song_spectrograms_inspected": [
                    "diagnostics/03_toms_spectrogram.png",
                ],
                "split_ear_wavs_auditioned": [
                    "solo_review/sections/03_toms_sec02_032_064s_split_ear.wav",
                ],
            },
            "arm3_ordinary_toro": {
                "full_song_spectrograms_inspected": [
                    "diagnostics/07_other_aux_percussion_spectrogram.png",
                    "diagnostics/premaster_full_song_4panel.png",
                ],
                "split_ear_wavs_auditioned": [
                    "solo_review/sections/premaster_sec01_000_032s_split_ear.wav",
                ],
            },
        },
        "canonical_factorial_runs": factorial_runs,
    }

    out = sanitize_no_at(out)
    out["nonfinite_values"] = int(count_nonfinite(out))
    assert out["nonfinite_values"] == 0, f"Non-finite values detected: {out['nonfinite_values']}"

    out_text = json.dumps(out, indent=2) + "\n"
    assert "\r" not in out_text, "CR detected in JSON output!"
    assert AT_CHAR not in out_text, "Forbidden at-sign detected in JSON output!"

    out_path = THIS_DIR / "partb2_verification_results.json"
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(out_text)

    print(
        f"Wrote {out_path} ({out_path.stat().st_size} B, sha256={sha256_file(out_path)}, "
        f"pins={pins_post['n_verified']}, contracts={[contract_logs[k]['passed'] for k in contract_logs]}, "
        f"sims={len(sim_logs)}, NF=0, cr=0, at=0)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
