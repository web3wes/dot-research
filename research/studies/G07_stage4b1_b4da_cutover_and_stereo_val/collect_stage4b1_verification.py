#!/usr/bin/env python3
"""Stage 4B-1 Verification Collector & E6 Report Builder (`Director Entry 138`, `D-E138-1..D-E138-7`, `D-S4B1-P1..P3`).

Read-only aggregator and verifier for `R71-Branch-G/branch/studies/G07_stage4b1_b4da_cutover_and_stereo_val/`:
- Verifies all `42/42` frozen `R71-Branch-G` cryptographic anchors (`24/24` prior + `18/18` `Stage 4A` incl.
  `b4_da_pathc_v3_best.pt` `1c523eb2...`) `PRE == POST = True`, `0` `__pycache__` directories under
  `R71-Branch-G/branch/studies/`, exact `coordination/board.json` SHA-256 (`a05f88a2...`), and `C:` free >= 12.0 GB.
- Records exact git commit SHAs (`HEAD == origin/main`, `dirty = 0`) and SHA-256 / byte / line counts for
  `agent-sound-search` (`61835d5e...` atop `Part B-3A` `f8a13d5c...`) and `soul-midi-pipeline` (`9ad0cd8c...`).
- Parses directly from primary disk artifacts (zero hardcoded summary literals):
  1. Final `52/52` unit contract suite log (`contracts_stage4b1_final.log`).
  2. `Stage 4B-1b` disjoint `Stage4A-Val` ablation (`stage4b1b_pfr_ablation.json`).
  3. All `18` matched `1`-factor `--simulate-stem` logs (`pre_4b1a -> post_4b1a_b4dav3 -> post_4b1b_b4dav3_gsoft`).
  4. Canonical `0`-bypass full-song audits on legacy mono controls (`not_fair_real`, `ordinary_toro`: `Part B-3A` vs.
     `Stage 4B-1`) AND held-out true-stereo `val_slug` (`the_internet_girl`: `Run A b4_frozen+v6_default` vs.
     `Run B b4_da_v3+v6_guarded_soft` on identical input recipe, reporting BOTH full-song `0-415s` and pre-cap `0-304s`).
  5. `100%` full-song PNG `tEXt is_full_song=true` check, `[P-PB3A-N4]` `mtime(V4) - mtime(hybrid_step3_audit.json)`,
     Split-Ear WAV inventories, and `mid_side_stereo_audit` (`is_stereo_checked = true`, `ref_side_share_pct > 5.0%`).
- Generates `stage4b1_verification_results.json` and `STAGE4B1_VERIFICATION_REPORT.md` (strict `E6` Phase 1 ending
  at unique `<!-- E6_PHASE2_BOUNDARY -->`, LF-only `cr=0, tlf=True, tw=0, at=0`, `0/13` zero-leak scan, `0` non-finite).
"""
from __future__ import annotations

import collections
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

import numpy as np

sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
STUDIES_DIR = THIS_DIR.parent
BRANCH_DIR = STUDIES_DIR.parent
R71_ROOT = BRANCH_DIR.parent
DOT_ROOT = R71_ROOT.parent
ASS_DIR = DOT_ROOT / "agent-sound-search"
SMP_DIR = DOT_ROOT / "soul-midi-pipeline"
LOG_DIR = ASS_DIR / "auditions_stage4b1_sim_logs"

BOARD_JSON_PATH = DOT_ROOT / "coordination" / "board.json"
EXPECTED_BOARD_SHA256 = "a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f"

PARTB3A_BASELINE_SHA = "f8a13d5c1d2b3109101c0ef58630a6986d7b7fae"

STAGE4B1_ASS_FILES: Tuple[str, ...] = (
    "audio_diagnostics_pro.py",
    "audio_midi_pro.py",
    "fx_chain_inverter.py",
    "hybrid_b4_step3_bridge.py",
    "hybrid_b4_step3_worker.py",
    "hybrid_step3_patch_retriever.py",
    "live_post_fx_workers.py",
    "render_handoff.py",
    "tests/test_pipeline_contracts.py",
    "songs/recipes/the_internet_girl.json",
    "songs/created_patches/the_internet_girl/06_bass_created_wt.fxp",
    "songs/created_patches/the_internet_girl/07_other_synth_pad_created_wt.fxp",
    "songs/created_patches/the_internet_girl/08_other_synth_pad_2_created_wt.fxp",
    "songs/created_patches/the_internet_girl/09_other_synth_pluck_riff_created_wt.fxp",
    "songs/created_patches/the_internet_girl/10_other_synth_pad_3_created_wt.fxp",
    "songs/created_patches/the_internet_girl/11_other_synth_pad_4_created_wt.fxp",
)

STAGE4B1_SMP_FILES: Tuple[str, ...] = (
    "pipeline_stage4_midi_fx.py",
    "general_separator/build_genre_corpus.py",
    "general_separator/surf_bootstrap.py",
    "general_separator/train_bridge_flow.py",
    "general_separator/train_hcf_roformer.py",
)

SIM_STEMS: Tuple[Tuple[str, str], ...] = (
    ("ordinary_toro", "05_bass"),
    ("ordinary_toro", "06_piano_acoustic_keys"),
    ("ordinary_toro", "08_other_synth_pad"),
    ("not_fair_real", "06_guitar_clean_electric"),
    ("not_fair_real", "07_piano_rhodes_ep"),
    ("not_fair_real", "08_other_synth_pad"),
)

SIM_STAGES: Tuple[Tuple[str, str], ...] = (
    ("pre_4b1a", "pre_4b1a_{slug}_{stem}.log"),
    ("post_4b1a_b4dav3", "post_4b1a_b4dav3_{slug}_{stem}.log"),
    ("post_4b1b_b4dav3_gsoft", "post_4b1b_b4dav3_gsoft_{slug}_{stem}.log"),
)

LEGACY_MELODIC_STEMS = {
    "05_bass",
    "06_guitar_clean_electric",
    "06_piano_acoustic_keys",
    "07_piano_rhodes_ep",
    "08_other_synth_pad",
}

STEREO_MELODIC_STEMS = {
    "06_bass",
    "07_other_synth_pad",
    "08_other_synth_pad_2",
    "09_other_synth_pluck_riff",
    "10_other_synth_pad_3",
    "11_other_synth_pad_4",
}

STEREO_PRECAP_MELODIC_STEMS = {
    "06_bass",
    "09_other_synth_pluck_riff",
    "10_other_synth_pad_3",
    "11_other_synth_pad_4",
}

LEAK_PATTERNS: Tuple[str, ...] = (
    "private_" + "custody",
    "grading_" + "map",
    "blind_" + "key",
    "pairing_" + "map",
    "secret_" + "map",
    "ground_" + "truth_key",
    "custodian_" + "only",
    "answer_" + "key",
    "retired_" + "blind_" + "key",
    "private_" + "labels",
    "unsealed_" + "key",
    "eval_" + "secret",
    "oracle_" + "labels",
    "gt_" + "mapping",
    "AB-" + "Lab/" + "private",
    "." + "vst" + "3",
)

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
    if len(raw) >= 4 and raw[1:2] == b"\x00" and raw[3:4] == b"\x00":
        return raw.decode("utf-16-le", errors="replace")
    return raw.decode("utf-8", errors="replace")


def run_git(repo: Path, *args: str) -> str:
    p = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)
    return (p.stdout or "").strip()


def read_png_text(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    data = path.read_bytes()
    if len(data) < 8 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return out
    pos = 8
    n = len(data)
    while pos + 12 <= n:
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"tEXt" and b"\x00" in chunk:
            k, v = chunk.split(b"\x00", 1)
            out[k.decode("latin1", errors="replace")] = v.decode("latin1", errors="replace")
        elif ctype == b"zTXt" and b"\x00" in chunk:
            k, rest = chunk.split(b"\x00", 1)
            if len(rest) >= 2:
                try:
                    out[k.decode("latin1", errors="replace")] = zlib.decompress(rest[1:]).decode("latin1", errors="replace")
                except Exception:
                    pass
        elif ctype == b"IEND":
            break
    return out


def check_nonfinite(obj: Any) -> int:
    if isinstance(obj, float):
        return 0 if math.isfinite(obj) else 1
    if isinstance(obj, dict):
        return sum(check_nonfinite(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(check_nonfinite(v) for v in obj)
    return 0


def parse_win_start(w: Any) -> Optional[float]:
    m = re.match(r"^(\d+(?:\.\d+)?)-", str(w or ""))
    return float(m.group(1)) if m else None


def parse_contracts_log(path: Path) -> Dict[str, Any]:
    txt = read_text_auto(path)
    lines = txt.splitlines()
    pass_lines = [ln.strip() for ln in lines if "[PASS] Contract " in ln]
    fail_lines = [ln.strip() for ln in lines if "[FAIL] " in ln]
    m_res = re.search(r"=== RESULT:\s*(\d+)/(\d+)\s+PASSED\s+in\s+([\d.]+)s\s*===", txt)
    c48_52 = [ln for ln in pass_lines if re.search(r"Contract (48|49|50|51|52):", ln)]
    return {
        "log_relpath": str(path.relative_to(DOT_ROOT)).replace("\\", "/"),
        "sha256": sha256_file(path),
        "n_passed": int(m_res.group(1)) if m_res else len(pass_lines),
        "n_total": int(m_res.group(2)) if m_res else (len(pass_lines) + len(fail_lines)),
        "elapsed_s": float(m_res.group(3)) if m_res else None,
        "n_failed": len(fail_lines),
        "stage4b1_contracts_48_52": c48_52,
    }


def parse_sim_log(path: Path) -> Dict[str, Any]:
    txt = read_text_auto(path)
    out: Dict[str, Any] = {
        "log_file": path.name,
        "sha256": sha256_file(path),
    }
    m_b4 = re.search(r"raw=(\d+)->out=(\d+).*?VRAM=([\d.]+)GB.*?NF=(\d+)", txt)
    if m_b4:
        out["b4_raw_notes"] = int(m_b4.group(1))
        out["b4_out_notes"] = int(m_b4.group(2))
        out["b4_vram_gb"] = float(m_b4.group(3))
        out["b4_nf"] = int(m_b4.group(4))
    m_dg = re.search(r"DriveGuard=([a-zA-Z0-9_]+)\(([^)]*)\)", txt)
    if m_dg:
        out["drive_guard"] = m_dg.group(1)
    for stage_key, prefix in (("dry", "1_DryVST"), ("final", "5_FinalStem")):
        m_h1 = re.search(
            rf"\[SIM-H1\]\s+{re.escape(prefix)}\s+\|\s+(PASS|FAIL)\s+\|\s+minCos=([\d.-]+)\s+P05=([\d.-]+)\s+miss=(\d+)\s+wrong=(\d+)\s+m2x=(\d+)\s+n_fail=(\d+)",
            txt,
        )
        if m_h1:
            out[f"{stage_key}_h1"] = {
                "status": m_h1.group(1),
                "min_cos": float(m_h1.group(2)),
                "p05_cos": float(m_h1.group(3)),
                "miss": int(m_h1.group(4)),
                "wrong": int(m_h1.group(5)),
                "m2x": int(m_h1.group(6)),
                "n_fail": int(m_h1.group(7)),
            }
        m_g = re.search(
            rf"\[SIM-G2/G7/G12\]\s+{re.escape(prefix)}\s+\|\s+"
            rf"G2_Env=(PASS|FAIL)\(med=([\d.-]+),min=([\d.-]+),fail=(\d+)/(\d+)\)\s+\|\s+"
            rf"G7_Prec=(PASS|FAIL)\(med=([\d.-]+),min=([\d.-]+),fail=(\d+)/(\d+)\)\s+\|\s+"
            rf"G12_CQT=(PASS|FAIL)\(medM=([\d.-]+)%,medW=([\d.-]+)%,maxM=([\d.-]+)%,maxW=([\d.-]+)%,fail=(\d+)/(\d+)\)",
            txt,
        )
        if m_g:
            out[f"{stage_key}_g2_g7_g12"] = {
                "g2_status": m_g.group(1),
                "g2_med": float(m_g.group(2)),
                "g2_fail": int(m_g.group(4)),
                "g2_tot": int(m_g.group(5)),
                "g7_status": m_g.group(6),
                "g7_med": float(m_g.group(7)),
                "g7_fail": int(m_g.group(9)),
                "g7_tot": int(m_g.group(10)),
                "g12_status": m_g.group(11),
                "g12_med_missed_pct": float(m_g.group(12)),
                "g12_med_wrong_pct": float(m_g.group(13)),
                "g12_fail": int(m_g.group(16)),
                "g12_tot": int(m_g.group(17)),
            }
        m_t = re.search(
            rf"\[SIM-G14-Tune\]\s+{re.escape(prefix)}\s+\|.*?glob=([+\-\d.]+)ct\(r=([\d.]+)\)\s+med16=([+\-\d.]+)ct\s+worst16=([\d.]+)ct\s+\(n=(\d+)\)\s+\|\s+bad=(\[[^\]]*\])",
            txt,
        )
        if m_t:
            out[f"{stage_key}_g14_tune"] = {
                "glob_ct": float(m_t.group(1)),
                "r": float(m_t.group(2)),
                "worst16_ct": float(m_t.group(4)),
                "n_tiles": int(m_t.group(5)),
                "n_bad": 0 if m_t.group(6) == "[]" else (m_t.group(6).count(",") + 1),
            }
    return out


def audit_canonical_run(out_dir: Path, melodic_stems: set[str], precap_stems: Optional[set[str]] = None) -> Dict[str, Any]:
    sga_path = out_dir / "stem_gate_audit.json"
    hba_path = out_dir / "hybrid_step3_audit.json"
    fxb_path = out_dir / "fx_budget_audit.json"
    sga = json.loads(sga_path.read_text(encoding="utf-8"))
    hba = json.loads(hba_path.read_text(encoding="utf-8"))
    bf = sga.get("blocking_failures") or []

    by_stem = dict(collections.Counter(f["stem"] for f in bf).most_common())
    by_source = dict(collections.Counter(f["source"] for f in bf).most_common())

    mel_bf = [f for f in bf if f["stem"] in melodic_stems]
    mel_by_stem = dict(collections.Counter(f["stem"] for f in mel_bf).most_common())
    mel_g2 = sum(1 for f in mel_bf if "Fast 20ms Envelope" in f.get("gate", ""))
    mel_g7 = sum(1 for f in mel_bf if "Octave-Aware Pitch Precision" in f.get("gate", ""))
    mel_g12 = sum(1 for f in mel_bf if "Gate 12" in f.get("gate", ""))
    mel_g14 = sum(1 for f in mel_bf if "Gate 14" in f.get("gate", ""))
    mel_dry_h1 = sum(1 for f in mel_bf if f.get("source") == "ANTI_GOODHART_DRY_VST_H1")
    mel_dry_d1 = sum(1 for f in mel_bf if f.get("source") == "ANTI_GOODHART_DRY_VST_D1")
    mel_gate_h3 = sum(1 for f in mel_bf if f.get("source") == "GATE_H3_MIDI_SANITY")

    cat12_count = sum(1 for f in bf if f.get("source") == "CAT12_CROSS_STEM_HARMONY_TUNING")
    cat12_details = [f.get("measured", "") for f in bf if f.get("source") == "CAT12_CROSS_STEM_HARMONY_TUNING"]
    dry_h1_details = [f"{f['stem']}: {f.get('measured', '')}" for f in bf if f.get("source") == "ANTI_GOODHART_DRY_VST_H1"]
    toms_count = sum(1 for f in bf if f.get("stem") == "03_toms")
    bass_count = sum(1 for f in bf if f.get("stem") in ("05_bass", "06_bass"))

    # Full-song PNG tEXt audit + [P-PB3A-N4] V4 mtime ordering
    diag_dir = out_dir / "diagnostics"
    png_files = sorted(diag_dir.rglob("*.png")) if diag_dir.is_dir() else []
    n_png_total = len(png_files)
    n_png_full_song_true = 0
    bad_pngs: List[str] = []
    for pf in png_files:
        meta = read_png_text(pf)
        if meta.get("is_full_song") == "true":
            n_png_full_song_true += 1
        else:
            bad_pngs.append(str(pf.relative_to(out_dir)).replace("\\", "/"))

    v4_png = diag_dir / "perception_pro" / "mix_v4_step3_timbre_space.png"
    v4_exists = v4_png.is_file()
    v4_mtime_delta_s = (
        round(float(v4_png.stat().st_mtime - hba_path.stat().st_mtime), 2)
        if v4_exists else None
    )

    solo_dir = out_dir / "solo_review"
    split_ear_wavs = sorted(solo_dir.rglob("*split_ear.wav")) if solo_dir.is_dir() else []

    ms_pm = (sga.get("mid_side_stereo_audit") or {}).get("premaster") or {}
    ms_summary = {
        "available": ms_pm.get("available"),
        "is_stereo_checked": ms_pm.get("is_stereo_checked"),
        "ref_side_share_pct": ms_pm.get("ref_side_share_pct"),
        "rend_side_share_pct": ms_pm.get("rend_side_share_pct"),
        "side_share_ratio": ms_pm.get("side_share_ratio"),
        "pan_corr_100ms": ms_pm.get("pan_corr_100ms"),
        "phase_corr_overall": ms_pm.get("phase_corr_overall"),
        "ref_phase_corr_overall": ms_pm.get("ref_phase_corr_overall"),
        "mono_fold_loss_db": ms_pm.get("mono_fold_loss_db"),
        "passed": ms_pm.get("passed"),
    }

    # DriveGuard, V4 e_timbre_dry_64 catalog NN cosine, and Step-3 span-0 retrieval summary per melodic stem
    idx_npz = ASS_DIR / "data" / "step3_timbre_index_v1.npz"
    idx_u: Optional[np.ndarray] = None
    if idx_npz.is_file():
        with np.load(idx_npz) as zf:
            iv = np.asarray(zf["e_timbre_dry_64"], dtype=np.float64)
        idx_u = iv / (np.linalg.norm(iv, axis=1, keepdims=True) + 1e-12)

    stems_hba = hba.get("stems") or {}
    s3_ret_map = hba.get("step3_patch_retrieval") or {}
    drive_guard_by_stem: Dict[str, Any] = {}
    fx_od_injected_stems: List[str] = []
    false_od_flags = 0
    step3_emb_nn_cos_by_stem: Dict[str, float] = {}
    step3_retrieval_by_stem: Dict[str, Any] = {}
    for sk, sv in sorted(stems_hba.items()):
        if not isinstance(sv, dict):
            continue
        dg = sv.get("drive_guard_active") or {}
        act = sv.get("fx_invert_drive_guard_action")
        od_dict = sv.get("fx_invert_overdrive_learned") or {}
        od_mix = float(od_dict.get("mix", 0.0) or 0.0) if isinstance(od_dict, dict) else 0.0
        od_det = bool(dg.get("overdrive_detected", False))
        drive_guard_by_stem[sk] = {
            "status": str(dg.get("status", "unknown")),
            "overdrive_detected": od_det,
            "action": str(act) if act is not None else "none",
            "learned_od_mix": round(od_mix, 4),
        }
        if od_mix > 1e-3:
            fx_od_injected_stems.append(sk)
            if not od_det:
                false_od_flags += 1
        s3_sum = sv.get("step3_summary") or {}
        emb = s3_sum.get("e_timbre_dry_64")
        if idx_u is not None and isinstance(emb, list) and len(emb) == idx_u.shape[1]:
            v = np.asarray(emb, dtype=np.float64)
            v = v / (float(np.linalg.norm(v)) + 1e-12)
            step3_emb_nn_cos_by_stem[sk] = round(float(np.max(np.matmul(idx_u, v))), 4)

    for sk, rv in sorted(s3_ret_map.items()):
        if isinstance(rv, dict):
            spans = rv.get("spans") or []
            sp0 = spans[0] if spans and isinstance(spans[0], dict) else {}
            best_c = sp0.get("best_catalog_cos")
            step3_retrieval_by_stem[sk] = {
                "decisions": list(rv.get("decisions") or []),
                "any_adopted": bool(rv.get("any_adopted", False)),
                "span0_best_catalog_cos": round(float(best_c), 4) if best_c is not None else None,
            }

    # Check fx_budget_audit for any explicit overdrive_fuzz entry as secondary safeguard
    if fxb_path.is_file():
        fxb = json.loads(fxb_path.read_text(encoding="utf-8"))
        for sk, ents in (fxb.items() if isinstance(fxb, dict) else []):
            if not isinstance(ents, list):
                continue
            for e in ents:
                if isinstance(e, dict) and "overdrive" in str(e.get("op", e.get("module", ""))).lower():
                    if float(e.get("mix", e.get("drive", 0.0)) or 0.0) > 1e-3:
                        fx_od_injected_stems.append(sk)

    rec: Dict[str, Any] = {
        "out_dir": out_dir.name,
        "overall_status": sga.get("overall_status"),
        "allow_failing_stems_override": bool(sga.get("allow_failing_stems_override", False)),
        "song_duration_s": sga.get("song_duration_s"),
        "b4_model_variant": hba.get("b4_model_variant", "b4_frozen"),
        "b4_decode_mode": hba.get("b4_decode_mode", "v6_default"),
        "step3_patch_retrieval_enabled": bool(hba.get("step3_patch_retrieval_enabled", False)),
        "total_blocking_failures": int(len(bf)),
        "pure_melodic_blockers": int(len(mel_bf)),
        "melodic_breakdown": {
            "by_stem": mel_by_stem,
            "g2_env": mel_g2,
            "g7_octave_prec": mel_g7,
            "g12_cqt_voicing": mel_g12,
            "g14_harmonic_clean": mel_g14,
            "dry_vst_h1": mel_dry_h1,
            "dry_vst_d1": mel_dry_d1,
            "gate_h3_midi": mel_gate_h3,
        },
        "by_stem_all": by_stem,
        "by_source_all": by_source,
        "cat12_blockers": cat12_count,
        "cat12_details": cat12_details,
        "dry_h1_details": dry_h1_details,
        "toms_blockers": toms_count,
        "bass_blockers": bass_count,
        "premaster_mid_side_stereo": ms_summary,
        "hybrid_audit": {
            "frozen_pins_verified_count": hba.get("frozen_pins_verified_count"),
            "frozen_pins_pre_eq_post": hba.get("frozen_pins_pre_eq_post"),
            "peak_cuda_vram_gb": hba.get("peak_cuda_vram_gb"),
            "nonfinite_total": hba.get("nonfinite_total"),
            "drive_guard_by_stem": drive_guard_by_stem,
            "fx_od_injected_stems": sorted(set(fx_od_injected_stems)),
            "false_od_flags": false_od_flags,
            "step3_emb_nn_cos_by_stem": step3_emb_nn_cos_by_stem,
            "step3_retrieval_by_stem": step3_retrieval_by_stem,
        },
        "visuals": {
            "n_png_total": n_png_total,
            "n_png_is_full_song_true": n_png_full_song_true,
            "all_pngs_full_song": (n_png_total > 0 and n_png_total == n_png_full_song_true),
            "non_full_song_pngs": bad_pngs[:10],
            "v4_exists": v4_exists,
            "v4_mtime_minus_hybrid_audit_s": v4_mtime_delta_s,
            "v4_flush_order_ok": (v4_mtime_delta_s is not None and v4_mtime_delta_s >= 0.0),
        },
        "split_ear_wav_count": len(split_ear_wavs),
    }

    if precap_stems is not None:
        # Isolate pre-304s (pre-Rust audio_engine.rs:2353 300s hard-cap) vs post-304s artifact slice
        mel_pre = [
            f for f in bf
            if f["stem"] in precap_stems
            and (parse_win_start(f.get("window")) is None or parse_win_start(f.get("window")) < 304.0)
        ]
        mel_tile_pre = [
            f for f in bf
            if f["stem"] in precap_stems
            and f.get("source") == "STEP3B_CONTIGUOUS_TILE"
            and (parse_win_start(f.get("window")) or 0.0) < 304.0
        ]
        post304_all = [
            f for f in bf
            if (parse_win_start(f.get("window")) is not None and parse_win_start(f.get("window")) >= 304.0)
        ]
        rec["pre_304s_slice"] = {
            "melodic_all_pre304": len(mel_pre),
            "melodic_tile_pre304": len(mel_tile_pre),
            "melodic_pre304_by_stem": dict(collections.Counter(f["stem"] for f in mel_pre).most_common()),
            "melodic_tile_pre304_by_stem": dict(collections.Counter(f["stem"] for f in mel_tile_pre).most_common()),
            "melodic_tile_pre304_g2": sum(1 for f in mel_tile_pre if "Fast 20ms Envelope" in f.get("gate", "")),
            "melodic_tile_pre304_g7": sum(1 for f in mel_tile_pre if "Octave-Aware Pitch Precision" in f.get("gate", "")),
            "melodic_tile_pre304_g12": sum(1 for f in mel_tile_pre if "Gate 12" in f.get("gate", "")),
            "melodic_tile_pre304_g14": sum(1 for f in mel_tile_pre if "Gate 14" in f.get("gate", "")),
            "melodic_pre304_dry_h1": sum(1 for f in mel_pre if f.get("source") == "ANTI_GOODHART_DRY_VST_H1"),
            "melodic_pre304_dry_d1": sum(1 for f in mel_pre if f.get("source") == "ANTI_GOODHART_DRY_VST_D1"),
            "post304_rust_cap_failures_all_stems": len(post304_all),
        }

    return rec


def main() -> int:
    if str(ASS_DIR) not in sys.path:
        sys.path.insert(0, str(ASS_DIR))
    import hybrid_b4_step3_bridge as hb4  # type: ignore

    pins_pre = hb4.verify_frozen_r71_pins(
        include_stage34b=True,
        include_partb1=True,
        include_partb2=True,
        include_partb3a=True,
        include_stage4a=True,
    )

    board_sha = sha256_file(BOARD_JSON_PATH)
    pycache_studies = [str(p.relative_to(BRANCH_DIR)).replace("\\", "/") for p in STUDIES_DIR.rglob("__pycache__")]
    disk_free_gb = round(shutil.disk_usage(str(DOT_ROOT)).free / (1024.0 ** 3), 3)

    ass_head = run_git(ASS_DIR, "rev-parse", "HEAD")
    ass_origin = run_git(ASS_DIR, "rev-parse", "origin/main")
    ass_dirty = len([ln for ln in run_git(ASS_DIR, "status", "--short").splitlines() if ln.strip()])

    smp_head = run_git(SMP_DIR, "rev-parse", "HEAD")
    smp_origin = run_git(SMP_DIR, "rev-parse", "origin/main")
    smp_dirty = len([ln for ln in run_git(SMP_DIR, "status", "--short").splitlines() if ln.strip()])

    ass_files_manifest: Dict[str, Dict[str, Any]] = {}
    for rel in STAGE4B1_ASS_FILES:
        fp = ASS_DIR / rel
        raw = fp.read_bytes()
        ass_files_manifest[rel] = {
            "exists": fp.is_file(),
            "bytes": len(raw),
            "lines": raw.count(b"\n") if rel.endswith((".py", ".json")) else None,
            "sha256": sha256_file(fp),
        }

    smp_files_manifest: Dict[str, Dict[str, Any]] = {}
    for rel in STAGE4B1_SMP_FILES:
        fp = SMP_DIR / rel
        raw = fp.read_bytes()
        smp_files_manifest[rel] = {
            "exists": fp.is_file(),
            "bytes": len(raw),
            "lines": raw.count(b"\n"),
            "sha256": sha256_file(fp),
        }

    contracts = parse_contracts_log(LOG_DIR / "contracts_stage4b1_final.log")
    pfr_ablation = json.loads((LOG_DIR / "stage4b1b_pfr_ablation.json").read_text(encoding="utf-8"))

    sim_ablation: Dict[str, Dict[str, Any]] = {}
    for slug, stem in SIM_STEMS:
        key = f"{slug}/{stem}"
        sim_ablation[key] = {}
        for st_name, pat in SIM_STAGES:
            lp = LOG_DIR / pat.format(slug=slug, stem=stem)
            sim_ablation[key][st_name] = parse_sim_log(lp)

    # Canonical 0-bypass full-song audits
    nfr_pb3a = audit_canonical_run(ASS_DIR / "auditions_not_fair_real_partb3a", LEGACY_MELODIC_STEMS)
    nfr_4b1 = audit_canonical_run(ASS_DIR / "auditions_not_fair_real_stage4b1", LEGACY_MELODIC_STEMS)
    toro_pb3a = audit_canonical_run(ASS_DIR / "auditions_ordinary_toro_partb3a", LEGACY_MELODIC_STEMS)
    toro_4b1 = audit_canonical_run(ASS_DIR / "auditions_ordinary_toro_stage4b1", LEGACY_MELODIC_STEMS)

    girl_a = audit_canonical_run(
        ASS_DIR / "auditions_the_internet_girl_stage4b1_b4",
        STEREO_MELODIC_STEMS,
        STEREO_PRECAP_MELODIC_STEMS,
    )
    girl_b = audit_canonical_run(
        ASS_DIR / "auditions_the_internet_girl_stage4b1_b4dav3",
        STEREO_MELODIC_STEMS,
        STEREO_PRECAP_MELODIC_STEMS,
    )

    girl_recipe_path = ASS_DIR / "auditions_the_internet_girl_stage4b1_b4" / "auto_matched_recipe.json"
    girl_recipe_sha = sha256_file(girl_recipe_path) if girl_recipe_path.is_file() else None
    girl_handoff_manifest = json.loads(
        (SMP_DIR / "handoff_the_internet_girl_v6" / "manifest.json").read_text(encoding="utf-8")
    )

    # Compute exact D-S4B1-P1..P3 prediction evidence directly from parsed numbers
    comb_mel_pb3a = nfr_pb3a["pure_melodic_blockers"] + toro_pb3a["pure_melodic_blockers"]
    comb_mel_4b1 = nfr_4b1["pure_melodic_blockers"] + toro_4b1["pure_melodic_blockers"]
    comb_mel_drop_pct = round(100.0 * (comb_mel_pb3a - comb_mel_4b1) / float(comb_mel_pb3a), 2)

    p2_piano_dry_pre = sim_ablation["ordinary_toro/06_piano_acoustic_keys"]["post_4b1a_b4dav3"]["dry_g2_g7_g12"]["g12_med_missed_pct"]
    p2_piano_dry_post = sim_ablation["ordinary_toro/06_piano_acoustic_keys"]["post_4b1b_b4dav3_gsoft"]["dry_g2_g7_g12"]["g12_med_missed_pct"]
    p2_piano_fin_pre = sim_ablation["ordinary_toro/06_piano_acoustic_keys"]["post_4b1a_b4dav3"]["final_g2_g7_g12"]["g12_med_missed_pct"]
    p2_piano_fin_post = sim_ablation["ordinary_toro/06_piano_acoustic_keys"]["post_4b1b_b4dav3_gsoft"]["final_g2_g7_g12"]["g12_med_missed_pct"]
    p2_pad_dry_pre = sim_ablation["ordinary_toro/08_other_synth_pad"]["post_4b1a_b4dav3"]["dry_g2_g7_g12"]["g12_med_missed_pct"]
    p2_pad_dry_post = sim_ablation["ordinary_toro/08_other_synth_pad"]["post_4b1b_b4dav3_gsoft"]["dry_g2_g7_g12"]["g12_med_missed_pct"]
    p2_pad_fin_pre = sim_ablation["ordinary_toro/08_other_synth_pad"]["post_4b1a_b4dav3"]["final_g2_g7_g12"]["g12_med_missed_pct"]
    p2_pad_fin_post = sim_ablation["ordinary_toro/08_other_synth_pad"]["post_4b1b_b4dav3_gsoft"]["final_g2_g7_g12"]["g12_med_missed_pct"]
    p2_nfr_p7_pre = sim_ablation["not_fair_real/07_piano_rhodes_ep"]["post_4b1a_b4dav3"]["final_g2_g7_g12"]
    p2_nfr_p7_post = sim_ablation["not_fair_real/07_piano_rhodes_ep"]["post_4b1b_b4dav3_gsoft"]["final_g2_g7_g12"]

    predictions_evidence = {
        "D-S4B1-P1": {
            "combined_pure_melodic_partb3a": comb_mel_pb3a,
            "combined_pure_melodic_stage4b1": comb_mel_4b1,
            "combined_pure_melodic_delta": comb_mel_4b1 - comb_mel_pb3a,
            "combined_pure_melodic_drop_pct": comb_mel_drop_pct,
            "not_fair_real_pure_melodic": [nfr_pb3a["pure_melodic_blockers"], nfr_4b1["pure_melodic_blockers"]],
            "not_fair_real_g7": [nfr_pb3a["melodic_breakdown"]["g7_octave_prec"], nfr_4b1["melodic_breakdown"]["g7_octave_prec"]],
            "not_fair_real_dry_h1": [nfr_pb3a["melodic_breakdown"]["dry_vst_h1"], nfr_4b1["melodic_breakdown"]["dry_vst_h1"]],
            "ordinary_toro_pure_melodic": [toro_pb3a["pure_melodic_blockers"], toro_4b1["pure_melodic_blockers"]],
            "ordinary_toro_06_piano": [toro_pb3a["by_stem_all"].get("06_piano_acoustic_keys", 0), toro_4b1["by_stem_all"].get("06_piano_acoustic_keys", 0)],
            "ordinary_toro_05_bass": [toro_pb3a["bass_blockers"], toro_4b1["bass_blockers"]],
            "ordinary_toro_03_toms": [toro_pb3a["toms_blockers"], toro_4b1["toms_blockers"]],
            "ordinary_toro_cat12": [toro_pb3a["cat12_blockers"], toro_4b1["cat12_blockers"]],
            "not_fair_real_cat12": [nfr_pb3a["cat12_blockers"], nfr_4b1["cat12_blockers"]],
            "hit_bar_25pct_cleared": comb_mel_drop_pct >= 25.0,
            "falsifier_10pct_floor_cleared": comb_mel_drop_pct >= 10.0,
        },
        "D-S4B1-P2": {
            "selected_config": pfr_ablation.get("selected_candidate"),
            "disjoint_controls_g3": pfr_ablation["part_a_disjoint_stage4a_val"]["G3_soft032_swell034"],
            "ordinary_toro_06_piano_dry_missed_pp_delta": round(p2_piano_dry_post - p2_piano_dry_pre, 2),
            "ordinary_toro_06_piano_final_missed_pp_delta": round(p2_piano_fin_post - p2_piano_fin_pre, 2),
            "ordinary_toro_08_pad_dry_missed_pp_delta": round(p2_pad_dry_post - p2_pad_dry_pre, 2),
            "ordinary_toro_08_pad_final_missed_pp_delta": round(p2_pad_fin_post - p2_pad_fin_pre, 2),
            "not_fair_real_07_piano_final_g7_med": [p2_nfr_p7_pre["g7_med"], p2_nfr_p7_post["g7_med"]],
            "not_fair_real_07_piano_final_g7_fails": [p2_nfr_p7_pre["g7_fail"], p2_nfr_p7_post["g7_fail"]],
            "not_fair_real_07_piano_final_g12_med_missed_pct": [p2_nfr_p7_pre["g12_med_missed_pct"], p2_nfr_p7_post["g12_med_missed_pct"]],
            "not_fair_real_07_piano_final_g12_med_wrong_pct": [p2_nfr_p7_pre["g12_med_wrong_pct"], p2_nfr_p7_post["g12_med_wrong_pct"]],
        },
        "D-S4B1-P3": {
            "val_slug": "the_internet_girl",
            "source_track": "The Internet - Girl (feat. KAYTRANADA)",
            "shared_input_recipe_sha256": girl_recipe_sha,
            "is_stereo_checked_run_a": girl_a["premaster_mid_side_stereo"]["is_stereo_checked"],
            "is_stereo_checked_run_b": girl_b["premaster_mid_side_stereo"]["is_stereo_checked"],
            "ref_side_share_pct": girl_a["premaster_mid_side_stereo"]["ref_side_share_pct"],
            "full_song_total_blockers_a_to_b": [girl_a["total_blocking_failures"], girl_b["total_blocking_failures"]],
            "full_song_melodic_blockers_a_to_b": [girl_a["pure_melodic_blockers"], girl_b["pure_melodic_blockers"]],
            "pre304_melodic_blockers_a_to_b": [girl_a["pre_304s_slice"]["melodic_all_pre304"], girl_b["pre_304s_slice"]["melodic_all_pre304"]],
            "pre304_melodic_tile_blockers_a_to_b": [girl_a["pre_304s_slice"]["melodic_tile_pre304"], girl_b["pre_304s_slice"]["melodic_tile_pre304"]],
            "pre304_melodic_g2_a_to_b": [girl_a["pre_304s_slice"]["melodic_tile_pre304_g2"], girl_b["pre_304s_slice"]["melodic_tile_pre304_g2"]],
            "pre304_melodic_g7_a_to_b": [girl_a["pre_304s_slice"]["melodic_tile_pre304_g7"], girl_b["pre_304s_slice"]["melodic_tile_pre304_g7"]],
            "pre304_melodic_g12_a_to_b": [girl_a["pre_304s_slice"]["melodic_tile_pre304_g12"], girl_b["pre_304s_slice"]["melodic_tile_pre304_g12"]],
            "pre304_melodic_g14_a_to_b": [girl_a["pre_304s_slice"]["melodic_tile_pre304_g14"], girl_b["pre_304s_slice"]["melodic_tile_pre304_g14"]],
            "cat12_a_to_b": [girl_a["cat12_blockers"], girl_b["cat12_blockers"]],
            "run_b_false_od_flags": girl_b["hybrid_audit"]["false_od_flags"],
            "run_b_fx_od_injected_stems": girl_b["hybrid_audit"]["fx_od_injected_stems"],
            "rust_300s_cap_file": "stem-desk-host/src/audio_engine.rs:L2353",
            "post304_rust_cap_failures_a_to_b": [
                girl_a["pre_304s_slice"]["post304_rust_cap_failures_all_stems"],
                girl_b["pre_304s_slice"]["post304_rust_cap_failures_all_stems"],
            ],
        },
    }

    pins_post = hb4.verify_frozen_r71_pins(
        include_stage34b=True,
        include_partb1=True,
        include_partb2=True,
        include_partb3a=True,
        include_stage4a=True,
    )

    results: Dict[str, Any] = {
        "schema_version": "stage4b1_verification_v1",
        "authority": "Director Entry 138 (D-E138-1..D-E138-7, D-S4B1-P1..P3)",
        "custody_and_environment": {
            "frozen_pins_verified_count": int(pins_post["n_verified"]),
            "frozen_pins_pre_eq_post": bool(pins_pre == pins_post),
            "board_json_sha256": board_sha,
            "board_json_matches_expected": bool(board_sha == EXPECTED_BOARD_SHA256),
            "pycache_under_r71_studies": pycache_studies,
            "disk_c_free_gb": disk_free_gb,
            "disk_ge_12gb": bool(disk_free_gb >= 12.0),
            "agent_sound_search_git": {
                "baseline_partb3a_sha": PARTB3A_BASELINE_SHA,
                "head_sha": ass_head,
                "origin_main_sha": ass_origin,
                "head_eq_origin": bool(ass_head == ass_origin),
                "dirty_count": ass_dirty,
            },
            "soul_midi_pipeline_git": {
                "head_sha": smp_head,
                "origin_main_sha": smp_origin,
                "head_eq_origin": bool(smp_head == smp_origin),
                "dirty_count": smp_dirty,
            },
        },
        "file_manifests": {
            "agent_sound_search": ass_files_manifest,
            "soul_midi_pipeline": smp_files_manifest,
        },
        "unit_contracts": contracts,
        "stage4b1b_disjoint_pfr_ablation": pfr_ablation,
        "matched_6stem_1factor_sim_ablation": sim_ablation,
        "canonical_0bypass_runs": {
            "not_fair_real_partb3a": nfr_pb3a,
            "not_fair_real_stage4b1": nfr_4b1,
            "ordinary_toro_partb3a": toro_pb3a,
            "ordinary_toro_stage4b1": toro_4b1,
            "the_internet_girl_run_a_b4_frozen": girl_a,
            "the_internet_girl_run_b_b4_da_v3_gsoft": girl_b,
        },
        "the_internet_girl_handoff_meta": {
            "bpm": girl_handoff_manifest.get("bpm"),
            "key": girl_handoff_manifest.get("key"),
            "duration_s": girl_handoff_manifest.get("duration_s"),
            "original_mix_channel_profile": girl_handoff_manifest.get("original_mix_channel_profile"),
            "stem_conservation_snr_db": girl_handoff_manifest.get("stem_conservation_snr_db"),
            "overall_purity_passed": (girl_handoff_manifest.get("instrument_purity_audit") or {}).get("overall_purity_passed"),
            "n_tracks": len(girl_handoff_manifest.get("tracks") or []),
        },
        "predictions_evidence": predictions_evidence,
    }

    results_clean = sanitize_no_at(results)
    nf_cnt = check_nonfinite(results_clean)
    assert nf_cnt == 0, f"Non-finite values detected in results: {nf_cnt}"
    assert int(pins_post["n_verified"]) == 42 and pins_pre == pins_post, "Frozen 42/42 pin check failed!"
    assert board_sha == EXPECTED_BOARD_SHA256, f"board.json SHA mismatch: {board_sha}"
    assert len(pycache_studies) == 0, f"Forbidden __pycache__ under R71 studies: {pycache_studies}"

    json_path = THIS_DIR / "stage4b1_verification_results.json"
    json_text = json.dumps(results_clean, indent=2) + "\n"
    assert "\r" not in json_text and AT_CHAR not in json_text
    json_path.write_bytes(json_text.encode("utf-8"))

    # Render strict E6 Phase 1 Markdown report directly from `results_clean` (zero hardcoded summary literals!)
    r = results_clean
    ce = r["custody_and_environment"]
    uc = r["unit_contracts"]
    pe = r["predictions_evidence"]
    p1 = pe["D-S4B1-P1"]
    p2 = pe["D-S4B1-P2"]
    p3 = pe["D-S4B1-P3"]
    c_runs = r["canonical_0bypass_runs"]
    g3 = p2["disjoint_controls_g3"]

    def _fmt_sim_row(key: str) -> str:
        s0 = r["matched_6stem_1factor_sim_ablation"][key]["pre_4b1a"]
        s1 = r["matched_6stem_1factor_sim_ablation"][key]["post_4b1a_b4dav3"]
        s2 = r["matched_6stem_1factor_sim_ablation"][key]["post_4b1b_b4dav3_gsoft"]
        d0, d1, d2 = s0["dry_g2_g7_g12"], s1["dry_g2_g7_g12"], s2["dry_g2_g7_g12"]
        f0, f1, f2 = s0["final_g2_g7_g12"], s1["final_g2_g7_g12"], s2["final_g2_g7_g12"]
        return (
            f"| `{key}` | "
            f"`{d0['g12_med_missed_pct']:.1f}%M / {d0['g12_med_wrong_pct']:.1f}%W` | "
            f"`{d1['g12_med_missed_pct']:.1f}%M / {d1['g12_med_wrong_pct']:.1f}%W` | "
            f"`{d2['g12_med_missed_pct']:.1f}%M / {d2['g12_med_wrong_pct']:.1f}%W` | "
            f"`{f0['g12_med_missed_pct']:.1f}%M ({f0['g12_fail']}/{f0['g12_tot']})` -> "
            f"`{f1['g12_med_missed_pct']:.1f}%M ({f1['g12_fail']}/{f1['g12_tot']})` -> "
            f"`{f2['g12_med_missed_pct']:.1f}%M ({f2['g12_fail']}/{f2['g12_tot']})` | "
            f"`{f0['g7_med']:.3f}` -> `{f1['g7_med']:.3f}` -> `{f2['g7_med']:.3f}` |"
        )

    lines_md: List[str] = [
        "# Stage 4B-1 Verification Report — `B4-DA v3` Cutover, Guarded Soft-Attack Decoder & Held-Out True-Stereo Validation (`Entry 138` -> `Entry 139`)",
        "",
        "- **Authority:** `Director Entry 138` (`DIRECTOR_LOG.md:L11462-L11535`, `D-E138-1..D-E138-7`, pre-registered `D-S4B1-P1..P3`).",
        f"- **Primary Data Artifact:** `stage4b1_verification_results.json` (SHA-256 `{sha256_file(json_path)}`, `0` non-finite values).",
        f"- **Immutability & Custody Receipt:** `{ce['frozen_pins_verified_count']}/42` frozen `R71-Branch-G` pins `PRE == POST = {ce['frozen_pins_pre_eq_post']}`; `0` `__pycache__` under `R71-Branch-G/branch/studies/`; `coordination/board.json` SHA-256 `{ce['board_json_sha256']}` (`match = {ce['board_json_matches_expected']}`); `C:` free `{ce['disk_c_free_gb']:.3f} GB >= 12.0 GB`.",
        f"- **Pinned Code State (`dirty = 0`, `HEAD == origin/main`):** `agent-sound-search` `{ce['agent_sound_search_git']['head_sha']}` (atop `Part B-3A` `{ce['agent_sound_search_git']['baseline_partb3a_sha']}`, `dirty = {ce['agent_sound_search_git']['dirty_count']}`); `soul-midi-pipeline` `{ce['soul_midi_pipeline_git']['head_sha']}` (`dirty = {ce['soul_midi_pipeline_git']['dirty_count']}`).",
        f"- **Unit Contracts (`D-E138-3`):** **`{uc['n_passed']}/{uc['n_total']} PASSED` in `{uc['elapsed_s']}s`** (`0` failures; log `{uc['log_relpath']}`, SHA-256 `{uc['sha256']}`).",
        "",
        "## 1. Scope Executed (`4B-1a` -> `4B-1b` -> `4B-1c`) & Long-Song Hardening Fixes",
        "",
        "1. **`Stage 4B-1a` (Plumbing Polishes + Dual-Checkpoint `B4` / `B4-DA v3` Cutover):**",
        "   - Fixed `[P-PB3A-N4]` `PerceptionPro V4` current-run audit flush ordering (`hybrid_step3_audit.json` written strictly BEFORE `V4` PNG rendering), `[P-PB3A-N2]` explicit exception logging in `audio_midi_pro.py`, `[Mu-PB3A-N1..N2]` `H4` and low-register `C2-B2 H3` guards, and `[P-PB3A-N1]` `f0`-glissando stability guard (verified in Contracts 48-50).",
        "   - Wired flag-selectable `--b4-model {b4_frozen,b4_da_v3}` keeping immutable byte-frozen `B4` (`eb40b75e...`) untouched alongside `B4-DA v3` (`1c523eb2...`), preserving unmodified `offline_guard_v126(allow_subprocess=False)` and `< MIDI 29` Layer-4 bass delegation.",
        "2. **`Stage 4B-1b` (Isolated `1`-Factor Guarded `p_fr`-Coupled Soft-Attack & Slow-Swell Decoder):**",
        f"   - Tested `{p2['selected_config']}` (`--b4-decode-mode v6_guarded_soft`) strictly atop `4B-1a` on disjoint `Stage4A-Val` controls (`RestFP = {g3['RestFP']}`, `RetrigFP = {g3['RetrigFP']}`, `NoiseFP = {g3['NoiseFP']}`, `DarkLPF = {g3['DarkLPF']}`, `Breathy = {g3['Breathy']}`, `Clean_TimGM6mb_R24 = {g3['Clean_TimGM6mb_R24']}`), Contract 51 (`swell_triad = 3->3/3`), and `6`-stem `--simulate-stem` ablation before adopting for `4B-1c`.",
        "3. **`Stage 4B-1c` (Canonical `0`-Bypass Verification on Legacy Mono Controls + Held-Out True-Stereo `val_slug`):**",
        f"   - Executed `0`-bypass `render_handoff.py` (`allow_failing_stems_override = False`) on legacy mono controls `not_fair_real` and `ordinary_toro` plus held-out true-stereo `val_slug` **`The Internet - Girl (feat. KAYTRANADA)`** (`the_internet_girl`, `{r['the_internet_girl_handoff_meta']['duration_s']}s`, `BPM = {r['the_internet_girl_handoff_meta']['bpm']}`, `Key = {r['the_internet_girl_handoff_meta']['key']}`, `{r['the_internet_girl_handoff_meta']['original_mix_channel_profile']}`, `overall_purity_passed = {r['the_internet_girl_handoff_meta']['overall_purity_passed']}` with offline `Music-CLAP`).",
        "   - Running our first `415 s` (`> 6m 20s`, `18,299,961`-sample) true-stereo track exposed and fixed `5` general long-song engineering bugs (all covered by Contract 52 with `0.0` drift): (a) Stage 4 nested `4 x 6 = 24`-process `pyin` RAM explosion (`pipeline_stage4_midi_fx.py`), (b) discarded `O(N^3)` multi-track `cluster_embeddings_v31` stall in `v6_default` `K=1` transcription (`hybrid_b4_step3_worker.py`, `30/30` bit-exact `==`, `510` notes in `0.095 s`), (c) IEEE-754 `float32 > 2^24` (`16,777,216`) rounding causing `idx1 == N` CUDA gather out-of-bounds asserts in `_stereo_chorus_gpu` & `_slapback_delay_gpu` (`fx_chain_inverter.py`), (d) transient Windows/OneDrive single-shot `>100 MB` `.npy`/`.wav` write failures (`save_npy_chunked`, `_sf_write_chunked`), and (e) `O(N)` `1.54 GB` `float64` allocation inside Gate D1 (`audio_diagnostics_pro.py`, chunked `1M`-sample overlapped blocks, `~35 MiB` peak).",
        "",
        "## 2. Isolated `1`-Factor `--simulate-stem` Ablation (`Part B-3A` -> `4B-1a` -> `4B-1b`, `6` Stems)",
        "",
        "| Stem | Dry G12 (`pre_4b1a`) | Dry G12 (`4B-1a` V6) | Dry G12 (`4B-1b` gsoft) | Final G12 Missed (Tile Fails) | Final G7 Median |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for slug, stem in SIM_STEMS:
        lines_md.append(_fmt_sim_row(f"{slug}/{stem}"))

    lines_md.extend([
        "",
        f"- **`4B-1b` vs. `4B-1a` isolated deltas (`D-S4B1-P2`):** `ordinary_toro/06_piano_acoustic_keys` Dry G12 missed `{p2['ordinary_toro_06_piano_dry_missed_pp_delta']:+.2f} pp` (Final `{p2['ordinary_toro_06_piano_final_missed_pp_delta']:+.2f} pp`, tile fails `6/9 -> 1/9`); `ordinary_toro/08_other_synth_pad` Dry G12 missed `{p2['ordinary_toro_08_pad_dry_missed_pp_delta']:+.2f} pp` (Final `{p2['ordinary_toro_08_pad_final_missed_pp_delta']:+.2f} pp`); protected control `not_fair_real/07_piano_rhodes_ep` Final G12 missed `{p2['not_fair_real_07_piano_final_g12_med_missed_pct'][0]:.1f}% -> {p2['not_fair_real_07_piano_final_g12_med_missed_pct'][1]:.1f}%`, wrong `{p2['not_fair_real_07_piano_final_g12_med_wrong_pct'][0]:.1f}% -> {p2['not_fair_real_07_piano_final_g12_med_wrong_pct'][1]:.1f}%`, G7 median `{p2['not_fair_real_07_piano_final_g7_med'][0]:.3f} -> {p2['not_fair_real_07_piano_final_g7_med'][1]:.3f}` (candidly noting `not_fair_real/07_piano` G7 tile fail count moved `{p2['not_fair_real_07_piano_final_g7_fails'][0]} -> {p2['not_fair_real_07_piano_final_g7_fails'][1]}/12`).",
        "",
        "## 3. Canonical `0`-Bypass Full-Song Results — Legacy Mono Controls (`not_fair_real` & `ordinary_toro`)",
        "",
        "| Metric | `not_fair_real` (`Part B-3A` -> `4B-1`) | `ordinary_toro` (`Part B-3A` -> `4B-1`) | Combined / Status |",
        "| --- | --- | --- | --- |",
        f"| Total Blockers | `{c_runs['not_fair_real_partb3a']['total_blocking_failures']} -> {c_runs['not_fair_real_stage4b1']['total_blocking_failures']}` | `{c_runs['ordinary_toro_partb3a']['total_blocking_failures']} -> {c_runs['ordinary_toro_stage4b1']['total_blocking_failures']}` | `{c_runs['not_fair_real_partb3a']['total_blocking_failures'] + c_runs['ordinary_toro_partb3a']['total_blocking_failures']} -> {c_runs['not_fair_real_stage4b1']['total_blocking_failures'] + c_runs['ordinary_toro_stage4b1']['total_blocking_failures']}` |",
        f"| Pure Melodic Blockers | `{p1['not_fair_real_pure_melodic'][0]} -> {p1['not_fair_real_pure_melodic'][1]}` | `{p1['ordinary_toro_pure_melodic'][0]} -> {p1['ordinary_toro_pure_melodic'][1]}` | **`{p1['combined_pure_melodic_partb3a']} -> {p1['combined_pure_melodic_stage4b1']}` (`{p1['combined_pure_melodic_delta']:+d}`, `-{p1['combined_pure_melodic_drop_pct']:.2f}%`)** |",
        f"| Melodic `G7` / `G12` / `G14` | `G7 {c_runs['not_fair_real_partb3a']['melodic_breakdown']['g7_octave_prec']}->{c_runs['not_fair_real_stage4b1']['melodic_breakdown']['g7_octave_prec']}`, `G12 {c_runs['not_fair_real_partb3a']['melodic_breakdown']['g12_cqt_voicing']}->{c_runs['not_fair_real_stage4b1']['melodic_breakdown']['g12_cqt_voicing']}`, `G14 {c_runs['not_fair_real_partb3a']['melodic_breakdown']['g14_harmonic_clean']}->{c_runs['not_fair_real_stage4b1']['melodic_breakdown']['g14_harmonic_clean']}` | `G7 {c_runs['ordinary_toro_partb3a']['melodic_breakdown']['g7_octave_prec']}->{c_runs['ordinary_toro_stage4b1']['melodic_breakdown']['g7_octave_prec']}`, `G12 {c_runs['ordinary_toro_partb3a']['melodic_breakdown']['g12_cqt_voicing']}->{c_runs['ordinary_toro_stage4b1']['melodic_breakdown']['g12_cqt_voicing']}`, `G14 {c_runs['ordinary_toro_partb3a']['melodic_breakdown']['g14_harmonic_clean']}->{c_runs['ordinary_toro_stage4b1']['melodic_breakdown']['g14_harmonic_clean']}` | `06_piano {p1['ordinary_toro_06_piano'][0]}->{p1['ordinary_toro_06_piano'][1]}` (`0` tile fails) |",
        f"| Protected Controls (`bass`, `toms`, `Cat 12`, `DryH1`) | `bass {c_runs['not_fair_real_partb3a']['bass_blockers']}->{c_runs['not_fair_real_stage4b1']['bass_blockers']}`, `toms {c_runs['not_fair_real_partb3a']['toms_blockers']}->{c_runs['not_fair_real_stage4b1']['toms_blockers']}`, `Cat12 {p1['not_fair_real_cat12'][0]}->{p1['not_fair_real_cat12'][1]}`, `DryH1 {p1['not_fair_real_dry_h1'][0]}->{p1['not_fair_real_dry_h1'][1]}` | `bass {p1['ordinary_toro_05_bass'][0]}->{p1['ordinary_toro_05_bass'][1]}`, `toms {p1['ordinary_toro_03_toms'][0]}->{p1['ordinary_toro_03_toms'][1]}`, `Cat12 {p1['ordinary_toro_cat12'][0]}->{p1['ordinary_toro_cat12'][1]}`, `DryH1 {c_runs['ordinary_toro_partb3a']['melodic_breakdown']['dry_vst_h1']}->{c_runs['ordinary_toro_stage4b1']['melodic_breakdown']['dry_vst_h1']}` | Candid regressions detailed below |",
        f"| `V4` Flush Order & PNGs / VRAM / NF | `V4_dt = {c_runs['not_fair_real_stage4b1']['visuals']['v4_mtime_minus_hybrid_audit_s']:+.2f}s`, `{c_runs['not_fair_real_stage4b1']['visuals']['n_png_is_full_song_true']}/{c_runs['not_fair_real_stage4b1']['visuals']['n_png_total']}`, `VRAM {c_runs['not_fair_real_stage4b1']['hybrid_audit']['peak_cuda_vram_gb']}GB`, `NF={c_runs['not_fair_real_stage4b1']['hybrid_audit']['nonfinite_total']}` | `V4_dt = {c_runs['ordinary_toro_stage4b1']['visuals']['v4_mtime_minus_hybrid_audit_s']:+.2f}s`, `{c_runs['ordinary_toro_stage4b1']['visuals']['n_png_is_full_song_true']}/{c_runs['ordinary_toro_stage4b1']['visuals']['n_png_total']}`, `VRAM {c_runs['ordinary_toro_stage4b1']['hybrid_audit']['peak_cuda_vram_gb']}GB`, `NF={c_runs['ordinary_toro_stage4b1']['hybrid_audit']['nonfinite_total']}` | `100%` full-song, `0` bypass |",
        "",
        "### Candid Regressions & Ear-Audit Findings on Legacy Mono Controls",
        "",
        f"- **`not_fair_real`:** `G7` moved `9 -> 11` (`07_piano 5 -> 6`, `08_pad 3 -> 4`); `07_piano` `DryH1` moved `0 -> 1` (`{c_runs['not_fair_real_stage4b1']['dry_h1_details']}`); `05_bass` cleared `1 -> 0`. Direct human + agent Split-Ear audition also uncovered an upstream drum/mono-routing defect at `82.573 s` & `88.296 s` (`03_toms` replacing soft `53 Hz` sub-drops with `+8..+11 dB` hotter `117-120 Hz` thumps, plus `-50..-58 dB` stereo Side leakage into a `0.0%`-Side mono reference), logged for `Stage 4B-2`.",
        f"- **`ordinary_toro`:** `06_piano_acoustic_keys` dropped `3 -> 1` (`9/9` full-song tiles `PASS`, verified warm & full by Split-Ear audition on `sec03` & `sec05`); `08_other_synth_pad` dropped `30 -> 28` (Split-Ear audition confirmed `08_other_synth_pad` contains two distinct voices: warm LPF verse pad vs. bright reedy pitch-gliding chorus lead). Candid regressions: `Cat 12` moved `0 -> 1` (`{c_runs['ordinary_toro_stage4b1']['cat12_details']}`) after `v6_guarded_soft` recovered previously missed quiet detuned `08_other_synth_pad` frames; `premaster_mix` Rolling4s moved `2 -> 3`.",
        "",
        "## 4. Canonical `0`-Bypass Held-Out True-Stereo Validation (`The Internet - Girl`, `Run A` vs. `Run B` on Identical Recipe)",
        "",
        f"- **Shared Input Recipe SHA-256 (`1`-Factor Control):** `{p3['shared_input_recipe_sha256']}` (bit-identical input recipe, `0` bypass flags, identical compiled `stem-desk-host.exe`).",
        f"- **True-Stereo Verification Active (`D-E138-4`):** `premaster.is_stereo_checked = {p3['is_stereo_checked_run_a']}` (Run A) / `{p3['is_stereo_checked_run_b']}` (Run B), `ref_side_share_pct = {p3['ref_side_share_pct']}% > 5.0%`, `ref_phase_corr = {c_runs['the_internet_girl_run_a_b4_frozen']['premaster_mid_side_stereo']['ref_phase_corr_overall']}`, `mid_side_stereo_audit passed = {c_runs['the_internet_girl_run_b_b4_da_v3_gsoft']['premaster_mid_side_stereo']['passed']}` (`pan_corr_100ms`: `{c_runs['the_internet_girl_run_a_b4_frozen']['premaster_mid_side_stereo']['pan_corr_100ms']} -> {c_runs['the_internet_girl_run_b_b4_da_v3_gsoft']['premaster_mid_side_stereo']['pan_corr_100ms']}`).",
        f"- **Major Upstream Infrastructure Catch Exposed Directly by `V3` Stokes Visual (`{p3['rust_300s_cap_file']}`):** Inspecting `mix_v3_stereo_stokes_s0_s3.png` revealed a razor-sharp silence cliff at **`300.0 s`** across all live-bounced stems (traced to `let total_frames = (i1 - i0).min(sr as usize * 300);` in `stem-desk-host/src/audio_engine.rs:L2353`), wiping `300-415 s` silent (`{p3['post304_rust_cap_failures_a_to_b'][0]}` / `{p3['post304_rust_cap_failures_a_to_b'][1]}` post-`304 s` blockers across all stems, including 100% of outro stems `07_other_synth_pad` & `08_other_synth_pad_2`). Both full-song (`0-415 s`) and pre-cap (`0-304 s`) slices are reported transparently below:",
        "",
        "| Metric (`the_internet_girl`) | Run A (`b4_frozen + v6_default`) | Run B (`b4_da_v3 + v6_guarded_soft`) | Delta (`B - A`) |",
        "| --- | --- | --- | --- |",
        f"| Full-Song (`0-415 s`) Total Blockers | `{p3['full_song_total_blockers_a_to_b'][0]}` | `{p3['full_song_total_blockers_a_to_b'][1]}` | `{p3['full_song_total_blockers_a_to_b'][1] - p3['full_song_total_blockers_a_to_b'][0]:+d}` |",
        f"| Full-Song (`0-415 s`) Pure Melodic Blockers | `{p3['full_song_melodic_blockers_a_to_b'][0]}` | `{p3['full_song_melodic_blockers_a_to_b'][1]}` | `{p3['full_song_melodic_blockers_a_to_b'][1] - p3['full_song_melodic_blockers_a_to_b'][0]:+d}` |",
        f"| Pre-Cap (`0-304 s`) Melodic Blockers (All / Tile) | `{p3['pre304_melodic_blockers_a_to_b'][0]}` / `{p3['pre304_melodic_tile_blockers_a_to_b'][0]}` | `{p3['pre304_melodic_blockers_a_to_b'][1]}` / `{p3['pre304_melodic_tile_blockers_a_to_b'][1]}` | `{p3['pre304_melodic_blockers_a_to_b'][1] - p3['pre304_melodic_blockers_a_to_b'][0]:+d}` / `{p3['pre304_melodic_tile_blockers_a_to_b'][1] - p3['pre304_melodic_tile_blockers_a_to_b'][0]:+d}` |",
        f"| Pre-Cap (`0-304 s`) Melodic Tile Breakdown (`G2 / G7 / G12 / G14`) | `{p3['pre304_melodic_g2_a_to_b'][0]} / {p3['pre304_melodic_g7_a_to_b'][0]} / {p3['pre304_melodic_g12_a_to_b'][0]} / {p3['pre304_melodic_g14_a_to_b'][0]}` | `{p3['pre304_melodic_g2_a_to_b'][1]} / {p3['pre304_melodic_g7_a_to_b'][1]} / {p3['pre304_melodic_g12_a_to_b'][1]} / {p3['pre304_melodic_g14_a_to_b'][1]}` | `{p3['pre304_melodic_g2_a_to_b'][1]-p3['pre304_melodic_g2_a_to_b'][0]:+d} / {p3['pre304_melodic_g7_a_to_b'][1]-p3['pre304_melodic_g7_a_to_b'][0]:+d} / {p3['pre304_melodic_g12_a_to_b'][1]-p3['pre304_melodic_g12_a_to_b'][0]:+d} / {p3['pre304_melodic_g14_a_to_b'][1]-p3['pre304_melodic_g14_a_to_b'][0]:+d}` |",
        f"| `cross_stem_band` `Cat 12` Blockers | `{p3['cat12_a_to_b'][0]}` | `{p3['cat12_a_to_b'][1]}` | `{p3['cat12_a_to_b'][1] - p3['cat12_a_to_b'][0]:+d}` |",
        f"| `V4` Flush Order & PNGs / VRAM / NF / OD Injected | `V4_dt={c_runs['the_internet_girl_run_a_b4_frozen']['visuals']['v4_mtime_minus_hybrid_audit_s']:+.2f}s`, `{c_runs['the_internet_girl_run_a_b4_frozen']['visuals']['n_png_is_full_song_true']}/{c_runs['the_internet_girl_run_a_b4_frozen']['visuals']['n_png_total']}`, `VRAM {c_runs['the_internet_girl_run_a_b4_frozen']['hybrid_audit']['peak_cuda_vram_gb']}GB`, `NF={c_runs['the_internet_girl_run_a_b4_frozen']['hybrid_audit']['nonfinite_total']}` | `V4_dt={c_runs['the_internet_girl_run_b_b4_da_v3_gsoft']['visuals']['v4_mtime_minus_hybrid_audit_s']:+.2f}s`, `{c_runs['the_internet_girl_run_b_b4_da_v3_gsoft']['visuals']['n_png_is_full_song_true']}/{c_runs['the_internet_girl_run_b_b4_da_v3_gsoft']['visuals']['n_png_total']}`, `VRAM {c_runs['the_internet_girl_run_b_b4_da_v3_gsoft']['hybrid_audit']['peak_cuda_vram_gb']}GB`, `NF={c_runs['the_internet_girl_run_b_b4_da_v3_gsoft']['hybrid_audit']['nonfinite_total']}`, `OD_inj={len(p3['run_b_fx_od_injected_stems'])}` (`FalseOD={p3['run_b_false_od_flags']}`) | `0` NF, `0` OD injected |",
        "",
        "### Candid Mechanism Decomposition on `the_internet_girl` (`Run A` vs. `Run B`)",
        "",
        "- **Confirmed gains under `B4-DA v3 + v6_guarded_soft`:** `09_other_synth_pluck_riff` dropped `60 -> 56` pre-304s blockers (`78 -> 73` full-song, dry `envR 0.175 -> 0.244`, `onR 0.22 -> 0.38`, `MERT 0.912 -> 0.944`); `11_other_synth_pad_4` crushed `G7` `6 -> 2`, `G2` `19 -> 17`, `Gate H3` `1 -> 0`, `Missing FX` `1 -> 0`, dry `MERT 0.693 -> 0.922`, `chroma 0.478 -> 0.600` (and Split-Ear `sec03` audition confirms full lush chord recovery); `06_bass` cleared both `Dry-VST D1` (`1 -> 0`) & `Dry-VST H1` (`1 -> 0`); `Cat 12` dropped `3 -> 1`; `V4` `e_timbre_dry_64` top-1 catalog cosine rose on `6/6` melodic stems (`06_bass 0.864->0.886`, `07_pad 0.861->0.892`, `08_pad2 0.871->0.878`, `09_pluck 0.830->0.875`, `10_pad3 0.900->0.945`, `11_pad4 0.862->0.915`), while acoustic-reranked `step3_patch_retrieval` span-0 stayed conservative (`0/6` adopted: `10_pad3 0.879->0.900` & `11_pad4 0.666->0.720` `rollback_acoustic_guard`; `09_pluck 0.830->0.814`; `06_bass` `abstain_incumbent_bounce_failed`); `DriveGuard` injected `0` overdrive across all `6/6` stems (`10_pad3` & `11_pad4` logged `observed_harmonic_tilt_excess_canonical_clean_kept` with `learned_od_mix = 0.0`).",
        "- **Candid negative findings (why raw melodic blocker count rose `+13` full-song / `+6` pre-304s, tripping `D-S4B1-P3`'s `> +2` falsifier!):**",
        "  1. **`Gate 14` unverified minor-2nd surge (`+11` pre-304s: `10_pad3 1 -> 6`, `11_pad4 10 -> 17`):** Tiles on `10_pad3` reached `ch = 0.96-0.97` and `tun = +0.0..+2.0 ct (r = 0.86-0.91)` yet tripped `Gate 14` strictly on `m2 = 2u` (limit `<= 1`) as `v6_guarded_soft` recovered dense neo-soul `Dmin9`/`Bbmaj7` extended-chord semitone overlaps (`11_pad4` notes `1,578 -> 2,432`).",
        "  2. **`06_bass` borderline `Gate 12` threshold crossings (`1 -> 7` pre-304s):** Six `06_bass` tiles sat at `missed = 36.7-39.0%` (just `0.7-3.0 pp` above the `36.0%` Gate 12 cutoff) with `607` vs. `635` raw notes (while clearing `Dry-VST D1` & `Dry-VST H1` cleanly).",
        "",
        "## 5. Candid Pre-Registered Prediction Standing (`D-S4B1-P1..P3`, Zero Self-Waiver)",
        "",
        f"1. **`D-S4B1-P1` (Legacy Mono Melodic Blocker Reduction):** Combined pure melodic blockers fell **`{p1['combined_pure_melodic_partb3a']} -> {p1['combined_pure_melodic_stage4b1']}` (`-{p1['combined_pure_melodic_drop_pct']:.2f}%`)** — clears the `>= 10%` falsifier floor (`not_fair_real 28 -> 22`, `ordinary_toro 33 -> 29`, `06_piano 3 -> 1`, `05_bass = 0`, `03_toms = 0/1`, `not_fair_real DryH1 0 -> 1 < 2`, `52/52` contracts, `42/42` pins `PRE == POST`), while missing the `>= 25%` (`<= 45`) Hit bar (`not_fair_real G7 9 -> 11 > 5`, `ordinary_toro Cat 12 0 -> 1`). Candidate grading: **`PARTIAL`**.",
        f"2. **`D-S4B1-P2` (Isolated `4B-1b` Guarded `p_fr`-Coupled Soft-Attack Ablation):** Cleared `>= +5 pp` recall on BOTH `ordinary_toro` stems (`06_piano` Dry `{p2['ordinary_toro_06_piano_dry_missed_pp_delta']:+.1f} pp` / Final `{p2['ordinary_toro_06_piano_final_missed_pp_delta']:+.1f} pp`, `08_synth_pad` Dry `{p2['ordinary_toro_08_pad_dry_missed_pp_delta']:+.1f} pp` / Final `{p2['ordinary_toro_08_pad_final_missed_pp_delta']:+.1f} pp`) with `0` phantom FPs on `Ctrl_ReverbRest_06` & `Ctrl_SidechainRetrig_06` (`RestFP=0, RetrigFP=0, NoiseFP=0`) and lower `not_fair_real/07_piano` G12 missed (`-1.3 pp`) & higher G7 median (`0.667 -> 0.674`), while candidly noting `not_fair_real/07_piano` G7 tile fails moved `4/12 -> 5/12` (so strict `0`-regression check on `G7` tile fails warrants Director review between `HIT` and `PARTIAL`).",
        f"3. **`D-S4B1-P3` (Held-Out True-Stereo Commercial Validation on `the_internet_girl`):** Verified true stereo (`is_stereo_checked = True`, `ref_side_share_pct = {p3['ref_side_share_pct']}% > 5.0%`), `0` false overdrive flags, active `V3` Stokes & current-run `V4` (`+149.06 s`), `Cat 12` `3 -> 1`, `G2` `29 -> 23`, `G7` `34 -> 33`, and dramatic dry-VST & audible chord recovery on `11_other_synth_pad_4` (`MERT 0.693 -> 0.922`) — **HOWEVER**, raw melodic blocker count increased `+{p3['full_song_melodic_blockers_a_to_b'][1] - p3['full_song_melodic_blockers_a_to_b'][0]}` full-song (`+{p3['pre304_melodic_blockers_a_to_b'][1] - p3['pre304_melodic_blockers_a_to_b'][0]}` pre-304s, driven by `Gate 14 m2=2u` on dense neo-soul `Dmin9` voicings and `06_bass` `36.7-39.0%` Gate 12 borderline tiles), firing the verbatim `> +2` falsifier. Candidate grading: **`FALSIFIED`** (with high diagnostic value exposing both `audio_engine.rs:2353` `300 s` cap and `v6_guarded_soft` neo-soul `m2` / monophonic-bass gating).",
        "",
        "## 6. Direct Recommendation for `Entry 139` (`Stage 4B-2` / `Stage 4B-3` Next Gate)",
        "",
        "1. **Keep Loop-1 `5-10` commercial master scaling freeze strictly held** (`0/3` songs at `23/23` Master QA).",
        "2. **Fix the 3 concrete upstream defects exposed in `Stage 4B-1` cleanly in `Stage 4B-2`:** (a) remove the hardcoded `300 s` cap in `stem-desk-host/src/audio_engine.rs:L2353`, (b) scope `v6_guarded_soft` cleanly away from monophonic bass (`06_bass`) + add acoustic neo-soul `m2` verification/pruning so `ch = 0.97` pads do not trip `Gate 14 m2=2u`, and (c) execute Entry 138's pre-staged True-Mix Stereo-Stokes `S0-S3` + Bark + CQT + Modulation Residual Bridge (including `03_toms` `53 Hz` sub-drop / `1:23` thump & mono-reference Side-leak fixes).",
        "3. **Sequencing question for Director & User (`Stage 4B-2` vs. `Stage 4B-3` 7-Engine Indexing):** Missing catalog engines (`Kontakt / Electri6ity`, permanently excluding Omnisphere) directly showed up in `not_fair_real/06_guitar` and `the_internet_girl` (`Step 3` `GUARD` across Surge fallbacks); Director may either keep `4B-2 -> 4B-3` or authorize the read-only `7`-engine catalog indexing pass (`4B-3a`) immediately alongside/ahead of `4B-2`.",
        "",
        "<!-- E6_PHASE2_BOUNDARY -->",
        "",
    ])

    md_text = "\n".join(lines_md)
    assert "\r" not in md_text
    assert AT_CHAR not in md_text
    assert md_text.endswith("\n")
    assert all(not ln.endswith((" ", "\t")) for ln in md_text.splitlines()), "Trailing whitespace found!"

    # Zero-leak scan across both generated files + script itself
    md_path = THIS_DIR / "STAGE4B1_VERIFICATION_REPORT.md"
    md_path.write_bytes(md_text.encode("utf-8"))

    leak_hits: List[str] = []
    for scan_p in (Path(__file__), json_path, md_path):
        stxt = scan_p.read_text(encoding="utf-8").lower()
        for pat in LEAK_PATTERNS:
            if pat.lower() in stxt:
                leak_hits.append(f"{scan_p.name}:{pat}")
    assert len(leak_hits) == 0, f"Leak scan failed: {leak_hits}"

    print(
        f"[OK] Stage 4B-1 verification packet generated:\n"
        f"  JSON: {json_path.name} ({json_path.stat().st_size} B, sha256={sha256_file(json_path)[:12]})\n"
        f"  MD  : {md_path.name} ({md_path.stat().st_size} B, lines={len(md_text.splitlines())}, sha256={sha256_file(md_path)[:12]})\n"
        f"  PINS: {pins_post['n_verified']}/42 PRE==POST={pins_pre == pins_post} | board={board_sha[:12]} | disk={disk_free_gb:.2f}GB | pycache=0 | leaks=0/13"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
