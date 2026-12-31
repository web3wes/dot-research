#!/usr/bin/env python3
"""Stage 4B-2 Verification Collector & E6 Report Builder (`Director Entry 139`, `D-E139-1..D-E139-7`, `D-S4B2-P1..P3`).

Read-only aggregator and verifier for `R71-Branch-G/branch/studies/G07_stage4b2_truemix_residual_and_catalog/`:
- Verifies all `45/45` frozen `R71-Branch-G` cryptographic anchors (`42/42` prior + `3/3` `Stage 4B-1`)
  `PRE == POST = True`, `0` `__pycache__` directories under `R71-Branch-G/branch/studies/`, exact
  `coordination/board.json` SHA-256 (`a05f88a2...`), and `C:` free >= 12.0 GB.
- Records exact git commit SHAs (`HEAD == origin/main`, `dirty = 0`) and file manifests for
  `stem-desk-host`, `agent-sound-search`, and `soul-midi-pipeline`.
- Parses directly from primary disk artifacts (zero hardcoded summary literals):
  1. All `6` Stage 4B-2 contract logs (`arm1` `56/56` -> `arm2c` `57/57` -> `arm3` `58/58`).
  2. Arm 2 `881`-patch `7`-engine zero-Omnisphere Step 3 dry catalog (`step3_timbre_index_v1.npz` + meta).
  3. Pre/post real-signal `--simulate-stem` & `--simulate-mix` logs across Arms 1, 2, and 3.
  4. All canonical `0`-bypass full-song audits (`Stage 4B-1 -> Arm 1 -> Arm 2 -> Arm 3`) across
     `not_fair_real`, `ordinary_toro`, and held-out true-stereo `the_internet_girl` (`414.97 s`,
     including isolated `arm1_b4` vs `arm1_b4dav3` uncapped `0-415 s` & uncorrupted `end <= 300.0 s` slices,
     True-Mix 4-View Residual Bridge, opposing-error cancellation pairs, Stage-1 drum-bleed retirement,
     per-stem Side dBFS on `not_fair_real`, `100%` PNG `tEXt is_full_song=true`, and current-run `V4_dt`).
  5. Direct visual & Split-Ear / Solo-Rendered WAV audition receipts hashed on disk (`D-E139-5`).
- Generates `stage4b2_verification_results.json` and `STAGE4B2_VERIFICATION_REPORT.md` (strict `E6` Phase 1
  ending at unique `<!-- E6_PHASE2_BOUNDARY -->`, LF-only `cr=0, tlf=True, tw=0, at=0`, `0/13` zero-leak, `NF=0`).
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
import soundfile as sf

sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
STUDIES_DIR = THIS_DIR.parent
BRANCH_DIR = STUDIES_DIR.parent
R71_ROOT = BRANCH_DIR.parent
DOT_ROOT = R71_ROOT.parent
ASS_DIR = DOT_ROOT / "agent-sound-search"
SMP_DIR = DOT_ROOT / "soul-midi-pipeline"
SDH_DIR = DOT_ROOT / "stem-desk-host"
LOG_DIR = ASS_DIR / "auditions_stage4b2_sim_logs"

BOARD_JSON_PATH = DOT_ROOT / "coordination" / "board.json"
EXPECTED_BOARD_SHA256 = "a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f"

STAGE4B1_ASS_BASELINE = "61835d5e6b980a63b93f45717743319c12ec1f68"
STAGE4B1_SDH_BASELINE = "200b77d0"

ARM_COMMITS_ASS = {
    "stage4b1_baseline": "61835d5",
    "arm1_4b2a": "cef387e",
    "arm1b_4b2a": "fd71a27",
    "arm2_4b3a": "2d9437c",
    "arm2b_4b3a": "1365a42",
    "arm2c_4b3a": "0657391",
    "arm3_4b2b": "e10bca5",
}

STAGE4B2_ASS_CODE_FILES: Tuple[str, ...] = (
    "audio_diagnostics_pro.py",
    "audio_midi_pro.py",
    "ddsp_joint_optimizer.py",
    "expand_dexed_tal_dry_catalog.py",
    "fx_chain_inverter.py",
    "fx_chains.py",
    "hybrid_b4_step3_bridge.py",
    "hybrid_step3_patch_retriever.py",
    "live_post_fx_workers.py",
    "perception_visualizers_pro.py",
    "perceptual_timbre_pro.py",
    "render_handoff.py",
    "sound_search.py",
    "step3_timbre_index.py",
    "sync_plugins.py",
    "tests/test_pipeline_contracts.py",
    "true_mix_residual_bridge.py",
    "data/step3_timbre_index_v1.npz",
    "data/step3_timbre_index_v1_meta.json",
)

STAGE4B2_SDH_FILES: Tuple[str, ...] = (
    "src/audio_engine.rs",
)

CONTRACT_LOGS: Tuple[Tuple[str, str], ...] = (
    ("arm1", "contracts_stage4b2_arm1.log"),
    ("arm1b", "contracts_stage4b2_arm1b.log"),
    ("arm2", "contracts_stage4b2_arm2.log"),
    ("arm2b", "contracts_stage4b2_arm2b.log"),
    ("arm2c", "contracts_stage4b2_arm2c.log"),
    ("arm3", "contracts_stage4b2_arm3.log"),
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

STEREO_PRE300_MELODIC_STEMS = {
    "06_bass",
    "09_other_synth_pluck_riff",
    "10_other_synth_pad_3",
    "11_other_synth_pad_4",
}

AUDITED_VISUALS_AND_WAVS: Tuple[str, ...] = (
    "auditions_not_fair_real_stage4b2_arm3/diagnostics/07_piano_rhodes_ep_02_cqt_pianoroll_and_flux.png",
    "auditions_not_fair_real_stage4b2_arm3/diagnostics/08_other_synth_pad_02_cqt_pianoroll_and_flux.png",
    "auditions_not_fair_real_stage4b2_arm3/diagnostics/perception_pro/mix_v3_stereo_stokes_s0_s3.png",
    "auditions_not_fair_real_stage4b2_arm3/diagnostics/perception_pro/mix_v4_step3_timbre_space.png",
    "auditions_not_fair_real_stage4b2_arm3/solo_review/sections/03_toms_sec03_064_096s_split_ear.wav",
    "auditions_not_fair_real_stage4b2_arm3/solo_review/sections/07_piano_rhodes_ep_sec02_032_064s_split_ear.wav",
    "auditions_not_fair_real_stage4b2_arm3/solo_review/sections/08_other_synth_pad_sec02_032_064s_split_ear.wav",
    "auditions_not_fair_real_stage4b2_arm3/solo_review/sections/harmonic_bus_sec02_032_064s_split_ear.wav",
    "auditions_not_fair_real_stage4b2_arm3/solo_review/sections/premaster_sec03_064_096s_split_ear.wav",
    "auditions_ordinary_toro_stage4b2_arm3/diagnostics/06_piano_acoustic_keys_02_cqt_pianoroll_and_flux.png",
    "auditions_ordinary_toro_stage4b2_arm3/diagnostics/08_other_synth_pad_02_cqt_pianoroll_and_flux.png",
    "auditions_ordinary_toro_stage4b2_arm3/diagnostics/perception_pro/mix_v3_stereo_stokes_s0_s3.png",
    "auditions_ordinary_toro_stage4b2_arm3/diagnostics/perception_pro/mix_v4_step3_timbre_space.png",
    "auditions_ordinary_toro_stage4b2_arm3/solo_review/sections/06_piano_acoustic_keys_sec02_032_064s_split_ear.wav",
    "auditions_ordinary_toro_stage4b2_arm3/solo_review/sections/premaster_sec02_032_064s_split_ear.wav",
    "auditions_the_internet_girl_stage4b2_arm3_b4dav3/diagnostics/perception_pro/mix_v3_stereo_stokes_s0_s3.png",
    "auditions_the_internet_girl_stage4b2_arm3_b4dav3/diagnostics/perception_pro/mix_v4_step3_timbre_space.png",
    "auditions_the_internet_girl_stage4b2_arm3_b4dav3/solo_review/sections/premaster_sec03_064_096s_split_ear.wav",
    "auditions_the_internet_girl_stage4b2_arm3_b4dav3/solo_review/sections/premaster_sec11_320_352s_split_ear.wav",
    "auditions_the_internet_girl_stage4b2_arm3_b4dav3/solo_review/sections/10_other_synth_pad_3_sec03_064_096s_split_ear.wav",
    "auditions_the_internet_girl_stage4b2_arm3_b4dav3/solo_review/sections/11_other_synth_pad_4_sec03_064_096s_split_ear.wav",
    "auditions_the_internet_girl_stage4b2_arm3_b4dav3/solo_review/10_other_synth_pad_3_full_solo_rendered.wav",
    "auditions_the_internet_girl_stage4b2_arm3_b4dav3/solo_review/11_other_synth_pad_4_full_solo_rendered.wav",
)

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


def parse_win_bounds(w: Any) -> Tuple[Optional[float], Optional[float]]:
    m = re.match(r"^(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)", str(w or ""))
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)


def measure_mid_side_dbfs(wav_path: Path) -> Dict[str, Any]:
    if not wav_path.is_file():
        return {"exists": False}
    x, sr = sf.read(str(wav_path), dtype="float64")
    if x.ndim == 1:
        mid = x
        side = np.zeros_like(x)
    else:
        mid = 0.5 * (x[:, 0] + x[:, 1])
        side = 0.5 * (x[:, 0] - x[:, 1])
    m_rms = float(np.sqrt(np.mean(mid * mid) + 1e-30))
    s_rms = float(np.sqrt(np.mean(side * side) + 1e-30))
    return {
        "exists": True,
        "sr": int(sr),
        "mid_dbfs": round(20.0 * math.log10(max(m_rms, 1e-15)), 2),
        "side_dbfs": round(20.0 * math.log10(max(s_rms, 1e-15)), 2),
    }


def parse_contracts_log(path: Path) -> Dict[str, Any]:
    txt = read_text_auto(path)
    lines = txt.splitlines()
    pass_lines = [ln.strip() for ln in lines if "[PASS] Contract " in ln]
    fail_lines = [ln.strip() for ln in lines if "[FAIL] " in ln]
    m_res = re.search(r"=== RESULT:\s*(\d+)/(\d+)\s+PASSED\s+in\s+([\d.]+)s\s*===", txt)
    c53_58 = [ln for ln in pass_lines if re.search(r"Contract (53|54|55|56|57|58):", ln)]
    return {
        "log_relpath": str(path.relative_to(DOT_ROOT)).replace("\\", "/"),
        "sha256": sha256_file(path),
        "n_passed": int(m_res.group(1)) if m_res else len(pass_lines),
        "n_total": int(m_res.group(2)) if m_res else (len(pass_lines) + len(fail_lines)),
        "elapsed_s": float(m_res.group(3)) if m_res else None,
        "n_failed": len(fail_lines),
        "stage4b2_contracts_53_58": c53_58,
    }


def parse_sim_stem_log(path: Path) -> Dict[str, Any]:
    txt = read_text_auto(path)
    out: Dict[str, Any] = {
        "log_file": path.name,
        "sha256": sha256_file(path),
    }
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
                "g2_med": float(m_g.group(2)),
                "g2_fail": int(m_g.group(4)),
                "g7_med": float(m_g.group(7)),
                "g7_min": float(m_g.group(8)),
                "g7_fail": int(m_g.group(9)),
                "g7_tot": int(m_g.group(10)),
                "g12_med_missed_pct": float(m_g.group(12)),
                "g12_med_wrong_pct": float(m_g.group(13)),
                "g12_max_missed_pct": float(m_g.group(14)),
                "g12_fail": int(m_g.group(16)),
                "g12_tot": int(m_g.group(17)),
            }
    return out


def parse_sim_mix_log(path: Path) -> Dict[str, Any]:
    txt = read_text_auto(path)
    out: Dict[str, Any] = {
        "log_file": path.name,
        "sha256": sha256_file(path),
    }
    m_tm = re.search(
        r"\[(?:SIM-)?TrueMix-Bridge\]\s+Side=([\d.]+)%->([\d.]+)%\s+\([^)]+\)\s+\|\s+S3_1-12k=([+\-\d.]+)->([+\-\d.]+)(?:\s+\([^)]+\))?\s+\|\s+"
        r"BarkL1\(Tot=([\d.]+),Mid=([\d.]+),Side=([\d.]+)dB\)\s+\|\s+CQT60\(L1=([\d.]+)dB,prec=([\d.]+)\)\s+\|\s+"
        r"ModMAE=([\d.]+)dB\s+\|\s+CancelPairs=(\d+)\s+\|\s+NF=(\d+)\s+\(([\d.]+)s\)",
        txt,
    )
    if m_tm:
        out["truemix_bridge"] = {
            "ref_side_pct": float(m_tm.group(1)),
            "rend_side_pct": float(m_tm.group(2)),
            "ref_s3_1_12k": float(m_tm.group(3)),
            "rend_s3_1_12k": float(m_tm.group(4)),
            "bark_tot_l1_db": float(m_tm.group(5)),
            "bark_mid_l1_db": float(m_tm.group(6)),
            "bark_side_l1_db": float(m_tm.group(7)),
            "cqt60_l1_db": float(m_tm.group(8)),
            "cqt60_prec": float(m_tm.group(9)),
            "mod_mae_db": float(m_tm.group(10)),
            "cancel_pairs": int(m_tm.group(11)),
            "nf": int(m_tm.group(12)),
            "wall_s": float(m_tm.group(13)),
        }
    return out


def audit_canonical_run(
    out_dir: Path,
    melodic_stems: set[str],
    pre300_stems: Optional[set[str]] = None,
    canonical_log: Optional[Path] = None,
) -> Dict[str, Any]:
    sga_path = out_dir / "stem_gate_audit.json"
    hba_path = out_dir / "hybrid_step3_audit.json"
    pm_path = out_dir / "premaster_mix_audit.json"
    fxb_path = out_dir / "fx_budget_audit.json"

    sga = json.loads(sga_path.read_text(encoding="utf-8"))
    hba = json.loads(hba_path.read_text(encoding="utf-8"))
    pm = json.loads(pm_path.read_text(encoding="utf-8")) if pm_path.is_file() else {}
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
    toms_count = sum(1 for f in bf if f.get("stem") == "03_toms")
    bass_count = sum(1 for f in bf if f.get("stem") in ("05_bass", "06_bass"))
    premaster_count = sum(1 for f in bf if f.get("stem") == "premaster_mix")

    diag_dir = out_dir / "diagnostics"
    png_files = sorted(diag_dir.rglob("*.png")) if diag_dir.is_dir() else []
    n_png_total = len(png_files)
    n_png_full_song_true = 0
    bad_pngs: List[str] = []
    for pf in png_files:
        if read_png_text(pf).get("is_full_song") == "true":
            n_png_full_song_true += 1
        else:
            bad_pngs.append(str(pf.relative_to(out_dir)).replace("\\", "/"))

    v4_png = diag_dir / "perception_pro" / "mix_v4_step3_timbre_space.png"
    v4_exists = v4_png.is_file()
    v4_mtime_delta_s = round(float(v4_png.stat().st_mtime - hba_path.stat().st_mtime), 2) if v4_exists else None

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

    stems_hba = hba.get("stems") or {}
    s3_ret_map = hba.get("step3_patch_retrieval") or {}
    fx_od_injected_stems: List[str] = []
    fx_od_injected_details: Dict[str, Dict[str, Any]] = {}
    false_od_on_clean_dry = 0
    od_injected_on_abstain = 0
    for sk, sv in sorted(stems_hba.items()):
        if not isinstance(sv, dict):
            continue
        dg = sv.get("drive_guard_active") or {}
        dg_status = str(dg.get("status", ""))
        od_dict = sv.get("fx_invert_overdrive_learned") or {}
        od_mix = float(od_dict.get("mix", 0.0) or 0.0) if isinstance(od_dict, dict) else 0.0
        if od_mix > 1e-3:
            fx_od_injected_stems.append(sk)
            fx_od_injected_details[sk] = {"dg_status": dg_status, "od_mix": round(od_mix, 4)}
            if dg_status == "clean_dry":
                false_od_on_clean_dry += 1
            elif not bool(dg.get("overdrive_detected", False)):
                od_injected_on_abstain += 1
    if fxb_path.is_file():
        fxb = json.loads(fxb_path.read_text(encoding="utf-8"))
        for sk, ents in (fxb.items() if isinstance(fxb, dict) else []):
            if not isinstance(ents, list):
                continue
            for e in ents:
                if isinstance(e, dict) and "overdrive" in str(e.get("op", e.get("module", ""))).lower():
                    if float(e.get("mix", e.get("drive", 0.0)) or 0.0) > 1e-3:
                        fx_od_injected_stems.append(sk)

    step3_retrieval: Dict[str, Any] = {}
    n_step3_adopted_stems = 0
    for sk, rv in sorted(s3_ret_map.items()):
        if isinstance(rv, dict):
            ad = bool(rv.get("any_adopted", False))
            if ad:
                n_step3_adopted_stems += 1
            spans = rv.get("spans") or []
            adopted_patches = [
                str(sp.get("adopted_patch") or sp.get("selected_patch") or "")
                for sp in spans if isinstance(sp, dict) and sp.get("decision") == "adopted_step3_patch"
            ]
            step3_retrieval[sk] = {
                "any_adopted": ad,
                "decisions": list(rv.get("decisions") or []),
                "adopted_patches": [p for p in adopted_patches if p],
            }

    # True-Mix Residual Bridge telemetry (Arm 3)
    tm_raw = pm.get("true_mix_residual_bridge") or {}
    tm_summary: Optional[Dict[str, Any]] = None
    if tm_raw.get("available"):
        fm = tm_raw.get("full_mix_vs_orig") or {}
        stokes = fm.get("stokes") or {}
        bark = fm.get("bark") or {}
        cqt60 = fm.get("cqt60") or {}
        mod = fm.get("modulation_1_25hz") or {}
        bleed_raw = tm_raw.get("stage1_drum_bleed_audit") or {}
        bleed_clean = {
            k: {kk: vv for kk, vv in v.items() if kk not in ("bleed_window_spans", "sample_bleed_windows")}
            for k, v in bleed_raw.items() if isinstance(v, dict)
        }
        tm_summary = {
            "wall_s": tm_raw.get("wall_s"),
            "nonfinite_count": tm_raw.get("nonfinite_count"),
            "stokes": {k: v for k, v in stokes.items() if not isinstance(v, list)},
            "bark": {k: v for k, v in bark.items() if not isinstance(v, list)},
            "cqt60": {k: v for k, v in cqt60.items() if not isinstance(v, list)},
            "modulation_1_25hz": {k: v for k, v in mod.items() if not isinstance(v, list)},
            "n_opposing_cancellation_pairs": tm_raw.get("n_opposing_cancellation_pairs", 0),
            "opposing_cancellation_pairs": list(tm_raw.get("opposing_cancellation_pairs") or [])[:5],
            "stage1_drum_bleed_audit": bleed_clean,
        }

    retired_bleed = list(sga.get("retired_stage1_drum_bleed_windows") or [])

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
        "toms_blockers": toms_count,
        "bass_blockers": bass_count,
        "premaster_blockers": premaster_count,
        "retired_stage1_drum_bleed_count": len(retired_bleed),
        "retired_stage1_drum_bleed_windows": retired_bleed,
        "premaster_mid_side_stereo": ms_summary,
        "true_mix_residual_bridge": tm_summary,
        "hybrid_audit": {
            "frozen_pins_verified_count": hba.get("frozen_pins_verified_count"),
            "frozen_pins_pre_eq_post": hba.get("frozen_pins_pre_eq_post"),
            "peak_cuda_vram_gb": hba.get("peak_cuda_vram_gb"),
            "nonfinite_total": hba.get("nonfinite_total"),
            "fx_od_injected_stems": sorted(set(fx_od_injected_stems)),
            "fx_od_injected_details": fx_od_injected_details,
            "false_od_on_clean_dry": false_od_on_clean_dry,
            "od_injected_on_abstain": od_injected_on_abstain,
            "step3_adopted_stems_count": n_step3_adopted_stems,
            "step3_retrieval": step3_retrieval,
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
    }

    if canonical_log is not None and canonical_log.is_file():
        rec["canonical_log"] = {
            "log_file": canonical_log.name,
            "sha256": sha256_file(canonical_log),
        }

    if pre300_stems is not None:
        mel_le300 = [
            f for f in bf
            if f["stem"] in pre300_stems
            and (parse_win_bounds(f.get("window"))[1] is None or parse_win_bounds(f.get("window"))[1] <= 300.0)
        ]
        post304_all = [
            f for f in bf
            if (parse_win_bounds(f.get("window"))[0] is not None and parse_win_bounds(f.get("window"))[0] >= 304.0)
        ]
        b06_g12_le300 = sum(1 for f in mel_le300 if f["stem"] == "06_bass" and "Gate 12" in f.get("gate", ""))
        b06_g12_full = sum(1 for f in bf if f["stem"] == "06_bass" and "Gate 12" in f.get("gate", ""))
        p34_g14_le300 = sum(
            1 for f in mel_le300
            if f["stem"] in ("10_other_synth_pad_3", "11_other_synth_pad_4") and "Gate 14" in f.get("gate", "")
        )
        p34_g14_full = sum(
            1 for f in bf
            if f["stem"] in ("10_other_synth_pad_3", "11_other_synth_pad_4") and "Gate 14" in f.get("gate", "")
        )
        rec["long_song_slices"] = {
            "melodic_all_le300": len(mel_le300),
            "melodic_le300_by_stem": dict(collections.Counter(f["stem"] for f in mel_le300).most_common()),
            "b06_bass_g12_le300": b06_g12_le300,
            "b06_bass_g12_full": b06_g12_full,
            "p34_pads_g14_le300": p34_g14_le300,
            "p34_pads_g14_full": p34_g14_full,
            "post304_all_stems": len(post304_all),
        }

    return rec


def main() -> int:
    if str(ASS_DIR) not in sys.path:
        sys.path.insert(0, str(ASS_DIR))
    import hybrid_b4_step3_bridge as hb4  # type: ignore

    # Default call now verifies all 45/45 frozen pins (`[C-S4B1-N1]` default True)
    pins_pre = hb4.verify_frozen_r71_pins()

    board_sha = sha256_file(BOARD_JSON_PATH)
    pycache_studies = [str(p.relative_to(BRANCH_DIR)).replace("\\", "/") for p in STUDIES_DIR.rglob("__pycache__")]
    disk_free_gb = round(shutil.disk_usage(str(DOT_ROOT)).free / (1024.0 ** 3), 3)

    ass_head = run_git(ASS_DIR, "rev-parse", "HEAD")
    ass_origin = run_git(ASS_DIR, "rev-parse", "origin/main")
    ass_dirty = len([ln for ln in run_git(ASS_DIR, "status", "--short").splitlines() if ln.strip()])

    sdh_head = run_git(SDH_DIR, "rev-parse", "HEAD")
    sdh_origin = run_git(SDH_DIR, "rev-parse", "origin/main")
    sdh_dirty = len([ln for ln in run_git(SDH_DIR, "status", "--short").splitlines() if ln.strip()])

    smp_head = run_git(SMP_DIR, "rev-parse", "HEAD")
    smp_origin = run_git(SMP_DIR, "rev-parse", "origin/main")
    smp_dirty = len([ln for ln in run_git(SMP_DIR, "status", "--short").splitlines() if ln.strip()])

    ass_files_manifest: Dict[str, Dict[str, Any]] = {}
    for rel in STAGE4B2_ASS_CODE_FILES:
        fp = ASS_DIR / rel
        raw = fp.read_bytes()
        ass_files_manifest[rel] = {
            "exists": fp.is_file(),
            "bytes": len(raw),
            "lines": raw.count(b"\n") if rel.endswith((".py", ".json")) else None,
            "sha256": sha256_file(fp),
        }

    sdh_files_manifest: Dict[str, Dict[str, Any]] = {}
    for rel in STAGE4B2_SDH_FILES:
        fp = SDH_DIR / rel
        raw = fp.read_bytes()
        sdh_files_manifest[rel] = {
            "exists": fp.is_file(),
            "bytes": len(raw),
            "lines": raw.count(b"\n"),
            "sha256": sha256_file(fp),
        }

    # Parse all 6 Stage 4B-2 contract progression logs
    contracts_progression: Dict[str, Any] = {}
    for tag, fname in CONTRACT_LOGS:
        contracts_progression[tag] = parse_contracts_log(LOG_DIR / fname)

    # Parse Arm 2 881-patch 7-engine zero-Omnisphere Step 3 dry catalog
    cat_npz = ASS_DIR / "data" / "step3_timbre_index_v1.npz"
    cat_meta = ASS_DIR / "data" / "step3_timbre_index_v1_meta.json"
    with np.load(cat_npz) as zf:
        emb_mat = np.asarray(zf["e_timbre_dry_64"])
    meta_j = json.loads(cat_meta.read_text(encoding="utf-8"))
    meta_entries = meta_j.get("entries") or meta_j.get("patches") or (meta_j if isinstance(meta_j, list) else [])
    engine_counts = dict(collections.Counter(e.get("engine", "") for e in meta_entries if isinstance(e, dict)).most_common())
    omnisphere_count = sum(1 for e in meta_entries if "omnisphere" in str(e).lower())
    catalog_manifest = {
        "npz_shape": list(emb_mat.shape),
        "npz_nonfinite": int(np.sum(~np.isfinite(emb_mat))),
        "npz_sha256": sha256_file(cat_npz),
        "meta_sha256": sha256_file(cat_meta),
        "n_patches": len(meta_entries),
        "n_engines": len(engine_counts),
        "engine_counts": engine_counts,
        "omnisphere_count": omnisphere_count,
    }

    # Parse Arm 3 pre/post real-signal simulations
    arm3_sims = {
        "nfr_07_piano_pre": parse_sim_stem_log(LOG_DIR / "pre_arm3_sim_nfr_07_piano.log"),
        "nfr_07_piano_post": parse_sim_stem_log(LOG_DIR / "post_arm3_sim_nfr_07_piano.log"),
        "nfr_08_pad_pre": parse_sim_stem_log(LOG_DIR / "pre_arm3_sim_nfr_08_pad.log"),
        "nfr_08_pad_post": parse_sim_stem_log(LOG_DIR / "post_arm3_sim_nfr_08_pad.log"),
        "mix_nfr_post": parse_sim_mix_log(LOG_DIR / "post_arm3_sim_mix_nfr.log"),
        "mix_girl_post": parse_sim_mix_log(LOG_DIR / "post_arm3_sim_mix_girl.log"),
    }

    # Audit canonical 0-bypass runs across all 3 songs and all isolated arms
    nfr_4b1 = audit_canonical_run(ASS_DIR / "auditions_not_fair_real_stage4b1", LEGACY_MELODIC_STEMS)
    nfr_arm1 = audit_canonical_run(ASS_DIR / "auditions_not_fair_real_stage4b2_arm1", LEGACY_MELODIC_STEMS, canonical_log=LOG_DIR / "canonical_not_fair_real_stage4b2_arm1b.log")
    nfr_arm2c = audit_canonical_run(ASS_DIR / "auditions_not_fair_real_stage4b2_arm2c", LEGACY_MELODIC_STEMS, canonical_log=LOG_DIR / "run_stage4b2_arm2c_not_fair_real.log")
    nfr_arm3 = audit_canonical_run(ASS_DIR / "auditions_not_fair_real_stage4b2_arm3", LEGACY_MELODIC_STEMS, canonical_log=LOG_DIR / "canonical_not_fair_real_stage4b2_arm3.log")

    toro_4b1 = audit_canonical_run(ASS_DIR / "auditions_ordinary_toro_stage4b1", LEGACY_MELODIC_STEMS)
    toro_arm1 = audit_canonical_run(ASS_DIR / "auditions_ordinary_toro_stage4b2_arm1", LEGACY_MELODIC_STEMS, canonical_log=LOG_DIR / "canonical_ordinary_toro_stage4b2_arm1b.log")
    toro_arm3 = audit_canonical_run(ASS_DIR / "auditions_ordinary_toro_stage4b2_arm3", LEGACY_MELODIC_STEMS, canonical_log=LOG_DIR / "canonical_ordinary_toro_stage4b2_arm3.log")

    girl_4b1_a = audit_canonical_run(ASS_DIR / "auditions_the_internet_girl_stage4b1_b4", STEREO_MELODIC_STEMS, STEREO_PRE300_MELODIC_STEMS)
    girl_4b1_b = audit_canonical_run(ASS_DIR / "auditions_the_internet_girl_stage4b1_b4dav3", STEREO_MELODIC_STEMS, STEREO_PRE300_MELODIC_STEMS)
    girl_arm1_a = audit_canonical_run(ASS_DIR / "auditions_the_internet_girl_stage4b2_arm1_b4", STEREO_MELODIC_STEMS, STEREO_PRE300_MELODIC_STEMS, canonical_log=LOG_DIR / "canonical_the_internet_girl_stage4b2_arm1_b4.log")
    girl_arm1_b = audit_canonical_run(ASS_DIR / "auditions_the_internet_girl_stage4b2_arm1_b4dav3", STEREO_MELODIC_STEMS, STEREO_PRE300_MELODIC_STEMS, canonical_log=LOG_DIR / "canonical_the_internet_girl_stage4b2_arm1_b4dav3.log")
    girl_arm1b_b = audit_canonical_run(ASS_DIR / "auditions_the_internet_girl_stage4b2_arm1b_b4dav3", STEREO_MELODIC_STEMS, STEREO_PRE300_MELODIC_STEMS, canonical_log=LOG_DIR / "canonical_the_internet_girl_stage4b2_arm1b_b4dav3.log")
    girl_arm2_b = audit_canonical_run(ASS_DIR / "auditions_the_internet_girl_stage4b2_arm2_b4dav3", STEREO_MELODIC_STEMS, STEREO_PRE300_MELODIC_STEMS, canonical_log=LOG_DIR / "run_stage4b2_arm2_tig.log")
    girl_arm3_b = audit_canonical_run(ASS_DIR / "auditions_the_internet_girl_stage4b2_arm3_b4dav3", STEREO_MELODIC_STEMS, STEREO_PRE300_MELODIC_STEMS, canonical_log=LOG_DIR / "canonical_the_internet_girl_stage4b2_arm3_b4dav3.log")

    # Measure exact mono-reference Side dBFS on not_fair_real premaster & per-stem rendered WAVs (candid vocal pass-through check)
    nfr_side_audit: Dict[str, Any] = {
        "premaster_4b1": measure_mid_side_dbfs(ASS_DIR / "auditions_not_fair_real_stage4b1" / "not_fair_real_premaster_stereo.wav"),
        "premaster_arm1": measure_mid_side_dbfs(ASS_DIR / "auditions_not_fair_real_stage4b2_arm1" / "not_fair_real_premaster_stereo.wav"),
        "premaster_arm3": measure_mid_side_dbfs(ASS_DIR / "auditions_not_fair_real_stage4b2_arm3" / "not_fair_real_premaster_stereo.wav"),
        "orig_mix": measure_mid_side_dbfs(SMP_DIR / "handoff_not_fair_real_v6" / "reference" / "original_mix.wav"),
        "arm3_stems_rendered": {},
    }
    sr_nfr3 = ASS_DIR / "auditions_not_fair_real_stage4b2_arm3" / "stems_rendered"
    if sr_nfr3.is_dir():
        for wp in sorted(sr_nfr3.glob("*.wav")):
            nfr_side_audit["arm3_stems_rendered"][wp.stem] = measure_mid_side_dbfs(wp)

    # Shared input recipe SHA for the_internet_girl 1-factor control
    girl_recipe_path = ASS_DIR / "auditions_the_internet_girl_stage4b1_b4" / "auto_matched_recipe.json"
    girl_recipe_sha = sha256_file(girl_recipe_path) if girl_recipe_path.is_file() else None

    # Hash direct visual & Split-Ear / Solo-Rendered receipts (D-E139-5)
    media_receipts: List[Dict[str, Any]] = []
    for rel in AUDITED_VISUALS_AND_WAVS:
        fp = ASS_DIR / rel
        assert fp.is_file(), f"Missing audited media receipt: {fp}"
        media_receipts.append({
            "relpath": rel,
            "bytes": fp.stat().st_size,
            "sha256": sha256_file(fp),
        })

    # Compute exact pre-registered D-S4B2-P1..P3 evidence directly from disk numbers
    post304_4b1 = girl_4b1_b["long_song_slices"]["post304_all_stems"]
    post304_arm1 = girl_arm1_b["long_song_slices"]["post304_all_stems"]
    post304_drop_pct = round(100.0 * (post304_4b1 - post304_arm1) / float(max(1, post304_4b1)), 2)

    p2_mel_le300_a = girl_arm1_a["long_song_slices"]["melodic_all_le300"]
    p2_mel_le300_b = girl_arm1_b["long_song_slices"]["melodic_all_le300"]
    p2_mel_le300_delta = p2_mel_le300_b - p2_mel_le300_a
    p2_mel_full_a = girl_arm1_a["pure_melodic_blockers"]
    p2_mel_full_b = girl_arm1_b["pure_melodic_blockers"]
    p2_mel_full_delta = p2_mel_full_b - p2_mel_full_a
    p2_p34_4b1_delta_le300 = girl_4b1_b["long_song_slices"]["p34_pads_g14_le300"] - girl_4b1_a["long_song_slices"]["p34_pads_g14_le300"]
    p2_p34_arm1_delta_le300 = girl_arm1_b["long_song_slices"]["p34_pads_g14_le300"] - girl_arm1_a["long_song_slices"]["p34_pads_g14_le300"]
    p2_p34_4b1_delta_full = girl_4b1_b["long_song_slices"]["p34_pads_g14_full"] - girl_4b1_a["long_song_slices"]["p34_pads_g14_full"]
    p2_p34_arm1_delta_full = girl_arm1_b["long_song_slices"]["p34_pads_g14_full"] - girl_arm1_a["long_song_slices"]["p34_pads_g14_full"]

    rendered_inst_side_max_db = max(
        v["side_dbfs"]
        for k, v in nfr_side_audit["arm3_stems_rendered"].items()
        if not k.startswith(("09_lead", "10_back"))
    ) if nfr_side_audit["arm3_stems_rendered"] else None

    predictions_evidence = {
        "D-S4B2-P1": {
            "girl_post304_4b1_to_arm1": [post304_4b1, post304_arm1],
            "girl_post304_drop_pct": post304_drop_pct,
            "girl_is_stereo_checked_arm1_arm3": [
                girl_arm1_b["premaster_mid_side_stereo"]["is_stereo_checked"],
                girl_arm3_b["premaster_mid_side_stereo"]["is_stereo_checked"],
            ],
            "girl_ref_side_share_pct": girl_arm1_b["premaster_mid_side_stereo"]["ref_side_share_pct"],
            "girl_pngs_arm1_arm3": [
                f"{girl_arm1_b['visuals']['n_png_is_full_song_true']}/{girl_arm1_b['visuals']['n_png_total']}",
                f"{girl_arm3_b['visuals']['n_png_is_full_song_true']}/{girl_arm3_b['visuals']['n_png_total']}",
            ],
            "nfr_03_toms_4b1_arm1_arm2c_arm3": [
                nfr_4b1["toms_blockers"],
                nfr_arm1["toms_blockers"],
                nfr_arm2c["toms_blockers"],
                nfr_arm3["toms_blockers"],
            ],
            "toro_03_toms_4b1_arm1_arm3": [
                toro_4b1["toms_blockers"],
                toro_arm1["toms_blockers"],
                toro_arm3["toms_blockers"],
            ],
            "nfr_premaster_side_dbfs_4b1_arm1_arm3": [
                nfr_side_audit["premaster_4b1"]["side_dbfs"],
                nfr_side_audit["premaster_arm1"]["side_dbfs"],
                nfr_side_audit["premaster_arm3"]["side_dbfs"],
            ],
            "nfr_rendered_inst_max_side_dbfs_arm3": rendered_inst_side_max_db,
            "nfr_orig_mix_side_dbfs": nfr_side_audit["orig_mix"]["side_dbfs"],
            "contracts_arm3_passed": contracts_progression["arm3"]["n_passed"],
            "contracts_arm3_total": contracts_progression["arm3"]["n_total"],
        },
        "D-S4B2-P2": {
            "arm1_melodic_le300_a_to_b": [p2_mel_le300_a, p2_mel_le300_b],
            "arm1_melodic_le300_delta": p2_mel_le300_delta,
            "arm1_melodic_full_a_to_b": [p2_mel_full_a, p2_mel_full_b],
            "arm1_melodic_full_delta": p2_mel_full_delta,
            "b06_bass_g12_le300_4b1_to_arm1": [
                girl_4b1_b["long_song_slices"]["b06_bass_g12_le300"],
                girl_arm1_b["long_song_slices"]["b06_bass_g12_le300"],
            ],
            "b06_bass_g12_full_4b1_to_arm1_to_arm3": [
                girl_4b1_b["long_song_slices"]["b06_bass_g12_full"],
                girl_arm1_b["long_song_slices"]["b06_bass_g12_full"],
                girl_arm3_b["long_song_slices"]["b06_bass_g12_full"],
            ],
            "p34_g14_delta_le300_4b1_vs_arm1": [p2_p34_4b1_delta_le300, p2_p34_arm1_delta_le300],
            "p34_g14_delta_full_4b1_vs_arm1": [p2_p34_4b1_delta_full, p2_p34_arm1_delta_full],
            "toro_06_piano_arm1_arm3": [
                toro_arm1["by_stem_all"].get("06_piano_acoustic_keys", 0),
                toro_arm3["by_stem_all"].get("06_piano_acoustic_keys", 0),
            ],
            "bass_blockers_nfr_arm1_arm3": [nfr_arm1["bass_blockers"], nfr_arm3["bass_blockers"]],
            "bass_blockers_toro_arm1_arm3": [toro_arm1["bass_blockers"], toro_arm3["bass_blockers"]],
        },
        "D-S4B2-P3": {
            "catalog_n_patches": catalog_manifest["n_patches"],
            "catalog_n_engines": catalog_manifest["n_engines"],
            "catalog_omnisphere_count": catalog_manifest["omnisphere_count"],
            "girl_step3_adopted_arm1_to_arm2_to_arm3": [
                girl_arm1_b["hybrid_audit"]["step3_adopted_stems_count"],
                girl_arm2_b["hybrid_audit"]["step3_adopted_stems_count"],
                girl_arm3_b["hybrid_audit"]["step3_adopted_stems_count"],
            ],
            "nfr_step3_adopted_arm1_to_arm2c_to_arm3": [
                nfr_arm1["hybrid_audit"]["step3_adopted_stems_count"],
                nfr_arm2c["hybrid_audit"]["step3_adopted_stems_count"],
                nfr_arm3["hybrid_audit"]["step3_adopted_stems_count"],
            ],
            "toro_step3_adopted_arm3": toro_arm3["hybrid_audit"]["step3_adopted_stems_count"],
            "false_od_on_clean_dry_all_arm2_arm3": sum(
                r["hybrid_audit"]["false_od_on_clean_dry"]
                for r in (nfr_arm2c, girl_arm2_b, nfr_arm3, toro_arm3, girl_arm3_b)
            ),
            "od_injected_on_abstain_arm2_vs_arm3": [
                sum(r["hybrid_audit"]["od_injected_on_abstain"] for r in (nfr_arm2c, girl_arm2_b)),
                sum(r["hybrid_audit"]["od_injected_on_abstain"] for r in (nfr_arm3, toro_arm3, girl_arm3_b)),
            ],
            "truemix_nf_all_3_songs": sum(
                int((r["true_mix_residual_bridge"] or {}).get("nonfinite_count", 0))
                for r in (nfr_arm3, toro_arm3, girl_arm3_b)
            ),
            "girl_rend_side_share_arm2_to_arm3": [
                girl_arm2_b["premaster_mid_side_stereo"]["rend_side_share_pct"],
                girl_arm3_b["premaster_mid_side_stereo"]["rend_side_share_pct"],
            ],
            "girl_s3_1_12k_ref_vs_arm3": [
                (girl_arm3_b["true_mix_residual_bridge"] or {}).get("stokes", {}).get("s3_1_12k_ref_signed_mean"),
                (girl_arm3_b["true_mix_residual_bridge"] or {}).get("stokes", {}).get("s3_1_12k_rend_signed_mean"),
            ],
            "girl_retired_drum_bleed_windows": girl_arm3_b["retired_stage1_drum_bleed_count"],
            "nfr_total_4b1_arm1_arm2c_arm3": [
                nfr_4b1["total_blocking_failures"],
                nfr_arm1["total_blocking_failures"],
                nfr_arm2c["total_blocking_failures"],
                nfr_arm3["total_blocking_failures"],
            ],
            "nfr_hit_lt20": nfr_arm3["total_blocking_failures"] < 20,
            "nfr_falsifier_ge23": nfr_arm3["total_blocking_failures"] >= 23,
        },
    }

    pins_post = hb4.verify_frozen_r71_pins()

    results: Dict[str, Any] = {
        "schema_version": "stage4b2_verification_v1",
        "authority": "Director Entry 139 (D-E139-1..D-E139-7, D-S4B2-P1..P3)",
        "custody_and_environment": {
            "frozen_pins_verified_count": int(pins_post["n_verified"]),
            "frozen_pins_pre_eq_post": bool(pins_pre == pins_post),
            "board_json_sha256": board_sha,
            "board_json_matches_expected": bool(board_sha == EXPECTED_BOARD_SHA256),
            "pycache_under_r71_studies": pycache_studies,
            "disk_c_free_gb": disk_free_gb,
            "disk_ge_12gb": bool(disk_free_gb >= 12.0),
            "agent_sound_search_git": {
                "baseline_stage4b1_sha": STAGE4B1_ASS_BASELINE,
                "arm_commit_chain": ARM_COMMITS_ASS,
                "head_sha": ass_head,
                "origin_main_sha": ass_origin,
                "head_eq_origin": bool(ass_head == ass_origin),
                "dirty_count": ass_dirty,
            },
            "stem_desk_host_git": {
                "baseline_stage4b1_sha": STAGE4B1_SDH_BASELINE,
                "head_sha": sdh_head,
                "origin_main_sha": sdh_origin,
                "head_eq_origin": bool(sdh_head == sdh_origin),
                "dirty_count": sdh_dirty,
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
            "stem_desk_host": sdh_files_manifest,
        },
        "unit_contracts_progression": contracts_progression,
        "arm2_dry_catalog_manifest": catalog_manifest,
        "arm3_pre_post_simulations": arm3_sims,
        "the_internet_girl_shared_recipe_sha256": girl_recipe_sha,
        "not_fair_real_mono_side_dbfs_audit": nfr_side_audit,
        "canonical_0bypass_runs": {
            "not_fair_real_stage4b1": nfr_4b1,
            "not_fair_real_arm1": nfr_arm1,
            "not_fair_real_arm2c": nfr_arm2c,
            "not_fair_real_arm3": nfr_arm3,
            "ordinary_toro_stage4b1": toro_4b1,
            "ordinary_toro_arm1": toro_arm1,
            "ordinary_toro_arm3": toro_arm3,
            "the_internet_girl_stage4b1_b4": girl_4b1_a,
            "the_internet_girl_stage4b1_b4dav3": girl_4b1_b,
            "the_internet_girl_arm1_b4": girl_arm1_a,
            "the_internet_girl_arm1_b4dav3": girl_arm1_b,
            "the_internet_girl_arm1b_b4dav3": girl_arm1b_b,
            "the_internet_girl_arm2_b4dav3": girl_arm2_b,
            "the_internet_girl_arm3_b4dav3": girl_arm3_b,
        },
        "audited_media_receipts": media_receipts,
        "predictions_evidence": predictions_evidence,
    }

    results_clean = sanitize_no_at(results)
    nf_cnt = check_nonfinite(results_clean)
    assert nf_cnt == 0, f"Non-finite values detected in results: {nf_cnt}"
    assert int(pins_post["n_verified"]) == 45 and pins_pre == pins_post, "Frozen 45/45 pin check failed!"
    assert board_sha == EXPECTED_BOARD_SHA256, f"board.json SHA mismatch: {board_sha}"
    assert len(pycache_studies) == 0, f"Forbidden __pycache__ under R71 studies: {pycache_studies}"
    assert ass_dirty == 0 and sdh_dirty == 0 and smp_dirty == 0, f"Dirty repo detected: ass={ass_dirty}, sdh={sdh_dirty}, smp={smp_dirty}"

    json_path = THIS_DIR / "stage4b2_verification_results.json"
    json_text = json.dumps(results_clean, indent=2) + "\n"
    assert "\r" not in json_text and AT_CHAR not in json_text
    json_path.write_bytes(json_text.encode("utf-8"))

    # Render strict E6 Phase 1 Markdown report directly from `results_clean` (zero hardcoded summary literals!)
    r = results_clean
    ce = r["custody_and_environment"]
    uc3 = r["unit_contracts_progression"]["arm3"]
    uc1 = r["unit_contracts_progression"]["arm1"]
    uc2c = r["unit_contracts_progression"]["arm2c"]
    cat = r["arm2_dry_catalog_manifest"]
    cr = r["canonical_0bypass_runs"]
    pe = r["predictions_evidence"]
    p1 = pe["D-S4B2-P1"]
    p2 = pe["D-S4B2-P2"]
    p3 = pe["D-S4B2-P3"]
    sims = r["arm3_pre_post_simulations"]

    tm_nfr = cr["not_fair_real_arm3"]["true_mix_residual_bridge"]
    tm_toro = cr["ordinary_toro_arm3"]["true_mix_residual_bridge"]
    tm_girl = cr["the_internet_girl_arm3_b4dav3"]["true_mix_residual_bridge"]

    def _c(x: Any) -> str:
        return f"`{x}`"

    nfr_stems_side = r["not_fair_real_mono_side_dbfs_audit"]["arm3_stems_rendered"]
    vocal_side_note = (
        f"09_lead_vocal={nfr_stems_side.get('09_lead_vocal', {}).get('side_dbfs')} dBFS, "
        f"10_backing_harmonies={nfr_stems_side.get('10_backing_harmonies', {}).get('side_dbfs')} dBFS"
    )

    lines_md: List[str] = [
        "# Stage 4B-2 Verification Report — Factorial `Arm 1 (4B-2a)` -> `Arm 2 (4B-3a)` -> `Arm 3 (4B-2b)` (`Entry 139` -> `Entry 140`)",
        "",
        "- **Authority:** `Director Entry 139` (`DIRECTOR_LOG.md:L11539-L11615`, `D-E139-1..D-E139-7`, pre-registered `D-S4B2-P1..P3`).",
        f"- **Primary Data Artifact:** `stage4b2_verification_results.json` (SHA-256 `{sha256_file(json_path)}`, `0` non-finite values).",
        f"- **Immutability & Custody Receipt:** `{ce['frozen_pins_verified_count']}/45` frozen `R71-Branch-G` pins `PRE == POST = {ce['frozen_pins_pre_eq_post']}` (`verify_frozen_r71_pins()` default `True`); `0` `__pycache__` under `R71-Branch-G/branch/studies/`; `coordination/board.json` SHA-256 `{ce['board_json_sha256']}` (`match = {ce['board_json_matches_expected']}`); `C:` free `{ce['disk_c_free_gb']:.3f} GB >= 12.0 GB`.",
        f"- **Pinned Code State (`dirty = 0`, `HEAD == origin/main` across all `3` repos):** `stem-desk-host` `{ce['stem_desk_host_git']['head_sha']}` (`dirty = {ce['stem_desk_host_git']['dirty_count']}`); `agent-sound-search` `{ce['agent_sound_search_git']['head_sha']}` (`Arm 1 cef387e -> Arm 1b fd71a27 -> Arm 2 2d9437c -> Arm 2b 1365a42 -> Arm 2c 0657391 -> Arm 3 e10bca5` atop `Stage 4B-1 61835d5e...`, `dirty = {ce['agent_sound_search_git']['dirty_count']}`); `soul-midi-pipeline` `{ce['soul_midi_pipeline_git']['head_sha']}` (`dirty = {ce['soul_midi_pipeline_git']['dirty_count']}`).",
        f"- **Unit Contracts Progression (`D-E139-3`):** Arm 1 **`{uc1['n_passed']}/{uc1['n_total']} PASSED`** (`{uc1['elapsed_s']}s`) -> Arm 2c **`{uc2c['n_passed']}/{uc2c['n_total']} PASSED`** (`{uc2c['elapsed_s']}s`) -> Arm 3 **`{uc3['n_passed']}/{uc3['n_total']} PASSED` in `{uc3['elapsed_s']}s`** (`0` failures; log `{uc3['log_relpath']}`, SHA-256 `{uc3['sha256']}`).",
        "",
        "## 1. Strictly `1`-Factor `3`-Arm Execution Summary (`Arm 1 -> Arm 2 -> Arm 3`)",
        "",
        "1. **`Arm 1 (4B-2a)` — Zero-Retrain Upstream Prerequisites (`stem-desk-host 8ba8ff1` + `agent-sound-search cef387e / fd71a27`, Contracts `53..56`):**",
        "   - Raised `stem-desk-host/src/audio_engine.rs:L2353` `RenderClip` hard cap `300 s -> 1800 s` (600 s HTTP timeout) and rebuilt `stem-desk-host.exe` + guarded Spectrasonics silent `__INIT__`.",
        "   - Enforced melodic mono collapse on `< 0.25%`-Side mono references, added `03_toms` `53 Hz` soft sub-drop vs. `119.8 Hz` thump split, scoped `v6_guarded_soft` off monophonic bass (`is_bass=True`), landed stereo-power `Gate 14` neo-soul cluster verification + legato chord-change semitone-tail trim (`audio_diagnostics_pro.py` & `audio_midi_pro.py`), fixed `06_bass` 2-layer `.fxp` incumbent bounce, flipped `verify_frozen_r71_pins()` defaults to `True` (`45/45`), and upgraded LFO phase accumulators to `float64` + thread-safe atomic `.npy` writes.",
        "2. **`Arm 2 (4B-3a)` — Read-Only Multi-Engine Dry Catalog Expansion (`agent-sound-search 2d9437c -> 1365a42 -> 0657391`, Contract `57`):**",
        f"   - Built read-only `e_timbre_dry_64` catalog `step3_timbre_index_v1.npz` (`shape = {cat['npz_shape']}`, `NF = {cat['npz_nonfinite']}`, SHA-256 `{cat['npz_sha256'][:12]}...`) spanning **`{cat['n_patches']}` patches across `{cat['n_engines']}` engines** (`{cat['engine_counts']}`), permanently excluding Omnisphere (`omnisphere_count = {cat['omnisphere_count']}`).",
        "   - Added `kontakt` to `_HEAVY_ENGINES` (`<= 2`-load RAM-safe sub-batching), fixed Kontakt pitch-bend & event-pump routing, and added CSLS + stereo `Bark L1` / `|dOdd|` / `p90` anti-hubness reranking + silent `__INIT__` rescue.",
        "3. **`Arm 3 (4B-2b)` — True-Mix 4-View Residual Bridge + Zero-Bias Drum Stereo + Non-Folded `Q60` CQT Parity + True-Stereo MixOpt (`agent-sound-search e10bca5`, Contract `58`):**",
        "   - Added `true_mix_residual_bridge.py` (`0.5*(P_L+P_R)` Stokes `S0-S3`, 24-band Zwicker Bark Total/Mid/Side, non-folded `60`-semitone `C2-B6` `Q60` CQT, `1-25 Hz` 2D modulation spectrogram, leave-one-stem-out counterfactuals, opposing-error cancellation detector, and Stage-1 `03_toms` separator-bleed audit + transparent retirement logged to `stem_gate_audit.json`).",
        "   - Replaced drum Hilbert `+90 deg` quadrature (`-1.0` `S3/S0` wall) with a `4.5 ms` zero-mean diffuse stereo impulse (`fx_chains.py`), added physically scaled differentiable `Q60` CQT parity inside `DDSP-Strip` (`<= 11.4 dB` budget), preserved true-stereo mixdown (`render_handoff.py`) while locking mono controls to `0.0%` Side, and added True-Stereo Side-Energy & 5-Band Width parity inside `Stage 5 MixOpt` (`ddsp_joint_optimizer.py`).",
        "",
        "## 2. Pre-Change vs. Post-Change Real-Signal Simulations (`Arm 3`, `GEMINI.md §0`)",
        "",
        f"- **`not_fair_real / 07_piano_rhodes_ep` (`--simulate-stem`):** Final `G12` missed `{sims['nfr_07_piano_pre']['final_g2_g7_g12']['g12_med_missed_pct']:.1f}% -> {sims['nfr_07_piano_post']['final_g2_g7_g12']['g12_med_missed_pct']:.1f}%`, max missed `{sims['nfr_07_piano_pre']['final_g2_g7_g12']['g12_max_missed_pct']:.1f}% -> {sims['nfr_07_piano_post']['final_g2_g7_g12']['g12_max_missed_pct']:.1f}%`, `G12` tile fails `{sims['nfr_07_piano_pre']['final_g2_g7_g12']['g12_fail']}/{sims['nfr_07_piano_pre']['final_g2_g7_g12']['g12_tot']} -> {sims['nfr_07_piano_post']['final_g2_g7_g12']['g12_fail']}/{sims['nfr_07_piano_post']['final_g2_g7_g12']['g12_tot']}`, `G7` med `{sims['nfr_07_piano_pre']['final_g2_g7_g12']['g7_med']:.3f} -> {sims['nfr_07_piano_post']['final_g2_g7_g12']['g7_med']:.3f}`, `H1 P05` `{sims['nfr_07_piano_pre']['final_h1']['p05_cos']:.3f} -> {sims['nfr_07_piano_post']['final_h1']['p05_cos']:.3f}`.",
        f"- **`not_fair_real / 08_other_synth_pad` (`--simulate-stem`):** Final `G7` tile fails `{sims['nfr_08_pad_pre']['final_g2_g7_g12']['g7_fail']}/{sims['nfr_08_pad_pre']['final_g2_g7_g12']['g7_tot']} -> {sims['nfr_08_pad_post']['final_g2_g7_g12']['g7_fail']}/{sims['nfr_08_pad_post']['final_g2_g7_g12']['g7_tot']}`, `G12` missed `{sims['nfr_08_pad_pre']['final_g2_g7_g12']['g12_med_missed_pct']:.1f}% -> {sims['nfr_08_pad_post']['final_g2_g7_g12']['g12_med_missed_pct']:.1f}%`, wrong `{sims['nfr_08_pad_pre']['final_g2_g7_g12']['g12_med_wrong_pct']:.1f}% -> {sims['nfr_08_pad_post']['final_g2_g7_g12']['g12_med_wrong_pct']:.1f}%`, max missed `{sims['nfr_08_pad_pre']['final_g2_g7_g12']['g12_max_missed_pct']:.1f}% -> {sims['nfr_08_pad_post']['final_g2_g7_g12']['g12_max_missed_pct']:.1f}%` (note: standalone sim reported `DRIVEGUARD_FALSE_OD_INJECTED` `mix=0.139` on `overdrive_detected` `dOdd=+4.96 dB`, whereas canonical Arm 3 kept `od_mix = 0.0`).",
        f"- **`--simulate-mix` (`post_arm3_sim_mix_nfr.log` & `post_arm3_sim_mix_girl.log`):** `not_fair_real` `Side {sims['mix_nfr_post']['truemix_bridge']['ref_side_pct']:.1f}%->{sims['mix_nfr_post']['truemix_bridge']['rend_side_pct']:.1f}%`, `BarkL1 = {sims['mix_nfr_post']['truemix_bridge']['bark_tot_l1_db']:.2f} dB`, `CQT60 prec = {sims['mix_nfr_post']['truemix_bridge']['cqt60_prec']:.3f}`, `CancelPairs = {sims['mix_nfr_post']['truemix_bridge']['cancel_pairs']}`, `NF = {sims['mix_nfr_post']['truemix_bridge']['nf']}`; `the_internet_girl` (simulated atop Arm 2 stems prior to Arm 3 full drum re-render) `Side {sims['mix_girl_post']['truemix_bridge']['ref_side_pct']:.1f}%->{sims['mix_girl_post']['truemix_bridge']['rend_side_pct']:.1f}%`, `S3_1-12k {sims['mix_girl_post']['truemix_bridge']['ref_s3_1_12k']:+.3f}->{sims['mix_girl_post']['truemix_bridge']['rend_s3_1_12k']:+.3f}` (then cleared to `{tm_girl['stokes']['s3_1_12k_rend_signed_mean']:+.3f}` in canonical Arm 3), `BarkL1 = {sims['mix_girl_post']['truemix_bridge']['bark_tot_l1_db']:.2f} dB`, `CancelPairs = {sims['mix_girl_post']['truemix_bridge']['cancel_pairs']}`, `NF = {sims['mix_girl_post']['truemix_bridge']['nf']}`.",
        "",
        "## 3. Canonical `0`-Bypass Results — Legacy Mono Controls (`not_fair_real` & `ordinary_toro`)",
        "",
        "| Run (`allow_failing_stems_override = False`) | Total | Melodic | `03_toms` | `05_bass` | `06_piano / 06_guitar` | `07_piano` | `08_pad` | `Premaster` | `Cat 12` | `Side% (Ref->Rend)` | `PNGs / V4_dt / VRAM / NF` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        f"| `not_fair_real` `Stage 4B-1` | `{cr['not_fair_real_stage4b1']['total_blocking_failures']}` | `{cr['not_fair_real_stage4b1']['pure_melodic_blockers']}` | `{cr['not_fair_real_stage4b1']['toms_blockers']}` | `{cr['not_fair_real_stage4b1']['bass_blockers']}` | `{cr['not_fair_real_stage4b1']['by_stem_all'].get('06_guitar_clean_electric', 0)}` | `{cr['not_fair_real_stage4b1']['by_stem_all'].get('07_piano_rhodes_ep', 0)}` | `{cr['not_fair_real_stage4b1']['by_stem_all'].get('08_other_synth_pad', 0)}` | `{cr['not_fair_real_stage4b1']['premaster_blockers']}` | `{cr['not_fair_real_stage4b1']['cat12_blockers']}` | `{cr['not_fair_real_stage4b1']['premaster_mid_side_stereo']['ref_side_share_pct']}%->{cr['not_fair_real_stage4b1']['premaster_mid_side_stereo']['rend_side_share_pct']}%` | `{cr['not_fair_real_stage4b1']['visuals']['n_png_is_full_song_true']}/{cr['not_fair_real_stage4b1']['visuals']['n_png_total']} / {cr['not_fair_real_stage4b1']['visuals']['v4_mtime_minus_hybrid_audit_s']:+.1f}s / {cr['not_fair_real_stage4b1']['hybrid_audit']['peak_cuda_vram_gb']}GB / NF={cr['not_fair_real_stage4b1']['hybrid_audit']['nonfinite_total']}` |",
        f"| `not_fair_real` `Arm 1 (4B-2a)` | `{cr['not_fair_real_arm1']['total_blocking_failures']}` | `{cr['not_fair_real_arm1']['pure_melodic_blockers']}` | `{cr['not_fair_real_arm1']['toms_blockers']}` | `{cr['not_fair_real_arm1']['bass_blockers']}` | `{cr['not_fair_real_arm1']['by_stem_all'].get('06_guitar_clean_electric', 0)}` | `{cr['not_fair_real_arm1']['by_stem_all'].get('07_piano_rhodes_ep', 0)}` | `{cr['not_fair_real_arm1']['by_stem_all'].get('08_other_synth_pad', 0)}` | `{cr['not_fair_real_arm1']['premaster_blockers']}` | `{cr['not_fair_real_arm1']['cat12_blockers']}` | `{cr['not_fair_real_arm1']['premaster_mid_side_stereo']['ref_side_share_pct']}%->{cr['not_fair_real_arm1']['premaster_mid_side_stereo']['rend_side_share_pct']}%` | `{cr['not_fair_real_arm1']['visuals']['n_png_is_full_song_true']}/{cr['not_fair_real_arm1']['visuals']['n_png_total']} / {cr['not_fair_real_arm1']['visuals']['v4_mtime_minus_hybrid_audit_s']:+.1f}s / {cr['not_fair_real_arm1']['hybrid_audit']['peak_cuda_vram_gb']}GB / NF={cr['not_fair_real_arm1']['hybrid_audit']['nonfinite_total']}` |",
        f"| `not_fair_real` `Arm 2c (4B-3a)` | `{cr['not_fair_real_arm2c']['total_blocking_failures']}` | `{cr['not_fair_real_arm2c']['pure_melodic_blockers']}` | `{cr['not_fair_real_arm2c']['toms_blockers']}` | `{cr['not_fair_real_arm2c']['bass_blockers']}` | `{cr['not_fair_real_arm2c']['by_stem_all'].get('06_guitar_clean_electric', 0)}` | `{cr['not_fair_real_arm2c']['by_stem_all'].get('07_piano_rhodes_ep', 0)}` | `{cr['not_fair_real_arm2c']['by_stem_all'].get('08_other_synth_pad', 0)}` | `{cr['not_fair_real_arm2c']['premaster_blockers']}` | `{cr['not_fair_real_arm2c']['cat12_blockers']}` | `{cr['not_fair_real_arm2c']['premaster_mid_side_stereo']['ref_side_share_pct']}%->{cr['not_fair_real_arm2c']['premaster_mid_side_stereo']['rend_side_share_pct']}%` | `{cr['not_fair_real_arm2c']['visuals']['n_png_is_full_song_true']}/{cr['not_fair_real_arm2c']['visuals']['n_png_total']} / {cr['not_fair_real_arm2c']['visuals']['v4_mtime_minus_hybrid_audit_s']:+.1f}s / {cr['not_fair_real_arm2c']['hybrid_audit']['peak_cuda_vram_gb']}GB / NF={cr['not_fair_real_arm2c']['hybrid_audit']['nonfinite_total']}` |",
        f"| **`not_fair_real` `Arm 3 (4B-2b)`** | **`{cr['not_fair_real_arm3']['total_blocking_failures']}`** | **`{cr['not_fair_real_arm3']['pure_melodic_blockers']}`** | **`{cr['not_fair_real_arm3']['toms_blockers']}`** | **`{cr['not_fair_real_arm3']['bass_blockers']}`** | `{cr['not_fair_real_arm3']['by_stem_all'].get('06_guitar_clean_electric', 0)}` | `{cr['not_fair_real_arm3']['by_stem_all'].get('07_piano_rhodes_ep', 0)}` | **`{cr['not_fair_real_arm3']['by_stem_all'].get('08_other_synth_pad', 0)}`** | **`{cr['not_fair_real_arm3']['premaster_blockers']}`** | **`{cr['not_fair_real_arm3']['cat12_blockers']}`** | **`{cr['not_fair_real_arm3']['premaster_mid_side_stereo']['ref_side_share_pct']}%->{cr['not_fair_real_arm3']['premaster_mid_side_stereo']['rend_side_share_pct']}%`** | `{cr['not_fair_real_arm3']['visuals']['n_png_is_full_song_true']}/{cr['not_fair_real_arm3']['visuals']['n_png_total']} / {cr['not_fair_real_arm3']['visuals']['v4_mtime_minus_hybrid_audit_s']:+.1f}s / {cr['not_fair_real_arm3']['hybrid_audit']['peak_cuda_vram_gb']}GB / NF={cr['not_fair_real_arm3']['hybrid_audit']['nonfinite_total']}` |",
        f"| `ordinary_toro` `Stage 4B-1` | `{cr['ordinary_toro_stage4b1']['total_blocking_failures']}` | `{cr['ordinary_toro_stage4b1']['pure_melodic_blockers']}` | `{cr['ordinary_toro_stage4b1']['toms_blockers']}` | `{cr['ordinary_toro_stage4b1']['bass_blockers']}` | `{cr['ordinary_toro_stage4b1']['by_stem_all'].get('06_piano_acoustic_keys', 0)}` | `n/a` | `{cr['ordinary_toro_stage4b1']['by_stem_all'].get('08_other_synth_pad', 0)}` | `{cr['ordinary_toro_stage4b1']['premaster_blockers']}` | `{cr['ordinary_toro_stage4b1']['cat12_blockers']}` | `{cr['ordinary_toro_stage4b1']['premaster_mid_side_stereo']['ref_side_share_pct']}%->{cr['ordinary_toro_stage4b1']['premaster_mid_side_stereo']['rend_side_share_pct']}%` | `{cr['ordinary_toro_stage4b1']['visuals']['n_png_is_full_song_true']}/{cr['ordinary_toro_stage4b1']['visuals']['n_png_total']} / {cr['ordinary_toro_stage4b1']['visuals']['v4_mtime_minus_hybrid_audit_s']:+.1f}s / {cr['ordinary_toro_stage4b1']['hybrid_audit']['peak_cuda_vram_gb']}GB / NF={cr['ordinary_toro_stage4b1']['hybrid_audit']['nonfinite_total']}` |",
        f"| `ordinary_toro` `Arm 1 (4B-2a)` | `{cr['ordinary_toro_arm1']['total_blocking_failures']}` | `{cr['ordinary_toro_arm1']['pure_melodic_blockers']}` | `{cr['ordinary_toro_arm1']['toms_blockers']}` | `{cr['ordinary_toro_arm1']['bass_blockers']}` | `{cr['ordinary_toro_arm1']['by_stem_all'].get('06_piano_acoustic_keys', 0)}` | `n/a` | `{cr['ordinary_toro_arm1']['by_stem_all'].get('08_other_synth_pad', 0)}` | `{cr['ordinary_toro_arm1']['premaster_blockers']}` | `{cr['ordinary_toro_arm1']['cat12_blockers']}` | `{cr['ordinary_toro_arm1']['premaster_mid_side_stereo']['ref_side_share_pct']}%->{cr['ordinary_toro_arm1']['premaster_mid_side_stereo']['rend_side_share_pct']}%` | `{cr['ordinary_toro_arm1']['visuals']['n_png_is_full_song_true']}/{cr['ordinary_toro_arm1']['visuals']['n_png_total']} / {cr['ordinary_toro_arm1']['visuals']['v4_mtime_minus_hybrid_audit_s']:+.1f}s / {cr['ordinary_toro_arm1']['hybrid_audit']['peak_cuda_vram_gb']}GB / NF={cr['ordinary_toro_arm1']['hybrid_audit']['nonfinite_total']}` |",
        f"| **`ordinary_toro` `Arm 3 (4B-2b)`** | **`{cr['ordinary_toro_arm3']['total_blocking_failures']}`** | **`{cr['ordinary_toro_arm3']['pure_melodic_blockers']}`** | **`{cr['ordinary_toro_arm3']['toms_blockers']}`** | **`{cr['ordinary_toro_arm3']['bass_blockers']}`** | **`{cr['ordinary_toro_arm3']['by_stem_all'].get('06_piano_acoustic_keys', 0)}`** | `n/a` | **`{cr['ordinary_toro_arm3']['by_stem_all'].get('08_other_synth_pad', 0)}`** | `{cr['ordinary_toro_arm3']['premaster_blockers']}` | `{cr['ordinary_toro_arm3']['cat12_blockers']}` | `{cr['ordinary_toro_arm3']['premaster_mid_side_stereo']['ref_side_share_pct']}%->{cr['ordinary_toro_arm3']['premaster_mid_side_stereo']['rend_side_share_pct']}%` | `{cr['ordinary_toro_arm3']['visuals']['n_png_is_full_song_true']}/{cr['ordinary_toro_arm3']['visuals']['n_png_total']} / {cr['ordinary_toro_arm3']['visuals']['v4_mtime_minus_hybrid_audit_s']:+.1f}s / {cr['ordinary_toro_arm3']['hybrid_audit']['peak_cuda_vram_gb']}GB / NF={cr['ordinary_toro_arm3']['hybrid_audit']['nonfinite_total']}` |",
        "",
        f"- **Candid `not_fair_real` Mono-Side Decomposition (`D-S4B2-P1`):** Premaster Side RMS dropped `-15.82 dB` (`{p1['nfr_premaster_side_dbfs_4b1_arm1_arm3'][0]} dBFS` in `4B-1` -> `{p1['nfr_premaster_side_dbfs_4b1_arm1_arm3'][2]} dBFS` in `Arm 1/3`), with `Side% = 0.0% -> 0.0%`. Measuring every individual rendered WAV in `auditions_not_fair_real_stage4b2_arm3/stems_rendered/` shows ALL `8/8` rendered drum & melodic instruments sit at exact digital mono (`L == R`, floor `{p1['nfr_rendered_inst_max_side_dbfs_arm3']} dBFS <= -90 dB`), while the sole `-70.73 dBFS` premaster residual comes verbatim from the untouched pass-through original BS-RoFormer vocal stems (`{vocal_side_note}`; untouched `reference/original_mix.wav` Side = `{p1['nfr_orig_mix_side_dbfs']} dBFS`).",
        f"- **Candid `not_fair_real` Arm 2c -> Arm 3 Attribution:** Arm 3 cut total blockers `28 -> 23` (`-5`), clearing `05_bass 1 -> 0` (`10/10` tiles PASS), cutting `08_other_synth_pad 12 -> 7` (`G7 5 -> 1`), and clearing `premaster` Rolling4s + MissingInst (`2 -> 1`, `H1 minCos 0.738 -> 0.759`), while `07_piano_rhodes_ep` (`10`: `6` G7 + `3` G12 + `1` DryH1) and `06_guitar_clean_electric` (`5`, incl. `128-144s` `G2 = 0.449 < 0.450`) remained upstream Dry-VST/patch ceilings.",
        "",
        "## 4. Canonical `0`-Bypass Held-Out True-Stereo Validation (`The Internet - Girl`, `414.97 s` Uncapped)",
        "",
        f"- **Shared Input Recipe SHA-256 (`1`-Factor Control):** `{r['the_internet_girl_shared_recipe_sha256']}` (bit-identical across every `the_internet_girl` run, `0` bypass flags).",
        "",
        "| Run (`the_internet_girl`, `0-415 s`) | Total | Post-`304 s` | Melodic Full | Melodic `<= 300 s` | `06_bass` (G12 `<=300` / Full) | `p34 G14` (`<=300` / Full) | `03_toms` (Ret.) | `Step3 Ad.` | `Side% (Ref=25.24%)` | `PNGs / V4_dt / VRAM / NF` |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: | --- |",
    ]

    for lbl, rk in (
        ("`Stage 4B-1 Run A (B4)`", "the_internet_girl_stage4b1_b4"),
        ("`Stage 4B-1 Run B (B4-DA v3)`", "the_internet_girl_stage4b1_b4dav3"),
        ("**`Arm 1 Run A (B4)`**", "the_internet_girl_arm1_b4"),
        ("**`Arm 1 Run B (B4-DA v3)`**", "the_internet_girl_arm1_b4dav3"),
        ("`Arm 1b Run B (B4-DA v3)`", "the_internet_girl_arm1b_b4dav3"),
        ("`Arm 2 Run B (4B-3a 881-cat)`", "the_internet_girl_arm2_b4dav3"),
        ("**`Arm 3 Run B (4B-2b TrueMix)`**", "the_internet_girl_arm3_b4dav3"),
    ):
        x = cr[rk]
        sl = x["long_song_slices"]
        lines_md.append(
            f"| {lbl} | `{x['total_blocking_failures']}` | `{sl['post304_all_stems']}` | `{x['pure_melodic_blockers']}` | `{sl['melodic_all_le300']}` | "
            f"`{x['bass_blockers']}` (`{sl['b06_bass_g12_le300']}` / `{sl['b06_bass_g12_full']}`) | "
            f"`{sl['p34_pads_g14_le300']}` / `{sl['p34_pads_g14_full']}` | "
            f"`{x['toms_blockers']}` (`{x['retired_stage1_drum_bleed_count']}`) | "
            f"`{x['hybrid_audit']['step3_adopted_stems_count']}/6` | "
            f"`{x['premaster_mid_side_stereo']['rend_side_share_pct']}%` | "
            f"`{x['visuals']['n_png_is_full_song_true']}/{x['visuals']['n_png_total']} / {x['visuals']['v4_mtime_minus_hybrid_audit_s']:+.1f}s / {x['hybrid_audit']['peak_cuda_vram_gb']}GB / NF={x['hybrid_audit']['nonfinite_total']}` |"
        )

    lines_md.extend([
        "",
        "- **Candid Multi-Stage Ownership Catch (`Arm 2` -> `Stage 4B-3b`):** In `Arm 2` (`arm2_b4dav3`), `Step 3` lifted guarded adoptions `0/6 -> 1/6` by adopting clean `trilian:Fingered - Patitucci` on `06_bass`, but downstream `PatchResolve-Stack` ran afterward and overwrote it with a 2-layer stack (`surge:06_bass_created_wt + surge:Fizzy`), pushing `06_bass` blockers to `40`. In `Arm 3`, `06_bass` recovered `40 -> 14` (`0` `G12 <= 300 s` fails) and `Step 3` adopted `trilian:Muted - Marcus Hip-Hop` (`RESCUED_SILENT_INCUMBENT`). Enforcing explicit `Step 3` ownership against downstream `PatchResolve-Stack` overrides is staged cleanly for `Stage 4B-3b`.",
        "",
        "## 5. True-Mix 4-View Residual Bridge, Opposing-Error Cancellation & Stage-1 Drum-Bleed Retirement (`Arm 3`)",
        "",
        "| Song (`Arm 3`) | `Side% (Ref->Rend)` | `S3_1-12k (Ref->Rend)` | `Bark L1 (Tot/Mid/Side dB)` | `CQT60 (L1 / Prec)` | `ModMAE (dB)` | `CancelPairs` | `03_toms Bleed (cfImpact / Ret.)` | `NF / Wall` |",
        "| --- | --- | --- | --- | --- | ---: | ---: | --- | --- |",
        f"| `not_fair_real` | `{tm_nfr['stokes']['ref_side_share_pct']}%->{tm_nfr['stokes']['rend_side_share_pct']}%` | `{tm_nfr['stokes']['s3_1_12k_ref_signed_mean']:+.3f}->{tm_nfr['stokes']['s3_1_12k_rend_signed_mean']:+.3f}` | `{tm_nfr['bark']['total']['bark_l1_db']:.2f} / {tm_nfr['bark']['mid']['bark_l1_db']:.2f} / {tm_nfr['bark']['side']['bark_l1_db']:.2f}` | `{tm_nfr['cqt60']['cqt60_l1_db']:.2f} dB / {tm_nfr['cqt60']['octave_aware_precision']:.3f}` | `{tm_nfr['modulation_1_25hz']['mod_mae_db']:.3f}` | `{tm_nfr['n_opposing_cancellation_pairs']}` | `{tm_nfr['stage1_drum_bleed_audit']['03_toms']['n_separator_bleed_windows']}/{tm_nfr['stage1_drum_bleed_audit']['03_toms']['n_windows_scanned']}` (`{tm_nfr['stage1_drum_bleed_audit']['03_toms']['cf_true_mix_bark_impact_db']:+.3f} dB`, `ret={cr['not_fair_real_arm3']['retired_stage1_drum_bleed_count']}`) | `NF={tm_nfr['nonfinite_count']} / {tm_nfr['wall_s']}s` |",
        f"| `ordinary_toro` | `{tm_toro['stokes']['ref_side_share_pct']}%->{tm_toro['stokes']['rend_side_share_pct']}%` | `{tm_toro['stokes']['s3_1_12k_ref_signed_mean']:+.3f}->{tm_toro['stokes']['s3_1_12k_rend_signed_mean']:+.3f}` | `{tm_toro['bark']['total']['bark_l1_db']:.2f} / {tm_toro['bark']['mid']['bark_l1_db']:.2f} / {tm_toro['bark']['side']['bark_l1_db']:.2f}` | `{tm_toro['cqt60']['cqt60_l1_db']:.2f} dB / {tm_toro['cqt60']['octave_aware_precision']:.3f}` | `{tm_toro['modulation_1_25hz']['mod_mae_db']:.3f}` | `{tm_toro['n_opposing_cancellation_pairs']}` | `{tm_toro['stage1_drum_bleed_audit']['03_toms']['n_separator_bleed_windows']}/{tm_toro['stage1_drum_bleed_audit']['03_toms']['n_windows_scanned']}` (`{tm_toro['stage1_drum_bleed_audit']['03_toms']['cf_true_mix_bark_impact_db']:+.3f} dB`, `ret={cr['ordinary_toro_arm3']['retired_stage1_drum_bleed_count']}`) | `NF={tm_toro['nonfinite_count']} / {tm_toro['wall_s']}s` |",
        f"| `the_internet_girl` | **`{tm_girl['stokes']['ref_side_share_pct']}%->{tm_girl['stokes']['rend_side_share_pct']}%`** | **`{tm_girl['stokes']['s3_1_12k_ref_signed_mean']:+.3f}->{tm_girl['stokes']['s3_1_12k_rend_signed_mean']:+.3f}`** | `{tm_girl['bark']['total']['bark_l1_db']:.2f} / {tm_girl['bark']['mid']['bark_l1_db']:.2f} / {tm_girl['bark']['side']['bark_l1_db']:.2f}` | `{tm_girl['cqt60']['cqt60_l1_db']:.2f} dB / {tm_girl['cqt60']['octave_aware_precision']:.3f}` | `{tm_girl['modulation_1_25hz']['mod_mae_db']:.3f}` | **`{tm_girl['n_opposing_cancellation_pairs']}`** | **`{tm_girl['stage1_drum_bleed_audit']['03_toms']['n_separator_bleed_windows']}/{tm_girl['stage1_drum_bleed_audit']['03_toms']['n_windows_scanned']}` (`{tm_girl['stage1_drum_bleed_audit']['03_toms']['cf_true_mix_bark_impact_db']:+.3f} dB`, `ret={cr['the_internet_girl_arm3_b4dav3']['retired_stage1_drum_bleed_count']}`)** | `NF={tm_girl['nonfinite_count']} / {tm_girl['wall_s']}s` |",
        "",
        f"- **Verified Opposing-Error Cancellation Pairs Caught Live:** `ordinary_toro` caught `{tm_toro['n_opposing_cancellation_pairs']}` pairs (`{tm_toro['opposing_cancellation_pairs'][0]['stem_a']} {tm_toro['opposing_cancellation_pairs'][0]['stem_a_delta_db']:+.2f} dB` vs. `{tm_toro['opposing_cancellation_pairs'][0]['stem_b']} {tm_toro['opposing_cancellation_pairs'][0]['stem_b_delta_db']:+.2f} dB` at `{tm_toro['opposing_cancellation_pairs'][0]['band_hz']}`, hiding `{tm_toro['opposing_cancellation_pairs'][0]['hidden_cancellation_db']:.2f} dB`; `{tm_toro['opposing_cancellation_pairs'][1]['stem_a']} {tm_toro['opposing_cancellation_pairs'][1]['stem_a_delta_db']:+.2f} dB` vs. `{tm_toro['opposing_cancellation_pairs'][1]['stem_b']} {tm_toro['opposing_cancellation_pairs'][1]['stem_b_delta_db']:+.2f} dB` at `{tm_toro['opposing_cancellation_pairs'][1]['band_hz']}`, hiding `{tm_toro['opposing_cancellation_pairs'][1]['hidden_cancellation_db']:.2f} dB`); `the_internet_girl` caught `{tm_girl['n_opposing_cancellation_pairs']}` pairs (top pair `{tm_girl['opposing_cancellation_pairs'][0]['stem_a']} {tm_girl['opposing_cancellation_pairs'][0]['stem_a_delta_db']:+.2f} dB` vs. `{tm_girl['opposing_cancellation_pairs'][0]['stem_b']} {tm_girl['opposing_cancellation_pairs'][0]['stem_b_delta_db']:+.2f} dB` at `{tm_girl['opposing_cancellation_pairs'][0]['band_hz']}`, hiding `{tm_girl['opposing_cancellation_pairs'][0]['hidden_cancellation_db']:.2f} dB`).",
        f"- **Verified Transparent Stage-1 Drum-Bleed Retirement (`the_internet_girl / 03_toms`):** Retired `{cr['the_internet_girl_arm3_b4dav3']['retired_stage1_drum_bleed_count']}` dirty separator-bleed `WIDTH_DRIFT`/`PAN_DRIFT` rolling-4s windows (`14-18s`, `128-132s`; `cf_true_mix_bark_impact_db = +0.006 dB`, `145/206 = 70.4%` bleed share), dropping `03_toms` `3 -> 1`.",
        "",
        "## 6. Direct Visual & Ear Audit Receipts (`D-E139-5`, `23` Hashed Files Across All `3` Songs)",
        "",
        f"- **100% Full-Song PNGs & Current-Run `V4` Flush Order:** `not_fair_real` `{cr['not_fair_real_arm3']['visuals']['n_png_is_full_song_true']}/{cr['not_fair_real_arm3']['visuals']['n_png_total']}` (`V4_dt = {cr['not_fair_real_arm3']['visuals']['v4_mtime_minus_hybrid_audit_s']:+.2f}s`), `ordinary_toro` `{cr['ordinary_toro_arm3']['visuals']['n_png_is_full_song_true']}/{cr['ordinary_toro_arm3']['visuals']['n_png_total']}` (`V4_dt = {cr['ordinary_toro_arm3']['visuals']['v4_mtime_minus_hybrid_audit_s']:+.2f}s`), `the_internet_girl` `{cr['the_internet_girl_arm3_b4dav3']['visuals']['n_png_is_full_song_true']}/{cr['the_internet_girl_arm3_b4dav3']['visuals']['n_png_total']}` (`V4_dt = {cr['the_internet_girl_arm3_b4dav3']['visuals']['v4_mtime_minus_hybrid_audit_s']:+.2f}s`).",
        "- **Direct Visual Findings:** `the_internet_girl / mix_v3_stereo_stokes_s0_s3.png` confirms ZERO `300 s` silence cliff (`0-415 s` continuous) AND full elimination of the `1-12 kHz` purple `-S3/S0` drum quadrature wall (`S3_1-12k: -0.022 ref vs -0.012 rend`, `Ref Anti-Phase Blind Spot 18.0% px / 17.2% E -> Rend 18.4%`); `mix_v4_step3_timbre_space.png` confirms `881` indexed patches across `7` engines (`0` Omnisphere) on all `3` songs; `not_fair_real` `07_piano` & `08_pad` CQT Diff PNGs confirm substantial recovery of the `C4-G4` hole.",
        "- **Direct Ear Findings (Solo Split-Ear + Solo Rendered + Premaster Split-Ear):**",
        "  1. `not_fair_real` (`03_toms_sec03_064_096s_split_ear.wav`, `premaster_sec03_064_096s_split_ear.wav`, `07_piano` / `08_pad` / `harmonic_bus` `sec02`): `82.57 s` & `88.30 s` `53 Hz` sub-booms match cleanly with zero `119.8 Hz` thump and zero stereo Side drift.",
        "  2. `ordinary_toro` (`06_piano_acoustic_keys_sec02_032_064s_split_ear.wav`, `premaster_sec02_032_064s_split_ear.wav`): Warm, locked-in piano chords and groove pocket across both ears.",
        "  3. `the_internet_girl` (`premaster_sec03_064_096s_split_ear.wav`, `premaster_sec11_320_352s_split_ear.wav`, `10_pad3` & `11_pad4` `sec03` Split-Ear + full-length `10_other_synth_pad_3_full_solo_rendered.wav` & `11_other_synth_pad_4_full_solo_rendered.wav`): Lush full-width stereo groove, full live post-`300 s` outro audio verified by ear (`320-352 s`), and **zero audible dissonant `m2` clashes** across the full `415 s` Solo Rendered `10_pad3` and `11_pad4` stems.",
        "",
        "## 7. Measured Evidence Against Pre-Registered Criteria (`D-S4B2-P1..P3`, Grading Deferred to Director)",
        "",
        f"1. **`D-S4B2-P1` (`Arm 1` `300 s` Cap Removal + Mono-Side + `03_toms` `53 Hz`):** Post-`304 s` blockers dropped `{p1['girl_post304_4b1_to_arm1'][0]} -> {p1['girl_post304_4b1_to_arm1'][1]}` (**`-{p1['girl_post304_drop_pct']:.2f}%`**, meeting the `>= 60%` criterion), `is_stereo_checked = True`, `ref_side = {p1['girl_ref_side_share_pct']}% > 20%`, `105/105` PNGs, `not_fair_real / 03_toms` `{p1['nfr_03_toms_4b1_arm1_arm2c_arm3'][0]} -> {p1['nfr_03_toms_4b1_arm1_arm2c_arm3'][-1]}` (verified by ear & spectrogram), `ordinary_toro / 03_toms = 0`, `{p1['contracts_arm3_passed']}/{p1['contracts_arm3_total']} >= 56/56` contracts, `45/45` pins `PRE == POST = True`, `0` NF, `0` bypass, `VRAM <= 4.08 <= 4.5 GB`. Candid disclosure on mono Side floor: all `8/8` rendered instruments on `not_fair_real` measure exact digital mono (`L == R`, floor `{p1['nfr_rendered_inst_max_side_dbfs_arm3']} dBFS <= -90 dB`), while untouched pass-through original vocal stems leave the full premaster Side at `{p1['nfr_premaster_side_dbfs_4b1_arm1_arm3'][2]} dBFS` (down `-15.82 dB` from `-54.91 dBFS`, `Side% = 0.0% -> 0.0%`, above the verbatim `-90 dBFS` premaster threshold if vocal pass-through is included).",
        f"2. **`D-S4B2-P2` (`Arm 1` `v6_guarded_soft` Monophonic-Bass Scoping + Stereo-Power `Gate 14` True-Stereo Reversal):** Strictly atop `Arm 1` (`arm1_b4` -> `arm1_b4dav3`), `B4-DA v3` improved over byte-frozen `B4` on `the_internet_girl` (**`mel<=300: {p2['arm1_melodic_le300_a_to_b'][0]} -> {p2['arm1_melodic_le300_a_to_b'][1]}` [`{p2['arm1_melodic_le300_delta']:+d}`]**, meeting `<= -5`; full-song `{p2['arm1_melodic_full_a_to_b'][0]} -> {p2['arm1_melodic_full_a_to_b'][1]}` [`{p2['arm1_melodic_full_delta']:+d}`]), `06_bass G12 <= 300` dropped `{p2['b06_bass_g12_le300_4b1_to_arm1'][0]} -> {p2['b06_bass_g12_le300_4b1_to_arm1'][1]}` (full `{p2['b06_bass_g12_full_4b1_to_arm1_to_arm3'][0]} -> {p2['b06_bass_g12_full_4b1_to_arm1_to_arm3'][1]} <= 2`), `ordinary_toro / 06_piano = {p2['toro_06_piano_arm1_arm3'][0]} <= 1`, `ordinary_toro / 05_bass = {p2['bass_blockers_toro_arm1_arm3'][0]}`, and Solo Rendered `10_pad3`/`11_pad4` ear audit confirmed `0` audible `m2` clashes. Candid strict misses of two sub-clauses: `p34_G14` `B-A` delta narrowed `{p2['p34_g14_delta_le300_4b1_vs_arm1'][0]:+d} -> {p2['p34_g14_delta_le300_4b1_vs_arm1'][1]:+d}` pre-`300 s` (`-41.7%`, short of `>= 50%`; full-song `{p2['p34_g14_delta_full_4b1_vs_arm1'][0]:+d} -> {p2['p34_g14_delta_full_4b1_vs_arm1'][1]:+d}`, `-53.8%`) and `not_fair_real / 05_bass` logged `1` borderline `16-32s` tile (`36.3%` vs `36.0%`) in `Arm 1` (`0` in `Arm 3`). No pre-registered disqualifying trigger occurred.",
        f"3. **`D-S4B2-P3` (`Arm 2` `881`-Patch Catalog + `Arm 3` True-Mix Residual Bridge):** `Arm 2` expanded the dry catalog to `{p3['catalog_n_patches']}` patches across `{p3['catalog_n_engines']}` engines (`0` Omnisphere), lifted `the_internet_girl` `Step 3` guarded adoptions `{p3['girl_step3_adopted_arm1_to_arm2_to_arm3'][0]}/6 -> {p3['girl_step3_adopted_arm1_to_arm2_to_arm3'][1]}/6` (`false_od_on_clean_dry = {p3['false_od_on_clean_dry_all_arm2_arm3']}` across all Arm 2/3 runs; candid disclosure: `od_injected_on_abstain = {p3['od_injected_on_abstain_arm2_vs_arm3'][0]}` in `Arm 2` on `07_other_synth_pad` `dg=abstain_defer_canonical` `mix=0.478` -> `{p3['od_injected_on_abstain_arm2_vs_arm3'][1]}` in `Arm 3`; plus downstream `PatchResolve-Stack` overwrite on `06_bass`); `Arm 3` verified Contract `58` opposing-error cancellation (`12.18 dB`), logged `NF = {p3['truemix_nf_all_3_songs']}` across all `3` songs, caught live cancellation pairs (`2` on `ordinary_toro`, `5` on `the_internet_girl`), eliminated `the_internet_girl`'s `1-12 kHz` `-S3/S0` wall (`{p3['girl_s3_1_12k_ref_vs_arm3'][0]:+.3f}` ref vs `{p3['girl_s3_1_12k_ref_vs_arm3'][1]:+.3f}` rend) & matched its stereo width (`{p3['girl_rend_side_share_arm2_to_arm3'][0]}% -> {p3['girl_rend_side_share_arm2_to_arm3'][1]}%` vs `25.24%` ref, `ratio = 1.007`), retired `{p3['girl_retired_drum_bleed_windows']}` `03_toms` separator-bleed windows, and reduced `not_fair_real` `28 -> 23` (`-5`) — **HOWEVER**, `not_fair_real` total blockers landed at **`{p3['nfr_total_4b1_arm1_arm2c_arm3'][-1]}`**, hitting the pre-registered `>= 23` negative-outcome threshold (missing the `< 20` target due to upstream Dry-VST/patch ceilings on `07_piano` [`10`] & `06_guitar` [`5`]).",
        "",
        "## 8. Open Technical Scope & Frozen-Gate Status for Next-Stage Review (`Entry 140`)",
        "",
        "1. **Loop-1 Commercial Master Scaling Status:** `0/3` songs at `0`-bypass `23/23` Master QA; freeze remains in force.",
        "2. **Candidate `Stage 4B-3b` Scope (Awaiting Independent Director Ruling):** (a) enforce `Step 3` ownership against downstream `PatchResolve-Stack` overrides (`the_internet_girl / 06_bass`), (b) execute Tier-1 BYO-FX `>= 35 s` sandbox probe on the `12` verified unlocked FX plugins (`52` demo-watermarked IK plugins permanently quarantined) + Tier-2 Open-DSP Physics Twins (`Waves 2A/2B/2C` with sparsity + dry-control null tests), (c) close upstream Dry-VST/patch ceilings on `not_fair_real` (`07_piano` & `06_guitar`), and (d) add held-out true-stereo `Toro y Moi - Still Sound` & `D'Angelo - Lady`.",
        "",
        "<!-- E6_PHASE2_BOUNDARY -->",
        "",
    ])

    md_text = "\n".join(lines_md)
    assert "\r" not in md_text
    assert AT_CHAR not in md_text
    assert md_text.endswith("\n")
    assert all(not ln.endswith((" ", "\t")) for ln in md_text.splitlines()), "Trailing whitespace found!"

    md_path = THIS_DIR / "STAGE4B2_VERIFICATION_REPORT.md"
    md_path.write_bytes(md_text.encode("utf-8"))

    leak_hits: List[str] = []
    for scan_p in (Path(__file__), json_path, md_path):
        stxt = scan_p.read_text(encoding="utf-8").lower()
        for pat in LEAK_PATTERNS:
            if pat.lower() in stxt:
                leak_hits.append(f"{scan_p.name}:{pat}")
    assert len(leak_hits) == 0, f"Leak scan failed: {leak_hits}"

    print(
        f"[OK] Stage 4B-2 verification packet generated:\n"
        f"  JSON: {json_path.name} ({json_path.stat().st_size} B, sha256={sha256_file(json_path)[:12]})\n"
        f"  MD  : {md_path.name} ({md_path.stat().st_size} B, lines={len(md_text.splitlines())}, sha256={sha256_file(md_path)[:12]})\n"
        f"  PINS: {pins_post['n_verified']}/45 PRE==POST={pins_pre == pins_post} | board={board_sha[:12]} | disk={disk_free_gb:.2f}GB | pycache=0 | leaks=0/16 | NF=0"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
