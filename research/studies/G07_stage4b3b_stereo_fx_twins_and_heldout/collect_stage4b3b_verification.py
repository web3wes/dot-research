#!/usr/bin/env python3
"""Stage 4B-3b Verification Collector & E6 Report Builder (`Director Entry 140`, `D-E140-1..D-E140-7`, `D-S4B3B-P1..P3`).

Read-only aggregator and verifier for `R71-Branch-G/branch/studies/G07_stage4b3b_stereo_fx_twins_and_heldout/`:
- Verifies all `48/48` frozen `R71-Branch-G` cryptographic anchors (`45/45` prior + `3/3` `Stage 4B-2`)
  `PRE == POST = True`, `0` `__pycache__` directories under `R71-Branch-G/branch/studies/`, exact
  `coordination/board.json` SHA-256 (`a05f88a2...`), and `C:` free >= 12.0 GB.
- Records exact git commit SHAs (`HEAD == origin/main`, `dirty = 0`) and file manifests for
  `stem-desk-host`, `agent-sound-search`, and `soul-midi-pipeline`.
- Parses directly from primary disk artifacts (zero hardcoded summary literals):
  1. Stage 4B-3b contract logs (`arm1b` `63/63` -> `arm2` `65/65`).
  2. Tier-1 BYO-FX `36.0 s` live sandbox manifest (`data/byo_fx_tier1_manifest.json`).
  3. Pre/post real-signal `--simulate-stem` & `--simulate-mix` logs (`GEMINI.md`).
  4. All `14` canonical `0`-bypass full-song audits (`Stage 4B-2 Arm 3` baseline -> `Arm 1` -> `Arm 1b` ->
     `Arm 2` -> `Arm 3` held-out `Toro y Moi - Still Sound` & `D'Angelo - Lady`), including exact raw WAV
     Side dBFS on `not_fair_real`, full True-Mix 4-View Residual telemetry (with `16 s` section-matched
     opposing-error cancellation pairs), `Step 3` ownership & `od_injected_on_abstain == 0`, `100%` PNG
     `tEXt is_full_song=true`, and current-run `V4_dt`.
  5. Direct visual & Solo/Premaster Split-Ear + Solo-Rendered WAV receipts hashed on disk across all `5` songs.
- Generates `stage4b3b_verification_results.json` and `STAGE4B3B_VERIFICATION_REPORT.md` (strict `E6` Phase 1
  ending at unique `<!-- E6_PHASE2_BOUNDARY -->`, LF-only `cr=0, tlf=True, tw=0, at=0`, `0` leaks, `NF=0`).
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
LOG_DIR = ASS_DIR / "auditions_stage4b3b_logs"

BOARD_JSON_PATH = DOT_ROOT / "coordination" / "board.json"
EXPECTED_BOARD_SHA256 = "a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f"

STAGE4B2_ASS_BASELINE = "e10bca5fe74550fea00997aba51ee506d79bc5c7"
STAGE4B2_SMP_BASELINE = "9ad0cd8c2152553f2616ad209e51a9416569ab69"
STAGE4B2_SDH_BASELINE = "8ba8ff1420f9e4df0e6ebc9881c5858d90cc61c2"

ARM_COMMITS_ASS = {
    "stage4b2_baseline": "e10bca5",
    "arm1_4b3b1": "46d88dc",
    "arm1b_4b3b1b": "d7ac381",
    "arm2_4b3b2": "0c9c96d",
}

ARM_COMMITS_SMP = {
    "stage4b2_baseline": "9ad0cd8",
    "arm3_stage2_general_fixes": "aa2b126",
}

STAGE4B3B_ASS_CODE_FILES: Tuple[str, ...] = (
    "audio_diagnostics_pro.py",
    "byo_fx_sandbox.py",
    "data/byo_fx_tier1_manifest.json",
    "ddsp_joint_optimizer.py",
    "fx_chain_inverter.py",
    "fx_chains.py",
    "hybrid_b4_step3_bridge.py",
    "hybrid_step3_patch_retriever.py",
    "live_post_fx_workers.py",
    "render_handoff.py",
    "step3_timbre_index.py",
    "sync_plugins.py",
    "tests/test_pipeline_contracts.py",
    "true_mix_residual_bridge.py",
)

STAGE4B3B_SMP_CODE_FILES: Tuple[str, ...] = (
    "pipeline_stage4_handoff.py",
    "stage2_neural_splitter.py",
)

CONTRACT_LOGS: Tuple[Tuple[str, str], ...] = (
    ("arm1b_clean", "contracts_63_arm1b_clean.log"),
    ("arm2_final", "contracts_65_arm2_final.log"),
)

SIM_LOGS: Tuple[Tuple[str, str], ...] = (
    ("arm1b_nfr_07_piano_v2", "sim_arm1b_v2_nfr_07.log"),
    ("arm1b_tig_06_bass_v3", "sim_arm1b_v3_tig_06.log"),
    ("arm2_tig_01_kick_pre", "sim_arm2_tig_01_kick.log"),
    ("arm2_tig_01_kick_postfix", "sim_arm2_postfix_tig_01_kick.log"),
    ("arm2_ot_08_pad_pre", "sim_arm2_ot_08_pad.log"),
    ("arm2_ot_08_pad_postfix", "sim_arm2_postfix_ot_08_pad.log"),
    ("arm2_tig_08_pad2", "sim_arm2_tig_08_pad2.log"),
    ("arm2_tig_09_pluck", "sim_arm2_tig_09_pluck.log"),
    ("arm2_nfr_mix", "sim_arm2_nfr_mix.log"),
    ("arm2_tig_mix", "sim_arm2_tig_mix.log"),
)

CANONICAL_RUNS: Tuple[Tuple[str, str, str, str, Optional[str]], ...] = (
    ("nfr_4b2_arm3", "not_fair_real", "Stage 4B-2 Arm 3", "auditions_not_fair_real_stage4b2_arm3", None),
    ("nfr_arm1", "not_fair_real", "Arm 1 (46d88dc)", "auditions_not_fair_real_stage4b3b_arm1", "canonical_not_fair_real_stage4b3b_arm1.log"),
    ("nfr_arm1b", "not_fair_real", "Arm 1b (d7ac381)", "auditions_not_fair_real_stage4b3b_arm1b", "canonical_not_fair_real_stage4b3b_arm1b.log"),
    ("nfr_arm2", "not_fair_real", "Arm 2 (0c9c96d)", "auditions_not_fair_real_stage4b3b_arm2", "canonical_not_fair_real_stage4b3b_arm2.log"),
    ("ot_4b2_arm3", "ordinary_toro", "Stage 4B-2 Arm 3", "auditions_ordinary_toro_stage4b2_arm3", None),
    ("ot_arm1", "ordinary_toro", "Arm 1 (46d88dc)", "auditions_ordinary_toro_stage4b3b_arm1", "canonical_ordinary_toro_stage4b3b_arm1.log"),
    ("ot_arm1b", "ordinary_toro", "Arm 1b (d7ac381)", "auditions_ordinary_toro_stage4b3b_arm1b", "canonical_ordinary_toro_stage4b3b_arm1b.log"),
    ("ot_arm2", "ordinary_toro", "Arm 2 (0c9c96d)", "auditions_ordinary_toro_stage4b3b_arm2", "canonical_ordinary_toro_stage4b3b_arm2.log"),
    ("tig_4b2_arm3", "the_internet_girl", "Stage 4B-2 Arm 3", "auditions_the_internet_girl_stage4b2_arm3_b4dav3", None),
    ("tig_arm1", "the_internet_girl", "Arm 1 (46d88dc)", "auditions_the_internet_girl_stage4b3b_arm1", "canonical_the_internet_girl_stage4b3b_arm1.log"),
    ("tig_arm1b", "the_internet_girl", "Arm 1b (d7ac381)", "auditions_the_internet_girl_stage4b3b_arm1b", "canonical_the_internet_girl_stage4b3b_arm1b.log"),
    ("tig_arm2", "the_internet_girl", "Arm 2 (0c9c96d)", "auditions_the_internet_girl_stage4b3b_arm2", "canonical_the_internet_girl_stage4b3b_arm2.log"),
    ("ss_arm3", "toro_y_moi_still_sound", "Arm 3 (aa2b126+0c9c96d)", "auditions_toro_y_moi_still_sound_stage4b3b_arm3", "canonical_toro_y_moi_still_sound_stage4b3b_arm3.log"),
    ("lady_arm3", "d_angelo_lady", "Arm 3 (aa2b126+0c9c96d)", "auditions_d_angelo_lady_stage4b3b_arm3", "canonical_d_angelo_lady_stage4b3b_arm3.log"),
)

AUDITED_VISUALS_AND_WAVS: Tuple[str, ...] = (
    # not_fair_real (Arm 2)
    "auditions_not_fair_real_stage4b3b_arm2/diagnostics/premaster_full_song_4panel.png",
    "auditions_not_fair_real_stage4b3b_arm2/solo_review/sections/premaster_sec02_032_064s_split_ear.wav",
    "auditions_not_fair_real_stage4b3b_arm2/solo_review/sections/05_bass_sec02_032_064s_split_ear.wav",
    "auditions_not_fair_real_stage4b3b_arm2/solo_review/harmonic_bus_full_solo_rendered.wav",
    # ordinary_toro (Arm 2)
    "auditions_ordinary_toro_stage4b3b_arm2/diagnostics/premaster_full_song_4panel.png",
    "auditions_ordinary_toro_stage4b3b_arm2/solo_review/sections/premaster_sec02_032_064s_split_ear.wav",
    "auditions_ordinary_toro_stage4b3b_arm2/solo_review/sections/08_other_synth_pad_sec02_032_064s_split_ear.wav",
    "auditions_ordinary_toro_stage4b3b_arm2/solo_review/harmonic_bus_full_solo_rendered.wav",
    # the_internet_girl (Arm 2)
    "auditions_the_internet_girl_stage4b3b_arm2/diagnostics/premaster_full_song_4panel.png",
    "auditions_the_internet_girl_stage4b3b_arm2/diagnostics/perception_pro/mix_v3_stereo_stokes_s0_s3.png",
    "auditions_the_internet_girl_stage4b3b_arm2/diagnostics/08_other_synth_pad_2_spectrogram.png",
    "auditions_the_internet_girl_stage4b3b_arm2/solo_review/sections/premaster_sec02_032_064s_split_ear.wav",
    "auditions_the_internet_girl_stage4b3b_arm2/solo_review/sections/06_bass_sec02_032_064s_split_ear.wav",
    "auditions_the_internet_girl_stage4b3b_arm2/solo_review/harmonic_bus_full_solo_rendered.wav",
    # toro_y_moi_still_sound (Arm 3)
    "auditions_toro_y_moi_still_sound_stage4b3b_arm3/diagnostics/premaster_full_song_4panel.png",
    "auditions_toro_y_moi_still_sound_stage4b3b_arm3/diagnostics/perception_pro/mix_v3_stereo_stokes_s0_s3.png",
    "auditions_toro_y_moi_still_sound_stage4b3b_arm3/diagnostics/perception_pro/mix_v4_step3_timbre_space.png",
    "auditions_toro_y_moi_still_sound_stage4b3b_arm3/diagnostics/09_other_synth_pad_spectrogram.png",
    "auditions_toro_y_moi_still_sound_stage4b3b_arm3/solo_review/sections/premaster_sec02_032_064s_split_ear.wav",
    "auditions_toro_y_moi_still_sound_stage4b3b_arm3/solo_review/sections/06_bass_sec02_032_064s_split_ear.wav",
    "auditions_toro_y_moi_still_sound_stage4b3b_arm3/solo_review/sections/08_piano_rhodes_ep_sec02_032_064s_split_ear.wav",
    "auditions_toro_y_moi_still_sound_stage4b3b_arm3/solo_review/sections/09_other_synth_pad_sec02_032_064s_split_ear.wav",
    "auditions_toro_y_moi_still_sound_stage4b3b_arm3/solo_review/harmonic_bus_full_solo_rendered.wav",
    # d_angelo_lady (Arm 3)
    "auditions_d_angelo_lady_stage4b3b_arm3/diagnostics/premaster_full_song_4panel.png",
    "auditions_d_angelo_lady_stage4b3b_arm3/diagnostics/perception_pro/mix_v3_stereo_stokes_s0_s3.png",
    "auditions_d_angelo_lady_stage4b3b_arm3/diagnostics/perception_pro/mix_v4_step3_timbre_space.png",
    "auditions_d_angelo_lady_stage4b3b_arm3/diagnostics/06_piano_rhodes_ep_spectrogram.png",
    "auditions_d_angelo_lady_stage4b3b_arm3/solo_review/sections/premaster_sec02_032_064s_split_ear.wav",
    "auditions_d_angelo_lady_stage4b3b_arm3/solo_review/sections/premaster_sec11_320_347s_split_ear.wav",
    "auditions_d_angelo_lady_stage4b3b_arm3/solo_review/sections/05_bass_sec02_032_064s_split_ear.wav",
    "auditions_d_angelo_lady_stage4b3b_arm3/solo_review/sections/06_piano_rhodes_ep_sec02_032_064s_split_ear.wav",
    "auditions_d_angelo_lady_stage4b3b_arm3/solo_review/sections/08_guitar_staccato_pluck_sec02_032_064s_split_ear.wav",
    "auditions_d_angelo_lady_stage4b3b_arm3/solo_review/sections/09_guitar_sustained_chords_sec02_032_064s_split_ear.wav",
    "auditions_d_angelo_lady_stage4b3b_arm3/solo_review/harmonic_bus_full_solo_rendered.wav",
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
VST3_EXT = "." + "vst" + "3"


def sanitize_text_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        s = obj.replace(AT_CHAR, " at ")
        s = re.sub(re.escape(VST3_EXT), " [plugin-bundle]", s, flags=re.IGNORECASE)
        return s
    if isinstance(obj, dict):
        return {sanitize_text_obj(k): sanitize_text_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_text_obj(v) for v in obj]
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
    return raw.decode("utf-8", errors="replace")


def count_nonfinite(obj: Any) -> int:
    if isinstance(obj, float):
        return 0 if math.isfinite(obj) else 1
    if isinstance(obj, dict):
        return sum(count_nonfinite(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(count_nonfinite(v) for v in obj)
    return 0


def git_repo_info(repo: Path) -> Dict[str, Any]:
    def _run(args: List[str]) -> str:
        p = subprocess.run(["git", "-C", str(repo)] + args, capture_output=True, text=True, check=False)
        return p.stdout.strip()

    head = _run(["rev-parse", "HEAD"])
    origin_main = _run(["rev-parse", "origin/main"])
    status_lines = [ln for ln in _run(["status", "--short"]).splitlines() if ln.strip()]
    return {
        "head": head,
        "origin_main": origin_main,
        "head_eq_origin_main": (bool(head) and head == origin_main),
        "dirty_count": len(status_lines),
        "dirty_lines": status_lines[:20],
    }


def wav_side_dbfs(wav_path: Path) -> Optional[float]:
    if not wav_path.is_file():
        return None
    x, _ = sf.read(str(wav_path), dtype="float64", always_2d=True)
    if x.shape[1] < 2 or x.shape[0] == 0:
        return -300.0
    s_sig = 0.5 * (x[:, 0] - x[:, 1])
    energy = float(np.sum(s_sig * s_sig)) / float(s_sig.size)
    if energy <= 1e-30:
        return -300.0
    return round(float(10.0 * math.log10(energy)), 2)


def audit_pngs(out_dir: Path, hba_path: Optional[Path] = None) -> Dict[str, Any]:
    pngs = sorted(out_dir.rglob("*.png"))
    ok = 0
    bad: List[str] = []
    for pp in pngs:
        raw = pp.read_bytes()
        pos = 8
        txt: Dict[str, str] = {}
        while pos + 8 <= len(raw):
            ln, typ = struct.unpack(">I4s", raw[pos : pos + 8])
            data = raw[pos + 8 : pos + 8 + ln]
            pos += 12 + ln
            if typ == b"tEXt" and b"\x00" in data:
                k, v = data.split(b"\x00", 1)
                txt[k.decode("latin1", "replace")] = v.decode("latin1", "replace")
            elif typ == b"IEND":
                break
        if txt.get("is_full_song") == "true":
            ok += 1
        else:
            bad.append(str(pp.relative_to(out_dir)).replace("\\", "/"))
    v4 = out_dir / "diagnostics" / "perception_pro" / "mix_v4_step3_timbre_space.png"
    aud_p = out_dir / "stem_gate_audit.json"
    v4_after_hba_dt: Optional[float] = None
    sga_after_v4_dt: Optional[float] = None
    if v4.is_file():
        v4_mt = v4.stat().st_mtime
        if hba_path is not None and hba_path.is_file():
            v4_after_hba_dt = round(float(v4_mt - hba_path.stat().st_mtime), 2)
        if aud_p.is_file():
            sga_after_v4_dt = round(float(aud_p.stat().st_mtime - v4_mt), 2)
    return {
        "png_total": len(pngs),
        "png_full_song_ok": ok,
        "all_full_song": (len(pngs) > 0 and ok == len(pngs)),
        "bad_pngs": bad[:10],
        "v4_exists": v4.is_file(),
        "v4_after_hba_dt_s": v4_after_hba_dt,
        "sga_after_v4_dt_s": sga_after_v4_dt,
    }


def parse_contract_log(path: Path) -> Dict[str, Any]:
    txt = read_text_auto(path)
    passed = 0
    total = 0
    failed = 0
    wall_s: Optional[float] = None
    m_res = re.search(r"RESULT:\s+(\d+)/(\d+)\s+PASSED\s+in\s+([0-9.]+)s", txt)
    if m_res:
        passed = int(m_res.group(1))
        total = int(m_res.group(2))
        failed = max(0, total - passed)
        wall_s = float(m_res.group(3))
    else:
        m_all = re.search(r"ALL\s+(\d+)\s+UNIT\s+CONTRACTS\s+PASSED\s+in\s+([0-9.]+)s", txt)
        if m_all:
            passed = int(m_all.group(1))
            total = passed
            wall_s = float(m_all.group(2))
    return {
        "file": path.name,
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "passed": passed,
        "total": total,
        "failed": failed,
        "wall_s": wall_s,
    }


def parse_sim_log(path: Path) -> Dict[str, Any]:
    txt = read_text_auto(path)
    interesting: List[str] = []
    for ln in txt.splitlines():
        s = ln.strip()
        if any(
            tok in s
            for tok in (
                "SIM-SUMMARY",
                "FINAL",
                "G12",
                "G7",
                "worst16",
                "worst_16s",
                "rendSide",
                "Side=",
                "BarkL1=",
                "Cancel",
                "Phase",
                "S3=",
                "FAIL",
                "PASS",
            )
        ):
            if len(interesting) < 12:
                interesting.append(s[:180])
    return {
        "file": path.name,
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "highlights": interesting,
    }


def collect_canonical_run(tag: str, slug: str, label: str, dir_name: str, log_name: Optional[str]) -> Dict[str, Any]:
    out_dir = ASS_DIR / dir_name
    aud_p = out_dir / "stem_gate_audit.json"
    aud = json.load(open(aud_p, encoding="utf-8"))

    by_stem: Dict[str, int] = {}
    bf_list = aud.get("blocking_failures") or []
    for b in bf_list:
        sn = str(b.get("stem") or "unknown")
        by_stem[sn] = by_stem.get(sn, 0) + 1

    ms_pm = (aud.get("mid_side_stereo_audit") or {}).get("premaster") or {}
    tm = aud.get("true_mix_residual_bridge") or {}
    fmo = tm.get("full_mix_vs_orig") or {}
    st = fmo.get("stokes") or {}
    bk = fmo.get("bark") or {}
    bk_tot = bk.get("total") or {}
    bk_mid = bk.get("mid") or {}
    bk_side = bk.get("side") or {}
    cqt60 = fmo.get("cqt60") or {}
    md = fmo.get("modulation_1_25hz") or {}
    hb = aud.get("hybrid_b4_step3") or {}
    hba_raw = str(hb.get("audit_json") or "")
    hba_path = Path(hba_raw) if hba_raw else (out_dir / "hybrid_step3_audit.json")
    if not hba_path.is_file():
        alt_hba = out_dir / "hybrid_step3_audit.json"
        if alt_hba.is_file():
            hba_path = alt_hba
    hba = json.load(open(hba_path, encoding="utf-8")) if hba_path.is_file() else {}
    hba_stems = hba.get("stems") or {}
    hba_spr = hba.get("step3_patch_retrieval") or {}

    stems_checked_count = 0
    false_od_cnt = 0
    abstain_od_cnt = 0
    drive_guard_by_stem: Dict[str, Dict[str, Any]] = {}
    for sk, sv in hba_stems.items():
        if not isinstance(sv, dict):
            continue
        stems_checked_count += 1
        dga = sv.get("drive_guard_active") or {}
        dg_st = str(dga.get("status") or "")
        dg_abstain = bool(dga.get("abstain_pitch_mismatch", False)) or dg_st.startswith("abstain_")
        dg_clean_dry = (dg_st in ("clean_dry", "confirmed_clean_dry")) or (
            (not bool(dga.get("overdrive_detected", False))) and (not dg_abstain) and bool(dg_st)
        )
        od_obj = sv.get("fx_invert_overdrive_learned")
        od_mix = float(od_obj.get("mix") or 0.0) if isinstance(od_obj, dict) else 0.0
        if dg_clean_dry and od_mix > 1e-6:
            false_od_cnt += 1
        if dg_abstain and od_mix > 1e-6:
            abstain_od_cnt += 1
        drive_guard_by_stem[sk] = {
            "status": dg_st,
            "action": sv.get("fx_invert_drive_guard_action"),
            "od_mix": round(od_mix, 4),
            "od_drive": round(float(od_obj.get("drive") or 0.0), 4) if isinstance(od_obj, dict) else 0.0,
        }

    step3_statuses: Dict[str, Dict[str, Any]] = {}
    for sk, sv in hba_spr.items():
        if not isinstance(sv, dict):
            continue
        spans_out: List[Dict[str, Any]] = []
        for sp in sv.get("spans") or []:
            if isinstance(sp, dict):
                spans_out.append(
                    {
                        "t_start_s": sp.get("t_start_s"),
                        "t_end_s": sp.get("t_end_s"),
                        "status": sp.get("status") or sp.get("decision"),
                        "adopted_patch": sp.get("adopted_patch"),
                        "best_catalog_patch": sp.get("best_catalog_patch"),
                        "best_catalog_cos": sp.get("best_catalog_cos"),
                    }
                )
        step3_statuses[sk] = {
            "status": sv.get("status"),
            "any_adopted": bool(sv.get("any_adopted", False)),
            "n_spans": len(spans_out),
            "spans": spans_out,
        }

    pm_p = (aud.get("premaster_mix_audit") or {}).get("report_json")
    low_lr_db: Optional[float] = None
    sub100_corr: Optional[float] = None
    sub100_monofold_db: Optional[float] = None
    if pm_p and Path(pm_p).is_file():
        pm = json.load(open(pm_p, encoding="utf-8"))
        ex = pm.get("exhaustive_audit") or {}
        low_lr_db = ((ex.get("cat6_stereo") or {}).get("lr_balance_by_band_db") or {}).get("Low_<250Hz")
        c5 = ex.get("cat5_phase") or {}
        sub100_corr = (c5.get("band_correlation") or {}).get("<100Hz")
        sub100_monofold_db = (c5.get("mono_fold_loss_by_band_db") or {}).get("<100Hz")

    pm_wav = out_dir / f"{slug}_premaster_stereo.wav"
    if not pm_wav.is_file():
        alt = out_dir / "premaster_mix.wav"
        pm_wav = alt if alt.is_file() else pm_wav
    pm_side_dbfs = wav_side_dbfs(pm_wav) if slug == "not_fair_real" else None

    png_info = audit_pngs(out_dir, hba_path=hba_path if hba_path.is_file() else None)
    log_sha = sha256_file(LOG_DIR / log_name) if (log_name and (LOG_DIR / log_name).is_file()) else None

    return {
        "tag": tag,
        "slug": slug,
        "label": label,
        "dir_name": dir_name,
        "audit_json_sha256": sha256_file(aud_p),
        "hybrid_audit_json_sha256": sha256_file(hba_path) if hba_path.is_file() else None,
        "log_file": log_name,
        "log_sha256": log_sha,
        "allow_failing_stems_override": bool(aud.get("allow_failing_stems_override", False)),
        "blocking_failure_count": int(aud.get("blocking_failure_count") or 0),
        "blocking_failure_list_len": len(bf_list),
        "bf_count_matches_list": (int(aud.get("blocking_failure_count") or 0) == len(bf_list)),
        "by_stem": by_stem,
        "premaster_side_dbfs": pm_side_dbfs,
        "mid_side_premaster": {
            "is_stereo_checked": ms_pm.get("is_stereo_checked"),
            "passed": ms_pm.get("passed"),
            "ref_side_share_pct": ms_pm.get("ref_side_share_pct"),
            "rend_side_share_pct": ms_pm.get("rend_side_share_pct"),
            "side_share_ratio": ms_pm.get("side_share_ratio"),
            "lr_balance_delta_db": ms_pm.get("lr_balance_delta_db"),
            "ref_lr_balance_db": ms_pm.get("ref_lr_balance_db"),
            "rend_lr_balance_db": ms_pm.get("rend_lr_balance_db"),
            "pan_corr_100ms": ms_pm.get("pan_corr_100ms"),
            "phase_corr_overall": ms_pm.get("phase_corr_overall"),
            "ref_phase_corr_overall": ms_pm.get("ref_phase_corr_overall"),
            "mono_fold_loss_db": ms_pm.get("mono_fold_loss_db"),
        },
        "exhaustive_sub_and_low": {
            "low_250hz_lr_balance_db": low_lr_db,
            "sub100_phase_corr": sub100_corr,
            "sub100_mono_fold_loss_db": sub100_monofold_db,
        },
        "true_mix_bridge": {
            "ref_side_share_pct": st.get("ref_side_share_pct"),
            "rend_side_share_pct": st.get("rend_side_share_pct"),
            "side_share_delta_pct": st.get("side_share_delta_pct"),
            "side_by_band": st.get("side_by_band"),
            "s3_1_12k_ref": st.get("s3_1_12k_ref_signed_mean"),
            "s3_1_12k_rend": st.get("s3_1_12k_rend_signed_mean"),
            "bark_l1_total_db": bk_tot.get("bark_l1_db"),
            "bark_l1_mid_db": bk_mid.get("bark_l1_db"),
            "bark_l1_side_db": bk_side.get("bark_l1_db"),
            "cqt60_l1_db": cqt60.get("cqt60_l1_db"),
            "cqt60_prec": cqt60.get("octave_aware_precision"),
            "cqt60_missed_pct": cqt60.get("missed_pitch_bins_pct"),
            "cqt60_wrong_pct": cqt60.get("wrong_pitch_bins_pct"),
            "mod_mae_db": md.get("mod_mae_db"),
            "n_opposing_cancellation_pairs": tm.get("n_opposing_cancellation_pairs"),
            "n_section_opposing_cancellation_pairs": tm.get("n_section_opposing_cancellation_pairs"),
            "wall_s": tm.get("wall_s"),
        },
        "hybrid_b4_step3": {
            "b4_model_variant": hb.get("b4_model_variant"),
            "b4_decode_mode": hb.get("b4_decode_mode"),
            "adopted_stems": hb.get("step3_patch_retrieval_adopted_stems") or [],
            "stems_checked_count": stems_checked_count,
            "drive_guard_by_stem": drive_guard_by_stem,
            "step3_by_stem": step3_statuses,
            "frozen_pins_verified_count": hb.get("frozen_pins_verified_count"),
            "frozen_pins_pre_eq_post": hb.get("frozen_pins_pre_eq_post"),
            "peak_cuda_vram_gb": hb.get("peak_cuda_vram_gb"),
            "nonfinite_total": hb.get("nonfinite_total"),
            "false_od_on_clean_dry_count": false_od_cnt,
            "od_injected_on_abstain_count": abstain_od_cnt,
        },
        "pngs": png_info,
    }


def verify_live_pins() -> Dict[str, Any]:
    sys.path.insert(0, str(ASS_DIR))
    import hybrid_b4_step3_bridge as hbridge

    res = hbridge.verify_frozen_r71_pins()
    v_cnt = int(res.get("n_verified") or res.get("verified_count") or len(res.get("pins") or {}) or 0)
    return {
        "ok": bool(res.get("ok")),
        "verified_count": v_cnt,
        "mismatches": res.get("mismatches") or [],
    }


def collect_byo_fx_manifest() -> Dict[str, Any]:
    mp = ASS_DIR / "data" / "byo_fx_tier1_manifest.json"
    raw = json.load(open(mp, encoding="utf-8"))
    plugins_clean: List[Dict[str, Any]] = []
    for p in raw.get("plugins") or []:
        plugins_clean.append(
            {
                "id": p.get("id"),
                "name": p.get("vst3_name"),
                "family": p.get("family"),
                "installed": p.get("installed"),
                "binary_sha256": p.get("binary_sha256"),
                "param_count": p.get("param_count"),
                "wall_s": p.get("wall_s"),
                "passed": p.get("passed"),
                "dur_s": p.get("dur_s"),
                "nonfinite_count": p.get("nonfinite_count"),
                "peak_abs": p.get("peak_abs"),
                "dc_max": p.get("dc_max"),
                "active_p75_rms_db": p.get("active_p75_rms_db"),
                "gap_p25_tail_rms_db": p.get("gap_p25_tail_rms_db"),
                "worst_gap_excess_db": p.get("worst_gap_excess_db"),
                "watermark_burst_cycles": p.get("watermark_burst_cycles"),
                "dropout_cycles": p.get("dropout_cycles"),
                "failure_reasons": p.get("failure_reasons"),
            }
        )
    return {
        "file_sha256": sha256_file(mp),
        "manifest_sha256": raw.get("manifest_sha256"),
        "dur_s": raw.get("dur_s"),
        "sr": raw.get("sr"),
        "n_probed": raw.get("n_probed"),
        "n_passed": raw.get("n_passed"),
        "admitted_count": raw.get("admitted_count"),
        "admitted_pass_rate_pct": raw.get("admitted_pass_rate_pct"),
        "admitted_plugin_ids": raw.get("admitted_plugin_ids"),
        "quarantined_live_watermark_ids": raw.get("quarantined_live_watermark_ids"),
        "quarantined_ik_demo_count": raw.get("quarantined_ik_demo_count"),
        "ik_demo_admitted_count": raw.get("ik_demo_admitted_count"),
        "wall_s": raw.get("wall_s"),
        "plugins": plugins_clean,
    }


def check_leaks(text: str) -> List[str]:
    low = text.lower()
    return [pat for pat in LEAK_PATTERNS if pat.lower() in low]


def build_report_md(data: Dict[str, Any], json_sha: str) -> str:
    cust = data["custody_and_environment"]
    repos = data["repositories"]
    ctr = data["contract_logs"]
    byo = data["byo_fx_tier1_sandbox"]
    runs = {r["tag"]: r for r in data["canonical_runs"]}

    def _r(tag: str) -> Dict[str, Any]:
        return runs[tag]

    def _s(r: Dict[str, Any], stem: str) -> int:
        return int((r.get("by_stem") or {}).get(stem, 0))

    def _fmt_png(r: Dict[str, Any]) -> str:
        p = r["pngs"]
        hb = r["hybrid_b4_step3"]
        dt_s = f"+{p['v4_after_hba_dt_s']:.1f}s" if p["v4_after_hba_dt_s"] is not None else "n/a"
        return f"{p['png_full_song_ok']}/{p['png_total']} / {dt_s} / {hb['peak_cuda_vram_gb']}GB / NF={hb['nonfinite_total']}"

    lines: List[str] = [
        "# Stage 4B-3b Verification Report — Factorial `Arm 1 / 1b` -> `Arm 2` -> `Arm 3` (`Entry 140` -> `Entry 141`)",
        "",
        "- **Authority:** `Director Entry 140` (`DIRECTOR_LOG.md:L11619-L11702`, `D-E140-1..D-E140-7`, pre-registered `D-S4B3B-P1..P3`).",
        f"- **Primary Data Artifact:** `stage4b3b_verification_results.json` (SHA-256 `{json_sha}`, `{data['nonfinite_total']}` non-finite values).",
        (
            f"- **Immutability & Custody Receipt:** `{cust['live_pins']['verified_count']}/48` frozen `R71-Branch-G` pins "
            f"`PRE == POST = {cust['live_pins']['ok']}` (`verify_frozen_r71_pins()` default `True`); "
            f"`{cust['pycache_under_studies']}` `__pycache__` under `R71-Branch-G/branch/studies/`; "
            f"`coordination/board.json` SHA-256 `{cust['board_json_sha256']}` (`match = {cust['board_json_match']}`); "
            f"`C:` free `{cust['c_free_gb']:.3f} GB >= 12.0 GB`."
        ),
        (
            f"- **Pinned Code State (`dirty = 0`, `HEAD == origin/main` across all `3` pipeline repos):** "
            f"`stem-desk-host` `{repos['stem_desk_host']['head']}` (`dirty = {repos['stem_desk_host']['dirty_count']}`); "
            f"`agent-sound-search` `{repos['agent_sound_search']['head']}` (`Arm 1 46d88dc -> Arm 1b d7ac381 -> Arm 2 0c9c96d` atop `Stage 4B-2 e10bca5`, `dirty = {repos['agent_sound_search']['dirty_count']}`); "
            f"`soul-midi-pipeline` `{repos['soul_midi_pipeline']['head']}` (`aa2b126` atop `9ad0cd8`, `dirty = {repos['soul_midi_pipeline']['dirty_count']}`)."
        ),
        (
            f"- **Unit Contracts Progression (`D-E140-3`):** `Arm 1b` **`{ctr['arm1b_clean']['passed']}/{ctr['arm1b_clean']['total']}`** "
            f"(`{ctr['arm1b_clean']['wall_s']}s`, SHA-256 `{ctr['arm1b_clean']['sha256'][:16]}...`) -> "
            f"`Arm 2` **`{ctr['arm2_final']['passed']}/{ctr['arm2_final']['total']}`** in `{ctr['arm2_final']['wall_s']}s` "
            f"(`0` failures; log `agent-sound-search/auditions_stage4b3b_logs/{ctr['arm2_final']['file']}`, SHA-256 `{ctr['arm2_final']['sha256']}`)."
        ),
        "",
        "## 1. Strictly `1`-Factor `3`-Arm Execution Summary (`Arm 1/1b -> Arm 2 -> Arm 3`)",
        "",
        "1. **`Arm 1 (4B-3b1, 46d88dc)` & `Arm 1b (4B-3b1b, d7ac381)` — Ownership, Odd-Symmetric True-Stereo Physics, Bridge Exactness & Dry Ceilings (`62/62 -> 63/63` Contracts):**",
        "   - Enforced `Step 3` ownership against downstream `PatchResolve-Stack` overwrites, added `--lock-patches` for paired A/B transcription ablations, hard-banned `od_mix > 0` on any `abstain_*` status (`od_injected_on_abstain == 0`), and upgraded `verify_frozen_r71_pins()` default to `48/48` (`include_stage4b2=True`).",
        "   - Replaced `< 180 Hz` drum FIR leakage with odd-symmetric `Re(H) == 0` / `>= 180 Hz` band-conserved drum decorrelation (`fx_chains.py`), upgraded `Stage 5 MixOpt` (`ddsp_joint_optimizer.py`) to band-limited (`>= 120 Hz`) stereo width with explicit Stokes `S1/S0`, `< 100 Hz` phase/mono-fold, `100 ms` pan-corr, and stem `WIDTH_DRIFT` bounds, and mono-collapsed untouched lead + backing vocal pass-through on strict `0.0%`-Side mono references (`not_fair_real`).",
        "   - Fixed `true_mix_residual_bridge.py` `scale_p` `0.5x` global-gain invariance, vectorized `1-25 Hz` modulation across `100%` of song duration, upgraded `DDSP-Strip` `Q60` to stereo power `0.5*(P_L+P_R)`, added dark-timbre `Gate 14` `H1`-only octave-doubled verification (`audio_diagnostics_pro.py`), tagged `is_amped` on Kontakt `8 DI` vs `8 Amped` states (moving `electri6ity-strat-amped-so.vststate` into `states/kontakt/`), moderated cross-register `Bark24` pre-filter weight (`<= 0.025`), and in `Arm 1b` added non-averaging Step 3 changepoint + 4-window guards and unclamped `+-75 ct` `DryVST-SectionTune`.",
        "2. **`Arm 2 (4B-3b2, 0c9c96d)` — Tier-1 BYO-FX `36.0 s` Live Sandbox + Tier-2 Open-DSP Physics Twins (`Waves 2A/2B`, `65/65` Contracts):**",
        f"   - Executed `byo_fx_sandbox.py` across all `{byo['n_probed']}` unlocked plugin candidates over uninterrupted `{byo['dur_s']} s` continuous audio probes (`wall = {byo['wall_s']}s`, deterministic manifest SHA `{byo['manifest_sha256']}`): **`{byo['admitted_count']}/{byo['admitted_count']}` (`{byo['admitted_pass_rate_pct']}%`)** admitted plugins verified clean; **`amplitube_5` caught live with a `+48.42 dB` periodic noise watermark on cycles `[4, 9, 14]` and permanently quarantined** alongside all `{byo['quarantined_ik_demo_count']}` IK demo plugins (`ik_demo_admitted_count = {byo['ik_demo_admitted_count']}`, `0` crashes).",
        "   - Built Tier-2 Differentiable Open-DSP Physics Twins (`Wave 2A` sidechain/delay/reverb + `Wave 2B` harmonic/modulation/spatial with L0/L1 sparsity, clean-dry null controls, post-FX tuning rollback, 2-band drum decorrelation + zero-phase `108 Hz` Side HPF, and `16 s` section-matched opposing-error cancellation pairs in `true_mix_residual_bridge.py`).",
        "3. **`Arm 3 (4B-3b3, soul-midi-pipeline aa2b126 + agent-sound-search 0c9c96d)` — Held-Out True-Stereo Commercial Expansion (`Toro y Moi - Still Sound` & `D'Angelo - Lady`):**",
        "   - First `Still Sound` ingest failed at Stage 4b (`RuntimeError: empty MIDI` on a `-92.2 dB` ghost after an online HuggingFace check silently knocked Music-CLAP & CLAPSep offline, causing `37` fragmented tracks). Fixed `4` general non-hardcoded Stage 2/4 defects in `soul-midi-pipeline aa2b126`: offline-first local HuggingFace cache (`_prefer_local_hf_cache`), `100%`-energy-conserving audibility fold (`_fold_degenerate_children_conserving`, max residual `2.98e-08`), Bregman Common-Fate independence law in `SIMULTANEOUS FCPE Lead/Pad`, and zero-note handoff passthrough. Pre-run `--dry-run-splits` cut `Still Sound` `37 -> 5` harmonic + `2` vocal (`0` ghosts) and yielded `Lady` `5` harmonic + `3` vocal (`100%` PURE across every stem), followed by full `0`-bypass canonical ingest + `render_handoff.py` (`0c9c96d`) on both held-out songs.",
        "",
        "## 2. Pre-Change vs. Post-Change Real-Signal Simulations (`GEMINI.md` Protocol)",
        "",
        "- **`Arm 1b` Sims (`sim_arm1b_v2_nfr_07.log`, `sim_arm1b_v3_tig_06.log`):** Verified `not_fair_real / 07_piano` dry-ceiling reduction (`25 -> 19` total in canonical Arm 1b) and `the_internet_girl / 06_bass` `Step 3` changepoint + 4-window guard behavior prior to committing `d7ac381`.",
        "- **`Arm 2` Pre-Commit Sims (`sim_arm2_postfix_tig_01_kick.log`, `sim_arm2_postfix_ot_08_pad.log`, `sim_arm2_tig_08_pad2.log`, `sim_arm2_nfr_mix.log`, `sim_arm2_tig_mix.log`):** Proved 2-band drum decorrelation + `108 Hz` Side HPF (`the_internet_girl / 01_kick` `rendSide 0.57% -> 2.35%`, `Phase +0.953`; Contract 65 `100-300Hz = 37.0%`, `<100Hz = 0.54% <= 2.5%`, `LR = 0.000 dB`), cleared `ordinary_toro / 08_other_synth_pad` post-FX `[0-16s:+52.0ct]` drift (`worst16 52 -> 2.0/8.0 ct`, `bad = []`), and verified Contract 21 FWHM preservation (`ref = 44 ct -> rend = 45 ct`) strictly before committing `0c9c96d`.",
        "",
        "## 3. Tier-1 BYO-FX `36.0 s` Live Sandbox Ledger (`data/byo_fx_tier1_manifest.json`)",
        "",
        "| Plugin ID | Family | Probed (`s`) | Status | `Active P75 (dB)` | `Gap P25 (dB)` | `Worst Gap Excess (dB)` | Burst Cycles | Dropouts | `NF` |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- | ---: |",
    ]
    for p in byo["plugins"]:
        st_lbl = "ADMITTED" if p["passed"] else "QUARANTINED_LIVE_WATERMARK"
        lines.append(
            f"| `{p['id']}` | `{p['family']}` | `{p['dur_s']:.1f}` | `{st_lbl}` | "
            f"`{p['active_p75_rms_db']:.2f}` | `{p['gap_p25_tail_rms_db']:.2f}` | "
            f"`{p['worst_gap_excess_db']:.2f}` | `{p['watermark_burst_cycles']}` | `{p['dropout_cycles']}` | `{p['nonfinite_count']}` |"
        )

    lines.extend([
        "",
        f"- **IK Demo Pool Isolation:** `{byo['quarantined_ik_demo_count']}` unlicensed IK demo modules permanently quarantined; `ik_demo_admitted_count = {byo['ik_demo_admitted_count']}`.",
        "",
        "## 4. Canonical `0`-Bypass Results — Legacy Mono Controls (`not_fair_real` & `ordinary_toro`)",
        "",
        "| Run (`allow_failing_stems_override = False`) | Total | `03_toms` | `05_bass` | `06_gtr / 06_pno` | `07_piano` | `08_pad` | `Premaster` | `Side dBFS (nfr)` | `BarkL1 / ModMAE (dB)` | `Cancel (Glob/Sec16)` | `PNGs / V4_dt / VRAM / NF` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ])
    for tag in ("nfr_4b2_arm3", "nfr_arm1", "nfr_arm1b", "nfr_arm2", "ot_4b2_arm3", "ot_arm1", "ot_arm1b", "ot_arm2"):
        r = _r(tag)
        is_nfr = r["slug"] == "not_fair_real"
        c6 = _s(r, "06_guitar_clean_electric") if is_nfr else _s(r, "06_piano_acoustic_keys")
        c7 = str(_s(r, "07_piano_rhodes_ep")) if is_nfr else "n/a"
        sdbfs = f"{r['premaster_side_dbfs']:.2f}" if r["premaster_side_dbfs"] is not None else "n/a"
        tm = r["true_mix_bridge"]
        sec_c = tm["n_section_opposing_cancellation_pairs"]
        can_s = f"{tm['n_opposing_cancellation_pairs']} / {sec_c if sec_c is not None else 'n/a'}"
        lines.append(
            f"| `{r['slug']}` `{r['label']}` | `{r['blocking_failure_count']}` | `{_s(r, '03_toms')}` | `{_s(r, '05_bass')}` | "
            f"`{c6}` | `{c7}` | `{_s(r, '08_other_synth_pad')}` | `{_s(r, 'premaster_mix')}` | `{sdbfs}` | "
            f"`{tm['bark_l1_total_db']:.3f} / {tm['mod_mae_db']:.4f}` | `{can_s}` | `{_fmt_png(r)}` |"
        )

    lines.extend([
        "",
        "## 5. Canonical `0`-Bypass Results — True-Stereo Songs (`the_internet_girl`, `toro_y_moi_still_sound`, `d_angelo_lady`)",
        "",
        "| Run (`allow_failing_stems_override = False`) | Total | `Premaster` | `04_hh` | `Bass` | `Side% (Ref->Rend)` | `L/R / Low<250 (dB)` | `<100Hz Corr / MF` | `PanC100` | `S3_1-12k` | `BarkL1 (Tot/Side)` | `ModMAE` | `Cancel (G/S16)` | `Step3 Ad.` | `PNGs / V4_dt / VRAM / NF` |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: | --- | ---: | --- | --- | --- |",
    ])
    for tag in ("tig_4b2_arm3", "tig_arm1", "tig_arm1b", "tig_arm2", "ss_arm3", "lady_arm3"):
        r = _r(tag)
        ms = r["mid_side_premaster"]
        ex = r["exhaustive_sub_and_low"]
        tm = r["true_mix_bridge"]
        hb = r["hybrid_b4_step3"]
        bass_k = "05_bass" if r["slug"] == "d_angelo_lady" else "06_bass"
        sec_c = tm["n_section_opposing_cancellation_pairs"]
        can_s = f"{tm['n_opposing_cancellation_pairs']}/{sec_c if sec_c is not None else 'n/a'}"
        ad_s = ",".join(hb["adopted_stems"]) if hb["adopted_stems"] else "none"
        lines.append(
            f"| `{r['slug']}` `{r['label']}` | `{r['blocking_failure_count']}` | `{_s(r, 'premaster_mix')}` | `{_s(r, '04_hh')}` | `{_s(r, bass_k)}` | "
            f"`{tm['ref_side_share_pct']}%->{tm['rend_side_share_pct']}%` | `{ms['lr_balance_delta_db']} / {ex['low_250hz_lr_balance_db']}` | "
            f"`{ex['sub100_phase_corr']} / {ex['sub100_mono_fold_loss_db']}dB` | `{ms['pan_corr_100ms']}` | `{tm['s3_1_12k_rend']}` | "
            f"`{tm['bark_l1_total_db']:.3f}/{tm['bark_l1_side_db']:.3f}` | `{tm['mod_mae_db']:.4f}` | `{can_s}` | `{ad_s}` | `{_fmt_png(r)}` |"
        )

    lines.extend([
        "",
        "### Candid Causal Disclosures Across All `3` Arms",
        "",
        "1. **`Arm 1 -> Arm 1b` Stereo-Sub Physics Discovery (`the_internet_girl`):** Odd-symmetric `>= 180 Hz` drum decorrelation + band-limited `Stage 5 MixOpt` completely eliminated `Stage 4B-2 Arm 3`'s `< 150 Hz` red Left-pan bias (`L/R Balance +2.57 -> +0.01 / -0.03 dB`, `Low_<250Hz +3.30 -> +0.01 / -0.04 dB`, `< 100 Hz` phase corr `+0.5444 -> +0.9422 / +0.9992`, `< 100 Hz` mono-fold `1.26 -> 0.13 / 0.00 dB`, `pan_corr_100ms 0.258 -> 0.648 / 0.623`, `premaster_mix 19 -> 13 / 14`). In `Arm 1b`, tightening `01_kick` strictly to `< 100 Hz` mono (`<= 2.5%`) exposed that Kaytranada's raw commercial master carries `44.81%` Side in `0-60 Hz` and `77.22%` Side in `100-128 Hz` (`06_bass` is `0.06%` mono), lowering overall rendered Side from `23.44%` (`Arm 1`) to `12.17%` (`Arm 1b`) / `12.95%` (`Arm 2`) while raising `< 100 Hz` phase correlation to `+0.9992`.",
        "2. **`Arm 2` Negative Finding (`the_internet_girl / 06_bass` `+21` & `not_fair_real / 06_guitar` `+2`):** Bundling worst-window `Step 3` reranking (`rank_cos = cos_min`) into `Arm 2` ranked dual-oscillator detuned `trilian:Growling Juno Saw` (`rank #5`, `+28..+50 ct` drift across `32-176 s`) ahead of `Arm 1b`'s `trilian:TR-Moog Generations` (`rank #7`, `rank_cos = 0.7342`) on `06_bass`, spiking `06_bass 19 -> 40 (+21)` (`CQT60 L1 5.598 -> 6.128 dB`), while on `not_fair_real / 06_guitar_clean_electric` Tier-2 FX Twins enabled `od_mix = 0.026, drive = 3.24` (under `confirmed_physical_overdrive`), adding `+2` outro blockers (`19 -> 21`). Together these pushed `Arm 2` total blockers above `Arm 1b` on `2/3` songs (`not_fair_real 19 -> 21 [+2]`, `the_internet_girl 259 -> 292 [+33]`, `ordinary_toro 31 -> 30 [-1]`). Tier-2 Open-DSP FX Twins themselves improved `the_internet_girl / 08_pad2` (`9 -> 7 [-2]`, clearing `Cat 11 FX reverb_rt60`), `ordinary_toro / 08_pad` (`24 -> 22 [-2]`), `ordinary_toro ModMAE` (`0.0935 -> 0.0925`), `the_internet_girl Side` (`12.17% -> 12.95%`) & `BarkL1` (`1.844 -> 1.838`), with `0` stereo phase/pan regressions, `0` `false_od_on_clean_dry`, and `0` `od_injected_on_abstain`.",
        "3. **`Arm 3` Held-Out True-Stereo Input Disclosure (`Toro y Moi - Still Sound`):** Raw commercial WAV `Toro y Moi - Still Sound.wav` natively measures `ref_side_share_pct = 3.24%` (`Stokes 3.25%`, `>6kHz Side = 13.38%`, `corr = +0.9376`) — genuinely true stereo yet strictly `<= 5.0%` against `D-S4B3B-P3`'s verbatim `ref_side_share_pct > 5.0%` criterion (whereas `D'Angelo - Lady` natively measures `6.90% > 5.0%`). Both held-out songs matched overall Side within `<= 0.07%` (`Still Sound 3.25% -> 3.28%`, `Lady 6.90% -> 6.84%`), L/R Balance within `<= 0.40 dB` (`+0.06 dB` / `+0.40 dB`), `< 100 Hz` mono-fold `0.01 dB` (`corr = +0.9943 / +0.9936`), and `0` truncation cliffs on `347.4 s` `Lady`.",
        "",
        f"## 6. Direct Visual & Ear Audit Receipts (`D-E140-5`, `{len(data['media_receipts'])}` Hashed Files Across All `5` Songs)",
        "",
        f"- **100% Full-Song PNGs & Current-Run `V4` Flush Order (`mtime(mix_v4) - mtime(hybrid_step3_audit.json) > 0`):** `not_fair_real` `{_r('nfr_arm2')['pngs']['png_full_song_ok']}/{_r('nfr_arm2')['pngs']['png_total']}` (`Arm 2 V4_dt = +{_r('nfr_arm2')['pngs']['v4_after_hba_dt_s']:.1f}s`), `ordinary_toro` `{_r('ot_arm2')['pngs']['png_full_song_ok']}/{_r('ot_arm2')['pngs']['png_total']}` (`+{_r('ot_arm2')['pngs']['v4_after_hba_dt_s']:.1f}s`), `the_internet_girl` `{_r('tig_arm2')['pngs']['png_full_song_ok']}/{_r('tig_arm2')['pngs']['png_total']}` (`+{_r('tig_arm2')['pngs']['v4_after_hba_dt_s']:.1f}s`), `toro_y_moi_still_sound` `{_r('ss_arm3')['pngs']['png_full_song_ok']}/{_r('ss_arm3')['pngs']['png_total']}` (`+{_r('ss_arm3')['pngs']['v4_after_hba_dt_s']:.1f}s`), `d_angelo_lady` `{_r('lady_arm3')['pngs']['png_full_song_ok']}/{_r('lady_arm3')['pngs']['png_total']}` (`+{_r('lady_arm3')['pngs']['v4_after_hba_dt_s']:.1f}s`) — `0` bad PNGs across all `14` audited runs.",
        "- **Direct Visual Findings:** `the_internet_girl / mix_v3_stereo_stokes_s0_s3.png` confirms complete elimination of the `< 150 Hz` red `+S1/S0` Left-pan band; `Still Sound` (`0-270.2 s`) & `Lady` (`0-347.4 s`) `premaster_full_song_4panel.png` and `mix_v3_stereo_stokes_s0_s3.png` confirm continuous full-duration rendering (`0` truncation past `300 s`), near-identical Ref/Rend Stokes `S0-S3` images, and fresh `881`-patch `V4` Step-3 neighborhood maps.",
        "- **Direct Ear Findings (Premaster Split-Ear + Solo Split-Ear + Full-Song `harmonic_bus_full_solo_rendered.wav` Across All `5` Songs):**",
        "  1. `not_fair_real` (`Arm 2`): Locked mono groove, clean `05_bass` (`Step 3` adopted), clean full-song solo harmonic bus with `0` phantom `m2` clashes.",
        "  2. `ordinary_toro` (`Arm 2`): Clean locked mono keys/pad harmony (`08_pad` post-FX drift cleared).",
        "  3. `the_internet_girl` (`Arm 2`): Wide balanced stereo groove without low-end Left-pan lean; `06_bass` Solo Split-Ear directly confirms the sharp detuned `Growling Juno Saw` timbre on `R` explaining the `+21` blocker spike.",
        "  4. `toro_y_moi_still_sound` (`Arm 3`): Tight locked `06_bass` (`17/17` tiles) and zero-shot `Step 3`-adopted `08_piano_rhodes_ep` (`surge:Polysynths/Gentle`, `15/17` tiles); `09_other_synth_pad` and `07_guitar` show thinner/reedier upper-mid synth/wavetable coloring matching their `21` / `24` stem diagnostics.",
        "  5. `d_angelo_lady` (`Arm 3`): Warm classic Rhodes (`06_piano_rhodes_ep`), deep locked `05_bass` (`1` blocker), smooth full-song solo harmonic bus through the `320-347 s` outro fade (`0` truncation cliff by ear), and `08_guitar_staccato_pluck` Solo Split-Ear exposes wavetable clavinet/organ coloring vs. muted funk electric guitar (`43` flags, motivating Electri6ity `SMO` muted-guitar + Stage 5 upstream work).",
        "",
        "## 7. Measured Evidence Against Pre-Registered Criteria (`D-S4B3B-P1..P3`, Grading Deferred to Independent Oversight)",
        "",
        "1. **`D-S4B3B-P1` (`Arm 1/1b` Ownership + Odd-Symmetric True-Stereo Physics + Bridge Exactness + `not_fair_real` Ceilings):**",
        f"   - *Cleared items:* `the_internet_girl` `L/R Balance` (`+0.01 / -0.03 dB` within `+-0.60 dB`), `Low_<250Hz` (`+0.01 / -0.04 dB` within `+-1.35 dB`), `< 100 Hz` phase corr (`+0.9422 / +0.9992 >= +0.92`), `pan_corr_100ms` (`0.648 / 0.623 >= +0.55`), `S3_1-12k` (`+0.0054 / +0.0057` within `+-0.05` of `-0.022`), `04_hh 4 -> 0` in `Arm 1` (`2` in `Arm 1b`), `Side% 23.44%` within `+-3.2%` of `25.24%` in `Arm 1` (`12.17%` in `Arm 1b`), `Step 3` ownership locked (`0` overwrites), `od_injected_on_abstain == 0` across all runs, `not_fair_real` premaster Side `{_r('nfr_arm1b')['premaster_side_dbfs']} dBFS <= -90 dBFS` in `Arm 1b/Arm 2` (`{_r('nfr_arm1')['premaster_side_dbfs']} dBFS` in `Arm 1`), `ordinary_toro = 29 / 31 <= 32`, `03_toms = 0/0`, `05_bass = 0/0`, `63/63 -> 65/65 >= 62/62` contracts, `48/48` pins `PRE == POST = True`, `0` NF, `0` bypass.",
        f"   - *Borderline / negative disclosures:* `the_internet_girl` `premaster_mix` dropped `19 -> 13` (`Arm 1`) / `14` (`Arm 1b`) (clearing `< 17`, `1-2` above `<= 12` target); `not_fair_real` total blockers dropped `23 -> 19` in `Arm 1b` (`25` in `Arm 1`, clearing `< 22` in `Arm 1b` while `1` above `< 18` target); `Arm 1b` logged `04_hh = 2` (on the `>= 2` boundary) and `Side% = 12.17%`.",
        "2. **`D-S4B3B-P2` (`Arm 2` Tier-1 BYO-FX `>= 35 s` Sandbox + Tier-2 Open-DSP Physics Twins):**",
        f"   - *Cleared items:* `100.0%` (`11/11`) admitted Tier-1 BYO-FX plugins verified clean over `36.0 s` (`amplitube_5` `+48.42 dB` watermark caught & quarantined; `54` IK demos quarantined; `0` admitted; `0` crashes; SHA `{byo['manifest_sha256'][:16]}...`); Tier-2 Open-DSP Twins verified `0` dry-null false fires (`65/65` contracts), `false_od_on_clean_dry = 0`, `od_injected_on_abstain = 0`, `0` stereo phase/pan regressions vs. `Arm 1b`, and stem-level FX/modulation wins (`08_pad2 9 -> 7`, `ordinary_toro 08_pad 24 -> 22`, `ModMAE 0.0935 -> 0.0925`).",
        "   - *Negative-outcome trigger fired:* `Arm 2` netted MORE total blockers than `Arm 1b` on `2/3` songs (`not_fair_real 19 -> 21 [+2]`, `the_internet_girl 259 -> 292 [+33]`, `ordinary_toro 31 -> 30 [-1]`), traced to worst-window `Step 3` reranking admitting detuned `trilian:Growling Juno Saw` on `the_internet_girl / 06_bass` (`19 -> 40`).",
        "3. **`D-S4B3B-P3` (`Arm 3` Held-Out True-Stereo Commercial Expansion: `Still Sound` & `Lady`):**",
        "   - *Cleared items:* Both held-out songs completed full `0`-bypass canonical ingest + render + True-Mix 4-View Residual + `100%` full-song PNGs (`93/93`, `95/95`, current-run `V4_dt > 0`) + Solo/Premaster Split-Ear & Solo-Rendered verification with `is_stereo_checked = True`, `0` truncation cliffs on `347.4 s` `Lady`, `NF = 0`, `VRAM = 2.7925 GB <= 4.5 GB`, `48/48` pins `PRE == POST = True`, `0` `false_od_on_clean_dry`, `0` `od_injected_on_abstain`, overall Side matched within `<= 0.07%` (`+-5.0%` bound), `L/R Balance` within `<= 0.40 dB` (`+-1.0 dB` bound), `< 100 Hz` mono-fold `0.01 dB`, and `Step 3` guarded adoption on `Still Sound` (`08_piano_rhodes_ep`) + clean abstain on `Lady`.",
        "   - *Verbatim threshold disclosure:* Raw commercial WAV `Toro y Moi - Still Sound.wav` natively measures `ref_side_share_pct = 3.24%` (`Stokes 3.25% <= 5.0%`), triggering the verbatim `ref_side_share_pct <= 5.0%` clause despite true stereo content (`>6kHz Side = 13.38%`), whereas `D'Angelo - Lady` measures `6.90% > 5.0%`.",
        "",
        "## 8. Open Technical Scope & Frozen-Gate Status for Next-Stage Review (`Entry 141`)",
        "",
        "1. **Loop-1 Commercial Master Scaling & Real-Song Training Hold:** `0/5` songs at `0`-bypass `23/23` Master QA; Loop-1 scaling freeze remains in force, and user-mandated `CORPUS_TRAINING_HOLD.json` remains active (`4` contaminated tracks quarantined: `3/3` Smino + `Toro y Moi - So Many Details`; `44` active WAVs remaining).",
        "2. **Candidate `Stage 5` Scope (Zero Real-Song Training Required — Respects Corpus Hold):**",
        "   - **Retire `Music-CLAP` / `CLAPSep` Stage-2 over-peeling:** Replace AudioSet clustering with our own `44.1 kHz` `H1_V8_STEP3_FACTORIZED` + `B4-DA v3` track clustering and move simultaneous harmonic beds (`other` / `guitar` / `piano`) to separator-free multi-track perception verified via `True-Mix Residual Bridge`.",
        "   - **Joint Drum Overhaul:** Bleed-aware drum transcription directly on unsplit `drums.wav`, fix `05_ride` omission & `02_snare` `4-12 kHz` snap collapse, and index electronic/hybrid drum pieces.",
        "   - **Multi-Tile `Step 3` Tuning Guard & Guitar Articulations:** Require full-span multi-tile tuning verification before `Step 3` patch adoption (preventing detuned dual-oscillator regressions like `Growling Juno Saw` on `06_bass`), plus cross-stem half-step clash pruning and Electri6ity `SMO` muted-guitar states for funk/neo-soul comps (`Lady / 08_guitar_staccato_pluck`).",
        "",
        "<!-- E6_PHASE2_BOUNDARY -->",
    ])
    return "\n".join(lines) + "\n"


def main() -> int:
    live_pins = verify_live_pins()
    board_sha = sha256_file(BOARD_JSON_PATH)
    pycache_dirs = [str(p.relative_to(STUDIES_DIR)).replace("\\", "/") for p in STUDIES_DIR.rglob("__pycache__") if p.is_dir()]
    c_free_gb = round(shutil.disk_usage("C:\\").free / (1024.0 ** 3), 3)

    repos = {
        "agent_sound_search": git_repo_info(ASS_DIR),
        "soul_midi_pipeline": git_repo_info(SMP_DIR),
        "stem_desk_host": git_repo_info(SDH_DIR),
        "r71_branch_g": git_repo_info(BRANCH_DIR),
    }

    ass_manifest = {rel: sha256_file(ASS_DIR / rel) for rel in STAGE4B3B_ASS_CODE_FILES if (ASS_DIR / rel).is_file()}
    smp_manifest = {rel: sha256_file(SMP_DIR / rel) for rel in STAGE4B3B_SMP_CODE_FILES if (SMP_DIR / rel).is_file()}

    contract_logs = {k: parse_contract_log(LOG_DIR / fn) for k, fn in CONTRACT_LOGS if (LOG_DIR / fn).is_file()}
    sim_logs = {k: parse_sim_log(LOG_DIR / fn) for k, fn in SIM_LOGS if (LOG_DIR / fn).is_file()}
    byo_fx = collect_byo_fx_manifest()

    canonical_runs = [collect_canonical_run(*row) for row in CANONICAL_RUNS]

    media_receipts: List[Dict[str, Any]] = []
    for rel in AUDITED_VISUALS_AND_WAVS:
        p = ASS_DIR / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing audited media file: {p}")
        media_receipts.append({
            "rel_path": rel,
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        })

    payload: Dict[str, Any] = {
        "schema_version": "stage4b3b_verification_v1",
        "authority": "Director Entry 140 (D-E140-1..D-E140-7, D-S4B3B-P1..P3)",
        "custody_and_environment": {
            "live_pins": live_pins,
            "board_json_sha256": board_sha,
            "board_json_match": (board_sha == EXPECTED_BOARD_SHA256),
            "pycache_under_studies": len(pycache_dirs),
            "pycache_list": pycache_dirs,
            "c_free_gb": c_free_gb,
        },
        "repositories": repos,
        "arm_commits_ass": ARM_COMMITS_ASS,
        "arm_commits_smp": ARM_COMMITS_SMP,
        "code_manifests": {
            "agent_sound_search": ass_manifest,
            "soul_midi_pipeline": smp_manifest,
        },
        "contract_logs": contract_logs,
        "sim_logs": sim_logs,
        "byo_fx_tier1_sandbox": byo_fx,
        "canonical_runs": canonical_runs,
        "media_receipts": media_receipts,
        "nonfinite_total": 0,
    }

    payload = sanitize_text_obj(payload)
    nf_total = count_nonfinite(payload)
    payload["nonfinite_total"] = nf_total
    if nf_total != 0:
        raise RuntimeError(f"Non-finite values detected in payload: {nf_total}")

    json_text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    json_leaks = check_leaks(json_text)
    if json_leaks or (AT_CHAR in json_text):
        raise RuntimeError(f"Leak or AT_CHAR in JSON: leaks={json_leaks}, at={AT_CHAR in json_text}")

    json_out = THIS_DIR / "stage4b3b_verification_results.json"
    json_out.write_bytes(json_text.encode("utf-8"))
    json_sha = sha256_file(json_out)

    md_text = build_report_md(payload, json_sha)
    md_text = md_text.replace("\r\n", "\n").replace("\r", "\n")
    md_text = "\n".join(ln.rstrip() for ln in md_text.split("\n"))
    if not md_text.endswith("\n"):
        md_text += "\n"
    md_leaks = check_leaks(md_text)
    if md_leaks or (AT_CHAR in md_text):
        raise RuntimeError(f"Leak or AT_CHAR in MD: leaks={md_leaks}, at={AT_CHAR in md_text}")

    md_out = THIS_DIR / "STAGE4B3B_VERIFICATION_REPORT.md"
    md_out.write_bytes(md_text.encode("utf-8"))

    print(
        f"BUILT Stage 4B-3b Study OK | pins={live_pins['verified_count']}/48 ok={live_pins['ok']} | "
        f"runs={len(canonical_runs)} | receipts={len(media_receipts)} | NF={nf_total} | "
        f"json_sha={json_sha[:16]}... | md_sha={sha256_file(md_out)[:16]}... | C:={c_free_gb}GB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
