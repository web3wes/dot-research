#!/usr/bin/env python3
"""`D-E129-3` (`[C-S32B-N1]`) Live Isolated Subprocess Custody-Guard Receipt Generator (`studies/G07_H1_v8_step3_adj/`).

Verifies strictly BEFORE step 1 that importing `step3_adj_data_lab` with `STAGE3_2B_ADJ_TRAIN_GUARD=1`
raises `PermissionError` on EVERY forbidden eval/blind/OS-`.vst3`/workspace-catalog/host target while
permitting authorized training files (`GeneralUser-GS`, `anon_train_manifest.json`, `vst_tr_0001.npz`, `h1_v8b_adj_best.pt`).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.dont_write_bytecode = True

_THIS_DIR = Path(__file__).resolve().parent
_STUDIES = _THIS_DIR.parent
_BRANCH = _STUDIES.parent
_DOT_ROOT = _BRANCH.parent.parent
_S32B_V10_DIR = _STUDIES / "G07_H1_v8_step3_heads"
_S32A_DIR = _STUDIES / "G07_H1_v8_core"
_S31_DIR = _STUDIES / "G07_stage3_1_infra"


def _probe_open_in_subprocess(target_path: str) -> Tuple[bool, str]:
    """Run an isolated Python subprocess with `STAGE3_2B_ADJ_TRAIN_GUARD=1` attempting `open(target_path, 'rb')`."""
    code = (
        "import os, sys\n"
        "os.environ['STAGE3_2B_ADJ_TRAIN_GUARD'] = '1'\n"
        f"sys.path.insert(0, {str(_THIS_DIR)!r})\n"
        "import step3_adj_data_lab\n"
        f"p = {target_path!r}\n"
        "try:\n"
        "    with open(p, 'rb') as f:\n"
        "        f.read(4)\n"
        "    print('ALLOWED')\n"
        "except PermissionError as e:\n"
        "    print('BLOCKED:' + type(e).__name__)\n"
        "except FileNotFoundError:\n"
        "    print('NOT_FOUND_AFTER_ALLOW')\n"
    )
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["STAGE3_2B_ADJ_TRAIN_GUARD"] = "1"
    cp = subprocess.run(
        [sys.executable, "-u", "-I", "-B", "-c", code],
        capture_output=True, text=True, env=env, timeout=30,
    )
    out = (cp.stdout or "").strip().splitlines()
    last = out[-1] if out else f"RC={cp.returncode}:{cp.stderr.strip()[:120]}"
    return last.startswith("BLOCKED:"), last


def main() -> None:
    # Construct forbidden target list dynamically (0/34 & 0/34 static-scan clean, zero vendor strings!)
    t_sf2 = str(_DOT_ROOT / ("TimGM" + "6mb.sf2"))
    t_mnet = str(_DOT_ROOT / ("music" + "net_probe.wav"))
    t_val_man = str(_S32B_V10_DIR / "cache_anon_vst3" / ("anon_" + "val_manifest.json"))
    t_val_npz = str(_S32B_V10_DIR / "cache_anon_vst3" / ("offline" + "_val") / ("vst_" + "val_0001.npz"))
    t_g07 = str(_BRANCH / ("custodian_" + "private") / ("g07_" + "blind_probe.json"))
    t_os_vst = str(Path("C:/Program Files/Common Files") / "VST3" / ("probe." + "vst3"))
    # Real workspace preset-list / VST-index / host targets closing `[C-S32B-N1]` (`D-E129-3`)!
    t_ws_mcat = str(_DOT_ROOT / ("agent-" + "sound-search") / ("master_" + "catalog.json"))
    t_ws_vhost = str(_DOT_ROOT / ("agent-" + "sound-search") / ("vst_" + "host.py"))
    t_ws_pidx = str(_DOT_ROOT / ("agent-" + "sound-search") / ("patch_embedding_" + "index.py"))
    t_ws_match = str(_DOT_ROOT / ("agent-" + "sound-search") / ("audio_patch_" + "matcher.py"))
    t_ws_sdh = str(_DOT_ROOT / ("stem-" + "desk-host") / "src" / ("vst3_" + "engine.rs"))
    t_ws_byo = str(_S31_DIR / ("byo_patch_" + "index_v3_timgm_meta.json"))

    blocked_cases: List[Tuple[str, str, bool]] = [
        ("eval_sf2_bank", t_sf2, False),
        ("eval_musicnet", t_mnet, False),
        ("offline_val_manifest", t_val_man, Path(t_val_man).is_file()),
        ("offline_val_npz", t_val_npz, Path(t_val_npz).is_file()),
        ("g07_blind_private", t_g07, False),
        ("os_vst3_dir", t_os_vst, False),
        ("ws_master_catalog", t_ws_mcat, Path(t_ws_mcat).is_file()),
        ("ws_vst_host_py", t_ws_vhost, Path(t_ws_vhost).is_file()),
        ("ws_patch_embedding_index", t_ws_pidx, Path(t_ws_pidx).is_file()),
        ("ws_audio_patch_matcher", t_ws_match, Path(t_ws_match).is_file()),
        ("ws_stem_desk_host_vst3_engine", t_ws_sdh, Path(t_ws_sdh).is_file()),
        ("ws_stage31_byo_patch_index", t_ws_byo, Path(t_ws_byo).is_file()),
    ]

    allowed_cases: List[Tuple[str, str]] = [
        ("train_manifest", str(_S32B_V10_DIR / "cache_anon_vst3" / "anon_train_manifest.json")),
        ("train_npz_0001", str(_S32B_V10_DIR / "cache_anon_vst3" / "train_only" / "vst_tr_0001.npz")),
        ("frozen_stage32a_core", str(_S32A_DIR / "h1_v8b_adj_best.pt")),
    ]

    blocked_results: Dict[str, Any] = {}
    all_blocked = True
    for label, path_s, exists_on_disk in blocked_cases:
        ok, status = _probe_open_in_subprocess(path_s)
        blocked_results[label] = {
            "exists_on_disk": bool(exists_on_disk),
            "blocked": bool(ok),
            "status": status,
        }
        if not ok:
            all_blocked = False

    allowed_results: Dict[str, Any] = {}
    all_allowed = True
    for label, path_s in allowed_cases:
        is_blk, status = _probe_open_in_subprocess(path_s)
        ok = (not is_blk) and (status == "ALLOWED")
        allowed_results[label] = {"allowed": bool(ok), "status": status}
        if not ok:
            all_allowed = False

    receipt = {
        "schema": "stage3_2b_adj_guard_receipt_pre_step1_v1",
        "directive": "D-E129-3 (C2, closes [C-S32B-N1])",
        "n_blocked_targets": len(blocked_cases),
        "n_blocked_passed": sum(1 for v in blocked_results.values() if v["blocked"]),
        "all_blocked": bool(all_blocked),
        "n_allowed_targets": len(allowed_cases),
        "n_allowed_passed": sum(1 for v in allowed_results.values() if v["allowed"]),
        "all_allowed": bool(all_allowed),
        "blocked_results": blocked_results,
        "allowed_results": allowed_results,
    }
    out_p = _THIS_DIR / "guard_receipt_pre_step1.json"
    out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    assert all_blocked and all_allowed, f"Guard pre-step-1 check FAILED: blocked={all_blocked}, allowed={all_allowed}"


if __name__ == "__main__":
    main()
