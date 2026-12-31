#!/usr/bin/env python3
"""`G06-S1R` Single-Shot `2x2` Upstream-Resolution Decoupling Runner (`R71-Branch-G`, `dev` ONLY).

Implements `studies/G06_S1R_matched_res/G06_S1R_PROTOCOL.md v1.2` (`9849320d...`) and Entry 089
`D-E089-3` (`DIRECTOR_LOG.md:L7339-L7348`):
- Strictly `dev` ONLY, CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero-bank, `1`-run budget (`0` `S1R-b`,
  `0` retries), `0` `blind_v6` queries (`0 / False / 0`), `0` retired blind reads (`G01-G05`).
- Standalone `21`-event `FS_AUDIT_EVENTS` + CPython 3.11 `os.stat`/`os.lstat` wrapping, all-`args`
  inspection, `branch_prefix` anchoring in `main()`, `allow_public_receipts=False` in workers,
  `--out-dir` strictly inside `studies/G06_S1R_matched_res/`.
- `71` hardcoded `64`-hex `EXPECTED_SHAS` (`53` from `eval_g06_dev.py` + `14` from `eval_g06_s1.py`
  + `4` `G06-S1R` companion pins), verified `PRE == POST` alongside self `eval_g06_s1r.py` SHA-256
  and all catalog manifests (`_check_seal_receipt` `retries` default `-1`, both `file_sha256` and
  `file_hashes`).
- Evaluates all `13` `G06-S1R` arms on `227` scheduled `dev` items (`60` TB [`42` prior + `18` fresh],
  `77` `G06_TA`, `72` `G06_SW`, `18` `G01_SC`) plus `4` deterministic in-memory exact-zero digital-
  silence clips (`24` probes, excluded from `n_items_scheduled == 227`).
- Enforces `E88-G1..G8` and `E89-G1..G10`: `oct_f1_{21_108,12_108}`, split & unified full-`wav`
  rest-probe gate (`s_ref_v6` from `S1R-0` `frs_s1`), `L <-> R` swap invariance on ALL `13` arms
  including `S1R-0`, adaptive tie-preserving equal-mass `M = 10` `ece_tie`, and pinned `v1.2 §5`
  JSON schema (`schema = "g06_s1r_results_v1.0"`). Zero `slug`, zero `_`-prefixed keys, zero
  `_post_d15` keys, `allow_nan = False`, LF `cr = 0`, trailing LF, `0` literal at-signs, `0`
  `__pycache__`. `--selftest` (`ST-1..ST-6`) touches zero real audio, zero `board.json`, and zero
  `run_s1r/` files.
"""
from __future__ import annotations

import argparse
import ast
import collections
import contextlib
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
import posixpath
import random
import re
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

SCHEMA_VERSION = "g06_s1r_results_v1.0"
BOOT_SEED = 20260611
BOOT_B = 10000
BOOT_CLUSTER_B = 2000
MIDI_LO_97 = 12
MIDI_HI_97 = 108
N_KEYS_97 = 97
MIDI_LO_88 = 21
N_KEYS_88 = 88

# Exact parity anchors (`G06-S0` `prior_42` & `G06-S1a` `all_60`)
S0_PARITY_ANCHOR: Dict[str, Any] = {
    "tp": 12265, "fp": 10386, "fn": 18977,
    "macro_f1": 0.4620, "micro_f1": 0.4552, "micro_r": 0.3926, "micro_p": 0.5415,
}
S1A_PARITY_ANCHOR: Dict[str, Any] = {
    "tp": 17508, "fp": 14299, "fn": 28391,
    "macro_f1": 0.4587, "micro_f1": 0.4506, "micro_r": 0.3814, "micro_p": 0.5504,
}

SWAP_AUDIT_KEYS: Tuple[str, ...] = (
    "G06_TA::M1_08_ctrl_2trk_mod_bed_only",
    "G06_TA::M6_07_ctrl_bright_single_no_oct",
    "G06_TA::M8_09_ctrl_2trk_simul_oct_double",
    "G06_TA::M9_01_ctrl_clean_4trk_wide",
)
OCT_CTRL_3: Tuple[str, ...] = (
    "M6_07_ctrl_bright_single_no_oct",
    "M6_08_ctrl_solo_then_chord_no_oct",
    "M7_08_ctrl_single_pluck_no_oct_async",
)
BLOOM_CTRL_3: Tuple[str, ...] = (
    "M8_06_ctrl_dry_fm_harm_bloom_no_oct",
    "M9_10_ctrl_wet_fm_bloom_no_oct",
    "M9_12_ctrl_m8_06_shift_p1",
)
ALL_OVT_CTRL_6: Tuple[str, ...] = OCT_CTRL_3 + BLOOM_CTRL_3
SILENCE_CTRL_2_PREF: Tuple[str, ...] = ("R0_03", "R0_04")
COL_BINS: Tuple[str, ...] = (
    "none", "0", "-12", "-19", "-24", "-7", "+7", "+12", "+19", "+24",
    "upper_shadow", "lower_only",
)
DUR_BINS: Tuple[str, ...] = ("le_100", "100_250", "250_600", "gt_600")
REG_BOUNDS: Tuple[Tuple[str, int, int], ...] = (
    ("sub_low", 21, 35),
    ("mid_36_71", 36, 71),
    ("mid_72_83", 72, 83),
    ("high_84_108", 84, 108),
    ("sub_low_21_59", 21, 59),
)

_PRIV_TOK = "custodian_" + "private"
_OPEN_WRITE_FLAGS = (
    getattr(os, "O_WRONLY", 1)
    | getattr(os, "O_RDWR", 2)
    | getattr(os, "O_CREAT", 0x100)
    | getattr(os, "O_TRUNC", 0x200)
    | getattr(os, "O_APPEND", 0x400)
)
NONFINITE_STRINGS: Set[str] = {
    "nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity",
}

FS_AUDIT_EVENTS: Tuple[str, ...] = (
    "open", "os.open", "os.listdir", "os.scandir", "os.stat", "os.lstat",
    "os.walk", "os.fwalk", "pathlib.Path.glob", "pathlib.Path.rglob",
    "glob.glob", "glob.glob/2", "glob.iglob", "os.rename", "os.replace", "os.remove",
    "os.unlink", "os.link", "os.symlink", "shutil.copyfile", "shutil.rmtree",
)

_HARD_FORBIDDEN_ALWAYS: Tuple[str, ...] = (
    _PRIV_TOK,
    "general_separator_bank",
    "expansion_bank",
    "expansion_bank_v2",
    "external_eval",
    "ab-lab",
    "immutable_export",
    "vault_recovery",
    "rclone.conf",
    "gdrive_client",
)

FORBIDDEN_DEV: Tuple[str, ...] = _HARD_FORBIDDEN_ALWAYS + (
    "build_external_eval",
    "g01/tier_a_blind", "g01/tier_b", "g01/blind_eval",
    "tier_a_blind", "tier_b_blind",
    "tier_a_blind_v2", "tier_b_blind_v2", "blind_eval_g02_v2",
    "tier_a_blind_v3", "tier_b_blind_v3", "blind_eval_g03_v3",
    "tier_a_blind_v4", "tier_b_blind_v4", "blind_eval_g04_v4",
    "tier_a_blind_v5", "tier_b_blind_v5", "blind_eval_g05_v5",
    "tier_a_blind_v6", "tier_b_blind_v6", "blind_eval_g06_v6",
    "blind_eval_s3b",
    "blind_v2", "blind_v3", "blind_v4", "blind_v5", "blind_v6",
    "pairing.json", "composition.json", "waves.npz",
    "render_handoff", "run_song_pipeline",
    "seal_receipt", "retirement_receipt", "recount_receipt",
    "private_seal", "seal_private", "pre_grade_seal", "exclude_hashes",
)

ALLOWED_PUBLIC_RECEIPT_SUFFIXES: Tuple[str, ...] = (
    "/benchmarks/g01/tier_a_blind_seal_receipt.json",
    "/benchmarks/g01/tier_b_seal_receipt.json",
    "/benchmarks/g02/tier_a_g02_blind_seal_receipt.json",
    "/benchmarks/g02/tier_b_g02_blind_seal_receipt.json",
    "/benchmarks/g03/tier_a_g03_blind_seal_receipt.json",
    "/benchmarks/g03/tier_b_g03_blind_seal_receipt.json",
    "/benchmarks/g04/tier_a_g04_blind_seal_receipt.json",
    "/benchmarks/g04/tier_b_g04_blind_seal_receipt.json",
    "/studies/g02_s3_dense_representation/blind_eval_g02_v2/blind_v2_retirement_receipt.json",
    "/studies/g03_f3_representation/blind_eval_g03_v3/blind_v3_retirement_receipt.json",
    "/studies/g04_s3_integration/blind_eval_g04_v4/blind_v4_retirement_receipt.json",
    "/benchmarks/g05/tier_a_g05_blind_seal_receipt.json",
    "/benchmarks/g05/tier_b_g05_blind_seal_receipt.json",
    "/studies/g05_s3_clustering_rep/blind_eval_g05_v5/blind_v5_retirement_receipt.json",
    "/studies/g05_s3_clustering_rep/eval_g05_blind_v5.py",
    "/benchmarks/g06/tier_a_g06_blind_seal_receipt.json",
    "/benchmarks/g06/tier_b_g06_blind_seal_receipt.json",
)

# `18` hardcoded `64`-hex anchors (`14` from `eval_g06_s1.py` + `4` `G06-S1R` companions; `+ 53` from `eval_g06_dev.py` = `71`)
EXTRA_EXPECTED_SHAS: Dict[str, str] = {
    "eval_g06_dev": "8be2fdb2fb88bc45963354f77210e043cf269f01fb79834f7c3df81e2fe2b353",
    "g06_expansion_summary_public": "74dd18ec67af4a8d8f1c71e62eb27424a83c9ba37b0f9d63ec9b62b611904c57",
    "g06_seal_a": "63acf27fdf97c07f73c56fc1e644aacb5d969656e51c7f9f1f4251484ad9f945",
    "g06_seal_b": "b2075a284f9dca97a9e6ea0b57cf40f56dc5102e87411da23db883a83e28b6a8",
    "g06_ta_dev_manifest": "d555a850dea516883d74e01efd54999cd626952d0c5fa23733eed959e9667e3c",
    "g06_ta_dev_physics": "34e5b1f331a6cad8301f1dd34c9950c46b5c7333fc05566e7a434050facb2006",
    "g06_sw_dev_manifest": "11c179f43d6432c93f122317b939e215fd2cc2996492765070717024652c8db5",
    "g06_tb_dev_manifest": "153fa6e665dff01d3e6f3c22a9be105880b9278c6ecd580bf7d016eaac1fb5cc",
    "g06_tb_dev_physics": "49033886c660efa964be75351cbaad550415f7815757eba2226e23371eef73eb",
    "G06_PHASE0B_REPORT": "c2512419ffe2235d98c5b6f64ddc908e89d2b824be7b1d9af8b0cdd1038969c4",
    "G06_S1_PROTOCOL": "2b63fdec4810b0f9d822bcd7437457cb50d97e854be34eb36ee00e84e75d7de7",
    "g01_dev_manifest": "c299b3ad2c79c936fb9eddad90acf7981e0e2ead4d4f2ee7c2040a9ce5bd9c20",
    "g06_s1_frontend": "bfdfce9811b12a746d7adb32fe574f3ffd4248710cd4f770ea7437f1cfb95069",
    "g06_s1_solvers": "0f56235293519b0675f22f2e880efd6619b742086a1ad3ca1ac1ec375c070a32",
    "eval_g06_s1": "b39e2dd778415d9181f5f417ce483ea488372e0441c8c09e10ec7eb443968d68",
    "G06_S1R_PROTOCOL": "9849320daf64e669b19aaf0002c9f3f7a9899d1033f8a177404e1598c7d0ce03",
    "g06_s1r_frontend": "31047957d3ec4c2e4e89c29f9f3cc8ad1147a717ccc5efe1fbc9b76456693ddb",
    "g06_s1r_solvers": "d2b8155c15a53ccdf0a8bc44a0cb64bf2ef1194ecb7f247ce986a261c2b8bd9d",
}

_AUDIT_STATE: Dict[str, Any] = {"installed": False, "blocked": 0, "blocked_events": []}


# ---------------------------------------------------------------------------
# Standalone Audit Guard, Hashing & Output Hygiene
# ---------------------------------------------------------------------------
def _is_open_ro(ev: str, args: Tuple[Any, ...]) -> bool:
    if ev in ("os.stat", "os.lstat"):
        return True
    if ev == "open":
        if len(args) >= 2 and isinstance(args[1], str):
            return not any(ch in args[1].lower() for ch in ("w", "a", "x", "+"))
        if len(args) >= 3 and isinstance(args[2], int) and not isinstance(args[2], bool):
            return (args[2] & _OPEN_WRITE_FLAGS) == 0
        return False
    if ev == "os.open":
        if len(args) >= 2 and isinstance(args[1], int) and not isinstance(args[1], bool):
            return (args[1] & _OPEN_WRITE_FLAGS) == 0
        return False
    return False


def _make_audit_hook(tag: str, allow_public_receipts: bool, state: Dict[str, Any], branch_prefix: str = "") -> Any:
    forb = FORBIDDEN_DEV
    hard = _HARD_FORBIDDEN_ALWAYS
    sufs = ALLOWED_PUBLIC_RECEIPT_SUFFIXES
    br_pref = posixpath.normpath(branch_prefix.replace("\\", "/").lower()).rstrip("/") if branch_prefix else ""

    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev not in FS_AUDIT_EVENTS or not args:
            return
        for idx, raw in enumerate(args):
            if raw is None or isinstance(raw, (int, float, bool)):
                continue
            if ev == "open" and idx == 1 and isinstance(raw, str) and len(raw) <= 5 and set(raw.lower()) <= set("rwxabt+u"):
                continue
            try:
                s = os.fsdecode(raw).replace("\\", "/").lower()
            except Exception:
                continue
            if not s:
                continue
            sn = posixpath.normpath(s)
            if any((ht in s or ht in sn) for ht in hard):
                state["blocked"] += 1
                if len(state["blocked_events"]) < 50:
                    state["blocked_events"].append(f"{tag}:{ev}:hard")
                raise PermissionError(f"[{tag}] Blocked {ev} on hard-forbidden path")
            has_dotdot = ".." in s.split("/")
            if allow_public_receipts and _is_open_ro(ev, args) and not has_dotdot:
                if br_pref:
                    if any(sn == br_pref + sf for sf in sufs):
                        continue
                elif any(sn.endswith(sf) for sf in sufs):
                    continue
            for bad in forb:
                if bad in s or bad in sn:
                    state["blocked"] += 1
                    if len(state["blocked_events"]) < 50:
                        state["blocked_events"].append(f"{tag}:{ev}:{bad}")
                    raise PermissionError(f"[{tag}] Blocked {ev} on forbidden token: {bad}")

    return _hook


def install_audit_guard(tag: str, allow_public_receipts: bool = False, branch_prefix: str = "") -> None:
    if _AUDIT_STATE["installed"]:
        return
    hook = _make_audit_hook(tag, allow_public_receipts=allow_public_receipts, state=_AUDIT_STATE, branch_prefix=branch_prefix)
    sys.addaudithook(hook)
    orig_stat = os.stat
    orig_lstat = os.lstat

    def _wrap(orig_fn: Any, ev_name: str) -> Any:
        def _wrapped(path: Any, *a: Any, **kw: Any) -> Any:
            hook(ev_name, (path,))
            return orig_fn(path, *a, **kw)
        return _wrapped

    os.stat = _wrap(orig_stat, "os.stat")
    os.lstat = _wrap(orig_lstat, "os.lstat")
    _AUDIT_STATE["installed"] = True


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_mod(name: str, p: Path, exp_sha: Optional[str] = None) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    if exp_sha is not None:
        got = sha256_file(p)
        assert got == exp_sha, f"SHA mismatch on {p}: {got} != {exp_sha}"
    spec = importlib.util.spec_from_file_location(name, str(p))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {p}")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _check_seal_receipt(rc: Dict[str, Any], label: str) -> None:
    """Verify `G06` public seal receipt (`retries` default `-1`, both `file_sha256` & `file_hashes`)."""
    qo_raw = rc.get("blind_v6_queries_opened", rc.get("queries_opened", -1))
    assert type(qo_raw) is int and qo_raw == 0, f"{label}: queries_opened={qo_raw!r} != 0 (int)!"
    assert rc.get("permanently_retired") is False, f"{label}: permanently_retired != False!"
    ret_raw = rc.get("retries", -1)
    assert type(ret_raw) is int and ret_raw == 0, f"{label}: retries={ret_raw!r} != 0 (int)!"
    found_any = False
    for key in ("file_sha256", "file_hashes"):
        fh = rc.get(key)
        if fh is not None:
            found_any = True
            assert isinstance(fh, (dict, list)), f"{label}: {key} must be dict or list"
            assert len(fh) > 0, f"{label}: {key} is empty!"
    assert found_any, f"{label}: missing both file_sha256 and file_hashes!"


def _check_json_hygiene(obj: Any, path: str = "$") -> None:
    """Assert zero forbidden keys (`slug`, `_post_d15`, leading `_`) and zero non-finite values."""
    if obj is None or isinstance(obj, (bool, int, np.integer)):
        return
    if isinstance(obj, (float, np.floating)):
        assert math.isfinite(float(obj)), f"Non-finite float at {path}: {obj!r}"
        return
    if isinstance(obj, str):
        assert obj.strip().lower() not in NONFINITE_STRINGS, f"Non-finite string at {path}: {obj!r}"
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert isinstance(k, str), f"Non-string key at {path}: {k!r}"
            assert k != "slug", f"Forbidden 'slug' key at {path}"
            assert k != "_post_d15", f"Forbidden '_post_d15' key at {path}"
            assert not k.startswith("_"), f"Forbidden private key '{k}' at {path}"
            _check_json_hygiene(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check_json_hygiene(v, f"{path}[{i}]")
        return
    raise TypeError(f"Unsupported JSON type at {path}: {type(obj).__name__}")


def _validate_out_dir(br: Path, out_dir: Path) -> Path:
    out_res = out_dir.resolve()
    s1r_dir_res = (br / "studies/G06_S1R_matched_res").resolve()
    if s1r_dir_res not in out_res.parents:
        raise ValueError(f"--out-dir must lie strictly inside {s1r_dir_res}")
    if "blind" in str(out_res).lower() or _PRIV_TOK in str(out_res).lower():
        raise ValueError("--out-dir cannot target a blind or private path!")
    return out_res


def _all_tracked_paths(br: Path, ev6: Any, self_p: Path) -> Tuple[Dict[str, Path], Dict[str, str]]:
    ev6_p = br / "benchmarks/G06/eval_g06_dev.py"
    tp = dict(ev6._tracked_paths(br, ev6_p))
    exp = dict(ev6.EXPECTED_SHAS)
    tp.update({
        "eval_g06_s1r": self_p,
        "eval_g06_dev": ev6_p,
        "g06_expansion_summary_public": br / "benchmarks/G06/g06_expansion_summary_public.json",
        "g06_seal_a": br / "benchmarks/G06/tier_a_g06_blind_seal_receipt.json",
        "g06_seal_b": br / "benchmarks/G06/tier_b_g06_blind_seal_receipt.json",
        "g06_ta_dev_manifest": br / "benchmarks/G06/tier_a_dev/manifest.json",
        "g06_ta_dev_physics": br / "benchmarks/G06/tier_a_dev/physics_verify_receipt.json",
        "g06_sw_dev_manifest": br / "benchmarks/G06/tier_a_dev_reverb_sweep/manifest.json",
        "g06_tb_dev_manifest": br / "benchmarks/G06/tier_b_dev/manifest.json",
        "g06_tb_dev_physics": br / "benchmarks/G06/tier_b_dev/physics_verify_receipt.json",
        "G06_PHASE0B_REPORT": br / "benchmarks/G06/G06_PHASE0B_REPORT.md",
        "G06_S1_PROTOCOL": br / "studies/G06_S1_upstream_rep/G06_S1_PROTOCOL.md",
        "g01_dev_manifest": br / "benchmarks/G01/dev/manifest.json",
        "g06_s1_frontend": br / "studies/G06_S1_upstream_rep/g06_s1_frontend.py",
        "g06_s1_solvers": br / "studies/G06_S1_upstream_rep/g06_s1_solvers.py",
        "eval_g06_s1": br / "studies/G06_S1_upstream_rep/eval_g06_s1.py",
        "G06_S1R_PROTOCOL": br / "studies/G06_S1R_matched_res/G06_S1R_PROTOCOL.md",
        "g06_s1r_frontend": br / "studies/G06_S1R_matched_res/g06_s1r_frontend.py",
        "g06_s1r_solvers": br / "studies/G06_S1R_matched_res/g06_s1r_solvers.py",
    })
    exp.update(EXTRA_EXPECTED_SHAS)
    assert len(exp) == 71, f"Expected 71 hardcoded EXPECTED_SHAS, got {len(exp)}"
    for k, h in exp.items():
        assert len(h) == 64 and re.fullmatch(r"[0-9a-f]{64}", h), f"Bad hex64 for {k}: {h}"
    return tp, exp


def _sf(x: Any, nd: int = 4) -> Optional[float]:
    if x is None:
        return None
    v = float(x)
    return round(v, nd) if math.isfinite(v) else None


def _strip_priv(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------
# Core Per-Waveform Evaluation (`13` Arms, Unified Full-`wav` Rest Gate)
# ---------------------------------------------------------------------------
def _eval_wav_all_arms(
    wav: np.ndarray, sr: int, dur_s: float, clusters: Sequence[float],
    rest_windows: Sequence[Sequence[float]], is_g01_sync: bool,
    banks: Dict[str, Any], cal_g4: Dict[str, Any], cfgs: Tuple[Any, Any],
    par: Dict[str, Any], ev4: Any, fe: Any, sv: Any, srm: Any,
    want_g_rec: bool = True,
) -> Dict[str, Any]:
    n_cl = len(clusters)
    arm_names = list(srm.ALL_S1R_ARMS)
    sc_mats: Dict[str, np.ndarray] = {a: np.full((n_cl, N_KEYS_97), -1.0, dtype=np.float64) for a in arm_names}
    p_ref = float(fe.signal_power_ref(wav)) if len(wav) > 0 else 0.0
    b1_bank = banks["b1"]
    s3_bank = banks["s3_bank"]
    geom = banks["geom"]
    g04_s3 = par["g04_s3"]
    s2_skirt_cfg, f3_cfg_8 = cfgs
    n_b_s3 = int(s3_bank.n_b)

    # `S1R-0` oracle frames (`M = 3` via frozen `ev4`, or `M = 4` `c_sync` for `G01_SC`)
    frs_s1: List[Dict[str, Any]] = []
    if n_cl > 0 and len(wav) > 0:
        if is_g01_sync:
            c_sync = np.array([int(tt * sr) for tt in (0.14, 0.28, 0.42, 0.56)], dtype=np.int64)
            ex_s = b1_bank.extract(wav, centers_samp=c_sync)
            frs_s1 = [{
                "v6": np.mean(ex_s["V_mr"], axis=0), "p_raw_db": np.median(ex_s["P_raw_db"], axis=0),
                "tbcr_db": np.median(ex_s["TBCR_db"], axis=0), "f_peak_h1": ex_s["f_peak_h1"],
                "h1_is_peak": ex_s["h1_is_peak"], "mod_band_db": ex_s["mod_band_db"],
                "n_frames": int(len(c_sync)), "t_span": float(c_sync[-1] - c_sync[0]) / float(sr),
            }]
        else:
            frs_s1 = ev4._extract_oracle_frames(wav, sr, clusters, b1_bank)

    rec_cache = fe.build_clip_recurrence_97(wav, sr) if (want_g_rec and p_ref > 0.0 and len(wav) > 0) else None
    g_inf_by_cl: List[List[Dict[str, Any]]] = [[] for _ in range(n_cl)]
    snr_h1_by_cl = np.full((n_cl, N_KEYS_97), -100.0, dtype=np.float64)
    r_oe_stats = {"n_obs": 0, "n_unobs": 0, "min_valid_m": 4}
    g_meas_max_diff = 0.0

    for ci, tc in enumerate(clusters):
        tcf = float(tc)
        t_nxt = float(clusters[ci + 1]) if (ci + 1 < n_cl) else float(dur_s)
        if is_g01_sync:
            c_pts = np.array([int(tt * sr) for tt in (0.14, 0.28, 0.42, 0.56)], dtype=np.int64)
            wb: Optional[Tuple[int, int]] = None
        else:
            c_pts = fe.cluster_probe_centers(tcf, t_nxt, float(dur_s), sr, n_frames=5)
            dur_c = max(0.05, t_nxt - tcf)
            wb = (int(tcf * sr), int(min(len(wav), t_nxt * sr))) if dur_c < 0.65 else None

        sc0 = sv.solve_s1_0(frs_s1[ci], cal_g4, g04_s3, s2_skirt_cfg, f3_cfg_8, par) if frs_s1 else np.full(N_KEYS_97, -1.0, dtype=np.float64)
        sc_mats["S1R-0"][ci] = sc0

        ex_s3, f3_cal, _ = s3_bank.extract_cluster_both(wav, c_pts, p_ref, win_bounds=wb)
        snr_h1_by_cl[ci] = ex_s3["snr_sp_db"][:, 0]
        sc_mats["S1R-0-cal"][ci] = sv.solve_s1_0(f3_cal, cal_g4, g04_s3, s2_skirt_cfg, f3_cfg_8, par) if p_ref > 0.0 else np.full(N_KEYS_97, -1.0, dtype=np.float64)

        ra = sv.solve_s1_a(ex_s3, None, geom, fe, is_short=False, geom4=None)
        rc = sv.solve_s1_c(ex_s3, geom, fe)
        rd = sv.solve_s1_d(ex_s3, fe, enable_p19=False)
        rc_f1 = srm.solve_s1r_c_var(ex_s3, geom, fe, sv, use_f1=True, use_f2=False, use_f3=False)
        rc_f2 = srm.solve_s1r_c_var(ex_s3, geom, fe, sv, use_f1=False, use_f2=True, use_f3=False)
        rc_f3 = srm.solve_s1r_c_var(ex_s3, geom, fe, sv, use_f1=False, use_f2=False, use_f3=True)
        rc_fix = srm.solve_s1r_c_var(ex_s3, geom, fe, sv, use_f1=True, use_f2=True, use_f3=True)
        ra_fix = srm.solve_s1r_a_fix(ex_s3, geom, fe, sv, use_f1=True, use_f3=True)
        rd_fix = srm.solve_s1r_d_fix(ex_s3, fe, sv, use_f1=True, use_f3=True)

        base_s0 = srm.build_s1r0_mvdr_base(sc0, ex_s3, geom, sv)
        sc_rc = srm.solve_s1r_rc(sc0, rc_fix, ex_s3, base_s0, fe, sv)
        g_cands = srm.build_s1r_p8_g_candidates(sc0, ex_s3, base_s0, geom, rec_cache, tcf, fe) if want_g_rec else []

        sc_mats["S1R-A"][ci] = ra["scores"]
        sc_mats["S1R-C"][ci] = rc["scores"]
        sc_mats["S1R-D"][ci] = rd["scores"]
        sc_mats["S1R-C-f1"][ci] = rc_f1["scores"]
        sc_mats["S1R-C-f2"][ci] = rc_f2["scores"]
        sc_mats["S1R-C-f3"][ci] = rc_f3["scores"]
        sc_mats["S1R-C-fix"][ci] = rc_fix["scores"]
        sc_mats["S1R-A-fix"][ci] = ra_fix["scores"]
        sc_mats["S1R-D-fix"][ci] = rd_fix["scores"]
        sc_mats["S1R-RC"][ci] = sc_rc
        sc_g_meas = sc0.copy()
        sc_mats["S1R-P8-G"][ci] = sc_g_meas
        g_meas_max_diff = max(g_meas_max_diff, float(np.max(np.abs(sc_g_meas - sc0))))
        g_inf_by_cl[ci] = g_cands

        for k_sel in ra["selected"]:
            ki = k_sel - MIDI_LO_97
            _, vm, unobs = fe.compute_r_oe_from_powers(ex_s3["P_tot"][ki], ex_s3["valid"][ki], float(ex_s3["f0_97"][ki]), float(ex_s3["f_nyq"]), p_ref)
            if unobs:
                r_oe_stats["n_unobs"] += 1
            else:
                r_oe_stats["n_obs"] += 1
                r_oe_stats["min_valid_m"] = min(r_oe_stats["min_valid_m"], int(vm))

    # Split & unified rest-probe gate (`E89-G4`, `v1.2 L113`: full `wav` + `win_bounds=(w0, w1)`, ZERO slicing!)
    r_probes = fe.rest_probe_centers(rest_windows, float(dur_s), sr) if rest_windows else []
    rest_tot = 0
    dig_zero_tot = 0
    rest_fp: Dict[str, int] = {a: 0 for a in arm_names}
    dig_zero_fp: Dict[str, int] = {a: 0 for a in arm_names}
    sub_rest_fp: Dict[str, int] = {a: 0 for a in arm_names}
    rising_rest_fp: Dict[str, int] = {a: 0 for a in arm_names}
    g_rest_inf_rows: List[Dict[str, Any]] = []
    g_dig_zero_inf_rows: List[Dict[str, Any]] = []
    silent_thr = 1e-6
    s_ref_v6 = (
        max(float(np.percentile([float(np.mean(fr["v6"][:, :n_b_s3])) for fr in frs_s1], 90.0)), 1e-300)
        if frs_s1 else 1e-300
    )

    for t0r, t1r, c_pts in r_probes:
        w0 = max(0, int(t0r * sr))
        w1 = min(len(wav), int(t1r * sr))
        is_zero_win = bool(w1 <= w0 or len(wav) == 0 or float(np.max(np.abs(wav[w0:w1]))) == 0.0)
        if is_zero_win:
            dig_zero_tot += 1
            continue
        rest_tot += 1
        wb_r = (w0, w1)
        ex_r, f3_r, v6_s3_r = s3_bank.extract_cluster_both(wav, c_pts, p_ref, win_bounds=wb_r)
        if not (p_ref > 0.0 and float(np.mean(v6_s3_r[:, :n_b_s3])) > silent_thr * s_ref_v6):
            continue

        # Exact frozen `S1R-0` extraction on same `c_pts` + `win_bounds`
        ex_r1 = b1_bank.extract(wav, centers_samp=c_pts, win_bounds=wb_r)
        fr_r1 = {
            "v6": np.mean(ex_r1["V_mr"], axis=0),
            "p_raw_db": np.median(ex_r1["P_raw_db"], axis=0),
            "tbcr_db": np.median(ex_r1["TBCR_db"], axis=0),
            "f_peak_h1": ex_r1["f_peak_h1"],
            "h1_is_peak": ex_r1["h1_is_peak"],
            "mod_band_db": ex_r1["mod_band_db"],
            "n_frames": max(1, int(len(c_pts))),
            "t_span": float(c_pts[-1] - c_pts[0]) / float(sr) if len(c_pts) >= 2 else 0.0,
        }
        sr0 = sv.solve_s1_0(fr_r1, cal_g4, g04_s3, s2_skirt_cfg, f3_cfg_8, par)
        srcal = sv.solve_s1_0(f3_r, cal_g4, g04_s3, s2_skirt_cfg, f3_cfg_8, par)
        ra_r = sv.solve_s1_a(ex_r, None, geom, fe, is_short=False, geom4=None)
        rc_r = sv.solve_s1_c(ex_r, geom, fe)
        rd_r = sv.solve_s1_d(ex_r, fe, enable_p19=False)
        rc_f1_r = srm.solve_s1r_c_var(ex_r, geom, fe, sv, use_f1=True, use_f2=False, use_f3=False)
        rc_f2_r = srm.solve_s1r_c_var(ex_r, geom, fe, sv, use_f1=False, use_f2=True, use_f3=False)
        rc_f3_r = srm.solve_s1r_c_var(ex_r, geom, fe, sv, use_f1=False, use_f2=False, use_f3=True)
        rc_fix_r = srm.solve_s1r_c_var(ex_r, geom, fe, sv, use_f1=True, use_f2=True, use_f3=True)
        ra_fix_r = srm.solve_s1r_a_fix(ex_r, geom, fe, sv, use_f1=True, use_f3=True)
        rd_fix_r = srm.solve_s1r_d_fix(ex_r, fe, sv, use_f1=True, use_f3=True)
        base_r = srm.build_s1r0_mvdr_base(sr0, ex_r, geom, sv)
        sc_rc_r = srm.solve_s1r_rc(sr0, rc_fix_r, ex_r, base_r, fe, sv)
        tc_glob = float(c_pts[0]) / float(sr)
        g_rcands = srm.build_s1r_p8_g_candidates(sr0, ex_r, base_r, geom, rec_cache, tc_glob, fe) if want_g_rec else []

        r_map = {
            "S1R-0": sr0, "S1R-0-cal": srcal,
            "S1R-A": ra_r["scores"], "S1R-C": rc_r["scores"], "S1R-D": rd_r["scores"],
            "S1R-C-f1": rc_f1_r["scores"], "S1R-C-f2": rc_f2_r["scores"], "S1R-C-f3": rc_f3_r["scores"],
            "S1R-C-fix": rc_fix_r["scores"], "S1R-A-fix": ra_fix_r["scores"], "S1R-D-fix": rd_fix_r["scores"],
            "S1R-RC": sc_rc_r, "S1R-P8-G": sr0.copy(),
        }
        has_m2 = len(c_pts) >= 2
        pe_r = ex_r["P_early"]
        pl_r = ex_r["P_late"]
        for a, scv in r_map.items():
            pos_i = np.flatnonzero(scv > 0.0)
            if len(pos_i) > 0:
                rest_fp[a] += 1
                if np.any(pos_i < 9):
                    sub_rest_fp[a] += 1
                if has_m2 and any(float(pl_r[int(ki), 0]) > 1.5 * float(pe_r[int(ki), 0]) for ki in pos_i):
                    rising_rest_fp[a] += 1
        for cand in g_rcands:
            g_rest_inf_rows.append({**cand, "is_tp": False})

    return {
        "scores": sc_mats,
        "g_inf_by_cl": g_inf_by_cl,
        "g_meas_max_diff": g_meas_max_diff,
        "snr_h1_by_cl": snr_h1_by_cl,
        "rec_cache": rec_cache,
        "r_oe_stats": r_oe_stats,
        "rest_tot": rest_tot,
        "dig_zero_tot": dig_zero_tot,
        "rest_fp": rest_fp,
        "dig_zero_fp": dig_zero_fp,
        "sub_rest_fp": sub_rest_fp,
        "rising_rest_fp": rising_rest_fp,
        "g_rest_inf_rows": g_rest_inf_rows,
        "g_dig_zero_inf_rows": g_dig_zero_inf_rows,
        "g_rest_inf_cnt": len(g_rest_inf_rows),
    }


def _eval_digital_silence_24(
    banks_by_sr: Dict[int, Dict[str, Any]], cal_pack: Dict[str, Any], cfgs: Tuple[Any, Any],
    par: Dict[str, Any], ev4: Any, fe: Any, sv: Any, srm: Any,
) -> Tuple[int, Dict[str, int], List[Dict[str, Any]]]:
    """Run `4` deterministic in-memory exact-zero clips (`2` at `44.1 kHz`, `2` at `48 kHz`, `2.5 s` -> `24` probes)."""
    arm_names = list(srm.ALL_S1R_ARMS)
    tot = 0
    fp_by_arm: Dict[str, int] = {a: 0 for a in arm_names}
    inf_rows: List[Dict[str, Any]] = []
    specs = ((44100, "DIGSIL_441_0"), (44100, "DIGSIL_441_1"), (48000, "DIGSIL_480_0"), (48000, "DIGSIL_480_1"))
    for sr, tag in specs:
        n_s = int(round(2.5 * sr))
        wav = np.zeros((n_s, 2), dtype=np.float64)
        cal_g4 = cal_pack["cal48_g4"] if sr == 48000 else cal_pack["cal441_g4"]
        res = _eval_wav_all_arms(
            wav, sr, 2.5, [], [[0.95, 2.45]], False,
            banks_by_sr[sr], cal_g4, cfgs, par, ev4, fe, sv, srm, want_g_rec=True,
        )
        assert res["dig_zero_tot"] == 6, f"{tag}: expected 6 probes, got {res['dig_zero_tot']}"
        tot += int(res["dig_zero_tot"])
        for a in arm_names:
            fp_by_arm[a] += int(res["dig_zero_fp"][a]) + int(res["rest_fp"][a])
        for r in res["g_rest_inf_rows"] + res["g_dig_zero_inf_rows"]:
            inf_rows.append({**r, "mix_id": tag})
    assert tot == 24, f"Expected 24 digital-silence probes, got {tot}"
    return tot, fp_by_arm, inf_rows


# ---------------------------------------------------------------------------
# Worker Process (`allow_public_receipts=False`, strict `21`-event audit guard)
# ---------------------------------------------------------------------------
def _worker_fn(wid: int, br_str: str, cal_pack: Dict[str, Any], work_q: Any, out_q: Any) -> None:
    t_init = time.perf_counter()
    try:
        assert __debug__, "Worker must NOT run with -O!"
        install_audit_guard(f"G06_S1R_W{wid}", allow_public_receipts=False)
        br = Path(br_str)
        ev1 = load_mod("eval_g06_s1_w", br / "studies/G06_S1_upstream_rep/eval_g06_s1.py", EXTRA_EXPECTED_SHAS["eval_g06_s1"])
        fe = load_mod("g06_s1_frontend_w", br / "studies/G06_S1_upstream_rep/g06_s1_frontend.py", EXTRA_EXPECTED_SHAS["g06_s1_frontend"])
        sv = load_mod("g06_s1_solvers_w", br / "studies/G06_S1_upstream_rep/g06_s1_solvers.py", EXTRA_EXPECTED_SHAS["g06_s1_solvers"])
        fr = load_mod("g06_s1r_frontend_w", br / "studies/G06_S1R_matched_res/g06_s1r_frontend.py", EXTRA_EXPECTED_SHAS["g06_s1r_frontend"])
        srm = load_mod("g06_s1r_solvers_w", br / "studies/G06_S1R_matched_res/g06_s1r_solvers.py", EXTRA_EXPECTED_SHAS["g06_s1r_solvers"])
        ev6 = load_mod("eval_g06_dev_w", br / "benchmarks/G06/eval_g06_dev.py", EXTRA_EXPECTED_SHAS["eval_g06_dev"])
        ev4 = load_mod("eval_g04_dev_w", br / "benchmarks/G04/eval_g04_dev.py", ev6.EXPECTED_SHAS["eval_g04_dev"])
        obs_g5s3 = load_mod("g05_s3_w", br / "studies/G05_S3_clustering_rep/g05_s3_observer.py", ev6.EXPECTED_SHAS["G05_S3"])
        par_full = obs_g5s3.load_parents(verify_sha=True, branch_dir=br)
        par = {k: par_full[k] for k in par_full if k not in ("g04_s3", "g05_s1", "g05_s2")}
        par["g04_s3"] = par_full["g04_s3"]
        b1_m = par["b1"]
        g03_s2 = par["g03_s2"]
        g03_s1 = par["g03_s1"]
        _, _, s2_skirt_cfg, _ = ev6.build_and_assert_b3_cfgs(par["g04_s3"], {k: par[k] for k in par if k != "g04_s3"})
        f3_cfg_8 = g03_s2.make_f3_frame_cfg(g03_s1, max_poly=8)
        cfgs = (s2_skirt_cfg, f3_cfg_8)

        banks_by_sr: Dict[int, Dict[str, Any]] = {}
        for sr in (44100, 48000):
            b1_b = par["s3a"].MultiResParsevalBankS3(sr=sr)
            s3_b = fr.S3SCMMatchedBank(sr=sr, b1_mod=b1_m, b1_bank=b1_b, fe_mod=fe)
            geom = sv.CombGeometry(sr=sr, bank10=s3_b)
            banks_by_sr[sr] = {"b1": b1_b, "s3_bank": s3_b, "geom": geom}

        out_q.put(("INIT", wid, round(time.perf_counter() - t_init, 2)))
        t_work = time.perf_counter()

        while True:
            job = work_q.get()
            if job is None:
                break
            assert "eid" not in job, "Worker job must omit raw eid!"
            mix_id = str(job["mix_id"])
            suite = str(job["suite"])
            sr = int(job["sr"])
            dur_s = float(job["dur_s"])
            is_tb = bool(job["is_tb"])
            is_g01_sync = bool(job["is_g01_sync"])
            clusters = list(job["clusters"])
            rest_windows = list(job["rest_windows"])
            notes = list(job["notes"])
            wav = ev1._load_audio(Path(job["audio_abs"]), sr, float(job["scale"]))
            skip_flags = {
                "empty_wav": bool(len(wav) == 0),
                "wav_too_short": bool(0 < len(wav) < int(0.05 * sr)),
                "zero_energy": bool(len(wav) > 0 and float(np.max(np.abs(wav))) == 0.0),
            }
            cal_g4 = cal_pack["cal48_g4"] if sr == 48000 else cal_pack["cal441_g4"]
            banks = banks_by_sr[sr]
            ev_res = _eval_wav_all_arms(
                wav, sr, dur_s, clusters, rest_windows, is_g01_sync,
                banks, cal_g4, cfgs, par, ev4, fe, sv, srm, want_g_rec=True,
            )

            # `L <-> R` swap invariance on ALL `13` arms INCLUDING `S1R-0` (`E88-G6`)
            swap_diffs: Dict[str, float] = {}
            swap_set_diffs: Dict[str, int] = {}
            if bool(job.get("do_swap_check", False)) and not skip_flags["zero_energy"]:
                ev_sw = _eval_wav_all_arms(
                    wav[:, ::-1].copy(), sr, dur_s, clusters, rest_windows, False,
                    banks, cal_g4, cfgs, par, ev4, fe, sv, srm, want_g_rec=True,
                )
                for a in ev_sw["scores"]:
                    if len(clusters) > 0:
                        m0 = ev_res["scores"][a]
                        m1 = ev_sw["scores"][a]
                        d_cl = float(np.max(np.abs(m0 - m1)))
                        n_sd = sum(
                            1 for ci in range(len(clusters))
                            if not np.array_equal(m0[ci] > 0.0, m1[ci] > 0.0)
                        )
                    else:
                        d_cl = 0.0
                        n_sd = 0
                    rf_diff = int(ev_res["rest_fp"][a]) != int(ev_sw["rest_fp"][a])
                    if rf_diff:
                        n_sd += abs(int(ev_res["rest_fp"][a]) - int(ev_sw["rest_fp"][a]))
                    swap_diffs[a] = max(d_cl, 1.0 if rf_diff else 0.0)
                    swap_set_diffs[a] = int(n_sd)
                g_o = {(ci, int(c["pitch_midi"])): float(c["raw_score"]) for ci, cs_l in enumerate(ev_res["g_inf_by_cl"]) for c in cs_l}
                g_s = {(ci, int(c["pitch_midi"])): float(c["raw_score"]) for ci, cs_l in enumerate(ev_sw["g_inf_by_cl"]) for c in cs_l}
                if set(g_o) != set(g_s):
                    swap_diffs["S1R-P8-G_inferred"] = 1e9
                    swap_set_diffs["S1R-P8-G_inferred"] = len(set(g_o) ^ set(g_s))
                else:
                    swap_diffs["S1R-P8-G_inferred"] = max((abs(g_o[k] - g_s[k]) for k in g_o), default=0.0)
                    swap_set_diffs["S1R-P8-G_inferred"] = 0

            keep_full = mix_id in ("G06_TA::R0_01_scale_05x_3trk_plate", "G06_TA::R0_02_scale_20x_3trk_plate")
            pred_by_arm: Dict[str, List[List[int]]] = {}
            for a, mat in ev_res["scores"].items():
                pred_by_arm[a] = [[int(MIDI_LO_97 + i) for i in range(N_KEYS_97) if mat[ci, i] > 0.0] for ci in range(len(clusters))]
            full_sc_out: Optional[Dict[str, Any]] = None
            if keep_full:
                full_sc_out = {a: ev_res["scores"][a].tolist() for a in ev_res["scores"]}
                full_sc_out["S1R-P8-G_inferred"] = {
                    f"{ci}:{int(c['pitch_midi'])}": float(c["raw_score"])
                    for ci, cs_l in enumerate(ev_res["g_inf_by_cl"]) for c in cs_l
                }

            # Within-mix `2*f0` `G_rec_p12` pairs (pure geometric `count_f_nseg`, zero FFT/bicoh, `v1.2 L105`)
            wm_pairs: List[Dict[str, Any]] = []
            if is_tb and notes and not skip_flags["zero_energy"]:
                f_nyq = 0.5 * float(sr)
                rec_c = ev_res["rec_cache"]
                snr_h1 = ev_res["snr_h1_by_cl"]
                cl_arr = np.asarray(clusters, dtype=np.float64) if clusters else np.empty(0)
                snd_by_pitch: Dict[int, List[Tuple[int, str, float, float]]] = collections.defaultdict(list)
                for ni, nn in enumerate(notes):
                    kpn = int(nn.get("pitch_written", nn["pitch_snd"]))
                    ksn = int(nn["pitch_snd"])
                    scn = str(nn["sounding_class"])
                    trkn = str(nn["track_anon"])
                    on_n, off_n = float(nn["onset_s"]), float(nn["offset_s"])
                    snd_by_pitch[ksn].append((ni, trkn, on_n, off_n))
                    if scn == "octave_doubled_0_p12" and kpn + 12 <= MIDI_HI_97:
                        snd_by_pitch[kpn + 12].append((ni, trkn, on_n, off_n))
                    elif scn == "octave_doubled_0_m12" and kpn - 12 >= MIDI_LO_97:
                        snd_by_pitch[kpn - 12].append((ni, trkn, on_n, off_n))
                    elif scn == "octave_doubled_0_m24" and kpn - 24 >= MIDI_LO_97:
                        snd_by_pitch[kpn - 24].append((ni, trkn, on_n, off_n))
                for ni, n in enumerate(notes):
                    k_s = int(n["pitch_snd"])
                    if not (MIDI_LO_88 <= k_s <= MIDI_HI_97 - 12):
                        continue
                    fk = fr.midi_to_hz(k_s)
                    if 2.0 * fk >= f_nyq - 1.0:
                        continue
                    gon = float(n["onset_s"])
                    goff = float(n["offset_s"])
                    span = min(1.00, max(0.0, goff - gon))
                    if span <= 0.0:
                        continue
                    sc = str(n["sounding_class"])
                    trk_i = str(n["track_anon"])
                    p12_list = snd_by_pitch.get(k_s + 12, [])
                    has_p12_onset_any = any(j != ni and oj <= gon + 0.015 and fj > gon + 0.010 for j, _, oj, fj in p12_list)
                    has_p12_onset_xtrk = any(j != ni and tj != trk_i and oj <= gon + 0.015 and fj > gon + 0.010 for j, tj, oj, fj in p12_list)
                    has_p12_overlap_span = any(j != ni and oj < gon + span and fj > gon for j, _, oj, fj in p12_list)
                    if sc == "octave_doubled_0_p12" or has_p12_onset_any:
                        lbl = 1
                        is_xtrk_or_dbl = bool(sc == "octave_doubled_0_p12" or has_p12_onset_xtrk)
                    elif sc == "faithful_0" and not has_p12_overlap_span:
                        lbl = 0
                        is_xtrk_or_dbl = True
                    else:
                        continue
                    nseg = fr.count_f_nseg(fk, gon, goff, dur_s, sr)
                    if nseg < 4:
                        continue
                    g_val = 0.0
                    if rec_c is not None:
                        gs, _ = fe.query_recurrence_97(rec_c, gon, min_dt_s=0.50, min_cos=0.35, top_k=3)
                        g_val = float(gs[k_s])  # `(k_s + 12) - 12 == k_s`
                    ci_near = int(np.argmin(np.abs(cl_arr - gon))) if len(cl_arr) > 0 else 0
                    snr_k = float(snr_h1[ci_near, k_s - MIDI_LO_97]) if len(cl_arr) > 0 else 0.0
                    wm_pairs.append({
                        "label": lbl,
                        "is_xtrk_or_dbl": is_xtrk_or_dbl,
                        "track_key": f"{mix_id}::{n['track_anon']}",
                        "poly_on": int(n["poly_on"]),
                        "snr_db": round(snr_k, 2),
                        "F_nseg": int(nseg),
                        "G_rec_p12": g_val,
                    })

            # Label `S1R-P8-G` candidates strictly post-inference
            g_inf_rows: List[Dict[str, Any]] = []
            for ci, tc in enumerate(clusters):
                tcf = float(tc)
                act_notes = [n for n in notes if float(n["onset_s"]) <= tcf + 0.015 and float(n["offset_s"]) > tcf + 0.030]
                act_s = {int(n["pitch_snd"]) for n in act_notes if MIDI_LO_88 <= int(n["pitch_snd"]) <= MIDI_HI_97}
                sh_sub: Set[int] = set()
                for n in act_notes:
                    kp, ks, sc = int(n.get("pitch_written", n["pitch_snd"])), int(n["pitch_snd"]), str(n["sounding_class"])
                    if 12 <= ks < 21:
                        sh_sub.add(ks)
                    if sc == "octave_doubled_0_m12" and 12 <= kp - 12 < 21:
                        sh_sub.add(kp - 12)
                    elif sc == "octave_doubled_0_m24" and 12 <= kp - 24 < 21:
                        sh_sub.add(kp - 24)
                for cand in ev_res["g_inf_by_cl"][ci]:
                    km = int(cand["pitch_midi"])
                    row = dict(cand)
                    row["mix_id"] = mix_id
                    row["ci"] = ci
                    row["is_tp"] = bool(km in act_s)
                    row["is_sub_a0_shadow"] = bool(km < MIDI_LO_88 and km in sh_sub)
                    g_inf_rows.append(row)

            rec_out: Dict[str, Any] = {
                "mix_id": mix_id, "suite": suite, "opaque_idx": int(job["opaque_idx"]),
                "skip_flags": skip_flags,
                "pred": pred_by_arm,
                "full_scores": full_sc_out,
                "g_meas_max_diff": ev_res["g_meas_max_diff"],
                "g_inf_rows": g_inf_rows,
                "g_rest_inf_rows": [{**r, "mix_id": mix_id} for r in ev_res["g_rest_inf_rows"]],
                "g_dig_zero_inf_rows": [{**r, "mix_id": mix_id} for r in ev_res["g_dig_zero_inf_rows"]],
                "g_rest_inf_cnt": ev_res["g_rest_inf_cnt"],
                "r_oe_stats": ev_res["r_oe_stats"],
                "rest_tot": ev_res["rest_tot"],
                "dig_zero_tot": ev_res["dig_zero_tot"],
                "rest_fp": ev_res["rest_fp"],
                "dig_zero_fp": ev_res["dig_zero_fp"],
                "sub_rest_fp": ev_res["sub_rest_fp"],
                "rising_rest_fp": ev_res["rising_rest_fp"],
                "swap_diffs": swap_diffs,
                "swap_set_diffs": swap_set_diffs,
                "wm_pairs": wm_pairs,
            }
            out_q.put(("ITEM", wid, mix_id, rec_out))
        out_q.put(("DONE", wid, round(time.perf_counter() - t_work, 2), int(_AUDIT_STATE["blocked"])))
    except BaseException:
        out_q.put(("ERR", wid, traceback.format_exc(), int(_AUDIT_STATE["blocked"])))


# ---------------------------------------------------------------------------
# Scoring (`v1.2 section 5` Exact Schema)
# ---------------------------------------------------------------------------
def _fmt_note_cnt(d: Dict[str, List[int]]) -> Dict[str, Dict[str, Any]]:
    return {
        k: {
            "tp": int(v[0]),
            "fn": int(max(0, v[1] - v[0])),
            "n": int(v[1]),
            "r": round(v[0] / max(v[1], 1), 4),
        }
        for k, v in d.items()
    }


def _score_tb_arm_s1r(
    arm: str, raw_res: Dict[str, Dict[str, Any]], meta: Dict[str, Any], tb_mids: Sequence[str],
) -> Dict[str, Any]:
    per_mix: Dict[str, Dict[str, Any]] = {}
    dur_tot = {b: [0, 0] for b in DUR_BINS}
    col_tot = {b: [0, 0] for b in COL_BINS}
    suite_dur: Dict[str, Dict[str, List[int]]] = {}
    # Frame-level primary active-set register counts (`MIDI [21, 108]`, excl. `k < 21` FPs, `v1.2 L119`)
    reg_tot = {rk: [0, 0, 0] for rk, _, _ in REG_BOUNDS}  # tp, fp, fn
    pan_tot = {"tight_pan": [0, 0], "wide_pan": [0, 0], "unknown_pan": [0, 0]}
    within_mix_diffs: List[float] = []
    pm12_fp = p12_fp = 0
    sub_sh_hits = sub_unm_fp = 0

    for mid in tb_mids:
        mm = meta[mid]
        suite = mm["suite"]
        notes = mm["notes"]
        clusters = mm["clusters"]
        preds = raw_res[mid]["pred"][arm]
        tp = fp = fn = 0
        o21_tp = o21_fp = o21_fn = 0
        o12_tp = o12_fp = o12_fn = 0
        cl_pred_sets: List[Set[int]] = []

        for ci, tc in enumerate(clusters):
            tcf = float(tc)
            act_notes = [n for n in notes if float(n["onset_s"]) <= tcf + 0.015 and float(n["offset_s"]) > tcf + 0.030]
            gs = {int(n["pitch_snd"]) for n in act_notes if MIDI_LO_88 <= int(n["pitch_snd"]) <= MIDI_HI_97}
            gs12 = {int(n["pitch_snd"]) for n in act_notes if MIDI_LO_97 <= int(n["pitch_snd"]) <= MIDI_HI_97}
            sh_sub: Set[int] = set()
            for n in act_notes:
                kp, ks, sc = int(n.get("pitch_written", n["pitch_snd"])), int(n["pitch_snd"]), str(n["sounding_class"])
                if 12 <= ks < 21:
                    sh_sub.add(ks)
                if sc == "octave_doubled_0_m12" and 12 <= kp - 12 < 21:
                    sh_sub.add(kp - 12)
                elif sc == "octave_doubled_0_m24" and 12 <= kp - 24 < 21:
                    sh_sub.add(kp - 24)
            ps_raw = {int(x) for x in preds[ci]}
            ps_pri: Set[int] = set()
            ps_21: Set[int] = set()
            for p in ps_raw:
                if p < MIDI_LO_88:
                    if p in sh_sub:
                        sub_sh_hits += 1
                    else:
                        sub_unm_fp += 1
                        ps_pri.add(p)
                else:
                    ps_pri.add(p)
                    ps_21.add(p)
            cl_pred_sets.append(ps_pri)
            tps = ps_pri & gs
            fps = ps_pri - gs
            fns = gs - ps_pri
            tp += len(tps)
            fp += len(fps)
            fn += len(fns)

            # Frame-level `MIDI [21, 108]` register counts
            for rk, lo_r, hi_r in REG_BOUNDS:
                reg_tot[rk][0] += sum(1 for p in (ps_21 & gs) if lo_r <= p <= hi_r)
                reg_tot[rk][1] += sum(1 for p in (ps_21 - gs) if lo_r <= p <= hi_r)
                reg_tot[rk][2] += sum(1 for p in (gs - ps_21) if lo_r <= p <= hi_r)

            # Octave-invariant pitch-class counts (`21..108` & `12..108`)
            gpc21 = {p % 12 for p in gs}
            ppc21 = {p % 12 for p in ps_21}
            o21_tp += len(gpc21 & ppc21)
            o21_fp += len(ppc21 - gpc21)
            o21_fn += len(gpc21 - ppc21)
            gpc12 = {p % 12 for p in gs12}
            ppc12 = {p % 12 for p in ps_raw}
            o12_tp += len(gpc12 & ppc12)
            o12_fp += len(ppc12 - gpc12)
            o12_fn += len(gpc12 - ppc12)

            for p in fps:
                if (p - 12) in gs or (p + 12) in gs:
                    pm12_fp += 1
                if (p - 12) in gs:
                    p12_fp += 1

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        oct21 = (2.0 * o21_tp / (2.0 * o21_tp + o21_fp + o21_fn)) if (2 * o21_tp + o21_fp + o21_fn) > 0 else 0.0
        oct12 = (2.0 * o12_tp / (2.0 * o12_tp + o12_fp + o12_fn)) if (2 * o12_tp + o12_fp + o12_fn) > 0 else 0.0
        per_mix[mid] = {
            "suite": suite, "n_tracks": int(mm["n_tracks"]), "is_tight_pan": mm["is_tight_pan"],
            "tp": tp, "fp": fp, "fn": fn,
            "f1_raw": f1, "r_raw": rec, "oct21_raw": oct21, "oct12_raw": oct12,
            "f1": round(f1, 4), "p": round(prec, 4), "r": round(rec, 4),
            "oct_f1_21_108": round(oct21, 4), "oct_f1_12_108": round(oct12, 4),
        }

        sd_map = suite_dur.setdefault(suite, {b: [0, 0] for b in DUR_BINS})
        m_le = [0, 0]
        m_gt = [0, 0]
        cl_arr = np.asarray(clusters, dtype=np.float64) if clusters else np.empty(0)
        itp_v = mm["is_tight_pan"]
        pk_pan = "tight_pan" if itp_v is True else ("wide_pan" if itp_v is False else "unknown_pan")
        for n in notes:
            ks = int(n["pitch_snd"])
            if not (MIDI_LO_88 <= ks <= MIDI_HI_97) or len(cl_arr) == 0:
                continue
            ci_n = int(np.argmin(np.abs(cl_arr - float(n["onset_s"]))))
            hit = 1 if ks in cl_pred_sets[ci_n] else 0
            db = str(n["dur_bin"])
            dur_tot[db][0] += hit; dur_tot[db][1] += 1
            sd_map[db][0] += hit; sd_map[db][1] += 1
            if db == "le_100":
                m_le[0] += hit; m_le[1] += 1
            elif db == "gt_600":
                m_gt[0] += hit; m_gt[1] += 1
            for tag in n["col_tags"]:
                col_tot[tag][0] += hit; col_tot[tag][1] += 1
            pan_tot[pk_pan][0] += hit; pan_tot[pk_pan][1] += 1
        if m_le[1] >= 5 and m_gt[1] >= 5:
            within_mix_diffs.append((m_gt[0] / m_gt[1]) - (m_le[0] / m_le[1]))

    def _agg_subset(mids: Sequence[str]) -> Tuple[float, float, float, Dict[str, Any]]:
        if not mids:
            return 0.0, 0.0, 0.0, {"n": 0}
        f1s = [per_mix[m]["f1_raw"] for m in mids]
        rs = [per_mix[m]["r_raw"] for m in mids]
        o21s = [per_mix[m]["oct21_raw"] for m in mids]
        o12s = [per_mix[m]["oct12_raw"] for m in mids]
        tp_s = sum(per_mix[m]["tp"] for m in mids)
        fp_s = sum(per_mix[m]["fp"] for m in mids)
        fn_s = sum(per_mix[m]["fn"] for m in mids)
        mp = tp_s / (tp_s + fp_s) if (tp_s + fp_s) > 0 else 0.0
        mr = tp_s / (tp_s + fn_s) if (tp_s + fn_s) > 0 else 0.0
        mf1 = (2.0 * mp * mr / (mp + mr)) if (mp + mr) > 0 else 0.0
        mf_raw = float(np.mean(f1s))
        mo21 = float(np.mean(o21s))
        mo12 = float(np.mean(o12s))
        return mf_raw, mo21, mo12, {
            "n": len(mids),
            "macro_f1": round(mf_raw, 4),
            "macro_f1_6dp": round(mf_raw, 6),
            "macro_r": round(float(np.mean(rs)), 4),
            "micro_f1": round(mf1, 4), "micro_p": round(mp, 4), "micro_r": round(mr, 4),
            "oct_f1_21_108": round(mo21, 4),
            "oct_f1_12_108": round(mo12, 4),
            "tp": int(tp_s), "fp": int(fp_s), "fn": int(fn_s), "n_pred": int(tp_s + fp_s),
        }

    reg_out: Dict[str, Dict[str, Any]] = {}
    for rk, _, _ in REG_BOUNDS:
        rt, rf, rn = reg_tot[rk]
        rp = rt / (rt + rf) if (rt + rf) > 0 else 0.0
        rr = rt / (rt + rn) if (rt + rn) > 0 else 0.0
        rf1 = (2.0 * rp * rr / (rp + rr)) if (rp + rr) > 0 else 0.0
        reg_out[rk] = {"tp": int(rt), "fp": int(rf), "fn": int(rn), "r": round(rr, 4), "p": round(rp, 4), "f1": round(rf1, 4)}

    prior_m = [m for m in tb_mids if not m.startswith("G06_TB::")]
    g06_m = [m for m in tb_mids if m.startswith("G06_TB::")]
    suites_sorted = sorted({per_mix[m]["suite"] for m in tb_mids})
    by_suite: Dict[str, Any] = {}
    s_f1s: List[float] = []
    s_o21s: List[float] = []
    s_o12s: List[float] = []
    for s in suites_sorted:
        sf_r, so21_r, so12_r, sd_o = _agg_subset([m for m in tb_mids if per_mix[m]["suite"] == s])
        by_suite[s] = sd_o
        s_f1s.append(sf_r); s_o21s.append(so21_r); s_o12s.append(so12_r)
    by_ntrk = {f"{nt}trk": _agg_subset([m for m in tb_mids if per_mix[m]["n_tracks"] == nt])[3] for nt in (2, 3, 4)}
    wp_inc = [pan_tot["wide_pan"][0] + pan_tot["unknown_pan"][0], pan_tot["wide_pan"][1] + pan_tot["unknown_pan"][1]]

    return {
        "all_60": _agg_subset(tb_mids)[3],
        "prior_42": _agg_subset(prior_m)[3],
        "g06_18": _agg_subset(g06_m)[3],
        "macro6": round(float(np.mean(s_f1s)), 4) if len(s_f1s) == 6 else None,
        "macro6_oct_f1_21_108": round(float(np.mean(s_o21s)), 4) if len(s_o21s) == 6 else None,
        "macro6_oct_f1_12_108": round(float(np.mean(s_o12s)), 4) if len(s_o12s) == 6 else None,
        "by_suite": by_suite,
        "by_ntrk": by_ntrk,
        "dur": _fmt_note_cnt(dur_tot),
        "dur_by_suite": {s: _fmt_note_cnt(v) for s, v in sorted(suite_dur.items())},
        "within_mix_gt600_minus_le100": {
            "m_mixes": len(within_mix_diffs),
            "mean": round(float(np.mean(within_mix_diffs)), 4) if within_mix_diffs else None,
        },
        "collision": _fmt_note_cnt(col_tot),
        "register": reg_out,
        "pan_note_level": {
            **_fmt_note_cnt(pan_tot),
            "wide_pan_incl_unknown": {"tp": int(wp_inc[0]), "fn": int(max(0, wp_inc[1] - wp_inc[0])), "n": int(wp_inc[1]), "r": round(wp_inc[0] / max(wp_inc[1], 1), 4)},
            "n_tight_mixes": sum(1 for m in tb_mids if per_mix[m]["is_tight_pan"] is True),
            "n_wide_mixes": sum(1 for m in tb_mids if per_mix[m]["is_tight_pan"] is False),
            "n_unknown_mixes": sum(1 for m in tb_mids if per_mix[m]["is_tight_pan"] is None),
        },
        "pm12_fp": int(pm12_fp),
        "p12_fp": int(p12_fp),
        "n_sub_a0_shadow_hits": int(sub_sh_hits),
        "n_sub_a0_unmatched_fp": int(sub_unm_fp),
        "per_mix": {m: {k: v for k, v in d.items() if k not in ("f1_raw", "r_raw", "oct21_raw", "oct12_raw")} for m, d in sorted(per_mix.items())},
        "_f1_raw_map": {m: per_mix[m]["f1_raw"] for m in tb_mids},
    }


def _score_within_mix_grec(raw_res: Dict[str, Dict[str, Any]], tb_mids: Sequence[str], ev1: Any) -> Dict[str, Any]:
    """Flat within-mix `2*f0` `G_rec_p12` validation (`v1.2 section 4 & L130`, `F_1mb2` omitted)."""
    all_rows: List[Tuple[str, Dict[str, Any]]] = [
        (mid, r) for mid in tb_mids for r in raw_res[mid].get("wm_pairs", [])
    ]

    def _filter_within_mix(sub: Sequence[Tuple[str, Dict[str, Any]]]) -> List[Tuple[str, Dict[str, Any]]]:
        by_m: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for m, r in sub:
            if r.get("G_rec_p12") is not None:
                by_m[m].append(r)
        kept: List[Tuple[str, Dict[str, Any]]] = []
        for m in sorted(by_m):
            ps = by_m[m]
            if any(r["label"] == 1 for r in ps) and any(r["label"] == 0 for r in ps):
                for r in ps:
                    kept.append((m, r))
        return kept

    def _match_poly_snr(sub: Sequence[Tuple[str, Dict[str, Any]]]) -> List[Tuple[str, Dict[str, Any]]]:
        by_mix: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for m, r in sub:
            by_mix[m].append(r)
        kept: List[Tuple[str, Dict[str, Any]]] = []
        for m in sorted(by_mix):
            pos = [r for r in by_mix[m] if r["label"] == 1]
            neg = [r for r in by_mix[m] if r["label"] == 0]
            if not pos or not neg:
                continue
            used_neg: Set[int] = set()
            for pr in pos:
                cands = [
                    (abs(pr["poly_on"] - nr["poly_on"]) * 10.0 + abs(pr["snr_db"] - nr["snr_db"]), ni)
                    for ni, nr in enumerate(neg)
                    if ni not in used_neg and abs(pr["poly_on"] - nr["poly_on"]) <= 1 and abs(pr["snr_db"] - nr["snr_db"]) <= 6.0
                ]
                cands.sort()
                if not cands:
                    continue
                kept.append((m, pr))
                for _, ni in cands[:4]:
                    used_neg.add(ni)
                    kept.append((m, neg[ni]))
        return kept

    def _eval_slice(sub_raw: Sequence[Tuple[str, Dict[str, Any]]], seed_off: int) -> Dict[str, Any]:
        sub = _filter_within_mix(sub_raw)
        if not sub:
            return {
                "n_pos": 0, "n_neg": 0, "n_mix": 0, "n_track": 0, "gradable": False,
                "auroc": None, "within_mix_mean_auroc": None, "mix_ci95": [None, None], "track_ci95": [None, None],
            }
        sc = np.array([float(r["G_rec_p12"]) for _, r in sub], dtype=np.float64)
        yy = np.array([int(r["label"]) for _, r in sub], dtype=np.int64)
        mk = [m for m, _ in sub]
        tk = [str(r["track_key"]) for _, r in sub]
        n_pos = int(np.sum(yy == 1))
        n_neg = int(np.sum(yy == 0))
        auc = ev1._auroc_mann_whitney(sc, yy)
        mlo, mhi, nm = ev1._clustered_auroc_ci(sc, yy, mk, seed=BOOT_SEED + seed_off, n_boot=BOOT_CLUSTER_B)
        tlo, thi, nt = ev1._clustered_auroc_ci(sc, yy, tk, seed=BOOT_SEED + seed_off + 99, n_boot=BOOT_CLUSTER_B)
        by_mk: Dict[str, List[int]] = collections.defaultdict(list)
        for idx_i, mv in enumerate(mk):
            by_mk[mv].append(idx_i)
        per_m_aucs: List[float] = []
        for mv in sorted(by_mk):
            ii = np.asarray(by_mk[mv], dtype=np.int64)
            am = ev1._auroc_mann_whitney(sc[ii], yy[ii])
            if am is not None:
                per_m_aucs.append(am)
        return {
            "n_pos": n_pos, "n_neg": n_neg, "n_mix": int(nm), "n_track": int(nt),
            "gradable": bool(n_pos >= 50 and n_neg >= 200),
            "auroc": _sf(auc, 4),
            "within_mix_mean_auroc": _sf(float(np.mean(per_m_aucs)), 4) if per_m_aucs else None,
            "mix_ci95": [mlo, mhi], "track_ci95": [tlo, thi],
        }

    r4 = [(m, r) for m, r in all_rows if int(r["F_nseg"]) >= 4]
    r8 = [(m, r) for m, r in all_rows if int(r["F_nseg"]) >= 8]
    return {
        "n_same_track_p12_pos_nseg4": int(sum(1 for _, r in r4 if r["label"] == 1 and not r.get("is_xtrk_or_dbl", True))),
        "nseg_ge_4_pooled": _eval_slice(r4, 1),
        "nseg_ge_8_pooled": _eval_slice(r8, 2),
        "nseg_ge_4_matched": _eval_slice(_match_poly_snr(_filter_within_mix(r4)), 3),
        "nseg_ge_8_matched": _eval_slice(_match_poly_snr(_filter_within_mix(r8)), 4),
    }


def _score_ta_controls_arm_s1r(
    arm: str, raw_res: Dict[str, Dict[str, Any]], meta: Dict[str, Any],
    dig_sil_tot: int, dig_sil_fp: int,
) -> Dict[str, Any]:
    rest_r0_34 = [0, 0, 0, 0]  # fp, tot, sub_fp, rising_fp
    rest_ta_all = [0, 0]
    rest_sw_all = [0, 0]
    dig_man = [0, 0]  # fp, tot
    sub_unm_ta = 0
    sub_unm_sw = 0
    oct3_frames = oct3_p12_24 = oct3_pm12_24 = oct3_p12_19_24 = oct3_gt_hit = oct3_gt_tot = 0
    bloom_fp: Dict[str, int] = {}
    bloom_fp_24: Dict[str, int] = {}
    ctrl6_p12_19_24 = 0
    m911_info: Dict[str, Any] = {}
    g01_sc_fp = 0
    g01_sc_a5_fp = 0
    g01_sc_bad: List[str] = []

    for mid, rec in raw_res.items():
        mm = meta[mid]
        suite = mm["suite"]
        eid = mm["eid"]
        dig_man[0] += int(rec["dig_zero_fp"][arm])
        dig_man[1] += int(rec["dig_zero_tot"])
        if suite == "G06_SW":
            rest_sw_all[0] += int(rec["rest_fp"][arm])
            rest_sw_all[1] += int(rec["rest_tot"])
            for ps in rec["pred"][arm]:
                sub_unm_sw += sum(1 for p in ps if p < MIDI_LO_88)
            continue
        if suite == "G01_SC":
            gt_p = {int(n["pitch_snd"]) for n in mm["notes"]}
            ps = set(rec["pred"][arm][0]) if rec["pred"][arm] else set()
            if ps - gt_p:
                g01_sc_fp += 1
                g01_sc_bad.append(eid)
                if mm["tier"] == "A5":
                    g01_sc_a5_fp += 1
            continue
        if suite != "G06_TA":
            continue

        rest_ta_all[0] += int(rec["rest_fp"][arm])
        rest_ta_all[1] += int(rec["rest_tot"])
        if eid.startswith(SILENCE_CTRL_2_PREF):
            rest_r0_34[0] += int(rec["rest_fp"][arm])
            rest_r0_34[1] += int(rec["rest_tot"])
            rest_r0_34[2] += int(rec["sub_rest_fp"][arm])
            rest_r0_34[3] += int(rec["rising_rest_fp"][arm])

        notes = mm["notes"]
        clusters = mm["clusters"]
        preds = rec["pred"][arm]
        if eid == "M9_11_sub_a0_bass":
            sub_tp = sub_tot = sub_ghost = in_tp = in_tot = 0
            cl_arr = np.asarray(clusters, dtype=np.float64) if clusters else np.empty(0)
            for ci, tc in enumerate(clusters):
                act = [n for n in notes if float(n["onset_s"]) <= float(tc) + 0.015 and float(n["offset_s"]) > float(tc) + 0.030]
                gt_all_sub = {int(n["pitch_snd"]) for n in act if 12 <= int(n["pitch_snd"]) < 21}
                sub_ghost += sum(1 for p in set(preds[ci]) if p < 21 and p not in gt_all_sub)
            for n in notes:
                ks = int(n["pitch_snd"])
                ci_n = int(np.argmin(np.abs(cl_arr - float(n["onset_s"])))) if len(cl_arr) > 0 else 0
                hit = 1 if (len(preds) > ci_n and ks in preds[ci_n]) else 0
                if 16 <= ks <= 20:
                    sub_tp += hit; sub_tot += 1
                elif ks >= 21:
                    in_tp += hit; in_tot += 1
            sub_unm_ta += sub_ghost
            m911_info = {
                "sub_a0_16_20_tp": sub_tp, "sub_a0_16_20_n": sub_tot,
                "sub_a0_16_20_rec": round(sub_tp / max(sub_tot, 1), 4),
                "in_range_tp": in_tp, "in_range_n": in_tot,
                "n_sub_a0_unmatched_fp": sub_ghost,
            }
        else:
            for ps in preds:
                sub_unm_ta += sum(1 for p in ps if p < MIDI_LO_88)

        if eid in ALL_OVT_CTRL_6:
            gt_p_all = {int(n["pitch_snd"]) for n in notes}
            ev_p12_19_24 = ev_p12_24 = ev_pm12_24 = ev_oct_fr = 0
            for ci, tc in enumerate(clusters):
                act_p = {int(n["pitch_snd"]) for n in notes if float(n["onset_s"]) <= float(tc) + 0.015 and float(n["offset_s"]) > float(tc) + 0.030}
                if not act_p:
                    act_p = gt_p_all
                fps = set(preds[ci]) - act_p
                if any((p % 12) in {g % 12 for g in act_p} for p in fps):
                    ev_oct_fr += 1
                ev_p12_24 += sum(1 for p in fps if any((p - g) in (12, 24) for g in act_p))
                ev_pm12_24 += sum(1 for p in fps if any(abs(p - g) in (12, 24) for g in act_p))
                ev_p12_19_24 += sum(1 for p in fps if any((p - g) in (12, 19, 24) for g in act_p))
            ctrl6_p12_19_24 += ev_p12_19_24
            if eid in OCT_CTRL_3:
                oct3_frames += ev_oct_fr
                oct3_p12_24 += ev_p12_24
                oct3_pm12_24 += ev_pm12_24
                oct3_p12_19_24 += ev_p12_19_24
                cl_arr = np.asarray(clusters, dtype=np.float64) if clusters else np.empty(0)
                for n in notes:
                    oct3_gt_tot += 1
                    ci_n = int(np.argmin(np.abs(cl_arr - float(n["onset_s"])))) if len(cl_arr) > 0 else 0
                    tc_n = float(clusters[ci_n]) if len(clusters) > ci_n else float(n["onset_s"])
                    act_n = {int(nn["pitch_snd"]) for nn in notes if float(nn["onset_s"]) <= tc_n + 0.015 and float(nn["offset_s"]) > tc_n + 0.030}
                    if not act_n:
                        act_n = gt_p_all
                    ps_fp = (set(preds[ci_n]) if len(preds) > ci_n else set()) - act_n
                    g = int(n["pitch_snd"])
                    if any((g + off) in ps_fp for off in (12, 19, 24)):
                        oct3_gt_hit += 1
            if eid in BLOOM_CTRL_3:
                bloom_fp[eid] = int(ev_p12_19_24)
                bloom_fp_24[eid] = int(ev_p12_24)

    m8_06 = bloom_fp["M8_06_ctrl_dry_fm_harm_bloom_no_oct"]
    m9_10 = bloom_fp["M9_10_ctrl_wet_fm_bloom_no_oct"]
    m9_12 = bloom_fp["M9_12_ctrl_m8_06_shift_p1"]
    return {
        "digital_silence_rest_fp": int(dig_sil_fp),
        "digital_silence_rest_tot": int(dig_sil_tot),
        "digital_silence_manifest_rest_fp": int(dig_man[0]),
        "digital_silence_manifest_rest_tot": int(dig_man[1]),
        "r0_03_04_reverb_tail_rest_fp": int(rest_r0_34[0]),
        "r0_03_04_reverb_tail_rest_tot": int(rest_r0_34[1]),
        "r0_03_04_reverb_tail_rising_fp": int(rest_r0_34[3]),
        "r0_03_04_sub_a0_rest_fp": int(rest_r0_34[2]),
        "ta_reverb_tail_rest_fp": int(rest_ta_all[0]),
        "ta_reverb_tail_rest_tot": int(rest_ta_all[1]),
        "ta_n_sub_a0_unmatched_fp": int(sub_unm_ta),
        "sw_reverb_tail_rest_fp": int(rest_sw_all[0]),
        "sw_reverb_tail_rest_tot": int(rest_sw_all[1]),
        "sw_n_sub_a0_unmatched_fp": int(sub_unm_sw),
        "oct_ctrl_3_p12_24": int(oct3_p12_24),
        "oct_ctrl_3_pm12_24": int(oct3_pm12_24),
        "oct_ctrl_3_p12_19_24": int(oct3_p12_19_24),
        "oct_ctrl_3_frames": int(oct3_frames),
        "oct_ctrl_3_gt_fp_hit": int(oct3_gt_hit),
        "oct_ctrl_3_gt_tot": int(oct3_gt_tot),
        "oct_ctrl_3_gt_fp_rate": round(oct3_gt_hit / max(oct3_gt_tot, 1), 4),
        "m8_06_p12_24": int(bloom_fp_24["M8_06_ctrl_dry_fm_harm_bloom_no_oct"]),
        "m8_06_p12_19_24": int(m8_06),
        "m9_10_p12_24": int(bloom_fp_24["M9_10_ctrl_wet_fm_bloom_no_oct"]),
        "m9_10_p12_19_24": int(m9_10),
        "m9_12_p12_24": int(bloom_fp_24["M9_12_ctrl_m8_06_shift_p1"]),
        "m9_12_p12_19_24": int(m9_12),
        "max_m806_m912": int(max(m8_06, m9_12)),
        "ctrl_6_total_p12_19_24": int(ctrl6_p12_19_24),
        "m9_11": m911_info,
        "g01_sync_ctrl": {"fp_cnt_18": int(g01_sc_fp), "fp_cnt_a5_4": int(g01_sc_a5_fp), "n_a5": 4, "bad_ids": sorted(g01_sc_bad)},
    }


def _compute_union_diagnostics(
    raw_res: Dict[str, Dict[str, Any]], meta: Dict[str, Any], tb_mids: Sequence[str],
) -> Dict[str, Any]:
    gt_tot = 0
    u_core_tp = 0
    uc_tp = uc_fp = 0
    uc84_tp = uc84_fp = 0
    for mid in tb_mids:
        mm = meta[mid]
        notes = mm["notes"]
        for ci, tc in enumerate(mm["clusters"]):
            tcf = float(tc)
            act = [n for n in notes if float(n["onset_s"]) <= tcf + 0.015 and float(n["offset_s"]) > tcf + 0.030]
            gs = {int(n["pitch_snd"]) for n in act if MIDI_LO_88 <= int(n["pitch_snd"]) <= MIDI_HI_97}
            sh_sub: Set[int] = set()
            for n in act:
                kp, ks, sc = int(n.get("pitch_written", n["pitch_snd"])), int(n["pitch_snd"]), str(n["sounding_class"])
                if 12 <= ks < 21:
                    sh_sub.add(ks)
                if sc == "octave_doubled_0_m12" and 12 <= kp - 12 < 21:
                    sh_sub.add(kp - 12)
                elif sc == "octave_doubled_0_m24" and 12 <= kp - 24 < 21:
                    sh_sub.add(kp - 24)
            gt_tot += len(gs)
            u_core: Set[int] = set()
            for a in ("S1R-0", "S1R-A", "S1R-C", "S1R-D"):
                u_core.update(int(x) for x in raw_res[mid]["pred"][a][ci])
            u_core_tp += len(u_core & gs)
            u_cf_raw = {int(x) for x in raw_res[mid]["pred"]["S1R-0"][ci]} | {int(x) for x in raw_res[mid]["pred"]["S1R-C-fix"][ci]}
            u_cf_pri = {p for p in u_cf_raw if (p >= MIDI_LO_88 or p not in sh_sub)}
            uc_tp += len(u_cf_pri & gs)
            uc_fp += len(u_cf_pri - gs)
            u_cf_84 = {p for p in u_cf_raw if MIDI_LO_88 <= p <= 83}
            uc84_tp += len(u_cf_84 & gs)
            uc84_fp += len(u_cf_84 - gs)
    p_uc = uc_tp / (uc_tp + uc_fp) if (uc_tp + uc_fp) > 0 else 0.0
    r_uc = uc_tp / gt_tot if gt_tot > 0 else 0.0
    f_uc = (2.0 * p_uc * r_uc / (p_uc + r_uc)) if (p_uc + r_uc) > 0 else 0.0
    p_84 = uc84_tp / (uc84_tp + uc84_fp) if (uc84_tp + uc84_fp) > 0 else 0.0
    r_84 = uc84_tp / gt_tot if gt_tot > 0 else 0.0
    f_84 = (2.0 * p_84 * r_84 / (p_84 + r_84)) if (p_84 + r_84) > 0 else 0.0
    return {
        "union_s1r0_core_tp": int(u_core_tp),
        "union_s1r0_core_rec": round(u_core_tp / max(gt_tot, 1), 4),
        "union_s1r0_cfix_micro_f1": round(f_uc, 4),
        "union_s1r0_cfix_micro_f1_lt84": round(f_84, 4),
    }


def _build_cal_pack(br: Path, obs_g5s3: Any, ev6: Any) -> Tuple[Dict[str, Any], Dict[str, Any], Tuple[Any, Any]]:
    par_full = obs_g5s3.load_parents(verify_sha=True, branch_dir=br)
    s3_par = {k: par_full[k] for k in par_full if k not in ("g04_s3", "g05_s1", "g05_s2")}
    _, _, s2_skirt_cfg, _ = ev6.build_and_assert_b3_cfgs(par_full["g04_s3"], s3_par)
    f3_cfg_8 = par_full["g03_s2"].make_f3_frame_cfg(par_full["g03_s1"], max_poly=8)
    cals_g3 = par_full["g03_s2"].build_calibrations(s3_par)
    cal48_g4 = par_full["g04_s3"].calibrate_g04s3_zero_shot(par_full["g04_s2"].calibrate_g04s2_zero_shot(cals_g3["bank48"], cals_g3["cal48"], parents=s3_par))
    cal441_g4 = par_full["g04_s3"].calibrate_g04s3_zero_shot(par_full["g04_s2"].calibrate_g04s2_zero_shot(cals_g3["bank441"], cals_g3["cal441"], parents=s3_par))
    par_use = dict(s3_par)
    par_use["g04_s3"] = par_full["g04_s3"]
    return {"cal48_g4": cal48_g4, "cal441_g4": cal441_g4}, par_use, (s2_skirt_cfg, f3_cfg_8)


# ---------------------------------------------------------------------------
# Comprehensive `--selftest` (`ST-1..ST-6`, 0 real audio, 0 `board.json`, 0 `run_s1r/`)
# ---------------------------------------------------------------------------
def run_selftest(br: Path, self_p: Path) -> int:
    assert __debug__, "Selftest must NOT run with -O!"
    t0 = time.perf_counter()
    s1r_dir = br / "studies/G06_S1R_matched_res"
    run_dir_existed = (s1r_dir / "run_s1r").exists()

    # [PASS 1] LF, trailing newline, 0 at-signs, pure-import AST on all 3 S1R modules + 0 __pycache__
    for mp_p in (self_p, s1r_dir / "g06_s1r_frontend.py", s1r_dir / "g06_s1r_solvers.py"):
        raw = mp_p.read_bytes()
        assert b"\r" not in raw and raw.endswith(b"\n"), f"LF fail: {mp_p.name}"
        assert b"\x40" not in raw, f"Literal at-sign in {mp_p.name}"
        tr = ast.parse(raw.decode("utf-8"))
        te = [n for i, n in enumerate(tr.body) if isinstance(n, ast.Expr) and not (i == 0 and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))]
        assert te == [], f"Top-level expr in {mp_p.name}: {te}"
    skip_dirs = {"phase0c_baseline"}
    for d in (s1r_dir, br / "studies/G06_S1_upstream_rep", br / "benchmarks/G06"):
        pycs: List[Path] = []
        for root_d, dirs, _ in os.walk(d):
            dirs[:] = [dn for dn in dirs if dn not in skip_dirs and not dn.startswith("run_s1")]
            if "__pycache__" in dirs:
                pycs.append(Path(root_d) / "__pycache__")
        assert not pycs, f"Found __pycache__: {pycs}"
    print("[PASS 1] LF, trailing newline, at=0, pure-import AST (3 modules), 0 __pycache__")

    # [PASS 2] 71/71 hardcoded EXPECTED_SHAS + G06 seal receipts + 7 negative seal tests
    ev6 = load_mod("eval_g06_dev_st", br / "benchmarks/G06/eval_g06_dev.py", EXTRA_EXPECTED_SHAS["eval_g06_dev"])
    tracked, exp_shas = _all_tracked_paths(br, ev6, self_p)
    for k, exp in exp_shas.items():
        got = sha256_file(tracked[k])
        assert got == exp, f"SHA mismatch on {k}: {got} != {exp}"
    for sk in ("g06_seal_a", "g06_seal_b"):
        _check_seal_receipt(json.loads(tracked[sk].read_text(encoding="utf-8")), sk)
    for bad_rc in (
        {"blind_v6_queries_opened": True, "permanently_retired": False, "retries": 0, "file_sha256": ["a"]},
        {"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": 0, "file_sha256": 123},
        {"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": 0, "file_hashes": "bad"},
        {"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": 0},
        {"blind_v6_queries_opened": 0, "permanently_retired": False, "file_sha256": ["a"]},
        {"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": True, "file_sha256": ["a"]},
        {"blind_v6_queries_opened": 0, "permanently_retired": False, "retries": 1, "file_sha256": ["a"]},
    ):
        try:
            _check_seal_receipt(bad_rc, "neg")
            raise RuntimeError(f"Bad seal accepted: {bad_rc}")
        except AssertionError:
            pass
    print(f"[PASS 2] {len(exp_shas)}/71 EXPECTED_SHAS exact + seal receipt negative checks")

    # [PASS 3] 21-event audit hook + --out-dir lock
    assert len(FS_AUDIT_EVENTS) == 21
    for ev_req in ("glob.glob/2", "glob.iglob", "os.fwalk", "os.stat", "os.lstat"):
        assert ev_req in FS_AUDIT_EVENTS
    st_w = {"blocked": 0, "blocked_events": []}
    hk_w = _make_audit_hook("T_W", False, st_w)
    for ev, arg in (
        ("open", ("/x/blind_v6/a.wav", "rb")),
        ("os.listdir", ("/x/" + _PRIV_TOK,)),
        ("glob.glob/2", ("/x/expansion_bank_v2/*.wav",)),
        ("glob.glob/2", ("*.wav", False, "/x/blind_v6")),
        ("glob.iglob", ("/x/tier_b_blind_v5/*",)),
        ("os.fwalk", ("/x/AB-Lab",)),
        ("os.stat", ("/x/benchmarks/g06/tier_a_g06_blind_seal_receipt.json",)),
        ("open", ("/x/benchmarks/g06/../blind_v6/tier_a_g06_blind_seal_receipt.json", "rb")),
    ):
        try:
            hk_w(ev, arg)
            raise RuntimeError(f"Hook failed to block {ev} {arg}")
        except PermissionError:
            pass
    st_m = {"blocked": 0, "blocked_events": []}
    hk_m = _make_audit_hook("T_M", True, st_m, branch_prefix="c:/dot")
    hk_m("open", ("c:/dot/benchmarks/G06/tier_a_g06_blind_seal_receipt.json", "rb"))
    for bad_m in (
        "c:/dot/benchmarks/G06/sub/../tier_a_g06_blind_seal_receipt.json",
        "c:/dot/blind_v5/benchmarks/G06/tier_a_g06_blind_seal_receipt.json",
    ):
        try:
            hk_m("open", (bad_m, "rb"))
            raise RuntimeError(f"Path not blocked: {bad_m}")
        except PermissionError:
            pass
    for bad_od in (br / "studies/G06_S1_upstream_rep/run_x", s1r_dir / "blind_out"):
        try:
            _validate_out_dir(br, bad_od)
            raise RuntimeError(f"Bad out-dir accepted: {bad_od}")
        except ValueError:
            pass
    print("[PASS 3] 21-event audit hook, args[2], traversal, anchoring & --out-dir guards verified")

    ev1 = load_mod("eval_g06_s1_st", tracked["eval_g06_s1"], EXTRA_EXPECTED_SHAS["eval_g06_s1"])
    fe = load_mod("g06_s1_frontend_st", tracked["g06_s1_frontend"], EXTRA_EXPECTED_SHAS["g06_s1_frontend"])
    sv = load_mod("g06_s1_solvers_st", tracked["g06_s1_solvers"], EXTRA_EXPECTED_SHAS["g06_s1_solvers"])
    fr = load_mod("g06_s1r_frontend_st", tracked["g06_s1r_frontend"], EXTRA_EXPECTED_SHAS["g06_s1r_frontend"])
    srm = load_mod("g06_s1r_solvers_st", tracked["g06_s1r_solvers"], EXTRA_EXPECTED_SHAS["g06_s1r_solvers"])
    ev4 = load_mod("eval_g04_dev_st", tracked["eval_g04_dev"], exp_shas["eval_g04_dev"])
    obs_g5s3 = load_mod("g05_s3_st", tracked["G05_S3"], exp_shas["G05_S3"])
    cal_pack, par, cfgs = _build_cal_pack(br, obs_g5s3, ev6)
    b1_m = par["b1"]
    g04_s3 = par["g04_s3"]
    s2_skirt_cfg, f3_cfg_8 = cfgs
    fs_ref = float(b1_m.FS_REF)

    banks_by_sr: Dict[int, Dict[str, Any]] = {}
    for sr in (44100, 48000):
        b1_b = par["s3a"].MultiResParsevalBankS3(sr=sr)
        s3_b = fr.S3SCMMatchedBank(sr=sr, b1_mod=b1_m, b1_bank=b1_b, fe_mod=fe)
        geom = sv.CombGeometry(sr=sr, bank10=s3_b)
        banks_by_sr[sr] = {"b1": b1_b, "s3_bank": s3_b, "geom": geom}

    def _mk_tone(t: np.ndarray, sr: int, k: int, nh: int = 8, roll: float = 1.1, ph: float = 0.0) -> np.ndarray:
        f = fr.midi_to_hz(k)
        return sum((1.0 / (h ** roll)) * np.sin(2.0 * math.pi * h * f * t + ph * h) for h in range(1, nh + 1) if h * f < 0.5 * sr - 10.0)

    # [PASS 4] ST-1: `M = 3` lossless round-trip (mono L==R & stereo L!=R, 44.1/48 kHz) + `M = 1` non-NaN
    max_rt_rel = 0.0
    max_sc_diff = 0.0
    for sr in (44100, 48000):
        t = np.arange(sr * 2, dtype=np.float64) / float(sr)
        s48 = _mk_tone(t, sr, 48, 8, 1.1)
        s60 = _mk_tone(t, sr, 60, 8, 1.1, 0.5)
        w_mono = np.column_stack([s48, s48]) * (0.08 * fs_ref)
        w_ster = np.column_stack([0.85 * s48 + 0.20 * s60, 0.25 * s48 + 0.90 * np.roll(s60, 6)]) * (0.08 * fs_ref)
        c3 = fe.cluster_probe_centers(0.15, 1.85, 2.0, sr, 3)
        b1_b = banks_by_sr[sr]["b1"]
        s3_b = banks_by_sr[sr]["s3_bank"]
        cal_g4 = cal_pack["cal48_g4"] if sr == 48000 else cal_pack["cal441_g4"]
        n_b = s3_b.n_b
        for lbl_w, w in (("mono", w_mono), ("stereo", w_ster)):
            pr = float(fe.signal_power_ref(w))
            ex_ref = b1_b.extract(w, centers_samp=c3)
            v6_ref = np.mean(ex_ref["V_mr"], axis=0)
            fr_ref = {
                "v6": v6_ref, "p_raw_db": np.median(ex_ref["P_raw_db"], axis=0),
                "tbcr_db": np.median(ex_ref["TBCR_db"], axis=0), "f_peak_h1": ex_ref["f_peak_h1"],
                "h1_is_peak": ex_ref["h1_is_peak"], "mod_band_db": ex_ref["mod_band_db"],
                "n_frames": 3, "t_span": float(c3[-1] - c3[0]) / float(sr),
            }
            ex_s3, f3_rt, _ = s3_b.extract_cluster_both(w, c3, pr, win_bounds=None)
            assert len(ex_s3) == 21, f"Expected 21-key ex_s3, got {len(ex_s3)}"
            tr_j = np.maximum(v6_ref[0] + v6_ref[1], 1e-30)
            rel_err = float(np.max(np.abs(f3_rt["v6"] - v6_ref) / tr_j[None, :]))
            max_rt_rel = max(max_rt_rel, rel_err)
            assert rel_err <= 1e-12, f"ST-1 {sr} {lbl_w} v6 rel_err={rel_err}"
            sc_r = sv.solve_s1_0(fr_ref, cal_g4, g04_s3, s2_skirt_cfg, f3_cfg_8, par)
            sc_t = sv.solve_s1_0(f3_rt, cal_g4, g04_s3, s2_skirt_cfg, f3_cfg_8, par)
            sd = float(np.max(np.abs(sc_t - sc_r)))
            max_sc_diff = max(max_sc_diff, sd)
            assert sd <= 1e-12, f"ST-1 {sr} {lbl_w} solve_s1_0 diff={sd}"
        # `M = 1` non-NaN guard
        ex1, f1_rt, _ = s3_b.extract_cluster_both(w_ster, np.array([sr], dtype=np.int64), float(fe.signal_power_ref(w_ster)))
        assert np.all(np.isfinite(ex1["P_early"])) and np.all(np.isfinite(ex1["P_late"]))
        assert np.array_equal(ex1["P_early"], ex1["P_late"])
        assert np.all(np.isfinite(f1_rt["v6"])) and n_b == 443
    print(f"[PASS 4] ST-1: M=3 mono/stereo 44.1/48 kHz round-trip rel={max_rt_rel:.2e}, solve_s1_0 diff={max_sc_diff:.2e}, M=1 finite")

    # [PASS 5] ST-2: Synthetic `A2+C3+E3` `[45, 48, 52]` triad & solo `46` at `M = 5` (`44.1` & `48 kHz`)
    for sr in (44100, 48000):
        t = np.arange(sr * 2, dtype=np.float64) / float(sr)
        cal_g4 = cal_pack["cal48_g4"] if sr == 48000 else cal_pack["cal441_g4"]
        s3_b = banks_by_sr[sr]["s3_bank"]
        c5 = fe.cluster_probe_centers(0.15, 1.85, 2.0, sr, 5)
        for ks_exp in ((45, 48, 52), (46,)):
            sig = sum(_mk_tone(t, sr, k, 9, 1.05, 0.2 * i) for i, k in enumerate(ks_exp))
            w = np.column_stack([sig, sig]) * (0.08 * fs_ref)
            _, f3_c, _ = s3_b.extract_cluster_both(w, c5, float(fe.signal_power_ref(w)))
            sc_c = sv.solve_s1_0(f3_c, cal_g4, g04_s3, s2_skirt_cfg, f3_cfg_8, par)
            got_ks = sorted(MIDI_LO_97 + i for i in range(N_KEYS_97) if sc_c[i] > 0.0)
            assert got_ks == list(ks_exp), f"ST-2 {sr} expected {list(ks_exp)}, got {got_ks}"
    print("[PASS 5] ST-2: S1R-0-cal exact [45, 48, 52] triad & solo [46] at M=5 (44.1 & 48 kHz)")

    # [PASS 6] ST-3 + solver-parity + `count_f_nseg` parity
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float64) / float(sr)
    s45 = _mk_tone(t, sr, 45, 8, 1.1)
    s57 = _mk_tone(t, sr, 57, 8, 1.1, 0.6)
    s64 = _mk_tone(t, sr, 64, 8, 1.1, 1.1)
    w_t = np.column_stack([0.85 * s45 + 0.15 * s57 + 0.5 * s64, 0.20 * s45 + 0.90 * np.roll(s57, 5) + 0.5 * s64]) * (0.08 * fs_ref)
    c5 = fe.cluster_probe_centers(0.15, 1.85, 2.0, sr, 5)
    s3_b = banks_by_sr[sr]["s3_bank"]
    geom = banks_by_sr[sr]["geom"]
    ex_o, f3_o, _ = s3_b.extract_cluster_both(w_t, c5, float(fe.signal_power_ref(w_t)))
    ex_sw, f3_sw, _ = s3_b.extract_cluster_both(w_t[:, ::-1].copy(), c5, float(fe.signal_power_ref(w_t)))
    assert np.max(np.abs(ex_o["C_LL"] - ex_sw["C_RR"])) <= 1e-12
    assert np.max(np.abs(ex_o["C_LR"] - np.conj(ex_sw["C_LR"]))) <= 1e-12
    assert np.max(np.abs(f3_o["v6"][[1, 0, 2, 3, 5, 4]] - f3_sw["v6"])) / max(float(np.max(f3_o["v6"])), 1e-30) <= 1e-12
    # Exact 0.0 diff parity for flags-off variants vs frozen `sv.solve_s1_{a,c,d}` & `build_r4_base_for_core`
    assert np.array_equal(sv.solve_s1_a(ex_o, None, geom, fe)["scores"], srm.solve_s1r_a_fix(ex_o, geom, fe, sv, False, False)["scores"])
    assert np.array_equal(sv.solve_s1_c(ex_o, geom, fe)["scores"], srm.solve_s1r_c_var(ex_o, geom, fe, sv, False, False, False)["scores"])
    assert np.array_equal(sv.solve_s1_d(ex_o, fe, enable_p19=False)["scores"], srm.solve_s1r_d_fix(ex_o, fe, sv, False, False)["scores"])
    sc_dummy = np.full(N_KEYS_97, -1.0, dtype=np.float64)
    sc_dummy[45 - 12] = 1.0
    sc_dummy[64 - 12] = 1.0
    b_ref = sv.build_r4_base_for_core({"scores": sc_dummy, "selected": [45, 64]}, ex_o, geom, fe)
    b_new = srm.build_s1r0_mvdr_base(sc_dummy, ex_o, geom, sv)
    assert np.array_equal(b_ref["res_LL"], b_new["res_LL"]) and np.array_equal(b_ref["res_LR"], b_new["res_LR"])
    # `count_f_nseg` vs `fe.compute_f_bicoh_hpl`
    wc = fe.WinCache()
    for km_t, sp_t in ((45, 0.05), (45, 0.50), (52, 0.80), (67, 1.00), (45, 0.03)):
        fk_t = fr.midi_to_hz(km_t)
        n_fast = fr.count_f_nseg(fk_t, 0.1, 0.1 + sp_t, 2.0, sr)
        n_ref = int(fe.compute_f_bicoh_hpl(w_t, sr, fk_t, [0.1], 2.0, wc, max_span_s=sp_t, harm_ratio=2, strict_bounds=True)["F_nseg"])
        assert n_fast == n_ref, f"count_f_nseg mismatch k={km_t} sp={sp_t}: {n_fast} != {n_ref}"
    # 0.5x / 2.0x invariance across all 13 arms + S1R-P8-G_inferred, and L<->R on pure SCM + G_inferred
    w_rep = np.zeros((sr * 3, 2), dtype=np.float64)
    t_r = np.arange(sr * 3, dtype=np.float64) / float(sr)
    sg45 = _mk_tone(t_r, sr, 45, 8, 1.1)
    sg57 = _mk_tone(t_r, sr, 57, 8, 1.1, 0.6)
    m_e = (t_r >= 0.1) & (t_r < 1.2)
    m_l = (t_r >= 1.5) & (t_r < 2.6)
    w_rep[m_e, 0] = 0.8 * sg45[m_e]
    w_rep[m_e, 1] = 0.3 * sg45[m_e]
    w_rep[m_l, 0] = 0.8 * sg45[m_l] + 0.15 * sg57[m_l]
    w_rep[m_l, 1] = 0.3 * sg45[m_l] + 0.85 * sg57[m_l]
    w_rep *= (0.12 * fs_ref)
    r0 = _eval_wav_all_arms(w_rep, sr, 3.0, [0.1, 1.5], [], False, banks_by_sr[sr], cal_pack["cal441_g4"], cfgs, par, ev4, fe, sv, srm, True)
    rh = _eval_wav_all_arms(0.5 * w_rep, sr, 3.0, [0.1, 1.5], [], False, banks_by_sr[sr], cal_pack["cal441_g4"], cfgs, par, ev4, fe, sv, srm, True)
    r2 = _eval_wav_all_arms(2.0 * w_rep, sr, 3.0, [0.1, 1.5], [], False, banks_by_sr[sr], cal_pack["cal441_g4"], cfgs, par, ev4, fe, sv, srm, True)
    rsw = _eval_wav_all_arms(w_rep[:, ::-1].copy(), sr, 3.0, [0.1, 1.5], [], False, banks_by_sr[sr], cal_pack["cal441_g4"], cfgs, par, ev4, fe, sv, srm, True)
    for a in srm.ALL_S1R_ARMS:
        dc = max(float(np.max(np.abs(r0["scores"][a] - rh["scores"][a]))), float(np.max(np.abs(r0["scores"][a] - r2["scores"][a]))))
        assert dc <= 1e-12, f"ST-3 {a} scale diff={dc}"
        if a in srm.PURE_SCM_ARMS:
            dl = float(np.max(np.abs(r0["scores"][a] - rsw["scores"][a])))
            assert dl <= 1e-12, f"ST-3 {a} L<->R diff={dl}"

    def _gmap(res_d: Dict[str, Any]) -> Dict[Tuple[int, int], float]:
        return {(ci, int(c["pitch_midi"])): float(c["raw_score"]) for ci, cl in enumerate(res_d["g_inf_by_cl"]) for c in cl}

    gm0, gmh, gm2, gms = _gmap(r0), _gmap(rh), _gmap(r2), _gmap(rsw)
    assert set(gm0) == set(gmh) == set(gm2) and max((abs(gm0[k] - gmh[k]) for k in gm0), default=0.0) <= 1e-12 and max((abs(gm0[k] - gm2[k]) for k in gm0), default=0.0) <= 1e-12
    if np.array_equal(r0["scores"]["S1R-0"] > 0.0, rsw["scores"]["S1R-0"] > 0.0):
        assert set(gm0) == set(gms) and max((abs(gm0[k] - gms[k]) for k in gm0), default=0.0) <= 1e-12
    print("[PASS 6] ST-3: 0.5x/2.0x <= 1e-12 (13 arms + G_inf), L<->R <= 1e-12 (bank + pure SCM), 0.0-diff solver & nseg parity")

    # [PASS 7] ST-4: 24 in-memory digital-silence probes -> 0 FP across all 13 arms + G_inferred
    dtot, dfp, dinf = _eval_digital_silence_24(banks_by_sr, cal_pack, cfgs, par, ev4, fe, sv, srm)
    assert dtot == 24 and all(v == 0 for v in dfp.values()) and len(dinf) == 0
    ex_z, _, _ = s3_b.extract_cluster_both(np.zeros((sr, 2), dtype=np.float64), np.array([10000, 20000, 30000], dtype=np.int64), 0.0)
    assert len(srm.solve_s1r_a_fix(ex_z, geom, fe, sv)["selected"]) == 0
    assert len(srm.solve_s1r_c_var(ex_z, geom, fe, sv, True, True, True)["selected"]) == 0
    assert len(srm.solve_s1r_d_fix(ex_z, fe, sv)["selected"]) == 0
    print("[PASS 7] ST-4: 24/24 digital-silence probes 0 FP (all 13 arms + G_inf) & raw zero-energy solvers 0 FP")

    # [PASS 8] ST-5(a,b,c): `E89-G10` adaptive tie-preserving equal-mass `M = 10` `ece_tie`
    rng = np.random.default_rng(2026089)
    p_a = np.full(10, 0.25, dtype=np.float64)
    y_a = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64)
    e_a, nb_a, nu_a = srm.compute_ece_tie_m10(p_a, y_a, M=10)
    assert abs(e_a - 0.05) <= 1e-15 and nb_a == 1 and nu_a == 1, f"ST-5a fail: {(e_a, nb_a, nu_a)}"
    for _ in range(100):
        pm = rng.permutation(10)
        ep, nbp, _ = srm.compute_ece_tie_m10(p_a[pm], y_a[pm], M=10)
        assert abs(ep - e_a) <= 1e-15 and nbp == 1
    p_b = np.clip(0.185 + rng.normal(0.0, 0.05, size=50000), 0.001, 0.999)
    y_b = (rng.random(50000) < p_b).astype(np.float64)
    e_b, nb_b, _ = srm.compute_ece_tie_m10(p_b, y_b, M=10)
    assert e_b < 0.05 and nb_b == 10, f"ST-5b fail: {(e_b, nb_b)}"
    p_c = np.concatenate([np.full(400, 0.10), np.clip(rng.uniform(0.11, 0.90, size=600), 0.0, 1.0)])
    y_c = (rng.random(1000) < p_c).astype(np.float64)
    e_c, nb_c, _ = srm.compute_ece_tie_m10(p_c, y_c, M=10)
    for _ in range(20):
        pm = rng.permutation(1000)
        ep, nbp, _ = srm.compute_ece_tie_m10(p_c[pm], y_c[pm], M=10)
        assert ep == e_c and nbp == nb_c, f"ST-5c perm fail: {ep} != {e_c}"
    cm0 = srm.calibration_metrics_s1r(np.empty(0), np.empty(0))
    assert isinstance(cm0, dict) and cm0["n"] == 0 and cm0["low_n_flag"] is True and cm0["ece_tie"] is None and cm0["ece_tie_n_bins"] == 0 and cm0["n_unique_p"] == 0 and cm0["high_conf_fp_ge_080"] == 0
    print(f"[PASS 8] ST-5(a,b,c): ece_tie const={e_a:.4f}(1 bin), cont={e_b:.4f}(10 bins), mixed perm-diff=0.0, empty dict ok")

    # [PASS 9] ST-6(a,b,c) + 227-item catalog check (`"eid" not in j`, `n_ctrl6_slots == 18`)
    assert r0["g_meas_max_diff"] == 0.0 and np.array_equal(r0["scores"]["S1R-P8-G"], r0["scores"]["S1R-0"])
    # (b) Orthogonal-pan `A2+A3` -> `True`; co-panned solo `A2` with `P[h2] <= sqrt(P[h1]*P[h3])` -> `False`
    w_op = np.column_stack([_mk_tone(t, sr, 45, 8, 1.0), _mk_tone(t, sr, 57, 8, 1.0, 0.3)]) * (0.08 * fs_ref)
    w_sa = np.column_stack([_mk_tone(t, sr, 45, 8, 1.0), _mk_tone(t, sr, 45, 8, 1.0)]) * (0.08 * fs_ref)
    sc45 = np.full(N_KEYS_97, -1.0, dtype=np.float64)
    sc45[45 - 12] = 1.0
    ex_op, _, _ = s3_b.extract_cluster_both(w_op, c5, float(fe.signal_power_ref(w_op)))
    ex_sa, _, _ = s3_b.extract_cluster_both(w_sa, c5, float(fe.signal_power_ref(w_sa)))
    bo = srm.build_s1r0_mvdr_base(sc45, ex_op, geom, sv)
    bs = srm.build_s1r0_mvdr_base(sc45, ex_sa, geom, sv)
    rp_op = srm.compute_res_p_mvdr_p8_slot(45, ex_op, bo, geom)
    rp_sa = srm.compute_res_p_mvdr_p8_slot(45, ex_sa, bs, geom)
    imp_op = bool((ex_op["P_tot"][45, 0] > 1.2 * ex_op["B_tot"][45, 0] + 1e-8 * ex_op["p_ref"]) and (rp_op / max(ex_op["P_tot"][45, 0], 1e-18 * ex_op["p_ref"]) > 0.02))
    imp_sa = bool((ex_sa["P_tot"][45, 0] > 1.2 * ex_sa["B_tot"][45, 0] + 1e-8 * ex_sa["p_ref"]) and (rp_sa / max(ex_sa["P_tot"][45, 0], 1e-18 * ex_sa["p_ref"]) > 0.02))
    assert imp_op is True, f"ST-6b ortho-pan A2+A3 failed: rp={rp_op}, p={ex_op['P_tot'][45, 0]}"
    assert imp_sa is False, f"ST-6b co-pan solo A2 failed: rp={rp_sa}, p={ex_sa['P_tot'][45, 0]}"
    # (c) Infeasible grid -> `tau_dev == 1.01`, 0 admitted, clean schema
    p8_inf = srm.calibrate_s1r_p8_g(
        [{"mix_id": "G03_TB::m1", "raw_score": 2.0, "is_tp": True, "improves_res_M": True},
         {"mix_id": "G03_TB::m1", "raw_score": -1.0, "is_tp": False, "improves_res_M": True}] * 5,
        [], [], 18, [],
        [{"mix_id": "G06_TA::R0_03", "raw_score": 50.0, "is_tp": False, "improves_res_M": True}],
        {"G03_TB::m1": (10, 0, 5)}, sv,
    )
    assert p8_inf["tau_dev"] == 1.01 and p8_inf["r0_03_04_inf_fp_at_tau"] == 0 and p8_inf["prior_42"]["inferred_only_tau"]["n"] == 0
    _check_json_hygiene(p8_inf)
    # 227-item catalog check (metadata only)
    s0_m = load_mod("s0_st", tracked["run_g06_s0_funnel"], exp_shas["run_g06_s0_funnel"])
    mods_st = {
        "ev_g05": load_mod("ev5_st", tracked["eval_g05_dev"], exp_shas["eval_g05_dev"]),
        "ev_g04": ev4,
        "helpers": load_mod("g01_st", tracked["g01_adapter"], exp_shas["g01_adapter"]),
    }
    audit_st = json.loads(tracked["g02_pitch_audit"].read_text(encoding="utf-8"))
    cls_st = {(r["slug"], int(r["track_id"])): str(r["classification"]) for r in audit_st["tracks"]}
    jobs_st, meta_st, _ = ev1._build_catalog_s1(br, br.parents[1], ev6, s0_m, mods_st, cls_st)
    assert len(jobs_st) == 227 and all("eid" not in j for j in jobs_st)
    n_c6 = sum(len(meta_st[f"G06_TA::{eid}"]["clusters"]) for eid in ALL_OVT_CTRL_6)
    assert n_c6 == 18, f"Expected n_ctrl6_slots == 18, got {n_c6}"
    assert (s1r_dir / "run_s1r").exists() == run_dir_existed, "run_s1r created during --selftest!"
    print("[PASS 9] ST-6(a,b,c) (0-diff, ortho=True/solo=False, tau=1.01) & 227-item catalog (eid=0, ctrl6=18) verified")

    print(f"ALL 9/9 SELFTEST CHECKS PASSED in {time.perf_counter() - t0:.2f}s!")
    return 0


# ---------------------------------------------------------------------------
# Main Execution (Single-Shot `G06-S1R`, `0` retries, `0` `S1R-b`)
# ---------------------------------------------------------------------------
def main() -> int:
    assert __debug__, "Must NOT run with -O!"
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    br = Path(__file__).resolve().parents[2]
    root = br.parents[1]
    self_p = Path(__file__).resolve()

    ap = argparse.ArgumentParser(description="G06-S1R matched-resolution upstream decoupling runner (dev ONLY).")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=br / "studies/G06_S1R_matched_res/run_s1r")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--worker-timeout-s", type=float, default=7200.0)
    args = ap.parse_args()

    if args.selftest:
        return run_selftest(br, self_p)

    out_res = _validate_out_dir(br, args.out_dir)
    install_audit_guard("G06_S1R_MAIN", allow_public_receipts=True, branch_prefix=str(br.resolve()))
    t_all = time.perf_counter()

    ev6 = load_mod("eval_g06_dev_m", br / "benchmarks/G06/eval_g06_dev.py", EXTRA_EXPECTED_SHAS["eval_g06_dev"])
    tracked, exp_shas = _all_tracked_paths(br, ev6, self_p)
    sha_pre = {k: sha256_file(p) for k, p in tracked.items()}
    for k, exp in exp_shas.items():
        assert sha_pre[k] == exp, f"PRE SHA mismatch on {k}: {sha_pre[k]} != {exp}"
    for sk in ("g06_seal_a", "g06_seal_b"):
        _check_seal_receipt(json.loads(tracked[sk].read_text(encoding="utf-8")), sk)

    c_free_pre = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)
    assert c_free_pre >= 10.0, f"C: free {c_free_pre} GB < 10.0 GB"

    board_p = root / "coordination/board.json"
    board_orig: Optional[bytes] = None
    board_own_entry: Optional[Dict[str, Any]] = None
    bmod: Any = None
    board_stack = contextlib.ExitStack()
    out_res.mkdir(parents=True, exist_ok=True)
    prog_p = out_res / "progress.json"
    try:
        if board_p.is_file():
            bmod = load_mod("coord_board_s1rm", root / "coordination/board.py")
            with bmod.transaction() as bd:
                if "cpu" in bd.setdefault("active", {}):
                    raise RuntimeError(f"board.json cpu slot already occupied: {bd['active']['cpu']}")
                board_orig = board_p.read_bytes()
                board_stack.enter_context(bmod.lock("cpu"))
                board_own_entry = {
                    "agent": "gemini",
                    "task": "eval_g06_s1r",
                    "pid": os.getpid(),
                    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                bd["active"]["cpu"] = dict(board_own_entry)

        ev1 = load_mod("eval_g06_s1_m", tracked["eval_g06_s1"], EXTRA_EXPECTED_SHAS["eval_g06_s1"])
        fe = load_mod("g06_s1_frontend_m", tracked["g06_s1_frontend"], EXTRA_EXPECTED_SHAS["g06_s1_frontend"])
        sv = load_mod("g06_s1_solvers_m", tracked["g06_s1_solvers"], EXTRA_EXPECTED_SHAS["g06_s1_solvers"])
        fr = load_mod("g06_s1r_frontend_m", tracked["g06_s1r_frontend"], EXTRA_EXPECTED_SHAS["g06_s1r_frontend"])
        srm = load_mod("g06_s1r_solvers_m", tracked["g06_s1r_solvers"], EXTRA_EXPECTED_SHAS["g06_s1r_solvers"])
        s0_mod = load_mod("run_g06_s0_funnel_m", tracked["run_g06_s0_funnel"], exp_shas["run_g06_s0_funnel"])
        obs_g5s3 = load_mod("g05_s3_m", tracked["G05_S3"], exp_shas["G05_S3"])

        t_cal = time.perf_counter()
        cal_pack, par, cfgs = _build_cal_pack(br, obs_g5s3, ev6)
        print(f"[eval_g06_s1r] Calibrations built in {time.perf_counter() - t_cal:.2f}s (0 real audio)", flush=True)

        mods = {
            "ev_g05": load_mod("ev_g05_s1rm", tracked["eval_g05_dev"], exp_shas["eval_g05_dev"]),
            "ev_g04": load_mod("ev_g04_s1rm", tracked["eval_g04_dev"], exp_shas["eval_g04_dev"]),
            "helpers": load_mod("g01_ad_s1rm", tracked["g01_adapter"], exp_shas["g01_adapter"]),
        }
        audit = json.loads(tracked["g02_pitch_audit"].read_text(encoding="utf-8"))
        cls_map = {(r["slug"], int(r["track_id"])): str(r["classification"]) for r in audit["tracks"]}

        jobs, meta, mpaths = ev1._build_catalog_s1(br, root, ev6, s0_mod, mods, cls_map)
        for j in jobs:
            j.pop("eid", None)
        seen_res_paths = {p.resolve() for p in tracked.values()}
        for k, mp_p in mpaths.items():
            rp = mp_p.resolve()
            if k not in tracked and rp not in seen_res_paths:
                tracked[k] = mp_p
                sha_pre[k] = sha256_file(mp_p)
                seen_res_paths.add(rp)

        jobs_sched = sorted(jobs, key=lambda d: (-float(d["est_cost"]), d["mix_id"]))
        nw = max(1, min(int(args.workers), len(jobs_sched)))
        print(f"[eval_g06_s1r] items={len(jobs)} workers={nw} C_free={c_free_pre}GB", flush=True)

        ctx = mp.get_context("spawn")
        wq, oq = ctx.Queue(), ctx.Queue()
        for j in jobs_sched:
            wq.put(j)
        for _ in range(nw):
            wq.put(None)
        procs = [ctx.Process(target=_worker_fn, args=(wid, str(br), cal_pack, wq, oq)) for wid in range(nw)]
        ev1._write_progress_atomic(prog_p, "init", 0, len(jobs), nw, t_all, None)
        for p in procs:
            p.start()
        raw_res, inits, wt, w_blocked = ev1._collect_stream(procs, oq, args.worker_timeout_s, len(jobs), prog_p, t_all)
        assert len(raw_res) == len(jobs) == 227, f"Incomplete coverage: {len(raw_res)}/227"
        print(f"[eval_g06_s1r] workers done in {time.perf_counter() - t_all:.2f}s (init max={max(inits):.1f}s, w min/max={min(wt.values()):.1f}/{max(wt.values()):.1f}s)", flush=True)

        # In-memory `24`-probe digital silence suite (excluded from `n_items_scheduled == 227`)
        banks_main: Dict[int, Dict[str, Any]] = {}
        for sr_m in (44100, 48000):
            b1_b = par["s3a"].MultiResParsevalBankS3(sr=sr_m)
            s3_b = fr.S3SCMMatchedBank(sr=sr_m, b1_mod=par["b1"], b1_bank=b1_b, fe_mod=fe)
            banks_main[sr_m] = {"b1": b1_b, "s3_bank": s3_b, "geom": sv.CombGeometry(sr=sr_m, bank10=s3_b)}
        dig_tot, dig_fp_map, dig_inf_rows = _eval_digital_silence_24(banks_main, cal_pack, cfgs, par, mods["ev_g04"], fe, sv, srm)

        arm_names = list(srm.ALL_S1R_ARMS)
        tb_mids = sorted(m for m, d in meta.items() if d["suite"].endswith("_TB"))
        prior_mids = [m for m in tb_mids if not m.startswith("G06_TB::")]
        g06_mids = [m for m in tb_mids if m.startswith("G06_TB::")]
        assert len(tb_mids) == 60 and len(prior_mids) == 42 and len(g06_mids) == 18

        tb_scores = {a: _score_tb_arm_s1r(a, raw_res, meta, tb_mids) for a in arm_names}
        ta_scores = {a: _score_ta_controls_arm_s1r(a, raw_res, meta, dig_tot, dig_fp_map[a]) for a in arm_names}

        max_g_diff = max(float(r["g_meas_max_diff"]) for r in raw_res.values())
        assert max_g_diff == 0.0, f"S1R-P8-G measured_only diverged from S1R-0: {max_g_diff}"

        # Parity checks vs `G06-S0` (`prior_42`) & `G06-S1a` (`all_60`)
        s0_got = tb_scores["S1R-0"]["prior_42"]
        s0_parity = {
            "anchor": S0_PARITY_ANCHOR,
            "got": {k: s0_got[k] for k in ("tp", "fp", "fn", "macro_f1", "micro_f1", "micro_r", "micro_p")},
            "exact_counts": bool(s0_got["tp"] == S0_PARITY_ANCHOR["tp"] and s0_got["fp"] == S0_PARITY_ANCHOR["fp"] and s0_got["fn"] == S0_PARITY_ANCHOR["fn"]),
            "exact_4dp": bool(s0_got["macro_f1"] == S0_PARITY_ANCHOR["macro_f1"] and s0_got["micro_f1"] == S0_PARITY_ANCHOR["micro_f1"]),
        }
        s1a_got = tb_scores["S1R-0"]["all_60"]
        s1a_parity = {
            "anchor": S1A_PARITY_ANCHOR,
            "got": {k: s1a_got[k] for k in ("tp", "fp", "fn", "macro_f1", "micro_f1", "micro_r", "micro_p")},
            "exact_counts": bool(s1a_got["tp"] == S1A_PARITY_ANCHOR["tp"] and s1a_got["fp"] == S1A_PARITY_ANCHOR["fp"] and s1a_got["fn"] == S1A_PARITY_ANCHOR["fn"]),
            "exact_4dp": bool(s1a_got["macro_f1"] == S1A_PARITY_ANCHOR["macro_f1"] and s1a_got["micro_f1"] == S1A_PARITY_ANCHOR["micro_f1"]),
        }

        def _delta_micro(a_sub: Dict[str, Any], b_sub: Dict[str, Any]) -> Tuple[int, int, float, float]:
            dtp = int(a_sub["tp"] - b_sub["tp"])
            dpred = int(a_sub["n_pred"] - b_sub["n_pred"])
            amr = a_sub["tp"] / (a_sub["tp"] + a_sub["fn"]) if (a_sub["tp"] + a_sub["fn"]) > 0 else 0.0
            bmr = b_sub["tp"] / (b_sub["tp"] + b_sub["fn"]) if (b_sub["tp"] + b_sub["fn"]) > 0 else 0.0
            amp = a_sub["tp"] / (a_sub["tp"] + a_sub["fp"]) if (a_sub["tp"] + a_sub["fp"]) > 0 else 0.0
            bmp = b_sub["tp"] / (b_sub["tp"] + b_sub["fp"]) if (b_sub["tp"] + b_sub["fp"]) > 0 else 0.0
            return dtp, dpred, round(amr - bmr, 4), round(amp - bmp, 4)

        # Paired stats vs `S1R-0` (`m_local = 10` & `m_core = 3` Holm; `S1R-0-cal` has `null` Holm sentinels)
        paired_vs_s1r0: Dict[str, Any] = {}
        raw_p1_m10: Dict[str, Dict[str, Optional[float]]] = {"all_60": {}, "prior_42": {}, "g06_18": {}}
        raw_p1_m3: Dict[str, Dict[str, Optional[float]]] = {"all_60": {}, "prior_42": {}, "g06_18": {}}
        base_map = tb_scores["S1R-0"]["_f1_raw_map"]
        for a in ("S1R-0-cal",) + srm.LOCAL_NONBASE_ARMS:
            amap = tb_scores[a]["_f1_raw_map"]
            entry: Dict[str, Any] = {}
            for sp_k, mids_k, s_off in (("all_60", tb_mids, 1), ("prior_42", prior_mids, 2), ("g06_18", g06_mids, 3)):
                diffs = np.array([amap[m] - base_map[m] for m in mids_k], dtype=np.float64)
                st = ev1._paired_summary(diffs, seed=BOOT_SEED + s_off, n_boot=BOOT_B)
                if a in srm.LOCAL_NONBASE_ARMS:
                    raw_p1_m10[sp_k][a] = st["_p1_t_raw"]
                if a in srm.CORE_S1R_ARMS:
                    raw_p1_m3[sp_k][a] = st["_p1_t_raw"]
                dtp, dpred, dmr, dmp = _delta_micro(tb_scores[a][sp_k], tb_scores["S1R-0"][sp_k])
                entry[sp_k] = {
                    **_strip_priv(st),
                    "total_tp_delta": dtp, "total_pred_delta": dpred,
                    "delta_micro_r": dmr, "delta_micro_p": dmp,
                }
            paired_vs_s1r0[a] = entry
        for sp_k in ("all_60", "prior_42", "g06_18"):
            hm10 = ev1._holm_adjust(raw_p1_m10[sp_k])
            hm3 = ev1._holm_adjust(raw_p1_m3[sp_k])
            for a in paired_vs_s1r0:
                paired_vs_s1r0[a][sp_k]["p1_t_holm_m10"] = hm10.get(a)
                paired_vs_s1r0[a][sp_k]["p1_t_holm_m3"] = hm3.get(a)

        # Head-to-head paired contrasts (`v1.2 L124`, both `all_60` & `g06_18`)
        contrast_specs = (
            ("s1r0cal_vs_s1r0", "S1R-0-cal", "S1R-0"),
            ("c_vs_a", "S1R-C", "S1R-A"),
            ("cf1_vs_c", "S1R-C-f1", "S1R-C"),
            ("cf2_vs_c", "S1R-C-f2", "S1R-C"),
            ("cf3_vs_c", "S1R-C-f3", "S1R-C"),
            ("cfix_vs_c", "S1R-C-fix", "S1R-C"),
            ("afix_vs_a", "S1R-A-fix", "S1R-A"),
            ("dfix_vs_d", "S1R-D-fix", "S1R-D"),
            ("rc_vs_s1r_0", "S1R-RC", "S1R-0"),
            ("rc_vs_cfix", "S1R-RC", "S1R-C-fix"),
        )
        contrasts: Dict[str, Any] = {}
        for cname, ca, cb in contrast_specs:
            c_ent: Dict[str, Any] = {}
            for sp_k, mids_k, s_off in (("all_60", tb_mids, 10), ("g06_18", g06_mids, 11)):
                diffs = np.array([tb_scores[ca]["_f1_raw_map"][m] - tb_scores[cb]["_f1_raw_map"][m] for m in mids_k], dtype=np.float64)
                st = ev1._paired_summary(diffs, seed=BOOT_SEED + s_off, n_boot=BOOT_B)
                c_ent[sp_k] = {
                    **_strip_priv(st),
                    "total_tp_delta": int(tb_scores[ca][sp_k]["tp"] - tb_scores[cb][sp_k]["tp"]),
                }
            contrasts[cname] = c_ent

        # Scalar `r0_scale_invariance[a]` + int `r0_scale_n_diffs[a]` & `lr_swap_invariance[a]` + `lr_swap_n_set_diffs[a]`
        r0_inv: Dict[str, float] = {}
        r0_ndiffs: Dict[str, int] = {}
        k01, k02 = "G06_TA::R0_01_scale_05x_3trk_plate", "G06_TA::R0_02_scale_20x_3trk_plate"
        for a in arm_names:
            s1 = np.asarray(raw_res[k01]["full_scores"][a], dtype=np.float64)
            s2 = np.asarray(raw_res[k02]["full_scores"][a], dtype=np.float64)
            r0_inv[a] = float(np.max(np.abs(s1 - s2))) if s1.size else 0.0
            r0_ndiffs[a] = int(sum(1 for x, y in zip(raw_res[k01]["pred"][a], raw_res[k02]["pred"][a]) if set(x) != set(y)))
        gm1 = raw_res[k01]["full_scores"].get("S1R-P8-G_inferred", {})
        gm2 = raw_res[k02]["full_scores"].get("S1R-P8-G_inferred", {})
        if set(gm1) != set(gm2):
            r0_inv["S1R-P8-G_inferred"] = 1e9
            r0_ndiffs["S1R-P8-G_inferred"] = int(len(set(gm1) ^ set(gm2)))
        else:
            r0_inv["S1R-P8-G_inferred"] = float(max((abs(float(gm1[k]) - float(gm2[k])) for k in gm1), default=0.0))
            r0_ndiffs["S1R-P8-G_inferred"] = 0

        swap_inv: Dict[str, float] = {a: 0.0 for a in arm_names}
        swap_inv["S1R-P8-G_inferred"] = 0.0
        swap_ndiffs: Dict[str, int] = {a: 0 for a in arm_names}
        swap_ndiffs["S1R-P8-G_inferred"] = 0
        for k in SWAP_AUDIT_KEYS:
            for a, dv in raw_res[k].get("swap_diffs", {}).items():
                swap_inv[a] = max(swap_inv.get(a, 0.0), float(dv))
            for a, nd in raw_res[k].get("swap_set_diffs", {}).items():
                swap_ndiffs[a] = swap_ndiffs.get(a, 0) + int(nd)

        wm_g = _score_within_mix_grec(raw_res, tb_mids, ev1)

        # Principle 8 `S1R-P8-G` calibration (strictly on `prior_42`, `tau in [0.01..0.99]`, `1.01` sentinel)
        prior_inf = [r for m in prior_mids for r in raw_res[m]["g_inf_rows"] if not bool(r.get("is_sub_a0_shadow", False))]
        g06_inf = [r for m in g06_mids for r in raw_res[m]["g_inf_rows"] if not bool(r.get("is_sub_a0_shadow", False))]
        ctrl_inf: List[Dict[str, Any]] = []
        n_ctrl6_slots = 0
        for eid in ALL_OVT_CTRL_6:
            mk = f"G06_TA::{eid}"
            ctrl_inf.extend(r for r in raw_res[mk]["g_inf_rows"] if not bool(r.get("is_sub_a0_shadow", False)))
            n_ctrl6_slots += len(meta[mk]["clusters"])
        r0_rest_rows: List[Dict[str, Any]] = []
        for mk, rr in raw_res.items():
            if mk.startswith("G06_TA::") and meta[mk]["eid"].startswith(SILENCE_CTRL_2_PREF):
                r0_rest_rows.extend(rr.get("g_rest_inf_rows", []))
            dig_inf_rows.extend(rr.get("g_dig_zero_inf_rows", []))
        meas_counts = {
            m: (tb_scores["S1R-0"]["per_mix"][m]["tp"], tb_scores["S1R-0"]["per_mix"][m]["fp"], tb_scores["S1R-0"]["per_mix"][m]["fn"])
            for m in tb_mids
        }
        p8_out = srm.calibrate_s1r_p8_g(prior_inf, g06_inf, ctrl_inf, n_ctrl6_slots, dig_inf_rows, r0_rest_rows, meas_counts, sv)
        p8_out["measured_only_max_diff_vs_s1r_0"] = float(max_g_diff)
        p8_out["g_rest_inf_cnt_total"] = int(sum(int(r["g_rest_inf_cnt"]) for r in raw_res.values()))

        # Promotion gate strictly on the `10` local non-baseline arms (`v1.2 section 6`)
        s10_r0_fp = ta_scores["S1R-0"]["r0_03_04_reverb_tail_rest_fp"]
        s10_bloom = ta_scores["S1R-0"]["max_m806_m912"]
        s10_m910 = ta_scores["S1R-0"]["m9_10_p12_19_24"]
        gate_check: Dict[str, Any] = {}
        for a in srm.LOCAL_NONBASE_ARMS:
            tc = ta_scores[a]
            ps = paired_vs_s1r0[a]
            g1 = bool(ps["all_60"]["mean_6dp"] is not None and ps["all_60"]["mean_6dp"] >= 0.0250 and ps["all_60"]["p1_t"] is not None and ps["all_60"]["p1_t"] < 0.05)
            g2 = bool(ps["g06_18"]["mean_6dp"] is not None and ps["g06_18"]["mean_6dp"] > 0.0)
            g3 = bool(ps["all_60"]["total_tp_delta"] > 0 and ps["all_60"]["delta_micro_r"] > 0.0)
            g4 = bool(
                tc["digital_silence_rest_fp"] == 0
                and tc["digital_silence_manifest_rest_fp"] == 0
                and tc["r0_03_04_reverb_tail_rest_fp"] <= s10_r0_fp
                and tc["r0_03_04_sub_a0_rest_fp"] == 0
                and tc["oct_ctrl_3_frames"] == 0
                and tc["g01_sync_ctrl"]["fp_cnt_18"] <= 1
            )
            g5_bloom = bool(tc["max_m806_m912"] <= s10_bloom and tc["m9_10_p12_19_24"] <= s10_m910)
            g5_r0 = bool(a in r0_inv and float(r0_inv[a]) <= 1e-12 and int(r0_ndiffs[a]) == 0)
            sw_cap = 1e-12 if a in srm.PURE_SCM_ARMS else 1e-3
            g5_sw = bool(float(swap_inv[a]) <= sw_cap)
            g5 = bool(g5_bloom and g5_r0 and g5_sw)
            gate_check[a] = {
                "g1_all60": g1, "g2_g06_gt0": g2, "g3_tp_gt0": g3, "g4_safety": g4,
                "g5_bloom": g5_bloom, "g5_r0_inv": g5_r0, "g5_swap_inv": g5_sw,
                "g5_all": g5, "all_pass": bool(g1 and g2 and g3 and g4 and g5),
            }

        # Diagnostics (`v1.2 L131`)
        u_diag = _compute_union_diagnostics(raw_res, meta, tb_mids)
        m909_k = "G06_TA::M9_09_quiet_bass_under_chord"
        m905_k = "G06_TA::M9_05_ctrl_2hand_piano_1trk"
        m906_k = "G06_TA::M9_06_ctrl_rolled_chord_1trk"
        a101_k = "G01_SC::A1_01_ctrl_k1_clav"
        m909_hits: Dict[str, List[bool]] = {}
        m905_lh: Dict[str, Dict[str, Any]] = {}
        m906_cnt: Dict[str, int] = {}
        a101_hfp: Dict[str, int] = {}
        m905_notes = [n for n in meta[m905_k]["notes"] if int(n["pitch_snd"]) < 60]
        m905_cl = np.asarray(meta[m905_k]["clusters"], dtype=np.float64)
        for a in arm_names:
            p9 = raw_res[m909_k]["pred"][a]
            m909_hits[a] = [bool(len(p9) > ci and kb in p9[ci]) for ci, kb in enumerate((32, 35, 37))]
            p5 = raw_res[m905_k]["pred"][a]
            tp5 = sum(1 for n in m905_notes if int(n["pitch_snd"]) in p5[int(np.argmin(np.abs(m905_cl - float(n["onset_s"]))))])
            m905_lh[a] = {"tp": int(tp5), "n": int(len(m905_notes)), "r": round(tp5 / max(len(m905_notes), 1), 4)}
            m906_cnt[a] = int(sum(len(fr_p) for fr_p in raw_res[m906_k]["pred"][a]))
            p1 = raw_res[a101_k]["pred"][a][0] if raw_res[a101_k]["pred"][a] else []
            a101_hfp[a] = int(sum(1 for p in p1 if p >= 84 and p != 40))

        diagnostics = {
            "s1r_0_cal_abs_diff_all60": round(abs(tb_scores["S1R-0-cal"]["all_60"]["macro_f1_6dp"] - tb_scores["S1R-0"]["all_60"]["macro_f1_6dp"]), 4),
            **u_diag,
            "m9_09_bass_hits_by_arm": m909_hits,
            "m9_05_lh_fifth_by_arm": m905_lh,
            "m9_06_pred_cnt_by_arm": m906_cnt,
            "a1_01_high_fp_by_arm": a101_hfp,
            "s1r_0_parity_vs_g06_s0": s0_parity,
            "s1r_0_parity_vs_s1a": s1a_parity,
        }

        sw_by_wet: Dict[str, Dict[str, List[int]]] = {}
        for mk, rr in sorted(raw_res.items()):
            if meta[mk]["suite"] == "G06_SW":
                wlbl = str(meta[mk].get("wet_db", "unknown"))
                wm = sw_by_wet.setdefault(wlbl, {a: [0, 0] for a in arm_names})
                for a in arm_names:
                    wm[a][0] += int(rr["rest_fp"][a])
                    wm[a][1] += int(rr["rest_tot"])
        roe_agg = {
            "n_obs": int(sum(int(r["r_oe_stats"]["n_obs"]) for r in raw_res.values())),
            "n_unobs": int(sum(int(r["r_oe_stats"]["n_unobs"]) for r in raw_res.values())),
            "min_valid_m": min((int(r["r_oe_stats"]["min_valid_m"]) for r in raw_res.values() if r["r_oe_stats"]["n_obs"] > 0), default=0),
        }
        skip_tot = {sk: int(sum(int(bool(r["skip_flags"][sk])) for r in raw_res.values())) for sk in ("empty_wav", "wav_too_short", "zero_energy")}

        # POST SHA-256 & seal verification
        sha_post = {k: sha256_file(p) for k, p in tracked.items()}
        assert sha_post == sha_pre, f"POST SHA mismatch: {[k for k in sha_pre if sha_pre[k] != sha_post[k]]}"
        for sk in ("g06_seal_a", "g06_seal_b"):
            _check_seal_receipt(json.loads(tracked[sk].read_text(encoding="utf-8")), sk)
        c_free_post = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)
        assert c_free_post >= 10.0, f"C: free post {c_free_post} GB < 10.0 GB"
        assert _AUDIT_STATE["blocked"] == 0 and w_blocked == 0, f"Blocked audit events: main={_AUDIT_STATE['blocked']} w={w_blocked}"
        for chk_d in (br / "studies/G06_S1R_matched_res", br / "studies/G06_S1_upstream_rep", br / "benchmarks/G06"):
            assert not (chk_d / "__pycache__").exists(), f"__pycache__ created in {chk_d}"

        arms_clean = {a: {k: v for k, v in tb_scores[a].items() if k != "_f1_raw_map"} for a in arm_names}
        payload: Dict[str, Any] = {
            "schema": SCHEMA_VERSION,
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "wall_s": round(time.perf_counter() - t_all, 2),
            "workers": nw,
            "worker_times_s": {str(k): v for k, v in sorted(wt.items())},
            "arms_run": arm_names,
            "n_items_scheduled": len(jobs),
            "n_items_completed": len(raw_res),
            "skip_counts": skip_tot,
            "main_blocked": int(_AUDIT_STATE["blocked"]),
            "worker_blocked": int(w_blocked),
            "blind_v6_queries_opened": 0,
            "retired_blind_queries": 0,
            "n_shas_verified": len(sha_post),
            "shas_verified": sha_post,
            "sha_pre_eq_post": True,
            "nonfinite_count": 0,
            "r_oe_nyquist_stats": roe_agg,
            "g06_sw_reverb_tail_rest_fp_by_wet_db": sw_by_wet,
            "c_free_gb_pre": c_free_pre,
            "c_free_gb_post": c_free_post,
            "sole_official_champion": "arm5_g04_s3b_b2_b1_d15",
            "holm_family_m_core": len(srm.CORE_S1R_ARMS),
            "holm_family_m_local": len(srm.LOCAL_NONBASE_ARMS),
            "r0_scale_invariance": r0_inv,
            "r0_scale_n_diffs": r0_ndiffs,
            "lr_swap_invariance": swap_inv,
            "lr_swap_n_set_diffs": swap_ndiffs,
            "tb_by_arm": arms_clean,
            "ta_controls_by_arm": ta_scores,
            "paired_vs_s1r_0": paired_vs_s1r0,
            "paired_contrasts": contrasts,
            "within_mix_2f0_grec": wm_g,
            "principle8_s1r_p8_g": p8_out,
            "promotion_gate_check": gate_check,
            "diagnostics": diagnostics,
        }
        _check_json_hygiene(payload)

        pred_dump = {m: raw_res[m]["pred"] for m in sorted(raw_res)}
        _check_json_hygiene(pred_dump)
        for m, ad in pred_dump.items():
            assert ad["S1R-P8-G"] == ad["S1R-0"], f"S1R-P8-G != S1R-0 in pred_dump on {m}"
            for a, fl in ad.items():
                for ps in fl:
                    for x in ps:
                        assert type(x) is int and MIDI_LO_97 <= x <= MIDI_HI_97, f"Bad pred leaf {m}/{a}: {x!r}"

        res_p = out_res / "g06_s1r_results.json"
        res_sha = ev1.write_json_lf(res_p, payload)
        pred_p = out_res / "g06_s1r_predictions.json"
        pred_sha = ev1.write_json_lf(pred_p, pred_dump)
        print(f"[SAVED] {res_p} ({res_p.stat().st_size} B, sha={res_sha})", flush=True)
        print(f"[SAVED] {pred_p} ({pred_p.stat().st_size} B, sha={pred_sha})", flush=True)
        print(f"[SUMMARY] S1R-0 parity G06-S0={s0_parity['exact_counts']}/{s0_parity['exact_4dp']} S1a={s1a_parity['exact_counts']}/{s1a_parity['exact_4dp']}", flush=True)
        return 0
    finally:
        for pp_rm in (prog_p, prog_p.with_suffix(".json.tmp")):
            if not pp_rm.exists():
                continue
            delays_u = iter((0.05, 0.1, 0.2, 0.4))
            while True:
                try:
                    pp_rm.unlink()
                    break
                except PermissionError as exc:
                    dly_u = next(delays_u, None)
                    if dly_u is None or getattr(exc, "winerror", None) not in (5, 32, 33):
                        break
                    time.sleep(dly_u)
                except OSError:
                    break
        try:
            if bmod is not None and board_own_entry is not None and board_p.is_file():
                restored_verbatim = False
                busy_exc = getattr(bmod, "Busy", RuntimeError)
                try:
                    with bmod.lock("board", 8):
                        cur = json.loads(board_p.read_text(encoding="utf-8"))
                        if cur.get("active", {}).get("cpu") == board_own_entry:
                            cur["active"].pop("cpu", None)
                            if board_orig is not None and cur == json.loads(board_orig.decode("utf-8")):
                                fd, tmp_name = tempfile.mkstemp(dir=str(board_p.parent), prefix=".board_s1r_", suffix=".tmp")
                                try:
                                    with os.fdopen(fd, "wb") as tfh:
                                        tfh.write(board_orig)
                                    delays = iter((0.025, 0.05, 0.1, 0.2, 0.4, 0.8))
                                    while True:
                                        try:
                                            os.replace(tmp_name, board_p)
                                            restored_verbatim = True
                                            break
                                        except PermissionError as exc:
                                            dly = next(delays, None)
                                            if dly is None or getattr(exc, "winerror", None) not in (5, 32, 33):
                                                raise
                                            time.sleep(dly)
                                finally:
                                    if os.path.exists(tmp_name):
                                        os.unlink(tmp_name)
                except (OSError, busy_exc):
                    pass
                if not restored_verbatim:
                    try:
                        with bmod.transaction() as bd:
                            if bd.get("active", {}).get("cpu") == board_own_entry:
                                bd["active"].pop("cpu", None)
                    except (OSError, busy_exc):
                        pass
        finally:
            board_stack.close()


if __name__ == "__main__":
    raise SystemExit(main())
