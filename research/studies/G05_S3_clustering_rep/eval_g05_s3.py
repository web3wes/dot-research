#!/usr/bin/env python3
"""`G05-S3` `F1` Clustering & Beyond-`C^2` Evaluator (`R71-Branch-G`, `dev` ONLY, CPU-Only).

Implements byte-frozen `G05_S3_PROTOCOL.md v1.1` (`4a8e3742...`) and Director Entry 080
(`DIRECTOR_LOG.md:L5722-5872`, `#704`, `CONDITIONAL GO`, `D-E080-1..D-E080-6`):
- Strictly `dev` ONLY (`0` `blind_v5` queries, `0` retired blind reads `G01..G04`, `0` bank reads).
- `--out-dir` restricted strictly inside `studies/G05_S3_clustering_rep/` rejecting forbidden tokens.
- `--run-tag` validated against `^[A-Za-z0-9_-]+$` rejecting `blind`/`private`/`seal`/`secret`/`vault`.
- `--phase {a,b,all}` runs `Phase A` open-loop representation probe and/or `Phase B` closed-loop suite.
- Optional `--addendum-path` tracks `G05_S3B_ADDENDUM.md` (`PRE == POST`, `exp_n_sha + 1`) so a strictly
  pure-subset `G05-S3b` needs `0` `.py` edits (`D-E080-5`).
- Inline SHA-checks `eval_g05_dev.py` (`78290505...`), `g05_s2_observer.py` (`85d149b1...`),
  `build_g05_tier_a.py` (`7f1b5d29...`), and `build_g01_tier_a.py` (`b29ba7ae...`) strictly before
  `_load_mod` (`D-E080-1`).
- Exact `4`-pair `PRE == POST` SHA-256 grid: `60` `(F/F)`, `61` `(F/T)`, `63` `(T/F)`, `64` `(T/T)`
  (`+1` -> `61/62/64/65` with `--addendum-path`), with `57` pinned SHAs (`EXPECTED_SHAS [32] +
  PINNED_EXTRA_SHAS [24] + PINNED_SHIELD_SHAS [1]`) + `7` `PRE == POST`-only (`5` `dev` manifests +
  `2` `S3` self-files). `DIRECTOR_LOG.md` & `RESEARCH_SNAPSHOT.md` remain intentionally outside.
- Fail-closed `_assert_seal_unopened` (`8` negative tests) + idempotent `_EXTRA_HOOK_GUARD` (`g01/blind_`).
- Workers stay `100%` GT-free (no `k_gt` passed to `_worker_fn`; diagnostic `forced_k in (2, 3, 4)`
  computed blindly on `G05_TB`/`G05_TA` and indexed against `k_gt` only during `main()` scoring).
- Enforces `34/34` hard safety gates (`29` inherited + `5` new `S3` gates) + soft `M7_06 = 6/6`.
- `AST top_expr == []`. `allow_pickle=False`. Strict `parse_constant` JSON. LF `cr=0`. `0` `__pycache__`.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib.util
import itertools
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import soundfile as sf

RUN_TAG_RE = re.compile(r"^[A-Za-z0-9_-]+$")
FORBIDDEN_TAG_TOKENS: Tuple[str, ...] = ("blind", "private", "seal", "secret", "vault")
BUILD_G05_TA_SHA = "7f1b5d2966580e4ebf8f80a76915902e49ee4ae58b7ba6dbe8bdc8d331a97f77"

# 24 pinned extra SHAs (14 from eval_g05_s2 + 10 new for G05-S3).
# Combined with EXPECTED_SHAS (32) + PINNED_SHIELD_SHAS (1) = 57 pinned SHAs (`D-E080-1`).
PINNED_EXTRA_SHAS: Dict[str, str] = {
    "eval_g05_dev": "78290505efb87551ed37f9c0862bb1df414b1c689a238d25469c6b8507a1d62f",
    "g05_seal_a": "ed1ddc58e891fb51b85c2e0f5aabece768036c3e7e869b7919dbe903d1119052",
    "g05_seal_b": "a792e522dd80ba4bb87183653a1a03e40e109c4d1a9471ef2f9588db1c7c2cad",
    "p0b_results": "053254535e341c15f33b5894d00ed97dc34d64d035f2a0ab5b95fd9ae0613ee1",
    "p0b_events": "1ab1bbcbb3cb3d8eea3b9e273f3a13edb2f8bc4704b0360c5be874fc00e7139c",
    "p0b_oracle_npz": "071c8a4b6ee4b3ca4a3577ca2307af8e1b0eaad299b88218f8a0579ca417d328",
    "G05_S1_PROTOCOL": "f3d525dcec9786cb5ed3caa92b22a12219dd9c92d2a1ec1953f9ab2efd66219a",
    "g05_s1_observer": "76ef82501a0985dbd5d6b6ab5a7a8df7f2f053461fe82f8a27f77b7eae0cf745",
    "eval_g05_s1": "27404de7409b2f7e13f1c0399549dff1ffef8d70cea8c8c4e8b037d1dc87dc7e",
    "G05_S1B_REPORT": "8e7e7819ec21249a012741a463ef3843860e867546626df6e8b0dc29948efa0f",
    "g05_s1b_results": "1ba962a532136675e7cad85c75d8389675fb81cdfa424a03fd93e1781ebee544",
    "g05_s1b_events": "50d21d7ef4f011d7e02a002c89e6851571baeb287a008fd98abe8d60dbc35118",
    "G05_S2_PROTOCOL": "31dfd53d24e6aa0c9cfda2528fb9255adcc0163f770da6e0f6bdfd43483e2176",
    "G05_S2B_ADDENDUM": "19d0ac2a52be675dfbffadb73cc20440ecbd3a54aa46db137051679e0c27f1dc",
    # 10 new pinned files for G05-S3:
    "g05_s2_observer": "85d149b14e5cc1abbbf20cd69a3ae001f9c3fd7db26ff665e41b3ab658cf06d5",
    "eval_g05_s2": "fd1c95ff8edf7854fd07e4e333d9c32977fe6a75d803efe81841641323a5e4fe",
    "G05_S2A_REPORT": "ff4c7710df2e9796b2b17f632bca76ba340edd2e66fc1f4abae028a8a3f482cf",
    "G05_S2B_REPORT": "8391fb09ee7bc61e0a6bc598a6bfe0ac52f19eb6e2256c47095e4872cb6331cb",
    "g05_s2a_results": "056f2db049617edad58fb3cc3d5eaef4511dcde14bd4444d867948ae4be45554",
    "g05_s2a_events": "f275bef08320c2aaaf284fc704d0ea37e36e2b03bbea37957380835ceb310abb",
    "g05_s2b_results": "202c134bcc3104b5dbfd1ef943d6c4c5f27a2a5d1c13df9d1b4d1320a8ca5297",
    "g05_s2b_events": "90c5ac37744e7a25772f17adfb9fe8aae3ee47a886ec4842fbf6a52ddf3283fc",
    "G05_S3_PROTOCOL": "4a8e374219e36a940a846914b94bffe29c92edcc234b9a484f7a62b803463083",
    "build_g01_tier_a": "b29ba7aee15a065f29ec4c0f52f9e26e595a582808844cc5aed439baedfbfb6a",
}
PINNED_SHIELD_SHAS: Dict[str, str] = {
    "dev_patch_pitch_audit": "af7eb8436358ada84fef40b8a750667e1b9245c10609e190c3f0d9ae605b0208",
}

DEFAULT_S3A_ARMS: Tuple[str, ...] = (
    "s3_0_s2_parity",
    "s3a_a0_adm",
    "s3a_a0_ib",
    "s3a_a1_ild_adm",
    "s3a_a2_conf_sp",
    "s3a_a3_deff_base",
    "s3a_a4_aniso_ild",
    "s3a_a5_snap_mask",
    "s3a_b1_flux_eo",
    "s3a_b2_bcet_bloom",
    "s3a_b3_h2plus_oct",
)
S3A_CLUSTER_ARMS: Tuple[str, ...] = (
    "s3a_a0_adm", "s3a_a0_ib", "s3a_a1_ild_adm", "s3a_a2_conf_sp",
    "s3a_a3_deff_base", "s3a_a4_aniso_ild", "s3a_a5_snap_mask",
)
S3B_REP_ARMS: Tuple[str, ...] = ("s3a_b1_flux_eo", "s3a_b2_bcet_bloom", "s3a_b3_h2plus_oct")


def _build_arm_specs() -> Dict[str, Dict[str, Any]]:
    """Build `11` canonical `S3a` arms + all `193` valid pure-subset `s3b_*` combo aliases (`204` total)."""
    # Tuple: (f1_base, a1_ild, a2_csp, a3_deff, a4_aniso, a5_snap, bloom_mode, use_h2p)
    canonical: Dict[Tuple[str, bool, bool, bool, bool, bool, str, bool], str] = {
        ("D15", False, False, False, False, False, "none", False): "s3_0_s2_parity",
        ("adm", False, False, False, False, False, "none", False): "s3a_a0_adm",
        ("ild_blend", False, False, False, False, False, "none", False): "s3a_a0_ib",
        ("D15", True, False, False, False, False, "none", False): "s3a_a1_ild_adm",
        ("D15", False, True, False, False, False, "none", False): "s3a_a2_conf_sp",
        ("D15", False, False, True, False, False, "none", False): "s3a_a3_deff_base",
        ("D15", False, False, False, True, False, "none", False): "s3a_a4_aniso_ild",
        ("D15", False, False, False, False, True, "none", False): "s3a_a5_snap_mask",
        ("D15", False, False, False, False, False, "flux_eo", False): "s3a_b1_flux_eo",
        ("D15", False, False, False, False, False, "bcet", False): "s3a_b2_bcet_bloom",
        ("D15", False, False, False, False, False, "none", True): "s3a_b3_h2plus_oct",
    }

    def _entry(t: Tuple[str, bool, bool, bool, bool, bool, str, bool]) -> Dict[str, Any]:
        return {
            "f1_base": t[0],
            "use_ild_adm": t[1],
            "use_conf_sp": t[2],
            "use_deff_base": t[3],
            "use_aniso_ild": t[4],
            "use_snap_mask": t[5],
            "bloom_mode": t[6],
            "use_h2plus_oct": t[7],
        }

    specs: Dict[str, Dict[str, Any]] = {}
    for kt, nm in canonical.items():
        specs[nm] = _entry(kt)

    a_labels = ("a1", "a2", "a3", "a4", "a5")
    b_opts = (("none", ""), ("flux_eo", "b1"), ("bcet", "b2"))
    for bits in itertools.product((False, True), repeat=5):
        for bm, bl in b_opts:
            for h2p in (False, True):
                kt = ("D15", bits[0], bits[1], bits[2], bits[3], bits[4], bm, h2p)
                if kt in canonical:
                    continue
                parts = [al for al, on in zip(a_labels, bits) if on]
                if bl:
                    parts.append(bl)
                if h2p:
                    parts.append("b3")
                alias = "s3b_" + "_".join(parts)
                assert alias not in specs, f"Duplicate alias {alias}"
                specs[alias] = _entry(kt)

    for fb, fl in (("adm", "a0adm"), ("ild_blend", "a0ib")):
        for bm, bl in b_opts:
            for h2p in (False, True):
                kt = (fb, False, False, False, False, False, bm, h2p)
                if kt in canonical:
                    continue
                parts = [fl] + ([bl] if bl else []) + (["b3"] if h2p else [])
                alias = "s3b_" + "_".join(parts)
                assert alias not in specs, f"Duplicate alias {alias}"
                specs[alias] = _entry(kt)
    return specs


ARM_SPECS: Dict[str, Dict[str, Any]] = _build_arm_specs()
DIAG_ONLY_ARMS: Set[str] = {a for a, sp in ARM_SPECS.items() if sp["f1_base"] == "ild_blend"}

S2_INT_DIAG_KEYS: Tuple[str, ...] = (
    "n_a1a_innov_admit", "n_a1a_tail_blocked", "n_a1b_tail_veto_rs", "n_a1b_tail_veto_post",
    "n_a2a_bt", "n_a2a_bt_low", "n_a2a_bt_mid_short", "n_a2b_flp", "n_a2b_rej_rt",
    "n_a3_vib_merges", "n_s50_snaps", "n_r4_s7b_admit",
    "n_r1b_i_vetoes", "n_r1b_ii_vetoes", "n_r4_s7b_am_cd_rej", "n_a1b_anov_am_cd_rej",
    "n_a2_hinge_eval", "n_a2_hinge_fire", "n_a2_hinge_skip_len", "n_a2_hinge_skip_drop",
    "n_a2_hinge_skip_slope", "n_a2_hinge_skip_fit", "n_a2_hinge_segs_matched",
    "n_d1_res_fm", "n_d1_decouple_prev_s", "n_d1_decouple_rem_res", "n_d2_s8_rescue", "n_d2_skip_s7b_rej",
)
S3_INT_DIAG_KEYS: Tuple[str, ...] = S2_INT_DIAG_KEYS + (
    "n_h2plus_persist_events", "n_h2plus_admit",
    "n_bloom_eval", "n_bloom_raw_triggers", "n_bloom_applied_reroot",
    "n_bloom_retain", "n_bloom_pullback", "n_bloom_emit",
    "n_bloom_skip_cascade", "n_bloom_skip_short", "n_bloom_skip_bof_eof", "n_bloom_skip_snr",
    "n_bloom_sup_p", "n_bloom_sup_19",
)

WATCHED_TA_PREFIXES: Tuple[str, ...] = (
    "M1_05", "M2_02", "M2_03", "M2_05", "M2_06",
    "M3_02", "M3_03", "M3_05", "M4_03", "M4_06", "M5_03", "M5_04",
    "M6_01", "M6_02", "M6_03", "M6_04", "M6_05", "M6_07", "M6_08",
    "M7_05", "M7_06", "M7_07", "M7_08", "M7_10", "M7_12",
    "M8_01", "M8_02", "M8_03", "M8_04", "M8_05", "M8_06", "M8_07", "M8_08", "M8_09",
    "R0_06",
)
PHASE_A_CTRL_PREFIXES: Tuple[str, ...] = (
    "M8_09", "M6_01", "M6_02", "M6_03", "M6_07", "M6_08", "M3_05", "M7_07",
)
TA9_TIERS: Tuple[str, ...] = ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "R0")


def _load_mod(name: str, p: Path) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(p))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {p}")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _reject_json_const(tok: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {tok!r}")


def load_json_strict(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_json_const)


def _sha256_file_inline(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _load_mod_sha_verified(name: str, p: Path, exp_sha: str) -> Any:
    got = _sha256_file_inline(p)
    assert got == exp_sha, f"Pre-import SHA mismatch on {p}: {got} != {exp_sha}"
    return _load_mod(name, p)


def _validate_run_tag(tag: str) -> str:
    if type(tag) is not str or (not RUN_TAG_RE.fullmatch(tag)):
        raise ValueError(f"--run-tag must match ^[A-Za-z0-9_-]+$, got {tag!r}")
    low = tag.lower()
    for bad in FORBIDDEN_TAG_TOKENS:
        if bad in low:
            raise ValueError(f"--run-tag cannot contain forbidden substring {bad!r}: {tag!r}")
    return tag


def _validate_study_subpath(p: Path, study_dir: Path, label: str) -> Path:
    res = p.resolve()
    st_res = study_dir.resolve()
    if st_res not in res.parents:
        raise ValueError(f"{label} must lie strictly inside {st_res}, got {res}")
    full_low = str(res).replace("\\", "/").lower()
    rel_low = str(res.relative_to(st_res)).replace("\\", "/").lower()
    priv_tok = "custodian_" + "private"
    if ("blind" in full_low) or (priv_tok in full_low):
        raise ValueError(f"{label} cannot contain blind or private tokens: {res}")
    for bad in ("blind", priv_tok, "seal", "secret", "vault", "private"):
        if bad in rel_low:
            raise ValueError(f"{label} relative path cannot contain forbidden token {bad!r}: {rel_low}")
    return res


def _assert_seal_unopened(seal_path: Path) -> None:
    assert seal_path.is_file(), f"Missing required public seal receipt: {seal_path}"
    rc = load_json_strict(seal_path)
    raw_qo = rc.get("blind_v5_queries_opened", rc.get("queries_opened", -1))
    assert (not isinstance(raw_qo, bool)) and isinstance(raw_qo, int) and (raw_qo == 0), (
        f"{seal_path.name}: blind_v5_queries_opened={raw_qo!r} != 0 (fail-closed)!"
    )
    assert rc.get("permanently_retired") is False, f"{seal_path.name}: permanently_retired != False!"
    if "retired_blind_splits_opened" in rc:
        raw_rbo = rc["retired_blind_splits_opened"]
        assert (not isinstance(raw_rbo, bool)) and isinstance(raw_rbo, int) and (raw_rbo == 0), (
            f"{seal_path.name}: retired_blind_splits_opened={raw_rbo!r} != 0!"
        )


_EXTRA_HOOK_GUARD = False


def _install_extra_g01_blind_hook(tag: str) -> None:
    global _EXTRA_HOOK_GUARD
    if _EXTRA_HOOK_GUARD:
        return
    fs_evs = (
        "open", "os.listdir", "os.scandir", "os.stat",
        "os.remove", "os.unlink", "os.rename", "os.replace",
        "os.link", "os.symlink", "os.mkdir", "os.rmdir",
        "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob",
    )

    def _hk(event: str, args: Tuple[Any, ...]) -> None:
        if event in fs_evs:
            for a in args[:2]:
                if isinstance(a, (str, bytes, os.PathLike)):
                    s = os.fsdecode(a).replace("\\", "/").lower()
                    if "g01/blind_" in s:
                        raise PermissionError(f"[{tag}] Blocked forbidden path access ({event}): token='g01/blind_'")

    sys.addaudithook(_hk)
    _EXTRA_HOOK_GUARD = True


def _freeze_arrays_inplace(obj: Any) -> int:
    cnt = 0
    if isinstance(obj, np.ndarray):
        obj.flags.writeable = False
        return 1
    if isinstance(obj, dict):
        for v in obj.values():
            cnt += _freeze_arrays_inplace(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            cnt += _freeze_arrays_inplace(v)
    return cnt


def _m50_contingency(gt_notes: Sequence[Dict[str, Any]], pred_events: Sequence[Dict[str, Any]], tol_s: float = 0.050) -> Dict[str, Any]:
    """Exact greedy `M50` `pred_track x gt_track` contingency table (matching `ev_g02.match_mirex_events`)."""
    pairs: List[Tuple[float, int, int]] = []
    for gi, g in enumerate(gt_notes):
        gp = int(g["pitch_midi"]); gon = float(g["onset_s"])
        for pi, p in enumerate(pred_events):
            if int(p["pitch_midi"]) != gp:
                continue
            don = abs(float(p["onset_s"]) - gon)
            if don <= tol_s + 1e-9:
                pairs.append((don, gi, pi))
    pairs.sort(key=lambda x: x[0])
    ug: Set[int] = set(); up: Set[int] = set()
    table: Dict[str, Dict[str, int]] = {}
    for _, gi, pi in pairs:
        if gi not in ug and pi not in up:
            ug.add(gi); up.add(pi)
            pt = str(pred_events[pi]["track_id"])
            gt_t = f"T{gt_notes[gi]['track_id']}"
            row = table.setdefault(pt, {})
            row[gt_t] = row.get(gt_t, 0) + 1
    unm_by_pt: Dict[str, int] = {}
    tot_by_pt: Dict[str, int] = {}
    for pi, p in enumerate(pred_events):
        pt = str(p["track_id"])
        tot_by_pt[pt] = tot_by_pt.get(pt, 0) + 1
        if pi not in up:
            unm_by_pt[pt] = unm_by_pt.get(pt, 0) + 1
    return {
        "n_tp": len(ug),
        "n_pred": len(pred_events),
        "n_gt": len(gt_notes),
        "k_hat": len(tot_by_pt),
        "pred_x_gt": {pt: dict(sorted(table.get(pt, {}).items())) for pt in sorted(tot_by_pt)},
        "unmatched_pred_by_track": {pt: int(unm_by_pt.get(pt, 0)) for pt in sorted(tot_by_pt)},
        "total_pred_by_track": {pt: int(tot_by_pt[pt]) for pt in sorted(tot_by_pt)},
    }


def _holm_bonferroni(pvals: Sequence[Optional[float]]) -> List[Optional[float]]:
    idx_p = [(i, float(p)) for i, p in enumerate(pvals) if p is not None and math.isfinite(float(p))]
    out: List[Optional[float]] = [None] * len(pvals)
    if not idx_p:
        return out
    idx_p.sort(key=lambda x: x[1])
    m = len(idx_p)
    running = 0.0
    for rank, (i, pv) in enumerate(idx_p):
        adj = min(1.0, max(running, (m - rank) * pv))
        running = adj
        out[i] = round(adj, 6)
    return out


def _build_all_tracked_paths(
    br: Path,
    ev_g05: Any,
    self_p: Path,
    s3_obs_p: Path,
    include_sweep: bool,
    include_shield: bool,
    addendum_path: Optional[Path] = None,
) -> Dict[str, Path]:
    ev_g05_p = br / "benchmarks/G05/eval_g05_dev.py"
    tracked = dict(ev_g05._tracked_paths(br, ev_g05_p))  # 33 keys from eval_g05_dev._tracked_paths
    tracked["g05_seal_a"] = br / "benchmarks/G05/tier_a_g05_blind_seal_receipt.json"
    tracked["g05_seal_b"] = br / "benchmarks/G05/tier_b_g05_blind_seal_receipt.json"
    tracked["g05_s1_observer"] = br / "studies/G05_S1_envelope_tracker/g05_s1_observer.py"
    tracked["eval_g05_s1"] = br / "studies/G05_S1_envelope_tracker/eval_g05_s1.py"
    tracked["p0b_results"] = br / "benchmarks/G05/phase0b_baseline/g05_dev_baseline_results.json"
    tracked["p0b_events"] = br / "benchmarks/G05/phase0b_baseline/g05_dev_baseline_events.json"
    tracked["p0b_oracle_npz"] = br / "benchmarks/G05/phase0b_baseline/g05_dev_oracle_scores.npz"
    tracked["G05_S1_PROTOCOL"] = br / "studies/G05_S1_envelope_tracker/G05_S1_PROTOCOL.md"
    tracked["g05_tb_dev_manifest"] = br / "benchmarks/G05/tier_b_dev/manifest.json"
    tracked["g05_ta_dev_manifest"] = br / "benchmarks/G05/tier_a_dev/manifest.json"
    if include_sweep:
        tracked["g05_sweep_manifest"] = br / "benchmarks/G05/tier_a_dev_reverb_sweep/manifest.json"
    tracked["g05_s2_observer"] = br / "studies/G05_S2_bloom_offset/g05_s2_observer.py"
    tracked["eval_g05_s2"] = br / "studies/G05_S2_bloom_offset/eval_g05_s2.py"
    tracked["G05_S2_PROTOCOL"] = br / "studies/G05_S2_bloom_offset/G05_S2_PROTOCOL.md"
    tracked["G05_S2B_ADDENDUM"] = br / "studies/G05_S2_bloom_offset/G05_S2B_ADDENDUM.md"
    tracked["G05_S2A_REPORT"] = br / "studies/G05_S2_bloom_offset/G05_S2A_REPORT.md"
    tracked["G05_S2B_REPORT"] = br / "studies/G05_S2_bloom_offset/G05_S2B_REPORT.md"
    tracked["g05_s1b_results"] = br / "studies/G05_S1_envelope_tracker/dev_run_s1b/g05_s1b_results.json"
    tracked["g05_s1b_events"] = br / "studies/G05_S1_envelope_tracker/dev_run_s1b/g05_s1b_events.json"
    tracked["G05_S1B_REPORT"] = br / "studies/G05_S1_envelope_tracker/G05_S1B_REPORT.md"
    tracked["g05_s2a_results"] = br / "studies/G05_S2_bloom_offset/dev_run_s2a/g05_s2a_results.json"
    tracked["g05_s2a_events"] = br / "studies/G05_S2_bloom_offset/dev_run_s2a/g05_s2a_events.json"
    tracked["g05_s2b_results"] = br / "studies/G05_S2_bloom_offset/dev_run_s2b/g05_s2b_results.json"
    tracked["g05_s2b_events"] = br / "studies/G05_S2_bloom_offset/dev_run_s2b/g05_s2b_events.json"
    tracked["g05_s3_observer"] = s3_obs_p
    tracked["eval_g05_s3"] = self_p
    tracked["G05_S3_PROTOCOL"] = br / "studies/G05_S3_clustering_rep/G05_S3_PROTOCOL.md"
    tracked["build_g01_tier_a"] = br / "benchmarks/G01/build_g01_tier_a.py"
    if include_shield:
        tracked["dev_patch_pitch_audit"] = br / "studies/G02_S3_dense_representation/dev_patch_pitch_audit.json"
    if addendum_path is not None:
        tracked["G05_S3B_ADDENDUM"] = addendum_path
    return tracked


def _load_wav(ap: Path, sr: int, scale: float = 1.0) -> np.ndarray:
    if ap.suffix.lower() == ".npy":
        w_raw = np.load(ap, allow_pickle=False).astype(np.float64, copy=False)
        wav = np.stack([w_raw, w_raw], axis=1) if w_raw.ndim == 1 else w_raw[:, :2]
    else:
        w_raw, sr_in = sf.read(str(ap), dtype="float64", always_2d=True)
        assert int(sr_in) == sr
        wav = np.repeat(w_raw, 2, axis=1) if w_raw.shape[1] == 1 else w_raw[:, :2]
    return np.ascontiguousarray(wav * float(scale), dtype=np.float64)


# =============================================================================
# 1. PHASE A OPEN-LOOP REPRESENTATION PROBE (`dev` ONLY, `0` DISK WRITES)
# =============================================================================
def run_phase_a(
    br: Path,
    obs_s3: Any,
    par: Dict[str, Any],
    ev_g05: Any,
    s2b_evs: Dict[str, Any],
    meta_store: Dict[str, Any],
    items: Sequence[Dict[str, Any]],
    bank48: Any,
    cal48: Dict[str, Any],
    bank441: Any,
    cal441: Dict[str, Any],
) -> Dict[str, Any]:
    """Run `G05_S3_PROTOCOL §3.3` `Phase A` open-loop probe (strictly `dev`, in-memory reverb)."""
    t0 = time.perf_counter()
    g01_ta_p = br / "benchmarks/G01/build_g01_tier_a.py"
    g01_ta = _load_mod_sha_verified("build_g01_ta_frz_g5s3", g01_ta_p, PINNED_EXTRA_SHAS["build_g01_tier_a"])

    ta_dir = br / "benchmarks/G05/tier_a_dev"
    ta_man = load_json_strict(ta_dir / "manifest.json")
    ta_recs = list(ta_man["records"])
    tb_items = sorted((it for it in items if str(it["suite"]) == "G05_TB"), key=lambda d: str(d["eid"]))

    m806_rec = next(r for r in ta_recs if str(r["excerpt_id"]).startswith("M8_06"))
    dry_m806 = _load_wav(ta_dir / str(m806_rec["audio_relpath"]), 48000, 1.0)
    wet_m806, wet_info = g01_ta.apply_stereo_reverb(dry_m806, 1.3, -14.0, len(dry_m806), seed=20260599)
    wet_m806 = np.ascontiguousarray(wet_m806, dtype=np.float64)

    def _round_ft(ft: Dict[str, Any]) -> Dict[str, Any]:
        if not ft.get("valid", False):
            return {"valid": False, "reason": str(ft.get("reason", ""))}
        return {
            k: (round(float(v), 6) if isinstance(v, (float, np.floating)) else (bool(v) if isinstance(v, (bool, np.bool_)) else int(v)))
            for k, v in ft.items()
        }

    m806_pr_all = sorted(
        s2b_evs.get(f"G05_TA::{m806_rec['excerpt_id']}", {}).get("s2b_a1a_a2b_postd15", []),
        key=lambda e: (float(e["onset_s"]), int(e["pitch_midi"])),
    )
    m806_pr_oct = [e for e in m806_pr_all if int(e["pitch_midi"]) in (52, 55, 57)]
    m806_gt = sorted(m806_rec["notes"], key=lambda n: (float(n["onset_s"]), int(n["pitch_midi"])))

    m806_dry_gt = [{"k": int(n["pitch_midi"]), "t0": float(n["onset_s"]), **_round_ft(obs_s3.compute_bcet_features(dry_m806, 48000, int(n["pitch_midi"]), float(n["onset_s"])))} for n in m806_gt]
    m806_wet_gt = [{"k": int(n["pitch_midi"]), "t0": float(n["onset_s"]), **_round_ft(obs_s3.compute_bcet_features(wet_m806, 48000, int(n["pitch_midi"]), float(n["onset_s"])))} for n in m806_gt]
    m806_dry_pr = [{"p": int(e["pitch_midi"]), "k": int(e["pitch_midi"]) - 12, "t0": float(e["onset_s"]), **_round_ft(obs_s3.compute_bcet_features(dry_m806, 48000, int(e["pitch_midi"]) - 12, float(e["onset_s"])))} for e in m806_pr_oct]
    m806_wet_pr = [{"p": int(e["pitch_midi"]), "k": int(e["pitch_midi"]) - 12, "t0": float(e["onset_s"]), **_round_ft(obs_s3.compute_bcet_features(wet_m806, 48000, int(e["pitch_midi"]) - 12, float(e["onset_s"])))} for e in m806_pr_oct]

    # Exact invariance checks on M8_06 PR40 (`2.0x`, `L<->R`, `L=-R`, `R=0`)
    f_ref = obs_s3.compute_bcet_features(dry_m806, 48000, 40, float(m806_pr_oct[0]["onset_s"]))
    w_anti = np.stack([dry_m806[:, 0], -dry_m806[:, 0]], axis=1)
    w_hl = np.stack([dry_m806[:, 0], np.zeros_like(dry_m806[:, 0])], axis=1)
    w_sw = np.ascontiguousarray(dry_m806[:, ::-1])
    inv_keys = ("dh1", "dh2", "h21_early", "rho12", "rho23", "st12", "st13", "B_L1_11", "psi_dot_11", "b2_11_kp")
    inv_deltas: Dict[str, float] = {}
    for nm, ww in (("gain_2x", dry_m806 * 2.0), ("lr_swap", w_sw), ("antiphase", w_anti), ("hard_l", w_hl)):
        fx = obs_s3.compute_bcet_features(ww, 48000, 40, float(m806_pr_oct[0]["onset_s"]))
        inv_deltas[nm] = float(max(abs(float(f_ref[k]) - float(fx[k])) for k in inv_keys))

    # 39-note control check under BOTH direct-k and k = p - 12 (`D-E080-2(5)`) + static V6 baseline
    s1b = par["s1b"]
    ctrl_direct: List[Dict[str, Any]] = []
    ctrl_pm12: List[Dict[str, Any]] = []
    m809_kp: List[float] = []
    m806_kp = [float(x["b2_11_kp"]) for x in m806_dry_gt + m806_dry_pr if x.get("valid")]
    for pref in PHASE_A_CTRL_PREFIXES:
        r = next(x for x in ta_recs if str(x["excerpt_id"]).startswith(pref))
        eid = str(r["excerpt_id"])
        wav = _load_wav(ta_dir / str(r["audio_relpath"]), 48000, 1.0)
        fe = s1b.extract_bloch6_temporal_front_end(bank48, wav, hop_s=0.020)
        times = fe["times"]; P_tot = fe["P_tot"]; cd_n = fe["cd_norm"]; fl = float(fe["floor_hom"])
        for n in r["notes"]:
            p = int(n["pitch_midi"]); t_n = float(n["onset_s"])
            fd = obs_s3.compute_bcet_features(wav, 48000, p, t_n)
            tf = max(0, min(len(times) - 1, int(np.argmin(np.abs(times - (t_n + 0.04))))))
            b1 = int(cal48["h1_band"].get(p, -1)); b2 = int(cal48["h1_band"].get(p + 12, -1))
            v6_cd = float(cd_n[tf, b1]) if b1 >= 0 else 0.0
            v6_h21 = float(10.0 * math.log10((float(P_tot[tf, b2]) + fl) / (float(P_tot[tf, b1]) + fl))) if (b1 >= 0 and b2 >= 0) else 0.0
            if pref == "M8_09" and fd.get("valid"):
                m809_kp.append(float(fd["b2_11_kp"]))
            ctrl_direct.append({"eid": pref, "k": p, "t0": t_n, "v6_cd": round(v6_cd, 4), "v6_h21": round(v6_h21, 2), **_round_ft(fd)})
            if p >= 33:
                fp = obs_s3.compute_bcet_features(wav, 48000, p - 12, t_n)
                ctrl_pm12.append({"eid": pref, "p": p, "k": p - 12, "t0": t_n, **_round_ft(fp)})

    # All 65 TA items direct-k BC-ET-S summary + H_+^2 Loewner vs P_perp vs d_s_eo on watched TA items
    ta65_summary: List[Dict[str, Any]] = []
    loew_ta: List[Dict[str, Any]] = []
    loew_prefs = ("M6_02", "M8_09", "M6_01", "M6_03", "M6_07", "M6_08", "M8_06", "M3_05", "M7_07")
    for r in ta_recs:
        eid = str(r["excerpt_id"])
        pref = "_".join(eid.split("_")[:2])
        wav = _load_wav(ta_dir / str(r["audio_relpath"]), 48000, 1.0)
        nb1 = nb2 = nval = 0
        for n in r["notes"]:
            p = int(n["pitch_midi"]); t_n = float(n["onset_s"])
            if p < 21 or p + 12 > 108:
                continue
            ft = obs_s3.compute_bcet_features(wav, 48000, p, t_n)
            if ft.get("valid"):
                nval += 1
                nb1 += int(bool(ft["pass_b1"]))
                nb2 += int(bool(ft["pass_b2"]))
        ta65_summary.append({"eid": eid, "n_notes": len(r["notes"]), "n_valid": nval, "n_b1": nb1, "n_b2": nb2})
        if pref in loew_prefs:
            fe = s1b.extract_bloch6_temporal_front_end(bank48, wav, hop_s=0.020)
            V6 = fe["V6_tot"]; times = fe["times"]
            for n in r["notes"]:
                k = int(n["pitch_midi"]); t_n = float(n["onset_s"])
                if k + 12 > 108:
                    continue
                b1 = int(cal48["h1_band"].get(k, -1)); b2 = int(cal48["h1_band"].get(k + 12, -1))
                b3 = int(cal48["key_h_band"][k - 21, 2]) if 21 <= k <= 108 else -1
                if b1 < 0 or b2 < 0 or b3 < 0:
                    continue
                oct_ons = [float(m["onset_s"]) for m in r["notes"] if int(m["pitch_midi"]) == k + 12 and abs(float(m["onset_s"]) - t_n) <= 0.15]
                has_oct = bool(oct_ons)
                t_anc = max(t_n, min(oct_ons)) if has_oct else t_n
                tf = max(0, min(len(times) - 1, int(np.argmin(np.abs(times - (t_anc + 0.08))))))
                vm = np.mean(V6[max(0, tf - 4) : tf + 1], axis=0)
                lw = obs_s3.compute_loewner_octave_residual(vm[:, b1], vm[:, b2])
                i1, s1, _ = obs_s3.stokes_from_bloch6_clipped(vm[:, b1])
                i2, s2, _ = obs_s3.stokes_from_bloch6_clipped(vm[:, b2])
                i3, s3, _ = obs_s3.stokes_from_bloch6_clipped(vm[:, b3])
                u1 = s1 / i1 if i1 > 0 else np.zeros(3)
                u2 = s2 / i2 if i2 > 0 else np.zeros(3)
                u3 = s3 / i3 if i3 > 0 else np.zeros(3)
                st12 = float(np.linalg.norm(u2 - u1)); st13 = float(np.linalg.norm(u3 - u1))
                loew_ta.append({
                    "eid": pref, "k": k, "t0": t_n, "has_oct": has_oct,
                    "dt_oct_s": round(min(oct_ons) - t_n, 4) if has_oct else None,
                    "t_anc_s": round(t_anc, 4),
                    "I_loew_frac": round(lw["I_loew_frac"], 4), "P_perp_frac": round(lw["P_perp_frac"], 4),
                    "st12": round(st12, 4), "st13": round(st13, 4), "d_s_eo": round(st12 - st13, 4),
                })

    # C4 cand_s1 (`pre_rank[:14]` vs `[:24]`) miss-rate diagnostic on M8_06, M6_02, g5d_11, g5d_06
    def _c4_probe(wav: np.ndarray, sr: int, bank: Any, cal: Dict[str, Any], notes: Sequence[Dict[str, Any]], label: str) -> Dict[str, Any]:
        dur = len(wav) / float(sr)
        nb = int(par["b1"].N_B)
        bmask_h = cal["bmask_harm"]
        n_tot = n_in14 = n_in24 = n_feas = 0
        for n in notes:
            k = int(n.get("sounding_pitch_midi", n["pitch_midi"]))
            if k < 21 or k > 108:
                continue
            tn = float(n["onset_s"])
            c_pts = np.unique(np.clip(np.array([tn + 0.02, tn + 0.04, tn + 0.06]) * sr, 0, max(0, (dur - 0.01) * sr))).astype(np.int64)
            ex = bank.extract(wav, centers_samp=c_pts, win_bounds=None)
            v6 = np.mean(ex["V_mr"], axis=0)
            tot_h = v6[0, :nb] + v6[1, :nb]
            v_sum = max(float(np.sum(tot_h)), 1e-30)
            pr = np.median(ex["P_raw_db"], axis=0)
            tb = np.median(ex["TBCR_db"], axis=0)
            p_max = float(np.max(pr[:, :4]))
            h1p = pr[:, 0]; tbh1 = tb[:, 0]
            feas = [kk for kk in range(21, 109) if (float(tbh1[kk - 21]) >= 6.0 and float(h1p[kk - 21]) >= p_max - 34.0)]
            if k in feas:
                n_feas += 1
            rank_l = sorted(
                ((float(np.sum(tot_h[bmask_h[kk][:nb]])) / v_sum + 0.05 * max(0.0, (float(h1p[kk - 21]) - p_max + 25.0) / 25.0), kk) for kk in feas),
                reverse=True,
            )
            rks = [kk for _, kk in rank_l]
            n_tot += 1
            if k in rks[:14]:
                n_in14 += 1
            if k in rks[:24]:
                n_in24 += 1
        return {
            "label": label, "n_notes": n_tot, "n_feas": n_feas,
            "in_top14": n_in14, "in_top24": n_in24,
            "miss_14_of_feas": n_feas - n_in14, "miss_24_of_feas": n_feas - n_in24,
            "gain_14_to_24": n_in24 - n_in14,
        }

    c4_rows: List[Dict[str, Any]] = []
    for pref in ("M8_06", "M6_02"):
        r = next(x for x in ta_recs if str(x["excerpt_id"]).startswith(pref))
        c4_rows.append(_c4_probe(_load_wav(ta_dir / str(r["audio_relpath"]), 48000), 48000, bank48, cal48, r["notes"], pref))
    for aid in ("g5d_11", "g5d_06"):
        it = next(x for x in tb_items if str(x["eid"]) == aid)
        gt_tb = meta_store[str(it["key"])]["gt"]
        sr_it = int(it["sr"])
        c4_rows.append(_c4_probe(_load_wav(Path(it["audio_abs"]), sr_it, float(it["scale"])), sr_it, bank441, cal441, gt_tb, aid))

    # G05 TB Loewner + octave_doubled_0_m12 / transposed_p12 co-movement summary
    tb_bcet_summary: List[Dict[str, Any]] = []
    for it in tb_items:
        aid = str(it["eid"])
        sr_it = int(it["sr"])
        gt_tb = meta_store[str(it["key"])]["gt"]
        wav = _load_wav(Path(it["audio_abs"]), sr_it, float(it["scale"]))
        fe = s1b.extract_bloch6_temporal_front_end(bank441, wav, hop_s=0.020)
        V6 = fe["V6_tot"]; times = fe["times"]
        n_b1 = n_b2 = n_val = 0
        for n in gt_tb:
            ks = int(n.get("sounding_pitch_midi", n["pitch_midi"]))
            if ks < 21 or ks + 12 > 108:
                continue
            ft = obs_s3.compute_bcet_features(wav, sr_it, ks, float(n["onset_s"]))
            if ft.get("valid"):
                n_val += 1; n_b1 += int(bool(ft["pass_b1"])); n_b2 += int(bool(ft["pass_b2"]))
        # Co-movement of octave_doubled_0_m12 & transposed_p12 notes (H1 vs H2 log-energy corr)
        cm_r12: Dict[str, List[float]] = {"octave_doubled_0_m12": [], "transposed_p12": []}
        for n in gt_tb:
            sc = str(n.get("sounding_class", "faithful_0"))
            if sc not in cm_r12:
                continue
            kp = int(n["pitch_midi"]); tn = float(n["onset_s"])
            k_lo = (kp - 12) if sc == "octave_doubled_0_m12" else kp
            b1 = int(cal441["h1_band"].get(k_lo, -1)); b2 = int(cal441["h1_band"].get(k_lo + 12, -1))
            if b1 < 0 or b2 < 0:
                continue
            ix = np.flatnonzero((times >= tn) & (times <= tn + 0.16))
            if ix.size >= 4:
                fl = float(fe["floor_hom"])
                cm_r12[sc].append(obs_s3._safe_pearson(np.log(fe["P_tot"][ix, b1] + fl), np.log(fe["P_tot"][ix, b2] + fl)))
        # H_+^2 Loewner vs P_perp vs d_s_eo on G05 TB simultaneous/staggered octave pairs vs single notes
        lw_oct: List[Tuple[float, float, float]] = []
        lw_oct_sim: List[Tuple[float, float, float]] = []
        lw_oct_stg: List[Tuple[float, float, float]] = []
        lw_sng: List[Tuple[float, float, float]] = []
        for n in gt_tb:
            ks = int(n.get("sounding_pitch_midi", n["pitch_midi"]))
            tn = float(n["onset_s"])
            if ks < 21 or ks + 12 > 108:
                continue
            b1 = int(cal441["h1_band"].get(ks, -1)); b2 = int(cal441["h1_band"].get(ks + 12, -1))
            b3 = int(cal441["key_h_band"][ks - 21, 2])
            if b1 < 0 or b2 < 0 or b3 < 0:
                continue
            oct_sim = [m for m in gt_tb if int(m.get("sounding_pitch_midi", m["pitch_midi"])) == ks + 12 and float(m["onset_s"]) <= tn + 0.04 and float(m["offset_s"]) >= tn + 0.08]
            oct_stg = [m for m in gt_tb if int(m.get("sounding_pitch_midi", m["pitch_midi"])) == ks + 12 and (tn + 0.04 < float(m["onset_s"]) <= tn + 0.15) and float(m["offset_s"]) >= tn + 0.04]
            oct_any = [m for m in gt_tb if int(m.get("sounding_pitch_midi", m["pitch_midi"])) == ks + 12 and float(m["onset_s"]) <= tn + 0.15 and float(m["offset_s"]) >= tn + 0.04]
            t_anc = tn
            if oct_sim:
                t_anc = max(tn, min(float(m["onset_s"]) for m in oct_sim))
            elif oct_any:
                t_anc = max(tn, min(float(m["onset_s"]) for m in oct_any))
            tf = max(0, min(len(times) - 1, int(np.argmin(np.abs(times - (t_anc + 0.08))))))
            vm = np.mean(V6[max(0, tf - 4) : tf + 1], axis=0)
            lw = obs_s3.compute_loewner_octave_residual(vm[:, b1], vm[:, b2])
            i1, s1, _ = obs_s3.stokes_from_bloch6_clipped(vm[:, b1])
            i2, s2, _ = obs_s3.stokes_from_bloch6_clipped(vm[:, b2])
            i3, s3, _ = obs_s3.stokes_from_bloch6_clipped(vm[:, b3])
            u1 = s1 / i1 if i1 > 0 else np.zeros(3); u2 = s2 / i2 if i2 > 0 else np.zeros(3); u3 = s3 / i3 if i3 > 0 else np.zeros(3)
            dseo = float(np.linalg.norm(u2 - u1) - np.linalg.norm(u3 - u1))
            trip = (lw["I_loew_frac"], lw["P_perp_frac"], dseo)
            if oct_any:
                lw_oct.append(trip)
                if oct_sim:
                    lw_oct_sim.append(trip)
                elif oct_stg:
                    lw_oct_stg.append(trip)
            else:
                lw_sng.append(trip)

        def _med3(xs: List[Tuple[float, float, float]]) -> Optional[Dict[str, float]]:
            if not xs:
                return None
            return {
                "n": len(xs),
                "I_loew_frac": round(float(np.median([x[0] for x in xs])), 4),
                "P_perp_frac": round(float(np.median([x[1] for x in xs])), 4),
                "d_s_eo": round(float(np.median([x[2] for x in xs])), 4),
            }

        tb_bcet_summary.append({
            "arrangement_id": aid, "n_gt": len(gt_tb), "n_valid": n_val, "n_b1": n_b1, "n_b2": n_b2,
            "comove_med_r12": {k: (round(float(np.median(v)), 4) if v else None) for k, v in cm_r12.items()},
            "comove_n": {k: len(v) for k, v in cm_r12.items()},
            "loewner_oct": _med3(lw_oct),
            "loewner_oct_simul": _med3(lw_oct_sim),
            "loewner_oct_stagger": _med3(lw_oct_stg),
            "loewner_no_oct": _med3(lw_sng),
        })

    # M8_09 note 4 (+-0.05 pan negative control) co-movement (BC-ET-S + apples-to-apples 20 ms fe P_tot r12)
    m809_r = next(x for x in ta_recs if str(x["excerpt_id"]).startswith("M8_09"))
    m809_w = _load_wav(ta_dir / str(m809_r["audio_relpath"]), 48000)
    m809_n4 = sorted(m809_r["notes"], key=lambda n: (float(n["onset_s"]), int(n["pitch_midi"])))[6:8]
    m809_n4_ft = _round_ft(obs_s3.compute_bcet_features(m809_w, 48000, int(m809_n4[0]["pitch_midi"]), float(m809_n4[0]["onset_s"]))) if m809_n4 else {}
    if m809_n4:
        fe89 = s1b.extract_bloch6_temporal_front_end(bank48, m809_w, hop_s=0.020)
        k89 = int(m809_n4[0]["pitch_midi"]); t89 = float(m809_n4[0]["onset_s"])
        b1_89 = int(cal48["h1_band"].get(k89, -1)); b2_89 = int(cal48["h1_band"].get(k89 + 12, -1))
        ix89 = np.flatnonzero((fe89["times"] >= t89) & (fe89["times"] <= t89 + 0.16))
        if b1_89 >= 0 and b2_89 >= 0 and ix89.size >= 4:
            fl89 = float(fe89["floor_hom"])
            m809_n4_ft["fe_ptot_r12_20ms"] = round(float(obs_s3._safe_pearson(np.log(fe89["P_tot"][ix89, b1_89] + fl89), np.log(fe89["P_tot"][ix89, b2_89] + fl89))), 6)

    return {
        "schema": "g05_s3_phase_a_v1",
        "wall_s": round(time.perf_counter() - t0, 2),
        "m8_06_dry_gt": m806_dry_gt,
        "m8_06_wet_plate_m14db_gt": m806_wet_gt,
        "m8_06_dry_pr": m806_dry_pr,
        "m8_06_wet_plate_m14db_pr": m806_wet_pr,
        "m8_06_plate_reverb_info": {k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v for k, v in wet_info.items()},
        "m8_06_counts": {
            "dry_gt_b1": sum(int(bool(x.get("pass_b1"))) for x in m806_dry_gt),
            "dry_gt_b2": sum(int(bool(x.get("pass_b2"))) for x in m806_dry_gt),
            "dry_pr_b1": sum(int(bool(x.get("pass_b1"))) for x in m806_dry_pr),
            "dry_pr_b2": sum(int(bool(x.get("pass_b2"))) for x in m806_dry_pr),
            "wet_gt_b1": sum(int(bool(x.get("pass_b1"))) for x in m806_wet_gt),
            "wet_gt_b2": sum(int(bool(x.get("pass_b2"))) for x in m806_wet_gt),
            "wet_pr_b1": sum(int(bool(x.get("pass_b1"))) for x in m806_wet_pr),
            "wet_pr_b2": sum(int(bool(x.get("pass_b2"))) for x in m806_wet_pr),
        },
        "invariance_max_delta_m8_06_pr40": inv_deltas,
        "kim_powers_median": {
            "m8_06": round(float(np.median(m806_kp)), 6) if m806_kp else None,
            "m8_09": round(float(np.median(m809_kp)), 6) if m809_kp else None,
        },
        "ctrl_39_direct_k": {
            "n": len(ctrl_direct),
            "n_b1": sum(int(bool(x.get("pass_b1"))) for x in ctrl_direct),
            "n_b2": sum(int(bool(x.get("pass_b2"))) for x in ctrl_direct),
            "b1_hits": [x for x in ctrl_direct if x.get("pass_b1")],
            "b2_hits": [x for x in ctrl_direct if x.get("pass_b2")],
            "rows": ctrl_direct,
        },
        "ctrl_39_k_eq_p_minus_12": {
            "n": len(ctrl_pm12),
            "n_b1": sum(int(bool(x.get("pass_b1"))) for x in ctrl_pm12),
            "n_b2": sum(int(bool(x.get("pass_b2"))) for x in ctrl_pm12),
            "b1_hits": [x for x in ctrl_pm12 if x.get("pass_b1")],
            "b2_hits": [x for x in ctrl_pm12 if x.get("pass_b2")],
        },
        "ta_65_bcet_summary": ta65_summary,
        "ta_loewner_vs_pperp_vs_dseo": loew_ta,
        "c4_cand_s1_14_vs_24": c4_rows,
        "tb_12_bcet_and_comove": tb_bcet_summary,
        "m8_09_note4_neg_ctrl": m809_n4_ft,
    }


# =============================================================================
# 2. PHASE B WORKER (100% GT-FREE; SHARED TRACKER + `copy.deepcopy(dg)`)
# =============================================================================
def _worker_fn(
    wid: int,
    ev_g05_path: str,
    s3_obs_path: str,
    s3_obs_sha: str,
    cal_pack: Dict[str, Any],
    arm_ids: Sequence[str],
    use_proxy_cache: bool,
    work_q: Any,
    out_q: Any,
) -> None:
    try:
        ev_g05 = _load_mod_sha_verified("eval_g05_dev_s3w", Path(ev_g05_path), PINNED_EXTRA_SHAS["eval_g05_dev"])
        ev_g05.install_audit_guard(f"G05_S3_W{wid}", allow_public_receipts=False)
        _install_extra_g01_blind_hook(f"G05_S3_W{wid}")
        assert __debug__, "Worker MUST NOT run with -O!"
        t_init = time.perf_counter()

        obs_s3 = _load_mod_sha_verified("g05_s3_obs_s3w", Path(s3_obs_path), s3_obs_sha)
        par = obs_s3.load_parents(verify_sha=True)
        s3b_win, g4_core, s2_skirt, s3_s2win, s1_win, s2g_win = obs_s3.make_g05_s2_winner_cfgs(par)
        arm_cfgs: Dict[str, Any] = {}
        sig_groups: Dict[Tuple[str, bool], List[str]] = {}
        for aid in arm_ids:
            sc3g = obs_s3.G05S3Config(**ARM_SPECS[aid])
            obs_s3.validate_septuple_caller_guard(s3b_win, g4_core, s2_skirt, s3_s2win, s1_win, s2g_win, sc3g, par)
            arm_cfgs[aid] = sc3g
            sig_groups.setdefault(sc3g.tracker_sig(), []).append(aid)

        b1, s1b, s3a, s3b = par["b1"], par["s1b"], par["s3a"], par["s3b"]
        bank48 = s3a.MultiResParsevalBankS3(sr=48000)
        bank441 = s3a.MultiResParsevalBankS3(sr=44100)
        cal48, cal441 = cal_pack["cal48_g4"], cal_pack["cal441_g4"]
        n_b = int(b1.N_B)
        init_s = round(time.perf_counter() - t_init, 2)
        t_work = time.perf_counter()
        n_done = 0

        while True:
            it = work_q.get()
            if it is None:
                break
            key = str(it["key"])
            suite = str(it["suite"])
            sr = int(it["sr"])
            wav = _load_wav(Path(it["audio_abs"]), sr, float(it["scale"]))
            bank, cal = (bank48, cal48) if sr == 48000 else (bank441, cal441)
            fe = s1b.extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)
            fe10 = s3b.extract_10ms_stereo_front_end(bank, wav, b1._bloch6_from_z, n_b, hop_s=0.010)
            _freeze_arrays_inplace(fe)
            _freeze_arrays_inplace(fe10)

            pcache_by_sig: Optional[Dict[Tuple[Any, ...], Dict[bytes, Any]]] = {} if use_proxy_cache else None
            rec: Dict[str, Any] = {
                "events": {}, "diag": {}, "wall_s": {}, "clust_diag": {},
                "forced_k_events": {}, "f1_inv_delta": 0.0,
            }
            need_cluster = not suite.endswith("_SW")
            want_fk = suite in ("G05_TB", "G05_TA")

            for tsig, grp_arms in sig_groups.items():
                lead_aid = grp_arms[0]
                lead_cfg = arm_cfgs[lead_aid]
                pc = pcache_by_sig.setdefault(obs_s3.proxy_cache_sig(s3_s2win, lead_cfg), {}) if pcache_by_sig is not None else None
                t_tr0 = time.perf_counter()
                ev_pre, _, dg_base = obs_s3.run_g05s3_track(
                    wav, bank, cal,
                    s2_cfg=s2_skirt, s3b_cfg=s3b_win, g4_cfg=g4_core,
                    s3_cfg=s3_s2win, s1_cfg=s1_win, s2_g05_cfg=s2g_win, s3_g05_cfg=lead_cfg,
                    parents=par, fe_in=fe, fe10_in=fe10, return_grid=False,
                    proxy_cache=pc, log_a3_all_wide=True,
                )
                tr_wall = time.perf_counter() - t_tr0
                if not use_proxy_cache:
                    assert int(dg_base["proxy"].get("n_proxy_cache_hits", 0)) == 0, f"Unexpected cache hit on {lead_aid} {key}!"
                bundle = obs_s3.extract_cluster_bundle_g05s3(wav, ev_pre, bank, cal, par, fe) if (need_cluster and ev_pre) else None

                tr_d_base = dg_base.get("tracker", {})
                pr_d_base = dg_base.get("proxy", {})
                clean_pr = {k: int(v) for k, v in pr_d_base.items() if isinstance(v, (int, np.integer)) and not isinstance(v, bool)}
                clean_tr = {
                    **{k: int(tr_d_base.get(k, 0)) for k in S3_INT_DIAG_KEYS},
                    "a1b_max_chain_cnt": int(tr_d_base.get("a1b_max_chain_cnt", 0)),
                    "a1b_max_chain_span_s": float(tr_d_base.get("a1b_max_chain_span_s", 0.0)),
                }
                clean_a3 = {
                    "pol_cd": [float(x) for x in tr_d_base.get("a3_merge_pol_cd", [])],
                    "ild_diff": [float(x) for x in tr_d_base.get("a3_merge_ild_diff", [])],
                    "gap_ms": [float(x) for x in tr_d_base.get("a3_merge_gap_ms", [])],
                }
                wide_recs = list(tr_d_base.get("a3_wide_records", []))
                a2_sh = [float(x) for x in tr_d_base.get("a2_hinge_shift_ms", [])]

                for idx_a, aid in enumerate(grp_arms):
                    sc3g = arm_cfgs[aid]
                    t_c0 = time.perf_counter()
                    dg_arm = copy.deepcopy(dg_base)
                    if need_cluster:
                        ev_cl, inv, cdg = obs_s3.cluster_events_g05s3(wav, ev_pre, bank, cal, sc3g, par, fe=fe, feats_in=bundle)
                        ev_fin = obs_s3.apply_post_d15_hinge_g05s3(ev_cl, dg_arm, par)
                        rec["events"][aid] = ev_g05._strip_events(ev_fin)
                        rec["f1_inv_delta"] = max(rec["f1_inv_delta"], float(inv))
                        rec["clust_diag"][aid] = {
                            "k_hat": int(cdg.get("k_hat", 0)),
                            "k_bic": int(cdg.get("k_bic", 0)),
                            "d_eff": float(cdg.get("d_eff", 0.0)),
                            "b_mono": float(cdg.get("b_mono", 1.0)),
                            "m_nodes": int(cdg.get("m_nodes", 0)),
                        }
                        if want_fk and ev_pre:
                            fk_map: Dict[str, List[Dict[str, Any]]] = {}
                            for kf in (2, 3, 4):
                                efk, inv_fk, _ = obs_s3.cluster_events_g05s3(wav, ev_pre, bank, cal, sc3g, par, fe=fe, feats_in=bundle, forced_k=kf)
                                assert inv_fk == 0.0
                                fk_map[str(kf)] = ev_g05._strip_events(efk)
                            rec["forced_k_events"][aid] = fk_map
                    else:
                        ev_fin = obs_s3.apply_post_d15_hinge_g05s3(ev_pre, dg_arm, par)
                        rec["events"][aid] = ev_g05._strip_events(ev_fin)
                    assert not dg_arm["tracker"].get("_post_d15_pending", False), f"Unconsumed hinge map on {aid} {key}!"
                    rec["diag"][aid] = {
                        "proxy": dict(clean_pr),
                        "tracker": dict(clean_tr),
                        "a3_lists": clean_a3,
                        "a3_wide_records": wide_recs if idx_a == 0 else [],
                        "a2_shifts_ms": a2_sh,
                        "causality": str(dg_base.get("causality", "")),
                        "shared_tracker_from": None if idx_a == 0 else lead_aid,
                    }
                    rec["wall_s"][aid] = round((tr_wall if idx_a == 0 else 0.0) + (time.perf_counter() - t_c0), 2)

            assert rec["f1_inv_delta"] == 0.0, f"F1 invariance violation on {key}: {rec['f1_inv_delta']}"
            del pcache_by_sig, fe, fe10, wav
            n_done += 1
            out_q.put(("ITEM", wid, key, rec))
            if it["is_long"]:
                print(f"  [W{wid:02d}] #{n_done} {key} arms={len(arm_ids)} wall={rec['wall_s']}", flush=True)
        out_q.put(("DONE", wid, init_s, round(time.perf_counter() - t_work, 2)))
    except Exception:
        out_q.put(("ERR", wid, traceback.format_exc()))
        raise


# =============================================================================
# 3. SCORING, PARITY, `34/34` GATES & `Rule 3` DECOUPLING
# =============================================================================
def _check_parity_vs_s2b(
    raw_res: Dict[str, Dict[str, Any]],
    arm_s30: Dict[str, Any],
    s2b_res: Dict[str, Any],
    s2b_evs: Dict[str, Any],
    include_shield: bool,
    include_sweep: bool,
) -> Dict[str, Any]:
    ref_id = "s2b_a1a_a2b_postd15"
    ref_arm = s2b_res["arms"][ref_id]
    n_keys = n_ev_diffs = 0
    max_dt = 0.0
    samples: List[Dict[str, Any]] = []
    for k in sorted(s2b_evs):
        if not k.startswith(("G05_TB::", "G05_TA::")):
            continue
        if k not in raw_res or "s3_0_s2_parity" not in raw_res[k]["events"]:
            n_ev_diffs += 1; continue
        n_keys += 1
        re_l = s2b_evs[k][ref_id]; ge_l = raw_res[k]["events"]["s3_0_s2_parity"]
        if len(re_l) != len(ge_l):
            n_ev_diffs += 1
            if len(samples) < 10:
                samples.append({"key": k, "len_ref": len(re_l), "len_got": len(ge_l)})
            continue
        for er, eg in zip(re_l, ge_l):
            dt = max(abs(float(er["onset_s"]) - float(eg["onset_s"])), abs(float(er["offset_s"]) - float(eg["offset_s"])))
            if int(er["pitch_midi"]) != int(eg["pitch_midi"]) or str(er["track_id"]) != str(eg["track_id"]) or dt > 0.0:
                n_ev_diffs += 1; max_dt = max(max_dt, dt)
                if len(samples) < 10:
                    samples.append({"key": k, "ref": er, "got": eg})
                break
    sub_keys = ["g05_tb_slices", "g05_ta_macro_9", "g05_ta_rest", "g05_tb_per_item", "g05_ta_by_tier"]
    if include_sweep:
        sub_keys.append("reverb_sweep")
    if include_shield:
        sub_keys.extend(["shield_rest_by_suite", "shield"])
    _s3_tb_extra = ("k_bic", "d_eff", "forced_k_ari_snd")
    def _norm_sub(sk: str, obj: Any, is_s30: bool) -> Any:
        if is_s30 and sk == "g05_tb_per_item" and isinstance(obj, list):
            return [{k: v for k, v in row.items() if k not in _s3_tb_extra} for row in obj]
        return obj
    sub_eq = {sk: (_norm_sub(sk, arm_s30.get(sk), True) == ref_arm.get(sk)) for sk in sub_keys}
    hf_g05 = int(arm_s30["s3_diag"]["counts_g05"]["n_a2_hinge_fire"])
    hf_all = int(arm_s30["s3_diag"]["counts_all_items"]["n_a2_hinge_fire"])
    ref_hf_g05 = int(ref_arm["s2_diag"]["counts_g05"]["n_a2_hinge_fire"])
    ref_hf_all = int(ref_arm["s2_diag"]["counts_all_items"]["n_a2_hinge_fire"])
    hf_all_ok = (hf_all == ref_hf_all) if (include_shield and include_sweep) else True
    hf_ok = (hf_g05 == ref_hf_g05) and hf_all_ok and (hf_g05 > 0)
    ok = (n_keys == 77) and (n_ev_diffs == 0) and (max_dt == 0.0) and all(sub_eq.values()) and hf_ok
    return {
        "ok": ok, "ref_arm_id": ref_id, "n_keys_checked": n_keys, "n_event_diffs": n_ev_diffs,
        "max_abs_dt": max_dt, "n_subdicts_checked": len(sub_keys),
        "n_subdicts_equal": sum(1 for v in sub_eq.values() if v), "subdict_eq": sub_eq,
        "n_a2_hinge_fire_g05": hf_g05, "n_a2_hinge_fire_all": hf_all,
        "ref_n_a2_hinge_fire_g05": ref_hf_g05, "ref_n_a2_hinge_fire_all": ref_hf_all,
        "diff_samples": samples,
    }


def _compute_shield_rest_by_suite(arm_id: str, raw_res: Dict[str, Any], items: Sequence[Dict[str, Any]], meta_store: Dict[str, Any], ev_g04: Any, e2g: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for suite in ("G04_TA", "G03_TA", "G02_TA"):
        rows: List[Dict[str, Any]] = []
        for it in items:
            if it["suite"] != suite or arm_id not in raw_res[it["key"]]["events"]:
                continue
            key = it["key"]
            g100 = e2g(raw_res[key]["events"][arm_id], float(it["dur_s"]))
            rfp, rtot = ev_g04._count_rest(g100, meta_store[key].get("rest", []))
            rec = meta_store[key].get("rec", {})
            rows.append({"excerpt_id": it["eid"], "rest_fp": rfp, "rest_tot": rtot, "rest_class": rec.get("rest_class"), "rest_twin_group": rec.get("rest_twin_group")})
        if rows:
            rd = ev_g04._summarize_rest_decoupled(rows)
            out[suite.lower()] = {
                "dedicated_trap_fp": int(rd["dedicated_trap_fp"]), "dedicated_trap_tot": int(rd["dedicated_trap_tot"]),
                "mixed_reverb_raw_fp": int(rd["mixed_reverb_raw_fp"]), "mixed_reverb_raw_tot": int(rd["mixed_reverb_raw_tot"]),
                "total_raw_fp": int(rd["total_raw_fp"]), "total_raw_tot": int(rd["total_raw_tot"]),
                "nonzero_items": {k: v for k, v in rd["per_item"].items() if v["fp"] > 0},
            }
    g1_fp = g1_tot = 0; g1_nz: Dict[str, Any] = {}; has_g1 = False
    for it in items:
        if it["suite"] != "G01_TA" or arm_id not in raw_res[it["key"]]["events"]:
            continue
        has_g1 = True
        if str(it["eid"]).endswith("_rest"):
            sl = e2g(raw_res[it["key"]]["events"][arm_id], float(it["dur_s"]))[14:]
            rt = int(len(sl)); rf = int(np.sum(np.any(sl > 0.0, axis=1)))
            g1_tot += rt; g1_fp += rf
            if rf > 0:
                g1_nz[str(it["eid"])] = {"fp": rf, "tot": rt}
    if has_g1:
        out["g01_ta"] = {"dedicated_trap_fp": g1_fp, "dedicated_trap_tot": g1_tot, "nonzero_items": g1_nz}
    return out


def _dig_required(d: Any, ks: Tuple[str, ...], label: str) -> Any:
    cur = d
    for kk in ks:
        assert isinstance(cur, dict) and (kk in cur), f"Fail-closed missing required shield key {label}: {ks}"
        cur = cur[kk]
    return cur


def _evaluate_safety_gates_s3(
    arm: Dict[str, Any],
    b3_ref_arm: Dict[str, Any],
    s30_ref_arm: Dict[str, Any],
    tot_ov_all: int,
    tot_nonpos_all: int,
    tot_short40_all: int,
    arm_nonfinite: int,
    f1_inv_delta: float,
    include_shield: bool,
    include_sweep: bool,
) -> Dict[str, Any]:
    """`34/34` hard safety & protection gates + soft `m7_06_tp_eq_6_target` (`G05_S3_PROTOCOL §5 Rule 2`)."""
    g: Dict[str, bool] = {}
    rest = arm["g05_ta_rest"]
    g["g05_ded_rest_0"] = (int(rest["dedicated_trap_fp"]) == 0)
    g["g05_mix_rest_0"] = (int(rest["mixed_reverb_dedup_fp"]) == 0)
    if include_sweep:
        g["g05_sweep_le_7"] = (int(arm["reverb_sweep"]["rest_fp"]) <= 7)
        g["g05_sweep_le_5"] = (int(arm["reverb_sweep"]["rest_fp"]) <= 5)
    ta_by_pref = {"_".join(r["excerpt_id"].split("_")[:2]): r for r in arm["g05_ta_all_rows"]}
    g["m7_06_tp_ge_5"] = (int(ta_by_pref["M7_06"]["extra"]["m50_tp"]) >= 5)
    g["m7_06_tp_eq_6_target"] = (int(ta_by_pref["M7_06"]["extra"]["m50_tp"]) == 6)
    g["r0_06_max_trem_le_3"] = (int(arm["r0_06_multishift"]["max_trem_ev"]) <= 3)
    for mp_k in ("M6_07", "M6_08", "M7_08"):
        ex = ta_by_pref[mp_k]["extra"]
        g[f"{mp_k.lower()}_oct_0"] = (int(ex.get("oct_halluc_ev", ex.get("n_oct_fp", 0))) == 0)
    g["m8_09_upper_rec_1"] = (float(ta_by_pref["M8_09"]["extra"]["upper_oct_rec"]) == 1.0)
    g["m3_05_khat_1"] = (int(ta_by_pref["M3_05"]["k_hat"]) == 1)
    g["same_pitch_overlaps_0"] = (tot_ov_all == 0)
    g["nonpos_dur_0"] = (tot_nonpos_all == 0)
    g["r0_scale_inv_g05"] = bool(arm["r0_scale_inv_g05"].get("events_identical", False))
    g["f1_inv_delta_0"] = (float(f1_inv_delta) == 0.0)
    g["short_lt_40ms_0"] = (tot_short40_all == 0)
    g["nonfinite_count_0"] = (arm_nonfinite == 0)

    # New 4 always-on S3 gates (+ g05_sweep_le_5 above = 5 new total)
    g["m2_03_khat_le_2"] = (int(ta_by_pref["M2_03"]["k_hat"]) <= 2)
    g["r0_06_khat_eq_1"] = (int(ta_by_pref["R0_06"]["k_hat"]) == 1)
    k1_over = sum(1 for r in arm["g05_ta_all_rows"] if int(r["k_gt"]) == 1 and int(r["k_hat"]) > 1)
    g["g05_ta_k1_oversplit_le_1"] = (k1_over <= 1)
    tb_2trk_ek = sum(1 for r in arm["g05_tb_per_item"] if int(r["k_gt"]) == 2 and int(r["k_hat"]) == 2)
    g["g05_tb_2trk_ek_ge_3"] = (tb_2trk_ek >= 3)

    sh_b3: Dict[str, float] = {}; sh_s30: Dict[str, float] = {}; new_ded: Dict[str, int] = {}
    if include_shield:
        sh = arm["shield"]; rsh_b3 = b3_ref_arm["shield"]; rsh_s30 = s30_ref_arm["shield"]
        g["r0_scale_inv_g04"] = bool(_dig_required(sh, ("r0_scale_inv_g04", "events_identical"), "arm"))
        for sk, path in (
            ("g04_tb", ("g04_tb", "all_8", "m50_snd")),
            ("g03_tb", ("g03_tb", "all_12", "m50_snd")),
            ("g02_tb", ("g02_tb", "m50_snd")),
            ("g01_tb", ("g01_tb", "m50")),
        ):
            va = float(_dig_required(sh, path, f"arm.{sk}"))
            vb = float(_dig_required(rsh_b3, path, f"b3.{sk}"))
            vs = float(_dig_required(rsh_s30, path, f"s30.{sk}"))
            dl_b = round(va - vb, 4); dl_s = round(va - vs, 4)
            sh_b3[sk] = dl_b; sh_s30[sk] = dl_s
            g[f"shield_{sk}_nonreg"] = (dl_b >= -0.0050 - 1e-12)
            g[f"shield_{sk}_nonreg_vs_s3_0"] = (dl_s >= -0.0050 - 1e-12)
        sr_a = arm.get("shield_rest_by_suite", {}); sr_b = b3_ref_arm.get("shield_rest_by_suite", {})
        for sk in ("g04_ta", "g03_ta", "g02_ta", "g01_ta"):
            diff_d = int(sr_a[sk]["dedicated_trap_fp"]) - int(sr_b[sk]["dedicated_trap_fp"])
            new_ded[sk] = diff_d
            g[f"shield_{sk}_no_new_ded_rest"] = (diff_d <= 0)

    hard_keys = [k for k in g if k != "m7_06_tp_eq_6_target"]
    exp_hard = 19 + (2 if include_sweep else 0) + (13 if include_shield else 0)
    assert len(hard_keys) == exp_hard, f"Expected {exp_hard} hard gates, got {len(hard_keys)}"
    return {
        "hard_pass": all(g[k] for k in hard_keys),
        "n_hard_pass": sum(1 for k in hard_keys if g[k]),
        "n_hard_total": len(hard_keys),
        "failed_hard": [k for k in hard_keys if not g[k]],
        "g05_ta_k1_oversplit_count": int(k1_over),
        "g05_tb_2trk_ek_count": int(tb_2trk_ek),
        "gates": g,
        "shield_tb_deltas_vs_b3": sh_b3,
        "shield_tb_deltas_vs_s3_0": sh_s30,
        "shield_new_ded_rest_vs_b3": new_ded,
    }


def _compute_aggregates(arm: Dict[str, Any], include_shield: bool) -> Dict[str, Any]:
    s = arm["g05_tb_slices"]["all_12"]
    bt = arm["g05_ta_by_tier"]
    ta9_off50_raw = float(np.mean([float(bt[t]["off50"]) for t in TA9_TIERS]))
    ta9_tf1_raw = float(np.mean([float(bt[t]["track_f1"]) for t in TA9_TIERS]))
    ta_rows = arm["g05_ta_all_rows"]
    ta_ek = sum(1 for r in ta_rows if int(r["k_hat"]) == int(r["k_gt"]))
    ta_ek_ge2 = sum(1 for r in ta_rows if int(r["k_gt"]) >= 2 and int(r["k_hat"]) == int(r["k_gt"]))
    ta_n_ge2 = sum(1 for r in ta_rows if int(r["k_gt"]) >= 2)
    out: Dict[str, Any] = {
        "ta9_off50_excl_m4_diag_raw": round(ta9_off50_raw, 6),
        "ta9_off50_excl_m4_diag": round(ta9_off50_raw, 4),
        "ta9_tf1_raw": round(ta9_tf1_raw, 6),
        "ta_exact_k": int(ta_ek),
        "ta_exact_k_tot": len(ta_rows),
        "ta_exact_k_ge2": int(ta_ek_ge2),
        "ta_n_ge2": int(ta_n_ge2),
    }
    tb_rows = arm["g05_tb_per_item"]
    ari_no07 = [float(r["ari_snd"]) for r in tb_rows if str(r["arrangement_id"]) != "g5d_07"]
    out["ari_snd_all_12"] = round(float(np.mean([float(r["ari_snd"]) for r in tb_rows])), 4) if tb_rows else None
    out["ari_snd_excl_g5d_07"] = round(float(np.mean(ari_no07)), 4) if ari_no07 else None
    out["mean_k_hat_g05_tb"] = round(float(np.mean([int(r["k_hat"]) for r in tb_rows])), 2) if tb_rows else None
    if include_shield and arm.get("shield"):
        sh = arm["shield"]
        m50s = [float(s["m50_snd"]), float(sh["g04_tb"]["all_8"]["m50_snd"]), float(sh["g03_tb"]["all_12"]["m50_snd"]), float(sh["g02_tb"]["m50_snd"]), float(sh["g01_tb"]["m50"])]
        tf1s = [float(s["track_f1_snd"]), float(sh["g04_tb"]["all_8"]["track_f1_snd"]), float(sh["g03_tb"]["all_12"]["track_f1_snd"]), float(sh["g02_tb"]["track_f1"]), float(sh["g01_tb"]["track_f1"])]
        wts = [12.0, 8.0, 12.0, 6.0, 4.0]
        out["macro5_M50"] = round(float(np.mean(m50s)), 6)
        out["w42_M50"] = round(float(sum(a * b for a, b in zip(m50s, wts)) / 42.0), 6)
        out["macro5_TF1"] = round(float(np.mean(tf1s)), 6)
        out["w42_TF1"] = round(float(sum(a * b for a, b in zip(tf1s, wts)) / 42.0), 6)
    return out


# =============================================================================
# 4. SELFTEST (`>= 20` DETERMINISTIC CHECKS, `0` REAL AUDIO, `0` BLIND ACCESS)
# =============================================================================
def run_selftest(br: Path, self_p: Path) -> int:
    assert __debug__, "Selftest MUST NOT run with -O!"
    t0 = time.perf_counter()
    results: List[Tuple[int, str, bool, str]] = []

    def chk(name: str, ok: bool, detail: str = "") -> None:
        idx = len(results) + 1
        results.append((idx, name, bool(ok), detail))
        print(f"  [{idx:02d}] {'PASS' if ok else 'FAIL'} {name}" + (f" ({detail})" if detail else ""), flush=True)

    raw_src = self_p.read_text(encoding="utf-8")
    tree = ast.parse(raw_src)
    top_e = [
        n.lineno for i, n in enumerate(tree.body)
        if isinstance(n, ast.Expr) and not (i == 0 and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))
    ]
    chk("ast_top_expr_empty", top_e == [], f"top={top_e}")

    priv_lit = "custodian_" + "private"
    bad_pk = [
        n.lineno for n in ast.walk(tree)
        if isinstance(n, ast.keyword) and n.arg == "allow_pickle"
        and not (isinstance(n.value, ast.Constant) and n.value.value is False)
    ]
    chk("no_priv_literal_and_pickle_false", (priv_lit not in raw_src) and (bad_pk == []), f"bad_pk={bad_pk}")
    chk("lf_only_cr0", b"\r" not in self_p.read_bytes(), "cr=0")

    # 04. --run-tag guard
    rt_ok = True
    for ok_t in ("s3a", "s3b_pure-1"):
        _validate_run_tag(ok_t)
    for bad_t in ("", "s3/a", "../x", "s3 a", "blind_s3", "s3_private", "mySeal", "secret1", "vault"):
        try:
            _validate_run_tag(bad_t); rt_ok = False
        except ValueError:
            pass
    chk("run_tag_guard", rt_ok, "2 valid, 9 invalid rejected")

    # 05. --out-dir & --addendum-path guard
    st_dir = br / "studies/G05_S3_clustering_rep"
    od_ok = True
    _validate_study_subpath(st_dir / "dev_run_s3a", st_dir, "--out-dir")
    _validate_study_subpath(st_dir / "G05_S3B_ADDENDUM.md", st_dir, "--addendum-path")
    for bad_p in (br / "benchmarks/G05/tmp", st_dir, st_dir / "blind_run", st_dir / f"x_{priv_lit}", st_dir / "seal_test"):
        try:
            _validate_study_subpath(bad_p, st_dir, "--out-dir"); od_ok = False
        except ValueError:
            pass
    chk("out_dir_and_addendum_guard", od_ok, "5 invalid rejected")

    # 06. Strict parse_constant
    pc_ok = True
    for bj in ("NaN", "Infinity", "-Infinity"):
        try:
            json.loads(bj, parse_constant=_reject_json_const); pc_ok = False
        except ValueError:
            pass
    chk("json_strict_parse_constant", pc_ok, "NaN/Inf rejected")

    # 07. Inline SHA checks BEFORE _load_mod on all 4 specified modules (`D-E080-1`)
    ev_g05_p = br / "benchmarks/G05/eval_g05_dev.py"
    g05_s2_p = br / "studies/G05_S2_bloom_offset/g05_s2_observer.py"
    b_g05_p = br / "benchmarks/G05/build_g05_tier_a.py"
    b_g01_p = br / "benchmarks/G01/build_g01_tier_a.py"
    pre4 = (
        _sha256_file_inline(ev_g05_p) == PINNED_EXTRA_SHAS["eval_g05_dev"]
        and _sha256_file_inline(g05_s2_p) == PINNED_EXTRA_SHAS["g05_s2_observer"]
        and _sha256_file_inline(b_g05_p) == BUILD_G05_TA_SHA
        and _sha256_file_inline(b_g01_p) == PINNED_EXTRA_SHAS["build_g01_tier_a"]
    )
    chk("inline_sha_4_modules_pre_load", pre4, "eval_g05/g05_s2/build_g05/build_g01")

    ev_g05 = _load_mod_sha_verified("eval_g05_dev_s3st", ev_g05_p, PINNED_EXTRA_SHAS["eval_g05_dev"])
    ev_g05.install_audit_guard("G05_S3_SELFTEST", allow_public_receipts=True)
    _install_extra_g01_blind_hook("G05_S3_SELFTEST")
    _install_extra_g01_blind_hook("G05_S3_SELFTEST")

    # 08. g01/blind_ hook negative tests (blind_eval + blind_xyz)
    g01b_ok = bool(_EXTRA_HOOK_GUARD)
    for bp in ("x/g01/blind_eval/t.json", "x/g01/blind_xyz/t.json"):
        try:
            open(bp, "r"); g01b_ok = False
        except PermissionError:
            pass
        except OSError:
            g01b_ok = False
    chk("g01_blind_hook_blocks_idempotent", g01b_ok, "blind_eval+blind_xyz blocked")

    # 09. Exact 4-pair SHA grid (60/61/63/64) & 57 pinned SHAs + optional --addendum-path (+1)
    s3_obs_p = st_dir / "g05_s3_observer.py"
    tr_ff = _build_all_tracked_paths(br, ev_g05, self_p, s3_obs_p, False, False)
    tr_ft = _build_all_tracked_paths(br, ev_g05, self_p, s3_obs_p, True, False)
    tr_tf = _build_all_tracked_paths(br, ev_g05, self_p, s3_obs_p, False, True)
    tr_tt = _build_all_tracked_paths(br, ev_g05, self_p, s3_obs_p, True, True)
    all_exp = {**ev_g05.EXPECTED_SHAS, **PINNED_EXTRA_SHAS, **PINNED_SHIELD_SHAS}
    bad_exp = [k for k, exp in all_exp.items() if ev_g05.sha256_file(tr_tt[k]) != exp]
    chk(
        "tracked_sha_60_61_63_64_and_57_pins",
        len(tr_ff) == 60 and len(tr_ft) == 61 and len(tr_tf) == 61 and len(tr_tt) == 62
        and len(ev_g05.EXPECTED_SHAS) == 32 and len(PINNED_EXTRA_SHAS) == 24 and len(PINNED_SHIELD_SHAS) == 1
        and len(all_exp) == 57 and bad_exp == [],
        f"({len(tr_ff)},{len(tr_ft)},{len(tr_tf)}+2,{len(tr_tt)}+2), pins={len(all_exp)}, bad={bad_exp}",
    )

    # 10. Optional --addendum-path increments count by +1 (61/62/64/65)
    with tempfile.TemporaryDirectory(prefix="g05s3_add_") as td:
        ap_tmp = Path(td) / "add.md"
        ap_tmp.write_text("# test\n", encoding="utf-8")
        tr_add = _build_all_tracked_paths(br, ev_g05, self_p, s3_obs_p, True, True, addendum_path=ap_tmp)
        chk("addendum_path_increments_sha_grid", len(tr_add) == len(tr_tt) + 1 and "G05_S3B_ADDENDUM" in tr_add, f"len={len(tr_add)}+2=65")

    # 11. Fail-closed seal receipts unopened
    _assert_seal_unopened(tr_tt["g05_seal_a"])
    _assert_seal_unopened(tr_tt["g05_seal_b"])
    chk("g05_seals_unopened", True, "0/0 int, retired=False")

    # 12. 8 negative `_assert_seal_unopened` unit tests
    neg_ok = True
    bad_payloads = [
        {"blind_v5_queries_opened": False, "permanently_retired": False},
        {"blind_v5_queries_opened": True, "permanently_retired": False},
        {"blind_v5_queries_opened": -1, "permanently_retired": False},
        {"blind_v5_queries_opened": "0", "permanently_retired": False},
        {"permanently_retired": False},
        {"blind_v5_queries_opened": 0, "permanently_retired": True},
        {"blind_v5_queries_opened": 0, "permanently_retired": False, "retired_blind_splits_opened": 1},
        {"blind_v5_queries_opened": 0, "permanently_retired": False, "retired_blind_splits_opened": False},
    ]
    with tempfile.TemporaryDirectory(prefix="g05s3_rc_") as td:
        for i, pay in enumerate(bad_payloads):
            pp = Path(td) / f"p_{i}.json"
            pp.write_text(json.dumps(pay), encoding="utf-8")
            try:
                _assert_seal_unopened(pp); neg_ok = False
            except AssertionError:
                pass
        pv = Path(td) / "ok.json"
        pv.write_text(json.dumps({"blind_v5_queries_opened": 0, "permanently_retired": False, "retired_blind_splits_opened": 0}), encoding="utf-8")
        _assert_seal_unopened(pv)
    chk("seal_unopened_8_negative_tests", neg_ok, f"rejected={len(bad_payloads)}")

    # 13. ARM_SPECS count (11 canonical S3a + 193 s3b_* = 204) & key combos
    s3b_als = [k for k in ARM_SPECS if k.startswith("s3b_")]
    req_als = ("s3b_a1_a2_a3_a4", "s3b_a2_a3_a4_b2", "s3b_a4_b2", "s3b_a1_a4_b1", "s3b_a0adm_b2", "s3b_b2_b3")
    chk(
        "arm_specs_11_s3a_193_s3b_204_tot",
        len(DEFAULT_S3A_ARMS) == 11 and len(s3b_als) == 193 and len(ARM_SPECS) == 204
        and all(a in ARM_SPECS for a in DEFAULT_S3A_ARMS) and all(a in ARM_SPECS for a in req_als),
        f"s3a=11, s3b={len(s3b_als)}, tot={len(ARM_SPECS)}",
    )

    # 14. All 204 arms pass septuple caller guard
    obs_s3 = _load_mod("g05_s3_obs_s3st", s3_obs_p)
    par = obs_s3.load_parents(verify_sha=True, branch_dir=br)
    s3b_w, g4_c, s2_c, s3_w, s1_w, s2g_w = obs_s3.make_g05_s2_winner_cfgs(par)
    all_ok = True; all_err = ""
    for aid, sp in ARM_SPECS.items():
        try:
            obs_s3.validate_septuple_caller_guard(s3b_w, g4_c, s2_c, s3_w, s1_w, s2g_w, obs_s3.G05S3Config(**sp), par)
        except Exception as exc:
            all_ok = False; all_err = f"{aid}: {exc}"; break
    chk("all_204_arms_pass_septuple_guard", all_ok, "204/204 OK" if all_ok else all_err)

    # 15. Holm-Bonferroni & _m50_contingency unit checks
    hb = _holm_bonferroni([0.01, 0.04, 0.03, None])
    gt_t = [{"pitch_midi": 60, "onset_s": 0.1, "track_id": 0}, {"pitch_midi": 64, "onset_s": 0.2, "track_id": 1}]
    pr_t = [{"pitch_midi": 60, "onset_s": 0.11, "track_id": "track_1"}, {"pitch_midi": 67, "onset_s": 0.5, "track_id": "track_2"}]
    ct = _m50_contingency(gt_t, pr_t)
    chk("holm_and_m50_contingency", hb == [0.03, 0.06, 0.06, None] and ct["n_tp"] == 1 and ct["unmatched_pred_by_track"]["track_2"] == 1, f"hb={hb}")

    # 16. 34/34 gate count & new S3 gate behavior (on synthetic stub arm)
    stub_ta = [{"excerpt_id": f"{p}_x", "k_gt": 1, "k_hat": 1, "extra": {"m50_tp": 6, "oct_halluc_ev": 0, "upper_oct_rec": 1.0}} for p in ("M7_06", "M6_07", "M6_08", "M7_08", "M8_09", "M3_05", "M2_03", "R0_06")]
    stub_ta[6]["k_hat"] = 2  # M2_03 k_hat=2 -> 1 oversplit (<= 1 OK)
    stub_tb = [{"k_gt": 2, "k_hat": 2} for _ in range(3)] + [{"k_gt": 2, "k_hat": 1}]
    stub_sh = {"r0_scale_inv_g04": {"events_identical": True}, "g04_tb": {"all_8": {"m50_snd": 0.28}}, "g03_tb": {"all_12": {"m50_snd": 0.31}}, "g02_tb": {"m50_snd": 0.47}, "g01_tb": {"m50": 0.44}}
    stub_sr = {sk: {"dedicated_trap_fp": 0} for sk in ("g04_ta", "g03_ta", "g02_ta", "g01_ta")}
    stub = {"g05_ta_rest": {"dedicated_trap_fp": 0, "mixed_reverb_dedup_fp": 0}, "reverb_sweep": {"rest_fp": 5}, "g05_ta_all_rows": stub_ta, "r0_06_multishift": {"max_trem_ev": 3}, "r0_scale_inv_g05": {"events_identical": True}, "g05_tb_per_item": stub_tb, "shield": stub_sh, "shield_rest_by_suite": stub_sr}
    sg = _evaluate_safety_gates_s3(stub, stub, stub, 0, 0, 0, 0, 0.0, True, True)
    stub_bad = copy.deepcopy(stub); stub_bad["reverb_sweep"]["rest_fp"] = 6
    sg_bad = _evaluate_safety_gates_s3(stub_bad, stub, stub, 0, 0, 0, 0, 0.0, True, True)
    chk("gates_34_of_34_and_sweep_le_5", sg["n_hard_total"] == 34 and sg["hard_pass"] and ("g05_sweep_le_5" in sg_bad["failed_hard"]), f"pass={sg['n_hard_pass']}/{sg['n_hard_total']}")

    # 17. T1.1 freeze_arrays_inplace + p0b NPZ allow_pickle=False
    arr_d = {"a": np.zeros(4), "b": [np.ones(2)]}
    nf = _freeze_arrays_inplace(arr_d)
    ro = False
    try:
        arr_d["a"][0] = 1.0  # type: ignore[index]
    except ValueError:
        ro = True
    with np.load(tr_tt["p0b_oracle_npz"], allow_pickle=False) as z:
        mr_k = [k for k in z.files if k.endswith("__mr_sk")]
        nf_mr = sum(int(np.sum(~np.isfinite(z[k]))) for k in mr_k)
    chk("t11_freeze_and_p0b_npz", ro and nf == 2 and len(mr_k) == 12 and nf_mr == 0, f"nf={nf}, mr={len(mr_k)}")

    # 18. Shared-tracker copy.deepcopy(dg) invariance across 3 arms on synthetic wav + T1.1/T1.5 ON == OFF
    cl_par = {k: par[k] for k in par if k not in ("g04_s3", "g05_s1", "g05_s2")}
    cals = par["g03_s2"].build_calibrations(cl_par)
    bank48 = cals["bank48"]
    cal48 = par["g04_s3"].calibrate_g04s3_zero_shot(par["g04_s2"].calibrate_g04s2_zero_shot(bank48, cals["cal48"], parents=cl_par))
    wav = par["g05_s1"]._make_synth_env(48000, 1.2, [(48, 0.1, 0.8, -0.4, 0.25, 0.008, 0.08), (60, 0.35, 1.0, +0.3, 0.22, 0.015, 0.08)], par["b1"])
    fe = par["s1b"].extract_bloch6_temporal_front_end(bank48, wav, hop_s=0.020)
    fe10 = par["s3b"].extract_10ms_stereo_front_end(bank48, wav, par["b1"]._bloch6_from_z, int(par["b1"].N_B), hop_s=0.010)
    _freeze_arrays_inplace(fe); _freeze_arrays_inplace(fe10)
    c0 = obs_s3.G05S3Config()
    ev0, _, dg0 = obs_s3.run_g05s3_track(wav, bank48, cal48, s2_c, s3b_w, g4_c, s3_w, s1_w, s2g_w, c0, parents=par, fe_in=fe, fe10_in=fe10)
    f0 = obs_s3.apply_post_d15_hinge_g05s3(ev0, copy.deepcopy(dg0), par)
    f1 = obs_s3.apply_post_d15_hinge_g05s3(ev0, copy.deepcopy(dg0), par)
    chk("shared_tracker_deepcopy_sw_ok", f0 == f1 and dg0["tracker"]["_post_d15_pending"] is True, f"n={len(f0)}")

    # 19. No _post_d15_* keys survive worker whitelisting & g05_s2b anchor readable
    s2b_r = load_json_strict(tr_tt["g05_s2b_results"])
    anc = s2b_r["arms"]["s2b_a1a_a2b_postd15"]["g05_tb_slices"]["all_12"]
    chk("s2b_anchor_readable", round(float(anc["m50_snd"]), 4) == 0.2196 and round(float(anc["track_f1_snd"]), 4) == 0.1729, f"m50={anc['m50_snd']}, tf1={anc['track_f1_snd']}")

    # 20. g01.apply_stereo_reverb returns (wet, info) tuple cleanly on synthetic wav
    g01_ta = _load_mod_sha_verified("build_g01_ta_st", b_g01_p, PINNED_EXTRA_SHAS["build_g01_tier_a"])
    w_o, w_i = g01_ta.apply_stereo_reverb(wav, 1.3, -14.0, len(wav), seed=20260599)
    chk("g01_apply_stereo_reverb_tuple", isinstance(w_o, np.ndarray) and w_o.shape == wav.shape and isinstance(w_i, dict), f"shape={w_o.shape}")

    # 21. _compute_aggregates on real s2b_a1a_a2b_postd15 arm (incl. g02_tb track_f1 schema)
    ref_full = s2b_r["arms"]["s2b_a1a_a2b_postd15"]
    agg_ref = _compute_aggregates(ref_full, True)
    agg_ok = (
        agg_ref["macro5_M50"] == 0.34678 and agg_ref["w42_M50"] == 0.316533
        and agg_ref["macro5_TF1"] == 0.26526 and agg_ref["w42_TF1"] == 0.249786
        and agg_ref["ta9_off50_excl_m4_diag"] == 0.6963
    )
    chk("compute_aggregates_real_s2b", agg_ok, f"w42M={agg_ref['w42_M50']}, w42T={agg_ref['w42_TF1']}")

    # 22. _check_parity_vs_s2b with annotated g05_tb_per_item + partial hf_all + DIAG_ONLY_ARMS (6)
    s2b_ev_r = load_json_strict(tr_tt["g05_s2b_events"])
    fake_raw = {k: {"events": {"s3_0_s2_parity": v["s2b_a1a_a2b_postd15"]}} for k, v in s2b_ev_r.items() if k.startswith(("G05_TB::", "G05_TA::"))}
    fake_arm = copy.deepcopy(ref_full)
    for row in fake_arm["g05_tb_per_item"]:
        row["k_bic"] = int(row["k_hat"]); row["d_eff"] = 12.0; row["forced_k_ari_snd"] = 0.5
    fake_arm["s3_diag"] = {
        "counts_g05": {"n_a2_hinge_fire": int(ref_full["s2_diag"]["counts_g05"]["n_a2_hinge_fire"])},
        "counts_all_items": {"n_a2_hinge_fire": int(ref_full["s2_diag"]["counts_all_items"]["n_a2_hinge_fire"])},
    }
    p_full = _check_parity_vs_s2b(fake_raw, fake_arm, s2b_r, s2b_ev_r, True, True)
    fake_arm_part = copy.deepcopy(fake_arm)
    fake_arm_part["s3_diag"]["counts_all_items"]["n_a2_hinge_fire"] = int(ref_full["s2_diag"]["counts_g05"]["n_a2_hinge_fire"])
    p_part = _check_parity_vs_s2b(fake_raw, fake_arm_part, s2b_r, s2b_ev_r, False, False)
    fake_arm_bad = copy.deepcopy(fake_arm)
    fake_arm_bad["g05_tb_per_item"][0]["k_hat"] = int(fake_arm_bad["g05_tb_per_item"][0]["k_hat"]) + 99
    p_bad = _check_parity_vs_s2b(fake_raw, fake_arm_bad, s2b_r, s2b_ev_r, True, True)
    par_ok = p_full["ok"] and p_full["n_subdicts_equal"] == 8 and p_part["ok"] and (not p_bad["ok"]) and len(DIAG_ONLY_ARMS) == 6
    chk("parity_annotated_and_diag_only_6", par_ok, f"full={p_full['n_subdicts_equal']}/8, part={p_part['ok']}, bad={p_bad['ok']}, diag={len(DIAG_ONLY_ARMS)}")

    n_pass = sum(1 for _, _, ok, _ in results if ok)
    print(f"EVAL_G05_S3 SELFTEST: {n_pass}/{len(results)} PASS in {time.perf_counter()-t0:.2f}s", flush=True)
    return 0 if (n_pass == len(results) and len(results) >= 18) else 1


def main() -> int:
    assert __debug__, "Must NOT run with -O!"
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    self_p = Path(__file__).resolve()
    study_dir = self_p.parent
    br = self_p.parents[2]
    root = br.parents[1]

    ap = argparse.ArgumentParser(description="G05-S3 dev evaluator (0 blind_v5 queries).")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--phase", choices=("a", "b", "all"), default="all")
    ap.add_argument("--out-dir", type=Path, default=study_dir / "dev_run_s3a")
    ap.add_argument("--run-tag", type=str, default="s3a")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--arms", type=str, default=",".join(DEFAULT_S3A_ARMS))
    ap.add_argument("--addendum-path", type=Path, default=None, help="Optional G05_S3B_ADDENDUM.md path (+1 PRE==POST SHA).")
    ap.add_argument("--no-shield", action="store_true")
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--no-proxy-cache", action="store_true")
    ap.add_argument("--worker-timeout-s", type=float, default=14400.0)
    args = ap.parse_args()

    if args.selftest:
        return run_selftest(br, self_p)

    run_tag = _validate_run_tag(args.run_tag)
    out_res = _validate_study_subpath(args.out_dir, study_dir, "--out-dir")
    add_res: Optional[Path] = None
    if args.addendum_path is not None:
        add_res = _validate_study_subpath(args.addendum_path, study_dir, "--addendum-path")
        assert add_res.is_file(), f"--addendum-path does not exist: {add_res}"
        assert add_res.suffix.lower() == ".md", f"--addendum-path must be .md, got {add_res.name}"
        assert add_res != (study_dir / "G05_S3_PROTOCOL.md").resolve(), "--addendum-path cannot alias G05_S3_PROTOCOL.md"
        assert out_res not in add_res.parents and add_res != out_res, "--addendum-path must lie outside --out-dir"
    arm_ids = [x.strip() for x in args.arms.split(",") if x.strip()]
    for a in arm_ids:
        if a not in ARM_SPECS:
            raise ValueError(f"Unknown arm {a!r}")
    assert len(arm_ids) >= 1 and len(set(arm_ids)) == len(arm_ids)
    include_shield = not args.no_shield
    include_sweep = not args.no_sweep
    use_proxy_cache = not args.no_proxy_cache

    ev_g05_p = br / "benchmarks/G05/eval_g05_dev.py"
    s3_obs_p = study_dir / "g05_s3_observer.py"
    assert _sha256_file_inline(br / "studies/G05_S2_bloom_offset/g05_s2_observer.py") == PINNED_EXTRA_SHAS["g05_s2_observer"]
    assert _sha256_file_inline(br / "benchmarks/G05/build_g05_tier_a.py") == BUILD_G05_TA_SHA
    assert _sha256_file_inline(br / "benchmarks/G01/build_g01_tier_a.py") == PINNED_EXTRA_SHAS["build_g01_tier_a"]
    ev_g05 = _load_mod_sha_verified("eval_g05_dev_s3m", ev_g05_p, PINNED_EXTRA_SHAS["eval_g05_dev"])
    ev_g05.install_audit_guard("G05_S3_MAIN", allow_public_receipts=True)
    _install_extra_g01_blind_hook("G05_S3_MAIN")

    t_all = time.perf_counter()
    c_free_pre = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)
    assert c_free_pre >= 10.0, f"C: free {c_free_pre} GB < 10.0 GB"

    tracked = _build_all_tracked_paths(br, ev_g05, self_p, s3_obs_p, include_sweep, include_shield, add_res)
    sha_pre = {k: ev_g05.sha256_file(p) for k, p in tracked.items()}
    all_exp = {**ev_g05.EXPECTED_SHAS, **PINNED_EXTRA_SHAS}
    if include_shield:
        all_exp.update(PINNED_SHIELD_SHAS)
    for k, exp in all_exp.items():
        assert sha_pre[k] == exp, f"PRE SHA mismatch on {k}: {sha_pre[k]} != {exp}"
    _assert_seal_unopened(tracked["g05_seal_a"])
    _assert_seal_unopened(tracked["g05_seal_b"])
    s3_obs_sha = sha_pre["g05_s3_observer"]

    obs_s3 = _load_mod_sha_verified("g05_s3_obs_s3m", s3_obs_p, s3_obs_sha)
    par = obs_s3.load_parents(verify_sha=True, branch_dir=br)
    s3b_win, g4_core, s2_skirt, s3_s2win, s1_win, s2g_win = obs_s3.make_g05_s2_winner_cfgs(par)
    for aid in arm_ids:
        obs_s3.validate_septuple_caller_guard(s3b_win, g4_core, s2_skirt, s3_s2win, s1_win, s2g_win, obs_s3.G05S3Config(**ARM_SPECS[aid]), par)

    t_cal = time.perf_counter()
    s3_par = {k: par[k] for k in par if k not in ("g04_s3", "g05_s1", "g05_s2")}
    cals_g3 = par["g03_s2"].build_calibrations(s3_par)
    bank48 = cals_g3["bank48"]; bank441 = cals_g3["bank441"]
    cal48_g4 = par["g04_s3"].calibrate_g04s3_zero_shot(par["g04_s2"].calibrate_g04s2_zero_shot(bank48, cals_g3["cal48"], parents=s3_par))
    cal441_g4 = par["g04_s3"].calibrate_g04s3_zero_shot(par["g04_s2"].calibrate_g04s2_zero_shot(bank441, cals_g3["cal441"], parents=s3_par))
    cal_pack = {"cal48_g4": cal48_g4, "cal441_g4": cal441_g4}
    print(f"[eval_g05_s3] Calibrations built in {time.perf_counter()-t_cal:.2f}s (0 real audio)", flush=True)

    p0b_res = load_json_strict(tracked["p0b_results"])
    ora_tb_sk = p0b_res["oracles"]["F3_SKIRT"]["tier_b_per_item"]
    s1b_res = load_json_strict(tracked["g05_s1b_results"])
    s2b_res = load_json_strict(tracked["g05_s2b_results"])
    s2b_evs = load_json_strict(tracked["g05_s2b_events"])

    ev_g04 = _load_mod("eval_g04_dev_s3m", br / "benchmarks/G04/eval_g04_dev.py")
    mods = {
        "ev_g04": ev_g04,
        "ev_g03": _load_mod("eval_g03_dev_s3m", br / "benchmarks/G03/eval_g03_dev.py"),
        "ev_g02_s3b": _load_mod("eval_g02_s3b_s3m", br / "studies/G02_S3_dense_representation/eval_g02_s3b.py"),
        "ev_g02": _load_mod("eval_g02_dev_s3m", br / "benchmarks/G02/eval_g02_dev.py"),
        "ev_s2": _load_mod("eval_g02_s2_s3m", br / "studies/G02_S2_track_clustering/eval_g02_s2.py"),
        "helpers": _load_mod("g01_adapter_s3m", br / "benchmarks/G01/g01_s04_adapter.py"),
        "g03_s2": par["g03_s2"], "b1_m": par["b1"], "s3b_m": par["s3b"],
    }
    cls_map: Dict[Tuple[str, int], str] = {}
    if include_shield:
        audit = load_json_strict(tracked["dev_patch_pitch_audit"])
        cls_map = {(r["slug"], int(r["track_id"])): str(r["classification"]) for r in audit["tracks"]}

    items, meta_store, mpaths = ev_g05._build_catalog_g05(br, root, mods["helpers"], ev_g04, include_shield, include_sweep)
    for k, mp_p in mpaths.items():
        tracked[k] = mp_p
        if k not in sha_pre:
            sha_pre[k] = ev_g05.sha256_file(mp_p)

    exp_n_sha = 60 + (1 if include_sweep else 0) + (3 if include_shield else 0) + (1 if add_res is not None else 0)
    assert len(tracked) == exp_n_sha, f"Expected exact {exp_n_sha} tracked SHAs, got {len(tracked)}"
    if include_shield and include_sweep:
        assert len(items) == 365, f"Expected 365 items, got {len(items)}"

    out_res.mkdir(parents=True, exist_ok=True)
    phase_a_out: Optional[Dict[str, Any]] = None
    phase_a_sha: Optional[str] = None
    if args.phase in ("a", "all"):
        print("[eval_g05_s3] Running Phase A open-loop representation probe...", flush=True)
        phase_a_out = run_phase_a(br, obs_s3, par, ev_g05, s2b_evs, meta_store, items, bank48, cal48_g4, bank441, cal441_g4)
        nf_a = int(ev_g04._check_nonfinite(phase_a_out))
        assert nf_a == 0, f"Non-finite in Phase A: {nf_a}"
        pa_p = out_res / f"g05_{run_tag}_phase_a.json"
        phase_a_sha = ev_g05.write_json_lf(pa_p, phase_a_out)
        print(f"[SAVED] {pa_p} ({pa_p.stat().st_size} B, sha={phase_a_sha}, wall={phase_a_out['wall_s']}s)", flush=True)
        print(f"  [Phase A] M8_06 counts={phase_a_out['m8_06_counts']} ctrl39_direct=({phase_a_out['ctrl_39_direct_k']['n_b1']}/{phase_a_out['ctrl_39_direct_k']['n_b2']}) ctrl39_pm12=({phase_a_out['ctrl_39_k_eq_p_minus_12']['n_b1']}/{phase_a_out['ctrl_39_k_eq_p_minus_12']['n_b2']}) kp_med={phase_a_out['kim_powers_median']}", flush=True)
        if args.phase == "a":
            sha_post = {k: ev_g05.sha256_file(p) for k, p in tracked.items()}
            assert sha_pre == sha_post
            _assert_seal_unopened(tracked["g05_seal_a"]); _assert_seal_unopened(tracked["g05_seal_b"])
            return 0

    mr2_tb_sk: Dict[str, Dict[str, Any]] = {}
    with np.load(tracked["p0b_oracle_npz"], allow_pickle=False) as z:
        for k in sorted(m for m in meta_store if m.startswith("G05_TB::")):
            aid = str(meta_store[k]["am"]["arrangement_id"])
            arr = z[f"{k}__mr_sk"]
            assert int(np.sum(~np.isfinite(arr))) == 0
            mr2_tb_sk[aid] = ev_g05._score_oracle_matrix_g05(arr, meta_store[k]["clusters"], meta_store[k]["gt"], mods["ev_g02"].auroc_and_prauc, binary_only=True)

    items_sched = sorted(items, key=lambda d: (-int(bool(d["is_long"])), -float(d["dur_s"]), d["key"]))
    items_ks = sorted(items, key=lambda d: d["key"])
    nw = max(1, min(int(args.workers), len(items_sched)))
    print(f"[eval_g05_s3] Phase B tag={run_tag} items={len(items)} workers={nw} arms={len(arm_ids)} shas={len(sha_pre)} C_free={c_free_pre}GB", flush=True)

    ctx = mp.get_context("spawn")
    wq = ctx.Queue()
    _worker_keys = ("audio_abs", "is_long", "key", "scale", "sr", "suite")
    for it in items_sched:
        wq.put({k: it[k] for k in _worker_keys})
    for _ in range(nw):
        wq.put(None)
    oq = ctx.Queue()
    procs = [ctx.Process(target=_worker_fn, args=(wid, str(ev_g05_p), str(s3_obs_p), s3_obs_sha, cal_pack, arm_ids, use_proxy_cache, wq, oq)) for wid in range(nw)]
    for p in procs:
        p.start()
    raw_res, inits, wt = ev_g05._collect_stream(procs, oq, args.worker_timeout_s)
    print(f"[eval_g05_s3] workers done in {time.perf_counter()-t_all:.2f}s (init max={max(inits):.1f}s, worker min/max={min(wt.values()):.1f}/{max(wt.values()):.1f}s)", flush=True)

    f1_max_inv = max((float(v["f1_inv_delta"]) for v in raw_res.values()), default=0.0)
    e2g = par["g03_s2"].events_to_grid100
    ev_s2 = mods["ev_s2"]

    arms_out: Dict[str, Any] = {}
    dur_stats: Dict[str, Tuple[int, int, int, int]] = {}
    for aid in arm_ids:
        ar = ev_g05._score_arm_g05(aid, raw_res, items_ks, meta_store, ora_tb_sk, mr2_tb_sk, cls_map, mods)
        sums_g05 = {k: 0 for k in S3_INT_DIAG_KEYS}; sums_all = {k: 0 for k in S3_INT_DIAG_KEYS}; sums_tb = {k: 0 for k in ("n_bloom_raw_triggers", "n_bloom_applied_reroot", "n_h2plus_admit", "n_h2plus_unmask")}
        um_g05 = um_all = phits = pmiss = 0
        wide_all: List[Dict[str, Any]] = []
        causality = ""
        shared_from: Optional[str] = None
        for it in items_ks:
            key = it["key"]; suite = str(it["suite"]); is_g05 = suite.startswith("G05_")
            dg = raw_res[key]["diag"].get(aid, {})
            tr = dg.get("tracker", {}); pr = dg.get("proxy", {})
            causality = dg.get("causality", causality)
            if shared_from is None and dg.get("shared_tracker_from") is not None:
                shared_from = str(dg.get("shared_tracker_from"))
            if dg.get("shared_tracker_from") is None:
                phits += int(pr.get("n_proxy_cache_hits", 0)); pmiss += int(pr.get("n_proxy_cache_misses", 0))
            um_v = int(pr.get("n_h2plus_unmask", 0))
            um_all += um_v
            if is_g05:
                um_g05 += um_v
            for k in S3_INT_DIAG_KEYS:
                v = int(tr.get(k, 0)); sums_all[k] += v
                if is_g05:
                    sums_g05[k] += v
            if suite == "G05_TB":
                for k in ("n_bloom_raw_triggers", "n_bloom_applied_reroot", "n_h2plus_admit"):
                    sums_tb[k] += int(tr.get(k, 0))
                sums_tb["n_h2plus_unmask"] += um_v
            for wr in dg.get("a3_wide_records", []):
                wide_all.append({"key": key, "suite": suite, **wr})
        wide_all.sort(key=lambda d: (-float(d["ild_diff"]), str(d["key"]), int(d["pitch_midi"]), float(d["t_off_prev"])))
        ar["s3_diag"] = {
            "causality": causality, "diag_only": aid in DIAG_ONLY_ARMS,
            "proxy_hits_unique_tracker_all": phits, "proxy_misses_unique_tracker_all": pmiss,
            "counts_g05": {**sums_g05, "n_h2plus_unmask": um_g05},
            "counts_all_items": {**sums_all, "n_h2plus_unmask": um_all},
            "counts_g05_tb": sums_tb,
            "a3_wide_shared_from": shared_from,
            "a3_wide_records_all": wide_all,
            "a3_wide_n_all": len(wide_all),
            "a3_wide_n_g05": sum(1 for d in wide_all if str(d["suite"]).startswith("G05_")),
        }

        # Annotate k_bic + forced_k = K_gt ARI on G05 TB & TA
        fk_tb: Dict[str, float] = {}
        for row in ar["g05_tb_per_item"]:
            k = f"G05_TB::{row['arrangement_id']}"
            cd = raw_res[k]["clust_diag"].get(aid, {})
            row["k_bic"] = int(cd.get("k_bic", row["k_hat"]))
            row["d_eff"] = float(cd.get("d_eff", 0.0))
            kgt = int(row["k_gt"])
            if kgt == 1:
                fk_ari = 1.0
            else:
                efk = raw_res[k]["forced_k_events"].get(aid, {}).get(str(kgt))
                if efk is not None:
                    gt_snd = ev_g05._notes_variant_g05(meta_store[k]["gt"], "snd")
                    fk_ari = float(ev_s2.score_track_detailed(gt_snd, efk, tol_s=0.060)["ari"])
                else:
                    fk_ari = float(row["ari_snd"])
            row["forced_k_ari_snd"] = round(fk_ari, 4)
            fk_tb[str(row["arrangement_id"])] = fk_ari
        ar["forced_k_ari_g05_tb"] = {
            "all_12": round(float(np.mean(list(fk_tb.values()))), 4) if fk_tb else None,
            "excl_g5d_07": round(float(np.mean([v for k, v in fk_tb.items() if k != "g5d_07"])), 4) if fk_tb else None,
        }
        for row in ar["g05_ta_all_rows"]:
            k = f"G05_TA::{row['excerpt_id']}"
            cd = raw_res[k]["clust_diag"].get(aid, {})
            row["k_bic"] = int(cd.get("k_bic", row["k_hat"]))
            kgt = int(row["k_gt"])
            if kgt >= 2:
                efk = raw_res[k]["forced_k_events"].get(aid, {}).get(str(kgt))
                row["forced_k_ari"] = round(float(ev_s2.score_track_detailed(meta_store[k]["gt"], efk, tol_s=0.060)["ari"]), 4) if efk is not None else None
            else:
                row["forced_k_ari"] = 1.0

        ar["watched_controls"] = {r["excerpt_id"]: r for r in ar["g05_ta_all_rows"] if r["excerpt_id"].startswith(WATCHED_TA_PREFIXES)}
        ar["shield_rest_by_suite"] = _compute_shield_rest_by_suite(aid, raw_res, items_ks, meta_store, ev_g04, e2g) if include_shield else {}
        ar["aggregates"] = _compute_aggregates(ar, include_shield)

        ov_all = np_all = sh40_all = 0
        for it in items_ks:
            ov, npd, sh40 = ev_g04._same_pitch_overlaps_and_dur(raw_res[it["key"]]["events"].get(aid, []))
            ov_all += ov; np_all += npd; sh40_all += sh40
        ar["same_pitch_overlaps_all_items"] = ov_all
        ar["nonpos_dur_all_items"] = np_all
        ar["short_lt_40ms_all_items"] = sh40_all
        arm_nf = int(ev_g04._check_nonfinite(ar))
        dur_stats[aid] = (ov_all, np_all, sh40_all, arm_nf)
        arms_out[aid] = ar

    b3_ref = s1b_res["arms"]["s1_0_b3_parity"]
    s30_ref = arms_out.get("s3_0_s2_parity", s2b_res["arms"]["s2b_a1a_a2b_postd15"])
    s30_khat_tb = {r["arrangement_id"]: int(r["k_hat"]) for r in s30_ref["g05_tb_per_item"]}
    for aid in arm_ids:
        ov_all, np_all, sh40_all, arm_nf = dur_stats[aid]
        arms_out[aid]["safety_gates"] = _evaluate_safety_gates_s3(arms_out[aid], b3_ref, s30_ref, ov_all, np_all, sh40_all, arm_nf, f1_max_inv, include_shield, include_sweep)
        # Export M50 pred_track x gt_track contingency tables for all 12 G05 TB (s3_0) or every item whose k_hat changed (other arms)
        ctg: Dict[str, Any] = {}
        for row in arms_out[aid]["g05_tb_per_item"]:
            arr_id = str(row["arrangement_id"])
            if aid == "s3_0_s2_parity" or int(row["k_hat"]) != s30_khat_tb.get(arr_id):
                k = f"G05_TB::{arr_id}"
                gt_snd = ev_g05._notes_variant_g05(meta_store[k]["gt"], "snd")
                ctg[arr_id] = _m50_contingency(gt_snd, raw_res[k]["events"][aid], 0.050)
        arms_out[aid]["m50_contingency_tables"] = ctg

    parity = _check_parity_vs_s2b(raw_res, arms_out["s3_0_s2_parity"], s2b_res, s2b_evs, include_shield, include_sweep) if "s3_0_s2_parity" in arms_out else {}

    # Rule 3 exact decoupling check for all S3-A-only arms (no S3-B flag)
    decoupling: Dict[str, Any] = {}
    if "s3_0_s2_parity" in arms_out:
        r0 = arms_out["s3_0_s2_parity"]
        for aid in arm_ids:
            sp = ARM_SPECS[aid]
            if aid == "s3_0_s2_parity" or sp["bloom_mode"] != "none" or sp["use_h2plus_oct"]:
                continue
            ra = arms_out[aid]
            diffs = []
            for mk in ("m50_snd", "off50_snd", "off100_snd", "fr100_snd", "total_pred"):
                if ra["g05_tb_slices"]["all_12"][mk] != r0["g05_tb_slices"]["all_12"][mk]:
                    diffs.append(mk)
            if ra["g05_ta_macro_9"] != r0["g05_ta_macro_9"]:
                diffs.append("ta9_m50")
            if ra["aggregates"]["ta9_off50_excl_m4_diag"] != r0["aggregates"]["ta9_off50_excl_m4_diag"]:
                diffs.append("ta9_off50")
            if include_sweep and ra["reverb_sweep"] != r0["reverb_sweep"]:
                diffs.append("sweep")
            ev_diff = 0
            for k in sorted(raw_res):
                if not k.startswith(("G05_TB::", "G05_TA::")):
                    continue
                t0 = sorted((int(e["pitch_midi"]), float(e["onset_s"]), float(e["offset_s"])) for e in raw_res[k]["events"]["s3_0_s2_parity"])
                ta = sorted((int(e["pitch_midi"]), float(e["onset_s"]), float(e["offset_s"])) for e in raw_res[k]["events"][aid])
                if t0 != ta:
                    ev_diff += 1
            decoupling[aid] = {"ok": (diffs == [] and ev_diff == 0), "metric_diffs": diffs, "event_triple_diffs_77": ev_diff}

    # Paired stats on G05 TB (n=12) + Holm-Bonferroni within S3-A and S3-B
    paired: Dict[str, Any] = {}
    g5_aids = sorted(meta_store[k]["am"]["arrangement_id"] for k in meta_store if k.startswith("G05_TB::"))
    if "s3_0_s2_parity" in arms_out:
        m0 = {r["arrangement_id"]: r for r in arms_out["s3_0_s2_parity"]["g05_tb_per_item"]}
        for a in arm_ids:
            if a == "s3_0_s2_parity":
                continue
            ma = {r["arrangement_id"]: r for r in arms_out[a]["g05_tb_per_item"]}
            for mk in ("m50_snd", "off50_snd", "fr100_snd", "track_f1_snd", "ari_snd"):
                paired[f"{a}_vs_s3_0__{mk}"] = ev_g05._paired_stats_g05([ma[x][mk] for x in g5_aids], [m0[x][mk] for x in g5_aids])
        # Holm-Bonferroni on primary metrics
        for fam_name, fam_arms, mk in (("s3a", [a for a in arm_ids if a in S3A_CLUSTER_ARMS], "track_f1_snd"), ("s3b", [a for a in arm_ids if a in S3B_REP_ARMS], "m50_snd")):
            if not fam_arms:
                continue
            pt_raw = [paired[f"{a}_vs_s3_0__{mk}"].get("paired_t", {}).get("p1_gt") for a in fam_arms]
            pw_raw = [paired[f"{a}_vs_s3_0__{mk}"].get("wilcoxon", {}).get("p1_gt") for a in fam_arms]
            paired[f"holm_{fam_name}_{mk}"] = {
                "arms": fam_arms,
                "paired_t_p1_holm": _holm_bonferroni(pt_raw),
                "wilcoxon_p1_holm": _holm_bonferroni(pw_raw),
            }

    # S3-A x S3-B interaction (Rule 4 / D-E080-4) for any 2x2 combo present in arms_out
    interactions: Dict[str, Any] = {}
    if "s3_0_s2_parity" in arms_out:
        spec_to_aid = {tuple(sorted(ARM_SPECS[a].items())): a for a in arm_ids}
        r0 = arms_out["s3_0_s2_parity"]
        for ab in arm_ids:
            sp = ARM_SPECS[ab]
            has_a = (sp["f1_base"] != "D15") or any(sp[k] for k in ("use_ild_adm", "use_conf_sp", "use_deff_base", "use_aniso_ild", "use_snap_mask"))
            has_b = (sp["bloom_mode"] != "none") or sp["use_h2plus_oct"]
            if not (has_a and has_b):
                continue
            sp_a = {**sp, "bloom_mode": "none", "use_h2plus_oct": False}
            sp_b = {**sp, "f1_base": "D15", "use_ild_adm": False, "use_conf_sp": False, "use_deff_base": False, "use_aniso_ild": False, "use_snap_mask": False}
            aa = spec_to_aid.get(tuple(sorted(sp_a.items())))
            bb = spec_to_aid.get(tuple(sorted(sp_b.items())))
            if aa and bb:
                ra_arm = arms_out[aa]; rb_arm = arms_out[bb]; rab_arm = arms_out[ab]
                t0_v = float(r0["g05_tb_slices"]["all_12"]["track_f1_snd"])
                ta_v = float(ra_arm["g05_tb_slices"]["all_12"]["track_f1_snd"])
                tb_v = float(rb_arm["g05_tb_slices"]["all_12"]["track_f1_snd"])
                tab_v = float(rab_arm["g05_tb_slices"]["all_12"]["track_f1_snd"])
                w0_v = r0["aggregates"].get("w42_TF1")
                wa_v = ra_arm["aggregates"].get("w42_TF1")
                wb_v = rb_arm["aggregates"].get("w42_TF1")
                wab_v = rab_arm["aggregates"].get("w42_TF1")
                inter_tb = round((tab_v - t0_v) - ((ta_v - t0_v) + (tb_v - t0_v)), 6)
                inter_w42 = (
                    round((float(wab_v) - float(w0_v)) - ((float(wa_v) - float(w0_v)) + (float(wb_v) - float(w0_v))), 6)
                    if all(v is not None for v in (w0_v, wa_v, wb_v, wab_v))
                    else None
                )
                def _vec5(arm_d: Dict[str, Any]) -> Optional[Tuple[float, ...]]:
                    ag_d = arm_d["aggregates"]
                    if ag_d.get("w42_TF1") is None or ag_d.get("w42_M50") is None:
                        return None
                    m86_r = arm_d["watched_controls"].get("M8_06_ctrl_dry_fm_harm_bloom_no_oct")
                    if m86_r is None:
                        return None
                    sl_d = arm_d["g05_tb_slices"]["all_12"]
                    return (
                        float(sl_d["track_f1_snd"]), float(ag_d["w42_TF1"]),
                        float(sl_d["m50_snd"]), float(ag_d["w42_M50"]), float(m86_r["m50"]),
                    )
                va5, vb5, vab5 = _vec5(ra_arm), _vec5(rb_arm), _vec5(rab_arm)
                if va5 is not None and vb5 is not None and vab5 is not None:
                    p_noninf = all(c >= a - 1e-12 and c >= b - 1e-12 for a, b, c in zip(va5, vb5, vab5))
                    p_strict_same = any(c > a + 1e-12 and c > b + 1e-12 for a, b, c in zip(va5, vb5, vab5))
                    p_strict_each = any(c > a + 1e-12 for a, c in zip(va5, vab5)) and any(c > b + 1e-12 for b, c in zip(vb5, vab5))
                    p_ok: Optional[bool] = (p_noninf and p_strict_same)
                    p_dom: Optional[bool] = (p_noninf and p_strict_each)
                else:
                    p_noninf = p_strict_same = p_strict_each = p_ok = p_dom = None
                interactions[f"{ab}__{aa}_x_{bb}"] = {
                    "tf1_snd_interaction": inter_tb,
                    "w42_tf1_interaction": inter_w42,
                    "m50_eq_b": rab_arm["g05_tb_slices"]["all_12"]["m50_snd"] == rb_arm["g05_tb_slices"]["all_12"]["m50_snd"],
                    "tf1_ge_max": tab_v >= max(t0_v, ta_v, tb_v) - 1e-12,
                    "tf1_gt_max": tab_v > max(t0_v, ta_v, tb_v) + 1e-12,
                    "interaction_ge_m0p0050": inter_tb >= -0.0050 - 1e-12,
                    "pareto_5m_noninferior_a_b": p_noninf,
                    "pareto_5m_strict_gt_same_metric": p_strict_same,
                    "pareto_5m_strict_gt_each_any": p_strict_each,
                    "pareto_5m_ok": p_ok,
                    "pareto_5m_dominates_both": p_dom,
                }

    sha_post = {k: ev_g05.sha256_file(p) for k, p in tracked.items()}
    assert sha_pre == sha_post, f"PRE != POST SHA mismatch: {[k for k in sha_pre if sha_pre[k] != sha_post[k]]}"
    _assert_seal_unopened(tracked["g05_seal_a"]); _assert_seal_unopened(tracked["g05_seal_b"])
    c_free_post = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)

    payload: Dict[str, Any] = {
        "schema": "g05_s3_eval_results_v1",
        "run_tag": run_tag,
        "phase": args.phase,
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": round(time.perf_counter() - t_all, 2),
        "workers": nw,
        "worker_times_s": {str(k): v for k, v in sorted(wt.items())},
        "arms_run": list(arm_ids),
        "arm_specs": {a: ARM_SPECS[a] for a in arm_ids},
        "include_shield": include_shield, "include_sweep": include_sweep,
        "t11_fe_readonly": True, "t15_proxy_cache_enabled": use_proxy_cache,
        "addendum_path": add_res.relative_to(br).as_posix() if add_res is not None else None,
        "phase_a_sha": phase_a_sha,
        "phase_a_summary": {k: phase_a_out[k] for k in ("m8_06_counts", "invariance_max_delta_m8_06_pr40", "kim_powers_median", "c4_cand_s1_14_vs_24")} if phase_a_out else None,
        "n_items": len(items),
        "blind_v5_queries_opened": 0, "retired_blind_queries": 0,
        "enrollment_files_touched": 0, "bank_files_touched": 0,
        "c_free_gb_pre": c_free_pre, "c_free_gb_post": c_free_post,
        "sha_pre_eq_post": True, "n_shas_verified": len(sha_post), "shas_verified": sha_post,
        "f1_max_inv_delta": f1_max_inv,
        "s3_0_parity_vs_s2b": parity,
        "s3a_decoupling_check": decoupling,
        "interactions": interactions,
        "paired_stats": paired,
        "arms": arms_out,
    }
    nf = int(ev_g04._check_nonfinite(payload))
    payload["nonfinite_count"] = nf
    assert nf == 0, f"Found {nf} non-finite values!"

    res_p = out_res / f"g05_{run_tag}_results.json"
    ev_p = out_res / f"g05_{run_tag}_events.json"
    res_sha = ev_g05.write_json_lf(res_p, payload)
    ev_dump = {k: {a: raw_res[k]["events"][a] for a in arm_ids if a in raw_res[k]["events"]} for k in sorted(raw_res) if k.startswith(("G05_TB::", "G05_TA::"))}
    ev_sha = ev_g05.write_json_lf(ev_p, ev_dump)
    print(f"\n[SAVED] {res_p} ({res_p.stat().st_size} B, sha={res_sha})", flush=True)
    print(f"[SAVED] {ev_p} ({ev_p.stat().st_size} B, sha={ev_sha})", flush=True)
    if parity:
        print(f"[PARITY s3_0 vs s2b_a1a_a2b_postd15] ok={parity['ok']} keys={parity['n_keys_checked']} ev_diffs={parity['n_event_diffs']} sub={parity['n_subdicts_equal']}/{parity['n_subdicts_checked']} hf={parity['n_a2_hinge_fire_g05']}/{parity['n_a2_hinge_fire_all']}", flush=True)
    for a in arm_ids:
        ar = arms_out[a]; s = ar["g05_tb_slices"]["all_12"]; ag = ar["aggregates"]; sg = ar["safety_gates"]
        m86 = ar["watched_controls"].get("M8_06_ctrl_dry_fm_harm_bloom_no_oct", {}).get("m50", -1)
        m89 = ar["watched_controls"].get("M8_09_ctrl_2trk_simul_oct_double", {}).get("k_hat", -1)
        print(f"  {a:18s} M50={s['m50_snd']:.4f} TF1={s['track_f1_snd']:.4f} w42T={ag.get('w42_TF1',0):.4f} ARI={ag['ari_snd_all_12']:.4f}({ag['ari_snd_excl_g5d_07']:.4f}) ek={s['exact_k']} TAek={ag['ta_exact_k']}/{ag['ta_exact_k_tot']} M86={m86} M89k={m89} safe={sg['n_hard_pass']}/{sg['n_hard_total']} fail={sg['failed_hard']}", flush=True)
    if parity and (not parity["ok"]):
        raise AssertionError(f"s3_0_s2_parity FAILED: {parity}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
