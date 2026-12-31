#!/usr/bin/env python3
"""`G05-S2` Surgical Bloom, `Off50` & `D1`/`D2` Evaluator (`R71-Branch-G`, `dev` ONLY, CPU-Only).

Implements byte-frozen `G05_S2_PROTOCOL.md v1.1` (`31dfd53d...`) and Director Entry 077
(`#653`, `PASS / CONDITIONAL GO`, `D-E077-1..D-E077-6`):
- Strictly `dev` ONLY (`0` `blind_v5` queries, `0` retired blind reads `G01..G04`, `0` bank reads).
- `--out-dir` restricted strictly inside `studies/G05_S2_bloom_offset/` rejecting forbidden tokens.
- `--run-tag` validated against `^[A-Za-z0-9_-]+$` AND rejecting `blind`/`private`/`seal`/`secret`/`vault`.
- Reuses `benchmarks/G05/eval_g05_dev.py` (`78290505...`) scoring, catalog, and full `FORBIDDEN_DEV`
  audit hook (plus explicit `g01/blind_` guard), installed strictly inside `main()` / `run_selftest()`
  / `_worker_fn()` (`allow_public_receipts=False` inside workers; `AST top_expr == []`).
- Verifies exact `PRE == POST` SHA-256 counts (`D-E078-3`): `54` (`include_shield=True, include_sweep=True`),
  `51` (`include_shield=False, include_sweep=True`), `50` (`include_shield=False, include_sweep=False`),
  or `53` (`include_shield=True, include_sweep=False`), pinning all `11/11` frozen observers and
  `dev_patch_pitch_audit.json` (when `include_shield=True`). Strict `parse_constant` JSON; `allow_pickle=False`.
- Fail-closed `tier_{a,b}_g05_blind_seal_receipt.json` checks (`default=-1`, `not isinstance(raw_qo, bool)`,
  `== 0`, `permanently_retired is False`, plus `retired_blind_splits_opened == 0` where present on `tier_a`).
- Tier 1 `dev`-only bit-identical `T1.1` (`fe`/`fe10` shared read-only `writeable=False`, per-song in memory)
  and `T1.5` (`pcache_by_sig` keyed by `(extra_mode, causal_dict, forward_async_nov, hybrid_top_k, max_poly)`,
  strictly per-song in memory, `del` after each song, never persisted to disk; `proxy_cache=None` default
  on observer entrypoints).
- Enforces `29/29` hard safety gates (`22/22` base vs frozen `B3` + `7/7` added `S2` gates:
  `short_lt_40ms_0`, `nonfinite_count_0`, `r0_scale_inv_g04`, and `4` shield `TB` non-regression gates
  vs `s2_0_s1_parity`), with fail-closed shield key assertions.
- Exports per-item `n_a2_hinge_fire` for `M7_06`, `g5d_08`, all `WATCHED_TA_PREFIXES`, and all `12` `G05 TB`
  mixes, plus full `s2_diag`, `s1_diag`, `watched_controls`, `M3_05` per-note offsets, and exact `8/8`
  sub-dict + `s1_diag` + `0/77` raw event parity of `s2_0_s1_parity` against `dev_run_s1b` `s1b_a1b_a2a_a3`.
- Keeps `DEFAULT_S2A_ARMS` strictly the `9` `G05-S2a` arms, and pre-registers all `39` `pre_d15` plus `32`
  `post_d15` `s2b_*` aliases (`80` total) selectable via `--arms` (`D-E077-4`, `D-E078-3`).
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf

RUN_TAG_RE = re.compile(r"^[A-Za-z0-9_-]+$")
FORBIDDEN_TAG_TOKENS: Tuple[str, ...] = ("blind", "private", "seal", "secret", "vault")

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
}
PINNED_SHIELD_SHAS: Dict[str, str] = {
    "dev_patch_pitch_audit": "af7eb8436358ada84fef40b8a750667e1b9245c10609e190c3f0d9ae605b0208",
}

DEFAULT_S2A_ARMS: Tuple[str, ...] = (
    "s2_0_s1_parity",
    "s2_a1a_b2_am_cd",
    "s2_a1b_anov_am_cd",
    "s2_a2a_hinge_strict",
    "s2_a2b_hinge_mod",
    "s2_a3a_d1_decoup",
    "s2_a3b_d2",
    "s2_a3c_d1d2_decoup",
    "s2_a1_a2a",
)


def _build_arm_specs() -> Dict[str, Dict[str, Any]]:
    """Build the `9` canonical `S2a` arms, `39` `s2b_*` pure-subset aliases, and `32` `s2b_*_postd15*` aliases (`80` total)."""
    # Tuple layout: (use_b2_am_cd, use_d1_res_fullmix, use_d2_s8_flank_rescue, use_a1b_anov_am_cd, use_a2_hinge_off, use_d1_decouple)
    specs: Dict[str, Dict[str, Any]] = {}
    canonical_s2a: Dict[Tuple[bool, bool, bool, bool, str, bool], str] = {
        (False, False, False, False, "none", False): "s2_0_s1_parity",
        (True, False, False, False, "none", False): "s2_a1a_b2_am_cd",
        (False, False, False, True, "none", False): "s2_a1b_anov_am_cd",
        (False, False, False, False, "strict", False): "s2_a2a_hinge_strict",
        (False, False, False, False, "mod", False): "s2_a2b_hinge_mod",
        (False, True, False, False, "none", True): "s2_a3a_d1_decoup",
        (False, False, True, False, "none", False): "s2_a3b_d2",
        (False, True, True, False, "none", True): "s2_a3c_d1d2_decoup",
        (True, False, False, True, "strict", False): "s2_a1_a2a",
    }

    def _entry(t: Tuple[bool, bool, bool, bool, str, bool]) -> Dict[str, Any]:
        return {
            "s3": {
                "use_b2_am_cd": t[0],
                "use_d1_res_fullmix": t[1],
                "use_d2_s8_flank_rescue": t[2],
            },
            "s2": {
                "use_a1b_anov_am_cd": t[3],
                "use_a2_hinge_off": t[4],
                "use_d1_decouple": t[5],
            },
        }

    # Add the 9 S2a arms first in exact protocol order
    for key_t, name in canonical_s2a.items():
        specs[name] = _entry(key_t)

    # Enumerate all remaining 39 valid pure-subset combinations of A1 x A2 x A3 (`D-E077-4`)
    a1_opts = (("", False, False), ("a1a", True, False), ("a1b", False, True), ("a1", True, True))
    a2_opts = (("", "none"), ("a2a", "strict"), ("a2b", "mod"))
    a3_opts = (("", False, False, False), ("a3a", True, False, True), ("a3b", False, True, False), ("a3c", True, True, True))
    for l1, b2, ab in a1_opts:
        for l2, hm in a2_opts:
            for l3, d1, d2, dec in a3_opts:
                key_t = (b2, d1, d2, ab, hm, dec)
                if key_t in canonical_s2a:
                    continue
                parts = [x for x in (l1, l2, l3) if x]
                alias = "s2b_" + "_".join(parts)
                assert alias not in specs, f"Duplicate arm alias {alias}"
                specs[alias] = _entry(key_t)

    # Enumerate all 32 valid post_d15 Hinge-Off aliases (`4 x 2 x 4`, `D-E078-3`)
    a2_post_opts = (("a2a_postd15", "strict"), ("a2b_postd15", "mod"))
    for l1, b2, ab in a1_opts:
        for l2, hm in a2_post_opts:
            for l3, d1, d2, dec in a3_opts:
                key_t = (b2, d1, d2, ab, hm, dec)
                parts = [x for x in (l1, l2, l3) if x]
                alias = "s2b_" + "_".join(parts)
                assert alias not in specs, f"Duplicate post_d15 arm alias {alias}"
                ent = _entry(key_t)
                ent["s2"]["hinge_stage"] = "post_d15"
                specs[alias] = ent
    return specs


ARM_SPECS: Dict[str, Dict[str, Any]] = _build_arm_specs()

S1_INT_DIAG_KEYS: Tuple[str, ...] = (
    "n_a1a_innov_admit",
    "n_a1a_tail_blocked",
    "n_a1b_tail_veto_rs",
    "n_a1b_tail_veto_post",
    "n_a2a_bt",
    "n_a2a_bt_low",
    "n_a2a_bt_mid_short",
    "n_a2b_flp",
    "n_a2b_rej_rt",
    "n_a3_vib_merges",
    "n_s50_snaps",
    "n_r4_s7b_admit",
)

S2_INT_DIAG_KEYS: Tuple[str, ...] = S1_INT_DIAG_KEYS + (
    "n_r1b_i_vetoes",
    "n_r1b_ii_vetoes",
    "n_r4_s7b_am_cd_rej",
    "n_a1b_anov_am_cd_rej",
    "n_a2_hinge_eval",
    "n_a2_hinge_fire",
    "n_a2_hinge_skip_len",
    "n_a2_hinge_skip_drop",
    "n_a2_hinge_skip_slope",
    "n_a2_hinge_skip_fit",
    "n_a2_hinge_segs_matched",
    "n_d1_res_fm",
    "n_d1_decouple_prev_s",
    "n_d1_decouple_rem_res",
    "n_d2_s8_rescue",
    "n_d2_skip_s7b_rej",
)

WATCHED_TA_PREFIXES: Tuple[str, ...] = (
    "M1_05", "M2_02", "M2_03", "M2_05", "M2_06",
    "M3_05", "M4_03", "M4_06", "M5_03", "M5_04",
    "M6_01", "M6_02", "M6_04", "M6_07", "M6_08",
    "M7_05", "M7_06", "M7_07", "M7_08", "M7_10",
    "M8_01", "M8_02", "M8_03", "M8_04", "M8_05", "M8_06", "M8_07", "M8_08", "M8_09",
    "R0_06",
)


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


def _validate_run_tag(tag: str) -> str:
    if not isinstance(tag, str) or (not RUN_TAG_RE.fullmatch(tag)):
        raise ValueError(f"--run-tag must match ^[A-Za-z0-9_-]+$, got {tag!r}")
    low = tag.lower()
    for bad in FORBIDDEN_TAG_TOKENS:
        if bad in low:
            raise ValueError(f"--run-tag cannot contain forbidden substring {bad!r}: {tag!r}")
    return tag


def _validate_out_dir(out_dir: Path, study_dir: Path) -> Path:
    out_res = out_dir.resolve()
    st_res = study_dir.resolve()
    if st_res not in out_res.parents:
        raise ValueError(f"--out-dir must lie strictly inside {st_res}, got {out_res}")
    full_low = str(out_res).replace("\\", "/").lower()
    rel_low = str(out_res.relative_to(st_res)).replace("\\", "/").lower()
    priv_tok = "custodian_" + "private"
    if ("blind" in full_low) or (priv_tok in full_low):
        raise ValueError(f"--out-dir cannot contain blind or private tokens: {out_res}")
    for bad in ("blind", priv_tok, "seal", "secret", "vault", "private"):
        if bad in rel_low:
            raise ValueError(f"--out-dir relative path cannot contain forbidden token {bad!r}: {rel_low}")
    return out_res


def _assert_seal_unopened(seal_path: Path) -> None:
    assert seal_path.is_file(), f"Missing required public seal receipt: {seal_path}"
    rc = load_json_strict(seal_path)
    raw_qo = rc.get("blind_v5_queries_opened", rc.get("queries_opened", -1))
    assert (not isinstance(raw_qo, bool)) and isinstance(raw_qo, int) and (raw_qo == 0), (
        f"{seal_path.name}: blind_v5_queries_opened={raw_qo!r} (type={type(raw_qo).__name__}) != 0 (fail-closed)!"
    )
    assert rc.get("permanently_retired") is False, f"{seal_path.name}: permanently_retired != False!"
    if "retired_blind_splits_opened" in rc:
        raw_rbo = rc["retired_blind_splits_opened"]
        assert (not isinstance(raw_rbo, bool)) and isinstance(raw_rbo, int) and (raw_rbo == 0), (
            f"{seal_path.name}: retired_blind_splits_opened={raw_rbo!r} != 0!"
        )


def _sha256_file_inline(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _load_ev_g05_verified(name: str, ev_g05_p: Path) -> Any:
    """Hash `eval_g05_dev.py` inline BEFORE `_load_mod` (`[C-N4]`, `D-E078-4`)."""
    got = _sha256_file_inline(ev_g05_p)
    exp = PINNED_EXTRA_SHAS["eval_g05_dev"]
    assert got == exp, f"Pre-import SHA mismatch on {ev_g05_p}: {got} != {exp}"
    return _load_mod(name, ev_g05_p)


_EXTRA_HOOK_GUARD = False


def _install_extra_g01_blind_hook(tag: str) -> None:
    """Idempotent supplemental hook blocking `g01/blind_` without editing frozen `eval_g05_dev.py` (`E76-N6`, `[C-N2]`)."""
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
    """Recursively set `writeable=False` on all NumPy arrays inside `obj` (`T1.1` guard)."""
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


def _summarize_floats(vals: Sequence[float]) -> Dict[str, Any]:
    if not vals:
        return {"n": 0, "min": None, "p10": None, "p50": None, "p90": None, "max": None}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(a.size),
        "min": round(float(np.min(a)), 6),
        "p10": round(float(np.percentile(a, 10.0)), 6),
        "p50": round(float(np.percentile(a, 50.0)), 6),
        "p90": round(float(np.percentile(a, 90.0)), 6),
        "max": round(float(np.max(a)), 6),
    }


def _summarize_floats_s1(vals: Sequence[float]) -> Dict[str, Any]:
    """Exact `eval_g05_s1._summarize_floats` schema for `s1_diag` parity checking."""
    if not vals:
        return {"n": 0, "min": None, "p50": None, "p90": None, "max": None}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(a.size),
        "min": round(float(np.min(a)), 6),
        "p50": round(float(np.percentile(a, 50.0)), 6),
        "p90": round(float(np.percentile(a, 90.0)), 6),
        "max": round(float(np.max(a)), 6),
    }


def _worker_fn(
    wid: int,
    ev_g05_path: str,
    s2_obs_path: str,
    cal_pack: Dict[str, Any],
    arm_ids: Sequence[str],
    use_proxy_cache: bool,
    work_q: Any,
    out_q: Any,
) -> None:
    try:
        ev_g05 = _load_ev_g05_verified("eval_g05_dev_s2w", Path(ev_g05_path))
        ev_g05.install_audit_guard(f"G05_S2_W{wid}", allow_public_receipts=False)
        _install_extra_g01_blind_hook(f"G05_S2_W{wid}")
        assert __debug__, "Worker MUST NOT run with -O!"
        t_init = time.perf_counter()

        obs_s2 = _load_mod("g05_s2_obs_s2w", Path(s2_obs_path))
        par = obs_s2.load_parents(verify_sha=True)
        s3b_win, g4_core, s2_skirt, s3_b3, s1_win = obs_s2.make_s2_base_cfgs(par)
        arm_cfgs: Dict[str, Tuple[Any, Any]] = {}
        for aid in arm_ids:
            sp = ARM_SPECS[aid]
            sc3 = dataclasses.replace(s3_b3, **sp["s3"])
            sc2 = obs_s2.G05S2Config(**sp["s2"])
            obs_s2.validate_sextuple_caller_guard(s3b_win, g4_core, s2_skirt, sc3, s1_win, sc2, par)
            arm_cfgs[aid] = (sc3, sc2)

        b1, s1b, s3a, s3b, g04_s2 = par["b1"], par["s1b"], par["s3a"], par["s3b"], par["g04_s2"]
        bank48 = s3a.MultiResParsevalBankS3(sr=48000)
        bank441 = s3a.MultiResParsevalBankS3(sr=44100)
        cal48, cal441 = cal_pack["cal48_g4"], cal_pack["cal441_g4"]
        n_b = int(b1.N_B)
        cl_par = {k: par[k] for k in par if k not in ("g04_s3", "g05_s1")}

        init_s = round(time.perf_counter() - t_init, 2)
        t_work = time.perf_counter()
        n_done = 0

        while True:
            it = work_q.get()
            if it is None:
                break
            key = str(it["key"])
            ap = Path(it["audio_abs"])
            sr = int(it["sr"])
            scale = float(it["scale"])
            if ap.suffix.lower() == ".npy":
                w_raw = np.load(ap, allow_pickle=False).astype(np.float64, copy=False)
                wav = (np.stack([w_raw, w_raw], axis=1) if w_raw.ndim == 1 else w_raw[:, :2]) * scale
            else:
                w_raw, sr_in = sf.read(str(ap), dtype="float64", always_2d=True)
                assert int(sr_in) == sr
                wav = (np.repeat(w_raw, 2, axis=1) if w_raw.shape[1] == 1 else w_raw[:, :2]) * scale

            bank, cal = (bank48, cal48) if sr == 48000 else (bank441, cal441)
            # T1.1: per-song in-memory front-end sharing with writeable=False guard
            fe = s1b.extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)
            fe10 = s3b.extract_10ms_stereo_front_end(bank, wav, b1._bloch6_from_z, n_b, hop_s=0.010)
            _freeze_arrays_inplace(fe)
            _freeze_arrays_inplace(fe10)

            # T1.5: per-song in-memory proxy cache keyed by solver signature (`D-E077-5`)
            pcache_by_sig: Optional[Dict[Tuple[str, bool, bool, int, int], Dict[bytes, Any]]] = {} if use_proxy_cache else None
            rec: Dict[str, Any] = {"events": {}, "diag": {}, "wall_s": {}, "f1_inv_delta": 0.0}
            need_cluster = not str(it["suite"]).endswith("_SW")

            for aid in arm_ids:
                sc3, sc2 = arm_cfgs[aid]
                pc = pcache_by_sig.setdefault(obs_s2.proxy_cache_sig(sc3), {}) if pcache_by_sig is not None else None
                t0 = time.perf_counter()
                ev, _, dg = obs_s2.run_g05s2_track(
                    wav, bank, cal,
                    s2_cfg=s2_skirt, s3b_cfg=s3b_win, g4_cfg=g4_core,
                    s3_cfg=sc3, s1_cfg=s1_win, s2_g05_cfg=sc2,
                    parents=par, fe_in=fe, fe10_in=fe10, return_grid=False,
                    proxy_cache=pc,
                )
                if not use_proxy_cache:
                    assert int(dg["proxy"].get("n_proxy_cache_hits", 0)) == 0, f"Unexpected cache hit on {aid} {key}!"
                if need_cluster:
                    cl, inv = g04_s2.cluster_events_s2b(wav, ev, bank, cal, cl_par, fe=fe, variants=("D15",))
                    ev_final = obs_s2.apply_post_d15_hinge_g05s2(cl["D15"], dg)
                    rec["events"][aid] = ev_g05._strip_events(ev_final)
                    rec["f1_inv_delta"] = max(rec["f1_inv_delta"], float(inv))
                else:
                    ev_final = obs_s2.apply_post_d15_hinge_g05s2(ev, dg)
                    rec["events"][aid] = ev_g05._strip_events(ev_final)
                assert not dg["tracker"].get("_post_d15_pending", False), f"Unconsumed post_d15 hinge map on {aid} {key}!"
                tr_d = dg.get("tracker", {})
                pr_d = dg.get("proxy", {})
                rec["diag"][aid] = {
                    "proxy": {k: int(v) for k, v in pr_d.items() if isinstance(v, (int, np.integer)) and not isinstance(v, bool)},
                    "tracker": {
                        **{k: int(tr_d.get(k, 0)) for k in S2_INT_DIAG_KEYS},
                        "a1b_max_chain_cnt": int(tr_d.get("a1b_max_chain_cnt", 0)),
                        "a1b_max_chain_span_s": float(tr_d.get("a1b_max_chain_span_s", 0.0)),
                    },
                    "a3_lists": {
                        "pol_cd": [float(x) for x in tr_d.get("a3_merge_pol_cd", [])],
                        "ild_diff": [float(x) for x in tr_d.get("a3_merge_ild_diff", [])],
                        "gap_ms": [float(x) for x in tr_d.get("a3_merge_gap_ms", [])],
                    },
                    "a2_shifts_ms": [float(x) for x in tr_d.get("a2_hinge_shift_ms", [])],
                    "causality": str(dg.get("causality", "")),
                }
                rec["wall_s"][aid] = round(time.perf_counter() - t0, 2)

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


def _check_parity_vs_s1b(
    raw_res: Dict[str, Dict[str, Any]],
    arm_s20: Dict[str, Any],
    s1b_res: Dict[str, Any],
    s1b_evs: Dict[str, Any],
    include_shield: bool,
    include_sweep: bool,
) -> Dict[str, Any]:
    ref_id = "s1b_a1b_a2a_a3"
    ref_arm = s1b_res["arms"][ref_id]
    n_keys_checked = 0
    n_event_diffs = 0
    max_abs_dt = 0.0
    diff_samples: List[Dict[str, Any]] = []
    for k in sorted(s1b_evs):
        if not k.startswith(("G05_TB::", "G05_TA::")):
            continue
        if k not in raw_res or "s2_0_s1_parity" not in raw_res[k]["events"]:
            n_event_diffs += 1
            diff_samples.append({"key": k, "reason": "missing"})
            continue
        n_keys_checked += 1
        ref_e = s1b_evs[k][ref_id]
        got_e = raw_res[k]["events"]["s2_0_s1_parity"]
        if len(ref_e) != len(got_e):
            n_event_diffs += 1
            if len(diff_samples) < 10:
                diff_samples.append({"key": k, "len_ref": len(ref_e), "len_got": len(got_e)})
            continue
        for er, eg in zip(ref_e, got_e):
            dt = max(abs(float(er["onset_s"]) - float(eg["onset_s"])), abs(float(er["offset_s"]) - float(eg["offset_s"])))
            if int(er["pitch_midi"]) != int(eg["pitch_midi"]) or str(er["track_id"]) != str(eg["track_id"]) or dt > 0.0:
                n_event_diffs += 1
                max_abs_dt = max(max_abs_dt, dt)
                if len(diff_samples) < 10:
                    diff_samples.append({"key": k, "ref": er, "got": eg})
                break

    subdict_keys = ["g05_tb_slices", "g05_ta_macro_9", "g05_ta_rest", "g05_tb_per_item", "g05_ta_by_tier"]
    if include_sweep:
        subdict_keys.append("reverb_sweep")
    if include_shield:
        subdict_keys.extend(["shield_rest_by_suite", "shield"])
    subdict_eq = {sk: (arm_s20.get(sk) == ref_arm.get(sk)) for sk in subdict_keys}

    # Compare overlapping `s1_diag` fields (D-E077-3 / Phase 2 parity enrichment)
    s1_diag_diffs: List[str] = []
    rd = ref_arm.get("s1_diag", {})
    gd = arm_s20.get("s1_diag", {})
    for ck in ("counts_g05", "counts_all_items", "a1b_max_chain_cnt_g05", "a1b_max_chain_span_s_g05",
               "a1b_max_chain_cnt_all", "a1b_max_chain_span_s_all", "a1b_n_items_chain_ge2",
               "a1b_n_items_span_gt_1p5s", "a1b_top5_chains", "a3_merges_g05", "a3_merges_all", "a3_top5_widest_ild"):
        if rd.get(ck) != gd.get(ck):
            s1_diag_diffs.append(ck)

    all_sub_ok = all(subdict_eq.values())
    ok = (n_keys_checked == 77) and (n_event_diffs == 0) and (max_abs_dt == 0.0) and all_sub_ok and (not s1_diag_diffs)
    return {
        "ok": ok,
        "ref_arm_id": ref_id,
        "n_keys_checked": n_keys_checked,
        "n_event_diffs": n_event_diffs,
        "max_abs_dt": max_abs_dt,
        "n_subdicts_checked": len(subdict_keys),
        "n_subdicts_equal": int(sum(1 for v in subdict_eq.values() if v)),
        "subdict_eq": subdict_eq,
        "s1_diag_diffs": s1_diag_diffs,
        "diff_samples": diff_samples,
    }


def _compute_shield_rest_by_suite(
    arm_id: str,
    raw_res: Dict[str, Dict[str, Any]],
    items: Sequence[Dict[str, Any]],
    meta_store: Dict[str, Any],
    ev_g04: Any,
    e2g: Any,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for suite in ("G04_TA", "G03_TA", "G02_TA"):
        rows: List[Dict[str, Any]] = []
        for it in items:
            if it["suite"] != suite or arm_id not in raw_res[it["key"]]["events"]:
                continue
            key = it["key"]
            ev = raw_res[key]["events"][arm_id]
            g100 = e2g(ev, float(it["dur_s"]))
            rfp, rtot = ev_g04._count_rest(g100, meta_store[key].get("rest", []))
            rec = meta_store[key].get("rec", {})
            rows.append({
                "excerpt_id": it["eid"],
                "rest_fp": rfp,
                "rest_tot": rtot,
                "rest_class": rec.get("rest_class"),
                "rest_twin_group": rec.get("rest_twin_group"),
            })
        if rows:
            rd = ev_g04._summarize_rest_decoupled(rows)
            out[suite.lower()] = {
                "dedicated_trap_fp": int(rd["dedicated_trap_fp"]),
                "dedicated_trap_tot": int(rd["dedicated_trap_tot"]),
                "mixed_reverb_raw_fp": int(rd["mixed_reverb_raw_fp"]),
                "mixed_reverb_raw_tot": int(rd["mixed_reverb_raw_tot"]),
                "total_raw_fp": int(rd["total_raw_fp"]),
                "total_raw_tot": int(rd["total_raw_tot"]),
                "nonzero_items": {k: v for k, v in rd["per_item"].items() if v["fp"] > 0},
            }
    g1_fp = g1_tot = 0
    g1_nz: Dict[str, Any] = {}
    has_g1 = False
    for it in items:
        if it["suite"] != "G01_TA" or arm_id not in raw_res[it["key"]]["events"]:
            continue
        has_g1 = True
        eid = it["eid"]
        if eid.endswith("_rest"):
            g100 = e2g(raw_res[it["key"]]["events"][arm_id], float(it["dur_s"]))
            sl = g100[14:]
            rt = int(len(sl))
            rf = int(np.sum(np.any(sl > 0.0, axis=1)))
            g1_tot += rt
            g1_fp += rf
            if rf > 0:
                g1_nz[eid] = {"fp": rf, "tot": rt}
    if has_g1:
        out["g01_ta"] = {"dedicated_trap_fp": g1_fp, "dedicated_trap_tot": g1_tot, "nonzero_items": g1_nz}
    return out


def _aggregate_diags(
    arm_id: str,
    raw_res: Dict[str, Dict[str, Any]],
    items: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    sums_g05 = {k: 0 for k in S2_INT_DIAG_KEYS}
    sums_all = {k: 0 for k in S2_INT_DIAG_KEYS}
    max_cc_g05 = 0; max_cs_g05 = 0.0
    max_cc_all = 0; max_cs_all = 0.0
    a1b_chains: List[Dict[str, Any]] = []
    a3_cd_g05: List[float] = []; a3_ild_g05: List[float] = []; a3_gap_g05: List[float] = []
    a3_cd_all: List[float] = []; a3_ild_all: List[float] = []; a3_gap_all: List[float] = []
    a3_wide: List[Dict[str, Any]] = []
    a2_sh_g05: List[float] = []; a2_sh_tb: List[float] = []; a2_sh_all: List[float] = []
    per_item_hinge_fire: Dict[str, int] = {}
    causality = ""
    proxy_hits_all = 0
    proxy_misses_all = 0

    for it in items:
        key = it["key"]
        dg = raw_res[key]["diag"].get(arm_id, {})
        if not dg:
            continue
        suite = str(it["suite"])
        is_g05 = suite.startswith("G05_")
        tr = dg.get("tracker", {})
        pr = dg.get("proxy", {})
        causality = dg.get("causality", causality)
        proxy_hits_all += int(pr.get("n_proxy_cache_hits", 0))
        proxy_misses_all += int(pr.get("n_proxy_cache_misses", 0))
        for k in S2_INT_DIAG_KEYS:
            v = int(tr.get(k, 0))
            sums_all[k] += v
            if is_g05:
                sums_g05[k] += v
        hf = int(tr.get("n_a2_hinge_fire", 0))
        if suite == "G05_TB" or (suite == "G05_TA" and str(it["eid"]).startswith(WATCHED_TA_PREFIXES)):
            per_item_hinge_fire[key] = hf
        cc = int(tr.get("a1b_max_chain_cnt", 0))
        cs = float(tr.get("a1b_max_chain_span_s", 0.0))
        if cc > 0:
            a1b_chains.append({"key": key, "chain_cnt": cc, "chain_span_s": round(cs, 4)})
        if cc > max_cc_all:
            max_cc_all = cc
        if cs > max_cs_all:
            max_cs_all = cs
        if is_g05:
            if cc > max_cc_g05:
                max_cc_g05 = cc
            if cs > max_cs_g05:
                max_cs_g05 = cs
        al = dg.get("a3_lists", {})
        cds = al.get("pol_cd", []); ilds = al.get("ild_diff", []); gaps = al.get("gap_ms", [])
        a3_cd_all.extend(cds); a3_ild_all.extend(ilds); a3_gap_all.extend(gaps)
        if is_g05:
            a3_cd_g05.extend(cds); a3_ild_g05.extend(ilds); a3_gap_g05.extend(gaps)
        for cdv, ildv, gmv in zip(cds, ilds, gaps):
            a3_wide.append({"key": key, "pol_cd": round(cdv, 6), "ild_diff": round(ildv, 6), "gap_ms": round(gmv, 2)})
        shs = dg.get("a2_shifts_ms", [])
        a2_sh_all.extend(shs)
        if is_g05:
            a2_sh_g05.extend(shs)
        if suite == "G05_TB":
            a2_sh_tb.extend(shs)

    a1b_chains.sort(key=lambda d: (-d["chain_cnt"], -d["chain_span_s"], d["key"]))
    a3_wide.sort(key=lambda d: (-d["ild_diff"], -d["pol_cd"], d["key"]))

    s1_compat = {
        "counts_g05": {k: sums_g05[k] for k in S1_INT_DIAG_KEYS},
        "counts_all_items": {k: sums_all[k] for k in S1_INT_DIAG_KEYS},
        "a1b_max_chain_cnt_g05": max_cc_g05,
        "a1b_max_chain_span_s_g05": round(max_cs_g05, 4),
        "a1b_max_chain_cnt_all": max_cc_all,
        "a1b_max_chain_span_s_all": round(max_cs_all, 4),
        "a1b_n_items_chain_ge2": int(sum(1 for d in a1b_chains if d["chain_cnt"] >= 2)),
        "a1b_n_items_span_gt_1p5s": int(sum(1 for d in a1b_chains if d["chain_span_s"] > 1.5)),
        "a1b_top5_chains": a1b_chains[:5],
        "a3_merges_g05": {
            "pol_cd": _summarize_floats_s1(a3_cd_g05),
            "ild_diff": _summarize_floats_s1(a3_ild_g05),
            "gap_ms": _summarize_floats_s1(a3_gap_g05),
            "n_cd_ge_03": int(sum(1 for x in a3_cd_g05 if x >= 0.30)),
            "n_ild_ge_05": int(sum(1 for x in a3_ild_g05 if x >= 0.50)),
        },
        "a3_merges_all": {
            "pol_cd": _summarize_floats_s1(a3_cd_all),
            "ild_diff": _summarize_floats_s1(a3_ild_all),
            "gap_ms": _summarize_floats_s1(a3_gap_all),
            "n_cd_ge_03": int(sum(1 for x in a3_cd_all if x >= 0.30)),
            "n_ild_ge_05": int(sum(1 for x in a3_ild_all if x >= 0.50)),
        },
        "a3_top5_widest_ild": a3_wide[:5],
    }
    s2_diag = {
        "causality": causality,
        "proxy_hits_all_items": proxy_hits_all,
        "proxy_misses_all_items": proxy_misses_all,
        "counts_g05": sums_g05,
        "counts_all_items": sums_all,
        "a2_hinge_shift_ms_g05": _summarize_floats(a2_sh_g05),
        "a2_hinge_shift_ms_g05_tb": _summarize_floats(a2_sh_tb),
        "a2_hinge_shift_ms_all": _summarize_floats(a2_sh_all),
        "per_item_hinge_fire": per_item_hinge_fire,
    }
    return s2_diag, s1_compat


def _dig_required(d: Any, ks: Tuple[str, ...], label: str) -> Any:
    cur = d
    for kk in ks:
        assert isinstance(cur, dict) and (kk in cur), f"Fail-closed missing required shield key {label}: {ks}"
        cur = cur[kk]
    return cur


def _evaluate_safety_gates(
    arm: Dict[str, Any],
    b3_ref_arm: Dict[str, Any],
    s1b_ref_arm: Dict[str, Any],
    tot_ov_all: int,
    tot_nonpos_all: int,
    tot_short40_all: int,
    arm_nonfinite: int,
    f1_inv_delta: float,
    include_shield: bool,
    include_sweep: bool,
) -> Dict[str, Any]:
    g: Dict[str, bool] = {}
    rest = arm["g05_ta_rest"]
    g["g05_ded_rest_0"] = (int(rest["dedicated_trap_fp"]) == 0)
    g["g05_mix_rest_0"] = (int(rest["mixed_reverb_dedup_fp"]) == 0)
    if include_sweep:
        g["g05_sweep_le_7"] = (int(arm["reverb_sweep"]["rest_fp"]) <= 7)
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

    # Added S2 gates (always-on subset: 2 of 7)
    g["short_lt_40ms_0"] = (tot_short40_all == 0)
    g["nonfinite_count_0"] = (arm_nonfinite == 0)

    shield_deltas_b3: Dict[str, float] = {}
    shield_deltas_s1b: Dict[str, float] = {}
    new_shield_ded_b3: Dict[str, int] = {}
    if include_shield:
        sh = arm["shield"]
        rsh_b3 = b3_ref_arm["shield"]
        rsh_s1 = s1b_ref_arm["shield"]
        g["r0_scale_inv_g04"] = bool(_dig_required(sh, ("r0_scale_inv_g04", "events_identical"), "arm"))
        for sk, path in (
            ("g04_tb", ("g04_tb", "all_8", "m50_snd")),
            ("g03_tb", ("g03_tb", "all_12", "m50_snd")),
            ("g02_tb", ("g02_tb", "m50_snd")),
            ("g01_tb", ("g01_tb", "m50")),
        ):
            va = float(_dig_required(sh, path, f"arm.{sk}"))
            vb = float(_dig_required(rsh_b3, path, f"b3.{sk}"))
            vs = float(_dig_required(rsh_s1, path, f"s1b.{sk}"))
            dl_b = round(va - vb, 4)
            dl_s = round(va - vs, 4)
            shield_deltas_b3[sk] = dl_b
            shield_deltas_s1b[sk] = dl_s
            g[f"shield_{sk}_nonreg"] = (dl_b >= -0.0050 - 1e-12)
            g[f"shield_{sk}_nonreg_vs_s1b"] = (dl_s >= -0.0050 - 1e-12)
        sr_a = arm.get("shield_rest_by_suite", {})
        sr_b = b3_ref_arm.get("shield_rest_by_suite", {})
        for sk in ("g04_ta", "g03_ta", "g02_ta", "g01_ta"):
            assert (sk in sr_a) and (sk in sr_b), f"Fail-closed missing shield_rest_by_suite[{sk!r}]"
            diff_d = int(sr_a[sk]["dedicated_trap_fp"]) - int(sr_b[sk]["dedicated_trap_fp"])
            new_shield_ded_b3[sk] = diff_d
            g[f"shield_{sk}_no_new_ded_rest"] = (diff_d <= 0)

    hard_keys = [k for k in g if k != "m7_06_tp_eq_6_target"]
    exp_hard = 15 + (1 if include_sweep else 0) + (13 if include_shield else 0)
    assert len(hard_keys) == exp_hard, f"Expected {exp_hard} hard gates, got {len(hard_keys)}: {sorted(hard_keys)}"
    return {
        "hard_pass": all(g[k] for k in hard_keys),
        "n_hard_pass": int(sum(1 for k in hard_keys if g[k])),
        "n_hard_total": len(hard_keys),
        "failed_hard": [k for k in hard_keys if not g[k]],
        "gates": g,
        "shield_tb_deltas_vs_b3": shield_deltas_b3,
        "shield_tb_deltas_vs_s1b": shield_deltas_s1b,
        "shield_new_ded_rest_vs_b3": new_shield_ded_b3,
    }


def _build_all_tracked_paths(
    br: Path,
    ev_g05: Any,
    self_p: Path,
    s2_obs_p: Path,
    include_sweep: bool,
    include_shield: bool,
) -> Dict[str, Path]:
    ev_g05_p = br / "benchmarks/G05/eval_g05_dev.py"
    tracked = dict(ev_g05._tracked_paths(br, ev_g05_p))  # 33 keys
    # 8 unconditional from eval_g05_s1 -> 41
    tracked["g05_seal_a"] = br / "benchmarks/G05/tier_a_g05_blind_seal_receipt.json"
    tracked["g05_seal_b"] = br / "benchmarks/G05/tier_b_g05_blind_seal_receipt.json"
    tracked["g05_s1_observer"] = br / "studies/G05_S1_envelope_tracker/g05_s1_observer.py"
    tracked["eval_g05_s1"] = br / "studies/G05_S1_envelope_tracker/eval_g05_s1.py"
    tracked["p0b_results"] = br / "benchmarks/G05/phase0b_baseline/g05_dev_baseline_results.json"
    tracked["p0b_events"] = br / "benchmarks/G05/phase0b_baseline/g05_dev_baseline_events.json"
    tracked["p0b_oracle_npz"] = br / "benchmarks/G05/phase0b_baseline/g05_dev_oracle_scores.npz"
    tracked["G05_S1_PROTOCOL"] = br / "studies/G05_S1_envelope_tracker/G05_S1_PROTOCOL.md"
    # 2 always-on G05 dev manifests -> 43 (+1 if sweep -> 44)
    tracked["g05_tb_dev_manifest"] = br / "benchmarks/G05/tier_b_dev/manifest.json"
    tracked["g05_ta_dev_manifest"] = br / "benchmarks/G05/tier_a_dev/manifest.json"
    if include_sweep:
        tracked["g05_sweep_manifest"] = br / "benchmarks/G05/tier_a_dev_reverb_sweep/manifest.json"
    # 7 G05-S2 files (incl. G05_S2B_ADDENDUM.md, `D-E078-3`) -> 50 (F/F) / 51 (F/T) / 53 (T/F) / 54 (T/T)
    tracked["g05_s2_observer"] = s2_obs_p
    tracked["eval_g05_s2"] = self_p
    tracked["G05_S2_PROTOCOL"] = br / "studies/G05_S2_bloom_offset/G05_S2_PROTOCOL.md"
    tracked["G05_S2B_ADDENDUM"] = br / "studies/G05_S2_bloom_offset/G05_S2B_ADDENDUM.md"
    tracked["g05_s1b_results"] = br / "studies/G05_S1_envelope_tracker/dev_run_s1b/g05_s1b_results.json"
    tracked["g05_s1b_events"] = br / "studies/G05_S1_envelope_tracker/dev_run_s1b/g05_s1b_events.json"
    tracked["G05_S1B_REPORT"] = br / "studies/G05_S1_envelope_tracker/G05_S1B_REPORT.md"
    # +1 when include_shield=True (plus 2 g04_{ta,tb}_dev_manifest from mpaths -> 53)
    if include_shield:
        tracked["dev_patch_pitch_audit"] = br / "studies/G02_S3_dense_representation/dev_patch_pitch_audit.json"
    return tracked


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

    # --run-tag guard
    rt_ok = True
    try:
        _validate_run_tag("s2a")
        _validate_run_tag("s2b_pure-1")
    except ValueError:
        rt_ok = False
    for bad_t in ("", "s2/a", "../x", "s2 a", "blind_s2", "s2_private", "mySeal", "secret1", "vault"):
        try:
            _validate_run_tag(bad_t)
            rt_ok = False
        except ValueError:
            pass
    chk("run_tag_guard", rt_ok, "valid accepted, 9 invalid rejected")

    # --out-dir guard
    st_dir = br / "studies/G05_S2_bloom_offset"
    od_ok = True
    try:
        _validate_out_dir(st_dir / "dev_run_s2a", st_dir)
    except ValueError:
        od_ok = False
    for bad_od in (br / "benchmarks/G05/tmp", st_dir, st_dir / "blind_run", st_dir / f"x_{priv_lit}", st_dir / "seal_test"):
        try:
            _validate_out_dir(bad_od, st_dir)
            od_ok = False
        except ValueError:
            pass
    chk("out_dir_guard", od_ok, "valid accepted, 5 invalid rejected")

    # strict parse_constant
    pc_ok = True
    for bad_j in ("NaN", "Infinity", "-Infinity"):
        try:
            json.loads(bad_j, parse_constant=_reject_json_const)
            pc_ok = False
        except ValueError:
            pass
    chk("json_strict_parse_constant", pc_ok, "rejects NaN/Inf")

    ev_g05_p_st = br / "benchmarks/G05/eval_g05_dev.py"
    ev_g05_pre_sha_ok = _sha256_file_inline(ev_g05_p_st) == PINNED_EXTRA_SHAS["eval_g05_dev"]
    chk("ev_g05_sha_verified_before_load", ev_g05_pre_sha_ok, PINNED_EXTRA_SHAS["eval_g05_dev"][:8])
    ev_g05 = _load_ev_g05_verified("eval_g05_dev_s2st", ev_g05_p_st)
    ev_g05.install_audit_guard("G05_S2_SELFTEST", allow_public_receipts=True)
    _install_extra_g01_blind_hook("G05_S2_SELFTEST")
    _install_extra_g01_blind_hook("G05_S2_SELFTEST")  # idempotent check (`[C-N2]`)

    # g01/blind_ hook negative test (both blind_eval & distinct blind_xyz per `[C-N1]`, plus `[C-N2]` guard flag)
    g01b_ok = bool(_EXTRA_HOOK_GUARD)
    for bp in ("x/g01/blind_eval/test.json", "x/g01/blind_xyz/test.json"):
        try:
            open(bp, "r")
            g01b_ok = False
        except PermissionError:
            pass
        except OSError:
            g01b_ok = False
    chk("g01_blind_hook_blocks_idempotent", g01b_ok, "blind_eval+blind_xyz blocked, guard=True")

    # Exact SHA counts across all 4 flag pairs (50/51/53/54) & pinned SHAs (`D-E078-3`)
    s2_obs_p = st_dir / "g05_s2_observer.py"
    tr_ff = _build_all_tracked_paths(br, ev_g05, self_p, s2_obs_p, include_sweep=False, include_shield=False)
    tr_ft = _build_all_tracked_paths(br, ev_g05, self_p, s2_obs_p, include_sweep=True, include_shield=False)
    tr_tf = _build_all_tracked_paths(br, ev_g05, self_p, s2_obs_p, include_sweep=False, include_shield=True)
    tr_tt = _build_all_tracked_paths(br, ev_g05, self_p, s2_obs_p, include_sweep=True, include_shield=True)
    all_exp = {**ev_g05.EXPECTED_SHAS, **PINNED_EXTRA_SHAS, **PINNED_SHIELD_SHAS}
    bad_exp = [k for k, exp in all_exp.items() if ev_g05.sha256_file(tr_tt[k]) != exp]
    chk(
        "tracked_sha_counts_4pairs_and_pins",
        len(tr_ff) == 50 and len(tr_ft) == 51 and len(tr_tf) == 51 and len(tr_tt) == 52 and (bad_exp == []),
        f"counts=(50:{len(tr_ff)},51:{len(tr_ft)},53:{len(tr_tf)}+2,54:{len(tr_tt)}+2), pins={len(all_exp)}, bad={bad_exp}",
    )

    # Fail-closed seal receipts (incl. bool rejection & tier_a retired_blind_splits_opened)
    _assert_seal_unopened(tr_tt["g05_seal_a"])
    _assert_seal_unopened(tr_tt["g05_seal_b"])
    chk("g05_seals_unopened", True, "0/0 int, retired=False")

    # Negative `_assert_seal_unopened` unit checks (`[C-N3]`, `D-E078-4`)
    neg_seal_ok = True
    bad_rc_payloads = [
        {"blind_v5_queries_opened": False, "permanently_retired": False},
        {"blind_v5_queries_opened": True, "permanently_retired": False},
        {"blind_v5_queries_opened": -1, "permanently_retired": False},
        {"blind_v5_queries_opened": "0", "permanently_retired": False},
        {"permanently_retired": False},
        {"blind_v5_queries_opened": 0, "permanently_retired": True},
        {"blind_v5_queries_opened": 0, "permanently_retired": False, "retired_blind_splits_opened": 1},
        {"blind_v5_queries_opened": 0, "permanently_retired": False, "retired_blind_splits_opened": False},
    ]
    with tempfile.TemporaryDirectory(prefix="g05s2_rc_") as td:
        for i_b, pay in enumerate(bad_rc_payloads):
            pp = Path(td) / f"probe_{i_b}.json"
            pp.write_text(json.dumps(pay), encoding="utf-8")
            try:
                _assert_seal_unopened(pp)
                neg_seal_ok = False
            except AssertionError:
                pass
        # Valid minimal payload passes
        pv = Path(td) / "probe_ok.json"
        pv.write_text(json.dumps({"blind_v5_queries_opened": 0, "permanently_retired": False, "retired_blind_splits_opened": 0}), encoding="utf-8")
        try:
            _assert_seal_unopened(pv)
        except AssertionError:
            neg_seal_ok = False
    chk("seal_unopened_negative_tests", neg_seal_ok, f"rejected={len(bad_rc_payloads)}, valid=OK")

    # Phase 0b NPZ allow_pickle=False & finite check
    with np.load(tr_tt["p0b_oracle_npz"], allow_pickle=False) as z:
        mr_keys = sorted(k for k in z.files if k.endswith("__mr_sk"))
        nf_mr = sum(int(np.sum(~np.isfinite(z[k]))) for k in mr_keys)
    chk("p0b_npz_finite_no_pickle", (len(mr_keys) == 12) and (nf_mr == 0), f"mr_sk={len(mr_keys)}, nf={nf_mr}")

    # Arm menu: 9 canonical S2a + 39 pre_d15 s2b_* + 32 post_d15 s2b_* = 80 total (`D-E078-3`)
    s2b_aliases = [k for k in ARM_SPECS if k.startswith("s2b_")]
    post_aliases = [k for k in ARM_SPECS if ARM_SPECS[k]["s2"].get("hinge_stage") == "post_d15"]
    req_s2b_6 = (
        "s2_0_s1_parity", "s2_a1a_b2_am_cd", "s2b_a1a_a3b",
        "s2b_a1a_a2a_postd15", "s2b_a1a_a2b_postd15", "s2b_a1a_a2b_postd15_a3b",
    )
    chk(
        "arm_specs_9_s2a_71_s2b_80_tot",
        len(DEFAULT_S2A_ARMS) == 9 and len(s2b_aliases) == 71 and len(post_aliases) == 32 and len(ARM_SPECS) == 80
        and all(a in ARM_SPECS for a in DEFAULT_S2A_ARMS)
        and all(a in ARM_SPECS for a in req_s2b_6)
        and ("s2b_a1a_a2a" in ARM_SPECS) and (ARM_SPECS["s2b_a1a_a2a"]["s2"]["use_a1b_anov_am_cd"] is False)
        and ("hinge_stage" not in ARM_SPECS["s2_0_s1_parity"]["s2"])
        and ("hinge_stage" not in ARM_SPECS["s2_a2a_hinge_strict"]["s2"]),
        f"s2a={len(DEFAULT_S2A_ARMS)}, s2b={len(s2b_aliases)}, post={len(post_aliases)}, tot={len(ARM_SPECS)}",
    )

    # T1.1 writeable=False + T1.5 pcache_by_sig ON == OFF bit-identity across differing s3_cfg arms (`D-E077-5`)
    obs_s2 = _load_mod("g05_s2_obs_s2st", s2_obs_p)
    par = obs_s2.load_parents(verify_sha=True, branch_dir=br)
    s3b_win, g4_core, s2_skirt, s3_b3, s1_win = obs_s2.make_s2_base_cfgs(par)
    cl_par = {k: par[k] for k in par if k not in ("g04_s3", "g05_s1")}
    cals_g3 = par["g03_s2"].build_calibrations(cl_par)
    bank48 = cals_g3["bank48"]
    cal48 = par["g04_s3"].calibrate_g04s3_zero_shot(par["g04_s2"].calibrate_g04s2_zero_shot(bank48, cals_g3["cal48"], parents=cl_par))
    wav = par["g05_s1"]._make_synth_env(
        48000, 1.30,
        [(48, 0.10, 0.85, -0.4, 0.25, 0.008, 0.06), (60, 0.35, 1.10, +0.3, 0.22, 0.080, 0.05), (55, 0.65, 1.20, -0.1, 0.18, 0.010, 0.04)],
        par["b1"],
    )
    fe = par["s1b"].extract_bloch6_temporal_front_end(bank48, wav, hop_s=0.020)
    fe10 = par["s3b"].extract_10ms_stereo_front_end(bank48, wav, par["b1"]._bloch6_from_z, int(par["b1"].N_B), hop_s=0.010)
    n_frz = _freeze_arrays_inplace(fe) + _freeze_arrays_inplace(fe10)
    ro_ok = False
    try:
        fe["times"][0] = 999.0
    except ValueError:
        ro_ok = True
    chk("t11_freeze_readonly", ro_ok and n_frz > 0, f"n_arrays={n_frz}")

    test_arms = ("s2_0_s1_parity", "s2_a1a_b2_am_cd", "s2_a3a_d1_decoup", "s2_a3b_d2", "s2_a3c_d1d2_decoup", "s2b_a1a_a2b_postd15")
    ev_off: Dict[str, Any] = {}
    hits_off = 0
    for aid in test_arms:
        sp = ARM_SPECS[aid]
        sc3 = dataclasses.replace(s3_b3, **sp["s3"])
        sc2 = obs_s2.G05S2Config(**sp["s2"])
        e, _, d = obs_s2.run_g05s2_track(wav, bank48, cal48, s2_skirt, s3b_win, g4_core, sc3, s1_win, sc2, parents=par, return_grid=False, proxy_cache=None)
        hits_off += int(d["proxy"].get("n_proxy_cache_hits", 0))
        cl, inv = par["g04_s2"].cluster_events_s2b(wav, e, bank48, cal48, cl_par, variants=("D15",))
        assert inv == 0.0
        ef = obs_s2.apply_post_d15_hinge_g05s2(cl["D15"], d)
        assert not d["tracker"].get("_post_d15_pending", False)
        ev_off[aid] = (ev_g05._strip_events(ef), {k: int(d["tracker"].get(k, 0)) for k in ("n_r4_s7b_admit", "n_d1_res_fm", "n_d2_s8_rescue")})

    pc_by_sig: Dict[Tuple[str, bool, bool, int, int], Dict[bytes, Any]] = {}
    ev_on: Dict[str, Any] = {}
    hits_on = 0
    for aid in test_arms:
        sp = ARM_SPECS[aid]
        sc3 = dataclasses.replace(s3_b3, **sp["s3"])
        sc2 = obs_s2.G05S2Config(**sp["s2"])
        pc = pc_by_sig.setdefault(obs_s2.proxy_cache_sig(sc3), {})
        e, _, d = obs_s2.run_g05s2_track(wav, bank48, cal48, s2_skirt, s3b_win, g4_core, sc3, s1_win, sc2, parents=par, fe_in=fe, fe10_in=fe10, return_grid=False, proxy_cache=pc)
        hits_on += int(d["proxy"].get("n_proxy_cache_hits", 0))
        cl, inv = par["g04_s2"].cluster_events_s2b(wav, e, bank48, cal48, cl_par, fe=fe, variants=("D15",))
        assert inv == 0.0
        ef = obs_s2.apply_post_d15_hinge_g05s2(cl["D15"], d)
        assert not d["tracker"].get("_post_d15_pending", False)
        ev_on[aid] = (ev_g05._strip_events(ef), {k: int(d["tracker"].get(k, 0)) for k in ("n_r4_s7b_admit", "n_d1_res_fm", "n_d2_s8_rescue")})

    bit_id = all(ev_off[a] == ev_on[a] for a in test_arms)
    chk("t11_t15_pcache_by_sig_on_eq_off", bit_id and hits_off == 0 and hits_on > 0 and len(pc_by_sig) == 1, f"ok={bit_id}, off={hits_off}, on={hits_on}")

    # post_d15 unclustered (*_SW) apply path + pending assertion + pre_d15 default parity (`D-E078-3`)
    sp_post = ARM_SPECS["s2b_a1a_a2b_postd15"]
    sp_pre = ARM_SPECS["s2b_a1a_a2b"]
    e_sw_p, _, d_sw_p = obs_s2.run_g05s2_track(
        wav, bank48, cal48, s2_skirt, s3b_win, g4_core,
        dataclasses.replace(s3_b3, **sp_post["s3"]), s1_win, obs_s2.G05S2Config(**sp_post["s2"]),
        parents=par, fe_in=fe, fe10_in=fe10, return_grid=False,
    )
    e_sw_pre, _, d_sw_pre = obs_s2.run_g05s2_track(
        wav, bank48, cal48, s2_skirt, s3b_win, g4_core,
        dataclasses.replace(s3_b3, **sp_pre["s3"]), s1_win, obs_s2.G05S2Config(**sp_pre["s2"]),
        parents=par, fe_in=fe, fe10_in=fe10, return_grid=False,
    )
    pend_before = bool(d_sw_p["tracker"].get("_post_d15_pending", False))
    e_sw_p_fin = obs_s2.apply_post_d15_hinge_g05s2(e_sw_p, d_sw_p)
    pend_after = bool(d_sw_p["tracker"].get("_post_d15_pending", False))
    sw_ok = pend_before and (not pend_after) and (ev_g05._strip_events(e_sw_p_fin) == ev_g05._strip_events(e_sw_pre))
    # Silent wav unclustered path
    wz = np.zeros((48000, 2), dtype=np.float64)
    ez, _, dz = obs_s2.run_g05s2_track(
        wz, bank48, cal48, s2_skirt, s3b_win, g4_core,
        dataclasses.replace(s3_b3, **sp_post["s3"]), s1_win, obs_s2.G05S2Config(**sp_post["s2"]),
        parents=par, return_grid=False,
    )
    ez_fin = obs_s2.apply_post_d15_hinge_g05s2(ez, dz)
    sw_z_ok = (ez_fin == []) and (not dz["tracker"].get("_post_d15_pending", False))
    # Also confirm D15 track_ids unchanged between s2_a1a_b2_am_cd and s2b_a1a_a2b_postd15
    d15_tr_ok = (
        [(e["pitch_midi"], e["onset_s"], e["track_id"]) for e in ev_on["s2_a1a_b2_am_cd"][0]]
        == [(e["pitch_midi"], e["onset_s"], e["track_id"]) for e in ev_on["s2b_a1a_a2b_postd15"][0]]
    )
    chk("post_d15_sw_path_silent_and_d15_invariance", sw_ok and sw_z_ok and d15_tr_ok, f"sw={sw_ok}, silent={sw_z_ok}, d15_tr={d15_tr_ok}")

    # Verify all 80 arm specs pass sextuple caller guard (catching exceptions -> FAIL per `[Mu-N3]`)
    all80_ok = True
    all80_err = ""
    for aid, sp in ARM_SPECS.items():
        try:
            sc3 = dataclasses.replace(s3_b3, **sp["s3"])
            sc2 = obs_s2.G05S2Config(**sp["s2"])
            obs_s2.validate_sextuple_caller_guard(s3b_win, g4_core, s2_skirt, sc3, s1_win, sc2, par)
        except Exception as exc:
            all80_ok = False
            all80_err = f"{aid}: {exc}"
            break
    chk("all_80_arms_pass_sextuple_guard", all80_ok, "80/80 OK" if all80_ok else all80_err)

    n_pass = sum(1 for _, _, ok, _ in results if ok)
    print(f"EVAL_G05_S2 SELFTEST: {n_pass}/{len(results)} PASS in {time.perf_counter()-t0:.2f}s", flush=True)
    return 0 if (n_pass == len(results) and len(results) >= 17) else 1


def main() -> int:
    assert __debug__, "Must NOT run with -O!"
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    self_p = Path(__file__).resolve()
    study_dir = self_p.parent
    br = self_p.parents[2]
    root = br.parents[1]

    ap = argparse.ArgumentParser(description="G05-S2 dev evaluator (0 blind_v5 queries).")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=study_dir / "dev_run_s2a")
    ap.add_argument("--run-tag", type=str, default="s2a")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--arms", type=str, default=",".join(DEFAULT_S2A_ARMS))
    ap.add_argument("--no-shield", action="store_true", help="Disable G04..G01 dev shield (ON by default).")
    ap.add_argument("--no-sweep", action="store_true", help="Disable 72-excerpt G05 reverb sweep (ON by default).")
    ap.add_argument("--no-proxy-cache", action="store_true", help="Disable T1.5 per-song proxy cache (ON by default).")
    ap.add_argument("--worker-timeout-s", type=float, default=14400.0)
    args = ap.parse_args()

    if args.selftest:
        return run_selftest(br, self_p)

    run_tag = _validate_run_tag(args.run_tag)
    out_res = _validate_out_dir(args.out_dir, study_dir)
    arm_ids = [x.strip() for x in args.arms.split(",") if x.strip()]
    for a in arm_ids:
        if a not in ARM_SPECS:
            raise ValueError(f"Unknown arm {a!r}; allowed: {sorted(ARM_SPECS)}")
    assert len(arm_ids) >= 1 and len(set(arm_ids)) == len(arm_ids), "Arms must be unique and non-empty."
    include_shield = not args.no_shield
    include_sweep = not args.no_sweep
    use_proxy_cache = not args.no_proxy_cache

    ev_g05_p = br / "benchmarks/G05/eval_g05_dev.py"
    s2_obs_p = study_dir / "g05_s2_observer.py"
    ev_g05 = _load_ev_g05_verified("eval_g05_dev_s2m", ev_g05_p)
    ev_g05.install_audit_guard("G05_S2_MAIN", allow_public_receipts=True)
    _install_extra_g01_blind_hook("G05_S2_MAIN")

    t_all = time.perf_counter()
    c_free_pre = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)
    assert c_free_pre >= 10.0, f"C: free {c_free_pre} GB < 10.0 GB"

    # Build & verify PRE SHA table before reading any pinned JSON/NPZ (`D-E077-2`)
    tracked = _build_all_tracked_paths(br, ev_g05, self_p, s2_obs_p, include_sweep=include_sweep, include_shield=include_shield)
    sha_pre = {k: ev_g05.sha256_file(p) for k, p in tracked.items()}
    all_exp = {**ev_g05.EXPECTED_SHAS, **PINNED_EXTRA_SHAS}
    if include_shield:
        all_exp.update(PINNED_SHIELD_SHAS)
    for k, exp in all_exp.items():
        assert sha_pre[k] == exp, f"PRE SHA mismatch on {k}: {sha_pre[k]} != {exp}"
    _assert_seal_unopened(tracked["g05_seal_a"])
    _assert_seal_unopened(tracked["g05_seal_b"])

    # Load verified Phase 0b & G05-S1b anchors (strict parse_constant)
    p0b_res = load_json_strict(tracked["p0b_results"])
    ora_tb_sk = p0b_res["oracles"]["F3_SKIRT"]["tier_b_per_item"]
    s1b_res = load_json_strict(tracked["g05_s1b_results"])
    s1b_evs = load_json_strict(tracked["g05_s1b_events"])

    obs_s2 = _load_mod("g05_s2_obs_s2m", s2_obs_p)
    par = obs_s2.load_parents(verify_sha=True, branch_dir=br)
    s3b_win, g4_core, s2_skirt, s3_b3, s1_win = obs_s2.make_s2_base_cfgs(par)
    for aid in arm_ids:
        sp = ARM_SPECS[aid]
        obs_s2.validate_sextuple_caller_guard(
            s3b_win, g4_core, s2_skirt, dataclasses.replace(s3_b3, **sp["s3"]), s1_win, obs_s2.G05S2Config(**sp["s2"]), par
        )

    t_cal = time.perf_counter()
    s3_par = {k: par[k] for k in par if k not in ("g04_s3", "g05_s1")}
    cals_g3 = par["g03_s2"].build_calibrations(s3_par)
    cal48_g4 = par["g04_s3"].calibrate_g04s3_zero_shot(par["g04_s2"].calibrate_g04s2_zero_shot(cals_g3["bank48"], cals_g3["cal48"], parents=s3_par))
    cal441_g4 = par["g04_s3"].calibrate_g04s3_zero_shot(par["g04_s2"].calibrate_g04s2_zero_shot(cals_g3["bank441"], cals_g3["cal441"], parents=s3_par))
    cal_pack = {"cal48_g4": cal48_g4, "cal441_g4": cal441_g4}
    print(f"[eval_g05_s2] Zero-shot calibrations built in {time.perf_counter()-t_cal:.2f}s (0 real audio)", flush=True)

    ev_g04 = _load_mod("eval_g04_dev_s2m", br / "benchmarks/G04/eval_g04_dev.py")
    mods = {
        "ev_g04": ev_g04,
        "ev_g03": _load_mod("eval_g03_dev_s2m", br / "benchmarks/G03/eval_g03_dev.py"),
        "ev_g02_s3b": _load_mod("eval_g02_s3b_s2m", br / "studies/G02_S3_dense_representation/eval_g02_s3b.py"),
        "ev_g02": _load_mod("eval_g02_dev_s2m", br / "benchmarks/G02/eval_g02_dev.py"),
        "ev_s2": _load_mod("eval_g02_s2_s2m", br / "studies/G02_S2_track_clustering/eval_g02_s2.py"),
        "helpers": _load_mod("g01_adapter_s2m", br / "benchmarks/G01/g01_s04_adapter.py"),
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

    exp_n_sha = 50 + (1 if include_sweep else 0) + (3 if include_shield else 0)
    assert len(tracked) == exp_n_sha, f"Expected exact {exp_n_sha} tracked SHAs (D-E078-3), got {len(tracked)}: {sorted(tracked)}"
    if include_shield and include_sweep:
        assert len(items) == 365, f"Expected 365 items with shield+sweep, got {len(items)}"

    # Reconstruct mr2_tb["F3_SKIRT"] per-item from verified Phase 0b NPZ (allow_pickle=False)
    mr2_tb_sk: Dict[str, Dict[str, Any]] = {}
    with np.load(tracked["p0b_oracle_npz"], allow_pickle=False) as z:
        for k in sorted(m for m in meta_store if m.startswith("G05_TB::")):
            aid = str(meta_store[k]["am"]["arrangement_id"])
            arr = z[f"{k}__mr_sk"]
            assert int(np.sum(~np.isfinite(arr))) == 0, f"Non-finite in {k}__mr_sk"
            mr2_tb_sk[aid] = ev_g05._score_oracle_matrix_g05(
                arr, meta_store[k]["clusters"], meta_store[k]["gt"], mods["ev_g02"].auroc_and_prauc, binary_only=True
            )

    items_sched = sorted(items, key=lambda d: (-int(bool(d["is_long"])), -float(d["dur_s"]), d["key"]))
    items_ks = sorted(items, key=lambda d: d["key"])
    nw = max(1, min(int(args.workers), len(items_sched)))
    print(
        f"[eval_g05_s2] tag={run_tag} items={len(items)} workers={nw} arms={len(arm_ids)} "
        f"shield={include_shield} sweep={include_sweep} t15_cache={use_proxy_cache} shas={len(sha_pre)} C_free={c_free_pre}GB",
        flush=True,
    )

    ctx = mp.get_context("spawn")
    wq = ctx.Queue()
    for it in items_sched:
        wq.put(it)
    for _ in range(nw):
        wq.put(None)
    oq = ctx.Queue()
    procs = [
        ctx.Process(target=_worker_fn, args=(wid, str(ev_g05_p), str(s2_obs_p), cal_pack, arm_ids, use_proxy_cache, wq, oq))
        for wid in range(nw)
    ]
    for p in procs:
        p.start()
    raw_res, inits, wt = ev_g05._collect_stream(procs, oq, args.worker_timeout_s)
    print(
        f"[eval_g05_s2] workers done in {time.perf_counter()-t_all:.2f}s "
        f"(init max={max(inits):.1f}s, worker min/max={min(wt.values()):.1f}/{max(wt.values()):.1f}s)",
        flush=True,
    )

    f1_max_inv = max((float(v["f1_inv_delta"]) for v in raw_res.values()), default=0.0)
    e2g = par["g03_s2"].events_to_grid100

    arms_out: Dict[str, Any] = {}
    dur_stats_by_arm: Dict[str, Tuple[int, int, int, int]] = {}
    for aid in arm_ids:
        ar = ev_g05._score_arm_g05(aid, raw_res, items_ks, meta_store, ora_tb_sk, mr2_tb_sk, cls_map, mods)
        s2_dg, s1_dg = _aggregate_diags(aid, raw_res, items_ks)
        ar["s2_diag"] = s2_dg
        ar["s1_diag"] = s1_dg
        ar["n_proxy_cache_hits_all_items"] = int(s2_dg["proxy_hits_all_items"])
        rows_11 = [r for r in ar["g05_tb_per_item"] if r["arrangement_id"] != "g5d_12"]
        ar["all_11_no_g5d12_footnote"] = {
            "n": len(rows_11),
            "m50_snd": round(float(np.mean([r["m50_snd"] for r in rows_11])), 4) if rows_11 else None,
            "m100_snd": round(float(np.mean([r["m100_snd"] for r in rows_11])), 4) if rows_11 else None,
            "off50_snd": round(float(np.mean([r["off50_snd"] for r in rows_11])), 4) if rows_11 else None,
            "fr100_snd": round(float(np.mean([r["fr100_snd"] for r in rows_11])), 4) if rows_11 else None,
            "track_f1_snd": round(float(np.mean([r["track_f1_snd"] for r in rows_11])), 4) if rows_11 else None,
        }
        ar["watched_controls"] = {
            r["excerpt_id"]: r for r in ar["g05_ta_all_rows"]
            if r["excerpt_id"].startswith(WATCHED_TA_PREFIXES)
        }
        if include_shield:
            ar["shield_rest_by_suite"] = _compute_shield_rest_by_suite(aid, raw_res, items_ks, meta_store, ev_g04, e2g)
        else:
            ar["shield_rest_by_suite"] = {}
        ov_all = np_all = sh40_all = 0
        for it in items_ks:
            ev = raw_res[it["key"]]["events"].get(aid, [])
            ov, npd, sh40 = ev_g04._same_pitch_overlaps_and_dur(ev)
            ov_all += ov; np_all += npd; sh40_all += sh40
        ar["same_pitch_overlaps_all_items"] = ov_all
        ar["nonpos_dur_all_items"] = np_all
        ar["short_lt_40ms_all_items"] = sh40_all
        arm_nf = int(ev_g04._check_nonfinite(ar))
        dur_stats_by_arm[aid] = (ov_all, np_all, sh40_all, arm_nf)
        arms_out[aid] = ar

    b3_ref_arm = s1b_res["arms"]["s1_0_b3_parity"]
    s1b_ref_arm = arms_out.get("s2_0_s1_parity", s1b_res["arms"]["s1b_a1b_a2a_a3"])
    for aid in arm_ids:
        ov_all, np_all, sh40_all, arm_nf = dur_stats_by_arm[aid]
        arms_out[aid]["safety_gates"] = _evaluate_safety_gates(
            arms_out[aid], b3_ref_arm, s1b_ref_arm, ov_all, np_all, sh40_all, arm_nf, f1_max_inv, include_shield, include_sweep
        )

    parity: Dict[str, Any] = {}
    if "s2_0_s1_parity" in arms_out:
        parity = _check_parity_vs_s1b(raw_res, arms_out["s2_0_s1_parity"], s1b_res, s1b_evs, include_shield, include_sweep)

    # Paired stats on G05 TB (12)
    paired: Dict[str, Any] = {}
    g5_aids = sorted(meta_store[k]["am"]["arrangement_id"] for k in meta_store if k.startswith("G05_TB::"))
    pairs: List[Tuple[str, str]] = []
    if "s2_0_s1_parity" in arms_out:
        for a in arm_ids:
            if a != "s2_0_s1_parity":
                pairs.append((a, "s2_0_s1_parity"))
    for aa, bb in (
        ("s2_a2b_hinge_mod", "s2_a2a_hinge_strict"),
        ("s2_a1_a2a", "s2_a2a_hinge_strict"),
        ("s2_a3c_d1d2_decoup", "s2_a3a_d1_decoup"),
        # G05-S2b head-to-head pairs (`E78-G2`, `D-E078-3`)
        ("s2b_a1a_a2b_postd15", "s2b_a1a_a2a_postd15"),
        ("s2b_a1a_a2b_postd15", "s2_a1a_b2_am_cd"),
        ("s2b_a1a_a2a_postd15", "s2_a1a_b2_am_cd"),
        ("s2b_a1a_a2b_postd15_a3b", "s2b_a1a_a2b_postd15"),
        ("s2b_a1a_a2b_postd15_a3b", "s2b_a1a_a3b"),
        ("s2b_a1a_a3b", "s2_a1a_b2_am_cd"),
    ):
        if aa in arms_out and bb in arms_out:
            pairs.append((aa, bb))
    for aa, bb in pairs:
        ma = {r["arrangement_id"]: r for r in arms_out[aa]["g05_tb_per_item"]}
        mb = {r["arrangement_id"]: r for r in arms_out[bb]["g05_tb_per_item"]}
        for mk in ("m50_snd", "m100_snd", "off50_snd", "off100_snd", "fr100_snd", "track_f1_snd"):
            paired[f"{aa}_vs_{bb}__{mk}"] = ev_g05._paired_stats_g05([ma[x][mk] for x in g5_aids], [mb[x][mk] for x in g5_aids])

    sha_post = {k: ev_g05.sha256_file(p) for k, p in tracked.items()}
    assert sha_pre == sha_post, f"PRE != POST SHA mismatch: {[k for k in sha_pre if sha_pre[k] != sha_post[k]]}"
    _assert_seal_unopened(tracked["g05_seal_a"])
    _assert_seal_unopened(tracked["g05_seal_b"])
    c_free_post = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)

    payload: Dict[str, Any] = {
        "schema": "g05_s2_eval_results_v1",
        "run_tag": run_tag,
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": round(time.perf_counter() - t_all, 2),
        "workers": nw,
        "worker_times_s": {str(k): v for k, v in sorted(wt.items())},
        "arms_run": list(arm_ids),
        "arm_specs": {a: ARM_SPECS[a] for a in arm_ids},
        "include_shield": include_shield,
        "include_sweep": include_sweep,
        "t11_fe_readonly": True,
        "t15_proxy_cache_enabled": use_proxy_cache,
        "t15_proxy_cache_keyed_by_sig": True,
        "n_items": len(items),
        "blind_v5_queries_opened": 0,
        "retired_blind_queries": 0,
        "enrollment_files_touched": 0,
        "bank_files_touched": 0,
        "c_free_gb_pre": c_free_pre,
        "c_free_gb_post": c_free_post,
        "sha_pre_eq_post": True,
        "n_shas_verified": len(sha_post),
        "shas_verified": sha_post,
        "f1_max_inv_delta": f1_max_inv,
        "n_proxy_cache_hits_by_arm": {a: int(arms_out[a]["n_proxy_cache_hits"]) for a in arm_ids},
        "n_proxy_cache_hits_by_arm_all_items": {a: int(arms_out[a]["n_proxy_cache_hits_all_items"]) for a in arm_ids},
        "s2_0_parity_vs_s1b": parity,
        "paired_stats": paired,
        "arms": arms_out,
    }
    nf = int(ev_g04._check_nonfinite(payload))
    payload["nonfinite_count"] = nf
    assert nf == 0, f"Found {nf} non-finite values!"

    out_res.mkdir(parents=True, exist_ok=True)
    res_p = out_res / f"g05_{run_tag}_results.json"
    ev_p = out_res / f"g05_{run_tag}_events.json"
    res_sha = ev_g05.write_json_lf(res_p, payload)
    ev_dump = {
        k: {a: raw_res[k]["events"][a] for a in arm_ids if a in raw_res[k]["events"]}
        for k in sorted(raw_res) if k.startswith(("G05_TB::", "G05_TA::"))
    }
    ev_sha = ev_g05.write_json_lf(ev_p, ev_dump)

    print(f"\n[SAVED] {res_p} ({res_p.stat().st_size} B, sha={res_sha})", flush=True)
    print(f"[SAVED] {ev_p} ({ev_p.stat().st_size} B, sha={ev_sha})", flush=True)
    print(
        f"[PARITY s2_0 vs s1b_a1b_a2a_a3] ok={parity.get('ok')} keys={parity.get('n_keys_checked')} "
        f"ev_diffs={parity.get('n_event_diffs')} max_dt={parity.get('max_abs_dt')} "
        f"sub={parity.get('n_subdicts_equal')}/{parity.get('n_subdicts_checked')} s1d_diffs={parity.get('s1_diag_diffs')}",
        flush=True,
    )
    for a in arm_ids:
        ar = arms_out[a]
        s = ar["g05_tb_slices"]["all_12"]
        rf = ar["g05_tb_slices"]["short_med_rel_F"]
        sg = ar["safety_gates"]
        sw = ar["reverb_sweep"].get("rest_fp", -1) if include_sweep else -1
        hf = ar["s2_diag"]["counts_all_items"]["n_a2_hinge_fire"]
        m8o = ar["g05_ta_by_tier"]["M8"]["off50"]
        print(
            f"  {a:22s} M50={s['m50_snd']:.4f} Off50={s['off50_snd']:.4f} (relF={rf['off50_snd']:.4f}) "
            f"Off100={s['off100_snd']:.4f} Fr100={s['fr100_snd']:.4f} TF1={s['track_f1_snd']:.4f} "
            f"TA9={ar['g05_ta_macro_9']:.4f} M8off={m8o:.4f} sw={sw} pred={s['total_pred']} "
            f"hf={hf} safe={sg['n_hard_pass']}/{sg['n_hard_total']} fail={sg['failed_hard']}",
            flush=True,
        )
    if parity and (not parity["ok"]):
        raise AssertionError(f"s2_0_s1_parity FAILED against s1b_a1b_a2a_a3: {parity}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
