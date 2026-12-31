#!/usr/bin/env python3
"""`G05` Phase 0b Dev Baseline & Oracle Evaluator (`R71-Branch-G`, `dev` ONLY, Zero-Bank, CPU-Only).

Implements `benchmarks/G05/G05_CONTRACT.md v1.1` (`74fc4e11...`) §1, §2, §5 and
Entry 073 (`DIRECTOR_LOG.md:L4777-4892`):
- `0` `blind_v5` queries, `0` retired blind reads (`G01/G02/G03/G04`), `0` real audio enrolled,
  `0` `general_separator_bank` or `expansion_bank` reads during inference or grading.
- `sys.addaudithook` installed strictly inside `main()` (`allow_public_receipts=True`) and
  `_worker_fn()` (`allow_public_receipts=False`); pure import (`AST top_expr == []`).
- `allow_pickle=False` on every `np.load`; zero hardcoded private directory literals.
- `PRE == POST` SHA-256 pinning across all `10/10` frozen observer modules (`B1..G04_S3`),
  `G05` Phase 0 docs/builders, reused `G02/G04` evaluators, `G01..G04` public seal/retirement
  receipts, `eval_g05_dev.py`, and `G05` `dev` manifests (plus `g05` public seals when present,
  asserting `queries_opened == 0`).
- Evaluates `5` baseline passes (`b1`, `b2_c1v2`, `b2_no_async`, `f3_frame`, `b3`) with explicit
  quadruple caller guard (`WINNER_S3B_CFG` + `G04_S1_CORE_12` + `G04_S2_SKIRT` + `G04_S3_B2_B1`)
  and `proxy_cache=None` (exporting top-level `n_proxy_cache_hits == 0` for every arm), plus
  `4` open-loop frame oracles (`C0_B1`, `C1_v2`, `F3_FRAME`, `F3_SKIRT`) and `min_run >= 2`
  persistence-filtered oracles on `G05 Tier B dev (12)`.
- Computes ALL `G05_CONTRACT.md v1.1 §5.1` metrics (`m50..m250_snd`, `lag100/250_sgn_p10/50/90_ms`,
  `fr100_minus_m50_snd`, `ora_minus_m50_snd`, `same_pitch_gaps_le_200ms_{same_trk,cross_trk,total}`,
  `frac_dur_le_100ms`, `med/p90/max_dur_ms`, `off50_snd`, `off100_snd` [`onset_tol=0.100`,
  `off_tol=max(0.100, 0.20*gdur)`], `mean_k_active`, `idsw_per_tp_snd_{all,kge2}`, matching-tol
  `idsw_per_tp60_snd`, `r4_s7b_admit_rate`, `TA9` macro, all `23/23` controls incl. `M8_01..09`,
  multi-shift `R0_06/M8_07/M8_08`, and `35` slices = `34` core + `arch_1345_no_sfz`) and ALL
  `§5.2` paired statistical tests (sign test, paired-`t` + `d_z` + analytic `95%` CI, Wilcoxon
  `exact`/`approx`, and deterministic `B=10,000` percentile bootstrap `95%` CI, seed `20260509`).
- Writes strictly inside `--out-dir` (guarded under `R71-Branch-G/branch/`).
"""
from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
import queue
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import soundfile as sf
from scipy import stats

FS_WAV = 8388608.0
BOOT_SEED = 20260509
BOOT_B = 10000

REQUIRED_CONTROL_PREFIXES_23: Set[str] = {
    "M1_08", "M2_04", "M3_02", "M3_05", "M5_01", "M5_02",
    "M6_07", "M6_08", "M7_06", "M7_08", "M7_09", "M7_10",
    "R0_01", "R0_02", "R0_03", "R0_04", "R0_05", "R0_06",
    "M8_05", "M8_06", "M8_07", "M8_08", "M8_09",
}

FORBIDDEN_DEV: Tuple[str, ...] = (
    "custodian_" + "private",
    "general_separator_bank",
    "external_eval",
    "build_external_eval",
    "g01/tier_a_blind",
    "g01/tier_b",
    "g01/blind_eval",
    "tier_a_blind",
    "tier_b_blind",
    "tier_a_blind_v2",
    "tier_b_blind_v2",
    "blind_eval_g02_v2",
    "tier_a_blind_v3",
    "tier_b_blind_v3",
    "blind_eval_g03_v3",
    "tier_a_blind_v4",
    "tier_b_blind_v4",
    "blind_eval_g04_v4",
    "tier_a_blind_v5",
    "tier_b_blind_v5",
    "blind_eval_g05_v5",
    "blind_eval_s3b",
    "blind_v2",
    "blind_v3",
    "blind_v4",
    "blind_v5",
    "pairing.json",
    "composition.json",
    "waves.npz",
    "ab-lab",
    "immutable_export",
    "render_handoff",
    "run_song_pipeline",
    "vault_recovery",
    "rclone.conf",
    "seal_receipt",
    "retirement_receipt",
    "recount_receipt",
    "private_seal",
    "seal_private",
    "pre_grade_seal",
    "exclude_hashes",
    "expansion_bank",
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
)

EXPECTED_SHAS: Dict[str, str] = {
    "B1": "8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f",
    "S1b": "c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8",
    "S2b": "cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2",
    "S3a": "4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7",
    "S3b": "552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16",
    "G03_S1": "2b8cf03afd65beba31a51a29bf2be6030e4616b93d5e68516b10afa5603366e7",
    "G03_S2": "cf905d6e3500aee690847aa878335b3ae88919eb60bcf79e2214e5e13e661154",
    "G04_S1": "d5ca22ddf017f5e40de896f02565492bf56a0d4c20d3f860ca282586c024c5c7",
    "G04_S2": "0a5517d3266b8f571e697e57b73781ed83a30e0c53f8b68e5c1757973bf36eca",
    "G04_S3": "18acc5dff05902c0078efe1f26f4da688c7478ae2b7024c557bde4119afd7683",
    "G05_CONTRACT": "74fc4e110aa17d5ee39bc4bc6e497e1f522aa940bdb25ee2cf2a0a272bc95368",
    "G05_POOL_EXPANSION_PLAN": "e8c286e94167c4afb9a339712c83dd7c8bba0aaaa7d3acab7f46804e3974ea61",
    "build_g05_expansion": "c2585cf04f5598218d43c8e43fe84f58fd934b1fb81b09afeadc99861e7c64b1",
    "build_g05_tier_a": "7f1b5d2966580e4ebf8f80a76915902e49ee4ae58b7ba6dbe8bdc8d331a97f77",
    "build_g05_tier_b": "c7ac6d4b829ee2141b8ca5eb04b2828d0628b843163aac066e330c7ec152bd9d",
    "eval_g04_dev": "d8f47dbe1010577bf3b84ac0c16fcfcc845920363fd917cbe2d8fb65cc28d657",
    "eval_g03_dev": "c56b15d4d1bed6513aaa1fe4dd9d4d9f119557fb1c3bdbd9ea644194fafddc91",
    "eval_g02_s3b": "47de3c629643e742a8bec5f5bda8211fd53a5b0a6b62b30a395a6011aeb48388",
    "eval_g02_dev": "2f5c1a830ce4c774b8afe01a271c7da0e728f893a92b8601b000fd02d2327285",
    "eval_g02_s2": "132b26a0abb3a42a92750c86270cd8f864fb85e9f204b623cba393d5f810cdb8",
    "g01_adapter": "4eb9b9c255088620827ec3ed29fca6b3640ef3f2206af743974eac506ffd75e5",
    "g01_seal_a": "74c9d40aa8a4b4706b103c8744e4a85bb7cbf40f8c6d1c64fe9904c2fd026727",
    "g01_seal_b": "24427bda4645e8c10097268c15ed224a71dbf78373fb4c522093b595ace5196c",
    "g02_seal_a": "bd260e0814ee4dce4793196c2b07682575705e5256f0389babfa3331fc2dcfd4",
    "g02_seal_b": "ba0ea1ade7da6ddc60e3d9fa1cc825d1ff221d221542a3ba7c664a982a024299",
    "g02_ret": "f8a289ae8f5de5796b304a893dfbb5ea4dc6cc733e94600f887d2cb5e9702856",
    "g03_seal_a": "01a19524a99e461173547b5ee6febef08ce41a2e3644b6549e4b1daa60b09adb",
    "g03_seal_b": "242b17c407f7f5a76d424d1093357b892502ba4417276ac864195d2cf09a20c5",
    "g03_ret": "2436ed36700067a3a9f2140c58a5bb9da5f5a3d05038df7af218240464a02251",
    "g04_seal_a": "200141468cff3ae9510d5d7007d22b40801b3d1ac68fc7b4fc5dc4c2220f752d",
    "g04_seal_b": "082f1739a510128eed1b149bec49138c266f3a593f540a2d2b17ae49f5ae8754",
    "g04_ret": "81b2389cc41faf44512fde4145a998ee67ff7d969370aa530aae1488a17b44ac",
}

ALL_PASS_NAMES: Tuple[str, ...] = ("b1", "b2_c1v2", "b2_no_async", "f3_frame", "b3")


def _make_audit_hook(tag: str, allow_public_receipts: bool) -> Any:
    priv_tok = "custodian_" + "private"
    forb = FORBIDDEN_DEV

    _FS_EVS = (
        "open", "os.listdir", "os.scandir", "os.stat", "pathlib.Path.glob",
        "pathlib.Path.rglob", "glob.glob", "os.rename", "os.replace",
        "os.remove", "os.unlink", "os.link", "os.symlink",
    )

    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev in _FS_EVS:
            for a in args[:2]:
                if isinstance(a, (str, bytes, os.PathLike)):
                    s = os.fsdecode(a).replace("\\", "/").lower()
                    if allow_public_receipts and ev in ("open", "os.stat") and (priv_tok not in s):
                        if any(s.endswith(suf) for suf in ALLOWED_PUBLIC_RECEIPT_SUFFIXES):
                            continue
                    for bad in forb:
                        if bad in s:
                            raise PermissionError(f"[{tag}] Blocked {ev} on forbidden path token: {bad}")

    return _hook


def install_audit_guard(tag: str, allow_public_receipts: bool = False) -> None:
    sys.addaudithook(_make_audit_hook(tag, allow_public_receipts=allow_public_receipts))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_mod(name: str, p: Path) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(p))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {p}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def write_json_lf(p: Path, obj: Any) -> str:
    raw = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    p.write_bytes(raw)
    return sha256_file(p)


def build_and_assert_quadruple_b3_cfgs(obs_s3: Any, par: Dict[str, Any]) -> Tuple[Any, Any, Any, Any]:
    """Explicit quadruple caller guard for frozen champion `B3` (`arm5_g04_s3b_b2_b1_d15`)."""
    s3b_win = par["g03_s2"].make_winner_s3b_cfg(par["s3b"], use_s3a_c1=False, max_poly=8)
    g4_core = par["g04_s1"].G04S1Config(
        use_r1_plate=True, use_r1_v2=True, use_r2a_restrike=True,
        use_r2b_ii_anov=False, use_r3_swell=False,
        use_r4_async=False, use_r4_sub_only=False,
        max_poly=8, f1_variant="D15",
    )
    s2_cfg = par["g04_s2"].G04S2Config(family="f3kron", s2a_mode="skirt", use_c1=False, max_poly=8)
    s3_cfg = obs_s3.G04S3Config(
        extra_mode="none", causal_dict=False,
        forward_async_nov=True, use_b2_s7b_admit=True,
        use_b2_am_cd=False, use_d1_res_fullmix=False, use_d2_s8_flank_rescue=False,
        max_poly=8,
    )
    if any(x is None for x in (s3b_win, g4_core, s2_cfg, s3_cfg)):
        raise ValueError("Quadruple caller guard: None config forbidden")
    obs_s3.validate_triple_caller_guard(s3b_win, g4_core, s2_cfg, par["g04_s2"])
    if not isinstance(s3_cfg, obs_s3.G04S3Config):
        raise ValueError("Quadruple caller guard: s3_cfg must be G04S3Config")
    if bool(s3b_win.use_s3b2_lockout) or str(s3b_win.f1_variant) != "D15" or int(s3b_win.max_poly) != 8:
        raise ValueError("Quadruple caller guard: invalid WINNER_S3B_CFG")
    if not (g4_core.use_r1_plate and g4_core.use_r1_v2 and g4_core.use_r2a_restrike):
        raise ValueError("Quadruple caller guard: invalid G04_S1_CORE_12")
    if any((g4_core.use_r2b_ii_anov, g4_core.use_r3_swell, g4_core.use_r4_async, g4_core.use_r4_sub_only)):
        raise ValueError("Quadruple caller guard: extra G04_S1 flag set")
    if str(s2_cfg.family) != "f3kron" or str(s2_cfg.s2a_mode) != "skirt" or bool(s2_cfg.use_c1) or int(s2_cfg.max_poly) != 8:
        raise ValueError("Quadruple caller guard: invalid G04_S2_SKIRT")
    if str(s3_cfg.extra_mode) != "none" or bool(s3_cfg.causal_dict) or bool(s3_cfg.use_b2_am_cd):
        raise ValueError("Quadruple caller guard: invalid B3 extra/causal/am_cd")
    if bool(s3_cfg.use_d1_res_fullmix) or bool(s3_cfg.use_d2_s8_flank_rescue) or int(s3_cfg.max_poly) != 8:
        raise ValueError("Quadruple caller guard: invalid B3 d1/d2/max_poly")
    if not (s3_cfg.forward_async_nov and s3_cfg.use_b2_s7b_admit):
        raise ValueError("Quadruple caller guard: B3 requires forward_async_nov & use_b2_s7b_admit")
    return s3b_win, g4_core, s2_cfg, s3_cfg


# ---------------------------------------------------------------------------
# G05-specific metric helpers (`G05_CONTRACT.md v1.1 §5.1–§5.2`)
# ---------------------------------------------------------------------------
def _strip_events(evs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "pitch_midi": int(e["pitch_midi"]),
            "onset_s": float(e["onset_s"]),
            "offset_s": float(e["offset_s"]),
            "track_id": str(e.get("track_id", "track_1")),
        }
        for e in evs
    ]


def _notes_variant_g05(gt_notes: Sequence[Dict[str, Any]], mode: str) -> List[Dict[str, Any]]:
    """Extends `eval_g04_dev._notes_variant_g04` with `octave_doubled_0_p24` (`kp + 24 <= 108`)."""
    out: List[Dict[str, Any]] = []
    for n in gt_notes:
        kp = int(n["pitch_midi"])
        ks = int(n.get("sounding_pitch_midi", kp))
        sc = str(n.get("sounding_class", "faithful_0"))
        if mode == "raw":
            out.append(dict(n))
        elif mode == "snd":
            out.append({**n, "pitch_midi": ks})
        elif mode == "snd_dbl":
            out.append({**n, "pitch_midi": ks})
            if sc == "octave_doubled_0_m12" and kp - 12 >= 21:
                out.append({**n, "pitch_midi": kp - 12})
            elif sc == "octave_doubled_0_p12" and kp + 12 <= 108:
                out.append({**n, "pitch_midi": kp + 12})
            elif sc == "octave_doubled_0_m24" and kp - 24 >= 21:
                out.append({**n, "pitch_midi": kp - 24})
            elif sc == "octave_doubled_0_p24" and kp + 24 <= 108:
                out.append({**n, "pitch_midi": kp + 24})
        elif mode == "faithful_only":
            if sc == "faithful_0":
                out.append(dict(n))
        else:
            raise ValueError(mode)
    return out


def _active_sets_at_g05(gt_notes: Sequence[Dict[str, Any]], tc: float) -> Tuple[Set[int], Set[int], Set[int], Set[int]]:
    raw: Set[int] = set()
    snd: Set[int] = set()
    dbl: Set[int] = set()
    faith: Set[int] = set()
    for n in gt_notes:
        if float(n["onset_s"]) <= tc + 0.015 and float(n["offset_s"]) > tc + 0.030:
            kp = int(n["pitch_midi"])
            ks = int(n.get("sounding_pitch_midi", kp))
            sc = str(n.get("sounding_class", "faithful_0"))
            raw.add(kp)
            snd.add(ks)
            dbl.add(ks)
            if sc == "octave_doubled_0_m12" and kp - 12 >= 21:
                dbl.add(kp - 12)
            elif sc == "octave_doubled_0_p12" and kp + 12 <= 108:
                dbl.add(kp + 12)
            elif sc == "octave_doubled_0_m24" and kp - 24 >= 21:
                dbl.add(kp - 24)
            elif sc == "octave_doubled_0_p24" and kp + 24 <= 108:
                dbl.add(kp + 24)
            if sc == "faithful_0":
                faith.add(kp)
    return raw, snd, dbl, faith


def _score_oracle_matrix_g05(
    sc_mat: np.ndarray,
    clusters: Sequence[float],
    gt_notes: Sequence[Dict[str, Any]],
    auroc_fn: Any,
    binary_only: bool = False,
) -> Dict[str, Any]:
    counts = {m: [0, 0, 0, 0] for m in ("raw", "snd", "snd_dbl", "oct")}
    yt = {m: [] for m in ("raw", "snd", "snd_dbl")}
    ys = []
    f_tp = f_fn = 0
    for ci, tc in enumerate(clusters):
        sc = sc_mat[ci]
        pred = {21 + i for i in range(88) if sc[i] > 0.0}
        raw, snd, dbl, faith = _active_sets_at_g05(gt_notes, tc)
        for m, gset in (("raw", raw), ("snd", snd), ("snd_dbl", dbl)):
            tp = len(pred & gset)
            fp = len(pred - gset)
            fn = len(gset - pred)
            counts[m][0] += tp
            counts[m][1] += fp
            counts[m][2] += fn
            if pred == gset:
                counts[m][3] += 1
            if not binary_only:
                yt[m].append(np.array([1 if (21 + k) in gset else 0 for k in range(88)], dtype=np.int32))
        if not binary_only:
            ys.append(sc.astype(np.float64))
        p_pc = {p % 12 for p in pred}
        g_pc = {p % 12 for p in raw}
        counts["oct"][0] += len(p_pc & g_pc)
        counts["oct"][1] += len(p_pc - g_pc)
        counts["oct"][2] += len(g_pc - p_pc)
        if p_pc == g_pc:
            counts["oct"][3] += 1
        f_tp += len(pred & faith)
        f_fn += len(faith - pred)
    out: Dict[str, Any] = {"n_clusters": len(clusters)}
    ys_cat = np.concatenate(ys) if ys else np.zeros(0)
    for m in ("raw", "snd", "snd_dbl", "oct"):
        tp, fp, fn, ex = counts[m]
        p = tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
        r = tp / max(tp + fn, 1) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0
        d: Dict[str, Any] = {"tp": tp, "fp": fp, "fn": fn, "prec": round(p, 4), "rec": round(r, 4), "f1": round(f1, 4), "exact": round(ex / max(len(clusters), 1), 4)}
        if (not binary_only) and m != "oct" and ys:
            au, pr = auroc_fn(np.concatenate(yt[m]), ys_cat)
            d["auroc"] = round(float(au), 4)
            d["pr_auc"] = round(float(pr), 4)
        out[m] = d
    out["faithful_trk_rec"] = round(f_tp / max(f_tp + f_fn, 1), 4) if (f_tp + f_fn) > 0 else None
    out["faithful_trk_n"] = f_tp + f_fn
    return out


def _match_off_tol(
    gt_notes: Sequence[Dict[str, Any]],
    pred_events: Sequence[Dict[str, Any]],
    onset_tol_s: float = 0.100,
    off_tol_min_s: float = 0.100,
    off_tol_frac: float = 0.20,
) -> Dict[str, Any]:
    """MIREX-style 1-to-1 greedy pitch+onset+offset matcher with configurable `off_tol_min_s`."""
    pairs: List[Tuple[float, int, int]] = []
    for gi, g in enumerate(gt_notes):
        gp = int(g["pitch_midi"])
        gon = float(g["onset_s"])
        goff = float(g["offset_s"])
        off_tol = max(off_tol_min_s, off_tol_frac * max(0.0, goff - gon))
        for pi, p in enumerate(pred_events):
            if int(p["pitch_midi"]) != gp:
                continue
            don = abs(float(p["onset_s"]) - gon)
            if don > onset_tol_s + 1e-9:
                continue
            doff = abs(float(p["offset_s"]) - goff)
            if doff > off_tol + 1e-9:
                continue
            pairs.append((don + 0.5 * doff, gi, pi))
    pairs.sort(key=lambda x: x[0])
    ug: Set[int] = set()
    up: Set[int] = set()
    for _, gi, pi in pairs:
        if gi not in ug and pi not in up:
            ug.add(gi)
            up.add(pi)
    tp = len(up)
    fp = len(pred_events) - tp
    fn = len(gt_notes) - tp
    prec = tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
    rec = tp / max(tp + fn, 1) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "prec": prec, "rec": rec, "f1": f1}


def _lag_quantiles_ms(lags_ms: Sequence[float]) -> Dict[str, Optional[float]]:
    if not lags_ms:
        return {"p10": None, "p50": None, "p90": None}
    arr = np.asarray(lags_ms, dtype=np.float64)
    return {
        "p10": round(float(np.percentile(arr, 10.0)), 2),
        "p50": round(float(np.percentile(arr, 50.0)), 2),
        "p90": round(float(np.percentile(arr, 90.0)), 2),
    }


def _same_pitch_gaps_le_200ms(evs: Sequence[Dict[str, Any]]) -> Tuple[int, int, int]:
    """Strictly `0 <= next_on - prev_off <= 0.200 s` on consecutive same-pitch predicted events."""
    by_p: Dict[int, List[Tuple[float, float, str]]] = {}
    for e in evs:
        by_p.setdefault(int(e["pitch_midi"]), []).append(
            (float(e["onset_s"]), float(e["offset_s"]), str(e.get("track_id", "track_1")))
        )
    same = cross = 0
    for lst in by_p.values():
        lst.sort(key=lambda x: (x[0], x[1], x[2]))
        for i in range(len(lst) - 1):
            gap = lst[i + 1][0] - lst[i][1]
            if -1e-12 <= gap <= 0.200 + 1e-12:
                if lst[i][2] == lst[i + 1][2]:
                    same += 1
                else:
                    cross += 1
    return same, cross, same + cross


def _dur_profile(evs: Sequence[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    if not evs:
        return {"frac_dur_le_100ms": 0.0, "med_dur_ms": None, "p90_dur_ms": None, "max_dur_ms": None}
    durs_ms = np.asarray([max(0.0, float(e["offset_s"]) - float(e["onset_s"])) * 1000.0 for e in evs], dtype=np.float64)
    return {
        "frac_dur_le_100ms": round(float(np.mean(durs_ms <= 100.0 + 1e-9)), 4),
        "med_dur_ms": round(float(np.median(durs_ms)), 2),
        "p90_dur_ms": round(float(np.percentile(durs_ms, 90.0)), 2),
        "max_dur_ms": round(float(np.max(durs_ms)), 2),
    }


def _mean_k_active(gt_notes: Sequence[Dict[str, Any]], dur_s: float, hop_s: float = 0.10) -> float:
    """Mean simultaneous active GT tracks per active `0.10 s` frame midpoint (matches `Fr100`)."""
    nf = max(1, int(math.floor(dur_s / hop_s + 1e-12)))
    counts: List[int] = []
    for f in range(nf):
        tc = (f + 0.5) * hop_s
        act = {str(n.get("track_id", 0)) for n in gt_notes if float(n["onset_s"]) <= tc < float(n["offset_s"])}
        if act:
            counts.append(len(act))
    return round(float(np.mean(counts)), 4) if counts else 0.0


def _m8_06_bloom_fps(gt_notes: Sequence[Dict[str, Any]], pred_events: Sequence[Dict[str, Any]], tol_s: float = 0.050) -> Dict[str, int]:
    """Classify unmatched FPs on `M8_06` into `+12` oct, `+19/+31` twelfth, `+24` dbl-oct, and other."""
    pairs: List[Tuple[float, int, int]] = []
    for gi, g in enumerate(gt_notes):
        gp, gon = int(g["pitch_midi"]), float(g["onset_s"])
        for pi, p in enumerate(pred_events):
            if int(p["pitch_midi"]) == gp:
                err = abs(float(p["onset_s"]) - gon)
                if err <= tol_s + 1e-9:
                    pairs.append((err, gi, pi))
    pairs.sort()
    ug: Set[int] = set()
    up: Set[int] = set()
    for _, gi, pi in pairs:
        if gi not in ug and pi not in up:
            ug.add(gi)
            up.add(pi)
    oct_fp = tw_fp = dbl_fp = same_p_unm = other_fp = 0
    for pi, p in enumerate(pred_events):
        if pi in up:
            continue
        pp = int(p["pitch_midi"])
        pon = float(p["onset_s"])
        near = [int(g["pitch_midi"]) for g in gt_notes if float(g["onset_s"]) - 0.10 <= pon <= float(g["offset_s"]) + 0.25]
        if not near and gt_notes:
            # Nearest single GT note in time (avoids 38+24 == 43+19 shadowing when outside all note windows)
            g_near = min(gt_notes, key=lambda g: min(abs(pon - float(g["onset_s"])), abs(pon - float(g["offset_s"]))))
            near = [int(g_near["pitch_midi"])]
        diffs = {pp - gp for gp in near}
        if 0 in diffs:
            same_p_unm += 1
        elif 12 in diffs:
            oct_fp += 1
        elif 19 in diffs or 31 in diffs:
            tw_fp += 1
        elif 24 in diffs:
            dbl_fp += 1
        else:
            other_fp += 1
    return {
        "tp": len(up),
        "oct_halluc_ev": oct_fp,
        "twelfth_halluc_ev": tw_fp,
        "dbl_oct_halluc_ev": dbl_fp,
        "same_pitch_unmatched_ev": same_p_unm,
        "other_wrong_pitch_ev": other_fp,
    }


def _binom_ge(k: int, n: int) -> float:
    return sum(math.comb(n, i) for i in range(k, n + 1)) / float(1 << n)


def _binom_le(k: int, n: int) -> float:
    return sum(math.comb(n, i) for i in range(0, k + 1)) / float(1 << n)


def _paired_stats_g05(
    a_4dp: Sequence[float],
    b_4dp: Sequence[float],
    rng_seed: int = BOOT_SEED,
    n_boot: int = BOOT_B,
) -> Dict[str, Any]:
    """`G05_CONTRACT.md v1.1 §5.2` paired suite on stored 4-dp per-item scalars."""
    a = np.asarray(a_4dp, dtype=np.float64)
    b = np.asarray(b_4dp, dtype=np.float64)
    assert len(a) == len(b)
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(b)), "Non-finite input to _paired_stats_g05!"
    n = len(a)
    # [M-B1] Round differences to 12 dp (+ 0.0 clears -0.0) so IEEE-754 drift (e.g. 0.3-0.2 vs 0.4-0.3)
    # never corrupts Wilcoxon exact/approx tie ranking.
    d = np.round(a - b, 12) + 0.0
    md = round(float(np.mean(d)), 4) if n > 0 else None
    eps = 1e-12
    w = int(np.sum(d > eps))
    l = int(np.sum(d < -eps))
    t_cnt = n - w - l
    nz = w + l
    if nz == 0:
        sign = {"w": w, "t": t_cnt, "l": l, "p1_gt": None, "p2": None}
    else:
        p1 = _binom_ge(w, nz)
        p2 = min(1.0, 2.0 * min(p1, _binom_le(w, nz)))
        sign = {"w": w, "t": t_cnt, "l": l, "p1_gt": round(p1, 6), "p2": round(p2, 6)}

    # Paired-t + Cohen's d_z + analytic t 95% CI
    if n >= 2:
        sd = float(np.std(d, ddof=1))
        se = sd / math.sqrt(n)
        m_raw = float(np.mean(d))
        if sd > 1e-15:
            t_stat = m_raw / se
            dz = m_raw / sd
            p1_t = float(stats.t.sf(t_stat, df=n - 1))
            p2_t = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
            crit = float(stats.t.ppf(0.975, df=n - 1))
            pt = {
                "t": round(t_stat, 4), "df": n - 1,
                "p1_gt": round(p1_t, 6), "p2": round(p2_t, 6),
                "cohen_dz": round(dz, 4),
                "ci95_lo": round(m_raw - crit * se, 4),
                "ci95_hi": round(m_raw + crit * se, 4),
            }
        else:
            pt = {"t": None, "df": n - 1, "p1_gt": None, "p2": None, "cohen_dz": None, "ci95_lo": md, "ci95_hi": md}
    else:
        pt = {"t": None, "df": 0, "p1_gt": None, "p2": None, "cohen_dz": None, "ci95_lo": None, "ci95_hi": None}

    # Wilcoxon signed-rank (exact when 0 ties among nonzero |d|, else approx)
    d_nz = d[np.abs(d) > eps]
    if len(d_nz) >= 1:
        abs_r = np.round(np.abs(d_nz), 12)
        has_ties = len(np.unique(abs_r)) < len(abs_r)
        method = "approx" if has_ties else "exact"
        res2 = stats.wilcoxon(d_nz, zero_method="wilcox", alternative="two-sided", method=method)
        res1 = stats.wilcoxon(d_nz, zero_method="wilcox", alternative="greater", method=method)
        wilc = {
            "w": round(float(res2.statistic), 4),
            "p1_gt": round(float(res1.pvalue), 6),
            "p2": round(float(res2.pvalue), 6),
            "method_used": method,
            "n_nonzero": int(len(d_nz)),
        }
    else:
        wilc = {"w": None, "p1_gt": None, "p2": None, "method_used": "none", "n_nonzero": 0}

    # Deterministic percentile bootstrap 95% CI (B = 10,000, seed = 20260509)
    if n >= 1:
        rng = np.random.default_rng(rng_seed)
        idx = rng.integers(0, n, size=(n_boot, n))
        bm = np.mean(d[idx], axis=1)
        bci = {
            "ci95_lo": round(float(np.percentile(bm, 2.5)), 4),
            "ci95_hi": round(float(np.percentile(bm, 97.5)), 4),
            "n_boot": int(n_boot),
            "seed": int(rng_seed),
        }
    else:
        bci = {"ci95_lo": None, "ci95_hi": None, "n_boot": int(n_boot), "seed": int(rng_seed)}

    return {
        "n": n,
        "mean_diff_4dp": md,
        "sign_test": sign,
        "paired_t": pt,
        "wilcoxon": wilc,
        "bootstrap_ci95": bci,
    }


def _agg_tb_slice_g05(
    rows: Sequence[Dict[str, Any]],
    ora_map: Optional[Dict[str, Dict[str, Any]]],
    mr2_map: Optional[Dict[str, Dict[str, Any]]],
    ev_g04: Any,
) -> Dict[str, Any]:
    if not rows:
        return {"n": 0}

    def _m(k: str) -> Optional[float]:
        vs = [r[k] for r in rows if r.get(k) is not None]
        return round(float(np.mean(vs)), 4) if vs else None

    def _med(k: str) -> Optional[float]:
        vs = [r[k] for r in rows if r.get(k) is not None]
        return round(float(np.median(vs)), 4) if vs else None

    out = dict(ev_g04._agg_tb_slice_g04(rows, ora_map))
    m50s = [float(r["m50_snd"]) for r in rows]
    loo = [float(np.mean(m50s[:i] + m50s[i + 1:])) for i in range(len(m50s))] if len(m50s) >= 2 else m50s
    out["m50_snd_mean_of_4dp"] = round(float(np.mean(m50s)), 6)
    out["m50_snd_loo_med"] = round(float(np.median(loo)), 4) if loo else None
    for k in (
        "m150_snd", "m200_snd", "m250_snd", "off100_snd",
        "fr100_minus_m50_snd", "frac_dur_le_100ms", "mean_k_active",
    ):
        out[k] = _m(k)
    for k in (
        "lag100_sgn_p10_ms", "lag100_sgn_p50_ms", "lag100_sgn_p90_ms",
        "lag250_sgn_p10_ms", "lag250_sgn_p50_ms", "lag250_sgn_p90_ms",
        "med_dur_ms", "p90_dur_ms",
    ):
        out[k] = _med(k)
    md_vs = [r["max_dur_ms"] for r in rows if r.get("max_dur_ms") is not None]
    out["max_dur_ms"] = round(float(max(md_vs)), 2) if md_vs else None
    out["same_pitch_gaps_le_200ms_same_trk"] = int(sum(int(r["same_pitch_gaps_le_200ms_same_trk"]) for r in rows))
    out["same_pitch_gaps_le_200ms_cross_trk"] = int(sum(int(r["same_pitch_gaps_le_200ms_cross_trk"]) for r in rows))
    out["same_pitch_gaps_le_200ms_total"] = int(sum(int(r["same_pitch_gaps_le_200ms_total"]) for r in rows))
    out["m100_minus_m50_snd"] = round(float(out["m100_snd"]) - float(out["m50_snd"]), 4)
    out["oct_gap_50_sec_vs_snd"] = round(float(out["m50_oct_sec"]) - float(out["m50_snd"]), 4)
    out["oct_gap_50_sec_vs_raw"] = round(float(out["m50_oct_sec"]) - float(out["m50_raw"]), 4)

    sw_all = int(sum(int(r["id_switches_snd"]) for r in rows))
    tp50_all = int(sum(int(r["m50_snd_tp"]) for r in rows))
    tp60_all = int(sum(int(r["tp60_snd"]) for r in rows))
    out["total_tp60_snd"] = tp60_all
    out["idsw_per_tp_snd_all"] = round(sw_all / max(1, tp50_all), 4)
    out["idsw_per_tp60_snd"] = round(sw_all / max(1, tp60_all), 4)
    k2 = [r for r in rows if int(r["k_hat"]) >= 2]
    out["n_kge2"] = len(k2)
    if k2:
        sw2 = int(sum(int(r["id_switches_snd"]) for r in k2))
        tp2 = int(sum(int(r["m50_snd_tp"]) for r in k2))
        tp60_2 = int(sum(int(r["tp60_snd"]) for r in k2))
        out["idsw_per_tp_snd_kge2"] = round(sw2 / max(1, tp2), 4)
        out["idsw_per_tp60_snd_kge2"] = round(sw2 / max(1, tp60_2), 4)
        out["ari_snd_kge2"] = round(float(np.mean([float(r["ari_snd"]) for r in k2])), 4)
    else:
        out["idsw_per_tp_snd_kge2"] = None
        out["idsw_per_tp60_snd_kge2"] = None
        out["ari_snd_kge2"] = None

    if ora_map:
        os_pairs = [(float(ora_map[r["arrangement_id"]]["snd"]["f1"]), float(r["m50_snd"])) for r in rows if r["arrangement_id"] in ora_map]
        if os_pairs:
            out["ora_snd_f1_mean"] = round(float(np.mean([p[0] for p in os_pairs])), 4)
            out["ora_minus_m50_snd"] = round(float(np.mean([p[0] - p[1] for p in os_pairs])), 4)
    if mr2_map:
        ms_vals = [float(mr2_map[r["arrangement_id"]]["snd"]["f1"]) for r in rows if r["arrangement_id"] in mr2_map]
        if ms_vals and np.mean(ms_vals) > 0:
            ratios = [r["m50_snd"] / mr2_map[r["arrangement_id"]]["snd"]["f1"] for r in rows if mr2_map.get(r["arrangement_id"], {}).get("snd", {}).get("f1", 0) > 0]
            out["mr2_snd_f1_mean"] = round(float(np.mean(ms_vals)), 4)
            out["cap_own_mr2_snd_rom"] = round(float(out["m50_snd"]) / float(np.mean(ms_vals)), 4)
            out["cap_own_mr2_snd_mor"] = round(float(np.mean(ratios)), 4) if ratios else 0.0
        md_vals = [float(mr2_map[r["arrangement_id"]]["snd_dbl"]["f1"]) for r in rows if r["arrangement_id"] in mr2_map]
        if md_vals and np.mean(md_vals) > 0:
            ratios_d = [r["m50_snd_dbl"] / mr2_map[r["arrangement_id"]]["snd_dbl"]["f1"] for r in rows if mr2_map.get(r["arrangement_id"], {}).get("snd_dbl", {}).get("f1", 0) > 0]
            out["cap_own_mr2_snd_dbl_rom"] = round(float(out["m50_snd_dbl"]) / float(np.mean(md_vals)), 4)
            out["cap_own_mr2_snd_dbl_mor"] = round(float(np.mean(ratios_d)), 4) if ratios_d else 0.0

    adm_pairs = [(int(r["n_r4_s7b_admit"]), int(r["n_proxy_calls"])) for r in rows if r.get("n_r4_s7b_admit") is not None and r.get("n_proxy_calls") is not None]
    if adm_pairs:
        sa = sum(p[0] for p in adm_pairs)
        sc = sum(p[1] for p in adm_pairs)
        out["n_r4_s7b_admit"] = sa
        out["n_proxy_calls"] = sc
        out["r4_s7b_admit_rate"] = round(sa / max(1, sc), 6)
    return out


def _build_tb_slices_g05(
    rows: Sequence[Dict[str, Any]],
    ora_map: Optional[Dict[str, Dict[str, Any]]],
    mr2_map: Optional[Dict[str, Dict[str, Any]]],
    ev_g04: Any,
    all_key: str = "all_12",
) -> Dict[str, Any]:
    """Exact `35` slices (`34` core per `Contract §5.1` + `arch_1345_no_sfz` diagnostic companion)."""
    def _a(sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        return _agg_tb_slice_g05(sub, ora_map, mr2_map, ev_g04)

    sl: Dict[str, Any] = {
        all_key: _a(rows),
        "native_s0": _a([r for r in rows if r["is_native_s0"]]),
        "varispeed_s_ne0": _a([r for r in rows if not r["is_native_s0"]]),
        "vs_neg": _a([r for r in rows if int(r["shift_semis"]) < 0]),
        "vs_pos": _a([r for r in rows if int(r["shift_semis"]) > 0]),
        "faithful_mixes": _a([r for r in rows if r["is_faithful_mix"]]),
        "tight_pan": _a([r for r in rows if r["is_tight_pan"]]),
        "tight_pan_nat": _a([r for r in rows if r["is_tight_pan"] and r["is_native_s0"]]),
        "tight_pan_vs": _a([r for r in rows if r["is_tight_pan"] and not r["is_native_s0"]]),
        "short_med_rel_T": _a([r for r in rows if r.get("is_short_med_release") is True]),
        "short_med_rel_F": _a([r for r in rows if r.get("is_short_med_release") is False]),
        "crisp_rel80_T": _a([r for r in rows if r.get("is_crisp_release") is True]),
        "crisp_rel80_F": _a([r for r in rows if r.get("is_crisp_release") is False]),
        "crisp_atk_T": _a([r for r in rows if r.get("is_crisp_attack") is True]),
        "crisp_atk_F": _a([r for r in rows if r.get("is_crisp_attack") is False]),
        "nat_x_short_T": _a([r for r in rows if r["is_native_s0"] and r.get("is_short_med_release") is True]),
        "nat_x_short_F": _a([r for r in rows if r["is_native_s0"] and r.get("is_short_med_release") is False]),
        "vs_x_short_T": _a([r for r in rows if (not r["is_native_s0"]) and r.get("is_short_med_release") is True]),
        "vs_x_short_F": _a([r for r in rows if (not r["is_native_s0"]) and r.get("is_short_med_release") is False]),
        "2trk": _a([r for r in rows if int(r["n_tracks"]) == 2]),
        "3trk": _a([r for r in rows if int(r["n_tracks"]) == 3]),
        "4trk": _a([r for r in rows if int(r["n_tracks"]) == 4]),
    }
    for arch in range(1, 7):
        sl[f"arch_{arch}"] = _a([r for r in rows if int(r["archetype"]) == arch])
    # 4 (atk, rel) quadrants
    sl["atk_C_rel_S"] = _a([r for r in rows if r.get("is_crisp_attack") is True and r.get("is_short_med_release") is True])
    sl["atk_C_rel_L"] = _a([r for r in rows if r.get("is_crisp_attack") is True and r.get("is_short_med_release") is False])
    sl["atk_Sl_rel_S"] = _a([r for r in rows if r.get("is_crisp_attack") is False and r.get("is_short_med_release") is True])
    sl["atk_Sl_rel_L"] = _a([r for r in rows if r.get("is_crisp_attack") is False and r.get("is_short_med_release") is False])
    # Archetype groups + clean G04-comparison companion
    sl["arch_1345"] = _a([r for r in rows if int(r["archetype"]) in (1, 3, 4, 5)])
    sl["arch_26"] = _a([r for r in rows if int(r["archetype"]) in (2, 6)])
    sl["arch_1345_no_sfz"] = _a([r for r in rows if int(r["archetype"]) in (1, 3, 4, 5) and int(r.get("n_sfz_tracks", 0)) == 0])
    assert len(sl) == 35, f"Expected 35 G05 slices, got {len(sl)}"
    return sl


def _eval_minrun_oracle_mats_4(
    wav: np.ndarray, sr: int, clusters: Sequence[float],
    bb1: Any, cb1: Any, bs3: Any, cg3: Any, cg4: Any,
    b1: Any, s3a: Any, g03_s1: Any, obs_s3: Any,
    f3_frame_cfg: Any, s2_skirt_cfg: Any, s1_par: Dict[str, Any], par: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dur_total = len(wav) / float(sr)
    n_c = len(clusters)
    mr_b1 = np.zeros((n_c, 88), dtype=np.float32)
    mr_c1 = np.zeros((n_c, 88), dtype=np.float32)
    mr_f3 = np.zeros((n_c, 88), dtype=np.float32)
    mr_sk = np.zeros((n_c, 88), dtype=np.float32)
    for ci, tc in enumerate(clusters):
        t_nxt = clusters[ci + 1] if (ci + 1 < n_c) else dur_total
        t_lim = min(t_nxt - 0.005, dur_total - 0.01)
        ts = [tc + 0.020 * j for j in (1, 2, 3, 4) if tc + 0.020 * j <= t_lim + 1e-9]
        if len(ts) < 2:
            ts = [min(tc + 0.020, max(0.0, dur_total - 0.01)), min(tc + 0.040, max(0.0, dur_total - 0.01))]
            if ts[1] <= ts[0] + 1e-6:
                continue
        acts: Tuple[List[np.ndarray], ...] = ([], [], [], [])
        wb = (int(tc * sr), int(min(len(wav), t_nxt * sr))) if (t_nxt - tc) < 0.65 else None
        for t_j in ts:
            cs = np.array([int(round(t_j * sr))], dtype=np.int64)
            exb = bb1.extract(wav, centers_samp=cs, win_bounds=wb)
            _, sb, _ = b1.infer_frame_s3a(
                exb["V_mr"][0], exb["P_raw_db"][0], exb["TBCR_db"][0], exb["f_peak_h1"], cb1,
                h1_is_peak=exb["h1_is_peak"], mod_band_db=exb["mod_band_db"],
            )
            exs = bs3.extract(wav, centers_samp=cs, win_bounds=wb)
            _, s1c, _ = s3a.infer_frame_g02s3a(
                exs["V_mr"][0], exs["P_raw_db"][0], exs["TBCR_db"][0], exs["f_peak_h1"], cg3,
                h1_is_peak=exs["h1_is_peak"], mod_band_db=exs["mod_band_db"],
                cfg=s3a.DEFAULT_CFG, n_frames=1, t_span=0.0,
            )
            _, sf3, _ = g03_s1.infer_frame_g03s1(
                exs["V_mr"][0], exs["P_raw_db"][0], exs["TBCR_db"][0], exs["f_peak_h1"], cg3,
                cfg=f3_frame_cfg, h1_is_peak=exs["h1_is_peak"], mod_band_db=exs["mod_band_db"],
                n_frames=1, t_span=0.0, parents=s1_par, return_meta=False,
            )
            _, ssk, _ = obs_s3.infer_frame_g04s3(
                exs["V_mr"][0], exs["P_raw_db"][0], exs["TBCR_db"][0], exs["f_peak_h1"], cg4,
                s2_cfg=s2_skirt_cfg, f3_cfg=f3_frame_cfg,
                h1_is_peak=exs["h1_is_peak"], mod_band_db=exs["mod_band_db"],
                n_frames=1, t_span=0.0, parents=par, return_meta=False,
                extra_cands=None, async_novelty=None,
            )
            acts[0].append(sb > 0.0)
            acts[1].append(s1c > 0.0)
            acts[2].append(sf3 > 0.0)
            acts[3].append(ssk > 0.0)
        for out_m, al in zip((mr_b1, mr_c1, mr_f3, mr_sk), acts):
            ok = np.zeros(88, dtype=bool)
            for j in range(len(al) - 1):
                ok |= (al[j] & al[j + 1])
            out_m[ci] = ok.astype(np.float32)
    return mr_b1, mr_c1, mr_f3, mr_sk


def _worker_fn(
    wid: int,
    s3_obs_path: str,
    ev_g04_path: str,
    cal_pack: Dict[str, Any],
    run_passes: Sequence[str],
    run_minrun: bool,
    work_q: Any,
    out_q: Any,
) -> None:
    try:
        install_audit_guard(f"G05_DEV_W{wid}", allow_public_receipts=False)
        assert __debug__, "Worker MUST NOT run with -O!"
        t_init = time.perf_counter()
        obs_s3 = load_mod("g04_s3_obs_g5w", Path(s3_obs_path))
        ev_g04 = load_mod("eval_g04_dev_g5w", Path(ev_g04_path))
        par = obs_s3.load_parents(verify_sha=True)
        b1, s1b, s3a, s3b = par["b1"], par["s1b"], par["s3a"], par["s3b"]
        g03_s1, g03_s2, g04_s2 = par["g03_s1"], par["g03_s2"], par["g04_s2"]
        s1_par = {"b1": b1, "s3a": s3a}

        f3_frame_cfg = g03_s2.make_f3_frame_cfg(g03_s1, max_poly=8)
        assert f3_frame_cfg.use_a and f3_frame_cfg.use_b and f3_frame_cfg.use_c and f3_frame_cfg.use_c_fix1 and f3_frame_cfg.use_c_fix2
        assert (not f3_frame_cfg.use_c_hik) and (not f3_frame_cfg.use_d_og) and (not f3_frame_cfg.use_d) and (not f3_frame_cfg.use_d_tilt) and (not f3_frame_cfg.use_c1)
        cfg_b2 = g03_s2.G03S2Config(frame_mode="b2_c1v2", use_s2_d=False, max_poly=8)
        cfg_na = g03_s2.G03S2Config(frame_mode="s3a_no_async", use_s2_d=False, max_poly=8)
        cfg_fr = g03_s2.G03S2Config(frame_mode="f3", use_s2_d=False, max_poly=8)
        s3b_win, g4_core, s2_skirt_cfg, s3_b3_cfg = build_and_assert_quadruple_b3_cfgs(obs_s3, par)

        bank48_b1 = b1.MultiResParsevalBankS3(sr=48000)
        bank441_b1 = b1.MultiResParsevalBankS3(sr=44100)
        bank48_s3 = s3a.MultiResParsevalBankS3(sr=48000)
        bank441_s3 = s3a.MultiResParsevalBankS3(sr=44100)
        cal48_b1, cal441_b1 = cal_pack["cal48_b1"], cal_pack["cal441_b1"]
        cal48_g3, cal441_g3 = cal_pack["cal48_g3"], cal_pack["cal441_g3"]
        cal48_g4, cal441_g4 = cal_pack["cal48_g4"], cal_pack["cal441_g4"]
        N_B = int(b1.N_B)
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
            bb1, cb1 = (bank48_b1, cal48_b1) if sr == 48000 else (bank441_b1, cal441_b1)
            bs3, cg3, cg4 = (bank48_s3, cal48_g3, cal48_g4) if sr == 48000 else (bank441_s3, cal441_g3, cal441_g4)

            rec: Dict[str, Any] = {"events": {}, "diag": {}, "wall_s": {}, "f1_inv_delta": 0.0}
            need_cluster = not it["suite"].endswith("_SW")

            if "b1" in run_passes:
                t0 = time.perf_counter()
                ev_b1, _ = b1.track_notes_s3b(wav, bb1, cb1, return_frame_grid_100ms=False)
                rec["events"]["arm1_b1"] = _strip_events(ev_b1)
                rec["wall_s"]["b1"] = round(time.perf_counter() - t0, 2)

            need_fe = any(p in run_passes for p in ("b2_c1v2", "b2_no_async", "f3_frame", "b3"))
            if need_fe:
                fe = s1b.extract_bloch6_temporal_front_end(bs3, wav, hop_s=0.020)
                fe10 = s3b.extract_10ms_stereo_front_end(bs3, wav, b1._bloch6_from_z, N_B, hop_s=0.010)
                if "b2_c1v2" in run_passes:
                    t0 = time.perf_counter()
                    ev_b2, _, dg_b2 = g03_s2.run_g03s2_track(wav, bs3, cg3, cfg_b2, parents=par, fe_in=fe, fe10_in=fe10, return_grid=False)
                    if need_cluster:
                        cl, inv = g03_s2.cluster_events_s2b(wav, ev_b2, bs3, cg3, par, fe=fe, variants=("D15",))
                        rec["events"]["arm2_b2_c1v2_d15"] = _strip_events(cl["D15"])
                        rec["f1_inv_delta"] = max(rec["f1_inv_delta"], float(inv))
                    else:
                        rec["events"]["arm2_b2_c1v2_d15"] = _strip_events(ev_b2)
                    rec["diag"]["arm2_b2_c1v2_d15"] = {"proxy": {k: int(v) for k, v in dg_b2.get("proxy", {}).items() if isinstance(v, (int, np.integer)) and not isinstance(v, bool)}}
                    rec["wall_s"]["b2_c1v2"] = round(time.perf_counter() - t0, 2)

                if "b2_no_async" in run_passes:
                    t0 = time.perf_counter()
                    ev_na, _, dg_na = g03_s2.run_g03s2_track(wav, bs3, cg3, cfg_na, parents=par, fe_in=fe, fe10_in=fe10, return_grid=False)
                    if need_cluster:
                        cl, inv = g03_s2.cluster_events_s2b(wav, ev_na, bs3, cg3, par, fe=fe, variants=("D15",))
                        rec["events"]["arm2_b2_no_async_d15"] = _strip_events(cl["D15"])
                        rec["f1_inv_delta"] = max(rec["f1_inv_delta"], float(inv))
                    else:
                        rec["events"]["arm2_b2_no_async_d15"] = _strip_events(ev_na)
                    rec["diag"]["arm2_b2_no_async_d15"] = {"proxy": {k: int(v) for k, v in dg_na.get("proxy", {}).items() if isinstance(v, (int, np.integer)) and not isinstance(v, bool)}}
                    rec["wall_s"]["b2_no_async"] = round(time.perf_counter() - t0, 2)

                if "f3_frame" in run_passes:
                    t0 = time.perf_counter()
                    ev_fr, _, dg_fr = g03_s2.run_g03s2_track(wav, bs3, cg3, cfg_fr, parents=par, fe_in=fe, fe10_in=fe10, return_grid=False)
                    if need_cluster:
                        cl, inv = g03_s2.cluster_events_s2b(wav, ev_fr, bs3, cg3, par, fe=fe, variants=("D15",))
                        rec["events"]["arm3_g3s2_f3_frame_d15"] = _strip_events(cl["D15"])
                        rec["f1_inv_delta"] = max(rec["f1_inv_delta"], float(inv))
                    else:
                        rec["events"]["arm3_g3s2_f3_frame_d15"] = _strip_events(ev_fr)
                    rec["diag"]["arm3_g3s2_f3_frame_d15"] = {"proxy": {k: int(v) for k, v in dg_fr.get("proxy", {}).items() if isinstance(v, (int, np.integer)) and not isinstance(v, bool)}}
                    rec["wall_s"]["f3_frame"] = round(time.perf_counter() - t0, 2)

                if "b3" in run_passes:
                    t0 = time.perf_counter()
                    ev_b3, _, dg_b3 = obs_s3.run_g04s3_track(
                        wav, bs3, cg4, s2_cfg=s2_skirt_cfg, s3b_cfg=s3b_win, g4_cfg=g4_core, s3_cfg=s3_b3_cfg,
                        parents=par, fe_in=fe, fe10_in=fe10, return_grid=False,
                        proxy_cache=None, nmf_model_in=None,
                    )
                    assert int(dg_b3["proxy"].get("n_proxy_cache_hits", 0)) == 0, f"Unexpected proxy cache hit on b3 {key}!"
                    if need_cluster:
                        cl, inv = g04_s2.cluster_events_s2b(wav, ev_b3, bs3, cg4, par, fe=fe, variants=("D15",))
                        rec["events"]["arm5_g04_s3b_b2_b1_d15"] = _strip_events(cl["D15"])
                        rec["f1_inv_delta"] = max(rec["f1_inv_delta"], float(inv))
                    else:
                        rec["events"]["arm5_g04_s3b_b2_b1_d15"] = _strip_events(ev_b3)
                    rec["diag"]["arm5_g04_s3b_b2_b1_d15"] = {
                        "proxy": {k: int(v) for k, v in dg_b3["proxy"].items() if isinstance(v, (int, np.integer)) and not isinstance(v, bool)},
                        "tracker": {k: int(v) for k, v in dg_b3["tracker"].items() if isinstance(v, (int, np.integer)) and not isinstance(v, bool)},
                        "causality": str(dg_b3.get("causality", "")),
                    }
                    rec["wall_s"]["b3"] = round(time.perf_counter() - t0, 2)
                del fe, fe10

            clusters = it.get("clusters")
            if clusters is not None:
                t0 = time.perf_counter()
                frs_b1 = ev_g04._extract_oracle_frames(wav, sr, clusters, bb1)
                frs_s3 = ev_g04._extract_oracle_frames(wav, sr, clusters, bs3)
                dt = np.float64 if key in ("G05_TA::R0_01_scale_05x_3trk_plate", "G05_TA::R0_02_scale_20x_3trk_plate") else np.float32
                sc_b1 = np.zeros((len(clusters), 88), dtype=dt)
                sc_c1 = np.zeros((len(clusters), 88), dtype=dt)
                sc_f3 = np.zeros((len(clusters), 88), dtype=dt)
                sc_sk = np.zeros((len(clusters), 88), dtype=dt)
                for ci in range(len(clusters)):
                    fb = frs_b1[ci]
                    _, sb, _ = b1.infer_frame_s3a(
                        fb["v6"], fb["p_raw_db"], fb["tbcr_db"], fb["f_peak_h1"], cb1,
                        h1_is_peak=fb["h1_is_peak"], mod_band_db=fb["mod_band_db"],
                    )
                    sc_b1[ci] = sb.astype(dt)
                    fs = frs_s3[ci]
                    _, s1c, _ = s3a.infer_frame_g02s3a(
                        fs["v6"], fs["p_raw_db"], fs["tbcr_db"], fs["f_peak_h1"], cg3,
                        h1_is_peak=fs["h1_is_peak"], mod_band_db=fs["mod_band_db"],
                        cfg=s3a.DEFAULT_CFG, n_frames=fs["n_frames"], t_span=fs["t_span"],
                    )
                    sc_c1[ci] = s1c.astype(dt)
                    _, sf3, _ = g03_s1.infer_frame_g03s1(
                        fs["v6"], fs["p_raw_db"], fs["tbcr_db"], fs["f_peak_h1"], cg3,
                        cfg=f3_frame_cfg, h1_is_peak=fs["h1_is_peak"], mod_band_db=fs["mod_band_db"],
                        n_frames=fs["n_frames"], t_span=fs["t_span"], parents=s1_par, return_meta=False,
                    )
                    sc_f3[ci] = sf3.astype(dt)
                    _, ssk, _ = obs_s3.infer_frame_g04s3(
                        fs["v6"], fs["p_raw_db"], fs["tbcr_db"], fs["f_peak_h1"], cg4,
                        s2_cfg=s2_skirt_cfg, f3_cfg=f3_frame_cfg,
                        h1_is_peak=fs["h1_is_peak"], mod_band_db=fs["mod_band_db"],
                        n_frames=fs["n_frames"], t_span=fs["t_span"], parents=par, return_meta=False,
                        extra_cands=None, async_novelty=None,
                    )
                    sc_sk[ci] = ssk.astype(dt)
                rec["sc_b1"] = sc_b1
                rec["sc_c1"] = sc_c1
                rec["sc_f3"] = sc_f3
                rec["sc_sk"] = sc_sk
                if run_minrun and it.get("want_minrun") and len(clusters) > 0:
                    mb1, mc1, mf3, msk = _eval_minrun_oracle_mats_4(
                        wav, sr, clusters, bb1, cb1, bs3, cg3, cg4,
                        b1, s3a, g03_s1, obs_s3, f3_frame_cfg, s2_skirt_cfg, s1_par, par,
                    )
                    rec["mr_b1"] = mb1
                    rec["mr_c1"] = mc1
                    rec["mr_f3"] = mf3
                    rec["mr_sk"] = msk
                rec["wall_s"]["oracle"] = round(time.perf_counter() - t0, 2)

            assert rec["f1_inv_delta"] == 0.0, f"F1 invariance violation on {key}: {rec['f1_inv_delta']}"
            del wav
            n_done += 1
            out_q.put(("ITEM", wid, key, rec))
            if it["is_long"]:
                print(f"  [W{wid:02d}] #{n_done} {key} wall={rec['wall_s']}", flush=True)
        out_q.put(("DONE", wid, init_s, round(time.perf_counter() - t_work, 2)))
    except Exception:
        out_q.put(("ERR", wid, traceback.format_exc()))
        raise


def _collect_stream(procs: Sequence[Any], out_q: Any, timeout_s: float) -> Tuple[Dict[str, Dict[str, Any]], List[float], Dict[int, float]]:
    raw: Dict[str, Dict[str, Any]] = {}
    inits: List[float] = []
    wt: Dict[int, float] = {}
    done: Set[int] = set()
    nw = len(procs)
    deadline = time.perf_counter() + timeout_s
    while len(done) < nw:
        if time.perf_counter() > deadline:
            for p in procs:
                if p.is_alive():
                    p.terminate()
            raise TimeoutError(f"Workers timed out after {timeout_s}s; done={len(done)}/{nw}")
        try:
            msg = out_q.get(timeout=15.0)
            tag = msg[0]
            if tag == "ITEM":
                _, _, key, rec = msg
                raw[key] = rec
            elif tag == "DONE":
                _, wid, init_s, w_s = msg
                done.add(int(wid))
                inits.append(float(init_s))
                wt[int(wid)] = float(w_s)
            elif tag == "ERR":
                _, wid, tb = msg
                for p in procs:
                    if p.is_alive():
                        p.terminate()
                raise RuntimeError(f"Worker {wid} failed:\n{tb}")
        except queue.Empty:
            for wid, p in enumerate(procs):
                if wid not in done and not p.is_alive():
                    for pp in procs:
                        if pp.is_alive():
                            pp.terminate()
                    raise RuntimeError(f"Worker {wid} died unexpectedly with exitcode={p.exitcode}")
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0, f"Worker exited with code {p.exitcode}"
    return raw, inits, wt


def _build_catalog_g05(
    br: Path, root: Path, helpers: Any, ev_g04: Any, include_shield: bool, include_sweep: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Path]]:
    items: List[Dict[str, Any]] = []
    meta_store: Dict[str, Any] = {}
    mpaths: Dict[str, Path] = {}

    # 1. G05 Tier B dev (12)
    g5b_dir = br / "benchmarks" / "G05" / "tier_b_dev"
    g5b_mp = g5b_dir / "manifest.json"
    mpaths["g05_tb_dev_manifest"] = g5b_mp
    mb5 = json.loads(g5b_mp.read_text(encoding="utf-8"))
    assert mb5.get("split") == "dev", "G05 TB manifest must be split=='dev'!"
    for hdr in mb5["arrangements"]:
        slug = str(hdr["slug"])
        aid = str(hdr["arrangement_id"])
        am = json.loads((g5b_dir / "arrangements" / slug / "arrangement_meta.json").read_text(encoding="utf-8"))
        assert am.get("split") == "dev"
        gt = list(am["notes"])
        cl = ev_g04._clusters_from_notes(gt, 0.015)
        key = f"G05_TB::{aid}"
        items.append({
            "key": key, "suite": "G05_TB", "eid": aid, "sr": int(am["native_sr"]),
            "dur_s": float(am["duration_s"]), "scale": FS_WAV,
            "audio_abs": str((g5b_dir / am["audio_relpath"]).resolve()),
            "is_long": True, "clusters": cl, "want_minrun": True,
        })
        meta_store[key] = {"gt": gt, "am": am, "clusters": cl}
    assert sum(1 for x in items if x["suite"] == "G05_TB") == 12, "Expected 12 G05 TB dev mixes!"

    # 2. G05 Tier A dev (65)
    g5a_dir = br / "benchmarks" / "G05" / "tier_a_dev"
    g5a_mp = g5a_dir / "manifest.json"
    mpaths["g05_ta_dev_manifest"] = g5a_mp
    ma5 = json.loads(g5a_mp.read_text(encoding="utf-8"))
    assert ma5.get("split") == "dev", "G05 TA manifest must be split=='dev'!"
    for rec in ma5["records"]:
        eid = str(rec["excerpt_id"])
        gt = list(rec["notes"])
        cl = ev_g04._clusters_from_notes(gt, 0.008)
        key = f"G05_TA::{eid}"
        items.append({
            "key": key, "suite": "G05_TA", "eid": eid, "sr": int(rec.get("sample_rate", 48000)),
            "dur_s": float(rec["duration_s"]), "scale": 1.0,
            "audio_abs": str((g5a_dir / rec["audio_relpath"]).resolve()),
            "is_long": False, "clusters": cl, "want_minrun": False,
        })
        meta_store[key] = {"gt": gt, "rec": rec, "rest": list(rec.get("rest_windows_s", [])), "clusters": cl}
    g5_ta_recs = [meta_store[x["key"]]["rec"] for x in items if x["suite"] == "G05_TA"]
    assert len(g5_ta_recs) == 65, f"Expected 65 G05 TA dev excerpts, got {len(g5_ta_recs)}"
    ctrl_prefs = {"_".join(r["excerpt_id"].split("_")[:2]) for r in g5_ta_recs if r.get("is_control")}
    assert sum(1 for r in g5_ta_recs if r.get("is_control")) == 23 and ctrl_prefs == REQUIRED_CONTROL_PREFIXES_23

    # 3. G05 dev reverb sweep (72)
    if include_sweep:
        sw_dir = br / "benchmarks" / "G05" / "tier_a_dev_reverb_sweep"
        sw_mp = sw_dir / "manifest.json"
        mpaths["g05_sweep_manifest"] = sw_mp
        msw = json.loads(sw_mp.read_text(encoding="utf-8"))
        assert len(msw["records"]) == 72, f"Expected 72 G05 sweep records, got {len(msw['records'])}"
        for rec in msw["records"]:
            eid = str(rec["excerpt_id"])
            key = f"G05_SW::{eid}"
            items.append({
                "key": key, "suite": "G05_SW", "eid": eid, "sr": int(rec.get("sample_rate", 48000)),
                "dur_s": float(rec["duration_s"]), "scale": 1.0,
                "audio_abs": str((sw_dir / rec["audio_relpath"]).resolve()),
                "is_long": False, "clusters": None, "want_minrun": False,
            })
            meta_store[key] = {"gt": list(rec["notes"]), "rec": rec, "rest": list(rec.get("rest_windows_s", []))}

    # 4. Optional G04..G01 dev shield (30 prior TB mixes -> 42 total TB dev)
    if include_shield:
        sh_items, sh_meta, sh_mp = ev_g04._build_catalog(br, root, helpers, include_shield=True, include_sweep=False)
        for it in sh_items:
            it["clusters"] = None
            it["want_minrun"] = False
            items.append(it)
        meta_store.update(sh_meta)
        mpaths.update(sh_mp)

    return items, meta_store, mpaths


def _score_tb_item_g05(
    eid: str, am: Dict[str, Any], gt: Sequence[Dict[str, Any]], ev: Sequence[Dict[str, Any]],
    g100: np.ndarray, dg: Dict[str, Any], ev_g04: Any, ev_g03: Any, ev_g02: Any, ev_s2: Any, b1_m: Any,
) -> Tuple[Dict[str, Any], Dict[str, Tuple[int, int]]]:
    dur = float(am["duration_s"])
    gt_snd = _notes_variant_g05(gt, "snd")
    gt_dbl = _notes_variant_g05(gt, "snd_dbl")
    gt_f = _notes_variant_g05(gt, "faithful_only")
    m50_r = ev_g02.match_mirex_events(gt, ev, 0.050, False)
    m50_s = ev_g02.match_mirex_events(gt_snd, ev, 0.050, False)
    m50_d = ev_g02.match_mirex_events(gt_dbl, ev, 0.050, False)
    m50_o = ev_g03._match_oct_folded(gt, ev, 0.050)
    m100_s = ev_g02.match_mirex_events(gt_snd, ev, 0.100, False)
    m150_s = ev_g02.match_mirex_events(gt_snd, ev, 0.150, False)
    m200_s = ev_g02.match_mirex_events(gt_snd, ev, 0.200, False)
    m250_s = ev_g02.match_mirex_events(gt_snd, ev, 0.250, False)
    off50_s = ev_g02.match_mirex_events(gt_snd, ev, 0.050, True)
    off100_s = _match_off_tol(gt_snd, ev, 0.100, 0.100, 0.20)
    fr_s = b1_m._score_frame_grid_100ms(g100, gt_snd, hop_s=0.10)
    det_r = ev_s2.score_track_detailed(gt, ev, tol_s=0.060)
    det_s = ev_s2.score_track_detailed(gt_snd, ev, tol_s=0.060)
    r50_f = round(float(ev_g02.match_mirex_events(gt_f, ev, 0.050, False)["rec"]), 4) if gt_f else None
    lags50, sc_cnt = ev_g04._match_lags_and_sc(gt, ev, 0.050)
    lags100, _ = ev_g04._match_lags_and_sc(gt, ev, 0.100)
    lags250, _ = ev_g04._match_lags_and_sc(gt, ev, 0.250)
    q100 = _lag_quantiles_ms(lags100)
    q250 = _lag_quantiles_ms(lags250)
    g_same, g_cross, g_tot = _same_pitch_gaps_le_200ms(ev)
    dprof = _dur_profile(ev)
    m50_v = round(float(m50_s["f1"]), 4)
    fr_v = round(float(fr_s.get("frame_f1", 0.0)), 4)
    tp60 = int(det_s.get("n_matched", 0))
    idsw = int(det_s["id_switches"])
    tr_d = dg.get("tracker", {})
    pr_d = dg.get("proxy", {})
    n_adm = int(tr_d["n_r4_s7b_admit"]) if "n_r4_s7b_admit" in tr_d else None
    n_calls = int(pr_d["n_calls"]) if "n_calls" in pr_d else None
    row: Dict[str, Any] = {
        "arrangement_id": eid,
        "archetype": int(am["archetype"]),
        "shift_semis": int(am["shift_semis"]),
        "bpm": am["bpm"],
        "duration_s": dur,
        "n_tracks": int(am["n_tracks"]),
        "n_sfz_tracks": int(am.get("n_sfz_tracks", 0)),
        "mean_k_active": _mean_k_active(gt, dur),
        "is_faithful_mix": bool(am["n_faithful_tracks"] == am["n_tracks"]),
        "is_native_s0": bool(am["is_native_s0"]),
        "is_tight_pan": bool(am["is_tight_pan"]),
        "is_crisp_attack": bool(am["is_crisp_attack"]),
        "is_crisp_release": bool(am["is_crisp_release"]),
        "is_short_med_release": am.get("is_short_med_release"),
        "median_attack_lag_ms": am.get("median_attack_lag_ms"),
        "median_release_lag_ms": am.get("median_release_lag_ms"),
        "min_track_atk_ms": am.get("min_track_atk_ms"),
        "max_track_atk_ms": am.get("max_track_atk_ms"),
        "min_track_rel_ms": am.get("min_track_rel_ms"),
        "max_track_rel_ms": am.get("max_track_rel_ms"),
        "n_tracks_atk_obs": am.get("n_tracks_atk_obs"),
        "n_tracks_rel_obs": am.get("n_tracks_rel_obs"),
        "frac_tracks_slow_atk": am.get("frac_tracks_slow_atk"),
        "frac_tracks_rel_le_80": am.get("frac_tracks_rel_le_80"),
        "frac_tracks_slow_atk_of_obs": am.get("frac_tracks_slow_atk_of_obs"),
        "frac_tracks_rel_le_80_of_obs": am.get("frac_tracks_rel_le_80_of_obs"),
        "n_gt": len(gt),
        "n_pred": len(ev),
        "density": round(len(ev) / max(len(gt), 1), 3),
        "m50_raw": round(float(m50_r["f1"]), 4),
        "m50_snd": m50_v,
        "m50_snd_tp": int(m50_s["tp"]),
        "m50_snd_p": round(float(m50_s["prec"]), 4),
        "m50_snd_r": round(float(m50_s["rec"]), 4),
        "m50_snd_dbl": round(float(m50_d["f1"]), 4),
        "m50_oct_sec": m50_o["f1"],
        "r50_faithful_trk": r50_f,
        "m100_snd": round(float(m100_s["f1"]), 4),
        "m150_snd": round(float(m150_s["f1"]), 4),
        "m200_snd": round(float(m200_s["f1"]), 4),
        "m250_snd": round(float(m250_s["f1"]), 4),
        "off50_snd": round(float(off50_s["f1"]), 4),
        "off100_snd": round(float(off100_s["f1"]), 4),
        "fr100_snd": fr_v,
        "fr100_minus_m50_snd": round(fr_v - m50_v, 4),
        "track_f1_raw": det_r["track_f1"],
        "track_f1_snd": det_s["track_f1"],
        "id_switches_snd": idsw,
        "tp60_snd": tp60,
        "idsw_per_tp60_snd": round(idsw / max(1, tp60), 4),
        "ari_snd": det_s["ari"],
        "k_gt": int(det_s["k_gt"]),
        "k_hat": int(det_s["k_hat"]),
        "exact_k": int(det_s["exact_k"]),
        "lag50_abs_med_ms": round(float(np.median(np.abs(lags50))), 2) if lags50 else None,
        "lag50_signed_med_ms": round(float(np.median(lags50)), 2) if lags50 else None,
        "lag100_abs_med_ms": round(float(np.median(np.abs(lags100))), 2) if lags100 else None,
        "lag100_sgn_p10_ms": q100["p10"],
        "lag100_sgn_p50_ms": q100["p50"],
        "lag100_sgn_p90_ms": q100["p90"],
        "lag250_sgn_p10_ms": q250["p10"],
        "lag250_sgn_p50_ms": q250["p50"],
        "lag250_sgn_p90_ms": q250["p90"],
        "same_pitch_gaps_le_200ms_same_trk": g_same,
        "same_pitch_gaps_le_200ms_cross_trk": g_cross,
        "same_pitch_gaps_le_200ms_total": g_tot,
        **dprof,
        "n_r4_s7b_admit": n_adm,
        "n_proxy_calls": n_calls,
        "r4_s7b_admit_rate": round(n_adm / max(1, n_calls), 6) if (n_adm is not None and n_calls is not None) else None,
    }
    return row, sc_cnt


def _score_arm_g05(
    arm_id: str,
    raw_res: Dict[str, Dict[str, Any]],
    items: Sequence[Dict[str, Any]],
    meta_store: Dict[str, Any],
    ora_tb_map: Optional[Dict[str, Dict[str, Any]]],
    mr2_tb_map: Optional[Dict[str, Dict[str, Any]]],
    cls_map: Dict[Tuple[str, int], str],
    mods: Dict[str, Any],
) -> Dict[str, Any]:
    ev_g04, ev_g03, ev_g02_s3b, ev_g02, ev_s2 = mods["ev_g04"], mods["ev_g03"], mods["ev_g02_s3b"], mods["ev_g02"], mods["ev_s2"]
    g03_s2, b1_m, s3b_m, helpers = mods["g03_s2"], mods["b1_m"], mods["s3b_m"], mods["helpers"]
    e2g = g03_s2.events_to_grid100

    g5_ta_rows: List[Dict[str, Any]] = []
    g5_tb_rows: List[Dict[str, Any]] = []
    g5_sw_rows: List[Dict[str, Any]] = []
    g5_sc_tot: Dict[str, List[int]] = {}
    tot_ov = tot_nonpos = tot_short = 0
    tot_hits = tot_calls = tot_adm = 0
    has_adm = False
    r06_shifts: Dict[str, Dict[str, int]] = {}

    for it in items:
        key, suite, eid, dur = it["key"], it["suite"], it["eid"], float(it["dur_s"])
        if not suite.startswith("G05_") or arm_id not in raw_res[key]["events"]:
            continue
        ev = raw_res[key]["events"][arm_id]
        dg = raw_res[key]["diag"].get(arm_id, {})
        tot_hits += int(dg.get("proxy", {}).get("n_proxy_cache_hits", 0))
        tot_calls += int(dg.get("proxy", {}).get("n_calls", 0))
        if "n_r4_s7b_admit" in dg.get("tracker", {}):
            has_adm = True
            tot_adm += int(dg["tracker"]["n_r4_s7b_admit"])
        ov, np_d, sh_d = ev_g04._same_pitch_overlaps_and_dur(ev)
        tot_ov += ov; tot_nonpos += np_d; tot_short += sh_d
        g100 = e2g(ev, dur)
        gt = meta_store[key]["gt"]

        if suite == "G05_TB":
            row, sc_cnt = _score_tb_item_g05(eid, meta_store[key]["am"], gt, ev, g100, dg, ev_g04, ev_g03, ev_g02, ev_s2, b1_m)
            if ora_tb_map and eid in ora_tb_map:
                row["ora_minus_m50_snd"] = round(float(ora_tb_map[eid]["snd"]["f1"]) - float(row["m50_snd"]), 4)
            g5_tb_rows.append(row)
            for sc, (tp, tot) in sc_cnt.items():
                box = g5_sc_tot.setdefault(sc, [0, 0])
                box[0] += tp; box[1] += tot
        elif suite == "G05_TA":
            rec = meta_store[key]["rec"]
            m50 = ev_g02.match_mirex_events(gt, ev, 0.050, False)
            off50 = ev_g02.match_mirex_events(gt, ev, 0.050, True)
            off100 = _match_off_tol(gt, ev, 0.100, 0.100, 0.20)
            fr = b1_m._score_frame_grid_100ms(g100, gt, hop_s=0.10)
            det = ev_s2.score_track_detailed(gt, ev, tol_s=0.060)
            rfp, rtot = ev_g04._count_rest(g100, meta_store[key]["rest"])
            gs, gc, gtot = _same_pitch_gaps_le_200ms(ev)
            dp = _dur_profile(ev)
            extra: Dict[str, Any] = {}
            if eid in ("M6_07_ctrl_bright_single_no_oct", "M6_08_ctrl_solo_then_chord_no_oct", "M7_08_ctrl_single_pluck_no_oct_async"):
                extra.update(ev_g03._octave_hallucinations(gt, ev))
            elif eid in ("R0_06_trap_clack_and_tremolo", "M8_07_ctrl_r0_06_multishift_p1", "M8_08_ctrl_r0_06_multishift_m2"):
                ce = int(sum(1 for e in ev if e["onset_s"] < 1.0))
                te = int(sum(1 for e in ev if e["onset_s"] >= 1.0))
                extra["clack_ev"] = ce; extra["trem_ev"] = te
                r06_shifts[eid] = {"clack_ev": ce, "trem_ev": te}
            elif eid in ("M1_08_ctrl_2trk_mod_bed_only", "M7_10_ctrl_perc_bleed_sparse"):
                extra["fp_ev"] = int(m50["fp"])
            elif eid == "M7_06_ctrl_staccato_restrike_no_merge":
                gt_p = sorted({int(n["pitch_midi"]) for n in gt})
                extra["same_pitch_ev"] = int(sum(1 for e in ev if int(e["pitch_midi"]) in gt_p))
                extra["m50_tp"] = int(m50["tp"])
                extra["non_merge_ge5_tp"] = bool(extra["same_pitch_ev"] >= 5 and int(m50["tp"]) >= 5)
            elif eid in ("M8_01_slow_atk_2trk_60ms", "M8_02_slow_atk_2trk_120ms_plate"):
                l250, _ = ev_g04._match_lags_and_sc(gt, ev, 0.250)
                lq = _lag_quantiles_ms(l250)
                extra["m100"] = round(float(ev_g02.match_mirex_events(gt, ev, 0.100, False)["f1"]), 4)
                extra["m150"] = round(float(ev_g02.match_mirex_events(gt, ev, 0.150, False)["f1"]), 4)
                extra["m200"] = round(float(ev_g02.match_mirex_events(gt, ev, 0.200, False)["f1"]), 4)
                extra["m250"] = round(float(ev_g02.match_mirex_events(gt, ev, 0.250, False)["f1"]), 4)
                extra["lag250_sgn_p10_ms"] = lq["p10"]
                extra["lag250_sgn_p50_ms"] = lq["p50"]
                extra["lag250_sgn_p90_ms"] = lq["p90"]
            elif eid in ("M8_03_long_rel_onset_in_tail_400ms", "M8_04_long_rel_tightpan_3trk"):
                extra["m100"] = round(float(ev_g02.match_mirex_events(gt, ev, 0.100, False)["f1"]), 4)
                extra["density"] = round(len(ev) / max(len(gt), 1), 3)
            elif eid == "M8_06_ctrl_dry_fm_harm_bloom_no_oct":
                extra.update(_m8_06_bloom_fps(gt, ev, 0.050))
            elif eid == "M8_09_ctrl_2trk_simul_oct_double":
                hi_gt = [n for n in gt if int(n.get("track_id", 0)) == 1]
                lo_gt = [n for n in gt if int(n.get("track_id", 0)) == 0]
                m_hi = ev_g02.match_mirex_events(hi_gt, ev, 0.050, False)
                m_lo = ev_g02.match_mirex_events(lo_gt, ev, 0.050, False)
                extra["upper_oct_tp"] = int(m_hi["tp"])
                extra["upper_oct_rec"] = round(int(m_hi["tp"]) / max(1, len(hi_gt)), 4)
                extra["lower_tp"] = int(m_lo["tp"])
                extra["k_hat_eq_2"] = bool(int(det["k_hat"]) == 2)
            g5_ta_rows.append({
                "excerpt_id": eid, "tier": rec["tier"], "is_control": bool(rec.get("is_control", False)),
                "rest_class": rec.get("rest_class"), "rest_twin_group": rec.get("rest_twin_group"),
                "n_gt": len(gt), "n_pred": len(ev),
                "m50": round(float(m50["f1"]), 4), "off50": round(float(off50["f1"]), 4),
                "off100": round(float(off100["f1"]), 4),
                "fr100": round(float(fr.get("frame_f1", 0.0)), 4),
                "track_f1": det["track_f1"], "k_gt": int(det["k_gt"]), "k_hat": int(det["k_hat"]),
                "id_switches": int(det["id_switches"]), "rest_fp": rfp, "rest_tot": rtot,
                "same_pitch_gaps_le_200ms_same_trk": gs, "same_pitch_gaps_le_200ms_cross_trk": gc,
                "same_pitch_gaps_le_200ms_total": gtot, **dp, "extra": extra,
            })
        elif suite == "G05_SW":
            rec = meta_store[key]["rec"]
            rfp, rtot = ev_g04._count_rest(g100, meta_store[key]["rest"])
            m50 = ev_g02.match_mirex_events(gt, ev, 0.050, False)
            g5_sw_rows.append({
                "excerpt_id": eid, "template": str(rec["template"]), "shift_semis": int(rec["shift_semis"]),
                "wet_db": float(rec["wet_db"]), "rest_fp": rfp, "rest_tot": rtot,
                "m50": round(float(m50["f1"]), 4), "n_pred": len(ev),
            })

    g5_tb_slices = _build_tb_slices_g05(g5_tb_rows, ora_tb_map, mr2_tb_map, ev_g04, all_key="all_12") if g5_tb_rows else {}
    g5_sc_summary = {sc: {"tp": v[0], "n": v[1], "rec": round(v[0] / max(v[1], 1), 4)} for sc, v in sorted(g5_sc_tot.items())}
    g5_ta_by_tier: Dict[str, Any] = {}
    for tr in ("M1", "M2", "M3", "M4", "M4_DIAG", "M5", "M6", "M7", "M8", "R0"):
        sub = [r for r in g5_ta_rows if r["tier"] == tr]
        if sub:
            g5_ta_by_tier[tr] = {
                "n": len(sub),
                "m50": round(float(np.mean([r["m50"] for r in sub])), 4),
                "off50": round(float(np.mean([r["off50"] for r in sub])), 4),
                "off100": round(float(np.mean([r["off100"] for r in sub])), 4),
                "fr100": round(float(np.mean([r["fr100"] for r in sub])), 4),
                "track_f1": round(float(np.mean([r["track_f1"] for r in sub])), 4),
                "rest_fp": int(sum(r["rest_fp"] for r in sub)),
                "rest_tot": int(sum(r["rest_tot"] for r in sub)),
            }
    ta9_t = [t for t in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "R0") if t in g5_ta_by_tier]
    ta8_t = [t for t in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "R0") if t in g5_ta_by_tier]
    ta9 = round(float(np.mean([g5_ta_by_tier[t]["m50"] for t in ta9_t])), 4) if ta9_t else 0.0
    ta8 = round(float(np.mean([g5_ta_by_tier[t]["m50"] for t in ta8_t])), 4) if ta8_t else 0.0
    rest_dec = ev_g04._summarize_rest_decoupled(g5_ta_rows)

    k01, k02 = "G05_TA::R0_01_scale_05x_3trk_plate", "G05_TA::R0_02_scale_20x_3trk_plate"
    if k01 in raw_res and k02 in raw_res and arm_id in raw_res[k01]["events"] and arm_id in raw_res[k02]["events"]:
        r0_g05 = dict(ev_g04._r0_compare(raw_res[k01]["events"][arm_id], raw_res[k02]["events"][arm_id], s3b_m._ari))
        for fk in ("max_dt_on", "max_dt_off"):
            if isinstance(r0_g05.get(fk), float) and not math.isfinite(r0_g05[fk]):
                r0_g05[fk] = None
    else:
        r0_g05 = {}

    if g5_ta_rows:
        assert len(r06_shifts) == 3, f"Expected 3 R0_06 multishift items, got {sorted(r06_shifts)}"

    sw_summary: Dict[str, Any] = {}
    if g5_sw_rows:
        by_tw: Dict[str, List[int]] = {}
        by_tm: Dict[str, List[int]] = {}
        for r in g5_sw_rows:
            tk = f"{r['template']}@{r['wet_db']:+.0f}dB"
            b = by_tw.setdefault(tk, [0, 0, 0, 0])
            b[0] += r["rest_fp"]; b[1] += r["rest_tot"]; b[2] += int(r["rest_fp"] > 0); b[3] += 1
            bt = by_tm.setdefault(str(r["template"]), [0, 0, 0, 0])
            bt[0] += r["rest_fp"]; bt[1] += r["rest_tot"]; bt[2] += int(r["rest_fp"] > 0); bt[3] += 1
        sw_summary = {
            "n_items": len(g5_sw_rows),
            "rest_fp": int(sum(r["rest_fp"] for r in g5_sw_rows)),
            "rest_tot": int(sum(r["rest_tot"] for r in g5_sw_rows)),
            "n_items_with_fp": int(sum(1 for r in g5_sw_rows if r["rest_fp"] > 0)),
            "by_template": {k: {"fp": v[0], "tot": v[1], "items_fp": f"{v[2]}/{v[3]}"} for k, v in sorted(by_tm.items())},
            "by_template_wet": {k: {"fp": v[0], "tot": v[1], "items_fp": f"{v[2]}/{v[3]}"} for k, v in sorted(by_tw.items())},
            "failing_items": [r for r in g5_sw_rows if r["rest_fp"] > 0],
        }

    # Optional prior shield via ev_g04._score_arm
    shield_out: Dict[str, Any] = {}
    if any(not it["suite"].startswith("G05_") for it in items):
        sh_its = [it for it in items if not it["suite"].startswith("G05_")]
        sc4 = ev_g04._score_arm(arm_id, raw_res, sh_its, meta_store, None, cls_map, g03_s2, ev_g03, ev_g02_s3b, ev_g02, ev_s2, b1_m, s3b_m, helpers)
        shield_out = dict(sc4["shield"])
        if sc4["g04_tb_per_item"]:
            shield_out["g04_tb"] = {"all_8": sc4["g04_tb_slices"]["all_8"]}
        if sc4["g04_ta_all_rows"]:
            shield_out["g04_ta"] = {"ta8": sc4["g04_ta_macro_8"], "rest": sc4["g04_ta_rest"]}
        if sc4.get("r0_scale_inv_g04"):
            r04 = dict(sc4["r0_scale_inv_g04"])
            for fk in ("max_dt_on", "max_dt_off"):
                if isinstance(r04.get(fk), float) and not math.isfinite(r04[fk]):
                    r04[fk] = None
            shield_out["r0_scale_inv_g04"] = r04

    key_ctrls = {
        r["excerpt_id"]: r for r in g5_ta_rows
        if r["is_control"] or r["tier"] in ("M7", "M8") or r["excerpt_id"].startswith(("M4_02", "M4_03", "M4_05", "M6_05", "M6_06"))
    }
    return {
        "n_proxy_cache_hits": int(tot_hits),
        "n_proxy_calls": int(tot_calls),
        "n_r4_s7b_admit": int(tot_adm) if has_adm else None,
        "r4_s7b_admit_rate": round(tot_adm / max(1, tot_calls), 6) if has_adm else None,
        "g05_tb_slices": g5_tb_slices,
        "g05_tb_per_item": g5_tb_rows,
        "g05_tb_sounding_class": g5_sc_summary,
        "g05_ta_macro_9": ta9,
        "g05_ta_macro_8_compat": ta8,
        "g05_ta_by_tier": g5_ta_by_tier,
        "g05_ta_rest": rest_dec,
        "g05_ta_m8_rows": [r for r in g5_ta_rows if r["tier"] == "M8"],
        "r0_06_multishift": {
            "shifts": r06_shifts,
            "max_clack_ev": max((v["clack_ev"] for v in r06_shifts.values()), default=0),
            "max_trem_ev": max((v["trem_ev"] for v in r06_shifts.values()), default=0),
        },
        "g05_ta_key_ctrls": key_ctrls,
        "g05_ta_all_rows": g5_ta_rows,
        "r0_scale_inv_g05": r0_g05,
        "reverb_sweep": sw_summary,
        "shield": shield_out,
        "same_pitch_overlaps": tot_ov,
        "nonpos_dur": tot_nonpos,
        "short_lt_40ms": tot_short,
    }


def _tracked_paths(br: Path, self_p: Path) -> Dict[str, Path]:
    d = {
        "eval_g05_dev": self_p,
        "B1": br / "studies/G01_S3_unified_tracker/g01_s3_observer.py",
        "S1b": br / "studies/G02_S1_residual_tracker/g02_s1_observer.py",
        "S2b": br / "studies/G02_S2_track_clustering/g02_s2_clusterer.py",
        "S3a": br / "studies/G02_S3_dense_representation/g02_s3_observer.py",
        "S3b": br / "studies/G02_S3_dense_representation/g02_s3b_observer.py",
        "G03_S1": br / "studies/G03_F3_representation/g03_s1_observer.py",
        "G03_S2": br / "studies/G03_F3_representation/g03_s2_observer.py",
        "G04_S1": br / "studies/G04_S1_tracker_chassis/g04_s1_observer.py",
        "G04_S2": br / "studies/G04_S2_representation/g04_s2_observer.py",
        "G04_S3": br / "studies/G04_S3_integration/g04_s3_observer.py",
        "G05_CONTRACT": br / "benchmarks/G05/G05_CONTRACT.md",
        "G05_POOL_EXPANSION_PLAN": br / "benchmarks/G05/G05_POOL_EXPANSION_PLAN.md",
        "build_g05_expansion": br / "benchmarks/G05/build_g05_expansion.py",
        "build_g05_tier_a": br / "benchmarks/G05/build_g05_tier_a.py",
        "build_g05_tier_b": br / "benchmarks/G05/build_g05_tier_b.py",
        "eval_g04_dev": br / "benchmarks/G04/eval_g04_dev.py",
        "eval_g03_dev": br / "benchmarks/G03/eval_g03_dev.py",
        "eval_g02_s3b": br / "studies/G02_S3_dense_representation/eval_g02_s3b.py",
        "eval_g02_dev": br / "benchmarks/G02/eval_g02_dev.py",
        "eval_g02_s2": br / "studies/G02_S2_track_clustering/eval_g02_s2.py",
        "g01_adapter": br / "benchmarks/G01/g01_s04_adapter.py",
        "g01_seal_a": br / "benchmarks/G01/tier_a_blind_seal_receipt.json",
        "g01_seal_b": br / "benchmarks/G01/tier_b_seal_receipt.json",
        "g02_seal_a": br / "benchmarks/G02/tier_a_g02_blind_seal_receipt.json",
        "g02_seal_b": br / "benchmarks/G02/tier_b_g02_blind_seal_receipt.json",
        "g02_ret": br / "studies/G02_S3_dense_representation/blind_eval_g02_v2/blind_v2_retirement_receipt.json",
        "g03_seal_a": br / "benchmarks/G03/tier_a_g03_blind_seal_receipt.json",
        "g03_seal_b": br / "benchmarks/G03/tier_b_g03_blind_seal_receipt.json",
        "g03_ret": br / "studies/G03_F3_representation/blind_eval_g03_v3/blind_v3_retirement_receipt.json",
        "g04_seal_a": br / "benchmarks/G04/tier_a_g04_blind_seal_receipt.json",
        "g04_seal_b": br / "benchmarks/G04/tier_b_g04_blind_seal_receipt.json",
        "g04_ret": br / "studies/G04_S3_integration/blind_eval_g04_v4/blind_v4_retirement_receipt.json",
    }
    return d


def run_selftest(br: Path, self_p: Path) -> int:
    assert __debug__, "Selftest must NOT run with -O!"
    # 1. Pure AST check (no top-level expressions except module docstring)
    tree = ast.parse(self_p.read_text(encoding="utf-8"))
    top_expr = [
        n for i, n in enumerate(tree.body)
        if isinstance(n, ast.Expr) and not (i == 0 and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))
    ]
    assert top_expr == [], f"Non-docstring top-level expressions: {top_expr}"

    # 2. Audit hook negative & allowlist tests (without mutating global hook)
    hm = _make_audit_hook("T_MAIN", allow_public_receipts=True)
    hw = _make_audit_hook("T_WORK", allow_public_receipts=False)
    for bad in ("x/tier_b_blind_v5/m.json", "x/blind_eval_g04_v4/r.json", "x/" + "custodian_" + "private/a", "x/general_separator_bank/b", "x/external_eval/c"):
        for h in (hm, hw):
            try:
                h("open", (bad,))
                raise AssertionError(f"Hook failed to block {bad}")
            except PermissionError:
                pass
    pub = "/benchmarks/g04/tier_a_g04_blind_seal_receipt.json"
    hm("open", (pub,))
    try:
        hw("open", (pub,))
        raise AssertionError("Worker hook allowed public receipt!")
    except PermissionError:
        pass
    try:
        hm("open", ("/" + "custodian_" + "private" + pub,))
        raise AssertionError("Main hook allowed private-prefixed receipt!")
    except PermissionError:
        pass

    # 3. Metric unit tests
    evs = [
        {"pitch_midi": 60, "onset_s": 0.0, "offset_s": 0.10, "track_id": "t1"},
        {"pitch_midi": 60, "onset_s": 0.25, "offset_s": 0.40, "track_id": "t1"},  # same gap 0.15
        {"pitch_midi": 60, "onset_s": 0.60, "offset_s": 0.65, "track_id": "t2"},  # cross gap 0.20 (inclusive)
        {"pitch_midi": 60, "onset_s": 0.90, "offset_s": 1.00, "track_id": "t2"},  # gap 0.25 (excluded)
    ]
    assert _same_pitch_gaps_le_200ms(evs) == (1, 1, 2), _same_pitch_gaps_le_200ms(evs)
    assert _mean_k_active([{"onset_s": 0.0, "offset_s": 0.2, "track_id": 0}, {"onset_s": 0.1, "offset_s": 0.2, "track_id": 1}], 0.3) == 1.5
    gt6 = [{"pitch_midi": 40, "onset_s": 0.1, "offset_s": 0.6}]
    ev6 = [
        {"pitch_midi": 40, "onset_s": 0.11, "offset_s": 0.5},
        {"pitch_midi": 52, "onset_s": 0.16, "offset_s": 0.4},
        {"pitch_midi": 59, "onset_s": 0.16, "offset_s": 0.4},
        {"pitch_midi": 64, "onset_s": 0.16, "offset_s": 0.4},
        {"pitch_midi": 47, "onset_s": 0.16, "offset_s": 0.4},
    ]
    assert _m8_06_bloom_fps(gt6, ev6) == {"tp": 1, "oct_halluc_ev": 1, "twelfth_halluc_ev": 1, "dbl_oct_halluc_ev": 1, "same_pitch_unmatched_ev": 0, "other_wrong_pitch_ev": 1}
    assert _match_off_tol(gt6, [{"pitch_midi": 40, "onset_s": 0.18, "offset_s": 0.69}])["tp"] == 1
    assert _match_off_tol(gt6, [{"pitch_midi": 40, "onset_s": 0.18, "offset_s": 0.75}])["tp"] == 0

    # 4. Paired stats exact vs approx, IEEE-754 symmetric-tie regression ([M-B1]), & deterministic bootstrap
    ps_ex = _paired_stats_g05([0.3, 0.4, 0.5, 0.6, 0.7, 0.8], [0.29, 0.37, 0.45, 0.52, 0.60, 0.65])
    assert ps_ex["wilcoxon"]["method_used"] == "exact" and ps_ex["paired_t"]["df"] == 5
    ps_ti = _paired_stats_g05([0.3, 0.4, 0.5, 0.6], [0.2, 0.3, 0.4, 0.6])
    assert ps_ti["wilcoxon"]["method_used"] == "approx" and ps_ti["sign_test"]["t"] == 1
    ps_sym = _paired_stats_g05([0.3, 0.1] * 3, [0.2] * 6)
    assert ps_sym["wilcoxon"]["w"] == 10.5 and ps_sym["wilcoxon"]["p2"] == 1.0, ps_sym["wilcoxon"]

    # 5. 35 slices & SHA pins & B3 quadruple caller guard
    ev_g04 = load_mod("eval_g04_dev_st", br / "benchmarks/G04/eval_g04_dev.py")
    dummy_row = {
        "arrangement_id": "g5d_01", "archetype": 1, "shift_semis": 0, "n_tracks": 2, "n_sfz_tracks": 0,
        "mean_k_active": 1.5, "is_faithful_mix": True, "is_native_s0": True, "is_tight_pan": False,
        "is_crisp_attack": True, "is_crisp_release": True, "is_short_med_release": True,
        "n_gt": 10, "n_pred": 10, "density": 1.0, "m50_raw": 0.5, "m50_snd": 0.5, "m50_snd_tp": 5,
        "m50_snd_p": 0.5, "m50_snd_r": 0.5, "m50_snd_dbl": 0.5, "m50_oct_sec": 0.5, "r50_faithful_trk": 0.5,
        "m100_snd": 0.5, "m150_snd": 0.5, "m200_snd": 0.5, "m250_snd": 0.5, "off50_snd": 0.2, "off100_snd": 0.3,
        "fr100_snd": 0.6, "fr100_minus_m50_snd": 0.1, "track_f1_raw": 0.5, "track_f1_snd": 0.5,
        "id_switches_snd": 1, "tp60_snd": 5, "ari_snd": 0.5, "k_gt": 2, "k_hat": 2, "exact_k": 1,
        "lag50_abs_med_ms": 5.0, "lag50_signed_med_ms": 2.0, "lag100_abs_med_ms": 5.0,
        "lag100_sgn_p10_ms": 0.0, "lag100_sgn_p50_ms": 2.0, "lag100_sgn_p90_ms": 5.0,
        "lag250_sgn_p10_ms": 0.0, "lag250_sgn_p50_ms": 2.0, "lag250_sgn_p90_ms": 5.0,
        "same_pitch_gaps_le_200ms_same_trk": 0, "same_pitch_gaps_le_200ms_cross_trk": 0,
        "same_pitch_gaps_le_200ms_total": 0, "frac_dur_le_100ms": 0.2, "med_dur_ms": 200.0,
        "p90_dur_ms": 400.0, "max_dur_ms": 500.0,
    }
    sl = _build_tb_slices_g05([dummy_row], None, None, ev_g04, all_key="all_12")
    assert len(sl) == 35

    install_audit_guard("G05_DEV_ST", allow_public_receipts=True)
    tp = _tracked_paths(br, self_p)
    for k, exp in EXPECTED_SHAS.items():
        got = sha256_file(tp[k])
        assert got == exp, f"SHA mismatch on {k}: {got} != {exp}"
    obs_s3 = load_mod("g04_s3_obs_st", br / "studies/G04_S3_integration/g04_s3_observer.py")
    par = obs_s3.load_parents(verify_sha=True)
    build_and_assert_quadruple_b3_cfgs(obs_s3, par)
    print(f"SELFTEST PASS (ast=pure, audit_hook=OK, metrics=OK, stats=OK, slices=35, shas={len(EXPECTED_SHAS)}/{len(EXPECTED_SHAS)}, b3_guard=OK)")
    return 0


def main() -> int:
    assert __debug__, "Must NOT run with -O!"
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    br = Path(__file__).resolve().parents[2]
    root = br.parents[1]
    self_p = Path(__file__).resolve()

    ap = argparse.ArgumentParser(description="G05 Phase 0b dev baseline & oracle evaluator (0 blind_v5 queries).")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=br / "benchmarks/G05/phase0b_baseline")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--passes", type=str, default=",".join(ALL_PASS_NAMES))
    ap.add_argument("--include-shield", action="store_true", help="Also run G04..G01 dev shield suites (42 TB mixes total).")
    ap.add_argument("--no-sweep", action="store_true", help="Skip 72-excerpt G05 dev reverb sweep.")
    ap.add_argument("--no-minrun", action="store_true", help="Skip min_run>=2 persistence-filtered oracle.")
    ap.add_argument("--worker-timeout-s", type=float, default=14400.0)
    args = ap.parse_args()

    if args.selftest:
        return run_selftest(br, self_p)

    out_res = args.out_dir.resolve()
    br_res = br.resolve()
    if br_res not in out_res.parents:
        raise ValueError(f"--out-dir must lie strictly inside {br_res}")
    if "blind" in str(out_res).lower() or ("custodian_" + "private") in str(out_res).lower():
        raise ValueError("--out-dir cannot target a blind or private path in dev evaluator!")

    run_passes = [x.strip() for x in args.passes.split(",") if x.strip()]
    for x in run_passes:
        if x not in ALL_PASS_NAMES:
            raise ValueError(f"Unknown pass {x}; allowed: {ALL_PASS_NAMES}")

    install_audit_guard("G05_DEV_MAIN", allow_public_receipts=True)
    t_all = time.perf_counter()

    tracked = _tracked_paths(br, self_p)
    for sk, fn in (("g05_seal_a", "tier_a_g05_blind_seal_receipt.json"), ("g05_seal_b", "tier_b_g05_blind_seal_receipt.json")):
        sp = br / "benchmarks/G05" / fn
        assert sp.is_file(), f"Missing required sealed public receipt: {fn}"
        tracked[sk] = sp
    sha_pre = {k: sha256_file(p) for k, p in tracked.items()}
    for k, exp in EXPECTED_SHAS.items():
        assert sha_pre[k] == exp, f"PRE SHA mismatch on {k}: {sha_pre[k]} != {exp}"
    for sk in ("g05_seal_a", "g05_seal_b"):
        rc = json.loads(tracked[sk].read_text(encoding="utf-8"))
        qo = int(rc.get("blind_v5_queries_opened", rc.get("queries_opened", -1)))
        assert qo == 0, f"{sk} queries_opened={qo} != 0 (fail-closed)!"
        assert rc.get("permanently_retired") is False, f"{sk} permanently_retired != False!"

    c_free_pre = round(shutil.disk_usage(out_res.anchor or "C:\\").free / 1e9, 3)
    assert c_free_pre >= 10.0, f"C: free {c_free_pre} GB < 10.0 GB"

    obs_s3_p = br / "studies/G04_S3_integration/g04_s3_observer.py"
    ev_g04_p = br / "benchmarks/G04/eval_g04_dev.py"
    obs_s3 = load_mod("g04_s3_obs_g5m", obs_s3_p)
    par = obs_s3.load_parents(verify_sha=True)
    b1_m, g03_s2_m = par["b1"], par["g03_s2"]
    build_and_assert_quadruple_b3_cfgs(obs_s3, par)

    t_cal = time.perf_counter()
    bank48_b1 = b1_m.MultiResParsevalBankS3(sr=48000)
    cal48_b1 = b1_m.calibrate_s3_zero_shot(bank48_b1)
    bank441_b1 = b1_m.MultiResParsevalBankS3(sr=44100)
    cal441_b1 = b1_m.calibrate_s3_zero_shot(bank441_b1)
    cals_g3 = g03_s2_m.build_calibrations(par)
    cal48_g4 = obs_s3.calibrate_g04s3_zero_shot(par["g04_s2"].calibrate_g04s2_zero_shot(cals_g3["bank48"], cals_g3["cal48"], parents=par))
    cal441_g4 = obs_s3.calibrate_g04s3_zero_shot(par["g04_s2"].calibrate_g04s2_zero_shot(cals_g3["bank441"], cals_g3["cal441"], parents=par))
    cal_pack = {
        "cal48_b1": cal48_b1, "cal441_b1": cal441_b1,
        "cal48_g3": cals_g3["cal48"], "cal441_g3": cals_g3["cal441"],
        "cal48_g4": cal48_g4, "cal441_g4": cal441_g4,
    }
    print(f"[eval_g05_dev] Zero-shot calibrations built in {time.perf_counter()-t_cal:.2f}s (0 real audio)", flush=True)

    ev_g04 = load_mod("eval_g04_dev_g5m", ev_g04_p)
    mods = {
        "ev_g04": ev_g04,
        "ev_g03": load_mod("eval_g03_dev_g5m", br / "benchmarks/G03/eval_g03_dev.py"),
        "ev_g02_s3b": load_mod("eval_g02_s3b_g5m", br / "studies/G02_S3_dense_representation/eval_g02_s3b.py"),
        "ev_g02": load_mod("eval_g02_dev_g5m", br / "benchmarks/G02/eval_g02_dev.py"),
        "ev_s2": load_mod("eval_g02_s2_g5m", br / "studies/G02_S2_track_clustering/eval_g02_s2.py"),
        "helpers": load_mod("g01_adapter_g5m", br / "benchmarks/G01/g01_s04_adapter.py"),
        "g03_s2": g03_s2_m, "b1_m": b1_m, "s3b_m": par["s3b"],
    }
    cls_map: Dict[Tuple[str, int], str] = {}
    if args.include_shield:
        audit = json.loads((br / "studies/G02_S3_dense_representation/dev_patch_pitch_audit.json").read_text(encoding="utf-8"))
        cls_map = {(r["slug"], int(r["track_id"])): str(r["classification"]) for r in audit["tracks"]}

    items, meta_store, mpaths = _build_catalog_g05(br, root, mods["helpers"], ev_g04, args.include_shield, not args.no_sweep)
    for k, mp_p in mpaths.items():
        tracked[k] = mp_p
        sha_pre[k] = sha256_file(mp_p)

    items_sched = sorted(items, key=lambda d: (-int(bool(d["is_long"])), -float(d["dur_s"]), d["key"]))
    items_ks = sorted(items, key=lambda d: d["key"])
    nw = max(1, min(int(args.workers), len(items_sched)))
    print(
        f"[eval_g05_dev] items={len(items)} workers={nw} passes={run_passes} "
        f"shield={args.include_shield} sweep={not args.no_sweep} minrun={not args.no_minrun} C_free={c_free_pre}GB",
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
        ctx.Process(target=_worker_fn, args=(wid, str(obs_s3_p), str(ev_g04_p), cal_pack, run_passes, not args.no_minrun, wq, oq))
        for wid in range(nw)
    ]
    for p in procs:
        p.start()
    raw_res, inits, wt = _collect_stream(procs, oq, args.worker_timeout_s)
    print(f"[eval_g05_dev] workers done in {time.perf_counter()-t_all:.2f}s (init max={max(inits):.1f}s, worker min/max={min(wt.values()):.1f}/{max(wt.values()):.1f}s)", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    npz_d: Dict[str, np.ndarray] = {}
    for k in sorted(raw_res):
        if "sc_b1" in raw_res[k]:
            for tag in ("b1", "c1", "f3", "sk"):
                npz_d[f"{k}__{tag}"] = raw_res[k][f"sc_{tag}"]
            npz_d[f"{k}__clusters"] = np.asarray(meta_store[k]["clusters"], dtype=np.float64)
            if "mr_b1" in raw_res[k]:
                for tag in ("b1", "c1", "f3", "sk"):
                    npz_d[f"{k}__mr_{tag}"] = raw_res[k][f"mr_{tag}"]
    npz_p = args.out_dir / "g05_dev_oracle_scores.npz"
    np.savez_compressed(npz_p, **npz_d)

    # Score 4 oracles on G05
    ora_out: Dict[str, Any] = {}
    ora_tb: Dict[str, Dict[str, Dict[str, Any]]] = {}
    mr2_tb: Dict[str, Dict[str, Dict[str, Any]]] = {}
    g5_ta_keys = sorted(k for k in meta_store if k.startswith("G05_TA::"))
    g5_tb_keys = sorted(k for k in meta_store if k.startswith("G05_TB::"))
    for oname, sfld, mrfld in (("C0_B1", "sc_b1", "mr_b1"), ("C1_v2", "sc_c1", "mr_c1"), ("F3_FRAME", "sc_f3", "mr_f3"), ("F3_SKIRT", "sc_sk", "mr_sk")):
        ta_o: Dict[str, Any] = {}
        for k in g5_ta_keys:
            rec = meta_store[k]["rec"]
            eid = rec["excerpt_id"]
            o = _score_oracle_matrix_g05(raw_res[k][sfld], meta_store[k]["clusters"], meta_store[k]["gt"], mods["ev_g02"].auroc_and_prauc)
            o["tier"] = rec["tier"]
            ta_o[eid] = o
        ta_tier_o = {
            tr: {
                "n": len(sub),
                "f1": round(float(np.mean([x["raw"]["f1"] for x in sub])), 4),
                "auroc": round(float(np.mean([x["raw"]["auroc"] for x in sub])), 4),
                "prauc": round(float(np.mean([x["raw"]["pr_auc"] for x in sub])), 4),
            }
            for tr in ("M1", "M2", "M3", "M4", "M4_DIAG", "M5", "M6", "M7", "M8", "R0")
            for sub in ([v for v in ta_o.values() if v["tier"] == tr],) if sub
        }
        tb_o: Dict[str, Dict[str, Any]] = {}
        tb_m: Dict[str, Dict[str, Any]] = {}
        for k in g5_tb_keys:
            am = meta_store[k]["am"]
            aid = am["arrangement_id"]
            o = _score_oracle_matrix_g05(raw_res[k][sfld], meta_store[k]["clusters"], meta_store[k]["gt"], mods["ev_g02"].auroc_and_prauc)
            for fk in ("arrangement_id", "archetype", "shift_semis", "is_native_s0", "is_tight_pan", "is_short_med_release", "is_crisp_release", "is_crisp_attack", "n_tracks"):
                o[fk] = am.get(fk)
            o["is_faithful_mix"] = bool(am["n_faithful_tracks"] == am["n_tracks"])
            tb_o[aid] = o
            if mrfld in raw_res[k]:
                tb_m[aid] = _score_oracle_matrix_g05(raw_res[k][mrfld], meta_store[k]["clusters"], meta_store[k]["gt"], mods["ev_g02"].auroc_and_prauc, binary_only=True)
        ora_tb[oname] = tb_o
        mr2_tb[oname] = tb_m
        vals = list(tb_o.values())
        o_sl = {
            "all_12": ev_g04._agg_ora_slice(vals),
            "native_s0": ev_g04._agg_ora_slice([v for v in vals if v["is_native_s0"]]),
            "varispeed_s_ne0": ev_g04._agg_ora_slice([v for v in vals if not v["is_native_s0"]]),
            "atk_C_rel_S": ev_g04._agg_ora_slice([v for v in vals if v["is_crisp_attack"] and v["is_short_med_release"]]),
            "atk_C_rel_L": ev_g04._agg_ora_slice([v for v in vals if v["is_crisp_attack"] and not v["is_short_med_release"]]),
            "atk_Sl_rel_S": ev_g04._agg_ora_slice([v for v in vals if (not v["is_crisp_attack"]) and v["is_short_med_release"]]),
            "atk_Sl_rel_L": ev_g04._agg_ora_slice([v for v in vals if (not v["is_crisp_attack"]) and (not v["is_short_med_release"])]),
        }
        ora_out[oname] = {
            "tier_a_by_tier": ta_tier_o,
            "tier_b_slices": o_sl,
            "tier_b_per_item": tb_o,
            "tier_b_minrun2_all_12": ev_g04._agg_ora_slice(list(tb_m.values()), binary_only=True) if tb_m else {},
        }

    ora_scale = {}
    k01, k02 = "G05_TA::R0_01_scale_05x_3trk_plate", "G05_TA::R0_02_scale_20x_3trk_plate"
    if k01 in raw_res and k02 in raw_res:
        for oname, sfld in (("C0_B1", "sc_b1"), ("C1_v2", "sc_c1"), ("F3_FRAME", "sc_f3"), ("F3_SKIRT", "sc_sk")):
            ora_scale[oname] = float(np.max(np.abs(raw_res[k01][sfld] - raw_res[k02][sfld])))

    arm_map = [
        ("b1", "arm1_b1", "C0_B1"),
        ("b2_c1v2", "arm2_b2_c1v2_d15", "C1_v2"),
        ("b2_no_async", "arm2_b2_no_async_d15", "C1_v2"),
        ("f3_frame", "arm3_g3s2_f3_frame_d15", "F3_FRAME"),
        ("b3", "arm5_g04_s3b_b2_b1_d15", "F3_SKIRT"),
    ]
    arms_out: Dict[str, Any] = {}
    active_arms: List[str] = []
    for pkey, aid, oname in arm_map:
        if pkey in run_passes:
            arms_out[aid] = _score_arm_g05(aid, raw_res, items_ks, meta_store, ora_tb.get(oname), mr2_tb.get(oname), cls_map, mods)
            active_arms.append(aid)

    # §5.2 paired stats on G05 TB (12)
    paired: Dict[str, Any] = {}
    aids = sorted(meta_store[k]["am"]["arrangement_id"] for k in g5_tb_keys)
    pairs_to_run = [
        ("arm5_g04_s3b_b2_b1_d15", "arm2_b2_c1v2_d15"),
        ("arm5_g04_s3b_b2_b1_d15", "arm3_g3s2_f3_frame_d15"),
        ("arm5_g04_s3b_b2_b1_d15", "arm1_b1"),
        ("arm5_g04_s3b_b2_b1_d15", "arm2_b2_no_async_d15"),
        ("arm3_g3s2_f3_frame_d15", "arm2_b2_c1v2_d15"),
        ("arm2_b2_no_async_d15", "arm2_b2_c1v2_d15"),
    ]
    for aa, bb in pairs_to_run:
        if aa in arms_out and bb in arms_out:
            ma = {r["arrangement_id"]: r for r in arms_out[aa]["g05_tb_per_item"]}
            mb = {r["arrangement_id"]: r for r in arms_out[bb]["g05_tb_per_item"]}
            for mk in ("m50_snd", "m100_snd", "off50_snd", "off100_snd", "fr100_snd", "track_f1_snd"):
                paired[f"{aa}_vs_{bb}__{mk}"] = _paired_stats_g05([ma[x][mk] for x in aids], [mb[x][mk] for x in aids])
    for oa, ob in (("F3_SKIRT", "F3_FRAME"), ("F3_SKIRT", "C1_v2"), ("F3_SKIRT", "C0_B1"), ("F3_FRAME", "C1_v2")):
        paired[f"ora_{oa}_vs_{ob}__snd_f1"] = _paired_stats_g05([ora_tb[oa][x]["snd"]["f1"] for x in aids], [ora_tb[ob][x]["snd"]["f1"] for x in aids])

    sha_post = {k: sha256_file(p) for k, p in tracked.items()}
    assert sha_pre == sha_post, f"PRE != POST SHA mismatch: {[k for k in sha_pre if sha_pre[k] != sha_post[k]]}"
    c_free_post = round(shutil.disk_usage("C:\\").free / 1e9, 3)

    payload: Dict[str, Any] = {
        "schema": "g05_dev_baseline_results_v1",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": round(time.perf_counter() - t_all, 2),
        "workers": nw,
        "worker_times_s": {str(k): v for k, v in sorted(wt.items())},
        "passes": run_passes,
        "arms_run": active_arms,
        "include_shield": bool(args.include_shield),
        "include_sweep": bool(not args.no_sweep),
        "include_minrun": bool(not args.no_minrun),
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
        "f1_max_inv_delta": max((float(v["f1_inv_delta"]) for v in raw_res.values()), default=0.0),
        "n_proxy_cache_hits_by_arm": {a: int(arms_out[a]["n_proxy_cache_hits"]) for a in active_arms},
        "oracle_scale_inv_g05": ora_scale,
        "oracles": ora_out,
        "paired_stats": paired,
        "arms": arms_out,
    }
    nf = int(ev_g04._check_nonfinite(payload))
    payload["nonfinite_count"] = nf
    assert nf == 0, f"Found {nf} non-finite values!"

    res_p = args.out_dir / "g05_dev_baseline_results.json"
    res_sha = write_json_lf(res_p, payload)
    ev_dump = {k: {a: raw_res[k]["events"][a] for a in active_arms if a in raw_res[k]["events"]} for k in sorted(raw_res) if k.startswith(("G05_TB::", "G05_TA::"))}
    ev_p = args.out_dir / "g05_dev_baseline_events.json"
    ev_sha = write_json_lf(ev_p, ev_dump)

    print(f"\n[SAVED] {res_p} ({res_p.stat().st_size} B, sha={res_sha})")
    print(f"[SAVED] {ev_p} ({ev_p.stat().st_size} B, sha={ev_sha})")
    print(f"[SAVED] {npz_p} ({npz_p.stat().st_size} B, sha={sha256_file(npz_p)})")
    for a in active_arms:
        ar = arms_out[a]
        s = ar["g05_tb_slices"]["all_12"]
        qcs = ar["g05_tb_slices"]["atk_C_rel_S"]["m50_snd"]
        qcl = ar["g05_tb_slices"]["atk_C_rel_L"]["m50_snd"]
        qss = ar["g05_tb_slices"]["atk_Sl_rel_S"]["m50_snd"]
        qsl = ar["g05_tb_slices"]["atk_Sl_rel_L"]["m50_snd"]
        print(
            f"  {a:24s} M50={s['m50_snd']:.4f} M100={s['m100_snd']:.4f} M250={s['m250_snd']:.4f} "
            f"Off50={s['off50_snd']:.4f} Off100={s['off100_snd']:.4f} Fr100={s['fr100_snd']:.4f} "
            f"TF1={s['track_f1_snd']:.4f} idsw/60={s['idsw_per_tp60_snd']:.4f} "
            f"[CS={qcs:.3f} CL={qcl:.3f} SlS={qss:.3f} SlL={qsl:.3f}] "
            f"TA9={ar['g05_ta_macro_9']:.4f} maxTrem={ar['r0_06_multishift']['max_trem_ev']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
