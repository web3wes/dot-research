#!/usr/bin/env python3
"""`G04-S3` Two-Phase `dev`-Only Evaluator (`R71-Branch-G`, `dev` ONLY, CPU-Only).

Implements byte-frozen `G04_S3_PROTOCOL.md` (`v1.1`, `94047653...`) and
Director Entry 068 (`#524`, unanimous `6/6` `GO`, binding pins `D-S3-1..D-S3-8`):
- `0` `blind_v4` queries, `0` retired blind reads (`G01/G02/G03`), `0` real audio
  enrolled, `0` `general_separator_bank` reads.
- `sys.addaudithook` installed strictly inside `main()` (`allow_ret_receipts=True`)
  and worker functions (`allow_ret_receipts=False`); `AST top_expr == []`;
  `allow_pickle=False`; zero hardcoded private directory literals.
- Hard `"blind"` guard (`C3-N1`): rejects `T1.1` (`--reuse-s2a-dir`, `--reuse-s2b-dir`)
  or `T1.5` (`--proxy-cache`) whenever `"blind"` appears in `--run-tag`, `--out-dir`,
  or any input manifest path/split.
- Exact `53`-file `PRE == POST` SHA-256 pinning (`51` core + `2` Step 0 audit records,
  `G04_S3_PROTOCOL.md` hard-asserted `== 94047653...`, `D-S3-8`), re-verified after
  Phase A, Pass B1, and Pass B2.
- **Phase A (`148` items, `5` arms):** `s3_p_0_ref`, `s3_p_skirt12`, `s3_c1_hyb_raw0`,
  `s3_c2_hyb_scur`, `s3_c3_hyb_scur_fl10` (`F3-NMF-ls` fitted once per song using
  `C7`-calibrated `drel=0.20`), `18` Phase A gates (`17` + `#18 white_noise_no_ref_0`),
  explicit `R0_06_trap_clack_and_tremolo` in `g04_ta_ctrls` & `g03_ta_ctrls` (`D-S3-7`),
  `M6_05/06` prefix parity, `L <-> R` swap invariance, Track C advancement rule.
- **Phase B (`288` items, Pass B1 + Pass B2):** `T1.1` SHA-pinned reuse of
  `s3_0_ref__p0/c12` (`22` live sentinels) & `s3_a1_skirt__c12` (`11` live sentinels)
  with exact `0.0` hard stop; Pass B1 (`s3_a2_skirt12__p0/c12`) selecting `base_rep`;
  Pass B2 strictly 1-factor `c12` arms (`B1`, `B2`, optional `C_nc`/`C_causal`, `D1`, `D2`)
  with `T1.5` fresh per-`(song, solver_sig, worker)` `proxy_cache`; `43` Phase B gates;
  per-ID `G01 A5` logging (`4` IDs, `D-S3-4`); `§6.3` parsimony-first selection rule.
"""
from __future__ import annotations

import argparse
import ast
import collections
import copy
import dataclasses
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
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import soundfile as sf

PROTOCOL_V11_SHA = "9404765389191264372bff92fe39949f3ecc8cab4400979b73947dac68797483"

G01_A5_SYNC_IDS: Tuple[str, ...] = (
    "A5_01_dry_ctrl",
    "A5_12_phaser_single",
    "A5_16_trap_autopan_s",
    "A5_17_trap_chorus_s",
)

EXPECTED_SHAS_S3_EXTRA: Dict[str, str] = {
    "g04_s2_observer": "0a5517d3266b8f571e697e57b73781ed83a30e0c53f8b68e5c1757973bf36eca",
    "eval_g04_s2": "239e9980455529dcc060ec7224ba41e5ece291eb8b5c89e8d0f7ee981cbc5d3b",
    "G04_S2B_REPORT": "1bd5a14ae85d0e12aab5ec4f7cb8c60396be88eabd630b7ab7c49d4ca676cc8a",
    "g04_s2b_phase_a_results": "9ce8d130f8190b4bf18cc58bff029623aa9365fdfe43842e8eb9e47f185b3d93",
    "g04_s2b_phase_b_results": "e6d080c37cd96b7a919c57a1f9000316d90a11b22acda4461606ac91aab5067a",
    "g04_s2b_phase_b_events": "977e5438928096d6d6b755f7af307dc949b84a86bcf8918913b9d72a2903e519",
    "G04_S3_PROTOCOL": PROTOCOL_V11_SHA,
    "step0_funnel_diag": "571f765806d409c7f129ef8fe0b797e947c1e2ea91d9ccc536bcfc5aec04cb4e",
    "step0_funnel_results": "56958d345cc1e4742c2dbb43203d2251519cab04e613b3589b6a4d797f9014cf",
}

ADDENDUM_V10_SHA = "03f3bd39f0a41a9c70ac7191a51498afe9967cebe8cf7d963820907de004801c"
ADDENDUM_V11_SHA = "228bce18095cf52a59142b4d5ea5aba7194c152954b4d434f86b8d3e7ea3cb6e"
S3A_OBS_PROV_SHA = "5ced276ba1b175874d7c0c1e2d26e7dd9d2a03ddc10b099cbf0eb3f5246a214b"
S3A_EVAL_PROV_SHA = "c7c6bcf33844a295a6fb4bf7f1a4b6e02ef518de87ebad7e4264b62ac5137f9c"
S3A_PIN_RES = "9e116241c9b1ea63d936862d6e7023c19e704d2f7ae54783dc69fa78a865eb9f"
S3A_PIN_EV = "29ea07b3cb3995acc5e50f60fbacf559d869fc9e1686e7ae553c28588a11ea25"

EXPECTED_SHAS_S3B_EXTRA: Dict[str, str] = {
    "G04_S3A_REPORT": "22734e83bca49006c2f8c5859ae2f734b53e0f90f12c9f6c3c9f8414e3d75fc7",
    "g04_s3a_phase_a_results": "a3276b74321deae40b5f34f2cd783e797eed43390a2277aad489283e685b20ff",
    "g04_s3a_phase_b_results": S3A_PIN_RES,
    "g04_s3a_phase_b_events": S3A_PIN_EV,
    "G04_S3B_ADDENDUM": ADDENDUM_V11_SHA,
}

S2A_PIN_RES = "81273f29cc2a1439e1c0195c57850a2ccb82e9573f3bc02e7a59befb75dadcd1"
S2A_PIN_EV = "66107ef7e2d47cbd269cb5a91ac8052fe92118524db4a5c8aca3cbe6f34101aa"
S2B_PIN_RES = "e6d080c37cd96b7a919c57a1f9000316d90a11b22acda4461606ac91aab5067a"
S2B_PIN_EV = "977e5438928096d6d6b755f7af307dc949b84a86bcf8918913b9d72a2903e519"

PHASE_A_S3_ARMS: List[Tuple[str, str, str, int]] = [
    # (arm_id, s2a_mode, extra_mode, complexity)
    ("s3_p_0_ref", "none", "none", 0),
    ("s3_p_skirt12", "skirt12", "none", 1),
    ("s3_c1_hyb_raw0", "skirt12", "raw0", 2),
    ("s3_c2_hyb_scur", "skirt12", "scur", 2),
    ("s3_c3_hyb_scur_fl10", "skirt12", "scur_fl10", 3),
]

CONTINUOUS_PHASE_B_GATES: Set[str] = {
    "m2_04_off_ge_05", "m5_01_02_1", "m5_03_04_1",
    "g03_tb_nonreg", "g03_ta7_nonreg", "g02_tb_nonreg", "g01_tb_nonreg",
    "ta8_nonreg", "floor_m50", "floor_off50", "floor_fr100", "floor_tf1",
    "cap_2trk_dens", "cap_all8_dens", "m7_07_nonreg",
}

FORBIDDEN_TOKENS: Tuple[str, ...] = (
    "custodian_" + "private",
    "external_eval",
    "general_separator_bank",
    "pairing.json",
    "composition.json",
    "waves.npz",
    "ab-lab",
    "immutable_export",
    "blind_eval_s3b",
    "blind_eval_g02_v2",
    "blind_eval_g03_v3",
    "tier_a_blind",
    "tier_b_blind",
    "blind_v2",
    "blind_v3",
    "blind_v4",
)

ALLOWED_PUBLIC_RET_FILES: Tuple[str, ...] = (
    "/studies/g02_s3_dense_representation/blind_eval_g02_v2/blind_v2_retirement_receipt.json",
    "/studies/g03_f3_representation/blind_eval_g03_v3/blind_v3_retirement_receipt.json",
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_mod(name: str, path: Path) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def install_audit_guard(tag: str, allow_ret_receipts: bool = False) -> None:
    priv_tok = "custodian_" + "private"

    def _hook(ev: str, args: Tuple[Any, ...]) -> None:
        if ev in ("open", "os.listdir", "os.scandir", "os.stat", "pathlib.Path.glob", "pathlib.Path.rglob", "glob.glob"):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                s = os.fsdecode(args[0]).replace("\\", "/").lower()
                if priv_tok in s:
                    raise PermissionError(f"[{tag}] Blocked {ev} on private dir")
                if allow_ret_receipts and ev in ("open", "os.stat") and any(s.endswith(a) for a in ALLOWED_PUBLIC_RET_FILES):
                    return
                for bad in FORBIDDEN_TOKENS:
                    if bad in s:
                        raise PermissionError(f"[{tag}] Blocked {ev} on forbidden path: {bad}")

    sys.addaudithook(_hook)


def assert_not_blind_cached(run_tag: str, out_dir: str, manifest_paths: Sequence[str], splits: Sequence[str], t11: bool, t15: bool) -> None:
    """`C3-N1` hard guard: reject `T1.1` / `T1.5` whenever `'blind'` appears anywhere."""
    if not (t11 or t15):
        return
    blob = " ".join([str(run_tag), str(out_dir), *[str(x) for x in manifest_paths], *[str(x) for x in splits]]).lower()
    if "blind" in blob:
        raise ValueError("HARD STOP (C3-N1): T1.1/T1.5 are strictly dev-only; 'blind' detected in tag/out_dir/manifest/split!")


def _ge_d(x: float, y: float) -> bool:
    return round(float(x) - float(y), 6) >= 0.0


def _gt_d(x: float, y: float) -> bool:
    return round(float(x) - float(y), 6) > 0.0


def _le_d(x: float, y: float) -> bool:
    return round(float(y) - float(x), 6) >= 0.0


def _lt_d(x: float, y: float) -> bool:
    return round(float(y) - float(x), 6) > 0.0


def _read_manifest_splits(manifest_paths: Sequence[Path]) -> Tuple[List[str], List[str]]:
    """`C8`: inspect actual `manifest.json` `split` fields instead of hardcoding `['dev']`."""
    mp_strs: List[str] = []
    splits: List[str] = []
    for mp_p in manifest_paths:
        mp_strs.append(str(mp_p.resolve()))
        if mp_p.is_file():
            doc = json.loads(mp_p.read_text(encoding="utf-8"))
            sp = doc.get("split")
            splits.append(str(sp) if sp is not None else "no_split_field")
        else:
            splits.append("missing_manifest")
    return mp_strs, splits


def build_53_tracked_paths(br: Path, s3_dir: Path, self_p: Path, ev_s2: Any) -> Dict[str, Path]:
    """Exact `53`-file `PRE == POST` set (`§7`, `D-S3-8`)."""
    s2_dir = br / "studies/G04_S2_representation"
    d = dict(ev_s2._build_39_tracked_paths(br, s2_dir, s2_dir / "eval_g04_s2.py", run_tag="s2b"))
    d.update({
        "G04_S2B_REPORT": s2_dir / "G04_S2B_REPORT.md",
        "g04_s2b_phase_a_results": s2_dir / "dev_run_s2b/g04_s2b_phase_a_results.json",
        "g04_s2b_phase_b_results": s2_dir / "dev_run_s2b/g04_s2b_phase_b_results.json",
        "g04_s2b_phase_b_events": s2_dir / "dev_run_s2b/g04_s2b_phase_b_events.json",
        "G04_S3_PROTOCOL": s3_dir / "G04_S3_PROTOCOL.md",
        "g04_s3_observer": s3_dir / "g04_s3_observer.py",
        "eval_g04_s3": self_p,
        "step0_funnel_diag": s3_dir / "step0_funnel_diag.py",
        "step0_funnel_results": s3_dir / "step0_funnel_results.json",
    })
    assert len(d) == 53, f"Expected 53 tracked paths, got {len(d)}"
    return d


def build_tracked_paths(br: Path, s3_dir: Path, self_p: Path, ev_s2: Any, run_tag: str = "s3a") -> Dict[str, Path]:
    """`53`-file (`s3a`) or `58`-file (`s3b`, `D-S3b-2`) `PRE == POST` SHA-256 set."""
    d = build_53_tracked_paths(br, s3_dir, self_p, ev_s2)
    if str(run_tag) == "s3b":
        d.update({
            "G04_S3A_REPORT": s3_dir / "G04_S3A_REPORT.md",
            "g04_s3a_phase_a_results": s3_dir / "dev_run_s3a/g04_s3a_phase_a_results.json",
            "g04_s3a_phase_b_results": s3_dir / "dev_run_s3a/g04_s3a_phase_b_results.json",
            "g04_s3a_phase_b_events": s3_dir / "dev_run_s3a/g04_s3a_phase_b_events.json",
            "G04_S3B_ADDENDUM": s3_dir / "G04_S3B_ADDENDUM.md",
        })
        assert len(d) == 58, f"Expected 58 tracked paths for s3b, got {len(d)}"
    return d


def _run_infer_a(
    obs: Any,
    par: Dict[str, Any],
    s2_cfg: Any,
    f3_cfg: Any,
    frames: Sequence[Dict[str, Any]],
    rest_frames: Sequence[Dict[str, Any]],
    cal: Dict[str, Any],
    s1_caches: Optional[List[Dict[str, Any]]],
    rest_s1_caches: Optional[List[Dict[str, Any]]],
    s_ref_it: Optional[float],
    extra_list_f: Optional[Sequence[Sequence[int]]],
    extra_list_r: Optional[Sequence[Sequence[int]]],
    s3_extra_fl10: bool,
) -> Tuple[np.ndarray, List[int], Dict[str, int]]:
    N_B = int(par["b1"].N_B)
    T = len(frames)
    sc_mat = np.zeros((T, 88), dtype=np.float64)
    st: Dict[str, int] = {
        "n_shortlist_gt10": 0,
        "n_extra_promoted_s1": 0,
        "n_extra_promoted_s2": 0,
        "n_extra_rejected_suboct": 0,
        "n_extra_sub24": 0,
    }
    sil_thr = float(par["g04_s2"].SILENT_RT_THR)
    for ci, fr in enumerate(frames):
        s1c = s1_caches[ci] if s1_caches is not None else None
        xc = extra_list_f[ci] if (extra_list_f is not None and ci < len(extra_list_f) and extra_list_f[ci]) else None
        _, sc, _ = obs.infer_frame_g04s3(
            fr["v6"], fr["p_raw_db"], fr["tbcr_db"], fr["f_peak_h1"], cal,
            s2_cfg=s2_cfg, f3_cfg=f3_cfg, h1_is_peak=fr["h1_is_peak"], mod_band_db=fr["mod_band_db"],
            n_frames=fr["n_frames"], t_span=fr["t_span"], step1_cache=s1c, parents=par,
            return_meta=False, extra_cands=xc, s3_extra_fl10=s3_extra_fl10, s3_stats=st,
        )
        sc_mat[ci] = sc
    rfp: List[int] = []
    for ri, rfr in enumerate(rest_frames):
        if s_ref_it is not None and float(np.mean(rfr["v6"][:, :N_B])) <= sil_thr * float(s_ref_it):
            rfp.append(0)
            continue
        rs1 = rest_s1_caches[ri] if rest_s1_caches is not None else None
        rxc = extra_list_r[ri] if (extra_list_r is not None and ri < len(extra_list_r) and extra_list_r[ri]) else None
        sl, _, _ = obs.infer_frame_g04s3(
            rfr["v6"], rfr["p_raw_db"], rfr["tbcr_db"], rfr["f_peak_h1"], cal,
            s2_cfg=s2_cfg, f3_cfg=f3_cfg, h1_is_peak=rfr["h1_is_peak"], mod_band_db=rfr["mod_band_db"],
            n_frames=rfr["n_frames"], t_span=rfr["t_span"], step1_cache=rs1, parents=par,
            return_meta=False, extra_cands=rxc, s3_extra_fl10=s3_extra_fl10, s3_stats=st,
        )
        rfp.append(1 if len(sl) > 0 else 0)
    return sc_mat, rfp, st


def _fit_nmf_proposals(
    g04_s2: Any,
    par: Dict[str, Any],
    hc: Any,
    ck: Dict[str, Any],
    frames: Sequence[Dict[str, Any]],
    rest_frames: Sequence[Dict[str, Any]],
) -> Tuple[List[List[int]], List[List[int]], List[List[int]], List[List[int]], Dict[str, Any], np.ndarray]:
    if not frames:
        return [], [], [[] for _ in rest_frames], [[] for _ in rest_frames], {"empty": True}, np.zeros((0, 4, 88))
    scur_f, sc_nmf, H_full, aux = g04_s2.infer_song_f3_nmf_v2(frames, ck, cfg=hc, parents=par, cap_max_poly=False)
    tau_h = float(aux.get("tau_h", 0.25))
    raw0_f = [g04_s2.extract_nmf_ls_proposals(H_full[ci], tau_h, 12, thr=0.0) for ci in range(len(frames))]
    scur_fl = [list(x) for x in scur_f]
    raw0_r: List[List[int]] = []
    scur_r: List[List[int]] = []
    if rest_frames:
        sr_l, _, _, H_rest = g04_s2.score_frames_frozen_f3_nmf_v2(rest_frames, aux, ck, hc, parents=par, cap_max_poly=False, return_H=True)
        raw0_r = [g04_s2.extract_nmf_ls_proposals(H_rest[ri], tau_h, 12, thr=0.0) for ri in range(len(rest_frames))]
        scur_r = [list(x) for x in sr_l]
    return raw0_f, scur_fl, raw0_r, scur_r, aux, sc_nmf


def _worker_fn_a(
    wid: int,
    obs_path: str,
    ev_s2_path: str,
    cal48: Dict[str, Any],
    cal441: Dict[str, Any],
    arm_specs: Sequence[Tuple[str, str, str, int]],
    work_q: Any,
    out_q: Any,
) -> None:
    try:
        install_audit_guard(f"G04_S3A_W{wid}", allow_ret_receipts=False)
        assert __debug__, "Worker must NOT run with -O!"
        t_init = time.perf_counter()
        obs = load_mod("g04_s3_observer_wa", Path(obs_path))
        ev_s2 = load_mod("eval_g04_s2_wa", Path(ev_s2_path))
        par = obs.load_parents(verify_sha=True)
        g04_s2 = par["g04_s2"]
        bank48 = par["s3a"].MultiResParsevalBankS3(48000)
        bank441 = par["s3a"].MultiResParsevalBankS3(44100)
        N_B = int(par["b1"].N_B)
        f3_cfg = par["g03_s2"].make_f3_frame_cfg(par["g03_s1"], max_poly=8)
        hc = g04_s2.make_hybrid_nmf_cfg()
        s2_map = {m: g04_s2.G04S2Config(family="f3kron", s2a_mode=m) for m in ("none", "skirt12")}
        init_s = round(time.perf_counter() - t_init, 2)
        t_work = time.perf_counter()

        meta_w: Optional[Dict[str, Any]] = None
        if wid == 0:
            c_s = np.array([int(t * 48000) for t in (0.15, 0.30, 0.45)], dtype=np.int64)

            def _ex(w: np.ndarray) -> Dict[str, Any]:
                ex = bank48.extract(w, centers_samp=c_s)
                return {
                    "v6": np.mean(ex["V_mr"], 0), "p_raw_db": np.median(ex["P_raw_db"], 0),
                    "tbcr_db": np.median(ex["TBCR_db"], 0), "f_peak_h1": ex["f_peak_h1"],
                    "h1_is_peak": ex["h1_is_peak"], "mod_band_db": ex["mod_band_db"],
                    "n_frames": 3, "t_span": 0.30,
                }

            amp_ref = 0.5 * ev_s2.FS_WAV
            t_arr = np.arange(48000, dtype=np.float64) / 48000.0
            mono_ref = amp_ref * np.sin(2.0 * math.pi * 440.0 * t_arr)
            fr_ref = _ex(np.stack([mono_ref, mono_ref], axis=1))
            w_z = np.zeros((48000, 2), dtype=np.float64)
            r_frs = [_ex(w_z), _ex(np.random.default_rng(0).normal(0.0, 1e-4 * amp_ref, (48000, 2)))]
            s_ref_s = max(float(np.mean(fr_ref["v6"][:, :N_B])), 1e-300)
            noref_frs = [_ex(w_z), _ex(np.random.default_rng(0).normal(0.0, 1e-4, (48000, 2)))]
            r0_ref, sc_ref, r0_rr, sc_rr, _, _ = _fit_nmf_proposals(g04_s2, par, hc, cal48, [fr_ref], r_frs)
            r0_nr, sc_nr, _, _, _, _ = _fit_nmf_proposals(g04_s2, par, hc, cal48, noref_frs, [])
            sil_fp: Dict[str, int] = {}
            wn_nr: Dict[str, int] = {}
            for aid, s2m, em, _ in arm_specs:
                xc_f = r0_ref if em == "raw0" else (sc_ref if em != "none" else None)
                xc_r = r0_rr if em == "raw0" else (sc_rr if em != "none" else None)
                xc_n = r0_nr if em == "raw0" else (sc_nr if em != "none" else None)
                _, rfp_s, _ = _run_infer_a(obs, par, s2_map[s2m], f3_cfg, [fr_ref], r_frs, cal48, None, None, s_ref_s, xc_f, xc_r, em == "scur_fl10")
                sil_fp[aid] = int(sum(rfp_s))
                scm_n, _, _ = _run_infer_a(obs, par, s2_map[s2m], f3_cfg, noref_frs, [], cal48, None, None, None, xc_n, None, em == "scur_fl10")
                wn_nr[aid] = int(sum(1 for r in range(len(noref_frs)) if np.any(scm_n[r] > 0.0)))
            meta_w = {
                "silent_fp_2": sil_fp,
                "white_noise_no_ref": wn_nr,
                "cal48_g04s2": dict(cal48["g04s2_null_diag"]),
                "cal441_g04s2": dict(cal441["g04s2_null_diag"]),
                "pins": list(obs.PIN_IDS),
            }

        need_nmf = any(em != "none" for _, _, em, _ in arm_specs)
        while True:
            it = work_q.get()
            if it is None:
                break
            key = str(it["key"]); sr = int(it["sr"])
            bk, ck = (bank48, cal48) if sr == 48000 else (bank441, cal441)
            wav = ev_s2._load_wav(it["audio_abs"], float(it["scale"]), sr_exp=sr)
            frames = ev_s2._extract_frames_a(wav, sr, it["clusters"], bk, is_g01_sync=bool(it.get("is_g01_sync", False)))
            rest_frames = ev_s2._extract_rest_frames(wav, sr, it.get("rest_windows", []), bk)
            s_ref_it: Optional[float] = None
            rest_r_t: List[float] = []
            if rest_frames:
                fms = np.array([float(np.mean(fr["v6"][:, :N_B])) for fr in frames], dtype=np.float64) if frames else np.array([1e-300])
                s_ref_it = max(float(np.percentile(fms, 90.0)), 1e-300)
                rest_r_t = [float(np.mean(rfr["v6"][:, :N_B])) / s_ref_it for rfr in rest_frames]
            s1_caches = [{} for _ in range(len(frames))]
            rest_s1_caches = [{} for _ in range(len(rest_frames))]
            keep_f64 = key in ev_s2.R0_F64_KEYS
            do_swap = key in ev_s2.SWAP_CHECK_KEYS
            sw_frames = ev_s2._extract_frames_a(wav[:, ::-1], sr, it["clusters"], bk, is_g01_sync=False) if do_swap else []
            sw_s1_caches = [{} for _ in range(len(sw_frames))] if do_swap else None
            pct = it.get("prefix_chord_t")
            chord_idxs = [ci for ci, tc in enumerate(it["clusters"]) if float(tc) >= float(pct)] if pct is not None else []

            raw0_f = scur_f = raw0_r = scur_r = None
            raw0_sw = scur_sw = None
            raw0_np = scur_np = None
            nmf_swap_diff: Optional[float] = None
            if need_nmf:
                raw0_f, scur_f, raw0_r, scur_r, aux_o, sc_no = _fit_nmf_proposals(g04_s2, par, hc, ck, frames, rest_frames)
                if do_swap:
                    raw0_sw, scur_sw, _, _, aux_s, sc_ns = _fit_nmf_proposals(g04_s2, par, hc, ck, sw_frames, [])
                    if (not aux_o.get("empty")) and (not aux_s.get("empty")):
                        nmf_swap_diff = max(
                            float(np.max(np.abs(aux_o["g_b"] - aux_s["g_b"]))),
                            abs(float(aux_o["s_ref"]) - float(aux_s["s_ref"])),
                            float(np.max(np.abs(sc_no - sc_ns))),
                        )
                if chord_idxs:
                    sub_frs = [frames[ci] for ci in chord_idxs]
                    raw0_np, scur_np, _, _, _, _ = _fit_nmf_proposals(g04_s2, par, hc, ck, sub_frs, [])

            scores_by: Dict[str, np.ndarray] = {}
            rfp_by: Dict[str, List[int]] = {}
            diag_by: Dict[str, Any] = {}
            swap_by: Dict[str, float] = {}
            pref_by: Dict[str, Any] = {}
            for aid, s2m, em, _ in arm_specs:
                xc_f = raw0_f if em == "raw0" else (scur_f if em != "none" else None)
                xc_r = raw0_r if em == "raw0" else (scur_r if em != "none" else None)
                fl10 = (em == "scur_fl10")
                scm, rfp, st = _run_infer_a(obs, par, s2_map[s2m], f3_cfg, frames, rest_frames, ck, s1_caches, rest_s1_caches, s_ref_it, xc_f, xc_r, fl10)
                scores_by[aid] = scm.astype(np.float64 if (keep_f64 or do_swap) else np.float32)
                rfp_by[aid] = rfp
                if nmf_swap_diff is not None and em != "none":
                    st = {**st, "nmf_swap_diff": nmf_swap_diff}
                diag_by[aid] = st
                if do_swap:
                    sxc = raw0_sw if em == "raw0" else (scur_sw if em != "none" else None)
                    sc_sw, _, _ = _run_infer_a(obs, par, s2_map[s2m], f3_cfg, sw_frames, [], ck, sw_s1_caches, None, None, sxc, None, fl10)
                    swap_by[aid] = float(np.max(np.abs(scm - sc_sw)))
                if chord_idxs and em != "none":
                    sub_frs = [frames[ci] for ci in chord_idxs]
                    nxc = raw0_np if em == "raw0" else scur_np
                    sc_np, _, _ = _run_infer_a(obs, par, s2_map[s2m], f3_cfg, sub_frs, [], ck, None, None, None, nxc, None, fl10)
                    pref_by[aid] = {
                        "chord_idxs": chord_idxs,
                        "no_prefix": [[21 + i for i in range(88) if sc_np[j, i] > 0.0] for j in range(len(chord_idxs))],
                        "with_prefix": [[21 + i for i in range(88) if scm[ci, i] > 0.0] for ci in chord_idxs],
                    }
            del wav, frames, rest_frames, sw_frames
            out_q.put(("ITEM", key, {
                "scores": scores_by, "pre_prune": {}, "rest_fp_vec": rfp_by,
                "rest_r_t": rest_r_t, "diag": diag_by, "swap_diff": swap_by, "prefix": pref_by,
            }))
            if it["suite"] in ("G04_TB", "G03_TB", "G02_TB", "G01_TB"):
                print(f"  [A-W{wid:02d}] {key} T={len(it['clusters'])} arms={len(arm_specs)}", flush=True)
        out_q.put(("DONE", wid, init_s, meta_w, round(time.perf_counter() - t_work, 2)))
    except Exception:
        out_q.put(("ERR", wid, traceback.format_exc()))
        raise


def _worker_fn_b(
    wid: int,
    obs_path: str,
    ev_s2_path: str,
    cal48: Dict[str, Any],
    cal441: Dict[str, Any],
    work_q: Any,
    use_proxy_cache: bool,
    out_q: Any,
) -> None:
    try:
        install_audit_guard(f"G04_S3B_W{wid}", allow_ret_receipts=False)
        assert __debug__, "Worker must NOT run with -O!"
        t_init = time.perf_counter()
        obs = load_mod("g04_s3_observer_wb", Path(obs_path))
        ev_s2 = load_mod("eval_g04_s2_wb", Path(ev_s2_path))
        par = obs.load_parents(verify_sha=True)
        g04_s2, g04_s1, s1b, s3b, b1 = par["g04_s2"], par["g04_s1"], par["s1b"], par["s3b"], par["b1"]
        bank48 = par["s3a"].MultiResParsevalBankS3(48000)
        bank441 = par["s3a"].MultiResParsevalBankS3(44100)
        win_s3b = par["g03_s2"].make_winner_s3b_cfg(s3b, use_s3a_c1=False, max_poly=8)
        g4_map = {
            "s1b_0_parity": g04_s1.G04S1Config(max_poly=8, f1_variant="D15"),
            "s1b_core_12": g04_s1.G04S1Config(use_r1_plate=True, use_r1_v2=True, use_r2a_restrike=True, max_poly=8, f1_variant="D15"),
        }
        init_s = round(time.perf_counter() - t_init, 2)
        t_work = time.perf_counter()
        n_done = 0

        while True:
            job = work_q.get()
            if job is None:
                break
            it, arms_for_item = job
            key = str(it["key"]); sr = int(it["sr"])
            bank = bank48 if sr == 48000 else bank441
            cal = cal48 if sr == 48000 else cal441
            wav = ev_s2._load_wav(it["audio_abs"], float(it.get("scale", 1.0)), sr_exp=sr)
            fe = s1b.extract_bloch6_temporal_front_end(bank, wav, hop_s=0.020)
            fe10 = s3b.extract_10ms_stereo_front_end(bank, wav, b1._bloch6_from_z, int(b1.N_B), hop_s=0.010)
            rec: Dict[str, Any] = {"events": {}, "diag": {}, "wall_s": {}, "f1_inv_delta": 0.0}
            need_cluster = it["suite"] != "G04_SW"

            # T1.5: group strictly by solver signature (fresh per song, solver_sig, worker)
            groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
            for sp in arms_for_item:
                sig = (sp["s2a_mode"], sp["s3_kw"].get("extra_mode", "none"), bool(sp["s3_kw"].get("causal_dict", False)), bool(sp["s3_kw"].get("forward_async_nov", False)))
                groups.setdefault(sig, []).append(sp)

            for sig, grp in groups.items():
                s2a_m, ex_m, is_cd, _ = sig
                s2_cfg = g04_s2.G04S2Config(family="f3kron", s2a_mode=s2a_m)
                pcache: Optional[Dict[bytes, Any]] = {} if use_proxy_cache else None
                nmf_model = None
                if ex_m != "none" and (not is_cd):
                    nmf_model = g04_s2._fit_song_nmf_model_for_tracker(wav, bank, cal, g04_s2.make_hybrid_nmf_cfg(s2_cfg), fe, par)
                for sp in grp:
                    aid = sp["aid"]
                    g4_cfg = g4_map[sp["chassis"]]
                    s3_cfg = obs.G04S3Config(**sp["s3_kw"])
                    t0 = time.perf_counter()
                    ev, _, dg = obs.run_g04s3_track(
                        wav, bank, cal, s2_cfg=s2_cfg, s3b_cfg=win_s3b, g4_cfg=g4_cfg, s3_cfg=s3_cfg,
                        parents=par, fe_in=fe, fe10_in=fe10, return_grid=False,
                        proxy_cache=pcache, nmf_model_in=nmf_model,
                    )
                    if need_cluster:
                        cl, inv = g04_s2.cluster_events_s2b(wav, ev, bank, cal, par, fe=fe, variants=("D15",))
                        rec["events"][aid] = ev_s2._strip_events(cl["D15"])
                        rec["f1_inv_delta"] = max(rec["f1_inv_delta"], float(inv))
                    else:
                        rec["events"][aid] = ev_s2._strip_events(ev)
                    rec["diag"][aid] = {"tracker": dg["tracker"], "proxy": dg["proxy"], "causality": dg["causality"]}
                    rec["wall_s"][aid] = round(time.perf_counter() - t0, 2)
                del pcache, nmf_model

            assert rec["f1_inv_delta"] == 0.0, f"F1 invariance violation on {key}: {rec['f1_inv_delta']}"
            del wav, fe, fe10
            n_done += 1
            out_q.put(("ITEM", key, rec))
            if it["is_long"]:
                print(f"  [B-W{wid:02d}] #{n_done} {key} arms={len(arms_for_item)} wall={rec['wall_s']}", flush=True)
        out_q.put(("DONE", wid, init_s, None, round(time.perf_counter() - t_work, 2)))
    except Exception:
        out_q.put(("ERR", wid, traceback.format_exc()))
        raise


def _verify_shas(tracked: Dict[str, Path], exp_map: Dict[str, str], ref_pre: Optional[Dict[str, str]] = None, tag: str = "") -> Dict[str, str]:
    got: Dict[str, str] = {}
    for k, p in tracked.items():
        h = sha256_file(p)
        if k in exp_map:
            assert h == exp_map[k], f"[{tag}] SHA mismatch for {k}: {h} != {exp_map[k]}"
        got[k] = h
    if ref_pre is not None:
        assert got == ref_pre, f"[{tag}] PRE != POST mismatch: {[k for k in ref_pre if ref_pre[k] != got[k]]}"
    return got


def run_phase_a(
    args: argparse.Namespace, br: Path, root: Path, obs_p: Path, ev_s2_p: Path, ev_s2: Any,
    out_dir: Path, sha_pre: Dict[str, str], tracked: Dict[str, Path], exp_map: Dict[str, str],
    helpers: Any, cal48: Dict[str, Any], cal441: Dict[str, Any],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    c_free_pre = round(shutil.disk_usage("C:\\").free / 1e9, 3)
    assert c_free_pre >= 10.0, f"C: free {c_free_pre} GB < 10.0 GB!"
    items, meta = ev_s2._build_phase_a_catalog(br, root, helpers)
    # C3-N1 / C8 manifest/split check
    pa_mfiles = [
        br / "benchmarks/G04/tier_b_dev/manifest.json",
        br / "benchmarks/G04/tier_a_dev/manifest.json",
        br / "benchmarks/G03/tier_b_dev/manifest.json",
        br / "benchmarks/G03/tier_a_dev/manifest.json",
        br / "benchmarks/G02/tier_b_dev/manifest.json",
        br / "benchmarks/G01/dev/manifest.json",
    ]
    mp_strs, mp_splits = _read_manifest_splits(pa_mfiles)
    mpaths = [it["audio_abs"] for it in items] + mp_strs
    assert_not_blind_cached(args.run_tag, str(out_dir), mpaths, mp_splits, bool(args.reuse_s2a_dir or args.reuse_s2b_dir or args.reuse_s3a_dir), bool(args.proxy_cache))

    arm_specs = list(PHASE_A_S3_ARMS)
    items_sorted = sorted(items, key=lambda d: (-int(d["weight"]), d["key"]))
    items_key_sorted = sorted(items, key=lambda d: d["key"])
    nw = max(1, min(int(args.workers), len(items_sorted)))

    print(f"[G04-S3a Phase A] items={len(items)} arms={[a[0] for a in arm_specs]} workers={nw} C_free={c_free_pre}GB", flush=True)
    ctx = mp.get_context("spawn")
    work_q = ctx.Queue()
    for it in items_sorted:
        work_q.put(it)
    for _ in range(nw):
        work_q.put(None)
    out_q = ctx.Queue()
    procs = [ctx.Process(target=_worker_fn_a, args=(wid, str(obs_p), str(ev_s2_p), cal48, cal441, arm_specs, work_q, out_q)) for wid in range(nw)]
    for p in procs:
        p.start()
    raw, inits, meta_w, wt = ev_s2._collect_stream(procs, out_q, "ITEM", "DONE", args.worker_timeout_s, join_procs=True)
    print(f"[G04-S3a Phase A] workers done in {time.perf_counter()-t0:.2f}s (init max={max(inits):.1f}s, worker min/max={min(wt.values()):.1f}/{max(wt.values()):.1f}s)", flush=True)

    sil_map = dict(meta_w["silent_fp_2"])
    wn_map = dict(meta_w["white_noise_no_ref"])
    rows_out: Dict[str, Any] = {}
    for aid, s2m, em, comp in arm_specs:
        row = ev_s2._score_phase_a_arm(aid, raw, items_key_sorted, meta, sil_map.get(aid))
        # D-S3-7: explicitly populate R0_06_trap_clack_and_tremolo in both g04_ta_ctrls & g03_ta_ctrls
        for pref, dst in (("G04_TA", "g04_ta_ctrls"), ("G03_TA", "g03_ta_ctrls")):
            kr06 = f"{pref}::R0_06_trap_clack_and_tremolo"
            if kr06 in raw:
                row[dst]["R0_06_trap_clack_and_tremolo"] = ev_s2._score_matrix_a(raw[kr06]["scores"][aid], meta[kr06]["clusters"], meta[kr06]["gt"])
        # Aggregate Track C diagnostic counters
        c_cnt: Dict[str, int] = collections.Counter()
        nmf_sw: List[float] = []
        for it in items_key_sorted:
            dg = raw[it["key"]]["diag"].get(aid, {})
            for ck, cv in dg.items():
                if ck == "nmf_swap_diff":
                    nmf_sw.append(float(cv))
                elif isinstance(cv, (int, np.integer)):
                    c_cnt[ck] += int(cv)
        row["white_noise_no_ref"] = int(wn_map.get(aid, 0))
        row["s3_c_diag"] = dict(sorted(c_cnt.items()))
        row["nmf_swap_max_diff"] = max(nmf_sw) if nmf_sw else None
        row["arm_spec"] = {"s2a_mode": s2m, "extra_mode": em, "complexity": comp, "causality": "frame-local-f3kron" if em == "none" else "non-causal"}
        rows_out[aid] = row

    ref = rows_out["s3_p_0_ref"]
    gates: Dict[str, Dict[str, bool]] = {}
    for aid, _, _, _ in arm_specs:
        g17 = ev_s2._eval_phase_a_gates(aid, rows_out[aid], ref)
        g17["white_noise_no_ref_0"] = (int(rows_out[aid]["white_noise_no_ref"]) == 0)
        assert len(g17) == 18
        gates[aid] = g17

    # Exact parity checks (0.0)
    r0 = rows_out["s3_p_0_ref"]; sk = rows_out["s3_p_skirt12"]
    parity = {
        "s3_p_0_ref_g04_diff": round(float(r0["g04_tb_slices"]["all_8"]["snd_f1"]) - 0.4655, 6),
        "s3_p_0_ref_g03_diff": round(float(r0["g03_tb_slices"]["all_12"]["snd_f1"]) - 0.4686, 6),
        "s3_p_0_ref_g02_diff": round(float(r0["g02_tb"]["snd_f1"]) - 0.5538, 6),
        "s3_p_skirt12_g04_diff": round(float(sk["g04_tb_slices"]["all_8"]["snd_f1"]) - 0.4689, 6),
        "s3_p_skirt12_g03_diff": round(float(sk["g03_tb_slices"]["all_12"]["snd_f1"]) - 0.4689, 6),
        "s3_p_skirt12_g02_diff": round(float(sk["g02_tb"]["snd_f1"]) - 0.5534, 6),
    }

    # Deterministic Track C advancement rule (§5.1, D-S3-7, stored 4-dp)
    sk_g4 = float(sk["g04_tb_slices"]["all_8"]["snd_f1"])
    sk_g3 = float(sk["g03_tb_slices"]["all_12"]["snd_f1"])
    comp_map = {a: c for a, _, _, c in arm_specs}
    mode_map = {a: em for a, _, em, _ in arm_specs}

    def _rk_c(aid: str) -> Tuple[float, float, float, float, int]:
        r = rows_out[aid]
        return (
            float(r["g04_tb_slices"]["all_8"]["snd_f1"]),
            float(r["g03_tb_slices"]["all_12"]["snd_f1"]),
            float(r["g04_tb_slices"]["4trk"]["snd_f1"]),
            float(r["g02_tb"]["snd_f1"]),
            -int(comp_map[aid]),
        )

    c_ids = ["s3_c1_hyb_raw0", "s3_c2_hyb_scur", "s3_c3_hyb_scur_fl10"]
    c_clean = [
        a for a in c_ids
        if all(gates[a].values()) and _ge_d(rows_out[a]["g04_ta_ctrls"]["R0_06_trap_clack_and_tremolo"]["raw"]["f1"], 1.0000)
    ]
    c_beat = [
        a for a in c_clean
        if _gt_d(rows_out[a]["g04_tb_slices"]["all_8"]["snd_f1"], sk_g4) or _gt_d(rows_out[a]["g03_tb_slices"]["all_12"]["snd_f1"], sk_g3)
    ]
    c_fb = [
        a for a in c_clean
        if _ge_d(rows_out[a]["g04_tb_slices"]["all_8"]["snd_f1"] - sk_g4, -0.0005) and _ge_d(rows_out[a]["g03_tb_slices"]["all_12"]["snd_f1"] - sk_g3, -0.0005)
    ]
    if c_beat:
        best_c = max(c_beat, key=_rk_c); adv_reason = "beats_skirt12_g04_or_g03"
    elif c_fb:
        best_c = max(c_fb, key=_rk_c); adv_reason = "fallback_within_0.0005_both"
    else:
        best_c = None; adv_reason = "s3_oc1_falsified_none_qualified"

    sha_post = _verify_shas(tracked, exp_map, sha_pre, "PHASE_A")
    c_free_post = round(shutil.disk_usage("C:\\").free / 1e9, 3)
    payload: Dict[str, Any] = {
        "schema": "g04_s3_phase_a_v1",
        "run_tag": args.run_tag,
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": round(time.perf_counter() - t0, 2),
        "workers": nw,
        "worker_times_s": {str(k): v for k, v in sorted(wt.items())},
        "n_items": len(items),
        "blind_v4_queries_opened": 0,
        "retired_blind_queries": 0,
        "enrollment_files_touched": 0,
        "bank_files_touched": 0,
        "c_free_gb_pre": c_free_pre,
        "c_free_gb_post": c_free_post,
        "sha_pre_eq_post": True,
        "n_shas_verified": len(sha_post),
        "shas_verified": {k: sha_post[k] for k in sorted(sha_post)},
        "cal_meta": {
            "cal48_drel": float(cal48["g04s2_nmf_ls_drel"]),
            "cal441_drel": float(cal441["g04s2_nmf_ls_drel"]),
            "cal48_g04s2": meta_w["cal48_g04s2"],
            "cal441_g04s2": meta_w["cal441_g04s2"],
            "silent_fp_2": dict(sorted(sil_map.items())),
            "white_noise_no_ref": dict(sorted(wn_map.items())),
            "pins": meta_w["pins"],
        },
        "inharmonicity_probe": {"skipped": True, "reason": "parked_mono_probe_Entry066"},
        "parity": parity,
        "track_c_advancement": {
            "skirt12_g04_tb": sk_g4, "skirt12_g03_tb": sk_g3,
            "clean_18_and_r0_06": c_clean, "beating_skirt12": c_beat, "fallback_within_0005": c_fb,
            "best_arm": best_c, "best_extra_mode": mode_map[best_c] if best_c else None,
            "reason": adv_reason,
        },
        "gates": {k: gates[k] for k in sorted(gates)},
        "rows": {k: rows_out[k] for k in sorted(rows_out)},
    }
    nf = int(ev_s2._check_nonfinite(payload))
    payload["nonfinite_count"] = nf
    assert nf == 0, f"Found {nf} non-finite values!"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"g04_{args.run_tag}_phase_a_results.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p} ({out_p.stat().st_size} B, sha={sha256_file(out_p)}) | SHA 53/53 | NF=0 | wall={payload['wall_s']}s")
    print(f"[PARITY] {json.dumps(parity)}")
    print(f"[TRACK_C] best={best_c} mode={mode_map.get(best_c)} reason={adv_reason} clean={c_clean}")
    for aid, _, _, _ in arm_specs:
        r = rows_out[aid]; g4s = r["g04_tb_slices"]; g3s = r["g03_tb_slices"]
        fails = [gk for gk, gv in gates[aid].items() if not gv]
        r06_4 = r["g04_ta_ctrls"]["R0_06_trap_clack_and_tremolo"]["raw"]["f1"]
        r06_3 = r["g03_ta_ctrls"]["R0_06_trap_clack_and_tremolo"]["raw"]["f1"]
        print(f"  {aid:22s} G4={g4s['all_8']['snd_f1']:.4f} 4t={g4s['4trk']['snd_f1']:.4f} G3={g3s['all_12']['snd_f1']:.4f} G2={r['g02_tb']['snd_f1']:.4f} TA8={r['g04_ta_macro_8']:.4f} R0={r['g04_ta_by_tier']['R0']:.4f} R06={r06_4:.4f}/{r06_3:.4f} wn={r['white_noise_no_ref']} gates={18-len(fails)}/18 diag={r['s3_c_diag']} fail={fails}")
    return payload


def _s3b_extra_fields(scored: Dict[str, Any]) -> Dict[str, Any]:
    """Uniform `D-S3b-3` companion logging for both live and `T1.1`-imported arms."""
    s4 = scored["g04_tb_slices"]["all_8"]
    s3 = scored["shield"]["g03_tb"]["all_12"]
    g2 = scored["shield"]["g02_tb"]
    r06 = scored["g04_ta_key_ctrls"]["R0_06_trap_clack_and_tremolo"]
    idsw4 = int(s4.get("id_switches_snd", 0))
    tp4 = int(s4.get("total_tp_snd", 0))
    idsw3 = int(s3.get("id_switches_snd", 0))
    tp3 = int(s3.get("total_tp_snd", 0))
    r0_tier = scored.get("g04_ta_by_tier", {}).get("R0", {})
    r0_m50 = float(r0_tier["m50"]) if isinstance(r0_tier, dict) and "m50" in r0_tier else 0.0
    return {
        "idsw_per_tp_snd": round(idsw4 / max(1, tp4), 4),
        "g03_idsw_per_tp_snd": round(idsw3 / max(1, tp3), 4),
        "g02_tb_id_switches": int(g2.get("id_switches", 0)),
        "g02_tb_track_f1": float(g2.get("track_f1", 0.0)),
        "g04_ta_r0_m50": round(r0_m50, 4),
        "r0_06_trem_ev": int(r06["extra"]["trem_ev"]),
        "r0_06_m50": float(r06["m50"]),
    }


def _score_live_b_arm(
    aid: str, spec: Dict[str, Any], raw_res: Dict[str, Any], items: Sequence[Dict[str, Any]],
    meta_store: Dict[str, Any], ora_f3: Any, cls_map: Any, mods: Dict[str, Any], ev_s2: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, bool]]:
    ev_g04, ev_g03, ev_g02_s3b, ev_g02, ev_s2m = mods["ev_g04"], mods["ev_g03"], mods["ev_g02_s3b"], mods["ev_g02"], mods["ev_s2m"]
    g03_s2, b1_m, s3b_m, helpers = mods["g03_s2"], mods["b1_m"], mods["s3b_m"], mods["helpers"]
    scored = ev_g04._score_arm(aid, raw_res, items, meta_store, ora_f3, cls_map, g03_s2, ev_g03, ev_g02_s3b, ev_g02, ev_s2m, b1_m, s3b_m, helpers)
    g2_rows, _ = ev_s2._score_g02_tb_per_item(aid, raw_res, items, meta_store, cls_map, g03_s2, ev_g02_s3b, ev_g02, ev_s2m, b1_m)
    scored["shield"]["g02_tb"]["per_item"] = g2_rows
    scored["shield"]["g02_tb"].pop("m50_snd_unrounded", None)
    scored["shield"]["g02_tb"]["m50_snd_mean_of_4dp"] = float(sum(float(r["m50_snd"]) for r in g2_rows) / max(1, len(g2_rows)))
    # Per-ID G01 A5 logging (4 exact IDs)
    a5_per_id: Dict[str, Any] = {}
    for eid in G01_A5_SYNC_IDS:
        ka = f"G01_TA::{eid}"
        if ka in raw_res and aid in raw_res[ka]["events"]:
            ev = raw_res[ka]["events"][aid]
            gt = meta_store[ka]["gt"]
            se = (len(ev) == len(gt) and sorted({int(e["pitch_midi"]) for e in ev}) == sorted({int(n["pitch_midi"]) for n in gt}))
            a5_per_id[eid] = {"sync_exact": bool(se), "n_events": len(ev), "pitches": sorted(int(e["pitch_midi"]) for e in ev)}
    scored["shield"]["g01_ta_a5"]["per_id"] = a5_per_id

    k06 = "G04_TA::M7_06_ctrl_staccato_restrike_no_merge"
    m06 = ev_g02.match_mirex_events(meta_store[k06]["gt"], raw_res[k06]["events"][aid], 0.050, False)
    ex06 = scored["g04_ta_key_ctrls"]["M7_06_ctrl_staccato_restrike_no_merge"]["extra"]
    ex06["m50_tp"] = int(m06["tp"]); ex06["non_merge_ge5_tp"] = bool(int(ex06["same_pitch_ev"]) >= 5 and int(m06["tp"]) >= 5)
    k07 = "G04_TA::M7_07_strum_colocated_octaves"
    m07 = ev_g02.match_mirex_events(meta_store[k07]["gt"], raw_res[k07]["events"][aid], 0.050, False)
    tp7, fp7, fn7 = int(m07["tp"]), int(m07["fp"]), int(m07["fn"])
    fr07 = Fraction(2 * tp7, max(1, 2 * tp7 + fp7 + fn7))
    k08 = "G04_TA::M7_08_ctrl_single_pluck_no_oct_async"
    ev08 = raw_res[k08]["events"][aid]
    ex08 = scored["g04_ta_key_ctrls"]["M7_08_ctrl_single_pluck_no_oct_async"]["extra"]
    ex08["oct_halluc_dur_s"] = ev_s2._oct_halluc_dur_s(meta_store[k08]["gt"], ev08)
    k62_evs = sorted([float(e["onset_s"]) for e in ev08 if int(e["pitch_midi"]) == 62])
    k62_on = k62_evs[0] if k62_evs else None
    g3_m6_oct = {
        it["eid"]: ev_g03._octave_hallucinations(meta_store[it["key"]]["gt"], raw_res[it["key"]]["events"][aid])
        for it in sorted(items, key=lambda d: d["key"]) if it["suite"] == "G03_TA" and it["eid"].startswith(("M6_07", "M6_08"))
    }
    scored["shield"]["g03_ta"]["m6_07_08_oct"] = g3_m6_oct

    g04_short = non_eof_short = 0
    short_tuples: List[List[Any]] = []
    for it in sorted(items, key=lambda d: d["key"]):
        dur_it = float(it["dur_s"])
        for e in raw_res[it["key"]]["events"][aid]:
            on_s, off_s = float(e["onset_s"]), float(e["offset_s"])
            if off_s - on_s < 0.040 - 1e-12:
                short_tuples.append([str(it["key"]), int(e["pitch_midi"]), round(on_s, 6), round(off_s, 6)])
                if it["suite"].startswith("G04_"):
                    g04_short += 1
                if off_s < dur_it - 0.005:
                    non_eof_short += 1
    short_tuples.sort()
    scored["short_lt_40ms_detail"] = {
        "g04_short_lt_40ms": g04_short, "short_lt_40ms_non_eof": non_eof_short,
        "subset_of_allowed_preexist": bool({tuple(x) for x in short_tuples} <= ev_s2.ALLOWED_PREEXIST_SHORT_40MS),
        "short_lt_40ms_tuples": short_tuples,
    }
    for sk in ("G03", "G02"):
        rk1 = f"{sk}_TA::R0_01_scale_05x_3trk_plate"; rk2 = f"{sk}_TA::R0_02_scale_20x_3trk_plate"
        scored[f"r0_scale_inv_{sk.lower()}"] = ev_g04._r0_compare(raw_res[rk1]["events"][aid], raw_res[rk2]["events"][aid], s3b_m._ari)
    tb_rows = scored["g04_tb_per_item"]
    smf = [r for r in tb_rows if r.get("is_short_med_release") is False]
    smf_dm = round(sum(r["n_pred"] for r in smf) / max(1, sum(r["n_gt"] for r in smf)), 4) if smf else 0.0
    d2 = float(scored["g04_tb_slices"]["2trk"]["density_micro"]); d4 = float(scored["g04_tb_slices"]["4trk"]["density_micro"])
    scored["g04_s2_extra"] = {"short_med_rel_F_density_micro": smf_dm, "d2_over_d4": round(d2 / max(d4, 1e-12), 4)}

    ps: Dict[str, Any] = collections.Counter()
    tr_s3: Dict[str, int] = collections.Counter()
    min_mp: List[int] = []
    for it in sorted(items, key=lambda d: d["key"]):
        dg = raw_res[it["key"]]["diag"][aid]
        for pk, pv in dg["proxy"].items():
            if pk == "min_max_poly_seen":
                if int(dg["proxy"].get("n_calls", 0)) > 0 and int(pv) < 999:
                    min_mp.append(int(pv))
            elif isinstance(pv, (int, np.integer)):
                ps[pk] += int(pv)
        for tk in ("n_r4_s7b_admit", "n_r4_s7b_am_cd_rej", "n_d1_res_fm", "n_d2_s8_rescue"):
            tr_s3[tk] += int(dg["tracker"].get(tk, 0))
    ps_d = dict(sorted(ps.items())); ps_d["min_max_poly_seen"] = min(min_mp) if min_mp else None

    g4_v = float(scored["g04_tb_slices"]["all_8"]["m50_snd"])
    g3_v = float(scored["shield"]["g03_tb"]["all_12"]["m50_snd"])
    g2_v = float(scored["shield"]["g02_tb"]["m50_snd"])
    g1_v = float(scored["shield"]["g01_tb"]["m50"])
    g4d05_n = next((int(r["n_pred"]) for r in tb_rows if r.get("arrangement_id") == "g4d_05"), 0)
    scored["g04_s3_extra"] = {
        "causality_tag": spec["causality_tag"],
        "macro4": round((g4_v + g3_v + g2_v + g1_v) / 4.0, 4),
        "w30": round((8.0 * g4_v + 12.0 * g3_v + 6.0 * g2_v + 4.0 * g1_v) / 30.0, 4),
        "m7_07_exact_frac": f"{fr07.numerator}/{fr07.denominator}",
        "m7_07_ge_4_9": bool(fr07 >= Fraction(4, 9)),
        "m7_08_k62_onset_s": k62_on,
        "m7_08_k62_latency_s": round(k62_on - 0.325, 4) if k62_on is not None else None,
        "g4d_05_n_pred": g4d05_n,
        "tracker_s3_counters": dict(sorted(tr_s3.items())),
        **_s3b_extra_fields(scored),
    }
    gates = _eval_phase_b_43_gates(aid, scored, spec["chassis"] == "s1b_core_12", is_ref=False)
    return scored, ps_d, gates


def _eval_phase_b_43_gates(aid: str, a: Dict[str, Any], is_core: bool, is_ref: bool) -> Dict[str, bool]:
    s = a["g04_tb_slices"]["all_8"]; rd = a["g04_ta_rest"]; kc = a["g04_ta_key_ctrls"]; sh = a["shield"]; sd = a["short_lt_40ms_detail"]
    ta_map = {r["excerpt_id"]: r for r in a["g04_ta_all_rows"]}
    g4_m67 = kc["M6_07_ctrl_bright_single_no_oct"]["extra"]; g4_m68 = kc["M6_08_ctrl_solo_then_chord_no_oct"]["extra"]
    g3_m6_oct = sh["g03_ta"]["m6_07_08_oct"]
    ex08 = kc["M7_08_ctrl_single_pluck_no_oct_async"]["extra"]
    ex06 = kc["M7_06_ctrl_staccato_restrike_no_merge"]["extra"]
    g: Dict[str, bool] = {
        "g04_r0_exact": bool(a["r0_scale_inv_g04"].get("events_identical")) and bool(a["r0_scale_inv_g04"].get("tracks_exact")),
        "g03_r0_exact": bool(a["r0_scale_inv_g03"].get("events_identical")) and bool(a["r0_scale_inv_g03"].get("tracks_exact")),
        "g02_r0_exact": bool(a["r0_scale_inv_g02"].get("events_identical")) and bool(a["r0_scale_inv_g02"].get("tracks_exact")),
        "no_overlaps": int(a["same_pitch_overlaps"]) == 0,
        "no_nonpos": int(a["nonpos_dur"]) == 0,
        "g04_short_lt_40ms_0": int(sd["g04_short_lt_40ms"]) == 0,
        "short_lt_40ms_non_eof_0": int(sd["short_lt_40ms_non_eof"]) == 0,
        "short_lt_40ms_subset_preexist": bool(sd["subset_of_allowed_preexist"]),
        "g04_ded_rest_0": int(rd["dedicated_trap_fp"]) == 0 and int(rd["dedicated_trap_tot"]) == 35,
        "g04_mix_rest_0": int(rd["mixed_reverb_dedup_fp"]) == 0 and int(rd["mixed_reverb_dedup_tot"]) == 51,
        "g04_m6_07_08_oct_0": int(g4_m67["oct_halluc_ev"]) == 0 and int(g4_m68["oct_halluc_ev"]) == 0,
        "g04_m6_07_08_other_0": int(g4_m67.get("other_wrong_pitch_ev", 0)) == 0 and int(g4_m68.get("other_wrong_pitch_ev", 0)) == 0,
        "g03_m6_07_08_oct_0": len(g3_m6_oct) == 2 and all(int(v.get("oct_halluc_ev", 99)) == 0 for v in g3_m6_oct.values()),
        "g03_m6_07_08_other_0": len(g3_m6_oct) == 2 and all(int(v.get("other_wrong_pitch_ev", 99)) == 0 for v in g3_m6_oct.values()),
        "m7_08_oct_ok": (int(ex08["oct_halluc_ev"]) <= 1 if is_ref else int(ex08["oct_halluc_ev"]) == 0) and _le_d(ex08["oct_halluc_dur_s"], 0.04 if is_ref else 0.0),
        "m7_08_other_le_1": int(ex08["other_wrong_pitch_ev"]) <= 1,
        "m7_06_ok": bool(ex06["non_merge_ge5_tp"]) if is_core else (int(ex06["same_pitch_ev"]) >= 3),
        "m7_03_ok": (int(kc["M7_03_plate_overlap_m6dB_rt14"]["n_pred"]) == 3) if is_core else True,
        "m7_10_fp_le_1": int(kc["M7_10_ctrl_perc_bleed_sparse"]["extra"]["fp_ev"]) <= 1,
        "m1_08_fp_le_5": int(kc["M1_08_ctrl_2trk_mod_bed_only"]["extra"]["fp_ev"]) <= 5,
        "r0_06_ok": int(kc["R0_06_trap_clack_and_tremolo"]["extra"]["clack_ev"]) <= 1 and int(kc["R0_06_trap_clack_and_tremolo"]["extra"]["trem_ev"]) <= 3,
        "m2_04_off_ge_05": _ge_d(kc["M2_04_ctrl_hold_under_release"]["off50"], 0.50),
        "m3_05_k1": int(kc["M3_05_ctrl_linked_stack_1trk"]["k_hat"]) == 1,
        "m5_01_02_1": _ge_d(kc["M5_01_trap_slapback_mono_180ms"]["m50"], 1.0) and _ge_d(kc["M5_02_trap_slapback_pingpong_375ms"]["m50"], 1.0),
        "m5_03_04_1": _ge_d(ta_map["M5_03_restrike_260ms_ffff"]["m50"], 1.0) and _ge_d(ta_map["M5_04_restrike_500ms_ffmf"]["m50"], 1.0),
        "sweep_ok": (int(a["reverb_sweep"]["rest_fp"]) <= 1) if is_core else (int(a["reverb_sweep"]["rest_fp"]) <= 6),
        "g03_rest_0": int(sh["g03_ta"]["rest_fp"]) == 0 and int(sh["g03_ta"]["rest_tot"]) == 54,
        "g02_rest_0": int(sh["g02_ta"]["rest_fp"]) == 0 and int(sh["g02_ta"]["rest_tot"]) == 54,
        "g01_rest_0": int(sh["g01_ta_a5"]["rest_fp"]) == 0 and int(sh["g01_ta_a5"]["rest_tot"]) == 36,
        "g01_a5_sync_0": int(sh["g01_ta_a5"]["sync_ctrl_fp"]) == 0,
        "g03_tb_nonreg": _ge_d(sh["g03_tb"]["all_12"]["m50_snd"], 0.2817),
        "g03_ta7_nonreg": _ge_d(sh["g03_ta"]["ta7"], 0.7783),
        "g02_tb_nonreg": _ge_d(sh["g02_tb"]["m50_snd"], 0.4475),
        "g01_tb_nonreg": _ge_d(sh["g01_tb"]["m50"], 0.3982),
        "ta8_nonreg": _ge_d(a["g04_ta_macro_8"], 0.7950),
        "floor_m50": _ge_d(s["m50_snd"], 0.2500),
        "floor_off50": _ge_d(s["off50_snd"], 0.0900),
        "floor_fr100": _ge_d(s["fr100_snd"], 0.3800),
        "floor_tf1": _ge_d(s["track_f1_snd"], 0.2200),
        "cap_2trk_dens": _le_d(a["g04_tb_slices"]["2trk"]["density_micro"], 1.1500),
        "cap_all8_dens": _le_d(s["density_micro"], 1.1000),
        # G04-S3 additions (#42, #43; C7: wire m7_07_nonreg directly to exact Fraction(4, 9) m7_07_ge_4_9)
        "m7_07_nonreg": bool(a["g04_s3_extra"]["m7_07_ge_4_9"]),
        "m7_10_fp_0": int(kc["M7_10_ctrl_perc_bleed_sparse"]["extra"]["fp_ev"]) == 0,
    }
    assert len(g) == 43
    return g


def _dispatch_b_pass(
    label: str, items_sched: Sequence[Dict[str, Any]], jobs: Sequence[Tuple[Dict[str, Any], List[Dict[str, Any]]]],
    obs_p: Path, ev_s2_p: Path, ev_s2: Any, cal48: Dict[str, Any], cal441: Dict[str, Any],
    workers: int, use_proxy_cache: bool, timeout_s: float,
) -> Tuple[Dict[str, Any], Dict[int, float], float]:
    t0 = time.perf_counter()
    nw = max(1, min(int(workers), len(jobs)))
    ctx = mp.get_context("spawn")
    wq = ctx.Queue()
    for jb in jobs:
        wq.put(jb)
    for _ in range(nw):
        wq.put(None)
    oq = ctx.Queue()
    print(f"[{label}] jobs={len(jobs)} workers={nw} proxy_cache={use_proxy_cache}", flush=True)
    procs = [ctx.Process(target=_worker_fn_b, args=(wid, str(obs_p), str(ev_s2_p), cal48, cal441, wq, use_proxy_cache, oq)) for wid in range(nw)]
    for p in procs:
        p.start()
    raw, inits, _, wt = ev_s2._collect_stream(procs, oq, "ITEM", "DONE", timeout_s, join_procs=True)
    ws = round(time.perf_counter() - t0, 2)
    print(f"[{label}] done in {ws}s (init max={max(inits):.1f}s, worker min/max={min(wt.values()):.1f}/{max(wt.values()):.1f}s)", flush=True)
    return raw, wt, ws


def _verify_and_import_t11(
    new_aid: str, old_aid: str, raw_sent: Dict[str, Any], src_res: Dict[str, Any], src_ev: Dict[str, Any],
    items: Sequence[Dict[str, Any]], meta_store: Dict[str, Any], cls_map: Any, mods: Dict[str, Any], ev_s2: Any,
    is_core: bool, is_ref: bool,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, bool], float, Dict[str, Any]]:
    max_d = 0.0
    for sk in ev_s2.T11_SENTINEL_KEYS:
        if sk.startswith(("G04_TB::", "G04_TA::")):
            en = raw_sent[sk]["events"][new_aid]; eo = src_ev[sk][old_aid]
            if len(en) != len(eo):
                raise RuntimeError(f"[T1.1 HARD STOP] {new_aid} {sk} len {len(en)} != {len(eo)}")
            for ea, eb in zip(en, eo):
                if int(ea["pitch_midi"]) != int(eb["pitch_midi"]) or str(ea["track_id"]) != str(eb["track_id"]):
                    raise RuntimeError(f"[T1.1 HARD STOP] {new_aid} {sk} mismatch {ea} != {eb}")
                max_d = max(max_d, abs(float(ea["onset_s"]) - float(eb["onset_s"])), abs(float(ea["offset_s"]) - float(eb["offset_s"])))
    g2_rows, g2_agg = ev_s2._score_g02_tb_per_item(new_aid, raw_sent, items, meta_store, cls_map, mods["g03_s2"], mods["ev_g02_s3b"], mods["ev_g02"], mods["ev_s2m"], mods["b1_m"])
    old_g2 = src_res["arms"][old_aid]["shield"]["g02_tb"]
    for fk in ("n", "m50_raw", "m50_snd", "track_f1", "id_switches"):
        max_d = max(max_d, abs(float(g2_agg[fk]) - float(old_g2[fk])))
    if max_d != 0.0:
        raise RuntimeError(f"[T1.1 HARD STOP] {new_aid} sentinel max_diff={max_d} != 0.0!")
    scored = copy.deepcopy(src_res["arms"][old_aid])
    scored["shield"]["g02_tb"]["per_item"] = g2_rows
    scored["shield"]["g02_tb"].pop("m50_snd_unrounded", None)
    scored["shield"]["g02_tb"]["m50_snd_mean_of_4dp"] = float(sum(float(r["m50_snd"]) for r in g2_rows) / max(1, len(g2_rows)))
    old_per_id = scored["shield"]["g01_ta_a5"].get("per_id")
    scored["shield"]["g01_ta_a5"]["per_id"] = copy.deepcopy(old_per_id) if isinstance(old_per_id, dict) else "inherited_all_zero_4of4"
    g4_v = float(scored["g04_tb_slices"]["all_8"]["m50_snd"])
    g3_v = float(scored["shield"]["g03_tb"]["all_12"]["m50_snd"])
    g2_v = float(scored["shield"]["g02_tb"]["m50_snd"])
    g1_v = float(scored["shield"]["g01_tb"]["m50"])
    k07 = "G04_TA::M7_07_strum_colocated_octaves"
    ev07 = src_ev[k07][old_aid]
    m07 = mods["ev_g02"].match_mirex_events(meta_store[k07]["gt"], ev07, 0.050, False)
    tp7, fp7, fn7 = int(m07["tp"]), int(m07["fp"]), int(m07["fn"])
    fr07 = Fraction(2 * tp7, max(1, 2 * tp7 + fp7 + fn7))
    fr07_str = f"{fr07.numerator}/{fr07.denominator}"
    old_extra = src_res["arms"][old_aid].get("g04_s3_extra", {}) if isinstance(src_res["arms"][old_aid].get("g04_s3_extra"), dict) else {}
    if isinstance(old_extra.get("m7_07_exact_frac"), str) and "/" in old_extra["m7_07_exact_frac"]:
        assert old_extra["m7_07_exact_frac"] == fr07_str, f"T1.1 M7_07 frac mismatch {new_aid}: {old_extra['m7_07_exact_frac']} != {fr07_str}"
    ev08 = src_ev["G04_TA::M7_08_ctrl_single_pluck_no_oct_async"][old_aid]
    k62_evs = sorted([float(e["onset_s"]) for e in ev08 if int(e["pitch_midi"]) == 62])
    k62_on = k62_evs[0] if k62_evs else None
    g4d05_n = next((int(r["n_pred"]) for r in scored["g04_tb_per_item"] if r.get("arrangement_id") == "g4d_05"), 0)
    old_cnt = old_extra.get("tracker_s3_counters", {}) if isinstance(old_extra.get("tracker_s3_counters"), dict) else {}
    tr_cnt = {
        tk: int(old_cnt.get(tk, 0))
        for tk in ("n_d1_res_fm", "n_d2_s8_rescue", "n_r4_s7b_admit", "n_r4_s7b_am_cd_rej")
    }
    scored["g04_s3_extra"] = {
        "causality_tag": str(old_extra.get("causality_tag", "frame-local-f3kron")),
        "macro4": round((g4_v + g3_v + g2_v + g1_v) / 4.0, 4),
        "w30": round((8.0 * g4_v + 12.0 * g3_v + 6.0 * g2_v + 4.0 * g1_v) / 30.0, 4),
        "m7_07_exact_frac": fr07_str,
        "m7_07_ge_4_9": bool(fr07 >= Fraction(4, 9)),
        "m7_08_k62_onset_s": k62_on,
        "m7_08_k62_latency_s": round(k62_on - 0.325, 4) if k62_on is not None else None,
        "g4d_05_n_pred": g4d05_n,
        "tracker_s3_counters": tr_cnt,
        **_s3b_extra_fields(scored),
        "reused_from": old_aid,
    }
    gates = _eval_phase_b_43_gates(new_aid, scored, is_core=is_core, is_ref=is_ref)
    return scored, copy.deepcopy(src_res["proxy_summary"][old_aid]), gates, max_d, {"live": g2_agg, "src": {k: old_g2[k] for k in ("n", "m50_raw", "m50_snd", "track_f1", "id_switches")}}


def _cont_gate_gap(a: Dict[str, Any], gk: str) -> Tuple[float, float, float]:
    """`C5`: return `(value, threshold, positive_violation_gap)` for any continuous Phase B gate."""
    s = a["g04_tb_slices"]["all_8"]; kc = a["g04_ta_key_ctrls"]; sh = a["shield"]
    if gk == "m2_04_off_ge_05":
        v, thr, hi = float(kc["M2_04_ctrl_hold_under_release"]["off50"]), 0.50, False
    elif gk == "m5_01_02_1":
        v = min(float(kc["M5_01_trap_slapback_mono_180ms"]["m50"]), float(kc["M5_02_trap_slapback_pingpong_375ms"]["m50"]))
        thr, hi = 1.0, False
    elif gk == "m5_03_04_1":
        ta_map = {r["excerpt_id"]: r for r in a["g04_ta_all_rows"]}
        v = min(float(ta_map["M5_03_restrike_260ms_ffff"]["m50"]), float(ta_map["M5_04_restrike_500ms_ffmf"]["m50"]))
        thr, hi = 1.0, False
    elif gk == "g03_tb_nonreg":
        v, thr, hi = float(sh["g03_tb"]["all_12"]["m50_snd"]), 0.2817, False
    elif gk == "g03_ta7_nonreg":
        v, thr, hi = float(sh["g03_ta"]["ta7"]), 0.7783, False
    elif gk == "g02_tb_nonreg":
        v, thr, hi = float(sh["g02_tb"]["m50_snd"]), 0.4475, False
    elif gk == "g01_tb_nonreg":
        v, thr, hi = float(sh["g01_tb"]["m50"]), 0.3982, False
    elif gk == "ta8_nonreg":
        v, thr, hi = float(a["g04_ta_macro_8"]), 0.7950, False
    elif gk == "floor_m50":
        v, thr, hi = float(s["m50_snd"]), 0.2500, False
    elif gk == "floor_off50":
        v, thr, hi = float(s["off50_snd"]), 0.0900, False
    elif gk == "floor_fr100":
        v, thr, hi = float(s["fr100_snd"]), 0.3800, False
    elif gk == "floor_tf1":
        v, thr, hi = float(s["track_f1_snd"]), 0.2200, False
    elif gk == "cap_2trk_dens":
        v, thr, hi = float(a["g04_tb_slices"]["2trk"]["density_micro"]), 1.1500, True
    elif gk == "cap_all8_dens":
        v, thr, hi = float(s["density_micro"]), 1.1000, True
    elif gk == "m7_07_nonreg":
        v, thr, hi = float(kc["M7_07_strum_colocated_octaves"]["m50"]), float(Fraction(4, 9)), False
    else:
        raise KeyError(f"Unknown continuous Phase B gate: {gk}")
    gap = max(0.0, (v - thr) if hi else (thr - v))
    return v, thr, gap


def _select_winner_63(arms_out: Dict[str, Any], gates: Dict[str, Dict[str, bool]], specs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Pre-registered `§6.3` parsimony-first selection rule + `D-S3b-4` `R0_06` tie-break (stored 4-dp scalars)."""
    eligible = [
        aid for aid, sp in specs.items()
        if (not sp.get("is_baseline_ref")) and sp["chassis"] == "s1b_core_12" and all(gates[aid].values())
    ]
    near_1_cont = []
    for aid, sp in specs.items():
        if sp.get("is_baseline_ref") or sp["chassis"] != "s1b_core_12":
            continue
        fails = [gk for gk, gv in gates[aid].items() if not gv]
        if len(fails) == 1 and fails[0] in CONTINUOUS_PHASE_B_GATES:
            val, thr, gap = _cont_gate_gap(arms_out[aid], fails[0])
            if _le_d(gap, 0.002):
                near_1_cont.append({
                    "arm": aid, "failed_gate": fails[0],
                    "value": round(val, 6), "threshold": round(thr, 6), "gap": round(gap, 6),
                })
    if not eligible:
        return {"winner": "s3_0_ref__c12" if "s3_0_ref__c12" in arms_out else None, "is_fallback": True, "eligible_43_of_43": [], "d_s3b_4_applied": [], "near_1_cont_miss_s3b_cands": near_1_cont}
    min_sw = min(int(arms_out[a]["reverb_sweep"]["rest_fp"]) for a in eligible)
    pool = [a for a in eligible if int(arms_out[a]["reverb_sweep"]["rest_fp"]) == min_sw]

    def _d_s3b_4_prefers(x: str, y: str) -> bool:
        fx = set(specs[x].get("flag_set", ()))
        fy = set(specs[y].get("flag_set", ()))
        if ("b2_am_cd" in fx) or (fy != (fx | {"b2_am_cd"})):
            return False
        mx = float(arms_out[x]["g04_tb_slices"]["all_8"]["m50_snd"])
        my = float(arms_out[y]["g04_tb_slices"]["all_8"]["m50_snd"])
        tx = float(arms_out[x]["g04_ta_macro_8"])
        ty = float(arms_out[y]["g04_ta_macro_8"])
        rx = int(arms_out[x]["g04_ta_key_ctrls"]["R0_06_trap_clack_and_tremolo"]["extra"]["trem_ev"])
        ry = int(arms_out[y]["g04_ta_key_ctrls"]["R0_06_trap_clack_and_tremolo"]["extra"]["trem_ev"])
        return _lt_d(abs(my - mx), 0.0015) and _le_d(tx - ty, 0.0050) and (rx >= 3) and (ry <= 2)

    # Step 2a: Parsimony — drop arm if strictly-nested simpler subset is within < +0.0015 (except D-S3b-4 pair)
    keep: List[str] = []
    for a in pool:
        fa = set(specs[a].get("flag_set", ()))
        ma = float(arms_out[a]["g04_tb_slices"]["all_8"]["m50_snd"])
        dom = False
        for b in pool:
            fb = set(specs[b].get("flag_set", ()))
            if fb < fa:
                if _d_s3b_4_prefers(b, a):
                    continue
                mb = float(arms_out[b]["g04_tb_slices"]["all_8"]["m50_snd"])
                if not _ge_d(ma - mb, 0.0015):
                    dom = True
                    break
        if not dom:
            keep.append(a)

    # Step 2b: D-S3b-4 simultaneous replacement over frozen keep snapshot (strictly X vs X + b2_am_cd)
    keep_snap = list(keep)
    drop_x: Set[str] = set()
    d_s3b_4_applied: List[Dict[str, Any]] = []
    for x in keep_snap:
        for y in keep_snap:
            if x != y and _d_s3b_4_prefers(x, y):
                drop_x.add(x)
                d_s3b_4_applied.append({
                    "dropped": x, "kept": y,
                    "m50_x": float(arms_out[x]["g04_tb_slices"]["all_8"]["m50_snd"]),
                    "m50_y": float(arms_out[y]["g04_tb_slices"]["all_8"]["m50_snd"]),
                    "ta8_x": float(arms_out[x]["g04_ta_macro_8"]),
                    "ta8_y": float(arms_out[y]["g04_ta_macro_8"]),
                    "r0_06_trem_x": int(arms_out[x]["g04_ta_key_ctrls"]["R0_06_trap_clack_and_tremolo"]["extra"]["trem_ev"]),
                    "r0_06_trem_y": int(arms_out[y]["g04_ta_key_ctrls"]["R0_06_trap_clack_and_tremolo"]["extra"]["trem_ev"]),
                })
    if drop_x:
        keep = [a for a in keep_snap if a not in drop_x]

    # Causal preference over non-causal twin when |ΔM50_snd| < 0.0015
    if "s3_c_best_causal__c12" in keep and "s3_c_best_nc__c12" in keep:
        mc = float(arms_out["s3_c_best_causal__c12"]["g04_tb_slices"]["all_8"]["m50_snd"])
        mn = float(arms_out["s3_c_best_nc__c12"]["g04_tb_slices"]["all_8"]["m50_snd"])
        if not _ge_d(mn - mc, 0.0015):
            keep = [x for x in keep if x != "s3_c_best_nc__c12"]

    def _rk(a: str) -> Tuple[Any, ...]:
        ar = arms_out[a]; ex = ar["g04_s3_extra"]; kc = ar["g04_ta_key_ctrls"]
        return (
            float(ar["g04_tb_slices"]["all_8"]["m50_snd"]),
            float(ex["macro4"]),
            float(ex["w30"]),
            float(ar["g04_tb_slices"]["4trk"]["m50_snd"]),
            float(kc["M7_08_ctrl_single_pluck_no_oct_async"]["m50"]),
            float(kc["M7_07_strum_colocated_octaves"]["m50"]),
            float(ar["g04_ta_macro_8"]),
            -len(specs[a].get("flag_set", ())),
        )

    winner = max(keep, key=_rk)
    return {"winner": winner, "is_fallback": False, "eligible_43_of_43": eligible, "after_parsimony": keep, "min_sweep_fp": min_sw, "d_s3b_4_applied": d_s3b_4_applied, "near_1_cont_miss_s3b_cands": near_1_cont}


def run_phase_b(
    args: argparse.Namespace, br: Path, root: Path, obs_p: Path, ev_s2_p: Path, ev_s2: Any,
    out_dir: Path, sha_pre: Dict[str, str], tracked: Dict[str, Path], exp_map: Dict[str, str],
    phase_a_res: Optional[Dict[str, Any]], cal48: Dict[str, Any], cal441: Dict[str, Any],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    c_free_pre = round(shutil.disk_usage("C:\\").free / 1e9, 3)
    assert c_free_pre >= 10.0, f"C: free {c_free_pre} GB < 10.0 GB!"
    pa_p = args.phase_a_json or (out_dir / f"g04_{args.run_tag}_phase_a_results.json")
    if phase_a_res is None and pa_p.is_file():
        phase_a_res = json.loads(pa_p.read_text(encoding="utf-8"))
    if phase_a_res is not None:
        for pk, pv in phase_a_res.get("parity", {}).items():
            assert abs(float(pv)) == 0.0, f"Hard stop before Phase B: Phase A parity {pk}={pv}"

    mods = {
        "ev_g04": load_mod("eval_g04_dev_s3m", br / "benchmarks/G04/eval_g04_dev.py"),
        "ev_g03": load_mod("eval_g03_dev_s3m", br / "benchmarks/G03/eval_g03_dev.py"),
        "ev_g02_s3b": load_mod("eval_g02_s3b_s3m", br / "studies/G02_S3_dense_representation/eval_g02_s3b.py"),
        "ev_g02": load_mod("eval_g02_dev_s3m", br / "benchmarks/G02/eval_g02_dev.py"),
        "ev_s2m": load_mod("eval_g02_s2_s3m", br / "studies/G02_S2_track_clustering/eval_g02_s2.py"),
        "helpers": load_mod("g01_adapter_s3m", br / "benchmarks/G01/g01_s04_adapter.py"),
        "g03_s2": load_mod("g03_s2_s3m", br / "studies/G03_F3_representation/g03_s2_observer.py"),
        "b1_m": load_mod("b1_s3m", br / "studies/G01_S3_unified_tracker/g01_s3_observer.py"),
        "s3b_m": load_mod("s3b_s3m", br / "studies/G02_S3_dense_representation/g02_s3b_observer.py"),
    }
    audit = json.loads((br / "studies/G02_S3_dense_representation/dev_patch_pitch_audit.json").read_text(encoding="utf-8"))
    cls_map = {(r["slug"], int(r["track_id"])): str(r["classification"]) for r in audit["tracks"]}
    items, meta_store, mpaths_dict = mods["ev_g04"]._build_catalog(br, root, mods["helpers"], True, True)
    mp_strs, mp_splits = _read_manifest_splits(list(mpaths_dict.values()))
    assert_not_blind_cached(
        args.run_tag, str(out_dir),
        [it["audio_abs"] for it in items] + mp_strs,
        mp_splits,
        bool(args.reuse_s2a_dir or args.reuse_s2b_dir or args.reuse_s3a_dir),
        bool(args.proxy_cache),
    )
    for it in items:
        it["clusters"] = None; it["want_minrun"] = False
    items_sched = sorted(items, key=lambda d: (-int(bool(d["is_long"])), -float(d["dur_s"]), d["key"]))
    items_ks = sorted(items, key=lambda d: d["key"])

    p0b = json.loads((br / "benchmarks/G04/phase0b_baseline/g04_dev_baseline_results.json").read_text(encoding="utf-8"))
    s1b_res = json.loads((br / "studies/G04_S1_tracker_chassis/dev_run_s1b/g04_s1b_results.json").read_text(encoding="utf-8"))
    ora_f3 = p0b["oracles"]["F3_FRAME"]["tier_b_per_item"]

    # T1.1 SHA verification
    s2a_res = s2a_ev = s2b_res = s2b_ev = s3a_res = s3a_ev = None
    reuse_s2a = args.reuse_s2a_dir is not None
    reuse_s2b = args.reuse_s2b_dir is not None
    reuse_s3a = args.reuse_s3a_dir is not None
    if reuse_s2a:
        pr, pe = args.reuse_s2a_dir / "g04_s2a_phase_b_results.json", args.reuse_s2a_dir / "g04_s2a_phase_b_events.json"
        assert sha256_file(pr) == S2A_PIN_RES and sha256_file(pe) == S2A_PIN_EV, "T1.1 s2a SHA mismatch!"
        s2a_res = json.loads(pr.read_text(encoding="utf-8")); s2a_ev = json.loads(pe.read_text(encoding="utf-8"))
    if reuse_s2b:
        pr, pe = args.reuse_s2b_dir / "g04_s2b_phase_b_results.json", args.reuse_s2b_dir / "g04_s2b_phase_b_events.json"
        assert sha256_file(pr) == S2B_PIN_RES and sha256_file(pe) == S2B_PIN_EV, "T1.1 s2b SHA mismatch!"
        s2b_res = json.loads(pr.read_text(encoding="utf-8")); s2b_ev = json.loads(pe.read_text(encoding="utf-8"))
    if reuse_s3a:
        pr, pe = args.reuse_s3a_dir / "g04_s3a_phase_b_results.json", args.reuse_s3a_dir / "g04_s3a_phase_b_events.json"
        assert sha256_file(pr) == S3A_PIN_RES and sha256_file(pe) == S3A_PIN_EV, "T1.1 s3a SHA mismatch!"
        s3a_res = json.loads(pr.read_text(encoding="utf-8")); s3a_ev = json.loads(pe.read_text(encoding="utf-8"))

    # Pass specs
    def _mk(aid: str, s2m: str, ch: str, s3_kw: Dict[str, Any], fset: Tuple[str, ...], is_ref: bool = False) -> Dict[str, Any]:
        em = s3_kw.get("extra_mode", "none")
        ct = "frame-local-f3kron" if em == "none" else ("causal-dictionary" if s3_kw.get("causal_dict") else "non-causal")
        return {"aid": aid, "s2a_mode": s2m, "chassis": ch, "s3_kw": dict(s3_kw), "flag_set": fset, "is_baseline_ref": is_ref, "causality_tag": ct}

    arms_out: Dict[str, Any] = {}
    proxy_sum: Dict[str, Any] = {}
    gates: Dict[str, Dict[str, bool]] = {}
    t11_info: Dict[str, Any] = {"s2a_reused": reuse_s2a, "s2b_reused": reuse_s2b, "s3a_reused": reuse_s3a, "sentinels": {}}
    ev_sources: Dict[str, Tuple[Any, str]] = {}
    raw_b1: Dict[str, Any] = {}
    raw_b2: Dict[str, Any] = {}
    wt_b1: Dict[int, float] = {}
    wt_b2: Dict[int, float] = {}
    ws_b1 = ws_b2 = 0.0
    is_s3b = (str(args.run_tag) == "s3b")

    if is_s3b:
        # G04-S3b single-pass Phase B (D-S3b-2: 3 T1.1-reused anchors + 8 live c12 arms, shared T1.5 proxy_cache)
        s3b_specs = [
            _mk("s3_0_ref__c12", "none", "s1b_core_12", {}, (), is_ref=True),
            _mk("s3_a1_skirt__c12", "skirt", "s1b_core_12", {}, ("skirt",)),
            _mk("s3_b2_r4_s7b_admit__c12", "skirt", "s1b_core_12", {"use_b2_s7b_admit": True}, ("skirt", "b2")),
            _mk("s3b_sk12_b2__c12", "skirt12", "s1b_core_12", {"use_b2_s7b_admit": True}, ("skirt12", "b2")),
            _mk("s3b_b2_am_cd__c12", "skirt", "s1b_core_12", {"use_b2_s7b_admit": True, "use_b2_am_cd": True}, ("skirt", "b2", "b2_am_cd")),
            _mk("s3b_b2_d1__c12", "skirt", "s1b_core_12", {"use_b2_s7b_admit": True, "use_d1_res_fullmix": True}, ("skirt", "b2", "d1")),
            _mk("s3b_b2_b1__c12", "skirt", "s1b_core_12", {"use_b2_s7b_admit": True, "forward_async_nov": True}, ("skirt", "b2", "b1")),
            _mk("s3b_b2_d2__c12", "skirt", "s1b_core_12", {"use_b2_s7b_admit": True, "use_d2_s8_flank_rescue": True}, ("skirt", "b2", "d2")),
            _mk("s3b_b2_d1_d2__c12", "skirt", "s1b_core_12", {"use_b2_s7b_admit": True, "use_d1_res_fullmix": True, "use_d2_s8_flank_rescue": True}, ("skirt", "b2", "d1", "d2")),
            _mk("s3b_b2_b1_d1__c12", "skirt", "s1b_core_12", {"use_b2_s7b_admit": True, "forward_async_nov": True, "use_d1_res_fullmix": True}, ("skirt", "b2", "b1", "d1")),
            _mk("s3b_b2_am_cd_d1_d2__c12", "skirt", "s1b_core_12", {"use_b2_s7b_admit": True, "use_b2_am_cd": True, "use_d1_res_fullmix": True, "use_d2_s8_flank_rescue": True}, ("skirt", "b2", "b2_am_cd", "d1", "d2")),
        ]
        all_specs: Dict[str, Dict[str, Any]] = {sp["aid"]: sp for sp in s3b_specs}
        b1_specs, b2_specs = s3b_specs, []
        jobs_s3b = []
        for it in items_sched:
            is_sent = it["key"] in ev_s2.T11_SENTINEL_SET
            ais = []
            for sp in s3b_specs:
                a = sp["aid"]
                if reuse_s2a and a == "s3_0_ref__c12" and (not is_sent):
                    continue
                if reuse_s2b and a == "s3_a1_skirt__c12" and (not is_sent):
                    continue
                if reuse_s3a and a == "s3_b2_r4_s7b_admit__c12" and (not is_sent):
                    continue
                ais.append(sp)
            if ais:
                jobs_s3b.append((it, ais))
        raw_b1, wt_b1, ws_b1 = _dispatch_b_pass("G04-S3b Phase B", items_sched, jobs_s3b, obs_p, ev_s2_p, ev_s2, cal48, cal441, args.workers, bool(args.proxy_cache), args.worker_timeout_s)
        _verify_shas(tracked, exp_map, sha_pre, "S3B_PASS")
        if reuse_s2a:
            assert s2a_res is not None and s2a_ev is not None
            sc, ps, gt, md, gp = _verify_and_import_t11("s3_0_ref__c12", "s2_0_f3kron_ref__c12", raw_b1, s2a_res, s2a_ev, items_ks, meta_store, cls_map, mods, ev_s2, True, True)
            arms_out["s3_0_ref__c12"], proxy_sum["s3_0_ref__c12"], gates["s3_0_ref__c12"] = sc, ps, gt
            t11_info["sentinels"]["s3_0_ref__c12"] = {"max_diff": md, "n_runs": 11, "g02_tb_parity": gp}
            ev_sources["s3_0_ref__c12"] = (s2a_ev, "s2_0_f3kron_ref__c12")
        if reuse_s2b:
            assert s2b_res is not None and s2b_ev is not None
            sc, ps, gt, md, gp = _verify_and_import_t11("s3_a1_skirt__c12", "s2a_1_skirt__c12", raw_b1, s2b_res, s2b_ev, items_ks, meta_store, cls_map, mods, ev_s2, True, False)
            arms_out["s3_a1_skirt__c12"], proxy_sum["s3_a1_skirt__c12"], gates["s3_a1_skirt__c12"] = sc, ps, gt
            t11_info["sentinels"]["s3_a1_skirt__c12"] = {"max_diff": md, "n_runs": 11, "g02_tb_parity": gp}
            ev_sources["s3_a1_skirt__c12"] = (s2b_ev, "s2a_1_skirt__c12")
        if reuse_s3a:
            assert s3a_res is not None and s3a_ev is not None
            sc, ps, gt, md, gp = _verify_and_import_t11("s3_b2_r4_s7b_admit__c12", "s3_b2_r4_s7b_admit__c12", raw_b1, s3a_res, s3a_ev, items_ks, meta_store, cls_map, mods, ev_s2, True, False)
            arms_out["s3_b2_r4_s7b_admit__c12"], proxy_sum["s3_b2_r4_s7b_admit__c12"], gates["s3_b2_r4_s7b_admit__c12"] = sc, ps, gt
            t11_info["sentinels"]["s3_b2_r4_s7b_admit__c12"] = {"max_diff": md, "n_runs": 11, "g02_tb_parity": gp}
            ev_sources["s3_b2_r4_s7b_admit__c12"] = (s3a_ev, "s3_b2_r4_s7b_admit__c12")
        print(f"[T1.1] PASS {sum(v['n_runs'] for v in t11_info['sentinels'].values())} sentinel runs exact 0.0 diff!", flush=True)
        for sp in s3b_specs:
            a = sp["aid"]
            if a in arms_out:
                continue
            arms_out[a], proxy_sum[a], gates[a] = _score_live_b_arm(a, sp, raw_b1, items_ks, meta_store, ora_f3, cls_map, mods, ev_s2)
            if sp["is_baseline_ref"]:
                gates[a] = _eval_phase_b_43_gates(a, arms_out[a], True, is_ref=True)
        base_rep, base_reason, pair_shift, best_c_mode = "skirt", "entry069_d_s3b_2_fixed_anchor_s3_b2", False, None
        parity = {
            "s3_0_ref__c12_m50_diff": round(float(arms_out["s3_0_ref__c12"]["g04_tb_slices"]["all_8"]["m50_snd"]) - float(s1b_res["arms"]["s1b_core_12"]["g04_tb_slices"]["all_8"]["m50_snd"]), 8),
            "s3_a1_skirt__c12_m50_diff": round(float(arms_out["s3_a1_skirt__c12"]["g04_tb_slices"]["all_8"]["m50_snd"]) - 0.2503, 8),
            "s3_a1_skirt__c12_g03_diff": round(float(arms_out["s3_a1_skirt__c12"]["shield"]["g03_tb"]["all_12"]["m50_snd"]) - 0.2890, 8),
            "s3_b2_r4_s7b_admit__c12_m50_diff": round(float(arms_out["s3_b2_r4_s7b_admit__c12"]["g04_tb_slices"]["all_8"]["m50_snd"]) - 0.2734, 8),
            "s3_b2_r4_s7b_admit__c12_g03_diff": round(float(arms_out["s3_b2_r4_s7b_admit__c12"]["shield"]["g03_tb"]["all_12"]["m50_snd"]) - 0.3057, 8),
        }
    else:
        b1_specs = [
            _mk("s3_0_ref__p0", "none", "s1b_0_parity", {}, (), is_ref=True),
            _mk("s3_0_ref__c12", "none", "s1b_core_12", {}, (), is_ref=True),
            _mk("s3_a1_skirt__c12", "skirt", "s1b_core_12", {}, ("skirt",)),
            _mk("s3_a2_skirt12__p0", "skirt12", "s1b_0_parity", {}, ("skirt12",)),
            _mk("s3_a2_skirt12__c12", "skirt12", "s1b_core_12", {}, ("skirt12",)),
        ]
        all_specs = {sp["aid"]: sp for sp in b1_specs}
        jobs_b1 = []
        for it in items_sched:
            k = it["key"]; is_sent = k in ev_s2.T11_SENTINEL_SET
            ais = []
            for sp in b1_specs:
                a = sp["aid"]
                if reuse_s2a and a.startswith("s3_0_ref__") and (not is_sent):
                    continue
                if reuse_s2b and a == "s3_a1_skirt__c12" and (not is_sent):
                    continue
                ais.append(sp)
            if ais:
                jobs_b1.append((it, ais))
        raw_b1, wt_b1, ws_b1 = _dispatch_b_pass("G04-S3a Pass B1", items_sched, jobs_b1, obs_p, ev_s2_p, ev_s2, cal48, cal441, args.workers, bool(args.proxy_cache), args.worker_timeout_s)
        _verify_shas(tracked, exp_map, sha_pre, "PASS_B1")

        if reuse_s2a:
            assert s2a_res is not None and s2a_ev is not None
            for ch_t in ("p0", "c12"):
                na, oa = f"s3_0_ref__{ch_t}", f"s2_0_f3kron_ref__{ch_t}"
                sc, ps, gt, md, gp = _verify_and_import_t11(na, oa, raw_b1, s2a_res, s2a_ev, items_ks, meta_store, cls_map, mods, ev_s2, ch_t == "c12", True)
                arms_out[na], proxy_sum[na], gates[na] = sc, ps, gt
                t11_info["sentinels"][na] = {"max_diff": md, "n_runs": 11, "g02_tb_parity": gp}
                ev_sources[na] = (s2a_ev, oa)
        if reuse_s2b:
            assert s2b_res is not None and s2b_ev is not None
            sc, ps, gt, md, gp = _verify_and_import_t11("s3_a1_skirt__c12", "s2a_1_skirt__c12", raw_b1, s2b_res, s2b_ev, items_ks, meta_store, cls_map, mods, ev_s2, True, False)
            arms_out["s3_a1_skirt__c12"], proxy_sum["s3_a1_skirt__c12"], gates["s3_a1_skirt__c12"] = sc, ps, gt
            t11_info["sentinels"]["s3_a1_skirt__c12"] = {"max_diff": md, "n_runs": 11, "g02_tb_parity": gp}
            ev_sources["s3_a1_skirt__c12"] = (s2b_ev, "s2a_1_skirt__c12")
        print(f"[T1.1] PASS {sum(v['n_runs'] for v in t11_info['sentinels'].values())} sentinel runs exact 0.0 diff!", flush=True)

        for sp in b1_specs:
            a = sp["aid"]
            if a in arms_out:
                continue
            arms_out[a], proxy_sum[a], gates[a] = _score_live_b_arm(a, sp, raw_b1, items_ks, meta_store, ora_f3, cls_map, mods, ev_s2)
            if sp["is_baseline_ref"]:
                gates[a] = _eval_phase_b_43_gates(a, arms_out[a], sp["chassis"] == "s1b_core_12", is_ref=True)

        # Deterministic base_rep selection (§5.2)
        g_a2 = gates["s3_a2_skirt12__c12"]
        fails_a2 = [gk for gk, gv in g_a2.items() if not gv]
        g2_a2 = float(arms_out["s3_a2_skirt12__c12"]["shield"]["g02_tb"]["m50_snd"])
        m78_a2 = int(arms_out["s3_a2_skirt12__c12"]["g04_ta_key_ctrls"]["M7_08_ctrl_single_pluck_no_oct_async"]["extra"]["oct_halluc_ev"])
        if len(fails_a2) == 0:
            base_rep = "skirt12"; base_reason = "strict_43_of_43"
        elif set(fails_a2) <= {"g02_tb_nonreg"} and _gt_d(g2_a2, 0.4464) and m78_a2 == 0:
            base_rep = "skirt12"; base_reason = "42_of_42_other_and_g02_gt_0.4464"
        else:
            base_rep = "skirt"; base_reason = f"fallback_skirt_a2_fails={fails_a2}"
        pair_shift = (base_rep == "skirt")
        print(f"[Pass B1 -> B2] base_rep={base_rep} ({base_reason}) pair_shift={pair_shift} | a2_c12 M50s={arms_out['s3_a2_skirt12__c12']['g04_tb_slices']['all_8']['m50_snd']:.4f} G2={g2_a2:.4f} fails={fails_a2}", flush=True)

        # Pass B2 specs (strictly 1-factor on base_rep__c12)
        best_c_mode = phase_a_res.get("track_c_advancement", {}).get("best_extra_mode") if phase_a_res else None
        bf = (base_rep,)
        b2_specs = [
            _mk("s3_b1_r4_nov_fwd__c12", base_rep, "s1b_core_12", {"forward_async_nov": True}, bf + ("b1",)),
            _mk("s3_b2_r4_s7b_admit__c12", base_rep, "s1b_core_12", {"use_b2_s7b_admit": True}, bf + ("b2",)),
        ]
        if best_c_mode:
            b2_specs.append(_mk("s3_c_best_nc__c12", base_rep, "s1b_core_12", {"extra_mode": best_c_mode, "causal_dict": False}, bf + ("c_nc",)))
            b2_specs.append(_mk("s3_c_best_causal__c12", base_rep, "s1b_core_12", {"extra_mode": best_c_mode, "causal_dict": True}, bf + ("c_causal",)))
        b2_specs.append(_mk("s3_d1_res_fullmix__c12", base_rep, "s1b_core_12", {"use_d1_res_fullmix": True}, bf + ("d1",)))
        b2_specs.append(_mk("s3_d2_s8_flank_rescue__c12", base_rep, "s1b_core_12", {"use_d2_s8_flank_rescue": True}, bf + ("d2",)))
        for sp in b2_specs:
            all_specs[sp["aid"]] = sp

        jobs_b2 = [(it, list(b2_specs)) for it in items_sched]
        raw_b2, wt_b2, ws_b2 = _dispatch_b_pass("G04-S3a Pass B2", items_sched, jobs_b2, obs_p, ev_s2_p, ev_s2, cal48, cal441, args.workers, bool(args.proxy_cache), args.worker_timeout_s)
        for sp in b2_specs:
            a = sp["aid"]
            arms_out[a], proxy_sum[a], gates[a] = _score_live_b_arm(a, sp, raw_b2, items_ks, meta_store, ora_f3, cls_map, mods, ev_s2)

        parity = {
            "s3_0_ref__p0_m50_diff": round(float(arms_out["s3_0_ref__p0"]["g04_tb_slices"]["all_8"]["m50_snd"]) - float(s1b_res["arms"]["s1b_0_parity"]["g04_tb_slices"]["all_8"]["m50_snd"]), 8),
            "s3_0_ref__c12_m50_diff": round(float(arms_out["s3_0_ref__c12"]["g04_tb_slices"]["all_8"]["m50_snd"]) - float(s1b_res["arms"]["s1b_core_12"]["g04_tb_slices"]["all_8"]["m50_snd"]), 8),
            "s3_a1_skirt__c12_m50_diff": round(float(arms_out["s3_a1_skirt__c12"]["g04_tb_slices"]["all_8"]["m50_snd"]) - 0.2503, 8),
            "s3_a1_skirt__c12_g03_diff": round(float(arms_out["s3_a1_skirt__c12"]["shield"]["g03_tb"]["all_12"]["m50_snd"]) - 0.2890, 8),
        }
    selection = _select_winner_63(arms_out, gates, all_specs)
    sha_post = _verify_shas(tracked, exp_map, sha_pre, "PASS_B2")
    c_free_post = round(shutil.disk_usage("C:\\").free / 1e9, 3)
    f1_max = max(
        max((float(v["f1_inv_delta"]) for v in raw_b1.values()), default=0.0),
        max((float(v["f1_inv_delta"]) for v in raw_b2.values()), default=0.0),
    )
    arm_ord = [sp["aid"] for sp in b1_specs + b2_specs]
    payload: Dict[str, Any] = {
        "schema": "g04_s3b_phase_b_v1" if is_s3b else "g04_s3_phase_b_v1",
        "run_tag": args.run_tag,
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provenance_s3a_shas": {
            "g04_s3_observer_s3a": S3A_OBS_PROV_SHA,
            "eval_g04_s3_s3a": S3A_EVAL_PROV_SHA,
            "G04_S3B_ADDENDUM_v1_0": ADDENDUM_V10_SHA,
            "G04_S3B_ADDENDUM_v1_1": ADDENDUM_V11_SHA,
        },
        "manifest_splits_checked": mp_splits,
        "wall_s": round(time.perf_counter() - t0, 2),
        "wall_pass_b1_s": ws_b1, "wall_pass_b2_s": ws_b2,
        "workers": int(args.workers),
        "worker_times_b1_s": {str(k): v for k, v in sorted(wt_b1.items())},
        "worker_times_b2_s": {str(k): v for k, v in sorted(wt_b2.items())},
        "proxy_cache_enabled": bool(args.proxy_cache),
        "t11_reuse": t11_info,
        "base_rep": base_rep, "base_rep_reason": base_reason, "pair_shift_skirt12_to_skirt": pair_shift,
        "track_c_extra_mode": best_c_mode,
        "n_items": len(items),
        "arms_run": arm_ord,
        "arm_specs": {a: all_specs[a] for a in arm_ord},
        "blind_v4_queries_opened": 0,
        "retired_blind_queries": 0,
        "enrollment_files_touched": 0,
        "bank_files_touched": 0,
        "c_free_gb_pre": c_free_pre,
        "c_free_gb_post": c_free_post,
        "sha_pre_eq_post": True,
        "n_shas_verified": len(sha_post),
        "shas_verified": {k: sha_post[k] for k in sorted(sha_post)},
        "f1_max_inv_delta": f1_max,
        "parity": parity,
        "selection_63": selection,
        "proxy_summary": {a: proxy_sum[a] for a in arm_ord},
        "gates": {a: gates[a] for a in arm_ord},
        "arms": {a: arms_out[a] for a in arm_ord},
    }
    nf = int(ev_s2._check_nonfinite(payload))
    payload["nonfinite_count"] = nf
    assert nf == 0, f"Found {nf} non-finite values!"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_p = out_dir / f"g04_{args.run_tag}_phase_b_results.json"
    ev_p = out_dir / f"g04_{args.run_tag}_phase_b_events.json"
    res_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    a5_keys = {f"G01_TA::{eid}" for eid in G01_A5_SYNC_IDS}
    ev_dump: Dict[str, Dict[str, Any]] = {}
    for it in items_ks:
        k = it["key"]
        if it["suite"] not in ("G04_TB", "G04_TA") and (k not in a5_keys):
            continue
        ek: Dict[str, Any] = {}
        for a in arm_ord:
            if a in ev_sources:
                src_d, oa = ev_sources[a]
                ek[a] = src_d[k][oa] if k in src_d else "inherited_not_saved"
            elif k in raw_b1 and a in raw_b1[k]["events"]:
                ek[a] = raw_b1[k]["events"][a]
            else:
                ek[a] = raw_b2[k]["events"][a]
        ev_dump[k] = ek
    ev_p.write_text(json.dumps(ev_dump), encoding="utf-8")
    print(f"\n[SAVED] {res_p} ({res_p.stat().st_size} B, sha={sha256_file(res_p)})")
    print(f"[SAVED] {ev_p} ({ev_p.stat().st_size} B, sha={sha256_file(ev_p)}) | SHA {len(sha_post)}/{len(sha_post)} | F1_INV={f1_max} | NF=0 | wall={payload['wall_s']}s")
    print(f"[PARITY] {json.dumps(parity)}")
    print(f"[SELECT §6.3] {json.dumps(selection)}")
    for a in arm_ord:
        ar = arms_out[a]; s = ar["g04_tb_slices"]["all_8"]; ex = ar["g04_s3_extra"]; kc = ar["g04_ta_key_ctrls"]; sh = ar["shield"]
        fails = [gk for gk, gv in gates[a].items() if not gv]
        e8 = kc["M7_08_ctrl_single_pluck_no_oct_async"]["extra"]
        print(f"  {a:28s} M50s={s['m50_snd']:.4f} 4t={ar['g04_tb_slices']['4trk']['m50_snd']:.4f} TA8={ar['g04_ta_macro_8']:.4f} sw={ar['reverb_sweep']['rest_fp']} R06t={ex['r0_06_trem_ev']}({ex['r0_06_m50']:.4f}) M708={e8['oct_halluc_ev']}/{e8['other_wrong_pitch_ev']}({kc['M7_08_ctrl_single_pluck_no_oct_async']['m50']:.4f}) M707={kc['M7_07_strum_colocated_octaves']['m50']:.4f} A5={sh['g01_ta_a5']['sync_ctrl_fp']}/4 G3={sh['g03_tb']['all_12']['m50_snd']:.4f} G2={sh['g02_tb']['m50_snd']:.4f}(tf1={ex['g02_tb_track_f1']:.4f},sw={ex['g02_tb_id_switches']}) idsw/tp={ex['idsw_per_tp_snd']:.4f} ({ex['causality_tag']}) gates={43-len(fails)}/43 tr={ex['tracker_s3_counters']} fail={fails}")
    return payload


def run_eval_selftest(br: Path, s3_dir: Path, self_p: Path, ev_s2: Any, run_tag: str = "s3b") -> int:
    install_audit_guard("G04_S3_EVAL_ST", allow_ret_receipts=True)
    tree = ast.parse(self_p.read_text(encoding="utf-8"))
    top_e = [n.lineno for n in tree.body if isinstance(n, ast.Expr) and not isinstance(n.value, ast.Constant)]
    assert top_e == [], f"AST top_expr not empty: {top_e}"
    bad_pk = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.keyword) and n.arg == "allow_pickle" and not (isinstance(n.value, ast.Constant) and n.value.value is False)]
    assert bad_pk == []
    tracked = build_tracked_paths(br, s3_dir, self_p, ev_s2, run_tag=run_tag)
    exp_map = {**ev_s2.EXPECTED_SHAS, **ev_s2.EXPECTED_SHAS_S2B_EXTRA, **EXPECTED_SHAS_S3_EXTRA}
    if run_tag == "s3b":
        exp_map.update(EXPECTED_SHAS_S3B_EXTRA)
    shas = _verify_shas(tracked, exp_map, None, "EVAL_ST")
    exp_n = 58 if run_tag == "s3b" else 53
    assert len(shas) == exp_n and shas["G04_S3_PROTOCOL"] == PROTOCOL_V11_SHA
    if run_tag == "s3b":
        assert shas["G04_S3B_ADDENDUM"] == ADDENDUM_V11_SHA
    # C8 blind guard tests
    for bad_args in [
        ("s3b_blind", "x", [], [], True, False),
        ("s3b", "blind_out", [], [], False, True),
        ("s3b", "x", ["tier_b_blind/a.wav"], [], True, False),
        ("s3b", "x", [], ["dev", "blind"], False, True),
        ("s3b", "dev_run_s3b", [], ["blind_v4"], True, False),
    ]:
        try:
            assert_not_blind_cached(*bad_args)
            raise AssertionError(f"Failed to reject {bad_args}")
        except ValueError:
            pass
    assert_not_blind_cached("s3b", "dev_run_s3b", ["tier_b_dev/a.wav"], ["dev", "no_split_field"], True, True)
    assert len(G01_A5_SYNC_IDS) == 4
    # C5 <= 0.002 & D-S3b-4 [B1] negative-pair + C7 unit tests
    def _dummy_arm(m50: float, ta8: float = 0.8066, trem: int = 3, g2: float = 0.4673, d2: float = 1.03, m51: float = 1.0, m52: float = 1.0, m707_ok: bool = True, f4: float = 0.16, m708: float = 0.75, m707: float = 0.60, sw: int = 1) -> Dict[str, Any]:
        return {
            "g04_tb_slices": {"all_8": {"m50_snd": m50, "off50_snd": 0.095, "fr100_snd": 0.40, "track_f1_snd": 0.24, "density_micro": 0.59, "id_switches_snd": 40, "total_tp_snd": 300}, "2trk": {"density_micro": d2}, "4trk": {"m50_snd": f4}},
            "g04_ta_macro_8": ta8,
            "g04_ta_rest": {"dedicated_trap_fp": 0, "dedicated_trap_tot": 35, "mixed_reverb_dedup_fp": 0, "mixed_reverb_dedup_tot": 51},
            "g04_ta_key_ctrls": {
                "R0_06_trap_clack_and_tremolo": {"m50": 0.6667 if trem >= 3 else 0.80, "extra": {"clack_ev": 1, "trem_ev": trem}},
                "M7_07_strum_colocated_octaves": {"m50": m707},
                "M7_08_ctrl_single_pluck_no_oct_async": {"m50": m708, "extra": {"oct_halluc_ev": 0, "other_wrong_pitch_ev": 1, "oct_halluc_dur_s": 0.0}},
                "M7_06_ctrl_staccato_restrike_no_merge": {"extra": {"non_merge_ge5_tp": True, "same_pitch_ev": 6}},
                "M7_03_plate_overlap_m6dB_rt14": {"n_pred": 3},
                "M7_10_ctrl_perc_bleed_sparse": {"extra": {"fp_ev": 0}},
                "M1_08_ctrl_2trk_mod_bed_only": {"extra": {"fp_ev": 3}},
                "M2_04_ctrl_hold_under_release": {"off50": 0.80},
                "M3_05_ctrl_linked_stack_1trk": {"k_hat": 1},
                "M5_01_trap_slapback_mono_180ms": {"m50": m51},
                "M5_02_trap_slapback_pingpong_375ms": {"m50": m52},
                "M6_07_ctrl_bright_single_no_oct": {"extra": {"oct_halluc_ev": 0, "other_wrong_pitch_ev": 0}},
                "M6_08_ctrl_solo_then_chord_no_oct": {"extra": {"oct_halluc_ev": 0, "other_wrong_pitch_ev": 0}},
            },
            "g04_ta_all_rows": [{"excerpt_id": "M5_03_restrike_260ms_ffff", "m50": 1.0}, {"excerpt_id": "M5_04_restrike_500ms_ffmf", "m50": 1.0}],
            "reverb_sweep": {"rest_fp": sw},
            "same_pitch_overlaps": 0, "nonpos_dur": 0,
            "short_lt_40ms_detail": {"g04_short_lt_40ms": 0, "short_lt_40ms_non_eof": 0, "subset_of_allowed_preexist": True},
            "r0_scale_inv_g04": {"events_identical": True, "tracks_exact": True},
            "r0_scale_inv_g03": {"events_identical": True, "tracks_exact": True},
            "r0_scale_inv_g02": {"events_identical": True, "tracks_exact": True},
            "shield": {
                "g03_ta": {"m6_07_08_oct": {"a": {"oct_halluc_ev": 0, "other_wrong_pitch_ev": 0}, "b": {"oct_halluc_ev": 0, "other_wrong_pitch_ev": 0}}, "rest_fp": 0, "rest_tot": 54, "ta7": 0.79},
                "g02_ta": {"rest_fp": 0, "rest_tot": 54},
                "g01_ta_a5": {"rest_fp": 0, "rest_tot": 36, "sync_ctrl_fp": 0},
                "g03_tb": {"all_12": {"m50_snd": 0.30, "id_switches_snd": 60, "total_tp_snd": 400}},
                "g02_tb": {"m50_snd": g2, "track_f1": 0.31, "id_switches": 40},
                "g01_tb": {"m50": 0.42},
            },
            "g04_s3_extra": {"macro4": 0.36, "w30": 0.34, "m7_07_ge_4_9": m707_ok},
        }
    # C7 wiring test (m7_07 m50=0.4444 scalar passes _ge_d, yet m7_07_ge_4_9=False must fail!)
    assert _eval_phase_b_43_gates("t_c7", _dummy_arm(0.27, m707=0.4444, m707_ok=False), True, False)["m7_07_nonreg"] is False
    # C5 directional <= 0.002 filter tests
    da_c5 = {
        "ok": _dummy_arm(0.2734),
        "miss_far": _dummy_arm(0.2700, g2=0.4436),     # -0.0039 -> excluded
        "miss_near_lo": _dummy_arm(0.2700, g2=0.4455), # -0.0020 exact -> included
        "miss_near_hi": _dummy_arm(0.2700, d2=1.1515), # +0.0015 -> included
        "miss_far_hi": _dummy_arm(0.2700, d2=1.1525),  # +0.0025 -> excluded
        "miss_m5": _dummy_arm(0.2700, m51=1.0, m52=0.9985), # -0.0015 conjunctive -> included
    }
    dg_c5 = {k: _eval_phase_b_43_gates(k, v, True, False) for k, v in da_c5.items()}
    ds_c5 = {k: {"chassis": "s1b_core_12", "flag_set": (k,), "is_baseline_ref": False} for k in da_c5}
    sel_c5 = _select_winner_63(da_c5, dg_c5, ds_c5)
    near_names = {x["arm"] for x in sel_c5["near_1_cont_miss_s3b_cands"]}
    assert near_names == {"miss_near_lo", "miss_near_hi", "miss_m5"}, f"C5 mismatch: {sel_c5['near_1_cont_miss_s3b_cands']}"
    assert all(x["gap"] > 0 for x in sel_c5["near_1_cont_miss_s3b_cands"])
    # D-S3b-4 [B1] negative-pair + positive-pair test (M-B1 counterexample!)
    da_b1 = {
        "s3_b2": _dummy_arm(0.2734, trem=3),
        "s3b_b2_am_cd": _dummy_arm(0.2738, trem=2), # |Δ|=0.0004 vs s3_b2 (drops s3_b2!), |Δ|=0.0012 vs b2_d1 (MUST NOT drop b2_d1!)
        "s3b_b2_d1": _dummy_arm(0.2750, trem=3),    # +0.0016 >= 0.0015 vs s3_b2 -> survives & wins!
    }
    dg_b1 = {k: _eval_phase_b_43_gates(k, v, True, False) for k, v in da_b1.items()}
    ds_b1 = {
        "s3_b2": {"chassis": "s1b_core_12", "flag_set": ("skirt", "b2"), "is_baseline_ref": False},
        "s3b_b2_am_cd": {"chassis": "s1b_core_12", "flag_set": ("skirt", "b2", "b2_am_cd"), "is_baseline_ref": False},
        "s3b_b2_d1": {"chassis": "s1b_core_12", "flag_set": ("skirt", "b2", "d1"), "is_baseline_ref": False},
    }
    sel_b1 = _select_winner_63(da_b1, dg_b1, ds_b1)
    assert set(sel_b1["after_parsimony"]) == {"s3b_b2_am_cd", "s3b_b2_d1"}, f"D-S3b-4 [B1] failed: {sel_b1}"
    assert sel_b1["winner"] == "s3b_b2_d1", f"D-S3b-4 winner failed: {sel_b1}"
    assert len(sel_b1["d_s3b_4_applied"]) == 1 and sel_b1["d_s3b_4_applied"][0]["dropped"] == "s3_b2"
    print(f"[EVAL_SELFTEST] ALL PASS | AST top_expr=[] | {exp_n}/{exp_n} SHAs verified | C5/C7/C8/D-S3b-4([B1]) OK | A5={G01_A5_SYNC_IDS}", flush=True)
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    assert __debug__, "Must NOT run with -O!"
    ap = argparse.ArgumentParser(description="G04-S3 two-phase dev evaluator (0 blind_v4 queries).")
    ap.add_argument("--phase", choices=("a", "b", "all"), default="all")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--phase-a-json", type=Path, default=None)
    ap.add_argument("--worker-timeout-s", type=float, default=5400.0)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--run-tag", default="s3a")
    ap.add_argument("--reuse-s2a-dir", type=Path, default=None)
    ap.add_argument("--reuse-s2b-dir", type=Path, default=None)
    ap.add_argument("--reuse-s3a-dir", type=Path, default=None)
    ap.add_argument("--proxy-cache", action="store_true")
    ap.add_argument("--selftest-eval", action="store_true")
    args = ap.parse_args()

    br = Path(__file__).resolve().parents[2]
    root = br.parent.parent
    s3_dir = Path(__file__).resolve().parent
    self_p = Path(__file__).resolve()
    obs_p = s3_dir / "g04_s3_observer.py"
    ev_s2_p = br / "studies/G04_S2_representation/eval_g04_s2.py"
    ev_s2 = load_mod("eval_g04_s2_main", ev_s2_p)

    if args.selftest_eval:
        return run_eval_selftest(br, s3_dir, self_p, ev_s2, run_tag=args.run_tag)

    out_dir = args.out_dir or (s3_dir / f"dev_run_{args.run_tag}")
    assert_not_blind_cached(args.run_tag, str(out_dir), [], [], bool(args.reuse_s2a_dir or args.reuse_s2b_dir or args.reuse_s3a_dir), bool(args.proxy_cache))
    install_audit_guard("G04_S3_MAIN", allow_ret_receipts=True)

    tracked = build_tracked_paths(br, s3_dir, self_p, ev_s2, run_tag=args.run_tag)
    exp_map = {**ev_s2.EXPECTED_SHAS, **ev_s2.EXPECTED_SHAS_S2B_EXTRA, **EXPECTED_SHAS_S3_EXTRA}
    if str(args.run_tag) == "s3b":
        exp_map.update(EXPECTED_SHAS_S3B_EXTRA)
    sha_pre = _verify_shas(tracked, exp_map, None, "PRE")
    print(f"[PRE] Verified {len(sha_pre)}/{len(sha_pre)} SHA-256 locks (obs={sha_pre['g04_s3_observer'][:12]}, eval={sha_pre['eval_g04_s3'][:12]})", flush=True)

    t_cal = time.perf_counter()
    obs_m = load_mod("g04_s3_observer_main", obs_p)
    par_m = obs_m.load_parents(verify_sha=True)
    cals = obs_m.build_calibrations(par_m)
    cal48, cal441 = cals["cal48"], cals["cal441"]
    assert cal48["g04s2_nmf_ls_drel"] == 0.2 and cal441["g04s2_nmf_ls_drel"] == 0.2, "C7 drel != 0.20!"
    del cals
    print(f"[T1.3] Built C7 cal48 & cal441 (drel=0.20/0.20) in {time.perf_counter()-t_cal:.2f}s", flush=True)

    helpers = load_mod("g01_adapter_s3a_main", br / "benchmarks/G01/g01_s04_adapter.py")
    pa_res = None
    if args.phase in ("a", "all"):
        pa_res = run_phase_a(args, br, root, obs_p, ev_s2_p, ev_s2, out_dir, sha_pre, tracked, exp_map, helpers, cal48, cal441)
    if args.phase in ("b", "all"):
        run_phase_b(args, br, root, obs_p, ev_s2_p, ev_s2, out_dir, sha_pre, tracked, exp_map, pa_res, cal48, cal441)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
