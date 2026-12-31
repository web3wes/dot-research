#!/usr/bin/env python3
"""Deterministic `G04` Tier B Orthogonalized Real Multi-VST Arrangement Builder (`R71-Branch-G`).

STRICT GOVERNANCE (`G04_CONTRACT.md §4`, Entry 060 `#442`, Inventory `#444`):
- Custodian-executed. Reuses untouched `build_g02_tier_b.py` (`1dae0745...`), `build_g03_tier_b.py`
  (`af5f29ba...`), and `custodian_tools/audit_g02_dev_patch_octaves.py` (`e4ffc12b...`).
- Accepts `--exclude-hashes-json` containing SHA-256 digests of excluded `patch_id`, normalized
  `engine::name`, `midi_sha256`, and `audio_sha256` from ALL `6` prior splits (`G01 dev/blind`,
  `G02 dev/blind_v2`, `G03 dev/blind_v3`; `expected_excluded = 133`, leaving `172` raw unused).
- ZERO hardcoded private paths or plaintext Bucket-1 strings.
- Screens the `172` unused patches once, then deterministically partitions the `131` qualified patches
  `50/50` stratified by `(role, engine, ok_all_s, rel_bucket, atk_bucket)` via `sha256("G04::<engine>::<name>")`, assigning
  odd remainders to Bucket 1 (`blind_v4`) when `len(b1) < len(b0)` so `bass_groove ok_all_s` (`19`)
  and slow-attack / short-release tracks stay evenly balanced. Asserts strict `b0 ∩ b1 == empty`
  across all `4` identity keys.
- Split sizes:
    * `dev` (`8` mixes, `g4d_01..08`, `24` tracks, `6` bass): `Arch [1,3,4,5]` x `{s=0, s!=0}`
      with `s = [-4, -2, +2, +4]` (`2` vs_neg, `2` vs_pos; `2x 2trk, 4x 3trk, 2x 4trk`; `2` tight_pan).
    * `blind_v4` (`12` mixes, `g4b_01..12`, `36` tracks, `8` bass): `Arch [1,2,3,4,5,6]` x `{s=0, s!=0}`
      with `s = [-4, -2, -1, +1, +2, +4]` (`3` vs_neg, `3` vs_pos; `4x 2trk, 4x 3trk, 4x 4trk`; `2` tight_pan).
- ABBA-interleaved selection + deterministic in-memory plan search (`seed + 0..1999`) enforcing:
    * Hard `2x2` orthogonality on `is_native_s0 x is_short_med_release` (`rel_med <= 250.0 ms`):
      `2/2/2/2` on `dev`, `3/3/3/3` on `blind_v4`.
    * Legacy `is_crisp_release` (`rel_med <= 80.0 ms`) preserved & balanced (`|n_nat - n_vs| <= 1`).
    * Nonzero `is_crisp_attack` (`atk_med <= 40.0 ms`) variance (`>= 1` False on `dev`, `>= 2` on `blind_v4`).
    * Balanced `is_faithful_mix` (`|n_nat - n_vs| <= 1`, `>= 1/half` dev, `>= 2/half` blind_v4)
      and `transposed_*` tracks (`|n_nat - n_vs| <= 2`).
    * Pairwise onset Jaccard `< 0.65` on both written and sounding pitch.
- Supports `--dry-run-plan` (prints strictly aggregate counts & winning attempt; writes `0` files).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import firwin, resample_poly

BRANCH_ROOT = Path(__file__).resolve().parents[2]
G02_TB_PATH = BRANCH_ROOT / "benchmarks" / "G02" / "build_g02_tier_b.py"
G02_TB_EXPECTED_SHA = "1dae074504a26d9c5286c8d7959006ba84da93ec84c16642d6d3ddcdfb7a20ee"
G03_TB_PATH = BRANCH_ROOT / "benchmarks" / "G03" / "build_g03_tier_b.py"
G03_TB_EXPECTED_SHA = "af5f29ba656c9a6ad9dda86d6d8c49ffbd2732ad1450f2427f98f0bfa28d6ca4"
AUDIT_PATH = BRANCH_ROOT / "custodian_tools" / "audit_g02_dev_patch_octaves.py"
AUDIT_EXPECTED_SHA = "e4ffc12b0767977496ae4e0f0081a83ea3b07376e15ec9288feb022429d3215d"
BANK_MANIFEST_EXPECTED_SHA = "5914f562483c5e64caac9f7d81ffd1e8c3813cff85d36ce44ddb62aef68e4cf5"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
SR = 44100
SHORT_MED_REL_MS = 250.0


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _load_mod(name: str, path: Path, expected_sha: str) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    got = sha256_file(path)
    assert got == expected_sha, f"SHA drift on {path.name}: {got} != {expected_sha}"
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_g04_specs(split: str) -> List[Dict[str, Any]]:
    prefix = "g4d" if split == "dev" else "g4b"
    lead_pool = {"melodic_lead", "pluck_riff", "high_chime", "brass_stabs"}
    lead_or_keys = lead_pool | {"keys_comp"}
    keys_pool = {"keys_comp", "pluck_riff"}
    bass_pool = {"bass_groove"}
    pad_pool = {"pad_chords"}

    def _arch(aid: int, s_semi: int, tag: str, target_short_rel: bool, prefer_slow_atk: bool, prefer_faithful: bool) -> Dict[str, Any]:
        if aid == 1:
            spec = {
                "slug": f"{prefix}_{tag}_2trk_bass_keys_dry",
                "archetype": 1, "shift_semis": s_semi, "plate_db": None, "bus_comp": False, "delay": False,
                "is_tight_pan": False,
                "tracks": [
                    {"roles": bass_pool, "engines": None, "db": -17.5, "pan": -0.15, "mute": None},
                    {"roles": keys_pool | {"brass_stabs"}, "engines": None, "db": -18.0, "pan": +0.45, "mute": None},
                ],
            }
        elif aid == 2:
            spec = {
                "slug": f"{prefix}_{tag}_2trk_pad_lead_plate",
                "archetype": 2, "shift_semis": s_semi, "plate_db": -13.0, "bus_comp": False, "delay": False,
                "is_tight_pan": False,
                "tracks": [
                    {"roles": pad_pool, "engines": None, "db": -19.0, "pan": -0.40, "mute": None},
                    {"roles": lead_or_keys | pad_pool, "engines": None, "db": -17.5, "pan": +0.45, "mute": None},
                ],
            }
        elif aid == 3:
            spec = {
                "slug": f"{prefix}_{tag}_3trk_bass_bed_lead",
                "archetype": 3, "shift_semis": s_semi, "plate_db": -15.0, "bus_comp": False, "delay": False,
                "is_tight_pan": False,
                "tracks": [
                    {"roles": bass_pool, "engines": None, "db": -17.5, "pan": -0.20, "mute": None},
                    {"roles": pad_pool | {"keys_comp"}, "engines": None, "db": -20.0, "pan": -0.55, "mute": None},
                    {"roles": lead_or_keys, "engines": None, "db": -18.5, "pan": +0.65, "mute": "mid_gap"},
                ],
            }
        elif aid == 4:
            # Non-bass tight-pan trio on BOTH native and varispeed (eliminates tight_pan x varispeed confound!)
            spec = {
                "slug": f"{prefix}_{tag}_3trk_keys_pad_lead_tightpan",
                "archetype": 4, "shift_semis": s_semi, "plate_db": -14.0, "bus_comp": True, "delay": True,
                "is_tight_pan": True,
                "tracks": [
                    {"roles": keys_pool, "engines": None, "db": -18.0, "pan": 0.0, "mute": None},
                    {"roles": pad_pool | {"keys_comp"}, "engines": None, "db": -19.5, "pan": -0.10, "mute": None},
                    {"roles": lead_or_keys, "engines": None, "db": -19.0, "pan": +0.10, "mute": None},
                ],
            }
        elif aid == 5:
            spec = {
                "slug": f"{prefix}_{tag}_4trk_fullband_plate_comp",
                "archetype": 5, "shift_semis": s_semi, "plate_db": -14.5, "bus_comp": True, "delay": False,
                "is_tight_pan": False,
                "tracks": [
                    {"roles": bass_pool, "engines": None, "db": -17.5, "pan": 0.0, "mute": None},
                    {"roles": pad_pool, "engines": None, "db": -21.0, "pan": -0.60, "mute": None},
                    {"roles": keys_pool, "engines": None, "db": -19.0, "pan": +0.35, "mute": None},
                    {"roles": lead_or_keys, "engines": None, "db": -19.0, "pan": +0.75, "mute": "mid_gap"},
                ],
            }
        elif aid == 6:
            spec = {
                "slug": f"{prefix}_{tag}_4trk_showcase",
                "archetype": 6, "shift_semis": s_semi, "plate_db": -16.0, "bus_comp": True, "delay": False,
                "is_tight_pan": False,
                "tracks": [
                    {"roles": bass_pool, "engines": None, "db": -17.5, "pan": 0.0, "mute": None},
                    {"roles": keys_pool, "engines": None, "db": -19.0, "pan": -0.60, "mute": None},
                    {"roles": lead_or_keys, "engines": None, "db": -19.5, "pan": +0.50, "mute": "a_first_half"},
                    {"roles": pad_pool | {"melodic_lead"}, "engines": None, "db": -20.5, "pan": +0.75, "mute": None},
                ],
            }
        else:
            raise ValueError(aid)
        spec["target_short_rel"] = bool(target_short_rel)
        spec["prefer_slow_atk"] = bool(prefer_slow_atk)
        spec["prefer_faithful"] = bool(prefer_faithful)
        return spec

    if split == "dev":
        # 8 mixes: g4d_01..04 native s=0, g4d_05..08 varispeed [-4, -2, +2, +4]
        # Target 2/2/2/2 on is_native_s0 x is_short_med_release
        nat = [
            _arch(1, 0, "01", True, False, True),
            _arch(3, 0, "02", True, False, True),
            _arch(4, 0, "03", False, True, False),
            _arch(5, 0, "04", False, False, False),
        ]
        vs = [
            _arch(1, -4, "05", True, False, True),
            _arch(3, +2, "06", True, False, False),
            _arch(4, -2, "07", False, True, True),
            _arch(5, +4, "08", False, False, False),
        ]
    else:
        # 12 mixes: g4b_01..06 native s=0, g4b_07..12 varispeed [+4, -4, -2, +2, -1, +1]
        # Target 3/3/3/3 on is_native_s0 x is_short_med_release AND 2T/2F inside each of 2trk/3trk/4trk!
        nat = [
            _arch(1, 0, "01", True, False, True),
            _arch(2, 0, "02", False, True, True),
            _arch(3, 0, "03", True, False, False),
            _arch(4, 0, "04", False, False, True),
            _arch(5, 0, "05", True, False, False),
            _arch(6, 0, "06", False, False, False),
        ]
        vs = [
            _arch(1, +4, "07", True, False, True),
            _arch(2, -4, "08", False, True, True),
            _arch(3, -2, "09", True, False, False),
            _arch(4, +2, "10", False, False, True),
            _arch(5, -1, "11", True, False, False),
            _arch(6, +1, "12", False, False, False),
        ]
    # Keep canonical ordering g4{d,b}_01..N, while storing ABBA-interleaved pick order separately
    all_specs = nat + vs
    return all_specs


def _abba_pick_order(n_half: int) -> List[int]:
    order: List[int] = []
    for i in range(n_half):
        if i % 2 == 0:
            order.extend([i, n_half + i])
        else:
            order.extend([n_half + i, i])
    return order


def screen_and_partition(
    bank_patches: List[Dict[str, Any]],
    midi_lut: Dict[str, Path],
    g02_tb: Any,
    g03_tb: Any,
    audit_mod: Any,
    excl_pid_h: Set[str],
    excl_ename_h: Set[str],
    excl_midi_h: Set[str],
    excl_audio_h: Set[str],
    expected_excluded: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    unused_raw: List[Dict[str, Any]] = []
    n_allowed = 0
    n_excluded = 0
    for p in bank_patches:
        if p.get("split") not in ("train", "val"):
            continue
        eng = str(p.get("engine", "")).lower()
        if eng not in g02_tb.ALLOWED_ENGINES:
            continue
        if g02_tb.is_hazardous(p):
            continue
        mp = g02_tb.resolve_midi(p, midi_lut)
        if mp is None:
            continue
        n_allowed += 1
        pid = str(p["id"])
        ename = f"{eng}::{str(p.get('name', '')).lower().strip()}"
        msha = sha256_file(mp)
        asha_a = sha256_file(Path(p["phrase_a"]))
        asha_b = sha256_file(Path(p["phrase_b"]))
        if (
            sha256_str(pid) in excl_pid_h
            or sha256_str(ename) in excl_ename_h
            or msha in excl_midi_h
            or asha_a in excl_audio_h
            or asha_b in excl_audio_h
        ):
            n_excluded += 1
            continue
        p2 = dict(p)
        p2["_resolved_midi"] = str(mp)
        p2["_midi_sha"] = msha
        p2["_phrase_a_sha"] = asha_a
        p2["_phrase_b_sha"] = asha_b
        p2["_ename"] = ename
        p2["engine"] = eng
        unused_raw.append(p2)

    assert n_allowed == 305, f"Expected n_allowed=305, got {n_allowed}"
    assert n_excluded == expected_excluded, f"Expected n_excluded={expected_excluded}, got {n_excluded}"
    assert len(unused_raw) == 305 - expected_excluded

    qualified: List[Dict[str, Any]] = []
    n_rej_qual = n_rej_lown = n_rej_chord = 0
    for p in unused_raw:
        na, nb = g02_tb.extract_dual_phrase_notes(Path(p["_resolved_midi"]))
        if len(na) < 4 or len(nb) < 4:
            n_rej_qual += 1
            continue
        wa = g02_tb.load_clip_8s(p["phrase_a"])
        wb = g02_tb.load_clip_8s(p["phrase_b"])
        q = g02_tb.measure_stem_quality(wa, wb, na, nb, str(p.get("role", "")))
        if not q["ok"]:
            n_rej_qual += 1
            continue
        full16 = np.vstack([wa, wb])
        notes16 = list(na) + [{**n, "onset_s": n["onset_s"] + 8.0, "offset_s": n["offset_s"] + 8.0} for n in nb]
        prof = audit_mod.measure_isolated_stem_profile(full16, SR, notes16, audit_mod.DKS, attack_lag_ms=float(q["median_attack_lag_ms"]))
        n_used = int(prof.get("n_notes_used", 0))
        n_v0 = int(prof.get("n_valid_by_dk", {}).get("0", 0))
        if n_used < 3 or n_v0 < 3:
            n_rej_lown += 1
            continue
        s_cls, s_reason = g03_tb.classify_track_g03(prof, audit_mod)
        if s_cls == "multi_pitch_chord":
            n_rej_chord += 1
            continue
        p_min = int(min(int(n["pitch_midi"]) for n in notes16))
        p_max = int(max(int(n["pitch_midi"]) for n in notes16))
        s_sh = g03_tb.sounding_shift_for_class(s_cls)
        ok_all_s = (p_min - 4 >= 21 and p_max + 4 <= 108 and p_min + s_sh - 4 >= 21 and p_max + s_sh + 4 <= 108)
        pq = dict(p)
        pq["_qual"] = q
        pq["_sounding_class"] = s_cls
        pq["_sounding_shift"] = s_sh
        pq["_sounding_reason"] = s_reason
        pq["_sounding_profile"] = {
            "n_notes_used": n_used,
            "n_valid_by_dk": prof.get("n_valid_by_dk", {}),
            "med_snr_db": prof.get("med_snr_db", {}),
            "med_p_minus_p0_db": prof.get("med_p_minus_p0_db", {}),
        }
        pq["_p_min"] = p_min
        pq["_p_max"] = p_max
        pq["_ok_all_s"] = bool(ok_all_s)
        pq["_na"] = na
        pq["_nb"] = nb
        qualified.append(pq)

    # 50/50 deterministic split stratified by (role, engine, ok_all_s, rel_bucket, atk_bucket)
    # Odd remainders favor b1 (blind_v4) when role/total count is tied so blind_v4 never starves on bass!
    groups: Dict[Tuple[str, str, int, int, int], Dict[str, List[Dict[str, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for pq in qualified:
        rb = 0 if float(pq["_qual"]["median_release_lag_ms"]) <= SHORT_MED_REL_MS else 1
        ab = 1 if float(pq["_qual"]["median_attack_lag_ms"]) > 40.0 else 0
        key = (str(pq.get("role", "other")), str(pq["engine"]), int(pq["_ok_all_s"]), rb, ab)
        groups[key][pq["_ename"]].append(pq)

    b0: List[Dict[str, Any]] = []
    b1: List[Dict[str, Any]] = []
    role_cnt0: Dict[Tuple[str, int], int] = collections.Counter()
    role_cnt1: Dict[Tuple[str, int], int] = collections.Counter()
    for cell in sorted(groups.keys()):
        rkey = (cell[0], cell[2])
        enames = sorted(groups[cell].keys(), key=lambda s: sha256_str(f"G04::{s}"))
        for en in enames:
            items = groups[cell][en]
            if role_cnt1[rkey] < role_cnt0[rkey]:
                b1.extend(items); role_cnt1[rkey] += len(items)
            elif role_cnt0[rkey] < role_cnt1[rkey]:
                b0.extend(items); role_cnt0[rkey] += len(items)
            elif len(b1) <= len(b0):
                b1.extend(items); role_cnt1[rkey] += len(items)
            else:
                b0.extend(items); role_cnt0[rkey] += len(items)

    # Assert strict 4-key disjointness b0 ∩ b1 == empty
    assert not ({p["id"] for p in b0} & {p["id"] for p in b1}), "b0/b1 patch_id overlap"
    assert not ({p["_ename"] for p in b0} & {p["_ename"] for p in b1}), "b0/b1 engine::name overlap"
    assert not ({p["_midi_sha"] for p in b0} & {p["_midi_sha"] for p in b1}), "b0/b1 midi_sha overlap"
    b0_a = {p["_phrase_a_sha"] for p in b0} | {p["_phrase_b_sha"] for p in b0}
    b1_a = {p["_phrase_a_sha"] for p in b1} | {p["_phrase_b_sha"] for p in b1}
    assert not (b0_a & b1_a), "b0/b1 audio_sha overlap"

    stats = {
        "n_allowed": n_allowed, "n_excluded": n_excluded, "n_unused_raw": len(unused_raw),
        "n_qualified": len(qualified), "n_rej_qual": n_rej_qual, "n_rej_lown": n_rej_lown, "n_rej_chord": n_rej_chord,
        "n_b0": len(b0), "n_b1": len(b1),
        "b0_bass_ok": sum(1 for p in b0 if p.get("role") == "bass_groove" and p["_ok_all_s"]),
        "b1_bass_ok": sum(1 for p in b1 if p.get("role") == "bass_groove" and p["_ok_all_s"]),
        "b0_rel_le_250": sum(1 for p in b0 if float(p["_qual"]["median_release_lag_ms"]) <= SHORT_MED_REL_MS),
        "b1_rel_le_250": sum(1 for p in b1 if float(p["_qual"]["median_release_lag_ms"]) <= SHORT_MED_REL_MS),
        "b0_rel_le_80": sum(1 for p in b0 if float(p["_qual"]["median_release_lag_ms"]) <= 80.0),
        "b1_rel_le_80": sum(1 for p in b1 if float(p["_qual"]["median_release_lag_ms"]) <= 80.0),
        "b0_atk_gt_40": sum(1 for p in b0 if float(p["_qual"]["median_attack_lag_ms"]) > 40.0),
        "b1_atk_gt_40": sum(1 for p in b1 if float(p["_qual"]["median_attack_lag_ms"]) > 40.0),
    }
    return b0, b1, stats


def search_orthogonal_plan(
    qualified: List[Dict[str, Any]],
    specs: List[Dict[str, Any]],
    split: str,
    seed: int,
    g02_tb: Any,
    g03_tb: Any,
    max_attempts: int = 2000,
) -> Tuple[List[List[Tuple[Dict[str, Any], int]]], Dict[str, Any], int]:
    """Deterministic in-memory search for a 100% orthogonalized assignment before writing WAVs."""
    n_half = len(specs) // 2
    pick_order = _abba_pick_order(n_half)
    # Build two-pass order: slow-attack-preferred mixes first (paired nat/vs), then remaining ABBA
    slow_first = [i for i in pick_order if specs[i]["prefer_slow_atk"]] + [i for i in pick_order if not specs[i]["prefer_slow_atk"]]

    def _try_once(rng: np.random.Generator) -> Optional[Tuple[List[List[Tuple[Dict[str, Any], int]]], Dict[str, Any]]]:
        pool = list(qualified)
        rng.shuffle(pool)
        used: Set[str] = set()
        plan: List[Optional[List[Tuple[Dict[str, Any], int]]]] = [None] * len(specs)
        # Track running faithful & transposed counts per half to balance
        for si in slow_first:
            sp = specs[si]
            s_semi = int(sp["shift_semis"])
            up, down = g03_tb.VARISPEED_TABLE[s_semi]
            r_speed = float(down) / float(up)
            dur_out = float(int(math.ceil(16 * SR * up / down))) / float(SR)
            ex_w: List[List[Dict[str, Any]]] = []
            ex_s: List[List[Dict[str, Any]]] = []
            picks: List[Tuple[Dict[str, Any], int]] = []
            root_anchor: Optional[int] = None
            t_short = bool(sp["target_short_rel"])
            t_slow = bool(sp["prefer_slow_atk"])
            t_faith = bool(sp["prefer_faithful"])
            n_slow_needed = len(sp["tracks"]) // 2 + 1
            n_slow_so_far = 0
            for ti, tsp in enumerate(sp["tracks"]):
                chosen = None
                chosen_rlx = 0
                for relax in range(6):
                    for p in pool:
                        if p["id"] in used:
                            continue
                        if p["role"] not in tsp["roles"]:
                            # Split relax=4 (drop atk_eff, keep role) vs relax=5 (cross-role fallback, bass protected both ways)
                            if not (relax >= 5 and "bass_groove" not in tsp["roles"] and p["role"] in {"keys_comp", "pad_chords", "pluck_riff", "melodic_lead", "brass_stabs", "high_chime"}):
                                continue
                        if p["_p_min"] + s_semi < 21 or p["_p_max"] + s_semi > 108:
                            continue
                        if p["_p_min"] + p["_sounding_shift"] + s_semi < 21 or p["_p_max"] + p["_sounding_shift"] + s_semi > 108:
                            continue
                        rel_eff = float(p["_qual"]["median_release_lag_ms"]) / r_speed
                        atk_eff = float(p["_qual"]["median_attack_lag_ms"]) / r_speed
                        if t_slow and n_slow_so_far < n_slow_needed and relax < 4:
                            if atk_eff <= 40.0:
                                continue
                        if relax < (3 if t_slow else 4):
                            if t_short and rel_eff > SHORT_MED_REL_MS:
                                continue
                            if (not t_short) and rel_eff <= SHORT_MED_REL_MS:
                                continue
                        if t_faith and relax < 2 and p["_sounding_class"] != "faithful_0":
                            continue
                        if root_anchor is not None and relax < 1 and p["_qual"]["root_pc_a"] != root_anchor:
                            continue
                        cw, cs = g03_tb._preview_shifted_notes(p["_na"], p["_nb"], tsp["mute"], s_semi, p["_sounding_shift"], r_speed, dur_out)
                        if not cw:
                            continue
                        if ex_w:
                            if any(g02_tb.onset_jaccard(cw, ew) >= 0.65 for ew in ex_w):
                                continue
                            if any(g02_tb.onset_jaccard(cs, es) >= 0.65 for es in ex_s):
                                continue
                        chosen = p
                        chosen_rlx = relax
                        break
                    if chosen is not None:
                        break
                if chosen is None:
                    return None
                used.add(chosen["id"])
                if float(chosen["_qual"]["median_attack_lag_ms"]) / r_speed > 40.0:
                    n_slow_so_far += 1
                if root_anchor is None:
                    root_anchor = chosen["_qual"]["root_pc_a"]
                cw, cs = g03_tb._preview_shifted_notes(chosen["_na"], chosen["_nb"], tsp["mute"], s_semi, chosen["_sounding_shift"], r_speed, dur_out)
                ex_w.append(cw); ex_s.append(cs)
                picks.append((chosen, chosen_rlx))
            plan[si] = picks

        # Evaluate aggregate orthogonality & balance
        cell_sm = collections.Counter()
        crisp_nat = crisp_vs = 0
        slow_nat = slow_vs = 0
        faith_nat = faith_vs = 0
        tr_nat = tr_vs = 0
        od_nat = od_vs = 0
        n_cross_role = 0
        tot_rlx = 0
        max_rlx = 0
        for si, sp in enumerate(specs):
            picks = plan[si]
            assert picks is not None
            s_semi = int(sp["shift_semis"])
            up, down = g03_tb.VARISPEED_TABLE[s_semi]
            r_speed = float(down) / float(up)
            is_nat = (s_semi == 0)
            # Match main() round(..., 1) BEFORE thresholding (prevents 315*277/349=250.01433 -> 250.0 flip!)
            rel_med = round(float(np.median([float(p["_qual"]["median_release_lag_ms"]) / r_speed for p, _ in picks])), 1)
            atk_med = round(float(np.median([float(p["_qual"]["median_attack_lag_ms"]) / r_speed for p, _ in picks])), 1)
            is_sm = rel_med <= SHORT_MED_REL_MS
            is_cr = rel_med <= 80.0
            is_sl = atk_med > 40.0
            is_f = all(p["_sounding_class"] == "faithful_0" for p, _ in picks)
            n_tr = sum(1 for p, _ in picks if str(p["_sounding_class"]).startswith("transposed_"))
            n_od = sum(1 for p, _ in picks if str(p["_sounding_class"]).startswith("octave_doubled_"))
            cell_sm[(is_nat, is_sm)] += 1
            if is_nat:
                crisp_nat += int(is_cr); slow_nat += int(is_sl); faith_nat += int(is_f); tr_nat += n_tr; od_nat += n_od
            else:
                crisp_vs += int(is_cr); slow_vs += int(is_sl); faith_vs += int(is_f); tr_vs += n_tr; od_vs += n_od
            for tsp, (p, rlx) in zip(sp["tracks"], picks):
                if p["role"] not in tsp["roles"]:
                    n_cross_role += 1
                tot_rlx += rlx
                max_rlx = max(max_rlx, rlx)

        req_cell = n_half // 2
        ok_2x2 = all(cell_sm[(nn, ss)] == req_cell for nn in (True, False) for ss in (True, False))
        ok_crisp = abs(crisp_nat - crisp_vs) <= 1
        ok_slow = (slow_nat + slow_vs) >= (1 if split == "dev" else 2) and abs(slow_nat - slow_vs) <= 1
        min_f = 1 if split == "dev" else 2
        ok_faith = faith_nat >= min_f and faith_vs >= min_f and abs(faith_nat - faith_vs) <= 1
        ok_tr = abs(tr_nat - tr_vs) <= 2
        if not (ok_2x2 and ok_crisp and ok_slow and ok_faith and ok_tr):
            return None
        summary = {
            "cell_nat_x_short250": {f"nat{int(k[0])}_sm{int(k[1])}": cell_sm[k] for k in sorted(cell_sm)},
            "crisp80_nat_vs": [crisp_nat, crisp_vs],
            "slow_atk_gt40_nat_vs": [slow_nat, slow_vs],
            "faithful_mix_nat_vs": [faith_nat, faith_vs],
            "transposed_trk_nat_vs": [tr_nat, tr_vs],
            "oct_dbl_trk_nat_vs": [od_nat, od_vs],
            "n_cross_role": n_cross_role,
            "total_relax": tot_rlx,
            "max_relax": max_rlx,
        }
        return [p for p in plan if p is not None], summary

    for attempt in range(max_attempts):
        rng = np.random.default_rng(seed + attempt * 97)
        got = _try_once(rng)
        if got is not None:
            return got[0], got[1], attempt
    raise RuntimeError(f"Could not find strictly orthogonal G04 {split} plan in {max_attempts} attempts!")


def main() -> int:
    ap = argparse.ArgumentParser(description="Deterministic G04 Tier B orthogonalized multi-VST builder.")
    ap.add_argument("--split", choices=["dev", "blind_v4"], required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=None, help="RNG seed (defaults to 20260402 on dev; REQUIRED & distinct on blind_v4).")
    ap.add_argument("--exclude-hashes-json", type=Path, required=True)
    ap.add_argument("--expected-excluded", type=int, default=133)
    ap.add_argument("--max-attempts", type=int, default=2000)
    ap.add_argument("--dry-run-plan", action="store_true", help="Print aggregate counts & winning plan attempt only; write 0 files.")
    ap.add_argument("--verify-physics", action="store_true")
    args = ap.parse_args()

    if args.split == "dev":
        if args.seed is None:
            args.seed = 20260402
    else:
        if args.seed is None or int(args.seed) in (20260401, 20260402):
            raise ValueError("--split blind_v4 requires an explicit private --seed distinct from public dev seeds (20260401/20260402)!")

    if not args.dry_run_plan and args.out_dir is None:
        raise ValueError("--out-dir is required unless --dry-run-plan is passed!")

    t0 = time.perf_counter()
    g02_tb = _load_mod("g02_tb_ro", G02_TB_PATH, G02_TB_EXPECTED_SHA)
    g03_tb = _load_mod("g03_tb_ro", G03_TB_PATH, G03_TB_EXPECTED_SHA)
    audit_mod = _load_mod("g02_audit_ro", AUDIT_PATH, AUDIT_EXPECTED_SHA)

    got_bank_sha = sha256_file(g02_tb.BANK_MANIFEST)
    assert got_bank_sha == BANK_MANIFEST_EXPECTED_SHA, f"bank_manifest.json SHA drift: {got_bank_sha}"

    excl = json.loads(args.exclude_hashes_json.read_text(encoding="utf-8"))
    req_keys = {"patch_id_sha256", "engine_name_sha256", "midi_sha256", "audio_sha256"}
    allowed_meta = {"schema", "utc_timestamp", "sources", "counts", "notes"}
    assert isinstance(excl, dict) and req_keys.issubset(excl.keys())
    extra = set(excl.keys()) - req_keys - allowed_meta
    assert not extra, f"Unexpected keys in exclude-hashes-json: {sorted(extra)}"
    for rk in sorted(req_keys):
        vals = excl[rk]
        assert isinstance(vals, list) and len(vals) > 0
        assert all(isinstance(v, str) and _HEX64_RE.match(v) for v in vals), f"Non-hex64 entry in {rk}"

    bank = json.loads(g02_tb.BANK_MANIFEST.read_text(encoding="utf-8"))
    midi_lut = g02_tb.build_midi_lookup()
    b0, b1, pstats = screen_and_partition(
        bank["patches"], midi_lut, g02_tb, g03_tb, audit_mod,
        set(excl["patch_id_sha256"]), set(excl["engine_name_sha256"]),
        set(excl["midi_sha256"]), set(excl["audio_sha256"]),
        expected_excluded=args.expected_excluded,
    )
    qualified = b0 if args.split == "dev" else b1
    specs = build_g04_specs(args.split)
    plan, psummary, attempt = search_orthogonal_plan(qualified, specs, args.split, args.seed, g02_tb, g03_tb, max_attempts=args.max_attempts)
    print(f"[build_g04_tier_b] split={args.split} pool_stats={pstats} bucket_qual={len(qualified)} attempt={attempt} plan_summary={psummary}", flush=True)
    if args.dry_run_plan:
        print(f"[build_g04_tier_b] DRY_RUN_OK wall={round(time.perf_counter()-t0, 2)}s", flush=True)
        return 0

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ir_plate = g02_tb.make_plate_ir_44k(1.3, seed=args.seed + 199)
    fir_cache: Dict[int, np.ndarray] = {}

    def _get_aa_fir(up: int, down: int) -> np.ndarray:
        mx = max(up, down)
        if mx not in fir_cache:
            fir_cache[mx] = firwin(2 * 32 * mx + 1, 1.0 / float(mx), window=("kaiser", 6.5))
        return fir_cache[mx]

    arr_records: List[Dict[str, Any]] = []
    used_ids: Set[str] = set()
    snd_cls_counts: Dict[str, int] = collections.Counter()
    snd_cls_nat: Dict[str, int] = collections.Counter()
    snd_cls_vs: Dict[str, int] = collections.Counter()

    for sp, picks in zip(specs, plan):
        slug = sp["slug"]
        s_semi = int(sp["shift_semis"])
        up, down = g03_tb.VARISPEED_TABLE[s_semi]
        r_speed = float(down) / float(up)
        cents_err = round(1200.0 * math.log2(r_speed / (2.0 ** (s_semi / 12.0))), 4)
        n_out = int(math.ceil(16 * SR * up / down))
        dur_out = float(n_out) / float(SR)
        adir = out_dir / "arrangements" / slug
        adir.mkdir(parents=True, exist_ok=True)

        mix = np.zeros((n_out, 2), dtype=np.float64)
        all_notes: List[Dict[str, Any]] = []
        track_metas: List[Dict[str, Any]] = []
        t_lists_w: List[List[Dict[str, Any]]] = []
        t_lists_s: List[List[Dict[str, Any]]] = []

        for ti, (tsp, (p, relax_used)) in enumerate(zip(sp["tracks"], picks)):
            assert p["id"] not in used_ids, "Duplicate patch in plan!"
            used_ids.add(p["id"])
            wa = g02_tb.load_clip_8s(p["phrase_a"])
            wb = g02_tb.load_clip_8s(p["phrase_b"])
            stem16, t_notes = g02_tb.splice_16s_stem(wa, wb, p["_na"], p["_nb"], tsp["db"], tsp["pan"], mute_section=tsp["mute"])
            if s_semi != 0:
                stem_rs = resample_poly(stem16, up, down, axis=0, window=_get_aa_fir(up, down))
                stem_rs = np.pad(stem_rs, ((0, n_out - len(stem_rs)), (0, 0))) if len(stem_rs) < n_out else stem_rs[:n_out]
            else:
                stem_rs = stem16[:n_out]
            if sp["delay"] and ti == len(sp["tracks"]) - 1:
                bpm_cur = 112.0 * r_speed
                stem_rs = g02_tb.apply_delay_44k(stem_rs, delay_ms=0.75 * 60000.0 / bpm_cur, wet_db=-11.0, fb=0.25)
            mix += stem_rs

            s_cls = str(p["_sounding_class"])
            s_sh = int(p["_sounding_shift"])
            snd_cls_counts[s_cls] += 1
            (snd_cls_nat if s_semi == 0 else snd_cls_vs)[s_cls] += 1

            tw: List[Dict[str, Any]] = []
            ts: List[Dict[str, Any]] = []
            for n in t_notes:
                kp = int(n["pitch_midi"]) + s_semi
                onp = round(float(n["onset_s"]) / r_speed, 4)
                offp = round(min(dur_out, float(n["offset_s"]) / r_speed), 4)
                if offp <= onp + 0.005:
                    continue
                ksnd = kp + s_sh
                assert 21 <= kp <= 108 and 21 <= ksnd <= 108
                rn = {
                    "note_id": -1, "pitch_midi": kp, "sounding_pitch_midi": ksnd,
                    "sounding_class": s_cls, "onset_s": onp, "offset_s": offp,
                    "velocity": int(n["velocity"]), "track_id": int(ti), "inst_id": str(p["engine"]),
                }
                all_notes.append(rn); tw.append(rn); ts.append({"pitch_midi": ksnd, "onset_s": onp})
            assert len(tw) > 0
            t_lists_w.append(tw); t_lists_s.append(ts)
            sub_a0 = 0
            super_c8 = 0
            if s_cls == "octave_doubled_0_m12":
                sub_a0 = sum(1 for rn in tw if int(rn["pitch_midi"]) - 12 < 21)
            elif s_cls == "octave_doubled_0_m24":
                sub_a0 = sum(1 for rn in tw if int(rn["pitch_midi"]) - 24 < 21)
            elif s_cls == "octave_doubled_0_p12":
                super_c8 = sum(1 for rn in tw if int(rn["pitch_midi"]) + 12 > 108)
            track_metas.append({
                "track_id": int(ti), "patch_id": str(p["id"]), "patch_name": str(p["name"]),
                "engine": str(p["engine"]), "role": str(p["role"]),
                "is_true_stereo": bool(p.get("is_true_stereo", False)),
                "pan": float(tsp["pan"]), "target_rms_db": float(tsp["db"]),
                "mute_section": tsp["mute"], "relax_used": int(relax_used),
                "sounding_class": s_cls, "sounding_shift_semis": s_sh,
                "n_sub_a0_doubled_notes": int(sub_a0),
                "n_super_c8_doubled_notes": int(super_c8),
                "sounding_reason": str(p["_sounding_reason"]),
                "sounding_profile": p["_sounding_profile"],
                "midi_sha256": p["_midi_sha"], "phrase_a_sha256": p["_phrase_a_sha"], "phrase_b_sha256": p["_phrase_b_sha"],
                "n_notes": len(tw), "quality": p["_qual"],
            })

        if sp["plate_db"] is not None:
            mix = mix + g02_tb.apply_plate_send(mix, ir_plate, sp["plate_db"])
        if sp["bus_comp"]:
            mix = g02_tb.apply_bus_comp_44k(mix, thresh_db=-15.5, ratio=4.0, makeup_db=1.2)
        pk = float(np.max(np.abs(mix)))
        if pk > 0.89:
            mix *= 0.89 / pk

        max_jw = max_js = 0.0
        for i in range(len(t_lists_w)):
            for j in range(i + 1, len(t_lists_w)):
                max_jw = max(max_jw, g02_tb.onset_jaccard(t_lists_w[i], t_lists_w[j]))
                max_js = max(max_js, g02_tb.onset_jaccard(t_lists_s[i], t_lists_s[j]))

        s8 = min(n_out - 2, max(1, int(round(8.0 * SR / r_speed))))
        jump_8s = float(np.max(np.abs(mix[s8] - mix[s8 - 1])))
        loc_rms = max(float(np.sqrt(np.mean(mix[max(0, s8 - 4410) : min(n_out, s8 + 4410)] ** 2))), 1e-9)
        sp_ratio = round(jump_8s / loc_rms, 3)

        mix_path = adir / "mix.wav"
        sf.write(str(mix_path), mix.astype(np.float32), SR, subtype="FLOAT")

        all_notes.sort(key=lambda r: (r["onset_s"], r["pitch_midi"], r["track_id"]))
        for nid, rn in enumerate(all_notes):
            rn["note_id"] = nid
        atk_med = round(float(np.median([float(t["quality"]["median_attack_lag_ms"]) / r_speed for t in track_metas])), 1)
        rel_med = round(float(np.median([float(t["quality"]["median_release_lag_ms"]) / r_speed for t in track_metas])), 1)
        meta = {
            "slug": slug, "arrangement_id": slug[:6], "split": args.split,
            "archetype": int(sp["archetype"]), "is_native_s0": bool(s_semi == 0),
            "is_tight_pan": bool(sp["is_tight_pan"]), "shift_semis": s_semi,
            "varispeed_up_down": [up, down],
            "varispeed_filter": "none" if s_semi == 0 else f"firwin(2*32*{max(up,down)}+1,1/{max(up,down)},kaiser_6.5)",
            "r_speed": round(r_speed, 6), "cents_err": cents_err,
            "bpm": round(112.0 * r_speed, 2), "key": g03_tb.KEY_NAMES_MINOR[s_semi],
            "native_sr": SR, "subtype": "FLOAT", "num_frames": n_out, "duration_s": round(dur_out, 4),
            "n_tracks": len(track_metas),
            "n_gt_notes": len(all_notes),
            "n_faithful_tracks": int(sum(1 for t in track_metas if t["sounding_class"] == "faithful_0")),
            "max_relax": max(int(t["relax_used"]) for t in track_metas),
            "n_relaxed": sum(1 for t in track_metas if int(t["relax_used"]) > 0),
            "audio_relpath": f"arrangements/{slug}/mix.wav",
            "audio_sha256": sha256_file(mix_path),
            "dbfs_rms": round(g02_tb.rms_db(mix), 3),
            "dbfs_peak": round(float(20.0 * np.log10(max(float(np.max(np.abs(mix))), 1e-18))), 3),
            "max_pairwise_midi_jaccard": round(max_jw, 4),
            "max_pairwise_sounding_jaccard": round(max_js, 4),
            "splice_8s_jump_ratio": sp_ratio,
            "median_attack_lag_ms": atk_med, "median_release_lag_ms": rel_med,
            "is_crisp_attack": bool(atk_med <= 40.0),
            "is_crisp_release": bool(rel_med <= 80.0),
            "is_short_med_release": bool(rel_med <= SHORT_MED_REL_MS),
            "short_med_release_threshold_ms": SHORT_MED_REL_MS,
            "fx": {"plate_db": sp["plate_db"], "bus_comp": sp["bus_comp"], "delay": sp["delay"]},
            "tracks": track_metas, "notes": all_notes,
        }
        (adir / "arrangement_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        arr_records.append(meta)

    man_headers = [{k: v for k, v in a.items() if k != "notes"} for a in arr_records]
    manifest = {
        "schema": "g04_tier_b_manifest_v1", "split": args.split,
        "seed": args.seed if args.split == "dev" else "PRIVATE_SEALED",
        "plan_attempt": int(attempt),
        "plan_summary": psummary,
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_arrangements": len(arr_records),
        "total_gt_notes": int(sum(a["n_gt_notes"] for a in arr_records)),
        "sounding_class_counts": dict(sorted(snd_cls_counts.items())),
        "sounding_class_counts_native_s0": dict(sorted(snd_cls_nat.items())),
        "sounding_class_counts_varispeed": dict(sorted(snd_cls_vs.items())),
        "arrangements": man_headers,
    }
    mpath = out_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    msha = sha256_file(mpath)
    wall = round(time.perf_counter() - t0, 2)
    print(f"[build_g04_tier_b] DONE split={args.split} n={len(arr_records)} gt={manifest['total_gt_notes']} wall={wall}s manifest_sha={msha}", flush=True)
    if args.split == "dev":
        for a in arr_records:
            print(f"  {a['arrangement_id']} arch={a['archetype']} s={a['shift_semis']:+d} trk={a['n_tracks']} (f={a['n_faithful_tracks']}) gt={a['n_gt_notes']:3d} dur={a['duration_s']:5.2f}s atk={a['median_attack_lag_ms']:5.1f} rel={a['median_release_lag_ms']:5.1f} sm={int(a['is_short_med_release'])} cr={int(a['is_crisp_release'])} ca={int(a['is_crisp_attack'])} tp={int(a['is_tight_pan'])} jw={a['max_pairwise_midi_jaccard']:.3f}", flush=True)

    if args.verify_physics:
        checks: Dict[str, Any] = {}
        all_ok = True

        def _chk(name: str, ok: bool, detail: Any) -> None:
            nonlocal all_ok
            checks[name] = {"pass": bool(ok), "detail": detail}
            if not ok:
                all_ok = False

        exp_n = 8 if args.split == "dev" else 12
        _chk("arrangement_count", len(arr_records) == exp_n, len(arr_records))
        id_rx = re.compile(r"^g4d_\d{2}$" if args.split == "dev" else r"^g4b_\d{2}$")
        bad_ids = [a["arrangement_id"] for a in arr_records if not id_rx.fullmatch(str(a["arrangement_id"]))]
        _chk("arrangement_id_regex", len(bad_ids) == 0 and len({a["arrangement_id"] for a in arr_records}) == exp_n, bad_ids)
        tot_t = sum(a["n_tracks"] for a in arr_records)
        all_t = [t for a in arr_records for t in a["tracks"]]
        u_pid = {t["patch_id"] for t in all_t}
        u_en = {f"{str(t['engine']).lower()}::{str(t['patch_name']).lower().strip()}" for t in all_t}
        u_mid = {t["midi_sha256"] for t in all_t}
        u_aud = {t["phrase_a_sha256"] for t in all_t} | {t["phrase_b_sha256"] for t in all_t}
        _chk("zero_intra_split_4key_reuse", len(u_pid) == tot_t and len(u_en) == tot_t and len(u_mid) == tot_t and len(u_aud) == 2 * tot_t, {"pid": len(u_pid), "en": len(u_en), "mid": len(u_mid), "aud": len(u_aud), "tot_t": tot_t})
        ex_pid_s = set(excl["patch_id_sha256"]); ex_en_s = set(excl["engine_name_sha256"])
        ex_mid_s = set(excl["midi_sha256"]); ex_aud_s = set(excl["audio_sha256"])
        ov_4 = (
            len({sha256_str(x) for x in u_pid} & ex_pid_s)
            + len({sha256_str(x) for x in u_en} & ex_en_s)
            + len(u_mid & ex_mid_s)
            + len(u_aud & ex_aud_s)
        )
        _chk("zero_post_render_excl_overlap", ov_4 == 0, ov_4)
        bass_bad = 0
        for sp_i, a_i in zip(specs, arr_records):
            for tsp_i, tm_i in zip(sp_i["tracks"], a_i["tracks"]):
                wants_bass = ("bass_groove" in tsp_i["roles"])
                is_bass = (tm_i["role"] == "bass_groove")
                if wants_bass != is_bass:
                    bass_bad += 1
        _chk("bass_role_integrity", bass_bad == 0, bass_bad)
        _chk("every_track_has_notes", all(int(t["n_notes"]) > 0 for t in all_t), tot_t)
        mshas = [a["audio_sha256"] for a in arr_records]
        _chk("zero_mix_sha_dup", len(set(mshas)) == len(mshas), f"{len(set(mshas))}/{len(mshas)}")
        _chk("half_native_s0", sum(a["is_native_s0"] for a in arr_records) == exp_n // 2, sum(a["is_native_s0"] for a in arr_records))
        vs_neg = sum(int(a["shift_semis"]) < 0 for a in arr_records)
        vs_pos = sum(int(a["shift_semis"]) > 0 for a in arr_records)
        _chk("vs_neg_eq_vs_pos", vs_neg == vs_pos == exp_n // 4, [vs_neg, vs_pos])
        # Verify 2x2 is_native_s0 x is_short_med_release post-render!
        c22 = collections.Counter((a["is_native_s0"], a["is_short_med_release"]) for a in arr_records)
        _chk("orthog_nat_x_short250", all(c22[(nn, ss)] == exp_n // 4 for nn in (True, False) for ss in (True, False)), {f"n{int(k[0])}s{int(k[1])}": c22[k] for k in sorted(c22)})
        cr_n = sum(a["is_crisp_release"] and a["is_native_s0"] for a in arr_records)
        cr_v = sum(a["is_crisp_release"] and (not a["is_native_s0"]) for a in arr_records)
        _chk("crisp80_balanced", abs(cr_n - cr_v) <= 1, [cr_n, cr_v])
        sl_n = sum((not a["is_crisp_attack"]) and a["is_native_s0"] for a in arr_records)
        sl_v = sum((not a["is_crisp_attack"]) and (not a["is_native_s0"]) for a in arr_records)
        _chk("slow_atk_variance_and_balance", (sl_n + sl_v) >= (1 if args.split == "dev" else 2) and abs(sl_n - sl_v) <= 1, [sl_n, sl_v])
        f_n = sum((a["n_faithful_tracks"] == a["n_tracks"]) and a["is_native_s0"] for a in arr_records)
        f_v = sum((a["n_faithful_tracks"] == a["n_tracks"]) and (not a["is_native_s0"]) for a in arr_records)
        min_f = 1 if args.split == "dev" else 2
        _chk("faithful_mix_balanced", f_n >= min_f and f_v >= min_f and abs(f_n - f_v) <= 1, [f_n, f_v])
        tr_n = sum(str(t["sounding_class"]).startswith("transposed_") for a in arr_records if a["is_native_s0"] for t in a["tracks"])
        tr_v = sum(str(t["sounding_class"]).startswith("transposed_") for a in arr_records if not a["is_native_s0"] for t in a["tracks"])
        _chk("transposed_trk_balanced", abs(tr_n - tr_v) <= 2, [tr_n, tr_v])
        # Verify tight_pan de-confounded (1 nat + 1 vs)
        tp_n = sum(a["is_tight_pan"] and a["is_native_s0"] for a in arr_records)
        tp_v = sum(a["is_tight_pan"] and (not a["is_native_s0"]) for a in arr_records)
        _chk("tight_pan_balanced_1_1", tp_n == 1 and tp_v == 1, [tp_n, tp_v])
        _chk("jaccard_w_lt_065", max(a["max_pairwise_midi_jaccard"] for a in arr_records) < 0.65, max(a["max_pairwise_midi_jaccard"] for a in arr_records))
        _chk("jaccard_s_lt_065", max(a["max_pairwise_sounding_jaccard"] for a in arr_records) < 0.65, max(a["max_pairwise_sounding_jaccard"] for a in arr_records))
        _chk("zero_splice_click", max(a["splice_8s_jump_ratio"] for a in arr_records) < 2.5, max(a["splice_8s_jump_ratio"] for a in arr_records))
        _chk("cents_lt_003", max(abs(float(a["cents_err"])) for a in arr_records) < 0.03, max(abs(float(a["cents_err"])) for a in arr_records))
        tot_b = 0; bad_sr = nonfin = bad_p = 0; max_pk = 0.0
        for a in arr_records:
            p = out_dir / a["audio_relpath"]
            tot_b += p.stat().st_size
            w, sr = sf.read(str(p), dtype="float32", always_2d=True)
            if sr != SR or w.shape != (int(a["num_frames"]), 2): bad_sr += 1
            if not np.all(np.isfinite(w)): nonfin += 1
            else: max_pk = max(max_pk, float(np.max(np.abs(w))))
            for n in a["notes"]:
                if not (21 <= int(n["pitch_midi"]) <= 108 and 21 <= int(n["sounding_pitch_midi"]) <= 108): bad_p += 1
        _chk("audio_clean", bad_sr == 0 and nonfin == 0 and max_pk <= 0.99, {"bad_sr": bad_sr, "nonfin": nonfin, "max_pk": round(max_pk, 5)})
        _chk("pitches_21_108", bad_p == 0, bad_p)
        tot_mb = round(tot_b / 1e6, 2)
        _chk("disk_under_cap", tot_mb <= (65.0 if args.split == "dev" else 100.0), tot_mb)
        free_gb = round(shutil.disk_usage(out_dir).free / 1e9, 3)
        _chk("free_gb_ge_10", free_gb >= 10.0, free_gb)
        receipt = {
            "all_pass": all_ok, "split": args.split, "total_mb": tot_mb, "free_gb": free_gb,
            "manifest_sha256": msha, "plan_attempt": int(attempt), "plan_summary": psummary,
            "total_sub_a0_doubled_notes": int(sum(int(t.get("n_sub_a0_doubled_notes", 0)) for t in all_t)),
            "total_super_c8_doubled_notes": int(sum(int(t.get("n_super_c8_doubled_notes", 0)) for t in all_t)),
            "sounding_class_counts": manifest["sounding_class_counts"],
            "sounding_class_counts_native_s0": manifest["sounding_class_counts_native_s0"],
            "sounding_class_counts_varispeed": manifest["sounding_class_counts_varispeed"],
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "checks": checks,
        }
        (out_dir / "physics_verify_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print(f"[verify_physics_g04_tb] ALL_PASS={all_ok} total_mb={tot_mb} free_gb={free_gb}", flush=True)
        for k, v in checks.items():
            if not v["pass"]:
                print(f"  FAIL {k}: {v['detail']}", flush=True)
        return 0 if all_ok else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
