#!/usr/bin/env python3
"""Deterministic `G05` Tier B Full-Factorial Real Multi-VST + SFZ Builder (`R71-Branch-G`).

Authority:
  - benchmarks/G05/G05_CONTRACT.md v1.1 §4 (74fc4e11...)
  - DIRECTOR_LOG.md Entry 073 (D-E073-3, O5, O8)

Governance:
  - Writes ONLY inside `--out-dir` (strictly under `R71-Branch-G/branch/`).
  - Reuses untouched frozen `build_g02_tier_b.py`, `build_g03_tier_b.py`,
    `build_g04_tier_b.py`, and `audit_g02_dev_patch_octaves.py` (64-hex SHA checked).
  - Reads untouched `general_separator_bank/bank_manifest.json` (`71` remaining qualified
    from `112` unused allowed-5 MIDI-backed) PLUS `custodian_private/G05/expansion_bank/`.
  - `12 dev` (`g5d_01..12`, full `2x2x3` factorial) + `24 blind_v5` (`g5b_01..24`, full
    `2x2x2x3` AND `6x2x2` factorial with provable-max `4/6` sign-balanced archetypes).
  - Deterministic `1:2` triple+leftover stratified partition eliminating `504`-stratum
    singleton starvation (`§4.1`).
  - Logs `n_atk_obs` (`O5`) and `n_rel_obs` (`§4`) against `G2B` silent defaults (`999/200 ms`).
  - Never prints patch names or IDs to stdout on `blind_v5` or `--dry-run-plan`.
  - DO NOT run live emission/sealing prior to Entry 074 Director authorization (`NO AUTO-SEAL`).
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
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import firwin, resample_poly

assert __debug__, "build_g05_tier_b.py must run without Python -O optimization"

BRANCH_ROOT = Path(__file__).resolve().parents[2]
PRIV_NAME = "custodian_" + "private"
SR = 44100
SHORT_MED_REL_MS = 250.0
CRISP_REL_MS = 80.0
SLOW_ATK_MS = 40.0

G02_TB_PATH = BRANCH_ROOT / "benchmarks" / "G02" / "build_g02_tier_b.py"
G02_TB_EXPECTED_SHA = "1dae074504a26d9c5286c8d7959006ba84da93ec84c16642d6d3ddcdfb7a20ee"
G03_TB_PATH = BRANCH_ROOT / "benchmarks" / "G03" / "build_g03_tier_b.py"
G03_TB_EXPECTED_SHA = "af5f29ba656c9a6ad9dda86d6d8c49ffbd2732ad1450f2427f98f0bfa28d6ca4"
G04_TB_PATH = BRANCH_ROOT / "benchmarks" / "G04" / "build_g04_tier_b.py"
G04_TB_EXPECTED_SHA = "fef70704c1987b32329ae68751d0d1b509f0388ecd1bae9ab69ef716f65139b2"
AUDIT_PATH = BRANCH_ROOT / "custodian_tools" / "audit_g02_dev_patch_octaves.py"
AUDIT_EXPECTED_SHA = "e4ffc12b0767977496ae4e0f0081a83ea3b07376e15ec9288feb022429d3215d"
BANK_MANIFEST_EXPECTED_SHA = "5914f562483c5e64caac9f7d81ffd1e8c3813cff85d36ce44ddb62aef68e4cf5"

DEFAULT_EXP_DIR = BRANCH_ROOT / PRIV_NAME / "G05" / "expansion_bank"
DEFAULT_EXCL_PATH = BRANCH_ROOT / PRIV_NAME / "G05" / "exclude_hashes_g05.json"

EXTRA_ARTIC = ("tremolo", "trill", "pizz", "fall", "doit", "reverse", "riser", "sfx")
SLOW_NONBASS_ROLES = {"pad_chords", "melodic_lead", "brass_stabs", "keys_comp", "pluck_riff"}
ALL_NONBASS_ROLES = SLOW_NONBASS_ROLES | {"high_chime"}
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_MPE_WORD_RE = re.compile(r"\bmpe\b")
RESERVED_DEV_SEEDS = {
    20260201, 20260202, 20260301, 20260302,
    20260401, 20260402, 20260501, 20260502,
}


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


def is_hazardous_g05(item: Dict[str, Any], hazardous_substrs: Sequence[str], from_expansion: bool = False) -> bool:
    """Exact G02 hazard parity, except word-boundary \\bmpe\\b on sfz so 'truMPEt' passes."""
    eng = str(item.get("engine", "")).strip().lower()
    blob = " ".join([
        str(item.get("category", "")),
        str(item.get("name", "")),
        str(item.get("id", "")),
    ]).lower()
    for tok in hazardous_substrs:
        if tok == "mpe" and eng == "sfz":
            if _MPE_WORD_RE.search(blob):
                return True
        elif tok in blob:
            return True
    if from_expansion:
        tags_s = " ".join(str(t) for t in (item.get("tags") or ())).lower()
        ablob = f"{blob} {tags_s}"
        if any(tok in ablob for tok in EXTRA_ARTIC):
            return True
    return False


def count_atk_rel_obs(
    w_a: np.ndarray,
    w_b: np.ndarray,
    na: List[Dict[str, Any]],
    nb: List[Dict[str, Any]],
    rms_db_fn: Any,
) -> Tuple[int, int]:
    """Exact parallel counter for build_g02_tier_b.measure_stem_quality:L173-263 (O5)."""
    n_atk = 0
    n_rel = 0
    hop = int(round(0.005 * SR))
    for w, nlist in ((w_a, na), (w_b, nb)):
        pk_db = float(rms_db_fn(w))
        if pk_db < -48.0:
            return 0, 0
        th_db = max(-42.0, pk_db - 28.0)
        mono = 0.5 * (w[:, 0] + w[:, 1])
        nf = len(mono) // hop
        env = np.sqrt(np.mean(mono[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-18)
        env_db = 20.0 * np.log10(env)
        onsets = sorted(set(round(float(n["onset_s"]), 2) for n in nlist))
        for t_on in onsets[:8]:
            f0_i = max(0, int(round(t_on / 0.005)))
            f1_i = min(nf, f0_i + 50)
            if f1_i - f0_i < 4:
                continue
            if float(np.max(env_db[f0_i:f1_i])) >= th_db:
                n_atk += 1
        for idx_n, n in enumerate(nlist):
            t_off = float(n["offset_s"])
            if t_off > 7.75:
                continue
            if any((float(m["onset_s"]) < t_off + 0.14 and float(m["offset_s"]) > t_off + 0.02) for j, m in enumerate(nlist) if j != idx_n):
                continue
            f_off = int(round(t_off / 0.005))
            if f_off < 4 or f_off + 20 >= nf:
                continue
            ref_db = float(np.max(env_db[max(0, f_off - 10) : f_off + 1]))
            if ref_db >= th_db:
                n_rel += 1
    return n_atk, n_rel


def build_g05_specs(split: str) -> List[Dict[str, Any]]:
    """Build exact §4.3 (24 blind_v5) or §4.4 (12 dev) orthogonalized arrangement specs."""
    prefix = "g5d" if split == "dev" else "g5b"
    lead_pool = {"melodic_lead", "pluck_riff", "high_chime", "brass_stabs"}
    lead_or_keys = lead_pool | {"keys_comp"}
    keys_pool = {"keys_comp", "pluck_riff"}
    bass_pool = {"bass_groove"}
    pad_pool = {"pad_chords"}

    def _arch(
        aid: int,
        s_semi: int,
        tag: str,
        target_slow_atk: bool,
        target_short_rel: bool,
        target_c80: bool,
        prefer_faithful: bool,
    ) -> Dict[str, Any]:
        if aid == 1:
            spec = {
                "slug": f"{prefix}_{tag}_2trk_bass_keys_dry",
                "archetype": 1, "shift_semis": s_semi, "plate_db": None, "bus_comp": False, "delay": False,
                "is_tight_pan": False,
                "tracks": [
                    {"roles": set(bass_pool), "db": -17.5, "pan": -0.15, "mute": None},
                    {"roles": set(keys_pool | {"brass_stabs"}), "db": -18.0, "pan": +0.45, "mute": None},
                ],
            }
        elif aid == 2:
            spec = {
                "slug": f"{prefix}_{tag}_2trk_pad_lead_plate",
                "archetype": 2, "shift_semis": s_semi, "plate_db": -13.0, "bus_comp": False, "delay": False,
                "is_tight_pan": False,
                "tracks": [
                    {"roles": set(pad_pool), "db": -19.0, "pan": -0.40, "mute": None},
                    {"roles": set(lead_or_keys | pad_pool), "db": -17.5, "pan": +0.45, "mute": None},
                ],
            }
        elif aid == 3:
            spec = {
                "slug": f"{prefix}_{tag}_3trk_bass_bed_lead",
                "archetype": 3, "shift_semis": s_semi, "plate_db": -15.0, "bus_comp": False, "delay": False,
                "is_tight_pan": False,
                "tracks": [
                    {"roles": set(bass_pool), "db": -17.5, "pan": -0.20, "mute": None},
                    {"roles": set(pad_pool | {"keys_comp"}), "db": -20.0, "pan": -0.55, "mute": None},
                    {"roles": set(lead_or_keys), "db": -18.5, "pan": +0.65, "mute": "mid_gap"},
                ],
            }
        elif aid == 4:
            spec = {
                "slug": f"{prefix}_{tag}_3trk_keys_pad_lead_tightpan",
                "archetype": 4, "shift_semis": s_semi, "plate_db": -14.0, "bus_comp": True, "delay": True,
                "is_tight_pan": True,
                "tracks": [
                    {"roles": set(keys_pool), "db": -18.0, "pan": 0.0, "mute": None},
                    {"roles": set(pad_pool | {"keys_comp"}), "db": -19.5, "pan": -0.10, "mute": None},
                    {"roles": set(lead_or_keys), "db": -19.0, "pan": +0.10, "mute": None},
                ],
            }
        elif aid == 5:
            spec = {
                "slug": f"{prefix}_{tag}_4trk_fullband_plate_comp",
                "archetype": 5, "shift_semis": s_semi, "plate_db": -14.5, "bus_comp": True, "delay": False,
                "is_tight_pan": False,
                "tracks": [
                    {"roles": set(bass_pool), "db": -17.5, "pan": 0.0, "mute": None},
                    {"roles": set(pad_pool), "db": -21.0, "pan": -0.60, "mute": None},
                    {"roles": set(keys_pool), "db": -19.0, "pan": +0.35, "mute": None},
                    {"roles": set(lead_or_keys), "db": -19.0, "pan": +0.75, "mute": "mid_gap"},
                ],
            }
        elif aid == 6:
            spec = {
                "slug": f"{prefix}_{tag}_4trk_showcase",
                "archetype": 6, "shift_semis": s_semi, "plate_db": -16.0, "bus_comp": True, "delay": False,
                "is_tight_pan": False,
                "tracks": [
                    {"roles": set(bass_pool), "db": -17.5, "pan": 0.0, "mute": None},
                    {"roles": set(keys_pool), "db": -19.0, "pan": -0.60, "mute": None},
                    {"roles": set(lead_or_keys), "db": -19.5, "pan": +0.50, "mute": "a_first_half"},
                    {"roles": set(pad_pool | {"melodic_lead"}), "db": -20.5, "pan": +0.75, "mute": None},
                ],
            }
        else:
            raise ValueError(aid)
        # §4.2 slow-attack slot flexibility: non-bass slots permit SLOW_NONBASS_ROLES (excl high_chime)
        if target_slow_atk:
            for tsp in spec["tracks"]:
                if "bass_groove" not in tsp["roles"]:
                    tsp["roles"] = set(SLOW_NONBASS_ROLES)
        spec["target_slow_atk"] = bool(target_slow_atk)
        spec["target_short_rel"] = bool(target_short_rel)
        spec["target_c80"] = bool(target_c80)
        spec["prefer_faithful"] = bool(prefer_faithful)
        return spec

    if split == "dev":
        # §4.4: 12 mixes (g5d_01..06 native, g5d_07..12 varispeed)
        nat_defs = [
            (1, 0, False, True, True, True),    # (A1, C, S, nat, 0, c80)
            (2, 0, True, True, False, True),    # (A2, Sl, S, nat, 0)
            (3, 0, True, False, False, False),  # (A3, Sl, L, nat, 0)
            (4, 0, False, False, False, True),  # (A4, C, L, nat, 0)
            (5, 0, True, True, False, False),   # (A5, Sl, S, nat, 0)
            (6, 0, False, False, False, False), # (A6, C, L, nat, 0)
        ]
        vs_defs = [
            (1, -4, True, False, False, True),  # (A1, Sl, L, vs, -4)
            (2, +4, False, False, False, True), # (A2, C, L, vs, +4)
            (3, +2, False, True, True, True),   # (A3, C, S, vs, +2, c80)
            (4, -2, True, True, False, False),  # (A4, Sl, S, vs, -2)
            (5, -1, False, True, True, False),  # (A5, C, S, vs, -1, c80)
            (6, +1, True, False, False, False), # (A6, Sl, L, vs, +1)
        ]
    else:
        # §4.3: 24 mixes (g5b_01..12 native, g5b_13..24 varispeed), 4/6 sign-balanced archetypes
        nat_defs = [
            (1, 0, False, True, True, True),    # 2trk
            (2, 0, True, True, False, True),
            (2, 0, False, False, False, True),
            (1, 0, True, False, False, True),
            (3, 0, False, True, True, True),    # 3trk
            (4, 0, True, True, False, False),
            (4, 0, False, False, False, True),
            (3, 0, True, False, False, False),
            (5, 0, False, True, True, False),   # 4trk
            (6, 0, True, True, False, False),
            (6, 0, False, False, False, False),
            (5, 0, True, False, False, False),
        ]
        vs_defs = [
            (2, -4, False, True, True, True),   # 2trk
            (1, +2, True, True, False, True),
            (1, -2, False, False, False, True),
            (2, +1, True, False, False, True),
            (4, +1, False, True, True, True),   # 3trk
            (3, -2, True, True, False, False),
            (3, +4, False, False, False, True),
            (4, -1, True, False, False, False),
            (6, -1, False, True, True, False),  # 4trk
            (5, +4, True, True, False, False),
            (5, +2, False, False, False, False),
            (6, -4, True, False, False, False),
        ]
    specs: List[Dict[str, Any]] = []
    for i, (aid, s, sl, sh, c80, pf) in enumerate(nat_defs + vs_defs, 1):
        specs.append(_arch(aid, s, f"{i:02d}", sl, sh, c80, pf))
    _assert_spec_matrix(specs, split)
    return specs


def _assert_spec_matrix(specs: List[Dict[str, Any]], split: str) -> None:
    vals = [-4, -2, -1, 1, 2, 4]
    if split == "blind_v5":
        assert len(specs) == 24
        assert len({(s["shift_semis"] == 0, s["target_slow_atk"], s["target_short_rel"], len(s["tracks"])) for s in specs}) == 24
        assert len({(s["archetype"], s["target_slow_atk"], s["target_short_rel"]) for s in specs}) == 24
        vs = [s for s in specs if s["shift_semis"] != 0]
        assert sorted(s["shift_semis"] for s in vs if not s["target_slow_atk"]) == vals
        assert sorted(s["shift_semis"] for s in vs if s["target_slow_atk"]) == vals
        assert sorted(s["shift_semis"] for s in vs if s["target_short_rel"]) == vals
        assert sorted(s["shift_semis"] for s in vs if not s["target_short_rel"]) == vals
        for nt in (2, 3, 4):
            xs = [s["shift_semis"] for s in vs if len(s["tracks"]) == nt]
            assert sum(x > 0 for x in xs) == 2 and set(abs(x) for x in xs) == {1, 2, 4}
        bal = []
        for a in range(1, 7):
            xs = sorted(s["shift_semis"] for s in vs if s["archetype"] == a)
            assert xs[0] != xs[1]
            if (xs[0] > 0) != (xs[1] > 0):
                bal.append(a)
        assert bal == [1, 2, 3, 4], bal
    else:
        assert len(specs) == 12
        assert len({(s["target_slow_atk"], s["target_short_rel"], len(s["tracks"])) for s in specs}) == 12
        for nn in (True, False):
            assert sum((s["shift_semis"] == 0) == nn and not s["target_slow_atk"] for s in specs) == 3
            assert sum((s["shift_semis"] == 0) == nn and s["target_short_rel"] for s in specs) == 3
        for a in range(1, 7):
            ar = [s for s in specs if s["archetype"] == a]
            assert len(ar) == 2 and sum(s["shift_semis"] == 0 for s in ar) == 1 and sum(s["target_slow_atk"] for s in ar) == 1


def partition_1_to_2(qualified: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministic §4.1 1:2 (dev:blind_v5) partition via complete triples + coarse parent counter."""
    groups: Dict[Tuple[str, str, int, int, int], List[Dict[str, Any]]] = collections.defaultdict(list)
    for pq in qualified:
        q = pq["_qual"]
        rel = float(q["median_release_lag_ms"])
        atk = float(q["median_attack_lag_ms"])
        rel_ok = bool(q.get("n_rel_obs", 1) > 0)
        atk_ok = bool(q.get("n_atk_obs", 1) > 0)
        rb = 0 if (rel_ok and rel <= CRISP_REL_MS) else (1 if (rel_ok and rel <= SHORT_MED_REL_MS) else 2)
        ab = 1 if (not atk_ok or atk > SLOW_ATK_MS) else 0
        pq["_rb"] = rb
        pq["_ab"] = ab
        key = (str(pq.get("role", "other")), str(pq["engine"]), int(pq["_ok_all_s"]), rb, ab)
        groups[key].append(pq)

    b0: List[Dict[str, Any]] = []
    b1: List[Dict[str, Any]] = []
    pc: Dict[Tuple[int, int, int, int], List[int]] = collections.defaultdict(lambda: [0, 0])
    leftovers: List[Dict[str, Any]] = []

    def _pkey(pq: Dict[str, Any]) -> Tuple[int, int, int, int]:
        return (int(pq.get("role") == "bass_groove"), int(pq["_ok_all_s"]), int(pq["_rb"]), int(pq["_ab"]))

    for sk in sorted(groups.keys()):
        grp = sorted(groups[sk], key=lambda p: (sha256_str(f"G05::{p['_ename']}"), p["id"]))
        n_full = (len(grp) // 3) * 3
        for j in range(0, n_full, 3):
            for idx, tgt_b0 in ((j, False), (j + 1, False), (j + 2, True)):
                it = grp[idx]
                pk = _pkey(it)
                if tgt_b0:
                    b0.append(it); pc[pk][0] += 1
                else:
                    b1.append(it); pc[pk][1] += 1
        leftovers.extend(grp[n_full:])

    for it in sorted(leftovers, key=lambda p: (sha256_str(f"G05::{p['_ename']}"), p["id"])):
        pk = _pkey(it)
        p0, p1 = pc[pk]
        if 2 * p0 < p1:
            b0.append(it); pc[pk][0] += 1
        elif 2 * p0 > p1:
            b1.append(it); pc[pk][1] += 1
        else:
            if 2 * len(b0) < len(b1):
                b0.append(it); pc[pk][0] += 1
            else:
                b1.append(it); pc[pk][1] += 1

    # Assert strict 4-key disjointness
    assert not ({p["id"] for p in b0} & {p["id"] for p in b1}), "b0/b1 patch_id overlap"
    assert not ({p["_ename"] for p in b0} & {p["_ename"] for p in b1}), "b0/b1 engine::name overlap"
    assert not ({p["_midi_sha"] for p in b0} & {p["_midi_sha"] for p in b1}), "b0/b1 midi_sha overlap"
    b0_a = {p["_phrase_a_sha"] for p in b0} | {p["_phrase_b_sha"] for p in b0}
    b1_a = {p["_phrase_a_sha"] for p in b1} | {p["_phrase_b_sha"] for p in b1}
    assert not (b0_a & b1_a), "b0/b1 audio_sha overlap"
    return b0, b1


def _abba_pick_order(n_half: int) -> List[int]:
    order: List[int] = []
    for i in range(n_half):
        if i % 2 == 0:
            order.extend([i, n_half + i])
        else:
            order.extend([n_half + i, i])
    return order


def screen_and_partition_g05(
    bank_patches: List[Dict[str, Any]],
    exp_patches: List[Dict[str, Any]],
    midi_lut: Dict[str, Path],
    g02_tb: Any,
    g03_tb: Any,
    audit_mod: Any,
    excl_pid_h: Set[str],
    excl_ename_h: Set[str],
    excl_midi_h: Set[str],
    excl_audio_h: Set[str],
    expected_excluded: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    raw_items: List[Dict[str, Any]] = []
    n_bank_allowed = n_bank_excl = 0
    seen_pid: Set[str] = set()
    seen_en: Set[str] = set()
    seen_mid: Set[str] = set()
    seen_aud: Set[str] = set()

    # 1. Existing general_separator_bank (allowed-5, MIDI-backed)
    for p in bank_patches:
        if p.get("split") not in ("train", "val"):
            continue
        eng = str(p.get("engine", "")).strip().lower()
        if eng not in g02_tb.ALLOWED_ENGINES:
            continue
        if is_hazardous_g05(p, g02_tb.HAZARDOUS_SUBSTRS, from_expansion=False):
            continue
        mp = g02_tb.resolve_midi(p, midi_lut)
        if mp is None:
            continue
        n_bank_allowed += 1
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
            n_bank_excl += 1
            continue
        if pid in seen_pid or ename in seen_en or msha in seen_mid or asha_a in seen_aud or asha_b in seen_aud:
            continue
        p2 = dict(p)
        p2["_resolved_midi"] = str(mp)
        p2["_midi_sha"] = msha
        p2["_phrase_a_sha"] = asha_a
        p2["_phrase_b_sha"] = asha_b
        p2["_ename"] = ename
        p2["engine"] = eng
        p2["_source_bank"] = "general_separator_bank"
        raw_items.append(p2)
        seen_pid.add(pid); seen_en.add(ename); seen_mid.add(msha); seen_aud.update((asha_a, asha_b))

    assert n_bank_allowed == 305, f"Expected n_bank_allowed=305, got {n_bank_allowed}"
    assert n_bank_excl == expected_excluded, f"Expected n_bank_excl={expected_excluded}, got {n_bank_excl}"

    # 2. G05 expansion_bank (allowed-6 incl sfz)
    # Keep bank_seen_* separate from exp_seen_* ([C-B1]): hard-assert cross-bank collision AND
    # intra-expansion pid/midi/audio collision; deterministically skip intra-expansion base-name
    # duplicates (e.g. distinct Surge XT library folders sharing a preset name), sorted by id.
    g05_engines = set(g02_tb.ALLOWED_ENGINES) | {"sfz"}
    n_exp_loaded = n_exp_haz = n_exp_intra_ename_dedup = 0
    exp_seen_pid: Set[str] = set()
    exp_seen_en: Set[str] = set()
    exp_seen_mid: Set[str] = set()
    exp_seen_aud: Set[str] = set()
    for p in sorted(exp_patches, key=lambda x: str(x.get("id", ""))):
        eng = str(p.get("engine", "")).strip().lower()
        if eng not in g05_engines:
            continue
        if is_hazardous_g05(p, g02_tb.HAZARDOUS_SUBSTRS, from_expansion=True):
            n_exp_haz += 1
            continue
        mp = Path(str(p["midi"]))
        pa = Path(str(p["phrase_a"]))
        pb = Path(str(p["phrase_b"]))
        assert mp.is_file() and pa.is_file() and pb.is_file(), "Missing expansion file"
        msha = sha256_file(mp)
        asha_a = sha256_file(pa)
        asha_b = sha256_file(pb)
        assert msha == p.get("midi_sha256") and asha_a == p.get("flac_sha256_a") and asha_b == p.get("flac_sha256_b"), "Expansion SHA drift!"
        pid = str(p["id"])
        ename = f"{eng}::{str(p.get('name', '')).lower().strip()}"
        assert not (
            sha256_str(pid) in excl_pid_h
            or sha256_str(ename) in excl_ename_h
            or msha in excl_midi_h
            or asha_a in excl_audio_h
            or asha_b in excl_audio_h
        ), "Expansion patch collided with exclude_hashes_g05.json!"
        assert not (
            pid in seen_pid or ename in seen_en or msha in seen_mid or asha_a in seen_aud or asha_b in seen_aud
        ), "Expansion patch collided with remaining general_separator_bank!"
        assert not (
            pid in exp_seen_pid or msha in exp_seen_mid or asha_a in exp_seen_aud or asha_b in exp_seen_aud
        ), "Intra-expansion pid/midi/audio collision!"
        if ename in exp_seen_en:
            n_exp_intra_ename_dedup += 1
            continue
        p2 = dict(p)
        p2["_resolved_midi"] = str(mp)
        p2["_midi_sha"] = msha
        p2["_phrase_a_sha"] = asha_a
        p2["_phrase_b_sha"] = asha_b
        p2["_ename"] = ename
        p2["engine"] = eng
        p2["_source_bank"] = "g05_expansion_bank"
        raw_items.append(p2)
        exp_seen_pid.add(pid); exp_seen_en.add(ename); exp_seen_mid.add(msha); exp_seen_aud.update((asha_a, asha_b))
        n_exp_loaded += 1

    # 3. Independent screening (measure_stem_quality + n_atk_obs/n_rel_obs + classify_track_g03)
    qualified: List[Dict[str, Any]] = []
    n_rej_qual = n_rej_lown = n_rej_chord = 0
    n_atk_zero = n_rel_zero = 0
    rej_by_role_eng: Dict[str, int] = collections.Counter()
    rej_minhit_by_re: Dict[str, int] = collections.Counter()
    for p in raw_items:
        role = str(p.get("role", ""))
        eng = str(p["engine"])
        re_k = f"{role}__{eng}"
        na, nb = g02_tb.extract_dual_phrase_notes(Path(p["_resolved_midi"]))
        if len(na) < 4 or len(nb) < 4:
            n_rej_qual += 1; rej_by_role_eng[re_k] += 1
            continue
        wa = g02_tb.load_clip_8s(p["phrase_a"])
        wb = g02_tb.load_clip_8s(p["phrase_b"])
        q = dict(g02_tb.measure_stem_quality(wa, wb, na, nb, role))
        n_atk_obs, n_rel_obs = count_atk_rel_obs(wa, wb, na, nb, g02_tb.rms_db)
        q["n_atk_obs"] = int(n_atk_obs)
        q["n_rel_obs"] = int(n_rel_obs)
        q["atk_is_default_999"] = bool(n_atk_obs == 0)
        q["rel_is_default_200"] = bool(n_rel_obs == 0)
        if not q["ok"]:
            n_rej_qual += 1; rej_by_role_eng[re_k] += 1
            if min(float(q.get("hit_a", 1.0)), float(q.get("hit_b", 1.0))) < 0.90:
                rej_minhit_by_re[re_k] += 1
            continue
        if n_atk_obs == 0:
            n_atk_zero += 1
            rej_by_role_eng[re_k] += 1
            continue
        if n_rel_obs == 0:
            n_rel_zero += 1
        full16 = np.vstack([wa, wb])
        notes16 = list(na) + [{**n, "onset_s": n["onset_s"] + 8.0, "offset_s": n["offset_s"] + 8.0} for n in nb]
        atk_for_prof = float(q["median_attack_lag_ms"]) if n_atk_obs > 0 else 40.0
        prof = audit_mod.measure_isolated_stem_profile(full16, SR, notes16, audit_mod.DKS, attack_lag_ms=atk_for_prof)
        n_used = int(prof.get("n_notes_used", 0))
        n_v0 = int(prof.get("n_valid_by_dk", {}).get("0", 0))
        if n_used < 3 or n_v0 < 3:
            n_rej_lown += 1; rej_by_role_eng[re_k] += 1
            continue
        s_cls, s_reason = g03_tb.classify_track_g03(prof, audit_mod)
        if s_cls == "multi_pitch_chord":
            n_rej_chord += 1; rej_by_role_eng[re_k] += 1
            continue
        p_min = int(min(int(n["pitch_midi"]) for n in notes16))
        p_max = int(max(int(n["pitch_midi"]) for n in notes16))
        s_sh = int(g03_tb.sounding_shift_for_class(s_cls))
        med_snd_midi = float(statistics.median(int(n["pitch_midi"]) + s_sh for n in notes16))
        ok_all_s = (p_min - 4 >= 21 and p_max + 4 <= 108 and p_min + s_sh - 4 >= 21 and p_max + s_sh + 4 <= 108)
        pq = dict(p)
        pq["_qual"] = q
        pq["_sounding_class"] = s_cls
        pq["_sounding_shift"] = s_sh
        pq["_sounding_reason"] = s_reason
        pq["_med_snd_midi"] = med_snd_midi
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

    b0, b1 = partition_1_to_2(qualified)

    def _qcnt(lst: List[Dict[str, Any]]) -> Dict[str, int]:
        c = collections.Counter()
        for p in lst:
            ab = "Sl" if p["_ab"] == 1 else "C"
            rb = "c80" if p["_rb"] == 0 else ("m250" if p["_rb"] == 1 else "L")
            bd = "b" if p.get("role") == "bass_groove" else "nb"
            c[f"{ab}_{rb}_{bd}"] += 1
            if p["_ok_all_s"]:
                c[f"{ab}_{rb}_{bd}_ok"] += 1
        return dict(sorted(c.items()))

    stats = {
        "n_bank_allowed": n_bank_allowed,
        "n_bank_excl": n_bank_excl,
        "n_bank_unused": 305 - n_bank_excl,
        "n_exp_loaded": n_exp_loaded,
        "n_exp_haz": n_exp_haz,
        "n_exp_intra_ename_dedup": n_exp_intra_ename_dedup,
        "n_qualified": len(qualified),
        "n_qualified_ok_all_s": sum(1 for p in qualified if p["_ok_all_s"]),
        "n_rej_qual": n_rej_qual,
        "n_rej_lown": n_rej_lown,
        "n_rej_chord": n_rej_chord,
        "n_atk_obs_zero": n_atk_zero,
        "n_rel_obs_zero": n_rel_zero,
        "rej_by_role_engine": dict(sorted(rej_by_role_eng.items())),
        "rej_minhit_by_role_engine": dict(sorted(rej_minhit_by_re.items())),
        "qual_by_engine": dict(sorted(collections.Counter(p["engine"] for p in qualified).items())),
        "qual_by_role": dict(sorted(collections.Counter(p["role"] for p in qualified).items())),
        "qual_by_source": dict(sorted(collections.Counter(p["_source_bank"] for p in qualified).items())),
        "n_b0": len(b0),
        "n_b1": len(b1),
        "b0_quads": _qcnt(b0),
        "b1_quads": _qcnt(b1),
    }
    return b0, b1, stats


def search_orthogonal_plan(
    qualified: List[Dict[str, Any]],
    specs: List[Dict[str, Any]],
    split: str,
    seed: int,
    varispeed_table: Dict[int, Tuple[int, int]],
    preview_fn: Any,
    jaccard_fn: Any,
    max_attempts: int = 5000,
) -> Tuple[List[List[Tuple[Dict[str, Any], int, bool]]], Dict[str, Any], int, int]:
    """Deterministic plan search across fallback tiers 0 -> 1 -> 2 (never automatic tier 3!).

    RNG seed per attempt is `seed + tier * 1_000_003 + attempt * 97` (at `tier == 0`, exact
    `seed + attempt * 97` per §4.5; tier offset keeps tiers 1/2 stream-disjoint from tier 0).
    """
    n_half = len(specs) // 2
    abba = _abba_pick_order(n_half)
    # Process rarest (Sl, S) first, then (C, S, c80), then (Sl, L), then rest (preserving ABBA within priority)
    def _prio(i: int) -> int:
        s = specs[i]
        if s["target_slow_atk"] and s["target_short_rel"]:
            return 0
        if (not s["target_slow_atk"]) and s["target_short_rel"] and s["target_c80"]:
            return 1
        if s["target_slow_atk"]:
            return 2
        if s["target_short_rel"]:
            return 3
        return 4

    pick_order = sorted(abba, key=lambda i: (_prio(i), abba.index(i)))

    def _run_tier(tier: int) -> Optional[Tuple[List[List[Tuple[Dict[str, Any], int, bool]]], Dict[str, Any], int]]:
        allow_bass_fb = (tier >= 2)
        c80_diff_cap = 1 if tier == 0 else 2
        c80_min_half_blind = 2 if tier == 0 else 1
        c80_min_tot = 4 if split == "blind_v5" else 2
        faith_min_half = 4 if split == "blind_v5" else 2
        faith_diff_cap = 2
        tr_diff_cap = 4 if split == "blind_v5" else 2

        for attempt in range(max_attempts):
            rng = np.random.default_rng(seed + tier * 1_000_003 + attempt * 97)
            pool = list(qualified)
            rng.shuffle(pool)
            used: Set[str] = set()
            used_en: Set[str] = set()
            used_mid: Set[str] = set()
            used_aud: Set[str] = set()
            plan: List[Optional[List[Tuple[Dict[str, Any], int, bool]]]] = [None] * len(specs)
            failed = False

            for si in pick_order:
                sp = specs[si]
                s_semi = int(sp["shift_semis"])
                up, down = varispeed_table[s_semi]
                r_speed = float(down) / float(up)
                dur_out = float(int(math.ceil(16 * SR * up / down))) / float(SR)
                t_slow = bool(sp["target_slow_atk"])
                t_short = bool(sp["target_short_rel"])
                t_c80 = bool(sp["target_c80"])
                t_faith = bool(sp["prefer_faithful"])
                n_trk = len(sp["tracks"])
                n_maj = n_trk // 2 + 1
                n_slow_got = 0
                n_short_got = 0
                n_c80_got = 0
                ex_w: List[List[Dict[str, Any]]] = []
                ex_s: List[List[Dict[str, Any]]] = []
                picks: List[Tuple[Dict[str, Any], int, bool]] = []
                root_anchor: Optional[int] = None

                for tsp in sp["tracks"]:
                    wants_bass = ("bass_groove" in tsp["roles"])
                    chosen = None
                    chosen_rlx = 0
                    chosen_bfb = False
                    for relax in range(7):
                        for p in pool:
                            if (
                                p["id"] in used
                                or p["_ename"] in used_en
                                or p["_midi_sha"] in used_mid
                                or p["_phrase_a_sha"] in used_aud
                                or p["_phrase_b_sha"] in used_aud
                            ):
                                continue
                            bfb = False
                            if p["role"] not in tsp["roles"]:
                                if wants_bass:
                                    # Tier 2 fallback: low-register sfz or keys_comp (med sounding MIDI <= 48) on (Sl, S) only
                                    if (
                                        allow_bass_fb
                                        and t_slow and t_short
                                        and relax >= 5
                                        and (p["engine"] == "sfz" or p["role"] == "keys_comp")
                                        and float(p["_med_snd_midi"]) + s_semi <= 48.0
                                    ):
                                        bfb = True
                                    else:
                                        continue
                                else:
                                    if not (relax >= 6 and p["role"] in (SLOW_NONBASS_ROLES if t_slow else ALL_NONBASS_ROLES)):
                                        continue
                            if p["_p_min"] + s_semi < 21 or p["_p_max"] + s_semi > 108:
                                continue
                            if p["_p_min"] + p["_sounding_shift"] + s_semi < 21 or p["_p_max"] + p["_sounding_shift"] + s_semi > 108:
                                continue
                            q = p["_qual"]
                            rel_obs_ok = bool(q.get("n_rel_obs", 1) > 0)
                            atk_obs_ok = bool(q.get("n_atk_obs", 1) > 0)
                            rel_eff = float(q["median_release_lag_ms"]) / r_speed
                            atk_eff = float(q["median_attack_lag_ms"]) / r_speed
                            # Unconditionally reject silent 200ms default from short/crisp release cells (§4)
                            # and silent 999ms default (n_atk_obs == 0) from all cells (O5)
                            if (t_short or t_c80) and not rel_obs_ok:
                                continue
                            if not atk_obs_ok:
                                continue
                            if relax < 4:
                                if t_slow and n_slow_got < n_maj and atk_eff <= SLOW_ATK_MS:
                                    continue
                                if (not t_slow) and n_trk - len(picks) <= (n_trk - (n_maj - 1)) and atk_eff > SLOW_ATK_MS and relax < 3:
                                    continue
                            if relax < 4:
                                if t_c80 and n_c80_got < n_maj and relax < 3 and (not rel_obs_ok or rel_eff > CRISP_REL_MS):
                                    continue
                                if t_short and n_short_got < n_maj and (not rel_obs_ok or rel_eff > SHORT_MED_REL_MS):
                                    continue
                                if (not t_short) and rel_obs_ok and rel_eff <= SHORT_MED_REL_MS and relax < 3:
                                    continue
                            if t_faith and relax < 2 and p["_sounding_class"] != "faithful_0":
                                continue
                            if root_anchor is not None and relax < 1 and q.get("root_pc_a") != root_anchor:
                                continue
                            cw, cs = preview_fn(p["_na"], p["_nb"], tsp["mute"], s_semi, p["_sounding_shift"], r_speed, dur_out)
                            if not cw:
                                continue
                            if ex_w and (any(jaccard_fn(cw, ew) >= 0.65 for ew in ex_w) or any(jaccard_fn(cs, es) >= 0.65 for es in ex_s)):
                                continue
                            chosen = p
                            chosen_rlx = relax
                            chosen_bfb = bfb
                            break
                        if chosen is not None:
                            break
                    if chosen is None:
                        failed = True
                        break
                    used.add(chosen["id"])
                    used_en.add(chosen["_ename"])
                    used_mid.add(chosen["_midi_sha"])
                    used_aud.update((chosen["_phrase_a_sha"], chosen["_phrase_b_sha"]))
                    cq = chosen["_qual"]
                    if cq.get("n_atk_obs", 1) > 0 and float(cq["median_attack_lag_ms"]) / r_speed > SLOW_ATK_MS:
                        n_slow_got += 1
                    if cq.get("n_rel_obs", 1) > 0 and float(cq["median_release_lag_ms"]) / r_speed <= SHORT_MED_REL_MS:
                        n_short_got += 1
                    if cq.get("n_rel_obs", 1) > 0 and float(cq["median_release_lag_ms"]) / r_speed <= CRISP_REL_MS:
                        n_c80_got += 1
                    if root_anchor is None:
                        root_anchor = cq.get("root_pc_a")
                    cw, cs = preview_fn(chosen["_na"], chosen["_nb"], tsp["mute"], s_semi, chosen["_sounding_shift"], r_speed, dur_out)
                    ex_w.append(cw); ex_s.append(cs)
                    picks.append((chosen, chosen_rlx, chosen_bfb))
                if failed:
                    break
                # Immediate per-mix exact (atk, rel) quadrant check using round(..., 1)
                atks = [float(p["_qual"]["median_attack_lag_ms"]) / r_speed for p, _, _ in picks if p["_qual"].get("n_atk_obs", 1) > 0]
                rels = [float(p["_qual"]["median_release_lag_ms"]) / r_speed for p, _, _ in picks if p["_qual"].get("n_rel_obs", 1) > 0]
                if not atks or not rels:
                    failed = True
                    break
                atk_med = round(float(np.median(atks)), 1)
                rel_med = round(float(np.median(rels)), 1)
                if (atk_med > SLOW_ATK_MS) != t_slow or (rel_med <= SHORT_MED_REL_MS) != t_short:
                    failed = True
                    break
                plan[si] = picks

            if failed:
                continue

            # Aggregate balance checks
            cr_n = cr_v = f_n = f_v = tr_n = tr_v = od_n = od_v = n_bfb = n_sfz = tot_rlx = max_rlx = 0
            for si, sp in enumerate(specs):
                picks = plan[si]
                assert picks is not None
                s_semi = int(sp["shift_semis"])
                up, down = varispeed_table[s_semi]
                r_speed = float(down) / float(up)
                is_nat = (s_semi == 0)
                rels = [float(p["_qual"]["median_release_lag_ms"]) / r_speed for p, _, _ in picks if p["_qual"].get("n_rel_obs", 1) > 0]
                is_cr = round(float(np.median(rels)), 1) <= CRISP_REL_MS
                is_f = all(p["_sounding_class"] == "faithful_0" for p, _, _ in picks)
                n_tr = sum(1 for p, _, _ in picks if str(p["_sounding_class"]).startswith("transposed_"))
                n_od = sum(1 for p, _, _ in picks if str(p["_sounding_class"]).startswith("octave_doubled_"))
                if is_nat:
                    cr_n += int(is_cr); f_n += int(is_f); tr_n += n_tr; od_n += n_od
                else:
                    cr_v += int(is_cr); f_v += int(is_f); tr_v += n_tr; od_v += n_od
                for p, rlx, bfb in picks:
                    tot_rlx += rlx
                    max_rlx = max(max_rlx, rlx)
                    n_bfb += int(bfb)
                    n_sfz += int(p["engine"] == "sfz")

            ok_cr = (cr_n + cr_v) >= c80_min_tot and abs(cr_n - cr_v) <= c80_diff_cap
            if split == "blind_v5":
                ok_cr = ok_cr and cr_n >= c80_min_half_blind and cr_v >= c80_min_half_blind
            ok_f = f_n >= faith_min_half and f_v >= faith_min_half and abs(f_n - f_v) <= faith_diff_cap
            ok_tr = abs(tr_n - tr_v) <= tr_diff_cap
            if not (ok_cr and ok_f and ok_tr):
                continue

            summary = {
                "fallback_tier_used": int(tier),
                "crisp80_nat_vs": [cr_n, cr_v],
                "faithful_mix_nat_vs": [f_n, f_v],
                "transposed_trk_nat_vs": [tr_n, tr_v],
                "oct_dbl_trk_nat_vs": [od_n, od_v],
                "n_bass_fallback_tracks": n_bfb,
                "n_sfz_tracks_total": n_sfz,
                "total_relax": tot_rlx,
                "max_relax": max_rlx,
            }
            return [p for p in plan if p is not None], summary, attempt
        return None

    for tier in (0, 1, 2):
        got = _run_tier(tier)
        if got is not None:
            return got[0], got[1], got[2], tier
    raise RuntimeError(f"Could not find feasible G05 {split} plan across tiers 0..2 ({max_attempts} attempts each)!")


def run_selftest() -> None:
    g02_tb = _load_mod("g02_tb_ro", G02_TB_PATH, G02_TB_EXPECTED_SHA)
    g03_tb = _load_mod("g03_tb_ro", G03_TB_PATH, G03_TB_EXPECTED_SHA)
    _load_mod("g04_tb_ro", G04_TB_PATH, G04_TB_EXPECTED_SHA)
    _load_mod("g02_audit_ro", AUDIT_PATH, AUDIT_EXPECTED_SHA)

    # 1. is_hazardous_g05 word-boundary \bmpe\b on sfz
    assert not is_hazardous_g05({"engine": "sfz", "name": "vsco2-ce-brass/TrumpetSus", "id": "sfz__t"}, g02_tb.HAZARDOUS_SUBSTRS, True)
    assert is_hazardous_g05({"engine": "sfz", "name": "Brass MPE Pad", "id": "sfz__m"}, g02_tb.HAZARDOUS_SUBSTRS, True)
    assert is_hazardous_g05({"engine": "surge", "name": "Trumpet Lead", "id": "s__t"}, g02_tb.HAZARDOUS_SUBSTRS, True)  # G02 parity
    assert is_hazardous_g05({"engine": "surge", "name": "Tremolo Strings", "id": "s__tr"}, g02_tb.HAZARDOUS_SUBSTRS, True)

    # 2. Spec matrices
    specs_d = build_g05_specs("dev")
    specs_b = build_g05_specs("blind_v5")
    assert sum(len(s["tracks"]) for s in specs_d) == 36
    assert sum(len(s["tracks"]) for s in specs_b) == 72

    # 3. count_atk_rel_obs catches silent 200 ms default & 999 ms default
    t = np.arange(8 * SR, dtype=np.float64) / SR
    tone = 0.2 * np.sin(2 * math.pi * 220.0 * t)
    st = np.column_stack([tone, tone])
    legato_notes = [{"onset_s": 0.0, "offset_s": 7.9, "pitch_midi": 57}]
    na_o, nr_o = count_atk_rel_obs(st, st, legato_notes, legato_notes, g02_tb.rms_db)
    assert na_o == 2 and nr_o == 0, (na_o, nr_o)
    silent = np.zeros_like(st)
    assert count_atk_rel_obs(silent, silent, legato_notes, legato_notes, g02_tb.rms_db) == (0, 0)

    # 4. Synthetic 1:2 partition & plan search on dev (12) and blind_v5 (24)
    synth_pool: List[Dict[str, Any]] = []
    roles_nb = ["pad_chords", "keys_comp", "melodic_lead", "brass_stabs", "pluck_riff"]
    for i in range(360):
        is_b = (i % 3 == 0)
        role = "bass_groove" if is_b else roles_nb[i % len(roles_nb)]
        eng = "trilian" if is_b else ("keyscape" if i % 5 == 0 else ("sfz" if i % 29 == 0 else "surge"))
        q_idx = (i // 3) % 6
        if q_idx == 0:
            atk, rel = 20.0, 50.0
        elif q_idx == 1:
            atk, rel = 20.0, 150.0
        elif q_idx == 2:
            atk, rel = 20.0, 380.0
        elif q_idx == 3:
            atk, rel = 65.0, 60.0
        elif q_idx == 4:
            atk, rel = 65.0, 160.0
        else:
            atk, rel = 75.0, 400.0
        s_cls = "faithful_0" if (i % 4 != 0) else "transposed_m12"
        p_lo = 38 if is_b else 52
        notes_a = [{"onset_s": 0.2 + k * 0.9, "offset_s": 0.6 + k * 0.9, "pitch_midi": p_lo + (k % 5), "velocity": 90} for k in range(8)]
        notes_b = [{"onset_s": 0.3 + k * 0.9, "offset_s": 0.7 + k * 0.9, "pitch_midi": p_lo + (k % 5), "velocity": 90} for k in range(8)]
        synth_pool.append({
            "id": f"sp_{i:03d}",
            "name": f"Synth {i}",
            "_ename": f"{eng}::synth {i}",
            "engine": eng,
            "role": role,
            "_midi_sha": sha256_str(f"m_{i}"),
            "_phrase_a_sha": sha256_str(f"a_{i}"),
            "_phrase_b_sha": sha256_str(f"b_{i}"),
            "_qual": {"median_attack_lag_ms": atk, "median_release_lag_ms": rel, "n_atk_obs": 6, "n_rel_obs": 6, "root_pc_a": 0},
            "_sounding_class": s_cls,
            "_sounding_shift": 0 if s_cls == "faithful_0" else -12,
            "_med_snd_midi": float(p_lo + 2 + (0 if s_cls == "faithful_0" else -12)),
            "_p_min": p_lo,
            "_p_max": p_lo + 5,
            "_ok_all_s": True,
            "_na": notes_a,
            "_nb": notes_b,
        })
    # Inject unobs-rel (200 ms default) & unobs-atk (999 ms default) decoy patches and assert they never leak
    decoys: List[Dict[str, Any]] = []
    for k in range(20):
        base = dict(synth_pool[k])
        base["id"] = f"decoy_rel0_{k:02d}"
        base["name"] = f"DecoyRel0 {k}"
        base["_ename"] = f"surge::decoyrel0 {k}"
        base["_midi_sha"] = sha256_str(f"dm_{k}")
        base["_phrase_a_sha"] = sha256_str(f"da_{k}")
        base["_phrase_b_sha"] = sha256_str(f"db_{k}")
        base["_qual"] = {"median_attack_lag_ms": 20.0, "median_release_lag_ms": 200.0, "n_atk_obs": 6, "n_rel_obs": 0, "root_pc_a": 0}
        decoys.append(base)
        base_a = dict(base)
        base_a["id"] = f"decoy_atk0_{k:02d}"
        base_a["name"] = f"DecoyAtk0 {k}"
        base_a["_ename"] = f"surge::decoyatk0 {k}"
        base_a["_midi_sha"] = sha256_str(f"dam_{k}")
        base_a["_phrase_a_sha"] = sha256_str(f"daa_{k}")
        base_a["_phrase_b_sha"] = sha256_str(f"dab_{k}")
        base_a["_qual"] = {"median_attack_lag_ms": 999.0, "median_release_lag_ms": 60.0, "n_atk_obs": 0, "n_rel_obs": 6, "root_pc_a": 0}
        decoys.append(base_a)
    b0, b1 = partition_1_to_2(synth_pool)
    assert 115 <= len(b0) <= 125 and len(b0) + len(b1) == 360, (len(b0), len(b1))
    dummy_prev = lambda na, nb, mute, s, ss, rs, d: (na, na)
    dummy_jacc = lambda a, b: 0.10
    plan_d, sd_sum, ad, td = search_orthogonal_plan(b0 + decoys[:10], specs_d, "dev", 20260502, g03_tb.VARISPEED_TABLE, dummy_prev, dummy_jacc, max_attempts=500)
    plan_b, sb_sum, ab, tb = search_orthogonal_plan(b1 + decoys[10:], specs_b, "blind_v5", 999991, g03_tb.VARISPEED_TABLE, dummy_prev, dummy_jacc, max_attempts=500)
    assert td == 0 and tb == 0, (td, tb)
    for sp, picks in list(zip(specs_d, plan_d)) + list(zip(specs_b, plan_b)):
        for p, _, _ in picks:
            assert p["_qual"]["n_atk_obs"] > 0, "n_atk_obs==0 decoy leaked!"
            if sp["target_short_rel"] or sp["target_c80"]:
                assert p["_qual"]["n_rel_obs"] > 0, "n_rel_obs==0 decoy leaked into S/c80!"
    print(f"SELFTEST PASS (b0={len(b0)} b1={len(b1)} dev_att={ad} {sd_sum} blind_att={ab} {sb_sum} decoys_blocked=OK)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Deterministic G05 Tier B full-factorial multi-VST + SFZ builder.")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--split", choices=["dev", "blind_v5"], default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=None, help="20260502 on dev; REQUIRED & distinct on blind_v5.")
    ap.add_argument("--exclude-hashes-json", type=Path, default=DEFAULT_EXCL_PATH)
    ap.add_argument("--expansion-dir", type=Path, default=DEFAULT_EXP_DIR)
    ap.add_argument("--expected-excluded", type=int, default=193)
    ap.add_argument("--max-attempts", type=int, default=5000)
    ap.add_argument("--dry-run-plan", action="store_true", help="Print anonymized pool stats & winning plan summary; write 0 files.")
    ap.add_argument("--verify-physics", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
        return 0
    if args.split is None:
        raise ValueError("--split is required unless --selftest is passed!")
    if args.split == "dev":
        if args.seed is None:
            args.seed = 20260502
        if int(args.seed) <= 0:
            raise ValueError("--seed must be a positive integer!")
    else:
        if args.seed is None or int(args.seed) <= 0 or int(args.seed) in RESERVED_DEV_SEEDS:
            raise ValueError("--split blind_v5 requires an explicit positive private --seed distinct from G02-G05 dev seeds!")
    if not args.dry_run_plan:
        if args.out_dir is None:
            raise ValueError("--out-dir is required unless --dry-run-plan is passed!")
        out_res = args.out_dir.resolve()
        br_res = BRANCH_ROOT.resolve()
        if br_res not in out_res.parents:
            raise ValueError(f"--out-dir must lie strictly inside {br_res}")
        if args.split == "blind_v5" and (br_res / PRIV_NAME) not in out_res.parents:
            raise ValueError("--split blind_v5 --out-dir must lie strictly inside the private custodian directory!")

    t0 = time.perf_counter()
    g02_tb = _load_mod("g02_tb_ro", G02_TB_PATH, G02_TB_EXPECTED_SHA)
    g03_tb = _load_mod("g03_tb_ro", G03_TB_PATH, G03_TB_EXPECTED_SHA)
    _load_mod("g04_tb_ro", G04_TB_PATH, G04_TB_EXPECTED_SHA)
    audit_mod = _load_mod("g02_audit_ro", AUDIT_PATH, AUDIT_EXPECTED_SHA)
    assert sha256_file(g02_tb.BANK_MANIFEST) == BANK_MANIFEST_EXPECTED_SHA, "bank_manifest.json SHA drift!"

    excl = json.loads(args.exclude_hashes_json.read_text(encoding="utf-8"))
    req_keys = {"patch_id_sha256", "engine_name_sha256", "midi_sha256", "audio_sha256"}
    assert isinstance(excl, dict) and req_keys.issubset(excl.keys())
    for rk in sorted(req_keys):
        vals = excl[rk]
        assert isinstance(vals, list) and len(vals) > 0 and all(isinstance(v, str) and _HEX64_RE.match(v) for v in vals)

    bank = json.loads(g02_tb.BANK_MANIFEST.read_text(encoding="utf-8"))
    exp_mp = args.expansion_dir / "expansion_manifest.json"
    if not exp_mp.is_file():
        raise SystemExit(f"Missing expansion_manifest.json in {args.expansion_dir}")
    exp_m = json.loads(exp_mp.read_text(encoding="utf-8"))
    assert not exp_m.get("in_progress", True), "expansion_manifest.json is still marked in_progress!"
    assert not exp_m.get("topup_in_progress", False), "expansion_manifest.json is still marked topup_in_progress!"
    seal_rp = args.expansion_dir / "expansion_seal_receipt.json"
    assert seal_rp.is_file(), "Missing expansion_seal_receipt.json in expansion_dir!"
    seal_r = json.loads(seal_rp.read_text(encoding="utf-8"))
    assert sha256_file(exp_mp) == seal_r.get("expansion_manifest_sha256"), "expansion_manifest.json SHA != expansion_seal_receipt.json!"

    midi_lut = g02_tb.build_midi_lookup()
    b0, b1, pstats = screen_and_partition_g05(
        bank["patches"], exp_m["patches"], midi_lut, g02_tb, g03_tb, audit_mod,
        set(excl["patch_id_sha256"]), set(excl["engine_name_sha256"]),
        set(excl["midi_sha256"]), set(excl["audio_sha256"]),
        expected_excluded=int(args.expected_excluded),
    )
    qualified = b0 if args.split == "dev" else b1
    specs = build_g05_specs(args.split)
    plan, psummary, attempt, tier_used = search_orthogonal_plan(
        qualified, specs, args.split, int(args.seed),
        g03_tb.VARISPEED_TABLE, g03_tb._preview_shifted_notes, g02_tb.onset_jaccard,
        max_attempts=int(args.max_attempts),
    )
    print(json.dumps({
        "split": args.split,
        "pool_stats": pstats,
        "bucket_qual": len(qualified),
        "attempt": attempt,
        "fallback_tier_used": tier_used,
        "plan_summary": psummary,
    }, indent=2, sort_keys=True), flush=True)
    if args.dry_run_plan:
        print(f"[build_g05_tier_b] DRY_RUN_OK wall={round(time.perf_counter()-t0, 2)}s", flush=True)
        return 0

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ir_plate = g02_tb.make_plate_ir_44k(1.3, seed=int(args.seed) + 199)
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

        for ti, (tsp, (p, relax_used, bfb_used)) in enumerate(zip(sp["tracks"], picks)):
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

            sub_a0 = super_c8 = 0
            if s_cls == "octave_doubled_0_m12":
                sub_a0 = sum(1 for rn in tw if int(rn["pitch_midi"]) - 12 < 21)
            elif s_cls == "octave_doubled_0_m24":
                sub_a0 = sum(1 for rn in tw if int(rn["pitch_midi"]) - 24 < 21)
            elif s_cls == "octave_doubled_0_p12":
                super_c8 = sum(1 for rn in tw if int(rn["pitch_midi"]) + 12 > 108)
            elif s_cls == "octave_doubled_0_p24":
                super_c8 = sum(1 for rn in tw if int(rn["pitch_midi"]) + 24 > 108)

            track_metas.append({
                "track_id": int(ti), "patch_id": str(p["id"]), "patch_name": str(p["name"]),
                "engine": str(p["engine"]), "role": str(p["role"]),
                "source_bank": str(p["_source_bank"]),
                "bass_fallback_used": bool(bfb_used),
                "is_true_stereo": bool(p.get("is_true_stereo", False)),
                "pre_b_bleed_flag": bool(p.get("pre_b_bleed_flag", False)),
                "pre_b_rms_db": float(p["pre_b_rms_db"]) if p.get("pre_b_rms_db") is not None else None,
                "pan": float(tsp["pan"]), "target_rms_db": float(tsp["db"]),
                "mute_section": tsp["mute"], "relax_used": int(relax_used),
                "sounding_class": s_cls, "sounding_shift_semis": s_sh,
                "n_sub_a0_doubled_notes": int(sub_a0), "n_super_c8_doubled_notes": int(super_c8),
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

        eff_atks = [float(t["quality"]["median_attack_lag_ms"]) / r_speed for t in track_metas if t["quality"].get("n_atk_obs", 1) > 0]
        eff_rels = [float(t["quality"]["median_release_lag_ms"]) / r_speed for t in track_metas if t["quality"].get("n_rel_obs", 1) > 0]
        n_tm = len(track_metas)
        atk_med = round(float(np.median(eff_atks)), 1)
        rel_med = round(float(np.median(eff_rels)), 1)
        meta = {
            "slug": slug, "arrangement_id": slug[:6], "split": args.split,
            "archetype": int(sp["archetype"]), "is_native_s0": bool(s_semi == 0),
            "is_tight_pan": bool(sp["is_tight_pan"]), "shift_semis": s_semi,
            "varispeed_up_down": [up, down],
            "varispeed_filter": "none" if s_semi == 0 else f"firwin(2*32*{max(up,down)}+1,1/{max(up,down)},kaiser_6.5)",
            "r_speed": round(r_speed, 6), "cents_err": cents_err,
            "bpm": round(112.0 * r_speed, 2), "key": g03_tb.KEY_NAMES_MINOR[s_semi],
            "native_sr": SR, "subtype": "FLOAT", "num_frames": n_out, "duration_s": round(dur_out, 4),
            "n_tracks": n_tm,
            "n_tracks_atk_obs": len(eff_atks),
            "n_tracks_rel_obs": len(eff_rels),
            "n_gt_notes": len(all_notes),
            "n_faithful_tracks": int(sum(1 for t in track_metas if t["sounding_class"] == "faithful_0")),
            "n_sfz_tracks": int(sum(1 for t in track_metas if t["engine"] == "sfz")),
            "bass_fallback_used": any(t["bass_fallback_used"] for t in track_metas),
            "max_relax": max(int(t["relax_used"]) for t in track_metas),
            "n_relaxed": sum(1 for t in track_metas if int(t["relax_used"]) > 0),
            "audio_relpath": f"arrangements/{slug}/mix.wav",
            "audio_sha256": sha256_file(mix_path),
            "dbfs_rms": round(float(g02_tb.rms_db(mix)), 3),
            "dbfs_peak": round(float(20.0 * np.log10(max(float(np.max(np.abs(mix))), 1e-18))), 3),
            "max_pairwise_midi_jaccard": round(max_jw, 4),
            "max_pairwise_sounding_jaccard": round(max_js, 4),
            "splice_8s_jump_ratio": sp_ratio,
            "median_attack_lag_ms": atk_med, "median_release_lag_ms": rel_med,
            "min_track_atk_ms": round(min(eff_atks), 1), "max_track_atk_ms": round(max(eff_atks), 1),
            "min_track_rel_ms": round(min(eff_rels), 1), "max_track_rel_ms": round(max(eff_rels), 1),
            "frac_tracks_slow_atk": round(sum(1 for x in eff_atks if x > SLOW_ATK_MS) / n_tm, 4),
            "frac_tracks_rel_le_80": round(sum(1 for x in eff_rels if x <= CRISP_REL_MS) / n_tm, 4),
            "frac_tracks_slow_atk_of_obs": round(sum(1 for x in eff_atks if x > SLOW_ATK_MS) / len(eff_atks), 4),
            "frac_tracks_rel_le_80_of_obs": round(sum(1 for x in eff_rels if x <= CRISP_REL_MS) / len(eff_rels), 4),
            "is_crisp_attack": bool(atk_med <= SLOW_ATK_MS),
            "is_crisp_release": bool(rel_med <= CRISP_REL_MS),
            "is_short_med_release": bool(rel_med <= SHORT_MED_REL_MS),
            "short_med_release_threshold_ms": SHORT_MED_REL_MS,
            "target_slow_atk": bool(sp["target_slow_atk"]),
            "target_short_rel": bool(sp["target_short_rel"]),
            "fx": {"plate_db": sp["plate_db"], "bus_comp": sp["bus_comp"], "delay": sp["delay"]},
            "tracks": track_metas, "notes": all_notes,
        }
        (adir / "arrangement_meta.json").write_bytes((json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
        arr_records.append(meta)

    man_headers = [{k: v for k, v in a.items() if k != "notes"} for a in arr_records]
    manifest = {
        "schema": "g05_tier_b_manifest_v1", "split": args.split,
        "seed": int(args.seed) if args.split == "dev" else "PRIVATE_SEALED",
        "expansion_manifest_sha256": sha256_file(exp_mp),
        "exclude_hashes_sha256": sha256_file(args.exclude_hashes_json),
        "plan_attempt": int(attempt),
        "fallback_tier_used": int(tier_used),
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
    mpath.write_bytes((json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
    msha = sha256_file(mpath)
    wall = round(time.perf_counter() - t0, 2)
    print(f"[build_g05_tier_b] DONE split={args.split} n={len(arr_records)} gt={manifest['total_gt_notes']} tier={tier_used} wall={wall}s manifest_sha={msha}", flush=True)

    if args.verify_physics:
        checks: Dict[str, Any] = {}
        all_ok = True

        def _chk(name: str, ok: bool, detail: Any) -> None:
            nonlocal all_ok
            checks[name] = {"pass": bool(ok), "detail": detail}
            if not ok:
                all_ok = False

        exp_n = 12 if args.split == "dev" else 24
        _chk("arrangement_count", len(arr_records) == exp_n, len(arr_records))
        id_rx = re.compile(r"^g5d_(0[1-9]|1[0-2])$" if args.split == "dev" else r"^g5b_(0[1-9]|1[0-9]|2[0-4])$")
        bad_ids = [a["arrangement_id"] for a in arr_records if not id_rx.fullmatch(str(a["arrangement_id"]))]
        _chk("arrangement_id_regex", len(bad_ids) == 0 and len({a["arrangement_id"] for a in arr_records}) == exp_n, bad_ids)
        tot_t = sum(a["n_tracks"] for a in arr_records)
        all_t = [t for a in arr_records for t in a["tracks"]]
        u_pid = {t["patch_id"] for t in all_t}
        u_en = {f"{str(t['engine']).lower()}::{str(t['patch_name']).lower().strip()}" for t in all_t}
        u_mid = {t["midi_sha256"] for t in all_t}
        u_aud = {t["phrase_a_sha256"] for t in all_t} | {t["phrase_b_sha256"] for t in all_t}
        _chk("zero_intra_split_4key_reuse", len(u_pid) == tot_t and len(u_en) == tot_t and len(u_mid) == tot_t and len(u_aud) == 2 * tot_t, {"pid": len(u_pid), "en": len(u_en), "mid": len(u_mid), "aud": len(u_aud), "tot_t": tot_t})
        ov_4 = (
            len({sha256_str(x) for x in u_pid} & set(excl["patch_id_sha256"]))
            + len({sha256_str(x) for x in u_en} & set(excl["engine_name_sha256"]))
            + len(u_mid & set(excl["midi_sha256"]))
            + len(u_aud & set(excl["audio_sha256"]))
        )
        _chk("zero_post_render_excl_overlap", ov_4 == 0, ov_4)
        # Zero unobs-attack tracks anywhere & zero unobs-release tracks in S / crisp80 mixes
        unobs_atk = sum(1 for a in arr_records for t in a["tracks"] if t["quality"].get("n_atk_obs", 0) <= 0)
        unobs_rel_s = sum(
            1 for a in arr_records if (a["target_short_rel"] or a["is_short_med_release"] or a["is_crisp_release"])
            for t in a["tracks"] if t["quality"].get("n_rel_obs", 0) <= 0
        )
        _chk("zero_unobs_atk_all", unobs_atk == 0, unobs_atk)
        _chk("zero_unobs_rel_in_short_c80", unobs_rel_s == 0, unobs_rel_s)
        # Exact factorial quadrant match on every mix
        quad_bad = [a["arrangement_id"] for a in arr_records if (not a["is_crisp_attack"]) != a["target_slow_atk"] or a["is_short_med_release"] != a["target_short_rel"]]
        _chk("exact_factorial_quadrant_every_mix", len(quad_bad) == 0, quad_bad)
        if args.split == "blind_v5":
            n_2223 = len({(a["is_native_s0"], not a["is_crisp_attack"], a["is_short_med_release"], a["n_tracks"]) for a in arr_records})
            n_622 = len({(a["archetype"], not a["is_crisp_attack"], a["is_short_med_release"]) for a in arr_records})
            _chk("full_2x2x2x3_24", n_2223 == 24, n_2223)
            _chk("full_6x2x2_24", n_622 == 24, n_622)
        else:
            n_223 = len({(not a["is_crisp_attack"], a["is_short_med_release"], a["n_tracks"]) for a in arr_records})
            _chk("full_2x2x3_12", n_223 == 12, n_223)
            dev_m_ok = all(
                sum(a["is_native_s0"] == nn and a["is_crisp_attack"] for a in arr_records) == 3
                and sum(a["is_native_s0"] == nn and a["is_short_med_release"] for a in arr_records) == 3
                for nn in (True, False)
            )
            dev_a_ok = all(
                sum(a["archetype"] == k for a in arr_records) == 2
                and sum(a["archetype"] == k and a["is_native_s0"] for a in arr_records) == 1
                and sum(a["archetype"] == k and not a["is_crisp_attack"] for a in arr_records) == 1
                for k in range(1, 7)
            )
            _chk("dev_marginals_3333_and_arch_11", dev_m_ok and dev_a_ok, {"marginals_ok": dev_m_ok, "arch_ok": dev_a_ok})
        cr_n = sum(a["is_crisp_release"] and a["is_native_s0"] for a in arr_records)
        cr_v = sum(a["is_crisp_release"] and not a["is_native_s0"] for a in arr_records)
        c80_diff_cap = 1 if tier_used == 0 else 2
        c80_min_tot = 4 if args.split == "blind_v5" else 2
        c80_ok = (cr_n + cr_v) >= c80_min_tot and abs(cr_n - cr_v) <= c80_diff_cap
        if args.split == "blind_v5":
            c80_min_half = 2 if tier_used == 0 else 1
            c80_ok = c80_ok and cr_n >= c80_min_half and cr_v >= c80_min_half
        _chk("crisp80_count", c80_ok, {"nat_vs": [cr_n, cr_v], "tier": tier_used, "diff_cap": c80_diff_cap})
        f_n = sum((a["n_faithful_tracks"] == a["n_tracks"]) and a["is_native_s0"] for a in arr_records)
        f_v = sum((a["n_faithful_tracks"] == a["n_tracks"]) and not a["is_native_s0"] for a in arr_records)
        min_f = 4 if args.split == "blind_v5" else 2
        _chk("faithful_balanced", f_n >= min_f and f_v >= min_f and abs(f_n - f_v) <= 2, [f_n, f_v])
        tr_n = sum(str(t["sounding_class"]).startswith("transposed_") for a in arr_records if a["is_native_s0"] for t in a["tracks"])
        tr_v = sum(str(t["sounding_class"]).startswith("transposed_") for a in arr_records if not a["is_native_s0"] for t in a["tracks"])
        _chk("transposed_balanced", abs(tr_n - tr_v) <= (4 if args.split == "blind_v5" else 2), [tr_n, tr_v])
        tp_n = sum(a["is_tight_pan"] and a["is_native_s0"] for a in arr_records)
        tp_v = sum(a["is_tight_pan"] and not a["is_native_s0"] for a in arr_records)
        _chk("tight_pan_balanced", tp_n == tp_v == (2 if args.split == "blind_v5" else 1), [tp_n, tp_v])
        _chk("jaccard_w_lt_065", max(a["max_pairwise_midi_jaccard"] for a in arr_records) < 0.65, max(a["max_pairwise_midi_jaccard"] for a in arr_records))
        _chk("jaccard_s_lt_065", max(a["max_pairwise_sounding_jaccard"] for a in arr_records) < 0.65, max(a["max_pairwise_sounding_jaccard"] for a in arr_records))
        _chk("zero_splice_click", max(a["splice_8s_jump_ratio"] for a in arr_records) < 2.5, max(a["splice_8s_jump_ratio"] for a in arr_records))
        _chk("cents_lt_003", max(abs(float(a["cents_err"])) for a in arr_records) < 0.03, max(abs(float(a["cents_err"])) for a in arr_records))
        tot_b = bad_sr = nonfin = bad_p = 0
        max_pk = 0.0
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
        _chk("disk_under_cap", tot_mb <= (95.0 if args.split == "dev" else 190.0), tot_mb)
        free_gb = round(shutil.disk_usage(out_dir).free / 1e9, 3)
        _chk("free_gb_ge_10", free_gb >= 10.0, free_gb)
        receipt = {
            "all_pass": all_ok, "split": args.split, "total_mb": tot_mb, "free_gb": free_gb,
            "manifest_sha256": msha, "plan_attempt": int(attempt), "fallback_tier_used": int(tier_used),
            "plan_summary": psummary,
            "sounding_class_counts": manifest["sounding_class_counts"],
            "sounding_class_counts_native_s0": manifest["sounding_class_counts_native_s0"],
            "sounding_class_counts_varispeed": manifest["sounding_class_counts_varispeed"],
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "checks": checks,
        }
        (out_dir / "physics_verify_receipt.json").write_bytes((json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
        print(f"[verify_physics_g05_tb] ALL_PASS={all_ok} total_mb={tot_mb} free_gb={free_gb}", flush=True)
        for k, v in checks.items():
            if not v["pass"]:
                print(f"  FAIL {k}: {v['detail']}", flush=True)
        return 0 if all_ok else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
