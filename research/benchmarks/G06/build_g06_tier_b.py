#!/usr/bin/env python3
"""Deterministic `G06` Tier B Full-Factorial Multi-VST + SFZ Builder (`R71-Branch-G`).

Authority:
  - benchmarks/G06/G06_CONTRACT.md v1.2 §7 (`cd8b638b...`)
  - DIRECTOR_LOG.md Entry 084 (`D-E084-4`)

Governance:
  - Reuses untouched SHA-verified `build_g02_tier_b.py`, `build_g03_tier_b.py`,
    `build_g05_tier_b.py`, and `audit_g02_dev_patch_octaves.py`.
  - Reads `general_separator_bank/` + unused `G05/expansion_bank/` + fresh `G06/expansion_bank_v2/`
    (all read-only!), excluding the `10`-split `G01-G05` `4`-key union (`exclude_hashes_g06.json`),
    and applying mandatory `G06` drum/perc hazard regex `r"drum|\\bperc\\b|kick|snare|hihat|hi-hat"`.
  - `18 dev` (`g6d_01..18`, `54` disjoint tracks) + `36 blind_v6` (`g6b_01..36`, `108` disjoint
    tracks), `3`-regime `{C_S, C_L, Sl_L}` full factorial, `A1..A7` (new `A7` `4trk` bass tight-pan),
    `12`-way `4`-key disjointness (`0` track reuse), `[21, 108]` `ok_all_s` qualification.
  - Logs `matrix_tier` and `search_tier` separately alongside legacy `fallback_tier_used`.
  - DO NOT run live WAV emission/sealing prior to Entry 085 Director authorization (`NO AUTO-SEAL`).
"""
from __future__ import annotations

import argparse
import ast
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
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import firwin, resample_poly

BRANCH_ROOT = Path(__file__).resolve().parents[2]
PRIV_NAME = "custodian_" + "private"
SR = 44100
SLOW_ATK_MS = 40.0
CRISP_REL_MS = 80.0
SHORT_MED_REL_MS = 250.0

G02_TB_PATH = BRANCH_ROOT / "benchmarks" / "G02" / "build_g02_tier_b.py"
G02_TB_SHA = "1dae074504a26d9c5286c8d7959006ba84da93ec84c16642d6d3ddcdfb7a20ee"
G03_TB_PATH = BRANCH_ROOT / "benchmarks" / "G03" / "build_g03_tier_b.py"
G03_TB_SHA = "af5f29ba656c9a6ad9dda86d6d8c49ffbd2732ad1450f2427f98f0bfa28d6ca4"
G05_TB_PATH = BRANCH_ROOT / "benchmarks" / "G05" / "build_g05_tier_b.py"
G05_TB_SHA = "c7ac6d4b829ee2141b8ca5eb04b2828d0628b843163aac066e330c7ec152bd9d"
AUDIT_PATH = BRANCH_ROOT / "custodian_tools" / "audit_g02_dev_patch_octaves.py"
AUDIT_SHA = "e4ffc12b0767977496ae4e0f0081a83ea3b07376e15ec9288feb022429d3215d"
BANK_MANIFEST_SHA = "5914f562483c5e64caac9f7d81ffd1e8c3813cff85d36ce44ddb62aef68e4cf5"

DEFAULT_G05_EXP_DIR = BRANCH_ROOT / PRIV_NAME / "G05" / "expansion_bank"
DEFAULT_G06_EXP_DIR = BRANCH_ROOT / PRIV_NAME / "G06" / "expansion_bank_v2"
DEFAULT_EXCL_PATH = BRANCH_ROOT / PRIV_NAME / "G06" / "exclude_hashes_g06.json"

G06_HAZARD_RE = re.compile(r"drum|\bperc\b|kick|snare|hihat|hi-hat", re.IGNORECASE)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
RESERVED_DEV_SEEDS: Set[int] = {
    20260201, 20260202, 20260301, 20260302,
    20260401, 20260402, 20260501, 20260502,
    20260601, 20260602,
}
SLOW_NONBASS_ROLES = {"pad_chords", "melodic_lead", "brass_stabs", "keys_comp", "pluck_riff"}
ALL_NONBASS_ROLES = SLOW_NONBASS_ROLES | {"high_chime"}


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _load_mod(name: str, p: Path, exp_sha: str) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    got = sha256_file(p)
    assert got == exp_sha, f"SHA drift on {p}: {got} != {exp_sha}"
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def is_hazardous_g06(item: Dict[str, Any], g05_tb: Any, hazardous_substrs: Sequence[str], from_expansion: bool) -> bool:
    if g05_tb.is_hazardous_g05(item, hazardous_substrs, from_expansion=from_expansion):
        return True
    blob = " ".join([
        str(item.get("id", "")),
        str(item.get("name", "")),
        str(item.get("category", "")),
        " ".join(str(t) for t in (item.get("tags") or ())),
    ])
    return bool(G06_HAZARD_RE.search(blob))


def _make_arch_spec(prefix: str, idx: int, arch: int, env: str, s_semi: int, target_c80: bool, prefer_faithful: bool) -> Dict[str, Any]:
    tag = f"{idx:02d}"
    lead_pool = {"melodic_lead", "pluck_riff", "high_chime", "brass_stabs"}
    lead_or_keys = lead_pool | {"keys_comp"}
    keys_pool = {"keys_comp", "pluck_riff"}
    bass_pool = {"bass_groove"}
    pad_pool = {"pad_chords"}
    if arch == 1:
        sp = {"slug": f"{prefix}_{tag}_2trk_bass_keys_dry", "archetype": 1, "plate_db": None, "bus_comp": False, "delay": False, "is_tight_pan": False,
              "tracks": [{"roles": set(bass_pool), "db": -17.5, "pan": -0.15, "mute": None}, {"roles": set(keys_pool | {"brass_stabs"}), "db": -18.0, "pan": +0.45, "mute": None}]}
    elif arch == 2:
        sp = {"slug": f"{prefix}_{tag}_2trk_pad_lead_plate", "archetype": 2, "plate_db": -13.0, "bus_comp": False, "delay": False, "is_tight_pan": False,
              "tracks": [{"roles": set(pad_pool), "db": -19.0, "pan": -0.40, "mute": None}, {"roles": set(lead_or_keys | pad_pool), "db": -17.5, "pan": +0.45, "mute": None}]}
    elif arch == 3:
        sp = {"slug": f"{prefix}_{tag}_3trk_bass_bed_lead", "archetype": 3, "plate_db": -15.0, "bus_comp": False, "delay": False, "is_tight_pan": False,
              "tracks": [{"roles": set(bass_pool), "db": -17.5, "pan": -0.20, "mute": None}, {"roles": set(pad_pool | {"keys_comp"}), "db": -20.0, "pan": -0.55, "mute": None}, {"roles": set(lead_or_keys), "db": -18.5, "pan": +0.65, "mute": "mid_gap"}]}
    elif arch == 4:
        sp = {"slug": f"{prefix}_{tag}_3trk_keys_pad_lead_tightpan", "archetype": 4, "plate_db": -14.0, "bus_comp": True, "delay": True, "is_tight_pan": True,
              "tracks": [{"roles": set(keys_pool), "db": -18.0, "pan": 0.0, "mute": None}, {"roles": set(pad_pool | {"keys_comp"}), "db": -19.5, "pan": -0.10, "mute": None}, {"roles": set(lead_or_keys), "db": -19.0, "pan": +0.10, "mute": None}]}
    elif arch == 5:
        sp = {"slug": f"{prefix}_{tag}_4trk_fullband_plate_comp", "archetype": 5, "plate_db": -14.5, "bus_comp": True, "delay": False, "is_tight_pan": False,
              "tracks": [{"roles": set(bass_pool), "db": -17.5, "pan": 0.0, "mute": None}, {"roles": set(pad_pool), "db": -21.0, "pan": -0.60, "mute": None}, {"roles": set(keys_pool), "db": -19.0, "pan": +0.35, "mute": None}, {"roles": set(lead_or_keys), "db": -19.0, "pan": +0.75, "mute": "mid_gap"}]}
    elif arch == 6:
        sp = {"slug": f"{prefix}_{tag}_4trk_showcase", "archetype": 6, "plate_db": -16.0, "bus_comp": True, "delay": False, "is_tight_pan": False,
              "tracks": [{"roles": set(bass_pool), "db": -17.5, "pan": 0.0, "mute": None}, {"roles": set(keys_pool), "db": -19.0, "pan": -0.60, "mute": None}, {"roles": set(lead_or_keys), "db": -19.5, "pan": +0.50, "mute": "a_first_half"}, {"roles": set(pad_pool | {"melodic_lead"}), "db": -20.5, "pan": +0.75, "mute": None}]}
    elif arch == 7:
        # NEW A7: 4-track bass tight-pan (`[-0.12, -0.04, +0.04, +0.12]`, `G06_CONTRACT.md §7.2`)
        sp = {"slug": f"{prefix}_{tag}_4trk_bass_tightpan", "archetype": 7, "plate_db": -14.5, "bus_comp": True, "delay": False, "is_tight_pan": True,
              "tracks": [{"roles": set(bass_pool), "db": -17.5, "pan": -0.12, "mute": None}, {"roles": set(pad_pool), "db": -21.0, "pan": -0.04, "mute": None}, {"roles": set(keys_pool), "db": -19.0, "pan": +0.04, "mute": None}, {"roles": set(lead_or_keys), "db": -19.0, "pan": +0.12, "mute": None}]}
    else:
        raise ValueError(arch)
    assert env in ("C_S", "C_L", "Sl_L")
    sp["arrangement_id"] = f"{prefix}_{tag}"
    sp["env"] = env
    sp["shift_semis"] = int(s_semi)
    sp["target_slow_atk"] = (env == "Sl_L")
    sp["target_short_rel"] = (env == "C_S")
    sp["target_c80"] = bool(target_c80 and env == "C_S")
    sp["prefer_faithful"] = bool(prefer_faithful)
    sp["has_bass"] = any("bass_groove" in t["roles"] for t in sp["tracks"])
    sp["n_tracks"] = len(sp["tracks"])
    return sp


def build_g06_specs(split: str) -> List[Dict[str, Any]]:
    """Build exact `G06_CONTRACT.md §7.3` (`36` `blind_v6`) or `§7.4` (`18` `dev`) factorial matrix."""
    if split == "blind_v6":
        # Exact `§7.3` table: `18` `nat` (`g6b_01..18`) + `18` `vs` (`g6b_19..36`)
        nat_rows = [
            (1, "C_S", 0), (1, "C_L", 0), (1, "Sl_L", 0),
            (2, "C_S", 0), (2, "C_L", 0), (2, "Sl_L", 0),
            (3, "C_S", 0), (3, "C_L", 0), (3, "Sl_L", 0),
            (4, "C_S", 0), (4, "C_L", 0), (4, "Sl_L", 0),
            (5, "C_S", 0), (5, "C_L", 0), (6, "Sl_L", 0),
            (7, "C_S", 0), (7, "C_L", 0), (7, "Sl_L", 0),
        ]
        vs_rows = [
            (1, "C_S", +1), (1, "C_L", -4), (1, "Sl_L", -2),
            (2, "C_S", +4), (2, "C_L", -1), (2, "Sl_L", +2),
            (3, "C_S", +2), (3, "C_L", +4), (3, "Sl_L", -1),
            (4, "C_S", -4), (4, "C_L", -2), (4, "Sl_L", +1),
            (6, "C_S", -2), (6, "C_L", +1), (5, "Sl_L", -4),
            (7, "C_S", -1), (7, "C_L", +2), (7, "Sl_L", +4),
        ]
        all_rows = nat_rows + vs_rows
        specs = [_make_arch_spec("g6b", i + 1, a, e, s, target_c80=(e == "C_S" and a in (1, 2, 3, 5, 6)), prefer_faithful=(i % 2 == 0)) for i, (a, e, s) in enumerate(all_rows)]
        _assert_g06_matrix(specs, "blind_v6")
        return specs
    if split == "dev":
        # Exact `§7.4` table: `9` `nat` (`g6d_01..09`) + `9` `vs` (`g6d_10..18`)
        nat_rows = [
            (1, "C_S", 0), (2, "C_L", 0), (1, "Sl_L", 0),
            (3, "C_S", 0), (4, "C_L", 0), (3, "Sl_L", 0),
            (7, "C_S", 0), (6, "C_L", 0), (7, "Sl_L", 0),
        ]
        vs_rows = [
            (2, "C_S", -4), (1, "C_L", +2), (2, "Sl_L", -1),
            (4, "C_S", +4), (3, "C_L", -2), (4, "Sl_L", +1),
            (5, "C_S", -1), (7, "C_L", -4), (5, "Sl_L", +2),
        ]
        all_rows = nat_rows + vs_rows
        specs = [_make_arch_spec("g6d", i + 1, a, e, s, target_c80=(e == "C_S"), prefer_faithful=(i % 2 == 0)) for i, (a, e, s) in enumerate(all_rows)]
        _assert_g06_matrix(specs, "dev")
        return specs
    raise ValueError(split)


def _assert_g06_matrix(specs: Sequence[Dict[str, Any]], split: str) -> None:
    if split == "blind_v6":
        assert len(specs) == 36
        assert sum(s["n_tracks"] for s in specs) == 108
        assert sum(s["has_bass"] for s in specs) == 24
        assert sum(s["is_tight_pan"] for s in specs) == 12
        for e in ("C_S", "C_L", "Sl_L"):
            assert sum(s["env"] == e for s in specs) == 12
        for nt in (2, 3, 4):
            assert sum(s["n_tracks"] == nt for s in specs) == 12
        vs = [s for s in specs if s["shift_semis"] != 0]
        assert len(vs) == 18
        exp_set = [-4, -2, -1, 1, 2, 4]
        assert sorted(s["shift_semis"] for s in vs) == sorted(exp_set * 3)
        for nt in (2, 3, 4):
            assert sorted(s["shift_semis"] for s in vs if s["n_tracks"] == nt) == exp_set
        for e in ("C_S", "C_L", "Sl_L"):
            assert sorted(s["shift_semis"] for s in vs if s["env"] == e) == exp_set
        assert sorted(s["shift_semis"] for s in vs if s["is_tight_pan"]) == exp_set
        assert sorted(s["shift_semis"] for s in vs if not s["has_bass"]) == exp_set
    else:
        assert len(specs) == 18
        assert sum(s["n_tracks"] for s in specs) == 54
        assert sum(s["has_bass"] for s in specs) == 12
        assert sum(s["is_tight_pan"] for s in specs) == 6
        assert len({(s["env"], s["shift_semis"] == 0, s["n_tracks"]) for s in specs}) == 18
        for a in (1, 2, 3, 4, 7):
            assert sum(s["archetype"] == a for s in specs) == 3
        assert sum(s["archetype"] == 5 for s in specs) == 2
        assert sum(s["archetype"] == 6 for s in specs) == 1
        assert sorted(s["shift_semis"] for s in specs if s["shift_semis"] != 0) == [-4, -4, -2, -1, -1, 1, 2, 2, 4]


def partition_1_to_2_g06(qualified: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Exact `floor(m/3)*3` `1:2` (`dev:blind_v6`) triple + coarse parent counter partition (`G06::` tag)."""
    groups: Dict[Tuple[str, str, int, int, int], List[Dict[str, Any]]] = collections.defaultdict(list)
    for pq in qualified:
        q = pq["_qual"]
        rel, atk = float(q["median_release_lag_ms"]), float(q["median_attack_lag_ms"])
        rel_ok, atk_ok = bool(q.get("n_rel_obs", 1) > 0), bool(q.get("n_atk_obs", 1) > 0)
        rb = 0 if (rel_ok and rel <= CRISP_REL_MS) else (1 if (rel_ok and rel <= SHORT_MED_REL_MS) else 2)
        ab = 1 if (not atk_ok or atk > SLOW_ATK_MS) else 0
        pq["_rb"] = rb; pq["_ab"] = ab
        groups[(str(pq.get("role", "other")), str(pq["engine"]), int(pq["_ok_all_s"]), rb, ab)].append(pq)
    b0: List[Dict[str, Any]] = []; b1: List[Dict[str, Any]] = []
    pc: Dict[Tuple[int, int, int, int], List[int]] = collections.defaultdict(lambda: [0, 0])
    left: List[Dict[str, Any]] = []

    def _pk(pq: Dict[str, Any]) -> Tuple[int, int, int, int]:
        return (int(pq.get("role") == "bass_groove"), int(pq["_ok_all_s"]), int(pq["_rb"]), int(pq["_ab"]))

    for sk in sorted(groups.keys()):
        grp = sorted(groups[sk], key=lambda p: (sha256_str(f"G06::{p['_ename']}"), p["id"]))
        nf = (len(grp) // 3) * 3
        for j in range(0, nf, 3):
            for idx, is_b0 in ((j, False), (j + 1, False), (j + 2, True)):
                it = grp[idx]; pk = _pk(it)
                (b0 if is_b0 else b1).append(it)
                pc[pk][0 if is_b0 else 1] += 1
        left.extend(grp[nf:])
    for it in sorted(left, key=lambda p: (sha256_str(f"G06::{p['_ename']}"), p["id"])):
        pk = _pk(it); p0, p1 = pc[pk]
        if 2 * p0 < p1 or (2 * p0 == p1 and 2 * len(b0) < len(b1)):
            b0.append(it); pc[pk][0] += 1
        else:
            b1.append(it); pc[pk][1] += 1
    assert not ({p["id"] for p in b0} & {p["id"] for p in b1})
    assert not ({p["_ename"] for p in b0} & {p["_ename"] for p in b1})
    assert not ({p["_midi_sha"] for p in b0} & {p["_midi_sha"] for p in b1})
    assert not (({p["_phrase_a_sha"] for p in b0} | {p["_phrase_b_sha"] for p in b0}) & ({p["_phrase_a_sha"] for p in b1} | {p["_phrase_b_sha"] for p in b1}))
    return b0, b1


def search_orthogonal_plan_g06(
    qualified: List[Dict[str, Any]],
    specs: List[Dict[str, Any]],
    split: str,
    seed: int,
    varispeed_table: Dict[int, Tuple[int, int]],
    preview_fn: Any,
    jaccard_fn: Any,
    max_attempts: int = 5000,
) -> Tuple[List[List[Tuple[Dict[str, Any], int]]], Dict[str, Any], int, int]:
    """Deterministic `G06` plan search across `search_tier in {0, 1}` (`§7.5`)."""
    n_half = len(specs) // 2
    abba = []
    for i in range(n_half):
        abba.extend([i, n_half + i] if i % 2 == 0 else [n_half + i, i])

    def _prio(i: int) -> int:
        s = specs[i]
        return 0 if s["env"] == "Sl_L" else (1 if (s["env"] == "C_S" and s["target_c80"]) else (2 if s["env"] == "C_S" else 3))

    pick_order = sorted(abba, key=lambda i: (_prio(i), abba.index(i)))
    pick_order_mcf = sorted(abba, key=lambda i: (_prio(i), -specs[i]["n_tracks"], abba.index(i)))
    is_blind = (split == "blind_v6")

    for stier in (0, 1):
        vs_gt_cap = 0.12 if stier == 0 else 0.16
        c80_diff_cap = 2 if stier == 0 else 3
        c80_min_tot = 6 if is_blind else 3
        faith_min_half = 6 if is_blind else 2
        faith_diff_cap = 3 if is_blind else 2
        tr_diff_cap = 6 if is_blind else 3
        for attempt in range(max_attempts):
            rng = np.random.default_rng(seed + stier * 1_000_003 + attempt * 97)
            pool = list(qualified); rng.shuffle(pool)
            used: Set[str] = set(); used_en: Set[str] = set(); used_mid: Set[str] = set(); used_aud: Set[str] = set()
            plan: List[Optional[List[Tuple[Dict[str, Any], int]]]] = [None] * len(specs)
            gt_counts = [0] * len(specs)
            failed = False
            for si in (pick_order_mcf if attempt & 1 else pick_order):
                sp = specs[si]
                s_semi = int(sp["shift_semis"])
                up, down = varispeed_table[s_semi]
                r_speed = float(down) / float(up)
                dur_out = float(int(math.ceil(16 * SR * up / down))) / float(SR)
                t_slow, t_short, t_c80, t_faith = sp["target_slow_atk"], sp["target_short_rel"], sp["target_c80"], sp["prefer_faithful"]
                n_trk = sp["n_tracks"]; n_maj = n_trk // 2 + 1
                n_slow_got = n_short_got = n_c80_got = 0
                ex_w: List[List[Dict[str, Any]]] = []; ex_s: List[List[Dict[str, Any]]] = []
                picks: List[Tuple[Dict[str, Any], int]] = []
                root_anchor: Optional[int] = None
                for tsp in sp["tracks"]:
                    wants_bass = ("bass_groove" in tsp["roles"])
                    chosen = None; chosen_rlx = 0
                    for relax in range(7):
                        for p in pool:
                            if p["id"] in used or p["_ename"] in used_en or p["_midi_sha"] in used_mid or p["_phrase_a_sha"] in used_aud or p["_phrase_b_sha"] in used_aud:
                                continue
                            if p["role"] not in tsp["roles"]:
                                if wants_bass or not (relax >= 6 and p["role"] in (SLOW_NONBASS_ROLES if t_slow else ALL_NONBASS_ROLES)):
                                    continue
                            if p["_p_min"] + s_semi < 21 or p["_p_max"] + s_semi > 108:
                                continue
                            if p["_p_min"] + p["_sounding_shift"] + s_semi < 21 or p["_p_max"] + p["_sounding_shift"] + s_semi > 108:
                                continue
                            q = p["_qual"]
                            if q.get("n_atk_obs", 1) <= 0:
                                continue
                            rel_ok = q.get("n_rel_obs", 1) > 0
                            if (t_short or t_c80) and not rel_ok:
                                continue
                            atk_eff = float(q["median_attack_lag_ms"]) / r_speed
                            rel_eff = float(q["median_release_lag_ms"]) / r_speed
                            if relax < 4:
                                n_crisp_got = len(picks) - n_slow_got
                                n_long_got = len(picks) - n_short_got
                                if t_slow and n_slow_got < n_maj and atk_eff <= SLOW_ATK_MS:
                                    continue
                                if (not t_slow) and n_crisp_got < n_maj and atk_eff > SLOW_ATK_MS and relax < 3:
                                    continue
                                if t_c80 and n_c80_got < n_maj and relax < 3 and rel_eff > CRISP_REL_MS:
                                    continue
                                if t_short and n_short_got < n_maj and rel_eff > SHORT_MED_REL_MS:
                                    continue
                                if (not t_short) and n_long_got < n_maj and rel_ok and rel_eff <= SHORT_MED_REL_MS and relax < 3:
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
                            chosen = p; chosen_rlx = relax; break
                        if chosen is not None:
                            break
                    if chosen is None:
                        failed = True; break
                    used.add(chosen["id"]); used_en.add(chosen["_ename"]); used_mid.add(chosen["_midi_sha"])
                    used_aud.update((chosen["_phrase_a_sha"], chosen["_phrase_b_sha"]))
                    cq = chosen["_qual"]
                    if float(cq["median_attack_lag_ms"]) / r_speed > SLOW_ATK_MS: n_slow_got += 1
                    if cq.get("n_rel_obs", 1) > 0 and float(cq["median_release_lag_ms"]) / r_speed <= SHORT_MED_REL_MS: n_short_got += 1
                    if cq.get("n_rel_obs", 1) > 0 and float(cq["median_release_lag_ms"]) / r_speed <= CRISP_REL_MS: n_c80_got += 1
                    if root_anchor is None: root_anchor = cq.get("root_pc_a")
                    cw, cs = preview_fn(chosen["_na"], chosen["_nb"], tsp["mute"], s_semi, chosen["_sounding_shift"], r_speed, dur_out)
                    ex_w.append(cw); ex_s.append(cs); picks.append((chosen, chosen_rlx)); gt_counts[si] += len(cw)
                if failed:
                    break
                atks = [float(p["_qual"]["median_attack_lag_ms"]) / r_speed for p, _ in picks]
                rels = [float(p["_qual"]["median_release_lag_ms"]) / r_speed for p, _ in picks if p["_qual"].get("n_rel_obs", 1) > 0]
                if not atks or not rels:
                    failed = True; break
                if (round(float(np.median(atks)), 1) > SLOW_ATK_MS) != t_slow or (round(float(np.median(rels)), 1) <= SHORT_MED_REL_MS) != t_short:
                    failed = True; break
                plan[si] = picks
            if failed:
                continue
            cr_n = cr_v = f_n = f_v = tr_n = tr_v = sfz_n = sfz_v = gt_vp = gt_vn = tot_rlx = max_rlx = 0
            for si, sp in enumerate(specs):
                picks = plan[si]; assert picks is not None
                s_semi = int(sp["shift_semis"]); up, down = varispeed_table[s_semi]; r_speed = float(down) / float(up)
                rels = [float(p["_qual"]["median_release_lag_ms"]) / r_speed for p, _ in picks if p["_qual"].get("n_rel_obs", 1) > 0]
                is_cr = round(float(np.median(rels)), 1) <= CRISP_REL_MS
                is_f = all(p["_sounding_class"] == "faithful_0" for p, _ in picks)
                n_tr = sum(1 for p, _ in picks if str(p["_sounding_class"]).startswith("transposed_"))
                n_sfz = sum(1 for p, _ in picks if p["engine"] == "sfz")
                if s_semi == 0:
                    cr_n += int(is_cr); f_n += int(is_f); tr_n += n_tr; sfz_n += n_sfz
                else:
                    cr_v += int(is_cr); f_v += int(is_f); tr_v += n_tr; sfz_v += n_sfz
                    if s_semi > 0: gt_vp += gt_counts[si]
                    else: gt_vn += gt_counts[si]
                for _, rlx in picks:
                    tot_rlx += rlx; max_rlx = max(max_rlx, rlx)
            ok_cr = (cr_n + cr_v) >= c80_min_tot and ((abs(cr_n - cr_v) <= c80_diff_cap and cr_n >= 2 and cr_v >= 2) if is_blind else True)
            ok_f = f_n >= faith_min_half and f_v >= faith_min_half and abs(f_n - f_v) <= faith_diff_cap
            ok_tr = abs(tr_n - tr_v) <= tr_diff_cap
            ok_sfz = (abs(sfz_n - sfz_v) <= 1) if is_blind else True
            vs_imb = abs(gt_vp - gt_vn) / max(gt_vp, gt_vn, 1)
            ok_vs = (vs_imb <= vs_gt_cap) if is_blind else True
            if ok_cr and ok_f and ok_tr and ok_sfz and ok_vs:
                return [p for p in plan if p is not None], {
                    "search_tier": stier, "fallback_tier_used": stier,
                    "crisp80_nat_vs": [cr_n, cr_v], "faithful_mix_nat_vs": [f_n, f_v],
                    "transposed_trk_nat_vs": [tr_n, tr_v], "sfz_trk_nat_vs": [sfz_n, sfz_v],
                    "vs_gt_pos_neg": [gt_vp, gt_vn], "vs_gt_imbalance": round(vs_imb, 4),
                    "total_relax": tot_rlx, "max_relax": max_rlx,
                }, attempt, stier
    raise RuntimeError(f"Could not find feasible G06 {split} plan across search_tier 0..1")


def screen_and_partition_g06(
    bank_patches: List[Dict[str, Any]],
    g05_exp_patches: List[Dict[str, Any]],
    g06_exp_patches: List[Dict[str, Any]],
    midi_lut: Dict[str, Path],
    g02_tb: Any, g03_tb: Any, g05_tb: Any, audit_mod: Any,
    excl_pid_h: Set[str], excl_en_h: Set[str], excl_mid_h: Set[str], excl_aud_h: Set[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    raw_items: List[Dict[str, Any]] = []
    seen_pid: Set[str] = set(); seen_en: Set[str] = set(); seen_mid: Set[str] = set(); seen_aud: Set[str] = set()
    g06_engines = set(g02_tb.ALLOWED_ENGINES) | {"sfz"}
    c = collections.Counter()

    def _add(p: Dict[str, Any], src_tag: str, from_exp: bool) -> None:
        eng = str(p.get("engine", "")).strip().lower()
        if (not from_exp and p.get("split") not in ("train", "val")) or eng not in (g06_engines if from_exp else g02_tb.ALLOWED_ENGINES):
            return
        if is_hazardous_g06(p, g05_tb, g02_tb.HAZARDOUS_SUBSTRS, from_expansion=from_exp):
            c[f"{src_tag}_haz"] += 1; return
        mp = Path(str(p["midi"])) if from_exp else g02_tb.resolve_midi(p, midi_lut)
        if mp is None or not mp.is_file():
            return
        pa, pb = Path(str(p["phrase_a"])), Path(str(p["phrase_b"]))
        assert pa.is_file() and pb.is_file()
        pid = str(p["id"]); ename = f"{eng}::{str(p.get('name', '')).lower().strip()}"
        msha = sha256_file(mp); asha_a = sha256_file(pa); asha_b = sha256_file(pb)
        if from_exp:
            assert msha == str(p.get("midi_sha256", "")), f"Expansion MIDI SHA mismatch on {src_tag}:{pid}"
            assert asha_a == str(p.get("flac_sha256_a", "")), f"Expansion phrase_a SHA mismatch on {src_tag}:{pid}"
            assert asha_b == str(p.get("flac_sha256_b", "")), f"Expansion phrase_b SHA mismatch on {src_tag}:{pid}"
        if sha256_str(pid) in excl_pid_h or sha256_str(ename) in excl_en_h or msha in excl_mid_h or asha_a in excl_aud_h or asha_b in excl_aud_h:
            c[f"{src_tag}_excl10"] += 1; return
        if pid in seen_pid or ename in seen_en or msha in seen_mid or asha_a in seen_aud or asha_b in seen_aud:
            c[f"{src_tag}_dedup"] += 1; return
        p2 = dict(p); p2.update({"_resolved_midi": str(mp), "_midi_sha": msha, "_phrase_a_sha": asha_a, "_phrase_b_sha": asha_b, "_ename": ename, "engine": eng, "_source_bank": src_tag})
        raw_items.append(p2); seen_pid.add(pid); seen_en.add(ename); seen_mid.add(msha); seen_aud.update((asha_a, asha_b))
        c[f"{src_tag}_kept"] += 1

    for p in sorted(bank_patches, key=lambda x: str(x.get("id", ""))): _add(p, "general_separator_bank", False)
    for p in sorted(g05_exp_patches, key=lambda x: str(x.get("id", ""))): _add(p, "g05_expansion_bank", True)
    for p in sorted(g06_exp_patches, key=lambda x: str(x.get("id", ""))): _add(p, "g06_expansion_bank_v2", True)
    assert c["g06_expansion_bank_v2_excl10"] == 0, f"Unexpected G01-G05 exclusion overlap inside g06_expansion_bank_v2: {c['g06_expansion_bank_v2_excl10']}"

    qualified: List[Dict[str, Any]] = []
    all_engines = sorted({str(p.get("engine", "")).strip().lower() for p in raw_items})
    eng_alias = {e: f"eng_{i:02d}" for i, e in enumerate(sorted(all_engines, key=lambda s: sha256_str(f"G06_TB_ENG::{s}")))}
    rej_min_hit_re: Dict[str, int] = collections.Counter()
    rej_comb_re: Dict[str, int] = collections.Counter()
    rel0_re: Dict[str, int] = collections.Counter()
    qual_snd_cls: Dict[str, int] = collections.Counter()
    qual_quad_ok: Dict[str, int] = collections.Counter()
    qual_role_ok: Dict[str, int] = collections.Counter()
    for p in raw_items:
        role = str(p.get("role", ""))
        ea = eng_alias.get(str(p.get("engine", "")), "eng_xx")
        na, nb = g02_tb.extract_dual_phrase_notes(Path(p["_resolved_midi"]))
        if len(na) < 4 or len(nb) < 4:
            c["rej_few_notes"] += 1; continue
        wa, wb = g02_tb.load_clip_8s(p["phrase_a"]), g02_tb.load_clip_8s(p["phrase_b"])
        q = dict(g02_tb.measure_stem_quality(wa, wb, na, nb, role))
        n_ao, n_ro = g05_tb.count_atk_rel_obs(wa, wb, na, nb, g02_tb.rms_db)
        q["n_atk_obs"] = int(n_ao); q["n_rel_obs"] = int(n_ro)
        if n_ro == 0:
            rel0_re[f"{role}__{ea}"] += 1
        if min(float(q.get("hit_a", 0.0)), float(q.get("hit_b", 0.0))) < 0.90:
            rej_min_hit_re[f"{role}__{ea}"] += 1
        if float(q.get("comb_snr_db", 0.0)) < 8.0:
            rej_comb_re[f"{role}__{ea}"] += 1
        if (not q["ok"]) or n_ao == 0:
            c["rej_quality_or_atk0"] += 1; continue
        full16 = np.vstack([wa, wb])
        notes16 = list(na) + [{**n, "onset_s": n["onset_s"] + 8.0, "offset_s": n["offset_s"] + 8.0} for n in nb]
        prof = audit_mod.measure_isolated_stem_profile(full16, SR, notes16, audit_mod.DKS, attack_lag_ms=float(q["median_attack_lag_ms"]))
        if int(prof.get("n_notes_used", 0)) < 3 or int(prof.get("n_valid_by_dk", {}).get("0", 0)) < 3:
            c["rej_audit_few"] += 1; continue
        s_cls, s_reason = g03_tb.classify_track_g03(prof, audit_mod)
        if s_cls == "multi_pitch_chord":
            c["rej_multi_pitch_chord"] += 1; continue
        p_min = int(min(int(n["pitch_midi"]) for n in notes16)); p_max = int(max(int(n["pitch_midi"]) for n in notes16))
        s_sh = int(g03_tb.sounding_shift_for_class(s_cls))
        ok_all_s = (p_min - 4 >= 21 and p_max + 4 <= 108 and p_min + s_sh - 4 >= 21 and p_max + s_sh + 4 <= 108)
        qual_snd_cls[s_cls] += 1
        pq = dict(p); pq.update({"_qual": q, "_sounding_class": s_cls, "_sounding_shift": s_sh, "_sounding_reason": s_reason, "_sounding_profile": prof, "_p_min": p_min, "_p_max": p_max, "_ok_all_s": bool(ok_all_s), "_na": na, "_nb": nb})
        qualified.append(pq)

    b0, b1 = partition_1_to_2_g06(qualified)
    for p in qualified:
        if p["_ok_all_s"]:
            qn = ("Sl" if p["_ab"] == 1 else "C") + "_" + ("S" if p["_rb"] in (0, 1) else "L")
            qual_quad_ok[qn] += 1
            qual_role_ok[str(p.get("role", ""))] += 1
    sl_l_ok = sum(1 for p in qualified if p["_ok_all_s"] and p["_ab"] == 1 and p["_rb"] == 2)
    sl_l_b0 = sum(1 for p in b0 if p["_ok_all_s"] and p["_ab"] == 1 and p["_rb"] == 2)
    sl_l_b1 = sum(1 for p in b1 if p["_ok_all_s"] and p["_ab"] == 1 and p["_rb"] == 2)
    stats: Dict[str, Any] = dict(sorted(c.items()))
    stats.update({
        "n_raw_clean": len(raw_items),
        "n_qualified": len(qualified),
        "n_ok_all_s": sum(1 for p in qualified if p["_ok_all_s"]),
        "n_b0": len(b0), "n_b1": len(b1),
        "sl_l_ok_all_s": sl_l_ok, "sl_l_ok_b0": sl_l_b0, "sl_l_ok_b1": sl_l_b1,
        "quad_ok_all_s": dict(sorted(qual_quad_ok.items())),
        "role_ok_all_s": dict(sorted(qual_role_ok.items())),
        "qualified_sounding_class": dict(sorted(qual_snd_cls.items())),
        "n_rel_obs_0_raw_by_role_anon_engine": dict(sorted(rel0_re.items())),
        "n_rel_obs_0_qualified_by_role_anon_engine": dict(sorted(collections.Counter(f"{p.get('role','')}__{eng_alias.get(str(p.get('engine','')),'eng_xx')}" for p in qualified if p["_qual"].get("n_rel_obs", 1) == 0).items())),
        "rej_min_hit_lt_090_by_role_anon_engine": dict(sorted(rej_min_hit_re.items())),
        "rej_comb_snr_lt_8_by_role_anon_engine": dict(sorted(rej_comb_re.items())),
        "qualified_anon_engine_spread_desc": sorted(collections.Counter(p["engine"] for p in qualified).values(), reverse=True),
    })
    return b0, b1, stats


def run_selftest(self_p: Path) -> int:
    assert __debug__
    raw = self_p.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    src = raw.decode("utf-8")
    tree = ast.parse(src)
    top_e = [n.lineno for n in tree.body if isinstance(n, ast.Expr) and not (isinstance(n.value, ast.Constant) and isinstance(n.value.value, str) and n.lineno <= 30)]
    assert not top_e and ("custodian" + "_private") not in src
    sp_b = build_g06_specs("blind_v6"); sp_d = build_g06_specs("dev")
    g05_tb = _load_mod("g05_tb_st6", G05_TB_PATH, G05_TB_SHA)
    assert is_hazardous_g06({"id": "x", "name": "Drums/Perc 3", "engine": "surge"}, g05_tb, (), True)
    assert not is_hazardous_g06({"id": "y", "name": "Warm Pad", "engine": "surge"}, g05_tb, (), True)
    # Synthetic 360-track pool partition & plan search test
    roles = ["bass_groove", "pad_chords", "keys_comp", "pluck_riff", "melodic_lead"]
    envs = [(15.0, 55.0), (15.0, 150.0), (15.0, 420.0), (120.0, 500.0)]
    synth_pool = []
    for i in range(360):
        r = roles[i % len(roles)]
        atk, rel = envs[i % len(envs)]
        if i % 3 == 0: atk, rel = 120.0, 500.0
        synth_pool.append({
            "id": f"p{i}", "_ename": f"surge::p{i}", "_midi_sha": sha256_str(f"m{i}"),
            "_phrase_a_sha": sha256_str(f"a{i}"), "_phrase_b_sha": sha256_str(f"b{i}"),
            "engine": "surge", "role": r, "_ok_all_s": True, "_p_min": 36 if r == "bass_groove" else 48,
            "_p_max": 52 if r == "bass_groove" else 76, "_sounding_class": "faithful_0", "_sounding_shift": 0,
            "_qual": {"median_attack_lag_ms": atk, "median_release_lag_ms": rel, "n_atk_obs": 10, "n_rel_obs": 10, "root_pc_a": i % 12},
            "_na": [{"pitch_midi": 50 + (i + j) % 12, "onset_s": round(0.1 * j + 0.001 * i, 3), "offset_s": round(0.1 * j + 0.25, 3), "velocity": 90} for j in range(10)],
            "_nb": [{"pitch_midi": 52 + (i + j) % 12, "onset_s": round(0.1 * j + 0.002 * i, 3), "offset_s": round(0.1 * j + 0.25, 3), "velocity": 90} for j in range(10)],
        })
    b0, b1 = partition_1_to_2_g06(synth_pool)
    assert len(b0) == 120 and len(b1) == 240
    g03_tb = _load_mod("g03_tb_st6", G03_TB_PATH, G03_TB_SHA)
    g02_tb = _load_mod("g02_tb_st6", G02_TB_PATH, G02_TB_SHA)
    plan_d, sum_d, att_d, st_d = search_orthogonal_plan_g06(b0, sp_d, "dev", 20260602, g03_tb.VARISPEED_TABLE, g03_tb._preview_shifted_notes, g02_tb.onset_jaccard, max_attempts=200)
    assert len(plan_d) == 18 and sum(len(x) for x in plan_d) == 54
    plan_b, sum_b, att_b, st_b = search_orthogonal_plan_g06(b1, sp_b, "blind_v6", 99990602, g03_tb.VARISPEED_TABLE, g03_tb._preview_shifted_notes, g02_tb.onset_jaccard, max_attempts=200)
    assert len(plan_b) == 36 and sum(len(x) for x in plan_b) == 108
    print(f"[build_g06_tier_b selftest] PASS (36-mix & 18-mix matrices verified, A7 tight-pan, 1:2 partition 120/240, synth plan dev ok att={att_d} st={st_d}, blind ok att={att_b} st={st_b})")
    return 0


def main() -> int:
    assert __debug__
    self_p = Path(__file__).resolve()
    ap = argparse.ArgumentParser(description="Deterministic G06 Tier B 3-regime full-factorial builder.")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--split", choices=["dev", "blind_v6"], default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--exclude-hashes-json", type=Path, default=DEFAULT_EXCL_PATH)
    ap.add_argument("--g05-expansion-dir", type=Path, default=DEFAULT_G05_EXP_DIR)
    ap.add_argument("--g06-expansion-dir", type=Path, default=DEFAULT_G06_EXP_DIR)
    ap.add_argument("--max-attempts", type=int, default=5000)
    ap.add_argument("--dry-run-plan", action="store_true", help="Print anonymized pool & plan summary; write 0 files.")
    ap.add_argument("--verify-physics", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return run_selftest(self_p)
    if args.split is None:
        raise ValueError("--split required unless --selftest")
    if args.split == "dev":
        args.seed = 20260602 if args.seed is None else int(args.seed)
    else:
        if args.seed is None or int(args.seed) <= 0 or int(args.seed) in RESERVED_DEV_SEEDS:
            raise ValueError("blind_v6 requires an explicit positive private --seed distinct from dev seeds!")
    if not args.dry_run_plan:
        assert args.out_dir is not None and BRANCH_ROOT.resolve() in args.out_dir.resolve().parents
        out_res = args.out_dir.resolve()
        priv_res = (BRANCH_ROOT / PRIV_NAME).resolve()
        priv_g06 = (priv_res / "G06").resolve()
        exp_v2 = (priv_g06 / "expansion_bank_v2").resolve()
        frozen_g = [(BRANCH_ROOT / "benchmarks" / f"G0{i}").resolve() for i in range(1, 6)]
        if args.split == "blind_v6":
            assert priv_g06 in out_res.parents, "--split blind_v6 --out-dir must lie strictly inside the private G06 directory!"
            assert out_res != exp_v2 and exp_v2 not in out_res.parents, "Refusing --out-dir inside expansion_bank_v2!"
        else:
            assert out_res != priv_res and priv_res not in out_res.parents, "Refusing --split dev --out-dir inside private directory!"
            for fg in frozen_g:
                assert out_res != fg and fg not in out_res.parents, f"Refusing --out-dir inside frozen benchmarks/{fg.name}!"

    g02_tb = _load_mod("g02_tb_r6", G02_TB_PATH, G02_TB_SHA)
    g03_tb = _load_mod("g03_tb_r6", G03_TB_PATH, G03_TB_SHA)
    g05_tb = _load_mod("g05_tb_r6", G05_TB_PATH, G05_TB_SHA)
    audit_mod = _load_mod("g02_aud_r6", AUDIT_PATH, AUDIT_SHA)
    assert sha256_file(g02_tb.BANK_MANIFEST) == BANK_MANIFEST_SHA
    excl = json.loads(args.exclude_hashes_json.read_text(encoding="utf-8"))
    req_keys = ("patch_id_sha256", "engine_name_sha256", "midi_sha256", "audio_sha256")
    assert isinstance(excl, dict) and all(rk in excl and isinstance(excl[rk], list) and len(excl[rk]) > 0 for rk in req_keys)
    for rk in req_keys:
        assert all(isinstance(v, str) and _HEX64_RE.match(v) for v in excl[rk]), f"Non-64-hex in excl[{rk}]"
    excl_sha = sha256_file(args.exclude_hashes_json)
    bank = json.loads(g02_tb.BANK_MANIFEST.read_text(encoding="utf-8"))
    g05_exp_mp = args.g05_expansion_dir / "expansion_manifest.json"
    g05_exp_m = json.loads(g05_exp_mp.read_text(encoding="utf-8"))
    assert not g05_exp_m.get("in_progress", True) and not g05_exp_m.get("topup_in_progress", False), "G05 expansion_manifest in_progress!"
    g05_seal_rp = args.g05_expansion_dir / "expansion_seal_receipt.json"
    assert g05_seal_rp.is_file() and sha256_file(g05_exp_mp) == json.loads(g05_seal_rp.read_text(encoding="utf-8")).get("expansion_manifest_sha256"), "G05 expansion_manifest SHA != seal receipt!"
    g06_exp_mp = args.g06_expansion_dir / "expansion_manifest.json"
    g06_exp_present = g06_exp_mp.is_file()
    g06_exp_m = json.loads(g06_exp_mp.read_text(encoding="utf-8")) if g06_exp_present else {"patches": []}
    if g06_exp_present:
        assert not g06_exp_m.get("in_progress", True) and not g06_exp_m.get("topup_in_progress", False), "G06 expansion_manifest still in_progress!"
        g06_seal_rp = args.g06_expansion_dir / "expansion_seal_receipt.json"
        assert g06_seal_rp.is_file() and sha256_file(g06_exp_mp) == json.loads(g06_seal_rp.read_text(encoding="utf-8")).get("expansion_manifest_sha256"), "G06 expansion_manifest SHA != seal receipt!"

    b0, b1, pstats = screen_and_partition_g06(
        bank["patches"], g05_exp_m.get("patches", []), g06_exp_m.get("patches", []),
        g02_tb.build_midi_lookup(), g02_tb, g03_tb, g05_tb, audit_mod,
        set(excl["patch_id_sha256"]), set(excl["engine_name_sha256"]), set(excl["midi_sha256"]), set(excl["audio_sha256"]),
    )
    sl_l = int(pstats["sl_l_ok_all_s"])
    if sl_l < 28:
        payload_pre = {
            "split": args.split, "g06_expansion_present": g06_exp_present,
            "feasible": False, "matrix_tier": -1, "search_tier": -1,
            "reason": f"Sl_L ok_all_s={sl_l} < 28 ({'pre-expansion dry-run' if not g06_exp_present else 'HALT: escalate to Director gate'})",
            "pool_stats": pstats, "exclude_hashes_sha256": excl_sha,
        }
        print(json.dumps(payload_pre, indent=2, sort_keys=True))
        if args.dry_run_plan and not g06_exp_present:
            print("[build_g06_tier_b] PRE_EXPANSION_DRY_RUN_OK (0 writes)")
            return 0
        raise SystemExit(f"HALT: Sl_L ok_all_s={sl_l} < 28; escalate to Director gate (`G06_CONTRACT.md §7.5`)!")
    sl_b0 = int(pstats["sl_l_ok_b0"]); sl_b1 = int(pstats["sl_l_ok_b1"])
    matrix_tier = 0 if (sl_l >= 46 and sl_b0 >= 14 and sl_b1 >= 28) else (1 if sl_l >= 40 else 2)
    if matrix_tier > 0 and not args.dry_run_plan:
        raise SystemExit(f"HALT: matrix_tier={matrix_tier} (Sl_L={sl_l}, b0={sl_b0}, b1={sl_b1}) requires explicit pre-seal fractional-factorial matrix amendment (`§7.5`)!")

    qualified = b0 if args.split == "dev" else b1
    specs = build_g06_specs(args.split)
    if matrix_tier == 0:
        plan, psummary, attempt, stier = search_orthogonal_plan_g06(qualified, specs, args.split, int(args.seed), g03_tb.VARISPEED_TABLE, g03_tb._preview_shifted_notes, g02_tb.onset_jaccard, max_attempts=int(args.max_attempts))
    else:
        plan, psummary, attempt, stier = [], {"note": f"matrix_tier={matrix_tier} pending amendment"}, -1, -1

    print(json.dumps({
        "split": args.split, "g06_expansion_present": g06_exp_present, "feasible": (matrix_tier == 0),
        "matrix_tier": matrix_tier, "search_tier": stier, "pool_stats": pstats,
        "exclude_hashes_sha256": excl_sha, "attempt": attempt, "plan_summary": psummary,
    }, indent=2, sort_keys=True))
    if args.dry_run_plan:
        print("[build_g06_tier_b] DRY_RUN_OK")
        return 0

    t0 = time.perf_counter()
    out_dir = args.out_dir; assert out_dir is not None
    out_dir.mkdir(parents=True, exist_ok=True)
    ir_plate = g02_tb.make_plate_ir_44k(1.3, seed=int(args.seed) + 199)
    fir_cache: Dict[int, np.ndarray] = {}

    def _fir(up: int, down: int) -> np.ndarray:
        mx = max(up, down)
        if mx not in fir_cache:
            fir_cache[mx] = firwin(2 * 32 * mx + 1, 1.0 / float(mx), window=("kaiser", 6.5))
        return fir_cache[mx]

    arr_records: List[Dict[str, Any]] = []
    used_ids: Set[str] = set()
    snd_cls_counts: Dict[str, int] = collections.Counter()
    snd_cls_nat: Dict[str, int] = collections.Counter()
    snd_cls_vs: Dict[str, int] = collections.Counter()
    total_sub_a0 = total_super_c8 = 0
    for sp, picks in zip(specs, plan):
        slug = sp["slug"]; s_semi = int(sp["shift_semis"]); up, down = g03_tb.VARISPEED_TABLE[s_semi]; r_speed = float(down) / float(up)
        cents_err = round(1200.0 * math.log2(r_speed / (2.0 ** (s_semi / 12.0))), 4)
        n_out = int(math.ceil(16 * SR * up / down)); dur_out = float(n_out) / float(SR)
        adir = out_dir / "arrangements" / slug; adir.mkdir(parents=True, exist_ok=True)
        mix = np.zeros((n_out, 2), dtype=np.float64); all_notes: List[Dict[str, Any]] = []; track_metas: List[Dict[str, Any]] = []
        t_lists_w: List[List[Dict[str, Any]]] = []; t_lists_s: List[List[Dict[str, Any]]] = []
        mix_sub_a0 = mix_super_c8 = 0
        for ti, (tsp, (p, rlx)) in enumerate(zip(sp["tracks"], picks)):
            assert p["id"] not in used_ids, "Duplicate patch in plan!"
            used_ids.add(p["id"])
            stem16, t_notes = g02_tb.splice_16s_stem(g02_tb.load_clip_8s(p["phrase_a"]), g02_tb.load_clip_8s(p["phrase_b"]), p["_na"], p["_nb"], tsp["db"], tsp["pan"], mute_section=tsp["mute"])
            stem_rs = resample_poly(stem16, up, down, axis=0, window=_fir(up, down)) if s_semi != 0 else stem16[:n_out]
            stem_rs = np.pad(stem_rs, ((0, n_out - len(stem_rs)), (0, 0))) if len(stem_rs) < n_out else stem_rs[:n_out]
            if sp["delay"] and ti == len(sp["tracks"]) - 1:
                stem_rs = g02_tb.apply_delay_44k(stem_rs, delay_ms=0.75 * 60000.0 / (112.0 * r_speed), wet_db=-11.0, fb=0.25)
            mix += stem_rs
            s_cls = str(p["_sounding_class"]); s_sh = int(p["_sounding_shift"])
            snd_cls_counts[s_cls] += 1
            (snd_cls_nat if s_semi == 0 else snd_cls_vs)[s_cls] += 1
            tw: List[Dict[str, Any]] = []; ts: List[Dict[str, Any]] = []
            for n in t_notes:
                kp = int(n["pitch_midi"]) + s_semi; onp = round(float(n["onset_s"]) / r_speed, 4); offp = round(min(dur_out, float(n["offset_s"]) / r_speed), 4)
                if offp <= onp + 0.005: continue
                ksnd = kp + s_sh; assert 21 <= kp <= 108 and 21 <= ksnd <= 108
                rn = {"note_id": -1, "pitch_midi": kp, "sounding_pitch_midi": ksnd, "sounding_class": s_cls, "onset_s": onp, "offset_s": offp, "velocity": int(n["velocity"]), "track_id": ti, "inst_id": p["engine"]}
                all_notes.append(rn); tw.append(rn); ts.append({"pitch_midi": ksnd, "onset_s": onp})
            assert len(tw) > 0
            t_lists_w.append(tw); t_lists_s.append(ts)
            sub_a0 = super_c8 = 0
            if s_cls == "octave_doubled_0_m12": sub_a0 = sum(1 for rn in tw if int(rn["pitch_midi"]) - 12 < 21)
            elif s_cls == "octave_doubled_0_m24": sub_a0 = sum(1 for rn in tw if int(rn["pitch_midi"]) - 24 < 21)
            elif s_cls == "octave_doubled_0_p12": super_c8 = sum(1 for rn in tw if int(rn["pitch_midi"]) + 12 > 108)
            elif s_cls == "octave_doubled_0_p24": super_c8 = sum(1 for rn in tw if int(rn["pitch_midi"]) + 24 > 108)
            mix_sub_a0 += sub_a0; mix_super_c8 += super_c8
            track_metas.append({
                "track_id": ti, "patch_id": str(p["id"]), "patch_name": str(p["name"]), "engine": str(p["engine"]),
                "role": str(p["role"]), "source_bank": str(p["_source_bank"]),
                "is_true_stereo": bool(p.get("is_true_stereo", False)),
                "pre_b_bleed_flag": bool(p.get("pre_b_bleed_flag", False)),
                "pre_b_rms_db": float(p["pre_b_rms_db"]) if p.get("pre_b_rms_db") is not None else None,
                "pan": float(tsp["pan"]), "target_rms_db": float(tsp["db"]), "mute_section": tsp["mute"],
                "relax_used": int(rlx), "sounding_class": s_cls, "sounding_shift_semis": s_sh,
                "n_sub_a0_doubled_notes": int(sub_a0), "n_super_c8_doubled_notes": int(super_c8),
                "sounding_reason": str(p["_sounding_reason"]), "sounding_profile": p["_sounding_profile"],
                "midi_sha256": p["_midi_sha"], "phrase_a_sha256": p["_phrase_a_sha"], "phrase_b_sha256": p["_phrase_b_sha"],
                "n_notes": len(tw), "quality": p["_qual"],
            })
        total_sub_a0 += mix_sub_a0; total_super_c8 += mix_super_c8
        if sp["plate_db"] is not None: mix = mix + g02_tb.apply_plate_send(mix, ir_plate, sp["plate_db"])
        if sp["bus_comp"]: mix = g02_tb.apply_bus_comp_44k(mix, thresh_db=-15.5, ratio=4.0, makeup_db=1.2)
        pk = float(np.max(np.abs(mix)))
        pk_scale = (0.89 / pk) if pk > 0.89 else 1.0
        if pk_scale < 1.0: mix *= pk_scale
        max_jw = max_js = 0.0
        for i in range(len(t_lists_w)):
            for j in range(i + 1, len(t_lists_w)):
                max_jw = max(max_jw, g02_tb.onset_jaccard(t_lists_w[i], t_lists_w[j]))
                max_js = max(max_js, g02_tb.onset_jaccard(t_lists_s[i], t_lists_s[j]))
        s8 = min(n_out - 2, max(1, int(round(8.0 * SR / r_speed))))
        jump_8s = float(np.max(np.abs(mix[s8] - mix[s8 - 1])))
        loc_rms = max(float(np.sqrt(np.mean(mix[max(0, s8 - 4410) : min(n_out, s8 + 4410)] ** 2))), 1e-9)
        sp_ratio = round(jump_8s / loc_rms, 3)
        mp_w = adir / "mix.wav"; sf.write(str(mp_w), mix.astype(np.float32), SR, subtype="FLOAT")
        all_notes.sort(key=lambda r: (r["onset_s"], r["pitch_midi"], r["track_id"]))
        for nid, rn in enumerate(all_notes): rn["note_id"] = nid
        # Median positive inter-onset interval across unique onsets (`G06_CONTRACT.md:L261`)
        uniq_on = sorted({float(rn["onset_s"]) for rn in all_notes})
        iois = [round((uniq_on[i + 1] - uniq_on[i]) * 1000.0, 3) for i in range(len(uniq_on) - 1) if uniq_on[i + 1] > uniq_on[i]]
        med_ioi_ms = round(float(np.median(iois)), 2) if iois else None
        eff_atks = [float(t["quality"]["median_attack_lag_ms"]) / r_speed for t in track_metas if t["quality"].get("n_atk_obs", 1) > 0]
        eff_rels = [float(t["quality"]["median_release_lag_ms"]) / r_speed for t in track_metas if t["quality"].get("n_rel_obs", 1) > 0]
        n_tm = len(track_metas)
        atk_med = round(float(np.median(eff_atks)), 1)
        rel_med = round(float(np.median(eff_rels)), 1)
        n_faith = int(sum(1 for t in track_metas if t["sounding_class"] == "faithful_0"))
        meta = {
            "slug": slug, "arrangement_id": sp["arrangement_id"], "split": args.split,
            "archetype": int(sp["archetype"]), "env": sp["env"], "is_native_s0": bool(s_semi == 0),
            "is_tight_pan": bool(sp["is_tight_pan"]), "has_bass": bool(sp["has_bass"]),
            "shift_semis": s_semi, "varispeed_up_down": [up, down],
            "varispeed_filter": "none" if s_semi == 0 else f"firwin(2*32*{max(up,down)}+1,1/{max(up,down)},kaiser_6.5)",
            "r_speed": round(r_speed, 6), "cents_err": cents_err,
            "bpm": round(112.0 * r_speed, 2), "key": g03_tb.KEY_NAMES_MINOR[s_semi],
            "native_sr": SR, "subtype": "FLOAT", "num_frames": n_out, "duration_s": round(dur_out, 4),
            "peak_scale_applied": round(pk_scale, 8),
            "n_tracks": n_tm, "n_tracks_atk_obs": len(eff_atks), "n_tracks_rel_obs": len(eff_rels),
            "n_gt_notes": len(all_notes), "n_faithful_tracks": n_faith, "is_faithful_mix": bool(n_faith == n_tm),
            "n_sfz_tracks": int(sum(1 for t in track_metas if t["engine"] == "sfz")),
            "n_sub_a0_doubled_notes": int(mix_sub_a0), "n_super_c8_doubled_notes": int(mix_super_c8),
            "max_relax": max(int(t["relax_used"]) for t in track_metas),
            "n_relaxed": sum(1 for t in track_metas if int(t["relax_used"]) > 0),
            "audio_relpath": f"arrangements/{slug}/mix.wav", "audio_sha256": sha256_file(mp_w),
            "dbfs_rms": round(float(g02_tb.rms_db(mix)), 3),
            "dbfs_peak": round(float(20.0 * np.log10(max(float(np.max(np.abs(mix))), 1e-18))), 3),
            "max_pairwise_midi_jaccard": round(max_jw, 4), "max_pairwise_sounding_jaccard": round(max_js, 4),
            "splice_8s_jump_ratio": sp_ratio, "median_ioi_ms": med_ioi_ms,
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
            "target_slow_atk": bool(sp["target_slow_atk"]), "target_short_rel": bool(sp["target_short_rel"]),
            "fx": {"plate_db": sp["plate_db"], "bus_comp": sp["bus_comp"], "delay": sp["delay"]},
            "tracks": track_metas, "notes": all_notes,
        }
        (adir / "arrangement_meta.json").write_bytes((json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
        arr_records.append(meta)

    manifest = {
        "schema": "g06_tier_b_manifest_v1", "split": args.split,
        "seed": int(args.seed) if args.split == "dev" else "PRIVATE_SEALED",
        "g05_expansion_manifest_sha256": sha256_file(g05_exp_mp),
        "g06_expansion_manifest_sha256": sha256_file(g06_exp_mp) if g06_exp_present else None,
        "exclude_hashes_sha256": excl_sha,
        "matrix_tier": matrix_tier, "search_tier": stier, "fallback_tier_used": stier,
        "plan_attempt": attempt, "plan_summary": psummary,
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_arrangements": len(arr_records), "total_gt_notes": sum(a["n_gt_notes"] for a in arr_records),
        "total_sub_a0_doubled_notes": int(total_sub_a0), "total_super_c8_doubled_notes": int(total_super_c8),
        "sounding_class_counts": dict(sorted(snd_cls_counts.items())),
        "sounding_class_counts_native_s0": dict(sorted(snd_cls_nat.items())),
        "sounding_class_counts_varispeed": dict(sorted(snd_cls_vs.items())),
        "pool_stats": pstats,
        "arrangements": [{k: v for k, v in a.items() if k != "notes"} for a in arr_records],
    }
    mpath = out_dir / "manifest.json"
    mpath.write_bytes((json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
    msha = sha256_file(mpath)
    wall = round(time.perf_counter() - t0, 2)
    print(f"[build_g06_tier_b] DONE split={args.split} n={len(arr_records)} gt={manifest['total_gt_notes']} matrix_tier={matrix_tier} search_tier={stier} wall={wall}s manifest_sha={msha}")

    if args.verify_physics:
        checks: Dict[str, Any] = {}
        all_ok = True

        def _chk(name: str, ok: bool, detail: Any) -> None:
            nonlocal all_ok
            checks[name] = {"pass": bool(ok), "detail": detail}
            if not ok:
                all_ok = False

        is_blind = (args.split == "blind_v6")
        exp_n = 36 if is_blind else 18
        _chk("arrangement_count", len(arr_records) == exp_n, len(arr_records))
        id_rx = re.compile(r"^g6b_(0[1-9]|[12][0-9]|3[0-6])$" if is_blind else r"^g6d_(0[1-9]|1[0-8])$")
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
        unobs_atk = sum(1 for a in arr_records for t in a["tracks"] if t["quality"].get("n_atk_obs", 0) <= 0)
        unobs_rel_s = sum(1 for a in arr_records if (a["target_short_rel"] or a["is_short_med_release"] or a["is_crisp_release"]) for t in a["tracks"] if t["quality"].get("n_rel_obs", 0) <= 0)
        _chk("zero_unobs_atk_all", unobs_atk == 0, unobs_atk)
        _chk("zero_unobs_rel_in_short_c80", unobs_rel_s == 0, unobs_rel_s)
        env_bad = [a["arrangement_id"] for a in arr_records if (not a["is_crisp_attack"]) != a["target_slow_atk"] or a["is_short_med_release"] != a["target_short_rel"]]
        _chk("exact_env_regime_every_mix", len(env_bad) == 0, env_bad)
        cr_n = sum(a["is_crisp_release"] and a["is_native_s0"] for a in arr_records)
        cr_v = sum(a["is_crisp_release"] and not a["is_native_s0"] for a in arr_records)
        c80_diff_cap = 2 if stier == 0 else 3
        c80_ok = (cr_n + cr_v) >= (6 if is_blind else 3) and ((abs(cr_n - cr_v) <= c80_diff_cap and cr_n >= 2 and cr_v >= 2) if is_blind else True)
        _chk("crisp80_count", c80_ok, {"nat_vs": [cr_n, cr_v], "search_tier": stier})
        f_n = sum(a["is_faithful_mix"] and a["is_native_s0"] for a in arr_records)
        f_v = sum(a["is_faithful_mix"] and not a["is_native_s0"] for a in arr_records)
        _chk("faithful_balanced", f_n >= (6 if is_blind else 2) and f_v >= (6 if is_blind else 2) and abs(f_n - f_v) <= (3 if is_blind else 2), [f_n, f_v])
        tr_n = sum(str(t["sounding_class"]).startswith("transposed_") for a in arr_records if a["is_native_s0"] for t in a["tracks"])
        tr_v = sum(str(t["sounding_class"]).startswith("transposed_") for a in arr_records if not a["is_native_s0"] for t in a["tracks"])
        _chk("transposed_balanced", abs(tr_n - tr_v) <= (6 if is_blind else 3), [tr_n, tr_v])
        sfz_n = sum(a["n_sfz_tracks"] for a in arr_records if a["is_native_s0"])
        sfz_v = sum(a["n_sfz_tracks"] for a in arr_records if not a["is_native_s0"])
        _chk("sfz_balanced", (abs(sfz_n - sfz_v) <= 1) if is_blind else True, [sfz_n, sfz_v])
        gt_vp = sum(a["n_gt_notes"] for a in arr_records if a["shift_semis"] > 0)
        gt_vn = sum(a["n_gt_notes"] for a in arr_records if a["shift_semis"] < 0)
        vs_imb = abs(gt_vp - gt_vn) / max(gt_vp, gt_vn, 1)
        _chk("vs_gt_balanced", (vs_imb <= (0.12 if stier == 0 else 0.16)) if is_blind else True, {"pos_neg": [gt_vp, gt_vn], "imb": round(vs_imb, 4)})
        tp_n = sum(a["is_tight_pan"] and a["is_native_s0"] for a in arr_records)
        tp_v = sum(a["is_tight_pan"] and not a["is_native_s0"] for a in arr_records)
        _chk("tight_pan_balanced", tp_n == tp_v == (6 if is_blind else 3), [tp_n, tp_v])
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
        cap_mb = 280.0 if is_blind else 140.0
        _chk("disk_under_cap", tot_mb <= cap_mb, tot_mb)
        free_gb = round(shutil.disk_usage(out_dir).free / 1e9, 3)
        _chk("free_gb_ge_10", free_gb >= 10.0, free_gb)
        receipt = {
            "all_pass": all_ok, "split": args.split, "total_mb": tot_mb, "free_gb": free_gb,
            "manifest_sha256": msha, "plan_attempt": int(attempt),
            "matrix_tier": int(matrix_tier), "search_tier": int(stier), "fallback_tier_used": int(stier),
            "plan_summary": psummary,
            "total_sub_a0_doubled_notes": int(total_sub_a0), "total_super_c8_doubled_notes": int(total_super_c8),
            "sounding_class_counts": manifest["sounding_class_counts"],
            "sounding_class_counts_native_s0": manifest["sounding_class_counts_native_s0"],
            "sounding_class_counts_varispeed": manifest["sounding_class_counts_varispeed"],
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "checks": checks,
        }
        (out_dir / "physics_verify_receipt.json").write_bytes((json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
        print(f"[verify_physics_g06_tb] ALL_PASS={all_ok} total_mb={tot_mb} free_gb={free_gb}")
        for k, v in checks.items():
            if not v["pass"]:
                print(f"  FAIL {k}: {v['detail']}")
        return 0 if all_ok else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
