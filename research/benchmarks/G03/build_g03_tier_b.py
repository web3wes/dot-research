#!/usr/bin/env python3
"""Deterministic `G03` Tier B Real Multi-VST Arrangement Builder (`R71-Branch-G`, Custodian-Executed).

STRICT GOVERNANCE (`G03_CONTRACT.md §4`, `#387` Disjoint Pool):
- Reuses untouched `build_g02_tier_b.py` (`1dae0745...`) and `custodian_tools/audit_g02_dev_patch_octaves.py`
  for stem quality screening, mixing FX, and isolated-stem `|L|^2+|R|^2` sounding-pitch classification.
- Accepts `--exclude-hashes-json` containing SHA-256 digests of excluded `patch_id`, normalized
  `engine::name`, `midi_sha256`, and `audio_sha256` from ALL 4 prior benchmarks (`G01 dev`, `G01 blind`,
  `G02 dev`, `G02 blind_v2`) — ZERO hardcoded private directory paths or plaintext Bucket-1 strings!
- Uses remaining `254` unused MIDI-backed, non-hazardous patches (`train + val`, `5` engines),
  deterministically `50/50` `(engine, role)`-stratified via `sha256("G03::<engine>::<name>")`:
    * Bucket 0 -> `dev` (`12` mixes: `g3d_01..06` native `s=0`, `g3d_07..12` varispeed `s in {-4,-2,+2,+3,-3,+4}`)
    * Bucket 1 -> `blind_v3` (`16` mixes: `g3b_01..08` native `s=0`, `g3b_09..16` varispeed `s in {-4,-3,-2,-1,+1,+2,+3,+4}`)
- Applies exact coprime rational `scipy.signal.resample_poly` varispeed (`< 0.027` cents error!) uniformly
  to each `16.0 s` dry stem BEFORE `44.1 kHz` reverb/delay/bus compression, transforming MIDI analytically.
- Rejects `multi_pitch_chord` 1-finger chord presets and records per-track `sounding_class` (`faithful_0`,
  `transposed_m12`, `transposed_p12`, `transposed_m24`, `octave_doubled_0_m12`, `octave_doubled_0_p12`)
  directly into `arrangement_meta.json` at seal time so `G03` grading requires ZERO bank reads!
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
AUDIT_PATH = BRANCH_ROOT / "custodian_tools" / "audit_g02_dev_patch_octaves.py"
AUDIT_EXPECTED_SHA = "e4ffc12b0767977496ae4e0f0081a83ea3b07376e15ec9288feb022429d3215d"
BANK_MANIFEST_EXPECTED_SHA = "5914f562483c5e64caac9f7d81ffd1e8c3813cff85d36ce44ddb62aef68e4cf5"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
SR = 44100

# Exact coprime rational (up, down) minimizing |r_speed - 2^(s/12)| with up, down <= 349 (< 0.027 cents!)
VARISPEED_TABLE: Dict[int, Tuple[int, int]] = {
    -4: (349, 277),
    -3: (44, 37),
    -2: (55, 49),
    -1: (196, 185),
    0: (1, 1),
    1: (185, 196),
    2: (49, 55),
    3: (37, 44),
    4: (277, 349),
}
KEY_NAMES_MINOR = {
    -4: "Ab minor", -3: "A minor", -2: "Bb minor", -1: "B minor",
    0: "C minor", 1: "Db minor", 2: "D minor", 3: "Eb minor", 4: "E minor",
}


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _load_mod(name: str, path: Path) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def classify_track_g03(prof: Dict[str, Any], audit_mod: Any) -> Tuple[str, str]:
    """Entry 054 R1 classification (frozen audit untouched): check -24 before -12 and guard weak -24."""
    base_cls, base_reason = audit_mod.classify_track(prof)
    if base_cls == "multi_pitch_chord":
        return base_cls, base_reason

    snr = prof.get("med_snr_db", {})
    diff = prof.get("med_p_minus_p0_db", {})

    def _get(d: Dict[str, Any], dk: int) -> float:
        v = d.get(str(dk))
        return -999.0 if v is None else float(v)

    s0 = _get(snr, 0)
    sm12, dm12 = _get(snr, -12), _get(diff, -12)
    sm24, dm24 = _get(snr, -24), _get(diff, -24)
    sp12 = _get(snr, 12)
    sp24 = _get(snr, 24)
    has_m12_body = (sm12 >= 10.0 and dm12 >= -10.0)

    # Check -24 BEFORE -12 (a true -24 bass has h=2 at -12)
    if sm24 >= 12.0 and dm24 >= 3.0 and (dm12 == -999.0 or dm24 >= dm12 - 3.0):
        return "transposed_m24", f"SNR(-24)={sm24:.1f}, P(-24)-P(0)={dm24:+.1f} dB, P(-12)-P(0)={dm12:+.1f} dB (-24 dominates)"
    if (not has_m12_body) and sm24 >= 12.0 and -10.0 <= dm24 < 3.0:
        return "octave_doubled_0_m24", f"SNR(-24)={sm24:.1f}, P(-24)-P(0)={dm24:+.1f} dB (sub-octave -24 alongside 0)"
    if s0 < 8.0 and sp12 < 8.0 and sp24 >= 15.0:
        return "transposed_p24", f"SNR(0)={s0:.1f}, SNR(+12)={sp12:.1f}, SNR(+24)={sp24:.1f} (+24 dominates)"
    # Never let audit_mod L341 sub-octave slip through as transposed_m12
    if base_cls == "transposed_m12" and "sub-octave" in base_reason.lower():
        return ("transposed_m24" if dm24 >= 3.0 else "octave_doubled_0_m24"), base_reason
    return base_cls, base_reason


def sounding_shift_for_class(cls: str) -> int:
    if cls == "transposed_m24":
        return -24
    if cls == "transposed_m12":
        return -12
    if cls == "transposed_p12":
        return 12
    if cls == "transposed_p24":
        return 24
    return 0


def _preview_shifted_notes(
    na: List[Dict[str, Any]],
    nb: List[Dict[str, Any]],
    mute_section: Optional[str],
    s_semi: int,
    s_sh: int,
    r_speed: float,
    dur_out: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Exact note-timing/pitch preview matching `splice_16s_stem` for pre-pick Jaccard screening."""
    raw: List[Dict[str, Any]] = []
    if mute_section == "a_first_half":
        raw.extend(n for n in na if n["onset_s"] >= 4.0)
    elif mute_section == "mid_gap":
        raw.extend({**n, "offset_s": min(5.5, n["offset_s"])} for n in na if n["onset_s"] < 5.45)
    else:
        raw.extend(na)
    raw.extend({**n, "onset_s": n["onset_s"] + 8.0, "offset_s": n["offset_s"] + 8.0} for n in nb)
    nw: List[Dict[str, Any]] = []
    ns: List[Dict[str, Any]] = []
    for n in raw:
        onp = round(float(n["onset_s"]) / r_speed, 4)
        offp = round(min(dur_out, float(n["offset_s"]) / r_speed), 4)
        if offp <= onp + 0.005:
            continue
        kp = int(n["pitch_midi"]) + s_semi
        nw.append({"pitch_midi": kp, "onset_s": onp})
        ns.append({"pitch_midi": kp + s_sh, "onset_s": onp})
    return nw, ns


def build_g03_specs(split: str) -> List[Dict[str, Any]]:
    prefix = "g3d" if split == "dev" else "g3b"
    lead_pool = {"melodic_lead", "pluck_riff", "high_chime", "brass_stabs"}
    keys_pool = {"keys_comp", "pluck_riff"}
    bass_pool = {"bass_groove"}
    pad_pool = {"pad_chords"}

    def _arch(aid: int, s_semi: int, tag: str) -> Dict[str, Any]:
        tight_pan = (aid == 5 and s_semi != 0)
        if aid == 1:
            return {
                "slug": f"{prefix}_{tag}_2trk_clean_crisp",
                "archetype": 1, "shift_semis": s_semi, "plate_db": None, "bus_comp": False, "delay": False,
                "tracks": [
                    {"roles": bass_pool, "engines": {"trilian", "tal", "surge"}, "db": -17.5, "pan": -0.15, "mute": None, "max_atk": 35, "max_rel": 75},
                    {"roles": keys_pool, "engines": {"keyscape", "dexed", "tal"}, "db": -18.0, "pan": +0.45, "mute": None, "max_atk": 35, "max_rel": 75},
                ],
            }
        if aid == 2:
            return {
                "slug": f"{prefix}_{tag}_2trk_pad_pluck_plate",
                "archetype": 2, "shift_semis": s_semi, "plate_db": -13.0, "bus_comp": False, "delay": False,
                "tracks": [
                    {"roles": pad_pool, "engines": {"surge", "tal", "dexed"}, "db": -19.0, "pan": -0.40, "mute": None, "max_atk": 120, "max_rel": 250},
                    {"roles": lead_pool, "engines": {"surge", "tal", "keyscape", "dexed"}, "db": -17.5, "pan": +0.45, "mute": None, "max_atk": 35, "max_rel": 75},
                ],
            }
        if aid == 3:
            return {
                "slug": f"{prefix}_{tag}_3trk_bed_lead_reentry",
                "archetype": 3, "shift_semis": s_semi, "plate_db": -15.0, "bus_comp": False, "delay": False,
                "tracks": [
                    {"roles": bass_pool, "engines": None, "db": -17.5, "pan": -0.20, "mute": None, "max_atk": 35, "max_rel": 75},
                    {"roles": pad_pool | {"keys_comp"}, "engines": {"surge", "tal", "dexed"}, "db": -20.0, "pan": -0.55, "mute": None, "max_atk": 45, "max_rel": 130},
                    {"roles": lead_pool, "engines": None, "db": -18.5, "pan": +0.65, "mute": "mid_gap", "max_atk": 35, "max_rel": 75},
                ],
            }
        if aid == 4:
            return {
                "slug": f"{prefix}_{tag}_3trk_keys_bass_lead",
                "archetype": 4, "shift_semis": s_semi, "plate_db": None, "bus_comp": False, "delay": False,
                "tracks": [
                    {"roles": bass_pool, "engines": {"trilian", "keyscape", "dexed"}, "db": -17.5, "pan": 0.0, "mute": None, "max_atk": 35, "max_rel": 75},
                    {"roles": keys_pool, "engines": {"keyscape", "tal", "surge"}, "db": -18.5, "pan": -0.60, "mute": None, "max_atk": 35, "max_rel": 75},
                    {"roles": lead_pool, "engines": None, "db": -19.0, "pan": +0.60, "mute": "a_first_half", "max_atk": 35, "max_rel": 75},
                ],
            }
        if aid == 5:
            return {
                "slug": f"{prefix}_{tag}_3trk_dense_buscomp" + ("_tightpan" if tight_pan else ""),
                "archetype": 5, "shift_semis": s_semi, "plate_db": -14.0, "bus_comp": True, "delay": False,
                "is_tight_pan": tight_pan,
                "tracks": [
                    {"roles": bass_pool, "engines": None, "db": -17.5, "pan": 0.0, "mute": None, "max_atk": 35, "max_rel": 85},
                    {"roles": keys_pool | pad_pool, "engines": None, "db": -18.5, "pan": -0.10 if tight_pan else -0.50, "mute": None, "max_atk": 45, "max_rel": 150},
                    {"roles": lead_pool, "engines": {"dexed", "keyscape", "surge", "tal"}, "db": -19.5, "pan": +0.10 if tight_pan else +0.55, "mute": None, "max_atk": 35, "max_rel": 120},
                ],
            }
        if aid == 6:
            return {
                "slug": f"{prefix}_{tag}_4trk_fullband_plate_comp",
                "archetype": 6, "shift_semis": s_semi, "plate_db": -14.5, "bus_comp": True, "delay": False,
                "tracks": [
                    {"roles": bass_pool, "engines": None, "db": -17.5, "pan": 0.0, "mute": None, "max_atk": 35, "max_rel": 75},
                    {"roles": pad_pool, "engines": None, "db": -21.0, "pan": -0.60, "mute": None, "max_atk": 120, "max_rel": 250},
                    {"roles": keys_pool, "engines": None, "db": -19.0, "pan": +0.35, "mute": None, "max_atk": 35, "max_rel": 75},
                    {"roles": lead_pool, "engines": None, "db": -19.0, "pan": +0.75, "mute": "mid_gap", "max_atk": 35, "max_rel": 75},
                ],
            }
        if aid == 7:
            return {
                "slug": f"{prefix}_{tag}_3trk_delay_crisp",
                "archetype": 7, "shift_semis": s_semi, "plate_db": None, "bus_comp": False, "delay": True,
                "tracks": [
                    {"roles": bass_pool, "engines": None, "db": -17.5, "pan": -0.15, "mute": None, "max_atk": 35, "max_rel": 75},
                    {"roles": keys_pool, "engines": None, "db": -18.5, "pan": -0.55, "mute": None, "max_atk": 35, "max_rel": 75},
                    {"roles": lead_pool, "engines": None, "db": -19.0, "pan": +0.65, "mute": "mid_gap", "max_atk": 35, "max_rel": 75},
                ],
            }
        if aid == 8:
            return {
                "slug": f"{prefix}_{tag}_4trk_showcase",
                "archetype": 8, "shift_semis": s_semi, "plate_db": -16.0, "bus_comp": True, "delay": False,
                "tracks": [
                    {"roles": bass_pool, "engines": None, "db": -17.5, "pan": 0.0, "mute": None, "max_atk": 35, "max_rel": 75},
                    {"roles": keys_pool, "engines": None, "db": -19.0, "pan": -0.60, "mute": None, "max_atk": 35, "max_rel": 75},
                    {"roles": lead_pool, "engines": None, "db": -19.5, "pan": +0.50, "mute": "a_first_half", "max_atk": 35, "max_rel": 75},
                    {"roles": pad_pool | {"melodic_lead"}, "engines": None, "db": -20.5, "pan": +0.75, "mute": None, "max_atk": 50, "max_rel": 110},
                ],
            }
        raise ValueError(aid)

    specs: List[Dict[str, Any]] = []
    if split == "dev":
        for i in range(1, 7):
            specs.append(_arch(i, 0, f"{i:02d}"))
        dev_shifts = [-4, -2, 2, 3, -3, 4]
        for idx, s in enumerate(dev_shifts, start=7):
            specs.append(_arch(idx - 6, s, f"{idx:02d}"))
    else:
        for i in range(1, 9):
            specs.append(_arch(i, 0, f"{i:02d}"))
        bl_shifts = [-4, -3, -2, -1, 1, 2, 3, 4]
        for idx, s in enumerate(bl_shifts, start=9):
            specs.append(_arch(idx - 8, s, f"{idx:02d}"))
    return specs


def partition_unused_pool(
    patches: List[Dict[str, Any]],
    midi_lut: Dict[str, Path],
    g02_tb: Any,
    excl_pid_h: Set[str],
    excl_ename_h: Set[str],
    excl_midi_h: Set[str],
    excl_audio_h: Set[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    groups: Dict[Tuple[str, str], Dict[str, List[Dict[str, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    n_allowed = 0
    n_excluded = 0
    for p in patches:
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
        role = str(p.get("role", "other"))
        groups[(eng, role)][ename].append(p2)

    b0: List[Dict[str, Any]] = []
    b1: List[Dict[str, Any]] = []
    for cell in sorted(groups.keys()):
        enames = sorted(groups[cell].keys(), key=lambda s: sha256_str(f"G03::{s}"))
        parity = 0 if len(b0) <= len(b1) else 1
        for idx, en in enumerate(enames):
            if (idx + parity) % 2 == 0:
                b0.extend(groups[cell][en])
            else:
                b1.extend(groups[cell][en])
    stats = {"n_allowed": n_allowed, "n_excluded": n_excluded, "n_unused": len(b0) + len(b1), "n_b0": len(b0), "n_b1": len(b1)}
    return b0, b1, stats


def build_arrangements(split: str, seed: int, out_dir: Path, excl_path: Path, expected_excluded: int = 51) -> Dict[str, Any]:
    got_sha = sha256_file(G02_TB_PATH)
    assert got_sha == G02_TB_EXPECTED_SHA, f"G02 Tier B builder SHA drift: {got_sha}"
    got_audit_sha = sha256_file(AUDIT_PATH)
    assert got_audit_sha == AUDIT_EXPECTED_SHA, f"audit_g02_dev_patch_octaves.py SHA drift: {got_audit_sha}"
    g02_tb = _load_mod("g02_tb_ro", G02_TB_PATH)
    audit_mod = _load_mod("g02_audit_ro", AUDIT_PATH)

    got_bank_sha = sha256_file(g02_tb.BANK_MANIFEST)
    assert got_bank_sha == BANK_MANIFEST_EXPECTED_SHA, f"bank_manifest.json SHA drift: {got_bank_sha}"

    excl = json.loads(excl_path.read_text(encoding="utf-8"))
    req_keys = {"patch_id_sha256", "engine_name_sha256", "midi_sha256", "audio_sha256"}
    allowed_meta = {"schema", "utc_timestamp", "sources", "counts", "notes"}
    assert isinstance(excl, dict), "exclude-hashes-json must be a JSON object"
    assert req_keys.issubset(excl.keys()), f"Missing exclusion keys: {req_keys - set(excl.keys())}"
    extra_keys = set(excl.keys()) - req_keys - allowed_meta
    assert not extra_keys, f"Unexpected/potentially plaintext keys in exclude-hashes-json: {sorted(extra_keys)}"
    for rk in sorted(req_keys):
        vals = excl[rk]
        assert isinstance(vals, list) and len(vals) > 0, f"Exclusion key {rk} must be non-empty list"
        bad = [v for v in vals if not (isinstance(v, str) and _HEX64_RE.match(v))]
        assert not bad, f"Exclusion key {rk} contains non-hex64 entry (count={len(bad)})"
    excl_pid_h = set(excl["patch_id_sha256"])
    excl_ename_h = set(excl["engine_name_sha256"])
    excl_midi_h = set(excl["midi_sha256"])
    excl_audio_h = set(excl["audio_sha256"])

    bank = json.loads(g02_tb.BANK_MANIFEST.read_text(encoding="utf-8"))
    midi_lut = g02_tb.build_midi_lookup()
    b0, b1, pstats = partition_unused_pool(bank["patches"], midi_lut, g02_tb, excl_pid_h, excl_ename_h, excl_midi_h, excl_audio_h)
    assert pstats["n_allowed"] == 305, f"Expected n_allowed=305, got {pstats}"
    assert pstats["n_excluded"] == expected_excluded, f"Expected n_excluded={expected_excluded}, got {pstats}"
    assert pstats["n_unused"] == 305 - expected_excluded, f"Expected n_unused={305 - expected_excluded}, got {pstats}"
    # Assert strict b0 ∩ b1 == empty across all 4 keys
    assert not ({p["id"] for p in b0} & {p["id"] for p in b1}), "b0/b1 patch_id overlap"
    assert not ({p["_ename"] for p in b0} & {p["_ename"] for p in b1}), "b0/b1 engine::name overlap"
    assert not ({p["_midi_sha"] for p in b0} & {p["_midi_sha"] for p in b1}), "b0/b1 midi_sha overlap"
    b0_a = {p["_phrase_a_sha"] for p in b0} | {p["_phrase_b_sha"] for p in b0}
    b1_a = {p["_phrase_a_sha"] for p in b1} | {p["_phrase_b_sha"] for p in b1}
    assert not (b0_a & b1_a), "b0/b1 audio_sha overlap"

    pool_raw = b0 if split == "dev" else b1
    print(f"[build_g03_tier_b] pool stats={pstats} split={split} bucket_raw={len(pool_raw)}", flush=True)

    # Screen every patch in this bucket strictly once: quality + isolated-stem sounding-pitch audit!
    qualified: List[Dict[str, Any]] = []
    n_reject_qual = 0
    n_reject_lown = 0
    n_reject_chord = 0
    for p in pool_raw:
        mp = Path(p["_resolved_midi"])
        na, nb = g02_tb.extract_dual_phrase_notes(mp)
        if len(na) < 4 or len(nb) < 4:
            n_reject_qual += 1
            continue
        wa = g02_tb.load_clip_8s(p["phrase_a"])
        wb = g02_tb.load_clip_8s(p["phrase_b"])
        q = g02_tb.measure_stem_quality(wa, wb, na, nb, str(p.get("role", "")))
        if not q["ok"]:
            n_reject_qual += 1
            continue
        # Audit isolated concatenated 16 s dry stem for sounding pitch (immune to anti-phase chorus!)
        full16 = np.vstack([wa, wb])
        notes16 = list(na) + [{**n, "onset_s": n["onset_s"] + 8.0, "offset_s": n["offset_s"] + 8.0} for n in nb]
        prof = audit_mod.measure_isolated_stem_profile(full16, SR, notes16, audit_mod.DKS, attack_lag_ms=float(q["median_attack_lag_ms"]))
        n_used = int(prof.get("n_notes_used", 0))
        n_v0 = int(prof.get("n_valid_by_dk", {}).get("0", 0))
        if n_used < 3 or n_v0 < 3:
            n_reject_lown += 1
            continue
        s_cls, s_reason = classify_track_g03(prof, audit_mod)
        if s_cls == "multi_pitch_chord":
            n_reject_chord += 1
            continue
        p_min = int(min(int(n["pitch_midi"]) for n in notes16))
        p_max = int(max(int(n["pitch_midi"]) for n in notes16))
        s_sh = sounding_shift_for_class(s_cls)
        p_q = dict(p)
        p_q["_qual"] = q
        p_q["_sounding_class"] = s_cls
        p_q["_sounding_shift"] = s_sh
        p_q["_sounding_reason"] = s_reason
        p_q["_sounding_profile"] = {
            "n_notes_used": n_used,
            "n_valid_by_dk": prof.get("n_valid_by_dk", {}),
            "med_snr_db": prof.get("med_snr_db", {}),
            "med_p_minus_p0_db": prof.get("med_p_minus_p0_db", {}),
        }
        p_q["_p_min"] = p_min
        p_q["_p_max"] = p_max
        p_q["_na"] = na
        p_q["_nb"] = nb
        qualified.append(p_q)

    print(f"[build_g03_tier_b] split={split} qualified={len(qualified)} reject_qual={n_reject_qual} reject_lown={n_reject_lown} reject_chord={n_reject_chord}", flush=True)
    rng = np.random.default_rng(seed)
    rng.shuffle(qualified)

    def _pick(
        roles: Set[str],
        engines: Optional[Set[str]],
        used_ids: Set[str],
        s_semi: int,
        r_speed: float,
        dur_out: float,
        mute_section: Optional[str],
        existing_w: List[List[Dict[str, Any]]],
        existing_s: List[List[Dict[str, Any]]],
        target_root: Optional[int] = None,
        max_atk_ms: Optional[float] = None,
        max_rel_ms: Optional[float] = None,
    ) -> Tuple[Dict[str, Any], int]:
        for relax in range(5):
            for p in qualified:
                if p["id"] in used_ids:
                    continue
                if p["role"] not in roles:
                    continue
                # Ensure 100% of shifted written & primary sounding pitches stay in [21, 108]
                # (Secondary `snd_dbl` sub-octave ghosts < 21 [below A0 = 27.5 Hz] on octave_doubled_0_m12/m24
                # are recorded in `n_sub_a0_doubled_notes` and filtered solely inside the diagnostic `snd_dbl` view.)
                if p["_p_min"] + s_semi < 21 or p["_p_max"] + s_semi > 108:
                    continue
                if p["_p_min"] + p["_sounding_shift"] + s_semi < 21 or p["_p_max"] + p["_sounding_shift"] + s_semi > 108:
                    continue
                if engines is not None and relax < 3 and p["engine"] not in engines:
                    continue
                q = p["_qual"]
                if target_root is not None and relax < 2 and q["root_pc_a"] != target_root:
                    continue
                if max_atk_ms is not None and relax < 4 and q["median_attack_lag_ms"] > max_atk_ms:
                    continue
                if max_rel_ms is not None and relax < 3 and q["median_release_lag_ms"] > max_rel_ms:
                    continue
                # Screen pairwise onset Jaccard < 0.65 on BOTH written and sounding pitch!
                if existing_w:
                    cw, cs = _preview_shifted_notes(p["_na"], p["_nb"], mute_section, s_semi, p["_sounding_shift"], r_speed, dur_out)
                    if not cw:
                        continue
                    if any(g02_tb.onset_jaccard(cw, ew) >= 0.65 for ew in existing_w):
                        continue
                    if any(g02_tb.onset_jaccard(cs, es) >= 0.65 for es in existing_s):
                        continue
                used_ids.add(p["id"])
                return p, relax
        raise RuntimeError(f"Could not pick patch for roles={roles} engines={engines} s_semi={s_semi}")

    specs = build_g03_specs(split)
    used_ids: Set[str] = set()
    arr_records: List[Dict[str, Any]] = []
    ir_plate = g02_tb.make_plate_ir_44k(1.3, seed=seed + 99)
    snd_cls_counts: Dict[str, int] = collections.Counter()
    snd_cls_nat: Dict[str, int] = collections.Counter()
    snd_cls_vs: Dict[str, int] = collections.Counter()
    fir_cache: Dict[int, np.ndarray] = {}

    def _get_aa_fir(up: int, down: int) -> np.ndarray:
        mx = max(up, down)
        if mx not in fir_cache:
            # Entry 054 R3: unit-sum kaiser(6.5) half_len=32*mx (DO NOT multiply by up!)
            fir_cache[mx] = firwin(2 * 32 * mx + 1, 1.0 / float(mx), window=("kaiser", 6.5))
        return fir_cache[mx]

    for sp in specs:
        slug = sp["slug"]
        s_semi = int(sp["shift_semis"])
        up, down = VARISPEED_TABLE[s_semi]
        r_speed = float(down) / float(up)
        cents_err = round(1200.0 * math.log2(r_speed / (2.0 ** (s_semi / 12.0))), 4)
        n_out = int(math.ceil(16 * SR * up / down))
        dur_out = float(n_out) / float(SR)

        adir = out_dir / "arrangements" / slug
        adir.mkdir(parents=True, exist_ok=True)
        mix = np.zeros((n_out, 2), dtype=np.float64)
        all_notes: List[Dict[str, Any]] = []
        track_metas: List[Dict[str, Any]] = []
        track_note_lists_w: List[List[Dict[str, Any]]] = []
        track_note_lists_s: List[List[Dict[str, Any]]] = []
        root_anchor: Optional[int] = None

        for ti, tsp in enumerate(sp["tracks"]):
            p, relax_used = _pick(
                tsp["roles"], tsp["engines"], used_ids, s_semi, r_speed, dur_out, tsp["mute"],
                track_note_lists_w, track_note_lists_s,
                target_root=root_anchor, max_atk_ms=tsp["max_atk"], max_rel_ms=tsp["max_rel"],
            )
            if root_anchor is None:
                root_anchor = p["_qual"]["root_pc_a"]
            wa = g02_tb.load_clip_8s(p["phrase_a"])
            wb = g02_tb.load_clip_8s(p["phrase_b"])
            stem16, t_notes = g02_tb.splice_16s_stem(wa, wb, p["_na"], p["_nb"], tsp["db"], tsp["pan"], mute_section=tsp["mute"])
            if s_semi != 0:
                stem_rs = resample_poly(stem16, up, down, axis=0, window=_get_aa_fir(up, down))
                if len(stem_rs) < n_out:
                    stem_rs = np.pad(stem_rs, ((0, n_out - len(stem_rs)), (0, 0)))
                else:
                    stem_rs = stem_rs[:n_out]
            else:
                stem_rs = stem16[:n_out]
            if sp["delay"] and ti == len(sp["tracks"]) - 1:
                # Tempo-synced dotted-eighth delay (3/4 beat at new BPM)
                bpm_cur = 112.0 * r_speed
                d_ms = 0.75 * 60000.0 / bpm_cur
                stem_rs = g02_tb.apply_delay_44k(stem_rs, delay_ms=d_ms, wet_db=-11.0, fb=0.25)
            mix += stem_rs

            s_cls = str(p["_sounding_class"])
            s_sh = int(p["_sounding_shift"])
            snd_cls_counts[s_cls] += 1
            if s_semi == 0:
                snd_cls_nat[s_cls] += 1
            else:
                snd_cls_vs[s_cls] += 1
            t_notes_w: List[Dict[str, Any]] = []
            t_notes_s: List[Dict[str, Any]] = []
            for n in t_notes:
                kp = int(n["pitch_midi"]) + s_semi
                onp = round(float(n["onset_s"]) / r_speed, 4)
                offp = round(min(dur_out, float(n["offset_s"]) / r_speed), 4)
                if offp <= onp + 0.005:
                    continue
                ksnd = kp + s_sh
                assert 21 <= kp <= 108 and 21 <= ksnd <= 108
                rec_n = {
                    "note_id": -1,
                    "pitch_midi": kp,
                    "sounding_pitch_midi": ksnd,
                    "sounding_class": s_cls,
                    "onset_s": onp,
                    "offset_s": offp,
                    "velocity": int(n["velocity"]),
                    "track_id": int(ti),
                    "inst_id": str(p["engine"]),
                }
                all_notes.append(rec_n)
                t_notes_w.append(rec_n)
                t_notes_s.append({"pitch_midi": ksnd, "onset_s": onp})
            assert len(t_notes_w) > 0, f"Track {ti} of {slug} has 0 notes after mute/varispeed"
            track_note_lists_w.append(t_notes_w)
            track_note_lists_s.append(t_notes_s)
            sub_a0_dbl = 0
            if s_cls == "octave_doubled_0_m12":
                sub_a0_dbl = sum(1 for rn in t_notes_w if int(rn["pitch_midi"]) - 12 < 21)
            elif s_cls == "octave_doubled_0_m24":
                sub_a0_dbl = sum(1 for rn in t_notes_w if int(rn["pitch_midi"]) - 24 < 21)
            track_metas.append({
                "track_id": int(ti),
                "patch_id": str(p["id"]),
                "patch_name": str(p["name"]),
                "engine": str(p["engine"]),
                "role": str(p["role"]),
                "is_true_stereo": bool(p.get("is_true_stereo", False)),
                "pan": float(tsp["pan"]),
                "target_rms_db": float(tsp["db"]),
                "mute_section": tsp["mute"],
                "relax_used": int(relax_used),
                "sounding_class": s_cls,
                "sounding_shift_semis": s_sh,
                "n_sub_a0_doubled_notes": int(sub_a0_dbl),
                "sounding_reason": str(p["_sounding_reason"]),
                "sounding_profile": p["_sounding_profile"],
                "midi_sha256": p["_midi_sha"],
                "phrase_a_sha256": p["_phrase_a_sha"],
                "phrase_b_sha256": p["_phrase_b_sha"],
                "n_notes": len(t_notes_w),
                "quality": p["_qual"],
            })

        if sp["plate_db"] is not None:
            mix = mix + g02_tb.apply_plate_send(mix, ir_plate, sp["plate_db"])
        if sp["bus_comp"]:
            mix = g02_tb.apply_bus_comp_44k(mix, thresh_db=-15.5, ratio=4.0, makeup_db=1.2)
        pk = float(np.max(np.abs(mix)))
        if pk > 0.89:
            mix *= 0.89 / pk

        max_jacc_w = 0.0
        max_jacc_s = 0.0
        for i in range(len(track_note_lists_w)):
            for j in range(i + 1, len(track_note_lists_w)):
                max_jacc_w = max(max_jacc_w, g02_tb.onset_jaccard(track_note_lists_w[i], track_note_lists_w[j]))
                max_jacc_s = max(max_jacc_s, g02_tb.onset_jaccard(track_note_lists_s[i], track_note_lists_s[j]))

        s8 = min(n_out - 2, max(1, int(round(8.0 * SR / r_speed))))
        jump_8s = float(np.max(np.abs(mix[s8] - mix[s8 - 1])))
        loc_rms = max(float(np.sqrt(np.mean(mix[max(0, s8 - 4410) : min(n_out, s8 + 4410)] ** 2))), 1e-9)
        splice_jump_ratio = round(jump_8s / loc_rms, 3)

        mix_path = adir / "mix.wav"
        sf.write(str(mix_path), mix.astype(np.float32), SR, subtype="FLOAT")

        all_notes.sort(key=lambda r: (r["onset_s"], r["pitch_midi"], r["track_id"]))
        for new_nid, rec_n in enumerate(all_notes):
            rec_n["note_id"] = new_nid
        atk_med = round(float(np.median([t["quality"]["median_attack_lag_ms"] / r_speed for t in track_metas])), 1)
        rel_med = round(float(np.median([t["quality"]["median_release_lag_ms"] / r_speed for t in track_metas])), 1)
        arr_max_relax = max(int(t["relax_used"]) for t in track_metas)
        arr_n_relaxed = sum(1 for t in track_metas if int(t["relax_used"]) > 0)
        meta = {
            "slug": slug,
            "arrangement_id": slug[:6],
            "split": split,
            "archetype": int(sp["archetype"]),
            "is_native_s0": bool(s_semi == 0),
            "is_tight_pan": bool(sp.get("is_tight_pan", False)),
            "shift_semis": s_semi,
            "varispeed_up_down": [up, down],
            "varispeed_filter": "none" if s_semi == 0 else f"firwin(2*32*{max(up,down)}+1,1/{max(up,down)},kaiser_6.5)",
            "r_speed": round(r_speed, 6),
            "cents_err": cents_err,
            "bpm": round(112.0 * r_speed, 2),
            "key": KEY_NAMES_MINOR[s_semi],
            "native_sr": SR,
            "subtype": "FLOAT",
            "num_frames": n_out,
            "duration_s": round(dur_out, 4),
            "n_tracks": len(track_metas),
            "n_gt_notes": len(all_notes),
            "n_faithful_tracks": int(sum(1 for t in track_metas if t["sounding_class"] == "faithful_0")),
            "max_relax": arr_max_relax,
            "n_relaxed": arr_n_relaxed,
            "audio_relpath": f"arrangements/{slug}/mix.wav",
            "audio_sha256": sha256_file(mix_path),
            "dbfs_rms": round(g02_tb.rms_db(mix), 3),
            "dbfs_peak": round(float(20.0 * np.log10(max(float(np.max(np.abs(mix))), 1e-18))), 3),
            "max_pairwise_midi_jaccard": round(max_jacc_w, 4),
            "max_pairwise_sounding_jaccard": round(max_jacc_s, 4),
            "splice_8s_jump_ratio": splice_jump_ratio,
            "median_attack_lag_ms": atk_med,
            "median_release_lag_ms": rel_med,
            "is_crisp_attack": bool(atk_med <= 40.0),
            "is_crisp_release": bool(rel_med <= 80.0),
            "fx": {"plate_db": sp["plate_db"], "bus_comp": sp["bus_comp"], "delay": sp["delay"]},
            "tracks": track_metas,
            "notes": all_notes,
        }
        (adir / "arrangement_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        arr_records.append(meta)

    tot_max_relax = max(a["max_relax"] for a in arr_records)
    tot_n_relaxed = sum(a["n_relaxed"] for a in arr_records)
    manifest = {
        "schema": "g03_tier_b_manifest_v1",
        "split": split,
        "seed": seed if split == "dev" else "PRIVATE_SEALED",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_arrangements": len(arr_records),
        "total_gt_notes": int(sum(r["n_gt_notes"] for r in arr_records)),
        "pool_stats": pstats,
        "qualified_in_bucket": len(qualified),
        "max_relax": tot_max_relax,
        "n_relaxed": tot_n_relaxed,
        "sounding_class_counts": dict(sorted(snd_cls_counts.items())),
        "sounding_class_counts_native_s0": dict(sorted(snd_cls_nat.items())),
        "sounding_class_counts_varispeed": dict(sorted(snd_cls_vs.items())),
        "arrangements": [{k: v for k, v in r.items() if k != "notes"} for r in arr_records],
    }
    mpath = out_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "manifest_path": str(mpath),
        "manifest_sha256": sha256_file(mpath),
        "arrangements": arr_records,
        "used_ids": used_ids,
        "max_relax": tot_max_relax,
        "n_relaxed": tot_n_relaxed,
        "sounding_class_counts": dict(sorted(snd_cls_counts.items())),
        "sounding_class_counts_native_s0": dict(sorted(snd_cls_nat.items())),
        "sounding_class_counts_varispeed": dict(sorted(snd_cls_vs.items())),
        "pool_stats": pstats,
        "qualified_in_bucket": len(qualified),
    }


def verify_physics_g03_tb(res: Dict[str, Any], split: str, out_dir: Path) -> Dict[str, Any]:
    arrs = res["arrangements"]
    checks: Dict[str, Any] = {}
    all_pass = True

    def _chk(name: str, ok: bool, detail: Any) -> None:
        nonlocal all_pass
        checks[name] = {"pass": bool(ok), "detail": detail}
        if not ok:
            all_pass = False

    exp_n = 12 if split == "dev" else 16
    _chk("arrangement_count", len(arrs) == exp_n, len(arrs))
    tot_tracks = sum(a["n_tracks"] for a in arrs)
    used_ids = res["used_ids"]
    _chk("zero_intra_split_patch_reuse", len(used_ids) == tot_tracks, f"{len(used_ids)}/{tot_tracks}")
    zero_note_tracks = sum(1 for a in arrs for t in a["tracks"] if int(t["n_notes"]) <= 0)
    _chk("every_track_has_notes", zero_note_tracks == 0, zero_note_tracks)
    mix_shas = [a["audio_sha256"] for a in arrs]
    _chk("zero_mix_audio_sha_overlap", len(set(mix_shas)) == len(mix_shas), f"{len(set(mix_shas))}/{len(mix_shas)}")
    n_nat = sum(1 for a in arrs if a["is_native_s0"])
    _chk("half_native_s0", n_nat == exp_n // 2, f"{n_nat}/{len(arrs)}")
    n_crisp_atk = sum(1 for a in arrs if a["is_crisp_attack"])
    n_crisp_rel = sum(1 for a in arrs if a["is_crisp_release"])
    _chk("crisp_attack_quota", n_crisp_atk >= (8 if split == "dev" else 10), f"{n_crisp_atk}/{len(arrs)}")
    _chk("crisp_release_quota", n_crisp_rel >= (6 if split == "dev" else 8), f"{n_crisp_rel}/{len(arrs)}")
    max_jacc_w = max(a["max_pairwise_midi_jaccard"] for a in arrs)
    _chk("pairwise_jaccard_written_lt_065", max_jacc_w < 0.65, max_jacc_w)
    max_jacc_s = max(a["max_pairwise_sounding_jaccard"] for a in arrs)
    _chk("pairwise_jaccard_sounding_lt_065", max_jacc_s < 0.65, max_jacc_s)
    max_sp = max(a["splice_8s_jump_ratio"] for a in arrs)
    _chk("zero_splice_click", max_sp < 2.5, max_sp)
    max_cents = max(abs(float(a["cents_err"])) for a in arrs)
    _chk("varispeed_cents_lt_003", max_cents < 0.03, max_cents)

    total_bytes = 0
    non_fin = 0
    bad_sr = 0
    bad_pitch = 0
    max_abs_pk = 0.0
    max_dbfs_pk = -999.0
    for a in arrs:
        p = out_dir / a["audio_relpath"]
        total_bytes += p.stat().st_size
        w, sr = sf.read(str(p), dtype="float32", always_2d=True)
        if sr != SR or w.shape != (int(a["num_frames"]), 2):
            bad_sr += 1
        if not np.all(np.isfinite(w)):
            non_fin += 1
        else:
            pk = float(np.max(np.abs(w)))
            max_abs_pk = max(max_abs_pk, pk)
            max_dbfs_pk = max(max_dbfs_pk, float(20.0 * np.log10(max(pk, 1e-18))))
        for n in a["notes"]:
            if not (21 <= int(n["pitch_midi"]) <= 108 and 21 <= int(n["sounding_pitch_midi"]) <= 108):
                bad_pitch += 1
    _chk("all_44k_float32_exact_len", bad_sr == 0, bad_sr)
    _chk("zero_non_finite", non_fin == 0, non_fin)
    _chk("peak_no_clip", max_abs_pk <= 0.99 and max_dbfs_pk <= -0.1, {"max_abs": round(max_abs_pk, 5), "max_dbfs": round(max_dbfs_pk, 3)})
    _chk("all_pitches_in_21_108", bad_pitch == 0, bad_pitch)
    total_mb = round(total_bytes / 1e6, 2)
    cap_mb = 95.0 if split == "dev" else 130.0
    _chk("disk_under_cap", total_mb <= cap_mb, total_mb)
    free_gb = round(shutil.disk_usage(out_dir).free / 1e9, 3)
    _chk("free_disk_ge_10_0GB", free_gb >= 10.0, free_gb)
    return {
        "all_pass": all_pass, "split": split, "total_mb": total_mb, "free_gb": free_gb,
        "manifest_sha256": res["manifest_sha256"],
        "max_relax": res["max_relax"],
        "n_relaxed": res["n_relaxed"],
        "total_sub_a0_doubled_notes": int(sum(int(t.get("n_sub_a0_doubled_notes", 0)) for a in arrs for t in a["tracks"])),
        "sounding_class_counts": res["sounding_class_counts"],
        "sounding_class_counts_native_s0": res["sounding_class_counts_native_s0"],
        "sounding_class_counts_varispeed": res["sounding_class_counts_varispeed"],
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "blind_v3"], required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20260302)
    ap.add_argument("--exclude-hashes-json", type=Path, required=True)
    ap.add_argument("--expected-excluded", type=int, default=51)
    ap.add_argument("--verify-physics", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    res = build_arrangements(args.split, args.seed, args.out_dir, args.exclude_hashes_json, expected_excluded=args.expected_excluded)
    wall = round(time.perf_counter() - t0, 2)
    print(f"[build_g03_tier_b] split={args.split} n={len(res['arrangements'])} gt={sum(a['n_gt_notes'] for a in res['arrangements'])} max_relax={res['max_relax']} n_relaxed={res['n_relaxed']} wall={wall}s manifest_sha={res['manifest_sha256']}")
    print(f"  sounding_class_counts={res['sounding_class_counts']} nat={res['sounding_class_counts_native_s0']} vs={res['sounding_class_counts_varispeed']}")
    if args.split == "dev":
        for a in res["arrangements"]:
            print(f"  {a['arrangement_id']} arch={a['archetype']} s={a['shift_semis']:+d} ({a['bpm']:6.2f} BPM) trk={a['n_tracks']} (faith={a['n_faithful_tracks']}, rlx={a['max_relax']}) gt={a['n_gt_notes']:3d} dur={a['duration_s']:5.2f}s atk={a['median_attack_lag_ms']:4.1f} rel={a['median_release_lag_ms']:5.1f} jw={a['max_pairwise_midi_jaccard']:.3f} js={a['max_pairwise_sounding_jaccard']:.3f} sp8={a['splice_8s_jump_ratio']:.2f}")
    else:
        print(f"  [blind_v3 per-arrangement metadata suppressed; total_tracks={sum(a['n_tracks'] for a in res['arrangements'])}, total_faithful_tracks={sum(a['n_faithful_tracks'] for a in res['arrangements'])}]")

    if args.verify_physics:
        receipt = verify_physics_g03_tb(res, args.split, args.out_dir)
        receipt["utc_timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        rpath = args.out_dir / "physics_verify_receipt.json"
        rpath.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print(f"[verify_physics_g03_tb] ALL_PASS={receipt['all_pass']} total_mb={receipt['total_mb']} free_gb={receipt['free_gb']}")
        for k, v in receipt["checks"].items():
            if not v["pass"]:
                print(f"  FAIL {k}: {v['detail']}")
        return 0 if receipt["all_pass"] else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
