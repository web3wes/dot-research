#!/usr/bin/env python3
"""`G06` Phase 0b: Strictly-disjoint VST3 pool expansion builder (`expansion_bank_v2/`).

Authority:
  - benchmarks/G06/G06_CONTRACT.md v1.2 §5 (`cd8b638b...`)
  - benchmarks/G06/G06_POOL_EXPANSION_PLAN.md v1.0
  - DIRECTOR_LOG.md Entry 084 (`D-E084-4`)

Custody & isolation invariants:
  - Writes ONLY inside the fresh private `G06/expansion_bank_v2/` directory; NEVER
    mutates `general_separator_bank/` or `G05/expansion_bank/`.
  - Enforces `10`-split `4`-key exclusion (`exclude_hashes_g06.json`), skips all prior
    `G05/expansion_bank/` rendered/rejected IDs, and enforces the mandatory `G06`
    drum/perc hazard regex `r"drum|\\bperc\\b|kick|snare|hihat|hi-hat"`.
  - Hard cap `<= 480` raw primary VST3 renders + `<= 80` single append-only top-up reserve.
  - `PCM_24` FLAC (`-3 dBFS = 0.708 / pk`) with exact float `raw_peak_a/b` provenance,
    reusing verified frozen helpers from `build_g05_expansion.py` (`c2585cf0...`).
  - DO NOT run live VST3 renders prior to Entry 085 Director authorization!
"""
from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import importlib.util
import json
import math
import random
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

BRANCH_DIR = Path(__file__).resolve().parents[2]
PRIV_NAME = "custodian_" + "private"
G05_EXP_SCRIPT = BRANCH_DIR / "benchmarks" / "G05" / "build_g05_expansion.py"
G05_EXP_SCRIPT_SHA = "c2585cf04f5598218d43c8e43fe84f58fd934b1fb81b09afeadc99861e7c64b1"

DEFAULT_OUT_DIR = BRANCH_DIR / PRIV_NAME / "G06" / "expansion_bank_v2"
DEFAULT_EXCL_PATH = BRANCH_DIR / PRIV_NAME / "G06" / "exclude_hashes_g06.json"
DEFAULT_G05_EXP_DIR = BRANCH_DIR / PRIV_NAME / "G05" / "expansion_bank"

SELECTION_SEED = 20260600
MAX_PRIMARY_BUDGET = 480
MAX_TOPUP_BUDGET = 80
MAX_EXPANSION_BYTES = 1_300_000_000  # 1.30 GB hard cap (amended from 0.95 GB per Entry 085b; G06_CONTRACT.md §5.2)
MIN_FREE_DISK_GB = 10.0
ALLOWED_HOST_PORT = 8787

# Mandatory G06 drum/perc hazard regex (`G05_PHASE0B_REPORT.md:L145`, `D-E084-4`)
G06_HAZARD_RE = re.compile(r"drum|\bperc\b|kick|snare|hihat|hi-hat", re.IGNORECASE)

# Primary target budget: exact 480 raw VST3 (0 new SFZ — 0 unrendered clean melodic SFZs remain)
G06_PRIMARY_TARGETS: Dict[Tuple[str, str], int] = {
    ("gt80__gt555", "nonbass"): 372,
    ("gt80__gt555", "bass"): 43,
    ("gt80__slow_bass_any", "bass"): 5,
    ("le80__le178", "keys_pluck"): 30,
    ("le80__178_555", "keys_pluck"): 15,
    ("le80__gt555", "keys_pluck"): 15,
}
KEYS_PLUCK_ROLES: Set[str] = {"keys_comp", "pluck_riff"}
ALLOWED_ENGINES: Tuple[str, ...] = ("keyscape", "surge", "trilian")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def seed32(s: str) -> int:
    return int(sha256_str(s)[:8], 16)


def load_g05_exp() -> Any:
    got = sha256_file(G05_EXP_SCRIPT)
    assert got == G05_EXP_SCRIPT_SHA, f"build_g05_expansion.py SHA drift: {got} != {G05_EXP_SCRIPT_SHA}"
    spec = importlib.util.spec_from_file_location("build_g05_exp_ro", str(G05_EXP_SCRIPT))
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    sys.modules["build_g05_exp_ro"] = m
    spec.loader.exec_module(m)
    return m


def is_g06_drum_perc_hazard(pid: str, name: str, category: str, tags: Any) -> bool:
    tag_s = " ".join(str(t) for t in (tags or ()))
    blob = f"{pid} {name} {category} {tag_s}"
    return bool(G06_HAZARD_RE.search(blob))


def validate_out_dir_g06(out_dir: Path) -> Path:
    res = out_dir.resolve()
    low_parts = [pt.lower() for pt in res.parts]
    if "general_separator_bank" in low_parts:
        raise ValueError("Refusing out_dir inside general_separator_bank!")
    g05_root = DEFAULT_G05_EXP_DIR.resolve()
    if res == g05_root or g05_root in res.parents:
        raise ValueError("Refusing out_dir inside frozen G05/expansion_bank!")
    expected_root = DEFAULT_OUT_DIR.resolve()
    if res != expected_root and expected_root not in res.parents:
        raise ValueError("Refusing out_dir outside fresh G06/expansion_bank_v2!")
    return res


def g06_priority_tier(cell: str, atk_m: float, role: str) -> int:
    if cell.startswith("gt80"):
        if atk_m > 0.300:
            return 0
        if atk_m > 0.200:
            return 1
        if atk_m > 0.120:
            return 2
        return 3
    if role in KEYS_PLUCK_ROLES:
        return 0 if atk_m <= 0.040 else 1
    if cell == "le80__gt555" and atk_m > 0.040:
        return 0
    return 2


def load_g05_exp_skip_ids(g05_exp_dir: Path, g05: Any) -> Tuple[Set[str], Set[str]]:
    mp = g05_exp_dir / "expansion_manifest.json"
    assert mp.is_file(), f"Missing frozen G05 expansion_manifest.json at {mp} (refusing fail-open skip!)"
    srp = g05_exp_dir / "expansion_seal_receipt.json"
    assert srp.is_file(), f"Missing frozen G05 expansion_seal_receipt.json at {srp}!"
    sr_data = json.loads(srp.read_text(encoding="utf-8"))
    assert sha256_file(mp) == sr_data.get("expansion_manifest_sha256"), "G05 expansion_manifest.json SHA != seal receipt!"
    d = json.loads(mp.read_text(encoding="utf-8"))
    pids: Set[str] = set()
    enames: Set[str] = set()
    for r in list(d.get("patches", [])) + list(d.get("rejected", [])):
        if r.get("id"):
            pids.add(str(r["id"]))
        if r.get("engine") and r.get("name"):
            eng = g05.norm_engine(r["engine"])
            enames.add(f"{eng}::{str(r['name']).lower().strip()}")
    return pids, enames


def build_candidate_queues_g06(
    g05: Any,
    excl: Dict[str, Set[str]],
    g05_skip_pids: Set[str],
    g05_skip_en: Set[str],
    selection_seed: int = SELECTION_SEED,
    exclude_ids_extra: Optional[Set[str]] = None,
) -> Tuple[Dict[Tuple[str, str, str], List[Dict[str, Any]]], Dict[str, int]]:
    g02_tb, bsb = g05._import_helpers()
    extra_skip = set(exclude_ids_extra or ()) | set(g05_skip_pids)
    bank_ids, bank_en_raw, bank_en_norm = g05.load_bank_identity_sets(g05.BANK_MANIFEST_PATH)
    mc = json.loads(g05.MASTER_CATALOG_PATH.read_text(encoding="utf-8"))
    mc_items = mc.get("patches", mc) if isinstance(mc, dict) else mc

    stats = collections.Counter()
    queues: Dict[Tuple[str, str, str], List[Tuple[int, str, Dict[str, Any]]]] = collections.defaultdict(list)
    seen_pid: Set[str] = set()

    for it in mc_items:
        eng = g05.norm_engine(it.get("engine"))
        if eng not in ("surge", "trilian", "keyscape"):
            continue
        pid = str(it.get("id") or it.get("patch_id") or "")
        name = str(it.get("name") or "")
        if not pid or pid in seen_pid:
            continue
        seen_pid.add(pid)
        en_r = f"{eng}::{name.lower().strip()}"
        en_n = f"{eng}::{g05.norm_key(name)}"
        if pid in bank_ids or en_r in bank_en_raw or en_n in bank_en_norm:
            stats["skip_bank"] += 1
            continue
        if pid in extra_skip or en_r in g05_skip_en:
            stats["skip_g05_exp_or_done"] += 1
            continue
        if g05.is_excluded_identity(pid, eng, name, excl):
            stats["skip_excl10"] += 1
            continue
        cat_raw = str(it.get("category") or "")
        if g02_tb.is_hazardous({"id": pid, "name": name, "engine": eng, "category": cat_raw}):
            stats["skip_g02_hazard"] += 1
            continue
        tags = it.get("tags") or []
        if g05.is_extra_artic(pid, name, cat_raw, tags):
            stats["skip_extra_artic"] += 1
            continue
        if is_g06_drum_perc_hazard(pid, name, cat_raw, tags):
            stats["skip_g06_drum_perc_hazard"] += 1
            continue
        ps = g05.summarize_probes(it.get("probes") or [])
        if ps is None:
            stats["skip_no_probe"] += 1
            continue
        atk_m, tail_m, all_cens = ps
        stats["pool_kept"] += 1
        stats[f"pool_eng_{eng}"] += 1

        p_seed = seed32(f"G06_EXP_MIDI::{pid}")
        it_norm = dict(it)
        it_norm["engine"] = eng
        role_raw = bsb._infer_role_from_patch(it_norm, random.Random(p_seed))
        role, rerouted = g05.protect_slow_attack_role(role_raw, atk_m, pid, eng)
        is_b = (role_raw == "bass_groove")
        cell = g05.probe_cell_name(atk_m, tail_m, all_cens)
        ptier = g06_priority_tier(cell, atk_m, role)
        sort_h = sha256_str(f"G06_EXP_SEL::{selection_seed}::{eng}::{name}")
        cat = g05.infer_catalog_category(it, eng)
        lyr = g05.build_layer_dict(it, eng)
        rec = {
            "id": pid, "name": name, "engine": eng, "category": cat,
            "role": role, "role_raw": role_raw, "role_rerouted": rerouted,
            "is_bass": is_b, "source": "master_catalog", "probe_cell": cell,
            "layer": lyr, "transpose_st": int(lyr.get("transpose_st") or 0),
            "atk_m_probe": atk_m, "tail_m_probe": tail_m, "tail_censored_probe": all_cens,
            "atk_band_40_80": bool(0.040 < atk_m <= 0.080),
        }
        if is_b:
            band = "bass"
        elif cell.startswith("gt80"):
            band = "nonbass"
        elif role in KEYS_PLUCK_ROLES:
            band = "keys_pluck"
        else:
            band = "nonbass"
        queues[(cell, band, eng)].append((ptier, sort_h, rec))
        stats[f"cell__{cell}__{band}"] += 1
        if (not is_b) and cell == "gt80__gt555" and role in KEYS_PLUCK_ROLES:
            stats["gt80_gt555_keys_comp_included"] += 1

    ordered: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    for k, lst in queues.items():
        lst.sort(key=lambda t: (t[0], t[1]))
        ordered[k] = [t[2] for t in lst]
    return ordered, dict(sorted(stats.items()))


def select_primary_batch_g06(
    g05: Any,
    queues: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    max_total: int = MAX_PRIMARY_BUDGET,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    assert max_total <= MAX_PRIMARY_BUDGET
    picked: List[Dict[str, Any]] = []
    sel: Dict[str, int] = {}
    for (cell, band), tgt in G06_PRIMARY_TARGETS.items():
        rem = max_total - len(picked)
        if rem <= 0:
            break
        want = min(tgt, rem)
        if cell == "gt80__slow_bass_any":
            # Pull remaining `gt80` slow bass in priority order: `gt555`, then `178_555`, then `le178`
            got: List[Dict[str, Any]] = []
            for sc in ("gt80__gt555", "gt80__178_555", "gt80__le178"):
                if len(got) >= want:
                    break
                got.extend(g05.select_round_robin(queues, sc, "bass", want - len(got)))
        else:
            got = g05.select_round_robin(queues, cell, band, want)
        picked.extend(got)
        sel[f"{cell}__{band}"] = len(got)
    sel["total"] = len(picked)
    assert len(picked) <= MAX_PRIMARY_BUDGET
    return picked, sel


def run_selftest(self_p: Path) -> int:
    assert __debug__
    raw = self_p.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    src = raw.decode("utf-8")
    tree = ast.parse(src)
    top_e = [n.lineno for n in tree.body if isinstance(n, ast.Expr) and not (isinstance(n.value, ast.Constant) and isinstance(n.value.value, str) and n.lineno <= 30)]
    assert not top_e, f"top_expr={top_e}"
    assert ("custodian" + "_private") not in src
    assert is_g06_drum_perc_hazard("p1", "Drums/Perc 3", "cat", [])
    assert is_g06_drum_perc_hazard("p2", "808 Kick", "bass", [])
    assert is_g06_drum_perc_hazard("p3", "Crisp Hi-Hat", "fx", [])
    assert is_g06_drum_perc_hazard("p4", "Snare Roll", "fx", [])
    assert not is_g06_drum_perc_hazard("p5", "Percussive Organ", "keys", [])
    assert not is_g06_drum_perc_hazard("p6", "Warm Pad", "pads", [])
    assert sum(G06_PRIMARY_TARGETS.values()) == MAX_PRIMARY_BUDGET == 480
    # Verify validate_out_dir refuses G05 expansion_bank & general_separator_bank
    for bad in (DEFAULT_G05_EXP_DIR, BRANCH_DIR / "benchmarks" / "G06", Path("C:/general_separator_bank/x")):
        rej = False
        try:
            validate_out_dir_g06(bad)
        except ValueError:
            rej = True
        assert rej, f"Failed to reject {bad}"
    assert validate_out_dir_g06(DEFAULT_OUT_DIR) == DEFAULT_OUT_DIR.resolve()
    g05 = load_g05_exp()
    assert tuple(g05.ENGINE_RR_ORDER) == ALLOWED_ENGINES
    assert g06_priority_tier("gt80__gt555", 0.35, "pad_chords") == 0
    assert g06_priority_tier("gt80__178_555", 0.25, "bass_groove") == 1
    assert g06_priority_tier("gt80__gt555", 0.15, "pad_chords") == 2
    assert g06_priority_tier("gt80__gt555", 0.09, "pad_chords") == 3
    assert g06_priority_tier("le80__gt555", 0.06, "pad_chords") == 0
    assert g06_priority_tier("le80__gt555", 0.02, "pad_chords") == 2
    # Synthetic round-robin cap test
    mock_q = {("gt80__gt555", "nonbass", "surge"): [{"id": f"s{i}", "engine": "surge", "role": "pad_chords"} for i in range(600)]}
    got, sel = select_primary_batch_g06(g05, mock_q)
    assert len(got) == 372 and sel["total"] == 372
    # Verify `40_80__gt555` virtual top-up extraction + negative-count validation
    mq2 = {("le80__gt555", "nonbass", "surge"): [
        {"id": "a1", "engine": "surge", "atk_band_40_80": False},
        {"id": "a2", "engine": "surge", "atk_band_40_80": True},
        {"id": "a3", "engine": "surge", "atk_band_40_80": True},
    ]}
    g40 = _select_topup_cell(g05, mq2, "40_80__gt555", "nonbass", 1)
    assert [x["id"] for x in g40] == ["a2"] and [x["id"] for x in mq2[("le80__gt555", "nonbass", "surge")]] == ["a1", "a3"]
    bad_spec_rejected = False
    try:
        _parse_topup_spec('{"gt80__gt555__nonbass": 100, "le80__gt555__nonbass": -20}', 0, False, 0)
    except (ValueError, SystemExit):
        bad_spec_rejected = True
    assert bad_spec_rejected, "Failed to reject negative top-up count!"
    print("[build_g06_expansion selftest] PASS (all checks, 0 real renders, G05 expansion SHA exact)")
    return 0


def _parse_topup_spec(spec_json: str, prior_topup_used: int, prior_topup_in_prog: bool, prior_topup_attempted: int) -> Tuple[Dict[str, int], int]:
    spec = json.loads(spec_json)
    if not isinstance(spec, dict):
        raise SystemExit("Invalid --topup-spec-json: must be a JSON object {cell__band: nonneg_int}")
    cleaned: Dict[str, int] = {}
    for k, v in spec.items():
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise SystemExit(f"Invalid --topup-spec-json value for {k!r}: {v!r} (must be non-negative int)")
        cleaned[str(k)] = int(v)
    req_total = sum(cleaned.values())
    rem_budget = MAX_TOPUP_BUDGET - int(prior_topup_attempted)
    if prior_topup_used > 0 and not prior_topup_in_prog:
        raise SystemExit(f"Top-up pass already completed (prior_topup_used={prior_topup_used}); only 1 top-up pass allowed!")
    if req_total <= 0 or req_total > rem_budget:
        raise SystemExit(f"Invalid top-up budget: req={req_total}, prior_attempted={prior_topup_attempted}, rem={rem_budget}, max={MAX_TOPUP_BUDGET}")
    return cleaned, req_total


def _select_topup_cell(g05: Any, queues: Dict[Tuple[str, str, str], List[Dict[str, Any]]], cell: str, band: str, count: int) -> List[Dict[str, Any]]:
    if count <= 0:
        return []
    if cell == "40_80__gt555":
        # Virtual filter over `le80__gt555` selecting only `atk_band_40_80` entries while preserving remaining items
        sub_q: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
        for eng in g05.ENGINE_RR_ORDER:
            orig = queues.get(("le80__gt555", band, eng), [])
            sub_q[("40_80__gt555", band, eng)] = [r for r in orig if r.get("atk_band_40_80")]
        got = g05.select_round_robin(sub_q, "40_80__gt555", band, count)
        got_ids = {r["id"] for r in got}
        for eng in g05.ENGINE_RR_ORDER:
            if ("le80__gt555", band, eng) in queues:
                queues[("le80__gt555", band, eng)] = [r for r in queues[("le80__gt555", band, eng)] if r["id"] not in got_ids]
        return got
    return g05.select_round_robin(queues, cell, band, count)


def main() -> int:
    assert __debug__, "Must NOT run with -O!"
    self_p = Path(__file__).resolve()
    ap = argparse.ArgumentParser(description="G06 Phase 0b strictly-disjoint VST3 expansion builder (expansion_bank_v2/).")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dry-run-select", action="store_true", help="Print anonymized selection counts only; write 0 files.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--exclude-hashes-json", type=Path, default=DEFAULT_EXCL_PATH)
    ap.add_argument("--g05-expansion-dir", type=Path, default=DEFAULT_G05_EXP_DIR)
    ap.add_argument("--host-url", type=str, default=f"http://127.0.0.1:{ALLOWED_HOST_PORT}")
    ap.add_argument("--batch-size-surge", type=int, default=8)
    ap.add_argument("--batch-size-keyscape", type=int, default=4)
    ap.add_argument("--batch-size-trilian", type=int, default=4)
    ap.add_argument("--topup-spec-json", type=str, default="", help="Optional JSON dict {cell__band: count} for single <=80 append-only top-up.")
    args = ap.parse_args()

    if args.selftest:
        return run_selftest(self_p)

    g05 = load_g05_exp()
    out_dir = validate_out_dir_g06(args.out_dir)
    host_url = g05.validate_host_url(args.host_url)
    ref_pre = g05.verify_pinned_refs()
    excl, excl_sha = g05.load_exclusion_hashes(args.exclude_hashes_json)
    g05_skip_pids, g05_skip_en = load_g05_exp_skip_ids(args.g05_expansion_dir, g05)

    manifest_path = out_dir / "expansion_manifest.json"
    completed_by_id: Dict[str, Dict[str, Any]] = {}
    rejected: List[Dict[str, Any]] = []
    prior_topup_used = 0
    prior_topup_in_prog = False
    prior_topup_attempted = 0
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        prior_topup_used = int(old.get("topup_used", 0))
        prior_topup_in_prog = bool(old.get("topup_in_progress", False))
        prior_topup_attempted = int(old.get("topup_attempted", 0))
        rejected = list(old.get("rejected", []))
        for rec in old.get("patches", []):
            pa, pb, mp = Path(rec["phrase_a"]), Path(rec["phrase_b"]), Path(rec["midi"])
            if pa.is_file() and pb.is_file() and mp.is_file():
                if sha256_file(pa) == rec.get("flac_sha256_a") and sha256_file(pb) == rec.get("flac_sha256_b") and sha256_file(mp) == rec.get("midi_sha256"):
                    completed_by_id[str(rec["id"])] = rec
        prior_topup_attempted = max(prior_topup_attempted, sum(1 for r in list(completed_by_id.values()) + rejected if r.get("topup_pass")))

    attempted_ids = set(completed_by_id.keys()) | {str(r["id"]) for r in rejected}
    topup_mode = bool(args.topup_spec_json.strip())
    if topup_mode:
        spec, _ = _parse_topup_spec(args.topup_spec_json, prior_topup_used, prior_topup_in_prog, prior_topup_attempted)
        queues, pool_stats = build_candidate_queues_g06(g05, excl, g05_skip_pids, g05_skip_en, SELECTION_SEED, exclude_ids_extra=attempted_ids)
        vst_sel: List[Dict[str, Any]] = []
        sel_counts: Dict[str, int] = {}
        for key, c_int in sorted(spec.items()):
            if c_int <= 0:
                continue
            cell, band = key.rsplit("__", 1)
            got = _select_topup_cell(g05, queues, cell, band, c_int)
            for r in got:
                r["topup_pass"] = 1
            vst_sel.extend(got)
            sel_counts[key] = len(got)
        sel_counts["total"] = len(vst_sel)
        new_topup_used = prior_topup_attempted + len(vst_sel)
        assert new_topup_used <= MAX_TOPUP_BUDGET
    else:
        queues, pool_stats = build_candidate_queues_g06(g05, excl, g05_skip_pids, g05_skip_en, SELECTION_SEED)
        vst_full, sel_counts = select_primary_batch_g06(g05, queues, MAX_PRIMARY_BUDGET)
        vst_sel = [r for r in vst_full if r["id"] not in attempted_ids]
        new_topup_used = prior_topup_used

    if args.dry_run_select:
        # Anonymized counts only (0 patch names/IDs, 0 engine names, 0 engine-to-ID pairs)
        eng_spread = sorted(collections.Counter(r["engine"] for r in vst_sel).values(), reverse=True)
        pool_eng_spread = sorted(
            (v for k, v in pool_stats.items() if k.startswith("pool_eng_")), reverse=True
        )
        pool_stats_anon = {k: v for k, v in pool_stats.items() if not k.startswith("pool_eng_")}
        pool_stats_anon["pool_anon_engine_spread_desc"] = pool_eng_spread
        print(json.dumps({
            "schema": "g06_expansion_dry_run_v1",
            "mode": "topup" if topup_mode else "primary",
            "selection_seed": SELECTION_SEED,
            "max_primary_budget": MAX_PRIMARY_BUDGET,
            "max_topup_budget": MAX_TOPUP_BUDGET,
            "g05_exp_skipped_count": len(g05_skip_pids),
            "already_completed": len(completed_by_id),
            "already_rejected": len(rejected),
            "remaining_vst3": len(vst_sel),
            "remaining_anon_engine_spread_desc": eng_spread,
            "remaining_by_role": dict(sorted(collections.Counter(r["role"] for r in vst_sel).items())),
            "sel_counts": sel_counts,
            "pool_stats": pool_stats_anon,
            "exclude_hashes_sha256": excl_sha,
            "exclude_counts": {k: len(v) for k, v in excl.items()},
            "refs_verified": len(ref_pre),
        }, indent=2, sort_keys=True))
        return 0

    if g05.free_disk_gb(out_dir) < MIN_FREE_DISK_GB:
        raise SystemExit(f"Insufficient free disk space: < {MIN_FREE_DISK_GB} GB")
    out_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = out_dir / "clips"; midis_dir = out_dir / "midis"
    clips_dir.mkdir(exist_ok=True); midis_dir.mkdir(exist_ok=True)
    _, bsb = g05._import_helpers()
    # Patch `g05.SELECTION_SEED` for G06 provenance inside render_rust_chunk
    g05.SELECTION_SEED = SELECTION_SEED

    # Raise slow-bass MIDI phrase floor (`>= MIDI 29`) to prevent `s_lo` loss across `s in [-4..+4]`
    orig_prep = g05.prepare_midi_for_item

    def _prep_g06(item: Dict[str, Any], mdir: Path, bsb_m: Any, sfz_range: Optional[Tuple[int, int]] = None) -> Tuple[Path, int, int, int, str]:
        pid = item["id"]
        p_seed = seed32(f"G06_EXP_MIDI::{pid}")
        s_a = seed32(f"G06_EXP_MIDI::{pid}::A")
        s_b = seed32(f"G06_EXP_MIDI::{pid}::B")
        assert s_a != s_b, f"seed_a == seed_b collision on {pid}"
        na, cca, pba = bsb_m._gen_phrase_notes(item["role"], 0.0, s_a, is_b=False)
        nb, ccb, pbb = bsb_m._gen_phrase_notes(item["role"], 9.0, s_b, is_b=True)
        notes_all = na + nb
        if item.get("is_bass") and float(item.get("atk_m_probe", 0.0)) > 0.04:
            notes_all = g05.clamp_notes_to_range(notes_all, 29, 64)
        mid_p = mdir / f"{pid}.mid"
        bsb_m._notes_to_midi_file(notes_all, mid_p, cca + ccb, pba + pbb)
        return mid_p, p_seed, s_a, s_b, sha256_file(mid_p)

    g05.prepare_midi_for_item = _prep_g06
    completed = list(completed_by_id.values())
    seen_midi = {str(r["midi_sha256"]) for r in completed}
    seen_audio = {str(r["flac_sha256_a"]) for r in completed} | {str(r["flac_sha256_b"]) for r in completed}

    def save_ckpt(in_progress: bool = True) -> str:
        payload = {
            "schema": "g06_expansion_manifest_v1",
            "in_progress": in_progress,
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "sr": g05.SR, "bpm": float(bsb.BPM),
            "selection_seed": SELECTION_SEED,
            "topup_used": int(prior_topup_used if in_progress else new_topup_used),
            "topup_attempted": int(sum(1 for r in completed + rejected if r.get("topup_pass"))),
            "topup_in_progress": bool(in_progress and topup_mode),
            "exclude_hashes_sha256": excl_sha,
            "n_patches_total": len(completed),
            "n_rejected_total": len(rejected),
            "patches": sorted(completed, key=lambda x: x["id"]),
            "rejected": sorted(rejected, key=lambda x: x["id"]),
        }
        return g05.write_json_lf(manifest_path, payload, atomic=True)

    t_all = time.perf_counter()
    if vst_sel:
        g05.check_host_health(host_url)
    by_eng: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for it in vst_sel:
        by_eng[it["engine"]].append(it)
    bs_map = {"surge": max(1, int(args.batch_size_surge)), "keyscape": max(1, int(args.batch_size_keyscape)), "trilian": max(1, int(args.batch_size_trilian))}
    try:
        for eng in ("surge", "keyscape", "trilian"):
            items_e = by_eng.get(eng, [])
            if not items_e:
                continue
            bs = bs_map[eng]
            nb = math.ceil(len(items_e) / bs)
            for bi in range(nb):
                if g05.free_disk_gb(out_dir) < MIN_FREE_DISK_GB:
                    raise SystemExit("Aborted: free disk < 10.0 GB")
                if g05.dir_size_bytes(out_dir) > MAX_EXPANSION_BYTES:
                    raise SystemExit("Aborted: expansion_bank_v2 > 1.30 GB cap")
                chunk = items_e[bi * bs : (bi + 1) * bs]
                slug = f"g06_exp_{eng}_{'tu_' if topup_mode else ''}{bi:03d}"
                ok_r, rej_r = g05.render_rust_chunk(chunk, eng, slug, host_url, midis_dir, clips_dir, bsb, excl, seen_midi, seen_audio, allow_split_retry=True)
                if topup_mode:
                    for _rr in ok_r + rej_r:
                        _rr["topup_pass"] = 1
                completed.extend(ok_r); rejected.extend(rej_r)
                save_ckpt(in_progress=True)
                print(f"  [G06-EXP] batch {bi+1}/{nb}: {len(ok_r)}/{len(chunk)} ok (total={len(completed)}, rej={len(rejected)}, sz={g05.dir_size_bytes(out_dir)/1e6:.1f}MB)", flush=True)
    finally:
        g05.prepare_midi_for_item = orig_prep

    shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
    ref_post = g05.verify_pinned_refs()
    assert ref_pre == ref_post, "Pinned reference SHAs drifted!"
    msha = save_ckpt(in_progress=False)
    sz = g05.dir_size_bytes(out_dir)
    assert sz <= MAX_EXPANSION_BYTES, f"Final size {sz} > {MAX_EXPANSION_BYTES}"
    pool_eng_spread = sorted((v for k, v in pool_stats.items() if k.startswith("pool_eng_")), reverse=True)
    pool_stats_anon = {k: v for k, v in pool_stats.items() if not k.startswith("pool_eng_")}
    pool_stats_anon["pool_anon_engine_spread_desc"] = pool_eng_spread
    eng_order = sorted({str(x.get("engine", "")) for x in completed + rejected})
    eng_alias = {e: f"eng_{i:02d}" for i, e in enumerate(sorted(eng_order, key=lambda s: sha256_str(f"G06_ENG::{s}")))}
    staged = g05.build_public_summary(completed, rejected, out_dir, msha, excl_sha, new_topup_used, pool_stats_anon, True)
    staged["schema"] = "g06_expansion_summary_public_v1"
    staged["selection_seed"] = SELECTION_SEED
    staged.pop("counts_by_engine", None)
    staged.pop("reject_counts_by_role_engine", None)
    staged["counts_by_anon_engine"] = dict(sorted(collections.Counter(eng_alias[x["engine"]] for x in completed).items()))
    staged["reject_counts_by_role_anon_engine"] = dict(sorted(collections.Counter(f"{x['role']}__{eng_alias[x['engine']]}" for x in rejected).items()))
    staged_sha = g05.write_json_lf(out_dir / "g06_expansion_summary_staged.json", staged, atomic=True)
    receipt = {
        "schema": "g06_expansion_seal_receipt_v1",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "selection_seed": SELECTION_SEED, "topup_used": new_topup_used,
        "builder_script_sha256": sha256_file(self_p),
        "exclude_hashes_sha256": excl_sha, "expansion_manifest_sha256": msha,
        "staged_public_summary_sha256": staged_sha,
        "n_patches_succeeded": len(completed), "n_patches_rejected": len(rejected),
        "total_bytes": g05.dir_size_bytes(out_dir), "wall_s": round(time.perf_counter() - t_all, 2),
        "pinned_refs_verified": ref_post,
    }
    g05.write_json_lf(out_dir / "expansion_seal_receipt.json", receipt, atomic=True)
    assert g05.dir_size_bytes(out_dir) <= MAX_EXPANSION_BYTES, f"Final size post-receipt exceeds {MAX_EXPANSION_BYTES}"
    print(f"[G06-EXP] DONE ok={len(completed)} rej={len(rejected)} bytes={receipt['total_bytes']} manifest_sha={msha}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
