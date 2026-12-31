#!/usr/bin/env python3
"""G05 Phase 0a-1: Strictly-disjoint multi-VST + CC0 SFZ pool expansion builder.

Authority:
  - benchmarks/G05/G05_POOL_EXPANSION_PLAN.md v1.1 (e8c286e9...)
  - benchmarks/G05/G05_CONTRACT.md v1.1 (74fc4e11...)
  - DIRECTOR_LOG.md Entry 073 (D-E073-2, O2, O3, O9)

Custody & isolation invariants:
  - Strictly executed by @custodian for live renders; writes ONLY inside
    R71-Branch-G/branch/custodian_private/G05/expansion_bank/.
  - NEVER modifies general_separator_bank/bank_manifest.json or any pinned ref.
  - NEVER prints patch names, patch IDs, or private filenames to stdout/stderr.
  - Strictly connects ONLY to isolated http://127.0.0.1:8787 for Rust VST3.
  - Enforces 8-split 4-key exclusion (exclude_hashes_g05.json) on ALL sources
    and +665 bank_manifest.json exclusion strictly on Source 1 (master_catalog).
  - Runs all raw sanity checks BEFORE normalization/FLAC write (PCM_24 FLAC with
    exact float raw_peak_a/b & raw_rms_db_a/b reversible gain provenance).
  - Enforces pb_range=0.0, stripped pitchwheel events, and declared lokey..hikey
    octave-folding on all 13 kept VSCO2-CE sustained SFZs (O9).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import mido
import numpy as np
import soundfile as sf

assert __debug__, "build_g05_expansion.py must run without Python -O optimization"

BRANCH_DIR = Path(__file__).resolve().parents[2]
DOT_DIR = BRANCH_DIR.parent.parent
SOUL_DIR = DOT_DIR / "soul-midi-pipeline"
AGENT_DIR = DOT_DIR / "agent-sound-search"
HOST_DIR = DOT_DIR / "stem-desk-host"
PRIV_NAME = "custodian_" + "private"

MASTER_CATALOG_PATH = AGENT_DIR / "master_catalog.json"
BANK_MANIFEST_PATH = SOUL_DIR / "models" / "general_separator_bank" / "bank_manifest.json"
SOUNDFONTS_DIR = SOUL_DIR / "soundfonts"
DEFAULT_OUT_DIR = BRANCH_DIR / PRIV_NAME / "G05" / "expansion_bank"
DEFAULT_EXCL_PATH = BRANCH_DIR / PRIV_NAME / "G05" / "exclude_hashes_g05.json"

SR = 44100
DUR_FULL_S = 18.0
MIN_FULL_SAMPLES = int(17.0 * SR)  # 749,700 (exact phrase_b end [9.0, 17.0) s)
NORM_TARGET_PEAK = 0.708
SELECTION_SEED = 20260500
MAX_TOPUP_BUDGET = 80
MAX_EXPANSION_BYTES = 950_000_000  # 0.95 GB hard cap (Plan v1.1 §4.4)
MIN_FREE_DISK_GB = 10.0
ALLOWED_HOST_PORT = 8787
FILTER_HPF_HZ = 25.0
FILTER_LPF_HZ = 19500.0
FILTER_STAGES = 2  # O2: match build_synth_bank.py:L912-919

PINNED_REF_SHAS: Dict[Path, Tuple[int, str]] = {
    MASTER_CATALOG_PATH: (
        37887535,
        "e4b962ee2381edf25649a765dac94082a66cea84220cf3696a0ad4e6f6a8a5eb",
    ),
    BANK_MANIFEST_PATH: (
        993253,
        "5914f562483c5e64caac9f7d81ffd1e8c3813cff85d36ce44ddb62aef68e4cf5",
    ),
    SOUL_DIR / "general_separator" / "build_synth_bank.py": (
        50264,
        "80b8396fe9aad2ee8d801bb93b5331adf6a40e7b881308c6331c6b7f984130a9",
    ),
    AGENT_DIR / "sfz_melodic_engine.py": (
        17652,
        "5118ae8cb2b7bc3c8485996bf4b3980bf9fe1189159c13c71e82de5fe7aedf71",
    ),
    AGENT_DIR / "vst_host.py": (
        90967,
        "4d4d44f23f61da1b1be5333e9a7370be5d5a2141488c5653c815456bae9fd87c",
    ),
    HOST_DIR / "target" / "release" / "stem-desk-host.exe": (
        2177024,
        "97924330a8fd9f860db99ee385c2106fde6de0bafdce49d45c438ffb5be29139",
    ),
    BRANCH_DIR / "custodian_tools" / "audit_g02_dev_patch_octaves.py": (
        24510,
        "e4ffc12b0767977496ae4e0f0081a83ea3b07376e15ec9288feb022429d3215d",
    ),
}

# Fallback path lookup if audit_g02_dev_patch_octaves.py is under benchmarks/G02
def _resolve_pinned_refs() -> Dict[Path, Tuple[int, str]]:
    out: Dict[Path, Tuple[int, str]] = {}
    for p, spec in PINNED_REF_SHAS.items():
        if p.is_file():
            out[p] = spec
        else:
            alt = BRANCH_DIR / "benchmarks" / "G02" / p.name
            out[alt if alt.is_file() else p] = spec
    return out


EXTRA_ARTIC = ("tremolo", "trill", "pizz", "fall", "doit", "reverse", "riser", "sfx")

# Plan v1.1 §2.1: 13 clean sustained max_stack=1 VSCO2-CE SFZs (rel -> role, bank_id, bank_name)
KEPT_SFZ_SPECS: List[Tuple[str, str, str, str]] = [
    ("vsco2-ce-brass/FHornMute.sfz", "melodic_lead", "sfz__vsco2-ce-brass__fhornmute", "vsco2-ce-brass/FHornMute"),
    ("vsco2-ce-brass/FHornSus.sfz", "melodic_lead", "sfz__vsco2-ce-brass__fhornsus", "vsco2-ce-brass/FHornSus"),
    ("vsco2-ce-brass/TromboneSus.sfz", "melodic_lead", "sfz__vsco2-ce-brass__trombonesus", "vsco2-ce-brass/TromboneSus"),
    ("vsco2-ce-brass/TromboneVib.sfz", "melodic_lead", "sfz__vsco2-ce-brass__trombonevib", "vsco2-ce-brass/TromboneVib"),
    ("vsco2-ce-brass/TrumpetHarmonMuteSus.sfz", "melodic_lead", "sfz__vsco2-ce-brass__trumpetharmonmutesus", "vsco2-ce-brass/TrumpetHarmonMuteSus"),
    ("vsco2-ce-brass/TrumpetStraightMuteSus.sfz", "melodic_lead", "sfz__vsco2-ce-brass__trumpetstraightmutesus", "vsco2-ce-brass/TrumpetStraightMuteSus"),
    ("vsco2-ce-brass/TrumpetSus.sfz", "melodic_lead", "sfz__vsco2-ce-brass__trumpetsus", "vsco2-ce-brass/TrumpetSus"),
    ("vsco2-ce-brass/TrumpetSusVib.sfz", "melodic_lead", "sfz__vsco2-ce-brass__trumpetsusvib", "vsco2-ce-brass/TrumpetSusVib"),
    ("vsco2-ce-brass/TubaSus.sfz", "bass_groove", "sfz__vsco2-ce-brass__tubasus", "vsco2-ce-brass/TubaSus"),
    ("vsco2-ce-strings/CelloEnsSusVib.sfz", "pad_chords", "sfz__vsco2-ce-strings__celloenssusvib", "vsco2-ce-strings/CelloEnsSusVib"),
    ("vsco2-ce-strings/SViolinVib.sfz", "melodic_lead", "sfz__vsco2-ce-strings__sviolinvib", "vsco2-ce-strings/SViolinVib"),
    ("vsco2-ce-strings/ViolaEnsSusVib.sfz", "pad_chords", "sfz__vsco2-ce-strings__violaenssusvib", "vsco2-ce-strings/ViolaEnsSusVib"),
    ("vsco2-ce-strings/ViolinEnsSusVib.sfz", "pad_chords", "sfz__vsco2-ce-strings__violinenssusvib", "vsco2-ce-strings/ViolinEnsSusVib"),
]

EXCLUDED_SFZ_NAMES: Set[str] = {
    "FHornStac.sfz",
    "TromboneStac.sfz",
    "TubaStac.sfz",
    "TrumpetStac.sfz",
    "Tuba-KS.sfz",
    "VSCO2_Soul_Brass_Section.sfz",
    "VSCO2_Soul_Strings_Ensemble.sfz",
}

# Plan v1.1 §3.2 exact VST3 targets (sum = 387 = 158 bass + 229 nonbass; + 13 SFZ = 400)
CELL_TARGETS: Dict[str, Dict[str, int]] = {
    "gt80__le178": {"bass": 35, "nonbass": 25},
    "gt80__178_555": {"bass": 27, "nonbass": 38},
    "gt80__gt555": {"bass": 30, "nonbass": 60},
    "le80__le178": {"bass": 36, "nonbass": 56},
    "le80__178_555": {"bass": 20, "nonbass": 30},
    "le80__gt555": {"bass": 10, "nonbass": 20},
}

ENGINE_RR_ORDER = ("keyscape", "surge", "trilian")
SLOW_ALLOWED_NONBASS_ROLES = ("pad_chords", "melodic_lead", "keys_comp", "brass_stabs")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_lf(p: Path, obj: Any, *, atomic: bool = True) -> str:
    """Write deterministic UTF-8 LF JSON (avoiding Windows CRLF drift) and return disk sha256."""
    data = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    p.parent.mkdir(parents=True, exist_ok=True)
    if atomic:
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, p)
    else:
        p.write_bytes(data)
    return sha256_file(p)


def seed32(tag: str) -> int:
    return int(sha256_str(tag)[:8], 16)


def norm_engine(e: Any) -> str:
    el = str(e or "").strip().lower()
    if el in ("surge xt", "surge"):
        return "surge"
    if el in ("tal-noisemaker", "tal noisemaker", "tal"):
        return "tal"
    if el in ("vsco2-ce", "sfz"):
        return "sfz"
    return el


def norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s or "").lower()).strip("_")


def verify_pinned_refs() -> Dict[str, Dict[str, Any]]:
    refs = _resolve_pinned_refs()
    rec: Dict[str, Dict[str, Any]] = {}
    for p, (exp_sz, exp_sha) in sorted(refs.items(), key=lambda kv: str(kv[0])):
        if not p.is_file():
            raise RuntimeError(f"Missing pinned reference file: {p.name}")
        sz = p.stat().st_size
        got = sha256_file(p)
        if sz != exp_sz or got != exp_sha:
            raise RuntimeError(
                f"Pinned ref mismatch for {p.name}: got ({sz}, {got}) != expected ({exp_sz}, {exp_sha})"
            )
        rec[p.name] = {"bytes": sz, "sha256": got}
    return rec


def load_exclusion_hashes(excl_path: Path) -> Tuple[Dict[str, Set[str]], str]:
    if not excl_path.is_file():
        raise RuntimeError("Missing exclude_hashes_g05.json")
    raw = excl_path.read_text(encoding="utf-8")
    data = json.loads(raw)
    out: Dict[str, Set[str]] = {}
    for k in ("patch_id_sha256", "engine_name_sha256", "midi_sha256", "audio_sha256"):
        if k not in data or not isinstance(data[k], list):
            raise RuntimeError(f"Invalid exclude_hashes_g05.json: missing list key {k}")
        vals = set()
        for v in data[k]:
            sv = str(v).lower().strip()
            if not HEX64_RE.match(sv):
                raise RuntimeError(f"Non-64-hex entry inside exclude_hashes_g05.json[{k}]")
            vals.add(sv)
        out[k] = vals
    return out, sha256_file(excl_path)


def is_excluded_identity(pid: str, eng: str, name: str, excl: Dict[str, Set[str]]) -> bool:
    """Match build_g04_tier_b.py:L248 exact SHA-256 identity keys (#583)."""
    if sha256_str(pid) in excl["patch_id_sha256"]:
        return True
    en_raw = f"{eng}::{str(name).lower().strip()}"
    if sha256_str(en_raw) in excl["engine_name_sha256"]:
        return True
    return False


def validate_host_url(url: str) -> str:
    u = urllib.parse.urlparse(url)
    if u.scheme != "http" or u.hostname not in ("127.0.0.1", "localhost") or u.port != ALLOWED_HOST_PORT:
        raise ValueError(
            f"Refusing host_url={url!r}: must be strictly http://127.0.0.1:{ALLOWED_HOST_PORT} (WORKSPACE_ISOLATION.md)"
        )
    return f"http://127.0.0.1:{ALLOWED_HOST_PORT}"


def validate_out_dir(out_dir: Path) -> Path:
    res = out_dir.resolve()
    parts_low = [pt.lower() for pt in res.parts]
    if "general_separator_bank" in parts_low:
        raise ValueError("Refusing out_dir inside general_separator_bank!")
    expected_root = DEFAULT_OUT_DIR.resolve()
    if res != expected_root and expected_root not in res.parents:
        raise ValueError("Refusing out_dir outside R71-Branch-G/branch/custodian_private/G05/expansion_bank!")
    return res


def dir_size_bytes(d: Path) -> int:
    if not d.exists():
        return 0
    tot = 0
    for p in d.rglob("*"):
        if p.is_file():
            tot += p.stat().st_size
    return tot


def free_disk_gb(d: Path) -> float:
    tgt = d if d.exists() else d.parent
    while not tgt.exists() and tgt != tgt.parent:
        tgt = tgt.parent
    return shutil.disk_usage(str(tgt)).free / 1e9


def infer_catalog_category(entry: Dict[str, Any], eng: str) -> str:
    if eng == "surge":
        pstr = str(entry.get("surge_fxp") or "")
        parts = pstr.replace("\\", "/").split("/")
        return parts[-2].lower() if len(parts) >= 2 else "misc"
    if eng in ("keyscape", "trilian"):
        pstr = str(entry.get(f"{eng}_patch") or "")
        parts = pstr.replace("\\", "/").split("/")
        return parts[-2].lower() if len(parts) >= 2 else eng
    return str(entry.get("category") or eng).lower()


def build_layer_dict(entry: Dict[str, Any], eng: str) -> Dict[str, Any]:
    name = str(entry.get("name") or "")
    if eng == "surge":
        return {"engine": "surge", "patch": str(entry["surge_fxp"]), "name": name}
    if eng == "keyscape":
        return {
            "engine": "keyscape",
            "db": str(entry["keyscape_db"]),
            "patch": str(entry["keyscape_patch"]),
            "transpose_st": int(entry.get("transpose_st") or 0),
            "name": name,
        }
    if eng == "trilian":
        return {
            "engine": "trilian",
            "db": str(entry["trilian_db"]),
            "patch": str(entry["trilian_patch"]),
            "transpose_st": int(entry.get("transpose_st") or 0),
            "name": name,
        }
    raise ValueError(f"Unsupported catalog engine: {eng}")


def is_extra_artic(pid: str, name: str, cat: str, tags: Sequence[str]) -> bool:
    blob = f"{pid} {name} {cat} {' '.join(str(t) for t in (tags or ()))}".lower()
    return any(tok in blob for tok in EXTRA_ARTIC)


def summarize_probes(probes: Sequence[Dict[str, Any]]) -> Optional[Tuple[float, float, bool]]:
    """Aggregate strictly over chord == False single-note probes (Plan v1.1 §3.1)."""
    sp = [pr for pr in (probes or ()) if not pr.get("chord", False)]
    if not sp:
        return None
    atks = [float(pr["attack_s"]) for pr in sp if pr.get("attack_s") is not None]
    tails_nc = [
        float(pr["tail_s"])
        for pr in sp
        if pr.get("tail_s") is not None and not pr.get("tail_censored", False)
    ]
    tails_all = [float(pr["tail_s"]) for pr in sp if pr.get("tail_s") is not None]
    if not atks or not tails_all:
        return None
    atk_m = float(statistics.median(atks))
    all_cens = len(tails_nc) == 0
    tail_m = 999.0 if all_cens else float(statistics.median(tails_nc))
    return atk_m, tail_m, all_cens


def probe_cell_name(atk_m: float, tail_m: float, all_cens: bool) -> str:
    ab = "gt80" if atk_m > 0.080 else "le80"
    if all_cens or tail_m > 0.555:
        tb = "gt555"
    elif tail_m <= 0.178:
        tb = "le178"
    else:
        tb = "178_555"
    return f"{ab}__{tb}"


def priority_tier_for(cell: str, atk_m: float, role: str) -> int:
    if cell.startswith("gt80__"):
        return 0 if atk_m > 0.120 else 1
    if cell in ("le80__le178", "le80__178_555"):
        return 0 if atk_m <= 0.040 else 1
    if cell == "le80__gt555":
        return 0 if role in ("keys_comp", "pluck_riff", "melodic_lead", "brass_stabs") else 1
    return 1


def protect_slow_attack_role(role: str, atk_m: float, pid: str, eng: str) -> Tuple[str, bool]:
    if eng == "sfz":
        return role, False
    if atk_m > 0.040 and role in ("pluck_riff", "high_chime"):
        new_role = random.Random(seed32(f"G05_EXP_MIDI::{pid}")).choice(SLOW_ALLOWED_NONBASS_ROLES)
        return new_role, True
    return role, False


def clamp_notes_to_range(
    notes: Sequence[Tuple[float, float, int, int]],
    lokey: int,
    hikey: int,
) -> List[Tuple[float, float, int, int]]:
    """Octave-fold pitches into [lokey, hikey] and deduplicate overlapping identical pitches."""
    folded: List[Tuple[float, float, int, int]] = []
    for st, en, p, vel in notes:
        p2 = int(p)
        while p2 < lokey:
            p2 += 12
        while p2 > hikey:
            p2 -= 12
        p2 = max(lokey, min(hikey, p2))
        folded.append((float(st), float(en), p2, int(vel)))
    folded.sort(key=lambda x: (x[0], x[2]))
    out: List[Tuple[float, float, int, int]] = []
    last_by_pitch: Dict[int, Tuple[int, float, float]] = {}  # pitch -> (idx, st, en)
    for st, en, p, vel in folded:
        prev = last_by_pitch.get(p)
        if prev is not None:
            pi, pst, pen = prev
            if st - pst < 0.036:
                continue
            if pen > st - 0.004:
                new_pen = max(pst + 0.030, st - 0.004)
                out[pi] = (out[pi][0], new_pen, out[pi][2], out[pi][3])
        idx = len(out)
        out.append((st, en, p, vel))
        last_by_pitch[p] = (idx, st, en)
    return out


def has_consecutive_clip(y: np.ndarray, thresh: float = 0.9999, min_run: int = 3) -> bool:
    mask = np.abs(y) >= thresh
    if mask.ndim == 1:
        mask = mask[:, None]
    for ch in range(mask.shape[1]):
        col = mask[:, ch]
        if int(np.sum(col)) < min_run:
            continue
        # Run-length via convolution/diff
        padded = np.concatenate(([False], col, [False]))
        diffs = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diffs == 1)
        ends = np.flatnonzero(diffs == -1)
        if np.any((ends - starts) >= min_run):
            return True
    return False


def rms_db(x: np.ndarray) -> float:
    return float(20.0 * np.log10(math.sqrt(float(np.mean(x.astype(np.float64) ** 2))) + 1e-12))


def stereo_stats(ya: np.ndarray, yb: np.ndarray) -> Tuple[bool, bool, float]:
    cat = np.concatenate([ya.astype(np.float64), yb.astype(np.float64)], axis=0)
    left = cat[:, 0]
    right = cat[:, 1]
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    mid_r = math.sqrt(float(np.mean(mid * mid)))
    side_r = math.sqrt(float(np.mean(side * side)))
    s2m_db = float(20.0 * math.log10((side_r + 1e-12) / (mid_r + 1e-12)))
    max_diff = float(np.max(np.abs(left - right)))
    is_dm = bool(max_diff < 1e-6 or s2m_db < -60.0)
    return (not is_dm), is_dm, s2m_db


def check_and_save_pair(
    y_full_raw: np.ndarray,
    out_a: Path,
    out_b: Path,
    sr: int = SR,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Run all raw pre-normalization checks (O3), then write PCM_24 FLAC pair."""
    arr = np.asarray(y_full_raw, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=-1)
    elif arr.ndim == 2 and arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif arr.ndim != 2 or arr.shape[1] < 2:
        return False, "bad_shape", {}
    arr = arr[:, :2]

    if not bool(np.all(np.isfinite(arr))):
        return False, "non_finite", {}
    if arr.shape[0] < MIN_FULL_SAMPLES:
        return False, "short_len", {"n_samples": int(arr.shape[0])}
    if has_consecutive_clip(arr, thresh=0.9999, min_run=3):
        return False, "clipped", {}

    rdb_full = rms_db(arr)
    if rdb_full < -60.0:
        return False, "silent_full", {"raw_rms_db_full": rdb_full}

    ya = arr[: 8 * sr]
    yb = arr[9 * sr : 17 * sr]
    pre_b = arr[int(round(8.8 * sr)) : 9 * sr]

    pk_a = float(np.max(np.abs(ya)))
    pk_b = float(np.max(np.abs(yb)))
    rdb_a = rms_db(ya)
    rdb_b = rms_db(yb)
    rdb_pre_b = rms_db(pre_b)

    if pk_a < 1e-4 or pk_b < 1e-4:
        return False, "low_peak", {"raw_peak_a": pk_a, "raw_peak_b": pk_b}
    if rdb_a < -46.0 or rdb_b < -46.0:
        return False, "silent_phrase", {"raw_rms_db_a": rdb_a, "raw_rms_db_b": rdb_b}

    bleed_flag = bool(rdb_pre_b > -30.0 or rdb_b <= rdb_pre_b + 3.0)
    is_ts, is_dm, s2m_db = stereo_stats(ya, yb)

    norm_a = np.clip(ya * (NORM_TARGET_PEAK / pk_a), -0.9999, 0.9999)
    norm_b = np.clip(yb * (NORM_TARGET_PEAK / pk_b), -0.9999, 0.9999)
    out_a.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_a), norm_a, sr, format="FLAC", subtype="PCM_24")
    sf.write(str(out_b), norm_b, sr, format="FLAC", subtype="PCM_24")

    meta = {
        "raw_peak_a": pk_a,
        "raw_peak_b": pk_b,
        "raw_rms_db_a": rdb_a,
        "raw_rms_db_b": rdb_b,
        "raw_rms_db_full": rdb_full,
        "raw_rms_db": [round(rdb_a, 1), round(rdb_b, 1)],
        "pre_b_rms_db": rdb_pre_b,
        "pre_b_bleed_flag": bleed_flag,
        "subtype": "PCM_24",
        "norm_target_peak": NORM_TARGET_PEAK,
        "is_true_stereo": is_ts,
        "is_dual_mono": is_dm,
        "side_to_mid_db": s2m_db,
        "flac_sha256_a": sha256_file(out_a),
        "flac_sha256_b": sha256_file(out_b),
    }
    return True, "ok", meta


def assert_no_post_render_collision(
    mid_p: Path,
    pa_p: Path,
    pb_p: Path,
    msha: str,
    sha_a: str,
    sha_b: str,
    excl: Dict[str, Set[str]],
    seen_midi: Set[str],
    seen_audio: Set[str],
) -> None:
    hit = (
        msha in excl["midi_sha256"]
        or sha_a in excl["audio_sha256"]
        or sha_b in excl["audio_sha256"]
        or msha in seen_midi
        or sha_a in seen_audio
        or sha_b in seen_audio
        or sha_a == sha_b
    )
    if hit:
        for fp in (mid_p, pa_p, pb_p):
            if fp.is_file():
                fp.unlink()
        raise RuntimeError("Post-render SHA-256 collision detected against exclusion set or prior expansion clip!")


def _unlink_quiet(*paths: Path) -> None:
    for fp in paths:
        try:
            if fp.is_file():
                fp.unlink()
        except OSError:
            pass


def check_host_health(host_url: str, timeout: float = 5.0) -> None:
    req = urllib.request.Request(f"{host_url}/health", method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if int(getattr(resp, "status", 200)) >= 400:
            raise RuntimeError(f"Host health check failed: status={resp.status}")


def http_post_json(url: str, payload: Dict[str, Any], timeout: float = 120.0) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def load_bank_identity_sets(bank_path: Path) -> Tuple[Set[str], Set[str], Set[str]]:
    bm = json.loads(bank_path.read_text(encoding="utf-8"))
    items = bm.get("patches", bm) if isinstance(bm, dict) else bm
    ids: Set[str] = set()
    en_raw: Set[str] = set()
    en_norm: Set[str] = set()
    for p in items:
        pid = str(p.get("id") or p.get("patch_id") or "")
        if pid:
            ids.add(pid)
        eng = norm_engine(p.get("engine"))
        nm = str(p.get("name") or "")
        en_raw.add(f"{eng}::{nm.lower().strip()}")
        en_norm.add(f"{eng}::{norm_key(nm)}")
    return ids, en_raw, en_norm


def _import_helpers():
    g02_dir = str(BRANCH_DIR / "benchmarks" / "G02")
    bsb_dir = str(SOUL_DIR / "general_separator")
    if g02_dir not in sys.path:
        sys.path.insert(0, g02_dir)
    if bsb_dir not in sys.path:
        sys.path.insert(0, bsb_dir)
    import build_g02_tier_b as g02_tb
    import build_synth_bank as bsb
    return g02_tb, bsb


def build_candidate_pools(
    excl: Dict[str, Set[str]],
    selection_seed: int = SELECTION_SEED,
    exclude_ids_extra: Optional[Set[str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[Tuple[str, str, str], List[Dict[str, Any]]], Dict[str, Any]]:
    """Build Source 2 (SFZ) list and Source 1 (master_catalog) queues keyed by (cell, band, engine)."""
    g02_tb, bsb = _import_helpers()
    extra_skip = set(exclude_ids_extra or ())

    # Source 2: 13 clean sustained SFZs (only 8-split 4-key exclusion applies; NOT +665 bank filter!)
    sfz_selected: List[Dict[str, Any]] = []
    sfz_excluded_by_g04 = 0
    for rel, role, pid, name in KEPT_SFZ_SPECS:
        fn = Path(rel).name
        assert fn not in EXCLUDED_SFZ_NAMES
        sfz_p = SOUNDFONTS_DIR / rel
        if not sfz_p.is_file():
            raise RuntimeError(f"Missing keep-listed SFZ file: {rel}")
        if is_excluded_identity(pid, "sfz", name, excl):
            sfz_excluded_by_g04 += 1
            continue
        if pid in extra_skip:
            continue
        sfz_selected.append({
            "id": pid,
            "name": name,
            "engine": "sfz",
            "category": "sfz_orch",
            "role": role,
            "role_rerouted": False,
            "is_bass": role == "bass_groove",
            "source": "vsco2_sfz",
            "probe_cell": "gt80__gt555",
            "sfz_rel": f"soul-midi-pipeline/soundfonts/{rel}",
            "layer": {
                "engine": "sfz",
                "sfz": f"soul-midi-pipeline/soundfonts/{rel}",
                "patch": f"soul-midi-pipeline/soundfonts/{rel}",
                "transpose_st": 0,
                "name": name,
            },
            "transpose_st": 0,
            "atk_m_probe": 0.12,
            "tail_m_probe": 0.60,
            "tail_censored_probe": False,
        })

    # Source 1: master_catalog.json (8-split 4-key exclusion + 665 bank_manifest exclusion)
    bank_ids, bank_en_raw, bank_en_norm = load_bank_identity_sets(BANK_MANIFEST_PATH)
    mc = json.loads(MASTER_CATALOG_PATH.read_text(encoding="utf-8"))
    mc_items = mc.get("patches", mc) if isinstance(mc, dict) else mc

    stats = collections.Counter()
    queues: Dict[Tuple[str, str, str], List[Tuple[int, str, Dict[str, Any]]]] = collections.defaultdict(list)
    seen_pid: Set[str] = set()

    for it in mc_items:
        eng = norm_engine(it.get("engine"))
        if eng not in ("surge", "trilian", "keyscape"):
            continue
        pid = str(it.get("id") or it.get("patch_id") or "")
        name = str(it.get("name") or "")
        if not pid or pid in seen_pid:
            continue
        seen_pid.add(pid)
        en_r = f"{eng}::{name.lower().strip()}"
        en_n = f"{eng}::{norm_key(name)}"
        if pid in bank_ids or en_r in bank_en_raw or en_n in bank_en_norm:
            stats["skip_bank"] += 1
            continue
        if is_excluded_identity(pid, eng, name, excl):
            stats["skip_excl8"] += 1
            continue
        cat_raw = str(it.get("category") or "")
        if g02_tb.is_hazardous({"id": pid, "name": name, "engine": eng, "category": cat_raw}):
            stats["skip_g02_hazard"] += 1
            continue
        tags = it.get("tags") or []
        if is_extra_artic(pid, name, cat_raw, tags):
            stats["skip_extra_artic"] += 1
            continue
        ps = summarize_probes(it.get("probes") or [])
        if ps is None:
            stats["skip_no_probe"] += 1
            continue
        atk_m, tail_m, all_cens = ps
        if pid in extra_skip:
            stats["skip_already_attempted"] += 1
            continue
        stats["pool_kept"] += 1
        stats[f"pool_eng_{eng}"] += 1

        p_seed = seed32(f"G05_EXP_MIDI::{pid}")
        it_norm = dict(it)
        it_norm["engine"] = eng
        role_raw = bsb._infer_role_from_patch(it_norm, random.Random(p_seed))
        role, rerouted = protect_slow_attack_role(role_raw, atk_m, pid, eng)
        is_b = (role_raw == "bass_groove")
        band = "bass" if is_b else "nonbass"
        cell = probe_cell_name(atk_m, tail_m, all_cens)
        ptier = priority_tier_for(cell, atk_m, role)
        sort_h = sha256_str(f"G05_EXP_SEL::{selection_seed}::{eng}::{name}")
        cat = infer_catalog_category(it, eng)
        lyr = build_layer_dict(it, eng)

        rec = {
            "id": pid,
            "name": name,
            "engine": eng,
            "category": cat,
            "role": role,
            "role_raw": role_raw,
            "role_rerouted": rerouted,
            "is_bass": is_b,
            "source": "master_catalog",
            "probe_cell": cell,
            "layer": lyr,
            "transpose_st": int(lyr.get("transpose_st") or 0),
            "atk_m_probe": atk_m,
            "tail_m_probe": tail_m,
            "tail_censored_probe": all_cens,
            "atk_band_40_80": bool(0.040 < atk_m <= 0.080),
        }
        queues[(cell, band, eng)].append((ptier, sort_h, rec))
        stats[f"cell__{cell}__{band}"] += 1

    ordered_queues: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    for k, lst in queues.items():
        lst.sort(key=lambda t: (t[0], t[1]))
        ordered_queues[k] = [t[2] for t in lst]

    stats["sfz_selected"] = len(sfz_selected)
    stats["sfz_excluded_by_g04"] = sfz_excluded_by_g04
    return sfz_selected, ordered_queues, dict(stats)


def select_round_robin(
    queues: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    cell: str,
    band: str,
    target: int,
) -> List[Dict[str, Any]]:
    picked: List[Dict[str, Any]] = []
    if target <= 0:
        return picked
    local = {eng: collections.deque(queues.get((cell, band, eng), [])) for eng in ENGINE_RR_ORDER}
    while len(picked) < target and any(local[e] for e in ENGINE_RR_ORDER):
        for eng in ENGINE_RR_ORDER:
            if len(picked) >= target:
                break
            if local[eng]:
                picked.append(local[eng].popleft())
    # Write back remaining queues in case top-up calls again
    for eng in ENGINE_RR_ORDER:
        queues[(cell, band, eng)] = list(local[eng])
    return picked


def select_primary_batch(
    sfz_selected: List[Dict[str, Any]],
    queues: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    targets = {c: dict(v) for c, v in CELL_TARGETS.items()}
    sfz_shortfall = max(0, len(KEPT_SFZ_SPECS) - len(sfz_selected))
    if sfz_shortfall > 0:
        targets["gt80__gt555"]["nonbass"] += sfz_shortfall
    vst_selected: List[Dict[str, Any]] = []
    sel_counts: Dict[str, int] = {}
    for cell in sorted(targets.keys()):
        for band in ("bass", "nonbass"):
            got = select_round_robin(queues, cell, band, targets[cell][band])
            vst_selected.extend(got)
            sel_counts[f"{cell}__{band}"] = len(got)
    sel_counts["sfz"] = len(sfz_selected)
    sel_counts["sfz_shortfall_shifted_to_gt80_gt555_nb"] = sfz_shortfall
    sel_counts["total"] = len(sfz_selected) + len(vst_selected)
    return sfz_selected, vst_selected, sel_counts


def prepare_midi_for_item(
    item: Dict[str, Any],
    midis_dir: Path,
    bsb: Any,
    sfz_range: Optional[Tuple[int, int]] = None,
) -> Tuple[Path, int, int, int, str]:
    pid = item["id"]
    p_seed = seed32(f"G05_EXP_MIDI::{pid}")
    s_a = seed32(f"G05_EXP_MIDI::{pid}::A")
    s_b = seed32(f"G05_EXP_MIDI::{pid}::B")
    assert s_a != s_b, "seed_a and seed_b collided"
    na, cca, pba = bsb._gen_phrase_notes(item["role"], 0.0, s_a, is_b=False)
    nb, ccb, pbb = bsb._gen_phrase_notes(item["role"], 9.0, s_b, is_b=True)
    notes_all = na + nb
    ccs_all = cca + ccb
    if item["engine"] == "sfz":
        assert sfz_range is not None
        lo, hi = sfz_range
        notes_all = clamp_notes_to_range(notes_all, lo, hi)
        pbs_all: List[Tuple[float, int]] = []  # O9: strip pitchwheel on all 13 SFZs
    else:
        pbs_all = pba + pbb
    mid_p = midis_dir / f"{pid}.mid"
    bsb._notes_to_midi_file(notes_all, mid_p, ccs_all, pbs_all)
    if item["engine"] == "sfz":
        assert sfz_range is not None
        lo, hi = sfz_range
        mid_chk = mido.MidiFile(str(mid_p))
        for tr in mid_chk.tracks:
            for msg in tr:
                assert msg.type != "pitchwheel", "SFZ MIDI contained pitchwheel after O9 strip!"
                if msg.type == "note_on" and msg.velocity > 0:
                    assert lo <= msg.note <= hi, f"SFZ MIDI note {msg.note} outside [{lo}, {hi}]"
    msha = sha256_file(mid_p)
    return mid_p, p_seed, s_a, s_b, msha


def render_rust_chunk(
    chunk: List[Dict[str, Any]],
    eng_name: str,
    slug: str,
    host_url: str,
    midis_dir: Path,
    clips_dir: Path,
    bsb: Any,
    excl: Dict[str, Set[str]],
    seen_midi: Set[str],
    seen_audio: Set[str],
    allow_split_retry: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    ok_recs: List[Dict[str, Any]] = []
    rej_recs: List[Dict[str, Any]] = []
    tmp_root = midis_dir.parent / "_tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(tmp_root)) as td:
        tdp = Path(td)
        handoff_d = tdp / "handoff"
        out_d = tdp / "out"
        handoff_d.mkdir()
        out_d.mkdir()
        tracks_cfg = []
        manifest_tracks = []
        prep: List[Tuple[Dict[str, Any], str, Path, int, int, int, str]] = []
        for j, item in enumerate(chunk):
            tk = f"p_{j:02d}"
            mid_p, p_seed, s_a, s_b, msha = prepare_midi_for_item(item, midis_dir, bsb)
            lyr = dict(item["layer"])
            lyr["gain"] = 1.0
            lyr["pb_range"] = 2.0
            lyr["hpf_hz"] = FILTER_HPF_HZ
            lyr["lpf_hz"] = FILTER_LPF_HZ
            tracks_cfg.append({
                "key": tk,
                "midi": str(mid_p.resolve()),
                "width": 1.0,
                "layers": [lyr],
                "post_fx": {
                    "hpf_hz": FILTER_HPF_HZ,
                    "lpf_hz": FILTER_LPF_HZ,
                    "room_wet": 0.0,
                    "mono_out": False,
                },
            })
            manifest_tracks.append({"key": tk})
            prep.append((item, tk, mid_p, p_seed, s_a, s_b, msha))

        rec_p = tdp / "recipe.json"
        rec_p.write_text(json.dumps({"song_slug": slug, "tracks": tracks_cfg}, indent=2), encoding="utf-8")
        (out_d / "render_manifest.json").write_text(
            json.dumps({"duration_s": DUR_FULL_S, "bpm": float(bsb.BPM), "tracks": manifest_tracks}, indent=2),
            encoding="utf-8",
        )
        try:
            http_post_json(
                f"{host_url}/api/native/load_song",
                {
                    "slug": slug,
                    "sync": True,
                    "force": True,
                    "handoff_dir": str(handoff_d.resolve()),
                    "out_dir": str(out_d.resolve()),
                    "recipe_path": str(rec_p.resolve()),
                },
                timeout=300.0,
            )
        except Exception:
            if allow_split_retry and len(chunk) > 1:
                for si, single in enumerate(chunk):
                    o2, r2 = render_rust_chunk(
                        [single], eng_name, f"{slug}_s{si}", host_url,
                        midis_dir, clips_dir, bsb, excl, seen_midi, seen_audio,
                        allow_split_retry=False,
                    )
                    ok_recs.extend(o2)
                    rej_recs.extend(r2)
                return ok_recs, rej_recs
            for item, _, mid_p, _, _, _, _ in prep:
                _unlink_quiet(mid_p)
                rej_recs.append({
                    "id": item["id"], "engine": eng_name, "role": item["role"],
                    "probe_cell": item["probe_cell"], "reason": "load_song_error",
                })
            return ok_recs, rej_recs

        for item, tk, mid_p, p_seed, s_a, s_b, msha in prep:
            wav_tmp = tdp / f"{tk}.wav"
            pa_p = clips_dir / f"{item['id']}__A.flac"
            pb_p = clips_dir / f"{item['id']}__B.flac"
            try:
                http_post_json(
                    f"{host_url}/api/native/render_clip",
                    {
                        "track_key": tk,
                        "t_start": 0.0,
                        "t_end": DUR_FULL_S,
                        "out_wav": str(wav_tmp.resolve()),
                        "midi_path": str(mid_p.resolve()),
                    },
                    timeout=120.0,
                )
                if not wav_tmp.is_file():
                    _unlink_quiet(mid_p, pa_p, pb_p)
                    rej_recs.append({
                        "id": item["id"], "engine": eng_name, "role": item["role"],
                        "probe_cell": item["probe_cell"], "reason": "missing_wav",
                    })
                    continue
                y_full, sr_w = sf.read(str(wav_tmp), dtype="float64", always_2d=True)
                soxr_used = False
                if int(sr_w) != SR:
                    import soxr
                    y_full = soxr.resample(y_full.astype(np.float32), int(sr_w), SR, quality="HQ").astype(np.float64)
                    soxr_used = True
                ok, reason, meta = check_and_save_pair(y_full, pa_p, pb_p, sr=SR)
                if not ok:
                    _unlink_quiet(mid_p, pa_p, pb_p)
                    rej_recs.append({
                        "id": item["id"], "engine": eng_name, "role": item["role"],
                        "probe_cell": item["probe_cell"], "reason": reason,
                    })
                    continue
                assert_no_post_render_collision(
                    mid_p, pa_p, pb_p, msha, meta["flac_sha256_a"], meta["flac_sha256_b"],
                    excl, seen_midi, seen_audio,
                )
                seen_midi.add(msha)
                seen_audio.add(meta["flac_sha256_a"])
                seen_audio.add(meta["flac_sha256_b"])
                rec = {
                    "id": item["id"],
                    "name": item["name"],
                    "engine": eng_name,
                    "category": item["category"],
                    "role": item["role"],
                    "role_raw": item.get("role_raw", item["role"]),
                    "role_rerouted": bool(item.get("role_rerouted", False)),
                    "source": item["source"],
                    "selection_seed": SELECTION_SEED,
                    "probe_cell": item["probe_cell"],
                    "pid_seed": p_seed,
                    "seed_a": s_a,
                    "seed_b": s_b,
                    "transpose_st": int(item.get("transpose_st") or 0),
                    "phrase_a": str(pa_p.resolve()),
                    "phrase_b": str(pb_p.resolve()),
                    "midi": str(mid_p.resolve()),
                    "midi_sha256": msha,
                    "layer": item["layer"],
                    "hpf_hz": FILTER_HPF_HZ,
                    "lpf_hz": FILTER_LPF_HZ,
                    "filter_stages": FILTER_STAGES,
                    "soxr_resampled": soxr_used,
                    "sr_raw": int(sr_w),
                    "split": "train",
                    "topup_pass": int(item.get("topup_pass", 0)),
                    **meta,
                }
                ok_recs.append(rec)
            except RuntimeError:
                raise
            except Exception:
                _unlink_quiet(mid_p, pa_p, pb_p)
                rej_recs.append({
                    "id": item["id"], "engine": eng_name, "role": item["role"],
                    "probe_cell": item["probe_cell"], "reason": "render_exception",
                })
    return ok_recs, rej_recs


def build_public_summary(
    completed: List[Dict[str, Any]],
    rejected: List[Dict[str, Any]],
    out_dir: Path,
    manifest_sha: str,
    excl_sha: str,
    topup_used: int,
    pool_stats: Dict[str, Any],
    ref_ok: bool,
) -> Dict[str, Any]:
    """Strictly anonymized aggregate summary (0 patch names, 0 IDs, 0 engine-paired IDs, 0 private seeds)."""
    return {
        "schema": "g05_expansion_summary_public_v1",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "selection_seed": SELECTION_SEED,
        "topup_used": int(topup_used),
        "n_attempted": len(completed) + len(rejected),
        "n_succeeded": len(completed),
        "n_rejected": len(rejected),
        "counts_by_engine": dict(sorted(collections.Counter(x["engine"] for x in completed).items())),
        "counts_by_role": dict(sorted(collections.Counter(x["role"] for x in completed).items())),
        "counts_by_source": dict(sorted(collections.Counter(x["source"] for x in completed).items())),
        "counts_by_cell": dict(sorted(collections.Counter(x["probe_cell"] for x in completed).items())),
        "n_role_rerouted_slow_atk": sum(1 for x in completed if x.get("role_rerouted")),
        "n_true_stereo": sum(1 for x in completed if x.get("is_true_stereo")),
        "n_dual_mono": sum(1 for x in completed if x.get("is_dual_mono")),
        "n_pre_b_bleed_flagged": sum(1 for x in completed if x.get("pre_b_bleed_flag")),
        "n_soxr_resampled": sum(1 for x in completed if x.get("soxr_resampled")),
        "reject_counts_by_reason": dict(sorted(collections.Counter(x["reason"] for x in rejected).items())),
        "reject_counts_by_role_engine": dict(
            sorted(collections.Counter(f"{x['role']}__{x['engine']}" for x in rejected).items())
        ),
        "pool_stats": dict(sorted(pool_stats.items())),
        "total_bytes": dir_size_bytes(out_dir),
        "n_post_render_collisions": 0,
        "expansion_manifest_sha256": manifest_sha,
        "exclude_hashes_sha256": excl_sha,
        "ref_shas_verified_pre_post": bool(ref_ok),
        "filter_stages_vst3": FILTER_STAGES,
        "hpf_hz_vst3": FILTER_HPF_HZ,
        "lpf_hz_vst3": FILTER_LPF_HZ,
        "subtype": "PCM_24",
    }


def run_selftest() -> None:
    """Synthetic self-test (no network, no VST3, no private files, no disk mutations outside temp)."""
    _, bsb = _import_helpers()
    # 1. Engine normalization + deterministic role inference
    assert norm_engine("Surge XT") == "surge"
    assert norm_engine("TAL-NoiseMaker") == "tal"
    assert norm_engine("VSCO2-CE") == "sfz"
    p_s = seed32("G05_EXP_MIDI::test_key_1")
    r1 = bsb._infer_role_from_patch({"engine": "keyscape", "name": "Rhodes Mk1"}, random.Random(p_s))
    r2 = bsb._infer_role_from_patch({"engine": "keyscape", "name": "Rhodes Mk1"}, random.Random(p_s))
    assert r1 == r2
    assert bsb._infer_role_from_patch({"engine": "trilian", "name": "Warm Sub"}, random.Random(p_s)) == "bass_groove"

    # 2. Dual phrase seeds & CELL_TARGETS arithmetic
    sa = seed32("G05_EXP_MIDI::test_key_1::A")
    sb = seed32("G05_EXP_MIDI::test_key_1::B")
    assert sa != sb
    tot_b = sum(v["bass"] for v in CELL_TARGETS.values())
    tot_nb = sum(v["nonbass"] for v in CELL_TARGETS.values())
    assert (tot_b, tot_nb, tot_b + tot_nb, len(KEPT_SFZ_SPECS)) == (158, 229, 387, 13)

    # 3. Slow-attack phrase protection
    nr, rr = protect_slow_attack_role("pluck_riff", 0.060, "p_slow", "surge")
    assert rr is True and nr in SLOW_ALLOWED_NONBASS_ROLES
    nr2, rr2 = protect_slow_attack_role("pluck_riff", 0.020, "p_fast", "surge")
    assert rr2 is False and nr2 == "pluck_riff"
    nr3, rr3 = protect_slow_attack_role("high_chime", 0.090, "p_slow2", "surge")
    assert rr3 is True and nr3 in SLOW_ALLOWED_NONBASS_ROLES

    # 4. SFZ octave-folding + dedup + MIDI O9 strip
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        sfz_item = {"id": "sfz__test_tuba", "engine": "sfz", "role": "melodic_lead"}
        mid_p, _, _, _, msha = prepare_midi_for_item(sfz_item, tdp, bsb, sfz_range=(46, 65))
        assert mid_p.is_file() and HEX64_RE.match(msha)
        folded = clamp_notes_to_range([(0.0, 0.5, 24, 90), (0.005, 0.5, 36, 90), (0.0, 0.5, 90, 90)], 46, 65)
        assert all(46 <= p <= 65 for _, _, p, _ in folded)
        assert len(folded) == 2  # 24 & 36 both fold to 48 within 20ms -> deduped

        # 5. Pre-norm raw sanity checks + PCM_24 round-trip inverse
        t = np.arange(int(18.0 * SR), dtype=np.float64) / SR
        base = np.zeros((int(18.0 * SR), 2), dtype=np.float64)
        base[: 8 * SR, 0] = 0.25 * np.sin(2 * math.pi * 220.0 * t[: 8 * SR])
        base[: 8 * SR, 1] = 0.18 * np.sin(2 * math.pi * 220.0 * t[: 8 * SR] + 0.4)
        base[9 * SR : 17 * SR, 0] = 0.05 * np.sin(2 * math.pi * 330.0 * t[: 8 * SR])
        base[9 * SR : 17 * SR, 1] = 0.04 * np.sin(2 * math.pi * 330.0 * t[: 8 * SR] - 0.3)

        # NaN
        bad_nan = base.copy(); bad_nan[100, 0] = np.nan
        assert check_and_save_pair(bad_nan, tdp / "a.flac", tdp / "b.flac")[:2] == (False, "non_finite")
        # Inf
        bad_inf = base.copy(); bad_inf[100, 1] = np.inf
        assert check_and_save_pair(bad_inf, tdp / "a.flac", tdp / "b.flac")[:2] == (False, "non_finite")
        # Short length (16.99 s < 17.0 s)
        assert check_and_save_pair(base[: int(16.99 * SR)], tdp / "a.flac", tdp / "b.flac")[:2] == (False, "short_len")
        # 3 consecutive clipped -> reject; 2 consecutive -> pass
        bad_clip = base.copy(); bad_clip[1000:1003, 0] = 0.99995
        assert check_and_save_pair(bad_clip, tdp / "a.flac", tdp / "b.flac")[:2] == (False, "clipped")
        ok_2clip = base.copy(); ok_2clip[1000:1002, 0] = 0.99995
        assert check_and_save_pair(ok_2clip, tdp / "a2.flac", tdp / "b2.flac")[0] is True
        # Silent full (-65 dB)
        bad_sf = base * 1e-3
        assert check_and_save_pair(bad_sf, tdp / "a.flac", tdp / "b.flac")[:2] == (False, "silent_full")
        # Silent phrase B
        bad_sp = base.copy(); bad_sp[9 * SR : 17 * SR] *= 0.02
        assert check_and_save_pair(bad_sp, tdp / "a.flac", tdp / "b.flac")[:2] == (False, "silent_phrase")
        # Low peak (< 1e-4)
        bad_lp = base.copy(); bad_lp[9 * SR : 17 * SR] = 5e-5
        assert check_and_save_pair(bad_lp, tdp / "a.flac", tdp / "b.flac")[:2] == (False, "low_peak")
        # Bleed flag
        bleed = base.copy(); bleed[int(8.8 * SR) : 9 * SR] = 0.15
        ok_bl, _, meta_bl = check_and_save_pair(bleed, tdp / "ab.flac", tdp / "bb.flac")
        assert ok_bl and meta_bl["pre_b_bleed_flag"] is True
        # Clean PCM_24 round-trip inverse
        ok_c, _, mc = check_and_save_pair(base, tdp / "ac.flac", tdp / "bc.flac")
        assert ok_c and mc["pre_b_bleed_flag"] is False and mc["is_true_stereo"] is True
        ra, _ = sf.read(str(tdp / "ac.flac"), dtype="float64")
        rb, _ = sf.read(str(tdp / "bc.flac"), dtype="float64")
        rec_a = ra * (mc["raw_peak_a"] / mc["norm_target_peak"])
        rec_b = rb * (mc["raw_peak_b"] / mc["norm_target_peak"])
        assert float(np.max(np.abs(rec_a - base[: 8 * SR]))) < 1e-6
        assert float(np.max(np.abs(rec_b - base[9 * SR : 17 * SR]))) < 1e-6
        assert abs((mc["raw_peak_a"] / mc["raw_peak_b"]) - 5.0) < 1e-4

        # 6. 4-key exclusion + post-render collision fail-closed deletion
        excl = {
            "patch_id_sha256": {sha256_str("blocked_pid")},
            "engine_name_sha256": {sha256_str("surge::blocked name")},
            "midi_sha256": {msha},
            "audio_sha256": {mc["flac_sha256_a"]},
        }
        assert is_excluded_identity("blocked_pid", "surge", "Ok", excl) is True
        assert is_excluded_identity("ok_pid", "surge", "Blocked Name", excl) is True
        assert is_excluded_identity("ok_pid", "surge", "Other Name", excl) is False
        try:
            assert_no_post_render_collision(
                mid_p, tdp / "ac.flac", tdp / "bc.flac", msha, mc["flac_sha256_a"], mc["flac_sha256_b"],
                excl, set(), set(),
            )
            raise AssertionError("Expected collision RuntimeError")
        except RuntimeError:
            assert not mid_p.exists() and not (tdp / "ac.flac").exists() and not (tdp / "bc.flac").exists()

        # 9. UTF-8 LF atomic JSON write + disk sha256_file parity ([C-B1]) + clamp no-overlap ([C-N4])
        jp = tdp / "lf_test.json"
        jsha = write_json_lf(jp, {"b": 2, "a": [1, 3]}, atomic=True)
        jraw = jp.read_bytes()
        assert b"\r" not in jraw and jraw.endswith(b"\n")
        assert jsha == sha256_file(jp) and jsha == hashlib.sha256(jraw).hexdigest()
        assert not (tdp / "lf_test.json.tmp").exists()
        # Verify CRLF exclusion file hash uses exact disk bytes
        crlf_ex = tdp / "excl_crlf.json"
        crlf_ex.write_bytes(b'{"patch_id_sha256": [],\r\n "engine_name_sha256": [],\r\n "midi_sha256": [],\r\n "audio_sha256": []}\r\n')
        _, ex_sha = load_exclusion_hashes(crlf_ex)
        assert ex_sha == sha256_file(crlf_ex)
        # Verify clamp_notes_to_range never overlaps consecutive identical pitches (36 folds to 48)
        f_ov = clamp_notes_to_range([(0.0, 0.5, 36, 90), (0.040, 0.5, 48, 90)], 46, 65)
        assert len(f_ov) == 2 and f_ov[0][1] < f_ov[1][0], f_ov

    # 7. Port guard
    assert validate_host_url("http://127.0.0.1:8787") == "http://127.0.0.1:8787"
    for bad_url in ("http://127.0.0.1:8766", "http://127.0.0.1:8775", "http://127.0.0.1:8791", "http://0.0.0.0:8787"):
        try:
            validate_host_url(bad_url)
            raise AssertionError(f"Should reject {bad_url}")
        except ValueError:
            pass

    # 8. Out-dir guard
    assert validate_out_dir(DEFAULT_OUT_DIR) == DEFAULT_OUT_DIR.resolve()
    try:
        validate_out_dir(BANK_MANIFEST_PATH.parent)
        raise AssertionError("Should reject general_separator_bank")
    except ValueError:
        pass

    print("SELFTEST PASS (9/9 checks)")


def main() -> int:
    ap = argparse.ArgumentParser(description="G05 Phase 0a-1 strictly-disjoint expansion bank builder.")
    ap.add_argument("--selftest", action="store_true", help="Run synthetic unit self-test and exit.")
    ap.add_argument("--dry-run-select", action="store_true", help="Print anonymized selection counts only.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--exclude-hashes-json", type=Path, default=DEFAULT_EXCL_PATH)
    ap.add_argument("--host-url", type=str, default=f"http://127.0.0.1:{ALLOWED_HOST_PORT}")
    ap.add_argument("--batch-size-surge", type=int, default=8)
    ap.add_argument("--batch-size-keyscape", type=int, default=4)
    ap.add_argument("--batch-size-trilian", type=int, default=4)
    ap.add_argument("--topup-spec-json", type=str, default="", help="Optional JSON dict {cell__band: count} for single <=80 append-only top-up.")
    ap.add_argument("--skip-ref-check", action="store_true", help="Disallowed in live mode; only ignored when --selftest.")
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
        return 0
    if args.skip_ref_check:
        raise SystemExit("--skip-ref-check is forbidden outside --selftest!")

    out_dir = validate_out_dir(args.out_dir)
    host_url = validate_host_url(args.host_url)
    ref_pre = verify_pinned_refs()
    excl, excl_sha = load_exclusion_hashes(args.exclude_hashes_json)

    manifest_path = out_dir / "expansion_manifest.json"
    completed_by_id: Dict[str, Dict[str, Any]] = {}
    rejected: List[Dict[str, Any]] = []
    prior_topup_used = 0
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        prior_topup_used = int(old.get("topup_used", 0))
        rejected = list(old.get("rejected", []))
        for rec in old.get("patches", []):
            pa = Path(rec["phrase_a"]); pb = Path(rec["phrase_b"]); mp = Path(rec["midi"])
            if pa.is_file() and pb.is_file() and mp.is_file():
                if (
                    sha256_file(pa) == rec.get("flac_sha256_a")
                    and sha256_file(pb) == rec.get("flac_sha256_b")
                    and sha256_file(mp) == rec.get("midi_sha256")
                ):
                    completed_by_id[str(rec["id"])] = rec

    attempted_ids = set(completed_by_id.keys()) | {str(r["id"]) for r in rejected}
    topup_mode = bool(args.topup_spec_json.strip())
    if topup_mode:
        spec = json.loads(args.topup_spec_json)
        req_total = sum(int(v) for v in spec.values())
        if req_total <= 0 or prior_topup_used > 0 or req_total > MAX_TOPUP_BUDGET:
            raise SystemExit(f"Invalid top-up budget: req={req_total}, prior={prior_topup_used}, max={MAX_TOPUP_BUDGET}")
        _, queues, pool_stats = build_candidate_pools(excl, SELECTION_SEED, exclude_ids_extra=attempted_ids)
        sfz_sel: List[Dict[str, Any]] = []
        vst_sel: List[Dict[str, Any]] = []
        sel_counts: Dict[str, int] = {}
        for key, cnt in sorted(spec.items()):
            c_int = int(cnt)
            if c_int <= 0:
                continue
            cell, band = key.rsplit("__", 1)
            if cell == "40_80__le555":
                # Pull strictly from atk in (40, 80] ms, tail <= 555 ms (both le178 and 178_555)
                strip_q: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
                for eng in ENGINE_RR_ORDER:
                    cand = [
                        r for sc in ("le80__le178", "le80__178_555")
                        for r in queues.get((sc, band, eng), [])
                        if r.get("atk_band_40_80")
                    ]
                    cand.sort(key=lambda r: sha256_str(f"G05_EXP_SEL::{SELECTION_SEED}::{r['engine']}::{r['name']}"))
                    strip_q[("40_80__le555", band, eng)] = cand
                got = select_round_robin(strip_q, "40_80__le555", band, c_int)
                got_ids = {r["id"] for r in got}
                for sc in ("le80__le178", "le80__178_555"):
                    for eng in ENGINE_RR_ORDER:
                        queues[(sc, band, eng)] = [r for r in queues.get((sc, band, eng), []) if r["id"] not in got_ids]
            else:
                got = select_round_robin(queues, cell, band, c_int)
            for r in got:
                r["topup_pass"] = 1
            vst_sel.extend(got)
            sel_counts[key] = len(got)
        sel_counts["total"] = len(vst_sel)
        new_topup_used = len(vst_sel)
    else:
        sfz_all, queues, pool_stats = build_candidate_pools(excl, SELECTION_SEED, exclude_ids_extra=None)
        sfz_sel_full, vst_sel_full, sel_counts = select_primary_batch(sfz_all, queues)
        sfz_sel = [r for r in sfz_sel_full if r["id"] not in attempted_ids]
        vst_sel = [r for r in vst_sel_full if r["id"] not in attempted_ids]
        new_topup_used = prior_topup_used

    if args.dry_run_select:
        print(json.dumps({
            "mode": "topup" if topup_mode else "primary",
            "already_completed": len(completed_by_id),
            "already_rejected": len(rejected),
            "remaining_sfz": len(sfz_sel),
            "remaining_vst3": len(vst_sel),
            "remaining_by_engine": dict(sorted(collections.Counter(r["engine"] for r in (sfz_sel + vst_sel)).items())),
            "remaining_by_role": dict(sorted(collections.Counter(r["role"] for r in (sfz_sel + vst_sel)).items())),
            "n_rerouted_slow_atk": sum(1 for r in vst_sel if r.get("role_rerouted")),
            "sel_counts": sel_counts,
            "pool_stats": pool_stats,
            "exclude_hashes_sha256": excl_sha,
            "exclude_counts": {k: len(v) for k, v in excl.items()},
            "refs_verified": len(ref_pre),
        }, indent=2, sort_keys=True))
        return 0

    if free_disk_gb(out_dir) < MIN_FREE_DISK_GB:
        raise SystemExit(f"Insufficient free disk space: {free_disk_gb(out_dir):.2f} GB < {MIN_FREE_DISK_GB:.1f} GB")

    out_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = out_dir / "clips"
    midis_dir = out_dir / "midis"
    clips_dir.mkdir(exist_ok=True)
    midis_dir.mkdir(exist_ok=True)

    _, bsb = _import_helpers()
    completed: List[Dict[str, Any]] = list(completed_by_id.values())
    seen_midi: Set[str] = {str(r["midi_sha256"]) for r in completed}
    seen_audio: Set[str] = set()
    for r in completed:
        seen_audio.add(str(r["flac_sha256_a"]))
        seen_audio.add(str(r["flac_sha256_b"]))

    def save_checkpoint(in_progress: bool = True) -> str:
        payload = {
            "schema": "g05_expansion_manifest_v1",
            "in_progress": in_progress,
            "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "sr": SR,
            "bpm": float(bsb.BPM),
            "selection_seed": SELECTION_SEED,
            "topup_used": int(prior_topup_used if in_progress else new_topup_used),
            "topup_in_progress": bool(in_progress and topup_mode),
            "exclude_hashes_sha256": excl_sha,
            "n_patches_total": len(completed),
            "n_rejected_total": len(rejected),
            "patches": sorted(completed, key=lambda x: x["id"]),
            "rejected": sorted(rejected, key=lambda x: x["id"]),
        }
        return write_json_lf(manifest_path, payload, atomic=True)

    t_all = time.perf_counter()
    print(
        f"[G05-EXP] start mode={'topup' if topup_mode else 'primary'} "
        f"cached={len(completed)} todo_sfz={len(sfz_sel)} todo_vst3={len(vst_sel)} "
        f"C_free={free_disk_gb(out_dir):.2f}GB",
        flush=True,
    )

    # 1. Render SFZ patches (O9: pb_range=0.0, stripped pitchwheel, lokey..hikey clamped)
    if sfz_sel:
        if str(AGENT_DIR) not in sys.path:
            sys.path.insert(0, str(AGENT_DIR))
        import sfz_melodic_engine as sme
        t0 = time.perf_counter()
        ok_sfz = 0
        for item in sfz_sel:
            sfz_p = DOT_DIR / item["sfz_rel"]
            inst = sme.MelodicSfzInstrument(sfz_p, sr=SR)
            lo = min(int(r["lokey"]) for r in inst.regions)
            hi = max(int(r["hikey"]) for r in inst.regions)
            mid_p, p_seed, s_a, s_b, msha = prepare_midi_for_item(item, midis_dir, bsb, sfz_range=(lo, hi))
            try:
                y_full = sme.render_sfz_midi(sfz_p, mid_p, int(DUR_FULL_S * SR), sr=SR, pb_range=0.0)
                pa_p = clips_dir / f"{item['id']}__A.flac"
                pb_p = clips_dir / f"{item['id']}__B.flac"
                ok, reason, meta = check_and_save_pair(y_full, pa_p, pb_p, sr=SR)
                if not ok:
                    _unlink_quiet(mid_p, pa_p, pb_p)
                    rejected.append({
                        "id": item["id"], "engine": "sfz", "role": item["role"],
                        "probe_cell": item["probe_cell"], "reason": reason,
                    })
                    continue
                assert_no_post_render_collision(
                    mid_p, pa_p, pb_p, msha, meta["flac_sha256_a"], meta["flac_sha256_b"],
                    excl, seen_midi, seen_audio,
                )
                seen_midi.add(msha)
                seen_audio.add(meta["flac_sha256_a"])
                seen_audio.add(meta["flac_sha256_b"])
                completed.append({
                    "id": item["id"],
                    "name": item["name"],
                    "engine": "sfz",
                    "category": item["category"],
                    "role": item["role"],
                    "role_raw": item["role"],
                    "role_rerouted": False,
                    "source": "vsco2_sfz",
                    "selection_seed": SELECTION_SEED,
                    "probe_cell": item["probe_cell"],
                    "pid_seed": p_seed,
                    "seed_a": s_a,
                    "seed_b": s_b,
                    "transpose_st": 0,
                    "sfz_lokey": lo,
                    "sfz_hikey": hi,
                    "phrase_a": str(pa_p.resolve()),
                    "phrase_b": str(pb_p.resolve()),
                    "midi": str(mid_p.resolve()),
                    "midi_sha256": msha,
                    "layer": item["layer"],
                    "hpf_hz": None,
                    "lpf_hz": None,
                    "filter_stages": 0,
                    "soxr_resampled": False,
                    "sr_raw": SR,
                    "split": "train",
                    "topup_pass": int(item.get("topup_pass", 0)),
                    **meta,
                })
                ok_sfz += 1
            except RuntimeError:
                raise
            except Exception:
                _unlink_quiet(mid_p, clips_dir / f"{item['id']}__A.flac", clips_dir / f"{item['id']}__B.flac")
                rejected.append({
                    "id": item["id"], "engine": "sfz", "role": item["role"],
                    "probe_cell": item["probe_cell"], "reason": "sfz_render_exception",
                })
        save_checkpoint(in_progress=True)
        print(f"[SFZ] {ok_sfz}/{len(sfz_sel)} ok in {time.perf_counter()-t0:.1f}s (total={len(completed)})", flush=True)

    # 2. Render VST3 batches via isolated stem-desk-host.exe on 127.0.0.1:8787
    if vst_sel:
        check_host_health(host_url)
    by_eng: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for item in vst_sel:
        by_eng[item["engine"]].append(item)
    bs_map = {
        "surge": max(1, int(args.batch_size_surge)),
        "keyscape": max(1, int(args.batch_size_keyscape)),
        "trilian": max(1, int(args.batch_size_trilian)),
    }
    for eng in ("surge", "keyscape", "trilian"):
        items_e = by_eng.get(eng, [])
        if not items_e:
            continue
        bs = bs_map[eng]
        nb = math.ceil(len(items_e) / bs)
        print(f"[{eng.upper()}] {len(items_e)} patches in {nb} batches (bs={bs})", flush=True)
        for bi in range(nb):
            if free_disk_gb(out_dir) < MIN_FREE_DISK_GB:
                raise SystemExit(f"Aborted: free disk {free_disk_gb(out_dir):.2f} GB < {MIN_FREE_DISK_GB:.1f} GB")
            cur_sz = dir_size_bytes(out_dir)
            if cur_sz > MAX_EXPANSION_BYTES:
                raise SystemExit(f"Aborted: expansion_bank {cur_sz} B > cap {MAX_EXPANSION_BYTES} B")
            bt0 = time.perf_counter()
            chunk = items_e[bi * bs : (bi + 1) * bs]
            slug = f"g05_exp_{eng}_{'tu_' if topup_mode else ''}{bi:03d}"
            ok_r, rej_r = render_rust_chunk(
                chunk, eng, slug, host_url, midis_dir, clips_dir, bsb,
                excl, seen_midi, seen_audio, allow_split_retry=True,
            )
            completed.extend(ok_r)
            rejected.extend(rej_r)
            save_checkpoint(in_progress=True)
            print(
                f"  [{eng.upper()}] batch {bi+1}/{nb}: {len(ok_r)}/{len(chunk)} ok "
                f"in {time.perf_counter()-bt0:.1f}s (total={len(completed)}, rej={len(rejected)}, "
                f"sz={dir_size_bytes(out_dir)/1e6:.1f}MB)",
                flush=True,
            )

    tmp_root = out_dir / "_tmp"
    if tmp_root.is_dir():
        shutil.rmtree(tmp_root, ignore_errors=True)

    ref_post = verify_pinned_refs()
    ref_ok = (ref_pre == ref_post)
    assert ref_ok, "Pinned reference SHAs changed during expansion build!"

    manifest_sha = save_checkpoint(in_progress=False)
    pre_summary_sz = dir_size_bytes(out_dir)
    if pre_summary_sz > MAX_EXPANSION_BYTES:
        raise SystemExit(f"Final expansion_bank {pre_summary_sz} B > cap {MAX_EXPANSION_BYTES} B")

    staged_pub = build_public_summary(
        completed, rejected, out_dir, manifest_sha, excl_sha, new_topup_used, pool_stats, ref_ok,
    )
    staged_pub["total_bytes"] = pre_summary_sz
    staged_pub["total_bytes_pre_summary"] = pre_summary_sz
    staged_pub_p = out_dir / "g05_expansion_summary_staged.json"
    staged_sha = write_json_lf(staged_pub_p, staged_pub, atomic=True)
    post_summary_sz = dir_size_bytes(out_dir)
    if post_summary_sz > MAX_EXPANSION_BYTES:
        raise SystemExit(f"Final expansion_bank {post_summary_sz} B > cap {MAX_EXPANSION_BYTES} B")

    seal_receipt = {
        "schema": "g05_expansion_seal_receipt_v1",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "selection_seed": SELECTION_SEED,
        "topup_used": new_topup_used,
        "builder_script_sha256": sha256_file(Path(__file__)),
        "exclude_hashes_sha256": excl_sha,
        "expansion_manifest_sha256": manifest_sha,
        "staged_public_summary_sha256": staged_sha,
        "n_patches_succeeded": len(completed),
        "n_patches_rejected": len(rejected),
        "total_bytes_pre_summary": pre_summary_sz,
        "total_bytes_post_summary": post_summary_sz,
        "wall_s": round(time.perf_counter() - t_all, 2),
        "pinned_refs_verified": ref_post,
    }
    seal_p = out_dir / "expansion_seal_receipt.json"
    write_json_lf(seal_p, seal_receipt, atomic=True)

    print(
        f"[G05-EXP] DONE ok={len(completed)} rej={len(rejected)} "
        f"bytes={post_summary_sz} wall={time.perf_counter()-t_all:.1f}s "
        f"manifest_sha={manifest_sha} staged_sha={staged_sha}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
