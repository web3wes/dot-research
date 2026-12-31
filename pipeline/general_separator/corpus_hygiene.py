#!/usr/bin/env python3
"""Universal Corpus Hygiene & Compound-Bar Quarantine (`corpus_hygiene.py`).

Audits `corpus_manifest.json` (and optional `surf_round2_manifest.json`) `qa_supervised: true`
solo bars using strict low-false-positive acoustic compound physics so fused multi-instrument
passages (e.g. Pad + Stepped Arp) are never fed as positive single-instrument ground truth
while keeping those full songs intact for unsupervised MixIT training.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import soundfile as sf

GEN_DIR = Path(__file__).resolve().parent
PIPE_ROOT = GEN_DIR.parent
if str(GEN_DIR) not in sys.path:
    sys.path.insert(0, str(GEN_DIR))

from dual_layer_physics import analyze_dual_layer_physics

DEFAULT_CORPUS_MANIFEST = PIPE_ROOT / "models" / "general_separator_bank" / "genre_corpus" / "corpus_manifest.json"
DEFAULT_SURF_MANIFEST = PIPE_ROOT / "models" / "general_separator_bank" / "genre_corpus" / "surf_round2" / "surf_round2_manifest.json"
DEFAULT_BANK_MANIFEST = PIPE_ROOT / "models" / "general_separator_bank" / "bank_manifest.json"


def _check_true_stereo_file(path: Path) -> Tuple[bool, float]:
    """Return `(is_true_stereo, side_to_mid_db)` for a stereo audio file.

    Exact dual-mono (`L == R`) or near-exact dual-mono (`side/mid < -90 dB`) returns False.
    """
    import numpy as np

    if not path.is_file():
        return False, -120.0
    wav, _ = sf.read(str(path), dtype="float32", always_2d=True)
    if wav.ndim != 2 or wav.shape[1] < 2 or wav.shape[0] < 64:
        return False, -120.0
    if np.array_equal(wav[:, 0], wav[:, 1]):
        return False, -120.0
    mid = 0.5 * (wav[:, 0].astype(np.float64) + wav[:, 1].astype(np.float64))
    side = 0.5 * (wav[:, 0].astype(np.float64) - wav[:, 1].astype(np.float64))
    e_mid = float(np.sum(mid * mid)) + 1e-18
    e_side = float(np.sum(side * side))
    ratio_db = float(10.0 * np.log10(max(e_side / e_mid, 1e-12)))
    return bool(ratio_db > -80.0), round(ratio_db, 2)


def audit_bank_stereo_hygiene(
    bank_path: Path = DEFAULT_BANK_MANIFEST,
    *,
    apply: bool = False,
) -> Dict[str, Any]:
    """Audit `bank_manifest.json` (`patches`, `unison_patches`, `vocal_patches`) for exact dual-mono files."""
    if not bank_path.is_file():
        return {"exists": False}
    data = json.loads(bank_path.read_text(encoding="utf-8"))
    bank_root = bank_path.parent
    stats: Dict[str, Dict[str, int]] = {}

    def _resolve_clip(rel_or_abs: Any, fallback_subdir: str) -> Optional[Path]:
        if not rel_or_abs:
            return None
        p = Path(str(rel_or_abs))
        if p.is_file():
            return p
        c1 = bank_root / str(rel_or_abs)
        if c1.is_file():
            return c1
        c2 = bank_root / fallback_subdir / p.name
        if c2.is_file():
            return c2
        return None

    for section, keys, subdir in [
        ("patches", ("phrase_a", "phrase_b", "clip_a", "clip_b", "path"), "clips"),
        ("unison_patches", ("unison_a", "unison_b"), "unison_clips"),
        ("vocal_patches", ("phrase_a", "phrase_b", "clip_a", "clip_b", "path"), "vocal_clips"),
    ]:
        rows = data.get(section, [])
        if not isinstance(rows, list) or not rows:
            continue
        n_total = 0
        n_stereo = 0
        n_dual_mono = 0
        for r in rows:
            n_total += 1
            paths = []
            for k in keys:
                if r.get(k):
                    rp = _resolve_clip(r.get(k), subdir)
                    if rp is not None:
                        paths.append(rp)
            if not paths:
                is_st, s_db = False, -120.0
            else:
                checks = [_check_true_stereo_file(p) for p in paths]
                is_st = all(c[0] for c in checks)
                s_db = min(c[1] for c in checks)
            if is_st:
                n_stereo += 1
            else:
                n_dual_mono += 1
            if apply:
                r["is_true_stereo"] = bool(is_st)
                r["is_dual_mono"] = bool(not is_st)
                r["side_to_mid_db"] = float(s_db)
        stats[section] = {"total": n_total, "true_stereo": n_stereo, "dual_mono": n_dual_mono}

    if apply and stats:
        bak = bank_path.with_name(bank_path.stem + ".pre_stereo_hygiene.bak.json")
        if not bak.exists():
            shutil.copy2(bank_path, bak)
        data["stereo_hygiene_audit"] = stats
        bank_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    return {"exists": True, "applied": apply, "sections": stats}


def _is_strict_compound(m: Dict[str, Any]) -> bool:
    """High-precision compound Pad+Arp/Pluck detector (minimal FP on genuine single instruments)."""
    sust = float(m.get("sust_share", 0.0) or 0.0)
    stacc = float(m.get("stacc_share", 0.0) or 0.0)
    hp_c = float(m.get("hp_env_corr", 1.0) if m.get("hp_env_corr") is not None else 1.0)
    mgap = float(m.get("mod_gap_db", 0.0) or 0.0)
    trough = float(m.get("sust_trough_drop_db", -99.0) if m.get("sust_trough_drop_db") is not None else -99.0)
    hits = float(m.get("stacc_hits_per_sec", 0.0) or 0.0)
    st_mod = float(m.get("stacc_mod_db", 0.0) or 0.0)
    # Strict compound criteria: substantial sustained bed + substantial active staccato layer
    # holding flat through troughs with decoupled envelopes & wide modulation gap
    cond_strict_pad_arp = (
        sust >= 0.25
        and stacc >= 0.22
        and hp_c < 0.28
        and mgap >= 7.5
        and trough >= -3.2
        and hits >= 1.5
        and st_mod >= 11.0
    )
    # Also flag extreme decoupled dual-layer with high hit rate & large modulation gap
    cond_very_decoupled = (
        sust >= 0.30
        and stacc >= 0.16
        and hp_c < 0.18
        and mgap >= 8.5
        and trough >= -2.5
        and hits >= 1.8
    )
    return bool(cond_strict_pad_arp or cond_very_decoupled)


def audit_corpus_manifest(
    manifest_path: Path = DEFAULT_CORPUS_MANIFEST,
    *,
    apply: bool = False,
    stem_kinds: Tuple[str, ...] = ("other",),
    quarantine_all_dual_on_slugs: List[str] | None = None,
) -> Dict[str, Any]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    slug_force = set(quarantine_all_dual_on_slugs or [])
    kind_filter = set(stem_kinds)
    total_qa = 0
    flagged: List[Dict[str, Any]] = []
    dual_but_kept: List[Dict[str, Any]] = []

    for song in data.get("songs", []):
        slug = str(song.get("slug", ""))
        split = str(song.get("split", "train"))
        for bar in song.get("solo_bars", []):
            if not bar.get("qa_supervised", False):
                continue
            if kind_filter and str(bar.get("stem_kind", "")) not in kind_filter:
                continue
            total_qa += 1
            p = Path(str(bar.get("path", "")))
            if not p.is_file():
                continue
            wav, sr = sf.read(str(p), always_2d=True)
            m = analyze_dual_layer_physics(wav.astype("float32"), sr=sr, dominant_slot=False)
            strict = _is_strict_compound(m)
            # Also catch clearly dual bars on slugs where Astra verified chorus multi-layer fusion,
            # OR bars with `is_dual_layer=True` and strong sustained+staccato decoupling
            is_dual = bool(m.get("is_dual_layer", False))
            force_dual = (slug in slug_force) and is_dual
            rec = {
                "slug": slug,
                "split": split,
                "stem_kind": str(bar.get("stem_kind", "")),
                "start_s": float(bar.get("start_s", 0.0) or 0.0),
                "end_s": float(bar.get("end_s", 0.0) or 0.0),
                "path": str(p),
                "strict": strict,
                "is_dual": is_dual,
                "dual_reason": str(m.get("dual_reason", "")),
                "sust": float(m.get("sust_share", 0.0) or 0.0),
                "stacc": float(m.get("stacc_share", 0.0) or 0.0),
                "hp_corr": float(m.get("hp_env_corr", 0.0) or 0.0),
                "mod_gap": float(m.get("mod_gap_db", 0.0) or 0.0),
                "trough": float(m.get("sust_trough_drop_db", 0.0) or 0.0),
                "hits": float(m.get("stacc_hits_per_sec", 0.0) or 0.0),
                "st_mod": float(m.get("stacc_mod_db", 0.0) or 0.0),
                "band_ecorr": float(m.get("band_ecorr", 0.0) or 0.0),
            }
            if strict or force_dual:
                flagged.append(rec)
                if apply:
                    bar["qa_supervised"] = False
                    bar["qa_reason"] = "quarantined_compound_multi_layer"
                    bar["quarantine_metrics"] = {
                        k: rec[k] for k in ("dual_reason", "sust", "stacc", "hp_corr", "mod_gap", "trough", "hits")
                    }
            elif is_dual:
                dual_but_kept.append(rec)

    if apply and flagged:
        bak = manifest_path.with_name(manifest_path.stem + ".pre_quarantine.bak.json")
        if not bak.exists():
            shutil.copy2(manifest_path, bak)
        manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    return {
        "total_qa_before": total_qa,
        "flagged_count": len(flagged),
        "remaining_qa": total_qa - len(flagged) if apply else total_qa,
        "dual_but_kept_count": len(dual_but_kept),
        "flagged": flagged,
        "dual_but_kept": dual_but_kept,
    }


def audit_surf_manifest(
    surf_path: Path = DEFAULT_SURF_MANIFEST,
    *,
    apply: bool = False,
) -> Dict[str, Any]:
    if not surf_path.is_file():
        return {"exists": False}
    data = json.loads(surf_path.read_text(encoding="utf-8"))
    # Only audit instrumental synth SURF bars (vocals naturally combine sustained vowels + consonants)
    keys = [k for k in ("surf_synth_bars", "bars", "solo_bars") if k in data]
    if not keys:
        return {"exists": True, "keys": list(data.keys())}
    total = 0
    quarantined = []
    changed = False
    for key in keys:
        bars = data.get(key, [])
        kept = []
        for rec in bars:
            total += 1
            p = Path(str(rec.get("path", "")))
            if not p.is_file():
                kept.append(rec)
                continue
            wav, sr = sf.read(str(p), always_2d=True)
            m = analyze_dual_layer_physics(wav.astype("float32"), sr=sr, dominant_slot=False)
            if _is_strict_compound(m):
                quarantined.append({
                    "key": key,
                    "slug": str(rec.get("slug", rec.get("song", ""))),
                    "path": str(p),
                    "dual_reason": m.get("dual_reason"),
                    "sust": m.get("sust_share"),
                    "stacc": m.get("stacc_share"),
                    "hp_corr": m.get("hp_env_corr"),
                    "mod_gap": m.get("mod_gap_db"),
                    "trough": m.get("sust_trough_drop_db"),
                })
                changed = True
            else:
                kept.append(rec)
        if apply and changed:
            data[key] = kept
    if apply and changed:
        bak = surf_path.with_name(surf_path.stem + ".pre_quarantine.bak.json")
        if not bak.exists():
            shutil.copy2(surf_path, bak)
        data["n_surf_synth_bars"] = len(data.get("surf_synth_bars", []))
        data["n_surf_vocal_bars"] = len(data.get("surf_vocal_bars", []))
        data["n_quarantined_compound"] = len(quarantined)
        surf_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return {"exists": True, "total": total, "quarantined": len(quarantined), "items": quarantined}


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit & quarantine compound multi-layer positive supervision bars.")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_CORPUS_MANIFEST)
    ap.add_argument("--surf-manifest", type=Path, default=DEFAULT_SURF_MANIFEST)
    ap.add_argument("--bank-manifest", type=Path, default=DEFAULT_BANK_MANIFEST)
    ap.add_argument("--apply", action="store_true", help="Write backup and quarantine flagged bars + stamp stereo hygiene.")
    ap.add_argument("--bank-only", action="store_true", help="Only run bank stereo hygiene audit.")
    args = ap.parse_args()

    if not args.bank_only:
        res = audit_corpus_manifest(args.manifest, apply=args.apply)
        print(
            f"[CorpusHygiene] qa_supervised before={res['total_qa_before']} | "
            f"strict_compound_flagged={res['flagged_count']} | other_dual_kept={res['dual_but_kept_count']} | "
            f"applied={args.apply}",
            flush=True,
        )
        for r in res["flagged"]:
            print(
                f"  FLAG [{r['split']}] {r['slug']} ({r['stem_kind']} {r['start_s']:.0f}-{r['end_s']:.0f}s): "
                f"sust={r['sust']:.2f} stacc={r['stacc']:.2f} hp={r['hp_corr']:+.2f} "
                f"mgap={r['mod_gap']:.1f} trough={r['trough']:+.1f} hits={r['hits']:.1f} ({r['dual_reason']})",
                flush=True,
            )
        for r in res["dual_but_kept"]:
            if "freelance" in r["slug"].lower():
                print(
                    f"  KEPT_FREELANCE [{r['split']}] {r['slug']} ({r['stem_kind']} {r['start_s']:.0f}-{r['end_s']:.0f}s): "
                    f"sust={r['sust']:.2f} stacc={r['stacc']:.2f} hp={r['hp_corr']:+.2f} "
                    f"mgap={r['mod_gap']:.1f} trough={r['trough']:+.1f} hits={r['hits']:.1f} ({r['dual_reason']})",
                    flush=True,
                )

        sres = audit_surf_manifest(args.surf_manifest, apply=args.apply)
        print(f"[SURFHygiene] {json.dumps({k: v for k, v in sres.items() if k != 'items'})}", flush=True)
        for item in sres.get("items", []):
            print(f"  SURF_FLAG {item}", flush=True)

    bres = audit_bank_stereo_hygiene(args.bank_manifest, apply=args.apply)
    print(f"[BankStereoHygiene] {json.dumps(bres)}", flush=True)


if __name__ == "__main__":
    main()
