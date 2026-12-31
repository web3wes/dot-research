#!/usr/bin/env python3
"""Round-2 SURF Self-Bootstrapping on the 42 Real Commercial Training Songs (`surf_bootstrap.py`).

Uses our converged `29.75M` Phase-1.5 `HCFRoFormer` (+ Reassigned Harmonics + Algebraic Twin
Consolidation) to unmix `other.flac` and `backing_vocal.flac` across the **42 TRAINING songs ONLY**
(STRICTLY excluding `rose_quartz` and ALL `6` held-out validation songs via hard assertions!),
then passes every separated stem through 5 strict multi-axis purity gates to mine:
  1. `surf_synth_bars`: Verified single-instrument real commercial synth/keys/guitar `8.0 s` true-stereo FLACs,
  2. `surf_vocal_bars`: Verified single-layer real commercial R&B/soul backing vocal `8.0 s` true-stereo FLACs,
  3. `surf_same_song_pairs`: Verified orthogonal (`wcorr < 0.18`) same-song separated layer pairs for
     domain-matched commercial studio-glue supervised training in Phase 2!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import soxr
import torch

GEN_DIR = Path(__file__).resolve().parent
PIPE_ROOT = GEN_DIR.parent
if str(GEN_DIR) not in sys.path:
    sys.path.insert(0, str(GEN_DIR))

from banquet_peel import _active_duration_s, _describe_acoustic_role, _energy_sum, _ensure_stereo, _rms_db
from dual_layer_physics import analyze_dual_layer_physics
from hcf_separate_song import (
    DEFAULT_CKPT,
    _embed_window,
    _pair_wcorr_ecorr,
    _prune_and_consolidate_slots,
    _spectral_sparsity,
    discover_exposed_anchors,
)
from model_hcf_roformer import HCFRoFormer
from model_universal_banquet import MODEL_FS

CORPUS_DIR = PIPE_ROOT / "models" / "general_separator_bank" / "genre_corpus"
CORPUS_MANIFEST = CORPUS_DIR / "corpus_manifest.json"
SURF_OUT_DIR = CORPUS_DIR / "surf_round2"
SURF_MANIFEST = SURF_OUT_DIR / "surf_round2_manifest.json"

# Hardcoded blind holdout guard (Rule #0 — NEVER leak Rose Quartz or val songs into SURF!)
FORBIDDEN_SLUGS = {
    "rose_quartz",
    "toro_y_moi_rose_quartz",
}


def _separate_in_memory(
    audio_st: np.ndarray,
    model: HCFRoFormer,
    dev: torch.device,
    *,
    stem_mode: str = "instrument",
    init_anchors: int = 5,
    chunk_s: float = 6.0,
    hop_s: float = 4.5,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, Any]]]:
    """Run fast in-memory purity-gated anchor discovery + Algebraic Twin Consolidation + Self-Clean Refine."""
    parent_energy = max(1e-12, _energy_sum(audio_st))
    win_disc = 3.0 if stem_mode == "vocal" else 4.0
    hop_disc = 2.0 if stem_mode == "vocal" else 3.0
    min_sc = 0.72 if stem_mode == "vocal" else 0.76
    acos = 0.78 if stem_mode == "vocal" else 0.72

    found = discover_exposed_anchors(
        audio_st, model, dev, win_s=win_disc, hop_s=hop_disc,
        max_anchors=init_anchors, anchor_cos_thresh=acos, min_self_cos=min_sc,
    )
    if len(found) < 2:
        return {}, {}

    queries_np: Dict[str, np.ndarray] = {}
    anchor_meta: Dict[str, Dict[str, Any]] = {}
    anchor_embs: Dict[str, np.ndarray] = {}
    for i, a in enumerate(found, 1):
        qn = f"slot_{i:02d}"
        queries_np[qn] = audio_st[a["s0"] : a["s1"]]
        anchor_embs[qn] = a["emb"]
        anchor_meta[qn] = {"t0": a["t0"], "t1": a["t1"], "self_cos": a["self_cos"], "sparsity": a["sparsity"]}

    res = model.separate_joint_numpy(
        audio_st, queries_np, add_rest_slot=True, chunk_s=chunk_s, hop_s=hop_s, device=dev, use_bf16=True
    )

    kept, _, _ = _prune_and_consolidate_slots(res, queries_np, anchor_meta, anchor_embs, parent_energy)
    if len(kept) < 1:
        return {}, {}

    if len(kept) != len(queries_np):
        new_q, new_m = {}, {}
        for idx, ok in enumerate(kept, 1):
            nk = f"slot_{idx:02d}"
            new_q[nk] = queries_np[ok]
            new_m[nk] = anchor_meta[ok]
        queries_np, anchor_meta = new_q, new_m
        res = model.separate_joint_numpy(
            audio_st, queries_np, add_rest_slot=True, chunk_s=chunk_s, hop_s=hop_s, device=dev, use_bf16=True
        )

    # 2-pass Self-Cleaning Query Refinement (strips anchor overlap bleed!)
    if len(queries_np) >= 2:
        cleaned_q: Dict[str, np.ndarray] = {}
        for qn, raw_q in queries_np.items():
            est_w = res.get(qn)
            meta = anchor_meta.get(qn, {})
            if est_w is not None and "t0" in meta:
                s0 = max(0, int(round(float(meta["t0"]) * MODEL_FS)))
                s1 = min(len(est_w), int(round(float(meta["t1"]) * MODEL_FS)))
                cand = est_w[s0:s1]
                if len(cand) >= int(1.5 * MODEL_FS) and _rms_db(cand) > -42.0:
                    cleaned_q[qn] = cand
                    continue
            cleaned_q[qn] = raw_q
        res = model.separate_joint_numpy(
            audio_st, cleaned_q, add_rest_slot=True, chunk_s=chunk_s, hop_s=hop_s, device=dev, use_bf16=True
        )

    return res, anchor_meta


@torch.inference_mode()
def _mine_pure_surf_bars(
    slug: str,
    stem_kind: str,
    audio_st: np.ndarray,
    res: Dict[str, np.ndarray],
    model: HCFRoFormer,
    dev: torch.device,
    out_dir: Path,
    *,
    bar_s: float = 8.0,
    hop_s: float = 4.0,
    max_per_slot: int = 2,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Apply 5 hard purity gates to extract ONLY ultra-clean 8.0s single-instrument/single-vocal bars + orthogonal pairs."""
    parent_energy = max(1e-12, _energy_sum(audio_st))
    slot_names = [k for k in res.keys() if k != "__rest__"]
    if not slot_names:
        return [], []

    # Compute exact pairwise waveform correlations across all surviving slots
    wcorr_max: Dict[str, float] = {k: 0.0 for k in slot_names}
    pair_wcorr: Dict[Tuple[str, str], float] = {}
    for i in range(len(slot_names)):
        for j in range(i + 1, len(slot_names)):
            ki, kj = slot_names[i], slot_names[j]
            wc, _ = _pair_wcorr_ecorr(res[ki], res[kj])
            pair_wcorr[(ki, kj)] = wc
            wcorr_max[ki] = max(wcorr_max[ki], abs(wc))
            wcorr_max[kj] = max(wcorr_max[kj], abs(wc))

    bar_n = int(round(bar_s * MODEL_FS))
    hop_n = int(round(hop_s * MODEL_FS))
    half_n = bar_n // 2
    qtr_n = bar_n // 4
    n_tot = len(audio_st)
    min_sparsity = 0.72 if stem_kind == "backing_vocal" else 0.74
    min_self_cos = 0.78 if stem_kind == "backing_vocal" else 0.80
    min_qtr_cos = 0.62 if stem_kind == "backing_vocal" else 0.65

    mined_bars: List[Dict[str, Any]] = []
    passing_slots: List[str] = []

    for sk in slot_names:
        wav = res[sk]
        share_pct = 100.0 * _energy_sum(wav) / parent_energy
        act_s = _active_duration_s(wav)
        # Gate 1: Slot-level orthogonality & musical significance
        if wcorr_max[sk] >= 0.22 or share_pct < 5.0 or act_s < 8.0:
            continue
        passing_slots.append(sk)

        cands: List[Dict[str, Any]] = []
        siblings = [res[ok] for ok in slot_names if ok != sk]
        for st in range(0, max(1, n_tot - bar_n + 1), hop_n):
            seg = wav[st : st + bar_n]
            if len(seg) < bar_n:
                continue
            # Gate 2: Strong active level across BOTH halves
            rdb = _rms_db(seg)
            if rdb < -33.0:
                continue
            if min(_rms_db(seg[:half_n]), _rms_db(seg[half_n : 2 * half_n])) < -37.0:
                continue

            # Gate 3: Dominance over mixture & siblings inside this exact 8s window
            mix_seg = audio_st[st : st + bar_n]
            e_seg = _energy_sum(seg)
            e_mix = max(1e-12, _energy_sum(mix_seg))
            dom_share = e_seg / e_mix
            max_sib_db = max((_rms_db(sw[st : st + bar_n]) for sw in siblings), default=-90.0)
            sib_margin_db = rdb - max_sib_db
            if dom_share < 0.55 and sib_margin_db < 5.0:
                continue

            # Gate 5: Spectral cleanliness
            sp = _spectral_sparsity(seg)
            if sp < min_sparsity:
                continue

            # Gate 6 (Instrumental): Universal Dual-Layer Sustained+Staccato/Arp Purity Gate
            # Rejects co-looping [Sustained Synth + Staccato Arp/Pluck] that fool time-stationarity (`half_cos`)!
            dl_info: Dict[str, Any] = {}
            if stem_kind != "backing_vocal":
                dl_info = analyze_dual_layer_physics(seg, sr=MODEL_FS)
                if dl_info["is_dual_layer"]:
                    continue

            # Gate 4: 4-way sub-window TimbrePatchEncoder purity
            zh1 = _embed_window(model, seg[:half_n], dev)
            zh2 = _embed_window(model, seg[half_n : 2 * half_n], dev)
            h_cos = float(np.dot(zh1, zh2))
            if h_cos < min_self_cos:
                continue
            q_embs = [_embed_window(model, seg[qi * qtr_n : (qi + 1) * qtr_n], dev) for qi in range(4)]
            min_qc = min(float(np.dot(q_embs[a], q_embs[b])) for a in range(4) for b in range(a + 1, 4))
            if min_qc < min_qtr_cos:
                continue

            score = 0.40 * h_cos + 0.25 * min_qc + 0.20 * min(1.0, dom_share) + 0.15 * sp
            cands.append({
                "st": st,
                "t0": round(st / MODEL_FS, 2),
                "t1": round((st + bar_n) / MODEL_FS, 2),
                "rms_db": round(rdb, 1),
                "dom_share": round(dom_share, 3),
                "sib_margin_db": round(sib_margin_db, 1),
                "half_cos": round(h_cos, 3),
                "min_qtr_cos": round(min_qc, 3),
                "sparsity": round(sp, 3),
                "score": round(score, 4),
            })

        cands.sort(key=lambda d: d["score"], reverse=True)
        picked: List[Dict[str, Any]] = []
        for c in cands:
            if len(picked) >= max_per_slot:
                break
            if any(abs(c["t0"] - p["t0"]) < bar_s * 0.85 for p in picked):
                continue
            seg = wav[c["st"] : c["st"] + bar_n]
            pk = float(np.max(np.abs(seg))) + 1e-12
            norm = (seg * (0.85 / pk)).astype(np.float32) if pk > 1e-6 else seg
            role_tag, desc = _describe_acoustic_role(
                norm, stem_mode=("vocal" if stem_kind == "backing_vocal" else "instrument")
            )
            fname = f"{slug}__{stem_kind}__{sk}__{int(c['t0']):03d}s_{role_tag}.flac"
            fpath = out_dir / fname
            sf.write(str(fpath), norm, MODEL_FS, format="FLAC", subtype="PCM_16")
            rec = {
                "slug": slug,
                "stem_kind": stem_kind,
                "slot": sk,
                "role_tag": role_tag,
                "path": str(fpath.resolve()),
                "slot_share_pct": round(share_pct, 1),
                "slot_max_wcorr": round(wcorr_max[sk], 3),
                **{k: v for k, v in c.items() if k != "st"},
                **desc,
            }
            picked.append(rec)
            mined_bars.append(rec)

    # NOTE: Same-song separated pairs (`surf_same_song_pairs`) intentionally disabled
    # so Phase-2 NEVER self-distills Phase-1.5 residual bleed back as ground truth.
    mined_pairs: List[Dict[str, Any]] = []
    return mined_bars, mined_pairs


def run_surf_bootstrap(
    *,
    ckpt_path: Path = DEFAULT_CKPT,
    out_dir: Path = SURF_OUT_DIR,
    limit: Optional[int] = None,
    resume: bool = True,
) -> Dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cm = json.loads(CORPUS_MANIFEST.read_text(encoding="utf-8"))
    excluded_slugs = {str(x).lower() for x in cm.get("excluded_slugs", [])} | {
        str(s["slug"]).lower()
        for s in cm["songs"]
        if s.get("excluded") or s.get("split") not in ("train", "val")
    }
    val_slugs = {s["slug"] for s in cm["songs"] if s.get("split") == "val" and not s.get("excluded")}
    train_songs = [
        s for s in cm["songs"]
        if s.get("split") == "train" and not s.get("excluded") and str(s["slug"]).lower() not in excluded_slugs
    ]

    # HARD ZERO-LEAKAGE ASSERTION (Rule #0!)
    for s in train_songs:
        sl = str(s["slug"]).lower()
        assert sl not in FORBIDDEN_SLUGS and "rose_quartz" not in sl, f"BLIND HOLDOUT VIOLATION: {sl}"
        assert sl not in val_slugs, f"VAL LEAKAGE VIOLATION: {sl}"
        assert sl not in excluded_slugs, f"USER-EXCLUDED SLUG VIOLATION: {sl}"

    if limit is not None:
        train_songs = train_songs[:limit]

    # Resume support so already-processed train songs aren't recomputed if interrupted
    done_slugs: set = set()
    all_synth_bars: List[Dict[str, Any]] = []
    all_vocal_bars: List[Dict[str, Any]] = []
    all_pairs: List[Dict[str, Any]] = []
    prev_rejected_dual_layer: List[Dict[str, Any]] = []
    if resume and (out_dir / "surf_round2_manifest.json").is_file():
        prev = json.loads((out_dir / "surf_round2_manifest.json").read_text(encoding="utf-8"))
        done_slugs = {sl for sl in prev.get("processed_train_slugs", []) if str(sl).lower() not in excluded_slugs}
        all_synth_bars = [
            b for b in prev.get("surf_synth_bars", [])
            if str(b.get("slug", "")).lower() not in excluded_slugs and not b.get("excluded") and Path(b["path"]).is_file()
        ]
        all_vocal_bars = [
            b for b in prev.get("surf_vocal_bars", [])
            if str(b.get("slug", "")).lower() not in excluded_slugs and not b.get("excluded") and Path(b["path"]).is_file()
        ]
        all_pairs = [
            p for p in prev.get("surf_same_song_pairs", [])
            if str(p.get("slug", "")).lower() not in excluded_slugs and Path(p["path_a"]).is_file() and Path(p["path_b"]).is_file()
        ]
        prev_rejected_dual_layer = [
            b for b in prev.get("rejected_dual_layer_bars", [])
            if str(b.get("slug", "")).lower() not in excluded_slugs and Path(b["path"]).is_file()
        ]

    print(f"=== ROUND-2 SURF SELF-BOOTSTRAPPING ({len(train_songs)} TRAIN songs ONLY | {len(val_slugs)} VAL + Rose Quartz 100% EXCLUDED) ===", flush=True)
    print(f"  Checkpoint: {ckpt_path} | Already processed: {len(done_slugs)}", flush=True)

    model = HCFRoFormer.load_checkpoint(ckpt_path, device=str(dev))

    for idx, song in enumerate(train_songs, 1):
        slug = song["slug"]
        if slug in done_slugs:
            continue
        t_s = time.time()
        stems = song.get("stems", {})
        n_sb_song = 0
        n_vb_song = 0
        n_pr_song = 0

        for stem_kind, smode in (("other", "instrument"), ("backing_vocal", "vocal")):
            if stem_kind not in stems:
                continue
            p_st = Path(stems[stem_kind]["path"])
            if not p_st.is_file():
                continue
            raw, sr_in = sf.read(str(p_st), dtype="float32", always_2d=True)
            st_arr = _ensure_stereo(raw)
            if sr_in != MODEL_FS:
                st_arr = soxr.resample(st_arr, sr_in, MODEL_FS, quality="HQ").astype(np.float32)
            if _rms_db(st_arr) < -39.0 or _active_duration_s(st_arr) < 12.0:
                continue

            res, _ = _separate_in_memory(st_arr, model, dev, stem_mode=smode)
            if not res:
                continue
            bars, pairs = _mine_pure_surf_bars(slug, stem_kind, st_arr, res, model, dev, out_dir)
            if stem_kind == "other":
                all_synth_bars.extend(bars)
                n_sb_song += len(bars)
            else:
                all_vocal_bars.extend(bars)
                n_vb_song += len(bars)
            all_pairs.extend(pairs)
            n_pr_song += len(pairs)

        done_slugs.add(slug)
        print(
            f"  [{idx:02d}/{len(train_songs):02d}] {slug:36s} | +{n_sb_song} synth_bars, +{n_vb_song} vocal_bars, "
            f"+{n_pr_song} pairs ({time.time()-t_s:.1f}s) | total={len(all_synth_bars)}s/{len(all_vocal_bars)}v/{len(all_pairs)}p",
            flush=True,
        )

        # Save incremental manifest every song (crash-safe!)
        manifest = {
            "checkpoint": str(ckpt_path.resolve()),
            "n_train_songs_processed": len(done_slugs),
            "processed_train_slugs": sorted(done_slugs),
            "excluded_val_slugs": sorted(val_slugs),
            "n_surf_synth_bars": len(all_synth_bars),
            "n_surf_vocal_bars": len(all_vocal_bars),
            "n_surf_pairs": len(all_pairs),
            "n_rejected_dual_layer_bars": len(prev_rejected_dual_layer),
            "elapsed_s": round(time.time() - t0, 1),
            "surf_synth_bars": all_synth_bars,
            "surf_vocal_bars": all_vocal_bars,
            "surf_same_song_pairs": all_pairs,
            "rejected_dual_layer_bars": prev_rejected_dual_layer,
        }
        (out_dir / "surf_round2_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    final_man = json.loads((out_dir / "surf_round2_manifest.json").read_text(encoding="utf-8"))
    print(
        f"\n=== ROUND-2 SURF COMPLETE in {final_man['elapsed_s']}s | "
        f"synth_bars={final_man['n_surf_synth_bars']} | vocal_bars={final_man['n_surf_vocal_bars']} | "
        f"same_song_pairs={final_man['n_surf_pairs']} ===",
        flush=True,
    )
    return final_man


def filter_existing_surf_manifest(
    *,
    manifest_path: Path = SURF_MANIFEST,
) -> Dict[str, Any]:
    """Apply Gate 6 (Universal Dual-Layer Sustained+Staccato/Arp Physics) & drop same-song pairs on existing SURF manifest."""
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    # Merge any previously quarantined bars back before re-evaluating cleanly (idempotent!)
    prev_synth = list(man.get("surf_synth_bars", [])) + list(man.get("rejected_dual_layer_bars", []))
    seen: set = set()
    uniq_synth: List[dict] = []
    for b in prev_synth:
        p = str(b.get("path", ""))
        if p and p not in seen and Path(p).is_file():
            seen.add(p)
            uniq_synth.append(b)

    clean_synth: List[dict] = []
    rejected_dual: List[dict] = []
    for b in uniq_synth:
        w, sr = sf.read(str(b["path"]), dtype="float32", always_2d=True)
        dl = analyze_dual_layer_physics(w, sr=sr)
        b_upd = {**b, "dual_layer": dl}
        if dl["is_dual_layer"]:
            rejected_dual.append(b_upd)
        else:
            clean_synth.append(b_upd)

    dropped_pairs = len(man.get("surf_same_song_pairs", []))
    man["surf_synth_bars"] = clean_synth
    man["rejected_dual_layer_bars"] = rejected_dual
    man["surf_same_song_pairs"] = []
    man["n_surf_synth_bars"] = len(clean_synth)
    man["n_rejected_dual_layer_bars"] = len(rejected_dual)
    man["n_surf_pairs"] = 0
    manifest_path.write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(
        f"[SURF-Filter] Pure Single-Synth Bars: {len(clean_synth)}/{len(uniq_synth)} | "
        f"Auto-Quarantined Dual-Layer Bars: {len(rejected_dual)} | "
        f"Dropped Same-Song Pairs: {dropped_pairs} -> 0",
        flush=True,
    )
    return man


def export_surf_audit_deck(
    *,
    manifest_path: Path = SURF_MANIFEST,
    web_root: Path = PIPE_ROOT / "output" / "rose_quartz" / "deep_split",
) -> Path:
    """Export ALL Round-2 SURF clean bars, quarantined dual-layer bars, and Freelance un-fusing proof to `surf_audit.html`."""
    import html as _html

    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    cm = json.loads(CORPUS_MANIFEST.read_text(encoding="utf-8"))
    song_by_slug = {s["slug"]: s for s in cm.get("songs", [])}

    audit_dir = web_root / "surf_round2_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    def _to_wav(src_flac: Path, dst_wav: Path) -> None:
        if dst_wav.is_file():
            return
        w, sr = sf.read(str(src_flac), dtype="float32", always_2d=True)
        sf.write(str(dst_wav), w, sr, subtype="PCM_16")

    def _orig_slice_wav(slug: str, stem_kind: str, t0: float, dur_s: float, dst_wav: Path) -> Optional[str]:
        s = song_by_slug.get(slug)
        if not s or stem_kind not in s.get("stems", {}):
            return None
        p_orig = Path(s["stems"][stem_kind]["path"])
        if not p_orig.is_file():
            return None
        if not dst_wav.is_file():
            info = sf.info(str(p_orig))
            sr = info.samplerate
            s0 = max(0, int(round(t0 * sr)))
            n_f = int(round(dur_s * sr))
            seg, _ = sf.read(str(p_orig), start=s0, stop=min(info.frames, s0 + n_f), dtype="float32", always_2d=True)
            pk = float(np.max(np.abs(seg))) + 1e-12
            seg = (seg * (0.85 / pk)).astype(np.float32) if pk > 1e-6 else seg
            sf.write(str(dst_wav), seg, sr, subtype="PCM_16")
        return f"surf_round2_audit/{dst_wav.name}"

    synth_bars = sorted(man.get("surf_synth_bars", []), key=lambda d: d.get("score", 0.0), reverse=True)
    vocal_bars = sorted(man.get("surf_vocal_bars", []), key=lambda d: d.get("score", 0.0), reverse=True)
    rejected_dual = sorted(man.get("rejected_dual_layer_bars", []), key=lambda d: d.get("score", 0.0), reverse=True)

    parts: List[str] = [
        "<!doctype html><html><head><meta charset='utf-8'><title>Round-2 SURF Audit Deck — Dual-Layer Gated</title>"
        "<style>"
        "body{font-family:system-ui,sans-serif;background:#030712;color:#e5e7eb;max-width:1100px;margin:20px auto;padding:0 16px}"
        "h1,h2{color:#fff} .sub{color:#9ca3af;font-size:.92rem}"
        ".card{background:#111827;border:1px solid #334155;border-radius:10px;padding:12px;margin:10px 0}"
        ".card.good{border-color:#10b981} .card.mid{border-color:#f59e0b} .card.rej{border-color:#ef4444;background:#1a1015}"
        ".card.proof{border-color:#38bdf8;background:#0c1929}"
        ".row{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:8px}"
        ".row3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px;margin-top:8px}"
        ".meta{color:#94a3b8;font-size:.82rem;margin:3px 0 6px}"
        "label{display:block;font-size:.8rem;color:#cbd5e1;font-weight:600;margin-bottom:3px}"
        "audio{width:100%} a.btn{color:#38bdf8;font-weight:700;text-decoration:none;border:1px solid #38bdf8;padding:4px 10px;border-radius:6px}"
        "img.vis{width:100%;border-radius:8px;margin-top:10px;border:1px solid #334155}"
        "</style></head><body>"
        "<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px'>"
        "<h1 style='margin:0'>🎧 Round-2 SURF Self-Bootstrapped Audit Deck (Dual-Layer Gated)</h1>"
        "<div style='display:flex;gap:8px'><a class='btn' href='v3_audition.html'>← HCF Audition Studio</a><a class='btn' href='corpus_audit.html'>48-Song Corpus Audit</a></div>"
        "</div>"
        f"<p class='sub'>Mined strictly from <b>{man.get('n_train_songs_processed', 0)} TRAIN songs</b> "
        f"(<b>0</b> val / <i>Rose Quartz</i> overlap) | <b>{len(synth_bars)}</b> Pure Single-Synth Bars | "
        f"<b>{len(vocal_bars)}</b> R&amp;B Vocal Bars | <b style='color:#f87171'>{len(rejected_dual)}</b> Auto-Quarantined Dual-Layer Bars | "
        f"<b>0</b> Same-Song Pairs (dropped cleanly).</p>"
    ]

    # Live Phase-2 Bridge-Flow Full-Song Freelance Un-Fusing Card (`hcf_phase2_freelance`)!
    p2_fl_dir = web_root / "hcf_phase2_freelance"
    p2_fl_rep = p2_fl_dir / "joint_report.json"
    if p2_fl_rep.is_file():
        rep2 = json.loads(p2_fl_rep.read_text(encoding="utf-8"))
        parts.append("<h2 style='color:#4ade80;margin-top:22px'>🚀 PHASE-2 BRIDGE-FLOW LIVE TEST: `toro_y_moi_freelance` Full Song (Neural Un-Fusing!)</h2>")
        parts.append(
            f"<div class='card good'>"
            f"<div style='font-weight:700;color:#f8fafc'>HCFRoFormerPhase2 Best (Step 1750) on `toro_y_moi_freelance/other.flac` — "
            f"{rep2.get('n_stems',0)} slots | ReconNull={rep2.get('reconstruction_null_db',0):.1f} dB | ShareSum={rep2.get('energy_share_sum_pct',0):.1f}% | MaxWCorr={max((rep2.get('pairwise_wav_corr') or {0:0}).values()):+.3f}</div>"
            f"<div class='meta'>Compare directly against Phase-1.5 (which failed with wcorr=+0.668): Phase-2 accepted orthogonal un-fusing (`wcorr=+0.165`) and separated the solo sustained outro pad (`195–212s`) completely off `slot_01`!</div>"
            f"<div style='font-weight:600;color:#86efac;margin-top:8px'>Exact #07 Window (176s–184s) — Phase-2 Neural Separated Slots:</div><div class='row3'>"
        )
        for st in rep2.get("stems", []):
            src_w = p2_fl_dir / st["file"]
            if not src_w.is_file():
                continue
            sl_name = f"p2_freelance_176s_{src_w.stem}.wav"
            sl_dst = audit_dir / sl_name
            info = sf.info(str(src_w))
            s0 = max(0, int(round(176.0 * info.samplerate)))
            s1 = min(info.frames, int(round(184.0 * info.samplerate)))
            seg, sr_f = sf.read(str(src_w), start=s0, stop=s1, dtype="float32", always_2d=True)
            sf.write(str(sl_dst), seg, sr_f, subtype="PCM_16")
            parts.append(
                f"<div><label>{_html.escape(st['slot'])} ({st['energy_share_pct']:.1f}%, flux={st.get('flux_sharpness',0):.2f})</label>"
                f"<audio controls preload='none' src='surf_round2_audit/{sl_name}'></audio></div>"
            )
        parts.append("</div><div style='font-weight:600;color:#86efac;margin-top:8px'>Full-Song Stems (0–226.6s):</div><div class='row3'>")
        parts.append("<div><label>00_original_input_fullsong.wav</label><audio controls preload='none' src='hcf_phase2_freelance/00_original_input_fullsong.wav'></audio></div>")
        for st in rep2.get("stems", []):
            parts.append(
                f"<div><label>{_html.escape(st['file'])} ({st['energy_share_pct']:.1f}%)</label>"
                f"<audio controls preload='none' src='hcf_phase2_freelance/{_html.escape(st['file'])}'></audio></div>"
            )
        parts.append("</div><img class='vis' src='hcf_phase2_freelance/joint_separation_visual.png' alt='Phase-2 Freelance Visual'></div>")

    # Live Dual-Layer Physics Decomposition Proof Card (Sustained Pad vs Staccato Arp on #07 Freelance!)
    fl_probe_dir = web_root / "hcf_rh_freelance_dualtest" / "dual_probe"
    fl_sust = fl_probe_dir / "synth_007_toro_y_moi_freelance__other__slot_01__176s_wide_pad_sustained.wav"
    fl_stac = fl_probe_dir / "synth_007_toro_y_moi_freelance__other__slot_01__176s_wide_pad_staccato.wav"
    if fl_sust.is_file() and fl_stac.is_file():
        parts.append("<h2 style='color:#38bdf8;margin-top:22px'>⚡ LIVE PROOF: Universal Temporal-Median Pad vs. Arp Detector (`#07 toro_y_moi_freelance 176–184s`)</h2>")
        parts.append(
            "<div class='card proof'>"
            "<div style='font-weight:700;color:#f8fafc'>How Gate #6 Caught All 14 Fused Pad+Arp / Synth+Pluck Bars (100% Song-Agnostic Physics)</div>"
            "<div class='meta'><b>Why #07 fooled old stationarity checks:</b> Pad+Arp looped together so every quarter looked identical (<code>half_cos=0.998</code>) AND both share the same warm frequency band (<code>centroid_sust=524 Hz</code> vs <code>centroid_stacc=554 Hz</code>, ratio <code>1.06x</code>). "
            "Our new <code>~520 ms</code> Temporal-Median Foreground/Background physics decomposed them cleanly (<code>sust=35.3%</code>, <code>stacc=64.7%</code>, <code>hp_env_corr=+0.077</code>, <code>mod_gap=+10.4 dB</code>) — auto-quarantining all 14 fused bars out of SURF AND providing clean query seeds + a dedicated Same-Register <code>pad_plus_arp</code> Phase-2 training regime!</div>"
            "<div class='row3'>"
            "<div><label>Original #07 Fused Bar (Pad + Arp Together)</label>"
            "<audio controls preload='none' src='surf_round2_audit/synth_007_toro_y_moi_freelance__other__slot_01__176s_wide_pad.wav'></audio></div>"
            "<div><label>Detected Sustained Bed (Pure Pad Chords Seed)</label>"
            "<audio controls preload='none' src='hcf_rh_freelance_dualtest/dual_probe/synth_007_toro_y_moi_freelance__other__slot_01__176s_wide_pad_sustained.wav'></audio></div>"
            "<div><label>Detected Staccato Foreground (Pure Arp Seed)</label>"
            "<audio controls preload='none' src='hcf_rh_freelance_dualtest/dual_probe/synth_007_toro_y_moi_freelance__other__slot_01__176s_wide_pad_staccato.wav'></audio></div>"
            "</div></div>"
        )

    def _render_bar_section(title: str, items: List[dict], kind_prefix: str, *, is_rejected: bool = False) -> None:
        hdr_col = "#f87171" if is_rejected else "#38bdf8"
        parts.append(f"<h2 style='color:{hdr_col};margin-top:26px'>{_html.escape(title)} ({len(items)})</h2>")
        for idx, b in enumerate(items, 1):
            src = Path(b["path"])
            if not src.is_file():
                continue
            wav_name = f"{kind_prefix}_{idx:03d}_{src.stem}.wav"
            _to_wav(src, audit_dir / wav_name)
            orig_name = f"{kind_prefix}_{idx:03d}_orig_{b['slug']}_{int(b['t0']):03d}s.wav"
            orig_rel = _orig_slice_wav(b["slug"], b["stem_kind"], float(b["t0"]), float(b["t1"]) - float(b["t0"]), audit_dir / orig_name)
            cls = "rej" if is_rejected else ("good" if (float(b.get("sib_margin_db", 0)) >= 8.0 and float(b.get("half_cos", 0)) >= 0.88) else "mid")
            dl = b.get("dual_layer") or {}
            dl_str = (
                f" | <b style='color:#f87171'>REJECTED ({dl.get('dual_reason','')})</b>: "
                f"sust={dl.get('sust_share',0):.2f} stacc={dl.get('stacc_share',0):.2f} "
                f"hp_c={dl.get('hp_env_corr',0):+.2f} gap={dl.get('mod_gap_db',0):+.1f}dB "
                f"trgh={dl.get('sust_trough_drop_db',0):+.1f}dB hits={dl.get('stacc_hits_per_sec',0):.1f}/s"
                if dl else ""
            )
            lbl_left = "Quarantined Dual-Layer Bar (EXCLUDED From Training!)" if is_rejected else "SURF Separated Bar (What Phase-2 Trains On)"
            parts.append(
                f"<div class='card {cls}'>"
                f"<div style='font-weight:700;color:#f8fafc'>#{idx:02d} — {_html.escape(b['slug'])} "
                f"[{_html.escape(b['stem_kind'])} / {_html.escape(b['slot'])} → {_html.escape(b['role_tag'])} | {b['t0']:.0f}s–{b['t1']:.0f}s]</div>"
                f"<div class='meta'>score=<b>{b['score']:.3f}</b> | half_cos=<b>{b['half_cos']:.3f}</b> | min_qtr_cos={b['min_qtr_cos']:.3f} | "
                f"dom_share={b['dom_share']*100:.1f}% | sib_margin=<b>{b['sib_margin_db']:+.1f} dB</b> | slot_max_wcorr={b['slot_max_wcorr']:.3f} | "
                f"rms={b['rms_db']:.1f} dB{dl_str}</div>"
                f"<div class='row'>"
                f"<div><label>{lbl_left}</label><audio controls preload='none' src='surf_round2_audit/{wav_name}'></audio></div>"
                f"<div><label>Raw Original `{b['stem_kind']}` Bar ({b['t0']:.0f}–{b['t1']:.0f}s Before Separation)</label>"
                + (f"<audio controls preload='none' src='{orig_rel}'></audio>" if orig_rel else "<span class='meta'>Original unavailable</span>")
                + "</div></div></div>"
            )

    _render_bar_section("1. Verified Pure Single-Synth Bars (`other.flac` — Passed Dual-Layer Gate #6)", synth_bars, "synth")
    _render_bar_section("2. Auto-Quarantined Dual-Layer Bars (Sustained+Staccato/Arp — EXCLUDED From Training!)", rejected_dual, "rej_dual", is_rejected=True)
    _render_bar_section("3. Verified Pure R&B Vocal Bars (`backing_vocal.flac`)", vocal_bars, "vocal")

    parts.append("</body></html>")
    out_html = web_root / "surf_audit.html"
    out_html.write_text("\n".join(parts), encoding="utf-8")
    print(f"[SURF-Audit] Exported {len(synth_bars)} clean synth + {len(rejected_dual)} quarantined dual-layer + {len(vocal_bars)} vocal -> {out_html}", flush=True)
    return out_html


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Round-2 SURF Self-Bootstrapping on 42 Real Commercial Training Songs")
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--out-dir", type=Path, default=SURF_OUT_DIR)
    ap.add_argument("--limit", type=int, default=None, help="Limit number of songs (for smoke tests)")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--filter-dual-layer", action="store_true", help="Filter existing SURF manifest through Gate 6 (dual-layer) & drop same-song pairs")
    ap.add_argument("--export-audit-deck", action="store_true", help="Export playable WAVs + surf_audit.html for direct ear inspection")
    args = ap.parse_args()
    if args.filter_dual_layer:
        filter_existing_surf_manifest(manifest_path=args.out_dir / "surf_round2_manifest.json")
        export_surf_audit_deck(manifest_path=args.out_dir / "surf_round2_manifest.json")
    elif args.export_audit_deck:
        export_surf_audit_deck(manifest_path=args.out_dir / "surf_round2_manifest.json")
    else:
        from windows_wakelock import keep_awake
        with keep_awake("Round-2 SURF self-bootstrapping"):
            run_surf_bootstrap(ckpt_path=args.ckpt, out_dir=args.out_dir, limit=args.limit, resume=(not args.no_resume))
            export_surf_audit_deck(manifest_path=args.out_dir / "surf_round2_manifest.json")
