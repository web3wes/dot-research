#!/usr/bin/env python3
"""Full-Song Zero-Shot Joint Competitive Separator (`hcf_separate_song.py`).

Replaces greedy iterative subtraction (`banquet_peel.py`) with `HCF-RoFormer`'s
**Peel-to-Discover, Joint-to-Separate** competitive multi-slot engine:

  1. Zero-Shot Exposed-Anchor Discovery (100% song-agnostic):
     Scans 100% of the song (`0.0 s -> end`) in 4.0 s windows (2.0 s hop), scoring every
     active window for single-instrument exposure (spectral sparsity + half-to-half
     `TimbrePatchEncoder` self-consistency + loudness margin), then greedily selects up to
     `K` mutually distinct timbre anchors (`cos < anchor_cos_thresh`).
  2. Simultaneous Joint Competitive `K + REST` Full-Song Separation:
     Runs all `K` discovered anchors + Open-World `REST` simultaneously through
     `HCFRoFormer.separate_joint_numpy` so every instrument competes directly at every
     `(band, time)` frame with bit-exact mixture conservation (`ReconNull < -100 dB`).
  3. Self-Refining Open-World `REST` Discovery (Round 2):
     If `REST` retains significant distinct audio (`>= rest_expand_pct` energy share and
     an exposed window with timbre `cos < 0.72` against all existing anchors), adds the
     newly exposed anchor to the SAME joint query set (`K -> K+1`) and re-runs ONE clean
     joint competitive pass on the UNTOUCHED original mixture (zero iterative-subtraction drift!).
  4. Full-Song Acoustic Audit & Report (`joint_report.json`):
     Verifies bit-exact `ReconNull`, energy shares, active durations, acoustic descriptors,
     and pairwise envelope/timbre separation matrix across 100% of the song.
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

from banquet_peel import _active_duration_s, _describe_acoustic_role, _energy_sum, _ensure_stereo, _env_100ms, _rms_db
from dual_layer_physics import analyze_dual_layer_physics, decompose_sustained_vs_staccato, extract_dual_layer_seeds
from model_hcf_roformer import HCFRoFormer
from model_universal_banquet import MODEL_FS
from repeated_section_discovery import discover_repeated_section_residuals
from spatial_mwf_refine import refine_stems_spatial_mwf

PHASE2_CKPT = PIPE_ROOT / "models" / "banquet" / "hcf_phase2_bridge" / "hcf_phase2_best.ckpt"
RH_CONT_CKPT = PIPE_ROOT / "models" / "banquet" / "hcf_v2_29m_rh_cont" / "hcf_phase1_best.ckpt"
RH_CKPT = PIPE_ROOT / "models" / "banquet" / "hcf_v2_29m_rh" / "hcf_phase1_best.ckpt"
REAL_CKPT = PIPE_ROOT / "models" / "banquet" / "hcf_v2_29m_real" / "hcf_phase1_best.ckpt"
DEFAULT_CKPT = (
    PHASE2_CKPT if PHASE2_CKPT.is_file()
    else (RH_CONT_CKPT if RH_CONT_CKPT.is_file()
          else (RH_CKPT if RH_CKPT.is_file()
                else (REAL_CKPT if REAL_CKPT.is_file()
                      else (PIPE_ROOT / "models" / "banquet" / "hcf_v2_29m" / "hcf_phase1_best.ckpt"))))
)
FALLBACK_CKPT = PIPE_ROOT / "models" / "banquet" / "hcf_phase1b" / "hcf_phase1_best.ckpt"


def load_any_hcf_checkpoint(ckpt_path: Path, device: str = "cuda"):
    """Auto-load either Phase-2 (`HCFRoFormerPhase2`) or Phase-1/1.5 (`HCFRoFormer`) checkpoint cleanly."""
    meta = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    mtype = meta.get("model_type", "")
    del meta
    if mtype == "HCFRoFormerPhase2":
        from model_bridge_flow import HCFRoFormerPhase2
        return HCFRoFormerPhase2.load_checkpoint(ckpt_path, device=device)
    return HCFRoFormer.load_checkpoint(ckpt_path, device=device)


def _spectral_sparsity(seg_st: np.ndarray, sr: int = MODEL_FS) -> float:
    """Measure frequency-bin concentration (higher = cleaner single instrument, lower = dense multi-instrument wall)."""
    mono = 0.5 * (seg_st[:, 0] + seg_st[:, 1])
    n_fft = 2048
    hop = 512
    win = np.hanning(n_fft).astype(np.float32)
    n_f = max(1, (len(mono) - n_fft) // hop)
    gini_vals = []
    for i in range(0, n_f, max(1, n_f // 32)):
        frame = mono[i * hop : i * hop + n_fft] * win
        mag = np.abs(np.fft.rfft(frame)) + 1e-12
        # Spectral flatness complement: 1 - (geo_mean / arith_mean) in [0, 1]
        log_m = float(np.mean(np.log(mag)))
        sfm = math.exp(log_m) / float(np.mean(mag))
        gini_vals.append(1.0 - sfm)
    return float(np.mean(gini_vals)) if gini_vals else 0.0


@torch.inference_mode()
def _embed_window(model: HCFRoFormer, seg_st: np.ndarray, dev: torch.device) -> np.ndarray:
    pk = float(np.max(np.abs(seg_st))) + 1e-9
    norm = (seg_st * (0.85 / pk)).astype(np.float32)
    t = torch.from_numpy(norm.T.copy()).unsqueeze(0).to(dev)
    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        _, z = model.timbre_encoder(t)
    z_np = z[0].float().cpu().numpy()
    return z_np / (np.linalg.norm(z_np) + 1e-9)


@torch.inference_mode()
def discover_exposed_anchors(
    audio_st: np.ndarray,
    model: HCFRoFormer,
    dev: torch.device,
    *,
    win_s: float = 4.0,
    hop_s: float = 2.0,
    max_anchors: int = 5,
    anchor_cos_thresh: float = 0.72,
    min_rms_rel_db: float = -12.0,
    min_self_cos: float = 0.76,
    min_sparsity: float = 0.75,
    reject_dual_layer: bool = False,
    existing_embs: Optional[List[np.ndarray]] = None,
) -> List[Dict[str, Any]]:
    """Zero-shot scan across 100% of `audio_st` to find clean, mutually distinct single-instrument anchors."""
    n = len(audio_st)
    win_n = int(round(win_s * MODEL_FS))
    hop_n = int(round(hop_s * MODEL_FS))
    parent_rms = _rms_db(audio_st)
    # Universal adaptive floor (down to -48 dB so quiet solo high chimes/bells/outros aren't discarded!)
    rms_floor = max(-48.0, parent_rms + min_rms_rel_db)
    quiet_floor = max(-48.0, parent_rms - 18.0)

    candidates: List[Dict[str, Any]] = []
    quiet_candidates: List[Dict[str, Any]] = []
    half = win_n // 2
    for st in range(0, max(1, n - win_n + 1), hop_n):
        seg = audio_st[st : st + win_n]
        if len(seg) < win_n:
            continue
        rdb = _rms_db(seg)
        if rdb < quiet_floor:
            continue
        is_quiet_solo = rdb < rms_floor
        # Ensure BOTH halves are active so the window isn't half-silent
        r1 = _rms_db(seg[:half])
        r2 = _rms_db(seg[half : 2 * half])
        eff_floor = quiet_floor if is_quiet_solo else rms_floor
        if min(r1, r2) < eff_floor - 4.0:
            continue
        z_full = _embed_window(model, seg, dev)
        z_h1 = _embed_window(model, seg[:half], dev)
        z_h2 = _embed_window(model, seg[half : 2 * half], dev)
        self_cos = float(np.dot(z_h1, z_h2))
        sparsity = _spectral_sparsity(seg)
        # Physics-aware purity gate: harmonic instruments have high sparsity (>= min_sparsity), while
        # inharmonic metallic chimes/bells/FM percussion naturally have broader upper spectra (sp >= 0.65)
        # YET exhibit ultra-high half-to-half timbre consistency (`self_cos >= 0.90` main / `0.92` quiet)!
        if is_quiet_solo:
            ok_quiet = (
                (self_cos >= max(min_self_cos, 0.86) and sparsity >= max(min_sparsity, 0.84))
                or (self_cos >= 0.92 and sparsity >= 0.65)
            )
            if not ok_quiet:
                continue
        else:
            ok_main = (
                (self_cos >= min_self_cos and sparsity >= min_sparsity)
                or (self_cos >= 0.90 and sparsity >= 0.65)
            )
            if not ok_main:
                continue
        is_dl = False
        if reject_dual_layer:
            is_dl = bool(analyze_dual_layer_physics(seg, sr=MODEL_FS)["is_dual_layer"])
        if is_quiet_solo and is_dl:
            continue
        # Purity score favors: pure single-layer windows first (never let co-looping [Pad+Arp] beat a solo Pad!),
        # then high half-to-half consistency + spectral sparsity + solid level!
        lvl_bonus = float(np.clip((rdb - rms_floor) / 14.0, 0.0, 1.0))
        score = 0.50 * self_cos + 0.35 * sparsity + 0.15 * lvl_bonus - (0.50 if is_dl else 0.0)
        entry = {
            "t0": round(st / MODEL_FS, 2),
            "t1": round((st + win_n) / MODEL_FS, 2),
            "s0": st,
            "s1": st + win_n,
            "rms_db": round(rdb, 1),
            "self_cos": round(self_cos, 3),
            "sparsity": round(sparsity, 3),
            "is_dual_layer": is_dl,
            "is_quiet_solo": is_quiet_solo,
            "score": round(score, 4),
            "emb": z_full,
        }
        (quiet_candidates if is_quiet_solo else candidates).append(entry)

    if not candidates and not quiet_candidates:
        return []

    # Hard single-layer preference: if ANY pure single-layer anchor exists, exclude dual-layer
    # windows from this discovery round so a solo Pad/Pluck cleanly exposes its partner into REST!
    if reject_dual_layer and candidates:
        pure_cands = [c for c in candidates if not c.get("is_dual_layer", False)]
        if pure_cands:
            candidates = pure_cands

    # Sort descending by exposure purity and greedily pick mutually distinct timbre anchors:
    # 1) Main active anchors up to `max_anchors`, THEN
    # 2) Up to 2 genuinely distinct quiet high-purity solo intros/outros (`cos < min(thresh, 0.65)`)
    #    so quiet solo high chimes/bells are NEVER starved out by louder main slots!
    candidates.sort(key=lambda c: c["score"], reverse=True)
    quiet_candidates.sort(key=lambda c: c["score"], reverse=True)
    picked: List[Dict[str, Any]] = []
    used_embs: List[np.ndarray] = list(existing_embs or [])
    for cand in candidates:
        if len(picked) >= max_anchors:
            break
        if any(abs(cand["t0"] - p["t0"]) < win_s * 0.75 for p in picked):
            continue
        if used_embs:
            max_cos = max(float(np.dot(cand["emb"], ue)) for ue in used_embs)
            if max_cos >= anchor_cos_thresh:
                continue
        picked.append(cand)
        used_embs.append(cand["emb"])
    quiet_added = 0
    quiet_cos_thresh = min(anchor_cos_thresh, 0.65)
    for cand in quiet_candidates:
        if quiet_added >= 2 or len(picked) >= max_anchors + 2:
            break
        if any(abs(cand["t0"] - p["t0"]) < win_s * 0.75 for p in picked):
            continue
        if used_embs:
            max_cos = max(float(np.dot(cand["emb"], ue)) for ue in used_embs)
            if max_cos >= quiet_cos_thresh:
                continue
        picked.append(cand)
        used_embs.append(cand["emb"])
        quiet_added += 1
    return picked


def _pair_wcorr_ecorr(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    """Universal algebraic cloning detector: waveform inner-product cosine + 100ms RMS envelope correlation."""
    ea = float(np.sum(a.astype(np.float64) ** 2))
    eb = float(np.sum(b.astype(np.float64) ** 2))
    if ea < 1e-12 or eb < 1e-12:
        return 0.0, 0.0
    wcorr = float(np.sum(a.astype(np.float64) * b.astype(np.float64)) / math.sqrt(ea * eb))
    env_a = _env_100ms(a)
    env_b = _env_100ms(b)
    n = min(len(env_a), len(env_b))
    a0 = env_a[:n] - env_a[:n].mean()
    b0 = env_b[:n] - env_b[:n].mean()
    den = float(np.linalg.norm(a0) * np.linalg.norm(b0)) + 1e-12
    ecorr = float(np.dot(a0, b0) / den)
    return wcorr, ecorr


def _prune_and_consolidate_slots(
    res: Dict[str, np.ndarray],
    queries_np: Dict[str, np.ndarray],
    anchor_meta: Dict[str, Dict[str, Any]],
    anchor_embs_map: Dict[str, np.ndarray],
    parent_energy: float,
    *,
    min_share_pct: float = 1.5,
    min_active_s: float = 2.5,
    twin_wcorr_thresh: float = 0.50,
    twin_wcorr_mid: float = 0.42,
    twin_ecorr_mid: float = 0.65,
    twin_ecorr_thresh: float = 0.82,
    twin_wcorr_with_ecorr: float = 0.25,
) -> Tuple[List[str], List[np.ndarray], List[str]]:
    """Drop silent/ghost slots and consolidate in-phase twin-clone slots (100% universal superposition physics).

    Two genuinely distinct instruments (even same-synth Pad + Arp where Pad has solo sections -> low `ecorr`)
    should NOT be prematurely merged at mild raw `wcorr ~ 0.38` before Self-Clean Query Refinement purifies
    their anchors! True twin clones either have heavy phase collapse (`wcorr >= 0.50`), strong combined phase +
    activity overlap (`wcorr >= 0.42` AND `ecorr >= 0.65`), or near-identical envelopes (`ecorr >= 0.82` AND `wcorr >= 0.25`).
    Returns `(keep_names, dropped_embs, log_lines)`.
    """
    slot_names = [k for k in queries_np.keys() if k in res]
    if len(slot_names) <= 1:
        return slot_names, [], []

    shares = {k: 100.0 * _energy_sum(res[k]) / parent_energy for k in slot_names}
    actives = {k: _active_duration_s(res[k]) for k in slot_names}
    # Psychoacoustic low-level activity check (-50 dB): high-register chimes/bells carry 10x less raw RMS
    # than low-mid pads at equal perceived loudness, while true dead ghost slots sit at -65..-85 dB!
    quiet_actives = {k: _active_duration_s(res[k], thresh_db=-50.0) for k in slot_names}

    dropped: set = set()
    no_suppress: set = set()
    logs: List[str] = []

    # 1. Prune dead / ghost slots (always keep at least 1 strongest slot; preserve genuine quiet high-register
    #    instruments like metallic chimes/bells that stay audible above -50 dB for >= 6s with >= 0.30% share!)
    ranked_all = sorted(slot_names, key=lambda k: shares[k], reverse=True)
    for k in ranked_all[1:]:
        is_quiet_real = (shares[k] >= 0.30 and quiet_actives[k] >= 6.0)
        if (not is_quiet_real) and (shares[k] < min_share_pct or actives[k] < min_active_s):
            dropped.add(k)
            logs.append(f"pruned ghost {k} (share={shares[k]:.2f}%, active={actives[k]:.1f}s, act50={quiet_actives[k]:.1f}s)")

    # 2. Iteratively merge highest-wcorr twin pairs among surviving slots (with REVERSIBLE HYPOTHESIS GUARD:
    #    never delete a contrasting-modulation or contrasting-timbre anchor purely because the separator partially
    #    collapsed them at wcorr ~ 0.50..0.80 — preserve both hypotheses for refinement unless exact clone >= 0.82!)
    preserved_pairs: set = set()
    while True:
        alive = [k for k in slot_names if k not in dropped]
        if len(alive) <= 1:
            break
        best_pair: Optional[Tuple[float, float, str, str]] = None
        for i in range(len(alive)):
            for j in range(i + 1, len(alive)):
                ki, kj = alive[i], alive[j]
                if (ki, kj) in preserved_pairs or (kj, ki) in preserved_pairs:
                    continue
                wc, ec = _pair_wcorr_ecorr(res[ki], res[kj])
                is_twin = (
                    (wc >= twin_wcorr_thresh)
                    or (wc >= twin_wcorr_mid and ec >= twin_ecorr_mid)
                    or (ec >= twin_ecorr_thresh and wc >= twin_wcorr_with_ecorr)
                )
                if is_twin and (best_pair is None or wc > best_pair[0]):
                    best_pair = (wc, ec, ki, kj)
        if best_pair is None:
            break
        wc, ec, ki, kj = best_pair
        # Reversible Hypothesis Guard: inspect immutable anchor cortical sustained share + timbre cosine!
        mi = anchor_meta.get(ki, {})
        mj = anchor_meta.get(kj, {})
        os_i = mi.get("orig_sust_share")
        os_j = mj.get("orig_sust_share")
        sust_diff = abs(float(os_i) - float(os_j)) if (os_i is not None and os_j is not None) else 0.0
        emb_cos = (
            float(np.dot(anchor_embs_map[ki], anchor_embs_map[kj]))
            if (ki in anchor_embs_map and kj in anchor_embs_map)
            else 1.0
        )
        if wc < 0.82 and (sust_diff >= 0.35 or emb_cos < 0.55):
            preserved_pairs.add((ki, kj))
            logs.append(
                f"preserved distinct hypothesis pair {ki} vs {kj} (wcorr={wc:+.3f}, sust_diff={sust_diff:.2f}, orig_cos={emb_cos:.3f})"
            )
            continue
        # Purity-aware twin resolution (100% universal physics!):
        # If ONE anchor is a contaminated multi-layer superset (`Pad+Arp`, triggering dual-layer physics)
        # while its overlapping sibling is a pure single-layer solo anchor (`Pad ONLY`, high sparsity!),
        # ALWAYS keep the pure solo anchor and drop the contaminated superset — AND do NOT suppress the
        # dropped superset's embedding so Round-2 REST discovery can cleanly harvest the exposed partner!
        dl_i = bool(analyze_dual_layer_physics(queries_np[ki], sr=MODEL_FS, dominant_slot=True)["is_dual_layer"]) if ki in queries_np else False
        dl_j = bool(analyze_dual_layer_physics(queries_np[kj], sr=MODEL_FS, dominant_slot=True)["is_dual_layer"]) if kj in queries_np else False
        sp_i = float(anchor_meta.get(ki, {}).get("sparsity", 0.90))
        sp_j = float(anchor_meta.get(kj, {}).get("sparsity", 0.90))
        sc_i = float(anchor_meta.get(ki, {}).get("self_cos", 0.0))
        sc_j = float(anchor_meta.get(kj, {}).get("self_cos", 0.0))

        if dl_i != dl_j:
            # Strictly prefer the pure single-layer anchor over the dual-layer contaminated anchor!
            keep_k, drop_k = (ki, kj) if (not dl_i) else (kj, ki)
            reason_tag = "kept pure solo over dual-layer superset"
            suppress_drop = False
        elif abs(sp_i - sp_j) >= 0.025 and min(shares[ki], shares[kj]) >= 5.0:
            # Strongly sparser solo anchor (e.g. 0.993 solo chords vs 0.958 dense chord+arp) wins!
            keep_k, drop_k = (ki, kj) if sp_i > sp_j else (kj, ki)
            reason_tag = f"kept sparser solo anchor (sp={max(sp_i,sp_j):.3f} vs {min(sp_i,sp_j):.3f})"
            suppress_drop = False
        else:
            # Identical-instrument twins: keep higher-energy / higher-self_cos anchor and suppress duplicate
            score_i = shares[ki] + 2.0 * sc_i
            score_j = shares[kj] + 2.0 * sc_j
            keep_k, drop_k = (ki, kj) if score_i >= score_j else (kj, ki)
            reason_tag = "same-layer twin"
            suppress_drop = True

        dropped.add(drop_k)
        if not suppress_drop:
            no_suppress.add(drop_k)
        logs.append(
            f"merged {drop_k} ({shares[drop_k]:.1f}%) -> {keep_k} ({shares[keep_k]:.1f}%) "
            f"[wcorr={wc:+.3f}, ecorr={ec:+.3f} | {reason_tag}]"
        )

    kept = [k for k in slot_names if k not in dropped]
    dropped_embs = [anchor_embs_map[k] for k in dropped if (k in anchor_embs_map and k not in no_suppress)]
    return kept, dropped_embs, logs


def separate_full_song_joint(
    audio_path: Path,
    out_dir: Path,
    ckpt_path: Path = DEFAULT_CKPT,
    *,
    init_anchors: int = 8,
    max_anchors: int = 12,
    max_rounds: int = 6,
    anchor_cos_thresh: float = 0.72,
    rest_expand_pct: float = 5.0,
    stem_mode: str = "instrument",
    manual_queries: Optional[Dict[str, Tuple[float, float]]] = None,
    chunk_s: float = 6.0,
    hop_s: float = 3.0,
    enable_repeated_section: bool = True,
    enable_spatial_mwf: bool = True,
    enable_ownership_probe: bool = True,
    wav_subtype: str = "PCM_24",
) -> Dict[str, Any]:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not ckpt_path.is_file():
        if ckpt_path == DEFAULT_CKPT and FALLBACK_CKPT.is_file():
            print(f"[HCF-Joint] Default ckpt missing, falling back to {FALLBACK_CKPT}", flush=True)
            ckpt_path = FALLBACK_CKPT
        else:
            raise FileNotFoundError(f"[HCF-Joint] Requested checkpoint not found: {ckpt_path}")

    audio_raw, sr_in = sf.read(str(audio_path), dtype="float32", always_2d=True)
    audio_st = _ensure_stereo(audio_raw)
    if sr_in != MODEL_FS:
        audio_st = soxr.resample(audio_st, sr_in, MODEL_FS, quality="HQ").astype(np.float32)

    dur_s = len(audio_st) / float(MODEL_FS)
    parent_energy = max(1e-12, _energy_sum(audio_st))
    parent_rms = _rms_db(audio_st)
    win_disc = 3.0 if stem_mode == "vocal" else 4.0
    hop_disc = 1.5 if stem_mode == "vocal" else 2.0
    min_self_cos = 0.72 if stem_mode == "vocal" else 0.76
    print(f"=== HCF-RoFormer Full-Song Arbitrary-N Joint Separator: {audio_path.name} ({dur_s:.1f}s, mode={stem_mode}, RMS={parent_rms:.1f} dB) ===", flush=True)
    print(f"  Checkpoint: {ckpt_path} | Device: {dev}", flush=True)

    model = load_any_hcf_checkpoint(ckpt_path, device=str(dev))

    # 1. Anchor Selection (Manual override OR 100% Zero-Shot Dynamic Arbitrary-N Discovery!)
    #    Keep `immutable_anchors` intact for every slot so Self-Clean NEVER destroys pure/quiet studio anchors!
    anchor_meta: Dict[str, Dict[str, Any]] = {}
    queries_np: Dict[str, np.ndarray] = {}
    immutable_anchors: Dict[str, np.ndarray] = {}
    anchor_embs_map: Dict[str, np.ndarray] = {}
    suppressed_embs: List[np.ndarray] = []

    if manual_queries:
        for qname, (t0, t1) in manual_queries.items():
            s0 = max(0, min(len(audio_st) - 1024, int(round(t0 * MODEL_FS))))
            s1 = max(s0 + 1024, min(len(audio_st), int(round(t1 * MODEL_FS))))
            seg = audio_st[s0:s1]
            queries_np[qname] = seg
            immutable_anchors[qname] = seg.copy()
            anchor_embs_map[qname] = _embed_window(model, seg, dev)
            dl_m = analyze_dual_layer_physics(seg, sr=MODEL_FS, dominant_slot=False)
            anchor_meta[qname] = {
                "t0": t0, "t1": t1, "source": "manual", "anchor_type": "manual",
                "rms_db": round(_rms_db(seg), 1), "orig_sust_share": float(dl_m["sust_share"]),
                "is_dual_layer": bool(dl_m["is_dual_layer"]),
            }
    else:
        round1_cap = min(max_anchors, max(1, init_anchors))
        found = discover_exposed_anchors(
            audio_st, model, dev, win_s=win_disc, hop_s=hop_disc,
            max_anchors=round1_cap, anchor_cos_thresh=anchor_cos_thresh,
            min_self_cos=min_self_cos, reject_dual_layer=(stem_mode == "instrument"),
        )
        if not found:
            # Fallback relaxation ONLY if the entire stem is dense/noisy with no high-self_cos anchor
            found = discover_exposed_anchors(
                audio_st, model, dev, win_s=win_disc, hop_s=hop_disc,
                max_anchors=round1_cap, anchor_cos_thresh=anchor_cos_thresh,
                min_rms_rel_db=-16.0, min_self_cos=0.50, min_sparsity=0.55,
            )
        print(f"  [Round 1] Discovered {len(found)} mutually distinct high-purity exposed anchors (init_cap={round1_cap}, max={max_anchors}):", flush=True)
        for i, a in enumerate(found, 1):
            qname = f"slot_{i:02d}"
            seg_a = audio_st[a["s0"] : a["s1"]]
            queries_np[qname] = seg_a
            immutable_anchors[qname] = seg_a.copy()
            anchor_embs_map[qname] = a["emb"]
            dl_a = analyze_dual_layer_physics(seg_a, sr=MODEL_FS, dominant_slot=False) if stem_mode == "instrument" else {"sust_share": 0.5, "is_dual_layer": False}
            atype = "quiet_pure_solo" if bool(a.get("is_quiet_solo", False)) else ("dual_layer_raw" if bool(a.get("is_dual_layer", False)) else "pure_solo")
            anchor_meta[qname] = {
                "t0": a["t0"], "t1": a["t1"], "source": "auto_round1", "anchor_type": atype,
                "rms_db": a["rms_db"], "self_cos": a["self_cos"], "sparsity": a["sparsity"],
                "is_quiet_solo": bool(a.get("is_quiet_solo", False)),
                "is_dual_layer": bool(a.get("is_dual_layer", False)),
                "orig_sust_share": float(dl_a["sust_share"]),
            }
            print(
                f"    {qname}: {a['t0']:.1f}-{a['t1']:.1f}s | RMS={a['rms_db']:.1f} dB | self_cos={a['self_cos']:.3f} | "
                f"sparsity={a['sparsity']:.3f} | sust={dl_a['sust_share']:.2f} | type={atype}",
                flush=True,
            )

    if not queries_np:
        raise RuntimeError("No active exposed anchors found in input audio!")

    # 1b. Universal Round-1 Dual-Layer Query Purification BEFORE Competition (100% song-agnostic!):
    if (not manual_queries) and stem_mode == "instrument" and len(queries_np) >= 2:
        dl_by_k = {
            k: analyze_dual_layer_physics(q, sr=MODEL_FS, dominant_slot=True)
            for k, q in queries_np.items()
        }
        pure_sust_keys = [
            k for k, m in dl_by_k.items()
            if (not bool(m["is_dual_layer"])) and float(m.get("sust_share", 0.0)) >= 0.60
        ]
        if pure_sust_keys:
            for k in list(queries_np.keys()):
                if k in pure_sust_keys or not bool(dl_by_k[k]["is_dual_layer"]):
                    continue
                y_sust, y_stacc, _, _, _ = decompose_sustained_vs_staccato(
                    queries_np[k], sr=MODEL_FS, wiener_power=2.5
                )
                if _rms_db(y_stacc) <= -40.0:
                    continue
                emb_sust = _embed_window(model, y_sust, dev)
                best_pk, best_cos = max(
                    ((pk, float(np.dot(emb_sust, anchor_embs_map[pk]))) for pk in pure_sust_keys),
                    key=lambda x: x[1],
                )
                if best_cos >= 0.60:
                    dl_st = analyze_dual_layer_physics(y_stacc, sr=MODEL_FS, dominant_slot=False)
                    queries_np[k] = y_stacc
                    immutable_anchors[k] = y_stacc.copy()
                    anchor_embs_map[k] = _embed_window(model, y_stacc, dev)
                    anchor_meta[k]["source"] = "auto_round1_purified_stacc"
                    anchor_meta[k]["anchor_type"] = "purified_stacc"
                    anchor_meta[k]["orig_sust_share"] = float(dl_st["sust_share"])
                    anchor_meta[k]["is_dual_layer"] = False
                    anchor_meta[k]["purified_against"] = best_pk
                    anchor_meta[k]["purified_sust_cos"] = round(best_cos, 3)
                    print(
                        f"  [Query Purify R1] Stripped duplicate sustained bed from {k} "
                        f"({anchor_meta[k]['t0']:.1f}-{anchor_meta[k]['t1']:.1f}s, sust_cos={best_cos:.3f} vs {best_pk}, "
                        f"new_sust={dl_st['sust_share']:.2f}) -> pure staccato query before competition!",
                        flush=True,
                    )

    # 1c. Universal Cross-Occurrence Repeated-Section Residual Discovery (100% song-agnostic!):
    #     Aligns recurring sections across the song via stereo FFT cross-correlation and solves
    #     `x_m ≈ sum_{j != m} a_j x_j + r_m` to expose overlapping instruments that only vary across
    #     occurrences (e.g. a sustained chorus pad layered over a recurring staccato arp)!
    if enable_repeated_section and (not manual_queries) and stem_mode == "instrument" and len(queries_np) < max_anchors:
        rep_cands = discover_repeated_section_residuals(
            audio_st, sr=MODEL_FS, win_s=win_disc, hop_s=hop_disc, max_candidates=2
        )
        for rc in rep_cands:
            if len(queries_np) >= max_anchors:
                break
            if rc["is_dual_layer"] or rc["sparsity"] < 0.85 or rc["max_sib_corr"] < 0.70:
                continue
            if abs(rc["sust_share"] - rc["ref_sust_share"]) < 0.25:
                continue
            res_wav = rc["residual_audio"]
            emb_r = _embed_window(model, res_wav, dev)
            # Accept if genuinely distinct timbre OR same-synth contrasting modulation vs every close slot!
            cos_pairs = [(ek, float(np.dot(emb_r, ev))) for ek, ev in anchor_embs_map.items()]
            max_cos = max((c for _, c in cos_pairs), default=0.0)
            close_sust_diffs = [
                abs(rc["sust_share"] - float(anchor_meta.get(ek, {}).get("orig_sust_share", 0.5)))
                for ek, c in cos_pairs if c >= anchor_cos_thresh
            ]
            # Avoid duplicating an existing solo sustained anchor with similar timbre AND similar sustained share!
            is_distinct = (max_cos < anchor_cos_thresh) or (
                max_cos < 0.88 and all(sd >= 0.30 for sd in close_sust_diffs)
            )
            if is_distinct:
                qname = f"slot_{len(queries_np) + 1:02d}"
                queries_np[qname] = res_wav
                immutable_anchors[qname] = res_wav.copy()
                anchor_embs_map[qname] = emb_r
                anchor_meta[qname] = {
                    "t0": rc["t0"], "t1": rc["t1"],
                    "source": "repeated_section_residual",
                    "anchor_type": "repeated_section_residual",
                    "rms_db": rc["rms_db"], "self_cos": round(rc["max_sib_corr"], 3),
                    "sparsity": rc["sparsity"], "is_dual_layer": False,
                    "orig_sust_share": float(rc["sust_share"]),
                    "sib_corr": rc["max_sib_corr"],
                }
                print(
                    f"  [Repeated-Section R1c] Exposed +{qname} at {rc['t0']:.1f}-{rc['t1']:.1f}s "
                    f"(sib_corr={rc['max_sib_corr']:.3f}, sp={rc['sparsity']:.3f}, sust={rc['sust_share']:.2f} vs ref={rc['ref_sust_share']:.2f}, max_cos={max_cos:.3f})!",
                    flush=True,
                )

    # 2. Round-1 Simultaneous Joint Competitive `K + REST` Full-Song Separation!
    t_sep = time.time()
    res = model.separate_joint_numpy(
        audio_st, queries_np, add_rest_slot=True, chunk_s=chunk_s, hop_s=hop_s, device=dev, use_bf16=True
    )
    print(f"  [Round 1] Joint {len(queries_np)}+REST separation done in {time.time()-t_sep:.1f}s", flush=True)

    # 2b. Universal Algebraic Twin-Clone Consolidation & Ghost Pruning (with reversible hypothesis guard!)
    def _consolidate_and_rerun(tag: str) -> bool:
        nonlocal res, queries_np, immutable_anchors, anchor_meta, anchor_embs_map
        kept, drop_embs, logs = _prune_and_consolidate_slots(
            res, queries_np, anchor_meta, anchor_embs_map, parent_energy
        )
        if not logs:
            return False
        if len(kept) == len(queries_np):
            print(f"  [{tag}] Hypothesis guard kept all {len(kept)} slots:", flush=True)
            for lg in logs:
                print(f"    - {lg}", flush=True)
            return False
        suppressed_embs.extend(drop_embs)
        print(f"  [{tag}] Algebraic consolidation ({len(queries_np)} -> {len(kept)} orthogonal slots):", flush=True)
        for lg in logs:
            print(f"    - {lg}", flush=True)
        new_q: Dict[str, np.ndarray] = {}
        new_imm: Dict[str, np.ndarray] = {}
        new_meta: Dict[str, Dict[str, Any]] = {}
        new_embs: Dict[str, np.ndarray] = {}
        for idx, old_k in enumerate(kept, 1):
            nk = f"slot_{idx:02d}"
            new_q[nk] = queries_np[old_k]
            if old_k in immutable_anchors:
                new_imm[nk] = immutable_anchors[old_k]
            new_meta[nk] = anchor_meta[old_k]
            if old_k in anchor_embs_map:
                new_embs[nk] = anchor_embs_map[old_k]
        queries_np, immutable_anchors, anchor_meta, anchor_embs_map = new_q, new_imm, new_meta, new_embs
        t_c = time.time()
        res = model.separate_joint_numpy(
            audio_st, queries_np, add_rest_slot=True, chunk_s=chunk_s, hop_s=hop_s, device=dev, use_bf16=True
        )
        print(f"  [{tag}] Re-separated {len(queries_np)}+REST cleanly in {time.time()-t_c:.1f}s", flush=True)
        return True

    if not manual_queries:
        _consolidate_and_rerun("Consolidate R1")

    # 3. Dynamic Arbitrary-N Convergence Loop (Rounds 2..max_rounds):
    #    Keep discovering hidden instruments/voices exposed in `REST` and re-running ONE clean joint
    #    competitive pass on the UNTOUCHED original mix until `REST < rest_expand_pct` OR no new
    #    distinct timbre exists OR `max_anchors` safety cap is reached (zero iterative drift!).
    if not manual_queries:
        for rnd in range(2, max_rounds + 1):
            rest_wav = res.get("__rest__")
            if rest_wav is None or len(queries_np) >= max_anchors:
                break
            rest_share_pct = 100.0 * _energy_sum(rest_wav) / parent_energy
            print(f"  [Round {rnd-1}] Open-World REST energy share = {rest_share_pct:.1f}%", flush=True)
            if rest_share_pct < rest_expand_pct:
                print(f"  [Converged] REST ({rest_share_pct:.1f}%) < {rest_expand_pct:.1f}% — all active sources discovered!", flush=True)
                break
            slots_left = max_anchors - len(queries_np)
            all_blocked_embs = list(anchor_embs_map.values()) + suppressed_embs
            extra = discover_exposed_anchors(
                rest_wav, model, dev, win_s=win_disc, hop_s=hop_disc,
                max_anchors=min(2, slots_left), anchor_cos_thresh=anchor_cos_thresh,
                min_self_cos=min_self_cos, reject_dual_layer=(stem_mode == "instrument"),
                existing_embs=all_blocked_embs,
            )
            if not extra:
                print(f"  [Converged] No additional distinct timbre anchor exposed in REST — stopping at K={len(queries_np)}.", flush=True)
                break
            k_before = len(queries_np)
            print(f"  [Round {rnd}] REST exposed {len(extra)} new source(s) -> expanding joint partition to K={k_before+len(extra)}!", flush=True)
            for a in extra:
                idx = len(queries_np) + 1
                qname = f"slot_{idx:02d}"
                seg_r = rest_wav[a["s0"] : a["s1"]]
                queries_np[qname] = seg_r
                immutable_anchors[qname] = seg_r.copy()
                anchor_embs_map[qname] = a["emb"]
                dl_r = analyze_dual_layer_physics(seg_r, sr=MODEL_FS, dominant_slot=False) if stem_mode == "instrument" else {"sust_share": 0.5, "is_dual_layer": False}
                anchor_meta[qname] = {
                    "t0": a["t0"], "t1": a["t1"], "source": f"auto_round{rnd}_from_rest",
                    "anchor_type": "quiet_pure_solo" if bool(a.get("is_quiet_solo", False)) else "rest_exposed",
                    "rms_db": a["rms_db"], "self_cos": a["self_cos"], "sparsity": a["sparsity"],
                    "is_quiet_solo": bool(a.get("is_quiet_solo", False)),
                    "is_dual_layer": bool(a.get("is_dual_layer", False)),
                    "orig_sust_share": float(dl_r["sust_share"]),
                }
                print(f"    +{qname}: {a['t0']:.1f}-{a['t1']:.1f}s (from REST) | self_cos={a['self_cos']:.3f} | sust={dl_r['sust_share']:.2f}", flush=True)
            t_sepr = time.time()
            res = model.separate_joint_numpy(
                audio_st, queries_np, add_rest_slot=True, chunk_s=chunk_s, hop_s=hop_s, device=dev, use_bf16=True
            )
            print(f"  [Round {rnd}] Expanded Joint {len(queries_np)}+REST separation done in {time.time()-t_sepr:.1f}s", flush=True)
            _consolidate_and_rerun(f"Consolidate R{rnd}")
            if len(queries_np) <= k_before:
                print(
                    f"  [Converged] Expanded REST candidate(s) merged back into existing K={len(queries_np)} slots — stopping REST expansion.",
                    flush=True,
                )
                break

    # 3a. Universal Dual-Layer Sustained+Staccato/Arp Un-Fusing (100% song-agnostic!):
    #     Catches co-looping [Sustained Synth + Staccato Arp/Pluck] that NEVER played solo (so time-slice
    #     anchor discovery saw `half_cos ~ 0.99` and fused both into one slot!). Decomposes the slot's
    #     cleanest active dual-layer window via stereo complex Temporal-Median `(seed_sust, seed_stacc)`,
    #     runs ONE competitive HCFRoFormer pass on the UNTOUCHED original mix, and accepts the split ONLY
    #     if BOTH resulting slots are genuinely orthogonal (`|wcorr| < 0.25`) and carry real energy (`>= 2.5%`)!
    if (not manual_queries) and stem_mode == "instrument" and len(queries_np) < max_anchors:
        for dl_pass in range(2):
            if len(queries_np) >= max_anchors:
                break
            cand_slots = sorted(
                [
                    k for k in queries_np.keys()
                    if k in res and not str(anchor_meta.get(k, {}).get("source", "")).startswith("dual_layer_")
                ],
                key=lambda k: _energy_sum(res[k]),
                reverse=True,
            )
            accepted_any = False
            for sk in cand_slots:
                if len(queries_np) >= max_anchors or sk not in res:
                    continue
                sk_share = 100.0 * _energy_sum(res[sk]) / parent_energy
                sk_act = _active_duration_s(res[sk])
                if sk_share < 6.0 or sk_act < 6.0:
                    continue
                seeds_out = extract_dual_layer_seeds(res[sk], sr=MODEL_FS, dominant_slot=(sk_share >= 35.0))
                if seeds_out is None:
                    continue
                seed_sust, seed_stacc, dl_info = seeds_out
                # Universal anchor purity preservation: if `queries_np[sk]` is ALREADY a clean solo sustained
                # studio anchor (not itself dual-layer!), keep the untouched studio anchor as `seed_sust`
                # instead of replacing it with a DSP median approximation!
                q_orig = queries_np[sk]
                q_orig_phys = analyze_dual_layer_physics(q_orig, sr=MODEL_FS, dominant_slot=True)
                use_orig_sust = (not bool(q_orig_phys["is_dual_layer"])) and (float(q_orig_phys.get("sust_share", 0.0)) >= 0.55)
                if use_orig_sust:
                    seed_sust = q_orig
                emb_s = _embed_window(model, seed_sust, dev)
                emb_p = _embed_window(model, seed_stacc, dev)
                seed_cos = float(np.dot(emb_s, emb_p))
                print(
                    f"  [Dual-Layer Detect P{dl_pass+1}] {sk} ({sk_share:.1f}%) triggered `{dl_info['dual_reason']}` at "
                    f"{dl_info['t0']:.1f}-{dl_info['t1']:.1f}s (sust={dl_info['sust_share']:.2f}, stacc={dl_info['stacc_share']:.2f}, "
                    f"hp_c={dl_info['hp_env_corr']:+.2f}, gap={dl_info['mod_gap_db']:+.1f}dB, seed_cos={seed_cos:.3f}"
                    f"{', kept pure studio sust anchor' if use_orig_sust else ''}) -> attempting competitive un-fuse...",
                    flush=True,
                )
                max_seed_cos = 0.985 if hasattr(model, "query_cort_enc") else 0.93
                if seed_cos >= max_seed_cos:
                    print(f"    [Dual-Layer Skip] Seed timbres nearly identical (seed_cos={seed_cos:.3f} >= {max_seed_cos:.3f}) — keeping single slot.", flush=True)
                    continue

                # Replace `sk` with 2 orthogonal seeds `(sust, stacc)` while keeping all sibling anchors intact!
                trial_q: Dict[str, np.ndarray] = {}
                trial_imm: Dict[str, np.ndarray] = {}
                trial_meta: Dict[str, Dict[str, Any]] = {}
                trial_embs: Dict[str, np.ndarray] = {}
                k_sust_name = ""
                k_stacc_name = ""
                idx_new = 1
                dl_su_m = analyze_dual_layer_physics(seed_sust, sr=MODEL_FS, dominant_slot=False)
                dl_st_m = analyze_dual_layer_physics(seed_stacc, sr=MODEL_FS, dominant_slot=False)
                for ok in queries_np.keys():
                    if ok == sk:
                        k_sust_name = f"slot_{idx_new:02d}"
                        trial_q[k_sust_name] = seed_sust
                        trial_imm[k_sust_name] = seed_sust.copy()
                        trial_embs[k_sust_name] = emb_s
                        trial_meta[k_sust_name] = {
                            "t0": dl_info["t0"], "t1": dl_info["t1"], "source": "dual_layer_sust_seed",
                            "anchor_type": "dual_layer_sust_seed",
                            "dual_reason": dl_info["dual_reason"], "rms_db": round(_rms_db(seed_sust), 1),
                            "orig_sust_share": float(dl_su_m["sust_share"]), "is_dual_layer": False,
                        }
                        idx_new += 1
                        k_stacc_name = f"slot_{idx_new:02d}"
                        trial_q[k_stacc_name] = seed_stacc
                        trial_imm[k_stacc_name] = seed_stacc.copy()
                        trial_embs[k_stacc_name] = emb_p
                        trial_meta[k_stacc_name] = {
                            "t0": dl_info["t0"], "t1": dl_info["t1"], "source": "dual_layer_stacc_seed",
                            "anchor_type": "dual_layer_stacc_seed",
                            "dual_reason": dl_info["dual_reason"], "rms_db": round(_rms_db(seed_stacc), 1),
                            "orig_sust_share": float(dl_st_m["sust_share"]), "is_dual_layer": False,
                        }
                        idx_new += 1
                    else:
                        nk = f"slot_{idx_new:02d}"
                        trial_q[nk] = queries_np[ok]
                        if ok in immutable_anchors:
                            trial_imm[nk] = immutable_anchors[ok]
                        trial_meta[nk] = anchor_meta[ok]
                        if ok in anchor_embs_map:
                            trial_embs[nk] = anchor_embs_map[ok]
                        idx_new += 1

                t_dl = time.time()
                trial_res = model.separate_joint_numpy(
                    audio_st, trial_q, add_rest_slot=True, chunk_s=chunk_s, hop_s=hop_s, device=dev, use_bf16=True
                )
                wa, wb = trial_res[k_sust_name], trial_res[k_stacc_name]
                sh_a = 100.0 * _energy_sum(wa) / parent_energy
                sh_b = 100.0 * _energy_sum(wb) / parent_energy
                act_a, act_b = _active_duration_s(wa), _active_duration_s(wb)
                wc_ab, ec_ab = _pair_wcorr_ecorr(wa, wb)
                if sh_a >= 2.5 and sh_b >= 2.5 and act_a >= 3.0 and act_b >= 3.0 and abs(wc_ab) < 0.25:
                    print(
                        f"    [Dual-Layer ACCEPTED in {time.time()-t_dl:.1f}s] Un-fused {sk} -> "
                        f"{k_sust_name} ({sh_a:.1f}%, {act_a:.1f}s) + {k_stacc_name} ({sh_b:.1f}%, {act_b:.1f}s) "
                        f"[wcorr={wc_ab:+.3f}, ecorr={ec_ab:+.3f}]!",
                        flush=True,
                    )
                    queries_np, immutable_anchors, anchor_meta, anchor_embs_map, res = trial_q, trial_imm, trial_meta, trial_embs, trial_res
                    _consolidate_and_rerun(f"Consolidate Post-DualLayer-P{dl_pass+1}")
                    accepted_any = True
                    break  # Recompute slot shares & allow up to 2 verified structural un-fuses!
                else:
                    print(
                        f"    [Dual-Layer REJECTED in {time.time()-t_dl:.1f}s] Split not cleanly orthogonal/active "
                        f"(shares={sh_a:.1f}%/{sh_b:.1f}%, wcorr={wc_ab:+.3f}) — kept original {sk}.",
                        flush=True,
                    )
            if not accepted_any:
                break

    # 3b. General Self-Cleaning Query Refinement (100% song-agnostic, up to 2 fixed-point passes on untouched mix):
    #     Protects immutable quiet pure-solo anchors (e.g. -41 dB metallic chimes), purified staccato anchors,
    #     repeated-section residuals, and pure solo sustained anchors from attenuation or re-contamination!
    is_phase2 = hasattr(model, "bridge_flow")
    native_midi_rolls: Optional[Dict[str, Dict[str, Any]]] = None
    if len(queries_np) >= 2:
        for ref_pass in range(2):
            cleaned_q: Dict[str, np.ndarray] = {}
            changed = 0
            for qname, raw_q in queries_np.items():
                est_w = res.get(qname)
                meta = anchor_meta.get(qname, {})
                atype = str(meta.get("anchor_type", ""))
                # IMMUTABLE LOCK 1: Never overwrite a verified quiet pure-solo anchor (e.g. solo chime outro < -36 dB)!
                if atype == "quiet_pure_solo" or (
                    (bool(meta.get("is_quiet_solo", False)) or float(meta.get("rms_db", 0.0)) < -36.0)
                    and float(meta.get("self_cos", 0.0)) >= 0.90
                    and not bool(meta.get("is_dual_layer", False))
                ):
                    cleaned_q[qname] = immutable_anchors.get(qname, raw_q)
                    continue
                if est_w is not None and "t0" in meta and "t1" in meta:
                    s0 = max(0, int(round(float(meta["t0"]) * MODEL_FS)))
                    s1 = min(len(est_w), int(round(float(meta["t1"]) * MODEL_FS)))
                    cand = est_w[s0:s1]
                    cand_rms = _rms_db(cand) if len(cand) >= int(1.5 * MODEL_FS) else -99.0
                    orig_rms = float(meta.get("rms_db", -99.0))
                    # Guard: reject attenuated candidates (> 3.5 dB drop vs original anchor) or dead slices
                    if len(cand) >= int(1.5 * MODEL_FS) and cand_rms > -46.0 and cand_rms >= (orig_rms - 3.5):
                        if stem_mode == "instrument":
                            cand_dl = analyze_dual_layer_physics(cand, sr=MODEL_FS, dominant_slot=True)
                            # IMMUTABLE LOCK 2: Never overwrite purified/seeded staccato anchors with dual-layer or sustained bleed!
                            if atype in ("purified_stacc", "dual_layer_stacc_seed"):
                                if bool(cand_dl["is_dual_layer"]) or float(cand_dl["sust_share"]) > 0.35:
                                    cleaned_q[qname] = immutable_anchors.get(qname, raw_q)
                                    continue
                            # IMMUTABLE LOCK 3: Never overwrite repeated-section residuals or pure sustained anchors with dual-layer bleed!
                            if atype in ("repeated_section_residual", "pure_solo", "dual_layer_sust_seed"):
                                orig_sust = float(meta.get("orig_sust_share", 0.5))
                                if bool(cand_dl["is_dual_layer"]) or (orig_sust >= 0.65 and float(cand_dl["sust_share"]) < orig_sust - 0.28):
                                    cleaned_q[qname] = immutable_anchors.get(qname, raw_q)
                                    continue
                        cleaned_q[qname] = cand
                        changed += 1
                        continue
                cleaned_q[qname] = raw_q
            if changed < 1:
                break
            t_ref = time.time()
            if is_phase2:
                res, native_midi_rolls = model.separate_joint_numpy(
                    audio_st, cleaned_q, add_rest_slot=True, chunk_s=chunk_s, hop_s=hop_s,
                    device=dev, use_bf16=True, return_midi_rolls=True,
                )
            else:
                res = model.separate_joint_numpy(
                    audio_st, cleaned_q, add_rest_slot=True, chunk_s=chunk_s, hop_s=hop_s, device=dev, use_bf16=True
                )
            queries_np = cleaned_q
            s_keys = [k for k in queries_np.keys() if k in res and (100.0 * _energy_sum(res[k]) / parent_energy) >= 2.0]
            pw_max = 0.0
            for ii in range(len(s_keys)):
                for jj in range(ii + 1, len(s_keys)):
                    wc_ij, _ = _pair_wcorr_ecorr(res[s_keys[ii]], res[s_keys[jj]])
                    pw_max = max(pw_max, abs(wc_ij))
            print(
                f"  [Self-Clean Refine P{ref_pass+1}] Re-queried {changed}/{len(queries_np)} anchors cleanly in "
                f"{time.time()-t_ref:.1f}s (max_abs_slot_wcorr={pw_max:.3f})",
                flush=True,
            )
            if not manual_queries:
                if _consolidate_and_rerun(f"Consolidate Post-Refine-P{ref_pass+1}") and is_phase2:
                    res, native_midi_rolls = model.separate_joint_numpy(
                        audio_st, queries_np, add_rest_slot=True, chunk_s=chunk_s, hop_s=hop_s,
                        device=dev, use_bf16=True, return_midi_rolls=True,
                    )
            if pw_max < 0.25:
                break

    # Unconditional native Phase-2 MIDI computation (never skipped if Self-Clean didn't change anchors!)
    if is_phase2 and native_midi_rolls is None:
        t_nm = time.time()
        res, native_midi_rolls = model.separate_joint_numpy(
            audio_st, queries_np, add_rest_slot=True, chunk_s=chunk_s, hop_s=hop_s,
            device=dev, use_bf16=True, return_midi_rolls=True,
        )
        print(f"  [Phase2-MIDI] Computed final native MIDI rolls unconditionally in {time.time()-t_nm:.1f}s", flush=True)

    # 3b-mem. Track 3 Bidirectional Full-Song Persistent Instrument Memory (`instrument_memory.json`)!
    memory_summary: Dict[str, Any] = {"enabled": False}
    try:
        from instrument_memory import (
            build_full_song_instrument_memory,
            save_instrument_memory_json,
            separate_with_memory_consensus,
        )
        t_mem = time.time()
        mem_records, exemplar_bank = build_full_song_instrument_memory(
            audio_st,
            res,
            queries_np,
            anchor_meta,
            immutable_anchors,
            lambda seg: _embed_window(model, seg, dev),
            sr=MODEL_FS,
            win_s=win_disc,
            hop_s=hop_disc,
            max_exemplars_per_slot=4,
        )
        n_multi = sum(1 for v in exemplar_bank.values() if len(v) >= 2)
        if n_multi > 0 and stem_mode == "instrument" and not manual_queries:
            res_cons = separate_with_memory_consensus(
                model, audio_st, exemplar_bank, chunk_s=chunk_s, hop_s=hop_s, device=dev, use_bf16=True
            )
            # Only accept consensus blend if it does NOT increase pairwise cross-slot correlation!
            def _max_pw_wc(rmap: Dict[str, np.ndarray]) -> float:
                ks = [k for k in queries_np if k in rmap and (100.0 * _energy_sum(rmap[k]) / parent_energy) >= 2.0]
                m_w = 0.0
                for ii in range(len(ks)):
                    for jj in range(ii + 1, len(ks)):
                        wc_ij, _ = _pair_wcorr_ecorr(rmap[ks[ii]], rmap[ks[jj]])
                        m_w = max(m_w, abs(wc_ij))
                return m_w
            wc_before = _max_pw_wc(res)
            wc_after = _max_pw_wc(res_cons)
            consensus_accepted = wc_after <= wc_before + 0.015
            if consensus_accepted:
                res = res_cons
        else:
            wc_before = wc_after = 0.0
            consensus_accepted = False
        mem_path = out_dir / "instrument_memory.json"
        save_instrument_memory_json(mem_records, mem_path)
        memory_summary = {
            "enabled": True,
            "file": mem_path.name,
            "n_instruments": len(mem_records),
            "n_multi_section_slots": n_multi,
            "consensus_accepted": consensus_accepted,
            "identifiability": {k: r.identifiability_level for k, r in mem_records.items()},
            "elapsed_s": round(time.time() - t_mem, 1),
        }
        print(
            f"  [InstrumentMemory] Built full-song profiles ({len(mem_records)} slots, multi_section={n_multi}, "
            f"consensus={consensus_accepted}) in {memory_summary['elapsed_s']}s -> {mem_path.name}",
            flush=True,
        )
    except Exception as exc:
        memory_summary = {"enabled": False, "error": str(exc)}
        print(f"  [InstrumentMemory] Warning: {exc}", flush=True)

    # 3b-mwf. Universal Full-Rank 2x2 Stereo Spatial Covariance MWF Refinement (strictly conservative & exact-sum!)
    spatial_mwf_info: Dict[str, Any] = {"applied": False, "reason": "disabled"}
    if enable_spatial_mwf and stem_mode == "instrument" and len(queries_np) >= 2:
        t_mwf = time.time()
        res, spatial_mwf_info = refine_stems_spatial_mwf(
            audio_st, res, immutable_anchors, anchor_meta, sr=MODEL_FS
        )
        print(
            f"  [Spatial-2x2-MWF] applied={spatial_mwf_info.get('applied')} in {time.time()-t_mwf:.1f}s | {spatial_mwf_info}",
            flush=True,
        )

    # 3c. Export native Phase-2 72-pitch joint MIDI files when running HCFRoFormerPhase2!
    if native_midi_rolls is not None:
        try:
            import pretty_midi
            from model_bridge_flow import midi_probs_to_notes
            nm_dir = out_dir / "midi_native"
            nm_dir.mkdir(parents=True, exist_ok=True)
            for sname, rdict in native_midi_rolls.items():
                if sname == "__rest__":
                    continue
                notes = midi_probs_to_notes(rdict["frame_probs"], rdict["onset_probs"], hop_s=rdict["hop_s"])
                pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)
                inst = pretty_midi.Instrument(program=81, name=sname)
                for nd in notes:
                    inst.notes.append(pretty_midi.Note(velocity=nd["vel"], pitch=nd["pitch"], start=nd["start"], end=nd["end"]))
                pm.instruments.append(inst)
                pm.write(str(nm_dir / f"{sname}_native.mid"))
            print(f"  [Phase2-MIDI] Exported native 72-pitch joint MIDI tracks -> {nm_dir}", flush=True)
        except Exception as exc:
            print(f"  [Phase2-MIDI] Export warning: {exc}", flush=True)

    # 4. Clean stale slot WAVs from previous runs, save exact-closure WAVs (`PCM_24` or `FLOAT`) + TRUE readback null audit!
    for old_wav in out_dir.glob("*.wav"):
        old_wav.unlink(missing_ok=True)
    orig_wav_path = out_dir / "00_original_input_fullsong.wav"
    sf.write(str(orig_wav_path), audio_st, MODEL_FS, subtype=wav_subtype)
    rb_orig, _ = sf.read(str(orig_wav_path), dtype="float64", always_2d=True)
    recon = np.zeros_like(audio_st, dtype=np.float64)
    rb_non_rest_sum = np.zeros_like(rb_orig, dtype=np.float64)
    stems_report: List[Dict[str, Any]] = []
    envs: Dict[str, np.ndarray] = {}
    wav_map: Dict[str, np.ndarray] = {}
    saved_stem_paths: List[Path] = []

    ordered_items = [(k, v) for k, v in res.items() if k != "__rest__"]
    if "__rest__" in res:
        ordered_items.append(("__rest__", res["__rest__"]))

    for idx, (name, wav) in enumerate(ordered_items, 1):
        recon += wav.astype(np.float64)
        e_share = 100.0 * _energy_sum(wav) / parent_energy
        rdb = _rms_db(wav)
        act_s = _active_duration_s(wav)
        if name == "__rest__":
            tag, desc = ("open_world_rest", {"centroid_hz": 0.0, "env_mod_db": 0.0, "stereo_width": 0.0})
            if e_share >= 1.0:
                _, desc = _describe_acoustic_role(wav, stem_mode=stem_mode)
            fname = f"{idx:02d}_rest_residual.wav"
            # Exact quantized-disk residual closure: guarantees sum(readback_stems) == readback_orig to 0.5 LSB!
            wav_to_write = (rb_orig - rb_non_rest_sum).astype(np.float32)
        else:
            tag, desc = _describe_acoustic_role(wav, stem_mode=stem_mode)
            fname = f"{idx:02d}_{name}_{tag}.wav"
            wav_to_write = wav
        out_p = out_dir / fname
        sf.write(str(out_p), wav_to_write, MODEL_FS, subtype=wav_subtype)
        if name != "__rest__":
            w_q, _ = sf.read(str(out_p), dtype="float64", always_2d=True)
            rb_non_rest_sum += w_q[: len(rb_orig)]
        saved_stem_paths.append(out_p)
        envs[fname] = _env_100ms(wav)
        wav_map[fname] = wav
        stems_report.append({
            "slot": name,
            "file": fname,
            "acoustic_tag": tag,
            "energy_share_pct": round(e_share, 2),
            "rms_db": round(rdb, 1),
            "active_s": round(act_s, 1),
            "anchor": anchor_meta.get(name),
            **desc,
        })

    recon_null_db = _rms_db((audio_st.astype(np.float64) - recon).astype(np.float32))
    # True Saved-File Readback Null Verification (reads actual saved WAVs back from disk!)
    rb_sum = np.zeros_like(rb_orig, dtype=np.float64)
    for sp in saved_stem_paths:
        w_rb, _ = sf.read(str(sp), dtype="float64", always_2d=True)
        rb_sum += w_rb[: len(rb_orig)]
    rb_err = rb_orig - rb_sum
    rb_err_rms = math.sqrt(float(np.mean(rb_err ** 2)) + 1e-24)
    rb_orig_rms = math.sqrt(float(np.mean(rb_orig ** 2)) + 1e-24)
    readback_null_dbfs = 20.0 * math.log10(max(rb_err_rms, 1e-12))
    readback_null_rel_db = 20.0 * math.log10(max(rb_err_rms / rb_orig_rms, 1e-12))

    energy_share_sum_pct = round(sum(s["energy_share_pct"] for s in stems_report), 1)

    # Pairwise 100 ms envelope + algebraic waveform correlation matrix (reports abs, pos, and neg separately!)
    fnames = [s["file"] for s in stems_report if s["energy_share_pct"] >= 1.0]
    env_corr: Dict[str, float] = {}
    wav_corr: Dict[str, float] = {}
    for i in range(len(fnames)):
        for j in range(i + 1, len(fnames)):
            wc, ec = _pair_wcorr_ecorr(wav_map[fnames[i]], wav_map[fnames[j]])
            env_corr[f"{fnames[i]} vs {fnames[j]}"] = round(ec, 3)
            wav_corr[f"{fnames[i]} vs {fnames[j]}"] = round(wc, 3)

    # Contiguous 5-second full-song 1-instrument-per-track dual-layer purity audit on every active stem (>= 3%)!
    purity_audit: Dict[str, Any] = {}
    win5_n = int(round(5.0 * MODEL_FS))
    for s in stems_report:
        if s["slot"] == "__rest__" or float(s["energy_share_pct"]) < 3.0:
            continue
        w_st = wav_map[s["file"]]
        s_rms = float(s["rms_db"])
        act_w = 0
        dual_wins: List[Dict[str, Any]] = []
        for st5 in range(0, max(1, len(w_st) - win5_n + 1), win5_n):
            seg5 = w_st[st5 : st5 + win5_n]
            if len(seg5) < win5_n:
                continue
            r5 = _rms_db(seg5)
            if r5 < max(-38.0, s_rms - 6.0):
                continue
            act_w += 1
            m5 = analyze_dual_layer_physics(seg5, sr=MODEL_FS, dominant_slot=(float(s["energy_share_pct"]) >= 30.0))
            if bool(m5["is_dual_layer"]):
                dual_wins.append({
                    "t0": round(st5 / MODEL_FS, 1),
                    "t1": round((st5 + win5_n) / MODEL_FS, 1),
                    "reason": m5["dual_reason"],
                    "sust_share": m5["sust_share"],
                    "stacc_share": m5["stacc_share"],
                    "hp_env_corr": m5["hp_env_corr"],
                    "mod_gap_db": m5["mod_gap_db"],
                })
        purity_audit[s["file"]] = {
            "active_5s_windows": act_w,
            "dual_5s_windows": len(dual_wins),
            "purity_pass": bool(len(dual_wins) == 0),
            "offending_windows": dual_wins,
        }

    wc_vals = list(wav_corr.values())
    max_abs_wc = max((abs(v) for v in wc_vals), default=0.0)
    max_pos_wc = max(wc_vals, default=0.0)
    min_neg_wc = min(wc_vals, default=0.0)

    # Blind Counterfactual Ownership Self-Edit Audit (top high-collision windows per active slot)
    ownership_audit: Dict[str, Any] = {"enabled": False}
    if enable_ownership_probe and len(queries_np) >= 2:
        try:
            from ownership_probe import run_blind_ownership_audit
            t_own = time.time()
            ownership_audit = run_blind_ownership_audit(
                model,
                audio_st,
                queries_np,
                res,
                attenuate=0.5,
                window_s=8.0,
                max_windows_per_slot=3,
                sr=MODEL_FS,
                full_song=False,
            )
            ownership_audit["enabled"] = True
            ownership_audit["elapsed_s"] = round(time.time() - t_own, 1)
            print(
                f"  [OwnershipProbe] Blind self-edit mean_loss={ownership_audit.get('mean_ownership_loss')} "
                f"| review_order={ownership_audit.get('review_order')} ({ownership_audit['elapsed_s']}s)",
                flush=True,
            )
        except Exception as exc:
            ownership_audit = {"enabled": False, "error": str(exc)}
            print(f"  [OwnershipProbe] Warning: {exc}", flush=True)

    report = {
        "input_wav": str(audio_path.resolve()),
        "checkpoint": str(ckpt_path.resolve()),
        "wav_subtype": wav_subtype,
        "duration_s": round(dur_s, 2),
        "parent_rms_db": round(parent_rms, 1),
        "n_stems": len(stems_report),
        "energy_share_sum_pct": energy_share_sum_pct,
        "reconstruction_null_db": round(recon_null_db, 1),
        "readback_null_dbfs": round(readback_null_dbfs, 1),
        "readback_null_rel_db": round(readback_null_rel_db, 1),
        "max_abs_wav_corr": round(max_abs_wc, 3),
        "max_pos_wav_corr": round(max_pos_wc, 3),
        "min_neg_wav_corr": round(min_neg_wc, 3),
        "spatial_mwf": spatial_mwf_info,
        "instrument_memory": memory_summary,
        "ownership_audit": ownership_audit,
        "total_time_s": round(time.time() - t_start, 1),
        "stems": stems_report,
        "pairwise_env_corr": env_corr,
        "pairwise_wav_corr": wav_corr,
        "dual_layer_purity_5s": purity_audit,
    }
    (out_dir / "joint_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Automatically render 100% full-song visual spectrogram + Shtuka X-Ray + 90-deg Top-Down Depth Map PNGs!
    try:
        from hcf_visual_diagnostics import invoke_render_visual
        vis_png = out_dir / "joint_separation_visual.png"
        slot_paths = [(s["slot"], out_dir / s["file"]) for s in stems_report]
        rendered = invoke_render_visual(
            orig_wav_path,
            slot_paths,
            vis_png,
            title=f"HCF-RoFormer Full-Song ({dur_s:.1f}s) Separation Visual — {audio_path.stem} ({len(stems_report)} slots, sum={energy_share_sum_pct:.0f}%)",
        )
        if rendered is not None:
            report["visual_png"] = str(rendered)
            print(f"  [HCF-Joint] Saved 100% full-song visual diagnostic PNG -> {rendered}", flush=True)
        xray_png = out_dir / "shtuka_xray_visual.png"
        rendered_xray = invoke_render_visual(
            orig_wav_path,
            slot_paths,
            xray_png,
            title=f"Shtuka X-Ray ({dur_s:.1f}s) — {audio_path.stem} ({len(stems_report)} slots)",
            shtuka_xray=True,
        )
        if rendered_xray is not None:
            report["shtuka_xray_png"] = str(rendered_xray)
            print(f"  [HCF-Joint] Saved 100% full-song Shtuka X-Ray PNG -> {rendered_xray}", flush=True)
        td_png = out_dir / "topdown_depth_map.png"
        rendered_td = invoke_render_visual(
            orig_wav_path,
            slot_paths,
            td_png,
            title=f"90-Deg Top-Down Multi-Depth Map ({dur_s:.1f}s) — {audio_path.stem}",
            topdown_depth=True,
        )
        if rendered_td is not None:
            report["topdown_depth_png"] = str(rendered_td)
            print(f"  [HCF-Joint] Saved 100% full-song 90-Deg Top-Down Depth Map PNG -> {rendered_td}", flush=True)
        (out_dir / "joint_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    except Exception as exc:
        print(f"  [HCF-Joint] Visual diagnostic warning: {exc}", flush=True)

    print(
        f"\n=== FULL-SONG JOINT SEPARATION COMPLETE in {report['total_time_s']}s | "
        f"MemNull={recon_null_db:.1f} dB | DiskReadbackNull={readback_null_dbfs:.1f} dBFS ({readback_null_rel_db:.1f} dB rel) | "
        f"ShareSum={energy_share_sum_pct:.1f}% | MaxAbsWCorr={max_abs_wc:.3f} (pos={max_pos_wc:+.3f}, neg={min_neg_wc:+.3f}) ===",
        flush=True,
    )
    for s in stems_report:
        pa_s = purity_audit.get(s["file"])
        p_tag = (
            f" | 5s_purity={'PASS' if pa_s['purity_pass'] else 'FAIL'}({pa_s['dual_5s_windows']}/{pa_s['active_5s_windows']})"
            if pa_s is not None else ""
        )
        print(
            f"  {s['file']:36s} | share={s['energy_share_pct']:5.1f}% | RMS={s['rms_db']:5.1f}dB | "
            f"active={s['active_s']:5.1f}s | centroid={s['centroid_hz']:6.1f}Hz | mod={s['env_mod_db']:4.1f}dB{p_tag}",
            flush=True,
        )
    return report


def _compute_midi_gate14_metrics(notes: List[Any], audio_mono: np.ndarray, sr: int = MODEL_FS) -> Dict[str, Any]:
    """Compute canonical Gate #14 (minor-2nd clashes >=45ms, max simultaneous polyphony) + Gate H3 precision."""
    ass_dir = PIPE_ROOT.parent / "agent-sound-search"
    if str(ass_dir) not in sys.path:
        sys.path.insert(0, str(ass_dir))
    from audio_diagnostics_pro import audit_midi_sanity_h3

    wn = sorted(
        [(float(n.start), float(n.end), int(n.pitch)) for n in notes if float(n.end) - float(n.start) >= 0.03]
    )
    n_tot = len(wn)
    m2 = 0
    for i in range(n_tot):
        si, ei, pi = wn[i]
        for j in range(i + 1, n_tot):
            sj, ej, pj = wn[j]
            if sj >= ei:
                break
            if min(ei, ej) - max(si, sj) >= 0.045 and abs(pi - pj) == 1:
                m2 += 1
    events: List[Tuple[float, int]] = []
    for s, e, _ in wn:
        events.append((s, 1))
        events.append((e, -1))
    events.sort()
    cur = mx = 0
    for _, d in events:
        cur += d
        if cur > mx:
            mx = cur
    nd = [{"start": s, "end": e, "pitch": p, "vel": 80} for s, e, p in wn]
    h3 = audit_midi_sanity_h3(nd, None, audio_mono, sr, is_perc_keyboard=False)
    pitches = [p for _, _, p in wn]
    prange = f"{min(pitches)}-{max(pitches)}" if pitches else "none"
    clash_lim = max(6, int(0.05 * n_tot))
    return {
        "n_notes": n_tot,
        "minor2nd_clashes_ge45ms": m2,
        "minor2nd_pct": round(100.0 * m2 / max(1, n_tot), 1),
        "minor2nd_limit": clash_lim,
        "max_simultaneous_polyphony": mx,
        "pitch_range": prange,
        "h3_precision_pct": round(float(h3.get("chord_precision_pct", 0.0)), 1),
        "gate14_clean": bool(m2 <= clash_lim and mx <= 10),
    }


def _synth_midi_preview_wav(notes: List[Any], total_samples: int, sr: int = MODEL_FS) -> np.ndarray:
    """Render a clean, warm polyphonic EP/synth audition WAV of exact MIDI notes (same full-song span)."""
    out = np.zeros(max(1, int(total_samples)), dtype=np.float32)
    if not notes:
        return np.stack([out, out], axis=1)
    att_n = max(8, int(0.006 * sr))
    rel_n = max(16, int(0.030 * sr))
    for n in notes:
        st = max(0, int(round(float(n.start) * sr)))
        en = min(total_samples, int(round((float(n.end) + 0.030) * sr)))
        if en - st < 32 or st >= total_samples:
            continue
        L = en - st
        freq = 440.0 * (2.0 ** ((int(n.pitch) - 69) / 12.0))
        vel = max(0.15, min(1.0, float(getattr(n, "velocity", 80)) / 127.0))
        t = np.arange(L, dtype=np.float32) / float(sr)
        ph = 2.0 * np.pi * freq * t
        # Warm electric-piano harmonic timbre (clear pitch without harsh buzzy aliasing)
        wave = np.sin(ph) + 0.32 * np.sin(2.0 * ph) * np.exp(-2.2 * t) + 0.12 * np.sin(3.0 * ph) * np.exp(-4.5 * t)
        env = np.exp(-0.85 * t)
        a_k = min(att_n, L)
        env[:a_k] *= np.linspace(0.0, 1.0, a_k, dtype=np.float32)
        r_k = min(rel_n, L)
        env[-r_k:] *= np.linspace(1.0, 0.0, r_k, dtype=np.float32)
        out[st:en] += (vel * 0.22 * wave * env).astype(np.float32)
    pk = float(np.max(np.abs(out)))
    if pk > 1e-5:
        out = (out * (0.72 / max(pk, 0.72))).astype(np.float32)
    return np.stack([out, out], axis=1)


def audit_separated_midi_purity(out_dir: Path, bpm: float = 120.0) -> Dict[str, Any]:
    """Run canonical Stage-4 Basic Pitch transcription + Gate #14 & H3 purity audit + clean MIDI audition WAVs."""
    if str(PIPE_ROOT) not in sys.path:
        sys.path.insert(0, str(PIPE_ROOT))
    import pretty_midi
    import pipeline_stage4_midi_fx as s4

    rep_path = out_dir / "joint_report.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    midi_dir = out_dir / "midi_audit"
    midi_dir.mkdir(parents=True, exist_ok=True)

    targets: List[Tuple[str, Path]] = [("00_raw_unsplit_input", out_dir / "00_original_input_fullsong.wav")]
    for st in rep.get("stems", []):
        if st.get("slot") == "__rest__" and float(st.get("energy_share_pct", 0.0)) < 2.0:
            continue
        if float(st.get("energy_share_pct", 0.0)) < 0.3:
            continue
        targets.append((st["slot"], out_dir / st["file"]))

    audit: Dict[str, Any] = {}
    print(f"\n=== STAGE-4 MIDI PURITY & GATE #14 AUDIT ({out_dir.name}) ===", flush=True)
    for label, wav_p in targets:
        if not wav_p.is_file():
            continue
        w, sr = sf.read(str(wav_p), dtype="float32")
        mono = w.mean(axis=1) if w.ndim == 2 else w
        inst = s4.transcribe_polyphonic_basic_pitch(wav_p, label, program=81, fmin=65.0, fmax=4200.0)
        pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
        pm.instruments.append(inst)
        mid_path = midi_dir / f"{label}.mid"
        pm.write(str(mid_path))
        prev_wav = _synth_midi_preview_wav(inst.notes, len(mono), sr=sr)
        prev_path = midi_dir / f"{label}_midi_preview.wav"
        sf.write(str(prev_path), prev_wav, sr, subtype="PCM_16")
        g = _compute_midi_gate14_metrics(inst.notes, mono, sr)
        g["midi_file"] = str(mid_path.name)
        g["midi_preview_wav"] = f"midi_audit/{prev_path.name}"
        audit[label] = g
        status = "PASS" if g["gate14_clean"] else "FAIL"
        print(
            f"  [{status}] {label:24s} | notes={g['n_notes']:4d} | m2={g['minor2nd_clashes_ge45ms']:3d} "
            f"({g['minor2nd_pct']:4.1f}%, lim<={g['minor2nd_limit']:2d}) | max_poly={g['max_simultaneous_polyphony']:2d} "
            f"| H3_prec={g['h3_precision_pct']:5.1f}% | range={g['pitch_range']}",
            flush=True,
        )

    rep["midi_purity_audit"] = audit
    rep_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return audit


def _parse_manual_queries(raw_list: Optional[List[str]]) -> Optional[Dict[str, Tuple[float, float]]]:
    if not raw_list:
        return None
    out: Dict[str, Tuple[float, float]] = {}
    for item in raw_list:
        name, span = item.split("=", 1)
        a, b = span.split(":", 1)
        out[name.strip()] = (float(a), float(b))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Full-Song Zero-Shot Joint Competitive Separator (HCF-RoFormer)")
    ap.add_argument("input_wav", type=Path, nargs="?", default=None, help="Input true-stereo polyphonic stem WAV (e.g. stems/other.wav)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--init-anchors", type=int, default=8, help="Initial Round-1 clean anchor cap (default 8; algebraic consolidation prunes twins & REST expands up to --max-anchors)")
    ap.add_argument("--max-anchors", type=int, default=12, help="Safety ceiling for dynamic arbitrary-N discovery (default 12)")
    ap.add_argument("--max-rounds", type=int, default=6, help="Max self-refining REST expansion rounds (default 6)")
    ap.add_argument("--anchor-cos", type=float, default=None, help="Override anchor cosine threshold (default 0.72 instrument, 0.78 vocal)")
    ap.add_argument("--stem-mode", choices=["instrument", "vocal"], default="instrument", help="Tune discovery window & cosine threshold for instruments (`other`) vs multi-part vocals (`backing_vocal`/`vocals`)")
    ap.add_argument("--rest-expand-pct", type=float, default=5.0)
    ap.add_argument("--query", action="append", default=None, help="Optional manual query `name=start_s:end_s`")
    ap.add_argument("--audit-midi", action="store_true", help="Also run canonical Stage-4 Basic Pitch + Gate #14 MIDI purity audit")
    ap.add_argument("--audit-midi-only", action="store_true", help="Run Stage-4 MIDI purity audit on an existing --out-dir without re-separating")
    ap.add_argument("--wav-subtype", choices=["PCM_24", "FLOAT"], default="PCM_24", help="Export WAV subtype (both enforce exact disk readback closure)")
    ap.add_argument("--no-ownership-probe", action="store_true", help="Disable blind self-edit ownership audit")
    args = ap.parse_args()
    if args.audit_midi_only:
        audit_separated_midi_purity(args.out_dir)
    else:
        if args.input_wav is None:
            ap.error("input_wav is required unless --audit-midi-only is set")
        acos = args.anchor_cos if args.anchor_cos is not None else (0.78 if args.stem_mode == "vocal" else 0.72)
        separate_full_song_joint(
            args.input_wav,
            args.out_dir,
            ckpt_path=args.ckpt,
            init_anchors=args.init_anchors,
            max_anchors=args.max_anchors,
            max_rounds=args.max_rounds,
            anchor_cos_thresh=acos,
            rest_expand_pct=args.rest_expand_pct,
            stem_mode=args.stem_mode,
            manual_queries=_parse_manual_queries(args.query),
            enable_ownership_probe=not args.no_ownership_probe,
            wav_subtype=args.wav_subtype,
        )
        if args.audit_midi:
            audit_separated_midi_purity(args.out_dir)
