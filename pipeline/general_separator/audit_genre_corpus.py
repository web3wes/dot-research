#!/usr/bin/env python3
"""Canonical Quality & Bleed Audit for the 48-Song True-Stereo Genre Corpus.

Runs quantitative bleed/purity checks across every extracted stem and mined solo bar
BEFORE Stage-2 HCF-RoFormer training touches them:
  1. Rule #0 Zero-Leakage Gate: verifies ZERO `rose_quartz` files and zero train/val overlap.
  2. Relative-Energy Bleed Gate (`piano`, `guitar`, `bass`): rejects faint bleed stems
     that sit far below the song's primary melodic energy (would otherwise amplify bleed!).
  3. Karaoke Lead-vs-Backing Correlation Gate: measures ±4 ms max normalized xcorr and
     relative level between `lead_vocal` and `backing_vocal` on active overlapping windows
     to flag lead-bleed ghosts vs genuine stacked harmonies.
  4. Solo-Bar Purity Gate (`419` mined bars): measures spectral flatness, HF cymbal-bleed
     ratio (> 8 kHz vs 100-4000 Hz), absolute RMS, sparsity, and internal timbre self-cosine.
  5. Writes annotated `qa_supervised` flags into `corpus_manifest.json` + `corpus_audit.json`
     and exports a compact WAV listening deck (`corpus_audit.html`) on port 8770 so both
     human ears and automated inspection can verify exact stem cleanliness before training!
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch

GEN_DIR = Path(__file__).resolve().parent
PIPE_ROOT = GEN_DIR.parent
if str(GEN_DIR) not in sys.path:
    sys.path.insert(0, str(GEN_DIR))
CORPUS_DIR = PIPE_ROOT / "models" / "general_separator_bank" / "genre_corpus"
MANIFEST_PATH = CORPUS_DIR / "corpus_manifest.json"
AUDIT_JSON_PATH = CORPUS_DIR / "corpus_audit.json"
AUDITION_DIR = PIPE_ROOT / "output" / "rose_quartz" / "deep_split" / "corpus_audit"
STAGE1_HCF_CKPT = PIPE_ROOT / "models" / "banquet" / "hcf_v2_29m" / "hcf_phase1_best.ckpt"
SR = 44100


@torch.inference_mode()
def _score_bars_neural_purity(
    bar_paths: List[Path],
    ckpt_path: Path = STAGE1_HCF_CKPT,
) -> Dict[str, Dict[str, float]]:
    """Run GPU neural single-instrument self-purity scoring on every mined solo bar!

    For each 6.0 s bar:
      1. `min_cos_4way`: minimum pairwise TimbrePatchEncoder cosine across all 4 x 1.5 s sub-windows.
         Catches any second synth/instrument entering or disappearing partway through the bar!
      2. `hcf_rest_pct`: run Stage-1 29M HCF-RoFormer queried with the bar's own first half (0-3 s)
         AND second half (3-6 s) with `add_rest_slot=True`. If truly 1 instrument, the self-query
         explains ~90-99% of the bar (`hcf_rest_pct` tiny); if a 2nd timbre/bleed layer is present,
         `REST` captures the extra instrument (`hcf_rest_pct` rises!).
      3. `hcf_blind_split_pct`: run Stage-1 HCF-RoFormer in 2-slot blind competitive mode (`n_blind_slots=2`).
         Measures the secondary slot energy share when the model tries to split the bar into 2 sources!
      4. `band_env_corr`: 50 ms envelope correlation between low-mid (80-800 Hz) and high (1.4-6 kHz)
         bands — catches an independent bright synth/vocal/hat layer riding over a steady pad!
    """
    from model_hcf_roformer import HCFRoFormer

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HCFRoFormer.load_checkpoint(ckpt_path, device=str(dev))
    model.eval()
    amp_ctx = torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda"))

    out: Dict[str, Dict[str, float]] = {}
    bs = 8
    target_n = int(round(6.0 * SR))
    half_n = target_n // 2
    qtr_n = target_n // 4

    # Pre-read in small batches to keep RAM tiny
    for i0 in range(0, len(bar_paths), bs):
        batch_ps = bar_paths[i0 : i0 + bs]
        wavs_np: List[np.ndarray] = []
        valid_ps: List[Path] = []
        for p in batch_ps:
            if not p.is_file():
                continue
            w, _ = sf.read(str(p), dtype="float32", always_2d=True)
            w = w[:, :2]
            if len(w) < target_n:
                w = np.pad(w, ((0, target_n - len(w)), (0, 0)))
            else:
                w = w[:target_n]
            pk = float(np.max(np.abs(w)) + 1e-9)
            wavs_np.append((w * (0.85 / pk)).astype(np.float32))
            valid_ps.append(p)
        if not valid_ps:
            continue

        x = torch.from_numpy(np.stack([w.T for w in wavs_np], axis=0)).to(dev)  # (B, 2, T)
        B = x.shape[0]

        with amp_ctx:
            # 1. 4-way sub-window TimbrePatchEncoder cosine matrix
            subs = [x[:, :, k * qtr_n : (k + 1) * qtr_n] for k in range(4)]
            zs = []
            sub_rms = []
            for s in subs:
                pk_s = s.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-5)
                _, z = model.timbre_encoder(s * (0.85 / pk_s))
                zs.append(z.float())  # (B, D) L2-normalized
                sub_rms.append(20.0 * torch.log10(s.pow(2).mean(dim=(1, 2)).sqrt().clamp_min(1e-7)))
            z_stack = torch.stack(zs, dim=1)  # (B, 4, D)
            cos_mat = torch.bmm(z_stack, z_stack.transpose(1, 2))  # (B, 4, 4)
            # Ignore diagonal and any silent quarter (<-38 dB)
            r_stack = torch.stack(sub_rms, dim=1)  # (B, 4)

            # 2. Neural Self-Extraction Residual (query with 1st half vs 2nd half -> measure REST share!)
            q1 = x[:, :, :half_n]
            q1 = q1 * (0.85 / q1.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-5))
            q2 = x[:, :, half_n:]
            q2 = q2 * (0.85 / q2.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-5))

            o1 = model(x, queries_st=q1.unsqueeze(1), add_rest_slot=True, enforce_consistency=True)
            o2 = model(x, queries_st=q2.unsqueeze(1), add_rest_slot=True, enforce_consistency=True)
            e_tot = x.float().pow(2).sum(dim=(1, 2)).clamp_min(1e-12)
            # Check REST energy specifically in the OPPOSITE half (unseen by the query!) AND full bar!
            rest1_full = o1["est_wav"][:, 1].float().pow(2).sum(dim=(1, 2)) / e_tot * 100.0
            rest2_full = o2["est_wav"][:, 1].float().pow(2).sum(dim=(1, 2)) / e_tot * 100.0
            rest1_opp = o1["est_wav"][:, 1, :, half_n:].float().pow(2).sum(dim=(1, 2)) / x[:, :, half_n:].float().pow(2).sum(dim=(1, 2)).clamp_min(1e-12) * 100.0
            rest2_opp = o2["est_wav"][:, 1, :, :half_n].float().pow(2).sum(dim=(1, 2)) / x[:, :, :half_n].float().pow(2).sum(dim=(1, 2)).clamp_min(1e-12) * 100.0
            rest_pct = torch.maximum(torch.maximum(rest1_full, rest2_full), torch.maximum(rest1_opp, rest2_opp))

            # 3. 2-slot Blind Competitive Split check
            ob = model(x, queries_st=None, add_rest_slot=False, n_blind_slots=2, enforce_consistency=True)
            eb0 = ob["est_wav"][:, 0].float().pow(2).sum(dim=(1, 2)) / e_tot * 100.0
            eb1 = ob["est_wav"][:, 1].float().pow(2).sum(dim=(1, 2)) / e_tot * 100.0
            blind_minor_pct = torch.minimum(eb0, eb1)

        # 4. Band-envelope coherence (80-800 Hz vs 1400-6000 Hz at 50 ms hop)
        mono = 0.5 * (x[:, 0].float() + x[:, 1].float())
        freqs = torch.fft.rfftfreq(target_n, d=1.0 / SR, device=dev)
        X_f = torch.fft.rfft(mono, dim=-1)
        m_lo = ((freqs >= 80.0) & (freqs <= 800.0)).float()[None, :]
        m_hi = ((freqs >= 1400.0) & (freqs <= 6000.0)).float()[None, :]
        lo_t = torch.fft.irfft(X_f * m_lo, n=target_n, dim=-1)
        hi_t = torch.fft.irfft(X_f * m_hi, n=target_n, dim=-1)
        hop50 = int(0.05 * SR)
        nf = target_n // hop50
        lo_env = lo_t[:, : nf * hop50].view(B, nf, hop50).pow(2).mean(dim=-1).sqrt()
        hi_env = hi_t[:, : nf * hop50].view(B, nf, hop50).pow(2).mean(dim=-1).sqrt()
        # High-band energy share (if hi band is tiny <-24 dB below low band, ignore band_env_corr)
        hi_rel_db = 20.0 * torch.log10((hi_env.mean(dim=-1) + 1e-7) / (lo_env.mean(dim=-1) + 1e-7))
        lo0 = lo_env - lo_env.mean(dim=-1, keepdim=True)
        hi0 = hi_env - hi_env.mean(dim=-1, keepdim=True)
        bcorr = (lo0 * hi0).sum(dim=-1) / (lo0.norm(dim=-1) * hi0.norm(dim=-1) + 1e-9)

        for bi, p in enumerate(valid_ps):
            act_q = [k for k in range(4) if float(r_stack[bi, k]) > -36.0]
            if len(act_q) >= 2:
                pair_cs = [float(cos_mat[bi, a, b]) for a in act_q for b in act_q if a < b]
                min_c4 = min(pair_cs)
            else:
                min_c4 = 1.0
            out[str(p.resolve())] = {
                "min_cos_4way": round(min_c4, 3),
                "hcf_rest_pct": round(float(rest_pct[bi]), 1),
                "hcf_blind_minor_pct": round(float(blind_minor_pct[bi]), 1),
                "band_env_corr": round(float(bcorr[bi]), 3),
                "hi_rel_db": round(float(hi_rel_db[bi]), 1),
            }

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _rms_db(x: np.ndarray) -> float:
    return float(20.0 * np.log10(math.sqrt(float(np.mean(x * x, dtype=np.float64)) + 1e-12)))


def _peak_norm_write(wav: np.ndarray, out_p: Path, sr: int = SR, max_s: float = 8.0) -> str:
    n_max = int(round(max_s * sr))
    if len(wav) > n_max:
        # Pick the most active 8s window in the middle 80% of the stem
        hop = sr
        best_i, best_r = 0, -120.0
        lo = min(len(wav) - n_max, int(len(wav) * 0.10))
        hi = max(lo + 1, len(wav) - n_max)
        for st in range(lo, hi, hop):
            r = _rms_db(wav[st : st + n_max])
            if r > best_r:
                best_r, best_i = r, st
        seg = wav[best_i : best_i + n_max].copy()
    else:
        seg = wav.copy()
    pk = float(np.max(np.abs(seg)) + 1e-12)
    if pk > 1e-5:
        seg = (seg * (0.88 / pk)).astype(np.float32)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_p), seg, sr, subtype="PCM_16")
    return out_p.name


def _spectral_bleed_metrics(wav: np.ndarray, sr: int = SR) -> Tuple[float, float]:
    """Return `(spectral_flatness, hf_bleed_db)` where `hf_bleed_db = E(>8kHz) - E(100..4kHz)`."""
    mono = 0.5 * (wav[:, 0] + wav[:, 1])
    n_fft = 2048
    win = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    m_mid = (freqs >= 100.0) & (freqs <= 4000.0)
    m_hf = (freqs >= 8000.0) & (freqs <= 18000.0)

    flats, mid_e, hf_e = [], 0.0, 0.0
    step = max(n_fft, len(mono) // 24)
    for st in range(0, max(1, len(mono) - n_fft), step):
        blk = mono[st : st + n_fft]
        if len(blk) < n_fft or float(np.mean(blk * blk)) < 1e-6:
            continue
        p = (np.abs(np.fft.rfft(blk * win)) ** 2) + 1e-12
        gmean = float(np.exp(np.mean(np.log(p[2:]))))
        amean = float(np.mean(p[2:]))
        flats.append(gmean / (amean + 1e-12))
        mid_e += float(np.sum(p[m_mid]))
        hf_e += float(np.sum(p[m_hf]))
    flatness = float(np.mean(flats)) if flats else 1.0
    hf_db = float(10.0 * np.log10((hf_e + 1e-12) / (mid_e + 1e-12)))
    return round(flatness, 4), round(hf_db, 1)


def _active_p90_rms_db(wav: np.ndarray, sr: int = SR, win_s: float = 2.0) -> float:
    """90th-percentile 2-second RMS (dBFS): measures real playing loudness without penalizing sparse arrangements!"""
    w = int(round(win_s * sr))
    n_blk = len(wav) // w
    if n_blk <= 0:
        return _rms_db(wav)
    blk = wav[: n_blk * w].reshape(n_blk, w, -1)
    rms = np.sqrt(np.mean(blk * blk, axis=(1, 2), dtype=np.float64) + 1e-12)
    return round(float(20.0 * np.log10(float(np.percentile(rms, 90)) + 1e-12)), 1)


def _lead_backing_bleed(lead_p: Path, back_p: Path, sr: int = SR) -> Tuple[float, float, float, float]:
    """Return `(xcorr_p75, spec_mag_corr_p75, active_back_p90_db, active_rel_db)`.

    Uses BOTH ±4 ms waveform xcorr AND phase-invariant STFT magnitude-frame correlation
    so EQ/phase-shifted lead ghosts inside `backing_vocal` are caught accurately, while
    genuinely clean soft harmonies (different pitches/notes, low mag-corr) pass!
    """
    la, _ = sf.read(str(lead_p), dtype="float32", always_2d=True)
    ba, _ = sf.read(str(back_p), dtype="float32", always_2d=True)
    n = min(len(la), len(ba))
    lm = 0.5 * (la[:n, 0] + la[:n, 1])
    bm = 0.5 * (ba[:n, 0] + ba[:n, 1])
    back_p90 = _active_p90_rms_db(ba, sr)

    hop = sr  # 1-second windows
    max_lag = int(round(0.004 * sr))
    n_fft = 1024
    win = np.hanning(n_fft).astype(np.float32)

    corrs, mcorrs, rels = [], [], []
    for st in range(0, n - hop, hop * 2):
        ls = lm[st : st + hop]
        bs = bm[st : st + hop]
        lr = float(np.sqrt(np.mean(ls * ls) + 1e-12))
        br = float(np.sqrt(np.mean(bs * bs) + 1e-12))
        if lr < 0.015 or br < 0.008:
            continue
        ls0 = ls - float(np.mean(ls))
        bs0 = bs - float(np.mean(bs))
        denom = float(np.linalg.norm(ls0) * np.linalg.norm(bs0) + 1e-12)
        best_c = 0.0
        for lag in range(-max_lag, max_lag + 1, 8):
            if lag == 0:
                c = abs(float(np.dot(ls0, bs0)) / denom)
            elif lag > 0:
                c = abs(float(np.dot(ls0[lag:], bs0[:-lag])) / denom)
            else:
                k = -lag
                c = abs(float(np.dot(ls0[:-k], bs0[k:])) / denom)
            if c > best_c:
                best_c = c
        corrs.append(best_c)
        rels.append(float(20.0 * np.log10((br + 1e-12) / (lr + 1e-12))))

        # Phase-invariant spectral-magnitude similarity across 8 frames inside the 1 s window
        l_mags, b_mags = [], []
        for fi in range(0, hop - n_fft, hop // 8):
            l_mags.append(np.log1p(np.abs(np.fft.rfft(ls[fi : fi + n_fft] * win)) * 10.0))
            b_mags.append(np.log1p(np.abs(np.fft.rfft(bs[fi : fi + n_fft] * win)) * 10.0))
        lv = np.concatenate(l_mags)
        bv = np.concatenate(b_mags)
        lv = lv - lv.mean()
        bv = bv - bv.mean()
        mc = float(np.dot(lv, bv) / (np.linalg.norm(lv) * np.linalg.norm(bv) + 1e-12))
        mcorrs.append(mc)

    if not corrs:
        return 0.0, 0.0, back_p90, -40.0
    return (
        round(float(np.percentile(corrs, 75)), 3),
        round(float(np.percentile(mcorrs, 75)), 3),
        back_p90,
        round(float(np.median(rels)), 1),
    )


def run_audit() -> Dict[str, Any]:
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    songs = data["songs"]

    # 1. Rule #0 Zero-Leakage Check
    leaked = [s["slug"] for s in songs if "rose_quartz" in s["slug"].lower() or "rose quartz" in s["source_file"].lower()]
    assert not leaked, f"RULE #0 VIOLATION: rose_quartz found in corpus_manifest: {leaked}"
    tr_slugs = {s["slug"] for s in songs if s["split"] == "train"}
    vl_slugs = {s["slug"] for s in songs if s["split"] == "val"}
    assert not (tr_slugs & vl_slugs), "Train/val slug overlap!"

    # 1b. Run GPU Neural Single-Instrument Purity Scorer across any solo bar missing neural metrics!
    need_neural = [Path(b["path"]) for s in songs for b in s.get("solo_bars", []) if "hcf_rest_pct" not in b]
    neural_map: Dict[str, Dict[str, float]] = {}
    for s in songs:
        for b in s.get("solo_bars", []):
            if "hcf_rest_pct" in b:
                neural_map[str(Path(b["path"]).resolve())] = {
                    "min_cos_4way": float(b.get("min_cos_4way", 1.0)),
                    "hcf_rest_pct": float(b.get("hcf_rest_pct", 0.0)),
                    "hcf_blind_minor_pct": float(b.get("hcf_blind_minor_pct", 0.0)),
                    "band_env_corr": float(b.get("band_env_corr", 1.0)),
                    "hi_rel_db": float(b.get("hi_rel_db", -40.0)),
                }
    if need_neural and STAGE1_HCF_CKPT.is_file():
        print(f"Running Stage-1 HCF-RoFormer neural single-synth purity scorer on {len(need_neural)} solo bars...", flush=True)
        neural_map.update(_score_bars_neural_purity(need_neural))

    stem_stats = {k: {"total": 0, "pass": 0, "reject": 0, "rejected_slugs": []} for k in ("piano", "guitar", "bass")}
    harm_stats = {"total": 0, "pass": 0, "reject": 0, "rejected": []}
    bar_stats = {"total": 0, "pass": 0, "reject": 0, "by_kind": {}}

    borderline_stems: List[Tuple[float, str, str, str]] = []
    clean_stems: List[Tuple[float, str, str, str]] = []
    clean_bars: List[Tuple[float, str, dict]] = []
    rejected_bars: List[Tuple[float, str, dict]] = []
    harmony_audit_rows: List[dict] = []

    for s in songs:
        sl = s["slug"]
        stems = s.get("stems", {})
        # Song melodic anchor RMS (loudest of other/piano/guitar/bass)
        inst_rms = [float(stems[k]["rms_db"]) for k in ("other", "piano", "guitar", "bass") if k in stems]
        anchor_rms = max(inst_rms) if inst_rms else -30.0

        # 2. Audit piano / guitar / bass using ACTIVE p90 RMS (doesn't punish sparse clean pianos/Rhodes!)
        for k in ("piano", "guitar", "bass"):
            if k not in stems:
                continue
            stem_stats[k]["total"] += 1
            st_info = stems[k]
            r_db = float(st_info["rms_db"])
            wav_s, _ = sf.read(st_info["path"], dtype="float32", always_2d=True)
            p90_db = _active_p90_rms_db(wav_s)
            rel_db = round(p90_db - anchor_rms, 1)
            flat, hf_db = _spectral_bleed_metrics(wav_s)

            min_p90 = -30.0 if k == "bass" else -31.0
            min_rel = -12.0 if k == "bass" else -14.0
            max_hf = -4.0 if k == "bass" else -2.0
            reasons = []
            if p90_db < min_p90:
                reasons.append(f"quiet_p90({p90_db:.1f}dB)")
            if rel_db < min_rel:
                reasons.append(f"rel_bleed({rel_db:+.1f}dB)")
            if flat > 0.08:
                reasons.append(f"flatness({flat:.3f})")
            if hf_db > max_hf:
                reasons.append(f"hf_bleed({hf_db:+.1f}dB)")

            ok = len(reasons) == 0
            st_info["active_p90_db"] = p90_db
            st_info["rel_db"] = rel_db
            st_info["flatness"] = flat
            st_info["hf_bleed_db"] = hf_db
            st_info["qa_supervised"] = ok
            st_info["qa_reason"] = "ok" if ok else ",".join(reasons)
            if ok:
                stem_stats[k]["pass"] += 1
                clean_stems.append((p90_db, sl, k, st_info["path"]))
            else:
                stem_stats[k]["reject"] += 1
                stem_stats[k]["rejected_slugs"].append(f"{sl}({st_info['qa_reason']})")
                borderline_stems.append((rel_db, sl, k, st_info["path"]))

        # 3. Audit Karaoke Lead vs Backing Vocal harmony pairs (phase-invariant mag corr + waveform xcorr!)
        if "lead_vocal" in stems and "backing_vocal" in stems:
            harm_stats["total"] += 1
            lp, bp = Path(stems["lead_vocal"]["path"]), Path(stems["backing_vocal"]["path"])
            xcorr, mcorr, back_p90, act_rel = _lead_backing_bleed(lp, bp)
            b_rms = float(stems["backing_vocal"]["rms_db"])
            l_rms = float(stems["lead_vocal"]["rms_db"])
            reasons = []
            if back_p90 < -31.0:
                reasons.append(f"quiet_back_p90({back_p90:.1f}dB)")
            if xcorr > 0.35:
                reasons.append(f"lead_xcorr({xcorr:.2f})")
            if mcorr > 0.65:
                reasons.append(f"lead_mag_bleed({mcorr:.2f})")
            ok_h = len(reasons) == 0
            s["harmony_qa"] = {
                "qa_supervised": ok_h,
                "xcorr_p75": xcorr,
                "mag_corr_p75": mcorr,
                "back_p90_db": back_p90,
                "active_rel_db": act_rel,
                "lead_rms_db": l_rms,
                "back_rms_db": b_rms,
                "reason": "ok" if ok_h else ",".join(reasons),
            }
            harmony_audit_rows.append({"slug": sl, "split": s["split"], **s["harmony_qa"]})
            if ok_h:
                harm_stats["pass"] += 1
            else:
                harm_stats["reject"] += 1
                harm_stats["rejected"].append(f"{sl}({s['harmony_qa']['reason']})")

        # 4. Audit every mined solo bar
        for b in s.get("solo_bars", []):
            bar_stats["total"] += 1
            kind = b["stem_kind"]
            bar_stats["by_kind"].setdefault(kind, {"total": 0, "pass": 0, "reject": 0})
            bar_stats["by_kind"][kind]["total"] += 1

            parent_qa = True if kind == "other" else bool(stems.get(kind, {}).get("qa_supervised", False))
            wav_b, _ = sf.read(b["path"], dtype="float32", always_2d=True)
            flat, hf_db = _spectral_bleed_metrics(wav_b)
            b_rms = float(b["rms_db"])
            sp = float(b["sparsity"])
            sc = float(b["self_cos"])
            nm = neural_map.get(str(Path(b["path"]).resolve()), {})
            min_c4 = float(nm.get("min_cos_4way", sc))
            hcf_rest = float(nm.get("hcf_rest_pct", 0.0))
            blind_min = float(nm.get("hcf_blind_minor_pct", 0.0))
            bcorr = float(nm.get("band_env_corr", 1.0))
            hi_rel = float(nm.get("hi_rel_db", -40.0))

            reasons = []
            if not parent_qa:
                reasons.append("parent_stem_bleed")
            if b_rms < -33.0:
                reasons.append(f"quiet({b_rms:.1f}dB)")
            if sp < 0.88:
                reasons.append(f"low_sparsity({sp:.2f})")
            if sc < 0.78:
                reasons.append(f"low_selfcos({sc:.2f})")
            if flat > 0.06:
                reasons.append(f"flatness({flat:.3f})")
            if hf_db > -3.0:
                reasons.append(f"hf_bleed({hf_db:+.1f}dB)")
            # Calibrated neural single-synth purity gates specifically protecting `other` bars from multi-synth overlap!
            # Verified against ear-audited anchors:
            #   - Kaytranada Glowed Up 146s (CLEAN 1-synth): rest=0.0%, bcorr=0.935, c4=0.676 -> PASS
            #   - Hiatus Kaiyote Red Room 204s (CLEAN 1-synth): rest=0.0%, hi=-43dB, c4=0.980 -> PASS
            #   - Toro y Moi So Many Details 262s (2-synth bleed): rest=15.6%, bcorr=0.264 -> REJECT
            if kind == "other":
                if min_c4 < 0.65:
                    reasons.append(f"4way_drift({min_c4:.2f})")
                if hcf_rest > 5.0:
                    reasons.append(f"multi_synth_rest({hcf_rest:.1f}%)")
                if hi_rel > -18.0 and bcorr < 0.55:
                    reasons.append(f"indep_hi_layer(corr={bcorr:.2f})")

            ok_b = len(reasons) == 0
            b["flatness"] = flat
            b["hf_bleed_db"] = hf_db
            b["min_cos_4way"] = min_c4
            b["hcf_rest_pct"] = hcf_rest
            b["hcf_blind_minor_pct"] = blind_min
            b["band_env_corr"] = bcorr
            b["hi_rel_db"] = hi_rel
            b["qa_supervised"] = ok_b
            b["qa_reason"] = "ok" if ok_b else ",".join(reasons)
            if ok_b:
                bar_stats["pass"] += 1
                bar_stats["by_kind"][kind]["pass"] += 1
                clean_bars.append((float(b["purity_score"]), sl, b))
            else:
                bar_stats["reject"] += 1
                bar_stats["by_kind"][kind]["reject"] += 1
                rejected_bars.append((b_rms, sl, b))

    # Write annotated corpus_manifest.json + corpus_audit.json
    MANIFEST_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")

    # 5. Export compact human-ear + agent-ear listening deck (`corpus_audit.html`)
    AUDITION_DIR.mkdir(parents=True, exist_ok=True)
    for old_w in AUDITION_DIR.glob("*.wav"):
        old_w.unlink(missing_ok=True)

    audition_items: List[dict] = []

    def _add_clip(group: str, title: str, meta: str, src_path: Path, fname: str, max_s: float = 8.0) -> None:
        if not src_path.is_file():
            return
        w, sr_i = sf.read(str(src_path), dtype="float32", always_2d=True)
        out_name = _peak_norm_write(w[:, :2], AUDITION_DIR / fname, sr=sr_i, max_s=max_s)
        audition_items.append({"group": group, "title": title, "meta": meta, "file": out_name})

    # Pick diverse PASS solo bars (incl. real commercial analog synths verified by neural single-synth purity!)
    want_bar_slugs = [
        ("toro_y_moi_so_many_details", "other"),
        ("toro_y_moi_ordinary_pleasure", "other"),
        ("toro_y_moi_harm_in_change", "other"),
        ("kaytranada_glowed_up", "other"),
        ("kaytranada_you_re_the_one", "other"),
        ("hiatus_kaiyote_red_room", "other"),
        ("alicia_keys_you_dont_know_my_name", "piano"),
        ("christina_kuria_too_good", "guitar"),
        ("robert_glasper_afro_blue", "piano"),
    ]
    song_by_slug = {s["slug"]: s for s in songs}
    for sl_w, kind_w in want_bar_slugs:
        s_rec = song_by_slug.get(sl_w)
        if not s_rec:
            continue
        cands = [b for b in s_rec.get("solo_bars", []) if b["stem_kind"] == kind_w and b.get("qa_supervised")]
        if cands:
            cands.sort(key=lambda x: (x.get("hcf_rest_pct", 99.0), -x.get("min_cos_4way", 0.0)))
            b = cands[0]
            _add_clip(
                "PASS_SOLO_BARS",
                f"{sl_w} [{b['stem_kind']} solo bar {b['start_s']:.0f}s-{b['end_s']:.0f}s]",
                f"PASS | rms={b['rms_db']}dB | c4={b.get('min_cos_4way')} | rest={b.get('hcf_rest_pct')}% | bcorr={b.get('band_env_corr')} | sp={b['sparsity']}",
                Path(b["path"]),
                f"pass_bar_{sl_w}_{b['stem_kind']}.wav",
                max_s=6.0,
            )
    # Specifically export the rejected toro_y_moi_so_many_details 262-268s bar (if rejected) + 2 other rejected `other` bars for ear verification!
    other_rej = [(b.get("hcf_rest_pct", 0.0), s["slug"], b) for s in songs for b in s.get("solo_bars", []) if b["stem_kind"] == "other" and not b.get("qa_supervised")]
    other_rej.sort(key=lambda x: -x[0])
    # Always inspect toro_y_moi_so_many_details 262s bar explicitly in console & deck!
    for s_rec in songs:
        if s_rec["slug"] in ("toro_y_moi_so_many_details", "kaytranada_glowed_up", "hiatus_kaiyote_red_room"):
            for b in s_rec.get("solo_bars", []):
                if b["stem_kind"] == "other":
                    print(
                        f"  [CALIB] {s_rec['slug']} {b['start_s']:5.0f}-{b['end_s']:5.0f}s | "
                        f"qa={b['qa_supervised']} ({b['qa_reason']}) | c4={b['min_cos_4way']} | "
                        f"rest={b['hcf_rest_pct']}% | blind2={b['hcf_blind_minor_pct']}% | "
                        f"bcorr={b['band_env_corr']} (hi={b['hi_rel_db']}dB)",
                        flush=True,
                    )

    # Pick 3 REJECTED stems/bars so we verify our bleed detector by ear!
    borderline_stems.sort(key=lambda x: x[0])
    for idx_r, (rel_db, sl_r, k_r, p_r) in enumerate(borderline_stems[:2]):
        st_r = song_by_slug[sl_r]["stems"][k_r]
        _add_clip(
            "REJECTED_BLEED",
            f"REJECTED STEM: {sl_r} [{k_r}]",
            f"REJECTED ({st_r['qa_reason']}) | rms={st_r['rms_db']}dB | rel={rel_db:+.1f}dB | hf={st_r['hf_bleed_db']}dB",
            Path(p_r),
            f"reject_stem_{idx_r+1}_{sl_r}_{k_r}.wav",
            max_s=8.0,
        )
    if rejected_bars:
        rejected_bars.sort(key=lambda x: -x[0])  # loudest rejected bar (most informative!)
        _, sl_rb, b_rb = rejected_bars[0]
        _add_clip(
            "REJECTED_BLEED",
            f"REJECTED BAR: {sl_rb} [{b_rb['stem_kind']} {b_rb['start_s']:.0f}s]",
            f"REJECTED ({b_rb['qa_reason']}) | rms={b_rb['rms_db']}dB | sp={b_rb['sparsity']} | flat={b_rb['flatness']}",
            Path(b_rb["path"]),
            f"reject_bar_{sl_rb}_{b_rb['stem_kind']}.wav",
            max_s=6.0,
        )

    # Pick 2 flagship clean stems (bass + guitar)
    for sl_s, k_s in [("thundercat_them_changes", "bass"), ("steve_lacy_dark_red", "guitar")]:
        st_s = song_by_slug.get(sl_s, {}).get("stems", {}).get(k_s)
        if st_s:
            _add_clip(
                "PASS_INSTRUMENTS",
                f"{sl_s} [{k_s}.flac]",
                f"{'PASS' if st_s['qa_supervised'] else 'REJECT'} ({st_s['qa_reason']}) | rms={st_s['rms_db']}dB | rel={st_s['rel_db']:+.1f}dB",
                Path(st_s["path"]),
                f"inst_{sl_s}_{k_s}.wav",
                max_s=8.0,
            )

    # Pick 4 same-song Lead + Backing Vocal harmony pairs (Yebba, Smino, Lucky Daye, Alicia Keys)
    for sl_v in ("yebba_distance", "smino_wild_irish_roses", "lucky_daye_roll_sum_mo", "alicia_keys_you_dont_know_my_name"):
        s_v = song_by_slug.get(sl_v)
        if not s_v:
            continue
        st_v = s_v.get("stems", {})
        hq = s_v.get("harmony_qa", {})
        if "lead_vocal" in st_v and "backing_vocal" in st_v:
            # Find an 8s window where BOTH lead & backing are active together!
            la, _ = sf.read(st_v["lead_vocal"]["path"], dtype="float32", always_2d=True)
            ba, _ = sf.read(st_v["backing_vocal"]["path"], dtype="float32", always_2d=True)
            n = min(len(la), len(ba))
            win_n = 8 * SR
            best_st, best_sc = 0, -200.0
            for st in range(0, max(1, n - win_n), 2 * SR):
                sc = min(_rms_db(la[st : st + win_n]), _rms_db(ba[st : st + win_n]))
                if sc > best_sc:
                    best_sc, best_st = sc, st
            seg_l = la[best_st : best_st + win_n, :2]
            seg_b = ba[best_st : best_st + win_n, :2]
            fn_l = _peak_norm_write(seg_l, AUDITION_DIR / f"voc_{sl_v}_lead.wav", SR, max_s=8.0)
            fn_b = _peak_norm_write(seg_b, AUDITION_DIR / f"voc_{sl_v}_backing.wav", SR, max_s=8.0)
            tag = "PASS" if hq.get("qa_supervised") else f"REJECT({hq.get('reason')})"
            meta_str = f"{tag} | window={best_st/SR:.0f}s-{(best_st+win_n)/SR:.0f}s | xcorr={hq.get('xcorr_p75')} | back_rel={hq.get('active_rel_db')}dB"
            audition_items.append({"group": "VOCAL_HARMONIES", "title": f"{sl_v} — LEAD VOCAL", "meta": meta_str, "file": fn_l})
            audition_items.append({"group": "VOCAL_HARMONIES", "title": f"{sl_v} — BACKING VOCALS", "meta": meta_str, "file": fn_b})

    # Write clean HTML audition page on port 8770
    sections_html = []
    group_titles = [
        ("PASS_SOLO_BARS", "1. PASSED Mined Single-Instrument Solo Bars (Supervised Targets)"),
        ("PASS_INSTRUMENTS", "2. PASSED Stage-1 Isolated Instrument Stems (Bass / Guitar)"),
        ("VOCAL_HARMONIES", "3. Same-Song Karaoke Splits: Lead Vocal vs. Backing Harmonies (Time-Aligned)"),
        ("REJECTED_BLEED", "4. AUTO-REJECTED Stems & Bars (Bleed / Quiet Filter Verification)"),
    ]
    for gkey, gtitle in group_titles:
        cards = []
        for it in [x for x in audition_items if x["group"] == gkey]:
            border = "#ef4444" if gkey == "REJECTED_BLEED" else "#10b981"
            cards.append(
                f"<div style='background:#111827;border:1px solid {border};border-radius:10px;padding:12px;margin-bottom:10px'>"
                f"<div style='font-weight:700;color:#f9fafb;font-size:14px'>{it['title']}</div>"
                f"<div style='color:#9ca3af;font-size:12px;margin:4px 0 8px'>{it['meta']}</div>"
                f"<audio controls preload='none' style='width:100%' src='corpus_audit/{it['file']}'></audio>"
                f"</div>"
            )
        sections_html.append(f"<h2 style='color:#38bdf8;margin-top:24px'>{gtitle}</h2>" + "\n".join(cards))

    html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>48-Song Corpus Bleed & Purity Audit</title></head>"
        "<body style='background:#030712;color:#e5e7eb;font-family:system-ui,sans-serif;max-width:960px;margin:0 auto;padding:24px'>"
        "<div style='display:flex;justify-content:space-between;align-items:center'>"
        "<h1 style='margin:0;color:#fff'>48-Song Real-Music Corpus Audit</h1>"
        "<a href='v3_audition.html' style='color:#38bdf8;font-weight:700'>← Back to HCF-RoFormer Audition Deck</a></div>"
        f"<p style='color:#9ca3af'>Songs: <b>{len(songs)}</b> ({len(tr_slugs)} train / {len(vl_slugs)} val) | "
        f"Solo Bars Passed: <b>{bar_stats['pass']}/{bar_stats['total']}</b> | "
        f"Harmony Pairs Passed: <b>{harm_stats['pass']}/{harm_stats['total']}</b> | "
        f"Piano: <b>{stem_stats['piano']['pass']}/{stem_stats['piano']['total']}</b> | "
        f"Guitar: <b>{stem_stats['guitar']['pass']}/{stem_stats['guitar']['total']}</b> | "
        f"Bass: <b>{stem_stats['bass']['pass']}/{stem_stats['bass']['total']}</b> | "
        f"Rose Quartz Leaks: <b style='color:#10b981'>0</b></p>"
        + "\n".join(sections_html)
        + "</body></html>"
    )
    html_path = AUDITION_DIR.parent / "corpus_audit.html"
    html_path.write_text(html, encoding="utf-8")

    summary = {
        "n_songs": len(songs),
        "n_train": len(tr_slugs),
        "n_val": len(vl_slugs),
        "val_slugs": sorted(vl_slugs),
        "rose_quartz_leaks": 0,
        "stems": stem_stats,
        "harmonies": harm_stats,
        "solo_bars": bar_stats,
        "audition_clips": audition_items,
        "audition_html": str(html_path),
    }
    AUDIT_JSON_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== 48-SONG CORPUS BLEED & PURITY AUDIT COMPLETE ===")
    print(f"  Zero-Leakage Check: rose_quartz=0 | train={len(tr_slugs)} | val={len(vl_slugs)}")
    for k in ("bass", "piano", "guitar"):
        st = stem_stats[k]
        print(f"  Stem [{k:6s}]: PASS={st['pass']:2d}/{st['total']:2d} | REJECT={st['reject']:2d} {st['rejected_slugs'][:5]}")
    print(f"  Harmonies    : PASS={harm_stats['pass']:2d}/{harm_stats['total']:2d} | REJECT={harm_stats['reject']:2d} {harm_stats['rejected'][:5]}")
    print(f"  Solo Bars    : PASS={bar_stats['pass']:3d}/{bar_stats['total']:3d} | REJECT={bar_stats['reject']:3d} | by_kind={bar_stats['by_kind']}")
    print(f"  Audition Deck: http://127.0.0.1:8770/corpus_audit.html ({len(audition_items)} WAVs)")
    return summary


if __name__ == "__main__":
    run_audit()
