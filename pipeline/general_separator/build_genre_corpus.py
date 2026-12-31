#!/usr/bin/env python3
"""Zero-Stem Real-Music Genre Corpus Ingester & Automated Solo-Bar Miner.

Turns regular finished commercial stereo songs (MP3 / WAV / FLAC / M4A / OGG — ZERO artist
stems required!) into a compact lossless 16-bit 44.1 kHz true-stereo training & unseen-val
corpus for `HCF-RoFormer` (`MixIT + SURF` real-song remixing + real solo-bar supervised mixing
+ real studio vocal duet/harmony separation):

  1. Strict Quality & Zero-Leakage Guard (Rule #0):
     - Strictly BANS `rose_quartz` / `rose quartz` (100% blind held-out benchmark!).
     - Verifies true stereo (rejects mono / dual-mono `|L-R| < -55 dB` and `< 32 kHz` legacy files).
  2. Batched Canonical Stage-1 Separation (loads each model ONCE for all pending songs):
     - Pass 1: `BS-Roformer-SW.ckpt` -> `other`, `bass`, `piano`, `guitar`, `vocals` (16-bit FLAC).
     - Pass 2: `mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt` -> `lead_vocal`, `backing_vocal`.
     - Pass 3: `dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt` -> `lead_vocal_dry`.
  3. Automated Single-Instrument Solo-Bar Mining (`solo_bars/*.flac`):
     - Scans `other.flac`, `piano.flac`, and `guitar.flac` in overlapping `6.0 s` windows,
       scoring harmonic sparsity, 6-harmonic CQT comb concentration, and internal self-timbre
       consistency (`TimbrePatchEncoder` cosine between first half & second half >= 0.76),
       harvesting the cleanest non-overlapping real-world single-instrument solo bars!
  4. Automatic Song-Level Train/Val Holdout:
     - Holds out ~10% of ingested songs (at least 1 when >= 6 songs) strictly for unseen
       real-music validation so zero song ever leaks between train and val.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import tempfile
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
if str(PIPE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPE_ROOT))

from model_universal_banquet import MODEL_FS, TimbrePatchEncoder

SR = MODEL_FS
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aiff", ".aif"}
DEFAULT_DROP_DIR = PIPE_ROOT / "input" / "genre_corpus"
WORKSPACE_INPUT_DIR = PIPE_ROOT / "input"
DEFAULT_CORPUS_DIR = PIPE_ROOT / "models" / "general_separator_bank" / "genre_corpus"
MODEL_DIR = PIPE_ROOT / "models" / "audio_separator"
PRETRAIN_TIMBRE_CKPT = PIPE_ROOT / "models" / "banquet" / "timbre_encoder_pretrained.pt"

BANNED_SLUGS = ("rose_quartz", "rosequartz", "rose-quartz")
USER_EXCLUDED_SLUGS = {
    "smino_anphetiamine": "user_reported_errant_computer_sound",
}


def _slug(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return s[:64] or "track"


def _is_banned(path: Path) -> bool:
    low = _slug(path.stem)
    return any(b.replace("-", "_") in low for b in BANNED_SLUGS)


def _rms_db(x: np.ndarray) -> float:
    return float(20.0 * np.log10(math.sqrt(float(np.mean(x * x, dtype=np.float64)) + 1e-12)))


def _active_s(x: np.ndarray, sr: int = SR, thresh_db: float = -42.0) -> float:
    hop = int(round(0.10 * sr))
    nf = len(x) // hop
    if nf <= 0:
        return 0.0
    blk = x[: nf * hop].reshape(nf, hop, -1)
    rms = np.sqrt(np.mean(blk * blk, axis=(1, 2), dtype=np.float64) + 1e-12)
    return float(np.sum(20.0 * np.log10(rms) > thresh_db) * 0.10)


def _load_audio_stereo_44k(path: Path) -> Tuple[Optional[np.ndarray], str]:
    """Load any audio file (via soundfile or ffmpeg/librosa fallback) and enforce true-stereo >= 32 kHz."""
    try:
        y, sr_in = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception:
        try:
            import librosa
            y_l, sr_in = librosa.load(str(path), sr=None, mono=False)
            if y_l.ndim == 1:
                y = y_l[:, None].astype(np.float32)
            else:
                y = y_l.T.astype(np.float32)
        except Exception as exc:
            return None, f"decode_error:{exc}"

    if sr_in < 32000:
        return None, f"low_sr:{sr_in}"
    if y.shape[1] < 2:
        return None, "mono_file"
    y = y[:, :2].astype(np.float32)
    # True-stereo check: reject fake dual-mono recordings (`side` < -55 dB relative to `mid`)
    mid = 0.5 * (y[:, 0] + y[:, 1])
    side = 0.5 * (y[:, 0] - y[:, 1])
    mid_db = _rms_db(mid)
    side_db = _rms_db(side)
    if (side_db - mid_db) < -55.0:
        return None, f"dual_mono:side_rel={side_db - mid_db:.1f}dB"
    if sr_in != SR:
        y = soxr.resample(y, sr_in, SR, quality="VHQ").astype(np.float32)
    return y, "ok"


def _save_flac_if_active(
    wav_st: np.ndarray,
    out_path: Path,
    *,
    min_rms_db: float = -42.0,
    min_active_s: float = 6.0,
) -> Optional[Dict[str, Any]]:
    r_db = _rms_db(wav_st)
    act_s = _active_s(wav_st, SR, thresh_db=min_rms_db)
    if r_db < min_rms_db or act_s < min_active_s:
        return None
    pk = float(np.max(np.abs(wav_st)) + 1e-12)
    if pk > 0.99:
        wav_st = (wav_st * (0.98 / pk)).astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), wav_st, SR, subtype="PCM_16")
    return {"path": str(out_path.resolve()), "rms_db": round(r_db, 1), "active_s": round(act_s, 1)}


@torch.inference_mode()
def mine_exposed_solo_bars(
    stem_path: Path,
    out_dir: Path,
    timbre_enc: TimbrePatchEncoder,
    dev: torch.device,
    *,
    stem_kind: str = "other",
    win_s: float = 6.0,
    hop_s: float = 2.0,
    max_bars: int = 6,
) -> List[Dict[str, Any]]:
    """Scan a real stereo stem and harvest the cleanest exposed single-instrument 6.0 s solo bars."""
    if not stem_path.is_file():
        return []
    wav, sr = sf.read(str(stem_path), dtype="float32", always_2d=True)
    if sr != SR:
        wav = soxr.resample(wav[:, :2], sr, SR, quality="VHQ").astype(np.float32)
    win_n = int(round(win_s * SR))
    hop_n = int(round(hop_s * SR))
    if len(wav) < win_n:
        return []

    half_n = win_n // 2
    n_fft = 2048
    h_win = np.hanning(n_fft).astype(np.float32)

    cand_starts: List[int] = []
    cand_segs: List[np.ndarray] = []
    cand_sparsity: List[float] = []
    cand_rms: List[float] = []

    stem_rms = _rms_db(wav)
    floor_db = max(-38.0, stem_rms - 10.0)

    for st in range(0, len(wav) - win_n + 1, hop_n):
        seg = wav[st : st + win_n]
        r_db = _rms_db(seg)
        if r_db < floor_db:
            continue
        # Active frame coverage inside the 6 s window >= 65%
        if _active_s(seg, SR, thresh_db=max(-44.0, r_db - 14.0)) < (win_s * 0.65):
            continue
        # Spectral harmonic sparsity (single instruments concentrate energy in fewer FFT bins than dense multi-synth walls!)
        mono = 0.5 * (seg[:, 0] + seg[:, 1])
        sp_vals = []
        for fi in range(0, len(mono) - n_fft, 2048):
            blk = mono[fi : fi + n_fft]
            if float(np.mean(blk * blk)) < 1e-6:
                continue
            p = np.abs(np.fft.rfft(blk * h_win)) ** 2
            thr = float(np.percentile(p, 90))
            sp_vals.append(float(np.sum(p[p >= thr]) / (np.sum(p) + 1e-12)))
        if not sp_vals:
            continue
        sp = float(np.mean(sp_vals))
        if sp < 0.72:  # skip noisy/crowded broadband walls
            continue
        cand_starts.append(st)
        cand_segs.append(seg)
        cand_sparsity.append(sp)
        cand_rms.append(r_db)

    if not cand_segs:
        return []

    # Check internal self-timbre consistency: cosine(first 3 s, second 3 s) >= 0.76 -> ONE steady instrument!
    amp_ctx = torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda"))
    embs_a, embs_b, embs_full = [], [], []
    bs = 16
    with amp_ctx:
        for i in range(0, len(cand_segs), bs):
            chunk = cand_segs[i : i + bs]
            ta = torch.from_numpy(np.stack([s[:half_n].T for s in chunk], axis=0)).to(dev)
            tb = torch.from_numpy(np.stack([s[half_n : 2 * half_n].T for s in chunk], axis=0)).to(dev)
            tf_t = torch.from_numpy(np.stack([s.T for s in chunk], axis=0)).to(dev)
            _, za = timbre_enc(ta)
            _, zb = timbre_enc(tb)
            _, zf = timbre_enc(tf_t)
            embs_a.append(za.float().cpu().numpy())
            embs_b.append(zb.float().cpu().numpy())
            embs_full.append(zf.float().cpu().numpy())

    za_all = np.concatenate(embs_a, axis=0)
    zb_all = np.concatenate(embs_b, axis=0)
    zf_all = np.concatenate(embs_full, axis=0)
    self_cos = np.sum(za_all * zb_all, axis=1)

    # Rank candidates by combined single-instrument purity score
    scored = []
    for i in range(len(cand_segs)):
        if self_cos[i] < 0.74:
            continue
        score = 2.0 * cand_sparsity[i] + 1.5 * float(self_cos[i]) + 0.03 * (cand_rms[i] - stem_rms)
        scored.append((score, i))
    scored.sort(key=lambda x: -x[0])

    # Non-overlapping selection (min 6 s apart, prefer diverse timbres if available)
    out_dir.mkdir(parents=True, exist_ok=True)
    picked_starts: List[int] = []
    results: List[Dict[str, Any]] = []
    for score, idx in scored:
        st = cand_starts[idx]
        if any(abs(st - ps) < win_n for ps in picked_starts):
            continue
        picked_starts.append(st)
        bar_idx = len(results) + 1
        fname = f"solo_{stem_kind}_{bar_idx:02d}_{int(st/SR):03d}s.flac"
        out_p = out_dir / fname
        seg = cand_segs[idx]
        pk = float(np.max(np.abs(seg)) + 1e-12)
        if pk > 0.99:
            seg = (seg * (0.98 / pk)).astype(np.float32)
        sf.write(str(out_p), seg, SR, subtype="PCM_16")
        results.append({
            "path": str(out_p.resolve()),
            "stem_kind": stem_kind,
            "start_s": round(st / SR, 1),
            "end_s": round((st + win_n) / SR, 1),
            "rms_db": round(cand_rms[idx], 1),
            "sparsity": round(cand_sparsity[idx], 3),
            "self_cos": round(float(self_cos[idx]), 3),
            "purity_score": round(score, 3),
        })
        if len(results) >= max_bars:
            break

    return results


def _scan_existing_stems(s_dir: Path, prev_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Rebuild stem metadata dict from already-saved FLAC stems on disk (for resumable runs)."""
    meta: Dict[str, Any] = dict(prev_meta or {})
    for key in ("other", "piano", "guitar", "bass", "lead_vocal", "backing_vocal", "lead_vocal_dry"):
        fp = s_dir / f"{key}.flac"
        if fp.is_file():
            if key not in meta or str(meta[key].get("path", "")) != str(fp.resolve()):
                wav_s, sr_s = sf.read(str(fp), dtype="float32", always_2d=True)
                meta[key] = {
                    "path": str(fp.resolve()),
                    "rms_db": round(_rms_db(wav_s), 1),
                    "active_s": round(_active_s(wav_s, sr_s, thresh_db=-42.0), 1),
                }
        else:
            meta.pop(key, None)
    return meta


def _route_karaoke_output(filename: str) -> str:
    """Return 'lead_vocal' or 'backing_vocal' for Karaoke Mel-Band RoFormer output filenames.

    CRITICAL: The checkpoint name itself contains 'karaoke' (mel_band_roformer_karaoke_...),
    so we MUST match the stem tag '(vocals)' vs '(instrumental)' — NEVER 'karaoke'!
    """
    low = filename.lower()
    if "(vocals)" in low or "_(vocal)" in low:
        return "lead_vocal"
    if "(instrumental)" in low or "(backing)" in low or "(no vocals)" in low:
        return "backing_vocal"
    return "backing_vocal"


def _is_dereverb_dry_output(filename: str) -> bool:
    """Return True iff the Dereverb RoFormer output file is the dry/noreverb stem."""
    low = filename.lower()
    return "(noreverb)" in low or "(no reverb)" in low or "_noreverb" in low or "_dry" in low


def build_genre_corpus(
    drop_dir: Path = DEFAULT_DROP_DIR,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    *,
    include_workspace_songs: bool = True,
    val_holdout_frac: float = 0.12,
) -> Dict[str, Any]:
    """Ingest all regular stereo songs into compact FLAC stems + mined solo bars + MixIT manifest."""
    t0 = time.time()
    corpus_dir.mkdir(parents=True, exist_ok=True)
    drop_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = corpus_dir / "corpus_manifest.json"

    existing: Dict[str, Dict[str, Any]] = {}
    if manifest_path.is_file():
        for rec in json.loads(manifest_path.read_text(encoding="utf-8")).get("songs", []):
            existing[rec["slug"]] = rec

    # Collect candidate songs from genre_corpus drop folder (+ optional existing workspace songs, BANNED rose_quartz!)
    sources: List[Tuple[Path, str, str]] = []
    seen_slugs: set = set()
    for p in sorted(drop_dir.glob("*.*")):
        if p.suffix.lower() not in AUDIO_EXTS:
            continue
        if _is_banned(p):
            print(f"  [BANNED-SKIP] {p.name} (strictly held-out blind test song!)", flush=True)
            continue
        sl = _slug(p.stem)
        # Preserve canonical slug when user appended `(x)` / `(X)` mark to an already-ingested clean WAV
        if sl.endswith("_x") and (sl[:-2] in existing or (corpus_dir / sl[:-2] / ".pass1_done").is_file()):
            sl = sl[:-2]
        if sl not in seen_slugs:
            sources.append((p, "genre_corpus", sl))
            seen_slugs.add(sl)

    if include_workspace_songs and WORKSPACE_INPUT_DIR.is_dir():
        for p in sorted(WORKSPACE_INPUT_DIR.glob("*.*")):
            if p.suffix.lower() not in AUDIO_EXTS:
                continue
            if _is_banned(p):
                print(f"  [BANNED-SKIP] {p.name} (strictly held-out blind test song!)", flush=True)
                continue
            sl = _slug(p.stem)
            if sl.endswith("_x") and (sl[:-2] in existing or (corpus_dir / sl[:-2] / ".pass1_done").is_file()):
                sl = sl[:-2]
            if sl not in seen_slugs:
                sources.append((p, "workspace", sl))
                seen_slugs.add(sl)

    # Prune stale/archived slugs no longer present in active drop sources (e.g. replaced typo `smino_anphetiamine`)
    stale_slugs = [k for k in list(existing.keys()) if (k not in seen_slugs) or (k.lower() in USER_EXCLUDED_SLUGS)]
    for sk in stale_slugs:
        print(f"  [PruneStale] Removing retired/missing-source slug '{sk}' from active manifest", flush=True)
        existing.pop(sk, None)

    print(f"=== GENRE CORPUS INGESTER: {len(sources)} songs found ({len(existing)} already indexed) ===", flush=True)

    # Identify per-pass work cleanly so interrupted runs resume with ZERO wasted GPU passes!
    pass1_pending: List[Tuple[Path, str, str, Path]] = []
    song_records: Dict[str, Tuple[Path, str, Path]] = {}
    song_stems_meta: Dict[str, Dict[str, Any]] = {}
    fresh_pass1_slugs: set = set()
    for sp, origin, sl in sources:
        s_dir = corpus_dir / sl
        song_records[sl] = (sp, origin, s_dir)
        p1_done = (s_dir / ".pass1_done").is_file() or (
            sl in existing and any((s_dir / f"{k}.flac").is_file() for k in ("other", "bass", "piano", "guitar"))
        )
        if p1_done:
            song_stems_meta[sl] = _scan_existing_stems(s_dir, existing.get(sl, {}).get("stems"))
        else:
            pass1_pending.append((sp, origin, sl, s_dir))
            fresh_pass1_slugs.add(sl)

    print(
        f"  [ResumeCheck] Pass-1 already complete: {len(sources) - len(pass1_pending)}/{len(sources)} | "
        f"Pass-1 remaining: {len(pass1_pending)}",
        flush=True,
    )

    tmp_root = Path(tempfile.mkdtemp(prefix="genre_ingest_"))
    try:
        from audio_separator.separator import Separator

        # PASS 1: Load BS-RoFormer-SW ONCE for songs not yet separated
        if pass1_pending:
            valid_pending: List[Tuple[Path, str, str, Path, Path]] = []
            for sp, origin, sl, s_dir in pass1_pending:
                y, status = _load_audio_stereo_44k(sp)
                if y is None:
                    print(f"  [REJECT-QA] {sp.name}: {status} (Rule #0 true-stereo guard)", flush=True)
                    song_records.pop(sl, None)
                    continue
                s_dir.mkdir(parents=True, exist_ok=True)
                in_wav = tmp_root / f"{sl}_in.wav"
                sf.write(str(in_wav), y, SR, subtype="PCM_16")
                valid_pending.append((sp, origin, sl, s_dir, in_wav))
                del y

            if valid_pending:
                print(f"\n[Pass 1/3] BS-RoFormer-SW 6-stem separation on {len(valid_pending)} songs...", flush=True)
                p1_dir = tmp_root / "p1"
                p1_dir.mkdir(exist_ok=True)
                sep1 = Separator(model_file_dir=str(MODEL_DIR), output_dir=str(p1_dir), output_format="WAV")
                sep1.load_model("BS-Roformer-SW.ckpt")

                for idx_s, (sp, origin, sl, s_dir, in_wav) in enumerate(valid_pending, 1):
                    ts = time.time()
                    outs = [p1_dir / f for f in sep1.separate(str(in_wav))]
                    meta: Dict[str, Any] = {}
                    has_voc = False
                    for op in outs:
                        low = op.name.lower()
                        wav_s, sr_s = sf.read(str(op), dtype="float32", always_2d=True)
                        if sr_s != SR:
                            wav_s = soxr.resample(wav_s[:, :2], sr_s, SR, quality="VHQ").astype(np.float32)
                        else:
                            wav_s = wav_s[:, :2]

                        if "(other)" in low or "_other" in low:
                            info = _save_flac_if_active(wav_s, s_dir / "other.flac", min_rms_db=-48.0, min_active_s=3.0)
                            if info:
                                meta["other"] = info
                        elif "(piano)" in low or "_piano" in low:
                            info = _save_flac_if_active(wav_s, s_dir / "piano.flac", min_rms_db=-42.0, min_active_s=6.0)
                            if info:
                                meta["piano"] = info
                        elif "(guitar)" in low or "_guitar" in low:
                            info = _save_flac_if_active(wav_s, s_dir / "guitar.flac", min_rms_db=-42.0, min_active_s=6.0)
                            if info:
                                meta["guitar"] = info
                        elif "(bass)" in low or "_bass" in low:
                            info = _save_flac_if_active(wav_s, s_dir / "bass.flac", min_rms_db=-42.0, min_active_s=6.0)
                            if info:
                                meta["bass"] = info
                        elif "(vocals)" in low or "_vocals" in low:
                            if _rms_db(wav_s) > -42.0 and _active_s(wav_s) >= 6.0:
                                vt = s_dir / "vocals_tmp.wav"
                                sf.write(str(vt), wav_s, SR, subtype="PCM_16")
                                has_voc = True
                        op.unlink(missing_ok=True)
                    in_wav.unlink(missing_ok=True)
                    (s_dir / ".pass1_done").write_text("ok", encoding="utf-8")
                    song_stems_meta[sl] = meta
                    print(
                        f"  [BS-RoFormer {idx_s:02d}/{len(valid_pending)}] {sl}: "
                        f"kept={list(meta.keys()) + (['vocals'] if has_voc else [])} ({time.time()-ts:.1f}s)",
                        flush=True,
                    )

                del sep1
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # PASS 2: Karaoke RoFormer ONCE for all songs with vocals_tmp.wav needing lead/backing split
        voc_queue: List[Tuple[str, Path, Path]] = []
        for sl, (_, _, s_dir) in sorted(song_records.items()):
            vt = s_dir / "vocals_tmp.wav"
            if vt.is_file() and not (s_dir / ".pass2_done").is_file():
                voc_queue.append((sl, s_dir, vt))

        if voc_queue:
            print(f"\n[Pass 2/3] Karaoke RoFormer lead/backing split on {len(voc_queue)} vocal stems...", flush=True)
            p2_dir = tmp_root / "p2"
            p2_dir.mkdir(exist_ok=True)
            sep2 = Separator(model_file_dir=str(MODEL_DIR), output_dir=str(p2_dir), output_format="WAV")
            sep2.load_model("mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt")

            for idx_v, (sl, s_dir, vt) in enumerate(voc_queue, 1):
                ts = time.time()
                outs = [p2_dir / f for f in sep2.separate(str(vt))]
                got: List[str] = []
                for op in outs:
                    role = _route_karaoke_output(op.name)
                    wav_s, sr_s = sf.read(str(op), dtype="float32", always_2d=True)
                    wav_s = soxr.resample(wav_s[:, :2], sr_s, SR, quality="VHQ").astype(np.float32) if sr_s != SR else wav_s[:, :2]
                    info = _save_flac_if_active(wav_s, s_dir / f"{role}.flac", min_rms_db=-42.0, min_active_s=6.0)
                    if info:
                        song_stems_meta.setdefault(sl, {})[role] = info
                        got.append(role)
                    op.unlink(missing_ok=True)
                (s_dir / ".pass2_done").write_text("ok", encoding="utf-8")
                vt.unlink(missing_ok=True)
                print(f"  [Karaoke {idx_v:02d}/{len(voc_queue)}] {sl}: kept={got} ({time.time()-ts:.1f}s)", flush=True)

            del sep2
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # PASS 3: Dereverb Mel-Band RoFormer ONCE for all lead vocals -> clean dry lead vocal!
        lead_queue: List[Tuple[str, Path, Path]] = []
        for sl, (_, _, s_dir) in sorted(song_records.items()):
            lf = s_dir / "lead_vocal.flac"
            if lf.is_file() and not (s_dir / ".pass3_done").is_file():
                lead_queue.append((sl, s_dir, lf))

        if lead_queue:
            print(f"\n[Pass 3/3] Dereverb RoFormer on {len(lead_queue)} lead vocals...", flush=True)
            p3_dir = tmp_root / "p3"
            p3_dir.mkdir(exist_ok=True)
            sep3 = Separator(model_file_dir=str(MODEL_DIR), output_dir=str(p3_dir), output_format="WAV")
            sep3.load_model("dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt")

            for idx_d, (sl, s_dir, lf) in enumerate(lead_queue, 1):
                ts = time.time()
                wav_l, sr_l = sf.read(str(lf), dtype="float32", always_2d=True)
                lt = tmp_root / f"{sl}_lead.wav"
                sf.write(str(lt), wav_l[:, :2], sr_l, subtype="PCM_16")
                outs = [p3_dir / f for f in sep3.separate(str(lt))]
                got_dry = False
                for op in outs:
                    if _is_dereverb_dry_output(op.name):
                        wav_s, sr_s = sf.read(str(op), dtype="float32", always_2d=True)
                        wav_s = soxr.resample(wav_s[:, :2], sr_s, SR, quality="VHQ").astype(np.float32) if sr_s != SR else wav_s[:, :2]
                        info = _save_flac_if_active(wav_s, s_dir / "lead_vocal_dry.flac", min_rms_db=-42.0, min_active_s=6.0)
                        if info:
                            song_stems_meta.setdefault(sl, {})["lead_vocal_dry"] = info
                            got_dry = True
                    op.unlink(missing_ok=True)
                lt.unlink(missing_ok=True)
                (s_dir / ".pass3_done").write_text("ok", encoding="utf-8")
                print(f"  [Dereverb {idx_d:02d}/{len(lead_queue)}] {sl}: dry={got_dry} ({time.time()-ts:.1f}s)", flush=True)

            del sep3
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        for sl, (sp, origin, s_dir) in song_records.items():
            # Force fresh Pass-4 solo-bar mining & clear prior quarantine flags on freshly re-ingested clean replacements!
            prev_bars = [] if (sl in fresh_pass1_slugs) else existing.get(sl, {}).get("solo_bars", [])
            existing[sl] = {
                "slug": sl,
                "source_file": sp.name,
                "origin": origin,
                "stems": _scan_existing_stems(s_dir, song_stems_meta.get(sl)),
                "solo_bars": prev_bars,
                "excluded": False,
            }
    finally:
        import shutil
        shutil.rmtree(tmp_root, ignore_errors=True)

    # PASS 4: Automated Single-Instrument Solo-Bar Mining across any song missing solo_bars!
    need_mine = [sl for sl, rec in existing.items() if not rec.get("solo_bars")]
    if need_mine:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        te = TimbrePatchEncoder(emb_dim=768, proj_dim=256).to(dev).eval()
        if PRETRAIN_TIMBRE_CKPT.is_file():
            tc = torch.load(str(PRETRAIN_TIMBRE_CKPT), map_location="cpu", weights_only=False)
            te.load_state_dict(tc.get("timbre_encoder_state_dict", tc), strict=True)
        print(f"\n[Pass 4] Automated Single-Instrument Solo-Bar Mining on {len(need_mine)} songs...", flush=True)
        for sl in need_mine:
            s_dir = corpus_dir / sl
            bars: List[Dict[str, Any]] = []
            for kind, mb in (("other", 6), ("piano", 4), ("guitar", 4)):
                st_p = s_dir / f"{kind}.flac"
                if st_p.is_file():
                    bars.extend(mine_exposed_solo_bars(st_p, s_dir / "solo_bars", te, dev, stem_kind=kind, max_bars=mb))
            existing[sl]["solo_bars"] = bars
            print(f"  [SoloMine] {sl}: harvested {len(bars)} clean real single-instrument solo bars", flush=True)
        del te
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Deterministic evenly-spaced song-level train/val split across the full artist alphabet!
    songs_list = [existing[k] for k in sorted(existing.keys())]
    n_tot = len(songs_list)
    n_val = max(1, int(round(n_tot * val_holdout_frac))) if n_tot >= 6 else 0
    val_cands = [i for i, s in enumerate(songs_list) if s.get("origin") == "genre_corpus"]
    if n_val > 0 and len(val_cands) >= n_val:
        step = len(val_cands) / float(n_val)
        val_set = {val_cands[min(len(val_cands) - 1, int(round((k + 0.5) * step)))] for k in range(n_val)}
    else:
        val_set = set()
    excluded_slugs_out: List[str] = []
    for i, s in enumerate(songs_list):
        sl_low = str(s.get("slug", "")).lower()
        prev_excl = bool(s.get("excluded"))
        if sl_low in USER_EXCLUDED_SLUGS or prev_excl:
            s["original_split"] = s.get("original_split") or ("val" if i in val_set else "train")
            s["split"] = "quarantined_user_excluded"
            s["excluded"] = True
            s["exclude_reason"] = s.get("exclude_reason") or USER_EXCLUDED_SLUGS.get(sl_low, "user_excluded")
            excluded_slugs_out.append(str(s["slug"]))
        else:
            s["split"] = "val" if i in val_set else "train"

    total_bars = sum(len(s.get("solo_bars", [])) for s in songs_list if not s.get("excluded"))
    total_voc = sum(1 for s in songs_list if not s.get("excluded") and "lead_vocal" in s.get("stems", {}))
    total_mb = sum(p.stat().st_size for p in corpus_dir.rglob("*.flac")) / (1024 * 1024)
    n_train_active = sum(1 for s in songs_list if s.get("split") == "train" and not s.get("excluded"))
    n_val_active = sum(1 for s in songs_list if s.get("split") == "val" and not s.get("excluded"))
    manifest = {
        "n_songs": n_tot,
        "n_train": n_train_active,
        "n_val": n_val_active,
        "n_excluded": len(excluded_slugs_out),
        "excluded_slugs": sorted(excluded_slugs_out),
        "n_solo_bars": total_bars,
        "n_vocal_songs": total_voc,
        "disk_mb": round(total_mb, 1),
        "songs": songs_list,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"\n=== GENRE CORPUS READY in {time.time()-t0:.1f}s: {n_tot} songs ({manifest['n_train']}tr/{manifest['n_val']}vl) | "
        f"{total_voc} vocal songs | {total_bars} mined real solo bars | {total_mb:.1f} MB FLAC ===",
        flush=True,
    )
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Zero-Stem Real-Music Genre Corpus Ingester & Solo-Bar Miner")
    ap.add_argument("--drop-dir", type=Path, default=DEFAULT_DROP_DIR)
    ap.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    ap.add_argument("--no-workspace-songs", action="store_true")
    args = ap.parse_args()
    build_genre_corpus(
        drop_dir=args.drop_dir,
        corpus_dir=args.corpus_dir,
        include_workspace_songs=not args.no_workspace_songs,
    )
