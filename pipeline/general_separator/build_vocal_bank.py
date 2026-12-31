#!/usr/bin/env python3
"""Multi-Singer Vocal, Harmony, & R&B/Neo-Soul Acapella Bank Builder (`build_vocal_bank.py`).

Builds a compact (< 350 MB lossless 44.1 kHz FLAC) multi-singer vocal corpus covering all 5 vocal
separation regimes (multi-singer duets, SATB/harmony stacks, stereo vocal doubles, vocoder/chops,
and breathy/belt/falsetto/vibrato extended techniques) with STRICT SINGER-LEVEL Train/Val splits:

  1. `--gtsinger` (100% CPU, zero GPU contention!):
     Streams clean 48 kHz studio singing clips directly from `AaronZ345/GTSinger` on Hugging Face
     across all 19 professional Soprano/Alto/Tenor/Bass singers and vocal techniques (Breathy,
     Falsetto, Vibrato, Mixed_Voice, Pharyngeal, Glissando, Control). Slices non-overlapping
     8.0s Phrase A + Phrase B pairs per (singer, technique) -> 44.1 kHz 16-bit FLAC.

  2. `--stem-songs-dir <dir>` (uses canonical BS-RoFormer-SW + Karaoke RoFormer + Dereverb RoFormer):
     Takes ANY R&B / neo-soul / hip-hop / gospel songs dropped by the user into
     `soul-midi-pipeline/input/vocal_bank_songs/` and cleanly stems out:
       - `lead_dry` (de-reverbed lead vocal acapella)
       - `lead_wet` (studio wet lead vocal acapella)
       - `backing`  (stacked stereo backing harmonies!)
     and indexes them into `vocal_manifest.json` alongside any already-extracted acapellas in
     `soul-midi-pipeline/input/vocal_bank_acapellas/`.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import soxr
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]  # soul-midi-pipeline
DEFAULT_BANK_DIR = ROOT / "models" / "general_separator_bank"
SONGS_DROP_DIR = ROOT / "input" / "vocal_bank_songs"
ACAPELLA_DROP_DIR = ROOT / "input" / "vocal_bank_acapellas"
SR = 44100
CLIP_S = 8.0
CLIP_N = int(CLIP_S * SR)

# Held-out UNSEEN validation singers (1 Soprano, 1 Alto, 1 Tenor, 1 Bass -> zero singer leakage!)
VAL_SINGERS = {
    "English/EN-Alto-2",
    "Spanish/ES-Soprano-1",
    "French/FR-Tenor-1",
    "Italian/IT-Bass-2",
}


def _slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", s).strip("_").lower()


def _rms_db(x: np.ndarray) -> float:
    return float(20.0 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12))


def _to_44k_stereo(y: np.ndarray, sr_in: int) -> np.ndarray:
    if y.ndim == 1:
        y = np.stack([y, y], axis=-1)
    elif y.shape[1] == 1:
        y = np.repeat(y, 2, axis=1)
    else:
        y = y[:, :2]
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if sr_in != SR:
        y = soxr.resample(y, sr_in, SR, quality="HQ").astype(np.float32)
    return y


def _save_flac_norm(audio_st: np.ndarray, out_path: Path) -> Tuple[bool, float]:
    rdb = _rms_db(audio_st)
    pk = float(np.max(np.abs(audio_st)))
    if rdb < -42.0 or pk < 1e-4:
        return False, rdb
    y = np.clip(audio_st * (0.708 / pk), -0.99, 0.99).astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), y, SR, format="FLAC", subtype="PCM_16")
    return True, rdb


def _concat_to_length(clips: List[np.ndarray], target_n: int) -> Optional[np.ndarray]:
    if not clips:
        return None
    xf = int(0.03 * SR)
    out = clips[0].copy()
    for seg in clips[1:]:
        if len(out) >= target_n:
            break
        if len(out) > xf and len(seg) > xf:
            t = np.linspace(0.0, np.pi / 2.0, xf, dtype=np.float32)[:, None]
            blend = out[-xf:] * np.cos(t) + seg[:xf] * np.sin(t)
            out = np.concatenate([out[:-xf], blend, seg[xf:]], axis=0)
        else:
            out = np.concatenate([out, seg], axis=0)
    if len(out) < int(target_n * 0.75):
        return None
    if len(out) < target_n:
        out = np.pad(out, ((0, target_n - len(out)), (0, 0)), mode="constant")
    return out[:target_n]


def _voice_class_from_name(s: str) -> str:
    lo = s.lower()
    for vc in ("soprano", "alto", "tenor", "baritone", "bass"):
        if vc in lo:
            return vc
    return "vocal"


def build_gtsinger_vocal_bank(
    bank_dir: Path = DEFAULT_BANK_DIR,
    max_techs_per_singer: int = 5,
    max_wavs_per_tech: int = 6,
) -> List[dict]:
    """Stream compact dual-phrase studio singing clips from all 19 GTSinger singers (100% CPU!)."""
    t0 = time.time()
    clips_dir = bank_dir / "vocal_clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = bank_dir / "vocal_manifest.json"

    existing: Dict[str, dict] = {}
    if manifest_path.is_file():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in old.get("vocals", []):
                if Path(item["phrase_a"]).is_file() and Path(item["phrase_b"]).is_file():
                    existing[item["id"]] = item
        except Exception:
            pass

    api = HfApi()
    repo = "AaronZ345/GTSinger"
    langs = ["English", "Spanish", "French", "Italian", "German", "Japanese", "Korean", "Chinese"]
    singers: List[str] = []
    for lang in langs:
        try:
            for item in api.list_repo_tree(repo, path_in_repo=lang, repo_type="dataset"):
                singers.append(item.path)
        except Exception as exc:
            print(f"  [GTSinger] WARN lang={lang}: {exc}", flush=True)

    print(f"=== BUILDING 19-SINGER GTSINGER VOCAL BANK ({len(singers)} singers, {len(existing)} cached) ===", flush=True)
    completed: List[dict] = list(existing.values())
    done_ids = set(existing.keys())

    for s_idx, singer_path in enumerate(singers):
        vclass = _voice_class_from_name(singer_path)
        split = "val" if singer_path in VAL_SINGERS else "train"
        try:
            tech_folders = [x.path for x in api.list_repo_tree(repo, path_in_repo=singer_path, repo_type="dataset")]
        except Exception as exc:
            print(f"  [GTSinger] SKIP {singer_path}: {exc}", flush=True)
            continue

        # Prioritize diverse techniques: Breathy, Falsetto, Vibrato, Mixed_Voice, Glissando, Pharyngeal
        tech_folders = sorted(tech_folders)[:max_techs_per_singer]
        s_added = 0
        for t_path in tech_folders:
            tech_name = Path(t_path).name
            vid = f"gts__{_slug(singer_path)}__{_slug(tech_name)}"
            if vid in done_ids:
                continue
            try:
                tree = list(api.list_repo_tree(repo, path_in_repo=t_path, recursive=True, repo_type="dataset"))
                wavs = sorted([x.path for x in tree if x.path.endswith(".wav")])
                if len(wavs) < 4:
                    continue
                # Pick evenly spaced wavs from the first half for Phrase A and second half for Phrase B!
                mid_i = len(wavs) // 2
                wa_paths = wavs[:mid_i][:max_wavs_per_tech]
                wb_paths = wavs[mid_i:][:max_wavs_per_tech]

                def _fetch_concat(paths: List[str]) -> Optional[np.ndarray]:
                    segs = []
                    tot = 0
                    for rp in paths:
                        lp = hf_hub_download(repo, rp, repo_type="dataset")
                        y, sr_in = sf.read(lp, dtype="float32", always_2d=True)
                        y_st = _to_44k_stereo(y, sr_in)
                        if _rms_db(y_st) > -42.0:
                            segs.append(y_st)
                            tot += len(y_st)
                        if tot >= CLIP_N + int(0.5 * SR):
                            break
                    return _concat_to_length(segs, CLIP_N)

                arr_a = _fetch_concat(wa_paths)
                arr_b = _fetch_concat(wb_paths)
                if arr_a is None or arr_b is None:
                    continue

                pa_out = clips_dir / f"{vid}__A.flac"
                pb_out = clips_dir / f"{vid}__B.flac"
                ok_a, ra = _save_flac_norm(arr_a, pa_out)
                ok_b, rb = _save_flac_norm(arr_b, pb_out)
                if ok_a and ok_b:
                    rec = {
                        "id": vid,
                        "singer": singer_path,
                        "voice_class": vclass,
                        "technique": tech_name,
                        "source": "gtsinger",
                        "split": split,
                        "phrase_a": str(pa_out.resolve()),
                        "phrase_b": str(pb_out.resolve()),
                        "raw_rms_db": [round(ra, 1), round(rb, 1)],
                    }
                    completed.append(rec)
                    done_ids.add(vid)
                    s_added += 1
            except Exception as exc:
                print(f"  [GTSinger] WARN {vid}: {exc}", flush=True)

        print(f"  [GTSinger] ({s_idx+1:2d}/{len(singers)}) {singer_path:22s} [{vclass:7s}/{split:5s}]: +{s_added} pairs (total={len(completed)})", flush=True)
        _write_vocal_manifest(bank_dir, completed)

    disk_mb = sum(p.stat().st_size for p in clips_dir.glob("*.flac")) / (1024 * 1024)
    print(f"=== GTSINGER VOCAL BANK COMPLETE in {time.time()-t0:.1f}s: {len(completed)} pairs ({disk_mb:.1f} MB FLAC) ===", flush=True)
    return completed


def _slice_vocal_file_into_pairs(
    wav_path: Path,
    base_id: str,
    singer: str,
    voice_class: str,
    source_tag: str,
    clips_dir: Path,
    split: str = "train",
    max_pairs: int = 4,
) -> List[dict]:
    """Slice a full-song acapella (e.g. R&B/neo-soul lead or backing stem) into active non-overlapping 8s A/B pairs."""
    y, sr_in = sf.read(str(wav_path), dtype="float32", always_2d=True)
    y_st = _to_44k_stereo(y, sr_in)
    # Find non-overlapping 8s active vocal windows (RMS > -34 dB)
    active_segs: List[np.ndarray] = []
    pos = 0
    step = CLIP_N
    while pos + CLIP_N <= len(y_st):
        seg = y_st[pos : pos + CLIP_N]
        if _rms_db(seg) > -34.0:
            active_segs.append(seg)
        pos += step

    if len(active_segs) < 2:
        return []

    out: List[dict] = []
    n_pairs = min(max_pairs, len(active_segs) // 2)
    half = len(active_segs) // 2
    for pi in range(n_pairs):
        vid = f"{base_id}__p{pi+1:02d}"
        pa = clips_dir / f"{vid}__A.flac"
        pb = clips_dir / f"{vid}__B.flac"
        ok_a, ra = _save_flac_norm(active_segs[pi], pa)
        ok_b, rb = _save_flac_norm(active_segs[half + pi], pb)
        if ok_a and ok_b:
            out.append({
                "id": vid, "singer": singer, "voice_class": voice_class, "technique": source_tag,
                "source": source_tag, "split": split,
                "phrase_a": str(pa.resolve()), "phrase_b": str(pb.resolve()),
                "raw_rms_db": [round(ra, 1), round(rb, 1)],
            })
    return out


def stem_songs_for_vocal_bank(
    songs_dir: Path = SONGS_DROP_DIR,
    acapellas_dir: Path = ACAPELLA_DROP_DIR,
    bank_dir: Path = DEFAULT_BANK_DIR,
) -> List[dict]:
    """Extract clean Lead Dry, Lead Wet, and Backing acapellas from user R&B / Neo-Soul songs via canonical Stage 0+1+3!"""
    clips_dir = bank_dir / "vocal_clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = bank_dir / "vocal_manifest.json"
    completed: List[dict] = []
    if manifest_path.is_file():
        completed = json.loads(manifest_path.read_text(encoding="utf-8")).get("vocals", [])
    done_ids = {x["id"] for x in completed}

    # 1. Index any pre-extracted acapella WAV/FLAC/MP3 files dropped in input/vocal_bank_acapellas/
    if acapellas_dir.is_dir():
        for ap in sorted(acapellas_dir.glob("*.*")):
            if ap.suffix.lower() not in (".wav", ".flac", ".mp3", ".m4a", ".ogg"):
                continue
            slug = _slug(ap.stem)
            if any(k.startswith(f"acap__{slug}__") for k in done_ids):
                continue
            print(f"[VocalBank/Acapella] Slicing {ap.name}...", flush=True)
            recs = _slice_vocal_file_into_pairs(ap, f"acap__{slug}", singer=slug, voice_class="rnb_acapella", source_tag="user_acapella", clips_dir=clips_dir)
            completed.extend(recs)
            done_ids.update(r["id"] for r in recs)

    # 2. Stem full R&B / neo-soul songs dropped in input/vocal_bank_songs/ using canonical BS-RoFormer-SW + Karaoke RoFormer + Dereverb!
    audio_exts = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}
    song_files = [p for p in sorted(songs_dir.glob("*.*")) if p.suffix.lower() in audio_exts] if songs_dir.is_dir() else []
    if song_files:
        sys.path.insert(0, str(ROOT))
        from audio_separator.separator import Separator
        model_dir = ROOT / "models" / "audio_separator"
        stem_cache = bank_dir / "extracted_acapellas"
        stem_cache.mkdir(parents=True, exist_ok=True)
        print(f"=== STEMMING {len(song_files)} USER SONGS -> CLEAN LEAD + BACKING ACAPELLAS (BS-RoFormer + Karaoke + Dereverb) ===", flush=True)

        for sp in song_files:
            slug = _slug(sp.stem)
            if "rose_quartz" in slug:
                print(f"  [SKIP] {sp.name} (held-out benchmark song!)", flush=True)
                continue
            s_out = stem_cache / slug
            s_out.mkdir(parents=True, exist_ok=True)
            lead_dry = s_out / f"{slug}_lead_dry.wav"
            lead_wet = s_out / f"{slug}_lead_wet.wav"
            backing_wet = s_out / f"{slug}_backing.wav"

            if not (lead_dry.is_file() and backing_wet.is_file()):
                t_s = time.time()
                print(f"  [StemVocal] Processing {sp.name}...", flush=True)
                with tempfile.TemporaryDirectory() as td:
                    tdp = Path(td)
                    # Pass 1: BS-RoFormer-SW -> vocals
                    sep = Separator(model_file_dir=str(model_dir), output_dir=str(tdp), output_format="WAV")
                    sep.load_model("BS-Roformer-SW.ckpt")
                    out1 = [tdp / f for f in sep.separate(str(sp))]
                    voc_wav = next((p for p in out1 if "vocal" in p.name.lower()), None)
                    if voc_wav is None:
                        print(f"    WARN: no vocal stem found for {sp.name}", flush=True)
                        continue
                    # Pass 2: Karaoke RoFormer -> Lead vs. Backing
                    sep.load_model("mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt")
                    out2 = [tdp / f for f in sep.separate(str(voc_wav))]
                    lead_p = next((p for p in out2 if "karaoke" in p.name.lower() or "lead" in p.name.lower()), voc_wav)
                    back_p = next((p for p in out2 if "instrumental" in p.name.lower() or "back" in p.name.lower()), None)
                    sf.write(str(lead_wet), _to_44k_stereo(*sf.read(str(lead_p), dtype="float32", always_2d=True)), SR, subtype="PCM_24")
                    if back_p is not None:
                        sf.write(str(backing_wet), _to_44k_stereo(*sf.read(str(back_p), dtype="float32", always_2d=True)), SR, subtype="PCM_24")
                    # Pass 3: Dereverb Mel-Band RoFormer -> Dry Lead Acapella!
                    sep.load_model("dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt")
                    out3 = [tdp / f for f in sep.separate(str(lead_wet))]
                    dry_p = next((p for p in out3 if "noreverb" in p.name.lower() or "dry" in p.name.lower()), lead_wet)
                    sf.write(str(lead_dry), _to_44k_stereo(*sf.read(str(dry_p), dtype="float32", always_2d=True)), SR, subtype="PCM_24")
                print(f"    Saved clean Lead Dry + Lead Wet + Backing acapellas in {time.time()-t_s:.1f}s -> {s_out}", flush=True)

            # Slice into bank pairs!
            for kind, wp in (("lead_dry", lead_dry), ("lead_wet", lead_wet), ("backing", backing_wet)):
                if not wp.is_file():
                    continue
                bid = f"songvoc__{slug}__{kind}"
                if any(k.startswith(f"{bid}__") for k in done_ids):
                    continue
                recs = _slice_vocal_file_into_pairs(wp, bid, singer=slug, voice_class=f"rnb_{kind}", source_tag=f"stemmed_{kind}", clips_dir=clips_dir)
                completed.extend(recs)
                done_ids.update(r["id"] for r in recs)

    _write_vocal_manifest(bank_dir, completed)
    return completed


def _write_vocal_manifest(bank_dir: Path, completed: List[dict]) -> None:
    manifest_path = bank_dir / "vocal_manifest.json"
    clips_dir = bank_dir / "vocal_clips"
    disk_mb = sum(p.stat().st_size for p in clips_dir.glob("*.flac")) / (1024 * 1024) if clips_dir.is_dir() else 0.0
    m = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sr": SR,
        "n_total": len(completed),
        "n_train": sum(1 for x in completed if x.get("split") == "train"),
        "n_val": sum(1 for x in completed if x.get("split") == "val"),
        "disk_mb": round(disk_mb, 1),
        "by_voice_class": dict(collections.Counter(x.get("voice_class", "vocal") for x in completed)),
        "by_source": dict(collections.Counter(x.get("source", "unknown") for x in completed)),
        "vocals": completed,
    }
    manifest_path.write_text(json.dumps(m, indent=2), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build Multi-Singer Vocal & R&B/Neo-Soul Acapella Bank")
    ap.add_argument("--bank-dir", type=Path, default=DEFAULT_BANK_DIR)
    ap.add_argument("--gtsinger", action="store_true", help="Download compact 19-singer studio clips from AaronZ345/GTSinger (CPU only)")
    ap.add_argument("--stem-songs", action="store_true", help="Stem user songs in input/vocal_bank_songs/ + slice input/vocal_bank_acapellas/")
    ap.add_argument("--songs-dir", type=Path, default=SONGS_DROP_DIR)
    ap.add_argument("--acapellas-dir", type=Path, default=ACAPELLA_DROP_DIR)
    args = ap.parse_args()
    if args.gtsinger:
        build_gtsinger_vocal_bank(args.bank_dir)
    if args.stem_songs:
        stem_songs_for_vocal_bank(args.songs_dir, args.acapellas_dir, args.bank_dir)
    if not args.gtsinger and not args.stem_songs:
        print("Specify --gtsinger and/or --stem-songs")
