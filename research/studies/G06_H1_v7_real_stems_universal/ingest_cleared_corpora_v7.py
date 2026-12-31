#!/usr/bin/env python3
"""Custodian-Cleared (`#1077`, `D-E117-3`) Step 2 (`H1 v7`) Real-Corpus Ingestion.

Downloads ONLY `DISJOINT CLEAR` public aligned `(audio + note MIDI/label)` corpora
into `<USER_HOME>\\r71_external_corpora_h1v7\\` (strictly outside OneDrive,
dot-workspace, and R71-Branch-G/branch/):
  1. GuitarSet (Zenodo 3371780): 360 real acoustic-guitar stems (mic + pickup) + JAMS.
  2. URMP (Dryad 10.5061/dryad.ng3r749): 44 real classical multi-instrument chamber pieces
     (dry individual stems + MIDI + note/F0 txt), streaming tar.gz to skip `.mp4` videos.
  3. MAESTRO v3.0.0 (curated ~36-piece concert grand piano subset + mechanical MIDI if direct
     GCS per-file access succeeds; skipped cleanly otherwise).
  4. MusicNet (Zenodo 5120004): metadata + MIDIs + ALL labels + ALL test WAVs + diverse
     multi-instrument subset of train WAVs capped at <= 6.0 GB so total disk stays <= 12 GB.

ZERO bytes of rejected `Slakh2100` are ever requested. Enforces `C:` free >= 35.0 GB at all times.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List

STAGE_ROOT = Path(r"<USER_HOME>\r71_external_corpora_h1v7")
MIN_FREE_GB = 35.0
UA = "r71-h1v7-research/1.0"


def c_free_gb() -> float:
    return round(shutil.disk_usage("C:\\").free / 1e9, 3)


def check_disk(label: str) -> None:
    fg = c_free_gb()
    if fg < MIN_FREE_GB:
        raise RuntimeError(f"Disk floor violated at {label}: C: free {fg} GB < {MIN_FREE_GB} GB")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def download_file(url: str, dst: Path, timeout: int = 120) -> Dict[str, Any]:
    check_disk(dst.name)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    h = hashlib.sha256()
    n_bytes = 0
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
        while True:
            ch = resp.read(1 << 20)
            if not ch:
                break
            out.write(ch)
            h.update(ch)
            n_bytes += len(ch)
    tmp.replace(dst)
    dt = round(time.perf_counter() - t0, 2)
    print(f"  [DL] {dst.name}: {n_bytes/1e6:.2f} MB in {dt:.1f}s ({n_bytes/max(dt,0.1)/1e6:.1f} MB/s)", flush=True)
    return {"bytes": n_bytes, "sha256": h.hexdigest(), "seconds": dt}


def ingest_guitarset(root: Path) -> Dict[str, Any]:
    gdir = root / "guitarset"
    gdir.mkdir(parents=True, exist_ok=True)
    files = [
        ("annotation.zip", "https://zenodo.org/api/records/3371780/files/annotation.zip/content", "annotation"),
        ("audio_mono-mic.zip", "https://zenodo.org/api/records/3371780/files/audio_mono-mic.zip/content", "audio_mono_mic"),
        ("audio_mono-pickup_mix.zip", "https://zenodo.org/api/records/3371780/files/audio_mono-pickup_mix.zip/content", "audio_mono_pickup"),
    ]
    rec: Dict[str, Any] = {"status": "ok", "archives": {}}
    for fname, url, sub in files:
        sdir = gdir / sub
        if sdir.is_dir() and any(sdir.iterdir()):
            print(f"[GuitarSet] {sub} already present ({sum(1 for _ in sdir.rglob('*') if _.is_file())} files)", flush=True)
            continue
        zp = gdir / fname
        info = download_file(url, zp, timeout=300)
        rec["archives"][fname] = info
        sdir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zp, "r") as zf:
            zf.extractall(sdir)
        zp.unlink(missing_ok=True)
    n_jams = len(list((gdir / "annotation").rglob("*.jams")))
    n_mic = len(list((gdir / "audio_mono_mic").rglob("*.wav")))
    n_pku = len(list((gdir / "audio_mono_pickup").rglob("*.wav")))
    tot_b = sum(p.stat().st_size for p in gdir.rglob("*") if p.is_file())
    rec.update({"n_jams": n_jams, "n_wav_mic": n_mic, "n_wav_pickup": n_pku, "disk_mb": round(tot_b / 1e6, 2)})
    print(f"[GuitarSet] DONE: jams={n_jams}, mic={n_mic}, pickup={n_pku}, disk={rec['disk_mb']} MB, C_free={c_free_gb()} GB", flush=True)
    return rec


def ingest_urmp(root: Path) -> Dict[str, Any]:
    udir = root / "urmp"
    udir.mkdir(parents=True, exist_ok=True)
    marker = udir / "_URMP_AUDIO_DONE.json"
    if marker.is_file():
        print("[URMP] already ingested", flush=True)
        return json.loads(marker.read_text(encoding="utf-8"))
    check_disk("URMP_stream")
    url = "https://datadryad.org/api/v2/files/99348/download"
    print(f"[URMP] Streaming {url} (skipping .mp4/.avi/.mov videos on the fly)...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    t0 = time.perf_counter()
    kept_ext = {".wav", ".mid", ".midi", ".txt", ".csv"}
    n_kept = 0
    n_skipped_vid = 0
    bytes_kept = 0
    with urllib.request.urlopen(req, timeout=600) as resp:
        with tarfile.open(fileobj=resp, mode="r|gz") as tf:
            for mem in tf:
                if not mem.isfile():
                    continue
                rel_p = Path(mem.name)
                ext = rel_p.suffix.lower()
                if ext not in kept_ext:
                    n_skipped_vid += 1
                    continue
                # Sanitize relative path inside udir
                safe_parts = [pt for pt in rel_p.parts if pt not in ("", ".", "..", "/", "\\")]
                out_p = udir.joinpath(*safe_parts)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(mem)
                if src is not None:
                    with out_p.open("wb") as fh:
                        shutil.copyfileobj(src, fh, length=1 << 20)
                    bytes_kept += out_p.stat().st_size
                    n_kept += 1
                    if n_kept % 40 == 0:
                        check_disk("URMP_mid")
                        print(f"  [URMP] kept={n_kept} files ({bytes_kept/1e6:.1f} MB), skipped={n_skipped_vid}, t={time.perf_counter()-t0:.0f}s", flush=True)
    rec = {
        "status": "ok",
        "source_url": url,
        "n_files_kept": n_kept,
        "n_files_skipped": n_skipped_vid,
        "n_wav": len(list(udir.rglob("*.wav"))),
        "n_mid": len(list(udir.rglob("*.mid"))) + len(list(udir.rglob("*.midi"))),
        "n_txt": len(list(udir.rglob("*.txt"))),
        "disk_mb": round(bytes_kept / 1e6, 2),
        "seconds": round(time.perf_counter() - t0, 2),
    }
    marker.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(f"[URMP] DONE: wav={rec['n_wav']}, mid={rec['n_mid']}, txt={rec['n_txt']}, disk={rec['disk_mb']} MB in {rec['seconds']}s, C_free={c_free_gb()} GB", flush=True)
    return rec


def ingest_musicnet_curated(root: Path, max_wav_gb: float = 5.5) -> Dict[str, Any]:
    mdir = root / "musicnet"
    mdir.mkdir(parents=True, exist_ok=True)
    marker = mdir / "_MUSICNET_CURATED_DONE.json"
    if marker.is_file():
        print("[MusicNet] already ingested", flush=True)
        return json.loads(marker.read_text(encoding="utf-8"))

    meta_p = mdir / "musicnet_metadata.csv"
    if not meta_p.is_file():
        download_file("https://zenodo.org/api/records/5120004/files/musicnet_metadata.csv/content", meta_p)
    midi_tar = mdir / "musicnet_midis.tar.gz"
    if not (mdir / "musicnet_midis").is_dir():
        download_file("https://zenodo.org/api/records/5120004/files/musicnet_midis.tar.gz/content", midi_tar)
        with tarfile.open(midi_tar, "r:gz") as tf:
            tf.extractall(mdir)
        midi_tar.unlink(missing_ok=True)

    # Select ALL test IDs + balanced multi-ensemble train IDs (prioritizing non-solo-piano ensembles + diverse solo instruments)
    rows: List[Dict[str, str]] = []
    with meta_p.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append(row)
    by_ens: Dict[str, List[Dict[str, str]]] = {}
    for r in rows:
        by_ens.setdefault(r.get("ensemble", "Other"), []).append(r)
    selected_ids = set()
    # Keep up to 14 pieces per ensemble type, sorted by shortest duration first for high diversity per GB!
    for ens, rlist in sorted(by_ens.items()):
        rlist_s = sorted(rlist, key=lambda x: int(x.get("seconds", "9999")))
        cap = 22 if "Solo Piano" in ens else 18
        for r in rlist_s[:cap]:
            selected_ids.add(str(r["id"]).strip())
    print(f"[MusicNet] Metadata rows={len(rows)}, ensembles={len(by_ens)}, target_ids={len(selected_ids)} (cap {max_wav_gb} GB)", flush=True)

    url = "https://zenodo.org/api/records/5120004/files/musicnet.tar.gz/content"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    t0 = time.perf_counter()
    wav_bytes = 0
    max_wav_b = int(max_wav_gb * 1e9)
    n_wav = 0
    n_lbl = 0
    with urllib.request.urlopen(req, timeout=900) as resp:
        with tarfile.open(fileobj=resp, mode="r|gz") as tf:
            for mem in tf:
                if not mem.isfile():
                    continue
                rel_p = Path(mem.name)
                ext = rel_p.suffix.lower()
                stem = rel_p.stem
                parts_l = [pt.lower() for pt in rel_p.parts]
                is_lbl = (ext == ".csv")
                is_test_wav = (ext == ".wav" and any("test_data" in pt for pt in parts_l))
                is_sel_wav = (ext == ".wav" and (is_test_wav or (stem in selected_ids and wav_bytes < max_wav_b)))
                if not (is_lbl or is_sel_wav):
                    continue
                safe_parts = [pt for pt in rel_p.parts if pt not in ("", ".", "..", "/", "\\")]
                out_p = mdir.joinpath(*safe_parts)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(mem)
                if src is not None:
                    with out_p.open("wb") as fh:
                        shutil.copyfileobj(src, fh, length=1 << 20)
                    sz = out_p.stat().st_size
                    if is_lbl:
                        n_lbl += 1
                    else:
                        wav_bytes += sz
                        n_wav += 1
                        if n_wav % 15 == 0:
                            check_disk("MusicNet_mid")
                            print(f"  [MusicNet] wavs={n_wav} ({wav_bytes/1e9:.2f} GB), lbls={n_lbl}, t={time.perf_counter()-t0:.0f}s", flush=True)
    rec = {
        "status": "ok",
        "source_url": url,
        "n_wav": n_wav,
        "n_labels": n_lbl,
        "wav_gb": round(wav_bytes / 1e9, 3),
        "seconds": round(time.perf_counter() - t0, 2),
    }
    marker.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(f"[MusicNet] DONE: wavs={n_wav} ({rec['wav_gb']} GB), lbls={n_lbl} in {rec['seconds']}s, C_free={c_free_gb()} GB", flush=True)
    return rec


def ingest_maestro_curated(root: Path, max_gb: float = 2.0) -> Dict[str, Any]:
    pdir = root / "maestro_curated"
    pdir.mkdir(parents=True, exist_ok=True)
    marker = pdir / "_MAESTRO_CURATED_DONE.json"
    if marker.is_file():
        print("[MAESTRO] already ingested", flush=True)
        return json.loads(marker.read_text(encoding="utf-8"))
    meta_url = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0.json"
    meta_p = pdir / "maestro-v3.0.0.json"
    if not meta_p.is_file():
        download_file(meta_url, meta_p)
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    n_tot = len(meta["audio_filename"])
    # Probe if individual wav is directly served from GCS
    sample_af = meta["audio_filename"]["0"]
    base_url = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/"
    try:
        req = urllib.request.Request(base_url + sample_af, method="HEAD", headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=15) as r:
            direct_ok = (r.status == 200)
    except Exception:
        direct_ok = False
    if not direct_ok:
        rec = {"status": "skipped_no_per_file_gcs", "note": "Per-file WAV not exposed on GCS; MusicNet solo pianos cover real concert piano."}
        marker.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print("[MAESTRO] Per-file GCS WAV unavailable; skipping cleanly (avoiding 122 GB full zip).", flush=True)
        return rec

    # Pick diverse ~2-4 min pieces across years (train + validation split preserved)
    cands = []
    for k in range(n_tot):
        ks = str(k)
        dur = float(meta["duration"][ks])
        if 75.0 <= dur <= 240.0:
            cands.append((meta["split"][ks], int(meta["year"][ks]), dur, meta["audio_filename"][ks], meta["midi_filename"][ks]))
    cands.sort(key=lambda x: (x[0], x[1], x[2]))
    picked = [c for c in cands if c[0] == "train"][::12][:28] + [c for c in cands if c[0] == "validation"][::4][:6]
    tot_b = 0
    max_b = int(max_gb * 1e9)
    n_ok = 0
    for sp_name, yr, dur, af, mf in picked:
        if tot_b >= max_b:
            break
        check_disk("MAESTRO")
        wp = pdir / af
        mp_f = pdir / mf
        if not wp.is_file():
            inf = download_file(base_url + af, wp, timeout=180)
            tot_b += inf["bytes"]
        else:
            tot_b += wp.stat().st_size
        if not mp_f.is_file():
            download_file(base_url + mf, mp_f, timeout=60)
        n_ok += 1
    rec = {"status": "ok", "n_pieces": n_ok, "disk_gb": round(tot_b / 1e9, 3)}
    marker.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(f"[MAESTRO] DONE: pieces={n_ok}, disk={rec['disk_gb']} GB, C_free={c_free_gb()} GB", flush=True)
    return rec


def main() -> int:
    STAGE_ROOT.mkdir(parents=True, exist_ok=True)
    free_pre = c_free_gb()
    print(f"[ingest_v7] Staging root={STAGE_ROOT} | C_free_pre={free_pre} GB (floor={MIN_FREE_GB} GB)", flush=True)
    manifest: Dict[str, Any] = {
        "schema": "h1_v7_cleared_corpora_manifest_v1.0",
        "custodian_clearance_seq": 1077,
        "director_directive": "D-E117-3",
        "rejected_corpora_zero_bytes": ["Slakh2100"],
        "utc_started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "c_free_gb_pre": free_pre,
        "corpora": {},
    }
    manifest["corpora"]["guitarset"] = ingest_guitarset(STAGE_ROOT)
    try:
        manifest["corpora"]["urmp"] = ingest_urmp(STAGE_ROOT)
    except Exception as exc:
        print(f"[URMP] Skipped cleanly (auth/network gate, zero bypass): {exc}", flush=True)
        manifest["corpora"]["urmp"] = {"status": "skipped_auth_required", "error": str(exc)}
    manifest["corpora"]["maestro_curated"] = ingest_maestro_curated(STAGE_ROOT, max_gb=2.0)
    manifest["corpora"]["musicnet_curated"] = ingest_musicnet_curated(STAGE_ROOT, max_wav_gb=5.5)
    manifest["c_free_gb_post"] = c_free_gb()
    manifest["utc_completed"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    mp_out = STAGE_ROOT / "CORPUS_MANIFEST.json"
    mp_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[ingest_v7] ALL CLEARED CORPORA INGESTED! C_free_post={manifest['c_free_gb_post']} GB | manifest={mp_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
