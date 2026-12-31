"""Adaptive (Non-Hardcoded) Stage 1: Drum/Percussion Discovery + Vocal Split + Base Stem Audit.

Instead of assuming every song has 6 drum pieces:
  1. Runs MDX23C-DrumSep as a 6-bucket prior (kick, snare, toms, hh, ride, crash).
  2. Computes exact residual (drums - sum(6)) to detect extra unmodeled percussion (>6 case).
  3. Auto-prunes dead / bleed-only buckets (<6 case) via active transient & cross-bleed audit.
  4. Runs unsupervised hit-fingerprint clustering (spectral centroid, flatness, decay ratio,
     band ratios, pitch) inside every active bucket to discover multi-instrument layers
     (e.g. closed vs open hi-hat, shaker/tambourine, snare vs rimshot/clap, high/mid/floor toms).
  5. Splits vocals into lead_vocal + backing_harmonies via Karaoke Mel-Band RoFormer and checks
     exact conservation SNR.
  6. Checks mono vs true-stereo on vocals before choosing the right de-echo/de-reverb model
     (peak-normalized UVR-De-Echo-Aggressive for mono; stereo benchmark for stereo).
  7. Exports section-targeted MP3 previews for direct ear inspection of all stems & sub-buckets.
"""

from __future__ import annotations
import sys
import json
import time
import shutil
import subprocess
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from audio_separator.separator import Separator
from pipeline_utils import OUTPUT_DIR, ROOT, SEP_MODELS_DIR as MODELS_DIR, ensure_ffmpeg_on_path, find_active_audio_spans, get_separator_kwargs, empty_cache

FFMPEG = ensure_ffmpeg_on_path()

MODEL_DRUMSEP = "MDX23C-DrumSep-aufr33-jarredou.ckpt"
MODEL_KARAOKE = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
MODEL_DEECHO_MONO = "UVR-De-Echo-Aggressive.pth"
MODEL_DEECHO_STEREO = "dereverb-echo_mel_band_roformer_sdr_13.4843_v2.ckpt"

DRUM_SLOTS = ["kick", "snare", "toms", "hh", "ride", "crash"]


def to_mono(a: np.ndarray) -> np.ndarray:
    return a.mean(axis=1).astype(np.float32) if a.ndim == 2 else a.astype(np.float32)


def rms_db(a: np.ndarray) -> float:
    return round(float(20.0 * np.log10(np.sqrt(np.mean(a.astype(np.float64) ** 2)) + 1e-12)), 2)


def peak_db(a: np.ndarray) -> float:
    return round(float(20.0 * np.log10(np.max(np.abs(a)) + 1e-12)), 2)


def active_rms_db(a: np.ndarray, sr: int = 44100, hop_s: float = 0.05) -> float:
    m = to_mono(a)
    hop = max(1, int(hop_s * sr))
    n = len(m) // hop
    if n == 0:
        return rms_db(m)
    frames = m[: n * hop].reshape(n, hop)
    frm_rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    p99 = np.percentile(frm_rms, 99)
    mask = frm_rms > (p99 * 0.18)
    if not np.any(mask):
        return rms_db(m)
    return round(float(20.0 * np.log10(np.sqrt(np.mean(frm_rms[mask] ** 2)) + 1e-12)), 2)


def snr_db(ref: np.ndarray, est: np.ndarray) -> float:
    n = min(len(ref), len(est))
    r = ref[:n].astype(np.float64)
    e = est[:n].astype(np.float64)
    return round(float(10.0 * np.log10((np.mean(r ** 2) + 1e-12) / (np.mean((r - e) ** 2) + 1e-12))), 2)


def is_pure_mono(a: np.ndarray) -> tuple[bool, float, float]:
    if a.ndim == 1 or a.shape[1] == 1:
        return True, 1.0, -120.0
    L, R = a[:, 0].astype(np.float64), a[:, 1].astype(np.float64)
    mid = 0.5 * (L + R)
    side = 0.5 * (L - R)
    mid_rms = np.sqrt(np.mean(mid ** 2) + 1e-12)
    side_rms = np.sqrt(np.mean(side ** 2) + 1e-12)
    side_vs_mid = float(20.0 * np.log10(side_rms / mid_rms))
    corr = float(np.corrcoef(L, R)[0, 1]) if (np.std(L) > 1e-9 and np.std(R) > 1e-9) else 1.0
    return (side_vs_mid < -45.0 or corr > 0.999), round(corr, 5), round(side_vs_mid, 2)


def export_mp3_clip(wav_path: Path, mp3_path: Path, start_s: float, dur_s: float, normalize_preview: bool = False):
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [FFMPEG, "-y", "-ss", f"{start_s:.2f}", "-t", f"{dur_s:.2f}", "-i", str(wav_path)]
    if normalize_preview:
        cmd += ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11"]
    cmd += ["-b:a", "192k", str(mp3_path), "-loglevel", "error"]
    subprocess.run(cmd, check=True)


def export_full_song_mp3(wav_path: Path, mp3_path: Path, normalize_preview: bool = False):
    """Export 100% full-song (0.0 s -> end) review MP3 so quiet intros, verses, and outros have zero blindspots."""
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [FFMPEG, "-y", "-i", str(wav_path)]
    if normalize_preview:
        cmd += ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11"]
    cmd += ["-b:a", "192k", str(mp3_path), "-loglevel", "error"]
    subprocess.run(cmd, check=True)


def export_multi_regime_review_mp3(
    wav_path: Path,
    mp3_path: Path,
    mono: np.ndarray,
    sr: int,
    seg_s: float = 15.0,
) -> list[dict]:
    """
    Build a multi-regime stitched review MP3 spanning early, mid, and late contrasting active sections
    (plus a quiet-active passage when available) so Stage 1 ear review never misses quiet verses/intros/outros.
    """
    audio, file_sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    n = len(audio)
    dur_total = n / float(file_sr)
    if dur_total <= 45.0:
        export_full_song_mp3(wav_path, mp3_path)
        return [{"section": "full_song", "t0_s": 0.0, "t1_s": round(dur_total, 2), "rms_db": rms_db(mono)}]

    m_use = to_mono(audio)
    third = dur_total / 3.0
    w_s = min(seg_s, max(8.0, third * 0.6))
    win_samp = max(file_sr, int(round(w_s * file_sr)))
    step_samp = max(1, int(0.5 * file_sr))

    chosen: list[dict] = []
    for sec_lbl, t_lo, t_hi in (("early", 0.0, third), ("mid", third, 2.0 * third), ("late", 2.0 * third, dur_total)):
        s_lo = max(0, int(round(t_lo * file_sr)))
        s_hi = min(n, int(round(t_hi * file_sr)))
        if s_hi - s_lo < file_sr:
            continue
        cur_w = min(win_samp, s_hi - s_lo)
        starts = list(range(s_lo, max(s_lo + 1, s_hi - cur_w + 1), step_samp))
        if s_hi - cur_w > starts[-1]:
            starts.append(s_hi - cur_w)
        best_s, best_e = s_lo, -1.0
        for s0 in starts:
            e = float(np.mean(m_use[s0 : s0 + cur_w].astype(np.float64) ** 2))
            if e > best_e:
                best_e, best_s = e, s0
        r_db = float(10.0 * np.log10(best_e + 1e-12))
        if r_db > -56.0:
            chosen.append({
                "section": sec_lbl,
                "s0": best_s,
                "s1": best_s + cur_w,
                "t0_s": round(best_s / float(file_sr), 2),
                "t1_s": round((best_s + cur_w) / float(file_sr), 2),
                "rms_db": round(r_db, 2),
            })

    if not chosen:
        t_loud = find_loudest_window(m_use, file_sr, min(seg_s, dur_total))
        s0 = max(0, int(round(t_loud * file_sr)))
        s1 = min(n, s0 + min(win_samp, n - s0))
        chosen.append({
            "section": "loudest",
            "s0": s0,
            "s1": s1,
            "t0_s": round(s0 / float(file_sr), 2),
            "t1_s": round(s1 / float(file_sr), 2),
            "rms_db": rms_db(m_use[s0:s1]),
        })

    chosen.sort(key=lambda c: c["s0"])
    gap = np.zeros((int(0.45 * file_sr), 2), dtype=np.float32)
    chunks: list[np.ndarray] = []
    fade_n = int(0.015 * file_sr)
    for idx, c in enumerate(chosen):
        seg = audio[c["s0"] : c["s1"]].copy()
        fn = min(fade_n, len(seg) // 6)
        if fn > 2:
            seg[:fn] *= np.linspace(0.0, 1.0, fn, dtype=np.float32)[:, None]
            seg[-fn:] *= np.linspace(1.0, 0.0, fn, dtype=np.float32)[:, None]
        if idx > 0:
            chunks.append(gap)
        chunks.append(seg)

    stitched = np.concatenate(chunks, axis=0)
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = mp3_path.with_suffix(".tmp.wav")
    sf.write(str(tmp_wav), stitched, file_sr)
    subprocess.run([FFMPEG, "-y", "-i", str(tmp_wav), "-b:a", "192k", str(mp3_path), "-loglevel", "error"], check=True)
    tmp_wav.unlink(missing_ok=True)
    return [{k: c[k] for k in ("section", "t0_s", "t1_s", "rms_db")} for c in chosen]


def peak_norm_deecho(sep: Separator, src_wav: Path, dry_dst: Path, fx_dst: Path, tmp_dir: Path) -> dict:
    """Peak-normalize before VR-Arch UVR-De-Echo-Aggressive, then restore exact original gain."""
    orig, sr = sf.read(str(src_wav), dtype="float32", always_2d=True)
    pk = float(np.max(np.abs(orig)))
    if pk < 1e-5:
        sf.write(str(dry_dst), orig, sr)
        sf.write(str(fx_dst), np.zeros_like(orig), sr)
        return {"skipped_silent": True}

    gain = 0.89 / pk
    norm_in = tmp_dir / f"_norm_{src_wav.name}"
    sf.write(str(norm_in), orig * gain, sr)

    outs = sep.separate(str(norm_in))
    dry_norm_path = None
    echo_norm_path = None
    for f in outs:
        fp = Path(f) if Path(f).is_absolute() else tmp_dir / f
        low = fp.name.lower()
        if "(no echo)" in low or "no_echo" in low or "(dry)" in low:
            dry_norm_path = fp
        else:
            echo_norm_path = fp

    if dry_norm_path is None:
        raise RuntimeError(f"Could not locate dry output in {outs}")

    dry_a, _ = sf.read(str(dry_norm_path), dtype="float32", always_2d=True)
    n = min(len(orig), len(dry_a))
    dry_restored = dry_a[:n] / gain
    # Exact energy-conserving FX residual: wet = dry + fx
    fx_restored = orig[:n] - dry_restored

    sf.write(str(dry_dst), dry_restored, sr)
    sf.write(str(fx_dst), fx_restored, sr)

    norm_in.unlink(missing_ok=True)
    if dry_norm_path:
        dry_norm_path.unlink(missing_ok=True)
    if echo_norm_path:
        echo_norm_path.unlink(missing_ok=True)

    return {
        "orig_rms_db": rms_db(orig),
        "dry_rms_db": rms_db(dry_restored),
        "fx_rms_db": rms_db(fx_restored),
        "fx_vs_dry_db": round(rms_db(fx_restored) - rms_db(dry_restored), 2),
        "conservation_snr_db": snr_db(orig[:n], dry_restored + fx_restored),
    }


def analyze_drum_bucket_and_clusters(
    name: str,
    mono: np.ndarray,
    other_envelopes: dict[str, np.ndarray],
    sr: int = 44100,
    hop_len: int = 256,
) -> dict:
    """Audit whether a drum bucket is active or bleed-only, AND cluster its hit fingerprints."""
    dur_s = len(mono) / sr
    r_full = rms_db(mono)
    r_act = active_rms_db(mono, sr)
    pk = peak_db(mono)

    # Compute RMS envelope on hop_len grid for fast bleed cross-check
    env = librosa.feature.rms(y=mono, frame_length=1024, hop_length=hop_len)[0]
    onset_env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=hop_len)

    # Detect candidate hits
    wait_frames = max(3, int(0.055 * sr / hop_len))  # 55 ms min spacing
    delta = 0.08 if name in ("hh", "ride") else 0.12
    cand_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=hop_len,
        wait=wait_frames,
        pre_max=3,
        post_max=3,
        pre_avg=6,
        post_avg=6,
        delta=delta,
        backtrack=False,
    )

    # Filter out silent noise & pure bleed hits (where another drum slot is >15 dB louder at exact frame)
    min_hit_db = -30.0 if name not in ("hh", "ride", "residual") else -34.0
    valid_hits = []
    bleed_rejected = 0
    for fr in cand_frames:
        s0 = max(0, fr * hop_len - int(0.005 * sr))
        s1 = min(len(mono), s0 + int(0.050 * sr))
        seg = mono[s0:s1]
        if len(seg) < 128:
            continue
        hit_pk_db = float(20.0 * np.log10(np.max(np.abs(seg)) + 1e-12))
        if hit_pk_db < min_hit_db:
            continue
        my_env = float(np.max(env[max(0, fr - 1) : min(len(env), fr + 3)]))
        # Cross-check against other buckets at same frame
        max_other = 0.0
        for oname, oenv in other_envelopes.items():
            if oname == name:
                continue
            ov = float(np.max(oenv[max(0, fr - 1) : min(len(oenv), fr + 3)]))
            if ov > max_other:
                max_other = ov
        # If another bucket is >16 dB louder AND this hit isn't a crisp hi-hat/cymbal transient, likely bleed
        if max_other > 0 and (20.0 * np.log10((my_env + 1e-12) / (max_other + 1e-12))) < -18.0 and hit_pk_db < -18.0:
            bleed_rejected += 1
            continue
        valid_hits.append((int(fr * hop_len), hit_pk_db))

    # Decide active vs pruned_bleed
    is_active = (len(valid_hits) >= 6 and pk > -28.0 and r_act > -42.0)
    if name == "crash" and len(valid_hits) >= 2 and pk > -20.0:
        is_active = True  # Crashes can occur only on section hits!
    if name == "toms" and len(valid_hits) >= 4 and pk > -22.0:
        is_active = True  # Tom fills can be sparse!
    if name == "residual":
        is_active = (len(valid_hits) >= 12 and r_act > -36.0)

    result = {
        "name": name,
        "status": "active" if is_active else "pruned_bleed",
        "rms_db": r_full,
        "active_rms_db": r_act,
        "peak_db": pk,
        "valid_hits": len(valid_hits),
        "bleed_rejected": bleed_rejected,
        "sub_clusters": None,
    }

    if not is_active or len(valid_hits) < 12:
        # Still record top peak timestamps for quick listening if any exist
        if valid_hits:
            top_hits = sorted(valid_hits, key=lambda x: x[1], reverse=True)[:8]
            result["sample_hit_times_s"] = [round(s / sr, 2) for s, _ in top_hits]
        return result

    # Extract spectral/temporal/pitch fingerprint per hit (cap at 400 strongest hits for speed)
    hits_for_cluster = sorted(valid_hits, key=lambda x: x[1], reverse=True)[:400]
    hits_for_cluster.sort(key=lambda x: x[0])

    feats = []
    meta_rows = []
    n_fft = 2048
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    b_low = (freqs >= 40) & (freqs < 250)
    b_mid = (freqs >= 250) & (freqs < 2000)
    b_hi = (freqs >= 2000) & (freqs < 12000)

    for samp, h_pk in hits_for_cluster:
        w_atk = mono[samp : min(len(mono), samp + int(0.050 * sr))]
        w_dec = mono[min(len(mono), samp + int(0.060 * sr)) : min(len(mono), samp + int(0.220 * sr))]
        if len(w_atk) < 512:
            continue
        atk_rms = float(np.sqrt(np.mean(w_atk ** 2) + 1e-12))
        dec_rms = float(np.sqrt(np.mean(w_dec ** 2) + 1e-12)) if len(w_dec) > 256 else 1e-6
        decay_ratio = dec_rms / (atk_rms + 1e-12)

        # Spectrum of first 50ms
        pad = np.zeros(n_fft, dtype=np.float32)
        L = min(len(w_atk), n_fft)
        pad[:L] = w_atk[:L] * np.hanning(L)
        mag = np.abs(np.fft.rfft(pad)) + 1e-12
        pwr = mag ** 2
        tot_p = float(np.sum(pwr)) + 1e-12

        centroid = float(np.sum(freqs * pwr) / tot_p)
        flatness = float(np.exp(np.mean(np.log(mag))) / (np.mean(mag) + 1e-12))
        r_low = float(np.sum(pwr[b_low]) / tot_p)
        r_mid = float(np.sum(pwr[b_mid]) / tot_p)
        r_hi = float(np.sum(pwr[b_hi]) / tot_p)

        # Pitch estimate (especially informative for toms/congas/kicks)
        f0_hz = 0.0
        if name in ("toms", "kick", "snare", "residual"):
            w_p = mono[samp : min(len(mono), samp + int(0.120 * sr))]
            if len(w_p) >= 1024:
                f0s = librosa.yin(w_p, fmin=45, fmax=450, sr=sr, frame_length=1024)
                f0_med = float(np.median(f0s))
                if 45 < f0_med < 440:
                    f0_hz = f0_med

        feats.append([
            np.log1p(centroid),
            np.log(decay_ratio + 1e-3),
            flatness,
            r_low,
            r_mid,
            r_hi,
            np.log1p(f0_hz) if name in ("toms", "kick") else 0.0,
        ])
        meta_rows.append({
            "t_s": round(samp / sr, 3),
            "pk_db": round(h_pk, 1),
            "centroid_hz": round(centroid, 0),
            "decay_ratio": round(decay_ratio, 3),
            "flatness": round(flatness, 3),
            "low_r": round(r_low, 3),
            "mid_r": round(r_mid, 3),
            "hi_r": round(r_hi, 3),
            "f0_hz": round(f0_hz, 1),
        })

    if len(feats) < 12:
        return result

    X = np.array(feats, dtype=np.float64)
    # Drop zero-variance columns
    keep_cols = np.std(X, axis=0) > 1e-6
    X_std = StandardScaler().fit_transform(X[:, keep_cols])

    best_k = 1
    best_sil = -1.0
    best_labels = np.zeros(len(X), dtype=int)
    k_scores = {}

    for k in (2, 3, 4):
        if len(X) < k * 5:
            continue
        km = KMeans(n_clusters=k, n_init=15, random_state=42)
        labels = km.fit_predict(X_std)
        counts = np.bincount(labels)
        if np.min(counts) < max(4, int(0.05 * len(X))):
            continue
        sil = float(silhouette_score(X_std, labels))
        k_scores[f"k={k}"] = round(sil, 3)
        if sil > best_sil:
            best_sil = sil
            best_k = k
            best_labels = labels

    # Only declare multi-instrument sub-clusters if silhouette >= 0.34
    multi_detected = (best_k >= 2 and best_sil >= 0.34)
    clusters_summary = []
    if multi_detected:
        for cid in range(best_k):
            idxs = np.where(best_labels == cid)[0]
            rows = [meta_rows[i] for i in idxs]
            med_c = float(np.median([r["centroid_hz"] for r in rows]))
            med_d = float(np.median([r["decay_ratio"] for r in rows]))
            med_f = float(np.median([r["flatness"] for r in rows]))
            med_f0 = float(np.median([r["f0_hz"] for r in rows if r["f0_hz"] > 0])) if any(r["f0_hz"] > 0 for r in rows) else 0.0
            top_t = [r["t_s"] for r in sorted(rows, key=lambda r: r["pk_db"], reverse=True)[:5]]
            clusters_summary.append({
                "cluster_id": cid,
                "count": int(len(idxs)),
                "pct": round(100.0 * len(idxs) / len(X), 1),
                "median_centroid_hz": round(med_c, 0),
                "median_decay_ratio": round(med_d, 3),
                "median_flatness": round(med_f, 3),
                "median_f0_hz": round(med_f0, 1),
                "sample_times_s": top_t,
            })

    result["sub_clusters"] = {
        "hits_analyzed": len(X),
        "k_silhouettes": k_scores,
        "best_k": best_k if multi_detected else 1,
        "best_silhouette": round(best_sil, 3) if best_sil > -1 else None,
        "multi_timbre_detected": multi_detected,
        "clusters": clusters_summary,
    }
    return result


def find_loudest_window(mono: np.ndarray, sr: int, win_s: float = 18.0) -> float:
    hop = sr
    win = int(win_s * sr)
    if len(mono) <= win:
        return 0.0
    best_t, best_e = 0.0, -1.0
    for s in range(0, len(mono) - win, hop):
        e = float(np.mean(mono[s : s + win] ** 2))
        if e > best_e:
            best_e = e
            best_t = s / sr
    return best_t


def run_adaptive_stage1(track_name: str):
    base = OUTPUT_DIR / track_name
    stems_dir = base / "stems"
    deep_dir = base / "deep_split"
    drums_out = deep_dir / "drums_adaptive"
    vox_out = deep_dir / "vocals_split"
    prev_dir = deep_dir / "previews_stage1"
    tmp_dir = deep_dir / "_tmp_stage1"
    for d in (deep_dir, drums_out, vox_out, prev_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)

    report = {"track": track_name, "drums_adaptive": {}, "vocals_split": {}, "base_stems_timeline": {}}

    # ---- [1/4] Run DrumSep 6-bucket prior + Exact Residual ----
    t0 = time.time()
    print(f"=== [1/4] Running Neural DrumSep Prior ({MODEL_DRUMSEP}) on drums.wav ===")
    drums_orig, sr = sf.read(str(stems_dir / "drums.wav"), dtype="float32", always_2d=True)
    sep_d = Separator(**get_separator_kwargs(tmp_dir, MODELS_DIR))
    sep_d.load_model(model_filename=MODEL_DRUMSEP)
    outs = sep_d.separate(str(stems_dir / "drums.wav"))

    slot_arrays: dict[str, np.ndarray] = {}
    for f in outs:
        fp = Path(f) if Path(f).is_absolute() else tmp_dir / f
        low = fp.name.lower()
        tag = next((p for p in DRUM_SLOTS if f"({p})" in low), fp.stem)
        dst = drums_out / f"{tag}.wav"
        shutil.move(str(fp), str(dst))
        a, _ = sf.read(str(dst), dtype="float32", always_2d=True)
        slot_arrays[tag] = a
        print(f"  [prior/{tag:6s}] rms={rms_db(a):+6.2f} dB, active={active_rms_db(a, sr):+6.2f} dB, peak={peak_db(a):+6.2f} dB")

    # Compute exact residual = drums - sum(6 slots)
    min_n = min([len(drums_orig)] + [len(a) for a in slot_arrays.values()])
    sum6 = sum(a[:min_n].astype(np.float64) for a in slot_arrays.values())
    residual = (drums_orig[:min_n].astype(np.float64) - sum6).astype(np.float32)
    res_path = drums_out / "drums_residual.wav"
    sf.write(str(res_path), residual, sr)
    drum_snr = snr_db(drums_orig[:min_n], sum6)
    print(f"  [prior/sum6  ] Conservation SNR vs drums.wav = {drum_snr:.2f} dB")
    print(f"  [prior/resid ] rms={rms_db(residual):+6.2f} dB, active={active_rms_db(residual, sr):+6.2f} dB, peak={peak_db(residual):+6.2f} dB")
    print(f"  DrumSep done in {time.time() - t0:.1f}s")

    # ---- [2/4] Adaptive Drum Pruning (<6) & Hit-Fingerprint Sub-Clustering (>6) ----
    print("\n=== [2/4] Adaptive Drum Audit: Pruning Dead Slots + Hit-Fingerprint Sub-Clustering ===")
    all_drum_monos = {k: to_mono(v[:min_n]) for k, v in slot_arrays.items()}
    all_drum_monos["residual"] = to_mono(residual)
    all_envs = {
        k: librosa.feature.rms(y=m, frame_length=1024, hop_length=256)[0]
        for k, m in all_drum_monos.items()
    }

    active_buckets = []
    pruned_buckets = []
    subcluster_candidates = []
    for k in DRUM_SLOTS + ["residual"]:
        if k not in all_drum_monos:
            continue
        info = analyze_drum_bucket_and_clusters(k, all_drum_monos[k], all_envs, sr=sr)
        report["drums_adaptive"][k] = info
        sc = info.get("sub_clusters") or {}
        if info["status"] == "active":
            active_buckets.append(k)
            tag_sc = f"MULTI-TIMBRE (k={sc['best_k']}, sil={sc['best_silhouette']})" if sc.get("multi_timbre_detected") else "single-timbre"
            if sc.get("multi_timbre_detected"):
                subcluster_candidates.append(k)
            print(f"  [KEEP  {k:8s}] hits={info['valid_hits']:4d} (bleed_rej={info['bleed_rejected']:3d}), active={info['active_rms_db']:+6.2f} dB | {tag_sc}")
            if sc.get("multi_timbre_detected"):
                for cl in sc["clusters"]:
                    print(
                        f"      cluster {cl['cluster_id']}: n={cl['count']:3d} ({cl['pct']:4.1f}%) | "
                        f"cent={cl['median_centroid_hz']:5.0f}Hz decay={cl['median_decay_ratio']:.3f} "
                        f"flat={cl['median_flatness']:.3f} f0={cl['median_f0_hz']:5.1f}Hz | ex={cl['sample_times_s'][:3]}"
                    )
        else:
            pruned_buckets.append(k)
            print(f"  [PRUNE {k:8s}] hits={info['valid_hits']:4d} (bleed_rej={info['bleed_rejected']:3d}), active={info['active_rms_db']:+6.2f} dB, peak={info['peak_db']:+6.2f} dB")

    report["drums_adaptive_summary"] = {
        "conservation_snr_db": drum_snr,
        "active_buckets": active_buckets,
        "pruned_buckets": pruned_buckets,
        "multi_timbre_split_candidates": subcluster_candidates,
        "residual_active": "residual" in active_buckets,
    }

    # Release DrumSep VRAM cleanly before loading Karaoke RoFormer
    del sep_d
    empty_cache()

    # ---- [3/4] Karaoke Lead vs Backing Vocal Split ----
    t1 = time.time()
    print(f"\n=== [3/4] Splitting Lead vs Backing Vocals ({MODEL_KARAOKE}) ===")
    vox_orig, sr_v = sf.read(str(stems_dir / "vocals.wav"), dtype="float32", always_2d=True)
    sep_k = Separator(**get_separator_kwargs(tmp_dir, MODELS_DIR))
    sep_k.load_model(model_filename=MODEL_KARAOKE)
    outs_k = sep_k.separate(str(stems_dir / "vocals.wav"))
    lead_wav = None
    back_wav = None
    for f in outs_k:
        fp = Path(f) if Path(f).is_absolute() else tmp_dir / f
        low = fp.name.lower()
        if "(vocals)" in low:
            dst = vox_out / "lead_vocal.wav"
            lead_wav = dst
            tag = "lead_vocal"
        else:
            dst = vox_out / "backing_harmonies.wav"
            back_wav = dst
            tag = "backing_harmonies"
        shutil.move(str(fp), str(dst))
        a, _ = sf.read(str(dst), dtype="float32", always_2d=True)
        report["vocals_split"][tag] = {
            "rms_db": rms_db(a),
            "active_rms_db": active_rms_db(a, sr_v),
            "peak_db": peak_db(a),
            "path": str(dst),
        }
        print(f"  [vox/{tag:18s}] rms={rms_db(a):+6.2f} dB, active={active_rms_db(a, sr_v):+6.2f} dB")

    if lead_wav and back_wav:
        la, _ = sf.read(str(lead_wav), dtype="float32", always_2d=True)
        ba, _ = sf.read(str(back_wav), dtype="float32", always_2d=True)
        n_v = min(len(vox_orig), len(la), len(ba))
        v_snr = snr_db(vox_orig[:n_v], la[:n_v] + ba[:n_v])
        report["vocals_split"]["conservation_snr_db"] = v_snr
        print(f"  [vox/sum] Conservation SNR vs vocals.wav = {v_snr:.2f} dB (done in {time.time() - t1:.1f}s)")
    del sep_k
    empty_cache()

    # ---- [4/4] Mono/Stereo-Aware Vocal Drying ----
    if lead_wav and lead_wav.exists():
        la, _ = sf.read(str(lead_wav), dtype="float32", always_2d=True)
        mono_flag, corr, s_vs_m = is_pure_mono(la)
        print(f"\n=== [4/4] Drying Vocals (pure_mono={mono_flag}, L-R corr={corr}, Side-Mid={s_vs_m} dB) ===")
        t2 = time.time()
        if mono_flag:
            print(f"  -> Pure mono detected: using peak-normalized {MODEL_DEECHO_MONO} (skipping stereo-only RoFormer no-op)")
            sep_v = Separator(**get_separator_kwargs(tmp_dir, MODELS_DIR))
            sep_v.load_model(model_filename=MODEL_DEECHO_MONO)
            lv_stats = peak_norm_deecho(
                sep_v, lead_wav, vox_out / "lead_vocal_dry.wav", vox_out / "lead_vocal_fx_only.wav", tmp_dir
            )
            report["vocals_split"]["lead_vocal_drying"] = lv_stats
            print(f"  [lead_vocal dry] {lv_stats}")
            if back_wav and back_wav.exists() and report["vocals_split"]["backing_harmonies"]["active_rms_db"] > -45.0:
                bh_stats = peak_norm_deecho(
                    sep_v, back_wav, vox_out / "backing_harmonies_dry.wav", vox_out / "backing_harmonies_fx_only.wav", tmp_dir
                )
                report["vocals_split"]["backing_harmonies_drying"] = bh_stats
                print(f"  [backing_harmonies dry] {bh_stats}")
            del sep_v
            empty_cache()
        else:
            print(f"  -> True stereo detected: using {MODEL_DEECHO_STEREO}")
            sep_v = Separator(**get_separator_kwargs(tmp_dir, MODELS_DIR))
            sep_v.load_model(model_filename=MODEL_DEECHO_STEREO)
            spans_v = find_active_audio_spans(la, sr=sr, thresh_db=-62.0, pad_s=2.5, merge_gap_s=4.0, min_span_s=4.0, max_active_frac=0.72)
            if not spans_v:
                outs_v = sep_v.separate(str(lead_wav))
                for f in outs_v:
                    fp = Path(f) if Path(f).is_absolute() else tmp_dir / f
                    dst = vox_out / ("lead_vocal_dry.wav" if "(dry)" in fp.name.lower() else "lead_vocal_fx_only.wav")
                    shutil.move(str(fp), str(dst))
            else:
                dry_full = np.zeros_like(la, dtype=np.float32)
                fade_n = min(int(round(0.05 * sr)), 2205)
                for si, (s0, s1) in enumerate(spans_v):
                    seg_in = tmp_dir / f"_lead_vox_sp{si}.wav"
                    sf.write(str(seg_in), la[s0:s1].astype(np.float32), sr, subtype="PCM_16")
                    outs_v = sep_v.separate(str(seg_in))
                    dry_f = None
                    for f in outs_v:
                        fp = Path(f) if Path(f).is_absolute() else tmp_dir / f
                        if "(dry)" in fp.name.lower() or "(no reverb)" in fp.name.lower() or "(no echo)" in fp.name.lower():
                            dry_f = fp
                    if dry_f is None:
                        dry_f = Path(outs_v[0]) if Path(outs_v[0]).is_absolute() else tmp_dir / outs_v[0]
                    seg_dry, _ = sf.read(str(dry_f), dtype="float32", always_2d=True)
                    if seg_dry.shape[1] == 1:
                        seg_dry = np.repeat(seg_dry, 2, axis=1)
                    seg_dry = seg_dry[: (s1 - s0)]
                    if len(seg_dry) < (s1 - s0):
                        seg_dry = np.pad(seg_dry, ((0, (s1 - s0) - len(seg_dry)), (0, 0)))
                    if s0 > 0 and len(seg_dry) > 2 * fade_n:
                        w_in = (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fade_n)))).astype(np.float32)[:, None]
                        seg_dry[:fade_n] *= w_in
                    if s1 < len(la) and len(seg_dry) > 2 * fade_n:
                        w_out = (0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fade_n)))).astype(np.float32)[:, None]
                        seg_dry[-fade_n:] *= w_out
                    dry_full[s0:s1] = seg_dry.astype(np.float32)
                    for f in outs_v:
                        fp = Path(f) if Path(f).is_absolute() else tmp_dir / f
                        fp.unlink(missing_ok=True)
                    seg_in.unlink(missing_ok=True)
                fx_full = (la - dry_full).astype(np.float32)
                sf.write(str(vox_out / "lead_vocal_dry.wav"), dry_full, sr, subtype="PCM_16")
                sf.write(str(vox_out / "lead_vocal_fx_only.wav"), fx_full, sr, subtype="PCM_16")
            del sep_v
            empty_cache()
        print(f"  Vocal drying done in {time.time() - t2:.1f}s")

    # ---- Base Stem Section Energy Timeline (auto-adapted to any song length!) ----
    print("\n=== Base 6-Stem Section Energy Scan (dBFS RMS across 8 equal song segments) ===")
    dur_total = len(drums_orig) / sr
    n_bins = 8
    bin_s = dur_total / n_bins
    sections = [(f"S{i+1}_{int(i*bin_s)}s", i * bin_s, min(dur_total, (i + 1) * bin_s)) for i in range(n_bins)]
    for sname in ["drums", "bass", "guitar", "piano", "other", "vocals"]:
        sp = stems_dir / f"{sname}.wav"
        if not sp.exists():
            continue
        a, sr_s = sf.read(str(sp), dtype="float32", always_2d=True)
        m = to_mono(a)
        row = {"full_rms": rms_db(m), "active_rms": active_rms_db(m, sr_s)}
        sec_str = []
        for tag, t0s, t1s in sections:
            seg = m[int(t0s * sr_s) : min(len(m), int(t1s * sr_s))]
            v = rms_db(seg) if len(seg) > 0 else -120.0
            row[tag] = v
            sec_str.append(f"{tag[:7]}={v:5.1f}")
        report["base_stems_timeline"][sname] = row
        print(f"  {sname:7s} (act={row['active_rms']:5.1f}): " + "  ".join(sec_str))

    # ---- Export Ear-Verification Previews (Full-Song <= 360s, or Multi-Regime Stitched > 360s — zero blindspots!) ----
    use_full_song_previews = dur_total <= 360.0
    prev_mode = "full_song" if use_full_song_previews else "multi_regime"
    print(f"\n=== Exporting MP3 Ear-Audit Previews (mode={prev_mode}, dur={dur_total:.1f}s) ===")
    preview_jobs: list[tuple[Path, str, np.ndarray | None]] = []
    suffix = "full" if use_full_song_previews else "multiregime"

    for sname in ["guitar", "piano", "other", "bass"]:
        sp = stems_dir / f"{sname}.wav"
        if not sp.exists():
            continue
        m = to_mono(sf.read(str(sp), dtype="float32", always_2d=True)[0])
        if active_rms_db(m, sr) < -65.0:
            continue
        preview_jobs.append((sp, f"{sname}_{suffix}.mp3", m))
    for vpath, vtag in [(vox_out / "lead_vocal_dry.wav", "lead_vocal_dry"), (vox_out / "backing_harmonies.wav", "backing_harmonies")]:
        if vpath.exists():
            m = to_mono(sf.read(str(vpath), dtype="float32", always_2d=True)[0])
            preview_jobs.append((vpath, f"{vtag}_{suffix}.mp3", m))
    if (drums_out / "drums_residual.wav").exists():
        preview_jobs.append((drums_out / "drums_residual.wav", f"drums_residual_{suffix}.mp3", all_drum_monos.get("residual")))
    for b in active_buckets:
        if b == "residual":
            continue
        bp = drums_out / f"{b}.wav"
        if bp.exists():
            preview_jobs.append((bp, f"drum_{b}_{suffix}.mp3", all_drum_monos.get(b)))

    from concurrent.futures import ThreadPoolExecutor

    def _run_preview(job: tuple[Path, str, np.ndarray | None]) -> dict | None:
        src_w, out_name, mono_arr = job
        if not src_w.exists():
            return None
        dst_mp3 = prev_dir / out_name
        if use_full_song_previews:
            export_full_song_mp3(src_w, dst_mp3)
            return {
                "file": out_name,
                "mode": "full_song",
                "sections": [{"section": "full_song", "t0_s": 0.0, "t1_s": round(dur_total, 2)}],
            }
        m_use = mono_arr if mono_arr is not None else to_mono(sf.read(str(src_w), dtype="float32", always_2d=True)[0])
        secs = export_multi_regime_review_mp3(src_w, dst_mp3, m_use, sr, seg_s=15.0)
        return {"file": out_name, "mode": "multi_regime", "sections": secs}

    with ThreadPoolExecutor(max_workers=8) as _ex_prev:
        prev_results = [r for r in _ex_prev.map(_run_preview, preview_jobs) if r is not None]
    report["review_previews"] = {
        "mode": prev_mode,
        "duration_s": round(dur_total, 2),
        "files": prev_results,
    }

    shutil.rmtree(tmp_dir, ignore_errors=True)
    rep_path = deep_dir / "stage1_adaptive_report.json"
    rep_path.write_text(json.dumps(report, indent=2))
    print(f"\n=== STAGE 1 ADAPTIVE COMPLETE -> {rep_path} ===")


if __name__ == "__main__":
    run_adaptive_stage1(sys.argv[1] if len(sys.argv) > 1 else "venom_symphony")
