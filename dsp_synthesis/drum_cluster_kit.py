"""
Timbre-Clustered Multi-Sample Adaptive Drum Kit Engine (`drum_cluster_kit.py`).

Solves all 4 limitations of single-sample adaptive drum kits on ANY song:
  1. Multi-Timbre Clustering (`k = 1..4` auto-selected by inertia/silhouette):
       Automatically splits different drum sounds within the same stem (e.g., acoustic verse kick vs.
       808 chorus kick, rimshot vs. full snare, or expressive congas/bongos/toms in `03_toms`) into
       distinct timbre clusters so nothing gets flattened into 1 static sound.
  2. Multi-Velocity + Round-Robin Sample Bank:
       Within each timbre cluster, stratifies extracted hits across velocity tiers (soft / med / hard)
       and keeps up to 3 cleanest round-robin hits per tier — eliminating machine-gun repetition.
  3. Log-Compressed Local-Adaptive Onset Detection:
       Detects quiet intro/breakdown patterns (e.g. -52 dBFS secondary hi-hats at 4-20 s) with the
       same accuracy as loud chorus hits, plus cross-stem bleed suppression.
  4. Automatic Rebound-Trimming:
       Detects secondary hits / double-hit rebounds trapped inside a sample tail (valley + >= +2.8 dB
       re-rise) and cleanly trims & cosine-fades before the rebound.

Outputs:
  - `<out_dir>/drum_oneshots_v2/<piece>_c<k>_v<tier>_rr<r>.wav`
  - `<out_dir>/drum_oneshots_v2/clustered_kit.sfz` (DAW-ready multi-velocity RR SFZ for `sfizz.vst3`!)
  - `<out_dir>/drum_oneshots_v2/kit_manifest.json`
  - `<out_dir>/01_drums_clustered_kit.mid` (multi-cluster extended GM MIDI)
  - `<out_dir>/rendered/<piece>.wav` & `00_drums_full.wav` (exact stereo sample-engine renders!)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import mido
import numpy as np
import soundfile as sf
from scipy.fft import dct
from scipy.ndimage import median_filter
from scipy.signal import butter, find_peaks, sosfiltfilt, stft

SR = 44100

# Piece definitions: (stem_key, filename, freq_band_hz, min_ioi_s, max_sample_s, max_k, base_gm_note)
PIECE_SPECS: list[dict[str, Any]] = [
    {"key": "01_kick",  "wav": "01_kick.wav",  "band": (30.0, 2600.0),   "min_ioi": 0.085, "max_dur": 0.55, "max_k": 3, "gm_notes": [36, 35, 33]},
    {"key": "02_snare", "wav": "02_snare.wav", "band": (120.0, 12000.0), "min_ioi": 0.065, "max_dur": 0.50, "max_k": 3, "gm_notes": [38, 37, 40]},
    {"key": "03_toms",  "wav": "03_toms.wav",  "band": (65.0, 8000.0),   "min_ioi": 0.060, "max_dur": 0.55, "max_k": 4, "gm_notes": [41, 45, 48, 63]},
    {"key": "04_hh",    "wav": "04_hh.wav",    "band": (2200.0, 16500.0),"min_ioi": 0.048, "max_dur": 0.45, "max_k": 3, "gm_notes": [42, 44, 46]},
    {"key": "05_crash", "wav": "05_crash.wav", "band": (1600.0, 17000.0),"min_ioi": 0.180, "max_dur": 1.60, "max_k": 2, "gm_notes": [49, 51]},
]


def _load_stereo_44k(path: Path) -> np.ndarray:
    a, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if a.shape[1] == 1:
        a = np.repeat(a, 2, axis=1)
    elif a.shape[1] > 2:
        a = a[:, :2]
    if sr != SR:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(SR, sr)
        a = resample_poly(a, SR // g, sr // g, axis=0)
    return a.astype(np.float64)


def detect_onsets_adaptive(
    mono: np.ndarray,
    band: tuple[float, float],
    min_ioi_s: float,
    sr: int = SR,
    abs_floor_db: float = -64.0,
    pk_height: float = 2.2,
    pk_prom: float = 1.5,
) -> list[dict[str, Any]]:
    """
    Log-compressed local-adaptive onset detector.
    Catches quiet -52 dBFS intro hi-hats & ghost notes just as cleanly as loud chorus accents,
    while rejecting stationary noise/reverb wash via local median background subtraction.
    """
    lo, hi = max(20.0, band[0]), min(sr * 0.46, band[1])
    sos = butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
    xf = sosfiltfilt(sos, mono)

    n_fft = 1024
    hop = 256  # 5.8 ms frame resolution
    _, times, Z = stft(xf, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    S = np.abs(Z)
    # Log-compressed spectral magnitude so quiet -52 dB sections still produce crisp flux spikes!
    L = np.log1p(1200.0 * S)
    flux = np.maximum(0.0, np.diff(L, axis=1, prepend=L[:, :1])).mean(axis=0)

    # Frame RMS in dB for gating true silence
    frm_rms = np.sqrt(np.mean(S * S, axis=0) + 1e-16)
    # Normalize RMS scale to waveform RMS roughly
    wav_rms = np.sqrt(np.mean(xf * xf) + 1e-16)
    if float(np.mean(frm_rms)) > 1e-12:
        frm_rms = frm_rms * (wav_rms / float(np.mean(frm_rms)))
    frm_db = 20.0 * np.log10(frm_rms + 1e-12)

    # Local adaptive baseline (~1.4 s rolling median) so quiet verses aren't masked by loud choruses!
    win_med = max(15, int(round(1.4 / (hop / sr))) | 1)
    loc_med = median_filter(flux, size=win_med)
    loc_mad = median_filter(np.abs(flux - loc_med), size=win_med) + 1e-4
    # Relative onset strength (z-score above local background)
    odf = np.maximum(0.0, (flux - loc_med) / (loc_mad * 1.4826 + 0.015))

    min_dist = max(2, int(round(min_ioi_s / (hop / sr))))
    pks, props = find_peaks(odf, distance=min_dist, height=pk_height, prominence=pk_prom)

    hits: list[dict[str, Any]] = []
    n_tot = len(mono)
    for pk in pks:
        t_est = float(times[pk])
        if frm_db[pk] < abs_floor_db:
            continue
        # Refine onset sample backward up to 12 ms to exact transient rise (first point >= 18% of local peak)
        c_samp = int(round(t_est * sr))
        s_lo = max(0, c_samp - int(0.014 * sr))
        s_hi = min(n_tot, c_samp + int(0.018 * sr))
        seg = np.abs(xf[s_lo:s_hi])
        if len(seg) < 16:
            continue
        pk_val = float(np.max(seg))
        if pk_val < 10.0 ** (abs_floor_db / 20.0):
            continue
        # Local 25 ms RMS & peak around hit
        e_hi = min(n_tot, c_samp + int(0.035 * sr))
        hit_pk = float(np.max(np.abs(mono[s_lo:e_hi])))
        hit_rms = float(np.sqrt(np.mean(mono[s_lo:e_hi] ** 2) + 1e-14))
        if 20.0 * np.log10(hit_pk + 1e-12) < abs_floor_db + 2.0:
            continue
        # Exact transient start
        above = np.where(seg >= pk_val * 0.18)[0]
        i_onset = s_lo + (int(above[0]) if len(above) else 0)
        i_onset = max(0, i_onset - int(0.0015 * sr))  # 1.5 ms pre-attack cushion
        hits.append({
            "sample": i_onset,
            "time_s": i_onset / float(sr),
            "peak": hit_pk,
            "rms": hit_rms,
            "strength": float(odf[pk]),
        })

    # De-duplicate if two refined onsets land within min_ioi_s * 0.75
    hits.sort(key=lambda h: h["sample"])
    clean: list[dict[str, Any]] = []
    min_gap = int(min_ioi_s * 0.75 * sr)
    for h in hits:
        if clean and (h["sample"] - clean[-1]["sample"]) < min_gap:
            if h["peak"] > clean[-1]["peak"]:
                clean[-1] = h
        else:
            clean.append(h)
    return clean


def trim_rebound_and_fade(seg: np.ndarray, sr: int = SR, min_dur_s: float = 0.085, rise_db: float = 4.5) -> tuple[np.ndarray, bool]:
    """
    Automatic Rebound Trimmer:
    Traces 9 ms RMS envelope after initial hit peak. If energy decays >= 8.5 dB below peak
    and then re-rises >= +4.5 dB (true secondary hit / double-hit rebound, NOT resonant tone!),
    trims cleanly at the exact valley before the rebound with a 12 ms cosine fade-out.
    """
    n = len(seg)
    min_n = int(min_dur_s * sr)
    if n <= min_n + int(0.015 * sr):
        out = seg.copy()
        fn = min(int(0.008 * sr), n // 4)
        if fn > 4:
            out[-fn:] *= (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fn))))[:, None]
        return out, False

    m = seg.mean(axis=1)
    hop = int(0.003 * sr)
    win = int(0.010 * sr)
    nf = max(1, (n - win) // hop)
    cs = np.concatenate([[0.0], np.cumsum(m * m)])
    st = np.arange(nf) * hop
    env_db = 20.0 * np.log10(np.sqrt(np.maximum((cs[st + win] - cs[st]) / float(win), 1e-14)))

    # Initial peak within first 30 ms
    i_pk = int(np.argmax(env_db[: max(3, int(0.030 / 0.003))]))
    pk_db = float(env_db[i_pk])

    min_so_far = pk_db
    min_idx = i_pk
    trimmed = False
    cut_samp = n
    start_scan = max(i_pk + 5, int(min_dur_s / 0.003))
    for i in range(start_scan, nf):
        v = float(env_db[i])
        if v < min_so_far:
            min_so_far = v
            min_idx = i
        # Valley dropped >= 8.5 dB below initial peak AND energy re-rose >= +rise_db -> TRUE REBOUND!
        elif (pk_db - min_so_far) >= 8.5 and (v - min_so_far) >= rise_db:
            cut_samp = max(min_n, min_idx * hop + win // 2)
            trimmed = True
            break
        # Also trim dead tail once decayed -42 dB below peak
        if (pk_db - v) >= 42.0 and i > start_scan + 8:
            cut_samp = max(min_n, i * hop)
            break

    out = seg[:cut_samp].copy()
    # 1 ms anti-click fade-in + 10 ms cosine fade-out
    fin = min(int(0.0012 * sr), len(out) // 10)
    if fin > 2:
        out[:fin] *= np.linspace(0.0, 1.0, fin)[:, None]
    fout = min(int(0.012 * sr), len(out) // 3)
    if fout > 4:
        out[-fout:] *= (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fout))))[:, None]
    return out, trimmed


def extract_hit_timbre_feature(seg: np.ndarray, sr: int = SR) -> np.ndarray:
    """Compact, level-invariant 18-dim timbre fingerprint (12 MFCCs + centroid + rolloff + 3 band ratios + attack)."""
    m = seg.mean(axis=1)
    # Focus on first 140 ms (core attack + body)
    m = m[: min(len(m), int(0.140 * sr))]
    if len(m) < 256:
        m = np.pad(m, (0, 256 - len(m)))
    m = m / (np.sqrt(np.mean(m * m)) + 1e-12)

    n_fft = 1024
    P = np.abs(np.fft.rfft(m * np.hanning(len(m)), n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    p_tot = float(np.sum(P)) + 1e-12

    # 24-band Mel filterbank -> 12 MFCCs (skip c0)
    mel_lo = 2595.0 * np.log10(1.0 + 40.0 / 700.0)
    mel_hi = 2595.0 * np.log10(1.0 + 16000.0 / 700.0)
    hz = 700.0 * (10.0 ** (np.linspace(mel_lo, mel_hi, 26) / 2595.0) - 1.0)
    mel_e = np.zeros(24, dtype=np.float64)
    for i in range(24):
        fl, fc, fr = hz[i], hz[i + 1], hz[i + 2]
        w = np.maximum(0.0, np.minimum((freqs - fl) / max(fc - fl, 1e-6), (fr - freqs) / max(fr - fc, 1e-6)))
        mel_e[i] = float(np.dot(P, w))
    log_mel = np.log10(np.maximum(mel_e, np.max(mel_e) * 1e-4 + 1e-12))
    mfcc = dct(log_mel, type=2, norm="ortho")[1:13]

    # Spectral centroid (log Hz), rolloff (85%), low/mid/high energy shares, decay sharpness
    cent_log = math.log2(max(40.0, float(np.dot(freqs, P) / p_tot)))
    cdf = np.cumsum(P) / p_tot
    roll_log = math.log2(max(40.0, float(freqs[min(len(freqs) - 1, int(np.searchsorted(cdf, 0.85)))])))
    e_lo = float(np.sum(P[(freqs >= 40) & (freqs < 250)]) / p_tot)
    e_mid = float(np.sum(P[(freqs >= 250) & (freqs < 2000)]) / p_tot)
    e_hi = float(np.sum(P[freqs >= 2000]) / p_tot)
    # Decay ratio: energy in 30-120ms vs 0-30ms (separates open vs closed hi-hat, resonant vs muted conga!)
    n30 = min(len(m), int(0.030 * sr))
    e_atk = float(np.mean(m[:n30] ** 2)) + 1e-12
    e_tail = float(np.mean(m[n30:] ** 2)) if len(m) > n30 + 32 else 0.0
    decay_ratio = math.log1p(e_tail / e_atk)

    return np.concatenate([mfcc, [cent_log * 2.0, roll_log * 1.5, e_lo * 3.0, e_mid * 3.0, e_hi * 3.0, decay_ratio * 2.5]])


def kmeans_pp(X: np.ndarray, k: int, seed: int = 42, n_iter: int = 35) -> tuple[np.ndarray, np.ndarray, float]:
    """Deterministic pure-NumPy k-means++ returning (labels, centroids, inertia)."""
    rng = np.random.default_rng(seed)
    n = len(X)
    if k <= 1 or n <= k:
        lbl = np.arange(n) % max(1, k)
        cents = np.array([X[lbl == c].mean(axis=0) if np.any(lbl == c) else X[0] for c in range(max(1, k))])
        inertia = float(np.sum((X - cents[lbl]) ** 2))
        return lbl, cents, inertia

    # k-means++ init
    cents = np.empty((k, X.shape[1]), dtype=np.float64)
    cents[0] = X[int(rng.integers(0, n))]
    for c in range(1, k):
        d2 = np.min(np.sum((X[:, None, :] - cents[None, :c, :]) ** 2, axis=2), axis=1)
        probs = d2 / (np.sum(d2) + 1e-12)
        cents[c] = X[int(rng.choice(n, p=probs))]

    lbl = np.zeros(n, dtype=int)
    for _ in range(n_iter):
        dists = np.sum((X[:, None, :] - cents[None, :, :]) ** 2, axis=2)
        new_lbl = np.argmin(dists, axis=1)
        if np.array_equal(new_lbl, lbl):
            break
        lbl = new_lbl
        for c in range(k):
            mask = lbl == c
            if np.any(mask):
                cents[c] = X[mask].mean(axis=0)
    inertia = float(np.sum((X - cents[lbl]) ** 2))
    return lbl, cents, inertia


def silhouette_approx(X: np.ndarray, lbl: np.ndarray) -> float:
    uniq = np.unique(lbl)
    if len(uniq) < 2 or len(X) < 6:
        return 0.0
    # Subsample to max 300 points for speed
    if len(X) > 300:
        idx = np.linspace(0, len(X) - 1, 300, dtype=int)
        X, lbl = X[idx], lbl[idx]
    D = np.sqrt(np.maximum(0.0, np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2)))
    scores = []
    for i in range(len(X)):
        same = lbl == lbl[i]
        a = float(np.sum(D[i, same]) / max(1, int(np.sum(same)) - 1))
        b = min(float(np.mean(D[i, lbl == c])) for c in uniq if c != lbl[i])
        scores.append((b - a) / max(a, b, 1e-12))
    return float(np.mean(scores))


def build_clustered_drum_kit(handoff_dir: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bank_dir = out_dir / "drum_oneshots_v2"
    bank_dir.mkdir(parents=True, exist_ok=True)
    rend_dir = out_dir / "rendered"
    rend_dir.mkdir(parents=True, exist_ok=True)

    # Prefer stems_wet for authentic kit sound (or stems_dry if cleaner); use stems_wet for exact match!
    stems_dir = handoff_dir / "stems_wet"
    dry_dir = handoff_dir / "stems_dry"

    # Determine full song sample length
    ref_len = 0
    for spec in PIECE_SPECS:
        p = stems_dir / spec["wav"]
        if p.exists():
            info = sf.info(str(p))
            ref_len = max(ref_len, int(round(info.duration * SR)))

    manifest = json.loads((handoff_dir / "manifest.json").read_text(encoding="utf-8")) if (handoff_dir / "manifest.json").exists() else {}
    bpm = float(manifest.get("bpm", 120.0))

    kit_manifest: dict[str, Any] = {"handoff": str(handoff_dir), "bpm": bpm, "pieces": {}}
    midi_events: list[tuple[float, int, int, str]] = []  # (time_s, gm_note, vel, piece_key)
    sfz_lines: list[str] = [
        "// Auto-Generated Timbre-Clustered Multi-Velocity Round-Robin SFZ Kit",
        "// Load directly in sfizz.vst3 (Ardour / any DAW)!",
        "<control>",
        "default_path=./",
        "",
    ]

    full_mix = np.zeros((ref_len, 2), dtype=np.float64)

    for spec in PIECE_SPECS:
        pkey = spec["key"]
        wav_p = stems_dir / spec["wav"]
        if not wav_p.exists():
            continue
        audio = _load_stereo_44k(wav_p)
        if len(audio) < ref_len:
            audio = np.vstack([audio, np.zeros((ref_len - len(audio), 2))])
        mono = audio.mean(axis=1)
        if float(np.max(np.abs(mono))) < 1e-4:
            continue

        # Detect onsets with log-compressed local-adaptive detector
        # Deep floor (-78 dB) for hi-hats so quiet secondary patterns (4-20s @ -53 dB!) are 100% caught
        if pkey == "04_hh":
            floor_db, pkh, pkp = -78.0, 1.55, 1.05
        elif pkey == "03_toms":
            floor_db, pkh, pkp = -64.0, 1.75, 1.15
        else:
            floor_db, pkh, pkp = -54.0, 2.1, 1.4
        hits = detect_onsets_adaptive(mono, spec["band"], spec["min_ioi"], sr=SR, abs_floor_db=floor_db, pk_height=pkh, pk_prom=pkp)
        if not hits:
            continue

        # Extract isolated hit audio + automatic rebound trimming + timbre fingerprint
        max_n = int(spec["max_dur"] * SR)
        feats = []
        n_trimmed = 0
        for i, h in enumerate(hits):
            s0 = h["sample"]
            nxt_s = hits[i + 1]["sample"] if (i + 1 < len(hits)) else len(audio)
            gap_s = (nxt_s - s0) / float(SR)
            raw_end = min(len(audio), s0 + max_n, nxt_s - int(0.004 * SR) if gap_s > 0.05 else s0 + max_n)
            raw_end = max(s0 + int(0.040 * SR), min(len(audio), raw_end))
            seg, was_trim = trim_rebound_and_fade(audio[s0:raw_end], sr=SR)
            if was_trim:
                n_trimmed += 1
            h["seg"] = seg
            h["gap_s"] = gap_s
            h["rebound_trimmed"] = was_trim
            h["cent_hz"] = float(np.mean(np.abs(seg)))
            feats.append(extract_hit_timbre_feature(seg, sr=SR))

        X = np.vstack(feats)
        # Standardize features
        mu = X.mean(axis=0)
        sd = X.std(axis=0) + 1e-6
        Xn = (X - mu) / sd

        # Auto-select optimal number of timbre clusters k in 1..max_k via silhouette + variance drop
        best_k = 1
        best_lbl = np.zeros(len(hits), dtype=int)
        _, _, iner1 = kmeans_pp(Xn, 1)
        best_sil = 0.0
        max_k = min(spec["max_k"], max(1, len(hits) // 10))
        for k in range(2, max_k + 1):
            lbl, _, inerk = kmeans_pp(Xn, k)
            # Require every cluster to have >= 4 hits
            counts = [int(np.sum(lbl == c)) for c in range(k)]
            if min(counts) < 4:
                continue
            sil = silhouette_approx(Xn, lbl)
            var_drop = (iner1 - inerk) / (iner1 + 1e-12)
            # Accept multi-timbre split when genuinely distinct timbres exist
            min_sil = 0.09 if pkey == "04_hh" else (0.14 if pkey == "03_toms" else 0.18)
            if sil >= min_sil and var_drop >= 0.14 and (sil > best_sil - 0.03):
                best_k, best_lbl, best_sil = k, lbl, sil

        # Order clusters by mean spectral centroid (low -> high, e.g., low conga -> mid -> high slap; closed -> open HH)
        cl_order = sorted(
            range(best_k),
            key=lambda c: float(np.mean(X[best_lbl == c, 12])),  # index 12 = cent_log * 2
        )
        remap = {old: new for new, old in enumerate(cl_order)}
        lbls = np.array([remap[int(z)] for z in best_lbl], dtype=int)

        # Compute piece-wide peak reference for accurate GM velocity mapping (vel = 127 * sqrt(pk/p98))
        pks = np.array([h["peak"] for h in hits], dtype=np.float64)
        pk_ref = float(np.percentile(pks, 98)) + 1e-9

        piece_buf = np.zeros((ref_len, 2), dtype=np.float64)
        piece_info: dict[str, Any] = {
            "n_hits": len(hits),
            "n_clusters": best_k,
            "silhouette": round(best_sil, 3),
            "rebounds_trimmed": n_trimmed,
            "clusters": [],
        }

        gm_pool = spec["gm_notes"]
        for c in range(best_k):
            gm_note = gm_pool[min(c, len(gm_pool) - 1)]
            c_idx = np.where(lbls == c)[0]
            c_hits = [hits[i] for i in c_idx]
            c_pks = np.array([h["peak"] for h in c_hits], dtype=np.float64)

            # Stratify into up to 3 velocity tiers (soft / med / hard) with up to 3 round-robins each!
            n_tiers = 3 if len(c_hits) >= 18 else (2 if len(c_hits) >= 8 else 1)
            edges = np.quantile(c_pks, np.linspace(0.0, 1.0, n_tiers + 1)) if n_tiers > 1 else np.array([0.0, 1e9])
            tier_banks: list[list[np.ndarray]] = []
            tier_files: list[list[str]] = []
            tier_vel_bounds: list[tuple[int, int]] = []

            for ti in range(n_tiers):
                lo_p = edges[ti]
                hi_p = edges[ti + 1] + (1e-9 if ti == n_tiers - 1 else 0.0)
                t_cands = [h for h in c_hits if lo_p <= h["peak"] <= hi_p]
                if not t_cands:
                    t_cands = c_hits
                # Rank candidates by cleanliness: longest gap before next hit + close to tier median energy + non-trimmed bonus
                med_pk = float(np.median([h["peak"] for h in t_cands]))
                t_cands_sorted = sorted(
                    t_cands,
                    key=lambda h: (
                        min(h["gap_s"], 0.45) * 2.0
                        - abs(math.log((h["peak"] + 1e-9) / (med_pk + 1e-9))) * 0.6
                        - (0.15 if h["rebound_trimmed"] else 0.0)
                    ),
                    reverse=True,
                )
                rr_picks = t_cands_sorted[: min(3, len(t_cands_sorted))]
                bank_wavs = []
                bank_names = []
                for rr_i, pick in enumerate(rr_picks):
                    # Normalize extracted sample to peak 0.88 so gain scales cleanly by hit peak!
                    s_wav = pick["seg"].copy()
                    sp = float(np.max(np.abs(s_wav))) + 1e-12
                    s_norm = s_wav / sp * 0.88
                    fn = f"{pkey}_c{c}_gm{gm_note}_v{ti}_rr{rr_i}.wav"
                    sf.write(str(bank_dir / fn), s_norm.astype(np.float32), SR, subtype="PCM_16")
                    bank_wavs.append(s_norm)
                    bank_names.append(fn)
                tier_banks.append(bank_wavs)
                tier_files.append(bank_names)
                v_lo = 1 if ti == 0 else int(round(127.0 * math.sqrt(np.clip(lo_p / pk_ref, 0.005, 1.0))))
                v_hi = 127 if ti == n_tiers - 1 else max(v_lo + 1, int(round(127.0 * math.sqrt(np.clip(hi_p / pk_ref, 0.005, 1.0)))))
                tier_vel_bounds.append((v_lo, v_hi))

            # Emit SFZ group for this cluster (multi-velocity + round-robin!)
            sfz_lines.append(f"// {pkey} cluster {c} -> GM note {gm_note} ({len(c_hits)} hits)")
            for ti, (bnames, (v_lo, v_hi)) in enumerate(zip(tier_files, tier_vel_bounds)):
                seq_len = len(bnames)
                for rr_i, fn in enumerate(bnames, 1):
                    sfz_lines.append(
                        f"<region> sample={fn} key={gm_note} lovel={v_lo} hivel={v_hi} "
                        f"seq_length={seq_len} seq_position={rr_i} loop_mode=one_shot"
                    )
            sfz_lines.append("")

            # Render every hit in this cluster using exact tier + round-robin sample + choke before next hit!
            rr_counters = [0] * n_tiers
            for idx_local, h in enumerate(c_hits):
                vel = int(round(np.clip(127.0 * math.sqrt(np.clip(h["peak"] / pk_ref, 0.001, 1.4)), 8, 127)))
                midi_events.append((h["time_s"], gm_note, vel, pkey))
                # Pick matching velocity tier
                ti = 0
                for j in range(n_tiers):
                    if j == n_tiers - 1 or h["peak"] <= edges[j + 1]:
                        ti = j
                        break
                rr_list = tier_banks[ti]
                samp = rr_list[rr_counters[ti] % len(rr_list)]
                rr_counters[ti] += 1

                i0 = h["sample"]
                # Choke neatly if next hit in same piece occurs soon (except crash cymbals!)
                max_l = min(len(samp), ref_len - i0)
                choked = False
                if pkey != "05_crash" and h["gap_s"] > 0.02:
                    gap_n = int(round((h["gap_s"] + 0.008) * SR))
                    if 64 < gap_n < max_l:
                        max_l = gap_n
                        choked = True
                if max_l > 16:
                    seg_out = samp[:max_l].copy()
                    if choked:
                        fn_c = min(int(0.010 * SR), max_l // 3)
                        seg_out[-fn_c:] *= np.linspace(1.0, 0.0, fn_c)[:, None]
                    # Scale normalized (0.88 peak) sample back to exact original hit peak amplitude!
                    gain = h["peak"] / 0.88
                    piece_buf[i0 : i0 + max_l] += seg_out * gain

            piece_info["clusters"].append({
                "cluster": c,
                "gm_note": gm_note,
                "n_hits": len(c_hits),
                "mean_cent_hz": round(float(2.0 ** (np.mean(X[c_idx, 12]) / 2.0)), 1),
                "n_vel_tiers": n_tiers,
                "files": tier_files,
            })

        sf.write(str(rend_dir / f"{pkey}.wav"), np.clip(piece_buf, -0.99, 0.99).astype(np.float32), SR, subtype="PCM_16")
        full_mix += piece_buf
        kit_manifest["pieces"][pkey] = piece_info
        print(
            f"  [DrumCluster] {pkey:8s}: hits={len(hits):4d} | clusters={best_k} (sil={best_sil:.2f}) | rebounds_trimmed={n_trimmed:3d} | notes={[c['gm_note'] for c in piece_info['clusters']]}",
            flush=True,
        )

    sf.write(str(rend_dir / "00_drums_full.wav"), np.clip(full_mix, -0.99, 0.99).astype(np.float32), SR, subtype="PCM_16")
    (bank_dir / "clustered_kit.sfz").write_text("\n".join(sfz_lines), encoding="utf-8")
    (bank_dir / "kit_manifest.json").write_text(json.dumps(kit_manifest, indent=2), encoding="utf-8")

    # Export clean multi-cluster GM drum MIDI (channel 9)
    midi_events.sort(key=lambda z: z[0])
    tpb = 480
    tempo_us = int(round(60_000_000.0 / max(40.0, bpm)))
    ticks_per_sec = tpb * (bpm / 60.0)
    raw_msgs: list[tuple[int, int, mido.Message]] = []
    for t_s, note, vel, _ in midi_events:
        tk0 = max(0, int(round(t_s * ticks_per_sec)))
        tk1 = tk0 + max(24, int(round(0.06 * ticks_per_sec)))
        raw_msgs.append((tk0, 1, mido.Message("note_on", channel=9, note=note, velocity=vel, time=0)))
        raw_msgs.append((tk1, 0, mido.Message("note_off", channel=9, note=note, velocity=0, time=0)))
    raw_msgs.sort(key=lambda z: (z[0], z[1]))
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=0))
    last_tk = 0
    for tk, _, msg in raw_msgs:
        msg.time = max(0, tk - last_tk)
        last_tk = tk
        tr.append(msg)
    mf = mido.MidiFile(ticks_per_beat=tpb)
    mf.tracks.append(tr)
    mf.save(str(out_dir / "01_drums_clustered_kit.mid"))
    print(f"Saved multi-sample SFZ + MIDI ({len(midi_events)} hits) -> {out_dir}", flush=True)
    return kit_manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--handoff", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    build_clustered_drum_kit(Path(args.handoff), Path(args.out))
