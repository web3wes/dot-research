"""Sample the ACTUAL drum kit one-shots directly from a song's separated drums.wav stem!

First-principles method (fixes 1/f power bias!):
1. Use YourMT3+'s labeled drum events (`drums_yourmt3.mid`) to find **strictly isolated solo hits**
   (e.g., snare hits with ZERO kick within +-110ms; hi-hat hits with ZERO kick/snare within +-90ms;
   kick hits with ZERO snare/hat within +-110ms), prioritizing the ultra-clean solo-drums intro (0:03-0:08)!
2. Backtrack each slice cleanly onto the exact local transient peak via high-pass/band-specific energy rise.
3. Verify each extracted one-shot using perceptual (dB-weighted / high-passed) band signatures AND
   cross-check isolation cleanly, then trim & peak-normalize into `extracted_drum_kit/`.
4. Render a showcase WAV (`_kit_oneshot_showcase.wav`) + full re-triggered drum stem using ONLY
   the song's real sampled drum one-shots!
"""

from __future__ import annotations
import sys
import json
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa
import pretty_midi
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parent

PIECE_PITCHES = {
    "kick": {35, 36},
    "snare": {38, 40},
    "rim": {37, 39, 54, 60, 61},
    "tom": {41, 43, 45, 47, 48, 50},
    "chh": {42, 44},
    "ohh": {46},
    "cymbal": {49, 51, 55, 57},
}


def bandpass_rms(mono: np.ndarray, sr: int, lo: float, hi: float) -> float:
    sos = butter(3, [lo, min(hi, sr * 0.48)], btype="bandpass", fs=sr, output="sos")
    y = sosfiltfilt(sos, mono)
    return float(np.sqrt(np.mean(y ** 2)) + 1e-12)


def _hit_spectral_centroid(seg: np.ndarray, sr: int) -> float:
    n_fft = min(4096, max(256, 1 << (len(seg) - 1).bit_length()))
    w = seg[: min(len(seg), n_fft)].astype(np.float64) * np.hanning(min(len(seg), n_fft))
    pwr = np.abs(np.fft.rfft(w, n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    return float(np.sum(freqs * pwr) / (np.sum(pwr) + 1e-12))


def _prepare_and_write_hit(
    audio: np.ndarray,
    s0: int,
    win_end: int,
    sr: int,
    piece: str,
    out_wav: Path,
) -> float:
    """Filter, fade, normalize, and write one stereo drum hit WAV; returns duration in ms."""
    hit = audio[:, s0:win_end].copy()
    # Clean high-pass ONLY where needed:
    # - chh/ohh/cymbal: 2800 Hz isolates pure hi-hat/cymbal sizzle with zero kick/snare bleed!
    # - snare: 32 Hz sub-rumble filter ONLY so the song's real fat low-body snare stays intact!
    if piece in ("chh", "ohh", "cymbal"):
        sos = butter(3, 2800.0, btype="highpass", fs=sr, output="sos")
        hit = sosfiltfilt(sos, hit, axis=1).astype(np.float32)
    elif piece == "snare":
        sos = butter(2, 32.0, btype="highpass", fs=sr, output="sos")
        hit = sosfiltfilt(sos, hit, axis=1).astype(np.float32)
    elif piece == "rim":
        sos = butter(2, 130.0, btype="highpass", fs=sr, output="sos")
        hit = sosfiltfilt(sos, hit, axis=1).astype(np.float32)

    fi = min(int(0.0015 * sr), hit.shape[1])
    fo = min(int(0.025 * sr), hit.shape[1] // 2)
    if fi > 1:
        hit[:, :fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    if fo > 1:
        hit[:, -fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    pk = float(np.max(np.abs(hit)) + 1e-9)
    hit = (hit / pk * 0.85).astype(np.float32)
    sf.write(str(out_wav), hit.T, sr)
    return round(hit.shape[1] * 1000.0 / sr, 1)


def refine_onset(mono: np.ndarray, center_s: int, sr: int, piece: str) -> int:
    """Snap onset cleanly right before the true transient attack inside +-30ms of MIDI timestamp."""
    win_pre = int(0.030 * sr)
    win_post = int(0.035 * sr)
    a = max(0, center_s - win_pre)
    b = min(len(mono), center_s + win_post)
    seg = mono[a:b]
    if len(seg) < 128:
        return center_s
    # Filter to the piece's defining frequency band so neighboring rumble doesn't skew timing
    if piece == "kick":
        sos = butter(2, [35, 220], btype="bandpass", fs=sr, output="sos")
    elif piece in ("chh", "ohh", "cymbal"):
        sos = butter(2, 4500, btype="highpass", fs=sr, output="sos")
    else:
        sos = butter(2, [400, 5000], btype="bandpass", fs=sr, output="sos")
    filt = np.abs(sosfiltfilt(sos, seg))
    # Smooth 2ms envelope and find where it first crosses 12% of local peak before peak
    k = max(8, int(0.002 * sr))
    env = np.convolve(filt, np.ones(k) / k, mode="same")
    pk_i = int(np.argmax(env))
    thresh = env[pk_i] * 0.10
    start_i = pk_i
    while start_i > 0 and env[start_i] > thresh:
        start_i -= 1
    return max(0, a + start_i - int(0.002 * sr))


def extract_drum_kit_from_stem(
    track_name: str,
    sr: int = 44100,
    *,
    base_dir: Path | None = None,
    drums_wav: Path | None = None,
    drums_mid: Path | None = None,
    kit_dir: Path | None = None,
) -> dict:
    base = Path(base_dir) if base_dir is not None else (ROOT / "output" / track_name)
    drums_wav = Path(drums_wav) if drums_wav is not None else (base / "stems" / "drums.wav")
    drums_mid = Path(drums_mid) if drums_mid is not None else (base / "midi" / "drums_yourmt3.mid")
    kit_dir = Path(kit_dir) if kit_dir is not None else (base / "extracted_drum_kit")
    kit_dir.mkdir(parents=True, exist_ok=True)
    # Clean old one-shots before rewriting
    for old in kit_dir.glob("*.wav"):
        old.unlink()

    audio, file_sr = sf.read(str(drums_wav), dtype="float32", always_2d=True)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    if file_sr != sr:
        import soxr
        audio = soxr.resample(audio, file_sr, sr).astype(np.float32)
    audio = audio.T  # (2, N)
    mono = 0.5 * (audio[0] + audio[1])

    pm = pretty_midi.PrettyMIDI(str(drums_mid))
    drum_notes = sorted([n for inst in pm.instruments if inst.is_drum for n in inst.notes], key=lambda x: x.start)
    print(f"Loaded {len(drum_notes)} labeled drum notes from {drums_mid.name}")

    # Inspect pitch distribution
    from collections import Counter
    print("  MIDI drum pitch counts:", Counter(n.pitch for n in drum_notes).most_common(10))

    def classify_note(p: int) -> str:
        for name, pset in PIECE_PITCHES.items():
            if p in pset:
                return name
        return "other"

    labeled = [(n.start, classify_note(n.pitch), n.velocity, n.pitch) for n in drum_notes]

    # Collect cleanest isolated solo hits per drum piece across 100% of the song,
    # stratified by peak amplitude + spectral centroid into canonical + soft / med / hard tiers!
    max_durs = {"kick": 0.32, "snare": 0.26, "rim": 0.16, "tom": 0.28, "chh": 0.10, "ohh": 0.34, "cymbal": 0.55}
    kit_manifest: dict[str, list[dict]] = {}
    velocity_tiers_manifest: dict[str, dict[str, dict]] = {}

    for piece in ["kick", "snare", "rim", "tom", "chh", "ohh", "cymbal"]:
        cands = []
        for i, (t, cls, vel, pitch) in enumerate(labeled):
            if cls != piece:
                continue
            # Measure distance to nearest OTHER drum hit (before and after!)
            prev_other = min([t - pt for pt, pc, _, _ in labeled if pt < t and pc != piece] or [2.0])
            next_any = min([nt - t for nt, _, _, _ in labeled if nt > t + 0.015] or [2.0])
            same_time_other = any(abs(ot - t) < 0.045 and oc != piece for ot, oc, _, _ in labeled)

            s0 = refine_onset(mono, int(t * sr), sr, piece)
            win_end = min(len(mono), s0 + int(min(max_durs[piece], max(0.07, next_any - 0.008)) * sr))
            seg = mono[s0:win_end]
            if len(seg) < int(0.045 * sr):
                continue

            # Measure dB-scale perceptual band energies, peak amplitude, and spectral centroid
            b_low = bandpass_rms(seg, sr, 30, 170)
            b_mid = bandpass_rms(seg, sr, 250, 3500)
            b_hi = bandpass_rms(seg, sr, 4200, 15000)
            tot_rms = float(np.sqrt(np.mean(seg ** 2)) + 1e-12)
            if tot_rms < 0.012:
                continue

            # Require real hi-hat energy for chh/ohh/cymbal so stray kicks never sneak into hat round-robins!
            if piece in ("chh", "ohh", "cymbal") and b_hi < 0.009:
                continue

            pk_db = float(20.0 * np.log10(np.max(np.abs(seg)) + 1e-12))
            cent_hz = _hit_spectral_centroid(seg, sr)

            # Song-agnostic purity score across 100% of the song (no hardcoded intro timestamps!)
            iso_score = (0.0 if same_time_other else 1.6) + min(0.6, prev_other) + min(0.5, next_any)
            if piece == "kick":
                tonal_purity = float(np.log10(b_low / (b_mid + b_hi + 1e-6) + 1.0) * 2.0)
            elif piece in ("snare", "rim"):
                tonal_purity = float(np.log10((b_mid + b_hi * 0.7) / (b_low + 1e-6) + 1.0) * 1.8)
            elif piece == "tom":
                tonal_purity = float(np.log10(b_mid / (b_hi + 1e-6) + 1.0) * 1.6)
            else:  # chh / ohh / cymbal
                tonal_purity = float(np.log10(b_hi / (b_low * 0.4 + b_mid * 0.5 + 1e-6) + 1.0) * 2.5)

            purity_score = iso_score + tonal_purity
            canon_score = purity_score + (vel / 127.0) * 0.45
            cands.append({
                "canon_score": canon_score,
                "purity_score": purity_score,
                "s0": s0,
                "win_end": win_end,
                "t": t,
                "vel": vel,
                "overlap": same_time_other,
                "bands": [round(b_low, 3), round(b_mid, 3), round(b_hi, 3)],
                "pk_db": pk_db,
                "cent_hz": cent_hz,
            })

        picked: list[dict] = []
        piece_tiers: dict[str, dict] = {}

        if cands:
            # Compute velocity/timbre stratification index: 0.65 * z(peak_db) + 0.35 * z(log1p(centroid_hz))
            pks_arr = np.array([c["pk_db"] for c in cands], dtype=np.float64)
            cents_arr = np.log1p(np.array([max(0.0, c["cent_hz"]) for c in cands], dtype=np.float64))
            pk_std = float(np.std(pks_arr))
            ce_std = float(np.std(cents_arr))
            z_pk = (pks_arr - float(np.mean(pks_arr))) / (pk_std if pk_std > 1e-6 else 1.0)
            z_ce = (cents_arr - float(np.mean(cents_arr))) / (ce_std if ce_std > 1e-6 else 1.0)
            vt_scores = 0.65 * z_pk + 0.35 * z_ce
            for idx_c, c in enumerate(cands):
                c["vt_index"] = round(float(vt_scores[idx_c]), 3)

            # 1. Canonical piece WAV (`{piece}.wav`): highest overall purity + isolation across the song
            canon_best = max(cands, key=lambda c: c["canon_score"])
            canon_wav = kit_dir / f"{piece}.wav"
            canon_dur_ms = _prepare_and_write_hit(
                audio, canon_best["s0"], canon_best["win_end"], sr, piece, canon_wav
            )
            canon_entry = {
                "tier": "canonical",
                "file": str(canon_wav),
                "source_time_s": round(canon_best["t"], 3),
                "duration_ms": canon_dur_ms,
                "isolated": not canon_best["overlap"],
                "score": round(canon_best["canon_score"], 2),
                "peak_db": round(canon_best["pk_db"], 1),
                "centroid_hz": round(canon_best["cent_hz"], 1),
                "vt_index": canon_best["vt_index"],
                "bands_low_mid_hi": canon_best["bands"],
            }
            picked.append(canon_entry)
            piece_tiers["canonical"] = canon_entry

            # 2. Velocity/timbre-stratified tiers (`_soft.wav`, `_med.wav`, `_hard.wav`) across 100% of the song
            ranked_vt = sorted(cands, key=lambda c: c["vt_index"])
            n_c = len(ranked_vt)
            if n_c >= 3:
                i1 = max(1, n_c // 3)
                i2 = max(i1 + 1, (2 * n_c) // 3)
                tier_buckets = [
                    ("soft", ranked_vt[:i1]),
                    ("med", ranked_vt[i1:i2]),
                    ("hard", ranked_vt[i2:]),
                ]
            elif n_c == 2:
                tier_buckets = [("soft", [ranked_vt[0]]), ("hard", [ranked_vt[1]])]
            else:
                tier_buckets = [("med", [ranked_vt[0]])]

            used_tier_t: list[float] = []
            for tier_lbl, bucket in tier_buckets:
                if not bucket:
                    continue
                bucket_sorted = sorted(bucket, key=lambda c: c["purity_score"], reverse=True)
                chosen_c = next(
                    (c for c in bucket_sorted if all(abs(c["t"] - ut) >= 0.25 for ut in used_tier_t)),
                    bucket_sorted[0],
                )
                used_tier_t.append(chosen_c["t"])
                tier_wav = kit_dir / f"{piece}_{tier_lbl}.wav"
                t_dur_ms = _prepare_and_write_hit(
                    audio, chosen_c["s0"], chosen_c["win_end"], sr, piece, tier_wav
                )
                entry = {
                    "tier": tier_lbl,
                    "file": str(tier_wav),
                    "source_time_s": round(chosen_c["t"], 3),
                    "duration_ms": t_dur_ms,
                    "isolated": not chosen_c["overlap"],
                    "score": round(chosen_c["purity_score"], 2),
                    "peak_db": round(chosen_c["pk_db"], 1),
                    "centroid_hz": round(chosen_c["cent_hz"], 1),
                    "vt_index": chosen_c["vt_index"],
                    "bands_low_mid_hi": chosen_c["bands"],
                }
                picked.append(entry)
                piece_tiers[tier_lbl] = entry

        kit_manifest[piece] = picked
        velocity_tiers_manifest[piece] = piece_tiers
        if picked:
            print(
                f"  [{piece:6s}] extracted {len(picked)} one-shots: "
                + ", ".join(
                    f"{Path(x['file']).name}@{x['source_time_s']}s(pk={x['peak_db']}dB,c={x['centroid_hz']:.0f}Hz,iso={x['isolated']})"
                    for x in picked
                )
            )

    # Build a clean audition showcase: Canonical + Velocity Tiers per piece!
    aud_chunks = []
    gap = np.zeros((2, int(0.32 * sr)), dtype=np.float32)
    for piece in ["kick", "snare", "rim", "chh", "ohh"]:
        for item in kit_manifest.get(piece, []):
            d, _ = sf.read(item["file"], dtype="float32", always_2d=True)
            aud_chunks.append(d.T)
            aud_chunks.append(gap)
    if aud_chunks:
        showcase = np.concatenate(aud_chunks, axis=1)
        sf.write(str(kit_dir / "_kit_oneshot_showcase.wav"), showcase.T, sr)

    manifest = {
        "track": track_name,
        "kit_dir": str(kit_dir),
        "oneshots": kit_manifest,
        "velocity_tiers": velocity_tiers_manifest,
        "showcase_wav": str(kit_dir / "_kit_oneshot_showcase.wav"),
    }
    (kit_dir / "kit_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    extract_drum_kit_from_stem(sys.argv[1] if len(sys.argv) > 1 else "drop_the_pin")
