import os
import sys
import json
import time
import shutil
from pathlib import Path
import numpy as np
import soundfile as sf
from audio_separator.separator import Separator
from pipeline_utils import ROOT, SEP_MODELS_DIR as MODELS_DIR, INPUT_DIR, OUTPUT_DIR, ensure_ffmpeg_on_path, get_separator_kwargs, empty_cache

MODEL_6STEM = "BS-Roformer-SW.ckpt"
MODEL_DEREVERB = "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"


def rms_db(audio: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)) + 1e-12)
    return 20.0 * np.log10(rms)


def match_stem_name(filename: str) -> str:
    low = filename.lower()
    for tag in ["vocals", "drums", "bass", "guitar", "piano", "other"]:
        if f"({tag})" in low or f"_{tag}." in low or low.endswith(f"{tag}.wav"):
            return tag
    return Path(filename).stem


def separate_track(track_name: str, clip_seconds: float | None = None, do_dereverb: bool = True):
    wav_in = INPUT_DIR / f"{track_name}.wav"
    if not wav_in.exists():
        raise FileNotFoundError(wav_in)

    out_dir = OUTPUT_DIR / track_name
    stems_dir = out_dir / "stems"
    tmp_dir = out_dir / "_tmp_sep"
    stems_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Optionally trim a clip for rapid benchmarking, or run full song
    src_path = wav_in
    if clip_seconds is not None:
        audio, sr = sf.read(wav_in)
        max_samples = int(clip_seconds * sr)
        clip_path = out_dir / f"{track_name}_clip.wav"
        sf.write(clip_path, audio[:max_samples], sr)
        src_path = clip_path

    print(f"\n================ SEPARATING: {track_name} ================")
    ensure_ffmpeg_on_path()
    t0 = time.time()
    sep = Separator(**get_separator_kwargs(tmp_dir, MODELS_DIR))
    sep.load_model(model_filename=MODEL_6STEM)
    outputs = sep.separate(str(src_path))
    del sep
    empty_cache()
    t_6stem = time.time() - t0
    print(f"6-stem separation took {t_6stem:.1f}s -> {outputs}")

    stem_paths: dict[str, Path] = {}
    stem_stats: dict[str, dict] = {}

    for out_file in outputs:
        p = Path(out_file)
        if not p.is_absolute():
            p = tmp_dir / p
        tag = match_stem_name(p.name)
        dst = stems_dir / f"{tag}.wav"
        shutil.move(str(p), str(dst))
        stem_paths[tag] = dst
        data, sr = sf.read(dst)
        stem_stats[tag] = {
            "rms_db": round(rms_db(data), 2),
            "peak": round(float(np.max(np.abs(data))), 4),
            "duration_s": round(len(data) / sr, 2),
        }

    # Build combined harmonic bed = piano + guitar + other
    harmonic_parts = [t for t in ["piano", "guitar", "other"] if t in stem_paths]
    if harmonic_parts:
        arrays = []
        sr_ref = 44100
        for t in harmonic_parts:
            a, sr_ref = sf.read(stem_paths[t])
            arrays.append(a)
        min_len = min(len(a) for a in arrays)
        bed = sum(a[:min_len] for a in arrays)
        peak = np.max(np.abs(bed))
        if peak > 0.99:
            bed = bed / peak * 0.99
        bed_path = stems_dir / "harmonic_bed.wav"
        sf.write(bed_path, bed, sr_ref)
        stem_paths["harmonic_bed"] = bed_path
        stem_stats["harmonic_bed"] = {
            "rms_db": round(rms_db(bed), 2),
            "peak": round(float(np.max(np.abs(bed))), 4),
            "duration_s": round(len(bed) / sr_ref, 2),
        }

    # Optional De-reverb pass on other, harmonic_bed, and piano (if active)
    t_dr = 0.0
    if do_dereverb:
        t1 = time.time()
        sep_dr = Separator(**get_separator_kwargs(tmp_dir, MODELS_DIR))
        sep_dr.load_model(model_filename=MODEL_DEREVERB)

        for tag in ["other", "harmonic_bed", "piano"]:
            if tag not in stem_paths:
                continue
            if stem_stats[tag]["rms_db"] < -45.0:
                print(f"Skipping dereverb for quiet stem '{tag}' ({stem_stats[tag]['rms_db']} dBFS)")
                continue
            dr_outs = sep_dr.separate(str(stem_paths[tag]))
            for f in dr_outs:
                fp = Path(f)
                if not fp.is_absolute():
                    fp = tmp_dir / fp
                low = fp.name.lower()
                if "noreverb" in low or "dry" in low or "(no reverb)" in low:
                    dst = stems_dir / f"{tag}_dry.wav"
                    shutil.move(str(fp), str(dst))
                    stem_paths[f"{tag}_dry"] = dst
                    d, sr = sf.read(dst)
                    stem_stats[f"{tag}_dry"] = {
                        "rms_db": round(rms_db(d), 2),
                        "peak": round(float(np.max(np.abs(d))), 4),
                        "duration_s": round(len(d) / sr, 2),
                    }
                else:
                    fp.unlink(missing_ok=True)
        t_dr = time.time() - t1
    shutil.rmtree(tmp_dir, ignore_errors=True)

    meta = {
        "track": track_name,
        "input": str(src_path),
        "timing_s": {"six_stem": round(t_6stem, 1), "dereverb": round(t_dr, 1)},
        "stems": stem_stats,
    }
    with open(out_dir / "separation_report.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    args = sys.argv[1:]
    do_dr = "--no-dereverb" not in args
    tracks = [a for a in args if not a.startswith("--")] or ["on_the_level", "i_wouldve_stayed"]
    for tr in tracks:
        separate_track(tr, do_dereverb=do_dr)
