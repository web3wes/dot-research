"""Strip reverb & delay/echo from separated stems cleanly (wet -> dry) with RMS safety guards.
Uses MelBand RoFormer De-Reverb-Echo V2 and Less-Aggressive De-Reverb checkpoints.
"""

from __future__ import annotations
import sys
import json
import time
import shutil
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa
from audio_separator.separator import Separator

ROOT = Path("/Users/wes/.gemini/antigravity/scratch/soul-midi-pipeline")
MODELS_DIR = ROOT / "models" / "audio_separator"

MODEL_DEECHO = "UVR-DeEcho-DeReverb.pth"
MODEL_GENTLE_DR = "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt"


def stem_metrics(path: Path) -> dict:
    a, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = a.mean(axis=1)
    rms_db = float(20.0 * np.log10(np.sqrt(np.mean(mono.astype(np.float64) ** 2)) + 1e-12))
    frame_rms = librosa.feature.rms(y=mono, frame_length=2048, hop_length=512)[0]
    active = frame_rms[frame_rms > np.max(frame_rms) * 0.02]
    tail = float(np.percentile(active, 25) / (np.percentile(active, 75) + 1e-9)) if len(active) >= 20 else 0.0
    return {"rms_db": round(rms_db, 2), "tail_ratio": round(tail, 3)}


def pick_dry_output(files: list[str], tmp_dir: Path) -> Path | None:
    paths = [Path(f) if Path(f).is_absolute() else tmp_dir / f for f in files]
    for p in paths:
        low = p.name.lower()
        if any(tok in low for tok in ("(dry)", "(noreverb)", "(no reverb)", "(no_reverb)", "dry_")):
            return p
    # Fallback: exclude obvious reverb/echo/wet files
    for p in paths:
        low = p.name.lower()
        if not any(tok in low for tok in ("(reverb)", "(echo)", "(wet)")):
            return p
    return paths[0] if paths else None


def dry_track_stems(track_name: str, targets: list[str] = ["guitar", "other"]):
    base = ROOT / "output" / track_name
    stems_dir = base / "stems"
    dry_dir = base / "stems_orig_dry"
    tmp_dir = base / "_tmp_dry"
    dry_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    report = {"track": track_name, "stems": {}}

    # Pass 1: Try De-Reverb-Echo V2 (best for removing guitar/keys delay & reverb simultaneously)
    sep_echo = Separator(model_file_dir=str(MODELS_DIR), output_dir=str(tmp_dir), output_format="WAV")
    sep_echo.load_model(model_filename=MODEL_DEECHO)

    fallback_needed = []
    for tag in targets:
        src = stems_dir / f"{tag}.wav"
        if not src.exists():
            continue
        m_orig = stem_metrics(src)
        t0 = time.time()
        outs = sep_echo.separate(str(src))
        dry_cand = pick_dry_output(outs, tmp_dir)
        dst = dry_dir / f"{tag}_dry.wav"
        if dry_cand and dry_cand.exists():
            m_dry = stem_metrics(dry_cand)
            drop_db = m_orig["rms_db"] - m_dry["rms_db"]
            print(f"[{tag}] DeEchoV2: orig={m_orig} -> dry={m_dry} (drop={drop_db:.1f} dB) in {time.time()-t0:.1f}s")
            if drop_db > 8.5:
                print(f"  -> Too aggressive on {tag} ({drop_db:.1f} dB drop); queuing Less-Aggressive De-Reverb!")
                fallback_needed.append((tag, src, m_orig))
            else:
                shutil.move(str(dry_cand), str(dst))
                # Also preserve the isolated reverb/echo tail for FX modeling!
                for f in outs:
                    fp = Path(f) if Path(f).is_absolute() else tmp_dir / f
                    if fp.exists() and fp != dry_cand:
                        shutil.move(str(fp), str(dry_dir / f"{tag}_reverb_only.wav"))
                        break
                report["stems"][tag] = {"model": MODEL_DEECHO, "orig": m_orig, "dry": m_dry, "path": str(dst)}
        for f in outs:
            fp = Path(f) if Path(f).is_absolute() else tmp_dir / f
            if fp.exists():
                fp.unlink(missing_ok=True)

    # Pass 2: Fallback to Less-Aggressive De-Reverb for any stem where DeEchoV2 dropped > 7.5 dB
    if fallback_needed:
        sep_gentle = Separator(model_file_dir=str(MODELS_DIR), output_dir=str(tmp_dir), output_format="WAV")
        sep_gentle.load_model(model_filename=MODEL_GENTLE_DR)
        for tag, src, m_orig in fallback_needed:
            t0 = time.time()
            outs = sep_gentle.separate(str(src))
            dry_cand = pick_dry_output(outs, tmp_dir)
            dst = dry_dir / f"{tag}_dry.wav"
            if dry_cand and dry_cand.exists():
                m_dry = stem_metrics(dry_cand)
                drop_db = m_orig["rms_db"] - m_dry["rms_db"]
                print(f"[{tag}] GentleDR: orig={m_orig} -> dry={m_dry} (drop={drop_db:.1f} dB) in {time.time()-t0:.1f}s")
                if drop_db <= 9.0:
                    shutil.move(str(dry_cand), str(dst))
                    report["stems"][tag] = {"model": MODEL_GENTLE_DR, "orig": m_orig, "dry": m_dry, "path": str(dst)}
                else:
                    shutil.copy2(src, dst)
                    report["stems"][tag] = {"model": "fallback_orig", "orig": m_orig, "dry": m_orig, "path": str(dst)}
            for f in outs:
                fp = Path(f) if Path(f).is_absolute() else tmp_dir / f
                if fp.exists():
                    fp.unlink(missing_ok=True)

    # Bass and drums are already tight/dry; copy references into stems_orig_dry for completeness
    for tag in ["bass", "drums"]:
        src = stems_dir / f"{tag}.wav"
        dst = dry_dir / f"{tag}_dry.wav"
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            m = stem_metrics(src)
            report["stems"][tag] = {"model": "original_already_dry", "orig": m, "dry": m, "path": str(dst)}

    shutil.rmtree(tmp_dir, ignore_errors=True)
    (base / "dry_stems_report.json").write_text(json.dumps(report, indent=2))
    print("\nDry stems report:\n" + json.dumps(report, indent=2))


if __name__ == "__main__":
    tr = sys.argv[1] if len(sys.argv) > 1 else "drop_the_pin"
    dry_track_stems(tr, targets=["guitar", "other"])
