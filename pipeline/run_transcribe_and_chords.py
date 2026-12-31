import os
import sys
import json
import time
import subprocess
from pathlib import Path
from collections import Counter

import numpy as np
import soundfile as sf
import librosa
import pretty_midi
import torch

ROOT = Path("/Users/wes/.gemini/antigravity/scratch/soul-midi-pipeline")
OUTPUT_DIR = ROOT / "output"
MT3_DIR = ROOT / "models" / "mt3_checkpoints"
os.environ["MT3_CHECKPOINT_DIR"] = str(MT3_DIR)

PITCH_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# Extended chord templates (pitch-class intervals relative to root)
CHORD_TEMPLATES = {
    "": [0, 4, 7],
    "m": [0, 3, 7],
    "maj7": [0, 4, 7, 11],
    "m7": [0, 3, 7, 10],
    "7": [0, 4, 7, 10],
    "maj9": [0, 4, 7, 11, 2],
    "m9": [0, 3, 7, 10, 2],
    "9": [0, 4, 7, 10, 2],
    "m11": [0, 3, 7, 10, 2, 5],
    "sus4": [0, 5, 7],
    "7sus4": [0, 5, 7, 10],
    "m7b5": [0, 3, 6, 10],
    "dim7": [0, 3, 6, 9],
    "add9": [0, 4, 7, 2],
}

MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

ROMAN_MAJ = ["I", "bII", "II", "bIII", "III", "IV", "#IV", "V", "bVI", "VI", "bVII", "VII"]
ROMAN_MIN = ["i", "bii", "ii", "biii", "iii", "iv", "#iv", "v", "bvi", "vi", "bvii", "vii"]


def detect_key(chroma_mean: np.ndarray) -> tuple[int, str]:
    best_score = -1e9
    best_root = 0
    best_mode = "major"
    for r in range(12):
        rot = np.roll(chroma_mean, -r)
        s_maj = float(np.corrcoef(rot, MAJOR_PROFILE)[0, 1])
        s_min = float(np.corrcoef(rot, MINOR_PROFILE)[0, 1])
        if s_maj > best_score:
            best_score, best_root, best_mode = s_maj, r, "major"
        if s_min > best_score:
            best_score, best_root, best_mode = s_min, r, "minor"
    return best_root, best_mode


def to_roman(root: int, quality: str, key_root: int) -> str:
    deg = (root - key_root) % 12
    is_minor = quality.startswith("m") and not quality.startswith("maj")
    is_dim = quality.startswith("dim")
    base = ROMAN_MIN[deg] if (is_minor or is_dim) else ROMAN_MAJ[deg]
    suffix = quality[1:] if is_minor else quality
    return f"{base}{suffix}"


def build_chord_matrix():
    labels = []
    vectors = []
    roots = []
    qualities = []
    for root in range(12):
        for qual, intervals in CHORD_TEMPLATES.items():
            vec = np.zeros(12, dtype=np.float64)
            for idx, iv in enumerate(intervals):
                # Slight weighting: root & 3rd/7th anchor the chord; extensions get gentle weight
                w = 1.25 if idx == 0 else (1.05 if idx in (1, 3) else 0.9)
                vec[(root + iv) % 12] = w
            vec /= np.linalg.norm(vec) + 1e-9
            labels.append(f"{PITCH_NAMES[root]}{qual}")
            vectors.append(vec)
            roots.append(root)
            qualities.append(qual)
    return labels, np.stack(vectors), roots, qualities


def pick_best_stem_wav(stems_dir: Path, base_name: str, sep_meta: dict) -> tuple[Path | None, str, float]:
    """Use *_dry.wav only when dereverb didn't nuke lush pads/synths (>8 dB drop)."""
    orig_p = stems_dir / f"{base_name}.wav"
    dry_p = stems_dir / f"{base_name}_dry.wav"
    orig_rms = sep_meta.get(base_name, {}).get("rms_db", -100.0)
    dry_rms = sep_meta.get(f"{base_name}_dry", {}).get("rms_db", -100.0)
    if dry_p.exists() and dry_rms > -50.0 and (orig_rms - dry_rms) < 8.0:
        return dry_p, f"{base_name}_dry", dry_rms
    if orig_p.exists():
        return orig_p, base_name, orig_rms
    return None, base_name, -100.0


def extract_beats_and_chords(stems_dir: Path, out_dir: Path, sep_meta: dict) -> dict:
    harm_path, harm_used, _ = pick_best_stem_wav(stems_dir, "harmonic_bed", sep_meta)
    if harm_path is None:
        harm_path = stems_dir / "harmonic_bed.wav"
    print(f"  Chord/Beat analysis using: {harm_path.name}")
    bass_path = stems_dir / "bass.wav"
    drums_path = stems_dir / "drums.wav"

    # Beat tracking on drums + harmonic bed for strong pulse
    y_harm, sr = librosa.load(str(harm_path), sr=22050, mono=True)
    y_bass, _ = librosa.load(str(bass_path), sr=22050, mono=True)
    y_drums, _ = librosa.load(str(drums_path), sr=22050, mono=True)
    n_min = min(len(y_harm), len(y_bass), len(y_drums))
    y_harm, y_bass, y_drums = y_harm[:n_min], y_bass[:n_min], y_drums[:n_min]

    y_pulse = y_drums + 0.6 * y_bass + 0.4 * y_harm
    tempo_arr, beat_frames = librosa.beat.beat_track(y=y_pulse, sr=sr, hop_length=512)
    bpm = float(np.atleast_1d(tempo_arr)[0])
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=512)

    # CQT chroma on harmonic bed (mid/high) + low-end CQT chroma on bass
    hop = 512
    chroma_harm = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("C2"), n_octaves=5)
    chroma_bass = librosa.feature.chroma_cqt(y=y_bass, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("C1"), n_octaves=3)
    chroma_comb = chroma_harm + 0.75 * chroma_bass

    key_root, key_mode = detect_key(chroma_comb.mean(axis=1))
    key_str = f"{PITCH_NAMES[key_root]} {key_mode}"

    # Group into 2-beat (half-bar) windows for responsive harmonic tracking
    labels, mat, roots, qualities = build_chord_matrix()
    step_beats = 2
    windows = []
    if len(beat_times) < 4:
        # Fallback to 2-second windows
        dur = len(y_harm) / sr
        edges = np.arange(0, dur, 2.0)
        for i in range(len(edges) - 1):
            windows.append((i + 1, 1.0, float(edges[i]), float(edges[i + 1])))
    else:
        for idx in range(0, len(beat_times) - 1, step_beats):
            t0 = float(beat_times[idx])
            t1 = float(beat_times[min(idx + step_beats, len(beat_times) - 1)])
            if t1 <= t0:
                continue
            bar = idx // 4 + 1
            beat_in_bar = (idx % 4) + 1.0
            windows.append((bar, beat_in_bar, t0, t1))

    # Score every window against chord templates with bass root bonus + Viterbi smoothing
    n_win = len(windows)
    n_chords = len(labels)
    scores = np.zeros((n_win, n_chords), dtype=np.float64)
    bass_roots = []

    for wi, (_, _, t0, t1) in enumerate(windows):
        f0 = librosa.time_to_frames(t0, sr=sr, hop_length=hop)
        f1 = max(f0 + 1, librosa.time_to_frames(t1, sr=sr, hop_length=hop))
        c_vec = chroma_comb[:, f0:f1].mean(axis=1)
        b_vec = chroma_bass[:, f0:f1].mean(axis=1)
        c_norm = c_vec / (np.linalg.norm(c_vec) + 1e-9)
        b_root = int(np.argmax(b_vec))
        b_energy = float(b_vec.max())
        bass_roots.append(b_root)

        sim = mat @ c_norm
        # Mild bonus when chord root matches strong bass pitch class (resolves rootless voicings!)
        if b_energy > 0.15:
            for ci, r in enumerate(roots):
                if r == b_root:
                    sim[ci] += 0.14
        # Slight parsimony bias so 5-note extensions win only when actually supported
        for ci, q in enumerate(qualities):
            if len(CHORD_TEMPLATES[q]) >= 5:
                sim[ci] -= 0.03
            elif len(CHORD_TEMPLATES[q]) == 4:
                sim[ci] -= 0.01
        scores[wi] = sim

    # Simple Viterbi smoothing (self-transition bonus encourages musical chord holds)
    stay_bonus = 0.08
    dp = np.zeros_like(scores)
    back = np.zeros((n_win, n_chords), dtype=np.int32)
    dp[0] = scores[0]
    for wi in range(1, n_win):
        prev_best_idx = int(np.argmax(dp[wi - 1]))
        prev_best_val = dp[wi - 1, prev_best_idx]
        for ci in range(n_chords):
            stay_val = dp[wi - 1, ci] + stay_bonus
            if stay_val >= prev_best_val:
                dp[wi, ci] = stay_val + scores[wi, ci]
                back[wi, ci] = ci
            else:
                dp[wi, ci] = prev_best_val + scores[wi, ci]
                back[wi, ci] = prev_best_idx

    path = [0] * n_win
    path[-1] = int(np.argmax(dp[-1]))
    for wi in range(n_win - 2, -1, -1):
        path[wi] = int(back[wi + 1, path[wi + 1]])

    # Merge consecutive identical chords
    chords_out = []
    for wi, ci in enumerate(path):
        bar, beat_in_bar, t0, t1 = windows[wi]
        sym = labels[ci]
        r = roots[ci]
        q = qualities[ci]
        b_pc = bass_roots[wi]
        if chords_out and chords_out[-1]["symbol"] == sym:
            chords_out[-1]["end_s"] = round(t1, 3)
            chords_out[-1]["duration_beats"] = round(chords_out[-1]["duration_beats"] + step_beats, 2)
        else:
            chords_out.append({
                "bar": bar,
                "beat": beat_in_bar,
                "start_s": round(t0, 3),
                "end_s": round(t1, 3),
                "duration_beats": float(step_beats),
                "symbol": sym,
                "roman": to_roman(r, q, key_root),
                "bass_pc": PITCH_NAMES[b_pc],
                "confidence": round(float(scores[wi, ci]), 3),
            })

    # Find most common 4-chord progressions (loops)
    seq = [c["symbol"] for c in chords_out]
    four_grams = Counter(tuple(seq[i : i + 4]) for i in range(max(0, len(seq) - 3)))
    top_loops = [{"progression": list(k), "count": v} for k, v in four_grams.most_common(5)]

    result = {
        "bpm": round(bpm, 2),
        "estimated_key": key_str,
        "num_beats": int(len(beat_times)),
        "num_chord_events": len(chords_out),
        "top_4chord_loops": top_loops,
        "chords": chords_out,
    }
    with open(out_dir / "chords.json", "w") as f:
        json.dump(result, f, indent=2)
    return result


def clean_midi_instrument(inst: pretty_midi.Instrument, min_dur: float = 0.045, min_vel: int = 16) -> pretty_midi.Instrument:
    cleaned = pretty_midi.Instrument(program=inst.program, is_drum=inst.is_drum, name=inst.name)
    for n in inst.notes:
        dur = n.end - n.start
        if inst.is_drum:
            if n.velocity >= 12:
                cleaned.notes.append(pretty_midi.Note(n.velocity, n.pitch, n.start, max(n.end, n.start + 0.03)))
        else:
            if dur >= min_dur and n.velocity >= min_vel and 21 <= n.pitch <= 108:
                cleaned.notes.append(pretty_midi.Note(n.velocity, n.pitch, n.start, n.end))
    cleaned.notes.sort(key=lambda x: (x.start, x.pitch))
    return cleaned


def summarize_midi(pm: pretty_midi.PrettyMIDI) -> list[dict]:
    summary = []
    for inst in pm.instruments:
        if not inst.notes:
            continue
        pitches = [n.pitch for n in inst.notes]
        prog_name = "Drums" if inst.is_drum else pretty_midi.program_to_instrument_name(inst.program)
        summary.append({
            "name": inst.name or prog_name,
            "gm_program": inst.program,
            "gm_name": prog_name,
            "is_drum": inst.is_drum,
            "note_count": len(inst.notes),
            "pitch_range": [int(min(pitches)), int(max(pitches))],
            "pitch_names": [pretty_midi.note_number_to_name(int(min(pitches))), pretty_midi.note_number_to_name(int(max(pitches)))],
        })
    return summary


def run_yourmt3(model, wav_path: Path, out_mid: Path) -> pretty_midi.PrettyMIDI:
    if out_mid.exists() and out_mid.stat().st_size > 100:
        print(f"    (using cached {out_mid.name})")
        return pretty_midi.PrettyMIDI(str(out_mid))
    audio, sr = librosa.load(str(wav_path), sr=16000, mono=True)
    res = model.transcribe(audio, sr=sr)
    if hasattr(res, "save"):
        res.save(str(out_mid))
        return pretty_midi.PrettyMIDI(str(out_mid))
    res.write(str(out_mid))
    return res


_TRANSKUN_MODEL = None


def get_transkun_model(device: str = "cpu"):
    global _TRANSKUN_MODEL
    if _TRANSKUN_MODEL is not None:
        return _TRANSKUN_MODEL
    import transkun
    import moduleconf
    pkg_dir = Path(transkun.__file__).parent
    conf_path = str(pkg_dir / "pretrained" / "2.0.conf")
    weight_path = str(pkg_dir / "pretrained" / "2.0.pt")
    conf_manager = moduleconf.parseFromFile(conf_path)
    TransKun = conf_manager["Model"].module.TransKun
    conf = conf_manager["Model"].config
    checkpoint = torch.load(weight_path, map_location=device, weights_only=False)
    model = TransKun(conf=conf).to(device)
    state = checkpoint.get("best_state_dict", checkpoint.get("state_dict"))
    model.load_state_dict(state, strict=False)
    model.eval()
    _TRANSKUN_MODEL = model
    return model


def run_transkun(wav_path: Path, out_mid: Path, device: str = "cpu") -> pretty_midi.PrettyMIDI | None:
    if out_mid.exists() and out_mid.stat().st_size > 100:
        print(f"    (using cached {out_mid.name})")
        return pretty_midi.PrettyMIDI(str(out_mid))
    try:
        from transkun.Data import writeMidi
        import soxr
        model = get_transkun_model(device=device)
        audio, fs = sf.read(str(wav_path), dtype="float32")
        if audio.ndim == 1:
            audio = np.stack([audio, audio], axis=-1)
        if fs != model.fs:
            audio = soxr.resample(audio, fs, model.fs)
        x = torch.from_numpy(audio).to(device)
        with torch.no_grad():
            notes_est = model.transcribe(x, stepInSecond=None, segmentSizeInSecond=None, discardSecondHalf=False)
        out_midi = writeMidi(notes_est)
        out_midi.write(str(out_mid))
        return pretty_midi.PrettyMIDI(str(out_mid))
    except Exception as e:
        print(f"Transkun failed on {wav_path.name}: {e}")
        return None


# ---------- Clean Custom Synth Renderer (MIDI -> Preview Stems) ----------
def synth_note_rhodes(freq: float, dur: float, sr: int, vel: float) -> np.ndarray:
    n = int((dur + 0.35) * sr)
    t = np.arange(n) / sr
    # Classic FM electric piano tine + warm body
    mod = np.sin(2 * np.pi * (freq * 1.0) * t) * (1.8 * np.exp(-t * 8.0))
    tine = 0.25 * np.sin(2 * np.pi * (freq * 7.0) * t) * np.exp(-t * 18.0)
    body = np.sin(2 * np.pi * freq * t + mod) + 0.22 * np.sin(2 * np.pi * freq * 2.0 * t) * np.exp(-t * 4.5)
    sig = body + tine
    # Attack + sustain + release envelope
    att = min(int(0.008 * sr), n)
    env = np.exp(-t * 1.4)
    env[:att] *= np.linspace(0, 1, att)
    rel_start = min(int(dur * sr), n)
    if rel_start < n:
        env[rel_start:] *= np.exp(-np.arange(n - rel_start) / (0.09 * sr))
    return (sig * env * vel * 0.16).astype(np.float32)


def synth_note_pad(freq: float, dur: float, sr: int, vel: float) -> np.ndarray:
    n = int((dur + 0.45) * sr)
    t = np.arange(n) / sr
    # Warm detuned analog pad (fundamental + slightly detuned + soft 2nd/3rd)
    sig = (
        0.55 * np.sin(2 * np.pi * freq * t)
        + 0.35 * np.sin(2 * np.pi * (freq * 1.003) * t)
        + 0.35 * np.sin(2 * np.pi * (freq * 0.997) * t)
        + 0.15 * np.sin(2 * np.pi * (freq * 2.0) * t)
    )
    att = min(int(0.06 * sr), n)
    env = np.ones(n)
    env[:att] = np.linspace(0, 1, att)
    rel_start = min(int(dur * sr), n)
    if rel_start < n:
        env[rel_start:] = np.exp(-np.arange(n - rel_start) / (0.15 * sr))
    return (sig * env * vel * 0.12).astype(np.float32)


def synth_note_bass(freq: float, dur: float, sr: int, vel: float) -> np.ndarray:
    n = int((dur + 0.12) * sr)
    t = np.arange(n) / sr
    sig = 0.85 * np.sin(2 * np.pi * freq * t) + 0.35 * np.sin(2 * np.pi * 2 * freq * t) * np.exp(-t * 5.0)
    att = min(int(0.01 * sr), n)
    env = np.exp(-t * 1.8)
    env[:att] *= np.linspace(0, 1, att)
    rel_start = min(int(dur * sr), n)
    if rel_start < n:
        env[rel_start:] *= np.exp(-np.arange(n - rel_start) / (0.04 * sr))
    return (sig * env * vel * 0.32).astype(np.float32)


def synth_note_pluck(freq: float, dur: float, sr: int, vel: float) -> np.ndarray:
    n = int((dur + 0.25) * sr)
    t = np.arange(n) / sr
    sig = (
        0.7 * np.sin(2 * np.pi * freq * t)
        + 0.35 * np.sin(2 * np.pi * 2 * freq * t) * np.exp(-t * 7.0)
        + 0.18 * np.sin(2 * np.pi * 3 * freq * t) * np.exp(-t * 12.0)
    )
    att = min(int(0.004 * sr), n)
    env = np.exp(-t * 3.0)
    env[:att] *= np.linspace(0, 1, att)
    rel_start = min(int(dur * sr), n)
    if rel_start < n:
        env[rel_start:] *= np.exp(-np.arange(n - rel_start) / (0.06 * sr))
    return (sig * env * vel * 0.16).astype(np.float32)


def synth_drum_hit(pitch: int, sr: int, vel: float) -> np.ndarray:
    rng = np.random.default_rng(pitch)
    if pitch in (35, 36):  # Kick
        n = int(0.22 * sr)
        t = np.arange(n) / sr
        f = 52 + 110 * np.exp(-t * 35.0)
        phase = 2 * np.pi * np.cumsum(f) / sr
        return (np.sin(phase) * np.exp(-t * 14.0) * vel * 0.45).astype(np.float32)
    elif pitch in (38, 39, 40):  # Snare / Clap
        n = int(0.18 * sr)
        t = np.arange(n) / sr
        noise = rng.standard_normal(n) * np.exp(-t * 22.0)
        tone = np.sin(2 * np.pi * 190 * t) * np.exp(-t * 28.0)
        return ((0.65 * noise + 0.35 * tone) * vel * 0.28).astype(np.float32)
    else:  # Hi-hat / perc
        n = int(0.07 * sr)
        t = np.arange(n) / sr
        noise = rng.standard_normal(n)
        # Crude high-pass via diff
        hp = np.diff(noise, prepend=0)
        return (hp * np.exp(-t * 48.0) * vel * 0.14).astype(np.float32)


def render_midi_to_stems(pm: pretty_midi.PrettyMIDI, render_dir: Path, sr: int = 22050):
    render_dir.mkdir(parents=True, exist_ok=True)
    end_time = pm.get_end_time() + 1.0
    total_samples = int(end_time * sr)
    mix = np.zeros(total_samples, dtype=np.float32)
    rendered_files = []

    for idx, inst in enumerate(pm.instruments):
        if not inst.notes:
            continue
        buf = np.zeros(total_samples, dtype=np.float32)
        name_low = (inst.name or "").lower()
        prog = inst.program
        for note in inst.notes:
            s0 = int(note.start * sr)
            if s0 >= total_samples:
                continue
            vel = max(0.05, min(1.0, note.velocity / 127.0))
            if inst.is_drum:
                chunk = synth_drum_hit(note.pitch, sr, vel)
            else:
                freq = float(librosa.midi_to_hz(note.pitch))
                dur = max(0.04, note.end - note.start)
                if "bass" in name_low or (32 <= prog <= 39):
                    chunk = synth_note_bass(freq, dur, sr, vel)
                elif "guitar" in name_low or (24 <= prog <= 31):
                    chunk = synth_note_pluck(freq, dur, sr, vel)
                elif "pad" in name_low or "string" in name_low or (40 <= prog <= 55) or (88 <= prog <= 95):
                    chunk = synth_note_pad(freq, dur, sr, vel)
                else:
                    chunk = synth_note_rhodes(freq, dur, sr, vel)
            s1 = min(total_samples, s0 + len(chunk))
            buf[s0:s1] += chunk[: s1 - s0]

        peak = float(np.max(np.abs(buf)))
        if peak > 0.95:
            buf = buf / peak * 0.95
        safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in (inst.name or f"track_{idx}"))
        wav_out = render_dir / f"{idx:02d}_{safe_name}.wav"
        sf.write(wav_out, buf, sr)
        rendered_files.append(str(wav_out))
        mix += buf

    mix_peak = float(np.max(np.abs(mix)))
    if mix_peak > 0.95:
        mix = mix / mix_peak * 0.95
    mix_out = render_dir / "rendered_mix.wav"
    sf.write(mix_out, mix, sr)
    return rendered_files, str(mix_out)


def process_track(track_name: str, mt3_model, device: str):
    out_dir = OUTPUT_DIR / track_name
    stems_dir = out_dir / "stems"
    midi_dir = out_dir / "midi"
    render_dir = out_dir / "rendered_stems"
    midi_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n================ TRANSCRIBING: {track_name} ================")
    t0 = time.time()

    sep_meta = {}
    sep_json = out_dir / "separation_report.json"
    if sep_json.exists():
        sep_meta = json.loads(sep_json.read_text()).get("stems", {})

    # 1. Beats & Chords
    chords_info = extract_beats_and_chords(stems_dir, out_dir, sep_meta)
    print(f"Beats & Chords: BPM={chords_info['bpm']}, Key={chords_info['estimated_key']}, Chords={chords_info['num_chord_events']}")

    midi_reports = {}

    # 2. Multi-instrument YourMT3+ on key stems (especially 'other' to test instrument untangling!)
    mt3_targets = [
        ("other", "other_yourmt3.mid", True),
        ("harmonic_bed", "harmonic_bed_yourmt3.mid", True),
        ("bass", "bass_yourmt3.mid", False),
        ("drums", "drums_yourmt3.mid", False),
        ("guitar", "guitar_yourmt3.mid", False),
        ("piano", "piano_yourmt3.mid", True),
    ]
    loaded_midis: dict[str, pretty_midi.PrettyMIDI] = {}
    for base_key, mid_name, prefer_dry in mt3_targets:
        if prefer_dry:
            wav_p, used_key, rms = pick_best_stem_wav(stems_dir, base_key, sep_meta)
        else:
            wav_p = stems_dir / f"{base_key}.wav"
            used_key = base_key
            rms = sep_meta.get(base_key, {}).get("rms_db", -20.0)
        if wav_p is None or not wav_p.exists():
            continue
        if rms < -46.0:
            print(f"Skipping quiet stem {base_key} ({rms} dBFS)")
            continue
        t_s = time.time()
        pm = run_yourmt3(mt3_model, wav_p, midi_dir / mid_name)
        loaded_midis[base_key] = pm
        midi_reports[mid_name] = {
            "source_wav": wav_p.name,
            "rms_db": rms,
            "time_s": round(time.time() - t_s, 1),
            "tracks": summarize_midi(pm),
        }
        print(f"  YourMT3+ [{used_key}] -> {len(midi_reports[mid_name]['tracks'])} tracks in {midi_reports[mid_name]['time_s']}s")

    # 3. Dedicated Transkun v2 on piano and other for comparison
    for base_key in ["piano", "other"]:
        wav_p, used_key, rms = pick_best_stem_wav(stems_dir, base_key, sep_meta)
        if wav_p is None or not wav_p.exists() or rms < -46.0:
            continue
        t_s = time.time()
        mid_name = f"{base_key}_transkun.mid"
        pm_t = run_transkun(wav_p, midi_dir / mid_name, device=device)
        if pm_t is not None:
            loaded_midis[f"{base_key}_transkun"] = pm_t
            midi_reports[mid_name] = {
                "source_wav": wav_p.name,
                "rms_db": rms,
                "time_s": round(time.time() - t_s, 1),
                "tracks": summarize_midi(pm_t),
            }
            print(f"  Transkun [{used_key}] -> {midi_reports[mid_name]['tracks']} in {midi_reports[mid_name]['time_s']}s")

    # 4. Assemble Master Multi-Track DAW-ready MIDI
    master = pretty_midi.PrettyMIDI(initial_tempo=chords_info["bpm"])

    # Drums from drums_yourmt3
    if "drums" in loaded_midis:
        drum_inst = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
        for inst in loaded_midis["drums"].instruments:
            if inst.is_drum:
                drum_inst.notes.extend(inst.notes)
        drum_inst = clean_midi_instrument(drum_inst)
        if drum_inst.notes:
            master.instruments.append(drum_inst)

    # Bass from bass_yourmt3 (keep lowest/bass-range notes)
    if "bass" in loaded_midis:
        bass_inst = pretty_midi.Instrument(program=33, is_drum=False, name="Bass")
        for inst in loaded_midis["bass"].instruments:
            if not inst.is_drum:
                for n in inst.notes:
                    if n.pitch <= 64:
                        bass_inst.notes.append(n)
        bass_inst = clean_midi_instrument(bass_inst, min_dur=0.05)
        if bass_inst.notes:
            master.instruments.append(bass_inst)

    # Piano from Transkun (prefer Transkun for piano stem if present, else YourMT3+)
    if "piano_transkun" in loaded_midis:
        p_inst = pretty_midi.Instrument(program=4, is_drum=False, name="Piano_Keys_Transkun")
        for inst in loaded_midis["piano_transkun"].instruments:
            p_inst.notes.extend(inst.notes)
        p_inst = clean_midi_instrument(p_inst)
        if p_inst.notes:
            master.instruments.append(p_inst)
    elif "piano" in loaded_midis:
        for inst in loaded_midis["piano"].instruments:
            if not inst.is_drum:
                c = clean_midi_instrument(inst)
                c.name = f"Piano_{pretty_midi.program_to_instrument_name(inst.program)}"
                if len(c.notes) >= 5:
                    master.instruments.append(c)

    # Guitar from guitar_yourmt3
    if "guitar" in loaded_midis:
        g_inst = pretty_midi.Instrument(program=27, is_drum=False, name="Guitar")
        for inst in loaded_midis["guitar"].instruments:
            if not inst.is_drum:
                g_inst.notes.extend(inst.notes)
        g_inst = clean_midi_instrument(g_inst)
        if len(g_inst.notes) >= 5:
            master.instruments.append(g_inst)

    # Disentangled 'Other' tracks from YourMT3+ (THE key multi-instrument test!)
    if "other" in loaded_midis:
        for inst in loaded_midis["other"].instruments:
            if inst.is_drum:
                continue
            c = clean_midi_instrument(inst)
            if len(c.notes) >= 8:
                gm_name = pretty_midi.program_to_instrument_name(inst.program)
                c.name = f"Other_{gm_name}"
                master.instruments.append(c)

    master_path = out_dir / f"{track_name}_full_multitrack.mid"
    master.write(str(master_path))

    # 5. Render MIDI back to individual preview WAV stems + mix
    rendered_files, mix_wav = render_midi_to_stems(master, render_dir)

    report = {
        "track": track_name,
        "total_transcribe_time_s": round(time.time() - t0, 1),
        "bpm": chords_info["bpm"],
        "estimated_key": chords_info["estimated_key"],
        "top_4chord_loops": chords_info["top_4chord_loops"],
        "midi_extractions": midi_reports,
        "master_multitrack_midi": str(master_path),
        "master_tracks": summarize_midi(master),
        "rendered_stems": rendered_files,
        "rendered_mix": mix_wav,
    }
    with open(out_dir / "pipeline_report.json", "w") as f:
        json.dump(report, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"Done {track_name}! Master MIDI tracks: {len(report['master_tracks'])} -> {master_path}")
    return report


if __name__ == "__main__":
    import mt3_infer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading YourMT3+ on device={device} ...")
    # Note: YourMT3+ uses some ops that may prefer cpu on MPS if unsupported; fall back cleanly
    try:
        mt3_model = mt3_infer.load_model("yourmt3", device=device)
    except Exception as e:
        print(f"MPS load failed ({e}), falling back to CPU for YourMT3+")
        device = "cpu"
        mt3_model = mt3_infer.load_model("yourmt3", device="cpu")

    tracks = sys.argv[1:] if len(sys.argv) > 1 else ["on_the_level", "i_wouldve_stayed"]
    for tr in tracks:
        process_track(tr, mt3_model, device=device)
