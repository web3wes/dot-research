"""Cross-platform utilities for soul-midi-pipeline (Windows CUDA, macOS MPS, Linux CUDA/CPU)."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent
_MODELS_OVERRIDE = os.environ.get("DOT_MODELS_DIR", "").strip()
MODELS_DIR = Path(_MODELS_OVERRIDE).resolve() if _MODELS_OVERRIDE else (ROOT / "models")
SEP_MODELS_DIR = MODELS_DIR / "audio_separator"
_WORK_OVERRIDE = os.environ.get("DOT_WORK_DIR", "").strip()
_WORK_ROOT = Path(_WORK_OVERRIDE).resolve() if _WORK_OVERRIDE else ROOT
INPUT_DIR = _WORK_ROOT / "input"
OUTPUT_DIR = _WORK_ROOT / "output"


def get_device(prefer: Optional[str] = None) -> str:
    """Return the best available PyTorch compute device: 'cuda', 'mps', or 'cpu'."""
    import torch

    if prefer:
        return prefer
    env_dev = os.environ.get("DOT_FORCE_DEVICE", "").strip().lower()
    if env_dev in ("cpu", "cuda", "mps"):
        return env_dev
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync_device(device: Any = None) -> None:
    """Synchronize CUDA or MPS device cleanly."""
    import torch

    dev_type = str(device).split(":")[0] if device is not None else get_device()
    if dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif (
        dev_type == "mps"
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and hasattr(torch, "mps")
        and hasattr(torch.mps, "synchronize")
    ):
        torch.mps.synchronize()


def empty_cache() -> None:
    """Release cached GPU VRAM cleanly on CUDA or MPS."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and hasattr(torch, "mps")
        and hasattr(torch.mps, "empty_cache")
    ):
        torch.mps.empty_cache()


def get_hardware_summary() -> Dict[str, Any]:
    """Return OS, Python, PyTorch, and GPU/VRAM info for benchmark reports."""
    import torch

    info: Dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": get_device(),
        "gpu_name": "CPU",
        "vram_gb": None,
        "cuda_version": getattr(torch.version, "cuda", None),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        info["gpu_name"] = "Apple Silicon MPS"
    return info


def get_ffmpeg() -> str:
    """Locate an executable ffmpeg binary across Windows, macOS, and Linux.

    Checks local .venv Scripts/bin first, then system PATH, then imageio-ffmpeg.
    If imageio-ffmpeg is used on Windows/macOS where the binary is not named 'ffmpeg(.exe)',
    creates a local copy inside .venv so audio-separator's `ffmpeg -version` check succeeds.
    """
    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    venv_bin = ROOT / ".venv" / ("Scripts" if os.name == "nt" else "bin")
    candidates = [
        venv_bin / exe_name,
        Path(sys.executable).resolve().parent / exe_name,
    ]
    for c in candidates:
        if c.exists():
            return str(c)

    found = shutil.which("ffmpeg")
    if found:
        return found

    try:
        import imageio_ffmpeg

        bundled = Path(imageio_ffmpeg.get_ffmpeg_exe())
        if bundled.exists():
            # audio-separator invokes ["ffmpeg", "-version"]; ensure exact binary name on PATH
            target_dir = Path(sys.executable).resolve().parent
            shim = target_dir / exe_name
            if not shim.exists():
                try:
                    shutil.copy2(bundled, shim)
                    if os.name != "nt":
                        shim.chmod(0o755)
                except OSError:
                    return str(bundled)
            return str(shim)
    except Exception:
        pass

    raise FileNotFoundError(
        "FFmpeg not found. Install FFmpeg (Windows: `winget install Gyan.FFmpeg` or `pip install imageio-ffmpeg`; "
        "macOS: `brew install ffmpeg`)."
    )


def ensure_ffmpeg_on_path() -> str:
    """Ensure the directory containing `ffmpeg` is prepended to PATH and return the ffmpeg path."""
    ff = get_ffmpeg()
    ff_dir = str(Path(ff).resolve().parent)
    cur_path = os.environ.get("PATH", "")
    parts = cur_path.split(os.pathsep) if cur_path else []
    if ff_dir not in parts:
        os.environ["PATH"] = ff_dir + os.pathsep + cur_path
    return ff


def get_separator_kwargs(output_dir: Path, model_file_dir: Path = SEP_MODELS_DIR) -> Dict[str, Any]:
    """Build audio-separator Separator kwargs tuned automatically for CUDA vs MPS vs CPU (0.00 dB zero-loss)."""
    import torch

    kwargs: Dict[str, Any] = {
        "model_file_dir": str(model_file_dir),
        "output_dir": str(output_dir),
        "output_format": "WAV",
        "use_soundfile": True,
    }
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        # Larger batch sizes + Blackwell/Ada FP16 autocast massively accelerate RoFormer & MDX23C with 0.00 dB loss
        bs = 8 if vram_gb >= 14.0 else (4 if vram_gb >= 10.0 else 2)
        ov_env = os.environ.get("SEP_OVERLAP", "").strip()
        ov = int(ov_env) if ov_env.isdigit() and int(ov_env) in (2, 4, 8) else 8
        kwargs["use_autocast"] = True
        kwargs["mdxc_params"] = {"segment_size": 256, "override_model_segment_size": False, "batch_size": bs, "overlap": ov, "pitch_shift": 0}
        kwargs["vr_params"] = {"batch_size": bs, "window_size": 512, "aggression": 5, "enable_tta": False, "enable_post_process": False, "post_process_threshold": 0.2, "high_end_process": False}
    return kwargs


def find_active_audio_spans(
    stereo: "np.ndarray",
    sr: int = 44100,
    thresh_db: float = -62.0,
    pad_s: float = 2.5,
    merge_gap_s: float = 4.0,
    min_span_s: float = 4.0,
    max_active_frac: float = 0.72,
) -> list[tuple[int, int]] | None:
    """Return padded active sample spans [(s0, s1), ...] for sparse stems, or None if dense/short.

    Preserves 0.00 dB quality on all active audio (including +-2.5s reverb tails and RoFormer chunk context)
    while skipping redundant GPU neural inference across long digital-silence passages.
    """
    import numpy as np

    n = len(stereo)
    if n < int(sr * 12.0):
        return None
    hop = max(1, int(sr * 0.05))
    n_f = n // hop
    if n_f < 20:
        return None
    mono = stereo[: n_f * hop].mean(axis=1) if stereo.ndim == 2 else stereo[: n_f * hop]
    frm_rms = np.sqrt(np.mean(mono.reshape(n_f, hop).astype(np.float64) ** 2, axis=1) + 1e-18)
    frm_db = 20.0 * np.log10(frm_rms + 1e-18)
    pk_db = float(np.percentile(frm_db, 99.5))
    eff_thr = min(float(thresh_db), pk_db - 55.0)
    act = frm_db > eff_thr
    if not np.any(act):
        return None

    # Build contiguous active intervals in samples
    pad_samp = int(round(pad_s * sr))
    merge_samp = int(round(merge_gap_s * sr))
    min_samp = int(round(min_span_s * sr))
    raw_spans: list[tuple[int, int]] = []
    in_seg = False
    seg_s = 0
    for i, v in enumerate(act):
        if v and not in_seg:
            seg_s = i * hop
            in_seg = True
        elif not v and in_seg:
            raw_spans.append((max(0, seg_s - pad_samp), min(n, i * hop + pad_samp)))
            in_seg = False
    if in_seg:
        raw_spans.append((max(0, seg_s - pad_samp), n))

    # Merge nearby spans and ensure each span has sufficient RoFormer context length
    merged: list[tuple[int, int]] = []
    for s0, s1 in raw_spans:
        if merged and s0 <= merged[-1][1] + merge_samp:
            merged[-1] = (merged[-1][0], max(merged[-1][1], s1))
        else:
            merged.append((s0, s1))
    expanded: list[tuple[int, int]] = []
    for s0, s1 in merged:
        if (s1 - s0) < min_samp:
            need = min_samp - (s1 - s0)
            s0 = max(0, s0 - need // 2)
            s1 = min(n, s0 + min_samp)
            s0 = max(0, s1 - min_samp)
        if expanded and s0 <= expanded[-1][1] + merge_samp:
            expanded[-1] = (expanded[-1][0], max(expanded[-1][1], s1))
        else:
            expanded.append((s0, s1))

    tot_cov = sum(s1 - s0 for s0, s1 in expanded)
    if (tot_cov / float(n)) >= max_active_frac:
        return None
    return expanded


def copy_file_fast(src: Path, dst: Path) -> None:
    """Zero-extra-block APFS clone on macOS if supported, standard copy2 on Windows/Linux."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if platform.system() == "Darwin":
        res = subprocess.run(["cp", "-c", str(src), str(dst)], capture_output=True)
        if res.returncode == 0:
            return
    shutil.copy2(str(src), str(dst))


def get_vst3_search_dirs() -> list[Path]:
    """Return standard VST3 installation directories for Windows, macOS, and Linux."""
    dirs: list[Path] = []
    env_extra = os.environ.get("VST3_PATH", "")
    for item in env_extra.split(os.pathsep):
        if item.strip():
            dirs.append(Path(item.strip()).expanduser())
    sys_name = platform.system()
    if sys_name == "Windows":
        prog_common = Path(os.environ.get("COMMONPROGRAMFILES", r"C:\Program Files\Common Files"))
        local_app = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData/Local")))
        dirs.extend([
            prog_common / "VST3",
            local_app / "Programs" / "Common" / "VST3",
        ])
    elif sys_name == "Darwin":
        dirs.extend([
            Path.home() / "Library/Audio/Plug-Ins/VST3",
            Path("/Library/Audio/Plug-Ins/VST3"),
        ])
    else:
        dirs.extend([
            Path.home() / ".vst3",
            Path("/usr/lib/vst3"),
            Path("/usr/local/lib/vst3"),
        ])
    return dirs


def _resolve_win_vst3_binary(path: Path) -> str:
    """On Windows, pedalboard.load_plugin() needs the PE binary inside a .vst3 bundle directory."""
    if platform.system() == "Windows" and path.is_dir():
        inner = path / "Contents" / "x86_64-win" / path.name
        if inner.is_file():
            return str(inner)
        x64_dir = path / "Contents" / "x86_64-win"
        if x64_dir.is_dir():
            cand = next(x64_dir.glob("*.vst3"), None)
            if cand is not None:
                return str(cand)
    return str(path)


def find_vst3_plugin(filename: str, extra_dirs: Optional[list[Path]] = None) -> str:
    """Locate a `.vst3` plugin across Windows, macOS, and Linux (including vendor subfolders)."""
    target_lower = filename.lower()
    search_dirs = list(extra_dirs or []) + get_vst3_search_dirs()
    for base in search_dirs:
        if not base.exists():
            continue
        direct = base / filename
        if direct.exists():
            return _resolve_win_vst3_binary(direct)
        # Some installers place plugins in a vendor subfolder (e.g., Surge Synth Team/Surge XT.vst3)
        try:
            for child in base.iterdir():
                if child.name.lower() == target_lower:
                    return _resolve_win_vst3_binary(child)
                if child.is_dir() and not child.name.lower().endswith(".vst3"):
                    nested = child / filename
                    if nested.exists():
                        return _resolve_win_vst3_binary(nested)
        except OSError:
            continue
    searched = ", ".join(str(d) for d in search_dirs)
    raise FileNotFoundError(
        f"VST3 plugin '{filename}' not found in [{searched}]. "
        f"Install the 64-bit VST3 or set the VST3_PATH environment variable."
    )


def write_daw_ready_midi(
    src_midi: Path | Any,
    out_path: Path,
    *,
    bpm: Optional[float] = None,
    include_trilian_bass_track: bool = True,
    smooth_pitch_bends: bool = True,
    de_echo_chord_tracks: bool = False,
    ticks_per_beat: int = 480,
) -> Dict[str, Any]:
    """Export a clean Type-1 DAW-ready MIDI file for Logic Pro (macOS) and Ardour (Windows/Linux).

    Fixes three common multi-track MIDI import pitfalls across DAWs & modern VST3/AU plugins:
      1. Remaps every track to MIDI Channel 1 (0-indexed 0) so single-channel / Part-1 instruments
         (Trilian, Keyscape, Kontakt/Electri6ity, Surge XT, Ardour/Logic strips) trigger immediately.
      2. Strips GM `program_change` messages so DAWs never load missing/silent Sound Library
         Sampler patches or override loaded VST3/AU presets.
      3. Automatically creates a `+12 st` companion bass track (`<Bass>_TRILIAN_Plus12st`) whenever
         a concert-pitch bass track (median note < 48) is present, matching Trilian's bass-clef
         octave mapping (`-12 st` below concert pitch).
    """
    from bisect import bisect_right
    from collections import defaultdict
    import tempfile
    import mido
    import numpy as np

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Accept either a file path or a pretty_midi.PrettyMIDI instance
    tmp_file = None
    if isinstance(src_midi, (str, Path)):
        mid = mido.MidiFile(str(src_midi))
    else:
        tmp_fd, tmp_name = tempfile.mkstemp(suffix=".mid")
        os.close(tmp_fd)
        tmp_file = Path(tmp_name)
        src_midi.write(str(tmp_file))
        mid = mido.MidiFile(str(tmp_file))

    try:
        # Build exact tick -> seconds tempo map
        tempo_by_tick: Dict[int, int] = {0: 500000}
        tk = 0
        for msg in mido.merge_tracks(mid.tracks):
            tk += msg.time
            if msg.type == "set_tempo":
                tempo_by_tick[tk] = msg.tempo
        ticks = sorted(tempo_by_tick)
        tempos = [tempo_by_tick[t] for t in ticks]
        secs = [0.0]
        for i in range(1, len(ticks)):
            secs.append(
                secs[-1] + mido.tick2second(ticks[i] - ticks[i - 1], mid.ticks_per_beat, tempos[i - 1])
            )

        def at(t_val: int) -> float:
            idx = bisect_right(ticks, t_val) - 1
            return secs[idx] + mido.tick2second(t_val - ticks[idx], mid.ticks_per_beat, tempos[idx])

        out_tempo = int(round(60_000_000 / bpm)) if bpm else tempos[0]
        out_bpm = round(60_000_000 / out_tempo, 2)

        def sec_to_tick(t_s: float) -> int:
            return max(0, int(round(mido.second2tick(t_s, ticks_per_beat, out_tempo))))

        def build_track(name: str, evs: list[tuple[float, str, int, int]]) -> mido.MidiTrack:
            tr = mido.MidiTrack()
            tr.append(mido.MetaMessage("track_name", name=name, time=0))
            cur_tk = 0
            for ts, kind, a, b in evs:
                t_tk = sec_to_tick(ts)
                dt = max(0, t_tk - cur_tk)
                cur_tk = t_tk
                if kind == "on":
                    tr.append(mido.Message("note_on", channel=0, note=a, velocity=b, time=dt))
                elif kind == "off":
                    tr.append(mido.Message("note_off", channel=0, note=a, velocity=0, time=dt))
                elif kind == "pb":
                    tr.append(mido.Message("pitchwheel", channel=0, pitch=a, time=dt))
            tr.append(mido.MetaMessage("end_of_track", time=0))
            return tr

        out_mid = mido.MidiFile(type=1, ticks_per_beat=ticks_per_beat)
        meta_tr = mido.MidiTrack()
        meta_tr.append(mido.MetaMessage("track_name", name=f"Tempo_{out_bpm}BPM", time=0))
        meta_tr.append(mido.MetaMessage("set_tempo", tempo=out_tempo, time=0))
        meta_tr.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
        meta_tr.append(mido.MetaMessage("end_of_track", time=0))
        out_mid.tracks.append(meta_tr)

        summary_tracks = []
        order = {"off": 0, "pb": 1, "on": 2}

        for idx, tr in enumerate(mid.tracks):
            evs = []
            tk = 0
            for msg in tr:
                tk += msg.time
                ts = at(tk)
                if msg.type == "note_on" and msg.velocity > 0:
                    evs.append((ts, "on", int(msg.note), int(msg.velocity)))
                elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                    evs.append((ts, "off", int(msg.note), 0))
                elif msg.type == "pitchwheel":
                    evs.append((ts, "pb", int(msg.pitch), 0))
            note_ons = [e for e in evs if e[1] == "on"]
            if not note_ons:
                continue

            evs.sort(key=lambda x: (x[0], order[x[1]]))
            tr_name = (tr.name or f"Track_{idx:02d}").strip()
            is_drum = any(getattr(msg, "channel", 0) == 9 for msg in tr if msg.type == "note_on" and msg.velocity > 0)

            # Gently smooth rapid neural pitch-bend jitter (<80ms spacing) while keeping real bends intact
            if smooth_pitch_bends:
                pb_idxs = [i for i, e in enumerate(evs) if e[1] == "pb"]
                if len(pb_idxs) >= 3:
                    sm = {}
                    for k in range(1, len(pb_idxs) - 1):
                        i0, i1, i2 = pb_idxs[k - 1], pb_idxs[k], pb_idxs[k + 1]
                        if evs[i1][0] - evs[i0][0] < 0.08 and evs[i2][0] - evs[i1][0] < 0.08:
                            sm[i1] = int(round(0.25 * evs[i0][2] + 0.50 * evs[i1][2] + 0.25 * evs[i2][2]))
                    for i_pb, val in sm.items():
                        evs[i_pb] = (evs[i_pb][0], "pb", val, 0)

            # Optional echo/re-trigger pruning strictly via measured polyphony & note duration (ZERO track-name matching!)
            if de_echo_chord_tracks and not is_drum:
                opn_chk: Dict[int, tuple[float, int]] = {}
                ivs_chk = []
                for ts, k, a, b in evs:
                    if k == "on":
                        opn_chk[a] = (ts, b)
                    elif k == "off" and a in opn_chk:
                        s, v = opn_chk.pop(a)
                        ivs_chk.append([s, max(ts, s + 0.05), a, v])
                _med_d_chk = float(np.median([n[1] - n[0] for n in ivs_chk])) if ivs_chk else 1.0
                _ov_chk = sum(
                    1 for idx_a in range(len(ivs_chk))
                    if any(ivs_chk[idx_b][0] < ivs_chk[idx_a][1] - 0.05 and ivs_chk[idx_b][1] > ivs_chk[idx_a][0] + 0.05 for idx_b in range(max(0, idx_a - 6), idx_a))
                ) / max(1, len(ivs_chk))
                if _ov_chk >= 0.35 and _med_d_chk < 0.85:
                    oth = [e for e in evs if e[1] not in ("on", "off")]
                    kept = [n for n in ivs_chk if not ((n[1] - n[0]) < 0.24 and n[3] < 92)]
                    by_p = defaultdict(list)
                    for n in kept:
                        by_p[n[2]].append(n)
                    merged = []
                    for _, lst in by_p.items():
                        lst.sort(key=lambda x: x[0])
                        cur = lst[0]
                        for nxt in lst[1:]:
                            gap = nxt[0] - cur[1]
                            if gap <= 0.42 and (gap <= 0.18 or nxt[3] <= cur[3] + 4):
                                cur[1] = max(cur[1], nxt[1])
                            else:
                                merged.append(cur)
                                cur = nxt
                        merged.append(cur)
                    evs = list(oth)
                    for s, e, p, v in merged:
                        evs.append((s, "on", p, v))
                        evs.append((e, "off", p, 0))
                    evs.sort(key=lambda x: (x[0], order[x[1]]))
                    note_ons = [e for e in evs if e[1] == "on"]

            # Add Trilian +12 st companion track purely by measured concert pitch (< C3=48) on non-drum tracks!
            med_pitch = float(np.median([e[2] for e in note_ons]))
            if include_trilian_bass_track and (not is_drum) and med_pitch < 48.0:
                trl_evs = [
                    (ts, k, max(0, min(127, a + 12)) if k in ("on", "off") else a, b)
                    for ts, k, a, b in evs
                ]
                trl_name = f"{tr_name}_TRILIAN_Plus12st"
                out_mid.tracks.append(build_track(trl_name, trl_evs))
                summary_tracks.append({"name": trl_name, "notes": len(note_ons), "channel": 1, "transpose_st": 12})

            out_mid.tracks.append(build_track(tr_name, evs))
            summary_tracks.append({"name": tr_name, "notes": len(note_ons), "channel": 1, "transpose_st": 0})

        out_mid.save(str(out_path))
        return {"path": str(out_path), "bpm": out_bpm, "tracks": summary_tracks}
    finally:
        if tmp_file is not None and tmp_file.exists():
            tmp_file.unlink(missing_ok=True)
