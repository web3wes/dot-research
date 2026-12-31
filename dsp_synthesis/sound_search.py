# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2,<3", "mido>=1.3,<2", "soundfile>=0.13,<1", "pedalboard>=0.9.26,<1"]
# ///
"""Build measured patch catalogs and rank them against a MIDI part."""
import argparse
from bisect import bisect_right
from collections import defaultdict, deque
from dataclasses import dataclass
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mido
import numpy as np
import soundfile as sf


SCHEMA_VERSION = 2
BANDS = (20, 80, 160, 320, 640, 1280, 2560, 5120, 10240, 24000)
RATE = 44100
FRAME = 2048
HOP = 512
PREROLL_S = 0.25
ATTACK_WINDOW_S = 0.06
PROBE_PITCHES = (36, 42, 48, 54, 60, 66, 72, 78, 84)
PROBE_VELOCITIES = (60, 100)
PROBE_GATES = (0.22, 1.0)

# Role-based soft acoustic priors: (min, max) ranges with zero penalty inside the range.
ROLE_PRIORS = {
    "bass": {
        "tags": {"bass", "sub"},
        "brightness": (0.0, 0.04),
        "stereo_side_share": (0.0, 0.15),
        "attack_s": (0.0, 0.05),
    },
    "lead": {
        "tags": {"lead", "synth", "solo"},
        "brightness": (0.01, 0.35),
        "attack_s": (0.0, 0.06),
    },
    "chord": {
        "tags": {"chord", "keys", "key", "polysynth", "stab", "ep"},
        "brightness": (0.0, 0.18),
        "attack_s": (0.0, 0.08),
        "require_poly": True,
    },
    "key": {
        "tags": {"key", "keys", "chord", "piano", "ep", "organ"},
        "brightness": (0.0, 0.22),
        "attack_s": (0.0, 0.05),
        "require_poly": True,
    },
    "pluck": {
        "tags": {"pluck", "guitar", "lead", "arp", "key", "bell", "stab"},
        "attack_s": (0.0, 0.03),
        "tail_s": (0.0, 0.55),
    },
    "guitar": {
        "tags": {"guitar", "pluck", "clean", "fuzz", "lead", "chord"},
        "attack_s": (0.0, 0.035),
    },
    "strings": {
        "tags": {"strings", "violin", "pad", "bowed", "orchestral", "lead"},
        "attack_s": (0.02, 2.0),
    },
    "pad": {
        "tags": {"pad", "wash", "strings", "atmos", "ambient", "organ"},
        "attack_s": (0.035, 2.0),
        "tail_s": (0.35, 10.0),
        "stereo_side_share": (0.04, 1.0),
        "require_poly": True,
    },
    "arp": {
        "tags": {"arp", "pluck", "lead", "seq"},
        "attack_s": (0.0, 0.03),
        "tail_s": (0.0, 0.35),
    },
}


@dataclass(frozen=True)
class Note:
    start: float
    end: float
    pitch: int
    velocity: int


def midi_tracks(path):
    midi = mido.MidiFile(path)
    if midi.type == 2 or midi.ticks_per_beat <= 0:
        raise ValueError("Expected synchronous MIDI with a ticks-per-beat time base")

    tempo_by_tick = {0: 500000}
    tick = 0
    for msg in mido.merge_tracks(midi.tracks):
        tick += msg.time
        if msg.type == "set_tempo":
            tempo_by_tick[tick] = msg.tempo
    ticks = sorted(tempo_by_tick)
    tempos = [tempo_by_tick[t] for t in ticks]
    seconds = [0.0]
    for index in range(1, len(ticks)):
        seconds.append(seconds[-1] + mido.tick2second(
            ticks[index] - ticks[index - 1], midi.ticks_per_beat, tempos[index - 1]))

    def at(tick):
        index = bisect_right(ticks, tick) - 1
        return seconds[index] + mido.tick2second(
            tick - ticks[index], midi.ticks_per_beat, tempos[index])

    result = {}
    for index, track in enumerate(midi.tracks):
        tick = 0
        pending = defaultdict(deque)
        notes = []
        for msg in track:
            tick += msg.time
            if msg.type not in {"note_on", "note_off"} or msg.channel == 9:
                continue
            previous = pending[msg.channel, msg.note]
            if msg.type == "note_on" and msg.velocity:
                previous.append((at(tick), msg.velocity))
            elif previous:
                start, velocity = previous.popleft()
                end = at(tick)
                if end > start:
                    notes.append(Note(start, end, msg.note, velocity))
        if notes:
            result[index] = (track.name or f"Track {index}", sorted(notes, key=lambda n: (n.start, n.pitch)))
    return result


def spectrum(audio, rate, intervals=None, frame=FRAME, hop=HOP):
    if audio.shape[0] < frame:
        audio = np.pad(audio, ((0, frame - audio.shape[0]), (0, 0)))
    frames = np.lib.stride_tricks.sliding_window_view(audio, frame, axis=0)[::hop]
    centers = (np.arange(len(frames)) * hop + frame / 2) / rate
    if intervals is not None:
        active = np.zeros(len(centers), dtype=bool)
        max_gap = frame / (2 * rate)
        for start, end in intervals:
            if end <= start:
                continue
            first, last = np.searchsorted(centers, (start, end))
            if first < last:
                active[first:last] = True
            elif len(centers):
                mid = (start + end) / 2
                idx = min(first, len(centers) - 1)
                if idx > 0 and abs(centers[idx - 1] - mid) < abs(centers[idx] - mid):
                    idx -= 1
                if abs(centers[idx] - mid) <= max_gap:
                    active[idx] = True
        frames, centers = frames[active], centers[active]
        if not len(frames):
            return centers, np.zeros((0, len(BANDS) - 1), dtype=float)
    win = np.hanning(frame)
    power = (np.abs(np.fft.rfft(frames * win, axis=-1)) ** 2).sum(axis=1)
    frequencies = np.fft.rfftfreq(frame, 1 / rate)
    bands = np.stack([
        power[:, (frequencies >= low) & (frequencies < high)].sum(axis=1)
        for low, high in zip(BANDS, BANDS[1:])
    ], axis=1)
    return centers, bands


def shares(power):
    power = np.asarray(power, dtype=float)
    total = float(np.sum(power))
    if total <= np.finfo(float).tiny:
        return np.zeros_like(power, dtype=float)
    return power / total


def describe_audio(audio, rate, gate):
    if gate <= 0:
        raise ValueError("Probe gate_s must be positive")
    # Remove any static DC offset before envelope/stereo measurements.
    ac = audio - np.mean(audio, axis=0, keepdims=True)
    centers, bands = spectrum(ac, rate)
    frame_power = bands.sum(axis=1)
    peak = float(frame_power.max()) if len(frame_power) else 0.0
    if peak <= 1e-12:
        raise ValueError("Probe produced silence")

    in_note = centers < gate
    if not in_note.any():
        in_note[0] = True
    audible_in_note = in_note & (frame_power >= peak * 1e-4)
    if not audible_in_note.any():
        audible_in_note = in_note

    # 1 ms power envelope for accurate attack rise time and -40 dB tail detection.
    step = max(1, rate // 1000)
    starts = np.arange(0, len(ac), step)
    counts = np.diff(np.append(starts, len(ac)))
    envelope = np.add.reduceat(np.mean(ac ** 2, axis=1), starts) / counts
    env_times = starts / rate
    in_note_env = envelope[env_times < gate]
    note_peak = float(in_note_env.max()) if len(in_note_env) else float(envelope.max())
    if note_peak <= 1e-12:
        note_peak = float(envelope.max())

    # True 10% -> 90% amplitude rise time (1% -> 81% power) within the note.
    t10_idx = np.flatnonzero(in_note_env >= note_peak * 0.01)
    t90_idx = np.flatnonzero(in_note_env >= note_peak * 0.81)
    if len(t10_idx) and len(t90_idx):
        attack_s = max(0.0, float((t90_idx[0] - t10_idx[0]) * step / rate))
    else:
        attack_s = float(np.argmax(in_note_env) * step / rate) if len(in_note_env) else 0.0

    # Tail measured at -40 dB (1e-4 power) relative to peak power.
    env_max = float(envelope.max())
    audible_env = envelope >= env_max * 1e-4
    tail_end = min((int(np.flatnonzero(audible_env)[-1]) + 1) * step, len(ac)) / rate
    tail_s = max(0.0, tail_end - gate)

    # Separate attack / sustain / tail spectra and phase energy weights.
    atk_cut = min(ATTACK_WINDOW_S, gate)
    atk_mask = (centers >= 0.0) & (centers < atk_cut)
    if not atk_mask.any():
        atk_mask[0] = True
    sus_mask = (centers >= atk_cut) & (centers < gate)
    tail_mask = (centers >= gate) & (centers < gate + max(tail_s, 0.05))

    e_atk = bands[atk_mask].sum(axis=0)
    e_sus = bands[sus_mask].sum(axis=0) if sus_mask.any() else np.zeros(len(BANDS) - 1)
    e_tail = bands[tail_mask].sum(axis=0) if tail_mask.any() else np.zeros(len(BANDS) - 1)
    phase_weights = shares(np.array([e_atk.sum(), e_sus.sum(), e_tail.sum()]))

    # Spectral flux across audible in-note frames.
    fractions = np.array([shares(frame) for frame in bands[audible_in_note]])
    motion = float(np.abs(np.diff(fractions, axis=0)).mean()) if len(fractions) > 1 else 0.0

    # Stereo side share and audible in-note RMS (dB) for relative pitch level drop.
    mid = ac.mean(axis=1)
    side = (ac[:, 0] - ac[:, -1]) / 2 if ac.shape[1] >= 2 else np.zeros_like(mid)
    denom = float(np.sum(mid ** 2 + side ** 2))
    side_share = float(np.sum(side ** 2) / denom) if denom > 0 else 0.0
    mean_note_power = float(bands[in_note].sum(axis=1).mean())
    rms_db = float(10.0 * np.log10(max(mean_note_power, 1e-18)))

    return {
        "bands": shares(bands[audible_in_note].sum(axis=0)).tolist(),
        "attack_bands": shares(e_atk).tolist(),
        "sustain_bands": shares(e_sus).tolist(),
        "tail_bands": shares(e_tail).tolist(),
        "phase_weights": [round(float(x), 5) for x in phase_weights],
        "attack_s": round(attack_s, 4),
        "tail_s": round(tail_s, 4),
        "tail_censored": bool(audible_env[-1]),
        "motion": round(motion, 5),
        "stereo_side_share": round(side_share, 4),
        "rms_db": round(rms_db, 2),
    }


def resolve(directory, path):
    candidate = Path(path).expanduser()
    direct = (directory / candidate).resolve()
    if direct.exists():
        if str(direct).lower().endswith(".vst3"):
            try:
                import vst_host as vh
                return vh.resolve_win_vst3_binary(direct)
            except Exception:
                pass
        return direct
    # Cross-platform fallback via vst_host for portable VST3 / Surge / TAL / Dexed paths
    try:
        import vst_host as vh
        s = str(path)
        if s.lower().endswith(".vst3"):
            hit = vh.find_vst3(Path(s).name)
            if hit:
                return hit
        if s.lower().endswith(".fxp"):
            return vh.resolve_surge_fxp(s)
        if s.lower().endswith(".noisemakerpreset"):
            return vh.resolve_tal_preset(s)
        if s.lower().endswith(".syx"):
            return vh.resolve_dexed_syx(s)
    except Exception:
        pass
    return direct


def load_catalog_file(path):
    import gzip
    p = Path(path)
    if not p.exists() and p.suffix == ".json" and p.with_suffix(".json.gz").exists():
        p = p.with_suffix(".json.gz")
    if p.suffix == ".gz" or p.name.endswith(".json.gz"):
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(p.read_text(encoding="utf-8"))


def apply_tal_preset(plugin, preset_path, *, strip_fx: bool = False):
    """Load a TAL-NoiseMaker XML .noisemakerpreset directly onto plugin parameters."""
    root = ET.parse(preset_path).getroot()
    prog = root.find("./programs/program")
    if prog is None:
        raise ValueError(f"Unrecognized TAL preset XML: {preset_path}")
    param_names = [k for k in plugin.parameters.keys() if k != "bypass"]
    attr_items = [(k, v) for k, v in prog.attrib.items() if k not in {"programname", "unknown"}]
    if len(attr_items) != len(param_names):
        raise ValueError(
            f"TAL preset parameter count mismatch ({len(attr_items)} vs {len(param_names)})")
    for param_name, (_, raw_str) in zip(param_names, attr_items):
        try:
            plugin.parameters[param_name].raw_value = float(raw_str)
        except (ValueError, RuntimeError):
            pass
    if strip_fx:
        for fk in ("chorus_1_enable", "chorus_2_enable", "reverb_wet", "delay_wet"):
            if fk in plugin.parameters:
                try:
                    plugin.parameters[fk].raw_value = 0.0
                except (ValueError, RuntimeError):
                    pass


def _set_dexed_param(plugin, names, value: float) -> None:
    for nm in (names if isinstance(names, (tuple, list)) else (names,)):
        if nm in plugin.parameters:
            plugin.parameters[nm].raw_value = float(value)
            return
    raise KeyError(f"Dexed parameter not found among {names}")


def apply_dx7_syx(plugin, syx_path, voice_idx=0):
    """Unpack a standard 32-voice Yamaha DX7 .syx bank entry onto Dexed VST3 parameters (v0.9 & v1.1+)."""
    data = Path(syx_path).read_bytes()
    if len(data) == 4104:
        v = data[6 + voice_idx * 128 : 6 + (voice_idx + 1) * 128]
    elif len(data) == 128:
        v = data
    else:
        raise ValueError(f"Unsupported DX7 SysEx length ({len(data)} bytes): {syx_path}")
    for k in range(6):
        op_num = 6 - k
        o = v[k * 17 : (k + 1) * 17]
        p = f"op{op_num}_"
        _set_dexed_param(plugin, (p + "eg_rate_1", p + "eg_rate1"), (o[0] & 0x7F) / 99.0)
        _set_dexed_param(plugin, (p + "eg_rate_2", p + "eg_rate2"), (o[1] & 0x7F) / 99.0)
        _set_dexed_param(plugin, (p + "eg_rate_3", p + "eg_rate3"), (o[2] & 0x7F) / 99.0)
        _set_dexed_param(plugin, (p + "eg_rate_4", p + "eg_rate4"), (o[3] & 0x7F) / 99.0)
        _set_dexed_param(plugin, (p + "eg_level_1", p + "eg_level1"), (o[4] & 0x7F) / 99.0)
        _set_dexed_param(plugin, (p + "eg_level_2", p + "eg_level2"), (o[5] & 0x7F) / 99.0)
        _set_dexed_param(plugin, (p + "eg_level_3", p + "eg_level3"), (o[6] & 0x7F) / 99.0)
        _set_dexed_param(plugin, (p + "eg_level_4", p + "eg_level4"), (o[7] & 0x7F) / 99.0)
        _set_dexed_param(plugin, (p + "break_point", p + "breakpoint"), (o[8] & 0x7F) / 99.0)
        _set_dexed_param(plugin, p + "l_scale_depth", (o[9] & 0x7F) / 99.0)
        _set_dexed_param(plugin, p + "r_scale_depth", (o[10] & 0x7F) / 99.0)
        _set_dexed_param(plugin, p + "l_key_scale", (o[11] & 0x03) / 3.0)
        _set_dexed_param(plugin, p + "r_key_scale", ((o[11] >> 2) & 0x03) / 3.0)
        _set_dexed_param(plugin, p + "rate_scaling", (o[12] & 0x07) / 7.0)
        _set_dexed_param(plugin, (p + "osc_detune", p + "detune"), ((o[12] >> 3) & 0x0F) / 14.0)
        _set_dexed_param(plugin, (p + "a_mod_sens", p + "amp_mode_sens"), (o[13] & 0x03) / 3.0)
        _set_dexed_param(plugin, p + "key_velocity", ((o[13] >> 2) & 0x07) / 7.0)
        _set_dexed_param(plugin, p + "output_level", (o[14] & 0x7F) / 99.0)
        _set_dexed_param(plugin, p + "mode", float(o[15] & 0x01))
        _set_dexed_param(plugin, (p + "f_coarse", p + "frequency_coarse"), ((o[15] >> 1) & 0x1F) / 31.0)
        _set_dexed_param(plugin, (p + "f_fine", p + "frequency_fine"), (o[16] & 0x7F) / 99.0)
        _set_dexed_param(plugin, p + "switch", 1.0)
    _set_dexed_param(plugin, ("pitch_eg_rate_1", "pitch_eg_rate1"), (v[102] & 0x7F) / 99.0)
    _set_dexed_param(plugin, ("pitch_eg_rate_2", "pitch_eg_rate2"), (v[103] & 0x7F) / 99.0)
    _set_dexed_param(plugin, ("pitch_eg_rate_3", "pitch_eg_rate3"), (v[104] & 0x7F) / 99.0)
    _set_dexed_param(plugin, ("pitch_eg_rate_4", "pitch_eg_rate4"), (v[105] & 0x7F) / 99.0)
    _set_dexed_param(plugin, ("pitch_eg_level_1", "pitch_eg_level1"), (v[106] & 0x7F) / 99.0)
    _set_dexed_param(plugin, ("pitch_eg_level_2", "pitch_eg_level2"), (v[107] & 0x7F) / 99.0)
    _set_dexed_param(plugin, ("pitch_eg_level_3", "pitch_eg_level3"), (v[108] & 0x7F) / 99.0)
    _set_dexed_param(plugin, ("pitch_eg_level_4", "pitch_eg_level4"), (v[109] & 0x7F) / 99.0)
    _set_dexed_param(plugin, "algorithm", (v[110] & 0x1F) / 31.0)
    _set_dexed_param(plugin, "feedback", (v[111] & 0x07) / 7.0)
    _set_dexed_param(plugin, "osc_key_sync", float((v[111] >> 3) & 0x01))
    _set_dexed_param(plugin, ("lfo_speed", "lfo_rate"), (v[112] & 0x7F) / 99.0)
    _set_dexed_param(plugin, "lfo_delay", (v[113] & 0x7F) / 99.0)
    _set_dexed_param(plugin, "lfo_pm_depth", (v[114] & 0x7F) / 99.0)
    _set_dexed_param(plugin, ("lfo_am_depth", "lfo_amp_depth"), (v[115] & 0x7F) / 99.0)
    _set_dexed_param(plugin, "lfo_key_sync", float(v[116] & 0x01))
    _set_dexed_param(plugin, ("lfo_wave", "lfo_waveform"), ((v[116] >> 1) & 0x07) / 5.0)
    _set_dexed_param(plugin, ("p_mode_sens", "pitch_mod_sens"), ((v[116] >> 4) & 0x07) / 7.0)
    _set_dexed_param(plugin, "transpose", (v[117] & 0x3F) / 48.0)
    _set_dexed_param(plugin, "cutoff", 1.0)
    _set_dexed_param(plugin, "resonance", 0.0)
    _set_dexed_param(plugin, "output", 0.8)


def load_patch(patch, directory):
    resolved = resolve(directory, patch["plugin"])
    try:
        import vst_host as vh
        plugin = vh.load_vst3_plugin(resolved)
    except Exception:
        from pedalboard import load_plugin
        plugin = load_plugin(str(resolved))
    if patch.get("state"):
        plugin.raw_state = resolve(directory, patch["state"]).read_bytes()
    if patch.get("preset"):
        apply_tal_preset(plugin, resolve(directory, patch["preset"]))
    if patch.get("syx"):
        apply_dx7_syx(plugin, resolve(directory, patch["syx"]), int(patch.get("voice", 0)))
    if patch.get("bypass_delay") and "delay_wet" in plugin.parameters:
        plugin.parameters["delay_wet"].raw_value = 0.0
    for key, value in patch.get("controls", {}).items():
        if key not in plugin.parameters:
            raise ValueError(f"{patch['id']} has no exposed parameter {key!r}")
        setattr(plugin, key, value)
    return plugin


def attach_level_drops(probes):
    """Compute per-voicing relative output drop (dB) so filtered-out registers are visible."""
    by_chord = defaultdict(list)
    for probe in probes:
        by_chord[bool(probe["chord"])].append(probe)
    for group in by_chord.values():
        peak_db = max(p["rms_db"] for p in group)
        for p in group:
            p["level_drop_db"] = round(max(0.0, peak_db - p["rms_db"]), 2)
    return probes


def hosted_probes(patch, directory):
    plugin = load_patch(patch, directory)
    edit_controls = {}
    for param_name in patch.get("edit_map", {}).values():
        if param_name in plugin.parameters:
            edit_controls[param_name] = round(float(plugin.parameters[param_name].raw_value), 4)

    chords = patch.get("probe_chords")
    if chords is None:
        chords = (False,) if patch.get("monophonic") else (False, True)
    pitches_grid = tuple(patch.get("probe_pitches", PROBE_PITCHES))
    velocities = tuple(patch.get("probe_velocities", PROBE_VELOCITIES))
    gates = tuple(patch.get("probe_gates", PROBE_GATES))
    preroll_samples = int(round(PREROLL_S * RATE))

    probes = []
    for pitch in pitches_grid:
        for velocity in velocities:
            for chord in chords:
                for gate in gates:
                    pitches = (pitch, pitch + 4, pitch + 7) if chord else (pitch,)
                    events = [(bytes((0x90, key, velocity)), PREROLL_S) for key in pitches]
                    events.extend((bytes((0x80, key, 0)), PREROLL_S + gate) for key in pitches)
                    audio = plugin(events, duration=PREROLL_S + gate + 2.0,
                                   sample_rate=RATE, reset=True, buffer_size=512).T
                    seg = audio[preroll_samples:]
                    try:
                        desc = describe_audio(seg, RATE, gate)
                    except ValueError:
                        # Skip probes that are completely filtered into silence in extreme registers.
                        continue
                    probes.append({
                        "pitch": round(float(np.median(pitches)), 1),
                        "velocity": velocity,
                        "chord": bool(chord),
                        "gate_s": gate,
                        **desc,
                    })
    return attach_level_drops(probes), edit_controls


def _import_surgepy():
    import sys as _sys
    surge_py_dir = Path(__file__).resolve().parent / "third_party/surge/build_py/src/surge-python"
    if surge_py_dir.exists() and str(surge_py_dir) not in _sys.path:
        _sys.path.insert(0, str(surge_py_dir))
    import surgepy
    return surgepy


def render_surge_events(synth, events_by_block, n_samples):
    """Render block-scheduled events on Surge XT using processMultiBlock (avoids getOutput ch1 bug)."""
    bs = synth.getBlockSize()
    n_blocks = (n_samples + bs - 1) // bs
    synth.allNotesOff()
    drain = synth.createMultiBlock(8)
    synth.processMultiBlock(drain)
    out = np.zeros((2, n_blocks * bs), dtype=np.float32)
    cur = 0
    for eb in sorted(events_by_block):
        if eb >= n_blocks:
            break
        if eb > cur:
            seg = synth.createMultiBlock(eb - cur)
            synth.processMultiBlock(seg)
            out[:, cur * bs : eb * bs] = seg
            cur = eb
        for kind, a, b in events_by_block[eb]:
            if kind == "on":
                synth.playNote(0, int(a), int(b), 0)
            elif kind == "off":
                synth.releaseNote(0, int(a), 0)
            elif kind == "pb":
                synth.pitchBend(0, int(a))
    if cur < n_blocks:
        seg = synth.createMultiBlock(n_blocks - cur)
        synth.processMultiBlock(seg)
        out[:, cur * bs : n_blocks * bs] = seg
    synth.allNotesOff()
    y = np.nan_to_num(out[:, :n_samples].T.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    return y - np.mean(y, axis=0, keepdims=True)


def surge_probes(patch, directory):
    surgepy = _import_surgepy()
    synth = surgepy.createSurge(RATE)
    synth.loadPatch(str(resolve(directory, patch["surge_fxp"])))
    bs = synth.getBlockSize()
    chords = patch.get("probe_chords")
    if chords is None:
        chords = (False,) if patch.get("monophonic") else (False, True)
    pitches_grid = tuple(patch.get("probe_pitches", (36, 48, 60, 72, 84)))
    velocities = tuple(patch.get("probe_velocities", (90,)))
    gates = tuple(patch.get("probe_gates", (0.55,)))

    probes = []
    for pitch in pitches_grid:
        for velocity in velocities:
            for chord in chords:
                if chord and pitch not in (48, 60, 72):
                    continue
                for gate in gates:
                    pitches = (pitch, pitch + 4, pitch + 7) if chord else (pitch,)
                    dur_s = gate + 1.15
                    n_samps = int(round(dur_s * RATE))
                    b0 = 1
                    b1 = max(2, int(round(gate * RATE)) // bs + 1)
                    ev = defaultdict(list)
                    for key in pitches:
                        ev[b0].append(("on", key, velocity))
                        ev[b1].append(("off", key, 0))
                    seg = render_surge_events(synth, ev, n_samps)[b0 * bs:]
                    try:
                        desc = describe_audio(seg, RATE, gate)
                    except ValueError:
                        continue
                    probes.append({
                        "pitch": round(float(np.median(pitches)), 1),
                        "velocity": velocity,
                        "chord": bool(chord),
                        "gate_s": gate,
                        **desc,
                    })
    return attach_level_drops(probes), {}


def wav_probes(patch, directory):
    probes = []
    for probe in patch["wav_probes"]:
        audio, rate = sf.read(resolve(directory, probe["wav"]), always_2d=True)
        probes.append(
            {key: probe[key] for key in ("pitch", "velocity", "chord", "gate_s")}
            | describe_audio(audio, rate, probe["gate_s"])
        )
    return attach_level_drops(probes), {}


def index_catalog(manifest):
    patches = json.loads(manifest.read_text())["patches"]
    ids = {patch["id"] for patch in patches}
    if not patches or len(ids) != len(patches):
        raise ValueError("Manifest needs at least one patch and unique IDs")
    entries = []
    for patch in patches:
        if "wav_probes" in patch:
            probes, edit_controls = wav_probes(patch, manifest.parent)
        elif "surge_fxp" in patch:
            probes, edit_controls = surge_probes(patch, manifest.parent)
        else:
            probes, edit_controls = hosted_probes(patch, manifest.parent)
        if not probes:
            raise ValueError(f"{patch['id']} has no audible probes")
        entry = {**patch, "probes": probes}
        if edit_controls:
            entry["edit_controls"] = edit_controls
        entries.append(entry)
    return {
        "schema_version": SCHEMA_VERSION,
        "frequency_edges_hz": list(BANDS),
        "manifest": str(manifest.resolve()),
        "patches": entries,
    }


def group_events(notes, onset_tol=0.03):
    """Group near-simultaneous notes into rhythmic events for chord and IOI analysis."""
    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    events = []
    for note in ordered:
        if events and note.start - events[-1][0].start <= onset_tol:
            events[-1].append(note)
        else:
            events.append([note])
    return events


def matching_context(notes):
    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    events = group_events(ordered)

    # A note is chordal if it shares an onset cluster (>=2 notes within 30ms)
    # OR substantially overlaps another note (>=25% of its duration and >=40ms).
    chord_flags = [False] * len(ordered)
    for i, a in enumerate(ordered):
        dur_a = a.end - a.start
        min_ovl = min(0.04, 0.25 * dur_a)
        for j in range(i + 1, len(ordered)):
            b = ordered[j]
            if b.start >= a.end:
                break
            ovl = min(a.end, b.end) - b.start
            if (b.start - a.start) <= 0.03 or ovl >= min_ovl:
                chord_flags[i] = True
                chord_flags[j] = True

    event_starts = [min(n.start for n in ev) for ev in events]
    event_ends = [max(n.end for n in ev) for ev in events]
    iois = [event_starts[i + 1] - event_starts[i] for i in range(len(events) - 1)
            if event_starts[i + 1] > event_starts[i]]
    gaps = [max(0.0, event_starts[i + 1] - event_ends[i]) for i in range(len(events) - 1)]

    pitches = [n.pitch for n in ordered]
    gates = [n.end - n.start for n in ordered]
    return {
        "median_pitch": float(np.median(pitches)),
        "pitch_range": [int(min(pitches)), int(max(pitches))],
        "pitch_quantiles": [round(float(q), 1) for q in np.quantile(pitches, [0.1, 0.5, 0.9])],
        "velocity": float(np.median([n.velocity for n in ordered])),
        "gate_s": float(np.median(gates)),
        "chord_share": round(sum(chord_flags) / len(ordered), 4),
        "median_ioi_s": round(float(np.median(iois)), 4) if iois else 2.0,
        "median_gap_s": round(float(np.median(gaps)), 4) if gaps else 1.0,
        "note_count": len(ordered),
    }


def note_probe_distance(probe, pitch, velocity, gate_s, is_chord):
    return (abs(probe["pitch"] - pitch) / 12.0
            + abs(probe["velocity"] - velocity) / 40.0
            + abs(np.log2(max(probe["gate_s"], 1e-3) / max(gate_s, 1e-3))) / 3.0
            + abs(float(probe["chord"]) - float(is_chord)))


def aggregate_profile(patch, notes, context):
    """Aggregate nearest probes across all MIDI events (weighted by note duration)."""
    probes = patch["probes"]
    has_chord = any(p["chord"] for p in probes) and not patch.get("monophonic", False)
    has_mono = any(not p["chord"] for p in probes)
    events = group_events(notes)

    num_bands = len(BANDS) - 1
    agg_bands = np.zeros(num_bands)
    agg_atk = np.zeros(num_bands)
    agg_sus = np.zeros(num_bands)
    agg_tail = np.zeros(num_bands)
    agg_pw = np.zeros(3)
    w_dist = w_atk_s = w_tail_s = w_motion = w_side = w_drop = w_cens = 0.0
    total_w = 0.0
    voicing_mismatches = 0.0

    for ev in events:
        is_chord = len(ev) >= 2
        ev_pitch = float(np.median([n.pitch for n in ev]))
        ev_vel = float(np.median([n.velocity for n in ev]))
        ev_gate = float(np.median([n.end - n.start for n in ev]))
        weight = sum(n.end - n.start for n in ev)
        if weight <= 0:
            continue

        # Restrict to matching voicing when available so mono/chord don't cross-match arbitrarily.
        if is_chord and has_chord:
            pool = [p for p in probes if p["chord"]]
        elif (not is_chord) and has_mono:
            pool = [p for p in probes if not p["chord"]]
        else:
            pool = probes
            voicing_mismatches += weight

        best = min(pool, key=lambda p: note_probe_distance(p, ev_pitch, ev_vel, ev_gate, is_chord))
        dist = note_probe_distance(best, ev_pitch, ev_vel, ev_gate, is_chord)

        agg_bands += weight * np.asarray(best["bands"], dtype=float)
        agg_atk += weight * np.asarray(best.get("attack_bands", best["bands"]), dtype=float)
        agg_sus += weight * np.asarray(best.get("sustain_bands", best["bands"]), dtype=float)
        agg_tail += weight * np.asarray(best.get("tail_bands", best["bands"]), dtype=float)
        agg_pw += weight * np.asarray(best.get("phase_weights", [0.33, 0.34, 0.33]), dtype=float)
        w_dist += weight * dist
        w_atk_s += weight * best["attack_s"]
        w_tail_s += weight * best["tail_s"]
        w_motion += weight * best["motion"]
        w_side += weight * best["stereo_side_share"]
        w_drop += weight * best.get("level_drop_db", 0.0)
        w_cens += weight * float(best["tail_censored"])
        total_w += weight

    # Representative closest probe to median context (for inspection in JSON output).
    median_chord = context["chord_share"] >= 0.35
    rep_probe = min(probes, key=lambda p: note_probe_distance(
        p, context["median_pitch"], context["velocity"], context["gate_s"], median_chord))

    return {
        "bands": shares(agg_bands).tolist(),
        "attack_bands": shares(agg_atk).tolist(),
        "sustain_bands": shares(agg_sus).tolist(),
        "tail_bands": shares(agg_tail).tolist(),
        "phase_weights": [round(float(x), 5) for x in shares(agg_pw)],
        "attack_s": round(w_atk_s / total_w, 4),
        "tail_s": round(w_tail_s / total_w, 4),
        "tail_censored": (w_cens / total_w) >= 0.25,
        "motion": round(w_motion / total_w, 5),
        "stereo_side_share": round(w_side / total_w, 4),
        "level_drop_db": round(w_drop / total_w, 2),
        "probe_distance": round(w_dist / total_w, 5),
        "voicing_mismatch": round(voicing_mismatches / total_w, 4),
        "nearest_probe": {k: rep_probe[k] for k in ("pitch", "velocity", "chord", "gate_s")},
    }


def mix_profile(backing, notes):
    """Measure backing power spectrum and relative loudness across full, attack, sustain, tail."""
    audio, rate = sf.read(backing, always_2d=True)
    audio = audio - np.mean(audio, axis=0, keepdims=True)
    _, full_song_bands = spectrum(audio, rate)
    song_rms = float(np.sqrt(max(full_song_bands.sum(axis=1).mean(), 1e-18)))

    intervals = [(n.start, n.end) for n in notes]
    _, b_full = spectrum(audio, rate, intervals)
    if not len(b_full):
        raise ValueError("The backing WAV has no analysis frames during the chosen notes")

    active_rms = float(np.sqrt(max(b_full.sum(axis=1).mean(), 0.0)))
    # Smoothly scale down overlap cost when the backing is nearly silent during target notes.
    activity = float(np.clip(active_rms / max(song_rms * 0.25, 1e-6), 0.0, 1.0))

    # Build event-level attack / sustain / tail windows on the backing.
    events = group_events(notes)
    atk_iv, sus_iv, tail_iv = [], [], []
    max_t = audio.shape[0] / rate
    for i, ev in enumerate(events):
        s = min(n.start for n in ev)
        e = max(n.end for n in ev)
        next_s = min(n.start for n in events[i + 1]) if i + 1 < len(events) else max_t
        atk_end = min(s + ATTACK_WINDOW_S, e)
        atk_iv.append((s, atk_end))
        if e > atk_end:
            sus_iv.append((atk_end, e))
        tail_end = min(e + 0.35, max(e + 0.05, next_s), max_t)
        if tail_end > e:
            tail_iv.append((e, tail_end))

    _, b_atk = spectrum(audio, rate, atk_iv)
    _, b_sus = spectrum(audio, rate, sus_iv) if sus_iv else (None, np.zeros((0, len(BANDS) - 1)))
    _, b_tail = spectrum(audio, rate, tail_iv) if tail_iv else (None, np.zeros((0, len(BANDS) - 1)))

    q_full = shares(b_full.sum(axis=0))
    q_atk = shares(b_atk.sum(axis=0)) if len(b_atk) else q_full
    q_sus = shares(b_sus.sum(axis=0)) if len(b_sus) else q_atk
    q_tail = shares(b_tail.sum(axis=0)) if len(b_tail) else q_sus

    # Relative backing RMS across phases (mean=1) so louder drum attacks weigh more than quiet sustain.
    r_atk = float(np.sqrt(max(b_atk.sum(axis=1).mean(), 0.0))) if len(b_atk) else active_rms
    r_sus = float(np.sqrt(max(b_sus.sum(axis=1).mean(), 0.0))) if len(b_sus) else r_atk
    r_tail = float(np.sqrt(max(b_tail.sum(axis=1).mean(), 0.0))) if len(b_tail) else r_sus
    r_mean = max((r_atk + r_sus + r_tail) / 3.0, 1e-12)

    # Backing stereo width and brightness across the active song span.
    s_min = max(0, int(min(n.start for n in notes) * rate))
    s_max = min(len(audio), int(max(n.end for n in notes) * rate))
    span = audio[s_min:s_max] if s_max > s_min else audio
    mid = span.mean(axis=1)
    side = (span[:, 0] - span[:, -1]) / 2 if span.shape[1] >= 2 else np.zeros_like(mid)
    denom = float(np.sum(mid ** 2 + side ** 2))
    backing_side = float(np.sum(side ** 2) / denom) if denom > 0 else 0.0
    backing_bright = float(np.sum(q_full[6:]))

    return {
        "full": q_full.tolist(),
        "attack": q_atk.tolist(),
        "sustain": q_sus.tolist(),
        "tail": q_tail.tolist(),
        "phase_rel_rms": [round(r_atk / r_mean, 4), round(r_sus / r_mean, 4), round(r_tail / r_mean, 4)],
        "activity": round(activity, 4),
        "stereo_side_share": round(backing_side, 4),
        "brightness": round(backing_bright, 5),
    }


def bhattacharyya(p, q):
    """Symmetric spectral overlap in [0, 1]: sum(sqrt(p_i * q_i))."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    return float(np.sum(np.sqrt(np.maximum(p, 0.0) * np.maximum(q, 0.0))))


def range_penalty(value, bounds, scale=1.0):
    lo, hi = bounds
    if value < lo:
        return (lo - value) / scale
    if value > hi:
        return (value - hi) / scale
    return 0.0


def propose_edits(patch, profile, tail_goal, bright_goal, context):
    edit_map = patch.get("edit_map", {})
    current_map = {**patch.get("edit_controls", {}), **patch.get("controls", {})}
    planned = {}

    release_param = edit_map.get("release")
    target_tail = tail_goal if tail_goal is not None else max(context["median_gap_s"], 0.15)
    eff_tail = profile["tail_s"] + (0.5 if profile["tail_censored"] else 0.0)
    if release_param and eff_tail > target_tail + 0.15:
        cur = current_map.get(release_param)
        if isinstance(cur, (int, float)) and cur > 0.02:
            ratio = float(np.clip((target_tail + 0.05) / max(eff_tail, 0.1), 0.25, 0.8))
            planned[release_param] = round(cur * ratio, 4)

    cutoff_param = edit_map.get("brightness") or edit_map.get("cutoff")
    if cutoff_param and bright_goal is not None:
        cur = current_map.get(cutoff_param)
        brightness = sum(profile["bands"][6:])
        if isinstance(cur, (int, float)) and abs(brightness - bright_goal) > 0.03:
            delta = float(np.clip((bright_goal - brightness) * 1.5, -0.25, 0.25))
            planned[cutoff_param] = round(float(np.clip(cur + delta, 0.05, 0.98)), 4)
    return planned


def rank(catalog, notes, context, mix, tail_goal=None, bright_goal=None, attack_goal=None,
         width_goal=None, engine=None, role=None, tags=None, temporal=False):
    wanted_tags = {t.strip().casefold() for t in (tags or []) if t.strip()}
    role_cfg = ROLE_PRIORS.get(role.casefold()) if role else None
    if role and role_cfg is None:
        raise ValueError(f"Unknown role {role!r}. Choose from: {', '.join(sorted(ROLE_PRIORS))}")

    results = []
    for patch in catalog["patches"]:
        if engine and patch["engine"].casefold() != engine.casefold():
            continue

        profile = aggregate_profile(patch, notes, context)
        brightness = float(sum(profile["bands"][6:]))
        eff_tail = profile["tail_s"] + (0.5 if profile["tail_censored"] else 0.0)

        # 1. Coverage, voicing, and register level-drop (purely physical).
        c_dist = 0.25 * profile["probe_distance"]
        c_voice = 1.5 * profile["voicing_mismatch"]
        c_level = 0.04 * max(0.0, profile["level_drop_db"] - 6.0)

        # 2. Envelope compatibility with MIDI rhythm (unless explicit goals override).
        c_env = 0.0
        if tail_goal is None:
            gap_budget = max(context["median_gap_s"], 0.45 * context["median_ioi_s"], 0.20)
            excess_tail = max(0.0, eff_tail - gap_budget)
            c_env += 0.12 * float(np.log1p(excess_tail / max(context["median_ioi_s"], 0.15)))
        if attack_goal is None:
            atk_budget = 0.35 * context["gate_s"]
            if profile["attack_s"] > atk_budget:
                c_env += 0.4 * (profile["attack_s"] - atk_budget) / max(context["gate_s"], 0.05)

        # 3. Backing spectral / temporal overlap (symmetric Bhattacharyya).
        overlap = None
        c_overlap = 0.0
        if mix is not None:
            if temporal:
                w = profile["phase_weights"]
                r = mix["phase_rel_rms"]
                overlap = (
                    w[0] * r[0] * bhattacharyya(profile["attack_bands"], mix["attack"])
                    + w[1] * r[1] * bhattacharyya(profile["sustain_bands"], mix["sustain"])
                    + w[2] * r[2] * bhattacharyya(profile["tail_bands"], mix["tail"])
                )
            else:
                overlap = bhattacharyya(profile["bands"], mix["full"])
            c_overlap = 1.0 * mix["activity"] * overlap

        # 4. Spatial / textural cohesion (prevents bone-dry static beeps winning lush mixes).
        c_texture = 0.0
        is_bass_role = (role and role.casefold() == "bass") or context["median_pitch"] < 50
        if not is_bass_role:
            lush_context = (
                (mix is not None and mix.get("stereo_side_share", 0.0) >= 0.10)
                or context["median_ioi_s"] >= 0.45
            )
            if tail_goal is None and profile["tail_s"] < 0.03 and profile["motion"] < 0.002:
                c_texture += 0.22 if lush_context else 0.12
            if mix is not None and width_goal is None:
                target_w = min(mix.get("stereo_side_share", 0.0), 0.22)
                if target_w > 0.08 and profile["stereo_side_share"] < target_w:
                    c_texture += 0.25 * (target_w - profile["stereo_side_share"])

        # 5. Agent-guided intent terms (role priors, tag match, explicit continuous targets).
        c_intent = 0.0
        patch_tags = {t.casefold() for t in patch.get("tags", [])}
        if role_cfg is not None:
            if patch_tags:
                if not (patch_tags & role_cfg["tags"]):
                    c_intent += 0.35
            else:
                c_intent += 0.15
            if "brightness" in role_cfg and bright_goal is None:
                c_intent += 2.0 * range_penalty(brightness, role_cfg["brightness"])
            if "attack_s" in role_cfg and attack_goal is None:
                c_intent += 2.0 * range_penalty(profile["attack_s"], role_cfg["attack_s"])
            if "tail_s" in role_cfg and tail_goal is None:
                c_intent += 0.6 * range_penalty(eff_tail, role_cfg["tail_s"])
            if "stereo_side_share" in role_cfg and width_goal is None:
                c_intent += 0.8 * range_penalty(profile["stereo_side_share"], role_cfg["stereo_side_share"])
            if role_cfg.get("require_poly") and (
                    patch.get("monophonic") or not any(p["chord"] for p in patch["probes"])):
                c_intent += 0.6

        if wanted_tags:
            if not patch_tags:
                c_intent += 0.15
            else:
                missing = len(wanted_tags - patch_tags) / len(wanted_tags)
                c_intent += 0.35 * missing

        if tail_goal is not None:
            if profile["tail_censored"] and profile["tail_s"] > tail_goal:
                c_intent += abs(eff_tail - tail_goal) / 2.0
            else:
                c_intent += abs(profile["tail_s"] - tail_goal) / 2.0
        if bright_goal is not None:
            c_intent += 2.0 * abs(brightness - bright_goal)
        if attack_goal is not None:
            c_intent += 2.5 * abs(profile["attack_s"] - attack_goal)
        if width_goal is not None:
            c_intent += 0.8 * abs(profile["stereo_side_share"] - width_goal)

        total_cost = c_dist + c_voice + c_level + c_env + c_overlap + c_texture + c_intent
        planned_changes = propose_edits(patch, profile, tail_goal, bright_goal, context)

        results.append({
            "id": patch["id"],
            "name": patch["name"],
            "engine": patch["engine"],
            "tags": patch.get("tags", []),
            "fit_cost": round(total_cost, 5),
            "cost_breakdown": {
                "probe_distance": round(c_dist, 5),
                "voicing": round(c_voice, 5),
                "level_drop": round(c_level, 5),
                "envelope": round(c_env, 5),
                "overlap": round(c_overlap, 5),
                "texture": round(c_texture, 5),
                "intent": round(c_intent, 5),
            },
            "probe_distance": profile["probe_distance"],
            "spectral_overlap": round(overlap, 5) if overlap is not None else None,
            "high_band_energy_share": round(brightness, 5),
            "profile": profile,
            "patch": {key: patch[key] for key in ("plugin", "plugin_name", "state", "preset", "syx", "voice", "surge_fxp",
                                                   "trilian_db", "trilian_patch", "keyscape_db", "keyscape_patch",
                                                   "omnisphere_db", "omnisphere_patch", "transpose_st",
                                                   "bypass_delay", "controls", "recall", "articulations")
                      if key in patch},
            "proposed_controls": planned_changes,
        })
    return sorted(results, key=lambda item: (item["fit_cost"], item["id"]))


def save_variant(result, patch_id, output):
    candidate = next((item for item in result["candidates"] if item["id"] == patch_id), None)
    if candidate is None or not candidate["proposed_controls"]:
        raise ValueError("Choose a search candidate with proposed control changes")
    patch = dict(candidate["patch"])
    patch["id"] = patch_id
    patch["controls"] = {**patch.get("controls", {}), **candidate["proposed_controls"]}
    plugin = load_patch(patch, Path(result["manifest"]).parent)
    with output.open("xb") as state:
        state.write(plugin.raw_state)
    return {"state": str(output), "patch_id": patch_id, "controls": patch["controls"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index", help="Measure instrument probes once")
    index.add_argument("manifest", type=Path)
    index.add_argument("catalog", type=Path)
    tracks = commands.add_parser("tracks", help="List pitched MIDI tracks")
    tracks.add_argument("midi", type=Path)
    search = commands.add_parser("search", help="Rank existing profiles without rendering")
    search.add_argument("catalog", type=Path)
    search.add_argument("midi", type=Path)
    search.add_argument("--track", type=int, required=True)
    search.add_argument("--backing", type=Path, help="Target-muted WAV aligned to MIDI time zero")
    search.add_argument("--start", type=float, default=0, help="Search window start in seconds")
    search.add_argument("--end", type=float, default=float("inf"), help="Search window end in seconds")
    search.add_argument("--tail", type=float, help="Target audible tail in seconds")
    search.add_argument("--brightness", type=float, help="Target fraction of energy above 2.56 kHz")
    search.add_argument("--attack", type=float, help="Target 10-90%% attack rise time in seconds")
    search.add_argument("--width", type=float, help="Target stereo side energy share in [0, 1]")
    search.add_argument("--role", choices=sorted(ROLE_PRIORS), help="Musical role intent (guided mode)")
    search.add_argument("--tags", help="Comma-separated desired patch tags (guided mode)")
    search.add_argument("--temporal", action="store_true", help="Compare attack/sustain/tail spectra separately")
    search.add_argument("--engine", help="Limit search to one engine")
    search.add_argument("--limit", type=int, default=3)
    variant = commands.add_parser("save-variant", help="Save proposed changes as hosted plug-in state")
    variant.add_argument("search_result", type=Path)
    variant.add_argument("patch_id")
    variant.add_argument("state", type=Path)
    args = parser.parse_args()

    try:
        if args.command == "index":
            result = index_catalog(args.manifest)
            args.catalog.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            print(json.dumps({"catalog": str(args.catalog), "patches": len(result["patches"]),
                              "probes": sum(len(p["probes"]) for p in result["patches"])}))
            return
        if args.command == "save-variant":
            result = json.loads(args.search_result.read_text())
            print(json.dumps(save_variant(result, args.patch_id, args.state), indent=2))
            return
        items = midi_tracks(args.midi)
        if args.command == "tracks":
            result = [{"track": i, "name": name, "notes": len(notes)}
                      for i, (name, notes) in items.items()]
        else:
            if args.track not in items:
                raise ValueError("Track has no pitched notes. Use the tracks command to list options")
            if args.limit < 1 or not 0 <= args.start < args.end:
                raise ValueError("Choose a positive limit and a valid search window")
            if args.tail is not None and (not np.isfinite(args.tail) or args.tail < 0):
                raise ValueError("Tail must be a finite, nonnegative number")
            if args.brightness is not None and not 0 <= args.brightness <= 1:
                raise ValueError("Brightness must be between zero and one")
            if args.attack is not None and (not np.isfinite(args.attack) or args.attack < 0):
                raise ValueError("Attack must be a finite, nonnegative number")
            if args.width is not None and not 0 <= args.width <= 1:
                raise ValueError("Width must be between zero and one")
            name, all_notes = items[args.track]
            notes = [n for n in all_notes if n.start < args.end and n.end > max(n.start, args.start)]
            if not notes:
                raise ValueError("No notes in this search window")
            catalog = load_catalog_file(args.catalog)
            if catalog["schema_version"] != SCHEMA_VERSION or tuple(catalog["frequency_edges_hz"]) != BANDS:
                raise ValueError("Unsupported catalog schema or frequency bands; re-index the catalog")
            context = matching_context(notes)
            mix_notes = [Note(max(n.start, args.start), min(n.end, args.end), n.pitch, n.velocity)
                         for n in notes]
            mix = mix_profile(args.backing, mix_notes) if args.backing else None
            tag_list = args.tags.split(",") if args.tags else None
            mode = "guided" if any(x is not None for x in (
                args.role, tag_list, args.tail, args.brightness, args.attack, args.width)) else "blind"
            result = {
                "track": name,
                "mode": mode,
                "temporal": args.temporal,
                "midi_context": context,
                "frequency_edges_hz": list(BANDS),
                "manifest": catalog["manifest"],
                "backing_profile": mix,
                "candidates": rank(
                    catalog, notes, context, mix,
                    tail_goal=args.tail, bright_goal=args.brightness,
                    attack_goal=args.attack, width_goal=args.width,
                    engine=args.engine, role=args.role, tags=tag_list,
                    temporal=args.temporal,
                )[:args.limit],
            }
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, RuntimeError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
