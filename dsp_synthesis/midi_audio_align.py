"""
Audio-Guided MIDI Cleanup & Expression Recovery (`midi_audio_align.py`).

Repairs neural-transcription MIDI defects directly from the reference `stems_wet` audio
WITHOUT ever quantizing to a sterile BPM grid:
  1. Audio-Verified Stagger Repair (Preserves Real Stylistic Rolls!):
       Checks each staggered note's narrowband pitch energy (`f0 + 2*f0`) at the chord anchor.
       - Already ringing (>= -4.5 dB of MIDI-start level) -> confirmed transcription lag -> pull back to anchor!
       - Quiet at anchor (< -4.5 dB, rises later) -> genuine stylistic roll / human timing -> KEEP 100% UNTOUCHED!
  2. Harmonic Overtone & Phantom Spike Pruning:
       Drops high overtone hallucinations (e.g., +12/+19/+24/+28/+31/+36 st above active chord tones
       when verified weak vs. chord root in `stems_wet`) and short (< 95 ms) weak bleed blips.
  3. Audio-Guided Legato / Note-Off Recovery:
       Traces each pitch's narrowband energy forward in `stems_wet` to extend early-chopped MIDI note-offs
       until the real instrument decays (stops cleanly before next same-pitch re-trigger or next bass note).
  4. Audio-Guided Velocity Recovery:
       Blends flat MIDI velocities gently (45%) with measured onset energy in `stems_wet` to restore
       human accents and soft ghost-note dynamics.
  5. Monophonic Bass Pitch-Bend / Slide Recovery (`is_bass=True`):
       Tracks high-confidence smooth pitch slides (>= 30 ct) inside held bass notes and writes
       clean +/-2 st MIDI pitchwheel curves (zero jitter on steady notes).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import mido
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt


def _pitch_band_env(mono: np.ndarray, sr: int, midi_note: int, hop_s: float = 0.005) -> np.ndarray:
    """Narrowband fundamental + 2nd harmonic RMS envelope at 5 ms grid."""
    f0 = 440.0 * (2.0 ** ((midi_note - 69) / 12.0))
    env_sq = np.zeros(len(mono), dtype=np.float64)
    for h, w in ((1, 1.0), (2, 0.35)):
        fh = f0 * h
        if fh < 28.0 or fh > sr * 0.42:
            continue
        bw = max(5.5, fh * 0.032)
        lo = max(20.0, fh - bw)
        hi = min(sr * 0.45, fh + bw)
        if hi <= lo + 2.0:
            continue
        sos = butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
        bp = sosfiltfilt(sos, mono)
        env_sq += w * (bp * bp)
    hop = max(1, int(round(hop_s * sr)))
    win = max(hop, int(round(0.016 * sr)))
    n_frm = max(1, (len(env_sq) - win) // hop)
    cs = np.concatenate([[0.0], np.cumsum(env_sq)])
    starts = np.arange(n_frm) * hop
    means = (cs[starts + win] - cs[starts]) / float(win)
    return np.sqrt(np.maximum(means, 1e-14))


def _estimate_f0_autocorr(frame: np.ndarray, sr: int, f_center: float, max_st: float = 2.0) -> tuple[float, float]:
    """Return (detected_hz, confidence 0..1) near f_center via normalized autocorrelation."""
    f_lo = max(28.0, f_center * (2.0 ** (-max_st / 12.0)))
    f_hi = min(400.0, f_center * (2.0 ** (max_st / 12.0)))
    lag_min = max(4, int(sr / f_hi))
    lag_max = min(len(frame) // 2 - 2, int(sr / f_lo))
    if lag_max <= lag_min + 2:
        return f_center, 0.0
    x = frame - np.mean(frame)
    n_fft = 1 << int(np.ceil(np.log2(2 * len(x))))
    X = np.fft.rfft(x, n=n_fft)
    ac = np.fft.irfft(X * np.conj(X), n=n_fft)[: lag_max + 2]
    e0 = float(ac[0]) + 1e-12
    sub = ac[lag_min : lag_max + 1] / e0
    idx = int(np.argmax(sub))
    conf = float(sub[idx])
    lag = lag_min + idx
    # Parabolic interpolation around peak
    if 0 < idx < len(sub) - 1:
        y0, y1, y2 = float(sub[idx - 1]), float(sub[idx]), float(sub[idx + 1])
        denom = 2.0 * (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-9:
            delta = np.clip((y0 - y2) / denom, -0.5, 0.5)
            lag = lag + float(delta)
    return float(sr / max(lag, 1.0)), conf


def cleanup_midi_with_audio(
    midi_in: Path,
    wet_wav: Path,
    midi_out: Path,
    *,
    is_bass: bool = False,
    t_start: float = 0.0,
    dur_s: float | None = None,
    recover_bends: bool = True,
    recover_legato: bool = True,
    prune_phantoms: bool = True,
    fix_lag_only: bool = True,
    recover_velocity: bool = True,
    recover_sustain_pedal: bool = False,
) -> dict[str, Any]:
    """
    Clean & recover human expression for a MIDI file (or window `[t_start, t_start+dur_s]`)
    verified directly against `wet_wav`. Writes a clean single-track 480-tpb MIDI to `midi_out`
    with timestamps starting at `0.0` (relative to `t_start`).
    """
    audio, sr = sf.read(str(wet_wav), dtype="float32", always_2d=True)
    mono_full = audio.mean(axis=1).astype(np.float64)
    i0 = max(0, int(round(t_start * sr)))
    i1 = len(mono_full) if dur_s is None else min(len(mono_full), i0 + int(round(dur_s * sr)))
    mono = mono_full[i0:i1]
    win_dur = len(mono) / float(sr)

    # Parse notes in [t_start - 0.15, t_start + win_dur]
    mid = mido.MidiFile(str(midi_in))
    tpb = mid.ticks_per_beat
    tempo = 500000
    abs_t = 0.0
    active: dict[int, tuple[float, int]] = {}
    notes: list[dict[str, Any]] = []
    for msg in mido.merge_tracks(mid.tracks):
        abs_t += mido.tick2second(msg.time, tpb, tempo)
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            active[msg.note] = (abs_t, int(msg.velocity))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            if msg.note in active:
                st, vel = active.pop(msg.note)
                if st < t_start + win_dur - 0.01 and abs_t > t_start + 0.005:
                    ns = max(0.0, st - t_start)
                    ne = min(win_dur, abs_t - t_start)
                    if ne - ns >= 0.03:
                        notes.append({"start": ns, "end": ne, "pitch": int(msg.note), "vel": vel})
    for p_rem, (st, vel) in active.items():
        if st < t_start + win_dur - 0.01:
            ns = max(0.0, st - t_start)
            notes.append({"start": ns, "end": win_dur, "pitch": int(p_rem), "vel": vel})

    notes.sort(key=lambda z: (z["start"], z["pitch"]))
    if not notes:
        out_m = mido.MidiFile(ticks_per_beat=480)
        out_m.tracks.append(mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=500000, time=0)]))
        midi_out.parent.mkdir(parents=True, exist_ok=True)
        out_m.save(str(midi_out))
        return {"n_in": 0, "n_out": 0}

    hop_s = 0.005
    env_cache: dict[int, np.ndarray] = {}
    for n in notes:
        p = n["pitch"]
        if p not in env_cache:
            env_cache[p] = _pitch_band_env(mono, sr, p, hop_s=hop_s)

    def _band_pk(pitch: int, t_a: float, t_b: float) -> float:
        e = env_cache[pitch]
        ia = max(0, min(len(e) - 1, int(round(t_a / hop_s))))
        ib = max(ia + 1, min(len(e), int(round(t_b / hop_s)) + 1))
        return float(np.max(e[ia:ib]))

    # Global stem peak reference (broadband RMS at 98th pct)
    glob_stem_rms = float(np.sqrt(np.mean(mono * mono))) + 1e-12
    pitch_peaks = {p: float(np.percentile(e, 98)) + 1e-12 for p, e in env_cache.items()}

    stats = {
        "n_in": len(notes),
        "pruned_overtones": 0,
        "pruned_weak_blips": 0,
        "lag_repaired": 0,
        "rolls_preserved": 0,
        "legato_extended": 0,
        "bends_written": 0,
    }

    # --- 1) PRUNE HARMONIC OVERTONE SPIKES & WEAK PHANTOM BLIPS ---
    if prune_phantoms and not is_bass:
        HARMONIC_INTERVALS = {12, 19, 24, 28, 31, 34, 36, 38, 40, 43}
        kept: list[dict[str, Any]] = []
        # Compute median pitch of notes to know the true musical register
        med_p = float(np.median([n["pitch"] for n in notes]))
        for n in notes:
            p = n["pitch"]
            dur = n["end"] - n["start"]
            e_note = _band_pk(p, n["start"], min(n["end"], n["start"] + 0.12))
            rel_self_db = 20.0 * np.log10((e_note + 1e-12) / pitch_peaks[p])
            rel_glob_db = 20.0 * np.log10((e_note + 1e-12) / (glob_stem_rms * 0.5 + 1e-12))

            # Check if this high note is a harmonic overtone of a simultaneous lower active note
            is_overtone_spike = False
            if p >= med_p + 14:  # more than an octave+2 above the chord register!
                sim_lowers = [
                    m for m in notes
                    if m is not n
                    and m["pitch"] <= p - 12
                    and m["start"] <= n["start"] + 0.18
                    and m["end"] >= n["start"] - 0.05
                ]
                for lo in sim_lowers:
                    e_lo = _band_pk(lo["pitch"], lo["start"], min(lo["end"], lo["start"] + 0.14))
                    ratio_db = 20.0 * np.log10((e_note + 1e-12) / (e_lo + 1e-12))
                    interval = p - lo["pitch"]
                    # High overtone spike (>2 octaves above chord or harmonic partial weaker than chord root)
                    if (p >= med_p + 20 and interval in HARMONIC_INTERVALS) or (interval in HARMONIC_INTERVALS and ratio_db < -4.5) or (p >= med_p + 22 and ratio_db < -8.0):
                        is_overtone_spike = True
                        break
            if is_overtone_spike:
                stats["pruned_overtones"] += 1
                continue
            if (dur < 0.095 and rel_glob_db < -20.0) or (rel_self_db < -22.0 and rel_glob_db < -24.0):
                stats["pruned_weak_blips"] += 1
                continue
            kept.append(n)
        notes = kept

    # --- 2) AUDIO-VERIFIED STAGGER REPAIR (NEVER QUANTIZES TO GRID; PRESERVES REAL ROLLS!) ---
    if fix_lag_only and not is_bass:
        clusters: list[list[dict[str, Any]]] = []
        for n in notes:
            if not clusters or (n["start"] - clusters[-1][0]["start"]) > 0.17:
                clusters.append([n])
            else:
                clusters[-1].append(n)
        for cl in clusters:
            if len(cl) < 2:
                continue
            t_anchor = cl[0]["start"]
            for n in cl[1:]:
                dt_ms = (n["start"] - t_anchor) * 1000.0
                if dt_ms < 20.0:
                    continue
                e_anch = _band_pk(n["pitch"], max(0.0, t_anchor), t_anchor + 0.045)
                e_midi = _band_pk(n["pitch"], n["start"], n["start"] + 0.045)
                anch_vs_midi_db = 20.0 * np.log10((e_anch + 1e-12) / (e_midi + 1e-12))
                if anch_vs_midi_db >= -4.5:
                    # Confirmed transcription lag: pitch was ALREADY ringing at t_anchor!
                    # Keep original end time (so note doesn't shrink) and pull start cleanly to t_anchor
                    n["start"] = t_anchor
                    stats["lag_repaired"] += 1
                else:
                    # Confirmed real stylistic roll / human timing -> preserve 100% untouched!
                    stats["rolls_preserved"] += 1
        notes.sort(key=lambda z: (z["start"], z["pitch"]))

    # --- 3) AUDIO-GUIDED LEGATO / NOTE-OFF RECOVERY ---
    if recover_legato:
        for i, n in enumerate(notes):
            p = n["pitch"]
            e = env_cache[p]
            # Find hard upper bound for note end (next same-pitch note, or next bass note for monophonic bass)
            max_end = win_dur
            for m in notes[i + 1 :]:
                if m["start"] > n["start"] + 0.03:
                    if is_bass:
                        # Monophonic bass: allow tiny 15ms overlap/legato or stop 10ms before next note
                        max_end = min(max_end, m["start"] - 0.008)
                        break
                    elif m["pitch"] == p:
                        max_end = min(max_end, m["start"] - 0.015)
                        break
            if max_end <= n["end"] + 0.025:
                continue
            # Measure onset peak energy and trace forward while audio sustains above threshold!
            pk = _band_pk(p, n["start"], min(n["end"], n["start"] + 0.14))
            if pk < 1e-6:
                continue
            # Bass sustains warmly (-11 dB decay threshold); poly keys/pads (-10 dB)
            thr = pk * (10.0 ** ((-11.5 if is_bass else -10.5) / 20.0))
            i_cur = max(0, min(len(e) - 1, int(round(n["end"] / hop_s))))
            i_lim = max(i_cur, min(len(e) - 1, int(round(max_end / hop_s))))
            # Limit maximum single extension so reverberant bleed doesn't hold forever
            max_ext_s = 0.45 if is_bass else 0.75
            i_lim = min(i_lim, i_cur + int(round(max_ext_s / hop_s)))
            new_i = i_cur
            while new_i < i_lim and e[new_i] >= thr:
                new_i += 1
            new_end = min(max_end, new_i * hop_s)
            if new_end > n["end"] + 0.03:
                n["end"] = new_end
                stats["legato_extended"] += 1

    # --- 4) AUDIO-GUIDED VELOCITY RECOVERY ---
    if recover_velocity and len(notes) >= 3:
        onset_e = np.array([_band_pk(n["pitch"], n["start"], min(n["end"], n["start"] + 0.08)) for n in notes], dtype=np.float64)
        p95 = float(np.percentile(onset_e, 95)) + 1e-12
        p10 = float(np.percentile(onset_e, 10)) + 1e-12
        db_vals = 20.0 * np.log10(np.maximum(onset_e, p10 * 0.25) / p95)
        # Map [-18 dB .. +2 dB] -> velocity [48 .. 122], blended 45% with original velocity
        for n, dv in zip(notes, db_vals):
            audio_vel = float(np.clip(116.0 + dv * 3.6, 46.0, 124.0))
            blend = 0.55 if is_bass else 0.40
            n["vel"] = int(round(np.clip((1.0 - blend) * n["vel"] + blend * audio_vel, 36, 126)))

    # --- 5) MONOPHONIC BASS PITCH-BEND / SLIDE RECOVERY ---
    pb_events: list[tuple[float, int]] = []
    if is_bass and recover_bends:
        # Low-pass bass mono to isolate clean fundamental for autocorrelation pitch tracking
        sos_lp = butter(3, 280.0, btype="low", fs=sr, output="sos")
        bass_lp = sosfiltfilt(sos_lp, mono)
        win_samp = int(round(0.055 * sr))
        step_s = 0.020
        for n in notes:
            dur = n["end"] - n["start"]
            if dur < 0.14:
                continue
            f_nom = 440.0 * (2.0 ** ((n["pitch"] - 69) / 12.0))
            ts = np.arange(n["start"] + 0.015, n["end"] - 0.015, step_s)
            if len(ts) < 3:
                continue
            cents_seq = []
            for t_c in ts:
                ic = int(round(t_c * sr))
                a0 = max(0, ic - win_samp // 2)
                a1 = min(len(bass_lp), a0 + win_samp)
                if a1 - a0 < win_samp // 2:
                    continue
                f_det, conf = _estimate_f0_autocorr(bass_lp[a0:a1], sr, f_nom, max_st=2.0)
                if conf >= 0.72:
                    ct = 1200.0 * np.log2(max(f_det, 1.0) / f_nom)
                    cents_seq.append((float(t_c), float(np.clip(ct, -200.0, 200.0))))
            if len(cents_seq) >= 3:
                vals = np.array([c for _, c in cents_seq])
                # Only write bends if there is a genuine musical slide (>= 35 cents swing, smooth!)
                if float(np.max(vals) - np.min(vals)) >= 35.0:
                    # 3-point median smooth to eliminate single-frame octave blips
                    sm = np.array([
                        float(np.median(vals[max(0, j - 1) : min(len(vals), j + 2)]))
                        for j in range(len(vals))
                    ])
                    if float(np.max(sm) - np.min(sm)) >= 32.0:
                        for (t_c, _), ct in zip(cents_seq, sm):
                            pb_val = int(round(np.clip((ct / 200.0) * 8191.0, -8192, 8191)))
                            pb_events.append((t_c, pb_val))
                        pb_events.append((min(win_dur, n["end"] + 0.004), 0))
                        stats["bends_written"] += 1

    # --- 6) AUDIO-GUIDED SUSTAIN PEDAL (CC64) RECOVERY FOR KEYS / PIANOS ---
    cc_events: list[tuple[float, int, int]] = []
    stats["cc64_holds"] = 0
    if recover_sustain_pedal and not is_bass and notes:
        # Broadband 20 ms RMS envelope at 5 ms hop
        h_s = int(0.005 * sr)
        w_s = int(0.020 * sr)
        nf_b = max(1, (len(mono) - w_s) // h_s)
        cs_b = np.concatenate([[0.0], np.cumsum(mono * mono)])
        st_b = np.arange(nf_b) * h_s
        bb_env = np.sqrt(np.maximum((cs_b[st_b + w_s] - cs_b[st_b]) / float(w_s), 1e-14))
        # Group chord attacks (> 220 ms apart = new harmony change)
        chord_starts: list[float] = []
        for n in notes:
            if not chord_starts or (n["start"] - chord_starts[-1]) > 0.28:
                chord_starts.append(n["start"])
        for ci, t_ch in enumerate(chord_starts):
            t_next = chord_starts[ci + 1] if (ci + 1 < len(chord_starts)) else win_dur
            if t_next - t_ch < 0.25:
                continue
            i_ch = max(0, min(nf_b - 1, int(round(t_ch / 0.005))))
            i_pk_end = min(nf_b, i_ch + int(0.20 / 0.005))
            pk_ch = float(np.max(bb_env[i_ch:max(i_ch + 1, i_pk_end)]))
            # Trace how long stems_wet actually holds before decaying -15 dB or hitting next chord!
            i_lim = min(nf_b - 1, int(round((t_next - 0.030) / 0.005)))
            thr = pk_ch * (10.0 ** (-15.0 / 20.0))
            i_rel = i_ch + int(0.15 / 0.005)
            while i_rel < i_lim and bb_env[i_rel] >= thr:
                i_rel += 1
            t_rel = min(t_next - 0.025, max(t_ch + 0.18, i_rel * 0.005))
            if t_rel > t_ch + 0.22:
                # Release pedal cleanly right before chord, then press sustain pedal after attack!
                if t_ch > 0.02:
                    cc_events.append((max(0.0, t_ch - 0.015), 64, 0))
                cc_events.append((t_ch + 0.020, 64, 127))
                cc_events.append((t_rel, 64, 0))
                stats["cc64_holds"] += 1

    # Write clean 480-tpb MIDI file (120 BPM = 0.5 s/beat => 960 ticks/sec!)
    TICKS_PER_SEC = 960.0
    events: list[tuple[int, int, mido.Message]] = []
    for n in notes:
        t0_tk = max(0, int(round(n["start"] * TICKS_PER_SEC)))
        t1_tk = max(t0_tk + 20, int(round(n["end"] * TICKS_PER_SEC)))
        events.append((t0_tk, 2, mido.Message("note_on", note=n["pitch"], velocity=n["vel"], time=0)))
        events.append((t1_tk, 0, mido.Message("note_off", note=n["pitch"], velocity=0, time=0)))
    for t_pb, val in pb_events:
        tk = max(0, int(round(t_pb * TICKS_PER_SEC)))
        events.append((tk, 1, mido.Message("pitchwheel", pitch=val, time=0)))
    for t_cc, ctrl, val in cc_events:
        tk = max(0, int(round(t_cc * TICKS_PER_SEC)))
        events.append((tk, 1, mido.Message("control_change", control=ctrl, value=val, time=0)))

    events.sort(key=lambda z: (z[0], z[1]))
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    last_tk = 0
    for tk, _, msg in events:
        msg.time = max(0, tk - last_tk)
        last_tk = tk
        track.append(msg)
    out_mid = mido.MidiFile(ticks_per_beat=480)
    out_mid.tracks.append(track)
    midi_out.parent.mkdir(parents=True, exist_ok=True)
    out_mid.save(str(midi_out))

    stats["n_out"] = len(notes)
    stats["med_dur_out"] = round(float(np.median([n["end"] - n["start"] for n in notes])), 3)
    return stats
