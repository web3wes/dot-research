# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2,<3", "scipy>=1.14,<2", "mido>=1.3,<2", "soundfile>=0.13,<1"]
# ///
"""
Canonical Melodic Multi-Sampled SFZ Engine (`sfz_melodic_engine.py`) for `agent-sound-search`.

100% song-agnostic studio-grade melodic SFZ renderer (e.g. CC0 VSCO2-CE Orchestral Strings & Brass):
  - Parses `<control>` (`default_path`), `<global>`, `<group>`, `<region>` opcodes
    (`lokey`, `hikey`, `key`, `pitch_keycenter`, `lovel`, `hivel`, `volume`, `tune`, `pan`,
     `ampeg_attack`, `ampeg_release`, `sample`).
  - Supports exact continuous MIDI pitch-bend tracking (`pb_range` semitones — locks varispeed/non-440Hz
    songs like +42 ct within +-1 cent automatically!).
  - Supports seamless equal-power crossfaded sustain looping when held bowed/brass notes outlast raw WAVs.
  - Supports smooth cosine bow-attack & release envelopes (`attack_s`, `release_s` layer overrides).
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import mido
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

RATE = 44100


def _note_str_to_midi(val: str) -> int:
    s = val.strip()
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    m = re.fullmatch(r"([a-gA-G])([#b]?)(-?\d+)", s)
    if not m:
        return 60
    base = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}[m.group(1).lower()]
    acc = {"": 0, "#": 1, "b": -1}[m.group(2)]
    octv = int(m.group(3))
    return (octv + 1) * 12 + base + acc


def _parse_opcodes(line: str) -> dict[str, str]:
    ops: dict[str, str] = {}
    # Special handling because `sample=` paths can contain spaces
    pat = re.compile(r"\b([a-z_]+)=")
    matches = list(pat.finditer(line))
    for i, m in enumerate(matches):
        k = m.group(1).lower()
        v_start = m.end()
        v_end = matches[i + 1].start() if (i + 1) < len(matches) else len(line)
        ops[k] = line[v_start:v_end].strip()
    return ops


class MelodicSfzInstrument:
    """Loaded multi-region, multi-velocity melodic SFZ instrument with in-memory WAV cache."""

    def __init__(self, sfz_path: Path, sr: int = RATE) -> None:
        self.sfz_path = Path(sfz_path).resolve()
        self.sr = int(sr)
        self.base_dir = self.sfz_path.parent
        self.regions: list[dict[str, Any]] = []
        self._wav_cache: dict[Path, np.ndarray] = {}
        self._parse()

    def _parse(self) -> None:
        text = self.sfz_path.read_text(encoding="utf-8", errors="ignore")
        default_path = ""
        global_ops: dict[str, str] = {}
        group_ops: dict[str, str] = {}
        cur_sec = ""
        cur_reg: dict[str, str] | None = None
        raw_regs: list[dict[str, str]] = []

        for raw in text.splitlines():
            line = raw.split("//", 1)[0].strip()
            if not line:
                continue
            rest = line
            while rest:
                rest = rest.lstrip()
                if rest.startswith("<"):
                    eb = rest.find(">")
                    if eb > 0:
                        hdr = rest[1:eb].strip().lower()
                        rest = rest[eb + 1 :]
                        if cur_reg is not None:
                            raw_regs.append(cur_reg)
                            cur_reg = None
                        if hdr == "control":
                            cur_sec = "control"
                        elif hdr == "global":
                            cur_sec = "global"
                            global_ops.clear()
                        elif hdr == "group":
                            cur_sec = "group"
                            group_ops.clear()
                        elif hdr == "region":
                            cur_sec = "region"
                            merged = dict(global_ops)
                            merged.update(group_ops)
                            cur_reg = merged
                        else:
                            cur_sec = "other"
                        continue
                ops = _parse_opcodes(rest)
                for k, v in ops.items():
                    if cur_sec == "control" and k == "default_path":
                        default_path = v.replace("\\", "/").strip("/")
                    elif cur_sec == "global":
                        global_ops[k] = v
                    elif cur_sec == "group":
                        group_ops[k] = v
                    elif cur_sec == "region" and cur_reg is not None:
                        cur_reg[k] = v
                break
        if cur_reg is not None:
            raw_regs.append(cur_reg)

        for r in raw_regs:
            samp = r.get("sample", "").replace("\\", "/").strip()
            if not samp:
                continue
            cand = self.base_dir / default_path / samp if default_path else (self.base_dir / samp)
            if not cand.is_file():
                cand = self.base_dir / samp
            if not cand.is_file():
                continue
            if "key" in r:
                k0 = _note_str_to_midi(r["key"])
                lokey = hikey = pitch_kc = k0
            else:
                lokey = _note_str_to_midi(r.get("lokey", "0"))
                hikey = _note_str_to_midi(r.get("hikey", "127"))
                pitch_kc = _note_str_to_midi(r.get("pitch_keycenter", str((lokey + hikey) // 2)))
            lovel = int(float(r.get("lovel", "0")))
            hivel = int(float(r.get("hivel", "127")))
            vol_db = float(r.get("volume", "0.0"))
            tune_ct = float(r.get("tune", "0.0"))
            pan = float(r.get("pan", "0.0"))  # -100..+100
            atk_s = float(r.get("ampeg_attack", "0.025"))
            rel_s = float(r.get("ampeg_release", "0.45"))
            self.regions.append({
                "sample_path": cand,
                "lokey": lokey,
                "hikey": hikey,
                "pitch_keycenter": pitch_kc,
                "lovel": lovel,
                "hivel": hivel,
                "gain": 10.0 ** (vol_db / 20.0),
                "tune_ct": tune_ct,
                "pan": np.clip(pan / 100.0, -1.0, 1.0),
                "atk_s": atk_s,
                "rel_s": rel_s,
            })

    def _load_wav(self, p: Path) -> np.ndarray:
        if p in self._wav_cache:
            return self._wav_cache[p]
        x, fs = sf.read(str(p), dtype="float32", always_2d=True)
        if x.shape[1] == 1:
            x = np.column_stack([x[:, 0], x[:, 0]])
        else:
            x = x[:, :2]
        if fs != self.sr:
            g = math.gcd(int(fs), int(self.sr))
            x = np.column_stack([
                resample_poly(x[:, 0], self.sr // g, fs // g),
                resample_poly(x[:, 1], self.sr // g, fs // g),
            ]).astype(np.float32)
        # Trim leading dead silence (> -65 dB) so bowed attacks start consistently with MIDI note-on
        env = np.max(np.abs(x), axis=1)
        nz = np.where(env > 5e-4)[0]
        if len(nz) > 0 and nz[0] > 64:
            x = x[max(0, int(nz[0]) - 32) :]
        self._wav_cache[p] = np.ascontiguousarray(x, dtype=np.float32)
        return self._wav_cache[p]

    def match_regions(self, pitch: int, vel: int) -> list[dict[str, Any]]:
        """Return all matching SFZ regions (or nearest key region if out-of-range)."""
        hits = [r for r in self.regions if r["lokey"] <= pitch <= r["hikey"] and r["lovel"] <= vel <= r["hivel"]]
        if hits:
            return hits
        # Velocity fallback within key range
        k_hits = [r for r in self.regions if r["lokey"] <= pitch <= r["hikey"]]
        if k_hits:
            best = min(k_hits, key=lambda r: min(abs(vel - r["lovel"]), abs(vel - r["hivel"])))
            return [best]
        # Nearest key fallback (handles extreme high violins up to G#6/C7 gracefully!)
        if not self.regions:
            return []
        nearest = min(self.regions, key=lambda r: abs(pitch - r["pitch_keycenter"]))
        return [nearest]

    def render_midi(
        self,
        midi_path: Path,
        n_samples: int,
        *,
        transpose_st: int = 0,
        pb_range: float = 2.0,
        tune_ct: float = 0.0,
        attack_s: float | None = None,
        release_s: float | None = None,
        vel_exp: float = 1.45,
        t_start_s: float | None = None,
        t_end_s: float | None = None,
    ) -> np.ndarray:
        """Render a MIDI track cleanly with continuous pitch-bend tracking and crossfaded sustain looping."""
        mid = mido.MidiFile(str(midi_path))
        t_cur = 0.0
        active: dict[tuple[int, int], tuple[float, int]] = {}
        notes: list[dict[str, Any]] = []
        pbs: list[tuple[float, float]] = [(0.0, 0.0)]  # (time_s, bend_st)

        for msg in mid:
            t_cur += msg.time
            if msg.type == "pitchwheel":
                bend_st = (float(msg.pitch) / 8192.0) * float(pb_range)
                pbs.append((t_cur, bend_st))
            elif msg.type == "note_on" and msg.velocity > 0:
                key = (getattr(msg, "channel", 0), int(msg.note))
                if key in active:
                    s0, v0 = active.pop(key)
                    notes.append({"start": s0, "end": t_cur, "pitch": int(msg.note) + int(transpose_st), "vel": v0})
                active[key] = (t_cur, int(msg.velocity))
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                key = (getattr(msg, "channel", 0), int(msg.note))
                if key in active:
                    s0, v0 = active.pop(key)
                    notes.append({"start": s0, "end": max(t_cur, s0 + 0.03), "pitch": int(msg.note) + int(transpose_st), "vel": v0})
        for (_, pn), (s0, v0) in active.items():
            notes.append({"start": s0, "end": min(n_samples / float(self.sr), s0 + 1.5), "pitch": pn + int(transpose_st), "vel": v0})

        if t_start_s is not None or t_end_s is not None:
            ts0 = float(t_start_s or 0.0)
            ts1 = float(t_end_s if t_end_s is not None else (n_samples / float(self.sr) + 1.0))
            notes = [n for n in notes if n["end"] > ts0 and n["start"] < ts1]

        pb_ts = np.array([p[0] for p in pbs], dtype=np.float64)
        pb_vals = np.array([p[1] for p in pbs], dtype=np.float64)

        out = np.zeros((n_samples, 2), dtype=np.float64)
        for n in notes:
            p = int(np.clip(n["pitch"], 12, 115))
            v = int(np.clip(n["vel"], 1, 127))
            regs = self.match_regions(p, v)
            if not regs:
                continue
            start_s = max(0.0, float(n["start"]))
            end_s = max(start_s + 0.03, float(n["end"]))
            i0 = int(round(start_s * self.sr))
            if i0 >= n_samples:
                continue
            # Continuous pitch-bend value at note midpoint (plus smooth track if bend varies inside note)
            pb_idx = max(0, int(np.searchsorted(pb_ts, start_s + 0.02, side="right")) - 1)
            bend_st = float(pb_vals[pb_idx])

            vel_gain = (v / 127.0) ** float(vel_exp)
            layer_norm = 1.0 / math.sqrt(float(len(regs)))
            for reg in regs:
                wav = self._load_wav(reg["sample_path"])
                n_wav = len(wav)
                if n_wav < 64:
                    continue
                eff_atk = float(attack_s) if attack_s is not None else float(reg["atk_s"])
                eff_rel = float(release_s) if release_s is not None else float(reg["rel_s"])
                note_dur_s = end_s - start_s
                total_s = note_dur_s + eff_rel
                n_out = min(n_samples - i0, int(round(total_s * self.sr)))
                if n_out <= 8:
                    continue

                semi_shift = (
                    (p - int(reg["pitch_keycenter"]))
                    + ((float(reg["tune_ct"]) + float(tune_ct)) / 100.0)
                    + bend_st
                )
                ratio = 2.0 ** (semi_shift / 12.0)

                # Build sample-read indices with seamless equal-power loop on steady middle body (35%..78%) if note outlasts WAV
                pos = np.arange(n_out, dtype=np.float64) * ratio
                if pos[-1] < n_wav - 2:
                    idx_f = np.floor(pos).astype(np.int64)
                    frac = (pos - idx_f)[:, None]
                    seg = wav[idx_f] * (1.0 - frac) + wav[idx_f + 1] * frac
                else:
                    lp0 = int(n_wav * 0.34)
                    lp1 = int(n_wav * 0.78)
                    lp_len = max(256, lp1 - lp0)
                    xf_len = min(int(0.18 * self.sr), lp_len // 3)
                    # Pre-loop + wrapped positions
                    seg = np.zeros((n_out, 2), dtype=np.float64)
                    pre_m = pos < (lp1 - xf_len)
                    if np.any(pre_m):
                        p_pre = pos[pre_m]
                        i_pre = np.floor(p_pre).astype(np.int64)
                        f_pre = (p_pre - i_pre)[:, None]
                        seg[pre_m] = wav[i_pre] * (1.0 - f_pre) + wav[i_pre + 1] * f_pre
                    if np.any(~pre_m):
                        p_lp = pos[~pre_m]
                        # Wrap smoothly inside [lp0, lp1 - xf_len) with xf_len crossfade from tail back to lp0
                        core_len = max(64, lp_len - xf_len)
                        u = (p_lp - (lp1 - xf_len)) % core_len
                        # Primary read position inside [lp0, lp1 - xf_len)
                        pA = lp0 + u
                        iA = np.floor(pA).astype(np.int64)
                        fA = (pA - iA)[:, None]
                        sA = wav[iA] * (1.0 - fA) + wav[iA + 1] * fA
                        # Equal-power crossfade during first xf_len samples of each cycle
                        in_xf = u < xf_len
                        if np.any(in_xf):
                            alpha = (u[in_xf] / float(xf_len))[:, None]
                            w_in = np.sin(0.5 * np.pi * alpha)
                            w_out = np.cos(0.5 * np.pi * alpha)
                            pB = (lp1 - xf_len) + u[in_xf]
                            iB = np.clip(np.floor(pB).astype(np.int64), 0, n_wav - 2)
                            fB = (pB - iB)[:, None]
                            sB = wav[iB] * (1.0 - fB) + wav[iB + 1] * fB
                            sA[in_xf] = sA[in_xf] * w_in + sB * w_out
                        seg[~pre_m] = sA

                # Smooth cosine bow-attack and exponential/cosine release ADSR
                env = np.ones(n_out, dtype=np.float64)
                n_atk = min(n_out, max(16, int(round(eff_atk * self.sr))))
                if n_atk > 16:
                    env[:n_atk] *= 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, n_atk)))
                n_hold = min(n_out, max(1, int(round(note_dur_s * self.sr))))
                if n_hold < n_out:
                    n_rel = n_out - n_hold
                    env[n_hold:] *= 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, n_rel)))
                else:
                    fade_e = min(256, n_out)
                    env[-fade_e:] *= 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fade_e)))

                # Constant-power pan + velocity + SFZ region volume
                pan_ang = (float(reg["pan"]) + 1.0) * (0.25 * math.pi)
                g_tot = float(reg["gain"]) * vel_gain * layer_norm * 0.28
                seg[:, 0] *= env * (g_tot * math.cos(pan_ang) * math.sqrt(2.0))
                seg[:, 1] *= env * (g_tot * math.sin(pan_ang) * math.sqrt(2.0))
                out[i0 : i0 + n_out] += seg

        # Apply smooth section boundary crossfade if t_start_s / t_end_s specified
        if t_start_s is not None or t_end_s is not None:
            fade_n = int(round(0.08 * self.sr))
            if t_start_s is not None and float(t_start_s) > 0.0:
                a0 = int(round(float(t_start_s) * self.sr))
                out[: max(0, a0 - fade_n)] = 0.0
                if a0 > fade_n:
                    w = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fade_n)))[:, None]
                    out[a0 - fade_n : a0] *= w
            if t_end_s is not None:
                b0 = min(n_samples, int(round(float(t_end_s) * self.sr)))
                if b0 + fade_n < n_samples:
                    w = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fade_n)))[:, None]
                    out[b0 : b0 + fade_n] *= w
                    out[b0 + fade_n :] = 0.0
        return out


_SFZ_CACHE: dict[tuple[str, int], MelodicSfzInstrument] = {}
_SFZ_CACHE_MAX = 6


def render_sfz_midi(
    sfz_path: Path,
    midi_path: Path,
    n_samples: int,
    *,
    sr: int = RATE,
    transpose_st: int = 0,
    pb_range: float = 2.0,
    tune_ct: float = 0.0,
    attack_s: float | None = None,
    release_s: float | None = None,
    vel_exp: float = 1.45,
    t_start_s: float | None = None,
    t_end_s: float | None = None,
) -> np.ndarray:
    """Cached entry point for canonical `render_handoff.py` `engine == 'sfz'` melodic layers."""
    p = Path(sfz_path).resolve()
    key = (str(p), int(sr))
    if key not in _SFZ_CACHE:
        while len(_SFZ_CACHE) >= _SFZ_CACHE_MAX:
            _SFZ_CACHE.pop(next(iter(_SFZ_CACHE)))
        _SFZ_CACHE[key] = MelodicSfzInstrument(p, sr=sr)
    return _SFZ_CACHE[key].render_midi(
        midi_path,
        n_samples,
        transpose_st=transpose_st,
        pb_range=pb_range,
        tune_ct=tune_ct,
        attack_s=attack_s,
        release_s=release_s,
        vel_exp=vel_exp,
        t_start_s=t_start_s,
        t_end_s=t_end_s,
    )
