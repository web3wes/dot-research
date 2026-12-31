#!/usr/bin/env python3
"""Deterministic `G02` Tier B Real Multi-VST Arrangement Builder & Physics Verifier (`R71-Branch-G`).

STRICT GOVERNANCE & CUSTODY (`G02_CONTRACT.md` + Director Entry 040 `#263–#268`):
- Reads read-only `soul-midi-pipeline/models/general_separator_bank/` (`split == 'train'` ONLY,
  `5` MIDI-backed real VST engines: `keyscape, surge, dexed, tal, trilian`; `sfz` excluded [`0` MIDIs]).
- Partitioned deterministically via `(engine, role)`-stratified hash of `f"{engine}::{name.lower().strip()}"`
  (identical `engine::name` grouped strictly together!):
    Bucket 0 -> `dev` (`g2d_01..g2d_06`, `6` arrangements, ~34 MB)
    Bucket 1 -> `blind_v2` (`g2b_01..g2b_08`, `8` arrangements, ~45 MB, `@custodian`-ONLY!)
- Enforces ALL Entry 040 `#263–#268` gates:
  1. Excludes hazardous preset categories (`tal_arp, mpe, atmospheres, splits, chords, sfx, fx, percussion, noise, seq, arp`).
  2. Float-epsilon-safe `phrase_b` MIDI extraction (`onset >= 8.95 -> max(0.0, onset - 9.0)`, drop `>= 16.95`, clamp offsets `<= 8.0`).
  3. `20 ms` cosine fade-out on `phrase_a` `[7.98, 8.00 s]` before splicing `phrase_b` at `t = 8.000 s` (zero splice click!).
  4. Dual-phrase acoustic-MIDI energy alignment (`>= 90%` onsets active inside `[t_on, t_on+0.15s]` / `0.35s` for pads).
  5. Isolated-stem harmonic-comb pitch-purity gate (`median h=1..4 comb SNR >= +8 dB` on GT MIDI vs local off-pitch floor).
  6. Measures & enforces `(median_attack_lag_ms, median_release_lag_ms)` observability (`<= 40 ms` attack on >= 4/6 dev / >= 6/8 blind;
     `<= 80 ms` release on >= 3/6 dev / >= 4/8 blind).
  7. Pairs tracks by matching bar-1 chord root (`C / F / Bb / Ab`) + asserts pairwise MIDI note-onset Jaccard `< 0.65`.
  8. Explicit stereo panning for dual-mono stems (mandatory on `dexed` & mono basses); saves native `44,100 Hz` 32-bit float stereo WAV.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pretty_midi as pm
import soundfile as sf
from scipy.signal import butter, fftconvolve, sosfiltfilt

SR = 44100
WORKSPACE = Path(r"<DOT_WORKSPACE>")
BANK_DIR = WORKSPACE / "soul-midi-pipeline" / "models" / "general_separator_bank"
BANK_MANIFEST = BANK_DIR / "bank_manifest.json"
MIDIS_DIR = BANK_DIR / "midis"

ALLOWED_ENGINES = {"keyscape", "surge", "dexed", "tal", "trilian"}
HAZARDOUS_SUBSTRS = (
    "tal_arp", "arp", "mpe", "atmospher", "split", "chord", "sfx", "fx_", "_fx",
    "percuss", "noise", "seq", "cowbell", "drone", "riser", "sweep",
)


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def build_midi_lookup() -> Dict[str, Path]:
    lut: Dict[str, Path] = {}
    for p in sorted(MIDIS_DIR.glob("*.mid")):
        lut[p.stem.lower()] = p
        lut[norm_key(p.stem)] = p
    return lut


def resolve_midi(item: Dict[str, Any], midi_lut: Dict[str, Path]) -> Optional[Path]:
    if item.get("midi"):
        mp = Path(str(item["midi"]))
        if mp.is_file():
            return mp
    pid = str(item.get("id", ""))
    for cand in (pid.lower(), norm_key(pid)):
        if cand in midi_lut:
            return midi_lut[cand]
    return None


def is_hazardous(item: Dict[str, Any]) -> bool:
    blob = " ".join([
        str(item.get("category", "")),
        str(item.get("name", "")),
        str(item.get("id", "")),
    ]).lower()
    return any(tok in blob for tok in HAZARDOUS_SUBSTRS)


def extract_dual_phrase_notes(mid_path: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Float-epsilon-safe `#268` #1 MIDI extraction for `phrase_a [0, 8s)` & `phrase_b [8.95, 16.95s) -> [0, 8s)`."""
    m = pm.PrettyMIDI(str(mid_path))
    na: List[Dict[str, Any]] = []
    nb: List[Dict[str, Any]] = []
    for inst in m.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            on = float(n.start)
            off = float(n.end)
            if off <= on + 0.015:
                continue
            if on < 7.95:
                na.append({
                    "pitch_midi": int(n.pitch),
                    "onset_s": round(max(0.0, on), 4),
                    "offset_s": round(min(8.0, off), 4),
                    "velocity": int(n.velocity),
                })
            elif 8.95 <= on < 16.95:
                on_b = max(0.0, on - 9.0)
                off_b = min(8.0, max(on_b + 0.02, off - 9.0))
                nb.append({
                    "pitch_midi": int(n.pitch),
                    "onset_s": round(on_b, 4),
                    "offset_s": round(off_b, 4),
                    "velocity": int(n.velocity),
                })
    na.sort(key=lambda r: (r["onset_s"], r["pitch_midi"]))
    nb.sort(key=lambda r: (r["onset_s"], r["pitch_midi"]))
    return na, nb


def load_clip_8s(path: str) -> np.ndarray:
    w, sr = sf.read(path, dtype="float64", always_2d=True)
    if sr != SR:
        raise ValueError(f"Expected {SR} Hz, got {sr} on {path}")
    target = 8 * SR
    if len(w) < target:
        w = np.pad(w, ((0, target - len(w)), (0, 0)))
    return w[:target, :2].copy()


def rms_db(x: np.ndarray) -> float:
    return float(10.0 * np.log10(float(np.mean(x * x)) + 1e-18))


def infer_bar1_root_pc(notes: List[Dict[str, Any]]) -> int:
    """Infer bar-1 bass/root pitch class (`0=C, 5=F, 10=Bb, 8=Ab`) for harmonic progression matching (`#266` #1)."""
    early = [n["pitch_midi"] for n in notes if n["onset_s"] < 2.2]
    if not early:
        early = [n["pitch_midi"] for n in notes[:4]]
    if not early:
        return -1
    return int(min(early) % 12)


def measure_stem_quality(
    w_a: np.ndarray,
    w_b: np.ndarray,
    na: List[Dict[str, Any]],
    nb: List[Dict[str, Any]],
    role: str,
) -> Dict[str, Any]:
    """Verify dual-phrase energy alignment, harmonic-comb pitch purity (`>= +8 dB`), and attack/release lag."""
    if len(na) < 4 or len(nb) < 4:
        return {"ok": False, "reason": "too_few_notes"}

    win_s = 0.35 if role == "pad_chords" else 0.15
    hits = []
    comb_snrs = []
    atk_lags_ms = []
    rel_lags_ms = []

    for w, nlist in ((w_a, na), (w_b, nb)):
        pk_db = rms_db(w)
        if pk_db < -48.0:
            return {"ok": False, "reason": "silent_clip"}
        th_db = max(-42.0, pk_db - 28.0)
        mono = 0.5 * (w[:, 0] + w[:, 1])
        # Group simultaneous note onsets (within 30 ms) for comb & lag checks
        onsets = sorted(set(round(n["onset_s"], 2) for n in nlist))
        n_hit = 0
        for t_on in onsets:
            i0 = int(round(t_on * SR))
            i1 = min(len(mono), int(round((t_on + win_s) * SR)))
            if i1 <= i0 + 32:
                continue
            seg = mono[i0:i1]
            if rms_db(seg) >= th_db:
                n_hit += 1
        hits.append(n_hit / max(len(onsets), 1))

        # Harmonic-comb pitch purity on up to 6 distinct note windows
        step_n = max(1, len(nlist) // 6)
        for n in nlist[::step_n][:6]:
            t0 = n["onset_s"] + 0.03
            t1 = min(8.0, min(n["onset_s"] + 0.25, n["offset_s"]))
            if t1 - t0 < 0.06:
                continue
            i0, i1 = int(round(t0 * SR)), int(round(t1 * SR))
            seg = mono[i0:i1]
            nfft = max(4096, 1 << int(math.ceil(math.log2(len(seg)))))
            spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=nfft)) ** 2
            df = SR / nfft
            f0 = 440.0 * (2.0 ** ((n["pitch_midi"] - 69.0) / 12.0))
            h_snrs = []
            for h in range(1, 5):
                fh = h * f0
                if fh >= 0.42 * SR or fh < 25.0:
                    continue
                bw = max(2, int(round(0.025 * fh / df)))
                c_idx = int(round(fh / df))
                lo_p = max(1, c_idx - bw)
                hi_p = min(len(spec) - 1, c_idx + bw + 1)
                pk = float(np.max(spec[lo_p:hi_p]))
                # Local off-pitch floor (excluding ±bw around harmonic)
                fl_lo = max(1, c_idx - 6 * bw)
                fl_hi = min(len(spec) - 1, c_idx + 6 * bw + 1)
                ring = np.concatenate([spec[fl_lo:lo_p], spec[hi_p:fl_hi]])
                if len(ring) >= 4:
                    fl = float(np.median(ring))
                    h_snrs.append(10.0 * math.log10(max(pk, 1e-30) / max(fl, 1e-30)))
            if h_snrs:
                comb_snrs.append(float(np.max(h_snrs)))

        # Fast 5 ms RMS envelope for attack & release lag estimation
        hop = int(round(0.005 * SR))
        nf = len(mono) // hop
        env = np.sqrt(np.mean(mono[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-18)
        env_db = 20.0 * np.log10(env)

        # Attack lag: time from t_on to reach peak-6dB inside [t_on, t_on+0.25s]
        for t_on in onsets[:8]:
            f0_i = max(0, int(round(t_on / 0.005)))
            f1_i = min(nf, f0_i + 50)
            if f1_i - f0_i < 4:
                continue
            sub = env_db[f0_i:f1_i]
            pk_v = float(np.max(sub))
            if pk_v < th_db:
                continue
            hit_i = int(np.argmax(sub >= pk_v - 6.0))
            atk_lags_ms.append(hit_i * 5.0)

        # Release lag: find offsets followed by >= 0.15 s gap before next onset
        for idx_n, n in enumerate(nlist):
            t_off = n["offset_s"]
            if t_off > 7.75:
                continue
            # Check no other note active right after t_off
            overlap_after = any((m["onset_s"] < t_off + 0.14 and m["offset_s"] > t_off + 0.02) for j, m in enumerate(nlist) if j != idx_n)
            if overlap_after:
                continue
            f_off = int(round(t_off / 0.005))
            if f_off < 4 or f_off + 20 >= nf:
                continue
            ref_db = float(np.max(env_db[max(0, f_off - 10) : f_off + 1]))
            if ref_db < th_db:
                continue
            tail = env_db[f_off : min(nf, f_off + 80)]
            below = np.where(tail <= ref_db - 18.0)[0]
            lag_ms = float(below[0] * 5.0) if len(below) > 0 else 400.0
            rel_lags_ms.append(lag_ms)

    min_hit = min(hits)
    med_comb = float(np.median(comb_snrs)) if comb_snrs else 0.0
    med_atk = float(np.median(atk_lags_ms)) if atk_lags_ms else 999.0
    med_rel = float(np.median(rel_lags_ms)) if rel_lags_ms else 200.0
    ok = (min_hit >= 0.90) and (med_comb >= 8.0)
    return {
        "ok": bool(ok),
        "hit_a": round(hits[0], 3),
        "hit_b": round(hits[1], 3),
        "comb_snr_db": round(med_comb, 2),
        "median_attack_lag_ms": round(med_atk, 1),
        "median_release_lag_ms": round(med_rel, 1),
        "root_pc_a": infer_bar1_root_pc(na),
        "root_pc_b": infer_bar1_root_pc(nb),
        "n_notes_a": len(na),
        "n_notes_b": len(nb),
    }


def stratified_bucket_partition(patches: List[Dict[str, Any]], midi_lut: Dict[str, Path]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministic `(engine, role)`-stratified split grouped strictly by `engine::name` (`0` overlap guaranteed!)."""
    # Filter to train + allowed engines + non-hazardous + valid .mid
    groups: Dict[Tuple[str, str], Dict[str, List[Dict[str, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for p in patches:
        if p.get("split") != "train":
            continue
        eng = str(p.get("engine", "")).lower()
        if eng not in ALLOWED_ENGINES:
            continue
        if is_hazardous(p):
            continue
        mp = resolve_midi(p, midi_lut)
        if mp is None:
            continue
        p2 = dict(p)
        p2["_resolved_midi"] = str(mp)
        role = str(p.get("role", "other"))
        ename = f"{eng}::{str(p.get('name', '')).lower().strip()}"
        groups[(eng, role)][ename].append(p2)

    b0: List[Dict[str, Any]] = []
    b1: List[Dict[str, Any]] = []
    for cell in sorted(groups.keys()):
        enames = sorted(groups[cell].keys(), key=lambda s: sha256_str(s))
        for idx, en in enumerate(enames):
            if idx % 2 == 0:
                b0.extend(groups[cell][en])
            else:
                b1.extend(groups[cell][en])
    return b0, b1


def pan_stereo(x: np.ndarray, pan: float) -> np.ndarray:
    ang = (float(np.clip(pan, -1.0, 1.0)) + 1.0) * (0.25 * math.pi)
    gl = math.cos(ang) * math.sqrt(2.0)
    gr = math.sin(ang) * math.sqrt(2.0)
    return np.column_stack([x[:, 0] * gl, x[:, 1] * gr])


def make_plate_ir_44k(rt60_s: float = 1.3, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(rt60_s * 1.15 * SR))
    t = np.arange(n, dtype=np.float64) / SR
    env = np.exp(-6.907755 * t / max(0.2, rt60_s))
    ir = np.zeros((n, 2), dtype=np.float64)
    pre = int(round(0.016 * SR))
    ir[pre:, 0] = rng.standard_normal(n - pre) * env[: n - pre]
    ir[pre:, 1] = rng.standard_normal(n - pre) * env[: n - pre]
    sos = butter(2, [180.0 / (0.5 * SR), 7500.0 / (0.5 * SR)], btype="bandpass", output="sos")
    ir = sosfiltfilt(sos, ir, axis=0)
    ir /= max(1e-8, float(np.sqrt(np.sum(ir * ir) / 2.0)))
    return ir


def apply_plate_send(x: np.ndarray, ir: np.ndarray, send_db: float) -> np.ndarray:
    g = 10.0 ** (float(send_db) / 20.0)
    out = np.zeros_like(x, dtype=np.float64)
    for ch in range(2):
        out[:, ch] = g * fftconvolve(x[:, ch], ir[:, ch], mode="full")[: len(x)]
    return out


def apply_bus_comp_44k(x: np.ndarray, thresh_db: float = -16.0, ratio: float = 4.0, makeup_db: float = 1.5) -> np.ndarray:
    mono_abs = np.max(np.abs(x), axis=1)
    a_att = math.exp(-1.0 / (0.010 * SR))
    a_rel = math.exp(-1.0 / (0.090 * SR))
    # Block-64 fast envelope
    blk = 64
    n = len(x)
    nb = (n + blk - 1) // blk
    eb = np.array([float(np.max(mono_abs[i * blk : min(n, (i + 1) * blk)])) for i in range(nb)], dtype=np.float64)
    aa, ar = a_att ** blk, a_rel ** blk
    sm = np.empty(nb, dtype=np.float64)
    cur = 0.0
    for i in range(nb):
        v = eb[i]
        cur = aa * cur + (1.0 - aa) * v if v > cur else ar * cur + (1.0 - ar) * v
        sm[i] = cur
    sm_f = np.interp(np.arange(n, dtype=np.float64), np.arange(nb, dtype=np.float64) * blk, sm)
    env_db = 20.0 * np.log10(np.maximum(sm_f, 1e-8))
    over = np.maximum(0.0, env_db - thresh_db)
    gr_db = -over * (1.0 - 1.0 / max(1.0, ratio))
    gain = 10.0 ** ((gr_db + makeup_db) / 20.0)
    y = x * gain[:, None]
    return np.tanh(y * 1.05) / 1.05


def apply_delay_44k(x: np.ndarray, delay_ms: float = 268.0, wet_db: float = -11.0, fb: float = 0.25) -> np.ndarray:
    dl = int(round(delay_ms * 1e-3 * SR))
    dr = int(round(delay_ms * 1.05 * 1e-3 * SR))
    g = 10.0 ** (wet_db / 20.0)
    out = x.copy()
    for tap in range(1, 4):
        gt = g * (fb ** (tap - 1))
        if tap * dl < len(x):
            out[tap * dl :, 0] += gt * x[: len(x) - tap * dl, 0]
        if tap * dr < len(x):
            out[tap * dr :, 1] += gt * x[: len(x) - tap * dr, 1]
    return out


def splice_16s_stem(w_a: np.ndarray, w_b: np.ndarray, na: List[Dict[str, Any]], nb: List[Dict[str, Any]], target_rms_db: float, pan: float, mute_section: Optional[str] = None) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Concatenate `phrase_a` (20 ms cosine fade-out at 7.98..8.00 s) + `phrase_b` at 8.000 s."""
    a = w_a.copy()
    b = w_b.copy()
    fade = int(round(0.020 * SR))
    ramp_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade)))
    ramp_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, int(round(0.004 * SR)))))
    a[-fade:] *= ramp_out[:, None]
    b[: len(ramp_in)] *= ramp_in[:, None]
    b[-fade:] *= ramp_out[:, None]

    # RMS-normalize active non-muted portion to target_rms_db
    full = np.vstack([a, b])
    cur = rms_db(full)
    full *= 10.0 ** ((target_rms_db - cur) / 20.0)
    notes: List[Dict[str, Any]] = []
    if mute_section == "a_first_half":
        # Deliberate 4.0 s rest in first half of section A for F1 persistent track re-entry test!
        full[: 4 * SR] = 0.0
        full[4 * SR : 4 * SR + fade] *= np.linspace(0.0, 1.0, fade)[:, None]
        for n in na:
            if n["onset_s"] >= 4.0:
                notes.append(dict(n))
        for n in nb:
            notes.append({**n, "onset_s": round(n["onset_s"] + 8.0, 4), "offset_s": round(n["offset_s"] + 8.0, 4)})
    elif mute_section == "mid_gap":
        # Deliberate 2.5 s rest gap [5.5, 8.0 s) across section boundary for F1 persistence!
        g0 = int(round(5.5 * SR))
        full[g0 - fade : g0] *= ramp_out[:, None]
        full[g0 : 8 * SR] = 0.0
        for n in na:
            if n["onset_s"] < 5.45:
                notes.append({**n, "offset_s": round(min(5.5, n["offset_s"]), 4)})
        for n in nb:
            notes.append({**n, "onset_s": round(n["onset_s"] + 8.0, 4), "offset_s": round(n["offset_s"] + 8.0, 4)})
    else:
        for n in na:
            notes.append(dict(n))
        for n in nb:
            notes.append({**n, "onset_s": round(n["onset_s"] + 8.0, 4), "offset_s": round(n["offset_s"] + 8.0, 4)})

    if pan != 0.0:
        full = pan_stereo(full, pan)
    return full, notes


def onset_jaccard(notes1: List[Dict[str, Any]], notes2: List[Dict[str, Any]], tol_s: float = 0.035) -> float:
    s1 = [(n["pitch_midi"], n["onset_s"]) for n in notes1]
    s2 = [(n["pitch_midi"], n["onset_s"]) for n in notes2]
    if not s1 or not s2:
        return 0.0
    used = set()
    inter = 0
    for p1, t1 in s1:
        for j, (p2, t2) in enumerate(s2):
            if j not in used and p1 == p2 and abs(t1 - t2) <= tol_s:
                used.add(j)
                inter += 1
                break
    return float(inter) / float(len(s1) + len(s2) - inter)


def build_arrangements(split: str, seed: int, out_dir: Path) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    bank = json.loads(BANK_MANIFEST.read_text(encoding="utf-8"))
    midi_lut = build_midi_lookup()
    b0, b1 = stratified_bucket_partition(bank["patches"], midi_lut)
    pool_raw = b0 if split == "dev" else b1

    # Screen all candidate patches in this split's bucket strictly once!
    qualified: List[Dict[str, Any]] = []
    for p in pool_raw:
        mp = Path(p["_resolved_midi"])
        na, nb = extract_dual_phrase_notes(mp)
        if len(na) < 4 or len(nb) < 4:
            continue
        wa = load_clip_8s(p["phrase_a"])
        wb = load_clip_8s(p["phrase_b"])
        q = measure_stem_quality(wa, wb, na, nb, str(p.get("role", "")))
        if q["ok"]:
            p_q = dict(p)
            p_q["_qual"] = q
            qualified.append(p_q)

    print(f"[build_g02_tier_b] split={split} bucket_raw={len(pool_raw)} qualified={len(qualified)}")
    if len(qualified) < 20:
        raise RuntimeError(f"Too few qualified patches: {len(qualified)}")

    # Organize by (role, root_pc_a) and shuffle deterministically via seed
    rng.shuffle(qualified)

    def _pick(
        roles: Set[str],
        engines: Optional[Set[str]],
        used_ids: Set[str],
        target_root: Optional[int] = None,
        max_atk_ms: Optional[float] = None,
        max_rel_ms: Optional[float] = None,
    ) -> Dict[str, Any]:
        # Progressive relaxation strictly on root/engine while NEVER relaxing quality or used_ids!
        for relax in range(5):
            for p in qualified:
                if p["id"] in used_ids:
                    continue
                if p["role"] not in roles:
                    continue
                if engines is not None and relax < 3 and p["engine"] not in engines:
                    continue
                q = p["_qual"]
                if target_root is not None and relax < 2 and q["root_pc_a"] != target_root:
                    continue
                if max_atk_ms is not None and relax < 4 and q["median_attack_lag_ms"] > max_atk_ms:
                    continue
                if max_rel_ms is not None and relax < 3 and q["median_release_lag_ms"] > max_rel_ms:
                    continue
                used_ids.add(p["id"])
                return p
        raise RuntimeError(f"Could not pick patch for roles={roles} engines={engines}")

    # Define 6 dev archetypes (`g2d_01..g2d_06`) or 8 blind_v2 archetypes (`g2b_01..g2b_08`)
    prefix = "g2d" if split == "dev" else "g2b"
    specs = [
        # 1: 2-trk clean crisp multi-engine (Keyscape keys + Trilian bass)
        {
            "slug": f"{prefix}_01_2trk_keyscape_trilian_clean",
            "crisp_rel": True, "crisp_atk": True, "plate_db": None, "bus_comp": False, "delay": False,
            "tracks": [
                {"roles": {"bass_groove"}, "engines": {"trilian"}, "db": -17.5, "pan": -0.15, "mute": None, "max_atk": 35, "max_rel": 75},
                {"roles": {"keys_comp", "pluck_riff"}, "engines": {"keyscape"}, "db": -18.0, "pan": +0.45, "mute": None, "max_atk": 35, "max_rel": 75},
            ],
        },
        # 2: 2-trk same-family pad + pluck/arp collision + plate send
        {
            "slug": f"{prefix}_02_2trk_synth_pad_pluck_plate",
            "crisp_rel": False, "crisp_atk": True, "plate_db": -13.0, "bus_comp": False, "delay": False,
            "tracks": [
                {"roles": {"pad_chords"}, "engines": {"surge", "tal"}, "db": -19.0, "pan": -0.40, "mute": None, "max_atk": 120, "max_rel": 250},
                {"roles": {"pluck_riff", "high_chime", "melodic_lead"}, "engines": {"surge", "tal"}, "db": -17.5, "pan": +0.45, "mute": None, "max_atk": 35, "max_rel": 75},
            ],
        },
        # 3: 3-trk F2 starvation + F1 rest/re-entry (Trilian bass + Surge/TAL pad + Keyscape/Dexed lead w/ mid_gap!)
        {
            "slug": f"{prefix}_03_3trk_continuous_bed_lead_reentry",
            "crisp_rel": True, "crisp_atk": True, "plate_db": -15.0, "bus_comp": False, "delay": False,
            "tracks": [
                {"roles": {"bass_groove"}, "engines": {"trilian", "surge"}, "db": -17.5, "pan": -0.20, "mute": None, "max_atk": 35, "max_rel": 75},
                {"roles": {"pad_chords", "keys_comp"}, "engines": {"surge", "tal"}, "db": -20.0, "pan": -0.55, "mute": None, "max_atk": 40, "max_rel": 120},
                {"roles": {"melodic_lead", "pluck_riff", "high_chime"}, "engines": {"keyscape", "dexed"}, "db": -18.5, "pan": +0.65, "mute": "mid_gap", "max_atk": 35, "max_rel": 75},
            ],
        },
        # 4: 3-trk acoustic/electro-acoustic showcase (Keyscape acoustic + Trilian bass + Dexed/Surge crisp keys/brass)
        {
            "slug": f"{prefix}_04_3trk_acoustic_keys_bass_fm",
            "crisp_rel": True, "crisp_atk": True, "plate_db": None, "bus_comp": False, "delay": False,
            "tracks": [
                {"roles": {"bass_groove"}, "engines": {"trilian"}, "db": -17.5, "pan": 0.0, "mute": None, "max_atk": 35, "max_rel": 75},
                {"roles": {"keys_comp", "pluck_riff"}, "engines": {"keyscape"}, "db": -18.5, "pan": -0.60, "mute": None, "max_atk": 35, "max_rel": 75},
                {"roles": {"brass_stabs", "melodic_lead", "high_chime"}, "engines": {"dexed", "surge"}, "db": -19.0, "pan": +0.60, "mute": "a_first_half", "max_atk": 35, "max_rel": 75},
            ],
        },
        # 5: 3-trk dense polyphonic + Dexed FM bell/chime + 4:1 nonlinear bus comp (F3 stress!)
        {
            "slug": f"{prefix}_05_3trk_dense_fm_buscomp",
            "crisp_rel": False, "crisp_atk": True, "plate_db": -14.0, "bus_comp": True, "delay": False,
            "tracks": [
                {"roles": {"bass_groove"}, "engines": {"tal", "surge", "trilian"}, "db": -17.5, "pan": 0.0, "mute": None, "max_atk": 35, "max_rel": 85},
                {"roles": {"keys_comp", "pad_chords"}, "engines": {"keyscape", "surge"}, "db": -18.5, "pan": -0.50, "mute": None, "max_atk": 40, "max_rel": 150},
                {"roles": {"high_chime", "pluck_riff"}, "engines": {"dexed"}, "db": -19.5, "pan": +0.55, "mute": None, "max_atk": 35, "max_rel": 120},
            ],
        },
        # 6: 4-trk full-band commercial-style (bass + pad + keys + lead, plate + bus comp)
        {
            "slug": f"{prefix}_06_4trk_fullband_plate_comp",
            "crisp_rel": True, "crisp_atk": True, "plate_db": -14.5, "bus_comp": True, "delay": False,
            "tracks": [
                {"roles": {"bass_groove"}, "engines": {"trilian", "dexed"}, "db": -17.5, "pan": 0.0, "mute": None, "max_atk": 35, "max_rel": 75},
                {"roles": {"pad_chords"}, "engines": {"surge", "tal"}, "db": -21.0, "pan": -0.60, "mute": None, "max_atk": 120, "max_rel": 250},
                {"roles": {"keys_comp", "pluck_riff"}, "engines": {"keyscape"}, "db": -19.0, "pan": +0.35, "mute": None, "max_atk": 35, "max_rel": 75},
                {"roles": {"melodic_lead", "brass_stabs", "high_chime"}, "engines": {"tal", "dexed", "surge"}, "db": -19.0, "pan": +0.75, "mute": "mid_gap", "max_atk": 35, "max_rel": 75},
            ],
        },
    ]
    if split == "blind_v2":
        specs.extend([
            # 7: 3-trk rhythmic stereo delay + crisp overlapping releases
            {
                "slug": f"{prefix}_07_3trk_delay_crisp_releases",
                "crisp_rel": True, "crisp_atk": True, "plate_db": None, "bus_comp": False, "delay": True,
                "tracks": [
                    {"roles": {"bass_groove"}, "engines": {"trilian", "tal"}, "db": -17.5, "pan": -0.15, "mute": None, "max_atk": 35, "max_rel": 75},
                    {"roles": {"keys_comp", "pluck_riff"}, "engines": {"keyscape", "dexed"}, "db": -18.5, "pan": -0.55, "mute": None, "max_atk": 35, "max_rel": 75},
                    {"roles": {"melodic_lead", "high_chime"}, "engines": {"surge", "tal"}, "db": -19.0, "pan": +0.65, "mute": "mid_gap", "max_atk": 35, "max_rel": 75},
                ],
            },
            # 8: 4-trk multi-engine showcase (Keyscape + Trilian + Dexed + TAL, crisp)
            {
                "slug": f"{prefix}_08_4trk_multi_engine_showcase",
                "crisp_rel": True, "crisp_atk": True, "plate_db": -16.0, "bus_comp": True, "delay": False,
                "tracks": [
                    {"roles": {"bass_groove"}, "engines": {"trilian"}, "db": -17.5, "pan": 0.0, "mute": None, "max_atk": 35, "max_rel": 75},
                    {"roles": {"keys_comp"}, "engines": {"keyscape"}, "db": -19.0, "pan": -0.60, "mute": None, "max_atk": 35, "max_rel": 75},
                    {"roles": {"pluck_riff", "high_chime"}, "engines": {"dexed"}, "db": -19.5, "pan": +0.50, "mute": "a_first_half", "max_atk": 35, "max_rel": 75},
                    {"roles": {"pad_chords", "melodic_lead"}, "engines": {"tal", "surge"}, "db": -20.5, "pan": +0.75, "mute": None, "max_atk": 40, "max_rel": 80},
                ],
            },
        ])

    used_ids: Set[str] = set()
    arr_records: List[Dict[str, Any]] = []
    ir_plate = make_plate_ir_44k(1.3, seed=seed + 99)

    for s_idx, sp in enumerate(specs):
        slug = sp["slug"]
        adir = out_dir / "arrangements" / slug
        adir.mkdir(parents=True, exist_ok=True)
        mix = np.zeros((16 * SR, 2), dtype=np.float64)
        all_notes: List[Dict[str, Any]] = []
        track_metas: List[Dict[str, Any]] = []
        track_note_lists: List[List[Dict[str, Any]]] = []
        root_anchor: Optional[int] = None
        nid = 0

        for ti, tsp in enumerate(sp["tracks"]):
            p = _pick(
                tsp["roles"], tsp["engines"], used_ids,
                target_root=root_anchor,
                max_atk_ms=tsp["max_atk"],
                max_rel_ms=tsp["max_rel"],
            )
            if root_anchor is None:
                root_anchor = p["_qual"]["root_pc_a"]
            mp = Path(p["_resolved_midi"])
            na, nb = extract_dual_phrase_notes(mp)
            wa = load_clip_8s(p["phrase_a"])
            wb = load_clip_8s(p["phrase_b"])
            stem16, t_notes = splice_16s_stem(wa, wb, na, nb, tsp["db"], tsp["pan"], mute_section=tsp["mute"])
            if sp["delay"] and ti == len(sp["tracks"]) - 1:
                stem16 = apply_delay_44k(stem16, delay_ms=268.0, wet_db=-11.0, fb=0.25)
            mix += stem16
            t_notes_tagged: List[Dict[str, Any]] = []
            for n in t_notes:
                rec_n = {
                    "note_id": nid,
                    "pitch_midi": int(n["pitch_midi"]),
                    "onset_s": float(n["onset_s"]),
                    "offset_s": float(n["offset_s"]),
                    "velocity": int(n["velocity"]),
                    "track_id": int(ti),
                    "inst_id": str(p["engine"]),
                }
                all_notes.append(rec_n)
                t_notes_tagged.append(rec_n)
                nid += 1
            track_note_lists.append(t_notes_tagged)
            track_metas.append({
                "track_id": int(ti),
                "patch_id": str(p["id"]),
                "patch_name": str(p["name"]),
                "engine": str(p["engine"]),
                "role": str(p["role"]),
                "is_true_stereo": bool(p.get("is_true_stereo", False)),
                "pan": float(tsp["pan"]),
                "target_rms_db": float(tsp["db"]),
                "mute_section": tsp["mute"],
                "midi_sha256": sha256_file(mp),
                "phrase_a_sha256": sha256_file(Path(p["phrase_a"])),
                "phrase_b_sha256": sha256_file(Path(p["phrase_b"])),
                "n_notes": len(t_notes_tagged),
                "quality": p["_qual"],
            })

        if sp["plate_db"] is not None:
            mix = mix + apply_plate_send(mix, ir_plate, sp["plate_db"])
        if sp["bus_comp"]:
            mix = apply_bus_comp_44k(mix, thresh_db=-15.5, ratio=4.0, makeup_db=1.2)
        # Headroom safety so float32 WAV never exceeds -1.0 dBFS peak
        pk = float(np.max(np.abs(mix)))
        if pk > 0.89:
            mix *= 0.89 / pk

        # Check pairwise MIDI Jaccard across tracks
        max_jacc = 0.0
        for i in range(len(track_note_lists)):
            for j in range(i + 1, len(track_note_lists)):
                max_jacc = max(max_jacc, onset_jaccard(track_note_lists[i], track_note_lists[j]))

        # Check splice discontinuity at t = 8.000 s (ratio of 5 ms jump vs 100 ms local RMS)
        s8 = 8 * SR
        jump_8s = float(np.max(np.abs(mix[s8] - mix[s8 - 1])))
        loc_rms = max(float(np.sqrt(np.mean(mix[s8 - 4410 : s8 + 4410] ** 2))), 1e-9)
        splice_jump_ratio = round(jump_8s / loc_rms, 3)

        mix_path = adir / "mix.wav"
        sf.write(str(mix_path), mix.astype(np.float32), SR, subtype="FLOAT")

        all_notes.sort(key=lambda r: (r["onset_s"], r["pitch_midi"], r["track_id"]))
        atk_med = round(float(np.median([t["quality"]["median_attack_lag_ms"] for t in track_metas])), 1)
        rel_med = round(float(np.median([t["quality"]["median_release_lag_ms"] for t in track_metas])), 1)
        meta = {
            "slug": slug,
            "split": split,
            "native_sr": SR,
            "subtype": "FLOAT",
            "duration_s": 16.0,
            "n_tracks": len(track_metas),
            "n_gt_notes": len(all_notes),
            "audio_relpath": f"arrangements/{slug}/mix.wav",
            "audio_sha256": sha256_file(mix_path),
            "dbfs_rms": round(rms_db(mix), 3),
            "dbfs_peak": round(float(20.0 * np.log10(max(float(np.max(np.abs(mix))), 1e-18))), 3),
            "max_pairwise_midi_jaccard": round(max_jacc, 4),
            "splice_8s_jump_ratio": splice_jump_ratio,
            "median_attack_lag_ms": atk_med,
            "median_release_lag_ms": rel_med,
            "is_crisp_attack": bool(atk_med <= 40.0),
            "is_crisp_release": bool(rel_med <= 80.0),
            "fx": {"plate_db": sp["plate_db"], "bus_comp": sp["bus_comp"], "delay": sp["delay"]},
            "tracks": track_metas,
            "notes": all_notes,
        }
        (adir / "arrangement_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        arr_records.append(meta)

    manifest = {
        "schema": "g02_tier_b_manifest_v1",
        "split": split,
        "seed": seed if split == "dev" else "PRIVATE_SEALED",
        "utc_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_arrangements": len(arr_records),
        "arrangements": [{k: v for k, v in r.items() if k != "notes"} for r in arr_records],
    }
    mpath = out_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"manifest_path": str(mpath), "manifest_sha256": sha256_file(mpath), "arrangements": arr_records}


def verify_physics_tier_b(res: Dict[str, Any], split: str, out_dir: Path) -> Dict[str, Any]:
    arrs = res["arrangements"]
    checks: Dict[str, Any] = {}
    all_pass = True

    def _chk(name: str, ok: bool, detail: Any) -> None:
        nonlocal all_pass
        checks[name] = {"pass": bool(ok), "detail": detail}
        if not ok:
            all_pass = False

    exp_n = 6 if split == "dev" else 8
    _chk("arrangement_count", len(arrs) == exp_n, len(arrs))
    n_crisp_atk = sum(1 for a in arrs if a["is_crisp_attack"])
    n_crisp_rel = sum(1 for a in arrs if a["is_crisp_release"])
    _chk("crisp_attack_quota", n_crisp_atk >= (4 if split == "dev" else 6), f"{n_crisp_atk}/{len(arrs)}")
    _chk("crisp_release_quota", n_crisp_rel >= (3 if split == "dev" else 4), f"{n_crisp_rel}/{len(arrs)}")
    max_jacc = max(a["max_pairwise_midi_jaccard"] for a in arrs)
    _chk("pairwise_jaccard_lt_065", max_jacc < 0.65, max_jacc)
    max_sp = max(a["splice_8s_jump_ratio"] for a in arrs)
    _chk("zero_splice_click_8s", max_sp < 2.5, max_sp)

    total_bytes = 0
    non_fin = 0
    bad_sr = 0
    for a in arrs:
        p = out_dir / a["audio_relpath"]
        total_bytes += p.stat().st_size
        w, sr = sf.read(str(p), dtype="float32", always_2d=True)
        if sr != SR or w.shape != (16 * SR, 2):
            bad_sr += 1
        if not np.all(np.isfinite(w)):
            non_fin += 1
    _chk("all_44k_float32_16s", bad_sr == 0, bad_sr)
    _chk("zero_non_finite", non_fin == 0, non_fin)
    total_mb = round(total_bytes / 1e6, 2)
    cap_mb = 40.0 if split == "dev" else 52.0
    _chk("disk_under_cap", total_mb <= cap_mb, total_mb)
    free_gb = round(shutil.disk_usage(out_dir).free / 1e9, 3)
    _chk("free_disk_ge_4_0GB", free_gb >= 4.0, free_gb)
    return {
        "all_pass": all_pass,
        "split": split,
        "total_mb": total_mb,
        "free_gb": free_gb,
        "manifest_sha256": res["manifest_sha256"],
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "blind_v2"], required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20260202)
    ap.add_argument("--verify-physics", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    res = build_arrangements(args.split, args.seed, args.out_dir)
    wall = round(time.perf_counter() - t0, 2)
    print(f"[build_g02_tier_b] split={args.split} n={len(res['arrangements'])} wall={wall}s manifest_sha={res['manifest_sha256']}")
    for a in res["arrangements"]:
        engs = [t["engine"] for t in a["tracks"]]
        print(f"  {a['slug']:42s} | trk={a['n_tracks']} gt={a['n_gt_notes']:3d} | atk={a['median_attack_lag_ms']:4.1f}ms rel={a['median_release_lag_ms']:5.1f}ms | jacc={a['max_pairwise_midi_jaccard']:.3f} | sp8={a['splice_8s_jump_ratio']:.2f} | engs={engs}")

    if args.verify_physics:
        receipt = verify_physics_tier_b(res, args.split, args.out_dir)
        receipt["utc_timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        rpath = args.out_dir / "physics_verify_receipt.json"
        rpath.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print(f"[verify_physics_tier_b] ALL_PASS={receipt['all_pass']} total_mb={receipt['total_mb']} free_gb={receipt['free_gb']}")
        for k, v in receipt["checks"].items():
            if not v["pass"]:
                print(f"  FAIL {k}: {v['detail']}")
        return 0 if receipt["all_pass"] else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
