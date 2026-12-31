#!/usr/bin/env python3
"""Read-Only Direct Full-Catalog `Step 3 e_timbre_dry_64` Index (`Stage 4B-2 Arm 2` / `4B-3a`).

Builds and queries a compact, song-agnostic, zero-keyword dry patch index directly inside
byte-frozen `H1_V8_STEP3_FACTORIZED` `e_timbre_dry_64` space across ALL seven installed engines
(permanently excluding Omnisphere):
  - `surge`: ALL pitch-clean `patches_factory/` + acoustic farthest-point `patches_3rdparty/` medoids
  - `sfz`: ALL melodic multi-sampled SFZ patches
  - `keyscape`: RAM-safe Rust host batches (`<= 3`/batch): acoustic farthest-point medoids across all 437 patches
  - `trilian`: RAM-safe Rust host batches (`<= 3`/batch): acoustic farthest-point medoids across all 915 patches
  - `tal`: ALL dry-stripped `TAL-NoiseMaker` `.vststate` presets (`states/tal/*.vststate`)
  - `dexed`: ALL dry `Dexed` DX7 `.vststate` presets (`states/dexed/*.vststate`)
  - `kontakt`: RAM-safe Rust host batches (`<= 2`/batch): `Electri6ity` pure-DI Sustain Only (`SO`) guitars
               (`states/kontakt/*.vststate`) + `states/electri6ity-strat-amped-so.vststate`

Stores per-patch stereo-power 24-band `bark24_db`, odd/even `tilt_odd_db`, sustained-note
`probe_pitch_span_p90_ct`, and `csls_r10` anti-hubness statistics (`Conneau et al. 2018`)
extracted from the exact `3.80 s` dry probe audio so hub/glissando patches are filtered BEFORE
wasting live Rust bounce slots.

All neural embeddings are extracted strictly inside the process-isolated `hybrid_b4_step3_worker.py`
under unmodified `offline_guard_v126(allow_subprocess=False)` (`<= 4.5 GB` VRAM, `NF == 0`,
`45/45` frozen `R71-Branch-G` pins `PRE == POST = True`).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

import numpy as np
from scipy.signal import stft as _scipy_stft

ASS_ROOT = Path(__file__).resolve().parent
DOT_ROOT = ASS_ROOT.parent
if str(ASS_ROOT) not in sys.path:
    sys.path.insert(0, str(ASS_ROOT))

RATE = 44100
DEFAULT_STEP3_INDEX_NPZ = ASS_ROOT / "data" / "step3_timbre_index_v1.npz"
DEFAULT_STEP3_INDEX_META = ASS_ROOT / "data" / "step3_timbre_index_v1_meta.json"
DEFAULT_STEP3_INDEX_V2_NPZ = ASS_ROOT / "data" / "step3_timbre_index_v2.npz"
DEFAULT_STEP3_INDEX_V2_META = ASS_ROOT / "data" / "step3_timbre_index_v2_meta.json"
DEFAULT_PROBE_AUDIO_CACHE_DIR = ASS_ROOT / "data" / "step3_probe_audio_cache"
DEFAULT_PEI_NPZ = ASS_ROOT / "data" / "patch_embeddings_v2.npz"
DEFAULT_PEI_META = ASS_ROOT / "data" / "patch_embeddings_v2_meta.json"


def resolve_step3_index_paths(step3_model_variant: str = "h1_v8_step3_factorized") -> Tuple[Path, Path]:
    """Return `(npz_path, meta_path)` matching the active Step 3 model variant (`v1` frozen vs `v2` Stage 6B)."""
    v = str(step3_model_variant or "h1_v8_step3_factorized").strip().lower()
    if v == "h1_v8_step3_6b":
        return DEFAULT_STEP3_INDEX_V2_NPZ, DEFAULT_STEP3_INDEX_V2_META
    return DEFAULT_STEP3_INDEX_NPZ, DEFAULT_STEP3_INDEX_META

ALL_ALLOWED_ENGINES: Tuple[str, ...] = ("surge", "sfz", "keyscape", "trilian", "tal", "dexed", "kontakt")
FORBIDDEN_ENGINES = frozenset({"omnisphere"})
_BARK_EDGES_HZ: Tuple[float, ...] = (
    20.0, 100.0, 200.0, 300.0, 400.0, 510.0, 630.0, 770.0, 920.0, 1080.0, 1270.0, 1480.0,
    1720.0, 2000.0, 2320.0, 2700.0, 3150.0, 3700.0, 4400.0, 5300.0, 6400.0, 7700.0, 9500.0,
    12000.0, 15500.0,
)

_INDEX_CACHE_BY_PATH: Dict[Tuple[str, str], Tuple[np.ndarray, Dict[str, Any], Dict[str, np.ndarray]]] = {}


def clear_step3_index_cache() -> None:
    _INDEX_CACHE_BY_PATH.clear()


def compute_probe_acoustic_descriptors(
    wav_st: np.ndarray,
    notes: Sequence[Dict[str, Any]],
    *,
    sr: int = RATE,
    a4_ref_hz: float = 440.0,
) -> Dict[str, Any]:
    """Compute exact stereo-power (`0.5*(P_L+P_R)`) 24-band centered Bark profile, odd/even harmonic tilt,
    sustained-note `f0` pitch-instability span (`p90_ct`), and stereo Side share (%) for anti-hubness pre-filtering.
    """
    from hybrid_step3_patch_retriever import measure_framewise_f0_pitch_instability_ct

    x = np.asarray(wav_st, dtype=np.float64)
    if x.ndim == 1:
        x = np.column_stack([x, x])
    elif x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    else:
        x = x[:, :2]
    n_s = int(x.shape[0])
    if n_s < 2048:
        return {
            "bark24_db": np.zeros(24, dtype=np.float32),
            "tilt_odd_db": 0.0,
            "probe_pitch_span_p90_ct": 0.0,
            "side_share_pct": 0.0,
        }

    # Stereo Side share (%)
    m_sig = 0.5 * (x[:, 0] + x[:, 1])
    s_sig = 0.5 * (x[:, 0] - x[:, 1])
    em = float(np.sum(m_sig * m_sig))
    es = float(np.sum(s_sig * s_sig))
    side_pct = 100.0 * es / max(em + es, 1e-18)

    # 24-band stereo-power Bark profile (mean-centered across active bands for exact gain-invariant shape L1)
    f, _, ZL = _scipy_stft(x[:, 0].astype(np.float32), fs=sr, nperseg=2048, noverlap=1024)
    _, _, ZR = _scipy_stft(x[:, 1].astype(np.float32), fs=sr, nperseg=2048, noverlap=1024)
    P = 0.5 * ((ZL.real ** 2 + ZL.imag ** 2) + (ZR.real ** 2 + ZR.imag ** 2)).astype(np.float64)
    ef = P.sum(axis=0)
    act = ef > max(1e-12, float(np.percentile(ef, 95)) * 0.02)
    if int(np.sum(act)) < 2:
        act = np.ones_like(ef, dtype=bool)
    P_m = P[:, act].mean(axis=1)
    bark = np.zeros(24, dtype=np.float64)
    for bi in range(24):
        msk = (f >= _BARK_EDGES_HZ[bi]) & (f < _BARK_EDGES_HZ[bi + 1])
        if np.any(msk):
            bark[bi] = float(P_m[msk].sum())
    pk_b = max(float(np.max(bark)), 1e-14)
    floor_b = pk_b * 1e-6
    bark_db = 10.0 * np.log10(bark + floor_b)
    aud_b = bark > pk_b * 1e-4
    ref_lvl = float(np.mean(bark_db[aud_b])) if np.any(aud_b) else float(np.mean(bark_db))
    bark_rel = np.clip(bark_db - ref_lvl, -48.0, 24.0).astype(np.float32)

    # Odd-vs-even harmonic tilt (H1+H3+H5 vs H2+H4) over active notes using 4096-pt stereo-power STFT
    f4, t4, ZL4 = _scipy_stft(x[:, 0].astype(np.float32), fs=sr, nperseg=4096, noverlap=3584, boundary=None, padded=False)
    _, _, ZR4 = _scipy_stft(x[:, 1].astype(np.float32), fs=sr, nperseg=4096, noverlap=3584, boundary=None, padded=False)
    P4 = 0.5 * ((ZL4.real ** 2 + ZL4.imag ** 2) + (ZR4.real ** 2 + ZR4.imag ** 2)).astype(np.float64)
    df4 = float(f4[1] - f4[0]) if len(f4) >= 2 else (float(sr) / 4096.0)
    dt4 = float(t4[1] - t4[0]) if len(t4) >= 2 else (512.0 / float(sr))
    t0_4 = float(t4[0]) if len(t4) > 0 else 0.0
    tilts: List[float] = []
    for nt in notes:
        pm = int(round(float(nt.get("pitch", nt.get("pitch_midi", 60)))))
        st_s = float(nt.get("start", nt.get("onset_s", 0.0)))
        en_s = float(nt.get("end", nt.get("offset_s", st_s)))
        if en_s - st_s < 0.12 or pm < 24 or pm > 96:
            continue
        i0 = max(0, int(round((st_s + 0.03 - t0_4) / max(dt4, 1e-6))))
        i1 = min(P4.shape[1], int(round((min(en_s, st_s + 1.2) - t0_4) / max(dt4, 1e-6))))
        if i1 <= i0 + 1:
            continue
        spec = P4[:, i0:i1].mean(axis=1)
        f0 = float(a4_ref_hz) * (2.0 ** ((pm - 69.0) / 12.0))
        odd_e, even_e = 0.0, 0.0
        for h in range(1, 6):
            fh = f0 * float(h)
            if fh >= 0.44 * float(sr):
                break
            k_lo = max(1, int(math.floor((fh * (2.0 ** (-0.45 / 12.0))) / df4)))
            k_hi = min(len(spec) - 1, int(math.ceil((fh * (2.0 ** (0.45 / 12.0))) / df4)))
            he = float(np.max(spec[k_lo : k_hi + 1])) if k_hi >= k_lo else 0.0
            if h % 2 == 1:
                odd_e += he
            else:
                even_e += he
        if odd_e + even_e > 1e-18:
            tilts.append(10.0 * math.log10((odd_e + 1e-18) / (even_e + 1e-18)))
    tilt_odd = float(np.median(tilts)) if tilts else 0.0

    # Sustained-note f0 pitch-instability span (catches glissando / heavy-LFO-detune hubs!)
    ps = measure_framewise_f0_pitch_instability_ct(x.astype(np.float32), notes, sr=sr, a4_ref_hz=a4_ref_hz)
    p90_ct = float(ps.get("p90_pitch_span_ct", 0.0) or 0.0)

    return {
        "bark24_db": bark_rel,
        "tilt_odd_db": round(float(np.clip(tilt_odd, -24.0, 24.0)), 3),
        "probe_pitch_span_p90_ct": round(float(p90_ct), 2),
        "side_share_pct": round(float(side_pct), 2),
    }


def compute_csls_hubness_r_k(e_mat: np.ndarray, k: int = 10) -> np.ndarray:
    """Compute exact Conneau et al. (2018) CSLS mean top-k neighbor cosine `r_k(x)` for anti-hubness."""
    m = _l2_norm_rows(e_mat)
    n = int(m.shape[0])
    if n <= 1:
        return np.zeros((n,), dtype=np.float32)
    kk = max(1, min(int(k), n - 1))
    sim = (m.astype(np.float64) @ m.astype(np.float64).T)
    np.fill_diagonal(sim, -2.0)
    part = np.partition(sim, n - kk, axis=1)[:, n - kk :]
    return np.mean(part, axis=1).astype(np.float32)


def _l2_norm_rows(mat: np.ndarray) -> np.ndarray:
    m = np.asarray(mat, dtype=np.float64)
    nrms = np.linalg.norm(m, axis=1, keepdims=True)
    return (m / np.maximum(nrms, 1e-12)).astype(np.float32)


def _http_post_json(url: str, payload: Dict[str, Any], timeout: float = 180.0) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_probe_notes(is_bass: bool, is_mono: bool) -> Tuple[List[Dict[str, Any]], float]:
    """Deterministic `3.8 s` dry sounding note schedule for `e_timbre_dry_64` indexing."""
    if is_bass:
        notes = [
            {"pitch": 40, "start": 0.12, "end": 0.88, "vel": 96},
            {"pitch": 45, "start": 1.08, "end": 1.92, "vel": 96},
            {"pitch": 48, "start": 2.12, "end": 2.98, "vel": 96},
        ]
    elif is_mono:
        notes = [
            {"pitch": 48, "start": 0.12, "end": 0.88, "vel": 92},
            {"pitch": 60, "start": 1.08, "end": 1.92, "vel": 92},
            {"pitch": 67, "start": 2.12, "end": 2.98, "vel": 92},
        ]
    else:
        notes = [
            {"pitch": 48, "start": 0.12, "end": 0.88, "vel": 92},
            {"pitch": 60, "start": 1.08, "end": 1.95, "vel": 92},
            {"pitch": 64, "start": 1.08, "end": 1.95, "vel": 90},
            {"pitch": 67, "start": 1.08, "end": 1.95, "vel": 90},
            {"pitch": 72, "start": 2.15, "end": 2.98, "vel": 92},
        ]
    return notes, 3.80


def _farthest_point_acoustic_select(
    patch_indices: Sequence[int],
    patch_vecs: np.ndarray,
    k: int,
) -> List[int]:
    """Purely acoustic farthest-point diversity selection in 50-D `patch_embeddings_v2` space (ZERO keywords)."""
    n = len(patch_indices)
    if n <= k:
        return list(patch_indices)
    sub = _l2_norm_rows(patch_vecs[list(patch_indices)])
    # Start from the patch closest to the global centroid (most representative anchor)
    cent = np.mean(sub, axis=0)
    cent = cent / max(float(np.linalg.norm(cent)), 1e-12)
    first_local = int(np.argmax(sub @ cent))
    chosen_local = [first_local]
    # Track max similarity to any chosen point (minimize max_sim == maximize min cosine distance)
    max_sim = (sub @ sub[first_local]).astype(np.float64)
    for _ in range(1, int(k)):
        max_sim[chosen_local[-1]] = 2.0
        nxt = int(np.argmin(max_sim))
        chosen_local.append(nxt)
        sim_n = (sub @ sub[nxt]).astype(np.float64)
        max_sim = np.maximum(max_sim, sim_n)
    return [int(patch_indices[i]) for i in chosen_local]


def _compute_patch_mean_acoustic_vecs(pei_npz: Path, n_patches: int) -> Tuple[np.ndarray, np.ndarray]:
    """Aggregate probe vectors per patch into `(n_patches, D)` acoustic vectors + median probe pitch."""
    z = np.load(str(pei_npz), allow_pickle=False)
    vecs = np.asarray(z["embeddings"], dtype=np.float32)
    pidx = np.asarray(z["probe_patch_idx"], dtype=np.int64)
    pitches = np.asarray(z["probe_pitch"], dtype=np.float32) if "probe_pitch" in z.files else np.full(len(pidx), 60.0, dtype=np.float32)
    D = int(vecs.shape[1])
    out = np.zeros((n_patches, D), dtype=np.float64)
    cnt = np.zeros(n_patches, dtype=np.int64)
    p_sum = np.zeros(n_patches, dtype=np.float64)
    for i in range(len(pidx)):
        pi = int(pidx[i])
        if 0 <= pi < n_patches:
            out[pi] += vecs[i]
            p_sum[pi] += float(pitches[i])
            cnt[pi] += 1
    out = out / np.maximum(cnt[:, None], 1)
    med_p = np.where(cnt > 0, p_sum / np.maximum(cnt, 1), 60.0).astype(np.float32)
    return _l2_norm_rows(out), med_p


def _render_surge_probe(
    fxp_rel: str,
    notes: Sequence[Dict[str, Any]],
    dur_s: float,
    midi_path: Optional[Path] = None,
) -> Optional[np.ndarray]:
    import audio_midi_pro as amp
    import vst_host as vh

    n_samps = int(round(dur_s * RATE))
    if midi_path is not None and Path(midi_path).is_file():
        arr = vh.render_surge_midi(fxp_rel, midi_path, n_samps, pb_range=2.0, min_dur_s=0.05, min_vel_keep=1)
    else:
        with tempfile.TemporaryDirectory(prefix="s3idx_srg_") as td:
            mp = Path(td) / "probe.mid"
            amp.write_midi_notes(mp, list(notes))
            arr = vh.render_surge_midi(fxp_rel, mp, n_samps, pb_range=2.0, min_dur_s=0.05, min_vel_keep=1)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr]).astype(np.float32)
    if len(arr) < n_samps:
        arr = np.vstack([arr, np.zeros((n_samps - len(arr), 2), dtype=np.float32)])
    return np.ascontiguousarray(arr[:n_samps], dtype=np.float32)


def _render_sfz_probe(sfz_rel: str, notes: Sequence[Dict[str, Any]], dur_s: float, transpose_st: int = 0) -> Optional[np.ndarray]:
    import audio_midi_pro as amp
    import sfz_melodic_engine as sfz_m

    sfz_p = Path(sfz_rel)
    if not sfz_p.is_absolute():
        cand = DOT_ROOT / sfz_rel
        sfz_p = cand if cand.is_file() else (ASS_ROOT / sfz_rel)
    if not sfz_p.is_file():
        return None
    n_samps = int(round(dur_s * RATE))
    with tempfile.TemporaryDirectory(prefix="s3idx_sfz_") as td:
        mp = Path(td) / "probe.mid"
        amp.write_midi_notes(mp, list(notes))
        arr = sfz_m.render_sfz_midi(
            sfz_p, mp, n_samps, sr=RATE, transpose_st=int(transpose_st), pb_range=2.0, tune_ct=0.0,
        )
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr]).astype(np.float32)
    if len(arr) < n_samps:
        arr = np.vstack([arr, np.zeros((n_samps - len(arr), 2), dtype=np.float32)])
    return np.ascontiguousarray(arr[:n_samps], dtype=np.float32)


def _render_kontakt_isolated_probes(
    items: Sequence[Dict[str, Any]],
    *,
    batch_size: int = 2,
) -> Dict[int, np.ndarray]:
    """Render Kontakt 8 `.vststate` dry probes in OS-isolated `<= 2`-load subprocesses via `.venv` Pedalboard.

    Avoids Kontakt 8's Windows `bmemory.cpp DoVMUnLock` reload deadlock inside long-lived `stem-desk-host.exe`,
    guaranteeing 0 MB sample leak and zero daemon hangs!
    """
    import subprocess
    import soundfile as sf

    venv_py = ASS_ROOT / ".venv" / "Scripts" / "python.exe"
    if not venv_py.is_file():
        return {}
    out: Dict[int, np.ndarray] = {}
    with tempfile.TemporaryDirectory(prefix="s3idx_k8_") as td:
        td_p = Path(td)
        for b0 in range(0, len(items), max(1, min(2, int(batch_size)))):
            batch = items[b0 : b0 + max(1, min(2, int(batch_size)))]
            jobs = []
            for loc_i, it in enumerate(batch):
                notes, dur_s = build_probe_notes(bool(it["is_bass"]), bool(it["is_mono"]))
                _lyr_it = it.get("layer") or {}
                _pv_it = _lyr_it.get("probe_vel")
                _vr_it = _lyr_it.get("vel_range")
                if _pv_it is not None:
                    _pv_i = max(1, min(127, int(_pv_it)))
                    notes = [{**nt, "vel": _pv_i} for nt in notes]
                elif isinstance(_vr_it, (list, tuple)) and len(_vr_it) == 2:
                    _vlo, _vhi = int(_vr_it[0]), int(_vr_it[1])
                    notes = [
                        {
                            **nt,
                            "vel": max(
                                1,
                                min(
                                    127,
                                    int(round(_vlo + ((max(1, min(127, int(nt.get("vel", 92)))) - 1.0) / 126.0) * (_vhi - _vlo))),
                                ),
                            ),
                        }
                        for nt in notes
                    ]
                st_rel = str(_lyr_it.get("state") or it.get("patch") or "")
                st_p = Path(st_rel)
                if not st_p.is_absolute():
                    st_p = ASS_ROOT / st_rel
                if not st_p.is_file():
                    continue
                wav_p = td_p / f"k8_{b0 + loc_i:04d}.wav"
                jobs.append({
                    "idx": b0 + loc_i,
                    "state": str(st_p.resolve()),
                    "notes": notes,
                    "dur_s": float(dur_s),
                    "out_wav": str(wav_p),
                })
            if not jobs:
                continue
            spec_p = td_p / f"jobs_{b0:04d}.json"
            spec_p.write_text(json.dumps(jobs), encoding="utf-8")
            worker_code = (
                "import ctypes, json, pathlib, sys, time\n"
                "import numpy as np\n"
                "import soundfile as sf\n"
                f"sys.path.insert(0, {str(ASS_ROOT)!r})\n"
                "import vst_host as vh\n"
                "from pedalboard import load_plugin\n"
                "jobs = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
                "plg = load_plugin(str(vh.find_vst3('Kontakt 8.vst3')))\n"
                "for j in jobs:\n"
                "    plg.raw_state = pathlib.Path(j['state']).read_bytes()\n"
                "    vh._pump_host_events(2.0)\n"
                "    _ = plg([], duration=0.1, sample_rate=44100, reset=False, buffer_size=512)\n"
                "    vh._pump_host_events(1.5)\n"
                "    evs = []\n"
                "    for nt in j['notes']:\n"
                "        p = max(0, min(127, int(nt['pitch']))); v = max(1, min(127, int(nt.get('vel', 92))))\n"
                "        evs.append((bytes((0x90, p, v)), float(nt['start'])))\n"
                "        evs.append((bytes((0x80, p, 0)), float(nt['end'])))\n"
                "    y = plg(evs, duration=float(j['dur_s']), sample_rate=44100, reset=False, buffer_size=512).T.astype(np.float32)\n"
                "    if float(np.sqrt(np.mean(y**2)) + 1e-12) < 1e-3:\n"
                "        vh._pump_host_events(3.0)\n"
                "        y = plg(evs, duration=float(j['dur_s']), sample_rate=44100, reset=False, buffer_size=512).T.astype(np.float32)\n"
                "    sf.write(j['out_wav'], y, 44100, subtype='FLOAT')\n"
            )
            try:
                subprocess.run(
                    [str(venv_py), "-u", "-B", "-c", worker_code, str(spec_p)],
                    check=True,
                    timeout=180,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception as exc:
                print(f"  [Step3Index] WARN Kontakt isolated batch {b0} failed: {exc}", flush=True)
                continue
            for j in jobs:
                wp = Path(j["out_wav"])
                if wp.is_file():
                    arr, _ = sf.read(str(wp), dtype="float32", always_2d=True)
                    n_tgt = int(round(float(j["dur_s"]) * RATE))
                    if arr.shape[1] == 1:
                        arr = np.repeat(arr, 2, axis=1)
                    if len(arr) < n_tgt:
                        arr = np.vstack([arr, np.zeros((n_tgt - len(arr), 2), dtype=np.float32)])
                    out[int(j["idx"])] = np.ascontiguousarray(arr[:n_tgt, :2], dtype=np.float32)
    return out


def _render_rust_batch_probes(
    items: Sequence[Dict[str, Any]],
    live_host_url: str,
    batch_size: int = 3,
) -> Dict[int, np.ndarray]:
    """Render heavy VST3 (`keyscape`, `trilian`) dry probes in RAM-safe Rust host batches."""
    import audio_midi_pro as amp
    import fx_chains as fx

    out: Dict[int, np.ndarray] = {}
    with tempfile.TemporaryDirectory(prefix="s3idx_rust_") as td:
        td_p = Path(td)
        h_dir = td_p / "handoff"
        o_dir = td_p / "out"
        c_dir = td_p / "clips"
        m_dir = td_p / "midis"
        for d in (h_dir, o_dir, c_dir, m_dir):
            d.mkdir(parents=True, exist_ok=True)

        # Write shared probe MIDIs (`poly`, `mono`, `bass`): Rust host applies each layer's
        # `transpose_st` directly to written MIDI pitches so the sounding audio matches `notes`!
        midi_cache: Dict[Tuple[bool, bool], Path] = {}
        for is_b in (False, True):
            for is_m in (False, True):
                notes, _ = build_probe_notes(is_b, is_m)
                mp = m_dir / f"probe_b{int(is_b)}_m{int(is_m)}.mid"
                amp.write_midi_notes(mp, notes)
                midi_cache[(is_b, is_m)] = mp

        for b0 in range(0, len(items), batch_size):
            batch = items[b0 : b0 + batch_size]
            rec_tracks = []
            rm_tracks = []
            for loc_i, it in enumerate(batch):
                ak = f"idx_{b0 + loc_i:04d}"
                lyr = copy.deepcopy(it["layer"])
                lyr["gain"] = 1.0
                lyr["pb_range"] = 2.0
                mp = midi_cache[(bool(it["is_bass"]), bool(it["is_mono"]))]
                rec_tracks.append({
                    "key": ak,
                    "midi": str(mp.resolve()),
                    "width": 1.0,
                    "layers": [lyr],
                    "post_fx": {"room_wet": 0.0, "mono_out": False},
                })
                rm_tracks.append({"key": ak})

            slug = f"s3idx_b{b0:04d}"
            rec_p = td_p / f"rec_{b0:04d}.json"
            rm_p = o_dir / "render_manifest.json"
            rec_p.write_text(json.dumps({"song_slug": slug, "tracks": rec_tracks}, indent=2), encoding="utf-8")
            rm_p.write_text(json.dumps({"duration_s": 4.2, "bpm": 120.0, "tracks": rm_tracks}, indent=2), encoding="utf-8")
            try:
                _http_post_json(
                    f"{live_host_url}/api/native/load_song",
                    {
                        "slug": slug, "sync": True, "force": True,
                        "handoff_dir": str(h_dir.resolve()),
                        "out_dir": str(o_dir.resolve()),
                        "recipe_path": str(rec_p.resolve()),
                    },
                    timeout=180.0,
                )
            except Exception as exc:
                print(f"  [Step3Index] WARN batch {b0} load_song failed: {exc}", flush=True)
                continue

            for loc_i, it in enumerate(batch):
                ak = f"idx_{b0 + loc_i:04d}"
                mp = midi_cache[(bool(it["is_bass"]), bool(it["is_mono"]))]
                clip_w = c_dir / f"{ak}.wav"
                eng_l = str(it.get("engine", "")).lower()
                try:
                    arr_ok: Optional[np.ndarray] = None
                    for attempt in range(2):
                        _http_post_json(
                            f"{live_host_url}/api/native/render_clip",
                            {
                                "track_key": ak, "t_start": 0.0, "t_end": 3.80,
                                "out_wav": str(clip_w), "midi_path": str(mp.resolve()),
                            },
                            timeout=90.0,
                        )
                        if clip_w.is_file():
                            arr = fx.load_44k(clip_w).astype(np.float32)
                            n_tgt = int(round(3.80 * RATE))
                            if len(arr) < n_tgt:
                                arr = np.vstack([arr, np.zeros((n_tgt - len(arr), 2), dtype=np.float32)])
                            arr = np.ascontiguousarray(arr[:n_tgt], dtype=np.float32)
                            rms_lin = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
                            if rms_lin >= 1.8e-3 or attempt == 1 or eng_l not in ("keyscape", "trilian"):
                                arr_ok = arr
                                break
                            # Spectrasonics async disk-preload race recovery: wait & retry once
                            time.sleep(3.5)
                    if arr_ok is not None:
                        out[b0 + loc_i] = arr_ok
                except Exception as exc:
                    print(f"  [Step3Index] WARN render {it['name']}: {exc}", flush=True)
    return out


def _probe_cache_path(cache_dir: Optional[Path], engine: str, patch: str) -> Optional[Path]:
    if cache_dir is None:
        return None
    import hashlib as _hl_pc
    h16 = _hl_pc.sha256(f"{engine.lower()}::{patch}".encode("utf-8")).hexdigest()[:16]
    return Path(cache_dir) / f"{engine.lower()}_{h16}.flac"


def build_step3_timbre_index(
    *,
    live_host_url: str = "http://127.0.0.1:8767",
    n_keyscape: int = 80,
    n_trilian: int = 75,
    n_surge_3rdparty: int = 80,
    include_surge_factory: bool = True,
    include_sfz: bool = True,
    include_tal: bool = True,
    include_dexed: bool = True,
    include_kontakt: bool = True,
    reuse_existing: bool = True,
    step3_model_variant: str = "h1_v8_step3_factorized",
    probe_audio_cache_dir: Optional[Path] = DEFAULT_PROBE_AUDIO_CACHE_DIR,
    seed_from_meta: Optional[Path] = None,
    seed_exact_roster: bool = False,
    populate_cache_only: bool = False,
    out_npz: Optional[Path] = None,
    out_meta: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build compact read-only `e_timbre_dry_64` index across ALL 7 installed engines (ZERO Omnisphere)."""
    import audio_midi_pro as amp
    import hybrid_b4_step3_bridge as hb4
    import patch_embedding_index as pei
    import soundfile as sf

    s3_var = str(step3_model_variant or "h1_v8_step3_factorized").strip().lower()
    def_npz, def_meta = resolve_step3_index_paths(s3_var)
    out_npz = Path(out_npz) if out_npz is not None else def_npz
    out_meta = Path(out_meta) if out_meta is not None else def_meta
    if probe_audio_cache_dir is not None:
        Path(probe_audio_cache_dir).mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    pins_pre = hb4.verify_frozen_r71_pins()
    meta_v2 = json.loads(DEFAULT_PEI_META.read_text(encoding="utf-8"))
    patches_v2 = meta_v2["patches"]
    p_vecs, p_med_pitch = _compute_patch_mean_acoustic_vecs(DEFAULT_PEI_NPZ, len(patches_v2))

    # Optional resume/reuse ONLY for cached entries that already carry full Arm 2 anti-hubness descriptors!
    cached_by_key: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray, Dict[str, Any]]] = {}
    if (not populate_cache_only) and reuse_existing and out_npz.is_file() and out_meta.is_file():
        try:
            z_old = np.load(str(out_npz), allow_pickle=False)
            if "bark24_db" in z_old.files and "probe_pitch_span_p90_ct" in z_old.files:
                e_old = np.asarray(z_old["e_timbre_dry_64"], dtype=np.float32)
                b_old = np.asarray(z_old["bark24_db"], dtype=np.float32)
                m_old = json.loads(out_meta.read_text(encoding="utf-8"))
                ents_old = m_old.get("entries") or []
                if len(e_old) == len(ents_old) and len(b_old) == len(ents_old):
                    for r_i, ent in enumerate(ents_old):
                        if str(ent.get("engine", "")).lower() in FORBIDDEN_ENGINES:
                            continue
                        if ent.get("probe_pitch_span_p90_ct") is not None and ent.get("tilt_odd_db") is not None:
                            cached_by_key[(str(ent.get("engine", "")), str(ent.get("patch", "")))] = (
                                e_old[r_i], b_old[r_i], dict(ent),
                            )
                    if cached_by_key:
                        print(f"[Step3Index] Reusing {len(cached_by_key)} existing descriptor-complete patches from {out_npz.name}.", flush=True)
        except Exception as _re_exc:
            print(f"[Step3Index] WARN could not reuse existing index ({_re_exc}); rebuilding fresh.", flush=True)

    selected: List[Dict[str, Any]] = []
    seen_sel: set[Tuple[str, str]] = set()

    def _add_sel(item: Dict[str, Any]) -> None:
        eng = str(item.get("engine", "")).lower()
        assert eng not in FORBIDDEN_ENGINES, f"Forbidden engine {eng} in Step 3 index!"
        key = (eng, str(item.get("patch", "")))
        if not key[1] or key in seen_sel:
            return
        seen_sel.add(key)
        selected.append(item)

    if seed_exact_roster and seed_from_meta is not None and Path(seed_from_meta).is_file():
        sm_doc = json.loads(Path(seed_from_meta).read_text(encoding="utf-8"))
        for c_ent in (sm_doc.get("entries") or []):
            c_eng = str(c_ent.get("engine", "")).lower()
            c_pat = str(c_ent.get("patch", ""))
            if c_eng in FORBIDDEN_ENGINES or (c_eng, c_pat) in seen_sel:
                continue
            _add_sel({
                "engine": c_eng,
                "name": str(c_ent.get("name") or c_pat),
                "patch": c_pat,
                "layer": copy.deepcopy(c_ent.get("layer") or {}),
                "is_mono": bool(c_ent.get("is_mono", False)),
                "is_bass": bool(c_ent.get("is_bass", False)),
                "med_pitch": float(c_ent.get("med_pitch", 60.0)),
                "is_amped": bool(c_ent.get("is_amped", False)),
                "articulation": str(c_ent.get("articulation", "sustain")),
                "orig_patch_idx": -1,
            })
        include_surge_factory = False
        n_surge_3rdparty = 0
        include_sfz = False
        n_keyscape = 0
        n_trilian = 0
        include_tal = False
        include_dexed = False
        include_kontakt = False

    # 1a. ALL pitch-clean Surge XT factory patches (zero keyword selection!)
    if include_surge_factory:
        for pi, p in enumerate(patches_v2):
            if p.get("excluded") or p.get("engine") != "surge":
                continue
            lyr = dict(p.get("layer") or {})
            p_str = str(lyr.get("patch") or "")
            if not p_str.startswith("patches_factory/"):
                continue
            is_mono = bool(p.get("monophonic", False))
            if p_str.lower().endswith(".fxp"):
                chk = pei.inspect_surge_fxp_pitch_integrity(p_str, allow_mono=is_mono)
                if not chk.get("ok"):
                    continue
            med_p = float(p_med_pitch[pi])
            _add_sel({
                "engine": "surge",
                "name": str(p.get("name") or Path(p_str).stem),
                "patch": p_str,
                "layer": {"engine": "surge", "patch": p_str, "transpose_st": 0},
                "is_mono": is_mono,
                "is_bass": bool(med_p <= 48.0),
                "med_pitch": round(med_p, 2),
                "orig_patch_idx": pi,
            })

    # 1b. Purely acoustic farthest-point pitch-clean Surge XT 3rdparty medoids
    if int(n_surge_3rdparty) > 0:
        s3p_idxs = []
        for pi, p in enumerate(patches_v2):
            if p.get("excluded") or p.get("engine") != "surge":
                continue
            lyr = dict(p.get("layer") or {})
            p_str = str(lyr.get("patch") or "")
            if not p_str.startswith("patches_3rdparty/"):
                continue
            is_mono = bool(p.get("monophonic", False))
            if p_str.lower().endswith(".fxp"):
                chk = pei.inspect_surge_fxp_pitch_integrity(p_str, allow_mono=is_mono)
                if not chk.get("ok"):
                    continue
            s3p_idxs.append(pi)
        if s3p_idxs:
            for pi in _farthest_point_acoustic_select(s3p_idxs, p_vecs, int(n_surge_3rdparty)):
                p = patches_v2[pi]
                lyr = dict(p.get("layer") or {})
                p_str = str(lyr.get("patch") or "")
                med_p = float(p_med_pitch[pi])
                _add_sel({
                    "engine": "surge",
                    "name": str(p.get("name") or Path(p_str).stem),
                    "patch": p_str,
                    "layer": {"engine": "surge", "patch": p_str, "transpose_st": 0},
                    "is_mono": bool(p.get("monophonic", False)),
                    "is_bass": bool(med_p <= 48.0),
                    "med_pitch": round(med_p, 2),
                    "orig_patch_idx": pi,
                })

    # 2. ALL melodic SFZ instruments
    if include_sfz:
        for pi, p in enumerate(patches_v2):
            if p.get("excluded") or p.get("engine") != "sfz":
                continue
            lyr = dict(p.get("layer") or {})
            p_str = str(lyr.get("sfz") or lyr.get("patch") or "")
            if not p_str:
                continue
            med_p = float(p_med_pitch[pi])
            _add_sel({
                "engine": "sfz",
                "name": str(p.get("name") or Path(p_str).stem),
                "patch": p_str,
                "layer": {
                    "engine": "sfz", "sfz": p_str, "patch": p_str,
                    "transpose_st": int(lyr.get("transpose_st", 0)),
                },
                "is_mono": bool(p.get("monophonic", False)),
                "is_bass": bool(med_p <= 48.0),
                "med_pitch": round(med_p, 2),
                "orig_patch_idx": pi,
            })

    # 3. Purely acoustic farthest-point Keyscape medoids
    ks_idxs = [pi for pi, p in enumerate(patches_v2) if (not p.get("excluded")) and p.get("engine") == "keyscape"]
    if n_keyscape > 0 and ks_idxs:
        for pi in _farthest_point_acoustic_select(ks_idxs, p_vecs, n_keyscape):
            p = patches_v2[pi]
            lyr = dict(p.get("layer") or {})
            p_str = str(lyr.get("patch") or "")
            if not p_str:
                continue
            med_p = float(p_med_pitch[pi])
            _add_sel({
                "engine": "keyscape",
                "name": str(p.get("name") or Path(p_str).stem),
                "patch": p_str,
                "layer": {
                    "engine": "keyscape",
                    "db": str(lyr.get("db") or "Keyscape Library.db"),
                    "patch": p_str,
                    "transpose_st": int(lyr.get("transpose_st", 0)),
                },
                "is_mono": bool(p.get("monophonic", False)),
                "is_bass": bool(med_p <= 46.0),
                "med_pitch": round(med_p, 2),
                "orig_patch_idx": pi,
            })

    # 4. Purely acoustic farthest-point Trilian medoids (guaranteeing XTRA - Bass Legends.db coverage too!)
    tr_idxs = [pi for pi, p in enumerate(patches_v2) if (not p.get("excluded")) and p.get("engine") == "trilian"]
    if n_trilian > 0 and tr_idxs:
        tr_bl_idxs = [
            pi for pi in tr_idxs
            if "bass legends" in str((patches_v2[pi].get("layer") or {}).get("db", "")).lower()
        ]
        tr_main_idxs = [pi for pi in tr_idxs if pi not in set(tr_bl_idxs)]
        n_bl_take = min(len(tr_bl_idxs), max(12, n_trilian // 6)) if tr_bl_idxs else 0
        n_main_take = max(0, int(n_trilian) - n_bl_take)
        tr_chosen = (
            _farthest_point_acoustic_select(tr_bl_idxs, p_vecs, n_bl_take) if n_bl_take > 0 else []
        ) + (
            _farthest_point_acoustic_select(tr_main_idxs, p_vecs, n_main_take) if n_main_take > 0 else []
        )
        for pi in tr_chosen:
            p = patches_v2[pi]
            lyr = dict(p.get("layer") or {})
            p_str = str(lyr.get("patch") or "")
            if not p_str:
                continue
            med_p = float(p_med_pitch[pi])
            _add_sel({
                "engine": "trilian",
                "name": str(p.get("name") or Path(p_str).stem),
                "patch": p_str,
                "layer": {
                    "engine": "trilian",
                    "db": str(lyr.get("db") or "Trilian Library.db"),
                    "patch": p_str,
                    "transpose_st": int(lyr.get("transpose_st", 12)),
                },
                "is_mono": bool(p.get("monophonic", True)),
                "is_bass": True,
                "med_pitch": round(med_p, 2),
                "orig_patch_idx": pi,
            })

    # 5. ALL dry-stripped TAL-NoiseMaker `.vststate` presets (`states/tal/<id>.vststate` + expanded manifest)
    if include_tal:
        for pi, p in enumerate(patches_v2):
            if p.get("excluded") or p.get("engine") != "tal":
                continue
            st_rel = f"states/tal/{p['id']}.vststate"
            if not (ASS_ROOT / st_rel).is_file():
                continue
            med_p = float(p_med_pitch[pi])
            is_mono = bool(p.get("monophonic", False))
            _add_sel({
                "engine": "tal",
                "name": str(p.get("name") or p["id"]),
                "patch": st_rel,
                "layer": {
                    "engine": "vst3",
                    "plugin": "TAL-NoiseMaker",
                    "state": st_rel,
                    "patch": st_rel,
                    "transpose_st": 0,
                    "wait_ms": 200,
                },
                "is_mono": is_mono,
                "is_bass": bool(med_p <= 48.0),
                "med_pitch": round(med_p, 2),
                "orig_patch_idx": pi,
            })
        tal_exp_man = ASS_ROOT / "states" / "tal" / "_tal_expanded_manifest.json"
        if tal_exp_man.is_file():
            for ent_t in (json.loads(tal_exp_man.read_text(encoding="utf-8")).get("entries") or []):
                st_rel = str(ent_t.get("state") or "")
                if not st_rel or not (ASS_ROOT / st_rel).is_file():
                    continue
                _add_sel({
                    "engine": "tal",
                    "name": str(ent_t.get("name") or ent_t.get("id")),
                    "patch": st_rel,
                    "layer": {
                        "engine": "vst3",
                        "plugin": "TAL-NoiseMaker",
                        "state": st_rel,
                        "patch": st_rel,
                        "transpose_st": int(ent_t.get("transpose_st", 0)),
                        "wait_ms": 200,
                    },
                    "is_mono": bool(ent_t.get("is_mono", False)),
                    "is_bass": bool(ent_t.get("is_bass", False)),
                    "med_pitch": round(float(ent_t.get("med_pitch", 60.0)), 2),
                    "orig_patch_idx": -1,
                })

    # 6. ALL dry Dexed DX7 `.vststate` presets (`states/dexed/<id>.vststate` + expanded manifest)
    if include_dexed:
        for pi, p in enumerate(patches_v2):
            if p.get("excluded") or p.get("engine") != "dexed":
                continue
            st_rel = f"states/dexed/{p['id']}.vststate"
            if not (ASS_ROOT / st_rel).is_file():
                continue
            med_p = float(p_med_pitch[pi])
            is_mono = bool(p.get("monophonic", False))
            _add_sel({
                "engine": "dexed",
                "name": str(p.get("name") or p["id"]),
                "patch": st_rel,
                "layer": {
                    "engine": "vst3",
                    "plugin": "Dexed",
                    "state": st_rel,
                    "patch": st_rel,
                    "transpose_st": 0,
                    "wait_ms": 200,
                },
                "is_mono": is_mono,
                "is_bass": bool(med_p <= 48.0),
                "med_pitch": round(med_p, 2),
                "orig_patch_idx": pi,
            })
        dx_exp_man = ASS_ROOT / "states" / "dexed" / "_dexed_expanded_manifest.json"
        if dx_exp_man.is_file():
            for ent_d in (json.loads(dx_exp_man.read_text(encoding="utf-8")).get("entries") or []):
                st_rel = str(ent_d.get("state") or "")
                if not st_rel or not (ASS_ROOT / st_rel).is_file():
                    continue
                _add_sel({
                    "engine": "dexed",
                    "name": str(ent_d.get("name") or ent_d.get("id")),
                    "patch": st_rel,
                    "layer": {
                        "engine": "vst3",
                        "plugin": "Dexed",
                        "state": st_rel,
                        "patch": st_rel,
                        "transpose_st": int(ent_d.get("transpose_st", 0)),
                        "wait_ms": 200,
                    },
                    "is_mono": bool(ent_d.get("is_mono", False)),
                    "is_bass": bool(ent_d.get("is_bass", False)),
                    "med_pitch": round(float(ent_d.get("med_pitch", 60.0)), 2),
                    "orig_patch_idx": -1,
                })

    # 7. Kontakt 8 / Electri6ity pure-DI Sustain Only (`SO`), Amped `SO`, and Pure-DI Sustain/Mute Only (`SMO`)
    #    Rendered strictly in RAM-safe `batch_size=2` (`<= 2` Kontakt loads per isolated subprocess)!
    #    Stage 5 Arm 1 (D-E141-2): Electri6ity `SMO` guitars select Palm-Muted vs Sustain via AMT MIDI velocity
    #    (`vel_range=[22, 42]` probe `vel=32` -> true Palm Mute `-20 dB` sustain decay; `vel_range=[68, 122]` probe
    #    `vel=92` -> full Sustain), indexed as distinct `(engine, patch)` entries without touching Rust host!
    _ELECTRI6ITY_KS = {"sustain": 24, "palm_mute": 25, "dead_mute_chuck": 26}
    if include_kontakt:
        kontakt_specs: List[Tuple[str, str, bool]] = []
        k_di_dir = ASS_ROOT / "states" / "kontakt"
        if k_di_dir.is_dir():
            for st_f in sorted(k_di_dir.glob("*.vststate")):
                nice = (
                    st_f.stem.replace("-", " ")
                    .title()
                    .replace("Electri6Ity", "Electri6ity")
                    .replace("Di", "DI")
                    .replace("Smo", "(SMO)")
                    .replace("So", "(SO)")
                    .replace("P90", "P90")
                )
                is_smo = "-smo" in st_f.stem.lower()
                kontakt_specs.append((f"states/kontakt/{st_f.name}", nice, is_smo))
        for st_rel, nice_name, is_smo in kontakt_specs:
            _is_amp = bool("amped" in st_rel.lower() or "amped" in nice_name.lower())
            if not is_smo:
                _add_sel({
                    "engine": "kontakt",
                    "name": nice_name,
                    "patch": st_rel,
                    "is_amped": _is_amp,
                    "articulation": "sustain",
                    "articulation_keyswitches": dict(_ELECTRI6ITY_KS),
                    "layer": {
                        "engine": "kontakt",
                        "plugin": "Kontakt 8",
                        "state": st_rel,
                        "patch": st_rel,
                        "transpose_st": 0,
                        "wait_ms": 4000,
                        "is_amped": _is_amp,
                        "articulation": "sustain",
                        "articulation_keyswitches": dict(_ELECTRI6ITY_KS),
                    },
                    "is_mono": False,
                    "is_bass": False,
                    "med_pitch": 58.0,
                    "orig_patch_idx": -1,
                })
            else:
                for _art_tag, _art_lbl, _v_rng, _p_vel in (
                    ("sustain", "Sustain", [68, 122], 92),
                    ("palm_mute", "Palm Mute", [22, 42], 32),
                ):
                    _p_key = st_rel if _art_tag == "sustain" else f"{st_rel}#{_art_tag}"
                    _add_sel({
                        "engine": "kontakt",
                        "name": f"{nice_name} [{_art_lbl}]",
                        "patch": _p_key,
                        "is_amped": _is_amp,
                        "articulation": _art_tag,
                        "vel_range": list(_v_rng),
                        "layer": {
                            "engine": "kontakt",
                            "plugin": "Kontakt 8",
                            "state": st_rel,
                            "patch": _p_key,
                            "transpose_st": 0,
                            "wait_ms": 4000,
                            "is_amped": _is_amp,
                            "articulation": _art_tag,
                            "vel_range": list(_v_rng),
                            "probe_vel": int(_p_vel),
                        },
                        "is_mono": False,
                        "is_bass": False,
                        "med_pitch": 58.0,
                        "orig_patch_idx": -1,
                    })

    # Optional exact-roster seeding from an existing index meta (e.g. re-embedding all 897 v1 entries with H1_V8_STEP3_6B!)
    if seed_from_meta is not None and Path(seed_from_meta).is_file():
        sm_doc = json.loads(Path(seed_from_meta).read_text(encoding="utf-8"))
        for c_ent in (sm_doc.get("entries") or []):
            c_eng = str(c_ent.get("engine", "")).lower()
            c_pat = str(c_ent.get("patch", ""))
            if c_eng in FORBIDDEN_ENGINES or (c_eng, c_pat) in seen_sel:
                continue
            _add_sel({
                "engine": c_eng,
                "name": str(c_ent.get("name") or c_pat),
                "patch": c_pat,
                "layer": copy.deepcopy(c_ent.get("layer") or {}),
                "is_mono": bool(c_ent.get("is_mono", False)),
                "is_bass": bool(c_ent.get("is_bass", False)),
                "med_pitch": float(c_ent.get("med_pitch", 60.0)),
                "is_amped": bool(c_ent.get("is_amped", False)),
                "articulation": str(c_ent.get("articulation", "sustain")),
                "orig_patch_idx": -1,
            })

    # Monotonic incremental preservation: when `reuse_existing=True`, NEVER drop previously indexed
    # non-forbidden entries (e.g. expanded Keyscape/Trilian medoids) when called with default caps!
    if reuse_existing and cached_by_key:
        for (c_eng, c_pat), (_, _, c_ent) in cached_by_key.items():
            if c_eng in FORBIDDEN_ENGINES or (c_eng, c_pat) in seen_sel:
                continue
            _add_sel({
                "engine": c_eng,
                "name": str(c_ent.get("name") or c_pat),
                "patch": c_pat,
                "layer": copy.deepcopy(c_ent.get("layer") or {}),
                "is_mono": bool(c_ent.get("is_mono", False)),
                "is_bass": bool(c_ent.get("is_bass", False)),
                "med_pitch": float(c_ent.get("med_pitch", 60.0)),
                "is_amped": bool(c_ent.get("is_amped", False)),
                "articulation": str(c_ent.get("articulation", "sustain")),
                "orig_patch_idx": -1,
            })

    print(f"[Step3Index] Selected {len(selected)} patches across 7 installed engines (model={s3_var}, ZERO Omnisphere)...", flush=True)

    # Pre-load any already-cached dry 3.8 s probe FLACs so re-embedding under a new Step 3 model takes ~35s!
    audio_by_sel: Dict[int, np.ndarray] = {}
    n_probe_cache_hits = 0
    if probe_audio_cache_dir is not None:
        for idx, it in enumerate(selected):
            if (it["engine"], it["patch"]) in cached_by_key:
                continue
            cp = _probe_cache_path(probe_audio_cache_dir, it["engine"], it["patch"])
            if cp is not None and cp.is_file():
                try:
                    arr_c, sr_c = sf.read(str(cp), dtype="float32", always_2d=True)
                    if sr_c == RATE and len(arr_c) >= int(3.0 * RATE):
                        if arr_c.shape[1] == 1:
                            arr_c = np.repeat(arr_c, 2, axis=1)
                        audio_by_sel[idx] = np.ascontiguousarray(arr_c[:, :2], dtype=np.float32)
                        n_probe_cache_hits += 1
                except Exception:
                    pass
    if n_probe_cache_hits:
        print(f"  [Step3Index] Loaded {n_probe_cache_hits}/{len(selected)} cached dry probe FLACs.", flush=True)

    # 7a. Render Kontakt 8 probes in OS-isolated <=2-load subprocesses (zero daemon reload deadlock!)
    k8_items = [
        (idx, it)
        for idx, it in enumerate(selected)
        if it["engine"] == "kontakt" and (it["engine"], it["patch"]) not in cached_by_key and idx not in audio_by_sel
    ]
    if k8_items:
        print(f"  [Step3Index] Rendering {len(k8_items)} Kontakt 8 / Electri6ity isolated probes (batch=2)...", flush=True)
        k_raw = _render_kontakt_isolated_probes([it for _, it in k8_items], batch_size=2)
        n_ok_k = 0
        for loc_i, (sel_i, it_k) in enumerate(k8_items):
            if loc_i in k_raw:
                audio_by_sel[sel_i] = k_raw[loc_i]
                cp = _probe_cache_path(probe_audio_cache_dir, it_k["engine"], it_k["patch"])
                if cp is not None:
                    try:
                        sf.write(str(cp), k_raw[loc_i], RATE, format="FLAC", subtype="PCM_24")
                    except Exception:
                        pass
                n_ok_k += 1
        print(f"  [Step3Index] Rendered {n_ok_k}/{len(k8_items)} Kontakt 8 probes cleanly.", flush=True)

    # 7b. Render Keyscape, Trilian, TAL, Dexed, and Surge via live Rust host with strict RAM-safe batch caps
    for eng_group, bsz, lbl in [
        (("keyscape", "trilian"), 3, "Keyscape/Trilian (batch=3)"),
        (("tal", "dexed"), 12, "TAL/Dexed dry VST3 (batch=12)"),
        (("surge",), 12, "Surge XT factory+3rdparty (batch=12)"),
    ]:
        grp_items = [
            (idx, it)
            for idx, it in enumerate(selected)
            if it["engine"] in eng_group and (it["engine"], it["patch"]) not in cached_by_key and idx not in audio_by_sel
        ]
        if not grp_items:
            continue
        print(f"  [Step3Index] Rendering {len(grp_items)} {lbl} dry probes via {live_host_url}...", flush=True)
        raw_map = _render_rust_batch_probes([it for _, it in grp_items], live_host_url=live_host_url, batch_size=bsz)
        n_ok_g = 0
        for loc_i, (sel_i, it_g) in enumerate(grp_items):
            if loc_i in raw_map:
                audio_by_sel[sel_i] = raw_map[loc_i]
                cp = _probe_cache_path(probe_audio_cache_dir, it_g["engine"], it_g["patch"])
                if cp is not None:
                    try:
                        sf.write(str(cp), raw_map[loc_i], RATE, format="FLAC", subtype="PCM_24")
                    except Exception:
                        pass
                n_ok_g += 1
        print(f"  [Step3Index] Rendered {n_ok_g}/{len(grp_items)} {lbl} probes cleanly.", flush=True)

    # 7c. Render any remaining SFZ or Surge-fallback dry probes into the cache if populate_cache_only=True
    if populate_cache_only:
        n_sfz_ok, n_srg_fb = 0, 0
        for sel_i, it in enumerate(selected):
            if sel_i in audio_by_sel:
                continue
            eng = it["engine"]
            notes, dur_s = build_probe_notes(bool(it["is_bass"]), bool(it["is_mono"]))
            arr_fb: Optional[np.ndarray] = None
            if eng == "sfz":
                try:
                    arr_fb = _render_sfz_probe(it["patch"], notes, dur_s, transpose_st=int(it["layer"].get("transpose_st", 0)))
                except Exception as _sfz_e:
                    print(f"  [Step3Index] WARN sfz probe {it['patch']}: {_sfz_e}", flush=True)
                if arr_fb is not None:
                    n_sfz_ok += 1
            elif eng == "surge":
                try:
                    arr_fb = _render_surge_probe(it["patch"], notes, dur_s)
                except Exception as _srg_e:
                    print(f"  [Step3Index] WARN surge fallback probe {it['patch']}: {_srg_e}", flush=True)
                if arr_fb is not None:
                    n_srg_fb += 1
            if arr_fb is not None:
                audio_by_sel[sel_i] = arr_fb
                cp = _probe_cache_path(probe_audio_cache_dir, eng, it["patch"])
                if cp is not None:
                    try:
                        sf.write(str(cp), arr_fb, RATE, format="FLAC", subtype="PCM_24")
                    except Exception:
                        pass
        print(
            f"[Step3Index] POPULATE-CACHE-ONLY DONE: {len(audio_by_sel)}/{len(selected)} dry probe FLACs ready "
            f"(sfz={n_sfz_ok}, surge_fb={n_srg_fb}) in {time.perf_counter() - t0:.1f}s -> {probe_audio_cache_dir}",
            flush=True,
        )
        return {
            "mode": "populate_cache_only",
            "n_selected": len(selected),
            "n_cached": len(audio_by_sel),
            "cache_dir": str(probe_audio_cache_dir),
            "wall_s": round(time.perf_counter() - t0, 2),
        }

    # Extract read-only `e_timbre_dry_64` + full stereo acoustic anti-hubness descriptors
    e_rows: List[np.ndarray] = []
    bark_rows: List[np.ndarray] = []
    entries_out: List[Dict[str, Any]] = []
    peak_vram_mb = 0.0
    nf_tot = 0
    counts_by_eng: Dict[str, int] = {}
    surge_err_logged = 0

    with tempfile.TemporaryDirectory(prefix="s3idx_midis_") as _td_m:
        srg_midis: Dict[Tuple[bool, bool], Path] = {}
        for _ib in (False, True):
            for _im in (False, True):
                _ns_p, _ = build_probe_notes(_ib, _im)
                _mp_s = Path(_td_m) / f"probe_b{int(_ib)}_m{int(_im)}.mid"
                amp.write_midi_notes(_mp_s, _ns_p)
                srg_midis[(_ib, _im)] = _mp_s

        try:
            for sel_i, it in enumerate(selected):
                eng = it["engine"]
                ck = (eng, it["patch"])
                if ck in cached_by_key:
                    ev_c, bk_c, ent_c = cached_by_key[ck]
                    ent_new = dict(ent_c)
                    ent_new["idx"] = len(entries_out)
                    e_rows.append(np.asarray(ev_c, dtype=np.float32))
                    bark_rows.append(np.asarray(bk_c, dtype=np.float32))
                    entries_out.append(ent_new)
                    counts_by_eng[eng] = counts_by_eng.get(eng, 0) + 1
                    continue

                notes, dur_s = build_probe_notes(bool(it["is_bass"]), bool(it["is_mono"]))
                arr: Optional[np.ndarray] = None
                if eng == "surge":
                    arr = audio_by_sel.get(sel_i)
                    if arr is None:
                        try:
                            arr = _render_surge_probe(
                                it["patch"], notes, dur_s,
                                midi_path=srg_midis[(bool(it["is_bass"]), bool(it["is_mono"]))],
                            )
                        except Exception as _srg_e:
                            if surge_err_logged < 5:
                                print(f"  [Step3Index] WARN surge probe {it['patch']}: {_srg_e}", flush=True)
                                surge_err_logged += 1
                            arr = None
                elif eng == "sfz":
                    arr = audio_by_sel.get(sel_i)
                    if arr is None:
                        try:
                            arr = _render_sfz_probe(it["patch"], notes, dur_s, transpose_st=int(it["layer"].get("transpose_st", 0)))
                            if arr is not None:
                                cp = _probe_cache_path(probe_audio_cache_dir, eng, it["patch"])
                                if cp is not None:
                                    try:
                                        sf.write(str(cp), arr, RATE, format="FLAC", subtype="PCM_24")
                                    except Exception:
                                        pass
                        except Exception as _sfz_e:
                            print(f"  [Step3Index] WARN sfz probe {it['patch']}: {_sfz_e}", flush=True)
                            arr = None
                else:
                    arr = audio_by_sel.get(sel_i)

                if arr is None:
                    continue
                rms = math.sqrt(0.5 * (float(np.mean(arr[:, 0].astype(np.float64) ** 2)) + float(np.mean(arr[:, 1].astype(np.float64) ** 2))) + 1e-18)
                rms_db = 20.0 * math.log10(rms + 1e-12)
                if rms_db < -55.0:
                    continue

                desc = compute_probe_acoustic_descriptors(arr, notes, sr=RATE)
                s3 = hb4.extract_step3_k1_readout(arr, notes, sr=RATE, step3_model_variant=s3_var)
                peak_vram_mb = max(peak_vram_mb, float(s3.get("peak_vram_mb", 0.0)))
                nf_tot += int(s3.get("nonfinite_count", 0))
                ev = (s3.get("summary") or {}).get("e_timbre_dry_64")
                if ev is None:
                    continue
                v = np.asarray(ev, dtype=np.float64).reshape(-1)
                nrm = float(np.linalg.norm(v))
                if v.shape != (64,) or (not np.all(np.isfinite(v))) or nrm < 1e-8:
                    continue
                e_rows.append((v / nrm).astype(np.float32))
                bark_rows.append(np.asarray(desc["bark24_db"], dtype=np.float32))
                counts_by_eng[eng] = counts_by_eng.get(eng, 0) + 1
                entries_out.append({
                    "idx": len(entries_out),
                    "engine": eng,
                    "name": it["name"],
                    "patch": it["patch"],
                    "label": f"{eng}:{it['name']}",
                    "is_amped": bool(it.get("is_amped", False)),
                    "articulation": str(it.get("articulation", "sustain")),
                    "layer": it["layer"],
                    "is_mono": bool(it["is_mono"]),
                    "is_bass": bool(it["is_bass"]),
                    "med_pitch": float(it["med_pitch"]),
                    "rms_db": round(rms_db, 2),
                    "tilt_odd_db": float(desc["tilt_odd_db"]),
                    "probe_pitch_span_p90_ct": float(desc["probe_pitch_span_p90_ct"]),
                    "side_share_pct": float(desc["side_share_pct"]),
                })
                if len(entries_out) % 50 == 0:
                    print(f"  [Step3Index] Embedded {len(entries_out)} patches ({counts_by_eng}) VRAM={peak_vram_mb:.1f}MB...", flush=True)
        finally:
            hb4.release_hybrid_bridge()

    pins_post = hb4.verify_frozen_r71_pins()
    assert pins_pre == pins_post, "Frozen R71 pins mutated during Step 3 indexing!"
    assert nf_tot == 0, f"Non-finite values during Step 3 indexing: {nf_tot}"
    assert all(e["engine"] not in FORBIDDEN_ENGINES for e in entries_out), "Forbidden engine leaked into Step 3 index!"

    e_mat = np.stack(e_rows, axis=0).astype(np.float32) if e_rows else np.zeros((0, 64), dtype=np.float32)
    b_mat = np.stack(bark_rows, axis=0).astype(np.float32) if bark_rows else np.zeros((0, 24), dtype=np.float32)
    csls_r10 = compute_csls_hubness_r_k(e_mat, k=10)
    for i_e, ent in enumerate(entries_out):
        ent["csls_r10"] = round(float(csls_r10[i_e]), 5)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_npz),
        e_timbre_dry_64=e_mat,
        bark24_db=b_mat,
        tilt_odd_db=np.array([float(e.get("tilt_odd_db", 0.0)) for e in entries_out], dtype=np.float32),
        probe_pitch_span_p90_ct=np.array([float(e.get("probe_pitch_span_p90_ct", 0.0)) for e in entries_out], dtype=np.float32),
        csls_r10=csls_r10,
        med_pitch=np.array([e["med_pitch"] for e in entries_out], dtype=np.float32),
        is_mono=np.array([e["is_mono"] for e in entries_out], dtype=bool),
        is_bass=np.array([e["is_bass"] for e in entries_out], dtype=bool),
    )
    meta_out = {
        "index_version": (
            "step3_e_timbre_dry_64_v2_stage6b_7engine_antihub"
            if s3_var == "h1_v8_step3_6b"
            else "step3_e_timbre_dry_64_v2_7engine_antihub"
        ),
        "step3_model_variant": s3_var,
        "authority": (
            "Stage 6B Arm 1 (Director Entry 143)"
            if s3_var == "h1_v8_step3_6b"
            else "Stage 4B-2 Arm 2 / 4B-3a (Director Entry 139)"
        ),
        "excluded_engines": sorted(FORBIDDEN_ENGINES),
        "n_patches": int(len(entries_out)),
        "counts_by_engine": counts_by_eng,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "nonfinite_count": int(nf_tot),
        "frozen_pins_verified": int(pins_post["n_verified"]),
        "frozen_pins_pre_eq_post": True,
        "wall_s": round(time.perf_counter() - t0, 2),
        "entries": entries_out,
    }
    out_meta.write_text(json.dumps(meta_out, indent=2) + "\n", encoding="utf-8")
    clear_step3_index_cache()
    print(
        f"[Step3Index] DONE: {len(entries_out)} patches ({counts_by_eng}) model={s3_var} in {meta_out['wall_s']}s | "
        f"VRAM={peak_vram_mb:.1f}MB NF={nf_tot} pins={pins_post['n_verified']}/57 -> {out_npz}",
        flush=True,
    )
    return meta_out


def load_step3_timbre_index_full(
    npz_path: Path = DEFAULT_STEP3_INDEX_NPZ,
    meta_path: Path = DEFAULT_STEP3_INDEX_META,
) -> Optional[Tuple[np.ndarray, Dict[str, Any], Dict[str, np.ndarray]]]:
    ck = (str(Path(npz_path).resolve()), str(Path(meta_path).resolve()))
    if ck in _INDEX_CACHE_BY_PATH:
        return _INDEX_CACHE_BY_PATH[ck]
    if (not Path(npz_path).is_file()) or (not Path(meta_path).is_file()):
        return None
    with np.load(str(npz_path), allow_pickle=False) as z:
        e_mat = np.asarray(z["e_timbre_dry_64"], dtype=np.float32)
        extra: Dict[str, np.ndarray] = {}
        for k in (
            "bark24_db",
            "tilt_odd_db",
            "probe_pitch_span_p90_ct",
            "csls_r10",
            "jtfs_vec",
            "jtfs_csls_r10",
            "jtfs_attack_sharpness",
            "jtfs_fast_tilt_db",
            "jtfs_attack_to_decay",
            "jtfs_spin_vib",
            "jtfs_stokes_s1",
            "jtfs_stokes_s2",
            "jtfs_stokes_s3",
            "jtfs_aperiod_flatness",
            "jtfs_valid",
        ):
            if k in z.files:
                extra[k] = np.asarray(z[k], dtype=bool if k == "jtfs_valid" else np.float32)
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    _INDEX_CACHE_BY_PATH[ck] = (e_mat, meta, extra)
    return e_mat, meta, extra


def fit_orthogonal_procrustes(
    x_src: np.ndarray,
    y_tgt: np.ndarray,
    *,
    enforce_proper_rotation: bool = False,
) -> np.ndarray:
    """Exact Orthogonal Procrustes map `R` minimizing `||X R - Y||_F` subject to `R^T R = I`.

    Preserves exact cosine angles and L2 norms without distortion (`Coherence-Lattice` metric-preserving
    alignment), allowing cross-space alignment (e.g. real-mix -> dry-probe `e_timbre_dry_64` or
    48-d acoustic index -> 64-d Step 3 space via orthonormal Stiefel map `R^T R = I_min`).
    """
    X = np.asarray(x_src, dtype=np.float64)
    Y = np.asarray(y_tgt, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0] or X.shape[0] < 2:
        raise ValueError(f"Expected paired 2D matrices with equal row count >=2, got {X.shape} vs {Y.shape}")
    M = X.T @ Y
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    R = U @ Vt
    if enforce_proper_rotation and R.shape[0] == R.shape[1] and float(np.linalg.det(R)) < 0.0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return R.astype(np.float32)


def apply_orthogonal_procrustes(x: np.ndarray, R: np.ndarray, *, renormalize: bool = True) -> np.ndarray:
    """Apply an Orthogonal Procrustes matrix `R` cleanly to a 1D vector or 2D batch."""
    arr = np.asarray(x, dtype=np.float64)
    is_1d = arr.ndim == 1
    X2 = arr[None, :] if is_1d else arr
    out = X2 @ np.asarray(R, dtype=np.float64)
    if renormalize:
        nrm = np.linalg.norm(out, axis=1, keepdims=True)
        out = np.where(nrm > 1e-12, out / np.maximum(nrm, 1e-12), 0.0)
    out32 = out.astype(np.float32)
    return out32[0] if is_1d else out32


def enrich_step3_index_with_7fiber_jtfs(
    npz_path: Path = DEFAULT_STEP3_INDEX_V2_NPZ,
    meta_path: Path = DEFAULT_STEP3_INDEX_V2_META,
    *,
    probe_cache_dir: Path = DEFAULT_PROBE_AUDIO_CACHE_DIR,
    use_gpu: bool = True,
) -> Dict[str, Any]:
    """Strictly additive offline 7-Fiber JTFS indexing across all cached `.flac` dry probes.

    Preserves EVERY existing NPZ array (`e_timbre_dry_64`, `bark24_db`, `tilt_odd_db`,
    `probe_pitch_span_p90_ct`, `csls_r10`, `med_pitch`, `is_mono`, `is_bass`) bit-for-bit,
    and appends 7-Fiber JTFS vectors (`179-D`), JTFS CSLS anti-hubness (`jtfs_csls_r10`),
    causal attack sharpness/tilt/decay-ratio, 2D spin vibrato, 4-vector Stokes `(S1, S2, S3)`,
    and aperiodic flatness so slow-attack swells are filtered BEFORE live VST bouncing.
    """
    import soundfile as _sf_jt
    import acoustic_fiber_jtfs as _jtfs

    t0 = time.perf_counter()
    npz_p = Path(npz_path)
    meta_p = Path(meta_path)
    if (not npz_p.is_file()) or (not meta_p.is_file()):
        raise FileNotFoundError(f"Step 3 index missing: {npz_p} / {meta_p}")
    with np.load(str(npz_p), allow_pickle=False) as z:
        existing_arrays = {k: np.array(z[k], copy=True) for k in z.files}
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    entries = meta.get("entries") or []
    n_p = len(entries)
    if n_p == 0:
        raise ValueError(f"Empty Step 3 index meta: {meta_p}")

    # Fast cache reuse from another already-enriched index (e.g. v2 -> v1 shares ~99% of cached dry probes!)
    reuse_map: Dict[Tuple[str, str], Tuple[np.ndarray, float, float, float, float, float, float, float, float]] = {}
    for _cand_npz, _cand_meta in ((DEFAULT_STEP3_INDEX_V2_NPZ, DEFAULT_STEP3_INDEX_V2_META), (DEFAULT_STEP3_INDEX_NPZ, DEFAULT_STEP3_INDEX_META)):
        if _cand_npz.resolve() == npz_p.resolve() or (not _cand_npz.is_file()) or (not _cand_meta.is_file()):
            continue
        try:
            with np.load(str(_cand_npz), allow_pickle=False) as _zr:
                if "jtfs_vec" not in _zr.files or "jtfs_valid" not in _zr.files:
                    continue
                _jv_r = np.array(_zr["jtfs_vec"], copy=True)
                _as_r = np.array(_zr["jtfs_attack_sharpness"], copy=True)
                _ft_r = np.array(_zr["jtfs_fast_tilt_db"], copy=True)
                _ad_r = np.array(_zr["jtfs_attack_to_decay"], copy=True)
                _sv_r = np.array(_zr["jtfs_spin_vib"], copy=True)
                _s1_r = np.array(_zr["jtfs_stokes_s1"], copy=True)
                _s2_r = np.array(_zr["jtfs_stokes_s2"], copy=True)
                _s3_r = np.array(_zr["jtfs_stokes_s3"], copy=True)
                _ap_r = np.array(_zr["jtfs_aperiod_flatness"], copy=True)
                _vl_r = np.array(_zr["jtfs_valid"], copy=True)
            _mr = json.loads(_cand_meta.read_text(encoding="utf-8"))
            for _ri, _rent in enumerate(_mr.get("entries") or []):
                if _ri < len(_vl_r) and bool(_vl_r[_ri]):
                    _rk = (str(_rent.get("engine", "")).lower(), str(_rent.get("patch", "")).strip())
                    reuse_map[_rk] = (
                        _jv_r[_ri], float(_as_r[_ri]), float(_ft_r[_ri]), float(_ad_r[_ri]),
                        float(_sv_r[_ri]), float(_s1_r[_ri]), float(_s2_r[_ri]), float(_s3_r[_ri]), float(_ap_r[_ri]),
                    )
        except Exception:
            pass

    dim_jtfs = 91 + 24 + 16 + 24 + 24  # 179
    jtfs_mat = np.zeros((n_p, dim_jtfs), dtype=np.float32)
    atk_sharp = np.zeros(n_p, dtype=np.float32)
    fast_tilt = np.zeros(n_p, dtype=np.float32)
    atk_dec = np.ones(n_p, dtype=np.float32)
    spin_vib = np.zeros(n_p, dtype=np.float32)
    s1_arr = np.zeros(n_p, dtype=np.float32)
    s2_arr = np.ones(n_p, dtype=np.float32)
    s3_arr = np.zeros(n_p, dtype=np.float32)
    aper_arr = np.zeros(n_p, dtype=np.float32)
    valid_arr = np.zeros(n_p, dtype=bool)

    n_hit = 0
    n_miss = 0
    for idx, ent in enumerate(entries):
        eng = str(ent.get("engine", "")).lower()
        patch = str(ent.get("patch", "")).strip()
        _rk_cur = (eng, patch)
        if _rk_cur in reuse_map:
            _rv = reuse_map[_rk_cur]
            jtfs_mat[idx] = _rv[0]
            atk_sharp[idx] = _rv[1]
            fast_tilt[idx] = _rv[2]
            atk_dec[idx] = _rv[3]
            spin_vib[idx] = _rv[4]
            s1_arr[idx] = _rv[5]
            s2_arr[idx] = _rv[6]
            s3_arr[idx] = _rv[7]
            aper_arr[idx] = _rv[8]
            valid_arr[idx] = True
            n_hit += 1
            continue
        cp = _probe_cache_path(probe_cache_dir, eng, patch)
        if cp is None or (not cp.is_file()):
            n_miss += 1
            continue
        try:
            wav, sr_p = _sf_jt.read(str(cp), dtype="float32")
            jd = _jtfs.compute_jtfs_descriptor(wav, sr=int(sr_p), use_gpu=use_gpu, max_dur_s=12.0, select_active_window=False)
            cf = _jtfs.compute_complementary_fibers(wav, sr=int(sr_p))
            if bool(jd.get("valid", False)):
                v = np.asarray(jd["jtfs_vec"], dtype=np.float32).reshape(-1)
                if v.shape == (dim_jtfs,) and np.all(np.isfinite(v)):
                    jtfs_mat[idx] = v
                    atk_sharp[idx] = float(jd["attack_sharpness"])
                    fast_tilt[idx] = float(jd["fast_transient_db_tilt"])
                    atk_dec[idx] = float(jd["attack_to_decay_ratio"])
                    spin_vib[idx] = float(jd["spin_vib_energy"])
                    s1_arr[idx] = float(cf["stokes_s1_bal"])
                    s2_arr[idx] = float(cf["stokes_s2_coh"])
                    s3_arr[idx] = float(cf["stokes_s3_quad"])
                    aper_arr[idx] = float(cf["aperiod_flatness"])
                    valid_arr[idx] = True
                    n_hit += 1
                    continue
        except Exception:
            pass
        n_miss += 1

    jtfs_csls_r10 = compute_csls_hubness_r_k(jtfs_mat, k=10)
    existing_arrays.update({
        "jtfs_vec": jtfs_mat,
        "jtfs_csls_r10": jtfs_csls_r10.astype(np.float32),
        "jtfs_attack_sharpness": atk_sharp,
        "jtfs_fast_tilt_db": fast_tilt,
        "jtfs_attack_to_decay": atk_dec,
        "jtfs_spin_vib": spin_vib,
        "jtfs_stokes_s1": s1_arr,
        "jtfs_stokes_s2": s2_arr,
        "jtfs_stokes_s3": s3_arr,
        "jtfs_aperiod_flatness": aper_arr,
        "jtfs_valid": valid_arr,
    })
    tmp_npz = npz_p.with_suffix(".jtfs_tmp.npz")
    np.savez_compressed(str(tmp_npz), **existing_arrays)
    tmp_npz.replace(npz_p)

    meta["jtfs_7fiber_enriched"] = True
    meta["jtfs_7fiber_dim"] = int(dim_jtfs)
    meta["jtfs_7fiber_hits"] = int(n_hit)
    meta["jtfs_7fiber_misses"] = int(n_miss)
    meta["jtfs_7fiber_wall_s"] = round(time.perf_counter() - t0, 2)
    meta_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    clear_step3_index_cache()
    return {
        "npz": str(npz_p),
        "n_patches": int(n_p),
        "jtfs_hits": int(n_hit),
        "jtfs_misses": int(n_miss),
        "wall_s": meta["jtfs_7fiber_wall_s"],
    }


def load_step3_timbre_index(
    npz_path: Path = DEFAULT_STEP3_INDEX_NPZ,
    meta_path: Path = DEFAULT_STEP3_INDEX_META,
) -> Optional[Tuple[np.ndarray, Dict[str, Any]]]:
    loaded = load_step3_timbre_index_full(npz_path=npz_path, meta_path=meta_path)
    if loaded is None:
        return None
    return loaded[0], loaded[1]


def query_step3_timbre_index(
    query_e_64: np.ndarray,
    *,
    med_pitch: float,
    chord_share: float,
    incumbent_layers: Sequence[Dict[str, Any]] = (),
    max_candidates: int = 12,
    ref_bark24_db: Optional[np.ndarray] = None,
    ref_tilt_odd_db: Optional[float] = None,
    ref_pitch_span_p90_ct: float = 0.0,
    max_probe_pitch_span_ct: float = 55.0,
    use_csls: bool = True,
    npz_path: Path = DEFAULT_STEP3_INDEX_NPZ,
    meta_path: Path = DEFAULT_STEP3_INDEX_META,
    diagnostics_out: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Direct 64-D `e_timbre_dry_64` anti-hubness retrieval across ALL 7 installed engines (ZERO Omnisphere).

    Combines Conneau et al. (2018) CSLS anti-hubness (`2*cos - r_10`), stereo 24-band `Bark L1`,
    odd/even `|dOdd|` spectral tilt compatibility, and sustained-note `probe_pitch_span_p90_ct <= 55 ct`
    pre-filtering BEFORE live Rust bouncing so hubs (`Sine Saw 7`, `Tuba-KS`, `Pad 2 MW` `282 ct`)
    never crowd out pitch-stable instruments across `surge`, `sfz`, `keyscape`, `trilian`, `tal`,
    `dexed`, and `kontakt`.
    """
    loaded = load_step3_timbre_index_full(npz_path=npz_path, meta_path=meta_path)
    if loaded is None:
        return []
    e_mat, meta, extra = loaded
    entries = meta.get("entries") or []
    n_p = len(e_mat)
    if n_p == 0 or n_p != len(entries):
        return []

    q = np.asarray(query_e_64, dtype=np.float64).reshape(-1)
    q_nrm = float(np.linalg.norm(q))
    if q.shape != (64,) or q_nrm < 1e-12:
        return []
    q_u = (q / q_nrm).astype(np.float32)
    sims = (e_mat @ q_u).astype(np.float64)

    # 1. CSLS anti-hubness base score (`2*cos - r_10`, purely metric-space, zero keywords!)
    if bool(use_csls):
        r10 = extra.get("csls_r10")
        if r10 is None or len(r10) != n_p:
            r10 = compute_csls_hubness_r_k(e_mat, k=10)
        pre_scores = (2.0 * sims - np.asarray(r10, dtype=np.float64))
    else:
        pre_scores = sims.copy()

    # 2. Stereo 24-band Bark L1 spectral shape pre-filter penalty (when reference Bark profile provided)
    bark_l1_arr = np.full(n_p, np.nan, dtype=np.float64)
    b_mat = extra.get("bark24_db")
    if ref_bark24_db is not None and b_mat is not None and b_mat.shape == (n_p, 24):
        rb = np.asarray(ref_bark24_db, dtype=np.float64).reshape(24)
        if np.all(np.isfinite(rb)):
            aud_m = rb > (float(np.max(rb)) - 36.0)
            if int(np.sum(aud_m)) < 3:
                aud_m = np.ones(24, dtype=bool)
            diff_b = np.abs(b_mat.astype(np.float64)[:, aud_m] - rb[None, aud_m])
            bark_l1_arr = np.mean(diff_b, axis=1)
            # Stage 4B-3b Arm 1 ([M-S4B2-N4]): moderated Bark24 pre-filter weight (`0.022 <= 0.025`) so
            # cross-register Bark offsets never overwhelm CSLS `e_timbre_dry_64` similarity!
            pre_scores = pre_scores - 0.022 * np.clip(bark_l1_arr, 0.0, 24.0)

    # 3. Odd/even harmonic tilt `|dOdd|` pre-filter penalty + Kontakt Pure-DI vs Amped clean preference ([A-S4B2-N2])
    dodd_arr = np.full(n_p, np.nan, dtype=np.float64)
    t_odd = extra.get("tilt_odd_db")
    if ref_tilt_odd_db is not None and math.isfinite(float(ref_tilt_odd_db)) and t_odd is not None and len(t_odd) == n_p:
        dodd_arr = np.abs(t_odd.astype(np.float64) - float(ref_tilt_odd_db))
        pre_scores = pre_scores - 0.020 * np.clip(dodd_arr, 0.0, 20.0)
        if float(ref_tilt_odd_db) <= 2.5:
            for _ki, _kent in enumerate(entries):
                if str(_kent.get("engine", "")).lower() == "kontakt":
                    _k_amp = bool(_kent.get("is_amped", "amped" in str(_kent.get("patch", "")).lower()))
                    pre_scores[_ki] += (-0.04 if _k_amp else +0.04)

    # 4. Sustained-note static-probe `f0` glissando / LFO-detune hard pre-filter (`p90 <= 55 ct` on clean static probes;
    #    never let polyphonic `ref_pitch_span_p90_ct` (~200 ct from chord transitions) disable the static-probe guard!)
    p90_arr = extra.get("probe_pitch_span_p90_ct")
    p90_limit = float(max_probe_pitch_span_ct)

    allow_mono = bool(float(chord_share) < 0.14)
    include_tril = bool(float(med_pitch) <= 54.0)
    include_ks = bool(float(med_pitch) >= 44.0)
    include_sfz = bool(float(med_pitch) >= 42.0)
    include_kontakt = bool(float(med_pitch) >= 38.0)

    inc_sigs = {
        (str(l.get("engine", "")).lower(), str(l.get("state") or l.get("patch") or l.get("sfz") or "").strip())
        for l in incumbent_layers
    }
    inc_l0 = incumbent_layers[0] if incumbent_layers else {}
    inc_surge_t_st = int(inc_l0.get("transpose_st") or 0) if str(inc_l0.get("engine", "")).lower() == "surge" else 0

    # Balanced per-engine caps across ALL 7 installed engines (`kontakt <= 2` RAM-safe!)
    eng_caps = {
        "trilian": 4 if include_tril else 0,
        "keyscape": 4 if include_ks else 0,
        "kontakt": 2 if include_kontakt else 0,
        "tal": 3,
        "dexed": 3,
        "sfz": 2 if include_sfz else 0,
        "surge": 4,
    }
    eng_cnt: Dict[str, int] = {k: 0 for k in eng_caps}
    order = np.argsort(-pre_scores)
    out: List[Dict[str, Any]] = []
    seen = set(inc_sigs)

    for idx in order:
        ii = int(idx)
        ent = entries[ii]
        eng = str(ent.get("engine", "")).lower()
        if eng in FORBIDDEN_ENGINES or eng_cnt.get(eng, 0) >= eng_caps.get(eng, 0):
            continue
        if bool(ent.get("is_mono", False)) and (not allow_mono) and eng != "trilian":
            continue
        # Pure-numeric bass register parity: prevent high-register (med_pitch > 54) patches from crowding bass stems!
        if float(med_pitch) <= 48.0 and (not bool(ent.get("is_bass", False))) and float(ent.get("med_pitch", 60.0)) > 54.0:
            continue
        p90_v = float(p90_arr[ii]) if (p90_arr is not None and len(p90_arr) == n_p) else float(ent.get("probe_pitch_span_p90_ct", 0.0) or 0.0)
        if p90_v > p90_limit:
            continue
        p_str = str(ent.get("patch") or "").strip()
        if (not p_str) or (eng, p_str) in seen:
            continue
        seen.add((eng, p_str))
        lyr = copy.deepcopy(ent["layer"])
        if eng == "surge" and float(med_pitch) <= 44.0:
            lyr["transpose_st"] = inc_surge_t_st
        out.append({
            "label": str(ent["label"]),
            "engine": eng,
            "patch": p_str,
            "vec_sim": round(float(sims[ii]), 4),
            "csls_pre_score": round(float(pre_scores[ii]), 4),
            "pre_bark_l1_db": round(float(bark_l1_arr[ii]), 2) if math.isfinite(float(bark_l1_arr[ii])) else None,
            "pre_abs_dodd_db": round(float(dodd_arr[ii]), 2) if math.isfinite(float(dodd_arr[ii])) else None,
            "probe_pitch_span_p90_ct": round(p90_v, 2),
            "retrieval_source": "direct_step3_e_timbre_dry_64_index_v2_antihub",
            "layer": lyr,
        })
        eng_cnt[eng] = eng_cnt.get(eng, 0) + 1
        if len(out) >= int(max_candidates):
            break

    out.sort(key=lambda z: -float(z["csls_pre_score"]))
    return out[: int(max_candidates)]


def query_step3_timbre_index_multiwindow(
    query_e_list: Sequence[np.ndarray],
    *,
    med_pitch: float,
    chord_share: float,
    incumbent_layers: Sequence[Dict[str, Any]] = (),
    max_candidates: int = 12,
    ref_bark24_list: Optional[Sequence[Optional[np.ndarray]]] = None,
    ref_tilt_odd_list: Optional[Sequence[Optional[float]]] = None,
    ref_jtfs_list: Optional[Sequence[Optional[Dict[str, Any]]]] = None,
    max_probe_pitch_span_ct: float = 55.0,
    use_csls: bool = True,
    npz_path: Path = DEFAULT_STEP3_INDEX_NPZ,
    meta_path: Path = DEFAULT_STEP3_INDEX_META,
    diagnostics_out: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Score ALL indexed patches across ALL contrasting windows simultaneously (ZERO per-window top-k truncation!).

    Preserves every individual window's own `e_timbre_dry_64`, `Bark24`, and `tilt_odd` score (`per_win_scores`),
    fuses via lower-quartile + median order statistics (`0.50*p25 + 0.50*p50`) so one noisy bleed window cannot
    evict a genuine instrument match while patches failing half the span still sink, and enforces balanced
    7-engine caps (`kontakt <= 2`, `0` Omnisphere, Pure-DI preference on clean references).
    """
    loaded = load_step3_timbre_index_full(npz_path=npz_path, meta_path=meta_path)
    if loaded is None or not query_e_list:
        return []
    e_mat, meta, extra = loaded
    entries = meta.get("entries") or []
    n_p = len(e_mat)
    if n_p == 0 or n_p != len(entries):
        return []

    n_w = len(query_e_list)
    r10 = extra.get("csls_r10")
    if bool(use_csls) and (r10 is None or len(r10) != n_p):
        r10 = compute_csls_hubness_r_k(e_mat, k=10)
    b_mat = extra.get("bark24_db")
    t_odd = extra.get("tilt_odd_db")
    p90_arr = extra.get("probe_pitch_span_p90_ct")
    jtfs_mat = extra.get("jtfs_vec")
    jtfs_r10 = extra.get("jtfs_csls_r10")
    jtfs_sharp = extra.get("jtfs_attack_sharpness")
    jtfs_tilt = extra.get("jtfs_fast_tilt_db")
    jtfs_valid = extra.get("jtfs_valid")
    has_jtfs_idx = (
        jtfs_mat is not None
        and jtfs_mat.ndim == 2
        and jtfs_mat.shape[0] == n_p
        and jtfs_sharp is not None
        and len(jtfs_sharp) == n_p
        and jtfs_tilt is not None
        and len(jtfs_tilt) == n_p
    )
    if has_jtfs_idx and (jtfs_r10 is None or len(jtfs_r10) != n_p):
        jtfs_r10 = compute_csls_hubness_r_k(jtfs_mat, k=10)
    win_jtfs_cos = np.full((n_p, n_w), np.nan, dtype=np.float64)
    jtfs_veto_cnt = np.zeros(n_p, dtype=np.int32)
    n_jtfs_ref_wins = 0

    win_pre = np.full((n_p, n_w), -9.0, dtype=np.float64)
    win_sim = np.zeros((n_p, n_w), dtype=np.float64)
    clean_tilt_cnt = 0
    valid_tilt_cnt = 0

    for wi, q_raw in enumerate(query_e_list):
        q = np.asarray(q_raw, dtype=np.float64).reshape(-1)
        q_nrm = float(np.linalg.norm(q))
        if q.shape != (64,) or q_nrm < 1e-12:
            continue
        q_u = (q / q_nrm).astype(np.float32)
        sims = (e_mat @ q_u).astype(np.float64)
        win_sim[:, wi] = sims
        sc = (2.0 * sims - np.asarray(r10, dtype=np.float64)) if bool(use_csls) else sims.copy()

        rb = ref_bark24_list[wi] if (ref_bark24_list is not None and wi < len(ref_bark24_list)) else None
        if rb is not None and b_mat is not None and b_mat.shape == (n_p, 24):
            rb_a = np.asarray(rb, dtype=np.float64).reshape(24)
            if np.all(np.isfinite(rb_a)):
                aud_m = rb_a > (float(np.max(rb_a)) - 36.0)
                if int(np.sum(aud_m)) < 3:
                    aud_m = np.ones(24, dtype=bool)
                # REDUCTION_OK: axis=bark24_spectral_l1_per_window | risk=hides_single_band_spike | preserved=full_live_bark17_23_and_d2_evaluated_after_shortlist
                bl1 = np.mean(np.abs(b_mat.astype(np.float64)[:, aud_m] - rb_a[None, aud_m]), axis=1)
                sc = sc - 0.022 * np.clip(bl1, 0.0, 24.0)

        rt = ref_tilt_odd_list[wi] if (ref_tilt_odd_list is not None and wi < len(ref_tilt_odd_list)) else None
        if rt is not None and math.isfinite(float(rt)) and t_odd is not None and len(t_odd) == n_p:
            valid_tilt_cnt += 1
            if float(rt) <= 4.5:
                clean_tilt_cnt += 1
            dodd = np.abs(t_odd.astype(np.float64) - float(rt))
            # Cap tilt penalty at 12 dB so a single noisy chuck/bleed window (`ref_tilt=18 dB`) cannot obliterate a true match!
            sc = sc - 0.016 * np.clip(dodd, 0.0, 12.0)

        # Tier-1 7-Fiber JTFS Physical Affinity + Hard Causal Attack-Slope Pre-Filter (BEFORE live VST bounce!)
        rj = ref_jtfs_list[wi] if (ref_jtfs_list is not None and wi < len(ref_jtfs_list)) else None
        if has_jtfs_idx and isinstance(rj, dict) and bool(rj.get("valid", False)):
            qv_j = np.asarray(rj.get("jtfs_vec"), dtype=np.float64).reshape(-1)
            qn_j = float(np.linalg.norm(qv_j))
            if qv_j.shape == (jtfs_mat.shape[1],) and qn_j > 1e-9:
                n_jtfs_ref_wins += 1
                qu_j = (qv_j / qn_j).astype(np.float32)
                j_cos = (jtfs_mat @ qu_j).astype(np.float64)
                j_csls = (2.0 * j_cos - np.asarray(jtfs_r10, dtype=np.float64)) if bool(use_csls) else j_cos
                v_mask = np.asarray(jtfs_valid, dtype=bool) if (jtfs_valid is not None and len(jtfs_valid) == n_p) else np.ones(n_p, dtype=bool)
                win_jtfs_cos[:, wi] = np.where(v_mask, j_cos, np.nan)
                sc = np.where(v_mask, sc + 0.18 * j_csls, sc)
                ref_sh = float(rj.get("attack_sharpness", 0.0) or 0.0)
                ref_ft = float(rj.get("fast_transient_db_tilt", 0.0) or 0.0)
                # Crisp reference -> hard-penalize slow-attack bowed swells BEFORE wasting a live VST bounce!
                if ref_sh >= 18.0 and ref_ft >= -18.0:
                    slow_swell = (
                        v_mask
                        & (jtfs_sharp.astype(np.float64) < 0.62 * ref_sh)
                        & (jtfs_tilt.astype(np.float64) < min(-21.5, ref_ft - 4.5))
                    )
                    sc = np.where(slow_swell, sc - 0.45, sc)
                    jtfs_veto_cnt += slow_swell.astype(np.int32)
                elif ref_sh < 11.5 and ref_ft <= -23.0:
                    ultra_pluck = (
                        v_mask
                        & (jtfs_sharp.astype(np.float64) > 22.0)
                        & (jtfs_tilt.astype(np.float64) > ref_ft + 7.5)
                    )
                    sc = np.where(ultra_pluck, sc - 0.22, sc)

        win_pre[:, wi] = sc

    # Order-statistic fusion across contrasting windows (zero mean collapse; full per-window vector preserved!)
    s_pre = np.sort(win_pre, axis=1)
    idx_p25 = max(0, min(n_w - 1, int(math.floor(0.25 * (n_w - 1)))))
    idx_p50 = max(0, min(n_w - 1, int(math.floor(0.50 * (n_w - 1)))))
    fused_pre = 0.50 * s_pre[:, idx_p25] + 0.50 * s_pre[:, idx_p50]
    s_sim = np.sort(win_sim, axis=1)
    fused_sim = 0.50 * s_sim[:, idx_p25] + 0.50 * s_sim[:, idx_p50]

    # Prefer Pure-DI Kontakt instruments (`is_amped=False`) over pre-amped ones whenever reference is clean or mixed-clean
    if valid_tilt_cnt == 0 or clean_tilt_cnt >= 1:
        for ki, kent in enumerate(entries):
            if str(kent.get("engine", "")).lower() == "kontakt":
                k_amp = bool(kent.get("is_amped", "amped" in str(kent.get("patch", "")).lower()))
                fused_pre[ki] += (-0.06 if k_amp else +0.06)

    allow_mono = bool(float(chord_share) < 0.14)
    include_tril = bool(float(med_pitch) <= 54.0)
    include_ks = bool(float(med_pitch) >= 44.0)
    include_sfz = bool(float(med_pitch) >= 42.0)
    include_kontakt = bool(float(med_pitch) >= 42.0)

    inc_sigs = {
        (str(l.get("engine", "")).lower(), str(l.get("state") or l.get("patch") or l.get("sfz") or "").strip())
        for l in incumbent_layers
    }
    inc_l0 = incumbent_layers[0] if incumbent_layers else {}
    inc_surge_t_st = int(inc_l0.get("transpose_st") or 0) if str(inc_l0.get("engine", "")).lower() == "surge" else 0

    eng_caps = {
        "trilian": 4 if include_tril else 0,
        "keyscape": 3 if include_ks else 0,
        "kontakt": 2 if include_kontakt else 0,
        "tal": 2,
        "dexed": 2,
        "sfz": 2 if include_sfz else 0,
        "surge": 3,
    }
    eng_cnt: Dict[str, int] = {k: 0 for k in eng_caps}
    order = np.argsort(-fused_pre)
    order_raw = np.argsort(-fused_sim)
    csls_rank_map = {int(ii): int(r + 1) for r, ii in enumerate(order)}
    raw_rank_map = {int(ii): int(r + 1) for r, ii in enumerate(order_raw)}
    if diagnostics_out is not None:
        best_raw_by_eng: Dict[str, Dict[str, Any]] = {}
        for r_idx, ii_raw in enumerate(order_raw):
            ii_r = int(ii_raw)
            e_r = entries[ii_r]
            eng_r = str(e_r.get("engine", "")).lower()
            if eng_r not in best_raw_by_eng:
                best_raw_by_eng[eng_r] = {
                    "rank": int(r_idx + 1),
                    "label": str(e_r.get("label", "")),
                    "patch": str(e_r.get("patch", "")),
                    "layer": copy.deepcopy(e_r.get("layer") or {}),
                    "fused_sim": round(float(fused_sim[ii_r]), 4),
                    "fused_pre": round(float(fused_pre[ii_r]), 4),
                }
        best_csls_by_eng: Dict[str, Dict[str, Any]] = {}
        for r_idx, ii_c in enumerate(order):
            ii_k = int(ii_c)
            e_k = entries[ii_k]
            eng_k = str(e_k.get("engine", "")).lower()
            if eng_k not in best_csls_by_eng:
                best_csls_by_eng[eng_k] = {
                    "rank": int(r_idx + 1),
                    "label": str(e_k.get("label", "")),
                    "patch": str(e_k.get("patch", "")),
                    "layer": copy.deepcopy(e_k.get("layer") or {}),
                    "fused_sim": round(float(fused_sim[ii_k]), 4),
                    "fused_pre": round(float(fused_pre[ii_k]), 4),
                }
        diagnostics_out["index_total_patches"] = int(n_p)
        diagnostics_out["jtfs_7fiber_active"] = bool(n_jtfs_ref_wins > 0)
        if n_jtfs_ref_wins > 0:
            _valid_jcos = win_jtfs_cos[np.isfinite(win_jtfs_cos)]
            diagnostics_out["jtfs_max_cos"] = round(float(np.max(_valid_jcos)), 4) if len(_valid_jcos) else 0.0
            diagnostics_out["jtfs_slow_attack_vetoed_count"] = int(np.sum(jtfs_veto_cnt > 0))
        diagnostics_out["best_raw_cos_by_engine"] = best_raw_by_eng
        diagnostics_out["best_csls_by_engine"] = best_csls_by_eng
        diagnostics_out["top12_raw_cos"] = [
            {
                "rank": int(r + 1),
                "engine": str(entries[int(ii_r)].get("engine", "")),
                "label": str(entries[int(ii_r)].get("label", "")),
                "patch": str(entries[int(ii_r)].get("patch", "")),
                "layer": copy.deepcopy(entries[int(ii_r)].get("layer") or {}),
                "fused_sim": round(float(fused_sim[int(ii_r)]), 4),
                "fused_pre": round(float(fused_pre[int(ii_r)]), 4),
            }
            for r, ii_r in enumerate(order_raw[:12])
        ]
        diagnostics_out["top12_csls"] = [
            {
                "rank": int(r + 1),
                "engine": str(entries[int(ii_k)].get("engine", "")),
                "label": str(entries[int(ii_k)].get("label", "")),
                "patch": str(entries[int(ii_k)].get("patch", "")),
                "layer": copy.deepcopy(entries[int(ii_k)].get("layer") or {}),
                "fused_sim": round(float(fused_sim[int(ii_k)]), 4),
                "fused_pre": round(float(fused_pre[int(ii_k)]), 4),
            }
            for r, ii_k in enumerate(order[:12])
        ]
    out: List[Dict[str, Any]] = []
    seen = set(inc_sigs)

    def _entry_ok(ii: int) -> bool:
        ent = entries[ii]
        eng = str(ent.get("engine", "")).lower()
        if eng in FORBIDDEN_ENGINES or eng_cnt.get(eng, 0) >= eng_caps.get(eng, 0):
            return False
        if bool(ent.get("is_mono", False)) and (not allow_mono) and eng != "trilian":
            return False
        if float(med_pitch) <= 48.0 and (not bool(ent.get("is_bass", False))) and float(ent.get("med_pitch", 60.0)) > 54.0:
            return False
        p90_v = float(p90_arr[ii]) if (p90_arr is not None and len(p90_arr) == n_p) else float(ent.get("probe_pitch_span_p90_ct", 0.0) or 0.0)
        if p90_v > float(max_probe_pitch_span_ct):
            return False
        p_str = str(ent.get("patch") or "").strip()
        if (not p_str) or (eng, p_str) in seen:
            return False
        return True

    def _append_entry(ii: int) -> None:
        ent = entries[ii]
        eng = str(ent.get("engine", "")).lower()
        p_str = str(ent.get("patch") or "").strip()
        p90_v = float(p90_arr[ii]) if (p90_arr is not None and len(p90_arr) == n_p) else float(ent.get("probe_pitch_span_p90_ct", 0.0) or 0.0)
        seen.add((eng, p_str))
        lyr = copy.deepcopy(ent["layer"])
        if eng == "surge" and float(med_pitch) <= 44.0:
            lyr["transpose_st"] = inc_surge_t_st
        out.append({
            "label": str(ent["label"]),
            "engine": eng,
            "patch": p_str,
            "vec_sim": round(float(fused_sim[ii]), 4),
            "csls_pre_score": round(float(fused_pre[ii]), 4),
            "index_raw_cos_rank": int(raw_rank_map.get(ii, -1)),
            "index_csls_rank": int(csls_rank_map.get(ii, -1)),
            "index_total_patches": int(n_p),
            "per_win_sims": [round(float(x), 4) for x in win_sim[ii]],
            "probe_pitch_span_p90_ct": round(p90_v, 2),
            "retrieval_source": "direct_step3_e_timbre_dry_64_index_v3_allwin",
            "layer": lyr,
        })
        eng_cnt[eng] = eng_cnt.get(eng, 0) + 1

    # Pass 1 (Pure acoustic 7-engine diversity seed): ensure every active engine with a plausible
    # match (`fused_sim >= 0.55`, or for Kontakt whenever any Kontakt state reaches `>= 0.45` so
    # an Amped/Palm-Mute `#1` hit never starves the 16-entry Pure-DI Sustain cluster!) gets its
    # top-1 candidate evaluated before greedy fill.
    best_k_sim_any = max(
        (float(fused_sim[i]) for i in range(n_p) if str(entries[i].get("engine", "")).lower() == "kontakt"),
        default=-1.0,
    )
    seeded_engs: set[str] = set()
    for idx in order:
        ii = int(idx)
        ent_s = entries[ii]
        eng = str(ent_s.get("engine", "")).lower()
        if eng in seeded_engs:
            continue
        if eng == "kontakt":
            _k_amp_s = bool(ent_s.get("is_amped", "amped" in str(ent_s.get("patch", "")).lower()))
            _k_art_s = str(ent_s.get("articulation", (ent_s.get("layer") or {}).get("articulation", "sustain"))).lower()
            if _k_amp_s or _k_art_s != "sustain":
                continue
            if best_k_sim_any < 0.45 or float(fused_sim[ii]) < 0.25:
                continue
        elif float(fused_sim[ii]) < 0.55:
            continue
        if not _entry_ok(ii):
            continue
        _append_entry(ii)
        seeded_engs.add(eng)
        if len(out) >= int(max_candidates):
            break

    # Pass 2: Kontakt subtype diversity (`<= 2` Kontakt total): when Pass 1 seeded 1 Pure-DI Sustain
    # Kontakt state, let the 2nd Kontakt slot sample the best complementary subtype (`is_amped` SO or
    # `palm_mute`, falling back to a distinct guitar body) whenever `fused_sim >= 0.35` so live audition
    # compares BOTH Pure-DI Sustain AND the top-ranked Amped/Palm-Mute physics side-by-side!
    k_seeded = [c for c in out if c["engine"] == "kontakt"]
    if len(k_seeded) == 1 and eng_cnt.get("kontakt", 0) < eng_caps.get("kontakt", 0) and len(out) < int(max_candidates):
        k0_lyr = k_seeded[0].get("layer") or {}
        k0_art = str(k0_lyr.get("articulation", "sustain")).lower()
        k0_amp = bool("amped" in str(k_seeded[0].get("patch", "")).lower())
        k0_pre = float(k_seeded[0].get("csls_pre_score", -9.0))
        for idx in order:
            ii = int(idx)
            ent_k = entries[ii]
            if str(ent_k.get("engine", "")).lower() != "kontakt":
                continue
            ent_art = str(ent_k.get("articulation", (ent_k.get("layer") or {}).get("articulation", "sustain"))).lower()
            ent_amp = bool(ent_k.get("is_amped", "amped" in str(ent_k.get("patch", "")).lower()))
            if (ent_art == k0_art) and (ent_amp == k0_amp):
                continue
            if float(fused_sim[ii]) < 0.35 and float(fused_pre[ii]) < k0_pre - 0.45:
                continue
            if not _entry_ok(ii):
                continue
            _append_entry(ii)
            break

    # Pass 3: greedy fill remaining slots in strict `fused_pre` order up to `eng_caps`
    for idx in order:
        if len(out) >= int(max_candidates):
            break
        ii = int(idx)
        if not _entry_ok(ii):
            continue
        _append_entry(ii)

    out.sort(key=lambda z: -float(z["csls_pre_score"]))
    return out[: int(max_candidates)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-host", default="http://127.0.0.1:8767")
    ap.add_argument("--step3-model", default="h1_v8_step3_factorized", choices=("h1_v8_step3_factorized", "h1_v8_step3_6b"))
    ap.add_argument("--seed-from-v1", action="store_true")
    ap.add_argument("--populate-cache-only", action="store_true")
    ap.add_argument("--n-keyscape", type=int, default=80)
    ap.add_argument("--n-trilian", type=int, default=75)
    ap.add_argument("--n-surge-3rdparty", type=int, default=80)
    ap.add_argument("--no-reuse", action="store_true")
    args = ap.parse_args()
    build_step3_timbre_index(
        live_host_url=str(args.live_host),
        step3_model_variant=str(args.step3_model),
        seed_from_meta=(DEFAULT_STEP3_INDEX_META if bool(args.seed_from_v1) else None),
        seed_exact_roster=bool(args.seed_from_v1),
        populate_cache_only=bool(args.populate_cache_only),
        n_keyscape=int(args.n_keyscape),
        n_trilian=int(args.n_trilian),
        n_surge_3rdparty=int(args.n_surge_3rdparty),
        reuse_existing=(not bool(args.no_reuse)),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
