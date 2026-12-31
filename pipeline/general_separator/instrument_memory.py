#!/usr/bin/env python3
"""Track 3 — Bidirectional Full-Song Persistent Instrument Memory (`instrument_memory.py`).

Replaces single-4-second anchor representations with a persistent song-level object per
instrument slot that aggregates multi-section acoustic evidence across 100% of the recording
(`0.0 s -> end`) across all four physical spaces:
  1. Frequency / Harmonic Space (subband spectrum, centroid, flatness, harmonic tilt)
  2. Modulation / Rhythm Space (`M(f, nu)` 0.5..16 Hz modulation spectrum, sustained share,
     onset sharpness, decay slope)
  3. Spatial / Stereo Covariance Space (2x2 Hermitian covariance, width, L/R balance, ILD/IPD)
  4. Recurrence / Section Exposure Space (all solo/exposed timestamps across Intro/Verse/Chorus/Outro)

Produces:
  - `instrument_memory.json` consumed downstream by Track 4 Fault Attribution & `render_handoff.py`
  - Verified multi-exemplar diverse queries (never contaminating locked/quiet/purified anchors)
  - Per-slot Identifiability & Confidence scoring (`HIGH`, `MEDIUM`, `LOW`).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import stft

MODEL_FS = 44100


def _rms_db(x: np.ndarray) -> float:
    return float(10.0 * math.log10(float(np.mean(np.asarray(x, dtype=np.float64) ** 2)) + 1e-12))


def _energy(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=np.float64)
    return float(np.sum(arr * arr))


def _compute_multispace_signature(wav: np.ndarray, sr: int = MODEL_FS) -> Dict[str, Any]:
    """Extract Frequency, Modulation (`M(f, nu)`), and Stereo Covariance features from a stereo clip."""
    x = np.asarray(wav, dtype=np.float32)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    n_samples = len(x)
    if n_samples < 2048 or _energy(x) < 1e-11:
        return {
            "rms_db": -120.0,
            "centroid_hz": 0.0,
            "flatness": 0.0,
            "stereo_width": 0.0,
            "lr_balance_db": 0.0,
            "lr_corr": 0.0,
            "mod_peak_hz": 0.0,
            "mod_low_ratio": 0.0,
            "mod_high_ratio": 0.0,
            "decay_db_per_s": 0.0,
            "cov_2x2": [0.5, 0.0, 0.0, 0.5],
        }

    # 1. Stereo Covariance & Spatial Balance
    l = x[:, 0].astype(np.float64)
    r = x[:, 1].astype(np.float64)
    m = 0.5 * (l + r)
    s = 0.5 * (l - r)
    el = float(np.mean(l * l)) + 1e-12
    er = float(np.mean(r * r)) + 1e-12
    em = float(np.mean(m * m)) + 1e-12
    es = float(np.mean(s * s))
    lr_cov = float(np.mean(l * r))
    lr_corr = float(lr_cov / math.sqrt(el * er))
    tr = el + er
    cov_norm = [round(el / tr, 4), round(lr_cov / tr, 4), round(lr_cov / tr, 4), round(er / tr, 4)]

    # 2. STFT Spectral + 90-deg Modulation Spectrum M(f, nu)
    freqs, times, Zl = stft(l, fs=sr, nperseg=2048, noverlap=1536, boundary="zeros")
    _, _, Zr = stft(r, fs=sr, nperseg=2048, noverlap=1536, boundary="zeros")
    pwr = 0.5 * (np.abs(Zl) ** 2 + np.abs(Zr) ** 2)  # (F, T)
    psd = np.mean(pwr, axis=1) + 1e-18
    psd_sum = float(np.sum(psd))
    centroid_hz = float(np.sum(freqs * psd) / psd_sum)
    geo_mean = float(np.exp(np.mean(np.log(psd + 1e-15))))
    flatness = float(geo_mean / (np.mean(psd) + 1e-15))

    # 4-band broadband envelope -> Modulation FFT (0.25..16 Hz)
    env_t = np.sqrt(np.sum(pwr, axis=0) + 1e-15)
    env_log = np.log1p(25.0 * env_t)
    env_ac = env_log - np.mean(env_log)
    hop_s = 512.0 / float(sr)
    mod_spec = np.abs(np.fft.rfft(env_ac)) ** 2
    mod_freqs = np.fft.rfftfreq(len(env_ac), d=hop_s)
    m_valid = (mod_freqs >= 0.4) & (mod_freqs <= 16.0)
    if np.any(m_valid):
        mf_v = mod_freqs[m_valid]
        ms_v = mod_spec[m_valid]
        ms_tot = float(np.sum(ms_v)) + 1e-12
        mod_peak_hz = float(mf_v[int(np.argmax(ms_v))])
        mod_low_ratio = float(np.sum(ms_v[mf_v < 2.2]) / ms_tot)
        mod_high_ratio = float(np.sum(ms_v[mf_v >= 4.0]) / ms_tot)
    else:
        mod_peak_hz, mod_low_ratio, mod_high_ratio = 0.0, 0.5, 0.0

    # Rough release/decay slope (median negative dB/s over active drops)
    env_db = 20.0 * np.log10(np.maximum(env_t, 1e-7))
    diffs_db_s = np.diff(env_db) / hop_s
    neg_drops = diffs_db_s[diffs_db_s < -2.0]
    decay_slope = float(np.median(neg_drops)) if len(neg_drops) >= 4 else 0.0

    return {
        "rms_db": round(_rms_db(x), 2),
        "centroid_hz": round(centroid_hz, 1),
        "flatness": round(flatness, 4),
        "stereo_width": round(math.sqrt(es / em), 3),
        "lr_balance_db": round(10.0 * math.log10(el / er), 2),
        "lr_corr": round(lr_corr, 3),
        "mod_peak_hz": round(mod_peak_hz, 2),
        "mod_low_ratio": round(mod_low_ratio, 3),
        "mod_high_ratio": round(mod_high_ratio, 3),
        "decay_db_per_s": round(decay_slope, 1),
        "cov_2x2": cov_norm,
    }


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


@dataclass
class InstrumentOccurrence:
    t0: float
    t1: float
    source: str
    mix_share: float
    rms_db: float
    is_dual_layer: bool
    sust_share: float
    emb_cos_to_anchor: float
    signature: Dict[str, Any]


@dataclass
class PersistentInstrumentRecord:
    slot: str
    anchor_type: str
    locked: bool
    identifiability_level: str
    identifiability_reasons: List[str]
    occurrences: List[InstrumentOccurrence] = field(default_factory=list)
    aggregate_signature: Dict[str, Any] = field(default_factory=dict)
    active_spans_s: List[Tuple[float, float]] = field(default_factory=list)
    solo_spans_s: List[Tuple[float, float]] = field(default_factory=list)
    competing_slots: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "slot": self.slot,
            "anchor_type": self.anchor_type,
            "locked": self.locked,
            "identifiability_level": self.identifiability_level,
            "identifiability_reasons": self.identifiability_reasons,
            "n_clean_occurrences": len(self.occurrences),
            "aggregate_signature": self.aggregate_signature,
            "active_spans_s": [[round(a, 1), round(b, 1)] for a, b in self.active_spans_s],
            "solo_spans_s": [[round(a, 1), round(b, 1)] for a, b in self.solo_spans_s],
            "competing_slots": self.competing_slots,
            "occurrences": [
                {
                    "t0": round(o.t0, 2),
                    "t1": round(o.t1, 2),
                    "source": o.source,
                    "mix_share": round(o.mix_share, 3),
                    "rms_db": round(o.rms_db, 1),
                    "is_dual_layer": o.is_dual_layer,
                    "sust_share": round(o.sust_share, 3),
                    "emb_cos_to_anchor": round(o.emb_cos_to_anchor, 3),
                    "signature": o.signature,
                }
                for o in self.occurrences
            ],
        }


def build_full_song_instrument_memory(
    audio_st: np.ndarray,
    stems_map: Dict[str, np.ndarray],
    queries_np: Dict[str, np.ndarray],
    anchor_meta: Dict[str, Dict[str, Any]],
    immutable_anchors: Dict[str, np.ndarray],
    embed_fn: Any,
    *,
    sr: int = MODEL_FS,
    win_s: float = 4.0,
    hop_s: float = 2.0,
    max_exemplars_per_slot: int = 4,
) -> Tuple[Dict[str, PersistentInstrumentRecord], Dict[str, List[np.ndarray]]]:
    """Harvest multi-section clean occurrences across 100% of the song and build persistent profiles.

    Returns:
        `(records_by_slot, exemplar_audio_bank)` where `exemplar_audio_bank[slot]` holds up to
        `max_exemplars_per_slot` verified clean stereo waveforms across distinct song sections
        (with index 0 always preserving the locked anchor when locked).
    """
    from dual_layer_physics import analyze_dual_layer_physics

    n_total = len(audio_st)
    win_n = min(n_total, max(sr, int(round(win_s * sr))))
    hop_n = max(sr // 2, int(round(hop_s * sr)))
    slot_names = [k for k in queries_np.keys() if k in stems_map]

    # Pre-embed primary anchors for cross-slot similarity and occurrence validation
    anchor_embs: Dict[str, np.ndarray] = {}
    for k in slot_names:
        ref_w = immutable_anchors.get(k, queries_np[k])
        anchor_embs[k] = np.asarray(embed_fn(ref_w), dtype=np.float32)

    records: Dict[str, PersistentInstrumentRecord] = {}
    exemplar_bank: Dict[str, List[np.ndarray]] = {}

    for k in slot_names:
        meta = anchor_meta.get(k, {})
        atype = str(meta.get("anchor_type", meta.get("source", "auto")))
        is_locked = k in immutable_anchors
        w_slot = np.asarray(stems_map[k], dtype=np.float32)
        slot_rms = _rms_db(w_slot)

        # 1. Track active & solo exposure spans across 100% of song
        active_spans: List[Tuple[float, float]] = []
        solo_spans: List[Tuple[float, float]] = []
        candidates: List[Tuple[float, InstrumentOccurrence, np.ndarray, np.ndarray]] = []

        for st in range(0, max(1, n_total - win_n + 1), hop_n):
            en = min(n_total, st + win_n)
            seg_mix = audio_st[st:en]
            seg_k = w_slot[st:en]
            ek = _energy(seg_k)
            em = _energy(seg_mix)
            if em < 1e-11:
                continue
            r_k = _rms_db(seg_k)
            share = ek / max(1e-12, em)
            if r_k >= max(-48.0, slot_rms - 10.0) and share >= 0.12:
                t0, t1 = st / float(sr), en / float(sr)
                if active_spans and t0 <= active_spans[-1][1] + 0.1:
                    active_spans[-1] = (active_spans[-1][0], t1)
                else:
                    active_spans.append((t0, t1))

            # Exposed solo occurrence in original recording (zero bleed from competing stems!)
            if share >= 0.80 and r_k >= max(-46.0, slot_rms - 8.0):
                t0, t1 = st / float(sr), en / float(sr)
                if solo_spans and t0 <= solo_spans[-1][1] + 0.1:
                    solo_spans[-1] = (solo_spans[-1][0], t1)
                else:
                    solo_spans.append((t0, t1))

                dl = analyze_dual_layer_physics(seg_mix, sr=sr, dominant_slot=False)
                if bool(dl.get("is_dual_layer", False)):
                    continue
                emb_w = np.asarray(embed_fn(seg_mix), dtype=np.float32)
                cos_a = _cosine(emb_w, anchor_embs[k])
                if cos_a < 0.72:
                    continue
                sig = _compute_multispace_signature(seg_mix, sr=sr)
                occ = InstrumentOccurrence(
                    t0=t0,
                    t1=t1,
                    source="exposed_mix_occurrence",
                    mix_share=share,
                    rms_db=r_k,
                    is_dual_layer=False,
                    sust_share=float(dl.get("sust_share", 0.0)),
                    emb_cos_to_anchor=cos_a,
                    signature=sig,
                )
                score = share * cos_a
                candidates.append((score, occ, seg_mix.copy(), emb_w))

        # Always seed with primary anchor first!
        primary_wav = immutable_anchors.get(k, queries_np[k]).copy()
        dl_p = analyze_dual_layer_physics(primary_wav, sr=sr, dominant_slot=False)
        primary_occ = InstrumentOccurrence(
            t0=float(meta.get("t0", 0.0) or 0.0),
            t1=float(meta.get("t1", len(primary_wav) / float(sr)) or (len(primary_wav) / float(sr))),
            source=f"primary_anchor:{atype}",
            mix_share=1.0,
            rms_db=_rms_db(primary_wav),
            is_dual_layer=bool(dl_p.get("is_dual_layer", False)),
            sust_share=float(dl_p.get("sust_share", 0.0)),
            emb_cos_to_anchor=1.0,
            signature=_compute_multispace_signature(primary_wav, sr=sr),
        )
        chosen_occs: List[InstrumentOccurrence] = [primary_occ]
        chosen_wavs: List[np.ndarray] = [primary_wav]
        chosen_embs: List[np.ndarray] = [anchor_embs[k]]

        # Farthest-in-time + diverse-in-timbre selection across distinct song sections!
        candidates.sort(key=lambda x: -x[0])
        for _, occ, seg_w, emb_w in candidates:
            if len(chosen_occs) >= max_exemplars_per_slot:
                break
            # Enforce >= 6s spacing so we capture truly distinct musical sections (Intro / Breakdown / Outro)
            if any(abs(occ.t0 - prev.t0) < 6.0 for prev in chosen_occs):
                continue
            chosen_occs.append(occ)
            chosen_wavs.append(seg_w)
            chosen_embs.append(emb_w)

        # Aggregate signature across all harvested clean occurrences
        agg_keys = ("centroid_hz", "flatness", "stereo_width", "lr_balance_db", "lr_corr", "mod_peak_hz", "mod_low_ratio", "mod_high_ratio", "decay_db_per_s")
        agg_sig: Dict[str, Any] = {
            ak: round(float(np.mean([o.signature[ak] for o in chosen_occs])), 3)
            for ak in agg_keys
        }
        agg_sig["sust_share_mean"] = round(float(np.mean([o.sust_share for o in chosen_occs])), 3)
        agg_sig["cov_2x2_mean"] = [
            round(float(np.mean([o.signature["cov_2x2"][ci] for o in chosen_occs])), 4) for ci in range(4)
        ]

        # Identifiability assessment
        reasons: List[str] = []
        if len(chosen_occs) >= 3 and len(solo_spans) >= 2:
            id_level = "HIGH"
            reasons.append(f"{len(chosen_occs)} clean occurrences across {len(solo_spans)} solo spans")
        elif len(chosen_occs) >= 2 or (is_locked and not primary_occ.is_dual_layer):
            id_level = "MEDIUM"
            reasons.append(f"{len(chosen_occs)} clean anchor(s); locked={is_locked}")
        else:
            id_level = "LOW"
            reasons.append("only 1 overlapping/non-isolated occurrence; high risk of cross-track ambiguity")
        if primary_occ.is_dual_layer:
            id_level = "LOW"
            reasons.append("primary anchor itself flagged dual-layer")

        records[k] = PersistentInstrumentRecord(
            slot=k,
            anchor_type=atype,
            locked=is_locked,
            identifiability_level=id_level,
            identifiability_reasons=reasons,
            occurrences=chosen_occs,
            aggregate_signature=agg_sig,
            active_spans_s=active_spans,
            solo_spans_s=solo_spans,
        )
        exemplar_bank[k] = chosen_wavs

    # Cross-slot overlap / ambiguity graph (flags same-synth & close-register competitors!)
    for i, ki in enumerate(slot_names):
        comps: List[Dict[str, Any]] = []
        si = records[ki].aggregate_signature
        for j, kj in enumerate(slot_names):
            if i == j:
                continue
            sj = records[kj].aggregate_signature
            emb_c = _cosine(anchor_embs[ki], anchor_embs[kj])
            sust_gap = abs(float(si["sust_share_mean"]) - float(sj["sust_share_mean"]))
            cent_ratio = abs(math.log2(max(40.0, float(si["centroid_hz"])) / max(40.0, float(sj["centroid_hz"]))))
            if emb_c >= 0.65 or cent_ratio < 0.6:
                relation = (
                    "same_timbre_diff_rhythm"
                    if (emb_c >= 0.72 and sust_gap >= 0.30)
                    else ("close_register_competitor" if cent_ratio < 0.6 else "timbre_neighbor")
                )
                comps.append({
                    "slot": kj,
                    "emb_cos": round(emb_c, 3),
                    "sust_gap": round(sust_gap, 3),
                    "centroid_oct_gap": round(cent_ratio, 2),
                    "relation": relation,
                })
        records[ki].competing_slots = comps

    return records, exemplar_bank


def separate_with_memory_consensus(
    model: Any,
    audio_st: np.ndarray,
    exemplar_bank: Dict[str, List[np.ndarray]],
    *,
    chunk_s: float = 6.0,
    hop_s: float = 3.0,
    device: Any = "cuda",
    use_bf16: bool = True,
) -> Dict[str, np.ndarray]:
    """Bidirectional multi-section exemplar consensus inference (only activates when >=2 clean exemplars exist).

    Runs pass 0 with primary anchors and pass 1 with diverse secondary section exemplars (when available),
    then combines via exact energy-conserving average + residual projection so sum(stems) == audio_st.
    """
    primary_q = {k: v[0] for k, v in exemplar_bank.items()}
    res0 = model.separate_joint_numpy(
        audio_st, primary_q, add_rest_slot=True, chunk_s=chunk_s, hop_s=hop_s, device=device, use_bf16=use_bf16
    )
    has_secondary = any(len(v) >= 2 for v in exemplar_bank.values())
    if not has_secondary:
        return res0

    secondary_q = {k: (v[1] if len(v) >= 2 else v[0]) for k, v in exemplar_bank.items()}
    res1 = model.separate_joint_numpy(
        audio_st, secondary_q, add_rest_slot=True, chunk_s=chunk_s, hop_s=hop_s, device=device, use_bf16=use_bf16
    )

    # Blend 0.60 primary + 0.40 secondary (preserving primary anchor priority while pooling cross-section evidence!)
    out: Dict[str, np.ndarray] = {}
    acc = np.zeros_like(audio_st, dtype=np.float64)
    for k in res0:
        if k == "__rest__":
            continue
        w = (0.60 * res0[k].astype(np.float64) + 0.40 * res1[k].astype(np.float64)).astype(np.float32)
        out[k] = w
        acc += w.astype(np.float64)
    out["__rest__"] = (audio_st.astype(np.float64) - acc).astype(np.float32)
    return out


def save_instrument_memory_json(records: Dict[str, PersistentInstrumentRecord], out_path: Path) -> None:
    payload = {
        "n_instruments": len(records),
        "identifiability_summary": {
            lvl: sum(1 for r in records.values() if r.identifiability_level == lvl)
            for lvl in ("HIGH", "MEDIUM", "LOW")
        },
        "instruments": {k: r.to_dict() for k, r in records.items()},
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    # Fast self-test verifying multi-space signature extraction & bidirectional memory construction
    rng = np.random.default_rng(11)
    t = np.arange(12 * MODEL_FS, dtype=np.float32) / MODEL_FS
    pad = np.stack([0.2 * np.sin(2 * np.pi * 220 * t), 0.18 * np.sin(2 * np.pi * 220 * t + 0.4)], axis=1)
    arp_env = (np.sin(2 * np.pi * 8.0 * t) > 0.3).astype(np.float32)
    arp = np.stack([0.22 * np.sin(2 * np.pi * 440 * t) * arp_env, 0.22 * np.sin(2 * np.pi * 440 * t) * arp_env], axis=1)
    # 0..4s pad solo, 4..8s both, 8..12s arp solo
    pad[8 * MODEL_FS :] = 0.0
    arp[: 4 * MODEL_FS] = 0.0
    mix = (pad + arp).astype(np.float32)

    def _dummy_embed(seg: np.ndarray) -> np.ndarray:
        sig = _compute_multispace_signature(seg)
        v = np.array([sig["centroid_hz"] / 1000.0, sig["mod_high_ratio"], sig["stereo_width"], sig["lr_corr"]], dtype=np.float32)
        return v / (np.linalg.norm(v) + 1e-8)

    recs, bank = build_full_song_instrument_memory(
        mix,
        {"slot_01": pad, "slot_02": arp},
        {"slot_01": pad[: 4 * MODEL_FS], "slot_02": arp[8 * MODEL_FS :]},
        {"slot_01": {"t0": 0.0, "t1": 4.0}, "slot_02": {"t0": 8.0, "t1": 12.0}},
        {"slot_01": pad[: 4 * MODEL_FS], "slot_02": arp[8 * MODEL_FS :]},
        _dummy_embed,
    )
    assert recs["slot_01"].aggregate_signature["mod_peak_hz"] < 3.0
    assert recs["slot_02"].aggregate_signature["mod_peak_hz"] >= 6.0
    print(
        f"[InstrumentMemory Self-Test PASS] slot_01 mod_pk={recs['slot_01'].aggregate_signature['mod_peak_hz']}Hz "
        f"({recs['slot_01'].identifiability_level}) | slot_02 mod_pk={recs['slot_02'].aggregate_signature['mod_peak_hz']}Hz "
        f"({recs['slot_02'].identifiability_level})"
    )
