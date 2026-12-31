#!/usr/bin/env python3
"""Direct-Sound Exponential Embedding Pooling Wrapper for `H1 v7.4` (`0.0` Note Drift, Byte-Frozen `h1_v7_model.py`).

Physics & `EVIDENCE_PRESERVATION.md` basis:
- Inside byte-frozen `StereoHarmNetV7Universal` (`h1_v7_model.py`, `41ab21a3...`), the `12`-D stereo-odd embedding
  `e_anti(t)` is extracted via two depthwise temporal convolutions with total receptive field `+-200 ms` (`400 ms`).
- On sustained or reverberant notes (`1.0-4.0 s`), frames far past onset (`dt > 0.6 s`) are dominated by diffuse
  uncorrelated room reverb and overlapping later notes from other instruments; uniform full-span pooling in
  `h1_v6_model.py:L460-465` dilutes direct onset evidence by `4-8x`.
- Weighting each frame smoothly by direct-sound proximity `w(dt) = max(p_fr[t, k], 0.05) * exp(-dt / tau)`
  (`tau = 35.0` frames = `350 ms`) preserves every frame without arbitrary hard cutoffs, keeps `0.0` note drift
  against frozen `decode_v6_probs`, and preserves exact IEEE-754 `c^0` (`0.5x == 2.0x`) & `L <-> R` equivariance
  (`swap ARI == 1.0`, `E105-R1 == [0, 0, 0]`).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_V7_DIR = _THIS_DIR.parent / "G06_H1_v7_real_stems_universal"
_V6_DIR = _THIS_DIR.parent / "G06_H1_v6_universal_leap"
_V5_DIR = _THIS_DIR.parent / "G06_H1_v5_offline_leap"
_V31_DIR = _THIS_DIR.parent / "G06_H1_v31_clean_bridge"
for _d in (str(_V7_DIR), str(_V6_DIR), str(_V5_DIR), str(_V31_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np
import torch

from h1_v31_model import cluster_embeddings_v31
from h1_v6_model import DECODE_PARAMS_V6, decode_v6_probs
from stereo_frontend_v31 import HOP_S, MIDI_LO, N_KEYS, StereoSCMFrontendV31

EMB_DECAY_TAU_FRAMES_V74: float = 35.0


def repool_and_cluster_direct_v74(
    events: List[Dict[str, Any]],
    p_fr: np.ndarray,
    emb_t: np.ndarray,
    tau_frames: Optional[float] = EMB_DECAY_TAU_FRAMES_V74,
    use_merge: bool = True,
    return_both_clust: bool = False,
    dist_thr: float = float(DECODE_PARAMS_V6["dist_thr"]),
    merge_cos_thr: float = float(DECODE_PARAMS_V6["merge_cos_thr"]),
) -> Any:
    """Re-pool `emb_t` with direct-sound exponential weighting (`tau_frames`) & re-cluster (`0.0` note drift)."""
    if not events:
        return ([], []) if return_both_clust else []
    T = int(p_fr.shape[0])
    embs: List[np.ndarray] = []
    for e in events:
        ki = max(0, min(N_KEYS - 1, int(e["pitch_midi"]) - MIDI_LO))
        f0 = max(0, min(T - 1, int(round(float(e["onset_s"]) / HOP_S))))
        f1 = max(f0 + 1, min(T, int(round(float(e["offset_s"]) / HOP_S))))
        w_fr = np.maximum(p_fr[f0:f1, ki], 0.05)
        if tau_frames is not None and float(tau_frames) > 0.0:
            dt = np.arange(f1 - f0, dtype=np.float32)
            w_e = (w_fr * np.exp(-dt / float(tau_frames))).astype(np.float32)[:, None]
        else:
            w_e = w_fr.astype(np.float32)[:, None]
        v = np.sum(emb_t[f0:f1, ki, :] * w_e, axis=0)
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-8:
            v = v / nrm
        embs.append(v)

    emb_mat = np.stack(embs, axis=0)
    on_arr = np.asarray([float(e["onset_s"]) for e in events], dtype=np.float64)
    off_arr = np.asarray([float(e["offset_s"]) for e in events], dtype=np.float64)

    if return_both_clust:
        tids_m = cluster_embeddings_v31(emb_mat, on_arr, off_arr, max_k=6, dist_thr=dist_thr, use_merge=True, merge_cos_thr=merge_cos_thr)
        tids_r = cluster_embeddings_v31(emb_mat, on_arr, off_arr, max_k=6, dist_thr=dist_thr, use_merge=False, merge_cos_thr=merge_cos_thr)
        ev_m = [dict(e, track_id=int(tid)) for e, tid in zip(events, tids_m)]
        ev_r = [dict(e, track_id=int(tid)) for e, tid in zip(events, tids_r)]
        return ev_m, ev_r

    tids = cluster_embeddings_v31(emb_mat, on_arr, off_arr, max_k=6, dist_thr=dist_thr, use_merge=use_merge, merge_cos_thr=merge_cos_thr)
    return [dict(e, track_id=int(tid)) for e, tid in zip(events, tids)]


def transcribe_v74_single_pass_all(
    model: Any,
    wav_stereo: np.ndarray,
    device: torch.device,
    sr: Optional[int] = None,
    tau_frames: float = EMB_DECAY_TAU_FRAMES_V74,
    chunk_s: float = 12.0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Single forward pass returning `(p2_direct_mrg, p2_direct_raw, p2_fullpool_mrg, p2_v31dec_mrg, p1_direct_mrg)`."""
    w = np.asarray(wav_stereo, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] != 2 or w.shape[0] < 128 or float(np.max(np.abs(w))) <= 1e-10:
        return [], [], [], [], []
    rms = math.sqrt(0.5 * (float(np.mean(w[:, 0] ** 2)) + float(np.mean(w[:, 1] ** 2))))
    if rms <= 1e-10:
        return [], [], [], [], []
    w_norm = (w / rms).astype(np.float32)

    model.eval()
    sr_use = int(sr) if sr is not None else int(model.sr)
    if sr_use == int(model.sr):
        fe = model.frontend
    else:
        cache = getattr(model, "_sr_fe_cache", None)
        if cache is None:
            cache = {}
            setattr(model, "_sr_fe_cache", cache)
        fe_key = (sr_use, str(device))
        if fe_key not in cache:
            cache[fe_key] = StereoSCMFrontendV31(sr=sr_use, hop_s=HOP_S).to(device).eval()
        fe = cache[fe_key]

    with torch.no_grad():
        wt = torch.from_numpy(w_norm).unsqueeze(0).to(device)
        xs, xa, s0a = fe.extract(wt)
        T = int(xs.shape[2])
        chunk_f = int(round(chunk_s / HOP_S))
        overlap_f = 150
        if T <= chunk_f:
            out = model.forward_features(xs, xa)
            p_on = torch.sigmoid(out["onset_logit"][0]).cpu().numpy()
            p_off = torch.sigmoid(out["offset_logit"][0]).cpu().numpy()
            p_fr = torch.sigmoid(out["frame_logit"][0]).cpu().numpy()
            emb_t = out["track_emb"][0].cpu().numpy()
            p1_on = torch.sigmoid(out["p1_onset_logit"][0]).cpu().numpy()
            p1_off = torch.sigmoid(out["p1_offset_logit"][0]).cpu().numpy()
            p1_fr = torch.sigmoid(out["p1_frame_logit"][0]).cpu().numpy()
        else:
            p_on = np.zeros((T, N_KEYS), dtype=np.float32)
            p_off = np.zeros((T, N_KEYS), dtype=np.float32)
            p_fr = np.zeros((T, N_KEYS), dtype=np.float32)
            p1_on = np.zeros((T, N_KEYS), dtype=np.float32)
            p1_off = np.zeros((T, N_KEYS), dtype=np.float32)
            p1_fr = np.zeros((T, N_KEYS), dtype=np.float32)
            emb_t = np.zeros((T, N_KEYS, model.n_emb_sym + model.n_emb_anti), dtype=np.float32)
            wt_arr = np.zeros((T, 1), dtype=np.float32)
            step_f = max(120, chunk_f - 2 * overlap_f)
            s_i = 0
            while s_i < T:
                e_i = min(T, s_i + chunk_f)
                oc = model.forward_features(xs[:, :, s_i:e_i, :], xa[:, :, s_i:e_i, :])
                L_c = e_i - s_i
                wc = np.ones((L_c, 1), dtype=np.float32)
                if s_i > 0:
                    r = min(overlap_f, L_c // 2)
                    wc[:r, 0] = np.linspace(0.05, 1.0, r, dtype=np.float32)
                if e_i < T:
                    r = min(overlap_f, L_c // 2)
                    wc[-r:, 0] = np.linspace(1.0, 0.05, r, dtype=np.float32)
                p_on[s_i:e_i] += wc * torch.sigmoid(oc["onset_logit"][0]).cpu().numpy()
                p_off[s_i:e_i] += wc * torch.sigmoid(oc["offset_logit"][0]).cpu().numpy()
                p_fr[s_i:e_i] += wc * torch.sigmoid(oc["frame_logit"][0]).cpu().numpy()
                p1_on[s_i:e_i] += wc * torch.sigmoid(oc["p1_onset_logit"][0]).cpu().numpy()
                p1_off[s_i:e_i] += wc * torch.sigmoid(oc["p1_offset_logit"][0]).cpu().numpy()
                p1_fr[s_i:e_i] += wc * torch.sigmoid(oc["p1_frame_logit"][0]).cpu().numpy()
                emb_t[s_i:e_i] += wc[:, :, None] * oc["track_emb"][0].cpu().numpy()
                wt_arr[s_i:e_i] += wc
                if e_i >= T:
                    break
                s_i += step_f
            p_on /= np.maximum(wt_arr, 1e-6); p_off /= np.maximum(wt_arr, 1e-6); p_fr /= np.maximum(wt_arr, 1e-6)
            p1_on /= np.maximum(wt_arr, 1e-6); p1_off /= np.maximum(wt_arr, 1e-6); p1_fr /= np.maximum(wt_arr, 1e-6)
            emb_t /= np.maximum(wt_arr[:, :, None], 1e-6)
            emb_t /= np.maximum(np.linalg.norm(emb_t, axis=-1, keepdims=True), 1e-6)
        s0_med = s0a[0, 1].cpu().numpy()
        s0_long = s0a[0, 2].cpu().numpy()

    dur_clip = float(w.shape[0]) / float(sr_use)
    ev_full_m = decode_v6_probs(p_on, p_off, p_fr, emb_t, s0_med, s0_long, dur_clip, use_merge=True, use_v6_slow_body=True, return_both_clust=False)
    ev_dir_m, ev_dir_r = repool_and_cluster_direct_v74(ev_full_m, p_fr, emb_t, tau_frames=tau_frames, return_both_clust=True)
    ev_v31_base = decode_v6_probs(p_on, p_off, p_fr, emb_t, s0_med, s0_long, dur_clip, use_merge=True, use_v6_slow_body=False, return_both_clust=False)
    ev_v31_m = repool_and_cluster_direct_v74(ev_v31_base, p_fr, emb_t, tau_frames=tau_frames, use_merge=True, return_both_clust=False)
    ev_p1_base = decode_v6_probs(p1_on, p1_off, p1_fr, emb_t, s0_med, s0_long, dur_clip, use_merge=True, use_v6_slow_body=True, return_both_clust=False)
    ev_p1_m = repool_and_cluster_direct_v74(ev_p1_base, p1_fr, emb_t, tau_frames=tau_frames, use_merge=True, return_both_clust=False)
    return ev_dir_m, ev_dir_r, ev_full_m, ev_v31_m, ev_p1_m


def transcribe_waveform_v74(
    model: Any,
    wav_stereo: np.ndarray,
    device: torch.device,
    sr: Optional[int] = None,
    use_merge: bool = True,
    use_v6_slow_body: bool = True,
    tau_frames: Optional[float] = EMB_DECAY_TAU_FRAMES_V74,
    return_pass1_too: bool = False,
    chunk_s: float = 12.0,
) -> Any:
    """Convenience single-arm or Pass-1 wrapper matching `transcribe_waveform_v7`."""
    em, er, ef, ev31, ep1 = transcribe_v74_single_pass_all(
        model, wav_stereo, device=device, sr=sr,
        tau_frames=(EMB_DECAY_TAU_FRAMES_V74 if tau_frames is None else float(tau_frames)),
        chunk_s=chunk_s,
    )
    if tau_frames is None:
        base = ef
    elif not use_v6_slow_body:
        base = ev31
    else:
        base = em if use_merge else er
    if return_pass1_too:
        return em, er, ep1
    return base
