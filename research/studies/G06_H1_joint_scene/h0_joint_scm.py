#!/usr/bin/env python3
"""`H0-JointSCM` — Pure-Physics Joint Multi-Frame Stereo Non-Negative Harmonic Scene Solver.

Zero learned weights, zero benchmark audio, exact `c^0` scale invariance, exact `L <-> R` symmetry.
Solves ALL `88` MIDI keys simultaneously (`P_L(t, b) ~ W H_L(t) + B_L(t)`, `P_R(t, b) ~ W H_R(t) + B_R(t)`)
with `5` parametric harmonic atoms/key + group-pitch sparsity + temporal continuity so multi-fundamental
tertian chord stacking (`ST-9c`) is explained jointly rather than via single-parent pairwise vetoes.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from stereo_frontend import (
    BINS_PER_SEMITONE,
    HOP_S,
    MIDI_LO,
    N_KEYS,
    N_LOG_BINS,
    SR_DEFAULT,
    StereoSCMFrontend,
)


def build_parametric_harmonic_dictionary(
    n_bins: int = N_LOG_BINS,
    bins_per_st: int = BINS_PER_SEMITONE,
    midi_lo: int = MIDI_LO,
    sr: int = SR_DEFAULT,
) -> np.ndarray:
    """Build `(n_bins, 88 * 5)` non-negative parametric harmonic-comb basis (zero real audio)."""
    bin_midi = float(midi_lo) + (np.arange(n_bins, dtype=np.float64) - 1.0) / float(bins_per_st)
    f_nyq = 0.45 * float(sr)
    # 5 physical spectral profiles: (roll, inharm_b, odd_boost, even_boost)
    profiles = (
        (2.2, 0.0, 1.0, 1.0),     # dark
        (1.5, 0.0, 1.0, 1.0),     # warm
        (0.95, 0.0, 1.0, 1.0),    # bright
        (1.25, 0.0, 1.0, 0.20),   # odd-dominant / hollow
        (1.10, 2.5e-4, 1.0, 1.0), # stiff-string inharmonic
    )
    n_prof = len(profiles)
    W = np.zeros((n_bins, N_KEYS * n_prof), dtype=np.float32)
    sigma_st = 0.24  # ~24 cents narrow harmonic line width

    for ki in range(N_KEYS):
        k_midi = float(midi_lo + ki)
        f0 = 440.0 * (2.0 ** ((k_midi - 69.0) / 12.0))
        for pi, (roll, b_in, o_g, e_g) in enumerate(profiles):
            col = np.zeros(n_bins, dtype=np.float64)
            for h in range(1, 13):
                fh = f0 * float(h) * math.sqrt(1.0 + b_in * float(h * h))
                if fh >= f_nyq:
                    break
                m_h = 69.0 + 12.0 * math.log2(fh / 440.0)
                if m_h > bin_midi[-1] + 1.0:
                    break
                amp = (1.0 / (float(h) ** (2.0 * roll))) * (o_g if (h % 2 == 1) else e_g)
                col += amp * np.exp(-0.5 * ((bin_midi - m_h) / sigma_st) ** 2)
            s = float(np.sum(col))
            if s > 1e-12:
                W[:, ki * n_prof + pi] = (col / s).astype(np.float32)
    return W


class JointStereoSCMSolver:
    """Pure-physics joint multi-frame stereo NMF + per-band emergence onset/offset decoder."""

    def __init__(self, sr: int = SR_DEFAULT) -> None:
        self.sr = int(sr)
        self.fe = StereoSCMFrontend(sr=sr, hop_s=HOP_S)
        self.W = build_parametric_harmonic_dictionary(sr=sr)  # (336, 440)
        self.n_prof = 5
        # Key-center bin indices for `h = 1..4` per-band emergence checks
        self.key_h_bins = np.full((N_KEYS, 4), -1, dtype=np.int32)
        for ki in range(N_KEYS):
            for hi, h in enumerate((1, 2, 3, 4)):
                b = int(round((ki + 12.0 * math.log2(h)) * BINS_PER_SEMITONE)) + 1
                if 0 <= b < N_LOG_BINS:
                    self.key_h_bins[ki, hi] = b

    def transcribe(self, wav_stereo: np.ndarray) -> List[Dict[str, Any]]:
        """Transcribe stereo waveform `(N, 2)` -> `[{pitch_midi, onset_s, offset_s, track_id}, ...]`."""
        w = np.asarray(wav_stereo, dtype=np.float64)
        if w.ndim != 2 or w.shape[1] != 2 or w.shape[0] < 128:
            return []
        if float(np.max(np.abs(w))) <= 1e-10:
            return []

        x_sym, x_anti, s0_all = self.fe.extract(torch.from_numpy(w))
        # Exact `L` and `R` power reconstructed from `S0` and `u1 = (pL - pR)/S0` (degree-0 normalized!)
        # Blend long scale for bass (`b < 81`, MIDI < 48) and med scale for `b >= 81`
        s0_short = s0_all[0].numpy()  # (T, 336)
        s0_med = s0_all[1].numpy()
        s0_long = s0_all[2].numpy()
        u1_med = x_anti[2].numpy()    # scale 1 (med) u1
        u1_long = x_anti[4].numpy()   # scale 2 (long) u1
        coh_med = x_sym[9].numpy()    # scale 1 (med) phase coherence
        coh_long = x_sym[14].numpy()  # scale 2 (long) phase coherence

        T, F = s0_med.shape
        bass_cut = (48 - MIDI_LO) * BINS_PER_SEMITONE  # bin 81
        S0 = s0_med.copy()
        S0[:, :bass_cut] = s0_long[:, :bass_cut]
        u1 = u1_med.copy()
        u1[:, :bass_cut] = u1_long[:, :bass_cut]
        coh = coh_med.copy()
        coh[:, :bass_cut] = coh_long[:, :bass_cut]

        # Reconstruct exact per-channel power `(P_L, P_R)` (`L <-> R` swap swaps `P_L <-> P_R` exactly!)
        P_L = np.maximum(0.5 * S0 * (1.0 + u1), 0.0)
        P_R = np.maximum(0.5 * S0 * (1.0 - u1), 0.0)
        # Weight by tonal coherence mildly so broadband damper clacks lose to background atom
        tonal_w = 0.25 + 0.75 * np.clip(coh, 0.0, 1.0)
        V_L = (P_L * tonal_w).T.astype(np.float64)  # (F, T)
        V_R = (P_R * tonal_w).T.astype(np.float64)  # (F, T)

        W = self.W.astype(np.float64)  # (F, K*5)
        K_tot = W.shape[1]
        # Add 1 flat broadband noise/reverb background atom (`W_bg`)
        W_bg = np.full((F, 1), 1.0 / float(F), dtype=np.float64)
        W_full = np.hstack([W, W_bg])  # (F, K_tot + 1)
        W_t = W_full.T
        eps = 1e-12 * max(float(np.mean(V_L + V_R)), 1e-18)

        # Initialize `H_L, H_R` identically from symmetric `W^T V` (preserves exact L<->R swap symmetry!)
        H_L = np.maximum(W_t @ V_L, eps)
        H_R = np.maximum(W_t @ V_R, eps)
        # L1 sparsity on pitch atoms (not background atom) to prevent ghost harmonic splitting
        lam_sp = np.full((K_tot + 1, 1), 0.08, dtype=np.float64)
        lam_sp[-1, 0] = 0.0
        col_sum = np.sum(W_full, axis=0, keepdims=True).T + lam_sp  # (K_tot+1, 1)

        # 35 joint KL-MM multiplicative updates + light 3-frame temporal continuity coupling
        for it in range(35):
            # Stereo-coupled group-pitch sparsity after warmup (`it >= 10`)
            if it >= 10:
                H_tot_p = (H_L[:K_tot] + H_R[:K_tot]).reshape(N_KEYS, self.n_prof, T)
                key_e = np.sum(H_tot_p, axis=1)  # (88, T)
                # Gently discourage very faint residual ghosts relative to strongest active key
                fr_max = np.maximum(np.max(key_e, axis=0, keepdims=True), eps)
                pen_k = 0.04 + 0.22 * np.exp(-key_e / (0.04 * fr_max + eps))  # (88, T)
                pen_mat = np.repeat(pen_k, self.n_prof, axis=0)
                den_add = np.vstack([pen_mat, np.zeros((1, T), dtype=np.float64)])
            else:
                den_add = 0.0

            V_hat_L = W_full @ H_L + eps
            V_hat_R = W_full @ H_R + eps
            H_L *= (W_t @ (V_L / V_hat_L)) / (col_sum + den_add)
            H_R *= (W_t @ (V_R / V_hat_R)) / (col_sum + den_add)

            # Mild 3-frame temporal smoothing on intermediate iterations for slow-attack / sustain continuity
            if it in (12, 22) and T >= 3:
                for H_c in (H_L, H_R):
                    sm = 0.20 * H_c[:, :-2] + 0.60 * H_c[:, 1:-1] + 0.20 * H_c[:, 2:]
                    H_c[:, 1:-1] = sm

        # Collapse `5` spectral atoms per key -> per-key stereo activations `(88, T)`
        E_L = np.sum(H_L[:K_tot].reshape(N_KEYS, self.n_prof, T), axis=1)
        E_R = np.sum(H_R[:K_tot].reshape(N_KEYS, self.n_prof, T), axis=1)
        E_tot = E_L + E_R  # Exact `L <-> R` invariant!

        # Global clip peak reference (exact `c^0`!)
        e_peak = float(np.percentile(E_tot, 99.7))
        if e_peak <= 1e-12:
            return []
        act_thr = max(0.035 * e_peak, 1e-10)
        off_thr = 0.015 * e_peak

        # Per-frame total energy for reverb-tail global decay guard
        fr_tot = np.sum(E_tot, axis=0)
        fr_tot_max = max(float(np.max(fr_tot)), 1e-12)

        # Decode note events per key with onset/re-attack & offset detection
        events: List[Dict[str, Any]] = []
        ild_feats: List[float] = []
        for ki in range(N_KEYS):
            e = E_tot[ki]
            if float(np.max(e)) < act_thr:
                continue
            # Light 3-frame median/mean smoothing for envelope stability
            e_sm = np.convolve(e, np.array([0.2, 0.6, 0.2]), mode="same")
            in_note = False
            on_f = 0
            pk_in_note = 0.0
            last_min_in_note = 1e30
            for t in range(T):
                val = float(e_sm[t])
                # Skip ultra-quiet reverb tail windows (< -32 dB of clip peak)
                if not in_note:
                    # Require active above threshold AND rising (not monotonic decay tail!)
                    pre_val = float(np.mean(e_sm[max(0, t - 3) : t])) if t > 0 else 0.0
                    rising = (val > 1.35 * pre_val + 0.008 * e_peak)
                    if val >= act_thr and rising and fr_tot[t] >= 0.004 * fr_tot_max:
                        # Confirm H1 tonal coherence at onset (blocks broadband clacks!)
                        b1 = int(self.key_h_bins[ki, 0])
                        if b1 >= 0 and float(coh[t, b1]) < 0.28 and float(s0_short[t, b1]) < 0.02 * float(np.max(s0_short[t]) + 1e-12):
                            continue
                        in_note = True
                        on_f = t
                        pk_in_note = val
                        last_min_in_note = val
                else:
                    pk_in_note = max(pk_in_note, val)
                    last_min_in_note = min(last_min_in_note, val)
                    # Check re-attack (deep trough followed by sharp jump >= 2.2x)
                    re_atk = (
                        (t - on_f) >= 8
                        and last_min_in_note < 0.30 * pk_in_note
                        and val > 2.2 * last_min_in_note
                        and val >= act_thr
                    )
                    # Check note offset (dropped below relative decay floor or absolute floor)
                    note_end = (val < max(off_thr, 0.14 * pk_in_note)) or re_atk
                    if note_end:
                        off_f = t
                        if (off_f - on_f) >= 4:  # >= 40 ms
                            eL_s = float(np.sum(E_L[ki, on_f:off_f]))
                            eR_s = float(np.sum(E_R[ki, on_f:off_f]))
                            ild_n = (eL_s - eR_s) / max(eL_s + eR_s, 1e-12)
                            events.append({
                                "pitch_midi": int(MIDI_LO + ki),
                                "onset_s": round(float(on_f) * HOP_S, 4),
                                "offset_s": round(float(off_f) * HOP_S, 4),
                                "track_id": 1,
                            })
                            ild_feats.append(ild_n)
                        if re_atk:
                            in_note = True
                            on_f = t
                            pk_in_note = val
                            last_min_in_note = val
                        else:
                            in_note = False
            if in_note and (T - on_f) >= 4:
                eL_s = float(np.sum(E_L[ki, on_f:T]))
                eR_s = float(np.sum(E_R[ki, on_f:T]))
                ild_n = (eL_s - eR_s) / max(eL_s + eR_s, 1e-12)
                events.append({
                    "pitch_midi": int(MIDI_LO + ki),
                    "onset_s": round(float(on_f) * HOP_S, 4),
                    "offset_s": round(float(T) * HOP_S, 4),
                    "track_id": 1,
                })
                ild_feats.append(ild_n)

        # Simple L<->R invariant pan-only 1D cluster assignment for H0 baseline
        if len(events) >= 2 and float(np.std(ild_feats)) >= 0.18:
            # Split at largest ILD gap > 0.25 (up to 4 clusters)
            vals = np.array(ild_feats, dtype=np.float64)
            order = np.argsort(vals)
            sv = vals[order]
            cuts = [i + 1 for i in range(len(sv) - 1) if (sv[i + 1] - sv[i]) > 0.24]
            lbls = np.zeros(len(events), dtype=np.int32)
            cur = 1
            prev = 0
            for c in cuts[:3]:
                lbls[order[prev:c]] = cur
                cur += 1
                prev = c
            lbls[order[prev:]] = cur
            for ev, lb in zip(events, lbls):
                ev["track_id"] = int(lb)

        events.sort(key=lambda e: (e["onset_s"], e["pitch_midi"], e["offset_s"]))
        return events
