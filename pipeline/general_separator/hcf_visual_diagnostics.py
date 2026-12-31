#!/usr/bin/env python3
"""Full-Span Multi-Slot Visual Diagnostics for HCF-RoFormer (`hcf_visual_diagnostics.py`).

Generates 100% full-span (`0.0 s -> end`, embedded PNG `tEXt` metadata `is_full_song=true`)
multi-panel visual inspection PNGs for ANY separated stem set (checkpoint probes OR full-song
arbitrary-N `hcf_separate_song.py` runs):
  - Panel 1:       Original Mixture Log-Frequency STFT Spectrogram (30 Hz - 16 kHz)
  - Panels 2..K+1: Every Separated Slot Log-Frequency STFT Spectrogram (identical dB scale!)
  - Panel K+2:     Color-Coded Dominant-Slot Ownership Map (exposes register slicing & harmonic theft!)
  - Panel K+3:     25 ms Fast-RMS Energy & Cross-Slot Isolation Timeline (dB) + Bit-Exact Recon Null!
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
VISUAL_PYTHON = REPO_ROOT / "agent-sound-search" / ".venv" / "Scripts" / "python.exe"

SLOT_COLORS = [
    ("#38bdf8", (0.22, 0.74, 0.97)),  # cyan/blue
    ("#f59e0b", (0.96, 0.62, 0.04)),  # amber
    ("#ec4899", (0.93, 0.28, 0.60)),  # pink
    ("#10b981", (0.06, 0.73, 0.51)),  # emerald
    ("#a855f7", (0.66, 0.33, 0.97)),  # purple
    ("#ef4444", (0.94, 0.27, 0.27)),  # red
    ("#eab308", (0.92, 0.70, 0.03)),  # yellow
    ("#14b8a6", (0.08, 0.72, 0.65)),  # teal
    ("#f97316", (0.98, 0.45, 0.09)),  # orange
    ("#6366f1", (0.39, 0.40, 0.95)),  # indigo
    ("#84cc16", (0.52, 0.80, 0.09)),  # lime
    ("#94a3b8", (0.58, 0.64, 0.72)),  # slate (REST)
]


def _to_mono(wav: np.ndarray) -> np.ndarray:
    if wav.ndim == 2:
        return 0.5 * (wav[:, 0] + wav[:, 1]).astype(np.float32)
    return wav.astype(np.float32)


def _compute_log_spec(mono: np.ndarray, sr: int, n_fft: int = 2048, hop: int = 512, n_log_bins: int = 180) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute log-spaced (30 Hz..16 kHz) STFT magnitude spectrogram in dB across 100% of `mono`."""
    from scipy.signal import stft as sp_stft

    freqs, times, z = sp_stft(mono, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann", boundary="zeros")
    mag = np.abs(z).astype(np.float32)
    # Build smooth log-frequency interpolation grid (30 Hz -> min(16 kHz, 0.48*sr))
    f_hi = min(16000.0, 0.48 * sr)
    log_f = np.geomspace(30.0, f_hi, n_log_bins).astype(np.float64)
    idx_f = np.interp(log_f, freqs, np.arange(len(freqs)))
    i0 = np.clip(np.floor(idx_f).astype(np.int32), 0, len(freqs) - 1)
    i1 = np.clip(i0 + 1, 0, len(freqs) - 1)
    frac = (idx_f - i0).astype(np.float32)[:, None]
    log_mag = mag[i0] * (1.0 - frac) + mag[i1] * frac
    # Downsample time axis gently only if very long (> 1600 cols) using max-pool so transients never blur
    max_cols = 1600
    if log_mag.shape[1] > max_cols:
        stride = int(np.ceil(log_mag.shape[1] / max_cols))
        n_trim = (log_mag.shape[1] // stride) * stride
        log_mag = log_mag[:, :n_trim].reshape(n_log_bins, -1, stride).max(axis=2)
        times = times[:n_trim:stride]
    return log_mag, times, log_f


def _fast_rms_25ms_db(wav: np.ndarray, sr: int) -> Tuple[np.ndarray, np.ndarray]:
    """25 ms fast-RMS envelope in dB across 100% of `wav`."""
    hop = max(1, int(round(0.025 * sr)))
    n = len(wav) // hop
    if n < 1:
        return np.array([0.0]), np.array([-120.0])
    arr = wav[: n * hop]
    if arr.ndim == 2:
        blk = arr.reshape(n, hop, 2)
        rms = np.sqrt(np.mean(blk * blk, axis=(1, 2)) + 1e-12)
    else:
        blk = arr.reshape(n, hop)
        rms = np.sqrt(np.mean(blk * blk, axis=1) + 1e-12)
    t = (np.arange(n) + 0.5) * (hop / sr)
    return t, 20.0 * np.log10(np.maximum(rms, 1e-6))


def render_separation_visual(
    orig_wav: Path,
    slot_wavs: List[Tuple[str, Path]],
    out_png: Path,
    *,
    title: str = "HCF-RoFormer Full-Span Multi-Slot Visual Diagnostic",
    section_markers: Optional[List[Tuple[float, str]]] = None,
) -> Path:
    """Render 100% full-span multi-slot spectrogram + harmonic ownership + 25 ms RMS PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, PngImagePlugin

    orig, sr = sf.read(str(orig_wav), dtype="float32", always_2d=True)
    n_tot = len(orig)
    dur_s = n_tot / float(sr)

    loaded_slots: List[Tuple[str, np.ndarray]] = []
    for name, p in slot_wavs:
        w, sr_s = sf.read(str(p), dtype="float32", always_2d=True)
        if len(w) < n_tot:
            w = np.pad(w, ((0, n_tot - len(w)), (0, 0)), mode="constant")
        else:
            w = w[:n_tot]
        loaded_slots.append((name, w))

    # Bit-exact reconstruction null & energy shares
    recon = sum(w for _, w in loaded_slots) if loaded_slots else np.zeros_like(orig)
    recon_null_db = float(20.0 * np.log10(np.sqrt(np.mean((orig - recon) ** 2) + 1e-12)))
    orig_en = float(np.sum(orig ** 2) + 1e-12)

    orig_mag, times, log_f = _compute_log_spec(_to_mono(orig), sr)
    ref_peak = float(np.percentile(orig_mag, 99.8)) + 1e-7
    orig_db = np.clip(20.0 * np.log10(orig_mag / ref_peak + 1e-6), -75.0, 0.0)

    slot_mags: List[np.ndarray] = []
    slot_dbs: List[np.ndarray] = []
    slot_shares: List[float] = []
    for _, w in loaded_slots:
        sm, _, _ = _compute_log_spec(_to_mono(w), sr)
        min_t = min(sm.shape[1], orig_mag.shape[1])
        sm = sm[:, :min_t]
        slot_mags.append(sm)
        slot_dbs.append(np.clip(20.0 * np.log10(sm / ref_peak + 1e-6), -75.0, 0.0))
        slot_shares.append(100.0 * float(np.sum(w ** 2)) / orig_en)

    min_t_all = min([orig_mag.shape[1]] + [m.shape[1] for m in slot_mags])
    times = times[:min_t_all]
    orig_db = orig_db[:, :min_t_all]
    slot_dbs = [d[:, :min_t_all] for d in slot_dbs]
    slot_mags = [m[:, :min_t_all] for m in slot_mags]

    # Build Color-Coded Dominant-Slot Ownership RGB image (hue = dominant slot, brightness = orig dB energy!)
    stack_p = np.stack([m ** 2 for m in slot_mags], axis=0)  # (K, F, T)
    tot_p = np.sum(stack_p, axis=0, keepdims=True) + 1e-12
    weights = stack_p / tot_p  # (K, F, T)
    rgb = np.zeros((len(log_f), min_t_all, 3), dtype=np.float32)
    for ki, (sname, _) in enumerate(loaded_slots):
        col_rgb = SLOT_COLORS[-1][1] if "rest" in sname.lower() else SLOT_COLORS[ki % (len(SLOT_COLORS) - 1)][1]
        for ci in range(3):
            rgb[:, :, ci] += weights[ki] * col_rgb[ci]
    bright = np.clip((orig_db + 68.0) / 60.0, 0.0, 1.0)
    rgb = np.clip(rgb * bright[:, :, None], 0.0, 1.0)

    n_slots = len(loaded_slots)
    n_panels = 1 + n_slots + 2  # Orig + K slots + Ownership Map + 25ms RMS Timeline
    fig_h = max(10.0, 1.85 * n_panels + 1.4)
    fig, axes = plt.subplots(n_panels, 1, figsize=(16, fig_h), sharex=True, gridspec_kw={"height_ratios": [1.0] * (n_panels - 1) + [1.25]})
    fig.patch.set_facecolor("#0f172a")

    y_ticks_hz = [50, 100, 250, 500, 1000, 2000, 4000, 8000, 16000]
    y_ticks_pos = [float(np.interp(f, log_f, np.arange(len(log_f)))) for f in y_ticks_hz if f <= log_f[-1]]
    y_ticks_lbl = [f"{f}Hz" if f < 1000 else f"{f//1000}k" for f in y_ticks_hz if f <= log_f[-1]]

    def _style_spec_ax(ax, lbl: str, title_col: str = "#f8fafc"):
        ax.set_facecolor("#020617")
        ax.set_yticks(y_ticks_pos)
        ax.set_yticklabels(y_ticks_lbl, color="#94a3b8", fontsize=8)
        ax.set_title(lbl, loc="left", color=title_col, fontsize=10, fontweight="bold", pad=3)
        ax.tick_params(axis="x", colors="#94a3b8", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        if section_markers:
            for ts, slbl in section_markers:
                if 0.0 < ts < dur_s:
                    ax.axvline(ts, color="#e2e8f0", linestyle="--", linewidth=0.7, alpha=0.45)

    extent = [0.0, dur_s, 0.0, float(len(log_f) - 1)]
    # Panel 1: Original Mixture
    axes[0].imshow(orig_db, aspect="auto", origin="lower", extent=extent, cmap="magma", vmin=-72.0, vmax=0.0, interpolation="nearest")
    orig_rms_db = float(20.0 * np.log10(np.sqrt(np.mean(orig ** 2) + 1e-12)))
    _style_spec_ax(axes[0], f"ORIGINAL MIXTURE ({orig_wav.name}) | Full Span 0.0s -> {dur_s:.1f}s | RMS {orig_rms_db:.1f} dB | Recon Null {recon_null_db:.1f} dB", "#f8fafc")
    if section_markers:
        for ts, slbl in section_markers:
            axes[0].text(ts + 0.3, len(log_f) - 14, slbl, color="#fde68a", fontsize=8, fontweight="bold", va="top")

    # Panels 2..K+1: Separated Slots
    for ki, (sname, w) in enumerate(loaded_slots):
        ax = axes[1 + ki]
        hex_c = SLOT_COLORS[-1][0] if "rest" in sname.lower() else SLOT_COLORS[ki % (len(SLOT_COLORS) - 1)][0]
        s_rms = float(20.0 * np.log10(np.sqrt(np.mean(w ** 2) + 1e-12)))
        ax.imshow(slot_dbs[ki], aspect="auto", origin="lower", extent=extent, cmap="magma", vmin=-72.0, vmax=0.0, interpolation="nearest")
        _style_spec_ax(ax, f"SLOT {ki+1}: {sname.upper()} | Share {slot_shares[ki]:.1f}% | RMS {s_rms:.1f} dB", hex_c)

    # Panel K+2: Dominant-Slot Harmonic Ownership Map
    ax_own = axes[1 + n_slots]
    ax_own.imshow(rgb, aspect="auto", origin="lower", extent=extent, interpolation="nearest")
    legend_txt = "   ".join([f"[{sname.upper()} {slot_shares[i]:.0f}%]" for i, (sname, _) in enumerate(loaded_slots)])
    _style_spec_ax(ax_own, f"HARMONIC SLOT-OWNERSHIP MAP (Color = Dominant Slot, Brightness = Mix Energy)  {legend_txt}", "#e2e8f0")

    # Panel K+3: 25 ms Fast-RMS Energy Timeline
    ax_env = axes[2 + n_slots]
    ax_env.set_facecolor("#020617")
    t_orig, e_orig = _fast_rms_25ms_db(orig, sr)
    ax_env.plot(t_orig, e_orig, color="#cbd5e1", linewidth=1.1, alpha=0.55, label="Original Mix")
    for ki, (sname, w) in enumerate(loaded_slots):
        hex_c = SLOT_COLORS[-1][0] if "rest" in sname.lower() else SLOT_COLORS[ki % (len(SLOT_COLORS) - 1)][0]
        t_s, e_s = _fast_rms_25ms_db(w, sr)
        ax_env.plot(t_s, e_s, color=hex_c, linewidth=1.35, alpha=0.92, label=f"{sname} ({slot_shares[ki]:.1f}%)")
    ax_env.set_ylim(-85.0, -5.0)
    ax_env.set_xlim(0.0, dur_s)
    ax_env.set_ylabel("25 ms RMS (dB)", color="#94a3b8", fontsize=9)
    ax_env.set_xlabel(f"Full-Song Time (seconds: 0.0 s -> {dur_s:.1f} s — 100.0% zero-gap coverage)", color="#e2e8f0", fontsize=10, fontweight="bold")
    ax_env.set_title("25 ms FAST-RMS ISOLATION & SILENCE-GATE TIMELINE (Clean slots plunge below -60 dB when absent)", loc="left", color="#38bdf8", fontsize=10, fontweight="bold", pad=3)
    ax_env.grid(True, color="#1e293b", linewidth=0.6)
    ax_env.tick_params(colors="#94a3b8", labelsize=8)
    ax_env.legend(loc="lower right", ncol=min(6, n_slots + 1), fontsize=8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")
    if section_markers:
        for ts, _ in section_markers:
            if 0.0 < ts < dur_s:
                ax_env.axvline(ts, color="#e2e8f0", linestyle="--", linewidth=0.7, alpha=0.45)

    fig.suptitle(title, color="#f8fafc", fontsize=13, fontweight="bold", y=0.996)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.985])

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Embed standard full-song PNG tEXt metadata (Rule #0 compliance)
    img = Image.open(str(out_png))
    meta = PngImagePlugin.PngInfo()
    meta.add_text("is_full_song", "true")
    meta.add_text("start_s", "0.0")
    meta.add_text("end_s", f"{dur_s:.3f}")
    meta.add_text("duration_s", f"{dur_s:.3f}")
    meta.add_text("recon_null_db", f"{recon_null_db:.2f}")
    meta.add_text("slots", json.dumps([n for n, _ in loaded_slots]))
    img.save(str(out_png), pnginfo=meta)
    return out_png


def render_shtuka_xray_visual(
    orig_wav: Path,
    slot_wavs: List[Tuple[str, Path]],
    out_png: Path,
    *,
    title: str = "Shtuka X-Ray: Reassigned Harmonic-Line RGB + Spatial Covariance + Cortical Modulation",
    section_markers: Optional[List[Tuple[float, str]]] = None,
    n_fft: int = 2048,
    hop: int = 512,
    n_log_bins: int = 360,
) -> Path:
    """Render 100% full-span 4-panel Shtuka X-Ray PNG exposing all 3 rotated physics axes + slot harmonic lines!

    Panels (100% contiguous 0.0 s -> end, embedded PNG `is_full_song=true` metadata):
      1. Fiery Reassigned Harmonic-Line Spectrogram of Original Mixture (Auger-Flandrin `f_inst, t_inst`)
      2. RGB Slot-Colored Reassigned Harmonic-Line Map (every razor-sharp partial colored by owning slot!)
      3. Polar Stereo Spatial-Covariance Map (Pan Azimuth hue + Local Interaural Coherence `rho` contrast)
      4. Cortical Temporal-Modulation Contrast (Sustained `<1 Hz` Cyan vs. Fast Staccato/Arp `>3 Hz` Magenta)
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, PngImagePlugin
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import stft as sp_stft

    orig, sr = sf.read(str(orig_wav), dtype="float32", always_2d=True)
    n_tot = len(orig)
    dur_s = n_tot / float(sr)

    loaded_slots: List[Tuple[str, np.ndarray]] = []
    for name, p in slot_wavs:
        w, _ = sf.read(str(p), dtype="float32", always_2d=True)
        if len(w) < n_tot:
            w = np.pad(w, ((0, n_tot - len(w)), (0, 0)), mode="constant")
        else:
            w = w[:n_tot]
        loaded_slots.append((name, w))

    # 1. Exact Auger-Flandrin Reassignment STFTs via unscaled framed rfft (avoids scipy `1/win.sum()` div-by-zero on antisymmetric windows!)
    def _raw_stft(sig: np.ndarray, win: np.ndarray) -> np.ndarray:
        pad = n_fft // 2
        x_p = np.pad(sig.astype(np.float32), (pad, pad), mode="constant")
        n_fr = 1 + max(0, (len(x_p) - n_fft) // hop)
        # Strided frames (n_fr, n_fft)
        s0 = x_p.strides[0]
        frames = np.lib.stride_tricks.as_strided(x_p, shape=(n_fr, n_fft), strides=(hop * s0, s0))
        return np.fft.rfft(frames * win[None, :], axis=1).T.astype(np.complex64)  # (n_bins, n_fr)

    mono = _to_mono(orig)
    n_idx = np.arange(n_fft, dtype=np.float64)
    w_h = (0.5 * (1.0 - np.cos(2.0 * np.pi * n_idx / n_fft))).astype(np.float32)
    w_dh = (0.5 * np.sin(2.0 * np.pi * n_idx / n_fft)).astype(np.float32)
    w_th = (((n_idx - 0.5 * n_fft) / float(hop)) * w_h).astype(np.float32)

    z_h = _raw_stft(mono, w_h)
    z_dh = _raw_stft(mono, w_dh)
    z_th = _raw_stft(mono, w_th)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))

    mag2 = (z_h.real ** 2 + z_h.imag ** 2).astype(np.float32)
    safe_mag2 = np.maximum(mag2, 1e-14)
    # Exact bin-offset delta_k = -Im(S_dh / S_h) and hop-offset delta_t = Re(S_th / S_h)
    im_dh_div = (z_dh.imag * z_h.real - z_dh.real * z_h.imag) / safe_mag2
    re_th_div = (z_th.real * z_h.real + z_th.imag * z_h.imag) / safe_mag2
    dk = np.nan_to_num(np.clip(-im_dh_div, -2.5, 2.5), nan=0.0)
    dt = np.nan_to_num(np.clip(re_th_div, -2.0, 2.0), nan=0.0)

    n_bins, n_frames = z_h.shape
    f_lo, f_hi = 32.0, min(14000.0, 0.46 * sr)
    log_min, log_max = np.log(f_lo), np.log(f_hi)
    n_cols = min(2000, n_frames)

    # Reassigned bin & frame coordinates
    k_grid = np.arange(n_bins, dtype=np.float32)[:, None] + dk
    f_inst = k_grid * (sr / float(n_fft))
    t_grid = np.arange(n_frames, dtype=np.float32)[None, :] + dt

    valid = (f_inst >= f_lo) & (f_inst <= f_hi) & (mag2 > float(np.percentile(mag2, 50)) * 0.25)
    y_idx = np.clip(((np.log(np.maximum(f_inst, 1.0)) - log_min) / (log_max - log_min) * (n_log_bins - 1)).astype(np.int32), 0, n_log_bins - 1)
    x_idx = np.clip((t_grid / max(1.0, float(n_frames - 1)) * (n_cols - 1)).astype(np.int32), 0, n_cols - 1)

    # Compute slot complex STFT power weights at original (f, t) before scattering to reassigned lines!
    orig_en = float(np.sum(orig ** 2) + 1e-12)
    slot_pows = []
    slot_shares = []
    slot_cols_rgb = []
    for ki, (sname, w) in enumerate(loaded_slots):
        zs = _raw_stft(_to_mono(w), w_h)
        t_m = min(zs.shape[1], n_frames)
        sp2 = np.zeros((n_bins, n_frames), dtype=np.float32)
        sp2[:, :t_m] = (zs.real[:, :t_m] ** 2 + zs.imag[:, :t_m] ** 2)
        slot_pows.append(sp2)
        slot_shares.append(100.0 * float(np.sum(w ** 2)) / orig_en)
        col_rgb = SLOT_COLORS[-1][1] if "rest" in sname.lower() else SLOT_COLORS[ki % (len(SLOT_COLORS) - 1)][1]
        slot_cols_rgb.append(col_rgb)

    if slot_pows:
        stack_sp = np.stack(slot_pows, axis=0)  # (K, F, Tf)
        sum_sp = np.sum(stack_sp, axis=0, keepdims=True) + 1e-12
        w_slot = stack_sp / sum_sp
        pix_rgb = np.zeros((n_bins, n_frames, 3), dtype=np.float32)
        for ki, crgb in enumerate(slot_cols_rgb):
            for ci in range(3):
                pix_rgb[:, :, ci] += w_slot[ki] * crgb[ci]
    else:
        pix_rgb = np.ones((n_bins, n_frames, 3), dtype=np.float32)

    # Scatter-accumulate onto high-res (n_log_bins, n_cols) reassigned harmonic-line canvas!
    vy = y_idx[valid]
    vx = x_idx[valid]
    ve = mag2[valid]
    reass_e = np.zeros((n_log_bins, n_cols), dtype=np.float32)
    np.add.at(reass_e, (vy, vx), ve)

    reass_rgb = np.zeros((n_log_bins, n_cols, 3), dtype=np.float32)
    for ci in range(3):
        v_c = ve * pix_rgb[:, :, ci][valid]
        np.add.at(reass_rgb[:, :, ci], (vy, vx), v_c)

    # Normalize reassigned energy to sharp dB scale
    e_pk = float(np.percentile(reass_e[reass_e > 0], 99.6)) if np.any(reass_e > 0) else 1e-6
    reass_db = np.clip(10.0 * np.log10(reass_e / max(e_pk, 1e-12) + 1e-7), -62.0, 0.0)
    bright_line = np.clip((reass_db + 58.0) / 52.0, 0.0, 1.0) ** 0.85
    # Pure slot hue on every glowing reassigned line!
    norm_rgb = reass_rgb / np.maximum(reass_e[:, :, None], 1e-14)
    # Boost saturation slightly so competing colors pop cleanly against pure black
    max_ch = np.max(norm_rgb, axis=-1, keepdims=True) + 1e-6
    norm_rgb = np.clip(norm_rgb / max_ch, 0.0, 1.0)
    reass_slot_rgb = np.clip(norm_rgb * bright_line[:, :, None], 0.0, 1.0)

    # 2. Panel 3: Polar Stereo Spatial-Covariance Map (Pan Azimuth hue + Local 58ms Interaural Coherence rho!)
    z_l = _raw_stft(orig[:, 0], w_h)
    z_r = _raw_stft(orig[:, 1], w_h)
    pl = (z_l.real ** 2 + z_l.imag ** 2).astype(np.float32)
    pr = (z_r.real ** 2 + z_r.imag ** 2).astype(np.float32)
    c_re = (z_l.real * z_r.real + z_l.imag * z_r.imag).astype(np.float32)
    c_im = (z_l.imag * z_r.real - z_l.real * z_r.imag).astype(np.float32)
    e_pl = uniform_filter1d(pl, size=5, axis=1)
    e_pr = uniform_filter1d(pr, size=5, axis=1)
    e_cre = uniform_filter1d(c_re, size=5, axis=1)
    e_cim = uniform_filter1d(c_im, size=5, axis=1)
    ic_rho = np.clip(np.sqrt(e_cre ** 2 + e_cim ** 2 + 1e-12) / np.sqrt(e_pl * e_pr + 1e-12), 0.0, 1.0)
    pan_lr = (np.sqrt(e_pr + 1e-12) - np.sqrt(e_pl + 1e-12)) / (np.sqrt(e_pr + 1e-12) + np.sqrt(e_pl + 1e-12) + 1e-6)  # [-1, +1]

    # Map linear bins -> log_f grid for Panels 3 & 4
    log_f_grid = np.geomspace(f_lo, f_hi, n_log_bins).astype(np.float64)
    idx_f = np.interp(log_f_grid, freqs, np.arange(len(freqs)))
    i0 = np.clip(np.floor(idx_f).astype(np.int32), 0, len(freqs) - 1)
    i1 = np.clip(i0 + 1, 0, len(freqs) - 1)
    frac = (idx_f - i0).astype(np.float32)[:, None]

    def _to_log_cols(arr_ft: np.ndarray) -> np.ndarray:
        lg = arr_ft[i0] * (1.0 - frac) + arr_ft[i1] * frac
        if lg.shape[1] > n_cols:
            stride = int(np.ceil(lg.shape[1] / n_cols))
            nt = (lg.shape[1] // stride) * stride
            lg = lg[:, :nt].reshape(n_log_bins, -1, stride).mean(axis=2)
        return lg

    # Use true stereo total energy sqrt((|L|^2 + |R|^2)/2) so wide/out-of-phase side content stays visible!
    stereo_mag = np.sqrt(0.5 * (pl + pr) + 1e-12)
    mag_log = _to_log_cols(stereo_mag)
    rho_log = _to_log_cols(ic_rho)
    pan_log = _to_log_cols(pan_lr)
    m_pk = float(np.percentile(mag_log, 99.7)) + 1e-7
    m_db = np.clip(20.0 * np.log10(mag_log / m_pk + 1e-6), -68.0, 0.0)
    m_br = np.clip((m_db + 62.0) / 56.0, 0.0, 1.0)

    # Spatial RGB: High-coherence Center = Warm Gold, Left = Cyan, Right = Magenta, Low-coherence Wide Pad = Deep Indigo/Teal!
    pan_l = np.clip(-pan_log * 2.5, 0.0, 1.0)
    pan_r = np.clip(pan_log * 2.5, 0.0, 1.0)
    wide = np.clip(1.0 - rho_log, 0.0, 1.0)
    spat_rgb = np.zeros((n_log_bins, mag_log.shape[1], 3), dtype=np.float32)
    spat_rgb[:, :, 0] = np.clip(0.95 * rho_log * (1.0 - 0.6 * pan_l) + 0.85 * pan_r + 0.15 * wide, 0.0, 1.0) * m_br
    spat_rgb[:, :, 1] = np.clip(0.80 * rho_log * (1.0 - 0.5 * pan_r) + 0.55 * wide, 0.0, 1.0) * m_br
    spat_rgb[:, :, 2] = np.clip(0.25 * rho_log + 0.90 * pan_l + 0.85 * wide + 0.70 * pan_r, 0.0, 1.0) * m_br

    # 3. Panel 4: Cortical Temporal-Modulation Contrast (Slow <1 Hz Sustained = Cyan vs Fast >3 Hz Staccato/Arp = Magenta!)
    log_mag_lin = np.log1p(8.0 * np.sqrt(mag2 + 1e-12)).astype(np.float32)
    slow_lin = uniform_filter1d(log_mag_lin, size=35, axis=1)  # ~406 ms sustained bed
    fast_pos = np.maximum(0.0, log_mag_lin - slow_lin)         # staccato / pluck / arp attacks!
    slow_log = _to_log_cols(slow_lin)
    fast_log = _to_log_cols(fast_pos)
    s_n = np.clip(slow_log / max(float(np.percentile(slow_log, 99.5)), 1e-4), 0.0, 1.0)
    f_n = np.clip(fast_log / max(float(np.percentile(fast_log, 99.5)), 1e-4), 0.0, 1.0)
    mod_rgb = np.zeros((n_log_bins, mag_log.shape[1], 3), dtype=np.float32)
    mod_rgb[:, :, 0] = np.clip(1.05 * f_n, 0.0, 1.0)                       # Red/Magenta = Fast Staccato Arp/Pluck
    mod_rgb[:, :, 1] = np.clip(0.85 * s_n + 0.25 * f_n, 0.0, 1.0)          # Cyan = Sustained Pad Bed
    mod_rgb[:, :, 2] = np.clip(0.95 * s_n + 0.75 * f_n, 0.0, 1.0)

    # 4. Render crisp 4-panel figure
    fig, axes = plt.subplots(4, 1, figsize=(16, 13.5), sharex=True)
    fig.patch.set_facecolor("#050814")
    y_ticks_hz = [50, 100, 200, 400, 800, 1600, 3200, 6400, 12800]
    y_ticks_pos = [float((np.log(f) - log_min) / (log_max - log_min) * (n_log_bins - 1)) for f in y_ticks_hz if f_lo <= f <= f_hi]
    y_ticks_lbl = [f"{f}Hz" if f < 1000 else f"{f/1000:.1f}k" for f in y_ticks_hz if f_lo <= f <= f_hi]
    extent = [0.0, dur_s, 0.0, float(n_log_bins - 1)]

    def _style(ax, ttl: str, col: str):
        ax.set_facecolor("#000000")
        ax.set_yticks(y_ticks_pos)
        ax.set_yticklabels(y_ticks_lbl, color="#94a3b8", fontsize=8)
        ax.set_title(ttl, loc="left", color=col, fontsize=10, fontweight="bold", pad=4)
        ax.tick_params(axis="x", colors="#94a3b8", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        if section_markers:
            for ts, slbl in section_markers:
                if 0.0 < ts < dur_s:
                    ax.axvline(ts, color="#e2e8f0", linestyle="--", linewidth=0.7, alpha=0.45)

    axes[0].imshow(reass_db, aspect="auto", origin="lower", extent=extent, cmap="inferno", vmin=-58.0, vmax=-2.0, interpolation="nearest")
    _style(axes[0], f"1. REASSIGNED HARMONIC-LINE SPECTROGRAM (Exact Auger-Flandrin f_inst, t_inst | Full Span 0.0s -> {dur_s:.1f}s)", "#fb923c")
    if section_markers:
        for ts, slbl in section_markers:
            axes[0].text(ts + 0.3, n_log_bins - 18, slbl, color="#fde68a", fontsize=8, fontweight="bold", va="top")

    axes[1].imshow(reass_slot_rgb, aspect="auto", origin="lower", extent=extent, interpolation="nearest")
    leg = "  ".join([f"[{n.upper()} {slot_shares[i]:.0f}%]" for i, (n, _) in enumerate(loaded_slots)])
    _style(axes[1], f"2. DOMINANT ESTIMATED SLOT OWNERSHIP ON HARMONIC LINES (Hue = Assigned Slot)  {leg}", "#38bdf8")

    axes[2].imshow(spat_rgb, aspect="auto", origin="lower", extent=extent, interpolation="nearest")
    _style(axes[2], "3. POLAR STEREO SPATIAL COVARIANCE (True Stereo Energy | Gold = Tight Center | Cyan/Magenta = Panned L/R | Teal = Wide)", "#facc15")

    axes[3].imshow(mod_rgb, aspect="auto", origin="lower", extent=extent, interpolation="nearest")
    _style(axes[3], "4. FAST-VS-SLOW LOG-ENVELOPE CONTRAST (406 ms Smoothed Bed = Cyan | Positive Attack Residual = Magenta)", "#ec4899")
    axes[3].set_xlabel(f"Full-Song Time (seconds: 0.0 s -> {dur_s:.1f} s — 100.0% zero-gap coverage)", color="#e2e8f0", fontsize=10, fontweight="bold")

    fig.suptitle(title, color="#f8fafc", fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.985])

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=135, facecolor=fig.get_facecolor())
    plt.close(fig)

    img = Image.open(str(out_png))
    meta = PngImagePlugin.PngInfo()
    meta.add_text("is_full_song", "true")
    meta.add_text("visual_type", "shtuka_reassigned_xray")
    meta.add_text("start_s", "0.0")
    meta.add_text("end_s", f"{dur_s:.3f}")
    meta.add_text("duration_s", f"{dur_s:.3f}")
    meta.add_text("slots", json.dumps([n for n, _ in loaded_slots]))
    img.save(str(out_png), pnginfo=meta)
    return out_png


def render_topdown_depth_map(
    orig_wav: Path,
    out_png: Path,
    *,
    title: str = "90°-Rotated Top-Down Multi-Depth Acoustic Map (Freq × Rhythm × Timbre × Space)",
    slot_wavs: Optional[List[Tuple[str, Path]]] = None,
) -> Path:
    """Render 100% full-song 90°-Rotated Top-Down Multi-Depth Map across 4 orthogonal depth planes:

      1. Top-Down Rhythm-Rate Depth Map (Freq 30Hz..16kHz × Modulation Rate 0.25..24 Hz, exact 2D-STFT)
      2. Top-Down Stereo Soundstage Bird's-Eye Map (Azimuth L<->R × Room/Chorus Depth 1 - IC, RGB by register)
      3. Top-Down Timbre / Harmonicity Depth Map (Freq 30Hz..16kHz × Tonal Coherence / Inharmonicity)
      4. Top-Down 3D Cross-Section (Rhythm-Rate Sustained<->Staccato × Stereo Depth Dry<->Wide, RGB by register)

    Exposes overlapping layers that collide on a flat 2D (Time × Freq) spectrogram (e.g. identical-synth
    Sustained Pad + 16th-Note Arp, or synchronous Mid Analog Pluck + High Metallic Chime) as disjoint
    islands in depth space across 100.0% of the song (`is_full_song=true`).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, PngImagePlugin
    from scipy.ndimage import gaussian_filter, uniform_filter1d
    from scipy.signal import stft as sp_stft

    orig, sr = sf.read(str(orig_wav), dtype="float32", always_2d=True)
    if orig.shape[1] == 1:
        orig = np.concatenate([orig, orig], axis=1)
    n_tot = len(orig)
    dur_s = n_tot / float(sr)

    n_fft = 2048
    hop = 512
    fs_fr = sr / float(hop)  # ~86.13 Hz STFT frame rate
    freqs, times, zL = sp_stft(orig[:, 0], fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann", boundary="zeros")
    _, _, zR = sp_stft(orig[:, 1], fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann", boundary="zeros")
    zM = 0.5 * (zL + zR)

    magL = np.abs(zL).astype(np.float32)
    magR = np.abs(zR).astype(np.float32)
    mag2 = (0.5 * (magL * magL + magR * magR)).astype(np.float32)
    mag = np.sqrt(mag2 + 1e-12).astype(np.float32)
    n_f, n_t = mag.shape

    # Active mask across 100% of the song (ignore dead silent frames so empty space doesn't dilute depth density)
    frame_pow = mag2.sum(axis=0)
    f_pk = float(np.percentile(frame_pow, 98)) + 1e-12
    active_fr = frame_pow >= (f_pk * 1e-4)
    if int(np.sum(active_fr)) < 16:
        active_fr = np.ones(n_t, dtype=bool)

    # Log-frequency grid (30 Hz -> 16 kHz)
    f_lo, f_hi = 30.0, min(16000.0, 0.48 * sr)
    n_log_f = 180
    log_f = np.geomspace(f_lo, f_hi, n_log_f).astype(np.float64)
    idx_f = np.interp(log_f, freqs, np.arange(n_f))
    i0 = np.clip(np.floor(idx_f).astype(np.int32), 0, n_f - 1)
    i1 = np.clip(i0 + 1, 0, n_f - 1)
    ffrac = (idx_f - i0).astype(np.float32)[:, None]

    # ------------------------------------------------------------------
    # PANEL 1: TOP-DOWN RHYTHM-RATE DEPTH MAP (Freq × Modulation Rate ω_t)
    # Exact sliding 4.0s (344-frame) Hann-windowed Modulation Spectrum on EVERY STFT bin!
    # ------------------------------------------------------------------
    log_env = np.log1p(12.0 * mag).astype(np.float32)
    win_m = min(344, max(64, n_t))
    hop_m = max(32, win_m // 2)
    hann_m = np.hanning(win_m).astype(np.float32)[None, :]
    n_mod_bins = win_m // 2 + 1
    mod_freqs = np.fft.rfftfreq(win_m, d=1.0 / fs_fr)
    mod_acc = np.zeros((n_f, n_mod_bins), dtype=np.float64)
    mod_wsum = 0.0
    starts_m = list(range(0, max(1, n_t - win_m + 1), hop_m))
    if not starts_m or starts_m[-1] + win_m < n_t:
        starts_m.append(max(0, n_t - win_m))
    for st in starts_m:
        seg = log_env[:, st : st + win_m]
        if seg.shape[1] < win_m:
            seg = np.pad(seg, ((0, 0), (0, win_m - seg.shape[1])), mode="constant")
        seg_e = float(np.mean(frame_pow[st : min(n_t, st + win_m)]))
        if seg_e < f_pk * 1e-4:
            continue
        # Keep DC (sustained pad wall!) + AC modulation (arps/plucks/tremolo!)
        spec_m = np.abs(np.fft.rfft(seg * hann_m, axis=1)) ** 2
        mod_acc += spec_m * (seg_e / f_pk)
        mod_wsum += seg_e / f_pk
    if mod_wsum > 0:
        mod_acc /= mod_wsum

    # Map to log-Freq (180) × log-ModRate (0.20 Hz -> 24 Hz, 180 cols)
    # Put DC + ultra-slow (<= 0.35 Hz) cleanly at left edge so sustained pads shine brightly at 0.25 Hz!
    mod_acc_vis = mod_acc.copy()
    mod_acc_vis[:, 1] = np.maximum(mod_acc_vis[:, 1], 0.55 * mod_acc_vis[:, 0])
    m_lo, m_hi = max(0.25, float(mod_freqs[1])), min(24.0, float(mod_freqs[-1]))
    n_log_m = 180
    log_m = np.geomspace(m_lo, m_hi, n_log_m).astype(np.float64)
    idx_m = np.interp(log_m, mod_freqs, np.arange(n_mod_bins))
    m0 = np.clip(np.floor(idx_m).astype(np.int32), 0, n_mod_bins - 1)
    m1 = np.clip(m0 + 1, 0, n_mod_bins - 1)
    mfrac = (idx_m - m0).astype(np.float32)[None, :]
    mod_lin_f = (mod_acc_vis[:, m0] * (1.0 - mfrac) + mod_acc_vis[:, m1] * mfrac).astype(np.float32)
    mod_grid = (mod_lin_f[i0] * (1.0 - ffrac) + mod_lin_f[i1] * ffrac).astype(np.float32)
    mpk = float(np.percentile(mod_grid, 99.6)) + 1e-12
    mod_db = np.clip(10.0 * np.log10(mod_grid / mpk + 1e-6), -45.0, 0.0)

    # ------------------------------------------------------------------
    # STEREO SPATIAL COVARIANCE (Azimuth θ & Front-to-Back Room Depth z = 1 - IC)
    # ------------------------------------------------------------------
    pan = ((magR - magL) / (magR + magL + 1e-6)).astype(np.float32)  # [-1 Left, +1 Right]
    cross = zL * np.conj(zR)
    e_re = uniform_filter1d(cross.real.astype(np.float32), size=7, axis=1)
    e_im = uniform_filter1d(cross.imag.astype(np.float32), size=7, axis=1)
    e_pl = uniform_filter1d((magL * magL).astype(np.float32), size=7, axis=1)
    e_pr = uniform_filter1d((magR * magR).astype(np.float32), size=7, axis=1)
    ic_rho = np.clip(np.sqrt(e_re * e_re + e_im * e_im + 1e-12) / np.sqrt(e_pl * e_pr + 1e-12), 0.0, 1.0)
    depth_z = (1.0 - ic_rho).astype(np.float32)  # 0.0 = Tight Dry Center/Front, 1.0 = Wide Ambient/Back!

    # Register weights per frequency bin (Low < 420Hz = Cyan, Mid 420..2400Hz = Gold, High > 2400Hz = Magenta!)
    f_col = freqs[:, None].astype(np.float32)
    w_lo = np.clip(1.0 - (np.log2(np.maximum(f_col, 20.0)) - np.log2(260.0)) / 1.1, 0.0, 1.0)
    w_hi = np.clip((np.log2(np.maximum(f_col, 20.0)) - np.log2(1800.0)) / 1.0, 0.0, 1.0)
    w_mid = np.clip(1.0 - w_lo - w_hi, 0.0, 1.0)

    # Energy weight (compressed perceptual power so quiet high chimes stay crystal-visible alongside loud pads!)
    # Mild +3 dB/octave A-like perceptual tilt for visibility of high chimes without distorting physics!
    percep_tilt = np.sqrt(np.clip(freqs / 500.0, 0.35, 6.0)).astype(np.float32)[:, None]
    w_en = (np.power(mag, 1.35) * percep_tilt)[:, active_fr]

    # ------------------------------------------------------------------
    # PANEL 2: TOP-DOWN STEREO SOUNDSTAGE BIRD'S-EYE RADAR (Azimuth θ × Depth 1 - IC)
    # ------------------------------------------------------------------
    n_az, n_dp = 140, 140
    az_idx = np.clip(((pan[:, active_fr] + 1.0) * 0.5 * (n_az - 1)).astype(np.int32), 0, n_az - 1)
    dp_idx = np.clip((depth_z[:, active_fr] * (n_dp - 1)).astype(np.int32), 0, n_dp - 1)

    def _hist_rgb(ix: np.ndarray, iy: np.ndarray, nx: int, ny: int) -> np.ndarray:
        h_lo = np.zeros((ny, nx), dtype=np.float64)
        h_mid = np.zeros((ny, nx), dtype=np.float64)
        h_hi = np.zeros((ny, nx), dtype=np.float64)
        np.add.at(h_lo, (iy.ravel(), ix.ravel()), (w_en * w_lo).ravel())
        np.add.at(h_mid, (iy.ravel(), ix.ravel()), (w_en * w_mid).ravel())
        np.add.at(h_hi, (iy.ravel(), ix.ravel()), (w_en * w_hi).ravel())
        # Smooth slightly + log-compress each register cleanly
        def _norm(h):
            hs = gaussian_filter(h, sigma=1.1)
            hl = np.log1p(hs / max(float(np.percentile(hs[hs > 0], 50)) if np.any(hs > 0) else 1.0, 1e-12) * 3.5)
            p99 = float(np.percentile(hl, 99.6)) + 1e-9
            return np.clip(hl / p99, 0.0, 1.0).astype(np.float32)
        c_lo, c_mid, c_hi = _norm(h_lo), _norm(h_mid), _norm(h_hi)
        # Cyan (0, 0.85, 1.0) + Gold (1.0, 0.78, 0.12) + Magenta (1.0, 0.18, 0.85)
        rgb = np.zeros((ny, nx, 3), dtype=np.float32)
        rgb[:, :, 0] = np.clip(0.95 * c_mid + 1.00 * c_hi, 0.0, 1.0)
        rgb[:, :, 1] = np.clip(0.82 * c_lo + 0.74 * c_mid + 0.18 * c_hi, 0.0, 1.0)
        rgb[:, :, 2] = np.clip(1.00 * c_lo + 0.12 * c_mid + 0.88 * c_hi, 0.0, 1.0)
        return rgb

    soundstage_rgb = _hist_rgb(az_idx, dp_idx, n_az, n_dp)

    # ------------------------------------------------------------------
    # PANEL 3: TOP-DOWN TIMBRE / HARMONICITY-vs-INHARMONICITY DEPTH MAP (Freq × Tonal Steadiness)
    # Exact demodulated instantaneous-frequency coherence cos(d_omega * H) in [0, 1]:
    #   +1.0 = razor-sharp integer harmonic sine partial (Analog Pluck / Saw Pad)
    #   0.1..0.6 = broad inharmonic / transient metallic chime / shimmer!
    # ------------------------------------------------------------------
    phi_step = (2.0 * np.pi * np.arange(n_f, dtype=np.float64) * hop / float(n_fft))[:, None]
    cs_s = np.cos(phi_step).astype(np.float32)
    sn_s = np.sin(phi_step).astype(np.float32)
    zm_prev = np.concatenate([zM[:, :1], zM[:, :-1]], axis=1)
    u_t = zM * np.conj(zm_prev)
    u_den = (np.abs(zM) * np.abs(zm_prev) + 1e-9).astype(np.float32)
    tonal_coh = np.clip((u_t.real * cs_s + u_t.imag * sn_s) / u_den, 0.0, 1.0).astype(np.float32)
    # Combine with local frequency peakedness (sharp harmonic line vs broadband shimmer)
    f_med = uniform_filter1d(mag, size=9, axis=0)
    peaked = np.clip((mag / (f_med + 1e-7) - 0.5) / 3.0, 0.0, 1.0).astype(np.float32)
    harm_depth = np.clip(0.65 * tonal_coh + 0.35 * peaked, 0.0, 1.0)

    n_hm = 140
    hm_idx = np.clip((harm_depth[:, active_fr] * (n_hm - 1)).astype(np.int32), 0, n_hm - 1)
    lf_per_bin = np.clip((np.log(np.maximum(freqs, f_lo)) - np.log(f_lo)) / (np.log(f_hi) - np.log(f_lo)) * (n_log_f - 1), 0, n_log_f - 1).astype(np.int32)
    lf_grid = np.broadcast_to(lf_per_bin[:, None], hm_idx.shape)
    hm_hist = np.zeros((n_log_f, n_hm), dtype=np.float64)
    hm_depth_w = np.zeros((n_log_f, n_hm), dtype=np.float64)
    np.add.at(hm_hist, (lf_grid.ravel(), hm_idx.ravel()), w_en.ravel())
    np.add.at(hm_depth_w, (lf_grid.ravel(), hm_idx.ravel()), (w_en * depth_z[:, active_fr]).ravel())
    hm_s = gaussian_filter(hm_hist, sigma=1.1)
    hm_log = np.log1p(hm_s / max(float(np.percentile(hm_s[hm_s > 0], 50)) if np.any(hm_s > 0) else 1.0, 1e-12) * 4.0)
    hm_v = np.clip(hm_log / (float(np.percentile(hm_log, 99.6)) + 1e-9), 0.0, 1.0).astype(np.float32)
    # Color Panel 3 by Stereo Depth (Dry Center = Warm Amber/Gold, Wide Stereo = Electric Cyan/Violet!)
    z_mean = np.clip(gaussian_filter(hm_depth_w, sigma=1.1) / (hm_s + 1e-9), 0.0, 1.0).astype(np.float32)
    timbre_rgb = np.zeros((n_log_f, n_hm, 3), dtype=np.float32)
    timbre_rgb[:, :, 0] = hm_v * np.clip(1.15 * (1.0 - z_mean) + 0.35 * z_mean, 0.0, 1.0)
    timbre_rgb[:, :, 1] = hm_v * np.clip(0.72 * (1.0 - z_mean) + 0.85 * z_mean, 0.0, 1.0)
    timbre_rgb[:, :, 2] = hm_v * np.clip(0.15 * (1.0 - z_mean) + 1.00 * z_mean, 0.0, 1.0)

    # ------------------------------------------------------------------
    # PANEL 4: 3D CROSS-SECTION (Sustained<->Staccato Rhythm Depth × Dry<->Wide Stereo Depth, RGB by Register!)
    # Exact 1,025-bin temporal-median sustained ratio `m_sust` vs Stereo Depth `1 - IC`!
    # ------------------------------------------------------------------
    from scipy.ndimage import median_filter
    h_med = median_filter(mag, size=(1, 45), mode="reflect")
    h_est = np.minimum(mag, h_med)
    f_est = np.maximum(0.0, mag - h_est)
    stacc_ratio = ((f_est ** 2.5) / ((h_est ** 2.5) + (f_est ** 2.5) + 1e-12)).astype(np.float32)  # 0=Sustained Pad, 1=Staccato Arp/Pluck!

    n_st = 140
    st_idx = np.clip((stacc_ratio[:, active_fr] * (n_st - 1)).astype(np.int32), 0, n_st - 1)
    cross_rgb = _hist_rgb(st_idx, dp_idx, n_st, n_dp)

    # ------------------------------------------------------------------
    # RENDER 2x2 TOP-DOWN MULTI-DEPTH DASHBOARD
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.5))
    fig.patch.set_facecolor("#050814")

    y_hz_ticks = [50, 100, 200, 400, 800, 1600, 3200, 6400, 12800]
    y_hz_pos = [float((np.log(f) - np.log(f_lo)) / (np.log(f_hi) - np.log(f_lo)) * (n_log_f - 1)) for f in y_hz_ticks if f_lo <= f <= f_hi]
    y_hz_lbl = [f"{f}Hz" if f < 1000 else f"{f/1000:.1f}k" for f in y_hz_ticks if f_lo <= f <= f_hi]

    m_hz_ticks = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 24.0]
    m_hz_pos = [float((np.log(m) - np.log(m_lo)) / (np.log(m_hi) - np.log(m_lo)) * (n_log_m - 1)) for m in m_hz_ticks if m_lo <= m <= m_hi]
    m_hz_lbl = [f"{m:g}Hz" for m in m_hz_ticks if m_lo <= m <= m_hi]

    def _box(ax, ttl: str, col: str):
        ax.set_facecolor("#000000")
        ax.set_title(ttl, loc="left", color=col, fontsize=10, fontweight="bold", pad=6)
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    # Panel 1: Rhythm-Rate Depth
    ax1 = axes[0, 0]
    ax1.imshow(mod_db, aspect="auto", origin="lower", cmap="inferno", vmin=-38.0, vmax=0.0, interpolation="bilinear")
    ax1.set_yticks(y_hz_pos)
    ax1.set_yticklabels(y_hz_lbl)
    ax1.set_xticks(m_hz_pos)
    ax1.set_xticklabels(m_hz_lbl)
    ax1.axvline(float((np.log(1.2) - np.log(m_lo)) / (np.log(m_hi) - np.log(m_lo)) * (n_log_m - 1)), color="#38bdf8", ls="--", lw=1.0, alpha=0.65)
    ax1.set_ylabel("Audio Frequency (Hz)", color="#e2e8f0", fontsize=9.5, fontweight="bold")
    ax1.set_xlabel("Rhythm / Modulation Rate ω_t (Left <1.2Hz = Sustained Pad | Right 3–16Hz = Arp/Pluck Grid)", color="#94a3b8", fontsize=8.5)
    _box(ax1, "1. TOP-DOWN RHYTHM-RATE DEPTH MAP (Freq × Modulation Rate ω_t)", "#fb923c")

    # Panel 2: Stereo Soundstage Bird's-Eye
    ax2 = axes[0, 1]
    ax2.imshow(soundstage_rgb, aspect="auto", origin="lower", extent=[-1.0, 1.0, 0.0, 1.0], interpolation="bilinear")
    ax2.axvline(0.0, color="#94a3b8", ls=":", lw=0.9, alpha=0.55)
    ax2.set_ylabel("Front→Back Depth (1 − IC: 0=Dry Front, 1=Wide Ambient)", color="#e2e8f0", fontsize=9.5, fontweight="bold")
    ax2.set_xlabel("Stereo Azimuth θ (-1 Left  |  0 Center  |  +1 Right)   [Cyan=Low <420Hz | Gold=Mid | Magenta=High >2.4kHz]", color="#94a3b8", fontsize=8.5)
    _box(ax2, "2. BIRD'S-EYE STEREO SOUNDSTAGE DEPTH MAP (Azimuth × Room/Chorus Depth)", "#38bdf8")

    # Panel 3: Timbre / Harmonicity Depth
    ax3 = axes[1, 0]
    ax3.imshow(timbre_rgb, aspect="auto", origin="lower", extent=[0.0, 1.0, 0.0, float(n_log_f - 1)], interpolation="bilinear")
    ax3.set_yticks(y_hz_pos)
    ax3.set_yticklabels(y_hz_lbl)
    ax3.set_ylabel("Audio Frequency (Hz)", color="#e2e8f0", fontsize=9.5, fontweight="bold")
    ax3.set_xlabel("Harmonicity / Tonal Steadiness (Left=Inharmonic Chime/Transient | Right=Pure Harmonic Partial)  [Gold=Dry | Cyan=Wide]", color="#94a3b8", fontsize=8.5)
    _box(ax3, "3. TOP-DOWN TIMBRE / HARMONICITY DEPTH MAP (Freq × Tonal-Line Coherence)", "#facc15")

    # Panel 4: Rhythm × Stereo Depth Cross-Section
    ax4 = axes[1, 1]
    ax4.imshow(cross_rgb, aspect="auto", origin="lower", extent=[0.0, 1.0, 0.0, 1.0], interpolation="bilinear")
    ax4.axvline(0.5, color="#94a3b8", ls="--", lw=0.9, alpha=0.5)
    ax4.axhline(0.5, color="#94a3b8", ls="--", lw=0.9, alpha=0.5)
    ax4.text(0.03, 0.94, "SUSTAINED + WIDE\n(Pads / Swells)", color="#7dd3fc", fontsize=8, fontweight="bold", va="top")
    ax4.text(0.97, 0.94, "STACCATO + WIDE\n(Wide Arp / High Chime)", color="#f472b6", fontsize=8, fontweight="bold", ha="right", va="top")
    ax4.text(0.03, 0.04, "SUSTAINED + DRY CENTER\n(Mono Lead / Bass Hold)", color="#fde68a", fontsize=8, fontweight="bold", va="bottom")
    ax4.text(0.97, 0.04, "STACCATO + DRY CENTER\n(Dry Analog Pluck / Perc)", color="#fbbf24", fontsize=8, fontweight="bold", ha="right", va="bottom")
    ax4.set_ylabel("Stereo Depth (1 − IC: 0=Dry Center, 1=Wide)", color="#e2e8f0", fontsize=9.5, fontweight="bold")
    ax4.set_xlabel("Rhythm Depth (0=Sustained Bed → 1=Staccato Hit)   [Cyan=Low | Gold=Mid | Magenta=High]", color="#94a3b8", fontsize=8.5)
    _box(ax4, "4. 90° CROSS-SECTION: RHYTHM DEPTH × STEREO DEPTH (Disjoint Instrument Islands)", "#ec4899")

    fig.suptitle(f"{title}  ({orig_wav.name} | 100% Full Span 0.0s -> {dur_s:.1f}s)", color="#f8fafc", fontsize=12.5, fontweight="bold", y=0.992)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.975])

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=135, facecolor=fig.get_facecolor())
    plt.close(fig)

    img = Image.open(str(out_png))
    meta = PngImagePlugin.PngInfo()
    meta.add_text("is_full_song", "true")
    meta.add_text("visual_type", "topdown_multi_depth_map")
    meta.add_text("start_s", "0.0")
    meta.add_text("end_s", f"{dur_s:.3f}")
    meta.add_text("duration_s", f"{dur_s:.3f}")
    img.save(str(out_png), pnginfo=meta)
    return out_png


def invoke_render_visual(
    orig_wav: Path,
    slot_wavs: List[Tuple[str, Path]],
    out_png: Path,
    *,
    title: str = "HCF-RoFormer Full-Span Multi-Slot Visual Diagnostic",
    section_markers: Optional[List[Tuple[float, str]]] = None,
    shtuka_xray: bool = False,
    topdown_depth: bool = False,
) -> Optional[Path]:
    """Call `render_separation_visual`, `render_shtuka_xray_visual`, or `render_topdown_depth_map`."""
    try:
        import matplotlib  # noqa: F401
        if topdown_depth:
            return render_topdown_depth_map(orig_wav, out_png, title=title, slot_wavs=slot_wavs)
        if shtuka_xray:
            return render_shtuka_xray_visual(orig_wav, slot_wavs, out_png, title=title, section_markers=section_markers)
        return render_separation_visual(orig_wav, slot_wavs, out_png, title=title, section_markers=section_markers)
    except ImportError:
        if not VISUAL_PYTHON.is_file():
            return None
        cmd = [
            str(VISUAL_PYTHON),
            str(Path(__file__).resolve()),
            "--orig", str(orig_wav),
            "--out", str(out_png),
            "--title", title,
        ]
        if topdown_depth:
            cmd.append("--topdown-depth")
        elif shtuka_xray:
            cmd.append("--shtuka-xray")
        for name, p in slot_wavs:
            cmd.extend(["--slot", f"{name}={p}"])
        if section_markers:
            cmd.extend(["--sections", json.dumps(section_markers)])
        res = subprocess.run(cmd, capture_output=True, text=True)
        return out_png if (res.returncode == 0 and out_png.is_file()) else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Render 100% full-span multi-slot visual diagnostic PNG for HCF-RoFormer.")
    ap.add_argument("--orig", type=Path, required=True)
    ap.add_argument("--slot", action="append", default=[], help="name=path/to/slot.wav (repeatable)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", type=str, default="HCF-RoFormer Full-Span Multi-Slot Visual Diagnostic")
    ap.add_argument("--sections", type=str, default=None, help="JSON list or `sec=label;sec=label` markers")
    ap.add_argument("--shtuka-xray", action="store_true", help="Render 4-panel Reassigned Harmonic-Line RGB + Spatial + Modulation Shtuka X-Ray PNG")
    ap.add_argument("--topdown-depth", action="store_true", help="Render 4-panel 90-degree Top-Down Multi-Depth Map (Freq × Rhythm × Timbre × Space)")
    args = ap.parse_args()

    slots: List[Tuple[str, Path]] = []
    for item in args.slot:
        k, v = item.split("=", 1)
        slots.append((k, Path(v)))
    secs = None
    if args.sections:
        if args.sections.strip().startswith("["):
            secs = json.loads(args.sections)
        else:
            secs = [(float(p.split("=", 1)[0]), p.split("=", 1)[1]) for p in args.sections.split(";") if "=" in p]
    if args.topdown_depth:
        out = render_topdown_depth_map(args.orig, args.out, title=args.title, slot_wavs=slots)
    elif args.shtuka_xray:
        out = render_shtuka_xray_visual(args.orig, slots, args.out, title=args.title, section_markers=secs)
    else:
        out = render_separation_visual(args.orig, slots, args.out, title=args.title, section_markers=secs)
    print(f"[HCF-Visual] Saved 100% full-span diagnostic PNG -> {out}", flush=True)
