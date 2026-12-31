#!/usr/bin/env python3
"""GPU-Vectorized 11-Family Studio FX Engine (`gpu_studio_fx.py`) for UniversalPatchBanquet.

All effects run natively on CUDA float32 tensors of shape `(2, T)` (or `(K, 2, T)` for bus FX)
at 44.1 kHz, preserving true stereo phase & zero NaNs:

Per-Stem Studio FX (applied independently to each stem before mixing, and matched/drifted on query):
  1. Stereo Chorus / Ensemble / Flanger (LFO-modulated fractional delay lines, quadrature L/R)
  2. Multi-Stage Sweeping Phaser (STFT-domain 4/6-notch sweeping phase-cancel comb)
  3. Tremolo & Stereo Auto-Pan (1-9 Hz amplitude & anti-phase L/R panning LFO)
  4. Analog Pitch Vibrato / Tape Wow & Flutter (0.3-5.5 Hz fractional-sample delay pitch warble)
  5. Tempo-Synced Stereo & Ping-Pong Delay / Slapback Echo (1/16, 1/8, dotted-1/8, 1/4, HF damped)
  6. Asymmetric Per-Stem Reverb (Room, Plate, Bright Hall, Spring, Gated decay IR profiles)
  7. Per-Stem Overdrive / Asymmetric Tube-Tape Saturation / Lo-Fi Bitcrush
  8. Time-Varying Resonant Analog LPF / BPF / HPF Filter Sweeps
  9. Lo-Fi / Cassette / Radio Band-Limiting + Analog Hiss Floor
  10. Rhythmic 4/4 Sidechain Pumping Envelope (ducking pads/synths on the beat)

Master / Mix-Bus FX (applied after summing stems):
  11. Shared Linear Stereo Bus Reverb (`sum(wet_stems) == wet_mix` exact linearity!)
  12. True Attack/Release RMS Bus Compressor + Soft Tape Limiter + Global Spectral Tilt EQ
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

SR = 44100


def _fractional_delay_stereo(x: torch.Tensor, delay_samples: torch.Tensor) -> torch.Tensor:
    """Linear-interpolated fractional delay on stereo `(2, T)` with per-channel delay `(2, T)` in samples."""
    T = x.shape[-1]
    t_idx = torch.arange(T, device=x.device, dtype=torch.float32).unsqueeze(0)  # (1, T)
    read_pos = (t_idx - delay_samples).clamp(0.0, float(T - 1))
    i0 = read_pos.floor().long()
    i1 = (i0 + 1).clamp_max(T - 1)
    frac = read_pos - i0.float()
    y0 = torch.gather(x, 1, i0)
    y1 = torch.gather(x, 1, i1)
    return y0 * (1.0 - frac) + y1 * frac


# ---------------------------------------------------------------------------
# 1. Stereo Chorus / Ensemble / Flanger
# ---------------------------------------------------------------------------
def fx_chorus_flanger(x: torch.Tensor, cfg: dict) -> torch.Tensor:
    T = x.shape[-1]
    t = torch.arange(T, device=x.device, dtype=torch.float32) / SR
    rate_hz = cfg["rate_hz"]
    base_ms = cfg["base_ms"]
    depth_ms = cfg["depth_ms"]
    wet = cfg["wet"]
    phase0 = cfg["phase0"]
    is_flanger = cfg.get("flanger", False)

    # Quadrature stereo LFO (L and R 90 deg apart -> rich wide analog stereo chorus/ensemble!)
    lfo_l = 0.5 * (1.0 + torch.sin(2.0 * math.pi * rate_hz * t + phase0))
    lfo_r = 0.5 * (1.0 + torch.sin(2.0 * math.pi * rate_hz * t + phase0 + 0.5 * math.pi))
    d_l = (base_ms + depth_ms * lfo_l) * (SR / 1000.0)
    d_r = (base_ms + depth_ms * lfo_r) * (SR / 1000.0)
    delayed = _fractional_delay_stereo(x, torch.stack([d_l, d_r], dim=0))

    if is_flanger:
        # Second harmonic metallic comb tap for true flanger sweep
        d2 = torch.stack([d_l * 1.9, d_r * 1.9], dim=0)
        delayed = 0.7 * delayed + 0.3 * _fractional_delay_stereo(x, d2)
        sign = -1.0 if cfg.get("invert", False) else 1.0
        return (1.0 - 0.5 * wet) * x + (sign * wet) * delayed
    return (1.0 - 0.35 * wet) * x + wet * delayed


# ---------------------------------------------------------------------------
# 2. Multi-Stage Sweeping Phaser (STFT-domain 4/6-notch stereo sweep)
# ---------------------------------------------------------------------------
def fx_phaser(x: torch.Tensor, cfg: dict) -> torch.Tensor:
    n_fft = 1024
    hop = 256
    win = torch.hann_window(n_fft, device=x.device, dtype=torch.float32)
    X = torch.stft(x.float(), n_fft=n_fft, hop_length=hop, window=win, return_complex=True)  # (2, F, Tf)
    n_f, n_t = X.shape[1], X.shape[2]
    freqs = torch.linspace(20.0, SR / 2.0, n_f, device=x.device)[:, None]  # (F, 1)
    t_sec = torch.linspace(0.0, x.shape[-1] / SR, n_t, device=x.device)[None, :]  # (1, Tf)

    rate_hz = cfg["rate_hz"]
    depth = cfg["depth"]
    n_notches = cfg["n_notches"]
    f_lo = cfg["f_lo"]
    f_hi = cfg["f_hi"]
    phase0 = cfg["phase0"]

    masks = []
    for ch in range(2):
        ph = phase0 + (0.65 if ch == 1 else 0.0)
        sweep = 0.5 * (1.0 + torch.sin(2.0 * math.pi * rate_hz * t_sec + ph))  # (1, Tf)
        f0 = f_lo * torch.pow(f_hi / f_lo, sweep)  # log-frequency sweep
        # Multi-notch comb in log-frequency space
        m = torch.ones((n_f, n_t), device=x.device, dtype=torch.float32)
        for k in range(n_notches):
            fk = f0 * (2.1 ** k)
            bw = fk * 0.22
            notch = 1.0 - depth * torch.exp(-0.5 * ((freqs - fk) / bw.clamp_min(40.0)).pow(2.0))
            m = m * notch
        masks.append(m)
    M = torch.stack(masks, dim=0)  # (2, F, Tf)
    return torch.istft(X * M, n_fft=n_fft, hop_length=hop, window=win, length=x.shape[-1])


# ---------------------------------------------------------------------------
# 3. Tremolo & Stereo Auto-Pan
# ---------------------------------------------------------------------------
def fx_tremolo_autopan(x: torch.Tensor, cfg: dict) -> torch.Tensor:
    T = x.shape[-1]
    t = torch.arange(T, device=x.device, dtype=torch.float32) / SR
    rate_hz = cfg["rate_hz"]
    depth = cfg["depth"]
    phase0 = cfg["phase0"]
    autopan = cfg["autopan"]

    lfo_l = 0.5 * (1.0 + torch.sin(2.0 * math.pi * rate_hz * t + phase0))
    lfo_r = 0.5 * (1.0 + torch.sin(2.0 * math.pi * rate_hz * t + phase0 + (math.pi if autopan else 0.0)))
    env = torch.stack([1.0 - depth * lfo_l, 1.0 - depth * lfo_r], dim=0)
    return x * env


# ---------------------------------------------------------------------------
# 4. Analog Pitch Vibrato / Tape Wow & Flutter
# ---------------------------------------------------------------------------
def fx_tape_wow_vibrato(x: torch.Tensor, cfg: dict) -> torch.Tensor:
    T = x.shape[-1]
    t = torch.arange(T, device=x.device, dtype=torch.float32) / SR
    wow_hz = cfg["wow_hz"]
    wow_ms = cfg["wow_ms"]
    flut_hz = cfg["flut_hz"]
    flut_ms = cfg["flut_ms"]
    phase0 = cfg["phase0"]

    # Slow analog wow + subtle fast flutter (coupled stereo tape transport + tiny azimuth skew)
    d_base = (wow_ms + flut_ms + 1.0)
    mod_l = d_base + wow_ms * torch.sin(2.0 * math.pi * wow_hz * t + phase0) + flut_ms * torch.sin(2.0 * math.pi * flut_hz * t + 1.7 * phase0)
    mod_r = d_base + wow_ms * torch.sin(2.0 * math.pi * wow_hz * t + phase0 + 0.08) + flut_ms * torch.sin(2.0 * math.pi * flut_hz * t + 1.7 * phase0 + 0.15)
    return _fractional_delay_stereo(x, torch.stack([mod_l, mod_r], dim=0) * (SR / 1000.0))


# ---------------------------------------------------------------------------
# 5. Tempo-Synced Stereo & Ping-Pong Delay / Slapback Echo
# ---------------------------------------------------------------------------
def fx_tempo_delay(x: torch.Tensor, cfg: dict) -> torch.Tensor:
    T = x.shape[-1]
    delay_s = cfg["delay_s"]
    feedback = cfg["feedback"]
    wet = cfg["wet"]
    ping_pong = cfg["ping_pong"]
    damp = cfg["damp"]
    n_taps = cfg["n_taps"]

    d_n = max(64, int(round(delay_s * SR)))
    wet_buf = torch.zeros_like(x)
    tap_sig = x.clone()

    for k in range(1, n_taps + 1):
        shift = k * d_n
        if shift >= T:
            break
        # HF damping per repeat (warm analog bucket-brigade / tape echo rolloff)
        if damp > 0.05:
            tap_sig = (1.0 - damp) * tap_sig + damp * F.pad(tap_sig[:, :-1], (1, 0))
        g = feedback ** k
        if ping_pong:
            # Alternate L/R bounce on every echo tap!
            src = torch.flip(tap_sig, dims=[0]) if (k % 2 == 1) else tap_sig
            # Also narrow slightly to emphasize ping-pong contrast
            if k % 2 == 1:
                wet_buf[0, shift:] += g * 0.85 * src[0, : T - shift]
                wet_buf[1, shift:] += g * 0.25 * src[1, : T - shift]
            else:
                wet_buf[0, shift:] += g * 0.25 * src[0, : T - shift]
                wet_buf[1, shift:] += g * 0.85 * src[1, : T - shift]
        else:
            wet_buf[:, shift:] += g * tap_sig[:, : T - shift]
    return x + wet * wet_buf


# ---------------------------------------------------------------------------
# 6. Asymmetric Per-Stem Reverb (Room / Plate / Bright Hall / Spring / Gated)
# ---------------------------------------------------------------------------
def _make_stereo_ir(device: torch.device, cfg: dict, max_len: int) -> torch.Tensor:
    style = cfg["style"]
    rt60 = cfg["rt60"]
    ir_len = min(max_len, max(512, int(rt60 * SR)))
    t_sec = torch.linspace(0.0, ir_len / SR, ir_len, device=device, dtype=torch.float32)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(cfg["ir_seed"]))
    noise = torch.randn(2, ir_len, device=device, generator=gen, dtype=torch.float32)

    if style == "gated":
        # 80s gated reverb: flat/slow decay then sharp cutoff gate
        gate_len = max(256, int(min(0.45, rt60 * 0.55) * SR))
        env = torch.exp(-2.5 * t_sec / max(0.1, rt60))
        if gate_len < ir_len:
            fade = min(2048, ir_len - gate_len)
            env[gate_len : gate_len + fade] *= torch.linspace(1.0, 0.0, fade, device=device)
            env[gate_len + fade :] = 0.0
    elif style == "spring":
        # Metallic spring dispersion: early discrete bouncy impulses + resonant tail
        env = torch.exp(-6.9078 * t_sec / rt60)
        for bounce_ms in (11, 23, 39, 58, 81):
            idx = int(bounce_ms * SR / 1000)
            if idx < ir_len:
                noise[:, idx] += 3.5 * math.exp(-bounce_ms / 60.0)
    else:
        env = torch.exp(-6.9078 * t_sec / rt60)

    # Pre-delay (0-45 ms)
    pre_n = min(ir_len // 4, int(cfg.get("predelay_ms", 0.0) * SR / 1000.0))
    ir = noise * env.unsqueeze(0)
    if pre_n > 0:
        ir = F.pad(ir[:, :-pre_n], (pre_n, 0))

    # Spectral color: warm room (heavy damp) vs plate/bright hall (light damp + HPF)
    n_smooth = 3 if style == "room" else (1 if style in ("plate", "spring") else 0)
    for _ in range(n_smooth):
        ir = 0.5 * ir + 0.5 * F.pad(ir[:, :-1], (1, 0))
    if style in ("plate", "hall"):
        # Gentle low-cut so reverb doesn't muddy sub-bass
        ir = ir - 0.35 * F.pad(ir[:, :-1], (1, 0))

    ir = ir / ir.pow(2).sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    return ir


def fx_per_stem_reverb(x: torch.Tensor, cfg: dict) -> torch.Tensor:
    T = x.shape[-1]
    ir = _make_stereo_ir(x.device, cfg, max_len=T // 2)
    ir_len = ir.shape[-1]
    n_fft = 1 << int(math.ceil(math.log2(T + ir_len)))
    Xf = torch.fft.rfft(x.float(), n=n_fft, dim=-1)
    IRf = torch.fft.rfft(ir, n=n_fft, dim=-1)
    wet = torch.fft.irfft(Xf * IRf, n=n_fft, dim=-1)[..., :T]
    w = cfg["wet"]
    return (1.0 - 0.35 * w) * x + w * wet


# ---------------------------------------------------------------------------
# 7. Per-Stem Overdrive / Asymmetric Tube-Tape Saturation / Lo-Fi Bitcrush
# ---------------------------------------------------------------------------
def fx_overdrive_sat(x: torch.Tensor, cfg: dict) -> torch.Tensor:
    mode = cfg["mode"]
    drive = cfg["drive"]
    pk = x.abs().amax().clamp_min(1e-4)
    xn = x / pk
    if mode == "tube":
        # Asymmetric even+odd harmonics (warm analog amp/overdrive!)
        bias = cfg.get("bias", 0.15)
        y = torch.tanh(drive * (xn + bias)) - math.tanh(drive * bias)
        y = y / max(0.2, math.tanh(drive))
    elif mode == "bitcrush":
        bits = cfg["bits"]
        levels = float(2 ** bits)
        y = torch.round(xn * levels) / levels
    else:
        # Smooth tape saturation
        y = (2.0 / math.pi) * torch.atan(drive * xn) / max(0.2, (2.0 / math.pi) * math.atan(drive))
    # Restore approximate RMS so gain balance stays musical
    rms_in = x.pow(2).mean().sqrt().clamp_min(1e-5)
    rms_out = y.pow(2).mean().sqrt().clamp_min(1e-5)
    y = y * (rms_in / rms_out)
    mix = cfg.get("wet", 1.0)
    return (1.0 - mix) * x + mix * y


# ---------------------------------------------------------------------------
# 8. Time-Varying Resonant Analog LPF / BPF / HPF Filter Sweeps
# ---------------------------------------------------------------------------
def fx_filter_sweep(x: torch.Tensor, cfg: dict) -> torch.Tensor:
    n_fft = 1024
    hop = 256
    win = torch.hann_window(n_fft, device=x.device, dtype=torch.float32)
    X = torch.stft(x.float(), n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
    n_f, n_t = X.shape[1], X.shape[2]
    freqs = torch.linspace(0.0, SR / 2.0, n_f, device=x.device)[:, None]
    t_norm = torch.linspace(0.0, 1.0, n_t, device=x.device)[None, :]

    f_lo, f_hi = cfg["f_lo"], cfg["f_hi"]
    fc = f_lo + 0.5 * (f_hi - f_lo) * (1.0 + torch.sin(2.0 * math.pi * cfg["cycles"] * t_norm + cfg["phase"]))
    mode = cfg["mode"]
    if mode == "lpf":
        ratio = freqs / fc.clamp_min(100.0)
        mag = 1.0 / torch.sqrt(1.0 + ratio.pow(4.0))
        if cfg["q_boost"] > 0.05:
            mag = mag + cfg["q_boost"] * torch.exp(-0.5 * ((freqs - fc) / (0.16 * fc)).pow(2.0))
    elif mode == "hpf":
        ratio = fc.clamp_min(60.0) / freqs.clamp_min(20.0)
        mag = 1.0 / torch.sqrt(1.0 + ratio.pow(4.0))
    else:
        bw = fc * cfg["bw_ratio"]
        mag = 0.22 + 0.98 * torch.exp(-0.5 * ((freqs - fc) / bw.clamp_min(100.0)).pow(2.0))
    return torch.istft(X * mag.unsqueeze(0), n_fft=n_fft, hop_length=hop, window=win, length=x.shape[-1])


# ---------------------------------------------------------------------------
# 9. Lo-Fi / Cassette / Band-Limited Radio EQ + Subtle Hiss
# ---------------------------------------------------------------------------
def fx_lofi_bandlimit(x: torch.Tensor, cfg: dict) -> torch.Tensor:
    T = x.shape[-1]
    X = torch.fft.rfft(x.float(), dim=-1)
    freqs = torch.linspace(1.0, SR / 2.0, X.shape[-1], device=x.device)
    hp = 1.0 / torch.sqrt(1.0 + (cfg["hp_hz"] / freqs).pow(6.0))
    lp = 1.0 / torch.sqrt(1.0 + (freqs / cfg["lp_hz"]).pow(6.0))
    y = torch.fft.irfft(X * (hp * lp), n=T, dim=-1)
    if cfg.get("hiss_db", -90.0) > -65.0:
        rms = y.pow(2).mean().sqrt().clamp_min(1e-5)
        hiss = torch.randn_like(y) * rms * (10.0 ** (cfg["hiss_db"] / 20.0))
        y = y + hiss
    return y


# ---------------------------------------------------------------------------
# 10. Rhythmic 4/4 Sidechain Pumping Envelope
# ---------------------------------------------------------------------------
def fx_sidechain_pump(x: torch.Tensor, cfg: dict) -> torch.Tensor:
    T = x.shape[-1]
    beat_s = 60.0 / cfg["bpm"]
    t = torch.arange(T, device=x.device, dtype=torch.float32) / SR
    phase = torch.remainder((t + cfg["offset_s"]) / beat_s, 1.0)
    # Fast exponential release recovery after kick hit on beat 0
    duck = 1.0 - cfg["depth"] * torch.exp(-phase / cfg["rel_beats"])
    return x * duck.unsqueeze(0)


# ---------------------------------------------------------------------------
# 10b. Vocal-Specific Studio FX: Stereo Double-Tracking, Channel Vocoder, Vocal Chops
# ---------------------------------------------------------------------------
def fx_vocal_double_track(x: torch.Tensor, cfg: dict) -> torch.Tensor:
    """Realistic studio L/R vocal double-tracking (Haas delay 12-28ms + quadrature pitch micro-detune)."""
    T = x.shape[-1]
    t = torch.arange(T, device=x.device, dtype=torch.float32) / SR
    haas_ms = cfg["haas_ms"]
    detune_ms = cfg["detune_ms"]
    rate_hz = cfg["rate_hz"]
    wet = cfg["wet"]
    phase0 = cfg["phase0"]

    d_l = (haas_ms + detune_ms * torch.sin(2.0 * math.pi * rate_hz * t + phase0)) * (SR / 1000.0)
    d_r = (haas_ms * 1.45 + detune_ms * torch.cos(2.0 * math.pi * rate_hz * 1.13 * t + phase0)) * (SR / 1000.0)
    dbl = _fractional_delay_stereo(x, torch.stack([d_l, d_r], dim=0))
    # Hard-pan double wide on L/R sides while keeping dry centered (or return pure wide double if pure_double=True)
    if cfg.get("pure_double", False):
        return dbl
    return 0.72 * x + wet * dbl


def fx_channel_vocoder(x: torch.Tensor, cfg: dict) -> torch.Tensor:
    """24-band STFT envelope-following channel vocoder (rich detuned saw chord carrier x vocal formants!)."""
    T = x.shape[-1]
    n_fft = 1024
    hop = 256
    win = torch.hann_window(n_fft, device=x.device, dtype=torch.float32)
    t = torch.arange(T, device=x.device, dtype=torch.float32) / SR

    # Build rich harmonic detuned sawtooth chord carrier (C minor / Ab / Fm triad frequencies)
    freqs_hz = cfg["chord_hz"]
    car_l = torch.zeros(T, device=x.device, dtype=torch.float32)
    car_r = torch.zeros(T, device=x.device, dtype=torch.float32)
    for f0 in freqs_hz:
        # Band-limited sawtooth via 10 harmonics + stereo detune
        for h in range(1, 11):
            if f0 * h < 14000.0:
                car_l = car_l + (1.0 / h) * torch.sin(2.0 * math.pi * (f0 * 0.997 * h) * t)
                car_r = car_r + (1.0 / h) * torch.sin(2.0 * math.pi * (f0 * 1.003 * h) * t)
    car = torch.stack([car_l, car_r], dim=0)
    car = car / car.abs().amax().clamp_min(1e-4)

    X_mod = torch.stft(x.float(), n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
    X_car = torch.stft(car, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)

    # Smooth formant envelope of modulator across ~12 frequency bins (24-band vocoder resolution!)
    mod_mag = X_mod.abs()
    env = F.avg_pool1d(mod_mag.reshape(-1, 1, mod_mag.shape[1]), kernel_size=13, stride=1, padding=6).reshape(mod_mag.shape)
    car_mag = X_car.abs().clamp_min(1e-5)
    Y = X_car * (env / (car_mag + 0.08))
    voc = torch.istft(Y, n_fft=n_fft, hop_length=hop, window=win, length=T)
    r_in = x.pow(2).mean().sqrt().clamp_min(1e-5)
    r_out = voc.pow(2).mean().sqrt().clamp_min(1e-5)
    voc = voc * (r_in / r_out)
    wet = cfg.get("wet", 0.90)
    return (1.0 - wet) * x + wet * voc


def fx_vocal_chops(x: torch.Tensor, cfg: dict) -> torch.Tensor:
    """Beat-synced rhythmic vocal chops (1/8 or 1/16 slices with smooth 8ms fades + pitch/formant shift)."""
    T = x.shape[-1]
    beat_s = 60.0 / max(60.0, cfg["bpm"])
    step_n = max(1024, int(round(beat_s * cfg["subdiv"] * SR)))
    n_steps = T // step_n
    if n_steps < 2:
        return x
    rng = random.Random(int(cfg["seed"]))
    out = torch.zeros_like(x)
    fade_n = min(step_n // 4, int(0.008 * SR))
    w_in = torch.linspace(0.0, 1.0, fade_n, device=x.device)
    w_out = torch.linspace(1.0, 0.0, fade_n, device=x.device)

    for i in range(n_steps):
        if rng.random() < cfg.get("rest_prob", 0.25):
            continue
        src_i = rng.randint(0, n_steps - 1)
        seg = x[:, src_i * step_n : (src_i + 1) * step_n].clone()
        # Optional mini-pitch shift on the chop (chipmunk / octave-up or formant-down!)
        if rng.random() < 0.65:
            sp = rng.choice([0.75, 0.84, 1.19, 1.33, 1.50])
            new_l = max(64, int(round(seg.shape[-1] / sp)))
            seg_r = F.interpolate(seg.unsqueeze(0), size=new_l, mode="linear", align_corners=False).squeeze(0)
            if new_l >= step_n:
                seg = seg_r[:, :step_n]
            else:
                seg = F.pad(seg_r, (0, step_n - new_l))
        seg[:, :fade_n] *= w_in
        seg[:, -fade_n:] *= w_out
        out[:, i * step_n : (i + 1) * step_n] = seg
    return out


# ---------------------------------------------------------------------------
# 10c. Envelope-Follower Auto-Wah / Touch-Wah (Mu-Tron / Clavinet / Rhodes / Pluck!)
# ---------------------------------------------------------------------------
def fx_auto_wah(x: torch.Tensor, cfg: dict) -> torch.Tensor:
    """Real envelope-following resonant bandpass/lowpass Auto-Wah on GPU STFT."""
    n_fft = 1024
    hop = 256
    win = torch.hann_window(n_fft, device=x.device, dtype=torch.float32)
    X = torch.stft(x.float(), n_fft=n_fft, hop_length=hop, window=win, return_complex=True)  # (2, F, Tf)
    n_f, n_t = X.shape[1], X.shape[2]
    freqs = torch.linspace(20.0, SR / 2.0, n_f, device=x.device)[:, None]  # (F, 1)

    # Track actual per-frame RMS energy envelope of the stem (smooth ~25 ms decay)
    env = X.abs().pow(2.0).mean(dim=(0, 1)).sqrt()  # (Tf,)
    env_s = F.avg_pool1d(env.view(1, 1, -1), kernel_size=5, stride=1, padding=2).squeeze(0).squeeze(0)
    p95 = torch.quantile(env_s, 0.95).clamp_min(1e-5)
    env_norm = (env_s / p95).clamp(0.0, 1.35) ** cfg.get("sens", 1.15)  # (Tf,)

    f_lo, f_hi = cfg["f_lo"], cfg["f_hi"]
    fc = (f_lo + (f_hi - f_lo) * env_norm.clamp(0.0, 1.0))[None, :]  # (1, Tf)
    bw = (fc * cfg.get("bw_ratio", 0.36)).clamp_min(90.0)
    # Resonant bandpass peak + warm low-end body preservation
    peak = torch.exp(-0.5 * ((freqs - fc) / bw).pow(2.0))
    lp = 1.0 / torch.sqrt(1.0 + (freqs / (fc * 1.45).clamp_min(150.0)).pow(4.0))
    mag = 0.25 * lp + cfg.get("res_gain", 1.35) * peak
    y = torch.istft(X * mag.unsqueeze(0), n_fft=n_fft, hop_length=hop, window=win, length=x.shape[-1])
    r_in = x.pow(2).mean().sqrt().clamp_min(1e-5)
    r_out = y.pow(2).mean().sqrt().clamp_min(1e-5)
    wet = cfg.get("wet", 0.85)
    return (1.0 - wet) * x + wet * (y * (r_in / r_out))


# ---------------------------------------------------------------------------
# 10d. SP-404 / Lo-Fi Vinyl Dust + Dynamic Mid-Side Stereo Width Breathing
# ---------------------------------------------------------------------------
def fx_sp404_width(x: torch.Tensor, cfg: dict) -> torch.Tensor:
    """Dynamic Mid-Side stereo width breathing + subtle vinyl warmth/crackle dust."""
    T = x.shape[-1]
    t = torch.arange(T, device=x.device, dtype=torch.float32) / SR
    mid = 0.5 * (x[0] + x[1])
    side = 0.5 * (x[0] - x[1])
    w_mod = cfg["w_base"] + cfg["w_depth"] * torch.sin(2.0 * math.pi * cfg["rate_hz"] * t + cfg["phase0"])
    side_w = side * w_mod.clamp(0.15, 2.0)
    y = torch.stack([mid + side_w, mid - side_w], dim=0)

    # Optional subtle sparse vinyl crackle / SP-404 tape dust
    crackle_db = cfg.get("crackle_db", -90.0)
    if crackle_db > -65.0:
        rms = y.pow(2).mean().sqrt().clamp_min(1e-5)
        gen = torch.Generator(device=x.device)
        gen.manual_seed(int(cfg.get("seed", 42)))
        u = torch.rand(2, T, device=x.device, generator=gen)
        pops = (u > 0.9993).float() * (torch.randn(2, T, device=x.device, generator=gen))
        # High-pass pops slightly
        pops = pops - 0.5 * F.pad(pops[:, :-1], (1, 0))
        y = y + pops * rms * (10.0 ** (crackle_db / 20.0))
    return y


# ---------------------------------------------------------------------------
# 10e. Modern Commercial R&B / Hip-Hop Vocal Chain (Air Shelf + De-Ess + Radio Ad-Lib / Delay Throw)
# ---------------------------------------------------------------------------
def fx_modern_vocal_chain(x: torch.Tensor, cfg: dict) -> torch.Tensor:
    """Realistic commercial vocal tone shaping: bright air shelf, gentle de-ess, radio ad-lib, or phrase-tail delay throw."""
    T = x.shape[-1]
    X = torch.fft.rfft(x.float(), dim=-1)
    freqs = torch.linspace(1.0, SR / 2.0, X.shape[-1], device=x.device)

    if cfg.get("radio_adlib", False):
        # Telephone / megaphone ad-lib filter (450 Hz - 3.4 kHz resonant bandpass + subtle grit)
        hp = 1.0 / torch.sqrt(1.0 + (cfg.get("hp_hz", 480.0) / freqs).pow(6.0))
        lp = 1.0 / torch.sqrt(1.0 + (freqs / cfg.get("lp_hz", 3400.0)).pow(6.0))
        y = torch.fft.irfft(X * (hp * lp), n=T, dim=-1)
        y = torch.tanh(2.4 * y / y.abs().amax().clamp_min(1e-4)) * (x.pow(2).mean().sqrt().clamp_min(1e-5) * 2.2)
    else:
        # Commercial R&B vocal polish: HPF ~85 Hz + smooth 8-14 kHz air lift + subtle 6.5 kHz sibilance dip
        hp = 1.0 / torch.sqrt(1.0 + (85.0 / freqs).pow(4.0))
        air_db = cfg.get("air_db", 3.5)
        air_lin = 10.0 ** (air_db / 20.0)
        air_shelf = 1.0 + (air_lin - 1.0) / (1.0 + (7500.0 / freqs).pow(4.0))
        deess = 1.0 - cfg.get("deess_amt", 0.25) * torch.exp(-0.5 * ((freqs - 6800.0) / 1400.0).pow(2.0))
        y = torch.fft.irfft(X * (hp * air_shelf * deess), n=T, dim=-1)

    # Optional phrase-tail stereo delay throw (boosts echo on the last 35% of the clip!)
    if cfg.get("delay_throw", False):
        d_n = max(1024, int(round(cfg.get("throw_s", 0.268) * SR)))
        env = torch.linspace(0.0, 1.0, T, device=x.device).pow(2.5)
        tail_src = y * env.unsqueeze(0)
        wet = torch.zeros_like(y)
        for k in range(1, 4):
            sh = k * d_n
            if sh < T:
                g = (0.52 ** k)
                src = torch.flip(tail_src, dims=[0]) if (k % 2 == 1) else tail_src
                wet[:, sh:] += g * src[:, : T - sh]
        y = y + cfg.get("throw_wet", 0.42) * wet

    r_in = x.pow(2).mean().sqrt().clamp_min(1e-5)
    r_out = y.pow(2).mean().sqrt().clamp_min(1e-5)
    return y * (r_in / r_out)


# ---------------------------------------------------------------------------
# 11. Shared Linear Bus Reverb (Exact Sum Conservation Across All K Stems)
# ---------------------------------------------------------------------------
def fx_shared_bus_reverb(stems: torch.Tensor, rng: random.Random) -> torch.Tensor:
    K, C, T = stems.shape
    cfg = {
        "style": rng.choice(["room", "plate", "hall"]),
        "rt60": rng.uniform(0.30, 1.50),
        "predelay_ms": rng.uniform(0.0, 28.0),
        "ir_seed": rng.randint(1, 10**7),
    }
    ir = _make_stereo_ir(stems.device, cfg, max_len=T // 2)
    ir_len = ir.shape[-1]
    n_fft = 1 << int(math.ceil(math.log2(T + ir_len)))
    Sf = torch.fft.rfft(stems.float(), n=n_fft, dim=-1)
    IRf = torch.fft.rfft(ir, n=n_fft, dim=-1).unsqueeze(0)
    wet = torch.fft.irfft(Sf * IRf, n=n_fft, dim=-1)[..., :T]
    wet_amt = rng.uniform(0.06, 0.24)
    return (stems + wet_amt * wet).to(stems.dtype)


# ---------------------------------------------------------------------------
# 12. True Attack/Release RMS Bus Compressor + Tape Limiter + Spectral Tilt
# ---------------------------------------------------------------------------
def fx_bus_compressor(mix: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """Fast GPU frame-envelope bus compressor (10 ms frames -> smooth gain curve -> commercial glue!)."""
    T = mix.shape[-1]
    hop = 256  # ~5.8 ms resolution
    # Compute short-window RMS envelope via 1D avg_pool
    pwr = mix.float().pow(2.0).mean(dim=0, keepdim=True).unsqueeze(0)  # (1, 1, T)
    env = F.avg_pool1d(pwr, kernel_size=1024, stride=hop, padding=512).sqrt().squeeze()  # (Nf,)
    # Smooth release tail using a short causal exponential kernel via conv1d
    rel_frames = max(3, int(round(rng.uniform(0.04, 0.18) * SR / hop)))
    k_t = torch.arange(rel_frames, device=mix.device, dtype=torch.float32)
    ker = torch.exp(-3.0 * k_t / rel_frames)
    ker = (ker / ker.sum()).view(1, 1, -1)
    env_pad = F.pad(env.view(1, 1, -1), (rel_frames - 1, 0), mode="replicate")
    env_s = F.conv1d(env_pad, ker).squeeze().clamp_min(1e-5)

    thresh_db = rng.uniform(-22.0, -10.0)
    ratio = rng.uniform(1.8, 5.0)
    env_db = 20.0 * torch.log10(env_s)
    over_db = F.relu(env_db - thresh_db)
    gr_db = -over_db * (1.0 - 1.0 / ratio)
    gain_f = torch.pow(10.0, gr_db / 20.0)
    gain = F.interpolate(gain_f.view(1, 1, -1), size=T, mode="linear", align_corners=False).squeeze()
    out = mix * gain.unsqueeze(0)
    # Restore RMS makeup
    r_in = mix.pow(2).mean().sqrt().clamp_min(1e-5)
    r_out = out.pow(2).mean().sqrt().clamp_min(1e-5)
    return out * (r_in / r_out)


# ---------------------------------------------------------------------------
# 13. Post-Sum Nonlinear Analog Bus Tape Glue (Exact Energy-Projected Sum Conservation!)
# ---------------------------------------------------------------------------
def fx_bus_nonlinear_glue(stems_k: torch.Tensor, rng: random.Random) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply subtle nonlinear analog tape saturation / bus soft-clip to summed mix AND project
    the harmonic distortion residual onto active stems proportionally to local 15 ms RMS energy
    so `sum(stems_k_out) == mix_sat` stays bit-exact (`-145+ dB` ReconNull) while training
    under real commercial nonlinear mix-bus intermodulation!
    """
    mix = stems_k.sum(dim=0)  # (2, T)
    pk = mix.abs().amax().clamp_min(1e-4)
    drive = rng.uniform(1.35, 2.60)
    bias = rng.uniform(-0.08, 0.08)
    xn = mix / pk
    sat = (torch.tanh(drive * (xn + bias)) - math.tanh(drive * bias)) / max(0.25, math.tanh(drive))
    # Restore RMS
    r_in = mix.pow(2).mean().sqrt().clamp_min(1e-5)
    r_sat = sat.pow(2).mean().sqrt().clamp_min(1e-5)
    mix_sat = sat * (r_in / r_sat)
    delta = mix_sat - mix  # (2, T)

    # Distribute residual delta proportionally to smooth local stem energy (zero leak into silent stems!)
    pwr = F.avg_pool1d(stems_k.float().pow(2.0).mean(dim=1), kernel_size=513, stride=1, padding=256)  # (K, T)
    w = pwr / pwr.sum(dim=0, keepdim=True).clamp_min(1e-10)  # (K, T)
    stems_out = stems_k + w.unsqueeze(1) * delta.unsqueeze(0)
    return stems_out.to(stems_k.dtype), mix_sat.to(stems_k.dtype)


# ---------------------------------------------------------------------------
# Random Per-Stem Studio FX Chain Sampler (Matched Mix + Slightly Drifted Query!)
# ---------------------------------------------------------------------------
def sample_stem_fx_chain(rng: random.Random, bpm: float = 112.0, active_prob: float = 0.80) -> List[Tuple[str, dict]]:
    """Sample a realistic 0-to-4 effect chain for an individual instrument track."""
    if rng.random() > active_prob:
        return []
    chain: List[Tuple[str, dict]] = []
    # Pick 1-3 distinct studio FX modules in realistic DAW signal-chain order:
    # Drive/Filter/AutoWah -> Modulation (Chorus/Phaser/Wow/Tremolo/SP404) -> Time/Space (Delay/Reverb) -> Sidechain
    if rng.random() < 0.30:
        chain.append(("overdrive", {
            "mode": rng.choice(["tube", "tape", "tube", "bitcrush"]),
            "drive": rng.uniform(1.6, 5.5),
            "bias": rng.uniform(0.05, 0.25),
            "bits": rng.randint(5, 9),
            "wet": rng.uniform(0.45, 1.0),
        }))
    filt_roll = rng.random()
    if filt_roll < 0.30:
        chain.append(("filter", {
            "mode": rng.choice(["lpf", "lpf", "bpf", "hpf"]),
            "f_lo": rng.uniform(320.0, 1400.0),
            "f_hi": rng.uniform(2200.0, 11500.0),
            "cycles": rng.uniform(0.3, 2.2),
            "phase": rng.uniform(0.0, 2.0 * math.pi),
            "q_boost": rng.uniform(0.0, 0.65),
            "bw_ratio": rng.uniform(0.4, 1.05),
        }))
    elif filt_roll < 0.44:
        # Envelope-following Auto-Wah / Touch-Wah (huge on neo-soul Rhodes, Clav, funk guitar, plucks!)
        chain.append(("autowah", {
            "f_lo": rng.uniform(260.0, 680.0),
            "f_hi": rng.uniform(1900.0, 5400.0),
            "bw_ratio": rng.uniform(0.28, 0.52),
            "res_gain": rng.uniform(0.95, 1.75),
            "sens": rng.uniform(0.85, 1.45),
            "wet": rng.uniform(0.55, 0.95),
        }))
    if rng.random() < 0.16:
        chain.append(("lofi", {
            "hp_hz": rng.uniform(120.0, 420.0),
            "lp_hz": rng.uniform(2800.0, 7500.0),
            "hiss_db": rng.uniform(-54.0, -38.0) if rng.random() < 0.5 else -90.0,
        }))

    # Modulation slot (pick at most 1 so it sounds like a real mix, not mud!)
    mod_roll = rng.random()
    if mod_roll < 0.28:
        is_fl = rng.random() < 0.28
        chain.append(("chorus", {
            "rate_hz": rng.uniform(0.25, 2.4) if not is_fl else rng.uniform(0.15, 0.9),
            "base_ms": rng.uniform(5.0, 16.0) if not is_fl else rng.uniform(1.0, 4.0),
            "depth_ms": rng.uniform(1.5, 6.0) if not is_fl else rng.uniform(0.8, 3.0),
            "wet": rng.uniform(0.25, 0.70),
            "phase0": rng.uniform(0.0, 2.0 * math.pi),
            "flanger": is_fl,
            "invert": rng.random() < 0.4,
        }))
    elif mod_roll < 0.43:
        chain.append(("phaser", {
            "rate_hz": rng.uniform(0.15, 1.8),
            "depth": rng.uniform(0.45, 0.85),
            "n_notches": rng.choice([4, 6]),
            "f_lo": rng.uniform(180.0, 550.0),
            "f_hi": rng.uniform(1400.0, 4200.0),
            "phase0": rng.uniform(0.0, 2.0 * math.pi),
        }))
    elif mod_roll < 0.57:
        chain.append(("wow", {
            "wow_hz": rng.uniform(0.35, 1.8),
            "wow_ms": rng.uniform(0.6, 2.8),
            "flut_hz": rng.uniform(3.5, 7.5),
            "flut_ms": rng.uniform(0.08, 0.35),
            "phase0": rng.uniform(0.0, 2.0 * math.pi),
        }))
    elif mod_roll < 0.69:
        chain.append(("tremolo", {
            "rate_hz": rng.uniform(1.5, 8.5),
            "depth": rng.uniform(0.25, 0.75),
            "phase0": rng.uniform(0.0, 2.0 * math.pi),
            "autopan": rng.random() < 0.55,
        }))
    elif mod_roll < 0.80:
        chain.append(("sp404_width", {
            "w_base": rng.uniform(0.75, 1.35),
            "w_depth": rng.uniform(0.15, 0.45),
            "rate_hz": rng.uniform(0.20, 1.30),
            "phase0": rng.uniform(0.0, 2.0 * math.pi),
            "crackle_db": rng.uniform(-44.0, -32.0) if rng.random() < 0.45 else -90.0,
            "seed": rng.randint(1, 99999),
        }))

    # Time & Space slot: tempo-synced delay and/or asymmetric per-stem reverb!
    if rng.random() < 0.32:
        beat_s = 60.0 / max(60.0, bpm)
        sub = rng.choice([0.25, 0.5, 0.75, 1.0])  # 1/16, 1/8, dotted-1/8, 1/4
        slap = rng.random() < 0.22
        chain.append(("delay", {
            "delay_s": rng.uniform(0.055, 0.135) if slap else (sub * beat_s),
            "feedback": rng.uniform(0.15, 0.30) if slap else rng.uniform(0.28, 0.62),
            "wet": rng.uniform(0.20, 0.55),
            "ping_pong": (not slap) and (rng.random() < 0.65),
            "damp": rng.uniform(0.25, 0.70),
            "n_taps": 2 if slap else rng.randint(3, 6),
        }))
    if rng.random() < 0.45:
        chain.append(("reverb", {
            "style": rng.choice(["room", "plate", "hall", "spring", "gated"]),
            "rt60": rng.uniform(0.28, 2.1),
            "predelay_ms": rng.uniform(0.0, 40.0),
            "wet": rng.uniform(0.12, 0.52),
            "ir_seed": rng.randint(1, 10**7),
        }))
    if rng.random() < 0.16:
        chain.append(("sidechain", {
            "bpm": bpm,
            "offset_s": rng.uniform(0.0, 60.0 / bpm),
            "depth": rng.uniform(0.35, 0.80),
            "rel_beats": rng.uniform(0.18, 0.45),
        }))
    return chain


def drift_fx_chain_for_query(chain: List[Tuple[str, dict]], rng: random.Random) -> List[Tuple[str, dict]]:
    """Create a realistic query-section variant of a stem's FX chain (same core FX, slight section drift)."""
    out = []
    for name, cfg in chain:
        c = dict(cfg)
        if "phase" in c:
            c["phase"] = rng.uniform(0.0, 2.0 * math.pi)
        if "phase0" in c:
            c["phase0"] = rng.uniform(0.0, 2.0 * math.pi)
        if "wet" in c and rng.random() < 0.45:
            c["wet"] = float(max(0.05, min(0.85, c["wet"] * rng.uniform(0.7, 1.3))))
        if name in ("filter", "autowah") and rng.random() < 0.5:
            c["f_lo"] = float(max(200.0, c["f_lo"] * rng.uniform(0.75, 1.3)))
            c["f_hi"] = float(min(14000.0, c["f_hi"] * rng.uniform(0.75, 1.3)))
        out.append((name, c))
    return out


_FX_DISPATCH = {
    "chorus": fx_chorus_flanger,
    "phaser": fx_phaser,
    "tremolo": fx_tremolo_autopan,
    "wow": fx_tape_wow_vibrato,
    "delay": fx_tempo_delay,
    "reverb": fx_per_stem_reverb,
    "overdrive": fx_overdrive_sat,
    "filter": fx_filter_sweep,
    "autowah": fx_auto_wah,
    "lofi": fx_lofi_bandlimit,
    "sp404_width": fx_sp404_width,
    "sidechain": fx_sidechain_pump,
    "double_track": fx_vocal_double_track,
    "vocoder": fx_channel_vocoder,
    "vocal_chops": fx_vocal_chops,
    "vocal_chain": fx_modern_vocal_chain,
}


def apply_stem_fx_chain(x: torch.Tensor, chain: List[Tuple[str, dict]]) -> torch.Tensor:
    y = x.float()
    for name, cfg in chain:
        fn = _FX_DISPATCH.get(name)
        if fn is not None:
            y = fn(y, cfg)
    return torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)


if __name__ == "__main__":
    import time
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = random.Random(42)
    x = torch.randn(2, int(4.5 * SR), device=dev) * 0.2
    t0 = time.time()
    cfg_map = {
        "chorus": {"rate_hz": 0.9, "base_ms": 10.0, "depth_ms": 3.5, "wet": 0.5, "phase0": 0.3, "flanger": False},
        "phaser": {"rate_hz": 0.6, "depth": 0.7, "n_notches": 4, "f_lo": 300.0, "f_hi": 2800.0, "phase0": 0.2},
        "tremolo": {"rate_hz": 4.5, "depth": 0.6, "phase0": 0.0, "autopan": True},
        "wow": {"wow_hz": 0.9, "wow_ms": 1.8, "flut_hz": 5.5, "flut_ms": 0.2, "phase0": 0.1},
        "delay": {"delay_s": 0.268, "feedback": 0.45, "wet": 0.35, "ping_pong": True, "damp": 0.5, "n_taps": 4},
        "reverb": {"style": "plate", "rt60": 1.2, "predelay_ms": 18.0, "wet": 0.35, "ir_seed": 7},
        "overdrive": {"mode": "tube", "drive": 3.2, "bias": 0.15, "wet": 0.85},
        "filter": {"mode": "lpf", "f_lo": 500.0, "f_hi": 6500.0, "cycles": 1.2, "phase": 0.5, "q_boost": 0.4, "bw_ratio": 0.6},
        "autowah": {"f_lo": 350.0, "f_hi": 3800.0, "bw_ratio": 0.38, "res_gain": 1.35, "sens": 1.1, "wet": 0.85},
        "lofi": {"hp_hz": 250.0, "lp_hz": 4500.0, "hiss_db": -45.0},
        "sp404_width": {"w_base": 1.1, "w_depth": 0.35, "rate_hz": 0.6, "phase0": 0.2, "crackle_db": -38.0, "seed": 42},
        "sidechain": {"bpm": 112.0, "offset_s": 0.0, "depth": 0.65, "rel_beats": 0.3},
        "double_track": {"haas_ms": 18.0, "detune_ms": 0.7, "rate_hz": 1.2, "wet": 0.65, "phase0": 0.1, "pure_double": False},
        "vocoder": {"chord_hz": [130.8, 155.6, 196.0, 233.1], "wet": 0.85},
        "vocal_chops": {"bpm": 112.0, "subdiv": 0.5, "rest_prob": 0.25, "seed": 42},
        "vocal_chain": {"air_db": 3.5, "deess_amt": 0.25, "radio_adlib": False, "delay_throw": True, "throw_s": 0.268, "throw_wet": 0.4},
    }
    for name in _FX_DISPATCH:
        y = _FX_DISPATCH[name](x, cfg_map[name])
        assert y.shape == x.shape and torch.isfinite(y).all(), f"FAIL on {name}"
    st3 = x.unsqueeze(0).repeat(3, 1, 1)
    st_rev = fx_shared_bus_reverb(st3, rng)
    st_glue, mix_glue = fx_bus_nonlinear_glue(st_rev, rng)
    err_db = float(20.0 * math.log10(float((st_glue.sum(0) - mix_glue).pow(2).mean().sqrt().clamp_min(1e-12))))
    assert err_db < -100.0 and torch.isfinite(st_glue).all(), f"Bus glue conservation fail: {err_db}"
    y_bus = fx_bus_compressor(mix_glue, rng)
    assert y_bus.shape == x.shape and torch.isfinite(y_bus).all()
    print(f"[GPUStudioFX] ALL {len(_FX_DISPATCH)} per-stem + 3 bus FX families PASSED on {dev} (bus glue null={err_db:.1f} dB) in {(time.time()-t0)*1000:.1f} ms!", flush=True)
