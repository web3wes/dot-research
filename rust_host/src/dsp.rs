use serde::{Deserialize, Serialize};
use std::f32::consts::PI;

// =============================================================================
// 1. Stateful Stereo Biquad Filter (DF2T, Zero Allocations)
// =============================================================================
#[derive(Debug, Clone, Copy)]
pub struct StereoBiquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1_l: f32,
    z2_l: f32,
    z1_r: f32,
    z2_r: f32,
    pub active: bool,
}

impl StereoBiquad {
    pub fn bypass() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1_l: 0.0,
            z2_l: 0.0,
            z1_r: 0.0,
            z2_r: 0.0,
            active: false,
        }
    }

    pub fn reset(&mut self) {
        self.z1_l = 0.0;
        self.z2_l = 0.0;
        self.z1_r = 0.0;
        self.z2_r = 0.0;
    }

    pub fn set_highpass(&mut self, fc: f32, sr: f32) {
        let w0 = 2.0 * PI * fc.clamp(15.0, sr * 0.44) / sr;
        let cosw = w0.cos();
        let alpha = w0.sin() / std::f32::consts::SQRT_2; // Q = 0.7071 Butterworth
        let a0 = 1.0 + alpha;
        self.b0 = ((1.0 + cosw) * 0.5) / a0;
        self.b1 = -(1.0 + cosw) / a0;
        self.b2 = self.b0;
        self.a1 = (-2.0 * cosw) / a0;
        self.a2 = (1.0 - alpha) / a0;
        self.active = true;
    }

    pub fn set_lowpass(&mut self, fc: f32, sr: f32) {
        let w0 = 2.0 * PI * fc.clamp(60.0, sr * 0.44) / sr;
        let cosw = w0.cos();
        let alpha = w0.sin() / std::f32::consts::SQRT_2;
        let a0 = 1.0 + alpha;
        self.b0 = ((1.0 - cosw) * 0.5) / a0;
        self.b1 = (1.0 - cosw) / a0;
        self.b2 = self.b0;
        self.a1 = (-2.0 * cosw) / a0;
        self.a2 = (1.0 - alpha) / a0;
        self.active = true;
    }

    pub fn set_low_shelf(&mut self, fc: f32, gain_db: f32, sr: f32) {
        let a = 10.0f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * fc.clamp(20.0, sr * 0.44) / sr;
        let cosw = w0.cos();
        let alpha = w0.sin() * 0.5 * std::f32::consts::SQRT_2;
        let sq_a = a.sqrt();
        let a0 = (a + 1.0) + (a - 1.0) * cosw + 2.0 * sq_a * alpha;
        self.b0 = (a * ((a + 1.0) - (a - 1.0) * cosw + 2.0 * sq_a * alpha)) / a0;
        self.b1 = (2.0 * a * ((a - 1.0) - (a + 1.0) * cosw)) / a0;
        self.b2 = (a * ((a + 1.0) - (a - 1.0) * cosw - 2.0 * sq_a * alpha)) / a0;
        self.a1 = (-2.0 * ((a - 1.0) + (a + 1.0) * cosw)) / a0;
        self.a2 = ((a + 1.0) + (a - 1.0) * cosw - 2.0 * sq_a * alpha) / a0;
        self.active = true;
    }

    pub fn set_high_shelf(&mut self, fc: f32, gain_db: f32, sr: f32) {
        let a = 10.0f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * fc.clamp(20.0, sr * 0.44) / sr;
        let cosw = w0.cos();
        let alpha = w0.sin() * 0.5 * std::f32::consts::SQRT_2;
        let sq_a = a.sqrt();
        let a0 = (a + 1.0) - (a - 1.0) * cosw + 2.0 * sq_a * alpha;
        self.b0 = (a * ((a + 1.0) + (a - 1.0) * cosw + 2.0 * sq_a * alpha)) / a0;
        self.b1 = (-2.0 * a * ((a - 1.0) + (a + 1.0) * cosw)) / a0;
        self.b2 = (a * ((a + 1.0) + (a - 1.0) * cosw - 2.0 * sq_a * alpha)) / a0;
        self.a1 = (2.0 * ((a - 1.0) - (a + 1.0) * cosw)) / a0;
        self.a2 = ((a + 1.0) - (a - 1.0) * cosw - 2.0 * sq_a * alpha) / a0;
        self.active = true;
    }

    pub fn set_bell(&mut self, fc: f32, gain_db: f32, q: f32, sr: f32) {
        let a = 10.0f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * fc.clamp(40.0, sr * 0.44) / sr;
        let cosw = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.2));
        let a0 = 1.0 + alpha / a;
        self.b0 = (1.0 + alpha * a) / a0;
        self.b1 = (-2.0 * cosw) / a0;
        self.b2 = (1.0 - alpha * a) / a0;
        self.a1 = (-2.0 * cosw) / a0;
        self.a2 = (1.0 - alpha / a) / a0;
        self.active = true;
    }

    #[inline]
    pub fn process(&mut self, l: &mut [f32], r: &mut [f32]) {
        if !self.active {
            return;
        }
        let n = l.len().min(r.len());
        let (b0, b1, b2, a1, a2) = (self.b0, self.b1, self.b2, self.a1, self.a2);
        let (mut z1l, mut z2l) = (self.z1_l, self.z2_l);
        let (mut z1r, mut z2r) = (self.z1_r, self.z2_r);
        for i in 0..n {
            let xl = l[i];
            let yl = b0 * xl + z1l;
            z1l = b1 * xl - a1 * yl + z2l;
            z2l = b2 * xl - a2 * yl;
            l[i] = yl;

            let xr = r[i];
            let yr = b0 * xr + z1r;
            z1r = b1 * xr - a1 * yr + z2r;
            z2r = b2 * xr - a2 * yr;
            r[i] = yr;
        }
        self.z1_l = if z1l.is_finite() { z1l } else { 0.0 };
        self.z2_l = if z2l.is_finite() { z2l } else { 0.0 };
        self.z1_r = if z1r.is_finite() { z1r } else { 0.0 };
        self.z2_r = if z2r.is_finite() { z2r } else { 0.0 };
    }
}

// =============================================================================
// 2. Real-time 4-Pole Mu-Tron III Envelope Filter / Auto-Wah
// =============================================================================
pub struct MutronWah {
    pub enabled: bool,
    pub min_hz: f32,
    pub max_hz: f32,
    pub q: f32,
    pub sens: f32,
    pub atk_ms: f32,
    pub rel_ms: f32,
    pub drive: f32,
    pub mix: f32,
    pub sr: f32,
    env: f32,
    z1_l: [f32; 2],
    z2_l: [f32; 2],
    z1_r: [f32; 2],
    z2_r: [f32; 2],
}

impl MutronWah {
    pub fn new(sr: f32) -> Self {
        Self {
            enabled: false,
            min_hz: 85.0,
            max_hz: 2150.0,
            q: 2.8,
            sens: 1.15,
            atk_ms: 8.0,
            rel_ms: 220.0,
            drive: 1.55,
            mix: 0.90,
            sr,
            env: 0.0,
            z1_l: [0.0; 2],
            z2_l: [0.0; 2],
            z1_r: [0.0; 2],
            z2_r: [0.0; 2],
        }
    }

    pub fn reset(&mut self) {
        self.env = 0.0;
        self.z1_l = [0.0; 2];
        self.z2_l = [0.0; 2];
        self.z1_r = [0.0; 2];
        self.z2_r = [0.0; 2];
    }

    #[inline]
    fn biquad_lp(fc: f32, q: f32, sr: f32) -> (f32, f32, f32, f32, f32) {
        let w0 = 2.0 * PI * fc.clamp(45.0, sr * 0.42) / sr;
        let cosw = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.6));
        let a0 = 1.0 + alpha;
        let b0 = ((1.0 - cosw) * 0.5) / a0;
        let b1 = (1.0 - cosw) / a0;
        let b2 = b0;
        let a1 = (-2.0 * cosw) / a0;
        let a2 = (1.0 - alpha) / a0;
        (b0, b1, b2, a1, a2)
    }

    pub fn process(&mut self, l: &mut [f32], r: &mut [f32]) {
        if !self.enabled || self.mix <= 0.001 {
            return;
        }
        let n = l.len().min(r.len());
        let atk_a = (-1.0 / (self.atk_ms.max(1.0) * 0.001 * self.sr)).exp();
        let rel_a = (-1.0 / (self.rel_ms.max(5.0) * 0.001 * self.sr)).exp();
        let q1 = (self.q * 0.55).max(0.8);
        let q2 = (self.q * 0.92).max(1.0);
        let mut fc = self.min_hz;
        let mut c1 = Self::biquad_lp(fc, q1, self.sr);
        let mut c2 = Self::biquad_lp(fc, q2, self.sr);

        for i in 0..n {
            let dry_l = l[i];
            let dry_r = r[i];
            let m = 0.5 * (dry_l.abs() + dry_r.abs()) * 4.5 * self.sens;
            self.env = if m > self.env {
                atk_a * self.env + (1.0 - atk_a) * m
            } else {
                rel_a * self.env + (1.0 - rel_a) * m
            };
            let e = self.env.clamp(0.0, 1.0);
            if (i & 31) == 0 {
                fc = self.min_hz * (self.max_hz / self.min_hz.max(40.0)).powf(e.powf(1.15));
                c1 = Self::biquad_lp(fc, q1, self.sr);
                c2 = Self::biquad_lp(fc, q2, self.sr);
            }
            let xl = (dry_l * self.drive).tanh();
            let xr = (dry_r * self.drive).tanh();

            let s1l = c1.0 * xl + self.z1_l[0];
            self.z1_l[0] = c1.1 * xl - c1.3 * s1l + self.z1_l[1];
            self.z1_l[1] = c1.2 * xl - c1.4 * s1l;
            let wl = c2.0 * s1l + self.z2_l[0];
            self.z2_l[0] = c2.1 * s1l - c2.3 * wl + self.z2_l[1];
            self.z2_l[1] = c2.2 * s1l - c2.4 * wl;

            let s1r = c1.0 * xr + self.z1_r[0];
            self.z1_r[0] = c1.1 * xr - c1.3 * s1r + self.z1_r[1];
            self.z1_r[1] = c1.2 * xr - c1.4 * s1r;
            let wr = c2.0 * s1r + self.z2_r[0];
            self.z2_r[0] = c2.1 * s1r - c2.3 * wr + self.z2_r[1];
            self.z2_r[1] = c2.2 * s1r - c2.4 * wr;

            l[i] = dry_l * (1.0 - self.mix) + wl * self.mix;
            r[i] = dry_r * (1.0 - self.mix) + wr * self.mix;
        }
    }
}

// =============================================================================
// 3. Real-time Kick-Driven Sidechain Compressor
// =============================================================================
pub struct KickSidechain {
    pub enabled: bool,
    pub duck_db: f32,
    pub atk_ms: f32,
    pub rel_ms: f32,
    pub sr: f32,
    env: f32,
}

impl KickSidechain {
    pub fn new(sr: f32) -> Self {
        Self {
            enabled: false,
            duck_db: 10.0,
            atk_ms: 5.0,
            rel_ms: 135.0,
            sr,
            env: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.env = 0.0;
    }

    pub fn process(&mut self, l: &mut [f32], r: &mut [f32], kick_l: &[f32], kick_r: &[f32]) {
        if !self.enabled || self.duck_db <= 0.1 {
            return;
        }
        let n = l.len().min(r.len()).min(kick_l.len()).min(kick_r.len());
        let atk_a = (-1.0 / (self.atk_ms.max(1.0) * 0.001 * self.sr)).exp();
        let rel_a = (-1.0 / (self.rel_ms.max(10.0) * 0.001 * self.sr)).exp();
        for i in 0..n {
            let k = (0.5 * (kick_l[i].abs() + kick_r[i].abs()) * 3.8).clamp(0.0, 1.0);
            self.env = if k > self.env {
                atk_a * self.env + (1.0 - atk_a) * k
            } else {
                rel_a * self.env + (1.0 - rel_a) * k
            };
            let g = 10.0f32.powf((-self.duck_db * self.env.powf(0.85)) / 20.0);
            l[i] *= g;
            r[i] *= g;
        }
    }
}

// =============================================================================
// 4. Real-Time Per-Track Channel Strip (Exact 14-Param Stem Desk Contract)
// =============================================================================
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ChannelStripFx {
    pub bypass: bool,
    pub gain_db: f32,
    pub pan: f32,
    pub width: f32,
    pub hpf_hz: f32,
    pub lpf_hz: f32,
    pub low_db: f32,
    pub mid_db: f32,
    pub mid_freq: f32,
    pub high_db: f32,
    pub drive: f32,
    pub comp: f32,
    pub reverb: f32,
    pub delay_ms: f32,
}

impl Default for ChannelStripFx {
    fn default() -> Self {
        Self {
            bypass: false,
            gain_db: 0.0,
            pan: 0.0,
            width: 1.0,
            hpf_hz: 20.0,
            lpf_hz: 20000.0,
            low_db: 0.0,
            mid_db: 0.0,
            mid_freq: 1000.0,
            high_db: 0.0,
            drive: 0.0,
            comp: 0.0,
            reverb: 0.0,
            delay_ms: 0.0,
        }
    }
}

pub struct ChannelStrip {
    pub sr: f32,
    pub fx: ChannelStripFx,
    hpf: StereoBiquad,
    low: StereoBiquad,
    mid: StereoBiquad,
    high: StereoBiquad,
    lpf: StereoBiquad,
    comp_env: f32,
    ring_l: Vec<f32>,
    ring_r: Vec<f32>,
    ring_w: usize,
}

impl ChannelStrip {
    pub fn new(sr: f32) -> Self {
        let ring_len = ((0.125 * sr) as usize).max(1024);
        Self {
            sr,
            fx: ChannelStripFx::default(),
            hpf: StereoBiquad::bypass(),
            low: StereoBiquad::bypass(),
            mid: StereoBiquad::bypass(),
            high: StereoBiquad::bypass(),
            lpf: StereoBiquad::bypass(),
            comp_env: 0.0,
            ring_l: vec![0.0; ring_len],
            ring_r: vec![0.0; ring_len],
            ring_w: 0,
        }
    }

    pub fn set_sample_rate(&mut self, sr: f32) {
        if (self.sr - sr).abs() < 1.0 {
            return;
        }
        self.sr = sr;
        let ring_len = ((0.125 * sr) as usize).max(1024);
        self.ring_l.resize(ring_len, 0.0);
        self.ring_r.resize(ring_len, 0.0);
        self.ring_l.fill(0.0);
        self.ring_r.fill(0.0);
        self.ring_w = 0;
        let fx = self.fx.clone();
        self.update_fx(fx);
    }

    pub fn reset_state(&mut self) {
        self.hpf.reset();
        self.low.reset();
        self.mid.reset();
        self.high.reset();
        self.lpf.reset();
        self.comp_env = 0.0;
        self.ring_l.fill(0.0);
        self.ring_r.fill(0.0);
        self.ring_w = 0;
    }

    pub fn update_fx(&mut self, fx: ChannelStripFx) {
        let sr = self.sr;
        if fx.hpf_hz > 23.0 {
            self.hpf.set_highpass(fx.hpf_hz, sr);
        } else {
            self.hpf.active = false;
        }
        if fx.low_db.abs() >= 0.08 {
            self.low.set_low_shelf(100.0, fx.low_db, sr);
        } else {
            self.low.active = false;
        }
        if fx.mid_db.abs() >= 0.08 {
            self.mid.set_bell(fx.mid_freq, fx.mid_db, 1.1, sr);
        } else {
            self.mid.active = false;
        }
        if fx.high_db.abs() >= 0.08 {
            self.high.set_high_shelf(5500.0, fx.high_db, sr);
        } else {
            self.high.active = false;
        }
        if fx.lpf_hz < 19400.0 {
            self.lpf.set_lowpass(fx.lpf_hz, sr);
        } else {
            self.lpf.active = false;
        }
        self.fx = fx;
    }

    /// Process stereo block in-place; returns reverb send amount (0.0..0.85).
    pub fn process(&mut self, l: &mut [f32], r: &mut [f32], base_delay_samp: usize) -> f32 {
        let n = l.len().min(r.len());
        let bp = self.fx.bypass;
        let d_ms = if bp { 0.0 } else { self.fx.delay_ms };
        let d_samp = (base_delay_samp as isize + ((d_ms * 0.001 * self.sr).round() as isize)).max(0) as usize;

        if d_samp > 0 || base_delay_samp > 0 {
            let rlen = self.ring_l.len();
            let d = d_samp.min(rlen.saturating_sub(n + 2));
            let w0 = self.ring_w;
            for i in 0..n {
                let wi = (w0 + i) % rlen;
                self.ring_l[wi] = l[i];
                self.ring_r[wi] = r[i];
            }
            if d > 0 {
                for i in 0..n {
                    let ri = (w0 + i + rlen - d) % rlen;
                    l[i] = self.ring_l[ri];
                    r[i] = self.ring_r[ri];
                }
            }
            self.ring_w = (w0 + n) % rlen;
        }

        if bp {
            return 0.0;
        }

        // EQ cascade
        self.hpf.process(&mut l[..n], &mut r[..n]);
        self.low.process(&mut l[..n], &mut r[..n]);
        self.mid.process(&mut l[..n], &mut r[..n]);
        self.high.process(&mut l[..n], &mut r[..n]);
        self.lpf.process(&mut l[..n], &mut r[..n]);

        // Analog Tape Drive
        let drv = self.fx.drive.clamp(0.0, 1.0);
        if drv > 0.01 {
            let k = 1.0 + drv * 4.5;
            let inv_tk = 1.0 / k.tanh();
            for i in 0..n {
                l[i] = (l[i] * k).tanh() * inv_tk;
                r[i] = (r[i] * k).tanh() * inv_tk;
            }
        }

        // Punch Compressor
        let comp = self.fx.comp.clamp(0.0, 1.0);
        if comp > 0.01 {
            let mut sum_sq = 0.0f32;
            for i in 0..n {
                sum_sq += l[i] * l[i] + r[i] * r[i];
            }
            let blk_rms = (sum_sq / ((2 * n).max(1) as f32) + 1e-12).sqrt();
            let atk = 1.0 - (-(n as f32) / (0.014 * self.sr)).exp();
            let rel = 1.0 - (-(n as f32) / (0.095 * self.sr)).exp();
            let coeff = if blk_rms > self.comp_env { atk } else { rel };
            self.comp_env += coeff * (blk_rms - self.comp_env);
            let thresh = 10.0f32.powf((-6.0 - comp * 26.0) / 20.0);
            let ratio = 1.2 + comp * 4.8;
            let gain_c = if self.comp_env > thresh {
                let over_db = 20.0 * (self.comp_env / thresh + 1e-12).log10();
                let gr_db = over_db * (1.0 - 1.0 / ratio);
                10.0f32.powf(-gr_db / 20.0)
            } else {
                1.0
            };
            let makeup = 10.0f32.powf((comp * 4.2) / 20.0);
            let g = gain_c * makeup;
            for i in 0..n {
                l[i] *= g;
                r[i] *= g;
            }
        }

        // True M/S Stereo Width
        let width = self.fx.width.clamp(0.0, 2.0);
        if (width - 1.0).abs() > 0.01 {
            for i in 0..n {
                let m = 0.5 * (l[i] + r[i]);
                let s = 0.5 * (l[i] - r[i]) * width;
                l[i] = m + s;
                r[i] = m - s;
            }
        }

        // Constant-Power Pan
        let pan = self.fx.pan.clamp(-1.0, 1.0);
        if pan.abs() > 0.005 {
            let ang = (pan + 1.0) * (PI * 0.25);
            let gl = ang.cos() * std::f32::consts::SQRT_2;
            let gr = ang.sin() * std::f32::consts::SQRT_2;
            for i in 0..n {
                l[i] *= gl;
                r[i] *= gr;
            }
        }

        // Gain Trim
        if self.fx.gain_db.abs() >= 0.05 {
            let g = 10.0f32.powf(self.fx.gain_db / 20.0);
            for i in 0..n {
                l[i] *= g;
                r[i] *= g;
            }
        }

        self.fx.reverb.clamp(0.0, 0.85)
    }
}

// =============================================================================
// 5. Lightweight 4-Comb Stereo Room Reverb (< 0.04 ms / block in Rust!)
// =============================================================================
pub struct StereoReverb {
    bufs_l: [Vec<f32>; 4],
    bufs_r: [Vec<f32>; 4],
    ptrs_l: [usize; 4],
    ptrs_r: [usize; 4],
    lp_l: [f32; 4],
    lp_r: [f32; 4],
    fb: f32,
}

impl StereoReverb {
    pub fn new(sr: f32) -> Self {
        Self::with_rt60(sr, 0.95)
    }

    pub fn with_rt60(sr: f32, rt60_s: f32) -> Self {
        let delays_ms = [29.7f32, 37.1, 41.1, 43.7];
        let lens_l: [usize; 4] = delays_ms.map(|d| ((d * sr * 0.001) as usize).max(64));
        let lens_r: [usize; 4] = lens_l.map(|l| l + 23);
        // Mean comb delay ~37.9ms: fb = 10^(-3 * 0.0379 / rt60_s)
        let rt = rt60_s.clamp(0.18, 4.0);
        let fb = 10.0f32.powf((-3.0 * 0.0379) / rt).clamp(0.35, 0.92);
        Self {
            bufs_l: lens_l.map(|l| vec![0.0; l]),
            bufs_r: lens_r.map(|l| vec![0.0; l]),
            ptrs_l: [0; 4],
            ptrs_r: [0; 4],
            lp_l: [0.0; 4],
            lp_r: [0.0; 4],
            fb,
        }
    }

    pub fn reset(&mut self) {
        for b in &mut self.bufs_l {
            b.fill(0.0);
        }
        for b in &mut self.bufs_r {
            b.fill(0.0);
        }
        self.ptrs_l = [0; 4];
        self.ptrs_r = [0; 4];
        self.lp_l = [0.0; 4];
        self.lp_r = [0.0; 4];
    }

    pub fn process_add(&mut self, send_l: &[f32], send_r: &[f32], dst_l: &mut [f32], dst_r: &mut [f32]) {
        let n = send_l.len().min(send_r.len()).min(dst_l.len()).min(dst_r.len());
        let mut has_in = false;
        for i in 0..n {
            if send_l[i].abs() > 1e-7 || send_r[i].abs() > 1e-7 {
                has_in = true;
                break;
            }
        }
        if !has_in && self.lp_l.iter().all(|v| v.abs() < 1e-6) && self.lp_r.iter().all(|v| v.abs() < 1e-6) {
            return;
        }
        let fb = self.fb;
        for c in 0..4 {
            let bl = &mut self.bufs_l[c];
            let ll = bl.len();
            let mut pl = self.ptrs_l[c];
            let mut lpl = self.lp_l[c];

            let br = &mut self.bufs_r[c];
            let lr = br.len();
            let mut pr = self.ptrs_r[c];
            let mut lpr = self.lp_r[c];

            for i in 0..n {
                let dl = bl[pl];
                let dl_d = 0.72 * dl + 0.28 * lpl;
                lpl = dl;
                bl[pl] = send_l[i] + dl_d * fb;
                pl = (pl + 1) % ll;
                dst_l[i] += dl_d * 0.22;

                let dr = br[pr];
                let dr_d = 0.72 * dr + 0.28 * lpr;
                lpr = dr;
                br[pr] = send_r[i] + dr_d * fb;
                pr = (pr + 1) % lr;
                dst_r[i] += dr_d * 0.22;
            }
            self.ptrs_l[c] = pl;
            self.lp_l[c] = lpl;
            self.ptrs_r[c] = pr;
            self.lp_r[c] = lpr;
        }
    }
}

// =============================================================================
// 6. Real-Time Stereo Master Bus (Fixed Makeup + VCA Glue + Soft-Clip Limiter)
// =============================================================================
pub struct MasterBusProcessor {
    sr: f32,
    vca_env: f32,
    lim_env: f32,
}

impl MasterBusProcessor {
    pub fn new(sr: f32) -> Self {
        Self {
            sr: sr.max(8000.0),
            vca_env: 0.0,
            lim_env: 1.0,
        }
    }

    pub fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8000.0);
        self.reset();
    }

    pub fn reset(&mut self) {
        self.vca_env = 0.0;
        self.lim_env = 1.0;
    }

    /// Apply song-calibrated master makeup gain, gentle stereo-linked VCA glue,
    /// soft-knee saturation, and transparent -1.1 dBFS peak limiting (zero allocs).
    pub fn process(&mut self, l: &mut [f32], r: &mut [f32], drive: f32) {
        let n = l.len().min(r.len());
        if n == 0 {
            return;
        }
        let g_drive = drive.clamp(1.0, 4.5);
        let sr = self.sr;

        // Gentle SSL-style bus glue (thresh -9 dBFS, ratio 1.8:1, 15 ms atk / 120 ms rel)
        let vca_atk = (-1.0 / (0.015 * sr)).exp();
        let vca_rel = (-1.0 / (0.120 * sr)).exp();
        let vca_thresh: f32 = 0.35;

        // Transparent peak limiter ceiling (-1.1 dBFS = 0.881, 0.25 ms atk / 55 ms rel)
        let lim_atk = (-1.0 / (0.00025 * sr)).exp();
        let lim_rel = (-1.0 / (0.055 * sr)).exp();
        let ceiling: f32 = 0.881;
        let knee: f32 = 0.72;
        let headroom = (ceiling - knee).max(0.05);

        let mut vca_env = self.vca_env;
        let mut lim_env = self.lim_env;

        for i in 0..n {
            let mut sl = l[i] * g_drive;
            let mut sr_v = r[i] * g_drive;

            // 1) Stereo-linked VCA glue detector
            let det = sl.abs().max(sr_v.abs());
            vca_env = if det > vca_env {
                vca_atk * vca_env + (1.0 - vca_atk) * det
            } else {
                vca_rel * vca_env + (1.0 - vca_rel) * det
            };
            let vca_g = if vca_env > vca_thresh {
                // ratio 1.8 -> exponent (1/1.8 - 1) = -0.4444
                (vca_env / vca_thresh).powf(-0.4444).clamp(0.45, 1.0)
            } else {
                1.0
            };
            sl *= vca_g;
            sr_v *= vca_g;

            // 2) Smooth soft-knee saturator above 0.72 (keeps transients musical before peak ceiling)
            let soft = |x: f32| -> f32 {
                let ax = x.abs();
                if ax <= knee {
                    x
                } else {
                    let over = (ax - knee) / headroom;
                    let shaped = knee + headroom * over.tanh();
                    x.signum() * shaped
                }
            };
            sl = soft(sl);
            sr_v = soft(sr_v);

            // 3) Fast linked peak safety limiter at -1.1 dBFS
            let pk = sl.abs().max(sr_v.abs());
            let need_g = if pk > ceiling { ceiling / pk } else { 1.0 };
            lim_env = if need_g < lim_env {
                lim_atk * lim_env + (1.0 - lim_atk) * need_g
            } else {
                lim_rel * lim_env + (1.0 - lim_rel) * need_g
            };

            l[i] = (sl * lim_env).clamp(-ceiling, ceiling);
            r[i] = (sr_v * lim_env).clamp(-ceiling, ceiling);
        }

        self.vca_env = if vca_env.is_finite() { vca_env } else { 0.0 };
        self.lim_env = if lim_env.is_finite() { lim_env.clamp(0.05, 1.0) } else { 1.0 };
    }
}
