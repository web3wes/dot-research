use anyhow::{anyhow, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, SampleRate, Stream, StreamConfig};
use crossbeam_channel::{unbounded, Receiver, Sender};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::dsp::{ChannelStrip, ChannelStripFx, KickSidechain, MasterBusProcessor, MutronWah, StereoBiquad, StereoReverb};
use crate::patch_loader::{
    extract_spectrasonics_patch, find_vst3, parse_midi_file, read_surge_fxp_state,
    resolve_surge_fxp, resolve_vst_state_path, MidiTrackData, NoteItem,
};
use crate::sfz_engine::{SfzKit, SfzSample};
use crate::vst3_engine::{AutomationCurve, MidiNoteEvent, MidiParamEvent, Vst3Instrument};

pub const MAX_VST_BLOCK: usize = 512;
pub const MAX_RENDER_CLIP_SECS: usize = 1800;

pub fn compute_render_clip_bounds(sr: u32, t_start: f64, t_end: f64) -> (usize, usize) {
    let srf = sr as f64;
    let i0 = (t_start.max(0.0) * srf).round() as usize;
    let i1 = (t_end.max(t_start + 0.1) * srf).round() as usize;
    let total_frames = i1.saturating_sub(i0).min(sr as usize * MAX_RENDER_CLIP_SECS);
    (i0, total_frames)
}

pub fn should_load_spectrasonics_patch(patch: Option<&str>) -> bool {
    match patch {
        Some(p) => {
            let trimmed = p.trim();
            !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("__INIT__")
        }
        None => false,
    }
}

// =============================================================================
// 1. Windows Working Set RAM Helper (No Extra Crate Dependencies)
// =============================================================================
#[cfg(windows)]
pub fn process_ram_mb() -> f64 {
    #[repr(C)]
    #[allow(non_snake_case)]
    struct PROCESS_MEMORY_COUNTERS {
        cb: u32,
        PageFaultCount: u32,
        PeakWorkingSetSize: usize,
        WorkingSetSize: usize,
        QuotaPeakPagedPoolUsage: usize,
        QuotaPagedPoolUsage: usize,
        QuotaPeakNonPagedPoolUsage: usize,
        QuotaNonPagedPoolUsage: usize,
        PagefileUsage: usize,
        PeakPagefileUsage: usize,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(
            process: isize,
            ppsmem_counters: *mut PROCESS_MEMORY_COUNTERS,
            cb: u32,
        ) -> i32;
    }
    unsafe {
        let mut pmc: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
        pmc.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) != 0 {
            return (pmc.WorkingSetSize as f64) / (1024.0 * 1024.0);
        }
    }
    0.0
}

#[cfg(not(windows))]
pub fn process_ram_mb() -> f64 {
    0.0
}

// =============================================================================
// 2. Packed `i16` Stereo RAM Buffer & Fast WAV Loader / Resampler
// =============================================================================
pub struct PackedStereo {
    /// Interleaved stereo samples `[L0, R0, L1, R1, ...]`
    pub samples: Vec<i16>,
    pub frames: usize,
    pub rms: f32,
}

impl PackedStereo {
    pub fn from_f32_lr(l: &[f32], r: &[f32]) -> Self {
        let frames = l.len().min(r.len());
        let mut samples = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            samples.push((l[i].clamp(-1.0, 1.0) * 32767.0) as i16);
            samples.push((r[i].clamp(-1.0, 1.0) * 32767.0) as i16);
        }
        let rms = compute_active_rms_lr(l, r);
        Self {
            samples,
            frames,
            rms,
        }
    }

    #[inline]
    pub fn add_range(&self, src_start: usize, dst_off: usize, take: usize, dst_l: &mut [f32], dst_r: &mut [f32]) {
        if src_start >= self.frames || take == 0 {
            return;
        }
        let n = take
            .min(self.frames - src_start)
            .min(dst_l.len().saturating_sub(dst_off))
            .min(dst_r.len().saturating_sub(dst_off));
        const INV_I16: f32 = 1.0 / 32767.0;
        let base = src_start * 2;
        for i in 0..n {
            let idx = base + i * 2;
            dst_l[dst_off + i] += (self.samples[idx] as f32) * INV_I16;
            dst_r[dst_off + i] += (self.samples[idx + 1] as f32) * INV_I16;
        }
    }

    pub fn extract_f32_slice(&self, start_f: usize, end_f: usize) -> (Vec<f32>, Vec<f32>) {
        let i0 = start_f.min(self.frames);
        let i1 = end_f.min(self.frames);
        if i1 <= i0 {
            return (Vec::new(), Vec::new());
        }
        let n = i1 - i0;
        let mut l = Vec::with_capacity(n);
        let mut r = Vec::with_capacity(n);
        const INV_I16: f32 = 1.0 / 32767.0;
        for i in i0..i1 {
            l.push((self.samples[i * 2] as f32) * INV_I16);
            r.push((self.samples[i * 2 + 1] as f32) * INV_I16);
        }
        (l, r)
    }
}

pub fn compute_active_rms_lr(l: &[f32], r: &[f32]) -> f32 {
    let n = l.len().min(r.len());
    if n == 0 {
        return 0.05;
    }
    let step = (n / 40000).max(1);
    let mut sum_all = 0.0f64;
    let mut cnt_all = 0usize;
    let mut sum_act = 0.0f64;
    let mut cnt_act = 0usize;
    let mut i = 0;
    while i < n {
        let m = 0.5 * (l[i] as f64 + r[i] as f64);
        let sq = m * m;
        sum_all += sq;
        cnt_all += 1;
        if sq > 1e-6 {
            sum_act += sq;
            cnt_act += 1;
        }
        i += step;
    }
    if cnt_act >= 64 {
        ((sum_act / cnt_act as f64).sqrt() as f32).max(1e-4)
    } else if cnt_all > 0 {
        ((sum_all / cnt_all as f64 + 1e-12).sqrt() as f32).max(1e-4)
    } else {
        0.05
    }
}

/// Read WAV file (16/24/32 int or 32 float, mono or stereo) and resample cleanly to `target_sr`.
pub fn load_wav_stereo_f32(path: &Path, target_sr: u32) -> Result<(Vec<f32>, Vec<f32>)> {
    let reader = hound::WavReader::open(path)
        .with_context(|| format!("Failed opening WAV {:?}", path))?;
    let spec = reader.spec();
    let ch = spec.channels.max(1) as usize;
    let sr_in = spec.sample_rate;

    let raw_interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .into_samples::<f32>()
            .map(|s| s.unwrap_or(0.0))
            .collect(),
        hound::SampleFormat::Int => {
            let max_v = ((1i64 << (spec.bits_per_sample.saturating_sub(1))) - 1).max(1) as f32;
            reader
                .into_samples::<i32>()
                .map(|s| (s.unwrap_or(0) as f32) / max_v)
                .collect()
        }
    };

    let frames_in = raw_interleaved.len() / ch;
    let mut in_l = Vec::with_capacity(frames_in);
    let mut in_r = Vec::with_capacity(frames_in);
    for f in 0..frames_in {
        let base = f * ch;
        let sl = raw_interleaved[base];
        let sr = if ch >= 2 { raw_interleaved[base + 1] } else { sl };
        in_l.push(if sl.is_finite() { sl } else { 0.0 });
        in_r.push(if sr.is_finite() { sr } else { 0.0 });
    }

    if sr_in == target_sr || frames_in <= 1 {
        return Ok((in_l, in_r));
    }

    // Crisp 4-point Catmull-Rom cubic resampler (zero aliasing buzz vs linear!)
    let ratio = (sr_in as f64) / (target_sr as f64);
    let frames_out = ((frames_in as f64) / ratio).round().max(1.0) as usize;
    let mut out_l = Vec::with_capacity(frames_out);
    let mut out_r = Vec::with_capacity(frames_out);
    let last = (frames_in - 1) as isize;

    let sample_at = |buf: &[f32], idx: isize| -> f32 {
        buf[idx.clamp(0, last) as usize]
    };

    for i in 0..frames_out {
        let pos = (i as f64) * ratio;
        let idx = pos.floor() as isize;
        let t = (pos - (idx as f64)) as f32;
        let t2 = t * t;
        let t3 = t2 * t;

        let p0l = sample_at(&in_l, idx - 1);
        let p1l = sample_at(&in_l, idx);
        let p2l = sample_at(&in_l, idx + 1);
        let p3l = sample_at(&in_l, idx + 2);
        let vl = 0.5
            * ((2.0 * p1l)
                + (-p0l + p2l) * t
                + (2.0 * p0l - 5.0 * p1l + 4.0 * p2l - p3l) * t2
                + (-p0l + 3.0 * p1l - 3.0 * p2l + p3l) * t3);

        let p0r = sample_at(&in_r, idx - 1);
        let p1r = sample_at(&in_r, idx);
        let p2r = sample_at(&in_r, idx + 1);
        let p3r = sample_at(&in_r, idx + 2);
        let vr = 0.5
            * ((2.0 * p1r)
                + (-p0r + p2r) * t
                + (2.0 * p0r - 5.0 * p1r + 4.0 * p2r - p3r) * t2
                + (-p0r + 3.0 * p1r - 3.0 * p2r + p3r) * t3);

        out_l.push(vl);
        out_r.push(vr);
    }
    Ok((out_l, out_r))
}

pub fn load_wav_packed(path: &Path, target_sr: u32) -> Result<Arc<PackedStereo>> {
    let (l, r) = load_wav_stereo_f32(path, target_sr)?;
    Ok(Arc::new(PackedStereo::from_f32_lr(&l, &r)))
}

// =============================================================================
// 3. Shared Data Contracts (Clips, Track State, Config, Devices, Telemetry)
// =============================================================================
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClipSpec {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub start: f64,
    #[serde(default)]
    pub offset: f64,
    #[serde(default)]
    pub dur: f64,
    #[serde(default)]
    pub muted: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackMixState {
    #[serde(default)]
    pub solo: bool,
    #[serde(default)]
    pub mute: bool,
    #[serde(default = "default_one_f32")]
    pub vol: f32,
    #[serde(default, rename = "abOverride", alias = "ab_override")]
    pub ab_override: Option<String>,
}

fn default_one_f32() -> f32 {
    1.0
}

impl Default for TrackMixState {
    fn default() -> Self {
        Self {
            solo: false,
            mute: false,
            vol: 1.0,
            ab_override: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ConfigPatch {
    pub source_mode: Option<String>,
    pub ab_mode: Option<String>,
    pub monitor_mode: Option<String>,
    pub split_auto_match: Option<bool>,
    pub master_bus: Option<bool>,
    #[serde(alias = "split_vol_l")]
    pub left_ear_vol: Option<f32>,
    #[serde(alias = "split_vol_r")]
    pub right_ear_vol: Option<f32>,
    #[serde(alias = "split_mute_l")]
    pub left_ear_mute: Option<bool>,
    #[serde(alias = "split_mute_r")]
    pub right_ear_mute: Option<bool>,
    pub loop_enabled: Option<bool>,
    pub loop_start: Option<Option<f64>>,
    pub loop_end: Option<Option<f64>>,
    pub av_sync_ms: Option<f64>,
    pub duration_s: Option<f64>,
    pub track_state: Option<HashMap<String, TrackMixState>>,
    pub channel_fx: Option<HashMap<String, ChannelStripFx>>,
    pub clips: Option<HashMap<String, Vec<ClipSpec>>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct OutputDeviceInfo {
    pub index: usize,
    pub name: String,
    pub hostapi: String,
    pub sr: u32,
    pub latency_ms: f64,
    pub is_default: bool,
    pub priority: u8,
}

#[derive(Debug, Clone, Serialize)]
pub struct TelemetrySnapshot {
    pub playing: bool,
    pub is_playing: bool,
    pub time: f64,
    pub pos_s: f64,
    pub duration_s: f64,
    pub server_mono_s: f64,
    pub left_lvl: f32,
    pub right_lvl: f32,
    pub rms_l: f32,
    pub rms_r: f32,
    pub peak_l: f32,
    pub peak_r: f32,
    pub hw_lat_ms: f64,
    pub callback_ms: f64,
    pub cpu_pct: f64,
    pub loaded_pct: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct StatusSnapshot {
    pub enabled: bool,
    pub stream_active: bool,
    pub device_idx: usize,
    pub device_name: String,
    pub hostapi: String,
    pub sr: u32,
    pub sample_rate: u32,
    pub blocksize: usize,
    pub block_size: usize,
    pub hw_lat_ms: f64,
    pub callback_ms: f64,
    pub cpu_pct: f64,
    pub ram_mb: f64,
    pub loaded_pct: u32,
    pub slug: Option<String>,
    pub playing: bool,
    pub is_playing: bool,
    pub time: f64,
    pub pos_s: f64,
    pub duration_s: f64,
    pub server_mono_s: f64,
    pub left_lvl: f32,
    pub right_lvl: f32,
    pub rms_l: f32,
    pub rms_r: f32,
    pub peak_l: f32,
    pub peak_r: f32,
    pub live_vst3: Vec<String>,
    pub live_surge: Vec<String>,
    pub live_drums: Vec<String>,
    pub sfz_kit: Option<String>,
    pub wet_loaded: Vec<String>,
    pub master_bus: bool,
    pub master_bus_gain_db: f32,
    pub devices: Vec<OutputDeviceInfo>,
}

// Lock-free atomic telemetry published by the audio callback
pub struct AtomicTelemetry {
    pub playing: AtomicBool,
    pub pos_s_bits: AtomicU64,
    pub duration_s_bits: AtomicU64,
    pub rms_l_bits: AtomicU32,
    pub rms_r_bits: AtomicU32,
    pub peak_l_bits: AtomicU32,
    pub peak_r_bits: AtomicU32,
    pub left_lvl_bits: AtomicU32,
    pub right_lvl_bits: AtomicU32,
    pub hw_lat_ms_bits: AtomicU64,
    pub callback_ms_bits: AtomicU64,
    pub cpu_pct_bits: AtomicU64,
    pub loaded_pct: AtomicU32,
    pub start_instant: Instant,
}

impl AtomicTelemetry {
    pub fn new() -> Self {
        Self {
            playing: AtomicBool::new(false),
            pos_s_bits: AtomicU64::new(0.0f64.to_bits()),
            duration_s_bits: AtomicU64::new(1.0f64.to_bits()),
            rms_l_bits: AtomicU32::new(0.0f32.to_bits()),
            rms_r_bits: AtomicU32::new(0.0f32.to_bits()),
            peak_l_bits: AtomicU32::new(0.0f32.to_bits()),
            peak_r_bits: AtomicU32::new(0.0f32.to_bits()),
            left_lvl_bits: AtomicU32::new(0.0f32.to_bits()),
            right_lvl_bits: AtomicU32::new(0.0f32.to_bits()),
            hw_lat_ms_bits: AtomicU64::new(10.7f64.to_bits()),
            callback_ms_bits: AtomicU64::new(0.0f64.to_bits()),
            cpu_pct_bits: AtomicU64::new(0.0f64.to_bits()),
            loaded_pct: AtomicU32::new(0),
            start_instant: Instant::now(),
        }
    }

    pub fn snapshot(&self) -> TelemetrySnapshot {
        let playing = self.playing.load(Ordering::Relaxed);
        let pos_s = f64::from_bits(self.pos_s_bits.load(Ordering::Relaxed));
        let duration_s = f64::from_bits(self.duration_s_bits.load(Ordering::Relaxed));
        let rms_l = f32::from_bits(self.rms_l_bits.load(Ordering::Relaxed));
        let rms_r = f32::from_bits(self.rms_r_bits.load(Ordering::Relaxed));
        let peak_l = f32::from_bits(self.peak_l_bits.load(Ordering::Relaxed));
        let peak_r = f32::from_bits(self.peak_r_bits.load(Ordering::Relaxed));
        let left_lvl = f32::from_bits(self.left_lvl_bits.load(Ordering::Relaxed));
        let right_lvl = f32::from_bits(self.right_lvl_bits.load(Ordering::Relaxed));
        let hw_lat_ms = f64::from_bits(self.hw_lat_ms_bits.load(Ordering::Relaxed));
        let callback_ms = f64::from_bits(self.callback_ms_bits.load(Ordering::Relaxed));
        let cpu_pct = f64::from_bits(self.cpu_pct_bits.load(Ordering::Relaxed));
        let loaded_pct = self.loaded_pct.load(Ordering::Relaxed);
        let server_mono_s = self.start_instant.elapsed().as_secs_f64();
        let pos_round = (pos_s * 10000.0).round() / 10000.0;
        TelemetrySnapshot {
            playing,
            is_playing: playing,
            time: pos_round,
            pos_s: pos_round,
            duration_s: (duration_s * 1000.0).round() / 1000.0,
            server_mono_s: (server_mono_s * 1_000_000.0).round() / 1_000_000.0,
            left_lvl: (left_lvl * 1000.0).round() / 1000.0,
            right_lvl: (right_lvl * 1000.0).round() / 1000.0,
            rms_l: (rms_l * 10000.0).round() / 10000.0,
            rms_r: (rms_r * 10000.0).round() / 10000.0,
            peak_l: (peak_l * 10000.0).round() / 10000.0,
            peak_r: (peak_r * 10000.0).round() / 10000.0,
            hw_lat_ms: (hw_lat_ms * 10.0).round() / 10.0,
            callback_ms: (callback_ms * 1000.0).round() / 1000.0,
            cpu_pct: (cpu_pct * 10.0).round() / 10.0,
            loaded_pct,
        }
    }
}

// =============================================================================
// 4. Live Multi-Velocity SFZ & Legacy Acoustic Drum Sampler (`LiveDrumTrack`)
// =============================================================================
pub struct DrumSample {
    pub l: Vec<f32>,
    pub r: Vec<f32>,
}

pub struct DrumBank {
    pub shots_vel: HashMap<(u8, u8), Vec<Arc<DrumSample>>>,
    pub shots_flat: HashMap<u8, Vec<Arc<DrumSample>>>,
    pub preview: HashMap<u8, Arc<DrumSample>>,
}

#[derive(Clone)]
enum DrumSampleRef {
    Legacy(Arc<DrumSample>),
    Sfz(Arc<SfzSample>),
}

impl DrumSampleRef {
    #[inline]
    fn lr(&self) -> (&[f32], &[f32]) {
        match self {
            DrumSampleRef::Legacy(s) => (&s.l, &s.r),
            DrumSampleRef::Sfz(s) => (&s.l, &s.r),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DrumTrackDspCfg {
    pub engine: String,
    pub sfz: Option<String>,
    pub ssd5_kit: Option<String>,
    pub ssd5_mop: Option<String>,
    pub ssd5_instruments: Option<Vec<usize>>,
    pub ssd5_tune: Option<f32>,
    pub ssd5_room_scale: Option<f32>,
    pub ssd5_mic_scales: Option<HashMap<String, f32>>,
    pub ssd5_master_vol: f32,
    pub hpf_hz: f32,
    pub lpf_hz: f32,
    pub bell_hz: f32,
    pub bell_db: f32,
    pub bell_q: f32,
    pub bell2_hz: f32,
    pub bell2_db: f32,
    pub bell2_q: f32,
    pub match_eq: Vec<[f32; 3]>,
    pub hold_ms: f32,
    pub decay_ms: f32,
    pub open_decay_ms: f32,
    pub width: f32,
    pub pitch_st: f32,
    pub room_wet: f32,
    pub room_rt60_s: f32,
    pub gain_mult: f32,
    pub vel_exp: f32,
    pub clip_ceil: f32,
    pub crest_match: bool,
    pub mono_out: bool,
}

impl Default for DrumTrackDspCfg {
    fn default() -> Self {
        Self {
            engine: String::new(),
            sfz: None,
            ssd5_kit: None,
            ssd5_mop: None,
            ssd5_instruments: None,
            ssd5_tune: None,
            ssd5_room_scale: None,
            ssd5_mic_scales: None,
            ssd5_master_vol: 0.85,
            hpf_hz: 0.0,
            lpf_hz: 0.0,
            bell_hz: 0.0,
            bell_db: 0.0,
            bell_q: 1.0,
            bell2_hz: 0.0,
            bell2_db: 0.0,
            bell2_q: 1.0,
            match_eq: Vec::new(),
            hold_ms: 0.0,
            decay_ms: 0.0,
            open_decay_ms: 0.0,
            width: 1.0,
            pitch_st: 0.0,
            room_wet: 0.0,
            room_rt60_s: 0.75,
            gain_mult: 1.0,
            vel_exp: 1.05,
            clip_ceil: 0.0,
            crest_match: true,
            mono_out: false,
        }
    }
}

struct DrumVoice {
    sample: DrumSampleRef,
    pos_f: f64,
    rate: f64,
    gain_l: f32,
    gain_r: f32,
    off_by: u32,
    off_fast: bool,
    fade_rem: Option<usize>,
    fade_tot: usize,
    age_samp: usize,
    is_open: bool,
}

#[allow(dead_code)]
pub struct LiveDrumTrack {
    pub track_key: String,
    pub sr: u32,
    pub bank: Option<Arc<DrumBank>>,
    pub sfz_kit: Option<Arc<SfzKit>>,
    pub ssd5_vst: Option<Vst3Instrument>,
    pub gm_filter: Option<HashSet<u8>>,
    pub gain_scale: f32,
    pub choke_enabled: bool,
    pub pitch_rate: f64,
    pub vel_exp: f32,
    pub hold_samp: usize,
    pub decay_samp: f32,
    pub open_decay_samp: f32,
    pub hpf: StereoBiquad,
    pub lpf: StereoBiquad,
    pub bell: StereoBiquad,
    pub bell2: StereoBiquad,
    pub match_eq: Vec<StereoBiquad>,
    pub clip_ceil: f32,
    pub room_reverb: StereoReverb,
    pub room_wet: f32,
    pub width: f32,
    pub mono_out: bool,
    /// Sorted `(sample_pos, pitch, velocity)`
    pub notes: Vec<(usize, u8, u8)>,
    voices: Vec<DrumVoice>,
    rr_legacy: HashMap<(u8, u8), usize>,
    rr_sfz: HashMap<(u8, u8), u16>,
    rev_l: Vec<f32>,
    rev_r: Vec<f32>,
    ssd5_pending: Vec<MidiNoteEvent>,
    ssd5_hit_markers: Vec<(usize, bool)>,
    ssd5_env_age: usize,
    ssd5_env_open: bool,
    ssd5_env_gain: f32,
    ssd5_reattack_rem: usize,
    ssd5_reattack_start_gain: f32,
    ssd5_reattack_tot: usize,
    ssd5_env_active: bool,
    ssd5_note_id: i32,
    ssd5_idle_blocks: usize,
}

impl LiveDrumTrack {
    #[inline]
    fn is_open_drum_pitch(pitch: u8) -> bool {
        matches!(pitch, 46 | 49 | 51 | 55 | 57)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        track_key: String,
        sr: u32,
        bank: Option<Arc<DrumBank>>,
        sfz_kit: Option<Arc<SfzKit>>,
        ssd5_vst: Option<Vst3Instrument>,
        gm_filter: Option<Vec<u8>>,
        gain_scale: f32,
        dsp: &DrumTrackDspCfg,
    ) -> Self {
        let is_sfz = sfz_kit.is_some() || ssd5_vst.is_some();
        // In SFZ/SSD5 mode, authentic choke rules handle hi-hat chokes ONLY;
        // kicks, snares, toms, and congas ring out 100% naturally with zero abrupt cutoffs!
        let choke_enabled = !is_sfz && track_key != "05_crash";
        let srf = sr as f32;

        let mut hpf = StereoBiquad::bypass();
        if dsp.hpf_hz > 18.0 {
            hpf.set_highpass(dsp.hpf_hz, srf);
        }
        let mut lpf = StereoBiquad::bypass();
        if dsp.lpf_hz > 35.0 && dsp.lpf_hz < srf * 0.44 {
            lpf.set_lowpass(dsp.lpf_hz, srf);
        }
        let mut bell = StereoBiquad::bypass();
        if dsp.bell_hz > 25.0 && dsp.bell_db.abs() > 0.05 {
            bell.set_bell(dsp.bell_hz, dsp.bell_db, dsp.bell_q.clamp(0.3, 8.0), srf);
        }
        let mut bell2 = StereoBiquad::bypass();
        if dsp.bell2_hz > 25.0 && dsp.bell2_db.abs() > 0.05 {
            bell2.set_bell(dsp.bell2_hz, dsp.bell2_db, dsp.bell2_q.clamp(0.3, 8.0), srf);
        }
        let mut match_eq: Vec<StereoBiquad> = Vec::with_capacity(dsp.match_eq.len().min(8));
        for band in dsp.match_eq.iter().take(8) {
            let hz = band[0];
            let db = band[1];
            let q = band[2];
            if hz > 25.0 && hz < srf * 0.45 && db.abs() > 0.05 {
                let mut bq = StereoBiquad::bypass();
                bq.set_bell(hz, db.clamp(-14.0, 14.0), q.clamp(0.3, 8.0), srf);
                match_eq.push(bq);
            }
        }
        let room_reverb = StereoReverb::with_rt60(srf, dsp.room_rt60_s.clamp(0.25, 2.4));
        let pitch_rate = if dsp.pitch_st.abs() > 1e-4 {
            2.0f64.powf(dsp.pitch_st as f64 / 12.0)
        } else {
            1.0
        };
        let vel_exp = if is_sfz {
            dsp.vel_exp.clamp(0.35, 2.2)
        } else {
            2.0
        };
        let hold_samp = (dsp.hold_ms.clamp(0.0, 2000.0) * 0.001 * srf).round() as usize;
        let decay_samp = if dsp.decay_ms > 0.0 {
            (dsp.decay_ms.clamp(5.0, 5000.0) * 0.001 * srf).max(1.0)
        } else {
            0.0
        };
        let open_decay_samp = if dsp.open_decay_ms > 0.0 {
            (dsp.open_decay_ms.clamp(5.0, 5000.0) * 0.001 * srf).max(1.0)
        } else {
            0.0
        };
        let ssd5_reattack_tot = ((0.0015 * srf).round() as usize).max(1);

        Self {
            track_key,
            sr,
            bank,
            sfz_kit,
            ssd5_vst,
            gm_filter: gm_filter.map(|v| v.into_iter().collect()),
            gain_scale: gain_scale * dsp.gain_mult,
            choke_enabled,
            pitch_rate,
            vel_exp,
            hold_samp,
            decay_samp,
            open_decay_samp,
            hpf,
            lpf,
            bell,
            bell2,
            match_eq,
            clip_ceil: dsp.clip_ceil.max(0.0),
            room_reverb,
            room_wet: dsp.room_wet.clamp(0.0, 0.70),
            width: dsp.width.clamp(0.0, 1.5),
            mono_out: dsp.mono_out,
            notes: Vec::new(),
            voices: Vec::with_capacity(32),
            rr_legacy: HashMap::new(),
            rr_sfz: HashMap::new(),
            rev_l: vec![0.0; MAX_VST_BLOCK],
            rev_r: vec![0.0; MAX_VST_BLOCK],
            ssd5_pending: Vec::with_capacity(32),
            ssd5_hit_markers: Vec::with_capacity(32),
            ssd5_env_age: 0,
            ssd5_env_open: false,
            ssd5_env_gain: 1.0,
            ssd5_reattack_rem: 0,
            ssd5_reattack_start_gain: 1.0,
            ssd5_reattack_tot,
            ssd5_env_active: false,
            ssd5_note_id: 100,
            ssd5_idle_blocks: 0,
        }
    }

    #[inline]
    fn map_gm_for_ssd5(pitch: u8) -> u8 {
        match pitch {
            // SSD5 Deluxe 2 Free maps GM 42=Tip Closed eD, 44=Pedal eD, and 68=Tip 2/5 Open (auto-choked by 42/44!)
            46 => 68,
            other => other,
        }
    }

    pub fn set_notes_seconds(&mut self, notes: &[NoteItem]) {
        let sr = self.sr as f64;
        let mut parsed: Vec<(usize, u8, u8)> = Vec::with_capacity(notes.len());
        for n in notes {
            if let Some(ref f) = self.gm_filter {
                if !f.contains(&n.pitch) {
                    continue;
                }
            }
            let sp = (n.start_s.max(0.0) * sr).round() as usize;
            parsed.push((sp, n.pitch, n.velocity.clamp(1, 127)));
        }
        parsed.sort_by_key(|x| x.0);
        self.notes = parsed;
    }

    pub fn reset_voices(&mut self) {
        self.voices.clear();
        self.ssd5_pending.clear();
        self.ssd5_hit_markers.clear();
        self.ssd5_env_age = 0;
        self.ssd5_env_open = false;
        self.ssd5_env_gain = 1.0;
        self.ssd5_reattack_rem = 0;
        self.ssd5_reattack_start_gain = 1.0;
        self.ssd5_env_active = false;
        self.ssd5_idle_blocks = 0;
        if let Some(ref mut vst) = self.ssd5_vst {
            vst.queue_all_notes_off();
        }
    }

    pub fn reset_fx(&mut self) {
        self.hpf.reset();
        self.lpf.reset();
        self.bell.reset();
        self.bell2.reset();
        for eq in &mut self.match_eq {
            eq.reset();
        }
        self.room_reverb.reset();
    }

    pub fn trigger_hit(&mut self, pitch: u8, vel: u8, offset_in_block: usize) {
        let is_open = Self::is_open_drum_pitch(pitch);
        let vnorm = (vel.clamp(1, 127) as f32) / 127.0;
        if self.ssd5_vst.is_some() {
            let p_ssd = Self::map_gm_for_ssd5(pitch);
            let v_ssd = ((vnorm.powf(self.vel_exp) * 127.0).round() as u8).clamp(1, 127);
            let nid = self.ssd5_note_id;
            self.ssd5_note_id = self.ssd5_note_id.wrapping_add(1).max(100);
            self.ssd5_pending.push(MidiNoteEvent {
                sample_offset: offset_in_block as i32,
                channel: 0,
                pitch: p_ssd,
                velocity: v_ssd,
                is_on: true,
                note_id: nid,
            });
            if self.decay_samp > 0.0 {
                self.ssd5_hit_markers.push((offset_in_block, is_open));
            }
            self.ssd5_idle_blocks = 120; // ~1.3s tail ringout for interactive preview clicks
            return;
        }

        // A) Preferred path: Clean Multi-Velocity / Round-Robin / Choke-Group SFZ Studio Kit!
        if let Some(ref kit) = self.sfz_kit {
            let Some(reg) = kit.select_region(pitch, vel, &mut self.rr_sfz) else {
                return;
            };
            // True acoustic velocity dynamic curve (low floor 0.025 prevents quiet ghost/bleed hits from popping +18 dB!)
            let v_gain = (0.025 + 0.975 * vnorm.powf(self.vel_exp)) * self.gain_scale;
            let gain_l = reg.gain_l * v_gain;
            let gain_r = reg.gain_r * v_gain;
            let new_group = reg.group;
            let off_by = reg.off_by;
            let off_fast = reg.off_fast;
            let sample = DrumSampleRef::Sfz(Arc::clone(&reg.sample));

            // Authentic SFZ choke: ONLY fade existing voices whose `off_by == new_group` (e.g. closed hat chokes open hat!)
            if new_group > 0 && !self.voices.is_empty() {
                for v in &mut self.voices {
                    if v.off_by == new_group && v.fade_rem.is_none() {
                        let dur_s = if v.off_fast { 0.018 } else { 0.045 };
                        let cn = ((dur_s * self.sr as f32) as usize).max(24);
                        v.fade_rem = Some(cn);
                        v.fade_tot = cn;
                    }
                }
            }
            if self.voices.len() >= 32 {
                self.voices.remove(0);
            }
            self.voices.push(DrumVoice {
                sample,
                pos_f: -(offset_in_block as f64),
                rate: self.pitch_rate,
                gain_l,
                gain_r,
                off_by,
                off_fast,
                fade_rem: None,
                fade_tot: 1,
                age_samp: 0,
                is_open,
            });
            return;
        }

        // B) Legacy clustered one-shot bank fallback
        let Some(ref bank) = self.bank else {
            return;
        };
        let vlayer: u8 = if vel <= 58 {
            0
        } else if vel <= 96 {
            1
        } else {
            2
        };
        let slist = bank
            .shots_vel
            .get(&(pitch, vlayer))
            .or_else(|| bank.shots_flat.get(&pitch));
        let Some(list) = slist else {
            return;
        };
        if list.is_empty() {
            return;
        }
        let rk = (pitch, vlayer);
        let ri = *self.rr_legacy.get(&rk).unwrap_or(&0);
        let sample = DrumSampleRef::Legacy(Arc::clone(&list[ri % list.len()]));
        self.rr_legacy.insert(rk, ri.wrapping_add(1));

        let gain = (vnorm * vnorm).max(0.015) * self.gain_scale;
        if self.choke_enabled && !self.voices.is_empty() {
            let choke_n = ((0.008 * self.sr as f32) as usize).max(16);
            for v in &mut self.voices {
                if v.fade_rem.is_none() {
                    v.fade_rem = Some(choke_n);
                    v.fade_tot = choke_n;
                }
            }
        }
        if self.voices.len() >= 24 {
            self.voices.remove(0);
        }
        self.voices.push(DrumVoice {
            sample,
            pos_f: -(offset_in_block as f64),
            rate: self.pitch_rate,
            gain_l: gain,
            gain_r: gain,
            off_by: 0,
            off_fast: true,
            fade_rem: None,
            fade_tot: 1,
            age_samp: 0,
            is_open,
        });
    }

    pub fn has_active_voices(&self) -> bool {
        !self.voices.is_empty() || !self.ssd5_pending.is_empty() || self.ssd5_idle_blocks > 0
    }

    pub fn render_block(&mut self, spans: &[(usize, usize, usize)], dst_l: &mut [f32], dst_r: &mut [f32]) {
        let frames = dst_l.len().min(dst_r.len());
        dst_l[..frames].fill(0.0);
        dst_r[..frames].fill(0.0);

        if !self.notes.is_empty() && !spans.is_empty() {
            for &(dst_off, s0, slen) in spans {
                let s1 = s0 + slen;
                let mut i = self.notes.partition_point(|x| x.0 < s0);
                while i < self.notes.len() && self.notes[i].0 < s1 {
                    let (ns, pitch, vel) = self.notes[i];
                    self.trigger_hit(pitch, vel, dst_off + (ns - s0));
                    i += 1;
                }
            }
        }

        let hold_samp = self.hold_samp;
        let decay_samp = self.decay_samp;
        let open_decay_samp = self.open_decay_samp;

        if let Some(ref mut vst) = self.ssd5_vst {
            let mut evs = std::mem::take(&mut self.ssd5_pending);
            for e in &mut evs {
                e.sample_offset = e.sample_offset.clamp(0, (frames as i32 - 1).max(0));
            }
            vst.process_block(&evs, &mut dst_l[..frames], &mut dst_r[..frames], 117.5, !spans.is_empty());
            if self.ssd5_idle_blocks > 0 && spans.is_empty() {
                self.ssd5_idle_blocks -= 1;
            }
            let gs = self.gain_scale;
            if decay_samp > 0.0 && frames > 0 {
                let max_off = frames - 1;
                for m in &mut self.ssd5_hit_markers {
                    if m.0 > max_off {
                        m.0 = max_off;
                    }
                }
                if self.ssd5_hit_markers.len() > 1 {
                    self.ssd5_hit_markers.sort_unstable_by_key(|m| m.0);
                }
                let mut mi = 0usize;
                let m_len = self.ssd5_hit_markers.len();
                let reatk_tot = self.ssd5_reattack_tot.max(1);
                for k in 0..frames {
                    while mi < m_len && self.ssd5_hit_markers[mi].0 == k {
                        self.ssd5_env_active = true;
                        self.ssd5_env_age = 0;
                        self.ssd5_env_open = self.ssd5_hit_markers[mi].1;
                        self.ssd5_reattack_start_gain = self.ssd5_env_gain;
                        self.ssd5_reattack_rem = reatk_tot;
                        mi += 1;
                    }
                    let env_g = if !self.ssd5_env_active {
                        1.0
                    } else if self.ssd5_reattack_rem > 0 {
                        let done = reatk_tot - self.ssd5_reattack_rem + 1;
                        let frac = (done as f32) / (reatk_tot as f32);
                        self.ssd5_reattack_rem -= 1;
                        self.ssd5_reattack_start_gain + (1.0 - self.ssd5_reattack_start_gain) * frac
                    } else {
                        let eff_decay = if self.ssd5_env_open { open_decay_samp } else { decay_samp };
                        if eff_decay > 0.0 && self.ssd5_env_age >= hold_samp {
                            let t_dec = (self.ssd5_env_age - hold_samp) as f32;
                            let eg = (-4.6051702 * t_dec / eff_decay).exp();
                            if eg < 1e-4 { 0.0 } else { eg }
                        } else {
                            1.0
                        }
                    };
                    self.ssd5_env_gain = env_g;
                    if self.ssd5_env_active {
                        self.ssd5_env_age = self.ssd5_env_age.saturating_add(1);
                    }
                    let g = gs * env_g;
                    dst_l[k] *= g;
                    dst_r[k] *= g;
                }
                self.ssd5_hit_markers.clear();
            } else {
                self.ssd5_hit_markers.clear();
                for k in 0..frames {
                    dst_l[k] *= gs;
                    dst_r[k] *= gs;
                }
            }
        } else {
            let mut i = 0;
            while i < self.voices.len() {
                let mut keep = true;
                {
                    let v = &mut self.voices[i];
                    let (sl, sr_s) = v.sample.lr();
                    let n_samp = sl.len();
                    let mut dst0 = 0usize;
                    if v.pos_f < 0.0 {
                        let wait = (-v.pos_f).round() as usize;
                        if wait >= frames {
                            v.pos_f += frames as f64;
                            i += 1;
                            continue;
                        }
                        dst0 = wait;
                        v.pos_f = 0.0;
                    }
                    let eff_decay = if decay_samp > 0.0 {
                        if v.is_open { open_decay_samp } else { decay_samp }
                    } else {
                        0.0
                    };
                    let unit_rate = (v.rate - 1.0).abs() < 1e-5;
                    if unit_rate {
                        let p = v.pos_f as usize;
                        let take = (frames - dst0).min(n_samp.saturating_sub(p));
                        if take == 0 {
                            keep = false;
                        } else if eff_decay > 0.0 {
                            let mut frem_opt = v.fade_rem;
                            let inv_tot = 1.0 / (v.fade_tot.max(1) as f32);
                            let gl = v.gain_l;
                            let gr = v.gain_r;
                            let mut done_k = 0usize;
                            for k in 0..take {
                                let env_g = if v.age_samp >= hold_samp {
                                    let t_dec = (v.age_samp - hold_samp) as f32;
                                    let eg = (-4.6051702 * t_dec / eff_decay).exp();
                                    if eg < 1e-4 {
                                        keep = false;
                                        break;
                                    }
                                    eg
                                } else {
                                    1.0
                                };
                                let ramp = if let Some(ref mut fr) = frem_opt {
                                    if *fr == 0 {
                                        keep = false;
                                        break;
                                    }
                                    let rv = (*fr as f32) * inv_tot;
                                    *fr -= 1;
                                    rv
                                } else {
                                    1.0
                                };
                                let mult = env_g * ramp;
                                dst_l[dst0 + k] += sl[p + k] * gl * mult;
                                dst_r[dst0 + k] += sr_s[p + k] * gr * mult;
                                v.age_samp += 1;
                                done_k = k + 1;
                            }
                            v.pos_f = (p + done_k) as f64;
                            v.fade_rem = frem_opt;
                            if let Some(0) = frem_opt {
                                keep = false;
                            }
                            if (p + done_k) >= n_samp {
                                keep = false;
                            }
                        } else if let Some(frem) = v.fade_rem {
                            if frem == 0 {
                                keep = false;
                            } else {
                                let ft = take.min(frem);
                                let inv_tot = 1.0 / (v.fade_tot.max(1) as f32);
                                for k in 0..ft {
                                    let ramp = ((frem - k) as f32) * inv_tot;
                                    dst_l[dst0 + k] += sl[p + k] * v.gain_l * ramp;
                                    dst_r[dst0 + k] += sr_s[p + k] * v.gain_r * ramp;
                                }
                                let next_rem = frem - ft;
                                v.fade_rem = Some(next_rem);
                                v.pos_f = (p + take) as f64;
                                v.age_samp += ft;
                                if next_rem == 0 || (p + take) >= n_samp {
                                    keep = false;
                                }
                            }
                        } else {
                            let gl = v.gain_l;
                            let gr = v.gain_r;
                            for k in 0..take {
                                dst_l[dst0 + k] += sl[p + k] * gl;
                                dst_r[dst0 + k] += sr_s[p + k] * gr;
                            }
                            v.pos_f = (p + take) as f64;
                            v.age_samp += take;
                            if (p + take) >= n_samp {
                                keep = false;
                            }
                        }
                    } else {
                        // Clean linear-interpolated fractional pitch playback (tune any drum seamlessly!)
                        let mut pos = v.pos_f;
                        let rate = v.rate;
                        let max_idx = n_samp.saturating_sub(1);
                        let mut frem_opt = v.fade_rem;
                        let inv_tot = 1.0 / (v.fade_tot.max(1) as f32);
                        for k in dst0..frames {
                            let idx = pos as usize;
                            if idx >= max_idx {
                                keep = false;
                                break;
                            }
                            let env_g = if eff_decay > 0.0 && v.age_samp >= hold_samp {
                                let t_dec = (v.age_samp - hold_samp) as f32;
                                let eg = (-4.6051702 * t_dec / eff_decay).exp();
                                if eg < 1e-4 {
                                    keep = false;
                                    break;
                                }
                                eg
                            } else {
                                1.0
                            };
                            let frac = (pos - (idx as f64)) as f32;
                            let vl = sl[idx] + (sl[idx + 1] - sl[idx]) * frac;
                            let vr = sr_s[idx] + (sr_s[idx + 1] - sr_s[idx]) * frac;
                            let ramp = if let Some(ref mut fr) = frem_opt {
                                if *fr == 0 {
                                    keep = false;
                                    break;
                                }
                                let r_v = (*fr as f32) * inv_tot;
                                *fr -= 1;
                                r_v
                            } else {
                                1.0
                            };
                            let mult = env_g * ramp;
                            dst_l[k] += vl * v.gain_l * mult;
                            dst_r[k] += vr * v.gain_r * mult;
                            pos += rate;
                            v.age_samp += 1;
                        }
                        v.pos_f = pos;
                        v.fade_rem = frem_opt;
                        if let Some(0) = frem_opt {
                            keep = false;
                        }
                    }
                }
                if keep {
                    i += 1;
                } else {
                    self.voices.swap_remove(i);
                }
            }
        }

        // Per-piece tone shaping (HPF / 2x Bell / LPF / Multi-Band Match-EQ) + Live Studio Room Glue + M/S Width / Mono
        self.hpf.process(&mut dst_l[..frames], &mut dst_r[..frames]);
        self.bell.process(&mut dst_l[..frames], &mut dst_r[..frames]);
        self.bell2.process(&mut dst_l[..frames], &mut dst_r[..frames]);
        self.lpf.process(&mut dst_l[..frames], &mut dst_r[..frames]);
        for eq in &mut self.match_eq {
            eq.process(&mut dst_l[..frames], &mut dst_r[..frames]);
        }
        // Smooth tape transient soft-clipper: matches raw studio sample crest factor to compressed
        // reference recordings (linear for quiet tails/ghosts; gently rounds excess 0-5 ms stick spikes!)
        if self.clip_ceil > 1e-4 {
            let c = self.clip_ceil;
            let inv_c = 1.0 / c;
            for k in 0..frames {
                dst_l[k] = c * (dst_l[k] * inv_c).tanh();
                dst_r[k] = c * (dst_r[k] * inv_c).tanh();
            }
        }
        if self.room_wet > 0.002 {
            let rw = self.room_wet;
            let dry_g = (1.0 - rw * 0.28).max(0.65);
            for k in 0..frames {
                self.rev_l[k] = dst_l[k] * rw;
                self.rev_r[k] = dst_r[k] * rw;
                dst_l[k] *= dry_g;
                dst_r[k] *= dry_g;
            }
            self.room_reverb.process_add(
                &self.rev_l[..frames],
                &self.rev_r[..frames],
                &mut dst_l[..frames],
                &mut dst_r[..frames],
            );
        }
        if !self.mono_out && (self.width - 1.0).abs() > 1e-3 {
            let w = self.width;
            for k in 0..frames {
                let m = 0.5 * (dst_l[k] + dst_r[k]);
                let s = 0.5 * (dst_l[k] - dst_r[k]) * w;
                dst_l[k] = m + s;
                dst_r[k] = m - s;
            }
        }
        if self.mono_out {
            for k in 0..frames {
                let m = 0.5 * (dst_l[k] + dst_r[k]);
                dst_l[k] = m;
                dst_r[k] = m;
            }
        }
    }
}

// =============================================================================
// 5. Live Real-Time VST3 Track (Trilian Bass / Keyscape / Surge XT!)
// =============================================================================
#[derive(Debug, Clone, Copy)]
pub struct ScheduledNoteEvent {
    pub sample_pos: usize,
    pub sort_ord: u8, // 0 = off, 2 = on
    pub pitch: u8,
    pub velocity: u8,
    pub is_on: bool,
    pub note_id: i32,
}

#[derive(Debug, Clone, Copy)]
pub struct ScheduledParamEvent {
    pub sample_pos: usize,
    pub param_id: u32,
    pub value_norm: f64,
}

#[allow(dead_code)]
pub struct VstLayer {
    pub vst: Vst3Instrument,
    pub transpose_st: i32,
    pub gain: f32,
    pub t_start_s: f64,
    pub t_end_s: f64,
    pub sidechain_en: bool,
    pub hpf: StereoBiquad,
    pub lpf: StereoBiquad,
    pub note_events: Vec<ScheduledNoteEvent>,
    pub param_events: Vec<ScheduledParamEvent>,
    pub param_automation: Vec<AutomationCurve>,
    pub cc_automation: Vec<AutomationCurve>,
    pub blk_notes: Vec<MidiNoteEvent>,
    pub blk_params: Vec<MidiParamEvent>,
    /// True after load/Play/Stop/Seek/Loop so the first active block chases active pitch-bend & CCs!
    pub needs_chase: bool,
}

impl VstLayer {
    pub fn build_note_schedule(&self, notes: &[NoteItem], sr: u32) -> Vec<ScheduledNoteEvent> {
        let srf = sr as f64;
        let mut evs = Vec::with_capacity(notes.len() * 2);
        let mut nid: i32 = 100;
        for n in notes {
            if n.start_s < self.t_start_s || n.start_s >= self.t_end_s {
                continue;
            }
            let s0 = (n.start_s.max(0.0) * srf).round() as usize;
            let s1 = (n.end_s.max(n.start_s + 0.03) * srf).round() as usize;
            let p = (n.pitch as i32 + self.transpose_st).clamp(0, 127) as u8;
            let id = nid;
            nid = nid.wrapping_add(1);
            evs.push(ScheduledNoteEvent {
                sample_pos: s0,
                sort_ord: 2,
                pitch: p,
                velocity: n.velocity.clamp(1, 127),
                is_on: true,
                note_id: id,
            });
            evs.push(ScheduledNoteEvent {
                sample_pos: s1.max(s0 + 16),
                sort_ord: 0,
                pitch: p,
                velocity: 0,
                is_on: false,
                note_id: id,
            });
        }
        evs.sort_by_key(|e| (e.sample_pos, e.sort_ord));
        evs
    }

    pub fn build_param_schedule(&self, midi: &MidiTrackData, sr: u32) -> Vec<ScheduledParamEvent> {
        let srf = sr as f64;
        let mut out = Vec::with_capacity(midi.pitch_bends.len() + midi.ccs.len() + 4);
        if let Some(pb_pid) = self.vst.pitch_bend_param_id() {
            // Preserve the last pitch-bend BEFORE `t_start_s` so delayed layers (e.g. Trilian @ 13.4s)
            // inherit the song's active tuning/bend state cleanly on both linear play and seek!
            let mut last_prior_pb: Option<f64> = None;
            let mut has_at_or_before_start = false;
            for pb in &midi.pitch_bends {
                let norm = ((pb.value as f64 + 8192.0) / 16383.0).clamp(0.0, 1.0);
                if pb.time_s < self.t_start_s - 0.5 {
                    last_prior_pb = Some(norm);
                    continue;
                }
                if pb.time_s > self.t_end_s + 0.5 {
                    continue;
                }
                if pb.time_s <= self.t_start_s + 0.05 {
                    has_at_or_before_start = true;
                }
                let sp = (pb.time_s.max(0.0) * srf).round() as usize;
                out.push(ScheduledParamEvent {
                    sample_pos: sp,
                    param_id: pb_pid,
                    value_norm: norm,
                });
            }
            if let Some(prior_norm) = last_prior_pb {
                out.push(ScheduledParamEvent {
                    sample_pos: 0,
                    param_id: pb_pid,
                    value_norm: prior_norm,
                });
                if !has_at_or_before_start && self.t_start_s > 0.05 {
                    let sp_start = ((self.t_start_s - 0.05).max(0.0) * srf).round() as usize;
                    out.push(ScheduledParamEvent {
                        sample_pos: sp_start,
                        param_id: pb_pid,
                        value_norm: prior_norm,
                    });
                }
            }
        }
        for cc in &midi.ccs {
            if cc.time_s < self.t_start_s - 0.5 || cc.time_s > self.t_end_s + 0.5 {
                continue;
            }
            if let Some(pid) = self.vst.cc_param_id(cc.cc) {
                let sp = (cc.time_s.max(0.0) * srf).round() as usize;
                out.push(ScheduledParamEvent {
                    sample_pos: sp,
                    param_id: pid,
                    value_norm: (cc.value as f64 / 127.0).clamp(0.0, 1.0),
                });
            }
        }
        out.sort_by_key(|e| e.sample_pos);
        out
    }

    /// Chase active pitch-bend (and non-sustain expression CCs) at `sample_pos` onto `blk_params` at offset 0.
    /// Zero heap allocations (fixed small scan over sorted `param_events`).
    pub fn push_chased_params(&mut self, sample_pos: usize) {
        let end_idx = self.param_events.partition_point(|e| e.sample_pos <= sample_pos);
        if end_idx == 0 {
            return;
        }
        let sustain_pid = self.vst.cc_param_id(64);
        let ano_pid = self.vst.cc_param_id(123);
        let aso_pid = self.vst.cc_param_id(120);
        // Track up to 16 distinct chased param_ids on the stack (no heap allocs on audio thread!)
        let mut seen_ids = [u32::MAX; 16];
        let mut seen_cnt = 0usize;
        for pe in self.param_events[..end_idx].iter().rev() {
            if Some(pe.param_id) == sustain_pid
                || Some(pe.param_id) == ano_pid
                || Some(pe.param_id) == aso_pid
            {
                continue;
            }
            if seen_ids[..seen_cnt].contains(&pe.param_id) {
                continue;
            }
            if seen_cnt < seen_ids.len() {
                seen_ids[seen_cnt] = pe.param_id;
                seen_cnt += 1;
            }
            self.blk_params.push(MidiParamEvent {
                param_id: pe.param_id,
                sample_offset: 0,
                value_norm: pe.value_norm,
            });
        }
    }

    pub fn reset_automation_state(&mut self) {
        for c in &mut self.param_automation {
            c.reset_chase();
        }
        for c in &mut self.cc_automation {
            c.reset_chase();
        }
    }

    /// Evaluate piecewise-linear `param_automation` & `cc_automation` curves at `t_s`,
    /// pushing `IParameterChanges` points only on chase or when `|val - prev_val| >= 1e-4`.
    pub fn push_automation_at(&mut self, t_s: f64, sample_offset: i32) {
        for c in &mut self.param_automation {
            if let Some(val) = c.poll(t_s) {
                self.blk_params.push(MidiParamEvent {
                    param_id: c.param_id,
                    sample_offset,
                    value_norm: val,
                });
            }
        }
        for c in &mut self.cc_automation {
            if let Some(val) = c.poll(t_s) {
                self.blk_params.push(MidiParamEvent {
                    param_id: c.param_id,
                    sample_offset,
                    value_norm: val,
                });
            }
        }
    }
}

#[allow(dead_code)]
pub struct LiveVstTrack {
    pub track_key: String,
    pub engine_kind: String, // "trilian" | "keyscape" | "surge"
    pub sr: u32,
    pub layers: Vec<VstLayer>,
    pub gain_scale: f32,
    pub mono_out: bool,
    pub hpf: StereoBiquad,
    pub lpf: StereoBiquad,
    pub wah: MutronWah,
    pub sidechain: KickSidechain,
    pub room_reverb: StereoReverb,
    pub room_wet: f32,
    // Interactive preview state (Piano Roll clicks/drags!)
    preview_in: Vec<MidiNoteEvent>,
    preview_offs: Vec<(usize, u8, i32)>,
    preview_tail_blocks: usize,
    next_preview_id: i32,
    // Pre-allocated scratch buffers (0 heap allocations in audio callback!)
    tmp_l: [f32; MAX_VST_BLOCK],
    tmp_r: [f32; MAX_VST_BLOCK],
    rev_l: [f32; MAX_VST_BLOCK],
    rev_r: [f32; MAX_VST_BLOCK],
}

impl LiveVstTrack {
    pub fn build_note_schedule(notes: &[NoteItem], sr: u32, transpose_st: i32) -> Vec<ScheduledNoteEvent> {
        let srf = sr as f64;
        let mut evs = Vec::with_capacity(notes.len() * 2);
        let mut nid: i32 = 100;
        for n in notes {
            let s0 = (n.start_s.max(0.0) * srf).round() as usize;
            let s1 = (n.end_s.max(n.start_s + 0.03) * srf).round() as usize;
            let p = (n.pitch as i32 + transpose_st).clamp(0, 127) as u8;
            let id = nid;
            nid = nid.wrapping_add(1);
            evs.push(ScheduledNoteEvent {
                sample_pos: s0,
                sort_ord: 2,
                pitch: p,
                velocity: n.velocity.clamp(1, 127),
                is_on: true,
                note_id: id,
            });
            evs.push(ScheduledNoteEvent {
                sample_pos: s1.max(s0 + 16),
                sort_ord: 0,
                pitch: p,
                velocity: 0,
                is_on: false,
                note_id: id,
            });
        }
        evs.sort_by_key(|e| (e.sample_pos, e.sort_ord));
        evs
    }

    pub fn total_note_count(&self) -> usize {
        self.layers.iter().map(|l| l.note_events.len() / 2).sum()
    }

    pub fn swap_notes(&mut self, notes: &[NoteItem]) {
        let sr = self.sr;
        for lyr in &mut self.layers {
            lyr.note_events = lyr.build_note_schedule(notes, sr);
        }
    }

    pub fn swap_midi_full(&mut self, midi: &MidiTrackData) {
        let sr = self.sr;
        for lyr in &mut self.layers {
            lyr.note_events = lyr.build_note_schedule(&midi.notes, sr);
            lyr.param_events = lyr.build_param_schedule(midi, sr);
            lyr.needs_chase = true;
        }
    }

    pub fn set_param_json(&mut self, param: &str, value: &serde_json::Value) -> bool {
        let mut any_ok = false;
        for lyr in &mut self.layers {
            if lyr.vst.set_param_json(param, value) {
                any_ok = true;
            }
        }
        any_ok
    }

    pub fn set_automation_json(
        &mut self,
        param_auto: Option<&serde_json::Map<String, serde_json::Value>>,
        cc_auto: Option<&serde_json::Map<String, serde_json::Value>>,
    ) -> (usize, usize) {
        let mut p_cnt = 0usize;
        let mut c_cnt = 0usize;
        for lyr in &mut self.layers {
            if let Some(pa) = param_auto {
                lyr.param_automation = lyr.vst.parse_param_automation(pa);
                p_cnt += lyr.param_automation.len();
            }
            if let Some(ca) = cc_auto {
                lyr.cc_automation = lyr.vst.parse_cc_automation(ca);
                c_cnt += lyr.cc_automation.len();
            }
            lyr.reset_automation_state();
        }
        (p_cnt, c_cnt)
    }

    pub fn total_automation_curves(&self) -> (usize, usize) {
        let p = self.layers.iter().map(|l| l.param_automation.len()).sum();
        let c = self.layers.iter().map(|l| l.cc_automation.len()).sum();
        (p, c)
    }

    pub fn all_notes_off(&mut self) {
        self.preview_in.clear();
        self.preview_offs.clear();
        self.preview_tail_blocks = 4;
        for lyr in &mut self.layers {
            lyr.vst.queue_all_notes_off();
            lyr.needs_chase = true;
            lyr.reset_automation_state();
        }
    }

    pub fn reset_fx(&mut self) {
        self.hpf.reset();
        self.lpf.reset();
        self.wah.reset();
        self.sidechain.reset();
        self.room_reverb.reset();
        for lyr in &mut self.layers {
            lyr.hpf.reset();
            lyr.lpf.reset();
        }
    }

    pub fn trigger_preview_note(&mut self, pitch: u8, vel: u8, dur_s: f64) {
        let tr = self.layers.first().map(|l| l.transpose_st).unwrap_or(0);
        let p = (pitch as i32 + tr).clamp(0, 127) as u8;
        let id = self.next_preview_id;
        self.next_preview_id = self.next_preview_id.wrapping_add(1);
        self.preview_in.push(MidiNoteEvent {
            sample_offset: 0,
            channel: 0,
            pitch: p,
            velocity: vel.clamp(1, 127),
            is_on: true,
            note_id: id,
        });
        let dur_samp = ((dur_s.clamp(0.05, 4.0)) * self.sr as f64).round() as usize;
        self.preview_offs.push((dur_samp.max(256), p, id));
        let tail = (((dur_s + 1.4) * self.sr as f64) / MAX_VST_BLOCK as f64).ceil() as usize + 8;
        self.preview_tail_blocks = self.preview_tail_blocks.max(tail);
    }

    pub fn needs_idle_render(&self) -> bool {
        !self.preview_in.is_empty() || !self.preview_offs.is_empty() || self.preview_tail_blocks > 0
    }

    pub fn render_block(
        &mut self,
        spans: &[(usize, usize, usize)],
        dst_l: &mut [f32],
        dst_r: &mut [f32],
        kick_l: &[f32],
        kick_r: &[f32],
        bpm: f64,
        playing: bool,
        bypass_reverb: bool,
    ) {
        let frames = dst_l.len().min(dst_r.len()).min(MAX_VST_BLOCK);
        dst_l[..frames].fill(0.0);
        dst_r[..frames].fill(0.0);

        // Collect interactive preview events once (delivered to layer 0)
        let mut prev_blk: Vec<MidiNoteEvent> = Vec::new();
        if !self.preview_in.is_empty() {
            prev_blk.extend(self.preview_in.drain(..));
        }
        if !self.preview_offs.is_empty() {
            let mut idx = 0;
            while idx < self.preview_offs.len() {
                let (rem, pitch, id) = self.preview_offs[idx];
                if rem < frames {
                    prev_blk.push(MidiNoteEvent {
                        sample_offset: rem as i32,
                        channel: 0,
                        pitch,
                        velocity: 0,
                        is_on: false,
                        note_id: id,
                    });
                    self.preview_offs.swap_remove(idx);
                } else {
                    self.preview_offs[idx].0 = rem - frames;
                    idx += 1;
                }
            }
        }
        if !playing && self.preview_tail_blocks > 0 {
            self.preview_tail_blocks -= 1;
        }

        // Render every VST3 layer and sum with per-layer HPF/LPF/gain
        let mut any_sc_layer = false;
        let srf = self.sr as f64;
        for (li, lyr) in self.layers.iter_mut().enumerate() {
            lyr.blk_notes.clear();
            lyr.blk_params.clear();
            if li == 0 && !prev_blk.is_empty() {
                if lyr.needs_chase {
                    lyr.push_chased_params(0);
                    lyr.needs_chase = false;
                }
                lyr.blk_notes.extend_from_slice(&prev_blk);
            }

            // Skip silent distant layers cleanly during playback (with 4s tail grace!)
            // Check BEFORE chasing/collecting so delayed layers keep `needs_chase = true` until entry!
            let active_in_time = if !playing || spans.is_empty() {
                li == 0
            } else {
                let s0 = spans[0].1 as f64 / srf;
                let s1 = (spans[spans.len() - 1].1 + spans[spans.len() - 1].2) as f64 / srf;
                s1 >= lyr.t_start_s - 0.5 && s0 <= lyr.t_end_s + 4.0
            };

            if playing && !spans.is_empty() {
                if active_in_time && lyr.needs_chase {
                    lyr.push_chased_params(spans[0].1);
                    lyr.needs_chase = false;
                }
                for &(dst_off, s0, slen) in spans {
                    let s1 = s0 + slen;
                    let t_blk0 = s0 as f64 / srf;
                    let t_blk1 = s1 as f64 / srf;
                    if lyr.sidechain_en && t_blk1 >= lyr.t_start_s && t_blk0 < lyr.t_end_s {
                        any_sc_layer = true;
                    }
                    let mut i = lyr.note_events.partition_point(|e| e.sample_pos < s0);
                    while i < lyr.note_events.len() && lyr.note_events[i].sample_pos < s1 {
                        let ev = lyr.note_events[i];
                        lyr.blk_notes.push(MidiNoteEvent {
                            sample_offset: (dst_off + (ev.sample_pos - s0)).min(frames - 1) as i32,
                            channel: 0,
                            pitch: ev.pitch,
                            velocity: ev.velocity,
                            is_on: ev.is_on,
                            note_id: ev.note_id,
                        });
                        i += 1;
                    }
                    let mut pi = lyr.param_events.partition_point(|e| e.sample_pos < s0);
                    while pi < lyr.param_events.len() && lyr.param_events[pi].sample_pos < s1 {
                        let pe = lyr.param_events[pi];
                        lyr.blk_params.push(MidiParamEvent {
                            param_id: pe.param_id,
                            sample_offset: (dst_off + (pe.sample_pos - s0)).min(frames - 1) as i32,
                            value_norm: pe.value_norm,
                        });
                        pi += 1;
                    }
                }
            }

            if !active_in_time && lyr.blk_notes.is_empty() {
                continue;
            }
            if playing && !spans.is_empty() {
                if lyr.needs_chase {
                    lyr.push_chased_params(spans[0].1);
                    lyr.needs_chase = false;
                }
                if !lyr.param_automation.is_empty() || !lyr.cc_automation.is_empty() {
                    for &(dst_off, s0, _slen) in spans {
                        let t_blk = s0 as f64 / srf;
                        lyr.push_automation_at(t_blk, dst_off.min(frames.saturating_sub(1)) as i32);
                    }
                }
            }

            self.tmp_l[..frames].fill(0.0);
            self.tmp_r[..frames].fill(0.0);
            lyr.vst.process_block_with_params(
                &lyr.blk_notes,
                &lyr.blk_params,
                &mut self.tmp_l[..frames],
                &mut self.tmp_r[..frames],
                bpm,
                playing,
            );
            lyr.hpf.process(&mut self.tmp_l[..frames], &mut self.tmp_r[..frames]);
            lyr.lpf.process(&mut self.tmp_l[..frames], &mut self.tmp_r[..frames]);
            let lg = lyr.gain;
            for i in 0..frames {
                dst_l[i] += self.tmp_l[i] * lg;
                dst_r[i] += self.tmp_r[i] * lg;
            }
        }

        // Shared track recipe post-FX chain
        self.hpf.process(&mut dst_l[..frames], &mut dst_r[..frames]);
        self.wah.process(&mut dst_l[..frames], &mut dst_r[..frames]);
        self.lpf.process(&mut dst_l[..frames], &mut dst_r[..frames]);
        if playing && self.sidechain.enabled && (self.layers.len() == 1 || any_sc_layer) {
            self.sidechain
                .process(&mut dst_l[..frames], &mut dst_r[..frames], kick_l, kick_r);
        }
        // Preserve true stereo hall reverb on melodic stems (fold dry core to mono BEFORE reverb if mono_out,
        // only forcing post-reverb mono on bass tracks so sub-100 Hz stays mono!).
        let is_bass_trk = self.track_key.to_lowercase().contains("bass");
        if self.mono_out && !is_bass_trk {
            for i in 0..frames {
                let m = 0.5 * (dst_l[i] + dst_r[i]);
                dst_l[i] = m;
                dst_r[i] = m;
            }
        }
        if !bypass_reverb && self.room_wet > 0.005 {
            let rw = self.room_wet.clamp(0.0, 0.85);
            for i in 0..frames {
                self.rev_l[i] = dst_l[i] * rw;
                self.rev_r[i] = dst_r[i] * rw;
            }
            self.room_reverb.process_add(
                &self.rev_l[..frames],
                &self.rev_r[..frames],
                &mut dst_l[..frames],
                &mut dst_r[..frames],
            );
        }

        let g = self.gain_scale;
        if self.mono_out && (is_bass_trk || bypass_reverb || self.room_wet <= 0.005) {
            for i in 0..frames {
                let m = (0.5 * (dst_l[i] + dst_r[i]) * g).clamp(-1.5, 1.5);
                dst_l[i] = m;
                dst_r[i] = m;
            }
        } else {
            for i in 0..frames {
                dst_l[i] = (dst_l[i] * g).clamp(-1.5, 1.5);
                dst_r[i] = (dst_r[i] * g).clamp(-1.5, 1.5);
            }
        }
    }
}

// =============================================================================
// 6. Real-Time Preview Voices & AudioRenderState (Owned by Audio Thread)
// =============================================================================
struct PreviewVoice {
    l: Vec<f32>,
    r: Vec<f32>,
    pos: usize,
    gain: f32,
}

fn synth_preview_tone(sr: u32, pitch: u8, dur_s: f64, vel: u8) -> (Vec<f32>, Vec<f32>) {
    let d = dur_s.clamp(0.06, 2.5) as f32;
    let srf = sr as f32;
    let n = ((d + 0.08) * srf) as usize;
    let freq = 440.0f32 * 2.0f32.powf((pitch as f32 - 69.0) / 12.0);
    let atk = ((0.008 * srf) as usize).max(16).min(n);
    let rel = ((0.06 * srf) as usize).min(n);
    let amp = 0.28 * ((vel as f32) / 127.0).max(0.15);
    let mut l = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f32) / srf;
        let ph = 2.0 * std::f32::consts::PI * freq * t;
        let sig = if pitch < 52 {
            0.62 * ph.sin() + 0.28 * (2.0 * ph).sin() + 0.10 * (3.0 * ph).sin()
        } else {
            0.65 * ph.sin() + 0.25 * (2.0 * ph).sin() + 0.10 * (3.0 * ph).sin()
        };
        let mut env = (-2.2 * t / d.max(0.15)).exp();
        if i < atk {
            env *= (i as f32) / (atk as f32);
        }
        if i >= n - rel && rel > 0 {
            env *= ((n - i) as f32) / (rel as f32);
        }
        l.push(sig * env * amp);
    }
    let r = l.clone();
    (l, r)
}

struct OrigDelayRing {
    l: Vec<f32>,
    r: Vec<f32>,
    w: usize,
}

impl OrigDelayRing {
    fn new(sr: u32) -> Self {
        let len = ((0.125 * sr as f32) as usize).max(1024);
        Self {
            l: vec![0.0; len],
            r: vec![0.0; len],
            w: 0,
        }
    }

    fn process(&mut self, l: &mut [f32], r: &mut [f32], delay_samp: usize) {
        let n = l.len().min(r.len());
        let rlen = self.l.len();
        let d = delay_samp.min(rlen.saturating_sub(n + 2));
        let w0 = self.w;
        for i in 0..n {
            let wi = (w0 + i) % rlen;
            self.l[wi] = l[i];
            self.r[wi] = r[i];
        }
        if d > 0 {
            for i in 0..n {
                let ri = (w0 + i + rlen - d) % rlen;
                l[i] = self.l[ri];
                r[i] = self.r[ri];
            }
        }
        self.w = (w0 + n) % rlen;
    }
}

#[allow(dead_code)]
pub struct InstalledSong {
    pub slug: String,
    pub bpm: f64,
    pub duration_s: f64,
    pub track_order: Vec<String>,
    pub buffers_rendered: HashMap<String, Arc<PackedStereo>>,
    pub buffers_wet: HashMap<String, Arc<PackedStereo>>,
    pub buffers_dry: HashMap<String, Arc<PackedStereo>>,
    pub mix_master: Option<Arc<PackedStereo>>,
    pub mix_orig: Option<Arc<PackedStereo>>,
    pub master_bus_gain: f32,
    pub rms_rendered: HashMap<String, f32>,
    pub rms_wet: HashMap<String, f32>,
    pub live_drums: HashMap<String, LiveDrumTrack>,
    pub live_vsts: HashMap<String, LiveVstTrack>,
    pub drum_bank: Option<Arc<DrumBank>>,
    pub sfz_kit: Option<Arc<SfzKit>>,
    pub channel_fx: HashMap<String, ChannelStripFx>,
    pub clips: HashMap<String, Vec<ClipSpec>>,
}

pub enum EngineCmd {
    Play { offset_s: Option<f64> },
    Stop,
    Seek { time_s: f64 },
    Config(ConfigPatch),
    InstallSong(Box<InstalledSong>),
    ClearSongForReload(Sender<()>),
    SwapLiveMidi {
        track_key: String,
        notes: Vec<NoteItem>,
        reply: Sender<bool>,
    },
    SwapLiveMidiFull {
        track_key: String,
        midi: MidiTrackData,
        reply: Sender<bool>,
    },
    RenderClip {
        track_key: String,
        midi_override: Option<MidiTrackData>,
        param_automation_override: Option<serde_json::Map<String, serde_json::Value>>,
        cc_automation_override: Option<serde_json::Map<String, serde_json::Value>>,
        t_start: f64,
        t_end: f64,
        reply: Sender<Option<(u32, Vec<f32>, Vec<f32>)>>,
    },
    SetVstParam {
        track_key: String,
        param: String,
        value: serde_json::Value,
        reply: Sender<bool>,
    },
    SetVstAutomation {
        track_key: String,
        param_automation: Option<serde_json::Map<String, serde_json::Value>>,
        cc_automation: Option<serde_json::Map<String, serde_json::Value>>,
        reply: Sender<(bool, usize, usize)>,
    },
    PreviewNote {
        track_key: Option<String>,
        pitch: u8,
        velocity: u8,
        dur_s: f64,
        is_drum: bool,
    },
    PreviewSlice {
        source: String,
        stem: String,
        start_s: f64,
        dur_s: f64,
        pad_pre: f64,
        pad_post: f64,
        gain_db: f32,
        reply: Sender<f64>,
    },
    PreviewSequence {
        #[allow(dead_code)]
        track_key: String,
        notes: Vec<NoteItem>,
        is_drum: bool,
        reply: Sender<f64>,
    },
    StopPreview,
    ReloadTrackBuffer {
        source: String,
        track_key: String,
        buf: Arc<PackedStereo>,
    },
}

pub struct AudioRenderState {
    sr: u32,
    bpm: f64,
    duration_s: f64,
    is_playing: bool,
    play_sample: usize,
    heard_time_s: f64,
    hw_latency_s: f64,
    av_sync_ms: f64,
    left_lvl: f32,
    right_lvl: f32,
    callback_ms_ema: f64,
    cpu_pct_ema: f64,

    source_mode: String,
    monitor_mode: String,
    split_auto_match: bool,
    master_bus_enabled: bool,
    master_bus_gain: f32,
    left_ear_vol: f32,
    right_ear_vol: f32,
    left_ear_mute: bool,
    right_ear_mute: bool,

    loop_enabled: bool,
    loop_start_s: Option<f64>,
    loop_end_s: Option<f64>,

    track_order: Vec<String>,
    track_state: HashMap<String, TrackMixState>,
    clips: HashMap<String, Vec<ClipSpec>>,
    strips: HashMap<String, ChannelStrip>,
    orig_delays: HashMap<String, OrigDelayRing>,
    reverb_main: StereoReverb,
    reverb_ear: StereoReverb,
    master_bus_main: MasterBusProcessor,
    master_bus_ear_r: MasterBusProcessor,
    master_bus_ear_o: MasterBusProcessor,

    buffers_rendered: HashMap<String, Arc<PackedStereo>>,
    buffers_wet: HashMap<String, Arc<PackedStereo>>,
    buffers_dry: HashMap<String, Arc<PackedStereo>>,
    mix_master: Option<Arc<PackedStereo>>,
    mix_orig: Option<Arc<PackedStereo>>,
    rms_rendered: HashMap<String, f32>,
    rms_wet: HashMap<String, f32>,

    live_drums: HashMap<String, LiveDrumTrack>,
    live_vsts: HashMap<String, LiveVstTrack>,
    drum_bank: Option<Arc<DrumBank>>,
    sfz_kit: Option<Arc<SfzKit>>,
    preview_voices: Vec<PreviewVoice>,

    // Zero-allocation audio block scratch buffers (size MAX_VST_BLOCK)
    mix_l: Vec<f32>,
    mix_r: Vec<f32>,
    rend_bus_l: Vec<f32>,
    rend_bus_r: Vec<f32>,
    orig_bus_l: Vec<f32>,
    orig_bus_r: Vec<f32>,
    rev_send_main_l: Vec<f32>,
    rev_send_main_r: Vec<f32>,
    rev_send_ear_l: Vec<f32>,
    rev_send_ear_r: Vec<f32>,
    trk_l: Vec<f32>,
    trk_r: Vec<f32>,
    orig_l: Vec<f32>,
    orig_r: Vec<f32>,
    kick_sc_l: Vec<f32>,
    kick_sc_r: Vec<f32>,
    spans_buf: Vec<(usize, usize, usize)>,

    cmd_rx: Receiver<EngineCmd>,
    telemetry: Arc<AtomicTelemetry>,
}

impl AudioRenderState {
    fn new(sr: u32, cmd_rx: Receiver<EngineCmd>, telemetry: Arc<AtomicTelemetry>) -> Self {
        Self {
            sr,
            bpm: 115.0,
            duration_s: 1.0,
            is_playing: false,
            play_sample: 0,
            heard_time_s: 0.0,
            hw_latency_s: (MAX_VST_BLOCK as f64) / (sr.max(1) as f64),
            av_sync_ms: 0.0,
            left_lvl: 0.0,
            right_lvl: 0.0,
            callback_ms_ema: 0.0,
            cpu_pct_ema: 0.0,

            source_mode: "rendered".to_string(),
            monitor_mode: "stereo".to_string(),
            split_auto_match: true,
            master_bus_enabled: true,
            master_bus_gain: 1.0,
            left_ear_vol: 1.0,
            right_ear_vol: 1.0,
            left_ear_mute: false,
            right_ear_mute: false,

            loop_enabled: false,
            loop_start_s: None,
            loop_end_s: None,

            track_order: Vec::new(),
            track_state: HashMap::new(),
            clips: HashMap::new(),
            strips: HashMap::new(),
            orig_delays: HashMap::new(),
            reverb_main: StereoReverb::new(sr as f32),
            reverb_ear: StereoReverb::new(sr as f32),
            master_bus_main: MasterBusProcessor::new(sr as f32),
            master_bus_ear_r: MasterBusProcessor::new(sr as f32),
            master_bus_ear_o: MasterBusProcessor::new(sr as f32),

            buffers_rendered: HashMap::new(),
            buffers_wet: HashMap::new(),
            buffers_dry: HashMap::new(),
            mix_master: None,
            mix_orig: None,
            rms_rendered: HashMap::new(),
            rms_wet: HashMap::new(),

            live_drums: HashMap::new(),
            live_vsts: HashMap::new(),
            drum_bank: None,
            sfz_kit: None,
            preview_voices: Vec::new(),

            mix_l: vec![0.0; MAX_VST_BLOCK],
            mix_r: vec![0.0; MAX_VST_BLOCK],
            rend_bus_l: vec![0.0; MAX_VST_BLOCK],
            rend_bus_r: vec![0.0; MAX_VST_BLOCK],
            orig_bus_l: vec![0.0; MAX_VST_BLOCK],
            orig_bus_r: vec![0.0; MAX_VST_BLOCK],
            rev_send_main_l: vec![0.0; MAX_VST_BLOCK],
            rev_send_main_r: vec![0.0; MAX_VST_BLOCK],
            rev_send_ear_l: vec![0.0; MAX_VST_BLOCK],
            rev_send_ear_r: vec![0.0; MAX_VST_BLOCK],
            trk_l: vec![0.0; MAX_VST_BLOCK],
            trk_r: vec![0.0; MAX_VST_BLOCK],
            orig_l: vec![0.0; MAX_VST_BLOCK],
            orig_r: vec![0.0; MAX_VST_BLOCK],
            kick_sc_l: vec![0.0; MAX_VST_BLOCK],
            kick_sc_r: vec![0.0; MAX_VST_BLOCK],
            spans_buf: Vec::with_capacity(16),

            cmd_rx,
            telemetry,
        }
    }

    fn silence_live_instruments(&mut self) {
        for ld in self.live_drums.values_mut() {
            ld.reset_voices();
            ld.reset_fx();
        }
        for lv in self.live_vsts.values_mut() {
            lv.all_notes_off();
            lv.reset_fx();
        }
        for st in self.strips.values_mut() {
            st.reset_state();
        }
        self.master_bus_main.reset();
        self.master_bus_ear_r.reset();
        self.master_bus_ear_o.reset();
    }

    fn drain_commands(&mut self) {
        while let Ok(cmd) = self.cmd_rx.try_recv() {
            match cmd {
                EngineCmd::Play { offset_s } => {
                    if let Some(off) = offset_s {
                        let mut pos = off.clamp(0.0, (self.duration_s - 0.05).max(0.0));
                        if self.loop_enabled {
                            if let (Some(ls), Some(le)) = (self.loop_start_s, self.loop_end_s) {
                                if le > ls + 0.05 && (pos < ls || pos >= le - 0.02) {
                                    pos = ls;
                                }
                            }
                        }
                        self.play_sample = (pos * self.sr as f64).round() as usize;
                        self.heard_time_s = pos;
                    }
                    self.silence_live_instruments();
                    self.is_playing = true;
                    self.telemetry.playing.store(true, Ordering::Relaxed);
                    self.telemetry
                        .pos_s_bits
                        .store(self.heard_time_s.to_bits(), Ordering::Relaxed);
                }
                EngineCmd::Stop => {
                    self.is_playing = false;
                    self.play_sample = (self.heard_time_s.max(0.0) * self.sr as f64).round() as usize;
                    self.silence_live_instruments();
                    self.left_lvl = 0.0;
                    self.right_lvl = 0.0;
                    self.telemetry.playing.store(false, Ordering::Relaxed);
                    self.telemetry.left_lvl_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
                    self.telemetry.right_lvl_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
                    self.telemetry.rms_l_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
                    self.telemetry.rms_r_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
                    self.telemetry.peak_l_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
                    self.telemetry.peak_r_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
                }
                EngineCmd::Seek { time_s } => {
                    let clamped = time_s.clamp(0.0, self.duration_s.max(0.0));
                    self.play_sample = (clamped * self.sr as f64).round() as usize;
                    self.heard_time_s = clamped;
                    self.silence_live_instruments();
                    self.telemetry
                        .pos_s_bits
                        .store(clamped.to_bits(), Ordering::Relaxed);
                }
                EngineCmd::Config(cfg) => {
                    if let Some(m) = cfg.source_mode {
                        self.source_mode = m;
                    } else if let Some(ab) = cfg.ab_mode {
                        self.source_mode = match ab.as_str() {
                            "orig" | "wet" => "wet".to_string(),
                            "master" | "rendered" => "rendered".to_string(),
                            other => other.to_string(),
                        };
                    }
                    if let Some(m) = cfg.monitor_mode {
                        self.monitor_mode = m;
                    }
                    if let Some(v) = cfg.split_auto_match {
                        self.split_auto_match = v;
                    }
                    if let Some(v) = cfg.master_bus {
                        if v != self.master_bus_enabled {
                            self.master_bus_main.reset();
                            self.master_bus_ear_r.reset();
                            self.master_bus_ear_o.reset();
                        }
                        self.master_bus_enabled = v;
                    }
                    if let Some(v) = cfg.left_ear_vol {
                        self.left_ear_vol = v.clamp(0.0, 2.5);
                    }
                    if let Some(v) = cfg.right_ear_vol {
                        self.right_ear_vol = v.clamp(0.0, 2.5);
                    }
                    if let Some(v) = cfg.left_ear_mute {
                        self.left_ear_mute = v;
                    }
                    if let Some(v) = cfg.right_ear_mute {
                        self.right_ear_mute = v;
                    }
                    if let Some(v) = cfg.loop_enabled {
                        self.loop_enabled = v;
                    }
                    if let Some(v) = cfg.loop_start {
                        self.loop_start_s = v;
                    }
                    if let Some(v) = cfg.loop_end {
                        self.loop_end_s = v;
                    }
                    if let Some(v) = cfg.av_sync_ms {
                        self.av_sync_ms = v;
                    }
                    if let Some(d) = cfg.duration_s {
                        if d > 0.5 {
                            self.duration_s = d;
                            self.telemetry.duration_s_bits.store(d.to_bits(), Ordering::Relaxed);
                        }
                    }
                    if let Some(ts_map) = cfg.track_state {
                        for (tk, ts) in ts_map {
                            self.track_state.insert(tk, ts);
                        }
                    }
                    if let Some(fx_map) = cfg.channel_fx {
                        for (tk, fx) in fx_map {
                            let strip = self
                                .strips
                                .entry(tk)
                                .or_insert_with(|| ChannelStrip::new(self.sr as f32));
                            strip.update_fx(fx);
                        }
                    }
                    if let Some(cl_map) = cfg.clips {
                        for (tk, cl) in cl_map {
                            self.clips.insert(tk, cl);
                        }
                    }
                }
                EngineCmd::ClearSongForReload(ack) => {
                    self.is_playing = false;
                    self.telemetry.playing.store(false, Ordering::Relaxed);
                    self.live_vsts.clear();
                    self.live_drums.clear();
                    self.sfz_kit = None;
                    self.buffers_rendered.clear();
                    self.buffers_wet.clear();
                    self.buffers_dry.clear();
                    self.mix_master = None;
                    self.mix_orig = None;
                    self.preview_voices.clear();
                    let _ = ack.send(());
                }
                EngineCmd::InstallSong(song) => {
                    self.is_playing = false;
                    self.play_sample = 0;
                    self.heard_time_s = 0.0;
                    self.bpm = song.bpm;
                    self.duration_s = song.duration_s.max(1.0);
                    self.track_order = song.track_order;
                    self.buffers_rendered = song.buffers_rendered;
                    self.buffers_wet = song.buffers_wet;
                    self.buffers_dry = song.buffers_dry;
                    self.mix_master = song.mix_master;
                    self.mix_orig = song.mix_orig;
                    self.master_bus_gain = song.master_bus_gain;
                    self.rms_rendered = song.rms_rendered;
                    self.rms_wet = song.rms_wet;
                    self.live_drums = song.live_drums;
                    self.live_vsts = song.live_vsts;
                    self.drum_bank = song.drum_bank;
                    self.sfz_kit = song.sfz_kit;
                    self.preview_voices.clear();
                    self.orig_delays.clear();
                    self.reverb_main.reset();
                    self.reverb_ear.reset();
                    self.master_bus_main.reset();
                    self.master_bus_ear_r.reset();
                    self.master_bus_ear_o.reset();

                    self.strips.clear();
                    self.track_state.clear();
                    self.clips.clear();
                    for tk in &self.track_order {
                        let mut st = ChannelStrip::new(self.sr as f32);
                        if let Some(fx) = song.channel_fx.get(tk) {
                            st.update_fx(fx.clone());
                        }
                        self.strips.insert(tk.clone(), st);
                        self.track_state.insert(tk.clone(), TrackMixState::default());
                        if let Some(cl) = song.clips.get(tk) {
                            if !cl.is_empty() {
                                self.clips.insert(tk.clone(), cl.clone());
                                continue;
                            }
                        }
                        self.clips.insert(
                            tk.clone(),
                            vec![ClipSpec {
                                id: "c1".into(),
                                start: 0.0,
                                offset: 0.0,
                                dur: self.duration_s,
                                muted: false,
                            }],
                        );
                    }
                    self.telemetry.playing.store(false, Ordering::Relaxed);
                    self.telemetry.pos_s_bits.store(0.0f64.to_bits(), Ordering::Relaxed);
                    self.telemetry
                        .duration_s_bits
                        .store(self.duration_s.to_bits(), Ordering::Relaxed);
                }
                EngineCmd::SwapLiveMidi {
                    track_key,
                    notes,
                    reply,
                } => {
                    let ok = if let Some(ld) = self.live_drums.get_mut(&track_key) {
                        ld.set_notes_seconds(&notes);
                        true
                    } else if let Some(lv) = self.live_vsts.get_mut(&track_key) {
                        lv.swap_notes(&notes);
                        true
                    } else {
                        false
                    };
                    let _ = reply.send(ok);
                }
                EngineCmd::SwapLiveMidiFull {
                    track_key,
                    midi,
                    reply,
                } => {
                    let ok = if let Some(ld) = self.live_drums.get_mut(&track_key) {
                        ld.set_notes_seconds(&midi.notes);
                        true
                    } else if let Some(lv) = self.live_vsts.get_mut(&track_key) {
                        lv.swap_midi_full(&midi);
                        true
                    } else {
                        false
                    };
                    let _ = reply.send(ok);
                }
                EngineCmd::RenderClip {
                    track_key,
                    midi_override,
                    param_automation_override,
                    cc_automation_override,
                    t_start,
                    t_end,
                    reply,
                } => {
                    if self.is_playing {
                        let _ = reply.send(None);
                        continue;
                    }
                    let sr = self.sr;
                    let (i0, total_frames) = compute_render_clip_bounds(sr, t_start, t_end);
                    let mut out_l = vec![0.0f32; total_frames];
                    let mut out_r = vec![0.0f32; total_frames];
                    let mut blk_l = [0.0f32; MAX_VST_BLOCK];
                    let mut blk_r = [0.0f32; MAX_VST_BLOCK];
                    let mut k_l = [0.0f32; MAX_VST_BLOCK];
                    let mut k_r = [0.0f32; MAX_VST_BLOCK];
                    let zero_k = [0.0f32; MAX_VST_BLOCK];

                    let need_sc = self.live_vsts.get(&track_key).map(|lv| lv.sidechain.enabled).unwrap_or(false);
                    let kick_key_opt = if need_sc {
                        self.track_order.iter().find(|k| k.contains("kick")).cloned()
                    } else {
                        None
                    };

                    // Pre-render full kick sidechain signal for [i0..i0+total_frames] if needed
                    let (kick_full_l, kick_full_r) = if let Some(ref kk) = kick_key_opt {
                        let mut kl_all = vec![0.0f32; total_frames];
                        let mut kr_all = vec![0.0f32; total_frames];
                        if let Some(ld) = self.live_drums.get_mut(kk) {
                            let mut pos = 0usize;
                            while pos < total_frames {
                                let n = (total_frames - pos).min(MAX_VST_BLOCK);
                                let sp = [(0usize, i0 + pos, n)];
                                k_l[..n].fill(0.0);
                                k_r[..n].fill(0.0);
                                ld.render_block(&sp, &mut k_l[..n], &mut k_r[..n]);
                                kl_all[pos..pos + n].copy_from_slice(&k_l[..n]);
                                kr_all[pos..pos + n].copy_from_slice(&k_r[..n]);
                                pos += n;
                            }
                        } else if let Some(b) = self.buffers_rendered.get(kk).or_else(|| self.buffers_wet.get(kk)) {
                            let sp = [(0usize, i0, total_frames)];
                            Self::read_buf_spans(Some(b), &sp, &mut kl_all, &mut kr_all);
                        }
                        (Some(kl_all), Some(kr_all))
                    } else {
                        (None, None)
                    };

                    let rendered_ok = if let Some(lv) = self.live_vsts.get_mut(&track_key) {
                        let saved_layers = if let Some(ref md) = midi_override {
                            let mut old_l = Vec::with_capacity(lv.layers.len());
                            for lyr in &mut lv.layers {
                                let new_n = lyr.build_note_schedule(&md.notes, sr);
                                let new_p = lyr.build_param_schedule(md, sr);
                                old_l.push((
                                    std::mem::replace(&mut lyr.note_events, new_n),
                                    std::mem::replace(&mut lyr.param_events, new_p),
                                ));
                            }
                            Some(old_l)
                        } else {
                            None
                        };
                        let saved_auto = if param_automation_override.is_some() || cc_automation_override.is_some() {
                            let mut old_a = Vec::with_capacity(lv.layers.len());
                            for lyr in &mut lv.layers {
                                let old_pa = if let Some(ref pa_map) = param_automation_override {
                                    let new_pa = lyr.vst.parse_param_automation(pa_map);
                                    Some(std::mem::replace(&mut lyr.param_automation, new_pa))
                                } else {
                                    None
                                };
                                let old_ca = if let Some(ref ca_map) = cc_automation_override {
                                    let new_ca = lyr.vst.parse_cc_automation(ca_map);
                                    Some(std::mem::replace(&mut lyr.cc_automation, new_ca))
                                } else {
                                    None
                                };
                                old_a.push((old_pa, old_ca));
                            }
                            Some(old_a)
                        } else {
                            None
                        };
                        lv.all_notes_off();
                        lv.reset_fx();
                        // Flush 4 silent blocks to settle VST3 voices
                        for _ in 0..4 {
                            lv.render_block(&[], &mut blk_l, &mut blk_r, &zero_k, &zero_k, self.bpm, false, false);
                        }
                        let mut pos = 0usize;
                        while pos < total_frames {
                            let n = (total_frames - pos).min(MAX_VST_BLOCK);
                            let spans = [(0usize, i0 + pos, n)];
                            let (kl_slice, kr_slice): (&[f32], &[f32]) =
                                if let (Some(fl), Some(fr)) = (&kick_full_l, &kick_full_r) {
                                    (&fl[pos..pos + n], &fr[pos..pos + n])
                                } else {
                                    (&zero_k[..n], &zero_k[..n])
                                };
                            lv.render_block(
                                &spans,
                                &mut blk_l[..n],
                                &mut blk_r[..n],
                                kl_slice,
                                kr_slice,
                                self.bpm,
                                true,
                                false,
                            );
                            out_l[pos..pos + n].copy_from_slice(&blk_l[..n]);
                            out_r[pos..pos + n].copy_from_slice(&blk_r[..n]);
                            pos += n;
                        }
                        lv.all_notes_off();
                        lv.reset_fx();
                        if let Some(old_a) = saved_auto {
                            for (lyr, (old_pa, old_ca)) in lv.layers.iter_mut().zip(old_a.into_iter()) {
                                if let Some(pa) = old_pa {
                                    lyr.param_automation = pa;
                                }
                                if let Some(ca) = old_ca {
                                    lyr.cc_automation = ca;
                                }
                                lyr.reset_automation_state();
                            }
                        }
                        if let Some(old_l) = saved_layers {
                            for (lyr, (old_n, old_p)) in lv.layers.iter_mut().zip(old_l.into_iter()) {
                                lyr.note_events = old_n;
                                lyr.param_events = old_p;
                            }
                        }
                        true
                    } else if let Some(ld) = self.live_drums.get_mut(&track_key) {
                        let saved_notes = if let Some(ref md) = midi_override {
                            let old = std::mem::take(&mut ld.notes);
                            ld.set_notes_seconds(&md.notes);
                            Some(old)
                        } else {
                            None
                        };
                        ld.reset_voices();
                        ld.reset_fx();
                        let mut pos = 0usize;
                        while pos < total_frames {
                            let n = (total_frames - pos).min(MAX_VST_BLOCK);
                            let spans = [(0usize, i0 + pos, n)];
                            ld.render_block(&spans, &mut blk_l[..n], &mut blk_r[..n]);
                            out_l[pos..pos + n].copy_from_slice(&blk_l[..n]);
                            out_r[pos..pos + n].copy_from_slice(&blk_r[..n]);
                            pos += n;
                        }
                        ld.reset_voices();
                        ld.reset_fx();
                        if let Some(old) = saved_notes {
                            ld.notes = old;
                        }
                        true
                    } else {
                        false
                    };
                    if rendered_ok {
                        let _ = reply.send(Some((sr, out_l, out_r)));
                    } else {
                        let _ = reply.send(None);
                    }
                }
                EngineCmd::SetVstParam {
                    track_key,
                    param,
                    value,
                    reply,
                } => {
                    let ok = if let Some(lv) = self.live_vsts.get_mut(&track_key) {
                        lv.set_param_json(&param, &value)
                    } else {
                        false
                    };
                    let _ = reply.send(ok);
                }
                EngineCmd::SetVstAutomation {
                    track_key,
                    param_automation,
                    cc_automation,
                    reply,
                } => {
                    let res = if let Some(lv) = self.live_vsts.get_mut(&track_key) {
                        let (pc, cc) = lv.set_automation_json(
                            param_automation.as_ref(),
                            cc_automation.as_ref(),
                        );
                        (true, pc, cc)
                    } else {
                        (false, 0, 0)
                    };
                    let _ = reply.send(res);
                }
                EngineCmd::PreviewNote {
                    track_key,
                    pitch,
                    velocity,
                    dur_s,
                    is_drum,
                } => {
                    if is_drum {
                        if let Some(ref tk) = track_key {
                            if let Some(ld) = self.live_drums.get_mut(tk) {
                                ld.trigger_hit(pitch, velocity, 0);
                                continue;
                            }
                        }
                        if let Some(ref kit) = self.sfz_kit {
                            if let Some(reg) = kit.preview_region(pitch) {
                                let vnorm = (velocity.clamp(1, 127) as f32) / 127.0;
                                let g = (0.20 + 0.80 * vnorm) * reg.gain_l.max(reg.gain_r);
                                self.preview_voices.push(PreviewVoice {
                                    l: reg.sample.l.clone(),
                                    r: reg.sample.r.clone(),
                                    pos: 0,
                                    gain: g.min(1.5),
                                });
                                continue;
                            }
                        }
                        if let Some(ref bank) = self.drum_bank {
                            if let Some(samp) = bank.preview.get(&pitch) {
                                let g = ((velocity as f32 / 127.0).powf(1.5)).max(0.15);
                                self.preview_voices.push(PreviewVoice {
                                    l: samp.l.clone(),
                                    r: samp.r.clone(),
                                    pos: 0,
                                    gain: g,
                                });
                                continue;
                            }
                        }
                    } else if let Some(ref tk) = track_key {
                        if let Some(lv) = self.live_vsts.get_mut(tk) {
                            lv.trigger_preview_note(pitch, velocity, dur_s);
                            continue;
                        }
                    }
                    let (l, r) = synth_preview_tone(self.sr, pitch, dur_s, velocity);
                    self.preview_voices.push(PreviewVoice {
                        l,
                        r,
                        pos: 0,
                        gain: 1.0,
                    });
                }
                EngineCmd::PreviewSlice {
                    source,
                    stem,
                    start_s,
                    dur_s,
                    pad_pre,
                    pad_post,
                    gain_db,
                    reply,
                } => {
                    let buf_opt = match source.as_str() {
                        "rendered" => self.buffers_rendered.get(&stem).or_else(|| self.buffers_wet.get(&stem)),
                        "wet" => self.buffers_wet.get(&stem).or_else(|| self.buffers_rendered.get(&stem)),
                        "dry" => self.buffers_dry.get(&stem).or_else(|| self.buffers_wet.get(&stem)),
                        "mix_master" => self.mix_master.as_ref(),
                        "mix_orig" => self.mix_orig.as_ref(),
                        _ => self.buffers_wet.get(&stem),
                    };
                    if let Some(buf) = buf_opt {
                        let srf = self.sr as f64;
                        let i0 = ((start_s - pad_pre).max(0.0) * srf).round() as usize;
                        let i1 = ((start_s + dur_s + pad_post).max(0.0) * srf).round() as usize;
                        let (mut l, mut r) = buf.extract_f32_slice(i0, i1);
                        if l.len() > 16 {
                            let fn_len = ((0.008 * srf) as usize).min(l.len() / 4);
                            if fn_len > 2 {
                                for k in 0..fn_len {
                                    let ramp = (k as f32) / (fn_len as f32);
                                    l[k] *= ramp;
                                    r[k] *= ramp;
                                    let tail = l.len() - 1 - k;
                                    l[tail] *= ramp;
                                    r[tail] *= ramp;
                                }
                            }
                            let dur_out = (l.len() as f64) / srf;
                            let g = 10.0f32.powf(gain_db / 20.0);
                            self.preview_voices.push(PreviewVoice {
                                l,
                                r,
                                pos: 0,
                                gain: g,
                            });
                            let _ = reply.send(dur_out);
                        } else {
                            let _ = reply.send(0.0);
                        }
                    } else {
                        let _ = reply.send(0.0);
                    }
                }
                EngineCmd::PreviewSequence {
                    track_key: _,
                    notes,
                    is_drum,
                    reply,
                } => {
                    if notes.is_empty() {
                        let _ = reply.send(0.0);
                        continue;
                    }
                    let base_t = notes.iter().map(|n| n.start_s).fold(f64::INFINITY, f64::min);
                    let end_t = notes
                        .iter()
                        .map(|n| n.end_s.max(n.start_s + 0.25))
                        .fold(base_t, f64::max);
                    let srf = self.sr as f64;
                    let tot_n = (((end_t - base_t + 0.65) * srf) as usize).max(512);
                    let mut out_l = vec![0.0f32; tot_n];
                    let mut out_r = vec![0.0f32; tot_n];
                    for n in &notes {
                        let i0 = ((n.start_s - base_t).max(0.0) * srf).round() as usize;
                        if is_drum {
                            if let Some(ref kit) = self.sfz_kit {
                                let mut rr_tmp = HashMap::new();
                                if let Some(reg) = kit.select_region(n.pitch, n.velocity, &mut rr_tmp) {
                                    let vnorm = (n.velocity.clamp(1, 127) as f32) / 127.0;
                                    let vg = 0.20 + 0.80 * vnorm;
                                    let gl = reg.gain_l * vg;
                                    let gr = reg.gain_r * vg;
                                    let ln = reg.sample.l.len().min(tot_n.saturating_sub(i0));
                                    for k in 0..ln {
                                        out_l[i0 + k] += reg.sample.l[k] * gl;
                                        out_r[i0 + k] += reg.sample.r[k] * gr;
                                    }
                                }
                            } else if let Some(ref bank) = self.drum_bank {
                                if let Some(samp) = bank.preview.get(&n.pitch) {
                                    let g = ((n.velocity as f32 / 127.0).powf(1.5)).max(0.15);
                                    let ln = samp.l.len().min(tot_n.saturating_sub(i0));
                                    for k in 0..ln {
                                        out_l[i0 + k] += samp.l[k] * g;
                                        out_r[i0 + k] += samp.r[k] * g;
                                    }
                                }
                            }
                        } else {
                            let dur = (n.end_s - n.start_s).max(0.12);
                            let (sl, sr_v) = synth_preview_tone(self.sr, n.pitch, dur, n.velocity);
                            let ln = sl.len().min(tot_n.saturating_sub(i0));
                            for k in 0..ln {
                                out_l[i0 + k] += sl[k];
                                out_r[i0 + k] += sr_v[k];
                            }
                        }
                    }
                    let dur_out = (tot_n as f64) / srf;
                    self.preview_voices.push(PreviewVoice {
                        l: out_l,
                        r: out_r,
                        pos: 0,
                        gain: 1.0,
                    });
                    let _ = reply.send(dur_out);
                }
                EngineCmd::StopPreview => {
                    self.preview_voices.clear();
                    self.silence_live_instruments();
                }
                EngineCmd::ReloadTrackBuffer {
                    source,
                    track_key,
                    buf,
                } => {
                    let rms = buf.rms;
                    if source == "wet" {
                        self.rms_wet.insert(track_key.clone(), rms);
                        self.buffers_wet.insert(track_key, buf);
                    } else if source == "mix_master" {
                        self.mix_master = Some(buf);
                        if let (Some(mm), Some(mo)) = (self.mix_master.as_ref(), self.mix_orig.as_ref()) {
                            if mo.rms > 1e-4 {
                                self.master_bus_gain = (mm.rms / mo.rms).clamp(1.0, 4.0);
                            }
                        }
                    } else if source == "mix_orig" {
                        self.mix_orig = Some(buf);
                        if let (Some(mm), Some(mo)) = (self.mix_master.as_ref(), self.mix_orig.as_ref()) {
                            if mo.rms > 1e-4 {
                                self.master_bus_gain = (mm.rms / mo.rms).clamp(1.0, 4.0);
                            }
                        }
                    } else {
                        self.rms_rendered.insert(track_key.clone(), rms);
                        self.buffers_rendered.insert(track_key, buf);
                    }
                }
            }
        }
    }

    fn compute_clip_spans(&mut self, tk: &str, blk_start: usize, frames: usize) {
        self.spans_buf.clear();
        let Some(clist) = self.clips.get(tk) else {
            self.spans_buf.push((0, blk_start, frames));
            return;
        };
        if clist.is_empty() {
            self.spans_buf.push((0, blk_start, frames));
            return;
        }
        let srf = self.sr as f64;
        let blk_end = blk_start + frames;
        for c in clist {
            if c.muted {
                continue;
            }
            let cs = (c.start.max(0.0) * srf).round() as usize;
            let co = (c.offset.max(0.0) * srf).round() as usize;
            let cd = (c.dur.max(0.0) * srf).round() as usize;
            let ce = cs + cd;
            let ov0 = blk_start.max(cs);
            let ov1 = blk_end.min(ce);
            if ov1 <= ov0 {
                continue;
            }
            let dst_off = ov0 - blk_start;
            let src_start = co + (ov0 - cs);
            let take = ov1 - ov0;
            self.spans_buf.push((dst_off, src_start, take));
        }
    }

    fn read_buf_spans(buf: Option<&Arc<PackedStereo>>, spans: &[(usize, usize, usize)], dst_l: &mut [f32], dst_r: &mut [f32]) {
        let frames = dst_l.len().min(dst_r.len());
        dst_l[..frames].fill(0.0);
        dst_r[..frames].fill(0.0);
        let Some(b) = buf else {
            return;
        };
        for &(dst_off, src_start, take) in spans {
            b.add_range(src_start, dst_off, take, &mut dst_l[..frames], &mut dst_r[..frames]);
        }
    }

    fn render_chunk(&mut self, out_interleaved: &mut [f32], out_channels: usize) {
        let frames = (out_interleaved.len() / out_channels).min(MAX_VST_BLOCK);
        if frames == 0 {
            return;
        }

        self.mix_l[..frames].fill(0.0);
        self.mix_r[..frames].fill(0.0);

        // Compute base pocket delay (40ms only if any active track has negative delay_ms < -0.25)
        let mut base_delay_samp = 0usize;
        for st in self.strips.values() {
            if !st.fx.bypass && st.fx.delay_ms < -0.25 {
                base_delay_samp = ((0.040 * self.sr as f64).round()) as usize;
                break;
            }
        }

        let mut playing = self.is_playing;
        let mut blk_start = self.play_sample;

        if playing {
            let dur_samp = ((self.duration_s * self.sr as f64).round() as usize).max(frames);
            if self.loop_enabled {
                if let (Some(ls), Some(le)) = (self.loop_start_s, self.loop_end_s) {
                    if le > ls + 0.05 {
                        let l_end = (le * self.sr as f64).round() as usize;
                        if blk_start >= l_end {
                            blk_start = (ls.max(0.0) * self.sr as f64).round() as usize;
                            self.play_sample = blk_start;
                            self.silence_live_instruments();
                        }
                    }
                }
            }
            if blk_start >= dur_samp {
                self.is_playing = false;
                self.play_sample = 0;
                self.heard_time_s = 0.0;
                self.silence_live_instruments();
                self.telemetry.playing.store(false, Ordering::Relaxed);
                self.telemetry.pos_s_bits.store(0.0f64.to_bits(), Ordering::Relaxed);
                playing = false;
            }
        }

        if playing {
            let is_mix_mode = self.source_mode == "mix_master" || self.source_mode == "mix_orig";
            let is_split = self.monitor_mode == "split_rl" || self.monitor_mode == "split_lr";
            let orig_ear = if self.monitor_mode == "split_lr" { 0 } else { 1 };

            if is_mix_mode {
                let full_span = [(0usize, blk_start, frames)];
                if is_split {
                    Self::read_buf_spans(self.mix_master.as_ref(), &full_span, &mut self.trk_l[..frames], &mut self.trk_r[..frames]);
                    Self::read_buf_spans(self.mix_orig.as_ref(), &full_span, &mut self.orig_l[..frames], &mut self.orig_r[..frames]);
                    let mg = if self.split_auto_match {
                        let rm = self.mix_master.as_ref().map(|b| b.rms).unwrap_or(0.1);
                        let ro = self.mix_orig.as_ref().map(|b| b.rms).unwrap_or(0.1).max(1e-4);
                        (rm / ro).clamp(0.2, 5.0)
                    } else {
                        1.0
                    };
                    for i in 0..frames {
                        let rm = 0.5 * (self.trk_l[i] + self.trk_r[i]);
                        let om = 0.5 * (self.orig_l[i] + self.orig_r[i]) * mg;
                        if orig_ear == 0 {
                            self.mix_l[i] += om;
                            self.mix_r[i] += rm;
                        } else {
                            self.mix_l[i] += rm;
                            self.mix_r[i] += om;
                        }
                    }
                } else {
                    let b = if self.source_mode == "mix_orig" {
                        self.mix_orig.as_ref()
                    } else {
                        self.mix_master.as_ref()
                    };
                    Self::read_buf_spans(b, &full_span, &mut self.mix_l[..frames], &mut self.mix_r[..frames]);
                    // Loudness-match Full Original Mix to Full Commercial Master in stereo A/B too!
                    if self.source_mode == "mix_orig" && self.split_auto_match {
                        if let (Some(mm), Some(mo)) = (self.mix_master.as_ref(), self.mix_orig.as_ref()) {
                            if mo.rms > 1e-4 && mm.rms > 1e-4 {
                                let mg = (mm.rms / mo.rms).clamp(0.25, 4.0);
                                for i in 0..frames {
                                    let mut sl = self.mix_l[i] * mg;
                                    let mut sr = self.mix_r[i] * mg;
                                    if sl.abs() > 0.88 {
                                        sl = sl.signum() * (0.88 + 0.08 * ((sl.abs() - 0.88) / 0.08).tanh());
                                    }
                                    if sr.abs() > 0.88 {
                                        sr = sr.signum() * (0.88 + 0.08 * ((sr.abs() - 0.88) / 0.08).tanh());
                                    }
                                    self.mix_l[i] = sl;
                                    self.mix_r[i] = sr;
                                }
                            }
                        }
                    }
                }
            } else {
                let any_solo = self.track_state.values().any(|ts| ts.solo);
                self.rend_bus_l[..frames].fill(0.0);
                self.rend_bus_r[..frames].fill(0.0);
                self.orig_bus_l[..frames].fill(0.0);
                self.orig_bus_r[..frames].fill(0.0);
                self.rev_send_main_l[..frames].fill(0.0);
                self.rev_send_main_r[..frames].fill(0.0);
                self.rev_send_ear_l[..frames].fill(0.0);
                self.rev_send_ear_r[..frames].fill(0.0);
                self.kick_sc_l[..frames].fill(0.0);
                self.kick_sc_r[..frames].fill(0.0);

                // Step A: Pre-render 01_kick sidechain signal if any live VST has kick_sidechain enabled!
                let need_kick_sc = self.live_vsts.values().any(|lv| lv.sidechain.enabled);
                let mut kick_rendered_cached = false;
                if need_kick_sc {
                    let kick_key = self
                        .track_order
                        .iter()
                        .find(|k| k.contains("kick"))
                        .cloned();
                    if let Some(kk) = kick_key {
                        self.compute_clip_spans(&kk, blk_start, frames);
                        if let Some(ld) = self.live_drums.get_mut(&kk) {
                            ld.render_block(&self.spans_buf, &mut self.kick_sc_l[..frames], &mut self.kick_sc_r[..frames]);
                            kick_rendered_cached = true;
                        } else if let Some(b) = self.buffers_rendered.get(&kk).or_else(|| self.buffers_wet.get(&kk)) {
                            Self::read_buf_spans(Some(b), &self.spans_buf, &mut self.kick_sc_l[..frames], &mut self.kick_sc_r[..frames]);
                            kick_rendered_cached = true;
                        }
                    }
                }

                // Step B: Mix every track in track_order!
                let n_tracks = self.track_order.len();
                for ti in 0..n_tracks {
                    let tk = self.track_order[ti].clone();
                    let ts = self.track_state.get(&tk).cloned().unwrap_or_default();
                    let is_kick_cached = kick_rendered_cached && tk.contains("kick");

                    // Keep live VST3 clock/envelopes advancing cleanly even if muted?
                    // Only if muted/not-soloed, skip mixing into bus (and for live VSTs when muted, skip CPU!).
                    if ts.mute || (any_solo && !ts.solo) || ts.vol <= 1e-4 {
                        continue;
                    }
                    let vol = ts.vol;
                    self.compute_clip_spans(&tk, blk_start, frames);

                    // Render "rendered" source:
                    //   - "rendered_wav": Final canonical processed WAV stems (full EQ/DynEQ/Reverb/Width baked in!)
                    //   - "rendered_dry": Live VST/Drums with room_reverb bypassed (raw dry synth audition!)
                    //   - "rendered"    : Live real-time VST3/Drums + stereo hall reverb + live knobs
                    let use_final_wav = self.source_mode == "rendered_wav";
                    let use_live_dry = self.source_mode == "rendered_dry";
                    let render_live_or_buf = |this: &mut Self, out_l: &mut [f32], out_r: &mut [f32], force_wav: bool, bypass_rev: bool| {
                        if force_wav {
                            let b = this.buffers_rendered.get(&tk).or_else(|| this.buffers_wet.get(&tk));
                            Self::read_buf_spans(b, &this.spans_buf, out_l, out_r);
                            return;
                        }
                        if is_kick_cached {
                            out_l[..frames].copy_from_slice(&this.kick_sc_l[..frames]);
                            out_r[..frames].copy_from_slice(&this.kick_sc_r[..frames]);
                            return;
                        }
                        if let Some(ld) = this.live_drums.get_mut(&tk) {
                            ld.render_block(&this.spans_buf, out_l, out_r);
                        } else if let Some(lv) = this.live_vsts.get_mut(&tk) {
                            lv.render_block(
                                &this.spans_buf,
                                out_l,
                                out_r,
                                &this.kick_sc_l[..frames],
                                &this.kick_sc_r[..frames],
                                this.bpm,
                                true,
                                bypass_rev,
                            );
                        } else {
                            let b = this.buffers_rendered.get(&tk).or_else(|| this.buffers_wet.get(&tk));
                            Self::read_buf_spans(b, &this.spans_buf, out_l, out_r);
                        }
                    };

                    if is_split {
                        let mut tl = [0.0f32; MAX_VST_BLOCK];
                        let mut tr = [0.0f32; MAX_VST_BLOCK];
                        render_live_or_buf(self, &mut tl[..frames], &mut tr[..frames], use_final_wav, use_live_dry);
                        let rev_amt = if let Some(strip) = self.strips.get_mut(&tk) {
                            strip.process(&mut tl[..frames], &mut tr[..frames], base_delay_samp)
                        } else {
                            0.0
                        };
                        for i in 0..frames {
                            let pl = tl[i] * vol;
                            let pr = tr[i] * vol;
                            self.rend_bus_l[i] += pl;
                            self.rend_bus_r[i] += pr;
                            if rev_amt > 0.005 {
                                self.rev_send_ear_l[i] += pl * rev_amt;
                                self.rev_send_ear_r[i] += pr * rev_amt;
                            }
                        }

                        // Original ear reference (uses Original Dry when comparing against Live Dry, else Original Wet!)
                        let ob = if use_live_dry {
                            self.buffers_dry.get(&tk).or_else(|| self.buffers_wet.get(&tk))
                        } else {
                            self.buffers_wet.get(&tk).or_else(|| self.buffers_rendered.get(&tk))
                        };
                        Self::read_buf_spans(ob, &self.spans_buf, &mut self.orig_l[..frames], &mut self.orig_r[..frames]);
                        if base_delay_samp > 0 {
                            let ring = self
                                .orig_delays
                                .entry(tk.clone())
                                .or_insert_with(|| OrigDelayRing::new(self.sr));
                            ring.process(&mut self.orig_l[..frames], &mut self.orig_r[..frames], base_delay_samp);
                        }
                        let mg = if self.split_auto_match {
                            let rr = *self.rms_rendered.get(&tk).unwrap_or(&0.05);
                            let rw = (*self.rms_wet.get(&tk).unwrap_or(&0.05)).max(1e-4);
                            (rr / rw).clamp(0.2, 5.0)
                        } else {
                            1.0
                        };
                        let og = vol * mg;
                        for i in 0..frames {
                            self.orig_bus_l[i] += self.orig_l[i] * og;
                            self.orig_bus_r[i] += self.orig_r[i] * og;
                        }
                    } else {
                        let eff = ts.ab_override.as_deref().unwrap_or(self.source_mode.as_str());
                        let mut tl = [0.0f32; MAX_VST_BLOCK];
                        let mut tr = [0.0f32; MAX_VST_BLOCK];
                        if eff == "rendered_wav" {
                            render_live_or_buf(self, &mut tl[..frames], &mut tr[..frames], true, false);
                        } else if eff == "rendered_dry" {
                            render_live_or_buf(self, &mut tl[..frames], &mut tr[..frames], false, true);
                        } else if eff == "rendered" {
                            render_live_or_buf(self, &mut tl[..frames], &mut tr[..frames], false, false);
                        } else if eff == "dry" {
                            let b = self.buffers_dry.get(&tk).or_else(|| self.buffers_wet.get(&tk));
                            Self::read_buf_spans(b, &self.spans_buf, &mut tl[..frames], &mut tr[..frames]);
                        } else {
                            let b = self.buffers_wet.get(&tk).or_else(|| self.buffers_rendered.get(&tk));
                            Self::read_buf_spans(b, &self.spans_buf, &mut tl[..frames], &mut tr[..frames]);
                        }
                        let rev_amt = if let Some(strip) = self.strips.get_mut(&tk) {
                            strip.process(&mut tl[..frames], &mut tr[..frames], base_delay_samp)
                        } else {
                            0.0
                        };
                        for i in 0..frames {
                            let pl = tl[i] * vol;
                            let pr = tr[i] * vol;
                            self.mix_l[i] += pl;
                            self.mix_r[i] += pr;
                            if rev_amt > 0.005 {
                                self.rev_send_main_l[i] += pl * rev_amt;
                                self.rev_send_main_r[i] += pr * rev_amt;
                            }
                        }
                    }
                }

                if is_split {
                    self.reverb_ear.process_add(
                        &self.rev_send_ear_l[..frames],
                        &self.rev_send_ear_r[..frames],
                        &mut self.rend_bus_l[..frames],
                        &mut self.rend_bus_r[..frames],
                    );
                    if self.master_bus_enabled && self.master_bus_gain > 1.02 {
                        self.master_bus_ear_r.process(
                            &mut self.rend_bus_l[..frames],
                            &mut self.rend_bus_r[..frames],
                            self.master_bus_gain,
                        );
                        self.master_bus_ear_o.process(
                            &mut self.orig_bus_l[..frames],
                            &mut self.orig_bus_r[..frames],
                            self.master_bus_gain,
                        );
                    }
                    for i in 0..frames {
                        let rm = 0.5 * (self.rend_bus_l[i] + self.rend_bus_r[i]);
                        let om = 0.5 * (self.orig_bus_l[i] + self.orig_bus_r[i]);
                        if orig_ear == 0 {
                            self.mix_l[i] += om;
                            self.mix_r[i] += rm;
                        } else {
                            self.mix_l[i] += rm;
                            self.mix_r[i] += om;
                        }
                    }
                } else {
                    self.reverb_main.process_add(
                        &self.rev_send_main_l[..frames],
                        &self.rev_send_main_r[..frames],
                        &mut self.mix_l[..frames],
                        &mut self.mix_r[..frames],
                    );
                    if self.master_bus_enabled && self.master_bus_gain > 1.02 {
                        self.master_bus_main.process(
                            &mut self.mix_l[..frames],
                            &mut self.mix_r[..frames],
                            self.master_bus_gain,
                        );
                    }
                }
            }

            if is_split {
                let gl = if self.left_ear_mute { 0.0 } else { self.left_ear_vol };
                let gr = if self.right_ear_mute { 0.0 } else { self.right_ear_vol };
                for i in 0..frames {
                    self.mix_l[i] *= gl;
                    self.mix_r[i] *= gr;
                }
            }

            // Advance hardware sample clock & publish exact heard timestamp!
            self.play_sample = blk_start + frames;
            let raw_t = (self.play_sample as f64) / (self.sr as f64);
            let total_delay_s =
                self.hw_latency_s + (base_delay_samp as f64 / self.sr as f64) + (self.av_sync_ms * 0.001);
            self.heard_time_s = (raw_t - total_delay_s).clamp(0.0, self.duration_s);
            self.telemetry
                .pos_s_bits
                .store(self.heard_time_s.to_bits(), Ordering::Relaxed);
        } else {
            // Even when paused, render live preview hits on Live Drums & Live VST3s (Trilian + Surge XT)!
            let mut tl = [0.0f32; MAX_VST_BLOCK];
            let mut tr = [0.0f32; MAX_VST_BLOCK];
            for ld in self.live_drums.values_mut() {
                if ld.has_active_voices() {
                    ld.render_block(&[], &mut tl[..frames], &mut tr[..frames]);
                    for i in 0..frames {
                        self.mix_l[i] += tl[i];
                        self.mix_r[i] += tr[i];
                    }
                }
            }
            let zero_k = [0.0f32; MAX_VST_BLOCK];
            for lv in self.live_vsts.values_mut() {
                if lv.needs_idle_render() {
                    lv.render_block(
                        &[],
                        &mut tl[..frames],
                        &mut tr[..frames],
                        &zero_k[..frames],
                        &zero_k[..frames],
                        self.bpm,
                        false,
                        false,
                    );
                    for i in 0..frames {
                        self.mix_l[i] += tl[i];
                        self.mix_r[i] += tr[i];
                    }
                }
            }
        }

        // Mix any interactive preview voices (slices, sequences, synth fallback)
        if !self.preview_voices.is_empty() {
            let mut vi = 0;
            while vi < self.preview_voices.len() {
                let mut done = false;
                {
                    let pv = &mut self.preview_voices[vi];
                    let take = frames.min(pv.l.len().saturating_sub(pv.pos));
                    let g = pv.gain;
                    for i in 0..take {
                        self.mix_l[i] += pv.l[pv.pos + i] * g;
                        self.mix_r[i] += pv.r[pv.pos + i] * g;
                    }
                    pv.pos += take;
                    if pv.pos >= pv.l.len() {
                        done = true;
                    }
                }
                if done {
                    self.preview_voices.swap_remove(vi);
                } else {
                    vi += 1;
                }
            }
        }

        // Safety clip + interleaved write + RMS/Peak meters
        let mut sum_l = 0.0f32;
        let mut sum_r = 0.0f32;
        let mut pk_l = 0.0f32;
        let mut pk_r = 0.0f32;
        for i in 0..frames {
            let sl = self.mix_l[i].clamp(-0.99, 0.99);
            let sr = self.mix_r[i].clamp(-0.99, 0.99);
            sum_l += sl * sl;
            sum_r += sr * sr;
            pk_l = pk_l.max(sl.abs());
            pk_r = pk_r.max(sr.abs());
            let base = i * out_channels;
            out_interleaved[base] = sl;
            if out_channels >= 2 {
                out_interleaved[base + 1] = sr;
            }
            for ch in 2..out_channels {
                out_interleaved[base + ch] = 0.0;
            }
        }
        let rms_l = (sum_l / (frames as f32) + 1e-12).sqrt();
        let rms_r = (sum_r / (frames as f32) + 1e-12).sqrt();
        let lvl_l = (rms_l * 3.4).min(1.0);
        let lvl_r = (rms_r * 3.4).min(1.0);
        self.left_lvl = if lvl_l > self.left_lvl {
            lvl_l
        } else {
            self.left_lvl * 0.80 + lvl_l * 0.20
        };
        self.right_lvl = if lvl_r > self.right_lvl {
            lvl_r
        } else {
            self.right_lvl * 0.80 + lvl_r * 0.20
        };
        self.telemetry.rms_l_bits.store(rms_l.to_bits(), Ordering::Relaxed);
        self.telemetry.rms_r_bits.store(rms_r.to_bits(), Ordering::Relaxed);
        self.telemetry.peak_l_bits.store(pk_l.to_bits(), Ordering::Relaxed);
        self.telemetry.peak_r_bits.store(pk_r.to_bits(), Ordering::Relaxed);
        self.telemetry.left_lvl_bits.store(self.left_lvl.to_bits(), Ordering::Relaxed);
        self.telemetry.right_lvl_bits.store(self.right_lvl.to_bits(), Ordering::Relaxed);
    }

    pub fn process_audio_callback(&mut self, data: &mut [f32], channels: usize) {
        let t0 = Instant::now();
        self.drain_commands();
        let total_frames = data.len() / channels.max(1);
        let mut pos = 0usize;
        while pos < total_frames {
            let chunk_frames = (total_frames - pos).min(MAX_VST_BLOCK);
            let start = pos * channels;
            let end = (pos + chunk_frames) * channels;
            self.render_chunk(&mut data[start..end], channels);
            pos += chunk_frames;
        }
        let cb_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let budget_ms = (total_frames as f64 / self.sr.max(1) as f64) * 1000.0;
        let pct = (cb_ms / budget_ms.max(0.1)) * 100.0;
        self.callback_ms_ema = self.callback_ms_ema * 0.85 + cb_ms * 0.15;
        self.cpu_pct_ema = self.cpu_pct_ema * 0.85 + pct * 0.15;
        self.telemetry
            .callback_ms_bits
            .store(self.callback_ms_ema.to_bits(), Ordering::Relaxed);
        self.telemetry
            .cpu_pct_bits
            .store(self.cpu_pct_ema.to_bits(), Ordering::Relaxed);
    }
}

// =============================================================================
// 7. Master `AudioEngine` Handle (WASAPI Device Control + Song Loader)
// =============================================================================
struct EngineMeta {
    slug: Option<String>,
    device_idx: usize,
    device_name: String,
    sr: u32,
    stream_active: bool,
    live_vst3: Vec<String>,
    live_surge: Vec<String>,
    live_drums: Vec<String>,
    sfz_kit: Option<String>,
    wet_loaded: Vec<String>,
    master_bus: bool,
    master_bus_gain_db: f32,
    load_gen: u64,
}

pub struct AudioEngine {
    pub workspace_dir: PathBuf,
    pub repo_dir: PathBuf,
    pub cmd_tx: Sender<EngineCmd>,
    pub telemetry: Arc<AtomicTelemetry>,
    render_state: Arc<Mutex<AudioRenderState>>,
    stream: Mutex<Option<Stream>>,
    meta: Mutex<EngineMeta>,
    load_lock: Mutex<()>,
    headless: bool,
    headless_stop: Arc<AtomicBool>,
}

// `cpal::Stream` is !Send on some platforms, but on Windows WASAPI we guard it under Mutex
// and only open/close from control calls. Wrap in a thin holder if needed.
unsafe impl Send for AudioEngine {}
unsafe impl Sync for AudioEngine {}

impl Drop for AudioEngine {
    fn drop(&mut self) {
        self.headless_stop.store(true, Ordering::Relaxed);
    }
}

impl AudioEngine {
    #[allow(dead_code)]
    pub fn new(workspace_dir: PathBuf) -> Result<Arc<Self>> {
        Self::new_with_mode(workspace_dir, false)
    }

    pub fn new_with_mode(workspace_dir: PathBuf, headless: bool) -> Result<Arc<Self>> {
        let repo_dir = if workspace_dir.join("agent-sound-search").is_dir() {
            workspace_dir.join("agent-sound-search")
        } else {
            workspace_dir.clone()
        };
        let (cmd_tx, cmd_rx) = unbounded::<EngineCmd>();
        let telemetry = Arc::new(AtomicTelemetry::new());
        let sr = 48000u32;
        let render_state = Arc::new(Mutex::new(AudioRenderState::new(
            sr,
            cmd_rx,
            Arc::clone(&telemetry),
        )));
        let headless_stop = Arc::new(AtomicBool::new(false));

        let engine = Arc::new(Self {
            workspace_dir,
            repo_dir,
            cmd_tx,
            telemetry,
            render_state,
            stream: Mutex::new(None),
            meta: Mutex::new(EngineMeta {
                slug: None,
                device_idx: 0,
                device_name: if headless {
                    "Null Headless Audio (Offline Render Only)".to_string()
                } else {
                    String::new()
                },
                sr,
                stream_active: headless,
                live_vst3: Vec::new(),
                live_surge: Vec::new(),
                live_drums: Vec::new(),
                sfz_kit: None,
                wet_loaded: Vec::new(),
                master_bus: true,
                master_bus_gain_db: 0.0,
                load_gen: 0,
            }),
            load_lock: Mutex::new(()),
            headless,
            headless_stop: Arc::clone(&headless_stop),
        });

        if headless {
            // Headless null-audio mode: ZERO WASAPI / cpal::default_host() calls!
            // Spawn a lightweight command-pump thread that drains EngineCmd (including RenderClip)
            // using non-blocking try_lock(), preserving exact bit-identical offline rendering
            // without ever touching the user's audio hardware or Bluetooth headset.
            let rs_arc = Arc::clone(&engine.render_state);
            let stop_arc = Arc::clone(&headless_stop);
            std::thread::Builder::new()
                .name("headless-cmd-pump".to_string())
                .spawn(move || {
                    while !stop_arc.load(Ordering::Relaxed) {
                        if let Some(mut rs) = rs_arc.try_lock() {
                            rs.drain_commands();
                        }
                        std::thread::sleep(Duration::from_millis(2));
                    }
                })
                .context("Failed spawning headless-cmd-pump thread")?;
            println!(
                "[RustAudio] Headless Null Audio active @ {} Hz (ZERO WASAPI device opened, block={})",
                sr, MAX_VST_BLOCK
            );
        } else {
            // Open default Windows WASAPI output device immediately!
            if let Err(e) = engine.open_device(None, None) {
                eprintln!("[RustAudio] WARN failed opening default WASAPI device: {:#}", e);
            }
        }

        Ok(engine)
    }

    pub fn list_output_devices(&self) -> Vec<OutputDeviceInfo> {
        if self.headless {
            return Vec::new();
        }
        let host = cpal::default_host();
        let def_name = host
            .default_output_device()
            .and_then(|d| d.name().ok())
            .unwrap_or_default();
        let cur_idx = self.meta.lock().device_idx;
        let mut out = Vec::new();
        if let Ok(devs) = host.output_devices() {
            for (idx, d) in devs.enumerate() {
                let name = d.name().unwrap_or_else(|_| format!("Output {}", idx));
                let cfg = d.default_output_config().ok();
                let sr = cfg.as_ref().map(|c| c.sample_rate().0).unwrap_or(48000);
                let lat_ms = (MAX_VST_BLOCK as f64 / sr.max(1) as f64) * 1000.0;
                let is_def = if self.meta.lock().stream_active {
                    idx == cur_idx
                } else {
                    name == def_name
                };
                out.push(OutputDeviceInfo {
                    index: idx,
                    name,
                    hostapi: "Windows WASAPI".to_string(),
                    sr,
                    latency_ms: (lat_ms * 10.0).round() / 10.0,
                    is_default: is_def,
                    priority: 0,
                });
            }
        }
        out
    }

    pub fn open_device(
        &self,
        device_idx: Option<usize>,
        device_name: Option<&str>,
    ) -> Result<StatusSnapshot> {
        if self.headless {
            return Ok(self.get_status());
        }
        // Drop existing stream cleanly BEFORE picking/opening the new WASAPI stream
        {
            let mut st_guard = self.stream.lock();
            if let Some(old) = st_guard.take() {
                drop(old);
            }
        }

        let host = cpal::default_host();
        let all_devs: Vec<cpal::Device> = host
            .output_devices()
            .map(|it| it.collect())
            .unwrap_or_default();

        let (chosen_idx, chosen_dev) = if let Some(target_name) = device_name {
            let nl = target_name.to_lowercase();
            all_devs
                .into_iter()
                .enumerate()
                .find(|(_, d)| d.name().unwrap_or_default().to_lowercase().contains(&nl))
                .ok_or_else(|| anyhow!("WASAPI output device '{}' not found", target_name))?
        } else if let Some(idx) = device_idx {
            let dev = all_devs
                .into_iter()
                .nth(idx)
                .ok_or_else(|| anyhow!("WASAPI device index {} out of range", idx))?;
            (idx, dev)
        } else {
            let def = host
                .default_output_device()
                .ok_or_else(|| anyhow!("No default WASAPI output device found"))?;
            let def_name = def.name().unwrap_or_default();
            let idx = all_devs
                .iter()
                .position(|d| d.name().unwrap_or_default() == def_name)
                .unwrap_or(0);
            (idx, def)
        };

        let dev_name = chosen_dev
            .name()
            .unwrap_or_else(|_| format!("WASAPI Device {}", chosen_idx));
        let def_cfg = chosen_dev
            .default_output_config()
            .context("Failed querying default_output_config")?;
        let channels = def_cfg.channels().max(2);

        // Prefer 48000 Hz if supported, else device native rate
        let mut target_sr = def_cfg.sample_rate().0;
        if let Ok(ranges) = chosen_dev.supported_output_configs() {
            for r in ranges {
                if r.channels() >= 2
                    && r.sample_format() == SampleFormat::F32
                    && r.min_sample_rate().0 <= 48000
                    && r.max_sample_rate().0 >= 48000
                {
                    target_sr = 48000;
                    break;
                }
            }
        }

        // Update render_state SR cleanly while stream is stopped
        {
            let mut rs = self.render_state.lock();
            rs.sr = target_sr;
            rs.hw_latency_s = (MAX_VST_BLOCK as f64) / (target_sr as f64);
            rs.reverb_main = StereoReverb::new(target_sr as f32);
            rs.reverb_ear = StereoReverb::new(target_sr as f32);
            rs.master_bus_main.set_sample_rate(target_sr as f32);
            rs.master_bus_ear_r.set_sample_rate(target_sr as f32);
            rs.master_bus_ear_o.set_sample_rate(target_sr as f32);
            for st in rs.strips.values_mut() {
                st.set_sample_rate(target_sr as f32);
            }
        }

        // Try Fixed(512) first, fall back to Default period (10ms = 480 samples on WASAPI shared mode)
        let try_configs = [
            StreamConfig {
                channels,
                sample_rate: SampleRate(target_sr),
                buffer_size: cpal::BufferSize::Fixed(MAX_VST_BLOCK as u32),
            },
            StreamConfig {
                channels,
                sample_rate: SampleRate(target_sr),
                buffer_size: cpal::BufferSize::Default,
            },
        ];

        let mut built_stream: Option<Stream> = None;
        let mut last_err: Option<anyhow::Error> = None;
        for cfg in try_configs {
            let rs_arc = Arc::clone(&self.render_state);
            let ch_cnt = cfg.channels as usize;
            let res = chosen_dev.build_output_stream(
                &cfg,
                move |data: &mut [f32], _| {
                    if let Some(mut rs) = rs_arc.try_lock() {
                        rs.process_audio_callback(data, ch_cnt);
                    } else {
                        data.fill(0.0);
                    }
                },
                |err| {
                    eprintln!("[RustAudio] WASAPI stream error: {}", err);
                },
                None,
            );
            match res {
                Ok(s) => {
                    built_stream = Some(s);
                    break;
                }
                Err(e) => {
                    last_err = Some(anyhow!("build_output_stream ({:?}) failed: {}", cfg.buffer_size, e));
                }
            }
        }

        let stream = built_stream.ok_or_else(|| {
            last_err.unwrap_or_else(|| anyhow!("Failed building WASAPI output stream"))
        })?;
        stream.play().context("Failed starting WASAPI stream")?;

        let hw_lat_ms = (MAX_VST_BLOCK as f64 / target_sr as f64) * 1000.0;
        self.telemetry
            .hw_lat_ms_bits
            .store(hw_lat_ms.to_bits(), Ordering::Relaxed);

        {
            *self.stream.lock() = Some(stream);
            let mut m = self.meta.lock();
            m.device_idx = chosen_idx;
            m.device_name = dev_name.clone();
            m.sr = target_sr;
            m.stream_active = true;
        }

        println!(
            "[RustAudio] WASAPI opened [{}] '{}' @ {} Hz (ch={}, block={})",
            chosen_idx, dev_name, target_sr, channels, MAX_VST_BLOCK
        );
        Ok(self.get_status())
    }

    pub fn get_telemetry(&self) -> TelemetrySnapshot {
        self.telemetry.snapshot()
    }

    pub fn get_status(&self) -> StatusSnapshot {
        let tel = self.telemetry.snapshot();
        let devices = self.list_output_devices();
        let m = self.meta.lock();
        StatusSnapshot {
            enabled: true,
            stream_active: m.stream_active,
            device_idx: m.device_idx,
            device_name: m.device_name.clone(),
            hostapi: if self.headless {
                "Headless Null Audio".to_string()
            } else {
                "Windows WASAPI".to_string()
            },
            sr: m.sr,
            sample_rate: m.sr,
            blocksize: MAX_VST_BLOCK,
            block_size: MAX_VST_BLOCK,
            hw_lat_ms: tel.hw_lat_ms,
            callback_ms: tel.callback_ms,
            cpu_pct: tel.cpu_pct,
            ram_mb: (process_ram_mb() * 10.0).round() / 10.0,
            loaded_pct: tel.loaded_pct,
            slug: m.slug.clone(),
            playing: tel.playing,
            is_playing: tel.is_playing,
            time: tel.time,
            pos_s: tel.pos_s,
            duration_s: tel.duration_s,
            server_mono_s: tel.server_mono_s,
            left_lvl: tel.left_lvl,
            right_lvl: tel.right_lvl,
            rms_l: tel.rms_l,
            rms_r: tel.rms_r,
            peak_l: tel.peak_l,
            peak_r: tel.peak_r,
            live_vst3: m.live_vst3.clone(),
            live_surge: m.live_surge.clone(),
            live_drums: m.live_drums.clone(),
            sfz_kit: m.sfz_kit.clone(),
            wet_loaded: m.wet_loaded.clone(),
            master_bus: m.master_bus,
            master_bus_gain_db: (m.master_bus_gain_db * 100.0).round() / 100.0,
            devices,
        }
    }

    pub fn play(&self, offset_s: Option<f64>) -> TelemetrySnapshot {
        let _ = self.cmd_tx.send(EngineCmd::Play { offset_s });
        // Update optimistic atomic play state immediately so response reflects playing=true
        self.telemetry.playing.store(true, Ordering::Relaxed);
        if let Some(off) = offset_s {
            self.telemetry.pos_s_bits.store(off.max(0.0).to_bits(), Ordering::Relaxed);
        }
        self.telemetry.snapshot()
    }

    pub fn stop(&self) -> TelemetrySnapshot {
        let _ = self.cmd_tx.send(EngineCmd::Stop);
        self.telemetry.playing.store(false, Ordering::Relaxed);
        self.telemetry.snapshot()
    }

    pub fn seek(&self, time_s: f64) -> TelemetrySnapshot {
        let _ = self.cmd_tx.send(EngineCmd::Seek { time_s });
        self.telemetry.pos_s_bits.store(time_s.max(0.0).to_bits(), Ordering::Relaxed);
        self.telemetry.snapshot()
    }

    pub fn update_config(&self, cfg: ConfigPatch) {
        if let Some(mb) = cfg.master_bus {
            self.meta.lock().master_bus = mb;
        }
        let _ = self.cmd_tx.send(EngineCmd::Config(cfg));
    }

    pub fn swap_live_midi(&self, track_key: String, notes: Vec<NoteItem>) -> (bool, f64) {
        let t0 = Instant::now();
        let (tx, rx) = crossbeam_channel::bounded(1);
        let _ = self.cmd_tx.send(EngineCmd::SwapLiveMidi {
            track_key,
            notes,
            reply: tx,
        });
        let ok = rx.recv_timeout(Duration::from_millis(120)).unwrap_or(false);
        (ok, t0.elapsed().as_secs_f64() * 1000.0)
    }

    pub fn swap_live_midi_full(&self, track_key: String, midi: MidiTrackData) -> (bool, f64) {
        let t0 = Instant::now();
        let (tx, rx) = crossbeam_channel::bounded(1);
        let _ = self.cmd_tx.send(EngineCmd::SwapLiveMidiFull {
            track_key,
            midi,
            reply: tx,
        });
        let ok = rx.recv_timeout(Duration::from_millis(150)).unwrap_or(false);
        (ok, t0.elapsed().as_secs_f64() * 1000.0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_clip_to_wav(
        &self,
        track_key: String,
        midi_override: Option<MidiTrackData>,
        param_automation_override: Option<serde_json::Map<String, serde_json::Value>>,
        cc_automation_override: Option<serde_json::Map<String, serde_json::Value>>,
        t_start: f64,
        t_end: f64,
        out_wav: &Path,
    ) -> Result<(f64, f32, f32)> {
        let t0 = Instant::now();
        let (tx, rx) = crossbeam_channel::bounded(1);
        let _ = self.cmd_tx.send(EngineCmd::RenderClip {
            track_key,
            midi_override,
            param_automation_override,
            cc_automation_override,
            t_start,
            t_end,
            reply: tx,
        });
        let Some((sr, l, r)) = rx
            .recv_timeout(Duration::from_secs(600))
            .map_err(|_| anyhow!("RenderClip timed out"))?
        else {
            return Err(anyhow!("Track not available for RenderClip (or engine is playing)"));
        };
        if let Some(parent) = out_wav.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: sr,
            bits_per_sample: 24,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(out_wav, spec)?;
        let mut peak = 0.0f32;
        let mut sum_sq = 0.0f64;
        let scale = 8388607.0f32;
        for i in 0..l.len().min(r.len()) {
            let cl = if l[i].is_finite() { l[i].clamp(-0.999, 0.999) } else { 0.0 };
            let cr = if r[i].is_finite() { r[i].clamp(-0.999, 0.999) } else { 0.0 };
            peak = peak.max(cl.abs()).max(cr.abs());
            sum_sq += 0.5 * ((cl as f64) * (cl as f64) + (cr as f64) * (cr as f64));
            writer.write_sample((cl * scale) as i32)?;
            writer.write_sample((cr * scale) as i32)?;
        }
        writer.finalize()?;
        let rms = (sum_sq / l.len().max(1) as f64).sqrt() as f32;
        Ok((t0.elapsed().as_secs_f64() * 1000.0, peak, rms))
    }

    pub fn set_vst_param(&self, track_key: String, param: String, value: serde_json::Value) -> bool {
        let (tx, rx) = crossbeam_channel::bounded(1);
        let _ = self.cmd_tx.send(EngineCmd::SetVstParam {
            track_key,
            param,
            value,
            reply: tx,
        });
        rx.recv_timeout(Duration::from_millis(120)).unwrap_or(false)
    }

    pub fn set_vst_automation(
        &self,
        track_key: String,
        param_automation: Option<serde_json::Map<String, serde_json::Value>>,
        cc_automation: Option<serde_json::Map<String, serde_json::Value>>,
    ) -> (bool, usize, usize) {
        let (tx, rx) = crossbeam_channel::bounded(1);
        let _ = self.cmd_tx.send(EngineCmd::SetVstAutomation {
            track_key,
            param_automation,
            cc_automation,
            reply: tx,
        });
        rx.recv_timeout(Duration::from_millis(150)).unwrap_or((false, 0, 0))
    }

    pub fn preview_note(&self, track_key: Option<String>, pitch: u8, velocity: u8, dur_s: f64, is_drum: bool) {
        let _ = self.cmd_tx.send(EngineCmd::PreviewNote {
            track_key,
            pitch,
            velocity,
            dur_s,
            is_drum,
        });
    }

    pub fn preview_slice(
        &self,
        source: String,
        stem: String,
        start_s: f64,
        dur_s: f64,
        pad_pre: f64,
        pad_post: f64,
        gain_db: f32,
    ) -> f64 {
        let (tx, rx) = crossbeam_channel::bounded(1);
        let _ = self.cmd_tx.send(EngineCmd::PreviewSlice {
            source,
            stem,
            start_s,
            dur_s,
            pad_pre,
            pad_post,
            gain_db,
            reply: tx,
        });
        rx.recv_timeout(Duration::from_millis(150)).unwrap_or(0.0)
    }

    pub fn preview_sequence(&self, track_key: String, notes: Vec<NoteItem>, is_drum: bool) -> f64 {
        let (tx, rx) = crossbeam_channel::bounded(1);
        let _ = self.cmd_tx.send(EngineCmd::PreviewSequence {
            track_key,
            notes,
            is_drum,
            reply: tx,
        });
        rx.recv_timeout(Duration::from_millis(250)).unwrap_or(0.0)
    }

    pub fn stop_preview(&self) {
        let _ = self.cmd_tx.send(EngineCmd::StopPreview);
    }

    pub fn reload_track_wav(&self, source: String, track_key: String, wav_path: &Path) -> Result<()> {
        let sr = self.meta.lock().sr;
        let buf = load_wav_packed(wav_path, sr)?;
        let _ = self.cmd_tx.send(EngineCmd::ReloadTrackBuffer {
            source,
            track_key,
            buf,
        });
        Ok(())
    }

    /// Load a song synchronously (used by `--song <slug>` on startup) or asynchronously (via HTTP).
    pub fn load_song_blocking(
        self: &Arc<Self>,
        slug: &str,
        handoff_override: Option<PathBuf>,
        out_override: Option<PathBuf>,
        recipe_override: Option<PathBuf>,
        force: bool,
    ) -> Result<()> {
        let _guard = self.load_lock.lock();
        {
            let m = self.meta.lock();
            if !force && m.slug.as_deref() == Some(slug) && self.telemetry.loaded_pct.load(Ordering::Relaxed) >= 100 {
                return Ok(());
            }
        }

        let sr = self.meta.lock().sr;
        self.telemetry.loaded_pct.store(5, Ordering::Relaxed);

        // CRITICAL SAFETY: Release any prior song's Trilian/Keyscape instance BEFORE loading a new one!
        {
            let (ack_tx, ack_rx) = crossbeam_channel::bounded(1);
            let _ = self.cmd_tx.send(EngineCmd::ClearSongForReload(ack_tx));
            let _ = ack_rx.recv_timeout(Duration::from_millis(250));
        }

        let t_start = Instant::now();
        let out_dir = out_override.unwrap_or_else(|| self.repo_dir.join(format!("auditions_{}_unified", slug)));
        let rm_path = out_dir.join("render_manifest.json");
        let rm: serde_json::Value = read_json_or_empty(&rm_path);

        let recipe_path = recipe_override.unwrap_or_else(|| {
            self.repo_dir
                .join("songs")
                .join("recipes")
                .join(format!("{}.json", slug))
        });
        let recipe: serde_json::Value = read_json_or_empty(&recipe_path);

        let handoff_dir: Option<PathBuf> = handoff_override.or_else(|| {
            let from_rm = rm.get("handoff_dir").and_then(|v| v.as_str()).map(PathBuf::from);
            let from_rec = recipe.get("handoff_dir").and_then(|v| v.as_str()).map(PathBuf::from);
            let cand = from_rm.or(from_rec)?;
            if cand.exists() {
                Some(cand)
            } else {
                let alt = self.workspace_dir.join("soul-midi-pipeline").join(cand.file_name()?);
                if alt.exists() { Some(alt) } else { Some(cand) }
            }
        });

        let hm: serde_json::Value = handoff_dir
            .as_ref()
            .map(|h| read_json_or_empty(&h.join("manifest.json")))
            .unwrap_or(serde_json::Value::Null);

        let bpm = hm
            .get("bpm")
            .and_then(|v| v.as_f64())
            .or_else(|| rm.get("bpm").and_then(|v| v.as_f64()))
            .unwrap_or(115.0);
        let duration_s = rm
            .get("duration_s")
            .and_then(|v| v.as_f64())
            .or_else(|| hm.get("duration_s").and_then(|v| v.as_f64()))
            .unwrap_or(180.0);

        println!(
            "[RustAudio] Loading song '{}' @ {} Hz (bpm={:.1}, dur={:.1}s)...",
            slug, sr, bpm, duration_s
        );

        // 1) Load clean Studio SFZ drum kit (if specified in recipe.drums.sfz) and/or legacy drum one-shot bank
        let mut sfz_cache: HashMap<PathBuf, Arc<SfzKit>> = HashMap::new();
        let resolve_sfz = |rel: &str| -> Option<PathBuf> {
            let p_raw = PathBuf::from(rel);
            if p_raw.is_absolute() && p_raw.is_file() {
                Some(p_raw)
            } else if self.workspace_dir.join(rel).is_file() {
                Some(self.workspace_dir.join(rel))
            } else if self.repo_dir.join(rel).is_file() {
                Some(self.repo_dir.join(rel))
            } else {
                None
            }
        };
        let sfz_kit: Option<Arc<SfzKit>> = recipe
            .get("drums")
            .and_then(|d| d.get("sfz"))
            .and_then(|v| v.as_str())
            .and_then(resolve_sfz)
            .and_then(|p| match SfzKit::load(&p, sr) {
                Ok(k) => {
                    sfz_cache.insert(p, Arc::clone(&k));
                    Some(k)
                }
                Err(e) => {
                    eprintln!("  [SFZ] WARN failed loading {:?}: {:#}", p, e);
                    None
                }
            });
        let drum_bank = if sfz_kit.is_none() {
            load_drum_bank(&out_dir, handoff_dir.as_deref(), sr)
        } else {
            None
        };
        self.telemetry.loaded_pct.store(15, Ordering::Relaxed);

        // 2) Resolve canonical ordered track list (matching `stem_desk_server.py::resolve_track_list`)
        let stems_ren_dir = rm
            .get("stems_rendered_dir")
            .and_then(|v| v.as_str())
            .map(PathBuf::from)
            .filter(|p| p.exists())
            .unwrap_or_else(|| out_dir.join("stems_rendered"));
        let stems_wet_dir = handoff_dir.as_ref().map(|h| h.join("stems_wet"));

        let mut ordered_keys: Vec<String> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        if let Some(arr) = rm.get("tracks").and_then(|v| v.as_array()) {
            for t in arr {
                if let Some(k) = t.get("key").and_then(|v| v.as_str()) {
                    if seen.insert(k.to_string()) {
                        ordered_keys.push(k.to_string());
                    }
                }
            }
        }
        if let Some(ref wd) = stems_wet_dir {
            if let Ok(rd) = std::fs::read_dir(wd) {
                let mut names: Vec<String> = rd
                    .flatten()
                    .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("wav"))
                    .filter_map(|e| e.path().file_stem().and_then(|s| s.to_str()).map(|s| s.to_string()))
                    .collect();
                names.sort();
                for k in names {
                    if seen.insert(k.clone()) {
                        ordered_keys.push(k);
                    }
                }
            }
        }

        // Index handoff tracks for MIDI resolution
        let mut hm_by_stem: HashMap<String, &serde_json::Value> = HashMap::new();
        let mut drum_midi_rel: Option<String> = None;
        if let Some(arr) = hm.get("tracks").and_then(|v| v.as_array()) {
            for tr in arr {
                if tr.get("category").and_then(|v| v.as_str()) == Some("drum") {
                    drum_midi_rel = tr.get("midi").and_then(|v| v.as_str()).map(|s| s.to_string());
                }
                if let Some(ws) = tr.get("wet_stems").and_then(|v| v.as_array()) {
                    for w in ws {
                        if let Some(s) = w.as_str() {
                            if let Some(st) = Path::new(s).file_stem().and_then(|x| x.to_str()) {
                                hm_by_stem.insert(st.to_string(), tr);
                            }
                        }
                    }
                }
            }
        }

        let mut buffers_rendered: HashMap<String, Arc<PackedStereo>> = HashMap::new();
        let mut buffers_wet: HashMap<String, Arc<PackedStereo>> = HashMap::new();
        let buffers_dry: HashMap<String, Arc<PackedStereo>> = HashMap::new();
        let mut rms_rendered: HashMap<String, f32> = HashMap::new();
        let mut rms_wet: HashMap<String, f32> = HashMap::new();
        let mut live_drums: HashMap<String, LiveDrumTrack> = HashMap::new();
        let mut live_vsts: HashMap<String, LiveVstTrack> = HashMap::new();

        let total_steps = (ordered_keys.len() * 2 + 2).max(1);
        let mut step = 0usize;

        for tk in &ordered_keys {
            let kl = tk.to_lowercase();
            let rm_t = rm
                .get("tracks")
                .and_then(|v| v.as_array())
                .and_then(|a| a.iter().find(|x| x.get("key").and_then(|v| v.as_str()) == Some(tk)));
            let rec_t = recipe
                .get("tracks")
                .and_then(|v| v.as_array())
                .and_then(|a| a.iter().find(|x| x.get("key").and_then(|v| v.as_str()) == Some(tk)));
            let hm_t = hm_by_stem.get(tk).copied();

            let is_drum = rm_t.and_then(|x| x.get("engine")).and_then(|v| v.as_str()) == Some("drum_oneshots")
                || hm_t.and_then(|x| x.get("category")).and_then(|v| v.as_str()) == Some("drum")
                || ["kick", "snare", "tom", "_hh", "crash", "ride", "drum"]
                    .iter()
                    .any(|tag| kl.contains(tag));
            let is_vocal = hm_t.and_then(|x| x.get("category")).and_then(|v| v.as_str()) == Some("vocal")
                || kl.contains("vocal")
                || kl.contains("vox")
                || kl.contains("harmon");

            let wet_path = stems_wet_dir.as_ref().map(|d| d.join(format!("{}.wav", tk)));
            let ren_path = stems_ren_dir.join(format!("{}.wav", tk));

            // Load wet reference stem (packed i16!)
            if let Some(ref wp) = wet_path {
                if wp.is_file() {
                    if let Ok(packed) = load_wav_packed(wp, sr) {
                        rms_wet.insert(tk.clone(), packed.rms);
                        buffers_wet.insert(tk.clone(), packed);
                    }
                }
            }

            // Determine MIDI path
            let midi_rel = rec_t
                .and_then(|x| x.get("midi"))
                .and_then(|v| v.as_str())
                .or_else(|| rm_t.and_then(|x| x.get("midi")).and_then(|v| v.as_str()))
                .or_else(|| hm_t.and_then(|x| x.get("midi")).and_then(|v| v.as_str()))
                .map(|s| s.to_string())
                .or_else(|| if is_drum { drum_midi_rel.clone() } else { None });
            let midi_path = midi_rel
                .as_ref()
                .and_then(|rel| handoff_dir.as_ref().map(|h| h.join(rel)))
                .filter(|p| p.is_file());

            // Check rendered stem RMS (we only keep static rendered buffer in RAM if NOT live!)
            let mut rendered_rms_opt: Option<f32> = None;
            let mut rendered_buf_opt: Option<Arc<PackedStereo>> = None;
            if ren_path.is_file() {
                // For live tracks we'll measure RMS for calibration and then drop static rendered buffer!
                if let Ok(packed) = load_wav_packed(&ren_path, sr) {
                    rendered_rms_opt = Some(packed.rms);
                    rms_rendered.insert(tk.clone(), packed.rms);
                    rendered_buf_opt = Some(packed);
                }
            }

            step += 1;
            self.telemetry.loaded_pct.store(
                (15 + (step * 70 / total_steps)) as u32,
                Ordering::Relaxed,
            );

            let mut is_live_handled = false;

            // A) Boot Live SSD5 VST3, Multi-Velocity SFZ, or Legacy Multi-RR Drum Track
            if is_drum {
                if let Some(mp) = &midi_path {
                    let dsp_cfg = parse_drum_dsp_cfg(&recipe, tk);
                    let want_ssd5 = dsp_cfg.engine.eq_ignore_ascii_case("ssd5");
                    let piece_sfz_kit: Option<Arc<SfzKit>> = if let Some(ref rel) = dsp_cfg.sfz {
                        resolve_sfz(rel)
                            .and_then(|p| {
                                if let Some(cached) = sfz_cache.get(&p) {
                                    Some(Arc::clone(cached))
                                } else {
                                    match SfzKit::load(&p, sr) {
                                        Ok(k) => {
                                            sfz_cache.insert(p, Arc::clone(&k));
                                            Some(k)
                                        }
                                        Err(e) => {
                                            eprintln!("  [SFZ] WARN failed loading piece SFZ {:?}: {:#}", p, e);
                                            None
                                        }
                                    }
                                }
                            })
                            .or_else(|| sfz_kit.clone())
                    } else {
                        sfz_kit.clone()
                    };
                    if want_ssd5 || piece_sfz_kit.is_some() || drum_bank.is_some() {
                        let gm_filter = drum_gm_filter_for_track(tk);
                        if let Ok(mdata) = parse_midi_file(mp) {
                            let wet_buf_opt = buffers_wet.get(tk);
                            let ref_rms = if want_ssd5 || piece_sfz_kit.is_some() {
                                rms_wet
                                    .get(tk)
                                    .copied()
                                    .or(rendered_rms_opt)
                                    .unwrap_or(0.05)
                            } else {
                                rendered_rms_opt
                                    .or_else(|| rms_wet.get(tk).copied())
                                    .unwrap_or(0.08)
                            };

                            if want_ssd5 {
                                match self.boot_ssd5_drum_track(
                                    tk,
                                    &recipe,
                                    &dsp_cfg,
                                    &mdata.notes,
                                    gm_filter.clone(),
                                    sr,
                                    ref_rms,
                                    wet_buf_opt,
                                ) {
                                    Ok(ld) => {
                                        println!(
                                            "  [LiveDrum] {} ready ({} hits, mode=SSD5_VST3, gain={:.3}, clip_ceil={:.4}, room_scale={:?}, decay_ms={:.0}, match_eq={}, width={:.2})",
                                            tk,
                                            ld.notes.len(),
                                            ld.gain_scale,
                                            ld.clip_ceil,
                                            dsp_cfg.ssd5_room_scale,
                                            dsp_cfg.decay_ms,
                                            ld.match_eq.len(),
                                            ld.width
                                        );
                                        live_drums.insert(tk.clone(), ld);
                                        is_live_handled = true;
                                    }
                                    Err(e) => {
                                        eprintln!("  [LiveDrum] WARN SSD5 init failed on {} (falling back to SFZ): {:#}", tk, e);
                                    }
                                }
                            }

                            if !is_live_handled && (piece_sfz_kit.is_some() || drum_bank.is_some()) {
                                let (cal_scale, auto_clip_ceil) = if let Some(ref kit) = piece_sfz_kit {
                                    calibrate_sfz_drum_gain(
                                        tk,
                                        &mdata.notes,
                                        kit,
                                        gm_filter.as_deref(),
                                        sr,
                                        ref_rms,
                                        wet_buf_opt,
                                        &dsp_cfg,
                                    )
                                } else if let Some(ref bank) = drum_bank {
                                    (calibrate_drum_gain(&mdata.notes, bank, gm_filter.as_deref(), sr, ref_rms), dsp_cfg.clip_ceil.max(0.0))
                                } else {
                                    (1.0, dsp_cfg.clip_ceil.max(0.0))
                                };
                                let mut final_dsp = dsp_cfg.clone();
                                final_dsp.clip_ceil = auto_clip_ceil;
                                let mut ld = LiveDrumTrack::new(
                                    tk.clone(),
                                    sr,
                                    drum_bank.clone(),
                                    piece_sfz_kit.clone(),
                                    None,
                                    gm_filter,
                                    cal_scale,
                                    &final_dsp,
                                );
                                ld.set_notes_seconds(&mdata.notes);
                                println!(
                                    "  [LiveDrum] {} ready ({} hits, mode={}, gain={:.3}, clip_ceil={:.4}, pitch={:+.1}st, decay_ms={:.0}, match_eq={}, width={:.2}, room={:.2})",
                                    tk,
                                    ld.notes.len(),
                                    if piece_sfz_kit.is_some() { "SFZ" } else { "legacy" },
                                    ld.gain_scale,
                                    ld.clip_ceil,
                                    dsp_cfg.pitch_st,
                                    dsp_cfg.decay_ms,
                                    ld.match_eq.len(),
                                    ld.width,
                                    ld.room_wet
                                );
                                live_drums.insert(tk.clone(), ld);
                                is_live_handled = true;
                            }
                        }
                    }
                }
            }
            // B) Boot Live VST3 Track (Trilian, Keyscape, or Surge XT!)
            else if !is_vocal {
                let layers = rec_t
                    .and_then(|x| x.get("layers"))
                    .and_then(|v| v.as_array())
                    .or_else(|| rm_t.and_then(|x| x.get("layers")).and_then(|v| v.as_array()));
                let post_fx = rec_t
                    .and_then(|x| x.get("post_fx"))
                    .or_else(|| rm_t.and_then(|x| x.get("post_fx")));

                if let (Some(lyrs), Some(mp)) = (layers, &midi_path) {
                    if let Some(lyr0) = lyrs.first() {
                        let eng = lyr0
                            .get("engine")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_lowercase();
                        let width_val = rec_t
                            .and_then(|x| x.get("width"))
                            .and_then(|v| v.as_f64())
                            .unwrap_or(0.25);
                        if matches!(eng.as_str(), "trilian" | "keyscape" | "surge" | "kontakt" | "vst3") {
                            match self.init_live_vst_track(
                                slug,
                                tk,
                                &eng,
                                lyrs,
                                post_fx,
                                width_val,
                                mp,
                                sr,
                                bpm,
                                rendered_rms_opt.or_else(|| rms_wet.get(tk).copied()).unwrap_or(0.07),
                            ) {
                                Ok(lv) => {
                                    let (pa_cnt, ca_cnt) = lv.total_automation_curves();
                                    println!(
                                        "  [LiveVST3] {} ({}, {} layer(s)) ready ({} notes, gain={:.3}, wah={}, sc={}, room={:.2}, mono={}, auto={}p/{}cc)",
                                        tk,
                                        lv.engine_kind,
                                        lv.layers.len(),
                                        lv.total_note_count(),
                                        lv.gain_scale,
                                        lv.wah.enabled,
                                        lv.sidechain.enabled,
                                        lv.room_wet,
                                        lv.mono_out,
                                        pa_cnt,
                                        ca_cnt
                                    );
                                    live_vsts.insert(tk.clone(), lv);
                                    is_live_handled = true;
                                }
                                Err(e) => {
                                    eprintln!("  [LiveVST3] WARN {} init failed (falling back to RAM stem): {:#}", tk, e);
                                }
                            }
                        }
                    }
                }
            }

            // Only retain static rendered RAM buffer if track is NOT live-synthesized!
            if !is_live_handled {
                if let Some(buf) = rendered_buf_opt {
                    buffers_rendered.insert(tk.clone(), buf);
                }
            }

            step += 1;
            self.telemetry.loaded_pct.store(
                (15 + (step * 70 / total_steps)) as u32,
                Ordering::Relaxed,
            );
        }

        // 3) Load mix_master and mix_orig (packed i16!)
        let mix_master_path = rm
            .get("commercial_master_wav")
            .and_then(|v| v.as_str())
            .map(PathBuf::from)
            .filter(|p| p.is_file())
            .or_else(|| find_glob_wav(&out_dir, "_commercial_master.wav"));
        let mix_master = mix_master_path
            .as_deref()
            .and_then(|p| load_wav_packed(p, sr).ok());

        let orig_rel = hm
            .get("reference_files")
            .and_then(|v| v.get("original_mix"))
            .and_then(|v| v.as_str())
            .unwrap_or("reference/original_mix.wav");
        let mix_orig_path = handoff_dir
            .as_ref()
            .map(|h| h.join(orig_rel))
            .filter(|p| p.is_file());
        let mix_orig = mix_orig_path
            .as_deref()
            .and_then(|p| load_wav_packed(p, sr).ok());

        // Calibrate real-time Master Bus makeup gain from commercial master QA or mix_master/mix_orig RMS ratio!
        let mut master_bus_gain: f32 = 1.0;
        if let Some(ref mp) = mix_master_path {
            let qa_path = mp.with_extension("qa.json");
            let qa_val = read_json_or_empty(&qa_path);
            let before_rms_db = qa_val.get("before").and_then(|b| b.get("rms_active_dbfs")).and_then(|v| v.as_f64());
            let after_rms_db = qa_val.get("after").and_then(|a| a.get("rms_active_dbfs")).and_then(|v| v.as_f64());
            if let (Some(b_db), Some(a_db)) = (before_rms_db, after_rms_db) {
                let delta_db = (a_db - b_db).clamp(0.0, 12.0);
                master_bus_gain = 10.0f32.powf((delta_db as f32) / 20.0).clamp(1.0, 4.0);
            }
        }
        if master_bus_gain <= 1.02 {
            if let (Some(mm), Some(mo)) = (mix_master.as_ref(), mix_orig.as_ref()) {
                if mo.rms > 1e-4 && mm.rms > 1e-4 {
                    master_bus_gain = (mm.rms / mo.rms).clamp(1.0, 4.0);
                }
            }
        }
        let master_bus_gain_db = 20.0 * master_bus_gain.max(1e-4).log10();

        // 4) Load saved channel_fx.json & arrangement.json if present
        let channel_fx: HashMap<String, ChannelStripFx> =
            serde_json::from_value(read_json_or_empty(&out_dir.join("channel_fx.json")))
                .unwrap_or_default();
        let arr_val = read_json_or_empty(&out_dir.join("arrangement.json"));
        let clips: HashMap<String, Vec<ClipSpec>> = arr_val
            .get("tracks")
            .cloned()
            .and_then(|v| serde_json::from_value(v).ok())
            .unwrap_or_default();

        let mut live_vst3_keys: Vec<String> = live_vsts.keys().cloned().collect();
        live_vst3_keys.sort();
        let mut live_surge_keys: Vec<String> = live_vsts
            .iter()
            .filter(|(_, v)| v.engine_kind == "surge")
            .map(|(k, _)| k.clone())
            .collect();
        live_surge_keys.sort();
        let mut live_drum_keys: Vec<String> = live_drums.keys().cloned().collect();
        live_drum_keys.sort();
        let mut wet_loaded_keys: Vec<String> = buffers_wet.keys().cloned().collect();
        wet_loaded_keys.sort();
        let sfz_kit_name = sfz_kit.as_ref().map(|k| k.name.clone());

        let installed = Box::new(InstalledSong {
            slug: slug.to_string(),
            bpm,
            duration_s,
            track_order: ordered_keys,
            buffers_rendered,
            buffers_wet,
            buffers_dry,
            mix_master,
            mix_orig,
            master_bus_gain,
            rms_rendered,
            rms_wet,
            live_drums,
            live_vsts,
            drum_bank,
            sfz_kit,
            channel_fx,
            clips,
        });

        let _ = self.cmd_tx.send(EngineCmd::InstallSong(installed));
        {
            let mut m = self.meta.lock();
            m.slug = Some(slug.to_string());
            m.live_vst3 = live_vst3_keys.clone();
            m.live_surge = live_surge_keys;
            m.live_drums = live_drum_keys.clone();
            m.sfz_kit = sfz_kit_name.clone();
            m.wet_loaded = wet_loaded_keys;
            m.master_bus_gain_db = master_bus_gain_db;
            m.load_gen += 1;
        }
        self.telemetry.loaded_pct.store(100, Ordering::Relaxed);
        println!(
            "[RustAudio] Song '{}' READY in {:.2}s | RAM={:.1} MB | master_bus={:+.1} dB | live_vst3={:?} | live_drums={:?} | sfz={:?}",
            slug,
            t_start.elapsed().as_secs_f64(),
            process_ram_mb(),
            master_bus_gain_db,
            live_vst3_keys,
            live_drum_keys,
            sfz_kit_name
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn boot_ssd5_drum_track(
        &self,
        tk: &str,
        recipe: &serde_json::Value,
        dsp_cfg: &DrumTrackDspCfg,
        notes: &[NoteItem],
        gm_filter: Option<Vec<u8>>,
        sr: u32,
        ref_rms: f32,
        wet_buf: Option<&Arc<PackedStereo>>,
    ) -> Result<LiveDrumTrack> {
        let dll = find_vst3("SSDSampler5")
            .or_else(|| {
                let p = PathBuf::from(r"C:\Program Files\Common Files\VST3\SSDSampler5.vst3");
                if p.exists() { Some(p) } else { None }
            })
            .ok_or_else(|| anyhow!("SSDSampler5.vst3 not found"))?;

        let kit_str = dsp_cfg
            .ssd5_kit
            .as_deref()
            .or_else(|| recipe.get("drums").and_then(|d| d.get("ssd5_kit")).and_then(|v| v.as_str()))
            .ok_or_else(|| anyhow!("Missing ssd5_kit path for {}", tk))?;
        let kit_path = PathBuf::from(kit_str);
        let mop_path = dsp_cfg
            .ssd5_mop
            .as_deref()
            .or_else(|| recipe.get("drums").and_then(|d| d.get("ssd5_mop")).and_then(|v| v.as_str()))
            .map(PathBuf::from);

        let mut vst = Vst3Instrument::load(&dll, sr as f64, MAX_VST_BLOCK)?;
        let wait_ms = if dsp_cfg
            .ssd5_instruments
            .as_ref()
            .map(|v| v.contains(&6))
            .unwrap_or(true)
        {
            2800
        } else {
            1400
        };
        vst.load_ssd5_kit_file(
            &kit_path,
            mop_path.as_deref(),
            dsp_cfg.ssd5_instruments.as_deref(),
            dsp_cfg.ssd5_master_vol,
            dsp_cfg.ssd5_tune,
            dsp_cfg.ssd5_room_scale,
            dsp_cfg.ssd5_mic_scales.as_ref(),
            wait_ms,
        )?;

        let mut unit_cfg = dsp_cfg.clone();
        unit_cfg.gain_mult = 1.0;
        unit_cfg.clip_ceil = 0.0;
        let mut ld = LiveDrumTrack::new(
            tk.to_string(),
            sr,
            None,
            None,
            Some(vst),
            gm_filter.clone(),
            1.0,
            &unit_cfg,
        );

        // Calibrate hit-window RMS + auto crest soft-clip ceiling directly through live SSD5 VST3 + DSP chain!
        let filtered: Vec<&NoteItem> = notes
            .iter()
            .filter(|n| gm_filter.as_ref().map(|f| f.contains(&n.pitch)).unwrap_or(true))
            .collect();
        let (cal_scale, auto_clip_ceil) = if !filtered.is_empty() {
            let win_s = 12.0;
            let max_dur_s = wet_buf
                .map(|b| b.frames as f64 / sr as f64)
                .unwrap_or_else(|| filtered.last().map(|n| n.start_s + 2.0).unwrap_or(win_s));
            let t_off = select_dense_drum_window(&filtered, win_s, max_dur_s);
            let shifted: Vec<NoteItem> = filtered
                .iter()
                .filter(|n| n.start_s >= t_off && n.start_s < t_off + win_s)
                .map(|n| NoteItem {
                    start_s: n.start_s - t_off,
                    end_s: (n.end_s - t_off).max(n.start_s - t_off + 0.08),
                    pitch: n.pitch,
                    velocity: n.velocity,
                    channel: 9,
                })
                .collect();
            ld.set_notes_seconds(&shifted);
            let total_frames = (win_s * sr as f64) as usize;
            let mut all_l = vec![0.0f32; total_frames];
            let mut all_r = vec![0.0f32; total_frames];
            let mut blk_l = [0.0f32; MAX_VST_BLOCK];
            let mut blk_r = [0.0f32; MAX_VST_BLOCK];
            let mut pos = 0usize;
            while pos < total_frames {
                let n = (total_frames - pos).min(MAX_VST_BLOCK);
                let sp = [(0usize, pos, n)];
                ld.render_block(&sp, &mut blk_l[..n], &mut blk_r[..n]);
                all_l[pos..pos + n].copy_from_slice(&blk_l[..n]);
                all_r[pos..pos + n].copy_from_slice(&blk_r[..n]);
                pos += n;
            }
            ld.reset_voices();
            ld.reset_fx();
            // Flush 4 silent blocks to clear tail after calibration
            for _ in 0..4 {
                ld.render_block(&[], &mut blk_l, &mut blk_r);
            }
            if let Some(wb) = wet_buf {
                let i0 = (t_off * sr as f64).round() as usize;
                let i1 = (i0 + total_frames).min(wb.frames);
                let (wl, wr) = wb.extract_f32_slice(i0, i1);
                solve_hit_window_gain_and_crest(tk, sr, &shifted, &all_l, &all_r, &wl, &wr, dsp_cfg)
            } else {
                let live_rms = compute_active_rms_lr(&all_l, &all_r);
                let g = if live_rms > 1e-4 {
                    (ref_rms / live_rms).clamp(0.04, 5.0)
                } else {
                    1.0
                };
                (g, dsp_cfg.clip_ceil.max(0.0))
            }
        } else {
            (1.0, dsp_cfg.clip_ceil.max(0.0))
        };

        ld.gain_scale = cal_scale * dsp_cfg.gain_mult;
        ld.clip_ceil = auto_clip_ceil;
        ld.set_notes_seconds(notes);
        Ok(ld)
    }

    #[allow(clippy::too_many_arguments)]
    fn init_live_vst_track(
        &self,
        slug: &str,
        track_key: &str,
        engine_kind: &str,
        lyrs_json: &[serde_json::Value],
        post_fx: Option<&serde_json::Value>,
        width_val: f64,
        midi_path: &Path,
        sr: u32,
        bpm: f64,
        ref_rms: f32,
    ) -> Result<LiveVstTrack> {
        // Configure shared live recipe post-FX
        let mut hpf = StereoBiquad::bypass();
        let mut lpf = StereoBiquad::bypass();
        let mut wah = MutronWah::new(sr as f32);
        let mut sidechain = KickSidechain::new(sr as f32);
        let mut room_wet: f32 = 0.0;
        let mut room_rt60: f32 = 0.95;
        let mut mono_out = track_key.to_lowercase().contains("bass") || width_val <= 0.05;

        if let Some(pfx) = post_fx {
            if let Some(hz) = pfx.get("hpf_hz").and_then(|v| v.as_f64()) {
                if hz > 20.0 {
                    hpf.set_highpass(hz as f32, sr as f32);
                }
            } else {
                hpf.set_highpass(28.0, sr as f32);
            }
            if let Some(hz) = pfx.get("lpf_hz").and_then(|v| v.as_f64()) {
                if hz < 19000.0 {
                    lpf.set_lowpass(hz as f32, sr as f32);
                }
            }
            if let Some(rw) = pfx.get("room_wet").and_then(|v| v.as_f64()) {
                room_wet = (rw as f32).clamp(0.0, 0.85);
            }
            if let Some(rt) = pfx.get("room_rt60_s").and_then(|v| v.as_f64()) {
                room_rt60 = (rt as f32).clamp(0.18, 4.0);
            }
            if let Some(mo) = pfx.get("mono_out").and_then(|v| v.as_bool()) {
                mono_out = mo;
            }
            if let Some(w) = pfx.get("envelope_filter_wah").and_then(|v| v.as_object()) {
                wah.enabled = true;
                if let Some(v) = w.get("min_hz").and_then(|x| x.as_f64()) { wah.min_hz = v as f32; }
                if let Some(v) = w.get("max_hz").and_then(|x| x.as_f64()) { wah.max_hz = v as f32; }
                if let Some(v) = w.get("q").and_then(|x| x.as_f64()) { wah.q = v as f32; }
                if let Some(v) = w.get("sens").and_then(|x| x.as_f64()) { wah.sens = v as f32; }
                if let Some(v) = w.get("atk_ms").and_then(|x| x.as_f64()) { wah.atk_ms = v as f32; }
                if let Some(v) = w.get("rel_ms").and_then(|x| x.as_f64()) { wah.rel_ms = v as f32; }
                if let Some(v) = w.get("drive").and_then(|x| x.as_f64()) { wah.drive = v as f32; }
                if let Some(v) = w.get("mix").and_then(|x| x.as_f64()) { wah.mix = v as f32; }
            }
            if let Some(sc) = pfx.get("kick_sidechain").and_then(|v| v.as_object()) {
                sidechain.enabled = true;
                if let Some(v) = sc.get("duck_db").and_then(|x| x.as_f64()) { sidechain.duck_db = v as f32; }
                if let Some(v) = sc.get("atk_ms").and_then(|x| x.as_f64()) { sidechain.atk_ms = v as f32; }
                if let Some(v) = sc.get("rel_ms").and_then(|x| x.as_f64()) { sidechain.rel_ms = v as f32; }
            }
        }

        let midi = parse_midi_file(midi_path)?;
        let mut built_layers: Vec<VstLayer> = Vec::with_capacity(lyrs_json.len());

        for lyr_cfg in lyrs_json {
            let l_eng = lyr_cfg
                .get("engine")
                .and_then(|v| v.as_str())
                .unwrap_or(engine_kind)
                .to_lowercase();
            let vst_name_owned: String = match l_eng.as_str() {
                "trilian" => "Trilian".to_string(),
                "keyscape" => "Keyscape".to_string(),
                "surge" => "Surge XT".to_string(),
                "kontakt" => lyr_cfg
                    .get("plugin")
                    .or_else(|| lyr_cfg.get("plugin_name"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("Kontakt 8")
                    .to_string(),
                "vst3" => lyr_cfg
                    .get("plugin")
                    .or_else(|| lyr_cfg.get("plugin_name"))
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow!("Missing 'plugin' name for vst3 layer in {}", track_key))?
                    .to_string(),
                other => other.to_string(),
            };
            let bundle = find_vst3(&vst_name_owned)
                .or_else(|| if l_eng == "kontakt" { find_vst3("Kontakt 7").or_else(|| find_vst3("Kontakt")) } else { None })
                .ok_or_else(|| anyhow!("VST3 bundle '{}' not found on system", vst_name_owned))?;
            let mut vst = Vst3Instrument::load(&bundle, sr as f64, MAX_VST_BLOCK)?;

            let mut transpose_st = lyr_cfg
                .get("transpose_st")
                .and_then(|v| v.as_i64())
                .map(|v| v as i32)
                .unwrap_or(if l_eng == "trilian" { 12 } else { 0 });

            if l_eng == "trilian" || l_eng == "keyscape" {
                let default_db = if l_eng == "trilian" {
                    "Trilian Library.db"
                } else {
                    "Keyscape Library.db"
                };
                let db_name = lyr_cfg
                    .get("db")
                    .and_then(|v| v.as_str())
                    .unwrap_or(default_db);
                let patch_opt = lyr_cfg.get("patch").and_then(|v| v.as_str());
                if should_load_spectrasonics_patch(patch_opt) {
                    let patch = patch_opt.unwrap();
                    let blob = extract_spectrasonics_patch(&l_eng, db_name, patch)?;
                    vst.load_spectrasonics_patch_xml(&blob, 3500)?;
                }
            } else if l_eng == "kontakt" || l_eng == "vst3" {
                let state_rel = lyr_cfg
                    .get("state")
                    .or_else(|| lyr_cfg.get("state_path"))
                    .or_else(|| lyr_cfg.get("patch"))
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow!("Missing 'state' (.vststate) in {} recipe layer for {}", l_eng, track_key))?;
                let state_path = resolve_vst_state_path(state_rel, &self.repo_dir, &self.workspace_dir)?;
                let state_bytes = std::fs::read(&state_path)
                    .with_context(|| format!("Failed reading VST3 state {:?}", state_path))?;
                let wait_ms = lyr_cfg
                    .get("wait_ms")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(3500);
                vst.load_vst3_state_bytes(&state_bytes, wait_ms)?;
                if let Some(ov_obj) = lyr_cfg.get("param_overrides").and_then(|v| v.as_object()) {
                    for (k, v) in ov_obj {
                        let _ = vst.set_param_json(k, v);
                    }
                }
            } else {
                transpose_st = lyr_cfg
                    .get("transpose_st")
                    .and_then(|v| v.as_i64())
                    .map(|v| v as i32)
                    .unwrap_or(0);
                let patch = lyr_cfg
                    .get("patch")
                    .and_then(|v| v.as_str())
                    .unwrap_or("__INIT__");
                let pb_range = lyr_cfg
                    .get("pb_range")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(2.0);
                let mut overrides: HashMap<String, serde_json::Value> = HashMap::new();
                if let Some(ov_obj) = lyr_cfg.get("param_overrides").and_then(|v| v.as_object()) {
                    for (k, v) in ov_obj {
                        overrides.insert(k.clone(), v.clone());
                    }
                }
                if !patch.eq_ignore_ascii_case("__INIT__") {
                    let fxp = resolve_surge_fxp(patch, Some(&self.workspace_dir))?;
                    let sub3 = read_surge_fxp_state(&fxp)?;
                    let _ = vst.load_surge_fxp(sub3, pb_range, &overrides)?;
                } else {
                    vst.set_pitch_bend_range_params(pb_range);
                    for (k, v) in &overrides {
                        let _ = vst.set_param_json(k, v);
                    }
                }
            }

            let gain = lyr_cfg.get("gain").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
            let t_start_s = lyr_cfg.get("t_start_s").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let t_end_s = lyr_cfg.get("t_end_s").and_then(|v| v.as_f64()).unwrap_or(1e9);
            let sidechain_en = lyr_cfg.get("sidechain").and_then(|v| v.as_bool()).unwrap_or(true);
            let mut l_hpf = StereoBiquad::bypass();
            let mut l_lpf = StereoBiquad::bypass();
            if let Some(hz) = lyr_cfg.get("hpf_hz").and_then(|v| v.as_f64()) {
                if hz > 20.0 {
                    l_hpf.set_highpass(hz as f32, sr as f32);
                }
            }
            if let Some(hz) = lyr_cfg.get("lpf_hz").and_then(|v| v.as_f64()) {
                if hz < 19000.0 {
                    l_lpf.set_lowpass(hz as f32, sr as f32);
                }
            }

            let param_automation = lyr_cfg
                .get("param_automation")
                .and_then(|v| v.as_object())
                .map(|m| vst.parse_param_automation(m))
                .unwrap_or_default();
            let cc_automation = lyr_cfg
                .get("cc_automation")
                .and_then(|v| v.as_object())
                .map(|m| vst.parse_cc_automation(m))
                .unwrap_or_default();
            let blk_params_cap = 64 + param_automation.len() + cc_automation.len();

            let mut vl = VstLayer {
                vst,
                transpose_st,
                gain,
                t_start_s,
                t_end_s,
                sidechain_en,
                hpf: l_hpf,
                lpf: l_lpf,
                note_events: Vec::new(),
                param_events: Vec::new(),
                param_automation,
                cc_automation,
                blk_notes: Vec::with_capacity(64),
                blk_params: Vec::with_capacity(blk_params_cap),
                needs_chase: true,
            };
            vl.note_events = vl.build_note_schedule(&midi.notes, sr);
            vl.param_events = vl.build_param_schedule(&midi, sr);
            built_layers.push(vl);
        }

        // Gain calibration: read `.stem_desk_cache/stem_cal_<slug>_<tk>.json` or auto-measure active snippet!
        let cal_path = self
            .repo_dir
            .join(".stem_desk_cache")
            .join(format!("stem_cal_{}_{}.json", slug, track_key));
        let mut gain_scale = read_json_or_empty(&cal_path)
            .get("gain_scale")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32;

        if gain_scale <= 1e-4 {
            if let Some(l0) = built_layers.first_mut() {
                gain_scale = calibrate_vst_gain(
                    &mut l0.vst,
                    &mut l0.param_automation,
                    &mut l0.cc_automation,
                    &mut hpf,
                    &mut wah,
                    &mut lpf,
                    &midi.notes,
                    l0.transpose_st,
                    sr,
                    bpm,
                    ref_rms,
                );
                l0.reset_automation_state();
                hpf.reset();
                lpf.reset();
                wah.reset();
                l0.vst.queue_all_notes_off();
                let mut wl = [0.0f32; MAX_VST_BLOCK];
                let mut wr = [0.0f32; MAX_VST_BLOCK];
                for _ in 0..8 {
                    l0.vst.process_block(&[], &mut wl, &mut wr, bpm, false);
                }
            } else {
                gain_scale = 1.0;
            }
        }

        Ok(LiveVstTrack {
            track_key: track_key.to_string(),
            engine_kind: engine_kind.to_string(),
            sr,
            layers: built_layers,
            gain_scale,
            mono_out,
            hpf,
            lpf,
            wah,
            sidechain,
            room_reverb: StereoReverb::with_rt60(sr as f32, room_rt60),
            room_wet,
            preview_in: Vec::with_capacity(16),
            preview_offs: Vec::with_capacity(16),
            preview_tail_blocks: 0,
            next_preview_id: 500_000,
            tmp_l: [0.0f32; MAX_VST_BLOCK],
            tmp_r: [0.0f32; MAX_VST_BLOCK],
            rev_l: [0.0f32; MAX_VST_BLOCK],
            rev_r: [0.0f32; MAX_VST_BLOCK],
        })
    }
}

// =============================================================================
// 8. Helper Functions (JSON, Drum Bank Loader, Gain Calibration)
// =============================================================================
fn read_json_or_empty(path: &Path) -> serde_json::Value {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or(serde_json::Value::Null)
}

fn find_glob_wav(dir: &Path, suffix: &str) -> Option<PathBuf> {
    let rd = std::fs::read_dir(dir).ok()?;
    for e in rd.flatten() {
        let p = e.path();
        if let Some(n) = p.file_name().and_then(|s| s.to_str()) {
            if n.ends_with(suffix) && p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

fn drum_gm_filter_for_track(tk: &str) -> Option<Vec<u8>> {
    let kl = tk.to_lowercase();
    if tk == "01_kick" || kl.contains("kick") {
        Some(vec![35, 36])
    } else if tk == "02_snare" || kl.contains("snare") {
        Some(vec![37, 38, 39, 40])
    } else if tk == "03_toms" || kl.contains("tom") {
        Some(vec![41, 43, 45, 47, 48, 50, 62, 63, 64])
    } else if tk == "04_hh" || kl.contains("_hh") {
        Some(vec![42, 44, 46, 54, 70])
    } else if tk == "05_crash" || kl.contains("crash") || kl.contains("ride") {
        Some(vec![49, 51, 52, 53, 55, 57])
    } else if tk == "residual" {
        Some(vec![54, 56, 70, 73, 74, 75])
    } else {
        None
    }
}

fn parse_drum_dsp_cfg(recipe: &serde_json::Value, tk: &str) -> DrumTrackDspCfg {
    let mut cfg = DrumTrackDspCfg::default();
    if tk == "01_kick" || tk.to_lowercase().contains("kick") {
        cfg.mono_out = true;
    }
    let Some(t_obj) = recipe
        .get("drums")
        .and_then(|d| d.get("tracks"))
        .and_then(|m| m.get(tk))
    else {
        return cfg;
    };
    if let Some(s) = t_obj.get("engine").and_then(|x| x.as_str()) {
        cfg.engine = s.to_string();
    }
    if let Some(s) = t_obj.get("sfz").and_then(|x| x.as_str()) {
        cfg.sfz = Some(s.to_string());
    }
    if let Some(s) = t_obj.get("ssd5_kit").and_then(|x| x.as_str()) {
        cfg.ssd5_kit = Some(s.to_string());
    }
    if let Some(s) = t_obj.get("ssd5_mop").and_then(|x| x.as_str()) {
        cfg.ssd5_mop = Some(s.to_string());
    }
    if let Some(arr) = t_obj.get("ssd5_instruments").and_then(|x| x.as_array()) {
        cfg.ssd5_instruments = Some(
            arr.iter()
                .filter_map(|v| v.as_u64().map(|u| u as usize))
                .collect(),
        );
    }
    if let Some(v) = t_obj.get("ssd5_tune").and_then(|x| x.as_f64()) {
        cfg.ssd5_tune = Some(v as f32);
    }
    if let Some(v) = t_obj.get("ssd5_room_scale").and_then(|x| x.as_f64()) {
        cfg.ssd5_room_scale = Some(v as f32);
    }
    if let Some(obj) = t_obj.get("ssd5_mic_scales").and_then(|x| x.as_object()) {
        let mut m = HashMap::new();
        for (k, val) in obj {
            if let Some(f) = val.as_f64() {
                m.insert(k.clone(), (f as f32).clamp(0.0, 2.5));
            }
        }
        if !m.is_empty() {
            cfg.ssd5_mic_scales = Some(m);
        }
    }
    if let Some(v) = t_obj.get("ssd5_master_vol").and_then(|x| x.as_f64()) {
        cfg.ssd5_master_vol = v as f32;
    }
    if let Some(v) = t_obj.get("hpf_hz").and_then(|x| x.as_f64()) {
        cfg.hpf_hz = v as f32;
    }
    if let Some(v) = t_obj.get("lpf_hz").and_then(|x| x.as_f64()) {
        cfg.lpf_hz = v as f32;
    }
    if let Some(v) = t_obj.get("bell_hz").and_then(|x| x.as_f64()) {
        cfg.bell_hz = v as f32;
    }
    if let Some(v) = t_obj.get("bell_db").and_then(|x| x.as_f64()) {
        cfg.bell_db = v as f32;
    }
    if let Some(v) = t_obj.get("bell_q").and_then(|x| x.as_f64()) {
        cfg.bell_q = v as f32;
    }
    if let Some(v) = t_obj.get("bell2_hz").and_then(|x| x.as_f64()) {
        cfg.bell2_hz = v as f32;
    }
    if let Some(v) = t_obj.get("bell2_db").and_then(|x| x.as_f64()) {
        cfg.bell2_db = v as f32;
    }
    if let Some(v) = t_obj.get("bell2_q").and_then(|x| x.as_f64()) {
        cfg.bell2_q = v as f32;
    }
    if let Some(arr) = t_obj.get("match_eq").and_then(|x| x.as_array()) {
        for item in arr.iter().take(8) {
            if let Some(band) = item.as_array() {
                if band.len() >= 3 {
                    if let (Some(hz), Some(db), Some(q)) = (
                        band[0].as_f64(),
                        band[1].as_f64(),
                        band[2].as_f64(),
                    ) {
                        cfg.match_eq.push([hz as f32, db as f32, q as f32]);
                    }
                }
            }
        }
    }
    if let Some(v) = t_obj.get("hold_ms").and_then(|x| x.as_f64()) {
        cfg.hold_ms = (v as f32).clamp(0.0, 2000.0);
    }
    if let Some(v) = t_obj.get("decay_ms").and_then(|x| x.as_f64()) {
        cfg.decay_ms = (v as f32).clamp(0.0, 5000.0);
    }
    if let Some(v) = t_obj.get("open_decay_ms").and_then(|x| x.as_f64()) {
        cfg.open_decay_ms = (v as f32).clamp(0.0, 5000.0);
    }
    if let Some(v) = t_obj.get("width").and_then(|x| x.as_f64()) {
        cfg.width = (v as f32).clamp(0.0, 1.5);
    }
    if let Some(v) = t_obj.get("pitch_st").and_then(|x| x.as_f64()) {
        cfg.pitch_st = v as f32;
    }
    if let Some(v) = t_obj.get("room_wet").and_then(|x| x.as_f64()) {
        cfg.room_wet = v as f32;
    }
    if let Some(v) = t_obj.get("room_rt60_s").and_then(|x| x.as_f64()) {
        cfg.room_rt60_s = v as f32;
    }
    if let Some(v) = t_obj.get("gain_mult").and_then(|x| x.as_f64()) {
        cfg.gain_mult = (v as f32).clamp(0.05, 4.0);
    }
    if let Some(v) = t_obj.get("vel_exp").and_then(|x| x.as_f64()) {
        cfg.vel_exp = v as f32;
    }
    if let Some(v) = t_obj.get("clip_ceil").and_then(|x| x.as_f64()) {
        cfg.clip_ceil = (v as f32).clamp(0.0, 2.0);
    }
    if let Some(v) = t_obj.get("crest_match").and_then(|x| x.as_bool()) {
        cfg.crest_match = v;
    }
    if let Some(v) = t_obj.get("mono_out").and_then(|x| x.as_bool()) {
        cfg.mono_out = v;
    }
    cfg
}

/// True full-window stereo RMS (fallback when no hit mask is available).
fn compute_full_window_rms_lr(l: &[f32], r: &[f32]) -> f32 {
    let n = l.len().min(r.len());
    if n == 0 {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    for i in 0..n {
        let sl = l[i] as f64;
        let sr = r[i] as f64;
        sum_sq += 0.5 * (sl * sl + sr * sr);
    }
    (sum_sq / (n as f64)).sqrt() as f32
}

/// Hit-window-only RMS + automatic transient crest-factor soft-clip solver!
/// Eliminates silent-gap separation-bleed inflation AND matches raw studio sample
/// transient peaks (crest factor) to the compressed/tape-saturated reference stem.
#[allow(clippy::too_many_arguments)]
fn solve_hit_window_gain_and_crest(
    tk: &str,
    sr: u32,
    shifted_hits: &[NoteItem],
    live_l: &[f32],
    live_r: &[f32],
    wet_l: &[f32],
    wet_r: &[f32],
    dsp_cfg: &DrumTrackDspCfg,
) -> (f32, f32) {
    let n = live_l.len().min(live_r.len()).min(wet_l.len()).min(wet_r.len());
    if n < 64 {
        return (1.0, dsp_cfg.clip_ceil.max(0.0));
    }
    let win_hit_s: f64 = if tk.to_lowercase().contains("_hh") || tk.to_lowercase().contains("hat") {
        0.090
    } else {
        0.160
    };
    let srf = sr as f64;
    let mut mask = vec![false; n];
    let mut mask_cnt = 0usize;
    let mut hit_ranges: Vec<(usize, usize, u8)> = Vec::with_capacity(shifted_hits.len());
    for h in shifted_hits {
        let a = ((h.start_s - 0.005).max(0.0) * srf).round() as usize;
        let b = (((h.start_s + win_hit_s).max(h.start_s + 0.04)) * srf).round() as usize;
        let a = a.min(n);
        let b = b.min(n);
        if b > a + 16 {
            hit_ranges.push((a, b, h.velocity));
            for m in &mut mask[a..b] {
                if !*m {
                    *m = true;
                    mask_cnt += 1;
                }
            }
        }
    }

    let (target_rms, live_rms_raw) = if mask_cnt >= 256 {
        let mut ws = 0.0f64;
        let mut ls = 0.0f64;
        for i in 0..n {
            if mask[i] {
                ws += 0.5 * ((wet_l[i] as f64).powi(2) + (wet_r[i] as f64).powi(2));
                ls += 0.5 * ((live_l[i] as f64).powi(2) + (live_r[i] as f64).powi(2));
            }
        }
        (
            (ws / mask_cnt as f64).sqrt() as f32,
            (ls / mask_cnt as f64).sqrt() as f32,
        )
    } else {
        (
            compute_full_window_rms_lr(&wet_l[..n], &wet_r[..n]),
            compute_full_window_rms_lr(&live_l[..n], &live_r[..n]),
        )
    };

    let mut gain = if live_rms_raw > 1e-5 && target_rms > 1e-5 {
        (target_rms / live_rms_raw).clamp(0.03, 12.0)
    } else {
        1.0
    };

    let eval_clipped_rms = |g: f32, ceil: f32| -> f32 {
        let mut ls = 0.0f64;
        let mut cnt = 0usize;
        let inv_c = if ceil > 1e-4 { 1.0 / ceil } else { 0.0 };
        for i in 0..n {
            if mask_cnt < 256 || mask[i] {
                let mut xl = live_l[i] * g;
                let mut xr = live_r[i] * g;
                if ceil > 1e-4 {
                    xl = ceil * (xl * inv_c).tanh();
                    xr = ceil * (xr * inv_c).tanh();
                }
                ls += 0.5 * ((xl as f64).powi(2) + (xr as f64).powi(2));
                cnt += 1;
            }
        }
        if cnt > 0 { (ls / cnt as f64).sqrt() as f32 } else { 0.0 }
    };

    // If recipe explicitly supplies clip_ceil, apply it and compensate hit-window RMS!
    if dsp_cfg.clip_ceil > 1e-4 {
        let c = dsp_cfg.clip_ceil;
        for _ in 0..2 {
            let cur = eval_clipped_rms(gain, c);
            if cur > 1e-5 && target_rms > 1e-5 {
                gain = (gain * (target_rms / cur).clamp(0.75, 1.45)).clamp(0.03, 6.0);
            }
        }
        return (gain, c);
    }

    if !dsp_cfg.crest_match || hit_ranges.is_empty() {
        return (gain, 0.0);
    }

    // Measure P90 per-hit peaks across strong hits (vel >= 55, or all hits if sparse)
    let strong_count = hit_ranges.iter().filter(|h| h.2 >= 55).count();
    let min_vel = if strong_count >= 3 { 55u8 } else { 1u8 };
    let mut wet_pks: Vec<f32> = Vec::new();
    let mut live_pks_raw: Vec<f32> = Vec::new();
    for &(a, b, v) in &hit_ranges {
        if v < min_vel {
            continue;
        }
        let mut wp = 0.0f32;
        let mut lp = 0.0f32;
        for i in a..b {
            wp = wp.max(wet_l[i].abs()).max(wet_r[i].abs());
            lp = lp.max(live_l[i].abs()).max(live_r[i].abs());
        }
        if wp > 1e-4 && lp > 1e-4 {
            wet_pks.push(wp);
            live_pks_raw.push(lp);
        }
    }
    if wet_pks.is_empty() {
        return (gain, 0.0);
    }
    wet_pks.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    live_pks_raw.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p_idx = ((wet_pks.len() as f32) * 0.85).floor() as usize;
    let p_idx = p_idx.min(wet_pks.len() - 1);
    let target_pk = wet_pks[p_idx];
    let live_pk_scaled = live_pks_raw[p_idx] * gain;

    // Only engage tape soft-clipper when raw sample peak sticks > +0.8 dB (1.10x) above reference!
    if live_pk_scaled <= target_pk * 1.10 {
        return (gain, 0.0);
    }

    // Solve exact `clip_ceil` so `c * tanh(live_pk / c) == target_pk` AND compensate RMS cleanly!
    let mut c_best = target_pk * 1.12;
    for _pass in 0..2 {
        let lp_now = live_pks_raw[p_idx] * gain;
        let mut lo = (target_pk * 0.65).max(1e-4);
        let mut hi = (lp_now * 2.5).max(lo + 1e-3);
        for _ in 0..14 {
            let mid = 0.5 * (lo + hi);
            let out_pk = mid * (lp_now / mid).tanh();
            if out_pk > target_pk * 1.02 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        c_best = 0.5 * (lo + hi);
        let clipped_rms = eval_clipped_rms(gain, c_best);
        if clipped_rms > 1e-5 && target_rms > 1e-5 {
            gain = (gain * (target_rms / clipped_rms).clamp(0.85, 1.38)).clamp(0.03, 12.0);
        }
    }
    (gain, c_best)
}

/// Auto-select the densest active `win_s` playback window across the song (song-agnostic).
fn select_dense_drum_window(filtered: &[&NoteItem], win_s: f64, max_dur_s: f64) -> f64 {
    if filtered.is_empty() {
        return 0.0;
    }
    let max_start = (max_dur_s - win_s).max(0.0);
    let mut best_t = (filtered[filtered.len() / 3].start_s - 0.3).clamp(0.0, max_start);
    let mut best_score = -1.0f64;
    let step_s = 2.0f64;
    let mut t = 0.0f64;
    while t <= max_start + 0.01 {
        let tc = t.min(max_start);
        let t_end = tc + win_s;
        let mut score = 0.0f64;
        for n in filtered {
            if n.start_s >= tc && n.start_s < t_end {
                let v = (n.velocity as f64) / 127.0;
                score += 1.0 + v * v;
            }
        }
        if score > best_score {
            best_score = score;
            best_t = tc;
        }
        t += step_s;
    }
    best_t
}

#[allow(clippy::too_many_arguments)]
fn calibrate_sfz_drum_gain(
    tk: &str,
    notes: &[NoteItem],
    kit: &Arc<SfzKit>,
    gm_filter: Option<&[u8]>,
    sr: u32,
    ref_rms: f32,
    wet_buf: Option<&Arc<PackedStereo>>,
    dsp_cfg: &DrumTrackDspCfg,
) -> (f32, f32) {
    let filtered: Vec<&NoteItem> = notes
        .iter()
        .filter(|n| gm_filter.map(|f| f.contains(&n.pitch)).unwrap_or(true))
        .collect();
    if filtered.is_empty() {
        return (1.0, dsp_cfg.clip_ceil.max(0.0));
    }
    let win_s = 14.0;
    let max_dur_s = wet_buf
        .map(|b| b.frames as f64 / sr as f64)
        .unwrap_or_else(|| filtered.last().map(|n| n.start_s + 2.0).unwrap_or(win_s));
    let t_off = select_dense_drum_window(&filtered, win_s, max_dur_s);
    let mut unit_cfg = dsp_cfg.clone();
    unit_cfg.gain_mult = 1.0;
    unit_cfg.clip_ceil = 0.0;
    let mut sim = LiveDrumTrack::new(
        tk.to_string(),
        sr,
        None,
        Some(Arc::clone(kit)),
        None,
        gm_filter.map(|s| s.to_vec()),
        1.0,
        &unit_cfg,
    );
    let shifted: Vec<NoteItem> = filtered
        .iter()
        .filter(|n| n.start_s >= t_off && n.start_s < t_off + win_s)
        .map(|n| NoteItem {
            start_s: n.start_s - t_off,
            end_s: (n.end_s - t_off).max(n.start_s - t_off + 0.08),
            pitch: n.pitch,
            velocity: n.velocity,
            channel: 9,
        })
        .collect();
    sim.set_notes_seconds(&shifted);

    let total_frames = (win_s * sr as f64) as usize;
    let mut all_l = vec![0.0f32; total_frames];
    let mut all_r = vec![0.0f32; total_frames];
    let mut blk_l = [0.0f32; MAX_VST_BLOCK];
    let mut blk_r = [0.0f32; MAX_VST_BLOCK];
    let mut pos = 0usize;
    while pos < total_frames {
        let n = (total_frames - pos).min(MAX_VST_BLOCK);
        let sp = [(0usize, pos, n)];
        sim.render_block(&sp, &mut blk_l[..n], &mut blk_r[..n]);
        all_l[pos..pos + n].copy_from_slice(&blk_l[..n]);
        all_r[pos..pos + n].copy_from_slice(&blk_r[..n]);
        pos += n;
    }
    if let Some(wb) = wet_buf {
        let i0 = (t_off * sr as f64).round() as usize;
        let i1 = (i0 + total_frames).min(wb.frames);
        let (wl, wr) = wb.extract_f32_slice(i0, i1);
        solve_hit_window_gain_and_crest(tk, sr, &shifted, &all_l, &all_r, &wl, &wr, dsp_cfg)
    } else {
        let live_rms = compute_active_rms_lr(&all_l, &all_r);
        let g = if live_rms > 1e-4 {
            (ref_rms / live_rms).clamp(0.03, 5.0)
        } else {
            1.0
        };
        (g, dsp_cfg.clip_ceil.max(0.0))
    }
}

fn parse_gm_and_vel_from_stem(stem: &str) -> Option<(u8, Option<u8>)> {
    let idx = stem.find("gm")?;
    let rest = &stem[idx + 2..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    let gm: u8 = digits.parse().ok()?;
    let after = &rest[digits.len()..];
    let vel = if let Some(v_idx) = after.find("_v") {
        let v_digits: String = after[v_idx + 2..]
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        v_digits.parse::<u8>().ok()
    } else {
        None
    };
    Some((gm, vel))
}

fn load_drum_bank(out_dir: &Path, handoff_dir: Option<&Path>, sr: u32) -> Option<Arc<DrumBank>> {
    let mut shots_vel: HashMap<(u8, u8), Vec<Arc<DrumSample>>> = HashMap::new();
    let mut shots_flat: HashMap<u8, Vec<Arc<DrumSample>>> = HashMap::new();
    let mut preview: HashMap<u8, Arc<DrumSample>> = HashMap::new();

    let cand_v2 = out_dir.join("drums_clustered_v2").join("drum_oneshots_v2");
    if cand_v2.is_dir() {
        let mut files: Vec<PathBuf> = std::fs::read_dir(&cand_v2)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("wav"))
            .collect();
        files.sort();
        for wf in files {
            let stem = wf.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            if let Some((gm, vel_opt)) = parse_gm_and_vel_from_stem(stem) {
                if let Ok((l, r)) = load_wav_stereo_f32(&wf, sr) {
                    let samp = Arc::new(DrumSample { l, r });
                    if let Some(vl) = vel_opt {
                        shots_vel.entry((gm, vl)).or_default().push(Arc::clone(&samp));
                    }
                    shots_flat.entry(gm).or_default().push(samp);
                }
            }
        }
    }

    if let Some(hd) = handoff_dir {
        let cand_h = hd.join("drum_oneshots");
        if cand_h.is_dir() {
            let mut files: Vec<PathBuf> = std::fs::read_dir(&cand_h)
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("wav"))
                .collect();
            files.sort();
            for wf in files {
                let stem = wf.file_stem().and_then(|s| s.to_str()).unwrap_or("");
                if let Some((gm, _)) = parse_gm_and_vel_from_stem(stem) {
                    if let Ok((l, r)) = load_wav_stereo_f32(&wf, sr) {
                        let samp = Arc::new(DrumSample { l, r });
                        shots_flat.entry(gm).or_default().push(Arc::clone(&samp));
                        preview.insert(gm, samp);
                    }
                }
            }
        }
    }

    for (&gm, lst) in &shots_flat {
        if !preview.contains_key(&gm) && !lst.is_empty() {
            preview.insert(gm, Arc::clone(&lst[0]));
        }
    }
    if !shots_flat.contains_key(&35) {
        if let Some(v) = shots_flat.get(&36).cloned() {
            shots_flat.insert(35, v);
        }
    }
    for (dst, src) in [(39u8, 38u8), (40, 38), (43, 41), (44, 42), (47, 45), (50, 48)] {
        if !shots_flat.contains_key(&dst) {
            if let Some(v) = shots_flat.get(&src).cloned() {
                shots_flat.insert(dst, v);
            }
        }
    }

    if shots_flat.is_empty() {
        None
    } else {
        Some(Arc::new(DrumBank {
            shots_vel,
            shots_flat,
            preview,
        }))
    }
}

fn calibrate_drum_gain(
    notes: &[NoteItem],
    bank: &DrumBank,
    gm_filter: Option<&[u8]>,
    sr: u32,
    ref_rms: f32,
) -> f32 {
    let filtered: Vec<&NoteItem> = notes
        .iter()
        .filter(|n| gm_filter.map(|f| f.contains(&n.pitch)).unwrap_or(true))
        .collect();
    if filtered.is_empty() {
        return 1.0;
    }
    let anchor = filtered[filtered.len().min(20).saturating_sub(1)].start_s;
    let t_off = (anchor - 0.5).max(0.0);
    let n_samp = (sr as usize) * 14;
    let mut sl = vec![0.0f32; n_samp];
    let mut sr_b = vec![0.0f32; n_samp];
    for n in filtered {
        if n.start_s < t_off || n.start_s > t_off + 13.5 {
            continue;
        }
        let vl = if n.velocity <= 58 { 0 } else if n.velocity <= 96 { 1 } else { 2 };
        let Some(list) = bank.shots_vel.get(&(n.pitch, vl)).or_else(|| bank.shots_flat.get(&n.pitch)) else {
            continue;
        };
        if list.is_empty() {
            continue;
        }
        let samp = &list[0];
        let i0 = ((n.start_s - t_off) * sr as f64).round() as usize;
        let ln = samp.l.len().min(n_samp.saturating_sub(i0));
        let g = ((n.velocity as f32 / 127.0).powi(2)).max(0.015);
        for k in 0..ln {
            sl[i0 + k] += samp.l[k] * g;
            sr_b[i0 + k] += samp.r[k] * g;
        }
    }
    let live_rms = compute_active_rms_lr(&sl, &sr_b);
    if live_rms > 1e-4 {
        (ref_rms / live_rms).clamp(0.05, 4.0)
    } else {
        1.0
    }
}

#[allow(clippy::too_many_arguments)]
fn calibrate_vst_gain(
    vst: &mut Vst3Instrument,
    param_automation: &mut [AutomationCurve],
    cc_automation: &mut [AutomationCurve],
    hpf: &mut StereoBiquad,
    wah: &mut MutronWah,
    lpf: &mut StereoBiquad,
    notes: &[NoteItem],
    transpose_st: i32,
    sr: u32,
    bpm: f64,
    ref_rms: f32,
) -> f32 {
    // Pick a 2.0s window around the first dense note cluster (or fall back to a C4 test note)
    let mut test_notes: Vec<NoteItem> = Vec::new();
    let mut window_t0 = 0.0f64;
    if !notes.is_empty() {
        let anchor_idx = (notes.len() / 5).min(notes.len() - 1);
        let t0 = notes[anchor_idx].start_s;
        window_t0 = t0;
        for n in notes {
            if n.start_s >= t0 && n.start_s < t0 + 2.0 {
                test_notes.push(NoteItem {
                    start_s: n.start_s - t0 + 0.02,
                    end_s: (n.end_s - t0 + 0.02).min(2.1),
                    pitch: n.pitch,
                    velocity: n.velocity,
                    channel: 0,
                });
            }
        }
    }
    if test_notes.is_empty() {
        test_notes.push(NoteItem {
            start_s: 0.02,
            end_s: 0.60,
            pitch: 60,
            velocity: 96,
            channel: 0,
        });
    }
    let sched = LiveVstTrack::build_note_schedule(&test_notes, sr, transpose_st);
    let tot_frames = (sr as usize) * 2;
    let mut all_l = vec![0.0f32; tot_frames];
    let mut all_r = vec![0.0f32; tot_frames];
    let mut blk_l = [0.0f32; MAX_VST_BLOCK];
    let mut blk_r = [0.0f32; MAX_VST_BLOCK];
    let mut blk_evs = Vec::with_capacity(32);
    let has_auto = !param_automation.is_empty() || !cc_automation.is_empty();
    let mut blk_params = Vec::with_capacity(if has_auto {
        param_automation.len() + cc_automation.len()
    } else {
        0
    });
    for c in param_automation.iter_mut() {
        c.reset_chase();
    }
    for c in cc_automation.iter_mut() {
        c.reset_chase();
    }

    let mut ei = 0usize;
    let mut pos = 0usize;
    let srf = sr as f64;
    while pos < tot_frames {
        let n = (tot_frames - pos).min(MAX_VST_BLOCK);
        let end = pos + n;
        blk_evs.clear();
        while ei < sched.len() && sched[ei].sample_pos < end {
            let e = sched[ei];
            blk_evs.push(MidiNoteEvent {
                sample_offset: (e.sample_pos - pos) as i32,
                channel: 0,
                pitch: e.pitch,
                velocity: e.velocity,
                is_on: e.is_on,
                note_id: e.note_id,
            });
            ei += 1;
        }
        if has_auto {
            blk_params.clear();
            let t_s = (window_t0 + (pos as f64 / srf) - 0.02).max(0.0);
            for c in param_automation.iter_mut() {
                if let Some(val) = c.poll(t_s) {
                    blk_params.push(MidiParamEvent {
                        param_id: c.param_id,
                        sample_offset: 0,
                        value_norm: val,
                    });
                }
            }
            for c in cc_automation.iter_mut() {
                if let Some(val) = c.poll(t_s) {
                    blk_params.push(MidiParamEvent {
                        param_id: c.param_id,
                        sample_offset: 0,
                        value_norm: val,
                    });
                }
            }
            vst.process_block_with_params(&blk_evs, &blk_params, &mut blk_l[..n], &mut blk_r[..n], bpm, true);
        } else {
            vst.process_block(&blk_evs, &mut blk_l[..n], &mut blk_r[..n], bpm, true);
        }
        hpf.process(&mut blk_l[..n], &mut blk_r[..n]);
        wah.process(&mut blk_l[..n], &mut blk_r[..n]);
        lpf.process(&mut blk_l[..n], &mut blk_r[..n]);
        all_l[pos..end].copy_from_slice(&blk_l[..n]);
        all_r[pos..end].copy_from_slice(&blk_r[..n]);
        pos = end;
    }

    let live_rms = compute_active_rms_lr(&all_l, &all_r);
    if live_rms > 1e-4 {
        (ref_rms / live_rms).clamp(0.08, 8.0)
    } else {
        1.0
    }
}

#[cfg(test)]
mod drum_shaper_tests {
    use super::*;

    #[test]
    fn test_parse_drum_dsp_cfg_new_and_backcompat() {
        let empty = serde_json::json!({});
        let def = parse_drum_dsp_cfg(&empty, "02_snare");
        assert_eq!(def.hold_ms, 0.0);
        assert_eq!(def.decay_ms, 0.0);
        assert_eq!(def.open_decay_ms, 0.0);
        assert!((def.width - 1.0).abs() < 1e-6);
        assert!(def.match_eq.is_empty());
        assert!(def.ssd5_mic_scales.is_none());
        assert!(!def.mono_out);

        let full = serde_json::json!({
            "drums": {
                "tracks": {
                    "01_kick": {
                        "engine": "ssd5",
                        "hold_ms": 20.0,
                        "decay_ms": 180.0,
                        "open_decay_ms": 420.0,
                        "width": 0.35,
                        "match_eq": [[65.0, 2.5, 1.1], [170.0, -3.5, 1.2], [3600.0, -2.0, 1.0]],
                        "ssd5_mic_scales": {"Kick In": 0.25, "OH": 0.1}
                    }
                }
            }
        });
        let cfg = parse_drum_dsp_cfg(&full, "01_kick");
        assert_eq!(cfg.hold_ms, 20.0);
        assert_eq!(cfg.decay_ms, 180.0);
        assert_eq!(cfg.open_decay_ms, 420.0);
        assert!((cfg.width - 0.35).abs() < 1e-6);
        assert_eq!(cfg.match_eq.len(), 3);
        let ms = cfg.ssd5_mic_scales.as_ref().unwrap();
        assert!((ms["Kick In"] - 0.25).abs() < 1e-6);
        assert!(cfg.mono_out);
    }

    #[test]
    fn test_live_drum_decay_shaper_and_width() {
        let sr = 48000u32;
        let len = sr as usize; // 1 second constant DC+tone stereo test sample (L=+0.5, R=-0.5)
        let samp = Arc::new(DrumSample {
            l: vec![0.5; len],
            r: vec![-0.5; len],
        });
        let mut shots_flat = HashMap::new();
        shots_flat.insert(38u8, vec![Arc::clone(&samp)]);
        shots_flat.insert(46u8, vec![Arc::clone(&samp)]);
        let bank = Arc::new(DrumBank {
            shots_vel: HashMap::new(),
            shots_flat,
            preview: HashMap::new(),
        });

        let mut dsp = DrumTrackDspCfg::default();
        dsp.hold_ms = 20.0;
        dsp.decay_ms = 100.0;
        dsp.open_decay_ms = 300.0;
        dsp.width = 0.5;
        dsp.match_eq = vec![[1000.0, 3.0, 1.0]];

        let mut ld = LiveDrumTrack::new(
            "02_snare".to_string(),
            sr,
            Some(bank),
            None,
            None,
            None,
            1.0,
            &dsp,
        );
        ld.trigger_hit(38, 127, 0);

        let mut l = vec![0.0f32; 4800]; // 100 ms
        let mut r = vec![0.0f32; 4800];
        let mut pos = 0;
        while pos < l.len() {
            let n = (l.len() - pos).min(MAX_VST_BLOCK);
            ld.render_block(&[], &mut l[pos..pos + n], &mut r[pos..pos + n]);
            pos += n;
        }
        // Width 0.5 halves side energy (L=-R -> L should be half amplitude of full stereo!)
        assert!((l[200] + r[200]).abs() < 1e-5);
        assert!(l[200].abs() > 0.20 && l[200].abs() < 0.30);

        // Render another 150ms -> at 250ms total (= 230ms after 20ms hold > 2.0*decay_ms), voice auto-kills (< 1e-4)!
        let mut l2 = vec![0.0f32; 7200];
        let mut r2 = vec![0.0f32; 7200];
        let mut pos2 = 0;
        while pos2 < l2.len() {
            let n = (l2.len() - pos2).min(MAX_VST_BLOCK);
            ld.render_block(&[], &mut l2[pos2..pos2 + n], &mut r2[pos2..pos2 + n]);
            pos2 += n;
        }
        assert!(l2[7199].abs() < 1e-4);
        assert!(!ld.has_active_voices());

        // Trigger open pitch (GM 46) -> uses open_decay_ms=300ms so still active at 250ms!
        ld.trigger_hit(46, 127, 0);
        let mut lo = vec![0.0f32; 12000];
        let mut ro = vec![0.0f32; 12000];
        let mut po = 0;
        while po < lo.len() {
            let n = (lo.len() - po).min(MAX_VST_BLOCK);
            ld.render_block(&[], &mut lo[po..po + n], &mut ro[po..po + n]);
            po += n;
        }
        assert!(ld.has_active_voices());
    }

    #[test]
    fn test_crest_soft_clipper_matches_peak_and_rms() {
        let sr = 48000u32;
        let n = 48000usize; // 1.0s
        let mut wet_l = vec![0.0f32; n];
        let mut live_l = vec![0.0f32; n];
        // Synthetic snare hits at 0.1s, 0.4s, 0.7s:
        // Wet = compressed/tape-clipped (peak 0.25, broad body); Live = uncompressed spike (peak 0.80, fast attack)
        let mut hits = Vec::new();
        for &t_s in &[0.10, 0.40, 0.70] {
            hits.push(NoteItem { start_s: t_s, end_s: t_s + 0.12, pitch: 38, velocity: 120, channel: 9 });
            let i0 = (t_s * sr as f64) as usize;
            for k in 0..4800 {
                let tk = k as f32 / sr as f32;
                let w_val = (0.25 * (-tk / 0.045).exp()).min(0.22);
                let l_val = 0.80 * (-tk / 0.008).exp() + 0.22 * (-tk / 0.045).exp();
                wet_l[i0 + k] = w_val;
                live_l[i0 + k] = l_val;
            }
        }
        let wet_r = wet_l.clone();
        let live_r = live_l.clone();
        let cfg = DrumTrackDspCfg::default();
        let (gain, ceil) = solve_hit_window_gain_and_crest("02_snare", sr, &hits, &live_l, &live_r, &wet_l, &wet_r, &cfg);
        assert!(ceil > 0.05 && ceil < 0.45, "Expected solved tape ceiling, got {}", ceil);
        // Check clipped peak matches target ~0.22 within 15%!
        let out_pk = live_l.iter().map(|&x| (ceil * ((x * gain) / ceil).tanh()).abs()).fold(0.0f32, f32::max);
        assert!((out_pk - 0.22).abs() < 0.04, "Expected clipped peak near 0.22, got {}", out_pk);
    }

    #[test]
    fn test_render_clip_over_300s_and_spectrasonics_init_guard() {
        // Stage 4B-2 Arm 1: uncapped >300s rendering (e.g. 414.97s full song) must NOT truncate at 300s!
        let (i0, frames_415) = compute_render_clip_bounds(44100, 0.0, 414.97);
        assert_eq!(i0, 0);
        assert_eq!(frames_415, (414.97 * 44100.0f64).round() as usize);
        assert!(frames_415 > 44100 * 414);
        let (_, frames_cap) = compute_render_clip_bounds(44100, 0.0, 3600.0);
        assert_eq!(frames_cap, 44100 * MAX_RENDER_CLIP_SECS);

        // Spectrasonics __INIT__ placeholder must skip .db extraction cleanly (no HTTP 500!)
        assert!(!should_load_spectrasonics_patch(None));
        assert!(!should_load_spectrasonics_patch(Some("")));
        assert!(!should_load_spectrasonics_patch(Some("__INIT__")));
        assert!(!should_load_spectrasonics_patch(Some(" __init__ ")));
        assert!(should_load_spectrasonics_patch(Some("Bass Instruments/1.5/Acoustic - Trilian 1950s.prt_trl")));
    }

    #[test]
    fn test_headless_engine_zero_wasapi_and_command_pump() {
        let ws = std::env::temp_dir().join("stem_desk_headless_unit_test");
        let engine = AudioEngine::new_with_mode(ws, true).expect("headless AudioEngine init");
        let st = engine.get_status();
        assert_eq!(st.hostapi, "Headless Null Audio");
        assert!(st.stream_active, "headless stream_active must be true");
        assert!(st.devices.is_empty(), "headless mode must NOT enumerate WASAPI devices");
        assert_eq!(st.sr, 48000);
        assert!(st.device_name.contains("Headless"));

        // open_device must be a clean no-op in headless mode (zero WASAPI calls)
        let st2 = engine.open_device(None, Some("NonExistentDevice")).expect("headless open_device no-op");
        assert_eq!(st2.hostapi, "Headless Null Audio");
        assert!(st2.devices.is_empty());

        // Verify headless-cmd-pump drains EngineCmd queue cleanly (Stop / Seek)
        engine.play(Some(0.0));
        engine.stop();
        std::thread::sleep(Duration::from_millis(30));
        let tel = engine.get_telemetry();
        assert!(!tel.playing, "headless-cmd-pump must drain Stop command");
        drop(engine);
    }
}
