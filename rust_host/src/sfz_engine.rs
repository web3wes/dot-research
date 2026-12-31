use anyhow::{anyhow, Context, Result};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::audio_engine::load_wav_stereo_f32;

/// Decoded, resampled stereo sample buffer stored at WASAPI target sample rate.
#[derive(Debug)]
pub struct SfzSample {
    pub l: Vec<f32>,
    pub r: Vec<f32>,
}

/// One parsed SFZ `<region>` mapped to a specific MIDI key & velocity window.
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct SfzRegion {
    pub key: u8,
    pub lovel: u8,
    pub hivel: u8,
    pub seq_length: u16,
    pub seq_position: u16,
    pub group: u32,
    pub off_by: u32,
    pub off_fast: bool,
    pub gain_l: f32,
    pub gain_r: f32,
    pub sample: Arc<SfzSample>,
}

/// Loaded SFZ multi-velocity / round-robin / choke-group studio drum kit.
#[allow(dead_code)]
#[derive(Debug)]
pub struct SfzKit {
    pub name: String,
    pub path: PathBuf,
    pub by_key: HashMap<u8, Vec<SfzRegion>>,
}

impl SfzKit {
    /// Load and decode all `.flac` and `.wav` samples referenced by an `.sfz` file.
    pub fn load(sfz_path: &Path, target_sr: u32) -> Result<Arc<Self>> {
        let text = std::fs::read_to_string(sfz_path)
            .with_context(|| format!("Failed reading SFZ file {:?}", sfz_path))?;
        let base_dir = sfz_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();

        let mut global_ops: HashMap<String, String> = HashMap::new();
        let mut group_ops: HashMap<String, String> = HashMap::new();
        let mut region_list: Vec<HashMap<String, String>> = Vec::new();
        let mut cur_section = "";
        let mut cur_region: Option<HashMap<String, String>> = None;

        for raw_line in text.lines() {
            // Strip `//` comments
            let line = match raw_line.find("//") {
                Some(idx) => &raw_line[..idx],
                None => raw_line,
            }
            .trim();
            if line.is_empty() {
                continue;
            }

            // Scan headers (<global>, <group>, <region>) and opcodes on this line
            let mut rest = line;
            while !rest.is_empty() {
                rest = rest.trim_start();
                if rest.starts_with('<') {
                    if let Some(end_b) = rest.find('>') {
                        let hdr = rest[1..end_b].trim().to_lowercase();
                        rest = &rest[end_b + 1..];
                        if let Some(r) = cur_region.take() {
                            region_list.push(r);
                        }
                        match hdr.as_str() {
                            "global" => {
                                cur_section = "global";
                                global_ops.clear();
                            }
                            "group" => {
                                cur_section = "group";
                                group_ops.clear();
                            }
                            "region" => {
                                cur_section = "region";
                                let mut merged = global_ops.clone();
                                for (k, v) in &group_ops {
                                    merged.insert(k.clone(), v.clone());
                                }
                                cur_region = Some(merged);
                            }
                            _ => {
                                cur_section = "other";
                            }
                        }
                        continue;
                    }
                }

                // Parse opcodes remaining on this line.
                // Special care: `sample=...` can contain spaces and runs until the next ` <ident>=` or end-of-line.
                let ops = parse_sfz_opcodes(rest);
                for (k, v) in ops {
                    match cur_section {
                        "global" => {
                            global_ops.insert(k, v);
                        }
                        "group" => {
                            group_ops.insert(k, v);
                        }
                        "region" => {
                            if let Some(ref mut r) = cur_region {
                                r.insert(k, v);
                            }
                        }
                        _ => {}
                    }
                }
                break;
            }
        }
        if let Some(r) = cur_region.take() {
            region_list.push(r);
        }

        // Decode unique audio files once and cache via Arc<SfzSample>
        let mut cache: HashMap<(PathBuf, i32, usize), Arc<SfzSample>> = HashMap::new();
        let mut by_key: HashMap<u8, Vec<SfzRegion>> = HashMap::new();
        let mut total_regions = 0usize;

        for r in region_list {
            let Some(sample_rel) = r.get("sample") else {
                continue;
            };
            let sample_clean = sample_rel.trim().replace('\\', "/");
            let p_raw = PathBuf::from(&sample_clean);
            let sample_path = if p_raw.is_absolute() {
                p_raw
            } else {
                base_dir.join(&sample_clean)
            };
            if !sample_path.is_file() {
                eprintln!("[SFZ] WARN missing sample: {:?}", sample_path);
                continue;
            }

            let (lokey, hikey) = if let Some(k) = r.get("key").and_then(|s| parse_note_num(s)) {
                (k, k)
            } else {
                let lo = r.get("lokey").and_then(|s| parse_note_num(s)).unwrap_or(0);
                let hi = r.get("hikey").and_then(|s| parse_note_num(s)).unwrap_or(127);
                (lo, hi)
            };
            if lokey > hikey {
                continue;
            }

            let lovel = r
                .get("lovel")
                .and_then(|s| s.parse::<u8>().ok())
                .unwrap_or(1)
                .clamp(1, 127);
            let hivel = r
                .get("hivel")
                .and_then(|s| s.parse::<u8>().ok())
                .unwrap_or(127)
                .clamp(lovel, 127);
            let seq_length = r
                .get("seq_length")
                .and_then(|s| s.parse::<u16>().ok())
                .unwrap_or(1)
                .max(1);
            let seq_position = r
                .get("seq_position")
                .and_then(|s| s.parse::<u16>().ok())
                .unwrap_or(1)
                .clamp(1, seq_length);
            let group = r
                .get("group")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(0);
            let off_by = r
                .get("off_by")
                .or_else(|| r.get("offby"))
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(0);
            let off_fast = r
                .get("off_mode")
                .map(|s| s.eq_ignore_ascii_case("fast"))
                .unwrap_or(true);
            let pan = r
                .get("pan")
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(0.0)
                .clamp(-100.0, 100.0);
            let vol_db = r
                .get("volume")
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(0.0);
            let tune_ct = r
                .get("tune")
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(0);
            let offset_samp = r
                .get("offset")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(0);

            let cache_key = (sample_path.clone(), tune_ct, offset_samp);
            let sample_arc = if let Some(cached) = cache.get(&cache_key) {
                Arc::clone(cached)
            } else {
                match load_audio_sample_f32(&sample_path, target_sr, tune_ct, offset_samp) {
                    Ok(s) => {
                        let arc = Arc::new(s);
                        cache.insert(cache_key, Arc::clone(&arc));
                        arc
                    }
                    Err(e) => {
                        eprintln!("[SFZ] WARN failed decoding {:?}: {:#}", sample_path, e);
                        continue;
                    }
                }
            };

            let vol_lin = 10.0f32.powf(vol_db / 20.0);
            // Constant-power pan law (-100 = hard L, 0 = center, +100 = hard R)
            let p_norm = (pan + 100.0) * 0.005; // 0..1
            let angle = p_norm * std::f32::consts::FRAC_PI_2;
            let gain_l = vol_lin * angle.cos() * std::f32::consts::SQRT_2;
            let gain_r = vol_lin * angle.sin() * std::f32::consts::SQRT_2;

            for k in lokey..=hikey {
                by_key.entry(k).or_default().push(SfzRegion {
                    key: k,
                    lovel,
                    hivel,
                    seq_length,
                    seq_position,
                    group,
                    off_by,
                    off_fast,
                    gain_l,
                    gain_r,
                    sample: Arc::clone(&sample_arc),
                });
                total_regions += 1;
            }
        }

        if total_regions == 0 {
            return Err(anyhow!("SFZ kit {:?} loaded 0 playable regions", sfz_path));
        }

        // Normalize multi-velocity layers per key to uniform 160 ms RMS so SFZ samples preserve
        // authentic strike timbre (soft/med/hard) without non-uniform sample loudness jumps
        // (e.g., mid-velocity layers normalized +2 dB hotter or low-vel layers double-attenuated)!
        let norm_win = ((0.160 * target_sr as f32).round() as usize).max(64);
        for regs in by_key.values_mut() {
            if regs.len() < 2 {
                continue;
            }
            let max_hivel = regs.iter().map(|r| r.hivel).max().unwrap_or(127);
            let region_rms = |r: &SfzRegion| -> f32 {
                let n = r.sample.l.len().min(r.sample.r.len()).min(norm_win);
                if n == 0 {
                    return 0.0;
                }
                let mut sum_sq = 0.0f64;
                for i in 0..n {
                    let sl = (r.sample.l[i] * r.gain_l) as f64;
                    let sr = (r.sample.r[i] * r.gain_r) as f64;
                    sum_sq += 0.5 * (sl * sl + sr * sr);
                }
                (sum_sq / n as f64).sqrt() as f32
            };
            let mut top_vals: Vec<f32> = regs
                .iter()
                .filter(|r| r.hivel >= max_hivel.saturating_sub(5))
                .map(region_rms)
                .filter(|&v| v > 1e-5)
                .collect();
            if top_vals.is_empty() {
                continue;
            }
            top_vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let top_rms = top_vals[top_vals.len() / 2];
            for r in regs.iter_mut() {
                let rr = region_rms(r);
                if rr > 1e-5 {
                    let scale = (top_rms / rr).clamp(0.25, 4.0);
                    r.gain_l *= scale;
                    r.gain_r *= scale;
                }
            }
        }

        let name = sfz_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("sfz_kit")
            .to_string();
        println!(
            "  [SFZ] Loaded studio kit '{}' ({} regions across {} GM keys, {} unique studio samples @ {} Hz)",
            name,
            total_regions,
            by_key.len(),
            cache.len(),
            target_sr
        );

        Ok(Arc::new(Self {
            name,
            path: sfz_path.to_path_buf(),
            by_key,
        }))
    }

    /// Select the matching multi-velocity + round-robin region for `(pitch, vel)`.
    pub fn select_region<'a>(
        &'a self,
        pitch: u8,
        vel: u8,
        rr_counters: &mut HashMap<(u8, u8), u16>,
    ) -> Option<&'a SfzRegion> {
        let regs = self.by_key.get(&pitch)?;
        if regs.is_empty() {
            return None;
        }
        let v = vel.clamp(1, 127);

        // Gather all regions matching velocity window
        let matched: Vec<&SfzRegion> = regs
            .iter()
            .filter(|r| v >= r.lovel && v <= r.hivel)
            .collect();

        // Fallback to nearest velocity band if a gap exists in the SFZ definition
        if matched.is_empty() {
            let best = regs
                .iter()
                .min_by_key(|r| {
                    if v < r.lovel {
                        r.lovel - v
                    } else {
                        v.saturating_sub(r.hivel)
                    }
                })?;
            return Some(best);
        }

        if matched.len() == 1 {
            return Some(matched[0]);
        }

        // Round-robin cycling keyed by `(pitch, first_lovel)`
        let layer_id = matched[0].lovel;
        let rr_key = (pitch, layer_id);
        let cur = *rr_counters.get(&rr_key).unwrap_or(&0);
        let seq_len = matched
            .iter()
            .map(|r| r.seq_length)
            .max()
            .unwrap_or(matched.len() as u16)
            .max(1);
        let want_pos = (cur % seq_len) + 1;
        rr_counters.insert(rr_key, cur.wrapping_add(1));

        if let Some(r) = matched.iter().find(|r| r.seq_position == want_pos) {
            Some(*r)
        } else {
            Some(matched[(cur as usize) % matched.len()])
        }
    }

    /// Pick a mid/high preview sample for Piano Roll click auditions.
    pub fn preview_region(&self, pitch: u8) -> Option<&SfzRegion> {
        let mut dummy = HashMap::new();
        self.select_region(pitch, 100, &mut dummy)
    }
}

fn parse_note_num(s: &str) -> Option<u8> {
    let t = s.trim();
    if let Ok(n) = t.parse::<u8>() {
        return Some(n.min(127));
    }
    // Optional note-name syntax (e.g., c3, f#2)
    let b = t.as_bytes();
    if b.len() < 2 {
        return None;
    }
    let base: i32 = match (b[0] as char).to_ascii_lowercase() {
        'c' => 0,
        'd' => 2,
        'e' => 4,
        'f' => 5,
        'g' => 7,
        'a' => 9,
        'b' => 11,
        _ => return None,
    };
    let mut idx = 1usize;
    let mut acc = 0i32;
    if idx < b.len() && b[idx] == b'#' {
        acc = 1;
        idx += 1;
    } else if idx < b.len() && (b[idx] == b'b' || b[idx] == b'B') {
        acc = -1;
        idx += 1;
    }
    let oct: i32 = t[idx..].parse().ok()?;
    let midi = (oct + 1) * 12 + base + acc;
    Some(midi.clamp(0, 127) as u8)
}

fn parse_sfz_opcodes(line: &str) -> Vec<(String, String)> {
    // Find all `key=` token starts where `key` is ASCII alphanumeric/underscore preceded by start-of-line or whitespace
    let bytes = line.as_bytes();
    let mut spans: Vec<(usize, usize, String)> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        if i > start && i < bytes.len() && bytes[i] == b'=' {
            let key = line[start..i].to_lowercase();
            spans.push((start, i + 1, key));
            i += 1;
        } else {
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
        }
    }
    let mut out = Vec::with_capacity(spans.len());
    for idx in 0..spans.len() {
        let (_, val_start, ref key) = spans[idx];
        let val_end = if idx + 1 < spans.len() {
            spans[idx + 1].0
        } else {
            line.len()
        };
        let val = line[val_start..val_end].trim().to_string();
        out.push((key.clone(), val));
    }
    out
}

fn load_audio_sample_f32(
    path: &Path,
    target_sr: u32,
    tune_ct: i32,
    offset_samp: usize,
) -> Result<SfzSample> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase();

    let (mut l, mut r, sr_in) = if ext == "flac" {
        decode_flac_stereo_f32(path)?
    } else {
        let (wl, wr) = load_wav_stereo_f32(path, target_sr)?;
        (wl, wr, target_sr)
    };

    if offset_samp > 0 && offset_samp < l.len() {
        l.drain(0..offset_samp);
        r.drain(0..offset_samp);
    }

    // Apply sample-rate conversion AND optional static `tune` cents shift via Catmull-Rom cubic interpolation
    let pitch_ratio = if tune_ct != 0 {
        2.0f64.powf(tune_ct as f64 / 1200.0)
    } else {
        1.0
    };
    let ratio = ((sr_in as f64) / (target_sr as f64)) * pitch_ratio;
    if (ratio - 1.0).abs() > 1e-6 && l.len() > 2 {
        let (rl, rr) = resample_catmull_rom(&l, &r, ratio);
        l = rl;
        r = rr;
    }

    // Universal leading-silence trim: remove pre-transient dead air (commonly 3-8 ms in raw studio FLAC/WAV
    // drum samples) so every SFZ piece locks within +-1 ms of MIDI onsets even when pitched down!
    let scan_n = ((0.045 * target_sr as f32) as usize).min(l.len());
    let mut pk = 0.0f32;
    for i in 0..scan_n {
        pk = pk.max(l[i].abs()).max(r[i].abs());
    }
    if pk > 1e-4 {
        let thr = pk * 0.04; // -28 dB relative to initial hit peak
        if let Some(first_hit) = (0..scan_n).find(|&i| l[i].abs().max(r[i].abs()) >= thr) {
            let pad = (0.0005 * target_sr as f32) as usize;
            let trim = first_hit.saturating_sub(pad);
            if trim > 4 && trim < l.len() / 2 {
                l.drain(0..trim);
                r.drain(0..trim);
                let fade_in = ((0.00035 * target_sr as f32) as usize).min(l.len() / 8);
                for k in 0..fade_in {
                    let g = (k as f32) / (fade_in.max(1) as f32);
                    l[k] *= g;
                    r[k] *= g;
                }
            }
        }
    }

    // Short 2ms fade-out at buffer end to prevent any click on truncated files
    let tail_fade = ((0.002 * target_sr as f32) as usize).min(l.len() / 4);
    for k in 0..tail_fade {
        let idx = l.len() - 1 - k;
        let g = (k as f32) / (tail_fade.max(1) as f32);
        l[idx] *= g;
        r[idx] *= g;
    }

    Ok(SfzSample { l, r })
}

fn decode_flac_stereo_f32(path: &Path) -> Result<(Vec<f32>, Vec<f32>, u32)> {
    let mut reader =
        claxon::FlacReader::open(path).with_context(|| format!("Failed opening FLAC {:?}", path))?;
    let info = reader.streaminfo();
    let ch = info.channels.max(1) as usize;
    let sr_in = info.sample_rate;
    let bps = info.bits_per_sample.clamp(8, 32);
    let max_v = ((1i64 << (bps - 1)) - 1).max(1) as f32;
    let est_frames = info.samples.unwrap_or(0) as usize;

    let mut l = Vec::with_capacity(est_frames);
    let mut r = Vec::with_capacity(est_frames);
    let mut block_buf = Vec::new();
    let mut blocks = reader.blocks();
    while let Some(blk) = blocks.read_next_or_eof(block_buf)? {
        let n_fr = blk.duration() as usize;
        if ch >= 2 {
            let c0 = blk.channel(0);
            let c1 = blk.channel(1);
            for i in 0..n_fr {
                l.push((c0[i] as f32) / max_v);
                r.push((c1[i] as f32) / max_v);
            }
        } else {
            let c0 = blk.channel(0);
            for i in 0..n_fr {
                let s = (c0[i] as f32) / max_v;
                l.push(s);
                r.push(s);
            }
        }
        block_buf = blk.into_buffer();
    }
    Ok((l, r, sr_in))
}

fn resample_catmull_rom(in_l: &[f32], in_r: &[f32], ratio: f64) -> (Vec<f32>, Vec<f32>) {
    let frames_in = in_l.len().min(in_r.len());
    let frames_out = ((frames_in as f64) / ratio).round().max(1.0) as usize;
    let mut out_l = Vec::with_capacity(frames_out);
    let mut out_r = Vec::with_capacity(frames_out);
    let last = (frames_in.saturating_sub(1)) as isize;

    let at = |buf: &[f32], idx: isize| -> f32 { buf[idx.clamp(0, last) as usize] };

    for i in 0..frames_out {
        let pos = (i as f64) * ratio;
        let idx = pos.floor() as isize;
        let t = (pos - (idx as f64)) as f32;
        let t2 = t * t;
        let t3 = t2 * t;

        let p0l = at(in_l, idx - 1);
        let p1l = at(in_l, idx);
        let p2l = at(in_l, idx + 1);
        let p3l = at(in_l, idx + 2);
        let vl = 0.5
            * ((2.0 * p1l)
                + (-p0l + p2l) * t
                + (2.0 * p0l - 5.0 * p1l + 4.0 * p2l - p3l) * t2
                + (-p0l + 3.0 * p1l - 3.0 * p2l + p3l) * t3);

        let p0r = at(in_r, idx - 1);
        let p1r = at(in_r, idx);
        let p2r = at(in_r, idx + 1);
        let p3r = at(in_r, idx + 2);
        let vr = 0.5
            * ((2.0 * p1r)
                + (-p0r + p2r) * t
                + (2.0 * p0r - 5.0 * p1r + 4.0 * p2r - p3r) * t2
                + (-p0r + 3.0 * p1r - 3.0 * p2r + p3r) * t3);

        out_l.push(vl);
        out_r.push(vr);
    }
    (out_l, out_r)
}
