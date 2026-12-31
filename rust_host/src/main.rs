mod audio_engine;
mod dsp;
mod http_bridge;
mod patch_loader;
mod sfz_engine;
mod vst3_engine;

use anyhow::{Context, Result};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use audio_engine::AudioEngine;
use dsp::MutronWah;
use patch_loader::{
    extract_spectrasonics_patch, parse_midi_file, read_surge_fxp_state, resolve_surge_fxp,
    MidiTrackData,
};
use vst3_engine::{MidiNoteEvent, MidiParamEvent, Vst3Instrument};

fn render_midi_slice_offline(
    inst: &mut Vst3Instrument,
    midi: &MidiTrackData,
    t_start: f64,
    t_end: f64,
    transpose_st: i32,
    bpm: f64,
    mut post_fn: impl FnMut(&mut [f32], &mut [f32]),
) -> (Vec<f32>, Vec<f32>, f64, f64, usize) {
    let sr = inst.sample_rate;
    let block = inst.max_block;
    let total_frames = ((t_end - t_start).max(0.1) * sr).round() as usize;

    // Build sample-indexed events relative to t_start
    let mut note_evs: Vec<(usize, u8, MidiNoteEvent)> = Vec::new(); // (sample, sort_ord, ev)
    let mut next_id: i32 = 10;
    for n in &midi.notes {
        if n.end_s < t_start || n.start_s > t_end {
            continue;
        }
        let s0 = ((n.start_s - t_start).max(0.0) * sr).round() as usize;
        let s1 = (((n.end_s - t_start).min(t_end - t_start)).max((n.start_s - t_start).max(0.0) + 0.03) * sr).round() as usize;
        let pitch = (n.pitch as i32 + transpose_st).clamp(0, 127) as u8;
        let nid = next_id;
        next_id += 1;
        note_evs.push((
            s0,
            2,
            MidiNoteEvent {
                sample_offset: 0,
                channel: 0,
                pitch,
                velocity: n.velocity.max(1),
                is_on: true,
                note_id: nid,
            },
        ));
        note_evs.push((
            s1.max(s0 + 16),
            0,
            MidiNoteEvent {
                sample_offset: 0,
                channel: 0,
                pitch,
                velocity: 0,
                is_on: false,
                note_id: nid,
            },
        ));
    }
    note_evs.sort_by_key(|x| (x.0, x.1));

    let mut param_evs: Vec<(usize, MidiParamEvent)> = Vec::new();
    if let Some(pb_pid) = inst.pitch_bend_param_id() {
        let mut prior_pb: Option<f64> = None;
        let mut has_at_zero = false;
        for pb in &midi.pitch_bends {
            let norm = ((pb.value as f64 + 8192.0) / 16383.0).clamp(0.0, 1.0);
            if pb.time_s < t_start {
                prior_pb = Some(norm);
                continue;
            }
            if pb.time_s <= t_end {
                let s = ((pb.time_s - t_start) * sr).round() as usize;
                if s == 0 {
                    has_at_zero = true;
                }
                param_evs.push((
                    s,
                    MidiParamEvent {
                        param_id: pb_pid,
                        sample_offset: 0,
                        value_norm: norm,
                    },
                ));
            }
        }
        if !has_at_zero {
            if let Some(norm) = prior_pb {
                param_evs.push((
                    0,
                    MidiParamEvent {
                        param_id: pb_pid,
                        sample_offset: 0,
                        value_norm: norm,
                    },
                ));
            }
        }
    }
    for cc in &midi.ccs {
        if cc.time_s >= t_start && cc.time_s <= t_end {
            if let Some(pid) = inst.cc_param_id(cc.cc) {
                let s = ((cc.time_s - t_start) * sr).round() as usize;
                param_evs.push((
                    s,
                    MidiParamEvent {
                        param_id: pid,
                        sample_offset: 0,
                        value_norm: (cc.value as f64 / 127.0).clamp(0.0, 1.0),
                    },
                ));
            }
        }
    }
    param_evs.sort_by_key(|x| x.0);

    let mut out_l = vec![0.0f32; total_frames];
    let mut out_r = vec![0.0f32; total_frames];
    let mut blk_l = vec![0.0f32; block];
    let mut blk_r = vec![0.0f32; block];
    let mut blk_notes: Vec<MidiNoteEvent> = Vec::with_capacity(64);
    let mut blk_params: Vec<MidiParamEvent> = Vec::with_capacity(64);

    let mut ni = 0usize;
    let mut pi = 0usize;
    let mut sum_ms = 0.0f64;
    let mut max_ms = 0.0f64;
    let mut blocks = 0usize;

    let mut pos = 0usize;
    while pos < total_frames {
        let n = (total_frames - pos).min(block);
        let blk_end = pos + n;
        blk_notes.clear();
        while ni < note_evs.len() && note_evs[ni].0 < blk_end {
            let mut ev = note_evs[ni].2;
            ev.sample_offset = (note_evs[ni].0.saturating_sub(pos)) as i32;
            blk_notes.push(ev);
            ni += 1;
        }
        blk_params.clear();
        while pi < param_evs.len() && param_evs[pi].0 < blk_end {
            let mut pe = param_evs[pi].1;
            pe.sample_offset = (param_evs[pi].0.saturating_sub(pos)) as i32;
            blk_params.push(pe);
            pi += 1;
        }

        let t0 = Instant::now();
        inst.process_block_with_params(
            &blk_notes,
            &blk_params,
            &mut blk_l[..n],
            &mut blk_r[..n],
            bpm,
            true,
        );
        post_fn(&mut blk_l[..n], &mut blk_r[..n]);
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        sum_ms += dt_ms;
        if dt_ms > max_ms {
            max_ms = dt_ms;
        }
        blocks += 1;

        out_l[pos..blk_end].copy_from_slice(&blk_l[..n]);
        out_r[pos..blk_end].copy_from_slice(&blk_r[..n]);
        pos = blk_end;
    }

    let avg_ms = if blocks > 0 { sum_ms / blocks as f64 } else { 0.0 };
    (out_l, out_r, avg_ms, max_ms, note_evs.len() / 2)
}

fn write_stereo_wav(path: &Path, sr: u32, l: &[f32], r: &[f32]) -> Result<(f32, f32, bool)> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: sr,
        bits_per_sample: 24,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)
        .with_context(|| format!("Failed creating WAV {:?}", path))?;
    let mut peak = 0.0f32;
    let mut sum_sq = 0.0f64;
    let mut all_finite = true;
    let scale = 8388607.0f32;
    for i in 0..l.len().min(r.len()) {
        let sl = l[i];
        let sr_v = r[i];
        if !sl.is_finite() || !sr_v.is_finite() {
            all_finite = false;
        }
        let cl = sl.clamp(-0.999, 0.999);
        let cr = sr_v.clamp(-0.999, 0.999);
        peak = peak.max(cl.abs()).max(cr.abs());
        sum_sq += 0.5 * ((cl as f64) * (cl as f64) + (cr as f64) * (cr as f64));
        writer.write_sample((cl * scale) as i32)?;
        writer.write_sample((cr * scale) as i32)?;
    }
    writer.finalize()?;
    let rms = (sum_sq / (l.len().max(1) as f64)).sqrt() as f32;
    Ok((peak, rms, all_finite))
}

fn run_self_test() -> Result<()> {
    let sr = 48000.0;
    let block = 512usize;
    let scratch_dir = Path::new(
        r"<SCRATCH_DIR>",
    );
    let midi_dir = Path::new(
        r"<DOT_WORKSPACE>\soul-midi-pipeline\handoff_ordinary_toro_v6\midi\tracks",
    );

    println!("============================================================");
    println!("  STEM DESK RUST HOST — LIVE VST3 SELF-TEST (48 kHz / 512)");
    println!("============================================================");

    // -------------------------------------------------------------------------
    // TEST 1: Spectrasonics Trilian.vst3 + Live Mu-Tron III Auto-Wah
    // -------------------------------------------------------------------------
    let trilian_path = Path::new(r"C:\Program Files\Common Files\VST3\Trilian.vst3");
    println!("\n[1/2] Loading Trilian.vst3 from {:?}...", trilian_path);
    let t_load = Instant::now();
    let mut trilian = Vst3Instrument::load(trilian_path, sr, block)?;
    println!(
        "  Loaded '{}' in {:.2}s (params={}, pb_pid={:?}, cc64_pid={:?})",
        trilian.name,
        t_load.elapsed().as_secs_f64(),
        trilian.param_count(),
        trilian.pitch_bend_param_id(),
        trilian.cc_param_id(64)
    );

    let patch_sub =
        "Bass Instruments/Studio Bass/Studio Warm/Full Range mappings/Fingered - Studio Bass Warm.prt_trl";
    let patch_blob = extract_spectrasonics_patch("trilian", "Trilian Library.db", patch_sub)?;
    println!(
        "  Extracted Trilian patch '{}' ({} bytes). Injecting XML + STEAM preload...",
        patch_sub,
        patch_blob.len()
    );
    let t_patch = Instant::now();
    trilian.load_spectrasonics_patch_xml(&patch_blob, 3500)?;
    println!("  Patch injected & preloaded in {:.2}s", t_patch.elapsed().as_secs_f64());

    let bass_midi = parse_midi_file(&midi_dir.join("02_bass.mid"))?;
    println!(
        "  Parsed 02_bass.mid ({} notes, {} pitch bends, {} CCs)",
        bass_midi.notes.len(),
        bass_midi.pitch_bends.len(),
        bass_midi.ccs.len()
    );

    let mut wah = MutronWah::new(sr as f32);
    wah.enabled = true;
    wah.min_hz = 80.5;
    wah.max_hz = 2247.5;
    wah.q = 2.8;
    wah.sens = 1.15;
    wah.atk_ms = 8.0;
    wah.rel_ms = 240.0;
    wah.drive = 1.55;
    wah.mix = 0.92;

    let (tl, tr, t_avg_ms, t_max_ms, t_notes) =
        render_midi_slice_offline(&mut trilian, &bass_midi, 22.0, 26.5, 12, 115.0, |l, r| {
            wah.process(l, r);
        });
    let trilian_wav = scratch_dir.join("rust_trilian_live_test.wav");
    let (t_pk, t_rms, t_fin) = write_stereo_wav(&trilian_wav, sr as u32, &tl, &tr)?;
    let t_pk_db = 20.0 * (t_pk.max(1e-9)).log10();
    let t_rms_db = 20.0 * (t_rms.max(1e-9)).log10();
    println!(
        "  Trilian+Wah (4.5s, {} notes): peak={:.2} dBFS, rms={:.2} dBFS, finite={}, avg={:.3} ms/blk, max={:.3} ms/blk (budget=10.67 ms)",
        t_notes, t_pk_db, t_rms_db, t_fin, t_avg_ms, t_max_ms
    );
    println!("  Wrote {:?}", trilian_wav);
    drop(trilian);

    // -------------------------------------------------------------------------
    // TEST 2: Surge XT.vst3 + Warm Pad.fxp + param_overrides
    // -------------------------------------------------------------------------
    let surge_path = Path::new(
        r"<LOCALAPPDATA>\Programs\Common\VST3\Surge Synth Team\Surge XT.vst3",
    );
    println!("\n[2/2] Loading Surge XT.vst3 from {:?}...", surge_path);
    let t_sload = Instant::now();
    let mut surge = Vst3Instrument::load(surge_path, sr, block)?;
    println!(
        "  Loaded '{}' in {:.2}s (params={}, pb_pid={:?}, cc64_pid={:?})",
        surge.name,
        t_sload.elapsed().as_secs_f64(),
        surge.param_count(),
        surge.pitch_bend_param_id(),
        surge.cc_param_id(64)
    );

    let fxp_path = resolve_surge_fxp(
        "patches_3rdparty/LinnStrument MPE/Pads/Warm Pad.fxp",
        Some(Path::new(r"<DOT_WORKSPACE>")),
    )?;
    let sub3 = read_surge_fxp_state(&fxp_path)?;
    let mut overrides: HashMap<String, serde_json::Value> = HashMap::new();
    overrides.insert("a_filter_1_type".into(), serde_json::json!("LP 24 dB"));
    overrides.insert("b_filter_1_type".into(), serde_json::json!("LP 24 dB"));
    overrides.insert("a_filter_1_cutoff".into(), serde_json::json!(0.38));
    overrides.insert("b_filter_1_cutoff".into(), serde_json::json!(0.38));
    overrides.insert("a_amp_eg_attack".into(), serde_json::json!(0.04));
    overrides.insert("b_amp_eg_attack".into(), serde_json::json!(0.04));
    overrides.insert("a_amp_eg_release".into(), serde_json::json!(0.52));
    overrides.insert("b_amp_eg_release".into(), serde_json::json!(0.52));

    let applied = surge.load_surge_fxp(sub3, 2.0, &overrides)?;
    println!(
        "  Loaded {:?} and applied {}/{} param_overrides!",
        fxp_path,
        applied,
        overrides.len()
    );

    let pad_midi = parse_midi_file(&midi_dir.join("04_other_synth_pad.mid"))?;
    println!(
        "  Parsed 04_other_synth_pad.mid ({} notes, {} pitch bends, {} CCs)",
        pad_midi.notes.len(),
        pad_midi.pitch_bends.len(),
        pad_midi.ccs.len()
    );

    let (sl, sr_v, s_avg_ms, s_max_ms, s_notes) =
        render_midi_slice_offline(&mut surge, &pad_midi, 106.0, 110.0, 0, 115.0, |_, _| {});
    let surge_wav = scratch_dir.join("rust_surge_live_test.wav");
    let (s_pk, s_rms, s_fin) = write_stereo_wav(&surge_wav, sr as u32, &sl, &sr_v)?;
    let s_pk_db = 20.0 * (s_pk.max(1e-9)).log10();
    let s_rms_db = 20.0 * (s_rms.max(1e-9)).log10();
    println!(
        "  Surge XT Warm Pad (4.0s, {} notes): peak={:.2} dBFS, rms={:.2} dBFS, finite={}, avg={:.3} ms/blk, max={:.3} ms/blk (budget=10.67 ms)",
        s_notes, s_pk_db, s_rms_db, s_fin, s_avg_ms, s_max_ms
    );
    println!("  Wrote {:?}", surge_wav);

    Ok(())
}

fn resolve_workspace_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        // .../dot/stem-desk-host/target/release/stem-desk-host.exe -> .../dot
        let mut cur = exe.parent();
        for _ in 0..5 {
            if let Some(p) = cur {
                if p.join("agent-sound-search").is_dir() {
                    return p.to_path_buf();
                }
                cur = p.parent();
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        if cwd.join("agent-sound-search").is_dir() {
            return cwd;
        }
        if let Some(p) = cwd.parent() {
            if p.join("agent-sound-search").is_dir() {
                return p.to_path_buf();
            }
        }
    }
    PathBuf::from(r"<DOT_WORKSPACE>")
}

fn run_serve(args: &[String]) -> Result<()> {
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8766;
    let mut song_slug: Option<String> = None;
    let mut device_name: Option<String> = None;
    let mut workspace: Option<PathBuf> = None;
    let mut headless = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--host" if i + 1 < args.len() => {
                host = args[i + 1].clone();
                i += 2;
            }
            "--port" if i + 1 < args.len() => {
                port = args[i + 1].parse().unwrap_or(8766);
                i += 2;
            }
            "--song" if i + 1 < args.len() => {
                song_slug = Some(args[i + 1].clone());
                i += 2;
            }
            "--device" if i + 1 < args.len() => {
                device_name = Some(args[i + 1].clone());
                i += 2;
            }
            "--workspace" if i + 1 < args.len() => {
                workspace = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--headless" => {
                headless = true;
                i += 1;
            }
            _ => i += 1,
        }
    }

    let ws = workspace.unwrap_or_else(resolve_workspace_dir);
    println!("============================================================");
    if headless {
        println!("  STEM DESK NATIVE RUST HEADLESS VST3 RENDER HOST (ZERO WASAPI)");
    } else {
        println!("  STEM DESK NATIVE RUST WASAPI + REAL-TIME VST3 HOST");
    }
    println!("  Workspace: {:?}", ws);
    println!("  Endpoint : http://{}:{}", host, port);
    println!("============================================================");

    let engine = AudioEngine::new_with_mode(ws, headless)?;
    if !headless {
        if let Some(ref dev) = device_name {
            if let Err(e) = engine.open_device(None, Some(dev)) {
                eprintln!("[RustAudio] WARN requested device '{}' failed: {:#}", dev, e);
            }
        }
    } else if let Some(ref dev) = device_name {
        println!("[RustAudio] Headless mode active — ignoring --device '{}'", dev);
    }

    if let Some(slug) = song_slug {
        engine.load_song_blocking(&slug, None, None, None, true)?;
    }

    http_bridge::serve_http(engine, &host, port)
}

fn run_test_ssd5() -> Result<()> {
    let dll = PathBuf::from(r"C:\Program Files\Common Files\VST3\SSDSampler5.vst3");
    let lib = PathBuf::from(r"<USER_DOCUMENTS>\SSD5\SSD5Library");
    let kit = lib.join(r"DrumKitPresets\SSD 5 Deluxe 2.lib\01 Rock Kits.typ\Deluxe 2 Free Dry'n Tight.ssd5kit");
    let mop = lib.join(r"MixerOutputPresets\01 Everything on One Stereo.mop");
    let midi_p = PathBuf::from(r"<DOT_WORKSPACE>\soul-midi-pipeline\handoff_ordinary_toro_v6\midi\tracks\01_drums_adaptive_kit.mid");
    let out_wav = PathBuf::from(r"<SCRATCH_DIR>\rust_ssd5_dry_tight_22_38.wav");

    let sr = 48000.0;
    let block = 512usize;
    let t0 = Instant::now();
    println!("[SSD5Test] Loading {:?}...", dll);
    let mut inst = Vst3Instrument::load(&dll, sr, block)?;
    println!(
        "[SSD5Test] Loaded '{}' in {:.2}s | out_buses={}",
        inst.name,
        t0.elapsed().as_secs_f64(),
        inst.out_bus_count()
    );

    // Load ONLY Kick (0), Snare Gth (1), Hi-Hat (6), Snare 01a (12) for fast load!
    let t1 = Instant::now();
    inst.load_ssd5_kit_file(&kit, Some(&mop), Some(&[0, 1, 6, 12]), 0.85, None, None, None, 3500)?;
    println!("[SSD5Test] Kit loaded + Win32 pumped in {:.2}s", t1.elapsed().as_secs_f64());

    // Quick bus check on Kick (36), Snare (38), Hat (42)
    let mut bl = vec![0.0f32; block];
    let mut br = vec![0.0f32; block];
    let mut bus_max: HashMap<usize, f32> = HashMap::new();
    let test_evs = [
        MidiNoteEvent { sample_offset: 0, channel: 0, pitch: 36, velocity: 120, is_on: true, note_id: 1 },
        MidiNoteEvent { sample_offset: 100, channel: 0, pitch: 38, velocity: 120, is_on: true, note_id: 2 },
        MidiNoteEvent { sample_offset: 200, channel: 0, pitch: 42, velocity: 110, is_on: true, note_id: 3 },
    ];
    inst.process_block(&test_evs, &mut bl, &mut br, 117.5, true);
    for (bi, pk) in inst.out_bus_peaks(block) {
        let e = bus_max.entry(bi).or_insert(0.0);
        *e = e.max(pk);
    }
    for _ in 0..40 {
        inst.process_block(&[], &mut bl, &mut br, 117.5, true);
        for (bi, pk) in inst.out_bus_peaks(block) {
            let e = bus_max.entry(bi).or_insert(0.0);
            *e = e.max(pk);
        }
    }
    println!("[SSD5Test] Active output bus peaks on trigger: {:?}", bus_max);

    // Render 22..38s of ordinary_toro Kick+Snare+HH!
    let mut mdata = parse_midi_file(&midi_p)?;
    mdata.notes.retain(|n| matches!(n.pitch, 35 | 36 | 37 | 38 | 39 | 40 | 42 | 44 | 46));
    let (ol, or_v, avg_ms, max_ms, n_cnt) =
        render_midi_slice_offline(&mut inst, &mdata, 22.0, 38.0, 0, 117.5, |_, _| {});
    let (pk, rms, fin) = write_stereo_wav(&out_wav, sr as u32, &ol, &or_v)?;
    println!(
        "[SSD5Test] Rendered 22-38s ({} hits): peak={:.4} ({:.1} dB) rms={:.5} finite={} avg={:.3}ms/blk max={:.3}ms/blk -> {:?}",
        n_cnt,
        pk,
        20.0 * pk.max(1e-9).log10(),
        rms,
        fin,
        avg_ms,
        max_ms,
        out_wav
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--test-ssd5") {
        if let Err(e) = run_test_ssd5() {
            println!("SSD5-TEST ERROR: {:#}", e);
            std::process::exit(2);
        }
        return;
    }
    if args.iter().any(|a| a == "--self-test") {
        if let Err(e) = run_self_test() {
            println!("SELF-TEST ERROR: {:#}", e);
            std::process::exit(2);
        }
        return;
    }
    if args.iter().any(|a| a == "--serve") {
        if let Err(e) = run_serve(&args) {
            eprintln!("SERVE ERROR: {:#}", e);
            std::process::exit(1);
        }
        return;
    }
    println!("Usage: stem-desk-host.exe --self-test | --serve [--host 127.0.0.1] [--port 8766] [--song <slug>] [--device <name>]");
}
