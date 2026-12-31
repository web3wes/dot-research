use anyhow::{anyhow, Context, Result};
use midly::{MetaMessage, MidiMessage, Smf, Timing, TrackEventKind};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

// =============================================================================
// 1. VST3 Bundle Discovery
// =============================================================================
pub fn find_vst3(name: &str) -> Option<PathBuf> {
    let p = PathBuf::from(name);
    if p.exists() {
        return Some(p);
    }

    let wanted = name
        .to_lowercase()
        .trim_end_matches(".vst3")
        .to_string();

    let mut roots: Vec<PathBuf> = vec![
        PathBuf::from(r"C:\Program Files\Common Files\VST3"),
    ];
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        roots.push(PathBuf::from(local_app).join(r"Programs\Common\VST3"));
    }
    if let Ok(pf) = std::env::var("ProgramFiles") {
        roots.push(PathBuf::from(pf).join(r"Common Files\VST3"));
    }

    let mut exact: Option<PathBuf> = None;
    let mut substr: Option<PathBuf> = None;

    for root in roots {
        if !root.exists() {
            continue;
        }
        walk_vst3_dir(&root, &wanted, &mut exact, &mut substr, 0);
        if exact.is_some() {
            return exact;
        }
    }
    substr
}

fn walk_vst3_dir(
    dir: &Path,
    wanted: &str,
    exact: &mut Option<PathBuf>,
    substr: &mut Option<PathBuf>,
    depth: usize,
) {
    if depth > 4 || exact.is_some() {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        let is_vst3 = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("vst3"))
            .unwrap_or(false);
        if is_vst3 {
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_lowercase();
            if stem == wanted {
                *exact = Some(path);
                return;
            }
            if substr.is_none() && stem.contains(wanted) {
                *substr = Some(path);
            }
        } else if path.is_dir() {
            walk_vst3_dir(&path, wanted, exact, substr, depth + 1);
        }
    }
}

// =============================================================================
// 2. Spectrasonics `.db` Patch Extractor (Trilian, Keyscape, Omnisphere)
// =============================================================================
pub fn find_steam_dir() -> Option<PathBuf> {
    let mut cands: Vec<PathBuf> = Vec::new();
    if let Ok(v) = std::env::var("STEAM_DIR") {
        if !v.is_empty() {
            cands.push(PathBuf::from(v));
        }
    }
    if let Ok(pd) = std::env::var("ProgramData") {
        cands.push(PathBuf::from(pd).join(r"Spectrasonics\STEAM"));
    }
    cands.extend([
        PathBuf::from(r"C:\ProgramData\Spectrasonics\STEAM"),
        PathBuf::from(r"C:\STEAM"),
        PathBuf::from(r"D:\STEAM"),
        PathBuf::from(r"D:\Spectrasonics\STEAM"),
        PathBuf::from(r"E:\STEAM"),
        PathBuf::from(r"E:\Spectrasonics\STEAM"),
    ]);
    cands.into_iter().find(|p| p.is_dir())
}

pub fn find_spectrasonics_factory_dir(product: &str) -> Option<PathBuf> {
    let lower = product.to_lowercase();
    let subdir = match lower.as_str() {
        "trilian" => "Trilian",
        "keyscape" => "Keyscape",
        "omnisphere" => "Omnisphere",
        other => other,
    };
    let steam = find_steam_dir()?;
    let p = steam
        .join(subdir)
        .join("Settings Library")
        .join("Patches")
        .join("Factory");
    if p.is_dir() {
        Some(p)
    } else {
        None
    }
}

fn unescape_xml_attr(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&apos;", "'")
        .replace("&quot;", "\"")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
}

fn extract_xml_attr(tag_body: &str, attr_name: &str) -> Option<String> {
    let pat1 = format!("{}=\"", attr_name);
    if let Some(pos) = tag_body.find(&pat1) {
        let rest = &tag_body[pos + pat1.len()..];
        if let Some(end) = rest.find('"') {
            return Some(unescape_xml_attr(&rest[..end]));
        }
    }
    let pat2 = format!("{}='", attr_name);
    if let Some(pos) = tag_body.find(&pat2) {
        let rest = &tag_body[pos + pat2.len()..];
        if let Some(end) = rest.find('\'') {
            return Some(unescape_xml_attr(&rest[..end]));
        }
    }
    None
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Extract raw `<SynthEngine>...</SynthEngine>` patch bytes from a Spectrasonics `.db` archive.
pub fn extract_spectrasonics_patch(
    product: &str,
    db_name: &str,
    patch_subpath: &str,
) -> Result<Vec<u8>> {
    let fdir = find_spectrasonics_factory_dir(product).ok_or_else(|| {
        anyhow!(
            "Spectrasonics {} STEAM Factory folder not found. Set STEAM_DIR if on an external drive.",
            product
        )
    })?;
    let db_path = fdir.join(db_name);
    if !db_path.is_file() {
        return Err(anyhow!("Spectrasonics DB not found: {:?}", db_path));
    }
    let raw = std::fs::read(&db_path)
        .with_context(|| format!("Failed reading Spectrasonics DB {:?}", db_path))?;

    let marker = b"</FileSystem>";
    let fs_pos = find_bytes(&raw, marker)
        .ok_or_else(|| anyhow!("DB {:?} missing </FileSystem> header", db_path))?;
    let fs_end = fs_pos + marker.len();
    let mut data_base = fs_end;
    if raw.get(data_base..data_base + 2) == Some(b"\r\n") {
        data_base += 2;
    } else if matches!(raw.get(data_base), Some(b'\n') | Some(b'\r')) {
        data_base += 1;
    }

    // Parse `<FileSystem>...</FileSystem>` XML hierarchy (latin1 bytes -> String)
    let header_str: String = raw[..fs_end].iter().map(|&b| b as char).collect();
    let target_norm = patch_subpath.replace('\\', "/");
    let target_lower = target_norm.to_lowercase();

    let mut dir_stack: Vec<String> = Vec::new();
    let mut exact_match: Option<(usize, usize)> = None;
    let mut ci_match: Option<(usize, usize)> = None;

    let bytes = header_str.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            if let Some(rel_end) = header_str[i..].find('>') {
                let tag = header_str[i + 1..i + rel_end].trim();
                let self_closing = tag.ends_with('/');
                if tag.starts_with("/DIR") {
                    dir_stack.pop();
                } else if tag.starts_with("DIR ") || tag == "DIR" {
                    let name = extract_xml_attr(tag, "name").unwrap_or_default();
                    if !self_closing {
                        dir_stack.push(name);
                    }
                } else if tag.starts_with("FILE ") {
                    if let (Some(name), Some(off_s), Some(sz_s)) = (
                        extract_xml_attr(tag, "name"),
                        extract_xml_attr(tag, "offset"),
                        extract_xml_attr(tag, "size"),
                    ) {
                        if let (Ok(off), Ok(sz)) = (off_s.parse::<usize>(), sz_s.parse::<usize>()) {
                            let full = if dir_stack.is_empty() {
                                name
                            } else {
                                format!("{}/{}", dir_stack.join("/"), name)
                            };
                            if full == target_norm {
                                exact_match = Some((data_base + off, sz));
                                break;
                            } else if ci_match.is_none() && full.to_lowercase() == target_lower {
                                ci_match = Some((data_base + off, sz));
                            }
                        }
                    }
                }
                i += rel_end + 1;
                continue;
            }
        }
        i += 1;
    }

    let (off, sz) = exact_match.or(ci_match).ok_or_else(|| {
        anyhow!("Patch not found in {}: {}", db_name, patch_subpath)
    })?;
    if off + sz > raw.len() {
        return Err(anyhow!(
            "Patch bounds ({}..{}) exceed DB length {}",
            off,
            off + sz,
            raw.len()
        ));
    }
    let blob = raw[off..off + sz].to_vec();
    if find_bytes(&blob, b"<SynthEngine").is_none() {
        return Err(anyhow!(
            "Extracted patch missing <SynthEngine>: {} :: {}",
            db_name,
            patch_subpath
        ));
    }
    Ok(blob)
}

// =============================================================================
// 3. Surge XT `.fxp` Patch Discovery & `sub3` Chunk Extraction
// =============================================================================
pub fn find_surge_data_dir(workspace_hint: Option<&Path>) -> Option<PathBuf> {
    let mut cands: Vec<PathBuf> = Vec::new();
    if let Ok(v) = std::env::var("SURGE_DATA_DIR") {
        if !v.is_empty() {
            cands.push(PathBuf::from(v));
        }
    }
    if let Some(ws) = workspace_hint {
        cands.push(ws.join(r"agent-sound-search\third_party\surge\resources\data"));
        cands.push(ws.join(r"third_party\surge\resources\data"));
    }
    if let Ok(pd) = std::env::var("ProgramData") {
        cands.push(PathBuf::from(pd).join("Surge XT"));
    }
    cands.push(PathBuf::from(r"C:\ProgramData\Surge XT"));
    if let Ok(pf) = std::env::var("ProgramFiles") {
        cands.push(PathBuf::from(&pf).join(r"Surge XT\resources\data"));
        cands.push(PathBuf::from(&pf).join(r"Surge Synth Team\Surge XT"));
    }
    if let Ok(la) = std::env::var("LOCALAPPDATA") {
        cands.push(PathBuf::from(la).join("Surge XT"));
    }
    cands
        .into_iter()
        .find(|c| c.join("patches_factory").is_dir() || c.join("patches_3rdparty").is_dir())
}

pub fn resolve_surge_fxp(patch_str: &str, workspace_hint: Option<&Path>) -> Result<PathBuf> {
    let norm = patch_str.replace('\\', "/");
    let direct = PathBuf::from(&norm);
    if direct.is_file() {
        return Ok(direct);
    }

    let mut rel = norm.as_str();
    for marker in ["patches_factory/", "patches_3rdparty/"] {
        if let Some(idx) = norm.find(marker) {
            rel = &norm[idx..];
            break;
        }
    }

    let data_dir = find_surge_data_dir(workspace_hint)
        .ok_or_else(|| anyhow!("Surge XT data directory not found for patch {}", patch_str))?;

    let cand = data_dir.join(rel);
    if cand.is_file() {
        return Ok(cand);
    }

    // Fallback: search by filename inside patches_factory FIRST (and skip MPE unless explicitly requested)
    let fname = Path::new(rel)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(rel);
    let wants_mpe = norm.to_lowercase().contains("mpe") || norm.to_lowercase().contains("linnstrument");
    let order = if norm.contains("patches_3rdparty/") {
        ["patches_3rdparty", "patches_factory"]
    } else {
        ["patches_factory", "patches_3rdparty"]
    };
    for sub in order {
        let root = data_dir.join(sub);
        if let Some(found) = find_file_recursive(&root, fname, 0, wants_mpe) {
            eprintln!(
                "[Surge] WARN patch '{}' not found at exact path — fell back to '{}'",
                patch_str,
                found.display()
            );
            return Ok(found);
        }
    }

    Err(anyhow!(
        "Surge XT patch not found: {} (searched {:?})",
        patch_str,
        data_dir
    ))
}

fn find_file_recursive(dir: &Path, filename: &str, depth: usize, allow_mpe: bool) -> Option<PathBuf> {
    if depth > 5 {
        return None;
    }
    let rd = std::fs::read_dir(dir).ok()?;
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_file() {
            if let Some(n) = p.file_name().and_then(|s| s.to_str()) {
                if n.eq_ignore_ascii_case(filename) {
                    return Some(p);
                }
            }
        } else if p.is_dir() {
            if !allow_mpe {
                if let Some(dn) = p.file_name().and_then(|s| s.to_str()) {
                    let dl = dn.to_lowercase();
                    if dl.contains("mpe") || dl.contains("linnstrument") {
                        continue;
                    }
                }
            }
            if let Some(f) = find_file_recursive(&p, filename, depth + 1, allow_mpe) {
                return Some(f);
            }
        }
    }
    None
}

pub fn read_surge_fxp_state(fxp_path: &Path) -> Result<Vec<u8>> {
    let raw = std::fs::read(fxp_path)
        .with_context(|| format!("Failed reading Surge XT .fxp {:?}", fxp_path))?;
    if let Some(idx) = find_bytes(&raw, b"sub3") {
        let mut sub3 = raw[idx..].to_vec();
        // Upgrade restrictive low polyphony limits (2 <= polylimit < 32, e.g. factory `Jim.fxp` polylimit=8)
        // to 32 voices so dense polyphonic MIDI chords never suffer Surge XT voice-stealing step clicks!
        // Preserves `polylimit="1"` monophonic bass/lead presets strictly untouched.
        if sub3.len() >= 32 {
            let xml_sz = u32::from_le_bytes([sub3[4], sub3[5], sub3[6], sub3[7]]) as usize;
            if xml_sz > 0 && 32 + xml_sz <= sub3.len() {
                if let Ok(xml_str) = std::str::from_utf8(&sub3[32..32 + xml_sz]) {
                    if let Some(tag_pos) = xml_str.find("<polylimit ") {
                        if let Some(tag_end_rel) = xml_str[tag_pos..].find('>') {
                            let tag_slice = &xml_str[tag_pos..tag_pos + tag_end_rel + 1];
                            if let Some(val_pos) = tag_slice.find("value=\"") {
                                let num_start = val_pos + "value=\"".len();
                                if let Some(q_rel) = tag_slice[num_start..].find('"') {
                                    let num_str = &tag_slice[num_start..num_start + q_rel];
                                    if let Ok(cur_poly) = num_str.parse::<u32>() {
                                        if (2..32).contains(&cur_poly) {
                                            let abs_start = tag_pos + num_start;
                                            let abs_end = abs_start + q_rel;
                                            let mut new_xml = String::with_capacity(xml_str.len() + 2);
                                            new_xml.push_str(&xml_str[..abs_start]);
                                            new_xml.push_str("32");
                                            new_xml.push_str(&xml_str[abs_end..]);
                                            let new_xml_bytes = new_xml.as_bytes();
                                            let new_xml_sz = new_xml_bytes.len() as u32;
                                            let wt_tail = &sub3[32 + xml_sz..];
                                            let mut patched = Vec::with_capacity(32 + new_xml_bytes.len() + wt_tail.len());
                                            patched.extend_from_slice(&sub3[..4]);
                                            patched.extend_from_slice(&new_xml_sz.to_le_bytes());
                                            patched.extend_from_slice(&sub3[8..32]);
                                            patched.extend_from_slice(new_xml_bytes);
                                            patched.extend_from_slice(wt_tail);
                                            sub3 = patched;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return Ok(sub3);
    }
    if let Some(idx) = find_bytes(&raw, b"<patch") {
        return Ok(raw[idx..].to_vec());
    }
    Err(anyhow!(
        "Surge XT .fxp {:?} contains neither 'sub3' chunk nor '<patch' XML",
        fxp_path
    ))
}

// =============================================================================
// 3B. Generic VST3 / Kontakt `.vststate` (JUCE `VC2!` or raw IComponent) Loader
// =============================================================================
pub fn decode_juce_base64(text: &str) -> Result<Vec<u8>> {
    const ALPHABET: &[u8] = b".ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+";
    let s = text.trim();
    let (num_str, data) = s
        .split_once('.')
        .ok_or_else(|| anyhow!("Invalid JUCE base64 string (missing '.' length prefix)"))?;
    let num_bytes: usize = num_str
        .trim()
        .parse()
        .with_context(|| format!("Invalid JUCE base64 byte count '{}'", num_str))?;
    if num_bytes == 0 {
        return Ok(Vec::new());
    }
    let mut lut = [255u8; 256];
    for (i, &ch) in ALPHABET.iter().enumerate() {
        lut[ch as usize] = i as u8;
    }
    let mut out = vec![0u8; num_bytes];
    let mut pos = 0usize;
    let mut bit_pos = 0u8;
    for &b in data.as_bytes() {
        let val = lut[b as usize];
        if val == 255 {
            continue;
        }
        for bit in 0..6u8 {
            if pos < num_bytes && ((val >> bit) & 1) != 0 {
                out[pos] |= 1u8 << bit_pos;
            }
            bit_pos += 1;
            if bit_pos == 8 {
                bit_pos = 0;
                pos += 1;
            }
        }
    }
    Ok(out)
}

/// Unpack either a JUCE `VC2!` `<VST3PluginState>` blob (from `pedalboard` / `sync_plugins.py capture`)
/// or a raw VST3 `IComponent` binary chunk -> `(icomponent_bytes, optional_ieditcontroller_bytes)`.
pub fn unpack_vst3_state_bytes(raw: &[u8]) -> Result<(Vec<u8>, Option<Vec<u8>>)> {
    if raw.len() >= 12 && &raw[0..4] == b"VC2!" {
        let xml_len = u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
        let xml_end = (8 + xml_len).min(raw.len());
        let xml_str = std::str::from_utf8(&raw[8..xml_end])
            .context("JUCE VC2! VST3PluginState XML is not valid UTF-8")?;
        let c1 = xml_str
            .find("<IComponent>")
            .ok_or_else(|| anyhow!("VC2! state missing <IComponent> tag"))?
            + "<IComponent>".len();
        let c2 = xml_str[c1..]
            .find("</IComponent>")
            .ok_or_else(|| anyhow!("VC2! state missing </IComponent> tag"))?
            + c1;
        let comp_bytes = decode_juce_base64(&xml_str[c1..c2])?;
        let ctrl_bytes = if let Some(e1_rel) = xml_str.find("<IEditController>") {
            let e1 = e1_rel + "<IEditController>".len();
            if let Some(e2_rel) = xml_str[e1..].find("</IEditController>") {
                let decoded = decode_juce_base64(&xml_str[e1..e1 + e2_rel])?;
                if decoded.is_empty() { None } else { Some(decoded) }
            } else {
                None
            }
        } else {
            None
        };
        return Ok((comp_bytes, ctrl_bytes));
    }
    Ok((raw.to_vec(), None))
}

pub fn resolve_vst_state_path(
    state_str: &str,
    repo_dir: &Path,
    workspace_dir: &Path,
) -> Result<PathBuf> {
    let direct = PathBuf::from(state_str);
    if direct.is_file() {
        return Ok(direct);
    }
    let rel = state_str.replace('\\', "/");
    for base in [repo_dir, workspace_dir] {
        let c1 = base.join(&rel);
        if c1.is_file() {
            return Ok(c1);
        }
        let c2 = base.join("states").join(&rel);
        if c2.is_file() {
            return Ok(c2);
        }
    }
    Err(anyhow!(
        "VST3/Kontakt state file not found: '{}' (searched {:?} and {:?})",
        state_str,
        repo_dir,
        workspace_dir
    ))
}

// =============================================================================
// 4. MIDI File Parser (`midly`) -> Sorted Notes, Pitch Bends, and CCs
// =============================================================================
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoteItem {
    #[serde(alias = "start", default)]
    pub start_s: f64,
    #[serde(alias = "end", default)]
    pub end_s: f64,
    #[serde(default = "default_pitch")]
    pub pitch: u8,
    #[serde(default = "default_vel")]
    pub velocity: u8,
    #[serde(default)]
    pub channel: u8,
}

fn default_pitch() -> u8 {
    60
}

fn default_vel() -> u8 {
    96
}

#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub struct PitchBendItem {
    pub time_s: f64,
    pub channel: u8,
    /// Raw 14-bit signed pitch bend (-8192..=8191)
    pub value: i16,
}

#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub struct CcItem {
    pub time_s: f64,
    pub channel: u8,
    pub cc: u8,
    pub value: u8,
}

#[derive(Debug, Clone, Default)]
pub struct MidiTrackData {
    pub notes: Vec<NoteItem>,
    pub pitch_bends: Vec<PitchBendItem>,
    pub ccs: Vec<CcItem>,
}

pub fn parse_midi_file(path: &Path) -> Result<MidiTrackData> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("Failed reading MIDI file {:?}", path))?;
    let smf = Smf::parse(&bytes)
        .map_err(|e| anyhow!("Failed parsing MIDI {:?}: {}", path, e))?;

    let tpb: f64 = match smf.header.timing {
        Timing::Metrical(t) => t.as_int().max(1) as f64,
        Timing::Timecode(fps, sub) => (fps.as_f32() * sub as f32).max(1.0) as f64,
    };

    enum RawEv {
        Tempo(u32),
        NoteOn(u8, u8, u8),
        NoteOff(u8, u8),
        PitchBend(u8, i16),
        Cc(u8, u8, u8),
    }

    let mut merged: Vec<(u64, usize, usize, RawEv)> = Vec::new();
    for (ti, track) in smf.tracks.iter().enumerate() {
        let mut abs_tick: u64 = 0;
        for (ei, ev) in track.iter().enumerate() {
            abs_tick += ev.delta.as_int() as u64;
            match ev.kind {
                TrackEventKind::Meta(MetaMessage::Tempo(us)) => {
                    merged.push((abs_tick, ti, ei, RawEv::Tempo(us.as_int())));
                }
                TrackEventKind::Midi { channel, message } => {
                    let ch = channel.as_int();
                    match message {
                        MidiMessage::NoteOn { key, vel } => {
                            let k = key.as_int();
                            let v = vel.as_int();
                            if v > 0 {
                                merged.push((abs_tick, ti, ei, RawEv::NoteOn(ch, k, v)));
                            } else {
                                merged.push((abs_tick, ti, ei, RawEv::NoteOff(ch, k)));
                            }
                        }
                        MidiMessage::NoteOff { key, .. } => {
                            merged.push((abs_tick, ti, ei, RawEv::NoteOff(ch, key.as_int())));
                        }
                        MidiMessage::PitchBend { bend } => {
                            merged.push((abs_tick, ti, ei, RawEv::PitchBend(ch, bend.as_int())));
                        }
                        MidiMessage::Controller { controller, value } => {
                            merged.push((
                                abs_tick,
                                ti,
                                ei,
                                RawEv::Cc(ch, controller.as_int(), value.as_int()),
                            ));
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
    }

    merged.sort_by_key(|x| (x.0, x.1, x.2));

    let mut cur_tick: u64 = 0;
    let mut cur_sec: f64 = 0.0;
    let mut tempo_us: f64 = 500_000.0; // default 120 BPM

    let mut active: HashMap<(u8, u8), (f64, u8)> = HashMap::new();
    let mut notes: Vec<NoteItem> = Vec::new();
    let mut pitch_bends: Vec<PitchBendItem> = Vec::new();
    let mut ccs: Vec<CcItem> = Vec::new();

    for (abs_tick, _, _, ev) in merged {
        if abs_tick > cur_tick {
            let dt = (abs_tick - cur_tick) as f64;
            cur_sec += (dt / tpb) * (tempo_us / 1_000_000.0);
            cur_tick = abs_tick;
        }
        match ev {
            RawEv::Tempo(us) => {
                tempo_us = (us.max(1000)) as f64;
            }
            RawEv::NoteOn(ch, p, v) => {
                if let Some((st, v0)) = active.remove(&(ch, p)) {
                    notes.push(NoteItem {
                        start_s: st,
                        end_s: cur_sec.max(st + 0.03),
                        pitch: p,
                        velocity: v0,
                        channel: ch,
                    });
                }
                active.insert((ch, p), (cur_sec, v));
            }
            RawEv::NoteOff(ch, p) => {
                if let Some((st, v0)) = active.remove(&(ch, p)) {
                    notes.push(NoteItem {
                        start_s: st,
                        end_s: cur_sec.max(st + 0.03),
                        pitch: p,
                        velocity: v0,
                        channel: ch,
                    });
                }
            }
            RawEv::PitchBend(ch, val) => {
                pitch_bends.push(PitchBendItem {
                    time_s: cur_sec,
                    channel: ch,
                    value: val,
                });
            }
            RawEv::Cc(ch, cc, val) => {
                ccs.push(CcItem {
                    time_s: cur_sec,
                    channel: ch,
                    cc,
                    value: val,
                });
            }
        }
    }

    for ((ch, p), (st, v0)) in active {
        notes.push(NoteItem {
            start_s: st,
            end_s: st + 0.15,
            pitch: p,
            velocity: v0,
            channel: ch,
        });
    }

    notes.sort_by(|a, b| {
        a.start_s
            .partial_cmp(&b.start_s)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.pitch.cmp(&b.pitch))
    });
    pitch_bends.sort_by(|a, b| {
        a.time_s
            .partial_cmp(&b.time_s)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    ccs.sort_by(|a, b| {
        a.time_s
            .partial_cmp(&b.time_s)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    Ok(MidiTrackData {
        notes,
        pitch_bends,
        ccs,
    })
}
