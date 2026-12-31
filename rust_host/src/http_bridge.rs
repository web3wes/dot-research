use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

use crate::audio_engine::{AudioEngine, ConfigPatch};
use crate::patch_loader::{parse_midi_file, NoteItem};

fn cors_headers() -> Vec<Header> {
    vec![
        Header::from_bytes(&b"Access-Control-Allow-Origin"[..], &b"*"[..]).unwrap(),
        Header::from_bytes(
            &b"Access-Control-Allow-Methods"[..],
            &b"GET, POST, OPTIONS"[..],
        )
        .unwrap(),
        Header::from_bytes(
            &b"Access-Control-Allow-Headers"[..],
            &b"Content-Type"[..],
        )
        .unwrap(),
        Header::from_bytes(&b"Cache-Control"[..], &b"no-store"[..]).unwrap(),
    ]
}

fn respond_json(req: Request, status: u16, val: &Value) {
    let body = serde_json::to_vec(val).unwrap_or_else(|_| b"{}".to_vec());
    let mut headers = cors_headers();
    headers.push(
        Header::from_bytes(&b"Content-Type"[..], &b"application/json; charset=utf-8"[..]).unwrap(),
    );
    let resp = Response::from_data(body)
        .with_status_code(StatusCode(status))
        .with_header(headers[0].clone())
        .with_header(headers[1].clone())
        .with_header(headers[2].clone())
        .with_header(headers[3].clone())
        .with_header(headers[4].clone());
    let _ = req.respond(resp);
}

fn read_json_body(req: &mut Request) -> Value {
    let mut s = String::new();
    let _ = req.as_reader().read_to_string(&mut s);
    if s.trim().is_empty() {
        return json!({});
    }
    serde_json::from_str(&s).unwrap_or_else(|_| json!({}))
}

fn url_decode_segment(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex_s) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(b) = u8::from_str_radix(hex_s, 16) {
                    out.push(b);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn serve_http(engine: Arc<AudioEngine>, host: &str, port: u16) -> Result<()> {
    let addr = format!("{}:{}", host, port);
    let server = Server::http(&addr)
        .map_err(|e| anyhow!("Failed binding HTTP server on {}: {}", addr, e))?;
    println!("[RustAudio] HTTP/SSE bridge listening on http://{}", addr);

    for req in server.incoming_requests() {
        let method = req.method().clone();
        let raw_url = req.url().to_string();
        let path_raw = raw_url.split('?').next().unwrap_or("/");
        let path = url_decode_segment(path_raw);

        if method == Method::Options {
            let mut resp = Response::empty(StatusCode(204));
            for h in cors_headers() {
                resp = resp.with_header(h);
            }
            let _ = req.respond(resp);
            continue;
        }

        if method == Method::Get && path == "/api/native/events" {
            let eng = Arc::clone(&engine);
            thread::spawn(move || {
                use std::io::Write;
                let mut writer = req.into_writer();
                let hdr = concat!(
                    "HTTP/1.1 200 OK\r\n",
                    "Content-Type: text/event-stream\r\n",
                    "Cache-Control: no-store\r\n",
                    "Connection: close\r\n",
                    "Access-Control-Allow-Origin: *\r\n",
                    "X-Accel-Buffering: no\r\n",
                    "\r\n"
                );
                if writer.write_all(hdr.as_bytes()).is_err() || writer.flush().is_err() {
                    return;
                }
                loop {
                    let tel = eng.get_telemetry();
                    let line = format!(
                        "data: {}\n\n",
                        serde_json::to_string(&tel).unwrap_or_else(|_| "{}".to_string())
                    );
                    if writer.write_all(line.as_bytes()).is_err() || writer.flush().is_err() {
                        break;
                    }
                    let playing = eng
                        .telemetry
                        .playing
                        .load(std::sync::atomic::Ordering::Relaxed);
                    thread::sleep(Duration::from_millis(if playing { 16 } else { 100 }));
                }
            });
            continue;
        }

        let eng = Arc::clone(&engine);
        thread::spawn(move || {
            dispatch_request(eng, req, method, &path);
        });
    }
    Ok(())
}

fn dispatch_request(engine: Arc<AudioEngine>, mut req: Request, method: Method, path: &str) {
    if method == Method::Get && (path == "/api/native/status" || path == "/health") {
        let st = engine.get_status();
        respond_json(req, 200, &serde_json::to_value(st).unwrap_or_else(|_| json!({})));
        return;
    }

    if method == Method::Post && path.starts_with("/api/native/") {
        let sub = &path["/api/native/".len()..];
        let body = read_json_body(&mut req);

        match sub {
            "play" => {
                let offset_s = body.get("offset_s").and_then(|v| v.as_f64());
                let tel = engine.play(offset_s);
                let mut v = serde_json::to_value(tel).unwrap_or_else(|_| json!({}));
                if let Some(obj) = v.as_object_mut() {
                    obj.insert("ok".into(), json!(true));
                }
                respond_json(req, 200, &v);
            }
            "stop" => {
                let tel = engine.stop();
                let mut v = serde_json::to_value(tel).unwrap_or_else(|_| json!({}));
                if let Some(obj) = v.as_object_mut() {
                    obj.insert("ok".into(), json!(true));
                }
                respond_json(req, 200, &v);
            }
            "seek" => {
                let t = body
                    .get("time_s")
                    .or_else(|| body.get("pos_s"))
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let tel = engine.seek(t);
                let mut v = serde_json::to_value(tel).unwrap_or_else(|_| json!({}));
                if let Some(obj) = v.as_object_mut() {
                    obj.insert("ok".into(), json!(true));
                }
                respond_json(req, 200, &v);
            }
            "config" => {
                match serde_json::from_value::<ConfigPatch>(body) {
                    Ok(patch) => {
                        engine.update_config(patch);
                        respond_json(req, 200, &json!({"ok": true}));
                    }
                    Err(e) => {
                        respond_json(req, 400, &json!({"ok": false, "error": e.to_string()}));
                    }
                }
            }
            "device" => {
                let idx = body.get("device_idx").and_then(|v| v.as_u64()).map(|v| v as usize);
                let name = body.get("device_name").and_then(|v| v.as_str());
                match engine.open_device(idx, name) {
                    Ok(st) => {
                        let mut v = serde_json::to_value(st).unwrap_or_else(|_| json!({}));
                        if let Some(obj) = v.as_object_mut() {
                            obj.insert("ok".into(), json!(true));
                        }
                        respond_json(req, 200, &v);
                    }
                    Err(e) => {
                        respond_json(req, 500, &json!({"ok": false, "error": e.to_string()}));
                    }
                }
            }
            "load_song" => {
                let Some(slug) = body.get("slug").and_then(|v| v.as_str()).map(|s| s.to_string()) else {
                    respond_json(req, 400, &json!({"ok": false, "error": "Missing slug"}));
                    return;
                };
                let handoff_dir = body
                    .get("handoff_dir")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from);
                let out_dir = body
                    .get("out_dir")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from);
                let recipe_path = body
                    .get("recipe_path")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from);
                let force = body.get("force").and_then(|v| v.as_bool()).unwrap_or(false);
                let sync = body.get("sync").and_then(|v| v.as_bool()).unwrap_or(false);
                if sync {
                    match engine.load_song_blocking(&slug, handoff_dir, out_dir, recipe_path, force) {
                        Ok(()) => respond_json(req, 200, &json!({"ok": true, "slug": slug, "loaded_pct": 100})),
                        Err(e) => respond_json(req, 500, &json!({"ok": false, "error": e.to_string()})),
                    }
                } else {
                    let eng = Arc::clone(&engine);
                    let slug_c = slug.clone();
                    thread::spawn(move || {
                        if let Err(e) = eng.load_song_blocking(&slug_c, handoff_dir, out_dir, recipe_path, force) {
                            eprintln!("[RustAudio] Async load_song '{}' failed: {:#}", slug_c, e);
                        }
                    });
                    respond_json(req, 200, &json!({"ok": true, "slug": slug, "loading": true}));
                }
            }
            "preview_note" => {
                let tk = body.get("track_key").and_then(|v| v.as_str()).map(|s| s.to_string());
                let pitch = body.get("pitch").and_then(|v| v.as_u64()).unwrap_or(60).min(127) as u8;
                let vel = body.get("velocity").and_then(|v| v.as_u64()).unwrap_or(100).clamp(1, 127) as u8;
                let dur_s = body.get("dur_s").and_then(|v| v.as_f64()).unwrap_or(0.35);
                let is_drum = body.get("is_drum").and_then(|v| v.as_bool()).unwrap_or(false);
                engine.preview_note(tk, pitch, vel, dur_s, is_drum);
                respond_json(req, 200, &json!({"ok": true}));
            }
            "preview_slice" => {
                let source = body.get("source").and_then(|v| v.as_str()).unwrap_or("rendered").to_string();
                let stem = body.get("stem").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let start_s = body.get("start_s").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let dur_s = body.get("dur_s").and_then(|v| v.as_f64()).unwrap_or(0.25);
                let pad_pre = body.get("pad_pre").and_then(|v| v.as_f64()).unwrap_or(0.035);
                let pad_post = body.get("pad_post").and_then(|v| v.as_f64()).unwrap_or(0.14);
                let gain_db = body.get("gain_db").and_then(|v| v.as_f64()).unwrap_or(4.0) as f32;
                let dur_out = engine.preview_slice(source, stem, start_s, dur_s, pad_pre, pad_post, gain_db);
                respond_json(req, 200, &json!({"ok": true, "duration_s": (dur_out * 1000.0).round() / 1000.0}));
            }
            "preview_sequence" => {
                let tk = body.get("track_key").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let is_drum = body.get("is_drum").and_then(|v| v.as_bool()).unwrap_or(false);
                let notes: Vec<NoteItem> = body
                    .get("notes")
                    .cloned()
                    .and_then(|v| serde_json::from_value(v).ok())
                    .unwrap_or_default();
                let dur_out = engine.preview_sequence(tk, notes, is_drum);
                respond_json(req, 200, &json!({"ok": true, "duration_s": (dur_out * 1000.0).round() / 1000.0}));
            }
            "stop_preview" => {
                engine.stop_preview();
                respond_json(req, 200, &json!({"ok": true}));
            }
            "reload_track" => {
                let tk = body.get("track_key").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let source = body.get("source").and_then(|v| v.as_str()).unwrap_or("rendered").to_string();
                let wav_path = body.get("wav_path").and_then(|v| v.as_str()).map(PathBuf::from);
                if let Some(wp) = wav_path {
                    match engine.reload_track_wav(source, tk, &wp) {
                        Ok(()) => respond_json(req, 200, &json!({"ok": true})),
                        Err(e) => respond_json(req, 500, &json!({"ok": false, "error": e.to_string()})),
                    }
                } else {
                    respond_json(req, 400, &json!({"ok": false, "error": "Missing wav_path"}));
                }
            }
            "render_clip" => {
                let tkey = body.get("track_key").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let t_start = body.get("t_start").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let t_end = body.get("t_end").and_then(|v| v.as_f64()).unwrap_or(t_start + 10.0);
                let out_wav = body.get("out_wav").and_then(|v| v.as_str()).map(PathBuf::from);
                let midi_override = if let Some(mp) = body.get("midi_path").and_then(|v| v.as_str()) {
                    match parse_midi_file(&PathBuf::from(mp)) {
                        Ok(md) => Some(md),
                        Err(e) => {
                            respond_json(req, 400, &json!({"ok": false, "error": e.to_string()}));
                            return;
                        }
                    }
                } else {
                    None
                };
                let param_auto_override = body
                    .get("param_automation")
                    .and_then(|v| v.as_object())
                    .cloned();
                let cc_auto_override = body
                    .get("cc_automation")
                    .and_then(|v| v.as_object())
                    .cloned();
                let Some(wp) = out_wav else {
                    respond_json(req, 400, &json!({"ok": false, "error": "Missing out_wav"}));
                    return;
                };
                match engine.render_clip_to_wav(
                    tkey.clone(),
                    midi_override,
                    param_auto_override,
                    cc_auto_override,
                    t_start,
                    t_end,
                    &wp,
                ) {
                    Ok((ms, pk, rms)) => respond_json(
                        req,
                        200,
                        &json!({
                            "ok": true,
                            "track_key": tkey,
                            "out_wav": wp.to_string_lossy(),
                            "render_ms": (ms * 10.0).round() / 10.0,
                            "peak_db": (20.0 * (pk.max(1e-9)).log10() * 100.0).round() / 100.0,
                            "rms_db": (20.0 * (rms.max(1e-9)).log10() * 100.0).round() / 100.0
                        }),
                    ),
                    Err(e) => respond_json(req, 500, &json!({"ok": false, "error": e.to_string()})),
                }
            }
            _ if sub.starts_with("midi_live/") => {
                let tkey = sub["midi_live/".len()..].to_string();
                if let Some(mp) = body.get("midi_path").and_then(|v| v.as_str()) {
                    match parse_midi_file(&PathBuf::from(mp)) {
                        Ok(md) => {
                            let n_cnt = md.notes.len();
                            let pb_cnt = md.pitch_bends.len();
                            let (ok, swap_ms) = engine.swap_live_midi_full(tkey.clone(), md);
                            respond_json(
                                req,
                                200,
                                &json!({
                                    "ok": true,
                                    "live_instant": ok,
                                    "track_key": tkey,
                                    "notes": n_cnt,
                                    "pitch_bends": pb_cnt,
                                    "swap_ms": (swap_ms * 1000.0).round() / 1000.0
                                }),
                            );
                        }
                        Err(e) => {
                            respond_json(req, 400, &json!({"ok": false, "error": e.to_string()}));
                        }
                    }
                    return;
                }
                let notes: Vec<NoteItem> = body
                    .get("notes")
                    .cloned()
                    .and_then(|v| serde_json::from_value(v).ok())
                    .unwrap_or_default();
                let n_cnt = notes.len();
                let (ok, swap_ms) = engine.swap_live_midi(tkey.clone(), notes);
                respond_json(
                    req,
                    200,
                    &json!({
                        "ok": true,
                        "live_instant": ok,
                        "track_key": tkey,
                        "notes": n_cnt,
                        "swap_ms": (swap_ms * 1000.0).round() / 1000.0
                    }),
                );
            }
            _ if sub.starts_with("vst_live/") => {
                let tkey = sub["vst_live/".len()..].to_string();
                let param_auto = body
                    .get("param_automation")
                    .and_then(|v| v.as_object())
                    .cloned();
                let cc_auto = body
                    .get("cc_automation")
                    .and_then(|v| v.as_object())
                    .cloned();
                let has_auto = param_auto.is_some() || cc_auto.is_some();
                let mut any_ok = false;
                if let Some(ovs) = body.get("param_overrides").and_then(|v| v.as_object()) {
                    for (pn, val) in ovs {
                        if !val.is_null() && engine.set_vst_param(tkey.clone(), pn.clone(), val.clone()) {
                            any_ok = true;
                        }
                    }
                } else if !has_auto {
                    let pn = body.get("param").and_then(|v| v.as_str()).unwrap_or("").to_string();
                    let val = body.get("value").cloned().unwrap_or(Value::Null);
                    if !pn.is_empty() && !val.is_null() && engine.set_vst_param(tkey.clone(), pn, val) {
                        any_ok = true;
                    }
                }
                if has_auto {
                    let (ok_auto, p_cnt, c_cnt) = engine.set_vst_automation(tkey, param_auto, cc_auto);
                    let ok = any_ok || ok_auto;
                    respond_json(
                        req,
                        200,
                        &json!({
                            "ok": ok,
                            "live_instant": ok,
                            "param_curves": p_cnt,
                            "cc_curves": c_cnt
                        }),
                    );
                } else {
                    respond_json(req, 200, &json!({"ok": any_ok, "live_instant": any_ok}));
                }
            }
            _ => {
                respond_json(
                    req,
                    404,
                    &json!({"ok": false, "error": format!("Unknown native route: {}", sub)}),
                );
            }
        }
        return;
    }

    respond_json(
        req,
        404,
        &json!({"ok": false, "error": format!("Unknown route: {}", path)}),
    );
}
