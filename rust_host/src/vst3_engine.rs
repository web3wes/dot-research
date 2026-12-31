#![allow(non_snake_case, non_upper_case_globals, dead_code)]

use anyhow::{anyhow, Context, Result};
use libloading::Library;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicI64, AtomicU32, AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use vst3::Steinberg::Vst::{
    AudioBusBuffers, AudioBusBuffers__type0, BusDirections_, BusInfo, ControllerNumbers_, Event,
    Event_::EventTypes_, Event__type0, IAudioProcessor, IAudioProcessorTrait, IComponent,
    IComponentHandler, IComponentHandlerTrait, IComponentTrait, IConnectionPoint,
    IConnectionPointTrait, IEditController, IEditControllerTrait, IEventList, IEventListTrait,
    IHostApplication, IHostApplicationTrait, IMidiMapping, IMidiMappingTrait, IParamValueQueue,
    IParamValueQueueTrait, IParameterChanges, IParameterChangesTrait, MediaTypes_, NoteOffEvent,
    NoteOnEvent, ParamID, ParamValue, ParameterInfo, ProcessContext, ProcessContext_, ProcessData,
    ProcessModes_, ProcessSetup, SpeakerArr, String128, SymbolicSampleSizes_, TChar,
};
use vst3::Steinberg::{
    int32, int64, kNotImplemented, kResultFalse, kResultOk, tresult, FUnknown, IBStream,
    IBStreamTrait, IBStream_::IStreamSeekMode_, IPluginBaseTrait, IPluginFactory,
    IPluginFactoryTrait, PClassInfo, TUID,
};
use vst3::{Class, ComPtr, ComWrapper, Interface};

// =============================================================================
// 1. Minimal COM Host Context (`IHostApplication`) & `IComponentHandler`
// =============================================================================
struct StemDeskHostApp;

impl Class for StemDeskHostApp {
    type Interfaces = (IHostApplication,);
}

impl IHostApplicationTrait for StemDeskHostApp {
    unsafe fn getName(&self, name: *mut String128) -> tresult {
        if name.is_null() {
            return kResultFalse;
        }
        let s = "Stem Desk Rust Host";
        let out = unsafe { &mut *name };
        let mut len = 0usize;
        for (i, ch) in s.encode_utf16().enumerate().take(127) {
            out[i] = ch;
            len = i + 1;
        }
        out[len] = 0;
        kResultOk
    }

    unsafe fn createInstance(
        &self,
        _cid: *mut TUID,
        _iid: *mut TUID,
        obj: *mut *mut c_void,
    ) -> tresult {
        if !obj.is_null() {
            unsafe { *obj = ptr::null_mut() };
        }
        kNotImplemented
    }
}

struct StemDeskComponentHandler;

impl Class for StemDeskComponentHandler {
    type Interfaces = (IComponentHandler,);
}

impl IComponentHandlerTrait for StemDeskComponentHandler {
    unsafe fn beginEdit(&self, _id: ParamID) -> tresult {
        kResultOk
    }
    unsafe fn performEdit(&self, _id: ParamID, _valueNormalized: ParamValue) -> tresult {
        kResultOk
    }
    unsafe fn endEdit(&self, _id: ParamID) -> tresult {
        kResultOk
    }
    unsafe fn restartComponent(&self, _flags: int32) -> tresult {
        kResultOk
    }
}

// =============================================================================
// 2. In-Memory COM `IBStream` for `IComponent::getState` / `setState`
// =============================================================================
struct MemoryStream {
    data: Mutex<Vec<u8>>,
    pos: AtomicI64,
}

impl MemoryStream {
    fn new(initial: Vec<u8>) -> Self {
        Self {
            data: Mutex::new(initial),
            pos: AtomicI64::new(0),
        }
    }

    fn take_bytes(&self) -> Vec<u8> {
        self.data.lock().clone()
    }
}

impl Class for MemoryStream {
    type Interfaces = (IBStream,);
}

impl IBStreamTrait for MemoryStream {
    unsafe fn read(
        &self,
        buffer: *mut c_void,
        numBytes: int32,
        numBytesRead: *mut int32,
    ) -> tresult {
        if buffer.is_null() || numBytes < 0 {
            return kResultFalse;
        }
        let guard = self.data.lock();
        let pos = self.pos.load(Ordering::Relaxed).max(0) as usize;
        let avail = guard.len().saturating_sub(pos);
        let to_read = (numBytes as usize).min(avail);
        if to_read > 0 {
            unsafe {
                ptr::copy_nonoverlapping(guard.as_ptr().add(pos), buffer as *mut u8, to_read);
            }
            self.pos.store((pos + to_read) as i64, Ordering::Relaxed);
        }
        if !numBytesRead.is_null() {
            unsafe { *numBytesRead = to_read as int32 };
        }
        kResultOk
    }

    unsafe fn write(
        &self,
        buffer: *mut c_void,
        numBytes: int32,
        numBytesWritten: *mut int32,
    ) -> tresult {
        if buffer.is_null() || numBytes < 0 {
            return kResultFalse;
        }
        let mut guard = self.data.lock();
        let pos = self.pos.load(Ordering::Relaxed).max(0) as usize;
        let n = numBytes as usize;
        let end = pos + n;
        if end > guard.len() {
            guard.resize(end, 0);
        }
        if n > 0 {
            unsafe {
                ptr::copy_nonoverlapping(buffer as *const u8, guard.as_mut_ptr().add(pos), n);
            }
            self.pos.store(end as i64, Ordering::Relaxed);
        }
        if !numBytesWritten.is_null() {
            unsafe { *numBytesWritten = n as int32 };
        }
        kResultOk
    }

    unsafe fn seek(&self, pos: int64, mode: int32, result: *mut int64) -> tresult {
        let len = self.data.lock().len() as i64;
        let cur = self.pos.load(Ordering::Relaxed);
        let next = match mode {
            m if m == IStreamSeekMode_::kIBSeekSet => pos,
            m if m == IStreamSeekMode_::kIBSeekCur => cur + pos,
            m if m == IStreamSeekMode_::kIBSeekEnd => len + pos,
            _ => return kResultFalse,
        }
        .clamp(0, len);
        self.pos.store(next, Ordering::Relaxed);
        if !result.is_null() {
            unsafe { *result = next };
        }
        kResultOk
    }

    unsafe fn tell(&self, pos: *mut int64) -> tresult {
        if !pos.is_null() {
            unsafe { *pos = self.pos.load(Ordering::Relaxed) };
        }
        kResultOk
    }
}

// =============================================================================
// 3. Zero-Allocation Steady-State `IEventList` & `IParameterChanges`
// =============================================================================
struct RealTimeEventList {
    events: Mutex<Vec<Event>>,
}

impl RealTimeEventList {
    fn new() -> Self {
        Self {
            events: Mutex::new(Vec::with_capacity(256)),
        }
    }

    fn clear_and_fill(&self, src: &[MidiNoteEvent]) {
        let mut g = self.events.lock();
        g.clear();
        for ev in src {
            let e = if ev.is_on {
                Event {
                    busIndex: 0,
                    sampleOffset: ev.sample_offset,
                    ppqPosition: 0.0,
                    flags: 0,
                    r#type: EventTypes_::kNoteOnEvent as u16,
                    __field0: Event__type0 {
                        noteOn: NoteOnEvent {
                            channel: ev.channel as i16,
                            pitch: ev.pitch as i16,
                            tuning: 0.0,
                            velocity: (ev.velocity as f32 / 127.0).clamp(0.01, 1.0),
                            length: 0,
                            noteId: ev.note_id,
                        },
                    },
                }
            } else {
                Event {
                    busIndex: 0,
                    sampleOffset: ev.sample_offset,
                    ppqPosition: 0.0,
                    flags: 0,
                    r#type: EventTypes_::kNoteOffEvent as u16,
                    __field0: Event__type0 {
                        noteOff: NoteOffEvent {
                            channel: ev.channel as i16,
                            pitch: ev.pitch as i16,
                            velocity: 0.0,
                            noteId: ev.note_id,
                            tuning: 0.0,
                        },
                    },
                }
            };
            g.push(e);
        }
    }
}

impl Class for RealTimeEventList {
    type Interfaces = (IEventList,);
}

impl IEventListTrait for RealTimeEventList {
    unsafe fn getEventCount(&self) -> int32 {
        self.events.lock().len() as int32
    }

    unsafe fn getEvent(&self, index: int32, e: *mut Event) -> tresult {
        let g = self.events.lock();
        if index < 0 || (index as usize) >= g.len() || e.is_null() {
            return kResultFalse;
        }
        unsafe { *e = g[index as usize] };
        kResultOk
    }

    unsafe fn addEvent(&self, e: *mut Event) -> tresult {
        if e.is_null() {
            return kResultFalse;
        }
        self.events.lock().push(unsafe { *e });
        kResultOk
    }
}

struct RealTimeParamQueue {
    param_id: AtomicU32,
    points: Mutex<Vec<(i32, f64)>>,
}

impl RealTimeParamQueue {
    fn new() -> Self {
        Self {
            param_id: AtomicU32::new(0),
            points: Mutex::new(Vec::with_capacity(16)),
        }
    }

    fn reset(&self, param_id: u32) {
        self.param_id.store(param_id, Ordering::Relaxed);
        self.points.lock().clear();
    }

    fn push_point(&self, sample_offset: i32, value: f64) -> i32 {
        let mut g = self.points.lock();
        if let Some(last) = g.last_mut() {
            if last.0 == sample_offset {
                last.1 = value;
                return (g.len() - 1) as i32;
            }
            if sample_offset < last.0 {
                let pos = g.partition_point(|p| p.0 < sample_offset);
                if pos < g.len() && g[pos].0 == sample_offset {
                    g[pos].1 = value;
                    return pos as i32;
                }
                g.insert(pos, (sample_offset, value));
                return pos as i32;
            }
        }
        let idx = g.len() as i32;
        g.push((sample_offset, value));
        idx
    }
}

impl Class for RealTimeParamQueue {
    type Interfaces = (IParamValueQueue,);
}

impl IParamValueQueueTrait for RealTimeParamQueue {
    unsafe fn getParameterId(&self) -> ParamID {
        self.param_id.load(Ordering::Relaxed)
    }

    unsafe fn getPointCount(&self) -> int32 {
        self.points.lock().len() as int32
    }

    unsafe fn getPoint(
        &self,
        index: int32,
        sampleOffset: *mut int32,
        value: *mut ParamValue,
    ) -> tresult {
        let g = self.points.lock();
        if index < 0 || (index as usize) >= g.len() {
            return kResultFalse;
        }
        let (off, val) = g[index as usize];
        if !sampleOffset.is_null() {
            unsafe { *sampleOffset = off };
        }
        if !value.is_null() {
            unsafe { *value = val };
        }
        kResultOk
    }

    unsafe fn addPoint(
        &self,
        sampleOffset: int32,
        value: ParamValue,
        index: *mut int32,
    ) -> tresult {
        let idx = self.push_point(sampleOffset, value);
        if !index.is_null() {
            unsafe { *index = idx };
        }
        kResultOk
    }
}

const MAX_PARAM_QUEUES: usize = 128;

struct RealTimeParamChanges {
    queues: Vec<ComWrapper<RealTimeParamQueue>>,
    count: AtomicUsize,
}

impl RealTimeParamChanges {
    fn new() -> Self {
        let mut queues = Vec::with_capacity(MAX_PARAM_QUEUES);
        for _ in 0..MAX_PARAM_QUEUES {
            queues.push(ComWrapper::new(RealTimeParamQueue::new()));
        }
        Self {
            queues,
            count: AtomicUsize::new(0),
        }
    }

    fn clear(&self) {
        self.count.store(0, Ordering::Relaxed);
    }

    fn add_point(&self, param_id: u32, sample_offset: i32, value: f64) {
        let n = self.count.load(Ordering::Relaxed);
        for i in 0..n {
            if self.queues[i].param_id.load(Ordering::Relaxed) == param_id {
                self.queues[i].push_point(sample_offset, value);
                return;
            }
        }
        if n < self.queues.len() {
            self.queues[n].reset(param_id);
            self.queues[n].push_point(sample_offset, value);
            self.count.store(n + 1, Ordering::Relaxed);
        }
    }
}

impl Class for RealTimeParamChanges {
    type Interfaces = (IParameterChanges,);
}

impl IParameterChangesTrait for RealTimeParamChanges {
    unsafe fn getParameterCount(&self) -> int32 {
        self.count.load(Ordering::Relaxed) as int32
    }

    unsafe fn getParameterData(&self, index: int32) -> *mut IParamValueQueue {
        let n = self.count.load(Ordering::Relaxed);
        if index < 0 || (index as usize) >= n {
            return ptr::null_mut();
        }
        self.queues[index as usize]
            .as_com_ref::<IParamValueQueue>()
            .map(|r| r.as_ptr())
            .unwrap_or(ptr::null_mut())
    }

    unsafe fn addParameterData(
        &self,
        id: *const ParamID,
        index: *mut int32,
    ) -> *mut IParamValueQueue {
        if id.is_null() {
            return ptr::null_mut();
        }
        let pid = unsafe { *id };
        let n = self.count.load(Ordering::Relaxed);
        for i in 0..n {
            if self.queues[i].param_id.load(Ordering::Relaxed) == pid {
                if !index.is_null() {
                    unsafe { *index = i as int32 };
                }
                return self.queues[i]
                    .as_com_ref::<IParamValueQueue>()
                    .map(|r| r.as_ptr())
                    .unwrap_or(ptr::null_mut());
            }
        }
        if n >= self.queues.len() {
            return ptr::null_mut();
        }
        self.queues[n].reset(pid);
        self.count.store(n + 1, Ordering::Relaxed);
        if !index.is_null() {
            unsafe { *index = n as int32 };
        }
        self.queues[n]
            .as_com_ref::<IParamValueQueue>()
            .map(|r| r.as_ptr())
            .unwrap_or(ptr::null_mut())
    }
}

// =============================================================================
// 4. Public MIDI & Parameter Event Types
// =============================================================================
#[derive(Debug, Clone, Copy)]
pub struct MidiNoteEvent {
    pub sample_offset: i32,
    pub channel: u8,
    pub pitch: u8,
    pub velocity: u8,
    pub is_on: bool,
    pub note_id: i32,
}

#[derive(Debug, Clone, Copy)]
pub struct MidiParamEvent {
    pub param_id: u32,
    pub sample_offset: i32,
    pub value_norm: f64,
}

#[derive(Debug, Clone)]
pub struct ParamMeta {
    pub id: ParamID,
    pub title: String,
    pub slug: String,
    pub step_count: i32,
}

/// Piecewise-linear time-varying VST3 parameter or MIDI CC automation curve (normalized `0.0..=1.0`).
/// Holds first keyframe value before `t_first`, holds last keyframe value after `t_last`,
/// and linearly interpolates between keyframes. Zero heap allocations during `eval()` / `poll()`.
#[derive(Debug, Clone)]
pub struct AutomationCurve {
    pub param_id: u32,
    pub name: String,
    /// Sorted `(time_s, normalized_value)` keyframes (`0.0..=1.0`)
    pub points: Vec<(f64, f64)>,
    /// Last normalized value emitted to the plugin (`NaN` = invalidated / must chase)
    pub last_sent: f64,
}

impl AutomationCurve {
    pub fn new(param_id: u32, name: String, mut points: Vec<(f64, f64)>) -> Self {
        points.retain(|(t, v)| t.is_finite() && v.is_finite());
        for p in &mut points {
            p.1 = p.1.clamp(0.0, 1.0);
        }
        points.sort_by(|a, b| a.0.total_cmp(&b.0));
        Self {
            param_id,
            name,
            points,
            last_sent: f64::NAN,
        }
    }

    #[inline]
    pub fn reset_chase(&mut self) {
        self.last_sent = f64::NAN;
    }

    #[inline]
    pub fn eval(&self, t_s: f64) -> Option<f64> {
        let n = self.points.len();
        if n == 0 {
            return None;
        }
        if n == 1 || t_s < self.points[0].0 {
            return Some(self.points[0].1);
        }
        let last = self.points[n - 1];
        if t_s >= last.0 {
            return Some(last.1);
        }
        let hi = self.points.partition_point(|p| p.0 <= t_s);
        if hi == 0 {
            return Some(self.points[0].1);
        }
        if hi >= n {
            return Some(last.1);
        }
        let (t0, v0) = self.points[hi - 1];
        let (t1, v1) = self.points[hi];
        let dt = t1 - t0;
        if dt <= 1e-12 {
            return Some(v0);
        }
        let frac = ((t_s - t0) / dt).clamp(0.0, 1.0);
        Some((v0 + (v1 - v0) * frac).clamp(0.0, 1.0))
    }

    /// Evaluate curve at `t_s` and emit `Some(val)` only on initial chase or when `|val - last_sent| >= 1e-4`.
    #[inline]
    pub fn poll(&mut self, t_s: f64) -> Option<f64> {
        let val = self.eval(t_s)?;
        if self.last_sent.is_nan() || (val - self.last_sent).abs() >= 1e-4 {
            self.last_sent = val;
            Some(val)
        } else {
            None
        }
    }
}

pub fn resolve_vst3_binary(path: &Path) -> Result<PathBuf> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    let stem = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| anyhow!("Invalid VST3 bundle path: {:?}", path))?;
    let x64 = path.join("Contents").join("x86_64-win").join(stem);
    if x64.is_file() {
        return Ok(x64);
    }
    let dir = path.join("Contents").join("x86_64-win");
    if dir.is_dir() {
        for entry in std::fs::read_dir(&dir)? {
            let p = entry?.path();
            if p.extension().and_then(|e| e.to_str()) == Some("vst3") && p.is_file() {
                return Ok(p);
            }
        }
    }
    Err(anyhow!(
        "Could not resolve x86_64-win VST3 binary inside {:?}",
        path
    ))
}

#[cfg(windows)]
pub fn ensure_com_initialized() {
    use windows_sys::Win32::System::Com::{CoInitializeEx, COINIT_APARTMENTTHREADED};
    unsafe {
        let _ = CoInitializeEx(ptr::null(), COINIT_APARTMENTTHREADED as u32);
    }
}

#[cfg(not(windows))]
pub fn ensure_com_initialized() {}

#[cfg(windows)]
pub fn pump_win32_messages(dur: Duration) {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        DispatchMessageW, PeekMessageW, TranslateMessage, MSG, PM_REMOVE,
    };
    let end = Instant::now() + dur;
    let mut msg: MSG = unsafe { std::mem::zeroed() };
    while Instant::now() < end {
        unsafe {
            while PeekMessageW(&mut msg, ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        std::thread::sleep(Duration::from_millis(12));
    }
}

#[cfg(not(windows))]
pub fn pump_win32_messages(dur: Duration) {
    std::thread::sleep(dur);
}

fn string128_to_string(s: &String128) -> String {
    let end = s.iter().position(|&c| c == 0).unwrap_or(s.len());
    String::from_utf16_lossy(&s[..end])
}

fn slugify_param_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut prev_us = true;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_us = false;
        } else if !prev_us {
            out.push('_');
            prev_us = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    out
}

// Global DLL cache: ensures `InitDll` runs once per VST3 binary (spec-compliant for multi-instance Surge XT)
// and prevents `FreeLibrary` from unmapping Spectrasonics STEAM background threads on teardown/song switch!
static LOADED_VST3_LIBS: OnceLock<Mutex<HashMap<PathBuf, &'static Library>>> = OnceLock::new();

fn get_or_load_vst3_library(dll_path: &Path) -> Result<&'static Library> {
    let map_lock = LOADED_VST3_LIBS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = map_lock.lock();
    let key = dll_path.to_path_buf();
    if let Some(&lib) = map.get(&key) {
        return Ok(lib);
    }
    unsafe {
        let lib = Library::new(dll_path)
            .with_context(|| format!("Failed to LoadLibrary {:?}", dll_path))?;
        if let Ok(init_dll) = lib.get::<unsafe extern "system" fn() -> bool>(b"InitDll\0") {
            let _ = init_dll();
        }
        let leaked: &'static Library = Box::leak(Box::new(lib));
        map.insert(key, leaked);
        Ok(leaked)
    }
}

// =============================================================================
// 5. Native Windows VST3 Instrument Instance (Trilian, Keyscape, Surge XT!)
// =============================================================================
// NOTE: Rust drops struct fields in declaration order AFTER Drop::drop().
// Plugin COM pointers (`processor`, `controller`, `component`) MUST come BEFORE
// host COM objects (`_host_app`, `_comp_handler`, `in_events`, `in_params`).
pub struct Vst3Instrument {
    pub name: String,
    pub sample_rate: f64,
    pub max_block: usize,
    processor: ComPtr<IAudioProcessor>,
    controller: Option<ComPtr<IEditController>>,
    component: ComPtr<IComponent>,
    controller_is_separate: bool,
    _comp_handler: ComWrapper<StemDeskComponentHandler>,
    _host_app: ComWrapper<StemDeskHostApp>,
    in_events: ComWrapper<RealTimeEventList>,
    out_events: ComWrapper<RealTimeEventList>,
    in_params: ComWrapper<RealTimeParamChanges>,
    out_params: ComWrapper<RealTimeParamChanges>,
    param_by_slug: HashMap<String, ParamMeta>,
    param_list: Vec<ParamMeta>,
    midi_pb_param_id: Option<u32>,
    midi_cc_param_ids: [Option<u32>; 128],
    pending_params: Vec<MidiParamEvent>,
    pending_events: Vec<MidiNoteEvent>,
    active_pitches: [bool; 128],
    in_bus_bufs: Vec<Vec<Vec<f32>>>,
    out_bus_bufs: Vec<Vec<Vec<f32>>>,
    sample_pos: i64,
    spectrasonics_warmed: bool,
}

unsafe impl Send for Vst3Instrument {}

impl Vst3Instrument {
    pub fn load(bundle_path: &Path, sample_rate: f64, max_block: usize) -> Result<Self> {
        ensure_com_initialized();
        let dll_path = resolve_vst3_binary(bundle_path)?;
        unsafe {
            let lib = get_or_load_vst3_library(&dll_path)?;

            let get_factory = lib
                .get::<unsafe extern "system" fn() -> *mut IPluginFactory>(b"GetPluginFactory\0")
                .context("VST3 missing GetPluginFactory export")?;
            let raw_factory = get_factory();
            let factory = ComPtr::from_raw(raw_factory)
                .ok_or_else(|| anyhow!("GetPluginFactory returned null"))?;

            let count = factory.countClasses();
            let mut chosen_cid: Option<TUID> = None;
            let mut chosen_name = dll_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("VST3")
                .to_string();

            for i in 0..count {
                let mut info: PClassInfo = std::mem::zeroed();
                if factory.getClassInfo(i, &mut info) == kResultOk {
                    let cat = CStr::from_ptr(info.category.as_ptr() as *const c_char)
                        .to_string_lossy()
                        .to_string();
                    let cname = CStr::from_ptr(info.name.as_ptr() as *const c_char)
                        .to_string_lossy()
                        .to_string();
                    if cat == "Audio Module Class" {
                        chosen_cid = Some(info.cid);
                        chosen_name = cname;
                        break;
                    }
                }
            }

            let cid = chosen_cid
                .ok_or_else(|| anyhow!("No Audio Module Class found in {:?}", dll_path))?;
            let mut comp_raw: *mut c_void = ptr::null_mut();
            let iid = IComponent::IID;
            let hr = factory.createInstance(
                cid.as_ptr() as *const c_char,
                iid.as_ptr() as *const c_char,
                &mut comp_raw,
            );
            if hr != kResultOk || comp_raw.is_null() {
                return Err(anyhow!("createInstance(IComponent) failed hr={:#x}", hr));
            }
            let component = ComPtr::<IComponent>::from_raw(comp_raw as *mut IComponent)
                .ok_or_else(|| anyhow!("Invalid IComponent ptr"))?;

            let host_app = ComWrapper::new(StemDeskHostApp);
            let comp_handler = ComWrapper::new(StemDeskComponentHandler);
            let host_unk = host_app
                .to_com_ptr::<FUnknown>()
                .ok_or_else(|| anyhow!("HostApp FUnknown cast failed"))?;
            let hr_init = component.initialize(host_unk.as_ptr());
            if hr_init != kResultOk {
                return Err(anyhow!("IComponent::initialize failed hr={:#x}", hr_init));
            }

            // Discover IEditController (same object or separate controller class)
            let mut controller_is_separate = false;
            let mut controller: Option<ComPtr<IEditController>> =
                component.cast::<IEditController>();
            if controller.is_none() {
                let mut ctrl_cid: TUID = [0; 16];
                if component.getControllerClassId(&mut ctrl_cid) == kResultOk {
                    let mut ctrl_raw: *mut c_void = ptr::null_mut();
                    let ciid = IEditController::IID;
                    if factory.createInstance(
                        ctrl_cid.as_ptr() as *const c_char,
                        ciid.as_ptr() as *const c_char,
                        &mut ctrl_raw,
                    ) == kResultOk
                        && !ctrl_raw.is_null()
                    {
                        if let Some(ctrl) =
                            ComPtr::<IEditController>::from_raw(ctrl_raw as *mut IEditController)
                        {
                            if ctrl.initialize(host_unk.as_ptr()) == kResultOk {
                                controller_is_separate = true;
                                controller = Some(ctrl);
                            }
                        }
                    }
                }
            }

            if let Some(ref ctrl) = controller {
                if let Some(h_ref) = comp_handler.as_com_ref::<IComponentHandler>() {
                    let _ = ctrl.setComponentHandler(h_ref.as_ptr());
                }
                if controller_is_separate {
                    if let (Some(cp_comp), Some(cp_ctrl)) = (
                        component.cast::<IConnectionPoint>(),
                        ctrl.cast::<IConnectionPoint>(),
                    ) {
                        let _ = cp_comp.connect(cp_ctrl.as_ptr());
                        let _ = cp_ctrl.connect(cp_comp.as_ptr());
                    }
                }
            }

            let processor = component
                .cast::<IAudioProcessor>()
                .ok_or_else(|| anyhow!("Plugin does not implement IAudioProcessor"))?;

            // Query all audio input & output buses so multi-out VST3s (Trilian 8-out, Surge XT 3-out!) never AV!
            let num_in_audio = component.getBusCount(MediaTypes_::kAudio, BusDirections_::kInput).max(0) as usize;
            let num_out_audio = component.getBusCount(MediaTypes_::kAudio, BusDirections_::kOutput).max(0) as usize;
            let num_in_ev = component.getBusCount(MediaTypes_::kEvent, BusDirections_::kInput).max(0) as usize;

            let mut in_arrs: Vec<u64> = Vec::with_capacity(num_in_audio);
            let mut in_bus_bufs: Vec<Vec<Vec<f32>>> = Vec::with_capacity(num_in_audio);
            for b in 0..num_in_audio {
                let mut binfo: BusInfo = std::mem::zeroed();
                let ch = if component.getBusInfo(MediaTypes_::kAudio, BusDirections_::kInput, b as i32, &mut binfo) == kResultOk {
                    binfo.channelCount.max(1) as usize
                } else {
                    2
                };
                in_arrs.push(if ch == 1 { SpeakerArr::kMono } else { SpeakerArr::kStereo });
                in_bus_bufs.push((0..ch).map(|_| vec![0.0f32; max_block]).collect());
            }

            let mut out_arrs: Vec<u64> = Vec::with_capacity(num_out_audio.max(1));
            let mut out_bus_bufs: Vec<Vec<Vec<f32>>> = Vec::with_capacity(num_out_audio.max(1));
            for b in 0..num_out_audio {
                let mut binfo: BusInfo = std::mem::zeroed();
                let ch = if component.getBusInfo(MediaTypes_::kAudio, BusDirections_::kOutput, b as i32, &mut binfo) == kResultOk {
                    binfo.channelCount.max(1) as usize
                } else {
                    2
                };
                out_arrs.push(if ch == 1 { SpeakerArr::kMono } else { SpeakerArr::kStereo });
                out_bus_bufs.push((0..ch).map(|_| vec![0.0f32; max_block]).collect());
            }
            if out_bus_bufs.is_empty() {
                out_arrs.push(SpeakerArr::kStereo);
                out_bus_bufs.push(vec![vec![0.0f32; max_block], vec![0.0f32; max_block]]);
            }

            let _ = processor.setBusArrangements(
                if in_arrs.is_empty() { ptr::null_mut() } else { in_arrs.as_mut_ptr() },
                in_arrs.len() as i32,
                out_arrs.as_mut_ptr(),
                out_arrs.len() as i32,
            );

            let mut setup = ProcessSetup {
                processMode: ProcessModes_::kRealtime,
                symbolicSampleSize: SymbolicSampleSizes_::kSample32,
                maxSamplesPerBlock: max_block as i32,
                sampleRate: sample_rate,
            };
            let hr_setup = processor.setupProcessing(&mut setup);
            if hr_setup != kResultOk {
                return Err(anyhow!("setupProcessing failed hr={:#x}", hr_setup));
            }

            // Activate audio & event buses
            for b in 0..num_in_audio {
                let _ = component.activateBus(MediaTypes_::kAudio, BusDirections_::kInput, b as i32, if b == 0 { 1 } else { 0 });
            }
            for b in 0..num_out_audio {
                let _ = component.activateBus(MediaTypes_::kAudio, BusDirections_::kOutput, b as i32, 1);
            }
            for b in 0..num_in_ev {
                let _ = component.activateBus(MediaTypes_::kEvent, BusDirections_::kInput, b as i32, 1);
            }
            let hr_act = component.setActive(1);
            if hr_act != kResultOk {
                return Err(anyhow!("IComponent::setActive(1) failed hr={:#x}", hr_act));
            }
            let _ = processor.setProcessing(1);

            let mut inst = Self {
                name: chosen_name,
                sample_rate,
                max_block,
                processor,
                controller,
                component,
                controller_is_separate,
                _comp_handler: comp_handler,
                _host_app: host_app,
                in_events: ComWrapper::new(RealTimeEventList::new()),
                out_events: ComWrapper::new(RealTimeEventList::new()),
                in_params: ComWrapper::new(RealTimeParamChanges::new()),
                out_params: ComWrapper::new(RealTimeParamChanges::new()),
                param_by_slug: HashMap::new(),
                param_list: Vec::new(),
                midi_pb_param_id: None,
                midi_cc_param_ids: [None; 128],
                pending_params: Vec::with_capacity(64),
                pending_events: Vec::with_capacity(64),
                active_pitches: [false; 128],
                in_bus_bufs,
                out_bus_bufs,
                sample_pos: 0,
                spectrasonics_warmed: false,
            };

            inst.refresh_parameter_index();
            inst.refresh_midi_mapping();

            // Warmup silent block so internal DSP buffers allocate cleanly outside audio thread
            let mut wl = vec![0.0f32; max_block];
            let mut wr = vec![0.0f32; max_block];
            inst.process_block(&[], &mut wl, &mut wr, 115.0, false);

            Ok(inst)
        }
    }

    pub fn refresh_parameter_index(&mut self) {
        self.param_by_slug.clear();
        self.param_list.clear();
        let Some(ref ctrl) = self.controller else {
            return;
        };
        unsafe {
            let count = ctrl.getParameterCount();
            for i in 0..count {
                let mut info: ParameterInfo = std::mem::zeroed();
                if ctrl.getParameterInfo(i, &mut info) == kResultOk {
                    let title = string128_to_string(&info.title);
                    let short_t = string128_to_string(&info.shortTitle);
                    let slug = slugify_param_name(&title);
                    let meta = ParamMeta {
                        id: info.id,
                        title: title.clone(),
                        slug: slug.clone(),
                        step_count: info.stepCount,
                    };
                    if !slug.is_empty() {
                        self.param_by_slug.entry(slug).or_insert_with(|| meta.clone());
                    }
                    let tl = title.to_lowercase();
                    if !tl.is_empty() {
                        self.param_by_slug.entry(tl).or_insert_with(|| meta.clone());
                    }
                    let ss = slugify_param_name(&short_t);
                    if !ss.is_empty() {
                        self.param_by_slug.entry(ss).or_insert_with(|| meta.clone());
                    }
                    self.param_list.push(meta);
                }
            }
        }
    }

    fn refresh_midi_mapping(&mut self) {
        self.midi_pb_param_id = None;
        self.midi_cc_param_ids = [None; 128];

        let mapping: Option<ComPtr<IMidiMapping>> = self
            .controller
            .as_ref()
            .and_then(|c| c.cast::<IMidiMapping>())
            .or_else(|| self.component.cast::<IMidiMapping>());

        let Some(mm) = mapping else {
            return;
        };

        unsafe {
            let mut pid: ParamID = 0;
            if mm.getMidiControllerAssignment(
                0,
                0,
                ControllerNumbers_::kPitchBend as i16,
                &mut pid,
            ) == kResultOk
            {
                self.midi_pb_param_id = Some(pid);
            }
            for cc in 0..128usize {
                let mut cpid: ParamID = 0;
                if mm.getMidiControllerAssignment(0, 0, cc as i16, &mut cpid) == kResultOk {
                    self.midi_cc_param_ids[cc] = Some(cpid);
                }
            }
        }
    }

    pub fn pitch_bend_param_id(&self) -> Option<u32> {
        self.midi_pb_param_id
    }

    pub fn cc_param_id(&self, cc: u8) -> Option<u32> {
        self.midi_cc_param_ids.get(cc as usize).copied().flatten()
    }

    pub fn param_count(&self) -> usize {
        self.param_list.len()
    }

    pub fn find_param(&self, name: &str) -> Option<&ParamMeta> {
        let slug = slugify_param_name(name);
        self.param_by_slug
            .get(&slug)
            .or_else(|| self.param_by_slug.get(&name.to_lowercase()))
    }

    pub fn param_id(&self, name: &str) -> Option<u32> {
        self.find_param(name).map(|m| m.id)
    }

    /// Queue a normalized (`0.0..=1.0`) parameter update directly by `ParamID` for the next block.
    pub fn set_param_normalized(&mut self, param_id: u32, value_norm: f64) {
        let nv = value_norm.clamp(0.0, 1.0);
        if let Some(ref ctrl) = self.controller {
            unsafe {
                let _ = ctrl.setParamNormalized(param_id, nv);
            }
        }
        self.pending_params.push(MidiParamEvent {
            param_id,
            sample_offset: 0,
            value_norm: nv,
        });
    }

    /// Parse declarative recipe `"param_automation": { "<param_name>": [[t_s, val_0_1], ...] }`
    /// into resolved `AutomationCurve`s bound to this plugin's VST3 `ParamID`s.
    pub fn parse_param_automation(
        &self,
        obj: &serde_json::Map<String, serde_json::Value>,
    ) -> Vec<AutomationCurve> {
        let mut curves = Vec::new();
        for (param_name, val) in obj {
            let Some(arr) = val.as_array() else {
                continue;
            };
            let Some(meta) = self.find_param(param_name) else {
                eprintln!(
                    "  [VST3:{}] WARN param_automation parameter '{}' not found",
                    self.name, param_name
                );
                continue;
            };
            let mut pts: Vec<(f64, f64)> = Vec::with_capacity(arr.len());
            for item in arr {
                if let Some(pair) = item.as_array() {
                    if pair.len() >= 2 {
                        if let (Some(t), Some(v)) = (pair[0].as_f64(), pair[1].as_f64()) {
                            if t.is_finite() && v.is_finite() {
                                pts.push((t, v.clamp(0.0, 1.0)));
                            }
                        }
                    }
                }
            }
            if !pts.is_empty() {
                curves.push(AutomationCurve::new(meta.id, param_name.clone(), pts));
            }
        }
        curves
    }

    /// Parse declarative recipe `"cc_automation": { "<cc_num>": [[t_s, val_0_127], ...] }`
    /// into normalized `AutomationCurve`s bound to this plugin's `IMidiMapping` CC `ParamID`s.
    pub fn parse_cc_automation(
        &self,
        obj: &serde_json::Map<String, serde_json::Value>,
    ) -> Vec<AutomationCurve> {
        let mut curves = Vec::new();
        for (cc_key, val) in obj {
            let Some(arr) = val.as_array() else {
                continue;
            };
            let Ok(cc_num) = cc_key.trim().parse::<u8>() else {
                continue;
            };
            if cc_num > 127 {
                continue;
            }
            let Some(pid) = self.cc_param_id(cc_num) else {
                eprintln!(
                    "  [VST3:{}] WARN cc_automation CC {} has no IMidiMapping assignment",
                    self.name, cc_num
                );
                continue;
            };
            let mut pts: Vec<(f64, f64)> = Vec::with_capacity(arr.len());
            for item in arr {
                if let Some(pair) = item.as_array() {
                    if pair.len() >= 2 {
                        if let (Some(t), Some(v)) = (pair[0].as_f64(), pair[1].as_f64()) {
                            if t.is_finite() && v.is_finite() {
                                pts.push((t, (v.clamp(0.0, 127.0) / 127.0).clamp(0.0, 1.0)));
                            }
                        }
                    }
                }
            }
            if !pts.is_empty() {
                curves.push(AutomationCurve::new(pid, format!("cc_{}", cc_num), pts));
            }
        }
        curves
    }

    /// Set a parameter by pedalboard snake_case slug or VST3 title (supports both float 0..1 and choice string!).
    pub fn set_param_json(&mut self, name: &str, value: &serde_json::Value) -> bool {
        let Some(meta) = self.find_param(name).cloned() else {
            return false;
        };
        let Some(ref ctrl) = self.controller else {
            return false;
        };

        let norm_val: Option<f64> = if let Some(f) = value.as_f64() {
            if f > 1.0 && (meta.slug.contains("pitch_bend") || meta.slug.contains("pbrange")) {
                let n = unsafe { ctrl.plainParamToNormalized(meta.id, f) };
                if n.is_finite() && n < 0.999 {
                    Some(n.clamp(0.0, 1.0))
                } else {
                    // JUCE/Surge XT VST3 plainParamToNormalized is often identity (returns 2.0 -> clamps to 1.0 = 24 st!).
                    // Resolve via plugin display string ("2 semitones" / "2") before clamping!
                    let semi = f.round() as i32;
                    self.resolve_param_string_to_norm(&meta, &format!("{} semitones", semi))
                        .or_else(|| self.resolve_param_string_to_norm(&meta, &format!("{} st", semi)))
                        .or_else(|| self.resolve_param_string_to_norm(&meta, &format!("{}", semi)))
                        .or_else(|| Some(f.clamp(0.0, 1.0)))
                }
            } else {
                Some(f.clamp(0.0, 1.0))
            }
        } else if let Some(s) = value.as_str() {
            self.resolve_param_string_to_norm(&meta, s)
        } else if let Some(b) = value.as_bool() {
            Some(if b { 1.0 } else { 0.0 })
        } else {
            None
        };

        let Some(nv) = norm_val else {
            return false;
        };
        unsafe {
            let _ = ctrl.setParamNormalized(meta.id, nv);
        }
        self.pending_params.push(MidiParamEvent {
            param_id: meta.id,
            sample_offset: 0,
            value_norm: nv,
        });
        true
    }

    fn resolve_param_string_to_norm(&self, meta: &ParamMeta, target: &str) -> Option<f64> {
        let ctrl = self.controller.as_ref()?;
        let target_trim = target.trim();
        let target_lower = target_trim.to_lowercase();

        // 1) Try direct getParamValueByString
        let mut utf16: Vec<TChar> = target_trim.encode_utf16().collect();
        utf16.push(0);
        let mut out_val: ParamValue = 0.0;
        let hr = unsafe { ctrl.getParamValueByString(meta.id, utf16.as_mut_ptr(), &mut out_val) };
        if hr == kResultOk && out_val.is_finite() {
            return Some(out_val.clamp(0.0, 1.0));
        }

        // 2) Scan discrete steps if step_count > 0
        let steps = if meta.step_count > 0 && meta.step_count <= 256 {
            meta.step_count
        } else {
            64
        };
        let mut substr_match: Option<f64> = None;
        for step in 0..=steps {
            let norm = (step as f64) / (steps as f64);
            let mut s128: String128 = [0; 128];
            if unsafe { ctrl.getParamStringByValue(meta.id, norm, &mut s128) } == kResultOk {
                let s = string128_to_string(&s128).trim().to_lowercase();
                if s == target_lower {
                    return Some(norm);
                }
                if substr_match.is_none() && !s.is_empty() && (s.contains(&target_lower) || target_lower.contains(&s)) {
                    substr_match = Some(norm);
                }
            }
        }
        substr_match
    }

    pub fn set_pitch_bend_range_params(&mut self, pb_range: f64) {
        let ids: Vec<ParamMeta> = self
            .param_list
            .iter()
            .filter(|m| m.slug.contains("pitch_bend") || m.slug.contains("pbrange"))
            .cloned()
            .collect();
        let val = serde_json::json!(pb_range);
        for m in ids {
            let _ = self.set_param_json(&m.slug, &val);
        }
    }

    pub fn get_state(&self) -> Result<Vec<u8>> {
        let stream = ComWrapper::new(MemoryStream::new(Vec::new()));
        let ptr = stream
            .to_com_ptr::<IBStream>()
            .ok_or_else(|| anyhow!("IBStream ptr failed"))?;
        let hr = unsafe { self.component.getState(ptr.as_ptr()) };
        if hr != kResultOk {
            return Err(anyhow!("IComponent::getState failed hr={:#x}", hr));
        }
        Ok(stream.take_bytes())
    }

    pub fn set_state(&mut self, bytes: Vec<u8>) -> Result<()> {
        let stream = ComWrapper::new(MemoryStream::new(bytes.clone()));
        let ptr = stream
            .to_com_ptr::<IBStream>()
            .ok_or_else(|| anyhow!("IBStream ptr failed"))?;
        let hr = unsafe { self.component.setState(ptr.as_ptr()) };
        if hr != kResultOk {
            return Err(anyhow!("IComponent::setState failed hr={:#x}", hr));
        }
        if let Some(ref ctrl) = self.controller {
            let cstream = ComWrapper::new(MemoryStream::new(bytes));
            if let Some(cptr) = cstream.to_com_ptr::<IBStream>() {
                let _ = unsafe { ctrl.setComponentState(cptr.as_ptr()) };
            }
        }
        Ok(())
    }

    /// Load a captured `.vststate` file (either JUCE `VC2!` `<VST3PluginState>` from `sync_plugins.py capture`
    /// or raw `IComponent` state) into any VST3 instrument (e.g., NI Kontakt 8 / Electri6ity), pump Win32
    /// messages, and tick silent audio blocks so background DFD sample streaming completes cleanly!
    pub fn load_vst3_state_bytes(&mut self, raw_bytes: &[u8], wait_ms: u64) -> Result<()> {
        let (comp_bytes, ctrl_bytes) = crate::patch_loader::unpack_vst3_state_bytes(raw_bytes)?;
        self.set_state(comp_bytes)?;
        if let (Some(eb), Some(ctrl)) = (ctrl_bytes, self.controller.as_ref()) {
            let estream = ComWrapper::new(MemoryStream::new(eb));
            if let Some(eptr) = estream.to_com_ptr::<IBStream>() {
                let _ = unsafe { ctrl.setState(eptr.as_ptr()) };
            }
        }
        let half = Duration::from_millis(wait_ms / 2);
        pump_win32_messages(half);
        self.queue_all_notes_off();
        let mut wl = vec![0.0f32; self.max_block];
        let mut wr = vec![0.0f32; self.max_block];
        for _ in 0..12 {
            self.process_block(&[], &mut wl, &mut wr, 115.0, false);
        }
        pump_win32_messages(Duration::from_millis(wait_ms.saturating_sub(wait_ms / 2)));
        for _ in 0..8 {
            self.process_block(&[], &mut wl, &mut wr, 115.0, false);
        }
        self.refresh_parameter_index();
        self.refresh_midi_mapping();
        Ok(())
    }

    /// Queue All Notes Off + Sustain Off + explicit NoteOff for every active pitch!
    pub fn queue_all_notes_off(&mut self) {
        if let Some(pid) = self.cc_param_id(64) {
            self.pending_params.push(MidiParamEvent {
                param_id: pid,
                sample_offset: 0,
                value_norm: 0.0,
            });
        }
        if let Some(pid) = self.cc_param_id(123) {
            self.pending_params.push(MidiParamEvent {
                param_id: pid,
                sample_offset: 0,
                value_norm: 0.0,
            });
        }
        if let Some(pid) = self.cc_param_id(120) {
            self.pending_params.push(MidiParamEvent {
                param_id: pid,
                sample_offset: 0,
                value_norm: 0.0,
            });
        }
        if let Some(pid) = self.pitch_bend_param_id() {
            self.pending_params.push(MidiParamEvent {
                param_id: pid,
                sample_offset: 0,
                value_norm: 0.5,
            });
        }
        for p in 0..128usize {
            if self.active_pitches[p] {
                self.pending_events.push(MidiNoteEvent {
                    sample_offset: 0,
                    channel: 0,
                    pitch: p as u8,
                    velocity: 0,
                    is_on: false,
                    note_id: -1,
                });
                self.active_pitches[p] = false;
            }
        }
    }

    /// Load a Surge XT `.fxp` preset (`sub3` chunk), flush 8 silent blocks so Surge XT unpacks it,
    /// then apply `pb_range` and `param_overrides` cleanly!
    pub fn load_surge_fxp(
        &mut self,
        sub3_bytes: Vec<u8>,
        pb_range: f64,
        param_overrides: &HashMap<String, serde_json::Value>,
    ) -> Result<usize> {
        self.set_state(sub3_bytes)?;
        self.queue_all_notes_off();
        let mut wl = vec![0.0f32; self.max_block];
        let mut wr = vec![0.0f32; self.max_block];
        // Flush 8 silent blocks (~85ms @ 48k/512) so Surge XT unpacks the queued `sub3` patch
        // BEFORE parameter overrides are applied (otherwise Block 0 wipes overrides!).
        for _ in 0..8 {
            self.process_block(&[], &mut wl, &mut wr, 115.0, false);
        }
        self.refresh_parameter_index();
        self.refresh_midi_mapping();

        self.set_pitch_bend_range_params(pb_range);
        let mut applied = 0usize;
        for (k, v) in param_overrides {
            if self.set_param_json(k, v) {
                applied += 1;
            }
        }
        // Flush 2 blocks so the audio processor latches all queued IParameterChanges!
        for _ in 0..2 {
            self.process_block(&[], &mut wl, &mut wr, 115.0, false);
        }
        Ok(applied)
    }

    /// Inject a Spectrasonics `<SynthEngine>...</SynthEngine>` patch blob directly into Trilian/Keyscape IComponent state!
    pub fn load_spectrasonics_patch_xml(&mut self, patch_blob: &[u8], wait_ms: u64) -> Result<()> {
        let engine_xml = extract_tag_slice(patch_blob, b"<SynthEngine", b"</SynthEngine>")
            .ok_or_else(|| anyhow!("Patch blob missing <SynthEngine>...</SynthEngine>"))?;

        // First-time Spectrasonics DSP warmup note so STEAM engine initializes cleanly
        if !self.spectrasonics_warmed {
            let mut wl = vec![0.0f32; self.max_block];
            let mut wr = vec![0.0f32; self.max_block];
            let on = [MidiNoteEvent {
                sample_offset: 0,
                channel: 0,
                pitch: 60,
                velocity: 80,
                is_on: true,
                note_id: 1,
            }];
            self.process_block(&on, &mut wl, &mut wr, 115.0, true);
            for _ in 0..8 {
                self.process_block(&[], &mut wl, &mut wr, 115.0, true);
            }
            let off = [MidiNoteEvent {
                sample_offset: 0,
                channel: 0,
                pitch: 60,
                velocity: 0,
                is_on: false,
                note_id: 1,
            }];
            self.process_block(&off, &mut wl, &mut wr, 115.0, true);
            self.queue_all_notes_off();
            for _ in 0..8 {
                self.process_block(&[], &mut wl, &mut wr, 115.0, false);
            }
            self.spectrasonics_warmed = true;
        }

        let cur = self.get_state()?;
        let new_state = if cur.len() >= 24
            && u64::from_le_bytes(cur[0..8].try_into().unwrap()) == 999999999
        {
            let magic = u64::from_le_bytes(cur[0..8].try_into().unwrap());
            let ver = u64::from_le_bytes(cur[8..16].try_into().unwrap());
            let xml_sz = u64::from_le_bytes(cur[16..24].try_into().unwrap()) as usize;
            let xml_end = (24 + xml_sz).min(cur.len());
            let xml_part = &cur[24..xml_end];
            let trailer = &cur[xml_end..];
            let (b1, b2) = find_tag_bounds(xml_part, b"<SynthEngine", b"</SynthEngine>")
                .ok_or_else(|| anyhow!("Trilian state XML missing <SynthEngine>"))?;
            let mut new_xml = Vec::with_capacity(xml_part.len() + engine_xml.len());
            new_xml.extend_from_slice(&xml_part[..b1]);
            new_xml.extend_from_slice(engine_xml);
            new_xml.extend_from_slice(&xml_part[b2..]);
            let mut out = Vec::with_capacity(24 + new_xml.len() + trailer.len());
            out.extend_from_slice(&magic.to_le_bytes());
            out.extend_from_slice(&ver.to_le_bytes());
            out.extend_from_slice(&(new_xml.len() as u64).to_le_bytes());
            out.extend_from_slice(&new_xml);
            out.extend_from_slice(trailer);
            out
        } else {
            let (b1, b2) = find_tag_bounds(&cur, b"<SynthEngine", b"</SynthEngine>")
                .ok_or_else(|| anyhow!("Raw VST3 state missing <SynthEngine>"))?;
            let mut out = Vec::with_capacity(cur.len() + engine_xml.len());
            out.extend_from_slice(&cur[..b1]);
            out.extend_from_slice(engine_xml);
            out.extend_from_slice(&cur[b2..]);
            out
        };

        self.set_state(new_state)?;
        // Pump Windows message queue + tick silent audio blocks so STEAM finishes preloading bass samples!
        let half = Duration::from_millis(wait_ms / 2);
        pump_win32_messages(half);
        self.queue_all_notes_off();
        let mut wl = vec![0.0f32; self.max_block];
        let mut wr = vec![0.0f32; self.max_block];
        for _ in 0..12 {
            self.process_block(&[], &mut wl, &mut wr, 115.0, false);
        }
        pump_win32_messages(Duration::from_millis(wait_ms.saturating_sub(wait_ms / 2)));
        for _ in 0..4 {
            self.process_block(&[], &mut wl, &mut wr, 115.0, false);
        }
        Ok(())
    }

    /// Load a Steven Slate Drums 5 (`.ssd5kit`) kit preset + optional `.mop` mixer output preset
    /// directly into `SSDSampler5.vst3` IComponent state and pump Win32/JUCE messages so samples mount!
    #[allow(clippy::too_many_arguments)]
    pub fn load_ssd5_kit_file(
        &mut self,
        kit_path: &Path,
        mop_path: Option<&Path>,
        keep_instruments: Option<&[usize]>,
        master_vol: f32,
        tune_norm: Option<f32>,
        room_scale: Option<f32>,
        mic_scales: Option<&HashMap<String, f32>>,
        wait_ms: u64,
    ) -> Result<()> {
        let cur = self.get_state()?;
        if cur.len() < 12 || &cur[0..4] != b"VC2!" {
            return Err(anyhow!(
                "SSD5 get_state did not return VC2! header (len={}, head={:?})",
                cur.len(),
                &cur[..cur.len().min(16)]
            ));
        }
        let cur_sz = u32::from_le_bytes(cur[4..8].try_into().unwrap()) as usize;
        let cur_end = (8 + cur_sz).min(cur.len());
        let comp_xml = std::str::from_utf8(&cur[8..cur_end])
            .context("SSD5 component XML not UTF-8")?;
        let comp_tail = &cur[cur_end..];

        let kit_raw = std::fs::read(kit_path)
            .with_context(|| format!("Failed reading SSD5 kit {:?}", kit_path))?;
        if kit_raw.len() < 12 || &kit_raw[0..4] != b"VC2!" {
            return Err(anyhow!("SSD5 kit {:?} missing VC2! header", kit_path));
        }
        let kit_sz = u32::from_le_bytes(kit_raw[4..8].try_into().unwrap()) as usize;
        let kit_xml = std::str::from_utf8(&kit_raw[8..(8 + kit_sz).min(kit_raw.len())])
            .context("SSD5 kit XML not UTF-8")?;

        let mop_xml_owned: Option<String> = if let Some(mp) = mop_path {
            if mp.is_file() {
                let mb = std::fs::read(mp)?;
                if mb.len() >= 12 && &mb[0..4] == b"VC2!" {
                    let msz = u32::from_le_bytes(mb[4..8].try_into().unwrap()) as usize;
                    Some(
                        String::from_utf8_lossy(&mb[8..(8 + msz).min(mb.len())]).into_owned(),
                    )
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        // Parse XML attributes cleanly in order, merging comp <- kit (optionally pruned) <- mop!
        let mut merged_keys: Vec<String> = Vec::with_capacity(9000);
        let mut merged_map: HashMap<String, String> = HashMap::with_capacity(9000);

        let mut insert_attr = |k: String, v: String| {
            if !merged_map.contains_key(&k) {
                merged_keys.push(k.clone());
            }
            merged_map.insert(k, v);
        };

        for (k, v) in parse_xml_attrs(comp_xml) {
            insert_attr(k, v);
        }
        for (k, v) in parse_xml_attrs(kit_xml) {
            if let Some(keep) = keep_instruments {
                if let Some(idx) = extract_ssd5_instr_idx(&k) {
                    if !keep.contains(&idx) {
                        continue;
                    }
                }
            }
            insert_attr(k, v);
        }
        if let Some(ref mxml) = mop_xml_owned {
            for (k, v) in parse_xml_attrs(mxml) {
                insert_attr(k, v);
            }
        }
        insert_attr(
            "m_lastLoadedKitFileName".to_string(),
            kit_path.to_string_lossy().into_owned(),
        );
        insert_attr(
            "m_masterVol".to_string(),
            format!("{:.4}", master_vol.clamp(0.05, 1.5)),
        );
        // Optional per-instrument tuning override (`0.5` = neutral)
        if let Some(tn) = tune_norm {
            let tn_s = format!("{:.4}", tn.clamp(0.0, 1.0));
            let tune_keys: Vec<String> = merged_keys
                .iter()
                .filter(|k| k.ends_with("m_instrumentTune"))
                .cloned()
                .collect();
            for tk in tune_keys {
                merged_map.insert(tk, tn_s.clone());
            }
        }
        // Optional ambient room/OH mic scale (`0.0` = close mics only, `1.0` = kit default)
        if let Some(rs) = room_scale {
            let rs_c = rs.clamp(0.0, 2.0);
            let mic_name_keys: Vec<(String, String)> = merged_map
                .iter()
                .filter(|(k, v)| {
                    k.ends_with("m_micName")
                        && matches!(v.as_str(), "OH" | "Room" | "Room B" | "SLR")
                })
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            for (nk, _) in mic_name_keys {
                let vol_key = nk.replace("m_micName", "m_micVolume");
                if let Some(cur_v) = merged_map.get(&vol_key).and_then(|s| s.parse::<f32>().ok()) {
                    merged_map.insert(vol_key, format!("{:.4}", (cur_v * rs_c).clamp(0.0, 1.2)));
                }
            }
        }
        // Optional per-mic volume scale map (e.g. `{"Kick In": 0.25, "OH": 0.4}`)
        if let Some(ms_map) = mic_scales {
            if !ms_map.is_empty() {
                let scales_ci: HashMap<String, f32> = ms_map
                    .iter()
                    .map(|(k, &v)| (k.trim().to_lowercase(), v))
                    .collect();
                let matched_mics: Vec<(String, f32)> = merged_map
                    .iter()
                    .filter(|(k, _)| k.ends_with("m_micName"))
                    .filter_map(|(k, v)| {
                        let key_norm = v.trim().to_lowercase();
                        scales_ci.get(&key_norm).map(|&sc| (k.clone(), sc))
                    })
                    .collect();
                for (nk, sc) in matched_mics {
                    let vol_key = nk.replace("m_micName", "m_micVolume");
                    if merged_map.contains_key(&vol_key) {
                        if sc <= 0.001 {
                            merged_map.insert(vol_key, "0.0000".to_string());
                        } else if let Some(cur_v) =
                            merged_map.get(&vol_key).and_then(|s| s.parse::<f32>().ok())
                        {
                            let scaled = (cur_v * sc.clamp(0.0, 2.5)).clamp(0.0, 1.5);
                            merged_map.insert(vol_key, format!("{:.4}", scaled));
                        }
                    }
                }
            }
        }

        let mut out_xml = String::with_capacity(kit_xml.len() + 16384);
        out_xml.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?> <SSD_SAMPLER_STATE");
        for k in &merged_keys {
            if let Some(v) = merged_map.get(k) {
                out_xml.push(' ');
                out_xml.push_str(k);
                out_xml.push_str("=\"");
                out_xml.push_str(v);
                out_xml.push('"');
            }
        }
        out_xml.push_str("/>");

        let xb = out_xml.as_bytes();
        let mut new_state = Vec::with_capacity(8 + xb.len() + comp_tail.len());
        new_state.extend_from_slice(b"VC2!");
        new_state.extend_from_slice(&(xb.len() as u32).to_le_bytes());
        new_state.extend_from_slice(xb);
        new_state.extend_from_slice(comp_tail);

        self.set_state(new_state)?;

        // Pump Win32 / JUCE MessageManager AND tick silent audio blocks so SSD5 finishes mounting samples!
        let mut wl = vec![0.0f32; self.max_block];
        let mut wr = vec![0.0f32; self.max_block];
        let slices = (wait_ms / 150).max(4);
        for _ in 0..slices {
            pump_win32_messages(Duration::from_millis(150));
            for _ in 0..4 {
                self.process_block(&[], &mut wl, &mut wr, 117.5, false);
            }
        }
        Ok(())
    }

    pub fn out_bus_count(&self) -> usize {
        self.out_bus_bufs.len()
    }

    pub fn out_bus_peaks(&self, frames: usize) -> Vec<(usize, f32)> {
        let mut res = Vec::new();
        for (bi, bus) in self.out_bus_bufs.iter().enumerate() {
            let mut pk = 0.0f32;
            for ch in bus {
                let n = frames.min(ch.len());
                for &s in &ch[..n] {
                    if s.is_finite() {
                        pk = pk.max(s.abs());
                    }
                }
            }
            if pk > 1e-6 {
                res.push((bi, pk));
            }
        }
        res
    }

    pub fn process_block(
        &mut self,
        events: &[MidiNoteEvent],
        dst_l: &mut [f32],
        dst_r: &mut [f32],
        bpm: f64,
        playing: bool,
    ) {
        self.process_block_with_params(events, &[], dst_l, dst_r, bpm, playing);
    }

    /// Real-time audio block render supporting NoteOn/Off + Pitch Bend / CC / VST Parameter Changes!
    pub fn process_block_with_params(
        &mut self,
        events: &[MidiNoteEvent],
        param_events: &[MidiParamEvent],
        dst_l: &mut [f32],
        dst_r: &mut [f32],
        bpm: f64,
        playing: bool,
    ) {
        let frames = dst_l.len().min(dst_r.len()).min(self.max_block);
        if frames == 0 {
            return;
        }
        for bus in &mut self.out_bus_bufs {
            for ch in bus.iter_mut() {
                ch[..frames].fill(0.0);
            }
        }
        for bus in &mut self.in_bus_bufs {
            for ch in bus.iter_mut() {
                ch[..frames].fill(0.0);
            }
        }

        // Merge any queued pending_events (e.g. AllNotesOff) with current block's MIDI events
        if self.pending_events.is_empty() {
            for ev in events {
                let p = (ev.pitch as usize).min(127);
                self.active_pitches[p] = ev.is_on;
            }
            self.in_events.clear_and_fill(events);
        } else {
            let mut merged = Vec::with_capacity(self.pending_events.len() + events.len());
            merged.extend_from_slice(&self.pending_events);
            self.pending_events.clear();
            for ev in events {
                let p = (ev.pitch as usize).min(127);
                self.active_pitches[p] = ev.is_on;
                merged.push(*ev);
            }
            self.in_events.clear_and_fill(&merged);
        }
        self.out_events.clear_and_fill(&[]);

        // Fill inputParameterChanges from pending_params + block param_events.
        // If `param_events` provides a chased/scheduled value at sample_offset 0 for the same param_id
        // (e.g. active song pitch-bend after Seek/Play), let it supersede any reset queued in `pending_params`!
        self.in_params.clear();
        self.out_params.clear();
        for pe in self.pending_params.drain(..) {
            let overridden_at_zero = pe.sample_offset <= 0
                && param_events
                    .iter()
                    .any(|e| e.param_id == pe.param_id && e.sample_offset <= 0);
            if !overridden_at_zero {
                self.in_params.add_point(
                    pe.param_id,
                    pe.sample_offset.clamp(0, frames as i32 - 1),
                    pe.value_norm,
                );
            }
        }
        for pe in param_events {
            self.in_params
                .add_point(pe.param_id, pe.sample_offset.clamp(0, frames as i32 - 1), pe.value_norm);
        }

        unsafe {
            let mut in_chan_ptrs: Vec<Vec<*mut f32>> = self
                .in_bus_bufs
                .iter_mut()
                .map(|bus| bus.iter_mut().map(|ch| ch.as_mut_ptr()).collect())
                .collect();
            let mut in_buses: Vec<AudioBusBuffers> = in_chan_ptrs
                .iter_mut()
                .map(|ptrs| AudioBusBuffers {
                    numChannels: ptrs.len() as i32,
                    silenceFlags: (1u64 << ptrs.len().min(63)) - 1,
                    __field0: AudioBusBuffers__type0 {
                        channelBuffers32: ptrs.as_mut_ptr(),
                    },
                })
                .collect();

            let mut out_chan_ptrs: Vec<Vec<*mut f32>> = self
                .out_bus_bufs
                .iter_mut()
                .map(|bus| bus.iter_mut().map(|ch| ch.as_mut_ptr()).collect())
                .collect();
            let mut out_buses: Vec<AudioBusBuffers> = out_chan_ptrs
                .iter_mut()
                .map(|ptrs| AudioBusBuffers {
                    numChannels: ptrs.len() as i32,
                    silenceFlags: 0,
                    __field0: AudioBusBuffers__type0 {
                        channelBuffers32: ptrs.as_mut_ptr(),
                    },
                })
                .collect();

            let mut ctx: ProcessContext = std::mem::zeroed();
            ctx.state = ((if playing {
                ProcessContext_::StatesAndFlags_::kPlaying
            } else {
                0
            }) | ProcessContext_::StatesAndFlags_::kTempoValid
                | ProcessContext_::StatesAndFlags_::kTimeSigValid
                | ProcessContext_::StatesAndFlags_::kProjectTimeMusicValid) as u32;
            ctx.sampleRate = self.sample_rate;
            ctx.projectTimeSamples = self.sample_pos;
            ctx.tempo = bpm;
            ctx.timeSigNumerator = 4;
            ctx.timeSigDenominator = 4;
            ctx.projectTimeMusic = (self.sample_pos as f64 / self.sample_rate) * (bpm / 60.0);

            let in_ev_ptr = self.in_events.as_com_ref::<IEventList>().unwrap().as_ptr();
            let out_ev_ptr = self.out_events.as_com_ref::<IEventList>().unwrap().as_ptr();
            let in_pm_ptr = self
                .in_params
                .as_com_ref::<IParameterChanges>()
                .unwrap()
                .as_ptr();
            let out_pm_ptr = self
                .out_params
                .as_com_ref::<IParameterChanges>()
                .unwrap()
                .as_ptr();

            let mut pdata = ProcessData {
                processMode: ProcessModes_::kRealtime,
                symbolicSampleSize: SymbolicSampleSizes_::kSample32,
                numSamples: frames as i32,
                numInputs: in_buses.len() as i32,
                numOutputs: out_buses.len() as i32,
                inputs: if in_buses.is_empty() { ptr::null_mut() } else { in_buses.as_mut_ptr() },
                outputs: out_buses.as_mut_ptr(),
                inputParameterChanges: in_pm_ptr,
                outputParameterChanges: out_pm_ptr,
                inputEvents: in_ev_ptr,
                outputEvents: out_ev_ptr,
                processContext: &mut ctx,
            };

            let _ = self.processor.process(&mut pdata);
        }

        self.sample_pos += frames as i64;
        let main_bus = &self.out_bus_bufs[0];
        let src_l = &main_bus[0];
        let src_r = if main_bus.len() > 1 { &main_bus[1] } else { &main_bus[0] };
        let mut pk_l = 0.0f32;
        let mut pk_r = 0.0f32;
        for i in 0..frames {
            let l = src_l[i];
            let r = src_r[i];
            let sl = if l.is_finite() { l } else { 0.0 };
            let sr = if r.is_finite() { r } else { 0.0 };
            pk_l = pk_l.max(sl.abs());
            pk_r = pk_r.max(sr.abs());
            dst_l[i] = sl;
            dst_r[i] = sr;
        }
        // Dead-channel guard (protects against Surge Wide-filter single-side modes)
        if pk_l > 1e-4 && pk_r < pk_l * 1e-3 {
            dst_r[..frames].copy_from_slice(&dst_l[..frames]);
        } else if pk_r > 1e-4 && pk_l < pk_r * 1e-3 {
            dst_l[..frames].copy_from_slice(&dst_r[..frames]);
        }
    }
}

impl Drop for Vst3Instrument {
    fn drop(&mut self) {
        unsafe {
            let _ = self.processor.setProcessing(0);
            let _ = self.component.setActive(0);
            if self.controller_is_separate {
                if let Some(ref ctrl) = self.controller {
                    if let (Some(cp_comp), Some(cp_ctrl)) = (
                        self.component.cast::<IConnectionPoint>(),
                        ctrl.cast::<IConnectionPoint>(),
                    ) {
                        let _ = cp_comp.disconnect(cp_ctrl.as_ptr());
                        let _ = cp_ctrl.disconnect(cp_comp.as_ptr());
                    }
                    let _ = ctrl.terminate();
                }
            }
            let _ = self.component.terminate();
        }
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn find_tag_bounds(data: &[u8], open_tag: &[u8], close_tag: &[u8]) -> Option<(usize, usize)> {
    let i0 = find_subslice(data, open_tag)?;
    let rel = find_subslice(&data[i0..], close_tag)?;
    Some((i0, i0 + rel + close_tag.len()))
}

fn extract_tag_slice<'a>(data: &'a [u8], open_tag: &[u8], close_tag: &[u8]) -> Option<&'a [u8]> {
    let (a, b) = find_tag_bounds(data, open_tag, close_tag)?;
    Some(&data[a..b])
}

fn parse_xml_attrs(xml: &str) -> Vec<(String, String)> {
    let b = xml.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    // Skip any <?xml ... ?> declaration
    if let Some(pos) = xml.find("?>") {
        i = pos + 2;
    }
    // Skip opening tag name `<TAGNAME`
    while i < b.len() && b[i] != b'<' {
        i += 1;
    }
    while i < b.len() && !b[i].is_ascii_whitespace() && b[i] != b'>' {
        i += 1;
    }
    while i < b.len() {
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= b.len() || b[i] == b'/' || b[i] == b'>' {
            break;
        }
        let ks = i;
        while i < b.len() && b[i] != b'=' && !b[i].is_ascii_whitespace() {
            i += 1;
        }
        let ke = i;
        while i < b.len() && b[i] != b'"' {
            i += 1;
        }
        if i >= b.len() {
            break;
        }
        i += 1; // skip opening quote
        let vs = i;
        while i < b.len() && b[i] != b'"' {
            i += 1;
        }
        let ve = i;
        if i < b.len() {
            i += 1; // skip closing quote
        }
        if ke > ks {
            out.push((xml[ks..ke].to_string(), xml[vs..ve].to_string()));
        }
    }
    out
}

fn extract_ssd5_instr_idx(key: &str) -> Option<usize> {
    let rest = key
        .strip_prefix("SAMPLER_loadedInstrument_idx_")
        .or_else(|| key.strip_prefix("SamplerInstrumentInfo_Idx_"))?;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<usize>().ok()
}

#[cfg(test)]
mod automation_tests {
    use super::*;

    #[test]
    fn test_automation_curve_eval_and_poll() {
        // Unsorted points, clamping, non-finite filtering, hold before/after, linear interp, step jump
        let mut curve = AutomationCurve::new(
            42,
            "a_filter_1_cutoff".to_string(),
            vec![
                (4.0, 0.85),
                (1.0, 0.18),
                (f64::NAN, 0.5),
                (2.5, 0.515),
                (5.0, 1.4), // clamps to 1.0
            ],
        );
        assert_eq!(curve.points.len(), 4);
        // Hold before first keyframe
        assert!((curve.eval(0.0).unwrap() - 0.18).abs() < 1e-9);
        assert!((curve.eval(1.0).unwrap() - 0.18).abs() < 1e-9);
        // Linear interpolation between (1.0, 0.18) and (2.5, 0.515)
        assert!((curve.eval(1.75).unwrap() - 0.3475).abs() < 1e-9);
        // Exact knot and hold after last keyframe
        assert!((curve.eval(4.0).unwrap() - 0.85).abs() < 1e-9);
        assert!((curve.eval(5.0).unwrap() - 1.0).abs() < 1e-9);
        assert!((curve.eval(9.0).unwrap() - 1.0).abs() < 1e-9);

        // Poll emits on initial chase, suppresses tiny deltas (< 1e-4), emits on real movement, re-emits after reset_chase
        assert!((curve.poll(0.0).unwrap() - 0.18).abs() < 1e-9);
        assert!(curve.poll(0.5).is_none());
        assert!(curve.poll(1.0).is_none());
        assert!(curve.poll(1.0001).is_none()); // delta ~2.2e-5 < 1e-4
        assert!(curve.poll(1.01).is_some()); // delta ~2.2e-3 >= 1e-4
        curve.reset_chase();
        assert!(curve.poll(1.01).is_some());

        // Step jump at duplicate timestamp preserves post-jump value at t >= t_step
        let step = AutomationCurve::new(
            7,
            "step".to_string(),
            vec![(0.0, 0.2), (2.0, 0.2), (2.0, 0.8), (4.0, 0.8)],
        );
        assert!((step.eval(1.999).unwrap() - 0.2).abs() < 1e-9);
        assert!((step.eval(2.0).unwrap() - 0.8).abs() < 1e-9);
        assert!((step.eval(2.5).unwrap() - 0.8).abs() < 1e-9);
    }

    #[test]
    fn test_param_queue_sorted_and_deduped() {
        let q = RealTimeParamQueue::new();
        q.reset(99);
        q.push_point(128, 0.5);
        q.push_point(0, 0.2);
        q.push_point(0, 0.75); // replaces offset 0
        q.push_point(64, 0.4);
        let pts = q.points.lock().clone();
        assert_eq!(pts, vec![(0, 0.75), (64, 0.4), (128, 0.5)]);
    }

    #[test]
    fn test_surge_vst3_per_block_filter_automation() {
        let Some(surge_bundle) = crate::patch_loader::find_vst3("Surge XT") else {
            return; // Skip gracefully if Surge XT is not installed
        };
        let sr = 44100.0;
        let block = 512usize;
        let mut vst = Vst3Instrument::load(&surge_bundle, sr, block)
            .expect("Failed loading Surge XT.vst3");
        assert!(vst.set_param_json("a_filter_1_type", &serde_json::json!("LP 24 dB")));

        let auto_obj = serde_json::json!({
            "a_filter_1_cutoff": [[0.0, 0.18], [4.0, 0.85]]
        });
        let mut curves = vst.parse_param_automation(auto_obj.as_object().unwrap());
        assert_eq!(curves.len(), 1, "Expected a_filter_1_cutoff automation curve");

        // Flush 4 silent blocks to settle filter type
        let mut bl = vec![0.0f32; block];
        let mut br = vec![0.0f32; block];
        for _ in 0..4 {
            vst.process_block(&[], &mut bl, &mut br, 115.0, false);
        }

        let total_frames = (4.0 * sr) as usize;
        let mut out_l = vec![0.0f32; total_frames];
        let mut out_r = vec![0.0f32; total_frames];
        let mut pos = 0usize;
        let mut params_buf: Vec<MidiParamEvent> = Vec::with_capacity(4);
        while pos < total_frames {
            let n = (total_frames - pos).min(block);
            let t_s = pos as f64 / sr;
            params_buf.clear();
            for c in &mut curves {
                if let Some(val) = c.poll(t_s) {
                    params_buf.push(MidiParamEvent {
                        param_id: c.param_id,
                        sample_offset: 0,
                        value_norm: val,
                    });
                }
            }
            let notes: &[MidiNoteEvent] = if pos == 0 {
                &[
                    MidiNoteEvent { sample_offset: 0, channel: 0, pitch: 48, velocity: 100, is_on: true, note_id: 1 },
                    MidiNoteEvent { sample_offset: 0, channel: 0, pitch: 55, velocity: 100, is_on: true, note_id: 2 },
                    MidiNoteEvent { sample_offset: 0, channel: 0, pitch: 60, velocity: 100, is_on: true, note_id: 3 },
                ]
            } else {
                &[]
            };
            vst.process_block_with_params(notes, &params_buf, &mut bl[..n], &mut br[..n], 115.0, true);
            out_l[pos..pos + n].copy_from_slice(&bl[..n]);
            out_r[pos..pos + n].copy_from_slice(&br[..n]);
            pos += n;
        }

        assert!(out_l.iter().all(|x| x.is_finite()) && out_r.iter().all(|x| x.is_finite()));
        // Measure zero-crossing rate / high-frequency energy proxy (diff RMS / signal RMS)
        // which scales directly with spectral centroid on a sustained sawtooth chord!
        let brightness_hz = |i0: usize, i1: usize| -> f64 {
            let mut sum_sq = 0.0f64;
            let mut diff_sq = 0.0f64;
            for i in (i0 + 1)..i1 {
                let m0 = 0.5 * (out_l[i - 1] as f64 + out_r[i - 1] as f64);
                let m1 = 0.5 * (out_l[i] as f64 + out_r[i] as f64);
                sum_sq += m1 * m1;
                let d = m1 - m0;
                diff_sq += d * d;
            }
            let rms = (sum_sq / ((i1 - i0) as f64)).sqrt();
            assert!(rms > 1e-3, "Expected audible Surge XT signal, got rms={}", rms);
            let d_rms = (diff_sq / ((i1 - i0) as f64)).sqrt();
            // For sinusoid of freq f: diff_rms / rms = 2 * sin(pi * f / sr) ~= 2*pi*f/sr
            (d_rms / (rms + 1e-12)) * sr / (2.0 * std::f64::consts::PI)
        };
        let early_hz = brightness_hz((0.5 * sr) as usize, (1.5 * sr) as usize);
        let mid_hz = brightness_hz((1.5 * sr) as usize, (2.5 * sr) as usize);
        let late_hz = brightness_hz((2.5 * sr) as usize, (3.5 * sr) as usize);
        assert!(
            early_hz < mid_hz && mid_hz < late_hz && late_hz > early_hz * 1.8,
            "Expected monotonic filter sweep in Rust VST3 host: early={:.1}Hz, mid={:.1}Hz, late={:.1}Hz",
            early_hz, mid_hz, late_hz
        );
    }
}
