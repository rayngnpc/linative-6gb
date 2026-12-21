//! A host for native mods built for the "PengVIn" mod interface ([`abi`], version 1.4): Villain
//! Wear and its add-on NSFWear. The launcher installs them under a mods folder, one folder each
//! with a `mod.toml` (`library = "lib….so"`); `NATIV64_PENGVIN_DIR` names that folder and
//! `NATIV64_PENGVIN_MODS` the mods to load (comma separated folder names).
//!
//! Loading happens while the title is being loaded, before any title code runs ([`load`], from the
//! title's hook sets): each mod's `pengvin_mod_entry` gets its host table, so it can stage its code
//! patches then. A library that exports `villain_wear_addon_v1` (an add-on) is registered with
//! Villain Wear through the event `villain_wear:register_addon`, which only this loader emits:
//! the event makes Villain Wear call the address it carries. Events a mod emits while loading
//! wait until every mod has loaded, then run in order.
//!
//! What the runner gives the host comes through [`Platform`] (the title's natives, the output
//! size, the notice, the cursor, the title's patcher), so this module needs neither vkx nor the
//! title crate, and its tests load mods without either.

pub mod abi;
mod host;
mod keys;

use std::collections::VecDeque;
use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use abi::*;

pub const DIR_VAR: &str = "NATIV64_PENGVIN_DIR";
pub const MODS_VAR: &str = "NATIV64_PENGVIN_MODS";

/// What the runner gives the host. Every field may be missing (tests, an engine without it).
#[derive(Clone, Copy, Default)]
pub struct Platform {
    /// Calls a script native by id with argument cells; the result cells go to `ret`. On a title
    /// script thread inside the script tick only; false when refused.
    pub invoke: Option<fn(id: u64, args: &[u64], ret: &mut [u64]) -> bool>,
    /// Whether the title has a handler for the id.
    pub exists: Option<fn(id: u64) -> bool>,
    /// The size of the picture the title presents.
    pub output_size: Option<fn() -> (u32, u32)>,
    /// A line over the game for a while.
    pub notice: Option<fn(text: &str, ms: u32)>,
    /// The pointer shown and free (true) or captured by the game (false).
    pub cursor: Option<fn(visible: bool)>,
    /// Writes `new` over `old` at title code with the loader's patcher, while the title loads.
    pub patch: Option<fn(at: usize, old: &[u8], new: &[u8]) -> Result<(), String>>,
    /// The title's TLS block of the calling thread (0 on a host thread).
    pub tls_block: Option<fn() -> usize>,
}

/// The title image the mods act on.
#[derive(Clone, Copy, Default, Debug)]
pub struct Title {
    pub base: usize,
    pub size: u32,
    pub timestamp: u32,
}

struct Mod {
    id: String,
    /// The library handle (never closed: a mod's code may still be reachable from the title).
    _handle: usize,
    callbacks: Callbacks,
}

struct Subscriber {
    handle: u64,
    owner: usize,
    name: String,
    callback: EventFn,
    user: usize,
}

struct Event {
    from: usize,
    name: String,
    payload: String,
    flags: u32,
}

#[derive(Clone)]
pub(crate) struct Action {
    owner: usize,
    id: String,
    label: String,
    key: KeyChord,
    pad: PadChord,
    consume: bool,
    callback: Option<ActionFn>,
    user: usize,
}

struct Observer {
    handle: u64,
    callback: ScriptObserverFn,
    user: usize,
    /// The frame it said it was done for.
    done: u32,
}

#[derive(Default)]
struct State {
    mods: Vec<Mod>,
    subscribers: Vec<Subscriber>,
    events: VecDeque<Event>,
    actions: Vec<Action>,
    observers: Vec<Observer>,
    config: Vec<host::Setting>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static PLATFORM: OnceLock<Platform> = OnceLock::new();
static TITLE: OnceLock<Title> = OnceLock::new();
/// While mods load: emitted events wait.
static LOADING: AtomicBool = AtomicBool::new(false);
static NEXT_HANDLE: AtomicU64 = AtomicU64::new(1);
static FRAME: AtomicU32 = AtomicU32::new(0);

fn with_state<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(State::default))
}

fn platform() -> Platform {
    PLATFORM.get().copied().unwrap_or_default()
}

fn title() -> Title {
    TITLE.get().copied().unwrap_or_default()
}

fn next_handle() -> u64 {
    NEXT_HANDLE.fetch_add(1, Ordering::Relaxed)
}

fn say(line: &str) {
    eprintln!("nativ64-mods: {line}");
}

/// The mods folder and the mods asked for, from the environment.
pub fn requested() -> Option<(PathBuf, Vec<String>)> {
    let dir = std::env::var_os(DIR_VAR).filter(|d| !d.is_empty()).map(PathBuf::from)?;
    let names: Vec<String> = std::env::var(MODS_VAR)
        .unwrap_or_default()
        .split(',')
        .map(|n| n.trim().to_owned())
        .filter(|n| !n.is_empty())
        .collect();
    (!names.is_empty()).then_some((dir, names))
}

/// Sets what the runner gives the host; once, before [`load`].
pub fn set_platform(p: Platform) {
    let _ = PLATFORM.set(p);
}

/// The library a mod folder names: `library = "…"` of its `mod.toml`, a file in the folder.
pub fn library_of(dir: &Path) -> Result<PathBuf, String> {
    let toml = dir.join("mod.toml");
    let text = std::fs::read_to_string(&toml).map_err(|e| format!("{}: {e}", toml.display()))?;
    let name = text
        .lines()
        .filter_map(|l| l.split_once('='))
        .find(|(k, _)| k.trim() == "library")
        .map(|(_, v)| v.trim().trim_matches('"').to_owned())
        .ok_or_else(|| format!("{}: no library", toml.display()))?;
    if name.is_empty() || name.contains('/') || name.contains("..") {
        return Err(format!("{}: library {name:?} is not a file of the folder", toml.display()));
    }
    let lib = dir.join(&name);
    if !lib.is_file() {
        return Err(format!("{} is missing", lib.display()));
    }
    Ok(lib)
}

fn dl_error() -> String {
    // SAFETY: dlerror returns a thread-local string or null.
    let e = unsafe { libc::dlerror() };
    if e.is_null() {
        "unknown error".into()
    } else {
        // SAFETY: a NUL-terminated string from dlerror.
        unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned()
    }
}

/// A string that lives as long as the process (the host table points at it).
fn forever(s: &str) -> Utf8 {
    let s: &'static str = Box::leak(s.to_owned().into_boxed_str());
    Utf8::of(s)
}

/// Loads the mods asked for from `root`, for the title at `t`: each mod's entry, then the
/// add-ons' registration, then the events they emitted. Logs what each did; a mod that fails to
/// load is left out.
pub fn load(root: &Path, names: &[String], t: Title) {
    let _ = TITLE.set(t);
    LOADING.store(true, Ordering::Release);
    let mut addons: Vec<(String, usize, PathBuf)> = Vec::new();
    for name in names {
        if name.contains('/') || name.starts_with('.') {
            say(&format!("{name}: not a mod folder name"));
            continue;
        }
        let dir = root.join(name);
        match load_one(root, &dir, name) {
            Ok(Some(init)) => addons.push((name.clone(), init, dir)),
            Ok(None) => {}
            Err(why) => say(&format!("{name}: not loaded: {why}")),
        }
    }
    for (name, init, dir) in addons {
        let payload = format!(
            "{{\"init\":\"{init:#x}\",\"dir\":{}}}",
            json_string(&dir.to_string_lossy())
        );
        say(&format!("{name}: an add-on of Villain Wear: registered with it"));
        queue_event(usize::MAX, "villain_wear:register_addon", &payload, 0);
    }
    LOADING.store(false, Ordering::Release);
    drain_events();
}

fn json_string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// One mod: its library opened and its entry run. `Some(init)`: an add-on, with its entry.
fn load_one(root: &Path, dir: &Path, id: &str) -> Result<Option<usize>, String> {
    let lib = library_of(dir)?;
    let c = CString::new(lib.as_os_str().as_encoded_bytes()).map_err(|_| "a NUL in the path".to_owned())?;
    // SAFETY: a library the launcher installed; its initialisers run here.
    let handle = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if handle.is_null() {
        return Err(dl_error());
    }
    // SAFETY: a symbol lookup in the library just opened.
    let entry = unsafe { libc::dlsym(handle, ENTRY.as_ptr().cast()) };
    if entry.is_null() {
        // SAFETY: as above.
        let addon = unsafe { libc::dlsym(handle, ADDON_ENTRY.as_ptr().cast()) };
        if addon.is_null() {
            return Err(format!("{} has no pengvin_mod_entry", lib.display()));
        }
        return Ok(Some(addon as usize));
    }
    let data = root.join(".pengvin").join("data").join(id);
    std::fs::create_dir_all(&data).map_err(|e| format!("{}: {e}", data.display()))?;
    let index = with_state(|s| s.mods.len());
    let table: &'static HostApi = Box::leak(Box::new(host::table(index, id, &data, dir, title())));
    let mut callbacks = Callbacks {
        size: std::mem::size_of::<Callbacks>() as u32,
        user: 0,
        tick: None,
        overlay: None,
        on_key: None,
        on_mouse: None,
        on_gamepad: None,
        shutdown: None,
    };
    // Reserve the index before the entry runs: its calls name the mod by it.
    with_state(|s| {
        s.mods.push(Mod {
            id: id.to_owned(),
            _handle: handle as usize,
            callbacks: callbacks_none(),
        })
    });
    // SAFETY: the entry of the interface; a table and callbacks laid out as the header.
    let entry: EntryFn = unsafe { std::mem::transmute(entry) };
    let started = Instant::now();
    let ok = unsafe { entry(table, &mut callbacks) };
    if !ok {
        with_state(|s| s.mods[index].callbacks = callbacks_none());
        return Err("its entry refused to start (see its lines above)".into());
    }
    say(&format!("{id}: loaded from {} in {} ms", lib.display(), started.elapsed().as_millis()));
    with_state(|s| s.mods[index].callbacks = callbacks);
    Ok(None)
}

fn callbacks_none() -> Callbacks {
    Callbacks { size: 0, user: 0, tick: None, overlay: None, on_key: None, on_mouse: None, on_gamepad: None, shutdown: None }
}

pub(crate) fn mod_id(index: usize) -> String {
    with_state(|s| s.mods.get(index).map(|m| m.id.clone())).unwrap_or_else(|| "nativ64".into())
}

// ---------------------------------------------------------------- events

fn queue_event(from: usize, name: &str, payload: &str, flags: u32) {
    with_state(|s| {
        s.events.push_back(Event { from, name: name.to_owned(), payload: payload.to_owned(), flags })
    });
}

pub(crate) fn emit(from: usize, name: &str, payload: &str, flags: u32) -> bool {
    // A mod may not register add-ons: the event makes Villain Wear call its address.
    if name == "villain_wear:register_addon" {
        say(&format!("{}: emitted villain_wear:register_addon: refused", mod_id(from)));
        return false;
    }
    if LOADING.load(Ordering::Acquire) || flags & EVENT_DEFERRED != 0 {
        queue_event(from, name, payload, flags);
    } else {
        deliver(&Event { from, name: name.to_owned(), payload: payload.to_owned(), flags });
    }
    true
}

fn deliver(e: &Event) {
    let targets: Vec<(EventFn, usize)> = with_state(|s| {
        s.subscribers
            .iter()
            .filter(|t| t.name == e.name && !(e.flags & EVENT_EXCLUDE_SELF != 0 && t.owner == e.from))
            .map(|t| (t.callback, t.user))
            .collect()
    });
    for (f, user) in targets {
        // SAFETY: a subscriber's callback; the strings live through the call.
        unsafe {
            f(user, Utf8 { data: e.name.as_ptr(), len: e.name.len() }, Utf8 { data: e.payload.as_ptr(), len: e.payload.len() })
        };
    }
}

/// Runs the events that wait, in order, and the ones they emit meanwhile.
pub fn drain_events() {
    // A mod's barrier may emit again and again: a bound keeps a loop from holding the frame.
    for _ in 0..1024 {
        let Some(e) = with_state(|s| s.events.pop_front()) else { return };
        deliver(&e);
    }
}

pub(crate) fn subscribe(owner: usize, name: String, callback: EventFn, user: usize) -> u64 {
    let handle = next_handle();
    with_state(|s| s.subscribers.push(Subscriber { handle, owner, name, callback, user }));
    handle
}

pub(crate) fn unsubscribe(handle: u64) -> bool {
    with_state(|s| {
        let before = s.subscribers.len();
        s.subscribers.retain(|t| t.handle != handle);
        s.subscribers.len() != before
    })
}

// ---------------------------------------------------------------- script tick

thread_local! {
    /// The script thread whose observers run on this OS thread now, 0 outside.
    static SCRIPT_THREAD: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The title's TLS slot that holds the running script thread (build 1.0.2.1).
const TLS_SCRIPT_THREAD: usize = 0x1478;

pub(crate) fn on_script_thread() -> bool {
    SCRIPT_THREAD.with(|t| t.get()) != 0
}

pub(crate) fn current_script_thread() -> usize {
    SCRIPT_THREAD.with(|t| t.get())
}

pub(crate) fn register_observer(callback: ScriptObserverFn, user: usize) -> u64 {
    let handle = next_handle();
    with_state(|s| s.observers.push(Observer { handle, callback, user, done: 0 }));
    handle
}

pub(crate) fn unregister_observer(handle: u64) -> bool {
    with_state(|s| {
        let before = s.observers.len();
        s.observers.retain(|o| o.handle != handle);
        s.observers.len() != before
    })
}

/// From the title's script tick, on a script thread inside a native handler, `frame` the title's
/// frame count: the mods' ticks once per frame, then each observer that still wants threads this
/// frame with the running script thread.
pub fn script_tick(frame: u32) {
    // Most calls: every observer is done for this frame.
    if DONE_FRAME.load(Ordering::Acquire) == frame && FRAME.load(Ordering::Acquire) == frame {
        return;
    }
    if SCRIPT_THREAD.with(|t| t.get()) != 0 {
        return; // a native a mod called came back here
    }
    let thread = platform()
        .tls_block
        .map(|f| f())
        .filter(|&b| b >= 0x1_0000)
        // SAFETY: the title's TLS block of this script thread, which holds the slot.
        .map(|b| unsafe { *((b + TLS_SCRIPT_THREAD) as *const usize) })
        .unwrap_or(0);
    if thread < 0x1_0000 {
        return;
    }
    SCRIPT_THREAD.with(|t| t.set(thread));
    if FRAME.swap(frame, Ordering::AcqRel) != frame {
        frame_tick(frame);
    }
    let observers: Vec<(u64, ScriptObserverFn, usize)> = with_state(|s| {
        s.observers.iter().filter(|o| o.done != frame).map(|o| (o.handle, o.callback, o.user)).collect()
    });
    for (handle, f, user) in observers {
        // SAFETY: a mod's observer, on the script thread it asks for.
        let more = unsafe { f(user, thread, frame) };
        if !more {
            with_state(|s| {
                if let Some(o) = s.observers.iter_mut().find(|o| o.handle == handle) {
                    o.done = frame;
                }
            });
        }
    }
    SCRIPT_THREAD.with(|t| t.set(0));
    if with_state(|s| s.observers.iter().all(|o| o.done == frame)) {
        DONE_FRAME.store(frame, Ordering::Release);
    }
}

/// The frame every observer said it was done for.
static DONE_FRAME: AtomicU32 = AtomicU32::new(u32::MAX);

static LAST_TICK: Mutex<Option<Instant>> = Mutex::new(None);

fn frame_tick(frame: u32) {
    let now = Instant::now();
    let dt = {
        let mut last = LAST_TICK.lock().unwrap_or_else(|e| e.into_inner());
        let dt = last.map_or(0.0, |l| now.duration_since(l).as_secs_f64());
        *last = Some(now);
        dt
    };
    keys::next_frame();
    drain_events();
    let ticks: Vec<(unsafe extern "C" fn(usize, u32, f64, bool), usize)> =
        with_state(|s| s.mods.iter().filter_map(|m| m.callbacks.tick.map(|t| (t, m.callbacks.user))).collect());
    for (tick, user) in ticks {
        // SAFETY: a mod's tick callback.
        unsafe { tick(user, frame, dt, true) };
    }
}

// ---------------------------------------------------------------- input and overlay

pub use keys::{Input, blocked, input, pad, vk_of_usage};

/// A picture a mod gives for the top of the output: RGBA8, straight alpha, rows top first.
pub struct Picture {
    pub width: u32,
    pub height: u32,
    pub generation: u64,
    pub rgba: *const u8,
    pub len: usize,
    /// Left, top, width, height, as fractions of the output.
    pub placement: [f32; 4],
}

static PROVIDER: Mutex<Option<(ExternalOverlayProviderFn, usize)>> = Mutex::new(None);

pub(crate) fn set_provider(p: Option<(ExternalOverlayProviderFn, usize)>) {
    *PROVIDER.lock().unwrap_or_else(|e| e.into_inner()) = p;
}

/// The mods' picture for an output of `width` x `height`, if one is shown now. The pixels stay
/// valid until the next call (the mod keeps them).
pub fn picture(width: u32, height: u32) -> Option<Picture> {
    let (f, user) = (*PROVIDER.lock().unwrap_or_else(|e| e.into_inner()))?;
    let mut out = ExternalOverlayFrame {
        width: 0,
        height: 0,
        generation: 0,
        rgba_ptr: std::ptr::null(),
        rgba_len: 0,
        placement: [0.0; 4],
    };
    // SAFETY: the provider a mod set, with a frame to fill.
    if !unsafe { f(user, width, height, &mut out) } || out.rgba_ptr.is_null() {
        return None;
    }
    let need = out.width as usize * out.height as usize * 4;
    if out.width == 0 || out.height == 0 || out.rgba_len < need {
        return None;
    }
    Some(Picture {
        width: out.width,
        height: out.height,
        generation: out.generation,
        rgba: out.rgba_ptr,
        len: need,
        placement: out.placement,
    })
}

/// Shuts the mods down (their shutdown callbacks), at the end of a run.
pub fn shutdown() {
    let calls: Vec<(unsafe extern "C" fn(usize), usize)> =
        with_state(|s| s.mods.iter().filter_map(|m| m.callbacks.shutdown.map(|f| (f, m.callbacks.user))).collect());
    for (f, user) in calls {
        // SAFETY: a mod's shutdown callback, once.
        unsafe { f(user) };
    }
}

/// The ids of the mods loaded.
pub fn loaded() -> Vec<String> {
    with_state(|s| s.mods.iter().filter(|m| m.callbacks.size != 0).map(|m| m.id.clone()).collect())
}

pub(crate) fn actions_snapshot() -> Vec<(usize, KeyChord, PadChord, bool, Option<ActionFn>, usize, String)> {
    with_state(|s| {
        s.actions
            .iter()
            .enumerate()
            .map(|(i, a)| (i, a.key, a.pad, a.consume, a.callback, a.user, a.id.clone()))
            .collect()
    })
}

pub(crate) fn add_action(a: Action) -> u32 {
    with_state(|s| {
        if let Some(i) = s.actions.iter().position(|o| o.owner == a.owner && o.id == a.id) {
            s.actions[i] = a;
            return i as u32 + 1;
        }
        s.actions.push(a);
        s.actions.len() as u32
    })
}

pub(crate) fn action(id: u32) -> Option<Action> {
    with_state(|s| s.actions.get((id as usize).checked_sub(1)?).cloned())
}

pub(crate) fn mods_callbacks() -> Vec<(usize, Callbacks)> {
    with_state(|s| {
        s.mods
            .iter()
            .enumerate()
            .filter(|(_, m)| m.callbacks.size != 0)
            .map(|(i, m)| (i, m.callbacks))
            .collect()
    })
}

pub(crate) fn settings<R>(f: impl FnOnce(&mut Vec<host::Setting>) -> R) -> R {
    with_state(|s| f(&mut s.config))
}

#[cfg(test)]
mod tests;
