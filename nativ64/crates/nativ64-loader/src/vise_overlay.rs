//! VISE's overlay and keys on Linux. VISE's Luau plugin (`plugins/libvise-luau.so`) draws its
//! scripts' menus and HUD through a draw table a host gives it (`vise_luau_set_ui_bridge`) when
//! the host calls `vise_luau_dispatch_ui` at each present; on Windows its DX12 overlay does, on
//! Linux nobody did. Here vkx's interface (`vkx_ui_*`, Dear ImGui drawn on the card) is that
//! host: the runner gives this module vkx's side ([`Ui`]), and at each present the scripts draw.
//!
//! Insert opens and closes the overlay, as on Windows: while it is open the pointer is shown and
//! the keyboard and mouse go to it, not to the game. The scripts' `vise.input` reads the game
//! window's keys (`vise_luau_set_test_key`), only while the window has the keyboard, instead of
//! every keyboard of the computer from `/dev/input`.
//!
//! VISE's native plugins (its console, for one) draw through the core: the same table goes to
//! `vise_core_set_ui_bridge`, each present calls `vise_core_overlay_frame`, and the window's keys
//! go to `vise_core_overlay_key` as Windows virtual keys. While a plugin holds the keyboard
//! (`vise_core_input_capture`, the console while it is open) the game does not get the keys.
//!
//! The scripts' sounds (`vise.audio`) are mixed by VISE and added to nativ64's sound output at each
//! period (`vise_luau_audio_mix`), with any renderer.
//!
//! The scripts' controller (`vise.input.pad_*`) is the one nativ64 reads for the game, given through
//! `vise_luau_set_test_pad` at each change, so VISE starts no SDL of its own inside the game. The
//! core gets it too (`vise_core_set_pad`) for its native plugins.
//!
//! VISE's menu (`plugins/libvise-menu.so`) draws through the core with its own Dear ImGui and takes
//! its keys from the core. When it takes Insert (its own toggle) the overlay follows the menu instead
//! of Insert: open while the menu is (`vise_core_menu_open`), so the scripts' windows show with it, and
//! the keys go to the menu, not to the interface. While the menu is open the game gets none of the
//! buttons it uses (`vise_core_pad_capture`).

use std::ffi::{c_char, c_int, c_void, CString};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::pengvin::Input;

/// vkx's interface, from the runner.
#[derive(Clone, Copy)]
pub struct Ui {
    /// The draw table (`VkxUiBridge`, laid out as VISE's `vise_luau_ui_bridge_v1`).
    pub bridge: fn() -> Option<&'static [u64; BRIDGE_WORDS]>,
    /// Sets the call made at each present with the output's size (once).
    pub set_frame: fn(fn(u32, u32)) -> bool,
    /// An input event for the interface: kind, code, down, x, y (`vkx_ui_event`).
    pub event: fn(u32, i32, bool, f32, f32),
    /// The pointer shown and free (true) or the game's again.
    pub cursor: fn(bool),
    /// The folder pictures and fonts are found in (VISE's scripts folder).
    pub asset_root: fn(&std::path::Path) -> bool,
}

/// `VkxUiBridge` in 64-bit words: its size and padding, the context, 28 functions, and
/// `draw_lists` (0 from a vkx before 0.59), which VISE's core gives plugins that draw with their
/// own Dear ImGui (vise-menu).
pub const BRIDGE_WORDS: usize = 31;

const INSERT: u32 = 0x49; // USB HID usage
const UI_POINTER: u32 = 1;
const UI_BUTTON: u32 = 2;
const UI_WHEEL: u32 = 3;
const UI_KEY: u32 = 4;
const UI_FOCUS: u32 = 6;

#[repr(C)]
#[derive(Clone, Copy)]
struct StrView {
    data: *const c_char,
    len: usize,
}

/// The Luau plugin's host functions (`plugins/luau/include/vise_luau.h`).
#[derive(Clone, Copy)]
struct Luau {
    set_ui_bridge: unsafe extern "C" fn(*const c_void) -> c_int,
    dispatch_ui: unsafe extern "C" fn(c_int) -> c_int,
    set_test_key: unsafe extern "C" fn(StrView, c_int) -> c_int,
    /// Absent from an older plugin.
    set_test_pad: Option<unsafe extern "C" fn(StrView, f32) -> c_int>,
}

/// VISE core's overlay host functions (`core/include/vise/core_runtime.h`, Linux).
#[derive(Clone, Copy)]
struct Core {
    set_ui_bridge: unsafe extern "C" fn(*const c_void, u32) -> c_int,
    overlay_frame: unsafe extern "C" fn(c_int) -> c_int,
    overlay_key: unsafe extern "C" fn(u32, c_int, u32) -> c_int,
    input_capture: unsafe extern "C" fn() -> c_int,
    /// Absent from an older core (before vise-menu ran on Linux).
    set_pad: Option<unsafe extern "C" fn(*const CorePad)>,
    pad_capture: Option<unsafe extern "C" fn(*mut c_int) -> u32>,
    menu_open: Option<unsafe extern "C" fn() -> c_int>,
}

/// `vise_core_pad_v1`: the controller in XInput's terms.
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Debug)]
struct CorePad {
    size: u32,
    buttons: u32,
    left_trigger: u8,
    right_trigger: u8,
    left_x: i16,
    left_y: i16,
    right_x: i16,
    right_y: i16,
}

static UI: OnceLock<Ui> = OnceLock::new();
static LUAU: OnceLock<Luau> = OnceLock::new();
/// The core took the draw table: its plugins draw and get keys.
static CORE: OnceLock<Core> = OnceLock::new();
/// Asked the core once (a core without the functions answers the same later).
static CORE_ASKED: AtomicBool = AtomicBool::new(false);
/// The draw table is VISE's (`vise_luau_set_ui_bridge` took it).
static BOUND: AtomicBool = AtomicBool::new(false);
static OPEN: AtomicBool = AtomicBool::new(false);
/// VISE's menu took Insert: the overlay follows it.
static MENU: AtomicBool = AtomicBool::new(false);
static FRAMES: AtomicU32 = AtomicU32::new(0);
/// The output's size at the last present (width << 32 | height).
static OUTPUT: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
struct Pointer {
    window: (u32, u32),
    viewport: [f64; 4],
    at: [f64; 2],
}
static POINTER: Mutex<Pointer> = Mutex::new(Pointer { window: (0, 0), viewport: [0.0, 0.0, 1.0, 1.0], at: [0.0; 2] });

/// Starts the overlay on vkx's interface when the run loads VISE. False without VISE or with an
/// interface set already.
pub fn attach(ui: Ui) -> bool {
    let Some(dir) = crate::mods::requested() else { return false };
    if UI.set(ui).is_err() {
        return false;
    }
    // Scripts name their pictures and fonts relative to their folder, as on Windows.
    if !(ui.asset_root)(&dir.join("scripts")) {
        eprintln!("nativ64-mods: this vkx cannot draw VISE's pictures from files (vkx 0.58 or newer needed)");
    }
    (ui.set_frame)(frame)
}

/// Whether the overlay is open.
pub fn open() -> bool {
    OPEN.load(Ordering::Acquire)
}

/// At each present, on the presenting thread: binds the table once the Luau plugin is up, then
/// lets the scripts draw (their menus only while the overlay is open).
fn frame(width: u32, height: u32) {
    OUTPUT.store(u64::from(width) << 32 | u64::from(height), Ordering::Relaxed);
    if !BOUND.load(Ordering::Acquire) {
        // About twice a second until VISE has loaded its plugin and started its runtime.
        if FRAMES.fetch_add(1, Ordering::Relaxed) % 30 == 0 {
            bind();
        }
        return;
    }
    if MENU.load(Ordering::Acquire) {
        if let (Some(f), Some(ui)) = (CORE.get().and_then(|c| c.menu_open), UI.get()) {
            // SAFETY: a plain read.
            set_open(unsafe { f() } != 0, ui);
        }
    }
    if let Some(l) = LUAU.get() {
        // SAFETY: the plugin's dispatch, on the thread that draws, as its header asks.
        unsafe { (l.dispatch_ui)(c_int::from(open())) };
    }
    if let Some(c) = CORE.get() {
        // SAFETY: the core's overlay frame, on the thread that draws, after the table was given.
        unsafe { (c.overlay_frame)(c_int::from(open())) };
    }
}

fn bind() {
    let Some(l) = luau() else { return };
    let Some(table) = UI.get().and_then(|ui| (ui.bridge)()) else { return };
    // SAFETY: a table laid out as vise_luau_ui_bridge_v1 that lives as long as the process; the
    // plugin copies it.
    if unsafe { (l.set_ui_bridge)(table.as_ptr().cast()) } != 0 {
        return; // its runtime is not up yet
    }
    // From now on the scripts' keys are the game window's (an empty name lifts every key), and their
    // controller nativ64's (unplugged until its first state).
    // SAFETY: empty views.
    unsafe { (l.set_test_key)(StrView { data: std::ptr::null(), len: 0 }, 0) };
    if let Some(f) = l.set_test_pad {
        unsafe { f(StrView { data: std::ptr::null(), len: 0 }, 0.0) };
    }
    bind_core(table);
    BOUND.store(true, Ordering::Release);
    eprintln!("nativ64-mods: VISE's overlay is ready: Insert opens and closes it");
}

/// Gives the core the draw table, once, when its library has the overlay host.
fn bind_core(table: &'static [u64; BRIDGE_WORDS]) {
    if CORE_ASKED.swap(true, Ordering::AcqRel) {
        return;
    }
    let Some(dir) = crate::mods::requested() else { return };
    let c = match CString::new(dir.join(crate::mods::CORE).as_os_str().as_encoded_bytes()) {
        Ok(c) => c,
        Err(_) => return,
    };
    // SAFETY: a NUL-terminated path; NOLOAD finds the copy nativ64 opened and loads nothing.
    let h = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD) };
    if h.is_null() {
        return;
    }
    // SAFETY: a live handle and NUL-terminated names.
    let sym = |name: &std::ffi::CStr| unsafe { libc::dlsym(h, name.as_ptr()) };
    let f = [
        sym(c"vise_core_set_ui_bridge"),
        sym(c"vise_core_overlay_frame"),
        sym(c"vise_core_overlay_key"),
        sym(c"vise_core_input_capture"),
    ];
    if f.iter().any(|p| p.is_null()) {
        eprintln!("nativ64-mods: this VISE core has no overlay host: its native plugins draw nothing");
        return;
    }
    let (g0, g1, g2) = (sym(c"vise_core_set_pad"), sym(c"vise_core_pad_capture"), sym(c"vise_core_menu_open"));
    // SAFETY: the prototypes of core_runtime.h (VISE_CALL is the C convention on Linux).
    let core = unsafe {
        Core {
            set_ui_bridge: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*const c_void, u32) -> c_int>(f[0]),
            overlay_frame: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(c_int) -> c_int>(f[1]),
            overlay_key: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(u32, c_int, u32) -> c_int>(f[2]),
            input_capture: std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> c_int>(f[3]),
            set_pad: (!g0.is_null()).then(|| std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*const CorePad)>(g0)),
            pad_capture: (!g1.is_null())
                .then(|| std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_int) -> u32>(g1)),
            menu_open: (!g2.is_null()).then(|| std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> c_int>(g2)),
        }
    };
    // The table with draw_lists when vkx has it, else as before.
    let words = if table[BRIDGE_WORDS - 1] != 0 { BRIDGE_WORDS } else { BRIDGE_WORDS - 1 };
    // SAFETY: a table laid out as vise_luau_ui_bridge_v1 (then draw_lists) that lives as long as the
    // process; the core copies it.
    if unsafe { (core.set_ui_bridge)(table.as_ptr().cast(), (words * 8) as u32) } != 1 {
        eprintln!("nativ64-mods: VISE's core did not take the overlay's draw table");
        return;
    }
    let _ = CORE.set(core);
}

/// The Windows key a plugin gets: Windows sends the plain modifier, not its side.
fn plugin_vk(vk: u8) -> u8 {
    match vk {
        0xa0 | 0xa1 => 0x10,
        0xa2 | 0xa3 => 0x11,
        0xa4 | 0xa5 => 0x12,
        _ => vk,
    }
}

/// VISE_KEY_MOD_* of the modifiers held, and the repeat flag.
fn plugin_mods(repeat: bool) -> u32 {
    let sides = SIDES.load(Ordering::Acquire);
    let mut m = 0;
    if sides & 0b11 != 0 {
        m |= 1; // SHIFT
    }
    if sides & 0b1100 != 0 {
        m |= 2; // CTRL
    }
    if sides & 0b11_0000 != 0 {
        m |= 4; // ALT
    }
    if repeat {
        m |= 8; // REPEAT
    }
    m
}

/// Sends a key to the core's plugins. True: a plugin holds the keyboard, so the game gets none.
fn core_key(vk: u8, down: bool, repeat: bool) -> bool {
    let Some(c) = CORE.get() else { return false };
    // SAFETY: the core's key entry; it guards its plugins itself. 2: a plugin's key hook kept it.
    let kept = unsafe { (c.overlay_key)(u32::from(plugin_vk(vk)), c_int::from(down), plugin_mods(repeat)) } == 2;
    // SAFETY: a plain read.
    kept || unsafe { (c.input_capture)() != 0 }
}

/// VISE's Luau plugin, once VISE has loaded it (it stays loaded).
fn luau() -> Option<Luau> {
    if let Some(l) = LUAU.get() {
        return Some(*l);
    }
    let path = crate::mods::requested()?.join("plugins").join("libvise-luau.so");
    let c = CString::new(path.as_os_str().as_encoded_bytes()).ok()?;
    // SAFETY: a NUL-terminated path; NOLOAD finds the copy VISE opened and loads nothing.
    let h = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD) };
    if h.is_null() {
        return None;
    }
    // SAFETY: a live handle and NUL-terminated names.
    let sym = |name: &std::ffi::CStr| unsafe { libc::dlsym(h, name.as_ptr()) };
    let (a, b, c) = (sym(c"vise_luau_set_ui_bridge"), sym(c"vise_luau_dispatch_ui"), sym(c"vise_luau_set_test_key"));
    if a.is_null() || b.is_null() || c.is_null() {
        eprintln!("nativ64-mods: VISE's Luau plugin has no overlay functions: its overlay stays off");
        // Asked again later; a plugin without them answers the same.
        return None;
    }
    let d = sym(c"vise_luau_set_test_pad");
    // SAFETY: the prototypes of vise_luau.h (VISE_CALL is the C convention on Linux).
    let l = unsafe {
        Luau {
            set_ui_bridge: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*const c_void) -> c_int>(a),
            dispatch_ui: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(c_int) -> c_int>(b),
            set_test_key: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(StrView, c_int) -> c_int>(c),
            set_test_pad: (!d.is_null())
                .then(|| std::mem::transmute::<*mut c_void, unsafe extern "C" fn(StrView, f32) -> c_int>(d)),
        }
    };
    Some(*LUAU.get_or_init(|| l))
}

fn set_key(name: &str, down: bool) {
    if let Some(l) = LUAU.get() {
        // SAFETY: a view of a string that outlives the call.
        unsafe { (l.set_test_key)(StrView { data: name.as_ptr().cast(), len: name.len() }, c_int::from(down)) };
    }
}

/// The name VISE's scripts know a Windows virtual key by (`input_keys.cpp`), if they know it.
pub(crate) fn key_name(vk: u8) -> Option<String> {
    let named = match vk {
        b'A'..=b'Z' | b'0'..=b'9' => return Some(char::from(vk).to_string()),
        0x70..=0x87 => return Some(format!("F{}", vk - 0x6f)),
        0x60..=0x69 => return Some(format!("NUMPAD{}", vk - 0x60)),
        0x01 => "LMB",
        0x02 => "RMB",
        0x04 => "MMB",
        0x08 => "BACKSPACE",
        0x09 => "TAB",
        0x0d => "ENTER",
        0x10 => "SHIFT",
        0x11 => "CTRL",
        0x12 => "ALT",
        0x13 => "PAUSE",
        0x14 => "CAPSLOCK",
        0x1b => "ESC",
        0x20 => "SPACE",
        0x21 => "PAGEUP",
        0x22 => "PAGEDOWN",
        0x23 => "END",
        0x24 => "HOME",
        0x25 => "LEFT",
        0x26 => "UP",
        0x27 => "RIGHT",
        0x28 => "DOWN",
        0x2d => "INSERT",
        0x2e => "DELETE",
        0x6a => "MULTIPLY",
        0x6b => "ADD",
        0x6d => "SUBTRACT",
        0x6e => "DECIMAL",
        0x6f => "DIVIDE",
        0xa0 => "LSHIFT",
        0xa1 => "RSHIFT",
        0xa2 => "LCTRL",
        0xa3 => "RCTRL",
        0xa4 => "LALT",
        0xa5 => "RALT",
        0xba => ";",
        0xbb => "=",
        0xbc => ",",
        0xbd => "-",
        0xbe => ".",
        0xbf => "/",
        0xc0 => "`",
        0xdb => "[",
        0xdc => "\\",
        0xdd => "]",
        0xde => "'",
        _ => return None,
    };
    Some(named.to_string())
}

/// Sided modifiers held, for the plain ones (bit per LSHIFT..RALT).
static SIDES: AtomicU32 = AtomicU32::new(0);

fn script_key(vk: u8, down: bool) {
    if let Some(name) = key_name(vk) {
        set_key(&name, down);
    }
    if (0xa0..=0xa5).contains(&vk) {
        let bit = 1u32 << (vk - 0xa0);
        let sides = if down { SIDES.fetch_or(bit, Ordering::AcqRel) | bit } else { SIDES.fetch_and(!bit, Ordering::AcqRel) & !bit };
        let plain = [("SHIFT", 0b11), ("CTRL", 0b1100), ("ALT", 0b11_0000)];
        for (name, mask) in plain {
            if mask & bit != 0 {
                set_key(name, sides & mask != 0);
            }
        }
    }
}

/// GameInput's buttons by the names VISE's scripts know them by (`input_pad.cpp`).
const PAD_BUTTONS: [(u32, &str); 14] = [
    (nativ64::gameinput::MENU, "START"),
    (nativ64::gameinput::VIEW, "BACK"),
    (nativ64::gameinput::A, "A"),
    (nativ64::gameinput::B, "B"),
    (nativ64::gameinput::X, "X"),
    (nativ64::gameinput::Y, "Y"),
    (nativ64::gameinput::UP, "DPAD_UP"),
    (nativ64::gameinput::DOWN, "DPAD_DOWN"),
    (nativ64::gameinput::LEFT, "DPAD_LEFT"),
    (nativ64::gameinput::RIGHT, "DPAD_RIGHT"),
    (nativ64::gameinput::LEFT_SHOULDER, "LB"),
    (nativ64::gameinput::RIGHT_SHOULDER, "RB"),
    (nativ64::gameinput::LEFT_THUMB, "LS"),
    (nativ64::gameinput::RIGHT_THUMB, "RS"),
];

type AudioMix = unsafe extern "C" fn(*mut f32, u32, u32) -> u32;
/// VISE's mix once its Luau plugin is loaded (asked about every half second until then).
static AUDIO: OnceLock<Option<AudioMix>> = OnceLock::new();
static AUDIO_TRIES: AtomicU32 = AtomicU32::new(0);

fn audio_mix_fn() -> Option<AudioMix> {
    if let Some(f) = AUDIO.get() {
        return *f;
    }
    if AUDIO_TRIES.fetch_add(1, Ordering::Relaxed) % 50 != 0 {
        return None;
    }
    let path = crate::mods::requested()?.join("plugins").join("libvise-luau.so");
    let c = CString::new(path.as_os_str().as_encoded_bytes()).ok()?;
    // SAFETY: a NUL-terminated path; NOLOAD finds the copy VISE opened and loads nothing.
    let h = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD) };
    if h.is_null() {
        return None; // not loaded yet
    }
    // SAFETY: a live handle and a NUL-terminated name.
    let p = unsafe { libc::dlsym(h, c"vise_luau_audio_mix".as_ptr()) };
    // SAFETY: the prototype of vise_luau.h's vise_luau_audio_mix_fn.
    let f = (!p.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, AudioMix>(p) });
    if f.is_none() {
        eprintln!("nativ64-mods: this VISE's Luau plugin has no sound output on Linux: vise.audio stays silent");
    }
    *AUDIO.get_or_init(|| f)
}

/// nativ64's sound output, at each period (interleaved stereo at 48 kHz): adds what VISE's scripts play.
pub fn mix_audio(period: &mut [f32]) {
    let Some(f) = audio_mix_fn() else { return };
    let frames = (period.len() / 2) as u32;
    // SAFETY: a buffer of `frames` stereo frames for the call; VISE adds into it.
    unsafe { f(period.as_mut_ptr(), frames, nativ64::audio_out::RATE) };
}

/// The last state given to the scripts; None before the first.
static PAD_GIVEN: Mutex<Option<nativ64::gameinput::ModPad>> = Mutex::new(None);

/// What changed from `old` (None: everything) to `new`, as (name, value) for `vise_luau_set_test_pad`.
fn pad_changes(old: Option<&nativ64::gameinput::ModPad>, new: &nativ64::gameinput::ModPad) -> Vec<(&'static str, f32)> {
    let mut out = Vec::new();
    for (bit, name) in PAD_BUTTONS {
        let down = new.buttons & bit != 0;
        if old.is_none_or(|o| (o.buttons & bit != 0) != down) {
            out.push((name, if down { 1.0 } else { 0.0 }));
        }
    }
    let axes = |p: &nativ64::gameinput::ModPad| {
        [
            ("LX", p.left_x.clamp(-1.0, 1.0)),
            ("LY", p.left_y.clamp(-1.0, 1.0)),
            ("RX", p.right_x.clamp(-1.0, 1.0)),
            ("RY", p.right_y.clamp(-1.0, 1.0)),
            ("LT", p.left_trigger.clamp(0.0, 1.0)),
            ("RT", p.right_trigger.clamp(0.0, 1.0)),
        ]
    };
    let now = axes(new);
    let before = old.map(axes);
    for (i, (name, v)) in now.into_iter().enumerate() {
        let v = if v.is_finite() { v } else { 0.0 };
        if before.is_none_or(|b| b[i].1 != v) {
            out.push((name, v));
        }
    }
    out
}

/// GameInput's buttons and XInput's, for the core's plugins.
const XINPUT_BUTTONS: [(u32, u32); 14] = [
    (nativ64::gameinput::UP, 0x0001),
    (nativ64::gameinput::DOWN, 0x0002),
    (nativ64::gameinput::LEFT, 0x0004),
    (nativ64::gameinput::RIGHT, 0x0008),
    (nativ64::gameinput::MENU, 0x0010),
    (nativ64::gameinput::VIEW, 0x0020),
    (nativ64::gameinput::LEFT_THUMB, 0x0040),
    (nativ64::gameinput::RIGHT_THUMB, 0x0080),
    (nativ64::gameinput::LEFT_SHOULDER, 0x0100),
    (nativ64::gameinput::RIGHT_SHOULDER, 0x0200),
    (nativ64::gameinput::A, 0x1000),
    (nativ64::gameinput::B, 0x2000),
    (nativ64::gameinput::X, 0x4000),
    (nativ64::gameinput::Y, 0x8000),
];

fn xinput_pad(p: &nativ64::gameinput::ModPad) -> CorePad {
    let stick = |v: f32| (if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 } * 32767.0).round() as i16;
    let trigger = |v: f32| (if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 } * 255.0).round() as u8;
    let mut buttons = 0;
    for (gi, xi) in XINPUT_BUTTONS {
        if p.buttons & gi != 0 {
            buttons |= xi;
        }
    }
    CorePad {
        size: std::mem::size_of::<CorePad>() as u32,
        buttons,
        left_trigger: trigger(p.left_trigger),
        right_trigger: trigger(p.right_trigger),
        left_x: stick(p.left_x),
        left_y: stick(p.left_y),
        right_x: stick(p.right_x),
        right_y: stick(p.right_y),
    }
}

/// `p` without the buttons XInput's `mask` names, and its sticks and triggers centred with `sticks`.
fn without(p: &mut nativ64::gameinput::ModPad, mask: u32, sticks: bool) {
    for (gi, xi) in XINPUT_BUTTONS {
        if mask & xi != 0 {
            p.buttons &= !gi;
        }
    }
    if sticks {
        p.left_x = 0.0;
        p.left_y = 0.0;
        p.right_x = 0.0;
        p.right_y = 0.0;
        p.left_trigger = 0.0;
        p.right_trigger = 0.0;
    }
}

/// A state of the controller nativ64 read, before the game gets it (the pad reader's thread): the
/// scripts and the core's plugins see it as held, then the game gets it without what an open menu
/// keeps.
pub fn pad(p: &mut nativ64::gameinput::ModPad) {
    if !BOUND.load(Ordering::Acquire) {
        return;
    }
    if let Some(set) = LUAU.get().and_then(|l| l.set_test_pad) {
        let mut given = PAD_GIVEN.lock().unwrap_or_else(|e| e.into_inner());
        for (name, value) in pad_changes(given.as_ref(), p) {
            // SAFETY: a view of a static name; the plugin guards its pad state.
            unsafe { set(StrView { data: name.as_ptr().cast(), len: name.len() }, value) };
        }
        *given = Some(*p);
    }
    let Some(c) = CORE.get() else { return };
    if let Some(set) = c.set_pad {
        let x = xinput_pad(p);
        // SAFETY: a vise_core_pad_v1 for the call; the core copies it.
        unsafe { set(&x) };
    }
    if let Some(capture) = c.pad_capture {
        let mut sticks: c_int = 0;
        // SAFETY: an out int for the call.
        let mask = unsafe { capture(&mut sticks) };
        if mask != 0 || sticks != 0 {
            without(p, mask, sticks != 0);
        }
    }
}

/// The pointer in the output's pixels.
fn pointer() -> Option<(f32, f32)> {
    let p = POINTER.lock().unwrap_or_else(|e| e.into_inner());
    let (ww, wh) = p.window;
    let o = OUTPUT.load(Ordering::Relaxed);
    let (ow, oh) = ((o >> 32) as u32, o as u32);
    let [vx, vy, vw, vh] = p.viewport;
    if ww == 0 || wh == 0 || ow == 0 || oh == 0 || vw <= 0.0 || vh <= 0.0 {
        return None;
    }
    let fx = (p.at[0] / f64::from(ww) - vx) / vw;
    let fy = (p.at[1] / f64::from(wh) - vy) / vh;
    Some(((fx * f64::from(ow)) as f32, (fy * f64::from(oh)) as f32))
}

fn set_open(on: bool, ui: &Ui) {
    if OPEN.swap(on, Ordering::AcqRel) == on {
        return;
    }
    (ui.cursor)(on);
    if on {
        if let Some((x, y)) = pointer() {
            (ui.event)(UI_POINTER, 0, false, x, y);
        }
    } else {
        // Nothing stays held in the menu.
        for b in 0..3 {
            (ui.event)(UI_BUTTON, b, false, 0.0, 0.0);
        }
    }
}

/// A window event, before the title gets it. True: keep it from the title (the overlay is open).
pub fn input(e: &Input) -> bool {
    let Some(ui) = UI.get() else { return false };
    let bound = BOUND.load(Ordering::Acquire);
    match *e {
        Input::Window { width, height } => {
            POINTER.lock().unwrap_or_else(|e| e.into_inner()).window = (width, height);
            false
        }
        Input::Viewport { rect } => {
            POINTER.lock().unwrap_or_else(|e| e.into_inner()).viewport = rect;
            false
        }
        Input::Key { usage, down, repeat } => {
            if !bound {
                return false;
            }
            let vk = crate::pengvin::vk_of_usage(usage);
            if usage == INSERT {
                // VISE's menu, when loaded, takes Insert itself and the overlay follows it.
                if vk.is_some_and(|vk| core_key(vk, down, repeat)) {
                    MENU.store(true, Ordering::Release);
                    return true;
                }
                if down && !repeat && !MENU.load(Ordering::Acquire) {
                    set_open(!open(), ui);
                }
                return true;
            }
            if let (Some(vk), false) = (vk, repeat) {
                script_key(vk, down);
            }
            if MENU.load(Ordering::Acquire) {
                // The menu has the keyboard while it is open; closed, the plugins' keys as before.
                return vk.is_some_and(|vk| core_key(vk, down, repeat));
            }
            if open() {
                (ui.event)(UI_KEY, usage as i32, down, 0.0, 0.0);
                return true;
            }
            // The plugins' keys, as Windows sends them while the overlay is closed.
            vk.is_some_and(|vk| core_key(vk, down, repeat))
        }
        Input::Button { button, down } => {
            let (vk, index) = match button {
                1 => (0x01, 0),
                3 => (0x02, 1),
                2 => (0x04, 2),
                _ => return open(),
            };
            if bound {
                script_key(vk, down);
            }
            if open() {
                (ui.event)(UI_BUTTON, index, down, 0.0, 0.0);
                return true;
            }
            false
        }
        Input::Motion { at, .. } => {
            POINTER.lock().unwrap_or_else(|e| e.into_inner()).at = at;
            if !open() {
                return false;
            }
            if let Some((x, y)) = pointer() {
                (ui.event)(UI_POINTER, 0, false, x, y);
            }
            true
        }
        Input::Wheel { notches } => {
            if !open() {
                return false;
            }
            (ui.event)(UI_WHEEL, 0, false, 0.0, notches as f32);
            true
        }
        Input::Focus(on) => {
            (ui.event)(UI_FOCUS, 0, on, 0.0, 0.0);
            if !on && bound {
                SIDES.store(0, Ordering::Relaxed);
                // SAFETY: an empty view lifts every key.
                if let Some(l) = LUAU.get() {
                    unsafe { (l.set_test_key)(StrView { data: std::ptr::null(), len: 0 }, 0) };
                }
            }
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_core_gets_the_pad_in_xinput_terms() {
        use nativ64::gameinput::{ModPad, A, LEFT_SHOULDER, MENU, UP};
        let p = ModPad {
            buttons: A | UP | MENU | LEFT_SHOULDER,
            left_trigger: 1.0,
            right_trigger: 0.0,
            left_x: -1.0,
            left_y: 1.0,
            right_x: 0.5,
            right_y: f32::NAN,
        };
        let x = xinput_pad(&p);
        assert_eq!(x.size as usize, std::mem::size_of::<CorePad>());
        assert_eq!(x.buttons, 0x1000 | 0x0001 | 0x0010 | 0x0100);
        assert_eq!((x.left_trigger, x.right_trigger), (255, 0));
        assert_eq!((x.left_x, x.left_y, x.right_x, x.right_y), (-32767, 32767, 16384, 0));
    }

    #[test]
    fn an_open_menu_keeps_its_buttons_from_the_game() {
        use nativ64::gameinput::{ModPad, A, B, RIGHT_SHOULDER, UP};
        let mut p = ModPad { buttons: A | B | UP | RIGHT_SHOULDER, left_x: 0.7, ..Default::default() };
        // The menu's mask: the d-pad, A, B and X.
        without(&mut p, 0x000F | 0x1000 | 0x2000 | 0x4000, false);
        assert_eq!(p.buttons, RIGHT_SHOULDER);
        assert_eq!(p.left_x, 0.7);
        without(&mut p, 0, true);
        assert_eq!((p.buttons, p.left_x), (RIGHT_SHOULDER, 0.0));
    }

    #[test]
    fn key_names_are_the_ones_vise_knows() {
        assert_eq!(key_name(b'W').as_deref(), Some("W"));
        assert_eq!(key_name(b'7').as_deref(), Some("7"));
        assert_eq!(key_name(0x70).as_deref(), Some("F1"));
        assert_eq!(key_name(0x87).as_deref(), Some("F24"));
        assert_eq!(key_name(0x65).as_deref(), Some("NUMPAD5"));
        assert_eq!(key_name(0x2d).as_deref(), Some("INSERT"));
        assert_eq!(key_name(0xa0).as_deref(), Some("LSHIFT"));
        assert_eq!(key_name(0xbd).as_deref(), Some("-"));
        assert_eq!(key_name(0xff), None);
    }

    #[test]
    fn plugins_get_plain_modifiers_and_flags() {
        assert_eq!(plugin_vk(0xa1), 0x10);
        assert_eq!(plugin_vk(0xa2), 0x11);
        assert_eq!(plugin_vk(0xa5), 0x12);
        assert_eq!(plugin_vk(b'Q'), b'Q');
        SIDES.store(0b100, Ordering::Release); // left Ctrl
        assert_eq!(plugin_mods(true), 2 | 8);
        SIDES.store(0b1_0001, Ordering::Release); // left Shift and left Alt
        assert_eq!(plugin_mods(false), 1 | 4);
        SIDES.store(0, Ordering::Release);
        assert_eq!(plugin_mods(false), 0);
    }

    #[test]
    fn the_pad_goes_whole_then_only_its_changes() {
        use nativ64::gameinput::{ModPad, A, UP};
        let rest = ModPad::default();
        let first = pad_changes(None, &rest);
        assert_eq!(first.len(), 14 + 6, "every button and axis once");
        assert!(first.iter().all(|&(_, v)| v == 0.0));
        let pressed = ModPad { buttons: A | UP, left_x: 0.5, right_trigger: 2.0, ..rest };
        let mut ch = pad_changes(Some(&rest), &pressed);
        ch.sort_by(|a, b| a.0.cmp(b.0));
        assert_eq!(ch, vec![("A", 1.0), ("DPAD_UP", 1.0), ("LX", 0.5), ("RT", 1.0)]);
        assert!(pad_changes(Some(&pressed), &pressed).is_empty());
        let back = pad_changes(Some(&pressed), &ModPad { left_y: f32::NAN, ..rest });
        assert!(back.contains(&("A", 0.0)) && back.contains(&("LX", 0.0)) && !back.iter().any(|&(n, _)| n == "LY"));
    }
}
