//! `GameInput.dll`: the console input API (`IGameInput`, v0), with one virtual gamepad.
//!
//! The DLL's single export is ordinal 1, `GameInputCreate(IGameInput **)`. The object has the 22
//! vtable slots of the v0 interface in published order (`IUnknown`, then GetCurrentTimestamp,
//! GetCurrentReading, GetNextReading, GetPreviousReading, GetTemporalReading,
//! RegisterReadingCallback, RegisterDeviceCallback, RegisterGuideButtonCallback,
//! RegisterKeyboardLayoutCallback, StopCallback, UnregisterCallback, CreateDispatcher,
//! CreateAggregateDevice, FindDeviceFromId, FindDeviceFromObject, FindDeviceFromPlatformHandle,
//! FindDeviceFromPlatformString, EnableOemDeviceSupport, SetFocusPolicy). The slot order, IID,
//! device and reading interfaces, and button bits come from the public GDK header as read through
//! another loader's table; no code is shared.
//!
//! The one device is a gamepad, always connected (status `0x3`: connected, input enabled), so a
//! title that registers a device callback with an enumeration is told about it once: inline for a
//! blocking enumeration, on a thread of ours for an asynchronous one. Its readings (an
//! `IGameInputReading` of kind gamepad, with `GetGamepadState`) include buttons, sticks and
//! triggers from the host controller. Buttons are combined with:
//! - `NATIV64_INPUT_SCRIPT`, comma-separated `<mask hex>@<seconds>[+<duration>]` presses, the
//!   seconds counted from the first reading query, the duration 0.3 s by default
//!   (`4@25,20@30+1`: A at 25 s for 0.3 s, X at 30 s for one second). Bits: Menu 0x1, View 0x2,
//!   A 0x4, B 0x8, X 0x10, Y 0x20, dpad up/down/left/right 0x40/0x80/0x100/0x200. Bad entries are
//!   logged and skipped.
//! - `NATIV64_INPUT_SOCKET`, an optional local Unix stream supplied by a test driver. Each byte
//!   sets (0x80 + bit index) or releases (bit index) one button. A byte 0x40..0x43 followed by a
//!   signed byte holds a stick axis (left x, left y, right x, right y; -127..127 is -1..1, y up
//!   positive) until the next value for that axis. Disconnect releases all buttons and centres the
//!   sticks.
//! - [`set_keyboard_buttons`], for a window backend that turns key events into buttons (the
//!   Wayland one does; its key map is in `docs/library.md`). Shoulders are 0x400 / 0x800,
//!   stick clicks 0x1000 / 0x2000.
//!
//! Sticks and triggers come from the controller plus the keyboard/mouse fallback of the window backend:
//! [`set_keyboard_axes`] (left stick and triggers from keys and mouse buttons) and
//! [`add_mouse_motion`] (right stick, while the backend has the pointer captured). The two are
//! added per axis and clamped to the axis range, so a silent controller leaves the keyboard/mouse values
//! as they are. Mouse motion becomes a speed estimate that decays with a 60 ms time constant, on
//! the clock, not per poll: full deflection at 1000 device units per second times
//! `NATIV64_MOUSE_SENSITIVITY` (default 1), y inverted (mouse up is stick up;
//! `NATIV64_MOUSE_INVERT_Y=1` turns it around).
//! `NATIV64_MOUSE_DEADZONE=<0..0.9>` (unset: 0, none) lifts the mouse stick over a stick
//! deadzone of that radius, as the larp fork does for its title (0.24 there): a deflection
//! `len` becomes `lift + (1 - lift) * min(len, 1)` in the same direction, so slow mouse motion
//! still turns the camera; the stick then returns to 0 once no motion came for 40 ms.
//! `NATIV64_CONTROLS=pc` and `NATIV64_CONTROLS_INI` ([`bindings`]) choose the backend's key
//! map; with the PC map the mouse wheel ([`add_wheel`]) taps the d-pad.
//! A title's patches may turn on Darner's mouse and keyboard ([`mnk`]): then the keys and mouse
//! buttons held ([`set_keys_held`]) make the keyboard's share of each reading by [`mnk`]'s
//! rules instead of the key map and axes above, and mouse motion goes to the title's camera.
//! `NATIV64_PAD=auto` tries SDL3, then SDL2 if SDL3 is unavailable. SDL maps supported
//! 8BitDo, Steam, Switch, Xbox and PlayStation controllers to Xbox buttons. SDL reads
//! `SDL_GAMECONTROLLERCONFIG`, `SDL_GAMECONTROLLERCONFIG_FILE` and `gamecontrollerdb.txt` in the
//! launcher config directory. DualSense input uses the kernel so [`playstation`] can write hidraw.
//! Without a matching SDL pad, auto scans joydev and evdev.
//! `sdl` uses only SDL. `js` reads js0 with the original map. `off` and `0` ignore controllers.
//! `NATIV64_PAD_INDEX` selects a zero-based pad index; `NATIV64_PAD_NAME` matches part of its name.
//! Run `nativ64-run --list-pads` to see which controller matches. If a Steam Controller only
//! moves the pointer, start the launcher from Steam as a non-Steam game with a gamepad layout,
//! or set Steam's Desktop Layout to a gamepad layout.
//!
//! While the host has the keyboard and mouse ([`set_keyboard_taken`]: a renderer's own menu is
//! open), they press and move nothing, and mouse motion is dropped; the controller, the script and the socket
//! still count. A button held then stays released until let go.
//!
//! While the host holds the title's input ([`set_input_held`]: a renderer makes the title's
//! pipelines and keeps it at its menu meanwhile), every reading is a pad at rest: no button,
//! sticks and triggers at 0, whatever the controller, the script, the socket, the keyboard and the mouse
//! do; mouse motion and wheel notches are dropped. The pad stays connected. Sources are still
//! read, so nothing piles up for later, and once let go a reading is as without the hold (a
//! button held across the end counts as pressed then, as in larp).
//!
//! While a Lua script grabs the input ([`grab`]), every reading is a pad at rest in the same
//! way, and the script reads the host pad, the keys and the mouse.
//!
//! Readings are stamped at the poll that observes a combined state change. Short unmasked
//! pad presses between polls coalesce into one tap per button; Next can traverse both its
//! press and release at the same timestamp. The last 4096 readings are retained. Reading callbacks are stored and never fire; other
//! lookups of a device report `GAMEINPUT_E_DEVICE_NOT_FOUND`. Device methods and reading kinds
//! other than the gamepad are logged once and answer 0 / `E_NOTIMPL`. `GetCurrentTimestamp` is
//! microseconds on `CLOCK_MONOTONIC`.
//!
//! `SetRumbleState` drives the host pad's motors with `NATIV64_RUMBLE=1` (off unless set; SDL rumble or
//! kernel force feedback on the selected input device), and a DualSense's triggers when a title's
//! patches turned them on ([`playstation`], which also has `NATIV64_DS_LIGHTBAR`). Without them
//! it does nothing, as before.

pub mod bindings;
pub mod grab;
mod host;
#[cfg(test)]
pub(crate) use host::stop_requested;
pub(crate) use host::stop_before_exit;
pub use host::{init_host_pad, list_pads};
mod joydev;
mod linux;
mod sdl;
pub mod mnk;
pub mod menumouse;
pub mod haptics;
pub mod pad;
mod pad_audio;
pub mod pad_effects;
mod padmenu;
pub use padmenu::set_pad_menu;
mod pad_speaker;
pub mod playstation;
mod rumble;
mod touchpad;
mod vehicle_notch;

use crate::com::{add_ref, ComObject, Guid, IUnknownVtbl, E_INVALIDARG, E_NOTIMPL, HRESULT, S_OK};
use crate::xgameruntime::{table, Table};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

pub const GAMEINPUT_E_DEVICE_DISCONNECTED: HRESULT = 0x838A_0001u32 as i32;
pub const GAMEINPUT_E_DEVICE_NOT_FOUND: HRESULT = 0x838A_0002u32 as i32;
pub const GAMEINPUT_E_READING_NOT_FOUND: HRESULT = 0x838A_0003u32 as i32;
pub const GAMEINPUT_E_REFERENCE_READING_TOO_OLD: HRESULT = 0x838A_0004u32 as i32;

/// `{11BE2A7E-4254-445A-9C09-FFC40F006918}`
pub const IID_IGAMEINPUT: Guid = Guid::new(
    0x11be2a7e,
    0x4254,
    0x445a,
    [0x9c, 0x09, 0xff, 0xc4, 0x0f, 0x00, 0x69, 0x18],
);
static IIDS: [Guid; 1] = [IID_IGAMEINPUT];

/// Which registration function stored a callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Reading,
    Device,
    GuideButton,
    KeyboardLayout,
}

/// A stored callback registration (only device callbacks ever fire).
#[derive(Clone, Copy, Debug)]
pub struct Registration {
    pub token: u64,
    pub kind: Kind,
    pub context: usize,
    pub callback: usize,
}

/// Input kind of a gamepad, and the status of a connected device with input enabled.
pub const KIND_GAMEPAD: u32 = 0x4_0000;
pub const STATUS_CONNECTED: u32 = 0x3;
/// `GameInputAsyncEnumeration`; 2 is the blocking one.
const ASYNC_ENUMERATION: u32 = 1;

/// Gamepad button bits.
pub const MENU: u32 = 0x1;
pub const VIEW: u32 = 0x2;
pub const A: u32 = 0x4;
pub const B: u32 = 0x8;
pub const X: u32 = 0x10;
pub const Y: u32 = 0x20;
pub const UP: u32 = 0x40;
pub const DOWN: u32 = 0x80;
pub const LEFT: u32 = 0x100;
pub const RIGHT: u32 = 0x200;
pub const LEFT_SHOULDER: u32 = 0x400;
pub const RIGHT_SHOULDER: u32 = 0x800;
pub const LEFT_THUMB: u32 = 0x1000;
pub const RIGHT_THUMB: u32 = 0x2000;

/// Buttons held down on the host keyboard, set by the window backend.
static KEYBOARD_BUTTONS: AtomicU32 = AtomicU32::new(0);

/// Sets the gamepad buttons held on the host keyboard (a window backend calls this on key events).
pub fn set_keyboard_buttons(mask: u32) {
    KEYBOARD_BUTTONS.store(mask, Ordering::Relaxed);
}

/// Whether something of the host's has the keyboard and mouse now, set by [`set_keyboard_taken`].
static TAKEN: OnceLock<fn() -> bool> = OnceLock::new();

/// Lets the host take the keyboard and mouse from the title (an overlay menu of its own, which
/// the arrow keys, Enter and Escape drive): while `taken` answers true they press nothing on the
/// gamepad and move no stick, and a button they held then stays released until let go (the
/// Escape that closes such a menu does not reach the title). The host pad (js0), the script and
/// the socket are not affected. Asked at every reading. False (and the first one stays) if one is
/// set already.
pub fn set_keyboard_taken(taken: fn() -> bool) -> bool {
    TAKEN.set(taken).is_ok()
}

fn keyboard_taken() -> bool {
    TAKEN.get().is_some_and(|f| f())
}

/// Whether the host holds the title's input now, set by [`set_input_held`].
static INPUT_HELD: OnceLock<fn() -> bool> = OnceLock::new();

/// Lets the host hold all of the title's input (a renderer that keeps the title at its menu
/// while it makes the title's pipelines): while `held` answers true every reading is a pad at
/// rest, and mouse motion and wheel notches are dropped. Asked at every reading. Nothing set:
/// readings as before. False (and the first one stays) if one is set already.
pub fn set_input_held(held: fn() -> bool) -> bool {
    INPUT_HELD.set(held).is_ok()
}

/// Whether the title reads a pad at rest now: a hold of the host ([`set_input_held`]) or a
/// script's grab ([`grab`]).
pub fn title_input_held() -> bool {
    input_held()
}

fn input_held() -> bool {
    INPUT_HELD.get().is_some_and(|f| f()) || grab::grabbed()
}

/// The keyboard buttons a reading carries: `held`, less those held at some reading while the
/// keyboard was taken and not let go since. `swallowed` is kept from reading to reading.
fn keyboard_seen(swallowed: &mut u32, held: u32, taken: bool) -> u32 {
    if taken {
        *swallowed |= held;
    } else {
        *swallowed &= held;
    }
    held & !*swallowed
}

/// Analog values a window backend derives from keys and mouse buttons: the sticks (x right,
/// y up, inside the unit circle; the right one from keys, added to the mouse's) and both
/// triggers (0..1).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KeyAxes {
    pub left_x: f32,
    pub left_y: f32,
    pub right_x: f32,
    pub right_y: f32,
    pub left_trigger: f32,
    pub right_trigger: f32,
}

/// Sets the stick and trigger values held on the host keyboard and mouse buttons (a window
/// backend calls this with [`set_keyboard_buttons`]). The first reading that carries a non-zero
/// keyboard or mouse value is logged once.
pub fn set_keyboard_axes(axes: KeyAxes) {
    KBM.lock().unwrap_or_else(|e| e.into_inner()).keys = axes;
}

/// The keys (evdev codes) and the mouse buttons (while captured) held: for [`mnk`], which
/// reads them at every reading. Kept only while it is on. A script's grab ([`grab`]) gets them
/// too.
pub fn set_keys_held(keys: &[u32], mouse: &[u32]) {
    grab::keys(keys, mouse);
    if mnk::enabled() {
        let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
        held.0 = keys.to_vec();
        held.1 = mouse.to_vec();
    }
}

static HELD: Mutex<(Vec<u32>, Vec<u32>)> = Mutex::new((Vec::new(), Vec::new()));

/// Adds relative mouse motion (device units, x right, y down) to the right stick; only while the
/// backend holds the pointer captured. `MouseStick` has the conversion. With [`mnk`] on, the
/// motion is the camera's instead.
pub fn add_mouse_motion(dx: f64, dy: f64) {
    grab::motion(dx, dy);
    mouse_event(|kbm| {
        if mnk::enabled() {
            kbm.motion.add_motion(dx, dy);
        } else {
            kbm.mouse.add(dx, dy, now_micros());
        }
    });
}

/// Mouse wheel notches while captured: positive away from the player (up), negative toward.
/// Each is a short tap of the d-pad, left for away and right for toward (the larp fork's
/// weapon and radio cycling), in order, one after the other; `NATIV64_WHEEL_INVERT=1` or the
/// bindings file's `wheel_invert` turns them around. Dropped while the host has the mouse or
/// holds the input.
pub fn add_wheel(steps: i32) {
    grab::wheel(steps);
    if steps != 0 {
        mouse_event(|kbm| {
            let steps = if kbm.look.wheel_invert { -steps } else { steps };
            kbm.wheel.add(steps, now_micros());
        });
    }
}

fn mouse_gated() -> bool {
    keyboard_taken() || input_held()
}

fn mouse_event(enqueue: impl FnOnce(&mut Kbm)) {
    let arrival = Instant::now();
    let gated_at_arrival = mouse_gated();
    let mut kbm = KBM.lock().unwrap_or_else(|e| e.into_inner());
    if mouse_gated() {
        kbm.discard_mouse();
    } else if !gated_at_arrival {
        kbm.enqueue(arrival, enqueue);
    }
}

/// Called by the host at the start of an input hold, even if the title never polls it.
pub fn discard_mouse_input() {
    KBM.lock().unwrap_or_else(|e| e.into_inner()).discard_mouse();
}

/// Drop direct mouse work on host-menu entry even if the title never polls it.
pub fn host_menu_opened() {
    KBM.lock().unwrap_or_else(|e| e.into_inner()).host_menu_opened(mnk::enabled());
}

/// The window backend captured (`true`) or released the mouse; `why` names the cause in the
/// log. A release zeroes the mouse's right stick at once.
pub fn set_mouse_captured(captured: bool, why: &str) {
    let mut kbm = KBM.lock().unwrap_or_else(|e| e.into_inner());
    kbm.discard_mouse();
    kbm.motion.captured = captured;
    if captured {
        eprintln!("nativ64: gamepad mouse look on ({why})");
    } else {
        eprintln!("nativ64: gamepad mouse look off ({why})");
    }
}

/// What a window backend left in gameinput for the host keyboard and mouse: the buttons held, the
/// keys' sticks and triggers, the mouse capture, the mouse stick's speed (device units per second,
/// before decay) and the wheel notches not tapped yet. Read-only, for tests and diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KeyboardMouse {
    pub buttons: u32,
    pub axes: KeyAxes,
    pub mouse_captured: bool,
    pub mouse_speed: (f64, f64),
    pub wheel_pending: i32,
}

/// The host keyboard and mouse state now ([`KeyboardMouse`]).
pub fn keyboard_mouse() -> KeyboardMouse {
    let kbm = KBM.lock().unwrap_or_else(|e| e.into_inner());
    KeyboardMouse {
        buttons: KEYBOARD_BUTTONS.load(Ordering::Relaxed),
        axes: kbm.keys,
        mouse_captured: kbm.motion.captured,
        mouse_speed: (kbm.mouse.vx, kbm.mouse.vy),
        wheel_pending: kbm.wheel.pending,
    }
}

/// Seconds over which a mouse movement's share of the right stick decays (time constant).
const MOUSE_DECAY: f64 = 0.06;
/// Mouse speed in device units per second that gives full deflection at sensitivity 1.
const MOUSE_FULL_SPEED: f64 = 1000.0;
/// Below this deflection the mouse stick reads exactly 0 (so readings settle).
const MOUSE_SNAP: f64 = 0.005;
/// With a deadzone lift: no motion for this long (microseconds) and the stick is 0 (larp's
/// 40 ms stop), or the lifted tail of the decay would keep turning the camera.
const MOUSE_STOP: u64 = 40_000;

/// How mouse motion becomes the right stick.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Look {
    /// `NATIV64_MOUSE_SENSITIVITY` (or the bindings file's `sensitivity`).
    sensitivity: f64,
    /// Mouse up is stick down (`NATIV64_MOUSE_INVERT_Y=1`, the file's `invert_y`).
    invert_y: bool,
    /// The radius the stick is lifted over (`NATIV64_MOUSE_DEADZONE`), 0 for none.
    lift: f64,
    /// Wheel notches turned around (`NATIV64_WHEEL_INVERT=1`, the file's `wheel_invert`).
    wheel_invert: bool,
}

impl Look {
    const PLAIN: Look = Look { sensitivity: 1.0, invert_y: false, lift: 0.0, wheel_invert: false };

    /// From the switches (`var`) and the PC map's file, the switches winning.
    fn from(var: &dyn Fn(&str) -> Option<String>, pc: Option<&bindings::PcControls>) -> (Look, Vec<String>) {
        let mut notes = Vec::new();
        let sensitivity = match var("NATIV64_MOUSE_SENSITIVITY") {
            Some(text) => match text.trim().parse::<f64>() {
                Ok(v) if v > 0.0 && v.is_finite() => v,
                _ => {
                    notes.push(format!("NATIV64_MOUSE_SENSITIVITY={text:?} is not a positive number: 1 used"));
                    1.0
                }
            },
            None => pc.and_then(|p| p.sensitivity).unwrap_or(1.0),
        };
        let flag = |name: &str, file: Option<bool>| var(name).map_or(file.unwrap_or(false), |v| v.trim() == "1");
        let lift = match var("NATIV64_MOUSE_DEADZONE") {
            None => 0.0,
            Some(text) => match text.trim().parse::<f64>() {
                Ok(v) if (0.0..=0.9).contains(&v) => v,
                _ => {
                    notes.push(format!("NATIV64_MOUSE_DEADZONE={text:?} is not a number from 0 to 0.9: no lift"));
                    0.0
                }
            },
        };
        let look = Look {
            sensitivity,
            invert_y: flag("NATIV64_MOUSE_INVERT_Y", pc.and_then(|p| p.invert_y)),
            lift,
            wheel_invert: flag("NATIV64_WHEEL_INVERT", pc.and_then(|p| p.wheel_invert)),
        };
        if look.lift > 0.0 {
            notes.push(format!("mouse stick lifted over a deadzone of {lift} (NATIV64_MOUSE_DEADZONE)"));
        }
        (look, notes)
    }
}

/// The process's [`Look`], read once.
fn look() -> &'static Look {
    static LOOK: LazyLock<Look> = LazyLock::new(|| {
        let (look, notes) = Look::from(&|n| std::env::var(n).ok(), bindings::pc());
        for n in notes {
            eprintln!("nativ64: {n}");
        }
        look
    });
    &LOOK
}

/// The d-pad taps of the mouse wheel: notches waiting, and the tap under way.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct WheelTaps {
    /// Notches not tapped yet (positive: left), at most [`WHEEL_QUEUE`] either way.
    pending: i32,
    /// The bit pressed and until when, then released until `free` (microseconds).
    bit: u32,
    until: u64,
    free: u64,
}

/// A tap is held this long, then released this long before the next (microseconds): two
/// readings at 30 frames a second either way, so the title sees every one.
const WHEEL_PRESS: u64 = 70_000;
const WHEEL_GAP: u64 = 70_000;
const WHEEL_QUEUE: i32 = 4;

impl WheelTaps {
    fn add(&mut self, steps: i32, t: u64) {
        // a turn the other way drops what was waiting
        if self.pending != 0 && self.pending.signum() != steps.signum() {
            self.pending = 0;
        }
        self.pending = (self.pending + steps).clamp(-WHEEL_QUEUE, WHEEL_QUEUE);
        self.at(t);
    }

    /// The d-pad bit held at `t` (starting the next tap when one is due).
    fn at(&mut self, t: u64) -> u32 {
        if self.bit != 0 && t >= self.until {
            self.bit = 0;
        }
        if self.bit == 0 && self.pending != 0 && t >= self.free {
            self.bit = if self.pending > 0 { LEFT } else { RIGHT };
            self.pending -= self.pending.signum();
            self.until = t + WHEEL_PRESS;
            self.free = self.until + WHEEL_GAP;
        }
        self.bit
    }
}

/// The mouse's right stick: an exponentially weighted speed estimate. Each movement adds
/// `d / MOUSE_DECAY` to the speed, which then decays as `exp(-t / MOUSE_DECAY)`, so the stick
/// held over time integrates to `sensitivity * d / MOUSE_FULL_SPEED` whatever the poll rate.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct MouseStick {
    /// Speed in device units per second at `at` (microseconds, `CLOCK_MONOTONIC`).
    vx: f64,
    vy: f64,
    at: u64,
    /// When motion last came (for the stop of a lifted stick).
    moved: u64,
}

impl MouseStick {
    fn decayed(&self, t: u64) -> (f64, f64) {
        let dt = t.saturating_sub(self.at) as f64 / 1e6;
        let k = (-dt / MOUSE_DECAY).exp();
        (self.vx * k, self.vy * k)
    }

    fn add(&mut self, dx: f64, dy: f64, t: u64) {
        let t = t.max(self.at);
        let (vx, vy) = self.decayed(t);
        *self = MouseStick {
            vx: vx + dx / MOUSE_DECAY,
            vy: vy + dy / MOUSE_DECAY,
            at: t,
            moved: if dx != 0.0 || dy != 0.0 { t } else { self.moved },
        };
    }

    /// The right stick at `t` (x right, y up), inside the unit circle.
    fn stick(&self, t: u64, look: &Look) -> (f32, f32) {
        let (vx, vy) = self.decayed(t);
        let scale = look.sensitivity / MOUSE_FULL_SPEED;
        let up = if look.invert_y { 1.0 } else { -1.0 };
        let (x, y) = (vx * scale, up * vy * scale);
        let len = x.hypot(y);
        if len < MOUSE_SNAP || !len.is_finite() {
            return (0.0, 0.0);
        }
        if look.lift > 0.0 {
            if t.saturating_sub(self.moved) >= MOUSE_STOP {
                return (0.0, 0.0);
            }
            // larp's radial lift (Darner's curve): the direction kept, the length raised
            let k = (look.lift + (1.0 - look.lift) * len.min(1.0)) / len;
            return ((x * k) as f32, (y * k) as f32);
        }
        let k = if len > 1.0 { 1.0 / len } else { 1.0 };
        ((x * k) as f32, (y * k) as f32)
    }
}

/// Keyboard and mouse analog input: the backend's key axes, the mouse stick and wheel.
#[derive(Debug)]
struct Kbm {
    ui: menumouse::Ui,
    motion: mnk::Motion,
    discarded_at: Option<Instant>,
    keys: KeyAxes,
    mouse: MouseStick,
    wheel: WheelTaps,
    look: Look,
    logged: bool,
}

impl Kbm {
    fn new(look: Look) -> Kbm {
        Kbm {
            ui: Default::default(),
            motion: Default::default(),
            discarded_at: None,
            keys: KeyAxes::default(),
            mouse: MouseStick::default(),
            wheel: WheelTaps::default(),
            look,
            logged: false,
        }
    }

    fn host_menu_opened(&mut self, mnk: bool) {
        if mnk { self.discard_mouse(); }
    }

    fn discard_mouse(&mut self) {
        self.discarded_at = Some(Instant::now());
        self.ui.invalidate();
        self.motion.reset();
        self.mouse = MouseStick::default();
        self.wheel = WheelTaps::default();
    }

    fn enqueue(&mut self, arrival: Instant, add: impl FnOnce(&mut Self)) {
        // If a gate closed while the event was waiting for this lock, it belongs
        // to the old capture/hold interval, even if the gate is open again.
        if self.motion.captured && self.ui.current(now_micros()) == menumouse::Mode::Unknown && self.discarded_at.is_none_or(|cut| arrival > cut) {
            add(self);
        }
    }

    /// The analog values (and wheel taps) at `t` (microseconds), logging their first use.
    fn sample(&mut self, t: u64) -> PadState {
        let (mouse_x, mouse_y) = self.mouse.stick(t, &self.look);
        let k = self.keys;
        let add = |a: f32, b: f32| (a + b).clamp(-1.0, 1.0);
        let pad = PadState {
            buttons: self.wheel.at(t),
            left_trigger: k.left_trigger,
            right_trigger: k.right_trigger,
            left_x: k.left_x,
            left_y: k.left_y,
            right_x: add(mouse_x, k.right_x),
            right_y: add(mouse_y, k.right_y),
        };
        if !self.logged && pad != PadState::default() {
            self.logged = true;
            eprintln!(
                "nativ64: gamepad keyboard/mouse axes in use (left {:.2},{:.2} right {:.2},{:.2} triggers {:.2},{:.2})",
                pad.left_x, pad.left_y, pad.right_x, pad.right_y, pad.left_trigger, pad.right_trigger
            );
        }
        pad
    }
}

/// Adds the keyboard/mouse values to a js0 reading, each axis clamped to its range: a silent
/// js0 (all zero) leaves them as they are, and a moving js0 stick moves on top of them.
fn combine(mut pad: PadState, kbm: &PadState) -> PadState {
    let add = |a: f32, b: f32, lo: f32| (a + b).clamp(lo, 1.0);
    pad.buttons |= kbm.buttons;
    pad.left_x = add(pad.left_x, kbm.left_x, -1.0);
    pad.left_y = add(pad.left_y, kbm.left_y, -1.0);
    pad.right_x = add(pad.right_x, kbm.right_x, -1.0);
    pad.right_y = add(pad.right_y, kbm.right_y, -1.0);
    pad.left_trigger = add(pad.left_trigger, kbm.left_trigger, 0.0);
    pad.right_trigger = add(pad.right_trigger, kbm.right_trigger, 0.0);
    pad
}

/// The keyboard/mouse state the window backend writes and `GameInputCreate` objects read.
static KBM: LazyLock<Arc<Mutex<Kbm>>> =
    LazyLock::new(|| Arc::new(Mutex::new(Kbm::new(*look()))));

/// Scripted stick pushes for measurements (`NATIV64_INPUT_STICKS`): comma-separated
/// `<L|R><x>:<y>@<seconds>[+<duration>]`, x and y in -1..1 (y up/forward positive), the seconds
/// counted as `NATIV64_INPUT_SCRIPT`'s, the duration 1 s by default (`L0:1@50+20,R0.4:0@52+3`:
/// left stick forward from 50 s for 20 s, right stick to the right from 52 s for 3 s). Bad
/// entries are skipped. Each is (right stick, x, y, start, duration).
static STICK_SCRIPT: LazyLock<Vec<(bool, f32, f32, f64, f64)>> = LazyLock::new(|| {
    let Ok(text) = std::env::var("NATIV64_INPUT_STICKS") else { return Vec::new() };
    let entry = |e: &str| -> Option<(bool, f32, f32, f64, f64)> {
        let right = match e.as_bytes().first()? {
            b'L' | b'l' => false,
            b'R' | b'r' => true,
            _ => return None,
        };
        let (xy, when) = e[1..].split_once('@')?;
        let (x, y) = xy.split_once(':')?;
        let (start, hold) = match when.split_once('+') {
            Some((start, hold)) => (start.parse::<f64>().ok()?, hold.parse::<f64>().ok()?),
            None => (when.parse::<f64>().ok()?, 1.0),
        };
        let (x, y) = (x.parse::<f32>().ok()?, y.parse::<f32>().ok()?);
        (x.is_finite() && y.is_finite() && start >= 0.0 && hold > 0.0).then_some((right, x, y, start, hold))
    };
    text.split(',')
        .map(str::trim)
        .filter(|e| !e.is_empty())
        .filter_map(|e| {
            let parsed = entry(e);
            if parsed.is_none() {
                eprintln!("nativ64: NATIV64_INPUT_STICKS: bad entry {e:?} skipped");
            }
            parsed
        })
        .collect()
});

/// Adds [`STICK_SCRIPT`]'s pushes at `seconds` to `pad`'s sticks, clamped to the axis range.
fn scripted_sticks(pad: &mut PadState, seconds: f64) {
    for &(right, x, y, start, hold) in STICK_SCRIPT.iter() {
        if seconds < start || seconds >= start + hold {
            continue;
        }
        let (px, py) = if right { (&mut pad.right_x, &mut pad.right_y) } else { (&mut pad.left_x, &mut pad.left_y) };
        *px = (*px + x).clamp(-1.0, 1.0);
        *py = (*py + y).clamp(-1.0, 1.0);
    }
}

/// Scripted presses: (button mask, start seconds, duration seconds).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Script(Vec<(u32, f64, f64)>);

impl Script {
    /// Parses `<mask hex>@<seconds>[+<duration>]` entries separated by commas; bad entries are
    /// logged and skipped.
    pub fn parse(text: &str) -> Script {
        let mut presses = Vec::new();
        for entry in text.split(',').map(str::trim).filter(|e| !e.is_empty()) {
            match Script::entry(entry) {
                Some(press) => presses.push(press),
                None => eprintln!("nativ64: NATIV64_INPUT_SCRIPT: bad entry {entry:?} skipped"),
            }
        }
        Script(presses)
    }

    fn entry(entry: &str) -> Option<(u32, f64, f64)> {
        let (mask, when) = entry.split_once('@')?;
        let mask = mask.trim_start_matches("0x");
        let (start, hold) = match when.split_once('+') {
            Some((start, hold)) => (start, hold.parse::<f64>().ok()?),
            None => (when, 0.3),
        };
        let (mask, start) = (
            u32::from_str_radix(mask, 16).ok()?,
            start.parse::<f64>().ok()?,
        );
        (start >= 0.0 && hold > 0.0 && start.is_finite() && hold.is_finite())
            .then_some((mask, start, hold))
    }

    /// The buttons held `seconds` after the first reading query.
    pub fn buttons_at(&self, seconds: f64) -> u32 {
        self.0
            .iter()
            .filter(|(_, start, hold)| seconds >= *start && seconds < start + hold)
            .fold(0, |all, (mask, _, _)| all | mask)
    }
}

/// An immutable, poll-stamped change in the public gamepad state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Entry {
    pub sequence: u64,
    pub timestamp: u64,
    pad: PadState,
}

/// Whether the host's pad is read: not when `NATIV64_PAD` is `off` or `0`. For a pad that
/// reports a stick pushed while nobody touches it; the keyboard and mouse are not affected.
fn host_pad_wanted(value: Option<&str>) -> bool {
    host::Mode::parse(value) != host::Mode::Off
}

/// Readings kept for next / previous / temporal lookups.
const HISTORY: usize = 4096;

/// Time since `CLOCK_MONOTONIC` zero in microseconds.
fn now_micros() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: a valid out pointer.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as u64 * 1_000_000 + ts.tv_nsec as u64 / 1000
}

struct Driver {
    stream: std::os::unix::net::UnixStream,
    held: u32,
    /// Left x, left y, right x, right y, each -1..1.
    axes: [f32; 4],
    /// A stick command byte whose value has not arrived yet.
    pending: Option<u8>,
}

/// The first byte of a driver's stick command: 0x40 + axis (left x, left y, right x, right y).
const DRIVER_STICK: u8 = 0x40;

impl Driver {
    fn read(&mut self) -> u32 {
        use std::io::{ErrorKind, Read};
        let mut bytes = [0; 32];
        match self.stream.read(&mut bytes) {
            Ok(0) => self.release(),
            Ok(n) => {
                for &b in &bytes[..n] {
                    if let Some(axis) = self.pending.take() {
                        self.axes[axis as usize] = (b as i8).max(-127) as f32 / 127.0;
                    } else if (DRIVER_STICK..DRIVER_STICK + 4).contains(&b) {
                        self.pending = Some(b - DRIVER_STICK);
                    } else if b & 0x7f < 32 {
                        let bit = 1u32 << (b & 31);
                        if b & 128 != 0 {
                            self.held |= bit;
                        } else {
                            self.held &= !bit;
                        }
                    }
                }
            }
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => (),
            Err(_) => self.release(),
        }
        self.held
    }

    fn release(&mut self) {
        self.held = 0;
        self.axes = [0.0; 4];
        self.pending = None;
    }

    /// Adds the held stick values to `pad`, clamped to the axis range.
    fn add_sticks(&self, pad: &mut PadState) {
        for (axis, value) in [&mut pad.left_x, &mut pad.left_y, &mut pad.right_x, &mut pad.right_y]
            .into_iter()
            .zip(self.axes)
        {
            *axis = (*axis + value).clamp(-1.0, 1.0);
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq)]
struct Overlay {
    pad: PadState,
    held: bool,
}
impl Overlay {
    fn apply(self, physical: PadState) -> PadState {
        if self.held {
            PadState::default()
        } else {
            combine(physical, &self.pad)
        }
    }
}
#[derive(Default)]
struct History {
    cursor: Option<host::Cursor>,
    entries: std::collections::VecDeque<Entry>,
    masked: u32,
    // A transient press must have started after this button last became
    // visible. No gate/keyboard timeline or physical snapshots to replay.
    masked_through: [Option<u64>; u32::BITS as usize],
}
impl History {
    fn append(&mut self, timestamp: u64, pad: PadState) {
        let last = self.entries.back();
        if last.is_some_and(|e| e.pad == pad) {
            return;
        }
        let sequence = last.map_or(timestamp, |e| timestamp.max(e.sequence + 1));
        if self.entries.len() == HISTORY {
            self.entries.pop_front();
        }
        self.entries.push_back(Entry {
            timestamp,
            sequence,
            pad,
        });
    }

    fn update(&mut self, timestamp: u64, overlay: Overlay) -> Entry {
        let masked = if overlay.held {
            u32::MAX
        } else {
            overlay.pad.buttons
        };
        // Both ends of the interval must be visible. On unmask, close the
        // previous interval permanently, including presses published late.
        for i in 0..u32::BITS {
            if self.masked & !masked & (1 << i) != 0 {
                self.masked_through[i as usize] = Some(timestamp);
            }
        }
        let (physical, pressed) = self
            .cursor
            .as_mut()
            .map_or_else(Default::default, |c| c.drain(&self.masked_through));
        let combined = overlay.apply(physical);
        if let Some(last) = self.entries.back() {
            let visible = pressed & !(self.masked | masked);
            let repressed = visible & last.pad.buttons;
            if repressed != 0 {
                // A new physical rise after an issued down implies a release gap.
                self.append(
                    timestamp,
                    PadState {
                        buttons: combined.buttons & !repressed,
                        ..combined
                    },
                );
            }
            let taps = visible & !combined.buttons;
            if taps != 0 {
                self.append(
                    timestamp,
                    PadState {
                        buttons: combined.buttons | taps,
                        ..combined
                    },
                );
            }
        }
        self.masked = masked;
        self.append(timestamp, combined);
        *self.entries.back().unwrap()
    }

    fn temporal(&self, time: u64) -> Option<Entry> {
        let i = self.entries.partition_point(|e| e.timestamp <= time);
        self.entries.get(i.checked_sub(1)?).copied()
    }
    fn relative(&self, entry: Entry, forward: bool) -> Result<Option<Entry>, HRESULT> {
        if self
            .entries
            .front()
            .is_some_and(|e| entry.sequence < e.sequence)
        {
            return Err(GAMEINPUT_E_REFERENCE_READING_TOO_OLD);
        }
        let index = if forward {
            Some(
                self.entries
                    .partition_point(|e| e.sequence <= entry.sequence),
            )
        } else {
            self.entries
                .partition_point(|e| e.sequence < entry.sequence)
                .checked_sub(1)
        };
        Ok(index.and_then(|i| self.entries.get(i)).copied())
    }
}

pub struct State {
    driver: Option<Mutex<Driver>>,
    next_token: AtomicU64,
    regs: Arc<Mutex<Vec<Registration>>>,
    script: Script,
    /// The first reading query: the script's time zero.
    start: OnceLock<Instant>,
    history: Mutex<History>,
    /// Keyboard/mouse sticks and triggers: the global one for a title's object, a private one
    /// otherwise (tests).
    kbm: Arc<Mutex<Kbm>>,
    /// Whether the host has the keyboard and mouse ([`set_keyboard_taken`]; tests set their own).
    taken: fn() -> bool,
    /// Whether the host holds the title's input ([`set_input_held`]; tests set their own).
    held: fn() -> bool,
    /// Keyboard buttons held while the keyboard was taken and not let go since ([`keyboard_seen`]).
    swallowed: AtomicU32,
}

impl Default for State {
    /// No script and no clock yet; only the keyboard can press anything.
    fn default() -> State {
        State::new(Script::default())
    }
}

impl State {
    pub fn new(script: Script) -> State {
        State {
            driver: None,
            next_token: AtomicU64::new(0),
            regs: Arc::default(),
            script,
            start: OnceLock::new(),
            history: Mutex::default(),
            kbm: Arc::new(Mutex::new(Kbm::new(Look::PLAIN))),
            taken: keyboard_taken,
            held: input_held,
            swallowed: AtomicU32::new(0),
        }
    }

    /// The buttons held at `seconds` after the clock started; the keyboard's only while the host
    /// has not taken it (`taken`, see [`keyboard_seen`]).
    fn buttons_at(&self, seconds: f64, taken: bool) -> u32 {
        let driver = self
            .driver
            .as_ref()
            .map_or(0, |d| d.lock().unwrap_or_else(|e| e.into_inner()).read());
        let mut swallowed = self.swallowed.load(Ordering::Relaxed);
        // with Darner's mouse and keyboard the keys are its own ([`mnk::pad`])
        let held = if mnk::enabled() { 0 } else { KEYBOARD_BUTTONS.load(Ordering::Relaxed) };
        let keyboard = keyboard_seen(&mut swallowed, held, taken);
        self.swallowed.store(swallowed, Ordering::Relaxed);
        driver | self.script.buttons_at(seconds) | keyboard
    }

    /// The newest reading: polls the buttons now, making a reading if they changed.
    fn poll(&self) -> Entry {
        let start = *self.start.get_or_init(Instant::now);
        let mut history = self.history.lock().unwrap_or_else(|e| e.into_inner());
        self.poll_locked(&mut history, start.elapsed(), now_micros())
    }

    #[cfg(test)]
    fn poll_at(&self, elapsed: Duration, timestamp: u64) -> Entry {
        self.poll_locked(&mut self.history.lock().unwrap(), elapsed, timestamp)
    }
    fn poll_locked(&self, history: &mut History, elapsed: Duration, timestamp: u64) -> Entry {
        let mut input = self.kbm.lock().unwrap_or_else(|e| e.into_inner());
        let taken = (self.taken)();
        let held = (self.held)();
        let direct = mnk::enabled();
        if held || (direct && taken) {
            input.discard_mouse();
        }
        let mut kbm = if direct {
            let held_keys = HELD.lock().unwrap_or_else(|e| e.into_inner());
            let mut pad = mnk::pad(&mut input.motion, &held_keys.0, &held_keys.1, taken, held, timestamp);
            pad.buttons |= input.wheel.at(timestamp) | input.ui.sample_pad(timestamp);
            pad
        } else if taken || held {
            PadState::default()
        } else {
            input.sample(timestamp)
        };
        drop(input);
        let buttons = self.buttons_at(elapsed.as_secs_f64(), taken);
        // Every source above is read either way; while held the title sees a pad at rest.
        kbm.buttons |= buttons;
        scripted_sticks(&mut kbm, elapsed.as_secs_f64());
        if let Some(d) = &self.driver {
            d.lock().unwrap_or_else(|e| e.into_inner()).add_sticks(&mut kbm);
        }
        history.update(timestamp, Overlay { pad: kbm, held })
    }

    fn register(
        &self,
        kind: Kind,
        context: *mut c_void,
        callback: *const c_void,
        out: *mut u64,
    ) -> u64 {
        let token = self.next_token.fetch_add(1, Ordering::Relaxed) + 1;
        self.regs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Registration {
                token,
                kind,
                context: context as usize,
                callback: callback as usize,
            });
        if !out.is_null() {
            // SAFETY: non-null; the title passes room for a token.
            unsafe { out.write(token) };
        }
        token
    }
    fn forget(&self, token: u64) -> bool {
        let mut regs = self.regs.lock().unwrap_or_else(|e| e.into_inner());
        let before = regs.len();
        regs.retain(|r| r.token != token);
        regs.len() != before
    }
}

pub type Object = ComObject<Vtbl, State>;
type This = *mut Object;
type Out = *mut *mut c_void;

/// Stored registrations of an object (tests and diagnostics).
///
/// # Safety
/// `this` is a live GameInput object.
pub unsafe fn registrations(this: *mut Object) -> Vec<Registration> {
    // SAFETY: a live GameInput object.
    unsafe {
        (*this)
            .data
            .regs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

/// `GameInputDeviceInfo`: what a title reads from `GetDeviceInfo`.
#[repr(C)]
#[derive(Default)]
pub struct DeviceInfo {
    size: u32,
    vendor: u16,
    product: u16,
    revision: u16,
    interface: u8,
    collection: u8,
    usage: [u16; 2],
    versions: [u16; 8],
    id: [u8; 32],
    root_id: [u8; 32],
    family: i32,
    capabilities: u32,
    supported_input: u32,
    rumble_motors: u32,
    /// Counts and optional detail pointers: none.
    rest: [u64; 26],
}
const _: () = assert!(std::mem::offset_of!(DeviceInfo, id) == 0x20);

const DEVICE_SLOTS: usize = 21;
type DeviceObject = ComObject<Table<DEVICE_SLOTS>, DeviceInfo>;

fn pad_info(rumble_motors: u32) -> DeviceInfo {
    let mut id = [0u8; 32];
    id[..7].copy_from_slice(b"nativ64");
    id[31] = 1;
    DeviceInfo {
        size: size_of::<DeviceInfo>() as u32,
        id,
        root_id: id,
        supported_input: KIND_GAMEPAD,
        rumble_motors,
        ..DeviceInfo::default()
    }
}

/// The virtual gamepad: made once, with a reference of its own so a title's last release of the
/// reference it was handed does not free it.
static DEVICE: LazyLock<usize> = LazyLock::new(|| {
    let info = pad_info(0x3);
    let device = DeviceObject::create(&DEVICE_VTBL, &[], info);
    // SAFETY: just made.
    unsafe { add_ref(device) };
    device as usize
});

/// The virtual gamepad, as the pointer titles get.
pub fn device() -> *mut c_void {
    *DEVICE as *mut c_void
}

type Device = *mut DeviceObject;

static LOGGED: Mutex<Vec<(u8, usize)>> = Mutex::new(Vec::new());

/// A device or reading method not implemented: logged once, answers 0 (or `E_NOTIMPL`).
extern "win64" fn unsupported<const WHICH: u8, const SLOT: usize>(_: *mut c_void) -> HRESULT {
    let mut logged = LOGGED.lock().unwrap_or_else(|e| e.into_inner());
    if !logged.contains(&(WHICH, SLOT)) {
        logged.push((WHICH, SLOT));
        let what = if WHICH == 0 { "device" } else { "reading" };
        eprintln!(
            "nativ64: unimplemented gameinput {what} method, slot {SLOT} (offset {:#x})",
            SLOT * 8
        );
    }
    E_NOTIMPL
}

extern "win64" fn device_info(this: Device) -> *const DeviceInfo {
    // Keep both snapshots immutable: a guest can retain the previous pointer
    // across a hotplug. Only a selected, writable DualSense gets trigger motors.
    static WITH_TRIGGERS: LazyLock<DeviceInfo> = LazyLock::new(|| pad_info(0xF));
    if playstation::title_triggers() {
        &*WITH_TRIGGERS
    } else {
        // SAFETY: the device object.
        unsafe { &(*this).data }
    }
}
extern "win64" fn device_status(_: Device) -> u32 {
    STATUS_CONNECTED
}
/// `SetRumbleState(GameInputRumbleParams *)`: low frequency, high frequency, left trigger,
/// right trigger, 0 to 1. Returns at once: the host's motors are set by a thread of ours
/// (`NATIV64_RUMBLE=1`), the triggers by the DualSense writer (when on); otherwise nothing.
extern "win64" fn set_rumble(_: Device, params: *const f32) {
    let [low, high, left, right] = if params.is_null() {
        [0.0; 4]
    } else {
        // SAFETY: the title passes its four levels.
        unsafe { params.cast::<[f32; 4]>().read_unaligned() }
    };
    rumble::set(low, high);
    playstation::set_levels(left, right);
}

static DEVICE_VTBL: Table<DEVICE_SLOTS> = table!(DEVICE_SLOTS, DeviceInfo;
    device_info,                // 3
    device_status,              // 4
    unsupported::<0, 5>,        // battery
    unsupported::<0, 6>,        // force feedback
    unsupported::<0, 7>,
    unsupported::<0, 8>,
    unsupported::<0, 9>,        // haptics
    set_rumble,                 // 10
    unsupported::<0, 11>,       // input synchronization
    unsupported::<0, 12>,
    unsupported::<0, 13>,       // power off
    unsupported::<0, 14>,       // raw device access
    unsupported::<0, 15>,
    unsupported::<0, 16>,
    unsupported::<0, 17>,
    unsupported::<0, 18>,
    unsupported::<0, 19>,
    unsupported::<0, 20>,
);

/// A gamepad reading as `GetGamepadState` gives it.
#[repr(C)]
#[derive(Debug, PartialEq, Clone, Copy, Default)]
struct PadState {
    buttons: u32,
    left_trigger: f32,
    right_trigger: f32,
    left_x: f32,
    left_y: f32,
    right_x: f32,
    right_y: f32,
}
const _: () = assert!(size_of::<PadState>() == 28);

/// A gamepad's state as a mod host sees it: GameInput's buttons and axes, the layout of
/// `GetGamepadState` (and of PengVIn's `pengvin_pad_t`).
#[repr(C)]
#[derive(Debug, PartialEq, Clone, Copy, Default)]
pub struct ModPad {
    pub buttons: u32,
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub left_x: f32,
    pub left_y: f32,
    pub right_x: f32,
    pub right_y: f32,
}

/// What mods do with the pad before the title reads it ([`set_pad_filter`]).
pub type PadFilter = fn(&mut ModPad);

static PAD_FILTER: OnceLock<PadFilter> = OnceLock::new();

/// Lets a mod host see each state of the pad before the title does, and change what the title
/// gets (release buttons, centre sticks). Called on the pad reader's thread, after the settings
/// menu's gate. False (and the first one stays) if one is set already.
pub fn set_pad_filter(filter: PadFilter) -> bool {
    PAD_FILTER.set(filter).is_ok()
}

fn pad_filter() -> Option<PadFilter> {
    PAD_FILTER.get().copied()
}

/// `pad` after the mods' `filter`, if any.
fn through_mods(filter: Option<PadFilter>, pad: PadState) -> PadState {
    let Some(f) = filter else { return pad };
    let PadState { buttons, left_trigger, right_trigger, left_x, left_y, right_x, right_y } = pad;
    let mut m = ModPad { buttons, left_trigger, right_trigger, left_x, left_y, right_x, right_y };
    f(&mut m);
    let ModPad { buttons, left_trigger, right_trigger, left_x, left_y, right_x, right_y } = m;
    PadState { buttons, left_trigger, right_trigger, left_x, left_y, right_x, right_y }
}

const READING_SLOTS: usize = 25;
type ReadingObject = ComObject<Table<READING_SLOTS>, Entry>;
type Reading = *mut ReadingObject;

/// A new reading object (one reference) for `entry`.
fn new_reading(entry: Entry) -> *mut c_void {
    ReadingObject::create(&READING_VTBL, &[], entry) as *mut c_void
}

extern "win64" fn reading_kind(_: Reading) -> u32 {
    KIND_GAMEPAD
}
extern "win64" fn reading_sequence(this: Reading, kind: u32) -> u64 {
    if kind & KIND_GAMEPAD != 0 {
        // SAFETY: a reading we handed out.
        unsafe { (*this).data.sequence }
    } else {
        0
    }
}
extern "win64" fn reading_timestamp(this: Reading) -> u64 {
    // SAFETY: a reading we handed out.
    unsafe { (*this).data.timestamp }
}
extern "win64" fn reading_device(_: Reading, out: *mut *mut c_void) {
    if !out.is_null() {
        // SAFETY: non-null; devices need no reference.
        unsafe { out.write(device()) };
    }
}
extern "win64" fn gamepad_state(this: Reading, out: *mut PadState) -> bool {
    if out.is_null() {
        return false;
    }
    // SAFETY: a reading we handed out; `out` has room for the state.
    let entry = unsafe { (*this).data };
    unsafe { out.write(entry.pad) };
    // Distinguish a changed host reading from the title actually requesting its contents.
    static TRACE: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("NATIV64_TRACE_PAD_READS").is_some());
    static LAST: AtomicU32 = AtomicU32::new(u32::MAX);
    if *TRACE && LAST.swap(entry.pad.buttons, Ordering::Relaxed) != entry.pad.buttons {
        eprintln!(
            "nativ64: GetGamepadState delivered buttons {:#x} sequence {}",
            entry.pad.buttons, entry.sequence
        );
    }
    true
}
/// Kinds our device does not have: nothing to count or read.
extern "win64" fn no_input(_: Reading) -> usize {
    0
}

static READING_VTBL: Table<READING_SLOTS> = table!(READING_SLOTS, Entry;
    reading_kind,      // 3
    reading_sequence,  // 4
    reading_timestamp, // 5
    reading_device,    // 6
    no_input,          // 7 raw report
    no_input,          // 8 controller axes, buttons, switches
    no_input,          // 9
    no_input,          // 10
    no_input,          // 11
    no_input,          // 12
    no_input,          // 13
    no_input,          // 14 key count
    no_input,          // 15 key state
    no_input,          // 16 mouse
    no_input,          // 17 touch
    no_input,          // 18
    no_input,          // 19 motion
    no_input,          // 20 arcade stick
    no_input,          // 21 flight stick
    gamepad_state,     // 22
    no_input,          // 23 racing wheel
    no_input,          // 24 UI navigation
);

#[repr(C)]
pub struct Vtbl {
    unknown: IUnknownVtbl<Vtbl, State>,
    get_current_timestamp: unsafe extern "win64" fn(This) -> u64,
    get_current_reading: unsafe extern "win64" fn(This, u32, *mut c_void, Out) -> HRESULT,
    get_next_reading: unsafe extern "win64" fn(This, *mut c_void, u32, *mut c_void, Out) -> HRESULT,
    get_previous_reading:
        unsafe extern "win64" fn(This, *mut c_void, u32, *mut c_void, Out) -> HRESULT,
    get_temporal_reading: unsafe extern "win64" fn(This, u64, *mut c_void, Out) -> HRESULT,
    // (device, kinds, threshold, context, callback, token out)
    register_reading_callback: unsafe extern "win64" fn(
        This,
        *mut c_void,
        u32,
        f32,
        *mut c_void,
        *const c_void,
        *mut u64,
    ) -> HRESULT,
    // (device, kinds, status filter, async enumeration, context, callback, token out)
    register_device_callback: unsafe extern "win64" fn(
        This,
        *mut c_void,
        u32,
        u32,
        u32,
        *mut c_void,
        *const c_void,
        *mut u64,
    ) -> HRESULT,
    register_guide_button_callback: unsafe extern "win64" fn(
        This,
        *mut c_void,
        *mut c_void,
        *const c_void,
        *mut u64,
    ) -> HRESULT,
    register_keyboard_layout_callback: unsafe extern "win64" fn(
        This,
        *mut c_void,
        *mut c_void,
        *const c_void,
        *mut u64,
    ) -> HRESULT,
    stop_callback: unsafe extern "win64" fn(This, u64),
    unregister_callback: unsafe extern "win64" fn(This, u64, u64) -> u8,
    create_dispatcher: unsafe extern "win64" fn(This, Out) -> HRESULT,
    create_aggregate_device: unsafe extern "win64" fn(This, u32, Out) -> HRESULT,
    find_device_from_id: unsafe extern "win64" fn(This, *const c_void, Out) -> HRESULT,
    find_device_from_object: unsafe extern "win64" fn(This, *const c_void, Out) -> HRESULT,
    find_device_from_platform_handle: unsafe extern "win64" fn(This, *const c_void, Out) -> HRESULT,
    find_device_from_platform_string: unsafe extern "win64" fn(This, *const c_void, Out) -> HRESULT,
    enable_oem_device_support: unsafe extern "win64" fn(This, u16, u16, u8, u8) -> HRESULT,
    set_focus_policy: unsafe extern "win64" fn(This, u32),
}

fn fail(out: Out, hr: HRESULT) -> HRESULT {
    if !out.is_null() {
        // SAFETY: non-null; the title passes room for a pointer.
        unsafe { out.write(std::ptr::null_mut()) };
    }
    hr
}

unsafe extern "win64" fn get_current_timestamp(_: This) -> u64 {
    now_micros()
}
/// Hands `entry` to the title as a new reading, or reports there is none.
fn hand(out: Out, entry: Option<Entry>) -> HRESULT {
    match entry {
        Some(entry) => {
            if out.is_null() {
                return S_OK;
            }
            // SAFETY: non-null; the title passes room for a pointer.
            unsafe { out.write(new_reading(entry)) };
            S_OK
        }
        None => fail(out, GAMEINPUT_E_READING_NOT_FOUND),
    }
}

/// Whether a query for `kinds` on `device` (NULL: any) reaches the gamepad.
fn selects_pad(kinds: u32, device: *mut c_void) -> bool {
    kinds & KIND_GAMEPAD != 0 && (device.is_null() || device == self::device())
}

unsafe extern "win64" fn get_current_reading(
    this: This,
    kinds: u32,
    dev: *mut c_void,
    out: Out,
) -> HRESULT {
    if !dev.is_null() && dev != device() {
        return fail(out, E_INVALIDARG);
    }
    let entry = (*this).data.poll();
    hand(out, selects_pad(kinds, dev).then_some(entry))
}
/// The reading after (`forward`) or before `reference`, in the history.
unsafe fn relative(
    this: This,
    reference: *mut c_void,
    kinds: u32,
    dev: *mut c_void,
    out: Out,
    forward: bool,
) -> HRESULT {
    if reference.is_null() || (!dev.is_null() && dev != device()) {
        return fail(out, E_INVALIDARG);
    }
    let state = &(*this).data;
    state.poll();
    let entry = (*(reference as Reading)).data;
    if !selects_pad(kinds, dev) {
        return hand(out, None);
    }
    let found = state
        .history
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .relative(entry, forward);
    match found {
        Ok(entry) => hand(out, entry),
        Err(hr) => fail(out, hr),
    }
}
unsafe extern "win64" fn get_next_reading(
    this: This,
    reference: *mut c_void,
    kinds: u32,
    dev: *mut c_void,
    out: Out,
) -> HRESULT {
    relative(this, reference, kinds, dev, out, true)
}
unsafe extern "win64" fn get_previous_reading(
    this: This,
    reference: *mut c_void,
    kinds: u32,
    dev: *mut c_void,
    out: Out,
) -> HRESULT {
    relative(this, reference, kinds, dev, out, false)
}
/// The last reading made at or before `time` (microseconds on the timestamp clock).
unsafe extern "win64" fn get_temporal_reading(
    this: This,
    time: u64,
    dev: *mut c_void,
    out: Out,
) -> HRESULT {
    if !dev.is_null() && dev != device() {
        return fail(out, E_INVALIDARG);
    }
    let state = &(*this).data;
    state.poll();
    let found = state
        .history
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .temporal(time);
    hand(out, found)
}
unsafe extern "win64" fn register_reading_callback(
    this: This,
    _dev: *mut c_void,
    _kinds: u32,
    _threshold: f32,
    context: *mut c_void,
    callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    (*this).data.register(Kind::Reading, context, callback, out);
    S_OK
}
/// (token, context, device, timestamp, current status, previous status)
type DeviceCallback = unsafe extern "win64" fn(u64, *mut c_void, *mut c_void, u64, u32, u32);

/// Reports the connected gamepad to the new registration when it asked for an enumeration: before
/// returning (blocking), or from a thread of ours (asynchronous).
unsafe extern "win64" fn register_device_callback(
    this: This,
    dev: *mut c_void,
    kinds: u32,
    status: u32,
    enumeration: u32,
    context: *mut c_void,
    callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    if callback.is_null() {
        return E_INVALIDARG;
    }
    let state = &(*this).data;
    let token = state.register(Kind::Device, context, callback, out);
    let wanted = enumeration != 0 && selects_pad(kinds, dev) && status & STATUS_CONNECTED != 0;
    eprintln!(
        "nativ64: gameinput device callback (kinds {kinds:#x}, status {status:#x}, enumeration {enumeration}): {}",
        if wanted { "the virtual gamepad" } else { "no device" }
    );
    if wanted {
        let regs = state.regs.clone();
        let (context, callback, device) = (context as usize, callback as usize, device() as usize);
        let deliver = move || {
            let live = regs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .any(|r| r.token == token);
            if live {
                // SAFETY: the callback the title registered with its context.
                let callback: DeviceCallback = unsafe { std::mem::transmute(callback) };
                unsafe {
                    callback(
                        token,
                        context as *mut c_void,
                        device as *mut c_void,
                        now_micros(),
                        STATUS_CONNECTED,
                        0,
                    )
                };
            }
        };
        match enumeration {
            ASYNC_ENUMERATION => {
                // The title's callback: on a thread with its own TEB and stack.
                if let Err(e) = crate::process::run_on_guest_pool(deliver) {
                    eprintln!("nativ64: gameinput: no thread for the device callback yet ({e})");
                }
            }
            _ => deliver(),
        }
    }
    S_OK
}
unsafe extern "win64" fn register_guide_button_callback(
    this: This,
    _dev: *mut c_void,
    context: *mut c_void,
    callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    (*this)
        .data
        .register(Kind::GuideButton, context, callback, out);
    S_OK
}
unsafe extern "win64" fn register_keyboard_layout_callback(
    this: This,
    _dev: *mut c_void,
    context: *mut c_void,
    callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    (*this)
        .data
        .register(Kind::KeyboardLayout, context, callback, out);
    S_OK
}
unsafe extern "win64" fn stop_callback(this: This, token: u64) {
    (*this).data.forget(token);
}
// (token, timeout in microseconds) -> true when no callback is still running.
unsafe extern "win64" fn unregister_callback(this: This, token: u64, _timeout: u64) -> u8 {
    (*this).data.forget(token);
    1
}
unsafe extern "win64" fn create_dispatcher(_: This, out: Out) -> HRESULT {
    fail(out, E_NOTIMPL)
}
unsafe extern "win64" fn create_aggregate_device(_: This, _kinds: u32, out: Out) -> HRESULT {
    fail(out, E_NOTIMPL)
}
unsafe extern "win64" fn find_device(_: This, value: *const c_void, out: Out) -> HRESULT {
    if value.is_null() {
        return fail(out, E_INVALIDARG);
    }
    fail(out, GAMEINPUT_E_DEVICE_NOT_FOUND)
}
unsafe extern "win64" fn enable_oem_device_support(
    _: This,
    _v: u16,
    _p: u16,
    _i: u8,
    _c: u8,
) -> HRESULT {
    S_OK
}
unsafe extern "win64" fn set_focus_policy(_: This, _policy: u32) {}

static VTBL: Vtbl = Vtbl {
    unknown: IUnknownVtbl::new(),
    get_current_timestamp,
    get_current_reading,
    get_next_reading,
    get_previous_reading,
    get_temporal_reading,
    register_reading_callback,
    register_device_callback,
    register_guide_button_callback,
    register_keyboard_layout_callback,
    stop_callback,
    unregister_callback,
    create_dispatcher,
    create_aggregate_device,
    find_device_from_id: find_device,
    find_device_from_object: find_device,
    find_device_from_platform_handle: find_device,
    find_device_from_platform_string: find_device,
    enable_oem_device_support,
    set_focus_policy,
};

/// Ordinals of `GameInput.dll`: `(ordinal, name)`.
pub static ORDINALS: &[(u16, &str)] = &[(1, "GameInputCreate")];

win32! {
    module "gameinput";
    // Creates an input object with one reference (one virtual gamepad).
    Native fn GameInputCreate(out: *mut *mut Object) -> HRESULT {
        if out.is_null() {
            return E_INVALIDARG;
        }
        let script = match std::env::var("NATIV64_INPUT_SCRIPT") {
            Ok(text) => Script::parse(&text),
            Err(_) => Script::default(),
        };
        let mut state = State::new(script);
        if let Some(path) = std::env::var_os("NATIV64_INPUT_SOCKET") {
            match std::os::unix::net::UnixStream::connect(path).and_then(|stream| {
                stream.set_nonblocking(true)?;
                Ok(Driver { stream, held: 0, axes: [0.0; 4], pending: None })
            }) {
                Ok(d) => state.driver = Some(Mutex::new(d)),
                Err(e) => eprintln!("nativ64: input driver unavailable: {e}"),
            }
        }
        if host_pad_wanted(std::env::var("NATIV64_PAD").ok().as_deref()) {
            state.history.get_mut().unwrap().cursor = Some(host::Cursor::subscribe());
        } else {
            eprintln!("nativ64: the host gamepad is not read (NATIV64_PAD=off); keyboard and mouse still play");
        }
        state.kbm = KBM.clone();
        playstation::init();
        *out = Object::create(&VTBL, &IIDS, state);
        S_OK
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hosting_menu_preserves_legacy_stick_and_wheel_when_mnk_is_off() {
        for mnk in [false, true] {
            let mut k = Kbm::new(Look::PLAIN);
            k.mouse.add(8., 4., 10);
            k.wheel.add(3, 10);
            let (stick, wheel) = (k.mouse, k.wheel);
            k.host_menu_opened(mnk);
            assert_eq!(k.mouse, if mnk { MouseStick::default() } else { stick });
            assert_eq!(k.wheel, if mnk { WheelTaps::default() } else { wheel });
            assert_eq!(k.discarded_at.is_some(), mnk);
        }
    }
    #[test]
    fn the_host_pad_is_read_unless_switched_off() {
        assert!(host_pad_wanted(None));
        assert!(host_pad_wanted(Some("on")));
        assert!(host_pad_wanted(Some("")));
        assert!(!host_pad_wanted(Some("off")));
        assert!(!host_pad_wanted(Some(" 0 ")));
    }
    use crate::com::{E_NOINTERFACE, E_POINTER, IID_IUNKNOWN};

    #[test]
    fn driver_buttons_hold_release_and_clear_on_disconnect() {
        use std::io::Write;
        let (stream, mut writer) = std::os::unix::net::UnixStream::pair().unwrap();
        stream.set_nonblocking(true).unwrap();
        let mut d = Driver { stream, held: 0, axes: [0.0; 4], pending: None };
        assert_eq!(d.read(), 0);
        writer.write_all(&[130, 131]).unwrap();
        assert_eq!(d.read(), A | B);
        assert_eq!(d.read(), A | B);
        writer.write_all(&[3]).unwrap();
        assert_eq!(d.read(), A);
        // shut down rather than drop: a child another test is spawning holds a copy of the fd
        // until its exec, and the peer only sees end of file once every copy is closed
        writer.shutdown(std::net::Shutdown::Write).unwrap();
        assert_eq!(d.read(), 0);
    }

    #[test]
    fn driver_sticks_hold_split_commands_and_centre_on_disconnect() {
        use std::io::Write;
        let (stream, mut writer) = std::os::unix::net::UnixStream::pair().unwrap();
        stream.set_nonblocking(true).unwrap();
        let mut d = Driver { stream, held: 0, axes: [0.0; 4], pending: None };
        // right x at +0.5 (64/127), a press of A, then right y at -1 split across two reads
        writer.write_all(&[DRIVER_STICK + 2, 64, 130, DRIVER_STICK + 3]).unwrap();
        assert_eq!(d.read(), A);
        writer.write_all(&[0x80]).unwrap(); // -128 is held as -1
        d.read();
        let mut pad = PadState { right_x: 0.8, ..Default::default() };
        d.add_sticks(&mut pad);
        assert_eq!((pad.left_x, pad.left_y), (0.0, 0.0));
        assert_eq!(pad.right_x, 1.0); // 0.8 + 0.504, clamped
        assert_eq!(pad.right_y, -1.0);
        writer.write_all(&[DRIVER_STICK + 2, 0]).unwrap();
        d.read();
        assert_eq!(d.axes[2], 0.0);
        writer.shutdown(std::net::Shutdown::Write).unwrap();
        assert_eq!(d.read(), 0);
        assert_eq!(d.axes, [0.0; 4]);
    }

    fn create() -> (*mut Object, &'static Vtbl) {
        let mut o: *mut Object = std::ptr::null_mut();
        assert_eq!(unsafe { GameInputCreate(&mut o) }, S_OK);
        assert!(!o.is_null());
        (o, unsafe { &*(*(o as *const *const Vtbl)) })
    }

    #[test]
    fn create_null_out_and_ordinal() {
        assert_eq!(
            unsafe { GameInputCreate(std::ptr::null_mut()) },
            E_INVALIDARG
        );
        let e = crate::lookup_ordinal("GameInput.dll", 1).unwrap();
        assert_eq!(e.name, "GameInputCreate");
        assert!(crate::lookup("GameInput.dll", "GameInputCreate").is_some());
        assert!(crate::lookup_ordinal("GameInput.dll", 2).is_none());
    }

    #[test]
    fn query_and_release() {
        unsafe {
            let (o, v) = create();
            let mut out = std::ptr::null_mut();
            for iid in [IID_IGAMEINPUT, IID_IUNKNOWN] {
                assert_eq!((v.unknown.query_interface)(o, &iid, &mut out), S_OK);
                assert_eq!(out, o);
            }
            assert_eq!((*o).ref_count(), 3);
            let bad = Guid::new(1, 1, 1, [1; 8]);
            assert_eq!(
                (v.unknown.query_interface)(o, &bad, &mut out),
                E_NOINTERFACE
            );
            assert!(out.is_null());
            assert_eq!(
                (v.unknown.query_interface)(o, &bad, std::ptr::null_mut()),
                E_POINTER
            );
            assert_eq!((v.unknown.release)(o), 2);
            assert_eq!((v.unknown.release)(o), 1);
            assert_eq!((v.unknown.add_ref)(o), 2);
            assert_eq!((v.unknown.release)(o), 1);
            assert_eq!((v.unknown.release)(o), 0);
        }
    }

    /// The state of a reading object through its vtable.
    unsafe fn pad_buttons(reading: *mut c_void) -> u32 {
        let get: unsafe extern "win64" fn(*mut c_void, *mut PadState) -> bool =
            crate::xgameruntime::method(reading, 22);
        let mut st = PadState {
            buttons: 0xdead,
            ..PadState::default()
        };
        assert!(get(reading, &mut st));
        assert_eq!(st.left_trigger, 0.0);
        st.buttons
    }

    unsafe fn release_reading(reading: *mut c_void) -> u32 {
        let rel: unsafe extern "win64" fn(*mut c_void) -> u32 =
            crate::xgameruntime::method(reading, 2);
        rel(reading)
    }

    #[test]
    fn script_parsing_and_timing() {
        let s = Script::parse("4@25,0x20@30+1, 3@1.5+0.5 ,bad,4@,@3,zz@1,4@-1,4@1+0");
        assert_eq!(s.0, vec![(4, 25.0, 0.3), (0x20, 30.0, 1.0), (3, 1.5, 0.5)]);
        assert_eq!(s.buttons_at(0.0), 0);
        assert_eq!(s.buttons_at(1.5), 3);
        assert_eq!(s.buttons_at(1.99), 3);
        assert_eq!(s.buttons_at(2.0), 0);
        assert_eq!(s.buttons_at(25.0), A);
        assert_eq!(s.buttons_at(25.31), 0);
        assert_eq!(s.buttons_at(30.9), Y);
        // Overlapping presses are OR-ed.
        assert_eq!(Script::parse("4@1+2,8@2").buttons_at(2.1), A | B);
    }

    unsafe fn polled_object(script: &str) -> (This, &'static Vtbl, Arc<Mutex<host::Published>>) {
        let (o, v) = create();
        let shared = Arc::new(Mutex::new(host::Published::default()));
        (*o).data = State::new(Script::parse(script));
        (*o).data.taken = || true; // ignore process-wide keyboard input
        (*o).data.history.get_mut().unwrap().cursor = Some(host::Cursor::new(shared.clone()));
        (o, v, shared)
    }

    #[test]
    fn public_traversal_hides_a_gated_tap_and_keeps_keyboard_on_stick_edges() {
        unsafe {
            let (o, v, shared) = polled_object("8@0+60");
            let state = &mut (*o).data;
            state.held = || true;
            let initial = new_reading(state.poll_at(Duration::ZERO, 5));
            let rest = PadState::default();
            shared
                .lock()
                .unwrap()
                .observe(10, PadState { buttons: A, ..rest });
            shared.lock().unwrap().observe(30, rest);
            state.poll_at(Duration::ZERO, 35);
            let np = std::ptr::null_mut();
            let mut out = np;
            assert_eq!(
                (v.get_next_reading)(o, initial, KIND_GAMEPAD, np, &mut out),
                GAMEINPUT_E_READING_NOT_FOUND
            );
            assert_eq!((v.get_temporal_reading)(o, 20, np, &mut out), S_OK);
            assert_eq!(pad_buttons(out), 0);
            release_reading(out);
            // Drop the gate; a later physical stick move must keep B held.
            (*o).data.held = || false;
            let keys = new_reading((*o).data.poll_at(Duration::ZERO, 40));
            shared
                .lock()
                .unwrap()
                .observe(50, PadState { left_x: 1., ..rest });
            assert_eq!(
                (v.get_next_reading)(o, keys, KIND_GAMEPAD, np, &mut out),
                S_OK
            );
            let moved = out;
            assert_eq!(
                (pad_buttons(moved), (*(moved as Reading)).data.pad.left_x),
                (B, 1.)
            );
            assert_eq!(
                (v.get_previous_reading)(o, moved, KIND_GAMEPAD, np, &mut out),
                S_OK
            );
            assert_eq!(pad_buttons(out), B);
            release_reading(out);
            assert_eq!(
                (v.get_previous_reading)(o, keys, KIND_GAMEPAD, np, &mut out),
                S_OK
            );
            assert_eq!((*(out as Reading)).data, (*(initial as Reading)).data);
            release_reading(out);
            assert_eq!(
                (v.get_temporal_reading)(o, (*(moved as Reading)).data.timestamp, np, &mut out),
                S_OK
            );
            assert_eq!((*(out as Reading)).data, (*(moved as Reading)).data);
            for r in [out, moved, keys, initial] {
                release_reading(r);
            }
            (v.unknown.release)(o);
        }
    }

    // Consume only Next, just as a title holding an immutable reading would.
    // Current must name the same last change, not just report the same buttons.
    unsafe fn assert_forward(o: This, v: &Vtbl, issued: *mut c_void, buttons: &[u32]) {
        assert_forward_at(o, v, issued, buttons, None);
    }

    unsafe fn assert_forward_at(
        o: This,
        v: &Vtbl,
        issued: *mut c_void,
        buttons: &[u32],
        timestamp: Option<u64>,
    ) {
        let np = std::ptr::null_mut();
        let mut cursor = issued;
        let mut out = np;
        for &expected in buttons {
            assert_eq!(
                (v.get_next_reading)(o, cursor, KIND_GAMEPAD, np, &mut out),
                S_OK
            );
            let before = (*(cursor as Reading)).data;
            let after = (*(out as Reading)).data;
            assert!(after.sequence > before.sequence);
            assert!(after.timestamp >= before.timestamp);
            if let Some(t) = timestamp {
                assert_eq!(after.timestamp, t);
            }
            assert_eq!(pad_buttons(out), expected);
            release_reading(cursor);
            cursor = out;
        }
        assert_eq!(
            (v.get_next_reading)(o, cursor, KIND_GAMEPAD, np, &mut out),
            GAMEINPUT_E_READING_NOT_FOUND
        );
        assert_eq!((v.get_current_reading)(o, KIND_GAMEPAD, np, &mut out), S_OK);
        assert_eq!((*(cursor as Reading)).data, (*(out as Reading)).data);
        release_reading(cursor);
        release_reading(out);
    }

    unsafe fn check_repress(script: &str, gated: bool, ends_down: bool, expected: &[u32]) {
        let (o, v, shared) = polled_object(script);
        let state = &mut (*o).data;
        state.held = if gated { || true } else { || false };
        let rest = PadState::default();
        let down = PadState { buttons: A, ..rest };
        shared.lock().unwrap().observe(5, down);
        let issued = new_reading(state.poll_at(Duration::ZERO, 10));
        assert_eq!(pad_buttons(issued), if gated { 0 } else { A });
        let mut writer = shared.lock().unwrap();
        writer.observe(15, rest);
        writer.observe(20, down);
        if !ends_down {
            writer.observe(25, rest);
        }
        drop(writer);
        state.poll_at(Duration::ZERO, 30);
        assert_forward_at(o, v, issued, expected, Some(30));
        (v.unknown.release)(o);
    }

    #[test]
    fn repress_between_polls_ends_down() {
        unsafe { check_repress("", false, true, &[0, A]) }
    }

    #[test]
    fn repress_between_polls_ends_up() {
        unsafe { check_repress("", false, false, &[0, A, 0]) }
    }

    #[test]
    fn gate_and_matching_keyboard_hold_hide_a_repress() {
        unsafe {
            for ends_down in [true, false] {
                check_repress("", true, ends_down, &[]);
                check_repress("4@0+60", false, ends_down, &[]);
            }
        }
    }

    #[test]
    fn gate_entry_hides_a_tap_before_the_first_held_poll() {
        unsafe {
            let (o, v, shared) = polled_object("");
            let state = &mut (*o).data;
            let issued = new_reading(state.poll_at(Duration::ZERO, 5));
            state.held = || true;
            let rest = PadState::default();
            let mut writer = shared.lock().unwrap();
            writer.observe(10, PadState { buttons: A, ..rest });
            writer.observe(15, rest);
            writer.observe(18, PadState { buttons: B, ..rest });
            drop(writer);
            state.poll_at(Duration::ZERO, 20);
            assert_forward(o, v, issued, &[]);
            (*o).data.held = || false;
            assert_eq!((*o).data.poll().pad.buttons, B);
            (v.unknown.release)(o);
        }
    }

    #[test]
    fn tap_published_after_gate_lift_stays_hidden() {
        unsafe {
            let (o, v, shared) = polled_object("");
            let state = &mut (*o).data;
            state.held = || true;
            state.poll_at(Duration::ZERO, 5);
            state.held = || false;
            let issued = new_reading(state.poll_at(Duration::ZERO, 20));
            let rest = PadState::default();
            shared
                .lock()
                .unwrap()
                .observe(10, PadState { buttons: A, ..rest });
            shared.lock().unwrap().observe(15, rest);
            assert_forward(o, v, issued, &[]);
            (v.unknown.release)(o);
        }
    }

    #[test]
    fn issued_gate_lift_gets_a_late_release() {
        unsafe {
            let (o, v, shared) = polled_object("");
            let state = &mut (*o).data;
            state.held = || true;
            state.poll_at(Duration::ZERO, 5);
            let rest = PadState::default();
            shared
                .lock()
                .unwrap()
                .observe(10, PadState { buttons: A, ..rest });
            state.held = || false;
            let issued = new_reading(state.poll_at(Duration::ZERO, 20));
            assert_eq!(pad_buttons(issued), A);
            shared.lock().unwrap().observe(15, rest);
            assert_forward(o, v, issued, &[0]);
            (v.unknown.release)(o);
        }
    }

    #[test]
    fn delayed_pad_tap_does_not_repeat_a_polled_keyboard_press() {
        unsafe {
            let (o, v, shared) = polled_object("");
            let state = &mut (*o).data;
            let history = state.history.get_mut().unwrap();
            let rest = PadState::default();
            let keyboard = Overlay {
                pad: PadState { buttons: A, ..rest },
                held: false,
            };
            assert_eq!(history.update(5, keyboard).pad.buttons, A);
            let issued = new_reading(history.update(20, Overlay::default()));
            assert_eq!(pad_buttons(issued), 0);
            let mut writer = shared.lock().unwrap();
            writer.observe(10, PadState { buttons: A, ..rest });
            writer.observe(
                12,
                PadState {
                    buttons: A | B,
                    ..rest
                },
            );
            writer.observe(15, rest);
            drop(writer);
            // B was visible; A was already down for the entire tap.
            assert_forward(o, v, issued, &[B, 0]);
            (v.unknown.release)(o);
        }
    }

    #[test]
    fn delayed_pad_hold_crossing_keyboard_release_is_not_a_second_press() {
        unsafe {
            let (o, v, shared) = polled_object("");
            let history = (*o).data.history.get_mut().unwrap();
            let rest = PadState::default();
            let down = PadState { buttons: A, ..rest };
            assert_eq!(
                history
                    .update(
                        5,
                        Overlay {
                            pad: down,
                            held: false
                        }
                    )
                    .pad,
                down
            );
            let issued = new_reading(history.update(20, Overlay::default()));
            shared.lock().unwrap().observe(10, down);
            shared.lock().unwrap().observe(25, rest);
            assert_forward(o, v, issued, &[]);
            (v.unknown.release)(o);
        }
    }

    #[test]
    fn reconnect_snapshot_consumed_under_gate_does_not_unhide_an_older_press() {
        unsafe {
            let (o, v, shared) = polled_object("");
            let h = (*o).data.history.get_mut().unwrap();
            let open = Overlay::default();
            let rest = PadState::default();
            let b = PadState { buttons: B, ..rest };
            h.update(10_250, open);
            shared.lock().unwrap().observe(10_540, b);
            assert_eq!(h.update(10_600, Overlay { held: true, ..open }).pad, rest);
            let issued = new_reading(h.update(20_000, open));
            assert_eq!(pad_buttons(issued), B);
            shared.lock().unwrap().observe(
                10_000,
                PadState {
                    buttons: A | B,
                    ..rest
                },
            );
            shared.lock().unwrap().observe(15_000, b);
            assert_forward(o, v, issued, &[]);
            (v.unknown.release)(o);
        }
    }

    #[test]
    fn reconnect_snapshot_cannot_overtake_a_lower_stamped_release() {
        unsafe {
            let (o, v, shared) = polled_object("");
            let state = &mut (*o).data;
            let issued = new_reading(state.poll_at(Duration::ZERO, 5));
            let rest = PadState::default();
            let mut writer = shared.lock().unwrap();
            writer.observe(10_540, PadState { buttons: A, ..rest }); // initial snapshot
            writer.observe(10_000, rest); // SDL2 release in the same millisecond
            drop(writer);
            assert_forward(o, v, issued, &[A, 0]);
            (v.unknown.release)(o);
        }
    }

    #[test]
    fn issued_cursor_gets_a_wholly_late_tap_in_owner_order() {
        unsafe {
            let (o, v, shared) = polled_object("8@0+60");
            let state = &mut (*o).data;
            let issued = new_reading(state.poll_at(Duration::ZERO, 20));
            assert_eq!(pad_buttons(issued), B);
            let rest = PadState::default();
            // Both source times precede the cursor.
            shared
                .lock()
                .unwrap()
                .observe(10, PadState { buttons: A, ..rest });
            shared.lock().unwrap().observe(15, rest);
            assert_forward(o, v, issued, &[A | B, B]);
            (v.unknown.release)(o);
        }
    }

    #[test]
    fn delayed_press_is_first_visible_at_its_poll() {
        unsafe {
            let (o, v, shared) = polled_object("8@0+60");
            let state = &mut (*o).data;
            let issued = new_reading(state.poll_at(Duration::ZERO, 20));
            let up = PadState::default();
            shared
                .lock()
                .unwrap()
                .observe(10, PadState { buttons: A, ..up });
            let down = state.poll_at(Duration::ZERO, 25);
            assert_eq!((down.timestamp, down.pad.buttons), (25, A | B));
            shared.lock().unwrap().observe(30, up);
            let np = std::ptr::null_mut();
            let mut out = np;
            assert_eq!((v.get_temporal_reading)(o, 20, np, &mut out), S_OK);
            assert_eq!((*(out as Reading)).data, (*(issued as Reading)).data);
            release_reading(out);
            assert_forward(o, v, issued, &[A | B, B]);
            (v.unknown.release)(o);
        }
    }

    #[test]
    fn readings_follow_the_script_and_the_history() {
        unsafe {
            let (o, v) = create();
            (*o).data = State::new(Script::parse("4@1+1,20@3"));
            let np = std::ptr::null_mut();
            let st = &(*o).data;
            // Drive the clock by hand: three polls at 0 s, 1.5 s and 2.5 s, then 3.1 s.
            let at = |s: f64, t| st.poll_at(Duration::from_secs_f64(s), t);
            let (e0, e1) = (at(0.0, 100), at(1.5, 200));
            assert_eq!((e0.pad.buttons, e1.pad.buttons), (0, A));
            assert_eq!(at(1.7, 250), e1, "no change, same reading");
            let e2 = at(2.5, 300);
            let e3 = at(3.1, 400);
            assert_eq!((e2.pad.buttons, e3.pad.buttons), (0, Y));
            assert_eq!(
                [e0.sequence, e1.sequence, e2.sequence, e3.sequence],
                [100, 200, 300, 400]
            );

            let mut out: *mut c_void = 8 as *mut c_void;
            assert_eq!((v.get_current_reading)(o, KIND_GAMEPAD, np, &mut out), S_OK);
            let cur = out;
            // The real clock is near 0 s: no press yet.
            assert_eq!(pad_buttons(cur), 0);
            // Temporal: the reading at or before time 250 is e1's; before everything is none.
            assert_eq!((v.get_temporal_reading)(o, 250, np, &mut out), S_OK);
            assert_eq!(pad_buttons(out), A);
            assert_eq!(release_reading(out), 0);
            assert_eq!(
                (v.get_temporal_reading)(o, 50, np, &mut out),
                GAMEINPUT_E_READING_NOT_FOUND
            );
            assert!(out.is_null());
            // Previous / next of the oldest reading reached by the history.
            let r0 = new_reading(e1);
            assert_eq!(
                (v.get_next_reading)(o, r0, KIND_GAMEPAD, np, &mut out),
                S_OK
            );
            assert_eq!(pad_buttons(out), 0);
            assert_eq!(release_reading(out), 0);
            assert_eq!(
                (v.get_previous_reading)(o, r0, KIND_GAMEPAD, np, &mut out),
                S_OK
            );
            assert_eq!(pad_buttons(out), 0);
            release_reading(out);
            assert_eq!(release_reading(r0), 0);
            let newest = new_reading(st.poll());
            assert_eq!(
                (v.get_next_reading)(o, newest, KIND_GAMEPAD, np, &mut out),
                GAMEINPUT_E_READING_NOT_FOUND
            );
            release_reading(newest);
            release_reading(cur);
            (v.unknown.release)(o);
        }
    }

    #[test]
    fn reading_objects_describe_themselves() {
        unsafe {
            let r = new_reading(Entry {
                sequence: 9,
                timestamp: 77,
                pad: PadState {
                    buttons: B,
                    ..Default::default()
                },
            });
            let slot = |n| {
                crate::xgameruntime::method::<unsafe extern "win64" fn(*mut c_void) -> u64>(r, n)
            };
            assert_eq!(slot(3)(r), KIND_GAMEPAD as u64);
            assert_eq!(slot(5)(r), 77);
            let seq: unsafe extern "win64" fn(*mut c_void, u32) -> u64 =
                crate::xgameruntime::method(r, 4);
            assert_eq!(seq(r, KIND_GAMEPAD), 9);
            assert_eq!(seq(r, 0x10), 0, "not a keyboard reading");
            let dev: unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) =
                crate::xgameruntime::method(r, 6);
            let mut d = std::ptr::null_mut();
            dev(r, &mut d);
            assert_eq!(d, device());
            assert_eq!(pad_buttons(r), B);
            // Kinds the pad does not have: no keys, no count.
            assert_eq!(slot(14)(r), 0);
            let state: unsafe extern "win64" fn(*mut c_void, *mut PadState) -> bool =
                crate::xgameruntime::method(r, 22);
            assert!(!state(r, std::ptr::null_mut()));
            // The object counts references.
            let add: unsafe extern "win64" fn(*mut c_void) -> u32 =
                crate::xgameruntime::method(r, 1);
            assert_eq!(add(r), 2);
            assert_eq!(release_reading(r), 1);
            assert_eq!(release_reading(r), 0);
        }
    }

    #[test]
    fn the_device_is_a_connected_gamepad() {
        unsafe {
            let d = device();
            assert_eq!(d, device(), "one device");
            let info: unsafe extern "win64" fn(*mut c_void) -> *const DeviceInfo =
                crate::xgameruntime::method(d, 3);
            let status: unsafe extern "win64" fn(*mut c_void) -> u32 =
                crate::xgameruntime::method(d, 4);
            let i = &*info(d);
            assert_eq!(i.size as usize, size_of::<DeviceInfo>());
            assert_eq!(i.supported_input, KIND_GAMEPAD);
            assert_eq!(i.rumble_motors, 3);
            assert_eq!(status(d), STATUS_CONNECTED);
            let rumble: unsafe extern "win64" fn(*mut c_void, *const f32) =
                crate::xgameruntime::method(d, 10);
            rumble(d, [0.5f32; 4].as_ptr());
            // A balanced AddRef / Release leaves the device alive.
            let add: unsafe extern "win64" fn(*mut c_void) -> u32 =
                crate::xgameruntime::method(d, 1);
            let rel: unsafe extern "win64" fn(*mut c_void) -> u32 =
                crate::xgameruntime::method(d, 2);
            add(d);
            rel(d);
            assert_eq!(status(d), STATUS_CONNECTED);
            let battery: unsafe extern "win64" fn(*mut c_void) -> HRESULT =
                crate::xgameruntime::method(d, 5);
            assert_eq!(battery(d), E_NOTIMPL);
        }
    }

    #[test]
    fn keyboard_buttons_press_the_pad() {
        let st = State::default();
        set_keyboard_buttons(A | UP);
        let held = st.poll_at(Duration::ZERO, 1);
        set_keyboard_buttons(0);
        assert_eq!(held.pad.buttons, A | UP);
        assert_eq!(st.poll_at(Duration::ZERO, 2).pad.buttons, 0);
    }

    #[test]
    fn a_key_held_while_the_host_has_the_keyboard_presses_nothing_until_let_go() {
        let mut swallowed = 0;
        // Not taken: as held.
        assert_eq!(keyboard_seen(&mut swallowed, A | UP, false), A | UP);
        // Taken (the host's menu opened): nothing, whatever is held.
        assert_eq!(keyboard_seen(&mut swallowed, A | UP, true), 0);
        assert_eq!(keyboard_seen(&mut swallowed, A | UP | B, true), 0);
        // Given back with B (Escape) and A still held: both stay released until let go.
        assert_eq!(keyboard_seen(&mut swallowed, A | B, false), 0);
        assert_eq!(keyboard_seen(&mut swallowed, A, false), 0, "B let go, A still held");
        assert_eq!(keyboard_seen(&mut swallowed, A | B, false), B, "B pressed again counts");
        assert_eq!(keyboard_seen(&mut swallowed, B, false), B);
        assert_eq!(keyboard_seen(&mut swallowed, A | B, false), A | B, "A let go and pressed again");
        assert_eq!(swallowed, 0);
    }

    #[test]
    fn readings_carry_no_keyboard_or_mouse_axes_while_the_host_has_them() {
        let mut st = State::default();
        st.kbm.lock().unwrap().keys = KeyAxes {
            left_x: 1.0,
            left_y: 0.0,
            left_trigger: 1.0,
            right_trigger: 1.0,
            ..KeyAxes::default()
        };
        st.kbm.lock().unwrap().mouse.add(-30.0, 0.0, 1_000_000);
        st.taken = || true;
        assert_eq!(st.poll_at(Duration::ZERO, 1_000_000).pad, PadState::default());
        st.taken = || false;
        let given_back = st.poll_at(Duration::ZERO, 1_000_000).pad;
        assert_eq!((given_back.left_x, given_back.left_trigger), (1.0, 1.0));
        assert!(given_back.right_x < 0.0);
    }

    #[test]
    fn readings_are_a_pad_at_rest_while_the_input_is_held() {
        // A scripted A from 0 s to 10 s, keys on the left stick and a trigger, the mouse.
        let mut st = State::new(Script::parse("4@0+10"));
        let axes = KeyAxes {
            left_x: 1.0,
            left_trigger: 1.0,
            ..KeyAxes::default()
        };
        st.kbm.lock().unwrap().keys = axes;
        st.kbm.lock().unwrap().mouse.add(-30.0, 0.0, 1_000_000);
        let free = st.poll_at(Duration::from_secs(1), 1_000_000);
        assert_eq!((free.pad.buttons, free.pad.left_x, free.pad.left_trigger), (A, 1.0, 1.0));
        assert!(free.pad.right_x < 0.0);
        // Held: at rest, one new reading, then the same one.
        st.held = || true;
        let held = st.poll_at(Duration::from_secs(2), 1_000_000);
        assert_eq!(held.pad, PadState::default());
        assert!(held.sequence > free.sequence);
        assert_eq!(st.poll_at(Duration::from_secs(3), 1_100_000), held);
        // Let go: what is held now counts again (the mouse has faded meanwhile).
        st.held = || false;
        let after = st.poll_at(Duration::from_secs(4), 2_000_000);
        assert_eq!((after.pad.buttons, after.pad.left_x, after.pad.left_trigger, after.pad.right_x), (A, 1.0, 1.0, 0.0));
        assert!(after.sequence > held.sequence);
    }

    #[test]
    fn the_input_hold_is_set_once_and_nothing_set_holds_nothing() {
        // A fresh state asks the global hold, which answers false until one is set.
        let st = State::new(Script::parse("8@0+10"));
        assert_eq!(st.poll_at(Duration::ZERO, 1).pad.buttons, B);
        // Never true here: other tests read the same global.
        assert!(set_input_held(|| false));
        assert!(!set_input_held(|| true), "the first one stays");
        assert!(!input_held());
        assert_eq!(st.poll_at(Duration::from_secs(1), 2).pad.buttons, B);
    }

    #[test]
    fn mouse_motion_decays_on_the_clock_not_per_poll() {
        let mut m = MouseStick::default();
        let t0 = 5_000_000;
        m.add(10.0, 0.0, t0);
        // 10 units at once: 10 / 0.06 s = 166.7 units/s, a sixth of full speed.
        let (x0, y0) = m.stick(t0, &Look::PLAIN);
        assert!((x0 - 1.0 / 6.0).abs() < 1e-4 && y0 == 0.0, "{x0} {y0}");
        // Polling does not change it: the same instant reads the same, any number of times.
        assert_eq!(m.stick(t0, &Look::PLAIN), (x0, y0));
        assert_eq!(m.stick(t0, &Look::PLAIN), (x0, y0));
        // One time constant later: 1/e of it; a second later: settled to exactly 0.
        let (x1, _) = m.stick(t0 + 60_000, &Look::PLAIN);
        assert!((x1 - x0 / std::f32::consts::E).abs() < 1e-4, "{x1}");
        assert_eq!(m.stick(t0 + 1_000_000, &Look::PLAIN), (0.0, 0.0));
        // Sensitivity scales; mouse down is stick down.
        let (x2, _) = m.stick(t0, &Look { sensitivity: 2.0, ..Look::PLAIN });
        assert!((x2 - 2.0 * x0).abs() < 1e-4);
        let mut down = MouseStick::default();
        down.add(0.0, 10.0, t0);
        let (_, y) = down.stick(t0, &Look::PLAIN);
        assert!(y < -0.16, "{y}");
        // A fast flick stays inside the unit circle, direction kept.
        let mut fast = MouseStick::default();
        fast.add(300.0, -400.0, t0);
        let (x, y) = fast.stick(t0, &Look::PLAIN);
        assert!((x - 0.6).abs() < 1e-4 && (y - 0.8).abs() < 1e-4, "{x} {y}");
        // A clock that reads earlier than the last movement does not grow the value.
        assert_eq!(m.stick(t0 - 1000, &Look::PLAIN), (x0, y0));
    }

    #[test]
    fn a_lifted_mouse_stick_clears_the_deadzone_and_stops() {
        let lift = Look { lift: 0.24, ..Look::PLAIN };
        let mut m = MouseStick::default();
        let t0 = 5_000_000;
        // 0.6 units: a deflection of 0.01, which the title's deadzone would swallow
        m.add(0.6, 0.0, t0);
        let (plain, _) = m.stick(t0, &Look::PLAIN);
        assert!((plain - 0.01).abs() < 1e-4, "{plain}");
        let (x, y) = m.stick(t0, &lift);
        assert!((x - (0.24 + 0.76 * 0.01)).abs() < 1e-4 && y == 0.0, "{x} {y}");
        // the direction is kept: up and to the left at 45 degrees
        let mut d = MouseStick::default();
        d.add(-3.0, -3.0, t0);
        let (x, y) = d.stick(t0, &lift);
        assert!((x + y).abs() < 1e-6 && x < 0.0 && x.hypot(y) > 0.24, "{x} {y}");
        // full speed stays at 1
        let mut f = MouseStick::default();
        f.add(500.0, 0.0, t0);
        assert_eq!(f.stick(t0, &lift), (1.0, 0.0));
        // no motion for 40 ms: 0 at once, where the plain stick still decays
        assert!(m.stick(t0 + 39_000, &lift).0 > 0.24);
        assert_eq!(m.stick(t0 + 40_000, &lift), (0.0, 0.0));
        assert!(f.stick(t0 + 40_000, &Look::PLAIN).0 > 0.0);
        // an inverted y: mouse down is stick up
        let mut v = MouseStick::default();
        v.add(0.0, 30.0, t0);
        assert!(v.stick(t0, &Look::PLAIN).1 < 0.0);
        assert!(v.stick(t0, &Look { invert_y: true, ..Look::PLAIN }).1 > 0.0);
    }

    #[test]
    fn the_look_switches_and_the_file() {
        let vars = |list: &'static [(&'static str, &'static str)]| {
            move |n: &str| list.iter().find(|(k, _)| *k == n).map(|(_, v)| v.to_string())
        };
        assert_eq!(Look::from(&vars(&[]), None), (Look::PLAIN, vec![]));
        let (l, notes) = Look::from(&vars(&[("NATIV64_MOUSE_DEADZONE", "0.24"), ("NATIV64_MOUSE_INVERT_Y", "1")]), None);
        assert_eq!((l.lift, l.invert_y, notes.len()), (0.24, true, 1));
        let (l, notes) = Look::from(&vars(&[("NATIV64_MOUSE_DEADZONE", "2"), ("NATIV64_MOUSE_SENSITIVITY", "x")]), None);
        assert_eq!((l, notes.len()), (Look::PLAIN, 2));
        let file = bindings::PcControls::from_ini(&bindings::parse_ini("sensitivity = 2\ninvert_y = 1\nwheel_invert = true")).0;
        let (l, _) = Look::from(&vars(&[]), Some(&file));
        assert_eq!(l, Look { sensitivity: 2.0, invert_y: true, wheel_invert: true, lift: 0.0 });
        // the switches win over the file
        let (l, _) = Look::from(&vars(&[("NATIV64_MOUSE_SENSITIVITY", "3"), ("NATIV64_MOUSE_INVERT_Y", "0")]), Some(&file));
        assert_eq!((l.sensitivity, l.invert_y), (3.0, false));
    }

    #[test]
    fn wheel_notches_are_taps_one_after_the_other() {
        let mut w = WheelTaps::default();
        let t = 1_000_000;
        assert_eq!(w.at(t), 0);
        w.add(2, t);
        assert_eq!(w.at(t), LEFT);
        assert_eq!(w.at(t + WHEEL_PRESS - 1), LEFT);
        assert_eq!(w.at(t + WHEEL_PRESS), 0, "released between taps");
        let second = t + WHEEL_PRESS + WHEEL_GAP;
        assert_eq!(w.at(second - 1), 0);
        assert_eq!(w.at(second), LEFT);
        assert_eq!(w.at(second + WHEEL_PRESS), 0);
        assert_eq!(w.at(second + 10 * WHEEL_PRESS), 0, "two notches, two taps");
        // toward the player is right; a turn back drops the notches still waiting
        let mut w = WheelTaps::default();
        w.add(-3, t);
        assert_eq!(w.at(t), RIGHT);
        w.add(1, t + 1);
        assert_eq!(w.pending, 1);
        assert_eq!(w.at(t + WHEEL_PRESS + WHEEL_GAP), LEFT);
        // a fast spin is capped
        let mut w = WheelTaps::default();
        w.add(50, t);
        assert_eq!(w.pending, WHEEL_QUEUE - 1);
    }

    #[test]
    fn readings_carry_wheel_taps_and_key_look() {
        let st = State::default();
        st.kbm.lock().unwrap().wheel.add(-1, 1_000_000);
        st.kbm.lock().unwrap().keys = KeyAxes { right_x: 1.0, ..KeyAxes::default() };
        st.kbm.lock().unwrap().mouse.add(-30.0, 0.0, 1_000_000);
        let e = st.poll_at(Duration::ZERO, 1_000_000);
        assert_eq!(e.pad.buttons, RIGHT);
        assert!((e.pad.right_x - 0.5).abs() < 1e-4, "keys and mouse add: {}", e.pad.right_x);
        assert_eq!(st.poll_at(Duration::ZERO, 1_000_000 + WHEEL_PRESS).pad.buttons, 0);
    }

    /// The stick integrated over time, sampled every `step` microseconds from `phase`.
    fn integral(m: &MouseStick, t0: u64, step: u64, phase: u64) -> f64 {
        (0..(1_000_000 / step))
            .map(|i| m.stick(t0 + phase + i * step, &Look::PLAIN).0 as f64 * step as f64 / 1e6)
            .sum()
    }

    #[test]
    fn mouse_turn_is_the_same_at_any_frame_rate() {
        // 20 units at 1000 units/s for full deflection: 0.02 stick-seconds of turn.
        let mut m = MouseStick::default();
        let t0 = 1_000_000;
        m.add(20.0, 0.0, t0);
        let fine = integral(&m, t0, 1000, 0);
        assert!((fine - 0.02).abs() < 0.001, "{fine}");
        // At 12 fps (83 ms) one frame catches it at a random phase; averaged over phases the
        // turn is the same.
        let phases = 83;
        let avg: f64 = (0..phases)
            .map(|p| integral(&m, t0, 83_000, p * 1000))
            .sum::<f64>()
            / phases as f64;
        assert!((avg - 0.02).abs() < 0.002, "{avg}");
        // At 60 fps it is close at every phase.
        for p in [0, 5_000, 11_000] {
            let at60 = integral(&m, t0, 16_667, p);
            assert!((at60 - 0.02).abs() < 0.004, "{at60}");
        }
    }

    #[test]
    fn keyboard_mouse_adds_to_js0_and_survives_a_silent_one() {
        let d = std::f32::consts::FRAC_1_SQRT_2;
        let kbm = PadState {
            left_x: d,
            left_y: d,
            right_trigger: 1.0,
            right_x: -0.5,
            ..PadState::default()
        };
        // js0 silent: the keyboard/mouse values as they are.
        assert_eq!(combine(PadState::default(), &kbm), kbm);
        // js0 moving: added, each axis clamped to its range.
        let js = PadState {
            buttons: A,
            left_x: 0.6,
            left_y: -0.2,
            right_trigger: 0.4,
            left_trigger: 0.3,
            right_x: -0.8,
            ..PadState::default()
        };
        let both = combine(js, &kbm);
        assert_eq!(both.buttons, A);
        assert_eq!((both.left_x, both.right_trigger, both.right_x), (1.0, 1.0, -1.0));
        assert!((both.left_y - (d - 0.2)).abs() < 1e-6);
        assert_eq!(both.left_trigger, 0.3);
        // No keyboard/mouse: js0 unchanged.
        assert_eq!(combine(js, &PadState::default()), js);
    }

    #[test]
    fn readings_carry_the_keyboard_and_mouse_axes() {
        let st = State::default();
        let e0 = st.poll_at(Duration::ZERO, 1_000_000);
        assert_eq!(e0.pad, PadState::default());
        st.kbm.lock().unwrap().keys = KeyAxes {
            left_x: 0.0,
            left_y: 1.0,
            left_trigger: 1.0,
            right_trigger: 0.0,
            ..KeyAxes::default()
        };
        st.kbm.lock().unwrap().mouse.add(-30.0, 0.0, 1_000_000);
        let e1 = st.poll_at(Duration::ZERO, 1_000_000);
        assert!(e1.sequence > e0.sequence);
        assert_eq!((e1.pad.left_y, e1.pad.left_trigger), (1.0, 1.0));
        assert!((e1.pad.right_x + 0.5).abs() < 1e-4, "{}", e1.pad.right_x);
        // The mouse stick fades out on its own; the keys hold until released.
        let e2 = st.poll_at(Duration::ZERO, 2_000_000);
        assert_eq!((e2.pad.right_x, e2.pad.left_y), (0.0, 1.0));
        st.kbm.lock().unwrap().keys = KeyAxes::default();
        assert_eq!(st.poll_at(Duration::ZERO, 2_100_000).pad, PadState::default());
        assert!(st.kbm.lock().unwrap().logged, "first use is logged");
    }

    #[test]
    fn releasing_the_mouse_zeroes_its_stick() {
        set_mouse_captured(true, "test");
        add_mouse_motion(50.0, 0.0);
        assert_ne!(KBM.lock().unwrap().mouse, MouseStick::default());
        set_mouse_captured(false, "test");
        assert_eq!(KBM.lock().unwrap().mouse, MouseStick::default());
    }

    type Seen = (u64, usize, usize, u32, u32);
    static SEEN: Mutex<Vec<Seen>> = Mutex::new(Vec::new());
    unsafe extern "win64" fn on_device(
        token: u64,
        ctx: *mut c_void,
        dev: *mut c_void,
        _t: u64,
        now: u32,
        before: u32,
    ) {
        SEEN.lock()
            .unwrap()
            .push((token, ctx as usize, dev as usize, now, before));
    }

    #[test]
    fn device_callbacks_enumerate_the_pad() {
        unsafe {
            let (o, v) = create();
            let np = std::ptr::null_mut();
            let cb = on_device as *const c_void;
            let seen = |ctx: usize| {
                SEEN.lock()
                    .unwrap()
                    .iter()
                    .filter(|e| e.1 == ctx)
                    .copied()
                    .collect::<Vec<_>>()
            };
            // Blocking enumeration: delivered before the call returns.
            let mut t = 0;
            assert_eq!(
                (v.register_device_callback)(
                    o,
                    np,
                    KIND_GAMEPAD,
                    0x3,
                    2,
                    0x111 as *mut c_void,
                    cb,
                    &mut t
                ),
                S_OK
            );
            assert_eq!(
                seen(0x111),
                vec![(t, 0x111, device() as usize, STATUS_CONNECTED, 0)]
            );
            // No enumeration, a keyboard-only filter, another device, a status filter that excludes
            // connected devices: nothing is delivered.
            for (kinds, status, enumeration, ctx) in [
                (KIND_GAMEPAD, 3, 0, 0x222),
                (0x10, 3, 2, 0x333),
                (KIND_GAMEPAD, 0, 2, 0x444),
            ] {
                assert_eq!(
                    (v.register_device_callback)(
                        o,
                        np,
                        kinds,
                        status,
                        enumeration,
                        ctx as *mut c_void,
                        cb,
                        std::ptr::null_mut()
                    ),
                    S_OK
                );
                assert!(seen(ctx).is_empty(), "{ctx:#x}");
            }
            assert_eq!(
                (v.register_device_callback)(
                    o,
                    0x99 as *mut c_void,
                    KIND_GAMEPAD,
                    3,
                    2,
                    0x555 as *mut c_void,
                    cb,
                    &mut t
                ),
                S_OK
            );
            assert!(seen(0x555).is_empty());
            // A NULL callback is refused.
            assert_eq!(
                (v.register_device_callback)(o, np, 1, 3, 2, np, std::ptr::null(), &mut t),
                E_INVALIDARG
            );
            // Asynchronous enumeration: delivered from another thread.
            assert_eq!(
                (v.register_device_callback)(
                    o,
                    np,
                    KIND_GAMEPAD,
                    3,
                    1,
                    0x666 as *mut c_void,
                    cb,
                    &mut t
                ),
                S_OK
            );
            for _ in 0..200 {
                if !seen(0x666).is_empty() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            assert_eq!(seen(0x666).len(), 1);
            (v.unknown.release)(o);
        }
    }

    #[test]
    fn lookups_and_dispatchers() {
        unsafe {
            let (o, v) = create();
            let np = std::ptr::null_mut();
            let mut out: *mut c_void = 8 as *mut c_void;
            let r = 16 as *mut c_void;
            // Not the pad's kind, or a device that is not ours.
            assert_eq!(
                (v.get_current_reading)(o, 0x10, np, &mut out),
                GAMEINPUT_E_READING_NOT_FOUND
            );
            assert!(out.is_null());
            assert_eq!(
                (v.get_current_reading)(o, KIND_GAMEPAD, r, &mut out),
                E_INVALIDARG
            );
            assert_eq!((v.get_next_reading)(o, np, 1, np, &mut out), E_INVALIDARG);
            // NULL out pointers are tolerated.
            assert_eq!(
                (v.get_current_reading)(o, 0x10, np, std::ptr::null_mut()),
                GAMEINPUT_E_READING_NOT_FOUND
            );
            assert_eq!((v.create_dispatcher)(o, &mut out), E_NOTIMPL);
            assert_eq!((v.create_aggregate_device)(o, 1, &mut out), E_NOTIMPL);
            assert_eq!(
                (v.find_device_from_id)(o, r, &mut out),
                GAMEINPUT_E_DEVICE_NOT_FOUND
            );
            assert_eq!((v.find_device_from_id)(o, np, &mut out), E_INVALIDARG);
            assert_eq!((v.enable_oem_device_support)(o, 1, 2, 3, 4), S_OK);
            (v.set_focus_policy)(o, 1);
            (v.unknown.release)(o);
        }
    }

    #[test]
    fn timestamp_is_monotonic() {
        unsafe {
            let (o, v) = create();
            let a = (v.get_current_timestamp)(o);
            std::thread::sleep(std::time::Duration::from_millis(2));
            let b = (v.get_current_timestamp)(o);
            assert!(b >= a + 1500, "{a} {b}");
            (v.unknown.release)(o);
        }
    }

    #[test]
    fn callbacks_get_tokens() {
        unsafe {
            let (o, v) = create();
            let np = std::ptr::null_mut();
            let (mut t1, mut t2, mut t3) = (0u64, 0u64, 0u64);
            let cb = 0x1234 as *const c_void;
            assert_eq!(
                (v.register_device_callback)(o, np, 1, 3, 0, np, cb, &mut t1),
                S_OK
            );
            assert_eq!(
                (v.register_reading_callback)(o, np, 1, 0.0, np, cb, &mut t2),
                S_OK
            );
            assert_eq!(
                (v.register_guide_button_callback)(o, np, np, cb, &mut t3),
                S_OK
            );
            assert_eq!(
                (v.register_keyboard_layout_callback)(o, np, np, cb, std::ptr::null_mut()),
                S_OK
            );
            assert!(t1 != 0 && t2 != t1 && t3 != t2);
            assert_eq!(registrations(o).len(), 4);
            assert_eq!(registrations(o)[0].kind, Kind::Device);
            (v.stop_callback)(o, t1);
            assert_eq!((v.unregister_callback)(o, t2, 1000), 1);
            assert_eq!((v.unregister_callback)(o, 999, 0), 1);
            assert_eq!(registrations(o).len(), 2);
            (v.unknown.release)(o);
        }
    }

    #[test]
    fn concurrent_refcount() {
        unsafe {
            let (o, v) = create();
            let p = o as usize;
            let hs: Vec<_> = (0..4)
                .map(|_| {
                    std::thread::spawn(move || {
                        let o = p as *mut Object;
                        let v = &**(o as *const *const Vtbl);
                        for _ in 0..1000 {
                            (v.unknown.add_ref)(o);
                            (v.unknown.release)(o);
                        }
                    })
                })
                .collect();
            for h in hs {
                h.join().unwrap();
            }
            assert_eq!((*o).ref_count(), 1);
            assert_eq!((v.unknown.release)(o), 0);
        }
    }
}
