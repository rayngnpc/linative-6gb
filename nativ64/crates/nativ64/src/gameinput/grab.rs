//! The input of a Lua script: [`grab`] takes the input from the title.
//!
//! While a grab is on, the title reads a pad at rest ([`super::input_held`]) and gets no mouse
//! motion. The script reads the real input with [`take_tick`] once per script tick and with
//! [`take_mouse`]. The pad values come from the host pad only. The keys come as evdev codes
//! from the window backend ([`super::set_keys_held`]), so a key of the key map does not press a
//! pad button for the script. A grab ends when nothing renews it for [`LEASE`]: the title gets
//! its input back also when the script engine stops ticking.
//!
//! While a menu of the host is open (the renderer's F10 menu or the Cheats page), the script
//! reads nothing, and presses and mouse motion of that time are dropped. Keys that the host
//! keeps (F10, F11) never reach the window backend's key list, so they work as before.
//! Without a grab, only the list of held keys is kept: one copy for each key event.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard};
use std::time::Duration;

use super::padmenu::Menu;
use super::{host, now_micros, PadState};

/// A grab ends when the script engine does not renew it for this long. The engine renews it
/// in each script tick, once per frame. When the ticks stop (a pause menu, a loading screen),
/// the title gets the input back until the next tick.
pub const LEASE: Duration = Duration::from_millis(500);

/// The end of the grab in microseconds of [`now_micros`]. 0: no grab.
static UNTIL: AtomicU64 = AtomicU64::new(0);

/// The device that the player used last, as its `u8` value. 0: not known yet.
static LAST_DEVICE: AtomicU8 = AtomicU8::new(0);

/// A device of the player.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Device {
    /// The keyboard or the mouse: a key press or mouse motion.
    Keys = 1,
    /// The host pad: a button press or a stick or trigger moved.
    Pad = 2,
}

/// The player used `device` now.
pub(super) fn used(device: Device) {
    LAST_DEVICE.store(device as u8, Ordering::Relaxed);
}

/// The device that the player used last, with or without a grab; `None` before any use.
pub fn last_device() -> Option<Device> {
    match LAST_DEVICE.load(Ordering::Relaxed) {
        1 => Some(Device::Keys),
        2 => Some(Device::Pad),
        _ => None,
    }
}

/// What the script reads, from tick to tick.
#[derive(Default)]
struct Taken {
    /// The keys and mouse buttons held now (evdev codes).
    keys: Vec<u32>,
    /// The keys and mouse buttons pressed since the last tick, also when let go again.
    pressed: Vec<u32>,
    /// The host pad, with a latch of its own for the presses since the last tick.
    cursor: Option<host::Cursor>,
    /// Mouse motion in device units, and wheel notches, since the last [`take_mouse`].
    motion: (f64, f64),
    wheel: i32,
}

static TAKEN: LazyLock<Mutex<Taken>> = LazyLock::new(Mutex::default);

fn taken() -> MutexGuard<'static, Taken> {
    TAKEN.lock().unwrap_or_else(|e| e.into_inner())
}

/// What the script reads in one tick: the keys by evdev code, the host pad's buttons
/// ([`super::A`] and the other bits), its sticks (x right, y up, -1 to 1) and its triggers
/// (0 to 1). `pressed` and `buttons_pressed` hold the presses since the last tick.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tick {
    pub keys: Vec<u32>,
    pub pressed: Vec<u32>,
    pub buttons: u32,
    pub buttons_pressed: u32,
    pub left: (f32, f32),
    pub right: (f32, f32),
    pub triggers: (f32, f32),
}

/// Whether a grab that ends at `until` holds at `now` (both in microseconds).
fn holds(until: u64, now: u64) -> bool {
    until != 0 && now < until
}

fn lease_end() -> u64 {
    now_micros() + LEASE.as_micros() as u64
}

/// Takes the input from the title (`true`) or gives it back (`false`). A new grab starts with
/// no presses and no mouse motion.
pub fn grab(on: bool) {
    let mut t = taken();
    if on && !grabbed() {
        t.pressed.clear();
        t.motion = (0.0, 0.0);
        t.wheel = 0;
        // The pad's presses before the grab are not the script's.
        t.cursor.get_or_insert_with(host::Cursor::subscribe).drain(&[None; 32]);
    }
    UNTIL.store(if on { lease_end() } else { 0 }, Ordering::Release);
}

/// Extends a grab by [`LEASE`]. Without a grab it does nothing.
pub fn renew() {
    let _ = UNTIL.try_update(Ordering::AcqRel, Ordering::Acquire, |u| (u != 0).then(lease_end));
}

/// Whether a grab holds the input now.
pub fn grabbed() -> bool {
    holds(UNTIL.load(Ordering::Acquire), now_micros())
}

/// Whether a menu of the host is open: the renderer's F10 menu or a page that took the
/// keyboard ([`super::set_keyboard_taken`]).
fn menu_open() -> bool {
    super::keyboard_taken() || super::padmenu::Global.is_open()
}

/// The keys and mouse buttons held now, from the window backend.
pub(super) fn keys(held: &[u32], mouse: &[u32]) {
    let live = grabbed() && !menu_open();
    let mut t = taken();
    let now: Vec<u32> = held.iter().chain(mouse).copied().collect();
    if now.iter().any(|c| !t.keys.contains(c)) {
        used(Device::Keys);
    }
    if live {
        let new: Vec<u32> = now.iter().copied().filter(|c| !t.keys.contains(c) && !t.pressed.contains(c)).collect();
        t.pressed.extend(new);
    }
    t.keys = now;
}

/// Mouse motion in device units, while the backend has the pointer captured.
pub(super) fn motion(dx: f64, dy: f64) {
    if dx != 0.0 || dy != 0.0 {
        used(Device::Keys);
    }
    if grabbed() && !menu_open() {
        let mut t = taken();
        t.motion.0 += dx;
        t.motion.1 += dy;
    }
}

/// Mouse wheel notches, positive away from the player.
pub(super) fn wheel(steps: i32) {
    if grabbed() && !menu_open() {
        let mut t = taken();
        t.wheel = t.wheel.saturating_add(steps);
    }
}

impl Taken {
    /// The tick of `pad` with the pad presses `rises`. The key presses start again. `live`
    /// false (no grab, or a menu is open) gives a tick with nothing.
    fn tick(&mut self, pad: PadState, rises: u32, live: bool) -> Tick {
        let pressed = std::mem::take(&mut self.pressed);
        if !live {
            return Tick::default();
        }
        Tick {
            keys: self.keys.clone(),
            pressed,
            buttons: pad.buttons,
            buttons_pressed: rises,
            left: (pad.left_x, pad.left_y),
            right: (pad.right_x, pad.right_y),
            triggers: (pad.left_trigger, pad.right_trigger),
        }
    }
}

/// The input of one script tick. Call it once per tick: the presses start again.
pub fn take_tick() -> Tick {
    let live = grabbed() && !menu_open();
    let mut t = taken();
    let (pad, rises) = t.cursor.get_or_insert_with(host::Cursor::subscribe).drain(&[None; 32]);
    t.tick(pad, rises, live)
}

/// The mouse motion (device units, x right, y down) and the wheel notches since the last call.
pub fn take_mouse() -> (f64, f64, i32) {
    let mut t = taken();
    let (x, y) = std::mem::take(&mut t.motion);
    (x, y, std::mem::take(&mut t.wheel))
}

/// Whether the mouse look is inverted (left and right, up and down) when the title inverts the
/// right stick by `stick`. With [`super::mnk`] on, the mouse turns the camera directly and only
/// the mouse setting counts. Else the mouse moves the right stick, and the title inverts it too.
pub fn mouse_inverted(stick: (bool, bool)) -> (bool, bool) {
    if super::mnk::enabled() {
        (false, super::mnk::invert_y())
    } else {
        (stick.0, stick.1 != super::look().invert_y)
    }
}

/// A control that a script names: keys (two for a generic Shift, Ctrl or Alt), or a pad button.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Control {
    Keys(Vec<u32>),
    Button(u32),
}

/// The prefix of a pad button's name: `pad.A`, `pad.LeftShoulder`, `pad.Up`.
pub const PAD_PREFIX: &str = "pad.";

/// The control of `name`: `pad.` and a button of [`super::pad::BUTTON_CONTROLS`] (any case),
/// or a key name of [`super::bindings::parse_key`].
pub fn control(name: &str) -> Option<Control> {
    match name.strip_prefix(PAD_PREFIX) {
        Some(button) => super::pad::BUTTON_CONTROLS.iter()
            .find(|(_, c)| format!("{c:?}").eq_ignore_ascii_case(button.trim()))
            .map(|&(bit, _)| Control::Button(bit)),
        None => super::bindings::parse_key(name).map(Control::Keys),
    }
}

impl Tick {
    /// Whether `control` is held in this tick.
    pub fn down(&self, control: &Control) -> bool {
        match control {
            Control::Keys(codes) => codes.iter().any(|c| self.keys.contains(c)),
            Control::Button(bit) => self.buttons & bit != 0,
        }
    }

    /// Whether `control` was pressed since the last tick.
    pub fn pressed(&self, control: &Control) -> bool {
        match control {
            Control::Keys(codes) => codes.iter().any(|c| self.pressed.contains(c)),
            Control::Button(bit) => self.buttons_pressed & bit != 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gameinput::{A, LEFT_SHOULDER, UP};

    #[test]
    fn the_last_device_is_the_last_one_used() {
        used(Device::Pad);
        assert_eq!(last_device(), Some(Device::Pad));
        used(Device::Keys);
        assert_eq!(last_device(), Some(Device::Keys));
    }

    #[test]
    fn a_grab_holds_until_its_lease_ends_and_zero_is_no_grab() {
        assert!(!holds(0, 5));
        assert!(holds(10, 5));
        assert!(!holds(10, 10), "the lease is over");
    }

    #[test]
    fn a_short_key_press_counts_once_and_a_closed_tick_gives_nothing() {
        let mut t = Taken { keys: vec![17], pressed: vec![57], ..Taken::default() };
        // Space (57) was pressed and let go between two ticks; W (17) is held.
        let tick = t.tick(PadState::default(), 0, true);
        assert_eq!((tick.keys.as_slice(), tick.pressed.as_slice()), (&[17][..], &[57][..]));
        assert!(tick.pressed(&control("SPACE").unwrap()) && !tick.down(&control("SPACE").unwrap()));
        assert!(tick.down(&control("w").unwrap()));
        assert!(t.tick(PadState::default(), 0, true).pressed.is_empty(), "a press counts in one tick");
        t.pressed.push(57);
        assert_eq!(t.tick(PadState { buttons: A, ..PadState::default() }, A, false), Tick::default());
        assert!(t.pressed.is_empty(), "a press in a menu is dropped");
    }

    #[test]
    fn pad_values_stay_apart_from_keys() {
        let mut t = Taken { keys: vec![57], ..Taken::default() };
        let pad = PadState { buttons: UP, left_x: 0.5, left_y: -1.0, right_trigger: 0.25, ..PadState::default() };
        let tick = t.tick(pad, A, true);
        assert_eq!((tick.left, tick.triggers), ((0.5, -1.0), (0.0, 0.25)));
        assert!(tick.down(&control("pad.up").unwrap()) && tick.pressed(&control("pad.A").unwrap()));
        // Space is a key here, not the pad's A of a key map.
        assert!(!tick.down(&control("pad.A").unwrap()) && tick.down(&control("SPACE").unwrap()));
        assert_eq!(control("pad.LeftShoulder"), Some(Control::Button(LEFT_SHOULDER)));
        assert_eq!(control("LCTRL"), Some(Control::Keys(vec![29])));
        assert_eq!(control("pad.Turbo"), None);
        assert_eq!(control("NoSuchKey"), None);
    }
}
