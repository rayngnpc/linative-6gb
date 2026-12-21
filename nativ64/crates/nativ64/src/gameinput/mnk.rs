//! Mouse and keyboard as one gamepad, Darner's way, for a title whose patches turn it on
//! ([`enable`]; off otherwise, and nothing here runs).
//!
//! Copied and adapted from the larp fork (`crates/larp-hle/src/modules/gameinput/mnk.rs`, which
//! ported it from Darner, GPL-3.0, TrustNo1, release v2026.12.04.01):
//! - the mouse turns the title's camera 1:1: a patch of the title's takes the raw motion with
//!   [`camera_pull`] (radians per count: [`sensitivity`], `[` and `]` a step of
//!   15% down and up while captured, logged, not saved);
//! - the mouse buttons by seat: on foot, as a passenger and flying, left RT (fire), right LT
//!   (aim); driving, left RB, right LB; middle R3 everywhere;
//! - the keys: Darner's stand-in table (WASD move, I/J/K/L look, Z / C triggers, Space and
//!   Enter A, R and Backspace B, X, Y, Q / E shoulders, F and Shift L3, H and Ctrl R3, Tab View,
//!   Escape Menu, the arrows the d-pad) plus `bindings.ini` (Darner's format, [`parse`]): a key
//!   the file binds drives only what the file says; `bindings_only`: the file's keys alone.
//!   Driving, forward/back are gas/brake; interact sounds the horn. On foot the built-in
//!   map taps A while Shift and a movement key are held; SprintMode selects other policies.
//! - the weapon wheel: while it is open the mouse pushes the right stick toward where it moves
//!   (`wheel_sensitivity`), and the camera gets no motion.
//!
//! What differs from larp: the window's side is Wayland's (`nativ64-gpu`'s `wsi/wayland.rs`):
//! key codes are evdev codes, which are places on the keyboard, so letters are read by place as
//! Darner does without asking the layout; the mouse's counts are the relative pointer's
//! unaccelerated motion; capture is the window's pointer lock. There is no F6: F11 lets the
//! mouse go (as without this mode) and a click takes it back. While the title shows a menu,
//! pause or map ([`in_menu`]), or the host's own menu has the keyboard, the window lets the
//! mouse go and takes it back when it closes, unless F11 let it go. Keys held when the host's
//! menu closes stay released until let go. Seat, menus and the wheel come from the title's
//! patch through [`Title`].

use super::bindings::{host_key, parse_key, PcControls, SprintMode, BTN_EXTRA, BTN_LEFT, BTN_MIDDLE, BTN_RIGHT, BTN_SIDE};
use super::{PadState, A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_THUMB, MENU, RIGHT, RIGHT_SHOULDER, RIGHT_THUMB, UP, VIEW, X, Y};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

pub const DEFAULT_MOUSE_SENS: f32 = 0.0015;
pub const MIN_MOUSE_SENS: f32 = 0.00005;
pub const MAX_MOUSE_SENS: f32 = 0.05;
pub const DEFAULT_WHEEL_SENS: f32 = 0.008;
const WHEEL_DEADZONE: f32 = 0.28;
/// `[` and `]`: the sensitivity a step down and up.
pub const KEY_SENS_DOWN: u32 = 26;
pub const KEY_SENS_UP: u32 = 27;

/// The player's vehicle seat, from the title.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Seat {
    #[default]
    None,
    Driver,
    AircraftPilot,
    Passenger,
}

/// Value-only snapshot from the title's camera thread. No guest pointers leave it.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub enum Title {
    #[default]
    Menu,
    Playing {
        seat: Seat,
        wheel: bool,
    },
}

/// The mode's settings (the title's patch reads them from its switches).
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// The mouse turns the camera (else the patch is not placed and the camera stays the pad's).
    pub native_mouse: bool,
    /// Radians per count.
    pub sensitivity: f32,
    pub wheel_sensitivity: f32,
    /// Mouse up looks down.
    pub invert_y: bool,
    /// The bindings file's keys alone.
    pub bindings_only: bool,
    /// Where the bindings come from, and their text.
    pub bindings_from: String,
    pub bindings: String,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            native_mouse: true,
            sensitivity: DEFAULT_MOUSE_SENS,
            wheel_sensitivity: DEFAULT_WHEEL_SENS,
            invert_y: false,
            bindings_only: false,
            bindings_from: "Darner's defaults".into(),
            bindings: DEFAULT_BINDINGS.into(),
        }
    }
}

struct Mode {
    config: Config,
    bindings: Bindings,
}

static MODE: OnceLock<Mode> = OnceLock::new();

fn mode() -> Option<&'static Mode> {
    MODE.get()
}

/// Turns the mode on (once; false if it is on already). The bindings that do not parse are
/// logged and Darner's own used.
pub fn enable(mut config: Config) -> bool {
    let bindings = if let Some(pc) = super::bindings::pc() {
        config.bindings_from = "PC controls".into();
        if std::env::var_os("NATIV64_MOUSE_INVERT_Y").is_none() {
            config.invert_y = pc.invert_y.unwrap_or(false);
        }
        Bindings::pc(pc)
    } else {
        let mut b = match parse(&config.bindings) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("nativ64: mouse and keyboard: {}: a binding is wrong ({e}), Darner's defaults used", config.bindings_from);
                parse(DEFAULT_BINDINGS).expect("Darner's defaults parse")
            }
        };
        if !config.bindings_only {
            b.add_fallback();
        }
        b
    };
    SENS_BITS.store(config.sensitivity.clamp(MIN_MOUSE_SENS, MAX_MOUSE_SENS).to_bits(), Ordering::Relaxed);
    eprintln!(
        "nativ64: mouse and keyboard (Darner's): bindings from {} ({} buttons{}), mouse camera {}, {:.5} rad per count; F11 lets the mouse go, a click takes it back, [ and ] sensitivity",
        config.bindings_from,
        bindings.buttons.len(),
        if config.bindings_only { ", the file's keys only" } else { "" },
        if config.native_mouse { "on" } else { "off" },
        config.sensitivity
    );
    MODE.set(Mode { config, bindings }).is_ok()
}

/// Whether the mode is on.
pub fn enabled() -> bool {
    MODE.get().is_some()
}

/// The keys the bindings give each control, for prompts that name keys (larp's
/// `prompt_keys`); `None` while the mode is off.
pub fn bound_keys() -> Option<Vec<(super::pad::PadControl, Vec<u32>)>> {
    mode().map(|m| m.bindings.prompt_keys())
}

/// Whether the mouse turns the camera.
pub fn native_mouse() -> bool {
    mode().is_some_and(|m| m.config.native_mouse)
}

static SENS_BITS: AtomicU32 = AtomicU32::new(0);

/// Radians per count, now.
pub fn sensitivity() -> f32 {
    f32::from_bits(SENS_BITS.load(Ordering::Relaxed))
}

pub fn invert_y() -> bool {
    mode().is_some_and(|m| m.config.invert_y)
}

/// The sensitivity times `factor` (`[`, `]`), within its bounds; logged.
pub fn adjust_sensitivity(factor: f32) -> f32 {
    let next = (sensitivity() * factor).clamp(MIN_MOUSE_SENS, MAX_MOUSE_SENS);
    SENS_BITS.store(next.to_bits(), Ordering::Relaxed);
    eprintln!("nativ64: mouse and keyboard: mouse sensitivity now {next:.5} rad per count");
    next
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------------------
// Keys: Darner's stand-in table and `bindings.ini`.
// ---------------------------------------------------------------------------

// evdev codes (places on the keyboard).
const KEY_ESC: u32 = 1;
const KEY_TAB: u32 = 15;
const KEY_ENTER: u32 = 28;
const KEY_BACKSPACE: u32 = 14;
const KEY_SPACE: u32 = 57;
const KEY_UP: u32 = 103;
const KEY_DOWN: u32 = 108;
const KEY_LEFT: u32 = 105;
const KEY_RIGHT: u32 = 106;
const KEY_LSHIFT: u32 = 42;
const KEY_RSHIFT: u32 = 54;
const KEY_LCTRL: u32 = 29;
const KEY_RCTRL: u32 = 97;
const KEY_Q: u32 = 16;
const KEY_W: u32 = 17;
const KEY_E: u32 = 18;
const KEY_R: u32 = 19;
const KEY_Y: u32 = 21;
const KEY_I: u32 = 23;
const KEY_A: u32 = 30;
const KEY_S: u32 = 31;
const KEY_D: u32 = 32;
const KEY_F: u32 = 33;
const KEY_H: u32 = 35;
const KEY_J: u32 = 36;
const KEY_K: u32 = 37;
const KEY_L: u32 = 38;
const KEY_Z: u32 = 44;
const KEY_X: u32 = 45;
const KEY_C: u32 = 46;

/// The stand-in pad's keys (Darner's table): key, button.
const FALLBACK_BUTTONS: [(u32, u32); 20] = [
    (KEY_ESC, MENU),
    (KEY_TAB, VIEW),
    (KEY_ENTER, A),
    (KEY_BACKSPACE, B),
    (KEY_X, X),
    (KEY_Y, Y),
    (KEY_UP, UP),
    (KEY_DOWN, DOWN),
    (KEY_LEFT, LEFT),
    (KEY_RIGHT, RIGHT),
    (KEY_Q, LEFT_SHOULDER),
    (KEY_E, RIGHT_SHOULDER),
    (KEY_F, LEFT_THUMB),
    (KEY_H, RIGHT_THUMB),
    (KEY_SPACE, A),
    (KEY_R, B),
    (KEY_LSHIFT, LEFT_THUMB),
    (KEY_RSHIFT, LEFT_THUMB),
    (KEY_LCTRL, RIGHT_THUMB),
    (KEY_RCTRL, RIGHT_THUMB),
];
const KEY_LT: u32 = KEY_Z;
const KEY_RT: u32 = KEY_C;

pub const BUTTON_NAMES: &[(&str, u32)] = &[
    ("A", A),
    ("B", B),
    ("X", X),
    ("Y", Y),
    ("LB", LEFT_SHOULDER),
    ("RB", RIGHT_SHOULDER),
    ("LS", LEFT_THUMB),
    ("RS", RIGHT_THUMB),
    ("Menu", MENU),
    ("View", VIEW),
    ("DpadUp", UP),
    ("DpadDown", DOWN),
    ("DpadLeft", LEFT),
    ("DpadRight", RIGHT),
];
/// The triggers, the left stick's four ways, the right stick's.
pub const AXES: [&str; 10] = ["LT", "RT", "MoveLeft", "MoveRight", "MoveDown", "MoveUp", "LookLeft", "LookRight", "LookDown", "LookUp"];

/// Darner's own `bindings.ini`, for when none is named.
pub const DEFAULT_BINDINGS: &str = "\
Sensitivity = 0.135
MoveUp = W
MoveDown = S
MoveLeft = A
MoveRight = D
RT = Mouse1
LT = Mouse2
SprintMode = TapA
Sprint = Shift
A = Enter
Interact = E
B = R, Backspace
X = Space
Y = F
LB = Tab
RB = Q
LS = Ctrl
RS = Mouse3
Menu = Esc
View = V
DpadUp = Up
DpadDown = Down
DpadLeft = Left
DpadRight = Right
";

/// Parsed bindings: (key, button) pairs and the keys of each of [`AXES`]. Keys are evdev
/// codes; the mouse buttons a file names are kept (the seat's rule drives the mouse, so they
/// press nothing here, as in Darner).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Bindings {
    pub buttons: Vec<(u32, u32)>,
    pub axes: [Vec<u32>; 10],
    rebound_mouse: Vec<super::pad::PadControl>,
    sprint: Vec<u32>,
    sprint_mode: Option<SprintMode>,
    interact: Vec<u32>,
    normalize: bool,
}

/// Darner's key names: [`parse_key`]'s, and `WheelUp` / `WheelDown` (accepted, never held).
fn key(name: &str) -> Option<Vec<u32>> {
    match name.trim().to_ascii_uppercase().as_str() {
        "WHEELUP" | "WHEELDOWN" => Some(Vec::new()),
        _ => parse_key(name),
    }
}

/// A `bindings.ini`: `Output = key[, key...]` lines, `#` comments; `Sensitivity` (the old stick
/// mode's) left out. The first wrong line is the error.
pub fn parse(file: &str) -> Result<Bindings, String> {
    let mut b = Bindings::default();
    for (i, line) in file.trim_start_matches('\u{FEFF}').lines().enumerate() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let err = || format!("line {}: {}", i + 1, line);
        let (out, input) = line.split_once('=').ok_or_else(err)?;
        let out = out.trim();
        if out.eq_ignore_ascii_case("Sensitivity") {
            continue;
        }
        if out.eq_ignore_ascii_case("SprintMode") {
            b.sprint_mode = Some(SprintMode::parse(input).ok_or_else(err)?);
            continue;
        }
        let keys: Vec<u32> = input
            .split(',')
            .map(|k| key(k).ok_or_else(err))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .flatten()
            .filter(|&key| !host_key(key))
            .collect();
        if out.eq_ignore_ascii_case("Sprint") {
            b.sprint = keys;
            continue;
        }
        if out.eq_ignore_ascii_case("Interact") {
            b.interact = keys.clone();
            b.buttons.extend(keys.into_iter().map(|k| (k, RIGHT)));
            continue;
        }
        if let Some((_, bit)) = BUTTON_NAMES.iter().find(|(name, _)| name.eq_ignore_ascii_case(out)) {
            b.buttons.extend(keys.into_iter().map(|k| (k, *bit)));
        } else {
            let index = AXES.iter().position(|s| s.eq_ignore_ascii_case(out)).ok_or_else(err)?;
            b.axes[index].extend(keys);
        }
    }
    if b.sprint.is_empty() && b.sprint_mode.is_some() {
        b.sprint = vec![KEY_LSHIFT, KEY_RSHIFT];
    }
    if b.sprint_mode.is_none() {
        b.buttons.extend(b.sprint.iter().map(|&k| (k, A)));
    } else {
        b.buttons.retain(|(k, bit)| *bit != A || !b.sprint.contains(k));
    }
    // Record explicit assignments before adding stand-in keys.
    use super::pad::PadControl as C;
    if !b.axes[0].is_empty() { b.rebound_mouse.push(C::LeftTrigger); }
    if !b.axes[1].is_empty() { b.rebound_mouse.push(C::RightTrigger); }
    if b.buttons.iter().any(|&(_, bit)| bit == RIGHT_THUMB) { b.rebound_mouse.push(C::RightStick); }
    Ok(b)
}

impl Bindings {
    fn pc(pc: &PcControls) -> Self {
        let mut buttons = pc.buttons.clone();
        if pc.sprint_mode.is_some() {
            buttons.retain(|(c, bit)| *bit != A || !pc.sprint.contains(c));
        }
        for pair in [(BTN_SIDE, LEFT_SHOULDER), (BTN_EXTRA, RIGHT_SHOULDER)] {
            if !buttons.contains(&pair) { buttons.push(pair); }
        }
        Self {
            buttons,
            rebound_mouse: pc.rebound_mouse.clone(),
            axes: [
                pc.left_trigger.clone(),
                pc.right_trigger.clone(),
                pc.move_left.clone(),
                pc.move_right.clone(),
                pc.move_down.clone(),
                pc.move_up.clone(),
                pc.look_left.clone(),
                pc.look_right.clone(),
                pc.look_down.clone(),
                pc.look_up.clone(),
            ],
            sprint: pc.sprint.clone(),
            sprint_mode: pc.sprint_mode,
            interact: pc.interact.clone(),
            normalize: true,
        }
    }

    fn prompt_keys(&self) -> Vec<(super::pad::PadControl, Vec<u32>)> {
        let mut keys = super::pad::darner_keys(&self.buttons, &self.axes);
        super::pad::mouse_prompts(&mut keys, &self.rebound_mouse, false);
        keys
    }

    fn add_fallback(&mut self) {
        let bound =
            |k| self.buttons.iter().any(|&(code, _)| code == k) || self.sprint.contains(&k) || self.axes.iter().any(|v| v.contains(&k));
        let buttons: Vec<_> = FALLBACK_BUTTONS.iter().copied().filter(|&(k, _)| !bound(k)).collect();
        let axes = [KEY_LT, KEY_RT, KEY_A, KEY_D, KEY_S, KEY_W, KEY_J, KEY_L, KEY_K, KEY_I];
        let extra: Vec<_> = axes.into_iter().enumerate().filter(|&(i, k)| self.axes[i].is_empty() && !bound(k)).collect();
        self.buttons.extend(buttons);
        for (i, k) in extra {
            self.axes[i].push(k);
        }
    }

    fn pad(&self, keys: &[u32], title: Title, now: u64, since: &mut Option<u64>) -> PadState {
        let driving = matches!(title, Title::Playing { seat: Seat::Driver, .. });
        let held = |v: &[u32]| v.iter().any(|key| keys.contains(key));
        // Seat rules supply the primary fire/aim buttons. Do not let the built-in
        // axis bindings add those triggers back for drivers or an open wheel.
        let axis =
            |i: usize| f32::from(self.axes[i].iter().any(|k| keys.contains(k) && !matches!((i, *k), (0, BTN_RIGHT) | (1, BTN_LEFT))));
        let mut p = PadState {
            left_x: axis(3) - axis(2),
            left_y: axis(5) - axis(4),
            right_x: axis(7) - axis(6),
            right_y: axis(9) - axis(8),
            left_trigger: axis(0),
            right_trigger: axis(1),
            ..Default::default()
        };
        for &(key, bit) in &self.buttons {
            if !keys.contains(&key) {
                continue;
            }
            if driving && bit == A && self.sprint.contains(&key) {
                continue;
            }
            p.buttons |= if driving && bit == RIGHT && self.interact.contains(&key) { LEFT_THUMB } else { bit };
        }
        if driving {
            p.left_y = 0.;
            p.right_trigger = p.right_trigger.max(axis(5));
            p.left_trigger = p.left_trigger.max(axis(4));
        }
        if self.normalize {
            for (x, y) in [(&mut p.left_x, &mut p.left_y), (&mut p.right_x, &mut p.right_y)] {
                if *x != 0. && *y != 0. {
                    *x *= std::f32::consts::FRAC_1_SQRT_2;
                    *y *= std::f32::consts::FRAC_1_SQRT_2;
                }
            }
        }
        let moving = p.left_y != 0. || p.left_x != 0.;
        let wanted = moving && held(&self.sprint) && matches!(title, Title::Playing { seat: Seat::None, wheel: false });
        static TRACE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("NATIV64_TRACE_PAD_READS").is_some());
        if *TRACE && self.sprint_mode.is_some() && wanted != since.is_some() {
            eprintln!("nativ64: sprint {:?} {}", self.sprint_mode, if wanted { "started" } else { "stopped" });
        }
        if let Some(mode) = self.sprint_mode.filter(|_| wanted) {
            let elapsed = now.saturating_sub(*since.get_or_insert(now));
            p.buttons |= match mode {
                SprintMode::HoldLs => LEFT_THUMB,
                SprintMode::HoldA => A,
                SprintMode::Click if (60_000..180_000).contains(&elapsed) => LEFT_THUMB,
                SprintMode::TapA if elapsed % 160_000 < 70_000 => A,
                _ => 0,
            };
        } else {
            *since = None;
        }
        p
    }
}

// ---------------------------------------------------------------------------
// The mouse.
// ---------------------------------------------------------------------------

const CONTEXT_LIFETIME: u64 = 250_000;
const CAMERA_GAP: u64 = 100_000;

// A single lock orders capture, title transitions, relative events and camera pulls.
// A count is assigned to its destination at arrival, never at the next pad poll.
#[derive(Debug, Default)]
pub(super) struct Motion {
    pub(super) captured: bool,
    sample: Option<(u64, Title)>,
    counts: (f64, f64),
    blend: Option<(usize, u64, u32, (f64, f64))>,
    cursor: (f32, f32, bool),
    sprint_since: Option<u64>,
    /// When the last camera count arrived (a slow frame keeps counts still arriving: VODKA's rule).
    last_motion: u64,
}
static SWALLOWED: Mutex<Vec<u32>> = Mutex::new(Vec::new());
/// The title's engine time (ms) of the look under way, 0 unknown ([`set_engine_ms`]).
static ENGINE_MS: AtomicU32 = AtomicU32::new(0);

/// The title's engine time for the next [`camera_pull`]: looks of one tick share a delta.
pub fn set_engine_ms(ms: u32) {
    ENGINE_MS.store(ms, Ordering::Relaxed);
}

impl Motion {
    pub(super) fn reset(&mut self) {
        self.clear();
        self.sprint_since = None;
    }

    pub(super) fn confirmed_ui(&mut self, now:u64) {
        self.reset();
        self.sample=Some((now,Title::Menu));
    }

    pub(super) fn add_motion(&mut self, dx: f64, dy: f64) {
        if let Some(m) = mode() {
            self.motion(super::now_micros(), dx, dy, m.config.wheel_sensitivity);
        }
    }

    fn clear_camera(&mut self) {
        self.counts = (0.0, 0.0);
        self.blend = None;
    }

    fn clear(&mut self) {
        self.clear_camera();
        self.cursor = (0.0, 0.0, false);
    }
    fn context(&self, now: u64) -> Title {
        self.sample.filter(|(at, _)| now.saturating_sub(*at) <= CONTEXT_LIFETIME).map_or(Title::Menu, |(_, c)| c)
    }
    fn motion(&mut self, now: u64, dx: f64, dy: f64, sens: f32) {
        match (self.captured, self.context(now)) {
            (true, Title::Playing { wheel: false, .. }) => {
                self.last_motion = now;
                self.counts.0 += dx;
                self.counts.1 += dy;
            }
            (true, Title::Playing { wheel: true, .. }) => {
                wheel_stick(&mut self.cursor, dx as f32, dy as f32, sens);
            }
            _ => self.clear(),
        }
    }
    fn pull(&mut self, now: u64, title: Title, block: usize, gated: bool) -> (f64, f64) {
        if self.sample.is_none_or(|(at, old)| old != title || now.saturating_sub(at) > CONTEXT_LIFETIME) {
            self.reset();
        } else if self.sample.is_some_and(|(at, _)| now.saturating_sub(at) > CAMERA_GAP)
            && now.saturating_sub(self.last_motion) > CAMERA_GAP
        {
            // Only a burst that stopped is stale; motion still arriving across a slow frame turns the camera.
            self.clear_camera();
        }
        self.sample = Some((now, title));
        if gated || !self.captured {
            self.clear();
            return (0.0, 0.0);
        }
        if !matches!(title, Title::Playing { wheel: false, .. }) {
            return (0.0, 0.0);
        }
        // Cameras blending in one engine tick share the delta (VODKA's same_tick): at a slow frame
        // the second camera's look can run well over 1.5 ms after the first.
        let tick = ENGINE_MS.load(Ordering::Relaxed);
        if self.blend.is_some_and(|(first, at, ms, _)| {
            let dt = now.saturating_sub(at);
            first != block && (dt < 1500 || (tick != 0 && tick == ms && dt < 50_000))
        }) {
            return self.blend.take().unwrap().3;
        }
        let delta = std::mem::take(&mut self.counts);
        self.blend = Some((block, now, tick, delta));
        delta
    }
}

pub fn in_menu() -> bool {
    let k = lock(&super::KBM);
    let t = super::now_micros();
    super::mouse_gated() || k.ui.current(t) != super::menumouse::Mode::Unknown || k.motion.context(t) == Title::Menu
}

pub fn camera_pull(title: Title, block: usize) -> (f64, f64) {
    let mut kbm = lock(&super::KBM);
    let gated = super::mouse_gated();
    if gated {
        kbm.discard_mouse();
    }
    let now = super::now_micros();
    let ui = kbm.ui.current(now) != super::menumouse::Mode::Unknown;
    kbm.motion.pull(now, if ui { Title::Menu } else { title }, block, gated)
}

fn mouse_pad(mouse: &[u32], seat: Seat, wheel: bool) -> PadState {
    let mut pad = PadState::default();
    let (lmb, rmb, mmb) = (mouse.contains(&BTN_LEFT), mouse.contains(&BTN_RIGHT), mouse.contains(&BTN_MIDDLE));
    if mmb {
        pad.buttons |= RIGHT_THUMB;
    }
    if seat == Seat::Driver {
        if !wheel {
            if rmb {
                pad.buttons |= LEFT_SHOULDER;
            }
            if lmb {
                pad.buttons |= RIGHT_SHOULDER;
            }
        }
    } else {
        pad.left_trigger = f32::from(u8::from(rmb));
        pad.right_trigger = f32::from(u8::from(lmb));
    }
    pad
}

/// The weapon wheel's stick after motion `dx`, `dy`: pushed all the way toward where the
/// mouse went once past the wheel's deadzone.
fn wheel_stick(w: &mut (f32, f32, bool), dx: f32, dy: f32, sens: f32) -> (f32, f32) {
    let (mut x, mut y) = (w.0 + dx * sens, w.1 - dy * sens);
    let mut len = (x * x + y * y).sqrt();
    if len > 1.0 {
        // (larp divides by the length a second time here, which shrinks the stick after a
        // fast flick; kept on the unit circle instead)
        (x, y, len) = (x / len, y / len, 1.0);
    }
    *w = (x, y, true);
    if len >= WHEEL_DEADZONE {
        (x / len, y / len)
    } else {
        (0.0, 0.0)
    }
}

/// One poll's pad from the keys and mouse buttons held (`taken`: the host's menu has them).
/// Also notes whether the mouse is to be let go ([`in_menu`]).
pub(super) fn pad(motion: &mut Motion, keys: &[u32], mouse: &[u32], taken: bool, held: bool, timestamp: u64) -> PadState {
    let Some(m) = mode() else { return PadState::default() };
    overlay(&m.bindings, motion, &mut lock(&SWALLOWED), keys, mouse, taken, held, timestamp)
}

fn overlay(
    map: &Bindings,
    motion: &mut Motion,
    swallowed: &mut Vec<u32>,
    keys: &[u32],
    mouse: &[u32],
    taken: bool,
    held: bool,
    timestamp: u64,
) -> PadState {
    // Only the host keyboard menu consumes key releases. The global input hold
    // must not eat a legitimate keyboard press on the first ungated poll.
    if taken {
        for &k in keys {
            if !swallowed.contains(&k) {
                swallowed.push(k);
            }
        }
    } else {
        swallowed.retain(|k| keys.contains(k));
    }
    if taken || held {
        motion.clear();
        motion.sprint_since = None;
        return PadState::default();
    }
    let mut keys: Vec<u32> = keys.iter().copied().filter(|k| !swallowed.contains(k)).collect();
    let context = motion.context(timestamp);
    let w = match context {
        Title::Playing { seat, wheel } if motion.captured => {
            let mut w = mouse_pad(mouse, seat, wheel);
            if wheel {
                (w.right_x, w.right_y) = wheel_stick(&mut motion.cursor, 0.0, 0.0, 0.0);
            }
            w
        }
        Title::Playing { .. } => PadState::default(),
        Title::Menu => {
            motion.clear();
            PadState::default()
        }
    };
    if motion.captured && context != Title::Menu {
        keys.extend_from_slice(mouse);
    }
    let k = map.pad(&keys, context, timestamp, &mut motion.sprint_since);
    combine(&k, &w)
}

/// Keys and mouse together: buttons added, the further of two values for the triggers and the
/// right stick.
fn combine(k: &PadState, m: &PadState) -> PadState {
    let further = |a: f32, b: f32| if b.abs() > a.abs() { b } else { a };
    PadState {
        buttons: k.buttons | m.buttons,
        left_trigger: further(k.left_trigger, m.left_trigger),
        right_trigger: further(k.right_trigger, m.right_trigger),
        left_x: k.left_x,
        left_y: k.left_y,
        right_x: further(k.right_x, m.right_x),
        right_y: further(k.right_y, m.right_y),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn defaults() -> Bindings {
        parse(DEFAULT_BINDINGS).unwrap()
    }

    #[test]
    fn darners_default_file_parses() {
        let b = defaults();
        assert!(b.buttons.contains(&(KEY_SPACE, X)));
        assert_eq!(b.sprint, [KEY_LSHIFT, KEY_RSHIFT]);
        assert_eq!(b.axes[5], vec![KEY_W]);
        assert_eq!(b.axes[1], vec![BTN_LEFT], "RT = Mouse1 is kept");
    }

    #[test]
    fn prompt_primaries_survive_mouse_defaults_and_stand_ins() {
        use super::super::{bindings::{parse_ini, virtual_key}, pad::{pc_keys, PadControl as C}};
        let file = "LT=Mouse4,Z\nRT=E,Mouse5,Mouse1\nRS=Mouse5,H\nLB=Mouse4";
        let mut custom = parse(file).unwrap();
        custom.add_fallback();
        let (pc, notes) = PcControls::from_ini(&parse_ini(file));
        assert!(notes.is_empty());
        for keys in [custom.prompt_keys(), pc_keys(&pc), Bindings::pc(&pc).prompt_keys()] {
            let of = |control| keys.iter().find(|(c, _)| *c == control).unwrap().1
                .iter().copied().filter_map(virtual_key).collect::<Vec<_>>();
            assert_eq!(of(C::LeftTrigger), [5, b'Z', 2]);
            assert_eq!(of(C::RightTrigger), [b'E', 6, 1]);
            assert_eq!(&of(C::RightStick)[..2], &[6, b'H']);
            assert_eq!(of(C::LeftShoulder).iter().filter(|&&key| key == 5).count(), 1);
        }
        let mut missing = parse("X=Mouse5").unwrap();
        missing.add_fallback();
        assert!(missing.prompt_keys().contains(&(C::LeftTrigger, vec![BTN_RIGHT, KEY_LT])));
        let (pc, _) = PcControls::from_ini(&parse_ini("aim_key=NotAKey\nshoot_key=Mouse5"));
        let keys = pc_keys(&pc);
        assert!(keys.contains(&(C::LeftTrigger, vec![BTN_RIGHT, KEY_Z])));
        assert!(keys.contains(&(C::RightTrigger, vec![BTN_EXTRA, BTN_LEFT])));
        assert!(keys.contains(&(C::RightShoulder, vec![KEY_Q, BTN_EXTRA])));
    }

    #[test]
    fn wrong_lines_are_named() {
        assert_eq!(parse("A = Nope").unwrap_err(), "line 1: A = Nope");
        assert_eq!(parse("\n# c\nZoom = W").unwrap_err(), "line 3: Zoom = W");
        assert!(parse("Y = WheelUp # accepted, never held\n").unwrap().buttons.is_empty());
        assert!(parse("Sensitivity = 9\n").is_ok());
    }

    #[test]
    fn dedicated_sprint_uses_poll_time_only_on_foot() {
        for (mode, first, later) in [("Click", 0, LEFT_THUMB), ("HoldLs", LEFT_THUMB, LEFT_THUMB), ("TapA", A, 0), ("HoldA", A, A)] {
            let b = parse(&format!("SprintMode={mode}\nMoveUp=W")).unwrap();
            let mut start = None;
            let play = |seat| Title::Playing { seat, wheel: false };
            let keys = &[KEY_LSHIFT, KEY_W];
            assert_eq!(b.pad(keys, play(Seat::None), 0, &mut start).buttons, first);
            assert_eq!(b.pad(keys, play(Seat::None), 80_000, &mut start).buttons, later);
            assert_eq!(b.pad(&[KEY_W], play(Seat::None), 90_000, &mut start).buttons, 0);
            assert!(start.is_none());
            for seat in [Seat::Driver, Seat::AircraftPilot, Seat::Passenger] {
                assert_eq!(b.pad(keys, play(seat), 100_000, &mut start).buttons, 0);
            }
        }
        let legacy = parse("Sprint=G").unwrap();
        assert_eq!(legacy.buttons, [(34, A)]);
    }

    #[test]
    fn driving_uses_bound_interact_and_full_steering_only_for_ground_driver() {
        let pc = PcControls::from_ini(&super::super::bindings::parse_ini("interact=J\nmove_up=Y")).0;
        let b = Bindings::pc(&pc);
        assert!(b.prompt_keys().contains(&(super::super::pad::PadControl::LeftStickUp, vec![KEY_Y])));
        for seat in [Seat::Driver, Seat::AircraftPilot, Seat::Passenger] {
            let p = b.pad(&[KEY_Y, KEY_J, KEY_D, KEY_LSHIFT], Title::Playing { seat, wheel: false }, 0, &mut None);
            if seat == Seat::Driver {
                assert_eq!((p.buttons, p.right_trigger, p.left_x, p.left_y), (LEFT_THUMB, 1., 1., 0.));
            } else {
                assert_eq!(p.buttons, RIGHT | A);
                assert!(p.left_y > 0. && p.right_trigger == 0.);
            }
        }
    }

    #[test]
    fn darner_filters_host_keys_even_as_virtual_key_numbers() {
        let b = parse("X=F1,F3,F9,F10,F11,0x70,0x72,0x78,0x79,0x7A,Space\nMoveUp=F11,W").unwrap();
        assert_eq!(b.buttons, [(KEY_SPACE, X)]);
        assert_eq!(b.axes[5], [KEY_W]);
    }

    #[test]
    fn fallback_does_not_override_a_rebound_key() {
        let mut b = defaults();
        b.add_fallback();
        assert!(b.buttons.contains(&(KEY_H, RIGHT_THUMB)));
        assert_eq!(b.buttons.iter().filter(|(k, _)| *k == KEY_SPACE).count(), 1);
    }

    #[test]
    fn mouse_buttons_follow_the_seat() {
        let foot = mouse_pad(&[BTN_LEFT, BTN_RIGHT], Seat::None, false);
        assert_eq!((foot.buttons, foot.left_trigger, foot.right_trigger), (0, 1.0, 1.0));
        let driver = mouse_pad(&[BTN_LEFT, BTN_RIGHT, BTN_MIDDLE], Seat::Driver, false);
        assert_eq!((driver.buttons, driver.right_trigger), (LEFT_SHOULDER | RIGHT_SHOULDER | RIGHT_THUMB, 0.0));
        let pilot = mouse_pad(&[BTN_LEFT], Seat::AircraftPilot, false);
        assert_eq!(pilot.right_trigger, 1.0);
    }

    #[test]
    fn the_wheel_stick_points_where_the_mouse_went() {
        let mut w = (0.0, 0.0, false);
        // small motion: inside the wheel's deadzone
        assert_eq!(wheel_stick(&mut w, 10.0, 0.0, DEFAULT_WHEEL_SENS), (0.0, 0.0));
        // on to the right: all the way right
        assert_eq!(wheel_stick(&mut w, 30.0, 0.0, DEFAULT_WHEEL_SENS), (1.0, 0.0));
        // a long way up turns it up (mouse up is negative y)
        let (x, y) = wheel_stick(&mut w, 0.0, -1000.0, DEFAULT_WHEEL_SENS);
        assert!(y > 0.9 && x.abs() < 0.2, "{x} {y}");
    }

    #[test]
    fn keyboard_hold_reappears_after_global_gate_but_not_after_host_menu() {
        let map = defaults();
        let mut m = Motion { captured: true, sample: Some((0, Title::Playing { seat: Seat::Driver, wheel: false })), ..Default::default() };
        let mut swallowed = Vec::new();
        let mut poll = |keys: &[u32], taken, held| overlay(&map, &mut m, &mut swallowed, keys, &[BTN_LEFT], taken, held, 1);
        assert_eq!(poll(&[KEY_SPACE], false, true), PadState::default());
        let p = poll(&[KEY_SPACE], false, false);
        assert_eq!((p.buttons, p.right_trigger), (X | RIGHT_SHOULDER, 0.));
        assert_eq!(poll(&[KEY_SPACE], true, false), PadState::default());
        assert_eq!(poll(&[KEY_SPACE], false, false).buttons, RIGHT_SHOULDER);
        poll(&[], false, false);
        assert_eq!(poll(&[KEY_SPACE], false, false).buttons, X | RIGHT_SHOULDER);
    }

    #[test]
    fn ui_confirmation_disarms_gameplay_before_compositor_unlock_or_next_camera_pull(){
        use super::super::{Kbm, Look, menumouse::Mode};
        let mut k=Kbm::new(Look::PLAIN); k.motion.captured=true;
        k.motion.pull(0,Title::Playing{seat:Seat::None,wheel:false},1,false);k.motion.motion(1,8.,2.,1.); k.wheel.add(2,1);
        k.confirm_ui(Mode::Menu,1,2); let pad=overlay(&defaults(),&mut k.motion,&mut vec![],&[],&[BTN_LEFT],false,false,3);
        assert_eq!(pad,PadState::default());assert_eq!(k.wheel.at(3),0);assert_eq!(k.motion.counts,(0.,0.));
    }
    #[test]
    fn hold_drops_in_flight_events_and_both_phases_of_a_wheel_tap() {
        use super::super::{State, WHEEL_GAP, WHEEL_PRESS};
        use std::time::{Duration, Instant};
        let mut st = State::default();
        let play = Title::Playing { seat: Seat::None, wheel: false };
        let start = Instant::now();
        {
            let mut kbm = st.kbm.lock().unwrap();
            kbm.motion.captured = true;
            kbm.motion.pull(0, play, 1, false);
            kbm.enqueue(start, |k| {
                k.motion.motion(1, 4., 1., 1.);
                assert_eq!(k.motion.pull(2, play, 1, false), (4., 1.)); // blend
                k.motion.motion(3, 5., 2., 1.); // not yet pulled
                k.wheel.add(2, 1); // active and pending
            });
        }
        st.held = || true;
        assert_eq!(st.poll_at(Duration::ZERO, 4).pad, PadState::default());
        st.held = || false;
        {
            let mut kbm = st.kbm.lock().unwrap();
            // Delayed delivery of an event that started before the held poll.
            kbm.enqueue(start, |k| k.motion.motion(5, 6., 3., 1.));
            assert_eq!(kbm.motion.pull(6, play, 2, false), (0., 0.));
            assert_eq!(kbm.motion.pull(7, play, 2, false), (0., 0.));
        }
        for now in [8, 8 + WHEEL_PRESS + WHEEL_GAP] {
            assert_eq!(st.poll_at(Duration::ZERO, now).pad, PadState::default());
        }
    }

    #[test]
    fn discarding_mouse_input_clears_an_open_radial_without_a_camera_pull() {
        use super::super::{Kbm, Look};
        let mut kbm = Kbm::new(Look::PLAIN);
        let wheel = Title::Playing { seat: Seat::None, wheel: true };
        kbm.motion.captured = true;
        kbm.motion.pull(0, wheel, 1, false);
        kbm.motion.motion(1, 10., 0., 1.);
        assert_eq!(kbm.motion.cursor.0, 1.);
        kbm.discard_mouse();
        assert_eq!(kbm.motion.cursor, (0., 0., false));
    }

    #[test]
    fn camera_gap_discards_counts_but_keeps_a_fresh_radial_selection() {
        let wheel = Title::Playing { seat: Seat::None, wheel: true };
        let play = Title::Playing { seat: Seat::None, wheel: false };
        let mut m = Motion { captured: true, ..Default::default() };
        m.pull(0, play, 1, false);
        m.motion(1, 4., 1., 1.);
        assert_eq!(m.pull(120_000, play, 1, false), (0., 0.));
        m.pull(121_000, wheel, 1, false);
        m.motion(121_001, 5., 0., 1.);
        let mut poll = |at| {
            m.pull(at, wheel, 1, false);
            overlay(&defaults(), &mut m, &mut vec![], &[], &[], false, false, at).right_x
        };
        assert_eq!(poll(241_000), 1., "120 ms, same open wheel");
        assert_eq!(poll(491_001), 0., "context expired");
    }

    #[test]
    fn camera_gap_keeps_motion_still_arriving_across_a_slow_frame() {
        let play = Title::Playing { seat: Seat::None, wheel: false };
        let mut m = Motion { captured: true, ..Default::default() };
        m.pull(0, play, 1, false);
        m.motion(50_000, 2., 0., 1.);
        m.motion(110_000, 3., 1., 1.);
        assert_eq!(m.pull(180_000, play, 1, false), (5., 1.), "180 ms frame, mouse still moving");
    }

    #[test]
    fn blending_cameras_of_one_engine_tick_share_the_delta_at_a_slow_frame() {
        let play = Title::Playing { seat: Seat::None, wheel: false };
        let mut m = Motion { captured: true, ..Default::default() };
        m.pull(0, play, 1, false);
        m.motion(10, 6., 2., 1.);
        set_engine_ms(500);
        assert_eq!(m.pull(20, play, 1, false), (6., 2.));
        assert_eq!(m.pull(20 + 9_000, play, 2, false), (6., 2.), "same tick, 9 ms later");
        set_engine_ms(0);
    }

    #[test]
    fn camera_gap_does_not_restart_a_held_sprint_until_context_expires() {
        let map = parse("SprintMode=Click\nMoveUp=W").unwrap();
        let play = Title::Playing { seat: Seat::None, wheel: false };
        let mut m = Motion { captured: true, ..Default::default() };
        let mut poll = |at| {
            m.pull(at, play, 1, false);
            overlay(&map, &mut m, &mut vec![], &[KEY_LSHIFT, KEY_W], &[], false, false, at).buttons
        };
        assert_eq!(poll(0), 0);
        assert_eq!(poll(120_000), LEFT_THUMB, "inside the original click");
        assert_eq!(poll(240_000), 0, "click ended, keys still held");
        assert_eq!(poll(490_001), 0, "context expired");
        assert_eq!(poll(550_001), LEFT_THUMB, "fresh click after expiry");
    }

    #[test]
    fn motion_has_one_route_until_the_next_context_transition() {
        let mut m = Motion { captured: true, ..Default::default() };
        let play = Title::Playing { seat: Seat::None, wheel: false };
        let wheel = Title::Playing { seat: Seat::None, wheel: true };
        let zero = (0.0, 0.0);
        m.motion(1, 100., 0., 1.); // no context
        assert_eq!(m.pull(2, play, 1, false), zero);
        m.motion(3, 10., -4., 1.);
        assert_eq!(m.pull(4, play, 1, false), (10., -4.));
        assert_eq!(m.pull(5, play, 2, false), (10., -4.));
        assert_eq!(m.pull(6, play, 2, false), zero);
        m.motion(7, 3., 2., 1.);
        assert_eq!(m.pull(8, wheel, 1, false), zero);
        assert_eq!(m.cursor.0, 0.);
        m.motion(9, -1., 0., 1.);
        assert_eq!(m.cursor.0, -1.);
        assert_eq!(m.pull(10, play, 1, false), zero);
        assert_eq!(m.cursor.0, 0.);
        for (now, gated) in [(12, true), (300_020, false)] {
            m.motion(now - 1, 5., 5., 1.);
            assert_eq!(m.pull(now, play, 1, gated), zero);
        }
        assert_eq!(m.context(600_000), Title::Menu);
    }

    #[test]
    fn keys_and_mouse_take_the_further_value() {
        let k = PadState { buttons: A, right_x: 0.5, ..PadState::default() };
        let m = PadState { buttons: RIGHT_THUMB, right_x: -1.0, right_trigger: 1.0, ..PadState::default() };
        let c = combine(&k, &m);
        assert_eq!((c.buttons, c.right_x, c.right_trigger), (A | RIGHT_THUMB, -1.0, 1.0));
    }
}
