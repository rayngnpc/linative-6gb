//! The renderer's F10 settings menu from the gamepad ([`set_pad_menu`]).
//!
//! Start and View (Back/Select) pressed together open the menu, and close it again. While it is
//! open the d-pad or the left stick moves (held, it repeats), LB and RB change the page, A is
//! Enter, B is Escape, X is Delete (a host page deletes an entry with it), and the title sees a
//! pad at rest. A button held when the menu opens
//! or closes stays released for the title until let go, so neither the chord nor the B that
//! closes the menu reaches the game.
//!
//! Start or View pressed alone reaches the title [`CHORD`] later, at its own press time, so the
//! other button of the chord can still follow; a tap shorter than that is passed on as a tap
//! that stays down for [`TAP`], so a title that reads the pad once a frame still sees it.
//! Without a menu (no renderer set one) nothing is held back.
//!
//! The gate runs on the pad reader's thread ([`super::host`]), between the backend and what the
//! title reads, so it covers SDL, evdev and joydev pads alike. The keyboard's F10 is the
//! renderer's own; a menu it opened is driven by the pad in the same way.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use super::{PadState, A, B, DOWN, LEFT, LEFT_SHOULDER, MENU, RIGHT, RIGHT_SHOULDER, UP, VIEW, X};

/// How long Start or View waits for the other button of the chord.
pub(super) const CHORD: Duration = Duration::from_millis(150);
/// How long a tap let go during that wait stays down for the title: a press and a release passed
/// on together would leave nothing for a title that reads the current state (issue 52). Three
/// frames at 30 fps.
const TAP: Duration = Duration::from_millis(100);
/// How long the menu may take to open after the chord before the title gets the pad back.
const OPENING: Duration = Duration::from_millis(750);
/// A direction held repeats after this, then this often (the Cheats page's own pace).
const REPEAT_AFTER: Duration = Duration::from_millis(350);
const REPEAT_EVERY: Duration = Duration::from_millis(90);
/// How often the reader looks again while the menu is open or a press waits.
const POLL: Duration = Duration::from_millis(8);
/// The left stick moves the selection past this, and lets go below `STICK_OFF`.
const STICK_ON: f32 = 0.6;
const STICK_OFF: f32 = 0.4;

/// HID usages, as the renderer's window passes keys to its menu.
pub(super) mod usage {
    pub const ENTER: u32 = 40;
    pub const ESCAPE: u32 = 41;
    pub const DELETE: u32 = 76;
    pub const F10: u32 = 67;
    pub const PAGE_UP: u32 = 75;
    pub const PAGE_DOWN: u32 = 78;
    pub const RIGHT: u32 = 79;
    pub const LEFT: u32 = 80;
    pub const DOWN: u32 = 81;
    pub const UP: u32 = 82;
}

/// The pad's controls in the menu, and the key each one types.
const KEYS: [(u32, u32); 9] = [
    (UP, usage::UP),
    (DOWN, usage::DOWN),
    (LEFT, usage::LEFT),
    (RIGHT, usage::RIGHT),
    (A, usage::ENTER),
    (B, usage::ESCAPE),
    (X, usage::DELETE),
    (LEFT_SHOULDER, usage::PAGE_UP),
    (RIGHT_SHOULDER, usage::PAGE_DOWN),
];
const DIRECTIONS: u32 = UP | DOWN | LEFT | RIGHT;
const CHORD_BITS: u32 = MENU | VIEW;

/// The menu the gate drives.
pub(super) trait Menu {
    /// Whether a menu is there to drive: without one the pad goes to the title untouched.
    fn present(&self) -> bool;
    fn is_open(&self) -> bool;
    /// A key for the menu (`repeat`: a held key typed again).
    fn key(&mut self, usage: u32, down: bool, repeat: bool);
}

struct Hooks {
    open: fn() -> bool,
    key: fn(u32, bool, bool),
}

static HOOKS: OnceLock<Hooks> = OnceLock::new();

/// Lets a renderer's settings menu take the gamepad (see the module's text): `open` answers
/// whether the menu is open now, `key` queues one of its keys (a HID usage; down; repeat) for
/// the menu, never for the title. Both are called on the pad reader's thread. False (and the
/// first one stays) if one is set already.
pub fn set_pad_menu(open: fn() -> bool, key: fn(u32, bool, bool)) -> bool {
    HOOKS.set(Hooks { open, key }).is_ok()
}

/// The menu set by [`set_pad_menu`], if any.
pub(super) struct Global;

impl Menu for Global {
    fn present(&self) -> bool {
        HOOKS.get().is_some()
    }
    fn is_open(&self) -> bool {
        HOOKS.get().is_some_and(|h| (h.open)())
    }
    fn key(&mut self, usage: u32, down: bool, repeat: bool) {
        if let Some(h) = HOOKS.get() {
            (h.key)(usage, down, repeat);
        }
    }
}

/// Start or View pressed alone, waiting for the other button.
#[derive(Clone, Copy, Debug)]
struct Held {
    bit: u32,
    time: u64,
    until: Instant,
}

#[derive(Default)]
pub(super) struct Gate {
    held: Option<Held>,
    /// The chord was sent and the menu has not answered yet: the title gets a pad at rest.
    opening_until: Option<Instant>,
    in_menu: bool,
    /// The menu's controls down at the last step (the stick's ways as d-pad bits).
    nav: u32,
    /// Both chord buttons were down for the last toggle: no other until both are let go.
    chord_down: bool,
    /// Buttons the title does not see until they are let go.
    suppress: u32,
    /// The direction held and when it types again.
    repeat: Option<(u32, Instant)>,
    /// A tap let go during the wait, still down for the title until then.
    tap: Option<(u32, Instant)>,
    /// What the title saw last.
    last: PadState,
    /// The buttons that passed the suppress mask last time (Start/View rises).
    seen: u32,
}

impl Gate {
    /// One state of the pad (an event or a level, at source `time`): what the title sees of it.
    /// `emit` gets earlier states the title must see first (a held-back press, at its own
    /// time).
    pub(super) fn step(
        &mut self,
        time: u64,
        pad: PadState,
        now: Instant,
        menu: &mut dyn Menu,
        emit: &mut dyn FnMut(u64, PadState),
    ) -> PadState {
        if !menu.present() {
            return pad;
        }
        let open = menu.is_open();
        if open || self.opening_until.is_some_and(|t| now >= t) {
            self.opening_until = None;
        }
        if open || self.opening_until.is_some() {
            return self.in_menu(pad, now, menu);
        }
        if self.in_menu {
            // The menu closed (B, the chord, or the keyboard): what was held in it stays the
            // menu's (`suppress`) until let go.
            self.in_menu = false;
            self.nav = 0;
            self.repeat = None;
        }
        self.suppress &= pad.buttons;
        let buttons = pad.buttons & !self.suppress;
        let rose = buttons & !self.seen;
        self.seen = buttons;
        // A chord only while the title has seen neither button: Start held past the wait, then
        // View, is the title's.
        let fresh = self.last.buttons & CHORD_BITS == 0;
        if fresh && buttons & CHORD_BITS == CHORD_BITS && (self.held.is_some() || rose & CHORD_BITS == CHORD_BITS) {
            self.held = None;
            menu.key(usage::F10, true, false);
            menu.key(usage::F10, false, false);
            self.chord_down = true;
            self.opening_until = Some(now + OPENING);
            return self.in_menu(pad, now, menu);
        }
        if let Some(h) = self.held {
            // Let go before the wait ends (a tap: pressed, then let go) or held past it: the
            // title sees the press at its own time.
            if buttons & h.bit == 0 || now >= h.until {
                emit(h.time, PadState { buttons: self.last.buttons | h.bit, ..self.last });
                self.held = None;
                if buttons & h.bit == 0 {
                    self.tap = Some((h.bit, now + TAP));
                }
            }
        } else if fresh && rose & CHORD_BITS != 0 {
            let bit = rose & CHORD_BITS;
            self.held = Some(Held { bit, time, until: now + CHORD });
        }
        let hold = self.held.map_or(0, |h| h.bit);
        if self.tap.is_some_and(|(_, until)| now >= until) {
            self.tap = None;
        }
        let tap = self.tap.map_or(0, |(bit, _)| bit);
        self.last = PadState { buttons: (buttons & !hold) | tap, ..pad };
        self.last
    }

    fn in_menu(&mut self, pad: PadState, now: Instant, menu: &mut dyn Menu) -> PadState {
        let nav = nav_bits(pad, self.nav);
        if !self.in_menu {
            // Opened: controls already down start nothing until let go.
            self.in_menu = true;
            self.held = None;
            self.tap = None;
            self.nav = nav;
            self.repeat = None;
        } else {
            let both = pad.buttons & CHORD_BITS == CHORD_BITS;
            if both && !self.chord_down {
                menu.key(usage::F10, true, false);
                menu.key(usage::F10, false, false);
                self.chord_down = true;
            }
            for &(bit, key) in &KEYS {
                if nav & bit != 0 && self.nav & bit == 0 {
                    menu.key(key, true, false);
                    if bit & DIRECTIONS != 0 {
                        self.repeat = Some((bit, now + REPEAT_AFTER));
                    }
                } else if nav & bit == 0 && self.nav & bit != 0 {
                    menu.key(key, false, false);
                    if self.repeat.is_some_and(|(b, _)| b == bit) {
                        self.repeat = None;
                    }
                }
            }
            if let Some((bit, at)) = self.repeat {
                if now >= at {
                    let key = KEYS.iter().find(|&&(b, _)| b == bit).map_or(0, |&(_, k)| k);
                    menu.key(key, true, true);
                    self.repeat = Some((bit, now + REPEAT_EVERY));
                }
            }
            self.nav = nav;
        }
        if pad.buttons & CHORD_BITS == 0 {
            self.chord_down = false;
        }
        self.suppress |= pad.buttons;
        self.seen = pad.buttons;
        self.last = PadState::default();
        self.last
    }

    /// How soon the reader should step again with nothing new from the pad: a held-back press,
    /// a tap still down, a menu that is open or opening, or a repeat.
    pub(super) fn wake_within(&self, now: Instant) -> Option<Duration> {
        if self.in_menu || self.opening_until.is_some() {
            return Some(POLL);
        }
        let until = self.held.map(|h| h.until).into_iter().chain(self.tap.map(|t| t.1)).min()?;
        Some(until.saturating_duration_since(now).min(POLL))
    }
}

/// The menu's controls held: the buttons, and the left stick's ways as the d-pad's (with a
/// margin, so a stick at the edge does not flicker). `before` is the last step's.
fn nav_bits(pad: PadState, before: u32) -> u32 {
    let way = |value: f32, bit: u32| {
        let on = if before & bit != 0 { STICK_OFF } else { STICK_ON };
        if value >= on { bit } else { 0 }
    };
    let stick = way(pad.left_y, UP) | way(-pad.left_y, DOWN) | way(-pad.left_x, LEFT) | way(pad.left_x, RIGHT);
    let keys = KEYS.iter().fold(0, |all, &(bit, _)| all | bit);
    (pad.buttons & keys) | stick
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Fake {
        absent: bool,
        open: bool,
        /// F10 toggles `open` at once (the window thread answering at the next pump).
        follows: bool,
        keys: Vec<(u32, bool, bool)>,
    }

    impl Menu for Fake {
        fn present(&self) -> bool {
            !self.absent
        }
        fn is_open(&self) -> bool {
            self.open
        }
        fn key(&mut self, usage: u32, down: bool, repeat: bool) {
            self.keys.push((usage, down, repeat));
            if self.follows && usage == usage::F10 && down {
                self.open = !self.open;
            }
        }
    }

    fn pad(buttons: u32) -> PadState {
        PadState { buttons, ..PadState::default() }
    }

    struct Run {
        gate: Gate,
        menu: Fake,
        t0: Instant,
        /// What the title saw, in order: (time, buttons).
        seen: Vec<(u64, u32)>,
    }

    impl Run {
        fn new(menu: Fake) -> Self {
            Run { gate: Gate::default(), menu, t0: Instant::now(), seen: Vec::new() }
        }
        fn at(&mut self, ms: u64, state: PadState) -> PadState {
            let now = self.t0 + Duration::from_millis(ms);
            let seen = &mut self.seen;
            let out = self.gate.step(ms * 1000, state, now, &mut self.menu, &mut |t, p| seen.push((t, p.buttons)));
            self.seen.push((ms * 1000, out.buttons));
            out
        }
        fn press(&mut self, ms: u64, buttons: u32) -> u32 {
            self.at(ms, pad(buttons)).buttons
        }
        fn f10s(&self) -> usize {
            self.menu.keys.iter().filter(|k| k.0 == usage::F10 && k.1).count()
        }
        fn downs(&self) -> Vec<u32> {
            self.menu.keys.iter().filter(|k| k.1 && k.0 != usage::F10).map(|k| k.0).collect()
        }
    }

    #[test]
    fn without_a_menu_start_goes_through_at_once() {
        let mut r = Run::new(Fake { absent: true, ..Fake::default() });
        assert_eq!(r.press(0, MENU), MENU);
        assert_eq!(r.press(1, MENU | VIEW), MENU | VIEW);
        assert!(r.menu.keys.is_empty());
    }

    #[test]
    fn the_chord_opens_the_menu_and_neither_button_reaches_the_title() {
        let mut r = Run::new(Fake { follows: true, ..Fake::default() });
        assert_eq!(r.press(0, MENU), 0, "Start waits for View");
        assert_eq!(r.press(40, MENU | VIEW), 0);
        assert_eq!(r.f10s(), 1);
        assert!(r.menu.open);
        assert_eq!(r.press(60, VIEW), 0);
        assert_eq!(r.press(80, 0), 0);
        assert!(r.seen.iter().all(|&(_, b)| b == 0), "{:?}", r.seen);
        // Both at once (one event) also opens: here it closes again.
        assert_eq!(r.press(200, MENU | VIEW), 0);
        assert_eq!(r.f10s(), 2);
        assert!(!r.menu.open);
        // Still held after the menu closed: released for the title until let go.
        assert_eq!(r.press(220, MENU | VIEW | A), A);
        assert_eq!(r.press(240, A), A);
        assert_eq!(r.press(260, MENU), 0, "a fresh Start waits again");
    }

    #[test]
    fn start_alone_reaches_the_title_at_its_press_time() {
        let mut r = Run::new(Fake { follows: true, ..Fake::default() });
        assert_eq!(r.press(0, MENU), 0);
        assert_eq!(r.gate.wake_within(r.t0 + Duration::from_millis(100)), Some(POLL));
        assert_eq!(r.press(100, MENU), 0);
        assert_eq!(r.press(151, MENU), MENU);
        assert!(r.seen.contains(&(0, MENU)), "the press keeps its time: {:?}", r.seen);
        assert_eq!(r.press(200, MENU | VIEW), MENU | VIEW, "View after the wait is no chord, and not held back");
        assert_eq!(r.f10s(), 0);
    }

    #[test]
    fn a_quick_tap_of_view_is_still_a_tap() {
        let mut r = Run::new(Fake { follows: true, ..Fake::default() });
        assert_eq!(r.press(0, VIEW | A), A);
        // Let go before the wait ends: the press at its own time, then View stays down for TAP.
        assert_eq!(r.press(50, A), VIEW | A);
        assert!(r.seen.contains(&(0, VIEW | A)), "the press keeps its time: {:?}", r.seen);
        assert_eq!(r.gate.wake_within(r.t0 + Duration::from_millis(60)), Some(POLL));
        assert_eq!(r.press(149, A), VIEW | A);
        assert_eq!(r.press(150, A), A, "then let go");
        assert_eq!(r.gate.wake_within(r.t0 + Duration::from_millis(150)), None);
        assert_eq!(r.press(160, MENU), 0, "a fresh Start waits again");
    }

    /// Issue 52: a title that reads the pad's current state once a frame must see a short tap.
    #[test]
    fn a_title_polling_once_a_frame_sees_a_short_tap_of_start() {
        for tap_ms in [20u64, 60, 140] {
            let mut r = Run::new(Fake { follows: true, ..Fake::default() });
            let mut outs = Vec::new();
            for ms in (0..400).step_by(8) {
                outs.push((ms, r.press(ms, if ms < tap_ms { MENU } else { 0 })));
            }
            // A 30 fps title reads the newest state at each of its frames.
            let frames = (5..400).step_by(33).map(|f| outs.iter().rev().find(|&&(ms, _)| ms <= f).map_or(0, |o| o.1));
            assert!(frames.clone().any(|b| b & MENU != 0), "a {tap_ms} ms tap was missed: {outs:?}");
            assert_eq!(outs.last().unwrap().1, 0, "and let go after");
        }
    }

    #[test]
    fn the_menu_gets_the_pads_keys_and_the_title_a_pad_at_rest() {
        let mut r = Run::new(Fake { follows: true, ..Fake::default() });
        r.press(0, MENU | VIEW | super::super::Y); // a button that is no menu key
        r.press(10, 0);
        let moving = PadState { buttons: 0, left_x: 0.9, left_y: 0.0, right_x: 0.5, left_trigger: 1.0, ..PadState::default() };
        assert_eq!(r.at(20, moving), PadState::default());
        r.at(30, PadState::default());
        for (ms, b) in [(40, DOWN), (50, 0), (60, UP), (70, 0), (80, RIGHT_SHOULDER), (90, 0), (100, LEFT_SHOULDER), (110, 0), (120, A), (130, 0)] {
            assert_eq!(r.press(ms, b), 0);
        }
        assert_eq!(
            r.downs(),
            [usage::RIGHT, usage::DOWN, usage::UP, usage::PAGE_DOWN, usage::PAGE_UP, usage::ENTER]
        );
        // Every key let go is let go for the menu too.
        let ups = r.menu.keys.iter().filter(|k| !k.1 && k.0 != usage::F10).count();
        assert_eq!(ups, 6);
    }
    const X_HELD: u32 = super::super::X;

    #[test]
    fn x_is_delete_for_the_menu_and_not_the_titles() {
        let mut r = Run::new(Fake { follows: true, ..Fake::default() });
        r.press(0, MENU | VIEW);
        r.press(10, 0);
        assert_eq!(r.press(20, X_HELD), 0);
        assert_eq!(r.press(30, 0), 0);
        assert_eq!(r.downs(), [usage::DELETE]);
    }

    #[test]
    fn b_closes_the_menu_and_does_not_reach_the_title() {
        let mut r = Run::new(Fake { follows: true, ..Fake::default() });
        r.press(0, MENU | VIEW);
        r.press(10, 0);
        assert_eq!(r.press(20, B), 0);
        assert_eq!(r.downs(), [usage::ESCAPE]);
        r.menu.open = false; // the menu closed on Escape
        assert_eq!(r.press(30, B), 0, "the B that closed it stays the menu's");
        assert_eq!(r.press(40, 0), 0);
        assert_eq!(r.press(50, B), B);
    }

    #[test]
    fn a_held_direction_repeats() {
        let mut r = Run::new(Fake { follows: true, ..Fake::default() });
        r.press(0, MENU | VIEW);
        r.press(10, 0);
        r.press(20, DOWN);
        r.press(300, DOWN);
        assert_eq!(r.menu.keys.iter().filter(|k| k.0 == usage::DOWN && k.1).count(), 1);
        r.press(371, DOWN);
        r.press(470, DOWN);
        let repeats: Vec<_> = r.menu.keys.iter().filter(|k| k.0 == usage::DOWN && k.2).collect();
        assert_eq!(repeats.len(), 2);
        r.press(480, 0);
        r.press(900, 0);
        assert_eq!(r.menu.keys.iter().filter(|k| k.0 == usage::DOWN && k.1).count(), 3);
    }

    #[test]
    fn controls_held_when_the_menu_opens_start_nothing() {
        let mut r = Run::new(Fake::default());
        assert_eq!(r.press(0, A | DOWN), A | DOWN);
        r.menu.open = true; // F10 on the keyboard
        assert_eq!(r.press(10, A | DOWN), 0);
        assert!(r.menu.keys.is_empty());
        r.press(20, A);
        r.press(30, 0);
        assert_eq!(r.press(40, A), 0);
        assert_eq!(r.downs(), [usage::ENTER]);
    }

    #[test]
    fn a_menu_that_never_opens_gives_the_pad_back() {
        let mut r = Run::new(Fake::default()); // the window never answers
        r.press(0, MENU | VIEW);
        assert_eq!(r.f10s(), 1);
        assert_eq!(r.press(700, A), 0);
        assert_eq!(r.press(760, A), 0, "A was held in the wait: released until let go");
        assert_eq!(r.press(770, 0), 0);
        assert_eq!(r.press(780, A), A);
    }

    #[test]
    fn the_stick_has_a_margin() {
        assert_eq!(nav_bits(PadState { left_y: 0.5, ..PadState::default() }, 0), 0);
        assert_eq!(nav_bits(PadState { left_y: 0.7, ..PadState::default() }, 0), UP);
        assert_eq!(nav_bits(PadState { left_y: 0.5, ..PadState::default() }, UP), UP);
        assert_eq!(nav_bits(PadState { left_y: -0.7, ..PadState::default() }, 0), DOWN);
        assert_eq!(nav_bits(PadState { left_x: -0.7, ..PadState::default() }, 0), LEFT);
    }
}
