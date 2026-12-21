//! A window nativ64 does not own (a renderer's: vkx's SDL3 window) as the title's window.
//!
//! Its keyboard, mouse, focus and close come in as [`Event`]s and go through the same input state
//! as the Wayland and X11 windows ([`super::input::Input`]): the same key map and bindings
//! (`NATIV64_KBM`, `NATIV64_CONTROLS`), the same capture (a left click takes the mouse, F11 and a
//! focus loss let it go, Darner's mode follows the title's menus), the same calls into gameinput,
//! and the same key observer. Close and focus become the title window's `WM_CLOSE` and
//! `WM_ACTIVATE`, as the other backends post them. The window system's side is the owner's
//! ([`Owner`]): pumping its events (at every peek of the title's queue, as the other backends
//! read theirs) and the relative mouse mode that is the capture here, confirmed by
//! [`Event::Captured`].
//!
//! Keys arrive as USB HID usages (SDL's scancodes) and are turned into the evdev codes the
//! shared state speaks with the Linux kernel's own table (`drivers/hid/hid-input.c`,
//! `hid_keyboard`): places on the keyboard, as the other backends read them.

use super::input::*;
use super::layout::fitted;
use super::policy::activate_msg;
use super::{key_event, KeyEvent};
use nativ64::gameinput::{self, menumouse as ui};
use nativ64::windowing::{Msg, WindowBackend, WM_CLOSE};
use std::sync::Mutex;

/// One event of the owner's window. Positions are window pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event {
    /// A key, by its USB HID usage; `repeat`s of a held key change nothing.
    Key { usage: u32, down: bool, repeat: bool },
    /// A mouse button: 1 left, 2 middle, 3 right, 4 back, 5 forward.
    Button { button: u32, down: bool, at: [f64; 2] },
    /// Pointer motion: where, and the relative counts (the mouse's own while captured).
    Motion { at: [f64; 2], rel: [f64; 2] },
    /// Wheel notches away from the user (positive); `whole` when they came as whole notches.
    Wheel { at: [f64; 2], notches: f64, whole: bool },
    /// The window got or lost the keyboard.
    Focus(bool),
    /// The pointer entered or left the window.
    Pointer(bool),
    /// Where the title's picture is shown: its size and its rectangle in the window, normalised.
    Viewport { content: (u32, u32), rect: [f64; 4] },
    /// The owner's relative mouse mode is now on or off (after [`Owner::set_relative`]).
    Captured(bool),
    /// The user closed the window.
    Close,
}

/// What the owner of the window does for it.
#[derive(Clone, Copy)]
pub struct Owner {
    /// Hands out the window's pending events (through [`event`]); called at every peek.
    pub pump: fn(),
    /// Asks for the relative mouse mode on or off; answered by [`Event::Captured`].
    pub set_relative: fn(bool),
}

struct State {
    input: Input,
    owner: Owner,
    hwnd: Option<usize>,
    active: bool,
    closing: bool,
    messages: Vec<Msg>,
    over: bool,
    pending: bool,
    denied: bool,
    window: (u32, u32),
    view: Option<((u32, u32), [f64; 4])>,
    session: Option<ui::Session>,
    last: Option<ui::Position>,
    wheel: ScrollFrame,
    fraction: f64,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Makes the owner's window the title's: returns the backend to set
/// ([`nativ64::windowing::set_backend`]). `kbm` and `pc` as the other backends take them
/// (`NATIV64_KBM`, the PC key map); [`install`] reads them from the environment.
pub fn install_with(owner: Owner, kbm: bool, pc: Option<&'static gameinput::bindings::PcControls>) -> Box<dyn WindowBackend> {
    let mut input = Input::new(kbm).with_pc(pc);
    // The owner's relative mouse mode is the raw motion the other backends' mouse look needs.
    input.mouse_look = true;
    *lock() = Some(State {
        input,
        owner,
        hwnd: None,
        active: false,
        closing: false,
        messages: Vec::new(),
        over: false,
        pending: false,
        denied: false,
        window: (0, 0),
        view: None,
        session: None,
        last: None,
        wheel: ScrollFrame::default(),
        fraction: 0.,
    });
    Box::new(Backend { owner })
}

/// [`install_with`] the environment's settings, as the Wayland and X11 backends read them.
pub fn install(owner: Owner) -> Box<dyn WindowBackend> {
    let kbm = std::env::var("NATIV64_KBM").as_deref() != Ok("0");
    install_with(owner, kbm, gameinput::bindings::pc())
}

fn lock() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// One event of the owner's window, `window` its size in pixels then (0 x 0: not known).
/// Ignored before [`install`].
pub fn event(e: Event, window: (u32, u32)) {
    if let Some(s) = lock().as_mut() {
        if window.0 > 0 && window.1 > 0 {
            s.window = window;
        }
        s.event(e);
    }
}

/// The USB HID usage's evdev code (the kernel's `hid_keyboard` table; 0: none).
pub fn evdev_of_usage(usage: u32) -> u32 {
    #[rustfmt::skip]
    const HID: [u8; 0x68] = [
          0,  0,  0,  0, 30, 48, 46, 32, 18, 33, 34, 35, 23, 36, 37, 38,
         50, 49, 24, 25, 16, 19, 31, 20, 22, 47, 17, 45, 21, 44,  2,  3,
          4,  5,  6,  7,  8,  9, 10, 11, 28,  1, 14, 15, 57, 12, 13, 26,
         27, 43, 43, 39, 40, 41, 51, 52, 53, 58, 59, 60, 61, 62, 63, 64,
         65, 66, 67, 68, 87, 88, 99, 70,119,110,102,104,111,107,109,106,
        105,108,103, 69, 98, 55, 74, 78, 96, 79, 80, 81, 75, 76, 77, 71,
         72, 73, 82, 83, 86,127,116,117,
    ];
    // Left Ctrl, Shift, Alt, Meta, then the right ones.
    const MODS: [u8; 8] = [29, 42, 56, 125, 97, 54, 100, 126];
    match usage {
        0..0x68 => HID[usage as usize].into(),
        0xe0..=0xe7 => MODS[(usage - 0xe0) as usize].into(),
        _ => 0,
    }
}

impl State {
    fn event(&mut self, e: Event) {
        match e {
            Event::Key { usage, down, repeat } => {
                let code = evdev_of_usage(usage);
                if code == 0 || repeat || !self.input.focused {
                    return;
                }
                key_event(KeyEvent::Key { code, down });
                let w = self.input.key(code, down);
                self.act(w);
            }
            Event::Button { button, down, at } => {
                let code = match button {
                    1 => BTN_LEFT,
                    2 => BTN_MIDDLE,
                    3 => BTN_RIGHT,
                    4 => BTN_SIDE,
                    5 => BTN_EXTRA,
                    _ => return,
                };
                self.over = true;
                let pos = if self.input.captured { None } else { self.position(at) };
                if let Some(key) = self.session() {
                    self.last = pos;
                    ui::motion(key, pos);
                    self.input.swallow(code, down);
                    ui::button(key, code, down);
                } else if gameinput::mnk::enabled() && gameinput::mnk::in_menu() {
                    self.input.swallow(code, down);
                } else {
                    let w = self.input.button(code, down);
                    if w == Want::Capture {
                        self.denied = false;
                    }
                    self.act(w);
                }
            }
            Event::Motion { at, rel } => {
                if self.input.captured {
                    if self.input.focused && rel != [0.; 2] {
                        gameinput::add_mouse_motion(rel[0], rel[1]);
                    }
                } else {
                    let arrived = !self.over;
                    self.over = true;
                    let pos = self.position(at);
                    if let Some(key) = self.session() {
                        self.last = pos;
                        ui::motion(key, pos);
                        self.wheel.observe_pointer(key, pos);
                    }
                    if arrived {
                        self.follow();
                    }
                }
            }
            Event::Wheel { at, notches, whole } => {
                if self.input.captured {
                    if !self.input.focused {
                        return;
                    }
                    self.fraction += notches;
                    let n = self.fraction.trunc().clamp(-8., 8.) as i32;
                    self.fraction %= 1.;
                    if self.input.wheel(n) {
                        gameinput::add_wheel(n);
                    }
                } else {
                    let pos = self.position(at);
                    self.menu_wheel(notches, pos, whole);
                }
            }
            Event::Focus(now) => self.focus(now),
            Event::Pointer(inside) => {
                if inside {
                    self.over = true;
                    self.follow();
                } else if self.over {
                    self.over = false;
                    if self.session.is_some() {
                        ui::cancel();
                    }
                    self.reset_pointer();
                    self.denied = false;
                }
            }
            Event::Viewport { content, rect } => {
                if self.view != Some((content, rect)) {
                    if self.session.is_some() {
                        ui::cancel();
                    }
                    self.reset_pointer();
                    self.view = Some((content, rect));
                }
            }
            Event::Captured(on) => {
                if on && self.pending {
                    self.pending = false;
                    self.reset_pointer();
                    self.input.set_captured(true);
                    gameinput::set_mouse_captured(true, "relative mouse mode; F11 releases");
                } else if !on && self.pending {
                    // Refused (as a lock the compositor denies): no retry until another click.
                    self.pending = false;
                    self.denied = true;
                } else if !on && self.input.captured {
                    self.release("relative mouse mode ended");
                }
            }
            Event::Close => {
                self.closing = true;
                self.post_close();
                // Not in this crate's tests: a close there would end the test run.
                #[cfg(not(test))]
                nativ64::windowing::end_after_close();
            }
        }
    }

    fn post_close(&mut self) {
        if let (true, Some(h)) = (self.closing, self.hwnd) {
            self.messages.push(Msg::new(h, WM_CLOSE, 0, 0));
            self.closing = false;
        }
    }

    fn focus(&mut self, now: bool) {
        if let Some(h) = self.hwnd {
            if let Some(m) = activate_msg(h, self.active, now) {
                self.active = now;
                self.messages.push(m);
            }
        }
        self.input.focused = now;
        if now {
            key_event(KeyEvent::Focus(true));
            self.follow();
        } else {
            self.input.swallowed.clear();
            self.input.keyboard_left();
            if !self.input.captured {
                self.input.publish_keys();
            }
            if gameinput::mnk::enabled() {
                ui::cancel();
            }
            key_event(KeyEvent::Focus(false));
            self.release("focus lost");
        }
    }

    fn act(&mut self, w: Want) {
        match w {
            Want::Publish => self.input.publish_keys(),
            Want::Capture => self.capture(),
            Want::Release(why) => self.release(why),
            Want::Nothing => {}
        }
    }

    fn capture(&mut self) {
        if !self.input.kbm
            || self.input.captured
            || self.pending
            || self.denied
            || !self.input.focused
            || !self.over
        {
            return;
        }
        self.pending = true;
        (self.owner.set_relative)(true);
    }

    fn release(&mut self, why: &'static str) {
        self.reset_pointer();
        self.denied = false;
        let asked = std::mem::take(&mut self.pending);
        if self.input.captured {
            self.input.set_captured(false);
            gameinput::set_mouse_captured(false, why);
            self.input.publish_keys();
        }
        if asked || !self.input.captured {
            (self.owner.set_relative)(false);
        }
    }

    /// Darner's mode: the mouse goes with the title's menus and comes back after them.
    fn follow(&mut self) {
        if gameinput::mnk::enabled() {
            if gameinput::mnk::in_menu() {
                self.denied = false;
                if self.input.captured || self.pending {
                    self.release("title menu");
                }
            } else if self.input.resume {
                self.capture();
            }
        }
    }

    fn reset_pointer(&mut self) {
        self.wheel = ScrollFrame::default();
        self.fraction = 0.;
        self.session = None;
        self.last = None;
    }

    /// The pointer's place in the title's picture (for its menus).
    fn position(&self, at: [f64; 2]) -> Option<ui::Position> {
        let (content, r) = self.view?;
        let (ww, wh) = (f64::from(self.window.0), f64::from(self.window.1));
        if ww <= 0. || wh <= 0. {
            return None;
        }
        let fit = (
            (r[0] * ww).round() as u32,
            (r[1] * wh).round() as u32,
            ((r[2] * ww).round() as u32).max(1),
            ((r[3] * wh).round() as u32).max(1),
        );
        fitted(at, fit, content)
    }

    fn session(&mut self) -> Option<ui::Session> {
        let current = if self.input.ui_route(self.pending, gameinput::mnk::enabled()) {
            ui::session()
        } else {
            None
        };
        if self.session != current {
            self.reset_pointer();
            self.session = current;
        }
        current
    }

    fn menu_wheel(&mut self, steps: f64, pos: Option<ui::Position>, whole: bool) {
        if steps == 0. {
            return;
        }
        if let Some(key) = self.session() {
            if self.last.is_some() && self.last != pos {
                ui::motion(key, pos);
            }
            self.last = pos;
            if let Some(f) = self.wheel.start_axis(key, pos) {
                if whole {
                    f.discrete = Some(-steps as i32)
                } else {
                    f.value = -10. * steps
                }
                f.deliver(key);
            }
        }
    }
}

/// The title's side of the owner's window: its messages, at every peek.
struct Backend {
    owner: Owner,
}

impl WindowBackend for Backend {
    fn on_create(&mut self, hwnd: usize, _w: i32, _h: i32, _title: &str) {
        if let Some(s) = lock().as_mut() {
            if s.hwnd.is_none() {
                s.hwnd = Some(hwnd);
                s.post_close();
            }
        }
    }
    fn on_show(&mut self, _hwnd: usize, _visible: bool) {}
    fn on_destroy(&mut self, hwnd: usize) {
        if let Some(s) = lock().as_mut() {
            if s.hwnd == Some(hwnd) {
                s.release("window destroyed");
                s.hwnd = None;
                s.active = false;
                s.messages.retain(|m| m.hwnd != hwnd);
            }
        }
    }
    fn poll_events(&mut self) -> Vec<Msg> {
        // The owner hands its events to `event`, which takes the state's lock: not held here.
        (self.owner.pump)();
        let mut g = lock();
        let Some(s) = g.as_mut() else {
            return Vec::new();
        };
        s.follow();
        std::mem::take(&mut s.messages)
    }
    fn client_size(&self, hwnd: usize) -> Option<(i32, i32)> {
        let g = lock();
        let s = g.as_ref()?;
        (s.hwnd == Some(hwnd) && s.window.0 > 0).then(|| (s.window.0 as i32, s.window.1 as i32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nativ64::windowing::{WA_ACTIVE, WM_ACTIVATE};
    use std::sync::atomic::{AtomicI32, Ordering};

    static RELATIVE: AtomicI32 = AtomicI32::new(-1);
    fn no_pump() {}
    fn relative(on: bool) {
        RELATIVE.store(i32::from(on), Ordering::SeqCst);
    }
    const OWNER: Owner = Owner { pump: no_pump, set_relative: relative };
    const W: (u32, u32) = (1280, 720);

    #[test]
    fn usages_are_the_kernels_evdev_codes() {
        // a, w, s, d, Enter, Escape, Space, F10, [, ], arrows, Left Shift, Right Ctrl
        for (usage, code) in [
            (0x04, 30), (0x1a, 17), (0x16, 31), (0x07, 32), (0x28, 28), (0x29, 1), (0x2c, 57),
            (0x43, 68), (0x2f, 26), (0x30, 27), (0x52, 103), (0x51, 108), (0x50, 105), (0x4f, 106),
            (0xe1, 42), (0xe4, 97),
        ] {
            assert_eq!(evdev_of_usage(usage), code, "usage {usage:#x}");
        }
        assert_eq!(evdev_of_usage(0x01), 0);
        assert_eq!(evdev_of_usage(0x200), 0);
    }

    // One test: the state and gameinput are process-wide.
    #[test]
    fn events_reach_gameinput_and_close_reaches_the_title() {
        // The key observer is process-wide: not while its own test records.
        let _lock = super::super::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut b = install_with(OWNER, true, None);
        b.on_create(0x1_0000, 1280, 720, "title");
        // Focus: WM_ACTIVATE, as the other backends post it.
        event(Event::Focus(true), W);
        assert_eq!(
            b.poll_events().iter().map(|m| (m.message, m.wparam)).collect::<Vec<_>>(),
            [(WM_ACTIVATE, WA_ACTIVE)]
        );
        // W and Enter (HID usages): the left stick up and A, through the shared key map.
        event(Event::Key { usage: 0x1a, down: true, repeat: false }, W);
        event(Event::Key { usage: 0x28, down: true, repeat: false }, W);
        event(Event::Key { usage: 0x28, down: true, repeat: true }, W);
        let st = gameinput::keyboard_mouse();
        assert_eq!(st.axes.left_y, 1.0);
        assert_eq!(st.buttons, gameinput::A);
        event(Event::Key { usage: 0x28, down: false, repeat: false }, W);
        assert_eq!(gameinput::keyboard_mouse().buttons, 0);
        // Motion before the capture moves nothing; a left click over the window asks for it.
        event(Event::Motion { at: [10., 10.], rel: [5., 0.] }, W);
        assert_eq!(gameinput::keyboard_mouse().mouse_speed, (0., 0.));
        event(Event::Button { button: 1, down: true, at: [10., 10.] }, W);
        assert_eq!(RELATIVE.load(Ordering::SeqCst), 1, "relative mouse mode asked for");
        assert!(!gameinput::keyboard_mouse().mouse_captured, "not before the owner confirms");
        event(Event::Button { button: 1, down: false, at: [10., 10.] }, W);
        event(Event::Captured(true), W);
        assert!(gameinput::keyboard_mouse().mouse_captured);
        // Captured: relative counts turn the right stick; the right button is the left trigger.
        event(Event::Motion { at: [10., 10.], rel: [40., -20.] }, W);
        let (vx, vy) = gameinput::keyboard_mouse().mouse_speed;
        assert!(vx > 0. && vy < 0., "{vx} {vy}");
        event(Event::Button { button: 3, down: true, at: [0.; 2] }, W);
        assert_eq!(gameinput::keyboard_mouse().axes.left_trigger, 1.0);
        // F11 lets the mouse go (and the buttons held with it).
        event(Event::Key { usage: 0x44, down: true, repeat: false }, W);
        assert_eq!(RELATIVE.load(Ordering::SeqCst), 0, "relative mouse mode ended");
        let st = gameinput::keyboard_mouse();
        assert!(!st.mouse_captured);
        assert_eq!(st.axes.left_trigger, 0.0);
        // A focus loss: every key up, WM_ACTIVATE off.
        event(Event::Focus(false), W);
        assert_eq!(gameinput::keyboard_mouse().axes.left_y, 0.0);
        // Close: the title's window gets WM_CLOSE, as closing nativ64's own window posts it.
        event(Event::Close, W);
        let msgs: Vec<_> = b.poll_events().iter().map(|m| (m.hwnd, m.message)).collect();
        assert_eq!(msgs, [(0x1_0000, WM_ACTIVATE), (0x1_0000, WM_CLOSE)]);
        assert_eq!(b.client_size(0x1_0000), Some((1280, 720)));
        b.on_destroy(0x1_0000);
        *lock() = None;
    }
}
