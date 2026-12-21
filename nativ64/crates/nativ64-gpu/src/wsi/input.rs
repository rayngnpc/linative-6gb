//! Physical input state shared by host window adapters.
use nativ64::gameinput::{self, menumouse as ui};

// evdev codes of the keyboard/mouse fallback (`NATIV64_KBM`).
pub(super) const KEY_W: u32 = 17;
pub(super) const KEY_A: u32 = 30;
pub(super) const KEY_S: u32 = 31;
pub(super) const KEY_D: u32 = 32;
pub(super) const KEY_R: u32 = 19;
pub(super) const KEY_F: u32 = 33;
pub(super) const KEY_C: u32 = 46;
pub(super) const KEY_LEFTSHIFT: u32 = 42;
/// Ends the mouse capture (F10 is the settings menus' key).
pub(super) const KEY_F11: u32 = 87;
pub(super) const BTN_LEFT: u32 = 0x110;
pub(super) const BTN_RIGHT: u32 = 0x111;
pub(super) const BTN_MIDDLE: u32 = 0x112;
pub(super) const BTN_SIDE: u32 = gameinput::bindings::BTN_SIDE;
pub(super) const BTN_EXTRA: u32 = gameinput::bindings::BTN_EXTRA;

/// The gamepad bit of a Linux evdev key code (0 when the key does nothing). `kbm` adds the
/// stick clicks (Left Shift, C).
pub(super) fn key_button(code: u32, kbm: bool) -> u32 {
    match code {
        KEY_LEFTSHIFT if kbm => gameinput::LEFT_THUMB,
        KEY_C if kbm => gameinput::RIGHT_THUMB,
        28 | 57 => gameinput::A, // Enter, Space
        1 | 14 => gameinput::B,  // Escape, Backspace
        45 => gameinput::X,      // X
        21 => gameinput::Y,      // Y
        103 => gameinput::UP,
        108 => gameinput::DOWN,
        105 => gameinput::LEFT,
        106 => gameinput::RIGHT,
        15 => gameinput::VIEW,           // Tab
        50 => gameinput::MENU,           // M
        16 => gameinput::LEFT_SHOULDER,  // Q
        18 => gameinput::RIGHT_SHOULDER, // E
        _ => 0,
    }
}

/// The buttons held for a set of pressed evdev codes.
pub(super) fn keys_mask(pressed: &[u32], kbm: bool) -> u32 {
    pressed.iter().fold(0, |m, &c| m | key_button(c, kbm))
}

/// The left stick and triggers for a set of pressed keys and mouse buttons: W/A/S/D full
/// deflection (opposite keys cancel, diagonals on the unit circle), F / R the left / right
/// trigger, the right / left mouse button too.
pub(super) fn key_axes(pressed: &[u32], mouse: &[u32]) -> gameinput::KeyAxes {
    let held = |c| pressed.contains(&c);
    let axis = |pos, neg| f32::from(i8::from(held(pos)) - i8::from(held(neg)));
    let (mut x, mut y) = (axis(KEY_D, KEY_A), axis(KEY_W, KEY_S));
    if x != 0.0 && y != 0.0 {
        x *= std::f32::consts::FRAC_1_SQRT_2;
        y *= std::f32::consts::FRAC_1_SQRT_2;
    }
    let trigger = |key, button| f32::from(u8::from(held(key) || mouse.contains(&button)));
    gameinput::KeyAxes {
        left_x: x,
        left_y: y,
        left_trigger: trigger(KEY_F, BTN_RIGHT),
        right_trigger: trigger(KEY_R, BTN_LEFT),
        ..gameinput::KeyAxes::default()
    }
}

/// What an input event asks of the window backend.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Want {
    Nothing,
    /// Hand the buttons and axes to gameinput.
    Publish,
    /// Lock the pointer (a left click while not captured).
    Capture,
    /// End the capture.
    Release(&'static str),
}

/// Keys and mouse buttons held, and whether the pointer is captured: everything about input
/// that needs no compositor.
#[derive(Debug, Default)]
pub(super) struct Input {
    /// The keyboard/mouse fallback is on (`NATIV64_KBM`).
    pub(super) kbm: bool,
    /// Mouse look is possible (both pointer protocols bound and a pointer held).
    pub(super) mouse_look: bool,
    pub(super) pressed: Vec<u32>,
    /// Mouse buttons held while captured.
    pub(super) mouse: Vec<u32>,
    pub(super) swallowed: Vec<u32>,
    /// The compositor has locked the pointer for us.
    pub(super) captured: bool,
    /// The PC key map (`NATIV64_CONTROLS=pc`), with the fallback only.
    pub(super) pc: Option<&'static gameinput::bindings::PcControls>,
    /// The window has the keyboard.
    pub(super) focused: bool,
    /// Darner's mode: the player has not let the mouse go with F11 since the last capture.
    pub(super) resume: bool,
}

impl Input {
    pub(super) fn new(kbm: bool) -> Input {
        Input {
            kbm,
            // Darner's mode takes the mouse without a click
            resume: true,
            ..Input::default()
        }
    }

    /// With the PC key map (when the fallback is on).
    pub(super) fn with_pc(mut self, pc: Option<&'static gameinput::bindings::PcControls>) -> Input {
        if self.kbm {
            self.pc = pc;
        } else if pc.is_some() {
            eprintln!("nativ64-gpu: wayland: NATIV64_KBM=0: the PC key map (NATIV64_CONTROLS) is not used");
        }
        self
    }

    pub(super) fn publish_keys(&self) {
        gameinput::set_keys_held(&self.pressed, &self.mouse);
        gameinput::set_keyboard_buttons(self.buttons());
        if self.kbm {
            gameinput::set_keyboard_axes(self.axes());
        }
    }

    pub(super) fn buttons(&self) -> u32 {
        if let Some(pc) = self.pc {
            return pc.mask(&self.pressed, &self.mouse);
        }
        let middle = self.mouse.contains(&BTN_MIDDLE) && self.kbm;
        keys_mask(&self.pressed, self.kbm) | if middle { gameinput::RIGHT_THUMB } else { 0 }
    }

    pub(super) fn axes(&self) -> gameinput::KeyAxes {
        match self.pc {
            Some(pc) => pc.axes(&self.pressed, &self.mouse),
            None if self.kbm => key_axes(&self.pressed, &self.mouse),
            None => gameinput::KeyAxes::default(),
        }
    }

    /// Wheel notches (positive away from the player): taken only while captured, with the PC
    /// map or while a script grabs the input (`gameinput::grab`).
    pub(super) fn wheel(&self, notches: i32) -> bool {
        self.captured && (self.pc.is_some() || gameinput::grab::grabbed()) && notches != 0
    }

    pub(super) fn key(&mut self, code: u32, down: bool) -> Want {
        if self.kbm && code == KEY_F11 {
            // also drops a lock asked for and not active yet
            return if down {
                self.resume = false;
                Want::Release("F11")
            } else {
                Want::Nothing
            };
        }
        if down && self.captured && gameinput::mnk::enabled() {
            match code {
                gameinput::mnk::KEY_SENS_DOWN => _ = gameinput::mnk::adjust_sensitivity(1.0 / 1.15),
                gameinput::mnk::KEY_SENS_UP => _ = gameinput::mnk::adjust_sensitivity(1.15),
                _ => {}
            }
        }
        if apply_key(&mut self.pressed, code, down) {
            Want::Publish
        } else {
            Want::Nothing
        }
    }

    /// The keyboard left the window: every key is up and the capture (or a lock asked for)
    /// ends.
    pub(super) fn keyboard_left(&mut self) -> Want {
        self.pressed.clear();
        if self.kbm {
            Want::Release("focus lost")
        } else {
            Want::Publish
        }
    }

    /// A mouse button: while captured it is held; otherwise a left click asks for the capture
    /// (that click and its release press nothing).
    pub(super) fn ui_route(&self, pending: bool, confirmed: bool) -> bool {
        self.kbm && self.focused && !pending && !self.captured && confirmed
    }

    pub(super) fn swallow(&mut self, code: u32, down: bool) {
        apply_key(&mut self.swallowed, code, down);
    }

    pub(super) fn button(&mut self, code: u32, down: bool) -> Want {
        if self.swallowed.contains(&code) {
            self.swallow(code, down);
            return Want::Nothing;
        }
        if !self.kbm || !self.mouse_look {
            return Want::Nothing;
        }
        if !self.captured {
            return if down && code == BTN_LEFT {
                self.resume = true;
                Want::Capture
            } else {
                Want::Nothing
            };
        }
        let side = matches!(code, BTN_SIDE | BTN_EXTRA)
            && (self.pc.is_some() || gameinput::mnk::enabled());
        if (side || matches!(code, BTN_LEFT | BTN_RIGHT | BTN_MIDDLE))
            && apply_key(&mut self.mouse, code, down)
        {
            Want::Publish
        } else {
            Want::Nothing
        }
    }

    /// The capture started or ended; an end lets go of the mouse buttons.
    pub(super) fn set_captured(&mut self, on: bool) {
        self.captured = on;
        if !on {
            self.mouse.clear();
        }
    }
}

/// Press or release `code` in the set; true when the set changed (repeats change nothing).
pub(super) fn apply_key(pressed: &mut Vec<u32>, code: u32, down: bool) -> bool {
    match (pressed.iter().position(|&c| c == code), down) {
        (None, true) => {
            pressed.push(code);
            true
        }
        (Some(i), false) => {
            pressed.swap_remove(i);
            true
        }
        _ => false,
    }
}

#[derive(Default)]
pub(super) struct ScrollFrame {
    pub(super) fit: Option<([u32; 2], Option<[f32; 4]>)>,
    pub(super) pivot: Option<ui::Position>,
    pub(super) provisional: Option<ui::Position>,
    pub(super) value: f64,
    pub(super) discrete: Option<i32>,
    pub(super) remainder: f64,
}
impl ScrollFrame {
    pub(super) fn observe(
        &mut self,
        point: Option<(ui::Position, Option<[f32; 4]>)>,
    ) -> Option<ui::Position> {
        let fit = point.map(|(p, root)| (p.output, root));
        // The first fraction after pad handback may precede the stage probe.
        // Carry it into the verified fit only if its own pivot is eligible.
        let promoted = self
            .provisional
            .zip(point)
            .is_some_and(|(axis, (p, root))| {
                axis.output == p.output
                    && root.is_some_and(|r| ui::stage(axis.norm, axis.output, r).is_some())
            });
        if self.fit != fit && !promoted {
            *self = Self::default();
        }
        self.fit = fit;
        if promoted {
            self.provisional = None;
        }
        point.map(|(p, _)| p)
    }
    pub(super) fn axis(&mut self, p: ui::Position) {
        if matches!(self.fit, Some((_, None))) {
            // Motion and frame-boundary probes are not new axis events. Keep
            // this event's pixel until its fit is known, including fractions
            // left after delivery. Don't mix fractions from unverified pixels.
            if self.pivot.is_some() {
                return;
            }
            if self.provisional != Some(p) {
                self.remainder = 0.;
            }
            self.provisional = Some(p);
        }
        self.pivot = Some(p);
    }
    pub(super) fn observe_pointer(
        &mut self,
        key: ui::Session,
        pos: Option<ui::Position>,
    ) -> Option<ui::Position> {
        self.observe(pos.and_then(|p| ui::scroll_position(key, p)))
    }
    pub(super) fn start_axis(
        &mut self,
        key: ui::Session,
        pos: Option<ui::Position>,
    ) -> Option<&mut Self> {
        let pivot = self.observe_pointer(key, pos)?;
        self.axis(pivot);
        Some(self)
    }
    pub(super) fn end_frame(&mut self, key: ui::Session, pos: Option<ui::Position>) {
        self.observe_pointer(key, pos);
        self.deliver(key);
    }
    pub(super) fn deliver(&mut self, key: ui::Session) {
        let n = self.finish();
        if let Some(p) = self.pivot.take() {
            ui::scroll_at(key, p, n);
        }
    }
    pub(super) fn finish(&mut self) -> i32 {
        let v = std::mem::take(&mut self.value);
        if let Some(n) = self.discrete.take() {
            self.remainder = 0.;
            return n.saturating_neg();
        }
        self.remainder += v;
        let n = (self.remainder / 10.).trunc();
        self.remainder %= 10.;
        -(n.clamp(-8., 8.) as i32)
    }
}
