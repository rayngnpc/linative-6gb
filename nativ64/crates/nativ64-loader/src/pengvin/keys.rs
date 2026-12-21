//! The window's input as the mods see it: Windows virtual-key codes, the pointer in the output's
//! pixels, the mods' hotkeys (actions), and what the mods keep from the title (focus and block
//! flags). The runner hands each window event to [`input`] before the title gets it.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

use super::abi::*;

/// A window event, as the runner has it.
#[derive(Clone, Copy, Debug)]
pub enum Input {
    /// A key by its USB HID usage (keyboard page).
    Key { usage: u32, down: bool, repeat: bool },
    /// A mouse button: 1 left, 2 middle, 3 right.
    Button { button: u32, down: bool },
    /// The pointer at `at` in the window's pixels, moved by `rel`.
    Motion { at: [f64; 2], rel: [f64; 2] },
    /// Wheel notches away from the user.
    Wheel { notches: f64 },
    /// The window's size in pixels.
    Window { width: u32, height: u32 },
    /// Where the picture is shown in the window, as fractions: left, top, width, height.
    Viewport { rect: [f64; 4] },
    /// The window got or lost the keyboard.
    Focus(bool),
}

static KEYS: [AtomicBool; 256] = [const { AtomicBool::new(false) }; 256];
static BUTTONS: AtomicU8 = AtomicU8::new(0);
static FOCUSED: AtomicBool = AtomicBool::new(true);
/// Mods holding the input focus, one bit each.
static FOCUS: AtomicU64 = AtomicU64::new(0);
/// The block flags of `block_title`, and when they were set (they lapse after a frame or two).
static BLOCK: AtomicU32 = AtomicU32::new(0);
static BLOCK_AT: Mutex<Option<Instant>> = Mutex::new(None);
const BLOCK_LAPSE_MS: u128 = 250;

struct Pointer {
    at: [f64; 2],
    window: (u32, u32),
    viewport: [f64; 4],
}
static POINTER: Mutex<Pointer> = Mutex::new(Pointer { at: [0.0; 2], window: (0, 0), viewport: [0.0, 0.0, 1.0, 1.0] });

/// The pad as the mods last saw it (before they changed it), once there was one.
static PAD: Mutex<Option<Pad>> = Mutex::new(None);
/// The pad's buttons down at the last state, and those an action's chord keeps from the title
/// until they are let go.
static PAD_DOWN: AtomicU32 = AtomicU32::new(0);
static PAD_KEPT: AtomicU32 = AtomicU32::new(0);

pub(crate) fn next_frame() {}

/// Whether all of a pad chord's buttons are down (an empty chord never is).
pub(crate) fn pad_held(chord: u32) -> bool {
    let c = chord & PAD_ALL_BUTTONS;
    c != 0 && PAD_DOWN.load(Ordering::Acquire) & c == c
}

/// The pad of `slot` (only slot 0 is there) as the mods last saw it.
pub(crate) fn pad_state(slot: u32) -> Option<Pad> {
    if slot != 0 {
        return None;
    }
    *PAD.lock().unwrap_or_else(|e| e.into_inner())
}

/// One state of the pad, before the title reads it: the actions whose pad chord it completes run,
/// each mod sees it (and may release buttons or centre sticks), and the mods' blocks apply. `pad`
/// is left as the title gets it.
pub fn pad(pad: &mut Pad) {
    *PAD.lock().unwrap_or_else(|e| e.into_inner()) = Some(*pad);
    let buttons = pad.buttons & PAD_ALL_BUTTONS;
    let rose = buttons & !PAD_DOWN.swap(buttons, Ordering::AcqRel);
    let mut kept = PAD_KEPT.load(Ordering::Acquire) & buttons;
    if rose != 0 {
        for (i, _, chord, consume, callback, user, _) in super::actions_snapshot() {
            let c = chord.buttons & PAD_ALL_BUTTONS;
            // The chord's last button down, the others held.
            if c != 0 && buttons & c == c && rose & c != 0 {
                if let Some(f) = callback {
                    // SAFETY: a mod's action callback.
                    unsafe { f(user, i as u32 + 1) };
                }
                if consume {
                    kept |= c;
                }
            }
        }
    }
    PAD_KEPT.store(kept, Ordering::Release);
    let mut hidden = kept;
    for (_, c) in super::mods_callbacks() {
        if let Some(f) = c.on_gamepad {
            // SAFETY: a mod's pad callback, with the pad it may change.
            hidden |= unsafe { f(c.user, 0, true, pad) };
        }
    }
    let block = blocked();
    if block & BLOCK_ALL_PAD != 0 {
        *pad = Pad::default();
        return;
    }
    if block & BLOCK_PAD_NAV != 0 {
        hidden |= PAD_NAV_MASK;
    }
    pad.buttons &= !hidden;
}

pub(crate) fn key_down(vk: u8) -> bool {
    KEYS[vk as usize].load(Ordering::Relaxed)
}

pub(crate) fn window_focused() -> bool {
    FOCUSED.load(Ordering::Relaxed)
}

/// A mod takes (or gives back) the input focus. The pointer shows while any mod has it.
pub(crate) fn set_focus(owner: usize, on: bool) -> bool {
    let bit = 1u64 << (owner % 64);
    let before = if on { FOCUS.fetch_or(bit, Ordering::AcqRel) } else { FOCUS.fetch_and(!bit, Ordering::AcqRel) };
    let after = if on { before | bit } else { before & !bit };
    if (before == 0) != (after == 0) {
        cursor(after != 0);
    }
    true
}

pub(crate) fn focus_held(owner: usize) -> bool {
    FOCUS.load(Ordering::Acquire) & (1u64 << (owner % 64)) != 0
}

pub(crate) fn cursor(visible: bool) {
    if let Some(f) = super::platform().cursor {
        f(visible);
    }
}

pub(crate) fn block(mask: u32) {
    BLOCK.store(mask, Ordering::Release);
    *BLOCK_AT.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
}

/// The block flags in force now: a mod's focus keeps keyboard and mouse; `block_title` lapses.
pub fn blocked() -> u32 {
    let focus = if FOCUS.load(Ordering::Acquire) != 0 { BLOCK_KEYBOARD | BLOCK_MOUSE } else { 0 };
    let recent = BLOCK_AT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_some_and(|t| t.elapsed().as_millis() < BLOCK_LAPSE_MS);
    focus | if recent { BLOCK.load(Ordering::Acquire) } else { 0 }
}

/// The pointer in the output's pixels.
pub(crate) fn pointer() -> Option<(f32, f32)> {
    let p = POINTER.lock().unwrap_or_else(|e| e.into_inner());
    let (ww, wh) = p.window;
    if ww == 0 || wh == 0 {
        return None;
    }
    let (ow, oh) = super::platform().output_size.map(|f| f()).filter(|&(w, h)| w > 0 && h > 0).unwrap_or((ww, wh));
    let [vx, vy, vw, vh] = p.viewport;
    if vw <= 0.0 || vh <= 0.0 {
        return None;
    }
    let fx = (p.at[0] / f64::from(ww) - vx) / vw;
    let fy = (p.at[1] / f64::from(wh) - vy) / vh;
    Some(((fx * f64::from(ow)) as f32, (fy * f64::from(oh)) as f32))
}

fn modifiers() -> u8 {
    let mut m = 0;
    if key_down(VK_CONTROL) {
        m |= MOD_CTRL;
    }
    if key_down(VK_SHIFT) {
        m |= MOD_SHIFT;
    }
    if key_down(VK_MENU) {
        m |= MOD_ALT;
    }
    m
}

static REPEATS: Mutex<(u8, u16)> = Mutex::new((0, 0));

/// Gives a window event to the mods. True: keep it from the title.
pub fn input(e: Input) -> bool {
    match e {
        Input::Key { usage, down, repeat } => {
            let Some(vk) = vk_of_usage(usage) else { return false };
            set_key(vk, down);
            let repeats = {
                let mut r = REPEATS.lock().unwrap_or_else(|e| e.into_inner());
                if down && repeat && r.0 == vk {
                    r.1 = r.1.saturating_add(1);
                } else {
                    *r = (vk, 0);
                }
                r.1
            };
            key(vk, down, repeats)
        }
        Input::Button { button, down } => {
            let bit = match button {
                1 => 1u8,
                3 => 2,
                2 => 4,
                _ => return false,
            };
            let b = if down { BUTTONS.fetch_or(bit, Ordering::AcqRel) | bit } else { BUTTONS.fetch_and(!bit, Ordering::AcqRel) & !bit };
            mouse(b, 0, 0, 0) || (down && blocked() & BLOCK_MOUSE != 0)
        }
        Input::Motion { at, rel } => {
            POINTER.lock().unwrap_or_else(|e| e.into_inner()).at = at;
            mouse(BUTTONS.load(Ordering::Acquire), rel[0] as i32, rel[1] as i32, 0) || blocked() & BLOCK_MOUSE != 0
        }
        Input::Wheel { notches } => {
            mouse(BUTTONS.load(Ordering::Acquire), 0, 0, (notches * 120.0) as i32) || blocked() & BLOCK_MOUSE != 0
        }
        Input::Window { width, height } => {
            POINTER.lock().unwrap_or_else(|e| e.into_inner()).window = (width, height);
            false
        }
        Input::Viewport { rect } => {
            POINTER.lock().unwrap_or_else(|e| e.into_inner()).viewport = rect;
            false
        }
        Input::Focus(on) => {
            FOCUSED.store(on, Ordering::Relaxed);
            if !on {
                for k in &KEYS {
                    k.store(false, Ordering::Relaxed);
                }
                BUTTONS.store(0, Ordering::Relaxed);
            }
            false
        }
    }
}

fn set_key(vk: u8, down: bool) {
    KEYS[vk as usize].store(down, Ordering::Relaxed);
    // The sided modifiers also count as the plain ones.
    let plain = match vk {
        VK_LSHIFT | VK_RSHIFT => Some((VK_SHIFT, [VK_LSHIFT, VK_RSHIFT])),
        VK_LCONTROL | VK_RCONTROL => Some((VK_CONTROL, [VK_LCONTROL, VK_RCONTROL])),
        VK_LMENU | VK_RMENU => Some((VK_MENU, [VK_LMENU, VK_RMENU])),
        _ => None,
    };
    if let Some((p, [a, b])) = plain {
        KEYS[p as usize].store(key_down(a) || key_down(b), Ordering::Relaxed);
    }
}

/// A key to the actions, then to each mod; true when one kept it, or a mod blocks the keyboard.
fn key(vk: u8, down: bool, repeats: u16) -> bool {
    let mods = modifiers();
    let mut kept = false;
    if down && repeats == 0 {
        for (i, chord, _, consume, callback, user, _) in super::actions_snapshot() {
            if chord.vk != 0 && chord.vk == vk && chord.modifiers == mods {
                if let Some(f) = callback {
                    // SAFETY: a mod's action callback.
                    unsafe { f(user, i as u32 + 1) };
                }
                kept |= consume;
            }
        }
    }
    for (_, c) in super::mods_callbacks() {
        if let Some(f) = c.on_key {
            // SAFETY: a mod's key callback.
            kept |= unsafe { f(c.user, vk, down, repeats, mods) };
        }
    }
    kept || (down && blocked() & BLOCK_KEYBOARD != 0)
}

fn mouse(buttons: u8, dx: i32, dy: i32, wheel: i32) -> bool {
    let mut kept = false;
    for (_, c) in super::mods_callbacks() {
        if let Some(f) = c.on_mouse {
            // SAFETY: a mod's mouse callback.
            kept |= unsafe { f(c.user, buttons, dx, dy, wheel) };
        }
    }
    kept
}

pub(crate) const VK_SHIFT: u8 = 0x10;
pub(crate) const VK_CONTROL: u8 = 0x11;
pub(crate) const VK_MENU: u8 = 0x12;
const VK_LSHIFT: u8 = 0xA0;
const VK_RSHIFT: u8 = 0xA1;
const VK_LCONTROL: u8 = 0xA2;
const VK_RCONTROL: u8 = 0xA3;
const VK_LMENU: u8 = 0xA4;
const VK_RMENU: u8 = 0xA5;

/// The Windows virtual-key code of a USB HID keyboard usage, for the keys a mod may bind.
pub fn vk_of_usage(usage: u32) -> Option<u8> {
    Some(match usage {
        0x04..=0x1D => b'A' + (usage - 0x04) as u8,
        0x1E..=0x26 => b'1' + (usage - 0x1E) as u8,
        0x27 => b'0',
        0x28 => 0x0D, // Return
        0x29 => 0x1B, // Escape
        0x2A => 0x08, // Backspace
        0x2B => 0x09, // Tab
        0x2C => 0x20, // Space
        0x2D => 0xBD, // -
        0x2E => 0xBB, // =
        0x2F => 0xDB, // [
        0x30 => 0xDD, // ]
        0x31 => 0xDC, // backslash
        0x33 => 0xBA, // ;
        0x34 => 0xDE, // '
        0x35 => 0xC0, // `
        0x36 => 0xBC, // ,
        0x37 => 0xBE, // .
        0x38 => 0xBF, // /
        0x39 => 0x14, // Caps Lock
        0x3A..=0x45 => 0x70 + (usage - 0x3A) as u8, // F1..F12
        0x48 => 0x13, // Pause
        0x49 => 0x2D, // Insert
        0x4A => 0x24, // Home
        0x4B => 0x21, // Page Up
        0x4C => 0x2E, // Delete
        0x4D => 0x23, // End
        0x4E => 0x22, // Page Down
        0x4F => 0x27, // Right
        0x50 => 0x25, // Left
        0x51 => 0x28, // Down
        0x52 => 0x26, // Up
        0x54 => 0x6F, // keypad /
        0x55 => 0x6A, // keypad *
        0x56 => 0x6D, // keypad -
        0x57 => 0x6B, // keypad +
        0x58 => 0x0D, // keypad Enter
        0x59..=0x61 => 0x61 + (usage - 0x59) as u8, // keypad 1..9
        0x62 => 0x60, // keypad 0
        0x63 => 0x6E, // keypad .
        0xE0 => VK_LCONTROL,
        0xE1 => VK_LSHIFT,
        0xE2 => VK_LMENU,
        0xE4 => VK_RCONTROL,
        0xE5 => VK_RSHIFT,
        0xE6 => VK_RMENU,
        _ => return None,
    })
}

/// A key's name for a binding's text ("F5", "Ctrl+K").
pub(crate) fn name_of_vk(vk: u8) -> String {
    match vk {
        b'A'..=b'Z' | b'0'..=b'9' => (vk as char).to_string(),
        0x70..=0x7B => format!("F{}", vk - 0x6F),
        0x0D => "Enter".into(),
        0x1B => "Esc".into(),
        0x08 => "Backspace".into(),
        0x09 => "Tab".into(),
        0x20 => "Space".into(),
        0x2D => "Insert".into(),
        0x2E => "Delete".into(),
        0x24 => "Home".into(),
        0x23 => "End".into(),
        0x21 => "Page Up".into(),
        0x22 => "Page Down".into(),
        0x25 => "Left".into(),
        0x26 => "Up".into(),
        0x27 => "Right".into(),
        0x28 => "Down".into(),
        0x60..=0x69 => format!("Num {}", vk - 0x60),
        _ => format!("key {vk:#04x}"),
    }
}
