//! The gamepad's controls, and which keys drive each one in the key map in use: for prompts
//! that name the key instead of the pad's button ([`prompt_keys`]).
//!
//! `PadControl` is larp's (`crates/larp-core/src/pad.rs`, GPL-3.0, from Darner); the keys are
//! this crate's evdev codes, which are places on the keyboard (a US layout's letters there),
//! so its `LETTER_POSITIONS` and `letter_in_layout` are not needed.

use super::bindings::{PcControls, BTN_LEFT, BTN_MIDDLE, BTN_RIGHT, LETTER_CODES};
use super::{A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_THUMB, MENU, RIGHT, RIGHT_SHOULDER, RIGHT_THUMB, UP, VIEW, X, Y};

/// Declares the gamepad's controls and the list of all of them from one list, so that the
/// list cannot miss a control.
macro_rules! pad_controls {
    ($($control:ident),* $(,)?) => {
        /// A control of a gamepad.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum PadControl {
            $($control),*
        }

        impl PadControl {
            /// Every control, in the order declared.
            pub const ALL: &[Self] = &[$(Self::$control),*];
        }
    };
}

pad_controls!(
    Menu,
    View,
    A,
    B,
    X,
    Y,
    Up,
    Down,
    Left,
    Right,
    LeftShoulder,
    RightShoulder,
    LeftStick,
    RightStick,
    LeftTrigger,
    RightTrigger,
    LeftStickUp,
    LeftStickDown,
    LeftStickLeft,
    LeftStickRight,
    RightStickUp,
    RightStickDown,
    RightStickLeft,
    RightStickRight,
);

/// The buttons' bits and their controls.
pub const BUTTON_CONTROLS: [(u32, PadControl); 14] = [
    (A, PadControl::A),
    (B, PadControl::B),
    (X, PadControl::X),
    (Y, PadControl::Y),
    (LEFT_SHOULDER, PadControl::LeftShoulder),
    (RIGHT_SHOULDER, PadControl::RightShoulder),
    (LEFT_THUMB, PadControl::LeftStick),
    (RIGHT_THUMB, PadControl::RightStick),
    (MENU, PadControl::Menu),
    (VIEW, PadControl::View),
    (UP, PadControl::Up),
    (DOWN, PadControl::Down),
    (LEFT, PadControl::Left),
    (RIGHT, PadControl::Right),
];

/// The analog controls in the order of Darner's axes (`mnk::AXES`).
pub const AXIS_CONTROLS: [PadControl; 10] = [
    PadControl::LeftTrigger,
    PadControl::RightTrigger,
    PadControl::LeftStickLeft,
    PadControl::LeftStickRight,
    PadControl::LeftStickDown,
    PadControl::LeftStickUp,
    PadControl::RightStickLeft,
    PadControl::RightStickRight,
    PadControl::RightStickDown,
    PadControl::RightStickUp,
];

const fn letter(l: u8) -> u32 {
    LETTER_CODES[(l - b'A') as usize]
}

/// The window backend's classic key map (`nativ64-gpu`'s `wsi/wayland.rs`, `key_button` and
/// `key_axes`), with the keyboard/mouse fallback on: each control's keys, first choice first.
/// The right stick is the mouse and has no key.
pub fn classic_keys() -> Vec<(PadControl, Vec<u32>)> {
    use PadControl as C;
    vec![
        (C::A, vec![28, 57]),
        (C::B, vec![1, 14]),
        (C::X, vec![letter(b'X')]),
        (C::Y, vec![letter(b'Y')]),
        (C::Up, vec![103]),
        (C::Down, vec![108]),
        (C::Left, vec![105]),
        (C::Right, vec![106]),
        (C::View, vec![15]),
        (C::Menu, vec![letter(b'M')]),
        (C::LeftShoulder, vec![letter(b'Q')]),
        (C::RightShoulder, vec![letter(b'E')]),
        (C::LeftStick, vec![42]),
        (C::RightStick, vec![letter(b'C'), BTN_MIDDLE]),
        (C::LeftTrigger, vec![BTN_RIGHT, letter(b'F')]),
        (C::RightTrigger, vec![BTN_LEFT, letter(b'R')]),
        (C::LeftStickUp, vec![letter(b'W')]),
        (C::LeftStickDown, vec![letter(b'S')]),
        (C::LeftStickLeft, vec![letter(b'A')]),
        (C::LeftStickRight, vec![letter(b'D')]),
    ]
}

/// Keep a file's primary and alternate keys in order. The seat's mouse
/// defaults lead only when the file didn't bind that control.
pub(super) fn mouse_prompts(keys: &mut [(PadControl, Vec<u32>)], rebound: &[PadControl], pc: bool) {
    use super::bindings::{BTN_EXTRA, BTN_SIDE};
    use PadControl as C;
    for (control, codes) in keys {
        let mouse = match control {
            C::LeftTrigger => BTN_RIGHT,
            C::RightTrigger => BTN_LEFT,
            C::RightStick => BTN_MIDDLE,
            C::LeftShoulder if pc => BTN_SIDE,
            C::RightShoulder if pc => BTN_EXTRA,
            _ => continue,
        };
        if matches!(control, C::LeftShoulder | C::RightShoulder) || rebound.contains(control) {
            if !codes.contains(&mouse) {
                codes.push(mouse);
            }
        } else {
            codes.retain(|&code| code != mouse);
            codes.insert(0, mouse);
        }
    }
}

/// The PC map's keys, including the mouse buttons always active in `PcControls`.
pub fn pc_keys(pc: &PcControls) -> Vec<(PadControl, Vec<u32>)> {
    use PadControl as C;
    let mut keys: Vec<(PadControl, Vec<u32>)> = BUTTON_CONTROLS
        .iter()
        .map(|&(bit, control)| (control, pc.buttons.iter().filter(|(_, b)| *b == bit).map(|(c, _)| *c).collect()))
        .collect();
    keys.extend([
        (C::LeftTrigger, pc.left_trigger.clone()),
        (C::RightTrigger, pc.right_trigger.clone()),
        (C::LeftStickUp, pc.move_up.clone()),
        (C::LeftStickDown, pc.move_down.clone()),
        (C::LeftStickLeft, pc.move_left.clone()),
        (C::LeftStickRight, pc.move_right.clone()),
        (C::RightStickUp, pc.look_up.clone()), (C::RightStickDown, pc.look_down.clone()),
        (C::RightStickLeft, pc.look_left.clone()), (C::RightStickRight, pc.look_right.clone()),
    ]);
    mouse_prompts(&mut keys, &pc.rebound_mouse, true);
    keys
}

/// Darner's bound keys (`mnk`'s bindings, larp's `bound_controls`): each button's keys, the
/// triggers' and left stick's ways, and the right stick's ways that have keys (the right stick
/// is the mouse).
pub fn darner_keys(buttons: &[(u32, u32)], axes: &[Vec<u32>; 10]) -> Vec<(PadControl, Vec<u32>)> {
    let bound = BUTTON_CONTROLS
        .iter()
        .map(|&(bit, control)| (control, buttons.iter().filter(|(_, b)| *b == bit).map(|(c, _)| *c).collect()));
    let ways = AXIS_CONTROLS
        .iter()
        .zip(axes)
        .enumerate()
        .filter(|(i, (_, keys))| *i < 6 || !keys.is_empty())
        .map(|(_, (&control, keys))| (control, keys.clone()));
    bound.chain(ways).collect()
}

/// The keys of the key map in use: Darner's when that mode is on, else the PC map when chosen,
/// else the classic one.
pub fn prompt_keys() -> Vec<(PadControl, Vec<u32>)> {
    if std::env::var("NATIV64_KBM").as_deref() == Ok("0") { return buttons_only_keys(); }
    if let Some(keys) = super::mnk::bound_keys() {
        return keys;
    }
    match super::bindings::pc() {
        Some(pc) => pc_keys(pc),
        None => classic_keys(),
    }
}

fn buttons_only_keys() -> Vec<(PadControl, Vec<u32>)> {
    classic_keys().into_iter().filter(|(c, _)| BUTTON_CONTROLS.iter().any(|(_, b)| b == c) && !matches!(c, PadControl::LeftStick | PadControl::RightStick)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_control_is_listed_once() {
        assert_eq!(PadControl::ALL.len(), 24);
        let mut all: Vec<PadControl> = BUTTON_CONTROLS.iter().map(|b| b.1).chain(AXIS_CONTROLS).collect();
        all.dedup();
        assert_eq!(all.len(), 24);
        assert!(PadControl::ALL.iter().all(|c| all.contains(c)));
    }

    #[test]
    fn the_classic_map_names_a_key_for_each_control_but_the_right_stick_ways() {
        let keys = classic_keys();
        for &c in PadControl::ALL {
            let has = keys.iter().any(|(k, v)| *k == c && !v.is_empty());
            let right_way = matches!(c, PadControl::RightStickUp | PadControl::RightStickDown | PadControl::RightStickLeft | PadControl::RightStickRight);
            assert_eq!(has, !right_way, "{c:?}");
        }
    }

    #[test]
    fn the_pc_map_puts_the_mouse_first_for_the_triggers() {
        let pc = PcControls::from_ini(&Default::default()).0;
        let keys = pc_keys(&pc);
        let of = |c| keys.iter().find(|(k, _)| *k == c).unwrap().1.clone();
        assert_eq!(of(PadControl::RightTrigger), vec![BTN_LEFT, letter(b'X')]);
        assert_eq!(of(PadControl::X), vec![57], "Space jumps");
        assert_eq!(of(PadControl::A), vec![42, 54, 28, 96], "Shift, then Enter (both)");
        assert_eq!(of(PadControl::RightStick)[0], BTN_MIDDLE);
        assert_eq!(of(PadControl::RightStickUp), [letter(b'I')]);
        let buttons = buttons_only_keys();
        assert_eq!(buttons.len(), 12);
        assert!(!buttons.iter().any(|(c, _)| *c == PadControl::RightStick));
    }

    #[test]
    fn darners_keys_leave_out_the_right_stick_without_keys() {
        let mut axes: [Vec<u32>; 10] = Default::default();
        axes[1] = vec![BTN_LEFT];
        axes[5] = vec![letter(b'W')];
        let keys = darner_keys(&[(57, X)], &axes);
        assert_eq!(keys.len(), 14 + 6);
        assert!(keys.contains(&(PadControl::X, vec![57])));
        assert!(keys.contains(&(PadControl::LeftStickUp, vec![17])));
        axes[9] = vec![letter(b'I')];
        assert_eq!(darner_keys(&[], &axes).len(), 14 + 7);
    }
}
