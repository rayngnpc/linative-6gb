//! Key names, the bindings file and the PC key map of the keyboard/mouse fallback.
//!
//! `NATIV64_CONTROLS=pc` swaps the window backend's key map for the larp fork's PC one
//! (`crates/larp-hle/src/modules/gameinput/mouse.rs`, copied and adapted): Shift sprint (A),
//! Enter A, Space X (jump), R and Backspace B, F Y (vehicle), E d-pad right (interact), Tab LB
//! (weapon wheel), Q RB (cover), Ctrl L3 (crouch), C R3, V View, Escape / P / M Menu, the arrows
//! and 1 to 4 the d-pad, W/A/S/D the left stick, I/J/K/L the right stick, Z / X the left / right
//! trigger. With the mouse captured its left / right button are the right / left trigger,
//! middle R3, the side buttons (back, forward) LB and RB, the wheel taps the d-pad left (away)
//! and right (toward). Unset or `classic`: the backend's own map, as before.
//!
//! `NATIV64_CONTROLS_INI=<file>` rebinds it (and turns it on): larp's `controls.ini` format,
//! `name = key[, key...]` lines, `;` and `#` comments, `[sections]` ignored. Names: larp's
//! (`sprint`, `jump`, `reload`, `enter_vehicle`, `interact`, `weapon_wheel`, `cover`, `crouch`,
//! `look_behind`, `view`, `menu`, `pause`, `map`, `confirm`, `cancel`, `aim_key`, `shoot_key`,
//! `move_up` ...) and Darner's (`A`, `B`, `X`, `Y`, `LB`, `RB`, `LS`, `RS`, `Menu`, `View`,
//! `DpadUp`, `LT`, `RT`, `MoveUp` ...), plus `sensitivity`, `invert_y` and `wheel_invert`.
//! Key names ([`parse_key`]) are larp's; a letter or digit names the key at that place on a US
//! keyboard (the window gives evdev codes, which are places, not printed letters), and `0x..`
//! is a Windows virtual key. The host's keys (F1, F3, F9, F10, F11) are not bound.

use super::{
    KeyAxes, A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_THUMB, MENU, RIGHT, RIGHT_SHOULDER,
    RIGHT_THUMB, UP, VIEW, X, Y,
};
use std::collections::HashMap;
use std::sync::OnceLock;

// Mouse buttons as evdev gives them (`wl_pointer.button`).
pub const BTN_LEFT: u32 = 0x110;
pub const BTN_RIGHT: u32 = 0x111;
pub const BTN_MIDDLE: u32 = 0x112;
pub const BTN_SIDE: u32 = 0x113;
pub const BTN_EXTRA: u32 = 0x114;

/// Keys the host keeps for itself (F1 menu, F3 panel, F9 overlay, F10 settings menu, F11 mouse release).
pub const HOST_KEYS: [u32; 5] = [59, 61, 67, 68, 87];

pub(super) fn host_key(code: u32) -> bool { HOST_KEYS.contains(&code) }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SprintMode { Click, HoldLs, TapA, HoldA }

impl SprintMode {
    pub(super) fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "click" => Some(Self::Click), "holdls" | "hold" => Some(Self::HoldLs),
            "tapa" | "tap" => Some(Self::TapA), "holda" => Some(Self::HoldA), _ => None,
        }
    }
}

/// Key names: (names, Windows virtual key, evdev codes). A generic modifier is both sides.
const KEYS: &[(&[&str], u8, &[u32])] = &[
    (&["SPACE", "SPACEBAR"], 0x20, &[57]),
    (&["SHIFT"], 0x10, &[42, 54]),
    (&["LSHIFT", "LEFT_SHIFT", "LEFTSHIFT"], 0xA0, &[42]),
    (&["RSHIFT", "RIGHT_SHIFT", "RIGHTSHIFT"], 0xA1, &[54]),
    (&["CTRL", "CONTROL"], 0x11, &[29, 97]),
    (&["LCTRL", "LCONTROL", "LEFT_CTRL", "LEFTCTRL"], 0xA2, &[29]),
    (&["RCTRL", "RCONTROL", "RIGHT_CTRL", "RIGHTCTRL"], 0xA3, &[97]),
    (&["ALT", "MENU"], 0x12, &[56, 100]),
    (&["LALT", "LMENU", "LEFT_ALT", "LEFTALT"], 0xA4, &[56]),
    (&["RALT", "RMENU", "RIGHT_ALT", "RIGHTALT"], 0xA5, &[100]),
    (&["TAB"], 0x09, &[15]),
    (&["ENTER", "RETURN"], 0x0D, &[28, 96]),
    (&["ESC", "ESCAPE"], 0x1B, &[1]),
    (&["BACKSPACE", "BACK"], 0x08, &[14]),
    (&["UP", "ARROW_UP"], 0x26, &[103]),
    (&["DOWN", "ARROW_DOWN"], 0x28, &[108]),
    (&["LEFT", "ARROW_LEFT"], 0x25, &[105]),
    (&["RIGHT", "ARROW_RIGHT"], 0x27, &[106]),
    (&["CAPSLOCK", "CAPS"], 0x14, &[58]),
    (&["INSERT", "INS"], 0x2D, &[110]),
    (&["DELETE", "DEL"], 0x2E, &[111]),
    (&["HOME"], 0x24, &[102]),
    (&["END"], 0x23, &[107]),
    (&["PAGEUP", "PGUP"], 0x21, &[104]),
    (&["PAGEDOWN", "PGDN"], 0x22, &[109]),
    (&["F1"], 0x70, &[59]),
    (&["F2"], 0x71, &[60]),
    (&["F3"], 0x72, &[61]),
    (&["F4"], 0x73, &[62]),
    (&["F5"], 0x74, &[63]),
    (&["F6"], 0x75, &[64]),
    (&["F7"], 0x76, &[65]),
    (&["F8"], 0x77, &[66]),
    (&["F9"], 0x78, &[67]),
    (&["F10"], 0x79, &[68]),
    (&["F11"], 0x7A, &[87]),
    (&["F12"], 0x7B, &[88]),
    (&["NUM0", "NUMPAD0"], 0x60, &[82]),
    (&["NUM1", "NUMPAD1"], 0x61, &[79]),
    (&["NUM2", "NUMPAD2"], 0x62, &[80]),
    (&["NUM3", "NUMPAD3"], 0x63, &[81]),
    (&["NUM4", "NUMPAD4"], 0x64, &[75]),
    (&["NUM5", "NUMPAD5"], 0x65, &[76]),
    (&["NUM6", "NUMPAD6"], 0x66, &[77]),
    (&["NUM7", "NUMPAD7"], 0x67, &[71]),
    (&["NUM8", "NUMPAD8"], 0x68, &[72]),
    (&["NUM9", "NUMPAD9"], 0x69, &[73]),
    (&["MINUS", "-"], 0xBD, &[12]),
    (&["EQUALS", "PLUS", "="], 0xBB, &[13]),
    (&["COMMA", ","], 0xBC, &[51]),
    (&["PERIOD", "DOT", "."], 0xBE, &[52]),
    (&["SLASH", "/"], 0xBF, &[53]),
    (&["SEMICOLON", ";"], 0xBA, &[39]),
    (&["LBRACKET", "["], 0xDB, &[26]),
    (&["RBRACKET", "]"], 0xDD, &[27]),
    (&["BACKSLASH", "\\"], 0xDC, &[43]),
    (&["GRAVE", "TILDE", "`"], 0xC0, &[41]),
    (&["QUOTE", "'"], 0xDE, &[40]),
    // The mouse buttons (Darner's names), as the window gives them.
    (&["MOUSE1"], 0x01, &[BTN_LEFT]),
    (&["MOUSE2"], 0x02, &[BTN_RIGHT]),
    (&["MOUSE3"], 0x04, &[BTN_MIDDLE]),
    (&["MOUSE4"], 0x05, &[BTN_SIDE]),
    (&["MOUSE5"], 0x06, &[BTN_EXTRA]),
];

/// evdev codes of the letters A to Z: where a US keyboard has them.
pub const LETTER_CODES: [u32; 26] = [
    30, 48, 46, 32, 18, 33, 34, 35, 23, 36, 37, 38, 50, 49, 24, 25, 16, 19, 31, 20, 22, 47, 17, 45,
    21, 44,
];
/// evdev codes of the digits 0 to 9 (the row above the letters).
pub const DIGIT_CODES: [u32; 10] = [11, 2, 3, 4, 5, 6, 7, 8, 9, 10];

/// The evdev codes a key name means (two for a generic Shift, Ctrl or Alt); `None` for a name
/// not known. A letter or digit is the key at that place on a US keyboard; `0x..` a Windows
/// virtual key.
pub fn parse_key(name: &str) -> Option<Vec<u32>> {
    let s = name.trim().to_ascii_uppercase();
    if let [b] = s.as_bytes() {
        if b.is_ascii_uppercase() {
            return Some(vec![LETTER_CODES[usize::from(b - b'A')]]);
        }
        if b.is_ascii_digit() {
            return Some(vec![DIGIT_CODES[usize::from(b - b'0')]]);
        }
    }
    if let Some(hex) = s.strip_prefix("0X") {
        return u8::from_str_radix(hex, 16).ok().and_then(from_virtual_key);
    }
    KEYS.iter()
        .find(|(names, _, _)| names.contains(&s.as_str()))
        .map(|(_, _, codes)| codes.to_vec())
}

/// The evdev codes of a Windows virtual key that [`parse_key`] knows.
pub fn from_virtual_key(vk: u8) -> Option<Vec<u32>> {
    match vk {
        b'A'..=b'Z' => Some(vec![LETTER_CODES[usize::from(vk - b'A')]]),
        b'0'..=b'9' => Some(vec![DIGIT_CODES[usize::from(vk - b'0')]]),
        _ => KEYS.iter().find(|k| k.1 == vk).map(|k| k.2.to_vec()),
    }
}

/// Virtual key used by the title prompt renderer for an evdev binding.
pub fn virtual_key(code: u32) -> Option<u8> {
    LETTER_CODES.iter().position(|&k| k == code).map(|i| b'A' + i as u8)
        .or_else(|| DIGIT_CODES.iter().position(|&k| k == code).map(|i| b'0' + i as u8))
        .or_else(|| KEYS.iter().find(|(_, _, codes)| codes.contains(&code)).map(|(_, vk, _)| *vk))
}

/// larp's `controls.ini` reader: `key = value` lines, keys in lower case, a byte order mark,
/// `;` and `#` comments and `[sections]` left out; a later line wins.
pub fn parse_ini(text: &str) -> HashMap<String, String> {
    let mut custom = HashMap::new();
    for line in text.trim_start_matches('\u{FEFF}').lines() {
        let t = line.split([';', '#']).next().unwrap_or("").trim();
        if t.is_empty() || t.starts_with('[') {
            continue;
        }
        if let Some((k, v)) = t.split_once('=') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_owned();
            if !key.is_empty() && !val.is_empty() {
                custom.insert(key, val);
            }
        }
    }
    custom
}

fn truthy(v: &str) -> bool {
    v.trim() == "1" || v.trim().eq_ignore_ascii_case("true")
}

/// The PC key map (`NATIV64_CONTROLS=pc`, rebound by `NATIV64_CONTROLS_INI`).
#[derive(Clone, Debug, PartialEq)]
pub struct PcControls {
    /// (evdev code, gamepad bit).
    pub buttons: Vec<(u32, u32)>,
    /// Explicit bindings that take priority over an implicit mouse prompt.
    pub(super) rebound_mouse: Vec<super::pad::PadControl>,
    pub sprint_mode: Option<SprintMode>,
    pub sprint: Vec<u32>,
    pub interact: Vec<u32>,
    pub left_trigger: Vec<u32>,
    pub right_trigger: Vec<u32>,
    pub move_up: Vec<u32>,
    pub move_down: Vec<u32>,
    pub move_left: Vec<u32>,
    pub move_right: Vec<u32>,
    pub look_up: Vec<u32>,
    pub look_down: Vec<u32>,
    pub look_left: Vec<u32>,
    pub look_right: Vec<u32>,
    /// The file's `sensitivity`, `invert_y`, `wheel_invert` (`None`: not in it).
    pub sensitivity: Option<f64>,
    pub invert_y: Option<bool>,
    pub wheel_invert: Option<bool>,
}

impl PcControls {
    /// larp's defaults, rebound by the entries of a `controls.ini`; the notes say what was
    /// left out.
    pub fn from_ini(custom: &HashMap<String, String>) -> (PcControls, Vec<String>) {
        let mut notes = Vec::new();
        let sprint_mode = custom.get("sprintmode").and_then(|v| SprintMode::parse(v));
        let mut rebound_mouse = Vec::new();
        let mut key_for = |names: &[&str], default: &str| -> Vec<u32> {
            for &name in names {
                let Some(raw) = custom.get(name) else { continue };
                let mut codes = Vec::new();
                for part in raw.split(',').map(str::trim).filter(|p| !p.is_empty()) {
                    match parse_key(part) {
                        Some(c) if c.iter().copied().any(host_key) => notes.push(format!(
                            "{name} = {part}: the host keeps F1, F3, F9, F10 and F11, left out"
                        )),
                        Some(c) => codes.extend(c),
                        None => notes.push(format!("{name} = {part}: not a key name, left out")),
                    }
                }
                if !codes.is_empty() {
                    use super::pad::PadControl as C;
                    match names[0] {
                        "lt" => rebound_mouse.push(C::LeftTrigger),
                        "rt" => rebound_mouse.push(C::RightTrigger),
                        "rs" => rebound_mouse.push(C::RightStick),
                        _ => (),
                    }
                    return codes;
                }
            }
            parse_key(default).unwrap_or_default()
        };
        let mut buttons = Vec::new();
        let mut bind = |names: &[&str], default: &str, bit: u32, buttons: &mut Vec<(u32, u32)>| {
            buttons.extend(key_for(names, default).into_iter().map(|c| (c, bit)));
        };
        bind(&["menu", "start"], "ESC", MENU, &mut buttons);
        bind(&["pause"], "P", MENU, &mut buttons);
        bind(&["view", "back", "select"], "V", VIEW, &mut buttons);
        bind(&["map"], "M", MENU, &mut buttons);
        // The ordinary PC map remains usable without the camera. The contextual overlay
        // separates the sprint keys below when a mode was selected.
        bind(&["a", "sprint"], "SHIFT", A, &mut buttons);
        bind(&["confirm"], "ENTER", A, &mut buttons);
        bind(&["x", "jump"], "SPACE", X, &mut buttons);
        bind(&["b", "reload"], "R", B, &mut buttons);
        bind(&["cancel"], "BACKSPACE", B, &mut buttons);
        bind(&["y", "enter_vehicle"], "F", Y, &mut buttons);
        bind(&["interact"], "E", RIGHT, &mut buttons);
        bind(&["lb", "weapon_wheel"], "TAB", LEFT_SHOULDER, &mut buttons);
        bind(&["rb", "cover"], "Q", RIGHT_SHOULDER, &mut buttons);
        bind(&["ls", "crouch"], "CTRL", LEFT_THUMB, &mut buttons);
        bind(&["rs", "look_behind"], "C", RIGHT_THUMB, &mut buttons);
        bind(&["dpadup", "dpad_up"], "UP", UP, &mut buttons);
        bind(&["dpaddown", "dpad_down"], "DOWN", DOWN, &mut buttons);
        bind(&["dpadleft", "dpad_left"], "LEFT", LEFT, &mut buttons);
        bind(&["dpadright", "dpad_right"], "RIGHT", RIGHT, &mut buttons);
        for (digit, bit) in [(1, UP), (2, DOWN), (3, LEFT), (4, RIGHT)] {
            buttons.push((DIGIT_CODES[digit], bit));
        }
        let number = |name: &str| custom.get(name).and_then(|v| v.trim().parse::<f64>().ok());
        let sensitivity = number("sensitivity")
            .or_else(|| number("mouse_sensitivity"))
            .filter(|v| v.is_finite() && *v >= 0.01);
        let controls = PcControls {
            buttons,
            sprint_mode,
            sprint: key_for(&["sprint"], "SHIFT"),
            interact: key_for(&["interact"], "E"),
            left_trigger: key_for(&["lt", "aim_key"], "Z"),
            right_trigger: key_for(&["rt", "shoot_key"], "X"),
            move_up: key_for(&["moveup", "move_up"], "W"),
            move_down: key_for(&["movedown", "move_down"], "S"),
            move_left: key_for(&["moveleft", "move_left"], "A"),
            move_right: key_for(&["moveright", "move_right"], "D"),
            look_up: key_for(&["lookup", "look_up"], "I"),
            look_down: key_for(&["lookdown", "look_down"], "K"),
            look_left: key_for(&["lookleft", "look_left"], "J"),
            look_right: key_for(&["lookright", "look_right"], "L"),
            rebound_mouse,
            sensitivity,
            invert_y: custom.get("invert_y").map(|v| truthy(v)),
            wheel_invert: custom.get("wheel_invert").map(|v| truthy(v)),
        };
        (controls, notes)
    }

    /// The gamepad buttons held for the keys and mouse buttons down (evdev codes, both).
    pub fn mask(&self, keys: &[u32], mouse: &[u32]) -> u32 {
        let held = |c: &u32| keys.contains(c) || mouse.contains(c);
        let mut m = self.buttons.iter().filter(|(c, _)| held(c)).fold(0, |m, (_, b)| m | b);
        for (button, bit) in [(BTN_MIDDLE, RIGHT_THUMB), (BTN_SIDE, LEFT_SHOULDER), (BTN_EXTRA, RIGHT_SHOULDER)] {
            if mouse.contains(&button) {
                m |= bit;
            }
        }
        m
    }

    /// Sticks and triggers for the keys and mouse buttons down: each stick on the unit circle
    /// (opposite keys cancel), the left / right mouse button the right / left trigger.
    pub fn axes(&self, keys: &[u32], mouse: &[u32]) -> KeyAxes {
        let held = |set: &[u32]| set.iter().any(|c| keys.contains(c) || mouse.contains(c));
        let axis = |pos: &[u32], neg: &[u32]| f32::from(i8::from(held(pos)) - i8::from(held(neg)));
        let stick = |x: f32, y: f32| {
            if x != 0.0 && y != 0.0 {
                (x * std::f32::consts::FRAC_1_SQRT_2, y * std::f32::consts::FRAC_1_SQRT_2)
            } else {
                (x, y)
            }
        };
        let (left_x, left_y) = stick(axis(&self.move_right, &self.move_left), axis(&self.move_up, &self.move_down));
        let (right_x, right_y) = stick(axis(&self.look_right, &self.look_left), axis(&self.look_up, &self.look_down));
        let trigger = |keys: &[u32], button: u32| f32::from(u8::from(held(keys) || mouse.contains(&button)));
        KeyAxes {
            left_x,
            left_y,
            right_x,
            right_y,
            left_trigger: trigger(&self.left_trigger, BTN_RIGHT),
            right_trigger: trigger(&self.right_trigger, BTN_LEFT),
        }
    }
}

/// What `NATIV64_CONTROLS` and `NATIV64_CONTROLS_INI` ask (`var`: a variable's value): the PC
/// map, or `None` for the backend's own; and lines for the log.
pub fn asked(var: &dyn Fn(&str) -> Option<String>, read: &dyn Fn(&str) -> std::io::Result<String>) -> (Option<PcControls>, Vec<String>) {
    let mut notes = Vec::new();
    let mode = var("NATIV64_CONTROLS").map(|v| v.trim().to_ascii_lowercase());
    let file = var("NATIV64_CONTROLS_INI").filter(|v| !v.trim().is_empty());
    let pc = match mode.as_deref() {
        None | Some("" | "classic") => file.is_some(),
        Some("pc") => true,
        Some(other) => {
            notes.push(format!("NATIV64_CONTROLS={other}: not classic or pc, the classic key map used"));
            file.is_some()
        }
    };
    if !pc {
        return (None, notes);
    }
    let custom = match &file {
        None => HashMap::new(),
        Some(path) => match read(path.trim()) {
            Ok(text) => {
                let custom = parse_ini(&text);
                notes.push(format!("NATIV64_CONTROLS_INI={path}: {} entries", custom.len()));
                custom
            }
            Err(e) => {
                notes.push(format!("NATIV64_CONTROLS_INI={path}: not read ({e}), the PC defaults used"));
                HashMap::new()
            }
        },
    };
    let (controls, bad) = PcControls::from_ini(&custom);
    notes.extend(bad.into_iter().map(|b| format!("NATIV64_CONTROLS_INI: {b}")));
    notes.push("keyboard/mouse: the PC key map (NATIV64_CONTROLS=pc)".into());
    (Some(controls), notes)
}

/// The process's PC key map, if asked for; read once, its notes logged then.
pub fn pc() -> Option<&'static PcControls> {
    static PC: OnceLock<Option<PcControls>> = OnceLock::new();
    PC.get_or_init(|| {
        let (pc, notes) = asked(&|n| std::env::var(n).ok(), &|p| std::fs::read_to_string(p));
        for n in notes {
            eprintln!("nativ64: {n}");
        }
        pc
    })
    .as_ref()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_names_are_places_and_larps_names() {
        assert_eq!(parse_key("w"), Some(vec![17]));
        assert_eq!(parse_key("Z"), Some(vec![44]));
        assert_eq!(parse_key("1"), Some(vec![2]));
        assert_eq!(parse_key("0"), Some(vec![11]));
        assert_eq!(parse_key("SHIFT"), Some(vec![42, 54]));
        assert_eq!(parse_key("lshift"), Some(vec![42]));
        assert_eq!(parse_key("RCTRL"), Some(vec![97]));
        assert_eq!(parse_key("F5"), Some(vec![63]));
        assert_eq!(parse_key("NUM0"), Some(vec![82]));
        assert_eq!(parse_key("ENTER"), Some(vec![28, 96]));
        assert_eq!(parse_key("["), Some(vec![26]));
        assert_eq!(parse_key("Mouse4"), Some(vec![BTN_SIDE]));
        // virtual keys: 0x45 is E, 0xA0 left Shift
        assert_eq!(parse_key("0x45"), Some(vec![18]));
        assert_eq!(parse_key("0xA0"), Some(vec![42]));
        assert_eq!(parse_key("0xFF"), None);
        assert_eq!(parse_key("NOPE"), None);
        // every letter has its own place
        let mut letters = LETTER_CODES.to_vec();
        letters.sort();
        letters.dedup();
        assert_eq!(letters.len(), 26);
    }

    #[test]
    fn ini_parses_with_utf8_bom_comments_and_sections() {
        // larp's test
        let raw = "\u{FEFF}sensitivity = 2.5 ; fast\r\n[Controls]\r\njump = E # remap jump\r\nsprint = LSHIFT\r\n";
        let map = parse_ini(raw);
        assert_eq!(map.get("sensitivity").map(String::as_str), Some("2.5"));
        assert_eq!(map.get("jump").map(String::as_str), Some("E"));
        assert_eq!(map.get("sprint").map(String::as_str), Some("LSHIFT"));
    }

    #[test]
    fn the_pc_defaults_are_larps() {
        let (pc, notes) = PcControls::from_ini(&HashMap::new());
        assert!(notes.is_empty());
        let one = |code: u32| pc.mask(&[code], &[]);
        assert_eq!(one(42), A, "left Shift sprints");
        assert_eq!(one(54), A, "right Shift too");
        assert_eq!(one(28), A);
        assert_eq!(one(57), X, "Space jumps");
        assert_eq!(one(19), B);
        assert_eq!(one(14), B);
        assert_eq!(one(33), Y);
        assert_eq!(one(18), RIGHT, "E interacts");
        assert_eq!(one(15), LEFT_SHOULDER);
        assert_eq!(one(16), RIGHT_SHOULDER);
        assert_eq!(one(29), LEFT_THUMB);
        assert_eq!(one(46), RIGHT_THUMB);
        assert_eq!(one(47), VIEW);
        for menu in [1, 25, 50] {
            assert_eq!(one(menu), MENU);
        }
        for (code, bit) in [(2, UP), (3, DOWN), (4, LEFT), (5, RIGHT), (103, UP), (106, RIGHT)] {
            assert_eq!(one(code), bit);
        }
        for host in HOST_KEYS {
            assert_eq!(one(host), 0);
        }
        // the mouse: middle R3, side buttons LB / RB; left / right are triggers, no button
        assert_eq!(pc.mask(&[], &[BTN_MIDDLE, BTN_SIDE, BTN_EXTRA]), RIGHT_THUMB | LEFT_SHOULDER | RIGHT_SHOULDER);
        assert_eq!(pc.mask(&[], &[BTN_LEFT, BTN_RIGHT]), 0);
        let a = pc.axes(&[17, 32, 23], &[]);
        let d = std::f32::consts::FRAC_1_SQRT_2;
        assert_eq!((a.left_x, a.left_y, a.right_x, a.right_y), (d, d, 0.0, 1.0));
        let t = pc.axes(&[44], &[BTN_LEFT]);
        assert_eq!((t.left_trigger, t.right_trigger), (1.0, 1.0));
        assert_eq!(pc.axes(&[45], &[]).right_trigger, 1.0);
        assert_eq!(pc.axes(&[], &[BTN_RIGHT]).left_trigger, 1.0);
        assert_eq!(pc.axes(&[30, 32], &[]).left_x, 0.0, "opposite keys cancel");
    }

    #[test]
    fn a_file_rebinds_by_larps_or_darners_names() {
        let custom = parse_ini("jump = E, G\nY = Backspace\nmove_up = UP\nsensitivity = 2\ninvert_y = 1\nreload = F9, T\ncover = nope\n");
        let (pc, notes) = PcControls::from_ini(&custom);
        assert_eq!(pc.mask(&[18], &[]), X | RIGHT, "E jumps and still interacts");
        assert_eq!(pc.mask(&[34], &[]), X);
        assert_eq!(pc.mask(&[57], &[]), 0, "Space is no longer jump");
        assert_eq!(pc.mask(&[14], &[]), Y | B, "Y by its Darner name; Backspace still cancels");
        assert_eq!(pc.mask(&[33], &[]), 0, "F is no longer Y");
        assert_eq!(pc.mask(&[20], &[]), B, "T reloads");
        assert_eq!(pc.mask(&[19], &[]), 0, "R does not");
        assert_eq!(pc.axes(&[103], &[]).left_y, 1.0);
        assert_eq!(pc.axes(&[17], &[]).left_y, 0.0);
        assert_eq!((pc.sensitivity, pc.invert_y, pc.wheel_invert), (Some(2.0), Some(true), None));
        // a host key and an unknown name are left out, with their defaults kept
        assert_eq!(notes.len(), 1 + 1, "{notes:?}");
        assert_eq!(pc.mask(&[16], &[]), RIGHT_SHOULDER, "cover keeps Q");
    }

    #[test]
    fn the_switches_choose_the_map() {
        let none = |_: &str| -> std::io::Result<String> { Err(std::io::ErrorKind::NotFound.into()) };
        let vars = |list: &'static [(&'static str, &'static str)]| {
            move |n: &str| list.iter().find(|(k, _)| *k == n).map(|(_, v)| v.to_string())
        };
        assert_eq!(asked(&vars(&[]), &none).0, None);
        assert_eq!(asked(&vars(&[("NATIV64_CONTROLS", "classic")]), &none).0, None);
        let (odd, notes) = asked(&vars(&[("NATIV64_CONTROLS", "zz")]), &none);
        assert!(odd.is_none() && notes.len() == 1);
        assert!(asked(&vars(&[("NATIV64_CONTROLS", "PC")]), &none).0.is_some());
        // a file turns it on; one that cannot be read leaves the defaults
        let (pc, notes) = asked(&vars(&[("NATIV64_CONTROLS_INI", "/nowhere.ini")]), &none);
        assert_eq!(pc, Some(PcControls::from_ini(&HashMap::new()).0));
        assert!(notes[0].contains("not read"));
        let file = |_: &str| Ok("jump = J\n".to_string());
        let (pc, _) = asked(&vars(&[("NATIV64_CONTROLS_INI", "c.ini")]), &file);
        assert_eq!(pc.unwrap().mask(&[36], &[]), X);
    }
}
