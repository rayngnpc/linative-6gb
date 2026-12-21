use super::*;
use crate::wsi::{input::apply_key, key_event, KeyEvent};
use x11rb::protocol::xkb::{self, ConnectionExt as _};

// Physical rows and named positions, independent of symbols and active group.
fn named(name: &[u8; 4]) -> Option<u32> {
    let n = std::str::from_utf8(name).ok()?.trim_end_matches('\0');
    let row = |prefix, count, base| {
        let i: u32 = n.strip_prefix(prefix)?.parse().ok()?;
        (1..=count).contains(&i).then(|| base + i - 1)
    };
    row("AE", 12, 2)
        .or_else(|| row("AD", 12, 16))
        .or_else(|| row("AC", 11, 30))
        .or_else(|| row("AB", 10, 44))
        .or_else(|| row("FK", 10, 59))
        .or_else(|| {
            Some(match n {
                "ESC" => 1,
                "BKSP" => 14,
                "TAB" => 15,
                "RTRN" => 28,
                "LCTL" => 29,
                "TLDE" => 41,
                "LFSH" => 42,
                "BKSL" | "AC12" => 43,
                "RTSH" => 54,
                "KPMU" => 55,
                "LALT" => 56,
                "SPCE" => 57,
                "CAPS" => 58,
                "NMLK" => 69,
                "SCLK" => 70,
                "KP7" => 71,
                "KP8" => 72,
                "KP9" => 73,
                "KPSU" => 74,
                "KP4" => 75,
                "KP5" => 76,
                "KP6" => 77,
                "KPAD" => 78,
                "KP1" => 79,
                "KP2" => 80,
                "KP3" => 81,
                "KP0" => 82,
                "KPDL" => 83,
                "LSGT" => 86,
                "FK11" => 87,
                "FK12" => 88,
                "KPEN" => 96,
                "RCTL" => 97,
                "KPDV" => 98,
                "PRSC" => 99,
                "RALT" | "ALGR" => 100,
                "HOME" => 102,
                "UP" => 103,
                "PGUP" => 104,
                "LEFT" => 105,
                "RGHT" => 106,
                "END" => 107,
                "DOWN" => 108,
                "PGDN" => 109,
                "INS" => 110,
                "DELE" => 111,
                "PAUS" => 119,
                "LWIN" => 125,
                "RWIN" => 126,
                "MENU" | "COMP" => 127,
                _ => return None,
            })
        })
}
fn evdev_map(label: &[u8]) -> bool {
    label == b"evdev"
        || label
            .strip_prefix(b"evdev+aliases(")
            .and_then(|s| s.strip_suffix(b")"))
            .is_some_and(|alias| !alias.is_empty() && alias.iter().all(u8::is_ascii_alphanumeric))
}
fn physical(k: usize, name: &[u8; 4], evdev: bool) -> Option<u32> {
    named(name).or_else(|| (evdev && k > 8).then(|| k as u32 - 8))
}
fn mapping(c: &XCBConnection) -> Result<[Option<u32>; 256]> {
    let names = c
        .xkb_get_names(
            xkb::ID::USE_CORE_KBD.into(),
            xkb::NameDetail::KEYCODES | xkb::NameDetail::KEY_NAMES,
        )?
        .reply()?;
    let label = match names.value_list.keycodes_name.filter(|a| *a != 0) {
        Some(a) => c.get_atom_name(a)?.reply()?.name,
        None => Vec::new(),
    };
    let evdev = evdev_map(&label);
    let mut map = [None; 256];
    let mut unknown = 0;
    for (i, key) in names
        .value_list
        .key_names
        .unwrap_or_default()
        .iter()
        .enumerate()
    {
        let k = usize::from(names.first_key) + i;
        if let Some(slot) = map.get_mut(k) {
            *slot = physical(k, &key.name, evdev);
            if slot.is_none() && key.name[0] != 0 {
                unknown += 1;
            }
        }
    }
    if unknown != 0 {
        eprintln!("nativ64-gpu: X11: ignoring {unknown} unrecognized physical key positions");
    }
    Ok(map)
}
pub(super) struct Keyboard {
    map: [Option<u32>; 256],
    // Remember the translation at press time, even across a map replacement.
    down: [Option<u32>; 256],
    pub snapshot: bool,
    pub detectable: bool,
    pub release: Option<(KeyReleaseEvent, u64)>,
}
impl Keyboard {
    pub fn new(c: &XCBConnection) -> Result<Self> {
        if !c.xkb_use_extension(1, 0)?.reply()?.supported {
            return Err("X11 keyboard requires XKB".into());
        }
        let id = xkb::ID::USE_CORE_KBD.into();
        let repeat = xkb::PerClientFlag::DETECTABLE_AUTO_REPEAT;
        let flags = c
            .xkb_per_client_flags(
                id,
                repeat,
                repeat,
                Default::default(),
                Default::default(),
                Default::default(),
            )?
            .reply()?;
        c.xkb_select_events(
            id,
            Default::default(),
            xkb::EventType::NAMES_NOTIFY | xkb::EventType::NEW_KEYBOARD_NOTIFY,
            Default::default(),
            Default::default(),
            &Default::default(),
        )?
        .check()?;
        Ok(Self {
            map: mapping(c)?,
            down: [None; 256],
            snapshot: false,
            detectable: flags.value & repeat == repeat,
            release: None,
        })
    }
    pub fn refresh(&mut self, c: &XCBConnection) -> Result<()> {
        self.map = mapping(c)?;
        Ok(())
    }
    pub fn clear(&mut self) {
        self.down.fill(None);
        self.snapshot = false;
    }
    pub fn edge(&mut self, k: u8, down: bool) -> Option<u32> {
        let i = usize::from(k);
        if down {
            if self.down[i].is_some() {
                None
            } else {
                self.down[i] = self.map[i];
                self.down[i]
            }
        } else {
            self.down[i].take()
        }
    }
    pub fn held(&mut self, keys: [u8; 31], input: &mut Input) {
        for k in 8..=u8::MAX {
            if keys[usize::from(k / 8 - 1)] & (1 << (k % 8)) != 0 {
                if let Some(code) = self.edge(k, true) {
                    if !input.kbm || code != crate::wsi::input::KEY_F11 {
                        apply_key(&mut input.pressed, code, true);
                    }
                    key_event(KeyEvent::Held(code));
                }
            }
        }
        input.publish_keys();
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn non_evdev_positions_and_repeat_across_remap() {
        let mut kb = Keyboard {
            map: [None; 256],
            down: [None; 256],
            snapshot: false,
            detectable: true,
            release: None,
        };
        assert!(evdev_map(b"evdev+aliases(qwerty)"));
        assert!(!evdev_map(b"evdev+aliases(qwerty)+custom(foo)"));
        assert_eq!(physical(121, b"I121", evdev_map(b"evdev")), Some(113));
        assert_eq!(physical(121, b"I121", evdev_map(b"xfree86")), None);
        kb.map[200] = physical(200, b"AD02", false);
        assert_eq!(kb.edge(200, true), Some(17));
        kb.map[200] = named(b"FK10");
        assert_eq!(kb.edge(200, true), None);
        assert_eq!(kb.edge(200, false), Some(17));
        assert_eq!(kb.edge(200, true), Some(68));
        assert_eq!(named(b"ZZZZ"), None);
    }
}
