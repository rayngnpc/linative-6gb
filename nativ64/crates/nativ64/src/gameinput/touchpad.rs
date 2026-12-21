//! The touchpad click of the selected PlayStation pad, pressed as View (the button the
//! PlayStation prompts draw as the touchpad).
//!
//! `hid-playstation` and `hid-sony` put the touchpad on an input node of its own, next to the
//! pad's: a left button and no pad buttons. Neither SDL (with its own PlayStation driver off)
//! nor the kernel pad node reports the click, so it is read here from that node. The node is
//! often not readable by the user (udev's `uaccess` tags joysticks, not touchpads); the pad's
//! hidraw node is read instead when it is, since every input report carries the click too.
//! Neither readable: one log line naming the udev rule, and View stays on Create.
//!
//! The node lookup and the report offsets follow PengVIn (`crates/pengvin-linux/src/input/pad.rs`,
//! `touchpad_node` and `touchpad_click`, GPL-3.0).

use super::playstation::{in_uevent, Sony};
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

const EV_KEY: u16 = 1;
const BTN_LEFT: u16 = 0x110;
const BTN_GAMEPAD: u16 = 0x130;
/// `struct input_event` on 64-bit Linux: a timeval, then type, code and value.
const EVENT: usize = 24;

/// Where the click is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    /// The touchpad's own event node (BTN_LEFT).
    Event,
    /// The pad's hidraw node: its input reports.
    Report(Sony),
}

pub(super) struct Touchpad {
    file: File,
    source: Source,
    down: bool,
    /// The node read, for the log.
    pub node: PathBuf,
}

/// The PlayStation pad's HID device above a selected input (`.../0003:054C:0CE6.0001/input/input8`),
/// and its kind. `None` for any other pad.
pub(super) fn sony_hid(selected: &Path) -> Option<(PathBuf, Sony, bool)> {
    selected.ancestors().take(4).find_map(|p| {
        let uevent = std::fs::read_to_string(p.join("uevent")).ok()?;
        let (kind, bt) = in_uevent(&uevent)?;
        Some((p.to_path_buf(), kind, bt))
    })
}

/// Whether bit `code` is set in a sysfs capability bitmap: space-separated hex words of the
/// kernel's `unsigned long`, the most significant first.
fn has_bit(bits: &str, code: u16) -> bool {
    const WORD: usize = u64::BITS as usize;
    let words: Vec<&str> = bits.split_whitespace().collect();
    let index = usize::from(code) / WORD;
    let Some(word) = words.len().checked_sub(index + 1).map(|i| words[i]) else {
        return false;
    };
    u64::from_str_radix(word, 16).is_ok_and(|w| w & (1 << (usize::from(code) % WORD)) != 0)
}

/// The event node of the input under `hid` that clicks like a touchpad: a left button and no
/// pad buttons.
pub(super) fn touchpad_node(hid: &Path) -> Option<PathBuf> {
    std::fs::read_dir(hid.join("input")).ok()?.flatten().find_map(|input| {
        let keys = std::fs::read_to_string(input.path().join("capabilities/key")).unwrap_or_default();
        if !has_bit(&keys, BTN_LEFT) || has_bit(&keys, BTN_GAMEPAD) {
            return None;
        }
        std::fs::read_dir(input.path())
            .ok()?
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .find(|n| n.starts_with("event"))
            .map(|n| Path::new("/dev/input").join(n))
    })
}

/// The pad's hidraw node.
pub(super) fn hidraw_node(hid: &Path) -> Option<PathBuf> {
    std::fs::read_dir(hid.join("hidraw"))
        .ok()?
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("hidraw"))
        .min()
        .map(|n| Path::new("/dev").join(n))
}

/// The touchpad click in a Sony pad's input report, as `hid-playstation` reads it: the second
/// bit of the third button byte. On a DualSense's full report (USB `0x01`, 64 bytes) the sticks,
/// triggers and a sequence byte come first; Bluetooth `0x31` has one byte more. The short
/// reports (DualSense before the driver asks for full ones, DualShock 4 over USB) have the
/// buttons after the four stick bytes; a DualShock 4's Bluetooth `0x11` two bytes later. `None`
/// for any other report.
pub(super) fn touchpad_click(kind: Sony, report: &[u8]) -> Option<bool> {
    let at = match (kind, report.first()?) {
        (Sony::DualSense, 0x01) if report.len() >= 64 => 10,
        (Sony::DualSense, 0x31) => 11,
        (_, 0x01) => 7,
        (Sony::DualShock4, 0x11) => 9,
        _ => return None,
    };
    report.get(at).map(|buttons| buttons & 0x02 != 0)
}

fn open_read(path: &Path) -> std::io::Result<File> {
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)
}

/// Why the click cannot be read, or nothing to read (not a PlayStation pad).
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Unavailable {
    NotSony,
    Unreadable(String),
}

impl Touchpad {
    /// The click of the pad above `selected`, from the touchpad's node or else the pad's hidraw.
    pub fn open(selected: &Path) -> Result<Self, Unavailable> {
        let (hid, kind, _) = sony_hid(selected).ok_or(Unavailable::NotSony)?;
        let mut why = Vec::new();
        if let Some(node) = touchpad_node(&hid) {
            match open_read(&node) {
                Ok(file) => return Ok(Self { file, source: Source::Event, down: false, node }),
                Err(e) => why.push(format!("{}: {e}", node.display())),
            }
        } else {
            why.push("no touchpad node".into());
        }
        if let Some(node) = hidraw_node(&hid) {
            match open_read(&node) {
                Ok(file) => return Ok(Self { file, source: Source::Report(kind), down: false, node }),
                Err(e) => why.push(format!("{}: {e}", node.display())),
            }
        } else {
            why.push("no hidraw node".into());
        }
        Err(Unavailable::Unreadable(why.join("; ")))
    }

    pub fn fd(&self) -> i32 {
        self.file.as_raw_fd()
    }

    pub fn down(&self) -> bool {
        self.down
    }

    /// Reads what is queued. `Ok(true)` when the click changed; `Err` when the node is gone.
    pub fn read(&mut self) -> std::io::Result<bool> {
        let before = self.down;
        let mut buf = [0u8; EVENT * 64];
        loop {
            let n = match self.file.read(&mut buf) {
                Ok(0) => return Err(ErrorKind::UnexpectedEof.into()),
                Ok(n) => n,
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            };
            match self.source {
                Source::Event => {
                    for ev in buf[..n].chunks_exact(EVENT) {
                        let ty = u16::from_ne_bytes([ev[16], ev[17]]);
                        let code = u16::from_ne_bytes([ev[18], ev[19]]);
                        if ty == EV_KEY && code == BTN_LEFT {
                            self.down = i32::from_ne_bytes([ev[20], ev[21], ev[22], ev[23]]) != 0;
                        }
                    }
                }
                // hidraw hands one report per read.
                Source::Report(kind) => {
                    if let Some(down) = touchpad_click(kind, &buf[..n]) {
                        self.down = down;
                    }
                }
            }
        }
        Ok(self.down != before)
    }

    pub fn from_hidraw(&self) -> bool {
        matches!(self.source, Source::Report(_))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capability_bits_are_read_from_the_least_significant_word() {
        // BTN_LEFT (0x110) is bit 16 of the fifth 64-bit word from the end.
        let touchpad = "10000 0 0 0 0";
        assert!(has_bit(touchpad, BTN_LEFT));
        assert!(!has_bit(touchpad, BTN_GAMEPAD));
        assert!(!has_bit("", BTN_LEFT));
        assert!(!has_bit("zz 0 0 0 0", BTN_LEFT));
        // a pad: BTN_SOUTH (0x130) is bit 48 of the same word
        assert!(has_bit("1000000000000 0 0 0 0", BTN_GAMEPAD));
    }

    #[test]
    fn the_click_is_found_in_each_report_kind() {
        let mut full = vec![0u8; 64];
        full[0] = 0x01;
        full[10] = 0x02;
        assert_eq!(touchpad_click(Sony::DualSense, &full), Some(true));
        full[10] = 0x05; // PS and mic, not the touchpad
        assert_eq!(touchpad_click(Sony::DualSense, &full), Some(false));
        let mut bt = vec![0u8; 78];
        bt[0] = 0x31;
        bt[11] = 0x02;
        assert_eq!(touchpad_click(Sony::DualSense, &bt), Some(true));
        let mut short = vec![0u8; 10];
        short[0] = 0x01;
        short[7] = 0x02;
        assert_eq!(touchpad_click(Sony::DualSense, &short), Some(true));
        assert_eq!(touchpad_click(Sony::DualShock4, &short), Some(true));
        let mut ds4bt = vec![0u8; 78];
        ds4bt[0] = 0x11;
        ds4bt[9] = 0x02;
        assert_eq!(touchpad_click(Sony::DualShock4, &ds4bt), Some(true));
        assert_eq!(touchpad_click(Sony::DualSense, &[0x11, 0, 0]), None);
        assert_eq!(touchpad_click(Sony::DualSense, &[]), None);
    }

    #[test]
    fn button_events_press_and_release_the_click() {
        use std::io::Write;
        use std::os::{fd::OwnedFd, unix::net::UnixStream};
        let (ours, mut peer) = UnixStream::pair().unwrap();
        ours.set_nonblocking(true).unwrap();
        let mut pad = Touchpad {
            file: File::from(OwnedFd::from(ours)),
            source: Source::Event,
            down: false,
            node: PathBuf::new(),
        };
        let event = |ty: u16, code: u16, value: i32| {
            let mut e = [0u8; EVENT];
            e[16..18].copy_from_slice(&ty.to_ne_bytes());
            e[18..20].copy_from_slice(&code.to_ne_bytes());
            e[20..24].copy_from_slice(&value.to_ne_bytes());
            e
        };
        assert!(!pad.read().unwrap(), "nothing queued");
        peer.write_all(&event(3, 0, 500)).unwrap(); // a touch position
        peer.write_all(&event(EV_KEY, BTN_LEFT, 1)).unwrap();
        peer.write_all(&event(0, 0, 0)).unwrap();
        assert!(pad.read().unwrap());
        assert!(pad.down());
        peer.write_all(&event(EV_KEY, 0x14a, 0)).unwrap(); // BTN_TOUCH up: not the click
        assert!(!pad.read().unwrap());
        peer.write_all(&event(EV_KEY, BTN_LEFT, 0)).unwrap();
        assert!(pad.read().unwrap());
        assert!(!pad.down());
        drop(peer);
        assert!(pad.read().is_err(), "a closed node is gone");
    }

    #[test]
    fn non_sony_inputs_have_no_touchpad() {
        assert_eq!(
            Touchpad::open(Path::new("/nonexistent/input/input3")).err(),
            Some(Unavailable::NotSony)
        );
    }
}
