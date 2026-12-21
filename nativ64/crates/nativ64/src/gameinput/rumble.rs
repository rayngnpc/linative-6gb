//! Rumble on the selected host pad (`NATIV64_RUMBLE=1`; off unless set,
//! and never with `NATIV64_PAD=off`). SDL drives the motors of pads it opens.
//!
//! The title's `SetRumbleState` levels (low frequency, the heavy left motor; high frequency, the
//! light right one) become one `FF_RUMBLE` effect on the selected kernel pad's event node
//! when using joydev or evdev: uploaded with `EVIOCSFF`, played and stopped with
//! `EV_FF` events, its length the longest there is (65 s) and played again every
//! [`REPLAY`] while the levels stay up. Any pad whose driver offers `FF_RUMBLE` takes it: Xbox
//! pads (`xpad`), Sony's (`hid-playstation`, `hid-sony`), and Steam's virtual pad, which hands
//! it to the controller it stands for.
//!
//! The call returns at once (as larp's `Rumbler` does): a thread of ours sets the newest levels
//! when they change. A pad without force feedback, an event node that cannot be opened for
//! writing, or a write that fails is one line in the log; input is never affected, and the
//! node is looked for again every [`RETRY`] while the title asks for rumble. Closing the node
//! (the process ending) stops the effect: the kernel erases a file's effects with it.

use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

/// `EVIOCSFF`: `_IOW('E', 0x80, struct ff_effect)`.
const EVIOCSFF: u64 = 0x4030_4580;
/// `EVIOCGBIT(EV_FF, 16)`: the force-feedback capability bits.
const EVIOCGBIT_FF: u64 = 0x8010_4535;
const EV_FF: u16 = 0x15;
const FF_RUMBLE: u16 = 0x50;
/// The longest an effect can play (milliseconds).
const LENGTH: u16 = 0xffff;
/// A rumble held this long is played again, before its length runs out.
const REPLAY: Duration = Duration::from_secs(30);
/// How long a node that could not be used is left alone.
const RETRY: Duration = Duration::from_secs(2);

/// `struct ff_effect` for an `FF_RUMBLE` effect (x86-64 layout, 48 bytes).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct FfEffect {
    kind: u16,
    id: i16,
    direction: u16,
    trigger_button: u16,
    trigger_interval: u16,
    replay_length: u16,
    replay_delay: u16,
    _pad: u16,
    strong: u16,
    weak: u16,
    _rest: [u8; 28],
}
const _: () = assert!(size_of::<FfEffect>() == 48 && std::mem::offset_of!(FfEffect, strong) == 16);

/// The rumble effect `id` (-1: a new one) with the heavy motor at `strong`, the light at `weak`.
pub(super) fn rumble_effect(id: i16, strong: u16, weak: u16) -> FfEffect {
    FfEffect {
        kind: FF_RUMBLE,
        id,
        direction: 0,
        trigger_button: 0,
        trigger_interval: 0,
        replay_length: LENGTH,
        replay_delay: 0,
        _pad: 0,
        strong,
        weak,
        _rest: [0; 28],
    }
}

/// The `struct input_event` that plays (`on`) or stops effect `id` (24 bytes, no time).
pub(super) fn play_event(id: i16, on: bool) -> [u8; 24] {
    let mut e = [0u8; 24];
    e[16..18].copy_from_slice(&EV_FF.to_ne_bytes());
    e[18..20].copy_from_slice(&id.to_ne_bytes());
    e[20..24].copy_from_slice(&i32::from(on).to_ne_bytes());
    e
}

/// A level of the title's (0 to 1) as a motor magnitude.
pub(super) fn magnitude(level: f32) -> u16 {
    if level.is_finite() {
        (level.clamp(0.0, 1.0) * f32::from(u16::MAX)).round() as u16
    } else {
        0
    }
}

/// inputN is shared by joydev and evdev siblings. Record the identity at
/// selection, not when the first motor request opens the reusable eventN.
#[derive(Debug, PartialEq)]
pub(super) struct Identity {
    parent: std::path::PathBuf,
    id: [u16; 4],
    phys: Vec<u8>,
}
impl Identity {
    pub fn selected(parent: &std::path::Path) -> Option<Self> {
        let id = |field| {
            u16::from_str_radix(
                std::fs::read_to_string(parent.join("id").join(field))
                    .ok()?
                    .trim(),
                16,
            )
            .ok()
        };
        let mut phys = std::fs::read(parent.join("phys")).ok()?;
        if phys.last() == Some(&b'\n') {
            phys.pop();
        }
        Some(Self {
            parent: parent.canonicalize().ok()?,
            id: [
                id("bustype")?,
                id("vendor")?,
                id("product")?,
                id("version")?,
            ],
            phys,
        })
    }
    fn verify(
        &self,
        parent: Option<&std::path::Path>,
        id: [u16; 4],
        phys: &[u8],
    ) -> io::Result<()> {
        if parent == Some(self.parent.as_path()) && self.id == id && self.phys == phys {
            Ok(())
        } else {
            Err(io::Error::other("selected input device changed"))
        }
    }
    fn verify_file(&self, file: &File) -> io::Result<()> {
        let fd = file.as_raw_fd();
        let mut id = [0u16; 4];
        let mut phys = [0u8; 256];
        // EVIOCGID and EVIOCGPHYS, on the same descriptor that will receive EVIOCSFF.
        if unsafe { libc::ioctl(fd, 0x80084502, id.as_mut_ptr()) } < 0 {
            return Err(io::Error::last_os_error());
        }
        let n = unsafe { libc::ioctl(fd, 0x81004507, phys.as_mut_ptr()) };
        // A virtual device need not have a physical address (ENOENT).
        if n < 0 && io::Error::last_os_error().raw_os_error() != Some(libc::ENOENT) {
            return Err(io::Error::last_os_error());
        }
        self.verify(
            super::playstation::sys_device(&file.metadata()?).as_deref(),
            id,
            phys.split(|&b| b == 0).next().unwrap(),
        )
    }
}

/// An event node with force feedback, and our effect on it.
struct Node {
    file: File,
    path: std::path::PathBuf,
    /// The effect's id once uploaded.
    id: i16,
}

impl Node {
    fn open(path: std::path::PathBuf, selected: &Identity) -> io::Result<Node> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
            .open(&path)
            .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        selected.verify_file(&file)?;
        let mut bits = [0u8; 16];
        // SAFETY: the kernel writes at most the 16 bytes the request encodes.
        if unsafe { libc::ioctl(file.as_raw_fd(), EVIOCGBIT_FF as _, bits.as_mut_ptr()) } < 0 {
            return Err(io::Error::last_os_error());
        }
        if bits[usize::from(FF_RUMBLE / 8)] & (1 << (FF_RUMBLE % 8)) == 0 {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("{} has no FF_RUMBLE", path.display()),
            ));
        }
        Ok(Node { file, path, id: -1 })
    }

    /// Sets the motors: the effect uploaded (or changed) and played, or stopped at 0.
    fn set(&mut self, (strong, weak): (u16, u16)) -> io::Result<()> {
        if strong == 0 && weak == 0 {
            if self.id >= 0 {
                self.file.write_all(&play_event(self.id, false))?;
            }
            return Ok(());
        }
        let mut effect = rumble_effect(self.id, strong, weak);
        // SAFETY: a valid ff_effect; the kernel writes the id back into it.
        if unsafe { libc::ioctl(self.file.as_raw_fd(), EVIOCSFF as _, &mut effect) } < 0 {
            return Err(io::Error::last_os_error());
        }
        self.id = effect.id;
        self.file.write_all(&play_event(self.id, true))
    }
}

static WANTED: Mutex<(u16, u16)> = Mutex::new((0, 0));

/// Whether rumble is on: `NATIV64_RUMBLE=1`, and the host pad is read.
pub(super) fn enabled(rumble: Option<&str>, pad_read: bool) -> bool {
    rumble.map(str::trim) == Some("1") && pad_read
}

static ON: LazyLock<bool> = LazyLock::new(|| {
    enabled(
        std::env::var("NATIV64_RUMBLE").ok().as_deref(),
        super::host_pad_wanted(std::env::var("NATIV64_PAD").ok().as_deref()),
    )
});

pub(super) fn set(low: f32, high: f32) {
    if *ON {
        let request = (magnitude(low), magnitude(high));
        let mut wanted = WANTED.lock().unwrap_or_else(|e| e.into_inner());
        if *wanted != request {
            *wanted = request;
            super::host::wake();
        }
    }
}

#[derive(Default)]
pub(super) struct Output {
    node: Option<Node>,
    retry_at: Option<Instant>,
    applied: (u16, u16),
    played: Option<Instant>,
    said: bool,
    generation: u64,
}
impl Output {
    pub fn update(&mut self, host: &super::host::Host) {
        if !*ON {
            return;
        }
        let wanted = *WANTED.lock().unwrap_or_else(|e| e.into_inner());
        if self.generation != host.generation() {
            *self = Self {
                generation: host.generation(),
                ..Default::default()
            };
        }
        let replay = wanted != (0, 0) && self.played.is_some_and(|t| t.elapsed() >= REPLAY);
        if wanted == self.applied && !replay {
            return;
        }
        if let Some(ok) = host.sdl_rumble(wanted) {
            if !ok && !self.said {
                eprintln!(
                    "nativ64: the selected SDL gamepad refused rumble; input is not affected"
                );
            }
            self.said = !ok;
            self.applied = wanted;
            self.played = Some(Instant::now());
            return;
        }
        let Some((path, identity)) = host.feedback() else {
            self.node = None;
            return;
        };
        if self.node.is_none()
            && wanted != (0, 0)
            && self.retry_at.is_none_or(|t| Instant::now() >= t)
        {
            match Node::open(path, identity) {
                Ok(n) => {
                    eprintln!("nativ64: rumble: {} has force feedback", n.path.display());
                    self.node = Some(n);
                    self.said = false;
                }
                Err(e) => {
                    if !self.said {
                        eprintln!("nativ64: rumble: no pad to rumble ({e}); input is not affected, tried again while the title asks");
                        self.said = true;
                    }
                    self.retry_at = Some(Instant::now() + RETRY);
                }
            }
        }
        let Some(n) = self.node.as_mut() else {
            // without a node the levels are kept for when one comes
            if wanted == (0, 0) {
                self.applied = wanted;
            }
            return;
        };
        match n.set(wanted) {
            Ok(()) => {
                self.applied = wanted;
                self.played = Some(Instant::now());
            }
            Err(e) => {
                eprintln!(
                    "nativ64: rumble: {} refused the effect ({e}); looked for again",
                    n.path.display()
                );
                self.node = None;
                self.applied = (0, 0);
                self.retry_at = Some(Instant::now() + RETRY);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reused_event_node_must_match_every_identity_field() {
        let selected = Identity {
            parent: "input7".into(),
            id: [3, 1, 2, 4],
            phys: b"usb-3".to_vec(),
        };
        let parent = Some(selected.parent.as_path());
        assert!(selected.verify(parent, selected.id, b"usb-3").is_ok());
        assert!(selected.verify(None, selected.id, b"usb-3").is_err());
        assert!(selected.verify(parent, [0; 4], b"usb-3").is_err());
        assert!(selected.verify(parent, selected.id, b"usb-4").is_err());
    }
    #[test]
    fn the_effect_is_the_kernels_layout() {
        let e = rumble_effect(-1, 0x1234, 0xabcd);
        // SAFETY: plain data of 48 bytes.
        let bytes: [u8; 48] = unsafe { std::mem::transmute(e) };
        assert_eq!(&bytes[0..2], &FF_RUMBLE.to_ne_bytes()); // type
        assert_eq!(&bytes[2..4], &(-1i16).to_ne_bytes()); // id: a new effect
        assert_eq!(&bytes[10..12], &LENGTH.to_ne_bytes()); // replay.length
        assert_eq!(&bytes[12..14], &[0, 0]); // replay.delay
        assert_eq!(&bytes[16..18], &0x1234u16.to_ne_bytes()); // u.rumble.strong_magnitude
        assert_eq!(&bytes[18..20], &0xabcdu16.to_ne_bytes()); // u.rumble.weak_magnitude
        assert!(bytes[20..].iter().all(|&b| b == 0));
        // EVIOCSFF encodes the struct's size
        assert_eq!((EVIOCSFF >> 16) & 0x3fff, 48);
        assert_eq!(EVIOCGBIT_FF & 0xff, 0x20 + u64::from(EV_FF));
    }

    #[test]
    fn play_and_stop_events() {
        let on = play_event(3, true);
        assert!(on[..16].iter().all(|&b| b == 0), "no time");
        assert_eq!(&on[16..], &[0x15, 0, 3, 0, 1, 0, 0, 0]);
        assert_eq!(&play_event(3, false)[20..], &[0, 0, 0, 0]);
    }

    #[test]
    fn levels_become_magnitudes() {
        assert_eq!(magnitude(0.0), 0);
        assert_eq!(magnitude(1.0), 0xffff);
        assert_eq!(magnitude(0.5), 0x8000);
        assert_eq!(magnitude(2.0), 0xffff);
        assert_eq!(magnitude(-1.0), 0);
        assert_eq!(magnitude(f32::NAN), 0);
    }

    #[test]
    fn rumble_is_off_unless_asked_and_never_without_the_pad() {
        assert!(!enabled(None, true));
        assert!(!enabled(Some("0"), true));
        assert!(enabled(Some(" 1 "), true));
        assert!(!enabled(Some("1"), false));
    }
}
