//! Kernel fallback. Sysfs exposes the same capability bitmaps for joydev and
//! evdev siblings. Inspect those before opening a node, never grab a device.
use super::{
    joydev::{self, Layout},
    PadState,
};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read},
    os::{fd::AsRawFd, unix::fs::OpenOptionsExt},
    path::{Path, PathBuf},
};

#[derive(Default)]
struct Bits(Vec<u64>);
impl Bits {
    // sysfs prints longs in hex, most significant word first (x86-64).
    fn parse(s: &str) -> Self {
        Self(
            s.split_whitespace()
                .rev()
                .map(|w| u64::from_str_radix(w, 16).unwrap_or(0))
                .collect(),
        )
    }
    fn has(&self, n: usize) -> bool {
        self.0.get(n / 64).is_some_and(|x| x & (1 << (n % 64)) != 0)
    }
}
fn classify(ids: (u16, u16), name: &str, abs: &Bits, key: &Bits, prop: &Bits) -> Result<Layout, &'static str> {
    let name = name.to_ascii_lowercase();
    if prop.has(6) || name.contains("motion sensors") {
        return Err("motion sensor");
    }
    if name.contains("touchpad") {
        return Err("touchpad");
    }
    if !abs.has(0) || !abs.has(1) {
        return Err("no ABS_X/Y");
    }
    let generic = key.has(288) && (288..=319).chain(704..=743).filter(|&b| key.has(b)).count() >= 4;
    let gamepad = (304..=318).any(|b| key.has(b));
    if !gamepad && !generic {
        return Err("no gamepad buttons");
    }
    let z_pair = abs.has(2) && abs.has(5) && !abs.has(3) && !abs.has(4);
    // Logitech Dual Action: SDL's Linux mapping uses axes 2 and 3
    // (ABS_Z/RZ on the four-axis interface) for the right stick.
    let dual_action = ids == (0x046d, 0xc216);
    let z_stick = z_pair && (dual_action || (generic && !gamepad));
    Ok(Layout {
        explicit_only: !(key.has(304) && key.has(305)) || (z_pair && !dual_action),
        generic_buttons: generic && !key.has(304),
        z_stick,
        analog_triggers: [abs.has(2) && !z_stick, abs.has(5) && !z_stick],
        scanned: true,
    })
}

pub(super) struct Node {
    pub node: String,
    pub name: String,
    pub vendor: u16,
    pub product: u16,
    pub guid: String,
    pub input: PathBuf,
    pub layout: Result<Layout, &'static str>,
}
impl Node {
    pub fn js(&self) -> bool {
        self.node.starts_with("js")
    }
    pub fn backend(&self) -> &'static str {
        if self.js() {
            "joydev"
        } else if self.node.starts_with("hidraw") {
            "hidraw"
        } else {
            "evdev"
        }
    }
    pub fn path(&self) -> PathBuf {
        Path::new("/dev/input").join(&self.node)
    }
    pub fn feedback(&self) -> Option<PathBuf> {
        if !self.js() {
            return Some(self.path());
        }
        fs::read_dir(&self.input)
            .ok()?
            .flatten()
            .map(|e| e.file_name())
            .find(|n| n.as_encoded_bytes().starts_with(b"event"))
            .map(|n| Path::new("/dev/input").join(n))
    }
}
pub(super) fn scan() -> Vec<Node> {
    // Sort by numeric suffix, not lexical order (js2 before js10).
    let mut entries: Vec<_> = fs::read_dir("/dev/input")
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let n = e.file_name().into_string().ok()?;
            let (ev, idx) = n
                .strip_prefix("js")
                .map(|v| (false, v))
                .or_else(|| n.strip_prefix("event").map(|v| (true, v)))?;
            Some((ev, idx.parse::<u32>().ok()?, n))
        })
        .collect();
    entries.sort();
    entries
        .into_iter()
        .map(|(_, _, node)| inspect(node))
        .collect()
}

// A Steam Controller can expose only a hidraw interface. We never open it;
// SDL handles HIDAPI. Keep it in the inventory so the layout hint still appears.
pub(super) fn steam_interfaces() -> Vec<Node> {
    fs::read_dir("/sys/class/hidraw")
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let input = entry.path().join("device");
            let text = fs::read_to_string(input.join("uevent")).ok()?;
            let (vendor, product, name) = steam_hid(&text)?;
            Some(Node {
                input,
                node: entry.file_name().to_string_lossy().into_owned(),
                name: name.into(),
                vendor,
                product,
                guid: String::new(),
                layout: Err("raw HID interface; use SDL"),
            })
        })
        .collect()
}
fn steam_hid(text: &str) -> Option<(u16, u16, &str)> {
    let mut ids = text
        .lines()
        .find_map(|s| s.strip_prefix("HID_ID="))?
        .split(':');
    let vendor = u16::from_str_radix(ids.nth(1)?, 16).ok()?;
    if vendor != 0x28de {
        return None;
    }
    Some((
        vendor,
        u16::from_str_radix(ids.next()?, 16).ok()?,
        text.lines()
            .find_map(|s| s.strip_prefix("HID_NAME="))
            .unwrap_or("Steam Controller"),
    ))
}

/// The Linux gamecontrollerdb GUID (bus, vendor, product and version). SDL's
/// own GUID may additionally encode a name CRC or a particular HIDAPI driver.
fn linux_guid(bus: u16, vendor: u16, product: u16, version: u16, name: &str) -> String {
    let mut bytes = [0u8; 16];
    bytes[..2].copy_from_slice(&bus.to_le_bytes());
    if vendor != 0 && product != 0 {
        for (start, id) in [(4, vendor), (8, product), (12, version)] {
            bytes[start..start + 2].copy_from_slice(&id.to_le_bytes());
        }
    } else {
        for (dest, b) in bytes[4..].iter_mut().zip(name.bytes()) {
            *dest = b;
        }
    }
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
pub(super) fn inspect(node: String) -> Node {
    let dir = Path::new("/sys/class/input").join(&node).join("device");
    let text = |f: &str| {
        fs::read_to_string(dir.join(f))
            .unwrap_or_default()
            .trim()
            .to_owned()
    };
    let bits = |f| Bits::parse(&text(f));
    let id = |f| u16::from_str_radix(&text(f), 16).unwrap_or(0);
    let name = text("name");
    let vendor = id("id/vendor");
    let product = id("id/product");
    let layout = classify(
        (vendor, product),
        &name,
        &bits("capabilities/abs"),
        &bits("capabilities/key"),
        &bits("properties"),
    );
    let guid = linux_guid(id("id/bustype"), vendor, product, id("id/version"), &name);
    Node {
        guid,
        input: dir.canonicalize().unwrap_or_else(|_| dir.clone()),
        name,
        vendor,
        product,
        node,
        layout,
    }
}

pub(super) enum Reader {
    Js(joydev::Device),
    Event(Events),
}
impl Reader {
    pub fn fd(&self) -> i32 {
        match self {
            Self::Js(j) => j.fd(),
            Self::Event(e) => e.file.as_raw_fd(),
        }
    }
    pub fn open(n: &Node, layout: Layout) -> io::Result<Self> {
        if n.js() {
            joydev::Device::open(&n.path(), layout).map(Self::Js)
        } else {
            Events::open(&n.path(), layout).map(Self::Event)
        }
    }
    pub fn sample(&mut self, changed: impl FnMut(u64, PadState)) -> Option<super::host::Drain> {
        match self {
            Self::Js(j) => j.sample(changed),
            Self::Event(e) => e.sample(changed).ok(),
        }
    }
}
#[repr(C)]
#[derive(Default, Copy, Clone)]
struct Abs {
    value: i32,
    min: i32,
    max: i32,
    fuzz: i32,
    flat: i32,
    resolution: i32,
}
impl Abs {
    fn normalize(self, value: i32) -> i16 {
        if self.max <= self.min {
            return 0;
        }
        // Linux joydev_connect sets the two dead-zone boundaries and a Q14
        // coefficient; joydev_correct shifts *after* multiplying and saturates.
        let center = (i64::from(self.max) + i64::from(self.min)) / 2;
        let flat = i64::from(self.flat);
        let divisor = (i64::from(self.max) - i64::from(self.min)) / 2 - 2 * flat;
        if divisor <= 0 {
            return 0;
        }
        let d = i64::from(value) - center;
        let outside = d - d.clamp(-flat, flat);
        ((outside * ((1 << 29) / divisor) >> 14).clamp(-32767, 32767)) as i16
    }

}
fn abs_info(fd: i32, code: u16) -> io::Result<Abs> {
    let mut a = Abs::default();
    if unsafe { libc::ioctl(fd, 0x80184540 + u64::from(code), &mut a) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(a)
}
// Some analog keyboards advertise an extra gamepad whose first report never
// arrives. Its unsigned sticks would be read as held in the corner. Require
// both X and Y and every other candidate stick axis to be at unsigned zero.
// Check Z/Rz too if there's no Rx/Ry pair (e.g. a Bluetooth pad). A missing
// reading isn't evidence against the device.
fn idle_sticks(advertised: u64, read: impl Fn(u16) -> io::Result<Abs>) -> bool {
    let right = if advertised & 0b11000 == 0 { [2, 5] } else { [3, 4] };
    advertised & 3 == 3 && [0, 1, right[0], right[1]].into_iter().all(|code| {
        advertised & (1 << code) == 0
            || read(code).is_ok_and(|a| a.min == 0 && a.max > 0 && a.value == 0)
    })
}

/// Probe only classified event nodes, never a keyboard or a hidraw interface.
pub(super) fn idle_gamepad(node: &Node) -> bool {
    if node.layout.is_err() || !node.node.starts_with("event") {
        return false;
    }
    let Ok(file) = OpenOptions::new().read(true).custom_flags(libc::O_NONBLOCK).open(node.path()) else {
        return false;
    };
    let fd = file.as_raw_fd();
    advertised_axes(fd).is_ok_and(|bits| idle_sticks(bits, |code| abs_info(fd, code)))
}

fn advertised_axes(fd: i32) -> io::Result<u64> {
    let mut advertised = 0u64; // EVIOCGBIT(EV_ABS, sizeof(unsigned long))
    if unsafe { libc::ioctl(fd, 0x80084523, &mut advertised) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(advertised)
}

const AXES: [u16; 8] = [0, 1, 2, 3, 4, 5, 16, 17];
pub(super) struct Events {
    file: File,
    layout: Layout,
    axes: [Option<Abs>; 18],
    advertised: u64,
    state: PadState,
    dropped: bool,
}
impl Events {
    fn open(path: &Path, layout: Layout) -> io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(path)?;
        // input_event.time uses CLOCK_REALTIME by default. Ask this fd to use
        // the GameInput timestamp clock before taking its initial snapshot.
        if unsafe { libc::ioctl(file.as_raw_fd(), 0x400445a0, &libc::CLOCK_MONOTONIC) } < 0 {
            return Err(io::Error::last_os_error());
        }
        let advertised = advertised_axes(file.as_raw_fd())?;
        let mut e = Self::from_file(file, layout, advertised);
        e.snapshot()?;
        Ok(e)
    }
    pub(super) fn from_file(file: File, layout: Layout, advertised: u64) -> Self {
        Self {
            file,
            advertised,
            layout,
            axes: [None; 18],
            state: PadState::default(),
            dropped: false,
        }
    }
    fn snapshot(&mut self) -> io::Result<()> {
        self.state = PadState::default();
        let fd = self.file.as_raw_fd();
        self.snapshot_axes(|code| abs_info(fd, code))?;
        let mut keys = [0u8; 96]; // EVIOCGKEY(KEY_CNT / 8)
        if unsafe { libc::ioctl(self.file.as_raw_fd(), 0x80604518, keys.as_mut_ptr()) } < 0 {
            return Err(io::Error::last_os_error());
        }
        for code in 288..768 {
            if keys[code / 8] & (1 << (code % 8)) != 0 {
                self.layout.apply(&mut self.state, 1, code as u16, 1);
            }
        }
        Ok(())
    }
    fn snapshot_axes(&mut self, mut read: impl FnMut(u16) -> io::Result<Abs>) -> io::Result<()> {
        for code in AXES {
            if self.advertised & (1 << code) == 0 {
                continue;
            }
            let a = read(code)?;
            self.axes[code as usize] = Some(a);
            self.axis(code, a.value);
        }
        Ok(())
    }
    fn axis(&mut self, code: u16, value: i32) {
        if let Some(Some(a)) = self.axes.get(code as usize) {
            let v = if matches!(code, 16 | 17) {
                value.signum() as i16
            } else {
                a.normalize(value)
            };
            self.layout.apply(&mut self.state, 2, code, v);
        }
    }
    fn sample(&mut self, mut changed: impl FnMut(u64, PadState)) -> io::Result<super::host::Drain> {
        let mut buf = [0; 24 * 64]; // struct input_event, x86-64
        match self.file.read(&mut buf) {
            Ok(0) => Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                for e in buf[..n].chunks_exact(24) {
                    let kind = u16::from_ne_bytes([e[16], e[17]]);
                    let code = u16::from_ne_bytes([e[18], e[19]]);
                    let value = i32::from_ne_bytes(e[20..24].try_into().unwrap());
                    let old = self.state;
                    match (kind, code) {
                        (0, 3) => self.dropped = true,
                        (0, 0) if self.dropped => {
                            self.snapshot()?;
                            self.dropped = false;
                        }
                        _ if self.dropped => (),
                        (1, _) => self.layout.apply(&mut self.state, 1, code, value as i16),
                        (3, _) => self.axis(code, value),
                        _ => (),
                    }
                    if old != self.state {
                        let sec = u64::from_ne_bytes(e[0..8].try_into().unwrap());
                        let us = u64::from_ne_bytes(e[8..16].try_into().unwrap());
                        changed(sec * 1_000_000 + us, self.state)
                    }
                }
                Ok(super::host::Drain {
                    pad: self.state,
                    more: n == buf.len(),
                })
            }
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                ) =>
            {
                Ok(super::host::Drain {
                    pad: self.state,
                    more: e.kind() == io::ErrorKind::Interrupted,
                })
            }
            Err(e) => Err(e),
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn bits(codes: &[usize]) -> Bits {
        let mut b = vec![0; 12];
        for &n in codes {
            b[n / 64] |= 1 << (n % 64)
        }
        Bits(b)
    }
    #[test]
    fn unsigned_zero_sticks_require_a_pair_and_exclude_triggers() {
        let axis = |min, value| Ok(Abs { min, max: 510, value, ..Abs::default() });
        assert!(idle_sticks(0x3f, |_| axis(0, 0)));
        assert!(!idle_sticks(1, |_| axis(0, 0)));
        assert!(!idle_sticks(3, |_| axis(-510, 0)));
        assert!(!idle_sticks(3, |_| Ok(Abs::default())));
        assert!(!idle_sticks(3, |_| Err(io::ErrorKind::Interrupted.into())));
        assert!(!idle_sticks(0x3f, |c| axis(0, if c == 4 { 255 } else { 0 })));
        assert!(!idle_sticks(0x27, |c| axis(0, if c == 5 { 255 } else { 0 })));
        assert!(idle_sticks(0x3f, |c| {
            assert!(!matches!(c, 2 | 5));
            axis(0, 0)
        }));
    }

    #[test]
    fn classify_kernel_nodes() {
        let classify = |name: &str, abs: &Bits, key: &Bits, prop: &Bits| super::classify((0, 0), name, abs, key, prop);
        let axes = Bits::parse("3f");
        let xpad = bits(&[304, 305]);
        let no = Bits::default();
        assert!(classify("xpad", &axes, &xpad, &no)
            .unwrap()
            .for_selection(false)
            .is_ok());
        let mixed = classify("mixed", &axes, &bits(&[288, 289, 290, 291, 316]), &no).unwrap();
        assert!(mixed.for_selection(false).is_err());
        assert!(mixed.for_selection(true).unwrap().generic_buttons);
        let four_axes = bits(&[0, 1, 2, 5]);
        let ambiguous = classify("unknown", &four_axes, &xpad, &no).unwrap();
        assert!(ambiguous.for_selection(false).is_err());
        assert!(!ambiguous.for_selection(true).unwrap().z_stick);
        let identified = super::classify((0x046d, 0xc216), "Dual Action", &four_axes, &xpad, &no).unwrap();
        assert!(identified.for_selection(false).unwrap().z_stick);
        assert!(
            classify(
                "8BitDo DInput",
                &bits(&[0, 1, 2, 5]),
                &bits(&[288, 289, 290, 291]),
                &no
            )
            .unwrap()
            .z_stick
        );
        let joystick = classify("flight", &axes, &bits(&[288, 289, 290, 291]), &no).unwrap();
        assert!(joystick.for_selection(false).is_err());
        assert!(joystick.for_selection(true).is_ok());
        let layout = classify(
            "trigger pad",
            &bits(&[0, 1, 2, 5]),
            &bits(&[304, 312, 313]),
            &no,
        )
        .unwrap();
        let mut state = PadState::default();
        for c in [2, 5] {
            layout.apply(&mut state, 2, c, 0);
        }
        for c in [312, 313] {
            layout.apply(&mut state, 1, c, 1);
        }
        assert_eq!(
            (state.left_trigger, state.right_trigger, state.right_x),
            (0.5, 0.5, 0.)
        );
        assert!(classify("IMU", &axes, &xpad, &bits(&[6])).is_err());
        for name in ["Pad Motion Sensors", "Pad Touchpad"] {
            assert!(classify(name, &axes, &xpad, &no).is_err());
        }
        assert!(classify(
            "Steam Controller keyboard/mouse",
            &no,
            &bits(&[30, 272]),
            &no
        )
        .is_err());
    }
    #[test]
    fn raw_only_steam_receiver_is_visible_without_opening_it() {
        assert_eq!(
            steam_hid("HID_ID=0003:000028DE:00001142\nHID_NAME=Valve receiver\n"),
            Some((0x28de, 0x1142, "Valve receiver"))
        );
        assert_eq!(steam_hid("HID_ID=0003:0000054C:00000CE6"), None);
    }
    #[test]
    fn kernel_guid_uses_linux_bus_vendor_product_and_version() {
        assert_eq!(
            linux_guid(3, 0x2dc8, 0x310b, 0x114, "test"),
            "03000000c82d00000b31000014010000"
        );
    }
    #[test]
    fn event_stream_keeps_short_taps_and_drops_state_on_disconnect() {
        use std::{
            io::Write,
            os::{fd::OwnedFd, unix::net::UnixStream},
        };
        let (rx, mut tx) = UnixStream::pair().unwrap();
        let mut reader = Events {
            file: File::from(OwnedFd::from(rx)),
            advertised: 3,
            layout: Layout {
                scanned: true,
                z_stick: true,
                generic_buttons: true,
                ..Default::default()
            },
            axes: [None; 18],
            state: PadState::default(),
            dropped: false,
        };
        // EVIOCGABS can succeed with zero-filled data even for absent axes.
        for _ in 0..2 {
            // same snapshot on open and after SYN_DROPPED
            reader
                .snapshot_axes(|code| {
                    assert!(code <= 1);
                    Ok(Abs::default())
                })
                .unwrap();
            assert_eq!(
                (reader.state.left_trigger, reader.state.right_trigger),
                (0., 0.)
            );
        }
        reader.axes[5] = Some(Abs {
            min: 0,
            max: 255,
            ..Default::default()
        });
        reader.axes[16] = Some(Abs {
            min: -1,
            max: 1,
            ..Default::default()
        });
        for (i, (kind, code, value)) in [(1u16, 288u16, 1i32), (1, 288, 0), (3, 5, 0), (3, 16, -1)].into_iter().enumerate() {
            let mut e = [0; 24];
            e[..8].copy_from_slice(&12u64.to_ne_bytes());
            e[8..16].copy_from_slice(&(345u64 + i as u64 * 30_000).to_ne_bytes());
            e[16..18].copy_from_slice(&kind.to_ne_bytes());
            e[18..20].copy_from_slice(&code.to_ne_bytes());
            e[20..].copy_from_slice(&value.to_ne_bytes());
            tx.write_all(&e).unwrap();
        }
        let mut history = vec![];
        let s = reader
            .sample(|time, s| {
                assert_eq!(time, 12_000_345 + history.len() as u64 * 30_000);
                history.push(s)
            })
            .unwrap();
        assert_eq!(history.len(), 4);
        assert_eq!(history[0].buttons, super::super::A);
        assert_eq!(history[1].buttons, 0);
        assert!(!s.more);
        assert_eq!((s.pad.right_y, s.pad.buttons), (1., super::super::LEFT));
        tx.write_all(&[0; 24 * 65]).unwrap();
        assert!(reader.sample(|_, _| {}).unwrap().more);
        assert!(!reader.sample(|_, _| {}).unwrap().more);
        tx.shutdown(std::net::Shutdown::Write).unwrap();
        assert_eq!(
            reader.sample(|_, _| {}).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
    }
    #[test]
    fn evdev_ranges_and_hats() {
        let a = Abs {
            min: 0,
            max: 255,
            ..Default::default()
        };
        let calibrated = Abs {
            min: -100,
            max: 100,
            flat: 10,
            ..a
        };
        assert_eq!(
            [-100, -55, -10, 5, 10, 55, 100].map(|v| calibrated.normalize(v)),
            [-32767, -18432, 0, 0, 0, 18431, 32767]
        );
        assert_eq!(
            [a.normalize(0), a.normalize(127), a.normalize(300)],
            [-32767, 0, 32767]
        );
    }
}
