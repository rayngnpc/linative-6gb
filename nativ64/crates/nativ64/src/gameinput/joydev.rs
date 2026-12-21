//! Linux joystick API. The explicit `js` mode keeps the original js0 map.
use super::{
    PadState, A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_THUMB, MENU, RIGHT, RIGHT_SHOULDER,
    RIGHT_THUMB, UP, VIEW, X, Y,
};
use std::fs::{File, OpenOptions};
use std::io::{self, Read};
use std::os::{fd::AsRawFd, unix::fs::OpenOptionsExt};
use std::path::Path;

pub(super) struct Device {
    layout: Layout,
    path: String,
    file: File,
    axes: [u8; 64],
    buttons: [u16; 512],
    state: PadState,
    /// Whether the state the device connected with has been looked at ([`far_from_rest`]).
    greeted: bool,
    drained_through: u64,
}

impl Device {
    pub fn fd(&self) -> i32 {
        self.file.as_raw_fd()
    }
    pub(super) fn open(path: &Path, layout: Layout) -> io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(path)?;
        let mut dev = Self {
            path: path.display().to_string(),
            layout,
            file,
            axes: [0; 64],
            buttons: [0; 512],
            state: Default::default(),
            greeted: false,
            drained_through: 0,
        };
        // JSIOCGAXMAP and JSIOCGBTNMAP from linux/joystick.h (x86-64).
        // SAFETY: kernel writes exactly the array size encoded in each request.
        unsafe {
            if libc::ioctl(dev.file.as_raw_fd(), 0x80406a32, dev.axes.as_mut_ptr()) < 0
                || libc::ioctl(dev.file.as_raw_fd(), 0x84006a34, dev.buttons.as_mut_ptr()) < 0
            {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(dev)
    }
}

/// Layout quirks apply only to classified pads, never in legacy js0 mode.
#[derive(Clone, Copy, Default)]
pub(super) struct Layout {
    pub explicit_only: bool,
    pub generic_buttons: bool,
    pub z_stick: bool,
    pub scanned: bool,
    pub analog_triggers: [bool; 2],
}
impl Layout {
    pub fn for_selection(self, explicit: bool) -> Result<Self, &'static str> {
        if self.explicit_only && !explicit {
            Err("ambiguous joystick; select by name or index")
        } else {
            Ok(self)
        }
    }
    pub fn apply(self, st: &mut PadState, kind: u8, mut code: u16, v: i16) {
        if self.scanned && kind & 0x7f == 1 {
            if self.generic_buttons && (288..=299).contains(&code) {
                // Generic HID buttons 1..12: face, shoulders, triggers, view/menu, sticks.
                code = [304, 305, 307, 308, 310, 311, 312, 313, 314, 315, 317, 318]
                    [usize::from(code - 288)];
            }
            match code {
                312 => {
                    if !self.analog_triggers[0] {
                        st.left_trigger = f32::from(v != 0);
                    }
                    return;
                }
                313 => {
                    if !self.analog_triggers[1] {
                        st.right_trigger = f32::from(v != 0);
                    }
                    return;
                }
                704..=707 => code = [546, 547, 544, 545][usize::from(code - 704)],
                _ => (),
            }
        } else if self.z_stick && kind & 0x7f == 2 {
            code = match code {
                2 => 3,
                5 => 4,
                _ => code,
            };
        }
        apply(st, kind, code, v);
    }
}

fn apply(st: &mut PadState, kind: u8, code: u16, v: i16) {
    match kind & 0x7f {
        // JS_EVENT_INIT carries the current state in the same format.
        1 => {
            let bit = match code {
                304 => A,
                305 => B,
                307 => X,
                308 => Y,
                310 => LEFT_SHOULDER,
                311 => RIGHT_SHOULDER,
                314 => VIEW,
                315 => MENU,
                317 => LEFT_THUMB,
                318 => RIGHT_THUMB,
                544 => UP,
                545 => DOWN,
                546 => LEFT,
                547 => RIGHT,
                _ => return,
            };
            if v != 0 {
                st.buttons |= bit
            } else {
                st.buttons &= !bit
            }
        }
        2 => {
            let stick = (f32::from(v) / 32767.).max(-1.);
            let trigger = (stick + 1.) * 0.5;
            match code {
                0 => st.left_x = stick,
                1 => st.left_y = -stick,
                2 => st.left_trigger = trigger,
                3 => st.right_x = stick,
                4 => st.right_y = -stick,
                5 => st.right_trigger = trigger,
                16 | 17 => {
                    let (neg, pos) = if code == 16 {
                        (LEFT, RIGHT)
                    } else {
                        (UP, DOWN)
                    };
                    st.buttons &= !(neg | pos);
                    st.buttons |= if v < 0 {
                        neg
                    } else if v > 0 {
                        pos
                    } else {
                        0
                    };
                }
                _ => (),
            }
        }
        _ => (),
    }
}

/// A stick this far from its centre in the state a pad connects with is not at rest.
const REST_LIMIT: f32 = 0.5;

/// The sticks of `st` that are further than [`REST_LIMIT`] from their centre, as text for the
/// log; `None` when both are near it. A pad that connects like this is held, worn or needs
/// calibrating, and the title would walk or turn by itself.
fn far_from_rest(st: &PadState) -> Option<String> {
    let far = |x: f32, y: f32| x.abs().max(y.abs()) > REST_LIMIT;
    let mut said = Vec::new();
    if far(st.left_x, st.left_y) {
        said.push(format!("left stick at {:.2},{:.2}", st.left_x, st.left_y));
    }
    if far(st.right_x, st.right_y) {
        said.push(format!(
            "right stick at {:.2},{:.2}",
            st.right_x, st.right_y
        ));
    }
    (!said.is_empty()).then(|| said.join(", "))
}

impl Device {
    pub(super) fn sample(
        &mut self,
        mut changed: impl FnMut(u64, PadState),
    ) -> Option<super::host::Drain> {
        let dev = self;
        let mut buf = [0; 512];
        let started = super::now_micros();
        let more = match dev.file.read(&mut buf) {
            Ok(n) if n >= 8 => {
                for e in buf[..n].chunks_exact(8) {
                    let idx = usize::from(e[7]);
                    let code = if e[6] & 0x7f == 1 {
                        dev.buttons.get(idx).copied()
                    } else {
                        dev.axes.get(idx).copied().map(u16::from)
                    };
                    if let Some(code) = code {
                        let old = dev.state;
                        dev.layout.apply(
                            &mut dev.state,
                            e[6],
                            code,
                            i16::from_ne_bytes([e[4], e[5]]),
                        );
                        if dev.state != old {
                            // js_event does not use evdev's selectable clock.
                            // The last empty read is a safe lower bound; drain
                            // time would make old masked presses look new.
                            changed(dev.drained_through, dev.state);
                        }
                    }
                }
                // The first read carries the state the pad connected with.
                if !dev.greeted {
                    dev.greeted = true;
                    if let Some(far) = far_from_rest(&dev.state) {
                        eprintln!(
                            "nativ64: gamepad {} connects with its {far} (x right, y up; 1 is the full throw): \
                             the title will move by itself unless something is holding the stick. \
                             Centre or calibrate the pad, or start with NATIV64_PAD=off to play without it", dev.path
                        );
                    }
                }
                n == buf.len()
            }
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                ) =>
            {
                e.kind() == io::ErrorKind::Interrupted
            }
            _ => {
                return None;
            }
        };
        if !more {
            dev.drained_through = started;
        }
        Some(super::host::Drain {
            pad: dev.state,
            more,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_joydev_read_cannot_date_pending_buttons_after_an_unmask() {
        use std::{
            io::Write,
            os::{fd::OwnedFd, unix::net::UnixStream},
        };
        let (rx, mut tx) = UnixStream::pair().unwrap();
        rx.set_nonblocking(true).unwrap();
        let mut dev = Device {
            layout: Layout::default(),
            path: String::new(),
            file: File::from(OwnedFd::from(rx)),
            axes: [0; 64],
            buttons: [304; 512],
            state: PadState::default(),
            greeted: true,
            drained_through: 5,
        };
        let mut events = [0; 65 * 8];
        events[63 * 8 + 4] = 1;
        events[63 * 8 + 6] = 1;
        events[64 * 8 + 6] = 1;
        tx.write_all(&events).unwrap();
        let mut seen = Vec::new();
        assert!(dev.sample(|t, p| seen.push((t, p.buttons))).unwrap().more);
        assert!(!dev.sample(|t, p| seen.push((t, p.buttons))).unwrap().more);
        assert_eq!(seen, [(5, A), (5, 0)]);
        assert!(dev.drained_through > 5);
    }
    #[test]
    fn generic_hid_buttons_digital_triggers_and_z_stick() {
        let layout = Layout {
            generic_buttons: true,
            z_stick: true,
            scanned: true,
            ..Default::default()
        };
        let mut s = PadState::default();
        for (c, b) in [
            (288, A),
            (291, Y),
            (297, MENU),
            (299, RIGHT_THUMB),
            (704, LEFT),
        ] {
            layout.apply(&mut s, 0x81, c, 1);
            assert_eq!(s.buttons, b);
            layout.apply(&mut s, 1, c, 0);
            assert_eq!(s.buttons, 0);
        }
        layout.apply(&mut s, 2, 2, 32767);
        layout.apply(&mut s, 2, 5, -32768);
        assert_eq!(
            (s.right_x, s.right_y, s.left_trigger, s.right_trigger),
            (1., 1., 0., 0.)
        );
        layout.apply(&mut s, 1, 294, 1);
        assert_eq!(s.left_trigger, 1.);
    }
    #[test]
    fn xbox_events_include_axes_hats_and_release() {
        let mut s = PadState::default();
        apply(&mut s, 0x81, 304, 1);
        apply(&mut s, 2, 17, -32767);
        assert_eq!(s.buttons, A | UP);
        apply(&mut s, 1, 304, 0);
        apply(&mut s, 2, 17, 0);
        apply(&mut s, 2, 1, -32768);
        apply(&mut s, 2, 2, 32767);
        assert_eq!((s.buttons, s.left_y, s.left_trigger), (0, 1., 1.));
    }
    #[test]
    fn a_pad_that_connects_with_a_stick_pushed_is_named() {
        let mut s = PadState::default();
        assert_eq!(far_from_rest(&s), None);
        // Noise around the centre is rest.
        apply(&mut s, 0x82, 0, 850);
        apply(&mut s, 0x82, 4, -418);
        assert_eq!(far_from_rest(&s), None);
        // What a Steam virtual pad sent with nobody touching it (2026-11-28).
        apply(&mut s, 0x82, 1, -28599);
        assert_eq!(
            far_from_rest(&s).as_deref(),
            Some("left stick at 0.03,0.87")
        );
        apply(&mut s, 0x82, 3, 30000);
        assert!(far_from_rest(&s)
            .unwrap()
            .ends_with("right stick at 0.92,0.01"));
    }
}
