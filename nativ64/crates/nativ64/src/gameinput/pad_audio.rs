//! A wired DualSense's own audio: its USB sound card has one 4-channel output, the pad's
//! speaker on channels 1 and 2 and its two haptic actuators on 3 and 4. This finds that card
//! for a wired DualSense and plays 4-channel float frames on its sink through `libpulse`
//! (PipeWire's pulse layer), on a main loop of its own run by the caller's thread.
//!
//! Ported from PengVIn (`crates/pengvin-linux/src/input/audio.rs`, GPL-3.0): the card lookup by
//! USB device, the sink search by ALSA card and 4-channel map, the stream without channel
//! remapping, and the writer.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut, NonNull};
use std::time::{Duration, Instant};

/// The ALSA card of the first wired DualSense (or Edge), from sysfs: the sound card under the
/// same USB device as the pad's HID interface.
pub fn wired_dualsense_card() -> Option<u32> {
    wired_card_in(Path::new("/sys"))
}

fn usb_device(interface: &Path) -> Option<PathBuf> {
    std::fs::canonicalize(interface)
        .ok()?
        .ancestors()
        .find(|path| path.join("idVendor").is_file() && path.join("idProduct").is_file())
        .map(Path::to_path_buf)
}

fn wired_card_in(sys: &Path) -> Option<u32> {
    let pads: Vec<PathBuf> = std::fs::read_dir(sys.join("class/hidraw"))
        .ok()?
        .flatten()
        .filter_map(|e| {
            let device = e.path().join("device");
            let uevent = std::fs::read_to_string(device.join("uevent")).ok()?;
            let (kind, bt) = super::playstation::in_uevent(&uevent)?;
            (kind == super::playstation::Sony::DualSense && !bt).then(|| usb_device(&device)).flatten()
        })
        .collect();
    std::fs::read_dir(sys.join("class/sound"))
        .ok()?
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name();
            let card = name.to_str()?.strip_prefix("card")?.parse::<u32>().ok()?;
            let usb = usb_device(&entry.path().join("device"))?;
            pads.contains(&usb).then_some(card)
        })
        .min()
}

const FLOAT32LE: c_int = 5;
const CONTEXT_READY: c_int = 4;
const STREAM_READY: c_int = 2;
const OPERATION_RUNNING: c_int = 0;
const OPERATION_DONE: c_int = 1;
const NOAUTOSPAWN: u32 = 0x1;
const NO_REMAP_CHANNELS: u32 = 0x10;
const DONT_MOVE: u32 = 0x200;
const ADJUST_LATENCY: u32 = 0x2000;
/// Front left/right, rear left/right; or aux 0 to 3.
const QUAD: [c_int; 4] = [1, 2, 5, 6];
const AUX: [c_int; 4] = [12, 13, 14, 15];

#[repr(C)]
struct SampleSpec {
    format: c_int,
    rate: u32,
    channels: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ChannelMap {
    channels: u8,
    positions: [c_int; 32],
}

impl ChannelMap {
    fn controller_layout(&self) -> bool {
        self.channels == 4 && [QUAD, AUX].iter().any(|map| map == &self.positions[..4])
    }
}

#[repr(C)]
struct Volume {
    channels: u8,
    values: [u32; 32],
}

#[repr(C)]
struct SinkInfo {
    name: *const c_char,
    index: u32,
    description: *const c_char,
    sample_spec: SampleSpec,
    channel_map: ChannelMap,
    owner_module: u32,
    volume: Volume,
    mute: c_int,
    monitor_source: u32,
    monitor_source_name: *const c_char,
    latency: u64,
    driver: *const c_char,
    flags: u32,
    proplist: *const c_void,
}

#[repr(C)]
struct BufferAttr {
    maxlength: u32,
    tlength: u32,
    prebuf: u32,
    minreq: u32,
    fragsize: u32,
}

type SinkInfoCallback = unsafe extern "C" fn(*mut c_void, *const SinkInfo, c_int, *mut c_void);
type FreeCallback = unsafe extern "C" fn(*mut c_void);

macro_rules! pulse_api {
    ($($name:ident($($arg:ty),*) $(-> $ret:ty)?;)*) => {
        /// libpulse, opened at run time.
        #[allow(non_snake_case)]
        pub struct Backend {
            library: NonNull<c_void>,
            $($name: unsafe extern "C" fn($($arg),*) $(-> $ret)?,)*
        }

        impl Backend {
            pub fn load() -> Result<Self, String> {
                // SAFETY: an installed library, its symbols kept private.
                let library = NonNull::new(unsafe {
                    libc::dlopen(c"libpulse.so.0".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL)
                })
                .ok_or("libpulse.so.0 unavailable")?;
                let symbol = |name: &CStr| {
                    // SAFETY: the handle is open; the name is NUL-terminated.
                    NonNull::new(unsafe { libc::dlsym(library.as_ptr(), name.as_ptr()) })
                        .ok_or_else(|| format!("libpulse has no {name:?}"))
                };
                Ok(Self {
                    $($name: {
                        let s = symbol(CStr::from_bytes_with_nul(concat!(stringify!($name), "\0").as_bytes()).unwrap())?;
                        // SAFETY: each symbol is declared with its libpulse C signature.
                        unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) $(-> $ret)?>(s.as_ptr()) }
                    },)*
                    library,
                })
            }
        }
    };
}

pulse_api! {
    pa_mainloop_new() -> *mut c_void;
    pa_mainloop_get_api(*mut c_void) -> *mut c_void;
    pa_mainloop_iterate(*mut c_void, c_int, *mut c_int) -> c_int;
    pa_mainloop_free(*mut c_void);
    pa_context_new(*mut c_void, *const c_char) -> *mut c_void;
    pa_context_connect(*mut c_void, *const c_char, u32, *const c_void) -> c_int;
    pa_context_get_state(*const c_void) -> c_int;
    pa_context_disconnect(*mut c_void);
    pa_context_unref(*mut c_void);
    pa_context_get_sink_info_list(*mut c_void, SinkInfoCallback, *mut c_void) -> *mut c_void;
    pa_operation_get_state(*const c_void) -> c_int;
    pa_operation_cancel(*mut c_void);
    pa_operation_unref(*mut c_void);
    pa_proplist_gets(*const c_void, *const c_char) -> *const c_char;
    pa_stream_new(*mut c_void, *const c_char, *const SampleSpec, *const ChannelMap) -> *mut c_void;
    pa_stream_connect_playback(*mut c_void, *const c_char, *const BufferAttr, u32, *const Volume, *mut c_void) -> c_int;
    pa_stream_get_state(*const c_void) -> c_int;
    pa_stream_get_device_index(*const c_void) -> u32;
    pa_stream_writable_size(*const c_void) -> usize;
    pa_stream_write(*mut c_void, *const c_void, usize, Option<FreeCallback>, i64, c_int) -> c_int;
    pa_stream_disconnect(*mut c_void) -> c_int;
    pa_stream_unref(*mut c_void);
}

impl Drop for Backend {
    fn drop(&mut self) {
        // SAFETY: the last user of the library's symbols is gone.
        unsafe { libc::dlclose(self.library.as_ptr()) };
    }
}

struct Sink {
    name: CString,
    index: u32,
    map: ChannelMap,
}

struct Discovery<'a> {
    api: &'a Backend,
    card: u32,
    sink: Option<Sink>,
    /// A sink of the card was seen, but not with four channels.
    other_layout: bool,
}

unsafe extern "C" fn sink_info(_context: *mut c_void, info: *const SinkInfo, end: c_int, data: *mut c_void) {
    if end != 0 || info.is_null() {
        return;
    }
    // SAFETY: libpulse lends the sink info for this call; `discover` owns data until it is done.
    let (info, discovery) = unsafe { (&*info, &mut *data.cast::<Discovery<'_>>()) };
    if info.name.is_null() || info.proplist.is_null() {
        return;
    }
    let card = [c"alsa.card", c"api.alsa.pcm.card"].into_iter().find_map(|key| {
        // SAFETY: the sink's property list and its strings live for this callback.
        let value = unsafe { (discovery.api.pa_proplist_gets)(info.proplist, key.as_ptr()) };
        if value.is_null() {
            return None;
        }
        // SAFETY: non-null, NUL-terminated, owned by the proplist for this callback.
        unsafe { CStr::from_ptr(value) }.to_str().ok()?.parse::<u32>().ok()
    });
    if card != Some(discovery.card) {
        return;
    }
    if !info.channel_map.controller_layout() || info.sample_spec.channels != 4 {
        discovery.other_layout = true;
        return;
    }
    if discovery.sink.is_none() {
        // SAFETY: a non-null C string owned by libpulse for this call.
        let name = unsafe { CStr::from_ptr(info.name) }.to_owned();
        discovery.sink = Some(Sink { name, index: info.index, map: info.channel_map });
    }
}

/// A 4-channel stream on the pad's sink.
pub struct Player<'a> {
    api: &'a Backend,
    mainloop: *mut c_void,
    context: *mut c_void,
    stream: *mut c_void,
    sink_index: u32,
}

impl<'a> Player<'a> {
    /// The stream on `card`'s 4-channel sink. `Err` names why there is none (no sound server,
    /// no sink of that card, or the card's sink not in a 4-channel profile).
    pub fn open(api: &'a Backend, card: u32, rate: u32, name: &CStr) -> Result<Self, String> {
        let mut player = Self { api, mainloop: null_mut(), context: null_mut(), stream: null_mut(), sink_index: 0 };
        // SAFETY: libpulse owns these handles; Drop frees each one allocated, also on error.
        unsafe {
            player.mainloop = (api.pa_mainloop_new)();
            if player.mainloop.is_null() {
                return Err("no pulse main loop".into());
            }
            player.context = (api.pa_context_new)((api.pa_mainloop_get_api)(player.mainloop), c"nativ64".as_ptr());
            if player.context.is_null() || (api.pa_context_connect)(player.context, null(), NOAUTOSPAWN, null()) < 0 {
                return Err("cannot connect to the sound server".into());
            }
            player.await_state(CONTEXT_READY, || (api.pa_context_get_state)(player.context))?;
            let sink = player.discover(card)?;
            let spec = SampleSpec { format: FLOAT32LE, channels: 4, rate };
            player.stream = (api.pa_stream_new)(player.context, name.as_ptr(), &spec, &sink.map);
            // 4 frames of 256, one period asked at a time.
            let frame = 4 * size_of::<f32>() as u32;
            let attributes = BufferAttr {
                maxlength: u32::MAX,
                tlength: 1024 * frame,
                prebuf: 256 * frame,
                minreq: 256 * frame,
                fragsize: u32::MAX,
            };
            if player.stream.is_null()
                || (api.pa_stream_connect_playback)(
                    player.stream,
                    sink.name.as_ptr(),
                    &attributes,
                    NO_REMAP_CHANNELS | DONT_MOVE | ADJUST_LATENCY,
                    null(),
                    null_mut(),
                ) < 0
            {
                return Err("the sound server refused the pad stream".into());
            }
            player.sink_index = sink.index;
            player.await_state(STREAM_READY, || (api.pa_stream_get_state)(player.stream))?;
        }
        player.check_target()?;
        Ok(player)
    }

    fn iterate(&self) -> Result<c_int, String> {
        // SAFETY: the main loop is used only by the thread that owns the player.
        let n = unsafe { (self.api.pa_mainloop_iterate)(self.mainloop, 0, null_mut()) };
        if n < 0 {
            return Err("the pad audio main loop stopped".into());
        }
        Ok(n)
    }

    fn await_state(&self, ready: c_int, state: impl Fn() -> c_int) -> Result<(), String> {
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            match state() {
                value if value == ready => return Ok(()),
                value if value > ready => return Err("the sound server dropped the pad audio".into()),
                _ if Instant::now() >= deadline => return Err("the sound server did not answer".into()),
                _ => {}
            }
            self.iterate()?;
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    fn discover(&self, card: u32) -> Result<Sink, String> {
        let api = self.api;
        let mut data = Discovery { api, card, sink: None, other_layout: false };
        // SAFETY: data lives until the operation completes or is cancelled; the callbacks run
        // inside iterate, on this thread.
        let op = unsafe { (api.pa_context_get_sink_info_list)(self.context, sink_info, (&raw mut data).cast()) };
        if op.is_null() {
            return Err("cannot list the sound server's sinks".into());
        }
        // SAFETY: our operation, unreferenced only below.
        let result = self.await_state(OPERATION_DONE, || unsafe { (api.pa_operation_get_state)(op) });
        // SAFETY: still our operation; cancelling stops any callback still due.
        unsafe {
            if (api.pa_operation_get_state)(op) == OPERATION_RUNNING {
                (api.pa_operation_cancel)(op);
            }
            (api.pa_operation_unref)(op);
        }
        result?;
        match data.sink {
            Some(sink) => Ok(sink),
            None if data.other_layout => Err(format!(
                "the DualSense's sound card {card} is not in a 4-channel profile (choose Analog Surround 4.0 for it)"
            )),
            None => Err(format!("no sink of the DualSense's sound card {card}")),
        }
    }

    fn check_target(&self) -> Result<(), String> {
        // SAFETY: live handles.
        let ready = unsafe {
            (self.api.pa_context_get_state)(self.context) == CONTEXT_READY
                && (self.api.pa_stream_get_state)(self.stream) == STREAM_READY
                && (self.api.pa_stream_get_device_index)(self.stream) == self.sink_index
        };
        if ready {
            Ok(())
        } else {
            Err("the pad's sink went away or changed".into())
        }
    }

    /// Writes as much as the server takes now, `fill` making each piece. The frames written.
    pub fn play(&mut self, buffer: &mut [[f32; 4]], mut fill: impl FnMut(&mut [[f32; 4]])) -> Result<usize, String> {
        while self.iterate()? != 0 {}
        self.check_target()?;
        let mut written = 0usize;
        for _ in 0..64 {
            // SAFETY: the stream is ready. With no free callback, libpulse copies the samples.
            unsafe {
                let bytes = (self.api.pa_stream_writable_size)(self.stream);
                if bytes == usize::MAX {
                    return Err("the pad stream cannot be written".into());
                }
                let frames = (bytes / size_of::<[f32; 4]>()).min(buffer.len());
                if frames == 0 {
                    break;
                }
                let data = &mut buffer[..frames];
                fill(data);
                if (self.api.pa_stream_write)(self.stream, data.as_ptr().cast(), size_of_val(data), None, 0, 0) < 0 {
                    return Err("the pad stream refused a write".into());
                }
                written += frames;
            }
        }
        Ok(written)
    }
}

impl Drop for Player<'_> {
    fn drop(&mut self) {
        // SAFETY: handles allocated in order, owned by nobody else.
        unsafe {
            if !self.stream.is_null() {
                (self.api.pa_stream_disconnect)(self.stream);
                (self.api.pa_stream_unref)(self.stream);
            }
            if !self.context.is_null() {
                (self.api.pa_context_disconnect)(self.context);
                (self.api.pa_context_unref)(self.context);
            }
            if !self.mainloop.is_null() {
                (self.api.pa_mainloop_free)(self.mainloop);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_card_is_the_one_under_the_pads_usb_device() {
        let root = std::env::temp_dir().join(format!("nativ64-padcard-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let usb = root.join("devices/usb1/1-2");
        let mk = |p: &Path| std::fs::create_dir_all(p).unwrap();
        // the pad's USB device: its HID interface with a hidraw node, and its sound card
        let hid = usb.join("1-2:1.3/0003:054C:0CE6.0007");
        mk(&hid);
        for f in ["idVendor", "idProduct"] {
            std::fs::write(usb.join(f), "x").unwrap();
        }
        std::fs::write(hid.join("uevent"), "HID_ID=0003:0000054C:00000CE6\n").unwrap();
        let sound = usb.join("1-2:1.0/sound/card3");
        mk(&sound);
        // another USB device's card
        let other = root.join("devices/usb1/1-3");
        mk(&other.join("1-3:1.0/sound/card1"));
        for f in ["idVendor", "idProduct"] {
            std::fs::write(other.join(f), "x").unwrap();
        }
        let class = root.join("sys");
        mk(&class.join("class/hidraw/hidraw4"));
        mk(&class.join("class/sound"));
        std::os::unix::fs::symlink(&hid, class.join("class/hidraw/hidraw4/device")).unwrap();
        std::os::unix::fs::symlink(&sound, class.join("class/sound/card3")).unwrap();
        std::os::unix::fs::symlink(other.join("1-3:1.0/sound/card1"), class.join("class/sound/card1")).unwrap();
        // the card's `device` link is its USB interface
        std::os::unix::fs::symlink(usb.join("1-2:1.0"), sound.join("device")).unwrap();
        std::os::unix::fs::symlink(other.join("1-3:1.0"), other.join("1-3:1.0/sound/card1/device")).unwrap();
        assert_eq!(wired_card_in(&class), Some(3));
        // over Bluetooth there is no card
        std::fs::write(hid.join("uevent"), "HID_ID=0005:0000054C:00000CE6\n").unwrap();
        assert_eq!(wired_card_in(&class), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn only_four_channel_maps_are_the_pads() {
        let mut map = ChannelMap { channels: 4, positions: [0; 32] };
        map.positions[..4].copy_from_slice(&QUAD);
        assert!(map.controller_layout());
        map.positions[..4].copy_from_slice(&AUX);
        assert!(map.controller_layout());
        map.channels = 2;
        assert!(!map.controller_layout());
    }
}
