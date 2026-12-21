//! Runtime bindings for the SDL3 gamepad and SDL2 GameController ABIs. The two
//! libraries share axis/button numbering, but not boolean or init return types.
use super::{
    PadState, A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_THUMB, MENU, RIGHT, RIGHT_SHOULDER,
    RIGHT_THUMB, UP, VIEW, X, Y,
};
use std::ffi::{c_char, c_void, CStr, CString};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

type Ptr = *mut c_void;
#[repr(C)]
struct Guid {
    data: [u8; 16],
}
struct Library(Ptr);
impl Library {
    fn open(name: &CStr) -> Option<Self> {
        let p = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        (!p.is_null()).then(|| Self(p))
    }
    /// T must be the exact C function pointer type for the named export.
    unsafe fn symbol<T: Copy>(&self, name: &CStr) -> Option<T> {
        let p = libc::dlsym(self.0, name.as_ptr());
        (!p.is_null()).then(|| std::mem::transmute_copy(&p))
    }
}
impl Drop for Library {
    fn drop(&mut self) {
        unsafe {
            libc::dlclose(self.0);
        }
    }
}

pub(super) struct Info {
    pub key: u32, // device index on SDL2, instance ID on SDL3
    pub parent: Option<PathBuf>,
    pub instance: u32, // stable until disconnection on both
    pub name: String,
    pub guid: String,
    pub vendor: u16,
    pub product: u16,
    pub mapped: bool,
}
// SDL2's event union occupies 56 bytes on Linux x86-64, SDL3's 128.
#[repr(C, align(8))]
#[derive(Default)]
struct RawEvent([u64; 16]);
#[derive(Clone, Copy)]
pub(super) enum Change {
    Motion, // counts toward the drain cap; axes are read from the level snapshot
    Button(u32, bool),
    Added,
    Removed,
}
pub(super) struct Event {
    pub which: u32,
    pub time: u64,
    pub change: Change,
}
// Calibrate once. Re-estimating the SDL2 epoch for every event introduces
// up to 1 ms of jitter and can put an up before a down stamped in the same ms.
struct EventClock {
    mono: u64,
    initial: u64,
    extended: u64,
}
impl EventClock {
    fn new(ticks: u64, mono: u64) -> Self {
        Self {
            mono,
            initial: ticks,
            extended: ticks,
        }
    }
    fn timestamp(&mut self, v3: bool, event: u64, ticks: u64) -> u64 {
        if v3 {
            (self.mono + event / 1000).saturating_sub(self.initial / 1000)
        } else {
            self.extended += u64::from((ticks as u32).wrapping_sub(self.extended as u32));
            let age = u64::from((ticks as u32).wrapping_sub(event as u32));
            (self.mono + (self.extended - self.initial) * 1000).saturating_sub(age * 1000)
        }
    }
}
impl RawEvent {
    fn decode(&self, v3: bool, ticks: u64, clock: &mut EventClock) -> Option<Event> {
        // Both ABIs have the same controller type ordinals and payload after
        // `which`; SDL3 widened the common timestamp from milliseconds to ns.
        let bytes: &[u8; 128] = unsafe { &*std::ptr::from_ref(self).cast() };
        let word = |i| u32::from_ne_bytes(bytes[i..i + 4].try_into().unwrap());
        let which = if v3 { 16 } else { 8 };
        let change = match word(0) {
            0x650 => Change::Motion,
            kind @ (0x651 | 0x652) => Change::Button(
                BUTTONS.get(bytes[which + 4] as usize).copied().unwrap_or(0),
                kind == 0x651,
            ),
            0x653 => Change::Added,
            0x654 => Change::Removed,
            _ => return None,
        };
        Some(Event {
            which: word(which),
            time: clock.timestamp(v3, if v3 { self.0[1] } else { u64::from(word(4)) }, ticks),
            change,
        })
    }
}
pub(super) trait Api {
    fn backend(&self) -> &'static str;
    fn devices(&self) -> Vec<Info>;
    fn open(&mut self, key: u32) -> bool;
    fn path(&self) -> Option<PathBuf> {
        None
    }
    fn state(&self) -> PadState;
    fn poll(&mut self) -> Option<Event>;
    fn close(&mut self);
    fn wait(&self) {}
    fn rumble(&self, low: u16, high: u16) -> bool;
}

const GAMEPAD: u32 = 0x2000;
const VIDEO: u32 = 0x20;
// SDL_GETEVENT, and the joystick and gamepad event types (the same block in SDL2 and SDL3).
const GET_EVENT: i32 = 2;
const PAD_EVENTS: (u32, u32) = (0x600, 0x6ff);
const BUTTONS: [u32; 15] = [
    A,
    B,
    X,
    Y,
    VIEW,
    0,
    MENU,
    LEFT_THUMB,
    RIGHT_THUMB,
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    UP,
    DOWN,
    LEFT,
    RIGHT,
];
fn state(mut axis: impl FnMut(i32) -> i16, mut down: impl FnMut(i32) -> bool) -> PadState {
    let mut norm = |i| (f32::from(axis(i)) / 32767.).max(-1.);
    PadState {
        buttons: BUTTONS
            .iter()
            .enumerate()
            .filter(|(i, _)| down(*i as i32))
            .fold(0, |v, (_, b)| v | b),
        left_x: norm(0),
        left_y: -norm(1),
        right_x: norm(2),
        right_y: -norm(3),
        left_trigger: norm(4).max(0.),
        right_trigger: norm(5).max(0.),
    }
}
fn local_db() -> Option<PathBuf> {
    let config = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .or_else(|| Some(PathBuf::from(std::env::var_os("HOME")?).join(".config")))?;
    Some(config.join("nativ64-launcher/gamecontrollerdb.txt"))
}

// Instantiate a typed table for each ABI. Resolve *all* symbols before init;
// a missing/old library can then be dropped without leaving any subsystem up.
macro_rules! table {
    ($($field:ident : $ty:ty = $name:expr),+ $(,)?) => {
        struct Fns { $($field: $ty,)+ _lib: Library }
        impl Fns {
            unsafe fn load(lib: Library) -> Option<Self> {
                Some(Self { $($field: lib.symbol($name)?,)+ _lib: lib })
            }
        }
    }
}
fn hints(steam: bool, ps5: bool, mut set: impl FnMut(&CStr, &CStr, i32)) {
    set(c"SDL_NO_SIGNAL_HANDLERS", c"1", 2);
    if steam {
        set(c"SDL_JOYSTICK_HIDAPI_STEAM", c"1", 0);
    }
    for hint in [
        c"SDL_JOYSTICK_HIDAPI",
        c"SDL_JOYSTICK_LINUX_DEADZONES", // SDL3: use the kernel calibration
        c"SDL_LINUX_JOYSTICK_DEADZONES", // SDL2
        c"SDL_JOYSTICK_HIDAPI_8BITDO",
        c"SDL_JOYSTICK_HIDAPI_XBOX",
        c"SDL_JOYSTICK_HIDAPI_SWITCH",
        c"SDL_JOYSTICK_HIDAPI_PS4",
        c"SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS",
    ] {
        set(hint, c"1", 0); // default priority: allow env overrides
    }
    // hid-playstation reads DualSense; playstation.rs owns trigger/light bar reports.
    set(c"SDL_JOYSTICK_HIDAPI_PS5", if ps5 { c"1" } else { c"0" }, 0);
}
fn local_mappings(
    local: Option<PathBuf>,
    user_file: Option<&Path>,
    config: Option<&str>,
    mut add_file: impl FnMut(&Path),
    mut add: impl FnMut(&CStr),
) {
    if let Some(path) = local.filter(|p| p.is_file()) {
        add_file(&path);
        // SDL reads both config hints at init. User mappings take priority over ours.
        if let Some(p) = user_file {
            add_file(p);
        }
        if let Some(config) = config {
            for line in config.lines() {
                if let Ok(c) = CString::new(line) {
                    add(&c);
                }
            }
        }
    }
}
macro_rules! backend {
    ($label:literal, $id:ty, $path:expr, $device_path:expr, $v3:expr) => {
        struct Backend {
            f: Fns,
            pad: Ptr,
            clock: EventClock,
        }
        impl Drop for Backend {
            fn drop(&mut self) {
                unsafe {
                    if !self.pad.is_null() {
                        (self.f.close)(self.pad);
                    }
                    (self.f.quit_sub)(GAMEPAD);
                    // Another user of the same SDL (vkx's window) keeps the rest up.
                    if (self.f.was_init)(0) == 0 {
                        (self.f.quit)();
                    }
                }
            }
        }
        pub(super) fn load(soname: &CStr) -> Option<Box<dyn Api>> {
            unsafe {
                let f = Fns::load(Library::open(soname)?)?;
                hints(
                    std::env::var("NATIV64_PAD_STEAM_HIDAPI").as_deref() == Ok("1"),
                    std::env::var("NATIV64_PAD_PS5_HIDAPI").as_deref() == Ok("1"),
                    |name, value, priority| {
                        (f.hint)(name.as_ptr(), value.as_ptr(), priority);
                    },
                );
                // Headless Linux SDL 3.4 records the initializing thread as its
                // event thread. No video/windows: init, pump, output and quit
                // all stay on this owner, never on a guest caller.
                if !init_ok((f.init)(GAMEPAD)) {
                    if (f.was_init)(0) == 0 {
                        (f.quit)();
                    }
                    return None;
                }
                local_mappings(
                    local_db(),
                    std::env::var_os("SDL_GAMECONTROLLERCONFIG_FILE")
                        .as_deref()
                        .map(Path::new),
                    std::env::var("SDL_GAMECONTROLLERCONFIG").ok().as_deref(),
                    |p| f.add_file(p),
                    |c| {
                        (f.add)(c.as_ptr());
                    },
                );
                f.enable_events();
                let clock = EventClock::new((f.ticks)() as u64, super::super::now_micros());
                Some(Box::new(Backend {
                    clock,
                    f,
                    pad: std::ptr::null_mut(),
                }))
            }
        }
        impl Api for Backend {
            fn backend(&self) -> &'static str {
                $label
            }
            fn devices(&self) -> Vec<Info> {
                unsafe {
                    (self.f.update)();
                    let device_path: Option<unsafe extern "C" fn($id) -> *const c_char> =
                        self.f._lib.symbol($device_path);
                    self.f
                        .ids()
                        .into_iter()
                        .map(|(key, instance)| {
                            let name = (self.f.name)(key);
                            Info {
                                key: key as u32,
                                parent: device_path.and_then(|get| {
                                    let p = get(key);
                                    if p.is_null() {
                                        return None;
                                    }
                                    let path =
                                        std::ffi::OsStr::from_bytes(CStr::from_ptr(p).to_bytes());
                                    super::super::playstation::sys_device(
                                        &std::fs::metadata(path).ok()?,
                                    )
                                }),
                                instance,
                                name: if name.is_null() {
                                    "unknown".into()
                                } else {
                                    CStr::from_ptr(name).to_string_lossy().into_owned()
                                },
                                guid: (self.f.guid)(key)
                                    .data
                                    .iter()
                                    .map(|b| format!("{b:02x}"))
                                    .collect(),
                                vendor: (self.f.vendor)(key),
                                product: (self.f.product)(key),
                                mapped: (self.f.mapped)(key) as i32 != 0,
                            }
                        })
                        .collect()
                }
            }
            fn open(&mut self, key: u32) -> bool {
                debug_assert!(self.pad.is_null());
                self.pad = unsafe { (self.f.open)(key as $id) };
                !self.pad.is_null()
            }
            fn path(&self) -> Option<PathBuf> {
                // Optional on older SDL2. No path means no independent hidraw output.
                unsafe {
                    let path: unsafe extern "C" fn(Ptr) -> *const c_char =
                        self.f._lib.symbol($path)?;
                    let ptr = path(self.pad);
                    (!ptr.is_null()).then(|| {
                        PathBuf::from(std::ffi::OsStr::from_bytes(CStr::from_ptr(ptr).to_bytes()))
                    })
                }
            }
            fn state(&self) -> PadState {
                unsafe {
                    state(
                        |i| (self.f.axis)(self.pad, i),
                        |i| (self.f.button)(self.pad, i) as i32 != 0,
                    )
                }
            }
            fn close(&mut self) {
                unsafe { (self.f.close)(self.pad) };
                self.pad = std::ptr::null_mut();
            }
            fn poll(&mut self) -> Option<Event> {
                let mut raw = RawEvent::default();
                unsafe {
                    // SDL's event queue is one per process. With a window up
                    // (vkx's, on the same SDL), take only the joystick and
                    // gamepad events and leave its keys and focus to it; its
                    // thread pumps the window, this one only updates the pads.
                    let shared = (self.f.was_init)(VIDEO) != 0;
                    let mut updated = false;
                    loop {
                        let got = if shared {
                            let mut got =
                                (self.f.peep)(&mut raw, 1, GET_EVENT, PAD_EVENTS.0, PAD_EVENTS.1)
                                    == 1;
                            if !got && !updated {
                                (self.f.update)();
                                updated = true;
                                got = (self.f.peep)(
                                    &mut raw,
                                    1,
                                    GET_EVENT,
                                    PAD_EVENTS.0,
                                    PAD_EVENTS.1,
                                ) == 1;
                            }
                            got
                        } else {
                            (self.f.poll)(&mut raw) as i32 != 0
                        };
                        if !got {
                            return None;
                        }
                        if let Some(event) =
                            raw.decode($v3, (self.f.ticks)() as u64, &mut self.clock)
                        {
                            return Some(event);
                        }
                    }
                }
            }
            fn wait(&self) {
                unsafe {
                    if (self.f.was_init)(VIDEO) != 0 {
                        // A shared SDL: waiting would pump the window here and
                        // wake on its events; poll the pads at 500 Hz instead.
                        std::thread::sleep(std::time::Duration::from_millis(2));
                        return;
                    }
                    // A null output waits without removing the event. Bound the
                    // wait for non-SDL output and stop requests; no cross-thread SDL.
                    (self.f.wait)(std::ptr::null_mut(), 8);
                }
            }
            fn rumble(&self, low: u16, high: u16) -> bool {
                !self.pad.is_null()
                    && init_ok(unsafe { (self.f.rumble)(self.pad, low, high, 65535) })
            }
        }
    };
}
mod v3 {
    use super::*;
    table! {
        init: unsafe extern "C" fn(u32) -> bool = c"SDL_InitSubSystem",
        quit: unsafe extern "C" fn() = c"SDL_Quit",
        quit_sub: unsafe extern "C" fn(u32) = c"SDL_QuitSubSystem",
        was_init: unsafe extern "C" fn(u32) -> u32 = c"SDL_WasInit",
        peep: unsafe extern "C" fn(*mut RawEvent, i32, i32, u32, u32) -> i32 = c"SDL_PeepEvents",
        hint: unsafe extern "C" fn(*const c_char, *const c_char, i32) -> bool = c"SDL_SetHintWithPriority",
        name: unsafe extern "C" fn(u32) -> *const c_char = c"SDL_GetJoystickNameForID",
        guid: unsafe extern "C" fn(u32) -> Guid = c"SDL_GetJoystickGUIDForID",
        vendor: unsafe extern "C" fn(u32) -> u16 = c"SDL_GetJoystickVendorForID",
        product: unsafe extern "C" fn(u32) -> u16 = c"SDL_GetJoystickProductForID",
        mapped: unsafe extern "C" fn(u32) -> bool = c"SDL_IsGamepad",
        open: unsafe extern "C" fn(u32) -> Ptr = c"SDL_OpenGamepad",
        poll: unsafe extern "C" fn(*mut RawEvent) -> bool = c"SDL_PollEvent",
        wait: unsafe extern "C" fn(*mut RawEvent,i32) -> bool = c"SDL_WaitEventTimeout",
        ticks: unsafe extern "C" fn() -> u64 = c"SDL_GetTicksNS",
        update: unsafe extern "C" fn() = c"SDL_UpdateGamepads",
        axis: unsafe extern "C" fn(Ptr, i32) -> i16 = c"SDL_GetGamepadAxis",
        button: unsafe extern "C" fn(Ptr, i32) -> bool = c"SDL_GetGamepadButton",
        rumble: unsafe extern "C" fn(Ptr, u16, u16, u32) -> bool = c"SDL_RumbleGamepad",
        close: unsafe extern "C" fn(Ptr) = c"SDL_CloseGamepad",
        list: unsafe extern "C" fn(*mut i32) -> *mut u32 = c"SDL_GetJoysticks",
        free: unsafe extern "C" fn(Ptr) = c"SDL_free",
        add: unsafe extern "C" fn(*const c_char) -> i32 = c"SDL_AddGamepadMapping",
        file: unsafe extern "C" fn(*const c_char) -> i32 = c"SDL_AddGamepadMappingsFromFile",
        jevents: unsafe extern "C" fn(bool) = c"SDL_SetJoystickEventsEnabled",
        events: unsafe extern "C" fn(bool) = c"SDL_SetGamepadEventsEnabled",
    }
    backend!(
        "SDL3",
        u32,
        c"SDL_GetGamepadPath",
        c"SDL_GetJoystickPathForID",
        true
    );
    fn init_ok(b: bool) -> bool {
        b
    }
    impl Fns {
        unsafe fn ids(&self) -> Vec<(u32, u32)> {
            let mut n = 0;
            let ids = (self.list)(&mut n);
            if ids.is_null() {
                return vec![];
            }
            let v = std::slice::from_raw_parts(ids, n.max(0) as usize)
                .iter()
                .map(|&id| (id, id))
                .collect();
            (self.free)(ids.cast());
            v
        }
        unsafe fn add_file(&self, path: &Path) {
            if let Ok(p) = CString::new(path.as_os_str().as_bytes()) {
                (self.file)(p.as_ptr());
            }
        }
        unsafe fn enable_events(&self) {
            (self.jevents)(true);
            (self.events)(true);
        }
    }
}
mod v2 {
    use super::*;
    table! {
        init: unsafe extern "C" fn(u32) -> i32 = c"SDL_InitSubSystem",
        quit: unsafe extern "C" fn() = c"SDL_Quit",
        quit_sub: unsafe extern "C" fn(u32) = c"SDL_QuitSubSystem",
        was_init: unsafe extern "C" fn(u32) -> u32 = c"SDL_WasInit",
        peep: unsafe extern "C" fn(*mut RawEvent, i32, i32, u32, u32) -> i32 = c"SDL_PeepEvents",
        hint: unsafe extern "C" fn(*const c_char, *const c_char, i32) -> i32 = c"SDL_SetHintWithPriority",
        name: unsafe extern "C" fn(i32) -> *const c_char = c"SDL_JoystickNameForIndex",
        guid: unsafe extern "C" fn(i32) -> Guid = c"SDL_JoystickGetDeviceGUID",
        vendor: unsafe extern "C" fn(i32) -> u16 = c"SDL_JoystickGetDeviceVendor",
        product: unsafe extern "C" fn(i32) -> u16 = c"SDL_JoystickGetDeviceProduct",
        mapped: unsafe extern "C" fn(i32) -> i32 = c"SDL_IsGameController",
        open: unsafe extern "C" fn(i32) -> Ptr = c"SDL_GameControllerOpen",
        poll: unsafe extern "C" fn(*mut RawEvent) -> i32 = c"SDL_PollEvent",
        wait: unsafe extern "C" fn(*mut RawEvent,i32) -> i32 = c"SDL_WaitEventTimeout",
        ticks: unsafe extern "C" fn() -> u32 = c"SDL_GetTicks",
        update: unsafe extern "C" fn() = c"SDL_GameControllerUpdate",
        axis: unsafe extern "C" fn(Ptr, i32) -> i16 = c"SDL_GameControllerGetAxis",
        button: unsafe extern "C" fn(Ptr, i32) -> u8 = c"SDL_GameControllerGetButton",
        rumble: unsafe extern "C" fn(Ptr, u16, u16, u32) -> i32 = c"SDL_GameControllerRumble",
        close: unsafe extern "C" fn(Ptr) = c"SDL_GameControllerClose",
        count: unsafe extern "C" fn() -> i32 = c"SDL_NumJoysticks",
        instance: unsafe extern "C" fn(i32) -> i32 = c"SDL_JoystickGetDeviceInstanceID",
        add: unsafe extern "C" fn(*const c_char) -> i32 = c"SDL_GameControllerAddMapping",
        rw: unsafe extern "C" fn(*const c_char, *const c_char) -> Ptr = c"SDL_RWFromFile",
        file: unsafe extern "C" fn(Ptr, i32) -> i32 = c"SDL_GameControllerAddMappingsFromRW",
        jevents: unsafe extern "C" fn(i32) -> i32 = c"SDL_JoystickEventState",
        events: unsafe extern "C" fn(i32) -> i32 = c"SDL_GameControllerEventState",
    }
    backend!(
        "SDL2",
        i32,
        c"SDL_GameControllerPath",
        c"SDL_JoystickPathForIndex",
        false
    );
    fn init_ok(rc: i32) -> bool {
        rc == 0
    }
    impl Fns {
        unsafe fn ids(&self) -> Vec<(i32, u32)> {
            (0..(self.count)())
                .map(|i| (i, (self.instance)(i) as u32))
                .collect()
        }
        unsafe fn add_file(&self, path: &Path) {
            if let Ok(p) = CString::new(path.as_os_str().as_bytes()) {
                let rw = (self.rw)(p.as_ptr(), c"rb".as_ptr());
                if !rw.is_null() {
                    (self.file)(rw, 1);
                }
            }
        }
        unsafe fn enable_events(&self) {
            (self.jevents)(1);
            (self.events)(1);
        }
    }
}
pub(super) fn load() -> Option<Box<dyn Api>> {
    load_from(c"libSDL3.so.0", c"libSDL2-2.0.so.0")
}
fn load_from(v3: &CStr, v2: &CStr) -> Option<Box<dyn Api>> {
    v3::load(v3).or_else(|| v2::load(v2))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn decode_controller_events_from_both_abis_including_sdl2_tick_wrap() {
        for (v3, which, ticks) in [(true, 16, 6_000_000u64), (false, 8, 2)] {
            let mut raw = RawEvent::default();
            // Construct a wire event as SDL would, independent of the decoder.
            let b: &mut [u8; 128] = unsafe { &mut *std::ptr::from_mut(&mut raw).cast() };
            b[..4].copy_from_slice(&0x651u32.to_ne_bytes());
            if v3 {
                b[8..16].copy_from_slice(&2_000_000u64.to_ne_bytes());
            } else {
                b[4..8].copy_from_slice(&(u32::MAX - 1).to_ne_bytes());
            }
            b[which..which + 4].copy_from_slice(&77u32.to_ne_bytes());
            b[which + 4] = 1;
            let mut clock = EventClock::new(ticks, 10_000);
            let e = raw.decode(v3, ticks, &mut clock).unwrap();
            assert_eq!(raw.decode(v3, ticks + 1, &mut clock).unwrap().time, e.time);
            assert_eq!((e.which, e.time), (77, 6000));
            assert!(matches!(e.change, Change::Button(super::super::B, true)));
        }
    }
    #[test]
    fn missing_library_is_absent() {
        let absent = c"libnativ64-absent-test.so.0";
        assert!(load_from(absent, absent).is_none());
    }
    #[test]
    fn hidapi_defaults_preserve_the_dualsense_writer() {
        let mut settings = std::collections::HashMap::new();
        hints(false, false, |key, value, priority| {
            settings.insert(key.to_owned(), (value.to_owned(), priority));
        });
        assert!(!settings.contains_key(c"SDL_JOYSTICK_HIDAPI_STEAM"));
        assert_eq!(settings[c"SDL_NO_SIGNAL_HANDLERS"], (c"1".to_owned(), 2));
        assert_eq!(settings[c"SDL_JOYSTICK_HIDAPI_PS5"], (c"0".to_owned(), 0));
        hints(true, true, |key, value, priority| {
            settings.insert(key.to_owned(), (value.to_owned(), priority));
        });
        for hint in [
            c"SDL_JOYSTICK_HIDAPI_STEAM",
            c"SDL_JOYSTICK_HIDAPI_PS5",
            c"SDL_JOYSTICK_LINUX_DEADZONES",
            c"SDL_LINUX_JOYSTICK_DEADZONES",
        ] {
            assert_eq!(settings[hint], (c"1".to_owned(), 0));
        }
    }
    #[test]
    fn local_mappings_do_not_displace_user_mappings() {
        let local = std::env::current_exe().unwrap(); // any existing file; callbacks don't open it
        let calls = std::cell::RefCell::new(Vec::new());
        local_mappings(
            Some(local.clone()),
            Some(Path::new("user.db")),
            Some("one\ntwo"),
            |p| calls.borrow_mut().push(p.to_path_buf()),
            |c| calls.borrow_mut().push(PathBuf::from(c.to_str().unwrap())),
        );
        assert_eq!(
            calls.into_inner(),
            [local, "user.db".into(), "one".into(), "two".into()]
        );
    }
    #[test]
    fn xbox_layout_and_trigger_range() {
        let p = state(
            |i| [32767, -32768, -32768, 32767, 0, 32767][i as usize],
            |i| matches!(i, 0 | 6 | 11),
        );
        assert_eq!(
            (
                p.buttons,
                p.left_x,
                p.left_y,
                p.right_x,
                p.right_y,
                p.left_trigger,
                p.right_trigger
            ),
            (A | MENU | UP, 1., 1., -1., -1., 0., 1.)
        );
    }
    #[test]
    #[ignore = "initializes installed SDL3 with its dummy video driver"]
    fn a_shared_sdl_leaves_the_window_its_events() {
        let Some(lib) = Library::open(c"libSDL3.so.0") else {
            return;
        };
        unsafe {
            let hint: unsafe extern "C" fn(*const c_char, *const c_char) -> bool =
                lib.symbol(c"SDL_SetHint").unwrap();
            let init: unsafe extern "C" fn(u32) -> bool = lib.symbol(c"SDL_InitSubSystem").unwrap();
            let quit_sub: unsafe extern "C" fn(u32) = lib.symbol(c"SDL_QuitSubSystem").unwrap();
            let push: unsafe extern "C" fn(*mut RawEvent) -> bool =
                lib.symbol(c"SDL_PushEvent").unwrap();
            let peep: unsafe extern "C" fn(*mut RawEvent, i32, i32, u32, u32) -> i32 =
                lib.symbol(c"SDL_PeepEvents").unwrap();
            let mut api = v3::load(c"libSDL3.so.0").expect("installed SDL3 should initialize");
            hint(c"SDL_VIDEO_DRIVER".as_ptr(), c"dummy".as_ptr());
            assert!(init(VIDEO), "the dummy video driver");
            // A key for the window, then a pad button (B down on instance 77).
            let mut key = RawEvent::default();
            key.0[0] = 0x300;
            assert!(push(&mut key));
            let mut pad = RawEvent::default();
            pad.0[0] = 0x651;
            let b: &mut [u8; 128] = &mut *std::ptr::from_mut(&mut pad).cast();
            b[16..20].copy_from_slice(&77u32.to_ne_bytes());
            b[20] = 1;
            assert!(push(&mut pad));
            let mut seen = false;
            while let Some(e) = api.poll() {
                seen |= e.which == 77 && matches!(e.change, Change::Button(super::super::B, true));
            }
            assert!(seen, "the pad reads its button");
            let mut out = RawEvent::default();
            assert_eq!(
                peep(&mut out, 1, GET_EVENT, 0x300, 0x300),
                1,
                "the key is left for the window"
            );
            // The pad's end keeps the window's SDL up.
            drop(api);
            let was_init: unsafe extern "C" fn(u32) -> u32 = lib.symbol(c"SDL_WasInit").unwrap();
            assert_ne!(was_init(VIDEO), 0);
            quit_sub(VIDEO);
        }
    }
    #[test]
    #[ignore = "initializes installed SDL and enumerates without opening a gamepad"]
    fn enumerate_installed() {
        for (name, f) in [
            (
                c"libSDL3.so.0",
                v3::load as fn(&CStr) -> Option<Box<dyn Api>>,
            ),
            (c"libSDL2-2.0.so.0", v2::load),
        ] {
            if Library::open(name).is_some() {
                let api = f(name).expect("installed SDL should initialize");
                eprintln!("{}: {} joystick(s)", api.backend(), api.devices().len());
            }
        }
    }
}
