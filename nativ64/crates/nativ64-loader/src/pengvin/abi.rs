//! The C layout of the "PengVIn" native mod interface, version 1.4 (`pengvin_mod.h` of Villain Wear's
//! Linux source, GPL-3.0-or-later): the host table a mod's `pengvin_mod_entry` gets and the
//! callbacks it fills. Field for field as the header; the sizes are checked below as the header
//! checks them.

#![allow(dead_code)]

use std::ffi::c_char;

pub const ABI_VERSION: u32 = 1;
pub const ENTRY: &[u8] = b"pengvin_mod_entry\0";
/// The add-on entry of Villain Wear's add-ons (NSFWear): the host registers it with Villain Wear.
pub const ADDON_ENTRY: &[u8] = b"villain_wear_addon_v1\0";

pub const LOG_ERROR: u8 = 0;
pub const LOG_WARN: u8 = 1;
pub const LOG_INFO: u8 = 2;
pub const LOG_DEBUG: u8 = 3;

pub const BLOCK_KEYBOARD: u32 = 1 << 0;
pub const BLOCK_PAD_NAV: u32 = 1 << 1;
pub const BLOCK_ALL_PAD: u32 = 1 << 2;
pub const BLOCK_MOUSE: u32 = 1 << 3;

/// GameInput's gamepad buttons, as the header names them.
pub const PAD_A: u32 = 1 << 2;
pub const PAD_B: u32 = 1 << 3;
pub const PAD_DPAD_UP: u32 = 1 << 6;
pub const PAD_DPAD_DOWN: u32 = 1 << 7;
pub const PAD_DPAD_LEFT: u32 = 1 << 8;
pub const PAD_DPAD_RIGHT: u32 = 1 << 9;
pub const PAD_NAV_MASK: u32 = PAD_A | PAD_B | PAD_DPAD_UP | PAD_DPAD_DOWN | PAD_DPAD_LEFT | PAD_DPAD_RIGHT;
pub const PAD_ALL_BUTTONS: u32 = 0x3FFF;

pub const MOD_CTRL: u8 = 1 << 0;
pub const MOD_SHIFT: u8 = 1 << 1;
pub const MOD_ALT: u8 = 1 << 2;

pub const EVENT_DEFERRED: u32 = 1 << 0;
pub const EVENT_EXCLUDE_SELF: u32 = 1 << 1;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Utf8 {
    pub data: *const u8,
    pub len: usize,
}

impl Utf8 {
    pub const EMPTY: Utf8 = Utf8 { data: std::ptr::null(), len: 0 };

    pub fn of(s: &'static str) -> Utf8 {
        Utf8 { data: s.as_ptr(), len: s.len() }
    }

    /// The bytes, at most `most` of them (none for a null pointer).
    ///
    /// # Safety
    /// `data` is valid for `len` bytes, as the mod promises.
    pub unsafe fn bytes<'a>(self, most: usize) -> &'a [u8] {
        if self.data.is_null() || self.len == 0 {
            return &[];
        }
        // SAFETY: the caller's contract.
        unsafe { std::slice::from_raw_parts(self.data, self.len.min(most)) }
    }

    /// # Safety
    /// As [`Utf8::bytes`].
    pub unsafe fn text(self, most: usize) -> String {
        // SAFETY: the caller's contract.
        String::from_utf8_lossy(unsafe { self.bytes(most) }).into_owned()
    }
}

// --- Actions

pub type ActionFn = unsafe extern "C" fn(user: usize, id: u32);

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct KeyChord {
    pub vk: u8,
    pub modifiers: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct PadChord {
    pub buttons: u32,
}

#[repr(C)]
pub struct ActionDesc {
    pub size: u32,
    pub id: Utf8,
    pub label: Utf8,
    pub description: Utf8,
    pub default_key: KeyChord,
    pub consume: bool,
    pub default_pad: PadChord,
    pub callback: Option<ActionFn>,
    pub user: usize,
}

#[repr(C)]
pub struct ActionsApi {
    pub ctx: usize,
    pub register_action: unsafe extern "C" fn(usize, *const ActionDesc) -> u32,
}

#[repr(C)]
pub struct ActionsExtApi {
    pub ctx: usize,
    pub is_down: unsafe extern "C" fn(usize, u32) -> bool,
    pub get_binding: unsafe extern "C" fn(usize, u32, *mut KeyChord, *mut PadChord) -> bool,
    pub format_binding: unsafe extern "C" fn(usize, u32, *mut u8, usize) -> usize,
}

// --- Config

#[repr(C)]
pub struct ConfigApi {
    pub ctx: usize,
    pub register_bool: unsafe extern "C" fn(usize, Utf8, Utf8, Utf8, bool, usize, usize) -> u32,
    pub register_int: unsafe extern "C" fn(usize, Utf8, Utf8, Utf8, i64, i64, i64, i64, usize, usize) -> u32,
    pub register_float: unsafe extern "C" fn(usize, Utf8, Utf8, Utf8, f64, f64, f64, f64, usize, usize) -> u32,
    pub register_choice: unsafe extern "C" fn(usize, Utf8, Utf8, Utf8, *const Utf8, usize, u32, usize, usize) -> u32,
    pub register_button: unsafe extern "C" fn(usize, Utf8, Utf8, Utf8, usize, usize) -> u32,
    pub get_bool: unsafe extern "C" fn(usize, u32) -> bool,
    pub set_bool: unsafe extern "C" fn(usize, u32, bool) -> bool,
    pub get_int: unsafe extern "C" fn(usize, u32) -> i64,
    pub set_int: unsafe extern "C" fn(usize, u32, i64) -> bool,
    pub get_float: unsafe extern "C" fn(usize, u32) -> f64,
    pub set_float: unsafe extern "C" fn(usize, u32, f64) -> bool,
    pub get_choice: unsafe extern "C" fn(usize, u32) -> u32,
    pub set_choice: unsafe extern "C" fn(usize, u32, u32) -> bool,
}

// --- Natives, memory, hooks

#[repr(C)]
pub struct NativesApi {
    pub resolve: unsafe extern "C" fn(Utf8) -> u64,
    pub exists: unsafe extern "C" fn(u64) -> bool,
    pub invoke: unsafe extern "C" fn(u64, *const u64, usize, *mut u64, usize) -> bool,
    pub on_script_thread: unsafe extern "C" fn() -> bool,
    pub script_thread: unsafe extern "C" fn() -> usize,
}

#[repr(C)]
pub struct MemoryApi {
    pub read: unsafe extern "C" fn(usize, *mut u8, usize) -> bool,
    pub write: unsafe extern "C" fn(usize, *const u8, usize) -> bool,
    pub is_readable: unsafe extern "C" fn(usize, usize) -> bool,
    pub find_pattern: unsafe extern "C" fn(usize, usize, Utf8) -> usize,
    pub call_win64: unsafe extern "C" fn(usize, *const u64, usize, *mut u64, *mut u32) -> bool,
    pub title_tls_block: unsafe extern "C" fn() -> usize,
    pub win32_tid: unsafe extern "C" fn() -> u32,
}

pub type ScriptObserverFn = unsafe extern "C" fn(user: usize, thread: usize, frame: u32) -> bool;
pub type GuardedFn = unsafe extern "C" fn(arg: usize);

#[repr(C)]
pub struct MemoryExtApi {
    pub ctx: usize,
    pub run_guarded: unsafe extern "C" fn(usize, Option<GuardedFn>, usize, *mut u32, *mut usize) -> bool,
    pub current_script_thread: unsafe extern "C" fn(usize) -> usize,
    pub register_script_observer: unsafe extern "C" fn(usize, Option<ScriptObserverFn>, usize) -> u64,
    pub unregister_script_observer: unsafe extern "C" fn(usize, u64) -> bool,
    pub patch_live: unsafe extern "C" fn(usize, usize, *const u8, *const u8, usize) -> bool,
    pub output_size: unsafe extern "C" fn(usize, *mut u32, *mut u32),
}

#[repr(C)]
pub struct Regs {
    pub xmm: [[u64; 2]; 16],
    pub gpr: [u64; 18],
}

pub type HookCallbackFn = unsafe extern "C" fn(user: usize, regs: *mut Regs);

#[repr(C)]
pub struct HooksApi {
    pub ctx: usize,
    pub stage_patch: unsafe extern "C" fn(usize, usize, *const u8, *const u8, usize) -> bool,
    pub stage_entry:
        unsafe extern "C" fn(usize, usize, *const u8, usize, usize, usize, usize, *const u64) -> bool,
    pub stage_call: unsafe extern "C" fn(usize, usize, usize, usize, usize, usize, *const u64, bool) -> bool,
    pub install_detour: unsafe extern "C" fn(usize, usize, *const u8, usize, usize, *mut usize) -> bool,
    pub remove_detour: unsafe extern "C" fn(usize, usize) -> bool,
    pub trampoline_for: unsafe extern "C" fn(usize) -> usize,
    pub alloc_near_stub: unsafe extern "C" fn(*const u8, usize) -> usize,
}

// --- Input

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Pad {
    pub buttons: u32,
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub left_x: f32,
    pub left_y: f32,
    pub right_x: f32,
    pub right_y: f32,
}

#[repr(C)]
pub struct InputApi {
    pub ctx: usize,
    pub focus: unsafe extern "C" fn(usize, bool) -> bool,
    pub block_title: unsafe extern "C" fn(usize, u32),
    pub is_key_down: unsafe extern "C" fn(u8) -> bool,
    pub pad_state: unsafe extern "C" fn(u32, *mut Pad) -> bool,
    pub pad_vendor: unsafe extern "C" fn(u32) -> u8,
    pub pointer_pos: unsafe extern "C" fn(*mut f32, *mut f32) -> bool,
    pub set_cursor_visible: unsafe extern "C" fn(usize, bool),
    pub window_focused: unsafe extern "C" fn() -> bool,
}

// --- Overlay (the drawing surface of the `overlay` callback; this host never calls it)

#[repr(C)]
pub struct Overlay {
    pub size: u32,
    _rest: [u8; 204],
}

// --- Audio: 21 functions after the context; this host refuses each.

#[repr(C)]
pub struct AudioApi {
    pub ctx: usize,
    pub fns: [usize; 21],
}

// --- Events and world

pub type EventFn = unsafe extern "C" fn(user: usize, name: Utf8, payload: Utf8);

#[repr(C)]
pub struct EventsApi {
    pub ctx: usize,
    pub subscribe: unsafe extern "C" fn(usize, Utf8, Option<EventFn>, usize) -> u64,
    pub unsubscribe: unsafe extern "C" fn(usize, u64) -> bool,
    pub emit: unsafe extern "C" fn(usize, Utf8, Utf8, u32) -> bool,
}

#[repr(C)]
pub struct WorldApi {
    pub ctx: usize,
    pub fns: [usize; 6],
}

// --- GPU (ABI 1.1)

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ExternalOverlayFrame {
    pub width: u32,
    pub height: u32,
    pub generation: u64,
    pub rgba_ptr: *const u8,
    pub rgba_len: usize,
    pub placement: [f32; 4],
}

pub type ExternalOverlayProviderFn =
    unsafe extern "C" fn(user: usize, width: u32, height: u32, out: *mut ExternalOverlayFrame) -> bool;
pub type CardGrabNotifyFn = unsafe extern "C" fn(user: usize);
pub type CardGrabTakeFn = unsafe extern "C" fn(
    user: usize,
    seq: u32,
    width: u32,
    height: u32,
    has_rect: bool,
    rect: *const [u32; 4],
    rgba: *const u8,
    len: usize,
);
pub type CustomBc7PatchFn =
    unsafe extern "C" fn(rgba: *mut u8, w: usize, h: usize, y0: usize, uv_w: usize, uv_h: usize, hash: u64, user: usize);

#[repr(C)]
pub struct GpuExtApi {
    pub ctx: usize,
    pub set_external_overlay: unsafe extern "C" fn(usize, Option<ExternalOverlayProviderFn>, usize),
    pub card_grab_set_notify: unsafe extern "C" fn(usize, Option<CardGrabNotifyFn>, usize),
    pub card_grab_last_extent: unsafe extern "C" fn(usize, *mut u32, *mut u32) -> bool,
    pub card_grab_request_cropped: unsafe extern "C" fn(usize, u32, bool, *const [u32; 4]),
    pub card_grab_has_ready: unsafe extern "C" fn(usize) -> bool,
    pub card_grab_take_cropped: unsafe extern "C" fn(usize, Option<CardGrabTakeFn>, usize) -> bool,
    pub tex_set_enabled: unsafe extern "C" fn(usize, bool),
    pub tex_enabled: unsafe extern "C" fn(usize) -> bool,
    pub tex_set_mask_colours_styled:
        unsafe extern "C" fn(usize, u64, u8, *const [[u8; 3]; 3], bool, *const [u8; 3], u8) -> bool,
    pub tex_set_eye_scope: unsafe extern "C" fn(usize, u8) -> bool,
    pub tex_set_eye_colour: unsafe extern "C" fn(usize, u8, bool, *const [u8; 3]) -> bool,
    pub tex_set_player_eye: unsafe extern "C" fn(usize, bool, *const [u8; 3]) -> bool,
    pub tex_private_eye_texture: unsafe extern "C" fn(usize) -> u64,
    pub tex_register_custom_bc7: unsafe extern "C" fn(usize, u64, f32, f32, Option<CustomBc7PatchFn>, usize),
    pub tex_bump_custom_bc7: unsafe extern "C" fn(usize, u64) -> bool,
}

// --- ABI 1.2

pub type FiberFn = unsafe extern "C" fn(user: usize);

#[repr(C)]
pub struct FibersApi {
    pub ctx: usize,
    pub spawn: unsafe extern "C" fn(usize, Option<FiberFn>, usize) -> u64,
    pub cancel: unsafe extern "C" fn(usize, u64) -> bool,
    pub wait: unsafe extern "C" fn(usize, f64) -> bool,
}

#[repr(C)]
pub struct Draw2dApi {
    pub ctx: usize,
    pub fns: [usize; 9],
}

#[repr(C)]
pub struct InputExtApi {
    pub ctx: usize,
    pub block_key: unsafe extern "C" fn(usize, u8),
    pub inject_key: unsafe extern "C" fn(usize, u8, bool) -> bool,
    pub set_want_text: unsafe extern "C" fn(usize, bool),
    pub drain_typed: unsafe extern "C" fn(usize, *mut u32, usize) -> usize,
    pub focus_held: unsafe extern "C" fn(usize) -> bool,
    pub set_pad_keys: unsafe extern "C" fn(usize, bool),
}

#[repr(C)]
pub struct NativesExtApi {
    pub ctx: usize,
    pub count: unsafe extern "C" fn(usize) -> usize,
    pub name_of: unsafe extern "C" fn(usize, u64, *mut u8, usize) -> usize,
    pub find_pattern_all: unsafe extern "C" fn(usize, usize, usize, Utf8, *mut usize, usize) -> usize,
}

// --- ABI 1.3 and 1.4: refused (`set`, `watch`, `run` give false, 0 or ENOSYS).

#[repr(C)]
pub struct TextureLayersApi {
    pub ctx: usize,
    pub set: unsafe extern "C" fn(usize, *const u8) -> bool,
    pub clear: unsafe extern "C" fn(usize, u32, u32) -> bool,
    pub laid: unsafe extern "C" fn(usize, u32, u32) -> u64,
}

#[repr(C)]
pub struct ScreensApi {
    pub ctx: usize,
    pub watch: unsafe extern "C" fn(usize, *const u8, usize) -> u64,
    pub unwatch: unsafe extern "C" fn(usize, u64) -> bool,
    pub paint: unsafe extern "C" fn(usize, u64, *const u8) -> bool,
}

#[repr(C)]
pub struct ProgramsApi {
    pub ctx: usize,
    pub run: unsafe extern "C" fn(usize, *const u8, *mut u8) -> i32,
}

// --- The root table and the callbacks

#[repr(C)]
pub struct HostApi {
    pub abi_version: u32,
    pub size: u32,
    pub title_base: usize,
    pub title_image_size: u32,
    pub title_timestamp: u32,
    pub mod_id: Utf8,
    pub data_dir: Utf8,
    pub ctx: usize,
    pub log: unsafe extern "C" fn(usize, u8, Utf8),
    pub toast: unsafe extern "C" fn(usize, Utf8, u32),
    pub actions: ActionsApi,
    pub config: ConfigApi,
    pub natives: NativesApi,
    pub memory: MemoryApi,
    pub hooks: HooksApi,
    pub input: InputApi,
    pub audio: AudioApi,
    pub events: EventsApi,
    pub world: WorldApi,
    pub mod_dir: Utf8,
    pub actions_ext: ActionsExtApi,
    pub memory_ext: MemoryExtApi,
    pub gpu_ext: GpuExtApi,
    pub fibers: FibersApi,
    pub draw2d: Draw2dApi,
    pub input_ext: InputExtApi,
    pub natives_ext: NativesExtApi,
    pub texture_layers: TextureLayersApi,
    pub screens: ScreensApi,
    pub programs: ProgramsApi,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Callbacks {
    pub size: u32,
    pub user: usize,
    pub tick: Option<unsafe extern "C" fn(user: usize, frame: u32, dt: f64, player_ready: bool)>,
    pub overlay: Option<unsafe extern "C" fn(user: usize, surface: *const Overlay)>,
    pub on_key: Option<unsafe extern "C" fn(user: usize, vk: u8, down: bool, repeats: u16, modifiers: u8) -> bool>,
    pub on_mouse: Option<unsafe extern "C" fn(user: usize, buttons: u8, dx: i32, dy: i32, wheel: i32) -> bool>,
    pub on_gamepad: Option<unsafe extern "C" fn(user: usize, slot: u32, connected: bool, pad: *mut Pad) -> u32>,
    pub shutdown: Option<unsafe extern "C" fn(user: usize)>,
}

pub type EntryFn = unsafe extern "C" fn(host: *const HostApi, callbacks: *mut Callbacks) -> bool;

/// Villain Wear's add-on entry: `bool init(const WearAddonHost*, const char* dir)`.
pub type AddonInitFn = unsafe extern "C" fn(host: *const std::ffi::c_void, dir: *const c_char) -> bool;

const _: () = {
    use std::mem::size_of;
    assert!(size_of::<Utf8>() == 16);
    assert!(size_of::<KeyChord>() == 2);
    assert!(size_of::<PadChord>() == 4);
    assert!(size_of::<ActionDesc>() == 80);
    assert!(size_of::<Pad>() == 28);
    assert!(size_of::<Regs>() == 0x190);
    assert!(size_of::<Overlay>() == 208);
    assert!(size_of::<AudioApi>() == 176);
    assert!(size_of::<ActionsExtApi>() == 32);
    assert!(size_of::<MemoryExtApi>() == 56);
    assert!(size_of::<ExternalOverlayFrame>() == 48);
    assert!(size_of::<GpuExtApi>() == 128);
    assert!(size_of::<Callbacks>() == 64);
    assert!(size_of::<FibersApi>() == 32);
    assert!(size_of::<Draw2dApi>() == 80);
    assert!(size_of::<InputExtApi>() == 56);
    assert!(size_of::<NativesExtApi>() == 32);
    assert!(size_of::<ScreensApi>() == 32);
    assert!(size_of::<ProgramsApi>() == 16);
    assert!(size_of::<WorldApi>() == 56);
    assert!(size_of::<HostApi>() == 1216);
};
