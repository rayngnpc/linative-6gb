//! The vkx device (`vkx.h` 0.3/0.4): the shared port's translation provider, Vulkan device, GPU
//! memory side and SDL3 window or offscreen target, started after the memory manager and before
//! the title's first `XMemVirtualAlloc`. `D3D12XboxCreateDevice` wraps it.

use std::ffi::{CStr, CString, c_char, c_void};

/// Where the device presents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Window {
    /// From the `GFX_*` variables and the display, as the shared port reads them.
    Auto = 0,
    /// An SDL3 window.
    Visible = 1,
    /// An SDL3 window that is never shown.
    Hidden = 2,
    /// No window and no surface: an offscreen target.
    Headless = 3,
}

/// Optional vkx.h 0.29 diagnostics. A zeroed tail retains F7-only capture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Diagnostics {
    pub fault_history: u32,
    pub fault_checkpoints: u32,
    pub sync_validation: u32,
    pub log_probes: u32,
    pub first_frame: u32,
    pub frame_count: u32,
    pub busy_relative: u32,
    pub shader_count: u32,
    pub packet_limit: u32,
    /// vkx.h 0.30: graphics re-emission and independent command-recording controls.
    pub recording_flags: u32,
    pub shader_hashes: [u64; 8],
}

/// How [`start`] sets the device up.
#[derive(Clone, Debug)]
pub struct Config {
    pub window: Window,
    /// The window's and the presentation target's size; 0: 1280 x 720.
    pub width: u32,
    pub height: u32,
    pub title: String,
    /// The driver's pipeline cache file; `None`: none.
    pub pipeline_cache: Option<std::path::PathBuf>,
    /// kernel32 `SetEvent` of the host, for fences with an event.
    pub set_event: Option<SetEvent>,
    /// The Vulkan validation layers.
    pub validation: bool,
    /// Device write guards and checking-mode auditors (vkx.h 0.27).
    pub checking: bool,
    /// Hang trace detail, an index into [`BREADCRUMB_MODES`].
    pub breadcrumbs: u32,
    pub diagnostics: Diagnostics,
    /// ABI 0.31: Reflex 0 on, 1 off, 2 boost. Only windowed NVIDIA devices use it.
    pub reflex: u32,
    pub fg_pacing: bool,
    pub custom_compute_only: bool,
    pub rt_pool_lookback: u32,
    /// vkx.h 0.43 rt_pool_isolate: which pool items NATIV64_VKX_RT_POOL_NO_ALIAS takes (0: all).
    pub rt_pool_isolate: u32,
    pub profile_lazy: bool,
    pub no_batch_shader: u64,
    pub fsr: Fsr,
    /// VKX_ANTI_LAG_* (settings.rs anti_lag); 2 and 3 need ABI 0.57 (anti_lag_for).
    pub anti_lag: u32,
    pub motion_fg: bool,
    pub anr_worker: Option<AnrWorker>,
    pub anr_generated: u32,
    pub amd_fg: bool,
    pub intel_fg: bool,
    pub radeon_fg_dir: Option<std::path::PathBuf>,
    pub nvperf: Option<String>,
    pub nvperf_metrics: Option<String>,
    /// Also read the `GFX_*` environment the shared port reads.
    pub read_env: bool,
    /// Built shader overrides (`<hash>.spv`, `<hash>.desc`); `None`: every program through the
    /// translator.
    pub shader_overrides: Option<std::path::PathBuf>,
    /// NVIDIA NGX's DLSS feature libraries ([`dlss_model_dir`] by default: where larp looks).
    pub dlss_feature_dir: Option<std::path::PathBuf>,
    /// NGX's own data folder ([`dlss_data_dir`] by default).
    pub dlss_data_dir: Option<std::path::PathBuf>,
    /// The window's keyboard, mouse, focus and close go to nativ64's input
    /// ([`crate::window`]); pump them with [`crate::window::pump`] on the starting thread. The
    /// desktop cursor over the window then follows nativ64's rule (hidden unless
    /// `NATIV64_CURSOR=show`) instead of vkx's idle one.
    pub input: bool,
    /// A part of the Vulkan device name to run on (the launcher's card identity,
    /// `NATIV64_GPU`); `None`: the first discrete GPU.
    pub device_name: Option<String>,
    /// Start in borderless fullscreen.
    pub fullscreen: bool,
    /// DLSS: super resolution, frame generation, ray reconstruction, neural rendering, the
    /// render preset, and `nvngx_dlssnr.dll`'s path ([`Dlss`]).
    pub dlss: Dlss,
    /// The performance overlay and the shader-building line (`vkx.h` 0.19, [`Hud`]).
    pub hud: Hud,
    /// The device of a prebuild ([`prebuild_shipped`], `vkx.h` 0.20): the pipelines earlier runs
    /// used are not restored at the start.
    pub prebuild: bool,
    /// A run's `pipelines.capture` and the executable's tag ([`capture_tag`]): each graphics
    /// description the run builds is kept there for the prebuild's states (`vkx.h` 0.20).
    pub capture: Option<(std::path::PathBuf, String)>,
    /// A PNG for the window's icon (vkx.h 0.23); `None`: the compositor picks one by the app id.
    pub icon: Option<std::path::PathBuf>,
    /// HDR10 output, `VKX_HDR_*` (vkx.h 0.24): 0 auto, 1 on, 2 off.
    pub hdr: u32,
    /// Swapchain present mode, `VKX_VSYNC_*` (vkx.h 0.39): 0 auto, 1 on, 2 off.
    pub vsync: u32,
    /// The screen to open on by connector name, full screen there (vkx.h 0.25).
    pub output: Option<String>,
    /// F7's frame capture folder and watched pixel (vkx.h 0.26); `None`: no capture.
    pub capture_frames: Option<(std::path::PathBuf, Option<String>)>,
}

/// The performance overlay on vkx's presented picture (`vkx.h` 0.19). F9 on the window steps the
/// level: off, bar, fps, frame, full, off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hud {
    /// 0 off, 1 the frame rate, 2 frame timing, 3 everything, 4 the bar across the top of the
    /// picture (`VKX_HUD_*`; the bar is `vkx.h` 0.51, see [`hud_level_for`]).
    pub level: u32,
    /// 0 top left, 1 top right, 2 bottom left, 3 bottom right.
    pub corner: u32,
    /// Performance panel background transparency, 0..100 percent.
    pub transparency: u32,
    /// "Building shaders: N in progress, M done" while the driver compiles pipelines, at any
    /// level (on by default).
    pub compile_notice: bool,
}

impl Default for Hud {
    fn default() -> Self {
        Hud { level: 0, corner: 0, transparency: 10, compile_notice: true }
    }
}

/// The overlay's names: its levels and corners as the launcher writes them, in `VKX_HUD_*` order
/// (the bar came last and has the highest number; [`HUD_CYCLE`] is the order F9 steps in).
pub const HUD_LEVELS: [&str; 5] = ["off", "fps", "frame", "full", "bar"];
/// The order F9 steps the levels in, as the run's lines say it.
pub const HUD_CYCLE: &str = "off, bar, fps, frame, full";
/// `VKX_HUD_BAR`, and the vkx ABI minor that has it.
pub const HUD_BAR: u32 = 4;
const HUD_BAR_ABI_MINOR: u32 = 51;

/// The level to start a library of ABI minor `abi_minor` at: the bar needs 0.51, and an older
/// library would take it as off, so it gets the frame rate's panel (level 1) instead.
pub fn hud_level_for(level: u32, abi_minor: u32) -> u32 {
    if level == HUD_BAR && abi_minor < HUD_BAR_ABI_MINOR { 1 } else { level }
}
pub const HUD_CORNERS: [&str; 4] = ["top-left", "top-right", "bottom-left", "bottom-right"];
/// `NATIV64_VKX_HDR`'s values, in vkx.h's `VKX_HDR_*` order.
pub const HDR_MODES: [&str; 3] = ["auto", "on", "off"];
/// `NATIV64_VKX_VSYNC`'s values, in vkx.h's `VKX_VSYNC_*` order.
pub const VSYNC_MODES: [&str; 3] = ["auto", "on", "off"];

/// `NATIV64_VKX_BREADCRUMBS` in vkx.h's `VKX_BREADCRUMBS_*` order (zero is the default).
pub const BREADCRUMB_MODES: [&str; 3] = ["list", "off", "full"];

/// The overlay now (`vkx_hud`): its level and corner, the presents it drew on, the presents the
/// shader-building line was on, whether that line is on, and the compiles running at the last
/// present.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HudState {
    pub level: u32,
    pub corner: u32,
    pub presents_drawn: u64,
    pub notice_presents: u64,
    pub compile_notice: bool,
    pub compiling: u32,
}

#[repr(C)]
#[derive(Default)]
struct RawHudState {
    struct_size: u32,
    level: u32,
    corner: u32,
    presents_drawn: u64,
    notice_presents: u64,
    compile_notice: u32,
    compiling: u32,
}

unsafe extern "C" {
    fn vkx_hud(set_level: i32, out: *mut RawHudState) -> i32;
}

/// Sets the overlay's level (as F9 would; `None` leaves it) and reads its state.
pub fn hud(set_level: Option<u32>) -> HudState {
    let mut raw = RawHudState { struct_size: size_of::<RawHudState>() as u32, ..Default::default() };
    // SAFETY: `raw` has the layout of `VkxHudState` and its size set.
    let r = unsafe { vkx_hud(set_level.map_or(-1, |l| l as i32), &mut raw) };
    assert_eq!(r, 0, "vkx_hud: VkxHudState size");
    HudState {
        level: raw.level,
        corner: raw.corner,
        presents_drawn: raw.presents_drawn,
        notice_presents: raw.notice_presents,
        compile_notice: raw.compile_notice != 0,
        compiling: raw.compiling,
    }
}

/// FidelityFX Vulkan super resolution (ABI 0.33). Version zero leaves the game's provider alone.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Fsr {
    pub version: u32,
    pub scale: f32,
    pub library: Option<std::path::PathBuf>,
    pub assets: Option<std::path::PathBuf>,
}

/// The DLSS features a run asks vkx for (`vkx.h` 0.13). Off by default.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Dlss {
    /// 0 off, 1 DLAA, 2 quality, 3 balanced, 4 performance, 5 ultra performance.
    pub sr: u32,
    /// 0 off, 1..5 for 2x..6x.
    pub fg: u32,
    pub rr: bool,
    pub nr: bool,
    /// The render preset: 0 the default, 1.. presets A..
    pub preset: u32,
    pub nr_dll: Option<std::path::PathBuf>,
}

/// The folder holding NGX's DLSS feature libraries (`libnvidia-ngx-dlss*.so`), found as larp
/// finds it so one set of files serves both: `NATIV64_VKX_DLSS_PATH` when set and not blank, else the
/// first folder of larp's default list (`/usr/lib/open4k`, `/usr/share/nvidia/ngx`, `/usr/lib`)
/// that holds one. vkx's NGX takes one folder; larp's takes the list.
pub fn dlss_model_dir() -> Option<std::path::PathBuf> {
    dlss_model_dir_in(std::env::var("NATIV64_VKX_DLSS_PATH").ok().as_deref())
}

/// The folders [`dlss_model_dir`] looks in when `NATIV64_VKX_DLSS_PATH` is unset.
pub const DLSS_MODEL_DIRS: &str = "/usr/lib/open4k:/usr/share/nvidia/ngx:/usr/lib";

/// [`dlss_model_dir`] for a `NATIV64_VKX_DLSS_PATH` value (`None` or blank: [`DLSS_MODEL_DIRS`]).
pub fn dlss_model_dir_in(path: Option<&str>) -> Option<std::path::PathBuf> {
    let list = path.filter(|v| !v.trim().is_empty()).unwrap_or(DLSS_MODEL_DIRS);
    let has_dlss = |d: &std::path::Path| {
        std::fs::read_dir(d).is_ok_and(|mut r| {
            r.any(|e| {
                e.is_ok_and(|e| {
                    e.file_name()
                        .to_string_lossy()
                        .starts_with("libnvidia-ngx-dlss")
                })
            })
        })
    };
    list.split(':')
        .filter(|p| !p.is_empty())
        .map(std::path::PathBuf::from)
        .find(|d| has_dlss(d))
}

/// NGX's data folder for vkx: `$XDG_CACHE_HOME/nativ64/vkx/ngx` (or under `~/.cache`). larp keeps
/// its own (`larp/ngx`): the two never share NGX's logs and caches.
pub fn dlss_data_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("XDG_CACHE_HOME")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache")))
        .map(|c| c.join("nativ64/vkx/ngx"))
}

/// kernel32 `SetEvent`, Microsoft x64 convention.
pub type SetEvent = unsafe extern "win64" fn(handle: *mut c_void) -> i32;

impl Default for Config {
    fn default() -> Self {
        Config {
            window: Window::Visible,
            width: 0,
            height: 0,
            title: "vkx".into(),
            pipeline_cache: None,
            set_event: None,
            validation: false,
            read_env: false,
            checking: false,
            breadcrumbs: 0,
            diagnostics: Diagnostics::default(),
            reflex: 0,
            fg_pacing: false,
            custom_compute_only: false,
            rt_pool_lookback: 0,
            rt_pool_isolate: 0,
            profile_lazy: false,
            no_batch_shader: 0,
            fsr: Fsr::default(),
            anti_lag: 0,
            motion_fg: false,
            anr_worker: None,
            anr_generated: 0,
            amd_fg: false,
            intel_fg: false,
            radeon_fg_dir: None,
            nvperf: None,
            nvperf_metrics: None,
            shader_overrides: None,
            dlss_feature_dir: dlss_model_dir(),
            dlss_data_dir: dlss_data_dir(),
            input: false,
            device_name: None,
            fullscreen: false,
            dlss: Dlss::default(),
            hud: Hud::default(),
            prebuild: false,
            capture: None,
            icon: None,
            hdr: 0,
            vsync: 0,
            output: None,
            capture_frames: None,
        }
    }
}

#[repr(C)]
struct StartConfig {
    struct_size: u32,
    window_mode: u32,
    width: u32,
    height: u32,
    window_title: *const c_char,
    pipeline_cache_path: *const c_char,
    set_event: Option<SetEvent>,
    validation: u32,
    read_env: u32,
    shader_override_dir: *const c_char,
    dlss_feature_dir: *const c_char,
    dlss_data_dir: *const c_char,
    on_window_event: Option<unsafe extern "C" fn(*const crate::window::RawEvent)>,
    on_window_close: Option<unsafe extern "C" fn()>,
    cursor: u32,
    device_name: *const c_char,
    fullscreen: u32,
    dlss_sr: u32,
    dlss_fg: u32,
    dlss_rr: u32,
    dlss_nr: u32,
    dlss_preset: u32,
    dlss_nr_dll: *const c_char,
    hud_level: u32,
    hud_corner: u32,
    compile_notice: u32,
    prebuild: u32,
    pipeline_capture_path: *const c_char,
    pipeline_capture_tag: *const c_char,
    window_icon_png: *const c_char,
    hdr_mode: u32,
    output_name: *const c_char,
    capture_dir: *const c_char,
    capture_watch: *const c_char,
    checking: u32,
    breadcrumbs: u32,
    diagnostics: Diagnostics,
    reflex: u32,
    fg_pacing: u32,
    custom_compute_only: u32,
    rt_pool_lookback: u32,
    nvperf: *const c_char,
    nvperf_metrics: *const c_char,
    profile_lazy: u32,
    no_batch_shader: u64,
    fsr: u32,
    fsr_scale: f32,
    fsr_library: *const c_char,
    fsr_assets: *const c_char,
    motion_fg: u32,
    disable_anti_lag: u32,
    radeon_fg_dir: *const c_char,
    hud_transparency_plus_one: u32,
    vsync: u32,
    anr_worker: Option<AnrWorker>,
    anr_generated: u32,
    rt_pool_isolate: u32,
}

/// ABI 0.40. Call the renderer's worker body with a Win64 NGX export table.
pub type AnrWorker = unsafe extern "C" fn(unsafe extern "C" fn(*mut std::ffi::c_void, *const u64), *mut std::ffi::c_void,
    unsafe extern "C" fn(*const c_char) -> *mut std::ffi::c_void) -> i32;

const _: () = assert!(std::mem::offset_of!(StartConfig, checking) == 208
    && std::mem::offset_of!(StartConfig, diagnostics) == 216
    && std::mem::offset_of!(Diagnostics, shader_hashes) == 40
    && std::mem::offset_of!(StartConfig, reflex) == 320
    && std::mem::offset_of!(StartConfig, nvperf) == 336
    && std::mem::offset_of!(StartConfig, no_batch_shader) == 360 && std::mem::offset_of!(StartConfig, fsr) == 368
    && std::mem::offset_of!(StartConfig, motion_fg) == 392
    && std::mem::offset_of!(StartConfig, disable_anti_lag) == 396
    && std::mem::offset_of!(StartConfig, radeon_fg_dir) == 400
    && std::mem::offset_of!(StartConfig, hud_transparency_plus_one) == 408
    && std::mem::offset_of!(StartConfig, vsync) == 412 && std::mem::offset_of!(StartConfig, anr_worker) == 416
    && std::mem::offset_of!(StartConfig, anr_generated) == 424
    && std::mem::offset_of!(StartConfig, rt_pool_isolate) == 428 && size_of::<StartConfig>() == 432);

/// `VkxDeviceInfo` of `vkx.h`.
#[repr(C)]
struct RawInfo {
    struct_size: u32,
    vendor_id: u32,
    device_id: u32,
    api_version: u32,
    window_mode: u32,
    native_ray_tracing: u32,
    device_name: [c_char; 256],
    ngx_sdk: u32,
    ngx_sr: u32,
    ngx_fg: u32,
    ngx_rr: u32,
    map_memory_placed_ext: u32,
    map_memory_placed: u32,
    direct_frame_arena: u32,
}

/// The started device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Info {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    /// Vulkan's packed version.
    pub api_version: u32,
    pub window: Window,
    pub native_ray_tracing: bool,
    /// The library was built with NVIDIA's NGX SDK (its DLSS paths are real, not stubs).
    pub ngx_sdk: bool,
    /// NGX's support for DLSS SR, FG and RR on this device, asked without NGX init or any feature:
    /// `Some(0)` supported, `Some(bits)` NGX's reasons it is not, `None` not known.
    pub ngx_sr: Option<u32>,
    pub ngx_fg: Option<u32>,
    pub ngx_rr: Option<u32>,
    /// VK_EXT_map_memory_placed: listed by the device, and its `memoryMapPlaced` feature.
    pub map_memory_placed_ext: bool,
    pub map_memory_placed: bool,
    /// vkx's GPU memory side can use the direct ReBAR frame arena (not with placed maps).
    pub direct_frame_arena: bool,
}

unsafe extern "C" {
    fn vkx_start(config: *const StartConfig) -> i32;
    fn vkx_started() -> i32;
    fn vkx_stop();
    fn vkx_device_info(out: *mut RawInfo) -> i32;
    fn vkx_translator_line() -> *const c_char;
    fn vkx_prebuild_compute(
        container: *const c_void,
        size: u64,
        why: *mut c_char,
        why_len: u64,
    ) -> i32;
    fn SDL_SetHintWithPriority(name: *const c_char, value: *const c_char, priority: i32) -> bool;
}

/// Leaves SIGINT and SIGTERM at their default actions. SDL's own handlers turn them into a quit
/// event, which reaches the title as `WM_CLOSE`, and the title ignores it: the launcher's Stop
/// (SIGTERM) left the run up. nativ64's gamepad code sets the same hint, but only when it reads
/// the host pad (not with `NATIV64_PAD=off`); vkx's window starts SDL either way.
fn keep_default_stop_signals() {
    // SAFETY: two NUL-terminated strings; SDL copies them. 2 is SDL_HINT_OVERRIDE.
    unsafe { SDL_SetHintWithPriority(c"SDL_NO_SIGNAL_HANDLERS".as_ptr(), c"1".as_ptr(), 2) };
}

/// Starts the device. Needs [`crate::memory::start`] first. A second call changes nothing.
/// The pipeline cache file in `dir` for this process ([`Config::pipeline_cache`]), with what the
/// folder holds already (for the run log). The folder is made if missing and locked for the
/// process (`nativ64.lock`, an exclusive `flock`): vkx writes its files there while the title
/// runs (the driver's cache every 10 s of builds and at release, a binary per pipeline as it is
/// built), and two runs on one folder would write over each other. Err when another process holds
/// it, or the folder cannot be made: the run then goes without a cache.
pub fn claim_pipeline_cache(dir: &std::path::Path) -> Result<(std::path::PathBuf, String), String> {
    use std::os::fd::AsRawFd;
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let lock_path = dir.join("nativ64.lock");
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&lock_path)
        .map_err(|e| format!("{}: {e}", lock_path.display()))?;
    // SAFETY: a file descriptor this function owns.
    if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        let e = std::io::Error::last_os_error();
        return Err(if e.raw_os_error() == Some(libc::EWOULDBLOCK) {
            format!("{} is in use by another vkx run", dir.display())
        } else {
            format!("{}: {e}", lock_path.display())
        });
    }
    // Held until the process ends (the descriptor is close-on-exec: no child keeps it).
    std::mem::forget(lock);
    let mib = |name: &str| {
        std::fs::metadata(dir.join(name)).map_or(0.0, |m| m.len() as f64 / (1024.0 * 1024.0))
    };
    let held = format!(
        "driver cache {:.1} MiB, pipeline binaries {:.1} MiB",
        mib("vk_pipeline_cache.bin"),
        mib("pipelines.bin.dat")
    );
    Ok((dir.join("vk_pipeline_cache.bin"), held))
}

const ANTI_LAG_PACER_ABI_MINOR: u32 = 57;

/// The StartConfig::disable_anti_lag to send a library of ABI minor `abi_minor`: before 0.57 it reads 2 (the driver's)
/// and 3 (vkx's pacer) as off, so those go out as 0, on, where vkx picks.
pub fn anti_lag_for(mode: u32, abi_minor: u32) -> u32 {
    match mode {
        0 | 1 => mode,
        2 | 3 if abi_minor >= ANTI_LAG_PACER_ABI_MINOR => mode,
        _ => 0,
    }
}

fn check_anr(config: &Config, minor: u32) -> Result<(), String> {
    if config.anr_worker.is_some() || config.anr_generated != 0 {
        if minor < 40 || config.anr_worker.is_none() || !(1..=5).contains(&config.anr_generated)
            || config.prebuild || !config.motion_fg || config.radeon_fg_dir.is_some() || config.amd_fg || config.intel_fg
            || config.dlss.fg != 0 || (config.fsr.version == 0 && config.dlss.sr == 0) {
            return Err("ANR FG requires ABI 0.40, an upscaler and exclusive frame generation (2x..6x)".into());
        }
    }
    Ok(())
}

pub fn start(config: &Config) -> Result<(), String> {
    if (config.diagnostics.frame_count != 0 || config.diagnostics.shader_count != 0)
        && config.capture_frames.as_ref().is_none_or(|(dir, _)| dir.as_os_str().is_empty())
    {
        return Err("vkx targeted capture needs a private capture directory; check XDG_STATE_HOME or HOME and write permissions".into());
    }
    if config.rt_pool_isolate != 0 && crate::abi_version().1 < 43 {
        return Err("NATIV64_VKX_RT_POOL_NO_ALIAS with a filter requires vkx ABI 0.43 or newer".into());
    }
    if (config.reflex != 0 || config.fg_pacing || config.custom_compute_only || config.rt_pool_lookback != 0
        || config.profile_lazy || config.nvperf.is_some())
        && crate::abi_version().1 < 31
    {
        return Err("performance options require vkx ABI 0.31 or newer".into());
    }
    if (config.diagnostics.recording_flags & !0x3fff != 0 || config.no_batch_shader != 0) && crate::abi_version().1 < 32 {
        return Err("dispatch and descriptor diagnostics require vkx ABI 0.32 or newer".into());
    }
    if config.hud.transparency > 100 || (config.hud.transparency != 10 && crate::abi_version().1 < 37) {
        return Err("overlay transparency requires 0..100 and vkx ABI 0.37 or newer".into());
    }
    if hud_level_for(config.hud.level, crate::abi_version().1) != config.hud.level {
        // Not worth refusing the run over: the nearest level this library has.
        eprintln!("nativ64-vkx: the top bar overlay needs vkx ABI 0.51 or newer; starting with FPS instead");
    }
    if config.diagnostics.recording_flags & 0x3e00000 != 0 && crate::abi_version().1 < 38 {
        return Err("RTX 30/40 push probes require vkx ABI 0.38 or newer".into());
    }
    if config.diagnostics.recording_flags & 0x4000000 != 0 && crate::abi_version().1 < 41 {
        return Err("NATIV64_VKX_RT_POOL_NO_ALIAS requires vkx ABI 0.41 or newer".into());
    }
    if config.diagnostics.recording_flags & 0x8000000 != 0 && crate::abi_version().1 < 42 {
        return Err("NATIV64_VKX_POOL_HAZARDS requires vkx ABI 0.42 or newer".into());
    }
    if config.vsync > 2 || (config.vsync != 0 && crate::abi_version().1 < 39) {
        return Err("VSync On or Off requires vkx ABI 0.39 or newer".into());
    }
    if config.diagnostics.recording_flags & 0x100000 != 0 && crate::abi_version().1 < 35 {
        return Err("Performance history requires vkx ABI 0.35 or newer".into());
    }
    if config.diagnostics.recording_flags != 0 && crate::abi_version().1 < 30 {
        return Err("recording diagnostics require vkx ABI 0.30 or newer".into());
    }
    if config.diagnostics != Diagnostics::default() && crate::abi_version().1 < 29 {
        return Err("targeted diagnostics require vkx ABI 0.29 or newer".into());
    }
    let title = CString::new(config.title.as_str()).map_err(|e| e.to_string())?;
    let path = |p: &Option<std::path::PathBuf>| match p {
        Some(p) => CString::new(p.to_string_lossy().as_bytes())
            .map(Some)
            .map_err(|e| e.to_string()),
        None => Ok(None),
    };
    let nvperf = config.nvperf.as_deref().map(CString::new).transpose().map_err(|e| e.to_string())?;
    let metrics = config.nvperf_metrics.as_deref().map(CString::new).transpose().map_err(|e| e.to_string())?;
    if config.intel_fg && (crate::abi_version().1 < 35 || config.amd_fg || !config.motion_fg || config.dlss.fg != 0) {
        return Err("Intel XeFG requires ABI 0.35 and exclusive frame generation".into());
    }
    if config.amd_fg && (config.fsr.version == 0 || !config.motion_fg || !crate::has_amd_fg()) {
        return Err("AMD FSR frame generation requires FidelityFX SR and a vkx build with GPUOpen FG".into());
    }
    if config.fsr.version >= 5 && crate::abi_version().1 < 35 {
        return Err("External SR requires vkx ABI 0.35 or newer".into());
    }
    if config.fsr.version != 0 && crate::abi_version().1 < 33 {
        return Err("FidelityFX requires vkx ABI 0.33 or newer".into());
    }
    let fsr_library = path(&config.fsr.library)?;
    if config.radeon_fg_dir.is_some() && (crate::abi_version().1 < 36 || config.prebuild || config.fsr.version == 0
        || !config.motion_fg || config.amd_fg || config.intel_fg || config.dlss.fg != 0) {
        return Err("Radeon DLSS-G requires ABI 0.36 and an exclusive FFX upscaler".into());
    }
    check_anr(config, crate::abi_version().1)?;
    let radeon_fg = path(&config.radeon_fg_dir)?;
    let fsr_assets = path(&config.fsr.assets)?;
    let cache = path(&config.pipeline_cache)?;
    let overrides = path(&config.shader_overrides)?;
    let feature_dir = path(&config.dlss_feature_dir)?;
    let data_dir = path(&config.dlss_data_dir)?;
    let nr_dll = path(&config.dlss.nr_dll)?;
    let capture_path = path(&config.capture.as_ref().map(|(p, _)| p.clone()))?;
    let icon = path(&config.icon)?;
    let output = config
        .output
        .as_deref()
        .map(CString::new)
        .transpose()
        .map_err(|_| "the screen name has a NUL".to_string())?;
    let capture_dir = path(&config.capture_frames.as_ref().map(|(d, _)| d.clone()))?;
    let capture_watch = config
        .capture_frames
        .as_ref()
        .and_then(|(_, w)| w.as_deref())
        .map(CString::new)
        .transpose()
        .map_err(|_| "the capture's pixel has a NUL".to_string())?;
    let capture_tag = config
        .capture
        .as_ref()
        .map(|(_, t)| CString::new(t.as_str()))
        .transpose()
        .map_err(|e| e.to_string())?;
    let device_name = config
        .device_name
        .as_deref()
        .map(CString::new)
        .transpose()
        .map_err(|e| e.to_string())?;
    let c = StartConfig {
        struct_size: size_of::<StartConfig>() as u32,
        window_mode: config.window as u32,
        width: config.width,
        height: config.height,
        window_title: title.as_ptr(),
        pipeline_cache_path: cache.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
        set_event: config.set_event,
        validation: config.validation as u32,
        read_env: config.read_env as u32,
        shader_override_dir: overrides.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
        dlss_feature_dir: feature_dir
            .as_ref()
            .map_or(std::ptr::null(), |c| c.as_ptr()),
        dlss_data_dir: data_dir.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
        on_window_event: config.input.then_some(crate::window::on_event as _),
        on_window_close: config.input.then_some(crate::window::on_close as _),
        // With nativ64's input, nativ64's cursor rule: hidden over the game unless NATIV64_CURSOR=show.
        cursor: match (config.input, nativ64_gpu::wsi::hide_cursor_over_game()) {
            (false, _) => 0,
            (true, true) => 1,
            (true, false) => 2,
        },
        device_name: device_name
            .as_ref()
            .map_or(std::ptr::null(), |c| c.as_ptr()),
        fullscreen: config.fullscreen as u32,
        dlss_sr: config.dlss.sr,
        dlss_fg: config.dlss.fg,
        dlss_rr: config.dlss.rr as u32,
        dlss_nr: config.dlss.nr as u32,
        dlss_preset: config.dlss.preset,
        dlss_nr_dll: nr_dll.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
        hud_level: hud_level_for(config.hud.level, crate::abi_version().1),
        hud_corner: config.hud.corner,
        hud_transparency_plus_one: config.hud.transparency + 1,
        vsync: config.vsync,
        compile_notice: if config.hud.compile_notice { 1 } else { 2 },
        prebuild: config.prebuild as u32,
        pipeline_capture_path: capture_path.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
        pipeline_capture_tag: capture_tag.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
        window_icon_png: icon.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
        hdr_mode: config.hdr,
        output_name: output.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
        capture_dir: capture_dir.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
        capture_watch: capture_watch.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
        checking: u32::from(config.checking),
        breadcrumbs: config.breadcrumbs,
        diagnostics: config.diagnostics,
        reflex: config.reflex,
        fg_pacing: u32::from(config.fg_pacing),
        custom_compute_only: u32::from(config.custom_compute_only),
        rt_pool_lookback: config.rt_pool_lookback,
        nvperf: nvperf.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
        nvperf_metrics: metrics.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
        profile_lazy: u32::from(config.profile_lazy),
        no_batch_shader: config.no_batch_shader,
        radeon_fg_dir: radeon_fg.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
        anr_worker: config.anr_worker,
        anr_generated: config.anr_generated,
        rt_pool_isolate: config.rt_pool_isolate,
        motion_fg: if config.anr_worker.is_some() { 5 }
            else if config.radeon_fg_dir.is_some() { 4 }
            else if config.intel_fg { 3 }
            else if config.amd_fg { 2 }
            else { u32::from(config.motion_fg) },
        disable_anti_lag: anti_lag_for(config.anti_lag, crate::abi_version().1),
        fsr: config.fsr.version,
        fsr_scale: config.fsr.scale,
        fsr_library: fsr_library.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
        fsr_assets: fsr_assets.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
    };
    keep_default_stop_signals();
    // SAFETY: `c` and the strings it points at live across the call.
    match unsafe { vkx_start(&c) } {
        0 => {
            crate::note("device");
            Ok(())
        }
        -2 => Err("vkx device: the memory manager is not started".into()),
        -3 => Err("vkx device: the Vulkan device did not start".into()),
        e => Err(format!("vkx device: start refused ({e})")),
    }
}

/// Whether the device is started.
pub fn started() -> bool {
    // SAFETY: no arguments.
    unsafe { vkx_started() != 0 }
}

/// Waits for the device and destroys it.
pub fn stop() {
    // SAFETY: safe without a start.
    unsafe { vkx_stop() }
}

/// The translation provider's line ("[translator] ..."), or `None` before [`start`].
/// The DLSS features the device started and created once at a size (`vkx_dlss_probe`, vkx.h 0.18).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DlssStatus {
    /// Started at device start: bits 1 SR, 2 FG, 4 RR, 8 NR.
    pub active: u32,
    /// Created once at the probe's size and released again (same bits).
    pub created: u32,
    /// Generated frames per real frame, clamped to the card's maximum.
    pub fg_frames: u32,
    /// NGX's error for each feature that did not start or create.
    pub why: String,
}

#[repr(C)]
struct RawDlssStatus {
    struct_size: u32,
    active_mask: u32,
    created_mask: u32,
    fg_multi_frame_count: u32,
    why: [c_char; 1024],
}

unsafe extern "C" {
    fn vkx_dlss_probe(width: u32, height: u32, out: *mut RawDlssStatus) -> i32;
    fn vkx_display_hdr(out: *mut RawDisplayHdr) -> i32;
    fn vkx_screenshot_take(png_path: *const c_char, timeout_ms: u32) -> i32;
}

/// The title's photo mode (`XAppCaptureTakeScreenshot`, vkx.h 0.45): the next shown frame as a
/// PNG at `path`, waiting up to `timeout_ms`. 0 written, 1 no frame in time, -2 not read back or
/// written, -1 before [`start`], an older library, or a path with a NUL.
pub fn take_photo(path: &std::path::Path, timeout_ms: u32) -> i32 {
    use std::os::unix::ffi::OsStrExt;
    if crate::abi_version().1 < 45 {
        return -1;
    }
    let Ok(c) = std::ffi::CString::new(path.as_os_str().as_bytes()) else {
        return -1;
    };
    // SAFETY: a NUL-terminated path; the call only reads it.
    unsafe { vkx_screenshot_take(c.as_ptr(), timeout_ms) }
}

/// `VkxDisplayHdr` of `vkx.h` (0.24).
#[repr(C)]
#[derive(Default)]
struct RawDisplayHdr {
    struct_size: u32,
    supported: u32,
    min_nits: f32,
    max_nits: f32,
    max_full_frame_nits: f32,
    paper_white_nits: f32,
}

/// Whether the window can show HDR10 now, for the title's `XDisplayTryEnableHdrMode`: the
/// surface offers it and, with the auto mode, the compositor says the screen has HDR on. `None`
/// before [`start`] or for SDR.
pub fn display_hdr() -> Option<nativ64::xdisplay::Hdr> {
    let mut raw = RawDisplayHdr {
        struct_size: size_of::<RawDisplayHdr>() as u32,
        ..Default::default()
    };
    // SAFETY: a valid out structure with its size.
    if unsafe { vkx_display_hdr(&mut raw) } != 0 || raw.supported == 0 {
        return None;
    }
    Some(nativ64::xdisplay::Hdr {
        min_nits: raw.min_nits,
        max_nits: raw.max_nits,
        max_full_frame_nits: raw.max_full_frame_nits,
    })
}

/// Creates each DLSS feature the device started once at `width` x `height` and releases it
/// again, before any frame needs one; `None` before [`start`].
pub fn dlss_probe(width: u32, height: u32) -> Option<DlssStatus> {
    let mut raw = RawDlssStatus {
        struct_size: size_of::<RawDlssStatus>() as u32,
        active_mask: 0,
        created_mask: 0,
        fg_multi_frame_count: 0,
        why: [0; 1024],
    };
    // SAFETY: `raw` is a `VkxDlssStatus` with its size set.
    if unsafe { vkx_dlss_probe(width, height, &mut raw) } != 0 {
        return None;
    }
    Some(DlssStatus {
        active: raw.active_mask,
        created: raw.created_mask,
        fg_frames: raw.fg_multi_frame_count,
        // SAFETY: the library NUL-terminates `why` within its length.
        why: unsafe { CStr::from_ptr(raw.why.as_ptr()) }.to_string_lossy().into_owned(),
    })
}

pub fn translator_line() -> Option<String> {
    // SAFETY: a static NUL-terminated string or null.
    let p = unsafe { vkx_translator_line() };
    // SAFETY: checked for null; the library keeps the string until `stop`.
    (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
}

/// Builds the compute pipeline of a console compute program (its DXBC container, PRIV root
/// signature included) as the title's own creation would: translated by the provider, compiled by
/// the driver. No title code runs. `Err` says why it was refused.
pub fn prebuild_compute(container: &[u8]) -> Result<(), String> {
    let mut why = [0 as c_char; 1024];
    // SAFETY: `container` and `why` are valid for the given lengths across the call.
    match unsafe {
        vkx_prebuild_compute(
            container.as_ptr().cast(),
            container.len() as u64,
            why.as_mut_ptr(),
            why.len() as u64,
        )
    } {
        1 => Ok(()),
        -1 => Err("the device is not started".into()),
        // SAFETY: the library NUL-terminates `why` within its length.
        _ => Err(unsafe { CStr::from_ptr(why.as_ptr()) }
            .to_string_lossy()
            .into_owned()),
    }
}

/// The kinds of the shipped list's stages, in `vkx.h`'s order (`VKX_STAGE_*`).
pub const STAGE_KINDS: [&str; 4] = ["compute", "vertex", "mesh", "pixel"];

/// `VkxPrebuildStatus` of `vkx.h` 0.20: how far a prebuild got.
#[repr(C)]
#[derive(Clone)]
pub struct PrebuildStatus {
    struct_size: u32,
    /// Stages in the shipped list, asked for, and finished.
    pub stages: u32,
    pub asked: u32,
    pub finished: u32,
    /// By kind ([`STAGE_KINDS`]): built, refused by the translator, failed.
    pub built: [u32; 4],
    pub refused: [u32; 4],
    pub failed: [u32; 4],
    /// Built with the defaults: no captured description names the program.
    pub guessed: u32,
    /// Descriptions the capture gave.
    pub captured: u32,
    /// The pipeline store's driver compiles and hits so far.
    pub compiled: u32,
    pub restored: u32,
    pub seconds: f64,
    why: [c_char; 512],
}

impl PrebuildStatus {
    /// The list's error, or the first failure.
    pub fn why(&self) -> String {
        // SAFETY: the library NUL-terminates `why` within its length (zeroed before).
        unsafe { CStr::from_ptr(self.why.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }
}

#[repr(C)]
struct PrebuildRequest {
    struct_size: u32,
    shaders_rpf: *const c_char,
    capture_path: *const c_char,
    capture_tag: *const c_char,
    threads: u32,
    limit: u32,
    progress: Option<unsafe extern "C" fn(*const PrebuildStatus, *mut c_void)>,
    ctx: *mut c_void,
}

unsafe extern "C" {
    fn vkx_prebuild_shipped(request: *const PrebuildRequest, out: *mut PrebuildStatus) -> i32;
}

/// How a prebuild ended ([`prebuild_shipped`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrebuildEnd {
    /// Every stage asked for built or refused by the translator.
    Done,
    /// Some failed ([`PrebuildStatus::why`]: the first).
    SomeFailed,
    /// The shipped list does not read.
    NoList,
    /// The device was not started for a prebuild.
    NotStarted,
}

/// The shared port's fill of the pipeline store (`vkx.h` 0.20): every stage of the game's shipped
/// pipeline list in `shaders_rpf`, built on `threads` threads (0: the processors less two), with
/// the state from `capture` (path and tag) where it names a program. `limit` > 0: that many stages
/// chosen across sizes. `progress` about once a second. The device must have been started with
/// [`Config::prebuild`].
pub fn prebuild_shipped(
    shaders_rpf: &std::path::Path,
    capture: Option<(&std::path::Path, &str)>,
    threads: u32,
    limit: u32,
    mut progress: impl FnMut(&PrebuildStatus),
) -> Result<(PrebuildEnd, PrebuildStatus), String> {
    let rpf = CString::new(shaders_rpf.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
    let cap = capture
        .map(|(p, t)| {
            Ok::<_, String>((
                CString::new(p.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?,
                CString::new(t).map_err(|e| e.to_string())?,
            ))
        })
        .transpose()?;
    unsafe extern "C" fn trampoline<F: FnMut(&PrebuildStatus)>(
        s: *const PrebuildStatus,
        ctx: *mut c_void,
    ) {
        // SAFETY: `ctx` is the `F` below, alive across `vkx_prebuild_shipped`; the library calls
        // the progress serialised; `s` is valid for the call.
        unsafe { (*ctx.cast::<F>())(&*s) }
    }
    let req = PrebuildRequest {
        struct_size: size_of::<PrebuildRequest>() as u32,
        shaders_rpf: rpf.as_ptr(),
        capture_path: cap.as_ref().map_or(std::ptr::null(), |(p, _)| p.as_ptr()),
        capture_tag: cap.as_ref().map_or(std::ptr::null(), |(_, t)| t.as_ptr()),
        threads,
        limit,
        progress: Some(trampoline::<&mut dyn FnMut(&PrebuildStatus)>),
        ctx: std::ptr::null_mut(),
    };
    let mut f: &mut dyn FnMut(&PrebuildStatus) = &mut progress;
    let req = PrebuildRequest { ctx: (&raw mut f).cast(), ..req };
    // SAFETY: an all-zero `PrebuildStatus` is valid (numbers and a byte array).
    let mut out: PrebuildStatus = unsafe { std::mem::zeroed() };
    out.struct_size = size_of::<PrebuildStatus>() as u32;
    // SAFETY: `req`, the strings and the closure it points at live across the call.
    let end = match unsafe { vkx_prebuild_shipped(&req, &mut out) } {
        0 => PrebuildEnd::Done,
        1 => PrebuildEnd::SomeFailed,
        -2 => PrebuildEnd::NoList,
        _ => PrebuildEnd::NotStarted,
    };
    Ok((end, out))
}

/// The started device, or `None`.
pub fn info() -> Option<Info> {
    let mut r = RawInfo {
        struct_size: size_of::<RawInfo>() as u32,
        vendor_id: 0,
        device_id: 0,
        api_version: 0,
        window_mode: 0,
        native_ray_tracing: 0,
        device_name: [0; 256],
        ngx_sdk: 0,
        ngx_sr: 0,
        ngx_fg: 0,
        ngx_rr: 0,
        map_memory_placed_ext: 0,
        map_memory_placed: 0,
        direct_frame_arena: 0,
    };
    // SAFETY: `r` is a `VkxDeviceInfo` with its size set.
    if unsafe { vkx_device_info(&mut r) } != 0 {
        return None;
    }
    // SAFETY: the library NUL-terminates the name inside the array.
    let name = unsafe { CStr::from_ptr(r.device_name.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    let window = match r.window_mode {
        2 => Window::Hidden,
        3 => Window::Headless,
        _ => Window::Visible,
    };
    Some(Info {
        name,
        vendor_id: r.vendor_id,
        device_id: r.device_id,
        api_version: r.api_version,
        window,
        native_ray_tracing: r.native_ray_tracing != 0,
        ngx_sdk: r.ngx_sdk != 0,
        ngx_sr: (r.ngx_sr != u32::MAX).then_some(r.ngx_sr),
        ngx_fg: (r.ngx_fg != u32::MAX).then_some(r.ngx_fg),
        ngx_rr: (r.ngx_rr != u32::MAX).then_some(r.ngx_rr),
        map_memory_placed_ext: r.map_memory_placed_ext != 0,
        map_memory_placed: r.map_memory_placed != 0,
        direct_frame_arena: r.direct_frame_arena != 0,
    })
}

#[cfg(test)]
mod tests {

    #[test]
    fn anti_lag_pacer_choice_needs_abi_057() {
        for minor in [56, 57] {
            assert_eq!(anti_lag_for(0, minor), 0);
            assert_eq!(anti_lag_for(1, minor), 1);
        }
        assert_eq!(anti_lag_for(2, 56), 0, "an older library reads 2 as off: send on");
        assert_eq!(anti_lag_for(3, 56), 0);
        assert_eq!(anti_lag_for(2, 57), 2);
        assert_eq!(anti_lag_for(3, 57), 3);
        assert_eq!(anti_lag_for(9, 57), 0);
    }

    #[test]
    fn anr_requires_new_abi_valid_multiplier_worker_and_exclusivity() {
        unsafe extern "C" fn worker(_: unsafe extern "C" fn(*mut std::ffi::c_void, *const u64),
            _: *mut std::ffi::c_void, _: unsafe extern "C" fn(*const c_char) -> *mut std::ffi::c_void) -> i32 { -1 }
        let mut cfg = Config::default();
        assert!(check_anr(&cfg, 39).is_ok());
        cfg.anr_generated = 1;
        cfg.motion_fg = true;
        cfg.fsr.version = 3;
        assert!(check_anr(&cfg, 40).is_err());
        cfg.anr_worker = Some(worker);
        assert!(check_anr(&cfg, 39).is_err());
        assert!(check_anr(&cfg, 40).is_ok());
        cfg.anr_generated = 6;
        assert!(check_anr(&cfg, 40).is_err());
        cfg.anr_generated = 5;
        cfg.dlss.fg = 1;
        assert!(check_anr(&cfg, 40).is_err());
        cfg.dlss.fg = 0;
        cfg.prebuild = true;
        assert!(check_anr(&cfg, 40).is_err());
    }

    #[test]
    fn targeted_capture_refuses_a_missing_folder_before_starting_vulkan() {
        for (frame_count, shader_count) in [(1, 0), (0, 1)] {
            let mut cfg = Config::default();
            cfg.diagnostics.frame_count = frame_count;
            cfg.diagnostics.shader_count = shader_count;
            cfg.diagnostics.shader_hashes[0] = 123;
            for dir in [None, Some((std::path::PathBuf::new(), None))] {
                cfg.capture_frames = dir;
                assert!(start(&cfg).unwrap_err().contains("private capture directory"));
            }
        }
    }

    #[test]
    fn a_pipeline_cache_folder_is_claimed_once() {
        let dir = std::env::temp_dir().join(format!("n64-vkx-pc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let sub = dir.join("a/b");
        let (file, held) = claim_pipeline_cache(&sub).unwrap();
        assert_eq!(file, sub.join("vk_pipeline_cache.bin"));
        assert_eq!(held, "driver cache 0.0 MiB, pipeline binaries 0.0 MiB");
        // flock locks belong to the open file: a second claim, even in this process, is refused.
        let again = claim_pipeline_cache(&sub).unwrap_err();
        assert!(again.contains("in use by another vkx run"), "{again}");
        // Another folder is its own.
        std::fs::write(dir.join("c.bin"), [0u8; 1]).unwrap();
        std::fs::create_dir_all(dir.join("c")).unwrap();
        std::fs::write(dir.join("c/pipelines.bin.dat"), vec![0u8; 3 << 20]).unwrap();
        let (_, held) = claim_pipeline_cache(&dir.join("c")).unwrap();
        assert_eq!(held, "driver cache 0.0 MiB, pipeline binaries 3.0 MiB");
        // A folder that cannot be made: an error, not a panic.
        assert!(claim_pipeline_cache(&dir.join("c.bin/x")).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test]
    fn sdl_leaves_the_stop_signals_alone() {
        unsafe extern "C" {
            fn SDL_InitSubSystem(flags: u32) -> bool;
            fn SDL_QuitSubSystem(flags: u32);
        }
        const EVENTS: u32 = 0x4000;
        let handler = |sig| {
            // SAFETY: a query only (null new action).
            let mut old: libc::sigaction = unsafe { std::mem::zeroed() };
            assert_eq!(unsafe { libc::sigaction(sig, std::ptr::null(), &mut old) }, 0);
            old.sa_sigaction
        };
        super::keep_default_stop_signals();
        // SAFETY: the events subsystem needs no display.
        assert!(unsafe { SDL_InitSubSystem(EVENTS) });
        let (term, int) = (handler(libc::SIGTERM), handler(libc::SIGINT));
        unsafe { SDL_QuitSubSystem(EVENTS) };
        assert_eq!(term, libc::SIG_DFL, "SDL caught SIGTERM");
        assert_eq!(int, libc::SIG_DFL, "SDL caught SIGINT");
    }
    use super::*;

    /// The exit test of phase 3: a headless device start on this machine's GPU. Uses the GPU, so it
    /// runs only when asked: `NATIV64_VKX_GPU_TEST=1 cargo test -p nativ64-vkx -- --ignored
    /// headless`. Check that no title run holds the GPU first.
    #[test]
    #[ignore = "uses the GPU: NATIV64_VKX_GPU_TEST=1"]
    fn headless_device_start() {
        if std::env::var_os("NATIV64_VKX_GPU_TEST").is_none() {
            eprintln!("skipped: set NATIV64_VKX_GPU_TEST=1");
            return;
        }
        let _lock = crate::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::memory::start(&crate::memory::Config {
            title_budget: "stock".into(),
            trace_vm: false,
        })
        .unwrap();
        // The memory group bound (against a PE with no code, so no rule binds): vkx_start then
        // wires the slot 2 backing and the game's budgets at the card's.
        let mut pe = vec![0u8; 0x200];
        pe[0..2].copy_from_slice(b"MZ");
        pe[0x3c..0x40].copy_from_slice(&0x40u32.to_le_bytes());
        pe[0x40..0x44].copy_from_slice(b"PE\0\0");
        let bound =
            crate::patches::test_bind(&pe, "stream,memory", crate::patches::Switches::default());
        assert!(bound > 0, "{bound}");
        // The device a run asks for: the launcher's card identity (NATIV64_GPU, e.g. "GeForce RTX
        // 5090" or "Radeon RX 9070" here) through the runner's own mapping (settings::from_env).
        let settings = crate::settings::from_env(|k| std::env::var(k).ok());
        let t0 = std::time::Instant::now();
        start(&Config {
            window: Window::Headless,
            title: "vkx test".into(),
            diagnostics: settings.diagnostics,
            no_batch_shader: settings.no_batch_shader,
            capture_frames: settings.capture.then(|| {
                let dir = std::env::var_os("NATIV64_VKX_TEST_CAPTURE_DIR").expect("provide a fresh test capture directory");
                (dir.into(), settings.capture_watch())
            }),
            ..settings.device_base()
        })
        .unwrap();
        let took = t0.elapsed();
        assert!(started());
        let i = info().unwrap();
        eprintln!(
            "vkx device: {} (vendor {:#06x}, device {:#06x}, Vulkan {}.{}.{}), {:?}, native RT {}, started in {:.0} ms",
            i.name,
            i.vendor_id,
            i.device_id,
            i.api_version >> 22,
            (i.api_version >> 12) & 0x3ff,
            i.api_version & 0xfff,
            i.window,
            i.native_ray_tracing,
            took.as_secs_f64() * 1e3
        );
        assert_eq!(i.window, Window::Headless);
        if let Some(want) = settings.device_name.as_deref() {
            assert!(i.name.contains(want), "asked for {want}, got {}", i.name);
        }
        if let Ok(v) = std::env::var("NATIV64_VKX_EXPECT_VENDOR") {
            assert_eq!(format!("{:#06x}", i.vendor_id), v, "{}", i.name);
        }
        eprintln!(
            "vkx placed maps: VK_EXT_map_memory_placed {}, memoryMapPlaced {}, direct frame arena usable {}",
            i.map_memory_placed_ext, i.map_memory_placed, i.direct_frame_arena
        );
        // The memory group's wiring (their main's): slot 2 demand-backed by default, the game's
        // budgets at the card's, the live controller off (no live budget rule was written).
        let (page_pool, slot2, live) = crate::patches::test_memory_wiring();
        eprintln!(
            "vkx memory wiring: page pool {} MiB, slot 2 demand-backed {slot2}, live budgets {live}",
            page_pool >> 20
        );
        assert!(slot2 && !live && page_pool > 0);
        eprintln!(
            "vkx NGX: SDK {}, DLSS SR {:?}, FG {:?}, RR {:?} (0 supported; no NGX init, no feature); models {:?}",
            i.ngx_sdk,
            i.ngx_sr,
            i.ngx_fg,
            i.ngx_rr,
            dlss_model_dir()
        );
        if std::env::var_os("NATIV64_VKX_EXPECT_NGX").is_some() {
            assert!(i.ngx_sdk, "built without the NGX SDK");
            assert_eq!(i.ngx_sr, Some(0), "DLSS SR");
        }
        assert!(!i.name.is_empty());
        assert!(
            i.api_version >> 22 >= 1 && ((i.api_version >> 12) & 0x3ff) >= 3,
            "Vulkan 1.3 or later"
        );
        // DLSS-NR without nvngx_dlssnr.dll: a clean refusal that names the file (and is logged).
        unsafe extern "C" {
            fn vkx_dlss_nr_probe(dll_path: *const c_char, why: *mut c_char, why_len: u64) -> i32;
        }
        let mut why = [0 as c_char; 512];
        // SAFETY: an empty path (their search) and a buffer of the stated size.
        let r = unsafe { vkx_dlss_nr_probe(c"".as_ptr(), why.as_mut_ptr(), why.len() as u64) };
        // SAFETY: the library NUL-terminates `why`.
        let why = unsafe { CStr::from_ptr(why.as_ptr()) }.to_string_lossy();
        eprintln!("vkx DLSS-NR: {r} ({why})");
        assert_eq!(r, 0, "no nvngx_dlssnr.dll on this machine");
        assert!(why.contains("nvngx_dlssnr.dll not found"), "{why}");
        // The device exists for the title: its import answers.
        assert!(crate::lookup("d3d12_xs.dll", "D3D12XboxCreateDevice").is_some());
        let line = translator_line().unwrap();
        eprintln!("vkx translator: {line}");
        assert!(line.starts_with("[translator]"), "{line}");
        // Real programs of the title's shader packages, when given (vkx_census --only LIST --dump DIR):
        // each is translated by the run provider and its pipeline compiled by the driver.
        if let Some(dir) = std::env::var_os("NATIV64_VKX_TEST_PROGRAMS") {
            let mut files: Vec<_> = std::fs::read_dir(&dir)
                .unwrap()
                .map(|e| e.unwrap().path())
                .filter(|p| p.extension().is_some_and(|e| e == "dxbc"))
                .collect();
            files.sort();
            let (mut built, mut refused) = (0, Vec::new());
            let t = std::time::Instant::now();
            for f in &files {
                let bytes = std::fs::read(f).unwrap();
                let a = std::time::Instant::now();
                match prebuild_compute(&bytes) {
                    Ok(()) => {
                        built += 1;
                        eprintln!(
                            "  built {} ({} bytes) in {:.0} ms",
                            f.file_stem().unwrap().to_string_lossy(),
                            bytes.len(),
                            a.elapsed().as_secs_f64() * 1e3
                        );
                    }
                    Err(why) => {
                        eprintln!(
                            "  refused {}: {why}",
                            f.file_stem().unwrap().to_string_lossy()
                        );
                        refused.push(why);
                    }
                }
            }
            eprintln!(
                "vkx pipelines: {built} built, {} refused, of {} programs, in {:.1} s",
                refused.len(),
                files.len(),
                t.elapsed().as_secs_f64()
            );
            assert!(!files.is_empty(), "no .dxbc in {dir:?}");
            assert!(built >= 1, "no pipeline built: {refused:?}");
        }
        // The storage bridge with the device: page writes lease through the GPU memory side's
        // resolver and are reported filled; a host write into title memory is bracketed.
        {
            type VirtualAlloc = unsafe extern "win64" fn(usize, u64, u32, u64, u32) -> *mut u8;
            type AllocPhys = unsafe extern "win64" fn(u64, *mut u64, *mut u64) -> i32;
            type MapPhys = unsafe extern "win64" fn(*mut u8, u64, *const u64) -> *mut u8;
            let imp = |n: &str| crate::lookup("xmem.dll", n).unwrap().addr as usize;
            let before = crate::storage::stats();
            // SAFETY: the title's arguments for a CPU view of physical pages; released with the process.
            unsafe {
                let valloc: VirtualAlloc = std::mem::transmute(imp("XMemVirtualAlloc"));
                let aphys: AllocPhys = std::mem::transmute(imp("XMemAllocatePhysicalPages"));
                let mphys: MapPhys = std::mem::transmute(imp("XMemMapPhysicalPages"));
                let view = valloc(0, 0x20000, 0x2040_2000, 0x21, 0x4);
                let mut frames = [0u64; 2];
                let mut n = 2u64;
                assert_ne!(aphys(0x180, &mut n, frames.as_mut_ptr()), 0);
                assert_eq!(mphys(view, 2, frames.as_ptr()), view);
                let data: Vec<u8> = (0..0x10100u32).map(|i| (i % 251) as u8).collect();
                let pages = [frames[0] as usize, frames[1] as usize];
                crate::storage::write(&pages, 0x400, &data, None).unwrap();
                assert!(std::slice::from_raw_parts(view.add(0x400), data.len()) == data.as_slice());
                crate::storage::kernel_write(view as usize, 64, false);
                view.write(1);
                crate::storage::kernel_write(view as usize, 64, true);
            }
            let after = crate::storage::stats();
            eprintln!("vkx storage with the device: {after:?}");
            assert_eq!(
                after.via_gpu_memory - before.via_gpu_memory,
                1,
                "not leased through GPU memory"
            );
            assert_eq!(after.pages_written - before.pages_written, 2);
            assert_eq!(after.host_writes - before.host_writes, 1);
        }
        // A second start changes nothing.
        start(&Config {
            window: Window::Headless,
            ..Config::default()
        })
        .unwrap();
        assert_eq!(info().unwrap(), i);
        stop();
        assert!(!started());
        assert!(info().is_none());
    }

    /// Issue #3's run log facts on a real window: the window SDL gave (driver, fullscreen, screen),
    /// each swapchain, and the picture sample of what vkx hands to the display. Opens a window and
    /// uses the GPU, so it runs only in a private compositor and only when asked:
    /// `NATIV64_VKX_WINDOW_TEST=1` (`NATIV64_VKX_WINDOW_TEST_FULLSCREEN=1` for fullscreen), with
    /// `WAYLAND_DISPLAY` or `DISPLAY` naming that compositor, never the desktop.
    #[test]
    #[ignore = "opens a window and uses the GPU: NATIV64_VKX_WINDOW_TEST=1 in a private compositor"]
    fn window_present_diagnostics() {
        if std::env::var_os("NATIV64_VKX_WINDOW_TEST").is_none() {
            eprintln!("skipped: set NATIV64_VKX_WINDOW_TEST=1");
            return;
        }
        let _lock = crate::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let fullscreen = std::env::var("NATIV64_VKX_WINDOW_TEST_FULLSCREEN").as_deref() == Ok("1");
        // vkx's event lines go to descriptor 2 without a run folder: keep them in a file to read.
        let log = std::env::temp_dir().join(format!("vkx-window-test-{}.log", std::process::id()));
        let file = std::fs::File::create(&log).unwrap();
        // SAFETY: plain descriptor duplication; descriptor 2 is restored before the test ends.
        let saved = unsafe { libc::dup(2) };
        assert!(saved >= 0);
        // SAFETY: as above.
        assert_eq!(unsafe { libc::dup2(std::os::fd::AsRawFd::as_raw_fd(&file), 2) }, 2);
        crate::memory::start(&crate::memory::Config {
            title_budget: "stock".into(),
            trace_vm: false,
        })
        .unwrap();
        let mut pe = vec![0u8; 0x200];
        pe[0..2].copy_from_slice(b"MZ");
        pe[0x3c..0x40].copy_from_slice(&0x40u32.to_le_bytes());
        pe[0x40..0x44].copy_from_slice(b"PE\0\0");
        assert!(crate::patches::test_bind(&pe, "stream,memory", crate::patches::Switches::default()) > 0);
        let settings = crate::settings::from_env(|k| std::env::var(k).ok());
        start(&Config {
            window: Window::Visible,
            width: 1280,
            height: 720,
            title: "vkx window test".into(),
            device_name: settings.device_name.clone(),
            fullscreen,
            output: settings.output.clone(),
            // The full overlay at the top left, where the sample grid's first cell lies.
            hud: Hud { level: 3, corner: 0, transparency: 10, compile_notice: true },
            ..Config::default()
        })
        .unwrap();
        unsafe extern "C" {
            fn vkx_hud_test_present(frames: u32, width: u32, height: u32) -> i32;
            fn vkx_window_test_hidden(hidden: i32) -> i32;
        }
        // 70 shown, 70 hidden, 70 shown: samples at 1 and 61 (shown), 121 (hidden) and 181 (shown
        // again), each read when its display slot comes round.
        // SAFETY: vkx is started; each call makes and releases its own image.
        let presented = unsafe {
            let mut n = vkx_hud_test_present(70, 1280, 720);
            assert_eq!(vkx_window_test_hidden(1), 0);
            n += vkx_hud_test_present(70, 1280, 720);
            assert_eq!(vkx_window_test_hidden(0), 0);
            n + vkx_hud_test_present(70, 1280, 720)
        };
        stop();
        // SAFETY: restores the saved descriptor 2.
        unsafe {
            libc::dup2(saved, 2);
            libc::close(saved);
        }
        let text = std::fs::read_to_string(&log).unwrap();
        let _ = std::fs::remove_file(&log);
        let ours: Vec<&str> = text
            .lines()
            .filter(|l| ["gfx.window_state", "gpu.swapchain", "gpu.present_picture", "gpu.present_skipped"]
                .iter()
                .any(|e| l.contains(e)))
            .collect();
        for l in &ours {
            eprintln!("{l}");
        }
        // Every frame presented, hidden or not: no acquire that timed out waiting for an image vkx
        // itself held (each cost a second and failed its frame before the release wait).
        assert_eq!(presented, 210, "{text}");
        assert!(!text.contains("gpu.vulkan_error"), "{text}");
        let created: Vec<_> = ours.iter().filter(|l| l.contains("what=created")).collect();
        assert_eq!(created.len(), 1, "one creation line");
        assert!(created[0].contains(&format!("fullscreen_asked={}", u32::from(fullscreen))), "{}", created[0]);
        assert!(created[0].contains(" driver=") && created[0].contains(" sdl=3."), "{}", created[0]);
        if fullscreen {
            assert!(created[0].contains(" fullscreen=1"), "the compositor granted fullscreen: {}", created[0]);
        }
        assert!(
            ours.iter().any(|l| l.contains("gpu.swapchain") && l.contains(" extent=")),
            "a swapchain line"
        );
        let samples: Vec<_> = ours.iter().filter(|l| l.contains("gpu.present_picture")).collect();
        assert!(samples.len() >= 4, "picture samples: {samples:?}");
        // The overlay is drawn over a black picture: some samples lit, most black.
        assert!(
            samples.iter().all(|l| l.contains("lit=") && !l.contains("lit=64/64")),
            "{samples:?}"
        );
        // The hidden stretch: its frames were accepted but never presented, and the log says so.
        let skipped: Vec<_> = ours.iter().filter(|l| l.contains("gpu.present_skipped")).collect();
        assert!(
            skipped.iter().any(|l| l.contains("state=start reason=hidden_window")),
            "{skipped:?}"
        );
        assert!(
            skipped.iter().any(|l| l.contains("state=end reason=hidden_window skipped=70 ")),
            "{skipped:?}"
        );
        assert!(
            samples.iter().any(|l| l.contains("frame=121 ") && l.contains("skipping=hidden_window")),
            "the sample taken while hidden says so: {samples:?}"
        );
        assert!(
            samples.iter().any(|l| l.contains("frame=181 ") && l.contains("skipping=none")),
            "{samples:?}"
        );
    }
}
