//! A vkx run's settings come from nativ64's launcher alone: its environment (the launcher's
//! switches.toml, composed into the run's environment) becomes the device's start config and the
//! observation rules' switches here. vkx's own `GFX_*` environment stays unread (`read_env` off);
//! vkx's compiled-in defaults apply only where nativ64 has no setting.
//!
//! What maps (the launcher's variable, then vkx's counterpart):
//! - `NATIV64_VKX_UPSCALER` `dlss` with `NATIV64_VKX_UPSCALER_SCALE`: DLSS super resolution, its mode from the
//!   scale (1 DLAA, 2/3 quality, 0.58 balanced, 0.5 performance, 1/3 ultra performance; the
//!   nearest mode for another number; quality when unset). `off` uses the game upscaler.
//!   `fsr` selects FidelityFX 3.1, `fsr4` prefers the FSR 4 sidecar with 3.1 fallback.
//! - `NATIV64_VKX_DLSS_PRESET`: the render preset (A..O are NGX's 1..15, `0` NGX's default). Unset: E
//!   below 100% (steadier foliage), NGX's default at DLAA.
//! - `NATIV64_VKX_DLSS_PATH`: the NGX model folder ([`crate::device::dlss_model_dir`] reads it).
//! - `NATIV64_VKX_RESOLUTION`: the native display mode at that size (the display-size rules), and at an
//!   ultrawide size the ultrawide layout. `NATIV64_VKX_HUD_PLACEMENT` `auto` (and unset) puts the
//!   HUD at the screen edges there (vkx.h 0.44, with the interface plane: the plane takes the
//!   display's shape at 4K height and the title anchors the HUD to the picture's edges), `centered`
//!   keeps it in 16:9, `screen edges` asks for the edges explicitly.
//! - `NATIV64_WINDOW` and `NATIV64_WINDOW_SIZE`: fullscreen, or the window's size.
//! - `NATIV64_OUTPUT`: the screen to open on by connector name, full screen there (over both).
//! - `NATIV64_GPU`: the Vulkan device to run on (a part of its name: the launcher's card identity).
//! - vkx's own, `NATIV64_VKX_*` (the launcher's "vkx" section): the graphics
//!   preset, DLSS frame generation, ray reconstruction, neural rendering and its DLL, the GPU
//!   memory checking mode.
//! - `NATIV64_VKX_PIPELINE_CACHE`: the folder of vkx's pipeline caches (the driver's
//!   `vk_pipeline_cache.bin`, the pipeline binaries `pipelines.bin.*`, `samplers.bin`); `off`
//!   for none. Unset: `$XDG_CACHE_HOME/nativ64/vkx-pipelines`, else `~/.cache/nativ64/vkx-pipelines`.
//!
//! - `NATIV64_VKX_FRAME_RATE`: their `--fps-limit` (vkx.h 0.17): the preset's frame-rate limit, Reflex's
//!   pacing interval without frame generation, and above 30 their timing rules (the game clock's
//!   carried milliseconds, the motion, AI, rope, water and GI steps that follow time).
//! - `NATIV64_VKX_FOV`, `NATIV64_VKX_FOV_SCALE`: their `--fov`, `--fov-scale` (the camera hook).
//!   The camera hook is on with the ultrawide layout, a FOV setting, DLSS ray reconstruction or
//!   frame generation, as their main decides.
//! - The game's own settings on top of the preset ([`PRESET_FIELDS`], `NATIV64_VKX_GI_QUALITY` ...
//!   `NATIV64_VKX_LOD_SCALE`): their `--gi-quality` ... `--lod-scale`.
//!
//! - `NATIV64_VKX_HUD` (`off`, `fps`, `bar`, `frame`, `full`) and `NATIV64_VKX_HUD_CORNER`
//!   (`top-left` ...): the performance overlay's level at the start and its corner (vkx.h 0.19;
//!   `bar`, a strip across the top whatever the corner, is 0.51); F9 on the window steps the
//!   level in that order. `NATIV64_VKX_BUILD_NOTICE` `off`: no "Building shaders"
//!   line while the driver compiles (on by default).
//!
//! No counterpart (larp's only): `LARP_SHARPENING` (DLSS has no sharpening; the game's own
//! sharpen is `NATIV64_VKX_SHARPEN`), `LARP_NATIVE_RENDER` (vkx's native display mode renders
//! natively whenever it has a size), `LARP_HUD_SCALE`, `LARP_FRAME_GENERATION` and
//! `LARP_FRAME_GENERATOR` (larp's MVFG; vkx has separate DLSS and motion generation controls).
//! `NATIV64_VKX_REFLEX` controls the NVIDIA driver mode. Keep the frame marker rule even
//! with Reflex off: the same hook drives the host frame cap without the driver.

use crate::device::{BREADCRUMB_MODES, Dlss, HDR_MODES, HUD_CORNERS, HUD_CYCLE, HUD_LEVELS, Hud, VSYNC_MODES};
use crate::patches::Switches;
use std::ffi::{CString, c_char};

/// What a vkx run takes from the launcher's settings.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Settings {
    pub device_name: Option<String>,
    pub fullscreen: bool,
    /// The screen to open on, full screen, by connector name (`HDMI-A-1`).
    pub output: Option<String>,
    /// The window's size (0: vkx's 1280 x 720).
    pub width: u32,
    pub height: u32,
    pub dlss: Dlss,
    pub fsr: crate::device::Fsr,
    pub reflex: u32,
    /// vkx.h VKX_ANTI_LAG_*: 0 on (vkx picks: its own pacer on RADV), 1 off, 2 the driver's, 3 vkx's pacer.
    pub anti_lag: u32,
    pub motion_fg: bool,
    pub anr_generated: u32,
    pub amd_fg: bool,
    pub radeon_fg_dir: Option<std::path::PathBuf>,
    pub xefg: Option<std::path::PathBuf>,
    pub fg_pacing: bool,
    pub custom_compute_only: bool,
    pub rt_pool_lookback: u32,
    /// NATIV64_VKX_RT_POOL_NO_ALIAS=index:A-B, phase:A-B, buffers or images: vkx.h 0.43 rt_pool_isolate.
    pub rt_pool_isolate: u32,
    pub profile_lazy: bool,
    pub no_batch_shader: u64,
    pub nvperf: Option<String>,
    pub nvperf_metrics: Option<String>,
    /// DLSS gets the colour from before the transparent pass (smoke, dust, glass) and a
    /// reactive mask made from the difference (`NATIV64_VKX_DLSS_RR_PRETRANSP`; needs DLSS).
    pub rr_pretransp: bool,
    pub display: Option<(u32, u32)>,
    pub ultrawide: bool,
    /// Request a separate 4K interface plane at other output sizes.
    pub interface_plane: bool,
    /// The HUD at the screen edges on an ultrawide output (`NATIV64_VKX_HUD_PLACEMENT`).
    pub hud_edges: bool,
    pub graphics_preset: Option<String>,
    pub disabled_effects: crate::effects::Disabled,
    pub checking: bool,
    /// GPU hang trace detail, in [`BREADCRUMB_MODES`] order.
    pub breadcrumbs: u32,
    /// F7 takes two frames' passes into a capture folder, the draws under the screen's centre one
    /// by one (`NATIV64_VKX_CAPTURE`, vkx.h 0.26).
    pub capture: bool,
    /// `NATIV64_VKX_CAPTURE_WATCH` (`x,y[:r[,ry]]` in display pixels): where F7's patch is
    /// read instead of the centre. None: the centre.
    pub capture_watch_at: Option<String>,
    /// Recording and capture are Play-only. Prepare shares shader instrumentation.
    pub diagnostics: crate::device::Diagnostics,
    /// The shared port's built shaders (`<hash>.spv` and `.desc`, phase 2's override builder);
    /// None: every program goes through the translator.
    pub shader_overrides: Option<std::path::PathBuf>,
    /// The folder of vkx's pipeline caches ([`crate::device::claim_pipeline_cache`]); None: no
    /// cache, every pipeline built again at each start.
    pub pipeline_cache: Option<std::path::PathBuf>,
    /// The frame-rate limit (`NATIV64_VKX_FRAME_RATE`; 0: the game's own pacing).
    pub fps_limit: u32,
    /// The camera's vertical FOV in degrees (`NATIV64_VKX_FOV`; 0: the game's) and its
    /// multiplier in percent (`NATIV64_VKX_FOV_SCALE`; 0 or 100: unchanged).
    pub fov_deg: i32,
    pub minimap_zoom: u8,
    pub fov_scale_pct: i32,
    /// The game's own settings on top of the preset ([`PRESET_FIELDS`]), in that order.
    pub preset_fields: Vec<(&'static str, String)>,
    /// The performance overlay and the shader-building line.
    pub hud: Hud,
    /// HDR10 output (`NATIV64_VKX_HDR`), an index of [`HDR_MODES`]: vkx.h's `VKX_HDR_*`.
    pub hdr: u32,
    /// Swapchain present mode (`NATIV64_VKX_VSYNC`), an index of [`VSYNC_MODES`]: vkx.h's `VKX_VSYNC_*`.
    pub vsync: u32,
    /// What did not map, said once per run.
    pub notes: Vec<String>,
    /// The card policy rules applied to this run (`card_policy::line`), logged at start.
    pub card_policy: Vec<String>,
}

/// The game's settings a vkx run can set on top of its preset: (vkx's key, the launcher's
/// variable, the values it takes besides `preset`). Their `--gi-quality` ... `--lod-scale`.
pub const PRESET_FIELDS: [(&str, &str, &[&str]); 20] = {
    const LEVELS: &[&str] = &["low", "medium", "high", "ultra"];
    const ON_OFF: &[&str] = &["off", "on"];
    [
        ("gi_quality", "NATIV64_VKX_GI_QUALITY", LEVELS),
        ("shadow_quality", "NATIV64_VKX_SHADOW_QUALITY", LEVELS),
        ("rt_shadows", "NATIV64_VKX_RT_SHADOWS", &["off", "medium", "high", "ultra"]),
        ("reflection_quality", "NATIV64_VKX_REFLECTION_QUALITY", LEVELS),
        ("hair_quality", "NATIV64_VKX_HAIR_QUALITY", LEVELS),
        ("tessellation", "NATIV64_VKX_TESSELLATION", LEVELS),
        ("volumetrics_quality", "NATIV64_VKX_VOLUMETRICS_QUALITY", LEVELS),
        ("bvh_quality", "NATIV64_VKX_BVH_QUALITY", LEVELS),
        ("texture_quality", "NATIV64_VKX_TEXTURE_QUALITY", LEVELS),
        ("terrain_quality", "NATIV64_VKX_TERRAIN_QUALITY", LEVELS),
        ("tree_quality", "NATIV64_VKX_TREE_QUALITY", LEVELS),
        ("grass_quality", "NATIV64_VKX_GRASS_QUALITY", LEVELS),
        ("water_quality", "NATIV64_VKX_WATER_QUALITY", LEVELS),
        ("particle_quality", "NATIV64_VKX_PARTICLE_QUALITY", LEVELS),
        ("population_density", "NATIV64_VKX_POPULATION_DENSITY", LEVELS),
        ("ai_quality", "NATIV64_VKX_AI_QUALITY", LEVELS),
        ("physics_quality", "NATIV64_VKX_PHYSICS_QUALITY", LEVELS),
        ("motion_blur", "NATIV64_VKX_MOTION_BLUR", ON_OFF),
        ("sharpen", "NATIV64_VKX_SHARPEN", ON_OFF),
        ("lod_scale", "NATIV64_VKX_LOD_SCALE", &[]),
    ]
};

/// A whole number in `lo..=hi` from a setting; None (and a note) for anything else.
fn number_in(get: &impl Fn(&str) -> Option<String>, var: &str, lo: i64, hi: i64, notes: &mut Vec<String>) -> Option<i64> {
    let v = get(var)?;
    let v = v.trim();
    if v.is_empty() {
        return None;
    }
    match v.trim_end_matches('%').parse::<i64>() {
        Ok(n) if (lo..=hi).contains(&n) => Some(n),
        _ => {
            notes.push(format!("{var}={v}: not a whole number from {lo} to {hi}; left at the game's"));
            None
        }
    }
}

fn size(v: &str) -> Option<(u32, u32)> {
    let (w, h) = v.trim().split_once('x')?;
    Some((w.parse().ok()?, h.parse().ok()?))
}

/// DLSS super resolution's mode for an upscaler scale (`NATIV64_VKX_UPSCALER_SCALE`).
fn sr_mode(scale: Option<&str>) -> (u32, Option<String>) {
    let Some(s) = scale.filter(|s| !s.is_empty()) else {
        return (2, None);
    };
    let Ok(f) = s.parse::<f64>() else {
        return (
            2,
            Some(format!(
                "NATIV64_VKX_UPSCALER_SCALE={s} is not a number: DLSS quality"
            )),
        );
    };
    // (scale, mode): DLAA, quality, balanced, performance, ultra performance.
    const MODES: [(f64, u32, &str); 5] = [
        (1.0, 1, "DLAA"),
        (2.0 / 3.0, 2, "quality"),
        (0.58, 3, "balanced"),
        (0.5, 4, "performance"),
        (1.0 / 3.0, 5, "ultra performance"),
    ];
    let (at, mode, name) = MODES
        .iter()
        .min_by(|a, b| (a.0 - f).abs().total_cmp(&(b.0 - f).abs()))
        .copied()
        .unwrap();
    let note = ((at - f).abs() > 0.01)
        .then(|| format!("NATIV64_VKX_UPSCALER_SCALE={s}: DLSS {name}, the nearest mode vkx has"));
    (mode, note)
}

/// NGX's preset E, the default when DLSS renders below the output size (see `from_env_at`).
const DEFAULT_SR_PRESET_BELOW_NATIVE: u32 = 5;

fn preset(v: Option<&str>) -> u32 {
    match v.map(str::trim) {
        Some(p) if p.len() == 1 && ('A'..='O').contains(&p.chars().next().unwrap()) => {
            u32::from(p.as_bytes()[0] - b'A') + 1
        }
        _ => 0,
    }
}

pub fn xefg_dir(exe: Option<&std::path::Path>, get: &impl Fn(&str) -> Option<String>) -> Option<std::path::PathBuf> {
    let candidates = if let Some(dir) = get("NATIV64_VKX_XEFG_DIR").filter(|p| !p.is_empty()) {
        vec![std::path::PathBuf::from(dir)]
    } else { crate::trust::package_candidates(exe, get, "xefg") };
    candidates.into_iter().find(|p| p.is_absolute() && p.join("libxess_fg.dll").is_file() && p.join("xefg-vulkan.bin").is_file())
}

pub fn xess_path(exe: Option<&std::path::Path>, get: &impl Fn(&str) -> Option<String>) -> Option<std::path::PathBuf> {
    if let Some(p) = get("NATIV64_VKX_XESS_DLL").filter(|p| !p.is_empty()) {
        let file = std::path::PathBuf::from(p);
        return (file.is_absolute() && file.is_file()).then_some(file);
    }
    crate::trust::package_candidates(exe, get, "xess").into_iter().map(|p| p.join("libxess.dll")).find(|p| p.is_file())
}

// A native third-party engine must be explicitly selected. Never search cwd.
pub fn radeon_fg_path(get: &impl Fn(&str) -> Option<String>) -> Option<std::path::PathBuf> {
    let folder = std::path::PathBuf::from(get("NATIV64_VKX_RADEON_FG_DIR")?);
    if !folder.is_absolute() { return None; }
    let folder = folder.canonicalize().ok()?;
    let matrix = folder.join("cache/setup-done.txt").is_file();
    let scalar = folder.join("cache/scalar/setup-done.txt").is_file();
    ((matrix || scalar) && ["libnvidia-ngx-dlssg.so", "libnvidia-ml.so.1", "nvxrt/nvxrt_layer.json",
       "nvxrt/libVkLayer_nvxrt.so"].iter().all(|p| folder.join(p).is_file())).then_some(folder)
}

pub fn d4r_path(get: &impl Fn(&str) -> Option<String>) -> Option<std::path::PathBuf> {
    let folder = std::path::PathBuf::from(get("NATIV64_VKX_D4R_DIR")?);
    (folder.is_absolute() && ["libd4r_engine.so", "m/model.json", "m-ldr/model.json"].iter()
        .all(|p| folder.join(p).is_file())).then_some(folder)
}

fn ultrawide_size((w, h): (u32, u32)) -> bool {
    // Wider than 16:9 by a margin (their is_ultrawide_resolution decides at placement too), or taller: 3:2 and 16:10
    // (vkx's is_native_tall).
    tall_size((w, h)) || wide_size((w, h))
}

/// 3:2 or 16:10, 1280 to 3840 wide with an even height: the title's aspect and full-height layout come from vkx.
fn tall_size((w, h): (u32, u32)) -> bool {
    (1280..=3840).contains(&w) && w % 2 == 0 && h % 2 == 0
        && (u64::from(w) * 2 == u64::from(h) * 3 || u64::from(w) * 10 == u64::from(h) * 16)
}

/// Wider than 16:9 by a margin: the ultrawide sizes but 3:2, where the HUD can go to the edges.
fn wide_size((w, h): (u32, u32)) -> bool {
    u64::from(w) * 9 > u64::from(h) * 16 + u64::from(h)
}

// Numeric 1 is heaps alone, not an alias for the full mask. The reported
// workaround resets pushes *after* binding. Keep that timing a separate control.
const DRAW_GROUPS: u32 = 0x7ff;
const LATE_RESET: u32 = 0x800;
const NO_COMPUTE_BATCH: u32 = 0x1000;
const INDIRECT_SENTINEL: u32 = 0x2000;
const INDIRECT_GUARD: u32 = 0x4000;
const DESCRIPTOR_GUARD: u32 = 0x8000;
const HEAP_WATCH: u32 = 0x10000;
const NO_UPDATE_COMPACTION: u32 = 0x20000;
const LOOP_GUARD: u32 = 0x40000;
const SAMPLER_FAULTS: u32 = 0x80000;
const PERFORMANCE_HISTORY: u32 = 0x100000;
// ABI 0.38 RTX 30/40 push probes. Compute re-emit also disables compute batching in vkx.
const COMPUTE_REEMIT: u32 = 0x200000;
const NULL_TABLE_GUARD: u32 = 0x400000;
const NV_DIAGNOSTICS: u32 = 0x800000;
const PUSH_HISTORY: u32 = 0x1000000;
// vkd3d-proton paths: descriptor buffers, dxil-spirv control-flow shape, no raw access chains, and the two
// state probes above. It changes translations, so Prepare must build with it too.
const PROVEN_PATHS: u32 = 0x2000000;
/// vkx.h 0.41 bit 26, a diagnosis: the render-target pool shares no memory between targets.
const RT_POOL_NO_ALIAS: u32 = 0x4000000;
/// vkx.h 0.42 bit 27, a diagnosis: with checking, log every pooled target read after another target
/// overwrote its bytes (reader and writer named) and keep running.
const POOL_HAZARDS: u32 = 0x8000000;
const PUSH_PROBES: u32 = COMPUTE_REEMIT | NULL_TABLE_GUARD | NV_DIAGNOSTICS | PUSH_HISTORY | PROVEN_PATHS;
const SHADER_PROBES: u32 = DESCRIPTOR_GUARD | HEAP_WATCH | LOOP_GUARD | SAMPLER_FAULTS;

/// The vkx.h 0.43 rt_pool_isolate word: kind in bits 0..3, low 4..15, high 16..27 (inclusive), tag 0xA in 28..31.
fn rt_pool_isolate(value: &str) -> Option<u32> {
    let word = |kind: u32, lo: u32, hi: u32| (0xA << 28) | (hi << 16) | (lo << 4) | kind;
    let number = |t: &str| match t.trim().strip_prefix("0x") {
        Some(h) => u32::from_str_radix(h, 16).ok(),
        None => t.trim().parse::<u32>().ok(),
    }.filter(|n| *n <= 0xfff);
    match value {
        "buffers" => return Some(word(3, 0, 0)),
        "images" => return Some(word(4, 0, 0)),
        _ => {}
    }
    let (kind, range) = value.split_once(':')?;
    let kind = match kind { "index" => 1, "phase" => 2, _ => return None };
    let (a, b) = range.split_once('-').unwrap_or((range, range));
    let (lo, hi) = (number(a)?, number(b)?);
    (lo <= hi).then(|| word(kind, lo, hi))
}

fn reemit_mask(value: &str) -> Option<u32> {
    match value.trim() {
        "off" | "" => Some(0),
        "all" => Some(DRAW_GROUPS),
        "reported" => Some(DRAW_GROUPS | LATE_RESET),
        s => {
            let n = match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
                Some(hex) => u32::from_str_radix(hex, 16).ok()?,
                None => s.parse::<u32>().ok()?,
            };
            (n <= DRAW_GROUPS).then_some(n)
        }
    }
}

// A single bounded range. Never interpret a bad hash list as a request for all programs.
fn capture_options(get: &impl Fn(&str) -> Option<String>, d: &mut crate::device::Diagnostics) -> Result<(), &'static str> {
    if let Some(hashes) = get("NATIV64_VKX_CAPTURE_SHADERS") {
        for item in hashes.split(',') {
            let item = item.trim();
            let text = item.strip_prefix("0x").unwrap_or(item);
            let err = "NATIV64_VKX_CAPTURE_SHADERS needs 1 to 8 distinct nonzero hex hashes";
            if text.len() > 16 || !text.bytes().all(|c| c.is_ascii_hexdigit()) { return Err(err); }
            let h = u64::from_str_radix(text, 16).map_err(|_| err)?;
            if d.shader_hashes.contains(&h) { return Err(err); }
            *d.shader_hashes.get_mut(d.shader_count as usize).ok_or(err)? = h;
            d.shader_count += 1;
        }
        d.packet_limit = match get("NATIV64_VKX_CAPTURE_LIMIT") {
            Some(v) => v.trim().parse::<u32>().ok().filter(|n| (1..=4).contains(n))
                .ok_or("NATIV64_VKX_CAPTURE_LIMIT needs 1 to 4 packets per shader")?,
            None => 1,
        };
    } else if get("NATIV64_VKX_CAPTURE_LIMIT").is_some() {
        return Err("NATIV64_VKX_CAPTURE_LIMIT needs NATIV64_VKX_CAPTURE_SHADERS");
    }
    if let Some(spec) = get("NATIV64_VKX_CAPTURE_FRAMES") {
        let spec = spec.trim();
        let range = spec.strip_prefix("busy+").unwrap_or(spec);
        let (a, b) = range.split_once('-').unwrap_or((range, range));
        let err = "NATIV64_VKX_CAPTURE_FRAMES needs N, N-M or busy+N-M (max 60 frames or 900 for packets)";
        let number = |s: &str| s.parse::<u32>().ok().filter(|_| s.bytes().all(|c| c.is_ascii_digit())).ok_or(err);
        d.first_frame = number(a)?;
        let max = if d.shader_count == 0 { 60 } else { 900 };
        d.frame_count = number(b)?.checked_sub(d.first_frame).filter(|n| *n < max).ok_or(err)? + 1;
        d.busy_relative = u32::from(range != spec);
    }
    Ok(())
}

/// The settings of a vkx run from the environment the launcher composed.
/// The six geometry-pass mesh programs King Crimson splits (its Milestone 5A profile).
pub const SPLIT_GEOMETRY_PROGRAMS: &str =
    "9850742f2b707c25,e15e21a769835fc2,8b3f0a4d0ba6f64a,35d4ee0de9e180f4,cf96174e8c118da2,8d9ab5b4a5d093f7";

/// vkx's performance profile from King Crimson (dfmbrollins/king-crimson-nativ64), as the `GFX_*`
/// variables its code reads directly at start. The runner sets each before any thread starts,
/// unless the environment already has it.
/// - `NATIV64_VKX_SPLIT_GEOMETRY` (`auto` default, `on`, `off`): split geometry for the six
///   programs above, zero-cut. Its program lists (`storefree.txt`, `nobufwrite.txt`) come from
///   `NATIV64_VKX_SPLIT_LISTS` (a folder), else a `split-geometry` folder beside the custom shader
///   folder (`lib/vkx-shaders` and `lib/split-geometry`). The lists are optional: vkx learns what
///   each program writes from the SPIR-V it runs and keeps that beside the pipeline store
///   (`program_writes.txt`, per translator), so the first run after a translator change splits
///   little and later runs most. Lists, when given, only make that stricter. Auto and On split;
///   Off does not.
/// - `NATIV64_VKX_RT_POOL_UNALIAS` (`auto` default, `on`, `off`): the RT pool's backward windows.
///   Auto is passed on and vkx decides by the card's video memory (on from 15 GiB).
/// - `NATIV64_VKX_DLSS_COMPUTE` (`off` default, `on`): DLSS on the compute queue with the next
///   frame's work in its hole; only without DLSS frame generation, whose copies it would race.
/// - `NATIV64_VKX_TEXTURE_LOD_BIAS` (`off` default, `auto`, or a number): added to the mip bias
///   of the title's samplers that have mipmaps (developer, for foliage that flickers below full
///   render resolution). Auto is log2 of `NATIV64_VKX_UPSCALER_SCALE` with an upscaler below 100%;
///   passed on to vkx as `GFX_TEXTURE_LOD_BIAS` with the number resolved.
/// - `NATIV64_VKX_AMDGPU_STEER` (`off` default, `on`): on Radeon, let the kernel's VRAM eviction and
///   GTT figures (vkx 0.57's amdgpu sampler) steer vkx's memory budget; passed on as
///   `GFX_AMDGPU_STEER=1`. Off, vkx only reports them.
/// - `NATIV64_VKX_CARRY_GUARD` (`on` default, `off`): vkx's guard against the ACO shift-add carry
///   bug, active only where its start-up probe finds the bug (RADV on Mesa 26.3). Only Off is
///   passed on, as `GFX_CARRY_GUARD=0`, to measure what the guard costs.
/// - `NATIV64_VKX_ADAPTIVE_RES` (`off` default, `on`): adaptive resolution, passed on as
///   `GFX_ADAPTIVE_RES=1`. vkx measures the GPU's time per frame and logs the render scale that
///   holds the frame-rate budget (`gfx.adaptive_res`, `suggest=`). The title sizes its render
///   targets once, so the scale applies from the next start: `NATIV64_VKX_ADAPTIVE_RES_START`
///   (a percent of each output dimension, or a 0..1 fraction; the launcher sets it from the last
///   run's suggestion) becomes `GFX_ADAPTIVE_RES_START`, and `NATIV64_VKX_ADAPTIVE_RES_FLOOR`
///   (default 50) `GFX_ADAPTIVE_RES_FLOOR`. Never above the upscaler mode's own size.
/// Returns the variables and the notes for the run log.
pub fn gfx_profile(get: &impl Fn(&str) -> Option<String>) -> (Vec<(&'static str, String)>, Vec<String>) {
    let on = |k: &str, default: bool| match get(k).as_deref().map(str::trim) {
        Some("on") => true,
        Some("off") => false,
        _ => default,
    };
    let (mut vars, mut notes) = (Vec::new(), Vec::new());
    let split = get("NATIV64_VKX_SPLIT_GEOMETRY").map(|v| v.trim().to_string()).unwrap_or_default();
    if split != "off" {
        let named = get("NATIV64_VKX_SPLIT_LISTS").map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
        let beside_pack = get("NATIV64_VKX_SHADERS")
            .map(|v| v.trim().to_string())
            .filter(|v| v.starts_with('/'))
            .map(|v| std::path::Path::new(&v).join("../split-geometry").to_string_lossy().into_owned());
        let lists = named.clone().or(beside_pack).map(std::path::PathBuf::from).filter(|d| {
            d.join("storefree.txt").is_file() && d.join("nobufwrite.txt").is_file()
        });
        vars.push(("GFX_SPLIT_GEOMETRY", SPLIT_GEOMETRY_PROGRAMS.to_string()));
        vars.push(("GFX_SPLIT_ZEROCUT", "1".to_string()));
        match lists {
            Some(d) => {
                vars.push(("GFX_SPLIT_STOREFREE", d.join("storefree.txt").to_string_lossy().into_owned()));
                vars.push(("GFX_SPLIT_NOBUFWRITE", d.join("nobufwrite.txt").to_string_lossy().into_owned()));
            }
            None => notes.push(match named {
                Some(n) => format!("NATIV64_VKX_SPLIT_LISTS={n}: no storefree.txt and nobufwrite.txt there; split geometry from learned write facts only"),
                None => "split geometry from learned write facts (no program lists)".into(),
            }),
        }
    }
    match get("NATIV64_VKX_RT_POOL_UNALIAS").as_deref().map(str::trim) {
        Some("on") => vars.push(("GFX_RT_POOL_BACKWARD_WINDOWS", "1".to_string())),
        Some("off") => {}
        _ => vars.push(("GFX_RT_POOL_BACKWARD_WINDOWS", "auto".to_string())),
    }
    // The ANR scene-cut hold is vkx's default; only Off is passed on.
    if !on("NATIV64_VKX_FG_CUT_HOLD", true) {
        vars.push(("GFX_FG_CUT_HOLD", "0".to_string()));
    }
    if on("NATIV64_VKX_AMDGPU_STEER", false) {
        vars.push(("GFX_AMDGPU_STEER", "1".to_string()));
    }
    // The carry guard is vkx's default wherever its probe finds the bug; only Off is passed on.
    if !on("NATIV64_VKX_CARRY_GUARD", true) {
        vars.push(("GFX_CARRY_GUARD", "0".to_string()));
    }
    if on("NATIV64_VKX_DLSS_COMPUTE", false) {
        let fg = get("NATIV64_VKX_DLSS_FG").map(|v| v.trim().to_string()).unwrap_or_default();
        if fg.is_empty() || fg == "off" {
            vars.push(("GFX_MB_P3", "1".to_string()));
            vars.push(("GFX_P3_HOLE", "1".to_string()));
        } else {
            notes.push("NATIV64_VKX_DLSS_COMPUTE=on: DLSS stays on the graphics queue with frame generation".into());
        }
    }
    if on("NATIV64_VKX_ADAPTIVE_RES", false) {
        vars.push(("GFX_ADAPTIVE_RES", "1".to_string()));
        for (var, gfx) in [
            ("NATIV64_VKX_ADAPTIVE_RES_START", "GFX_ADAPTIVE_RES_START"),
            ("NATIV64_VKX_ADAPTIVE_RES_FLOOR", "GFX_ADAPTIVE_RES_FLOOR"),
        ] {
            let Some(text) = get(var).map(|v| v.trim().to_string()).filter(|v| !v.is_empty()) else {
                continue;
            };
            match adaptive_percent(&text) {
                Some(pct) => vars.push((gfx, pct.to_string())),
                None => notes.push(format!("{var}={text} is not a percent (1..100) or a fraction (0..1): ignored")),
            }
        }
    }
    if let Some((bias, note)) = texture_lod_bias(get) {
        if bias != 0.0 {
            vars.push(("GFX_TEXTURE_LOD_BIAS", format!("{bias:.3}")));
        }
        notes.push(note);
    }
    (vars, notes)
}

/// A percent for adaptive resolution's start and floor: `80`, `80%` or `0.8`; None when it is
/// neither, or outside 1..100.
fn adaptive_percent(text: &str) -> Option<u32> {
    let t = text.trim_end_matches('%').trim();
    let pct = match t.parse::<u32>() {
        Ok(n) => n,
        Err(_) => {
            let f = t.parse::<f64>().ok().filter(|f| f.is_finite() && *f > 0.0 && *f <= 1.0)?;
            (f * 100.0).round() as u32
        }
    };
    (1..=100).contains(&pct).then_some(pct)
}

/// `NATIV64_VKX_TEXTURE_LOD_BIAS` resolved: the bias to add and a note, or None when off.
fn texture_lod_bias(get: &impl Fn(&str) -> Option<String>) -> Option<(f32, String)> {
    let text = get("NATIV64_VKX_TEXTURE_LOD_BIAS").map(|v| v.trim().to_string()).unwrap_or_default();
    match text.as_str() {
        "" | "off" | "0" => None,
        "auto" => {
            let upscaler = get("NATIV64_VKX_UPSCALER").map(|v| v.trim().to_string()).unwrap_or_default();
            let scale = get("NATIV64_VKX_UPSCALER_SCALE").and_then(|v| v.trim().parse::<f32>().ok());
            let bias = match scale {
                Some(s) if !upscaler.is_empty() && upscaler != "off" && s > 0.0 && s < 1.0 => s.log2(),
                _ => 0.0,
            };
            Some((bias, format!("texture LOD bias auto: {bias:+.3} (upscaler {}, scale {})",
                if upscaler.is_empty() { "unset" } else { upscaler.as_str() },
                scale.map(|s| format!("{s}")).unwrap_or_else(|| "unset".into()))))
        }
        n => match n.parse::<f32>() {
            Ok(b) if b.is_finite() => {
                let b = b.clamp(-16.0, 16.0);
                Some((b, format!("texture LOD bias {b:+.3}")))
            }
            _ => Some((0.0, format!("NATIV64_VKX_TEXTURE_LOD_BIAS={n} is not off, auto or a number: off"))),
        },
    }
}

pub fn from_env(get: impl Fn(&str) -> Option<String>) -> Settings {
    from_env_at(get, None)
}

/// [`from_env`] for the runner at `exe`: with neural rendering on and no path set, the DLL is
/// looked for where [`crate::trust::dlssnr_candidates`] says.
pub fn from_env_at(
    get: impl Fn(&str) -> Option<String>,
    exe: Option<&std::path::Path>,
) -> Settings {
    let mut s = Settings::default();
    let on = |k: &str| get(k).is_some_and(|v| matches!(v.trim(), "on" | "1" | "yes"));
    s.device_name = get("NATIV64_GPU").filter(|v| !v.trim().is_empty());
    // The card policy (card_policy.txt): vkx selects a device by a substring of its Vulkan name, so
    // the rules match the selected model, never the vendor alone.
    let card = s.device_name.clone().unwrap_or_default();
    let automatic = |k: &str| get(k).is_none_or(|v| v.trim() == "auto");
    // Window.
    match get("NATIV64_WINDOW").as_deref().map(str::trim) {
        Some("fullscreen") => s.fullscreen = true,
        Some(w) if w.starts_with("windowed:") => {
            if let Some((x, y)) = size(&w["windowed:".len()..]) {
                (s.width, s.height) = (x, y);
            }
        }
        Some("windowed") => (s.width, s.height) = (1920, 1080),
        _ => {}
    }
    if let Some((x, y)) = get("NATIV64_WINDOW_SIZE").as_deref().and_then(size) {
        (s.width, s.height, s.fullscreen) = (x, y, false);
    }
    s.output = get("NATIV64_OUTPUT")
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty());
    if s.output.is_some() {
        s.fullscreen = true;
    }
    // Upscaler.
    match get("NATIV64_VKX_UPSCALER").as_deref().map(str::trim) {
        Some("dlss") | Some("1") => {
            let (mode, note) = sr_mode(get("NATIV64_VKX_UPSCALER_SCALE").as_deref());
            s.notes.extend(note);
            // Without NVIDIA's DLSS libraries NGX cannot start super resolution, and vkx's DLSS
            // patches would still send the game's upscaler there: a black screen. The game's own
            // upscaler runs instead.
            let path = get("NATIV64_VKX_DLSS_PATH");
            if crate::device::dlss_model_dir_in(path.as_deref()).is_some() {
                s.dlss.sr = mode;
            } else {
                let dirs = path.filter(|v| !v.trim().is_empty());
                s.notes.push(format!(
                    "NATIV64_VKX_UPSCALER=dlss: no DLSS files (libnvidia-ngx-dlss.so) in {}; DLSS is off and \
                     the game's own upscaler runs. Install NVIDIA's DLSS libraries or set DLSS model search path",
                    dirs.as_deref().unwrap_or(crate::device::DLSS_MODEL_DIRS).replace(':', ", ")
                ));
            }
        }
        Some(u @ ("fsr" | "fsr4" | "2" | "xess" | "d4r")) => {
            s.fsr.version = match u { "xess" => 5, "d4r" => 6, "fsr4" => 4, _ => 3 };
            s.fsr.scale = match get("NATIV64_VKX_UPSCALER_SCALE").as_deref().map(str::trim) {
                None | Some("") => 2.0 / 3.0,
                Some(value) => value.parse::<f32>().ok().filter(|v| (0.33..=1.0).contains(v))
                    .unwrap_or_else(|| {
                        s.notes.push(format!("NATIV64_VKX_UPSCALER_SCALE={value}: expected 0.33 to 1, using FSR Quality"));
                        2.0 / 3.0
                    }),
            };
            if s.fsr.version == 5 {
                s.fsr.library = xess_path(exe, &get);
                if s.fsr.library.is_none() {
                    s.notes.push("XeSS runtime not found, using FSR 3.1".into());
                    s.fsr.version = 3;
                }
            }
            if s.fsr.version == 6 {
                s.fsr.assets = d4r_path(&get);
                if s.fsr.assets.is_none() {
                    s.notes.push("Preset M engine or models not found, using FSR 3.1".into());
                    s.fsr.version = 3;
                }
            }
            if s.fsr.version == 4 {
                let mut dirs = crate::trust::package_candidates(exe, &get, "fsr4");
                // The existing per-user install is shared with the other engine.
                if let Some(data) = get("XDG_DATA_HOME").filter(|p| p.starts_with('/')).map(std::path::PathBuf::from)
                    .or_else(|| get("HOME").map(|p| std::path::Path::new(&p).join(".local/share"))) {
                    dirs.push(data.join("larp/fsr4"));
                }
                let root = dirs.into_iter().find(|p| p.join("liblarp_fsr4.so").is_file() && p.join("assets").is_dir());
                let locate = |key: &str, name: &str| get(key).filter(|v| !v.is_empty()).map(std::path::PathBuf::from)
                    .or_else(|| root.as_ref().map(|p| p.join(name))).filter(|p| p.is_absolute());
                s.fsr.library = locate("NATIV64_VKX_FSR4_LIBRARY", "liblarp_fsr4.so").filter(|p| p.is_file());
                s.fsr.assets = locate("NATIV64_VKX_FSR4_ASSETS", "assets").filter(|p| p.is_dir());
                if s.fsr.library.is_none() || s.fsr.assets.is_none() {
                    s.notes.push("FSR 4 files not found, using FSR 3.1".into());
                    s.fsr = crate::device::Fsr { version: 3, scale: s.fsr.scale, ..Default::default() };
                }
            }
        }
        _ => {}
    }
    s.dlss.preset = preset(get("NATIV64_VKX_DLSS_PRESET").as_deref());
    // Default preset below 100% (quality and lower): E. Swaying leaves flash under the transformer
    // models at a lowered render size (user's A/B at 1440p quality, 2026-12-15: E calmest, then M,
    // then K, the driver's pick). DLAA keeps NGX's choice; any preset chosen, `0` included, wins.
    if s.dlss.sr > 1 && get("NATIV64_VKX_DLSS_PRESET").is_none_or(|v| v.trim().is_empty()) {
        s.dlss.preset = DEFAULT_SR_PRESET_BELOW_NATIVE;
        s.notes.push("DLSS model preset E (the default below 100%: steadier foliage)".into());
    }
    // Output resolution: the native display mode, the ultrawide layout at a wide size.
    if let Some(d) = get("NATIV64_VKX_RESOLUTION").as_deref().and_then(size) {
        s.display = Some(d);
        if ultrawide_size(d) {
            s.ultrawide = true;
        }
    }
    // vkx's own.
    let disabled = |k: &str| get(k).is_some_and(|v| matches!(v.trim(), "off" | "0"));
    s.disabled_effects = crate::effects::Disabled {
        vignette: disabled("NATIV64_VKX_VIGNETTE"),
        depth_of_field: disabled("NATIV64_VKX_DEPTH_OF_FIELD"),
        heat_haze: disabled("NATIV64_VKX_HEAT_HAZE"),
    };
    s.graphics_preset =
        get("NATIV64_VKX_PRESET").filter(|v| !v.trim().is_empty() && v.trim() != "medium");
    s.dlss.fg = match get("NATIV64_VKX_DLSS_FG").as_deref().map(str::trim) {
        Some(f @ ("2x" | "3x" | "4x" | "5x" | "6x")) => u32::from(f.as_bytes()[0] - b'0') - 1,
        _ => 0,
    };
    // A diagnostic (pipeline binaries off): only when asked for, e.g. by the RTX 30/40 diagnostics profile.
    s.profile_lazy = on("NATIV64_VKX_PROFILE_LAZY");
    s.nvperf = get("NATIV64_VKX_NVPERF").filter(|v| !matches!(v.trim(), "" | "off" | "0"));
    s.nvperf_metrics = get("NATIV64_VKX_NVPERF_METRICS");
    if let Some(value) = get("NATIV64_VKX_RT_POOL_NO_ALIAS").map(|v| v.trim().to_string()) {
        match rt_pool_isolate(&value) {
            Some(word) => {
                s.rt_pool_isolate = word;
                s.diagnostics.recording_flags |= RT_POOL_NO_ALIAS;
            }
            None if matches!(value.as_str(), "on" | "1" | "yes" | "off" | "0" | "no" | "") => {}
            None => s.notes.push("NATIV64_VKX_RT_POOL_NO_ALIAS needs on, index:A-B, phase:A-B, buffers or images".into()),
        }
    }
    if let Some(value) = get("NATIV64_VKX_RT_POOL_LOOKBACK") {
        match value.trim().parse::<u32>() {
            Ok(n @ 0..=8) => s.rt_pool_lookback = n,
            _ => s.notes.push("NATIV64_VKX_RT_POOL_LOOKBACK: expected 0..8 phases; using 0".into()),
        }
    }
    s.anti_lag = match get("NATIV64_VKX_ANTI_LAG").as_deref().map(str::trim) {
        Some("on" | "1" | "") | None => 0,
        Some("off" | "0") => 1,
        Some("driver") => 2,
        Some("vkx") => 3,
        Some(_) => {
            s.notes.push("NATIV64_VKX_ANTI_LAG needs on, off, driver or vkx; using on".into());
            0
        }
    };
    s.reflex = match get("NATIV64_VKX_REFLEX").as_deref().map(str::trim) {
        Some("off") => 1,
        Some("boost") => 2,
        Some("on" | "") | None => 0,
        Some(_) => {
            s.notes.push("NATIV64_VKX_REFLEX: expected on, off or boost; using on".into());
            0
        }
    };
    s.amd_fg = s.fsr.version != 0 && get("NATIV64_VKX_MOTION_FG").as_deref().map(str::trim) == Some("amd");
    if (s.fsr.version != 0 || s.dlss.sr != 0) && get("NATIV64_VKX_MOTION_FG").as_deref().map(str::trim) == Some("xefg") {
        s.xefg = xefg_dir(exe, &get);
        if s.xefg.is_some() { s.dlss.fg = 0; }
        else { s.notes.push("XeFG files not found, not starting Intel frame generation".into()); }
    }
    if s.fsr.version != 0 && get("NATIV64_VKX_MOTION_FG").as_deref().map(str::trim) == Some("radeon") {
        s.radeon_fg_dir = radeon_fg_path(&get);
        if s.radeon_fg_dir.is_none() {
            s.notes.push("Radeon DLSS-G is missing its native library, Vulkan layer or model cache".into());
        }
    }
    if s.fsr.version != 0 || s.dlss.sr != 0 {
        s.anr_generated = match get("NATIV64_VKX_MOTION_FG").as_deref().map(str::trim) {
            Some("anr") => 1,
            Some(mode @ ("anr3" | "anr4" | "anr5" | "anr6")) => u32::from(mode.as_bytes()[3] - b'1'),
            _ => 0,
        };
        if s.anr_generated != 0 { s.dlss.fg = 0; }
    }
    s.motion_fg = s.anr_generated != 0 || s.radeon_fg_dir.is_some() || s.xefg.is_some() || s.amd_fg || (s.fsr.version != 0 && on("NATIV64_VKX_MOTION_FG"));
    if s.fsr.version != 0 && s.dlss.fg != 0 {
        s.notes.push("DLSS frame generation with FidelityFX is not available".into());
        s.dlss.fg = 0;
    }
    s.fg_pacing = (s.dlss.fg != 0 || s.anr_generated != 0) && on("NATIV64_VKX_FG_PACING");
    s.dlss.rr = on("NATIV64_VKX_DLSS_RR");
    s.dlss.nr = s.fsr.version == 0 && on("NATIV64_VKX_DLSS_NR");
    s.dlss.nr_dll = get("NATIV64_VKX_DLSS_NR_DLL")
        .filter(|v| !v.trim().is_empty())
        .map(std::path::PathBuf::from);
    if s.dlss.nr {
        s.dlss.nr_dll = crate::trust::dlssnr_path(s.dlss.nr_dll.as_deref(), exe, &get);
        if s.dlss.nr_dll.is_none() {
            s.notes.push(format!(
                "NATIV64_VKX_DLSS_NR=on: no nvngx_dlssnr.dll in {}; set Neural rendering file",
                crate::trust::dlssnr_candidates(exe, &get)
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
    }
    if s.dlss.rr && s.dlss.sr == 0 {
        s.notes.push(
            "NATIV64_VKX_DLSS_RR=on needs DLSS super resolution (Upscaler: DLSS): off".into(),
        );
        s.dlss.rr = false;
    }
    s.rr_pretransp = on("NATIV64_VKX_DLSS_RR_PRETRANSP");
    if s.rr_pretransp && s.dlss.sr == 0 {
        s.notes.push(
            "NATIV64_VKX_DLSS_RR_PRETRANSP=on needs DLSS super resolution (Upscaler: DLSS): off".into(),
        );
        s.rr_pretransp = false;
    }
    // The hazard log reads the pool accesses checking records.
    s.checking = on("NATIV64_VKX_CHECKING") || on("NATIV64_VKX_POOL_HAZARDS");
    s.capture = on("NATIV64_VKX_CAPTURE");
    if let Some(at) = get("NATIV64_VKX_CAPTURE_WATCH").map(|v| v.trim().to_string()).filter(|v| !v.is_empty()) {
        // x,y[:r[,ry]]: decimal numbers only; vkx checks the point against the display size.
        let ok = at.split_once(':').map_or(at.as_str(), |(p, _)| p).split(',').count() == 2
            && at.split([',', ':']).count() <= 4
            && at.split([',', ':']).all(|n| !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit()));
        if ok {
            s.capture_watch_at = Some(at);
        } else {
            s.notes.push("NATIV64_VKX_CAPTURE_WATCH needs x,y[:radius[,vertical radius]]; using the centre".into());
        }
    }
    if s.capture {
        if let Err(why) = capture_options(&get, &mut s.diagnostics) {
            s.notes.push(format!("capture disabled: {why}"));
            s.diagnostics = Default::default();
            s.capture = false;
        }
    }
    s.diagnostics.fault_history = on("NATIV64_VKX_FAULT_HISTORY").into();
    s.diagnostics.fault_checkpoints = on("NATIV64_VKX_FAULT_CHECKPOINTS").into();
    s.diagnostics.sync_validation = on("NATIV64_VKX_SYNC_VALIDATION").into();
    s.diagnostics.log_probes = on("NATIV64_VKX_PROBES").into();
    // Auto: off. The refresh is a diagnostic; a profile or the Developer page turns it on.
    if automatic("NATIV64_VKX_REEMIT") {
    } else if let Some(value) = get("NATIV64_VKX_REEMIT") {
        match reemit_mask(&value) {
            Some(mask) => s.diagnostics.recording_flags = mask,
            None => s.notes.push("NATIV64_VKX_REEMIT needs auto, off, all, reported or a mask up to 0x7ff; disabled".into()),
        }
    }
    if on("NATIV64_VKX_INDIRECT_SENTINEL") { s.diagnostics.recording_flags |= INDIRECT_SENTINEL; }
    for (name, bit) in [
        ("NATIV64_VKX_INDIRECT_GUARD", INDIRECT_GUARD),
        ("NATIV64_VKX_DESCRIPTOR_GUARD", DESCRIPTOR_GUARD),
        ("NATIV64_VKX_HEAP_WATCH", HEAP_WATCH),
        ("NATIV64_VKX_NO_UPDATE_COMPACTION", NO_UPDATE_COMPACTION),
        ("NATIV64_VKX_LOOP_GUARD", LOOP_GUARD),
        ("NATIV64_VKX_SAMPLER_FAULTS", SAMPLER_FAULTS),
        ("NATIV64_VKX_PERFORMANCE_HISTORY", PERFORMANCE_HISTORY),
        ("NATIV64_VKX_COMPUTE_REEMIT", COMPUTE_REEMIT),
        ("NATIV64_VKX_NULL_TABLE_GUARD", NULL_TABLE_GUARD),
        ("NATIV64_VKX_NV_DIAGNOSTICS", NV_DIAGNOSTICS),
        ("NATIV64_VKX_PUSH_HISTORY", PUSH_HISTORY),
        ("NATIV64_VKX_PROVEN_PATHS", PROVEN_PATHS),
        ("NATIV64_VKX_RT_POOL_NO_ALIAS", RT_POOL_NO_ALIAS),
        ("NATIV64_VKX_POOL_HAZARDS", POOL_HAZARDS),
    ] {
        if on(name) { s.diagnostics.recording_flags |= bit; }
    }
    // Safe Vulkan Paths (vkd3d-proton's paths where vkx can take them) are fixed on for GeForce
    // RTX 30 and 40 series; Prepare gets the same translations through device_base. They no longer
    // bring the graphics state refresh or the indirect guard: those slow every frame and are
    // diagnostics, so on RTX 30/40 only the diagnostics profile (or the Developer page) adds them.
    if let Some(("on", rule)) = crate::card_policy::fixed(&card, "NATIV64_VKX_PROVEN_PATHS") {
        s.diagnostics.recording_flags |= PROVEN_PATHS;
        s.card_policy.push(crate::card_policy::line(rule, "NATIV64_VKX_PROVEN_PATHS", "on"));
    }
    if let Some(value) = get("NATIV64_VKX_NO_BATCH_SHADER") {
        let text = value.trim();
        let hash = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")).unwrap_or(text);
        if !matches!(text, "" | "off" | "0") {
            match u64::from_str_radix(hash, 16) {
                Ok(v) if v != 0 && hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()) => s.no_batch_shader = v,
                _ => s.notes.push("NATIV64_VKX_NO_BATCH_SHADER needs one 16-digit hex program hash; ignored".into()),
            }
        }
    }
    // The frame-rate cap (larp's variable; under vkx their --fps-limit): 0 the game's pacing.
    s.fps_limit = number_in(&get, "NATIV64_VKX_FRAME_RATE", 0, 1000, &mut s.notes).unwrap_or(0) as u32;
    // The camera (their --fov, --fov-scale).
    s.minimap_zoom = number_in(&get, "NATIV64_VKX_MINIMAP_ZOOM", 1, 10, &mut s.notes).unwrap_or(5) as u8;
    s.fov_deg = number_in(&get, "NATIV64_VKX_FOV", 0, 120, &mut s.notes)
        .filter(|&d| d == 0 || d >= 30)
        .unwrap_or(0) as i32;
    s.fov_scale_pct = number_in(&get, "NATIV64_VKX_FOV_SCALE", 50, 180, &mut s.notes).unwrap_or(100) as i32;
    // The game's own settings on top of the preset.
    for (key, var, values) in PRESET_FIELDS {
        let Some(v) = get(var).map(|v| v.trim().to_string()) else {
            continue;
        };
        if v.is_empty() || v == "preset" {
            continue;
        }
        if key == "lod_scale" {
            if let Some(n) = number_in(&get, var, 25, 300, &mut s.notes) {
                s.preset_fields.push((key, n.to_string()));
            }
        } else if values.contains(&v.as_str()) {
            s.preset_fields.push((key, v));
        } else {
            s.notes.push(format!("{var}={v}: not one of preset, {}; left at the preset's", values.join(", ")));
        }
    }
    // Shaders: vkx translates every program. No custom set ships or is looked up; a typed
    // folder of custom shaders (`<hash>.spv` and `.desc`) still loads on a GeForce RTX 50.
    match get("NATIV64_VKX_SHADERS").as_deref().map(str::trim) {
        None | Some("" | "off") => {}
        Some(p) if !crate::card_policy::offers(&card, "NATIV64_VKX_SHADERS", p) => {
            s.notes.push("Custom shaders require a selected GeForce RTX 50-series model; using Translated".into());
        }
        Some(p) => s.shader_overrides = Some(p.into()),
    }
    s.custom_compute_only = s.shader_overrides.is_some()
        && get("NATIV64_VKX_CUSTOM_SCOPE").as_deref().map(str::trim) == Some("compute");
    // Compute batching is always on: the square shadows that made translated runs disable it
    // were unscaled held indirect dispatches (vkx 5c7cd3c). NATIV64_VKX_NO_COMPUTE_BATCH is gone.
    s.pipeline_cache = pipeline_cache_dir(&get);
    // The performance overlay: its level and corner, and the shader-building line.
    let pick = |var: &str, names: &[&str], notes: &mut Vec<String>| -> u32 {
        match get(var).as_deref().map(str::trim) {
            None | Some("") => 0,
            Some(v) => names.iter().position(|n| *n == v).map_or_else(
                || {
                    notes.push(format!("{var}={v}: not one of {}; {}", names.join(", "), names[0]));
                    0
                },
                |i| i as u32,
            ),
        }
    };
    s.hud.level = pick("NATIV64_VKX_HUD", &HUD_LEVELS, &mut s.notes);
    s.hud.corner = pick("NATIV64_VKX_HUD_CORNER", &HUD_CORNERS, &mut s.notes);
    if let Some(value) = get("NATIV64_VKX_HUD_TRANSPARENCY") {
        match value.trim().parse::<u32>() {
            Ok(n @ 0..=100) => s.hud.transparency = n,
            _ => s.notes.push("NATIV64_VKX_HUD_TRANSPARENCY needs 0..100; using 10%".into()),
        }
    }
    s.hud.compile_notice = get("NATIV64_VKX_BUILD_NOTICE").as_deref().map(str::trim) != Some("off");
    s.breadcrumbs = pick("NATIV64_VKX_BREADCRUMBS", &BREADCRUMB_MODES, &mut s.notes);
    s.interface_plane = pick("NATIV64_VKX_INTERFACE_PLANE", &["on", "off"], &mut s.notes) == 0;
    // The HUD at the screen edges needs an ultrawide output and the interface plane. `auto`
    // (unset too) is the edges at an ultrawide output size and centred at any other.
    let placement = pick("NATIV64_VKX_HUD_PLACEMENT", &["auto", "centered", "screen edges"], &mut s.notes);
    let wide = s.ultrawide && s.display.is_some_and(wide_size);
    if placement == 0 {
        s.hud_edges = wide && s.interface_plane;
    } else if placement == 2 {
        if !wide {
            s.notes.push("NATIV64_VKX_HUD_PLACEMENT=screen edges needs an ultrawide output resolution; the HUD stays as is".into());
        } else if !s.interface_plane {
            s.notes.push("NATIV64_VKX_HUD_PLACEMENT=screen edges needs Menu and HUD scaling on; the HUD stays centred".into());
        } else {
            s.hud_edges = true;
        }
    }
    s.hdr = pick("NATIV64_VKX_HDR", &HDR_MODES, &mut s.notes);
    s.vsync = pick("NATIV64_VKX_VSYNC", &VSYNC_MODES, &mut s.notes);
    if s.hdr == 0 {
        if let Some((v, rule)) = crate::card_policy::auto_default(&card, "NATIV64_VKX_HDR") {
            if let Some(i) = HDR_MODES.iter().position(|m| *m == v) {
                s.hdr = i as u32;
                s.card_policy.push(crate::card_policy::line(rule, "NATIV64_VKX_HDR", v));
            }
        }
    }
    s
}

/// `NATIV64_VKX_PIPELINE_CACHE`: `off`, a folder, or (unset or empty) the user's cache folder.
fn pipeline_cache_dir(get: &impl Fn(&str) -> Option<String>) -> Option<std::path::PathBuf> {
    match get("NATIV64_VKX_PIPELINE_CACHE").as_deref().map(str::trim) {
        Some("off") => None,
        Some(p) if !p.is_empty() => Some(p.into()),
        _ => {
            // The XDG rule: a relative XDG_CACHE_HOME is ignored.
            let base = get("XDG_CACHE_HOME")
                .filter(|v| v.starts_with('/'))
                .map(std::path::PathBuf::from)
                .or_else(|| {
                    get("HOME")
                        .filter(|v| !v.trim().is_empty())
                        .map(|h| std::path::Path::new(&h).join(".cache"))
                })?;
            Some(base.join("nativ64/vkx-pipelines"))
        }
    }
}

impl Settings {
    /// Settings shared by the play and shader-prepare devices. In particular, checking changes
    /// the translator's sampler instrumentation, which is part of the pipeline cache key.
    pub fn device_base(&self) -> crate::device::Config {
        crate::device::Config {
            device_name: self.device_name.clone(),
            shader_overrides: self.shader_overrides.clone(),
            custom_compute_only: self.custom_compute_only,
            diagnostics: crate::device::Diagnostics {
                recording_flags: self.diagnostics.recording_flags & (SHADER_PROBES | PROVEN_PATHS),
                ..Default::default()
            },
            checking: self.checking,
            breadcrumbs: self.breadcrumbs,
            ..Default::default()
        }
    }

    /// The observation rules' switches: their host's defaults, with the launcher's settings on top.
    pub fn switches(&self) -> Switches {
        let mut sw = Switches::default();
        sw.checking = i32::from(self.checking);
        sw.interface_plane = i32::from(self.interface_plane);
        sw.hud_edges = i32::from(self.hud_edges);
        // Both providers intercept the same FFX dispatch, sizing and jitter queries.
        sw.dlss_sr = i32::from(self.dlss.sr != 0 || self.fsr.version != 0);
        sw.dlss_rr_capture = i32::from(self.dlss.rr);
        sw.dlss_rr_pretransp_capture = i32::from(self.rr_pretransp);
        // Their main: the HUD-less capture with frame generation or neural rendering.
        sw.dlss_hudless_capture = i32::from(self.dlss.fg != 0 || self.dlss.nr || self.motion_fg);
        if let Some((w, h)) = self.display {
            (sw.display_width, sw.display_height) = (w, h);
            sw.ultrawide = i32::from(self.ultrawide);
        }
        sw.fps_limit = self.fps_limit;
        sw.frame_generation = i32::from(self.dlss.fg != 0 || self.motion_fg);
        sw.fov_deg = self.fov_deg;
        sw.fov_scale_pct = if self.fov_scale_pct == 0 { 100 } else { self.fov_scale_pct };
        // Their main.cpp:1257: the camera hook with the ultrawide layout, a FOV setting, DLSS ray
        // reconstruction or frame generation (their camera reader pairs those with the frame).
        sw.viewport_perspective = i32::from(
            sw.ultrawide != 0
                || sw.fov_deg != 0
                || sw.fov_scale_pct != 100
                || self.dlss.rr
                || self.dlss.fg != 0,
        );
        if !self.preset_fields.is_empty() {
            let spec = self
                .preset_fields
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(",");
            // The rules keep the pointer for the process: one string per run.
            let c: &'static CString = Box::leak(Box::new(CString::new(spec).unwrap_or_default()));
            sw.preset_fields = c.as_ptr();
        }
        if let Some(p) = &self.graphics_preset {
            // The rules keep the pointer for the process: one string per run.
            let c: &'static CString =
                Box::leak(Box::new(CString::new(p.as_str()).unwrap_or_default()));
            sw.graphics_preset = c.as_ptr() as *const c_char;
        }
        sw
    }

    /// The capture's watched pixel, vkx's `capture_watch`: the centre of the display size, so
    /// of every image the scene draws at that size or a half, quarter or eighth of it. None
    /// without a display size.
    pub fn capture_watch(&self) -> Option<String> {
        if self.diagnostics.shader_count != 0 { return None; }
        let (w, h) = self.display?;
        Some(match &self.capture_watch_at {
            Some(at) => format!("{w}x{h}:{at}"),
            None => format!("{w}x{h}:{},{}:4", w / 2, h / 2),
        })
    }

    pub fn capture_summary(&self) -> String {
        let d = self.diagnostics;
        let when = if d.frame_count == 0 { "F7".to_string() } else {
            format!("{}{}-{}", if d.busy_relative != 0 { "busy+" } else { "" },
                    d.first_frame, u64::from(d.first_frame) + u64::from(d.frame_count) - 1)
        };
        if d.shader_count == 0 {
            format!("frames {when} watch {}", self.capture_watch().as_deref().unwrap_or("off"))
        } else {
            let hashes = d.shader_hashes.iter().take(d.shader_count as usize)
                .map(|h| format!("{h:016x}")).collect::<Vec<_>>().join(",");
            format!("packets {when} limit {} per shader {hashes}", d.packet_limit)
        }
    }

    /// One line per setting in effect, for `--check` and the run log.
    pub fn lines(&self) -> Vec<String> {
        let sw = self.switches();
        let preset = self.graphics_preset.as_deref().unwrap_or("medium");
        let mut lines = vec![
            format!(
                "device {}",
                self.device_name
                    .as_deref()
                    .unwrap_or("(the first discrete GPU)")
            ),
            format!(
                "window {}",
                if let Some(o) = &self.output {
                    format!("fullscreen on {o}")
                } else if self.fullscreen {
                    "fullscreen".into()
                } else if self.width > 0 {
                    format!("{}x{}", self.width, self.height)
                } else {
                    "vkx default".into()
                }
            ),
            format!(
                "shaders {}",
                self.shader_overrides
                    .as_ref()
                    .map_or("translator only".into(), |p| p.display().to_string())
            ),
            format!(
                "pipelines {}",
                self.pipeline_cache
                    .as_ref()
                    .map_or("off".into(), |p| p.display().to_string())
            ),
            format!(
                "dlss sr {} fg {} rr {} nr {} preset {}{}",
                self.dlss.sr,
                self.dlss.fg,
                u8::from(self.dlss.rr),
                u8::from(self.dlss.nr),
                self.dlss.preset,
                self.dlss
                    .nr_dll
                    .as_ref()
                    .map_or(String::new(), |p| format!(" nr_dll {}", p.display()))
            ),
            format!("GPU breadcrumbs {}", BREADCRUMB_MODES[self.breadcrumbs as usize]),
            format!(
                "rules: display {} ultrawide {} preset {} checking {} reflex {} viewport {} dlss_sr {} rr_capture {} hudless {} pretransp {}",
                self.display
                    .map_or("off".into(), |(w, h)| format!("{w}x{h}")),
                sw.ultrawide,
                preset,
                sw.checking,
                sw.reflex_markers,
                sw.viewport_perspective,
                sw.dlss_sr,
                sw.dlss_rr_capture,
                sw.dlss_hudless_capture,
                sw.dlss_rr_pretransp_capture
            ),
            format!(
                "frame rate {} (timing rules {}), fov {} scale {}%",
                if self.fps_limit == 0 { "the game's".into() } else { format!("{} fps", self.fps_limit) },
                if self.fps_limit > 30 { "on" } else { "off" },
                if self.fov_deg == 0 { "the game's".into() } else { format!("{} degrees", self.fov_deg) },
                sw.fov_scale_pct
            ),
            format!(
                "overlay {} at {} (F9 steps it: {HUD_CYCLE}), building-shaders line {}, background transparency {}%",
                HUD_LEVELS[self.hud.level as usize],
                HUD_CORNERS[self.hud.corner as usize],
                if self.hud.compile_notice { "on" } else { "off" }, self.hud.transparency
            ),
            format!(
                "game settings: {}",
                if self.preset_fields.is_empty() {
                    "the preset's".into()
                } else {
                    self.preset_fields
                        .iter()
                        .map(|(k, v)| format!("{k} {v}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                }
            ),
        ];
        if self.minimap_zoom != 5 { lines.push(format!("minimap zoom {}", self.minimap_zoom)); }
        if self.profile_lazy || self.nvperf.is_some() {
            lines.push(format!("profiling lazy={} counters_requested={}", self.profile_lazy, self.nvperf.is_some()));
        }
        if self.rt_pool_lookback != 0 {
            lines.push(format!("render target overlap lookback {} phases", self.rt_pool_lookback));
        }
        if self.custom_compute_only {
            lines.push("mixed shaders: custom compute, translated graphics".into());
        }
        if self.fsr.version != 0 {
            let name = match self.fsr.version { 6 => "Radeon preset M", 5 => "Intel XeSS", 4 => "FidelityFX 4", _ => "FidelityFX 3.1" };
            lines.push(format!("{name} scale {}", self.fsr.scale));
        }
        if self.anr_generated != 0 { lines.push(format!("ANR FG (beta) {}x, software pacing {}", self.anr_generated + 1, self.fg_pacing)); }
        else if self.radeon_fg_dir.is_some() { lines.push("Radeon DLSS-G 2x, software pacing".into()); }
        else if self.xefg.is_some() { lines.push("Intel XeFG 2x, software pacing".into()); }
        else if self.amd_fg { lines.push("AMD FSR frame generation 2x, software pacing".into()); }
        else if self.motion_fg { lines.push("motion frame generation 2x, software pacing".into()); }
        match self.anti_lag {
            1 => lines.push("AMD Anti-Lag off".into()),
            2 => lines.push("AMD Anti-Lag: the driver's".into()),
            3 => lines.push("AMD Anti-Lag: vkx's pacer".into()),
            _ => {}
        }
        if self.reflex != 0 || self.dlss.fg != 0 {
            lines.push(format!("reflex {} software FG pacing {}", match self.reflex {
                1 => "off", 2 => "boost", _ => "on",
            }, self.fg_pacing));
        }
        if self.capture { lines.push(format!("capture {}", self.capture_summary())); }
        let d = self.diagnostics;
        if d.recording_flags & PERFORMANCE_HISTORY != 0 {
            lines.push("performance history: last 60 seconds".into());
        }
        let flags = d.recording_flags & !PERFORMANCE_HISTORY;
        if flags & PUSH_PROBES != 0 {
            lines.push(format!("push probes proven_paths={} compute_reemit={} null_table_guard={} nv_diagnostics={} push_history={}",
                flags & PROVEN_PATHS != 0, flags & COMPUTE_REEMIT != 0, flags & NULL_TABLE_GUARD != 0,
                flags & NV_DIAGNOSTICS != 0, flags & PUSH_HISTORY != 0));
        }
        let flags = flags & !PUSH_PROBES;
        if flags & !0x3fff != 0 || self.no_batch_shader != 0 {
            lines.push(format!("compute controls indirect_guard={} descriptor_guard={} heap_watch={} no_update_compaction={} loop_guard={} sampler_faults={} no_batch_shader={:016x}",
                flags & INDIRECT_GUARD != 0, flags & DESCRIPTOR_GUARD != 0, flags & HEAP_WATCH != 0,
                flags & NO_UPDATE_COMPACTION != 0, flags & LOOP_GUARD != 0, flags & SAMPLER_FAULTS != 0,
                self.no_batch_shader));
        }
        if flags != 0 {
            lines.push(format!("recording probe reemit=0x{:03x} late_reset={} no_compute_batch={} indirect_sentinel={}",
                               flags & DRAW_GROUPS, flags & LATE_RESET != 0, flags & NO_COMPUTE_BATCH != 0,
                               flags & INDIRECT_SENTINEL != 0));
        }
        if d != Default::default() {
            lines.push(format!("probes {} history {} checkpoints {} sync validation {}",
                               d.log_probes, d.fault_history, d.fault_checkpoints, d.sync_validation));
        }
        lines
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// A folder with a stand-in DLSS library, so DLSS settings do not depend on this machine's.
    fn dlss_files() -> &'static str {
        static DIR: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        DIR.get_or_init(|| {
            let d = std::env::temp_dir().join(format!("nativ64-vkx-dlss-{}", std::process::id()));
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("libnvidia-ngx-dlss.so.310.9.16"), b"").unwrap();
            d.to_string_lossy().into_owned()
        })
    }

    fn profile(pairs: &[(&str, &str)]) -> (Vec<(&'static str, String)>, Vec<String>) {
        let map: std::collections::HashMap<String, String> =
            pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        gfx_profile(&|k: &str| map.get(k).cloned())
    }

    #[test]
    fn the_performance_profile_defaults_to_auto_split_and_auto_rt_pool() {
        // Auto splits without lists (learned write facts); the pool overlap decision is left to vkx (by VRAM).
        let split_auto = |vars: &[(&str, String)]| {
            let keys: Vec<_> = vars.iter().map(|(k, _)| *k).collect();
            keys == ["GFX_SPLIT_GEOMETRY", "GFX_SPLIT_ZEROCUT", "GFX_RT_POOL_BACKWARD_WINDOWS"] && vars[2].1 == "auto"
        };
        let (vars, notes) = profile(&[]);
        assert!(split_auto(&vars));
        assert!(notes[0].contains("learned write facts"));
        let (vars, _) = profile(&[("NATIV64_VKX_SPLIT_GEOMETRY", "auto"), ("NATIV64_VKX_RT_POOL_UNALIAS", "auto")]);
        assert!(split_auto(&vars));
        // On forces both, lists or not.
        let (vars, notes) = profile(&[("NATIV64_VKX_SPLIT_GEOMETRY", "on"), ("NATIV64_VKX_RT_POOL_UNALIAS", "on")]);
        let keys: Vec<_> = vars.iter().map(|(k, _)| *k).collect();
        assert_eq!(keys, ["GFX_SPLIT_GEOMETRY", "GFX_SPLIT_ZEROCUT", "GFX_RT_POOL_BACKWARD_WINDOWS"]);
        assert_eq!(vars[0].1.split(',').count(), 6);
        assert_eq!(vars[2].1, "1");
        assert!(notes[0].contains("no program lists"));
        let (vars, _) = profile(&[("NATIV64_VKX_SPLIT_GEOMETRY", "off"), ("NATIV64_VKX_RT_POOL_UNALIAS", "off")]);
        assert!(vars.is_empty());
    }

    #[test]
    fn texture_lod_bias_is_resolved_for_vkx() {
        let bias = |pairs: &[(&str, &str)]| {
            let (vars, notes) = profile(pairs);
            (vars.iter().find(|(k, _)| *k == "GFX_TEXTURE_LOD_BIAS").map(|(_, v)| v.clone()), notes)
        };
        assert_eq!(bias(&[]).0, None);
        assert_eq!(bias(&[("NATIV64_VKX_TEXTURE_LOD_BIAS", "off")]).0, None);
        assert_eq!(bias(&[("NATIV64_VKX_TEXTURE_LOD_BIAS", "-1")]).0.as_deref(), Some("-1.000"));
        let auto = [("NATIV64_VKX_TEXTURE_LOD_BIAS", "auto"), ("NATIV64_VKX_UPSCALER", "dlss"), ("NATIV64_VKX_UPSCALER_SCALE", "0.6666667")];
        assert_eq!(bias(&auto).0.as_deref(), Some("-0.585"));
        let native = [("NATIV64_VKX_TEXTURE_LOD_BIAS", "auto"), ("NATIV64_VKX_UPSCALER", "dlss"), ("NATIV64_VKX_UPSCALER_SCALE", "1")];
        let (v, notes) = bias(&native);
        assert_eq!(v, None);
        assert!(notes.iter().any(|n| n.contains("auto: +0.000")));
        let off = [("NATIV64_VKX_TEXTURE_LOD_BIAS", "auto"), ("NATIV64_VKX_UPSCALER", "off"), ("NATIV64_VKX_UPSCALER_SCALE", "0.5")];
        assert_eq!(bias(&off).0, None);
        let (v, notes) = bias(&[("NATIV64_VKX_TEXTURE_LOD_BIAS", "sharp")]);
        assert_eq!(v, None);
        assert!(notes.iter().any(|n| n.contains("not off, auto or a number")));
    }

    #[test]
    fn adaptive_resolution_is_opt_in_with_its_start_and_floor() {
        let get = |vars: &[(&str, String)], k: &str| vars.iter().find(|(n, _)| *n == k).map(|(_, v)| v.clone());
        let (vars, _) = profile(&[("NATIV64_VKX_ADAPTIVE_RES_START", "80")]);
        assert_eq!(get(&vars, "GFX_ADAPTIVE_RES"), None);
        assert_eq!(get(&vars, "GFX_ADAPTIVE_RES_START"), None, "the start needs the switch on");
        let (vars, _) = profile(&[("NATIV64_VKX_ADAPTIVE_RES", "off")]);
        assert_eq!(get(&vars, "GFX_ADAPTIVE_RES"), None);
        let (vars, notes) = profile(&[("NATIV64_VKX_ADAPTIVE_RES", "on")]);
        assert_eq!(get(&vars, "GFX_ADAPTIVE_RES").as_deref(), Some("1"));
        assert_eq!(get(&vars, "GFX_ADAPTIVE_RES_START"), None);
        assert!(!notes.iter().any(|n| n.contains("ADAPTIVE")));
        let (vars, _) = profile(&[
            ("NATIV64_VKX_ADAPTIVE_RES", "on"),
            ("NATIV64_VKX_ADAPTIVE_RES_START", "0.775"),
            ("NATIV64_VKX_ADAPTIVE_RES_FLOOR", "60%"),
        ]);
        assert_eq!(get(&vars, "GFX_ADAPTIVE_RES_START").as_deref(), Some("78"));
        assert_eq!(get(&vars, "GFX_ADAPTIVE_RES_FLOOR").as_deref(), Some("60"));
        let (vars, notes) =
            profile(&[("NATIV64_VKX_ADAPTIVE_RES", "on"), ("NATIV64_VKX_ADAPTIVE_RES_START", "150")]);
        assert_eq!(get(&vars, "GFX_ADAPTIVE_RES_START"), None);
        assert!(notes.iter().any(|n| n.contains("NATIV64_VKX_ADAPTIVE_RES_START=150")), "{notes:?}");
    }

    #[test]
    fn radeon_memory_steering_and_the_carry_guard_pass_on_only_their_non_default() {
        let has = |vars: &[(&str, String)], name: &str, value: &str| vars.iter().any(|(n, v)| *n == name && v == value);
        let none = profile(&[]).0;
        assert!(!none.iter().any(|(n, _)| *n == "GFX_AMDGPU_STEER" || *n == "GFX_CARRY_GUARD"));
        assert!(has(&profile(&[("NATIV64_VKX_AMDGPU_STEER", "on")]).0, "GFX_AMDGPU_STEER", "1"));
        assert!(!profile(&[("NATIV64_VKX_AMDGPU_STEER", "off")]).0.iter().any(|(n, _)| *n == "GFX_AMDGPU_STEER"));
        assert!(has(&profile(&[("NATIV64_VKX_CARRY_GUARD", "off")]).0, "GFX_CARRY_GUARD", "0"));
        assert!(!profile(&[("NATIV64_VKX_CARRY_GUARD", "on")]).0.iter().any(|(n, _)| *n == "GFX_CARRY_GUARD"));
    }

    #[test]
    fn the_anr_scene_cut_hold_is_on_unless_turned_off() {
        let has = |vars: &[(&str, String)]| vars.iter().any(|(n, v)| *n == "GFX_FG_CUT_HOLD" && v == "0");
        assert!(!has(&profile(&[]).0));
        assert!(!has(&profile(&[("NATIV64_VKX_FG_CUT_HOLD", "on")]).0));
        assert!(has(&profile(&[("NATIV64_VKX_FG_CUT_HOLD", "off")]).0));
    }

    #[test]
    fn dlss_on_compute_is_opt_in_and_not_with_frame_generation() {
        let has = |vars: &[(&str, String)], k: &str| vars.iter().any(|(n, _)| *n == k);
        let (vars, _) = profile(&[("NATIV64_VKX_DLSS_COMPUTE", "on")]);
        assert!(has(&vars, "GFX_MB_P3") && has(&vars, "GFX_P3_HOLE"));
        let (vars, _) = profile(&[("NATIV64_VKX_DLSS_COMPUTE", "on"), ("NATIV64_VKX_DLSS_FG", "off")]);
        assert!(has(&vars, "GFX_MB_P3"));
        let (vars, notes) = profile(&[("NATIV64_VKX_DLSS_COMPUTE", "on"), ("NATIV64_VKX_DLSS_FG", "2x")]);
        assert!(!has(&vars, "GFX_MB_P3") && notes.iter().any(|n| n.contains("frame generation")));
        assert!(!has(&profile(&[]).0, "GFX_MB_P3"));
    }

    #[test]
    fn split_lists_come_from_their_folder_or_beside_the_shader_pack() {
        let dir = std::env::temp_dir().join(format!("nativ64-split-lists-{}", std::process::id()));
        let (pack, lists) = (dir.join("vkx-shaders"), dir.join("split-geometry"));
        std::fs::create_dir_all(&pack).unwrap();
        std::fs::create_dir_all(&lists).unwrap();
        for f in ["storefree.txt", "nobufwrite.txt"] {
            std::fs::write(lists.join(f), "0004778ef9715cda\n").unwrap();
        }
        let find = |vars: &[(&str, String)], k: &str| vars.iter().find(|(n, _)| *n == k).map(|(_, v)| v.clone());
        let (vars, notes) = profile(&[("NATIV64_VKX_SHADERS", pack.to_str().unwrap())]);
        assert!(find(&vars, "GFX_SPLIT_STOREFREE").unwrap().ends_with("split-geometry/storefree.txt"));
        assert!(notes.is_empty());
        let (vars, _) = profile(&[("NATIV64_VKX_SPLIT_LISTS", lists.to_str().unwrap())]);
        assert!(find(&vars, "GFX_SPLIT_NOBUFWRITE").unwrap().ends_with("nobufwrite.txt"));
        let (vars, notes) = profile(&[("NATIV64_VKX_SPLIT_LISTS", pack.to_str().unwrap())]);
        assert!(find(&vars, "GFX_SPLIT_STOREFREE").is_none() && notes[0].contains("no storefree.txt"));
        assert!(find(&vars, "GFX_SPLIT_GEOMETRY").is_some(), "a wrong lists folder still splits");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn env(pairs: &[(&str, &str)]) -> Settings {
        // The shader folder's lookup has its own tests; here it is off unless a test sets it.
        let mut m: HashMap<String, String> = HashMap::from([
            ("NATIV64_VKX_SHADERS".into(), "off".into()),
            ("NATIV64_VKX_DLSS_PATH".into(), dlss_files().into()),
        ]);
        m.extend(pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())));
        from_env(|k| m.get(k).cloned())
    }

    #[test]
    fn without_dlss_files_dlss_and_what_needs_it_are_off() {
        let empty = std::env::temp_dir().join(format!("nativ64-vkx-nodlss-{}", std::process::id()));
        std::fs::create_dir_all(&empty).unwrap();
        let s = env(&[
            ("NATIV64_VKX_UPSCALER", "dlss"),
            ("NATIV64_VKX_DLSS_RR", "on"),
            ("NATIV64_VKX_DLSS_RR_PRETRANSP", "on"),
            ("NATIV64_VKX_DLSS_PATH", empty.to_str().unwrap()),
        ]);
        assert_eq!((s.dlss.sr, s.dlss.rr, s.rr_pretransp), (0, false, false));
        assert_eq!(s.switches().dlss_sr, 0, "no DLSS patches");
        assert!(
            s.notes.iter().any(|n| n.starts_with("NATIV64_VKX_UPSCALER=dlss: no DLSS files") && n.contains(empty.to_str().unwrap())),
            "{:?}",
            s.notes
        );
        // With the files there, DLSS stays on.
        let s = env(&[("NATIV64_VKX_UPSCALER", "dlss"), ("NATIV64_VKX_DLSS_RR", "on")]);
        assert!(s.dlss.sr != 0 && s.dlss.rr);
    }

    #[test]
    fn the_frame_rate_cap_and_the_timing_rules() {
        let s = env(&[]);
        assert_eq!((s.fps_limit, s.switches().fps_limit), (0, 0));
        let s = env(&[("NATIV64_VKX_FRAME_RATE", "60")]);
        assert_eq!(s.switches().fps_limit, 60);
        assert!(s.lines().iter().any(|l| l == "frame rate 60 fps (timing rules on), fov the game's scale 100%"), "{:?}", s.lines());
        let s = env(&[("NATIV64_VKX_FRAME_RATE", "30")]);
        assert!(s.lines().iter().any(|l| l.starts_with("frame rate 30 fps (timing rules off)")));
        let s = env(&[("NATIV64_VKX_FRAME_RATE", "fast")]);
        assert_eq!(s.fps_limit, 0);
        assert!(s.notes.iter().any(|n| n.contains("NATIV64_VKX_FRAME_RATE=fast")), "{:?}", s.notes);
        // Frame generation paces itself.
        let s = env(&[("NATIV64_VKX_FRAME_RATE", "60"), ("NATIV64_VKX_DLSS_FG", "2x")]);
        assert_eq!(s.switches().frame_generation, 1);
    }

    #[test]
    fn the_camera_hook_comes_with_ultrawide_fov_or_dlss_rr_and_fg() {
        assert_eq!(env(&[]).switches().viewport_perspective, 0);
        assert_eq!(env(&[("NATIV64_VKX_RESOLUTION", "2560x1440")]).switches().viewport_perspective, 0);
        assert_eq!(env(&[("NATIV64_VKX_RESOLUTION", "3440x1440")]).switches().viewport_perspective, 1);
        let s = env(&[("NATIV64_VKX_FOV", "75")]);
        assert_eq!((s.switches().fov_deg, s.switches().viewport_perspective), (75, 1));
        let s = env(&[("NATIV64_VKX_FOV_SCALE", "115")]);
        assert_eq!((s.switches().fov_scale_pct, s.switches().viewport_perspective), (115, 1));
        assert_eq!(env(&[("NATIV64_VKX_FOV_SCALE", "100")]).switches().viewport_perspective, 0);
        assert_eq!(env(&[("NATIV64_VKX_DLSS_FG", "3x")]).switches().viewport_perspective, 1);
        let rr = env(&[("NATIV64_VKX_UPSCALER", "dlss"), ("NATIV64_VKX_DLSS_RR", "on")]);
        assert_eq!(rr.switches().viewport_perspective, 1);
        // Out of range: the game's, with a note.
        let s = env(&[("NATIV64_VKX_FOV", "200")]);
        assert_eq!(s.fov_deg, 0);
        assert!(s.notes.iter().any(|n| n.contains("NATIV64_VKX_FOV=200")));
        assert_eq!(env(&[("NATIV64_VKX_FOV", "10")]).fov_deg, 0);
    }

    #[test]
    fn the_game_settings_become_one_spec_in_their_order() {
        assert!(env(&[]).switches().preset_fields.is_null());
        let s = env(&[
            ("NATIV64_VKX_SHARPEN", "off"),
            ("NATIV64_VKX_GI_QUALITY", "ultra"),
            ("NATIV64_VKX_MOTION_BLUR", "preset"),
            ("NATIV64_VKX_LOD_SCALE", "150"),
            ("NATIV64_VKX_RT_SHADOWS", "off"),
            ("NATIV64_VKX_TEXTURE_QUALITY", "huge"),
        ]);
        let sw = s.switches();
        // SAFETY: the leaked spec string.
        let spec = unsafe { std::ffi::CStr::from_ptr(sw.preset_fields) }.to_str().unwrap();
        assert_eq!(spec, "gi_quality=ultra,rt_shadows=off,sharpen=off,lod_scale=150");
        assert!(s.notes.iter().any(|n| n.contains("NATIV64_VKX_TEXTURE_QUALITY=huge")), "{:?}", s.notes);
        assert!(s.lines().iter().any(|l| l == "game settings: gi_quality ultra, rt_shadows off, sharpen off, lod_scale 150"));
        assert_eq!(env(&[("NATIV64_VKX_LOD_SCALE", "10")]).preset_fields, vec![]);
    }

    #[test]
    fn the_pipeline_cache_folder_default_override_and_off() {
        let at = |pairs: &[(&str, &str)]| {
            let mut m: HashMap<String, String> =
                HashMap::from([("NATIV64_VKX_SHADERS".into(), "off".into())]);
            m.extend(pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())));
            from_env(|k| m.get(k).cloned())
        };
        let p = |s: &str| Some(std::path::PathBuf::from(s));
        assert_eq!(
            at(&[("HOME", "/home/somebody")]).pipeline_cache,
            p("/home/somebody/.cache/nativ64/vkx-pipelines")
        );
        assert_eq!(
            at(&[("HOME", "/home/somebody"), ("XDG_CACHE_HOME", "/c")]).pipeline_cache,
            p("/c/nativ64/vkx-pipelines")
        );
        // A relative XDG_CACHE_HOME is not one (the XDG rule).
        assert_eq!(
            at(&[("HOME", "/home/somebody"), ("XDG_CACHE_HOME", "rel")]).pipeline_cache,
            p("/home/somebody/.cache/nativ64/vkx-pipelines")
        );
        let set = at(&[("HOME", "/home/somebody"), ("NATIV64_VKX_PIPELINE_CACHE", "/srv/pc")]);
        assert_eq!(set.pipeline_cache, p("/srv/pc"));
        assert!(set.lines().iter().any(|l| l == "pipelines /srv/pc"));
        let off = at(&[("HOME", "/home/somebody"), ("NATIV64_VKX_PIPELINE_CACHE", "off")]);
        assert_eq!(off.pipeline_cache, None);
        assert!(off.lines().iter().any(|l| l == "pipelines off"));
        assert!(off.notes.is_empty() && set.notes.is_empty());
        // No home at all: no cache, nothing said.
        assert_eq!(at(&[]).pipeline_cache, None);
    }

    #[test]
    fn only_a_selected_geforce_50_can_load_custom_shaders() {
        for (gpu, allowed) in [("NVIDIA GeForce RTX 5070 Ti Laptop GPU", true), ("RTX 5090", true),
                               ("GeForce RTX 5050", true), ("GeForce RTX 5090 D", true), ("RTX 4090", false),
                               ("GeForce RTX 3060", false), ("RTX 5000 Ada Generation", false),
                               ("RTX PRO 5000 Blackwell", false), ("RTX 50900", false), ("AMD Radeon RX 9070", false),
                               ("NVIDIA", false), ("", false)] {
            let s = env(&[("NATIV64_GPU", gpu), ("NATIV64_VKX_SHADERS", "/custom"),
                          ("NATIV64_VKX_CUSTOM_SCOPE", "compute"), ("NATIV64_VKX_NO_COMPUTE_BATCH", "auto")]);
            assert_eq!(s.device_base().shader_overrides.is_some(), allowed, "{gpu}");
            assert_eq!(s.custom_compute_only, allowed, "{gpu}");
            assert_eq!(s.diagnostics.recording_flags & NO_COMPUTE_BATCH, 0, "{gpu}");
        }
    }

    #[test]
    fn shaders_are_translated_unless_a_folder_is_typed() {
        let tmp = std::env::temp_dir().join(format!("n64-vkx-shaders-{}", std::process::id()));
        let pkg = tmp.join("pkg");
        let data = tmp.join("data");
        let release = pkg.join("nativ64/target/larp/release");
        std::fs::create_dir_all(&release).unwrap();
        // Folders where earlier releases found a bundled set are never read now.
        std::fs::create_dir_all(data.join("nativ64/vkx-shaders")).unwrap();
        std::fs::create_dir_all(pkg.join("lib/vkx-shaders")).unwrap();
        let exe = release.join("nativ64-run");
        let at = |pairs: &[(&str, &str)]| {
            let mut m: HashMap<String, String> =
                HashMap::from([("XDG_DATA_HOME".into(), data.to_string_lossy().into_owned()),
                               ("NATIV64_GPU".into(), "GeForce RTX 5060".into())]);
            m.extend(pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())));
            from_env_at(|k| m.get(k).cloned(), Some(&exe))
        };
        for set in [None, Some(""), Some("off"), Some(" off ")] {
            let s = match set { None => at(&[]), Some(v) => at(&[("NATIV64_VKX_SHADERS", v)]) };
            assert_eq!(s.shader_overrides, None, "{set:?}");
            assert!(s.notes.is_empty(), "{:?}", s.notes);
            assert!(s.lines().iter().any(|l| l == "shaders translator only"));
        }
        assert_eq!(at(&[("NATIV64_VKX_SHADERS", "/x/y")]).shader_overrides, Some("/x/y".into()));
        for model in ["GeForce RTX 4070 Laptop GPU", "NVIDIA", "Radeon RX 9070", ""] {
            let s = at(&[("NATIV64_GPU", model), ("NATIV64_VKX_SHADERS", "/x/y")]);
            assert!(s.shader_overrides.is_none(), "{model}");
            assert!(s.notes.iter().any(|n| n.contains("RTX 50-series")), "{model}");
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn defaults_match_the_renderer_switches() {
        let s = env(&[]);
        assert_eq!(s.dlss, Dlss::default());
        assert_eq!(
            (s.display, s.ultrawide, s.fullscreen, s.width),
            (None, false, false, 0)
        );
        assert!(s.notes.is_empty());
        assert_eq!(s.switches(), Switches::default());
    }

    #[test]
    fn the_launchers_upscaler_and_its_options_map_to_dlss() {
        let s = env(&[
            ("NATIV64_VKX_UPSCALER", "dlss"),
            ("NATIV64_VKX_UPSCALER_SCALE", "0.5"),
            ("NATIV64_VKX_DLSS_PRESET", "M"),
        ]);
        assert_eq!((s.dlss.sr, s.dlss.preset), (4, 13));
        assert_eq!(s.switches().dlss_sr, 1);
        assert_eq!(
            env(&[("NATIV64_VKX_UPSCALER", "dlss")]).dlss.sr,
            2,
            "quality when unset"
        );
        assert_eq!(
            env(&[("NATIV64_VKX_UPSCALER", "dlss"), ("NATIV64_VKX_UPSCALER_SCALE", "1")])
                .dlss
                .sr,
            1
        );
        let near = env(&[("NATIV64_VKX_UPSCALER", "dlss"), ("NATIV64_VKX_UPSCALER_SCALE", "0.77")]);
        assert_eq!(near.dlss.sr, 2);
        assert_eq!(near.notes.iter().filter(|n| n.contains("nearest mode")).count(), 1, "{:?}", near.notes);
    }

    #[test]
    fn dlss_defaults_to_preset_e_below_native_only() {
        let preset = |pairs: &[(&str, &str)]| env(pairs).dlss.preset;
        // Default below 100%: E, with a run-log note.
        let q = env(&[("NATIV64_VKX_UPSCALER", "dlss"), ("NATIV64_VKX_UPSCALER_SCALE", "0.6666667")]);
        assert_eq!(q.dlss.preset, 5);
        assert!(q.notes.iter().any(|n| n.contains("preset E")), "{:?}", q.notes);
        assert_eq!(preset(&[("NATIV64_VKX_UPSCALER", "dlss"), ("NATIV64_VKX_UPSCALER_SCALE", "0.5"), ("NATIV64_VKX_DLSS_PRESET", "")]), 5);
        assert_eq!(preset(&[("NATIV64_VKX_UPSCALER", "dlss")]), 5, "quality when the scale is unset");
        // DLAA keeps NGX's choice.
        assert_eq!(preset(&[("NATIV64_VKX_UPSCALER", "dlss"), ("NATIV64_VKX_UPSCALER_SCALE", "1")]), 0);
        // A chosen preset wins, NGX default included.
        assert_eq!(preset(&[("NATIV64_VKX_UPSCALER", "dlss"), ("NATIV64_VKX_UPSCALER_SCALE", "0.5"), ("NATIV64_VKX_DLSS_PRESET", "K")]), 11);
        assert_eq!(preset(&[("NATIV64_VKX_UPSCALER", "dlss"), ("NATIV64_VKX_UPSCALER_SCALE", "0.5"), ("NATIV64_VKX_DLSS_PRESET", "0")]), 0);
        // No DLSS: untouched.
        assert_eq!(preset(&[("NATIV64_VKX_UPSCALER", "fsr"), ("NATIV64_VKX_UPSCALER_SCALE", "0.5")]), 0);
    }

    #[test]
    fn anr_selects_one_generator_without_changing_safe_paths() {
        for gpu in ["Radeon RX 9070 XT", "GeForce RTX 3060", "RTX 4070", "RTX 5090"] {
            for provider in ["fsr", "dlss"] {
                let base = [("NATIV64_VKX_UPSCALER", provider), ("NATIV64_GPU", gpu)];
                let before = env(&base);
                assert_eq!(before.anr_generated, 0);
                for (i, mode) in ["anr", "anr3", "anr4", "anr5", "anr6"].into_iter().enumerate() {
                    let s = env(&[base[0], base[1], ("NATIV64_VKX_MOTION_FG", mode), ("NATIV64_VKX_DLSS_FG", "2x")]);
                    assert_eq!(s.anr_generated, i as u32 + 1);
                    assert!(s.motion_fg && !s.amd_fg && s.xefg.is_none() && s.radeon_fg_dir.is_none());
                    assert_eq!(s.dlss.fg, 0);
                    assert_eq!(s.switches().dlss_hudless_capture, 1);
                    assert_eq!(s.switches().frame_generation, 1);
                    assert_eq!(s.device_base().diagnostics, before.device_base().diagnostics);
                }
            }
        }
        assert!(!env(&[("NATIV64_VKX_MOTION_FG", "anr")]).motion_fg);
        assert!(!env(&[("NATIV64_VKX_MOTION_FG", "anr7"), ("NATIV64_VKX_UPSCALER", "fsr")]).motion_fg);
    }

    #[test]
    fn anr_spacing_is_opt_in_for_both_upscaler_paths() {
        for sr in ["fsr", "dlss"] {
            for (choice, expected) in [("off", false), ("on", true)] {
                let s = env(&[("NATIV64_VKX_UPSCALER", sr), ("NATIV64_VKX_MOTION_FG", "anr4"),
                              ("NATIV64_VKX_FG_PACING", choice)]);
                assert_eq!(s.fg_pacing, expected);
                assert!(!s.device_base().fg_pacing);
                assert_eq!(s.dlss.fg, 0);
            }
        }
    }

    #[test]
    fn motion_generation_needs_fsr_and_enables_hud_capture_without_ngx() {
        let sdk = ("NATIV64_VKX_MOTION_FG", "amd");
        assert!(!env(&[sdk]).amd_fg);
        let amd = env(&[sdk, ("NATIV64_VKX_UPSCALER", "fsr4")]);
        assert!(amd.amd_fg && amd.motion_fg);
        assert_eq!(amd.switches().frame_generation, 1);
        assert_eq!(amd.switches().dlss_hudless_capture, 1);
        let fg = ("NATIV64_VKX_MOTION_FG", "on");
        assert!(!env(&[fg]).motion_fg);
        assert!(!env(&[fg, ("NATIV64_VKX_UPSCALER", "dlss")]).motion_fg);
        let s = env(&[fg, ("NATIV64_VKX_UPSCALER", "fsr")]);
        assert!(s.motion_fg);
        assert_eq!(s.dlss.fg, 0);
        assert_eq!(s.switches().frame_generation, 1);
        assert_eq!(s.switches().dlss_hudless_capture, 1);
    }

    #[test]
    fn anti_lag_modes() {
        assert_eq!(env(&[]).anti_lag, 0);
        assert_eq!(env(&[("NATIV64_VKX_ANTI_LAG", "on")]).anti_lag, 0);
        assert_eq!(env(&[("NATIV64_VKX_ANTI_LAG", "off")]).anti_lag, 1);
        assert_eq!(env(&[("NATIV64_VKX_ANTI_LAG", "0")]).anti_lag, 1);
        assert_eq!(env(&[("NATIV64_VKX_ANTI_LAG", "driver")]).anti_lag, 2);
        assert_eq!(env(&[("NATIV64_VKX_ANTI_LAG", "vkx")]).anti_lag, 3);
        let odd = env(&[("NATIV64_VKX_ANTI_LAG", "max")]);
        assert_eq!(odd.anti_lag, 0);
        assert!(odd.notes.iter().any(|n| n.contains("NATIV64_VKX_ANTI_LAG")));
    }

    #[test]
    fn fsr_uses_the_ffx_hooks_and_not_ngx() {
        let s = env(&[("NATIV64_VKX_UPSCALER", "fsr4"), ("NATIV64_VKX_FSR4_LIBRARY", "/not-installed/lib.so"),
                       ("NATIV64_VKX_DLSS_RR", "on"), ("NATIV64_VKX_DLSS_FG", "2x")]);
        assert_eq!(s.fsr.version, 3);
        assert_eq!(s.switches().dlss_sr, 1);
        assert_eq!((s.dlss.sr, s.dlss.fg, s.dlss.rr), (0, 0, false));
        assert!(s.notes.iter().any(|n| n.contains("using FSR 3.1")));
        for (value, scale) in [("0.77", 0.77), ("NaN", 2.0/3.0), ("1.5", 2.0/3.0)] {
            let s = env(&[("NATIV64_VKX_UPSCALER", "fsr"), ("NATIV64_VKX_UPSCALER_SCALE", value)]);
            assert_eq!(s.fsr.scale, scale);
            assert_eq!(s.fsr.version, 3);
        }
        assert_eq!(env(&[("NATIV64_VKX_DLSS_PRESET", "0")]).dlss.preset, 0);
        assert_eq!(env(&[("NATIV64_VKX_DLSS_PRESET", "A")]).dlss.preset, 1);
    }

    #[test]
    fn three_two_and_radar_are_opt_in() {
        let zoom = "NATIV64_VKX_MINIMAP_ZOOM";
        assert_eq!(env(&[]).minimap_zoom, 5);
        assert_eq!(env(&[(zoom, "11")]).minimap_zoom, 5);
        assert_eq!(env(&[(zoom, "10")]).minimap_zoom, 10);
        for size in ["1920x1280", "3000x2000", "3840x2560"] {
            let sw = env(&[("NATIV64_VKX_RESOLUTION", size)]).switches();
            assert_eq!((sw.ultrawide, sw.viewport_perspective, sw.interface_plane), (1, 1, 1));
        }
        for size in [(1920,1080), (3843,2562), (1200,800), (1200,750), (3842,2401)] { assert!(!ultrawide_size(size)); }
        for size in ["1280x800", "1920x1200", "2560x1600", "3840x2400"] {
            let sw = env(&[("NATIV64_VKX_RESOLUTION", size)]).switches();
            assert_eq!((sw.ultrawide, sw.viewport_perspective, sw.interface_plane, sw.hud_edges), (1, 1, 1, 0), "{size}");
        }
    }

    #[test]
    fn the_output_resolution_drives_the_display_and_ultrawide_rules() {
        let s = env(&[("NATIV64_VKX_RESOLUTION", "2560x1440")]);
        let sw = s.switches();
        assert_eq!(
            (sw.display_width, sw.display_height, sw.ultrawide),
            (2560, 1440, 0)
        );
        let s = env(&[("NATIV64_VKX_RESOLUTION", "3440x1440")]);
        let sw = s.switches();
        assert_eq!(
            (sw.display_width, sw.display_height, sw.ultrawide),
            (3440, 1440, 1)
        );
        // larp's radar placement is larp's alone: vkx's own placement decides (automatic: edges).
        let larp = env(&[
            ("NATIV64_VKX_RESOLUTION", "5120x1440"),
            ("LARP_HUD_PLACEMENT", "centered"),
        ]);
        assert_eq!((larp.switches().ultrawide, larp.switches().hud_edges), (1, 1));
        assert!(larp.notes.is_empty());
    }

    #[test]
    fn the_hud_goes_to_the_screen_edges_with_ultrawide_and_the_plane() {
        let edges = "NATIV64_VKX_HUD_PLACEMENT";
        let sw = env(&[("NATIV64_VKX_RESOLUTION", "3440x1440"), (edges, "screen edges")]).switches();
        assert_eq!((sw.ultrawide, sw.interface_plane, sw.hud_edges, sw.hud_scale_pct), (1, 1, 1, 100));
        let centred = env(&[("NATIV64_VKX_RESOLUTION", "3440x1440"), (edges, "centered")]);
        assert_eq!(centred.switches().hud_edges, 0);
        assert!(centred.notes.is_empty());
        // Automatic (and unset): the edges at an ultrawide size, centred at any other, no note.
        for auto in [None, Some("auto")] {
            let with = |res: &'static str| {
                let mut vars = vec![("NATIV64_VKX_RESOLUTION", res)];
                vars.extend(auto.map(|v| (edges, v)));
                env(&vars)
            };
            let wide = with("3440x1440");
            assert_eq!(wide.switches().hud_edges, 1);
            assert!(wide.notes.is_empty());
            for res in ["2560x1440", "1920x1080", "3840x2160", "3000x2000"] {
                let normal = with(res);
                assert_eq!(normal.switches().hud_edges, 0, "{res}");
                assert!(normal.notes.is_empty(), "{res}");
            }
        }
        let auto_no_plane = env(&[
            ("NATIV64_VKX_RESOLUTION", "3440x1440"),
            ("NATIV64_VKX_INTERFACE_PLANE", "off"),
        ]);
        assert_eq!(auto_no_plane.switches().hud_edges, 0);
        let no_plane = env(&[
            ("NATIV64_VKX_RESOLUTION", "3440x1440"),
            (edges, "screen edges"),
            ("NATIV64_VKX_INTERFACE_PLANE", "off"),
        ]);
        assert_eq!(no_plane.switches().hud_edges, 0);
        assert!(no_plane.notes[0].contains("Menu and HUD scaling"));
        let narrow = env(&[("NATIV64_VKX_RESOLUTION", "2560x1440"), (edges, "screen edges")]);
        assert_eq!(narrow.switches().hud_edges, 0);
        assert!(narrow.notes[0].contains("ultrawide"));
        let unknown = env(&[("NATIV64_VKX_RESOLUTION", "3440x1440"), (edges, "left")]);
        assert_eq!(unknown.switches().hud_edges, 1);
        assert!(unknown.notes[0].contains("not one of") && unknown.notes[0].ends_with("; auto"));
        let three_two = env(&[("NATIV64_VKX_RESOLUTION", "3000x2000"), (edges, "screen edges")]);
        assert_eq!((three_two.switches().ultrawide, three_two.switches().hud_edges), (1, 0));
        assert!(three_two.notes[0].contains("ultrawide"));
    }

    #[test]
    fn the_window_and_card_go_to_the_device() {
        let s = env(&[
            ("NATIV64_WINDOW", "fullscreen"),
            ("NATIV64_GPU", "RTX 5090"),
        ]);
        assert!(s.fullscreen);
        assert_eq!(s.device_name.as_deref(), Some("RTX 5090"));
        let s = env(&[("NATIV64_WINDOW", "windowed:1600x900")]);
        assert_eq!((s.width, s.height, s.fullscreen), (1600, 900, false));
        let s = env(&[
            ("NATIV64_WINDOW", "fullscreen"),
            ("NATIV64_WINDOW_SIZE", "1920x1080"),
        ]);
        assert_eq!((s.width, s.height, s.fullscreen), (1920, 1080, false));
    }

    #[test]
    fn vkxs_own_knobs() {
        let s = env(&[
            ("NATIV64_VKX_UPSCALER", "dlss"),
            ("NATIV64_VKX_PRESET", "ultra"),
            ("NATIV64_VKX_DLSS_FG", "3x"),
            ("NATIV64_VKX_DLSS_RR", "on"),
            ("NATIV64_VKX_DLSS_NR", "on"),
            ("NATIV64_VKX_DLSS_NR_DLL", "/games/x/nvngx_dlssnr.dll"),
            ("NATIV64_VKX_CHECKING", "on"),
        ]);
        assert_eq!((s.dlss.fg, s.dlss.rr, s.dlss.nr), (2, true, true));
        assert_eq!(
            s.dlss.nr_dll.as_deref(),
            Some(std::path::Path::new("/games/x/nvngx_dlssnr.dll"))
        );
        let sw = s.switches();
        assert_eq!(
            (sw.checking, sw.dlss_rr_capture, sw.dlss_hudless_capture),
            (1, 1, 1)
        );
        // SAFETY: the switches keep a 'static string.
        assert_eq!(
            unsafe { std::ffi::CStr::from_ptr(sw.graphics_preset) }
                .to_str()
                .unwrap(),
            "ultra"
        );
        // RR without DLSS super resolution: off, said.
        let s = env(&[("NATIV64_VKX_DLSS_RR", "on")]);
        assert!(!s.dlss.rr && s.notes[0].contains("needs DLSS"));
        let s = env(&[("NATIV64_VKX_DLSS_RR_PRETRANSP", "on")]);
        assert!(!s.rr_pretransp && s.notes[0].contains("needs DLSS"));
        assert_eq!(s.switches().dlss_rr_pretransp_capture, 0);
        let s = env(&[("NATIV64_VKX_UPSCALER", "dlss"), ("NATIV64_VKX_DLSS_RR_PRETRANSP", "on")]);
        assert!(s.rr_pretransp && !s.notes.iter().any(|n| n.contains("needs DLSS")), "{:?}", s.notes);
        assert_eq!(s.switches().dlss_rr_pretransp_capture, 1);
        assert_eq!(env(&[("NATIV64_VKX_UPSCALER", "dlss")]).switches().dlss_rr_pretransp_capture, 0, "off by default");
        // medium is vkx's default preset: none written.
        assert_eq!(
            env(&[("NATIV64_VKX_PRESET", "medium")]).graphics_preset,
            None
        );
    }

    #[test]
    fn the_overlay_takes_its_level_corner_and_building_line() {
        let s = env(&[]);
        assert_eq!(s.hud, Hud { level: 0, corner: 0, transparency: 10, compile_notice: true });
        let s = env(&[
            ("NATIV64_VKX_HUD", "full"),
            ("NATIV64_VKX_HUD_CORNER", "bottom-right"),
            ("NATIV64_VKX_HUD_TRANSPARENCY", "75"),
            ("NATIV64_VKX_BUILD_NOTICE", "off"),
        ]);
        assert_eq!(s.hud, Hud { level: 3, corner: 3, transparency: 75, compile_notice: false });
        assert!(s.lines().iter().any(|l| l == "overlay full at bottom-right (F9 steps it: off, bar, fps, frame, full), building-shaders line off, background transparency 75%"));
        // Every level by name, at vkx.h's numbers: the bar is the newest and the highest.
        for (name, level) in [("off", 0), ("fps", 1), ("frame", 2), ("full", 3), ("bar", 4)] {
            assert_eq!(env(&[("NATIV64_VKX_HUD", name)]).hud.level, level, "{name}");
        }
        let s = env(&[("NATIV64_VKX_HUD", "bar"), ("NATIV64_VKX_HUD_CORNER", "bottom-left")]);
        assert!(s.notes.is_empty(), "{:?}", s.notes);
        assert!(s.lines().iter().any(|l| l.starts_with("overlay bar at bottom-left (F9 steps it: off, bar, fps, frame, full)")));
        // A library from before the bar would take it as off: it starts at the frame rate.
        use crate::device::{HUD_BAR, hud_level_for};
        assert_eq!((hud_level_for(HUD_BAR, 50), hud_level_for(HUD_BAR, 51), hud_level_for(HUD_BAR, 60)), (1, 4, 4));
        for level in 0..4 {
            assert_eq!((hud_level_for(level, 19), hud_level_for(level, 51)), (level, level));
        }
        for value in ["0", "25", "50", "100"] {
            assert_eq!(env(&[("NATIV64_VKX_HUD_TRANSPARENCY", value)]).hud.transparency.to_string(), value);
        }
        for value in ["-1", "101", "half"] {
            let bad = env(&[("NATIV64_VKX_HUD_TRANSPARENCY", value)]);
            assert_eq!(bad.hud.transparency, 10);
            assert_eq!(bad.notes.len(), 1);
        }
        let s = env(&[("NATIV64_VKX_HUD", "loud"), ("NATIV64_VKX_HUD_CORNER", "middle")]);
        assert_eq!((s.hud.level, s.hud.corner), (0, 0));
        assert_eq!(s.notes.len(), 2, "{:?}", s.notes);
    }

    #[test]
    fn a_named_screen_means_full_screen_there() {
        assert_eq!(env(&[]).output, None);
        assert_eq!(env(&[("NATIV64_OUTPUT", " ")]).output, None);
        let s = env(&[
            ("NATIV64_WINDOW_SIZE", "1600x900"),
            ("NATIV64_OUTPUT", "HDMI-A-1"),
        ]);
        assert_eq!(s.output.as_deref(), Some("HDMI-A-1"));
        assert!(s.fullscreen);
        assert!(s.lines().iter().any(|l| l == "window fullscreen on HDMI-A-1"), "{:?}", s.lines());
    }

    #[test]
    fn effects_are_independent_and_only_explicit_off_changes_the_image() {
        assert_eq!(env(&[]).disabled_effects, Default::default());
        let e = env(&[("NATIV64_VKX_VIGNETTE", "off"), ("NATIV64_VKX_DEPTH_OF_FIELD", "on"),
                      ("NATIV64_VKX_HEAT_HAZE", "bad")]).disabled_effects;
        assert!(e.vignette && !e.depth_of_field && !e.heat_haze);
        let e = env(&[("NATIV64_VKX_DEPTH_OF_FIELD", "off"), ("NATIV64_VKX_HEAT_HAZE", "0")]).disabled_effects;
        assert!(!e.vignette && e.depth_of_field && e.heat_haze);
    }

    #[test]
    fn push_probes_are_independent_runtime_switches() {
        for (name, bit) in [("COMPUTE_REEMIT", COMPUTE_REEMIT), ("NULL_TABLE_GUARD", NULL_TABLE_GUARD),
                            ("NV_DIAGNOSTICS", NV_DIAGNOSTICS), ("PUSH_HISTORY", PUSH_HISTORY)] {
            // (PROVEN_PATHS is checked below: unlike these, it reaches Prepare.)
            let s = env(&[(&format!("NATIV64_VKX_{name}"), "on")]);
            assert_eq!(s.diagnostics.recording_flags, bit, "{name}");
            // Prepare builds the same shaders: none of these change a translation.
            assert_eq!(s.device_base().diagnostics.recording_flags, 0, "{name}");
            assert!(s.lines().iter().any(|l| l.starts_with("push probes")), "{name}");
        }
        assert_eq!(env(&[]).diagnostics.recording_flags & PUSH_PROBES, 0);
        // The vkd3d-proton paths change translations: Prepare must build the same ones.
        let s = env(&[("NATIV64_VKX_PROVEN_PATHS", "on")]);
        assert_eq!(s.diagnostics.recording_flags, PROVEN_PATHS);
        assert_eq!(s.device_base().diagnostics.recording_flags, PROVEN_PATHS);
        // Elsewhere the refresh and guard stay off unless chosen.
        assert_eq!(env(&[("NATIV64_GPU", "RTX 5090"), ("NATIV64_VKX_REEMIT", "auto"),
                         ("NATIV64_VKX_INDIRECT_GUARD", "auto")]).diagnostics.recording_flags, 0);
        assert!(s.lines().iter().any(|l| l.contains("proven_paths=true")));
    }

    #[test]
    fn compute_controls_are_independent_and_prepare_only_instruments_shaders() {
        for (i, name) in ["INDIRECT_GUARD", "DESCRIPTOR_GUARD", "HEAP_WATCH", "NO_UPDATE_COMPACTION",
                          "LOOP_GUARD", "SAMPLER_FAULTS"].into_iter().enumerate() {
            let s = env(&[(&format!("NATIV64_VKX_{name}"), "on")]);
            let bit = 0x4000 << i;
            assert_eq!(s.diagnostics.recording_flags, bit);
            assert_eq!(s.device_base().diagnostics.recording_flags, bit & SHADER_PROBES);
            assert!(!s.checking && !s.capture);
        }
        let s = env(&[("NATIV64_VKX_NO_BATCH_SHADER", "0xabcdef0123456789")]);
        assert_eq!(s.no_batch_shader, 0xabcdef0123456789);
        assert_eq!(s.diagnostics.recording_flags, 0);
        assert_eq!(s.device_base().no_batch_shader, 0);
        for bad in ["1234", "0000000000000000", "zbcdef0123456789", "+bcdef0123456789"] {
            assert_eq!(env(&[("NATIV64_VKX_NO_BATCH_SHADER", bad)]).no_batch_shader, 0);
        }
    }

    #[test]
    fn performance_options_keep_prepare_and_play_on_the_same_shader_scope() {
        assert_eq!(env(&[("NATIV64_VKX_RT_POOL_LOOKBACK", "9")]).rt_pool_lookback, 0);
        assert_eq!(env(&[("NATIV64_VKX_RT_POOL_LOOKBACK", "4")]).rt_pool_lookback, 4);
        for (value, mode) in [("off", 1), ("on", 0), ("boost", 2), ("bad", 0)] {
            let s = env(&[("NATIV64_GPU", "RTX 5080"), ("NATIV64_VKX_REFLEX", value), ("NATIV64_VKX_FG_PACING", "on"),
                          ("NATIV64_VKX_DLSS_FG", "2x"), ("NATIV64_VKX_SHADERS", "custom-dir"),
                          ("NATIV64_VKX_CUSTOM_SCOPE", "compute")]);
            assert_eq!(s.reflex, mode);
            assert!(s.fg_pacing && s.custom_compute_only);
            let base = s.device_base();
            assert!(base.custom_compute_only && !base.fg_pacing && base.reflex == 0);
        }
        let s = env(&[("NATIV64_VKX_FG_PACING", "on"), ("NATIV64_VKX_CUSTOM_SCOPE", "compute")]);
        assert!(!s.fg_pacing && !s.custom_compute_only && s.reflex == 0);
    }

    #[test]
    fn batching_is_always_on_and_ignores_the_old_switch() {
        for (shaders, setting, disabled) in [("off", "auto", false), ("custom-dir", "auto", false),
                                              ("off", "off", false), ("custom-dir", "on", false), ("off", "on", false)] {
            let s = env(&[("NATIV64_GPU", "RTX 5090"), ("NATIV64_VKX_SHADERS", shaders), ("NATIV64_VKX_NO_COMPUTE_BATCH", setting),
                          ("NATIV64_VKX_REEMIT", "reported")]);
            assert_eq!(s.diagnostics.recording_flags & NO_COMPUTE_BATCH != 0, disabled);
            assert_eq!(s.diagnostics.recording_flags & !NO_COMPUTE_BATCH, DRAW_GROUPS | LATE_RESET);
            assert_eq!(s.device_base().diagnostics, Default::default());
        }
        let missing = env(&[("NATIV64_VKX_SHADERS", ""), ("NATIV64_VKX_NO_COMPUTE_BATCH", "auto")]);
        assert!(missing.shader_overrides.is_none());
        assert_eq!(missing.diagnostics.recording_flags, 0);
    }

    #[test]
    fn rtx_compatibility_defaults_are_model_specific_and_overridable() {
        for gpu in ["GeForce RTX 3060", "NVIDIA GeForce RTX 3080 Ti", "RTX 4090 D", "GeForce RTX 4070 Laptop GPU"] {
            // A normal profile: Safe Vulkan Paths and SDR only, no slowing diagnostics.
            let s = env(&[("NATIV64_GPU", gpu), ("NATIV64_VKX_REEMIT", "auto"),
                          ("NATIV64_VKX_INDIRECT_GUARD", "auto"), ("NATIV64_VKX_HDR", "auto")]);
            assert_eq!(s.diagnostics.recording_flags, PROVEN_PATHS);
            assert!(!s.profile_lazy && s.hdr == 2 && s.shader_overrides.is_none());
            assert_eq!(s.device_base().diagnostics.recording_flags, PROVEN_PATHS);
            let manual = env(&[("NATIV64_GPU", gpu), ("NATIV64_VKX_REEMIT", "off"), ("NATIV64_VKX_HDR", "on"),
                               ("NATIV64_VKX_PROFILE_LAZY", "off"), ("NATIV64_VKX_INDIRECT_GUARD", "off"),
                               ("NATIV64_VKX_PROVEN_PATHS", "off")]);
            assert!(!manual.profile_lazy && manual.hdr == 1);
            // Safe Vulkan Paths cannot be turned off here.
            assert_eq!(manual.diagnostics.recording_flags, PROVEN_PATHS);
            // The RTX 30/40 diagnostics profile's values give what the automatic path used to.
            let diag = env(&[("NATIV64_GPU", gpu), ("NATIV64_VKX_REEMIT", "reported"),
                             ("NATIV64_VKX_INDIRECT_GUARD", "on"), ("NATIV64_VKX_PROFILE_LAZY", "on")]);
            assert_eq!(diag.diagnostics.recording_flags & (DRAW_GROUPS | LATE_RESET | INDIRECT_GUARD | PROVEN_PATHS),
                       DRAW_GROUPS | LATE_RESET | INDIRECT_GUARD | PROVEN_PATHS);
            assert!(diag.profile_lazy);
        }
        for gpu in ["NVIDIA", "NVIDIA GeForce RTX 5090", "RTX 4000 Ada Generation", "AMD Radeon RX 9070 XT"] {
            let s = env(&[("NATIV64_GPU", gpu), ("NATIV64_VKX_REEMIT", "auto"), ("NATIV64_VKX_INDIRECT_GUARD", "auto")]);
            assert!(!s.profile_lazy && s.hdr == 0);
            assert_eq!(s.diagnostics.recording_flags, 0);
        }
    }

    #[test]
    fn recording_probes_preserve_each_group_and_do_not_change_prepare() {
        for n in 0..=DRAW_GROUPS {
            assert_eq!(reemit_mask(&format!("0x{n:03x}")), Some(n));
            assert_eq!(reemit_mask(&n.to_string()), Some(n));
        }
        assert_eq!(reemit_mask("all"), Some(0x7ff));
        assert_eq!(reemit_mask("reported"), Some(0xfff));
        for bad in ["0x800", "0xffffffff", "0x", "-1", "all!", "2048", "2foo"] {
            let s = env(&[("NATIV64_VKX_REEMIT", bad)]);
            assert_eq!(s.diagnostics.recording_flags, 0);
            assert!(s.notes.iter().any(|l| l.contains("REEMIT")));
        }
        let s = env(&[("NATIV64_VKX_REEMIT", "0X001"), ("NATIV64_VKX_NO_COMPUTE_BATCH", "on"),
                      ("NATIV64_VKX_INDIRECT_SENTINEL", "on")]);
        assert_eq!(s.diagnostics.recording_flags, 0x2001);
        assert!(!s.capture && !s.checking);
        assert_eq!(s.device_base().diagnostics.recording_flags, 0);
        assert!(!s.device_base().read_env);
        assert!(s.lines().iter().any(|l| l.contains("recording probe reemit=0x001")));
    }

    #[test]
    fn rolling_history_never_changes_prepare_or_the_shader_key() {
        let s = env(&[("NATIV64_VKX_PERFORMANCE_HISTORY", "on")]);
        assert_eq!(s.diagnostics.recording_flags & PERFORMANCE_HISTORY, PERFORMANCE_HISTORY);
        assert_eq!(s.device_base().diagnostics.recording_flags & PERFORMANCE_HISTORY, 0);
        assert_eq!(env(&[]).diagnostics.recording_flags & PERFORMANCE_HISTORY, 0);
    }

    #[test]
    fn packet_capture_is_targeted_bounded_and_play_only() {
        let s = env(&[("NATIV64_VKX_CAPTURE", "on"), ("NATIV64_VKX_RESOLUTION", "1920x1080"),
                      ("NATIV64_VKX_CAPTURE_FRAMES", "busy+0-10"), ("NATIV64_VKX_CAPTURE_SHADERS", "0xabc, 123"),
                      ("NATIV64_VKX_FAULT_HISTORY", "on"), ("NATIV64_VKX_FAULT_CHECKPOINTS", "on"),
                      ("NATIV64_VKX_PROBES", "on"), ("NATIV64_VKX_SYNC_VALIDATION", "on")]);
        assert_eq!(s.capture_summary(), "packets busy+0-10 limit 1 per shader 0000000000000abc,0000000000000123");
        assert_eq!(s.capture_watch(), None);
        assert!(s.lines().contains(&"probes 1 history 1 checkpoints 1 sync validation 1".to_owned()));
        assert_eq!(s.device_base().diagnostics, Default::default());
        assert!(!s.device_base().read_env);
        let off = env(&[("GFX_CAPTURE_PACKET", "1"), ("NATIV64_VKX_CAPTURE_FRAMES", "1-60"),
                        ("GFX_FAULT_HISTORY", "1"), ("NATIV64_VKX_CAPTURE_SHADERS", "aa")]);
        assert!(!off.capture);
        assert_eq!(off.diagnostics, Default::default());
        let frame = env(&[("NATIV64_VKX_CAPTURE", "on"), ("NATIV64_VKX_CAPTURE_FRAMES", "1-60")]);
        assert_eq!(frame.capture_summary(), "frames 1-60 watch off");
    }

    #[test]
    fn invalid_capture_never_expands_to_all_shaders() {
        for (k, v) in [("FRAMES", "all"), ("FRAMES", "9-8"), ("FRAMES", "busy+0-60"),
                       ("FRAMES", "0-4294967295"), ("SHADERS", "1,2,3,4,5,6,7,8,9"),
                       ("SHADERS", "aa,0xaa"), ("SHADERS", "0"), ("SHADERS", "ab,,c"), ("LIMIT", "2")] {
            let key = format!("NATIV64_VKX_CAPTURE_{k}");
            let s = env(&[("NATIV64_VKX_CAPTURE", "on"), (&key, v)]);
            assert!(!s.capture, "{k}={v}");
            assert_eq!(s.diagnostics, Default::default());
            assert!(s.notes.iter().any(|l| l.contains("capture disabled")));
        }
    }

    #[test]
    fn the_pool_hazard_log_sets_bit_27_and_checking() {
        let s = env(&[("NATIV64_VKX_POOL_HAZARDS", "on")]);
        assert_eq!(s.diagnostics.recording_flags & POOL_HAZARDS, POOL_HAZARDS);
        assert!(s.checking);
        assert_eq!(s.device_base().diagnostics.recording_flags & POOL_HAZARDS, 0);
    }

    #[test]
    fn the_pool_sharing_switch_takes_a_filter() {
        let s = env(&[("NATIV64_VKX_RT_POOL_NO_ALIAS", "index:0-330")]);
        assert_eq!(s.diagnostics.recording_flags & RT_POOL_NO_ALIAS, RT_POOL_NO_ALIAS);
        assert_eq!(s.rt_pool_isolate, 0xA000_0000 | (330 << 16) | 1);
        assert_eq!(env(&[("NATIV64_VKX_RT_POOL_NO_ALIAS", "phase:0x87-0xff")]).rt_pool_isolate,
                   0xA000_0000 | (0xff << 16) | (0x87 << 4) | 2);
        assert_eq!(env(&[("NATIV64_VKX_RT_POOL_NO_ALIAS", "buffers")]).rt_pool_isolate, 0xA000_0003);
        assert_eq!(env(&[("NATIV64_VKX_RT_POOL_NO_ALIAS", "on")]).rt_pool_isolate, 0);
        let bad = env(&[("NATIV64_VKX_RT_POOL_NO_ALIAS", "index:9-2")]);
        assert_eq!((bad.rt_pool_isolate, bad.diagnostics.recording_flags & RT_POOL_NO_ALIAS), (0, 0));
        assert!(bad.notes.iter().any(|n| n.starts_with("NATIV64_VKX_RT_POOL_NO_ALIAS")));
    }

    #[test]
    fn the_pool_sharing_switch_sets_bit_26_for_play_only() {
        assert_eq!(env(&[]).diagnostics.recording_flags & RT_POOL_NO_ALIAS, 0);
        let s = env(&[("NATIV64_VKX_RT_POOL_NO_ALIAS", "on")]);
        assert_eq!(s.diagnostics.recording_flags & RT_POOL_NO_ALIAS, RT_POOL_NO_ALIAS);
        assert_eq!(s.device_base().diagnostics.recording_flags & RT_POOL_NO_ALIAS, 0);
    }

    #[test]
    fn the_capture_watches_the_centre_of_the_display() {
        assert!(!env(&[]).capture);
        let s = env(&[("NATIV64_VKX_CAPTURE", "on"), ("NATIV64_VKX_RESOLUTION", "3440x1440")]);
        assert!(s.capture);
        assert_eq!(s.capture_watch().as_deref(), Some("3440x1440:1720,720:4"));
        let at = env(&[("NATIV64_VKX_CAPTURE", "on"), ("NATIV64_VKX_RESOLUTION", "3840x2160"),
                       ("NATIV64_VKX_CAPTURE_WATCH", "1920,1950:240,120")]);
        assert_eq!(at.capture_watch().as_deref(), Some("3840x2160:1920,1950:240,120"));
        let bad = env(&[("NATIV64_VKX_CAPTURE", "on"), ("NATIV64_VKX_RESOLUTION", "3840x2160"),
                        ("NATIV64_VKX_CAPTURE_WATCH", "1920;1950")]);
        assert_eq!(bad.capture_watch().as_deref(), Some("3840x2160:1920,1080:4"));
        assert!(bad.notes.iter().any(|n| n.starts_with("NATIV64_VKX_CAPTURE_WATCH")), "{:?}", bad.notes);
    }

    #[test]
    fn interface_plane_defaults_on_and_preserves_native_display() {
        let var = "NATIV64_VKX_INTERFACE_PLANE";
        assert_eq!(env(&[]).switches().interface_plane, 1);
        assert_eq!(env(&[("NATIV64_VKX_RESOLUTION", "3840x2160")]).switches().interface_plane, 1);
        for (value, wanted) in [("on", 1), ("off", 0)] {
            let sw = env(&[(var, value), ("NATIV64_VKX_RESOLUTION", "5120x1440")]).switches();
            assert_eq!(sw.interface_plane, wanted);
            assert_eq!((sw.display_width, sw.display_height, sw.ultrawide), (5120, 1440, 1));
        }
        let s = env(&[(var, "maybe")]);
        assert_eq!(s.switches().interface_plane, 1);
        assert!(s.notes.iter().any(|n| n.contains("NATIV64_VKX_INTERFACE_PLANE=maybe")));
    }

    #[test]
    fn breadcrumbs_use_only_the_launcher_setting() {
        let var = "NATIV64_VKX_BREADCRUMBS";
        let base = env(&[("GFX_BREADCRUMBS", "full")]).device_base();
        assert_eq!((base.breadcrumbs, base.checking, base.read_env), (0, false, false));
        for (value, mode) in [("list", 0), ("off", 1), ("full", 2)] {
            let s = env(&[(var, value), ("NATIV64_VKX_CHECKING", "on")]);
            let base = s.device_base();
            assert_eq!((base.breadcrumbs, base.checking, base.read_env), (mode, true, false));
            assert!(s.lines().contains(&format!("GPU breadcrumbs {value}")));
        }
        let s = env(&[(var, "maybe")]);
        assert_eq!(s.breadcrumbs, 0);
        assert!(s.notes.iter().any(|n| n.contains("NATIV64_VKX_BREADCRUMBS=maybe")));
    }

    #[test]
    fn hdr_is_auto_on_or_off() {
        assert_eq!(env(&[]).hdr, 0);
        for (v, mode) in [("auto", 0), ("on", 1), ("off", 2)] {
            assert_eq!(env(&[("NATIV64_VKX_HDR", v)]).hdr, mode, "{v}");
        }
        let s = env(&[("NATIV64_VKX_HDR", "maybe")]);
        assert_eq!(s.hdr, 0);
        assert!(s.notes.iter().any(|n| n.contains("NATIV64_VKX_HDR=maybe")), "{:?}", s.notes);
    }

    #[test]
    fn vsync_is_auto_on_or_off() {
        assert_eq!(env(&[]).vsync, 0);
        for (v, mode) in [("auto", 0), ("on", 1), ("off", 2)] {
            assert_eq!(env(&[("NATIV64_VKX_VSYNC", v)]).vsync, mode, "{v}");
        }
        let s = env(&[("NATIV64_VKX_VSYNC", "sometimes")]);
        assert_eq!(s.vsync, 0);
        assert!(s.notes.iter().any(|n| n.contains("NATIV64_VKX_VSYNC=sometimes")), "{:?}", s.notes);
    }

}
