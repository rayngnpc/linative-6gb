//! The observation hooks (`vkx.h` 0.6): vkx's patch rules placed in the title's executable. vkx
//! binds them against the executable's stock bytes and names the host function each jump goes
//! to; this provider writes each bound rule's writes all or none through nativ64's
//! [`Patcher`](nativ64::image_patch::Patcher), then tells vkx where the rule landed. Nothing of the
//! rules (patterns, sites) lives here.

use std::ffi::{CStr, CString, c_char};
use std::sync::Mutex;

use nativ64::image_patch::{Patch, PatchSet, Patcher, Provider};

#[repr(C)]
struct RawWrite {
    rva: u32,
    expect_len: u32,
    expect: *const u8,
    bytes: *const u8,
    bytes_len: u32,
    entry: u64,
    stub_len: u32,
}

#[repr(C)]
struct RawSite {
    struct_size: u32,
    name: *const c_char,
    group: *const c_char,
    bound: i32,
    wanted: i32,
    why: *const c_char,
    match_rva: u32,
    stated_rva: u32,
    write_count: u32,
    writes: *const RawWrite,
    target_count: u32,
    ported: i32,
}

/// The run-time switches that decide which rules are placed (`VkxHookSwitches`, vkx.h 0.7): their
/// host's inputs to its patch rules. [`Switches::default`] is their host's defaults for a run with
/// graphics, as vkx states them.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Switches {
    struct_size: u32,
    /// GPU memory checking mode: the checking-only rules, and the SmallBlock trap.
    pub checking: i32,
    /// The demand-backed slot 2 heap (`memory.slot2_*`).
    pub demand_slot2: i32,
    /// The carved Range E layout (`memory.range_e_*`, the sub390 writers).
    pub range_e: i32,
    /// The host's memory budgets (`memory.budgets*`).
    pub budgets: i32,
    /// The SmallBlock freelist trap without checking mode.
    pub smallblock_check: i32,
    /// The direct ReBAR frame arena (`memory.range_a_freelist_*`, `memory.range_e_suffix_*`).
    pub direct_frame_arena: i32,
    /// Reflex frame markers.
    pub reflex_markers: i32,
    /// The camera hook (ultrawide aspect, FOV).
    pub viewport_perspective: i32,
    /// The DLSS seam (and its FidelityFX import wrappers).
    pub dlss_sr: i32,
    pub dlss_rr_capture: i32,
    pub dlss_hudless_capture: i32,
    pub dlss_rr_pretransp_capture: i32,
    /// Their native display mode at this size (0: off).
    pub display_width: u32,
    pub display_height: u32,
    /// Their ultrawide layout, at an ultrawide display size.
    pub ultrawide: i32,
    /// Their graphics preset name (null: "medium", nothing written).
    pub graphics_preset: *const c_char,
    /// vkx.h 0.17: the frame-rate limit (0: the game's pacing); above 30 also the timing rules.
    pub fps_limit: u32,
    /// DLSS frame generation is on (Reflex paces, not the limit).
    pub frame_generation: i32,
    /// The camera's vertical FOV in degrees (0: the game's), and its multiplier in percent.
    pub fov_deg: i32,
    pub fov_scale_pct: i32,
    /// Per-setting overrides on top of the preset, `key=value` joined by `,` (null: none).
    pub preset_fields: *const c_char,
    /// vkx.h 0.28: request a separate 4K interface plane at other native display sizes.
    pub interface_plane: i32,
    /// vkx.h 0.44: the HUD at the screen edges (with ultrawide and the interface plane): the
    /// plane takes the display's shape at 4K height. An older library ignores it.
    pub hud_edges: i32,
    /// vkx.h 0.44: the HUD's size with `hud_edges`, percent 80..150 (0: 100).
    pub hud_scale_pct: u32,
}

// SAFETY: `graphics_preset` points at a 'static string or is null; the rest are plain values.
unsafe impl Send for Switches {}
unsafe impl Sync for Switches {}

impl Default for Switches {
    fn default() -> Self {
        let mut s = Switches {
            struct_size: size_of::<Switches>() as u32,
            checking: 0,
            demand_slot2: 0,
            range_e: 0,
            budgets: 0,
            smallblock_check: 0,
            direct_frame_arena: 0,
            reflex_markers: 0,
            viewport_perspective: 0,
            dlss_sr: 0,
            dlss_rr_capture: 0,
            dlss_hudless_capture: 0,
            dlss_rr_pretransp_capture: 0,
            display_width: 0,
            display_height: 0,
            ultrawide: 0,
            graphics_preset: std::ptr::null(),
            fps_limit: 0,
            frame_generation: 0,
            fov_deg: 0,
            fov_scale_pct: 100,
            preset_fields: std::ptr::null(),
            interface_plane: 0,
            hud_edges: 0,
            hud_scale_pct: 100,
        };
        // SAFETY: `s` is a `VkxHookSwitches` with its size set.
        unsafe { vkx_hooks_default_switches(&mut s) };
        s
    }
}

impl Switches {
    /// Every switch on: each rule of the groups is placed (for the placement check). The display
    /// layout at 3440x1440 (an ultrawide size), the "ultra" preset, a 60 fps limit.
    pub fn all() -> Self {
        Switches {
            checking: 1,
            demand_slot2: 1,
            range_e: 1,
            budgets: 1,
            smallblock_check: 1,
            direct_frame_arena: 1,
            reflex_markers: 1,
            viewport_perspective: 1,
            dlss_sr: 1,
            dlss_rr_capture: 1,
            dlss_hudless_capture: 1,
            dlss_rr_pretransp_capture: 1,
            display_width: 3440,
            display_height: 1440,
            ultrawide: 1,
            graphics_preset: c"ultra".as_ptr(),
            // Above 30: the timing rules too.
            fps_limit: 60,
            ..Self::default()
        }
    }
}

unsafe extern "C" {
    fn vkx_hooks_default_switches(out: *mut Switches);
    fn vkx_hooks_bind(
        pe_file: *const u8,
        size: u64,
        groups: *const c_char,
        switches: *const Switches,
    ) -> i32;
    fn vkx_hooks_finish(image_base: u64, why: *mut c_char, why_len: u64) -> i32;
    fn vkx_hooks_switches_error() -> *const c_char;
    fn vkx_hooks_wrap_import(
        module: *const c_char,
        name: *const c_char,
        real: u64,
        switches: *const Switches,
    ) -> u64;
    fn vkx_hooks_imports_check(why: *mut c_char, why_len: u64) -> i32;
    fn vkx_hooks_site(i: u32, out: *mut RawSite) -> i32;
    fn vkx_hooks_applied(
        i: u32,
        image_base: u64,
        preferred_base: u64,
        why: *mut c_char,
        why_len: u64,
    ) -> i32;
    fn vkx_hooks_stub_code(i: u32, k: u32, image_base: u64, out: *mut u8, cap: u64) -> i64;
}

/// Where one rule landed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    pub name: String,
    pub group: String,
    /// Placed with these switches at all (`result` names the switch when not).
    pub wanted: bool,
    /// vkx carries the rule's handlers (false: not ported yet; `wanted` is then false).
    pub ported: bool,
    /// `Ok` written and accepted by its host function; `Err` why not (unbound, refused bytes,
    /// refused by its host function, or not wanted).
    pub result: Result<(), String>,
    pub match_rva: u32,
    /// The address the rule states for its site (0: none).
    pub stated_rva: u32,
    pub writes: usize,
    /// Where each write is (image RVAs).
    pub sites: Vec<u32>,
    pub jumps: usize,
    /// Writes that reach code placed near the image (a `jmp rel32` at the site).
    pub stubs: usize,
    pub targets: u32,
}

static REPORT: Mutex<Vec<Placement>> = Mutex::new(Vec::new());
static REFUSAL: Mutex<Option<String>> = Mutex::new(None);

/// The placements of the last provider run, in rule order.
pub fn report() -> Vec<Placement> {
    REPORT.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Why the title must not run with the last provider run's placements: a rule's host function
/// refused its site, or a check across rules failed (their pairs that place together or not at
/// all). `None`: it may run.
pub fn refusal() -> Option<String> {
    let placed = REFUSAL.lock().unwrap_or_else(|e| e.into_inner()).clone();
    placed.or_else(|| {
        let mut why = [0 as c_char; 512];
        // SAFETY: a buffer of the stated length.
        (unsafe { vkx_hooks_imports_check(why.as_mut_ptr(), why.len() as u64) } < 0)
            .then(|| text(why.as_ptr()))
    })
}

/// How many package DLL imports were bound to vkx's wrappers ([`import_hook`]).
pub fn wrapped_imports() -> usize {
    WRAPPED.load(std::sync::atomic::Ordering::Relaxed)
}
static WRAPPED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The import hook for a title on vkx: each import of a package DLL is offered to vkx, which
/// binds its wrapper over the ones its hooks need (Bink's video hooks; the FidelityFX loader's
/// with the DLSS seam). `switches`: those the provider places the rules with (the loader binds
/// imports before it places them).
pub fn import_hook(switches: Switches) -> nativ64::import_hook::Hook {
    nativ64::import_hook::Hook::new(move |i| {
        if !i.from_package {
            return None;
        }
        let module = CString::new(i.module).ok()?;
        let name = CString::new(i.name).ok()?;
        // SAFETY: NUL-terminated strings for the call; the address is the export the loader resolved.
        let to =
            unsafe { vkx_hooks_wrap_import(module.as_ptr(), name.as_ptr(), i.address, &switches) };
        (to != 0).then(|| {
            WRAPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            to
        })
    })
}

fn text(p: *const c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        // SAFETY: the library's NUL-terminated strings, valid until the next bind.
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

/// The PE's preferred base, from its optional header.
fn preferred_base(pe: &[u8]) -> u64 {
    let at = |o: usize, n: usize| pe.get(o..o + n);
    let Some(nt) = at(0x3c, 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize) else {
        return 0;
    };
    at(nt + 24 + 24, 8).map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap()))
}

/// Places the rules of `groups` (comma-separated, e.g. "stream,memory") that `switches` turn on.
/// Needs the loader's source bytes ([`Patcher::source`]).
pub fn provider(groups: &str, switches: Switches) -> Provider {
    let groups = CString::new(groups).unwrap_or_default();
    Provider::new(move |p: &mut Patcher| {
        crate::watchdog::arm(p);
        let mut out = Vec::new();
        let Some((pref, n)) = p.source().map(|src| {
            // SAFETY: the source bytes live across the call; `groups` is NUL-terminated.
            let n = unsafe {
                vkx_hooks_bind(src.as_ptr(), src.len() as u64, groups.as_ptr(), &switches)
            };
            (preferred_base(src), n)
        }) else {
            eprintln!("nativ64: vkx hooks: the loader gave no source bytes; nothing placed");
            *REFUSAL.lock().unwrap_or_else(|e| e.into_inner()) =
                Some("the loader gave no source bytes; no rule placed".into());
            *REPORT.lock().unwrap_or_else(|e| e.into_inner()) = out;
            return;
        };
        if n == -2 {
            // SAFETY: the library's NUL-terminated string, valid until the next bind.
            let why = text(unsafe { vkx_hooks_switches_error() });
            eprintln!("nativ64: vkx hooks: the settings do not parse: {why}");
            *REFUSAL.lock().unwrap_or_else(|e| e.into_inner()) = Some(format!("settings: {why}"));
            *REPORT.lock().unwrap_or_else(|e| e.into_inner()) = out;
            return;
        }
        for i in 0..n.max(0) as u32 {
            let mut s = RawSite {
                struct_size: size_of::<RawSite>() as u32,
                name: std::ptr::null(),
                group: std::ptr::null(),
                bound: 0,
                wanted: 0,
                why: std::ptr::null(),
                match_rva: 0,
                stated_rva: 0,
                write_count: 0,
                writes: std::ptr::null(),
                target_count: 0,
                ported: 0,
            };
            // SAFETY: `s` is a `VkxHookSite` with its size set.
            if unsafe { vkx_hooks_site(i, &mut s) } != 0 {
                continue;
            }
            let name = text(s.name);
            let writes: &[RawWrite] = if s.writes.is_null() {
                &[]
            } else {
                // SAFETY: the library's array of `write_count` writes, valid until the next bind.
                unsafe { std::slice::from_raw_parts(s.writes, s.write_count as usize) }
            };
            let mut place = Placement {
                name: name.clone(),
                group: text(s.group),
                wanted: s.wanted != 0,
                ported: s.ported != 0,
                result: Ok(()),
                match_rva: s.match_rva,
                stated_rva: s.stated_rva,
                writes: writes.len(),
                sites: writes.iter().map(|w| w.rva).collect(),
                jumps: writes.iter().filter(|w| w.entry != 0).count(),
                stubs: writes.iter().filter(|w| w.stub_len != 0).count(),
                targets: s.target_count,
            };
            if s.bound == 0 {
                place.result = Err(text(s.why));
                out.push(place);
                continue;
            }
            let mut patches = Vec::new();
            let mut stub_failed = None;
            for (k, w) in writes.iter().enumerate() {
                // SAFETY: the library's byte arrays of the stated lengths.
                let (expect, bytes) = unsafe {
                    (
                        std::slice::from_raw_parts(w.expect, w.expect_len as usize),
                        std::slice::from_raw_parts(w.bytes, w.bytes_len as usize),
                    )
                };
                let mut write = bytes.to_vec();
                if w.stub_len != 0 {
                    // The stub's code within reach of the site, then `jmp rel32` to it over the site.
                    let mut code = vec![0u8; w.stub_len as usize];
                    // SAFETY: `code` holds `stub_len` bytes.
                    let n = unsafe {
                        vkx_hooks_stub_code(
                            i,
                            k as u32,
                            p.base(),
                            code.as_mut_ptr(),
                            code.len() as u64,
                        )
                    };
                    let placed = (n == code.len() as i64)
                        .then(|| p.place_code(&format!("{name}#{k}"), &code))
                        .flatten();
                    let Some(at) = placed else {
                        stub_failed =
                            Some(format!("its stub #{k} could not be placed near the image"));
                        break;
                    };
                    let rel = at as i64 - (p.base() as i64 + w.rva as i64 + 5);
                    let Ok(rel) = i32::try_from(rel) else {
                        stub_failed =
                            Some(format!("its stub #{k} lies out of a jmp rel32's reach"));
                        break;
                    };
                    write[1..5].copy_from_slice(&rel.to_le_bytes());
                }
                let mut patch = Patch::new(format!("{name}#{k}"), w.rva, expect, expect);
                patch.write = write;
                patches.push(patch);
            }
            if let Some(e) = stub_failed {
                place.result = Err(e);
                out.push(place);
                continue;
            }
            let set = PatchSet {
                name: format!("vkx {name}"),
                patches,
            };
            if let Err(e) = p.apply(&set) {
                place.result = Err(format!("not written: {e}"));
                out.push(place);
                continue;
            }
            let mut why = [0 as c_char; 512];
            // SAFETY: plain values and a buffer of the stated length.
            match unsafe {
                vkx_hooks_applied(i, p.base(), pref, why.as_mut_ptr(), why.len() as u64)
            } {
                0 => {
                    place.result = Err(format!(
                        "refused by its host function: {}",
                        text(why.as_ptr())
                    ))
                }
                -1 => place.result = Err("not bound".into()),
                _ => {}
            }
            out.push(place);
        }
        let mut refusal = out
            .iter()
            .find(|r| {
                r.wanted
                    && r.result
                        .as_ref()
                        .is_err_and(|e| e.starts_with("refused by"))
            })
            .map(|r| format!("{}: {}", r.name, r.result.as_ref().unwrap_err()));
        let mut why = [0 as c_char; 512];
        // SAFETY: a buffer of the stated length.
        if unsafe { vkx_hooks_finish(p.base(), why.as_mut_ptr(), why.len() as u64) } != 0 {
            refusal.get_or_insert_with(|| text(why.as_ptr()));
        }
        *REFUSAL.lock().unwrap_or_else(|e| e.into_inner()) = refusal;
        *REPORT.lock().unwrap_or_else(|e| e.into_inner()) = out;
    })
}

#[cfg(test)]
unsafe extern "C" {
    fn vkx_hooks_test_memory_wiring(page_pool: *mut u64, slot2_requested: *mut i32, live: *mut i32);
}

/// Tests: binds `groups` against `pe` (no placement).
#[cfg(test)]
pub(crate) fn test_bind(pe: &[u8], groups: &str, switches: Switches) -> i32 {
    let groups = CString::new(groups).unwrap();
    // SAFETY: the bytes and the NUL-terminated groups live across the call.
    unsafe { vkx_hooks_bind(pe.as_ptr(), pe.len() as u64, groups.as_ptr(), &switches) }
}

/// Tests: the game's page-pool budget vkx set, whether slot 2 is demand-backed, whether the live
/// budget controller is on.
#[cfg(test)]
pub(crate) fn test_memory_wiring() -> (u64, bool, bool) {
    let (mut pool, mut slot2, mut live) = (0, 0, 0);
    // SAFETY: three out-pointers.
    unsafe { vkx_hooks_test_memory_wiring(&mut pool, &mut slot2, &mut live) };
    (pool, slot2 != 0, live != 0)
}
