//! The cheat hooks in the title's own code, placed before it runs: the table for the build is
//! [`crate::tables::cheats`] and [`crate::tables::hooks`], the detours are the [`crate::loader`]'s.
//! From larp's `apps/larp/src/hooks.rs` (GPL-3.0-or-later).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use crate::hle as larp_hle;
use crate::loader as larp_loader;

/// `frame_render_phases_create` as it was.
static PHASES_CREATE: AtomicUsize = AtomicUsize::new(0);
/// The lifecycle callback really was placed; its trampoline alone does not prove that.
static SESSION_BOUNDARY: AtomicBool = AtomicBool::new(false);

/// In place of `frame_render_phases_create()`: the function, bracketed as a session load for
/// the cheats.
extern "win64" fn vkx_session_created() -> u64 {
    create_phases()
}

fn create_phases() -> u64 {
    // SAFETY: the function as it was; it takes no argument.
    let original: extern "win64" fn() -> u64 = unsafe { std::mem::transmute(PHASES_CREATE.load(Ordering::Acquire)) };
    larp_hle::cheats::session_loading(true);
    let result = original();
    larp_hle::cheats::session_loading(false);
    result
}

/// The cheat hooks under vkx: with `menu` the Cheats page too, without it only the script tick
/// a start weather needs (`NATIV64_WEATHER`).
pub fn vkx_cheats(blake3_hex: &str, base: usize, digest: [u8; 32], menu: bool) {
    install_session_boundary(blake3_hex, base, vkx_session_created);
    if SESSION_BOUNDARY.load(Ordering::Acquire) {
        if menu { larp_hle::cheats::switch_on(); }
        cheats(blake3_hex, base, Some(digest));
    }
}

fn install_session_boundary(blake3_hex: &str, base: usize, hook: extern "win64" fn() -> u64) {
    const WITHOUT: &str = "a first run's world starts while its pipelines are still being made";
    let Some(f) = crate::tables::hooks::hooks(blake3_hex).and_then(|h| h.render_phases_create) else {
        title_log!("hook: none for this build (frame_render_phases_create): {WITHOUT}");
        return;
    };
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`, and no title code runs yet.
    match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook as *const () as usize, &PHASES_CREATE) } {
        Ok(()) => {
            SESSION_BOUNDARY.store(true, Ordering::Release);
            title_log!("hook: frame_render_phases_create at title+{:#x} (session boundary)", f.rva);
        }
        Err(e) => title_log!("hook: frame_render_phases_create at title+{:#x} not placed: {e}; {WITHOUT}", f.rva),
    }
}

/// The title's cheat input reader, called by the hook in place of its
/// update's call (`crate::tables::cheats::Table::reader`).
static CHEAT_READER: AtomicUsize = AtomicUsize::new(0);

/// In place of the cheat input update's call of its reader: the reader as
/// it was, then what the settings menu's Cheats page queued
/// (`larp_hle::cheats::tick`), on the title thread, where the title's own
/// cheats run.
extern "win64" fn cheat_input_read() {
    // SAFETY: the reader the call named, compared when the hook was placed; it takes and
    // returns nothing.
    let reader: extern "win64" fn() = unsafe { std::mem::transmute(CHEAT_READER.load(Ordering::Acquire)) };
    reader();
    larp_hle::cheats::tick();
}

/// Points the title's cheat input update at [`cheat_input_read`] in the
/// image at `base`, if it is a build we have the cheats for
/// (`crate::tables::cheats`), so the settings menu's Cheats page can run them.
/// Nothing runs until a row of the page is picked. Call before the title
/// runs.
pub fn cheats(blake3_hex: &str, base: usize, source_sha256: Option<[u8; 32]>) {
    const WITHOUT: &str = "the settings menu's Cheats page offers nothing";
    if !SESSION_BOUNDARY.load(Ordering::Acquire) {
        title_log!("hook: session startup is not observed: {WITHOUT}");
        return;
    }
    let Some(t) = crate::tables::cheats::table(blake3_hex) else {
        title_log!("hook: none for this build (cheats): {WITHOUT}");
        return;
    };
    let Some(reader) = crate::tables::cheats::call_target(t.tick.rva, t.tick.bytes).filter(|&r| r == t.reader) else {
        title_log!("hook: the cheat table's call does not name its reader: {WITHOUT}");
        return;
    };
    CHEAT_READER.store(base + reader, Ordering::Release);
    // SAFETY: the table is for this exact image (its hash), mapped at `base` and relocated.
    let usable = unsafe { larp_hle::cheats::hooked(t, base, source_sha256 == Some(super::REVIEWED_SHA256)) };
    // SAFETY: a direct call of this exact image (its bytes are compared by `call_site`); the
    // hook has the reader's signature; no title code runs yet.
    match unsafe { larp_loader::call_site(base + t.tick.rva, &t.tick.bytes, cheat_input_read as *const () as usize) } {
        Ok(()) => {
            if source_sha256 == Some(super::REVIEWED_SHA256) { unsafe { larp_hle::cheats::script::install(base) }; }
            larp_hle::cheats::placed();
            title_log!("hook: cheat input update at title+{:#x} ({usable} cheats offered)", t.tick.rva);
        }
        Err(e) => title_log!("hook: cheat input update at title+{:#x} not placed: {e}; {WITHOUT}", t.tick.rva),
    }
}
