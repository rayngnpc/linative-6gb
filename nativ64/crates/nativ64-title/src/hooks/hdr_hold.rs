//! The saved HDR calibration at launch.
//!
//! The title loads the saved profile on a thread of its own while its main thread runs the
//! renderer's init. The renderer takes the HDR calibration only from its settings listener, as
//! a change, so a profile applied before stage 2 of that init has registered the listener
//! leaves the calibration at the renderer's defaults until the player changes it in the menu.
//! This holds the settings manager's pending block until stage 2 has returned: the pending
//! apply (+0x2246720) leaves the block pending, the update (+0xcab420) raises the pending flag
//! again after clearing it, and the first update after stage 2 of the renderer's init
//! (+0x1e777e0) applies the block as the title applies any change. A block is held at most
//! [`HOLD_LIMIT`], so settings still apply should stage 2 never come.
//!
//! Only while the window shows HDR (`nativ64::xdisplay::hdr_now`, asked at the first pending
//! apply): a held block holds every setting in it, and without HDR there is no calibration to
//! lose. The idea and the offsets are PengVIn's (GPL-3.0, `pengvin-loader/src/hdr_calibration.rs`);
//! each hooked function's first bytes were read again in the title. `NATIV64_HDR_HOLD=off`
//! leaves the title as it is.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// The settings manager's update(manager): runs the manager's queued tasks (the saved
/// profile's load is one, which raises the pending flag), then, with the flag up, calls the
/// pending apply and clears the flag.
const UPDATE: u32 = 0xcab420;
const UPDATE_HEAD: &[u8] = &[0x56, 0x48, 0x83, 0xec, 0x20];
/// The pending apply(manager): applies the pending block unless a restart is pending.
const PENDING_APPLY: u32 = 0x224_6720;
const PENDING_APPLY_HEAD: &[u8] = &[0x80, 0xb9, 0x8b, 0x24, 0x00, 0x00, 0x00];
/// The renderer's staged init(stage). Stage 2 registers the HDR calibration's listener.
const RENDER_INIT: u32 = 0x1e7_77e0;
const RENDER_INIT_HEAD: &[u8] = &[0x41, 0x56, 0x56, 0x57, 0x53];
const LISTENERS_STAGE: u32 = 2;

/// The manager's pending flag, its pending block, and the HDR calibration in a block.
const OFF_PENDING_FLAG: usize = 0x2488;
const OFF_PENDING_BLOCK: usize = 0xf40;
const OFF_HDR_CALIBRATION: usize = 0x484;

const HOLD_LIMIT: Duration = Duration::from_secs(20);

static ORIG_UPDATE: AtomicUsize = AtomicUsize::new(0);
static ORIG_PENDING_APPLY: AtomicUsize = AtomicUsize::new(0);
static ORIG_RENDER_INIT: AtomicUsize = AtomicUsize::new(0);
/// Stage 2 of the renderer's init has returned (or holding is off).
static LISTENERS_READY: AtomicBool = AtomicBool::new(false);
/// When a pending block was first held.
static HELD_SINCE: OnceLock<Instant> = OnceLock::new();
/// The pending apply held its block in the update now running.
static HELD_NOW: AtomicBool = AtomicBool::new(false);
static HELD_APPLIED: AtomicBool = AtomicBool::new(false);
/// Whether to hold at all: 0 not asked yet, 1 yes, 2 no.
static WANTED: AtomicU8 = AtomicU8::new(0);

fn off(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("off" | "0"))
}

/// Unless `NATIV64_HDR_HOLD=off` or vkx's HDR is off (`NATIV64_VKX_HDR=off`).
pub(super) fn requested() -> bool {
    !off(std::env::var("NATIV64_HDR_HOLD").ok().as_deref())
        && std::env::var("NATIV64_VKX_HDR").map(|v| v.trim() != "off").unwrap_or(true)
}

/// Whether to hold, asked once: the window shows HDR now.
fn wanted() -> bool {
    match WANTED.load(Ordering::Acquire) {
        1 => true,
        2 => false,
        _ => {
            let hdr = nativ64::xdisplay::hdr_now();
            WANTED.store(if hdr { 1 } else { 2 }, Ordering::Release);
            if !hdr {
                eprintln!("nativ64-title: hdr-hold: the window shows SDR; saved settings apply as the game applies them");
            }
            hdr
        }
    }
}

fn pending_hdr(manager: usize) -> u32 {
    // SAFETY: `manager` is the title's settings manager, whose pending block holds the field.
    unsafe { ((manager + OFF_PENDING_BLOCK + OFF_HDR_CALIBRATION) as *const u32).read_unaligned() }
}

/// What the pending apply does with a block.
#[derive(Debug, PartialEq)]
enum Verdict {
    Apply,
    Hold,
    /// Held too long: apply, and stop holding.
    GiveUp,
}

fn verdict(ready: bool, wanted: impl FnOnce() -> bool, held_for: impl FnOnce() -> Duration) -> Verdict {
    if ready || !wanted() {
        Verdict::Apply
    } else if held_for() >= HOLD_LIMIT {
        Verdict::GiveUp
    } else {
        Verdict::Hold
    }
}

unsafe extern "win64" fn pending_apply(manager: usize) -> u64 {
    // SAFETY: the function as it was, with its own argument.
    let orig: extern "win64" fn(usize) -> u64 = unsafe { std::mem::transmute(ORIG_PENDING_APPLY.load(Ordering::Acquire)) };
    if manager <= 0x10000 {
        return orig(manager);
    }
    let ready = LISTENERS_READY.load(Ordering::Acquire);
    let first_hold = || {
        *HELD_SINCE.get_or_init(|| {
            eprintln!(
                "nativ64-title: hdr-hold: saved settings (HDR calibration {:#x}) wait for the renderer's settings listeners",
                pending_hdr(manager)
            );
            Instant::now()
        })
    };
    match verdict(ready, wanted, || first_hold().elapsed()) {
        Verdict::Apply => {
            if ready && HELD_SINCE.get().is_some() && !HELD_APPLIED.swap(true, Ordering::AcqRel) {
                eprintln!(
                    "nativ64-title: hdr-hold: held settings apply now (HDR calibration {:#x})",
                    pending_hdr(manager)
                );
            }
            orig(manager)
        }
        Verdict::GiveUp => {
            LISTENERS_READY.store(true, Ordering::Release);
            eprintln!("nativ64-title: hdr-hold: the renderer's init did not come in {}s; held settings apply now", HOLD_LIMIT.as_secs());
            orig(manager)
        }
        Verdict::Hold => {
            HELD_NOW.store(true, Ordering::Release);
            0
        }
    }
}

/// The update, which clears the pending flag after its pending apply: raised again when that
/// apply held its block.
unsafe extern "win64" fn update(manager: usize) -> u64 {
    // SAFETY: the function as it was, with its own argument.
    let orig: extern "win64" fn(usize) -> u64 = unsafe { std::mem::transmute(ORIG_UPDATE.load(Ordering::Acquire)) };
    let result = orig(manager);
    if HELD_NOW.swap(false, Ordering::AcqRel) {
        // SAFETY: the pending apply checked `manager`; its pending flag is a byte in it.
        unsafe { ((manager + OFF_PENDING_FLAG) as *mut u8).write_volatile(1) };
    }
    result
}

unsafe extern "win64" fn render_init(stage: u32) -> u64 {
    // SAFETY: the function as it was, with its own argument.
    let orig: extern "win64" fn(u32) -> u64 = unsafe { std::mem::transmute(ORIG_RENDER_INIT.load(Ordering::Acquire)) };
    let result = orig(stage);
    if stage == LISTENERS_STAGE && !LISTENERS_READY.swap(true, Ordering::AcqRel) && HELD_SINCE.get().is_some() {
        eprintln!("nativ64-title: hdr-hold: the renderer's settings listeners are registered; held settings apply at the next update");
    }
    result
}

/// The three detours, the update first so a block is never held with no one to keep its flag
/// up. Each displaces whole instructions with nothing relative to rip. Must run inside
/// `loader::with_patcher`.
pub(super) fn install(base: usize) -> Result<&'static str, String> {
    if !requested() {
        return Err("off (NATIV64_HDR_HOLD=off or NATIV64_VKX_HDR=off)".into());
    }
    let hooks: [(&str, u32, &[u8], usize, &AtomicUsize); 3] = [
        ("settings update", UPDATE, UPDATE_HEAD, update as *const () as usize, &ORIG_UPDATE),
        ("settings pending apply", PENDING_APPLY, PENDING_APPLY_HEAD, pending_apply as *const () as usize, &ORIG_PENDING_APPLY),
        ("renderer init", RENDER_INIT, RENDER_INIT_HEAD, render_init as *const () as usize, &ORIG_RENDER_INIT),
    ];
    for (name, rva, head, hook, original) in hooks {
        // SAFETY: a function's first whole instructions in the image being loaded; the hooks
        // have the functions' signatures and live as long as the process.
        if let Err(e) = unsafe { crate::loader::detour(base + rva as usize, head, &[], hook, original) } {
            // Whatever is hooked by now passes everything through.
            LISTENERS_READY.store(true, Ordering::Release);
            return Err(format!("{name} not hooked: {e}"));
        }
    }
    Ok("saved settings wait for the renderer's listeners while the window shows HDR")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holds_only_before_the_listeners_and_with_hdr() {
        let short = || Duration::from_secs(1);
        assert_eq!(verdict(true, || true, short), Verdict::Apply);
        assert_eq!(verdict(false, || false, short), Verdict::Apply);
        assert_eq!(verdict(false, || true, short), Verdict::Hold);
        assert_eq!(verdict(false, || true, || HOLD_LIMIT), Verdict::GiveUp);
    }

    #[test]
    fn heads_are_whole_and_hold_a_jump() {
        for head in [UPDATE_HEAD, PENDING_APPLY_HEAD, RENDER_INIT_HEAD] {
            assert!((5..=19).contains(&head.len()));
        }
        // cmp byte [rcx+248bh], 0: the pending flag's neighbour (restart pending).
        assert_eq!(u32::from_le_bytes(PENDING_APPLY_HEAD[2..6].try_into().unwrap()) as usize, OFF_PENDING_FLAG + 3);
    }

    #[test]
    fn off_only_when_asked() {
        assert!(!off(None));
        assert!(off(Some("off")));
        assert!(!off(Some("on")));
    }

    #[test]
    #[ignore = "reads the title's executable: cargo test -- --ignored"]
    fn expected_bytes_are_the_titles() {
        let path = std::env::var_os("NATIV64_TITLE_EXE").filter(|p| !p.is_empty()).unwrap_or_else(|| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../title.exe").into()
        });
        let data = std::fs::read(path).expect("the title's executable");
        let pe = nativ64_loader::Pe::parse(&data).unwrap();
        for (rva, head) in [(UPDATE, UPDATE_HEAD), (PENDING_APPLY, PENDING_APPLY_HEAD), (RENDER_INIT, RENDER_INIT_HEAD)] {
            let s = pe.sections.iter().find(|s| rva >= s.virtual_address && rva < s.virtual_address + s.raw_size).unwrap();
            let o = (s.raw_offset + rva - s.virtual_address) as usize;
            assert_eq!(&data[o..o + head.len()], head, "at {rva:#x}");
        }
    }
}
