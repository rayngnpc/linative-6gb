//! The title's hang detector (`sysWatchdog_ThreadEntry`) ends the run when its heartbeat stays
//! unchanged for 30 one-second samples. A title thread blocked in one of vkx's driver compiles
//! makes no progress it can see: on a first run without a pipeline cache, the render thread's
//! cold compiles (up to about a second each) outlasted the 30 seconds while a save loaded, and
//! the title ended the run. Larp feeds the same heartbeat during its pipeline waits
//! (`nativ64-larp` `glue::feed_watchdog`); this feeds it while vkx compiles
//! (`vkx_pipeline_compiles`, vkx.h 0.16): a compile under way, or one finished since the last
//! look. A hang with no compile moving still ends the run.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use nativ64::image_patch::Patcher;

/// The build these addresses are for: (PE `TimeDateStamp`, `SizeOfImage`) of 1.0.2.1.
pub const BUILD: (u32, u32) = (0x6AF7_83D4, 0x0B06_D000);

/// The heartbeat: an 8-byte time the title stores as it advances, in its writable data (the
/// same address larp feeds).
pub const HEARTBEAT: u32 = 0x071B_6338;

unsafe extern "C" {
    fn vkx_pipeline_compiles(in_flight: *mut u32, finished: *mut u64);
}

static AT: AtomicUsize = AtomicUsize::new(0);
static FEEDS: AtomicU64 = AtomicU64::new(0);

/// Times the heartbeat was fed so far.
pub fn feeds() -> u64 {
    FEEDS.load(Ordering::Relaxed)
}

/// (PE `TimeDateStamp`, `SizeOfImage`) of the image `patcher` holds, from its mapped headers.
pub(crate) fn build_of(patcher: &Patcher) -> Option<(u32, u32)> {
    let u32_at =
        |rva: u32| patcher.bytes(rva, 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let pe = u32_at(0x3c)?;
    (patcher.bytes(pe, 4)? == b"PE\0\0").then_some(())?;
    Some((u32_at(pe + 8)?, u32_at(pe + 0x50)?))
}

/// The heartbeat's address in the image `patcher` holds, or why it is not fed.
pub fn heartbeat(patcher: &Patcher) -> Result<usize, String> {
    match build_of(patcher) {
        Some(BUILD) => {}
        Some((stamp, image)) => {
            return Err(format!(
                "the title's build (stamp {stamp:#x}, image {image:#x}) is not 1.0.2.1"
            ));
        }
        None => return Err("the image has no PE headers".into()),
    }
    if HEARTBEAT as usize + 8 > patcher.size() || patcher.protection(HEARTBEAT) & libc::PROT_WRITE == 0
    {
        return Err("the heartbeat is not in the image's writable data".into());
    }
    Ok(patcher.base() as usize + HEARTBEAT as usize)
}

/// Whether a look at the compile counters says compiles are moving: one under way, or one
/// finished since the last look (`last`, updated).
pub fn compiling(in_flight: u32, finished: u64, last: &mut u64) -> bool {
    let moved = finished != *last;
    *last = finished;
    in_flight != 0 || moved
}

/// Feeds the title's heartbeat in `patcher`'s image while vkx compiles, from a thread of its own
/// started once. True when armed; a line says why not otherwise.
pub fn arm(patcher: &Patcher) -> bool {
    let at = match heartbeat(patcher) {
        Ok(at) => at,
        Err(why) => {
            eprintln!("nativ64-vkx: the title's hang detector is not fed during compiles: {why}");
            return false;
        }
    };
    AT.store(at, Ordering::Relaxed);
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("vkx-watchdog-feed".into()).spawn(|| {
            let mut last = 0u64;
            let mut told = false;
            loop {
                std::thread::sleep(Duration::from_millis(500));
                let (mut in_flight, mut finished) = (0u32, 0u64);
                // SAFETY: two plain out-values.
                unsafe { vkx_pipeline_compiles(&mut in_flight, &mut finished) };
                let at = AT.load(Ordering::Relaxed);
                if at == 0 || !compiling(in_flight, finished, &mut last) {
                    continue;
                }
                // SAFETY: this build's heartbeat, an aligned 8-byte value in the image's
                // writable data (checked by `heartbeat`); the title only stores times there and
                // compares them.
                unsafe { (*(at as *const AtomicU64)).fetch_add(1, Ordering::Relaxed) };
                FEEDS.fetch_add(1, Ordering::Relaxed);
                if !told {
                    told = true;
                    eprintln!("nativ64-vkx: the title's hang detector is fed while vkx compiles pipelines");
                }
            }
        });
        if let Err(e) = spawned {
            eprintln!("nativ64-vkx: the title's hang detector: no thread to feed it ({e})");
        }
    });
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use nativ64::image_patch::Prot;

    fn image(stamp: u32) -> (*mut u8, usize) {
        let size = BUILD.1 as usize;
        // SAFETY: a fresh anonymous mapping.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        } as *mut u8;
        assert_ne!(base.cast(), libc::MAP_FAILED);
        // SAFETY: the headers' bytes, inside the mapping above.
        let put = |at: usize, v: &[u8]| unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr(), base.add(at), v.len())
        };
        put(0x3c, &0x100u32.to_le_bytes());
        put(0x100, b"PE\0\0");
        put(0x108, &stamp.to_le_bytes());
        put(0x150, &BUILD.1.to_le_bytes());
        (base, size)
    }

    #[test]
    fn the_heartbeat_is_found_only_in_the_known_build_and_writable() {
        let size = BUILD.1 as usize;
        let writable = [Prot { start: 0, len: size, prot: libc::PROT_READ | libc::PROT_WRITE }];
        let read_only = [Prot { start: 0, len: size, prot: libc::PROT_READ }];
        let (other, _) = image(0x1234_5678);
        assert!(heartbeat(&Patcher::new(other, size, &writable)).unwrap_err().contains("not 1.0.2.1"));
        let (known, _) = image(BUILD.0);
        assert!(heartbeat(&Patcher::new(known, size, &read_only)).unwrap_err().contains("writable"));
        assert_eq!(
            heartbeat(&Patcher::new(known, size, &writable)),
            Ok(known as usize + HEARTBEAT as usize)
        );
    }

    #[test]
    fn compiles_move_while_one_runs_or_one_finished_since_the_last_look() {
        let mut last = 0;
        assert!(!compiling(0, 0, &mut last));
        assert!(compiling(1, 0, &mut last));
        assert!(compiling(0, 3, &mut last));
        assert_eq!(last, 3);
        assert!(!compiling(0, 3, &mut last));
        assert!(compiling(2, 3, &mut last));
    }
}
