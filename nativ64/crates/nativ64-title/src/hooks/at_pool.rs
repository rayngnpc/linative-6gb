//! The title's `atMemoryPool`: 48-byte entries on a lock-free free list, with a byte per entry
//! set while it is taken. Its global is at image+0x8f237c8 (stored at +0xcc1385 as the pool is
//! made). When the list runs dry the title writes through the null it gets (+0x4f3fc13,
//! `vmovups [rdi+0x10]`), so a busy scene can end the run. PengVIn (GPL-3.0,
//! `pengvin-loader/src/at_pool.rs`) saw its 20,000 entries go from 27% to 99% taken within
//! seven minutes of one.
//!
//! The pool is made [`GROWN`] entries: the title sizes it at +0xcc83ec as 48 times a count
//! from its config (`mov eax,[rax+18h]; shl eax,4; lea ebx,[rax+rax*2]`), which becomes
//! `mov ebx, GROWN*48`. The title still makes the storage itself, so it stays in the memory the
//! renderer expects (the pool is one of the 24 of vkx's Range E registry, read at boot). A
//! thread logs how full the pool is once a minute and warns from 90%.
//!
//! On by default for the reviewed build; `NATIV64_AT_POOL=off` keeps the title's size and
//! logs nothing.

use nativ64::image_patch::{Patch, PatchSet, Patcher};

/// Where the title sizes the pool, and what is there.
const SIZED_AT: u32 = 0xcc_83ec;
const SIZED_OLD: [u8; 9] = [0x8b, 0x40, 0x18, 0xc1, 0xe0, 0x04, 0x8d, 0x1c, 0x40];
/// Where the title stores the pool's global (`mov [rip+..], rsi` naming [`GLOBAL`]).
const MADE_AT: u32 = 0xcc_1385;
const MADE: [u8; 7] = [0x48, 0x89, 0x35, 0x3c, 0x24, 0x26, 0x08];
/// The store through null when the list is empty.
const NULL_STORE_AT: u32 = 0x4f3_fc13;
const NULL_STORE: [u8; 5] = [0xc5, 0xfc, 0x11, 0x47, 0x10];
/// The pool object's global.
const GLOBAL: u64 = 0x8f2_37c8;

/// Four times the title's 20,000 entries.
pub(crate) const GROWN: u32 = 80_000;
const ENTRY: u32 = 0x30;
/// The free list's 17-bit index: no pool has more entries.
const MOST: u32 = 0x1_ffff;
/// The pool's maker takes at most this many bytes.
const MAKER_LIMIT: u32 = 0x5f_ffff;
const _: () = assert!(GROWN < MOST && GROWN * ENTRY <= MAKER_LIMIT);

const EVERY: std::time::Duration = std::time::Duration::from_secs(60);

/// `mov ebx, bytes` and four `nop`s over the nine bytes of the sizing.
fn sized_code(bytes: u32) -> [u8; 9] {
    let b = bytes.to_le_bytes();
    [0xbb, b[0], b[1], b[2], b[3], 0x90, 0x90, 0x90, 0x90]
}

fn off(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("off" | "0"))
}

/// Unless `NATIV64_AT_POOL=off`.
pub(super) fn requested() -> bool {
    !off(std::env::var("NATIV64_AT_POOL").ok().as_deref())
}

/// The sizing patch, with the two sites it relies on checked as they are.
fn patch_set() -> PatchSet {
    let name = "at-pool";
    PatchSet {
        name: name.into(),
        patches: vec![
            Patch::new(name, SIZED_AT, &SIZED_OLD, &sized_code(GROWN * ENTRY)),
            Patch { offset: MADE.len(), write: Vec::new(), ..Patch::new(name, MADE_AT, &MADE, &[]) },
            Patch { offset: NULL_STORE.len(), write: Vec::new(), ..Patch::new(name, NULL_STORE_AT, &NULL_STORE, &[]) },
        ],
    }
}

/// Grows the pool and starts its watch. The number of entries it has now.
pub(super) fn install(p: &mut Patcher, reviewed: bool) -> Result<u32, String> {
    if !requested() {
        return Err("off (NATIV64_AT_POOL=off)".into());
    }
    if !reviewed {
        return Err("source PE SHA-256 does not match 1.0.2.1".into());
    }
    p.apply(&patch_set()).map_err(|why| why.to_string())?;
    watch(p.base() + GLOBAL);
    Ok(GROWN)
}

/// The head of the title's pool object (the layout vkx's Range E registry reads too).
#[repr(C)]
struct Pool {
    taken: *const u8,
    _owner: u64,
    _storage: u64,
    _head: u64,
    _entry: u32,
    count: u32,
}

/// Entries taken and the pool's size, or `None` while the pool is not made.
///
/// # Safety
/// `pool` is null or the title's pool object, whose `taken` bytes stay mapped.
unsafe fn sample(pool: *const Pool) -> Option<(u32, u32)> {
    if pool.is_null() {
        return None;
    }
    let (taken, count) = unsafe { (std::ptr::read_volatile(&(*pool).taken), std::ptr::read_volatile(&(*pool).count)) };
    if taken.is_null() || count == 0 || count > MOST {
        return None;
    }
    // Read while the title takes and frees: off by those in flight, enough for a trend.
    let used = (0..count as usize)
        .filter(|&i| unsafe { std::ptr::read_volatile(taken.add(i)) } & 1 != 0)
        .count() as u32;
    Some((used, count))
}

/// The warning step a fill level reaches: a step of 5% from 90%, 0 below.
fn warn_step(percent: u64) -> u64 {
    if percent >= 90 { percent / 5 } else { 0 }
}

fn watch(global: u64) {
    let spawned = std::thread::Builder::new().name("nativ64 at-pool".into()).spawn(move || {
        let mut warned = 0;
        loop {
            std::thread::sleep(EVERY);
            // SAFETY: the global lies in the mapped image, which lives as long as the process;
            // the pool it names is the title's.
            let pool = unsafe { std::ptr::read_volatile(global as *const *const Pool) };
            let Some((used, count)) = (unsafe { sample(pool) }) else { continue };
            let percent = u64::from(used) * 100 / u64::from(count);
            eprintln!("nativ64-title: at-pool: {used} of {count} entries taken ({percent}%)");
            let step = warn_step(percent);
            if step > warned {
                warned = step;
                eprintln!("nativ64-title: at-pool: nearly full ({percent}%); the game crashes when it runs out");
            }
        }
    });
    if let Err(e) = spawned {
        eprintln!("nativ64-title: at-pool: not watched, no thread: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizing_is_mov_ebx_of_the_grown_bytes() {
        assert_eq!(sized_code(GROWN * ENTRY), [0xbb, 0x00, 0x98, 0x3a, 0x00, 0x90, 0x90, 0x90, 0x90]);
        assert_eq!(sized_code(1).len(), SIZED_OLD.len());
    }

    #[test]
    fn the_made_store_names_the_global() {
        // mov [rip+disp32], rsi: the displacement from the next instruction.
        let disp = i32::from_le_bytes(MADE[3..7].try_into().unwrap());
        assert_eq!((i64::from(MADE_AT) + MADE.len() as i64 + i64::from(disp)) as u64, GLOBAL);
    }

    #[test]
    fn only_the_sizing_is_written() {
        let set = patch_set();
        let written: Vec<_> = set.patches.iter().filter(|p| !p.write.is_empty()).map(|p| p.rva).collect();
        assert_eq!(written, [SIZED_AT]);
        for p in &set.patches {
            assert!(p.offset + p.write.len() <= p.expect.len());
        }
    }

    #[test]
    fn counts_the_entries_marked_taken() {
        let taken = [1u8, 0, 1, 3, 0, 2];
        let pool = Pool { taken: taken.as_ptr(), _owner: 0, _storage: 0, _head: 0, _entry: ENTRY, count: 6 };
        assert_eq!(unsafe { sample(&pool) }, Some((3, 6)));
        assert_eq!(unsafe { sample(std::ptr::null()) }, None);
        let unmade = Pool { taken: std::ptr::null(), ..pool };
        assert_eq!(unsafe { sample(&unmade) }, None);
        let too_big = Pool { taken: taken.as_ptr(), _owner: 0, _storage: 0, _head: 0, _entry: ENTRY, count: MOST + 1 };
        assert_eq!(unsafe { sample(&too_big) }, None);
    }

    #[test]
    fn warns_from_ninety_percent_in_steps_of_five() {
        assert_eq!(warn_step(89), 0);
        assert_eq!(warn_step(90), 18);
        assert_eq!(warn_step(94), 18);
        assert_eq!(warn_step(95), 19);
        assert_eq!(warn_step(100), 20);
    }

    #[test]
    fn off_only_when_asked() {
        assert!(!off(None));
        assert!(!off(Some("on")));
        assert!(off(Some("off")));
        assert!(off(Some(" 0 ")));
    }

    /// The expected bytes against the title's executable
    /// (`NATIV64_TITLE_EXE`, else the workspace's copy).
    #[test]
    #[ignore = "reads the title's executable: cargo test -- --ignored"]
    fn expected_bytes_are_the_titles() {
        let path = std::env::var_os("NATIV64_TITLE_EXE").filter(|p| !p.is_empty()).unwrap_or_else(|| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../title.exe").into()
        });
        let data = std::fs::read(path).expect("the title's executable");
        let pe = nativ64_loader::Pe::parse(&data).unwrap();
        for p in patch_set().patches {
            let s = pe.sections.iter().find(|s| p.rva >= s.virtual_address && p.rva < s.virtual_address + s.raw_size).unwrap();
            let o = (s.raw_offset + p.rva - s.virtual_address) as usize;
            assert_eq!(&data[o..o + p.expect.len()], p.expect.as_slice(), "at {:#x}", p.rva);
        }
    }
}
