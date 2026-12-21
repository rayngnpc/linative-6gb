//! What larp's hook package calls under `larp_loader::` (`larp-loader/src/detour.rs`,
//! `tls.rs`), with larp's names and arguments, over the [`Patcher`] nativ64's loader gives
//! the image patch provider. A copied hook file needs `use crate::loader as larp_loader;`
//! and no other change for these calls (seam spec 2.5, rule R3).
//!
//! The functions reach the patcher through [`with_patcher`]: the provider calls the hook
//! sets inside it, on its one thread, while the image loads and before any title code runs.
//! Called anywhere else (another thread, after the load) they change nothing and return
//! [`DetourError::NotLoading`].
//!
//! Each of [`detour`], [`replace`], [`call_site`] and [`patch`] compares the bytes first, as
//! larp does (a mismatch is [`DetourError::OtherCode`] and nothing is placed or written),
//! then builds its one patch with `Patcher::detour_to`, `replace_with`, `call_to` or
//! `Patch::new` and applies it as a set of its own. So each call writes at once, as in larp,
//! and every install function keeps larp's control flow: its own compare-first loops and its
//! panics after them. What differs from larp: the relays and copies sit in nativ64's code
//! slots, which become read-and-execute when the provider returns, so nothing here can be
//! placed once the title runs (larp never does).

use nativ64::image_patch::{Patch, PatchSet, Patcher, Refused, Room};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The most bytes a detour displaces: a five-byte jump can end inside an instruction of up
/// to fifteen.
const MAX_DISPLACED: usize = 19;

/// larp's errors (`larp-loader/src/detour.rs`), with the same texts, and one of nativ64's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DetourError {
    Length(usize),
    Displacement(usize),
    OtherCode(usize),
    NoRoom(usize),
    Reach(usize),
    Protect(usize),
    /// Not inside [`with_patcher`]: no image is being loaded on this thread.
    NotLoading(usize),
}

impl std::fmt::Display for DetourError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DetourError::Length(n) => write!(
                f,
                "a detour displaces 5 to {MAX_DISPLACED} bytes and a patch as many as it replaces, not {n}"
            ),
            DetourError::Displacement(at) => write!(f, "a displacement at {at} is not inside the displaced bytes"),
            DetourError::OtherCode(at) => write!(f, "the code at {at:#x} is not the code the hook was written for"),
            DetourError::NoRoom(at) => write!(f, "no free page near {at:#x}"),
            DetourError::Reach(at) => write!(f, "{at:#x} is out of reach of a 32-bit displacement"),
            DetourError::Protect(at) => write!(f, "the code at {at:#x} cannot be made writable"),
            DetourError::NotLoading(at) => {
                write!(f, "no image is being loaded on this thread: the code at {at:#x} was not changed")
            }
        }
    }
}

impl std::error::Error for DetourError {}

thread_local! {
    /// The patcher of the provider running on this thread, for the length of
    /// [`with_patcher`]; null outside it, and while one of the functions below uses it.
    static PATCHER: Cell<*mut ()> = const { Cell::new(std::ptr::null_mut()) };
}

/// What [`detour`], [`replace`], [`call_site`] and [`patch`] did on this thread since the last
/// [`take_tally`]: for the provider's line per hook set.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    pub detours: usize,
    pub replaced: usize,
    /// Patches and call sites (each a few bytes rewritten in place).
    pub patches: usize,
    /// Calls that returned an error, and the first of their errors.
    pub refused: usize,
    pub first_refusal: Option<DetourError>,
}

/// Which count of [`Tally`] a call that succeeded adds to.
#[derive(Clone, Copy)]
enum Kind {
    Detour,
    Replace,
    Patch,
}

thread_local! {
    static TALLY: std::cell::RefCell<Tally> = std::cell::RefCell::new(Tally::default());
}

/// Counts `result` as a call of `kind`, and gives it back.
fn tallied(kind: Kind, result: Result<(), DetourError>) -> Result<(), DetourError> {
    TALLY.with(|t| {
        let mut t = t.borrow_mut();
        match (&result, kind) {
            (Ok(()), Kind::Detour) => t.detours += 1,
            (Ok(()), Kind::Replace) => t.replaced += 1,
            (Ok(()), Kind::Patch) => t.patches += 1,
            (Err(e), _) => {
                t.refused += 1;
                t.first_refusal.get_or_insert_with(|| e.clone());
            }
        }
    });
    result
}

/// What this thread's calls did since the last call, and starts the counts again.
pub fn take_tally() -> Tally {
    TALLY.with(|t| std::mem::take(&mut *t.borrow_mut()))
}

pub(crate) fn count_ui_sites(n: usize) { TALLY.with(|t| t.borrow_mut().detours += n); }

/// Runs `f` with `p` as the patcher the functions of this module act on (the provider runs
/// on one thread, before any title code). What was set before is set again when `f` returns
/// or unwinds.
pub fn with_patcher<R>(p: &mut Patcher<'_>, f: impl FnOnce() -> R) -> R {
    struct Restore(*mut ());
    impl Drop for Restore {
        fn drop(&mut self) {
            PATCHER.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(PATCHER.with(|c| c.replace((p as *mut Patcher<'_>).cast())));
    f()
}

/// `f` with this thread's patcher, taken out for the call; `NotLoading(target)` without one.
pub(crate) fn current<R>(target: usize, f: impl FnOnce(&mut Patcher<'_>) -> Result<R, DetourError>) -> Result<R, DetourError> {
    let p = PATCHER.with(|c| c.replace(std::ptr::null_mut()));
    if p.is_null() {
        return Err(DetourError::NotLoading(target));
    }
    struct Restore(*mut ());
    impl Drop for Restore {
        fn drop(&mut self) {
            PATCHER.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(p);
    // SAFETY: set by `with_patcher` from a `&mut Patcher` borrowed for the whole of its `f`,
    // which this call runs inside (the pointer is cleared when it returns); taken out of the
    // cell meanwhile, so no other reference to it exists.
    f(unsafe { &mut *p.cast::<Patcher<'_>>() })
}

/// The image offset of `target`, if `len` bytes from there lie in the image.
fn rva_of(p: &Patcher<'_>, target: usize, len: usize) -> Option<u32> {
    let rva = u32::try_from(target.checked_sub(p.base() as usize)?).ok()?;
    p.bytes(rva, len).map(|_| rva)
}

/// The image offset of `target` if the image holds `bytes` there; `OtherCode` otherwise.
fn compare(p: &Patcher<'_>, target: usize, bytes: &[u8]) -> Result<u32, DetourError> {
    let rva = rva_of(p, target, bytes.len()).ok_or(DetourError::OtherCode(target))?;
    if p.bytes(rva, bytes.len()) != Some(bytes) {
        return Err(DetourError::OtherCode(target));
    }
    Ok(rva)
}

/// Applies `patch` as a set of its own.
fn apply(p: &mut Patcher<'_>, patch: Patch, target: usize) -> Result<(), DetourError> {
    let set = PatchSet { name: "larp".into(), patches: vec![patch] };
    p.apply(&set).map_err(|why| match why {
        Refused::Protect(_) => DetourError::Protect(target),
        Refused::Outside | Refused::Differs | Refused::WithItsSet => DetourError::OtherCode(target),
    })
}

/// Why `Patcher::detour_to` refused bytes that matched: a displacement whose operand no slot
/// after the image reaches (`Reach`, with that operand's address), else no slot (`NoRoom`).
fn not_placed(p: &Patcher<'_>, target: usize, displaced: &[u8], rip_relative: &[usize]) -> DetourError {
    let image_end = p.base() + p.size() as u64;
    for &at in rip_relative {
        let disp = i32::from_le_bytes([displaced[at], displaced[at + 1], displaced[at + 2], displaced[at + 3]]);
        let aimed = (target as u64 + at as u64 + 4).wrapping_add_signed(i64::from(disp));
        if nativ64::image_patch::rel32(image_end, aimed).is_none() {
            return DetourError::Reach(aimed as usize);
        }
    }
    DetourError::NoRoom(target)
}

/// Install an entry probe whose return address is supplied by the entry callback.
/// Compare before allocating either stub; publish the return stub before the jump.
pub(crate) unsafe fn return_probe(target: usize, prologue: &[u8], before: nativ64::image_patch::Before,
    after: nativ64::image_patch::After, stub: &std::sync::atomic::AtomicU64) -> Result<(), DetourError> {
    tallied(Kind::Detour, current(target, |p| {
        let rva = compare(p, target, prologue)?;
        let ret = p.after_stub("look_pull return", after).ok_or(DetourError::NoRoom(target))?;
        let patch = p.hook_entry("look_pull entry", rva, prologue, before).ok_or(DetourError::NoRoom(target))?;
        stub.store(ret, Ordering::Release);
        apply(p, patch, target)
    }))
}

/// Replace a reviewed, aligned data pointer, checking both title functions are
/// executable within this same mapping. No title code runs during placement.
pub(crate) fn movie_pointer(slot: usize, builder: usize, assign: usize, hook: usize) -> Result<(), DetourError> {
    tallied(Kind::Patch, current(slot, |p| {
        let offset = |addr: usize| addr.checked_sub(p.base() as usize).and_then(|r| u32::try_from(r).ok()).filter(|&r| (r as usize) < p.size());
        let executable = |addr| offset(addr).is_some_and(|r| p.protection(r) & libc::PROT_EXEC != 0);
        let rva = offset(slot).ok_or(DetourError::OtherCode(slot))?;
        if slot % 8 != 0 || p.protection(rva) & (libc::PROT_EXEC | libc::PROT_READ) != libc::PROT_READ || !executable(builder) || !executable(assign) {
            return Err(DetourError::OtherCode(slot));
        }
        let old = builder.to_le_bytes();
        compare(p, slot, &old)?;
        apply(p, Patch::new("movie address builder", rva, &old, &hook.to_le_bytes()), slot)
    }))
}

/// Puts `hook` in place of the function at `target`, whose first bytes are `displaced`, and
/// stores in `original` what to call for the function as it was (same signature), before
/// the jump is written. `rip_relative` holds the offsets in `displaced` of the 32-bit
/// displacements of RIP-relative operands. On an error the function is as it was.
///
/// # Safety
/// As larp's: `target` is the start of a function of the image being loaded whose first
/// `displaced.len()` bytes are whole instructions that no branch targets and that hold no
/// relative branch; `hook` (an `extern "win64"` function) has the function's signature and
/// lives as long as the process.
pub unsafe fn detour(
    target: usize,
    displaced: &[u8],
    rip_relative: &[usize],
    hook: usize,
    original: &AtomicUsize,
) -> Result<(), DetourError> {
    tallied(Kind::Detour, place_detour(target, displaced, rip_relative, hook, original))
}

fn place_detour(
    target: usize,
    displaced: &[u8],
    rip_relative: &[usize],
    hook: usize,
    original: &AtomicUsize,
) -> Result<(), DetourError> {
    let len = displaced.len();
    if !(5..=MAX_DISPLACED).contains(&len) {
        return Err(DetourError::Length(len));
    }
    if let Some(&at) = rip_relative.iter().find(|&&at| at + 4 > len) {
        return Err(DetourError::Displacement(at));
    }
    current(target, |p| {
        let rva = compare(p, target, displaced)?;
        let (patch, copy) = p
            .detour_to("detour", rva, displaced, rip_relative, hook as u64)
            .ok_or_else(|| not_placed(p, target, displaced, rip_relative))?;
        original.store(copy as usize, Ordering::Release);
        apply(p, patch, target)
    })
}

/// Puts `hook` in place of the function at `target` for good: its entry, `entry`, jumps to
/// the hook through a relay; nothing that runs the function as it was is kept, so `entry`
/// may hold calls, branches and RIP-relative operands. On an error the function is as it
/// was.
///
/// # Safety
/// As larp's: `target` is the start of a function of the image being loaded, at least five
/// bytes long, whose first bytes are `entry` (whole instructions); `hook` has the function's
/// signature, does all the function did that its callers rely on, and lives as long as the
/// process.
pub unsafe fn replace(target: usize, entry: &[u8], hook: usize) -> Result<(), DetourError> {
    tallied(Kind::Replace, place_replace(target, entry, hook))
}

fn place_replace(target: usize, entry: &[u8], hook: usize) -> Result<(), DetourError> {
    let len = entry.len();
    if !(5..=MAX_DISPLACED).contains(&len) {
        return Err(DetourError::Length(len));
    }
    current(target, |p| {
        let rva = compare(p, target, entry)?;
        let patch = p
            .replace_with("replace", rva, entry, hook as u64)
            .ok_or(DetourError::NoRoom(target))?;
        apply(p, patch, target)
    })
}

/// Makes the call at `target` (the five bytes `old`: `E8` and a 32-bit displacement) call
/// `hook` in place of the function it named; the arguments and the return are the call's
/// own. On an error the code is as it was.
///
/// # Safety
/// As larp's: `target` is a direct call in the image being loaded whose bytes are `old`;
/// `hook` may be called there and lives as long as the process.
pub unsafe fn call_site(target: usize, old: &[u8; 5], hook: usize) -> Result<(), DetourError> {
    tallied(Kind::Patch, place_call_site(target, old, hook))
}

fn place_call_site(target: usize, old: &[u8; 5], hook: usize) -> Result<(), DetourError> {
    if old[0] != 0xE8 {
        return Err(DetourError::OtherCode(target));
    }
    current(target, |p| {
        let rva = compare(p, target, old)?;
        let patch = p.call_to("call", rva, old, hook as u64).ok_or(DetourError::NoRoom(target))?;
        apply(p, patch, target)
    })
}

/// `len` zeroed, writable bytes that a 32-bit displacement in code near `target` reaches,
/// for a table of the title's moved out of its image ([`patch`] then aims the instructions
/// that address it). A data room of the patcher: it lives as long as the image.
pub fn near_data(target: usize, len: usize) -> Result<usize, DetourError> {
    current(target, |p| {
        let name = format!("larp data near image+{:#x}", target.wrapping_sub(p.base() as usize));
        p.room(&name, len, Room::Data)
            .map(|at| at as usize)
            .ok_or(DetourError::NoRoom(target))
    })
}

/// Writes `new` over the bytes `old` of title code at `target` (whole instructions of the
/// same length). On an error the code is as it was.
///
/// # Safety
/// As larp's: `target` is code of the image being loaded whose bytes `old` are whole
/// instructions, and `new` is code that may stand there.
pub unsafe fn patch(target: usize, old: &[u8], new: &[u8]) -> Result<(), DetourError> {
    tallied(Kind::Patch, place_patch(target, old, new))
}

fn place_patch(target: usize, old: &[u8], new: &[u8]) -> Result<(), DetourError> {
    let len = old.len();
    if len == 0 || new.len() != len {
        return Err(DetourError::Length(new.len()));
    }
    current(target, |p| {
        let rva = compare(p, target, old)?;
        apply(p, Patch::new("patch", rva, old, new), target)
    })
}

/// The slot of a thread's TLS array that holds the title's static TLS block. nativ64 gives
/// the main image index 0 and writes 0 at its `AddressOfIndex` (seam spec G8), so the title's
/// own `gs:[0x58]` then `[0]` is already right and nothing is redirected.
pub fn title_tls_index() -> Option<u32> {
    Some(0)
}

/// The calling thread's TLS array (`TEB.ThreadLocalStoragePointer`, `gs:[0x58]`), 0 on a
/// thread with no TEB. nativ64 gives title threads a TEB at the gs base; host threads have
/// none (gs base 0), where the load would fault (seam spec G9). In place of the hook
/// package's inline `mov {}, gs:[0x58]` (rule R5).
pub fn title_tls_array() -> usize {
    if gs_base() == 0 {
        return 0;
    }
    let array: usize;
    // SAFETY: reads the TEB field of the calling thread, which has a TEB.
    unsafe {
        std::arch::asm!("mov {}, gs:[0x58]", out(reg) array, options(nostack, readonly, preserves_flags))
    };
    array
}

/// The calling thread's gs base (`arch_prctl(ARCH_GET_GS)`); 0 if none or if the call fails.
/// A base found is kept for the thread (a TEB stays for the thread's life); none is asked
/// again, since a thread may be given its TEB after a first call.
fn gs_base() -> usize {
    thread_local! {
        static BASE: Cell<usize> = const { Cell::new(0) };
    }
    BASE.with(|kept| {
        if kept.get() != 0 {
            return kept.get();
        }
        const ARCH_GET_GS: libc::c_int = 0x1004;
        let mut base = 0usize;
        // SAFETY: arch_prctl writes the gs base into `base`, a local.
        let r = unsafe { libc::syscall(libc::SYS_arch_prctl, ARCH_GET_GS, &mut base as *mut usize) };
        let base = if r == 0 { base } else { 0 };
        kept.set(base);
        base
    })
}

#[cfg(test)]
mod tests {
    //! Each function on a synthetic image (anonymous memory holding a few functions of
    //! machine code, read and execute as a loaded image's text is), through a [`Patcher`] as
    //! the loader's provider gives it, as in `nativ64::image_patch`'s tests.
    use super::*;
    use nativ64::image_patch::{Patched, Prot};

    const IMAGE: usize = 0x10000;

    struct Synthetic {
        base: *mut u8,
        prots: Vec<Prot>,
    }

    impl Synthetic {
        fn new(code: &[(usize, &[u8])]) -> Synthetic {
            let p = unsafe {
                libc::mmap(std::ptr::null_mut(), IMAGE, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0)
            };
            assert_ne!(p, libc::MAP_FAILED);
            let base = p.cast::<u8>();
            for (at, bytes) in code {
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), base.add(*at), bytes.len()) };
            }
            let prot = libc::PROT_READ | libc::PROT_EXEC;
            assert_eq!(unsafe { libc::mprotect(p, IMAGE, prot) }, 0);
            Synthetic { base, prots: vec![Prot { start: 0, len: IMAGE, prot }] }
        }

        fn at(&self, rva: usize) -> usize {
            self.base as usize + rva
        }

        fn bytes(&self, rva: usize, len: usize) -> Vec<u8> {
            unsafe { std::slice::from_raw_parts(self.base.add(rva), len) }.to_vec()
        }

        /// Runs `install` with the free functions aimed at this image, as the provider will;
        /// what patching left (keep it while calling).
        fn install(&self, install: impl FnOnce()) -> Patched {
            let mut p = Patcher::new(self.base, IMAGE, &self.prots);
            with_patcher(&mut p, install);
            p.finish().unwrap()
        }
    }

    impl Drop for Synthetic {
        fn drop(&mut self) {
            unsafe { libc::munmap(self.base.cast(), IMAGE) };
        }
    }

    // mov rax, [rip + to WORD_AT] | add rax, rcx; ret: the image's word plus rcx
    const LOAD_AT: usize = 0x1000;
    const WORD_AT: usize = 0x6000;

    fn load() -> Vec<u8> {
        let mut code = vec![0x48, 0x8b, 0x05];
        code.extend(((WORD_AT as i64 - (LOAD_AT as i64 + 7)) as i32).to_le_bytes());
        code.extend([0x48, 0x01, 0xc8, 0xc3]);
        code
    }

    type Unary = extern "win64" fn(u64) -> u64;
    type Four = extern "win64" fn(u64, u64, u64, u64) -> u64;

    static LOAD: AtomicUsize = AtomicUsize::new(0);

    /// Twice what the function as it was gives.
    extern "win64" fn twice_load(x: u64) -> u64 {
        let original: Unary = unsafe { std::mem::transmute(LOAD.load(Ordering::Acquire)) };
        original(x) * 2
    }

    #[test]
    fn detour_calls_the_original_which_reads_the_image_global() {
        let image = Synthetic::new(&[(LOAD_AT, &load()), (WORD_AT, &7u64.to_le_bytes())]);
        let entry = load()[..7].to_vec();
        let hook = twice_load as Unary as usize;
        let target = image.at(LOAD_AT);
        let unused = AtomicUsize::new(0);
        // outside a provider nothing is changed
        assert_eq!(unsafe { detour(target, &entry, &[3], hook, &unused) }, Err(DetourError::NotLoading(target)));
        let patched = image.install(|| unsafe {
            assert_eq!(detour(target, &entry[..4], &[], hook, &unused), Err(DetourError::Length(4)));
            assert_eq!(detour(target, &[0x90; 20], &[], hook, &unused), Err(DetourError::Length(20)));
            assert_eq!(detour(target, &entry, &[4], hook, &unused), Err(DetourError::Displacement(4)));
            let mut other = entry.clone();
            other[2] = 0x0d;
            assert_eq!(detour(target, &other, &[3], hook, &unused), Err(DetourError::OtherCode(target)));
            // past the image's end
            let end = image.at(IMAGE - 3);
            assert_eq!(detour(end, &entry, &[3], hook, &unused), Err(DetourError::OtherCode(end)));
            assert_eq!(unused.load(Ordering::Relaxed), 0);
            assert_eq!(image.bytes(LOAD_AT, 7), entry);
            detour(target, &entry, &[3], hook, &LOAD).unwrap();
        });
        assert_eq!(image.bytes(LOAD_AT, 7)[0], 0xe9);
        assert_eq!(image.bytes(LOAD_AT, 7)[5..], [0xcc, 0xcc]);
        let f: Unary = unsafe { std::mem::transmute(target) };
        let original: Unary = unsafe { std::mem::transmute(LOAD.load(Ordering::Acquire)) };
        // the copy of the mov reads the word of the image, 7
        assert_eq!(original(1), 8);
        assert_eq!(f(1), 16);
        assert_eq!(f(3), 20);
        drop(patched);
    }

    #[test]
    fn detour_out_of_reach_is_refused() {
        // mov rax, [rip - 2 GiB]: no slot after the image reaches it
        let far = [0x48, 0x8b, 0x05, 0, 0, 0, 0x80];
        let image = Synthetic::new(&[(LOAD_AT, &far)]);
        let target = image.at(LOAD_AT);
        let aimed = target + 7 - (1 << 31);
        let patched = image.install(|| unsafe {
            assert_eq!(detour(target, &far, &[3], 0x1000, &AtomicUsize::new(0)), Err(DetourError::Reach(aimed)));
            // the same bytes with no displacement named: placed
            detour(target, &far, &[], 0x1000, &AtomicUsize::new(0)).unwrap();
        });
        assert_eq!(image.bytes(LOAD_AT, 1), [0xe9]);
        drop(patched);
    }

    #[test]
    fn detour_refused_writes_nothing() {
        let image = Synthetic::new(&[(LOAD_AT, &load())]);
        let far = [0x48, 0x8b, 0x05, 0, 0, 0, 0x80];
        let target = image.at(LOAD_AT);
        let original = AtomicUsize::new(0);
        let patched = image.install(|| unsafe {
            // other bytes: refused before a slot is taken or `original` is stored
            assert_eq!(detour(target, &far, &[3], 0x1000, &original), Err(DetourError::OtherCode(target)));
        });
        assert_eq!(original.load(Ordering::Relaxed), 0);
        assert_eq!(image.bytes(LOAD_AT, 11), load());
        drop(patched);
    }

    // a*1000 + b*100 + c*10 + d (Windows arguments rcx, rdx, r8, r9)
    const DIGITS: [u8; 26] = [
        0x48, 0x69, 0xc1, 0xe8, 0x03, 0, 0, 0x48, 0x6b, 0xd2, 0x64, 0x48, 0x01, 0xd0, 0x4d, 0x6b, 0xc0, 0x0a, 0x4c, 0x01,
        0xc0, 0x4c, 0x01, 0xc8, 0xc3, 0xcc,
    ];
    const DIGITS_AT: usize = 0x2000;
    const CALLER_AT: usize = 0x3000;

    /// sub rsp, 0x28; call DIGITS; add rsp, 0x28; ret (the call at +4)
    fn caller() -> Vec<u8> {
        let mut c = vec![0x48, 0x83, 0xec, 0x28, 0xe8];
        c.extend(((DIGITS_AT as i64 - (CALLER_AT as i64 + 9)) as i32).to_le_bytes());
        c.extend([0x48, 0x83, 0xc4, 0x28, 0xc3]);
        c
    }

    extern "win64" fn add_four(a: u64, b: u64, c: u64, d: u64) -> u64 {
        a + b + c + d
    }

    extern "win64" fn difference(a: u64, b: u64, _: u64, _: u64) -> u64 {
        a - b
    }

    #[test]
    fn replace_runs_the_hook_in_place_of_a_function_whose_entry_is_a_call() {
        let caller = caller();
        let image = Synthetic::new(&[(CALLER_AT, &caller), (DIGITS_AT, &DIGITS)]);
        let target = image.at(CALLER_AT);
        let f: Four = unsafe { std::mem::transmute(target) };
        assert_eq!(f(1, 2, 3, 4), 1234);
        let hook = add_four as Four as usize;
        assert_eq!(unsafe { replace(target, &caller[..9], hook) }, Err(DetourError::NotLoading(target)));
        let patched = image.install(|| unsafe {
            assert_eq!(replace(target, &caller[..4], hook), Err(DetourError::Length(4)));
            let mut other = caller[..9].to_vec();
            other[3] = 0x30;
            assert_eq!(replace(target, &other, hook), Err(DetourError::OtherCode(target)));
            assert_eq!(image.bytes(CALLER_AT, 9), caller[..9]);
            replace(target, &caller[..9], hook).unwrap();
        });
        assert_eq!(image.bytes(CALLER_AT, 9)[5..], [0xcc; 4]);
        assert_eq!(f(1, 2, 3, 4), 10);
        assert_eq!(f(10, 20, 30, 40), 100);
        drop(patched);
    }

    #[test]
    fn call_site_calls_the_hook_with_the_calls_arguments() {
        let caller = caller();
        let image = Synthetic::new(&[(CALLER_AT, &caller), (DIGITS_AT, &DIGITS)]);
        let site = image.at(CALLER_AT + 4);
        let old: [u8; 5] = caller[4..9].try_into().unwrap();
        let hook = difference as Four as usize;
        assert_eq!(unsafe { call_site(site, &old, hook) }, Err(DetourError::NotLoading(site)));
        let patched = image.install(|| unsafe {
            let mut jump = old;
            jump[0] = 0xe9;
            assert_eq!(call_site(site, &jump, hook), Err(DetourError::OtherCode(site)));
            let mut elsewhere = old;
            elsewhere[1] ^= 1;
            assert_eq!(call_site(site, &elsewhere, hook), Err(DetourError::OtherCode(site)));
            assert_eq!(image.bytes(CALLER_AT + 4, 5), old);
            call_site(site, &old, hook).unwrap();
        });
        let now = image.bytes(CALLER_AT + 4, 5);
        assert_eq!(now[0], 0xe8);
        assert_ne!(now, old);
        let f: Four = unsafe { std::mem::transmute(image.at(CALLER_AT)) };
        assert_eq!(f(50, 8, 0, 0), 42);
        drop(patched);
    }

    // mov rax, rcx; add rax, rdx | ret: rcx plus rdx
    const PLUS_AT: usize = 0x4000;
    const PLUS: [u8; 7] = [0x48, 0x89, 0xc8, 0x48, 0x01, 0xd0, 0xc3];

    #[test]
    fn patch_writes_only_over_the_bytes_expected() {
        let image = Synthetic::new(&[(PLUS_AT, &PLUS)]);
        let target = image.at(PLUS_AT + 3);
        // add rax, rdx -> sub rax, rdx
        let (old, new) = ([0x48, 0x01, 0xd0], [0x48, 0x29, 0xd0]);
        assert_eq!(unsafe { patch(target, &old, &new) }, Err(DetourError::NotLoading(target)));
        let patched = image.install(|| unsafe {
            assert_eq!(patch(target, &old, &new[..2]), Err(DetourError::Length(2)));
            assert_eq!(patch(target, &[], &[]), Err(DetourError::Length(0)));
            assert_eq!(patch(target, &[0x48, 0x01, 0xd1], &new), Err(DetourError::OtherCode(target)));
            let end = image.at(IMAGE - 1);
            assert_eq!(patch(end, &old, &new), Err(DetourError::OtherCode(end)));
            let below = image.at(0) - 1;
            assert_eq!(patch(below, &old, &new), Err(DetourError::OtherCode(below)));
            assert_eq!(image.bytes(PLUS_AT, 7), PLUS);
            patch(target, &old, &new).unwrap();
            // and back, as larp's capacities set does when a later site is refused
            patch(target, &new, &old).unwrap();
            patch(target, &old, &new).unwrap();
        });
        let f: extern "win64" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(image.at(PLUS_AT)) };
        assert_eq!(f(50, 8), 42);
        drop(patched);
    }

    #[test]
    fn near_data_is_zeroed_writable_and_in_reach() {
        let image = Synthetic::new(&[(PLUS_AT, &PLUS)]);
        let target = image.at(PLUS_AT);
        assert_eq!(near_data(target, 0x40000), Err(DetourError::NotLoading(target)));
        let mut table = 0;
        let patched = image.install(|| table = near_data(target, 0x40000).unwrap());
        let bytes = unsafe { std::slice::from_raw_parts_mut(table as *mut u8, 0x40000) };
        assert!(bytes.iter().all(|&b| b == 0));
        bytes[0x3ffff] = 1;
        // the last byte is within a 32-bit displacement of the image's first
        assert!(table + 0x40000 - image.at(0) < 1 << 31);
        assert!(nativ64::image_patch::rel32(image.at(PLUS_AT) as u64 + 7, table as u64 + 0x3ffff).is_some());
        drop(patched);
    }

    #[test]
    fn with_patcher_nests_and_is_cleared_after() {
        let image = Synthetic::new(&[(PLUS_AT, &PLUS)]);
        let other = Synthetic::new(&[(PLUS_AT, &PLUS)]);
        let (old, new) = ([0x48, 0x01, 0xd0], [0x48, 0x29, 0xd0]);
        let patched = image.install(|| {
            let inner = other.install(|| unsafe { patch(other.at(PLUS_AT + 3), &old, &new).unwrap() });
            drop(inner);
            // the outer image again
            unsafe { patch(image.at(PLUS_AT + 3), &old, &new).unwrap() };
            assert_eq!(unsafe { patch(other.at(PLUS_AT + 3), &new, &old) }, Err(DetourError::OtherCode(other.at(PLUS_AT + 3))));
        });
        assert_eq!(unsafe { patch(image.at(PLUS_AT + 3), &new, &old) }, Err(DetourError::NotLoading(image.at(PLUS_AT + 3))));
        assert_eq!(image.bytes(PLUS_AT + 3, 3), new);
        assert_eq!(other.bytes(PLUS_AT + 3, 3), new);
        drop(patched);
    }

    #[test]
    fn the_tally_counts_each_kind_and_the_first_refusal() {
        let caller = caller();
        let image = Synthetic::new(&[(CALLER_AT, &caller), (DIGITS_AT, &DIGITS), (PLUS_AT, &PLUS), (LOAD_AT, &load())]);
        let hook = add_four as Four as usize;
        let plus = image.at(PLUS_AT + 3);
        let old: [u8; 5] = caller[4..9].try_into().unwrap();
        let original = AtomicUsize::new(0);
        take_tally();
        let patched = image.install(|| unsafe {
            assert_eq!(patch(plus, &[0x48, 0x01, 0xd1], &[0x48, 0x29, 0xd0]), Err(DetourError::OtherCode(plus)));
            assert_eq!(detour(plus, &[0x90; 4], &[], hook, &original), Err(DetourError::Length(4)));
            patch(plus, &[0x48, 0x01, 0xd0], &[0x48, 0x29, 0xd0]).unwrap();
            call_site(image.at(CALLER_AT + 4), &old, hook).unwrap();
            replace(image.at(DIGITS_AT), &DIGITS[..7], hook).unwrap();
            detour(image.at(LOAD_AT), &load()[..7], &[3], hook, &original).unwrap();
            // a data room is not counted
            near_data(image.at(PLUS_AT), 0x1000).unwrap();
        });
        assert_eq!(
            take_tally(),
            Tally { detours: 1, replaced: 1, patches: 2, refused: 2, first_refusal: Some(DetourError::OtherCode(plus)) }
        );
        assert_eq!(take_tally(), Tally::default());
        drop(patched);
    }

    #[test]
    fn errors_say_what_larps_say() {
        assert_eq!(
            DetourError::OtherCode(0x1400).to_string(),
            "the code at 0x1400 is not the code the hook was written for"
        );
        assert_eq!(
            DetourError::Length(3).to_string(),
            "a detour displaces 5 to 19 bytes and a patch as many as it replaces, not 3"
        );
    }

    #[test]
    fn the_title_tls_index_is_0() {
        assert_eq!(title_tls_index(), Some(0));
    }

    #[test]
    fn tls_array_is_0_without_a_teb_and_the_array_with_one() {
        std::thread::spawn(|| {
            // a host thread: gs base 0, no fault
            assert_eq!(title_tls_array(), 0);
            assert_eq!(title_tls_array(), 0);
            let mut array = [0x5151usize, 0];
            let teb = nativ64_loader::teb::install_for_current_thread(0, 0).unwrap();
            teb.set_tls_pointer(array.as_mut_ptr());
            // the same thread, given its TEB after a first call
            assert_eq!(title_tls_array(), array.as_ptr() as usize);
            assert_eq!(title_tls_array(), array.as_ptr() as usize);
            // as the hooks read the block: array[title_tls_index()]
            let block = unsafe { *(title_tls_array() as *const usize).add(title_tls_index().unwrap() as usize) };
            assert_eq!(block, 0x5151);
            // the TEB stays mapped until the thread is done with gs
            drop(teb);
        })
        .join()
        .unwrap();
        // another host thread is not given that answer
        std::thread::spawn(|| assert_eq!(title_tls_array(), 0)).join().unwrap();
    }
}
