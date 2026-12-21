//! Changes to the main image's bytes in memory, after it is mapped, relocated and bound and
//! before any of its code (or a package DLL's) runs. The file on disk is never touched.
//!
//! Nothing here knows what is changed or why. The loader (`nativ64-loader`, its
//! `LoadOptions::patches`) calls a [`Provider`] once with a [`Patcher`] for the main image, and
//! the provider asks for what it wants. Without a provider, or with one that asks for nothing, no byte of
//! the image changes, no memory is mapped and no thread is started.
//!
//! What a provider can ask for:
//! - [`Patcher::apply`]: a [`PatchSet`], all or nothing. Each [`Patch`] names a place in the
//!   image, the bytes expected there and the bytes to write over part of them. If any patch of
//!   the set finds other bytes (or lies outside the image), nothing of the set is written. The
//!   pages are made writable for the write and get their section's protection back.
//! - [`Patcher::room`]: zeroed memory placed after the image, within reach of a 32-bit
//!   displacement from any byte of it, for code a patch jumps to ([`Room::Code`], made
//!   read-and-execute once the provider returns) or data the image's code is pointed at
//!   ([`Room::Data`], read-write). It lives as long as the image.
//! - [`Patcher::hold`]: a value written into the image's writable data again and again while
//!   the image runs (from the loader's `run_main` on), for data the title itself keeps
//!   changing. Only places inside a writable section are taken.
//!
//! - Hooks in the image's code (see [Hooks](#hooks)): [`Patcher::detour`] (a jump to machine
//!   code of the provider's, with a trampoline that runs the replaced instructions;
//!   [`Patcher::detour_relocated`] where some of them are relative to rip),
//!   [`Patcher::hook_entry`] and [`Patcher::redirect_call`] (a thunk that calls a routine of
//!   ours with the saved registers, [`Regs`]), [`Patcher::after_stub`] (a routine called
//!   when a hooked function returns). Each places its code in a code room and gives back the
//!   [`Patch`] that jumps there, for the provider to apply in a set with the rest: nothing of
//!   the image changes until that set is applied.
//! - Hooks to a function's address (a Rust `extern "win64"` function), as larp places them:
//!   [`Patcher::detour_to`] (the function runs the hook, which can call the function as it
//!   was), [`Patcher::replace_with`] (the function runs the hook for good),
//!   [`Patcher::call_to`] (one call calls the hook in place of its function) and
//!   [`Patcher::call_stub`] (instructions become a call of position independent code).
//!   Their relays and copies share code rooms in small slots, so a provider can place
//!   hundreds of them in a few rooms.
//!
//! Every patch applied or refused and every hold taken or refused is logged once by name
//! (`nativ64: image patch ...`).
//!
//! # Hooks
//!
//! The thunk of [`Patcher::hook_entry`] and [`Patcher::redirect_call`] saves the registers
//! the Windows x64 convention calls volatile (rax, rcx, rdx, r8 to r11, the flags, xmm0 to
//! xmm5), calls the routine with a pointer to the saved general registers on a 16-byte
//! aligned stack with its shadow space, restores them, runs the bytes it replaced and goes
//! on: the title sees the registers, flags and stack it would have seen. Everything else
//! (rbx, rbp, rdi, rsi, r12 to r15, xmm6 to xmm15) the routine must keep, as a Windows
//! routine does: it is an `extern "win64"` function ([`Before`], [`After`]). A plain
//! `extern "C"` routine on Linux would give the title back other rsi, rdi and xmm6 to xmm15,
//! and the types refuse one:
//!
//! ```compile_fail
//! use nativ64::image_patch::{Before, Regs};
//! unsafe extern "C" fn sysv(_: *mut Regs) {}
//! let _: Before = sysv;
//! ```
//!
//! The thunk, the return stub and their tests are larp's `larp-loader/src/callhook.rs`,
//! which took them unchanged from Darner (`darner-loader/src/callhook.rs`, GPL-3.0,
//! TrustNo1); here they are placed in rooms and the site is written through a [`PatchSet`]
//! instead of `VirtualProtect`, and the routines are `extern "win64"`.
//!
//! [`Patcher::detour_to`], [`Patcher::replace_with`], [`Patcher::call_to`] and
//! [`Patcher::call_stub`] do what larp's `larp-loader/src/detour.rs` (`detour`, `replace`,
//! `call_site`, `call_stub`) does, with the same relay (`jmp [rip+0]` and the address) and
//! the same re-aiming of displacements; here the slots are in code rooms, the jump back
//! from a copy is a `jmp rel32`, and the site is written through a [`PatchSet`].

use std::sync::Arc;
use std::time::Duration;

/// Bytes `expect` at image offset `rva`; `write` goes over them at `offset` (so the check may
/// cover more than what is written, for example the instruction after a changed one).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Patch {
    pub name: String,
    pub rva: u32,
    pub expect: Vec<u8>,
    pub offset: usize,
    pub write: Vec<u8>,
}

impl Patch {
    /// A patch that writes `write` at `rva` over the same number of bytes `expect`.
    pub fn new(name: impl Into<String>, rva: u32, expect: &[u8], write: &[u8]) -> Patch {
        Patch {
            name: name.into(),
            rva,
            expect: expect.to_vec(),
            offset: 0,
            write: write.to_vec(),
        }
    }
}

/// Patches applied together or not at all.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PatchSet {
    pub name: String,
    pub patches: Vec<Patch>,
}

/// What a room of [`Patcher::room`] holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Room {
    /// Code: writable until the provider returns, then read and execute only.
    Code,
    /// Data: read-write for as long as the image lives.
    Data,
}

/// Why a patch or a set was not applied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refused {
    /// Its place (or its write) lies outside the image.
    Outside,
    /// The bytes there are not the ones expected.
    Differs,
    /// It is well formed and matches, but another patch of its set was refused.
    WithItsSet,
    /// The protection could not be changed (errno).
    Protect(i32),
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refused::Outside => f.write_str("outside the image"),
            Refused::Differs => f.write_str("the bytes there are not the ones expected"),
            Refused::WithItsSet => f.write_str("another patch of its set was refused"),
            Refused::Protect(e) => write!(f, "mprotect failed (errno {e})"),
        }
    }
}

/// A provider: called once per load of the main image (see the module doc).
#[derive(Clone)]
pub struct Provider(pub Arc<dyn Fn(&mut Patcher) + Send + Sync>);

impl Provider {
    pub fn new(f: impl Fn(&mut Patcher) + Send + Sync + 'static) -> Provider {
        Provider(Arc::new(f))
    }
}

impl std::fmt::Debug for Provider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Provider")
    }
}

fn errno() -> i32 {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

/// A protection the loader gave a range of the image (offsets in it) when it mapped it, in the
/// order given (a later range wins, as `mprotect` did).
#[derive(Clone, Copy, Debug)]
pub struct Prot {
    pub start: usize,
    pub len: usize,
    pub prot: i32,
}

/// A mapping owned by the image (rooms), unmapped with it.
pub struct Mapping {
    at: *mut u8,
    len: usize,
}

// SAFETY: plain memory owned by the image.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

impl Drop for Mapping {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.at.cast(), self.len) };
    }
}

/// A value held in the image's data ([`Patcher::hold`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hold {
    pub name: String,
    pub rva: u32,
    pub value: Vec<u8>,
}

/// What a provider gets: read access to the image, and the requests above.
pub struct Patcher<'a> {
    source: Option<&'a [u8]>,
    base: *mut u8,
    size: usize,
    prots: &'a [Prot],
    rooms: Vec<(Mapping, Room)>,
    /// The code room [`Patcher::code_slot`] cuts slots from: its address, the bytes used and
    /// its length.
    slots: Option<(u64, usize, usize)>,
    holds: Vec<Hold>,
    every: Duration,
    /// Patches applied, by name (for tests and the caller's summary).
    applied: Vec<String>,
}

/// The size of a code room of slots ([`Patcher::code_slot`]).
const SLOT_ROOM: usize = 1 << 16;
/// The fewest and the most bytes a hook of [`Patcher::detour_to`], [`Patcher::replace_with`]
/// or [`Patcher::call_stub`] covers: a five-byte jump or call can end inside an instruction
/// of up to fifteen.
const COVERED: std::ops::RangeInclusive<usize> = 5..=19;
/// `jmp [rip+0]` and the address after it: a jump that touches no register.
const RELAY_LEN: usize = 14;

/// How far past the image a room is looked for: rooms are placed one after another from the
/// first page after the image, at the first free place. As far as a 32-bit displacement
/// reaches (the loop checks the reach itself): other mappings may sit right after the image
/// (in the tests, other images loaded beside this one filled a 256 MiB limit).
const ROOM_SEARCH: usize = 1 << 31;

impl<'a> Patcher<'a> {
    /// For the loader: the image mapped at `base`, `size` bytes, with the protections `prots`.
    pub fn new(base: *mut u8, size: usize, prots: &'a [Prot]) -> Patcher<'a> {
        Patcher {
            source: None,
            base,
            size,
            prots,
            rooms: Vec::new(),
            slots: None,
            holds: Vec::new(),
            every: Duration::from_millis(100),
            applied: Vec::new(),
        }
    }

    /// Original bytes passed to the loader, before relocation or patching.
    pub fn with_source(mut self, bytes: &'a [u8]) -> Self {
        self.source = Some(bytes);
        self
    }

    pub fn source(&self) -> Option<&[u8]> { self.source }

    pub fn base(&self) -> u64 {
        self.base as u64
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// `len` bytes of the image at `rva`, as they are now.
    pub fn bytes(&self, rva: u32, len: usize) -> Option<&[u8]> {
        let end = (rva as usize).checked_add(len)?;
        (end <= self.size)
            .then(|| unsafe { std::slice::from_raw_parts(self.base.add(rva as usize), len) })
    }

    /// The protection of the image's page holding `rva` (`PROT_*`), as the loader set it.
    pub fn protection(&self, rva: u32) -> i32 {
        page_prot(self.prots, rva as usize)
    }

    /// Applies `set`, all or nothing; logs each patch once. `Ok` when all of it was written.
    pub fn apply(&mut self, set: &PatchSet) -> Result<(), Refused> {
        let checks: Vec<Result<(), Refused>> = set.patches.iter().map(|p| self.check(p)).collect();
        let first_bad = checks.iter().find_map(|c| c.clone().err());
        if let Some(why) = first_bad {
            for (p, c) in set.patches.iter().zip(&checks) {
                let reason = c.clone().err().unwrap_or(Refused::WithItsSet);
                eprintln!(
                    "nativ64: image patch {}: {} at image+{:#x} refused: {reason}",
                    set.name, p.name, p.rva
                );
            }
            return Err(why);
        }
        // A later mapping can refuse write permission even when the first one
        // allowed it. Acquire *all* page permissions before publishing a jump.
        let pages: std::collections::BTreeSet<_> = set.patches.iter().filter(|p| !p.write.is_empty()).flat_map(|p| {
            let at = p.rva as usize + p.offset;
            (at & !4095..(at + p.write.len()).div_ceil(4096) * 4096).step_by(4096)
        }).collect();
        let restore = |page: usize| {
            if unsafe { libc::mprotect(self.base.add(page).cast(), 4096, page_prot(self.prots, page)) } != 0 {
                // The loader cannot safely start a title with unknown page protections.
                eprintln!("nativ64: could not restore protection at image+{page:#x}");
                std::process::abort();
            }
        };
        for &page in &pages {
            let prot = page_prot(self.prots, page) | libc::PROT_READ | libc::PROT_WRITE;
            if unsafe { libc::mprotect(self.base.add(page).cast(), 4096, prot) } != 0 {
                let error = Refused::Protect(errno());
                for &opened in pages.range(..page) { restore(opened); }
                eprintln!("nativ64: image patch {} at image+{page:#x} refused: {error}", set.name);
                return Err(error);
            }
        }
        for p in &set.patches {
            let at = p.rva as usize + p.offset;
            unsafe { std::ptr::copy_nonoverlapping(p.write.as_ptr(), self.base.add(at), p.write.len()) };
        }
        for page in pages { restore(page); }
        for p in &set.patches {
            eprintln!(
                "nativ64: image patch {}: {} at image+{:#x} applied ({} bytes)",
                set.name,
                p.name,
                p.rva as usize + p.offset,
                p.write.len()
            );
            self.applied.push(p.name.clone());
        }
        Ok(())
    }

    fn check(&self, p: &Patch) -> Result<(), Refused> {
        if p.offset.checked_add(p.write.len()).is_none_or(|end| end > p.expect.len()) {
            return Err(Refused::Outside);
        }
        let there = self.bytes(p.rva, p.expect.len()).ok_or(Refused::Outside)?;
        if there != p.expect.as_slice() {
            return Err(Refused::Differs);
        }
        Ok(())
    }

    /// Zeroed memory of at least `len` bytes after the image, within reach of a 32-bit
    /// displacement from any byte of it; its address. `None` if no such memory could be mapped.
    pub fn room(&mut self, name: &str, len: usize, kind: Room) -> Option<u64> {
        let len = len.max(1).div_ceil(4096) * 4096;
        let image_end = self.base as usize + self.size;
        let mut at = self
            .rooms
            .iter()
            .map(|(m, _)| m.at as usize + m.len)
            .max()
            .unwrap_or(image_end)
            .div_ceil(1 << 16)
            * (1 << 16);
        // Reach: from the image's first byte to the room's last, below 2 GiB.
        while at + len - (self.base as usize) < (1usize << 31) && at < image_end + ROOM_SEARCH {
            let p = unsafe {
                libc::mmap(
                    at as *mut libc::c_void,
                    len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                    -1,
                    0,
                )
            };
            if p != libc::MAP_FAILED && p as usize == at {
                eprintln!(
                    "nativ64: image patch room {name}: {len} bytes at image+{:#x} ({})",
                    at - self.base as usize,
                    if kind == Room::Code { "code" } else { "data" }
                );
                self.rooms.push((Mapping { at: p.cast(), len }, kind));
                return Some(at as u64);
            }
            if p != libc::MAP_FAILED {
                unsafe { libc::munmap(p, len) };
            }
            at += 1 << 16;
        }
        eprintln!("nativ64: image patch room {name}: no room for {len} bytes within reach of the image");
        None
    }

    /// Writes `bytes` into a room of this patcher at `addr`; false if they do not lie in one.
    /// (A code room is written before the provider returns; it is not writable afterwards.)
    pub fn fill(&mut self, addr: u64, bytes: &[u8]) -> bool {
        let a = addr as usize;
        let inside = self
            .rooms
            .iter()
            .any(|(m, _)| a >= m.at as usize && a + bytes.len() <= m.at as usize + m.len);
        if inside {
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), a as *mut u8, bytes.len()) };
        }
        inside
    }

    /// Writes `hold.value` at image offset `hold.rva` every [`Patcher::hold_every`] while the
    /// image runs. Refused (false, logged) unless the place lies in a writable section.
    pub fn hold(&mut self, hold: Hold) -> bool {
        let end = (hold.rva as usize).checked_add(hold.value.len());
        let writable = !hold.value.is_empty()
            && end.is_some_and(|e| e <= self.size)
            && (hold.rva as usize..end.unwrap_or(0))
                .all(|b| page_prot(self.prots, b) & libc::PROT_WRITE != 0);
        if !writable {
            eprintln!(
                "nativ64: image hold {} at image+{:#x} refused: not in the image's writable data",
                hold.name, hold.rva
            );
            return false;
        }
        eprintln!(
            "nativ64: image hold {} at image+{:#x}: {} bytes held while the title runs",
            hold.name,
            hold.rva,
            hold.value.len()
        );
        self.holds.push(hold);
        true
    }

    /// How often the holds are written (default 100 ms).
    pub fn hold_every(&mut self, every: Duration) {
        self.every = every;
    }

    /// `code` in a code room of its own (see [`Patcher::room`]); its address.
    pub fn place_code(&mut self, name: &str, code: &[u8]) -> Option<u64> {
        let at = self.room(name, code.len(), Room::Code)?;
        self.fill(at, code).then_some(at)
    }

    /// A jump at `rva` into machine code of the caller's. `replaced` is what is expected at
    /// `rva`: whole instructions, at least 5 bytes, none of them relative to rip and none
    /// jumped into by other code, since they are copied as they are. A code room gets a
    /// trampoline (`replaced`, then a jump to `rva + replaced.len()`) and after it the
    /// caller's code, `code(at, original)` built for its own address `at` and the
    /// trampoline's `original`, at most `max_len` bytes (it goes on with `jmp original` to
    /// run the title's instructions). The patch that writes `jmp at` and `nop`s over
    /// `replaced`, for a set of the caller's: until it is applied the image is as it was.
    /// `None` (logged) when `replaced` has no room for the jump, no room is left, or the
    /// code is longer than `max_len`.
    pub fn detour(
        &mut self,
        name: &str,
        rva: u32,
        replaced: &[u8],
        max_len: usize,
        code: impl FnOnce(u64, u64) -> Vec<u8>,
    ) -> Option<Patch> {
        self.detour_relocated(name, rva, replaced, &[], max_len, code)
    }

    /// [`Patcher::detour`] over instructions some of which are relative to rip: `rip_relative`
    /// are the offsets in `replaced` of their 32-bit displacements, each the last four bytes of
    /// its instruction (no immediate after it), which the trampoline's copy has made to reach
    /// what they reached from the image. `None` (logged) as for `detour`, or when an offset lies
    /// outside `replaced`.
    pub fn detour_relocated(
        &mut self,
        name: &str,
        rva: u32,
        replaced: &[u8],
        rip_relative: &[usize],
        max_len: usize,
        code: impl FnOnce(u64, u64) -> Vec<u8>,
    ) -> Option<Patch> {
        if replaced.len() < 5 {
            eprintln!("nativ64: image patch detour {name}: {} bytes at image+{rva:#x} hold no jump", replaced.len());
            return None;
        }
        if rip_relative.iter().any(|&o| o + 4 > replaced.len()) {
            eprintln!("nativ64: image patch detour {name}: a displacement lies outside the {} bytes replaced", replaced.len());
            return None;
        }
        let site = self.base as u64 + u64::from(rva);
        let trampoline_len = (replaced.len() + 5).next_multiple_of(16);
        let room = self.room(name, trampoline_len + max_len, Room::Code)?;
        let mut trampoline = replaced.to_vec();
        if let Err(to) = reaim(&mut trampoline, site, room, rip_relative) {
            eprintln!("nativ64: image patch detour {name}: the copy at {room:#x} does not reach {to:#x}");
            return None;
        }
        trampoline.push(0xe9);
        trampoline.extend(rel32(room + replaced.len() as u64 + 5, site + replaced.len() as u64)?);
        trampoline.resize(trampoline_len, 0xcc);
        let at = room + trampoline_len as u64;
        let body = code(at, room);
        if body.len() > max_len {
            eprintln!("nativ64: image patch detour {name}: {} bytes of code, more than the {max_len} asked for", body.len());
            return None;
        }
        if !(self.fill(room, &trampoline) && self.fill(at, &body)) {
            return None;
        }
        let mut jump = vec![0xe9];
        jump.extend(rel32(site + 5, at)?);
        jump.resize(replaced.len(), 0x90);
        Some(Patch::new(name, rva, replaced, &jump))
    }

    /// The function entry at `rva`, whose first bytes are `prologue` (as for
    /// [`Patcher::detour`]'s `replaced`), jumps to a thunk that calls `before` with the saved
    /// registers, then runs `prologue` and the function on from after it. The patch to
    /// apply, or `None` (logged).
    pub fn hook_entry(&mut self, name: &str, rva: u32, prologue: &[u8], before: Before) -> Option<Patch> {
        if prologue.len() < 5 {
            eprintln!("nativ64: image patch hook {name}: {} bytes at image+{rva:#x} hold no jump", prologue.len());
            return None;
        }
        let entry = self.base as u64 + u64::from(rva);
        let thunk = self.place_code(name, &before_thunk(before as usize as u64, prologue, entry + prologue.len() as u64))?;
        let mut jump = vec![0xe9];
        jump.extend(rel32(entry + 5, thunk)?);
        jump.resize(prologue.len(), 0x90);
        Some(Patch::new(name, rva, prologue, &jump))
    }

    /// The `call` at `rva`, expected to be `call` of image offset `target`, calls a thunk
    /// that runs `before` with the saved registers, then `target`. The patch to apply (its
    /// expected bytes are that call), or `None` (logged).
    pub fn redirect_call(&mut self, name: &str, rva: u32, target: u32, before: Before) -> Option<Patch> {
        let (site, to) = (self.base as u64 + u64::from(rva), self.base as u64 + u64::from(target));
        let mut call = vec![0xe8];
        call.extend(rel32(site + 5, to)?);
        let thunk = self.place_code(name, &before_thunk(before as usize as u64, &[], to))?;
        let mut new = vec![0xe8];
        new.extend(rel32(site + 5, thunk)?);
        Some(Patch::new(name, rva, &call, &new))
    }

    /// The `call` at `rva`, expected to be `call` of image offset `target`, calls `function`
    /// instead (an `extern "win64"` function of the caller's with the target's signature, which
    /// calls the target itself if it should run), through a jump in a code room. The patch to
    /// apply (its expected bytes are that call), or `None` (logged).
    pub fn replace_call(&mut self, name: &str, rva: u32, target: u32, function: u64) -> Option<Patch> {
        let (site, to) = (self.base as u64 + u64::from(rva), self.base as u64 + u64::from(target));
        let mut call = vec![0xe8];
        call.extend(rel32(site + 5, to)?);
        // movabs rax, function; jmp rax (rax carries no argument in the Windows convention)
        let mut jump = vec![0x48, 0xb8];
        jump.extend(function.to_le_bytes());
        jump.extend([0xff, 0xe0]);
        let thunk = self.place_code(name, &jump)?;
        let mut new = vec![0xe8];
        new.extend(rel32(site + 5, thunk)?);
        Some(Patch::new(name, rva, &call, &new))
    }

    /// The address of a stub that a hooked function can be made to return to (a [`Before`]
    /// routine puts it in [`Regs::ret`]): it calls `after` with the function's `rax` and the
    /// slot the routine must write the real return address into, then returns there with
    /// `rax` and xmm0 as the function left them. Made while the provider runs (rooms are
    /// fixed once it returns); one stub serves every call.
    pub fn after_stub(&mut self, name: &str, after: After) -> Option<u64> {
        self.place_code(name, &after_code(after as usize as u64))
    }

    /// `len` bytes (rounded up to 16) of a code room shared with other slots; its address. A
    /// new code room of 64 KiB (or of `len`, if more) when the current one has no room left.
    /// A slot is written with [`Patcher::fill`] and becomes read-and-execute with its room in
    /// [`Patcher::finish`].
    fn code_slot(&mut self, len: usize) -> Option<u64> {
        let len = len.max(1).next_multiple_of(16);
        if let Some((at, used, size)) = &mut self.slots {
            if *used + len <= *size {
                let slot = *at + *used as u64;
                *used += len;
                return Some(slot);
            }
        }
        let size = len.max(SLOT_ROOM).next_multiple_of(4096);
        let at = self.room("code slots", size, Room::Code)?;
        self.slots = Some((at, len, size));
        Some(at)
    }

    /// `code` in a code slot, padded with `int3`; its address.
    fn slot_code(&mut self, code: &[u8]) -> Option<u64> {
        let slot = self.code_slot(code.len())?;
        let mut padded = code.to_vec();
        padded.resize(code.len().max(1).next_multiple_of(16), 0xcc);
        self.fill(slot, &padded).then_some(slot)
    }

    /// The function at `rva`, whose first bytes are `displaced`, runs `hook` (an absolute
    /// address, a function with the same signature, Windows convention) in its place. The
    /// patch to apply, and the address that runs the function as it was, for the hook to call
    /// (stored where the hook finds it before the patch is applied).
    ///
    /// `displaced` is 5 to 19 bytes of whole instructions, none of them a relative branch or
    /// call and none jumped into by other code; `rip_relative` are the offsets in it of the
    /// 32-bit displacements of rip-relative operands, each the last four bytes of its
    /// instruction. A code slot gets a relay (`jmp [rip+0]` to `hook`), a copy of `displaced`
    /// whose displacements reach what they reached from the image, and a jump back to the
    /// instruction after them; the patch writes a jump to the relay and `int3` over the rest.
    /// Neither the way to the hook nor the way through the copy touches a register. `None`
    /// (logged) when the length is out of bounds, an offset lies outside `displaced`, no slot
    /// is left, or the copy is out of reach of what a displacement addresses.
    pub fn detour_to(
        &mut self,
        name: &str,
        rva: u32,
        displaced: &[u8],
        rip_relative: &[usize],
        hook: u64,
    ) -> Option<(Patch, u64)> {
        let len = displaced.len();
        if !COVERED.contains(&len) {
            eprintln!("nativ64: image patch detour {name}: {len} bytes at image+{rva:#x}, not 5 to 19");
            return None;
        }
        if let Some(o) = rip_relative.iter().find(|&&o| o + 4 > len) {
            eprintln!("nativ64: image patch detour {name}: the displacement at {o} lies outside the {len} bytes displaced");
            return None;
        }
        let site = self.base as u64 + u64::from(rva);
        let slot = self.code_slot(RELAY_LEN + len + 5)?;
        let copy = slot + RELAY_LEN as u64;
        let mut code = relay(hook).to_vec();
        let mut moved = displaced.to_vec();
        if let Err(to) = reaim(&mut moved, site, copy, rip_relative) {
            eprintln!("nativ64: image patch detour {name}: the copy at {copy:#x} does not reach {to:#x}");
            return None;
        }
        code.extend(moved);
        code.push(0xe9);
        code.extend(self.reach(name, copy + len as u64 + 5, site + len as u64)?);
        code.resize((RELAY_LEN + len + 5).next_multiple_of(16), 0xcc);
        if !self.fill(slot, &code) {
            return None;
        }
        let mut jump = vec![0xe9];
        jump.extend(self.reach(name, site + 5, slot)?);
        jump.resize(len, 0xcc);
        Some((Patch::new(name, rva, displaced, &jump), copy))
    }

    /// The function at `rva`, whose first bytes are `entry`, jumps to `hook` (an absolute
    /// address, Windows convention) for good, through a relay in a code slot; `int3` over the
    /// rest of `entry`. Nothing runs the function as it was, so `entry` (5 to 19 bytes of whole
    /// instructions) may hold calls, branches and rip-relative operands. The patch to apply,
    /// or `None` (logged).
    pub fn replace_with(&mut self, name: &str, rva: u32, entry: &[u8], hook: u64) -> Option<Patch> {
        if !COVERED.contains(&entry.len()) {
            eprintln!("nativ64: image patch replace {name}: {} bytes at image+{rva:#x}, not 5 to 19", entry.len());
            return None;
        }
        let site = self.base as u64 + u64::from(rva);
        let relay = self.slot_code(&relay(hook))?;
        let mut jump = vec![0xe9];
        jump.extend(self.reach(name, site + 5, relay)?);
        jump.resize(entry.len(), 0xcc);
        Some(Patch::new(name, rva, entry, &jump))
    }

    /// The call at `rva` (the five bytes `old`, `call rel32`) calls `hook` (an absolute
    /// address, Windows convention) in place of the function it named, through a relay in a
    /// code slot; the arguments and the return are the call's own. The patch to apply, or
    /// `None` (logged) when `old` is not a call.
    pub fn call_to(&mut self, name: &str, rva: u32, old: &[u8; 5], hook: u64) -> Option<Patch> {
        if old[0] != 0xe8 {
            eprintln!("nativ64: image patch call {name}: the bytes for image+{rva:#x} are not a call");
            return None;
        }
        let site = self.base as u64 + u64::from(rva);
        let relay = self.slot_code(&relay(hook))?;
        let mut call = vec![0xe8];
        call.extend(self.reach(name, site + 5, relay)?);
        Some(Patch::new(name, rva, old, &call))
    }

    /// The instructions `old` at `rva` (5 to 19 bytes, whole instructions no branch enters
    /// but at their first) become a call of `stub`, copied into a code slot, and `nop`s over
    /// the rest. `stub` is position independent, ends in `ret` and does what `old` did as the
    /// code after it needs. The patch to apply, or `None` (logged).
    pub fn call_stub(&mut self, name: &str, rva: u32, old: &[u8], stub: &[u8]) -> Option<Patch> {
        if !COVERED.contains(&old.len()) {
            eprintln!("nativ64: image patch call stub {name}: {} bytes at image+{rva:#x}, not 5 to 19", old.len());
            return None;
        }
        if stub.is_empty() {
            eprintln!("nativ64: image patch call stub {name}: no stub");
            return None;
        }
        let site = self.base as u64 + u64::from(rva);
        let at = self.slot_code(stub)?;
        let mut call = vec![0xe8];
        call.extend(self.reach(name, site + 5, at)?);
        call.resize(old.len(), 0x90);
        Some(Patch::new(name, rva, old, &call))
    }

    /// [`rel32`], logged when it does not reach (a slot is always in reach of the image, so
    /// this is a check, not a case).
    fn reach(&self, name: &str, end: u64, to: u64) -> Option<[u8; 4]> {
        let r = rel32(end, to);
        if r.is_none() {
            eprintln!("nativ64: image patch {name}: {to:#x} is out of reach of {end:#x}");
        }
        r
    }

    /// The names of the patches applied so far.
    pub fn applied(&self) -> &[String] {
        &self.applied
    }

    /// For the loader, once the provider returned: code rooms become read-and-execute. What the
    /// image keeps (until it is unmapped); on error, the errno of `mprotect`.
    pub fn finish(self) -> Result<Patched, i32> {
        for (m, kind) in &self.rooms {
            if *kind == Room::Code
                && unsafe { libc::mprotect(m.at.cast(), m.len, libc::PROT_READ | libc::PROT_EXEC) } != 0
            {
                return Err(errno());
            }
        }
        Ok(Patched {
            rooms: self.rooms.into_iter().map(|(m, _)| m).collect(),
            holds: self.holds,
            every: self.every,
        })
    }
}

/// What patching left with the image: drop it with the image (its rooms are unmapped then).
#[derive(Default)]
pub struct Patched {
    /// Kept for their `Drop`.
    #[allow(dead_code)]
    rooms: Vec<Mapping>,
    holds: Vec<Hold>,
    every: Duration,
}

impl Patched {
    /// For the loader, when the image starts to run: writes the holds from a host thread of its
    /// own (it calls no title code). `base`: the image's address.
    pub fn start_holds(&self, base: u64) {
        if self.holds.is_empty() {
            return;
        }
        let holds = self.holds.clone();
        let every = self.every;
        let _ = std::thread::Builder::new()
            .name("nativ64-hold".into())
            .spawn(move || loop {
                for h in &holds {
                    let at = (base + u64::from(h.rva)) as *mut u8;
                    for (k, b) in h.value.iter().enumerate() {
                        // SAFETY: inside the image's writable data (checked by `hold`); the
                        // title reads the bytes as it did.
                        unsafe { std::ptr::write_volatile(at.add(k), *b) };
                    }
                }
                std::thread::sleep(every);
            });
    }
}

/// The protection the loader gave the page holding image offset `at`.
fn page_prot(prots: &[Prot], at: usize) -> i32 {
    prots
        .iter()
        .rev()
        .find(|p| at >= p.start && at < p.start + p.len)
        .map_or(libc::PROT_READ, |p| p.prot)
}

/// The displacement from the end of an instruction at `end` to `to`, if it reaches.
pub fn rel32(end: u64, to: u64) -> Option<[u8; 4]> {
    i32::try_from(to as i64 - end as i64).ok().map(i32::to_le_bytes)
}

/// `jmp [rip+0]` and `to`: a jump anywhere that touches no register.
fn relay(to: u64) -> [u8; RELAY_LEN] {
    let mut r = [0xff, 0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    r[6..].copy_from_slice(&to.to_le_bytes());
    r
}

/// Makes the rip-relative displacements at the offsets `rip_relative` of `code`, a copy of
/// the bytes at `from` that will run at `to`, reach what they reached from `from`. The
/// offsets lie inside `code` (the callers check). `Err` with what one of them addresses when
/// the copy is out of its 32-bit reach.
fn reaim(code: &mut [u8], from: u64, to: u64, rip_relative: &[usize]) -> Result<(), u64> {
    for &o in rip_relative {
        let disp = i32::from_le_bytes([code[o], code[o + 1], code[o + 2], code[o + 3]]);
        let aimed = (from + o as u64 + 4).wrapping_add_signed(i64::from(disp));
        code[o..o + 4].copy_from_slice(&rel32(to + o as u64 + 4, aimed).ok_or(aimed)?);
    }
    Ok(())
}

/// The general registers as a hook's thunk saved them, lowest address first; `ret` is the
/// return address on the stack (a [`Before`] routine may replace it, see
/// [`Patcher::after_stub`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Regs {
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub rax: u64,
    pub flags: u64,
    pub ret: u64,
}

/// Called before the hooked code, with the saved registers. Windows convention (see
/// [Hooks](self#hooks)).
pub type Before = unsafe extern "win64" fn(*mut Regs);
/// Called when a function whose return a [`Before`] routine took returns: its `rax`, and the
/// slot to write the real return address into. Windows convention.
pub type After = unsafe extern "win64" fn(u64, *mut u64);

/// Whether `code` (5 bytes at address `site`) is `call target`.
pub fn is_call_to(code: &[u8], site: u64, target: u64) -> bool {
    code.len() >= 5
        && code[0] == 0xe8
        && (site as i64 + 5 + i64::from(i32::from_le_bytes([code[1], code[2], code[3], code[4]]))) as u64 == target
}

/// The thunk: saves, calls `before`, restores, runs `replaced`, jumps to `resume`. Position
/// independent.
fn before_thunk(before: u64, replaced: &[u8], resume: u64) -> Vec<u8> {
    // pushfq; push rax, rcx, rdx, r8, r9, r10, r11
    let mut c = vec![0x9c, 0x50, 0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53];
    c.extend([0x48, 0x81, 0xec, 0x88, 0, 0, 0]); // sub rsp, 0x88
    for x in 0..6u8 {
        c.extend([0xf3, 0x0f, 0x7f, 0x44 | x << 3, 0x24, 0x20 + 0x10 * x]); // movdqu [rsp+..], xmmN
    }
    c.extend([0x48, 0x8d, 0x8c, 0x24, 0x88, 0, 0, 0]); // lea rcx, [rsp+0x88]: the saved registers
    c.extend([0x48, 0xb8]);
    c.extend(before.to_le_bytes()); // mov rax, before
    c.extend([0xff, 0xd0]); // call rax
    for x in 0..6u8 {
        c.extend([0xf3, 0x0f, 0x6f, 0x44 | x << 3, 0x24, 0x20 + 0x10 * x]); // movdqu xmmN, [rsp+..]
    }
    c.extend([0x48, 0x81, 0xc4, 0x88, 0, 0, 0]); // add rsp, 0x88
    c.extend([0x41, 0x5b, 0x41, 0x5a, 0x41, 0x59, 0x41, 0x58, 0x5a, 0x59, 0x58, 0x9d]);
    c.extend(replaced);
    c.extend([0xff, 0x25, 0, 0, 0, 0]); // jmp [rip]
    c.extend(resume.to_le_bytes());
    c
}

/// The stub a function returns to when a [`Before`] routine took its return.
fn after_code(after: u64) -> Vec<u8> {
    let mut c = vec![0x48, 0x83, 0xec, 0x08, 0x50, 0x48, 0x83, 0xec, 0x30]; // sub rsp,8; push rax; sub rsp,0x30
    c.extend([0xf3, 0x0f, 0x7f, 0x44, 0x24, 0x20]); // movdqu [rsp+0x20], xmm0
    c.extend([0x48, 0x89, 0xc1, 0x48, 0x8d, 0x54, 0x24, 0x38]); // mov rcx, rax; lea rdx, [rsp+0x38]
    c.extend([0x48, 0xb8]);
    c.extend(after.to_le_bytes());
    c.extend([0xff, 0xd0]); // call rax
    c.extend([0xf3, 0x0f, 0x6f, 0x44, 0x24, 0x20]); // movdqu xmm0, [rsp+0x20]
    c.extend([0x48, 0x83, 0xc4, 0x30, 0x58, 0xc3]); // add rsp,0x30; pop rax; ret
    c
}

#[cfg(test)]
mod tests {
    //! The hooks on a synthetic image: anonymous memory holding a few functions of machine
    //! code, read and execute as a loaded image's text is, patched through a [`Patcher`] as
    //! the loader's provider would.
    use super::*;
    use std::sync::Mutex;

    const IMAGE: usize = 0x10000;

    /// An image of `IMAGE` bytes, `code` at each offset given, read and execute.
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

        fn at(&self, rva: usize) -> u64 {
            self.base as u64 + rva as u64
        }

        fn bytes(&self, rva: usize, len: usize) -> Vec<u8> {
            unsafe { std::slice::from_raw_parts(self.base.add(rva), len) }.to_vec()
        }

        /// Runs `provider` as the loader would; what patching left (keep it while calling).
        fn patch(&self, provider: impl FnOnce(&mut Patcher)) -> Patched {
            let mut p = Patcher::new(self.base, IMAGE, &self.prots);
            provider(&mut p);
            p.finish().unwrap()
        }
    }

    impl Drop for Synthetic {
        fn drop(&mut self) {
            unsafe { libc::munmap(self.base.cast(), IMAGE) };
        }
    }

    fn set(p: Patch) -> PatchSet {
        PatchSet { name: "hook test".into(), patches: vec![p] }
    }

    // a*1000 + b*100 + c*10 + d (Windows arguments rcx, rdx, r8, r9):
    // imul rax, rcx, 1000; imul rdx, rdx, 100; add rax, rdx; imul r8, r8, 10; add rax, r8;
    // add rax, r9; ret
    const DIGITS: [u8; 26] = [
        0x48, 0x69, 0xc1, 0xe8, 0x03, 0, 0, 0x48, 0x6b, 0xd2, 0x64, 0x48, 0x01, 0xd0, 0x4d, 0x6b, 0xc0, 0x0a, 0x4c, 0x01,
        0xc0, 0x4c, 0x01, 0xc8, 0xc3, 0xcc,
    ];
    const DIGITS_AT: usize = 0x2000;

    /// sub rsp, 0x28; call DIGITS; add rsp, 0x28; ret (the call at +4)
    fn caller(at: usize) -> Vec<u8> {
        let mut c = vec![0x48, 0x83, 0xec, 0x28, 0xe8];
        c.extend(((DIGITS_AT as i64 - (at as i64 + 9)) as i32).to_le_bytes());
        c.extend([0x48, 0x83, 0xc4, 0x28, 0xc3]);
        c
    }
    const CALLER_AT: usize = 0x1000;

    /// The kept registers around a call of the function at `callee` (an image offset), from
    /// code of the title's: rsi, rdi, rbx and xmm6 set to marks before, and `rax` is 0 when
    /// all four are the marks after. (Windows arguments pass through to the callee.)
    fn keeper(at: usize, callee: usize) -> Vec<u8> {
        // push rsi; push rdi; push rbx; sub rsp, 0x40; movdqu [rsp+0x20], xmm6
        let mut c = vec![0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x40, 0xf3, 0x0f, 0x7f, 0x74, 0x24, 0x20];
        // mov esi, 0x51; mov edi, 0xd1; mov ebx, 0xb1; mov eax, 0x61; vmovd xmm6, eax
        c.extend([0xbe, 0x51, 0, 0, 0, 0xbf, 0xd1, 0, 0, 0, 0xbb, 0xb1, 0, 0, 0, 0xb8, 0x61, 0, 0, 0, 0xc5, 0xf9, 0x6e, 0xf0]);
        c.push(0xe8);
        let end = at + c.len() + 4;
        c.extend(((callee as i64 - end as i64) as i32).to_le_bytes());
        // xor esi, 0x51; xor edi, 0xd1; xor ebx, 0xb1; vmovd eax, xmm6; xor eax, 0x61;
        // or eax, esi; or eax, edi; or eax, ebx
        c.extend([0x83, 0xf6, 0x51, 0x81, 0xf7, 0xd1, 0, 0, 0, 0x81, 0xf3, 0xb1, 0, 0, 0, 0xc5, 0xf9, 0x7e, 0xf0, 0x83, 0xf0, 0x61]);
        c.extend([0x09, 0xf0, 0x09, 0xf8, 0x09, 0xd8]);
        // movdqu xmm6, [rsp+0x20]; add rsp, 0x40; pop rbx; pop rdi; pop rsi; ret
        c.extend([0xf3, 0x0f, 0x6f, 0x74, 0x24, 0x20, 0x48, 0x83, 0xc4, 0x40, 0x5b, 0x5f, 0x5e, 0xc3]);
        c
    }
    const KEEPER_AT: usize = 0x3000;

    static SEEN: Mutex<Vec<Regs>> = Mutex::new(Vec::new());

    /// Records the registers, and does enough work with them to use registers of its own.
    unsafe extern "win64" fn record(regs: *mut Regs) {
        let r = unsafe { *regs };
        let mut seen = SEEN.lock().unwrap();
        seen.push(r);
        let text = format!("{:?}", seen.iter().map(|r| r.rcx.wrapping_mul(r.rdx)).sum::<u64>());
        std::hint::black_box(text);
    }

    #[test]
    fn a_call_is_recognised_by_its_bytes() {
        let site = 0x1_4000_1000u64;
        let target = 0x1_4000_1040u64;
        let mut code = vec![0xe8];
        code.extend(((target - site - 5) as i32).to_le_bytes());
        assert!(is_call_to(&code, site, target));
        assert!(!is_call_to(&code, site, target + 1));
        code[0] = 0xe9;
        assert!(!is_call_to(&code, site, target));
        assert!(!is_call_to(&code[..4], site, target));
    }

    #[test]
    fn a_redirected_call_runs_the_routine_then_the_target_with_the_same_registers() {
        let site = CALLER_AT + 4;
        let caller = caller(CALLER_AT);
        let image = Synthetic::new(&[(CALLER_AT, &caller), (DIGITS_AT, &DIGITS), (KEEPER_AT, &keeper(KEEPER_AT, CALLER_AT))]);
        let stock = image.bytes(site, 5);
        assert!(is_call_to(&stock, image.at(site), image.at(DIGITS_AT)));
        let patched = image.patch(|p| {
            // the wrong target: the expected call is not there, refused, nothing changed
            let wrong = p.redirect_call("wrong", site as u32, DIGITS_AT as u32 + 1, record).unwrap();
            assert_eq!(p.apply(&set(wrong)), Err(Refused::Differs));
            let hook = p.redirect_call("digits", site as u32, DIGITS_AT as u32, record).unwrap();
            assert_eq!(hook.expect, stock);
            p.apply(&set(hook)).unwrap();
        });
        let now = image.bytes(site, 5);
        assert_eq!(now[0], 0xe8);
        assert!(!is_call_to(&now, image.at(site), image.at(DIGITS_AT)));
        let f: extern "win64" fn(u64, u64, u64, u64) -> u64 = unsafe { std::mem::transmute(image.at(CALLER_AT)) };
        let keep: extern "win64" fn(u64, u64, u64, u64) -> u64 = unsafe { std::mem::transmute(image.at(KEEPER_AT)) };
        SEEN.lock().unwrap().clear();
        assert_eq!(f(1, 2, 3, 4), 1234);
        assert_eq!(f(5, 6, 7, 8), 5678);
        // rsi, rdi, rbx and xmm6 of the title's code are its own after the routine ran
        assert_eq!(keep(9, 9, 9, 9), 0);
        let seen = SEEN.lock().unwrap().clone();
        assert_eq!(seen.len(), 3);
        assert_eq!((seen[0].rcx, seen[0].rdx, seen[0].r8, seen[0].r9), (1, 2, 3, 4));
        assert_eq!(seen[0].ret, image.at(site + 5));
        assert_eq!((seen[1].rcx, seen[1].r9), (5, 8));
        drop(patched);
    }

    static ENTRY_SEEN: Mutex<Vec<Regs>> = Mutex::new(Vec::new());
    static RETURNED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
    static STUB: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    thread_local! {
        static RETURNS: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    unsafe extern "win64" fn take_return(regs: *mut Regs) {
        let r = unsafe { &mut *regs };
        ENTRY_SEEN.lock().unwrap().push(*r);
        RETURNS.with(|s| s.borrow_mut().push(r.ret));
        r.ret = STUB.load(std::sync::atomic::Ordering::Relaxed);
    }

    unsafe extern "win64" fn returned(rax: u64, slot: *mut u64) {
        let ret = RETURNS.with(|s| s.borrow_mut().pop()).expect("a taken return");
        RETURNED.lock().unwrap().push((rax, ret));
        unsafe { *slot = ret };
    }

    // push rsi; push rdi; push rbx; sub rsp,0x20 | lea rax,[rcx+rdx] |
    // add rsp,0x20; pop rbx; pop rdi; pop rsi; ret
    const PROLOGUE: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20];
    const SUM_AT: usize = 0x4000;

    fn sum() -> Vec<u8> {
        let mut code = PROLOGUE.to_vec();
        code.extend([0x48, 0x8d, 0x04, 0x11, 0x48, 0x83, 0xc4, 0x20, 0x5b, 0x5f, 0x5e, 0xc3]);
        code
    }

    #[test]
    fn an_entry_hook_sees_the_arguments_and_the_return() {
        let image = Synthetic::new(&[(SUM_AT, &sum()), (KEEPER_AT, &keeper(KEEPER_AT, SUM_AT))]);
        let patched = image.patch(|p| {
            STUB.store(p.after_stub("returned", returned).unwrap(), std::sync::atomic::Ordering::Relaxed);
            // other prologue bytes: refused, the bytes are as they were
            let wrong = p.hook_entry("wrong", SUM_AT as u32, &[0x55, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20], take_return).unwrap();
            assert_eq!(p.apply(&set(wrong)), Err(Refused::Differs));
            assert_eq!(p.bytes(SUM_AT as u32, 7).unwrap(), PROLOGUE);
            // too short for a jump
            assert!(p.hook_entry("short", SUM_AT as u32, &PROLOGUE[..4], take_return).is_none());
            let hook = p.hook_entry("sum", SUM_AT as u32, &PROLOGUE, take_return).unwrap();
            p.apply(&set(hook)).unwrap();
        });
        assert_eq!(image.bytes(SUM_AT, 7)[5..], [0x90, 0x90]);
        let f: extern "win64" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(image.at(SUM_AT)) };
        let keep: extern "win64" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(image.at(KEEPER_AT)) };
        ENTRY_SEEN.lock().unwrap().clear();
        RETURNED.lock().unwrap().clear();
        assert_eq!(f(40, 2), 42);
        assert_eq!(f(7, 8), 15);
        assert_eq!(keep(1, 2), 0);
        let seen = ENTRY_SEEN.lock().unwrap().clone();
        assert_eq!((seen[0].rcx, seen[0].rdx), (40, 2));
        let back = RETURNED.lock().unwrap().clone();
        // the keeper's call of the function returned 1 + 2 through the stub too
        assert_eq!(back.iter().map(|b| b.0).collect::<Vec<_>>(), [42, 15, 3]);
        assert_eq!(back[0].1, seen[0].ret);
        drop(patched);
    }

    #[test]
    fn a_detour_runs_its_code_then_the_replaced_instructions() {
        let image = Synthetic::new(&[(SUM_AT, &sum())]);
        let patched = image.patch(|p| {
            // add rcx, 100; jmp original
            let code = |at: u64, original: u64| {
                let mut c = vec![0x48, 0x83, 0xc1, 0x64, 0xe9];
                c.extend(rel32(at + 9, original).unwrap());
                c
            };
            assert!(p.detour("short", SUM_AT as u32, &PROLOGUE[..3], 64, code).is_none());
            assert!(p.detour("long", SUM_AT as u32, &PROLOGUE, 4, code).is_none());
            let other = p.detour("other", SUM_AT as u32, &[0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28], 64, code).unwrap();
            assert_eq!(p.apply(&set(other)), Err(Refused::Differs));
            assert_eq!(p.bytes(SUM_AT as u32, 7).unwrap(), PROLOGUE);
            let detour = p.detour("plus 100", SUM_AT as u32, &PROLOGUE, 64, code).unwrap();
            assert_eq!((detour.expect.as_slice(), detour.write.len()), (&PROLOGUE[..], 7));
            p.apply(&set(detour)).unwrap();
        });
        let f: extern "win64" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(image.at(SUM_AT)) };
        assert_eq!(f(1, 2), 103);
        assert_eq!(f(40, 2), 142);
        drop(patched);
    }

    // mov rax, rcx; sub rax, [rip + to WORD_AT] | ret: rcx less the image's word
    const LESS_AT: usize = 0x5000;
    const WORD_AT: usize = 0x6000;

    fn less() -> Vec<u8> {
        let mut code = vec![0x48, 0x89, 0xc8, 0x48, 0x2b, 0x05];
        code.extend(((WORD_AT as i64 - (LESS_AT as i64 + 10)) as i32).to_le_bytes());
        code.push(0xc3);
        code
    }

    #[test]
    fn a_relocated_detour_reads_what_the_image_read() {
        let image = Synthetic::new(&[(LESS_AT, &less()), (WORD_AT, &7u64.to_le_bytes())]);
        let entry = less()[..10].to_vec();
        let patched = image.patch(|p| {
            // add rcx, 100; jmp original
            let code = |at: u64, original: u64| {
                let mut c = vec![0x48, 0x83, 0xc1, 0x64, 0xe9];
                c.extend(rel32(at + 9, original).unwrap());
                c
            };
            assert!(p.detour_relocated("outside", LESS_AT as u32, &entry, &[7], 64, code).is_none());
            let detour = p.detour_relocated("less", LESS_AT as u32, &entry, &[6], 64, code).unwrap();
            assert_eq!((detour.expect.as_slice(), detour.write.len()), (&entry[..], 10));
            p.apply(&set(detour)).unwrap();
        });
        let f: extern "win64" fn(u64) -> u64 = unsafe { std::mem::transmute(image.at(LESS_AT)) };
        assert_eq!(f(1), 94);
        assert_eq!(f(907), 1000);
        drop(patched);
    }

    // mov rax, [rip + to WORD_AT] | add rax, rcx; ret: the image's word plus rcx
    const LOAD_AT: usize = 0x7000;

    fn load() -> Vec<u8> {
        let mut code = vec![0x48, 0x8b, 0x05];
        code.extend(((WORD_AT as i64 - (LOAD_AT as i64 + 7)) as i32).to_le_bytes());
        code.extend([0x48, 0x01, 0xc8, 0xc3]);
        code
    }

    type Unary = extern "win64" fn(u64) -> u64;

    static LOAD_ORIGINAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    /// Twice what the function as it was gives.
    extern "win64" fn twice_load(x: u64) -> u64 {
        let original: Unary = unsafe { std::mem::transmute(LOAD_ORIGINAL.load(std::sync::atomic::Ordering::Acquire)) };
        original(x) * 2
    }

    #[test]
    fn a_detour_to_a_function_calls_the_original_which_reads_the_image_global() {
        let image = Synthetic::new(&[(LOAD_AT, &load()), (WORD_AT, &7u64.to_le_bytes())]);
        let entry = load()[..7].to_vec();
        let hook = twice_load as Unary as usize as u64;
        let patched = image.patch(|p| {
            assert!(p.detour_to("short", LOAD_AT as u32, &entry[..4], &[], hook).is_none());
            assert!(p.detour_to("long", LOAD_AT as u32, &[0x90; 20], &[], hook).is_none());
            // four bytes from offset 4 pass the end of seven
            assert!(p.detour_to("outside", LOAD_AT as u32, &entry, &[4], hook).is_none());
            let mut other = entry.clone();
            other[2] = 0x0d;
            let (other, _) = p.detour_to("other", LOAD_AT as u32, &other, &[3], hook).unwrap();
            assert_eq!(p.apply(&set(other)), Err(Refused::Differs));
            assert_eq!(p.bytes(LOAD_AT as u32, 7).unwrap(), entry);
            let (detour, original) = p.detour_to("load", LOAD_AT as u32, &entry, &[3], hook).unwrap();
            assert_eq!(detour.expect, entry);
            assert_eq!((detour.write[0], &detour.write[5..]), (0xe9, &[0xcc, 0xcc][..]));
            LOAD_ORIGINAL.store(original, std::sync::atomic::Ordering::Release);
            p.apply(&set(detour)).unwrap();
        });
        let f: Unary = unsafe { std::mem::transmute(image.at(LOAD_AT)) };
        let original: Unary = unsafe { std::mem::transmute(LOAD_ORIGINAL.load(std::sync::atomic::Ordering::Acquire)) };
        // the copy of the mov reads the word of the image, 7
        assert_eq!(original(1), 8);
        assert_eq!(original(100), 107);
        assert_eq!(f(1), 16);
        assert_eq!(f(3), 20);
        drop(patched);
    }

    /// The four Windows arguments added up.
    extern "win64" fn add_four(a: u64, b: u64, c: u64, d: u64) -> u64 {
        a + b + c + d
    }

    type Four = extern "win64" fn(u64, u64, u64, u64) -> u64;

    #[test]
    fn a_replaced_function_whose_entry_is_a_call_runs_the_hook() {
        let caller = caller(CALLER_AT);
        let image = Synthetic::new(&[(CALLER_AT, &caller), (DIGITS_AT, &DIGITS)]);
        let f: Four = unsafe { std::mem::transmute(image.at(CALLER_AT)) };
        assert_eq!(f(1, 2, 3, 4), 1234);
        let hook = add_four as Four as usize as u64;
        let patched = image.patch(|p| {
            assert!(p.replace_with("short", CALLER_AT as u32, &caller[..4], hook).is_none());
            let mut other = caller[..9].to_vec();
            other[3] = 0x30;
            let other = p.replace_with("other", CALLER_AT as u32, &other, hook).unwrap();
            assert_eq!(p.apply(&set(other)), Err(Refused::Differs));
            // sub rsp, 0x28 and the call of DIGITS
            let replace = p.replace_with("caller", CALLER_AT as u32, &caller[..9], hook).unwrap();
            assert_eq!((replace.write[0], &replace.write[5..]), (0xe9, &[0xcc; 4][..]));
            p.apply(&set(replace)).unwrap();
        });
        assert_eq!(f(1, 2, 3, 4), 10);
        assert_eq!(f(10, 20, 30, 40), 100);
        drop(patched);
    }

    /// rcx less rdx, for DIGITS's place at one call.
    extern "win64" fn difference(a: u64, b: u64, _: u64, _: u64) -> u64 {
        a - b
    }

    // mov rax, rcx; add rax, rdx | ret: rcx plus rdx
    const PLUS_AT: usize = 0x8000;
    const PLUS: [u8; 7] = [0x48, 0x89, 0xc8, 0x48, 0x01, 0xd0, 0xc3];

    #[test]
    fn a_call_aimed_at_a_hook_and_a_call_stub_run_in_place_of_the_code() {
        let caller = caller(CALLER_AT);
        let image = Synthetic::new(&[(CALLER_AT, &caller), (DIGITS_AT, &DIGITS), (PLUS_AT, &PLUS)]);
        let site = CALLER_AT + 4;
        let old: [u8; 5] = caller[4..9].try_into().unwrap();
        let hook = difference as Four as usize as u64;
        // lea rax, [rcx + rdx*2]; ret
        let stub = [0x48, 0x8d, 0x04, 0x51, 0xc3];
        let patched = image.patch(|p| {
            let mut not_call = old;
            not_call[0] = 0xe9;
            assert!(p.call_to("jump", site as u32, &not_call, hook).is_none());
            let mut elsewhere = old;
            elsewhere[1] ^= 1;
            let elsewhere = p.call_to("elsewhere", site as u32, &elsewhere, hook).unwrap();
            assert_eq!(p.apply(&set(elsewhere)), Err(Refused::Differs));
            let call = p.call_to("difference", site as u32, &old, hook).unwrap();
            assert_eq!((call.expect.as_slice(), call.write[0]), (&old[..], 0xe8));
            p.apply(&set(call)).unwrap();

            assert!(p.call_stub("short", PLUS_AT as u32, &PLUS[..3], &stub).is_none());
            assert!(p.call_stub("empty", PLUS_AT as u32, &PLUS[..6], &[]).is_none());
            let call = p.call_stub("plus twice", PLUS_AT as u32, &PLUS[..6], &stub).unwrap();
            assert_eq!((call.write[0], call.write[5]), (0xe8, 0x90));
            p.apply(&set(call)).unwrap();
        });
        let f: Four = unsafe { std::mem::transmute(image.at(CALLER_AT)) };
        assert_eq!(f(50, 8, 0, 0), 42);
        let plus: extern "win64" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(image.at(PLUS_AT)) };
        assert_eq!(plus(3, 4), 11);
        drop(patched);
    }

    static SHARED_ORIGINAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    /// Ten more than the function as it was gives.
    extern "win64" fn ten_more(x: u64) -> u64 {
        let original: Unary = unsafe { std::mem::transmute(SHARED_ORIGINAL.load(std::sync::atomic::Ordering::Acquire)) };
        original(x) + 10
    }

    #[test]
    fn two_hundred_detours_share_one_room() {
        let image = Synthetic::new(&[(LOAD_AT, &load()), (WORD_AT, &7u64.to_le_bytes())]);
        let entry = load()[..7].to_vec();
        let hook = ten_more as Unary as usize as u64;
        let patched = image.patch(|p| {
            let mut copies = Vec::new();
            let mut last = None;
            for k in 0..200 {
                let (patch, copy) = p.detour_to(&format!("load {k}"), LOAD_AT as u32, &entry, &[3], hook).unwrap();
                copies.push(copy);
                last = Some((patch, copy));
            }
            assert!(p.replace_with("replace", LOAD_AT as u32, &entry, hook).is_some());
            assert_eq!(p.rooms.len(), 1);
            // relay 14, copy 7, jump back 5: 32 bytes a slot
            assert!(copies.windows(2).all(|w| w[1] - w[0] == 32));
            assert!(copies.iter().all(|c| (c - RELAY_LEN as u64).is_multiple_of(16)));
            // a slot larger than a room gets a room of its own
            assert!(p.code_slot(SLOT_ROOM + 1).is_some());
            assert_eq!(p.rooms.len(), 2);
            let (patch, copy) = last.unwrap();
            SHARED_ORIGINAL.store(copy, std::sync::atomic::Ordering::Release);
            p.apply(&set(patch)).unwrap();
        });
        // the last slot of the room works as the first did
        let f: Unary = unsafe { std::mem::transmute(image.at(LOAD_AT)) };
        assert_eq!(f(1), 18);
        drop(patched);
    }

    #[test]
    fn a_displacement_the_copy_cannot_reach_is_refused() {
        let image = Synthetic::new(&[(LOAD_AT, &load())]);
        // mov rax, [rip - 2 GiB]: the slot lies after the image, further from it
        let far = [0x48, 0x8b, 0x05, 0, 0, 0, 0x80];
        let patched = image.patch(|p| {
            assert!(p.detour_to("far", LOAD_AT as u32, &far, &[3], 0x1000).is_none());
            assert!(p.detour_relocated("far", LOAD_AT as u32, &far, &[3], 16, |_, _| vec![0xc3]).is_none());
            // the same bytes, no displacement named: placed
            assert!(p.detour_to("near", LOAD_AT as u32, &far, &[], 0x1000).is_some());
        });
        drop(patched);
    }
}
