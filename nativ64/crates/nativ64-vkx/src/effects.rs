//! Optional post-processing overrides for the reviewed image. The effect sites and
//! gradient layout follow PengVIn 0.2.1 (16fff0ce), checked against the local build.
//! No shader overrides or changes to the executable on disk.
use nativ64::image_patch::{Patch, PatchSet, Patcher};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Disabled {
    pub vignette: bool,
    pub depth_of_field: bool,
    pub heat_haze: bool,
}

const BUILD_CALL: u32 = 0x0162_dda4;
const BUILD_TARGET: u32 = BUILD_CALL + 5 + 7;
const DOF_STORE: u32 = 0x0574_5131;
const HAZE_TEST: u32 = 0x00aa_1290;
const VALUES: u32 = 0x0ab4_8d40;
const REQUESTS: [u32; 2] = [0x0765_9a80, 0x0765_9b90];
static BASE: AtomicUsize = AtomicUsize::new(0);

// The builder reads one vignette strength, two sets of nine colours and six
// factors, and four requests per view (two enable words and a strength).
fn fields(mut visit: impl FnMut(u32, u32)) {
    visit(VALUES + 4 * 0x2e5, 0);
    for first in [0x2af, 0x2c5] {
        for i in (0..9).chain(12..18) {
            visit(VALUES + 4 * (first + i), 1f32.to_bits());
        }
    }
    for table in REQUESTS {
        for i in 0..4 {
            let entry = table + 0x10 + i * 0x40;
            for offset in [0x18, 0x1c, 0x30] { visit(entry + offset, 0); }
        }
    }
}

#[derive(Default)]
struct Neutral {
    users: usize,
    saved: Vec<(usize, u32, u32)>,
}

impl Neutral {
    // SAFETY: every word has been checked for alignment, bounds and write access.
    // Hold the neutral values until the last overlapping builder returns. Never
    // hold the mutex while calling the title, or overwrite a newer weather update.
    unsafe fn enter(&mut self, base: usize) {
        if self.users == 0 {
            fields(|rva, neutral| {
                let addr = base + rva as usize;
                let old = unsafe { AtomicU32::from_ptr(addr as *mut u32) }.swap(neutral, Ordering::Relaxed);
                self.saved.push((addr, neutral, old));
            });
        }
        self.users += 1;
    }

    unsafe fn leave(&mut self) {
        self.users -= 1;
        if self.users == 0 {
            for (addr, neutral, old) in self.saved.drain(..) {
                // SAFETY: enter saved only checked addresses in the still-live image.
                let word = unsafe { AtomicU32::from_ptr(addr as *mut u32) };
                let _ = word.compare_exchange(neutral, old, Ordering::Relaxed, Ordering::Relaxed);
            }
        }
    }
}

extern "win64" fn build_neutral_gradient() {
    static STATE: Mutex<Neutral> = Mutex::new(Neutral { users: 0, saved: Vec::new() });
    let base = BASE.load(Ordering::Acquire);
    // SAFETY: only the verified call below reaches this function, after BASE was
    // published. The original builder takes no arguments and returns no value.
    unsafe {
        STATE.lock().unwrap_or_else(|e| e.into_inner()).enter(base);
        let build: extern "win64" fn() = std::mem::transmute(base + BUILD_TARGET as usize);
        build();
        STATE.lock().unwrap_or_else(|e| e.into_inner()).leave();
    }
}

impl Disabled {
    pub fn install(self, p: &mut Patcher, reviewed: &[u8; 32]) -> Result<(), String> {
        if self == Self::default() { return Ok(()); }
        if !p.source().is_some_and(|s| nativ64::sha256::sha256(s) == *reviewed)
            || crate::watchdog::build_of(p) != Some(crate::watchdog::BUILD)
        {
            return Err("unrecognized executable or mapped build".into());
        }
        let mut set = PatchSet { name: "vkx effects".into(), patches: Vec::new() };
        if self.depth_of_field {
            // Skip the mode store, not the surrounding state update.
            set.patches.push(Patch::new("depth of field", DOF_STORE,
                &[0x89, 0x86, 0xb8, 1, 0, 0], &[0x66, 0x0f, 0x1f, 0x44, 0, 0]));
        }
        if self.heat_haze {
            // Both the pass selector and shader constant builder ask this boolean
            // predicate. Return false so both choose the game's own fallback.
            set.patches.push(Patch::new("heat haze", HAZE_TEST,
                &[0x56, 0x48, 0x83, 0xec, 0x20], &[0x31, 0xc0, 0xc3, 0x90, 0x90]));
        }
        if self.vignette {
            let mut valid = true;
            fields(|rva, _| {
                valid &= rva % 4 == 0 && rva as usize + 4 <= p.size()
                    && p.protection(rva) & (libc::PROT_READ | libc::PROT_WRITE) == libc::PROT_READ | libc::PROT_WRITE;
            });
            if !valid || p.bytes(BUILD_TARGET, 4) != Some(&[0x41, 0x57, 0x41, 0x56]) {
                return Err("gradient builder or data layout does not match".into());
            }
            let hook = build_neutral_gradient as *const () as u64;
            set.patches.push(p.call_to("vignette", BUILD_CALL, &[0xe8, 7, 0, 0, 0], hook)
                .ok_or("cannot place gradient call")?);
        }
        p.apply(&set).map_err(|why| why.to_string())?;
        if self.vignette { BASE.store(p.base() as usize, Ordering::Release); }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gradient_and_requests_are_scoped_to_the_builder() {
        let mut data = vec![0xdead_beefu32; ((VALUES - REQUESTS[0]) / 4 + 0x300) as usize];
        let base = data.as_mut_ptr() as usize - REQUESTS[0] as usize;
        let mut state = Neutral::default();
        let at = |rva: u32| ((rva - REQUESTS[0]) / 4) as usize;
        // SAFETY: this test substitutes aligned, initialized backing for every field.
        unsafe {
            state.enter(base);
            state.enter(base);
            state.leave();
            assert_eq!(state.saved.len(), 55);
            assert_eq!(data[at(VALUES + 4 * 0x2e5)], 0);
            assert_eq!(data[at(VALUES + 4 * 0x2d6)], 1f32.to_bits());
            assert_eq!(data[at(VALUES + 4 * 0x2d7)], 0xdead_beef);
            assert_eq!(data[at(REQUESTS[1] + 0x100)], 0);
            state.leave();
        }
        assert!(data.iter().all(|&x| x == 0xdead_beef));
    }
}
