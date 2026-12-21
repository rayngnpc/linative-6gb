//! larp #709 (f326fc1f), from Victory-xmem #466 (vMohammad24, GPL-3.0-or-later).
//! The two reserved list heads are capacity-2 and capacity-1. Don't mint a node
//! from a sentinel, and don't let workers replace a live slot behind each other.

use crate::loader;
use crate::tables::hooks::{Function, Load};
use std::sync::Once;
use std::sync::atomic::{AtomicUsize, Ordering};

// The entry is seven whole instructions, none RIP-relative. The compare is
// `cmp word [head_a], cx`: jbe takes the reject path for every cx >= head_a.
pub const SLOT_ENSURE: Function = Function {
    rva: 0xBC_0380,
    entry: &[
        0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x41, 0x8B, 0x68, 0x04, 0x4C, 0x89, 0xC7,
    ],
    rip_relative: &[],
};
pub const FREE_NODE: Load = Load {
    rva: 0xAD_52DB,
    old: &[0x66, 0x39, 0x0D, 0x4E, 0x9D, 0x5B, 0x08, 0x74, 0x0A],
    new: &[0x66, 0x39, 0x0D, 0x4E, 0x9D, 0x5B, 0x08, 0x76, 0x0A],
};
const OBJECT: usize = 0x76B_8E70;
const LOCK: usize = 0x4B40;
const UNLOCK: usize = 0x4D9_DAB0;
const SHA256: [u8; 32] = [
    0xe9, 0x50, 0x20, 0xb2, 0xfa, 0x4a, 0x72, 0x1d, 0xb3, 0xdf, 0x59, 0xfd, 0xec, 0xf7, 0x56, 0x21,
    0x73, 0x0a, 0xc5, 0x59, 0xd8, 0x83, 0x52, 0x52, 0xf6, 0xc3, 0xb6, 0x58, 0xd5, 0xa0, 0x89, 0x93,
];

/// Hash the file buffer passed to Image::load, not relocated memory or a reopened path.
pub(crate) fn matches_source(source: &[u8]) -> bool {
    nativ64::sha256::sha256(source) == SHA256
}

static BASE: AtomicUsize = AtomicUsize::new(0);
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
type Ensure = unsafe extern "win64" fn(usize, u32, usize) -> usize;
type Lock = unsafe extern "win64" fn(usize);

unsafe extern "win64" fn slot_ensure_locked(this: usize, size: u32, slot: usize) -> usize {
    // The loader release-publishes the trampoline after BASE, before the entry jump.
    let original = ORIGINAL.load(Ordering::Acquire);
    let base = BASE.load(Ordering::Relaxed);
    unsafe {
        let lock: Lock = std::mem::transmute(base + LOCK);
        let unlock: Lock = std::mem::transmute(base + UNLOCK);
        let ensure: Ensure = std::mem::transmute(original);
        lock(base + OBJECT);
        // Sample upstream's one-shot diagnostic under the same lock as the writers.
        static GEOMETRY: Once = Once::new();
        GEOMETRY.call_once(|| {
            let capacity = ((base + 0x908_F01C) as *const u32).read();
            let watermark = ((base + 0x908_F02E) as *const u16).read();
            let head_a = ((base + 0x908_F030) as *const u16).read();
            let head_b = ((base + 0x908_F032) as *const u16).read();
            title_log!("range allocator geometry: capacity {capacity} watermark {watermark} heads {head_a}/{head_b}");
        });
        // Includes both size reads, all four self-locking helpers, and the consuming tail call.
        let result = ensure(this, size, slot);
        unlock(base + OBJECT);
        result
    }
}

/// # Safety
/// `base` is the verified retail image (or a test fixture with the same ABI and
/// layout), in `with_patcher` before guest execution. Like upstream, a mismatch
/// refuses that site independently; both writes compare their full byte spans.
pub unsafe fn place(base: usize) {
    BASE.store(base, Ordering::Relaxed);
    unsafe {
        if let Err(e) = loader::detour(
            base + SLOT_ENSURE.rva,
            SLOT_ENSURE.entry,
            SLOT_ENSURE.rip_relative,
            slot_ensure_locked as *const () as usize,
            &ORIGINAL,
        ) {
            title_log!("range allocator: slot ensure not locked: {e}");
        }
        if let Err(e) = loader::patch(base + FREE_NODE.rva, FREE_NODE.old, FREE_NODE.new) {
            title_log!("range allocator: free-node check not patched: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_node_narrows_the_unsigned_check_without_moving_its_target() {
        assert_eq!(FREE_NODE.old.len(), FREE_NODE.new.len());
        let changes: Vec<_> = FREE_NODE
            .old
            .iter()
            .zip(FREE_NODE.new)
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .collect();
        assert_eq!(changes, [(7, (&0x74, &0x76))]);
        let disp = i32::from_le_bytes(FREE_NODE.old[3..7].try_into().unwrap());
        assert_eq!(FREE_NODE.rva + 7 + disp as usize, 0x908_F030);
    }
}
