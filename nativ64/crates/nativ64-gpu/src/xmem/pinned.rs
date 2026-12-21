//! Retain the physical file pages named by a VA at one instant. The guest
//! may remap or free the VA while a device is still accessing those pages.
use super::{free_slot, pool_read, pool_write, PhysicalPool, PHYSICAL_PAGE};
use std::{
    fs::File,
    io,
    os::fd::BorrowedFd,
    sync::{Arc, OnceLock},
};

pub struct PinnedRange {
    pub file: Arc<File>,
    /// File offset and length, in guest address order.
    pub runs: Arc<[(u64, usize)]>,
    slots: Vec<usize>,
}

pub fn pin_backing(address: usize, len: usize) -> io::Result<Option<Arc<PinnedRange>>> {
    if len == 0 {
        return Ok(None);
    }
    let end = address
        .checked_add(len)
        .ok_or(io::ErrorKind::InvalidInput)?;
    let mut pool = pool_write();
    let Some(fd) = pool.fd else { return Ok(None) };
    if let Some((token, weak)) = pool.retained.get(&(address, len)) {
        if token.current() {
            if let Some(lease) = weak.upgrade() {
                return Ok(Some(lease));
            }
        }
    }
    if pool.retained.len() >= 4096 {
        pool.retained
            .retain(|_, (token, w)| token.current() && w.strong_count() > 0);
    }
    let mut slots = Vec::new();
    let mut runs: Vec<(u64, usize)> = Vec::new();
    let mut at = address;
    while at < end {
        let page = at & !(PHYSICAL_PAGE - 1);
        let within = at - page;
        let Some(&slot) = pool.views.get(&page) else {
            return Ok(None);
        };
        if !pool.live.contains(&slot) {
            return Ok(None);
        }
        let count = (PHYSICAL_PAGE - within).min(end - at);
        let offset = (slot * PHYSICAL_PAGE + within) as u64;
        if let Some(last) = runs.last_mut().filter(|r| r.0 + r.1 as u64 == offset) {
            last.1 += count;
        } else {
            runs.push((offset, count));
        }
        slots.push(slot);
        at += count;
    }
    let file = File::from(unsafe { BorrowedFd::borrow_raw(fd) }.try_clone_to_owned()?);
    pool.tracking = true;
    // Take the table identity before verifying the backing runs. A concurrent
    // reservation release invalidates this token and cannot seed a stale hit.
    let Some(token) = nativ64::api_ms_win_core_memory::track_range(address, len) else {
        return Ok(None);
    };

    let mut virtual_at = address;
    for &(offset, n) in &runs {
        let cached = pool
            .verified
            .get(&(virtual_at, n))
            .is_some_and(|t| t.access(false, |_, _| ()).ok().flatten().is_some());
        if !cached {
            let Some(token) = nativ64::api_ms_win_core_memory::track_range(virtual_at, n) else {
                return Ok(None);
            };
            if token
                .access(false, |_, _| {
                    super::vma::matches(virtual_at, n, Some((&file, offset)))
                })?
                .transpose()?
                != Some(true)
            {
                return Ok(None);
            }
            pool.verified.insert((virtual_at, n), token);
        }
        virtual_at += n;
    }
    for slot in &slots {
        *pool.pins.entry(*slot).or_default() += 1;
    }
    let pin = Arc::new(PinnedRange {
        file: Arc::new(file),
        runs: runs.into(),
        slots,
    });
    if pool.retained.len() < 4096 {
        pool.retained
            .insert((address, len), (token, Arc::downgrade(&pin)));
    }
    Ok(Some(pin))
}

static RETIRED: OnceLock<fn()> = OnceLock::new();
pub fn on_pin_retirement(f: fn()) -> bool {
    RETIRED.set(f).is_ok()
}
pub(super) fn retired() {
    if let Some(f) = RETIRED.get() {
        f();
    }
}
impl PinnedRange {
    pub fn reusable(&self) -> bool {
        let p = pool_read();
        self.slots.iter().all(|s| p.live.contains(s))
    }
}

pub(super) fn detach_current(pool: &PhysicalPool, addr: usize, slot: usize) -> io::Result<bool> {
    let fd = pool.fd.ok_or(io::ErrorKind::NotFound)?;
    let file = File::from(unsafe { BorrowedFd::borrow_raw(fd) }.try_clone_to_owned()?);
    nativ64::api_ms_win_core_memory::replace_range_if(
        addr,
        PHYSICAL_PAGE,
        |protection| -> io::Result<bool> {
            if !super::vma::matches(
                addr,
                PHYSICAL_PAGE,
                Some((&file, (slot * PHYSICAL_PAGE) as u64)),
            )? {
                return Ok(false);
            }
            let protect = if protection == 0 || protection == 1 {
                4
            } else {
                protection
            };
            let raw = unsafe {
                libc::mmap(
                    addr as *mut _,
                    PHYSICAL_PAGE,
                    super::host_prot(protect),
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
                    -1,
                    0,
                )
            };
            if raw == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            Ok(true)
        },
    )
}

#[derive(Clone)]
pub struct PrivateRange(nativ64::api_ms_win_core_memory::TrackedRange);
impl PrivateRange {
    pub fn id(&self) -> u64 {
        self.0.id()
    }
    pub fn access<T>(
        &self,
        write: bool,
        f: impl FnOnce(*mut u8, usize) -> T,
    ) -> io::Result<Option<T>> {
        let _pool = pool_read();
        self.0.access(write, f)
    }
}
pub fn track_private(at: usize, len: usize) -> io::Result<Option<PrivateRange>> {
    let mut p = pool_write();
    p.tracking = true;
    let Some(r) = nativ64::api_ms_win_core_memory::track_range(at, len) else {
        return Ok(None);
    };
    if r.access(false, |_, _| super::vma::matches(at, len, None))?
        .transpose()?
        != Some(true)
    {
        return Ok(None);
    }
    Ok(Some(PrivateRange(r)))
}

pub(super) fn reclaim(pool: &mut PhysicalPool, slot: usize) {
    if let Some(fd) = pool.fd {
        unsafe {
            libc::fallocate(
                fd,
                libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
                (slot * PHYSICAL_PAGE) as libc::off_t,
                PHYSICAL_PAGE as libc::off_t,
            );
        }
    }
    free_slot(pool, slot);
}

impl Drop for PinnedRange {
    fn drop(&mut self) {
        let mut pool = pool_write();
        for &slot in &self.slots {
            let refs = pool.pins.get_mut(&slot).expect("live page pin");
            *refs -= 1;
            if *refs == 0 {
                pool.pins.remove(&slot);
                if !pool.live.contains(&slot) {
                    pool.retired_pins -= 1;
                    reclaim(&mut pool, slot);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xmem::{
        XMemAllocatePhysicalPages, XMemFreePhysicalPages, XMemMapPhysicalPages, XMemVirtualAlloc,
    };
    use std::os::unix::fs::FileExt;
    #[test]
    fn a_reused_reservation_cannot_receive_a_private_writeback_or_an_old_physical_pin() {
        unsafe {
            let mut n = 1;
            let mut number = 0;
            assert_eq!(XMemAllocatePhysicalPages(0, &mut n, &mut number), 1);
            let a = XMemVirtualAlloc(std::ptr::null_mut(), PHYSICAL_PAGE, 0x2000, 3, 4);
            assert_eq!(XMemMapPhysicalPages(a, 1, &number), a);
            let pin = pin_backing(a as usize, 4).unwrap().unwrap();
            drop(pin);
            nativ64::api_ms_win_core_memory::release(a as usize).unwrap();
            assert_eq!(XMemVirtualAlloc(a, PHYSICAL_PAGE, 0x3000, 3, 4), a);
            assert!(pin_backing(a as usize, 4).unwrap().is_none());
            let private = track_private(a as usize, 4).unwrap().unwrap();
            assert_eq!(
                private
                    .access(true, |ptr, _| ptr.cast::<u32>().write(0xea61b8))
                    .unwrap(),
                Some(())
            );
            assert_eq!(XMemFreePhysicalPages(1, &number), 1);
            assert_eq!(
                a.cast::<u32>().read(),
                0xea61b8,
                "freeing the old physical slot clobbered the replacement"
            );
            nativ64::api_ms_win_core_memory::free(a as usize, PHYSICAL_PAGE, 0x4000).unwrap();
            assert_eq!(XMemVirtualAlloc(a, PHYSICAL_PAGE, 0x1000, 3, 4), a);
            assert_eq!(
                private
                    .access(true, |ptr, _| ptr.cast::<u32>().write(11))
                    .unwrap(),
                None
            );
            assert_eq!(a.cast::<u32>().read(), 0);
            nativ64::api_ms_win_core_memory::release(a as usize).unwrap();
        }
    }
    #[test]
    fn freeing_a_pinned_slot_defers_punch_and_reuse() {
        let mut n = 1;
        let mut number = 0;
        unsafe {
            assert_eq!(XMemAllocatePhysicalPages(0, &mut n, &mut number), 1);
            let a = XMemVirtualAlloc(std::ptr::null_mut(), PHYSICAL_PAGE, 0x2000, 3, 4);
            assert!(!a.is_null());
            assert_eq!(XMemMapPhysicalPages(a, 1, &number), a);
            let at = a as usize + 12;
            let pin = pin_backing(at, 4).unwrap().unwrap();
            let off = pin.runs[0].0;
            let fd = pin.file.try_clone().unwrap();
            (at as *mut u32).write(0xbe0f1672);
            assert_eq!(XMemFreePhysicalPages(1, &number), 1);
            assert!(
                pin_backing(at, 4).unwrap().is_none(),
                "the freed guest VA still returned its old physical lease"
            );
            assert!(
                track_private(at, 4).unwrap().is_some(),
                "the freed VA now names private zero pages"
            );
            let mut next = 0;
            assert_eq!(XMemAllocatePhysicalPages(0, &mut n, &mut next), 1);
            assert_ne!(next, number);
            let mut bytes = [0; 4];
            fd.read_exact_at(&mut bytes, off).unwrap();
            assert_eq!(u32::from_ne_bytes(bytes), 0xbe0f1672);
            fd.write_all_at(&0x186ab19cu32.to_ne_bytes(), off).unwrap();
            assert_eq!((at as *const u32).read(), 0);
            drop(pin);
            fd.read_exact_at(&mut bytes, off).unwrap();
            assert_eq!(bytes, [0; 4]);
            XMemFreePhysicalPages(1, &next);
        }
    }
}
