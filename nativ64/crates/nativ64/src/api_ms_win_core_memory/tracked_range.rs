//! A version of an anonymous virtual allocation. A remap invalidates old
//! versions. Access is serialized with VirtualFree and protection changes.
use super::{find, host_prot, table, Region, PAGE};
use std::{
    io,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};
pub(super) struct Identity {
    pub(super) start: usize,
    len: usize,
    id: u64,
    valid: std::sync::atomic::AtomicBool,
}
#[derive(Clone)]
pub struct TrackedRange(Arc<Identity>);

pub(super) fn invalidate(region: &mut Region, at: usize, len: usize) {
    region.tracks.retain(|weak| {
        weak.upgrade().is_some_and(|r| {
            let keep = r.start >= at + len || r.start + r.len <= at;
            if !keep {
                r.valid.store(false, Ordering::Release);
            }
            keep
        })
    });
}

pub fn track_range(start: usize, len: usize) -> Option<TrackedRange> {
    if len == 0 {
        return None;
    }
    let end = start.checked_add(len)?;
    let mut t = table();
    let base = find(&t, start)?;
    let r = t.regions.get_mut(&base)?;
    if end > base + r.size
        || r.pages[(start - base) / PAGE..(end - base).div_ceil(PAGE)]
            .iter()
            .any(|&p| p == 0)
    {
        return None;
    }
    r.tracks.retain(|w| w.strong_count() > 0);
    if let Some(known) = r
        .tracks
        .iter()
        .filter_map(|w| w.upgrade())
        .find(|r| r.start == start && r.len == len)
    {
        return Some(TrackedRange(known));
    }
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let identity = Arc::new(Identity {
        start,
        len,
        valid: true.into(),
        id: NEXT.fetch_add(1, Ordering::Relaxed),
    });
    r.tracks.push(Arc::downgrade(&identity));
    Some(TrackedRange(identity))
}

impl TrackedRange {
    pub fn current(&self) -> bool {
        self.0.valid.load(Ordering::Acquire)
    }
    pub fn id(&self) -> u64 {
        self.0.id
    }
    /// None means this range was destroyed or replaced. The callback must
    /// finish accessing the pointer before returning and must not reenter
    /// virtual memory management while the table is locked.
    pub fn access<T>(
        &self,
        write: bool,
        f: impl FnOnce(*mut u8, usize) -> T,
    ) -> io::Result<Option<T>> {
        let t = table();
        let at = self.0.start;
        let Some(base) = find(&t, at) else {
            return Ok(None);
        };
        let r = &t.regions[&base];
        let end = at + self.0.len;
        if end > base + r.size || !r.tracks.iter().any(|w| w.ptr_eq(&Arc::downgrade(&self.0))) {
            return Ok(None);
        }
        let required = if write {
            libc::PROT_WRITE
        } else {
            libc::PROT_READ
        };
        if r.pages[(at - base) / PAGE..(end - base).div_ceil(PAGE)]
            .iter()
            .any(|&p| {
                p == 0
                    || u32::from(p) & super::PAGE_GUARD != 0
                    || host_prot(p.into()) & required == 0
            })
        {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        Ok(Some(f(at as *mut u8, self.0.len)))
    }
}

/// Serialize a verified external mapping replacement with reservation release
/// and reuse. The callback checks its external backing before replacing it.
pub fn replace_range_if(
    at: usize,
    len: usize,
    replace: impl FnOnce(u32) -> io::Result<bool>,
) -> io::Result<bool> {
    let mut t = table();
    let Some(base) = find(&t, at) else {
        return Ok(false);
    };
    let region = t.regions.get_mut(&base).unwrap();
    if at
        .checked_add(len)
        .is_none_or(|end| end > base + region.size)
    {
        return Ok(false);
    }
    let replaced = replace(region.alloc_protect)?;
    if replaced {
        invalidate(region, at, len);
    }
    Ok(replaced)
}

#[cfg(test)]
mod tests {
    use super::super::{
        alloc, free, release, MEM_COMMIT, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_RESERVE,
    };
    use super::*;
    #[test]
    fn split_tail_is_accessible_until_its_own_reservation_is_released() {
        let base = alloc(0, PAGE * 3, MEM_RESERVE | MEM_COMMIT, 0x04, None).unwrap();
        let tail = track_range(base + 2 * PAGE, 4).unwrap();
        let middle = track_range(base + PAGE, 4).unwrap();
        free(base + PAGE, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER).unwrap();
        assert!(!middle.current());
        assert!(tail.current());
        assert_eq!(
            tail.access(true, |p, _| unsafe {
                p.write(79);
                p.read()
            })
            .unwrap(),
            Some(79)
        );
        release(base + 2 * PAGE).unwrap();
        assert!(!tail.current());
        assert_eq!(tail.access(false, |_, _| 1).unwrap(), None);
        release(base + PAGE).unwrap();
        release(base).unwrap();
    }
}
