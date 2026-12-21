//! Prepare every thunk and compare every dependency before writing the first jump.
use crate::loader::{self, DetourError};
use nativ64::image_patch::{After, Before, PatchSet, Patcher};

/// Only this serial crosses into the input mailbox, never a guest address.
pub(super) struct Scope<T> {
    key: Option<T>,
    serial: u64,
}
impl<T> Default for Scope<T> {
    fn default() -> Self {
        Self {
            key: None,
            serial: 0,
        }
    }
}
impl<T: PartialEq> Scope<T> {
    pub fn matches(&self, serial: u64, key: &T) -> bool {
        self.serial == serial && self.key.as_ref() == Some(key)
    }
    pub fn refresh(&mut self, key: T) -> (u64, bool) {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let changed = self.key.as_ref() != Some(&key);
        if changed {
            self.key = Some(key);
            self.serial = NEXT.fetch_add(1, Ordering::Relaxed);
        }
        (self.serial, changed)
    }
}

pub(super) enum Site {
    Entry(usize, &'static [u8], Before),
    Call(usize, usize, Before),
}
pub(super) fn group(
    name: &str,
    base: usize,
    sites: &[Site],
    checks: &[(usize, &[u8])],
    tables: &[(usize, usize)],
    after: Option<After>,
) -> Result<u64, String> {
    let ret = loader::current(base, |p| prepare(p, name, sites, checks, tables, after))
        .map_err(|e| e.to_string())?;
    loader::count_ui_sites(sites.len());
    Ok(ret)
}
fn prepare(
    p: &mut Patcher<'_>,
    name: &str,
    sites: &[Site],
    checks: &[(usize, &[u8])],
    tables: &[(usize, usize)],
    after: Option<After>,
) -> Result<u64, DetourError> {
    let base = p.base() as usize;
    let verify = |r: usize, b: &[u8], exec: bool| {
        let flags = libc::PROT_READ | if exec { libc::PROT_EXEC } else { 0 };
        if r.checked_add(b.len()).is_none_or(|end| end > p.size())
            || !(0..b.len()).all(|i| p.protection((r + i) as u32) & flags == flags)
            || p.bytes(r as u32, b.len()) != Some(b)
        {
            Err(DetourError::OtherCode(base + r))
        } else {
            Ok(())
        }
    };
    for &(r, b) in checks {
        verify(r, b, true)?;
    }
    for &(r, target) in tables {
        verify(r, &(base + target).to_le_bytes(), false)?;
        if target >= p.size()
            || p.protection(target as u32) & libc::PROT_EXEC == 0
            || p.protection(r as u32) & libc::PROT_EXEC != 0
        {
            return Err(DetourError::OtherCode(base + r));
        }
    }
    let mut spans = Vec::new();
    for site in sites {
        let (r, n) = match *site {
            Site::Entry(r, b, _) => {
                verify(r, b, true)?;
                (r, b.len())
            }
            Site::Call(r, t, _) => {
                let mut b = [0xe8; 5];
                b[1..].copy_from_slice(
                    &nativ64::image_patch::rel32(r as u64 + 5, t as u64)
                        .ok_or(DetourError::Reach(base + r))?,
                );
                verify(r, &b, true)?;
                (r, 5)
            }
        };
        if spans.iter().any(|&(a, b)| a < r + n && r < b) {
            return Err(DetourError::OtherCode(base + r));
        }
        spans.push((r, r + n));
    }
    let ret = match after {
        Some(f) => p.after_stub(name, f).ok_or(DetourError::NoRoom(base))?,
        None => 0,
    };
    let mut patches = Vec::new();
    for site in sites {
        patches.push(
            match *site {
                Site::Entry(r, b, f) => p.hook_entry(name, r as u32, b, f),
                Site::Call(r, t, f) => p.redirect_call(name, r as u32, t as u32, f),
            }
            .ok_or(DetourError::NoRoom(base))?,
        );
    }
    p.apply(&PatchSet {
        name: name.to_string(),
        patches,
    })
    .map_err(|_| DetourError::Protect(base))?;
    Ok(ret)
}

/// Kernel-checked scalar reads, including reads that straddle a mapping edge.
/// No borrowed slice outlives a title callback.
pub(super) trait Scalar: Copy + Default {}
impl Scalar for u8 {}
impl Scalar for u16 {}
impl Scalar for u32 {}
impl Scalar for i32 {}
impl Scalar for u64 {}
impl Scalar for f32 {}
pub(super) fn field<T: Scalar>(obj: u64, off: u64) -> Option<T> {
    let addr = obj.checked_add(off)?;
    if !(0x10000..(1 << 47)).contains(&obj) {
        return None;
    }
    let mut v = T::default();
    let n = size_of::<T>();
    let dst = libc::iovec {
        iov_base: (&raw mut v).cast(),
        iov_len: n,
    };
    let src = libc::iovec {
        iov_base: addr as *mut _,
        iov_len: n,
    };
    (unsafe { libc::process_vm_readv(libc::getpid(), &dst, 1, &src, 1, 0) } == n as isize)
        .then_some(v)
}
/// Read the entire path in one checked copy. A short read (including a
/// guard page anywhere in the span) must not reach a title resolver.
pub(super) fn read_words(addr: u64, out: &mut [u32]) -> bool {
    let n = std::mem::size_of_val(out);
    if !(0x10000..(1 << 47)).contains(&addr) || n == 0 {
        return false;
    }
    let dst = libc::iovec {
        iov_base: out.as_mut_ptr().cast(),
        iov_len: n,
    };
    let src = libc::iovec {
        iov_base: addr as *mut _,
        iov_len: n,
    };
    unsafe { libc::process_vm_readv(libc::getpid(), &dst, 1, &src, 1, 0) == n as isize }
}
pub(super) fn store<T: Scalar>(obj: u64, off: u64, v: T) -> bool {
    let Some(addr) = obj.checked_add(off) else {
        return false;
    };
    let n = size_of::<T>();
    let src = libc::iovec {
        iov_base: (&raw const v).cast_mut().cast(),
        iov_len: n,
    };
    let dst = libc::iovec {
        iov_base: addr as *mut _,
        iov_len: n,
    };
    unsafe { libc::process_vm_writev(libc::getpid(), &src, 1, &dst, 1, 0) == n as isize }
}
pub(super) fn visible(w: u64) -> bool {
    field::<u64>(w, 0).is_some_and(|v| field::<u64>(v, 0).is_some())
        && field::<u32>(w, 0x148).is_some_and(|f| f & 0x400 == 0)
        && field::<u8>(w, 0x153) == Some(1)
        && field::<u8>(w, 0x155) == Some(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nativ64::image_patch::Prot;
    use std::{fs::File, os::fd::AsRawFd};
    unsafe extern "win64" fn inert(_: *mut nativ64::image_patch::Regs) {}
    #[test]
    fn placement_failure_leaves_both_entries_untouched() {
        const KEY: &str = "N64_UI_TEST_FAILURE";
        let Ok(case) = std::env::var(KEY) else {
            for case in ["overlap", "late protect", "no thunk room"] {
                let child = std::process::Command::new(std::env::current_exe().unwrap())
                    .args([
                        "hooks::checked_ui::tests::placement_failure_leaves_both_entries_untouched",
                        "--exact",
                        "--nocapture",
                    ])
                    .env(KEY, case)
                    .output()
                    .unwrap();
                assert!(
                    child.status.success(),
                    "{case}: {} {}",
                    String::from_utf8_lossy(&child.stdout),
                    String::from_utf8_lossy(&child.stderr)
                );
            }
            return;
        };
        let size = if case == "no thunk room" {
            1usize << 31
        } else {
            8192
        };
        let prot = libc::PROT_READ | libc::PROT_EXEC;
        unsafe {
            let addr = libc::mmap(
                std::ptr::null_mut(),
                size,
                prot,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            );
            assert_ne!(addr, libc::MAP_FAILED);
            if case == "late protect" {
                let file = File::open("/dev/zero").unwrap();
                let at = addr.byte_add(4096);
                assert_eq!(
                    libc::mmap(
                        at,
                        4096,
                        libc::PROT_READ,
                        libc::MAP_FIXED | libc::MAP_SHARED,
                        file.as_raw_fd(),
                        0
                    ),
                    at
                );
            }
            let prots = [Prot {
                start: 0,
                len: size,
                prot,
            }];
            let mut p = Patcher::new(addr.cast(), size, &prots);
            let other = if case == "overlap" { 4 } else { 4096 };
            let result = prepare(
                &mut p,
                "fixture",
                &[
                    Site::Entry(0, &[0; 5], inert),
                    Site::Entry(other, &[0; 5], inert),
                ],
                &[],
                &[],
                None,
            );
            assert!(result.is_err());
            assert_eq!(p.bytes(0, 5), Some([0; 5].as_slice()));
            assert_eq!(p.bytes(other as u32, 5), Some([0; 5].as_slice()));
            drop(p);
            libc::munmap(addr, size);
        }
    }
}
