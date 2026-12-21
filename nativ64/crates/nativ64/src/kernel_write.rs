//! A hook around the host's own writes into title memory made on the title's behalf: file
//! reads (`ReadFile`, `fread`) and DirectStorage destinations. Most of these go through the
//! kernel (`pread`, `read`), which does not fault into a user-mode handler on a page that a
//! renderer write-protects to watch it, and fails with `EFAULT` instead. A renderer that
//! guards title memory registers a hook to open those pages first and to learn when the write
//! is over.
//!
//! The hook gets `(at, len, false)` before the write and `(at, len, true)` after it, on the
//! same thread, with the same range (the largest the write may touch: the size asked for, not
//! the size read). Both calls happen whether the write succeeds or not. Empty writes are not
//! reported. Nothing happens while no hook is set.
//!
//! A second hook ([`set_read_hook`]) is told before the kernel reads title memory on the title's
//! behalf (`WriteFile`, `fwrite`): a page the renderer has made inaccessible fails such a read
//! with `EFAULT` as well, where the title's own read would have faulted into its handler.

use std::sync::atomic::{AtomicPtr, Ordering};

/// `(at, len, done)`: see the module text.
pub type Hook = fn(usize, usize, bool);

static HOOK: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());

/// Sets (or with `None` removes) the hook.
pub fn set_hook(hook: Option<Hook>) {
    HOOK.store(
        hook.map_or(std::ptr::null_mut(), |h| h as *mut ()),
        Ordering::Release,
    );
}

fn hook() -> Option<Hook> {
    let p = HOOK.load(Ordering::Acquire);
    // SAFETY: only `set_hook` stores here, and only a `Hook` or null.
    (!p.is_null()).then(|| unsafe { std::mem::transmute::<*mut (), Hook>(p) })
}

/// Tells the hook a write of at most `len` bytes from `at` begins; the write is over when
/// what this returns is dropped.
#[must_use = "the write is reported over when this is dropped"]
pub fn writing(at: usize, len: usize) -> Writing {
    writing_with(hook(), at, len)
}

fn writing_with(hook: Option<Hook>, at: usize, len: usize) -> Writing {
    let hook = hook.filter(|_| len != 0);
    if let Some(h) = hook {
        h(at, len, false);
    }
    Writing { hook, at, len }
}

/// A write in progress (see [`writing`]).
pub struct Writing {
    hook: Option<Hook>,
    at: usize,
    len: usize,
}

impl Drop for Writing {
    fn drop(&mut self) {
        if let Some(h) = self.hook {
            h(self.at, self.len, true);
        }
    }
}

/// Runs `write`, which writes at most `len` bytes of title memory from `at`, between the two
/// calls of the hook.
pub fn around<R>(at: usize, len: usize, write: impl FnOnce() -> R) -> R {
    let _w = writing(at, len);
    write()
}

/// `(at, len)`: the kernel is about to read at most `len` bytes of title memory from `at`.
pub type ReadHook = fn(usize, usize);

static READ_HOOK: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());

/// Sets (or with `None` removes) the hook told before the kernel reads title memory.
pub fn set_read_hook(hook: Option<ReadHook>) {
    READ_HOOK.store(
        hook.map_or(std::ptr::null_mut(), |h| h as *mut ()),
        Ordering::Release,
    );
}

/// Tells the read hook that the kernel reads at most `len` bytes from `at` next, on this
/// thread (nothing for an empty read, or without a hook).
pub fn reading(at: usize, len: usize) {
    let p = READ_HOOK.load(Ordering::Acquire);
    if !p.is_null() && len != 0 {
        // SAFETY: only `set_read_hook` stores here, and only a `ReadHook` or null.
        unsafe { std::mem::transmute::<*mut (), ReadHook>(p)(at, len) };
    }
}

/// A kernel write into title memory from `at` (at most `len` bytes) failed with `EFAULT`: said
/// on stderr, the first 16 times and then at powers of two, since the callers only turn it
/// into the title's error code. With a hook that guards pages, it means a page of the write
/// was not opened. (A write that reached a guarded page past its first one ends short
/// instead, which looks like the end of the file.)
pub fn faulted(at: usize, len: usize) {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 16 || n.is_power_of_two() {
        eprintln!(
            "nativ64: a kernel write into title memory at {at:#x} ({len} bytes) failed with EFAULT ({n} since the start)"
        );
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::sync::Mutex;

    /// Every hook call, for tests that look for calls on their own buffers (other tests run in
    /// parallel and their writes land here too).
    pub(crate) static CALLS: Mutex<Vec<(usize, usize, bool)>> = Mutex::new(Vec::new());

    fn record(at: usize, len: usize, done: bool) {
        CALLS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((at, len, done));
    }

    /// Every read hook call (as [`CALLS`]).
    pub(crate) static READS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

    fn record_read(at: usize, len: usize) {
        READS.lock().unwrap_or_else(|e| e.into_inner()).push((at, len));
    }

    /// Installs the recording hooks (idempotent).
    pub(crate) fn recording() {
        set_hook(Some(record));
        set_read_hook(Some(record_read));
    }

    /// The read hook calls made for ranges starting inside `[at, at + len)`.
    pub(crate) fn reads_in(at: usize, len: usize) -> Vec<(usize, usize)> {
        READS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .filter(|c| (at..at + len).contains(&c.0))
            .collect()
    }

    /// The calls made for ranges starting inside `[at, at + len)`.
    pub(crate) fn calls_in(at: usize, len: usize) -> Vec<(usize, usize, bool)> {
        CALLS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .filter(|c| (at..at + len).contains(&c.0))
            .collect()
    }

    #[test]
    fn around_brackets_the_write_and_skips_empty_ones() {
        recording();
        let mut buf = [0u8; 64];
        let at = buf.as_mut_ptr() as usize;
        let r = around(at, 64, || {
            // the "before" call is in, the "after" call not yet
            assert_eq!(calls_in(at, 64), vec![(at, 64, false)]);
            buf[3] = 1;
            7
        });
        assert_eq!(r, 7);
        assert_eq!(calls_in(at, 64), vec![(at, 64, false), (at, 64, true)]);
        // an empty write: no calls
        around(at + 1, 0, || ());
        assert_eq!(calls_in(at, 64).len(), 2);
        // the guard form: "done" when dropped
        let w = writing(at + 8, 4);
        assert_eq!(calls_in(at + 8, 4), vec![(at + 8, 4, false)]);
        drop(w);
        assert_eq!(
            calls_in(at + 8, 4),
            vec![(at + 8, 4, false), (at + 8, 4, true)]
        );
    }

    #[test]
    fn without_a_hook_the_write_just_runs() {
        let mut buf = [0u8; 16];
        let at = buf.as_mut_ptr() as usize;
        // Other tests may already have recorded this recycled stack address.
        let before = calls_in(at, 16);
        let w = writing_with(None, at, 16);
        buf[0] = 9;
        drop(w);
        assert_eq!(buf[0], 9);
        assert_eq!(calls_in(at, 16), before);
    }
}
