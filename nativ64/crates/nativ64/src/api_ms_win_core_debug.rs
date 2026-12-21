//! `api-ms-win-core-debug`: no debugger is ever attached.
//!
//! Debug strings go to no debugger, but they are copied to stderr (`title.log`), rate-limited:
//! the title prints through them, among others next to its own hang detector, so a run shows
//! what it says before that detector ends it. The debugger queries are counted the same way,
//! since a title's detector may stand down under a debugger.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};

/// Longest debug string copied, in characters.
const LONGEST: usize = 400;

/// Whether the `n`th event of a kind is logged: the first `first`, then every power of two.
pub(crate) fn logged(n: u64, first: u64) -> bool {
    n <= first || n.is_power_of_two()
}

/// The text of a debug string as it is logged: trailing line ends dropped, cut at `LONGEST`.
fn shown(text: &str) -> String {
    let text = text.trim_end_matches(['\r', '\n']);
    match text.char_indices().nth(LONGEST) {
        Some((cut, _)) => format!("{}...", &text[..cut]),
        None => text.to_string(),
    }
}

/// Copies the `n`th debug string to stderr when it is one that is logged.
fn debug_string(text: impl FnOnce() -> String) {
    static STRINGS: AtomicU64 = AtomicU64::new(0);
    let n = STRINGS.fetch_add(1, Ordering::Relaxed) + 1;
    if logged(n, 200) {
        eprintln!("nativ64: debug string {n}: {}", shown(&text()));
    }
}

/// Counts a debugger query; the answer is always "none".
fn debugger_asked(what: &str) {
    static ASKED: AtomicU64 = AtomicU64::new(0);
    let n = ASKED.fetch_add(1, Ordering::Relaxed) + 1;
    if logged(n, 1) {
        eprintln!("nativ64: {what}: no debugger (debugger queries so far: {n})");
    }
}

/// Reads at most `LONGEST + 1` units of a NUL-terminated string.
///
/// # Safety
/// `text` is NULL or points at a string ending in a zero unit.
unsafe fn units<T: Copy + PartialEq + Default>(text: *const T) -> Vec<T> {
    let mut out = Vec::new();
    if text.is_null() {
        return out;
    }
    while out.len() <= LONGEST {
        let u = *text.add(out.len());
        if u == T::default() {
            break;
        }
        out.push(u);
    }
    out
}

win32! {
    module "api-ms-win-core-debug" => "kernel32";
    // Without an attached debugger Windows drops the string (and raises nothing); ours copies it
    // to stderr, rate-limited.
    Native fn OutputDebugStringA(text: *const u8) {
        debug_string(|| String::from_utf8_lossy(&units(text)).into_owned());
    }
    Native fn OutputDebugStringW(text: *const u16) {
        debug_string(|| String::from_utf16_lossy(&units(text)));
    }
    Native fn IsDebuggerPresent() -> i32 {
        debugger_asked("IsDebuggerPresent");
        0
    }
    Native fn CheckRemoteDebuggerPresent(_process: *mut c_void, present: *mut i32) -> i32 {
        debugger_asked("CheckRemoteDebuggerPresent");
        if present.is_null() {
            return 0;
        }
        *present = 0;
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lookup;

    #[test]
    fn no_debugger_is_attached() {
        unsafe {
            OutputDebugStringA(c"hello".as_ptr().cast());
            OutputDebugStringW(std::ptr::null());
            OutputDebugStringW([0x68u16, 0x69, 0].as_ptr());
            assert_eq!(IsDebuggerPresent(), 0);
            let mut present = 7;
            assert_eq!(
                CheckRemoteDebuggerPresent(std::ptr::null_mut(), &mut present),
                1
            );
            assert_eq!(present, 0);
            assert_eq!(
                CheckRemoteDebuggerPresent(std::ptr::null_mut(), std::ptr::null_mut()),
                0
            );
        }
        assert!(lookup("api-ms-win-core-debug-l1-1-0.dll", "OutputDebugStringA").is_some());
        assert!(lookup("kernel32.dll", "IsDebuggerPresent").is_some());
    }

    #[test]
    fn debug_strings_are_cut_and_rate_limited() {
        assert_eq!(shown("watchdog: 30 s\r\n"), "watchdog: 30 s");
        let long = "x".repeat(LONGEST + 50);
        assert_eq!(shown(&long), format!("{}...", "x".repeat(LONGEST)));
        // SAFETY: a NUL-terminated string; one longer than the cut stops at the cut.
        unsafe {
            assert_eq!(units(c"abc".as_ptr().cast::<u8>()), b"abc");
            assert_eq!(units::<u8>(std::ptr::null()), b"");
            let mut many = vec![b'y'; LONGEST + 10];
            many.push(0);
            assert_eq!(units(many.as_ptr()).len(), LONGEST + 1);
        }
        assert!((1..=200).all(|n| logged(n, 200)));
        assert!(!logged(201, 200) && logged(256, 200) && !logged(257, 200));
        assert!(logged(1, 1) && logged(2, 1) && !logged(3, 1) && logged(4, 1));
    }
}
