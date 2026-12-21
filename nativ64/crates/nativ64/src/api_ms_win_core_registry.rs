//! `api-ms-win-core-registry`: a read-only registry, empty unless `NATIV64_CONSOLE_MODE` is set.
//!
//! The four predefined root keys exist (`HKEY_CLASSES_ROOT`, `HKEY_CURRENT_USER`,
//! `HKEY_LOCAL_MACHINE`, `HKEY_USERS`). By default they hold no subkey and no value, so opening a
//! subkey or querying a value reports `ERROR_FILE_NOT_FOUND`, which is what a program sees on a
//! machine without the key. Registry functions return the error code itself (they do not set
//! the last error).
//!
//! **The console switch.** Code linked into the title reads the device type from the `REG_DWORD`
//! value `ConsoleMode` under `HKLM\Software\Microsoft\Windows NT\CurrentVersion\OEM`; the Windows
//! runtimes of the same family answer 0x64 on a Series X and 0x60 on a Series S, and a missing
//! value is taken for a PC. `NATIV64_CONSOLE_MODE` (read once) picks the answer: `series-x`,
//! `series-s`, or a number (`0x64`, `100`). Set, that key and the keys on its path can be opened
//! (case-insensitively, from a root or relative to a key opened before) and the value read; every
//! other key and value is still missing. Unset or empty: no key below the roots, as before.
//! `nativ64-run` refuses any other word at start ([`console_mode_switch`]). The same answer sets
//! the model the rest of the run tells the title ([`crate::console`]).
//!
//! **The log.** Every open and value query is counted. The first time a (key, value name,
//! answer) is seen it is logged, and again at its 10th, 100th, ... time:
//! `nativ64: registry RegOpenKeyW HKLM\Software\...\OEM: not found (registry call 1)`.
//!
//! `RegOpenKeyExW` (imported by three of the title's libraries, not by the title) answers as
//! `RegOpenKeyW`.
//!
//! Functions are registered under their API set and under `advapi32`, which forwards to them.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{LazyLock, Mutex, MutexGuard, OnceLock};

const ERROR_SUCCESS: i32 = 0;
const ERROR_FILE_NOT_FOUND: i32 = 2;
const ERROR_INVALID_HANDLE: i32 = 6;
const ERROR_INVALID_PARAMETER: i32 = 87;
const ERROR_MORE_DATA: i32 = 234;
const ERROR_UNSUPPORTED_TYPE: i32 = 1630;

const REG_DWORD: u32 = 4;
/// `RegGetValueW` flags: any type, the `REG_DWORD` type, zero the buffer when the call fails.
const RRF_RT_ANY: u32 = 0xFFFF;
const RRF_RT_REG_DWORD: u32 = 0x10;
const RRF_ZEROONFAILURE: u32 = 0x2000_0000;

const HKEY_CLASSES_ROOT: usize = 0x8000_0000;
const HKEY_LOCAL_MACHINE: usize = 0x8000_0002;
const HKEY_USERS: usize = 0x8000_0003;

/// The switch's variable.
pub const CONSOLE_MODE_VAR: &str = "NATIV64_CONSOLE_MODE";
/// The key holding the device type, under `HKEY_LOCAL_MACHINE`, one name per level.
const OEM_KEY: [&str; 5] = ["Software", "Microsoft", "Windows NT", "CurrentVersion", "OEM"];
const CONSOLE_MODE_NAME: &str = "ConsoleMode";
/// What `series-x` and `series-s` answer.
pub const SERIES_X: u32 = 0x64;
pub const SERIES_S: u32 = 0x60;

/// Keys the title opens get handles from here up, in steps of 4: within 32 bits, below the
/// predefined keys and far above what the kernel handle counter reaches. Never reused.
const FIRST_KEY_HANDLE: usize = 0x4000_0000;

fn is_root(h: usize) -> bool {
    // Predefined handles are sign-extended 32-bit values on 64-bit Windows.
    h as i64 == (h as u32 as i32) as i64
        && (HKEY_CLASSES_ROOT..=HKEY_USERS).contains(&(h & 0xFFFF_FFFF))
}

fn root_name(h: usize) -> &'static str {
    match h & 0xFFFF_FFFF {
        0x8000_0000 => "HKCR",
        0x8000_0001 => "HKCU",
        0x8000_0002 => "HKLM",
        _ => "HKU",
    }
}

/// The (possibly NULL) NUL-terminated wide string, read lossily; `None` for NULL.
unsafe fn wide(p: *const u16) -> Option<String> {
    if p.is_null() {
        return None;
    }
    let mut n = 0;
    while p.add(n).read_unaligned() != 0 {
        n += 1;
    }
    let units: Vec<u16> = (0..n).map(|i| p.add(i).read_unaligned()).collect();
    Some(String::from_utf16_lossy(&units))
}

/// Key and value names compare without case, as on Windows.
fn folded(s: &str) -> String {
    s.chars().flat_map(char::to_uppercase).collect()
}

fn same_name(a: &str, b: &str) -> bool {
    a.chars().flat_map(char::to_uppercase).eq(b.chars().flat_map(char::to_uppercase))
}

// The switch.

/// The `ConsoleMode` answer `NATIV64_CONSOLE_MODE` asks for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConsoleMode {
    pub value: u32,
    /// The switch's text, named in the log.
    pub word: String,
}

/// Reads a `NATIV64_CONSOLE_MODE` value. Unset or blank: `Ok(None)`, no value. `series-x` and
/// `series-s` (any case), `0x`-prefixed hexadecimal or decimal 32-bit numbers: the answer.
/// Anything else: the message refusing it.
pub fn parse_console_mode(text: Option<&str>) -> Result<Option<ConsoleMode>, String> {
    let Some(raw) = text else {
        return Ok(None);
    };
    let t = raw.trim();
    if t.is_empty() {
        return Ok(None);
    }
    let hex = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X"));
    let value = if t.eq_ignore_ascii_case("series-x") {
        Some(SERIES_X)
    } else if t.eq_ignore_ascii_case("series-s") {
        Some(SERIES_S)
    } else if let Some(h) = hex {
        (!h.is_empty() && h.bytes().all(|b| b.is_ascii_hexdigit()))
            .then(|| u32::from_str_radix(h, 16).ok())
            .flatten()
    } else if t.bytes().all(|b| b.is_ascii_digit()) {
        t.parse().ok()
    } else {
        None
    };
    match value {
        Some(value) => Ok(Some(ConsoleMode { value, word: t.to_string() })),
        None => Err(format!(
            "{CONSOLE_MODE_VAR}={raw:?} is not series-x, series-s or a 32-bit number such as \
             0x64 or 100 (unset it to leave ConsoleMode missing)"
        )),
    }
}

/// The switch from the environment, read once.
fn console_mode_from_env() -> &'static Result<Option<ConsoleMode>, String> {
    static MODE: OnceLock<Result<Option<ConsoleMode>, String>> = OnceLock::new();
    MODE.get_or_init(|| {
        let v = std::env::var_os(CONSOLE_MODE_VAR);
        parse_console_mode(v.as_ref().map(|v| v.to_string_lossy()).as_deref())
    })
}

/// For the start of a run: the `ConsoleMode` the switch answers (`None`: unset), or the message
/// refusing its value. The run's start line says what follows it (`crate::console`).
pub fn console_mode_switch() -> Result<Option<u32>, String> {
    match console_mode_from_env() {
        Err(e) => Err(e.clone()),
        Ok(m) => Ok(m.as_ref().map(|m| m.value)),
    }
}

/// The switch's answer for everything that follows it (`crate::console`): `None` when unset,
/// or when refused (the registry then answers as unset too).
pub fn console_mode() -> Option<&'static ConsoleMode> {
    console_mode_from_env().as_ref().ok()?.as_ref()
}

// The registry.

/// Where a key is: a predefined root and the names below it, as the title spelled them.
#[derive(Clone, Debug)]
struct Place {
    root: usize,
    path: Vec<String>,
}

impl Place {
    fn shown(&self) -> String {
        let mut s = root_name(self.root).to_string();
        for p in &self.path {
            s.push('\\');
            s.push_str(p);
        }
        s
    }

    /// The key `sub` names below this one; `None` when a level of it is empty (a leading,
    /// trailing or doubled backslash), which no key is called.
    fn below(&self, sub: Option<&str>) -> Option<Place> {
        let mut p = self.clone();
        match sub {
            None | Some("") => {}
            Some(s) => {
                for level in s.split('\\') {
                    if level.is_empty() {
                        return None;
                    }
                    p.path.push(level.to_string());
                }
            }
        }
        Some(p)
    }
}

#[derive(Default)]
struct State {
    /// Keys opened by the title and not closed yet.
    open: HashMap<usize, Place>,
    opened: usize,
    /// Opens and value queries so far.
    calls: u64,
    /// Times each (key, value name, answer) was seen; names folded.
    seen: HashMap<(String, Option<String>, i32), u64>,
    /// The log lines, kept when not printed (tests).
    lines: Vec<String>,
}

/// The registry the title sees, with the switch's answer injected.
pub struct Registry {
    console: Option<ConsoleMode>,
    /// Log lines go to stderr; otherwise they are kept for [`Registry::lines`].
    echo: bool,
    state: Mutex<State>,
}

impl Registry {
    pub fn new(console: Option<ConsoleMode>, echo: bool) -> Registry {
        Registry { console, echo, state: Mutex::new(State::default()) }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The key a handle stands for: a root, or a key the title opened and has not closed.
    fn place(&self, key: usize) -> Option<Place> {
        if is_root(key) {
            return Some(Place { root: key, path: Vec::new() });
        }
        self.lock().open.get(&key).cloned()
    }

    /// The roots always exist; with the switch set, so do the device type's key and the keys
    /// on its path.
    fn exists(&self, p: &Place) -> bool {
        p.path.is_empty()
            || (self.console.is_some()
                && p.root & 0xFFFF_FFFF == HKEY_LOCAL_MACHINE
                && p.path.len() <= OEM_KEY.len()
                && p.path.iter().zip(OEM_KEY).all(|(a, b)| same_name(a, b)))
    }

    /// The `REG_DWORD` a value holds, if it exists: only `ConsoleMode`, with the switch set.
    fn dword(&self, p: &Place, name: &str) -> Option<u32> {
        let m = self.console.as_ref()?;
        (p.path.len() == OEM_KEY.len() && self.exists(p) && same_name(name, CONSOLE_MODE_NAME))
            .then_some(m.value)
    }

    fn from_switch(&self) -> String {
        match &self.console {
            Some(m) => format!(", from {CONSOLE_MODE_VAR}={}", m.word),
            None => String::new(),
        }
    }

    /// Counts a call and logs its (key, value name, answer) the first, 10th, 100th, ... time.
    fn note(&self, func: &str, key: &str, value: Option<&str>, code: i32, answer: &str) {
        let mut st = self.lock();
        st.calls += 1;
        let calls = st.calls;
        let n = {
            let c = st.seen.entry((folded(key), value.map(folded), code)).or_insert(0);
            *c += 1;
            *c
        };
        let what = match value {
            Some(v) => format!("{key} value {v:?}"),
            None => key.to_string(),
        };
        let line = if n == 1 {
            format!("nativ64: registry {func} {what}: {answer} (registry call {calls})")
        } else if n.checked_ilog10().is_some_and(|e| 10u64.pow(e) == n) {
            format!("nativ64: registry {func} {what}: {answer}, {n} times")
        } else {
            return;
        };
        if self.echo {
            eprintln!("{line}");
        } else {
            st.lines.push(line);
        }
    }

    /// How a key is named in the log: its place, or the handle when it is not a key.
    fn shown(key: usize, base: Option<&Place>, sub: Option<&str>) -> String {
        let mut s = match base {
            Some(b) => b.shown(),
            None => format!("handle {key:#x}"),
        };
        if let Some(sub) = sub.filter(|s| !s.is_empty()) {
            s.push('\\');
            s.push_str(sub);
        }
        s
    }

    /// The answer text for a found `REG_DWORD`.
    fn found(&self, v: u32, code: i32) -> String {
        let what = match code {
            ERROR_SUCCESS => "found",
            ERROR_MORE_DATA => "found, buffer too small",
            ERROR_INVALID_PARAMETER => "found, invalid parameter",
            ERROR_UNSUPPORTED_TYPE => "found, not of a type asked for",
            _ => "found, failed",
        };
        format!("{what}, REG_DWORD {v:#x} ({v}){}", self.from_switch())
    }

    /// `RegOpenKeyW`: a NULL or empty subkey gives back the same handle.
    ///
    /// # Safety
    /// Pointers are NULL or valid as Win32 defines them.
    pub unsafe fn open_key(&self, key: usize, subkey: *const u16, result: *mut usize) -> i32 {
        self.open_key_as("RegOpenKeyW", key, subkey, result)
    }

    /// `RegOpenKeyW` or `RegOpenKeyExW` (`func`, named in the log): the same answer, the
    /// options and access rights of the second are not looked at (nothing can be written).
    ///
    /// # Safety
    /// Pointers are NULL or valid as Win32 defines them.
    pub unsafe fn open_key_as(&self, func: &str, key: usize, subkey: *const u16,
                              result: *mut usize) -> i32 {
        let sub = wide(subkey);
        let base = self.place(key);
        let shown = Self::shown(key, base.as_ref(), sub.as_deref());
        let (code, answer) = if result.is_null() {
            (ERROR_INVALID_PARAMETER, "invalid parameter (no result pointer)".to_string())
        } else {
            match base {
                None => (ERROR_INVALID_HANDLE, "invalid handle".to_string()),
                Some(_) if sub.as_deref().is_none_or(str::is_empty) => {
                    *result = key;
                    (ERROR_SUCCESS, "opened (the same handle)".to_string())
                }
                Some(b) => match b.below(sub.as_deref()).filter(|p| self.exists(p)) {
                    Some(p) => {
                        let h = {
                            let mut st = self.lock();
                            let h = FIRST_KEY_HANDLE + 4 * st.opened;
                            st.opened += 1;
                            st.open.insert(h, p);
                            h
                        };
                        *result = h;
                        (ERROR_SUCCESS, format!("opened{}", self.from_switch()))
                    }
                    None => (ERROR_FILE_NOT_FOUND, "not found".to_string()),
                },
            }
        };
        self.note(func, &shown, None, code, &answer);
        code
    }

    /// `RegCloseKey`: closing a root is a no-op.
    pub fn close_key(&self, key: usize) -> i32 {
        if is_root(key) || self.lock().open.remove(&key).is_some() {
            ERROR_SUCCESS
        } else {
            ERROR_INVALID_HANDLE
        }
    }

    /// `RegQueryValueExW`. A missing value writes no out-parameter.
    ///
    /// # Safety
    /// Pointers are NULL or valid as Win32 defines them (`data` holds `*size` bytes).
    pub unsafe fn query_value(&self, key: usize, name: *const u16, reserved: *mut u32,
                              ty: *mut u32, data: *mut u8, size: *mut u32) -> i32 {
        let name = wide(name).unwrap_or_default();
        let base = self.place(key);
        let shown = Self::shown(key, base.as_ref(), None);
        let (code, answer) = match base.as_ref().map(|b| self.dword(b, &name)) {
            None => (ERROR_INVALID_HANDLE, "invalid handle".to_string()),
            Some(None) => (ERROR_FILE_NOT_FOUND, "not found".to_string()),
            Some(Some(v)) => {
                let code = if reserved.is_null() {
                    give_dword(v, ty, data, size)
                } else {
                    ERROR_INVALID_PARAMETER
                };
                (code, self.found(v, code))
            }
        };
        self.note("RegQueryValueExW", &shown, Some(&name), code, &answer);
        code
    }

    /// `RegGetValueW`: the value `name` of the key `subkey` below `key`. A missing value writes
    /// no out-parameter (before the flags are looked at).
    ///
    /// # Safety
    /// Pointers are NULL or valid as Win32 defines them (`data` holds `*size` bytes).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn get_value(&self, key: usize, subkey: *const u16, name: *const u16, flags: u32,
                            ty: *mut u32, data: *mut c_void, size: *mut u32) -> i32 {
        let sub = wide(subkey);
        let name = wide(name).unwrap_or_default();
        let base = self.place(key);
        let shown = Self::shown(key, base.as_ref(), sub.as_deref());
        let (code, answer) = match base.as_ref() {
            None => (ERROR_INVALID_HANDLE, "invalid handle".to_string()),
            Some(b) => match b.below(sub.as_deref()).and_then(|p| self.dword(&p, &name)) {
                None => (ERROR_FILE_NOT_FOUND, "not found".to_string()),
                Some(v) => {
                    let data = data.cast::<u8>();
                    let room = if size.is_null() { 0 } else { size.read_unaligned() };
                    let code = if flags & RRF_RT_ANY == 0 || (!data.is_null() && size.is_null()) {
                        ERROR_INVALID_PARAMETER
                    } else if flags & RRF_RT_REG_DWORD == 0 {
                        ERROR_UNSUPPORTED_TYPE
                    } else {
                        give_dword(v, ty, data, size)
                    };
                    if code != ERROR_SUCCESS && flags & RRF_ZEROONFAILURE != 0 && !data.is_null()
                        && !size.is_null()
                    {
                        std::ptr::write_bytes(data, 0, room as usize);
                    }
                    (code, self.found(v, code))
                }
            },
        };
        self.note("RegGetValueW", &shown, Some(&name), code, &answer);
        code
    }

    #[cfg(test)]
    fn lines(&self) -> Vec<String> {
        self.lock().lines.clone()
    }

    #[cfg(test)]
    fn calls(&self) -> u64 {
        self.lock().calls
    }
}

/// Answers a `REG_DWORD` through a query's out-parameters: the type, then the size (the room
/// there was in, 4 out), then the data when there is room for it.
unsafe fn give_dword(v: u32, ty: *mut u32, data: *mut u8, size: *mut u32) -> i32 {
    if !data.is_null() && size.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    if !ty.is_null() {
        ty.write_unaligned(REG_DWORD);
    }
    if size.is_null() {
        return ERROR_SUCCESS;
    }
    let room = size.read_unaligned();
    size.write_unaligned(4);
    if data.is_null() {
        return ERROR_SUCCESS;
    }
    if room < 4 {
        return ERROR_MORE_DATA;
    }
    data.cast::<u32>().write_unaligned(v);
    ERROR_SUCCESS
}

/// The registry the title's calls reach. A value of the switch `nativ64-run` would have refused
/// answers as unset.
static REGISTRY: LazyLock<Registry> = LazyLock::new(|| {
    let console = match console_mode_from_env() {
        Ok(m) => m.clone(),
        Err(e) => {
            eprintln!("nativ64: {e}; ConsoleMode left missing");
            None
        }
    };
    Registry::new(console, true)
});

unsafe fn ansi_name(ptr: *const u8) -> Option<Vec<u16>> {
    if ptr.is_null() { return None; }
    let bytes = std::ffi::CStr::from_ptr(ptr.cast()).to_bytes();
    Some(bytes.iter().map(|&b| u16::from(b)).chain([0]).collect())
}

fn child_of(key: usize) -> Result<Option<&'static str>, i32> {
    let place = REGISTRY.place(key).ok_or(ERROR_INVALID_HANDLE)?;
    if REGISTRY.console.is_some() && place.root & 0xffff_ffff == HKEY_LOCAL_MACHINE {
        Ok(OEM_KEY.get(place.path.len()).copied())
    } else { Ok(None) }
}

win32! {
    module "api-ms-win-core-registry" => "advapi32";
    Native fn RegOpenKeyExA(key: usize, sub: *const u8, options: u32, sam: u32, result: *mut usize) -> i32 {
        let w = ansi_name(sub);
        RegOpenKeyExW(key, w.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()), options, sam, result)
    }
    Native fn RegGetValueA(key: usize, sub: *const u8, name: *const u8, flags: u32,
                           ty: *mut u32, data: *mut c_void, size: *mut u32) -> i32 {
        let sub = ansi_name(sub); let name = ansi_name(name);
        RegGetValueW(key,sub.as_ref().map_or(std::ptr::null(), |s|s.as_ptr()),
                     name.as_ref().map_or(std::ptr::null(), |s|s.as_ptr()),flags,ty,data,size)
    }
    Native fn RegEnumKeyExA(key: usize, index: u32, name: *mut u8, len: *mut u32, reserved: usize,
                           class: *mut u8, class_len: *mut u32, time: *mut u64) -> i32 {
        if reserved != 0 || name.is_null() || len.is_null() || (!class.is_null() && class_len.is_null()) {
            return ERROR_INVALID_PARAMETER;
        }
        let child = match child_of(key) {
            Err(e) => return e, Ok(Some(s)) if index == 0 => s, _ => return 259,
        };
        if *len <= child.len() as u32 { return ERROR_MORE_DATA; }
        std::ptr::copy_nonoverlapping(child.as_ptr(),name,child.len());
        *name.add(child.len()) = 0;
        *len = child.len() as u32;
        if !class_len.is_null() {
            if !class.is_null() && *class_len != 0 { *class = 0; }
            *class_len = 0;
        }
        if !time.is_null() { time.write_unaligned(0); }
        ERROR_SUCCESS
    }
    Native fn RegQueryInfoKeyA(key: usize, class: *mut u8, class_len: *mut u32, reserved: usize,
                           subkeys: *mut u32, longest: *mut u32, longest_class: *mut u32,
                           values: *mut u32, value_len: *mut u32, data_len: *mut u32,
                           security: *mut u32, time: *mut u64) -> i32 {
        if reserved != 0 || (!class.is_null() && class_len.is_null()) { return ERROR_INVALID_PARAMETER; }
        let child = match child_of(key) { Ok(c) => c, Err(e) => return e };
        let Some(place) = REGISTRY.place(key) else { return ERROR_INVALID_HANDLE; };
        let has_value = REGISTRY.dword(&place,CONSOLE_MODE_NAME).is_some();
        if !class.is_null() && *class_len != 0 { *class = 0; }
        for (ptr,v) in [(class_len,0), (subkeys,u32::from(child.is_some())),
            (longest,child.map_or(0, |s|s.len() as u32)), (longest_class,0), (values,u32::from(has_value)),
            (value_len,if has_value { CONSOLE_MODE_NAME.len() as u32 } else { 0 }),
            (data_len,if has_value { 4 } else { 0 }), (security,0)] {
            if !ptr.is_null() { ptr.write_unaligned(v); }
        }
        if !time.is_null() { time.write_unaligned(0); }
        ERROR_SUCCESS
    }
    Native fn RegOpenKeyW(key: usize, subkey: *const u16, result: *mut usize) -> i32 {
        REGISTRY.open_key(key, subkey, result)
    }
    Native fn RegOpenKeyExW(key: usize, subkey: *const u16, _options: u32, _sam: u32,
                            result: *mut usize) -> i32 {
        REGISTRY.open_key_as("RegOpenKeyExW", key, subkey, result)
    }
    Native fn RegCloseKey(key: usize) -> i32 {
        REGISTRY.close_key(key)
    }
    Native fn RegQueryValueExW(key: usize, name: *const u16, reserved: *mut u32, ty: *mut u32,
                               data: *mut u8, size: *mut u32) -> i32 {
        REGISTRY.query_value(key, name, reserved, ty, data, size)
    }
    Native fn RegGetValueW(key: usize, subkey: *const u16, name: *const u16, flags: u32,
                           ty: *mut u32, data: *mut c_void, size: *mut u32) -> i32 {
        REGISTRY.get_value(key, subkey, name, flags, ty, data, size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::{null, null_mut};

    fn w(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }
    const HKLM: usize = 0xFFFF_FFFF_8000_0002;
    const HKCU: usize = 0xFFFF_FFFF_8000_0001;
    const OEM: &str = "Software\\Microsoft\\Windows NT\\CurrentVersion\\OEM";
    const ROOTS: [usize; 4] = [
        0xFFFF_FFFF_8000_0000,
        0xFFFF_FFFF_8000_0001,
        0xFFFF_FFFF_8000_0002,
        0xFFFF_FFFF_8000_0003,
    ];

    /// The registry with the switch unset: what the exports answer without `NATIV64_CONSOLE_MODE`.
    fn plain() -> Registry {
        Registry::new(None, false)
    }

    fn switched(word: &str) -> Registry {
        Registry::new(parse_console_mode(Some(word)).unwrap(), false)
    }

    #[test]
    fn ansi_queries_see_only_guest_keys() {
        let mut key=0; let mut count=99;
        unsafe {
            assert_eq!(RegOpenKeyExA(HKCU,null(),0,0,&mut key),0);
            assert_eq!(key,HKCU);
            assert_eq!(RegQueryInfoKeyA(key,null_mut(),null_mut(),0,&mut count,null_mut(),null_mut(),
                null_mut(),null_mut(),null_mut(),null_mut(),null_mut()),0);
            assert_eq!(count,0);
            let mut name = [0u8;32]; let mut len=32;
            assert_eq!(RegEnumKeyExA(key,0,name.as_mut_ptr(),&mut len,0,null_mut(),null_mut(),null_mut()),259);
            assert_eq!(RegGetValueA(key,null(),c"Missing".as_ptr().cast(),0,null_mut(),null_mut(),null_mut()),2);
        }
    }

    #[test]
    fn registered_both_names() {
        for n in [
            "RegOpenKeyW",
            "RegOpenKeyExW",
            "RegCloseKey",
            "RegQueryValueExW",
            "RegGetValueW",
        ] {
            assert!(crate::lookup("ADVAPI32.dll", n).is_some(), "{n}");
            assert!(
                crate::lookup("api-ms-win-core-registry-l1-1-0.dll", n).is_some(),
                "{n}"
            );
        }
    }

    #[test]
    fn the_ex_open_answers_as_the_plain_one_and_is_named_in_the_log() {
        let r = plain();
        let s = switched("series-x");
        unsafe {
            let mut k = 0usize;
            assert_eq!(
                r.open_key_as("RegOpenKeyExW", HKLM, w(OEM).as_ptr(), &mut k),
                ERROR_FILE_NOT_FOUND
            );
            assert_eq!(k, 0);
            assert_eq!(s.open_key_as("RegOpenKeyExW", HKLM, w(OEM).as_ptr(), &mut k), 0);
            assert_eq!(k, FIRST_KEY_HANDLE);
            assert_eq!(s.close_key(k), 0);
        }
        assert!(r.lines()[0].starts_with("nativ64: registry RegOpenKeyExW HKLM\\Software"));
        assert!(r.lines()[0].contains("not found"));
    }

    #[test]
    fn roots_are_empty() {
        let r = plain();
        unsafe {
            let mut k = 0usize;
            assert_eq!(
                r.open_key(HKLM, w("Software\\X").as_ptr(), &mut k),
                ERROR_FILE_NOT_FOUND
            );
            assert_eq!(k, 0);
            assert_eq!(r.open_key(HKLM, null(), &mut k), 0);
            assert_eq!(k, HKLM);
            assert_eq!(r.open_key(HKLM, w("").as_ptr(), &mut k), 0);
            assert_eq!(r.close_key(k), 0);
            let n = w("V");
            assert_eq!(
                r.query_value(HKLM, n.as_ptr(), null_mut(), null_mut(), null_mut(), null_mut()),
                ERROR_FILE_NOT_FOUND
            );
            assert_eq!(
                r.get_value(HKLM, w("S").as_ptr(), n.as_ptr(), 0, null_mut(), null_mut(),
                            null_mut()),
                ERROR_FILE_NOT_FOUND
            );
        }
    }

    /// What each entry point answered before the console switch existed: every subkey and
    /// value is missing (the ConsoleMode key included), no out-parameter is written, and only
    /// the four sign-extended roots are keys.
    #[test]
    fn default_answers_of_every_entry_point() {
        let r = plain();
        unsafe {
            for root in ROOTS {
                for sub in [OEM, "SOFTWARE\\microsoft", "Software", "X\\Y"] {
                    let mut k = 0x55usize;
                    assert_eq!(r.open_key(root, w(sub).as_ptr(), &mut k), ERROR_FILE_NOT_FOUND);
                    assert_eq!(k, 0x55, "{sub}");
                }
                let mut k = 0usize;
                assert_eq!(r.open_key(root, null(), &mut k), ERROR_SUCCESS);
                assert_eq!(k, root);
                assert_eq!(r.close_key(root), ERROR_SUCCESS);
                for name in [Some("ConsoleMode"), Some("consolemode"), Some(""), None] {
                    let n = name.map(w);
                    let np = n.as_ref().map_or(null(), |n| n.as_ptr());
                    let (mut ty, mut data, mut size) = (0xAAu32, [0xEEu8; 8], 8u32);
                    assert_eq!(
                        r.query_value(root, np, null_mut(), &mut ty, data.as_mut_ptr(), &mut size),
                        ERROR_FILE_NOT_FOUND
                    );
                    assert_eq!((ty, data, size), (0xAA, [0xEE; 8], 8));
                    for sub in [Some(OEM), Some(""), None] {
                        let s = sub.map(w);
                        let sp = s.as_ref().map_or(null(), |s| s.as_ptr());
                        for flags in [0u32, 0x10, 0x18, 0xFFFF] {
                            let (mut ty, mut data, mut size) = (0xAAu32, [0xEEu8; 8], 8u32);
                            assert_eq!(
                                r.get_value(root, sp, np, flags, &mut ty,
                                            data.as_mut_ptr().cast(), &mut size),
                                ERROR_FILE_NOT_FOUND
                            );
                            assert_eq!((ty, data, size), (0xAA, [0xEE; 8], 8));
                        }
                    }
                }
            }
            // Zero-extended roots and other values are not keys.
            for bad in [0x8000_0002usize, 0xFFFF_FFFF_8000_0004, FIRST_KEY_HANDLE, 4] {
                let mut k = 0x55usize;
                assert_eq!(r.open_key(bad, w(OEM).as_ptr(), &mut k), ERROR_INVALID_HANDLE);
                assert_eq!(r.open_key(bad, null(), &mut k), ERROR_INVALID_HANDLE);
                assert_eq!(k, 0x55);
                assert_eq!(r.close_key(bad), ERROR_INVALID_HANDLE);
                let n = w("ConsoleMode");
                let (mut ty, mut size) = (0xAAu32, 8u32);
                assert_eq!(
                    r.query_value(bad, n.as_ptr(), null_mut(), &mut ty, null_mut(), &mut size),
                    ERROR_INVALID_HANDLE
                );
                assert_eq!(
                    r.get_value(bad, w(OEM).as_ptr(), n.as_ptr(), 0x10, &mut ty, null_mut(),
                                &mut size),
                    ERROR_INVALID_HANDLE
                );
                assert_eq!((ty, size), (0xAA, 8));
            }
            // A NULL result pointer is refused before the key is looked at.
            assert_eq!(r.open_key(0x1234, w(OEM).as_ptr(), null_mut()), ERROR_INVALID_PARAMETER);
        }
    }

    #[test]
    fn errors() {
        let r = plain();
        unsafe {
            let mut k = 0usize;
            assert_eq!(r.open_key(HKLM, null(), null_mut()), ERROR_INVALID_PARAMETER);
            assert_eq!(r.open_key(0x1234, null(), &mut k), ERROR_INVALID_HANDLE);
            assert_eq!(r.close_key(0x1234), ERROR_INVALID_HANDLE);
            assert_eq!(r.close_key(0), ERROR_INVALID_HANDLE);
            assert_eq!(
                r.query_value(0x1234, null(), null_mut(), null_mut(), null_mut(), null_mut()),
                ERROR_INVALID_HANDLE
            );
        }
    }

    #[test]
    fn switch_words() {
        let v = |s: &str| parse_console_mode(Some(s)).map(|m| m.map(|m| m.value));
        assert_eq!(parse_console_mode(None), Ok(None));
        assert_eq!(v(""), Ok(None));
        assert_eq!(v("  "), Ok(None));
        assert_eq!(v("series-x"), Ok(Some(0x64)));
        assert_eq!(v("Series-X"), Ok(Some(0x64)));
        assert_eq!(v(" series-s\n"), Ok(Some(0x60)));
        assert_eq!(v("0x64"), Ok(Some(100)));
        assert_eq!(v("0X60"), Ok(Some(0x60)));
        assert_eq!(v("100"), Ok(Some(100)));
        assert_eq!(v("0"), Ok(Some(0)));
        assert_eq!(v("0xffffffff"), Ok(Some(u32::MAX)));
        assert_eq!(parse_console_mode(Some("series-s")).unwrap().unwrap().word, "series-s");
        for bad in ["series-z", "seriesx", "x", "0x", "0x+5", "+5", "-1", "4294967296",
                    "0x100000000", "1e3", "0x64 1", "pc"] {
            let e = v(bad).unwrap_err();
            assert!(e.starts_with("NATIV64_CONSOLE_MODE=") && e.contains(&format!("{bad:?}")),
                    "{e}");
            assert!(e.contains("series-x, series-s"), "{e}");
        }
    }

    /// Reads ConsoleMode through `RegQueryValueExW` with room for 4 bytes.
    unsafe fn read(r: &Registry, key: usize, name: &str) -> (i32, u32, u32, u32) {
        let (mut ty, mut data, mut size) = (0xAAu32, 0xEEEE_EEEEu32, 4u32);
        let code = r.query_value(key, w(name).as_ptr(), null_mut(), &mut ty,
                                 (&raw mut data).cast(), &mut size);
        (code, ty, data, size)
    }

    #[test]
    fn switch_opens_the_key_from_the_root_and_step_by_step() {
        for (word, value) in [("series-x", 0x64), ("series-s", 0x60), ("0x1234", 0x1234)] {
            let r = switched(word);
            unsafe {
                let mut k = 0usize;
                assert_eq!(r.open_key(HKLM, w(OEM).as_ptr(), &mut k), ERROR_SUCCESS);
                assert!(k != 0 && !is_root(k) && k % 4 == 0 && k <= u32::MAX as usize, "{k:#x}");
                assert_eq!(read(&r, k, "ConsoleMode"), (ERROR_SUCCESS, REG_DWORD, value, 4));
                // Names without case.
                let mut k2 = 0usize;
                let shouted = "SOFTWARE\\microsoft\\WINDOWS nt\\currentversion\\oem";
                assert_eq!(r.open_key(HKLM, w(shouted).as_ptr(), &mut k2), ERROR_SUCCESS);
                assert_ne!(k2, k);
                assert_eq!(read(&r, k2, "CONSOLEMODE"), (ERROR_SUCCESS, REG_DWORD, value, 4));
                // Level by level, relative to keys opened before.
                let (mut a, mut b, mut c) = (0usize, 0usize, 0usize);
                assert_eq!(r.open_key(HKLM, w("Software").as_ptr(), &mut a), ERROR_SUCCESS);
                assert_eq!(r.open_key(a, w("Microsoft\\Windows NT").as_ptr(), &mut b), 0);
                assert_eq!(r.open_key(b, w("CurrentVersion\\OEM").as_ptr(), &mut c), 0);
                assert_eq!(read(&r, c, "ConsoleMode"), (ERROR_SUCCESS, REG_DWORD, value, 4));
                // The path's keys hold no value; HKLM itself neither.
                for key in [HKLM, a, b] {
                    assert_eq!(read(&r, key, "ConsoleMode"), (ERROR_FILE_NOT_FOUND, 0xAA,
                                                              0xEEEE_EEEE, 4));
                }
                // NULL or empty subkey: the same handle.
                let mut same = 0usize;
                assert_eq!(r.open_key(c, null(), &mut same), ERROR_SUCCESS);
                assert_eq!(same, c);
                assert_eq!(r.open_key(c, w("").as_ptr(), &mut same), ERROR_SUCCESS);
                assert_eq!(same, c);
                // Nothing else exists.
                for (root, sub) in [(HKLM, "Software\\Other"), (HKLM, &format!("{OEM}\\Sub")),
                                    (HKLM, "\\Software"), (HKLM, "Software\\"),
                                    (HKLM, "Software\\\\Microsoft"), (HKCU, OEM),
                                    (c, "OEM"), (a, OEM)] {
                    let mut x = 0x55usize;
                    assert_eq!(r.open_key(root, w(sub).as_ptr(), &mut x), ERROR_FILE_NOT_FOUND,
                               "{sub}");
                    assert_eq!(x, 0x55);
                }
                // Closing: once, then the handle is gone.
                for key in [k, k2, a, b] {
                    assert_eq!(r.close_key(key), ERROR_SUCCESS);
                }
                assert_eq!(r.close_key(k), ERROR_INVALID_HANDLE);
                assert_eq!(read(&r, k, "ConsoleMode").0, ERROR_INVALID_HANDLE);
                let mut x = 0usize;
                assert_eq!(r.open_key(a, w("Microsoft").as_ptr(), &mut x), ERROR_INVALID_HANDLE);
                // A key opened from a key since closed stays open.
                assert_eq!(read(&r, c, "ConsoleMode").0, ERROR_SUCCESS);
                assert_eq!(r.close_key(c), ERROR_SUCCESS);
                assert_eq!(r.close_key(HKLM), ERROR_SUCCESS);
            }
        }
    }

    #[test]
    fn switch_query_value_call_shapes() {
        let r = switched("series-x");
        unsafe {
            let mut k = 0usize;
            assert_eq!(r.open_key(HKLM, w(OEM).as_ptr(), &mut k), ERROR_SUCCESS);
            let n = w("ConsoleMode");
            let q = |ty: *mut u32, data: *mut u8, size: *mut u32| {
                r.query_value(k, n.as_ptr(), null_mut(), ty, data, size)
            };
            // Room for more: 4 bytes written, the rest left, size 4.
            let (mut ty, mut data, mut size) = (0u32, [0xEEu8; 8], 8u32);
            assert_eq!(q(&mut ty, data.as_mut_ptr(), &mut size), ERROR_SUCCESS);
            assert_eq!((ty, size), (REG_DWORD, 4));
            assert_eq!(data, [0x64, 0, 0, 0, 0xEE, 0xEE, 0xEE, 0xEE]);
            // An unaligned buffer.
            let mut data = [0xEEu8; 8];
            let mut size = 4u32;
            assert_eq!(q(null_mut(), data.as_mut_ptr().add(1), &mut size), ERROR_SUCCESS);
            assert_eq!(data, [0xEE, 0x64, 0, 0, 0, 0xEE, 0xEE, 0xEE]);
            // NULL data: the size (and type) asked for.
            let (mut ty, mut size) = (0u32, 0u32);
            assert_eq!(q(&mut ty, null_mut(), &mut size), ERROR_SUCCESS);
            assert_eq!((ty, size), (REG_DWORD, 4));
            // Only the type; nothing at all.
            let mut ty = 0u32;
            assert_eq!(q(&mut ty, null_mut(), null_mut()), ERROR_SUCCESS);
            assert_eq!(ty, REG_DWORD);
            assert_eq!(q(null_mut(), null_mut(), null_mut()), ERROR_SUCCESS);
            // Too small: more data, the size needed, the buffer left.
            for room in [0u32, 1, 3] {
                let (mut ty, mut data, mut size) = (0u32, [0xEEu8; 4], room);
                assert_eq!(q(&mut ty, data.as_mut_ptr(), &mut size), ERROR_MORE_DATA);
                assert_eq!((ty, data, size), (REG_DWORD, [0xEE; 4], 4));
            }
            // Data without a size, or a reserved pointer: refused, nothing written.
            let (mut ty, mut data) = (0xAAu32, [0xEEu8; 4]);
            assert_eq!(q(&mut ty, data.as_mut_ptr(), null_mut()), ERROR_INVALID_PARAMETER);
            assert_eq!((ty, data), (0xAA, [0xEE; 4]));
            let (mut reserved, mut size) = (0u32, 4u32);
            assert_eq!(
                r.query_value(k, n.as_ptr(), &mut reserved, &mut ty, data.as_mut_ptr(), &mut size),
                ERROR_INVALID_PARAMETER
            );
            assert_eq!((ty, data, size), (0xAA, [0xEE; 4], 4));
            // Other names, the default value: missing, nothing written.
            for name in [Some("ConsoleModeX"), Some("Console"), Some(""), None] {
                let nm = name.map(w);
                let np = nm.as_ref().map_or(null(), |n| n.as_ptr());
                let (mut ty, mut data, mut size) = (0xAAu32, [0xEEu8; 4], 4u32);
                assert_eq!(r.query_value(k, np, null_mut(), &mut ty, data.as_mut_ptr(),
                                         &mut size),
                           ERROR_FILE_NOT_FOUND);
                assert_eq!((ty, data, size), (0xAA, [0xEE; 4], 4));
            }
        }
    }

    #[test]
    fn switch_get_value_call_shapes() {
        let r = switched("series-s");
        unsafe {
            let n = w("consolemode");
            let oem = w(OEM);
            let get = |key: usize, sub: *const u16, flags: u32, ty: *mut u32, data: *mut u8,
                       size: *mut u32| r.get_value(key, sub, n.as_ptr(), flags, ty, data.cast(),
                                                   size);
            // From the root with the path; RRF_RT_REG_DWORD, RRF_RT_DWORD, RRF_RT_ANY.
            for flags in [0x10u32, 0x18, 0xFFFF, 0x10 | 0x1000_0000] {
                let (mut ty, mut data, mut size) = (0u32, 0u32, 4u32);
                assert_eq!(get(HKLM, oem.as_ptr(), flags, &mut ty, (&raw mut data).cast(),
                               &mut size), ERROR_SUCCESS, "{flags:#x}");
                assert_eq!((ty, data, size), (REG_DWORD, 0x60, 4));
            }
            // From an opened key, with a NULL, an empty or a relative subkey.
            let (mut sw, mut oemk) = (0usize, 0usize);
            assert_eq!(r.open_key(HKLM, w("software").as_ptr(), &mut sw), ERROR_SUCCESS);
            assert_eq!(r.open_key(HKLM, oem.as_ptr(), &mut oemk), ERROR_SUCCESS);
            let rest = w("Microsoft\\Windows NT\\CurrentVersion\\OEM");
            for (key, sub) in [(oemk, null()), (oemk, w("").as_ptr()), (sw, rest.as_ptr())] {
                let mut data = 0u32;
                let mut size = 4u32;
                assert_eq!(get(key, sub, 0x10, null_mut(), (&raw mut data).cast(), &mut size),
                           ERROR_SUCCESS);
                assert_eq!((data, size), (0x60, 4));
            }
            // The size asked for.
            let (mut ty, mut size) = (0u32, 0u32);
            assert_eq!(get(oemk, null(), 0x10, &mut ty, null_mut(), &mut size), ERROR_SUCCESS);
            assert_eq!((ty, size), (REG_DWORD, 4));
            // Too small; with RRF_ZEROONFAILURE the buffer is zeroed.
            let (mut data, mut size) = ([0xEEu8; 4], 2u32);
            assert_eq!(get(oemk, null(), 0x10, null_mut(), data.as_mut_ptr(), &mut size),
                       ERROR_MORE_DATA);
            assert_eq!((data, size), ([0xEE; 4], 4));
            let (mut data, mut size) = ([0xEEu8; 4], 2u32);
            assert_eq!(get(oemk, null(), 0x10 | RRF_ZEROONFAILURE, null_mut(), data.as_mut_ptr(),
                           &mut size), ERROR_MORE_DATA);
            assert_eq!((data, size), ([0, 0, 0xEE, 0xEE], 4));
            // No type asked for, data without a size: refused.
            let (mut ty, mut data, mut size) = (0xAAu32, [0xEEu8; 4], 4u32);
            assert_eq!(get(oemk, null(), 0, &mut ty, data.as_mut_ptr(), &mut size),
                       ERROR_INVALID_PARAMETER);
            assert_eq!(get(oemk, null(), 0x10, &mut ty, data.as_mut_ptr(), null_mut()),
                       ERROR_INVALID_PARAMETER);
            assert_eq!((ty, data, size), (0xAA, [0xEE; 4], 4));
            // Only other types asked for (REG_SZ, REG_QWORD).
            for flags in [0x2u32, 0x40] {
                assert_eq!(get(oemk, null(), flags, &mut ty, data.as_mut_ptr(), &mut size),
                           ERROR_UNSUPPORTED_TYPE);
                assert_eq!((ty, data, size), (0xAA, [0xEE; 4], 4));
            }
            // Missing keys and values.
            assert_eq!(get(HKLM, null(), 0x10, &mut ty, data.as_mut_ptr(), &mut size),
                       ERROR_FILE_NOT_FOUND);
            assert_eq!(get(HKCU, oem.as_ptr(), 0x10, &mut ty, data.as_mut_ptr(), &mut size),
                       ERROR_FILE_NOT_FOUND);
            assert_eq!(get(oemk, w("Sub").as_ptr(), 0x10, &mut ty, data.as_mut_ptr(), &mut size),
                       ERROR_FILE_NOT_FOUND);
            assert_eq!(
                r.get_value(oemk, null(), w("Other").as_ptr(), 0x10, &mut ty,
                            data.as_mut_ptr().cast(), &mut size),
                ERROR_FILE_NOT_FOUND
            );
            assert_eq!((ty, data, size), (0xAA, [0xEE; 4], 4));
            assert_eq!(r.close_key(oemk), ERROR_SUCCESS);
            assert_eq!(get(oemk, null(), 0x10, &mut ty, data.as_mut_ptr(), &mut size),
                       ERROR_INVALID_HANDLE);
        }
    }

    #[test]
    fn log_lines() {
        let r = plain();
        unsafe {
            let mut k = 0usize;
            r.open_key(HKLM, w(OEM).as_ptr(), &mut k);
            r.open_key(HKLM, w(&OEM.to_uppercase()).as_ptr(), &mut k);
            for _ in 0..10 {
                read(&r, HKLM, "ConsoleMode");
            }
            r.close_key(HKLM);
            assert_eq!(r.calls(), 12);
            assert_eq!(r.lines(), [
                "nativ64: registry RegOpenKeyW HKLM\\Software\\Microsoft\\Windows NT\\\
                 CurrentVersion\\OEM: not found (registry call 1)",
                "nativ64: registry RegQueryValueExW HKLM value \"ConsoleMode\": not found \
                 (registry call 3)",
                "nativ64: registry RegQueryValueExW HKLM value \"ConsoleMode\": not found, \
                 10 times",
            ]);
        }
        let r = switched("series-x");
        unsafe {
            let mut k = 0usize;
            r.open_key(HKLM, w(OEM).as_ptr(), &mut k);
            read(&r, k, "ConsoleMode");
            read(&r, k, "consolemode");
            let mut size = 0u32;
            r.query_value(k, w("ConsoleMode").as_ptr(), null_mut(), null_mut(), null_mut(),
                          &mut size);
            let mut data = [0u8; 2];
            size = 2;
            r.query_value(k, w("ConsoleMode").as_ptr(), null_mut(), null_mut(),
                          data.as_mut_ptr(), &mut size);
            r.get_value(0x1234, null(), w("ConsoleMode").as_ptr(), 0x10, null_mut(), null_mut(),
                        null_mut());
            assert_eq!(r.calls(), 6);
            let oem = "HKLM\\Software\\Microsoft\\Windows NT\\CurrentVersion\\OEM";
            assert_eq!(r.lines(), [
                format!("nativ64: registry RegOpenKeyW {oem}: opened, from \
                         NATIV64_CONSOLE_MODE=series-x (registry call 1)"),
                format!("nativ64: registry RegQueryValueExW {oem} value \"ConsoleMode\": found, \
                         REG_DWORD 0x64 (100), from NATIV64_CONSOLE_MODE=series-x \
                         (registry call 2)"),
                format!("nativ64: registry RegQueryValueExW {oem} value \"ConsoleMode\": found, \
                         buffer too small, REG_DWORD 0x64 (100), from \
                         NATIV64_CONSOLE_MODE=series-x (registry call 5)"),
                "nativ64: registry RegGetValueW handle 0x1234 value \"ConsoleMode\": invalid \
                 handle (registry call 6)".to_string(),
            ]);
        }
    }
}
