//! The title area of the game runtime (`XGameGetXboxTitleId`, `XLaunchNewGame`), served from
//! `QueryApiImpl`, and what the title, persistent local storage ([`crate::xpls`]) and store
//! ([`crate::xstore`]) areas share: the package's `MicrosoftGame.Config` and the switch that
//! turns the three areas off.
//!
//! The title id is the config's `<TitleId>` (hexadecimal). Launching another game is refused:
//! each call is logged loudly with its arguments (rate-limited), answers `E_NOTIMPL` (the
//! function returns nothing, so the title ignores it) and the title keeps running, where the
//! console would have ended the process; nativ64 never re-executes for it. With
//! `NATIV64_LAUNCH_NEW_GAME_EXIT=1` it ends the process at once, as the console does, with a
//! line naming the requested executable and arguments and exit code [`LAUNCH_EXIT_CODE`].
//!
//! `NATIV64_RUNTIME_AREAS=0` makes [`query_areas`] answer nothing, so `QueryApiImpl` refuses the
//! three areas as before (game saves are not affected).
//!
//! Interface ids and slot order come from another loader's tables; the meaning of each method
//! from the public GDK documentation; no code is shared. Each slot logs its first use.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;

use crate::com::Guid;
use crate::xasync::E_INVALIDARG;
use crate::xgameruntime::{new_object, table, Table, E_NOTIMPL, S_OK};

pub type HRESULT = i32;

pub const E_FAIL: HRESULT = 0x8000_4005u32 as i32;

/// The title area's API id.
pub const PROVIDER: Guid = Guid::new(
    0x973a_344e,
    0x24bf,
    0x4d0f,
    [0x84, 0x57, 0x56, 0xc5, 0x34, 0x89, 0x2b, 0x29],
);
/// The interface this title asks for.
pub const IID: Guid = Guid::new(
    0x2549_f142,
    0x6419,
    0x4a06,
    [0x97, 0xb5, 0x93, 0x1a, 0xab, 0x7c, 0x2f, 0x34],
);

// The switch.

/// Whether a `NATIV64_RUNTIME_AREAS` value leaves the areas on (anything but `0`).
pub fn areas_switch(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

/// The title, persistent local storage and store areas are served (read once).
pub fn runtime_areas_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = areas_switch(std::env::var("NATIV64_RUNTIME_AREAS").ok().as_deref());
        if !on {
            eprintln!(
                "nativ64: NATIV64_RUNTIME_AREAS=0: title, persistent local storage and store \
                 areas refused"
            );
        }
        on
    })
}

/// The objects of the three areas for `QueryApiImpl`; nothing when they are switched off.
pub fn query_areas(api: &Guid, iid: &Guid) -> Option<*mut c_void> {
    if !runtime_areas_on() {
        return None;
    }
    query(api, iid)
        .or_else(|| crate::xpls::query(api, iid))
        .or_else(|| crate::xstore::query(api, iid))
}

// First use.

/// One bit per slot: a run shows which methods the title calls.
pub(crate) struct FirstUse([AtomicU64; 2]);

impl FirstUse {
    pub(crate) const fn new() -> FirstUse {
        FirstUse([AtomicU64::new(0), AtomicU64::new(0)])
    }
    /// Logs `nativ64: <name> (slot N) first used` the first time `slot` is called.
    pub(crate) fn note(&self, slot: usize, name: &str) {
        let bit = 1u64 << (slot % 64);
        if self.0[slot / 64].fetch_or(bit, Ordering::Relaxed) & bit == 0 {
            eprintln!("nativ64: {name} (slot {slot}) first used");
        }
    }
}

// The package configuration.

/// What the areas read from `MicrosoftGame.Config`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TitleConfig {
    /// `<TitleId>`, hexadecimal.
    pub title_id: Option<u32>,
    /// `<StoreId>`: the game's product id in the store.
    pub store_id: Option<String>,
    /// `<Identity Name=...>`: the package name.
    pub identity_name: Option<String>,
    /// First executable listed by the package, as selected by the launcher.
    pub executable: Option<String>,
    /// `<PersistentLocalStorage><SizeMB>`.
    pub persistent_local_storage_mb: Option<u64>,
    /// `<VirtualMachine><XboxAnacondaTitleMemory>`: the memory mode on Series X
    /// (`Standard` or `Advanced`).
    pub series_x_memory: Option<String>,
    /// `<VirtualMachine><XboxLockhartTitleMemory>`: the same on Series S.
    pub series_s_memory: Option<String>,
    /// `<VirtualMachine><SMTEnabled>`: two logical processors per core.
    pub smt_enabled: Option<bool>,
}

fn decode_entities(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        rest = &rest[i..];
        let Some(end) = rest.find(';') else { break };
        let entity = &rest[1..end];
        let ch = match entity {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            _ => entity
                .strip_prefix("#x")
                .and_then(|h| u32::from_str_radix(h, 16).ok())
                .or_else(|| entity.strip_prefix('#').and_then(|d| d.parse().ok()))
                .and_then(char::from_u32),
        };
        match ch {
            Some(c) => {
                out.push(c);
                rest = &rest[end + 1..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// The end of a tag starting at `s` (after its `<`): the index of its `>`, quotes respected.
fn tag_end(s: &str) -> Option<usize> {
    let mut quote = None;
    for (i, c) in s.char_indices() {
        match (quote, c) {
            (None, '"' | '\'') => quote = Some(c),
            (Some(q), c) if c == q => quote = None,
            (None, '>') => return Some(i),
            _ => {}
        }
    }
    None
}

/// `name="value"` pairs of a start tag's text after its name.
fn attributes(mut s: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    loop {
        s = s.trim_start();
        let Some(eq) = s.find('=') else { return out };
        let name = s[..eq].trim().to_string();
        let after = s[eq + 1..].trim_start();
        let Some(q) = after.chars().next().filter(|c| *c == '"' || *c == '\'') else {
            return out;
        };
        let Some(end) = after[1..].find(q) else {
            return out;
        };
        out.push((name, decode_entities(&after[1..1 + end])));
        s = &after[end + 2..];
    }
}

/// The fields of a `MicrosoftGame.Config` text (a byte-order mark, comments, CDATA and
/// entities allowed; anything unreadable is left out).
pub fn parse_config(text: &str) -> TitleConfig {
    let mut rest = text.trim_start_matches('\u{feff}');
    let mut stack: Vec<String> = Vec::new();
    let mut texts: HashMap<String, String> = HashMap::new();
    let mut identity_name = None;
    let mut executable = None;
    let mut add_text = |stack: &[String], t: &str| {
        if !stack.is_empty() {
            texts.entry(stack.join("/")).or_default().push_str(t);
        }
    };
    while !rest.is_empty() {
        if let Some(r) = rest.strip_prefix("<!--") {
            rest = r.find("-->").map_or("", |i| &r[i + 3..]);
        } else if let Some(r) = rest.strip_prefix("<![CDATA[") {
            let end = r.find("]]>").unwrap_or(r.len());
            add_text(&stack, &r[..end]);
            rest = r.get(end + 3..).unwrap_or("");
        } else if let Some(r) = rest.strip_prefix('<') {
            let Some(end) = tag_end(r) else { break };
            let tag = &r[..end];
            rest = &r[end + 1..];
            if tag.starts_with('?') || tag.starts_with('!') {
                continue;
            }
            if let Some(name) = tag.strip_prefix('/') {
                let name = name.trim();
                if let Some(at) = stack.iter().rposition(|n| n == name) {
                    stack.truncate(at);
                }
                continue;
            }
            let closed = tag.ends_with('/');
            let tag = tag.trim_end_matches('/');
            let split = tag.find(char::is_whitespace).unwrap_or(tag.len());
            let (name, attrs) = tag.split_at(split);
            let path = if stack.is_empty() {
                name.to_string()
            } else {
                format!("{}/{name}", stack.join("/"))
            };
            if path == "Game/ExecutableList/Executable" && executable.is_none() {
                executable = attributes(attrs).into_iter().find(|(n, _)| n == "Name").map(|(_, v)| v);
            }
            if path == "Game/Identity" {
                identity_name = attributes(attrs)
                    .into_iter()
                    .find(|(n, _)| n == "Name")
                    .map(|(_, v)| v);
            }
            if !closed {
                stack.push(name.to_string());
            }
        } else {
            let end = rest.find('<').unwrap_or(rest.len());
            add_text(&stack, &decode_entities(&rest[..end]));
            rest = &rest[end..];
        }
    }
    let field = |path: &str| {
        texts
            .get(path)
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
    };
    TitleConfig {
        title_id: field("Game/TitleId").and_then(|t| {
            let hex = t.trim_start_matches("0x").trim_start_matches("0X");
            u32::from_str_radix(hex, 16).ok()
        }),
        store_id: field("Game/StoreId"),
        executable,
        identity_name: identity_name.filter(|n| !n.is_empty()),
        persistent_local_storage_mb: field("Game/PersistentLocalStorage/SizeMB")
            .and_then(|t| t.parse().ok()),
        series_x_memory: field("Game/VirtualMachine/XboxAnacondaTitleMemory"),
        series_s_memory: field("Game/VirtualMachine/XboxLockhartTitleMemory"),
        smt_enabled: field("Game/VirtualMachine/SMTEnabled").and_then(|t| {
            match t.to_ascii_lowercase().as_str() {
                "true" | "1" => Some(true),
                "false" | "0" => Some(false),
                _ => None,
            }
        }),
    }
}

/// Where the package's config is: `MicrosoftGame.Config` in the package directories (read
/// only), found by the file APIs' own read mapping.
fn config_path() -> PathBuf {
    crate::paths::map_read_path("MicrosoftGame.Config")
}

/// The package's config, read once (empty when there is none).
pub fn title_config() -> TitleConfig {
    #[cfg(test)]
    if let Some(c) = tests::config() {
        return c;
    }
    static CONFIG: OnceLock<TitleConfig> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let path = config_path();
            match std::fs::read(&path) {
                Ok(bytes) => {
                    let c = parse_config(&String::from_utf8_lossy(&bytes));
                    eprintln!(
                        "nativ64: title config {}: title id {}, store id {}, persistent local \
                         storage {}, memory mode Series X {} Series S {}, SMT {}",
                        path.display(),
                        c.title_id.map_or("none".into(), |t| format!("{t:08X}")),
                        c.store_id.as_deref().unwrap_or("none"),
                        c.persistent_local_storage_mb
                            .map_or("none".into(), |m| format!("{m} MB")),
                        c.series_x_memory.as_deref().unwrap_or("none"),
                        c.series_s_memory.as_deref().unwrap_or("none"),
                        c.smt_enabled.map_or("none".into(), |b| b.to_string()),
                    );
                    c
                }
                Err(e) => {
                    eprintln!("nativ64: title config {}: {e}", path.display());
                    TitleConfig::default()
                }
            }
        })
        .clone()
}

// The title object's methods.

type This = *mut c_void;

static USED: FirstUse = FirstUse::new();

/// `XGameGetXboxTitleId(out)`.
extern "win64" fn title_id(_: This, out: *mut u32) -> HRESULT {
    USED.note(3, "XGameGetXboxTitleId");
    if out.is_null() {
        return E_INVALIDARG;
    }
    match title_config().title_id {
        Some(id) => {
            // SAFETY: checked non-null; the title passes room for a u32.
            unsafe { out.write(id) };
            S_OK
        }
        None => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                eprintln!("nativ64: XGameGetXboxTitleId: no <TitleId> in the title config");
            }
            E_FAIL
        }
    }
}

fn text(s: *const c_char) -> String {
    if s.is_null() {
        return String::new();
    }
    // SAFETY: the title passes NULL or a NUL-terminated string.
    unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
}

/// The line for the `n`th `XLaunchNewGame` call (the console never returns from one).
fn launch_line(n: u64, exe: &str, args: &str, user: usize) -> String {
    format!(
        "nativ64: !!! XLaunchNewGame called (call {n}, thread {}): exe {exe:?} args {args:?} \
         user {user:#x}; the console would end the process here, ours returns E_NOTIMPL and the \
         title keeps running",
        // SAFETY: gettid takes no arguments and cannot fail.
        unsafe { libc::syscall(libc::SYS_gettid) }
    )
}

/// The exit code of a process ended by `XLaunchNewGame` (`NATIV64_LAUNCH_NEW_GAME_EXIT=1`):
/// one no other path of ours uses, so a run's exit line tells it apart.
pub const LAUNCH_EXIT_CODE: i32 = 75;

/// `NATIV64_LAUNCH_NEW_GAME_EXIT=1`: `XLaunchNewGame` ends the process as the console's does,
/// without relaunching anything (read once).
fn launch_exits() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("NATIV64_LAUNCH_NEW_GAME_EXIT").is_ok_and(|v| v.trim() == "1");
        if on {
            eprintln!(
                "nativ64: NATIV64_LAUNCH_NEW_GAME_EXIT=1: XLaunchNewGame ends the process with \
                 exit code {LAUNCH_EXIT_CODE} (nothing is relaunched)"
            );
        }
        on
    })
}

/// The last line before `XLaunchNewGame` ends the process.
fn launch_exit_line(exe: &str, args: &str) -> String {
    format!(
        "nativ64: XLaunchNewGame ends the process as the console does \
         (NATIV64_LAUNCH_NEW_GAME_EXIT=1): the title asked to launch exe {exe:?} with args \
         {args:?}, which is not relaunched; exit code {LAUNCH_EXIT_CODE}"
    )
}

/// Whether the `n`th call is logged: the first 16, then every power of two.
fn launch_logged(n: u64) -> bool {
    n <= 16 || n.is_power_of_two()
}

/// `XLaunchNewGame(exe, args, user)`: refused, the title keeps running. Each call is logged
/// loudly (rate-limited), since the console would have ended the process; with
/// `NATIV64_LAUNCH_NEW_GAME_EXIT=1` ours ends it too.
extern "win64" fn launch_new_game(
    _: This,
    exe: *const c_char,
    args: *const c_char,
    user: *const c_void,
) -> HRESULT {
    USED.note(4, "XLaunchNewGame");
    static CALLS: AtomicU64 = AtomicU64::new(0);
    let n = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    let (exe, args) = (text(exe), text(args));
    if launch_logged(n) {
        eprintln!("{}", launch_line(n, &exe, &args, user as usize));
    }
    if launch_exits() {
        use std::io::Write;
        eprintln!("{}", launch_exit_line(&exe, &args));
        let _ = std::io::stdout().flush();
        let _ = std::io::stderr().flush();
        // Ended at once, as `TerminateProcess` does: the console gives the title no exit
        // handlers here either, and the title's other threads are still running.
        // SAFETY: _exit only ends the process.
        unsafe { libc::_exit(LAUNCH_EXIT_CODE) }
    }
    E_NOTIMPL
}

const SLOTS: usize = 5;
static VTBL: Table<SLOTS> = table!(SLOTS;
    title_id,        // 3
    launch_new_game, // 4
);
static IIDS: [Guid; 1] = [IID];

/// The title object for `QueryApiImpl`.
pub fn query(api: &Guid, iid: &Guid) -> Option<*mut c_void> {
    (*api == PROVIDER && *iid == IID).then(|| new_object(&VTBL, &IIDS))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::com::{release, ComObject};
    use crate::xgameruntime::method;
    use std::cell::RefCell;

    thread_local! {
        static CONFIG: RefCell<Option<TitleConfig>> = const { RefCell::new(None) };
    }

    pub(crate) fn config() -> Option<TitleConfig> {
        CONFIG.with_borrow(|c| c.clone())
    }

    /// Makes `title_config` answer `c` on this thread until the guard drops.
    pub(crate) struct ConfigGuard;
    impl Drop for ConfigGuard {
        fn drop(&mut self) {
            CONFIG.set(None);
        }
    }
    pub(crate) fn use_config(c: TitleConfig) -> ConfigGuard {
        CONFIG.set(Some(c));
        ConfigGuard
    }

    /// The title's own config, as it is shipped.
    const SHIPPED: &str = "\u{feff}<?xml version=\"1.0\" encoding=\"utf-8\"?>\r\n\
        <Game configVersion=\"1\">\r\n  <MSAAppId>000000004060F900</MSAAppId>\r\n  \
        <TitleId>7952987A</TitleId>\r\n  <StoreId>9NL3WWNZLZZN</StoreId>\r\n  \
        <Identity Name=\"ContosoGames.ExampleTitle\" \
        Publisher=\"CN=3164F9C2-2C28-4832-BBE3-A642A4EF0054\" Version=\"1.0.2.1\" />\r\n  \
        <ExecutableList>\r\n    <Executable Name=\"sample.exe\" Id=\"Game\" />\r\n  \
        </ExecutableList>\r\n  <PersistentLocalStorage>\r\n    <SizeMB>2048</SizeMB>\r\n  \
        </PersistentLocalStorage>\r\n  <VirtualMachine>\r\n    <SMTEnabled>true</SMTEnabled>\r\n    \
        <XboxLockhartTitleMemory>Advanced</XboxLockhartTitleMemory>\r\n    \
        <XboxAnacondaTitleMemory>Advanced</XboxAnacondaTitleMemory>\r\n  </VirtualMachine>\r\n\
        </Game>";

    #[test]
    fn the_shipped_config_is_read() {
        assert_eq!(
            parse_config(SHIPPED),
            TitleConfig {
                executable: Some("sample.exe".into()),
                title_id: Some(0x7952_987A),
                store_id: Some("9NL3WWNZLZZN".into()),
                identity_name: Some("ContosoGames.ExampleTitle".into()),
                persistent_local_storage_mb: Some(2048),
                series_x_memory: Some("Advanced".into()),
                series_s_memory: Some("Advanced".into()),
                smt_enabled: Some(true),
            }
        );
    }

    #[test]
    fn config_comments_cdata_entities_and_nesting() {
        let c = parse_config(
            "<Game><!-- <TitleId>1</TitleId> --><TitleId><![CDATA[ 0x1A ]]></TitleId>\
             <StoreId>9&amp;C</StoreId><Other><SizeMB>7</SizeMB></Other>\
             <Identity Name='a&gt;b' Version=\"1\"/>\
             <PersistentLocalStorage>\n<SizeMB><!-- n -->64</SizeMB></PersistentLocalStorage>\
             </Game>",
        );
        assert_eq!(c.title_id, Some(0x1a));
        assert_eq!(c.store_id.as_deref(), Some("9&C"));
        assert_eq!(c.identity_name.as_deref(), Some("a>b"));
        assert_eq!(c.persistent_local_storage_mb, Some(64));
        assert_eq!(parse_config(""), TitleConfig::default());
        assert_eq!(parse_config("<Game><TitleId>xyz</TitleId>").title_id, None);
        // Outside <Game> a field is not the title's.
        assert_eq!(
            parse_config("<Other><TitleId>1</TitleId></Other>").title_id,
            None
        );
    }

    #[test]
    fn the_switch_turns_off_only_on_zero() {
        assert!(areas_switch(None));
        assert!(areas_switch(Some("1")));
        assert!(areas_switch(Some("")));
        assert!(!areas_switch(Some("0")));
        assert!(!areas_switch(Some(" 0\n")));
    }

    fn object() -> *mut c_void {
        let mut obj = std::ptr::null_mut();
        // SAFETY: valid GUIDs and out pointer.
        assert_eq!(
            unsafe { crate::xgameruntime::QueryApiImpl(&PROVIDER, &IID, &mut obj) },
            S_OK
        );
        assert!(!obj.is_null());
        obj
    }

    #[test]
    fn title_id_comes_from_the_config() {
        let _c = use_config(parse_config(SHIPPED));
        let o = object();
        // SAFETY: slot 3's real signature.
        let get: extern "win64" fn(This, *mut u32) -> HRESULT = unsafe { method(o, 3) };
        let mut id = 0;
        assert_eq!(get(o, &mut id), S_OK);
        assert_eq!(id, 0x7952_987A);
        assert_eq!(get(o, std::ptr::null_mut()), E_INVALIDARG);
        drop(_c);
        let _c = use_config(TitleConfig::default());
        let mut id = 5;
        assert_eq!(get(o, &mut id), E_FAIL);
        assert_eq!(id, 5);
        // SAFETY: one reference from `object`.
        assert_eq!(unsafe { release(o as *mut ComObject<Table<SLOTS>, ()>) }, 0);
    }

    #[test]
    fn a_relaunch_is_refused_and_returns() {
        let o = object();
        // SAFETY: slot 4's signature (the HRESULT is ours; the title ignores it).
        let launch: extern "win64" fn(
            This,
            *const c_char,
            *const c_char,
            *const c_void,
        ) -> HRESULT = unsafe { method(o, 4) };
        for _ in 0..2 {
            assert_eq!(
                launch(o, c"game.exe".as_ptr(), c"-x".as_ptr(), std::ptr::null()),
                E_NOTIMPL
            );
        }
        let line = launch_line(3, "game.exe", "-x", 0x40);
        assert!(line.starts_with("nativ64: !!! XLaunchNewGame called (call 3, thread "));
        assert!(line.contains("exe \"game.exe\" args \"-x\" user 0x40;"));
        assert!((1..=16).all(launch_logged));
        assert!(!launch_logged(17) && launch_logged(32) && !launch_logged(33));
        assert_eq!(
            launch_exit_line("game.exe", "-x"),
            "nativ64: XLaunchNewGame ends the process as the console does \
             (NATIV64_LAUNCH_NEW_GAME_EXIT=1): the title asked to launch exe \"game.exe\" with \
             args \"-x\", which is not relaunched; exit code 75"
        );
        assert_eq!(
            launch(o, std::ptr::null(), std::ptr::null(), std::ptr::null()),
            E_NOTIMPL
        );
        // SAFETY: one reference from `object`.
        assert_eq!(unsafe { release(o as *mut ComObject<Table<SLOTS>, ()>) }, 0);
    }

    /// Run by `a_relaunch_ends_the_process_with_the_switch` in a child process.
    #[test]
    #[ignore = "a helper: run in a child process with NATIV64_LAUNCH_NEW_GAME_EXIT=1"]
    fn launch_exit_child() {
        if std::env::var_os("NATIV64_TEST_LAUNCH_CHILD").is_none() {
            return;
        }
        let o = object();
        // SAFETY: slot 4's signature.
        let launch: extern "win64" fn(
            This,
            *const c_char,
            *const c_char,
            *const c_void,
        ) -> HRESULT = unsafe { method(o, 4) };
        launch(o, c"other.exe".as_ptr(), c"-y".as_ptr(), std::ptr::null());
        eprintln!("still running");
    }

    #[test]
    fn a_relaunch_ends_the_process_with_the_switch() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--ignored",
                "--exact",
                "xgame::tests::launch_exit_child",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("NATIV64_TEST_LAUNCH_CHILD", "1")
            .env("NATIV64_LAUNCH_NEW_GAME_EXIT", "1")
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(LAUNCH_EXIT_CODE), "{err}");
        assert!(
            err.contains("nativ64: !!! XLaunchNewGame called (call 1,"),
            "{err}"
        );
        assert!(
            err.contains("asked to launch exe \"other.exe\" with args \"-y\""),
            "{err}"
        );
        assert!(!err.contains("still running"), "{err}");
    }

    #[test]
    fn only_the_title_interface_is_served() {
        assert!(query(&PROVIDER, &PROVIDER).is_none());
        assert!(query(&IID, &IID).is_none());
    }
}
