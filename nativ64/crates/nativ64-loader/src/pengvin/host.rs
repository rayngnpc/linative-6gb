//! The host table's functions. `ctx` of every table is the mod's index (so a log line names it).
//! What this host does not offer refuses (false, 0, or nothing) rather than pretending: texture
//! layers, screens, programs, audio, the world's file hooks, fibers, 2D drawing, card grabs and
//! custom textures, and the hook kinds beyond plain patches and near stubs.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use super::abi::*;
use super::{keys, say};

// ---------------------------------------------------------------- the table

pub(super) fn table(index: usize, id: &str, data: &Path, dir: &Path, t: super::Title) -> HostApi {
    let _ = NAMES_FILE.set(dir.parent().map(|root| root.join("vise/profiles/natives.1.0.2.1.json")).unwrap_or_default());
    let r = refuse as *const () as usize;
    HostApi {
        abi_version: ABI_VERSION,
        size: std::mem::size_of::<HostApi>() as u32,
        title_base: t.base,
        title_image_size: t.size,
        title_timestamp: t.timestamp,
        mod_id: super::forever(id),
        data_dir: super::forever(&data.to_string_lossy()),
        ctx: index,
        log,
        toast,
        actions: ActionsApi { ctx: index, register_action },
        config: ConfigApi {
            ctx: index,
            register_bool,
            register_int,
            register_float,
            register_choice,
            register_button,
            get_bool,
            set_bool,
            get_int,
            set_int,
            get_float,
            set_float,
            get_choice,
            set_choice,
        },
        natives: NativesApi { resolve, exists, invoke, on_script_thread, script_thread },
        memory: MemoryApi { read, write, is_readable, find_pattern, call_win64, title_tls_block, win32_tid },
        hooks: HooksApi {
            ctx: index,
            stage_patch,
            stage_entry,
            stage_call,
            install_detour,
            remove_detour,
            trampoline_for,
            alloc_near_stub,
        },
        input: InputApi {
            ctx: index,
            focus,
            block_title,
            is_key_down,
            pad_state,
            pad_vendor,
            pointer_pos,
            set_cursor_visible,
            window_focused,
        },
        audio: AudioApi { ctx: index, fns: [r; 21] },
        events: EventsApi { ctx: index, subscribe, unsubscribe, emit },
        world: WorldApi { ctx: index, fns: [r; 6] },
        mod_dir: super::forever(&dir.to_string_lossy()),
        actions_ext: ActionsExtApi { ctx: index, is_down, get_binding, format_binding },
        memory_ext: MemoryExtApi {
            ctx: index,
            run_guarded,
            current_script_thread,
            register_script_observer,
            unregister_script_observer,
            patch_live,
            output_size,
        },
        gpu_ext: GpuExtApi {
            ctx: index,
            set_external_overlay,
            card_grab_set_notify,
            card_grab_last_extent,
            card_grab_request_cropped,
            card_grab_has_ready,
            card_grab_take_cropped,
            tex_set_enabled,
            tex_enabled,
            tex_set_mask_colours_styled,
            tex_set_eye_scope,
            tex_set_eye_colour,
            tex_set_player_eye,
            tex_private_eye_texture,
            tex_register_custom_bc7,
            tex_bump_custom_bc7,
        },
        fibers: FibersApi { ctx: index, spawn, cancel, wait },
        draw2d: Draw2dApi { ctx: index, fns: [r; 9] },
        input_ext: InputExtApi { ctx: index, block_key, inject_key, set_want_text, drain_typed, focus_held, set_pad_keys },
        natives_ext: NativesExtApi { ctx: index, count, name_of, find_pattern_all },
        texture_layers: TextureLayersApi { ctx: index, set: layer_set, clear: layer_clear, laid: layer_laid },
        screens: ScreensApi { ctx: index, watch: screen_watch, unwatch: screen_unwatch, paint: screen_paint },
        programs: ProgramsApi { ctx: index, run: program_run },
    }
}

/// Stands in for every function of a table this host does not offer: whatever the signature, it
/// returns 0 (false, null, no handle) and touches nothing.
extern "C" fn refuse() -> usize {
    0
}

// ---------------------------------------------------------------- log

unsafe extern "C" fn log(ctx: usize, level: u8, msg: Utf8) {
    // SAFETY: the mod's view, valid for the call.
    let text = unsafe { msg.text(16 * 1024) };
    let tag = match level {
        LOG_ERROR => "error: ",
        LOG_WARN => "warning: ",
        _ => "",
    };
    for line in text.lines() {
        say(&format!("{}: {tag}{line}", super::mod_id(ctx)));
    }
}

unsafe extern "C" fn toast(ctx: usize, msg: Utf8, ms: u32) {
    // SAFETY: as above.
    let text = unsafe { msg.text(1024) };
    say(&format!("{}: notice: {text}", super::mod_id(ctx)));
    if let Some(f) = super::platform().notice {
        f(&text, ms.clamp(500, 15_000));
    }
}

// ---------------------------------------------------------------- actions

unsafe extern "C" fn register_action(ctx: usize, desc: *const ActionDesc) -> u32 {
    // SAFETY: the mod's description, as large as its size says.
    let Some(d) = (unsafe { desc.as_ref() }) else { return 0 };
    if (d.size as usize) < std::mem::size_of::<ActionDesc>() {
        return 0;
    }
    // SAFETY: the mod's views.
    let (id, label) = unsafe { (d.id.text(256), d.label.text(256)) };
    if id.is_empty() {
        return 0;
    }
    let a = super::Action {
        owner: ctx,
        id: id.clone(),
        label,
        key: d.default_key,
        pad: d.default_pad,
        consume: d.consume,
        callback: d.callback,
        user: d.user,
    };
    say(&format!("{}: hotkey {id} ({}): {}", super::mod_id(ctx), a.label, binding_text(d.default_key, d.default_pad)));
    let n = super::add_action(a);
    n
}

#[cfg(test)]
pub(super) unsafe fn is_down_for_test(id: u32) -> bool {
    unsafe { is_down(0, id) }
}

unsafe extern "C" fn is_down(_: usize, id: u32) -> bool {
    super::action(id).is_some_and(|a| (a.key.vk != 0 && keys::key_down(a.key.vk)) || keys::pad_held(a.pad.buttons))
}

unsafe extern "C" fn get_binding(_: usize, id: u32, key: *mut KeyChord, pad: *mut PadChord) -> bool {
    let Some(a) = super::action(id) else { return false };
    // SAFETY: the mod's outputs, or null.
    unsafe {
        if let Some(k) = key.as_mut() {
            *k = a.key;
        }
        if let Some(p) = pad.as_mut() {
            *p = a.pad;
        }
    }
    true
}

unsafe extern "C" fn format_binding(_: usize, id: u32, buf: *mut u8, cap: usize) -> usize {
    let Some(a) = super::action(id) else { return 0 };
    let text = binding_text(a.key, a.pad);
    if !buf.is_null() && cap > 0 {
        let n = text.len().min(cap);
        // SAFETY: the mod's buffer of `cap` bytes.
        unsafe { std::ptr::copy_nonoverlapping(text.as_ptr(), buf, n) };
    }
    text.len()
}

fn binding_text(key: KeyChord, pad: PadChord) -> String {
    let mut parts = Vec::new();
    if key.vk != 0 {
        let mut k = String::new();
        if key.modifiers & MOD_CTRL != 0 {
            k.push_str("Ctrl+");
        }
        if key.modifiers & MOD_SHIFT != 0 {
            k.push_str("Shift+");
        }
        if key.modifiers & MOD_ALT != 0 {
            k.push_str("Alt+");
        }
        k.push_str(&keys::name_of_vk(key.vk));
        parts.push(k);
    }
    if pad.buttons != 0 {
        const NAMES: [&str; 14] =
            ["Menu", "View", "A", "B", "X", "Y", "DPadUp", "DPadDown", "DPadLeft", "DPadRight", "LB", "RB", "LS", "RS"];
        let order = [10usize, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        let names: Vec<&str> = order.iter().filter(|&&b| pad.buttons & (1 << b) != 0).map(|&b| NAMES[b]).collect();
        parts.push(names.join("+"));
    }
    parts.join(" / ")
}

// ---------------------------------------------------------------- config (kept for the run)

pub(crate) struct Setting {
    owner: usize,
    key: String,
    value: f64,
    min: f64,
    max: f64,
    on_change: usize,
    user: usize,
    kind: Kind,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Bool,
    Int,
    Float,
    Choice,
    Button,
}

fn add_setting(owner: usize, key: Utf8, kind: Kind, value: f64, min: f64, max: f64, on_change: usize, user: usize) -> u32 {
    // SAFETY: the mod's view.
    let key = unsafe { key.text(256) };
    super::settings(|s| {
        if let Some(i) = s.iter().position(|o| o.owner == owner && o.key == key) {
            return i as u32 + 1;
        }
        s.push(Setting { owner, key, value, min, max, on_change, user, kind });
        s.len() as u32
    })
}

fn setting_value(id: u32, kind: Kind) -> Option<f64> {
    super::settings(|s| s.get((id as usize).checked_sub(1)?).filter(|o| o.kind == kind).map(|o| o.value))
}

/// Sets a value (clamped), then tells the mod with its callback.
fn change(id: u32, kind: Kind, value: f64) -> bool {
    let Some((f, user, v)) = super::settings(|s| {
        let o = s.get_mut((id as usize).checked_sub(1)?).filter(|o| o.kind == kind)?;
        o.value = value.clamp(o.min, o.max);
        Some((o.on_change, o.user, o.value))
    }) else {
        return false;
    };
    if f != 0 {
        // SAFETY: the callback the mod registered, with its signature for the kind.
        unsafe {
            match kind {
                Kind::Bool => std::mem::transmute::<usize, unsafe extern "C" fn(usize, u32, bool)>(f)(user, id, v != 0.0),
                Kind::Int => std::mem::transmute::<usize, unsafe extern "C" fn(usize, u32, i64)>(f)(user, id, v as i64),
                Kind::Float => std::mem::transmute::<usize, unsafe extern "C" fn(usize, u32, f64)>(f)(user, id, v),
                Kind::Choice => std::mem::transmute::<usize, unsafe extern "C" fn(usize, u32, u32)>(f)(user, id, v as u32),
                Kind::Button => {}
            }
        }
    }
    true
}

unsafe extern "C" fn register_bool(ctx: usize, key: Utf8, _: Utf8, _: Utf8, d: bool, f: usize, user: usize) -> u32 {
    add_setting(ctx, key, Kind::Bool, f64::from(u8::from(d)), 0.0, 1.0, f, user)
}
unsafe extern "C" fn register_int(
    ctx: usize, key: Utf8, _: Utf8, _: Utf8, d: i64, min: i64, max: i64, _: i64, f: usize, user: usize,
) -> u32 {
    add_setting(ctx, key, Kind::Int, d as f64, min.min(max) as f64, max.max(min) as f64, f, user)
}
unsafe extern "C" fn register_float(
    ctx: usize, key: Utf8, _: Utf8, _: Utf8, d: f64, min: f64, max: f64, _: f64, f: usize, user: usize,
) -> u32 {
    add_setting(ctx, key, Kind::Float, d, min.min(max), max.max(min), f, user)
}
unsafe extern "C" fn register_choice(
    ctx: usize, key: Utf8, _: Utf8, _: Utf8, _: *const Utf8, n: usize, d: u32, f: usize, user: usize,
) -> u32 {
    let last = n.saturating_sub(1) as f64;
    add_setting(ctx, key, Kind::Choice, f64::from(d).min(last), 0.0, last, f, user)
}
unsafe extern "C" fn register_button(ctx: usize, key: Utf8, _: Utf8, _: Utf8, f: usize, user: usize) -> u32 {
    add_setting(ctx, key, Kind::Button, 0.0, 0.0, 0.0, f, user)
}
unsafe extern "C" fn get_bool(_: usize, id: u32) -> bool {
    setting_value(id, Kind::Bool).is_some_and(|v| v != 0.0)
}
unsafe extern "C" fn set_bool(_: usize, id: u32, v: bool) -> bool {
    change(id, Kind::Bool, f64::from(u8::from(v)))
}
unsafe extern "C" fn get_int(_: usize, id: u32) -> i64 {
    setting_value(id, Kind::Int).unwrap_or(0.0) as i64
}
unsafe extern "C" fn set_int(_: usize, id: u32, v: i64) -> bool {
    change(id, Kind::Int, v as f64)
}
unsafe extern "C" fn get_float(_: usize, id: u32) -> f64 {
    setting_value(id, Kind::Float).unwrap_or(0.0)
}
unsafe extern "C" fn set_float(_: usize, id: u32, v: f64) -> bool {
    change(id, Kind::Float, v)
}
unsafe extern "C" fn get_choice(_: usize, id: u32) -> u32 {
    setting_value(id, Kind::Choice).unwrap_or(0.0) as u32
}
unsafe extern "C" fn set_choice(_: usize, id: u32, v: u32) -> bool {
    change(id, Kind::Choice, f64::from(v))
}

// ---------------------------------------------------------------- natives

static NAMES_FILE: OnceLock<PathBuf> = OnceLock::new();

/// Native names to ids, from VISE's table beside the mods (`vise/profiles/natives.1.0.2.1.json`):
/// each entry's `"hash"` line comes before its `"name"` line.
fn names() -> &'static HashMap<String, u64> {
    static NAMES: OnceLock<HashMap<String, u64>> = OnceLock::new();
    NAMES.get_or_init(|| {
        let mut map = HashMap::new();
        let Some(text) = NAMES_FILE.get().and_then(|p| std::fs::read_to_string(p).ok()) else { return map };
        let value = |line: &str, key: &str| {
            let rest = line.trim().strip_prefix(&format!("\"{key}\""))?.trim_start().strip_prefix(':')?;
            Some(rest.trim().trim_end_matches(',').trim_matches('"').to_owned())
        };
        let mut hash = None;
        for line in text.lines() {
            if let Some(h) = value(line, "hash") {
                hash = u64::from_str_radix(h.trim_start_matches("0x").trim_start_matches("0X"), 16).ok();
            } else if let (Some(n), Some(h)) = (value(line, "name"), hash) {
                map.insert(n, h);
                hash = None;
            }
        }
        map
    })
}

unsafe extern "C" fn resolve(name: Utf8) -> u64 {
    // SAFETY: the mod's view.
    let name = unsafe { name.text(256) };
    names().get(name.trim()).copied().unwrap_or(0)
}

unsafe extern "C" fn exists(hash: u64) -> bool {
    super::platform().exists.is_some_and(|f| f(hash))
}

unsafe extern "C" fn invoke(hash: u64, args: *const u64, n: usize, results: *mut u64, cap: usize) -> bool {
    let Some(f) = super::platform().invoke else { return false };
    if !super::on_script_thread() || n > 32 || (n > 0 && args.is_null()) {
        return false;
    }
    // SAFETY: the mod's argument cells.
    let args = if n == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(args, n) } };
    let mut ret = [0u64; 16];
    let ok = f(hash, args, &mut ret[..cap.min(16)]);
    if ok && !results.is_null() {
        // SAFETY: the mod's result cells, `cap` of them.
        unsafe { std::ptr::copy_nonoverlapping(ret.as_ptr(), results, cap.min(16)) };
    }
    ok
}

unsafe extern "C" fn on_script_thread() -> bool {
    super::on_script_thread()
}

unsafe extern "C" fn script_thread() -> usize {
    super::current_script_thread()
}

unsafe extern "C" fn count(_: usize) -> usize {
    names().len()
}

unsafe extern "C" fn name_of(_: usize, hash: u64, out: *mut u8, cap: usize) -> usize {
    let Some(name) = names().iter().find(|(_, &h)| h == hash).map(|(n, _)| n.clone()) else { return 0 };
    if !out.is_null() {
        // SAFETY: the mod's buffer of `cap` bytes.
        unsafe { std::ptr::copy_nonoverlapping(name.as_ptr(), out, name.len().min(cap)) };
    }
    name.len()
}

// ---------------------------------------------------------------- memory

fn iov(addr: usize, len: usize) -> libc::iovec {
    libc::iovec { iov_base: addr as *mut libc::c_void, iov_len: len }
}

/// Copies `len` bytes of this process from `from` to `to` with the kernel's checks: a range not
/// mapped (or not writable, for `to`) fails instead of faulting.
pub(crate) fn copy_checked(from: usize, to: usize, len: usize, into_process: bool) -> bool {
    if len == 0 {
        return true;
    }
    let local = iov(to, len);
    let remote = iov(from, len);
    // SAFETY: the kernel checks the remote range; the local one is the caller's buffer.
    let n = unsafe {
        if into_process {
            libc::process_vm_writev(libc::getpid(), &iov(from, len), 1, &iov(to, len), 1, 0)
        } else {
            libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0)
        }
    };
    n == len as isize
}

unsafe extern "C" fn read(addr: usize, out: *mut u8, len: usize) -> bool {
    !out.is_null() && copy_checked(addr, out as usize, len, false)
}

unsafe extern "C" fn write(addr: usize, data: *const u8, len: usize) -> bool {
    !data.is_null() && copy_checked(data as usize, addr, len, true)
}

pub(crate) fn readable(addr: usize, len: usize) -> bool {
    if addr == 0 {
        return false;
    }
    // One byte of each page.
    let end = addr.saturating_add(len.max(1));
    let mut at = addr;
    let mut b = 0u8;
    while at < end {
        if !copy_checked(at, &mut b as *mut u8 as usize, 1, false) {
            return false;
        }
        at = (at | 0xfff) + 1;
    }
    true
}

unsafe extern "C" fn is_readable(addr: usize, len: usize) -> bool {
    readable(addr, len)
}

/// An IDA-style pattern ("48 8B ?? 05", "?" or "??" for any byte).
fn pattern(text: &str) -> Option<Vec<Option<u8>>> {
    text.split_whitespace()
        .map(|t| if t.chars().all(|c| c == '?') { Some(None) } else { u8::from_str_radix(t, 16).ok().map(Some) })
        .collect::<Option<Vec<_>>>()
        .filter(|p| !p.is_empty())
}

fn matches_in(start: usize, len: usize, pat: &[Option<u8>], most: usize) -> Vec<usize> {
    let mut found = Vec::new();
    if len < pat.len() || !readable(start, len) {
        return found;
    }
    // SAFETY: the range is mapped and readable (checked page by page above).
    let hay = unsafe { std::slice::from_raw_parts(start as *const u8, len) };
    for (i, w) in hay.windows(pat.len()).enumerate() {
        if w.iter().zip(pat).all(|(b, p)| p.is_none_or(|p| p == *b)) {
            found.push(start + i);
            if found.len() >= most {
                break;
            }
        }
    }
    found
}

unsafe extern "C" fn find_pattern(start: usize, len: usize, pat: Utf8) -> usize {
    // SAFETY: the mod's view.
    let Some(p) = pattern(&unsafe { pat.text(4096) }) else { return 0 };
    matches_in(start, len, &p, 1).first().copied().unwrap_or(0)
}

unsafe extern "C" fn find_pattern_all(_: usize, start: usize, len: usize, pat: Utf8, out: *mut usize, cap: usize) -> usize {
    // SAFETY: the mod's view.
    let Some(p) = pattern(&unsafe { pat.text(4096) }) else { return 0 };
    let all = matches_in(start, len, &p, usize::MAX);
    if !out.is_null() {
        for (i, a) in all.iter().take(cap).enumerate() {
            // SAFETY: the mod's buffer of `cap` addresses.
            unsafe { *out.add(i) = *a };
        }
    }
    all.len()
}

unsafe extern "C" fn call_win64(_: usize, _: *const u64, _: usize, _: *mut u64, _: *mut u32) -> bool {
    false
}

unsafe extern "C" fn title_tls_block() -> usize {
    super::platform().tls_block.map_or(0, |f| f())
}

unsafe extern "C" fn win32_tid() -> u32 {
    // SAFETY: no arguments.
    unsafe { libc::gettid() as u32 }
}

unsafe extern "C" fn run_guarded(_: usize, f: Option<GuardedFn>, arg: usize, sig: *mut u32, at: *mut usize) -> bool {
    let Some(f) = f else { return false };
    // SAFETY: the mod's function, abandoned at a fault as the interface says.
    match unsafe { crate::fault::guarded(f, arg) } {
        Ok(()) => true,
        Err((s, a)) => {
            // SAFETY: the mod's outputs, or null.
            unsafe {
                if let Some(o) = sig.as_mut() {
                    *o = s;
                }
                if let Some(o) = at.as_mut() {
                    *o = a;
                }
            }
            false
        }
    }
}

unsafe extern "C" fn current_script_thread(_: usize) -> usize {
    super::current_script_thread()
}

unsafe extern "C" fn register_script_observer(ctx: usize, f: Option<ScriptObserverFn>, user: usize) -> u64 {
    let Some(f) = f else { return 0 };
    say(&format!("{}: runs on the title's script thread", super::mod_id(ctx)));
    super::register_observer(f, user)
}

unsafe extern "C" fn unregister_script_observer(_: usize, handle: u64) -> bool {
    super::unregister_observer(handle)
}

unsafe extern "C" fn output_size(_: usize, w: *mut u32, h: *mut u32) {
    let (ow, oh) = super::platform().output_size.map_or((0, 0), |f| f());
    // SAFETY: the mod's outputs, or null.
    unsafe {
        if let Some(w) = w.as_mut() {
            *w = ow;
        }
        if let Some(h) = h.as_mut() {
            *h = oh;
        }
    }
}

// ---------------------------------------------------------------- code patches

/// The protection of the mapping holding `addr`, from /proc/self/maps.
fn protection(addr: usize) -> Option<i32> {
    let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
    for line in maps.lines() {
        let (range, rest) = line.split_once(' ')?;
        let (a, b) = range.split_once('-')?;
        let (a, b) = (usize::from_str_radix(a, 16).ok()?, usize::from_str_radix(b, 16).ok()?);
        if (a..b).contains(&addr) {
            let p = rest.as_bytes();
            let mut prot = 0;
            if p.first() == Some(&b'r') {
                prot |= libc::PROT_READ;
            }
            if p.get(1) == Some(&b'w') {
                prot |= libc::PROT_WRITE;
            }
            if p.get(2) == Some(&b'x') {
                prot |= libc::PROT_EXEC;
            }
            return Some(prot);
        }
    }
    None
}

/// Writes `new` over `expected` (when given) at `addr` in a running process: the pages are made
/// writable for the copy and given their protection back.
pub(crate) fn patch_now(addr: usize, expected: Option<&[u8]>, new: &[u8]) -> Result<(), String> {
    if new.is_empty() {
        return Err("nothing to write".into());
    }
    if let Some(e) = expected {
        let mut have = vec![0u8; e.len()];
        if !copy_checked(addr, have.as_mut_ptr() as usize, e.len(), false) {
            return Err(format!("{addr:#x} is not mapped"));
        }
        if have != e {
            return Err(format!("the bytes at {addr:#x} differ from the expected ones"));
        }
    }
    let page = addr & !0xfff;
    let end = (addr + new.len() + 0xfff) & !0xfff;
    let prot = protection(addr).ok_or_else(|| format!("{addr:#x} is not mapped"))?;
    // SAFETY: pages of this process that hold the range; their protection is given back.
    unsafe {
        if libc::mprotect(page as *mut libc::c_void, end - page, prot | libc::PROT_WRITE | libc::PROT_READ) != 0 {
            return Err(format!("{addr:#x} cannot be made writable"));
        }
        std::ptr::copy_nonoverlapping(new.as_ptr(), addr as *mut u8, new.len());
        libc::mprotect(page as *mut libc::c_void, end - page, prot);
    }
    Ok(())
}

unsafe fn bytes<'a>(p: *const u8, len: usize) -> Option<&'a [u8]> {
    // SAFETY: the mod's buffer of `len` bytes, or null.
    (!p.is_null() && len > 0 && len <= 4096).then(|| unsafe { std::slice::from_raw_parts(p, len) })
}

unsafe extern "C" fn stage_patch(ctx: usize, addr: usize, expected: *const u8, new: *const u8, len: usize) -> bool {
    // SAFETY: the mod's buffers.
    let (Some(e), Some(n)) = (unsafe { bytes(expected, len) }, unsafe { bytes(new, len) }) else { return false };
    let staged = super::platform().patch.map(|f| f(addr, e, n));
    let result = match staged {
        Some(Ok(())) => Ok(()),
        // The title's patcher only works while the title loads: later, the same write live.
        _ => patch_now(addr, Some(e), n),
    };
    if let Err(why) = &result {
        say(&format!("{}: patch at title+{:#x} refused: {why}", super::mod_id(ctx), addr.wrapping_sub(super::title().base)));
    }
    result.is_ok()
}

unsafe extern "C" fn patch_live(ctx: usize, addr: usize, expected: *const u8, new: *const u8, len: usize) -> bool {
    // SAFETY: the mod's buffers (`expected` may be null).
    let Some(n) = (unsafe { bytes(new, len) }) else { return false };
    let e = unsafe { bytes(expected, len) };
    let result = patch_now(addr, e, n);
    if let Err(why) = &result {
        say(&format!("{}: live patch refused: {why}", super::mod_id(ctx)));
    }
    result.is_ok()
}

unsafe extern "C" fn stage_entry(_: usize, _: usize, _: *const u8, _: usize, _: usize, _: usize, _: usize, _: *const u64) -> bool {
    false
}
unsafe extern "C" fn stage_call(_: usize, _: usize, _: usize, _: usize, _: usize, _: usize, _: *const u64, _: bool) -> bool {
    false
}
unsafe extern "C" fn install_detour(_: usize, _: usize, _: *const u8, _: usize, _: usize, _: *mut usize) -> bool {
    false
}
unsafe extern "C" fn remove_detour(_: usize, _: usize) -> bool {
    false
}
unsafe extern "C" fn trampoline_for(_: usize) -> usize {
    0
}

/// A page of code within ±2 GiB of the title (anywhere without a title), holding `code`, read
/// and execute only.
unsafe extern "C" fn alloc_near_stub(code: *const u8, len: usize) -> usize {
    // SAFETY: the mod's code bytes.
    let Some(code) = (unsafe { bytes(code, len) }) else { return 0 };
    let t = super::title();
    let size = (len + 0xfff) & !0xfff;
    let place = |hint: usize, fixed: bool| -> usize {
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | if fixed { libc::MAP_FIXED_NOREPLACE } else { 0 };
        // SAFETY: a new private mapping; with MAP_FIXED_NOREPLACE it never replaces one.
        let p = unsafe { libc::mmap(hint as *mut libc::c_void, size, libc::PROT_READ | libc::PROT_WRITE, flags, -1, 0) };
        if p == libc::MAP_FAILED { 0 } else { p as usize }
    };
    let mut at = 0;
    if t.base == 0 {
        at = place(0, false);
    } else {
        let end = (t.base + t.size as usize + 0xffff) & !0xffff;
        let mut hint = end;
        while hint < end + (1 << 30) {
            at = place(hint, true);
            if at != 0 {
                break;
            }
            hint += 0x10000;
        }
    }
    if at == 0 {
        return 0;
    }
    // SAFETY: the page just mapped, writable, `size` >= len.
    unsafe {
        std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, len);
        if libc::mprotect(at as *mut libc::c_void, size, libc::PROT_READ | libc::PROT_EXEC) != 0 {
            libc::munmap(at as *mut libc::c_void, size);
            return 0;
        }
    }
    at
}

// ---------------------------------------------------------------- input

unsafe extern "C" fn focus(ctx: usize, on: bool) -> bool {
    keys::set_focus(ctx, on)
}
unsafe extern "C" fn block_title(_: usize, mask: u32) {
    keys::block(mask);
}
unsafe extern "C" fn is_key_down(vk: u8) -> bool {
    keys::key_down(vk)
}
unsafe extern "C" fn pad_state(slot: u32, out: *mut Pad) -> bool {
    let Some(pad) = keys::pad_state(slot) else { return false };
    // SAFETY: the mod's output, or null.
    if let Some(out) = unsafe { out.as_mut() } {
        *out = pad;
    }
    true
}
unsafe extern "C" fn pad_vendor(_: u32) -> u8 {
    1 // Xbox glyphs
}
unsafe extern "C" fn pointer_pos(x: *mut f32, y: *mut f32) -> bool {
    let Some((px, py)) = keys::pointer() else { return false };
    // SAFETY: the mod's outputs, or null.
    unsafe {
        if let Some(x) = x.as_mut() {
            *x = px;
        }
        if let Some(y) = y.as_mut() {
            *y = py;
        }
    }
    true
}
unsafe extern "C" fn set_cursor_visible(_: usize, visible: bool) {
    keys::cursor(visible);
}
unsafe extern "C" fn window_focused() -> bool {
    keys::window_focused()
}
unsafe extern "C" fn block_key(_: usize, _: u8) {}
unsafe extern "C" fn inject_key(_: usize, _: u8, _: bool) -> bool {
    false
}
unsafe extern "C" fn set_want_text(_: usize, _: bool) {}
unsafe extern "C" fn drain_typed(_: usize, _: *mut u32, _: usize) -> usize {
    0
}
unsafe extern "C" fn focus_held(ctx: usize) -> bool {
    keys::focus_held(ctx)
}
unsafe extern "C" fn set_pad_keys(_: usize, _: bool) {}

// ---------------------------------------------------------------- events

unsafe extern "C" fn subscribe(ctx: usize, name: Utf8, f: Option<EventFn>, user: usize) -> u64 {
    let Some(f) = f else { return 0 };
    // SAFETY: the mod's view.
    super::subscribe(ctx, unsafe { name.text(256) }, f, user)
}

unsafe extern "C" fn unsubscribe(_: usize, handle: u64) -> bool {
    super::unsubscribe(handle)
}

unsafe extern "C" fn emit(ctx: usize, name: Utf8, payload: Utf8, flags: u32) -> bool {
    // SAFETY: the mod's views.
    let (name, payload) = unsafe { (name.text(256), payload.text(64 * 1024)) };
    super::emit(ctx, &name, &payload, flags)
}

// ---------------------------------------------------------------- GPU

unsafe extern "C" fn set_external_overlay(ctx: usize, f: Option<ExternalOverlayProviderFn>, user: usize) {
    say(&format!("{}: {} its picture over the game", super::mod_id(ctx), if f.is_some() { "gives" } else { "takes back" }));
    super::set_provider(f.map(|f| (f, user)));
}
unsafe extern "C" fn card_grab_set_notify(_: usize, _: Option<CardGrabNotifyFn>, _: usize) {}
unsafe extern "C" fn card_grab_last_extent(_: usize, _: *mut u32, _: *mut u32) -> bool {
    false
}
unsafe extern "C" fn card_grab_request_cropped(_: usize, _: u32, _: bool, _: *const [u32; 4]) {}
unsafe extern "C" fn card_grab_has_ready(_: usize) -> bool {
    false
}
unsafe extern "C" fn card_grab_take_cropped(_: usize, _: Option<CardGrabTakeFn>, _: usize) -> bool {
    false
}
unsafe extern "C" fn tex_set_enabled(_: usize, _: bool) {}
unsafe extern "C" fn tex_enabled(_: usize) -> bool {
    false
}
unsafe extern "C" fn tex_set_mask_colours_styled(_: usize, _: u64, _: u8, _: *const [[u8; 3]; 3], _: bool, _: *const [u8; 3], _: u8) -> bool {
    false
}
unsafe extern "C" fn tex_set_eye_scope(_: usize, _: u8) -> bool {
    false
}
unsafe extern "C" fn tex_set_eye_colour(_: usize, _: u8, _: bool, _: *const [u8; 3]) -> bool {
    false
}
unsafe extern "C" fn tex_set_player_eye(_: usize, _: bool, _: *const [u8; 3]) -> bool {
    false
}
unsafe extern "C" fn tex_private_eye_texture(_: usize) -> u64 {
    0
}
unsafe extern "C" fn tex_register_custom_bc7(_: usize, _: u64, _: f32, _: f32, _: Option<CustomBc7PatchFn>, _: usize) {}
unsafe extern "C" fn tex_bump_custom_bc7(_: usize, _: u64) -> bool {
    false
}

// ---------------------------------------------------------------- refused tables

unsafe extern "C" fn spawn(_: usize, _: Option<FiberFn>, _: usize) -> u64 {
    0
}
unsafe extern "C" fn cancel(_: usize, _: u64) -> bool {
    false
}
unsafe extern "C" fn wait(_: usize, _: f64) -> bool {
    false
}
unsafe extern "C" fn layer_set(_: usize, _: *const u8) -> bool {
    false
}
unsafe extern "C" fn layer_clear(_: usize, _: u32, _: u32) -> bool {
    false
}
unsafe extern "C" fn layer_laid(_: usize, _: u32, _: u32) -> u64 {
    0
}
unsafe extern "C" fn screen_watch(_: usize, _: *const u8, _: usize) -> u64 {
    0
}
unsafe extern "C" fn screen_unwatch(_: usize, _: u64) -> bool {
    false
}
unsafe extern "C" fn screen_paint(_: usize, _: u64, _: *const u8) -> bool {
    false
}
unsafe extern "C" fn program_run(_: usize, _: *const u8, _: *mut u8) -> i32 {
    libc::ENOSYS
}
