//! `WindowBackend` over Wayland (`wayland-client` with `system`, so the raw `wl_display *` and
//! `wl_surface *` exist for Vulkan; `libwayland-client` is opened at run time).
//!
//! Thread model: the backend sits in the global `Mutex` of `nativ64::windowing`, and every hook
//! (`on_create`, `on_show`, `on_destroy`, `poll_events`) runs on the title thread that owns the
//! window, so the main event queue is only ever read from one thread at a time. The connection
//! is made in `new()` (to fail early without a compositor); globals are bound and the queue is
//! created on the first `on_create`. Nothing here blocks except that one roundtrip.
//!
//! The one exception is `xdg_wm_base`, which lives on its own event queue served by a small
//! helper thread (`ping_loop`): the compositor's `ping` must be answered even while the title
//! does not poll for a long time (loading), or the window is flagged "not responding". The
//! helper polls the shared socket without holding a read intent (20 ms timeout, so it
//! sees the stop flag) and dispatches only its own queue; everything created from `xdg_wm_base`
//! (`xdg_surface`, `xdg_toplevel`) is still put on the main queue. Events it reads for the main
//! queue just wait there for the next `poll_events`. The thread is joined when the backend drops.
//!
//! One `xdg_toplevel` per HWND. We never attach a buffer ourselves: the window is mapped by the
//! first buffer the Vulkan swapchain presents, and `on_show(false)` unmaps it by attaching a
//! null buffer (the next present, after an initial commit and configure, maps it again).
//! xdg-shell forbids that first buffer before the first configure is acked, and the ack happens
//! in `poll_events`: a swap chain made by another library on our surface (vkd3d-proton's, for
//! the earlier integration) calls `wait_configured` first, which pumps the queue until it has been.
//! The compositor's size hint (`xdg_toplevel.configure`) becomes `WM_SIZE`; the swapchain
//! picks its extent from `client_size`. Server-side decorations are requested when
//! `xdg-decoration` is offered, otherwise the window has none. Focus comes from the
//! `activated` toplevel state (`WM_ACTIVATE`).
//!
//! A content surface (`content_surface`, for a swap chain made outside nativ64, such as
//! vkd3d-proton's) changes that for its window: the swap chain presents to a desynchronized
//! `wl_subsurface` of the toplevel, whose `wp_viewport` scales its buffers into the
//! aspect-fit rectangle of the client size, placed at the fit offset; the toplevel's own surface shows a 1x1
//! black `wl_shm` buffer stretched to the client size by its own viewport, so the window is
//! the client size whatever size the swap chain has, and the bars are black. The toplevel is
//! mapped by that buffer, attached only once the first configure is acked. Every configure
//! (and every new content size) lays both out again: the toplevel's part takes effect at our
//! commit, the viewport of the content at the swap chain's next commit. The subsurface has an
//! empty input region (input stays the toplevel's). The extra globals are bound at the first
//! content surface only, so a window without one behaves as before.
//!
//! A window with a content surface also never outgrows its output. `NATIV64_WINDOW` picks how
//! it opens, read once: not set (or `maximized`), it asks to be maximized, which keeps the
//! compositor's title bar and its minimize button; `fullscreen`, full screen; both before its
//! first buffer, and it is mapped by the configure that answers. `windowed` opens it floating
//! at once, at the largest of 1280x720, 1600x900, 1920x1080 and 2560x1440 that is at most 80%
//! of the bounds on both axes (1280x720 without bounds); `windowed:WxH` at that size, or at
//! the largest 16:9 inside the bounds when it does not fit. Any other value is maximized, with
//! one line on stderr. The chosen size and why are logged once. A windowed window gets its own
//! app id (`default_app_id`): compositor scripts that restore a remembered size key on it.
//!
//! `NATIV64_WINDOW_SIZE=WxH` is `NATIV64_WINDOW=windowed:WxH` under a name of its own, for a
//! size typed in: it wins over whatever `NATIV64_WINDOW` says (not over `NATIV64_OUTPUT`).
//!
//! `NATIV64_WINDOW_TOLD=own` leaves the title out of all that: a window with a content surface
//! is opened, sized and laid out as above, but the sizes the compositor gives it are not passed
//! on as `WM_SIZE`, so the title keeps the size it made its window at (a console title makes one
//! window the size of its picture and never sees another). Not set (or `window`), the title is
//! told each new size. `WxH` tells it that size at each new one instead, to try on one screen
//! the size a window has on another. One line on stderr says a mode is on, and one per size
//! not passed on as it is.
//!
//! `NATIV64_OUTPUT` names a screen by its connector name (`HDMI-A-3`, as `wl_output.name`
//! and `kscreen-doctor -o` give it). When an output has that name (exactly, else without
//! regard to case when only one matches), the window goes full screen on that output, whatever
//! `NATIV64_WINDOW` says: Wayland lets a client choose a screen only through
//! `xdg_toplevel.set_fullscreen`. It then has an app id of its own that carries the output's
//! name (`output_app_id`), so a compositor script that remembers where the last `nativ64`
//! window was does not move it back. A name no output has is one line on stderr that lists the
//! names there are, and the window opens as without it.
//! The outputs are bound at version 4 for their names; the name comes before the `done` of the
//! burst a bind sends, so the roundtrip after binding has it.
//!
//! Its size is the configure's when the compositor fixes it (fullscreen, maximized, tiled),
//! and otherwise the configure's, 0 on an axis taking the floating size there (the size it had
//! before a maximize or tiling; for a window opened maximized or full screen, the `windowed`
//! size), unless that is larger than
//! `xdg_toplevel.configure_bounds` (the area a window fits in, title bar excluded): then it is
//! the largest 16:9 size inside the bounds. Without bounds, the smallest output's logical
//! size less room for a title bar, else 1280x720. Every configure that changes the size is
//! logged with its states (once, at the end of an interactive resize).
//!
//! Keyboard: `wl_seat` (version <= 5) is bound on the main queue, so its events arrive in
//! `poll_events`; a `wl_keyboard` is held while the seat has the capability. The keymap fd is
//! closed unread: `wl_keyboard.key` codes are raw evdev codes, mapped by `key_button` to
//! gamepad bits (Enter / Space = A; Escape / Backspace = B; X; Y; arrows = dpad; Tab = View;
//! M = Menu; Q / E = shoulders; positions of a QWERTY layout). The pressed set is folded to a
//! mask and handed to `gameinput::set_keyboard_buttons` on each change; key repeat does not
//! change the set, and `leave` releases everything. No `WM_KEY*` messages are generated. The
//! key observer (`super::set_key_observer`) is told every key and the focus (`enter`, `leave`,
//! the seat losing its keyboard), whatever the key map does with them.
//!
//! Keyboard and mouse sticks (on unless `NATIV64_KBM=0`, which keeps only the buttons above):
//! W/A/S/D are the left stick, Left Shift / C the left / right stick clicks, F / R the left /
//! right trigger, handed to `gameinput::set_keyboard_axes` with the
//! buttons. Mouse look needs `zwp_relative_pointer_manager_v1` and `zwp_pointer_constraints_v1`
//! (without them absolute title UI input is still available). A left click in the window
//! asks for a one-shot pointer lock on the surface under the pointer; once `locked`, the
//! unaccelerated relative motion goes to `gameinput::add_mouse_motion` (the right stick) and the
//! mouse buttons are triggers and a stick click (left = right trigger, right = left trigger,
//! middle = right stick click). The capturing click presses nothing. F11, keyboard `leave`,
//! `unlocked` (the compositor ends a one-shot lock on focus changes) and destroying the window
//! end the capture. Cursor visibility is independent of capture (see the wsi module).
//!
//! `NATIV64_CONTROLS=pc` (or a `NATIV64_CONTROLS_INI` file; both need the keyboard/mouse
//! fallback) replaces the key map above with `gameinput::bindings`' PC one, and while captured
//! adds the side buttons (`BTN_SIDE` LB, `BTN_EXTRA` RB) and the wheel: each notch of
//! `wl_pointer.axis_discrete` (a pointer of version 5; `axis` events, one notch each, below
//! it) on the vertical axis goes to `gameinput::add_wheel`. F11 still ends the capture.
//!
//! With Darner's mouse and keyboard on (`gameinput::mnk`, a title's patches turn it on) the
//! keys and mouse buttons held go to `gameinput::set_keys_held`, `[` and `]` step the mouse
//! sensitivity while captured, and the capture follows the title: let go while
//! `gameinput::mnk::in_menu` (a menu, pause or the map) and asked for again when it is over, as
//! long as the window has the keyboard and the pointer is over it, and F11 has not let the
//! mouse go since the last capturing click. The first capture comes the same way, without a
//! click (Darner's).

use super::{input::*, layout::*, policy::*};
use nativ64::gameinput::{self, menumouse as ui};
use nativ64::windowing::{
    Msg, RawSurface, WindowBackend,
    WM_CLOSE,
};
#[cfg(test)]
use nativ64::windowing::{SIZE_MAXIMIZED, SIZE_RESTORED, WA_ACTIVE, WM_ACTIVATE, WM_SIZE};
use std::collections::HashMap;
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use wayland_client::globals::{registry_queue_init, GlobalList, GlobalListContents};
use wayland_client::protocol::{
    wl_buffer, wl_compositor, wl_keyboard, wl_output, wl_pointer, wl_region, wl_registry, wl_seat,
    wl_shm, wl_shm_pool, wl_subcompositor, wl_subsurface, wl_surface,
};
use wayland_client::WEnum;
use wayland_client::{delegate_noop, Connection, Dispatch, EventQueue, Proxy, QueueHandle};
use wayland_protocols::wp::idle_inhibit::zv1::client::{
    zwp_idle_inhibit_manager_v1::ZwpIdleInhibitManagerV1, zwp_idle_inhibitor_v1::ZwpIdleInhibitorV1,
};
use wayland_protocols::wp::pointer_constraints::zv1::client::{
    zwp_locked_pointer_v1::{self, ZwpLockedPointerV1},
    zwp_pointer_constraints_v1::{self, ZwpPointerConstraintsV1},
};
use wayland_protocols::wp::relative_pointer::zv1::client::{
    zwp_relative_pointer_manager_v1::ZwpRelativePointerManagerV1,
    zwp_relative_pointer_v1::{self, ZwpRelativePointerV1},
};
use wayland_protocols::wp::viewporter::client::{
    wp_viewport::WpViewport, wp_viewporter::WpViewporter,
};
use wayland_protocols::xdg::decoration::zv1::client::{
    zxdg_decoration_manager_v1::ZxdgDecorationManagerV1,
    zxdg_toplevel_decoration_v1::{self, ZxdgToplevelDecorationV1},
};
use wayland_protocols::xdg::shell::client::{
    xdg_surface::{self, XdgSurface},
    xdg_toplevel::{self, XdgToplevel},
    xdg_wm_base::{self, XdgWmBase},
};
use wayland_protocols::xdg::toplevel_icon::v1::client::{
    xdg_toplevel_icon_manager_v1::XdgToplevelIconManagerV1, xdg_toplevel_icon_v1::XdgToplevelIconV1,
};

#[derive(Debug)]
pub enum WaylandError {
    /// No compositor reachable (`WAYLAND_DISPLAY` unset, socket missing, no libwayland...).
    Connect(String),
}

impl std::fmt::Display for WaylandError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WaylandError::Connect(e) => write!(f, "cannot connect to a Wayland compositor: {e}"),
        }
    }
}

impl std::error::Error for WaylandError {}

// ---- Pure message mapping (unit-tested without a compositor) ----

/// Toplevel states of an `xdg_toplevel.configure`: (activated, maximized).
fn decode_states(states: &[u8]) -> (bool, bool) {
    let mut out = (false, false);
    for c in states.as_chunks::<4>().0 {
        match u32::from_ne_bytes(*c) {
            1 => out.1 = true, // maximized
            4 => out.0 = true, // activated
            _ => {}
        }
    }
    out
}

/// The toplevel states of an `xdg_toplevel.configure` by name, for the log ("none" if empty).
fn state_names(states: &[u8]) -> String {
    let names: Vec<String> = states
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| match u32::from_ne_bytes(*c) {
            1 => "maximized".into(),
            2 => "fullscreen".into(),
            3 => "resizing".into(),
            4 => "activated".into(),
            5 => "tiled-left".into(),
            6 => "tiled-right".into(),
            7 => "tiled-top".into(),
            8 => "tiled-bottom".into(),
            9 => "suspended".into(),
            n => format!("state {n}"),
        })
        .collect();
    if names.is_empty() {
        "none".into()
    } else {
        names.join(", ")
    }
}

/// The states of an `xdg_toplevel.configure` that fix the size: fullscreen, maximized, tiled.
fn fixed_size(states: &[u8]) -> bool {
    states
        .as_chunks::<4>()
        .0
        .iter()
        .any(|c| matches!(u32::from_ne_bytes(*c), 1 | 2 | 5..=8))
}

/// The size a window with a content surface takes: `hint` where the compositor fixes it, else
/// the hint (0 on an axis: the current size there), made the largest 16:9 size inside
/// `bounds` when it does not fit in them.
fn content_window_size(
    current: (i32, i32),
    hint: (i32, i32),
    fixed: bool,
    bounds: (i32, i32),
) -> (i32, i32) {
    if fixed && hint.0 > 0 && hint.1 > 0 {
        return hint;
    }
    let want = (
        if hint.0 > 0 { hint.0 } else { current.0 },
        if hint.1 > 0 { hint.1 } else { current.1 },
    );
    if want.0 <= bounds.0 && want.1 <= bounds.1 && want.0 > 0 && want.1 > 0 {
        want
    } else {
        fit_16_9(bounds)
    }
}

/// A configure of a window with a content surface: its new size and floating size. Where the
/// compositor leaves the size to us (no fixing state), 0 on an axis takes the floating size
/// there (the size before a maximize or tiling, else the current one), and the result becomes
/// the floating size; a fixed size leaves the floating size alone.
fn content_configure(
    size: (i32, i32),
    floating: Option<(i32, i32)>,
    asked: (i32, i32),
    fixed: bool,
    bounds: (i32, i32),
) -> ((i32, i32), Option<(i32, i32)>) {
    if fixed {
        return (content_window_size(size, asked, true, bounds), floating);
    }
    let new = content_window_size(floating.unwrap_or(size), asked, false, bounds);
    (new, Some(new))
}

/// The process's mode, read once (a complaint is printed once).
fn window_mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let (mode, complaint) = parse_mode(std::env::var("NATIV64_WINDOW").ok().as_deref());
        if let Some(c) = complaint {
            eprintln!("nativ64-gpu: wayland: {c}");
        }
        let (mode, complaint) =
            mode_with_size(mode, std::env::var("NATIV64_WINDOW_SIZE").ok().as_deref());
        if let Some(c) = complaint {
            eprintln!("nativ64-gpu: wayland: {c}");
        }
        mode
    })
}

/// The process's mode, read once; the line that says a mode is on, or a complaint, is printed
/// once.
fn told() -> Told {
    static TOLD: std::sync::OnceLock<Told> = std::sync::OnceLock::new();
    *TOLD.get_or_init(|| {
        let (told, complaint) = parse_told(std::env::var("NATIV64_WINDOW_TOLD").ok().as_deref());
        if let Some(c) = complaint {
            eprintln!("nativ64-gpu: wayland: {c}");
        }
        match told {
            Told::Window => {}
            Told::Own => eprintln!(
                "nativ64-gpu: wayland: NATIV64_WINDOW_TOLD=own: the title keeps the size it made its window at; the compositor's sizes only lay the picture out"
            ),
            Told::Size(w, h) => eprintln!(
                "nativ64-gpu: wayland: NATIV64_WINDOW_TOLD={w}x{h}: the title is told {w}x{h} at each new size; the compositor's sizes only lay the picture out"
            ),
        }
        told
    })
}

/// `passed_on` for the process's mode, with a line for a size that is not passed on as it is.
fn size_for_title(hwnd: usize, m: Msg, new: (i32, i32), content: bool) -> Option<Msg> {
    static KEPT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let mode = if content { told() } else { Told::Window };
    let out = passed_on(m, content, mode);
    if mode != Told::Window {
        let n = KEPT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        let said = match mode {
            Told::Size(w, h) => format!("the title is told {w}x{h}"),
            _ => "not passed to the title".into(),
        };
        eprintln!(
            "nativ64-gpu: wayland: window {hwnd:#x} is {}x{}: {said} (NATIV64_WINDOW_TOLD; {n} so far)",
            new.0, new.1
        );
    }
    out
}

/// The icon the window asks the compositor for, by its name in the icon theme: `var`
/// (`NATIV64_WINDOW_ICON`) unless it is empty.
/// Whether a window asks the compositor to hold off the screen saver and screen blanking
/// while it is shown: yes unless `var` (`NATIV64_IDLE_INHIBIT`) is `0`.
fn holds_off_idle(var: Option<&str>) -> bool {
    var.map(str::trim) != Some("0")
}

fn shown_icon(var: Option<&str>) -> Option<String> {
    var.map(str::trim)
        .filter(|v| !v.is_empty())
        .map(str::to_string)
}

/// `NATIV64_APP_ID`, else `default_app_id`.
fn app_id() -> String {
    std::env::var("NATIV64_APP_ID").unwrap_or_else(|_| default_app_id(window_mode()))
}

/// Room left for a title bar when sizing from an output rather than from bounds.
const TITLE_BAR: i32 = 40;

/// `NATIV64_KBM`: the keyboard/mouse sticks and triggers, on unless set to `0`.
fn kbm_enabled() -> bool {
    std::env::var("NATIV64_KBM").as_deref() != Ok("0")
}

// ---- Wayland state ----

struct Win {
    surface: wl_surface::WlSurface,
    xdg: XdgSurface,
    top: XdgToplevel,
    deco: Option<ZxdgToplevelDecorationV1>,
    /// Holds off the screen saver while the window is shown; gone with the window.
    idle: Option<ZwpIdleInhibitorV1>,
    size: (i32, i32),
    /// The first `xdg_surface.configure` has been acked: a buffer may be attached.
    configured: bool,
    /// Latest size hint and states from `xdg_toplevel.configure`, applied at the next
    /// `xdg_surface.configure`.
    pending: Option<((i32, i32), bool, bool)>,
    active: bool,
    /// The content surface, once asked for (see the module text).
    content: Option<Content>,
    /// `xdg_toplevel.configure_bounds`, when the compositor sent one.
    bounds: Option<(i32, i32)>,
    /// Whether the pending configure's states fix the size, and the last acked one's.
    pending_fixed: bool,
    fixed: bool,
    /// The pending configure's states by name, for the log.
    pending_states: String,
    /// Configures acked so far.
    configures: u32,
    /// The size the window last had while the compositor left the size to us (content
    /// windows): where a configure of 0x0 after a maximize or tiling returns it.
    floating: Option<(i32, i32)>,
    /// The size last logged, so a resize is logged once at its end.
    logged: (i32, i32),
}

/// A window's content surface and the toplevel's black backdrop.
struct Content {
    surface: wl_surface::WlSurface,
    sub: wl_subsurface::WlSubsurface,
    viewport: WpViewport,
    backdrop: WpViewport,
    black: wl_buffer::WlBuffer,
    /// Size of the buffers presented to `surface`, once told.
    source: Option<(u32, u32)>,
    /// The last layout applied (client size, fit rectangle), to log changes once.
    shown: Option<ShownFit>,
}

/// Lays out `win`'s content (if it has one) for its client size and commits the toplevel.
/// Only after the first configure is acked.
fn layout(hwnd: usize, win: &mut Win) {
    let Some(c) = win.content.as_mut() else {
        return;
    };
    if !win.configured {
        return;
    }
    let (w, h) = (win.size.0.max(1), win.size.1.max(1));
    c.backdrop.set_destination(w, h);
    win.surface.attach(Some(&c.black), 0, 0);
    win.surface.damage(0, 0, w, h);
    let fit = c
        .source
        .map(|(sw, sh)| aspect_fit(sw.max(1), sh.max(1), w as u32, h as u32));
    if let Some((x, y, fw, fh)) = fit {
        // the position applies at the toplevel's commit, the size at the content's next one
        c.sub.set_position(x as i32, y as i32);
        c.viewport.set_destination(fw as i32, fh as i32);
    }
    win.surface.commit();
    if remember_fit(&mut c.shown, ((w, h), fit), || {
        if gameinput::mnk::enabled() {
            ui::cancel();
        }
    }) {
        match (c.source, fit) {
            (Some((sw, sh)), Some((x, y, fw, fh))) => eprintln!(
                "nativ64-gpu: wayland: window {hwnd:#x} is {w}x{h}; content {sw}x{sh} shown at ({x},{y}) {fw}x{fh}"
            ),
            _ => eprintln!("nativ64-gpu: wayland: window {hwnd:#x} is {w}x{h}; content size not known yet"),
        }
    }
}

/// The black backdrop: one opaque black ARGB pixel in shared memory.
fn black_buffer(shm: &wl_shm::WlShm, qh: &QueueHandle<State>) -> Option<wl_buffer::WlBuffer> {
    pixel_buffer(shm, qh, 1, 1, &[0, 0, 0, 0xff])
}

fn pixel_buffer(
    shm: &wl_shm::WlShm,
    qh: &QueueHandle<State>,
    w: i32,
    h: i32,
    pixels: &[u8],
) -> Option<wl_buffer::WlBuffer> {
    use std::io::Write;
    use std::os::fd::{AsFd, FromRawFd, OwnedFd};
    // SAFETY: plain syscall with a NUL-terminated name.
    let fd = unsafe { libc::memfd_create(c"nativ64-black".as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return None;
    }
    // SAFETY: a descriptor we just made and own.
    let fd = unsafe { OwnedFd::from_raw_fd(fd) };
    std::fs::File::from(fd.try_clone().ok()?)
        .write_all(pixels)
        .ok()?;
    let pool = shm.create_pool(fd.as_fd(), w * h * 4, qh, ());
    let buffer = pool.create_buffer(0, w, h, w * 4, wl_shm::Format::Argb8888, qh, ());
    pool.destroy();
    Some(buffer)
}

/// The globals content surfaces need, bound at the first one.
struct Extra {
    subcompositor: wl_subcompositor::WlSubcompositor,
    viewporter: WpViewporter,
    black: wl_buffer::WlBuffer,
}

/// State of the ping queue: `xdg_wm_base.ping` needs nothing but the object itself.
struct Ping;

/// The helper thread answering `xdg_wm_base.ping`; stopped and joined on drop.
struct PingThread {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Drop for PingThread {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// How long the ping thread sleeps in `poll` before it re-checks its queue and the stop flag.
/// Short, because another thread (the title's pump, the Vulkan WSI) may read the shared socket
/// and park the `ping` in our queue without waking our `poll`.
const PING_POLL_MS: i32 = 20;

/// Wait until `fd` is readable or `timeout_ms` elapsed, WITHOUT holding a libwayland read intent
/// (a held intent makes every other reader of the connection wait for us).
fn wait_readable(fd: std::os::fd::RawFd, timeout_ms: i32) -> bool {
    let mut p = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: one valid pollfd for the duration of the call.
    unsafe { libc::poll(&mut p, 1, timeout_ms) > 0 }
}

/// One turn of the ping thread: answer what is queued, then read the socket if it has data.
/// Returns false when the connection is gone.
fn ping_step(conn: &Connection, queue: &mut EventQueue<Ping>, st: &mut Ping) -> bool {
    if queue.dispatch_pending(st).is_err() || flush(conn).is_err() {
        return false;
    }
    let Some(guard) = queue.prepare_read() else {
        // Events are pending in libwayland's own queue: let them be dispatched.
        std::thread::sleep(std::time::Duration::from_millis(2));
        return true;
    };
    // Poll before committing: the intent is only held for the instant of the read, so a busy
    // title thread can never be stuck behind us, nor we behind it for long.
    if !wait_readable(guard.connection_fd().as_raw_fd(), 0) {
        drop(guard);
        let fd = conn.backend().poll_fd().as_raw_fd();
        wait_readable(fd, PING_POLL_MS);
        return true;
    }
    match guard.read() {
        Err(wayland_client::backend::WaylandError::Io(e))
            if e.kind() == std::io::ErrorKind::WouldBlock =>
        {
            true
        }
        Err(_) => false,
        Ok(_) => true,
    }
}

/// Serve `queue` (the `xdg_wm_base` queue) until `stop` is set or the connection fails.
fn ping_loop(conn: Connection, mut queue: EventQueue<Ping>, stop: Arc<AtomicBool>) {
    let mut st = Ping;
    while !stop.load(Ordering::Relaxed) {
        if !ping_step(&conn, &mut queue, &mut st) {
            eprintln!("nativ64-gpu: wayland: ping thread stopped (connection lost)");
            return;
        }
    }
}

struct State {
    wm_base: Option<XdgWmBase>,
    compositor: Option<wl_compositor::WlCompositor>,
    deco_mgr: Option<ZxdgDecorationManagerV1>,
    /// `xdg_toplevel_icon_manager_v1`, where the compositor has it.
    icon_mgr: Option<XdgToplevelIconManagerV1>,
    /// `zwp_idle_inhibit_manager_v1`, where the compositor has it.
    idle_mgr: Option<ZwpIdleInhibitManagerV1>,
    keyboard: Option<wl_keyboard::WlKeyboard>,
    input: Input,
    /// Mouse look (`NATIV64_KBM`): both managers, independent of absolute UI input.
    look: Option<(ZwpRelativePointerManagerV1, ZwpPointerConstraintsV1)>,
    pointer: Option<Pointer>,
    hide_cursor: bool,
    arrow: Option<(wl_surface::WlSurface, wl_buffer::WlBuffer)>,
    key_surface: Option<wl_surface::WlSurface>,
    wins: HashMap<usize, Win>,
    out: Vec<Msg>,
    /// Without bounds: the smallest output's logical size less a title bar (content windows
    /// only; outputs are bound at the first content surface).
    limit: Option<(i32, i32)>,
    outputs: Vec<Output>,
    /// The output `NATIV64_OUTPUT` names (an index into `outputs`), found once the outputs are
    /// bound; `None` when it is not set or names none.
    fullscreen_on: Option<usize>,
}

/// A bound `wl_output`. It lives as long as the connection: nothing releases it (from version
/// 3 that would be `release`), as before.
struct Output {
    proxy: wl_output::WlOutput,
    /// The current mode in pixels, (0, 0) until it is known.
    mode: (i32, i32),
    scale: i32,
    /// The connector name (`name` event, version 4).
    name: Option<String>,
}

struct Live {
    queue: EventQueue<State>,
    state: State,
    globals: GlobalList,
    /// Bound at the first content surface; `Err` once binding failed.
    extra: Option<Result<Extra, ()>>,
}

pub struct WaylandBackend {
    conn: Connection,
    live: Option<Live>,
    ping: Option<PingThread>,
    /// A protocol or socket error happened: the backend stops dispatching.
    dead: bool,
}

impl WaylandBackend {
    /// Connect to the compositor named by the environment. An error, never a panic, when
    /// there is none.
    pub fn new() -> Result<WaylandBackend, WaylandError> {
        // `connect_to_env` panics inside libwayland-sys when the library is missing with
        // `dlopen`; the check below keeps that out of the picture.
        if std::env::var_os("WAYLAND_DISPLAY").is_none()
            && std::env::var_os("WAYLAND_SOCKET").is_none()
        {
            return Err(WaylandError::Connect("WAYLAND_DISPLAY is not set".into()));
        }
        let conn = std::panic::catch_unwind(Connection::connect_to_env)
            .map_err(|_| WaylandError::Connect("libwayland-client could not be loaded".into()))?
            .map_err(|e| WaylandError::Connect(e.to_string()))?;
        Ok(WaylandBackend {
            conn,
            live: None,
            ping: None,
            dead: false,
        })
    }

    /// Bind the globals and create the event queue (first use only). False when the
    /// compositor lacks what we need.
    fn ensure_live(&mut self) -> bool {
        if self.dead {
            return false;
        }
        if self.live.is_some() {
            return true;
        }
        let (globals, mut queue) = match registry_queue_init::<State>(&self.conn) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("nativ64-gpu: wayland: registry: {e}");
                self.dead = true;
                return false;
            }
        };
        let qh = queue.handle();
        let ping_queue = self.conn.new_event_queue::<Ping>();
        let mut state = State {
            wm_base: globals.bind(&ping_queue.handle(), 1..=6, ()).ok(),
            compositor: globals.bind(&qh, 1..=6, ()).ok(),
            deco_mgr: globals.bind(&qh, 1..=1, ()).ok(),
            icon_mgr: globals.bind(&qh, 1..=1, ()).ok(),
            idle_mgr: globals.bind(&qh, 1..=1, ()).ok(),
            keyboard: None,
            input: Input::new(kbm_enabled()).with_pc(gameinput::bindings::pc()),
            look: None,
            pointer: None,
            hide_cursor: hide_window_cursor(),
            arrow: None,
            key_surface: None,
            wins: HashMap::new(),
            out: Vec::new(),
            limit: None,
            outputs: Vec::new(),
            fullscreen_on: None,
        };
        if state.wm_base.is_none() || state.compositor.is_none() {
            eprintln!("nativ64-gpu: wayland: the compositor has no xdg_wm_base/wl_compositor");
            self.dead = true;
            return false;
        }
        if state.input.kbm {
            if gameinput::mnk::enabled() {
                // A wl_pointer cursor surface: no swap chain, lock or relative extension.
                state.arrow = (|| {
                    let shm: wl_shm::WlShm = globals.bind(&qh, 1..=1, ()).ok()?;
                    let mut pixels = Vec::new();
                    for y in 0..22 {
                        for x in 0..16 {
                            let edge = (x == 0 || x == y || y == 15) && x <= y && y <= 15;
                            let body = x <= y && y < 16 || (5..9).contains(&x) && y >= 12 && y < 21;
                            pixels.extend_from_slice(if edge {
                                &[0, 0, 0, 255]
                            } else if body {
                                &[255; 4]
                            } else {
                                &[0; 4]
                            });
                        }
                    }
                    Some((
                        state.compositor.as_ref()?.create_surface(&qh, ()),
                        pixel_buffer(&shm, &qh, 16, 22, &pixels)?,
                    ))
                })();
            }
            let rel = globals.bind::<ZwpRelativePointerManagerV1, _, _>(&qh, 1..=1, ());
            let lock = globals.bind::<ZwpPointerConstraintsV1, _, _>(&qh, 1..=1, ());
            match (rel, lock) {
                (Ok(r), Ok(l)) => state.look = Some((r, l)),
                (r, l) => {
                    eprintln!("nativ64-gpu: wayland: the compositor has no zwp_relative_pointer_manager_v1 or zwp_pointer_constraints_v1: keyboard sticks only, no mouse look");
                    if let Ok(r) = r {
                        r.destroy();
                    }
                    if let Ok(l) = l {
                        l.destroy();
                    }
                }
            }
        } else {
            eprintln!("nativ64-gpu: wayland: NATIV64_KBM=0: keyboard buttons only, no sticks, triggers or mouse");
        }
        // The seat proxy is kept by the queue; its capability events create the keyboard (and
        // the pointer, for cursor visibility and mouse input).
        let _seat: Option<wl_seat::WlSeat> = globals.bind(&qh, 1..=5, ()).ok();
        let _ = queue.roundtrip(&mut state);
        let stop = Arc::new(AtomicBool::new(false));
        let handle = {
            let (conn, stop) = (self.conn.clone(), stop.clone());
            std::thread::Builder::new()
                .name("nativ64-wl-ping".into())
                .spawn(move || ping_loop(conn, ping_queue, stop))
        };
        match handle {
            Ok(h) => {
                self.ping = Some(PingThread {
                    stop,
                    handle: Some(h),
                })
            }
            Err(e) => eprintln!("nativ64-gpu: wayland: ping thread: {e}"),
        }
        self.live = Some(Live {
            queue,
            state,
            globals,
            extra: None,
        });
        true
    }

    fn fail(&mut self, what: &str, e: impl std::fmt::Display) {
        eprintln!("nativ64-gpu: wayland: {what}: {e}");
        self.dead = true;
    }
}

impl WindowBackend for WaylandBackend {
    fn on_create(&mut self, hwnd: usize, w: i32, h: i32, title: &str) {
        if !self.ensure_live() {
            return;
        }
        let live = self.live.as_mut().unwrap();
        let qh = live.queue.handle();
        let st = &mut live.state;
        let (Some(comp), Some(base)) = (&st.compositor, &st.wm_base) else {
            return;
        };
        let surface = comp.create_surface(&qh, ());
        let xdg = base.get_xdg_surface(&surface, &qh, hwnd);
        let top = xdg.get_toplevel(&qh, hwnd);
        let shown = shown_title(std::env::var("NATIV64_WINDOW_TITLE").ok().as_deref(), title);
        top.set_title(shown.clone());
        top.set_app_id(app_id());
        // Applied with the first commit below. Without the protocol the compositor goes on
        // looking the icon up by the app id.
        let icon = shown_icon(std::env::var("NATIV64_WINDOW_ICON").ok().as_deref());
        let icon_set = match (&st.icon_mgr, &icon) {
            (Some(mgr), Some(name)) => {
                let i = mgr.create_icon(&qh, ());
                i.set_name(name.clone());
                mgr.set_icon(&top, Some(&i));
                i.destroy();
                "set"
            }
            (None, Some(_)) => "not set: the compositor has no xdg_toplevel_icon_manager_v1",
            (_, None) => "not asked for",
        };
        eprintln!(
            "nativ64-gpu: wayland: window {hwnd:#x} is called {shown:?} (the title's name {title:?}), icon {}: {icon_set}",
            icon.as_deref().unwrap_or("-")
        );
        let deco = st.deco_mgr.as_ref().map(|m| {
            let d = m.get_toplevel_decoration(&top, &qh, ());
            d.set_mode(zxdg_toplevel_decoration_v1::Mode::ServerSide);
            d
        });
        // A pad is not input to the compositor: without this the screen saver starts in the
        // middle of a session played on a controller. The compositor honours it only while
        // the window is visible.
        let wanted = holds_off_idle(std::env::var("NATIV64_IDLE_INHIBIT").ok().as_deref());
        let idle = match (&st.idle_mgr, wanted) {
            (Some(mgr), true) => Some(mgr.create_inhibitor(&surface, &qh, ())),
            _ => None,
        };
        eprintln!(
            "nativ64-gpu: wayland: window {hwnd:#x} {}",
            match (&idle, wanted) {
                (Some(_), _) => "holds off the screen saver while it is shown",
                (None, true) =>
                    "cannot hold off the screen saver: the compositor has no zwp_idle_inhibit_manager_v1",
                (None, false) => "leaves the screen saver alone (NATIV64_IDLE_INHIBIT=0)",
            }
        );
        // Initial commit without a buffer: the compositor answers with a configure.
        surface.commit();
        st.wins.insert(
            hwnd,
            Win {
                surface,
                xdg,
                top,
                deco,
                idle,
                size: (w, h),
                configured: false,
                pending: None,
                active: false,
                content: None,
                bounds: None,
                pending_fixed: false,
                fixed: false,
                pending_states: String::new(),
                configures: 0,
                floating: None,
                logged: (w, h),
            },
        );
        if let Err(e) = flush(&self.conn) {
            self.fail("flush", e);
        }
    }

    fn on_show(&mut self, hwnd: usize, visible: bool) {
        let Some(live) = self.live.as_mut() else {
            return;
        };
        let Some(win) = live.state.wins.get(&hwnd) else {
            return;
        };
        if !visible {
            // A null buffer unmaps the toplevel.
            win.surface.attach(None, 0, 0);
            win.surface.commit();
            let _ = flush(&self.conn);
        } else if win.content.is_some() {
            // A window with a content surface is mapped by its backdrop.
            let win = live.state.wins.get_mut(&hwnd).unwrap();
            layout(hwnd, win);
            let _ = flush(&self.conn);
        }
        // Otherwise showing needs nothing: the swapchain's next present maps the window.
    }

    fn on_destroy(&mut self, hwnd: usize) {
        let Some(live) = self.live.as_mut() else {
            return;
        };
        if let Some(w) = live.state.wins.remove(&hwnd) {
            if live
                .state
                .pointer
                .as_ref()
                .is_some_and(|p| p.lock.is_some() && p.surface.as_ref() == Some(&w.surface))
            {
                live.state.end_capture("window destroyed");
            }
            if let Some(c) = &w.content {
                // The content's wl_surface stays: the swap chain on it may outlive the window.
                c.viewport.destroy();
                c.sub.destroy();
                c.backdrop.destroy();
            }
            if let Some(i) = &w.idle {
                i.destroy();
            }
            if let Some(d) = &w.deco {
                d.destroy();
            }
            w.top.destroy();
            w.xdg.destroy();
            w.surface.destroy();
            let _ = flush(&self.conn);
        }
    }

    fn poll_events(&mut self) -> Vec<Msg> {
        let Some(live) = self.live.as_mut() else {
            return Vec::new();
        };
        if self.dead {
            return Vec::new();
        }
        if let Err(e) = pump(&self.conn, live, 0) {
            self.fail("connection lost", e);
            return Vec::new();
        }
        let qh = live.queue.handle();
        live.state.follow_title(&qh);
        std::mem::take(&mut live.state.out)
    }

    /// Pumps the main queue until the first configure of `hwnd` is acked or `timeout_ms`
    /// passes. Messages it produces wait for the next `poll_events`.
    fn wait_configured(&mut self, hwnd: usize, timeout_ms: u32) -> bool {
        let start = std::time::Instant::now();
        loop {
            if self.dead {
                return false;
            }
            let Some(live) = self.live.as_mut() else {
                return false;
            };
            match live.state.wins.get(&hwnd) {
                Some(w) if w.configured => return true,
                Some(_) => {}
                None => return false,
            }
            let left = u128::from(timeout_ms).saturating_sub(start.elapsed().as_millis());
            if left == 0 {
                return false;
            }
            if let Err(e) = pump(&self.conn, live, left.min(50) as i32) {
                self.fail("connection lost", e);
                return false;
            }
        }
    }

    fn content_surface(&mut self, hwnd: usize) -> Option<RawSurface> {
        if !self.wait_configured(hwnd, 2000) {
            eprintln!(
                "nativ64-gpu: wayland: no configure for window {hwnd:#x}: no content surface"
            );
            return None;
        }
        let live = self.live.as_mut()?;
        let qh = live.queue.handle();
        if live.extra.is_none() {
            let bound = (|| {
                let subcompositor = live.globals.bind(&qh, 1..=1, ()).ok()?;
                let viewporter = live.globals.bind(&qh, 1..=1, ()).ok()?;
                let shm: wl_shm::WlShm = live.globals.bind(&qh, 1..=1, ()).ok()?;
                let black = black_buffer(&shm, &qh)?;
                Some(Extra {
                    subcompositor,
                    viewporter,
                    black,
                })
            })();
            if bound.is_none() {
                eprintln!("nativ64-gpu: wayland: no wl_subcompositor, wp_viewporter or wl_shm: no content surface");
            }
            live.extra = Some(bound.ok_or(()));
            // the outputs, for a window size when the compositor gives no bounds, and their
            // names for NATIV64_OUTPUT
            let names: Vec<(u32, u32)> = live.globals.contents().with_list(|l| {
                l.iter()
                    .filter(|g| g.interface == "wl_output")
                    .map(|g| (g.name, g.version))
                    .collect()
            });
            for (name, version) in names {
                let proxy: wl_output::WlOutput =
                    live.globals.registry().bind(name, version.min(4), &qh, ());
                live.state.outputs.push(Output {
                    proxy,
                    mode: (0, 0),
                    scale: 1,
                    name: None,
                });
            }
            let _ = live.queue.roundtrip(&mut live.state);
            let asked = std::env::var("NATIV64_OUTPUT").ok();
            if asked.as_deref().is_some_and(|v| !v.trim().is_empty()) {
                // A compositor sends the name with the rest of the burst a bind answers, so the
                // roundtrip above has it; one that sends it later gets one more.
                let st = &live.state;
                if st
                    .outputs
                    .iter()
                    .any(|o| o.proxy.version() >= 4 && o.name.is_none())
                {
                    let _ = live.queue.roundtrip(&mut live.state);
                }
                let st = &mut live.state;
                let names: Vec<Option<&str>> =
                    st.outputs.iter().map(|o| o.name.as_deref()).collect();
                let (picked, complaint) = pick_output(asked.as_deref(), &names);
                if let Some(c) = complaint {
                    eprintln!("nativ64-gpu: wayland: {c}");
                }
                st.fullscreen_on = picked;
            }
        }
        let Some(Ok(extra)) = &live.extra else {
            return None;
        };
        let st = &mut live.state;
        let comp = st.compositor.as_ref()?;
        let win = st.wins.get_mut(&hwnd)?;
        if win.content.is_none() {
            let surface = comp.create_surface(&qh, ());
            let sub = extra
                .subcompositor
                .get_subsurface(&surface, &win.surface, &qh, ());
            // the swap chain's presents show at once, not at the toplevel's next commit
            sub.set_desync();
            let region = comp.create_region(&qh, ());
            surface.set_input_region(Some(&region));
            region.destroy();
            let viewport = extra.viewporter.get_viewport(&surface, &qh, ());
            surface.commit();
            let backdrop = extra.viewporter.get_viewport(&win.surface, &qh, ());
            win.content = Some(Content {
                surface,
                sub,
                viewport,
                backdrop,
                black: extra.black.clone(),
                source: None,
                shown: None,
            });
            // NATIV64_OUTPUT: full screen there, whatever NATIV64_WINDOW says
            let target = st.fullscreen_on.map(|i| &st.outputs[i]);
            let mode = if target.is_some() {
                Mode::Fullscreen
            } else {
                window_mode()
            };
            let before = win.configures;
            // the bounds of the configure acked already, else the outputs' estimate
            let (bounds, from) = match (win.bounds, st.limit) {
                (Some(b), _) => (Some(b), "configure_bounds"),
                (None, Some(l)) => (Some(l), "the smallest output less a title bar"),
                (None, None) => (None, "none known"),
            };
            if let Some(o) = target {
                // the id set at creation is the windowed or the plain full screen one, and
                // either would bring back what a window elsewhere was left at; the window is not
                // mapped yet, so the compositor sees this one when it is
                let id = app_id();
                let id = match std::env::var("NATIV64_APP_ID") {
                    Err(_) => {
                        let own = output_app_id(o.name.as_deref());
                        if own != id {
                            win.top.set_app_id(own.clone());
                        }
                        own
                    }
                    Ok(_) => id,
                };
                let (w, h) = o.mode;
                eprintln!(
                    "nativ64-gpu: wayland: window {hwnd:#x} fullscreen on output {}: {} (NATIV64_OUTPUT; NATIV64_WINDOW gives {:?}; app id {id})",
                    o.name.as_deref().unwrap_or("-"),
                    if w > 0 { format!("{w}x{h}") } else { "mode not known".into() },
                    window_mode(),
                );
            }
            match mode {
                Mode::Fullscreen => win.top.set_fullscreen(target.map(|o| &o.proxy)),
                Mode::Maximized => win.top.set_maximized(),
                Mode::Windowed(_) => {}
            }
            if let Mode::Windowed(asked) = mode {
                let (size, why) = windowed_size(asked, bounds);
                let fmt = |s: Option<(i32, i32)>| s.map_or("-".into(), |(w, h)| format!("{w}x{h}"));
                eprintln!(
                    "nativ64-gpu: wayland: window {hwnd:#x} windowed: {}, {why} (asked {}, bounds {} from {from}, title's size {}, app id {})",
                    fmt(Some(size)),
                    asked.map_or("automatic".into(), |a| fmt(Some(a))),
                    fmt(bounds),
                    fmt(Some(win.size)),
                    app_id(),
                );
                win.floating = Some(size);
                if let Some((m, new)) = size_msg(hwnd, win.size, size, false) {
                    win.size = new;
                    st.out.extend(size_for_title(hwnd, m, new, true));
                }
                win.logged = win.size;
                layout(hwnd, win);
            } else {
                // where leaving maximized or full screen with a configure of 0x0 goes
                win.floating = Some(windowed_size(None, bounds).0);
            }
            if let Err(e) = flush(&self.conn) {
                self.fail("flush", e);
                return None;
            }
            if !matches!(mode, Mode::Windowed(_)) {
                // mapped by the configure that answers (its handler lays the window out)
                let start = std::time::Instant::now();
                loop {
                    let live = self.live.as_mut()?;
                    let w = live.state.wins.get(&hwnd)?;
                    if w.configures > before && w.fixed {
                        break;
                    }
                    if start.elapsed().as_millis() > 1000 {
                        eprintln!(
                            "nativ64-gpu: wayland: window {hwnd:#x}: no {mode:?} configure in 1 s"
                        );
                        let w = live.state.wins.get_mut(&hwnd)?;
                        let bounds = w.bounds.unwrap_or((1280, 720));
                        w.size = content_window_size(w.size, (0, 0), false, bounds);
                        layout(hwnd, w);
                        break;
                    }
                    if let Err(e) = pump(&self.conn, live, 50) {
                        self.fail("connection lost", e);
                        return None;
                    }
                }
                let _ = flush(&self.conn);
            }
        }
        let c = self
            .live
            .as_ref()?
            .state
            .wins
            .get(&hwnd)?
            .content
            .as_ref()?;
        Some(RawSurface::Wayland {
            display: self.conn.backend().display_ptr().cast(),
            surface: c.surface.id().as_ptr().cast(),
        })
    }

    fn set_content_size(&mut self, hwnd: usize, width: u32, height: u32) {
        let Some(live) = self.live.as_mut() else {
            return;
        };
        let Some(win) = live.state.wins.get_mut(&hwnd) else {
            return;
        };
        let Some(c) = win.content.as_mut() else {
            return;
        };
        c.source = Some((width, height));
        layout(hwnd, win);
        let _ = flush(&self.conn);
    }

    fn surface(&self, hwnd: usize) -> Option<RawSurface> {
        let w = self.live.as_ref()?.state.wins.get(&hwnd)?;
        Some(RawSurface::Wayland {
            display: self.conn.backend().display_ptr().cast(),
            surface: w.surface.id().as_ptr().cast(),
        })
    }

    fn client_size(&self, hwnd: usize) -> Option<(i32, i32)> {
        Some(self.live.as_ref()?.state.wins.get(&hwnd)?.size)
    }
}

/// Dispatches what is queued, flushes, reads what arrives within `timeout_ms` and dispatches
/// it.
fn pump(conn: &Connection, live: &mut Live, timeout_ms: i32) -> Result<(), String> {
    live.queue
        .dispatch_pending(&mut live.state)
        .map_err(|e| e.to_string())?;
    flush(conn)?;
    if let Some(guard) = live.queue.prepare_read() {
        let mut p = libc::pollfd {
            fd: guard.connection_fd().as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: one valid pollfd.
        if unsafe { libc::poll(&mut p, 1, timeout_ms) } > 0 {
            match guard.read() {
                Err(wayland_client::backend::WaylandError::Io(e))
                    if e.kind() == std::io::ErrorKind::WouldBlock => {}
                Err(e) => return Err(e.to_string()),
                Ok(_) => {}
            }
        } else {
            drop(guard);
        }
    }
    live.queue
        .dispatch_pending(&mut live.state)
        .map(|_| ())
        .map_err(|e| e.to_string())
}

/// Flush the outgoing requests; a full socket (`EAGAIN`) is not an error, the rest goes out
/// at the next poll.
fn flush(conn: &Connection) -> Result<(), String> {
    match conn.flush() {
        Err(wayland_client::backend::WaylandError::Io(e))
            if e.kind() == std::io::ErrorKind::WouldBlock =>
        {
            Ok(())
        }
        Err(e) => Err(e.to_string()),
        Ok(()) => Ok(()),
    }
}

delegate_noop!(State: ignore wl_compositor::WlCompositor);
delegate_noop!(State: ignore wl_surface::WlSurface);
delegate_noop!(State: ignore ZxdgDecorationManagerV1);
delegate_noop!(State: ignore ZxdgToplevelDecorationV1);
delegate_noop!(State: ignore XdgToplevelIconManagerV1);
delegate_noop!(State: XdgToplevelIconV1);
delegate_noop!(State: ignore ZwpIdleInhibitManagerV1);
delegate_noop!(State: ZwpIdleInhibitorV1);
delegate_noop!(State: ignore wl_subcompositor::WlSubcompositor);
delegate_noop!(State: ignore wl_subsurface::WlSubsurface);
delegate_noop!(State: ignore WpViewporter);
delegate_noop!(State: ignore WpViewport);
delegate_noop!(State: ignore wl_shm::WlShm);
delegate_noop!(State: ignore wl_shm_pool::WlShmPool);
delegate_noop!(State: ignore wl_buffer::WlBuffer);
delegate_noop!(State: ignore wl_region::WlRegion);
delegate_noop!(State: ignore ZwpRelativePointerManagerV1);
delegate_noop!(State: ignore ZwpPointerConstraintsV1);

impl Dispatch<wl_output::WlOutput, ()> for State {
    fn event(
        st: &mut Self,
        output: &wl_output::WlOutput,
        event: wl_output::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let Some(o) = st.outputs.iter_mut().find(|o| &o.proxy == output) else {
            return;
        };
        match event {
            wl_output::Event::Mode {
                flags: WEnum::Value(f),
                width,
                height,
                ..
            } if f.contains(wl_output::Mode::Current) => o.mode = (width, height),
            wl_output::Event::Scale { factor } => o.scale = factor.max(1),
            // version 4, sent once after the bind, before its `done`
            wl_output::Event::Name { name } => o.name = Some(name),
            wl_output::Event::Done => {
                // logical sizes (integer scale only: wl_output knows no fractional one)
                st.limit = st
                    .outputs
                    .iter()
                    .filter(|o| o.mode.0 > 0)
                    .map(|o| (o.mode.0 / o.scale, o.mode.1 / o.scale - TITLE_BAR))
                    .min_by_key(|s| s.0 as i64 * s.1 as i64);
            }
            _ => {}
        }
    }
}

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for State {
    fn event(
        _: &mut Self,
        _: &wl_registry::WlRegistry,
        _: wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

/// The seat pointer controls the cursor even when mouse input is disabled.
struct Pointer {
    pointer: wl_pointer::WlPointer,
    relative: Option<ZwpRelativePointerV1>,
    serial: u32,
    xy: [f64; 2],
    shown: bool,
    scroll: ScrollFrame,
    session: Option<ui::Session>,
    surface: Option<wl_surface::WlSurface>,
    lock: Option<ZwpLockedPointerV1>,
}

fn needs_seat_pointer(hide_cursor: bool, mouse_look: bool, menu_input: bool) -> bool {
    hide_cursor || mouse_look || menu_input
}

// A menu hit moves widget focus, not a title cursor. The map has its own reticle.
fn wants_ui_arrow(hide_cursor: bool, mode: Option<ui::Mode>, shown: bool, locked: bool) -> bool {
    if hide_cursor {
        mode == Some(ui::Mode::Menu)
    } else {
        // Legacy: leave an installed arrow alone until a lock is requested.
        mode.is_some() || shown && !locked
    }
}

impl State {
    fn update_ui(&mut self) -> Option<ui::Session> {
        let p = self.pointer.as_mut()?;
        let session = if p.surface.is_some()
            && self.key_surface == p.surface
            && self
                .input
                .ui_route(p.lock.is_some(), gameinput::mnk::enabled())
        {
            ui::session()
        } else {
            None
        };
        if session != p.session {
            p.scroll = ScrollFrame::default();
            p.session = session;
        }
        let arrow = wants_ui_arrow(
            self.hide_cursor,
            session.map(ui::Session::mode),
            p.shown,
            p.lock.is_some(),
        );
        if arrow && !p.shown {
            if let Some((surface, buffer)) = &self.arrow {
                p.pointer.set_cursor(p.serial, Some(surface), 0, 0);
                surface.attach(Some(buffer), 0, 0);
                surface.damage(0, 0, 16, 22);
                surface.commit();
                p.shown = true;
            }
        } else if !arrow && p.shown {
            p.pointer.set_cursor(p.serial, None, 0, 0);
            p.shown = false;
        }
        session
    }
    fn scroll_frame(&mut self, key: ui::Session) -> Option<&mut ScrollFrame> {
        let pos = self.pointer_position();
        self.pointer.as_mut()?.scroll.start_axis(key, pos)
    }
    fn pointer_position(&self) -> Option<ui::Position> {
        let p = self.pointer.as_ref()?;
        let surface = p.surface.as_ref()?;
        let c = self.wins.values().find(|w| &w.surface == surface)?.content.as_ref()?;
        fitted(p.xy, c.shown?.1?, c.source?)
    }
    fn report_motion(&mut self, key: ui::Session) {
        let pos = self.pointer_position();
        ui::motion(key, pos);
        if let Some(p) = self.pointer.as_mut() {
            p.scroll.observe_pointer(key, pos);
        }
    }

    fn act(&mut self, want: Want, qh: &QueueHandle<Self>) {
        match want {
            Want::Nothing => {}
            Want::Publish => self.input.publish_keys(),
            Want::Capture if gameinput::mnk::enabled() && gameinput::mnk::in_menu() => {}
            Want::Capture => self.start_capture(qh),
            Want::Release(why) => self.end_capture(why),
        }
    }

    /// Asks the compositor to lock the pointer where it is (once; the `locked` event starts the
    /// capture).
    fn start_capture(&mut self, qh: &QueueHandle<Self>) {
        let (Some(p), Some((_, constraints))) = (self.pointer.as_mut(), &self.look) else {
            return;
        };
        let Some(surface) = &p.surface else {
            return;
        };
        if p.lock.is_none() {
            p.lock = Some(constraints.lock_pointer(
                surface,
                &p.pointer,
                None,
                zwp_pointer_constraints_v1::Lifetime::Oneshot,
                qh,
                (),
            ));
        }
    }

    /// Ends the capture (or the request for one): the lock goes, the mouse lets go of
    /// everything, the cursor is free again. Publishes the buttons and axes in any case.
    fn end_capture(&mut self, why: &str) {
        let Some(lock) = self.pointer.as_mut().and_then(|p| p.lock.take()) else {
            self.input.publish_keys();
            return;
        };
        lock.destroy();
        if self.input.captured {
            self.input.set_captured(false);
            gameinput::set_mouse_captured(false, why);
        }
        self.input.publish_keys();
    }

    /// Darner's mode: lets the mouse go while the title shows a menu, and takes it back when
    /// it is over (see the module's notes). Called at every `poll_events`.
    fn follow_title(&mut self, qh: &QueueHandle<Self>) {
        self.update_ui();
        if !gameinput::mnk::enabled() || !self.input.kbm || !self.input.mouse_look {
            return;
        }
        let pending = self.pointer.as_ref().is_some_and(|p| p.lock.is_some());
        if gameinput::mnk::in_menu() {
            if pending {
                self.end_capture("a menu of the title's; back when it closes");
            }
        } else if self.input.resume && self.input.focused && !pending {
            self.start_capture(qh);
        }
    }

    /// The seat lost its pointer, or the backend gives it up.
    fn drop_pointer(&mut self) {
        if gameinput::mnk::enabled() {
            ui::cancel();
        }
        self.end_capture("pointer gone");
        if let Some(p) = self.pointer.take() {
            if let Some(relative) = p.relative {
                relative.destroy();
            }
            if p.pointer.version() >= 3 {
                p.pointer.release();
            }
        }
        self.input.mouse_look = false;
    }
}

impl Dispatch<wl_seat::WlSeat, ()> for State {
    fn event(
        st: &mut Self,
        seat: &wl_seat::WlSeat,
        event: wl_seat::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        let wl_seat::Event::Capabilities { capabilities } = event else {
            return;
        };
        let caps = match capabilities {
            WEnum::Value(c) => c,
            WEnum::Unknown(_) => wl_seat::Capability::empty(),
        };
        let has = caps.contains(wl_seat::Capability::Keyboard);
        match (has, st.keyboard.is_some()) {
            (true, false) => st.keyboard = Some(seat.get_keyboard(qh, ())),
            (false, true) => {
                if let Some(k) = st.keyboard.take() {
                    if k.version() >= 3 {
                        k.release();
                    }
                }
                st.key_surface = None;
                st.input.focused = false;
                if gameinput::mnk::enabled() {
                    ui::cancel();
                }
                let want = st.input.keyboard_left();
                st.act(want, qh);
                super::key_event(super::KeyEvent::Focus(false));
            }
            _ => {}
        }
        // Hiding the compositor cursor needs enter serials, not mouse-look extensions.
        let pointer = caps.contains(wl_seat::Capability::Pointer);
        match (pointer, st.pointer.is_some(), &st.look) {
            (true, false, look)
                if needs_seat_pointer(
                    st.hide_cursor,
                    look.is_some(),
                    st.input.kbm && gameinput::mnk::enabled(),
                ) =>
            {
                let p = seat.get_pointer(qh, ());
                let relative = look
                    .as_ref()
                    .map(|(r, _)| r.get_relative_pointer(&p, qh, ()));
                st.pointer = Some(Pointer {
                    pointer: p,
                    relative,
                    serial: 0,
                    xy: [0.; 2],
                    shown: false,
                    scroll: Default::default(),
                    session: None,
                    surface: None,
                    lock: None,
                });
                st.input.mouse_look = look.is_some();
            }
            (false, true, _) => st.drop_pointer(),
            _ => {}
        }
    }
}

impl Dispatch<wl_keyboard::WlKeyboard, ()> for State {
    fn event(
        st: &mut Self,
        _: &wl_keyboard::WlKeyboard,
        event: wl_keyboard::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        match event {
            // The keymap fd is dropped (closed) with the event: raw evdev codes are used.
            wl_keyboard::Event::Keymap { .. } => {}
            wl_keyboard::Event::Enter { keys, surface, .. } => {
                st.key_surface = Some(surface);
                st.input.pressed.clear();
                st.input.focused = true;
                super::key_event(super::KeyEvent::Focus(true));
                for c in keys.as_chunks::<4>().0 {
                    let code = u32::from_ne_bytes(*c);
                    apply_key(&mut st.input.pressed, code, true);
                    super::key_event(super::KeyEvent::Held(code));
                }
                st.input.publish_keys();
            }
            wl_keyboard::Event::Leave { .. } => {
                st.input.focused = false;
                st.key_surface = None;
                st.input.focused = false;
                if gameinput::mnk::enabled() {
                    ui::cancel();
                }
                let want = st.input.keyboard_left();
                st.act(want, qh);
                super::key_event(super::KeyEvent::Focus(false));
            }
            wl_keyboard::Event::Key { key, state, .. } => {
                let down = matches!(state, WEnum::Value(wl_keyboard::KeyState::Pressed));
                if matches!(
                    state,
                    WEnum::Value(wl_keyboard::KeyState::Pressed | wl_keyboard::KeyState::Released)
                ) {
                    super::key_event(super::KeyEvent::Key { code: key, down });
                }
                let want = st.input.key(key, down);
                st.act(want, qh);
            }
            _ => {}
        }
    }
}

impl Dispatch<wl_pointer::WlPointer, ()> for State {
    fn event(
        st: &mut Self,
        pointer: &wl_pointer::WlPointer,
        event: wl_pointer::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_pointer::Event::Enter {
                surface,
                serial,
                surface_x,
                surface_y,
            } => {
                if let Some(p) = st.pointer.as_mut() {
                    if st.hide_cursor {
                        pointer.set_cursor(serial, None, 0, 0);
                    }
                    p.serial = serial;
                    p.xy = [surface_x, surface_y];
                    p.shown = false;
                    p.surface = Some(surface);
                }
                if let Some(key) = st.update_ui() {
                    st.report_motion(key);
                }
            }
            wl_pointer::Event::Motion {
                surface_x,
                surface_y,
                ..
            } => {
                if let Some(p) = st.pointer.as_mut() {
                    p.xy = [surface_x, surface_y];
                }
                if let Some(key) = st.update_ui() {
                    st.report_motion(key);
                }
            }
            wl_pointer::Event::Leave { .. } => {
                if let Some(p) = st.pointer.as_mut() {
                    if p.session.take().is_some() {
                        ui::cancel();
                    }
                    p.shown = false;
                    p.scroll = Default::default();
                    p.surface = None;
                }
            }
            wl_pointer::Event::Button { button, state, .. } => {
                let down = matches!(state, WEnum::Value(wl_pointer::ButtonState::Pressed));
                if let Some(key) = st.update_ui() {
                    st.report_motion(key);
                    st.input.swallow(button, down);
                    ui::button(key, button, down);
                    return;
                }
                if gameinput::mnk::enabled() && gameinput::mnk::in_menu() {
                    st.input.swallow(button, down);
                    return;
                }
                let want = st.input.button(button, down);
                st.act(want, qh);
            }
            // The wheel (PC map, captured): notches from `axis_discrete` where the pointer
            // sends it (version 5), else one per `axis` event. Wayland's positive is toward
            // the player.
            wl_pointer::Event::AxisDiscrete {
                axis: WEnum::Value(wl_pointer::Axis::VerticalScroll),
                discrete,
            } => {
                if let Some(key) = st.update_ui() {
                    if let Some(f) = st.scroll_frame(key) {
                        let n = f.discrete.unwrap_or(0);
                        f.discrete = Some(n.saturating_add(discrete));
                    }
                } else if st.input.wheel(discrete.saturating_neg()) {
                    gameinput::add_wheel(discrete.saturating_neg());
                }
            }
            wl_pointer::Event::Axis {
                axis: WEnum::Value(wl_pointer::Axis::VerticalScroll),
                value,
                ..
            } => {
                if let Some(key) = st.update_ui() {
                    let Some(f) = st.scroll_frame(key) else {
                        return;
                    };
                    f.value += value;
                    if pointer.version() < 5 {
                        f.deliver(key);
                    }
                } else if pointer.version() < 5 {
                    let n = -value.signum() as i32;
                    if value != 0. && st.input.wheel(n) {
                        gameinput::add_wheel(n);
                    }
                }
            }
            wl_pointer::Event::Frame => {
                if let Some(key) = st.update_ui() {
                    let pos = st.pointer_position();
                    if let Some(p) = st.pointer.as_mut() {
                        p.scroll.end_frame(key, pos);
                    }
                }
            }
            _ => {}
        }
    }
}

impl Dispatch<ZwpRelativePointerV1, ()> for State {
    fn event(
        st: &mut Self,
        _: &ZwpRelativePointerV1,
        event: zwp_relative_pointer_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let zwp_relative_pointer_v1::Event::RelativeMotion {
            dx_unaccel,
            dy_unaccel,
            ..
        } = event
        {
            if st.input.captured {
                gameinput::add_mouse_motion(dx_unaccel, dy_unaccel);
            }
        }
    }
}

impl Dispatch<ZwpLockedPointerV1, ()> for State {
    fn event(
        st: &mut Self,
        lock: &ZwpLockedPointerV1,
        event: zwp_locked_pointer_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let ours = st
            .pointer
            .as_ref()
            .is_some_and(|p| p.lock.as_ref() == Some(lock));
        match event {
            zwp_locked_pointer_v1::Event::Locked if ours => {
                st.input.set_captured(true);
                gameinput::set_mouse_captured(true, "pointer locked; F11 releases");
            }
            // A one-shot lock is over for good (focus moved, the compositor's own escape):
            // the object only waits to be destroyed.
            zwp_locked_pointer_v1::Event::Unlocked if ours => {
                st.end_capture("the compositor ended the lock")
            }
            _ => {}
        }
    }
}

impl Dispatch<XdgWmBase, ()> for Ping {
    fn event(
        _: &mut Self,
        base: &XdgWmBase,
        event: xdg_wm_base::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_wm_base::Event::Ping { serial } = event {
            base.pong(serial);
        }
    }
}

impl Dispatch<XdgSurface, usize> for State {
    fn event(
        st: &mut Self,
        xdg: &XdgSurface,
        event: xdg_surface::Event,
        &hwnd: &usize,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_surface::Event::Configure { serial } = event {
            xdg.ack_configure(serial);
            let Some(win) = st.wins.get_mut(&hwnd) else {
                return;
            };
            win.configured = true;
            win.configures += 1;
            win.fixed = win.pending_fixed;
            if let Some((asked, active, maximized)) = win.pending.take() {
                // a window with a content surface stays inside its output, and a configure
                // that leaves the size to us after a maximize returns it to its floating size
                let hint = match (&win.content, st.limit) {
                    (Some(_), limit) => {
                        let bounds = win.bounds.or(limit).unwrap_or((1280, 720));
                        let (size, floating) =
                            content_configure(win.size, win.floating, asked, win.fixed, bounds);
                        win.floating = floating;
                        size
                    }
                    (None, _) => asked,
                };
                if let Some((m, new)) = size_msg(hwnd, win.size, hint, maximized) {
                    win.size = new;
                    st.out
                        .extend(size_for_title(hwnd, m, new, win.content.is_some()));
                }
                // who resized the window: once per change, at the end of an interactive resize
                if win.size != win.logged && !win.pending_states.contains("resizing") {
                    let b = win
                        .bounds
                        .map_or("none".into(), |(w, h)| format!("{w}x{h}"));
                    eprintln!(
                        "nativ64-gpu: wayland: window {hwnd:#x} configure {}x{} [{}] bounds {b}: {}x{} -> {}x{}",
                        asked.0, asked.1, win.pending_states, win.logged.0, win.logged.1, win.size.0, win.size.1
                    );
                    win.logged = win.size;
                }
                if let Some(m) = activate_msg(hwnd, win.active, active) {
                    st.out.push(m);
                }
                win.active = active;
            }
            layout(hwnd, win);
        }
    }
}

impl Dispatch<XdgToplevel, usize> for State {
    fn event(
        st: &mut Self,
        _: &XdgToplevel,
        event: xdg_toplevel::Event,
        &hwnd: &usize,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            xdg_toplevel::Event::Configure {
                width,
                height,
                states,
            } => {
                if let Some(win) = st.wins.get_mut(&hwnd) {
                    let (active, maximized) = decode_states(&states);
                    win.pending = Some(((width, height), active, maximized));
                    win.pending_fixed = fixed_size(&states);
                    win.pending_states = state_names(&states);
                }
            }
            xdg_toplevel::Event::ConfigureBounds { width, height } => {
                if let Some(win) = st.wins.get_mut(&hwnd) {
                    win.bounds = (width > 0 && height > 0).then_some((width, height));
                }
            }
            xdg_toplevel::Event::Close => {
                st.out.push(Msg::new(hwnd, WM_CLOSE, 0, 0));
                // Not in this crate's tests: a close there would end the test run.
                #[cfg(not(test))]
                nativ64::windowing::end_after_close();
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cursor_hiding_needs_enter_events_even_without_mouse_input() {
        assert!(needs_seat_pointer(true, false, false));
        assert!(!needs_seat_pointer(false, false, false));
        assert!(needs_seat_pointer(false, true, false));
        assert!(needs_seat_pointer(false, false, true));
    }

    #[test]
    fn only_a_clickable_menu_needs_the_wayland_arrow() {
        use ui::Mode::{Map, Menu};
        assert!(wants_ui_arrow(true, Some(Menu), false, false));
        assert!(!wants_ui_arrow(true, Some(Map), true, false));
        assert!(!wants_ui_arrow(true, None, true, false)); // menu closed before capture
        assert!(!wants_ui_arrow(true, None, false, false)); // F11
        assert!(wants_ui_arrow(false, Some(Map), false, false));
        assert!(wants_ui_arrow(false, None, true, false));
        assert!(!wants_ui_arrow(false, None, true, true));
    }

    #[test]
    fn states_decode() {
        let bytes: Vec<u8> = [1u32, 4, 7].iter().flat_map(|v| v.to_ne_bytes()).collect();
        assert_eq!(decode_states(&bytes), (true, true));
        assert_eq!(decode_states(&[]), (false, false));
        assert_eq!(decode_states(&3u32.to_ne_bytes()), (false, false));
    }

    #[test]
    fn size_hint_to_wm_size() {
        // A zero hint keeps the size: no message.
        assert!(size_msg(7, (640, 480), (0, 0), false).is_none());
        assert!(size_msg(7, (640, 480), (640, 480), false).is_none());
        let (m, new) = size_msg(7, (640, 480), (800, 0), false).unwrap();
        assert_eq!(new, (800, 480));
        assert_eq!((m.hwnd, m.message, m.wparam), (7, WM_SIZE, SIZE_RESTORED));
        assert_eq!(m.lparam, 800 | (480 << 16));
        let (m, _) = size_msg(7, (640, 480), (1920, 1080), true).unwrap();
        assert_eq!(m.wparam, SIZE_MAXIMIZED);
    }

    #[test]
    fn a_typed_size_makes_a_window_of_that_size() {
        let max = Mode::Maximized;
        assert_eq!(mode_with_size(max, None), (max, None));
        assert_eq!(
            mode_with_size(Mode::Fullscreen, Some(" ")),
            (Mode::Fullscreen, None)
        );
        assert_eq!(
            mode_with_size(max, Some("1920x1080")),
            (Mode::Windowed(Some((1920, 1080))), None)
        );
        assert_eq!(
            mode_with_size(Mode::Fullscreen, Some(" 3000X1300 ")),
            (Mode::Windowed(Some((3000, 1300))), None)
        );
        let (mode, complaint) = mode_with_size(Mode::Windowed(None), Some("big"));
        assert_eq!(mode, Mode::Windowed(None));
        assert_eq!(
            complaint.unwrap(),
            "NATIV64_WINDOW_SIZE=\"big\" is not WxH (1920x1080): the window opens as NATIV64_WINDOW says"
        );
    }

    #[test]
    fn a_title_that_keeps_its_size_is_not_told_a_new_one() {
        assert_eq!(parse_told(None), (Told::Window, None));
        assert_eq!(parse_told(Some("window")), (Told::Window, None));
        assert_eq!(parse_told(Some(" own ")), (Told::Own, None));
        assert_eq!(
            parse_told(Some("3440x1412")),
            (Told::Size(3440, 1412), None)
        );
        let (told, complaint) = parse_told(Some("1"));
        assert_eq!(told, Told::Window);
        assert_eq!(
            complaint.unwrap(),
            "NATIV64_WINDOW_TOLD=\"1\" is not one of window, own, WxH: the title is told its window's size"
        );
        let (m, _) = size_msg(7, (3840, 2160), (1920, 1080), true).unwrap();
        // told by default, and a window without a content surface always
        assert_eq!(passed_on(m, true, Told::Window), Some(m));
        assert_eq!(passed_on(m, false, Told::Own), Some(m));
        assert_eq!(passed_on(m, false, Told::Size(3440, 1412)), Some(m));
        // the title's own window: nothing, or the size named
        assert_eq!(passed_on(m, true, Told::Own), None);
        let other = passed_on(m, true, Told::Size(3440, 1412)).unwrap();
        assert_eq!(
            (other.hwnd, other.message, other.wparam),
            (7, WM_SIZE, SIZE_MAXIMIZED)
        );
        assert_eq!(other.lparam, 3440 | (1412 << 16));
    }

    #[test]
    fn content_windows_stay_inside_their_bounds() {
        let b = (3440, 1412);
        // the compositor fixes the size: exactly that
        assert_eq!(
            content_window_size((3840, 2160), (3440, 1440), true, b),
            (3440, 1440)
        );
        // the client chooses: a size larger than the bounds becomes the largest 16:9 inside
        assert_eq!(
            content_window_size((3840, 2160), (0, 0), false, b),
            (2510, 1412)
        );
        // a remembered floating size larger than the bounds too
        assert_eq!(
            content_window_size((1280, 720), (3840, 2160), false, b),
            (2510, 1412)
        );
        // a size that fits stays, from the hint or the current size
        assert_eq!(
            content_window_size((1280, 720), (0, 0), false, b),
            (1280, 720)
        );
        assert_eq!(
            content_window_size((1280, 720), (1600, 0), false, b),
            (1600, 720)
        );
        // a tall area
        assert_eq!(fit_16_9((900, 1600)), (900, 506));
        assert_eq!(
            content_window_size((0, 0), (0, 0), false, (2743, 1687)),
            (2743, 1542)
        );
        let st = |v: &[u32]| v.iter().flat_map(|s| s.to_ne_bytes()).collect::<Vec<u8>>();
        assert!(fixed_size(&st(&[2])) && fixed_size(&st(&[4, 1])) && fixed_size(&st(&[7])));
        assert!(!fixed_size(&st(&[4, 3])));
    }

    #[test]
    fn window_mode_values() {
        assert_eq!(parse_mode(None), (Mode::Maximized, None));
        for v in ["", "maximized", "headless"] {
            assert_eq!(parse_mode(Some(v)), (Mode::Maximized, None), "{v}");
        }
        assert_eq!(parse_mode(Some("fullscreen")), (Mode::Fullscreen, None));
        assert_eq!(parse_mode(Some("windowed")), (Mode::Windowed(None), None));
        assert_eq!(
            parse_mode(Some("windowed:1600x900")),
            (Mode::Windowed(Some((1600, 900))), None)
        );
        assert_eq!(
            parse_mode(Some(" windowed:1000X700 ")),
            (Mode::Windowed(Some((1000, 700))), None)
        );
        // unknown or malformed: maximized, as before, with a complaint
        let bad = [
            "Windowed",
            "window",
            "windowed:",
            "windowed:1600",
            "windowed:0x900",
            "windowed:-5x9",
            "windowed:1600x900x2",
            "windowed:axb",
            "windowed:99999x9",
        ];
        for v in bad {
            let (mode, complaint) = parse_mode(Some(v));
            assert_eq!(mode, Mode::Maximized, "{v}");
            assert!(complaint.is_some_and(|c| c.contains("maximized")), "{v}");
        }
    }

    #[test]
    fn output_names() {
        let here = [
            Some("DP-2"),
            Some("HDMI-A-2"),
            Some("DP-5"),
            Some("DP-4"),
            Some("HDMI-A-3"),
        ];
        // not set or empty: nothing at all, as before the variable existed
        for v in [None, Some(""), Some("  ")] {
            assert_eq!(pick_output(v, &here), (None, None), "{v:?}");
            assert_eq!(pick_output(v, &[]), (None, None), "{v:?}");
        }
        assert_eq!(pick_output(Some("HDMI-A-3"), &here), (Some(4), None));
        assert_eq!(pick_output(Some("DP-2"), &here), (Some(0), None));
        assert_eq!(pick_output(Some(" DP-4 "), &here), (Some(3), None));
        // without regard to case when only one output matches that way
        assert_eq!(pick_output(Some("hdmi-a-3"), &here), (Some(4), None));
        // the exact name wins over a case-insensitive one
        let both = [Some("dp-1"), Some("DP-1")];
        assert_eq!(pick_output(Some("DP-1"), &both), (Some(1), None));
        assert_eq!(pick_output(Some("dp-1"), &both), (Some(0), None));
        let (i, c) = pick_output(Some("Dp-1"), &both);
        assert_eq!(i, None);
        assert!(c.unwrap().contains("more than one"));
        // a name no output has: the names there are, and the window as NATIV64_WINDOW says
        let (i, c) = pick_output(Some("HDMI-A-9"), &here);
        assert_eq!(i, None);
        assert_eq!(
            c.unwrap(),
            "NATIV64_OUTPUT=\"HDMI-A-9\" names no output (outputs: DP-2, HDMI-A-2, DP-5, DP-4, HDMI-A-3): the window opens as NATIV64_WINDOW says"
        );
        // outputs without names (wl_output before version 4), or none at all
        let (_, c) = pick_output(Some("DP-2"), &[None, Some("DP-1"), None]);
        assert!(c.unwrap().contains("(outputs: DP-1, 2 without a name"));
        let (_, c) = pick_output(Some("DP-2"), &[]);
        assert!(c.unwrap().contains("(outputs: none)"));
        assert_eq!(
            pick_output(Some("DP-2"), &[None, Some("DP-2")]),
            (Some(1), None)
        );
    }

    #[test]
    fn a_window_takes_the_name_and_icon_it_is_given() {
        assert_eq!(shown_title(None, "Own"), "Own");
        assert_eq!(shown_title(Some("  "), "Own"), "Own");
        assert_eq!(shown_title(Some(" nativ64 "), "Own"), "nativ64");
        assert_eq!(shown_icon(None), None);
        assert_eq!(shown_icon(Some("")), None);
        assert_eq!(
            shown_icon(Some("applications-games")).as_deref(),
            Some("applications-games")
        );
    }

    #[test]
    fn a_window_holds_off_the_screen_saver_unless_told_not_to() {
        assert!(holds_off_idle(None));
        assert!(holds_off_idle(Some("")));
        assert!(holds_off_idle(Some("1")));
        assert!(!holds_off_idle(Some("0")));
        assert!(!holds_off_idle(Some(" 0 ")));
    }

    #[test]
    fn app_id_per_window_kind() {
        assert_eq!(default_app_id(Mode::Maximized), "nativ64");
        assert_eq!(default_app_id(Mode::Fullscreen), "nativ64");
        assert_eq!(default_app_id(Mode::Windowed(None)), "nativ64-windowed");
        assert_eq!(
            default_app_id(Mode::Windowed(Some((1600, 900)))),
            "nativ64-windowed-1600x900"
        );
    }

    #[test]
    fn app_id_per_named_output() {
        assert_eq!(output_app_id(Some("HDMI-A-3")), "nativ64.hdmi-a-3");
        assert_eq!(output_app_id(Some("DP-5")), "nativ64.dp-5");
        assert_eq!(output_app_id(Some("eDP 1/a")), "nativ64.edp-1-a");
        assert_eq!(output_app_id(Some("")), "nativ64");
        assert_eq!(output_app_id(None), "nativ64");
    }

    #[test]
    fn windowed_sizes() {
        // the old choice for a 3840x2160 title window was the full bounds height
        assert_eq!(
            content_window_size((3840, 2160), (0, 0), false, (3440, 1412)),
            (2510, 1412)
        );
        // automatic: the largest preset within 80% of the bounds (2752x1129 here)
        assert_eq!(windowed_size(None, Some((3440, 1412))).0, (1920, 1080));
        assert_eq!(windowed_size(None, Some((3840, 2100))).0, (2560, 1440));
        assert_eq!(windowed_size(None, Some((2560, 1400))).0, (1920, 1080));
        assert_eq!(windowed_size(None, Some((2400, 1300))).0, (1600, 900));
        assert_eq!(windowed_size(None, Some((1920, 1050))).0, (1280, 720));
        assert_eq!(windowed_size(None, Some((1600, 900))).0, (1280, 720));
        // too small for any: the largest 16:9 inside 80%
        assert_eq!(windowed_size(None, Some((1280, 700))).0, (995, 560));
        assert_eq!(windowed_size(None, None).0, (1280, 720));
        // asked: as given when it fits, else the largest 16:9 inside the bounds
        let b = Some((3440, 1412));
        assert_eq!(windowed_size(Some((1600, 900)), b).0, (1600, 900));
        assert_eq!(windowed_size(Some((3440, 1412)), b).0, (3440, 1412));
        assert_eq!(windowed_size(Some((2560, 1440)), b).0, (2510, 1412));
        assert_eq!(windowed_size(Some((5000, 500)), b).0, (2510, 1412));
        assert_eq!(windowed_size(Some((2560, 1440)), None).0, (2560, 1440));
    }

    #[test]
    fn floating_size_comes_back_after_a_maximize() {
        let b = (3440, 1412);
        // opened windowed at 1920x1080, then maximized by the compositor (or the user)
        let (size, fl) = content_configure((1920, 1080), Some((1920, 1080)), (3440, 1412), true, b);
        assert_eq!((size, fl), ((3440, 1412), Some((1920, 1080))));
        // restored with a configure of 0x0: back to the floating size, not kept at 3440x1412
        let back = content_configure(size, fl, (0, 0), false, b);
        assert_eq!(back, ((1920, 1080), Some((1920, 1080))));
        // restored with the compositor's own size: that one, remembered
        let back = content_configure(size, fl, (1700, 956), false, b);
        assert_eq!(back, ((1700, 956), Some((1700, 956))));
        // a user resize while floating is remembered for the next restore
        let (size, fl) = content_configure((1920, 1080), fl, (1280, 800), false, b);
        assert_eq!((size, fl), ((1280, 800), Some((1280, 800))));
        let (size, fl) = content_configure(size, fl, (3440, 1412), true, b);
        assert_eq!(content_configure(size, fl, (0, 0), false, b).0, (1280, 800));
        // no floating size known (a window that never had a content configure): the current
        let kept = content_configure((1600, 900), None, (0, 0), false, b).0;
        assert_eq!(kept, (1600, 900));
        // one axis left to us: that axis from the floating size
        let half = content_configure((1720, 1412), Some((1280, 720)), (1720, 0), false, b).0;
        assert_eq!(half, (1720, 720));
    }

    #[test]
    fn states_by_name() {
        let st = |v: &[u32]| v.iter().flat_map(|s| s.to_ne_bytes()).collect::<Vec<u8>>();
        assert_eq!(state_names(&[]), "none");
        assert_eq!(state_names(&st(&[4, 1])), "activated, maximized");
        assert_eq!(state_names(&st(&[2, 3, 5, 6, 7, 8, 9, 12])),
            "fullscreen, resizing, tiled-left, tiled-right, tiled-top, tiled-bottom, suspended, state 12");
    }

    #[test]
    fn focus_changes_only() {
        assert!(activate_msg(1, false, false).is_none());
        assert_eq!(activate_msg(1, false, true).unwrap().wparam, WA_ACTIVE);
        let m = activate_msg(1, true, false).unwrap();
        assert_eq!((m.message, m.wparam), (WM_ACTIVATE, 0));
    }

    #[test]
    fn evdev_codes_map_to_buttons() {
        use gameinput::*;
        let cases = [
            (28, A),
            (57, A),
            (1, B),
            (14, B),
            (45, X),
            (21, Y),
            (103, UP),
            (108, DOWN),
            (105, LEFT),
            (106, RIGHT),
            (15, VIEW),
            (50, MENU),
            (16, LEFT_SHOULDER),
            (18, RIGHT_SHOULDER),
            (30, 0),
            (0, 0),
            (999, 0),
        ];
        for (code, bit) in cases {
            assert_eq!(key_button(code, false), bit, "code {code}");
            assert_eq!(
                key_button(code, true),
                bit,
                "code {code} with keyboard/mouse"
            );
        }
        // The fallback adds the stick clicks only, and only when on.
        assert_eq!(key_button(KEY_LEFTSHIFT, true), LEFT_THUMB);
        assert_eq!(key_button(KEY_C, true), RIGHT_THUMB);
        for code in [
            KEY_LEFTSHIFT,
            KEY_C,
            KEY_W,
            KEY_A,
            KEY_S,
            KEY_D,
            KEY_R,
            KEY_F,
            KEY_F11,
        ] {
            assert_eq!(key_button(code, false), 0, "code {code}");
        }
        for code in [KEY_W, KEY_A, KEY_S, KEY_D, KEY_R, KEY_F, KEY_F11] {
            assert_eq!(
                key_button(code, true),
                0,
                "code {code} is an axis or the release key"
            );
        }
    }

    #[test]
    fn pressed_set_folds_to_a_mask() {
        use gameinput::*;
        assert_eq!(keys_mask(&[], false), 0);
        // Enter and Space both mean A: one bit; an unmapped key adds nothing.
        assert_eq!(keys_mask(&[28, 57, 30], false), A);
        assert_eq!(keys_mask(&[103, 106, 28], false), UP | RIGHT | A);
        let mut set = Vec::new();
        assert!(apply_key(&mut set, 28, true));
        assert!(!apply_key(&mut set, 28, true), "repeat changes nothing");
        assert!(apply_key(&mut set, 57, true));
        assert!(apply_key(&mut set, 28, false));
        assert_eq!(keys_mask(&set, false), A, "Space still holds A");
        assert!(!apply_key(&mut set, 28, false), "release of a key not held");
        assert!(apply_key(&mut set, 57, false));
        assert_eq!(keys_mask(&set, false), 0);
    }

    fn axes(x: f32, y: f32, lt: f32, rt: f32) -> gameinput::KeyAxes {
        gameinput::KeyAxes {
            left_x: x,
            left_y: y,
            left_trigger: lt,
            right_trigger: rt,
            ..gameinput::KeyAxes::default()
        }
    }

    /// The key prompts' copy of the classic map (`gameinput::pad::classic_keys`) is this map.
    #[test]
    fn the_prompts_name_the_classic_maps_keys() {
        use gameinput::pad::{classic_keys, PadControl as C};
        for (control, keys) in classic_keys() {
            for key in keys {
                if key >= BTN_LEFT {
                    continue;
                }
                let bit = key_button(key, true);
                let axes = key_axes(&[key], &[]);
                let found = match control {
                    C::LeftTrigger => axes.left_trigger == 1.0,
                    C::RightTrigger => axes.right_trigger == 1.0,
                    C::LeftStickUp => axes.left_y == 1.0,
                    C::LeftStickDown => axes.left_y == -1.0,
                    C::LeftStickLeft => axes.left_x == -1.0,
                    C::LeftStickRight => axes.left_x == 1.0,
                    _ => gameinput::pad::BUTTON_CONTROLS
                        .iter()
                        .any(|&(b, c)| c == control && b == bit),
                };
                assert!(found, "{control:?} key {key}");
            }
        }
    }

    #[test]
    fn f11_and_a_click_say_whether_the_player_wants_the_mouse() {
        // (Darner's mode follows the title with this; the mode itself is off in tests)
        let mut i = Input::new(true);
        i.mouse_look = true;
        assert!(i.resume, "taken without a click at first");
        i.set_captured(true);
        assert_eq!(i.key(KEY_F11, true), Want::Release("F11"));
        assert!(!i.resume);
        i.set_captured(false);
        assert_eq!(i.button(BTN_LEFT, true), Want::Capture);
        assert!(i.resume);
        // a focus loss lets go but keeps the wish
        i.set_captured(true);
        assert_eq!(i.keyboard_left(), Want::Release("focus lost"));
        assert!(i.resume);
    }

    #[test]
    fn the_pc_map_replaces_the_keys_and_adds_side_buttons_and_the_wheel() {
        use gameinput::bindings::PcControls;
        let pc: &'static PcControls =
            Box::leak(Box::new(PcControls::from_ini(&Default::default()).0));
        let mut i = Input::new(true).with_pc(Some(pc));
        i.mouse_look = true;
        assert_eq!(i.key(57, true), Want::Publish);
        assert_eq!(i.buttons(), gameinput::X, "Space jumps (X), not A");
        i.key(57, false);
        i.key(KEY_LEFTSHIFT, true);
        assert_eq!(i.buttons(), gameinput::A, "Shift sprints");
        i.key(KEY_LEFTSHIFT, false);
        i.key(23, true); // I: the right stick
        assert_eq!(i.axes().right_y, 1.0);
        i.key(23, false);
        // uncaptured: side buttons and the wheel do nothing
        assert_eq!(i.button(BTN_SIDE, true), Want::Nothing);
        assert!(!i.wheel(1));
        i.set_captured(true);
        assert_eq!(i.button(BTN_SIDE, true), Want::Publish);
        assert_eq!(i.button(BTN_EXTRA, true), Want::Publish);
        assert_eq!(
            i.buttons(),
            gameinput::LEFT_SHOULDER | gameinput::RIGHT_SHOULDER
        );
        assert_eq!(i.button(BTN_LEFT, true), Want::Publish);
        assert_eq!(i.axes().right_trigger, 1.0);
        assert!(i.wheel(-1) && !i.wheel(0));
        assert_eq!(i.key(KEY_F11, true), Want::Release("F11"));
        i.set_captured(false);
        assert_eq!(i.buttons(), 0);
        // the classic map ignores the side buttons, and so does the PC map without the fallback
        let mut classic = Input::new(true);
        classic.mouse_look = true;
        classic.set_captured(true);
        assert_eq!(classic.button(BTN_SIDE, true), Want::Nothing);
        assert!(!classic.wheel(1));
        let off = Input::new(false).with_pc(Some(pc));
        assert!(off.pc.is_none());
    }

    #[test]
    fn darner_side_button_events_reach_the_bound_pad_buttons() {
        use gameinput::{bindings::virtual_key, mnk, pad::PadControl};
        use std::{ffi::c_void, ptr::null_mut};

        // The active map is process-wide. Don't enable it for other tests or open a device.
        const CHILD: &str = "NATIV64_TEST_DARNER_BUTTONS";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    std::thread::current().name().unwrap(),
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env("NATIV64_PAD", "off")
                .env("NATIV64_KBM", "1")
                .env_remove("NATIV64_CONTROLS")
                .env_remove("NATIV64_CONTROLS_INI")
                .env_remove("NATIV64_INPUT_SCRIPT")
                .env_remove("NATIV64_INPUT_SOCKET")
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
            return;
        }
        assert!(mnk::enable(mnk::Config {
            bindings: "X=Mouse4\nY=Mouse5".into(),
            bindings_only: true,
            ..Default::default()
        }));
        let mut i = Input::new(false);
        i.mouse_look = true;
        i.set_captured(true);
        assert_eq!(i.button(BTN_SIDE, true), Want::Nothing, "KBM off");
        i.kbm = true;
        i.set_captured(false);
        assert_eq!(i.button(BTN_SIDE, true), Want::Nothing, "not captured");
        i.set_captured(true);
        gameinput::set_mouse_captured(true, "test");
        let mut pad = null_mut();
        // Read through the title's GameInput ABI, without connecting a physical pad.
        unsafe {
            unsafe fn method<F: Copy>(obj: *mut c_void, slot: usize) -> F {
                let table = *(obj as *const *const *const ());
                std::mem::transmute_copy(&*table.add(slot))
            }
            assert_eq!(gameinput::GameInputCreate(&mut pad), 0);
            let poll: unsafe extern "win64" fn(
                *mut c_void,
                u32,
                *mut c_void,
                *mut *mut c_void,
            ) -> i32 = method(pad.cast(), 4);
            for (code, bit, control, label_key) in [
                (BTN_SIDE, gameinput::X, PadControl::X, 5),
                (BTN_EXTRA, gameinput::Y, PadControl::Y, 6),
            ] {
                let (_, keys) = gameinput::pad::prompt_keys()
                    .into_iter()
                    .find(|(c, _)| *c == control)
                    .unwrap();
                assert_eq!(
                    keys.into_iter().filter_map(virtual_key).collect::<Vec<_>>(),
                    [label_key]
                );
                for down in [true, false] {
                    assert_eq!(i.button(code, down), Want::Publish);
                    i.publish_keys();
                    mnk::camera_pull(
                        mnk::Title::Playing {
                            seat: mnk::Seat::None,
                            wheel: false,
                        },
                        0,
                    );
                    let mut reading = null_mut();
                    assert_eq!(
                        poll(
                            pad.cast(),
                            gameinput::KIND_GAMEPAD,
                            null_mut(),
                            &mut reading
                        ),
                        0
                    );
                    // GameInputGamepadState: a u32 button mask followed by six floats.
                    let mut state = [0u32; 7];
                    let get: unsafe extern "win64" fn(*mut c_void, *mut u32) -> bool =
                        method(reading, 22);
                    assert!(get(reading, state.as_mut_ptr()));
                    assert_eq!(state[0], if down { bit } else { 0 });
                    method::<unsafe extern "win64" fn(*mut c_void) -> u32>(reading, 2)(reading);
                }
            }
            method::<unsafe extern "win64" fn(*mut c_void) -> u32>(pad.cast(), 2)(pad.cast());
        }
    }

    #[test]
    fn wasd_is_the_left_stick_on_the_unit_circle() {
        let d = std::f32::consts::FRAC_1_SQRT_2;
        let cases: [(&[u32], (f32, f32)); 9] = [
            (&[], (0.0, 0.0)),
            (&[KEY_W], (0.0, 1.0)),
            (&[KEY_S], (0.0, -1.0)),
            (&[KEY_A], (-1.0, 0.0)),
            (&[KEY_D], (1.0, 0.0)),
            (&[KEY_W, KEY_D], (d, d)),
            (&[KEY_S, KEY_A], (-d, -d)),
            // opposite keys cancel; the third key then counts alone
            (&[KEY_W, KEY_S], (0.0, 0.0)),
            (&[KEY_W, KEY_S, KEY_A], (-1.0, 0.0)),
        ];
        for (keys, (x, y)) in cases {
            let a = key_axes(keys, &[]);
            assert_eq!((a.left_x, a.left_y), (x, y), "{keys:?}");
            assert!(a.left_x.hypot(a.left_y) <= 1.0 + 1e-6);
            assert_eq!((a.left_trigger, a.right_trigger), (0.0, 0.0));
        }
        // the arrows stay the dpad and move no stick
        let mut i = Input::new(true);
        i.key(103, true);
        assert_eq!(
            (i.buttons(), i.axes()),
            (gameinput::UP, axes(0.0, 0.0, 0.0, 0.0))
        );
    }

    #[test]
    fn trigger_and_click_keys_and_mouse_buttons() {
        use gameinput::*;
        assert_eq!(key_axes(&[KEY_F], &[]), axes(0.0, 0.0, 1.0, 0.0));
        assert_eq!(key_axes(&[KEY_R], &[]), axes(0.0, 0.0, 0.0, 1.0));
        assert_eq!(key_axes(&[], &[BTN_LEFT]), axes(0.0, 0.0, 0.0, 1.0));
        assert_eq!(key_axes(&[], &[BTN_RIGHT]), axes(0.0, 0.0, 1.0, 0.0));
        assert_eq!(key_axes(&[KEY_R], &[BTN_LEFT]), axes(0.0, 0.0, 0.0, 1.0));
        let mut i = Input::new(true);
        i.mouse_look = true;
        assert_eq!(i.key(KEY_LEFTSHIFT, true), Want::Publish);
        assert_eq!(i.key(KEY_C, true), Want::Publish);
        assert_eq!(i.buttons(), LEFT_THUMB | RIGHT_THUMB);
        i.key(KEY_C, false);
        // uncaptured, a left click asks for the capture and presses nothing; others do nothing
        assert_eq!(i.button(BTN_LEFT, true), Want::Capture);
        assert_eq!(i.button(BTN_LEFT, false), Want::Nothing);
        assert_eq!(i.button(BTN_RIGHT, true), Want::Nothing);
        assert_eq!(i.button(BTN_MIDDLE, true), Want::Nothing);
        assert_eq!(
            (i.buttons(), i.axes()),
            (LEFT_THUMB, axes(0.0, 0.0, 0.0, 0.0))
        );
        // captured: left / right = right / left trigger, middle = right stick click
        i.set_captured(true);
        assert_eq!(i.button(BTN_LEFT, true), Want::Publish);
        assert_eq!(i.button(BTN_LEFT, true), Want::Nothing, "already held");
        assert_eq!(i.button(BTN_RIGHT, true), Want::Publish);
        assert_eq!(i.button(BTN_MIDDLE, true), Want::Publish);
        assert_eq!(i.button(0x113, true), Want::Nothing, "side button");
        assert_eq!(i.axes(), axes(0.0, 0.0, 1.0, 1.0));
        assert_eq!(i.buttons(), LEFT_THUMB | RIGHT_THUMB);
        assert_eq!(i.button(BTN_RIGHT, false), Want::Publish);
        assert_eq!(i.axes(), axes(0.0, 0.0, 0.0, 1.0));
        // F11 ends the capture (and only asks to: the state follows the lock going)
        assert_eq!(i.key(KEY_F11, true), Want::Release("F11"));
        assert_eq!(i.key(KEY_F11, false), Want::Nothing);
        i.set_captured(false);
        assert_eq!(
            (i.buttons(), i.axes()),
            (LEFT_THUMB, axes(0.0, 0.0, 0.0, 0.0))
        );
        // without mouse look (protocols missing) a click asks for nothing
        let mut no_look = Input::new(true);
        assert_eq!(no_look.button(BTN_LEFT, true), Want::Nothing);
    }

    #[test]
    fn focus_loss_releases_everything() {
        let mut i = Input::new(true);
        i.mouse_look = true;
        for k in [KEY_W, KEY_D, KEY_R, KEY_LEFTSHIFT, 28] {
            i.key(k, true);
        }
        i.set_captured(true);
        i.button(BTN_RIGHT, true);
        i.button(BTN_MIDDLE, true);
        assert_ne!(i.buttons(), 0);
        assert_eq!(i.keyboard_left(), Want::Release("focus lost"));
        // what the release does to the state
        i.set_captured(false);
        assert_eq!((i.buttons(), i.axes()), (0, axes(0.0, 0.0, 0.0, 0.0)));
        assert!(!i.captured && i.mouse.is_empty() && i.pressed.is_empty());
        // uncaptured, a focus loss still drops a lock that was asked for
        assert_eq!(i.keyboard_left(), Want::Release("focus lost"));
    }

    #[test]
    fn kbm_off_is_the_old_key_map_exactly() {
        use gameinput::*;
        let mut off = Input::new(false);
        off.mouse_look = true; // even so: no capture, no mouse buttons
        for k in [KEY_W, KEY_D, KEY_R, KEY_F, KEY_LEFTSHIFT, KEY_C, 16] {
            assert_eq!(off.key(k, true), Want::Publish);
        }
        assert_eq!(off.buttons(), LEFT_SHOULDER);
        assert_eq!(off.axes(), gameinput::KeyAxes::default());
        assert_eq!(
            off.key(KEY_F11, true),
            Want::Publish,
            "F11 is an ordinary key"
        );
        assert_eq!(off.button(BTN_LEFT, true), Want::Nothing);
        assert_eq!(off.keyboard_left(), Want::Publish);
        assert_eq!(off.buttons(), 0);
        // every code maps as before the fallback existed
        for code in 0..600 {
            assert_eq!(keys_mask(&[code], false), key_button(code, false));
            if ![KEY_LEFTSHIFT, KEY_C].contains(&code) {
                assert_eq!(
                    key_button(code, true),
                    key_button(code, false),
                    "code {code}"
                );
            }
        }
    }

    #[test]
    fn wait_readable_reports_data_and_times_out() {
        let mut fds = [0i32; 2];
        // SAFETY: a valid two-int array for pipe(2).
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        assert!(!wait_readable(fds[0], 0));
        // SAFETY: writing one byte from a valid buffer to the pipe's write end.
        assert_eq!(unsafe { libc::write(fds[1], b"x".as_ptr().cast(), 1) }, 1);
        assert!(wait_readable(fds[0], 0));
        // SAFETY: closing the two fds this test opened.
        unsafe {
            libc::close(fds[0]);
            libc::close(fds[1]);
        }
    }

    #[test]
    fn ping_thread_stops_on_drop() {
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let handle = std::thread::spawn(move || {
            while !flag.load(Ordering::Relaxed) {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        });
        // Dropping sets the flag and joins: it returns only once the thread has exited.
        drop(PingThread {
            stop: stop.clone(),
            handle: Some(handle),
        });
        assert!(stop.load(Ordering::Relaxed));
    }

    #[test]
    fn backend_is_send() {
        fn is_send<T: Send>() {}
        is_send::<WaylandBackend>();
    }

    #[test]
    fn no_compositor_is_an_error() {
        // Only meaningful when this process has no compositor of its own to talk to.
        if std::env::var_os("WAYLAND_DISPLAY").is_some() {
            println!("skipped: a compositor is available (error path not testable here)");
            return;
        }
        assert!(WaylandBackend::new().is_err());
    }

    #[test]
    fn window_roundtrip_with_a_compositor() {
        let Ok(mut b) = WaylandBackend::new() else {
            println!("skipped: no Wayland compositor");
            return;
        };
        b.on_create(0x10000, 320, 200, "test");
        if b.live.is_none() {
            println!("skipped: compositor lacks xdg-shell");
            return;
        }
        assert!(matches!(
            b.surface(0x10000),
            Some(RawSurface::Wayland { .. })
        ));
        assert_eq!(b.client_size(0x10000), Some((320, 200)));
        // the compositor answers the initial commit with a configure, acked while waiting
        assert!(b.wait_configured(0x10000, 3000));
        assert!(b.live.as_ref().unwrap().state.wins[&0x10000].configured);
        assert!(!b.wait_configured(0x20000, 10), "unknown window");
        let _ = b.poll_events();
        b.on_show(0x10000, false);
        b.on_destroy(0x10000);
        assert!(b.surface(0x10000).is_none());
    }
}

#[cfg(test)]
mod ui_tests {
    use super::*;
    #[test]
    fn wheel_only_on_fresh_menu_does_not_report_hover() {
        ui::confirm(ui::Mode::Menu, 11);
        ui::confirm(ui::Mode::Menu, 22);
        let key = ui::session().unwrap();
        let pos = fitted([50., 50.], (0, 0, 100, 100), (100, 100));
        let mut f = ScrollFrame::default();
        f.start_axis(key, pos).unwrap().discrete = Some(1);
        f.end_frame(key, pos);
        assert!(ui::take(ui::Mode::Menu, 22).is_none(), "axis scheduled a hover");
        assert!(ui::service_wheel(ui::Mode::Menu, 22, |_| Some([0., 0., 100., 100.]), |w, _| w.steps == -1));
    }
    #[test]
    fn fitted_pointer_rejects_bars_without_rounding() {
        let fit = (440, 0, 2560, 1440);
        let out = (3840, 2160);
        assert!(fitted([439.99, 500.], fit, out).is_none());
        assert!(fitted([3000., 500.], fit, out).is_none());
        let p = fitted([1720.5, 720.], fit, out).unwrap();
        assert_eq!(p.norm, [1280.5 / 2560., 0.5]);
        assert_eq!(p.client, [1720.5, 720.]);
    }
    #[test]
    fn a_ui_button_never_becomes_a_capture_or_shot() {
        let mut i = Input::new(true);
        i.focused = true;
        i.mouse_look = true;
        assert!(i.ui_route(false, true));
        assert!(!i.ui_route(true, true));
        i.focused = false;
        assert!(!i.ui_route(false, true));
        i.focused = true;
        i.swallow(BTN_LEFT, true);
        i.set_captured(true);
        assert_eq!(i.button(BTN_LEFT, true), Want::Nothing);
        assert_eq!(i.button(BTN_LEFT, false), Want::Nothing);
        assert!(i.mouse.is_empty());
        assert_eq!(i.button(BTN_LEFT, true), Want::Publish);
    }
    #[test]
    fn rejected_axis_frame_leaves_no_fraction_for_the_stage() {
        let mut f = ScrollFrame::default();
        let inside = fitted([50., 50.], (0, 0, 100, 100), (100, 100));
        let mut feed = |pos: Option<ui::Position>, value| {
            f.observe(pos.map(|p| (p, Some([0., 0., 100., 100.]))))
                .map_or(0, |_| {
                    f.value += value;
                    f.finish()
                })
        };
        assert_eq!(feed(None, 9.), 0);
        assert_eq!(feed(inside, 1.), 0);
        assert_eq!(feed(inside, 9.), -1);
    }
    #[test]
    fn in_stage_motion_preserves_fractions_but_bars_and_fit_changes_drop_them() {
        let p = |x| fitted([x, 50.], (0, 0, 100, 100), (100, 100)).unwrap();
        let root = Some([0., 0., 100., 100.]);
        let mut f = ScrollFrame::default();
        let mut total = 0;
        for i in 0..10 {
            let point = p(40. + f64::from(i));
            f.pivot = f.observe(Some((point, root)));
            f.value += 2.;
            f.observe(Some((p(80.), root))); // Motion before wl_pointer.frame
            assert_eq!(f.pivot, Some(point));
            total += f.finish();
        }
        assert_eq!(total, -2);
        for boundary in [None, Some((p(50.), Some([0., 0., 80., 100.])))] {
            f.observe(None);
            f.observe(Some((p(50.), root)));
            f.value = 9.;
            assert_eq!(f.finish(), 0);
            f.observe(boundary);
            f.observe(Some((p(60.), root)));
            f.value = 1.;
            assert_eq!(f.finish(), 0);
        }
    }
    #[test]
    fn provisional_notch_uses_axis_pixel_not_later_motion() {
        let p = |x| fitted([x, 50.], (0, 0, 100, 100), (100, 100)).unwrap();
        for (x, expected) in [(49., -1), (24., 0)] {
            let mut f = ScrollFrame::default();
            f.observe(Some((p(x), None)));
            f.axis(p(x));
            f.discrete = Some(1);
            f.observe(Some((p(x + 1.), None)));
            assert_eq!(f.pivot, Some(p(x)));
            f.observe(Some((p(x + 1.), Some([0., 0., 50., 100.]))));
            assert_eq!(f.finish(), expected);
        }
    }
    #[test]
    fn provisional_axis_after_handback_keeps_only_an_in_stage_fraction() {
        let mut f = ScrollFrame::default();
        let p = |x| fitted([x, 50.], (0, 0, 200, 100), (200, 100)).unwrap();
        for (x, n) in [(100., -1), (0., 0)] {
            f.observe(None);
            let at = p(x);
            assert_eq!(f.observe(Some((at, None))), Some(at));
            f.axis(at);
            f.value = 9.;
            assert_eq!(f.finish(), 0);
            f.pivot.take(); // frame delivered, fraction still provisional
            f.observe(Some((p(100.), Some([0., 0., 100., 100.]))));
            f.value = 1.;
            assert_eq!(f.finish(), n);
        }
    }
    #[test]
    fn scroll_frame_prefers_discrete_without_leaking_fraction() {
        let mut f = ScrollFrame::default();
        f.value = 16.;
        f.discrete = Some(1);
        assert_eq!(f.finish(), -1);
        f.value = 5.;
        assert_eq!(f.finish(), 0);
        f.value = 5.;
        assert_eq!(f.finish(), -1);
    }
}

#[cfg(test)]
mod layout_epoch_tests {
    use super::*;
    #[test]
    fn only_a_replacement_fit_invalidates_an_inflight_pointer() {
        let a = ((3440, 1440), Some((440, 0, 2560, 1440)));
        let b = ((3440, 1440), Some((0, 0, 3440, 1440)));
        let mut shown = None;
        let mut revoked = 0;
        assert!(remember_fit(&mut shown, a, || revoked += 1));
        assert!(!remember_fit(&mut shown, a, || revoked += 1));
        assert_eq!(revoked, 0);
        assert!(remember_fit(&mut shown, b, || revoked += 1));
        assert_eq!(revoked, 1);
    }
}

#[cfg(test)]
mod parity {
    use super::*;

    #[test]
    fn odd_fit_and_fractional_pointer_trace() {
        let fit = aspect_fit(16, 9, 801, 601);
        assert_eq!(fit, (0, 75, 801, 450));
        let p = fitted([800.875, 524.5], fit, (1600, 900)).unwrap();
        assert_eq!(p.norm, [800.875 / 801., 449.5 / 450.]);
        assert!(fitted([800.875, 525.], fit, (1600, 900)).is_none());
    }

    #[test]
    fn repeat_focus_and_discrete_wheel_trace() {
        let mut i = Input::new(true);
        assert_eq!(i.key(28, true), Want::Publish);
        assert_eq!(i.key(28, true), Want::Nothing);
        assert_eq!(i.buttons(), gameinput::A);
        assert_eq!(i.keyboard_left(), Want::Release("focus lost"));
        assert_eq!(i.buttons(), 0);
        let mut scroll = ScrollFrame::default();
        scroll.value = 6.;
        assert_eq!(scroll.finish(), 0);
        scroll.value = 17.;
        scroll.discrete = Some(2);
        assert_eq!(scroll.finish(), -2);
        scroll.value = 5.;
        assert_eq!(scroll.finish(), 0);
    }
}
