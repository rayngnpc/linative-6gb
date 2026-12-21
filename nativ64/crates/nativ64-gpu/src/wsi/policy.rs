//! Shared window settings and guest message policy.
use nativ64::windowing::{Msg, SIZE_MAXIMIZED, SIZE_RESTORED, WA_ACTIVE, WM_ACTIVATE, WM_SIZE};

pub(super) fn hide_window_cursor() -> bool {
    std::env::var("NATIV64_CURSOR").as_deref() != Ok("show")
}

pub(super) fn makelong(lo: i32, hi: i32) -> isize {
    ((lo as u16 as u32) | ((hi as u16 as u32) << 16)) as isize
}

/// The largest 16:9 size inside `area`.
pub(super) fn fit_16_9(area: (i32, i32)) -> (i32, i32) {
    let (w, h) = (area.0.max(16), area.1.max(9));
    if w * 9 <= h * 16 {
        (w, w * 9 / 16)
    } else {
        (h * 16 / 9, h)
    }
}

/// How a window asks to be shown (`NATIV64_WINDOW`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Mode {
    Fullscreen,
    Maximized,
    /// Floating, at the size asked (`windowed:WxH`) or at one chosen from the bounds.
    Windowed(Option<(i32, i32)>),
}

/// `NATIV64_WINDOW` as a mode, with a complaint for a value it does not know (which then
/// means maximized, as no value does). `headless` is the loader's (no Wayland backend at all).
pub(super) fn parse_mode(value: Option<&str>) -> (Mode, Option<String>) {
    let v = value.unwrap_or("").trim();
    match v {
        "" | "maximized" | "headless" => (Mode::Maximized, None),
        "fullscreen" => (Mode::Fullscreen, None),
        "windowed" => (Mode::Windowed(None), None),
        _ => match v.strip_prefix("windowed:").map(parse_size) {
            Some(Some(size)) => (Mode::Windowed(Some(size)), None),
            _ => (
                Mode::Maximized,
                Some(format!(
                    "NATIV64_WINDOW={v:?} is not one of fullscreen, windowed, windowed:WxH: the window is maximized"
                )),
            ),
        },
    }
}

/// `WxH` (each 1..=16384).
pub(super) fn parse_size(s: &str) -> Option<(i32, i32)> {
    let (w, h) = s.split_once(['x', 'X'])?;
    let ok = |n: &str| n.parse::<i32>().ok().filter(|n| (1..=16384).contains(n));
    Some((ok(w)?, ok(h)?))
}

/// `NATIV64_WINDOW_SIZE` (`WxH`) over the mode: a floating window of that size, whatever
/// `NATIV64_WINDOW` says. Not set or empty: the mode as it is. Anything else: the mode as it
/// is, with a complaint.
pub(super) fn mode_with_size(mode: Mode, size: Option<&str>) -> (Mode, Option<String>) {
    match size.map(str::trim).filter(|s| !s.is_empty()) {
        None => (mode, None),
        Some(s) => match parse_size(s) {
            Some(size) => (Mode::Windowed(Some(size)), None),
            None => (
                mode,
                Some(format!(
                    "NATIV64_WINDOW_SIZE={s:?} is not WxH (1920x1080): the window opens as NATIV64_WINDOW says"
                )),
            ),
        },
    }
}

/// What the title hears of the sizes the compositor gives a window with a content surface
/// (`NATIV64_WINDOW_TOLD`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Told {
    /// Each new size, as `WM_SIZE`.
    Window,
    /// Nothing: it keeps the size it made its window at.
    Own,
    /// This size at each new one, whatever the window has (to try a size on another screen).
    Size(i32, i32),
}

/// `NATIV64_WINDOW_TOLD` as a mode, with a complaint for a value it does not know (which then
/// means the title is told, as no value does).
pub(super) fn parse_told(value: Option<&str>) -> (Told, Option<String>) {
    match value.unwrap_or("").trim() {
        "" | "window" => (Told::Window, None),
        "own" => (Told::Own, None),
        v => match parse_size(v) {
            Some((w, h)) => (Told::Size(w, h), None),
            None => (
                Told::Window,
                Some(format!(
                    "NATIV64_WINDOW_TOLD={v:?} is not one of window, own, WxH: the title is told its window's size"
                )),
            ),
        },
    }
}

/// The `WM_SIZE` of a new window size as the title gets it: `m` itself unless the window has
/// a content surface and the mode says otherwise.
pub(super) fn passed_on(m: Msg, content: bool, told: Told) -> Option<Msg> {
    match (content, told) {
        (false, _) | (_, Told::Window) => Some(m),
        (true, Told::Own) => None,
        (true, Told::Size(w, h)) => Some(Msg::new(m.hwnd, m.message, m.wparam, makelong(w, h))),
    }
}

/// The app id without `NATIV64_APP_ID`. Compositors and their scripts remember a window's
/// geometry by app id and give it back with a plain configure (KWin's "Remember Window
/// Positions" script resizes a new `nativ64` window to the size the last one had, maximized
/// or not), so a windowed window has its own: `nativ64-windowed`, or `nativ64-windowed-WxH`
/// for an asked size. Remembered there is only what a windowed window of that kind was left at.
pub(super) fn default_app_id(mode: Mode) -> String {
    match mode {
        Mode::Windowed(None) => "nativ64-windowed".into(),
        Mode::Windowed(Some((w, h))) => format!("nativ64-windowed-{w}x{h}"),
        Mode::Fullscreen | Mode::Maximized => "nativ64".into(),
    }
}

/// The app id of a window `NATIV64_OUTPUT` sends to the output of that name, without
/// `NATIV64_APP_ID`: `nativ64.hdmi-a-3` for `HDMI-A-3`. KWin's "Remember Window Positions"
/// script keys on the app id and, 0.25 s after a `nativ64` window went full screen on the named
/// output, configured it back to the screen the last `nativ64` window was on (seen 2026-11-30).
/// With an id per output it remembers only windows that were on that output. An output without
/// a name keeps the full screen id.
pub(super) fn output_app_id(name: Option<&str>) -> String {
    let tail: String = name
        .unwrap_or("")
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    if tail.is_empty() {
        default_app_id(Mode::Fullscreen)
    } else {
        format!("nativ64.{tail}")
    }
}

/// `NATIV64_OUTPUT` against the names of the outputs (`None` for one without a name, from a
/// compositor older than `wl_output` version 4): the index of the output it names, else a
/// complaint that lists the names there are. The exact name wins; otherwise a name equal to it
/// without regard to case, when only one output has such a name. Not set or empty: neither,
/// and the window opens as `NATIV64_WINDOW` says.
pub(super) fn pick_output(
    value: Option<&str>,
    names: &[Option<&str>],
) -> (Option<usize>, Option<String>) {
    let v = value.unwrap_or("").trim();
    if v.is_empty() {
        return (None, None);
    }
    if let Some(i) = names.iter().position(|n| *n == Some(v)) {
        return (Some(i), None);
    }
    let lower = v.to_lowercase();
    let folded: Vec<usize> = (0..names.len())
        .filter(|&i| names[i].is_some_and(|n| n.to_lowercase() == lower))
        .collect();
    if let [i] = folded[..] {
        return (Some(i), None);
    }
    let known: Vec<&str> = names.iter().flatten().copied().collect();
    let mut list = known.join(", ");
    let unnamed = names.len() - known.len();
    if unnamed > 0 {
        if !list.is_empty() {
            list += ", ";
        }
        list += &format!("{unnamed} without a name (wl_output before version 4)");
    }
    if list.is_empty() {
        list = "none".into();
    }
    let why = if folded.is_empty() {
        "names no output"
    } else {
        "matches more than one output without regard to case"
    };
    (
        None,
        Some(format!(
            "NATIV64_OUTPUT={v:?} {why} (outputs: {list}): the window opens as NATIV64_WINDOW says"
        )),
    )
}

/// What the window is called: `var` (`NATIV64_WINDOW_TITLE`) unless it is empty, else the
/// name the title gave its window.
pub(super) fn shown_title(var: Option<&str>, own: &str) -> String {
    match var.map(str::trim) {
        Some(v) if !v.is_empty() => v.to_string(),
        _ => own.to_string(),
    }
}

/// The sizes a window opened by `NATIV64_WINDOW=windowed` chooses from.
pub(super) const WINDOWED_SIZES: [(i32, i32); 4] =
    [(1280, 720), (1600, 900), (1920, 1080), (2560, 1440)];

/// The size a windowed content window opens at, and why. `asked` as given when it fits in
/// `bounds` (else the largest 16:9 inside them). Otherwise the largest of `WINDOWED_SIZES` at
/// most 80% of the bounds on both axes (bounds too small for any: the largest 16:9 inside 80%
/// of them); without bounds, 1280x720. A window much smaller than its work area stays
/// floating; one as tall as it may be maximized by the compositor.
pub(super) fn windowed_size(
    asked: Option<(i32, i32)>,
    bounds: Option<(i32, i32)>,
) -> ((i32, i32), &'static str) {
    match (asked, bounds) {
        (Some(a), None) => (a, "as asked"),
        (Some(a), Some(b)) if a.0 <= b.0 && a.1 <= b.1 => (a, "as asked"),
        (Some(_), Some(b)) => (fit_16_9(b), "asked larger than the bounds: the largest 16:9 inside them"),
        (None, None) => (WINDOWED_SIZES[0], "no bounds known: the smallest choice"),
        (None, Some(b)) => WINDOWED_SIZES
            .iter()
            .rev()
            .find(|s| s.0 * 5 <= b.0 * 4 && s.1 * 5 <= b.1 * 4)
            .map(|&s| (s, "the largest of 1280x720, 1600x900, 1920x1080, 2560x1440 within 80% of the bounds"))
            .unwrap_or((
                fit_16_9((b.0 * 4 / 5, b.1 * 4 / 5)),
                "bounds too small for 1280x720: the largest 16:9 inside 80% of them",
            )),
    }
}

/// The `WM_SIZE` for a compositor size hint, or None when it changes nothing. A hint of 0 on
/// an axis means "your choice": that axis keeps its current value.
pub(super) fn size_msg(
    hwnd: usize,
    cur: (i32, i32),
    hint: (i32, i32),
    maximized: bool,
) -> Option<(Msg, (i32, i32))> {
    let new = (
        if hint.0 > 0 { hint.0 } else { cur.0 },
        if hint.1 > 0 { hint.1 } else { cur.1 },
    );
    if new == cur {
        return None;
    }
    let kind = if maximized {
        SIZE_MAXIMIZED
    } else {
        SIZE_RESTORED
    };
    Some((Msg::new(hwnd, WM_SIZE, kind, makelong(new.0, new.1)), new))
}

/// `WM_ACTIVATE` on a focus change (`WA_INACTIVE` is 0).
pub(super) fn activate_msg(hwnd: usize, was: bool, now: bool) -> Option<Msg> {
    (was != now).then(|| Msg::new(hwnd, WM_ACTIVATE, if now { WA_ACTIVE } else { 0 }, 0))
}
