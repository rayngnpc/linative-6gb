//! One physical reader behind all GameInput objects. Discovery and diagnostics
//! use the same ordering and filters. Only the runtime opens an SDL gamepad.
use super::{joydev::Layout, linux, sdl, PadState};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::{
    collections::{HashMap, HashSet},
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, LazyLock, Mutex,
    },
    time::{Duration, Instant},
};

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(super) enum Mode {
    Auto,
    Sdl,
    Js,
    Off,
}
impl Mode {
    pub fn parse(s: Option<&str>) -> Self {
        match s.map(str::trim) {
            Some("off" | "0") => Self::Off,
            Some("js") => Self::Js,
            Some("sdl") => Self::Sdl,
            _ => Self::Auto,
        }
    }
    fn env() -> Self {
        Self::parse(std::env::var("NATIV64_PAD").ok().as_deref())
    }
}
#[derive(Clone, Default)]
struct Selector {
    index: Option<String>,
    name: Option<String>,
    preferred: Option<String>,
}
impl Selector {
    fn env() -> Self {
        Self {
            preferred: std::env::var("NATIV64_PAD_PREFERRED")
                .ok()
                .filter(|s| !s.is_empty()),
            index: std::env::var("NATIV64_PAD_INDEX")
                .ok()
                .filter(|s| !s.is_empty()),
            name: std::env::var("NATIV64_PAD_NAME")
                .ok()
                .filter(|s| !s.is_empty())
                .map(|s| s.to_lowercase()),
        }
    }
    fn reject(&self, index: usize, name: &str) -> Option<&'static str> {
        if self
            .index
            .as_ref()
            .is_some_and(|s| s.parse::<usize>().ok() != Some(index))
        {
            Some("index filter")
        } else if self
            .name
            .as_ref()
            .is_some_and(|s| !name.to_lowercase().contains(s))
        {
            Some("name filter")
        } else {
            None
        }
    }
}
// A preference survives eventN/jsN renumbering. uniq (where available)
// identifies a wireless pad, phys distinguishes identical wired pads by port.
fn pad_key(
    backend: &str,
    vendor: u16,
    product: u16,
    name: &str,
    parent: Option<&std::path::Path>,
) -> String {
    let location = parent
        .and_then(|p| {
            ["uniq", "phys"].into_iter().find_map(|attr| {
                std::fs::read_to_string(p.join(attr))
                    .ok()
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
            })
        })
        .unwrap_or_default()
        .replace('/', "_");
    format!("{backend}/{vendor:04x}:{product:04x}/{location}/{name}").replace(char::is_control, " ")
}
fn picker_row(
    key: &str,
    parent: Option<&std::path::Path>,
    category: &str,
    chosen: bool,
    reason: &str,
) -> String {
    format!(
        "PAD\t{}\t{}\t{}\t{}\t{}",
        category,
        yes(chosen),
        parent.map_or("", |p| p.to_str().unwrap_or("")),
        key,
        reason.replace(char::is_control, " ")
    )
}
const STEAM_HINT:&str="Steam Controller: if the sticks do not move, start the launcher from Steam as a non-Steam game with a gamepad layout, or set Steam's Desktop Layout to a gamepad layout.";
struct Kernel {
    reader: linux::Reader,
    input: PathBuf,
    node: String,
    feedback: Option<PathBuf>,
    identity: Option<super::rumble::Identity>,
}
/// A bounded read may stop before the device queue is empty. Its last
/// event is not necessarily the device's current level.
#[derive(Default, Debug)]
pub(super) struct Drain {
    pub pad: PadState,
    pub more: bool,
}
const SDL_EVENTS_PER_READ: usize = 4096;
pub(super) struct Host {
    mode: Mode,
    select: Selector,
    sdl: Option<Box<dyn sdl::Api>>,
    instance: Option<u32>,
    sdl_input: Option<PathBuf>,
    sdl_state: PadState,
    opened_at: Option<u64>,
    kernel: Option<Kernel>,
    seen: HashSet<String>,
    next: Option<Instant>,
    input_stamp: Option<[Option<std::time::SystemTime>; 2]>,
    nodes: Vec<linux::Node>,
    generation: u64,
    picker: bool,
    steam: bool,
    axes: Option<[f32; 6]>,
    steam_since: Option<Instant>,
    /// The selected PlayStation pad's touchpad click, pressed as View.
    touch: Option<super::touchpad::Touchpad>,
    /// The input `touch` was looked up for.
    touch_for: Option<PathBuf>,
    touch_down: bool,
    /// The renderer's settings menu on the pad ([`super::padmenu`]).
    menu: super::padmenu::Gate,
    /// The mods' pad filter ([`super::set_pad_filter`]), looked up at each publish.
    mods: fn() -> Option<super::PadFilter>,
}

impl Host {
    fn new() -> Self {
        let mode = Mode::env();
        let sdl = matches!(mode, Mode::Auto | Mode::Sdl)
            .then(sdl::load)
            .flatten();
        Self::with_backend(mode, Selector::env(), sdl)
    }
    fn with_backend(mode: Mode, select: Selector, sdl: Option<Box<dyn sdl::Api>>) -> Self {
        Self {
            mode,
            select,
            sdl,
            instance: None,
            sdl_input: None,
            sdl_state: PadState::default(),
            opened_at: None,
            kernel: None,
            seen: HashSet::new(),
            next: None,
            input_stamp: None,
            nodes: Vec::new(),
            generation: 0,
            picker: false,
            steam: false,
            axes: None,
            steam_since: None,
            touch: None,
            touch_for: None,
            touch_down: false,
            menu: Default::default(),
            mods: super::pad_filter,
        }
    }
    fn refresh(&mut self, diagnostic: bool) -> Vec<String> {
        // Avoid reopening hundreds of sysfs attribute files on the input thread
        // every two seconds. Hotplug changes the /dev/input directory mtime.
        let stamp =
            ["/dev/input", "/dev"].map(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok());
        if self.input_stamp != Some(stamp) {
            self.nodes = if !diagnostic && self.mode == Mode::Js {
                vec![linux::inspect("js0".into())]
            } else {
                linux::scan()
            };
            self.nodes.extend(linux::steam_interfaces());
            self.input_stamp = Some(stamp);
        }
        let nodes = std::mem::take(&mut self.nodes);
        let lines = self.select_inventory(diagnostic, &nodes);
        self.nodes = nodes;
        lines
    }
    fn select_inventory(&mut self, diagnostic: bool, nodes: &[linux::Node]) -> Vec<String> {
        self.select_with(diagnostic, nodes, linux::idle_gamepad, linux::Reader::open)
    }
    fn select_with(
        &mut self,
        diagnostic: bool,
        nodes: &[linux::Node],
        idle_gamepad: impl Fn(&linux::Node) -> bool,
        mut open: impl FnMut(&linux::Node, Layout) -> std::io::Result<linux::Reader>,
    ) -> Vec<String> {
        let mut select = self.select.clone();
        if self.picker {
            select.preferred = None;
        }
        // Probe at selection, not at sysfs scan: an analog keyboard can start
        // reporting without a hotplug. Never evict a connected controller.
        let mut idle = HashSet::new();
        if matches!(self.mode, Mode::Auto | Mode::Sdl)
            && self.instance.is_none() && self.kernel.is_none()
            && select.index.is_none() && select.name.is_none()
        {
            for n in nodes.iter().filter(|n| idle_gamepad(n)) {
                idle.insert(n.input.as_path());
            }
        }
        let lines = self.discover(diagnostic, nodes, &select, &idle, &mut open);
        if !diagnostic && self.instance.is_none() && self.kernel.is_none() {
            if select.preferred.take().is_some() {
                return self.discover(false, nodes, &select, &idle, &mut open);
            }
        }
        lines
    }
    fn discover(
        &mut self,
        diagnostic: bool,
        nodes: &[linux::Node],
        select: &Selector,
        idle: &HashSet<&std::path::Path>,
        open: &mut impl FnMut(&linux::Node, Layout) -> std::io::Result<linux::Reader>,
    ) -> Vec<String> {
        const IDLE: &str = "uninitialized gamepad sticks; select explicitly to use";
        let skip_idle = |path: &std::path::Path| select.preferred.is_none() && idle.contains(path);
        let mut lines = vec![];
        let mut found = HashSet::new();
        if diagnostic && self.sdl.is_none() && matches!(self.mode, Mode::Auto | Mode::Sdl) {
            lines.push("SDL3/SDL2 unavailable".into());
        }
        let mut steam = false;
        let mut report = |id: String, pad: bool, line: String| {
            if diagnostic {
                lines.push(line);
            } else if pad && !self.seen.contains(&id) {
                eprintln!("nativ64: {line}");
            }
            if pad {
                found.insert(id);
            }
        };
        let want_key = self.picker || select.preferred.is_some();
        let key_for =
            |backend: &str, vendor, product, name: &str, parent: Option<&std::path::Path>| {
                if want_key {
                    pad_key(backend, vendor, product, name, parent)
                } else {
                    String::new()
                }
            };
        let mut selected = false;
        if let Some(api) = self.sdl.as_mut() {
            let mut index = 0;
            let devices = api.devices();
            if diagnostic && devices.is_empty() {
                report(
                    "sdl".into(),
                    false,
                    format!("{}: no joystick devices", api.backend()),
                );
            }
            let mut candidates: Vec<_> = devices
                .into_iter()
                .map(|i| {
                    let ordinal = i.mapped.then(|| {
                        let n = index;
                        index += 1;
                        n
                    });
                    (ordinal, i)
                })
                .collect();
            candidates.sort_by_key(|(_, i)| !steam_virtual(i.vendor, i.product, &i.name));
            for (index, i) in candidates {
                steam |= i.vendor == 0x28de;
                let mut chosen = false;
                let ordinal = index.map_or_else(|| "-".into(), |n| n.to_string());
                let key = key_for(
                    api.backend(),
                    i.vendor,
                    i.product,
                    &i.name,
                    i.parent.as_deref(),
                );
                let uninitialized = i.parent.as_deref().is_some_and(skip_idle);
                let reason = if select.preferred.as_ref().is_some_and(|p| p != &key) {
                    "not the saved controller"
                } else if !i.mapped {
                    "no SDL mapping"
                } else if uninitialized {
                    IDLE
                } else {
                    let reject = select
                        .preferred
                        .is_none()
                        .then(|| select.reject(index.unwrap(), &i.name))
                        .flatten();
                    if self.instance == Some(i.instance) {
                        chosen = true;
                        "connected"
                    } else if let Some(reason) = reject {
                        reason
                    } else if self.instance.is_some() || self.kernel.is_some() || selected {
                        "another pad selected"
                    } else if diagnostic {
                        chosen = true;
                        "first matching mapped pad (not opened)"
                    } else if api.open(i.key) {
                        self.instance = Some(i.instance);
                        self.sdl_state = api.state();
                        self.opened_at = Some(super::now_micros());
                        self.sdl_input = api.path().and_then(|path| {
                            super::playstation::sys_device(&std::fs::metadata(path).ok()?)
                        });
                        self.generation += 1;
                        chosen = true;
                        "opened"
                    } else {
                        "open failed"
                    }
                };
                selected |= chosen;
                report(
                    format!("sdl:{}:{chosen}", i.instance),
                    true,
                    if self.picker {
                        picker_row(
                            &key,
                            i.parent.as_deref(),
                            if !i.mapped {
                                "diagnostic-only"
                            } else if uninitialized || select.reject(index.unwrap(), &i.name).is_some() {
                                "explicit-only"
                            } else {
                                "automatic"
                            },
                            chosen,
                            reason,
                        )
                    } else {
                        format!(
                        "{} {} {:04x}:{:04x} GUID={} mapping={} index={ordinal} {}={} ({reason})",
                        api.backend(),
                        i.name,
                        i.vendor,
                        i.product,
                        i.guid,
                        i.mapped,
                        if diagnostic { "would choose" } else { "chosen" },
                        yes(chosen)
                    )
                    },
                );
            }
        }
        let sdl_selected = selected || self.instance.is_some();
        let mut indices = HashMap::new();
        let mut candidates = Vec::new();
        for n in nodes {
            steam |= n.vendor == 0x28de;
            let legacy = self.mode == Mode::Js && n.node == "js0";
            let layout = if legacy {
                Ok(Layout::default())
            } else {
                n.layout
            };
            let mapped = layout.is_ok();
            // Count js/event siblings once. Keep the chosen device until it disconnects,
            // even if the removal of another device changes the enumeration indices.
            let index = mapped.then(|| {
                let next = indices.len();
                *indices.entry(n.input.clone()).or_insert(next)
            });
            // Assign ordinals before applying filters, including the explicit-only joystick filter.
            let key = key_for(n.backend(), n.vendor, n.product, &n.name, Some(&n.input));
            let explicit = match &select.preferred {
                Some(saved) => saved == &key,
                None => select.index.is_some() || select.name.is_some(),
            };
            candidates.push((
                n,
                legacy,
                key,
                layout.and_then(|l| if skip_idle(&n.input) { Err(IDLE) } else { l.for_selection(explicit) }),
                index,
            ));
        }
        // Keep the device ordinals; within a device prefer timestamped evdev.
        candidates.sort_by_key(|(n, _, _, _, index)| {
            (!steam_virtual(n.vendor, n.product, &n.name), *index, n.js())
        });
        for (n, legacy, key, layout, index) in candidates {
            let mapped = layout.is_ok();
            let ordinal = index.map_or_else(|| "-".into(), |i| i.to_string());
            let mut chosen = false;
            let reason: String = (|| {
                if self.mode == Mode::Off {
                    return "host input off".into();
                }
                if self.mode == Mode::Js && !legacy {
                    return "legacy js0 only".into();
                }
                if select.preferred.as_ref().is_some_and(|p| p != &key) {
                    return "not the saved controller".into();
                }
                let layout = match layout {
                    Ok(l) => l,
                    Err(r) => return r.into(),
                };
                if self.mode == Mode::Sdl || sdl_selected {
                    return "SDL backend selected".into();
                }
                if let Some(k) = &self.kernel {
                    if k.node == n.node && k.input == n.input {
                        chosen = true;
                        return "connected".into();
                    }
                    return if k.input == n.input {
                        "same input device"
                    } else {
                        "another pad selected"
                    }
                    .into();
                }
                if !legacy && select.preferred.is_none() {
                    if let Some(r) = index.and_then(|i| select.reject(i, &n.name)) {
                        return r.into();
                    }
                }
                match open(n, layout) {
                    Ok(reader) => {
                        self.kernel = Some(Kernel {
                            reader,
                            node: n.node.clone(),
                            feedback: n.feedback(),
                            identity: super::rumble::Identity::selected(&n.input),
                            input: n.input.clone(),
                        });
                        self.generation += 1;
                        chosen = true;
                        "opened read-only".into()
                    }
                    Err(e) => format!("open failed: {e}"),
                }
            })();
            report(
                format!("{}:{}:{chosen}", n.input.display(), n.node),
                mapped,
                if self.picker {
                    picker_row(
                        &key,
                        Some(&n.input),
                        if (!legacy && n.layout.is_err())
                            || !(self.mode == Mode::Auto || legacy)
                            || reason.starts_with("open failed")
                        {
                            "diagnostic-only"
                        } else if !legacy
                            && (!mapped || index.and_then(|i| select.reject(i, &n.name)).is_some())
                        {
                            "explicit-only"
                        } else {
                            "automatic"
                        },
                        chosen,
                        &reason,
                    )
                } else {
                    format!(
                    "{} {} {} {:04x}:{:04x} GUID={} mapping={} index={ordinal} chosen={} ({reason})",
                    n.backend(),
                    n.node,
                    n.name,
                    n.vendor,
                    n.product,
                    if mapped { &n.guid } else { "-" },
                    if mapped { "kernel" } else { "none" },
                    yes(chosen)
                )
                },
            );
        }
        self.seen = found;
        if diagnostic && lines.is_empty() {
            lines.push("No input devices found".into());
        }
        if steam && diagnostic {
            lines.push(STEAM_HINT.into());
        }
        if steam && !self.steam {
            self.axes = None;
            self.steam_since = Some(Instant::now());
        }
        self.steam = steam;
        lines
    }
    /// Follows the selected pad's touchpad click. Whether it changed (a new selection lets go of
    /// a held click).
    fn poll_touch(&mut self) -> bool {
        let selected = self.selected_input().map(std::path::Path::to_path_buf);
        if selected != self.touch_for {
            self.touch = selected.as_deref().and_then(|s| {
                use super::touchpad::{Touchpad, Unavailable};
                match Touchpad::open(s) {
                    Ok(t) => {
                        eprintln!(
                            "nativ64: PlayStation touchpad click presses View (read from {}{})",
                            t.node.display(),
                            if t.from_hidraw() { ", the pad's reports" } else { "" }
                        );
                        Some(t)
                    }
                    Err(Unavailable::NotSony) => None,
                    Err(Unavailable::Unreadable(why)) => {
                        eprintln!(
                            "nativ64: PlayStation touchpad click unavailable, Create stays View ({why}); \
                             install the DualSense udev rule (docs/launcher.md, Controller)"
                        );
                        None
                    }
                }
            });
            self.touch_for = selected;
            return std::mem::take(&mut self.touch_down);
        }
        let Some(t) = self.touch.as_mut() else { return false };
        match t.read() {
            Ok(changed) => {
                self.touch_down = t.down();
                changed
            }
            Err(_) => {
                self.touch = None;
                std::mem::take(&mut self.touch_down)
            }
        }
    }
    fn sample(&mut self, changed: impl FnMut(u64, PadState)) -> Drain {
        if self.instance.is_none()
            && self.kernel.is_none()
            && self.next.is_none_or(|t| Instant::now() >= t)
        {
            self.refresh(false);
            self.next = Some(Instant::now() + DISCOVERY);
        }
        // Every level handed on carries the click, so a pad event never reads as its release.
        let touch_changed = self.poll_touch();
        let touch = if self.touch_down { super::VIEW } else { 0 };
        let mut outer = changed;
        let mut changed = move |time: u64, mut pad: PadState| {
            pad.buttons |= touch;
            outer(time, pad)
        };
        if let Some(time) = self.opened_at.take() {
            changed(time, self.sdl_state);
        }
        let mut more = false;
        if let Some(api) = self.sdl.as_mut() {
            for i in 0..SDL_EVENTS_PER_READ {
                let Some(event) = api.poll() else { break };
                more = i + 1 == SDL_EVENTS_PER_READ;
                match event.change {
                    sdl::Change::Added => self.next = None,
                    _ if self.instance != Some(event.which) => (),
                    sdl::Change::Removed => {
                        api.close();
                        self.instance = None;
                        self.sdl_input = None;
                        self.generation += 1;
                        self.next = None;
                        changed(event.time, PadState::default());
                    }
                    sdl::Change::Motion => (),
                    sdl::Change::Button(bit, down) => {
                        if down {
                            self.sdl_state.buttons |= bit;
                        } else {
                            self.sdl_state.buttons &= !bit;
                        }
                        changed(event.time, self.sdl_state);
                    }
                }
            }
        }
        let state = if self.instance.is_some() {
            if !more {
                // Events supply press latches; SDL owns the current level.
                self.sdl_state = self.sdl.as_ref().unwrap().state();
            }
            Some(self.sdl_state)
        } else if let Some(k) = self.kernel.as_mut() {
            let s = k.reader.sample(&mut changed);
            if s.is_none() {
                self.kernel = None;
                self.generation += 1;
                self.next = None;
            }
            s.map(|drain| {
                more |= drain.more;
                drain.pad
            })
        } else {
            None
        };
        let mut s = state.unwrap_or_default();
        s.buttons |= touch;
        if touch_changed {
            changed(super::now_micros(), s);
        }
        if self.steam && self.steam_since.is_some() {
            let axes = [
                s.left_x,
                s.left_y,
                s.right_x,
                s.right_y,
                s.left_trigger,
                s.right_trigger,
            ];
            if self
                .axes
                .is_some_and(|a| a.iter().zip(axes).any(|(x, y)| (x - y).abs() > 0.03))
            {
                self.steam_since = None;
            } else if self
                .steam_since
                .is_some_and(|t| t.elapsed() >= Duration::from_secs(8))
            {
                eprintln!("nativ64: {STEAM_HINT}");
                self.steam_since = None;
            }
            self.axes.get_or_insert(axes);
        }
        Drain { pad: s, more }
    }
    fn publish(&mut self, shared: &Mutex<Published>, pending: &mut Published) -> bool {
        let mut gate = std::mem::take(&mut self.menu);
        let mut menu = super::padmenu::Global;
        // The mods see what passed the menu's gate, and the title what they leave of it.
        let mods = (self.mods)();
        let observe = |pending: &mut Published, time: u64, pad: PadState| {
            let pad = super::through_mods(mods, pad);
            if super::menumouse::pad_activity(pending.pad, pad) {
                super::grab::used(super::grab::Device::Pad);
            }
            super::menumouse::observe_pad(pending.pad, pad);
            pending.observe(time, pad);
        };
        let drain = self.sample(|time, pad| {
            let mut emit = |t, p| observe(pending, t, p);
            let pad = gate.step(time, pad, Instant::now(), &mut menu, &mut emit);
            observe(pending, time, pad);
        });
        // A backend level is authoritative but not itself a button event.
        // Reconciling it must not invent a fresh press timestamp.
        let mut emit = |t, p| observe(pending, t, p);
        let level = gate.step(super::now_micros(), drain.pad, Instant::now(), &mut menu, &mut emit);
        let level = super::through_mods(mods, level);
        self.menu = gate;
        super::menumouse::observe_pad(pending.pad, level);
        pending.pad = level;
        if !drain.more {
            // Commit the level and the press latches atomically. Never let a
            // poll mistake the middle of a capped backend read for a level.
            *shared.lock().unwrap_or_else(|e| e.into_inner()) = *pending;
        }
        drain.more
    }
    pub fn generation(&self) -> u64 {
        self.generation
    }
    pub fn sdl_rumble(&self, levels: (u16, u16)) -> Option<bool> {
        self.sdl
            .as_ref()
            .filter(|_| self.instance.is_some())
            .map(|s| s.rumble(levels.0, levels.1))
    }
    fn selected_input(&self) -> Option<&std::path::Path> {
        self.sdl_input
            .as_deref()
            .or_else(|| self.kernel.as_ref().map(|k| k.input.as_path()))
    }
    pub fn feedback(&self) -> Option<(PathBuf, &super::rumble::Identity)> {
        let kernel = self.kernel.as_ref()?;
        Some((kernel.feedback.clone()?, kernel.identity.as_ref()?))
    }
}
fn steam_virtual(vendor: u16, product: u16, name: &str) -> bool {
    (vendor, product) == (0x28de, 0x11ff) || name.eq_ignore_ascii_case("Steam Virtual Gamepad")
}
fn yes(chosen: bool) -> &'static str {
    if chosen {
        "yes"
    } else {
        "no"
    }
}
/// The owner's latest complete drain. One generation per rising edge lets
/// each GameInput object consume its own pressed-since-last-poll latch.
#[derive(Copy, Clone, Default)]
pub(super) struct Published {
    pad: PadState,
    generation: u64,
    rises: [(u64, u64); u32::BITS as usize], // (generation, source time)
}
impl Published {
    pub(super) fn observe(&mut self, time: u64, pad: PadState) {
        let mut rising = pad.buttons & !self.pad.buttons;
        if rising != 0 {
            self.generation += 1;
            while rising != 0 {
                self.rises[rising.trailing_zeros() as usize] = (self.generation, time);
                rising &= rising - 1;
            }
        }
        self.pad = pad;
    }
}
static PUBLISHED: LazyLock<Arc<Mutex<Published>>> = LazyLock::new(Default::default);
pub(super) struct Cursor {
    published: Arc<Mutex<Published>>,
    seen: u64,
}
impl Cursor {
    pub(super) fn new(published: Arc<Mutex<Published>>) -> Self {
        let seen = published
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .generation;
        Self { published, seen }
    }
    pub fn subscribe() -> Self {
        Self::new(PUBLISHED.clone())
    }
    pub(super) fn drain(&mut self, masked_through: &[Option<u64>; 32]) -> (PadState, u32) {
        let snapshot = self.published.lock().unwrap_or_else(|e| e.into_inner());
        let mut pressed = 0;
        if snapshot.generation != self.seen {
            for (i, &(generation, time)) in snapshot.rises.iter().enumerate() {
                if generation > self.seen && masked_through[i].is_none_or(|t| time > t) {
                    pressed |= 1 << i;
                }
            }
            self.seen = snapshot.generation;
        }
        (snapshot.pad, pressed)
    }
}
const DISCOVERY: Duration = Duration::from_secs(2);

fn owned(fd: i32) -> Option<OwnedFd> {
    (fd >= 0).then(|| unsafe { OwnedFd::from_raw_fd(fd) })
}
fn eventfd() -> Option<OwnedFd> {
    owned(unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) })
}
static WAKE: LazyLock<Option<OwnedFd>> = LazyLock::new(eventfd);
fn signal(fd: i32) {
    // Coalescing counter: a request before poll starts is not lost.
    unsafe { libc::eventfd_write(fd, 1) };
}
pub(super) fn wake() {
    if let Some(fd) = WAKE.as_ref() {
        signal(fd.as_raw_fd());
    }
}
fn hotplug_watch() -> Option<OwnedFd> {
    let fd = owned(unsafe { libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC) })?;
    let watch = unsafe {
        libc::inotify_add_watch(
            fd.as_raw_fd(),
            c"/dev/input".as_ptr(),
            libc::IN_CREATE
                | libc::IN_DELETE
                | libc::IN_MOVED_TO
                | libc::IN_MOVED_FROM
                | libc::IN_ATTRIB,
        )
    };
    (watch >= 0).then_some(fd)
}
impl Host {
    fn wait(&mut self, wake_fd: i32, watch: i32) {
        if self.instance.is_some() {
            self.sdl.as_ref().unwrap().wait();
            return;
        }
        // The settings menu's gate looks again soon while a press waits or the menu is open.
        let limit = self.menu.wake_within(Instant::now());
        // Connected: input, disconnect, output requests, or output maintenance.
        // Disconnected: hotplug or the next discovery (watch is optional).
        let timeout = if self.kernel.is_some() {
            DISCOVERY
        } else {
            self.next
                .map(|t| t.saturating_duration_since(Instant::now()))
                .unwrap_or_default()
        };
        let timeout = limit.map_or(timeout, |l| timeout.min(l));
        let mut fds = [
            wake_fd,
            watch,
            self.kernel.as_ref().map_or(-1, |k| k.reader.fd()),
            self.touch.as_ref().map_or(-1, |t| t.fd()),
        ]
        .map(|fd| libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        });
        let ms = timeout.as_nanos().div_ceil(1_000_000).min(i32::MAX as u128) as i32;
        unsafe {
            libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, ms);
            if fds[0].revents != 0 {
                libc::eventfd_read(wake_fd, &mut 0);
            }
            if fds[1].revents != 0 {
                let mut buf = [0u8; 4096];
                libc::read(watch, buf.as_mut_ptr().cast(), buf.len());
                self.next = None;
                self.input_stamp = None;
            }
        }
    }
}
static STOP: AtomicBool = AtomicBool::new(false);
static ACTIVE: AtomicBool = AtomicBool::new(false);

/// The runner owns one session. Only this worker ever touches runtime pad handles.
#[must_use]
pub fn init_host_pad() -> impl Drop {
    struct Session(Option<std::thread::JoinHandle<()>>);
    impl Drop for Session {
        fn drop(&mut self) {
            if let Some(worker) = self.0.take() {
                STOP.store(true, Ordering::Release);
                wake();
                let _ = worker.join();
            }
        }
    }
    if Mode::env() == Mode::Off {
        return Session(None);
    }
    let Some(wake_fd) = WAKE.as_ref() else {
        eprintln!("nativ64: cannot allocate wake fd for pad reader");
        return Session(None);
    };
    STOP.store(false, Ordering::Release);
    ACTIVE.store(true, Ordering::Release);
    let worker = std::thread::Builder::new()
        .name("nativ64-pad".into())
        .spawn(|| {
            struct Done;
            impl Drop for Done {
                fn drop(&mut self) {
                    ACTIVE.store(false, Ordering::Release);
                }
            }
            let _done = Done;
            let mut host = Host::new();
            let mut output = super::rumble::Output::default();
            let mut sony = super::playstation::Output::default();
            let watch = hotplug_watch();
            let mut pending = Published::default();
            while !STOP.load(Ordering::Acquire) {
                let more = host.publish(&PUBLISHED, &mut pending);
                output.update(&host);
                sony.update(host.generation(), host.selected_input());
                if more {
                    continue; // service output and stop, but do not sleep on a full read
                }
                host.wait(
                    wake_fd.as_raw_fd(),
                    watch.as_ref().map_or(-1, AsRawFd::as_raw_fd),
                );
            }
            sony.update(host.generation(), None);
        })
        .map_err(|e| {
            ACTIVE.store(false, Ordering::Release);
            eprintln!("nativ64: cannot start pad reader: {e}");
        })
        .ok();
    Session(worker)
}

#[cfg(test)]
pub(crate) fn stop_requested() -> bool {
    STOP.load(Ordering::Acquire)
}

/// Guest process exits bypass destructors. Give the worker a bounded chance to close SDL.
pub(crate) fn stop_before_exit() {
    STOP.store(true, Ordering::Release);
    wake();
    let until = Instant::now() + Duration::from_millis(50);
    while ACTIVE.load(Ordering::Acquire) && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(1));
    }
}
pub fn list_pads(picker: bool) -> String {
    let mut host = Host::new();
    host.picker = picker;
    let mut lines = host.refresh(true);
    // Picker rows start with PAD; the launcher skips these lines there.
    lines.extend(super::playstation::access_report());
    lines.join("\n")
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    #[test]
    fn disconnected_owner_waits_for_discovery_or_a_request() {
        let mut host = Host::with_backend(Mode::Auto, Selector::default(), None);
        let wake = eventfd().unwrap();
        let start = Instant::now();
        for _ in 0..2 {
            host.next = Some(Instant::now() + DISCOVERY);
            host.wait(wake.as_raw_fd(), -1);
        }
        let elapsed = start.elapsed().as_secs_f64();
        eprintln!(
            "idle owner: 2 timeout wakes in {elapsed:.3}s ({:.3}/s)",
            2. / elapsed
        );
        assert!(elapsed >= 4.0);
        host.next = Some(Instant::now() + DISCOVERY);
        signal(wake.as_raw_fd()); // request arrived before entering poll
        let start = Instant::now();
        host.wait(wake.as_raw_fd(), -1);
        assert!(start.elapsed() < Duration::from_secs(1));
    }
    #[test]
    fn mode_selects_backends() {
        for (v, m) in [
            (None, Mode::Auto),
            (Some("auto"), Mode::Auto),
            (Some("sdl"), Mode::Sdl),
            (Some("js"), Mode::Js),
            (Some("off"), Mode::Off),
            (Some(" 0 "), Mode::Off),
            (Some("on"), Mode::Auto),
        ] {
            assert_eq!(Mode::parse(v), m);
        }
    }
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    #[derive(Default)]
    struct Fake {
        plugged: Arc<AtomicU32>,
        opens: Arc<AtomicU32>,
        levels: Arc<AtomicU32>,
        queue: Arc<Mutex<VecDeque<sdl::Event>>>,
        opened: u32,
        buttons: Arc<AtomicU32>,
    }
    impl sdl::Api for Fake {
        fn backend(&self) -> &'static str {
            "FakeSDL"
        }
        fn devices(&self) -> Vec<sdl::Info> {
            let key = self.plugged.load(Relaxed);
            if key == 0 {
                return vec![];
            };
            vec![
                sdl::Info {
                    key: 99,
                    instance: 99,
                    parent: None,
                    name: "physical Steam Controller".into(),
                    guid: "other".into(),
                    vendor: 0x28de,
                    product: 1,
                    mapped: true,
                },
                sdl::Info {
                    key,
                    instance: key,
                    parent: Some("fake-virtual-pad".into()),
                    name: "Steam".into(),
                    guid: "abcd".into(),
                    vendor: 0x28de,
                    product: 0x11ff,
                    mapped: true,
                },
            ]
        }
        fn open(&mut self, key: u32) -> bool {
            self.opens.fetch_add(1, Relaxed);
            self.opened = key;
            true
        }
        fn state(&self) -> PadState {
            PadState {
                buttons: self.buttons.load(Relaxed),
                ..Default::default()
            }
        }
        fn close(&mut self) {
            self.opened = 0;
        }
        fn poll(&mut self) -> Option<sdl::Event> {
            self.queue.lock().unwrap().pop_front()
        }
        fn rumble(&self, lo: u16, hi: u16) -> bool {
            self.levels
                .store((u32::from(lo) << 16) | u32::from(hi), Relaxed);
            true
        }
    }
    #[test]
    fn diagnostic_never_opens_sdl_and_hotplug_retargets_feedback() {
        let plugged = Arc::new(AtomicU32::new(0));
        let opens = Arc::new(AtomicU32::new(0));
        let levels = Arc::new(AtomicU32::new(0));
        let queue = Arc::new(Mutex::new(VecDeque::new()));
        let buttons = Arc::new(AtomicU32::new(0));
        let api = Fake {
            buttons: buttons.clone(),
            queue: queue.clone(),
            plugged: plugged.clone(),
            opens: opens.clone(),
            levels: levels.clone(),
            opened: 0,
        };
        let mut h = Host::with_backend(Mode::Auto, Selector::default(), Some(Box::new(api)));
        h.next = Some(Instant::now() + Duration::from_secs(60)); // only fake inventory
        h.select_inventory(false, &[]);
        assert!(h.instance.is_none());
        plugged.store(1, Relaxed);
        queue.lock().unwrap().push_back(sdl::Event {
            which: 1,
            time: 0,
            change: sdl::Change::Added,
        });
        h.sample(|_, _| {});
        assert!(h.next.is_none(), "SDL add makes discovery due now");
        let lines = h.select_inventory(true, &[]);
        assert!(lines[0].contains("index=1 would choose=yes"));
        assert!(lines[1].contains("index=0 would choose=no"));
        assert!(lines.iter().any(|s| s.contains("Desktop Layout")));
        assert_eq!(opens.load(Relaxed), 0);
        // A newly visible SDL pad must not take over while a kernel reader is connected.
        use std::os::{fd::OwnedFd, unix::net::UnixStream};
        let (rx, tx) = UnixStream::pair().unwrap();
        rx.set_nonblocking(true).unwrap();
        h.kernel = Some(Kernel {
            reader: linux::Reader::Event(linux::Events::from_file(
                std::fs::File::from(OwnedFd::from(rx)),
                Layout::default(),
                0,
            )),
            input: "kernel".into(),
            node: "simulated".into(),
            feedback: None,
            identity: None,
        });
        h.select_inventory(false, &[]);
        assert_eq!(opens.load(Relaxed), 0);
        tx.shutdown(std::net::Shutdown::Write).unwrap();
        h.sample(|_, _| {});
        assert!(h.kernel.is_none());
        h.select.preferred = Some("unplugged".into());
        h.select_inventory(false, &[]);
        assert_eq!(h.select.preferred.as_deref(), Some("unplugged"));
        h.select_inventory(false, &[]);
        assert_eq!(opens.load(Relaxed), 1);
        let shared = Arc::new(Mutex::new(Published::default()));
        let readers = [(); 2].map(|()| {
            let mut reader = super::super::State::new(super::super::Script::parse("8@0+10"));
            reader.taken = || true; // only the test script supplies overlay buttons
            reader.history.get_mut().unwrap().cursor = Some(Cursor::new(shared.clone()));
            reader.poll_at(Duration::ZERO, 5);
            reader
        });
        let event = |which, time, change| sdl::Event {
            which,
            time,
            change,
        };
        queue.lock().unwrap().extend([
            event(99, 5, sdl::Change::Button(super::super::X, true)),
            event(1, 10, sdl::Change::Button(super::super::A, true)),
            event(1, 30, sdl::Change::Button(super::super::A, false)),
        ]);
        let mut pending = Published::default();
        h.publish(&shared, &mut pending); // down AND up in one drain
        for reader in readers {
            assert_eq!(
                reader.poll_at(Duration::ZERO, 40).pad.buttons,
                super::super::B
            );
            let history = reader.history.lock().unwrap();
            assert_eq!(
                history
                    .entries
                    .iter()
                    .map(|e| (e.timestamp, e.pad.buttons))
                    .collect::<Vec<_>>(),
                [
                    (5, super::super::B),
                    (40, super::super::A | super::super::B),
                    (40, super::super::B)
                ]
            );
            assert_eq!(history.temporal(20).unwrap().pad.buttons, super::super::B);
        }
        // A busy SDL queue spans capped reads without losing the tail event.
        queue
            .lock()
            .unwrap()
            .extend((0..=SDL_EVENTS_PER_READ).map(|i| {
                event(
                    1,
                    41 + i as u64,
                    sdl::Change::Button(super::super::A, i % 2 == 0),
                )
            }));
        let mut staged = 0;
        let first = h.sample(|_, _| staged += 1);
        assert_eq!(staged, SDL_EVENTS_PER_READ);
        assert!(first.more);
        assert_eq!(first.pad.buttons, 0);
        buttons.store(super::super::A, Relaxed);
        let last = h.sample(|_, _| staged += 1);
        assert!(!last.more);
        assert_eq!(last.pad.buttons, super::super::A);
        assert_eq!(staged, SDL_EVENTS_PER_READ + 1);
        assert_eq!(h.sdl_rumble((1, 2)), Some(true));
        assert_eq!(levels.load(Relaxed), 0x10002);
        queue
            .lock()
            .unwrap()
            .push_back(event(1, 50, sdl::Change::Removed));
        plugged.store(0, Relaxed);
        assert_eq!(h.sample(|_, _| {}).pad, PadState::default());
        assert_eq!(h.sdl_rumble((3, 4)), None);
        assert!(h.next.is_none());
        plugged.store(2, Relaxed);
        h.select.preferred = Some(pad_key(
            "FakeSDL",
            0x28de,
            1,
            "physical Steam Controller",
            None,
        ));
        h.select_inventory(false, &[]);
        assert_eq!(h.instance, Some(99));
        assert_eq!(opens.load(Relaxed), 2);
    }
    #[test]
    fn sdl_open_level_is_observed_before_queued_release() {
        use super::super::{History, Overlay, A};
        let fake = Fake::default();
        fake.plugged.store(1, Relaxed);
        let buttons = fake.buttons.clone();
        buttons.store(A, Relaxed);
        let queue = fake.queue.clone();
        let mut host = Host::with_backend(Mode::Sdl, Selector::default(), Some(Box::new(fake)));
        let shared = Arc::new(Mutex::new(Published::default()));
        let mut h = History {
            cursor: Some(Cursor::new(shared.clone())),
            ..Default::default()
        };
        let open = Overlay::default();
        let issued = h.update(5, open);
        host.select_inventory(false, &[]);
        buttons.store(0, Relaxed);
        queue.lock().unwrap().push_back(sdl::Event {
            which: 1,
            time: 10,
            change: sdl::Change::Button(A, false),
        });
        assert!(!host.publish(&shared, &mut Published::default()));
        let current = h.update(20, open);
        let press = h.relative(issued, true).unwrap().unwrap();
        assert_eq!((press.timestamp, press.pad.buttons), (20, A));
        assert_eq!(h.relative(press, true), Ok(Some(current)));
        assert_eq!(current.pad.buttons, 0);
    }
    #[test]
    fn the_mods_see_the_pad_first_and_the_title_gets_what_they_leave() {
        use super::super::{ModPad, A, B};
        static SEEN: AtomicU32 = AtomicU32::new(0);
        fn keep_a(pad: &mut ModPad) {
            SEEN.fetch_or(pad.buttons, Relaxed);
            pad.buttons &= !A;
            pad.left_x = 0.0;
        }
        let fake = Fake::default();
        fake.plugged.store(1, Relaxed);
        let queue = fake.queue.clone();
        let held = fake.buttons.clone();
        held.store(A | B, Relaxed);
        let mut host = Host::with_backend(Mode::Sdl, Selector::default(), Some(Box::new(fake)));
        host.mods = || Some(keep_a);
        host.select_inventory(false, &[]);
        let shared = Arc::new(Mutex::new(Published::default()));
        let mut pending = Published::default();
        for b in [A, B] {
            queue.lock().unwrap().push_back(sdl::Event { which: 1, time: 10, change: sdl::Change::Button(b, true) });
        }
        while host.publish(&shared, &mut pending) {}
        assert_eq!(SEEN.load(Relaxed) & (A | B), A | B);
        let published = shared.lock().unwrap().pad;
        assert_eq!(published.buttons & (A | B), B);
        assert_eq!(published.left_x, 0.0);
        // Without a filter the title gets the pad as it is.
        host.mods = || None;
        held.store(A, Relaxed);
        queue.lock().unwrap().push_back(sdl::Event { which: 1, time: 20, change: sdl::Change::Button(B, false) });
        while host.publish(&shared, &mut pending) {}
        assert_eq!(shared.lock().unwrap().pad.buttons & (A | B), A);
    }
    #[test]
    fn split_drain_cannot_publish_half_a_gated_tap() {
        use super::super::{History, Overlay};
        let fake = Fake::default();
        fake.plugged.store(1, Relaxed);
        let queue = fake.queue.clone();
        let mut host = Host::with_backend(Mode::Sdl, Selector::default(), Some(Box::new(fake)));
        host.select_inventory(false, &[]);
        let shared = Arc::new(Mutex::new(Published::default()));
        let mut h = History {
            cursor: Some(Cursor::new(shared.clone())),
            ..Default::default()
        };
        let open = Overlay::default();
        h.update(5, Overlay { held: true, ..open });
        let issued = h.update(20, open);
        let mut pending = Published::default();
        for capped in [true, false] {
            let event = |time, change| sdl::Event {
                which: 1,
                time,
                change,
            };
            if capped {
                queue
                    .lock()
                    .unwrap()
                    .extend((1..SDL_EVENTS_PER_READ).map(|_| event(8, sdl::Change::Motion)));
            }
            queue
                .lock()
                .unwrap()
                .push_back(event(10, sdl::Change::Button(super::super::A, true)));
            if capped {
                queue
                    .lock()
                    .unwrap()
                    .push_back(event(15, sdl::Change::Button(super::super::A, false)));
            }
            assert_eq!(host.publish(&shared, &mut pending), capped);
            let t = if capped { 30 } else { 50 };
            assert_eq!(h.update(t, open), issued);
            if !capped {
                // Even if only the stale down has reached the event queue,
                // SDL's current button snapshot already says released.
                queue
                    .lock()
                    .unwrap()
                    .push_back(event(15, sdl::Change::Button(super::super::A, false)));
            }
            assert!(!host.publish(&shared, &mut pending));
            assert_eq!(h.update(t + 10, open), issued);
            assert_eq!(h.relative(issued, true), Ok(None));
        }
    }
    #[test]
    fn coalescing_owner_presses_does_not_expire_an_issued_reading() {
        use super::super::{History, Overlay, A, HISTORY};
        let shared = Arc::new(Mutex::new(Published::default()));
        let mut h = History {
            cursor: Some(Cursor::new(shared.clone())),
            ..Default::default()
        };
        let open = Overlay::default();
        let old = h.update(0, open);
        let rest = PadState::default();
        let down = PadState { buttons: A, ..rest };
        for time in 0..HISTORY as u64 + 2 {
            shared
                .lock()
                .unwrap()
                .observe(time, if time % 2 == 0 { down } else { rest });
        }
        let current = h.update(5000, open);
        assert_eq!(h.entries.len(), 3);
        let tap = h.relative(old, true).unwrap().unwrap();
        assert_eq!((tap.pad, tap.timestamp), (down, 5000));
        assert_eq!(h.relative(tap, true), Ok(Some(current)));
        assert_eq!(h.temporal(5000), Some(current));
        // Only eviction of *public* readings can expire the issued cursor.
        for i in 0..HISTORY {
            h.update(
                5001 + i as u64,
                Overlay {
                    held: false,
                    pad: if i % 2 == 0 { down } else { rest },
                },
            );
        }
        assert_eq!(h.entries.len(), HISTORY);
        assert_eq!(
            h.relative(old, true),
            Err(super::super::GAMEINPUT_E_REFERENCE_READING_TOO_OLD)
        );
    }
    #[test]
    fn disconnected_discovery_retries_saved_explicit_pad_and_preserves_filters() {
        let mut node = linux::Node {
            node: "event7".into(),
            input: "test-pad".into(),
            name: "Flight".into(),
            guid: String::new(),
            vendor: 1,
            product: 2,
            layout: Ok(Layout {
                explicit_only: true,
                ..Default::default()
            }),
        };
        let key = pad_key("evdev", 1, 2, "Flight", None);
        let mut host = Host::with_backend(
            Mode::Auto,
            Selector {
                preferred: Some(key),
                name: Some("other".into()),
                ..Default::default()
            },
            None,
        );
        let mut open = |_: &linux::Node, layout| {
            Ok(linux::Reader::Event(linux::Events::from_file(
                std::fs::File::open("/dev/null").unwrap(),
                layout,
                0,
            )))
        };
        host.select_with(false, &[], |_| false, &mut open);
        host.select_with(false, std::slice::from_ref(&node), |_| false, &mut open);
        assert_eq!(host.kernel.take().unwrap().node, "event7");
        // Even a normally Automatic pad must satisfy the fallback name filter.
        node.layout = Ok(Layout::default());
        host.select.preferred = Some("missing".into());
        host.select_with(false, std::slice::from_ref(&node), |_| false, &mut open);
        assert!(host.kernel.is_none());
        host.picker = true;
        for (name, index, chosen) in [
            ("other", "0", false),
            ("flight", "1", false),
            ("flight", "0", true),
        ] {
            host.select.name = Some(name.into());
            host.select.index = Some(index.into());
            let lines = host.select_with(true, std::slice::from_ref(&node), |_| false, &mut open);
            let row = lines.iter().find(|line| line.starts_with("PAD\t")).unwrap();
            assert_eq!(row.split('\t').nth(2), Some(yes(chosen)));
            assert_eq!(
                row.split('\t').nth(1),
                Some(if chosen { "automatic" } else { "explicit-only" })
            );
        }
    }
    #[test]
    fn idle_gamepad_skips_all_siblings_until_the_first_report() {
        let nodes = ["js0", "event7"].map(|node| linux::Node {
            node: node.into(),
            input: "fake-virtual-pad".into(),
            name: "Pad".into(),
            guid: String::new(),
            vendor: 1,
            product: 2,
            layout: Ok(Layout::default()),
        });
        let idle = |n: &linux::Node| n.node == "event7";
        let never = |_: &linux::Node, _: Layout| panic!("idle input opened");
        let mut host = Host::with_backend(Mode::Auto, Selector::default(), None);
        host.picker = true;
        let mut rows = host.select_with(true, &nodes, idle, never);
        rows.retain(|l| l.starts_with("PAD\t"));
        assert_eq!(rows.len(), 2);
        assert!(rows.iter().all(|l| l.starts_with("PAD\texplicit-only\tno\t") && l.contains("uninitialized")));
        host.picker = false;
        host.select_with(false, &nodes, idle, never);
        assert!(host.kernel.is_none());
        let open = |_: &linux::Node, layout| Ok(linux::Reader::Event(linux::Events::from_file(
            std::fs::File::open("/dev/null").unwrap(), layout, 0,
        )));
        host.select_with(false, &nodes, |_| false, open);
        assert_eq!(host.kernel.take().unwrap().node, "event7");
        host.select.preferred = Some(pad_key("joydev", 1, 2, "Pad", None));
        host.select_with(false, &nodes, idle, open);
        assert_eq!(host.kernel.unwrap().node, "js0");

        let api = Fake::default();
        api.plugged.store(1, Relaxed);
        let mut host = Host::with_backend(Mode::Auto, Selector::default(), Some(Box::new(api)));
        host.picker = true;
        let rows = host.select_with(true, &nodes, idle, never);
        assert!(rows[0].starts_with("PAD\texplicit-only\tno\t"));
        assert!(rows[1].starts_with("PAD\tautomatic\tyes\t"));
        host.select_with(false, &nodes, idle, never);
        assert_eq!(host.instance, Some(99), "the next mapped pad is usable");
    }

    #[test]
    fn auto_prefers_timestamped_event_sibling_but_explicit_js_still_opens() {
        let nodes = ["js0", "event7"].map(|node| linux::Node {
            node: node.into(),
            input: "pad".into(),
            name: "Pad".into(),
            guid: String::new(),
            vendor: 1,
            product: 2,
            layout: Ok(Layout::default()),
        });
        for (mode, preferred, want) in [
            (Mode::Auto, None, "event7"),
            (Mode::Js, None, "js0"),
            (
                Mode::Auto,
                Some(pad_key("joydev", 1, 2, "Pad", None)),
                "js0",
            ),
        ] {
            let mut host = Host::with_backend(
                mode,
                Selector {
                    preferred,
                    ..Default::default()
                },
                None,
            );
            host.select_with(false, &nodes, |_| false, |_, layout| {
                Ok(linux::Reader::Event(linux::Events::from_file(
                    std::fs::File::open("/dev/null").unwrap(),
                    layout,
                    0,
                )))
            });
            assert_eq!(host.kernel.unwrap().node, want);
        }
    }
    #[test]
    fn pad_filters() {
        let s = Selector {
            index: Some("1".into()),
            name: Some("8bit".into()),
            preferred: None,
        };
        assert!(s.reject(0, "8BitDo").is_some());
        assert!(s.reject(1, "xpad").is_some());
        assert!(s.reject(1, "USB 8BitDo pad").is_none());
    }
}
