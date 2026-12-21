//! Managed XCB windows. One worker owns all window state and consumes the ordinary
//! event queue, even between guest peeks. The renderer pins the content descriptor, XIDs
//! and connection together through final swap-chain release.
mod devices;
mod keyboard;
mod pointer;
use super::{input::Input, key_event, layout::aspect_fit, policy::*, KeyEvent};
use nativ64::gameinput::{self, menumouse as ui};
use nativ64::windowing::{ContentOutput, Msg, WindowBackend, WM_CLOSE, WM_SIZE};
use std::{
    collections::HashMap,
    error::Error,
    io::{Read, Write},
    net::Shutdown,
    os::{fd::AsRawFd, unix::net::UnixStream},
    sync::{
        atomic::{AtomicBool, AtomicU8, Ordering},
        mpsc, Arc, Mutex,
    },
    thread::{self, JoinHandle},
};
use x11rb::{
    connection::Connection,
    protocol::{randr::ConnectionExt as _, xproto::*, Event},
    wrapper::ConnectionExt as _,
    xcb_ffi::{load_libxcb, XCBConnection},
};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
type Job = Box<dyn FnOnce(&mut Server) + Send>;
// Only the latest adjacent WM_SIZE waits for the next peek. Hard edges go
// straight to the owning thread's Win32 queue; a stopped guest cannot fill a
// second backend queue or block the reader. Both producers post under this lock
// so a close cannot get in front of a size taken by a concurrent peek.
struct Outbox {
    size: Mutex<Option<Msg>>,
    post: Box<dyn Fn(Msg) + Send + Sync>,
}
impl Outbox {
    fn push(&self, m: Msg) {
        let mut size = self.size.lock().unwrap();
        if m.message == WM_SIZE {
            if let Some(old) = size.replace(m) {
                if old.hwnd != m.hwnd {
                    (self.post)(old);
                }
            }
        } else {
            if let Some(old) = size.take() {
                (self.post)(old);
            }
            (self.post)(m);
        }
    }
    fn flush(&self) {
        let mut size = self.size.lock().unwrap();
        if let Some(m) = size.take() {
            (self.post)(m);
        }
    }
    fn forget(&self, hwnd: usize) {
        self.size.lock().unwrap().take_if(|m| m.hwnd == hwnd);
    }
}
type Messages = Arc<Outbox>;

x11rb::atom_manager! {
    Atoms: AtomsCookie {
        WM_PROTOCOLS, WM_DELETE_WINDOW, UTF8_STRING, _NET_WM_NAME,
        _NET_WM_STATE, _NET_WM_STATE_FULLSCREEN, _NET_WM_STATE_MAXIMIZED_VERT, _NET_WM_STATE_MAXIMIZED_HORZ,
    }
}

#[derive(Clone, Copy)]
struct Area {
    x: i16,
    y: i16,
    w: u16,
    h: u16,
}
fn outputs(c: &XCBConnection, root: Window) -> Result<Vec<(String, Area)>> {
    let resources = c.randr_get_screen_resources_current(root)?.reply()?;
    let mut list = Vec::new();
    for id in resources.outputs {
        let output = c
            .randr_get_output_info(id, resources.config_timestamp)?
            .reply()?;
        if output.crtc != 0 {
            let crtc = c
                .randr_get_crtc_info(output.crtc, resources.config_timestamp)?
                .reply()?;
            if crtc.width != 0 && crtc.height != 0 {
                list.push((
                    String::from_utf8_lossy(&output.name).into_owned(),
                    Area {
                        x: crtc.x,
                        y: crtc.y,
                        w: crtc.width,
                        h: crtc.height,
                    },
                ));
            }
        }
    }
    Ok(list)
}

struct Settings {
    hide_cursor: bool,
    mode: Mode,
    area: Area,
    placed: bool,
    class: String,
    told: Told,
}
fn setting<T>((value, warning): (T, Option<String>)) -> T {
    if let Some(w) = warning {
        eprintln!("nativ64-gpu: x11: {w}");
    }
    value
}
impl Settings {
    fn read(c: &XCBConnection, screen: usize) -> Self {
        let s = &c.setup().roots[screen];
        let var = |k| std::env::var(k).ok();
        let mut mode = setting(parse_mode(var("NATIV64_WINDOW").as_deref()));
        mode = setting(mode_with_size(mode, var("NATIV64_WINDOW_SIZE").as_deref()));
        let mut area = Area {
            x: 0,
            y: 0,
            w: s.width_in_pixels,
            h: s.height_in_pixels,
        };
        let mut class = default_app_id(mode);
        let mut placed = false;
        if let Some(name) = var("NATIV64_OUTPUT").filter(|n| !n.trim().is_empty()) {
            let list = outputs(c, s.root).unwrap_or_else(|e| {
                eprintln!("nativ64-gpu: x11: RandR: {e}");
                Vec::new()
            });
            let names: Vec<_> = list.iter().map(|(n, _)| Some(n.as_str())).collect();
            let (index, warning) = pick_output(Some(&name), &names);
            if let Some(i) = setting((index, warning)) {
                area = list[i].1;
                placed = true;
                mode = Mode::Fullscreen;
                class = output_app_id(names[i]);
            }
        }
        Self {
            hide_cursor: hide_window_cursor(),
            mode,
            area,
            placed,
            class: var("NATIV64_APP_ID").unwrap_or(class),
            told: setting(parse_told(var("NATIV64_WINDOW_TOLD").as_deref())),
        }
    }
}

struct Output {
    conn: Arc<XCBConnection>,
    parent: Window,
    descriptor: Box<DxgiXcbWindow>,
    attached: AtomicBool,
}
// SAFETY: the descriptor's immutable raw connection points into `conn`;
// libxcb supports concurrent WSI calls, and only the dimensions are mutated (atomically).
unsafe impl Send for Output {}
unsafe impl Sync for Output {}
// SAFETY: Output owns the boxed descriptor, its connection and both XIDs.
unsafe impl ContentOutput for Output {
    fn descriptor(&self) -> usize {
        self.descriptor.as_ref() as *const _ as usize
    }
    fn attached(&self) -> bool {
        self.attached.load(Ordering::Acquire)
    }
}
impl Drop for Output {
    fn drop(&mut self) {
        report((|| {
            self.conn.destroy_window(self.parent)?.check()?;
            Ok(())
        })());
    }
}

struct Win {
    parent: Window,
    child: Window,
    client: (i32, i32),
    source: Option<(u32, u32)>,
    fit: (u32, u32, u32, u32),
    layout_since: u64,
    output: Arc<Output>,
    active: bool,
    maximized: bool,
}
impl Win {
    fn layout(&mut self, c: &XCBConnection) -> Result<()> {
        let (w, h) = (self.client.0 as u32, self.client.1 as u32);
        let fit = self
            .source
            .map_or((0, 0, w, h), |(sw, sh)| aspect_fit(sw, sh, w, h));
        if self.fit != fit {
            let (x, y, w, h) = fit;
            let request = c.configure_window(
                self.child,
                &ConfigureWindowAux::new()
                    .x(x as i32)
                    .y(y as i32)
                    .width(w)
                    .height(h),
            )?;
            self.layout_since = request.sequence_number();
            request.check()?;
            // Checked completion, not the earlier parent hint or the source buffer size.
            self.output.descriptor.width.store(w, Ordering::Release);
            self.output.descriptor.height.store(h, Ordering::Release);
            self.fit = fit;
        }
        Ok(())
    }
}
struct Server {
    conn: Arc<XCBConnection>,
    input: Input,
    title: Arc<AtomicU8>,
    focused: Option<usize>,
    keyboard: keyboard::Keyboard,
    devices: Option<devices::Devices>,
    pointer: pointer::Pointer,
    screen: usize,
    atoms: Atoms,
    settings: Settings,
    wins: HashMap<usize, Win>,
    parents: HashMap<Window, usize>,
    messages: Messages,
}
impl Server {
    fn create(&mut self, hwnd: usize, guest: (i32, i32), title: String) -> Result<()> {
        let c = &self.conn;
        let s = &c.setup().roots[self.screen];
        let area = self.settings.area;
        let size = match self.settings.mode {
            Mode::Windowed(asked) => windowed_size(asked, Some((area.w.into(), area.h.into()))).0,
            Mode::Fullscreen => (area.w.into(), area.h.into()),
            Mode::Maximized => guest,
        };
        let (w, h) = (size.0.clamp(1, 65535) as u16, size.1.clamp(1, 65535) as u16);
        let parent = c.generate_id()?;
        let child = c.generate_id()?;
        let attrs = CreateWindowAux::new().background_pixel(s.black_pixel);
        c.create_window(
            s.root_depth,
            parent,
            s.root,
            area.x,
            area.y,
            w,
            h,
            0,
            WindowClass::INPUT_OUTPUT,
            s.root_visual,
            &attrs.clone().event_mask(
                EventMask::STRUCTURE_NOTIFY
                    | EventMask::FOCUS_CHANGE
                    | EventMask::PROPERTY_CHANGE
                    | EventMask::KEY_PRESS
                    | EventMask::KEY_RELEASE
                    | EventMask::KEYMAP_STATE
                    | if self.devices.is_none() {
                        EventMask::ENTER_WINDOW
                            | EventMask::LEAVE_WINDOW
                            | EventMask::BUTTON_PRESS
                            | EventMask::BUTTON_RELEASE
                            | EventMask::POINTER_MOTION
                    } else {
                        EventMask::NO_EVENT
                    },
            ),
        )?
        .check()?;
        let a = &self.atoms;
        let init = (|| -> Result<()> {
            c.create_window(
                s.root_depth,
                child,
                parent,
                0,
                0,
                w,
                h,
                0,
                WindowClass::INPUT_OUTPUT,
                s.root_visual,
                &attrs.event_mask(EventMask::KEY_PRESS | EventMask::KEY_RELEASE),
            )?
            .check()?;
            if self.settings.hide_cursor {
                let blank = ChangeWindowAttributesAux::new().cursor(self.pointer.cursor);
                for window in [parent, child] {
                    c.change_window_attributes(window, &blank)?.check()?;
                }
            }
            c.change_property8(
                PropMode::REPLACE,
                parent,
                AtomEnum::WM_NAME,
                AtomEnum::STRING,
                title.as_bytes(),
            )?
            .check()?;
            c.change_property8(
                PropMode::REPLACE,
                parent,
                a._NET_WM_NAME,
                a.UTF8_STRING,
                title.as_bytes(),
            )?
            .check()?;
            let class = &self.settings.class;
            c.change_property8(
                PropMode::REPLACE,
                parent,
                AtomEnum::WM_CLASS,
                AtomEnum::STRING,
                format!("{class}\0{class}\0").as_bytes(),
            )?
            .check()?;
            c.change_property32(
                PropMode::REPLACE,
                parent,
                a.WM_PROTOCOLS,
                AtomEnum::ATOM,
                &[a.WM_DELETE_WINDOW],
            )?
            .check()?;
            if self.settings.placed {
                use x11rb::properties::{WmSizeHints, WmSizeHintsSpecification};
                WmSizeHints {
                    position: Some((
                        WmSizeHintsSpecification::UserSpecified,
                        area.x.into(),
                        area.y.into(),
                    )),
                    ..Default::default()
                }
                .set_normal_hints(c, parent)?
                .check()?;
            }
            let state: &[Atom] = match self.settings.mode {
                Mode::Fullscreen => &[a._NET_WM_STATE_FULLSCREEN],
                Mode::Maximized => &[
                    a._NET_WM_STATE_MAXIMIZED_HORZ,
                    a._NET_WM_STATE_MAXIMIZED_VERT,
                ],
                Mode::Windowed(_) => &[],
            };
            c.change_property32(
                PropMode::REPLACE,
                parent,
                a._NET_WM_STATE,
                AtomEnum::ATOM,
                state,
            )?
            .check()?;
            if let Some(d) = &self.devices {
                d.window(c, parent, true)?;
                d.window(c, child, false)?;
            }
            c.map_window(child)?.check()?;
            Ok(())
        })();
        if let Err(e) = init {
            c.destroy_window(parent)?.check()?;
            return Err(e);
        }
        let descriptor =
            DxgiXcbWindow::external(c.get_raw_xcb_connection(), child, w.into(), h.into())
                .expect("live connection and child");
        // A WM need not send a configure when it accepts the initial size.
        if let Some((m, _)) = size_msg(hwnd, guest, (w.into(), h.into()), false) {
            if let Some(m) = passed_on(m, true, self.settings.told) {
                self.messages.push(m);
            }
        }
        self.parents.insert(parent, hwnd);
        self.wins.insert(
            hwnd,
            Win {
                parent,
                child,
                client: (w.into(), h.into()),
                source: None,
                fit: (0, 0, w.into(), h.into()),
                output: Arc::new(Output {
                    conn: c.clone(),
                    parent,
                    descriptor,
                    attached: true.into(),
                }),
                layout_since: 0,
                active: false,
                maximized: false,
            },
        );
        Ok(())
    }
    fn destroy(&mut self, hwnd: usize) -> Result<()> {
        if let Some(w) = self.wins.get(&hwnd) {
            // A lost connection can fail the ungrab; still detach any presenter pins.
            report(self.focus(w.parent, false));
        }
        if self.pointer.over == Some(hwnd) {
            self.pointer.over = None;
        }
        if let Some(w) = self.wins.remove(&hwnd) {
            self.parents.remove(&w.parent);
            self.messages.forget(hwnd);
            w.output.attached.store(false, Ordering::Release);
            // Making the grab/confine window unviewable implicitly releases its grab.
            // An unconditional UngrabPointer could release a *different* title window's grab.
            self.conn.unmap_window(w.parent)?.check()?;
            // Diagnostic only. There might be no subsequent frame to retire this chain.
            if Arc::strong_count(&w.output) > 1 {
                eprintln!("nativ64-gpu: x11: retaining detached output {hwnd:#x} until its last pin is released");
            }
        }
        Ok(())
    }
    fn focus(&mut self, id: Window, now: bool) -> Result<()> {
        let Some(&hwnd) = self.parents.get(&id) else {
            return Ok(());
        };
        let w = self.wins.get_mut(&hwnd).unwrap();
        if let Some(m) = activate_msg(hwnd, w.active, now) {
            w.active = now;
            self.messages.push(m);
            self.input.focused = now;
            self.keyboard.clear();
            if now {
                self.focused = Some(hwnd);
                if let Some(d) = &mut self.devices {
                    d.baseline(&self.conn)?;
                }
                self.keyboard.snapshot = true;
                key_event(KeyEvent::Focus(true));
                self.follow()?;
            } else {
                self.focused = None;
                self.input.swallowed.clear();
                self.input.keyboard_left();
                if !self.input.captured {
                    self.input.publish_keys();
                }
                if gameinput::mnk::enabled() {
                    ui::cancel();
                }
                key_event(KeyEvent::Focus(false));
                self.release("focus lost")?;
            }
        }
        Ok(())
    }
    fn event(&mut self, e: Event, seq: u64) -> Result<()> {
        // KeymapNotify has no window. Only the snapshot immediately following a
        // genuine FocusIn describes focus entry, not one following EnterNotify.
        let snapshot = std::mem::take(&mut self.keyboard.snapshot);
        match e {
            Event::KeymapNotify(e) if snapshot => self.keyboard.held(e.keys, &mut self.input),
            Event::KeyPress(e) | Event::KeyRelease(e) if self.target(e.event) => {
                let down = e.response_type & 0x7f == KEY_PRESS_EVENT;
                if let Some(code) = self.keyboard.edge(e.detail, down) {
                    key_event(KeyEvent::Key { code, down });
                    let w = self.input.key(code, down);
                    self.act(w, e.time)?;
                }
            }
            Event::XkbNamesNotify(_) | Event::XkbNewKeyboardNotify(_) => {
                self.keyboard.refresh(&self.conn)?
            }
            Event::XinputRawMotion(e) => self.raw_event(e, true, seq),
            Event::XinputRawButtonPress(e) => self.raw_event(e, false, seq),
            Event::XinputButtonPress(e) => self.xi_window(e, Some(true), seq)?,
            Event::XinputButtonRelease(e) => self.xi_window(e, Some(false), seq)?,
            Event::XinputMotion(e) => self.xi_window(e, None, seq)?,
            Event::XinputDeviceChanged(e) => {
                if let Some(d) = &mut self.devices {
                    d.changed(e.deviceid, &e.classes);
                }
            }
            Event::XinputHierarchy(e) => {
                use x11rb::protocol::xinput::HierarchyMask as H;
                if e.flags
                    & (H::DEVICE_DISABLED
                        | H::MASTER_REMOVED
                        | H::SLAVE_REMOVED
                        | H::SLAVE_DETACHED)
                    != Default::default()
                {
                    // A removed device need not send a final release/leave.
                    // Require a new window-local pointer sample before recapture.
                    self.pointer.over = None;
                    self.input.swallowed.clear();
                    if gameinput::mnk::enabled() {
                        ui::cancel();
                    }
                    self.release("pointer hierarchy changed")?;
                }
                if let Some(d) = &mut self.devices {
                    d.refresh(&self.conn)?;
                }
                self.follow()?;
            }
            Event::ButtonPress(e) => self.core_button(e, true, seq)?,
            Event::ButtonRelease(e) => self.core_button(e, false, seq)?,
            Event::MotionNotify(e) => self.core_motion(e),
            Event::XinputEnter(e) => self.xi_crossing(e, true)?,
            Event::XinputLeave(e) => self.xi_crossing(e, false)?,
            Event::EnterNotify(e) => self.crossing(e, true)?,
            Event::LeaveNotify(e) => self.crossing(e, false)?,
            Event::ConfigureNotify(e) => {
                if let Some(&hwnd) = self.parents.get(&e.window) {
                    let w = self.wins.get_mut(&hwnd).unwrap();
                    if let Some((msg, size)) = size_msg(
                        hwnd,
                        w.client,
                        (e.width.into(), e.height.into()),
                        w.maximized,
                    ) {
                        if w.active && w.source.is_some() {
                            ui::cancel();
                            self.pointer.reset();
                        }
                        w.client = size;
                        w.layout(&self.conn)?;
                        if let Some(msg) = passed_on(msg, true, self.settings.told) {
                            self.messages.push(msg);
                        }
                    }
                }
            }
            Event::PropertyNotify(e) if e.atom == self.atoms._NET_WM_STATE => {
                if let Some(&h) = self.parents.get(&e.window) {
                    let reply = self
                        .conn
                        .get_property(false, e.window, e.atom, AtomEnum::ATOM, 0, 64)?
                        .reply()?;
                    let states: Vec<_> = reply.value32().into_iter().flatten().collect();
                    self.wins.get_mut(&h).unwrap().maximized = states
                        .contains(&self.atoms._NET_WM_STATE_MAXIMIZED_HORZ)
                        && states.contains(&self.atoms._NET_WM_STATE_MAXIMIZED_VERT);
                }
            }
            Event::FocusIn(e) | Event::FocusOut(e)
                if e.response_type & 0x80 == 0
                    && !matches!(
                        e.detail,
                        NotifyDetail::INFERIOR
                            | NotifyDetail::POINTER
                            | NotifyDetail::POINTER_ROOT
                            | NotifyDetail::NONE
                    )
                    && !matches!(e.mode, NotifyMode::GRAB | NotifyMode::UNGRAB) =>
            {
                self.focus(e.event, matches!(e.response_type & 0x7f, FOCUS_IN_EVENT))?
            }
            Event::UnmapNotify(e) => {
                self.focus(e.window, false)?;
                if self.parents.get(&e.window).copied() == self.pointer.over {
                    self.pointer.over = None;
                }
            }
            Event::ClientMessage(e)
                if e.format == 32
                    && e.type_ == self.atoms.WM_PROTOCOLS
                    && e.data.as_data32()[0] == self.atoms.WM_DELETE_WINDOW =>
            {
                if let Some(&h) = self.parents.get(&e.window) {
                    self.messages.push(Msg::new(h, WM_CLOSE, 0, 0));
                    // Not in this crate's tests: a close there would end the test run.
                    #[cfg(not(test))]
                    nativ64::windowing::end_after_close();
                }
            }
            _ => {}
        }
        Ok(())
    }
}

// Only adjacent replaceable events for the same window. No looking past a focus,
// close, key or button event for a newer motion/configure.
fn replaces(a: &Event, b: &Event) -> bool {
    match (a, b) {
        (Event::ConfigureNotify(a), Event::ConfigureNotify(b)) => a.window == b.window,
        (Event::MotionNotify(a), Event::MotionNotify(b)) => a.event == b.event,
        _ => false,
    }
}

impl Server {
    // A server without detectable repeat emits one adjacent release/press
    // pair with the same timestamp. Keep the release across reader bursts.
    fn ordered(&mut self, e: Event, seq: u64) -> Result<()> {
        if let Some((up, serial)) = self.keyboard.release.take() {
            if matches!(&e,Event::KeyPress(down) if (down.event,down.detail,down.time)==(up.event,up.detail,up.time))
            {
                return Ok(());
            }
            self.event(Event::KeyRelease(up), serial)?;
        }
        if !self.keyboard.detectable {
            if let Event::KeyRelease(up) = e {
                self.keyboard.release = Some((up, seq));
                return Ok(());
            }
        }
        self.event(e, seq)
    }
    fn run(&mut self, mut wake: UnixStream, jobs: mpsc::Receiver<Job>) -> Result<()> {
        let fd = |fd| libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        let mut fds = [fd(wake.as_raw_fd()), fd(self.conn.as_raw_fd())];
        loop {
            // Limit each burst so close/stop and calls from the host cannot starve.
            let mut last = None;
            let mut full = false;
            for i in 0..128 {
                let Some(e) = self.conn.poll_for_event_with_sequence()? else {
                    break;
                };
                if let Some(prev) = last.replace(e) {
                    if !replaces(&prev.0, &last.as_ref().unwrap().0) {
                        self.ordered(prev.0, prev.1)?;
                    }
                }
                full = i == 127;
            }
            if let Some(e) = last {
                self.ordered(e.0, e.1)?;
            }
            if !full && self.keyboard.release.is_some() {
                // The pair is generated in one server action. A reply is a
                // barrier: if the queue is still empty this is a real key-up.
                self.conn.sync()?;
                if let Some((e, seq)) = self.conn.poll_for_event_with_sequence()? {
                    self.ordered(e, seq)?;
                    full = true;
                } else if let Some((up, seq)) = self.keyboard.release.take() {
                    self.event(Event::KeyRelease(up), seq)?;
                }
            }
            // WSI may also read replies into libxcb's internal queue. Periodically
            // consult that queue even if it already drained the kernel socket.
            let n = unsafe { libc::poll(fds.as_mut_ptr(), 2, if full { 0 } else { 100 }) };
            if n < 0 {
                let e = std::io::Error::last_os_error();
                if e.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(e.into());
            }
            if fds[0].revents != 0 {
                if wake.read(&mut [0; 64])? == 0 {
                    return Ok(());
                }
                while let Ok(job) = jobs.try_recv() {
                    job(self);
                }
            }
        }
    }
}

pub struct X11Backend {
    title: Arc<AtomicU8>,
    jobs: mpsc::Sender<Job>,
    wake: UnixStream,
    worker: Option<JoinHandle<()>>,
    messages: Messages,
}
impl X11Backend {
    pub fn new() -> Result<Self> {
        Self::with_sink(|m| {
            nativ64::windowing::post_message(m.hwnd, m.message, m.wparam, m.lparam);
        })
    }
    fn with_sink(post: impl Fn(Msg) + Send + Sync + 'static) -> Result<Self> {
        load_libxcb().map_err(|e| format!("X11: cannot load libxcb: {e}"))?;
        let (conn, screen) = XCBConnection::connect(None)
            .map_err(|e| format!("X11: cannot connect to DISPLAY: {e}"))?;
        let atoms = Atoms::new(&conn)?.reply()?;
        let settings = Settings::read(&conn, screen);
        let keyboard = keyboard::Keyboard::new(&conn)?;
        let root = conn.setup().roots[screen].root;
        let mut input = Input::new(std::env::var("NATIV64_KBM").as_deref() != Ok("0"))
            .with_pc(gameinput::bindings::pc());
        let devices = if input.kbm {
            devices::Devices::new(&conn, root)
                .map_err(|e| eprintln!("nativ64-gpu: X11: raw camera unavailable: {e}"))
                .ok()
        } else {
            None
        };
        input.mouse_look = devices.is_some();
        let mut pointer = pointer::Pointer::default();
        if settings.hide_cursor || devices.is_some() {
            pointer.cursor = pointer::hidden_cursor(&conn, root)?;
        }
        let (wake, reader) = UnixStream::pair()?;
        let (jobs, rx) = mpsc::channel();
        let messages = Arc::new(Outbox {
            size: Mutex::default(),
            post: Box::new(post),
        });
        let output = Arc::clone(&messages);
        let title = Arc::new(AtomicU8::new(2));
        let observed = Arc::clone(&title);
        let worker = thread::Builder::new()
            .name("nativ64-xcb".into())
            .spawn(move || {
                let mut server = Server {
                    conn: Arc::new(conn),
                    input,
                    devices,
                    pointer,
                    keyboard,
                    focused: None,
                    title: observed,
                    screen,
                    atoms,
                    settings,
                    wins: HashMap::new(),
                    parents: HashMap::new(),
                    messages: output,
                };
                if let Err(e) = server.run(reader, rx) {
                    eprintln!("nativ64-gpu: x11: event reader stopped: {e}");
                }
                // Backend replacement and reader errors also detach pinned windows.
                while let Some(hwnd) = server.wins.keys().next().copied() {
                    report(server.destroy(hwnd));
                }
            })?;
        Ok(Self {
            title,
            jobs,
            wake,
            worker: Some(worker),
            messages,
        })
    }
    fn call<T: Send + 'static>(
        &self,
        f: impl FnOnce(&mut Server) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let (tx, rx) = mpsc::sync_channel(1);
        self.jobs
            .send(Box::new(move |s| {
                let _ = tx.send(f(s));
            }))
            .map_err(|_| "X11 reader stopped")?;
        (&self.wake).write_all(&[1])?;
        rx.recv()?
    }
}
fn report(r: Result<()>) {
    if let Err(e) = r {
        eprintln!("nativ64-gpu: x11: {e}");
    }
}
impl WindowBackend for X11Backend {
    fn owns_outputs(&self) -> bool {
        true
    }
    fn pin_output(&self, hwnd: usize) -> Option<Arc<dyn ContentOutput>> {
        self.call(move |s| {
            Ok(s.wins
                .get(&hwnd)
                .map(|w| w.output.clone() as Arc<dyn ContentOutput>))
        })
        .unwrap_or_else(|e| {
            eprintln!("nativ64-gpu: x11: output lookup: {e}");
            None
        })
    }
    fn on_create(&mut self, hwnd: usize, w: i32, h: i32, title: &str) {
        let title = shown_title(std::env::var("NATIV64_WINDOW_TITLE").ok().as_deref(), title);
        report(self.call(move |s| s.create(hwnd, (w, h), title)));
    }
    fn on_show(&mut self, hwnd: usize, visible: bool) {
        report(self.call(move |s| {
            if let Some(w) = s.wins.get(&hwnd) {
                if visible {
                    s.conn.map_window(w.parent)?
                } else {
                    s.conn.unmap_window(w.parent)?
                }
                .check()?;
            }
            Ok(())
        }));
    }
    fn on_destroy(&mut self, hwnd: usize) {
        report(self.call(move |s| s.destroy(hwnd)));
    }
    fn client_size(&self, hwnd: usize) -> Option<(i32, i32)> {
        self.call(move |s| Ok(s.wins.get(&hwnd).map(|w| w.client)))
            .ok()
            .flatten()
    }
    fn set_content_size(&mut self, hwnd: usize, w: u32, h: u32) {
        if w != 0 && h != 0 {
            report(self.call(move |s| {
                if let Some(win) = s.wins.get_mut(&hwnd) {
                    if win.source != Some((w, h)) {
                        if win.active && win.source.is_some() {
                            ui::cancel();
                            s.pointer.reset();
                        }
                        let old = win.fit;
                        win.source = Some((w, h));
                        win.layout(&s.conn)?;
                        if old == win.fit {
                            // Same child rectangle, new source coordinate space.
                            // Fence pre-change events even without a ConfigureWindow.
                            let barrier = s.conn.no_operation()?;
                            win.layout_since = barrier.sequence_number();
                            barrier.check()?;
                        }
                    }
                }
                Ok(())
            }));
        }
    }
    fn poll_events(&mut self) -> Vec<Msg> {
        // Avoid a reader round trip on every PeekMessage. Focus and crossing
        // changes reevaluate on the reader; title transitions alone need a wake.
        if gameinput::mnk::enabled()
            && self.title.load(Ordering::Acquire) != u8::from(gameinput::mnk::in_menu())
        {
            report(self.call(|s| s.follow()));
        }
        self.messages.flush();
        Vec::new()
    }
}
impl Drop for X11Backend {
    fn drop(&mut self) {
        let _ = self.wake.shutdown(Shutdown::Write);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests;

/// The content window as a window handle names it: a borrowed libxcb connection and drawable,
/// laid out as dxgi-wayland's `DxgiXcbWindow` (tag "DXCB", its size, then the fields) so that a
/// renderer reading that layout finds them. Keep it, the connection and the window alive while
/// anything holds the handle.
#[repr(C)]
struct DxgiXcbWindow {
    magic: u32,
    size: u32,
    connection: *mut std::ffi::c_void,
    window: u32,
    /// Updated when the drawable changes.
    width: std::sync::atomic::AtomicU32,
    height: std::sync::atomic::AtomicU32,
}

impl DxgiXcbWindow {
    fn external(connection: *mut std::ffi::c_void, window: u32, width: u32, height: u32) -> Option<Box<Self>> {
        if connection.is_null() || window == 0 {
            return None;
        }
        Some(Box::new(Self {
            magic: u32::from_le_bytes(*b"DXCB"),
            size: std::mem::size_of::<Self>() as u32,
            connection,
            window,
            width: std::sync::atomic::AtomicU32::new(width),
            height: std::sync::atomic::AtomicU32::new(height),
        }))
    }
}
