use super::*;
use crate::wsi::{
    input::*,
    layout::{child_position, fitted},
};
use nativ64::gameinput::{self, menumouse as ui};
use x11rb::protocol::xinput::{self as xi, ConnectionExt as _};

pub(super) fn hidden_cursor(c: &XCBConnection, root: Window) -> Result<Cursor> {
    let pix = c.generate_id()?;
    let gc = c.generate_id()?;
    let cursor = c.generate_id()?;
    c.create_pixmap(1, pix, root, 1, 1)?.check()?;
    c.create_gc(gc, pix, &CreateGCAux::new().foreground(0))?
        .check()?;
    c.poly_fill_rectangle(
        pix,
        gc,
        &[Rectangle {
            x: 0,
            y: 0,
            width: 1,
            height: 1,
        }],
    )?
    .check()?;
    c.create_cursor(cursor, pix, pix, 0, 0, 0, 0, 0, 0, 0, 0)?
        .check()?;
    c.free_gc(gc)?.check()?;
    c.free_pixmap(pix)?.check()?;
    Ok(cursor)
}
#[derive(Default)]
pub(super) struct Pointer {
    pub over: Option<usize>,
    pub cursor: Cursor,
    // Full libxcb event/request serial, not the wrapping wire sequence or wall clock.
    pub(super) since: u64,
    denied: bool,
    session: Option<ui::Session>,
    wheel: ScrollFrame,
    last: Option<ui::Position>,
    fraction: f64,
}
impl Pointer {
    pub fn reset(&mut self) {
        self.wheel = Default::default();
        self.fraction = 0.;
        self.session = None;
        self.last = None;
    }
}
impl Server {
    pub(super) fn release(&mut self, why: &'static str) -> Result<()> {
        self.pointer.reset();
        self.pointer.denied = false;
        if self.input.captured {
            self.input.set_captured(false);
            gameinput::set_mouse_captured(false, why);
            self.input.publish_keys();
            // May have already ungrabbed implicitly on unmap. UngrabPointer affects only this client's grab.
            let cookie = self.conn.ungrab_pointer(x11rb::CURRENT_TIME)?;
            self.pointer.since = cookie.sequence_number();
            cookie.check()?;
            if let Some(d) = &mut self.devices {
                d.raw(&self.conn, self.conn.setup().roots[self.screen].root, false)?;
                d.baseline(&self.conn)?;
            }
        }
        Ok(())
    }
    fn capture(&mut self, time: Timestamp) -> Result<()> {
        let Some(h) = self.focused.filter(|h| Some(*h) == self.pointer.over) else {
            return Ok(());
        };
        let Some(d) = &mut self.devices else {
            return Ok(());
        };
        if !self.input.kbm || self.input.captured || self.pointer.denied {
            return Ok(());
        }
        let w = &self.wins[&h];
        let c = &self.conn;
        // A focus change may already be queued behind the triggering click.
        let focus = c.get_input_focus()?.reply()?.focus;
        if focus != w.parent && focus != w.child {
            return Ok(());
        }
        d.baseline(c)?;
        let grab = c.grab_pointer(
            false,
            w.parent,
            EventMask::BUTTON_PRESS | EventMask::BUTTON_RELEASE,
            GrabMode::ASYNC,
            GrabMode::ASYNC,
            w.parent,
            self.pointer.cursor,
            time,
        )?;
        let seq = grab.sequence_number();
        let status = grab.reply()?.status;
        if status != GrabStatus::SUCCESS {
            self.pointer.denied = true;
            return Ok(());
        }
        if let Err(e) = d.raw(c, c.setup().roots[self.screen].root, true) {
            c.ungrab_pointer(x11rb::CURRENT_TIME)?.check()?;
            return Err(e);
        }
        self.pointer.reset();
        self.pointer.since = seq;
        self.input.set_captured(true);
        gameinput::set_mouse_captured(true, "X11 pointer grabbed; F11 releases");
        Ok(())
    }
    pub(super) fn follow(&mut self) -> Result<()> {
        if gameinput::mnk::enabled() {
            let menu = gameinput::mnk::in_menu();
            self.title.store(u8::from(menu), Ordering::Release);
            if menu {
                self.pointer.denied = false;
                if self.input.captured {
                    self.release("title menu")?;
                }
            } else if self.input.resume {
                self.capture(x11rb::CURRENT_TIME)?;
            }
        }
        Ok(())
    }
    pub(super) fn act(&mut self, w: Want, time: Timestamp) -> Result<()> {
        match w {
            Want::Publish => self.input.publish_keys(),
            Want::Capture => {
                self.pointer.denied = false;
                self.capture(time)?
            }
            Want::Release(why) => self.release(why)?,
            Want::Nothing => {}
        }
        Ok(())
    }
    fn session(&mut self) -> Option<ui::Session> {
        let current = if self.input.ui_route(false, gameinput::mnk::enabled()) {
            ui::session()
        } else {
            None
        };
        if self.pointer.session != current {
            self.pointer.reset();
            self.pointer.session = current;
        }
        current
    }
    fn wheel(&mut self, steps: f64, pos: Option<ui::Position>, discrete: bool) {
        if steps == 0. {
            return;
        }
        if let Some(key) = self.session() {
            if self.pointer.last.is_some() && self.pointer.last != pos {
                ui::motion(key, pos);
            }
            self.pointer.last = pos;
            let f = &mut self.pointer.wheel;
            if let Some(f) = f.start_axis(key, pos) {
                if discrete {
                    f.discrete = Some(-steps as i32)
                } else {
                    f.value = -10. * steps
                }
                f.deliver(key);
            }
        }
    }
    fn button(
        &mut self,
        detail: u32,
        down: bool,
        pos: Option<ui::Position>,
        time: Timestamp,
    ) -> Result<()> {
        let code = match detail {
            1 => BTN_LEFT,
            2 => BTN_MIDDLE,
            3 => BTN_RIGHT,
            8 => BTN_SIDE,
            9 => BTN_EXTRA,
            _ => return Ok(()),
        };
        if let Some(key) = self.session() {
            self.pointer.last = pos;
            ui::motion(key, pos);
            self.input.swallow(code, down);
            ui::button(key, code, down);
        } else if gameinput::mnk::enabled() && gameinput::mnk::in_menu() {
            self.input.swallow(code, down);
        } else {
            let want = self.input.button(code, down);
            if want == Want::Capture {
                if let Some(d) = &self.devices {
                    // An XI button press implicitly grabs the master, even for this
                    // same client. End that XI grab before requesting the core grab.
                    self.conn.xinput_xi_ungrab_device(time, d.master)?.check()?;
                }
            }
            self.act(want, time)?;
        }
        Ok(())
    }
    fn position(&self, id: Window, local: [f64; 2]) -> Option<ui::Position> {
        let w = self.wins.get(&self.focused?)?;
        let src = w.source?;
        if id == w.parent {
            fitted(local, w.fit, src)
        } else if id == w.child {
            child_position(local, w.fit, src)
        } else {
            None
        }
    }
    fn motion(&mut self, p: Option<ui::Position>) {
        if let Some(key) = self.session() {
            self.pointer.last = p;
            ui::motion(key, p);
            self.pointer.wheel.observe_pointer(key, p);
        }
    }
    pub(super) fn target(&self, id: Window) -> bool {
        self.focused
            .and_then(|h| self.wins.get(&h))
            .is_some_and(|w| id == w.parent || id == w.child)
    }
    pub(super) fn xi_window(
        &mut self,
        e: xi::ButtonPressEvent,
        button: Option<bool>,
        seq: u64,
    ) -> Result<()> {
        if self.input.captured || seq < self.pointer.since || !self.target(e.event) {
            return Ok(());
        }
        let win = &self.wins[&self.focused.unwrap()];
        let local = [f64::from(e.event_x) / 65536., f64::from(e.event_y) / 65536.];
        let pos = if seq >= win.layout_since {
            self.position(e.event, local)
        } else {
            None
        };
        let Some(d) = &mut self.devices else {
            return Ok(());
        };
        if d.master != e.deviceid {
            return Ok(());
        }
        let h = self.focused.unwrap();
        let bounds = if e.event == win.child {
            (win.fit.2 as i32, win.fit.3 as i32)
        } else {
            win.client
        };
        let arrived = self.pointer.over != Some(h)
            && seq >= win.layout_since
            && (0.0..f64::from(bounds.0)).contains(&local[0])
            && (0.0..f64::from(bounds.1)).contains(&local[1]);
        if arrived {
            self.pointer.over = Some(h);
        }
        let axes = d.axes.entry(e.sourceid).or_default();
        if let Some(down) = button {
            if (4..=7).contains(&e.detail) {
                if down {
                    let n = axes.discrete(e.detail, emulated(e.flags));
                    self.wheel(n.into(), pos, true);
                }
            } else {
                self.button(e.detail, down, pos, e.time)?;
            }
        } else {
            let (_, steps) = axes.motion(&e.valuator_mask, &e.axisvalues, false, seq);
            // An axis-only packet need not claim hover from the pad.
            if steps != 0. {
                if !emulated(e.flags) {
                    self.wheel(steps, pos, false);
                }
            } else {
                self.motion(pos);
            }
        }
        if arrived && button.is_none() {
            self.follow()?;
        }
        Ok(())
    }
    pub(super) fn capture_sample(
        &mut self,
        e: xi::RawMotionEvent,
        motion: bool,
        seq: u64,
    ) -> Option<([f64; 2], i32)> {
        // 2.1+ can deliver raw even during *another* client's grab. Never infer ownership from receipt.
        if !self.input.captured || !self.input.focused || seq < self.pointer.since {
            return None;
        }
        let axes = self.devices.as_mut()?.raw_axes(e.deviceid, e.sourceid)?;
        let (xy, steps) = if motion {
            let (xy, n) = axes.motion(&e.valuator_mask, &e.axisvalues_raw, true, seq);
            (xy, if emulated(e.flags) { 0. } else { n })
        } else {
            (
                [0.; 2],
                f64::from(axes.discrete(e.detail, emulated(e.flags))),
            )
        };
        self.pointer.fraction += steps;
        let n = self.pointer.fraction.trunc().clamp(-8., 8.) as i32;
        self.pointer.fraction %= 1.;
        Some((xy, if self.input.wheel(n) { n } else { 0 }))
    }
    pub(super) fn raw_event(&mut self, e: xi::RawMotionEvent, motion: bool, seq: u64) {
        if let Some((xy, n)) = self.capture_sample(e, motion, seq) {
            if xy != [0.; 2] {
                gameinput::add_mouse_motion(xy[0], xy[1]);
            }
            if n != 0 {
                gameinput::add_wheel(n);
            }
        }
    }
    pub(super) fn core_button(&mut self, e: ButtonPressEvent, down: bool, seq: u64) -> Result<()> {
        if seq < self.pointer.since || !self.target(e.event) {
            return Ok(());
        }
        // While grabbed core owns ordinary buttons; raw owns both wheel forms
        // (core ticks have neither an emulation flag nor a source ID). When
        // unlocked XI owns everything, with core-only UI on servers without XI2.
        let detail = u32::from(e.detail);
        if self.input.captured {
            if !(4..=7).contains(&detail) {
                self.button(detail, down, None, e.time)?;
            }
        } else if self.devices.is_none() {
            let pos = if seq >= self.wins[&self.focused.unwrap()].layout_since {
                self.position(e.event, [e.event_x.into(), e.event_y.into()])
            } else {
                None
            };
            if down && (4..=7).contains(&detail) {
                let n = devices::Axes::default().discrete(detail, false);
                self.wheel(n.into(), pos, true);
            } else {
                self.button(detail, down, pos, e.time)?;
            }
        }
        Ok(())
    }
    pub(super) fn crossing(&mut self, e: EnterNotifyEvent, enter: bool) -> Result<()> {
        if !matches!(e.mode, NotifyMode::NORMAL | NotifyMode::UNGRAB)
            || e.detail == NotifyDetail::INFERIOR
        {
            return Ok(());
        }
        self.cross(e.event, [e.event_x.into(), e.event_y.into()], enter)
    }
    pub(super) fn xi_crossing(&mut self, e: xi::EnterEvent, enter: bool) -> Result<()> {
        if !self
            .devices
            .as_ref()
            .is_some_and(|d| d.master == e.deviceid)
            || !matches!(
                e.mode,
                xi::NotifyMode::NORMAL | xi::NotifyMode::UNGRAB | xi::NotifyMode::PASSIVE_UNGRAB
            )
            || e.detail == xi::NotifyDetail::INFERIOR
        {
            return Ok(());
        }
        self.cross(
            e.event,
            [f64::from(e.event_x) / 65536., f64::from(e.event_y) / 65536.],
            enter,
        )
    }
    fn cross(&mut self, id: Window, local: [f64; 2], enter: bool) -> Result<()> {
        let Some(&h) = self.parents.get(&id) else {
            return Ok(());
        };
        if enter {
            self.pointer.over = Some(h);
            if let Some(d) = &mut self.devices {
                d.baseline(&self.conn)?;
            }
            if self.focused == Some(h) {
                let p = self.position(id, local);
                self.motion(p);
                self.follow()?;
            }
        } else if self.pointer.over == Some(h) {
            self.pointer.over = None;
            if self.pointer.session.is_some() {
                ui::cancel();
            }
            self.pointer.reset();
            self.pointer.denied = false;
        }
        Ok(())
    }
    pub(super) fn core_motion(&mut self, e: MotionNotifyEvent) {
        if self.devices.is_none() && self.target(e.event) {
            let pos = self.position(e.event, [e.event_x.into(), e.event_y.into()]);
            self.motion(pos);
        }
    }
}
fn emulated(f: xi::PointerEventFlags) -> bool {
    f & xi::PointerEventFlags::POINTER_EMULATED != Default::default()
}
