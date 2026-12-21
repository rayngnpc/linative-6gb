//! Value-only mailbox between the title, Wayland and pad readers. A focus result
//! is valid for exactly one position revision in one mode generation.
use super::{
    A, B, DOWN, LEFT_SHOULDER, RIGHT_SHOULDER, UP, X,
    bindings::{BTN_EXTRA, BTN_LEFT, BTN_MIDDLE, BTN_RIGHT, BTN_SIDE},
};
use std::{collections::VecDeque, time::Instant};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Unknown,
    Menu,
    Map,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Position {
    pub client: [f64; 2],
    pub norm: [f64; 2],
    pub output: [u32; 2],
}
/// Fit the title's root into the output. Compare in normalized f64 space
/// before converting to the title's f32 coordinates: both far edges are bars.
pub fn stage([nx, ny]: [f64; 2], [ow, oh]: [u32; 2], [x, y, w, h]: [f32; 4]) -> Option<[f32; 2]> {
    if ow == 0 || oh == 0 || !(w > 0. && h > 0.) {
        return None;
    }
    let (a, b) = if w <= 1.5 && h <= 1.5 {
        (16., 9.)
    } else {
        (f64::from(w), f64::from(h))
    };
    let (ow, oh) = (f64::from(ow), f64::from(oh));
    let width = ow.min(oh * a / b);
    let height = oh.min(ow * b / a);
    let axis = |p, total, span| {
        let lo = (total - span) * 0.5 / total;
        let hi = (total + span) * 0.5 / total;
        (lo..hi)
            .contains(&p)
            .then(|| ((p - lo) * total / span) as f32)
    };
    Some([x + axis(nx, ow, width)? * w, y + axis(ny, oh, height)? * h])
}
#[derive(Clone, Copy, Debug)]
pub struct Work {
    epoch: u64,
    revision: u64,
    pub position: Position,
    press_serial: u64,
    bound_target: Option<u64>,
    pub drag: Option<[Position; 2]>,
    click: u32,
}
/// A queue head is reserved, not removed. Only a successful application may
/// commit it. The pivot and stage are from the axis event, not the hover tick.
#[derive(Clone, Copy, Debug)]
pub struct WheelWork {
    epoch: u64,
    id: u64,
    pub pivot: Position,
    pub steps: i32,
    stage: Option<[f32; 4]>,
}
#[derive(Clone, Copy, Debug)]
struct Press {
    start: Position,
    dragging: bool,
}
#[derive(Default, Debug)]
pub(super) struct Ui {
    pad_epoch: u64,
    mode: Mode,
    scope: u64,
    at: u64,
    epoch: u64,
    rev: u64,
    position: Option<Position>,
    dirty: bool,
    press: [Option<Press>; 2],
    drag: Option<[Position; 2]>,
    wheel_serial: u64,
    wheel_claim: Option<u64>,
    click: u32,
    press_serial: u64,
    bound_target: Option<u64>,
    hover: Option<(u64, Region)>,
    held: u32,
    approved: u32,
    pulse: [u64; 5],
    stage: Option<[f32; 4]>,
    pending_wheel: VecDeque<WheelWork>,
    wheel: VecDeque<u32>,
    // The queued directions and the currently held pulse all belong to this fit.
    pulse_fit: Option<[f32; 4]>,
    wheel_bit: u32,
    until: u64,
    free: u64,
}
const BITS: [u32; 5] = [A, X, B, LEFT_SHOULDER, RIGHT_SHOULDER];
// Monotonic activity only. This observer never drains a controller reading or
// changes its state, press latches, selection, prompt family or rumble.
use std::sync::atomic::{AtomicU64, Ordering};
static PAD_EPOCH: AtomicU64 = AtomicU64::new(0);
pub(super) fn pad_activity(a: super::PadState, b: super::PadState) -> bool {
    b.buttons & !a.buttons != 0
        || [
            (a.left_x, b.left_x),
            (a.left_y, b.left_y),
            (a.right_x, b.right_x),
            (a.right_y, b.right_y),
            (a.left_trigger, b.left_trigger),
            (a.right_trigger, b.right_trigger),
        ]
        .iter()
        .any(|&(a, b)| b.abs() > 0.12 && (a - b).abs() > 0.001)
}
pub(super) fn observe_pad(a: super::PadState, b: super::PadState) {
    if super::mnk::enabled() && pad_activity(a, b) {
        PAD_EPOCH.fetch_add(1, Ordering::Release);
    }
}
/// Coordinates in the hit wrapper's own stage (not necessarily the primary root).
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub root: [f32; 4],
    pub rect: [f32; 4],
}
impl Region {
    fn contains(self, p: Position) -> bool {
        let [x, y, w, h] = self.rect;
        stage(p.norm, p.output, self.root)
            .is_some_and(|[px, py]| px >= x && px <= x + w && py >= y && py <= y + h)
    }
}
#[derive(Clone, Copy)]
enum Placement {
    Miss,
    Menu(u64, Region), // Opaque title-thread serial, never a guest address.
    Map,
}
impl Ui {
    fn handback(&mut self, epoch: u64) {
        if self.pad_epoch != epoch {
            let (mode, scope, at, pos) = (self.mode, self.scope, self.at, self.position);
            self.invalidate();
            self.pad_epoch = epoch;
            self.scope = scope;
            self.mode = mode;
            self.at = at;
            self.hover = None;
            self.position = pos;
        }
    }
    fn sync_pad(&mut self) {
        self.handback(PAD_EPOCH.load(Ordering::Acquire));
    }
    pub(super) fn invalidate(&mut self) {
        *self = Self {
            pad_epoch: self.pad_epoch,
            epoch: self.epoch.wrapping_add(1),
            ..Self::default()
        };
    }
    pub(super) fn current(&self, t: u64) -> Mode {
        if t.saturating_sub(self.at) <= 250_000 {
            self.mode
        } else {
            Mode::Unknown
        }
    }
    fn confirm(&mut self, mode: Mode, scope: u64, t: u64) {
        if self.scope != scope || self.mode != mode || self.current(t) != mode {
            self.invalidate();
        }
        self.scope = scope;
        self.mode = mode;
        self.at = t;
    }
    fn clear_actions(&mut self) {
        self.bound_target = None;
        self.hover = None;
        self.held = 0;
        self.approved = 0;
        self.click = 0;
        self.press = [None; 2];
        self.drag = None;

        self.pulse.fill(0);
    }
    fn clear_wheel(&mut self) {
        self.wheel_claim = None;
        self.pending_wheel.clear();
        self.clear_wheel_pulses();
    }
    fn clear_wheel_pulses(&mut self) {
        self.pulse_fit = None;
        self.wheel.clear();
        self.until = 0;
        self.free = 0;
    }
    fn observe_fit(&mut self, root: Option<[f32; 4]>) {
        self.stage = root;
        if self.pulse_fit != root {
            self.clear_wheel_pulses();
        }
        if let Some(root) = root {
            self.pending_wheel.retain_mut(|w| {
                // A failed probe can retry. A proven replacement (or a first
                // fit that excludes the original pivot) can never apply.
                *w.stage.get_or_insert(root) == root
                    && stage(w.pivot.norm, w.pivot.output, root).is_some()
            });
            if self.pending_wheel.front().map(|w| w.id) != self.wheel_claim {
                self.wheel_claim = None;
            }
        }
    }
    fn outside(&self, p: Position) -> bool {
        self.stage
            .is_some_and(|root| stage(p.norm, p.output, root).is_none())
    }
    fn move_to(&mut self, pos: Option<Position>) {
        if self.position == pos {
            return;
        }
        let old = self.position;
        let same_hit = self.hover.zip(pos).is_some_and(|((_, region), p)| {
            old.is_some_and(|old| old.output == p.output) && region.contains(p)
        });
        if !same_hit {
            self.hover = None;
            self.bound_target = None;
            self.approved &= !A;
        }
        self.position = pos;
        self.rev = self.rev.wrapping_add(1);
        if old.is_some_and(|p| pos.is_some_and(|q| q.output != p.output)) {
            self.clear_wheel();
            self.stage = None;
        }
        self.held &= A | X | self.approved;
        self.click &= if same_hit { A } else { 0 };
        self.approved &= self.held;
        if !same_hit {
            self.pulse[0] = 0;
        }
        self.pulse[1] = 0;
        self.dirty = pos.is_some();
        let Some(p) = pos else {
            let (mode, scope, at) = (self.mode, self.scope, self.at);
            self.invalidate();
            self.confirm(mode, scope, at);
            return;
        };
        if self.outside(p) {
            self.clear_wheel();
            self.clear_actions();
        }
        if self.mode == Mode::Map {
            for press in self.press.iter_mut().flatten() {
                let d = [
                    p.client[0] - press.start.client[0],
                    p.client[1] - press.start.client[1],
                ];
                if press.dragging || d[0] * d[0] + d[1] * d[1] >= 16. {
                    let from = if press.dragging {
                        old.unwrap_or(p)
                    } else {
                        press.start
                    };
                    press.dragging = true;
                    self.drag.get_or_insert([from, p])[1] = p;
                }
            }
        }
    }
    fn button(&mut self, code: u32, down: bool) {
        let Some(p) = self.position else { return };
        if down && self.outside(p) {
            return;
        }
        let (idx, bit) = match code {
            BTN_LEFT => (0, A),
            BTN_MIDDLE if self.mode == Mode::Map => (1, X),
            BTN_RIGHT => (2, B),
            BTN_SIDE => (3, LEFT_SHOULDER),
            BTN_EXTRA => (4, RIGHT_SHOULDER),
            _ => return,
        };
        if down == (self.held & bit != 0) {
            return;
        }
        if down {
            self.held |= bit
        } else {
            self.held &= !bit;
            self.approved &= !bit;
        }
        if idx >= 2 {
            if down {
                self.click |= bit;
                self.dirty = true;
            }
            return;
        }
        if self.mode == Mode::Map {
            if down {
                self.press[idx] = Some(Press {
                    start: p,
                    dragging: false,
                });
            } else if self.press[idx].take().is_some_and(|press| {
                !press.dragging
                    && (press.start == p || self.stage.is_some() && !self.outside(press.start))
            }) {
                self.click |= bit;
                self.dirty = true;
            }
        } else if down {
            self.press_serial = self.press_serial.wrapping_add(1);
            self.bound_target = self.hover.map(|h| h.0);
            self.click |= bit;
            self.dirty = true;
        }
    }
    fn axis_point(&mut self, p: Position) -> Option<(Position, Option<[f32; 4]>)> {
        if self.outside(p) || self.position.is_some_and(|at| at != p) {
            return None;
        }
        // A scope change can leave a stationary pointer with no mailbox
        // position. Seed its wheel pivot, not a hover revision or a drag.
        self.position.get_or_insert(p);
        Some((p, self.stage))
    }
    #[cfg(test)]
    fn scroll(&mut self, n: i32) {
        if let Some(p) = self.position {
            self.scroll_at(p, n);
        }
    }
    fn scroll_at(&mut self, p: Position, n: i32) {
        if self.outside(p)
            || self
                .position
                .is_none_or(|at| self.outside(at) || at.output != p.output)
        {
            return;
        }
        if n == 0 && (self.stage.is_some() || !self.pending_wheel.is_empty()) {
            return;
        }
        let room = 8
            - self.wheel.len() as i32
            - self
                .pending_wheel
                .iter()
                .map(|w| w.steps.abs())
                .sum::<i32>();
        if room <= 0 {
            return;
        }
        self.wheel_serial = self.wheel_serial.wrapping_add(1);
        self.pending_wheel.push_back(WheelWork {
            epoch: self.epoch,
            id: self.wheel_serial,
            pivot: p,
            steps: n.clamp(-room, room),
            stage: self.stage,
        });
    }
    fn claim_wheel(&mut self) -> Option<WheelWork> {
        if self.wheel_claim.is_some() {
            return None;
        }
        let head = *self.pending_wheel.front()?;
        self.wheel_claim = Some(head.id);
        Some(head)
    }
    fn wheel_live(&self, w: WheelWork, root: [f32; 4]) -> bool {
        self.epoch == w.epoch
            && self.wheel_claim == Some(w.id)
            && self
                .pending_wheel
                .front()
                .is_some_and(|head| head.stage.is_none_or(|s| s == root))
            && stage(w.pivot.norm, w.pivot.output, root).is_some()
            && self.position.is_some_and(|p| {
                p.output == w.pivot.output && stage(p.norm, p.output, root).is_some()
            })
    }
    fn finish_wheel(&mut self, w: WheelWork, root: Option<[f32; 4]>, applied: bool) -> bool {
        if self.epoch != w.epoch || self.wheel_claim != Some(w.id) {
            return false;
        }
        self.observe_fit(root);
        if self.wheel_claim != Some(w.id) {
            return false;
        }
        let live = root.is_some_and(|r| self.wheel_live(w, r));
        self.wheel_claim = None;
        // Menu publication still lies ahead, so check the live fit under the
        // mailbox lock. A successful map callback has *already* zoomed: a
        // later position sample must never cause us to replay that effect.
        if !applied || (self.mode == Mode::Menu && !live) {
            return false;
        }
        self.pending_wheel.pop_front();
        if self.mode == Mode::Menu && w.steps != 0 {
            self.pulse_fit = root;
            self.wheel.extend(std::iter::repeat_n(
                if w.steps > 0 { UP } else { DOWN },
                w.steps.unsigned_abs() as usize,
            ));
        }
        true
    }
    fn take_for(&mut self, mode: Mode, scope: u64, t: u64) -> Option<Work> {
        (mode != Mode::Unknown && self.scope == scope && self.current(t) == mode)
            .then(|| self.take())
            .flatten()
    }
    fn take(&mut self) -> Option<Work> {
        if !std::mem::take(&mut self.dirty) {
            return None;
        }
        Some(Work {
            epoch: self.epoch,
            revision: self.rev,
            position: self.position?,
            press_serial: self.press_serial,
            bound_target: self.bound_target,
            drag: self.drag.take(),
            click: std::mem::take(&mut self.click),
        })
    }
    fn placed(&mut self, w: Work, root: Option<[f32; 4]>, placement: Placement, t: u64) {
        if self.epoch != w.epoch {
            return;
        }
        if self.rev != w.revision {
            // Placement ran at an old pixel. Retry a completed tap just as
            // we retry a held press, but only within the still-bound region.
            if self.mode == Mode::Menu
                && w.press_serial == self.press_serial
                && w.bound_target.is_some()
                && w.bound_target == self.bound_target
                && w.click & A != 0
            {
                self.click |= A;
                self.dirty = true;
            }
            return;
        }
        self.observe_fit(root);
        if root
            .and_then(|r| stage(w.position.norm, w.position.output, r))
            .is_none()
        {
            self.clear_actions();
            return;
        }
        let navigation = B | LEFT_SHOULDER | RIGHT_SHOULDER;
        self.approved = self.held & navigation;
        let accept = match placement {
            Placement::Menu(token, region)
                if self.mode == Mode::Menu && region.contains(w.position) =>
            {
                self.hover = Some((token, region));
                w.press_serial == self.press_serial
                    && w.bound_target == Some(token)
                    && self.bound_target == Some(token)
            }
            Placement::Map if self.mode == Mode::Map => true,
            _ => {
                self.hover = None;
                false
            }
        };
        if self.mode == Mode::Menu && w.press_serial == self.press_serial {
            if accept {
                self.approved |= self.held & A;
            } else {
                self.bound_target = None;
                self.pulse[0] = 0;
            }
        }
        for (i, bit) in BITS.iter().enumerate() {
            if w.click & bit != 0 && (accept || bit & navigation != 0) {
                self.pulse[i] = t + super::WHEEL_PRESS;
            }
        }
    }
    #[cfg(test)]
    fn pad(&mut self, t: u64) -> u32 {
        self.pad_checked(t, |_, _| true)
    }
    pub(super) fn sample_pad(&mut self, t: u64) -> u32 {
        self.pad_checked(t, |token, p| {
            DELIVERY.get().is_some_and(|check| check(token, p))
        })
    }
    fn pad_checked(&mut self, t: u64, check: impl FnOnce(u64, Position) -> bool) -> u32 {
        self.sync_pad();
        if self.current(t) == Mode::Unknown {
            return 0;
        }
        if self.pulse_fit != self.stage {
            self.clear_wheel_pulses();
        }
        if t >= self.free {
            if let Some(b) = self.wheel.pop_front() {
                self.wheel_bit = b;
                self.until = t + super::WHEEL_PRESS;
                self.free = self.until + super::WHEEL_GAP;
            }
        }
        let mut b = self.approved;
        if t < self.until {
            b |= self.wheel_bit
        }
        for (i, bit) in BITS.iter().enumerate() {
            if t < self.pulse[i] {
                b |= bit;
            }
        }
        if self.mode == Mode::Menu
            && b & A != 0
            && !self
                .bound_target
                .zip(self.position)
                .is_some_and(|(token, p)| check(token, p))
        {
            self.pulse[0] = 0;
            self.approved &= !A;
            self.bound_target = None;
            self.hover = None;
            b &= !A;
        }
        b
    }
}
// Pure checked readback only: invoked under the input lock, never a setter or a
// callback into the mailbox. Neither the mailbox nor WSI holds a guest address.
static DELIVERY: std::sync::OnceLock<fn(u64, Position) -> bool> = std::sync::OnceLock::new();
pub fn install_delivery_check(check: fn(u64, Position) -> bool) {
    let _ = DELIVERY.set(check);
}
fn access<T>(f: impl FnOnce(&mut Ui, u64) -> T) -> T {
    let mut k = super::KBM.lock().unwrap_or_else(|e| e.into_inner());
    let now = super::now_micros();
    if super::mouse_gated() {
        k.discard_mouse();
    }
    k.ui.sync_pad();
    f(&mut k.ui, now)
}
impl super::Kbm {
    pub(super) fn confirm_ui(&mut self, mode: Mode, scope: u64, t: u64) {
        if mode != Mode::Map && self.ui.current(t) == Mode::Map {
            return;
        }
        if self.ui.current(t) != mode || self.ui.scope != scope {
            self.discarded_at = Some(Instant::now());
        }
        self.ui.confirm(mode, scope, t);
        if mode != Mode::Unknown {
            self.motion.confirmed_ui(t);
            self.wheel = Default::default();
        }
    }
}
/// Title-owned evidence. A live map takes priority over generic pause UI.
pub fn confirm(mode: Mode, scope: u64) {
    let mut k = super::KBM.lock().unwrap_or_else(|e| e.into_inner());
    if super::mouse_gated() {
        k.discard_mouse();
    } else {
        k.confirm_ui(mode, scope, super::now_micros());
    }
}
pub fn cancel_menu() {
    access(|s, _| {
        if s.mode == Mode::Menu {
            s.invalidate()
        }
    });
}
pub fn cancel() {
    access(|s, _| s.invalidate());
}
pub fn take(mode: Mode, scope: u64) -> Option<Work> {
    access(|s, t| s.take_for(mode, scope, t))
}
/// Service at most one queue head per call. The application callback must
/// return success only after committing its title-side effect. No input lock
/// is held across it, and nested consumers cannot reserve the same head.
pub fn service_wheel(
    mode: Mode,
    scope: u64,
    stage_for: impl FnOnce(Position) -> Option<[f32; 4]>,
    apply: impl FnOnce(WheelWork, [f32; 4]) -> bool,
) -> bool {
    let Some((head, pivot, epoch)) = access(|s, t| {
        if s.scope != scope || s.current(t) != mode || s.wheel_claim.is_some() {
            return None;
        }
        if let Some(w) = s.claim_wheel() {
            Some((Some(w), w.pivot, s.epoch))
        } else if !s.wheel.is_empty() || t < s.until {
            // No new notch or motion is needed for the stage to change while
            // a previously published series of pulses is playing out.
            Some((None, s.position?, s.epoch))
        } else {
            None
        }
    }) else {
        return false;
    };
    let root = stage_for(pivot);
    let Some(w) = head else {
        access(|s, t| {
            if s.epoch == epoch && s.current(t) == mode {
                s.observe_fit(root);
            }
        });
        return false;
    };
    let ok = root.is_some_and(|r| wheel_valid(w, r) && (w.steps == 0 || apply(w, r)));
    access(|s, t| s.current(t) == mode && s.finish_wheel(w, root, ok))
}
pub fn wheel_valid(w: WheelWork, root: [f32; 4]) -> bool {
    access(|s, t| s.current(t) != Mode::Unknown && s.wheel_live(w, root))
}
pub fn valid(w: Work) -> bool {
    access(|s, t| s.current(t) != Mode::Unknown && w.epoch == s.epoch && w.revision == s.rev)
}
pub fn placed_menu(w: Work, root: Option<[f32; 4]>, token: Option<(u64, Region)>) {
    placed(
        w,
        root,
        token.map_or(Placement::Miss, |(t, r)| Placement::Menu(t, r)),
    );
}
pub fn placed_map(w: Work, root: Option<[f32; 4]>, hit: bool) {
    placed(w, root, if hit { Placement::Map } else { Placement::Miss });
}
fn placed(w: Work, root: Option<[f32; 4]>, placement: Placement) {
    access(|s, t| {
        if s.current(t) != Mode::Unknown {
            s.placed(w, root, placement, t)
        }
    })
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Session {
    epoch: u64,
    mode: Mode,
}
impl Session {
    pub fn mode(self) -> Mode {
        self.mode
    }
}
pub fn session() -> Option<Session> {
    access(|s, t| {
        let mode = s.current(t);
        (mode != Mode::Unknown).then_some(Session {
            epoch: s.epoch,
            mode,
        })
    })
}
fn event(key: Session, f: impl FnOnce(&mut Ui, u64)) {
    let arrival = Instant::now();
    let blocked = super::mouse_gated();
    let mut k = super::KBM.lock().unwrap_or_else(|e| e.into_inner());
    let t = super::now_micros();
    k.ui.sync_pad();
    if super::mouse_gated() {
        k.discard_mouse();
    } else if !blocked
        && !k.motion.captured
        && k.discarded_at.is_none_or(|cut| arrival > cut)
        && key.epoch == k.ui.epoch
        && k.ui.current(t) != Mode::Unknown
    {
        f(&mut k.ui, t);
    }
}
pub fn motion(key: Session, p: Option<Position>) {
    event(key, |s, _| s.move_to(p));
}
pub fn button(key: Session, code: u32, down: bool) {
    event(key, |s, _| s.button(code, down));
}
/// Key the Wayland axis frame (including fractions) to an eligible event position.
pub fn scroll_position(key: Session, p: Position) -> Option<(Position, Option<[f32; 4]>)> {
    let mut point = None;
    event(key, |s, _| point = s.axis_point(p));
    point
}
pub fn scroll_at(key: Session, pivot: Position, n: i32) {
    event(key, |s, _| s.scroll_at(pivot, n));
}
#[cfg(test)]
mod tests {
    use super::*;
    const ROW: Region = Region {
        root: [0., 0., 100., 100.],
        rect: [0., 0., 25., 20.],
    };
    fn pos(x: f64) -> Position {
        Position {
            client: [x, 10.],
            norm: [x / 100., 0.1],
            output: [100, 100],
        }
    }
    fn mouse(mode: Mode) -> Ui {
        let mut s = Ui::default();
        s.confirm(mode, 1, 0);
        s.move_to(Some(pos(10.)));
        s
    }
    fn place(s: &mut Ui, hit: bool) {
        let w = s.take().unwrap();
        let p = if !hit {
            Placement::Miss
        } else if s.mode == Mode::Map {
            Placement::Map
        } else {
            Placement::Menu(1, ROW)
        };
        s.placed(w, Some([0., 0., 100., 100.]), p, 2);
    }
    #[test]
    fn pad_handback_invalidates_work_without_synthesizing_a_new_hover() {
        let mut s = mouse(Mode::Menu);
        place(&mut s, true);
        s.button(BTN_LEFT, true);
        let w = s.take().unwrap();
        s.handback(1);
        s.placed(w, Some([0., 0., 100., 100.]), Placement::Menu(1, ROW), 1);
        s.move_to(Some(pos(10.)));
        assert!(s.take().is_none());
        assert_eq!(s.pad(2), 0);
        let zero = super::super::PadState::default();
        assert!(!pad_activity(zero, zero));
        assert!(!pad_activity(
            zero,
            super::super::PadState {
                right_x: 0.03,
                ..zero
            }
        ));
        assert!(pad_activity(
            zero,
            super::super::PadState {
                right_x: 0.4,
                ..zero
            }
        ));
        assert!(pad_activity(
            zero,
            super::super::PadState { buttons: A, ..zero }
        ));
    }
    #[test]
    fn moving_while_holding_menu_accept_does_not_make_another_press() {
        let mut s = mouse(Mode::Menu);
        place(&mut s, true);
        s.button(BTN_LEFT, true);
        place(&mut s, true);
        assert_eq!(s.pad(100_000), A);
        s.move_to(Some(pos(11.)));
        assert_eq!(s.pad(100_001), A);
        place(&mut s, true);
        assert_eq!(s.pad(100_002), A);
    }
    #[test]
    fn same_pixel_replacement_rejects_both_tap_and_hold() {
        for prior in [None, Some(11), Some(22)] {
            for held in [false, true] {
                let mut s = mouse(Mode::Menu);
                if let Some(token) = prior {
                    let hover = s.take().unwrap();
                    s.placed(
                        hover,
                        Some([0., 0., 100., 100.]),
                        Placement::Menu(token, ROW),
                        0,
                    );
                }
                s.button(BTN_LEFT, true);
                if !held {
                    s.button(BTN_LEFT, false);
                }
                let click = s.take().unwrap();
                s.placed(
                    click,
                    Some([0., 0., 100., 100.]),
                    Placement::Menu(22, ROW),
                    1,
                );
                assert_eq!(s.pad(2), if prior == Some(22) { A } else { 0 });
            }
        }
    }
    #[test]
    fn click_binds_across_a_pixel_of_motion_but_not_across_the_row_edge() {
        for (x, expected) in [(11., A), (26., 0)] {
            let mut s = mouse(Mode::Menu);
            place(&mut s, true);
            s.move_to(Some(pos(x)));
            s.button(BTN_LEFT, true);
            s.button(BTN_LEFT, false);
            place(&mut s, true);
            assert_eq!(s.pad_checked(3, |id, p| id == 1 && p == pos(x)), expected);
        }
    }
    #[test]
    fn replacement_after_placement_cancels_the_entire_pulse() {
        let mut s = mouse(Mode::Menu);
        place(&mut s, true);
        s.button(BTN_LEFT, true);
        place(&mut s, true);
        assert_eq!(s.pad_checked(3, |bound, _| bound == 2), 0);
        assert_eq!(s.pad_checked(4, |_, _| true), 0);
    }
    #[test]
    fn in_row_motion_during_placement_retries_a_completed_tap() {
        let mut s = mouse(Mode::Menu);
        place(&mut s, true);
        s.button(BTN_LEFT, true);
        s.button(BTN_LEFT, false);
        let w = s.take().unwrap();
        s.move_to(Some(pos(11.)));
        s.placed(w, Some(ROW.root), Placement::Miss, 2);
        assert_eq!(s.pad(2), 0);
        place(&mut s, true);
        assert_eq!(s.pad(3), A);
    }
    #[test]
    fn menu_click_waits_for_matching_hit_and_holds() {
        let mut s = mouse(Mode::Menu);
        place(&mut s, true);
        s.button(BTN_LEFT, true);
        let old = s.take().unwrap();
        assert_eq!(s.pad(1), 0);
        s.move_to(Some(pos(12.)));
        s.placed(old, Some([0., 0., 100., 100.]), Placement::Menu(1, ROW), 2);
        assert_eq!(s.pad(3), 0);
        place(&mut s, true);
        assert_eq!(s.pad(100_000), A);
        s.button(BTN_LEFT, false);
        assert_eq!(s.pad(100_001), 0);
        s.move_to(Some(pos(30.)));
        s.button(BTN_LEFT, true);
        s.button(BTN_LEFT, false);
        place(&mut s, false);
        assert_eq!(s.pad(110_000), 0);
    }
    #[test]
    fn map_click_or_drag_on_release() {
        for (code, bit) in [(BTN_LEFT, A), (BTN_MIDDLE, X)] {
            for distance in [3., 4.] {
                let mut s = mouse(Mode::Map);
                s.button(code, true);
                place(&mut s, true);
                assert_eq!(s.pad(1), 0);
                s.move_to(Some(pos(10. + distance)));
                s.button(code, false);
                let w = s.take().unwrap();
                assert_eq!(w.drag.is_some(), distance == 4.);
                s.placed(w, Some([0., 0., 100., 100.]), Placement::Map, 2);
                assert_eq!(s.pad(3), if distance == 3. { bit } else { 0 });
                assert!(s.take().is_none());
            }
        }
    }
    #[test]
    fn wheel_order_gap_and_buttons() {
        let mut s = mouse(Mode::Menu);
        for (code, bit) in [
            (BTN_RIGHT, B),
            (BTN_SIDE, LEFT_SHOULDER),
            (BTN_EXTRA, RIGHT_SHOULDER),
        ] {
            s.button(code, true);
            assert_eq!(s.pad(0) & bit, 0);
            place(&mut s, false);
            assert_ne!(s.pad(2) & bit, 0);
            s.button(code, false);
        }
        s.scroll(1);
        s.scroll(-1);
        for _ in 0..2 {
            let w = s.claim_wheel().unwrap();
            assert!(s.finish_wheel(w, Some(ROW.root), true));
        }
        assert_eq!(s.pad(100_000), UP);
        assert_eq!(s.pad(100_000), UP);
        assert_eq!(s.pad(171_000), 0);
        assert_eq!(s.pad(241_000), DOWN);
    }
    #[test]
    fn motion_cannot_move_a_bar_press_or_zoom_onto_the_stage() {
        let at = |x| {
            Some(Position {
                client: [x, 720.],
                norm: [x / 3440., 0.5],
                output: [3440, 1440],
            })
        };
        let root = Some([0., 0., 3840., 2160.]);
        for mode in [Mode::Menu, Mode::Map] {
            let mut s = mouse(mode);
            s.move_to(at(100.));
            if mode == Mode::Menu {
                s.button(BTN_LEFT, true);
            } else {
                s.scroll(1);
            }
            s.move_to(at(1720.));
            let w = s.take().unwrap();
            if let Some(axis) = s.claim_wheel() {
                assert!(!s.wheel_live(axis, root.unwrap()));
                assert!(!s.finish_wheel(axis, root, false));
            }
            s.placed(w, root, Placement::Menu(1, ROW), 2);
            assert_eq!(s.pad(3), 0);
        }
    }
    #[test]
    fn right_click_shoulders_and_wheel_need_stage_not_widget() {
        let mut s = mouse(Mode::Menu);
        let root = Some([0., 0., 3840., 2160.]);
        for x in [100., 1720.] {
            s.move_to(Some(Position {
                client: [x, 720.],
                norm: [x / 3440., 0.5],
                output: [3440, 1440],
            }));
            for code in [BTN_RIGHT, BTN_SIDE, BTN_EXTRA] {
                s.button(code, true);
                s.button(code, false);
            }
            s.scroll(1);
            let w = s.take().unwrap();
            assert_eq!(s.pad(10), 0);
            s.placed(w, root, Placement::Miss, 11);
            if let Some(axis) = s.claim_wheel() {
                s.finish_wheel(axis, root, true);
            }
            assert_eq!(
                s.pad(12),
                if x == 100. {
                    0
                } else {
                    B | LEFT_SHOULDER | RIGHT_SHOULDER | UP
                }
            );
        }
    }
    #[test]
    fn hold_between_polls_cancels_outstanding_ack_and_wheel() {
        let mut s = mouse(Mode::Menu);
        place(&mut s, true);
        s.button(BTN_LEFT, true);
        s.scroll(4);
        let w = s.take().unwrap();
        s.invalidate();
        s.confirm(Mode::Menu, 1, 2);
        s.placed(w, Some([0., 0., 100., 100.]), Placement::Menu(1, ROW), 3);
        assert_eq!(s.pad(4), 0);
        assert!(s.take().is_none());
    }
    #[test]
    fn fresh_same_mode_screen_change_rejects_old_a() {
        let mut s = mouse(Mode::Menu);
        place(&mut s, true);
        s.button(BTN_LEFT, true);
        place(&mut s, true);
        assert_eq!(s.pad(2), A);
        s.move_to(Some(pos(12.)));
        let old = s.take().unwrap();
        s.scroll(3);
        s.confirm(Mode::Menu, 2, 3);
        s.placed(old, Some([0., 0., 100., 100.]), Placement::Menu(1, ROW), 4);
        assert_eq!(s.pad(5), 0);
        assert!(s.take().is_none());
    }
    #[test]
    fn delayed_callback_cannot_dequeue_another_scopes_work() {
        for mode in [Mode::Menu, Mode::Map] {
            let mut s = Ui::default();
            s.confirm(mode, 11, 0);
            s.confirm(mode, 22, 1);
            s.move_to(Some(pos(10.)));
            s.button(BTN_LEFT, true);
            s.scroll(1);
            assert!(s.take_for(mode, 11, 2).is_none());
            assert!(s.take_for(mode, 22, 2).is_some());
        }
    }
    #[test]
    fn expiry_drops_pending_work_even_after_same_mode_refresh() {
        let mut s = mouse(Mode::Map);
        s.scroll(2);
        s.button(BTN_LEFT, true);
        s.button(BTN_LEFT, false);
        s.confirm(Mode::Map, 1, 300_000);
        assert!(s.take().is_none());
        assert_eq!(s.pad(300_001), 0);
        assert_eq!(s.current(600_001), Mode::Unknown);
    }
    #[test]
    fn framed_scroll_keeps_the_axis_pivot_and_survives_menu_motion() {
        for mode in [Mode::Menu, Mode::Map] {
            let mut s = mouse(mode);
            place(&mut s, true);
            s.move_to(Some(pos(20.)));
            s.scroll_at(pos(10.), -1);
            s.move_to(Some(pos(30.)));
            let w = s.claim_wheel().unwrap();
            assert_eq!((w.pivot, w.steps), (pos(10.), -1));
            assert!(s.finish_wheel(w, Some(ROW.root), true));
            if mode == Mode::Menu {
                assert_eq!(s.pad(2), DOWN)
            }
        }
    }
    #[test]
    fn replacement_fit_drops_old_heads_before_fresh_notches() {
        let mut s = mouse(Mode::Menu);
        place(&mut s, true);
        s.scroll(-1);
        s.scroll(-2);
        let w = s.claim_wheel().unwrap();
        let new_fit = [1., 0., 100., 100.];
        assert!(!s.wheel_live(w, new_fit));
        s.finish_wheel(w, Some(new_fit), false);
        s.scroll(1);
        let fresh = s.claim_wheel().unwrap();
        assert_eq!(fresh.steps, 1);
        assert!(s.finish_wheel(fresh, Some(new_fit), true));
    }
    #[test]
    fn replacement_fit_drops_published_and_active_dpad_pulses() {
        for started in [false, true] {
            let mut s = mouse(Mode::Menu);
            s.stage = Some(ROW.root);
            s.scroll(-2);
            let w = s.claim_wheel().unwrap();
            assert!(s.finish_wheel(w, Some(ROW.root), true));
            if started {
                assert_eq!(s.pad(3), DOWN);
            }
            let work = s.take().unwrap();
            let bar = [0., 0., 50., 100.];
            assert!(stage(work.position.norm, work.position.output, bar).is_none());
            s.placed(work, Some(bar), Placement::Miss, 4);
            assert_eq!(s.pad(5), 0);
            assert_eq!(s.pad(150_000), 0);
        }
    }
    #[test]
    fn map_motion_does_not_discard_an_in_stage_zoom() {
        let mut s = mouse(Mode::Map);
        s.scroll(1);
        s.move_to(Some(pos(20.)));
        s.scroll(2);
        for expected in [(pos(10.), 1), (pos(20.), 2)] {
            let w = s.claim_wheel().unwrap();
            assert_eq!((w.pivot, w.steps), expected);
            assert!(s.finish_wheel(w, Some(ROW.root), true));
        }
        assert!(s.claim_wheel().is_none());
    }
    #[test]
    fn slow_wheel_advances_from_pad_focus_without_reapplying_the_hover_row() {
        let mut s = mouse(Mode::Menu);
        place(&mut s, true);
        let mut focused = 3;
        for (i, t) in [1, 150_001].into_iter().enumerate() {
            s.scroll(-1);
            if s.take().is_some() {
                focused = 3;
            } // hover setter would reclaim the stationary row
            let w = s.claim_wheel().unwrap();
            assert!(s.finish_wheel(w, Some(ROW.root), true));
            if s.pad(t) == DOWN {
                focused += 1;
            }
            assert_eq!(focused, 4 + i);
        }
    }
    #[test]
    fn stationary_wheel_after_handback_validates_stage_without_hover_work() {
        for mode in [Mode::Menu, Mode::Map] {
            let mut s = mouse(mode);
            place(&mut s, true);
            s.pad_epoch = u64::MAX;
            s.sync_pad();
            assert!(s.stage.is_none());
            s.move_to(Some(pos(10.)));
            let (pivot, fit) = s.axis_point(pos(10.)).unwrap();
            assert_eq!(fit, None);
            s.scroll_at(pivot, -1);
            assert!(s.take().is_none());
            let w = s.claim_wheel().unwrap();
            assert_eq!(w.pivot, pos(10.));
            assert!(s.finish_wheel(w, Some(ROW.root), true));
            assert!(s.hover.is_none());
            assert_eq!(s.stage, Some(ROW.root));
            assert_eq!(s.pad(3), if mode == Mode::Menu { DOWN } else { 0 });
        }
    }
    #[test]
    fn wheel_claim_survives_motion_and_failed_application_in_order() {
        for mode in [Mode::Menu, Mode::Map] {
            let mut s = mouse(mode);
            place(&mut s, true);
            s.scroll(-3);
            let first = s.claim_wheel().unwrap();
            s.move_to(Some(pos(11.)));
            s.scroll(1);
            assert!(s.claim_wheel().is_none());
            assert!(s.wheel_live(first, ROW.root));
            assert!(!s.finish_wheel(first, None, false));
            for (p, n) in [(pos(10.), -3), (pos(11.), 1)] {
                let w = s.claim_wheel().unwrap();
                s.move_to(Some(pos(12.)));
                assert_eq!((w.pivot, w.steps), (p, n));
                assert!(s.wheel_live(w, ROW.root));
                assert!(s.finish_wheel(w, Some(ROW.root), true));
            }
            assert!(s.claim_wheel().is_none());
            if mode == Mode::Menu {
                assert_eq!(s.wheel, [DOWN, DOWN, DOWN, UP]);
            }
        }
    }
    #[test]
    fn applied_map_zoom_is_not_replayed_if_the_first_fit_arrives_late() {
        let root = [0., 0., 100., 200.];
        let mut edge = pos(0.);
        edge.norm = [0., 0.5];
        let mut pivot = pos(50.);
        pivot.norm = [0.5, 0.5];
        let mut s = Ui::default();
        s.confirm(Mode::Map, 1, 0);
        s.move_to(Some(pivot));
        s.scroll(1);
        let w = s.claim_wheel().unwrap();
        assert!(s.wheel_live(w, root));
        s.move_to(Some(edge));
        assert!(!s.wheel_live(w, root));
        assert!(s.finish_wheel(w, Some(root), true));
        assert!(s.claim_wheel().is_none());
    }
    #[test]
    fn drag_coalesces_zoom_is_single_consumer() {
        let mut s = mouse(Mode::Map);
        s.button(BTN_LEFT, true);
        s.move_to(Some(pos(14.)));
        s.move_to(Some(pos(19.)));
        s.scroll(2);
        let w = s.take().unwrap();
        assert_eq!(w.drag.unwrap(), [pos(10.), pos(19.)]);
        let axis = s.claim_wheel().unwrap();
        assert_eq!((axis.pivot, axis.steps), (pos(19.), 2));
        assert!(s.claim_wheel().is_none());
        assert!(s.take().is_none());
    }
}
