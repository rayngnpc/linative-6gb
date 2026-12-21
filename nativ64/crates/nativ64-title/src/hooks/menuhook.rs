//! fwui focus dispatch for the reviewed image. Only the UI thread mutates focus.
//! Pad delivery uses checked readback; the input mailbox holds no guest addresses.
mod readback;
use super::checked_ui::{Scope, Site, field, group, store};
use nativ64::{gameinput::menumouse as ui, image_patch::Regs};
use std::{
    cell::RefCell,
    sync::atomic::{AtomicU64, AtomicUsize, Ordering},
    time::{Duration, Instant},
};
const UI_SCREENS_LOOP: usize = 0x022b_f310;
const UI_SCREENS_LOOP_PROLOGUE: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20];
const UI_THREAD_UPDATE: usize = 0x0129_0700;
const UI_THREAD_UPDATE_PROLOGUE: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54];
const FOCUS_MGR_VTABLE: usize = 0x0619_e180;
const FOCUS_CTRL_VTABLE: usize = 0x061b_9f10;
const FOCUS_MGR_COMP_VTABLE: usize = 0x0631_4eb0;
const FOCUS_MGR_ON_EVENT: usize = 0x0583_f9b0;
const FOCUS_MGR_ON_EVENT_PROLOGUE: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53];
const FOCUS_MGR_ON_ACTIVATE: usize = 0x0583_f320;
const FOCUS_MGR_ON_ACTIVATE_PROLOGUE: [u8; 5] = [0x56, 0x48, 0x83, 0xec, 0x20];
const FOCUS_MGR_ON_RESUME: usize = 0x022b_d7d0;
const FOCUS_MGR_ON_RESUME_PROLOGUE: [u8; 5] = [0x56, 0x48, 0x83, 0xec, 0x20];
const FOCUS_MGR_ON_INPUT: usize = 0x022b_eda0;
const FOCUS_MGR_ON_INPUT_PROLOGUE: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20];
// Complete-object destructor (`~fwuiFocusStackManager`), called by both the
// deleting destructor (`0x22bd6c0`) and direct teardown sites (`0x23bf6f8`,
// `0x22bc0d9`, `0x22c9e63`).
const FOCUS_MGR_DTOR: usize = 0x022b_c100;
const FOCUS_MGR_DTOR_PROLOGUE: [u8; 9] = [0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28];
const FWUI_GET_BOUNDS: usize = 0x0108_abf0;
const FWUI_GET_BOUNDS_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x40, 0x48];
const FWUI_IS_FOCUSABLE_WIDGET: usize = 0x00c8_0b90;
const FWUI_IS_FOCUSABLE_WIDGET_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30, 0x48];
const FWUI_WIDGET_FOCUS_SLOT: usize = 0x02a2_94d0;
const FWUI_WIDGET_FOCUS_SLOT_PROLOGUE: [u8; 8] = [0x48, 0x8b, 0x01, 0x48, 0x8b, 0x80, 0xd0, 0x02];
const FWUI_CTRL_SET_ACTIVE_CHILD: usize = 0x0232_e720;
const FWUI_CTRL_SET_ACTIVE_CHILD_PROLOGUE: [u8; 8] =
    [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54];
const FWUI_DYN_CONTAINER_WIDGET: usize = 0x0059_1360;
const FWUI_DYN_CONTAINER_WIDGET_PROLOGUE: [u8; 8] =
    [0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x85];
const FWUI_DYN_LIST_WIDGET: usize = 0x008e_84e0;
const FWUI_DYN_LIST_WIDGET_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x8d];
const FWUI_LIST_ITEM_ID0: usize = 0x02a2_bc50;
const FWUI_LIST_ITEM_ID0_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x89, 0xd6];
const FWUI_CTRL_PROCESS_FOCUS: usize = 0x0232_e580;
const FWUI_CTRL_PROCESS_FOCUS_PROLOGUE: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57];
const FWUI_CTRL_SET_TARGET: usize = 0x0232_f300;
const FWUI_CTRL_SET_TARGET_PROLOGUE: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54];
const FWUI_MGR_PROCESS_FOCUS: usize = 0x02a2_8670;
const FWUI_MGR_PROCESS_FOCUS_PROLOGUE: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53];
const FWUI_MGR_SET_TARGET: usize = 0x02a2_8820;
const FWUI_MGR_SET_TARGET_PROLOGUE: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57];
// Read side of the two retail setters: resolve the stored widget path in its
// holder's screen, and ask each ancestor for its active child component.
const FWUI_HOLDER_SCREEN: usize = 0x0160_1b90;
const FWUI_RESOLVE_TARGET: usize = 0x01a3_f1e0;
const FWUI_CTRL_ACTIVE_CHILD: usize = 0x01a3_f180;
const FWUI_MGR_ACTIVE_CHILD: usize = 0x02a2_7e70;
#[repr(C)]
struct HitTarget {
    widget: u64,
    slot_idx: i32,
    sub_idx: i32,
    item_id0: i32,
    item_id1: i32,
}

impl HitTarget {
    fn widget(widget: u64) -> Self {
        Self {
            widget,
            slot_idx: -1,
            sub_idx: -1,
            item_id0: -1,
            item_id1: -1,
        }
    }
}

static BASE: AtomicUsize = AtomicUsize::new(0);
// A destructor on a different title thread invalidates caches without ever sharing addresses.
static MANAGER_GENERATION: AtomicU64 = AtomicU64::new(0);
static DEATH: AtomicUsize = AtomicUsize::new(0);
#[derive(Default)]
struct Managers([u64; 16]);
impl Managers {
    fn seen(&mut self, m: u64) -> bool {
        if !self.0.contains(&m)
            && let Some(s) = self.0.iter_mut().find(|s| **s == 0)
        {
            *s = m;
            return true;
        }
        false
    }
    fn forget(&mut self, m: u64) {
        for s in &mut self.0 {
            if *s == m {
                *s = 0
            }
        }
    }
}
thread_local! {static MANAGERS:RefCell<(usize,Managers)>=Default::default();}
#[derive(Default)]
struct MainTick(std::sync::Mutex<Option<Instant>>);
impl MainTick {
    fn note(&self) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
    }
    fn absent(&self) -> bool {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_none_or(|t| t.elapsed() > Duration::from_millis(250))
    }
}
static MAIN: MainTick = MainTick(std::sync::Mutex::new(None));
fn managers<R>(f: impl FnOnce(&mut Managers) -> R) -> R {
    MANAGERS.with_borrow_mut(|(last, ms)| {
        let epoch = DEATH.load(Ordering::Acquire);
        if epoch != *last {
            *ms = Managers::default();
            *last = epoch;
        }
        f(ms)
    })
}
fn base() -> usize {
    #[cfg(test)]
    if let Some(b) = FAKE.with_borrow(|fs| fs.iter().find(|f| f.0 == 0).map(|f| f.1)) {
        return b;
    }
    BASE.load(Ordering::Acquire)
}
// All widget subclass vtables live in this build's .rdata. A readable heap
// address is not a callable method. Validate slots used by the virtual helpers.
fn vmethod(base: u64, w: u64, slot: u64) -> bool {
    let Some(v) = field::<u64>(w, 0) else {
        return false;
    };
    (base + 0x05f41000..base + 0x067e2000 - slot - 7).contains(&v)
        && v & 7 == 0
        && field::<u64>(v, slot).is_some_and(|f| (base + 0x1000..base + 0x05f40966).contains(&f))
}
fn visible(w: u64) -> bool {
    super::checked_ui::visible(w) && vmethod(base() as u64, w, 0x18)
}
unsafe extern "win64" fn seen(r: *mut Regs) {
    let m = unsafe { (*r).rcx };
    if field(m, 0) == Some((base() + FOCUS_MGR_VTABLE) as u64) && managers(|ms| ms.seen(m)) {
        MANAGER_GENERATION.fetch_add(1, Ordering::AcqRel);
    }
}
unsafe extern "win64" fn activated(r: *mut Regs) {
    // Activation/resume may reuse the entry.
    ui::cancel_menu();
    unsafe { seen(r) };
}
unsafe extern "win64" fn destroyed(r: *mut Regs) {
    let m = unsafe { (*r).rcx };
    managers(|ms| ms.forget(m));
    DEATH.fetch_add(1, Ordering::AcqRel);
    ui::cancel();
}
fn area([x, y, w, h]: [f32; 4], [px, py]: [f32; 2]) -> Option<f32> {
    (w > 0. && h > 0. && px >= x && px <= x + w && py >= y && py <= y + h).then_some(w * h)
}
fn pick<T>(best: &mut Option<(f32, T)>, a: Option<f32>, hit: T) {
    if let Some(a) = a
        && a.is_finite()
        && best.as_ref().is_none_or(|(b, _)| a < *b)
    {
        *best = Some((a, hit));
    }
}
fn first_group<T>(n: usize, f: impl FnMut(usize) -> Option<T>) -> Option<T> {
    (0..n).find_map(f)
}
// All functions produced here have their prologues and executable spans checked as one set.
#[cfg(test)]
thread_local! {static FAKE:RefCell<Vec<(usize,usize)>>=const{RefCell::new(Vec::new())};}
fn helper_address(r: usize) -> usize {
    #[cfg(test)]
    if let Some(addr) = FAKE.with_borrow(|fs| fs.iter().find(|f| f.0 == r).map(|f| f.1)) {
        return addr;
    }
    base() + r
}
macro_rules! helper {
    ($r:ident,$ty:ty) => {
        unsafe { std::mem::transmute::<usize, $ty>(helper_address($r)) }
    };
}
fn bounds(w: u64) -> Option<[f32; 4]> {
    if !visible(w) {
        return None;
    }
    readback::bounds(w)
}
fn widget(n: u64) -> Option<u64> {
    field::<u64>(field(n, 0x30)?, 0x10).filter(|w| visible(*w))
}
fn budget(left: &mut usize) -> bool {
    if *left == 0 {
        return false;
    }
    *left -= 1;
    true
}
#[derive(Clone, Copy, PartialEq, Eq)]
struct Hit {
    ancestors: [u64; 6],
    mgr: bool,
    root: u64,
    node: u64,
    owner: u64,
    target: u64,
    item: Option<i32>,
    row: u64,
}
fn widgets(
    w: u64,
    p: [f32; 2],
    hit: Hit,
    list: bool,
    depth: usize,
    left: &mut usize,
    best: &mut Option<(f32, Hit)>,
) {
    if depth > 6 || !budget(left) || !visible(w) {
        return;
    }
    let rect = bounds(w).and_then(|b| area(b, p));
    if rect.is_some() && readback::focusable(w) == Some(true) {
        pick(best, rect, Hit { target: w, ..hit });
    }
    if readback::is(w, readback::CONTAINER) != Some(true) {
        return;
    }
    let (Some(count @ 1..=512), Some(children)) = (field::<i32>(w, 0x16c), field::<u64>(w, 0x170))
    else {
        return;
    };
    let items = list && readback::is(w, readback::LIST) == Some(true);
    for i in 0..count {
        if !budget(left) {
            break;
        }
        let Some(c) = field(children, i as u64 * 8) else {
            break;
        };
        if !visible(c) {
            continue;
        }
        if items && let Some(a) = bounds(c).and_then(|b| area(b, p)) {
            if let Some(id) = readback::item_id(c, i).filter(|&id| id != -1) {
                pick(
                    best,
                    Some(a),
                    Hit {
                        target: w,
                        item: Some(id),
                        row: c,
                        ..hit
                    },
                );
            }
        }
        widgets(c, p, hit, list, depth + 1, left, best);
    }
}
fn controller(n: u64, mgr: bool) -> bool {
    field(n, 0)
        == Some(
            (base()
                + if mgr {
                    FOCUS_MGR_COMP_VTABLE
                } else {
                    FOCUS_CTRL_VTABLE
                }) as u64,
        )
        && field(n, 0x48)
            .and_then(|p| field::<u8>(p, 0x20))
            .is_some_and(|x| x != 0)
}
fn nodes(
    n: u64,
    root: u64,
    mgr: bool,
    p: [f32; 2],
    depth: usize,
    mut ancestors: [u64; 6],
    left: &mut usize,
    best: &mut Option<(f32, Hit)>,
) {
    if depth > 6 || !budget(left) || !controller(n, mgr) {
        return;
    }
    let Some(owner) = widget(n) else { return };
    let (ptr, num, list) = if mgr {
        (0x58, 0x60, 0x198)
    } else {
        (0x60, 0x68, 0x1a8)
    };
    match field::<u16>(n, num) {
        Some(0) => widgets(
            owner,
            p,
            Hit {
                ancestors,
                mgr,
                root,
                node: n,
                owner,
                target: owner,
                item: None,
                row: 0,
            },
            field::<u32>(n, list).is_some_and(|v| v != 0),
            0,
            left,
            best,
        ),
        Some(count @ 1..=256) if depth < ancestors.len() => {
            ancestors[depth] = n;
            if let Some(a) = field(n, ptr) {
                for i in 0..count {
                    if *left == 0 {
                        break;
                    }
                    if let Some(c) = field(a, 8 * i as u64) {
                        nodes(c, root, mgr, p, depth + 1, ancestors, left, best);
                    }
                }
            }
        }
        _ => {}
    }
}
fn wrapper(
    w: u64,
    pos: ui::Position,
    left: &mut usize,
    best: &mut Option<(f32, Hit)>,
    stage_root: &mut Option<[f32; 4]>,
) {
    if !budget(left) || !matches!(field::<u8>(w, 8), Some(0 | 1)) {
        return;
    }
    let Some(root) = field(w, 0) else { return };
    let Some((mgr, b)) = root_fit(root) else {
        return;
    };
    let primary = *stage_root.get_or_insert(b);
    if ui::stage(pos.norm, pos.output, primary).is_some()
        && let Some(p) = ui::stage(pos.norm, pos.output, b)
    {
        nodes(root, root, mgr, p, 0, [0; 6], left, best);
    }
}
fn root_fit(root: u64) -> Option<(bool, [f32; 4])> {
    let mgr = controller(root, true);
    if !mgr && !controller(root, false) {
        return None;
    }
    Some((mgr, readback::top_bounds(widget(root)?)?))
}
fn dispatch_stage(key: &[DispatchKey]) -> Option<[f32; 4]> {
    key.iter().find_map(|k| match *k {
        DispatchKey::Wrapper(_, 0 | 1, root) => root_fit(root).map(|(_, b)| b),
        _ => None,
    })
}

fn group_hit(
    n: u32,
    list: u64,
    indirect: bool,
    pos: ui::Position,
    left: &mut usize,
    stage_root: &mut Option<[f32; 4]>,
) -> Option<(f32, Hit)> {
    if !(1..=64).contains(&n) {
        return None;
    }
    let mut best = None;
    for i in 0..n as u64 {
        if *left == 0 {
            break;
        }
        let w = if indirect {
            field(list, i * 8)?
        } else {
            list.checked_add(i * 16)?
        };
        wrapper(w, pos, left, &mut best, stage_root);
    }
    best
}
fn group_layout(top: bool, i: usize) -> (u64, u64, bool) {
    match (top, i) {
        (true, 0) => (0x1c, 0x20, false),
        (true, 2) => (0x2c, 0x30, true),
        _ => (0x0c, 0x10, false),
    }
}
fn manager_hit(
    m: u64,
    pos: ui::Position,
    left: &mut usize,
    stage_root: &mut Option<[f32; 4]>,
) -> Option<(f32, Hit)> {
    if field(m, 0) != Some((base() + FOCUS_MGR_VTABLE) as u64) {
        return None;
    }
    let depth = field::<u32>(m, 0x5c)?;
    if !(1..=32).contains(&depth) {
        return None;
    }
    let entries = field(m, 0x60)?;
    for layer in (0..depth).rev() {
        let e = field(entries, 8 * layer as u64)?;
        let top = layer + 1 == depth;
        let g = first_group(if top { 3 } else { 1 }, |i| {
            let (n, a, indirect) = group_layout(top, i);
            group_hit(field(e, n)?, field(e, a)?, indirect, pos, left, stage_root)
        });
        if g.is_some() {
            return g;
        }
    }
    None
}
fn focus_path(n: u64, mgr: bool, words: &mut [u32; 256]) -> Option<usize> {
    let off = if mgr { 0x70 } else { 0x78 };
    let len = usize::try_from(field::<u64>(n, off + 8)?).ok()?;
    let path = field(n, off)?;
    (len == 0 || super::checked_ui::read_words(path, words.get_mut(..len)?)).then_some(len)
}
// SetTarget checks the parent chain before resolving its own path. Changing
// active child can also descend the *old* active branch before selecting the
// new one. Check each path before any retail routine can resolve it.
fn setter_paths(hit: Hit) -> bool {
    let (parent, count) = if hit.mgr { (0x68, 0x60) } else { (0x70, 0x68) };
    let readable = |n| {
        controller(n, hit.mgr)
            && widget(n).is_some()
            && readback::active_widget(n, hit.mgr).is_some()
    };
    let mut child = hit.node;
    if !readable(child) {
        return false;
    }
    for ancestor in hit.ancestors.into_iter().rev().filter(|&p| p != 0) {
        if field(child, parent) != Some(ancestor) {
            return false;
        }
        let mut n = ancestor;
        for depth in 0..=6 {
            if !readable(n) {
                return false;
            }
            match field::<u16>(n, count) {
                Some(0) => break,
                Some(1..=256) if depth < 6 => {
                    let Some(next) = readback::active_child(n, hit.mgr) else {
                        return false;
                    };
                    if next == 0 {
                        break;
                    }
                    if field(next, parent) != Some(n) {
                        return false;
                    }
                    n = next;
                }
                _ => return false,
            }
        }
        child = ancestor;
    }
    child == hit.root && field::<u64>(child, parent) == Some(0)
}
fn active_chain(hit: Hit) -> bool {
    let mut child = hit.node;
    for parent in hit.ancestors.into_iter().rev().filter(|&p| p != 0) {
        if field(child, if hit.mgr { 0x68 } else { 0x70 }) != Some(parent) {
            return false;
        }
        if !controller(parent, hit.mgr) || widget(parent).is_none() {
            return false;
        }
        if focus_path(parent, hit.mgr, &mut [0; 256]).is_none()
            || readback::active_child(parent, hit.mgr) != Some(child)
        {
            return false;
        }
        child = parent;
    }
    child == hit.root
}
fn active_widget(hit: Hit) -> Option<u64> {
    readback::active_widget(hit.node, hit.mgr)
}
fn apply(hit: Hit, current: impl Fn() -> bool) -> bool {
    let Hit {
        mgr,
        root,
        node,
        owner,
        target,
        item,
        ancestors,
        ..
    } = hit;
    let valid = || {
        current()
            && controller(root, mgr)
            && controller(node, mgr)
            && widget(node) == Some(owner)
            && setter_paths(hit)
    };
    if !valid() {
        return false;
    }
    let how = if mgr { 2 } else { 3 };
    let set = if mgr {
        helper!(
            FWUI_MGR_SET_TARGET,
            extern "win64" fn(u64, *const HitTarget, u32)
        )
    } else {
        helper!(
            FWUI_CTRL_SET_TARGET,
            extern "win64" fn(u64, *const HitTarget, u32)
        )
    };
    if let Some(id) = item {
        if node != root {
            set(root, &HitTarget::widget(owner), how);
        }
        if !valid() || !active_chain(hit) || active_widget(hit) != Some(target) {
            return false;
        }
        let (current, wanted) = if mgr { (0x190, 0x178) } else { (0x19c, 0x180) };
        if field::<i32>(node, current) != Some(id) {
            if !store(
                node,
                wanted,
                u64::from(id as u32) | (u64::from(u32::MAX) << 32),
            ) {
                return false;
            }
            let process = if mgr {
                helper!(FWUI_MGR_PROCESS_FOCUS, extern "win64" fn(u64, u32, u8))
            } else {
                helper!(FWUI_CTRL_PROCESS_FOCUS, extern "win64" fn(u64, u32, u8))
            };
            process(node, how, 1);
        }
        return valid()
            && active_chain(hit)
            && active_widget(hit) == Some(target)
            && field(node, current) == Some(id);
    }
    if !visible(target) || !vmethod(base() as u64, owner, 0x2d0) {
        return false;
    }
    let mut t = HitTarget::widget(target);
    helper!(
        FWUI_WIDGET_FOCUS_SLOT,
        extern "win64" fn(u64, u64, *mut i32, *mut i32, *mut i32, *mut i32)
    )(
        owner,
        target,
        &mut t.slot_idx,
        &mut t.sub_idx,
        &mut t.item_id0,
        &mut t.item_id1,
    );
    if !valid() {
        return false;
    }
    if node != root {
        if mgr {
            set(root, &HitTarget::widget(owner), how);
        } else {
            let mut child = node;
            for parent in ancestors.into_iter().rev().filter(|&p| p != 0) {
                if field(child, 0x70) != Some(parent) || !controller(parent, false) {
                    return false;
                }
                helper!(FWUI_CTRL_SET_ACTIVE_CHILD, extern "win64" fn(u64, u64))(parent, child);
                if !valid() {
                    return false;
                }
                child = parent;
            }
            if child != root {
                return false;
            }
        }
    }
    if !valid() || !visible(target) {
        return false;
    }
    set(node, &t, how);
    valid() && active_chain(hit) && active_widget(hit) == Some(target)
}
fn confirmed() -> bool {
    let b = base() as u64;
    for off in [0x09848c01, 0x0abbe2e0, 0x0abbe2e1, 0x07446278] {
        if field::<u8>(b, off) == Some(1) {
            return true;
        }
    }
    if field::<u32>(b, 0x07453ed0).is_some_and(|v| v != 0)
        || field(b, 0x09e24df8)
            .and_then(|m| field::<u32>(m, 0x14))
            .is_some_and(|v| v != 0)
    {
        return true;
    }
    let Some(m) = field(b, 0x0999abd8) else {
        return false;
    };
    let (Some(entries), Some(n @ 1..=4096)) = (field::<u64>(m, 0x20), field::<u16>(m, 0x28)) else {
        return false;
    };
    [0x01c46ad2, 0x4ce02008].into_iter().any(|key| {
        let (mut lo, mut hi) = (0, n as u64);
        while lo < hi {
            let mid = (lo + hi) / 2;
            let Some(h) = field::<u32>(entries, mid * 16) else {
                return false;
            };
            match h.cmp(&key) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => {
                    let Some(c) = field(entries, mid * 16 + 8) else {
                        return false;
                    };
                    return field(c, 0).and_then(|v| field::<u64>(v, 0x28)) == Some(b + 0x04df8430)
                        && field::<u8>(c, 0x3a) == Some(2)
                        && field::<u16>(c, 0x38) == Some(0)
                        && field::<u32>(c, 0x34).is_some_and(|v| v & 2 != 0 || v & 1 == 0);
                }
            }
        }
        false
    })
}
// Keep guest addresses inside this module. Include every group the hit
// walk can consult, in order (including the lower stack's shared groups).
#[derive(PartialEq)]
enum DispatchKey {
    Manager(u64, u32),
    Entry(u64),
    Group(u32, u64),
    Wrapper(u64, u8, u64),
}
thread_local! { static SCREEN:RefCell<Scope<Vec<DispatchKey>>> = Default::default(); }
// At the reviewed caller RAX still holds the top entry that supplied RCX/RDX.
// Never retain the wrapper array: the setter can replace it synchronously.
#[derive(Clone, Copy)]
struct Fallback {
    manager: u64,
    depth: u32,
    entry: u64,
}
impl Fallback {
    fn current(self) -> Option<(u32, u64)> {
        let m = self.manager;
        if field(m, 0) != Some((base() + FOCUS_MGR_VTABLE) as u64)
            || !(1..=32).contains(&self.depth)
            || field(m, 0x5c) != Some(self.depth)
            || field::<u64>(field(m, 0x60)?, u64::from(self.depth - 1) * 8)? != self.entry
        {
            return None;
        }
        Some((field(self.entry, 0x2c)?, field(self.entry, 0x30)?))
    }
    fn from_call(r: &Regs) -> Option<Self> {
        if r.ret != (base() + 0x0583fe3c) as u64 {
            return None;
        }
        let mut matched = managers(|ms| ms.0)
            .into_iter()
            .filter(|&m| m != 0)
            .filter_map(|m| {
                let owner = Self {
                    manager: m,
                    depth: field(m, 0x5c)?,
                    entry: r.rax,
                };
                (owner.current()? == (r.rcx as u32, r.rdx)).then_some(owner)
            });
        let owner = matched.next()?;
        matched.next().is_none().then_some(owner)
    }
}
fn add_group(key: &mut Vec<DispatchKey>, n: u32, a: u64, indirect: bool) -> Option<()> {
    if n > 64 || key.len() + n as usize > 8192 {
        return None;
    }
    key.push(DispatchKey::Group(n, a));
    for i in 0..u64::from(n) {
        let w = if indirect {
            field(a, i * 8)?
        } else {
            a.checked_add(i * 16)?
        };
        key.push(DispatchKey::Wrapper(w, field(w, 8)?, field(w, 0)?));
    }
    Some(())
}
fn add_manager(key: &mut Vec<DispatchKey>, m: u64) -> Option<()> {
    let depth = field::<u32>(m, 0x5c)?;
    if depth > 32 {
        return None;
    }
    key.push(DispatchKey::Manager(m, depth));
    let entries = field(m, 0x60)?;
    for layer in (0..depth).rev() {
        let e = field(entries, 8 * u64::from(layer))?;
        key.push(DispatchKey::Entry(e));
        let top = layer + 1 == depth;
        for i in 0..if top { 3 } else { 1 } {
            let (n, a, indirect) = group_layout(top, i);
            add_group(key, field(e, n)?, field(e, a)?, indirect)?;
        }
    }
    Some(())
}
fn event_key(m: u64) -> Option<Vec<DispatchKey>> {
    let mut key = Vec::new();
    if field(m, 0) != Some((base() + FOCUS_MGR_VTABLE) as u64) {
        return None;
    }
    add_manager(&mut key, m)?;
    Some(key)
}
static EVENT_AFTER: AtomicU64 = AtomicU64::new(0);
struct EventFrame {
    ret: u64,
    manager: u64,
    key: Option<Vec<DispatchKey>>,
    pending: Option<Update>,
}
#[derive(Clone, Copy)]
enum Update {
    Main,
    Screens(Option<Fallback>),
}
enum ReturnFrame {
    Main(u64),
    Event(EventFrame),
    Screens { ret: u64, owner: Option<Fallback> },
}
thread_local! { static EVENTS: RefCell<Vec<ReturnFrame>> = const { RefCell::new(Vec::new()) }; }
unsafe extern "win64" fn on_event(r: *mut Regs) {
    unsafe { seen(r) };
    let r = unsafe { &mut *r };
    let after = EVENT_AFTER.load(Ordering::Acquire);
    if after == 0 {
        return;
    }
    let frame = EventFrame {
        ret: r.ret,
        manager: r.rcx,
        key: event_key(r.rcx),
        pending: None,
    };
    EVENTS.with_borrow_mut(|v| v.push(ReturnFrame::Event(frame)));
    r.ret = after;
}
unsafe extern "win64" fn event_returned(_: u64, slot: *mut u64) {
    returned_with(slot, tick);
}
fn returned_with(slot: *mut u64, update: impl FnOnce(Option<Fallback>)) {
    let Some(frame) = EVENTS.with_borrow_mut(Vec::pop) else {
        std::process::abort()
    };
    let (ret, pending) = match frame {
        ReturnFrame::Main(ret) => (ret, Some(Update::Main)),
        ReturnFrame::Screens { ret, owner } => (ret, Some(Update::Screens(owner))),
        ReturnFrame::Event(f) => {
            // Forwarded D-pad input keeps the current session. A push or root
            // change revokes it *before* any deferred confirmation.
            if f.key.is_none() || f.key != event_key(f.manager) {
                ui::cancel_menu();
            }
            (f.ret, f.pending)
        }
    };
    unsafe { *slot = ret };
    let Some(pending) = pending else { return };
    let deferred = EVENTS.with_borrow_mut(|stack| match stack.first_mut() {
        None => false,
        Some(ReturnFrame::Event(event)) => {
            // A surrounding retail update owns its arguments until it returns.
            // Main takes precedence; otherwise keep the last screens owner.
            if !matches!(event.pending, Some(Update::Main)) {
                event.pending = Some(pending);
            }
            true
        }
        Some(_) => true, // the outer main/screens return supplies the live owner
    });
    if !deferred {
        match pending {
            Update::Main => update(None),
            Update::Screens(owner) if MAIN.absent() => match owner {
                Some(owner) => update(Some(owner)),
                None => ui::cancel_menu(),
            },
            Update::Screens(_) => {}
        }
    }
}
fn screen_key(screens: Option<Fallback>) -> Option<Vec<DispatchKey>> {
    dispatch_key(screens, managers(|ms| ms.0))
}
fn dispatch_key(screens: Option<Fallback>, managers: [u64; 16]) -> Option<Vec<DispatchKey>> {
    let mut key = Vec::new();
    if let Some(owner) = screens {
        if !managers.contains(&owner.manager) {
            return None;
        }
        key.push(DispatchKey::Manager(owner.manager, owner.depth));
        key.push(DispatchKey::Entry(owner.entry));
        let (n, a) = owner.current()?;
        add_group(&mut key, n, a, true)?;
    } else {
        for m in managers.into_iter().filter(|&m| m != 0) {
            if field(m, 0) != Some((base() + FOCUS_MGR_VTABLE) as u64) {
                continue;
            }
            add_manager(&mut key, m)?;
        }
    }
    Some(key)
}
fn hit_at(screens: Option<Fallback>, position: ui::Position) -> (Option<[f32; 4]>, Option<Hit>) {
    hit_in(screens, managers(|ms| ms.0), position)
}
fn hit_in(
    screens: Option<Fallback>,
    managers: [u64; 16],
    position: ui::Position,
) -> (Option<[f32; 4]>, Option<Hit>) {
    let mut stage_root = None;
    let mut left = 8192;
    let mut best = None;
    if let Some(owner) = screens {
        if !managers.contains(&owner.manager) {
            return (None, None);
        }
        let Some((n, a)) = owner.current() else {
            return (None, None);
        };
        best = group_hit(n, a, true, position, &mut left, &mut stage_root);
    } else {
        for m in managers {
            if m != 0
                && let Some((a, h)) = manager_hit(m, position, &mut left, &mut stage_root)
            {
                pick(&mut best, Some(a), h);
            }
        }
    }
    if left == 0 {
        (None, None)
    } else {
        (stage_root, best.map(|(_, h)| h))
    }
}
fn apply_at(
    screens: Option<Fallback>,
    position: ui::Position,
    hit: Hit,
    current: impl Fn() -> bool,
) -> bool {
    // Setters can dispatch synchronously. Start at the current wrappers, not
    // at a readable but detached node, before touching any saved address.
    apply(hit, || {
        current() && hit_at(screens, position).1 == Some(hit)
    })
}
// Assign serials to widget, list-row and item identities. The mailbox
// gets a serial only after live focus readback acknowledged the hit.
fn target_token(hit: Hit, generation: u64) -> u64 {
    thread_local! { static TARGET: RefCell<Scope<(Hit, u64)>> = Default::default(); }
    TARGET.with_borrow_mut(|s| s.refresh((hit, generation)).0)
}
// Keep guest addresses inside the hook. The reader asks about a serial; it
// cannot use it to address memory. Re-walk the dispatch with checked reads,
// including on a reader thread with no UI-thread manager cache of its own.
struct Verification {
    token: u64,
    death: usize,
    generation: u64,
    screens: Option<Fallback>,
    managers: [u64; 16],
    key: Vec<DispatchKey>,
    hit: Hit,
}
impl Verification {
    fn matches(&self, token: u64, p: ui::Position) -> bool {
        let hit = self.hit;
        self.token == token
            && self.generation == MANAGER_GENERATION.load(Ordering::Acquire)
            && self.death == DEATH.load(Ordering::Acquire)
            && dispatch_key(self.screens, self.managers).as_ref() == Some(&self.key)
            && hit_in(self.screens, self.managers, p).1 == Some(hit)
            && active_chain(hit)
            && active_widget(hit) == Some(hit.target)
            && hit
                .item
                .is_none_or(|id| field(hit.node, if hit.mgr { 0x190 } else { 0x19c }) == Some(id))
            && self.generation == MANAGER_GENERATION.load(Ordering::Acquire)
    }
}
static VERIFIED: std::sync::Mutex<Option<Verification>> = std::sync::Mutex::new(None);
fn delivery(token: u64, p: ui::Position) -> bool {
    VERIFIED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|v| v.matches(token, p))
}
fn verified(screens: Option<Fallback>, hit: Hit) -> Option<(u64, ui::Region)> {
    let root = readback::top_bounds(widget(hit.root)?)?;
    let rect = bounds(if hit.item.is_some() {
        hit.row
    } else {
        hit.target
    })?;
    let generation = MANAGER_GENERATION.load(Ordering::Acquire);
    let token = target_token(hit, generation);
    let managers = managers(|ms| ms.0);
    let proof = Verification {
        token,
        generation,
        death: DEATH.load(Ordering::Acquire),
        screens,
        managers,
        key: dispatch_key(screens, managers)?,
        hit,
    };
    *VERIFIED.lock().unwrap_or_else(|e| e.into_inner()) = Some(proof);
    Some((token, ui::Region { root, rect }))
}
fn tick(screens: Option<Fallback>) {
    if !confirmed() {
        ui::confirm(ui::Mode::Unknown, 0);
        return;
    }
    let Some(key) = screen_key(screens) else {
        ui::cancel_menu();
        return;
    };
    let scope = SCREEN.with_borrow_mut(|s| s.refresh(key).0);
    ui::confirm(ui::Mode::Menu, scope);
    if let Some(w) = ui::take(ui::Mode::Menu, scope) {
        let (stage_root, best) = hit_at(screens, w.position);
        let token = best
            .filter(|&h| apply_at(screens, w.position, h, || ui::valid(w)))
            .and_then(|hit| verified(screens, hit));
        ui::placed_menu(w, stage_root, token);
    }
    // Wheel validates the actual dispatch and fit, but never calls apply_at.
    for _ in 0..8 {
        if !ui::service_wheel(
            ui::Mode::Menu,
            scope,
            |_| {
                let key = screen_key(screens)?;
                SCREEN
                    .with_borrow(|s| s.matches(scope, &key))
                    .then(|| dispatch_stage(&key))
                    .flatten()
            },
            |_, _| true,
        ) {
            break;
        }
    }
}
unsafe extern "win64" fn main_tick(r: *mut Regs) {
    MAIN.note();
    arm_main(unsafe { &mut *r }, EVENT_AFTER.load(Ordering::Acquire));
}
fn arm_main(r: &mut Regs, after: u64) {
    if after != 0 {
        EVENTS.with_borrow_mut(|v| v.push(ReturnFrame::Main(r.ret)));
        r.ret = after;
    }
}
unsafe extern "win64" fn fallback(r: *mut Regs) {
    arm_fallback(unsafe { &mut *r }, EVENT_AFTER.load(Ordering::Acquire));
}
fn arm_fallback(r: &mut Regs, after: u64) {
    if after != 0 {
        // Retail owns RCX/RDX until the loop has consumed its final element.
        let owner = MAIN.absent().then(|| Fallback::from_call(r)).flatten();
        EVENTS.with_borrow_mut(|v| v.push(ReturnFrame::Screens { ret: r.ret, owner }));
        r.ret = after;
    }
}
pub(super) fn install(base: usize) -> Result<&'static str, String> {
    let ret = group(
        "menu_focus",
        base,
        &[
            Site::Entry(UI_THREAD_UPDATE, &UI_THREAD_UPDATE_PROLOGUE, main_tick),
            Site::Entry(UI_SCREENS_LOOP, &UI_SCREENS_LOOP_PROLOGUE, fallback),
            Site::Entry(FOCUS_MGR_ON_EVENT, &FOCUS_MGR_ON_EVENT_PROLOGUE, on_event),
            Site::Entry(
                FOCUS_MGR_ON_ACTIVATE,
                &FOCUS_MGR_ON_ACTIVATE_PROLOGUE,
                activated,
            ),
            Site::Entry(
                FOCUS_MGR_ON_RESUME,
                &FOCUS_MGR_ON_RESUME_PROLOGUE,
                activated,
            ),
            Site::Entry(FOCUS_MGR_ON_INPUT, &FOCUS_MGR_ON_INPUT_PROLOGUE, seen),
            Site::Entry(FOCUS_MGR_DTOR, &FOCUS_MGR_DTOR_PROLOGUE, destroyed),
        ],
        &[
            (
                0x0583fe17,
                &[
                    0x8b, 0x48, 0x2c, 0x48, 0x8b, 0x50, 0x30, 0x84, 0xdb, 0x75, 0x15,
                ],
            ),
            (0x0583fe37, &[0xe8, 0xd4, 0xf4, 0xa7, 0xfc]),
            (
                FWUI_HOLDER_SCREEN,
                &[0x48, 0x83, 0xec, 0x28, 0xe8, 0xd7, 0xc0, 0xd0, 0x03],
            ),
            (
                FWUI_RESOLVE_TARGET,
                &[
                    0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x8d, 0x7c, 0x24, 0x20,
                ],
            ),
            (
                FWUI_CTRL_ACTIVE_CHILD,
                &[0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xce],
            ),
            (
                FWUI_MGR_ACTIVE_CHILD,
                &[0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xce],
            ),
            (FWUI_GET_BOUNDS, &FWUI_GET_BOUNDS_PROLOGUE),
            (FWUI_IS_FOCUSABLE_WIDGET, &FWUI_IS_FOCUSABLE_WIDGET_PROLOGUE),
            (FWUI_WIDGET_FOCUS_SLOT, &FWUI_WIDGET_FOCUS_SLOT_PROLOGUE),
            (
                FWUI_CTRL_SET_ACTIVE_CHILD,
                &FWUI_CTRL_SET_ACTIVE_CHILD_PROLOGUE,
            ),
            (
                FWUI_DYN_CONTAINER_WIDGET,
                &FWUI_DYN_CONTAINER_WIDGET_PROLOGUE,
            ),
            (FWUI_DYN_LIST_WIDGET, &FWUI_DYN_LIST_WIDGET_PROLOGUE),
            (FWUI_LIST_ITEM_ID0, &FWUI_LIST_ITEM_ID0_PROLOGUE),
            (FWUI_CTRL_PROCESS_FOCUS, &FWUI_CTRL_PROCESS_FOCUS_PROLOGUE),
            (FWUI_CTRL_SET_TARGET, &FWUI_CTRL_SET_TARGET_PROLOGUE),
            (FWUI_MGR_PROCESS_FOCUS, &FWUI_MGR_PROCESS_FOCUS_PROLOGUE),
            (FWUI_MGR_SET_TARGET, &FWUI_MGR_SET_TARGET_PROLOGUE),
        ],
        &[
            (FOCUS_MGR_VTABLE, 0x22bd6c0),
            (FOCUS_CTRL_VTABLE, 0x232f510),
            (FOCUS_MGR_COMP_VTABLE, 0x2a26fd0),
        ],
        Some(event_returned),
    )?;
    EVENT_AFTER.store(ret, Ordering::Release);
    BASE.store(base, Ordering::Release);
    ui::install_delivery_check(delivery);
    Ok("fwui focus")
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stage_rejects_margins_and_handles_expanded_roots() {
        // Both retail profiles retain a 3840x2160 UI root on wide outputs.
        for (stock_w, stock_h) in [(3840, 2160), (1920, 1080)] {
            for (ow, oh, left, right) in [
                (stock_w, stock_h, 0, stock_w),
                (2560, 1080, 320, 2240),
                (3440, 1440, 440, 3000),
                (5120, 1440, 1280, 3840),
            ] {
                let out = [ow, oh];
                let root = [12., 14., 3840., 2160.];
                let at = |x: i32| ui::stage([f64::from(x) / f64::from(ow), 0.5], out, root);
                assert!(at(left as i32 - 1).is_none());
                assert_eq!(at(left as i32), Some([12., 1094.]));
                assert!(at(right as i32 - 1).is_some());
                assert!(at(right as i32).is_none());
                assert_eq!(
                    ui::stage([0., 0.], out, [0., 0., ow as f32, oh as f32]),
                    Some([0., 0.])
                );
            }
        }
        let at = |y| ui::stage([0.5, y / 1200.], [1920, 1200], [0., 0., 3840., 2160.]);
        assert!(at(59.).is_none() && at(60.).is_some());
        assert!(at(1139.).is_some() && at(1140.).is_none());
    }
    #[test]
    fn higher_group_wins_even_over_a_smaller_lower_hit() {
        let mut visited = Vec::new();
        let hit = first_group(3, |i| {
            visited.push(i);
            if i == 0 { None } else { Some(i) }
        });
        assert_eq!(hit, Some(1));
        assert_eq!(visited, [0, 1]);
    }
    #[test]
    fn hidden_and_nonfocusable_nodes_do_not_shadow_nested_list_items() {
        let mut best = None;
        pick(&mut best, None, 0);
        pick(&mut best, area([0., 0., 10., 10.], [2., 2.]), 1);
        pick(&mut best, area([1., 1., 3., 3.], [2., 2.]), 2);
        assert_eq!(best, Some((9., 2)));
        assert!(area([0., 0., 1., 1.], [2., 2.]).is_none());
    }
    #[test]
    fn live_widget_walk_skips_hidden_subtrees_and_picks_nested_item() {
        // Aligned object storage; checked reads use the retail field offsets.
        let mut objects = Box::new([[0u64; 48]; 4]);
        let addr = objects.each_mut().map(|o| o.as_mut_ptr() as u64);
        let mut vt = [[0u64; 40]; 3];
        let b = vt.as_ptr() as usize - 0x6000000;
        for (v, kind) in vt.iter_mut().zip([0x2a2c600, 0x2a37460, 0x2a22410]) {
            v[3] = (b + kind) as u64;
        }
        FAKE.with_borrow_mut(|fs| fs.push((0, b)));
        for (i, &w) in addr.iter().enumerate() {
            assert!(store(w, 0, vt[i.min(2)].as_ptr() as u64));
            for k in [0x108, 0x10c] {
                assert!(store(w, k, 1f32));
            }
            assert!(store(w, 0xb4, 5f32));
            assert!(store(w, 0x153, 1u8));
            assert!(store(w, 0x155, 1u8));
            assert!(store(w, 0xb0, [100f32, 50., 2., 3.][i]));
        }
        let outer = [addr[1]];
        let inner = [addr[2], addr[3]];
        assert!(store(addr[0], 0x170, outer.as_ptr() as u64));
        assert!(store(addr[0], 0x16c, 1i32));
        assert!(store(addr[1], 0x170, inner.as_ptr() as u64));
        assert!(store(addr[1], 0x16c, 2i32));
        assert!(store(addr[1], 24, 1u64));
        assert!(store(addr[2], 0x148, 0x400u32));
        let walk = || {
            let mut b = None;
            widgets(
                addr[0],
                [1., 1.],
                Hit {
                    ancestors: [0; 6],
                    mgr: false,
                    root: 0,
                    node: 0,
                    owner: addr[0],
                    target: 0,
                    item: None,
                    row: 0,
                },
                true,
                0,
                &mut 32,
                &mut b,
            );
            b
        };
        let mut data_table = [0u64; 4];
        data_table[3] = (b + 0x2a37b80) as u64;
        let data = [data_table.as_ptr() as u64, 0, 0, 43];
        assert!(store(addr[3], 0xf8, data.as_ptr() as u64));
        let nested = walk().unwrap().1;
        assert_eq!(nested.item, Some(43));
        let token = target_token(nested, 0);
        assert_eq!(target_token(nested, 0), token);
        for changed in [
            Hit {
                target: addr[0],
                ..nested
            },
            Hit {
                row: addr[2],
                ..nested
            },
            Hit {
                item: Some(44),
                ..nested
            },
        ] {
            assert_ne!(target_token(changed, 0), target_token(nested, 0));
        }
        assert_eq!(nested.target, addr[1]);
        assert!(store(addr[1], 0, vt[0].as_ptr() as u64));
        assert!(walk().is_none());
        FAKE.with_borrow_mut(Vec::clear);
    }
    fn with_focus_nodes(test: impl Fn(Hit, u64, u64, &mut u64)) {
        extern "win64" fn noop(n: u64, _: *const HitTarget, _: u32) {
            assert!(store(n, 0x210, 1u8));
            if let Some(array) = field::<u64>(n, 0x208).filter(|&p| p != 0) {
                unsafe { drop(Box::from_raw(array as *mut u64)) };
                assert!(store(n, 0x208, 0u64));
            }
            // A setter may synchronously detach its still-readable component.
            if let Some(wrapper) = field::<u64>(n, 0x218).filter(|&w| w != 0) {
                assert!(store(wrapper, 0, 0u64));
            }
        }
        extern "win64" fn slot(_: u64, _: u64, _: *mut i32, _: *mut i32, _: *mut i32, _: *mut i32) {
        }
        let mut vt = [0u64; 92];
        let b = vt.as_ptr() as usize - 0x6000000;
        vt[3] = (b + 0x2a2fd50) as u64;
        vt[0x1b0 / 8] = (b + 0x76bfb0) as u64;
        vt[0x110 / 8] = (b + 0x4380) as u64;
        vt[0x118 / 8] = (b + 0x4380) as u64;
        vt[0x2d0 / 8] = vt[3];
        FAKE.with_borrow_mut(|fs| {
            fs.extend([
                (0, b),
                (FWUI_WIDGET_FOCUS_SLOT, slot as *const () as usize),
                (FWUI_CTRL_SET_TARGET, noop as *const () as usize),
                (FWUI_MGR_SET_TARGET, noop as *const () as usize),
            ])
        });
        let mut obj = [0u64; 640];
        let screen = obj.as_mut_ptr() as u64;
        let w = screen + 0x18;
        let mut top = [0u64; 64];
        let t = top.as_mut_ptr() as u64;
        assert!(store(t, 0, vt.as_ptr() as u64));
        assert!(store(t, 0x1e8, screen));
        assert!(store(w, 0x70, t));
        for p in [w, t] {
            for k in [0x153, 0x155] {
                assert!(store(p, k, 1u8));
            }
            for k in [0x108, 0x10c] {
                assert!(store(p, k, 1f32));
            }
            for k in [0xb0, 0xb4] {
                assert!(store(p, k, 100f32));
            }
        }
        let mut active = 0u64;
        let components = [&raw mut active as u64, 1];
        assert!(store(w, 0x78, components.as_ptr() as u64));
        assert!(store(w, 0, vt.as_ptr() as u64));
        assert!(store(w, 0x153, 1u8));
        assert!(store(w, 0x155, 1u8));
        let holder = [0u64, 0, w, 0, 1];
        let holder = holder.as_ptr() as u64;
        for mgr in [false, true] {
            assert!(store(components[0], 0, 0u64));
            let mut path = 0u64;
            let mut nodes = [[0u64; 68]; 2];
            let [root, node] = nodes.each_mut().map(|n| n.as_mut_ptr() as u64);
            let off = if mgr { 0x70 } else { 0x78 };
            for n in [root, node] {
                assert!(store(
                    n,
                    0,
                    (b + if mgr {
                        FOCUS_MGR_COMP_VTABLE
                    } else {
                        FOCUS_CTRL_VTABLE
                    }) as u64
                ));
                assert!(store(n, 0x30, holder));
                assert!(store(n, 0x48, holder));
                assert!(store(n, off, &raw mut path as u64));
                assert!(store(n, off + 8, 1u64));
            }
            let hit = Hit {
                ancestors: [0; 6],
                mgr,
                root: node,
                node,
                owner: w,
                target: w,
                item: None,
                row: 0,
            };
            test(hit, root, off, &mut path);
        }
        FAKE.with_borrow_mut(Vec::clear);
    }
    #[test]
    fn refused_setter_does_not_acknowledge_widget_or_inactive_list() {
        with_focus_nodes(|hit, root, off, path| {
            let Hit { node, mgr, .. } = hit;
            assert!(!apply(hit, || true));
            assert_eq!(field::<u8>(node, 0x210), Some(1));
            *path = 1;
            assert!(apply(hit, || true));
            std::hint::black_box(*path);
            let list = Hit {
                ancestors: [root, 0, 0, 0, 0, 0],
                root,
                item: Some(42),
                ..hit
            };
            assert!(store(node, off - 8, root));
            assert!(store(node, if mgr { 0x190 } else { 0x19c }, 42i32));
            assert!(!apply(list, || true));
            assert_eq!(field::<u8>(root, 0x210), Some(1));
            assert!(store(
                field::<u64>(field(hit.owner, 0x78).unwrap(), 0).unwrap(),
                0,
                node
            ));
            assert!(apply(list, || true));
            assert!(!apply(
                Hit {
                    target: field(hit.owner, 0x70).unwrap(),
                    ..list
                },
                || true
            ));
            *path = 0;
            std::hint::black_box(*path);
            assert!(!apply(list, || true));
        });
    }
    #[test]
    fn bad_leaf_ancestor_or_previous_branch_never_reaches_a_setter() {
        with_focus_nodes(|hit, root, off, path| {
            let n = hit.node;
            assert!(store(n, off, 1u64));
            assert!(!apply(hit, || true));
            assert_eq!(field::<u8>(n, 0x210), Some(0));
            assert!(store(n, off, path as *mut u64 as u64));
            let nested = Hit {
                ancestors: [root, 0, 0, 0, 0, 0],
                root,
                item: Some(42),
                ..hit
            };
            assert!(store(n, off - 8, root));
            assert!(store(root, off, 1u64));
            assert!(!apply(nested, || true));
            assert_eq!(field::<u8>(root, 0x210), Some(0));
            assert!(store(root, off, path as *mut u64 as u64));
            *path = 1;
            let mut old = [0u64; 68];
            let o = old.as_mut_ptr() as u64;
            for k in [0, 0x30, 0x48, off - 8, off + 8] {
                assert!(store(o, k, field::<u64>(n, k).unwrap()));
            }
            assert!(store(o, off, 1u64));
            assert!(store(root, off - 16, 2u16));
            assert!(store(
                field::<u64>(field(hit.owner, 0x78).unwrap(), 0).unwrap(),
                0,
                o
            ));
            assert!(!apply(nested, || true));
            assert_eq!(field::<u8>(root, 0x210), Some(0));
            // Valid path words, readable displaced node/owner, unreadable parent.
            assert!(store(o, off, path as *mut u64 as u64));
            let mut stale = [0u64; 48];
            let sw = stale.as_mut_ptr() as u64;
            for k in [0, 0x150] {
                assert!(store(sw, k, field::<u64>(hit.owner, k).unwrap()));
            }
            assert!(store(sw, 0x70, 1u64));
            let holder = [0u64, 0, sw];
            assert!(store(o, 0x30, holder.as_ptr() as u64));
            assert!(!apply(nested, || true));
            assert_eq!(field::<u8>(root, 0x210), Some(0));
            assert!(store(sw, 0x70, field::<u64>(hit.owner, 0x70).unwrap()));
            assert!(setter_paths(nested));
        });
    }
    #[test]
    fn checked_bounds_follow_parent_scale_and_grid_alignment() {
        with_focus_nodes(|hit, _, _, _| {
            let w = hit.owner;
            let top = field::<u64>(w, 0x70).unwrap();
            let vt = field::<u64>(top, 0).unwrap();
            let orig = field::<u64>(vt, 0x110).unwrap();
            let mut table = [0u64; 4];
            table[3] = (base() + 0x2a36a30) as u64;
            let data = [table.as_ptr() as u64, 0, 0, 0];
            assert!(store(vt, 0x110, (base() + 0x2a350e0) as u64));
            assert!(store(top, 0xe8, data.as_ptr() as u64));
            assert!(store(top, 0x108, 2f32));
            assert!(store(w, 0x60, 2u32));
            assert!(store(w, 0x30, 3f32));
            assert_eq!(bounds(w), Some([6., 0., 200., 100.]));
            assert!(store(vt, 0x110, orig));
            assert!(store(top, 0xe8, 0u64));
        });
    }
    #[test]
    fn screen_lookup_uses_the_copied_path_and_rejects_bad_bucket_links() {
        with_focus_nodes(|hit, _, off, path| {
            let screen = hit.owner - 0x18;
            *path = (2u64 << 32) | 1;
            assert!(store(hit.node, off + 8, 2u64));
            // Signed-byte Jenkins mix seeded with the last path word.
            let hash = 0x552b683fu32;
            let mut entry = [u64::from(hash) << 32 | 1, hit.owner, 0];
            let bucket = [entry.as_ptr() as u64];
            assert!(store(screen, 0x1338, 1u32));
            assert!(store(screen, 0x1330, bucket.as_ptr() as u64));
            assert_eq!(active_widget(hit), Some(hit.owner));
            entry[1] = 1;
            std::hint::black_box(&entry);
            assert!(!apply(hit, || true));
            assert_eq!(field::<u8>(hit.node, 0x210), Some(0));
            assert!(store(screen, 0x1330, 1u64));
            assert_eq!(active_widget(hit), None);
        });
    }
    #[test]
    fn partial_path_cannot_reach_leaf_or_ancestor_resolver() {
        with_focus_nodes(|hit, root, off, path| {
            *path = 1;
            let node = hit.node;
            let list = Hit {
                ancestors: [root, 0, 0, 0, 0, 0],
                root,
                item: Some(42),
                ..hit
            };
            assert!(store(node, off - 8, root));
            assert!(store(
                field::<u64>(field(hit.owner, 0x78).unwrap(), 0).unwrap(),
                0,
                node
            ));
            assert!(active_chain(list));
            let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
            unsafe {
                let mem = libc::mmap(
                    std::ptr::null_mut(),
                    2 * page,
                    libc::PROT_READ,
                    libc::MAP_ANONYMOUS | libc::MAP_PRIVATE,
                    -1,
                    0,
                );
                assert_ne!(mem, libc::MAP_FAILED);
                assert_eq!(libc::mprotect(mem, page, libc::PROT_NONE), 0);
                let split = mem.byte_add(page - 4) as u64;
                assert!(field::<u32>(split, 4).is_some());
                assert!(store(node, off + 8, 2u64));
                assert!(store(root, off + 8, 2u64));
                assert!(store(node, off, split));
                assert_eq!(active_widget(hit), None);
                assert!(store(root, off, split));
                assert!(!active_chain(list));
                libc::munmap(mem, 2 * page);
            }
        });
    }
    #[test]
    fn delivery_rereads_focused_item_on_the_same_live_row() {
        with_focus_nodes(|hit, _, _, path| {
            *path = 1;
            let original_table = field::<u64>(hit.owner, 0).unwrap();
            let mut list_table = [0u64; 92];
            list_table[3] = (base() + 0x2a37460) as u64;
            let mut row_storage = [0u64; 48];
            let row = row_storage.as_mut_ptr() as u64;
            for k in [0, 0x108, 0xb0, 0x150] {
                assert!(store(row, k, field::<u64>(hit.owner, k).unwrap()));
            }
            assert!(store(hit.owner, 0, list_table.as_ptr() as u64));
            let children = [row];
            assert!(store(hit.owner, 0x16c, 1i32));
            assert!(store(hit.owner, 0x170, children.as_ptr() as u64));
            assert!(store(hit.node, if hit.mgr { 0x198 } else { 0x1a8 }, 1u32));
            let wrapper = [hit.node, 0];
            let mut entry = [0u64; 8];
            let e = entry.as_mut_ptr() as u64;
            let entries = [e];
            let mut manager = [0u64; 13];
            let m = manager.as_mut_ptr() as u64;
            for (p, k, v) in [
                (m, 0, (base() + FOCUS_MGR_VTABLE) as u64),
                (m, 0x60, entries.as_ptr() as u64),
                (e, 0x20, wrapper.as_ptr() as u64),
            ] {
                assert!(store(p, k, v));
            }
            assert!(store(m, 0x5c, 1u32));
            assert!(store(e, 0x1c, 1u32));
            managers(|ms| ms.seen(m));
            let p = ui::Position {
                client: [50., 50.],
                norm: [0.5, 0.5],
                output: [100, 100],
            };
            let live = hit_at(None, p).1.unwrap();
            assert_eq!((live.item, live.row), (Some(0), row));
            let (token, _) = verified(None, live).unwrap();
            assert!(delivery(token, p));
            let mut other = manager;
            let m2 = other.as_mut_ptr() as u64;
            let before = screen_key(None).unwrap();
            unsafe { seen(&mut Regs { rcx: m, ..Regs::default() }) };
            assert!(delivery(token, p), "repeat observation invalidated delivery");
            unsafe { seen(&mut Regs { rcx: m2, ..Regs::default() }) };
            assert!(screen_key(None) != Some(before));
            assert!(!delivery(token, p), "new manager invalidates the acknowledged dispatch");
            let (new_token, _) = verified(None, live).unwrap();
            assert_ne!(token, new_token);
            assert!(!delivery(token, p));
            managers(|ms| ms.forget(m2));
            let (token, _) = verified(None, live).unwrap();
            assert!(delivery(token, p));
            assert!(store(hit.node, if hit.mgr { 0x190 } else { 0x19c }, 1i32));
            assert!(!delivery(token, p));
            *VERIFIED.lock().unwrap() = None;
            assert!(store(hit.owner, 0, original_table));
            assert!(store(hit.owner, 0x170, 0u64));
            assert!(store(hit.owner, 0x16c, 0i32));
            managers(|ms| ms.forget(m));
        });
    }
    #[test]
    fn setter_detaching_a_still_readable_node_refuses_ack() {
        with_focus_nodes(|hit, _, _, path| {
            let node = hit.node;
            *path = 1;
            let mut wrapper = [node, 0];
            let wa = wrapper.as_mut_ptr() as u64;
            let wrappers = [wa];
            let mut entry = [0u64; 8];
            let e = entry.as_mut_ptr() as u64;
            let mut manager = [0u64; 13];
            let m = manager.as_mut_ptr() as u64;
            let entries = [e];
            assert!(store(m, 0, (base() + FOCUS_MGR_VTABLE) as u64));
            assert!(store(m, 0x60, entries.as_ptr() as u64));
            assert!(store(m, 0x5c, 1u32));
            assert!(store(e, 0x30, wrappers.as_ptr() as u64));
            assert!(store(e, 0x2c, 1u32));
            let r = Regs {
                ret: (base() + 0x0583fe3c) as u64,
                rax: e,
                rcx: 1,
                rdx: wrappers.as_ptr() as u64,
                ..Regs::default()
            };
            assert!(Fallback::from_call(&r).is_none());
            managers(|ms| ms.seen(m));
            let screens = Some(Fallback::from_call(&r).unwrap());
            let pos = ui::Position {
                client: [50., 50.],
                norm: [0.5, 0.5],
                output: [100, 100],
            };
            let live = hit_at(screens, pos).1.unwrap();
            // Setter empties the owner's group, leaving *all* old wrappers live.
            assert!(store(node, 0x218, e + 0x2c));
            assert!(!apply_at(screens, pos, live, || true));
            assert_eq!(wrapper[0], node);
            assert_eq!(field::<u32>(e, 0x2c), Some(0));
            // Restore it, then detach only the node, not the array.
            assert!(store(e, 0x2c, 1u32));
            assert!(store(e, 0x30, wrappers.as_ptr() as u64));
            assert!(store(node, 0x218, wa));
            assert!(!apply_at(screens, pos, live, || true));
            assert_eq!(wrapper[0], 0);
            // The very same setter now frees the saved RDX allocation. Invoke
            // the entry/return protocol with a retail array read between them.
            assert!(store(wa, 0, node));
            let array = Box::into_raw(Box::new(wa)) as u64;
            assert!(store(node, 0x208, array));
            assert!(store(node, 0x218, e + 0x2c));
            assert!(store(e, 0x30, array));
            let mut r = Regs { rdx: array, ..r };
            arm_fallback(&mut r, 99);
            assert_eq!(r.ret, 99);
            assert_eq!(field::<u64>(node, 0x208), Some(array));
            assert_eq!(field::<u64>(r.rdx, 8 * (r.rcx - 1)), Some(wa));
            returned_with(&mut r.ret, |owner| {
                assert!(!apply_at(owner, pos, live, || true));
            });
            assert_eq!(field::<u64>(node, 0x208), Some(0));
            assert_eq!(r.ret, (base() + 0x0583fe3c) as u64);
            managers(|ms| ms.forget(m));
        });
    }
    #[test]
    fn nested_updates_wait_for_the_outer_retail_return() {
        let mut outer = Regs {
            ret: 42,
            ..Regs::default()
        };
        let mut inner = Regs {
            ret: 43,
            ..Regs::default()
        };
        arm_main(&mut outer, 99);
        arm_main(&mut inner, 99);
        assert_eq!((outer.ret, inner.ret), (99, 99));
        returned_with(&mut inner.ret, |_| {
            panic!("outer update still owns its arguments")
        });
        let mut called = false;
        returned_with(&mut outer.ret, |owner| {
            assert!(owner.is_none());
            called = true;
        });
        assert!(called);
        assert_eq!((outer.ret, inner.ret), (42, 43));
    }
    #[test]
    fn wheel_fit_needs_only_a_live_wrapper_and_its_root_geometry() {
        with_focus_nodes(|hit, _, off, _| {
            assert!(store(hit.node, off, 1u64)); // not a safe hover/setter path
            let key = [DispatchKey::Wrapper(0, 1, hit.node)];
            assert_eq!(dispatch_stage(&key), Some([0., 0., 100., 100.]));
            assert_eq!(field::<u8>(hit.node, 0x210), Some(0));
            assert_eq!(
                dispatch_stage(&[DispatchKey::Wrapper(0, 2, hit.node)]),
                None
            );
        });
    }
    #[test]
    fn callbacks_reject_widget_vtables_outside_the_mapped_title() {
        let mut slots = [0u64; 92];
        let vt = slots.as_mut_ptr() as u64;
        let base = vt - 0x6000000;
        let obj = [vt];
        let w = obj.as_ptr() as u64;
        assert!(!vmethod(base, w, 0x18));
        slots[3] = base + 0x1000;
        assert!(vmethod(base, w, 0x18));
        slots[0x2d0 / 8] = base + 0x6100000;
        assert!(!vmethod(base, w, 0x2d0));
        assert!(!vmethod(base - 0x1000000, w, 0x18));
        std::hint::black_box(slots);
    }
    #[test]
    fn a_recent_main_tick_suppresses_fallback_on_other_threads() {
        let clock = MainTick::default();
        std::thread::scope(|s| {
            s.spawn(|| clock.note()).join().unwrap();
            assert!(!clock.absent());
        });
    }
    #[test]
    fn retained_manager_changes_scope_when_top_entry_changes() {
        let mut manager = [0u64; 13];
        let m = manager.as_mut_ptr() as u64;
        let objects = [[0u64; 8]; 2];
        let mut entries = [objects[0].as_ptr() as u64];
        assert!(store(m, 0, (base() + FOCUS_MGR_VTABLE) as u64));
        assert!(store(m, 0x5c, 1u32));
        assert!(store(m, 0x60, entries.as_mut_ptr() as u64));
        managers(|ms| ms.seen(m));
        let mut scope = Scope::default();
        let first = scope.refresh(screen_key(None)).0;
        assert_eq!(scope.refresh(screen_key(None)), (first, false));
        entries[0] = objects[1].as_ptr() as u64;
        assert_ne!(scope.refresh(screen_key(None)).0, first);
        std::hint::black_box(entries);
        managers(|ms| ms.forget(m));
    }
    #[test]
    fn reused_entry_changes_scope_for_group_root_and_depth() {
        let mut manager = [0u64; 13];
        let mut entry = [0u64; 8];
        let (m, e) = (manager.as_mut_ptr() as u64, entry.as_mut_ptr() as u64);
        let entries = [e, e];
        let (a, mut b) = ([77u64, 0], [77u64, 0]);
        assert!(store(m, 0, (base() + FOCUS_MGR_VTABLE) as u64));
        assert!(store(m, 0x5c, 1u32));
        assert!(store(m, 0x60, entries.as_ptr() as u64));
        assert!(store(e, 0x1c, 1u32));
        assert!(store(e, 0x20, a.as_ptr() as u64));
        managers(|ms| ms.seen(m));
        let mut scope = Scope::default();
        let mut changed = || scope.refresh(screen_key(None)).1;
        assert!(changed());
        assert!(!changed());
        assert!(store(e, 0x20, b.as_mut_ptr() as u64));
        assert!(changed());
        b[0] = 88;
        std::hint::black_box(&b);
        assert!(changed());
        assert!(store(m, 0x5c, 2u32));
        assert!(changed());
        managers(|ms| ms.forget(m));
    }
    #[test]
    fn forwarded_input_keeps_the_wheel_session_until_dispatch_changes() {
        // Isolate the real mailbox and installed after-stub slot.
        const TEST: &str = "hooks::menuhook::tests::forwarded_input_keeps_the_wheel_session_until_dispatch_changes";
        if std::env::var_os("N64_TEST_EVENT_RETURN").is_none() {
            assert!(
                std::process::Command::new(std::env::current_exe().unwrap())
                    .args([TEST, "--exact"])
                    .env("N64_TEST_EVENT_RETURN", "1")
                    .status()
                    .unwrap()
                    .success()
            );
            return;
        }
        let mut manager = [0u64; 13];
        let m = manager.as_mut_ptr() as u64;
        let entry = [0u64; 8];
        let entries = [entry.as_ptr() as u64];
        assert!(store(m, 0, (base() + FOCUS_MGR_VTABLE) as u64));
        assert!(store(m, 0x60, entries.as_ptr() as u64));
        assert!(store(m, 0x5c, 1u32));
        EVENT_AFTER.store(99, Ordering::Release);
        ui::confirm(ui::Mode::Menu, 77);
        let session = ui::session().unwrap();
        let p = ui::Position {
            client: [5., 5.],
            norm: [0.5, 0.5],
            output: [10, 10],
        };
        ui::motion(session, Some(p));
        ui::scroll_at(session, p, -3);
        let w = ui::take(ui::Mode::Menu, 77).unwrap();
        ui::placed_menu(w, Some([0., 0., 10., 10.]), None);
        let mut regs = Regs {
            rcx: m,
            ret: 42,
            ..Regs::default()
        };
        for changed in [false, true] {
            unsafe {
                on_event(&mut regs);
                seen(&mut regs);
            }
            assert_eq!(regs.ret, 99);
            if changed {
                assert!(store(m, 0x5c, 0u32));
            }
            unsafe { event_returned(0, &mut regs.ret) };
            assert_eq!(regs.ret, 42);
            assert_eq!(ui::session() == Some(session), !changed);
            if !changed {
                assert!(ui::service_wheel(
                    ui::Mode::Menu,
                    77,
                    |_| Some([0., 0., 10., 10.]),
                    |w, _| w.steps == -3
                ));
                // No new axis event or motion. Published pulses still need a
                // stage probe; changing that fit cancels the entire series.
                let mut probed = false;
                assert!(!ui::service_wheel(ui::Mode::Menu, 77, |_| {
                    probed = true;
                    Some([0., 0., 5., 10.])
                }, |_, _| unreachable!()));
                assert!(probed);
                assert!(!ui::service_wheel(ui::Mode::Menu, 77, |_| unreachable!(), |_, _| unreachable!()));
                ui::scroll_at(session, p, 1);
            } else {
                assert!(!ui::service_wheel(
                    ui::Mode::Menu,
                    77,
                    |_| Some([0., 0., 10., 10.]),
                    |_, _| true
                ));
            }
        }
        // Fallback caller: OnEvent pushes the entry, then runs the screens loop.
        ui::confirm(ui::Mode::Menu, 77);
        let old = ui::session().unwrap();
        unsafe { on_event(&mut regs) };
        assert!(store(m, 0x5c, 1u32));
        let mut nested = Regs { rcx: m, ret: 15, ..Regs::default() };
        unsafe { on_event(&mut nested) };
        EVENTS.with_borrow_mut(|v| v.push(ReturnFrame::Screens {
            ret: 16,
            owner: Some(Fallback { manager: m, depth: 1, entry: entries[0] }),
        }));
        let mut ret = 0;
        returned_with(&mut ret, |_| panic!("screens returned inside OnEvent"));
        assert_eq!(ret, 16);
        returned_with(&mut nested.ret, |_| panic!("outer OnEvent still active"));
        assert_eq!(nested.ret, 15);
        assert_eq!(ui::session(), Some(old));
        returned_with(&mut regs.ret, |owner| {
            assert!(ui::session().is_none(), "old dispatch not revoked");
            assert!(owner.unwrap().current().is_some());
            ui::confirm(ui::Mode::Menu, 98);
        });
        assert_eq!(regs.ret, 42);
        assert!(ui::session().is_some_and(|s| s != old));
    }
    #[test]
    fn destroyed_manager_is_not_revisited() {
        let mut m = Managers::default();
        m.seen(16);
        m.seen(32);
        m.forget(16);
        assert!(!m.0.contains(&16));
        assert!(m.0.contains(&32));
        assert_eq!(field::<u64>(1, 0), None);
    }
}
