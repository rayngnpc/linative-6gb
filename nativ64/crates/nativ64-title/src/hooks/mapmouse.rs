//! The map's own free cursor, pan and pivot zoom. Lifetime and helper layout
//! follow local larp's mapmouse. There are no blip/reticle rendering patches.
use super::checked_ui::{Scope, Site, field, group, store, visible};
use nativ64::{gameinput::menumouse as ui, image_patch::Regs};
use std::{
    cell::RefCell,
    sync::atomic::{AtomicU64, AtomicUsize, Ordering},
};
const MAP_MGR: usize = 0x074f_c260;
const MAP_INPUT_HANDLER_VTABLE: usize = 0x061b_ae50;
const MAP_UPDATE_ENTRY: usize = 0x0232_2ea0;
const MAP_UPDATE_PROLOGUE: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54];
const MAP_BIND_INPUT: usize = 0x0232_3df0;
const MAP_BIND_PROLOGUE: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x40];
const MAP_UNBIND_INPUT: usize = 0x0232_2a20;
const MAP_UNBIND_PROLOGUE: [u8; 5] = [0x56, 0x48, 0x83, 0xec, 0x20];
const MAP_UNBIND_CHECK: [u8; 10] = [0x56, 0x48, 0x83, 0xec, 0x20, 0x48, 0x83, 0x79, 0x48, 0x00];
const MAP_DTOR_ENTRY: usize = 0x0232_2dc0;
const MAP_DTOR_PROLOGUE: [u8; 6] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x28];
const MAP_GET_CAM_SITE: usize = 0x0232_2ec3;
const MAP_GET_CAM_TARGET: usize = 0x0232_4020;
const MAP_CENTER_CURSOR_SITE: usize = 0x0232_3392;
const MAP_ADD_TARGET_DELTA: usize = 0x022d_aac0;
const MAP_ADD_TARGET_DELTA_PROLOGUE: [u8; 5] = [0x56, 0x48, 0x83, 0xec, 0x60];
const MAP_ZOOM_STEP_PIVOT: usize = 0x022d_af20;
const MAP_ZOOM_STEP_PIVOT_PROLOGUE: [u8; 12] = [
    0x48, 0x83, 0xec, 0x28, 0x48, 0x83, 0xb9, 0xc0, 0x01, 0x00, 0x00, 0x00,
];
const MAP_SCREEN_NORM_TO_WORLD: usize = 0x022d_a8c0;
const MAP_SCREEN_NORM_TO_WORLD_PROLOGUE: [u8; 8] = [0x56, 0x48, 0x83, 0xec, 0x30, 0x48, 0x89, 0xce];
const MAP_SET_INTERIOR_MODE: usize = 0x022d_a980;
const MAP_SET_INTERIOR_MODE_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48];
const MAP_ON_DRAG_POST: usize = 0x022c_9be0;
const MAP_ON_DRAG_POST_PROLOGUE: [u8; 8] = [0x56, 0x48, 0x83, 0xec, 0x40, 0xc4, 0xe2, 0x79];
const MAP_SET_CURSOR_NORM: usize = 0x0232_46d0;
const MAP_SET_CURSOR_NORM_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x50, 0xc5];
const MAP_INIT_CURSOR: usize = 0x0232_4060;
const MAP_INIT_CURSOR_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x48, 0x48, 0x89];
const MAP_SET_CURSOR_ACTIVE: usize = 0x0232_40c0;
const MAP_SET_CURSOR_ACTIVE_PROLOGUE: [u8; 8] = [0x48, 0x81, 0xc1, 0x59, 0x01, 0x00, 0x00, 0x45];
const MAP_MARK_PANNED: usize = 0x0232_4120;
const MAP_MARK_PANNED_PROLOGUE: [u8; 8] = [0x38, 0x91, 0x5b, 0x01, 0x00, 0x00, 0x75, 0x01];
const MAP_MGR_RESET_IDLE: usize = 0x022d_dfc0;
const MAP_MGR_RESET_IDLE_PROLOGUE: [u8; 8] = [0xc7, 0x81, 0xb8, 0x04, 0x00, 0x00, 0x00, 0x00];
static BASE: AtomicUsize = AtomicUsize::new(0);
static AFTER: AtomicU64 = AtomicU64::new(0);
#[derive(Default)]
struct Frame {
    handler: u64,
    view: Scope<(u64, u64, [u32; 2])>,
    recenter: Option<[f32; 2]>,
    work: Option<ui::Work>,
}
impl Frame {
    fn begin(&mut self, h: u64) {
        if self.handler == h && h != 0 {
            return;
        }
        self.view = Scope::default();
        self.handler = h;
        self.recenter = None;
        self.work = None;
    }
    fn camera(&mut self, cam: u64, ctx: u64, extent: [f32; 2]) -> u64 {
        let (serial, changed) = self.view.refresh((cam, ctx, extent.map(f32::to_bits)));
        if changed {
            self.work = None;
            self.recenter = None;
        }
        serial
    }
    fn norm(&self, h: u64) -> Option<[f32; 2]> {
        (self.handler == h).then_some(self.recenter).flatten()
    }
}
thread_local! {static FRAME:RefCell<Frame>=Default::default(); static RETURNS:RefCell<Vec<(u64,u64)>>=const{RefCell::new(Vec::new())};}
fn base() -> usize {
    BASE.load(Ordering::Acquire)
}
macro_rules! helper {
    ($r:ident,$ty:ty) => {
        unsafe { std::mem::transmute::<usize, $ty>(base() + $r) }
    };
}
#[repr(C, align(16))]
struct V([f32; 4]);
fn vec4([x, y]: [f32; 2]) -> V {
    V([x, y, 0., 0.])
}
fn bound(h: u64) -> bool {
    field(h, 0) == Some((base() + MAP_INPUT_HANDLER_VTABLE) as u64)
        && field::<u8>(h, 0x3c).is_some_and(|v| v != 0)
        && field(h, 0x48).and_then(|b| field::<u64>(b, 0)).is_some()
}
unsafe extern "win64" fn update(r: *mut Regs) {
    let h = unsafe { (*r).rcx };
    let next = if bound(h) { h } else { 0 };
    if FRAME.with_borrow_mut(|f| {
        let old = f.handler;
        f.begin(next);
        old != next
    }) {
        ui::cancel();
    }
}
unsafe extern "win64" fn binding(_: *mut Regs) {
    FRAME.with_borrow_mut(|f| f.begin(0));
    ui::cancel();
}
unsafe extern "win64" fn closed(_: *mut Regs) {
    FRAME.with_borrow_mut(|f| f.begin(0));
    ui::cancel();
}
unsafe extern "win64" fn getter(r: *mut Regs) {
    let r = unsafe { &mut *r };
    let h = FRAME.with_borrow(|f| f.handler);
    if h != 0 && field(h, 0x30) == Some(r.rcx) {
        RETURNS.with_borrow_mut(|v| v.push((r.ret, h)));
        r.ret = AFTER.load(Ordering::Acquire);
    }
}
unsafe extern "win64" fn recenter(r: *mut Regs) {
    let r = unsafe { &*r };
    let pending = FRAME.with_borrow(|f| f.norm(r.rcx).zip(f.work));
    if let Some((n, w)) = pending
        && ui::valid(w)
    {
        store(
            r.rdx,
            0,
            u64::from(n[0].to_bits()) | (u64::from(n[1].to_bits()) << 32),
        );
    }
}
fn viewport(p: ui::Position, view: [f32; 2]) -> Option<[f32; 2]> {
    if !view
        .iter()
        .all(|v| v.is_finite() && (1.0..=32768.).contains(v))
    {
        return None;
    }
    let v = ui::stage(p.norm, p.output, [0., 0., view[0], view[1]])?;
    Some([v[0] / view[0], v[1] / view[1]])
}
#[derive(Debug, PartialEq)]
enum Zoom {
    None,
    Exit,
    Pivot(f32, [f32; 2]),
}
fn zoom_pivot(request: Option<(ui::Position, i32)>, view: [f32; 2]) -> Option<(i32, [f32; 2])> {
    let (at, steps) = request?;
    Some((steps, viewport(at, view)?))
}
fn zoom(n: i32, interior: bool, locked: Option<bool>, p: [f32; 2]) -> Zoom {
    if n == 0 {
        Zoom::None
    } else if !interior {
        Zoom::Pivot(1.24f32.powi(n.clamp(-8, 8)), p)
    } else if n < 0 && locked == Some(false) {
        Zoom::Exit
    } else {
        Zoom::None
    }
}
fn fallback([dx, dy]: [f32; 2], heading: f32, zoom: f32) -> [f32; 2] {
    let (s, c) = heading.to_radians().sin_cos();
    let scale = 2.5 / if zoom > 0.05 { zoom } else { 1. };
    [(-dx * c + dy * s) * scale, (dy * c + dx * s) * scale]
}
fn ray_delta(a: [f32; 2], b: [f32; 2]) -> Option<[f32; 2]> {
    let d = [a[0] - b[0], a[1] - b[1]];
    let len = d[0].hypot(d[1]);
    (len > 0. && len <= 8000.).then_some(d)
}
fn pan(
    ctx: u64,
    cam: u64,
    from: ui::Position,
    to: ui::Position,
    view: [f32; 2],
) -> Option<[f32; 2]> {
    let (mut a, mut b) = (viewport(from, view)?, viewport(to, view)?);
    if [a, b]
        .iter()
        .any(|p| !(0.02..=0.98).contains(&p[0]) || !(0.12..=0.98).contains(&p[1]))
    {
        let dx = (b[0] - a[0]).clamp(-0.8, 0.8);
        let dy = (b[1] - a[1]).clamp(-0.7, 0.7);
        a = [0.5 - dx / 2., 0.5 - dy / 2.];
        b = [0.5 + dx / 2., 0.5 + dy / 2.];
    }
    let z = field::<f32>(cam, 0x308)?;
    let ray = |n| {
        let mut v = V([f32::NAN; 4]);
        let ok = helper!(
            MAP_SCREEN_NORM_TO_WORLD,
            extern "win64" fn(u64, *const V, f32, *mut V) -> u8
        )(ctx, &vec4(n), z, &mut v);
        (ok != 0).then_some([v.0[0], v.0[1]])
    };
    let world = if z.is_finite() {
        ray(a).zip(ray(b)).and_then(|(a, b)| ray_delta(a, b))
    } else {
        None
    };
    world
        .or_else(|| {
            Some(fallback(
                [
                    (to.client[0] - from.client[0]) as f32,
                    (to.client[1] - from.client[1]) as f32,
                ],
                field(cam, 0x238)?,
                field(cam, 0x314)?,
            ))
        })
        .filter(|v| v.iter().all(|n| n.is_finite()))
}
fn apply(cam: u64, h: u64, ctx: u64, view: [f32; 2], w: ui::Work) -> bool {
    let Some(n) = viewport(w.position, view) else {
        return false;
    };
    let live = || {
        ui::valid(w)
            && FRAME.with_borrow(|f| f.handler == h)
            && bound(h)
            && field(cam, 0x1c0) == Some(ctx)
    };
    if !live() {
        return false;
    }
    if field::<u8>(h, 0x159) == Some(0) {
        helper!(MAP_INIT_CURSOR, extern "win64" fn(u64))(h);
        if !live() {
            return false;
        }
    }
    if !store(cam, 0x48b, 2u8) {
        return false;
    }
    helper!(MAP_SET_CURSOR_NORM, extern "win64" fn(u64, *const [f32; 2]))(h, &n);
    if !live() {
        return false;
    }
    helper!(MAP_SET_CURSOR_ACTIVE, extern "win64" fn(u64, u8))(h, 1);
    FRAME.with_borrow_mut(|f| {
        f.recenter = Some(n);
        f.work = Some(w);
    });
    if w.drag.is_none() {
        return true;
    }
    if !live() {
        return false;
    }
    if field::<u32>(cam, 0x350).is_some_and(|n| n != 0) {
        store(cam, 0x350, 0u32);
        store(cam, 0x478, 0u32);
    }
    let mut changed = false;
    if let Some([a, b]) = w.drag
        && let Some(d) = pan(ctx, cam, a, b, view)
    {
        changed =
            helper!(MAP_ADD_TARGET_DELTA, extern "win64" fn(u64, *const V) -> u8)(cam, &vec4(d))
                != 0;
    }
    if !live() {
        return false;
    }
    let mgr = field::<u64>(base() as u64, MAP_MGR as u64);
    if changed {
        post_pan(cam, h, mgr, live)
    }
    true
}
fn post_pan(cam: u64, h: u64, mgr: Option<u64>, live: impl Fn() -> bool) {
    if live() {
        helper!(MAP_ON_DRAG_POST, extern "win64" fn(u64))(cam);
        if live() {
            if let Some(m) = mgr.filter(|m| field::<u32>(*m, 0x4b8).is_some()) {
                helper!(MAP_MGR_RESET_IDLE, extern "win64" fn(u64))(m);
            }
            helper!(MAP_MARK_PANNED, extern "win64" fn(u64, u8))(h, 1);
        }
    }
}
fn apply_zoom(
    cam: u64,
    h: u64,
    ctx: u64,
    view: [f32; 2],
    w: ui::WheelWork,
    root: [f32; 4],
) -> bool {
    let live = || {
        ui::wheel_valid(w, root)
            && FRAME.with_borrow(|f| f.handler == h)
            && bound(h)
            && field(cam, 0x1c0) == Some(ctx)
            && field(ctx, 0x19a44) == Some(view[0])
            && field(ctx, 0x19a48) == Some(view[1])
    };
    let Some((steps, pivot)) = zoom_pivot(Some((w.pivot, w.steps)), view) else {
        return false;
    };
    let mgr = field::<u64>(base() as u64, MAP_MGR as u64);
    let locked = mgr.and_then(|m| field::<u8>(m, 0x486)).map(|v| v != 0);
    let Some(interior) = field::<u8>(cam, 0x3cc) else {
        return false;
    };
    if !live() {
        return false;
    }
    let action = zoom(steps, interior != 0, locked, pivot);
    if action == Zoom::None {
        // A valid interior consumes an inapplicable direction as a no-op;
        // do not strand the subsequent exit notch behind it.
        return locked.is_some();
    }
    if field::<u32>(cam, 0x350).is_some_and(|n| n != 0) {
        store(cam, 0x350, 0u32);
        store(cam, 0x478, 0u32);
    }
    match action {
        Zoom::None => return false,
        Zoom::Exit => helper!(MAP_SET_INTERIOR_MODE, extern "win64" fn(u64, u8, u8))(cam, 0, 1),
        Zoom::Pivot(f, p) => {
            if helper!(
                MAP_ZOOM_STEP_PIVOT,
                extern "win64" fn(u64, f32, *const V) -> u8
            )(cam, f, &vec4(p))
                == 0
            {
                // Context was live and the step ran. Zero means the clamped
                // zoom did not change enough to need post-pan, not "retry".
                return true;
            }
        }
    }
    post_pan(cam, h, mgr, live);
    true
}
unsafe extern "win64" fn returned(cam: u64, slot: *mut u64) {
    let Some((ret, h)) = RETURNS.with_borrow_mut(Vec::pop) else {
        std::process::abort()
    };
    unsafe { *slot = ret };
    if !FRAME.with_borrow(|f| f.handler == h)
        || !bound(h)
        || cam & 15 != 0
        || !visible(cam)
        || field::<u32>(cam, 0x450) != Some(0)
    {
        ui::cancel();
        return;
    }
    // The title's normalized ray helper (0x2a7d660) multiplies by this live
    // viewport extent, not the HUD or Scaleform stage size.
    let Some(ctx) = field(cam, 0x1c0) else {
        ui::cancel();
        return;
    };
    let (Some(x), Some(y)) = (field::<f32>(ctx, 0x19a44), field::<f32>(ctx, 0x19a48)) else {
        ui::cancel();
        return;
    };
    if ![x, y].iter().all(|v| (1.0..=32768.).contains(v)) {
        ui::cancel();
        return;
    }
    let scope = FRAME.with_borrow_mut(|f| f.camera(cam, ctx, [x, y]));
    ui::confirm(ui::Mode::Map, scope);
    if let Some(w) = ui::take(ui::Mode::Map, scope) {
        let ok = apply(cam, h, ctx, [x, y], w);
        let outside = viewport(w.position, [x, y]).is_none();
        ui::placed_map(w, (outside || ok).then_some([0., 0., x, y]), ok);
    }
    ui::service_wheel(
        ui::Mode::Map,
        scope,
        |_| Some([0., 0., x, y]),
        |w, root| apply_zoom(cam, h, ctx, [x, y], w, root),
    );
}
pub(super) fn install(base: usize) -> Result<&'static str, String> {
    let ret = group(
        "map_input",
        base,
        &[
            Site::Entry(MAP_UPDATE_ENTRY, &MAP_UPDATE_PROLOGUE, update),
            Site::Entry(MAP_BIND_INPUT, &MAP_BIND_PROLOGUE, binding),
            Site::Entry(MAP_UNBIND_INPUT, &MAP_UNBIND_PROLOGUE, closed),
            Site::Entry(MAP_DTOR_ENTRY, &MAP_DTOR_PROLOGUE, closed),
            Site::Call(MAP_GET_CAM_SITE, MAP_GET_CAM_TARGET, getter),
            Site::Call(MAP_CENTER_CURSOR_SITE, MAP_SET_CURSOR_NORM, recenter),
        ],
        &[
            (MAP_UNBIND_INPUT, &MAP_UNBIND_CHECK),
            (MAP_GET_CAM_TARGET, &[0x56, 0x57, 0x48, 0x83, 0xec, 0x28]),
            (
                0x02a7d664,
                &[0xc5, 0xfb, 0x10, 0x81, 0x44, 0x9a, 0x01, 0x00],
            ),
            (MAP_ADD_TARGET_DELTA, &MAP_ADD_TARGET_DELTA_PROLOGUE),
            (MAP_ZOOM_STEP_PIVOT, &MAP_ZOOM_STEP_PIVOT_PROLOGUE),
            (MAP_SCREEN_NORM_TO_WORLD, &MAP_SCREEN_NORM_TO_WORLD_PROLOGUE),
            (MAP_SET_INTERIOR_MODE, &MAP_SET_INTERIOR_MODE_PROLOGUE),
            (MAP_ON_DRAG_POST, &MAP_ON_DRAG_POST_PROLOGUE),
            (MAP_SET_CURSOR_NORM, &MAP_SET_CURSOR_NORM_PROLOGUE),
            (MAP_INIT_CURSOR, &MAP_INIT_CURSOR_PROLOGUE),
            (MAP_SET_CURSOR_ACTIVE, &MAP_SET_CURSOR_ACTIVE_PROLOGUE),
            (MAP_MARK_PANNED, &MAP_MARK_PANNED_PROLOGUE),
            (MAP_MGR_RESET_IDLE, &MAP_MGR_RESET_IDLE_PROLOGUE),
        ],
        &[(MAP_INPUT_HANDLER_VTABLE, MAP_DTOR_ENTRY)],
        Some(returned),
    )?;
    AFTER.store(ret, Ordering::Release);
    BASE.store(base, Ordering::Release);
    Ok("map camera return and free cursor")
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn zoom_uses_the_wheel_position_in_the_live_viewport() {
        let at = |x| ui::Position {
            client: [x, 720.],
            norm: [x / 3440., 0.5],
            output: [3440, 1440],
        };
        let view = [2560., 1440.];
        assert_eq!(zoom_pivot(Some((at(100.), 1)), view), None);
        assert_eq!(
            zoom_pivot(Some((at(1080.), 1)), view),
            Some((1, [0.25, 0.5]))
        );
    }
    #[test]
    fn viewport_is_not_the_menu_stage() {
        for w in [2560, 3440, 5120] {
            let h = if w == 2560 { 1080 } else { 1440 };
            let p = ui::Position {
                client: [0., 0.],
                norm: [0.02, 0.5],
                output: [w, h],
            };
            let view = [w as f32, h as f32];
            assert!((viewport(p, view).unwrap()[0] - 0.02).abs() < 0.00001);
            assert!(viewport(p, [3840., 2160.]).is_none());
        }
    }
    #[test]
    fn wheel_pivots_at_pointer_or_exits_unlocked_interior() {
        let p = [0.1, 0.7];
        assert_eq!(zoom(-1, true, Some(false), p), Zoom::Exit);
        assert_eq!(zoom(-1, true, None, p), Zoom::None);
        assert_eq!(zoom(-1, true, Some(true), p), Zoom::None);
        assert_eq!(zoom(2, false, None, p), Zoom::Pivot(1.24f32.powi(2), p));
    }
    #[test]
    fn heading_fallback_and_raycast_delta() {
        assert_eq!(fallback([2., 3.], 0., 2.5), [-2., 3.]);
        assert_eq!(ray_delta([3., 5.], [5., 7.]), Some([-2., -2.]));
        assert!(ray_delta([1e10, 0.], [0., 0.]).is_none());
    }
    #[test]
    fn stationary_lease_survives_refresh_but_not_handler_change() {
        let mut f = Frame::default();
        f.begin(7);
        f.recenter = Some([0.3, 0.7]);
        assert!(f.norm(8).is_none());
        assert_eq!(f.norm(7), Some([0.3, 0.7]));
        f.begin(7);
        assert_eq!(f.norm(7), Some([0.3, 0.7]));
        f.begin(8);
        assert!(f.norm(8).is_none());
    }
    #[test]
    fn changed_camera_context_or_extent_drops_stationary_placement() {
        let mut f = Frame::default();
        f.begin(7);
        let mut key = f.camera(10, 20, [2560., 1440.]);
        for (c, v, size) in [
            (11, 20, [2560., 1440.]),
            (11, 21, [2560., 1440.]),
            (11, 21, [3440., 1440.]),
        ] {
            f.recenter = Some([0.3, 0.7]);
            let next = f.camera(c, v, size);
            assert_ne!(key, next);
            key = next;
            assert_eq!(f.norm(7), None);
            assert_eq!(f.camera(c, v, size), key);
        }
    }
    #[test]
    fn clamped_zoom_consumes_the_head_before_reverse_zoom() {
        // Isolate the mailbox and point the one retail zoom helper at a clamp stub.
        const TEST: &str =
            "hooks::mapmouse::tests::clamped_zoom_consumes_the_head_before_reverse_zoom";
        if std::env::var_os("N64_TEST_CLAMP").is_none() {
            assert!(
                std::process::Command::new(std::env::current_exe().unwrap())
                    .args([TEST, "--exact"])
                    .env("N64_TEST_CLAMP", "1")
                    .status()
                    .unwrap()
                    .success()
            );
            return;
        }
        extern "win64" fn clamp(_: u64, _: f32, _: *const V) -> u8 {
            0
        }
        BASE.store(
            clamp as *const () as usize - MAP_ZOOM_STEP_PIVOT,
            Ordering::Release,
        );
        let mut handler = [0u64; 48];
        let mut camera = [0u64; 160];
        let mut context = vec![0u64; 0x1ac00 / 8];
        let (h, cam, ctx) = (
            handler.as_mut_ptr() as u64,
            camera.as_mut_ptr() as u64,
            context.as_mut_ptr() as u64,
        );
        let holder = [cam];
        assert!(store(h, 0, (base() + MAP_INPUT_HANDLER_VTABLE) as u64));
        assert!(store(h, 0x3c, 1u8));
        assert!(store(h, 0x48, holder.as_ptr() as u64));
        assert!(store(cam, 0x1c0, ctx));
        assert!(store(ctx, 0x19a44, 100f32));
        assert!(store(ctx, 0x19a48, 100f32));
        FRAME.with_borrow_mut(|f| f.begin(h));
        ui::confirm(ui::Mode::Map, 1);
        let key = ui::session().unwrap();
        let p = ui::Position {
            client: [50., 50.],
            norm: [0.5, 0.5],
            output: [100, 100],
        };
        ui::motion(key, Some(p));
        ui::scroll_at(key, p, 1);
        ui::scroll_at(key, p, -1);
        for expected in [1, -1] {
            assert!(ui::service_wheel(
                ui::Mode::Map,
                1,
                |_| Some([0., 0., 100., 100.]),
                |w, root| {
                    assert_eq!(w.steps, expected);
                    apply_zoom(cam, h, ctx, [100., 100.], w, root)
                }
            ));
        }
    }
    #[test]
    fn map_lifetime_refresh_does_not_depend_on_look_pull() {
        #[repr(align(16))]
        struct Camera([u64; 160]);
        let mut handler = [0u64; 48];
        let mut camera = Camera([0; 160]);
        let mut ctx = vec![0u64; 0x1ac00 / 8];
        let (h, c, ctx) = (
            handler.as_mut_ptr() as u64,
            camera.0.as_mut_ptr() as u64,
            ctx.as_mut_ptr() as u64,
        );
        let table = 0u64;
        let holder = [0u64, 0, c];
        let holder = holder.as_ptr() as u64;
        assert!(store(h, 0, (base() + MAP_INPUT_HANDLER_VTABLE) as u64));
        assert!(store(h, 0x3c, 1u8));
        assert!(store(h, 0x48, holder));
        assert!(store(h, 0x30, holder));
        assert!(store(c, 0, &raw const table as u64));
        assert!(store(c, 0x153, 1u8));
        assert!(store(c, 0x155, 1u8));
        assert!(store(c, 0x1c0, ctx));
        assert!(store(ctx, 0x19a44, 5120f32));
        assert!(store(ctx, 0x19a48, 1440f32));
        ui::cancel();
        let mut r = Regs {
            rcx: h,
            ..Regs::default()
        };
        unsafe { update(&mut r) };
        r.rcx = holder;
        r.ret = 0x100001234;
        unsafe { getter(&mut r) };
        let mut continuation = 0;
        unsafe { returned(c, &mut continuation) };
        assert_eq!(continuation, 0x100001234);
        let s = ui::session().expect("the camera return confirmed the map");
        ui::confirm(ui::Mode::Menu, 0);
        assert_eq!(ui::session(), Some(s));
        r.rcx = h;
        unsafe { closed(&mut r) };
        assert!(ui::session().is_none());
    }
}
