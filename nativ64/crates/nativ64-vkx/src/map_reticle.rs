//! The pause map's cursor reticle with the HUD at the screen edges.
//!
//! With `hud_edges` the interface plane takes the display's shape at 4K height (5160x2160 at
//! 3440x1440), and the map's 16:9 Scaleform stage is shown centred in it (NoBorder becomes
//! ShowAll). The map handler keeps its cursor in plane pixels, but the stage's free reticle binds
//! to the handler's stored cursor as stage pixels, so it is drawn one side band right of the real
//! cursor (660 plane pixels, 440 display pixels at 3440x1440).
//!
//! As in larp's map reticle stage alignment (GPL-3.0), the handler stores the cursor in stage
//! pixels (the normalized-to-viewport conversion takes the margin off) and every reader of it
//! gets plane pixels back (the margin added again), for the pad and the mouse alike. Eight call
//! sites of the reviewed build change together or none does. Without `hud_edges` the stage
//! fills the plane and nothing is placed.
use nativ64::image_patch::{PatchSet, Patcher};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

/// (call site, its 5 bytes, the function it calls), as larp's `menuhook.rs` lists them.
const NORM_TO_VP: (u32, [u8; 5], u32) = (0x0232_46fc, [0xe8, 0x6f, 0x00, 0x00, 0x00], 0x0232_4770);
const CAM_CURSOR: (u32, [u8; 5], u32) = (0x0232_4757, [0xe8, 0x84, 0xa4, 0x75, 0x00], 0x02a7_ebe0);
const BLIP_HOVER: (u32, [u8; 5], u32) = (0x0232_3009, [0xe8, 0x42, 0x1d, 0x00, 0x00], 0x0232_4d50);
const WAYPOINT: (u32, [u8; 5], u32) = (0x0232_4f38, [0xe8, 0x23, 0x9c, 0x75, 0x00], 0x02a7_eb60);
const HIT_INDEX: (u32, [u8; 5], u32) = (0x0232_4198, [0xe8, 0xf3, 0x66, 0xfb, 0xff], 0x022d_a890);
const GET_PX_A: (u32, [u8; 5], u32) = (0x0232_37d2, [0xe8, 0xf9, 0x08, 0x00, 0x00], 0x0232_40d0);
const GET_PX_B: (u32, [u8; 5], u32) = (0x0232_39fa, [0xe8, 0xd1, 0x06, 0x00, 0x00], 0x0232_40d0);
const GET_NORM: (u32, [u8; 5], u32) = (0x0232_3bc6, [0xe8, 0x65, 0x07, 0x00, 0x00], 0x0232_4330);

static BASE: AtomicUsize = AtomicUsize::new(0);
/// The stage's margin in plane pixels, and the plane's size (for normalized readers).
static MARGIN_X: AtomicU32 = AtomicU32::new(0);
static PLANE_W: AtomicU32 = AtomicU32::new(0);

#[repr(C, align(16))]
struct Vec4([f32; 4]);

fn target(rva: u32) -> usize {
    BASE.load(Ordering::Acquire) + rva as usize
}

fn margin() -> f32 {
    f32::from_bits(MARGIN_X.load(Ordering::Relaxed))
}

fn usable(p: *const f32) -> bool {
    let at = p as usize;
    at >= 0x1_0000 && (at >> 47) == 0 && at & 3 == 0
}

/// The interface plane with the HUD at the edges at 100% HUD size: vkx's
/// `interface_plane_size` (preset_overrides.cpp) for an ultrawide display.
fn plane(w: u32, h: u32) -> (u32, u32) {
    let (w, h) = (f64::from(w), f64::from(h));
    let mut k = (2160.0 / h).max(3840.0 / w).max(1.0);
    k = k.min(16384.0 / w.max(h));
    const MAX_PIXELS: f64 = 6450.0 * 2700.0;
    let mut round = 1.0;
    if w * k * h * k > MAX_PIXELS * (1.0 + 1e-9) {
        k = (MAX_PIXELS / (w * h)).sqrt();
        round = 0.0;
    }
    let even = |v: f64| (((v + round) / 2.0) as u32 * 2).max(2);
    (even(w * k), even(h * k))
}

/// The centred 16:9 stage's side margin in plane pixels, and the plane's width, for a display
/// with the HUD at the edges. None where the stage fills the plane's height exactly at 2160 only
/// (a capped or rescaled plane is left alone: its stage scale is not 1).
pub fn margin_for(display: (u32, u32)) -> Option<(f32, u32)> {
    let (pw, ph) = plane(display.0, display.1);
    (ph == 2160 && pw > 3840).then(|| ((pw - 3840) as f32 / 2.0, pw))
}

unsafe extern "win64" fn norm_to_vp(ctx: usize, out: *mut [f32; 2], norm: *const [f32; 2]) -> u64 {
    let orig: unsafe extern "win64" fn(usize, *mut [f32; 2], *const [f32; 2]) -> u64 =
        unsafe { std::mem::transmute(target(NORM_TO_VP.2)) };
    let ret = unsafe { orig(ctx, out, norm) };
    if usable(out.cast()) {
        unsafe { (*out)[0] -= margin() };
    }
    ret
}

unsafe extern "win64" fn cam_cursor(cam: usize, pos: *const [f32; 4]) -> u64 {
    let orig: unsafe extern "win64" fn(usize, *const [f32; 4]) -> u64 =
        unsafe { std::mem::transmute(target(CAM_CURSOR.2)) };
    if !usable(pos.cast()) {
        return unsafe { orig(cam, pos) };
    }
    let mut adj = Vec4(unsafe { pos.read_unaligned() });
    adj.0[0] += margin();
    unsafe { orig(cam, &adj.0) }
}

unsafe extern "win64" fn blip_hover(handler: usize, out: usize, pos: *const [f32; 2]) -> u64 {
    let orig: unsafe extern "win64" fn(usize, usize, *const [f32; 2]) -> u64 =
        unsafe { std::mem::transmute(target(BLIP_HOVER.2)) };
    if !usable(pos.cast()) {
        return unsafe { orig(handler, out, pos) };
    }
    let mut adj = unsafe { pos.read_unaligned() };
    adj[0] += margin();
    unsafe { orig(handler, out, &adj) }
}

unsafe extern "win64" fn waypoint(cam: usize, pos: *const [f32; 4], plane_z: f32, out: usize) -> u64 {
    let orig: unsafe extern "win64" fn(usize, *const [f32; 4], f32, usize) -> u64 =
        unsafe { std::mem::transmute(target(WAYPOINT.2)) };
    if !usable(pos.cast()) {
        return unsafe { orig(cam, pos, plane_z, out) };
    }
    let mut adj = Vec4(unsafe { pos.read_unaligned() });
    adj.0[0] += margin();
    unsafe { orig(cam, &adj.0, plane_z, out) }
}

unsafe extern "win64" fn hit_index(cam: usize, pos: *const [f32; 4]) -> u32 {
    let orig: unsafe extern "win64" fn(usize, *const [f32; 4]) -> u32 =
        unsafe { std::mem::transmute(target(HIT_INDEX.2)) };
    if !usable(pos.cast()) {
        return unsafe { orig(cam, pos) };
    }
    let mut adj = Vec4(unsafe { pos.read_unaligned() });
    adj.0[0] += margin();
    unsafe { orig(cam, &adj.0) }
}

unsafe extern "win64" fn get_px(handler: usize, out: *mut [f32; 2]) -> u64 {
    let orig: unsafe extern "win64" fn(usize, *mut [f32; 2]) -> u64 =
        unsafe { std::mem::transmute(target(GET_PX_A.2)) };
    let ret = unsafe { orig(handler, out) };
    if usable(out.cast()) {
        unsafe { (*out)[0] += margin() };
    }
    ret
}

unsafe extern "win64" fn get_norm(handler: usize, out: *mut [f32; 2]) -> u64 {
    let orig: unsafe extern "win64" fn(usize, *mut [f32; 2]) -> u64 =
        unsafe { std::mem::transmute(target(GET_NORM.2)) };
    let ret = unsafe { orig(handler, out) };
    let plane_w = PLANE_W.load(Ordering::Relaxed);
    if usable(out.cast()) && plane_w > 0 {
        unsafe { (*out)[0] += margin() / plane_w as f32 };
    }
    ret
}

/// Places the eight call hooks for a display with the HUD at the edges, all or none.
pub fn install(p: &mut Patcher, reviewed: &[u8; 32], display: (u32, u32)) -> Result<f32, String> {
    let (mx, plane_w) = margin_for(display).ok_or("the stage fills the interface plane")?;
    if !p.source().is_some_and(|s| nativ64::sha256::sha256(s) == *reviewed)
        || crate::watchdog::build_of(p) != Some(crate::watchdog::BUILD)
    {
        return Err("not the reviewed build".into());
    }
    let sites: [((u32, [u8; 5], u32), u64); 8] = [
        (NORM_TO_VP, norm_to_vp as *const () as u64),
        (CAM_CURSOR, cam_cursor as *const () as u64),
        (BLIP_HOVER, blip_hover as *const () as u64),
        (WAYPOINT, waypoint as *const () as u64),
        (HIT_INDEX, hit_index as *const () as u64),
        (GET_PX_A, get_px as *const () as u64),
        (GET_PX_B, get_px as *const () as u64),
        (GET_NORM, get_norm as *const () as u64),
    ];
    let mut patches = Vec::with_capacity(sites.len());
    for ((site, bytes, callee), hook) in sites {
        if p.bytes(site, 5) != Some(bytes.as_slice())
            || !nativ64::image_patch::is_call_to(&bytes, site.into(), callee.into())
        {
            return Err(format!("map call at image+{site:#x} does not match the reviewed build"));
        }
        patches.push(p.call_to("map reticle", site, &bytes, hook).ok_or("cannot place a map reticle call")?);
    }
    MARGIN_X.store(mx.to_bits(), Ordering::Relaxed);
    PLANE_W.store(plane_w, Ordering::Relaxed);
    BASE.store(p.base() as usize, Ordering::Release);
    p.apply(&PatchSet { name: "vkx map reticle".into(), patches }).map_err(|why| why.to_string())?;
    Ok(mx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn margin_is_one_side_band_of_the_plane() {
        assert_eq!(plane(3440, 1440), (5160, 2160));
        assert_eq!(margin_for((3440, 1440)), Some((660.0, 5160)));
        assert_eq!(margin_for((2560, 1080)), Some((640.0, 5120)));
        assert_eq!(margin_for((5120, 1440)), Some((1920.0, 7680)));
        assert_eq!(margin_for((1920, 1080)), None);
    }

    #[test]
    fn sites_call_their_listed_functions() {
        for (site, bytes, callee) in [NORM_TO_VP, CAM_CURSOR, BLIP_HOVER, WAYPOINT, HIT_INDEX, GET_PX_A, GET_PX_B, GET_NORM] {
            assert!(nativ64::image_patch::is_call_to(&bytes, site.into(), callee.into()), "{site:#x}");
        }
    }

    #[test]
    fn readers_get_back_what_the_store_took_off() {
        extern "win64" fn store(_: usize, out: *mut [f32; 2], norm: *const [f32; 2]) -> u64 {
            unsafe { *out = [(*norm)[0] * 5160.0, (*norm)[1] * 2160.0] };
            7
        }
        extern "win64" fn read(_: usize, out: *mut [f32; 2]) -> u64 {
            unsafe { *out = [1920.0, 1080.0] };
            9
        }
        MARGIN_X.store(660f32.to_bits(), Ordering::Relaxed);
        PLANE_W.store(5160, Ordering::Relaxed);
        // The hooks call `BASE + rva`: point BASE so that the listed callees land on the fakes.
        BASE.store((store as *const () as usize).wrapping_sub(NORM_TO_VP.2 as usize), Ordering::Release);
        let mut out = [0f32; 2];
        assert_eq!(unsafe { norm_to_vp(0, &mut out, &[0.5, 0.5]) }, 7);
        assert_eq!(out, [2580.0 - 660.0, 1080.0], "the centre is the stage's centre");
        BASE.store((read as *const () as usize).wrapping_sub(GET_PX_A.2 as usize), Ordering::Release);
        assert_eq!(unsafe { get_px(0, &mut out) }, 9);
        assert_eq!(out, [2580.0, 1080.0], "readers see plane pixels again");
    }
}
