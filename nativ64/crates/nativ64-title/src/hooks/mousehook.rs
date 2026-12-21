//! Darner look-pull return hook and build 1.0.2.1 title readers, adapted from
//! larp and the earlier Linux port. Guest state is sampled only on the camera thread.
use nativ64::gameinput::mnk::{self, Seat, Title};
use nativ64::image_patch::Regs;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

pub const LOOK_PULL: u32 = 0x00e4_e3d0;
/// `push r15; push r14; push rsi; push rdi; push rbp; push rbx`.
pub const LOOK_PULL_PROLOGUE: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53];

const ENGINE_TIME_MS: usize = 0x0abb_ef40;
const UI_FRONTEND_ACTIVE: usize = 0x0984_8c01;
const USER_PAUSE: usize = 0x0abb_e2e0;
const MENU_PAUSE: usize = 0x0abb_e2e1;
const SYS_PAUSE: usize = 0x0744_6278;
const EXTRA_PAUSE: usize = 0x0745_3ed0;
const UI_MODAL_MGR: usize = 0x09e2_4df8;
const LOCAL_PLAYER: usize = 0x0ab5_6e38;
const UI_HUD_MGR: usize = 0x0999_abd8;
const HUD_STD_STATE_VFN: usize = 0x04df_8430;

const ENTITY_TYPE_VEHICLE: u8 = 2;
const ENTITY_TYPE_PED: u8 = 3;
const INVALID_HANDLE_IDX: u32 = 0x0001_ffff;
const MODEL_TYPE_MASK: u8 = 0x07;
const MODEL_TYPE_VEHICLE: u8 = 5;
const VEH_MODEL_TYPE_OFF: u64 = 0x1dc;
const VEH_TYPE_AIRCRAFT_MASK: u32 = 0x62;
const PED_COMP_STRIDE: usize = 0x0abb_eecc;
const PED_COMP_MAP: usize = 0x0abb_eed8;
const PED_COMP_POOLS: usize = 0x0abb_eee8;
const PED_COMP_VEH_ALT: usize = 0x46;
const PED_COMP_VEHICLE: usize = 0x47;
const PED_IN_VEHICLE_BIT: u32 = 0x20;
const PED_POOL: usize = 0x0abb_6918;
const ENTITY_POOL_PED: usize = 0x0abb_e7d8;
const GLOBAL_COMP_REGISTRY: usize = 0x0abb_f3b0;
const GLOBAL_COMP_REG_STRIDE: usize = 0x238;
const VEH_SEAT_COMP_SLOT_OFF: usize = 0x77;

const HUD_QUICK_SELECT: u32 = 0x2c79_0e9c; // joaat("hud_quick_select"): weapon / equipment / radio wheel
const HUD_PAUSE_MENU: u32 = 0x01c4_6ad2; // joaat("pause_menu")
const HUD_SHOP_MENU: u32 = 0x4ce0_2008; // joaat("shop_menu")

/// The image, once the look hook is in (0: not hooked).
static BASE: AtomicU64 = AtomicU64::new(0);
static AFTER: AtomicU64 = AtomicU64::new(0);
thread_local! {
    /// Calls of `look_pull` under way on this thread: `(real_ret, block)`.
    static LOOK_CALLS: RefCell<Vec<(u64, u64)>> = const { RefCell::new(Vec::new()) };
}

pub(super) fn install(base: usize) -> Result<&'static str, String> {
    // The caller checked the original digest and mapped build. Nothing executes until
    // all providers finish. The probe preserves the original calling convention.
    unsafe { crate::loader::return_probe(base + LOOK_PULL as usize, &LOOK_PULL_PROLOGUE, look_entered, look_returned, &AFTER) }
        .map_err(|e| e.to_string())?;
    BASE.store(base as u64, Ordering::Release);
    let mut config = mnk::Config::default();
    let number = |name| std::env::var(name).ok()?.parse::<f32>().ok().filter(|v| v.is_finite());
    config.sensitivity = number("NATIV64_VKX_MOUSE_SENS").unwrap_or(config.sensitivity).clamp(mnk::MIN_MOUSE_SENS, mnk::MAX_MOUSE_SENS);
    config.wheel_sensitivity = number("NATIV64_VKX_WHEEL_SENS").unwrap_or(config.wheel_sensitivity).clamp(0.0005, 0.1);
    config.invert_y = std::env::var("NATIV64_MOUSE_INVERT_Y").as_deref() == Ok("1");
    config.bindings_only = std::env::var("NATIV64_VKX_BINDINGS_ONLY").as_deref() == Ok("1");
    if let Ok(path) = std::env::var("NATIV64_VKX_MNK_BINDINGS") {
        match std::fs::read_to_string(&path) {
            Ok(text) => { config.bindings = text; config.bindings_from = path; }
            Err(e) => eprintln!("nativ64: {path}: {e}; using default bindings"),
        }
    }
    mnk::enable(config);
    Ok("look_pull")
}

unsafe extern "win64" fn look_entered(regs: *mut Regs) {
    // SAFETY: the thunk's saved registers and stack return slot.
    let regs = unsafe { &mut *regs };
    let block = regs.rcx;
    if !ptr_ok(block) {
        return;
    }
    LOOK_CALLS.with(|c| c.borrow_mut().push((regs.ret, block)));
    regs.ret = AFTER.load(Ordering::Relaxed);
}

unsafe extern "win64" fn look_returned(_rax: u64, slot: *mut u64) {
    let Some((ret, block)) = LOOK_CALLS.with(|c| c.borrow_mut().pop()) else {
        // a return we did not take: there is nowhere to go
        std::process::abort();
    };
    // SAFETY: the stub's return-address slot on the stack.
    unsafe { *slot = ret };
    let base = BASE.load(Ordering::Acquire) as usize;
    let context = unsafe { sample(base) };
    // SAFETY: `base + ENGINE_TIME_MS` lies inside the known build's `.data` (as in add_look).
    mnk::set_engine_ms(if base != 0 { unsafe { ((base + ENGINE_TIME_MS) as *const u32).read_unaligned() } } else { 0 });
    let (dx, dy) = mnk::camera_pull(context, block as usize);
    if dx == 0.0 && dy == 0.0 {
        return;
    }
    // SAFETY: `block` is the live look block whose callee just filled `+0x00..+0x38`;
    // `base + ENGINE_TIME_MS` lies inside the known build's `.data`.
    unsafe { add_look(block as *mut u8, base, dx as f32, dy as f32, mnk::sensitivity(), mnk::invert_y()) };
}

/// Adds the mouse's motion to a look block's heading and pitch deltas (times the block's zoom
/// scale), and marks the block as moved by a stick at the title's time (read at `base`, 0:
/// none).
///
/// # Safety
/// `block` points at a look block (0x98 bytes); `base`, if not 0, is the title's image.
unsafe fn add_look(block: *mut u8, base: usize, dx: f32, dy: f32, sens: f32, invert_y: bool) {
    unsafe {
        let zoom = |at: usize| {
            let z = block.add(at).cast::<f32>().read_unaligned();
            if z.is_finite() && (0.02..=2.0).contains(&z) {
                z
            } else {
                1.0
            }
        };
        let (sx, sy) = (zoom(0x30), zoom(0x34));
        // Z up, right handed: the mouse right (+dx) turns clockwise (-heading), the mouse up
        // (-dy) raises the pitch.
        let dh = -dx * sens * sx;
        let dp = if invert_y { dy } else { -dy } * sens * sy;
        let heading = block.cast::<f32>();
        let pitch = block.add(0x04).cast::<f32>();
        let (h, p) = (heading.read_unaligned(), pitch.read_unaligned());
        heading.write_unaligned(if h.is_finite() { h + dh } else { dh });
        pitch.write_unaligned(if p.is_finite() { p + dp } else { dp });
        // the block's "looked lately" fields, as a stick that moved
        let now_ms = if base != 0 { ((base + ENGINE_TIME_MS) as *const u32).read_unaligned() } else { 0 };
        block.add(0x8c).cast::<f32>().write_unaligned(1.0);
        block.add(0x90).cast::<u32>().write_unaligned(now_ms);
        block.add(0x94).write(1);
    }
}

fn ptr_ok(at: u64) -> bool {
    at >= 0x1_0000 && (at >> 47) == 0 && (at & 3) == 0
}

fn ptr_ok_u16(at: u64) -> bool {
    at >= 0x1_0000 && (at >> 47) == 0 && (at & 1) == 0
}

/// Whether the HUD component `hash` is shown, from the HUD manager's sorted
/// table (`count` entries at `entries`).
unsafe fn hud_comp_visible(base: usize, entries: u64, count: usize, hash: u32) -> bool {
    let (mut lo, mut hi) = (0usize, count);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let entry = entries + (mid * 16) as u64;
        // SAFETY: the caller checked `entries` points at a table of `count` entries.
        let entry_hash = unsafe { (entry as *const u32).read_unaligned() };
        match entry_hash.cmp(&hash) {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => {
                // SAFETY: each pointer is checked before it is read through.
                unsafe {
                    let comp = ((entry + 8) as *const u64).read_unaligned();
                    if !ptr_ok(comp) {
                        return false;
                    }
                    let vtbl = (comp as *const u64).read_unaligned();
                    if !ptr_ok(vtbl)
                        || ((vtbl + 0x28) as *const u64).read_unaligned()
                            != (base + HUD_STD_STATE_VFN) as u64
                    {
                        return false;
                    }
                    if ((comp + 0x3a) as *const u8).read() != 2
                        || ((comp + 0x38) as *const u16).read_unaligned() != 0
                    {
                        return false;
                    }
                    let vis = ((comp + 0x34) as *const u32).read_unaligned();
                    return (vis & 2) != 0 || (vis & 1) == 0;
                }
            }
        }
    }
    false
}

/// The HUD table, when it is there: `(entries, count)`.
unsafe fn hud_table(base: usize) -> Option<(u64, usize)> {
    // SAFETY: `base + UI_HUD_MGR` lies in the known build's `.data`; the
    // manager is checked before it is read through.
    unsafe {
        let mgr = ((base + UI_HUD_MGR) as *const u64).read_unaligned();
        if !ptr_ok(mgr) {
            return None;
        }
        let entries = ((mgr + 0x20) as *const u64).read_unaligned();
        let count = ((mgr + 0x28) as *const u16).read_unaligned() as usize;
        ((1..=4096).contains(&count) && ptr_ok(entries)).then_some((entries, count))
    }
}

unsafe fn sample(base: usize) -> Title {
    unsafe {
        if [UI_FRONTEND_ACTIVE, USER_PAUSE, MENU_PAUSE, SYS_PAUSE].iter().any(|at| *((base + at) as *const u8) != 0) {
            return Title::Menu;
        }
        let player = ((base + LOCAL_PLAYER) as *const u64).read_unaligned();
        if !ptr_ok(player) { return Title::Menu; }
        let Some((entries, count)) = hud_table(base) else { return Title::Menu; };
        let visible = |hash| hud_comp_visible(base, entries, count, hash);
        if visible(HUD_PAUSE_MENU) || visible(HUD_SHOP_MENU) { return Title::Menu; }
        let wheel = visible(HUD_QUICK_SELECT);
        if !wheel {
            let modal = ((base + UI_MODAL_MGR) as *const u64).read_unaligned();
            if ((base + EXTRA_PAUSE) as *const u32).read_unaligned() != 0 ||
                (ptr_ok(modal) && ((modal + 0x14) as *const u32).read_unaligned() != 0) { return Title::Menu; }
        }
        Title::Playing { seat: vehicle_seat_for_player(base, player), wheel }
    }
}

/// An entity's component from a `(stride, map, pools)` table.
unsafe fn ecs_slot_ptr(
    ent_idx: usize,
    stride: usize,
    map: u64,
    pools: u64,
    comp_id: usize,
) -> Option<u64> {
    if ent_idx == INVALID_HANDLE_IDX as usize
        || !(1..=512).contains(&stride)
        || comp_id >= stride
        || !ptr_ok_u16(map)
        || !ptr_ok(pools)
    {
        return None;
    }
    // SAFETY: `map` and `pools` were checked, and `comp_id < stride`.
    unsafe {
        let slot = (map as *const u16)
            .add(ent_idx * stride + comp_id)
            .read_unaligned();
        if slot == 0xffff {
            return None;
        }
        let pool_base = ((pools + (comp_id * 16) as u64) as *const u64).read_unaligned();
        let elem_size = ((pools + (comp_id * 16 + 8) as u64) as *const u64).read_unaligned();
        if !ptr_ok(pool_base) || !(1..=0x4_0000).contains(&elem_size) {
            return None;
        }
        let comp = pool_base.checked_add(u64::from(slot).checked_mul(elem_size)?)?;
        ptr_ok(comp).then_some(comp)
    }
}

unsafe fn ped_ecs_comp(base: usize, ped_handle: u32, comp_id: usize) -> Option<u64> {
    if (ped_handle & 0x003e_0000) != 0x0006_0000 {
        return None;
    }
    let ent_idx = (ped_handle & INVALID_HANDLE_IDX) as usize;
    // SAFETY: the table's three words lie in the known build's `.data`.
    unsafe {
        let stride = ((base + PED_COMP_STRIDE) as *const u32).read_unaligned() as usize;
        let map = ((base + PED_COMP_MAP) as *const u64).read_unaligned();
        let pools = ((base + PED_COMP_POOLS) as *const u64).read_unaligned();
        ecs_slot_ptr(ent_idx, stride, map, pools, comp_id)
    }
}

unsafe fn ped_from_pool_ref(base: usize, ped_ref: u32) -> Option<u64> {
    let idx = ped_ref & INVALID_HANDLE_IDX;
    if idx == INVALID_HANDLE_IDX {
        return None;
    }
    // SAFETY: the ped pool, checked word by word before it is read through.
    unsafe {
        let mut pool = ((base + PED_POOL) as *const u64).read_unaligned();
        if !ptr_ok(pool) {
            pool = ((base + ENTITY_POOL_PED) as *const u64).read_unaligned();
        }
        if !ptr_ok(pool) {
            return None;
        }
        let storage = (pool as *const u64).read_unaligned();
        let elem_size = u64::from(((pool + 0x08) as *const u32).read_unaligned());
        let flags_ptr = ((pool + 0x28) as *const u64).read_unaligned();
        let occ_mask = ((pool + 0x30) as *const u32).read_unaligned();
        if !ptr_ok(storage)
            || !ptr_ok(flags_ptr)
            || occ_mask == 0
            || !(1..=0x4_0000).contains(&elem_size)
        {
            return None;
        }
        let flag = ((flags_ptr + u64::from(idx) * 4) as *const u32).read_unaligned();
        if (flag & occ_mask) != occ_mask || (flag & 0x07fe_0000) != (ped_ref & 0xfffe_0000) {
            return None;
        }
        let ped = storage.checked_add(u64::from(idx).checked_mul(elem_size)?)?;
        (ptr_ok(ped) && ((ped + 0x30) as *const u8).read() == ENTITY_TYPE_PED).then_some(ped)
    }
}

unsafe fn vehicle_ped_is_in(base: usize, local_player: u64, ped_handle: u32) -> Option<u64> {
    if !ptr_ok(local_player) {
        return None;
    }
    // SAFETY: every pointer is checked before it is read through.
    unsafe {
        if ((local_player + 0x30) as *const u8).read() != ENTITY_TYPE_PED {
            return None;
        }
        if let Some(comp47) = ped_ecs_comp(base, ped_handle, PED_COMP_VEHICLE) {
            let flags = ((comp47 + 0x10) as *const u32).read_unaligned();
            let veh = ((comp47 + 0x898) as *const u64).read_unaligned();
            if (flags & PED_IN_VEHICLE_BIT) != 0
                && ptr_ok(veh)
                && ((veh + 0x30) as *const u8).read() == ENTITY_TYPE_VEHICLE
            {
                return Some(veh);
            }
        }
        if let Some(comp46) = ped_ecs_comp(base, ped_handle, PED_COMP_VEH_ALT) {
            if (((comp46 + 0xdb2) as *const u8).read() & 1) != 0 {
                let veh = ((comp46 + 0xda0) as *const u64).read_unaligned();
                if ptr_ok(veh) && ((veh + 0x30) as *const u8).read() == ENTITY_TYPE_VEHICLE {
                    return Some(veh);
                }
            }
        }
        None
    }
}

unsafe fn veh_seat_comp(base: usize, veh_handle: u32) -> Option<u64> {
    if (veh_handle & 0x003e_0000) != 0x0004_0000 {
        return None;
    }
    let ent_idx = (veh_handle & INVALID_HANDLE_IDX) as usize;
    if ent_idx == INVALID_HANDLE_IDX as usize {
        return None;
    }
    let type_idx = ((veh_handle >> 17) & 0x1f) as usize;
    // SAFETY: the component registry lies in the known build's `.data`.
    unsafe {
        let reg = base + GLOBAL_COMP_REGISTRY + type_idx * GLOBAL_COMP_REG_STRIDE;
        let stride = ((reg + 0x14) as *const u32).read_unaligned() as usize;
        let comp_slot = *((reg + VEH_SEAT_COMP_SLOT_OFF) as *const u8) as usize;
        if comp_slot == 0xff {
            return None;
        }
        let map = ((reg + 0x20) as *const u64).read_unaligned();
        let pools = ((reg + 0x30) as *const u64).read_unaligned();
        ecs_slot_ptr(ent_idx, stride, map, pools, comp_slot)
    }
}

unsafe fn is_ped_driver_of_vehicle(base: usize, veh: u64, local_player: u64) -> bool {
    // SAFETY: `veh` was checked by the caller; the seat manager is resolved and checked.
    unsafe {
        let veh_handle = ((veh + 0x9c) as *const u32).read_unaligned();
        let Some(seat_comp) = veh_seat_comp(base, veh_handle) else {
            return false;
        };
        let seat_mgr = seat_comp + 0x40;
        let driver_seat = *(seat_mgr as *const u8) as usize;
        if driver_seat > 0x0f {
            return false;
        }
        let ped_ref = ((seat_mgr + 0x44 + (driver_seat * 4) as u64) as *const u32).read_unaligned();
        ped_from_pool_ref(base, ped_ref) == Some(local_player)
    }
}

unsafe fn is_aircraft_vehicle(veh: u64) -> bool {
    let veh = veh & !0x0f;
    if !ptr_ok(veh) {
        return false;
    }
    // SAFETY: the vehicle's model info is checked before it is read.
    unsafe {
        let model_info = ((veh + 0x20) as *const u64).read_unaligned();
        if !ptr_ok(model_info)
            || (((model_info + 0x99) as *const u8).read() & MODEL_TYPE_MASK) != MODEL_TYPE_VEHICLE
        {
            return false;
        }
        let veh_type = ((model_info + VEH_MODEL_TYPE_OFF) as *const u32).read_unaligned();
        veh_type <= 6 && ((VEH_TYPE_AIRCRAFT_MASK >> veh_type) & 1) != 0
    }
}

unsafe fn vehicle_seat_for_player(base: usize, local_player: u64) -> Seat {
    if !ptr_ok(local_player) {
        return Seat::None;
    }
    // SAFETY: `local_player` is checked before its handle is read.
    unsafe {
        let ped_handle = ((local_player + 0x9c) as *const u32).read_unaligned();
        let Some(veh) = vehicle_ped_is_in(base, local_player, ped_handle) else {
            return Seat::None;
        };
        if is_ped_driver_of_vehicle(base, veh, local_player) {
            if is_aircraft_vehicle(veh) {
                Seat::AircraftPilot
            } else {
                Seat::Driver
            }
        } else {
            Seat::Passenger
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mouse_motion_turns_the_look_block() {
        let mut block = [0u8; 0x98];
        let put = |b: &mut [u8], at: usize, v: f32| b[at..at + 4].copy_from_slice(&v.to_le_bytes());
        let get = |b: &[u8], at: usize| f32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        put(&mut block, 0x00, 0.1);
        put(&mut block, 0x30, 0.5); // zoomed in: half the turn
        put(&mut block, 0x34, 9.0); // out of range: 1
        unsafe { add_look(block.as_mut_ptr(), 0, 100.0, -10.0, 0.001, false) };
        assert!((get(&block, 0x00) - (0.1 - 0.05)).abs() < 1e-6, "right turns clockwise");
        assert!((get(&block, 0x04) - 0.01).abs() < 1e-6, "up raises the pitch");
        assert_eq!((get(&block, 0x8c), block[0x94]), (1.0, 1));
        let mut inverted = [0u8; 0x98];
        unsafe { add_look(inverted.as_mut_ptr(), 0, 0.0, -10.0, 0.001, true) };
        assert!((get(&inverted, 0x04) + 0.01).abs() < 1e-6);
        // a heading that is not a number is replaced
        let mut nan = [0u8; 0x98];
        put(&mut nan, 0, f32::NAN);
        unsafe { add_look(nan.as_mut_ptr(), 0, 10.0, 0.0, 0.001, false) };
        assert!((get(&nan, 0) + 0.01).abs() < 1e-6);
    }

}
