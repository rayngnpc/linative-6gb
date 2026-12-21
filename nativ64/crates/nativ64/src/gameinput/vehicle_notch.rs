//! The PS5's R2 throttle notch in vehicles: on the PS5 build the right trigger gets a point of
//! resistance that follows the throttle where a geared vehicle holds it. The Xbox build's
//! vehicle trigger producer (image+0xd1b510) only turns that effect source (1937662562) off.
//! A wrapper around the producer's call (image+0xd1ab6a) runs the PS5 build's block after it:
//! it looks up the player's vehicle, decides as the PS5 does, and sets or clears the source's
//! key. The effect the title then builds reaches the pad through [`super::pad_effects`].
//!
//! The throttle is the pad's right trigger after its dead zone (pad+0x4c), sampled by the
//! effect hook, not the accelerate action's value.
//!
//! Ported from PengVIn (`crates/pengvin-loader/src/vehicle_notch.rs`, GPL-3.0). With the
//! adaptive triggers on and `NATIV64_DS_NOTCH=1`.

use crate::image_patch::{PatchSet, Patcher};
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicUsize, Ordering};

const CALL_SITE: u32 = 0xd1_ab6a;
const PRODUCER: u32 = 0xd1_b510;
const PLAYER_VEHICLE: usize = 0x4dd_7540;
const CONTROL_MODE: usize = 0x74_f3b0;
const PROFILE_CHOOSER: usize = 0xd1_bc90;
const PRODUCER_GATE: usize = 0xd1_bab0;
const SOURCE_FIND: usize = 0xd1_b0b0;
const SOURCE_GET: usize = 0xd1_b010;
const COMPONENT_12: usize = 0x4ec_2d10;
const COMPONENT_17: usize = 0x4e2_4670;

const NOTCH_SOURCE: u32 = 1_937_662_562;
const SOURCE_TYPE: u32 = 3_185_043_843;

type Producer = unsafe extern "win64" fn(usize, usize) -> u8;
type Lookup = unsafe extern "win64" fn(u32) -> usize;
type Mode = unsafe extern "win64" fn(usize) -> u32;
type Chooser = unsafe extern "win64" fn(usize, *mut u32, *mut u32, u8) -> u64;
type Gate = unsafe extern "win64" fn(u32, u64, u8) -> u8;
type Find = unsafe extern "win64" fn(usize, *mut [u8; 4], u32) -> u64;
type Get = unsafe extern "win64" fn(usize, *mut [usize; 2], *const [u8; 4]) -> u64;
type IsType = unsafe extern "win64" fn(usize, u32) -> u8;
type SetKey = unsafe extern "win64" fn(usize, u32);

static BASE: AtomicUsize = AtomicUsize::new(0);
/// The PS5's recorded throttle (its global 0xA97B390), as f32 bits; -1 at start.
static RECORDED: AtomicU32 = AtomicU32::new(0xbf80_0000);
static THROTTLE: AtomicU32 = AtomicU32::new(0xbf80_0000);

pub fn requested() -> bool {
    std::env::var("NATIV64_DS_NOTCH").as_deref() == Ok("1")
}

pub(super) fn placed() -> bool {
    BASE.load(Ordering::Relaxed) != 0
}

/// The right trigger after its dead zone, from the pad object the effect hook is given.
pub(super) fn sample_throttle(value: f32) {
    let value = if value.is_finite() { value.clamp(-1.0, 1.0) } else { -1.0 };
    THROTTLE.store(value.to_bits(), Ordering::Relaxed);
}

/// Whether the notch is on, as the PS5 build decides: always for classes 9 to 11; for a geared
/// vehicle, recording the throttle; else while the throttle stays within 0.1 of the recorded one.
fn decide(class: u8, gated: bool, geared: bool, throttle: f32, recorded: &mut f32) -> bool {
    if !gated {
        return false;
    }
    if (9..=11).contains(&class) {
        return true;
    }
    if geared {
        *recorded = throttle;
        return true;
    }
    if *recorded + 0.1 > throttle && throttle > *recorded - 0.1 {
        return true;
    }
    *recorded = -1.0;
    false
}

/// # Safety
/// `T` is the function pointer type of the title function at `offset`; the image is at `BASE`.
unsafe fn at<T: Copy>(offset: usize) -> T {
    const { assert!(size_of::<T>() == size_of::<usize>()) };
    let addr = BASE.load(Ordering::Relaxed) + offset;
    // SAFETY: per the caller, `T` is a function pointer the size of `addr`.
    unsafe { std::mem::transmute_copy(&addr) }
}

unsafe extern "win64" fn producer(owner: usize, player: usize) -> u8 {
    // SAFETY: the title's producer, whose call `place` redirected here, with its arguments.
    let result = unsafe { at::<Producer>(PRODUCER as usize)(owner, player) };
    // SAFETY: what the title passes its vehicle producer, on its thread.
    unsafe { notch(owner, player) };
    result
}

/// # Safety
/// `owner` and `player` are what the title passes its vehicle producer.
unsafe fn notch(owner: usize, player: usize) {
    if owner == 0 || player == 0 {
        return;
    }
    // SAFETY: the reads follow the producer's own; the calls are the title functions it and
    // the PS5 block call, on the title's thread, with the arguments they get there.
    unsafe {
        let player_id = *((player + 156) as *const u32);
        let holder = at::<Lookup>(PLAYER_VEHICLE)(player_id);
        if holder == 0 || *((holder + 16) as *const u8) & 0x20 == 0 {
            return;
        }
        let vehicle = *((holder + 2200) as *const usize);
        if vehicle == 0 {
            return;
        }
        let class = *((vehicle + 250) as *const u8);
        if class == 8 {
            return;
        }
        let vehicle_id = *((vehicle + 156) as *const u32);
        let mode = at::<Mode>(CONTROL_MODE)(player);
        let simple = (mode & !2) == 0 || mode == 3;
        let (mut key, mut other) = (0u32, 0u32);
        at::<Chooser>(PROFILE_CHOOSER)(vehicle, &mut key, &mut other, simple as u8);
        let gate = at::<Gate>(PRODUCER_GATE)(player_id, u64::from(vehicle_id), class) != 0;
        let flagged = match at::<Lookup>(COMPONENT_12)(vehicle_id) {
            0 => true,
            c => *((c + 0x14d) as *const u8) != 0,
        };
        let geared = match at::<Lookup>(COMPONENT_17)(vehicle_id) {
            0 => false,
            c => *((c + 0x5d0) as *const u16) != 0xffff && *((c + 0x5d8) as *const u16) != 0xffff,
        };
        let throttle = f32::from_bits(THROTTLE.load(Ordering::Relaxed));
        let mut recorded = f32::from_bits(RECORDED.load(Ordering::Relaxed));
        let apply = decide(class, gate && flagged, geared, throttle, &mut recorded);
        RECORDED.store(recorded.to_bits(), Ordering::Relaxed);

        let registry = owner + 704;
        let mut handle = [0u8; 4];
        at::<Find>(SOURCE_FIND)(registry, &mut handle, NOTCH_SOURCE);
        if handle[2] == 0 || u16::from_le_bytes([handle[0], handle[1]]) == 0 {
            return;
        }
        let key_handle = [handle[0], handle[1], handle[2], 0];
        let mut got = [0usize; 2];
        at::<Get>(SOURCE_GET)(registry, &mut got, &key_handle);
        let (refs, source) = (got[0], got[1]);
        if source == 0 || refs == 0 {
            return;
        }
        let table = *(source as *const *const usize);
        let is_type: IsType = std::mem::transmute(*table);
        let busy = &*((owner + 744) as *const AtomicI32);
        if is_type(source, SOURCE_TYPE) != 0 {
            busy.fetch_add(1, Ordering::SeqCst);
            (*(refs as *const AtomicI32)).fetch_sub(1, Ordering::SeqCst);
            if apply {
                let set_key: SetKey = std::mem::transmute(*table.add(10));
                set_key(source, key);
            } else {
                *((source + 24) as *mut u8) = 0;
            }
            busy.fetch_sub(1, Ordering::SeqCst);
        } else {
            (*(refs as *const AtomicI32)).fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// Wraps the producer's call. Before the title runs.
pub(super) fn place(p: &mut Patcher) -> Result<(), String> {
    if !requested() {
        return Err("not requested".into());
    }
    let base = p.base() as usize;
    if CALL_SITE as usize + 5 > p.size() || COMPONENT_12.max(PLAYER_VEHICLE) >= p.size() {
        return Err("image too small".into());
    }
    let patch = p
        .replace_call("ds-notch.producer", CALL_SITE, PRODUCER, producer as *const () as u64)
        .ok_or("not the stock producer call, or no code room")?;
    BASE.store(base, Ordering::Relaxed);
    p.apply(&PatchSet { name: "ds-notch".into(), patches: vec![patch] }).map_err(|why| {
        BASE.store(0, Ordering::Relaxed);
        why.to_string()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_notch_follows_the_ps5s_decision() {
        let mut recorded = -1.0;
        assert!(!decide(3, false, true, 0.5, &mut recorded), "gate closed");
        assert!(decide(10, true, false, 0.0, &mut recorded), "classes 9 to 11 always");
        assert!(decide(3, true, true, 0.5, &mut recorded));
        assert_eq!(recorded, 0.5, "geared: the throttle is recorded");
        assert!(decide(3, true, false, 0.55, &mut recorded), "within 0.1 of it");
        assert!(!decide(3, true, false, 0.8, &mut recorded), "beyond it");
        assert_eq!(recorded, -1.0, "and forgotten");
    }

    #[test]
    fn throttle_samples_are_clamped() {
        sample_throttle(f32::NAN);
        assert_eq!(f32::from_bits(THROTTLE.load(Ordering::Relaxed)), -1.0);
        sample_throttle(3.0);
        assert_eq!(f32::from_bits(THROTTLE.load(Ordering::Relaxed)), 1.0);
    }
}
