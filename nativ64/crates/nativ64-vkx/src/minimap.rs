//! Only the radar's scale query changes. The stock setting places no hook.
use nativ64::image_patch::{PatchSet, Patcher};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

const QUERY: u32 = 0x008b_7e10;
const CALL: u32 = 0x022c_6355;
const EXPECTED: &[u8; 5] = &[0xe8, 0xb6, 0x1a, 0x5f, 0xfe];
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static SCALE: AtomicU32 = AtomicU32::new(1f32.to_bits());

fn scale(level: u8) -> f32 {
    1.0 + (level.clamp(1, 10) as f32 - 5.0) * 0.1
}

unsafe extern "win64" fn zoom(radar: usize) -> f32 {
    // The checked call target is the unmodified query. The host installs
    // this before the guest starts, so the call cannot race installation.
    let query: unsafe extern "win64" fn(usize) -> f32 =
        unsafe { std::mem::transmute(ORIGINAL.load(Ordering::Acquire)) };
    unsafe { query(radar) * f32::from_bits(SCALE.load(Ordering::Relaxed)) }
}

pub fn install(p: &mut Patcher, reviewed: &[u8; 32], level: u8) -> Result<(), String> {
    if level == 5 { return Ok(()); }
    if !(1..=10).contains(&level) || !p.source().is_some_and(|s| nativ64::sha256::sha256(s) == *reviewed)
        || crate::watchdog::build_of(p) != Some(crate::watchdog::BUILD)
        || p.bytes(QUERY, 12) != Some(&[0x41,0x57,0x41,0x56,0x41,0x55,0x41,0x54,0x56,0x57,0x55,0x53])
        || p.bytes(CALL, 5) != Some(EXPECTED.as_slice()) {
        return Err("minimap query does not match the reviewed build".into());
    }
    let patch = p.call_to("minimap zoom", CALL, EXPECTED, zoom as *const () as u64)
        .ok_or("cannot place minimap call")?;
    p.apply(&PatchSet { name: "vkx minimap".into(), patches: vec![patch] }).map_err(|why| why.to_string())?;
    SCALE.store(scale(level).to_bits(), Ordering::Relaxed);
    ORIGINAL.store(p.base() as usize + QUERY as usize, Ordering::Release);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn original_query_still_controls_the_zoom() {
        assert_eq!((scale(1), scale(5), scale(10)), (0.6, 1.0, 1.5));
        assert!(nativ64::image_patch::is_call_to(EXPECTED, CALL.into(), QUERY.into()));
        extern "win64" fn original(arg: usize) -> f32 { arg as f32 * 0.25 }
        ORIGINAL.store(original as *const () as usize, Ordering::Release);
        SCALE.store(scale(10).to_bits(), Ordering::Relaxed);
        assert_eq!(unsafe { zoom(8) }, 3.0);
    }
}
