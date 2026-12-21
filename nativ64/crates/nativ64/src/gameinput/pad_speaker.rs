//! A wired DualSense's speaker: the title's speaker sounds (the police scanner and the rest the
//! PS5 build plays on the pad, effect route 6) go to a "Pad" mix group of ours, which
//! [`super::haptics`] plays on channels 1 and 2 of the pad's sink. While the pad's audio is not
//! playing (no wired pad, no 4-channel sink), route 6 falls back to the main mix (route 2), as
//! the Xbox build plays these sounds.
//!
//! The title calls redirected here (each checked to be the stock `call` first):
//! - after it makes `PadHaptics` at start, make the "Pad" group the same way and store its
//!   index where the PS5 build keeps it;
//! - its route lookups: route 6 names the Pad group while the pad plays, route 2 otherwise;
//! - its voice mix: a voice that asked for route 6 gets a send to the Pad group;
//! - the scanner's two voice makers: mark those voices route 6, as the PS5 build does.
//!
//! Ported from PengVIn (`crates/pengvin-loader/src/pad_speaker.rs`, unstable branch fd10e54,
//! GPL-3.0). `NATIV64_DS_SPEAKER=1` asks for it, with haptics on.

use crate::image_patch::{Patch, PatchSet, Patcher};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

const MAKER_CALL: u32 = 0x1d2_dd9d;
const PAD_HAPTICS_MAKER: u32 = 0x5cb_2fd0;
const ROUTE_LOOKUP: u32 = 0x4de_7250;
const ROUTE_CALLS: [u32; 2] = [0x4de_66e9, 0x4de_6ab3];
const VOICE_MIX_CALL: u32 = 0x4de_67fd;
const VOICE_MIX: u32 = 0x4de_6a20;
const ADD_SEND: usize = 0x4de_7060;
/// `movsx edi, byte [rsi+0x52e]`: the voice mix's caller reads the voice's route here.
const VOICE_ROUTE_LOAD: usize = 0x4de_6766;
const VOICE_ROUTE_LOAD_BYTES: [u8; 7] = [0x0f, 0xbe, 0xbe, 0x2e, 0x05, 0x00, 0x00];
const VOICE_ROUTE: usize = 0x52e;
const MAKE_GROUP: usize = 0x180_e380;
const GROUP_INDEX: usize = 0x4ee_f150;
const ADD_GROUP: usize = 0x58f_baa0;
const SCANNER_VOICE_CALLS: [u32; 2] = [0xb9_a41c, 0xb9_a36c];
const MAKE_VOICE: u32 = 0x4a_75b0;
/// Where the PS5 build keeps the Pad group's index (u16), next to `PadHaptics`'.
const PAD_ID: usize = 0xaa3_6942;
const SPEAKER_ROUTE: i32 = 6;
const FALLBACK_ROUTE: i32 = 2;

type Maker = unsafe extern "win64" fn();
type MakeGroup = unsafe extern "win64" fn(usize, *const u8, i32, u8, u8, i32) -> usize;
type GroupIndex = unsafe extern "win64" fn(usize, usize) -> u32;
type AddGroup = unsafe extern "win64" fn(usize, usize) -> u64;
type MakeVoice = unsafe extern "win64" fn(usize, usize, usize, usize) -> usize;
type RouteLookup = unsafe extern "win64" fn(usize, i32, u8) -> i32;
type VoiceMix = unsafe extern "win64" fn(usize, usize, usize, usize, usize, i32, f32, f32, f32, usize);
type AddSend = unsafe extern "win64" fn(i32, f32, *const f32, usize);

static BASE: AtomicUsize = AtomicUsize::new(0);
static INDEX: AtomicU32 = AtomicU32::new(u32::MAX);
static GROUP: AtomicUsize = AtomicUsize::new(0);

pub fn requested() -> bool {
    super::haptics::requested() && std::env::var("NATIV64_DS_SPEAKER").as_deref() == Ok("1")
}

/// The title function at `offset`.
///
/// # Safety
/// `T` is the function pointer type of the title function at `offset`; the image is at `BASE`.
unsafe fn at<T: Copy>(offset: usize) -> T {
    const { assert!(size_of::<T>() == size_of::<usize>()) };
    let addr = BASE.load(Ordering::Relaxed) + offset;
    // SAFETY: per the caller, `T` is a function pointer the size of `addr`.
    unsafe { std::mem::transmute_copy(&addr) }
}

/// The Pad group's index while the pad's audio plays.
fn active_index() -> Option<i32> {
    if !super::haptics::playing() {
        return None;
    }
    let index = INDEX.load(Ordering::Acquire);
    (index != u32::MAX).then_some(index as i32)
}

/// The Pad group, while the pad's audio plays.
pub(super) fn group() -> Option<usize> {
    active_index()?;
    match GROUP.load(Ordering::Relaxed) {
        0 => None,
        g => Some(g),
    }
}

fn voice_route(route: i32, source: i32, output_active: bool) -> i32 {
    match (route, source, output_active) {
        (FALLBACK_ROUTE, SPEAKER_ROUTE, true) => SPEAKER_ROUTE,
        (SPEAKER_ROUTE, _, false) => FALLBACK_ROUTE,
        _ => route,
    }
}

unsafe extern "win64" fn scanner_voice(engine: usize, sound: usize, handle: usize, settings: usize) -> usize {
    if active_index().is_some() && settings != 0 {
        // SAFETY: the verified call passes the title's initialised voice settings; the PS5
        // build's route field is the byte at +0x394.
        unsafe { std::ptr::write((settings + 0x394) as *mut u8, SPEAKER_ROUTE as u8) };
    }
    // SAFETY: the title's voice maker, whose calls `place` redirected here.
    unsafe { at::<MakeVoice>(MAKE_VOICE as usize)(engine, sound, handle, settings) }
}

#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn voice_mix(
    engine: usize,
    voice: usize,
    matrix: usize,
    other: usize,
    params: usize,
    route: i32,
    gain: f32,
    haptic_gain: f32,
    factor: f32,
    sends: usize,
) {
    let index = active_index();
    let source = if route == FALLBACK_ROUTE && index.is_some() {
        // SAFETY: the verified caller read the same byte of this voice before calling.
        i32::from(unsafe { std::ptr::read_volatile((voice + VOICE_ROUTE) as *const i8) })
    } else {
        route
    };
    let route = voice_route(route, source, index.is_some());
    // SAFETY: the title's voice mix, whose call `place` redirected here.
    unsafe {
        at::<VoiceMix>(VOICE_MIX as usize)(engine, voice, matrix, other, params, route, gain, haptic_gain, factor, sends)
    };
    let Some(index) = index else { return };
    if route != SPEAKER_ROUTE || sends == 0 {
        return;
    }
    // The title's send builder has two fixed arrays of 15 entries, counted at +4 and +0x54:
    // append only when both have room.
    // SAFETY: the send builder the title just gave its voice mix, on its thread; ADD_SEND is the
    // title's function that appends to it.
    unsafe {
        let count = std::ptr::read_unaligned((sends + 4) as *const u32);
        let matrices = std::ptr::read_unaligned((sends + 0x54) as *const u32);
        if count >= 15 || matrices >= 15 {
            return;
        }
        let mut mono = [0.0f32; 16];
        mono[0] = 2.0;
        at::<AddSend>(ADD_SEND)(index, gain, mono.as_ptr(), sends);
    }
}

unsafe extern "win64" fn makers() {
    // SAFETY: the title's PadHaptics maker, whose call `place` redirected here.
    unsafe { at::<Maker>(PAD_HAPTICS_MAKER as usize)() };
    let base = BASE.load(Ordering::Relaxed);
    // SAFETY: the title's start, on its thread, right after it made PadHaptics with the same
    // calls; the manager is its global.
    unsafe {
        let manager = *((base + super::haptics::MANAGER) as *const usize);
        if manager == 0 {
            eprintln!("nativ64: DualSense speaker: no mix group manager, the Pad group is not made");
            return;
        }
        let group = at::<MakeGroup>(MAKE_GROUP)(manager, c"Pad".as_ptr().cast(), 1, 1, 0, -1);
        if group == 0 {
            eprintln!("nativ64: DualSense speaker: the title made no Pad group");
            return;
        }
        let pool = *((manager + super::haptics::GROUPS) as *const usize);
        let index = at::<GroupIndex>(GROUP_INDEX)(pool, group) & 0xffff;
        if group != pool + index as usize * super::haptics::GROUP_SIZE {
            eprintln!("nativ64: DualSense speaker: the Pad group {group:#x} is not where index {index} says; not used");
            return;
        }
        *((base + PAD_ID) as *mut u16) = index as u16;
        at::<AddGroup>(ADD_GROUP)(manager, group);
        GROUP.store(group, Ordering::Relaxed);
        INDEX.store(index, Ordering::Release);
        eprintln!("nativ64: DualSense speaker: Pad mix group {index} made");
    }
}

unsafe extern "win64" fn route(engine: usize, route: i32, flag: u8) -> i32 {
    let index = active_index();
    match index {
        Some(index) if route == SPEAKER_ROUTE => index,
        _ => {
            let routed = voice_route(route, route, index.is_some());
            // SAFETY: the title's route lookup, whose calls `place` redirected here.
            unsafe { at::<RouteLookup>(ROUTE_LOOKUP as usize)(engine, routed, flag) }
        }
    }
}

/// Places the six call redirects, all or none. Before the title runs.
pub(super) fn place(p: &mut Patcher) -> Result<(), String> {
    if !requested() {
        return Err("not requested".into());
    }
    let base = p.base() as usize;
    if VOICE_ROUTE_LOAD + VOICE_ROUTE_LOAD_BYTES.len() > p.size() || PAD_ID + 2 > p.size() {
        return Err("image too small".into());
    }
    // SAFETY: inside the mapped, idle image (checked above).
    let load = unsafe { ((base + VOICE_ROUTE_LOAD) as *const [u8; 7]).read() };
    if load != VOICE_ROUTE_LOAD_BYTES {
        return Err("unexpected voice route load".into());
    }
    let mut calls: Vec<(&str, u32, u32, u64)> = vec![
        ("pad-speaker.makers", MAKER_CALL, PAD_HAPTICS_MAKER, makers as *const () as u64),
        ("pad-speaker.voice-mix", VOICE_MIX_CALL, VOICE_MIX, voice_mix as *const () as u64),
    ];
    for at in ROUTE_CALLS {
        calls.push(("pad-speaker.route", at, ROUTE_LOOKUP, route as *const () as u64));
    }
    for at in SCANNER_VOICE_CALLS {
        calls.push(("pad-speaker.scanner-voice", at, MAKE_VOICE, scanner_voice as *const () as u64));
    }
    let patches: Vec<Patch> = calls
        .into_iter()
        .map(|(name, at, target, function)| p.replace_call(name, at, target, function).ok_or(name))
        .collect::<Result<_, _>>()
        .map_err(|name| format!("{name}: not the stock call, or no code room"))?;
    BASE.store(base, Ordering::Relaxed);
    p.apply(&PatchSet { name: "pad-speaker".into(), patches }).map_err(|why| {
        BASE.store(0, Ordering::Relaxed);
        why.to_string()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speaker_voices_follow_the_pads_output() {
        // playing: a voice that asked for route 6 and was given 2 goes back to 6
        assert_eq!(voice_route(FALLBACK_ROUTE, SPEAKER_ROUTE, true), SPEAKER_ROUTE);
        assert_eq!(voice_route(FALLBACK_ROUTE, FALLBACK_ROUTE, true), FALLBACK_ROUTE);
        // not playing: route 6 plays in the main mix
        assert_eq!(voice_route(SPEAKER_ROUTE, SPEAKER_ROUTE, false), FALLBACK_ROUTE);
        assert_eq!(voice_route(7, 7, false), 7, "haptics keep their own route");
    }
}
