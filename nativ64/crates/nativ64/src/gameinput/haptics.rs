//! A wired DualSense's haptics: the title's haptic sounds played on the pad's two actuators,
//! and (with [`super::pad_speaker`]) its speaker sounds on the pad's speaker.
//!
//! Sounds meant for the actuators carry effect route 7, which the mixer sends to the title's
//! `PadHaptics` mix group: per channel a buffer of 256 floats each mixer frame (pointers at
//! group+0x670, channel count at group+0x7d0). The PS5 build hands that stereo submix to its
//! pad; the Xbox build makes the group and gives it no output. A hook in front of the mixer's
//! per-group output step (image+0x4e59960, on the title's mixer thread, once per frame for each
//! live group) copies the group's two channels into a ring, and a thread of ours plays the ring
//! on channels 3 and 4 of the pad's 4-channel USB sink ([`super::pad_audio`]). Channels 1 and 2
//! are the pad's speaker: silent, or the speaker group's ring. Wired only: Bluetooth carries no
//! pad audio here.
//!
//! Gain: the title gives haptics +14 dB on PC with a PS5 pad and +20 dB on the PS5; the Xbox
//! build applies neither. Default +8 dB (the group peaks near -5 dBFS in play, so +14 clips the
//! loudest events); `NATIV64_DS_HAPTICS_GAIN_DB` overrides it.
//!
//! Ported from larp (`crates/larp-hle/src/modules/gameinput/haptics.rs`, Windows, from
//! lobomfz/VIctory-xmem#273) and PengVIn (`crates/pengvin-loader/src/haptics.rs`, Linux),
//! both GPL-3.0. `NATIV64_DS_HAPTICS=1` asks for it (the launcher's default).

use super::pad_audio::{wired_dualsense_card, Backend, Player};
use crate::image_patch::{PatchSet, Patcher, Regs};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// The mixer's per-group output step and its first 17 bytes (`push rsi; push rdi; push rbx;
/// sub rsp, 0xa0; mov rsi, [rcx+0x7b0]`, position independent).
const OUTPUT_STEP: u32 = 0x4e5_9960;
const OUTPUT_PROLOGUE: [u8; 17] = [
    0x56, 0x57, 0x53, 0x48, 0x81, 0xec, 0xa0, 0x00, 0x00, 0x00, 0x48, 0x8b, 0xb1, 0xb0, 0x07, 0x00, 0x00,
];
/// The mix group manager (a pointer) and the `PadHaptics` group's index (u16).
pub(super) const MANAGER: usize = 0xa92_4088;
const PAD_HAPTICS_ID: usize = 0xaa3_6944;
/// In the manager: the group count (u32) and the groups (pointer); a group's size.
const GROUP_COUNT: usize = 0x14;
pub(super) const GROUPS: usize = 0x18;
pub(super) const GROUP_SIZE: usize = 0x820;
const GROUP_BUFFERS: usize = 0x670;
const GROUP_CHANNELS: usize = 0x7d0;

/// Samples per channel in a mixer frame.
const FRAME: usize = 256;
const RATE: u32 = 48_000;
const RING: usize = 4096;
/// Older frames are dropped beyond this: the pad lags the title by at most ~43 ms.
const BACKLOG: usize = 2048;
const GAIN_DB: f32 = 8.0;

static BASE: AtomicUsize = AtomicUsize::new(0);
static PLAYING: AtomicBool = AtomicBool::new(false);
/// The speaker group's sounds go to the pad's speaker ([`super::pad_speaker`] placed).
static SPEAKER: AtomicBool = AtomicBool::new(false);

struct Ring {
    data: Box<[[f32; 2]]>,
    start: usize,
    len: usize,
}

impl Ring {
    fn new(capacity: usize) -> Self {
        Self { data: vec![[0.0; 2]; capacity].into_boxed_slice(), start: 0, len: 0 }
    }

    fn push(&mut self, left: &[f32], right: &[f32]) {
        let cap = self.data.len();
        for (&l, &r) in left.iter().zip(right) {
            if self.len == cap {
                self.start = (self.start + 1) % cap;
                self.len -= 1;
            }
            self.data[(self.start + self.len) % cap] = [l, r];
            self.len += 1;
        }
    }

    fn pop_into(&mut self, out: &mut [[f32; 2]]) -> usize {
        let n = out.len().min(self.len);
        let cap = self.data.len();
        for (i, o) in out[..n].iter_mut().enumerate() {
            *o = self.data[(self.start + i) % cap];
        }
        self.start = (self.start + n) % cap;
        self.len -= n;
        n
    }

    fn trim(&mut self, max: usize) {
        if self.len > max {
            let extra = self.len - max;
            self.start = (self.start + extra) % self.data.len();
            self.len = max;
        }
    }

    fn clear(&mut self) {
        self.start = 0;
        self.len = 0;
    }
}

struct Rings {
    haptic: Ring,
    speaker: Ring,
}

static RINGS: std::sync::LazyLock<Mutex<Rings>> =
    std::sync::LazyLock::new(|| Mutex::new(Rings { haptic: Ring::new(RING), speaker: Ring::new(RING) }));

fn rings() -> std::sync::MutexGuard<'static, Rings> {
    RINGS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether the launcher asked for haptics (and pads are on).
pub fn requested() -> bool {
    super::host::Mode::parse(std::env::var("NATIV64_PAD").ok().as_deref()) != super::host::Mode::Off
        && std::env::var("NATIV64_DS_HAPTICS").as_deref() == Ok("1")
}

/// Whether the pad's audio is playing now (the speaker routing follows it).
pub(super) fn playing() -> bool {
    PLAYING.load(Ordering::Acquire)
}

/// The `PadHaptics` group, from the title's globals.
///
/// # Safety
/// The title's image is mapped at `base` and its mixer runs.
unsafe fn pad_haptics_group(base: usize) -> Option<usize> {
    // SAFETY: globals of the mapped image; the manager and its groups are the title's, alive
    // while its mixer runs.
    unsafe {
        let manager = std::ptr::read_volatile((base + MANAGER) as *const usize);
        if manager == 0 {
            return None;
        }
        let id = std::ptr::read_volatile((base + PAD_HAPTICS_ID) as *const u16);
        let count = std::ptr::read_volatile((manager + GROUP_COUNT) as *const u32);
        let groups = std::ptr::read_volatile((manager + GROUPS) as *const usize);
        (id != 0xffff && u32::from(id) < count && groups != 0).then(|| groups + usize::from(id) * GROUP_SIZE)
    }
}

/// Copies a group's two channels into `ring`.
///
/// # Safety
/// `group` is a live mix group of the title's, in its output step.
unsafe fn take(group: usize, speaker: bool) {
    // SAFETY: fields of the title's group; its buffers hold FRAME floats each.
    unsafe {
        let channels = std::ptr::read_volatile((group + GROUP_CHANNELS) as *const u32) as usize;
        if channels == 0 || channels > 16 {
            return;
        }
        let buffers = (group + GROUP_BUFFERS) as *const *const f32;
        let left = *buffers;
        let right = if channels >= 2 { *buffers.add(1) } else { left };
        if left.is_null() || right.is_null() {
            return;
        }
        let left = std::slice::from_raw_parts(left, FRAME);
        let right = std::slice::from_raw_parts(right, FRAME);
        let mut r = rings();
        if PLAYING.load(Ordering::Acquire) {
            let ring = if speaker { &mut r.speaker } else { &mut r.haptic };
            ring.push(left, right);
        }
    }
}

/// In front of the mixer's output step: `rcx` is the group.
unsafe extern "win64" fn before_output_step(regs: *mut Regs) {
    if !PLAYING.load(Ordering::Acquire) {
        return;
    }
    // SAFETY: the thunk's saved registers; the title's group on its mixer thread.
    unsafe {
        let group = (*regs).rcx as usize;
        let base = BASE.load(Ordering::Relaxed);
        if pad_haptics_group(base) == Some(group) {
            take(group, false);
        } else if SPEAKER.load(Ordering::Relaxed) && super::pad_speaker::group() == Some(group) {
            take(group, true);
        }
    }
}

fn gain() -> f32 {
    let db = std::env::var("NATIV64_DS_HAPTICS_GAIN_DB")
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|d| d.is_finite() && (-40.0..=30.0).contains(d))
        .unwrap_or(GAIN_DB);
    10f32.powf(db / 20.0)
}

/// Haptics on channels 3 and 4 (with `gain`, clamped), speaker on 1 and 2.
fn interleave(haptic: &[[f32; 2]], speaker: &[[f32; 2]], gain: f32, out: &mut [[f32; 4]]) {
    out.fill([0.0; 4]);
    for (frame, o) in haptic.iter().zip(&mut *out) {
        o[2] = (frame[0] * gain).clamp(-1.0, 1.0);
        o[3] = (frame[1] * gain).clamp(-1.0, 1.0);
    }
    for (frame, o) in speaker.iter().zip(out) {
        o[0] = frame[0].clamp(-1.0, 1.0);
        o[1] = frame[1].clamp(-1.0, 1.0);
    }
}

/// Places the mixer hook (and the speaker routing when asked) and starts the player. Before the
/// title runs; on the reviewed build only (the prologue is checked).
pub fn place(p: &mut Patcher) -> Result<&'static str, String> {
    if !requested() {
        return Err("not requested".into());
    }
    if BASE.load(Ordering::Relaxed) != 0 {
        return Err("already placed".into());
    }
    let base = p.base() as usize;
    if (OUTPUT_STEP as usize + OUTPUT_PROLOGUE.len()).max(PAD_HAPTICS_ID + 2).max(MANAGER + 8) > p.size() {
        return Err("image too small".into());
    }
    let patch = p
        .hook_entry("pad-haptics.output-step", OUTPUT_STEP, &OUTPUT_PROLOGUE, before_output_step)
        .ok_or("no room for the mixer hook")?;
    BASE.store(base, Ordering::Relaxed);
    p.apply(&PatchSet { name: "pad-haptics".into(), patches: vec![patch] }).map_err(|why| {
        BASE.store(0, Ordering::Relaxed);
        why.to_string()
    })?;
    let speaker = match super::pad_speaker::place(p) {
        Ok(()) => true,
        Err(why) => {
            if super::pad_speaker::requested() {
                eprintln!("nativ64: DualSense speaker routing not placed: {why}");
            }
            false
        }
    };
    SPEAKER.store(speaker, Ordering::Relaxed);
    if let Err(e) = std::thread::Builder::new().name("nativ64-haptics".into()).spawn(play) {
        return Err(format!("player thread: {e}"));
    }
    Ok(if speaker { "DualSense haptics and speaker (wired)" } else { "DualSense haptics (wired)" })
}

fn play() {
    let backend = match Backend::load() {
        Ok(b) => b,
        Err(why) => {
            eprintln!("nativ64: DualSense haptics off: {why}");
            return;
        }
    };
    let gain = gain();
    let mut said = String::new();
    loop {
        let result = wired_dualsense_card()
            .ok_or_else(|| "no wired DualSense".to_string())
            .and_then(|card| Ok((card, Player::open(&backend, card, RATE, c"DualSense haptics")?)));
        match result {
            Ok((card, mut player)) => {
                said.clear();
                let why = play_on(card, &mut player, gain);
                PLAYING.store(false, Ordering::Release);
                let mut r = rings();
                r.haptic.clear();
                r.speaker.clear();
                drop(r);
                eprintln!("nativ64: DualSense haptics stopped ({why})");
            }
            Err(why) => {
                if why != said {
                    eprintln!("nativ64: DualSense haptics waiting: {why}");
                    said = why;
                }
            }
        }
        std::thread::sleep(Duration::from_secs(2));
    }
}

fn play_on(card: u32, player: &mut Player<'_>, gain: f32) -> String {
    let (mut haptic, mut speaker) = ([[0.0f32; 2]; FRAME], [[0.0f32; 2]; FRAME]);
    let mut buffer = [[0.0f32; 4]; FRAME];
    let mut next_scan = Instant::now() + Duration::from_secs(1);
    loop {
        let written = player.play(&mut buffer, |out| {
            let want = out.len();
            let mut r = rings();
            r.haptic.trim(BACKLOG);
            r.speaker.trim(BACKLOG);
            let h = r.haptic.pop_into(&mut haptic[..want]);
            let s = r.speaker.pop_into(&mut speaker[..want]);
            drop(r);
            interleave(&haptic[..h], &speaker[..s], gain, out);
        });
        let written = match written {
            Ok(n) => n,
            Err(why) => return why,
        };
        if !PLAYING.swap(true, Ordering::AcqRel) {
            eprintln!(
                "nativ64: DualSense haptics playing on sound card {card} (gain {:+.1} dB{})",
                20.0 * gain.log10(),
                if SPEAKER.load(Ordering::Relaxed) { ", speaker sounds on the pad" } else { "" }
            );
        }
        if Instant::now() >= next_scan {
            if wired_dualsense_card() != Some(card) {
                return "the pad was unplugged".into();
            }
            next_scan = Instant::now() + Duration::from_secs(1);
        }
        if written == 0 {
            std::thread::sleep(Duration::from_millis(2));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ring_keeps_the_newest_frames() {
        let mut r = Ring::new(4);
        r.push(&[1.0, 2.0, 3.0], &[-1.0, -2.0, -3.0]);
        r.push(&[4.0, 5.0], &[-4.0, -5.0]);
        let mut out = [[0.0; 2]; 8];
        assert_eq!(r.pop_into(&mut out), 4);
        assert_eq!(out[0], [2.0, -2.0]);
        assert_eq!(out[3], [5.0, -5.0]);
        r.push(&[1.0; 4], &[1.0; 4]);
        r.trim(1);
        assert_eq!(r.pop_into(&mut out), 1);
    }

    #[test]
    fn haptics_go_to_channels_three_and_four() {
        let mut out = [[9.0; 4]; 3];
        interleave(&[[0.5, -0.25], [0.9, 0.9]], &[[0.1, 0.2]], 2.0, &mut out);
        assert_eq!(out[0], [0.1, 0.2, 1.0, -0.5]);
        assert_eq!(out[1], [0.0, 0.0, 1.0, 1.0], "clamped");
        assert_eq!(out[2], [0.0; 4], "nothing queued: silence");
    }

    #[test]
    fn the_output_step_prologue_is_whole_instructions_with_room_for_a_jump() {
        assert!(OUTPUT_PROLOGUE.len() >= 5);
        assert_eq!(&OUTPUT_PROLOGUE[..3], &[0x56, 0x57, 0x53]);
    }
}
