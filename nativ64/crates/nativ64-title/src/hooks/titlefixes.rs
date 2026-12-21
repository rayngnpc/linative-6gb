//! Fixes for bugs in the title's own logic that the console has too: AI
//! states that never end, timeouts with a misplaced parenthesis, elapsed
//! time read twice, weather timers that wrap. Off by default, since a
//! console player never saw the fixed behaviour: `NATIV64_TITLE_FIXES=1`.
//!
//! A fix is byte writes, or a stub: the expected instructions at a site
//! become a `jmp` to code placed near the image (the stub's own copy of
//! them, changed), which ends with a jump back to the instruction after
//! the site. No stub reads memory relative to rip, and every expected byte
//! is checked before anything is written.
use nativ64::image_patch::{Patch, PatchSet, Patcher, rel32};

enum Write {
    /// RVA, expected bytes, new bytes.
    Bytes(u32, &'static [u8], &'static [u8]),
    /// RVA, expected bytes (at least 5), the stub's code before its jump back.
    Stub(u32, &'static [u8], &'static [u8]),
}

struct Fix {
    name: &'static str,
    writes: &'static [Write],
}

const FIXES: &[Fix] = &[
    // A buddy dropping a weapon falls back to a valid slot.
    Fix { name: "ai.buddy-weapon-drop-slot-fallback", writes: &[
        Write::Bytes(0x4aef9d1, &[0x48, 0x8d, 0x0d, 0x28, 0x6f, 0x0c, 0x06], &[0x49, 0x8b, 0x0f, 0x90, 0x90, 0x90, 0x90]),
        Write::Bytes(0x4aefa20, &[0x48, 0x8d, 0x05, 0xd9, 0x6e, 0x0c, 0x06], &[0x49, 0x8b, 0x07, 0x90, 0x90, 0x90, 0x90]),
    ] },
    // Combat speed controller interpolates between its two curve points instead of dividing by zero.
    Fix { name: "ai.combat-speed-controller-lerp", writes: &[
        Write::Stub(0x2e8152d, &[0xc4, 0xc1, 0x7a, 0x10, 0x08, 0xc4, 0xc1, 0x7a, 0x10, 0x50, 0x04, 0x44, 0x8b, 0x41, 0x20, 0x8b, 0x41, 0x24, 0xc5, 0xfa, 0x5c, 0xc1, 0xc5, 0xf2, 0x5c, 0xc9, 0xc5, 0xfa, 0x5e, 0xc9, 0xc5, 0xf8, 0x57, 0xc0, 0xc5, 0xf2, 0x5f, 0xc8], &[0xc4, 0xc1, 0x7a, 0x10, 0x08, 0xc4, 0xc1, 0x7a, 0x10, 0x50, 0x04, 0xc5, 0xfa, 0x10, 0x20, 0xc5, 0xfa, 0x10, 0x68, 0x04, 0x44, 0x8b, 0x41, 0x20, 0x8b, 0x41, 0x24, 0xc5, 0xfa, 0x5c, 0xc1, 0xc5, 0xda, 0x5c, 0xc9, 0xc5, 0xfa, 0x5e, 0xc9, 0xc5, 0xf8, 0x57, 0xc0, 0xc5, 0xf2, 0x5f, 0xc8]),
        Write::Bytes(0x2e8155b, &[0xc5, 0xea, 0x5c, 0xca], &[0xc5, 0xd2, 0x5c, 0xca]),
    ] },
    // Fish wander keeps its target height.
    Fix { name: "ai.fish-swim-wander-z", writes: &[
        Write::Bytes(0x38bcd7c, &[0x76, 0x0b], &[0xeb, 0x0b]),
    ] },
    // Ped memory reads the elapsed time once, not twice.
    Fix { name: "ai.ped-memory-double-elapsed", writes: &[
        Write::Bytes(0x1a5cdd6, &[0x89, 0xc1, 0xe8, 0xe3, 0x38, 0x36, 0x03], &[0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90]),
    ] },
    // Robbery memory reads the elapsed time once, not twice.
    Fix { name: "ai.robbery-memory-double-elapsed", writes: &[
        Write::Bytes(0x2dfeac2, &[0x89, 0xc1, 0xe8, 0xf7, 0x1b, 0xfc, 0x01], &[0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90]),
    ] },
    // Sports navigation timeout check with the parenthesis where it belongs.
    Fix { name: "ai.sports-nav-timeout", writes: &[
        Write::Bytes(0x2c57356, &[0x31, 0xd2, 0x3d, 0xe9, 0x03, 0x00, 0x00, 0x0f, 0x93, 0xc2, 0xe8, 0x6b, 0x93, 0x16, 0x02, 0xeb, 0x7a], &[0x89, 0xc2, 0xe8, 0x73, 0x93, 0x16, 0x02, 0x3d, 0xe9, 0x03, 0x00, 0x00, 0x73, 0x1c, 0xeb, 0x7f, 0x90]),
    ] },
    // Wanted-level evasion sound timeout check with the parenthesis where it belongs.
    Fix { name: "ai.wanted-evasion-sound-timeout", writes: &[
        Write::Bytes(0x1b1f465, &[0x31, 0xd2, 0x3b, 0x1d, 0xe3, 0x53, 0x32, 0x08, 0x89, 0xf1, 0x0f, 0x92, 0xc2, 0xe8, 0x59, 0x12, 0x2a, 0x03, 0x89, 0xc1, 0xb0, 0x01, 0x85, 0xc9, 0x75, 0xba, 0xeb, 0xb6], &[0x89, 0xf1, 0x89, 0xda, 0xe8, 0x62, 0x12, 0x2a, 0x03, 0x3b, 0x05, 0xdc, 0x53, 0x32, 0x08, 0x0f, 0x92, 0xc0, 0x0f, 0xb6, 0xc0, 0xeb, 0xbd, 0x90, 0x90, 0x90, 0x90, 0x90]),
    ] },
    // Sweat decays again after a script set it.
    Fix { name: "gameplay.ped-sweat-no-lock", writes: &[
        Write::Bytes(0x214451d, &[0xc6, 0x80, 0x68, 0x03, 0x00, 0x00, 0x01], &[0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90]),
    ] },
    // Sibling stunt jumps update their own stats.
    Fix { name: "gameplay.stuntjump-sibling-stats", writes: &[
        Write::Bytes(0x3312463, &[0x48, 0x8b, 0x7e, 0x58, 0x48, 0x8d, 0x04, 0x40, 0x48, 0x8d, 0x74, 0x24, 0x30, 0x48, 0x8d, 0x1c, 0xc7, 0x44, 0x8b, 0x77, 0x0c, 0x4d, 0x85, 0xf6, 0x74, 0x4c, 0x4c, 0x8b, 0x7f, 0x10, 0x49, 0xc1, 0xe6, 0x02, 0x45, 0x31, 0xe4, 0x47, 0x8b, 0x04, 0x27, 0x45, 0x85, 0xc0, 0x75, 0x0b, 0x49, 0x83, 0xc4, 0x04, 0x4d, 0x39, 0xe6, 0x75, 0xee, 0xeb, 0x2d, 0x48, 0x89, 0xf1, 0xba, 0xef, 0xbf, 0x64, 0x91, 0x41, 0xb9, 0x8b, 0x02, 0x09, 0xd6, 0xe8, 0x21, 0xe3, 0xe6, 0xfc, 0x48, 0x89, 0xf1, 0xe8, 0x69, 0x0f, 0x58, 0x02, 0x8b, 0x17, 0x09, 0xc2, 0x39, 0xd0, 0x74, 0xd2, 0x48, 0x89, 0xf1, 0xe8, 0x39, 0x1f, 0x5b, 0x02, 0xeb, 0xc8, 0x48, 0x83, 0xc7, 0x18, 0x48, 0x39, 0xdf, 0x75, 0xa2], &[0x48, 0x89, 0xfd, 0x48, 0x8b, 0x7e, 0x58, 0x48, 0x8d, 0x04, 0x40, 0x48, 0x8d, 0x1c, 0xc7, 0x44, 0x8b, 0x77, 0x0c, 0x4d, 0x85, 0xf6, 0x74, 0x33, 0x4c, 0x8b, 0x7f, 0x10, 0x49, 0xc1, 0xe6, 0x02, 0x45, 0x31, 0xe4, 0x43, 0x8b, 0x14, 0x27, 0x85, 0xd2, 0x74, 0x17, 0x0f, 0xb6, 0x07, 0x88, 0x44, 0x24, 0x20, 0x48, 0x89, 0xe9, 0x44, 0x8b, 0x46, 0x18, 0x44, 0x8b, 0x4e, 0x14, 0xe8, 0xcb, 0x00, 0x00, 0x00, 0x49, 0x83, 0xc4, 0x04, 0x4d, 0x39, 0xe6, 0x75, 0xd8, 0x48, 0x83, 0xc7, 0x18, 0x48, 0x39, 0xdf, 0x75, 0xbb, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90]),
    ] },
    // Water timecycle refresh.
    Fix { name: "physics.water-timecycle-refresh", writes: &[
        Write::Bytes(0x2e787e5, &[0xc5, 0xfa, 0x10, 0x05, 0x77, 0x2f, 0xcd, 0x07, 0x48, 0x89, 0xce, 0xc5, 0xfa, 0x11, 0x81, 0xc0, 0x16, 0x44, 0x00], &[0x48, 0x89, 0xce, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90]),
        Write::Stub(0x2e78806, &[0xc5, 0xfa, 0x11, 0x86, 0xc0, 0x16, 0x44, 0x00, 0xc5, 0xfa, 0x5c, 0xc0], &[0xc5, 0xfa, 0x10, 0x96, 0xc0, 0x16, 0x44, 0x00, 0xc5, 0xfa, 0x11, 0x86, 0xc0, 0x16, 0x44, 0x00, 0xc5, 0xfa, 0x5c, 0xc2]),
    ] },
    // GPS turn lookup passes the node index, not the slot.
    Fix { name: "ui.gps-turn-node-index", writes: &[
        Write::Stub(0x2a7b3c4, &[0x48, 0x8b, 0x4c, 0x24, 0x78, 0x44, 0x89, 0xfa], &[0x48, 0x8b, 0x4c, 0x24, 0x78, 0x48, 0x8b, 0x41, 0x78, 0x44, 0x89, 0xfa, 0x48, 0xc1, 0xe2, 0x04, 0x8b, 0x14, 0x10]),
    ] },
    // Traffic speed ramp-down reads the right variable.
    Fix { name: "vehicles.traffic-speed-ramp-down", writes: &[
        Write::Bytes(0x51b7630, &[0xc5, 0xfa, 0xc2, 0xd2, 0x01, 0xc4, 0xe3, 0x79, 0x4a, 0xc1, 0x20], &[0xc5, 0xfa, 0x5f, 0xc2, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90]),
    ] },
    // Turret yaw stays within its limits.
    Fix { name: "weapons.turret-yaw-clamp", writes: &[
        Write::Stub(0x12e7834, &[0xc5, 0xf8, 0x28, 0x54, 0x24, 0x20, 0xc5, 0xea, 0x5d, 0xd3, 0xc5, 0xe2, 0xc2, 0xd9, 0x01, 0xc4, 0xe3, 0x69, 0x4a, 0xc9, 0x30], &[0xc5, 0xf8, 0x28, 0x54, 0x24, 0x20, 0xc5, 0xea, 0x5d, 0xd3, 0xc5, 0xe2, 0xc2, 0xd9, 0x01, 0xc4, 0xe3, 0x69, 0x4a, 0xc9, 0x30, 0x0f, 0xb6, 0x86, 0xd4, 0x00, 0x00, 0x00, 0xc5, 0xd2, 0x5d, 0xac, 0xc6, 0xc8, 0x00, 0x00, 0x00, 0xc5, 0xd2, 0x5f, 0xac, 0xc6, 0xc4, 0x00, 0x00, 0x00]),
    ] },
    // Weather blend rate limiter. The blend (+0x5384ee0) stores the new value before it reads the
    // old one, so its 0.1-a-second limit measures `new - new` and never acts: the old value goes
    // to xmm5 first and the limit steps from it. Of the four updates that ask for the limit,
    // +0x1f6d0b0 scales +0xab4626c after the blend (+0x1f6d20e) and stores the product back
    // (+0x1f6d228), so with a working limit the next frame would step from the scaled value and
    // the factor would compound frame on frame: that one asks for no limit (+0x1f6d11e), as it
    // always had in effect.
    Fix { name: "weather.blend-float-rate-limit", writes: &[
        Write::Bytes(0x1f6d11e, &[0xc6, 0x44, 0x24, 0x20, 0x01], &[0xc6, 0x44, 0x24, 0x20, 0x00]),
        Write::Stub(0x5384f07, &[0xc5, 0xfa, 0x11, 0x01, 0x84, 0xc0], &[0xc5, 0xfa, 0x10, 0x29, 0xc5, 0xfa, 0x11, 0x01, 0x84, 0xc0]),
        Write::Bytes(0x5384f2a, &[0xc5, 0xfa, 0x5c, 0xd0], &[0xc5, 0xfa, 0x5c, 0xd5]),
        Write::Bytes(0x5384f57, &[0xc5, 0xfa, 0x58, 0xc1], &[0xc5, 0xd2, 0x58, 0xc1]),
    ] },
    // CLEAR_WEATHER_TYPE_PERSIST (+0x3eb8510) does nothing while no weather is forced, yet a
    // script's timed change started with "persist after" then forces its weather when it ends
    // and nothing lets go of it. With no weather forced it now clears that flag (+0xab461c5), so
    // the change ends handed back to the schedule; a forced weather is handed back as before.
    Fix { name: "weather.clear-persist-ends-timed-change", writes: &[
        Write::Bytes(0x3eb8516,
            &[0x85, 0xc9, 0x78, 0x07, 0xb2, 0x01, 0xe9, 0xef, 0x86, 0x4b, 0xfe, 0xc3, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc],
            // test ecx, ecx; jns hand-back; mov byte [+0xab461c5], 0; ret; hand-back: mov dl, 1; jmp +0x2370c10
            &[0x85, 0xc9, 0x79, 0x08, 0xc6, 0x05, 0xa4, 0xdc, 0xc8, 0x06, 0x00, 0xc3, 0xb2, 0x01, 0xe9, 0xe7, 0x86, 0x4b, 0xfe]),
    ] },
    // Weather override timer and clock offset.
    Fix { name: "weather.override-timer-and-offset", writes: &[
        Write::Stub(0x2371b90, &[0xc4, 0xe2, 0x79, 0x18, 0x1d, 0x3f, 0x53, 0xc5, 0x03, 0xc5, 0xe8, 0x57, 0xd2], &[0xc4, 0xe2, 0x79, 0x18, 0xde, 0xc5, 0xe8, 0x57, 0xd2, 0x84, 0xc0, 0x75, 0x04, 0xc5, 0xf8, 0x57, 0xc0]),
        Write::Stub(0x2371bb6, &[0xc5, 0xca, 0x5d, 0xc8, 0xc5, 0xfa, 0xc2, 0xc2, 0x01, 0xc5, 0xca, 0x5c, 0xc9, 0xc4, 0xe3, 0x71, 0x4a, 0xc3, 0x00], &[0xc5, 0xf8, 0x2e, 0xd1, 0x73, 0x15, 0xc5, 0xca, 0x5d, 0xc8, 0xc5, 0xfa, 0xc2, 0xc2, 0x01, 0xc5, 0xca, 0x5c, 0xc9, 0xc4, 0xe3, 0x71, 0x4a, 0xc3, 0x00, 0xeb, 0x04, 0xc5, 0xf8, 0x28, 0xc6]),
    ] },
    // Weather previous-day index wraps on day 0 instead of underflowing.
    Fix { name: "weather.prev-day-wrap", writes: &[
        Write::Stub(0x2370f28, &[0xff, 0xc8, 0x31, 0xd2, 0xf7, 0xf1], &[0x01, 0xc8, 0xff, 0xc8, 0x31, 0xd2, 0xf7, 0xf1]),
    ] },
    // Weather schedule seek clears the forced flag.
    Fix { name: "weather.seek-schedule-clear-forced", writes: &[
        Write::Bytes(0x2370caa, &[0x74, 0x1e], &[0x74, 0xf5]),
    ] },
];

/// The schedule's time of day: the weather's schedule reads the world clock shifted by
/// `DAY_OFFSET` whole days and `TIME_OFFSET` (a fraction of a day), and so does the expiry of a
/// hold (+0x23710a0: the clock plus `DAY_OFFSET` days plus `trunc(TIME_OFFSET * 86400)` seconds,
/// against the hold's end at +0xab461c8). The release from a forced weather (+0x2371b40) leaves
/// both out: it writes the hold's end from the unshifted clock (+0x2371de8) and probes the
/// schedule ahead of it without `TIME_OFFSET` (+0x2371c83, +0x2371ce8), and the hand-back's look
/// at the schedule (+0x2370e5a, called from +0x2370c10) leaves `TIME_OFFSET` out too. A weather
/// handed back sets the offsets anywhere in a schedule's span, so after a mission the weather
/// can stand still for days of the world's clock or turn over at once. The three stubs shift
/// those reads as the title's own live weather (+0x2370fd8) and hold expiry do.
mod schedule {
    /// The world clock, a date-time of 32 bytes (the date's fields at +4, +8, +0xc).
    pub const CLOCK: u64 = 0xab5_cdc0;
    pub const DAY_OFFSET: u64 = 0xab4_6140;
    pub const TIME_OFFSET: u64 = 0xab4_6144;
    /// 24.0 and 86400.0, the title's own constants.
    pub const HOURS_PER_DAY: u64 = 0x615_aec0;
    pub const SECONDS_PER_DAY: u64 = 0x615_aec4;
    pub const ADD_SECONDS: u64 = 0x51a_cfb0;
    pub const ADD_DAYS: u64 = 0x51a_d0a0;
    pub const DATE_INIT: u64 = 0x51a_cd00;
    pub const TIME_INIT: u64 = 0x4eb_b6e0;
    pub const SET_DATE: u64 = 0x51a_cd40;
    pub const SET_TIME: u64 = 0x189_5250;
    /// The schedule `xmm0` hours from the clock (rdx scratch, r8 out).
    pub const EVAL_AT_HOURS: u64 = 0x158_1280;

    /// +0x2370e40's `call +0x1581280; nop; add rsp, 38h; ret`.
    pub const LOOK: (u32, &[u8]) = (0x237_0e5a, &[0xe8, 0x21, 0x04, 0x21, 0xff, 0x90, 0x48, 0x83, 0xc4, 0x38, 0xc3]);
    /// The release's two `vzeroupper; call +0x51acfb0` (add_seconds) of its probes ahead.
    pub const PROBES: [(u32, &[u8]); 2] = [
        (0x237_1c83, &[0xc5, 0xf8, 0x77, 0xe8, 0x25, 0xb3, 0xe3, 0x02]),
        (0x237_1ce8, &[0xc5, 0xf8, 0x77, 0xe8, 0xc0, 0xb2, 0xe3, 0x02]),
    ];
    /// The release's hold: `lea rbx, [rsp+70h]; mov rdx, rdi; mov rcx, rbx; call +0x30136a0`
    /// (the clock's date with the segment's end time) and `lea rcx, [+0xab5cdc0]` (the clock,
    /// which the compare after it reads).
    pub const HOLD: (u32, &[u8]) = (0x237_1de8, &[
        0x48, 0x8d, 0x5c, 0x24, 0x70, 0x48, 0x89, 0xfa, 0x48, 0x89, 0xd9, 0xe8, 0xa8, 0x18, 0xca, 0x00,
        0x48, 0x8d, 0x0d, 0xc1, 0xaf, 0x7e, 0x08,
    ]);
    pub const HOLD_CALL: usize = 11;
    pub const HOLD_LEA: usize = 16;

    fn mov_rax(to: u64) -> [u8; 10] {
        let mut out = [0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0];
        out[2..].copy_from_slice(&to.to_le_bytes());
        out
    }

    /// In place of add_seconds(rcx date-time, edx seconds): adds `trunc(TIME_OFFSET * 86400)`
    /// to the seconds and goes on to the title's. Only rax and xmm0 change; no stack.
    pub fn probe(base: u64) -> Vec<u8> {
        let mut c = mov_rax(base + TIME_OFFSET).to_vec();
        c.extend([0xc5, 0xfa, 0x10, 0x00]); // vmovss xmm0, [rax]
        c.extend(mov_rax(base + SECONDS_PER_DAY));
        c.extend([0xc5, 0xfa, 0x59, 0x00]); // vmulss xmm0, xmm0, [rax]
        c.extend([0xc5, 0xfa, 0x2c, 0xc0]); // vcvttss2si eax, xmm0
        c.extend([0x01, 0xc2]); // add edx, eax
        c.extend(mov_rax(base + ADD_SECONDS));
        c.extend([0xff, 0xe0]); // jmp rax
        c
    }

    /// In place of the schedule `xmm0` hours ahead: adds `TIME_OFFSET * 24` to the hours, as the
    /// live weather reads it, and goes on to the title's. Only rax and xmm1 change; no stack.
    pub fn look(base: u64) -> Vec<u8> {
        let mut c = mov_rax(base + TIME_OFFSET).to_vec();
        c.extend([0xc5, 0xfa, 0x10, 0x08]); // vmovss xmm1, [rax]
        c.extend(mov_rax(base + HOURS_PER_DAY));
        c.extend([0xc5, 0xf2, 0x59, 0x08]); // vmulss xmm1, xmm1, [rax]
        c.extend([0xc5, 0xfa, 0x58, 0xc1]); // vaddss xmm0, xmm0, xmm1
        c.extend(mov_rax(base + EVAL_AT_HOURS));
        c.extend([0xff, 0xe0]); // jmp rax
        c
    }

    /// push rsi, rdi, rbx; sub rsp, 20h, and its unwind info (version 1, 7-byte prologue, 4
    /// codes, no frame register).
    pub const PROLOGUE: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20];
    pub const UNWIND: [u8; 12] = [0x01, 0x07, 0x04, 0x00, 0x07, 0x32, 0x03, 0x30, 0x02, 0x70, 0x01, 0x60];

    /// In place of +0x30136a0 (rcx date-time out, rdx time): the same steps (date init, time
    /// init, the date set from the clock's, the time set), with the clock's date shifted as the
    /// hold's expiry shifts it, into `shifted`, which the compare after the call then reads in
    /// place of the clock. Returns rcx, as the title's does. It calls the title, so it has an
    /// unwind entry ([`with_unwind`]).
    pub fn hold(base: u64, shifted: u64) -> Vec<u8> {
        let call = |c: &mut Vec<u8>, to: u64| {
            c.extend(mov_rax(base + to));
            c.extend([0xff, 0xd0]); // call rax
        };
        let mut c = PROLOGUE.to_vec();
        c.extend([0x48, 0x89, 0xcf]); // mov rdi, rcx
        c.extend([0x48, 0x89, 0xd6]); // mov rsi, rdx
        c.extend([0x48, 0xbb]); // mov rbx, shifted
        c.extend(shifted.to_le_bytes());
        c.extend(mov_rax(base + CLOCK));
        c.extend([0xc5, 0xfc, 0x10, 0x00]); // vmovups ymm0, [rax]
        c.extend([0xc5, 0xfc, 0x11, 0x03]); // vmovups [rbx], ymm0
        c.extend([0xc5, 0xf8, 0x77]); // vzeroupper
        c.extend([0x48, 0x89, 0xd9]); // mov rcx, rbx
        c.extend(mov_rax(base + DAY_OFFSET));
        c.extend([0x8b, 0x10]); // mov edx, [rax]
        call(&mut c, ADD_DAYS);
        c.extend(mov_rax(base + TIME_OFFSET));
        c.extend([0xc5, 0xfa, 0x10, 0x00]); // vmovss xmm0, [rax]
        c.extend(mov_rax(base + SECONDS_PER_DAY));
        c.extend([0xc5, 0xfa, 0x59, 0x00]); // vmulss xmm0, xmm0, [rax]
        c.extend([0xc5, 0xfa, 0x2c, 0xd0]); // vcvttss2si edx, xmm0
        c.extend([0x48, 0x89, 0xd9]); // mov rcx, rbx
        call(&mut c, ADD_SECONDS);
        c.extend([0x48, 0x89, 0xf9]); // mov rcx, rdi
        call(&mut c, DATE_INIT);
        c.extend([0x48, 0x8d, 0x4f, 0x10]); // lea rcx, [rdi+10h]
        call(&mut c, TIME_INIT);
        c.extend([0x48, 0x89, 0xf9]); // mov rcx, rdi
        c.extend([0x8b, 0x53, 0x04]); // mov edx, [rbx+4]
        c.extend([0x44, 0x8b, 0x43, 0x08]); // mov r8d, [rbx+8]
        c.extend([0x44, 0x8b, 0x4b, 0x0c]); // mov r9d, [rbx+0ch]
        call(&mut c, SET_DATE);
        c.extend([0x48, 0x8d, 0x4f, 0x10]); // lea rcx, [rdi+10h]
        c.extend([0x48, 0x89, 0xf2]); // mov rdx, rsi
        call(&mut c, SET_TIME);
        c.extend([0x48, 0x89, 0xf8]); // mov rax, rdi
        c.extend([0x48, 0x83, 0xc4, 0x20]); // add rsp, 20h
        c.extend([0x5b, 0x5f, 0x5e, 0xc3]); // pop rbx; pop rdi; pop rsi; ret
        c
    }

    /// `code`, its unwind info and one RUNTIME_FUNCTION covering it, all relative to the start;
    /// the bytes and where the entry is.
    pub fn with_unwind(code: Vec<u8>) -> (Vec<u8>, usize) {
        let info = code.len().next_multiple_of(4);
        let entry = info + UNWIND.len();
        let mut out = code.clone();
        out.resize(info, 0xcc);
        out.extend(UNWIND);
        for field in [0, code.len() as u32, info as u32] {
            out.extend(field.to_le_bytes());
        }
        (out, entry)
    }
}

/// The time-offset fix's stubs placed and its patches: the hand-back's look and the two
/// probes call their stubs, the hold's call goes to its stub (registered with its unwind entry)
/// and its `lea` of the clock to the shifted copy the stub writes.
fn time_offset(p: &mut Patcher, name: &str) -> Option<Vec<Patch>> {
    use schedule::*;
    let base = p.base();
    let call_at = |site: u64, to: u64| -> Option<[u8; 5]> {
        let mut c = [0xe8, 0, 0, 0, 0];
        c[1..].copy_from_slice(&rel32(site + 5, to)?);
        Some(c)
    };
    let look_stub = p.place_code(name, &look(base))?;
    let probe_stub = p.place_code(name, &probe(base))?;
    let shifted = p.room(name, 32, nativ64::image_patch::Room::Data)?;
    let (code, entry) = with_unwind(hold(base, shifted));
    let hold_stub = p.place_code(name, &code)?;
    if !nativ64::seh::add_function_table((hold_stub as usize) + entry, 1, hold_stub as usize) {
        eprintln!("nativ64-title: title fix {name}: the hold stub's unwind entry was refused");
        return None;
    }
    let mut patches = Vec::new();
    let mut looked = LOOK.1.to_vec();
    looked[..5].copy_from_slice(&call_at(base + u64::from(LOOK.0), look_stub)?);
    patches.push(Patch::new(name, LOOK.0, LOOK.1, &looked));
    for (rva, expect) in PROBES {
        let mut probed = expect.to_vec();
        probed[3..8].copy_from_slice(&call_at(base + u64::from(rva) + 3, probe_stub)?);
        patches.push(Patch::new(name, rva, expect, &probed));
    }
    let hold_at = base + u64::from(HOLD.0);
    let mut held = HOLD.1.to_vec();
    held[HOLD_CALL..HOLD_CALL + 5].copy_from_slice(&call_at(hold_at + HOLD_CALL as u64, hold_stub)?);
    held[HOLD_LEA + 3..HOLD_LEA + 7].copy_from_slice(&rel32(hold_at + HOLD_LEA as u64 + 7, shifted)?);
    patches.push(Patch::new(name, HOLD.0, HOLD.1, &held));
    Some(patches)
}

/// Fixes whose patches are built in code (stubs that need the image's base).
const BUILT: &[(&str, fn(&mut Patcher, &str) -> Option<Vec<Patch>>)] = &[
    ("weather.schedule-time-offset", time_offset),
];

/// The stub's code with its jump back to `resume`: `jmp [rip+0]` and the address.
fn stub_code(body: &[u8], resume: u64) -> Vec<u8> {
    let mut code = body.to_vec();
    code.extend([0xff, 0x25, 0, 0, 0, 0]);
    code.extend(resume.to_le_bytes());
    code
}

/// `jmp stub` at `site`, then `nop`s to `len` bytes.
fn jump_to(site: u64, stub: u64, len: usize) -> Option<Vec<u8>> {
    let mut j = vec![0xe9];
    j.extend(rel32(site + 5, stub)?);
    j.resize(len, 0x90);
    Some(j)
}

fn patches(p: &mut Patcher, fix: &Fix) -> Option<Vec<Patch>> {
    let base = p.base();
    fix.writes
        .iter()
        .map(|w| match *w {
            Write::Bytes(rva, expect, new) => Some(Patch::new(fix.name, rva, expect, new)),
            Write::Stub(rva, expect, body) => {
                let site = base + u64::from(rva);
                let stub = p.place_code(fix.name, &stub_code(body, site + expect.len() as u64))?;
                Some(Patch::new(fix.name, rva, expect, &jump_to(site, stub, expect.len())?))
            }
        })
        .collect()
}

fn on(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("1")
}

/// `NATIV64_TITLE_FIXES=1`.
pub(super) fn requested() -> bool {
    on(std::env::var("NATIV64_TITLE_FIXES").ok().as_deref())
}

/// Places every fix whose bytes are the title's; the number placed and of all.
pub(super) fn install(p: &mut Patcher, reviewed: bool) -> Result<(usize, usize), String> {
    if !on(std::env::var("NATIV64_TITLE_FIXES").ok().as_deref()) {
        return Err("off; NATIV64_TITLE_FIXES=1 turns them on".into());
    }
    if !reviewed {
        return Err("source PE SHA-256 does not match 1.0.2.1".into());
    }
    let mut placed = 0;
    let mut sets: Vec<(&str, Option<Vec<Patch>>)> = FIXES.iter().map(|fix| (fix.name, patches(p, fix))).collect();
    sets.extend(BUILT.iter().map(|&(name, build)| (name, build(p, name))));
    for (name, patches) in sets {
        let Some(patches) = patches else {
            eprintln!("nativ64-title: title fix {name}: no room for its stub");
            continue;
        };
        match p.apply(&PatchSet { name: name.into(), patches }) {
            Ok(_) => placed += 1,
            Err(why) => eprintln!("nativ64-title: title fix {name} not placed: {why}"),
        }
    }
    Ok((placed, FIXES.len() + BUILT.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_are_sound() {
        let mut spans = Vec::new();
        for fix in FIXES {
            for w in fix.writes {
                let (rva, len) = match *w {
                    Write::Bytes(rva, e, n) => {
                        assert_eq!(e.len(), n.len(), "{}", fix.name);
                        assert_ne!(e, n, "{}", fix.name);
                        (rva, e.len())
                    }
                    Write::Stub(rva, e, body) => {
                        assert!(e.len() >= 5, "{}", fix.name);
                        assert!(!body.is_empty(), "{}", fix.name);
                        (rva, e.len())
                    }
                };
                spans.push((rva, rva + len as u32, fix.name));
            }
        }
        for (rva, e) in schedule_sites() {
            spans.push((rva, rva + e.len() as u32, "weather.schedule-time-offset"));
        }
        spans.sort();
        for pair in spans.windows(2) {
            assert!(pair[0].1 <= pair[1].0, "{pair:x?}");
        }
    }

    fn schedule_sites() -> Vec<(u32, &'static [u8])> {
        let mut v = vec![schedule::LOOK, schedule::HOLD];
        v.extend(schedule::PROBES);
        v
    }

    #[test]
    fn schedule_stubs_are_sound() {
        use schedule::*;
        // The hold's call and lea are where the site says.
        assert_eq!(HOLD.1[HOLD_CALL], 0xe8);
        assert_eq!(&HOLD.1[HOLD_LEA..HOLD_LEA + 3], &[0x48, 0x8d, 0x0d]);
        // The lea names the clock from the site.
        let lea_end = u64::from(HOLD.0) + HOLD_LEA as u64 + 7;
        let disp = i32::from_le_bytes(HOLD.1[HOLD_LEA + 3..HOLD_LEA + 7].try_into().unwrap());
        assert_eq!((lea_end as i64 + i64::from(disp)) as u64, CLOCK);
        // Each call the stubs stand in for names the function they go on to.
        let call_to = |rva: u32, at: usize, bytes: &[u8]| {
            let end = u64::from(rva) + at as u64 + 5;
            (end as i64 + i64::from(i32::from_le_bytes(bytes[at + 1..at + 5].try_into().unwrap()))) as u64
        };
        assert_eq!(call_to(LOOK.0, 0, LOOK.1), EVAL_AT_HOURS);
        for (rva, e) in PROBES { assert_eq!(call_to(rva, 3, e), ADD_SECONDS); }
        assert_eq!(call_to(HOLD.0, HOLD_CALL, HOLD.1), 0x301_36a0);
        // The unwind info: version 1, the prologue's length, its codes from the last.
        assert_eq!(UNWIND[1] as usize, PROLOGUE.len());
        let (code, entry) = with_unwind(hold(0x1_4000_0000, 0x1_5000_0000));
        assert!(code.starts_with(&PROLOGUE) && entry % 4 == 0);
        let field = |i: usize| u32::from_le_bytes(code[entry + 4 * i..entry + 4 * i + 4].try_into().unwrap()) as usize;
        assert_eq!(field(0), 0);
        assert_eq!(&code[field(2)..field(2) + UNWIND.len()], &UNWIND);
        assert!(field(1) <= field(2) && code[field(1) - 1] == 0xc3);
        assert_eq!(code.len(), entry + 12);
        // Probe and look end in `jmp rax` to the title's function.
        for stub in [probe(0x1_4000_0000), look(0x1_4000_0000)] { assert!(stub.ends_with(&[0xff, 0xe0])); }
    }

    #[test]
    fn stub_ends_with_its_jump_back() {
        let code = stub_code(&[0x90], 0x1122_3344_5566_7788);
        assert_eq!(code, [0x90, 0xff, 0x25, 0, 0, 0, 0, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11]);
        assert_eq!(jump_to(0x1000, 0x2000, 7).unwrap(), [0xe9, 0xfb, 0x0f, 0, 0, 0x90, 0x90]);
    }

    #[test]
    fn on_only_with_one() {
        assert!(!on(None));
        assert!(!on(Some("0")));
        assert!(on(Some("1")));
    }

    /// Every expected byte against the title's executable
    /// (`NATIV64_TITLE_EXE`, else the workspace's copy).
    #[test]
    #[ignore = "reads the title's executable: cargo test -- --ignored"]
    fn expected_bytes_are_the_titles() {
        let path = std::env::var_os("NATIV64_TITLE_EXE").filter(|p| !p.is_empty()).unwrap_or_else(|| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../title.exe").into()
        });
        let data = std::fs::read(path).expect("the title's executable");
        let pe = nativ64_loader::Pe::parse(&data).unwrap();
        for fix in FIXES {
            for w in fix.writes {
                let (Write::Bytes(rva, expect, _) | Write::Stub(rva, expect, _)) = *w;
                let s = pe.sections.iter().find(|s| rva >= s.virtual_address && rva < s.virtual_address + s.raw_size).unwrap();
                let o = (s.raw_offset + rva - s.virtual_address) as usize;
                assert_eq!(&data[o..o + expect.len()], expect, "{} at {rva:#x}", fix.name);
            }
        }
        for (rva, expect) in schedule_sites() {
            let s = pe.sections.iter().find(|s| rva >= s.virtual_address && rva < s.virtual_address + s.raw_size).unwrap();
            let o = (s.raw_offset + rva - s.virtual_address) as usize;
            assert_eq!(&data[o..o + expect.len()], expect, "weather.schedule-time-offset at {rva:#x}");
        }
        // The title's constants the stubs read: 24 hours and 86400 seconds a day.
        let f = |rva: u64| {
            let rva = rva as u32;
            let s = pe.sections.iter().find(|s| rva >= s.virtual_address && rva < s.virtual_address + s.raw_size).unwrap();
            let o = (s.raw_offset + rva - s.virtual_address) as usize;
            f32::from_le_bytes(data[o..o + 4].try_into().unwrap())
        };
        assert_eq!((f(schedule::HOURS_PER_DAY), f(schedule::SECONDS_PER_DAY)), (24.0, 86400.0));
    }
}
