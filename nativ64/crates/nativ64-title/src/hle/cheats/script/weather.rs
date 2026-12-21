//! A weather the player picks: at the start of each world (`NATIV64_WEATHER`) or from the
//! Cheats page, set by the title's own `SET_WEATHER_TYPE` from the script tick, and "Live",
//! which hands the weather back to the title's schedule through its `CLEAR_WEATHER_TYPE_PERSIST`.
//!
//! `SET_WEATHER_TYPE` (handler +0x3e920d0) takes seven cells: the type's name hash, then
//! a1, a2, a3, a float and a5, a6. Its body (+0x3e950f0) looks the hash up (+0x1cd5210: an
//! alias table at +0xab45ed8 of +0xab45ed4 pairs, then the types at +0xab45eb8, 0x38 bytes
//! each, +0xab45e80 of them, each starting with its hash) and returns if no type has it. With
//! a1 and a2 set and a3 clear it forces the type and keeps it (+0x2371e60: both blend ends
//! and +0xab461cc become the type's index) until the weather is handed back (+0x2370e70 sets
//! +0xab461cc to -1). `CLEAR_WEATHER_TYPE_PERSIST` (handler +0x3e83470, body +0x3eb8510) hands
//! back a forced weather. The idea and the argument cells are PengVIn's mod menu (GPL-3.0); the
//! addresses and the meaning of each cell were read again in the title's code.
//!
//! The type names come from the title's data, not its code, so each choice lists the names it
//! may have and the first one the running title knows is used; the names it knows are logged
//! once.
//!
//! A forced type does not bring rain with it. The rain the player sees, and the rain level the
//! rest of the title reads (`g_CWeather_Rain`, +0xab46204: wetness, puddles, sound), come from
//! the weather particles: each frame +0x2371230 rebuilds the rain level from the RAINSTORM_DROP
//! emitter (+0x9e6fc4c, written at +0xe5fb3a), and the emitter's intensity (+0xe5f880) is the
//! particles' override (+0x9e6ffd0, -1.0 = off) or else, by the timecycle, a fixed amount or ten
//! times channel 2 of a 16x16x4 volume around the camera that the GPU computes and the CPU reads
//! back (+0x3277b10 into +0x848e070, sampled by +0x67d060). The type's own Rain value is copied to
//! the rain level once, when it is forced (+0x1d907dc), and is gone the next frame. So while the
//! player's Rain is forced, [`RainHold`] holds the particles' override at 1.0 and lets it go
//! when the forced type changes; [`RainState`] logs every input of that chain once.

use super::{Bindings, Native as Bound};

/// What the player can pick: a label and the type names it may go by in the title's data. The
/// title's base types come first: forced `am_rain` (an `am_` variant, as PengVIn's menu names
/// them) was taken but brought no rain in game (run 8LXe3L); `rain` is one of the base types.
pub(crate) const CHOICES: [(&str, &[&str]); 6] = [
    ("Sunny", &["sunny", "extrasunny", "am_sunny"]),
    ("Clear", &["clear", "am_clear"]),
    ("Cloudy", &["clouds", "cloudy", "am_clouds"]),
    ("Overcast", &["overcast", "am_overcast"]),
    ("Rain", &["rain", "am_rain"]),
    ("Fog", &["foggy", "fog", "am_fog"]),
];

/// The launcher's values for [`CHOICES`], in order.
const KEYS: [&str; 6] = ["sunny", "clear", "cloudy", "overcast", "rain", "fog"];

/// A pick: the schedule's own weather, or one of [`CHOICES`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Weather {
    Live,
    Forced(usize),
}

impl Weather {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Weather::Live => "Live",
            Weather::Forced(i) => CHOICES[i].0,
        }
    }

    /// The pick `step` places on in the cycle Live, Sunny, ... Fog, Live.
    pub(crate) fn step(self, step: i32) -> Weather {
        let n = CHOICES.len() as i32 + 1;
        let at = match self { Weather::Live => 0, Weather::Forced(i) => i as i32 + 1 };
        match (at + step).rem_euclid(n) {
            0 => Weather::Live,
            i => Weather::Forced(i as usize - 1),
        }
    }
}

/// `NATIV64_WEATHER`: unset, empty or `live` leaves the weather to the title; a name of
/// [`KEYS`] forces it at the start of each world. Anything else is refused with the reason.
pub(crate) fn start_setting(value: Option<&str>) -> Result<Option<usize>, String> {
    let v = value.map(str::trim).unwrap_or("").to_ascii_lowercase();
    if v.is_empty() || v == "live" {
        return Ok(None);
    }
    KEYS.iter().position(|k| *k == v).map(Some)
        .ok_or_else(|| format!("NATIV64_WEATHER={v} is not one of live, {}", KEYS.join(", ")))
}

/// The title's name hash: Jenkins one-at-a-time over the lower-cased name.
pub(crate) fn joaat(name: &str) -> u32 {
    let mut h: u32 = 0;
    for b in name.bytes() {
        h = h.wrapping_add(u32::from(b.to_ascii_lowercase()));
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

/// The weather types the title has loaded: each type's hash by index, and the alias pairs
/// (a hash, the hash it stands for).
#[derive(Default, Debug, PartialEq)]
pub(crate) struct Known {
    pub types: Vec<u32>,
    pub aliases: Vec<(u32, u32)>,
}

impl Known {
    /// The type index the title's lookup gives `hash` (+0x1cd5210).
    pub(crate) fn index(&self, hash: u32) -> Option<usize> {
        let mut h = hash;
        for &(from, to) in &self.aliases {
            if from == h { h = to; }
        }
        self.types.iter().position(|&t| t == h)
    }

    /// The first of `choice`'s names the title knows: the name, its hash and its type index.
    pub(crate) fn resolve(&self, choice: usize) -> Option<(&'static str, u32, usize)> {
        CHOICES[choice].1.iter().find_map(|&n| {
            let h = joaat(n);
            self.index(h).map(|i| (n, h, i))
        })
    }
}

/// The title's globals of 1.0.2.1 the weather reads (image offsets).
const TYPE_COUNT: usize = 0xab4_5e80;
const TYPES: usize = 0xab4_5eb8;
const TYPE_STRIDE: usize = 0x38;
const ALIAS_COUNT: usize = 0xab4_5ed4;
const ALIASES: usize = 0xab4_5ed8;
/// The forced weather's type index, -1 while the schedule's weather runs.
const FORCED: usize = 0xab4_61cc;
/// The timed blend (+0x2370eb0): its target type index (-1 while none runs), its progress and
/// whether it forces the target at its end.
const BLEND_TARGET: usize = 0xab4_61b0;
const BLEND_PROGRESS: usize = 0xab4_61bc;
const BLEND_FORCES: usize = 0xab4_61c5;

/// `len` bytes at `at` of this process, or None when they are not mapped (the title's heap).
fn read(at: usize, out: &mut [u8]) -> bool {
    let local = libc::iovec { iov_base: out.as_mut_ptr().cast(), iov_len: out.len() };
    let remote = libc::iovec { iov_base: at as *mut _, iov_len: out.len() };
    let n = unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
    n == out.len() as isize
}

fn read_u32(at: usize) -> Option<u32> {
    let mut b = [0u8; 4];
    read(at, &mut b).then(|| u32::from_le_bytes(b))
}

fn read_u64(at: usize) -> Option<u64> {
    let mut b = [0u8; 8];
    read(at, &mut b).then(|| u64::from_le_bytes(b))
}

/// The title's weather types, read in the image mapped at `base`.
pub(crate) fn known(base: usize) -> Option<Known> {
    let count = read_u32(base + TYPE_COUNT)? as usize;
    let types = read_u64(base + TYPES)? as usize;
    if count == 0 || count > 256 || types == 0 { return None; }
    let types = (0..count).map(|i| read_u32(types + i * TYPE_STRIDE)).collect::<Option<Vec<_>>>()?;
    let n = (read_u32(base + ALIAS_COUNT)? as usize).min(256);
    let table = read_u64(base + ALIASES)? as usize;
    let aliases = if n == 0 || table == 0 { Vec::new() } else {
        (0..n).map(|i| Some((read_u32(table + 8 * i)?, read_u32(table + 8 * i + 4)?))).collect::<Option<Vec<_>>>()?
    };
    Some(Known { types, aliases })
}

/// The forced weather's type index, None while the schedule's runs.
pub(crate) fn forced(base: usize) -> Option<usize> {
    let v = read_u32(base + FORCED)? as i32;
    usize::try_from(v).ok()
}

/// The title's timed blend to a weather type, which forces that type at its end.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Blend {
    pub target: usize,
    /// From 0 at the start to 1 at the end.
    pub progress: f32,
}

/// The blend that runs now. The blend back to the schedule does not count: it forces no type.
pub(crate) fn blending(base: usize) -> Option<Blend> {
    let target = usize::try_from(read_u32(base + BLEND_TARGET)? as i32).ok()?;
    let mut forces = [0u8; 1];
    (read(base + BLEND_FORCES, &mut forces) && forces[0] != 0)
        .then_some(Blend { target, progress: read_f32(base + BLEND_PROGRESS)? })
}

/// Writes `value` at `at` of this process; false when it is not mapped.
fn write_f32(at: usize, value: f32) -> bool {
    let b = value.to_le_bytes();
    let local = libc::iovec { iov_base: b.as_ptr() as *mut _, iov_len: b.len() };
    let remote = libc::iovec { iov_base: at as *mut _, iov_len: b.len() };
    let n = unsafe { libc::process_vm_writev(libc::getpid(), &local, 1, &remote, 1, 0) };
    n == b.len() as isize
}

fn read_f32(at: usize) -> Option<f32> { read_u32(at).map(f32::from_bits) }

/// The rain's chain in 1.0.2.1 (image offsets): the weather's state, the rain level and what
/// the weather particles make it from.
mod rain {
    pub const PREV: usize = 0xab4_6190;
    pub const NEXT: usize = 0xab4_6194;
    pub const WEIGHT: usize = 0xab4_6198;
    /// `g_CWeather_Rain`, rebuilt each frame from [`EMITTER`] (+0x2371230).
    pub const LEVEL: usize = 0xab4_6204;
    pub const WETNESS: usize = 0xab4_6228;
    /// The RAINSTORM_DROP emitter's rate times intensity (+0xe5fb3a), 0 while it is off.
    pub const EMITTER: usize = 0x9e6_fc4c;
    /// RAINSTORM_DROP's definition index, -1 while the timecycle turns rain off (+0xe5fa6b).
    pub const DEFINITION: usize = 0x9e6_fc3c;
    /// The particles' intensity override (+0xe5f923), -1.0 (off) from +0x615cf80 at their start.
    pub const OVERRIDE: usize = 0x9e6_ffd0;
    /// The timecycle's values the particles read (+0xe5f880): two that turn rain off when above
    /// 0, the emitter's rate, a fixed intensity, a floor and the switch to the GPU volume.
    pub const OFF_A: usize = 0xab4_a01c;
    pub const OFF_B: usize = 0xab4_a020;
    pub const RATE: usize = 0xab4_a028;
    pub const FIXED: usize = 0xab4_a03c;
    pub const FLOOR: usize = 0xab4_a044;
    pub const USE_VOLUME: usize = 0xab4_a050;
    /// The GPU's volume around the camera, read back: two banks of 16x16x4 cells of 8 bytes;
    /// channel 2 times 10 is the rain where it is sampled (+0xe5f90e).
    pub const VOLUME: usize = 0x848_e070;
    pub const VOLUME_BYTES: usize = 0x2000;
}

/// The override's value while a forced Rain lasts, and the title's own "off".
pub(crate) const RAIN_ON: f32 = 1.0;
pub(crate) const RAIN_OFF: f32 = -1.0;

/// The highest rain the GPU's volume holds, as the particles read a cell (channel 2 / 255 x 10,
/// at most 1), over both banks of `bytes`.
pub(crate) fn volume_rain(bytes: &[u8]) -> f32 {
    let top = bytes.chunks_exact(8).map(|cell| cell[2]).max().unwrap_or(0);
    (f32::from(top) / 255.0 * 10.0).min(1.0)
}

/// The rain's chain as the title has it now, for the log.
#[derive(Debug, PartialEq)]
pub(crate) struct RainState {
    pub forced: Option<usize>,
    pub prev: u32,
    pub next: u32,
    pub weight: f32,
    pub level: f32,
    pub wetness: f32,
    pub emitter: f32,
    pub definition: i32,
    pub override_: f32,
    pub off: [f32; 2],
    pub rate: f32,
    pub fixed: f32,
    pub floor: f32,
    pub use_volume: f32,
    pub volume: f32,
}

impl RainState {
    pub(crate) fn read(base: usize) -> Option<RainState> {
        let f = |at: usize| read_f32(base + at);
        let mut volume = vec![0u8; 2 * rain::VOLUME_BYTES];
        let volume = if read(base + rain::VOLUME, &mut volume) { volume_rain(&volume) } else { f32::NAN };
        Some(RainState {
            forced: forced(base),
            prev: read_u32(base + rain::PREV)?,
            next: read_u32(base + rain::NEXT)?,
            weight: f(rain::WEIGHT)?,
            level: f(rain::LEVEL)?,
            wetness: f(rain::WETNESS)?,
            emitter: f(rain::EMITTER)?,
            definition: read_u32(base + rain::DEFINITION)? as i32,
            override_: f(rain::OVERRIDE)?,
            off: [f(rain::OFF_A)?, f(rain::OFF_B)?],
            rate: f(rain::RATE)?,
            fixed: f(rain::FIXED)?,
            floor: f(rain::FLOOR)?,
            use_volume: f(rain::USE_VOLUME)?,
            volume,
        })
    }

    /// One line: the rain level and the particles first, then what they were made from.
    pub(crate) fn line(&self) -> String {
        let forced = self.forced.map_or("none".into(), |i| i.to_string());
        format!(
            "rain level {:.3}, particles {:.3} (definition {}), wetness {:.3}; type forced {forced}, {} -> {} at {:.2}; \
             from: override {:.2}, timecycle fixed {:.2} floor {:.2} rate {:.2} off-if-above-0 {:.2}/{:.2}, \
             GPU volume {} (highest {:.2})",
            self.level, self.emitter, self.definition, self.wetness, self.prev, self.next, self.weight,
            self.override_, self.fixed, self.floor, self.rate, self.off[0], self.off[1],
            if self.use_volume != 0.0 { "used" } else { "not used" }, self.volume,
        )
    }
}

/// The override for a Rain held at type index `rain`, or None when the title no longer uses it.
/// The level follows a blend to the Rain or away from it.
pub(crate) fn rain_level(rain: usize, forced: Option<usize>, blend: Option<Blend>) -> Option<f32> {
    let (from, to) = (forced == Some(rain), blend.map(|b| (b.target == rain, b.progress)));
    match (from, to) {
        (true, None | Some((true, _))) => Some(RAIN_ON),
        (true, Some((false, progress))) => Some(RAIN_ON - progress),
        (false, Some((true, progress))) => Some(progress),
        (false, _) => None,
    }
}

/// Script ticks after a forced pick when [`RainState`] is logged.
pub(crate) const RAIN_REPORT_AFTER: u32 = 300;

/// Script ticks between [`RainState`] lines while the weather is the title's own and it rains:
/// about a minute at 30 ticks a second. Rain heard but not seen in Live weather (issue 43) left
/// no line to tell which link of the chain was missing.
pub(crate) const LIVE_REPORT_EVERY: u32 = 1800;

/// The rain while the player's Rain is forced, and the log line a while after any forced pick.
/// Kept across loads: a load forces no type, so the next tick lets go.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct RainHold {
    pub held: Option<usize>,
    /// Ticks to the report, and the pick's label.
    pub report: Option<(u32, &'static str)>,
    /// Ticks since the last Live weather line ([`LIVE_REPORT_EVERY`]).
    pub live: u32,
}

impl RainHold {
    /// After `pick` was applied: hold the override for Rain's type, else let it go now. A blend
    /// away from a held Rain keeps the hold until its end.
    pub(crate) fn picked(&mut self, base: usize, pick: Weather, done: &Done) {
        let is_rain = matches!(pick, Weather::Forced(c) if CHOICES[c].0 == "Rain");
        self.held = match done {
            Done::Set { .. } if is_rain => forced(base),
            Done::Started { .. } if is_rain => blending(base).map(|b| b.target),
            Done::Started { .. } => self.held,
            _ => None,
        };
        write_f32(base + rain::OVERRIDE, self.level(base).unwrap_or(RAIN_OFF));
        self.report = matches!(pick, Weather::Forced(_)).then_some((RAIN_REPORT_AFTER, pick.label()));
    }

    /// With no forced pick in hand: every [`LIVE_REPORT_EVERY`] ticks, the rain's chain while the
    /// rain level or the particles are above nothing.
    fn live_report(&mut self, base: usize) -> Option<String> {
        if self.held.is_some() || self.report.is_some() {
            self.live = 0;
            return None;
        }
        self.live += 1;
        if self.live < LIVE_REPORT_EVERY {
            return None;
        }
        self.live = 0;
        let s = RainState::read(base)?;
        (s.level > 0.01 || s.emitter > 0.01).then(|| s.line())
    }

    fn level(&self, base: usize) -> Option<f32> {
        rain_level(self.held?, forced(base), blending(base))
    }

    /// On each script tick: the override kept on (a particles' restart sets it to -1) or let go,
    /// and the report when it is due.
    pub(crate) fn tick(&mut self, base: usize) {
        match self.level(base) {
            Some(level) => { write_f32(base + rain::OVERRIDE, level); }
            None if self.held.is_none() => {}
            None => {
                write_f32(base + rain::OVERRIDE, RAIN_OFF);
                eprintln!("nativ64-title: weather: rain override off, the forced type is now {}",
                          forced(base).map_or("none".into(), |i| i.to_string()));
                self.held = None;
            }
        }
        if let Some(line) = self.live_report(base) {
            eprintln!("nativ64-title: weather: Live, raining: {line}");
        }
        if let Some((left, label)) = self.report.as_mut() {
            *left = left.saturating_sub(1);
            if *left == 0 {
                let label = *label;
                self.report = None;
                match RainState::read(base) {
                    Some(s) => eprintln!("nativ64-title: weather: {label}, {RAIN_REPORT_AFTER} ticks on: {}", s.line()),
                    None => eprintln!("nativ64-title: weather: {label}, {RAIN_REPORT_AFTER} ticks on: the rain is not readable"),
                }
            }
        }
    }
}

/// `SET_WEATHER_TYPE(hash, 1, 1, 0, 0.0, 0, 0)`: forced at once and kept.
fn set_cells(hash: u32) -> [u64; 7] {
    [u64::from(hash), 1, 1, 0, u64::from(0f32.to_bits()), 0, 0]
}

/// `SET_WEATHER_TYPE(hash, 0, 0, 1, seconds, 0, 0)`: a blend that forces the type at its end.
#[cfg(feature = "scripting")]
fn blend_cells(hash: u32, seconds: f32) -> [u64; 7] {
    [u64::from(hash), 0, 0, 1, u64::from(seconds.to_bits()), 0, 0]
}

/// Starts the title's blend to `choice`, which takes `seconds` above 0.
///
/// # Safety
/// As [`apply`].
#[cfg(feature = "scripting")]
pub(super) unsafe fn blend(base: usize, natives: &Bindings, choice: usize, seconds: f32) -> Done {
    let label = CHOICES[choice].0;
    let Some(known) = known(base) else { return Done::NoTypes };
    let Some((_, hash, index)) = known.resolve(choice) else { return Done::Unknown { label } };
    natives.call(Bound::SetWeather, &blend_cells(hash, seconds));
    if blending(base).is_some_and(|b| b.target == index) { Done::Started { label } } else { Done::Unconfirmed { label } }
}

/// Forces the type with `hash` through `SET_WEATHER_TYPE`, as [`apply`] does.
///
/// # Safety
/// As [`apply`].
#[cfg(feature = "scripting")]
pub(super) unsafe fn force(natives: &Bindings, hash: u32) {
    natives.call(Bound::SetWeather, &set_cells(hash));
}

/// What a pick did, for the log and the menu.
#[derive(Debug, PartialEq)]
pub(crate) enum Done {
    Set { label: &'static str, name: &'static str },
    /// A blend to the weather runs.
    #[cfg_attr(not(feature = "scripting"), allow(dead_code))]
    Started { label: &'static str },
    Live,
    Unknown { label: &'static str },
    Unconfirmed { label: &'static str },
    NoTypes,
}

impl Done {
    pub(crate) fn text(&self) -> String {
        match self {
            Done::Set { label, .. } => format!("Weather set to {label}."),
            Done::Started { label } => format!("Weather changes to {label}."),
            Done::Live => "Weather handed back to the game.".into(),
            Done::Unknown { label } => format!("{label}: the game has no weather by that name."),
            Done::Unconfirmed { label } => format!("{label}: the game did not take it."),
            Done::NoTypes => "Weather: the game's weather list is not readable.".into(),
        }
    }
}

/// Applies `pick` in the image at `base` through its proven handlers.
///
/// # Safety
/// On the title's script thread (the script tick), both handlers proven.
pub(super) unsafe fn apply(base: usize, natives: &Bindings, pick: Weather) -> Done {
    match pick {
        Weather::Live => {
            // A running blend forces its target later, and ClearWeather does not end it. Forcing the
            // present type does.
            if blending(base).is_some()
                && let (Some(known), Some(now)) = (known(base), read_u32(base + rain::PREV))
                && let Some(&hash) = known.types.get(now as usize) {
                natives.call(Bound::SetWeather, &set_cells(hash));
            }
            natives.call(Bound::ClearWeather, &[]);
            Done::Live
        }
        Weather::Forced(choice) => {
            let label = CHOICES[choice].0;
            let Some(known) = known(base) else { return Done::NoTypes };
            let Some((name, hash, index)) = known.resolve(choice) else { return Done::Unknown { label } };
            natives.call(Bound::SetWeather, &set_cells(hash));
            if forced(base) == Some(index) { Done::Set { label, name } } else { Done::Unconfirmed { label } }
        }
    }
}

/// The weather types the title knows, for the log: each type's hash and the choice names it
/// matches.
pub(crate) fn describe(known: &Known) -> String {
    let named: Vec<String> = known.types.iter().map(|&h| {
        let names: Vec<&str> = CHOICES.iter().flat_map(|c| c.1.iter().copied()).filter(|n| joaat(n) == h).collect();
        if names.is_empty() { format!("{h:#010x}") } else { format!("{h:#010x}={}", names.join("/")) }
    }).collect();
    format!("{} types [{}], {} aliases", known.types.len(), named.join(" "), known.aliases.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joaat_is_jenkins_one_at_a_time_lower_case() {
        // Jenkins one-at-a-time of "a" and of the empty string.
        assert_eq!(joaat(""), 0);
        assert_eq!(joaat("a"), 0xca2e_9442);
        assert_eq!(joaat("AM_SUNNY"), joaat("am_sunny"));
    }

    #[test]
    fn the_setting_takes_live_or_a_choice() {
        assert_eq!(start_setting(None), Ok(None));
        assert_eq!(start_setting(Some("")), Ok(None));
        assert_eq!(start_setting(Some("Live")), Ok(None));
        assert_eq!(start_setting(Some("rain")), Ok(Some(4)));
        assert_eq!(start_setting(Some(" FOG ")), Ok(Some(5)));
        assert!(start_setting(Some("snow")).unwrap_err().contains("snow"));
        assert_eq!(KEYS.len(), CHOICES.len());
    }

    #[test]
    fn steps_cycle_through_live() {
        assert_eq!(Weather::Live.step(1), Weather::Forced(0));
        assert_eq!(Weather::Live.step(-1), Weather::Forced(5));
        assert_eq!(Weather::Forced(5).step(1), Weather::Live);
        assert_eq!(Weather::Forced(2).label(), "Cloudy");
    }

    #[test]
    fn names_resolve_as_the_titles_lookup() {
        let known = Known { types: vec![joaat("extrasunny"), joaat("rain"), 7], aliases: vec![(joaat("am_fog"), 7)] };
        assert_eq!(known.resolve(0), Some(("extrasunny", joaat("extrasunny"), 0)));
        assert_eq!(known.resolve(4), Some(("rain", joaat("rain"), 1)));
        // An alias stands for the type it names.
        assert_eq!(known.resolve(5), Some(("am_fog", joaat("am_fog"), 2)));
        let both = Known { types: vec![joaat("am_rain"), joaat("rain")], aliases: vec![] };
        assert_eq!(both.resolve(4), Some(("rain", joaat("rain"), 1)), "the base type before its am_ variant");
        assert_eq!(known.resolve(3), None);
        assert!(describe(&known).contains("=extrasunny"));
    }

    #[test]
    fn the_rain_follows_a_blend_to_it_and_away_from_it() {
        let (rain, fog) = (4, 5);
        let to = |target, progress| Some(Blend { target, progress });
        assert_eq!(rain_level(rain, Some(rain), None), Some(1.0));
        assert_eq!(rain_level(rain, None, to(rain, 0.25)), Some(0.25));
        assert_eq!(rain_level(rain, Some(fog), to(rain, 0.5)), Some(0.5));
        assert_eq!(rain_level(rain, Some(rain), to(fog, 0.25)), Some(0.75));
        assert_eq!(rain_level(rain, Some(rain), to(rain, 0.5)), Some(1.0));
        // The end of the blend away, another pick or a load.
        assert_eq!(rain_level(rain, Some(fog), None), None);
        assert_eq!(rain_level(rain, None, to(fog, 0.5)), None);
        assert_eq!(rain_level(rain, None, None), None);
    }

    #[test]
    fn the_forced_call_is_instant_and_kept() {
        assert_eq!(set_cells(0x1234), [0x1234, 1, 1, 0, 0, 0, 0]);
    }

    #[test]
    fn known_reads_types_and_aliases_from_memory() {
        // A fake image: the globals at their offsets, the arrays on the heap.
        let mut image = vec![0u8; FORCED + 8];
        let mut types = vec![0u8; 3 * TYPE_STRIDE];
        for (i, h) in [11u32, 22, 33].iter().enumerate() { types[i * TYPE_STRIDE..i * TYPE_STRIDE + 4].copy_from_slice(&h.to_le_bytes()); }
        let aliases: Vec<u8> = [44u32, 22].iter().flat_map(|v| v.to_le_bytes()).collect();
        image[TYPE_COUNT..TYPE_COUNT + 4].copy_from_slice(&3u32.to_le_bytes());
        image[TYPES..TYPES + 8].copy_from_slice(&(types.as_ptr() as u64).to_le_bytes());
        image[ALIAS_COUNT..ALIAS_COUNT + 4].copy_from_slice(&1u32.to_le_bytes());
        image[ALIASES..ALIASES + 8].copy_from_slice(&(aliases.as_ptr() as u64).to_le_bytes());
        image[FORCED..FORCED + 4].copy_from_slice(&(-1i32).to_le_bytes());
        let base = image.as_ptr() as usize;
        let k = known(base).unwrap();
        assert_eq!(k, Known { types: vec![11, 22, 33], aliases: vec![(44, 22)] });
        assert_eq!(k.index(44), Some(1));
        assert_eq!(forced(base), None);
        image[FORCED..FORCED + 4].copy_from_slice(&2i32.to_le_bytes());
        assert_eq!(forced(image.as_ptr() as usize), Some(2));
        // An unreadable heap pointer is no list, not a fault.
        image[TYPES..TYPES + 8].copy_from_slice(&8u64.to_le_bytes());
        assert_eq!(known(image.as_ptr() as usize), None);
    }

    #[test]
    fn the_volume_reads_as_the_particles_read_a_cell() {
        let mut cells = vec![0u8; 2 * rain::VOLUME_BYTES];
        assert_eq!(volume_rain(&cells), 0.0);
        cells[8 * 700 + 2] = 13; // 13/255 x 10, about 0.51
        cells[8 * 701 + 3] = 255; // another channel: not rain
        assert!((volume_rain(&cells) - 13.0 / 25.5).abs() < 1e-6);
        cells[rain::VOLUME_BYTES + 8 * 5 + 2] = 200; // the second bank, clamped to 1
        assert_eq!(volume_rain(&cells), 1.0);
    }

    /// A fake image with the rain's globals at their offsets.
    fn rain_image() -> Vec<u8> {
        let mut image = vec![0u8; rain::USE_VOLUME + 8];
        let mut put = |at: usize, b: [u8; 4]| image[at..at + 4].copy_from_slice(&b);
        put(FORCED, (-1i32).to_le_bytes());
        put(rain::OVERRIDE, RAIN_OFF.to_le_bytes());
        put(rain::DEFINITION, (-1i32).to_le_bytes());
        image
    }

    fn f32_at(image: &[u8], at: usize) -> f32 { f32::from_le_bytes(image[at..at + 4].try_into().unwrap()) }

    #[test]
    fn rain_turns_the_override_on_and_lets_it_go() {
        let mut image = rain_image();
        let base = image.as_ptr() as usize;
        let mut h = RainHold::default();
        // Forced Rain (type 8) taken: the override goes on and stays on while 8 is forced.
        image[FORCED..FORCED + 4].copy_from_slice(&8i32.to_le_bytes());
        h.picked(base, Weather::Forced(4), &Done::Set { label: "Rain", name: "rain" });
        assert_eq!(h.held, Some(8));
        assert_eq!(f32_at(&image, rain::OVERRIDE), RAIN_ON);
        // The particles restart (a load of their resources) and write -1: the next tick puts it back.
        image[rain::OVERRIDE..rain::OVERRIDE + 4].copy_from_slice(&RAIN_OFF.to_le_bytes());
        h.tick(base);
        assert_eq!(f32_at(&image, rain::OVERRIDE), RAIN_ON);
        // The forced type is handed back (Live, a script, a load): off, and nothing held.
        image[FORCED..FORCED + 4].copy_from_slice(&(-1i32).to_le_bytes());
        h.tick(base);
        assert_eq!((h.held, f32_at(&image, rain::OVERRIDE)), (None, RAIN_OFF));
        // Sunny, or a Rain the title did not take, holds nothing and turns it off at once.
        image[rain::OVERRIDE..rain::OVERRIDE + 4].copy_from_slice(&RAIN_ON.to_le_bytes());
        h.picked(base, Weather::Forced(0), &Done::Set { label: "Sunny", name: "sunny" });
        assert_eq!((h.held, f32_at(&image, rain::OVERRIDE)), (None, RAIN_OFF));
        image[FORCED..FORCED + 4].copy_from_slice(&8i32.to_le_bytes());
        h.picked(base, Weather::Forced(4), &Done::Unconfirmed { label: "Rain" });
        assert_eq!(h.held, None);
        h.picked(base, Weather::Live, &Done::Live);
        assert_eq!((h.held, h.report), (None, None), "Live has no report");
    }

    #[test]
    fn a_blend_holds_the_rain_until_its_end() {
        let mut image = rain_image();
        let base = image.as_ptr() as usize;
        let mut blend = |forced: i32, target: i32, progress: f32| {
            image[FORCED..FORCED + 4].copy_from_slice(&forced.to_le_bytes());
            image[BLEND_TARGET..BLEND_TARGET + 4].copy_from_slice(&target.to_le_bytes());
            image[BLEND_PROGRESS..BLEND_PROGRESS + 4].copy_from_slice(&progress.to_le_bytes());
            image[BLEND_FORCES] = 1;
        };
        let level = || read_f32(base + rain::OVERRIDE).unwrap();
        let mut h = RainHold::default();
        // The title blends to Rain (type 8) and forces it at the end.
        blend(-1, 8, 0.0);
        h.picked(base, Weather::Forced(4), &Done::Started { label: "Rain" });
        assert_eq!((h.held, level()), (Some(8), 0.0));
        blend(-1, 8, 0.5);
        h.tick(base);
        assert_eq!(level(), 0.5);
        blend(8, -1, 0.0);
        h.tick(base);
        assert_eq!((h.held, level()), (Some(8), RAIN_ON));
        // The blend from Rain to Fog (type 5).
        blend(8, 5, 0.0);
        h.picked(base, Weather::Forced(5), &Done::Started { label: "Fog" });
        assert_eq!((h.held, level()), (Some(8), RAIN_ON));
        blend(8, 5, 0.75);
        h.tick(base);
        assert_eq!(level(), 0.25);
        blend(5, -1, 0.0);
        h.tick(base);
        assert_eq!((h.held, level()), (None, RAIN_OFF));
    }

    #[test]
    fn the_report_comes_once_after_a_forced_pick() {
        let image = rain_image();
        let base = image.as_ptr() as usize;
        let mut h = RainHold::default();
        h.picked(base, Weather::Forced(1), &Done::Set { label: "Clear", name: "clear" });
        assert_eq!(h.report, Some((RAIN_REPORT_AFTER, "Clear")));
        for _ in 0..RAIN_REPORT_AFTER - 1 { h.tick(base); }
        assert!(h.report.is_some());
        h.tick(base);
        assert_eq!(h.report, None);
    }

    #[test]
    fn live_rain_is_logged_once_a_minute_and_dry_weather_is_not() {
        let mut image = rain_image();
        let base = image.as_ptr() as usize;
        let mut h = RainHold::default();
        let reports = |h: &mut RainHold| (0..LIVE_REPORT_EVERY * 2).filter_map(|_| h.live_report(base)).count();
        assert_eq!(reports(&mut h), 0, "dry");
        image[rain::LEVEL..rain::LEVEL + 4].copy_from_slice(&0.4f32.to_le_bytes());
        let base = image.as_ptr() as usize;
        let lines: Vec<_> = (0..LIVE_REPORT_EVERY * 2).filter_map(|_| h.live_report(base)).collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].starts_with("rain level 0.400, particles 0.000"), "{}", lines[0]);
        // A forced pick has its own report: no Live line meanwhile.
        h.report = Some((RAIN_REPORT_AFTER, "Rain"));
        assert_eq!(reports(&mut h), 0);
    }

    #[test]
    fn rain_state_reads_the_chain() {
        let mut image = rain_image();
        let mut put = |at: usize, v: f32| image[at..at + 4].copy_from_slice(&v.to_le_bytes());
        put(rain::LEVEL, 0.5);
        put(rain::EMITTER, 0.75);
        put(rain::USE_VOLUME, 1.0);
        put(rain::FIXED, 0.25);
        image[FORCED..FORCED + 4].copy_from_slice(&8i32.to_le_bytes());
        image[rain::PREV..rain::PREV + 4].copy_from_slice(&8u32.to_le_bytes());
        image[rain::NEXT..rain::NEXT + 4].copy_from_slice(&8u32.to_le_bytes());
        image[rain::VOLUME + 2] = 51; // 0.2 x 10 = 2, clamped to 1
        let s = RainState::read(image.as_ptr() as usize).unwrap();
        assert_eq!((s.forced, s.prev, s.next, s.level, s.emitter, s.definition), (Some(8), 8, 8, 0.5, 0.75, -1));
        assert_eq!((s.override_, s.use_volume, s.fixed, s.volume), (RAIN_OFF, 1.0, 0.25, 1.0));
        let line = s.line();
        assert!(line.starts_with("rain level 0.500, particles 0.750 (definition -1)"), "{line}");
        assert!(line.contains("type forced 8, 8 -> 8") && line.contains("override -1.00") && line.contains("GPU volume used (highest 1.00)"), "{line}");
    }

    /// The rain's chain in the title's executable: each global [`rain`] names is the one the
    /// instruction at its site reads or writes (rip-relative), and the particles' "off" is -1.0.
    #[test]
    #[ignore = "reads the title's executable: cargo test -- --ignored"]
    fn rain_chain_is_the_titles() {
        let path = std::env::var_os("NATIV64_TITLE_EXE").filter(|p| !p.is_empty()).unwrap_or_else(|| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../title.exe").into()
        });
        let data = std::fs::read(path).expect("the title's executable");
        let pe = nativ64_loader::Pe::parse(&data).unwrap();
        let at = |rva: usize, len: usize| -> &[u8] {
            let r = rva as u32;
            let s = pe.sections.iter().find(|s| r >= s.virtual_address && r < s.virtual_address + s.raw_size).unwrap();
            let o = (s.raw_offset + r - s.virtual_address) as usize;
            &data[o..o + len]
        };
        let lfanew = u32::from_le_bytes(data[0x3c..0x40].try_into().unwrap()) as usize;
        assert_eq!(u32::from_le_bytes(data[lfanew + 8..lfanew + 12].try_into().unwrap()), 1_794_606_036);
        // (site, opcode bytes before the disp32, bytes after it, the global it reaches)
        let sites: [(usize, &[u8], usize, usize, &str); 14] = [
            (0xe5_f923, &[0xc5, 0x78, 0x28, 0x0d], 0, rain::OVERRIDE, "vmovaps xmm9, override"),
            (0x1d4_38eb, &[0xc5, 0xf8, 0x29, 0x15], 0, rain::OVERRIDE, "vmovaps override, xmm2 (start)"),
            (0x1d4_386f, &[0xc5, 0xf8, 0x28, 0x15], 0, 0x615_cf80, "vmovaps xmm2, the start's value"),
            (0x237_1230, &[0xc5, 0xfa, 0x10, 0x05], 0, rain::EMITTER, "vmovss xmm0, emitter"),
            (0x237_1242, &[0xc5, 0xfa, 0x11, 0x0d], 0, rain::LEVEL, "vmovss rain level, xmm1"),
            (0xe5_fb3a, &[0xc5, 0xfa, 0x11, 0x05], 0, rain::EMITTER, "vmovss emitter, xmm0"),
            (0xe5_fa6b, &[0x89, 0x35], 0, rain::DEFINITION, "mov definition, esi"),
            (0xe5_f945, &[0xc5, 0xfa, 0x10, 0x15], 0, rain::OFF_A, "vmovss xmm2, off a"),
            (0xe5_f96b, &[0xc5, 0xfa, 0x10, 0x0d], 0, rain::OFF_B, "vmovss xmm1, off b"),
            (0xe5_f9f5, &[0xc5, 0x7a, 0x10, 0x15], 0, rain::RATE, "vmovss xmm10, rate"),
            (0xe5_fade, &[0xc5, 0xfa, 0x10, 0x05], 0, rain::FIXED, "vmovss xmm0, fixed"),
            (0xe5_f93d, &[0xc5, 0xfb, 0x10, 0x1d], 0, rain::FLOOR, "vmovsd xmm3, floor"),
            (0xe5_fb74, &[0xc5, 0xfa, 0xc2, 0x05], 1, rain::USE_VOLUME, "vcmpneqss xmm0, use volume"),
            (0x327_7f9e, &[0x48, 0x8d, 0x0d], 0, rain::VOLUME, "lea rcx, volume (the readback's copy)"),
        ];
        for (site, op, tail, global, what) in sites {
            assert_eq!(at(site, op.len()), op, "{what} at {site:#x}");
            let disp = i32::from_le_bytes(at(site + op.len(), 4).try_into().unwrap());
            let next = (site + op.len() + 4 + tail) as i64;
            assert_eq!((next + i64::from(disp)) as usize, global, "{what} at {site:#x}");
        }
        // The override is used when not negative: vcmpnleps xmm1, 0, xmm9; vblendvps xmm0, xmm9, xmm0, xmm1.
        assert_eq!(at(0xe5_f94d, 16), b"\xc5\xf0\x57\xc9\xc4\xc1\x70\xc2\xc9\x06\xc4\xe3\x31\x4a\xc0\x10");
        // The start's value: -1.0 in the lane the rain reads.
        assert_eq!(f32::from_le_bytes(at(0x615_cf80, 4).try_into().unwrap()), RAIN_OFF);
        // The sampler reads the same volume, and channel 2 is scaled by 10.0.
        assert_eq!(at(0x67_d22a, 3), &[0x48, 0x8d, 0x3d]);
        let disp = i32::from_le_bytes(at(0x67_d22d, 4).try_into().unwrap());
        assert_eq!((0x67_d231i64 + i64::from(disp)) as usize, rain::VOLUME);
        assert_eq!(f32::from_le_bytes(at(0x615_9bd0, 4).try_into().unwrap()), 10.0);
    }
}
