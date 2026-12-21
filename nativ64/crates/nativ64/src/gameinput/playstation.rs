//! A DualSense's adaptive triggers and light bar, written to its `/dev/hidraw*` node; and
//! whether a PlayStation pad is connected at all ([`present`]).
//!
//! Linux reads these pads itself (`hid-playstation`, `hid-sony`: js0 and its event node, rumble
//! included, see `rumble.rs`), so only what the kernel driver does not offer is written here:
//! the trigger effects and a light bar colour, in Sony's output report (USB `0x02`, Bluetooth
//! `0x31` with its CRC). The report carries only the trigger and light bar valid flags, never
//! the motors', so it leaves the kernel's own rumble and LEDs alone. Off unless asked:
//! - `NATIV64_DS_LIGHTBAR=<RRGGBB>` (or `#RRGGBB`, `red`, `amber`, `magenta`, `white`, `off`):
//!   a fixed colour. `title` follows the game's colours instead.
//! - `NATIV64_DS_TRIGGERS=1` ([`start_triggers`]): the title's own
//!   effects ([`set_title_triggers`]) when it built any, else the trigger levels of its
//!   `SetRumbleState` as a trigger vibration; or a fixed test effect, or the title's
//!   PlayStation presets as a demo.
//!
//! The pad is found in `/sys/class/hidraw/*/device/uevent` (Sony's vendor 054C, DualSense and
//! DualSense Edge) and opened for writing. No pad, or a node that cannot be written (it needs a
//! udev rule such as the one Steam's package installs), is one line in the log; input is never
//! affected and the pad is looked for again every two seconds. On orderly teardown both triggers are let go
//! (an effect stays on the pad after its writer is gone).
//!
//! Copied and adapted from the larp fork (`crates/larp-hle/src/modules/gameinput/playstation.rs`,
//! GPL-3.0; its report layout and CRC from VIscosity's `gameinput/hid.rs`, its effect table
//! from Darner): [`Sony::of`], the effect encoders, the title effect table, the trigger
//! release, the light bar colours, the CRC and the report builder, with their tests. Its HID
//! discovery and report reading (Windows' `SetupDi*` and `HidD_*`) are left out: the kernel
//! reads the pads here.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::os::unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const SONY: u16 = 0x054C;
/// The DualShock 4 wireless adapter.
const DONGLE: u16 = 0x0BA0;

/// The pads known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sony {
    DualShock4,
    DualSense,
}

impl Sony {
    /// The pad with this vendor and product id, `None` for anything else.
    pub fn of(vendor: u16, product: u16) -> Option<Sony> {
        match (vendor, product) {
            // Both revisions, and the wireless adapter.
            (SONY, 0x05C4 | 0x09CC | DONGLE) => Some(Sony::DualShock4),
            // DualSense and DualSense Edge.
            (SONY, 0x0CE6 | 0x0DF2) => Some(Sony::DualSense),
            _ => None,
        }
    }
}

/// One DualSense adaptive-trigger effect: the eleven bytes Sony's output report carries (mode,
/// then ten parameters).
pub type Trigger = [u8; 11];

/// The effect on each trigger. Mode 0 means none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Triggers {
    pub left: Trigger,
    pub right: Trigger,
}

/// The adaptive-trigger presets and light bar colours of the title's PlayStation version
/// (larp's `title_presets`).
pub mod title_presets {
    use super::{encode_multi_position, Trigger};

    /// 10-zone strength curves (0 off, 1 to 8 a resistance level).
    pub const RIFLE_SHOTGUN_SNIPER: [u8; 10] = [1, 1, 1, 1, 1, 1, 1, 2, 2, 1];
    pub const VEH_BRAKE_HEAVY: [u8; 10] = [0, 0, 0, 2, 3, 5, 5, 3, 2, 2];

    pub const LIGHTBAR_MAGENTA: [u8; 3] = [0xF3, 0x30, 0xD9];
    pub const LIGHTBAR_RED: [u8; 3] = [0xFF, 0x00, 0x00];
    pub const LIGHTBAR_AMBER: [u8; 3] = [0x94, 0x4F, 0x00];
    pub const LIGHTBAR_WHITE: [u8; 3] = [0xFF, 0xFF, 0xFF];

    pub fn resistance(strengths: [u8; 10]) -> Trigger {
        encode_multi_position(0x21, strengths, 0)
    }
}

/// A light bar colour: `RRGGBB`, `#RRGGBB`, a preset's name, or `off` (black).
pub fn parse_lightbar(raw: &str) -> Option<[u8; 3]> {
    let s = raw.trim();
    let named = [
        (&["red"][..], title_presets::LIGHTBAR_RED),
        (&["amber", "orange"][..], title_presets::LIGHTBAR_AMBER),
        (&["magenta", "pink"][..], title_presets::LIGHTBAR_MAGENTA),
        (&["white"][..], title_presets::LIGHTBAR_WHITE),
        (&["off", "black"][..], [0, 0, 0]),
    ];
    if let Some((_, rgb)) = named.iter().find(|(names, _)| names.iter().any(|n| s.eq_ignore_ascii_case(n))) {
        return Some(*rgb);
    }
    let hex = s.strip_prefix('#').unwrap_or(s);
    if hex.len() != 6 || !hex.is_ascii() {
        return None;
    }
    let byte = |i: usize| u8::from_str_radix(&hex[i..i + 2], 16).ok();
    Some([byte(0)?, byte(2)?, byte(4)?])
}

/// Lets an adaptive trigger go (DualSense mode `0x05`).
pub const fn effect_off() -> Trigger {
    [0x05, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
}

/// A 10-zone strength array (0 off, 1 to 8 a force) in the DualSense's multi-position form
/// (`0x21` feedback, `0x25` weapon, `0x26` vibration with `frequency_hz` at byte 9).
pub fn encode_multi_position(mode: u8, strengths: [u8; 10], frequency_hz: u8) -> Trigger {
    let mut effect = [0u8; 11];
    let mut mask = 0u16;
    let mut packed = 0u32;
    for (zone, &strength) in strengths.iter().enumerate() {
        if strength == 0 {
            continue;
        }
        mask |= 1u16 << zone;
        let force = u32::from(strength.min(8) - 1);
        packed |= force << (3 * zone);
    }
    if mask == 0 {
        return effect_off();
    }
    effect[0] = mode;
    effect[1] = (mask & 0xFF) as u8;
    effect[2] = ((mask >> 8) & 0x03) as u8;
    effect[3..7].copy_from_slice(&packed.to_le_bytes());
    effect[9] = frequency_hz;
    effect
}

/// The same force (0 to 7) on all ten zones.
fn zone_effect(mode: u8, force: u8, frequency: u8) -> Trigger {
    let mut effect = [0u8; 11];
    effect[0] = mode;
    effect[1] = 0xFF;
    effect[2] = 0x03;
    let force = u32::from(force.min(7));
    let bits = (0..10).fold(0u32, |b, zone| b | force << (3 * zone));
    effect[3..7].copy_from_slice(&bits.to_le_bytes());
    effect[9] = frequency;
    effect
}

fn param_to_zone(pos: f32) -> usize {
    (pos.clamp(0.0, 1.0) * 9.0).round() as usize
}

fn param_to_strength(val: f32) -> u8 {
    if val <= 0.0 || val.is_nan() {
        0
    } else {
        (val.clamp(0.0, 1.0) * 7.0).round() as u8 + 1
    }
}

/// A feedback, weapon or vibration effect over `start..=end`.
fn range_effect(mode: u8, start_pos: f32, end_pos: f32, strength: f32, frequency: u8) -> Trigger {
    let start = param_to_zone(start_pos);
    let end = param_to_zone(end_pos).max(start);
    let force = param_to_strength(strength);
    if force == 0 {
        return if mode == 0x26 { zone_effect(0x26, 0, frequency) } else { effect_off() };
    }
    let mut strengths = [0u8; 10];
    for s in &mut strengths[start..=end] {
        *s = force;
    }
    encode_multi_position(mode, strengths, frequency)
}

/// A linear slope over `start..=end` in the 10-zone `0x21` form.
fn slope_effect(start_pos: f32, end_pos: f32, strength: f32) -> Trigger {
    let start = param_to_zone(start_pos);
    let end = param_to_zone(end_pos).max(start);
    let peak = param_to_strength(strength);
    if peak == 0 {
        return effect_off();
    }
    let span = (end - start).max(1) as f32;
    let mut strengths = [0u8; 10];
    for (idx, z) in (start..=end).enumerate() {
        let t = idx as f32 / span;
        strengths[z] = ((1.0 + t * f32::from(peak - 1)).round() as u8).clamp(1, 8);
    }
    encode_multi_position(0x21, strengths, 0)
}

/// A trigger rumble level (0 to 1) as a trigger vibration (`0x26`, 28 to 80 Hz); none at 0.
pub fn vibration(level: f32) -> Trigger {
    if level <= 0.0 || level.is_nan() {
        return [0u8; 11];
    }
    let clamped = level.clamp(0.0, 1.0);
    let force = (clamped * 7.0).round() as u8;
    let freq = (28.0 + clamped * 52.0).round() as u8;
    zone_effect(0x26, force, freq)
}

/// The DualSense mode for an effect type of the title's: the low values are the DualSense's
/// own modes, the high ones the title's enum as its PS5 dispatcher maps them.
fn trigger_mode(ty: i32) -> u8 {
    match ty {
        1 => 0x01,
        3 => 0x03,
        4 => 0x04,
        5 => 0x05,
        6 => 0x06,
        7 => 0x21,
        8 => 0x08,
        9 => 0x09,
        11 => 0x0b,
        59 => 0x25,
        68 => 0x26,
        79 => 0x21,
        _ => 0,
    }
}

/// The trigger effect for one of the title's effect objects: its type and its three
/// parameters (larp's `capture`, the title's types 0, 10 and 2 included).
pub fn title_effect(ty: i32, params: [f32; 3], level_byte: u8) -> Trigger {
    match ty {
        // the two trigger strengths (type 10 as a byte)
        0 => vibration(params[0]),
        10 => vibration(f32::from(level_byte) / 255.0),
        // a reset
        2 => effect_off(),
        _ => {
            let start = params[0];
            let end = if params[1] > 0.0 { params[1] } else { 1.0 };
            let strength = params[2];
            match trigger_mode(ty) {
                0 | 0x12 => [0u8; 11],
                0x05 => effect_off(),
                0x03 => slope_effect(start, end, strength),
                0x04 | 0x26 => {
                    let freq = if params[1] > 1.0 { params[1].clamp(1.0, 250.0).round() as u8 } else { 0x40 };
                    range_effect(0x26, start, 1.0, strength, freq)
                }
                0x06 | 0x25 => range_effect(0x25, start, end, strength, 0),
                _ => range_effect(0x21, start, end, strength, 0),
            }
        }
    }
}

/// What goes out after `sent` when `wanted` is asked: a trigger that had an effect and has
/// none now gets [`effect_off`], so the pad lets it go.
pub fn resolve_trigger_transition(sent: Triggers, wanted: Triggers) -> Triggers {
    let transition = |prev: Trigger, next: Trigger| -> Trigger {
        if next[0] != 0 {
            next
        } else if prev[0] != 0 && prev[0] != 0x05 {
            effect_off()
        } else {
            [0u8; 11]
        }
    };
    Triggers { left: transition(sent.left, wanted.left), right: transition(sent.right, wanted.right) }
}

/// CRC-32 (IEEE) as Sony's Bluetooth output reports carry it.
pub fn crc32(parts: &[&[u8]]) -> u32 {
    let mut crc = !0u32;
    for byte in parts.iter().flat_map(|p| p.iter()) {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

/// The DualSense output report with the trigger effects that carry a mode and, if given, the
/// light bar colour; the motors are not touched (their valid flags stay clear). USB: report
/// `0x02`, 48 bytes; Bluetooth: `0x31`, 78 bytes ending in its CRC (seeded with `0xA2`, the HID
/// output header), its high nibble of byte 1 a sequence number (0 to 15) that goes up with
/// each report, as `hid-playstation` counts its own.
pub fn dualsense_report(bluetooth: bool, triggers: Triggers, lightbar: Option<[u8; 3]>) -> Vec<u8> {
    dualsense_report_seq(bluetooth, 0, triggers, lightbar)
}

pub fn dualsense_report_seq(bluetooth: bool, seq: u8, triggers: Triggers, lightbar: Option<[u8; 3]>) -> Vec<u8> {
    let mut r = vec![0u8; if bluetooth { 78 } else { 48 }];
    let common = if bluetooth {
        r[0] = 0x31;
        r[1] = (seq & 0x0F) << 4;
        r[2] = 0x10; // the tag Sony's driver sends
        3
    } else {
        r[0] = 0x02;
        1
    };
    if triggers.right[0] != 0 {
        r[common] |= 0x04;
        r[common + 10..common + 21].copy_from_slice(&triggers.right);
    }
    if triggers.left[0] != 0 {
        r[common] |= 0x08;
        r[common + 21..common + 32].copy_from_slice(&triggers.left);
    }
    if let Some([red, green, blue]) = lightbar {
        r[common + 1] |= 0x04; // light bar control
        r[common + 38] |= 0x02; // light bar setup control
        r[common + 41] = 0x02; // the start-up light faded out
        r[common + 44] = red;
        r[common + 45] = green;
        r[common + 46] = blue;
    }
    if bluetooth {
        let crc = crc32(&[&[0xA2], &r[..74]]);
        r[74..].copy_from_slice(&crc.to_le_bytes());
    }
    r
}

/// A pad in `HID_ID=<bus>:<vendor>:<product>` (a hidraw device's uevent): its kind and whether
/// it is on Bluetooth (bus 5).
pub fn in_uevent(uevent: &str) -> Option<(Sony, bool)> {
    let id = uevent.lines().find_map(|l| l.strip_prefix("HID_ID="))?;
    let mut parts = id.trim().split(':').map(|p| u32::from_str_radix(p, 16).ok());
    let (bus, vendor, product) = (parts.next()??, parts.next()??, parts.next()??);
    let pad = Sony::of(u16::try_from(vendor).ok()?, u16::try_from(product).ok()?)?;
    Some((pad, bus == 5))
}

/// The PlayStation pads' hidraw nodes, from sysfs.
fn hidraw_pads() -> Vec<(PathBuf, Sony, bool)> {
    let Ok(dir) = std::fs::read_dir("/sys/class/hidraw") else {
        return Vec::new();
    };
    let mut found: Vec<(PathBuf, Sony, bool)> = dir
        .filter_map(|e| {
            let e = e.ok()?;
            let uevent = std::fs::read_to_string(e.path().join("device/uevent")).ok()?;
            let (pad, bt) = in_uevent(&uevent)?;
            Some((PathBuf::from("/dev").join(e.file_name()), pad, bt))
        })
        .collect();
    found.sort_by(|a, b| a.0.cmp(&b.0));
    found
}

/// Whether a PlayStation pad (DualSense, DualSense Edge, DualShock 4) is connected, from sysfs
/// alone (nothing is opened).
pub fn present() -> bool {
    !hidraw_pads().is_empty()
}

/// Where the trigger effects come from ([`start_triggers`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TriggerSource {
    /// The title's effects ([`set_title_triggers`]), else its `SetRumbleState` trigger levels.
    Title,
    /// A strong vibration on both triggers, to tell a pad that takes effects (larp's 2).
    Test,
    /// The title's PlayStation presets: brake curve left, rifle right (larp's 3).
    Demo,
}

#[derive(Clone, Copy, Default)]
struct Wanted {
    source: Option<TriggerSource>,
    lightbar: Option<[u8; 3]>,
    /// The title's own light bar colour ([`set_title_lightbar`]); `lightbar` wins over it.
    title_lightbar: Option<[u8; 3]>,
    hooked: Triggers,
    levels: Triggers,
    /// Bumped at every change, for the writer.
    serial: u64,
}

static WANTED: std::sync::LazyLock<Mutex<Wanted>> = std::sync::LazyLock::new(Mutex::default);

fn wanted() -> std::sync::MutexGuard<'static, Wanted> {
    WANTED.lock().unwrap_or_else(|e| e.into_inner())
}

impl Wanted {
    /// The effects to send now.
    fn triggers(&self) -> Triggers {
        match self.source {
            None => Triggers::default(),
            Some(TriggerSource::Test) => Triggers { left: zone_effect(0x21, 7, 0), right: zone_effect(0x21, 7, 0) },
            Some(TriggerSource::Demo) => Triggers {
                left: title_presets::resistance(title_presets::VEH_BRAKE_HEAVY),
                right: title_presets::resistance(title_presets::RIFLE_SHOTGUN_SNIPER),
            },
            Some(TriggerSource::Title) => {
                // A released or unwritten side falls back independently. If its level
                // is also zero, resolve_trigger_transition sends one physical release.
                let choose = |effect: Trigger, level| match effect[0] {
                    0 | 0x05 => level,
                    _ => effect,
                };
                Triggers { left: choose(self.hooked.left, self.levels.left),
                           right: choose(self.hooked.right, self.levels.right) }
            }
        }
    }

    fn color(&self) -> Option<[u8; 3]> {
        self.lightbar.or(self.title_lightbar)
    }

    fn changed(&mut self) {
        self.serial += 1;
        super::host::wake();
    }
}

/// Turns the trigger effects on, from `source` on the selected pad. Before the title runs.
pub fn start_triggers(source: TriggerSource) {
    {
        let mut w = wanted();
        w.source = Some(source);
        w.changed();
    }
    eprintln!("nativ64: DualSense adaptive triggers on ({source:?})");
}

// The single host worker publishes this only after matching the selected pad's
// HID parent and opening its output handle. Hook placement alone is not enough.
static ACTIVE_TRIGGERS: AtomicBool = AtomicBool::new(false);

pub fn title_triggers() -> bool {
    ACTIVE_TRIGGERS.load(Ordering::Acquire)
}

/// The title's own effects, built for this frame (a patch reads them from the title).
pub fn set_title_triggers(t: Triggers) {
    let mut w = wanted();
    if w.hooked != t {
        w.hooked = t;
        w.changed();
    }
}

/// The title's own light bar colour (a patch reads it from the title), unless
/// `NATIV64_DS_LIGHTBAR` set one.
pub(super) fn set_title_lightbar(rgb: [u8; 3]) {
    let mut w = wanted();
    if w.title_lightbar != Some(rgb) {
        w.title_lightbar = Some(rgb);
        if w.lightbar.is_none() {
            w.changed();
        }
    }
}

/// The trigger levels of the title's `SetRumbleState` (0 to 1).
pub(super) fn set_levels(left: f32, right: f32) {
    let mut w = wanted();
    if w.source != Some(TriggerSource::Title) {
        return;
    }
    let t = Triggers { left: vibration(left), right: vibration(right) };
    if w.levels != t {
        w.levels = t;
        w.changed();
    }
}

/// `NATIV64_DS_LIGHTBAR`, read at the first `GameInputCreate`.
pub(super) fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Ok(raw) = std::env::var("NATIV64_DS_LIGHTBAR") else { return };
        if raw == "title" { return; }
        match parse_lightbar(&raw) {
            Some(rgb) => {
                {
                    let mut w = wanted();
                    w.lightbar = Some(rgb);
                    w.changed();
                }
                eprintln!("nativ64: DualSense light bar {:02x}{:02x}{:02x} (NATIV64_DS_LIGHTBAR)", rgb[0], rgb[1], rgb[2]);
            }
            None => eprintln!("nativ64: NATIV64_DS_LIGHTBAR={raw:?}: not RRGGBB or red, amber, magenta, white, off: left alone"),
        }
    });
}

/// Resolve an evdev/joydev or hidraw character device to its sysfs device.
pub(super) fn sys_device(metadata: &std::fs::Metadata) -> Option<PathBuf> {
    if !metadata.file_type().is_char_device() {
        return None;
    }
    let dev = metadata.rdev();
    std::fs::canonicalize(format!(
        "/sys/dev/char/{}:{}/device",
        libc::major(dev),
        libc::minor(dev)
    ))
    .ok()
}

/// The kernel input device lives below its HID parent; SDL HIDAPI can name the HID itself.
fn same_pad(selected: &Path, hid: &Path) -> bool {
    selected.starts_with(hid)
}

struct OpenPad {
    file: std::fs::File,
    bt: bool,
    /// The next Bluetooth sequence number.
    seq: u8,
    sent: Triggers,
    serial: Option<u64>,
    /// The title's light bar colour was sent (not `NATIV64_DS_LIGHTBAR`'s): put back at shutdown.
    title_lit: bool,
}
impl OpenPad {
    fn send(&mut self, triggers: Triggers, lightbar: Option<[u8; 3]>) -> std::io::Result<()> {
        let r = dualsense_report_seq(self.bt, self.seq, triggers, lightbar);
        self.seq = (self.seq + 1) & 0x0F;
        self.file.write_all(&r)
    }
}
impl Drop for OpenPad {
    fn drop(&mut self) {
        if self.sent != Triggers::default() || self.title_lit {
            let off = resolve_trigger_transition(self.sent, Triggers::default());
            let lightbar = self.title_lit.then_some(super::pad_effects::LIGHT_BAR_DEFAULT);
            let _ = self.send(off, lightbar);
        }
    }
}

/// Whether the selected input is Steam Input's virtual pad (`28DE:11FF`), which stands in for
/// the real one: then the effects go to a DualSense directly.
fn steam_virtual_input(selected: &Path) -> bool {
    let id = |f: &str| {
        std::fs::read_to_string(selected.join("id").join(f))
            .ok()
            .and_then(|s| u16::from_str_radix(s.trim(), 16).ok())
    };
    (id("vendor"), id("product")) == (Some(0x28de), Some(0x11ff))
}

/// Which hidraw pad takes the effects: the selected pad's own, or, under Steam Input's virtual
/// pad, the first DualSense, wired ones first (their reports need no Bluetooth round trip).
fn pick_target<'a>(
    selected: &Path,
    pads: &'a [(PathBuf, Sony, bool, PathBuf)],
    steam: bool,
) -> Option<&'a (PathBuf, Sony, bool, PathBuf)> {
    let dualsenses = || pads.iter().filter(|p| p.1 == Sony::DualSense);
    dualsenses()
        .find(|p| same_pad(selected, &p.3))
        .or_else(|| steam.then(|| dualsenses().min_by_key(|p| p.2)).flatten())
}
fn open_selected(selected: &Path) -> std::io::Result<Option<OpenPad>> {
    let pads: Vec<_> = hidraw_pads()
        .into_iter()
        .filter_map(|(path, kind, bt)| {
            let hid = Path::new("/sys/class/hidraw").join(path.file_name()?).join("device").canonicalize().ok()?;
            Some((path, kind, bt, hid))
        })
        .collect();
    let steam = steam_virtual_input(selected);
    let Some((path, _, bt, hid)) = pick_target(selected, &pads, steam) else {
        return Ok(None);
    };
    let file = OpenOptions::new()
        .write(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(path)?;
    // Hotplug can recycle /dev/hidrawN between discovery and open. Check the fd
    // before sending anything; use that same fd to release the effects at shutdown.
    if !sys_device(&file.metadata()?).is_some_and(|h| same_pad(&h, hid)) {
        return Ok(None);
    }
    if steam {
        eprintln!("nativ64: Steam Input's virtual pad is selected: DualSense effects go to {}", path.display());
    }
    Ok(Some(OpenPad {
        file,
        bt: *bt,
        seq: 0,
        sent: Triggers::default(),
        serial: None,
        title_lit: false,
    }))
}

/// One line per PlayStation pad for `--list-pads`: whether its effects can be written and its
/// touchpad click read, and what to install when not.
pub fn access_report() -> Vec<String> {
    let writable = |p: &Path| {
        std::ffi::CString::new(p.as_os_str().as_encoded_bytes())
            .is_ok_and(|c| unsafe { libc::access(c.as_ptr(), libc::W_OK) } == 0)
    };
    let readable = |p: &Path| {
        std::ffi::CString::new(p.as_os_str().as_encoded_bytes())
            .is_ok_and(|c| unsafe { libc::access(c.as_ptr(), libc::R_OK) } == 0)
    };
    let mut lines = Vec::new();
    let mut missing = false;
    for (path, kind, bt) in hidraw_pads() {
        let hid = Path::new("/sys/class/hidraw").join(path.file_name().unwrap_or_default()).join("device");
        let raw_ok = writable(&path) && readable(&path);
        let touch = super::touchpad::touchpad_node(&hid).is_some_and(|n| readable(&n)) || readable(&path);
        missing |= !raw_ok || !touch;
        lines.push(format!(
            "PlayStation {} {} ({}): effects {}, touchpad click {}",
            if kind == Sony::DualSense { "DualSense" } else { "DualShock 4" },
            path.display(),
            if bt { "Bluetooth" } else { "USB" },
            if kind != Sony::DualSense { "not used" } else if raw_ok { "writable" } else { "NOT writable" },
            if touch { "readable" } else { "NOT readable" },
        ));
    }
    if missing {
        lines.push("PlayStation pads need the udev rule 70-nativ64-dualsense.rules for effects and the touchpad: see docs/launcher.md, Controller".into());
    }
    lines
}

#[derive(Default)]
pub(super) struct Output {
    pad: Option<OpenPad>,
    generation: u64,
    retry: Option<Instant>,
    warned: bool,
}
impl Output {
    pub fn update(&mut self, generation: u64, selected: Option<&Path>) {
        let current = *wanted();
        self.write_selected(generation, selected, current, open_selected);
        ACTIVE_TRIGGERS.store(self.has_title_triggers(current), Ordering::Release);
    }

    fn has_title_triggers(&self, current: Wanted) -> bool {
        self.pad.is_some() && current.source == Some(TriggerSource::Title)
    }

    fn write_selected(&mut self, generation: u64, selected: Option<&Path>, w: Wanted,
                      open: impl FnOnce(&Path) -> std::io::Result<Option<OpenPad>>) {
        if self.generation != generation || selected.is_none() && self.pad.is_some() {
            *self = Self {
                generation,
                ..Default::default()
            };
        }
        let Some(selected) = selected else {
            return;
        };
        if w.source.is_none() && w.color().is_none() {
            return;
        }
        if self.pad.as_ref().is_some_and(|p| p.serial == Some(w.serial)) ||
            self.retry.is_some_and(|t| t > Instant::now()) {
            return;
        }
        if self.pad.is_none() {
            self.retry = Some(Instant::now() + Duration::from_secs(2));
            match open(selected) {
                Ok(Some(pad)) => self.pad = Some(pad),
                Ok(None) => return,
                Err(e) => {
                    if !self.warned {
                        eprintln!("nativ64: cannot open selected DualSense for effects: {e}");
                    }
                    self.warned = true;
                    return;
                }
            }
        }
        self.retry = None;
        let pad = self.pad.as_mut().unwrap();
        let triggers = w.triggers();
        let lightbar = w.color();
        let out = resolve_trigger_transition(pad.sent, triggers);
        if out == Triggers::default() && lightbar.is_none() {
            pad.serial = Some(w.serial);
            return;
        }
        match pad.send(out, lightbar) {
            Ok(()) => {
                pad.sent = triggers;
                pad.serial = Some(w.serial);
                pad.title_lit = w.lightbar.is_none() && lightbar.is_some();
                self.warned = false;
            }
            Err(e) => {
                if !self.warned {
                    eprintln!("nativ64: selected DualSense refused the report: {e}");
                }
                self.warned = true;
                self.pad = None;
                self.retry = Some(Instant::now() + Duration::from_secs(2));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dualsense_effects_match_the_selected_hid_not_the_first_of_that_model() {
        let first = Path::new("/sys/devices/0003:054C:0CE6.0001");
        let second = Path::new("/sys/devices/0003:054C:0CE6.00010");
        for selected in [second.to_owned(), second.join("input/input8")] {
            assert!(!same_pad(&selected, first));
            assert!(same_pad(&selected, second));
        }
    }

    #[test]
    fn only_a_selected_writable_dualsense_activates_and_replays_on_reconnect() {
        use std::{io::Read, os::{fd::OwnedFd, unix::net::UnixStream}};
        let mut output = Output::default();
        let path = Some(Path::new("selected"));
        let w = Wanted { source: Some(TriggerSource::Title),
                         hooked: Triggers { left: vibration(0.7), ..Default::default() },
                         title_lightbar: Some([10, 20, 30]), ..Default::default() };
        output.write_selected(1, path, Wanted::default(), |_| panic!("off must not open HID"));
        output.write_selected(1, path, w, |_| Ok(None)); // non-Sony
        assert!(!output.has_title_triggers(w));
        for (generation, bt) in [(2, false), (4, true)] {
            let (file, mut peer) = UnixStream::pair().unwrap();
            peer.set_read_timeout(Some(Duration::from_secs(1))).unwrap();
            output.write_selected(generation, path, w, |_| Ok(Some(OpenPad {
                file: std::fs::File::from(OwnedFd::from(file)), bt, seq: 0,
                sent: Triggers::default(), serial: None, title_lit: false,
            })));
            assert!(output.has_title_triggers(w));
            assert!(!output.has_title_triggers(Wanted { source: None, ..w }));
            let mut bytes = vec![0; if bt { 78 } else { 48 }];
            peer.read_exact(&mut bytes).unwrap();
            assert_eq!(bytes, dualsense_report(bt, w.hooked, w.title_lightbar));
            output.write_selected(generation + 1, None, w, |_| panic!("disconnected"));
            assert!(!output.has_title_triggers(w));
            peer.read_exact(&mut bytes).unwrap();
            let release = Triggers { left: effect_off(), ..Default::default() };
            // The second report of this pad: sequence 1 on Bluetooth.
            assert_eq!(bytes, dualsense_report_seq(bt, 1, release, Some(super::super::pad_effects::LIGHT_BAR_DEFAULT)));
        }
    }

    #[test]
    fn bluetooth_reports_count_their_sequence() {
        let r = dualsense_report_seq(true, 5, Triggers::default(), Some([1, 2, 3]));
        assert_eq!(&r[..3], &[0x31, 0x50, 0x10]);
        assert_eq!(&r[74..78], &crc32(&[&[0xA2], &r[..74]]).to_le_bytes());
        assert_eq!(dualsense_report_seq(true, 16, Triggers::default(), None)[1], 0, "wraps at 16");
        assert_eq!(dualsense_report_seq(false, 5, Triggers::default(), None), dualsense_report(false, Triggers::default(), None),
                   "USB reports carry no sequence");
    }

    #[test]
    fn steam_inputs_take_the_first_dualsense_wired_first() {
        let pad = |n: &str, kind, bt, hid: &str| (PathBuf::from(n), kind, bt, PathBuf::from(hid));
        let pads = [
            pad("/dev/hidraw1", Sony::DualShock4, false, "/sys/devices/a/0003:054C:09CC.0001"),
            pad("/dev/hidraw2", Sony::DualSense, true, "/sys/devices/b/0005:054C:0CE6.0002"),
            pad("/dev/hidraw3", Sony::DualSense, false, "/sys/devices/c/0003:054C:0CE6.0003"),
        ];
        let own = Path::new("/sys/devices/b/0005:054C:0CE6.0002/input/input9");
        assert_eq!(pick_target(own, &pads, false).unwrap().0, Path::new("/dev/hidraw2"), "the selected pad's own");
        let steam = Path::new("/sys/devices/virtual/input/input20");
        assert!(pick_target(steam, &pads, false).is_none(), "another pad: none");
        assert_eq!(pick_target(steam, &pads, true).unwrap().0, Path::new("/dev/hidraw3"), "wired first");
        assert!(pick_target(steam, &pads[..1], true).is_none(), "a DualShock 4 takes no effects");
    }

    #[test]
    fn teardown_puts_back_the_light_bar_after_the_titles_colour() {
        use std::{io::Read, os::{fd::OwnedFd, unix::net::UnixStream}};
        let (file, mut peer) = UnixStream::pair().unwrap();
        drop(OpenPad { file: std::fs::File::from(OwnedFd::from(file)), bt: false, seq: 0,
            sent: Triggers::default(), serial: Some(1), title_lit: true });
        let mut bytes = [0; 48];
        peer.read_exact(&mut bytes).unwrap();
        assert_eq!(bytes[0], 0x02);
        assert_eq!(bytes[1], 0, "light-only mode leaves triggers untouched");
        assert_eq!(bytes[2] & 0x04, 0x04, "light bar control");
        assert_eq!(&bytes[45..48], &super::super::pad_effects::LIGHT_BAR_DEFAULT);
    }

    #[test]
    fn teardown_releases_effects_on_the_open_handle() {
        use std::{io::Read, os::{fd::OwnedFd, unix::net::UnixStream}};
        let (file, mut peer) = UnixStream::pair().unwrap();
        drop(OpenPad { file: std::fs::File::from(OwnedFd::from(file)), bt: false, seq: 0,
            sent: Triggers { left: vibration(0.5), ..Default::default() }, serial: Some(1), title_lit: false });
        let mut bytes = [0; 48];
        peer.read_exact(&mut bytes).unwrap();
        assert_eq!(bytes.as_slice(), dualsense_report(false, Triggers { left: effect_off(), right: [0; 11] }, None));
    }

    #[test]
    fn sony_pads_are_known_by_vendor_and_product() {
        assert_eq!(Sony::of(0x054C, 0x0CE6), Some(Sony::DualSense));
        assert_eq!(Sony::of(0x054C, 0x0DF2), Some(Sony::DualSense));
        assert_eq!(Sony::of(0x054C, 0x05C4), Some(Sony::DualShock4));
        assert_eq!(Sony::of(0x054C, 0x09CC), Some(Sony::DualShock4));
        assert_eq!(Sony::of(0x054C, 0x0BA0), Some(Sony::DualShock4));
        assert_eq!(Sony::of(0x054C, 0x0268), None); // DualShock 3
        assert_eq!(Sony::of(0x045E, 0x0B12), None);
    }

    #[test]
    fn pads_are_found_in_hidraw_uevents() {
        let usb = "DRIVER=playstation\nHID_ID=0003:0000054C:00000CE6\nHID_NAME=Sony Interactive Entertainment Wireless Controller\n";
        assert_eq!(in_uevent(usb), Some((Sony::DualSense, false)));
        assert_eq!(in_uevent("HID_ID=0005:0000054C:000009CC\n"), Some((Sony::DualShock4, true)));
        assert_eq!(in_uevent("HID_ID=0003:0000045E:00000B12\n"), None);
        assert_eq!(in_uevent("HID_NAME=x\n"), None);
        assert_eq!(in_uevent("HID_ID=zz\n"), None);
    }

    #[test]
    fn the_crc_is_ieee_crc_32() {
        assert_eq!(crc32(&[b"1234", b"56789"]), 0xCBF4_3926);
    }

    #[test]
    fn reports_carry_trigger_effects_and_never_the_motors() {
        let triggers = Triggers { right: [0x06, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], left: [0x03, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20] };
        let r = dualsense_report(false, triggers, None);
        assert_eq!(r.len(), 48);
        assert_eq!(r[0], 0x02);
        assert_eq!(r[1], 0x04 | 0x08, "the trigger flags alone: the kernel keeps the motors");
        assert_eq!(&r[3..5], &[0, 0]);
        assert_eq!(&r[11..22], &triggers.right);
        assert_eq!(&r[22..33], &triggers.left);
        // Bluetooth: three bytes further in, the CRC at 74
        let r = dualsense_report(true, triggers, None);
        assert_eq!(r.len(), 78);
        assert_eq!(&r[..3], &[0x31, 0x00, 0x10]);
        assert_eq!(r[3], 0x04 | 0x08);
        assert_eq!(&r[13..24], &triggers.right);
        assert_eq!(&r[24..35], &triggers.left);
        assert_eq!(&r[74..78], &crc32(&[&[0xA2], &r[..74]]).to_le_bytes());
        // nothing asked: nothing flagged
        let r = dualsense_report(false, Triggers::default(), None);
        assert!(r[1..].iter().all(|&b| b == 0));
    }

    #[test]
    fn reports_carry_the_light_bar() {
        let usb = dualsense_report(false, Triggers::default(), Some(title_presets::LIGHTBAR_MAGENTA));
        assert_eq!((usb[1], usb[2] & 0x04, usb[39] & 0x02, usb[42]), (0, 0x04, 0x02, 0x02));
        assert_eq!(&usb[45..48], &[0xF3, 0x30, 0xD9]);
        let bt = dualsense_report(true, Triggers::default(), Some(title_presets::LIGHTBAR_RED));
        assert_eq!(bt[4] & 0x04, 0x04);
        assert_eq!(&bt[47..50], &[0xFF, 0x00, 0x00]);
    }

    #[test]
    fn light_bar_colours() {
        assert_eq!(parse_lightbar("FF0080"), Some([0xFF, 0x00, 0x80]));
        assert_eq!(parse_lightbar("#00ff00"), Some([0, 0xFF, 0]));
        assert_eq!(parse_lightbar(" Red "), Some(title_presets::LIGHTBAR_RED));
        assert_eq!(parse_lightbar("orange"), Some(title_presets::LIGHTBAR_AMBER));
        assert_eq!(parse_lightbar("off"), Some([0, 0, 0]));
        assert_eq!(parse_lightbar("12345"), None);
        assert_eq!(parse_lightbar("gg0000"), None);
        assert_eq!(parse_lightbar("éé0000"), None);
    }

    #[test]
    fn trigger_modes_map_the_title_effect_types() {
        // larp's tests
        assert_eq!(title_effect(3, [0.0, 1.0, 0.5], 0)[0], 0x21);
        assert_eq!(title_effect(4, [0.5, 0.0, 0.0], 0)[0], 0x26);
        assert_eq!(title_effect(6, [0.2, 0.8, 1.0], 0)[0], 0x25);
        assert_eq!(title_effect(7, [0.2, 0.8, 1.0], 0)[0], 0x21);
        assert_eq!(title_effect(59, [0.0, 0.0, 0.0], 0)[0], 0x05);
        assert_eq!(title_effect(12, [0.0; 3], 0)[0], 0);
        let weapon = title_effect(6, [0.5, 1.0, 1.0], 0);
        assert_eq!(weapon[0], 0x25);
        assert_eq!(&weapon[1..3], &[0xE0, 0x03]);
        // the strengths and the reset
        assert_eq!(title_effect(0, [1.0, 0.0, 0.0], 0), vibration(1.0));
        assert_eq!(title_effect(10, [0.0; 3], 255), vibration(1.0));
        assert_eq!(title_effect(10, [0.0; 3], 0), [0; 11]);
        assert_eq!(title_effect(2, [0.0; 3], 0), effect_off());
    }

    #[test]
    fn trigger_levels_use_the_vibration_form_and_release_cleanly() {
        let eff = vibration(1.0);
        assert_eq!(eff[0], 0x26);
        assert_eq!(&eff[1..3], &[0xFF, 0x03]);
        assert_eq!(&eff[3..7], &[0xFF, 0xFF, 0xFF, 0x3F]);
        assert_eq!(eff[9], 80);
        assert_eq!(vibration(0.0), [0u8; 11]);
        let active = Triggers { left: eff, right: [0u8; 11] };
        let released = resolve_trigger_transition(active, Triggers::default());
        assert_eq!(released.left, effect_off());
        assert_eq!(released.right, [0u8; 11]);
    }

    #[test]
    fn title_presets_encode_multi_position() {
        let pistol = title_presets::resistance([1, 1, 1, 1, 1, 1, 1, 1, 2, 1]);
        assert_eq!(pistol[0], 0x21);
        assert_eq!(&pistol[1..3], &[0xFF, 0x03]);
        let packed = u32::from_le_bytes(pistol[3..7].try_into().unwrap());
        assert_eq!((packed >> (3 * 8)) & 0x7, 1);
        assert_eq!((packed >> (3 * 7)) & 0x7, 0);
        let brake = title_presets::resistance(title_presets::VEH_BRAKE_HEAVY);
        assert_eq!(&brake[1..3], &[0xF8, 0x03]);
    }

    #[test]
    fn the_source_chooses_the_effects() {
        let mut w = Wanted::default();
        w.levels = Triggers { left: vibration(0.5), right: [0; 11] };
        assert_eq!(w.triggers(), Triggers::default(), "off: nothing");
        w.source = Some(TriggerSource::Title);
        assert_eq!(w.triggers(), w.levels, "no effect of the title's: the levels");
        w.hooked = Triggers { left: effect_off(), right: vibration(0.75) };
        let active = w.triggers();
        assert_eq!(active.left, w.levels.left);
        assert_eq!(active.right, w.hooked.right);
        w.hooked.right = effect_off();
        assert_eq!(w.triggers(), w.levels, "released triggers restore the levels");
        assert_eq!(resolve_trigger_transition(active, w.triggers()).right, effect_off());
        w.levels.right = vibration(0.25);
        assert_eq!(w.triggers().right, w.levels.right);
        w.title_lightbar = Some([1, 2, 3]);
        assert_eq!(w.color(), w.title_lightbar);
        w.lightbar = Some([0, 0, 0]);
        assert_eq!(w.color(), w.lightbar, "fixed black wins over title colours");
        w.source = Some(TriggerSource::Test);
        assert_eq!(w.triggers().left[0], 0x21);
        w.source = Some(TriggerSource::Demo);
        assert_eq!(w.triggers().right, title_presets::resistance(title_presets::RIFLE_SHOTGUN_SNIPER));
    }
}
