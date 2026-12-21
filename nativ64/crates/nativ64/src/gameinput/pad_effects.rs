//! The title's own pad effects for a DualSense: its adaptive-trigger effects (L2, R2) and its
//! light bar colour (police lights and the rest), taken from the title's effect list handler
//! (slot 7 of the pad class vtable, image+0x65f1cf0, which holds image+0xc16250 in Series
//! 1.0.2.1) and handed to [`super::playstation`]'s writer.
//!
//! Ported from mythical - larp (`crates/larp-loader/src/pad_effects.rs` and the trigger encoder
//! of `sony_pad.rs`, GPL-3.0): the effect kinds, the PS5 build's two trigger records sent
//! together, the pad API's range check, and the encoding into the DualSense's eleven bytes.
//! The vtable slot is written through a [`PatchSet`] that checks it holds the stock handler
//! first; on any other build nothing is placed.
//!
//! Opt in independently with `NATIV64_DS_TRIGGERS=1` and `NATIV64_DS_LIGHTBAR=title`.
//! Keep the latest request across reconnects. Only the selected DualSense's writer
//! may activate trigger capabilities or send an output report.

use std::sync::{Mutex, OnceLock};

use super::playstation::{self, Triggers};
use crate::image_patch::{Patch, PatchSet, Patcher};

/// The pad class vtable's effect-list slot, and the stock handler it holds (Series 1.0.2.1).
const SLOT: u32 = 0x65f_1cf0;
const HANDLER: u64 = 0xc1_6250;

/// The light bar colour the title asks for when it resets the light bar (kind 2 on target 4).
pub(super) const LIGHT_BAR_DEFAULT: [u8; 3] = [0, 0, 64];

#[repr(C)]
struct EffectList {
    items: *const *const u8,
    count: u32,
}

type Handler = unsafe extern "win64" fn(usize, *const EffectList) -> u8;
type EffectKind = unsafe extern "win64" fn(*const u8) -> i32;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Options {
    triggers: bool,
    lightbar: bool,
}

impl Options {
    fn parse(pad: Option<&str>, triggers: Option<&str>, lightbar: Option<&str>) -> Self {
        if super::host::Mode::parse(pad) == super::host::Mode::Off {
            return Self::default();
        }
        Self {
            triggers: triggers == Some("1"),
            lightbar: lightbar == Some("title"),
        }
    }

    fn env() -> Self {
        Self::parse(
            std::env::var("NATIV64_PAD").ok().as_deref(),
            std::env::var("NATIV64_DS_TRIGGERS").ok().as_deref(),
            std::env::var("NATIV64_DS_LIGHTBAR").ok().as_deref(),
        )
    }
}

/// No title hook for ordinary rumble, a fixed colour or stock settings.
pub fn requested() -> bool {
    Options::env() != Options::default()
}

struct Hook {
    original: Handler,
    image: std::ops::Range<usize>,
    options: Options,
    log: bool,
    state: Mutex<State>,
}

static HOOK: OnceLock<Hook> = OnceLock::new();

/// One adaptive-trigger effect as the title describes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Effect {
    Off,
    Feedback {
        position: u8,
        strength: u8,
    },
    Weapon {
        start: u8,
        end: u8,
        strength: u8,
    },
    Vibration {
        position: u8,
        amplitude: u8,
        frequency: u8,
    },
    MultiFeedback([u8; 10]),
    Slope {
        start: u8,
        end: u8,
        start_strength: u8,
        end_strength: u8,
    },
    MultiVibration {
        frequency: u8,
        amplitudes: [u8; 10],
    },
}

impl Effect {
    /// Whether the PS5 pad API (`scePadSetTriggerEffect`) takes these parameters: positions
    /// 0-9 (weapon start 2-7, end after start up to 8; slope start 0-8, end after start up to
    /// 9), strengths and amplitudes 0-8 (slope strengths 1-8). The PS5 build hands the title's
    /// bytes to it unchecked, so a value out of range fails the call instead of being clamped.
    fn in_range(&self) -> bool {
        match *self {
            Effect::Off => true,
            Effect::Feedback { position, strength } => position <= 9 && strength <= 8,
            Effect::Weapon { start, end, strength } => {
                (2..=7).contains(&start) && end > start && end <= 8 && strength <= 8
            }
            Effect::Vibration {
                position, amplitude, ..
            } => position <= 9 && amplitude <= 8,
            Effect::MultiFeedback(zones) => zones.iter().all(|&s| s <= 8),
            Effect::Slope {
                start,
                end,
                start_strength,
                end_strength,
            } => {
                start <= 8
                    && end > start
                    && end <= 9
                    && (1..=8).contains(&start_strength)
                    && (1..=8).contains(&end_strength)
            }
            Effect::MultiVibration { amplitudes, .. } => amplitudes.iter().all(|&a| a <= 8),
        }
    }

    /// The DualSense's eleven bytes. Called after checking both records.
    fn encode(self) -> playstation::Trigger {
        use playstation::{effect_off, encode_multi_position};
        let from = |position: u8, strength| {
            let mut zones = [0; 10];
            zones[usize::from(position)..].fill(strength);
            zones
        };
        match self {
            Effect::Off
            | Effect::Weapon { strength: 0, .. }
            | Effect::Vibration { frequency: 0, .. }
            | Effect::MultiVibration { frequency: 0, .. } => effect_off(),
            Effect::Feedback { position, strength } => encode_multi_position(0x21, from(position, strength), 0),
            Effect::Weapon { start, end, strength } => {
                let mut out = [0; 11];
                let mask = (1u16 << start) | (1u16 << end);
                out[0] = 0x25;
                out[1..3].copy_from_slice(&mask.to_le_bytes());
                out[3] = strength - 1;
                out
            }
            Effect::Vibration {
                position,
                amplitude,
                frequency,
            } => encode_multi_position(0x26, from(position, amplitude), frequency),
            Effect::MultiFeedback(z) => encode_multi_position(0x21, z, 0),
            Effect::Slope {
                start,
                end,
                start_strength,
                end_strength,
            } => {
                let slope = (f32::from(end_strength) - f32::from(start_strength)) / f32::from(end - start);
                let mut zones = from(end, end_strength);
                for i in start..end {
                    zones[usize::from(i)] = (f32::from(start_strength) + slope * f32::from(i - start)).round() as u8;
                }
                encode_multi_position(0x21, zones, 0)
            }
            Effect::MultiVibration { frequency, amplitudes } => encode_multi_position(0x26, amplitudes, frequency),
        }
    }
}

#[derive(Default)]
struct State {
    records: [Option<Effect>; 2],
    dirty: bool,
}

/// What one effect of the list asks for.
#[derive(Debug, PartialEq, Eq)]
enum Asked {
    Nothing,
    Trigger,
    LightBar([u8; 3]),
}

impl State {
    /// One effect of the list: `fields` are the 24 bytes after its vtable (target, then values).
    fn apply(&mut self, kind: i32, fields: &[u8; 24]) -> Asked {
        let target = u32::from_le_bytes([fields[0], fields[1], fields[2], fields[3]]);
        let v = &fields[8..];
        if target == 4 {
            return match kind {
                1 => Asked::LightBar([v[0], v[1], v[2]]),
                2 => Asked::LightBar(LIGHT_BAR_DEFAULT),
                _ => Asked::Nothing,
            };
        }
        let trigger = match target {
            2 => 0,
            3 => 1,
            _ => return Asked::Nothing,
        };
        let mut ten = [0u8; 10];
        ten.copy_from_slice(&v[..10]);
        let effect = match kind {
            2 => Effect::Off,
            3 => Effect::Feedback {
                position: v[0],
                strength: v[1],
            },
            4 => Effect::Weapon {
                start: v[0],
                end: v[1],
                strength: v[2],
            },
            5 => Effect::Vibration {
                position: v[0],
                amplitude: v[1],
                frequency: v[2],
            },
            7 => Effect::MultiFeedback(ten),
            8 => Effect::Slope {
                start: v[0],
                end: v[1],
                start_strength: v[2],
                end_strength: v[3],
            },
            9 => {
                let mut amplitudes = [0u8; 10];
                amplitudes.copy_from_slice(&v[1..11]);
                Effect::MultiVibration {
                    frequency: v[0],
                    amplitudes,
                }
            }
            _ => return Asked::Nothing,
        };
        self.records[trigger] = Some(effect);
        self.dirty = true;
        Asked::Trigger
    }

    /// Both records, as the PS5 pad update sends them when a trigger effect came in (one never
    /// written goes out as Off). `None` when nothing came in, or when the PS5 would have had
    /// the call refused (a record out of range): both triggers then stay as they were.
    fn send(&mut self) -> Option<[Effect; 2]> {
        if !std::mem::take(&mut self.dirty) || !self.records.iter().flatten().all(Effect::in_range) {
            return None;
        }
        let both = self.records.map(|r| r.unwrap_or(Effect::Off));
        Some(both)
    }
}

impl Hook {
    // The title owns the effect objects for the duration of this call. As in
    // larp-hle, check the vtable and method against the mapped image first.
    unsafe fn capture(&self, list: *const EffectList) {
        let Some(list) = (unsafe { list.as_ref() }) else { return };
        if list.items.is_null() || !(1..=64).contains(&list.count) {
            return;
        }
        let mut light_bar = None;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let before = state.records;
        for i in 0..list.count as usize {
            // SAFETY: the title's array holds count object pointers. Each object
            // starts with its vtable pointer, then a 32-bit target at +8.
            let effect = unsafe { list.items.add(i).read_unaligned() };
            if effect.is_null() {
                continue;
            }
            let target = unsafe { effect.add(8).cast::<u32>().read_unaligned() };
            match target {
                2 | 3 if self.options.triggers => (),
                4 if self.options.lightbar => (),
                _ => continue,
            }
            let table = unsafe { effect.cast::<usize>().read_unaligned() };
            if table < self.image.start || table.saturating_add(16) > self.image.end {
                continue;
            }
            // SAFETY: slot 1 of the reviewed effect vtables returns the effect kind.
            let getter = unsafe { (table as *const usize).add(1).read_unaligned() };
            if !self.image.contains(&getter) {
                continue;
            }
            let get_kind: EffectKind = unsafe { std::mem::transmute(getter) };
            let kind = unsafe { get_kind(effect) };
            // Do not read the largest payload from a short effect or a reset.
            let len = match (target, kind) {
                (_, 2) => 0,
                (4, 1) => 3,
                (2 | 3, 3) => 2,
                (2 | 3, 4 | 5) => 3,
                (2 | 3, 7) => 10,
                (2 | 3, 8) => 4,
                (2 | 3, 9) => 11,
                _ => continue,
            };
            let mut fields = [0u8; 24];
            fields[..4].copy_from_slice(&target.to_le_bytes());
            if len > 0 {
                // SAFETY: the payload for the checked kind starts at +16.
                unsafe { std::ptr::copy_nonoverlapping(effect.add(16), fields[8..].as_mut_ptr(), len) };
            }
            if let Asked::LightBar(rgb) = state.apply(kind, &fields) {
                light_bar = Some(rgb);
            }
        }
        let sent = state.send();
        if self.log && state.records != before {
            eprintln!(
                "nativ64: pad effects: L2 {:?}, R2 {:?}{}",
                state.records[0],
                state.records[1],
                if sent.is_none() {
                    " (out of range: both triggers kept)"
                } else {
                    ""
                }
            );
        }
        if let Some([left, right]) = sent {
            playstation::set_title_triggers(Triggers {
                left: left.encode(),
                right: right.encode(),
            });
        }
        if let Some(rgb) = light_bar {
            playstation::set_title_lightbar(rgb);
        }
    }

    unsafe fn forward(&self, pad: usize, list: *const EffectList) -> u8 {
        if pad != 0 && super::vehicle_notch::placed() {
            // SAFETY: the title's pad object; +0x4c is its right trigger after the dead zone.
            super::vehicle_notch::sample_throttle(unsafe { ((pad + 0x4c) as *const f32).read_unaligned() });
        }
        // SAFETY: the original handler receives its own unmodified arguments.
        let result = unsafe { (self.original)(pad, list) };
        unsafe { self.capture(list) };
        result
    }
}

unsafe extern "win64" fn hook(pad: usize, list: *const EffectList) -> u8 {
    // SAFETY: place publishes the handler before the guest starts.
    unsafe { HOOK.get().unwrap().forward(pad, list) }
}

/// Install on the reviewed image only, before guest execution. Verify the original slot.
pub fn place(p: &mut Patcher) -> Result<&'static str, String> {
    let options = Options::env();
    if options == Options::default() {
        return Err("not requested".into());
    }
    if HOOK.get().is_some() {
        return Err("already placed".into());
    }
    let base = p.base() as usize;
    let end = base.checked_add(p.size()).ok_or("image range overflows")?;
    let stock = base
        .checked_add(HANDLER as usize)
        .filter(|&v| v < end)
        .ok_or("handler outside image")?;
    let ours = hook as *const () as usize;
    let set = PatchSet {
        name: "pad-effects".into(),
        patches: vec![Patch::new(
            "pad-effects.vtable-slot",
            SLOT,
            &stock.to_le_bytes(),
            &ours.to_le_bytes(),
        )],
    };
    p.apply(&set).map_err(|why| why.to_string())?;
    // SAFETY: the mapped build, source hash and original handler match.
    assert!(HOOK
        .set(Hook {
            original: unsafe { std::mem::transmute::<usize, Handler>(stock) },
            image: base..end,
            options,
            log: std::env::var("NATIV64_PAD_EFFECTS_LOG").as_deref() == Ok("1"),
            state: Mutex::default(),
        })
        .is_ok());
    if options.triggers {
        playstation::start_triggers(playstation::TriggerSource::Title);
        match super::vehicle_notch::place(p) {
            Ok(()) => eprintln!("nativ64: DualSense R2 throttle notch placed"),
            Err(why) if super::vehicle_notch::requested() => eprintln!("nativ64: DualSense R2 throttle notch not placed: {why}"),
            Err(_) => {}
        }
    }
    Ok(match (options.triggers, options.lightbar) {
        (true, true) => "DualSense triggers and light bar",
        (true, false) => "DualSense triggers",
        _ => "DualSense light bar",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fields(bytes: &[u8]) -> [u8; 24] {
        let mut f = [0u8; 24];
        f[..bytes.len()].copy_from_slice(bytes);
        f
    }

    fn state() -> State {
        State::default()
    }

    #[test]
    fn options_are_independent_and_opt_in() {
        assert_eq!(Options::parse(None, None, None), Options::default());
        assert_eq!(
            Options::parse(Some("off"), Some("1"), Some("title")),
            Options::default()
        );
        assert_eq!(Options::parse(None, Some("0"), Some("red")), Options::default());
        assert_eq!(
            Options::parse(None, Some("1"), Some("off")),
            Options {
                triggers: true,
                lightbar: false
            }
        );
        assert_eq!(
            Options::parse(None, None, Some("title")),
            Options {
                triggers: false,
                lightbar: true
            }
        );
    }

    #[test]
    fn forwards_the_original_result_even_without_effects() {
        extern "win64" fn original(pad: usize, list: *const EffectList) -> u8 {
            if list.is_null() {
                pad as u8
            } else {
                0
            }
        }
        let h = Hook {
            original,
            image: 0..0,
            options: Options::default(),
            log: false,
            state: Mutex::default(),
        };
        assert_eq!(unsafe { h.forward(0xa7, std::ptr::null()) }, 0xa7);
    }

    #[test]
    fn decodes_the_light_bar_and_a_weapon() {
        let mut s = state();
        assert_eq!(
            s.apply(1, &fields(&[4, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0x10, 0x20])),
            Asked::LightBar([0xFF, 0x10, 0x20])
        );
        assert_eq!(s.apply(2, &fields(&[4])), Asked::LightBar(LIGHT_BAR_DEFAULT));
        assert_eq!(s.apply(4, &fields(&[3, 0, 0, 0, 0, 0, 0, 0, 2, 6, 3])), Asked::Trigger);
        assert_eq!(
            s.send(),
            Some([
                Effect::Off,
                Effect::Weapon {
                    start: 2,
                    end: 6,
                    strength: 3
                }
            ])
        );
        assert_eq!(s.send(), None, "nothing new: nothing sent");
    }

    #[test]
    fn out_of_range_keeps_both_triggers_until_in_range() {
        let mut s = state();
        let multi = |s: &mut State, target: u8, z: [u8; 10]| {
            let mut f = vec![target, 0, 0, 0, 0, 0, 0, 0];
            f.extend_from_slice(&z);
            s.apply(7, &fields(&f));
        };
        multi(&mut s, 2, [1; 10]);
        multi(&mut s, 3, [0, 0, 5, 5, 9, 9, 9, 9, 9, 9]);
        assert_eq!(s.send(), None);
        s.apply(2, &fields(&[3]));
        assert_eq!(s.send(), Some([Effect::MultiFeedback([1; 10]), Effect::Off]));
    }

    #[test]
    fn encodes_as_mythical_larp_does() {
        assert_eq!(Effect::Off.encode()[0], 0x05);
        let w = Effect::Weapon {
            start: 2,
            end: 6,
            strength: 3,
        }
        .encode();
        assert_eq!(&w[..4], &[0x25, 0x44, 0x00, 0x02]);
        let f = Effect::Feedback {
            position: 5,
            strength: 8,
        }
        .encode();
        assert_eq!(f[0], 0x21);
        assert_eq!(u16::from_le_bytes([f[1], f[2]]), 0b11_1110_0000);
        let v = Effect::Vibration {
            position: 0,
            amplitude: 4,
            frequency: 40,
        }
        .encode();
        assert_eq!((v[0], v[9]), (0x26, 40));
        assert_eq!(Effect::MultiFeedback([0; 10]).encode()[0], 0x05, "no zone: off");
        assert_eq!(
            Effect::Weapon {
                start: 2,
                end: 6,
                strength: 0
            }
            .encode()[0],
            0x05
        );
    }

    #[test]
    fn ranges_match_the_pad_api() {
        assert!(Effect::Feedback {
            position: 9,
            strength: 8
        }
        .in_range());
        assert!(!Effect::Feedback {
            position: 10,
            strength: 8
        }
        .in_range());
        assert!(!Effect::Weapon {
            start: 1,
            end: 8,
            strength: 4
        }
        .in_range());
        assert!(!Effect::Slope {
            start: 0,
            end: 9,
            start_strength: 0,
            end_strength: 8
        }
        .in_range());
        assert!(!Effect::MultiVibration {
            frequency: 30,
            amplitudes: [9; 10]
        }
        .in_range());
    }
}
