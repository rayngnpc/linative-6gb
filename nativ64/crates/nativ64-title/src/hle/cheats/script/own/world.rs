//! The clock, the weather and the state of single entities.

use nativ64_script::{Call, Need, Undo, Value as LuaValue};

use super::{Answer, Cx, boolean, entity, int, typed};
use crate::hle::cheats::script::weather::{self, Weather};
use crate::hle::cheats::script::{BINDINGS, Bindings, RAIN, WEATHER};
use crate::hle::cheats::{clock_now, request_clock_from_script};
use crate::hle::natives::Kind::{Bool, Entity, Float, Int};
use crate::hle::natives::Value;
use crate::tables::cheats::script::Native;

/// `clock_pause(paused)`. The pause belongs to the calling script thread.
pub(super) fn clock_pause(cx: &Cx, args: &[LuaValue], undo: &mut Vec<Undo>) -> Answer {
    let a = typed(args, &[Bool])?;
    let on = boolean(&a[0]);
    cx.native(Native::PauseClock, a)?;
    if on {
        undo.push(
            Undo::call(
                "clock pause",
                Call::new("clock_pause", vec![LuaValue::Bool(false)]),
            )
            .owned_by(cx.owner())
            .key("clock pause"),
        );
    }
    Ok(Vec::new())
}

/// `clock_set(hour, minute)`. The title thread sets the clock at its next frame.
///
/// The title's setter only moves the clock forward. A time earlier in the day than the clock's
/// time is on the next day. The seconds go back to 0. The undo sets the time of day only.
pub(super) fn clock_set(_: &Cx, args: &[LuaValue], undo: &mut Vec<Undo>) -> Answer {
    let a = typed(args, &[Int, Int])?;
    let (hour, minute) = (int(&a[0]), int(&a[1]));
    if !(0..24).contains(&hour) {
        return Err(format!("hour {hour} is not 0 to 23"));
    }
    if !(0..60).contains(&minute) {
        return Err(format!("minute {minute} is not 0 to 59"));
    }
    let (h, m, _) = clock_now().ok_or("the title's clock is not available")?;
    request_clock_from_script((hour * 60 + minute) as u16).map_err(|r| r.text().to_owned())?;
    let back = vec![LuaValue::Int(h.into()), LuaValue::Int(m.into())];
    undo.push(Undo::call("clock", Call::new("clock_set", back)).of_session().key("clock"));
    Ok(Vec::new())
}

/// `clock_get()`: the hour and the minute.
pub(super) fn clock_get(_: &Cx, _: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    let (h, m, _) = clock_now().ok_or("the title's clock is not available")?;
    Ok(vec![LuaValue::Int(h.into()), LuaValue::Int(m.into())])
}

/// The longest blend, in seconds. `world.weather` has the same limit.
const BLEND_MAX: f32 = 3600.0;

/// `weather_set(name [, seconds])`: a weather name as the Cheats page offers it, or `live`. It
/// uses the code of the Cheats page. With `seconds` the title blends to the weather in that time.
pub(super) fn weather_set(_: &Cx, args: &[LuaValue], undo: &mut Vec<Undo>) -> Answer {
    let Some((LuaValue::Str(word), rest)) = args.split_first() else {
        return Err("it takes a name, as `live` or `rain`, and optional seconds".into());
    };
    let seconds = match rest {
        [] => None,
        _ => match typed(rest, &[Float])?[0] {
            Value::Float(s) if (0.0..=BLEND_MAX).contains(&s) => Some(s),
            _ => return Err(format!("the seconds are not a number from 0 to {BLEND_MAX}")),
        },
    };
    let setting = weather::start_setting(Some(word))
        .map_err(|e| e.replacen("NATIV64_WEATHER=", "weather ", 1))?;
    let pick = match setting {
        None => Weather::Live,
        Some(choice) => Weather::Forced(choice),
    };
    let (base, bindings) = weather_handlers()?;
    let before = weather::forced(base);
    let done = match (pick, seconds) {
        (Weather::Live, Some(_)) => return Err("`live` takes no seconds: the title has its own blend".into()),
        (Weather::Forced(choice), Some(seconds)) if seconds > 0.0 => {
            // SAFETY: the script tick. `weather_handlers` checked both weather handlers.
            let done = unsafe { weather::blend(base, bindings, choice, seconds) };
            set_rain(base, pick, &done);
            done
        }
        _ => set_weather(base, bindings, pick),
    };
    if !matches!(done, weather::Done::Unknown { .. } | weather::Done::NoTypes) {
        let index = before.map_or(-1, |i| i as i64);
        undo.push(
            Undo::call(
                "weather",
                Call::new("weather_index", vec![LuaValue::Int(index)]),
            )
            .key("weather"),
        );
    }
    match done {
        weather::Done::Set { .. } | weather::Done::Started { .. } | weather::Done::Live => Ok(vec![LuaValue::Str(done.text())]),
        _ => Err(done.text()),
    }
}

/// `weather_index(index)`: the undo of `weather_set`. It forces the weather type with this
/// index of the title's list, or gives the weather back to the schedule for -1.
pub(super) fn weather_index(_: &Cx, args: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    let index = int(&typed(args, &[Int])?[0]);
    let (base, bindings) = weather_handlers()?;
    let Ok(i) = usize::try_from(index) else {
        set_weather(base, bindings, Weather::Live);
        return Ok(Vec::new());
    };
    let known = weather::known(base).ok_or("the title's weather list is not readable")?;
    // A type that is one of our choices also gets its rain hold back.
    match (0..weather::CHOICES.len()).find(|&c| known.resolve(c).is_some_and(|r| r.2 == i)) {
        Some(c) => {
            set_weather(base, bindings, Weather::Forced(c));
        }
        None => {
            let hash = *known.types.get(i).ok_or("the weather type is gone")?;
            // SAFETY: the script tick. `weather_handlers` checked both weather handlers.
            unsafe { weather::force(bindings, hash) };
            set_rain(base, Weather::Live, &weather::Done::Live);
        }
    }
    Ok(Vec::new())
}

/// `entity_freeze(entity, frozen)`.
pub(super) fn entity_freeze(cx: &Cx, args: &[LuaValue], undo: &mut Vec<Undo>) -> Answer {
    let a = typed(args, &[Entity, Bool])?;
    let (e, on) = (entity(&a[0]), boolean(&a[1]));
    cx.native(Native::Freeze, a)?;
    if on {
        let back = vec![LuaValue::Entity(e), LuaValue::Bool(false)];
        undo.push(
            Undo::call("frozen entity", Call::new("entity_freeze", back))
                .needs(Need::Entity(e))
                .key(format!("frozen {e:x?}")),
        );
    }
    Ok(Vec::new())
}

/// `entity_visible(entity, visible)`.
pub(super) fn entity_visible(cx: &Cx, args: &[LuaValue], undo: &mut Vec<Undo>) -> Answer {
    let a = typed(args, &[Entity, Bool])?;
    let (e, on) = (entity(&a[0]), boolean(&a[1]));
    cx.native(Native::Visible, a)?;
    if !on {
        let back = vec![LuaValue::Entity(e), LuaValue::Bool(true)];
        undo.push(
            Undo::call("hidden entity", Call::new("entity_visible", back))
                .needs(Need::Entity(e))
                .key(format!("hidden {e:x?}")),
        );
    }
    Ok(Vec::new())
}

/// The image base and the bindings, if both weather handlers are proven.
fn weather_handlers() -> Result<(usize, &'static Bindings), String> {
    match (WEATHER.get(), BINDINGS.get()) {
        (Some(&base), Some(b)) => Ok((base, b)),
        _ => Err("weather is not available: the title's weather natives are not proven".into()),
    }
}

/// Sets `pick` as the Cheats page does: the title's handler, then the rain hold.
fn set_weather(base: usize, bindings: &Bindings, pick: Weather) -> weather::Done {
    // SAFETY: the script tick. `weather_handlers` checked both weather handlers.
    let done = unsafe { weather::apply(base, bindings, pick) };
    set_rain(base, pick, &done);
    done
}

fn set_rain(base: usize, pick: Weather, done: &weather::Done) {
    RAIN.lock()
        .unwrap_or_else(|e| e.into_inner())
        .picked(base, pick, done);
}
