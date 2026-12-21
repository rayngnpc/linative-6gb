//! The traffic density factors and the frame site that holds them.
//!
//! The title resets both density factors to 1.0 at the start of each frame. A factor that a
//! script sets therefore holds for one frame only, and the script sets it again in each tick.
//! In some frames no script thread calls the hooked native, so no tick runs. The frame site
//! ([`frame_site`]) writes the last factors again in each title frame to cover these frames.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

use nativ64_script::{Undo, Value as LuaValue};

use super::{Answer, Cx, typed};
use crate::hle::cheats::script::Bindings;
use crate::hle::natives::Kind::Float;
use crate::hle::natives::Value;
use crate::tables::cheats::script::Native;

/// The largest ped factor that a script can set. Larger values are not tested.
const PED_MAX: f32 = 2.0;
/// The largest vehicle factor that a script can set. The title uses at most 1.0.
const VEHICLE_MAX: f32 = 1.0;

/// `traffic_density(ped_factor, vehicle_factor)` for this frame. The factors have no undo entry:
/// when the calls stop, the title resets them to 1.0 at the next frame.
///
/// SET_PED_DENSITY_MULTIPLIER_THIS_FRAME (0x4bd8960) stores the ped factor at 0x6dd5880. The
/// title multiplies it into the ped count (0x4ed4f00).
/// SET_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME (0x4a92990) stores the vehicle factor at 0xa4a7d14
/// and 0xa4a7d20. Each cell keeps the smaller of the old and the new value, unless it holds 1.0.
/// The cells are factors of two vehicle density products (0x513f300, 0x4f566a0). The products
/// use at most the limits at 0xa4a7d1c and 0xa4a7d24, which start at 1.0. A product of 0
/// stops the spawn of random vehicles and of the vehicle generators for that frame. Vehicles
/// on the road stay until the title removes them by its own rules (not confirmed).
///
/// SET_SCENARIO_PED_DENSITY_MULTIPLIER_THIS_FRAME is not offered: no code reads its cell.
pub(super) fn density(cx: &Cx, args: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    let a = typed(args, &[Float, Float])?;
    for (v, (what, max)) in a.iter().zip([("ped", PED_MAX), ("vehicle", VEHICLE_MAX)]) {
        let Value::Float(f) = v else { continue };
        if !f.is_finite() || !(0.0..=max).contains(f) {
            return Err(format!(
                "the {what} factor {f} is not in 0 to {max}"
            ));
        }
    }
    cx.native(Native::PedDensity, vec![a[0].clone()])?;
    cx.native(Native::VehicleDensity, vec![a[1].clone()])?;
    if let (Value::Float(ped), Value::Float(vehicle)) = (&a[0], &a[1]) {
        hold().set(*ped, *vehicle);
    }
    Ok(Vec::new())
}

/// The traffic factors that the frame site writes again in each title frame.
///
/// `traffic_density` sets them. The hold ends at the end of an engine tick without a
/// `traffic_density` call, and at the end of a script. No value stays after that.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Hold {
    /// The ped factor and the vehicle factor of the last call.
    factors: Option<(f32, f32)>,
    /// A call in the current tick.
    called: bool,
}

impl Hold {
    /// A `traffic_density` call with these factors.
    pub(crate) fn set(&mut self, ped: f32, vehicle: f32) {
        self.factors = Some((ped, vehicle));
        self.called = true;
    }

    /// The end of an engine tick. A tick without a call ends the hold.
    pub(crate) fn tick_end(&mut self) {
        if !self.called {
            self.factors = None;
        }
        self.called = false;
    }

    /// The end of a script, a stop or a change of the world: the hold ends.
    pub(crate) fn end(&mut self) {
        *self = Self::default();
    }

    /// The held factors, if any.
    pub(crate) fn factors(&self) -> Option<(f32, f32)> {
        self.factors
    }
}

static HOLD: Mutex<Hold> = Mutex::new(Hold {
    factors: None,
    called: false,
});

/// The hold of the process.
pub(in crate::hle::cheats::script) fn hold() -> MutexGuard<'static, Hold> {
    HOLD.lock().unwrap_or_else(|e| e.into_inner())
}

/// Calls of the frame site, for `script status`.
pub(in crate::hle::cheats::script) static SITE: AtomicU64 = AtomicU64::new(0);
/// Frame site calls that wrote the held factors, for `script status`.
pub(in crate::hle::cheats::script) static HELD: AtomicU64 = AtomicU64::new(0);

/// The frame site: it runs after the title's script update of each frame, on the OS thread of
/// the scripts (`tables::cheats::Table::script_update`). It writes the held traffic factors
/// with the same two handlers as `traffic_density`.
///
/// Both handlers only take the title's native lock and store floats. They read no state of a
/// running script, so the call needs no script thread.
pub(in crate::hle::cheats::script) fn frame_site(bindings: &Bindings) {
    SITE.fetch_add(1, Ordering::Relaxed);
    // The tick holds the lock only for a short time. A busy lock skips the write of this
    // frame, so the title's thread never waits.
    let Some((ped, vehicle)) = HOLD.try_lock().ok().and_then(|h| h.factors()) else {
        return;
    };
    if !bindings.has(Native::PedDensity) || !bindings.has(Native::VehicleDensity) {
        return;
    }
    bindings.call(Native::PedDensity, &[u64::from(ped.to_bits())]);
    bindings.call(Native::VehicleDensity, &[u64::from(vehicle.to_bits())]);
    HELD.fetch_add(1, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::Hold;

    #[test]
    fn the_hold_lasts_while_each_tick_sets_it_and_ends_with_the_script() {
        let mut h = Hold::default();
        assert_eq!(h.factors(), None);
        h.set(0.5, 0.0);
        h.tick_end();
        assert_eq!(
            h.factors(),
            Some((0.5, 0.0)),
            "a tick with a call keeps the hold"
        );
        h.set(0.25, 0.0);
        h.tick_end();
        assert_eq!(h.factors(), Some((0.25, 0.0)), "the last call wins");
        h.tick_end();
        assert_eq!(h.factors(), None, "a tick without a call ends the hold");
        h.set(0.0, 0.0);
        h.end();
        assert_eq!(h.factors(), None, "the end of a script ends the hold");
        h.tick_end();
        assert_eq!(h.factors(), None);
    }
}
