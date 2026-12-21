//! The game time of the script engine.
//!
//! The game time is the sum of the steps of the title's game timer (GET_GAME_TIMER) between two
//! ticks. A frame without a tick therefore loses no time. In a pause the timer stops, so the
//! game time and `Wait` stop too.

/// The largest game-time step between two ticks, in milliseconds. A stalled frame or a jump of
/// the title's timer must not make a jump in a path that a script moves by game time.
///
/// The title limits the step of one frame to 1/15 s (0x6159ec0 in 0x2226040). A larger step
/// comes only from frames without a tick, or from a timer jump. The limit allows three frames
/// of the longest step. The gaps seen in runs are 2 to 4 short frames.
pub(super) const STEP_LIMIT_MS: u32 = 250;

/// The sum of the steps of the title's game timer.
#[derive(Default)]
pub(super) struct Clock {
    ms: u64,
    /// The title's timer at the last tick.
    timer: Option<u32>,
}

impl Clock {
    /// One tick at the title's timer value `timer`. The timer is a u32 of milliseconds that
    /// wraps. A step of more than half the range is a timer that went back, and it adds no time.
    /// The title sets its timers again at a load.
    pub(super) fn advance(&mut self, timer: u32) {
        if let Some(last) = self.timer {
            let step = timer.wrapping_sub(last);
            if step <= u32::MAX / 2 {
                self.ms += u64::from(step.min(STEP_LIMIT_MS));
            }
        }
        self.timer = Some(timer);
    }

    pub(super) fn ms(&self) -> u64 {
        self.ms
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_clock_sums_the_timer_steps_with_wrap_limit_and_no_step_back() {
        let mut c = Clock::default();
        c.advance(1000);
        assert_eq!(c.ms(), 0, "the first value only sets the base");
        c.advance(1017);
        c.advance(1067);
        assert_eq!(c.ms(), 67, "three frames, of which one had no tick");
        c.advance(1067);
        assert_eq!(c.ms(), 67, "a pause: the timer stands still");
        c.advance(1067 + 2000);
        assert_eq!(
            c.ms(),
            67 + u64::from(STEP_LIMIT_MS),
            "a stalled frame or a timer jump"
        );
        c.advance(500);
        assert_eq!(c.ms(), 317, "a timer that goes back gives no step");
        c.advance(u32::MAX - 9);
        c.advance(u32::MAX - 9);
        let before = c.ms();
        c.advance(u32::MAX - 9);
        c.advance(10);
        assert_eq!(c.ms(), before + 20, "the u32 wrap");
    }
}
