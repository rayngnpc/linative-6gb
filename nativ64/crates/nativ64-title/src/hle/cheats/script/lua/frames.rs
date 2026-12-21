//! The frame counters of a script run, for `script status`. They show whether a script ran in
//! every title frame.

use std::sync::atomic::Ordering;

use super::super::own;

/// The title frames of one script run.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Frames {
    /// The title's frame counter at the first tick of the run.
    first: Option<u32>,
    /// The title's frame counter at the last tick of the run.
    last: u32,
    /// Frames with a tick.
    ticks: u64,
    /// Ticks that ran on a script thread other than the elected one.
    off_host: u64,
    /// The process counters at the start of the run.
    at_start: Counters,
}

/// Process counters that `script status` shows for one run.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Counters {
    /// [`super::super::BUSY`]: hooked calls that found a lock taken.
    busy: u64,
    /// [`own::SITE`]: calls of the frame site.
    site: u64,
    /// [`own::HELD`]: frame site calls that wrote the held traffic factors.
    held: u64,
}

impl Counters {
    pub(super) fn now() -> Self {
        Counters {
            busy: super::super::BUSY.load(Ordering::Relaxed),
            site: own::SITE.load(Ordering::Relaxed),
            held: own::HELD.load(Ordering::Relaxed),
        }
    }
}

impl Frames {
    pub(super) fn start(at_start: Counters) -> Self {
        Frames {
            at_start,
            ..Self::default()
        }
    }

    pub(super) fn tick(&mut self, frame: u32, on_host: bool) {
        self.first.get_or_insert(frame);
        self.last = frame;
        self.ticks += 1;
        self.off_host += u64::from(!on_host);
    }

    /// The title frames from the first to the last tick.
    fn frames(&self) -> u64 {
        self.first
            .map_or(0, |first| u64::from(self.last.wrapping_sub(first)) + 1)
    }

    /// The counters as `script status` shows them, with `now` as the current process counters.
    pub(super) fn text(&self, now: Counters) -> String {
        format!(
            "frames={} skipped={} off_host={} busy={} site={} held={}",
            self.frames(),
            self.frames().saturating_sub(self.ticks),
            self.off_host,
            now.busy.saturating_sub(self.at_start.busy),
            now.site.saturating_sub(self.at_start.site),
            now.held.saturating_sub(self.at_start.held)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_frames_count_ticks_skipped_frames_and_ticks_off_the_host() {
        let at = |busy, site, held| Counters { busy, site, held };
        let mut f = Frames::start(at(5, 10, 2));
        assert_eq!(
            f.text(at(5, 10, 2)),
            "frames=0 skipped=0 off_host=0 busy=0 site=0 held=0"
        );
        f.tick(100, true);
        f.tick(101, false);
        f.tick(104, true);
        assert_eq!(
            f.text(at(8, 15, 6)),
            "frames=5 skipped=2 off_host=1 busy=3 site=5 held=4"
        );
        let mut w = Frames::start(Counters::default());
        w.tick(u32::MAX, true);
        w.tick(0, true);
        assert_eq!(
            w.text(Counters::default()),
            "frames=2 skipped=0 off_host=0 busy=0 site=0 held=0"
        );
    }
}
