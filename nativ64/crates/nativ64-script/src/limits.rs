use std::time::Duration;

/// Named limits for one engine. Each field says why it has its size.
#[derive(Debug, Clone)]
pub struct Limits {
    /// Processor time for one `tick`, one `eval` or one `load_script`, all threads together.
    /// Wall time would also count the time in which the system runs other threads.
    /// The title renders one frame at a time, and a script must not stall the frame.
    /// Scripts that run at the same time share it in equal parts.
    /// The default is 4 ms, a quarter of a frame at 60 frames per second.
    pub tick_budget: Duration,
    /// Unused budget that a later tick may use, in ticks. One slow tick, for example a step of the
    /// garbage collector, then does not end a script that is cheap on average. The default is
    /// 3: with its own budget, one tick takes at most one frame at 60 frames per second.
    pub saved_ticks: u32,
    /// Number of Lua instructions between two clock reads of the hook.
    /// A clock read costs about 25 ns, so one read per 1000 instructions is cheap.
    /// The overshoot of the budget is at most this many instructions.
    pub hook_interval: u32,
    /// Bytes that one Lua state may allocate.
    /// A script must not take the memory of the title. The default is 64 MiB.
    pub memory_bytes: usize,
    /// Entries that the undo list holds.
    /// A script that calls `defer` in each frame must not take the memory of the title.
    /// The default is 1000. One own function per kind of change adds one entry only.
    pub undo_entries: usize,
    /// Scripts that run at the same time. Each one has a Lua state with its own `memory_bytes`.
    /// The default is 8: at most 512 MiB for all scripts together.
    pub scripts: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            tick_budget: Duration::from_millis(4),
            saved_ticks: 3,
            hook_interval: 1000,
            memory_bytes: 64 * 1024 * 1024,
            undo_entries: 1000,
            scripts: 8,
        }
    }
}
