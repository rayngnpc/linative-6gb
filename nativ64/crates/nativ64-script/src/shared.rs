//! The state that the Lua callbacks share with the engine.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use mlua::Function;

use crate::{Host, Limits, Undo};

/// The raw pointer to the host. It is set only while an engine method runs.
struct HostPtr(*mut (dyn Host + 'static));
// SAFETY: the pointer is used only inside the engine method that set it. That method holds
// the `&mut dyn Host` for the whole time.
unsafe impl Send for HostPtr {}

/// The processor time that the calling thread used so far.
fn thread_cpu_time() -> Duration {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `t` is a valid timespec for the whole call.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) };
    Duration::new(t.tv_sec as u64, t.tv_nsec as u32)
}

/// The end of a time budget in processor time of the thread that started it. Time in which the
/// system runs other threads does not count.
pub(crate) struct Deadline {
    cpu: Duration,
    /// The budget that each run gets, without the saved part.
    budget: Duration,
    /// The processor time cannot pass `cpu` before this moment. Until then one cheap clock
    /// read is enough.
    earliest: Instant,
}

impl Deadline {
    fn after(budget: Duration, saved: Duration) -> Deadline {
        Deadline {
            cpu: thread_cpu_time() + budget + saved,
            budget,
            earliest: Instant::now() + budget + saved,
        }
    }

    /// Whether the budget ended. Call it on the thread that started the budget.
    pub(crate) fn passed(&self) -> bool {
        Instant::now() > self.earliest && thread_cpu_time() > self.cpu
    }
}

/// State that the Lua callbacks share with the engine.
pub(crate) struct Shared {
    host: Mutex<Option<HostPtr>>,
    /// Threads that `CreateThread` made and that did not run yet.
    pub(crate) pending: Mutex<Vec<Function>>,
    /// Game time of the current tick.
    pub(crate) now_ms: AtomicU64,
    /// End of the time budget. `None` outside of a tick.
    pub(crate) deadline: Mutex<Option<Deadline>>,
    /// Unused budget of earlier runs, at most `limits.saved_ticks` budgets.
    saved: Mutex<Duration>,
    /// Set when the time budget ended. It stays set until the next engine call.
    pub(crate) tripped: AtomicBool,
    /// The undo list, oldest entry first.
    pub(crate) undo: Mutex<Vec<Undo>>,
    /// The time budget of one run: the share of this engine in `limits.tick_budget`.
    tick_budget: Mutex<Duration>,
    pub(crate) limits: Limits,
}

impl Shared {
    pub(crate) fn new(limits: Limits) -> Shared {
        Shared {
            host: Mutex::new(None),
            pending: Mutex::new(Vec::new()),
            now_ms: AtomicU64::new(0),
            deadline: Mutex::new(None),
            saved: Mutex::new(Duration::ZERO),
            tripped: AtomicBool::new(false),
            undo: Mutex::new(Vec::new()),
            tick_budget: Mutex::new(limits.tick_budget),
            limits,
        }
    }

    pub(crate) fn tick_budget(&self) -> Duration {
        *self.tick_budget.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether the time budget ended. It stays ended until the next engine call.
    pub(crate) fn time_ended(&self) -> bool {
        let passed = || {
            let deadline = self.deadline.lock().unwrap_or_else(|e| e.into_inner());
            deadline.as_ref().is_some_and(Deadline::passed)
        };
        if !self.tripped.load(Ordering::SeqCst) && passed() {
            self.tripped.store(true, Ordering::SeqCst);
        }
        self.tripped.load(Ordering::SeqCst)
    }

    /// The error text of the time limit.
    pub(crate) fn time_text(&self) -> String {
        let ms = (self.tick_budget().as_secs_f64() * 10_000.0).round() / 10.0;
        format!("time limit: more than {ms} ms in one tick")
    }

    pub(crate) fn set_tick_budget(&self, budget: Duration) {
        *self.tick_budget.lock().unwrap_or_else(|e| e.into_inner()) = budget;
    }

    /// Calls `f` with the host of the running engine method. It returns `None` outside of one.
    pub(crate) fn with_host<R>(&self, f: impl FnOnce(&mut dyn Host) -> R) -> Option<R> {
        let ptr = self
            .host
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|p| p.0)?;
        // SAFETY: see HostPtr. The lock is free during the host call, so a nested
        // call from the host into Lua cannot dead-lock.
        Some(f(unsafe { &mut *ptr }))
    }

    /// Clears the host pointer and the deadline. The unused budget stays for later runs.
    pub(crate) fn clear_run(&self) {
        let ended = self
            .deadline
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(d) = ended {
            *self.saved.lock().unwrap_or_else(|e| e.into_inner()) = d
                .cpu
                .saturating_sub(thread_cpu_time())
                .min(d.budget * self.limits.saved_ticks);
        }
        *self.host.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Starts a new time budget from now: `budget` and the saved part.
    pub(crate) fn start_budget(&self, budget: Duration) {
        self.tripped.store(false, Ordering::SeqCst);
        let saved = std::mem::take(&mut *self.saved.lock().unwrap_or_else(|e| e.into_inner()));
        *self.deadline.lock().unwrap_or_else(|e| e.into_inner()) =
            Some(Deadline::after(budget, saved));
    }

    /// Add `u` to the undo list. An entry with the key of an entry in the list is not added.
    /// The list holds at most `limits.undo_entries` entries.
    pub(crate) fn push_undo(&self, u: Undo) -> Result<(), String> {
        let mut list = self.undo.lock().unwrap_or_else(|e| e.into_inner());
        if u.key.is_some() && list.iter().any(|old| old.key == u.key) {
            return Ok(());
        }
        if list.len() >= self.limits.undo_entries {
            return Err(self.undo_full());
        }
        list.push(u);
        Ok(())
    }

    /// Drop the threads that did not run yet.
    pub(crate) fn clear_pending(&self) {
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    /// Empty the undo list and return its entries, oldest first.
    pub(crate) fn take_undo(&self) -> Vec<Undo> {
        std::mem::take(&mut *self.undo.lock().unwrap_or_else(|e| e.into_inner()))
    }

    pub(crate) fn undo_full(&self) -> String {
        format!(
            "the undo list is full: {} entries",
            self.limits.undo_entries
        )
    }

    pub(crate) fn undo_len(&self) -> usize {
        self.undo.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

/// Sets the host pointer and the deadline for one engine method. It clears both when the
/// method ends, also by a panic.
pub(crate) struct RunGuard(Arc<Shared>);

impl RunGuard {
    pub(crate) fn new(shared: &Arc<Shared>, host: &mut dyn Host, budget: Duration) -> Self {
        // SAFETY: the guard clears the pointer before `host` goes out of scope.
        let ptr: *mut (dyn Host + 'static) = unsafe { std::mem::transmute(host as *mut dyn Host) };
        *shared.host.lock().unwrap_or_else(|e| e.into_inner()) = Some(HostPtr(ptr));
        shared.start_budget(budget);
        RunGuard(shared.clone())
    }
}

impl Drop for RunGuard {
    fn drop(&mut self) {
        self.0.clear_run();
    }
}
