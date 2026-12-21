//! Work that must happen when the process ends on purpose: the title's `exit`, its
//! `TerminateProcess` of itself, the end after a closed window, and the runner's return from the
//! title's main. Crates above this one register a function ([`register`]); [`run`] calls each, in
//! registration order, on the thread that ends the process. A kill or a crash runs nothing.

use std::sync::Mutex;

static HOOKS: Mutex<Vec<fn()>> = Mutex::new(Vec::new());

/// Adds `f` to the functions [`run`] calls. A function registered twice runs twice.
pub fn register(f: fn()) {
    HOOKS.lock().unwrap_or_else(|e| e.into_inner()).push(f);
}

/// Calls the registered functions. The list is copied first, so a function may register another
/// (it runs at the next call). Each function must be safe to call more than once.
pub fn run() {
    let hooks = HOOKS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for f in hooks {
        f();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};

    static CALLS: AtomicU32 = AtomicU32::new(0);

    fn count() {
        CALLS.fetch_add(1, Ordering::SeqCst);
    }

    #[test]
    fn registered_functions_run_at_each_call() {
        super::register(count);
        super::run();
        super::run();
        assert!(CALLS.load(Ordering::SeqCst) >= 2);
    }
}
