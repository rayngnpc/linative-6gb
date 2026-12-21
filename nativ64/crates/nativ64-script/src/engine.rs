//! [`Engine`]: one Lua state with its script threads, the game-time scheduler and the undo list.

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use mlua::{Function, Lua, MultiValue, Thread};

use crate::shared::{RunGuard, Shared};
use crate::{
    Binding, HOST_WAIT, Host, Limits, NameError, Need, Refusal, UndoReport, names, sandbox, undo,
};

/// The bindings of a host ([`Host::bindings`]): none for a host without binding tables.
fn bindings_of(host: &dyn Host) -> &'static [Binding] {
    host.bindings()
}

/// What one call to [`Engine::tick`] did.
#[derive(Debug, Clone, Default)]
pub struct TickReport {
    /// Number of threads that are still alive after the tick.
    pub threads: usize,
    /// Number of threads that ran in this tick.
    pub resumed: usize,
    /// One text per thread that ended with an error.
    pub errors: Vec<String>,
    /// Set when a limit stopped the whole script. The text names the limit.
    pub limit: Option<String>,
    /// Wall time of the tick.
    pub elapsed: Duration,
}

/// A script thread between two ticks.
struct Waiting {
    thread: Thread,
    wake_ms: u64,
    /// The thread waits for the host context.
    host: bool,
}

/// One Lua state with its script threads.
pub struct Engine {
    // The threads drop before the Lua state.
    threads: Vec<Waiting>,
    lua: Lua,
    tostring: Function,
    shared: Arc<Shared>,
    natives: Vec<(String, u64)>,
    /// The names of the loaded name file. They are in `natives` too.
    name_file: Vec<(String, u64)>,
    owns: Vec<String>,
    /// The bindings that the host offers. `None` until the first call with a host.
    bindings: Option<Vec<&'static Binding>>,
    /// The next script start writes the log line of the absent bindings. A console line does not
    /// write it: the answer of a line holds only its own output.
    say_absent: bool,
    /// The start values of the next script: its global table `args` ([`Engine::set_args`]).
    args: Vec<(String, String)>,
}

/// The Lua value of a start value: an integer or a number when the text is one, else the text.
fn arg_value(lua: &Lua, text: &str) -> mlua::Result<mlua::Value> {
    Ok(if let Ok(i) = text.parse::<i64>() {
        mlua::Value::Integer(i)
    } else if let Some(n) = text.parse::<f64>().ok().filter(|n| n.is_finite()) {
        mlua::Value::Number(n)
    } else {
        mlua::Value::String(lua.create_string(text)?)
    })
}

impl Engine {
    /// The start values of the scripts that load from now on: the global table `args`, one
    /// field per pair. A value that reads as a number is a number. Every script gets `args`,
    /// an empty table without start values.
    pub fn set_args(&mut self, args: &[(String, String)]) {
        self.args = args.to_vec();
    }

    fn put_args(&self) -> mlua::Result<()> {
        let table = self.lua.create_table()?;
        for (key, value) in &self.args {
            table.set(key.as_str(), arg_value(&self.lua, value)?)?;
        }
        self.lua.globals().set("args", table)
    }

    pub fn new(limits: Limits) -> Engine {
        let shared = Arc::new(Shared::new(limits));
        let (lua, tostring) =
            sandbox::build(&shared, &[], &[], &[]).expect("the Lua state must build");
        Engine {
            threads: Vec::new(),
            lua,
            tostring,
            shared,
            natives: Vec::new(),
            name_file: Vec::new(),
            owns: Vec::new(),
            bindings: None,
            say_absent: true,
            args: Vec::new(),
        }
    }

    /// Make a global Lua function `name` that calls the native with this id.
    pub fn define_native(&mut self, name: &str, id: u64) {
        self.natives.retain(|(n, _)| n != name);
        self.natives.push((name.to_string(), id));
        let _ = sandbox::define_native(&self.lua, name, id);
    }

    /// Load a name file ([`names`](crate::parse_names)): each name becomes a global Lua function
    /// that calls the native with the id of its line. The host proves each id first
    /// ([`Host::native_known`]).
    ///
    /// A name must not be a global already, except a name of an earlier name file: that file is
    /// replaced. On a fault nothing changes. Return the number of names, or the faults, one per
    /// line.
    pub fn load_names(&mut self, host: &dyn Host, text: &str) -> Result<usize, String> {
        let entries = names::parse(text).map_err(|e| names::join(&e))?;
        let globals = self.lua.globals();
        let mut errors = Vec::new();
        for entry in &entries {
            let earlier = self.name_file.iter().any(|(n, _)| *n == entry.name);
            let taken = !earlier
                && !matches!(
                    globals.get::<mlua::Value>(entry.name.as_str()),
                    Ok(mlua::Value::Nil)
                );
            let fault = if taken {
                Some(format!(
                    "the name {} is a Lua or library name already",
                    entry.name
                ))
            } else {
                host.native_known(entry.id)
                    .err()
                    .map(|r| format!("{}: {}", entry.name, r.reason))
            };
            if let Some(text) = fault {
                errors.push(NameError {
                    line: entry.line,
                    text,
                });
            }
        }
        if !errors.is_empty() {
            return Err(names::join(&errors));
        }
        for (name, _) in std::mem::take(&mut self.name_file) {
            self.natives.retain(|(n, _)| *n != name);
            let _ = globals.set(name, mlua::Value::Nil);
        }
        for entry in &entries {
            self.define_native(&entry.name, entry.id);
            self.name_file.push((entry.name.clone(), entry.id));
        }
        Ok(entries.len())
    }

    /// Decide once, at the first call with a host, which bindings exist: the bindings whose
    /// native the host offers ([`Host::native_known`]). The other bindings are absent. When the
    /// bindings cannot be defined, the log names the error and the engine offers no binding.
    fn offer_bindings(&mut self, host: &mut dyn Host) {
        if self.bindings.is_some() {
            return;
        }
        let offered: Vec<_> = bindings_of(host)
            .iter()
            .filter(|b| host.native_known(b.id).is_ok())
            .collect();
        let offered = match sandbox::define_bindings(&self.lua, &offered) {
            Ok(()) => offered,
            Err(e) => {
                host.log(&format!("the bindings are not defined: {e}"));
                Vec::new()
            }
        };
        self.bindings = Some(offered);
    }

    /// Write one log line with the count and the names of the absent bindings, once, unless
    /// [`Engine::quiet_absent`] ran.
    fn log_absent(&mut self, host: &mut dyn Host) {
        if !std::mem::take(&mut self.say_absent) {
            return;
        }
        let absent: Vec<_> = bindings_of(host)
            .iter()
            .filter(|b| host.native_known(b.id).is_err())
            .map(|b| format!("{}.{}", b.table, b.name))
            .collect();
        if !absent.is_empty() {
            host.log(&format!(
                "absent bindings, this build does not offer their natives: {}: {}",
                absent.len(),
                absent.join(", ")
            ));
        }
    }

    /// Write no log line for the absent bindings: another engine of the same host writes it.
    pub(crate) fn quiet_absent(&mut self) {
        self.say_absent = false;
    }

    /// Make a global Lua function `name` that calls the own function `name` of the host
    /// ([`Host::call_own`]). The undo entries of each call go into the undo list at once.
    pub fn define_own(&mut self, name: &str) {
        if !self.owns.iter().any(|n| n == name) {
            self.owns.push(name.to_string());
        }
        let _ = sandbox::define_own(&self.lua, name);
    }

    /// The time budget of each run from now on.
    pub(crate) fn set_tick_budget(&mut self, budget: std::time::Duration) {
        self.shared.set_tick_budget(budget);
    }

    /// Number of entries in the undo list.
    pub fn undo_len(&self) -> usize {
        self.shared.undo_len()
    }

    /// The owner context of an undo entry, if it is not the host context now: the owner and
    /// the context now.
    pub fn owner_lost(&self, host: &dyn Host) -> Option<(i64, Option<i64>)> {
        let now = host.owner();
        let list = self.shared.undo.lock().unwrap_or_else(|e| e.into_inner());
        list.iter()
            .find_map(|u| u.owner.filter(|&o| Some(o) != now).map(|o| (o, now)))
    }

    /// Run the undo list in reverse order and empty it. Each entry is protected: a failure is
    /// logged and the next entry runs. The Lua state stays, so `defer` functions can run.
    pub fn run_undo(&mut self, host: &mut dyn Host) -> UndoReport {
        match catch_unwind(AssertUnwindSafe(|| self.run_undo_inner(host))) {
            Ok(r) => r,
            Err(p) => {
                let msg = panic_text(p);
                self.reset_state();
                host.log(&msg);
                UndoReport {
                    failed: 1,
                    ..Default::default()
                }
            }
        }
    }

    /// Number of live script threads.
    pub fn thread_count(&self) -> usize {
        self.threads.len()
    }

    /// Bytes that the Lua state uses now.
    pub fn memory_used(&self) -> usize {
        self.lua.used_memory()
    }

    /// Stop all script threads. The Lua state with its globals stays for `eval`.
    pub fn stop(&mut self) {
        self.threads.clear();
        self.shared.clear_pending();
    }

    /// Drop the undo entries of the player and the world that are gone ([`Undo::of_session`]).
    pub(crate) fn drop_session_undo(&mut self) {
        self.shared
            .undo
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|u| !u.session);
    }

    /// Run one Lua line. Return its results as text, or the error as text.
    pub fn eval(&mut self, host: &mut dyn Host, line: &str) -> Result<String, String> {
        self.guarded(|me| me.eval_inner(host, line))
    }

    /// Whether the source compiles. It runs nothing and leaves the running script alone.
    pub(crate) fn check(&self, file_name: &str, source: &str) -> Result<(), String> {
        sandbox::compiles(file_name, source, self.shared.limits.memory_bytes)
            .map_err(|e| sandbox::error_text(&e, &self.shared))
    }

    /// Load a script from text and run its main chunk until the first `Wait`.
    /// A running script stops first. The file name appears in every error message.
    pub fn load_script(
        &mut self,
        host: &mut dyn Host,
        file_name: &str,
        source: &str,
    ) -> Result<(), String> {
        self.guarded(|me| me.load_inner(host, file_name, source))
    }

    /// Run every thread that is due at the game time of this frame. Call it once per frame.
    /// Outside the host context, a thread that waits for the host context stays.
    pub fn tick(&mut self, host: &mut dyn Host) -> TickReport {
        self.run_ticked(host, false)
    }

    /// Run only the threads that wait for the host context. Call it in the host context of a
    /// frame whose [`Engine::tick`] ran outside of it.
    pub fn resume_host(&mut self, host: &mut dyn Host) -> TickReport {
        self.run_ticked(host, true)
    }

    fn run_ticked(&mut self, host: &mut dyn Host, host_only: bool) -> TickReport {
        let start = Instant::now();
        let mut report = match catch_unwind(AssertUnwindSafe(|| self.tick_inner(host, host_only))) {
            Ok(r) => r,
            Err(p) => {
                let msg = panic_text(p);
                self.reset_state();
                host.log(&msg);
                TickReport {
                    errors: vec![msg],
                    ..Default::default()
                }
            }
        };
        report.elapsed = start.elapsed();
        report
    }

    fn guarded<R>(&mut self, f: impl FnOnce(&mut Self) -> Result<R, String>) -> Result<R, String> {
        match catch_unwind(AssertUnwindSafe(|| f(self))) {
            Ok(r) => r,
            Err(p) => {
                self.reset_state();
                Err(panic_text(p))
            }
        }
    }

    /// Drop the Lua state and build a new one. It runs after a Rust panic. The `defer`
    /// functions of the old state go with it. The entries of the host stay.
    fn reset_state(&mut self) {
        self.threads.clear();
        self.shared.clear_pending();
        self.shared
            .undo
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|u| !u.is_lua());
        self.shared.clear_run();
        let bindings = self.bindings.as_deref().unwrap_or(&[]);
        if let Ok((lua, tostring)) =
            sandbox::build(&self.shared, &self.natives, &self.owns, bindings)
        {
            self.lua = lua;
            self.tostring = tostring;
        }
    }

    fn eval_inner(&mut self, host: &mut dyn Host, line: &str) -> Result<String, String> {
        self.offer_bindings(host);
        let _guard = RunGuard::new(&self.shared, host, self.shared.tick_budget());
        sandbox::refuse_close(&sandbox::CONSOLE_NAME[1..], line)
            .map_err(|e| sandbox::error_text(&e, &self.shared))?;
        let as_expr = format!("return {line}");
        let func = match self
            .lua
            .load(as_expr.as_str())
            .set_name(sandbox::CONSOLE_NAME)
            .into_function()
        {
            Ok(f) => f,
            Err(_) => self
                .lua
                .load(line)
                .set_name(sandbox::CONSOLE_NAME)
                .into_function()
                .map_err(|e| sandbox::error_text(&e, &self.shared))?,
        };
        let values: MultiValue = func
            .call(())
            .map_err(|e| sandbox::error_text(&e, &self.shared))?;
        let mut parts = Vec::new();
        for v in values.iter() {
            parts.push(match v {
                mlua::Value::String(s) => s.to_string_lossy().to_string(),
                other => self
                    .tostring
                    .call::<mlua::LuaString>(other.clone())
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|e| sandbox::error_text(&e, &self.shared)),
            });
        }
        Ok(parts.join("\t"))
    }

    fn load_inner(
        &mut self,
        host: &mut dyn Host,
        file_name: &str,
        source: &str,
    ) -> Result<(), String> {
        self.stop();
        // The old script is undone before the new one starts. Its `defer` functions need the
        // old Lua state.
        self.run_undo_inner(host);
        self.offer_bindings(host);
        self.log_absent(host);
        // A new state gives clean globals and frees the memory of the old script.
        let bindings = self.bindings.as_deref().unwrap_or(&[]);
        let (lua, tostring) = sandbox::build(&self.shared, &self.natives, &self.owns, bindings)
            .map_err(|e| e.to_string())?;
        self.threads.clear();
        self.lua = lua;
        self.tostring = tostring;
        self.put_args().map_err(|e| e.to_string())?;
        let _guard = RunGuard::new(&self.shared, host, self.shared.tick_budget());
        let chunk_name = format!("@{file_name}");
        sandbox::refuse_close(file_name, source).map_err(|e| sandbox::error_text(&e, &self.shared))?;
        let func = self
            .lua
            .load(source)
            .set_name(chunk_name)
            .into_function()
            .map_err(|e| sandbox::error_text(&e, &self.shared))?;
        let now = self.shared.with_host(|h| h.game_time_ms()).unwrap_or(0);
        self.shared.now_ms.store(now, Ordering::SeqCst);
        let thread = self.lua.create_thread(func).map_err(|e| e.to_string())?;
        let mut report = TickReport::default();
        self.run_thread(
            Waiting {
                thread,
                wake_ms: now,
                host: false,
            },
            now,
            &mut report,
        );
        self.run_pending(now, &mut report);
        if let Some(limit) = report.limit.take() {
            self.stop();
            return Err(limit);
        }
        if let Some(err) = report.errors.into_iter().next() {
            self.stop();
            return Err(err);
        }
        Ok(())
    }

    fn tick_inner(&mut self, host: &mut dyn Host, host_only: bool) -> TickReport {
        let mut report = TickReport::default();
        let on_host = host.on_host();
        let _guard = RunGuard::new(&self.shared, host, self.shared.tick_budget());
        let now = self.shared.with_host(|h| h.game_time_ms()).unwrap_or(0);
        self.shared.now_ms.store(now, Ordering::SeqCst);
        let threads = std::mem::take(&mut self.threads);
        for w in threads {
            if report.limit.is_some() {
                // The threads after the limit stay, so that the stop removes them all.
                self.threads.push(w);
                continue;
            }
            let runs = if w.host { on_host } else { !host_only };
            if runs && w.wake_ms <= now {
                self.run_thread(w, now, &mut report);
            } else {
                self.threads.push(w);
            }
        }
        if report.limit.is_none() {
            self.run_pending(now, &mut report);
        }
        if report.limit.is_some() {
            self.stop();
        }
        report.threads = self.threads.len();
        report
    }

    /// Start the threads that `CreateThread` made. They run until their first `Wait`.
    fn run_pending(&mut self, now: u64, report: &mut TickReport) {
        loop {
            if report.limit.is_some() {
                return;
            }
            let funcs: Vec<Function> = std::mem::take(
                &mut *self
                    .shared
                    .pending
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()),
            );
            if funcs.is_empty() {
                return;
            }
            for f in funcs {
                if report.limit.is_some() {
                    return;
                }
                match self.lua.create_thread(f) {
                    Ok(thread) => self.run_thread(
                        Waiting {
                            thread,
                            wake_ms: now,
                            host: false,
                        },
                        now,
                        report,
                    ),
                    Err(e) => self.finish_with_error(sandbox::error_text(&e, &self.shared), report),
                }
            }
        }
    }

    /// Resume one thread once. Keep it when it yielded by `Wait` or to wait for the host context.
    fn run_thread(&mut self, mut w: Waiting, now: u64, report: &mut TickReport) {
        // The count hook counts per thread: many short threads never reach it.
        if self.shared.time_ended() {
            let text = self.shared.time_text();
            report.limit = Some(text.clone());
            self.finish_with_error(text, report);
            self.threads.push(w);
            return;
        }
        report.resumed += 1;
        match w.thread.resume::<MultiValue>(()) {
            Ok(values) => {
                if w.thread.is_resumable() {
                    w.host = matches!(values.front(), Some(mlua::Value::String(s)) if s.as_bytes() == HOST_WAIT.as_bytes());
                    w.wake_ms = if w.host {
                        now
                    } else {
                        now.saturating_add(wait_ms(values.front()))
                    };
                    self.threads.push(w);
                }
            }
            Err(e) => {
                let text = sandbox::error_text(&e, &self.shared);
                // A time or memory limit stops the whole script, not only this thread.
                if self.shared.tripped.load(Ordering::SeqCst)
                    || matches!(e, mlua::Error::MemoryError(_))
                {
                    report.limit = Some(text.clone());
                }
                self.finish_with_error(text, report);
            }
        }
    }

    fn finish_with_error(&mut self, text: String, report: &mut TickReport) {
        self.shared.with_host(|h| h.log(&text));
        report.errors.push(text);
    }

    fn run_undo_inner(&mut self, host: &mut dyn Host) -> UndoReport {
        let mut entries = self.shared.take_undo();
        let mut report = UndoReport::default();
        if entries.is_empty() {
            return report;
        }
        let now = host.owner();
        // All `defer` functions share one budget of four ticks: many slow ones must not
        // freeze the frame. Once it is spent, the Lua entries fail and the host entries run.
        let budget = self.shared.tick_budget() * 4;
        let _guard = RunGuard::new(&self.shared, host, budget);
        let log = |line: String| self.shared.with_host(|h| h.log(&line));
        while let Some(u) = entries.pop() {
            let what = u.what;
            if u.need != Need::Nothing
                && !self.shared.with_host(|h| h.has(&u.need)).unwrap_or(false)
            {
                log(format!("undo {what}: dropped, {} is gone", u.need));
                report.dropped += 1;
                continue;
            }
            let moved = u.owner.filter(|&o| Some(o) != now);
            let result = match u.action {
                undo::Action::Host { call, fallback } => {
                    let call = match (moved, fallback) {
                        (None, _) => call,
                        (Some(o), Some(f)) => {
                            log(format!(
                                "undo {what}: host context {o} is gone (now {}), the fallback runs",
                                context(now)
                            ));
                            f
                        }
                        (Some(o), None) => {
                            log(format!(
                                "undo {what}: lost, it belongs to host context {o} and the context is now {}",
                                context(now)
                            ));
                            report.dropped += 1;
                            continue;
                        }
                    };
                    let mut ignored = Vec::new();
                    catch_unwind(AssertUnwindSafe(|| {
                        self.shared
                            .with_host(|h| h.call_own(&call.name, &call.args, &mut ignored))
                    }))
                    .map_err(panic_text)
                    .and_then(|r| {
                        r.unwrap_or_else(|| {
                            Err(Refusal {
                                reason: "no host".into(),
                            })
                        })
                        .map_err(|r| r.reason)
                    })
                    .map(|_| ())
                }
                undo::Action::Lua(f) => {
                    let done = f
                        .call::<()>(())
                        .map_err(|e| sandbox::error_text(&e, &self.shared));
                    // The changes of the function are undone next. A `defer` inside it is dropped.
                    entries.extend(self.shared.take_undo().into_iter().filter(|u| !u.is_lua()));
                    done
                }
            };
            match result {
                Ok(()) => report.ran += 1,
                Err(e) => {
                    log(format!("undo {what}: failed: {e}"));
                    report.failed += 1;
                }
            }
        }
        // The script ended: a thread that a `defer` function made does not start.
        self.shared.clear_pending();
        log(format!(
            "undo: {} ran, {} dropped, {} failed",
            report.ran, report.dropped, report.failed
        ));
        report
    }
}

/// The host context for a log line.
fn context(c: Option<i64>) -> String {
    c.map_or_else(|| "none".to_owned(), |c| c.to_string())
}

/// Read the yielded value of `Wait` as milliseconds. A wrong value counts as `Wait(0)`.
fn wait_ms(v: Option<&mlua::Value>) -> u64 {
    match v {
        Some(mlua::Value::Integer(i)) if *i > 0 => *i as u64,
        Some(mlua::Value::Number(n)) if n.is_finite() && *n > 0.0 => *n as u64,
        _ => 0,
    }
}

fn panic_text(p: Box<dyn Any + Send>) -> String {
    let msg = p
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown payload".to_string());
    format!("internal panic in the script engine: {msg}")
}
