//! Life cycle of one script file on top of the [`Engine`]: start, reload, stop, status, log.
//!
//! A [`Control`] has one script. A start while it runs replaces it. [`crate::Scripts`] runs
//! several of them. Every end of a script goes through [`Control::finish`]: stop, reload, replace, error, limit, finish, player
//! change and host change. The host learns of each end by [`Host::script_ended`].
//!
//! After each end, the undo list of the engine runs at the next [`Control::settle`] in the host
//! context. A reload or a start runs it before the new script starts. A change of the host context while the undo list holds
//! entries of the old context ends the script with [`EndReason::HostChange`]. An exit of the
//! title process ends nothing here: no code of ours runs after it.
//!
//! An error in one thread stops the whole script at the end of that tick. The error text
//! stays for [`Control::status`]. Lines of `print` and the errors go into a bounded log.

use std::collections::VecDeque;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use crate::{Engine, Host, Limits, Need, Refusal, TickReport, Undo, Value};

/// Lines that the log keeps. A script that prints in each frame must not fill the memory.
pub const LOG_LINES: usize = 500;
/// Bytes of one log line. A longer line is cut.
pub const LOG_LINE_BYTES: usize = 2048;

/// Why a script ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndReason {
    /// The user stopped it.
    Stop,
    /// The user loaded the changed file.
    Reload,
    /// The user started another script.
    Replace,
    /// A thread ended with an error, or the main chunk failed.
    Error,
    /// The time or memory limit stopped it.
    Limit,
    /// Every thread returned.
    Finished,
    /// The player or the world changed.
    PlayerChange,
    /// The host context that owns objects of the script changed (the title: the script thread).
    HostChange,
}

impl EndReason {
    pub fn word(self) -> &'static str {
        match self {
            EndReason::Stop => "stop",
            EndReason::Reload => "reload",
            EndReason::Replace => "replace",
            EndReason::Error => "error",
            EndReason::Limit => "limit",
            EndReason::Finished => "finished",
            EndReason::PlayerChange => "player-change",
            EndReason::HostChange => "host-change",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Running,
    Stopped,
    Failed,
}

impl State {
    pub fn word(self) -> &'static str {
        match self {
            State::Running => "running",
            State::Stopped => "stopped",
            State::Failed => "failed",
        }
    }
}

/// What the status shows. [`fmt::Display`] gives the text of the control folder's answer.
#[derive(Debug, Clone)]
pub struct Status {
    pub file: Option<String>,
    pub state: State,
    pub ended: Option<EndReason>,
    pub threads: usize,
    pub ticks: u64,
    pub mean: Duration,
    pub max: Duration,
    pub last_error: Option<String>,
    /// Entries in the undo list.
    pub undo: usize,
}

impl Default for Status {
    fn default() -> Self {
        Status {
            file: None,
            state: State::Stopped,
            ended: None,
            threads: 0,
            ticks: 0,
            mean: Duration::ZERO,
            max: Duration::ZERO,
            last_error: None,
            undo: 0,
        }
    }
}

impl fmt::Display for Status {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ms = |d: Duration| d.as_secs_f64() * 1000.0;
        write!(
            f,
            "file={} state={} threads={} ticks={} mean_ms={:.3} max_ms={:.3}",
            self.file.as_deref().unwrap_or("none"),
            self.state.word(),
            self.threads,
            self.ticks,
            ms(self.mean),
            ms(self.max)
        )?;
        if let Some(reason) = self.ended {
            write!(f, " ended={}", reason.word())?;
        }
        if self.undo > 0 {
            write!(f, " undo={}", self.undo)?;
        }
        if let Some(error) = &self.last_error {
            write!(f, "\nlast error: {error}")?;
        }
        Ok(())
    }
}

/// The result of a start or a reload that ran.
#[derive(Debug, Clone, PartialEq)]
pub struct Started {
    /// The file of the running script that this start replaced.
    pub replaced: Option<String>,
}

#[derive(Default)]
struct Cost {
    ticks: u64,
    total: Duration,
    max: Duration,
}

struct Loaded {
    file: String,
    state: State,
    ended: Option<EndReason>,
    cost: Cost,
    last_error: Option<String>,
}

/// The bounded log of `print` lines and errors. Each line has a number that never repeats.
#[derive(Default)]
pub(crate) struct Log {
    lines: VecDeque<(u64, String)>,
    last: u64,
}

impl Log {
    fn push(&mut self, text: &str) {
        for line in text.split('\n') {
            let end = line.floor_char_boundary(LOG_LINE_BYTES);
            self.last += 1;
            self.lines.push_back((self.last, line[..end].to_owned()));
            if self.lines.len() > LOG_LINES {
                self.lines.pop_front();
            }
        }
    }

    /// The last `n` lines, oldest first.
    pub(crate) fn tail(&self, n: usize) -> Vec<(u64, String)> {
        let skip = self.lines.len().saturating_sub(n);
        self.lines.iter().skip(skip).cloned().collect()
    }

    /// The lines with a number above `after`, oldest first.
    pub(crate) fn since(&self, after: u64) -> Vec<(u64, String)> {
        self.lines
            .iter()
            .filter(|(n, _)| *n > after)
            .cloned()
            .collect()
    }
}

/// What the scripts hold ([`Host::own_holds`]): the thing, the number of the script's control
/// and the script file.
#[derive(Default)]
pub(crate) struct Claims(Vec<(&'static str, u32, String)>);

impl Claims {
    /// Give `what` to the control `id`. True if the control did not hold it before.
    fn take(&mut self, what: &'static str, id: u32, file: &str) -> Result<bool, String> {
        match self.0.iter().find(|(held, ..)| *held == what) {
            Some((_, owner, other)) if *owner != id => {
                Err(format!("{other} holds the {what}: stop it first"))
            }
            Some(_) => Ok(false),
            None => {
                self.0.push((what, id, file.to_owned()));
                Ok(true)
            }
        }
    }

    /// Give back `what` that the control `id` took for a call that changed nothing.
    fn give_back(&mut self, what: &'static str, id: u32) {
        self.0.retain(|(held, owner, _)| !(*held == what && *owner == id));
    }

    /// Remove what the control `id` holds, and return it.
    fn release(&mut self, id: u32) -> Vec<&'static str> {
        let own = self.0.extract_if(.., |(_, owner, _)| *owner == id);
        own.map(|(what, ..)| what).collect()
    }
}

pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The holder of a change that a `lua` line made without a script file.
const CONSOLE: &str = "a console line";

/// What a control shares with the other controls, and its own number and file for it.
pub(crate) struct Link {
    pub id: u32,
    pub log: Arc<Mutex<Log>>,
    pub claims: Arc<Mutex<Claims>>,
    /// The log lines start with the file name.
    pub named: bool,
    file: String,
}

impl Link {
    pub(crate) fn new(id: u32, log: Arc<Mutex<Log>>, claims: Arc<Mutex<Claims>>) -> Link {
        Link {
            id,
            log,
            claims,
            named: false,
            file: CONSOLE.to_owned(),
        }
    }

    fn tee<'a>(&'a self, inner: &'a mut dyn Host) -> Tee<'a> {
        Tee { inner, link: self }
    }
}

/// The host of the engine calls: it passes everything on, copies the log lines and refuses a
/// change of something that another script holds.
struct Tee<'a> {
    inner: &'a mut dyn Host,
    link: &'a Link,
}

impl Host for Tee<'_> {
    fn call_native(&mut self, id: u64, args: &[Value]) -> Result<Vec<Value>, Refusal> {
        self.inner.call_native(id, args)
    }
    fn game_time_ms(&self) -> u64 {
        self.inner.game_time_ms()
    }
    fn log(&mut self, line: &str) {
        let file = &self.link.file;
        let named;
        let line = if self.link.named && !line.starts_with(file.as_str()) {
            named = format!("{file}: {line}");
            &named
        } else {
            line
        };
        lock(&self.link.log).push(line);
        self.inner.log(line);
    }
    fn script_ended(&mut self, file: &str, reason: EndReason) {
        self.inner.script_ended(file, reason);
    }
    fn released(&mut self, what: &'static str) {
        self.inner.released(what);
    }
    fn own_holds(&self, name: &str) -> Option<&'static str> {
        self.inner.own_holds(name)
    }
    fn call_own(
        &mut self,
        name: &str,
        args: &[Value],
        undo: &mut Vec<Undo>,
    ) -> Result<Vec<Value>, Refusal> {
        let mut taken = None;
        if let Some(what) = self.inner.own_holds(name) {
            let new = lock(&self.link.claims)
                .take(what, self.link.id, &self.link.file)
                .map_err(|reason| Refusal { reason })?;
            taken = new.then_some(what);
        }
        let before = undo.len();
        let answer = self.inner.call_own(name, args, undo);
        // A call that failed without a change leaves the thing free for the other scripts.
        if let Some(what) = taken
            && answer.is_err()
            && undo.len() == before
        {
            lock(&self.link.claims).give_back(what, self.link.id);
        }
        answer
    }
    fn has(&mut self, need: &Need) -> bool {
        self.inner.has(need)
    }
    fn owner(&self) -> Option<i64> {
        self.inner.owner()
    }
    fn on_host(&self) -> bool {
        self.inner.on_host()
    }
    fn native_needs_host(&self, id: u64) -> bool {
        self.inner.native_needs_host(id)
    }
    fn own_needs_host(&self, name: &str) -> bool {
        self.inner.own_needs_host(name)
    }
    fn native_known(&self, id: u64) -> Result<(), Refusal> {
        self.inner.native_known(id)
    }
    fn bindings(&self) -> &'static [crate::Binding] {
        self.inner.bindings()
    }
}

/// The engine with the life cycle of its script file.
pub struct Control {
    engine: Engine,
    script: Option<Loaded>,
    link: Link,
    /// How many times a script began.
    starts: u64,
    /// A script ended: the undo list runs at the next tick.
    undo_due: bool,
}

impl Control {
    pub fn new(limits: Limits) -> Control {
        Control::linked(limits, Link::new(0, Arc::default(), Arc::default()))
    }

    /// A control that shares the log and the claims of `link`.
    pub(crate) fn linked(limits: Limits, link: Link) -> Control {
        Control {
            engine: Engine::new(limits),
            script: None,
            link,
            starts: 0,
            undo_due: false,
        }
    }

    /// Make the Lua global `name` for the own function `name` of the host ([`Engine::define_own`]).
    pub fn define_own(&mut self, name: &str) {
        self.engine.define_own(name);
    }

    /// Write no log line for the absent bindings ([`Engine::quiet_absent`]).
    pub(crate) fn quiet_absent(&mut self) {
        self.engine.quiet_absent();
    }

    /// Load a name file ([`Engine::load_names`]).
    pub fn load_names(&mut self, host: &dyn Host, text: &str) -> Result<usize, String> {
        self.engine.load_names(host, text)
    }

    pub(crate) fn id(&self) -> u32 {
        self.link.id
    }

    /// The file of the script that started last.
    pub(crate) fn file(&self) -> Option<&str> {
        self.script.as_ref().map(|s| s.file.as_str())
    }

    pub(crate) fn starts(&self) -> u64 {
        self.starts
    }

    /// The time budget of each run, and whether the log lines start with the file name.
    pub(crate) fn share(&mut self, budget: Duration, named: bool) {
        self.engine.set_tick_budget(budget);
        self.link.named = named;
    }

    pub(crate) fn running(&self) -> bool {
        self.script
            .as_ref()
            .is_some_and(|s| s.state == State::Running)
    }

    /// Start the script `source` that came from the file `file`. A running script ends first
    /// with [`EndReason::Replace`]. An error of the main chunk is the result, and the status
    /// keeps it. A source that does not compile ends no running script.
    pub fn start(
        &mut self,
        host: &mut dyn Host,
        file: &str,
        source: &str,
    ) -> Result<Started, String> {
        self.start_with_args(host, file, source, &[])
    }

    /// [`Control::start`] with start values: the script's global table `args`
    /// ([`Engine::set_args`]). A reload keeps them.
    pub fn start_with_args(
        &mut self,
        host: &mut dyn Host,
        file: &str,
        source: &str,
        args: &[(String, String)],
    ) -> Result<Started, String> {
        self.check(file, source)?;
        self.engine.set_args(args);
        let replaced = self
            .script
            .as_ref()
            .filter(|s| s.state == State::Running)
            .map(|s| s.file.clone());
        if replaced.is_some() {
            self.finish(host, EndReason::Replace, None);
        }
        self.begin(host, file, source)?;
        Ok(Started { replaced })
    }

    /// Run the changed source of the script that started before. The old run ends with
    /// [`EndReason::Reload`]. It is an error when no script started or `file` is another file.
    /// A source that does not compile ends no running script.
    pub fn reload(&mut self, host: &mut dyn Host, file: &str, source: &str) -> Result<(), String> {
        match &self.script {
            None => return Err("no script was started: use start".into()),
            Some(s) if s.file != file => {
                return Err(format!(
                    "the script is {}, not {file}: use start for another file",
                    s.file
                ));
            }
            Some(_) => {}
        }
        self.check(file, source)?;
        if self.running() {
            self.finish(host, EndReason::Reload, None);
        }
        self.begin(host, file, source)
    }

    /// Refuse a source that does not compile while a script runs. Without a running script,
    /// [`Control::begin`] reports the error and the status keeps it.
    pub(crate) fn check(&self, file: &str, source: &str) -> Result<(), String> {
        let Some(old) = self.script.as_ref().filter(|s| s.state == State::Running) else {
            return Ok(());
        };
        self.engine
            .check(file, source)
            .map_err(|e| format!("{e}\nthe running script {} continues", old.file))
    }

    fn begin(&mut self, host: &mut dyn Host, file: &str, source: &str) -> Result<(), String> {
        self.script = Some(Loaded {
            file: file.to_owned(),
            state: State::Running,
            ended: None,
            cost: Cost::default(),
            last_error: None,
        });
        // The old script is undone before the new one starts, so the new one can hold the same.
        self.engine.stop();
        self.undo(host);
        self.link.file = file.to_owned();
        self.starts += 1;
        let loaded = {
            let mut tee = self.link.tee(host);
            self.engine.load_script(&mut tee, file, source)
        };
        match loaded {
            Err(text) => {
                self.finish(host, EndReason::Error, Some(text.clone()));
                Err(text)
            }
            Ok(()) => {
                if self.engine.thread_count() == 0 {
                    self.finish(host, EndReason::Finished, None);
                }
                Ok(())
            }
        }
    }

    /// Run the undo list and release what the script held.
    fn undo(&mut self, host: &mut dyn Host) {
        self.undo_due = false;
        self.engine.run_undo(&mut self.link.tee(host));
        let released = lock(&self.link.claims).release(self.link.id);
        for what in released {
            host.released(what);
        }
        if !self.running() {
            // What a `lua` line changes from now on is not a change of the old script.
            self.link.file = CONSOLE.to_owned();
        }
    }

    /// Run the undo list now when it is due. Call it in the host context.
    pub(crate) fn settle(&mut self, host: &mut dyn Host) {
        if self.undo_due {
            self.undo(host);
        }
    }

    /// Stop the running script. Returns its file, or `None` when no script runs. Without a
    /// running script, the threads of `lua` lines end and their undo entries run at the next tick.
    pub fn stop(&mut self, host: &mut dyn Host) -> Option<String> {
        if !self.running() {
            self.engine.stop();
            self.undo_due = true;
            return None;
        }
        let file = self.script.as_ref().map(|s| s.file.clone());
        self.finish(host, EndReason::Stop, None);
        file
    }

    /// The player or the world changed: the running script ends. Undo entries of the old player
    /// and world are dropped.
    pub fn player_changed(&mut self, host: &mut dyn Host) {
        if let Some(file) = self
            .script
            .as_ref()
            .filter(|s| s.state == State::Running)
            .map(|s| s.file.clone())
        {
            self.link.tee(host).log(&format!(
                "script {file} stopped: the player or the world changed"
            ));
            self.finish(host, EndReason::PlayerChange, None);
        }
        self.engine.drop_session_undo();
    }

    /// The single place where a script ends. The threads go at once. The undo list runs at the
    /// next [`Control::settle`], or before the next start: the Lua state stays until then,
    /// so the `defer` functions can run.
    pub(crate) fn finish(&mut self, host: &mut dyn Host, reason: EndReason, error: Option<String>) {
        let Some(s) = self.script.as_mut().filter(|s| s.state == State::Running) else {
            return;
        };
        s.state = if matches!(
            reason,
            EndReason::Error | EndReason::Limit | EndReason::HostChange
        ) {
            State::Failed
        } else {
            State::Stopped
        };
        s.ended = Some(reason);
        if error.is_some() {
            s.last_error = error;
        }
        let file = s.file.clone();
        self.link.tee(host).script_ended(&file, reason);
        self.engine.stop();
        self.undo_due = true;
    }

    /// Run the due threads once. Call it once per frame. It also runs threads that a `lua`
    /// line made, when no script file runs.
    ///
    /// First the tick checks the host context of the undo entries. Then it runs the undo list
    /// when a script ended. The undo list runs only in the host context ([`Host::on_host`]):
    /// its entries act on the host script.
    pub fn tick(&mut self, host: &mut dyn Host) -> TickReport {
        self.run(host, false)
    }

    /// Run the threads that wait for the host context, and a due undo list. Call it in the
    /// host context of a frame whose [`Control::tick`] ran outside of it.
    pub fn resume_host(&mut self, host: &mut dyn Host) -> TickReport {
        self.run(host, true)
    }

    fn run(&mut self, host: &mut dyn Host, host_only: bool) -> TickReport {
        if let Some((old, now)) = self.engine.owner_lost(host) {
            let now = now.map_or_else(|| "none".to_owned(), |n| n.to_string());
            let text = format!(
                "the host context changed from {old} to {now}: objects of {old} can be gone"
            );
            self.link.tee(host).log(&text);
            self.finish(host, EndReason::HostChange, Some(text));
            self.undo_due = true;
        }
        if host.on_host() {
            self.settle(host);
        }
        let report = {
            let mut tee = self.link.tee(host);
            if host_only {
                self.engine.resume_host(&mut tee)
            } else {
                self.engine.tick(&mut tee)
            }
        };
        if let Some(s) = self.script.as_mut().filter(|s| s.state == State::Running) {
            // A resume in the host context is a part of the frame's tick: it adds its cost only.
            s.cost.ticks += u64::from(!host_only);
            s.cost.total += report.elapsed;
            s.cost.max = s.cost.max.max(report.elapsed);
            if let Some(limit) = report.limit.clone() {
                self.finish(host, EndReason::Limit, Some(limit));
            } else if let Some(error) = report.errors.first().cloned() {
                self.finish(host, EndReason::Error, Some(error));
            } else if report.threads == 0 {
                self.finish(host, EndReason::Finished, None);
            }
        }
        report
    }

    /// Run one Lua line in the state of the engine.
    pub fn eval(&mut self, host: &mut dyn Host, line: &str) -> Result<String, String> {
        let mut tee = self.link.tee(host);
        self.engine.eval(&mut tee, line)
    }

    pub fn status(&self) -> Status {
        let threads = self.engine.thread_count();
        match &self.script {
            None => Status {
                threads,
                undo: self.engine.undo_len(),
                ..Status::default()
            },
            Some(s) => Status {
                file: Some(s.file.clone()),
                state: s.state,
                ended: s.ended,
                threads,
                ticks: s.cost.ticks,
                mean: if s.cost.ticks == 0 {
                    Duration::ZERO
                } else {
                    s.cost.total / s.cost.ticks as u32
                },
                max: s.cost.max,
                last_error: s.last_error.clone(),
                undo: self.engine.undo_len(),
            },
        }
    }

    /// The last `n` log lines, oldest first.
    pub fn log_tail(&self, n: usize) -> Vec<(u64, String)> {
        lock(&self.link.log).tail(n)
    }

    /// The log lines with a number above `after`, oldest first. Use 0 for all lines.
    pub fn log_since(&self, after: u64) -> Vec<(u64, String)> {
        lock(&self.link.log).since(after)
    }
}
