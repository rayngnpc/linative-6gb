//! [`Scripts`]: several script files at the same time, each with its own [`Control`].
//!
//! Each script has its own Lua state, threads and undo list: its end undoes only its changes.
//! The scripts share the time budget in equal parts, and the log. What only one script can hold
//! ([`Host::own_holds`]) belongs to the first script that changes it, until that script ended
//! and its undo list ran.
//!
//! The last control of the list has the script that started last. It also runs the `lua` lines.

use std::sync::{Arc, Mutex};

use crate::control::{Claims, EndReason, Link, Log, State, Status, lock};
use crate::{Control, Host, Limits, TickReport};

/// What a start does with the other running scripts.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum Others {
    /// They continue.
    #[default]
    Keep,
    /// The scripts with these files end.
    End(Vec<String>),
    /// All end, and no other script starts until this one ended.
    Alone,
}

pub struct Scripts {
    limits: Limits,
    owns: Vec<String>,
    /// The text of the loaded name file.
    names: Option<String>,
    log: Arc<Mutex<Log>>,
    claims: Arc<Mutex<Claims>>,
    list: Vec<Control>,
    /// The number of the next control.
    next: u32,
    /// The control of the script that started with [`Others::Alone`].
    alone: Option<u32>,
}

impl Scripts {
    pub fn new(limits: Limits) -> Scripts {
        Scripts {
            limits,
            owns: Vec::new(),
            names: None,
            log: Arc::default(),
            claims: Arc::default(),
            list: Vec::new(),
            next: 0,
            alone: None,
        }
    }

    /// Make the Lua global `name` in every script ([`Control::define_own`]).
    pub fn define_own(&mut self, name: &str) {
        self.owns.push(name.to_owned());
        for c in &mut self.list {
            c.define_own(name);
        }
    }

    /// Load a name file ([`crate::Engine::load_names`]) for every script. On a fault in one
    /// script nothing changes in the scripts that start later.
    pub fn load_names(&mut self, host: &dyn Host, text: &str) -> Result<usize, String> {
        self.console(host);
        let mut count = 0;
        for c in self.list.iter_mut().rev() {
            count = c.load_names(host, text)?;
        }
        self.names = Some(text.to_owned());
        Ok(count)
    }

    /// A new control at the end of the list.
    fn add(&mut self, host: &dyn Host) {
        let link = Link::new(self.next, self.log.clone(), self.claims.clone());
        self.next += 1;
        let mut c = Control::linked(self.limits.clone(), link);
        // Only the first control logs the absent bindings: all controls have the same host.
        if self.next > 1 {
            c.quiet_absent();
        }
        for name in &self.owns {
            c.define_own(name);
        }
        if let Some(text) = &self.names {
            // The host proved the same text before.
            let _ = c.load_names(host, text);
        }
        self.list.push(c);
    }

    /// The control of the script that started last. The first call makes it.
    fn console(&mut self, host: &dyn Host) -> &mut Control {
        if self.list.is_empty() {
            self.add(host);
        }
        self.list.last_mut().expect("the list is not empty")
    }

    fn running(&self) -> impl Iterator<Item = &Control> {
        self.list.iter().filter(|c| c.running())
    }

    /// Divide the time budget between `count` scripts.
    fn share(&mut self, count: usize) {
        let budget = self.limits.tick_budget / count.max(1) as u32;
        for c in &mut self.list {
            c.share(budget, count > 1);
        }
    }

    /// Refuse a start of `file` while another script runs alone.
    fn admits(&self, file: &str) -> Result<(), String> {
        match self.running().find(|c| Some(c.id()) == self.alone) {
            Some(c) if c.file() != Some(file) => Err(format!(
                "{} runs alone: stop it first",
                c.file().unwrap_or_default()
            )),
            _ => Ok(()),
        }
    }

    /// Start the script `source` that came from the file `file`, with its start values. A
    /// running script of the same file ends first. Returns the files of the scripts that ended.
    /// A source that does not compile ends no running script. Call it in the host context.
    pub fn start(
        &mut self,
        host: &mut dyn Host,
        file: &str,
        source: &str,
        args: &[(String, String)],
        others: &Others,
    ) -> Result<Vec<String>, String> {
        if *others != Others::Alone {
            self.admits(file)?;
        }
        // A restart of the file that runs alone (F10, a watch) keeps it alone.
        let alone = *others == Others::Alone
            || self
                .running()
                .any(|c| Some(c.id()) == self.alone && c.file() == Some(file));
        if let Some(c) = self.list.iter().rev().find(|c| c.running()) {
            c.check(file, source)?;
        }
        let mut ended = Vec::new();
        for c in self.list.iter_mut().filter(|c| c.running()) {
            let name = c.file().unwrap_or_default().to_owned();
            let ends = match others {
                Others::Keep => false,
                Others::End(files) => files.contains(&name),
                Others::Alone => true,
            };
            if ends || name == file {
                c.finish(host, EndReason::Replace, None);
                ended.push(name);
            }
        }
        // The changes of ended scripts are undone before the new script makes its own.
        for c in &mut self.list {
            c.settle(host);
        }
        match self.list.iter().rposition(|c| !c.running()) {
            Some(free) => {
                let c = self.list.remove(free);
                self.list.push(c);
            }
            None if self.list.len() >= self.limits.scripts => {
                return Err(format!("{} scripts run: stop one first", self.list.len()));
            }
            None => self.add(host),
        }
        self.share(self.running().count() + 1);
        let c = self.list.last_mut().expect("the list is not empty");
        self.alone = alone.then(|| c.id());
        c.start_with_args(host, file, source, args)?;
        Ok(ended)
    }

    /// Run the changed source of a script that started before ([`Control::reload`]).
    pub fn reload(&mut self, host: &mut dyn Host, file: &str, source: &str) -> Result<(), String> {
        self.admits(file)?;
        let of_file = |c: &Control| c.file() == Some(file);
        let at = self.list.iter().rposition(|c| c.running() && of_file(c));
        if let Some(at) = at.or_else(|| self.list.iter().rposition(of_file)) {
            let c = self.list.remove(at);
            self.list.push(c);
        }
        for c in &mut self.list {
            c.settle(host);
        }
        let last = self.list.last().is_some_and(|c| c.running());
        self.share(self.running().count() + usize::from(!last));
        self.console(host).reload(host, file, source)
    }

    /// Stop the script of `file`, or every script without a file. Returns the files of the
    /// scripts that ran. The threads and the changes of `lua` lines in these states end too.
    pub fn stop(&mut self, host: &mut dyn Host, file: Option<&str>) -> Vec<String> {
        self.list
            .iter_mut()
            .filter(|c| file.is_none() || c.file() == file)
            .filter_map(|c| c.stop(host))
            .collect()
    }

    /// The player or the world changed: every script ends ([`Control::player_changed`]).
    pub fn player_changed(&mut self, host: &mut dyn Host) {
        for c in &mut self.list {
            c.player_changed(host);
        }
    }

    /// Run the due threads of every script once. Call it once per frame ([`Control::tick`]).
    pub fn tick(&mut self, host: &mut dyn Host) {
        self.share(self.running().count());
        self.each(host, |c, host| c.tick(host));
    }

    /// Run `f` for every control. In the host context, the undo list of an ended script runs at
    /// once, so that the next script can hold the same things.
    fn each(&mut self, host: &mut dyn Host, f: impl Fn(&mut Control, &mut dyn Host) -> TickReport) {
        let on_host = host.on_host();
        for c in self.list.iter_mut().filter(|_| on_host) {
            c.settle(host);
        }
        for c in &mut self.list {
            f(c, host);
            if on_host {
                c.settle(host);
            }
        }
    }

    /// Run the threads that wait for the host context ([`Control::resume_host`]).
    pub fn resume_host(&mut self, host: &mut dyn Host) {
        self.each(host, |c, host| c.resume_host(host));
    }

    /// Run one Lua line in the state of the script that started last.
    pub fn eval(&mut self, host: &mut dyn Host, line: &str) -> Result<String, String> {
        self.console(host).eval(host, line)
    }

    /// How many times a script began, also after a reload.
    pub fn runs(&self) -> u64 {
        self.list.iter().map(Control::starts).sum()
    }

    /// The status of the script that started last, then of the others that run or failed.
    pub fn status(&self) -> Vec<Status> {
        let mut all = self.list.iter().rev().map(Control::status);
        let mut shown = vec![all.next().unwrap_or_default()];
        shown.extend(all.filter(|s| s.state != State::Stopped));
        shown
    }

    /// The last `n` log lines of all scripts, oldest first.
    pub fn log_tail(&self, n: usize) -> Vec<(u64, String)> {
        lock(&self.log).tail(n)
    }

    /// The log lines of all scripts with a number above `after`, oldest first.
    pub fn log_since(&self, after: u64) -> Vec<(u64, String)> {
        lock(&self.log).since(after)
    }
}
