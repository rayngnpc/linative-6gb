//! The Lua console of the script tick (cargo feature `scripting`).
//!
//! One set of script engines ([`nativ64_script::Scripts`]) lives for the process. The first Lua line
//! makes it. Before that line, nothing here runs and nothing is allocated.
//!
//! All functions run on a script thread of the title, inside the hook of the script tick:
//! - [`line`] and [`script`] run a `lua` or `script` command on the elected script thread.
//! - [`frame`] runs the engine's threads once per title frame, on the first script thread that
//!   calls the hooked native in that frame.
//!
//! The elected script thread is the host context. A tick on another script thread runs only the
//! calls that act on no script. The other calls wait for the elected thread. The undo list runs
//! only on the elected thread.

mod bindings;
mod clock;
mod convert;
mod frames;
mod host;

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use nativ64_script::{Limits, Scripts};

use super::super::remote::{self, ANSWER_LIMIT, Reply, ScriptCommand};
use super::{Turn, own};
use crate::hle::natives::Natives;
use clock::Clock;
pub(crate) use convert::{from_native, to_native};
use frames::{Counters, Frames};
pub use host::HostThread;
use host::TitleHost;

struct Console {
    scripts: Scripts,
    clock: Clock,
    host: HostThread,
    /// Set once the log said that the title gives no game timer.
    no_time_said: bool,
    /// The title frame of the last engine tick.
    ticked: Option<u32>,
    frames: Frames,
}

impl Console {
    /// The engine's host for one call on the script thread `thread`.
    fn host<'a>(
        &'a mut self,
        natives: &'a Natives,
        turn: Option<&'a Turn<'a>>,
        thread: i32,
        on_host: bool,
    ) -> (&'a mut Scripts, TitleHost<'a>) {
        let host = TitleHost {
            natives,
            turn,
            thread,
            on_host,
            now_ms: self.clock.ms(),
            host: &mut self.host,
            out: None,
        };
        (&mut self.scripts, host)
    }
}

/// Set when the first line made the console.
static STARTED: AtomicBool = AtomicBool::new(false);
static CONSOLE: Mutex<Option<Console>> = Mutex::new(None);

/// Whether a Lua line made the console.
pub fn started() -> bool {
    STARTED.load(Ordering::Acquire)
}

/// The host thread that the console recorded.
pub fn host_thread() -> HostThread {
    CONSOLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|c| c.host)
        .unwrap_or_default()
}

/// `text`, cut to [`ANSWER_LIMIT`] bytes at a character border, with the count of the bytes cut.
fn cut(mut text: String) -> String {
    if text.len() <= ANSWER_LIMIT {
        return text;
    }
    let end = text.floor_char_boundary(ANSWER_LIMIT);
    let left_out = text.len() - end;
    text.truncate(end);
    text + &format!("\n... ({left_out} bytes cut)")
}

/// Runs a Lua line. A command's line answers the command, and a line whose sender stopped
/// waiting does not run. The result is the Cheats page's answer.
pub(super) fn line(turn: &Turn<'_>, thread: i32, text: &str, reply: Reply) -> Option<Result<String, String>> {
    if let Reply::Sender(ticket) = reply && !remote::waiting_for(ticket) {
        eprintln!(
            "nativ64-script: a Lua line is not run: its sender stopped waiting for the answer"
        );
        return None;
    }
    let mut guard = CONSOLE.lock().unwrap_or_else(|e| e.into_inner());
    let console = console_of(&mut guard);
    let mut printed = Vec::new();
    let result = {
        let (scripts, mut host) = console.host(&turn.bindings.natives, Some(turn), thread, true);
        host.out = Some(&mut printed);
        scripts.eval(&mut host, text)
    };
    let (ok, last) = match result {
        Ok(values) => (true, values),
        Err(error) => (false, error),
    };
    if !last.is_empty() || printed.is_empty() {
        printed.push(last);
    }
    let answer = cut(printed.join("\n"));
    match reply {
        Reply::Sender(ticket) => {
            remote::answer_for(ticket, if ok { Ok(&answer) } else { Err(&answer) });
            None
        }
        Reply::Menu => Some(if ok { Ok(answer) } else { Err(answer) }),
    }
}

/// The console of the process. The first call makes it.
fn console_of(slot: &mut Option<Console>) -> &mut Console {
    slot.get_or_insert_with(|| {
        STARTED.store(true, Ordering::Release);
        let mut scripts = Scripts::new(Limits::default());
        for name in own::script_names() {
            scripts.define_own(name);
        }
        Console {
            scripts,
            clock: Clock::default(),
            host: HostThread::default(),
            no_time_said: false,
            ticked: None,
            frames: Frames::default(),
        }
    })
}

/// The answer of `script status`: the script that started last, then the others that run or
/// failed. It reads the console without a tick. The frame counters since the last start
/// ([`Frames`]) go on the first line, before the line of the last error.
pub(crate) fn status_text() -> String {
    let guard = CONSOLE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(c) = guard.as_ref() else {
        return nativ64_script::Status::default().to_string();
    };
    let all: Vec<_> = c.scripts.status().iter().map(ToString::to_string).collect();
    let text = all.join("\n");
    let frames = c.frames.text(Counters::now());
    match text.split_once('\n') {
        Some((first, rest)) => format!("{first} {frames}\n{rest}"),
        None => format!("{text} {frames}"),
    }
}

/// The answer of `script log AFTER`: each line is its number, a space and the text.
pub(crate) fn log_text(after: u64) -> String {
    let guard = CONSOLE.lock().unwrap_or_else(|e| e.into_inner());
    let lines = guard
        .as_ref()
        .map(|c| c.scripts.log_since(after))
        .unwrap_or_default();
    cut(lines
        .into_iter()
        .map(|(n, text)| format!("{n} {text}"))
        .collect::<Vec<_>>()
        .join("\n"))
}

/// What the Scripts subpage of the Cheats page shows: the status of the scripts and the last log lines.
pub(crate) struct View {
    /// The script that started last, then the others that run or failed.
    pub status: Vec<nativ64_script::Status>,
    pub log: Vec<String>,
}

/// The status and the last `lines` log lines, if the console is free now. The Cheats page
/// runs on the display thread: it does not wait while the title thread runs a tick.
pub(crate) fn view(lines: usize) -> Option<View> {
    let guard = match CONSOLE.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return None,
    };
    Some(match guard.as_ref() {
        None => View { status: Vec::new(), log: Vec::new() },
        Some(c) => View {
            status: c.scripts.status(),
            log: c.scripts.log_tail(lines).into_iter().map(|(_, text)| text).collect(),
        },
    })
}

/// Runs a script command in the script tick. A sender gets the answer through [`remote`], and
/// the result is `None`. For the Cheats page the result is the answer.
pub(super) fn script(turn: &Turn<'_>, thread: i32, command: &ScriptCommand, reply: Reply) -> Option<Result<String, String>> {
    if let Reply::Sender(ticket) = reply && !remote::waiting_for(ticket) {
        eprintln!(
            "nativ64-script: a script command is not run: its sender stopped waiting for the answer"
        );
        return None;
    }
    let result = run_script(turn, thread, command);
    match reply {
        Reply::Sender(ticket) => {
            remote::answer_for(ticket, result.as_deref().map_err(String::as_str));
            None
        }
        Reply::Menu => Some(result),
    }
}

fn run_script(turn: &Turn<'_>, thread: i32, command: &ScriptCommand) -> Result<String, String> {
    let mut guard = CONSOLE.lock().unwrap_or_else(|e| e.into_inner());
    if matches!(command, ScriptCommand::Stop(_)) && guard.is_none() {
        return Ok("no script is running".to_owned());
    }
    let console = console_of(&mut guard);
    let runs = console.scripts.runs();
    let frames = Frames::start(Counters::now());
    let (scripts, mut host) = console.host(&turn.bindings.natives, Some(turn), thread, true);
    let result = match command {
        ScriptCommand::Start { name, source, args, others } => scripts
            .start(&mut host, name, source, args, others)
            .map(|ended| match ended.as_slice() {
                [] => format!("started {name}"),
                [old] if old == name => format!("started {name} again"),
                [old] => format!("started {name}, replaced the running script {old}"),
                all => format!("started {name}, replaced the running scripts {}", all.join(", ")),
            }),
        ScriptCommand::Reload { name, source } => scripts
            .reload(&mut host, name, source)
            .map(|()| format!("reloaded {name}")),
        ScriptCommand::Names { name, source } => scripts
            .load_names(&host, source)
            .map(|n| format!("{n} names from {name}"))
            .map_err(|e| format!("{name}: {e}")),
        ScriptCommand::Stop(file) => {
            let stopped = scripts.stop(&mut host, file.as_deref());
            Ok(match file {
                _ if !stopped.is_empty() => format!("stopped {}", stopped.join(", ")),
                Some(file) => format!("{file} is not running"),
                None => "no script is running".to_owned(),
            })
        }
        ScriptCommand::Status | ScriptCommand::Log(_) => Err("answered without a tick".to_owned()),
    };
    // A refused start leaves the frame counters alone.
    if console.scripts.runs() != runs {
        console.frames = frames;
    }
    result.map(cut).map_err(cut)
}

/// The player or the world changed: the running scripts end.
pub(super) fn world_changed(natives: &Natives, thread: i32) {
    let mut guard = CONSOLE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(console) = guard.as_mut() else {
        return;
    };
    let (scripts, mut host) = console.host(natives, None, thread, true);
    scripts.player_changed(&mut host);
}

/// A hooked call of a script thread in title frame `frame`. `elected` is the elected script
/// thread, and `on_host` says that this call runs on it.
///
/// The first call of a frame runs the engine tick: the clock moves to the title's game timer
/// (`timer`, read only then), then every due script thread runs. A later call of the same
/// frame on the elected thread runs the threads that wait for it. Other calls do nothing.
pub(super) fn frame(
    turn: &Turn<'_>,
    elected: i32,
    on_host: bool,
    frame: u32,
    timer: impl FnOnce() -> Option<u32>,
) {
    let mut guard = CONSOLE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(console) = guard.as_mut() else {
        return;
    };
    let first = console.ticked != Some(frame);
    if !first && !on_host {
        return;
    }
    if first {
        console.ticked = Some(frame);
        console.frames.tick(frame, on_host);
        own::input::frame();
        match timer() {
            Some(t) => console.clock.advance(t),
            None if !console.no_time_said => {
                console.no_time_said = true;
                eprintln!(
                    "nativ64-script: the title's game timer is not proven: game time stands still, Wait does not end"
                );
            }
            None => {}
        }
    }
    let (scripts, mut host) = console.host(&turn.bindings.natives, Some(turn), elected, on_host);
    if first {
        scripts.tick(&mut host);
        // The traffic factors stay held only while a script thread sets them in each tick.
        own::hold().tick_end();
    } else {
        scripts.resume_host(&mut host);
    }
    if on_host {
        own::keep_rendering(turn.bindings);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_long_answer_is_cut_at_a_character_border() {
        assert_eq!(cut("short".into()), "short");
        let long = "\u{e9}".repeat(ANSWER_LIMIT);
        let cut = cut(long.clone());
        assert!(cut.len() < ANSWER_LIMIT + 40);
        assert!(cut.ends_with(&format!("({} bytes cut)", long.len() - ANSWER_LIMIT)));
    }
}
