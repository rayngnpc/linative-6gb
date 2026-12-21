//! Commands from the launcher's control folder (nativ64-run `start_bench_control`, only with
//! `NATIV64_BENCH_DIR`). One command runs at a time: [`command`] queues it and waits for the
//! title thread's answer.
//!
//! Nothing here calls the title. The title thread runs a queued command at its next script tick,
//! and that run answers:
//! - `check`: what this process can do, as `script=yes` or `script=no` (no title call).
//! - `lua LINE`: one Lua chunk (the rest of the text, also more lines) for the script engine
//!   (cargo feature `scripting`). The answer holds the printed lines, then the results. A build
//!   without the feature refuses it with the reason.
//! - `script start NAME`, `script reload NAME`, then a new line and the file content: run the
//!   script `NAME` (its text is in the message, the title opens no file). `KEY=VALUE` words after
//!   the name of a start are the script's start values, its table `args`. The word `alone` before
//!   them ends every other script. `script stop [NAME]`, `script status` and `script log [AFTER]` take no content. `status` and `log` answer at
//!   once, also while the game is paused or loads. The others run in the script tick.
//!
//! A command that a world change drops (a load, a new player) is refused with the reason.
//!
//! The Cheats page queues script commands too, through `script::request_script_from_menu`
//! with [`Reply::Menu`]. It does not wait and does not use [`PENDING`].

#[cfg(feature = "scripting")]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "scripting")]
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::Duration;

/// The longest Lua line taken, in bytes. A person types or pastes one line. A script file
/// goes through its own verb. The queue keeps the line until the next tick.
pub const LINE_LIMIT: usize = 64 * 1024;
/// The longest answer to a Lua line, in bytes. A longer answer is cut. The launcher reads the
/// answer file in one piece and shows it in a terminal.
pub const ANSWER_LIMIT: usize = 64 * 1024;
/// The longest script file taken, in bytes. A script is a text file that a person writes. The
/// message holds it whole, and the queue keeps it until the next tick.
pub const SCRIPT_LIMIT: usize = 1024 * 1024;
/// The longest script name taken, in bytes. The name appears in every error message.
pub const NAME_LIMIT: usize = 128;

/// The running command: its ticket, the world that took it (once its request queued it) and
/// its answer.
#[cfg(feature = "scripting")]
struct Pending {
    ticket: u64,
    generation: Option<u64>,
    answer: Option<Result<String, String>>,
}

#[cfg(feature = "scripting")]
static PENDING: Mutex<Option<Pending>> = Mutex::new(None);
/// The ticket of the next command. A queued Lua line keeps its ticket, so that a line whose
/// sender stopped waiting does not answer a later command.
#[cfg(feature = "scripting")]
static TICKETS: AtomicU64 = AtomicU64::new(1);
#[cfg(feature = "scripting")]
static ANSWERED: Condvar = Condvar::new();

#[cfg(feature = "scripting")]
fn pending() -> MutexGuard<'static, Option<Pending>> {
    PENDING.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(feature = "scripting")]
pub(crate) use nativ64_script::Others;
/// Without the engine, no start runs.
#[cfg(not(feature = "scripting"))]
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Others {
    Keep,
    Alone,
}

/// Who gets the answer of a queued script command.
#[cfg(feature = "scripting")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Reply {
    /// The sender of the command with this ticket. It waits in [`queue`].
    Sender(u64),
    /// The Cheats page. The script tick publishes the answer to it, and nothing waits.
    Menu,
}

/// A script command, checked.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(not(feature = "scripting"), allow(dead_code))]
pub(crate) enum ScriptCommand {
    /// The content of a name file: its names become Lua functions.
    Names {
        name: String,
        source: String,
    },
    /// `args`: the start values, the script's table `args`
    /// (`script start NAME [alone] KEY=VALUE ...`).
    Start {
        name: String,
        source: String,
        args: Vec<(String, String)>,
        others: Others,
    },
    Reload {
        name: String,
        source: String,
    },
    /// The script with this name, or every script.
    Stop(Option<String>),
    Status,
    /// The log lines with a number above this one.
    Log(u64),
}

/// A command, checked.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(not(feature = "scripting"), allow(dead_code))]
pub(crate) enum Command {
    Check,
    /// A Lua chunk, without the verb.
    Lua(String),
    Script(ScriptCommand),
}

/// Reads the verb `lua`: the rest of the text is the chunk, unchanged but for the outer white space.
fn lua(text: &str) -> Option<Result<Command, String>> {
    let rest = text.trim_start().strip_prefix("lua")?;
    if !(rest.is_empty() || rest.starts_with(char::is_whitespace)) {
        return None;
    }
    let line = rest.trim();
    Some(if line.is_empty() {
        Err("lua: the line is missing".into())
    } else if line.len() > LINE_LIMIT {
        Err(format!(
            "lua: the line has {} bytes, more than the limit of {LINE_LIMIT} bytes",
            line.len()
        ))
    } else {
        Ok(Command::Lua(line.to_owned()))
    })
}

/// A script name is one word that names no folder. It is the file name that the launcher read.
fn script_name(word: Option<&str>, verb: &str) -> Result<String, String> {
    let name = word.ok_or_else(|| format!("script {verb}: the name is missing"))?;
    if name.len() > NAME_LIMIT || name.contains(['/', '\\']) || name.chars().any(char::is_control) {
        return Err(format!(
            "script {verb}: {name:?} is not a file name of at most {NAME_LIMIT} bytes"
        ));
    }
    Ok(name.to_owned())
}

/// The most start values of one `script start`. A person or the Cheats page gives a few.
pub const ARG_LIMIT: usize = 16;

/// A start value `KEY=VALUE`: the key is a Lua name, the value is not empty.
fn start_arg(word: &str) -> Option<(String, String)> {
    let (key, value) = word.split_once('=')?;
    let name = key.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    (name && !value.is_empty()).then(|| (key.to_owned(), value.to_owned()))
}

/// Reads the verb `script`: the first line has the verb and the name, the rest of the text is
/// the file content, unchanged.
fn script(text: &str) -> Option<Result<Command, String>> {
    let rest = text.trim_start().strip_prefix("script")?;
    if !(rest.is_empty() || rest.starts_with(char::is_whitespace)) {
        return None;
    }
    let (head, body) = rest.split_once('\n').unwrap_or((rest, ""));
    let mut words = head.split_whitespace().peekable();
    let verb = words.next().unwrap_or("");
    let command = (|| {
        let command = match verb {
            "start" | "reload" | "names" => {
                let name = script_name(words.next(), verb)?;
                if body.trim().is_empty() {
                    return Err(format!(
                        "script {verb}: the content of {name} is missing or empty"
                    ));
                }
                if body.len() > SCRIPT_LIMIT {
                    return Err(format!(
                        "script {verb}: {name} has {} bytes, more than the limit of {SCRIPT_LIMIT} bytes",
                        body.len()
                    ));
                }
                let source = body.to_owned();
                let alone = verb == "start" && words.next_if_eq(&"alone").is_some();
                let others = if alone { Others::Alone } else { Others::Keep };
                let mut args = Vec::new();
                while verb == "start" && let Some(arg) = words.peek().and_then(|w| start_arg(w)) {
                    if args.len() == ARG_LIMIT {
                        return Err(format!("script start: more than {ARG_LIMIT} start values"));
                    }
                    args.push(arg);
                    words.next();
                }
                match verb {
                    "start" => ScriptCommand::Start { name, source, args, others },
                    "reload" => ScriptCommand::Reload { name, source },
                    _ => ScriptCommand::Names { name, source },
                }
            }
            "stop" => ScriptCommand::Stop(words.next().map(|w| script_name(Some(w), verb)).transpose()?),
            "status" => ScriptCommand::Status,
            "log" => {
                let after = words.next().map_or(Ok(0), |w| {
                    w.parse()
                        .map_err(|_| format!("script log: {w:?} is not a line number"))
                })?;
                ScriptCommand::Log(after)
            }
            "" => {
                return Err("script: start, reload, names, stop, status or log is missing".into());
            }
            other => return Err(format!("script: unknown verb {other:?}")),
        };
        match words.next() {
            Some(extra) => Err(format!("script {verb}: unexpected {extra:?}")),
            None if matches!(
                command,
                ScriptCommand::Stop(_) | ScriptCommand::Status | ScriptCommand::Log(_)
            ) && !body.trim().is_empty() =>
            {
                Err(format!("script {verb}: no content is expected"))
            }
            None => Ok(Command::Script(command)),
        }
    })();
    Some(command)
}

/// Reads and checks a command line.
pub(crate) fn parse(text: &str) -> Result<Command, String> {
    if let Some(command) = lua(text) {
        return command;
    }
    if let Some(command) = script(text) {
        return command;
    }
    let mut words = text.split_whitespace();
    let verb = words.next().unwrap_or("");
    if verb != "check" {
        return Err(format!("unknown command {verb:?}"));
    }
    match words.next() {
        Some(extra) => Err(format!("{verb}: unexpected {extra:?}")),
        None => Ok(Command::Check),
    }
}

/// What this process can do now: `script=yes` or `script=no`. `yes`: a Lua line can run (the
/// feature `scripting` and the script hook).
fn check() -> String {
    let script = super::active() && super::script::lua_available();
    format!("script={}", if script { "yes" } else { "no" })
}

/// Runs command `text` and waits up to `wait` for the title thread's answer: `Ok` with its
/// text, or `Err` with the reason of the refusal.
pub fn command(text: &str, wait: Duration) -> Result<String, String> {
    match parse(text)? {
        Command::Check => Ok(check()),
        #[cfg(not(feature = "scripting"))]
        Command::Lua(_) | Command::Script(_) => {
            let _ = wait;
            Err("this build has no scripts: nativ64-run was built without the cargo feature `scripting`".into())
        }
        // The status and the log read the console at once: they need no tick.
        #[cfg(feature = "scripting")]
        Command::Script(ScriptCommand::Status) => Ok(super::script::lua::status_text()),
        #[cfg(feature = "scripting")]
        Command::Script(ScriptCommand::Log(after)) => Ok(super::script::lua::log_text(after)),
        #[cfg(feature = "scripting")]
        command => queue(command, wait),
    }
}

/// Queues a Lua line or a script command for the script tick and waits for its answer.
#[cfg(feature = "scripting")]
fn queue(command: Command, wait: Duration) -> Result<String, String> {
    let ticket = TICKETS.fetch_add(1, Ordering::Relaxed);
    {
        let mut p = pending();
        if p.is_some() {
            return Err("another command is running".into());
        }
        *p = Some(Pending {
            ticket,
            generation: None,
            answer: None,
        });
    }
    let queued = match command {
        Command::Lua(line) => super::script::request_lua(line, ticket),
        Command::Script(command) => super::script::request_script(command, ticket),
        Command::Check => unreachable!("answered without a tick"),
    };
    if let Err(why) = queued {
        *pending() = None;
        return Err(why.text().to_owned());
    }
    let (mut p, _) = ANSWERED
        .wait_timeout_while(pending(), wait, |p| {
            p.as_ref().is_some_and(|p| p.answer.is_none())
        })
        .unwrap_or_else(|e| e.into_inner());
    match p.take() {
        Some(Pending {
            answer: Some(answer),
            ..
        }) => answer,
        _ => Err(format!(
            "no answer from the title within {} s",
            wait.as_secs()
        )),
    }
}

/// The running command was queued in world `generation`. Call it with the world lock held and
/// before the pick is visible to the title thread, so that no answer can come first.
#[cfg(feature = "scripting")]
pub(crate) fn bind(generation: u64) {
    if let Some(p) = pending().as_mut() {
        p.generation = Some(generation);
    }
}

/// Answers the running command. A command gets one answer only.
#[cfg(feature = "scripting")]
pub(crate) fn answer(result: Result<&str, &str>) {
    let mut p = pending();
    if let Some(p) = p
        .as_mut()
        .filter(|p| p.generation.is_some() && p.answer.is_none())
    {
        p.answer = Some(result.map(str::to_owned).map_err(str::to_owned));
        ANSWERED.notify_all();
    }
}

/// Whether the command with `ticket` is queued and its sender still waits for the answer.
#[cfg(feature = "scripting")]
pub(crate) fn waiting_for(ticket: u64) -> bool {
    pending()
        .as_ref()
        .is_some_and(|p| p.ticket == ticket && p.generation.is_some() && p.answer.is_none())
}

/// Answers the command with `ticket`, if it is the running command.
#[cfg(feature = "scripting")]
pub(crate) fn answer_for(ticket: u64, result: Result<&str, &str>) {
    if pending().as_ref().is_some_and(|p| p.ticket == ticket) {
        answer(result);
    }
}

/// The world `old` ended: a command that it took is refused.
#[cfg(feature = "scripting")]
pub(crate) fn expire(old: u64) {
    let mut p = pending();
    if let Some(p) = p
        .as_mut()
        .filter(|p| p.generation.is_some_and(|g| g <= old) && p.answer.is_none())
    {
        p.answer = Some(Err(
            "the player or the world changed before the command ran".into(),
        ));
        ANSWERED.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commands_are_read_with_their_ranges() {
        assert_eq!(parse("check"), Ok(Command::Check));
        assert_eq!(
            parse("lua return 1 + 2"),
            Ok(Command::Lua("return 1 + 2".into()))
        );
        // The chunk is the rest of the text: its own spaces and lines stay.
        assert_eq!(
            parse("  lua\tx  =  1\nprint(x)\n"),
            Ok(Command::Lua("x  =  1\nprint(x)".into()))
        );
        let longest = format!("lua {}", "x".repeat(LINE_LIMIT));
        assert_eq!(parse(&longest), Ok(Command::Lua("x".repeat(LINE_LIMIT))));
    }

    fn script_ok(text: &str) -> ScriptCommand {
        let Ok(Command::Script(c)) = parse(text) else {
            panic!("{text:?}: {:?}", parse(text))
        };
        c
    }

    #[test]
    fn script_verbs_are_read_with_the_content_unchanged() {
        assert_eq!(
            script_ok("script start bench.lua\n-- a\n\nprint(1)  \n"),
            ScriptCommand::Start {
                name: "bench.lua".into(),
                source: "-- a\n\nprint(1)  \n".into(),
                args: Vec::new(),
                others: Others::Keep,
            }
        );
        assert_eq!(
            script_ok("script start f.lua point=3 seconds=12.5\nx = 1"),
            ScriptCommand::Start {
                name: "f.lua".into(),
                source: "x = 1".into(),
                args: vec![("point".into(), "3".into()), ("seconds".into(), "12.5".into())],
                others: Others::Keep,
            }
        );
        assert_eq!(
            script_ok("script reload b.lua\nx = 1"),
            ScriptCommand::Reload {
                name: "b.lua".into(),
                source: "x = 1".into()
            }
        );
        assert_eq!(
            script_ok("script names n.tsv\nmy_ped 0x1\n"),
            ScriptCommand::Names {
                name: "n.tsv".into(),
                source: "my_ped 0x1\n".into()
            }
        );
        assert_eq!(script_ok("script stop"), ScriptCommand::Stop(None));
        assert_eq!(script_ok("script stop a.lua"), ScriptCommand::Stop(Some("a.lua".into())));
        assert_eq!(script_ok("  script   status \n"), ScriptCommand::Status);
        assert_eq!(script_ok("script log"), ScriptCommand::Log(0));
        assert_eq!(script_ok("script log 12"), ScriptCommand::Log(12));
        let longest = format!("script start a.lua\n{}", "x".repeat(SCRIPT_LIMIT));
        assert!(parse(&longest).is_ok());
    }

    #[test]
    fn bad_script_commands_are_refused_with_the_reason() {
        for (line, why) in [
            ("script", "is missing"),
            ("script jump", "unknown verb"),
            ("script start", "name is missing"),
            ("script start a.lua", "content of a.lua is missing"),
            ("script start a.lua\n  \n", "missing or empty"),
            ("script start ../a.lua\nx=1", "not a file name"),
            ("script start a\\b.lua\nx=1", "not a file name"),
            ("script start a.lua b.lua\nx=1", "unexpected \"b.lua\""),
            ("script start a.lua 1x=2\nx=1", "unexpected \"1x=2\""),
            ("script start a.lua k=\nx=1", "unexpected \"k=\""),
            ("script reload a.lua k=1\nx=1", "unexpected \"k=1\""),
            ("script names n.tsv", "content of n.tsv is missing"),
            ("script stop a.lua now", "unexpected \"now\""),
            ("script reload a.lua alone\nx=1", "unexpected \"alone\""),
            ("script stop\nx = 1", "no content"),
            ("script log x", "not a line number"),
        ] {
            let got = parse(line).unwrap_err();
            assert!(got.contains(why), "{line:?}: {got}");
        }
        let long = parse(&format!(
            "script start a.lua\n{}",
            "x".repeat(SCRIPT_LIMIT + 1)
        ))
        .unwrap_err();
        assert!(long.contains("more than the limit"), "{long}");
        let name = parse(&format!("script start {}\nx=1", "n".repeat(NAME_LIMIT + 1))).unwrap_err();
        assert!(name.contains("not a file name"), "{name}");
        assert!(parse("scripts 1").unwrap_err().contains("unknown command"));
    }

    #[test]
    fn a_lua_line_that_is_missing_or_too_long_is_refused() {
        assert!(parse("lua").unwrap_err().contains("missing"));
        assert!(parse("lua   \n ").unwrap_err().contains("missing"));
        let got = parse(&format!("lua {}", "x".repeat(LINE_LIMIT + 1))).unwrap_err();
        assert!(got.contains(&format!("{} bytes", LINE_LIMIT + 1)), "{got}");
        // Another word that begins with the verb is not the verb.
        assert!(parse("luac 1").unwrap_err().contains("unknown command"));
    }

    #[test]
    fn bad_commands_are_refused_with_the_value() {
        for (line, why) in [
            ("", "unknown command"),
            ("jump 1", "unknown command"),
            ("teleport 1 2 3 0", "unknown command \"teleport\""),
            ("check now", "unexpected \"now\""),
        ] {
            let got = parse(line).unwrap_err();
            assert!(got.contains(why), "{line:?}: {got}");
        }
    }

    #[cfg(feature = "scripting")]
    #[test]
    fn a_command_gets_one_answer_and_a_world_change_refuses_it() {
        *pending() = Some(Pending {
            ticket: 1,
            generation: None,
            answer: None,
        });
        answer(Ok("too early")); // not queued yet: no answer
        expire(9);
        assert!(pending().as_ref().unwrap().answer.is_none());
        bind(3);
        answer(Ok("done"));
        answer(Ok("again"));
        expire(3);
        assert_eq!(pending().take().unwrap().answer, Some(Ok("done".into())));
        *pending() = Some(Pending {
            ticket: 2,
            generation: Some(4),
            answer: None,
        });
        expire(4);
        assert!(
            pending()
                .take()
                .unwrap()
                .answer
                .unwrap()
                .unwrap_err()
                .contains("world changed")
        );
        // A Lua line answers only the command that queued it.
        *pending() = Some(Pending {
            ticket: 3,
            generation: Some(5),
            answer: None,
        });
        assert!(waiting_for(3) && !waiting_for(2));
        answer_for(2, Ok("stale"));
        assert!(pending().as_ref().unwrap().answer.is_none());
        answer_for(3, Ok("mine"));
        assert!(!waiting_for(3));
        assert_eq!(pending().take().unwrap().answer, Some(Ok("mine".into())));
    }
}
