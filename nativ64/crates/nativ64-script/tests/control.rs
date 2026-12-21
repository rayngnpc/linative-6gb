//! Behaviour tests for the life cycle of a script file. A stand-in host replaces the title.

use std::time::Duration;

use nativ64_script::{
    Control, EndReason, Host, LOG_LINE_BYTES, LOG_LINES, Limits, Refusal, State, Value,
};

#[derive(Default)]
struct FakeHost {
    time_ms: u64,
    log: Vec<String>,
    ended: Vec<(String, EndReason)>,
    calls: Vec<u64>,
}

impl Host for FakeHost {
    fn call_native(&mut self, id: u64, _args: &[Value]) -> Result<Vec<Value>, Refusal> {
        self.calls.push(id);
        Ok(vec![])
    }
    fn game_time_ms(&self) -> u64 {
        self.time_ms
    }
    fn log(&mut self, line: &str) {
        self.log.push(line.to_string());
    }
    fn script_ended(&mut self, file: &str, reason: EndReason) {
        self.ended.push((file.to_string(), reason));
    }
}

fn control() -> Control {
    Control::new(Limits {
        tick_budget: Duration::from_millis(30),
        ..Limits::default()
    })
}

/// One frame of 20 ms.
fn frame(c: &mut Control, h: &mut FakeHost) {
    h.time_ms += 20;
    c.tick(h);
}

const LOOP: &str = "CreateThread(function() while true do Wait(10) end end)";

#[test]
fn start_runs_the_file_and_status_shows_state_threads_and_cost() {
    let (mut c, mut h) = (control(), FakeHost::default());
    assert_eq!(c.status().state, State::Stopped);
    assert_eq!(c.status().file, None);
    c.start(&mut h, "bench.lua", "CreateThread(function() while true do Wait(10) end end) CreateThread(function() Wait(1000) end)").unwrap();
    for _ in 0..3 {
        frame(&mut c, &mut h);
    }
    let s = c.status();
    assert_eq!(
        (s.file.as_deref(), s.state, s.threads, s.ticks),
        (Some("bench.lua"), State::Running, 2, 3)
    );
    assert!(s.mean <= s.max && s.max > Duration::ZERO, "{s:?}");
    let text = s.to_string();
    assert!(
        text.starts_with("file=bench.lua state=running threads=2 ticks=3 mean_ms="),
        "{text}"
    );
    assert!(!text.contains("last error"), "{text}");
}

#[test]
fn a_start_while_one_runs_replaces_it_and_says_so() {
    let (mut c, mut h) = (control(), FakeHost::default());
    assert_eq!(c.start(&mut h, "a.lua", LOOP).unwrap().replaced, None);
    let started = c.start(&mut h, "b.lua", LOOP).unwrap();
    assert_eq!(started.replaced.as_deref(), Some("a.lua"));
    assert_eq!(h.ended, [("a.lua".to_string(), EndReason::Replace)]);
    assert_eq!(c.status().file.as_deref(), Some("b.lua"));
    // A start after a stop replaces nothing.
    c.stop(&mut h);
    assert_eq!(c.start(&mut h, "c.lua", LOOP).unwrap().replaced, None);
}

#[test]
fn reload_runs_the_changed_source_and_stop_ends_it() {
    let (mut c, mut h) = (control(), FakeHost::default());
    assert!(
        c.reload(&mut h, "a.lua", LOOP)
            .unwrap_err()
            .contains("no script was started")
    );
    c.start(
        &mut h,
        "a.lua",
        "CreateThread(function() Wait(0) print('old') end)",
    )
    .unwrap();
    assert!(
        c.reload(&mut h, "b.lua", LOOP)
            .unwrap_err()
            .contains("a.lua")
    );
    c.reload(
        &mut h,
        "a.lua",
        "CreateThread(function() Wait(0) print('new') end)",
    )
    .unwrap();
    assert_eq!(h.ended, [("a.lua".to_string(), EndReason::Reload)]);
    frame(&mut c, &mut h);
    assert!(
        h.log.contains(&"new".to_string()) && !h.log.contains(&"old".to_string()),
        "{:?}",
        h.log
    );
    // A reload of a stopped script also runs.
    c.start(&mut h, "a.lua", LOOP).unwrap();
    assert_eq!(c.stop(&mut h).as_deref(), Some("a.lua"));
    assert_eq!(c.stop(&mut h), None, "nothing runs: nothing to stop");
    assert_eq!(
        h.ended.last(),
        Some(&("a.lua".to_string(), EndReason::Stop))
    );
    let s = c.status();
    assert_eq!(
        (s.state, s.threads, s.ended),
        (State::Stopped, 0, Some(EndReason::Stop))
    );
    c.reload(&mut h, "a.lua", LOOP).unwrap();
    assert_eq!(c.status().state, State::Running);
}

#[test]
fn a_source_that_does_not_compile_leaves_the_running_script_alone() {
    let (mut c, mut h) = (control(), FakeHost::default());
    let count = "CreateThread(function() while true do print(args.k) Wait(10) end end)";
    c.start_with_args(&mut h, "a.lua", count, &[("k".into(), "old".into())])
        .unwrap();
    let error = c.reload(&mut h, "a.lua", "print('x'").unwrap_err();
    assert!(
        error.contains("a.lua:1:") && error.contains("the running script a.lua continues"),
        "{error}"
    );
    assert!(c.start(&mut h, "b.lua", "x = = 1").is_err());
    assert!(h.ended.is_empty(), "{:?}", h.ended);
    h.log.clear();
    frame(&mut c, &mut h);
    assert_eq!(h.log, ["old"]);
    assert_eq!(c.status().file.as_deref(), Some("a.lua"));
    // Without a running script, the status keeps the error.
    c.stop(&mut h);
    assert!(c.reload(&mut h, "a.lua", "print('x'").is_err());
    assert_eq!(c.status().state, State::Failed);
}

#[test]
fn an_error_in_one_thread_stops_the_whole_script_and_status_keeps_it() {
    let (mut c, mut h) = (control(), FakeHost::default());
    let src = "CreateThread(function() Wait(30)\n error('boom') end)\nCreateThread(function() while true do Wait(10) print('tick') end end)";
    c.start(&mut h, "bad.lua", src).unwrap();
    for _ in 0..4 {
        frame(&mut c, &mut h);
    }
    let s = c.status();
    assert_eq!(
        (s.state, s.threads, s.ended),
        (State::Failed, 0, Some(EndReason::Error))
    );
    let error = s.last_error.clone().unwrap();
    assert!(
        error.contains("bad.lua:2:") && error.contains("boom"),
        "{error}"
    );
    assert!(s.to_string().contains(&format!("last error: {error}")));
    assert_eq!(h.ended, [("bad.lua".to_string(), EndReason::Error)]);
    // The other thread does not print after the stop.
    let printed = h.log.iter().filter(|l| *l == "tick").count();
    for _ in 0..3 {
        frame(&mut c, &mut h);
    }
    assert_eq!(h.log.iter().filter(|l| *l == "tick").count(), printed);
    assert_eq!(h.ended.len(), 1, "one end hook per run");
}

#[test]
fn an_endless_loop_ends_the_script_with_the_limit() {
    let (mut c, mut h) = (control(), FakeHost::default());
    c.start(
        &mut h,
        "loop.lua",
        "CreateThread(function() Wait(0)\n while true do end end)",
    )
    .unwrap();
    frame(&mut c, &mut h);
    let s = c.status();
    assert_eq!((s.state, s.ended), (State::Failed, Some(EndReason::Limit)));
    let error = s.last_error.unwrap();
    assert!(
        error.contains("time limit") && error.contains("loop.lua:2"),
        "{error}"
    );
    assert_eq!(h.ended, [("loop.lua".to_string(), EndReason::Limit)]);
}

#[test]
fn an_error_in_the_main_chunk_is_the_answer_of_the_start() {
    let (mut c, mut h) = (control(), FakeHost::default());
    let err = c
        .start(&mut h, "x.lua", "local a = 1\nerror('early')")
        .unwrap_err();
    assert!(err.contains("x.lua:2:") && err.contains("early"), "{err}");
    let s = c.status();
    assert_eq!((s.state, s.file.as_deref()), (State::Failed, Some("x.lua")));
    assert_eq!(s.last_error.as_deref(), Some(err.as_str()));
    assert_eq!(h.ended, [("x.lua".to_string(), EndReason::Error)]);
    let err = c.start(&mut h, "y.lua", "local = =").unwrap_err();
    assert!(err.contains("y.lua:1:"), "{err}");
}

#[test]
fn a_script_without_threads_is_finished_and_a_player_change_ends_a_running_one() {
    let (mut c, mut h) = (control(), FakeHost::default());
    c.start(&mut h, "once.lua", "x = 1").unwrap();
    let s = c.status();
    assert_eq!(
        (s.state, s.ended),
        (State::Stopped, Some(EndReason::Finished))
    );
    c.player_changed(&mut h);
    assert_eq!(
        h.ended,
        [("once.lua".to_string(), EndReason::Finished)],
        "no second end"
    );
    c.start(&mut h, "a.lua", LOOP).unwrap();
    c.player_changed(&mut h);
    assert_eq!(
        h.ended.last(),
        Some(&("a.lua".to_string(), EndReason::PlayerChange))
    );
    assert_eq!(c.status().state, State::Stopped);
    assert!(
        h.log
            .iter()
            .any(|l| l.contains("a.lua stopped: the player or the world changed"))
    );
}

#[test]
fn print_lines_go_to_a_numbered_bounded_log() {
    let (mut c, mut h) = (control(), FakeHost::default());
    c.start(&mut h, "p.lua", "print('one') print('two\\nthree')\nCreateThread(function() while true do Wait(0) print('x') end end)").unwrap();
    let lines = c.log_since(0);
    let texts: Vec<&str> = lines.iter().map(|(_, t)| t.as_str()).collect();
    assert_eq!(texts, ["one", "two", "three"]);
    let last = lines.last().unwrap().0;
    frame(&mut c, &mut h);
    assert_eq!(c.log_since(last).len(), 1, "only the new line");
    assert!(c.log_since(last)[0].0 > last);
    for _ in 0..LOG_LINES + 20 {
        frame(&mut c, &mut h);
    }
    let all = c.log_since(0);
    assert_eq!(all.len(), LOG_LINES);
    assert!(all.windows(2).all(|w| w[1].0 == w[0].0 + 1));
    assert_eq!(
        c.log_tail(3),
        all[LOG_LINES - 3..],
        "the tail is the newest lines in order"
    );
    assert_eq!(c.log_tail(LOG_LINES + 1).len(), LOG_LINES);
    // A long line is cut.
    c.start(
        &mut h,
        "q.lua",
        &format!("print(string.rep('y', {}))", LOG_LINE_BYTES * 3),
    )
    .unwrap();
    assert_eq!(c.log_since(0).last().unwrap().1.len(), LOG_LINE_BYTES);
}

#[test]
fn a_script_cannot_reach_files_processes_or_the_network() {
    let (mut c, mut h) = (control(), FakeHost::default());
    c.start(&mut h, "s.lua", "r = {io = io, os = os, require = require, dofile = dofile, loadfile = loadfile, package = package, debug = debug, socket = socket}\nfor k, v in pairs(r) do print(k, v) end").unwrap();
    assert!(c.log_since(0).is_empty(), "{:?}", c.log_since(0));
}

#[test]
fn lua_lines_still_run_threads_without_a_script_file() {
    let (mut c, mut h) = (control(), FakeHost::default());
    assert_eq!(
        c.eval(
            &mut h,
            "done = false CreateThread(function() Wait(20) done = true end)"
        ),
        Ok(String::new())
    );
    frame(&mut c, &mut h);
    frame(&mut c, &mut h);
    assert_eq!(c.eval(&mut h, "done"), Ok("true".into()));
    assert_eq!(c.status().ticks, 0, "no script: no cost recorded");
}

/// A host that can be off the host context.
#[derive(Default)]
struct SplitHost {
    time_ms: u64,
    off_host: bool,
    log: Vec<String>,
    undone: u32,
}

impl Host for SplitHost {
    fn call_native(&mut self, _id: u64, _args: &[Value]) -> Result<Vec<Value>, Refusal> {
        Ok(vec![])
    }
    fn game_time_ms(&self) -> u64 {
        self.time_ms
    }
    fn log(&mut self, line: &str) {
        self.log.push(line.to_string());
    }
    fn call_own(
        &mut self,
        name: &str,
        _args: &[Value],
        undo: &mut Vec<nativ64_script::Undo>,
    ) -> Result<Vec<Value>, Refusal> {
        match name {
            "change" => undo.push(nativ64_script::Undo::call(
                "a change",
                nativ64_script::Call::new("back", vec![]),
            )),
            _ => self.undone += 1,
        }
        Ok(vec![])
    }
    fn on_host(&self) -> bool {
        !self.off_host
    }
}

#[test]
fn the_undo_list_runs_only_in_the_host_context() {
    let (mut c, mut h) = (control(), SplitHost::default());
    c.define_own("change");
    c.start(&mut h, "u.lua", &format!("change() {LOOP}"))
        .unwrap();
    c.stop(&mut h);
    h.off_host = true;
    c.tick(&mut h);
    c.tick(&mut h);
    assert_eq!(h.undone, 0, "not off the host context");
    h.off_host = false;
    c.resume_host(&mut h);
    assert_eq!(h.undone, 1);
    c.tick(&mut h);
    assert_eq!(h.undone, 1, "once");
}
