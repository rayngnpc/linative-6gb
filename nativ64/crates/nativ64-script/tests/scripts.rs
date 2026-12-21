//! Behaviour tests for several scripts at the same time. A stand-in host replaces the title.

use std::time::Duration;

use nativ64_script::{Call, EndReason, Host, Limits, Others, Refusal, Scripts, State, Undo, Value};

#[derive(Default)]
struct FakeHost {
    time_ms: u64,
    log: Vec<String>,
    ended: Vec<(String, EndReason)>,
    /// The calls of own functions: the name and the first argument.
    calls: Vec<(String, Value)>,
    off_host: bool,
    released: Vec<&'static str>,
}

impl Host for FakeHost {
    fn call_native(&mut self, _: u64, _: &[Value]) -> Result<Vec<Value>, Refusal> {
        Ok(vec![])
    }
    fn game_time_ms(&self) -> u64 {
        self.time_ms
    }
    fn log(&mut self, line: &str) {
        self.log.push(line.to_string());
    }
    fn on_host(&self) -> bool {
        !self.off_host
    }
    fn script_ended(&mut self, file: &str, reason: EndReason) {
        self.ended.push((file.to_string(), reason));
    }
    fn released(&mut self, what: &'static str) {
        self.released.push(what);
    }
    fn own_holds(&self, name: &str) -> Option<&'static str> {
        match name {
            "sky" => Some("weather"),
            "view" => Some("camera"),
            _ => None,
        }
    }
    fn call_own(
        &mut self,
        name: &str,
        args: &[Value],
        undo: &mut Vec<Undo>,
    ) -> Result<Vec<Value>, Refusal> {
        let first = args.first().cloned().unwrap_or(Value::Nil);
        self.calls.push((name.to_string(), first.clone()));
        if first == Value::Int(-1) {
            return Err(Refusal {
                reason: "not available".into(),
            });
        }
        if first != Value::Int(0) {
            undo.push(Undo::call(name, Call::new(name, vec![Value::Int(0)])).key(name));
        }
        Ok(vec![])
    }
}

fn scripts() -> Scripts {
    let mut s = Scripts::new(Limits {
        tick_budget: Duration::from_millis(40),
        ..Limits::default()
    });
    for name in ["sky", "view", "note"] {
        s.define_own(name);
    }
    s
}

const LOOP: &str = "CreateThread(function() while true do Wait(10) end end)";

fn start(
    s: &mut Scripts,
    h: &mut FakeHost,
    file: &str,
    source: &str,
) -> Result<Vec<String>, String> {
    s.start(h, file, source, &[], &Others::Keep)
}

fn frame(s: &mut Scripts, h: &mut FakeHost) {
    h.time_ms += 20;
    s.tick(h);
}

fn files(s: &Scripts) -> Vec<(String, State)> {
    s.status()
        .into_iter()
        .map(|st| (st.file.unwrap_or_default(), st.state))
        .collect()
}

#[test]
fn two_files_run_together_and_the_same_file_replaces_itself() {
    let (mut s, mut h) = (scripts(), FakeHost::default());
    assert_eq!(start(&mut s, &mut h, "a.lua", LOOP), Ok(vec![]));
    assert_eq!(start(&mut s, &mut h, "b.lua", LOOP), Ok(vec![]));
    frame(&mut s, &mut h);
    assert_eq!(
        files(&s),
        [
            ("b.lua".into(), State::Running),
            ("a.lua".into(), State::Running)
        ]
    );
    assert!(s.status().iter().all(|st| st.ticks == 1 && st.threads == 1));
    assert_eq!(
        start(&mut s, &mut h, "a.lua", LOOP),
        Ok(vec!["a.lua".into()])
    );
    assert_eq!(
        files(&s),
        [
            ("a.lua".into(), State::Running),
            ("b.lua".into(), State::Running)
        ]
    );
    assert_eq!(h.ended, [("a.lua".to_string(), EndReason::Replace)]);
    assert_eq!(s.runs(), 3);
}

#[test]
fn a_call_that_failed_without_a_change_takes_nothing() {
    let (mut s, mut h) = (scripts(), FakeHost::default());
    start(&mut s, &mut h, "a.lua", &format!("assert(not pcall(sky, -1)) {LOOP}")).unwrap();
    assert_eq!(start(&mut s, &mut h, "b.lua", &format!("sky(2) {LOOP}")), Ok(vec![]));
    let refused = start(&mut s, &mut h, "c.lua", &format!("sky(3) {LOOP}")).unwrap_err();
    assert!(refused.contains("b.lua holds the weather"), "{refused}");
}

#[test]
fn stop_ends_one_script_and_undoes_only_its_changes() {
    let (mut s, mut h) = (scripts(), FakeHost::default());
    start(&mut s, &mut h, "a.lua", &format!("sky(1) {LOOP}")).unwrap();
    start(&mut s, &mut h, "b.lua", &format!("view(1) {LOOP}")).unwrap();
    h.calls.clear();
    assert_eq!(s.stop(&mut h, Some("a.lua")), ["a.lua"]);
    frame(&mut s, &mut h);
    assert_eq!(h.calls, [("sky".to_string(), Value::Int(0))]);
    assert_eq!(h.ended, [("a.lua".to_string(), EndReason::Stop)]);
    assert_eq!(files(&s), [("b.lua".into(), State::Running)]);
    assert_eq!(s.stop(&mut h, Some("a.lua")), Vec::<String>::new());
    assert_eq!(s.stop(&mut h, None), ["b.lua"]);
}

#[test]
fn one_script_at_a_time_holds_a_thing_until_its_undo_ran() {
    let (mut s, mut h) = (scripts(), FakeHost::default());
    start(&mut s, &mut h, "a.lua", &format!("sky(1) {LOOP}")).unwrap();
    let refused = start(&mut s, &mut h, "b.lua", &format!("note(1) sky(2) {LOOP}")).unwrap_err();
    assert!(
        refused.contains("a.lua holds the weather: stop it first"),
        "{refused}"
    );
    assert!(!h.calls.contains(&("sky".to_string(), Value::Int(2))));
    assert!(
        files(&s).contains(&("a.lua".into(), State::Running)),
        "{:?}",
        files(&s)
    );

    // The end of a.lua outside the host context leaves its undo open: it still holds the weather.
    h.off_host = true;
    s.stop(&mut h, Some("a.lua"));
    start(
        &mut s,
        &mut h,
        "c.lua",
        "CreateThread(function() Wait(30) sky(3) while true do Wait(10) end end)",
    )
    .unwrap();
    h.off_host = false;
    for _ in 0..4 {
        frame(&mut s, &mut h);
    }
    assert!(
        h.calls.contains(&("sky".to_string(), Value::Int(3))),
        "{:?}",
        h.calls
    );
    assert_eq!(files(&s)[0], ("c.lua".into(), State::Running));
}

#[test]
fn an_error_in_one_script_leaves_the_other_running() {
    let (mut s, mut h) = (scripts(), FakeHost::default());
    start(&mut s, &mut h, "a.lua", LOOP).unwrap();
    start(
        &mut s,
        &mut h,
        "b.lua",
        "CreateThread(function() Wait(10) error('boom') end)",
    )
    .unwrap();
    for _ in 0..3 {
        frame(&mut s, &mut h);
    }
    let all = s.status();
    assert_eq!(
        (all[0].file.as_deref(), all[0].state),
        (Some("b.lua"), State::Failed)
    );
    assert!(all[0].last_error.as_ref().unwrap().contains("boom"));
    assert_eq!(
        (all[1].file.as_deref(), all[1].state, all[1].ticks),
        (Some("a.lua"), State::Running, 3)
    );
}

#[test]
fn a_start_that_does_not_compile_ends_nothing() {
    let (mut s, mut h) = (scripts(), FakeHost::default());
    start(&mut s, &mut h, "a.lua", LOOP).unwrap();
    for others in [
        Others::Keep,
        Others::Alone,
        Others::End(vec!["a.lua".into()]),
    ] {
        let e = s
            .start(&mut h, "b.lua", "x = = 1", &[], &others)
            .unwrap_err();
        assert!(e.contains("b.lua:1"), "{e}");
    }
    assert_eq!(files(&s), [("a.lua".into(), State::Running)]);
    assert!(h.ended.is_empty());
    // A refused start does not make a later start wait for a script that runs alone.
    assert_eq!(start(&mut s, &mut h, "c.lua", LOOP), Ok(vec![]));
}

#[test]
fn a_start_can_end_named_scripts_or_run_alone() {
    let (mut s, mut h) = (scripts(), FakeHost::default());
    for file in ["a.lua", "b.lua", "c.lua"] {
        start(&mut s, &mut h, file, LOOP).unwrap();
    }
    let end = Others::End(vec!["a.lua".into()]);
    assert_eq!(
        s.start(&mut h, "d.lua", LOOP, &[], &end),
        Ok(vec!["a.lua".into()])
    );
    let mut ended = s
        .start(&mut h, "bench.lua", LOOP, &[], &Others::Alone)
        .unwrap();
    ended.sort();
    assert_eq!(ended, ["b.lua", "c.lua", "d.lua"]);
    let refused = start(&mut s, &mut h, "a.lua", LOOP).unwrap_err();
    assert_eq!(refused, "bench.lua runs alone: stop it first");
    // A restart of the same file from F10 or a watch keeps it alone.
    assert_eq!(start(&mut s, &mut h, "bench.lua", LOOP), Ok(vec!["bench.lua".into()]));
    let refused = start(&mut s, &mut h, "a.lua", LOOP).unwrap_err();
    assert_eq!(refused, "bench.lua runs alone: stop it first");
    s.stop(&mut h, Some("bench.lua"));
    assert_eq!(start(&mut s, &mut h, "a.lua", LOOP), Ok(vec![]));
}

#[test]
fn the_number_of_scripts_has_a_limit() {
    let mut s = Scripts::new(Limits {
        scripts: 2,
        ..Limits::default()
    });
    let mut h = FakeHost::default();
    start(&mut s, &mut h, "a.lua", LOOP).unwrap();
    start(&mut s, &mut h, "b.lua", LOOP).unwrap();
    assert_eq!(
        start(&mut s, &mut h, "c.lua", LOOP).unwrap_err(),
        "2 scripts run: stop one first"
    );
    s.stop(&mut h, Some("a.lua"));
    assert_eq!(start(&mut s, &mut h, "c.lua", LOOP), Ok(vec![]));
    assert_eq!(s.status().len(), 2);
}

#[test]
fn the_scripts_share_the_time_budget() {
    let (mut s, mut h) = (scripts(), FakeHost::default());
    start(&mut s, &mut h, "a.lua", LOOP).unwrap();
    start(
        &mut s,
        &mut h,
        "b.lua",
        "CreateThread(function() Wait(10) while true do end end)",
    )
    .unwrap();
    frame(&mut s, &mut h);
    let all = s.status();
    let error = all[0].last_error.as_ref().unwrap();
    assert!(error.contains("more than 20 ms in one tick"), "{error}");
    assert_eq!(all[1].state, State::Running);
}

#[test]
fn the_log_names_the_file_while_several_scripts_run() {
    let (mut s, mut h) = (scripts(), FakeHost::default());
    start(&mut s, &mut h, "a.lua", &format!("print('one') {LOOP}")).unwrap();
    start(&mut s, &mut h, "b.lua", &format!("print('two') {LOOP}")).unwrap();
    let lines: Vec<_> = s.log_since(0).into_iter().map(|(_, l)| l).collect();
    assert_eq!(lines, ["one", "b.lua: two"]);
}

#[test]
fn a_world_change_ends_every_script() {
    let (mut s, mut h) = (scripts(), FakeHost::default());
    start(&mut s, &mut h, "a.lua", LOOP).unwrap();
    start(&mut s, &mut h, "b.lua", LOOP).unwrap();
    s.player_changed(&mut h);
    assert!(
        h.ended
            .iter()
            .all(|(_, reason)| *reason == EndReason::PlayerChange)
    );
    assert_eq!(h.ended.len(), 2);
}

#[test]
fn reload_finds_its_file_among_several() {
    let (mut s, mut h) = (scripts(), FakeHost::default());
    start(&mut s, &mut h, "a.lua", LOOP).unwrap();
    start(&mut s, &mut h, "b.lua", LOOP).unwrap();
    s.reload(&mut h, "a.lua", LOOP).unwrap();
    assert_eq!(h.ended.len(), 1);
    assert_eq!(h.ended[0].0, "a.lua");
    assert_eq!(
        files(&s),
        [
            ("a.lua".into(), State::Running),
            ("b.lua".into(), State::Running)
        ]
    );
    assert!(s.reload(&mut h, "x.lua", LOOP).is_err());
}

#[test]
fn a_lua_line_runs_in_the_script_that_started_last() {
    let (mut s, mut h) = (scripts(), FakeHost::default());
    start(&mut s, &mut h, "a.lua", &format!("who = 'a' {LOOP}")).unwrap();
    start(&mut s, &mut h, "b.lua", &format!("who = 'b' {LOOP}")).unwrap();
    assert_eq!(s.eval(&mut h, "who"), Ok("b".to_string()));
}

#[test]
fn a_script_can_hold_what_another_one_released_in_the_same_tick() {
    let (mut s, mut h) = (scripts(), FakeHost::default());
    start(
        &mut s,
        &mut h,
        "a.lua",
        "sky(1) CreateThread(function() Wait(10) end)",
    )
    .unwrap();
    start(
        &mut s,
        &mut h,
        "b.lua",
        "CreateThread(function() Wait(10) sky(2) while true do Wait(10) end end)",
    )
    .unwrap();
    frame(&mut s, &mut h);
    assert_eq!(h.released, ["weather"]);
    assert_eq!(
        h.calls,
        [1, 0, 2].map(|n| ("sky".to_string(), Value::Int(n)))
    );
    assert_eq!(files(&s), [("b.lua".into(), State::Running)]);
}

#[test]
fn a_console_line_holds_as_the_console_and_a_stop_undoes_it() {
    let (mut s, mut h) = (scripts(), FakeHost::default());
    start(&mut s, &mut h, "a.lua", LOOP).unwrap();
    start(&mut s, &mut h, "b.lua", LOOP).unwrap();
    s.stop(&mut h, Some("b.lua"));
    frame(&mut s, &mut h);
    s.eval(&mut h, "sky(1)").unwrap();
    let refused = start(&mut s, &mut h, "c.lua", LOOP).and_then(|_| s.eval(&mut h, "sky(2)"));
    // c.lua took the state of b.lua: its start undid the line.
    assert!(refused.is_ok(), "{refused:?}");
    s.stop(&mut h, Some("c.lua"));
    frame(&mut s, &mut h);
    s.eval(&mut h, "sky(1)").unwrap();
    s.stop(&mut h, Some("c.lua"));
    frame(&mut s, &mut h);
    assert_eq!(h.released, ["weather"; 3]);
}

#[test]
fn many_threads_stop_at_the_time_limit() {
    let mut s = Scripts::new(Limits::default());
    let mut h = FakeHost::default();
    let source = "for i = 1, 20 do CreateThread(function() for j = 1, 2000 do CreateThread(function() while true do Wait(0) end end) end end) end";
    let _ = start(&mut s, &mut h, "a.lua", source);
    for _ in 0..50 {
        frame(&mut s, &mut h);
    }
    let st = &s.status()[0];
    assert_eq!(st.state, State::Failed);
    assert!(
        st.last_error.as_ref().unwrap().contains("time limit"),
        "{st:?}"
    );
}

#[test]
fn an_error_text_is_cut() {
    let (mut s, mut h) = (scripts(), FakeHost::default());
    let e = start(
        &mut s,
        &mut h,
        "a.lua",
        "error(string.rep('x', 1000000), 0)",
    )
    .unwrap_err();
    assert!(e.len() < 5000, "{}", e.len());
    assert!(h.log.iter().all(|l| l.len() < 5000));
}
