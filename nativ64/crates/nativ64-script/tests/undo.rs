//! Behaviour tests for the undo list: each way a script ends, times each kind of change.
//! A stand-in host replaces the title. Its own functions record each call and give an undo
//! entry of the same shape as the title's.

use std::collections::HashSet;
use std::time::Duration;

use nativ64_script::{Call, Control, EndReason, Host, Limits, Need, Refusal, State, Undo, Value};

/// An entity of the stand-in world.
const ENTITY: [u64; 2] = [0x11, 0x22];
/// The camera handle that `cam_create` gives.
const CAM: i64 = 5;

/// Stand-in for the title. `events` holds the calls of own functions and the log lines, in order.
struct FakeHost {
    time_ms: u64,
    events: Vec<String>,
    /// The host context now (the title: the elected script thread).
    owner: i64,
    player: bool,
    entities: HashSet<[u64; 2]>,
    weather: String,
}

impl Default for FakeHost {
    fn default() -> Self {
        FakeHost {
            time_ms: 0,
            events: Vec::new(),
            owner: 1,
            player: true,
            entities: HashSet::from([ENTITY]),
            weather: "sunny".into(),
        }
    }
}

fn text(v: &Value) -> String {
    match v {
        Value::Bool(b) => b.to_string(),
        Value::Int(i) => i.to_string(),
        Value::Str(s) => s.clone(),
        Value::Entity(_) => "E".into(),
        other => format!("{other:?}"),
    }
}

impl Host for FakeHost {
    fn call_native(&mut self, id: u64, _args: &[Value]) -> Result<Vec<Value>, Refusal> {
        self.events.push(format!("native {id}"));
        Ok(vec![])
    }
    fn game_time_ms(&self) -> u64 {
        self.time_ms
    }
    fn log(&mut self, line: &str) {
        self.events.push(format!("log {line}"));
    }
    fn call_own(
        &mut self,
        name: &str,
        args: &[Value],
        undo: &mut Vec<Undo>,
    ) -> Result<Vec<Value>, Refusal> {
        let call = format!(
            "{name}({})",
            args.iter().map(text).collect::<Vec<_>>().join(",")
        );
        self.events.push(call.clone());
        let on = |i: usize| args.get(i) == Some(&Value::Bool(true));
        match name {
            "cam_create" => {
                undo.push(
                    Undo::call(
                        "camera",
                        Call::new("cam_destroy", vec![Value::Int(CAM), Value::Bool(false)]),
                    )
                    .owned_by(self.owner)
                    .or_else(Call::new(
                        "cam_destroy",
                        vec![Value::Int(CAM), Value::Bool(true)],
                    ))
                    .key(format!("cam:{CAM}")),
                );
                return Ok(vec![Value::Int(CAM)]);
            }
            "cam_render" if on(0) => undo.push(
                Undo::call(
                    "rendering",
                    Call::new("cam_render", vec![Value::Bool(false)]),
                )
                .owned_by(self.owner)
                .key("render"),
            ),
            "focus_at" => {
                undo.push(Undo::call("focus", Call::new("focus_clear", vec![])).key("focus"))
            }
            "weather" => {
                let old = std::mem::replace(&mut self.weather, text(&args[0]));
                undo.push(
                    Undo::call("weather", Call::new("weather", vec![Value::Str(old)]))
                        .key("weather"),
                );
            }
            "freeze" if on(1) => {
                let Value::Entity(e) = args[0] else {
                    unreachable!()
                };
                undo.push(
                    Undo::call(
                        "frozen entity",
                        Call::new("freeze", vec![args[0].clone(), Value::Bool(false)]),
                    )
                    .needs(Need::Entity(e))
                    .key("freeze"),
                );
            }
            "control" if !on(0) => undo.push(
                Undo::call(
                    "player control",
                    Call::new("control", vec![Value::Bool(true)]),
                )
                .needs(Need::Player)
                .key("control"),
            ),
            "session" => undo.push(
                Undo::call("old place", Call::new("mark", vec![]))
                    .of_session()
                    .key("place"),
            ),
            "entity" => return Ok(vec![Value::Entity(ENTITY)]),
            "refuse" => {
                return Err(Refusal {
                    reason: "refused on purpose".into(),
                });
            }
            "boom" => panic!("own function panic test"),
            "undo_fails" => {
                undo.push(Undo::call("a failing undo", Call::new("refuse", vec![])));
                undo.push(Undo::call("a panicking undo", Call::new("boom", vec![])));
            }
            _ => {}
        }
        Ok(vec![])
    }
    fn has(&mut self, need: &Need) -> bool {
        match need {
            Need::Nothing => true,
            Need::Player => self.player,
            Need::Entity(e) => self.entities.contains(e),
        }
    }
    fn owner(&self) -> Option<i64> {
        Some(self.owner)
    }
}

const OWN: &[&str] = &[
    "cam_create",
    "cam_render",
    "focus_at",
    "weather",
    "freeze",
    "control",
    "mark",
    "refuse",
    "boom",
    "undo_fails",
    "session",
    "entity",
];

fn control() -> Control {
    let mut c = Control::new(Limits {
        tick_budget: Duration::from_millis(30),
        ..Limits::default()
    });
    for name in OWN {
        c.define_own(name);
    }
    c
}

/// One frame of 20 ms.
fn frame(c: &mut Control, h: &mut FakeHost) {
    h.time_ms += 20;
    c.tick(h);
}

/// Each kind of change: the Lua code that makes it, and the calls that undo it.
const KINDS: &[(&str, &str, &[&str])] = &[
    ("camera", "cam_create()", &["cam_destroy(5,false)"]),
    ("rendering", "cam_render(true)", &["cam_render(false)"]),
    ("focus", "focus_at()", &["focus_clear()"]),
    ("weather", "weather('rain')", &["weather(sunny)"]),
    (
        "frozen entity",
        "freeze(entity(), true)",
        &["freeze(E,false)"],
    ),
    ("player control", "control(false)", &["control(true)"]),
    ("defer", "defer(function() mark() end)", &["mark()"]),
];

/// The ways a script ends.
#[derive(Debug, Clone, Copy)]
enum End {
    Stop,
    Reload,
    Replace,
    Error,
    Limit,
    Finished,
    PlayerChange,
}

const ENDS: &[End] = &[
    End::Stop,
    End::Reload,
    End::Replace,
    End::Error,
    End::Limit,
    End::Finished,
    End::PlayerChange,
];

/// The body of the script's thread for `end`.
fn body(end: End) -> &'static str {
    match end {
        End::Error => "Wait(10) error('boom')",
        End::Limit => "Wait(10) while true do end",
        End::Finished => "Wait(10)",
        _ => "while true do Wait(10) end",
    }
}

/// The calls of own functions in `events`.
fn own_calls(events: &[String]) -> Vec<String> {
    events
        .iter()
        .filter(|e| !e.starts_with("log ") && !e.starts_with("native ") && *e != "entity()")
        .cloned()
        .collect()
}

/// The calls of own functions from the event `from` on.
fn calls(h: &FakeHost, from: usize) -> Vec<String> {
    own_calls(&h.events[from..])
}

/// `entity()` gives the stand-in's entity.
fn source(change: &str, end: End) -> String {
    format!("{change}\nCreateThread(function() {} end)", body(end))
}

#[test]
fn every_end_undoes_every_kind_of_change_once_at_the_next_tick() {
    for &(kind, change, undo) in KINDS {
        for &end in ENDS {
            let what = format!("{kind} / {end:?}");
            let (mut c, mut h) = (control(), FakeHost::default());
            c.start(&mut h, "a.lua", &source(change, end))
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(c.status().undo, 1, "{what}: one entry at the change");
            let mark = h.events.len();
            match end {
                End::Stop => {
                    assert_eq!(c.stop(&mut h), Some("a.lua".into()));
                }
                End::Reload => {
                    c.reload(&mut h, "a.lua", "print('new')").unwrap();
                }
                End::Replace => {
                    c.start(&mut h, "b.lua", "print('new')").unwrap();
                }
                End::Error | End::Limit | End::Finished => frame(&mut c, &mut h),
                End::PlayerChange => c.player_changed(&mut h),
            }
            let reason = c.status().ended;
            match end {
                End::Reload | End::Replace => {
                    // The old script is undone before the new one starts.
                    let new = h
                        .events
                        .iter()
                        .position(|e| e == "log new")
                        .unwrap_or_else(|| panic!("{what}: {:?}", h.events));
                    assert_eq!(own_calls(&h.events[mark..new]), undo, "{what}");
                }
                _ => {
                    assert!(
                        calls(&h, mark).is_empty(),
                        "{what}: the undo waits for the next tick: {:?}",
                        calls(&h, mark)
                    );
                    frame(&mut c, &mut h);
                    assert_eq!(calls(&h, mark), undo, "{what}");
                }
            }
            let expected = match end {
                End::Stop => EndReason::Stop,
                End::Reload | End::Finished => EndReason::Finished,
                End::Replace => EndReason::Finished,
                End::Error => EndReason::Error,
                End::Limit => EndReason::Limit,
                End::PlayerChange => EndReason::PlayerChange,
            };
            // A reload or a replace starts a script that finishes at once.
            assert_eq!(reason, Some(expected), "{what}");
            assert_eq!(c.status().undo, 0, "{what}");
            let n = h.events.len();
            for _ in 0..3 {
                frame(&mut c, &mut h);
            }
            assert_eq!(
                calls(&h, n),
                Vec::<String>::new(),
                "{what}: each entry runs once"
            );
        }
    }
}

#[test]
fn the_entries_run_in_reverse_order_and_one_failure_does_not_stop_the_rest() {
    let (mut c, mut h) = (control(), FakeHost::default());
    let changes: Vec<&str> = KINDS.iter().map(|k| k.1).collect();
    let src = format!(
        "{}\nundo_fails()\ndefer(function() error('late') end)\ndefer(function() Wait(0) end)\n{}\nCreateThread(function() while true do Wait(10) end end)",
        changes[..3].join("\n"),
        changes[3..].join("\n")
    );
    c.start(&mut h, "all.lua", &src).unwrap();
    c.stop(&mut h);
    let mark = h.events.len();
    frame(&mut c, &mut h);
    let mut expected: Vec<&str> = KINDS[3..]
        .iter()
        .rev()
        .flat_map(|k| k.2.iter().copied())
        .collect();
    expected.extend(["boom()", "refuse()"]);
    expected.extend(KINDS[..3].iter().rev().flat_map(|k| k.2.iter().copied()));
    assert_eq!(calls(&h, mark), expected);
    let logs: Vec<&String> = h.events[mark..]
        .iter()
        .filter(|e| e.starts_with("log undo"))
        .collect();
    assert!(
        logs.iter()
            .any(|l| l.contains("a deferred function: failed")
                && l.contains("all.lua")
                && l.contains("late")),
        "{logs:?}"
    );
    assert!(
        logs.iter()
            .any(|l| l.contains("a deferred function: failed") && l.contains("yield")),
        "{logs:?}"
    );
    assert!(
        logs.iter()
            .any(|l| l.contains("a failing undo: failed: refused on purpose")),
        "{logs:?}"
    );
    assert!(
        logs.iter().any(
            |l| l.contains("a panicking undo: failed") && l.contains("own function panic test")
        ),
        "{logs:?}"
    );
    assert_eq!(
        logs.last().unwrap().as_str(),
        "log undo: 7 ran, 0 dropped, 4 failed"
    );
}

#[test]
fn entries_that_need_the_player_or_an_entity_are_dropped_when_it_is_gone() {
    let (mut c, mut h) = (control(), FakeHost::default());
    let src = "freeze(entity(), true)\ncontrol(false)\nfocus_at()\ndefer(function() mark() end, 'player')\ndefer(function() mark() end, entity())\nCreateThread(function() while true do Wait(10) end end)";
    c.start(&mut h, "p.lua", src).unwrap();
    h.player = false;
    h.entities.clear();
    c.player_changed(&mut h);
    let mark = h.events.len();
    frame(&mut c, &mut h);
    assert_eq!(
        calls(&h, mark),
        ["focus_clear()"],
        "only the global entry runs"
    );
    let logs: Vec<&String> = h.events[mark..]
        .iter()
        .filter(|e| e.starts_with("log undo"))
        .collect();
    assert!(
        logs.iter()
            .any(|l| l.contains("undo frozen entity: dropped, entity(0x11:0x22) is gone")),
        "{logs:?}"
    );
    assert!(
        logs.iter()
            .any(|l| l.contains("undo player control: dropped, the player is gone")),
        "{logs:?}"
    );
    assert!(
        logs.iter()
            .filter(|l| l.contains("undo a deferred function: dropped"))
            .count()
            == 2,
        "{logs:?}"
    );
    assert_eq!(
        logs.last().unwrap().as_str(),
        "log undo: 1 ran, 4 dropped, 0 failed"
    );
    // A bad need is an error of the script.
    let (mut c, mut h) = (control(), FakeHost::default());
    let err = c
        .start(&mut h, "n.lua", "defer(function() end, 5)")
        .unwrap_err();
    assert!(err.contains("need"), "{err}");
}

#[test]
fn a_new_host_context_ends_the_script_and_undoes_what_it_still_can() {
    let (mut c, mut h) = (control(), FakeHost::default());
    let src = "cam_create()\ncam_render(true)\nfocus_at()\nCreateThread(function() while true do Wait(10) end end)";
    c.start(&mut h, "h.lua", src).unwrap();
    frame(&mut c, &mut h);
    assert_eq!(c.status().state, State::Running);
    h.owner = 2;
    let mark = h.events.len();
    frame(&mut c, &mut h);
    let s = c.status();
    assert_eq!(
        (s.state, s.ended, s.threads, s.undo),
        (State::Failed, Some(EndReason::HostChange), 0, 0)
    );
    assert!(
        s.last_error
            .as_deref()
            .unwrap()
            .contains("host context changed from 1 to 2"),
        "{s:?}"
    );
    // The focus is global, the camera has a fallback, the rendering belongs to context 1 only.
    assert_eq!(calls(&h, mark), ["focus_clear()", "cam_destroy(5,true)"]);
    let logs: Vec<&String> = h.events[mark..]
        .iter()
        .filter(|e| e.starts_with("log "))
        .collect();
    assert!(
        logs.iter().any(|l| l.contains(
            "undo rendering: lost, it belongs to host context 1 and the context is now 2"
        )),
        "{logs:?}"
    );
    assert!(
        logs.iter()
            .any(|l| l.contains("undo camera: host context 1 is gone (now 2), the fallback runs")),
        "{logs:?}"
    );
    assert!(s.to_string().contains("ended=host-change"), "{s}");
}

#[test]
fn a_new_host_context_without_owned_entries_changes_nothing() {
    let (mut c, mut h) = (control(), FakeHost::default());
    c.start(
        &mut h,
        "g.lua",
        "focus_at()\nCreateThread(function() while true do Wait(10) end end)",
    )
    .unwrap();
    h.owner = 2;
    frame(&mut c, &mut h);
    assert_eq!((c.status().state, c.status().undo), (State::Running, 1));
}

#[test]
fn the_first_entry_of_a_key_keeps_the_value_from_before_the_script() {
    let (mut c, mut h) = (control(), FakeHost::default());
    c.start(&mut h, "w.lua", "weather('rain') weather('fog') focus_at() focus_at()\nCreateThread(function() while true do Wait(10) end end)").unwrap();
    assert_eq!(c.status().undo, 2);
    c.stop(&mut h);
    let mark = h.events.len();
    frame(&mut c, &mut h);
    assert_eq!(calls(&h, mark), ["focus_clear()", "weather(sunny)"]);
}

#[test]
fn a_raw_native_gets_no_undo_entry() {
    let (mut c, mut h) = (control(), FakeHost::default());
    c.start(
        &mut h,
        "r.lua",
        "native(42, true)\nCreateThread(function() while true do Wait(10) end end)",
    )
    .unwrap();
    assert_eq!(c.status().undo, 0);
    c.stop(&mut h);
    let mark = h.events.len();
    frame(&mut c, &mut h);
    assert!(h.events[mark..].is_empty(), "{:?}", &h.events[mark..]);
}

#[test]
fn the_undo_list_is_bounded_and_a_change_without_room_does_not_run() {
    let mut c = Control::new(Limits {
        tick_budget: Duration::from_millis(30),
        undo_entries: 3,
        ..Limits::default()
    });
    c.define_own("focus_at");
    let mut h = FakeHost::default();
    let err = c
        .start(
            &mut h,
            "f.lua",
            "for i = 1, 10 do defer(function() end) end",
        )
        .unwrap_err();
    assert!(err.contains("undo list is full: 3 entries"), "{err}");
    let mark = h.events.len();
    c.tick(&mut h);
    assert_eq!(c.status().undo, 0);
    let err = c
        .start(
            &mut h,
            "g.lua",
            "for i = 1, 3 do defer(function() end) end focus_at()",
        )
        .unwrap_err();
    assert!(err.contains("focus_at: the undo list is full"), "{err}");
    assert!(
        !h.events[mark..].iter().any(|e| e.starts_with("focus_at")),
        "the change did not run"
    );
}

#[test]
fn lua_lines_register_entries_that_a_stop_without_a_script_undoes() {
    let (mut c, mut h) = (control(), FakeHost::default());
    c.eval(&mut h, "focus_at()").unwrap();
    assert_eq!(c.status().undo, 1);
    assert!(c.status().to_string().contains(" undo=1"));
    frame(&mut c, &mut h);
    assert_eq!(c.status().undo, 1, "no end, no undo");
    assert_eq!(c.stop(&mut h), None);
    let mark = h.events.len();
    frame(&mut c, &mut h);
    assert_eq!(calls(&h, mark), ["focus_clear()"]);
}

#[test]
fn an_own_function_gives_its_results_and_errors_with_its_name() {
    let (mut c, mut h) = (control(), FakeHost::default());
    assert_eq!(c.eval(&mut h, "cam_create()"), Ok(CAM.to_string()));
    let err = c.eval(&mut h, "local x = refuse()").unwrap_err();
    assert!(
        err.contains("refuse: refused on purpose") && err.contains("lua:1:"),
        "{err}"
    );
    let err = c.eval(&mut h, "cam_render({})").unwrap_err();
    assert!(
        err.contains("cam_render: argument 1: cannot pass a table"),
        "{err}"
    );
}

#[test]
fn a_change_in_a_defer_function_is_undone_and_its_threads_do_not_start() {
    let (mut c, mut h) = (control(), FakeHost::default());
    let src = "defer(function() focus_at() defer(mark) CreateThread(mark) end)";
    c.start(&mut h, "d.lua", src).unwrap();
    frame(&mut c, &mut h);
    assert_eq!(calls(&h, 0), ["focus_at()", "focus_clear()"]);
    assert_eq!(c.status().undo, 0);
    let mark = h.events.len();
    c.start(&mut h, "e.lua", "Wait(0)").unwrap();
    frame(&mut c, &mut h);
    assert_eq!(calls(&h, mark), [""; 0]);
}

#[test]
fn a_change_of_the_world_drops_the_entries_of_the_old_one() {
    let (mut c, mut h) = (control(), FakeHost::default());
    let src = "session() focus_at() CreateThread(function() while true do Wait(10) end end)";
    c.start(&mut h, "w.lua", src).unwrap();
    let mark = h.events.len();
    c.player_changed(&mut h);
    frame(&mut c, &mut h);
    assert_eq!(calls(&h, mark), ["focus_clear()"]);
}

#[test]
fn a_stop_without_a_script_ends_the_threads_of_lua_lines() {
    let (mut c, mut h) = (control(), FakeHost::default());
    c.eval(
        &mut h,
        "CreateThread(function() while true do mark() Wait(0) end end)",
    )
    .unwrap();
    frame(&mut c, &mut h);
    assert!(!calls(&h, 0).is_empty());
    let mark = h.events.len();
    c.stop(&mut h);
    frame(&mut c, &mut h);
    assert_eq!(calls(&h, mark), [""; 0]);
}
