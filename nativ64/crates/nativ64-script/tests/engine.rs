//! Behaviour tests for the script engine. A stand-in host replaces the title.

use std::collections::HashMap;
use std::time::Duration;

use nativ64_script::{Engine, Host, Limits, Refusal, Value};

/// Stand-in for the title. It records every call and answers from a table.
#[derive(Default)]
struct FakeHost {
    time_ms: u64,
    log: Vec<String>,
    calls: Vec<(u64, Vec<Value>)>,
    answers: HashMap<u64, Vec<Value>>,
    refused: HashMap<u64, String>,
    panic_on: Option<u64>,
}

impl Host for FakeHost {
    fn call_native(&mut self, id: u64, args: &[Value]) -> Result<Vec<Value>, Refusal> {
        if id == BURN {
            burn(fast_limits().tick_budget * 2);
            return Ok(vec![]);
        }
        if self.panic_on == Some(id) {
            panic!("host panic test");
        }
        self.calls.push((id, args.to_vec()));
        if let Some(reason) = self.refused.get(&id) {
            return Err(Refusal {
                reason: reason.clone(),
            });
        }
        Ok(self.answers.get(&id).cloned().unwrap_or_default())
    }
    fn game_time_ms(&self) -> u64 {
        self.time_ms
    }
    fn log(&mut self, line: &str) {
        self.log.push(line.to_string());
    }
}

/// A native that uses twice the time budget of a tick.
const BURN: u64 = 0xB0;

/// Uses `time` of processor time on this thread.
fn burn(time: Duration) {
    let used = || {
        let mut t = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `t` is a valid timespec for the call.
        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) };
        Duration::new(t.tv_sec as u64, t.tv_nsec as u32)
    };
    let end = used() + time;
    while used() < end {}
}

fn fast_limits() -> Limits {
    Limits {
        tick_budget: Duration::from_millis(30),
        ..Limits::default()
    }
}

fn engine() -> Engine {
    Engine::new(fast_limits())
}

#[test]
fn eval_returns_result_as_text() {
    let mut e = engine();
    let mut h = FakeHost::default();
    assert_eq!(e.eval(&mut h, "1 + 2").unwrap(), "3");
    assert_eq!(
        e.eval(&mut h, "'a', 2.5, nil, true").unwrap(),
        "a\t2.5\tnil\ttrue"
    );
    assert_eq!(
        e.eval(&mut h, "vector3(1, 2, 3)").unwrap(),
        "vector3(1.0, 2.0, 3.0)"
    );
    // A statement without a value gives an empty result.
    assert_eq!(e.eval(&mut h, "x = 5").unwrap(), "");
    // Globals stay between lines.
    assert_eq!(e.eval(&mut h, "x * 2").unwrap(), "10");
}

#[test]
fn eval_error_is_text_with_position() {
    let mut e = engine();
    let mut h = FakeHost::default();
    let err = e.eval(&mut h, "error('boom')").unwrap_err();
    assert!(err.contains("boom"), "{err}");
    assert!(err.contains(":1:"), "{err}");
    let err = e.eval(&mut h, "local = =").unwrap_err();
    assert!(err.contains(":1:"), "{err}");
    assert!(!err.contains("stack traceback"), "{err}");
}

#[test]
fn vector3_adds_scales_compares_and_has_a_length() {
    let mut e = engine();
    let mut h = FakeHost::default();
    assert_eq!(
        e.eval(&mut h, "(vector3(1,2,3) + vector3(1,1,1)).y")
            .unwrap(),
        "3.0"
    );
    assert_eq!(
        e.eval(&mut h, "vector3(1,2,3) * 2 == vector3(2,4,6)")
            .unwrap(),
        "true"
    );
    assert_eq!(e.eval(&mut h, "#vector3(3,4,0)").unwrap(), "5.0");
}

#[test]
fn thread_waits_on_game_time() {
    let mut e = engine();
    let mut h = FakeHost {
        time_ms: 1000,
        ..Default::default()
    };
    e.load_script(
        &mut h,
        "wait.lua",
        "print('start')\nWait(500)\nprint('after 500')\nWait(0)\nprint('next frame')\n",
    )
    .unwrap();
    assert_eq!(h.log, ["start"]);
    h.time_ms = 1400;
    e.tick(&mut h);
    assert_eq!(h.log, ["start"]);
    h.time_ms = 1500;
    e.tick(&mut h);
    assert_eq!(h.log, ["start", "after 500"]);
    // Wait(0) resumes on the next tick, not in the same tick.
    h.time_ms = 1516;
    let report = e.tick(&mut h);
    assert_eq!(h.log, ["start", "after 500", "next frame"]);
    assert_eq!(report.threads, 0);
}

#[test]
fn create_thread_runs_in_the_same_tick() {
    let mut e = engine();
    let mut h = FakeHost::default();
    e.load_script(
        &mut h,
        "two.lua",
        "CreateThread(function() print('a1') Wait(0) print('a2') end)\n\
         CreateThread(function() print('b1') Wait(0) print('b2') end)\n",
    )
    .unwrap();
    assert_eq!(h.log, ["a1", "b1"]);
    h.time_ms = 16;
    e.tick(&mut h);
    assert_eq!(h.log, ["a1", "b1", "a2", "b2"]);
}

#[test]
fn get_game_timer_gives_the_game_time_of_the_tick() {
    let mut e = engine();
    let mut h = FakeHost {
        time_ms: 4242,
        ..Default::default()
    };
    e.load_script(&mut h, "t.lua", "print(GetGameTimer())")
        .unwrap();
    assert_eq!(h.log, ["4242"]);
}

#[test]
fn runtime_error_shows_file_line_and_text_and_other_threads_live() {
    let mut e = engine();
    let mut h = FakeHost::default();
    e.load_script(
        &mut h,
        "boom.lua",
        "CreateThread(function()\n  Wait(0)\n  error('bad thing')\nend)\n\
         CreateThread(function() while true do Wait(0) print('alive') end end)\n",
    )
    .unwrap();
    h.time_ms = 16;
    let report = e.tick(&mut h);
    assert_eq!(report.errors.len(), 1, "{:?}", report.errors);
    assert!(
        report.errors[0].contains("boom.lua:3:"),
        "{:?}",
        report.errors
    );
    assert!(
        report.errors[0].contains("bad thing"),
        "{:?}",
        report.errors
    );
    assert!(h.log.iter().any(|l| l.contains("boom.lua:3:")));
    assert_eq!(report.threads, 1);
    h.time_ms = 32;
    e.tick(&mut h);
    assert!(h.log.iter().filter(|l| *l == "alive").count() >= 2);
}

#[test]
fn syntax_error_in_load_shows_file_and_line() {
    let mut e = engine();
    let mut h = FakeHost::default();
    let err = e
        .load_script(&mut h, "bad.lua", "local a = 1\nlocal = =\n")
        .unwrap_err();
    assert!(err.contains("bad.lua:2:"), "{err}");
    assert_eq!(e.thread_count(), 0);
}

#[test]
fn error_in_main_chunk_is_returned_by_load() {
    let mut e = engine();
    let mut h = FakeHost::default();
    let err = e
        .load_script(&mut h, "m.lua", "local x = nil\nprint(x.y)\n")
        .unwrap_err();
    assert!(err.contains("m.lua:2:"), "{err}");
}

fn assert_limit(text: &str) {
    assert!(text.contains("time limit"), "{text}");
}

#[test]
fn endless_loop_in_main_chunk_stops() {
    let mut e = engine();
    let mut h = FakeHost::default();
    let err = e
        .load_script(&mut h, "loop.lua", "while true do end")
        .unwrap_err();
    assert_limit(&err);
    assert!(err.contains("loop.lua:1"), "{err}");
}

#[test]
fn endless_loop_in_tick_stops_and_script_is_stopped() {
    let mut e = engine();
    let mut h = FakeHost::default();
    e.load_script(
        &mut h,
        "l.lua",
        "CreateThread(function() Wait(0) local i = 0 while true do i = i + 1 end end)",
    )
    .unwrap();
    h.time_ms = 16;
    let report = e.tick(&mut h);
    assert_limit(report.limit.as_deref().unwrap());
    assert_eq!(e.thread_count(), 0);
    // The engine is usable after the stop.
    assert_eq!(e.eval(&mut h, "1").unwrap(), "1");
}

#[test]
fn endless_loop_in_coroutine_stops() {
    let mut e = engine();
    let mut h = FakeHost::default();
    let err = e
        .eval(&mut h, "coroutine.wrap(function() while true do end end)()")
        .unwrap_err();
    assert_limit(&err);
    let err = e
        .eval(&mut h, "local co = coroutine.create(function() while true do end end) return coroutine.resume(co)")
        .unwrap_err();
    assert_limit(&err);
}

#[test]
fn endless_loop_in_pcall_stops() {
    let mut e = engine();
    let mut h = FakeHost::default();
    let err = e
        .eval(&mut h, "pcall(function() while true do end end)")
        .unwrap_err();
    assert_limit(&err);
    // A loop that catches every error and starts again must stop too.
    let src = "while true do pcall(function() while true do pcall(error, 'x') end end) end";
    let err = e.eval(&mut h, src).unwrap_err();
    assert_limit(&err);
    let src =
        "while true do xpcall(function() while true do end end, function(m) return m end) end";
    let err = e.eval(&mut h, src).unwrap_err();
    assert_limit(&err);
    let src =
        "while true do coroutine.resume(coroutine.create(function() while true do end end)) end";
    let err = e.eval(&mut h, src).unwrap_err();
    assert_limit(&err);
}

#[test]
fn limit_does_not_hit_a_light_tick() {
    let mut e = engine();
    let mut h = FakeHost::default();
    e.load_script(
        &mut h,
        "ok.lua",
        "CreateThread(function() while true do Wait(0) end end)",
    )
    .unwrap();
    for i in 1..50 {
        h.time_ms = i * 16;
        let r = e.tick(&mut h);
        assert!(r.limit.is_none() && r.errors.is_empty());
    }
}

#[test]
fn memory_limit_stops_a_hungry_script() {
    let mut e = Engine::new(Limits {
        memory_bytes: 2 * 1024 * 1024,
        ..fast_limits()
    });
    let mut h = FakeHost::default();
    let err = e
        .eval(&mut h, "local t = {} for i = 1, 1e9 do t[i] = {i} end")
        .unwrap_err();
    assert!(err.contains("memory"), "{err}");
    let err = e.eval(&mut h, "return #string.rep('x', 1e9)").unwrap_err();
    assert!(err.contains("memory"), "{err}");
    // Memory is free again after the failed line.
    assert_eq!(e.eval(&mut h, "1 + 1").unwrap(), "2");
}

#[test]
fn dangerous_libraries_are_missing() {
    let mut e = engine();
    let mut h = FakeHost::default();
    for name in [
        "io", "os", "package", "debug", "dofile", "loadfile", "require",
    ] {
        assert_eq!(
            e.eval(&mut h, &format!("type({name})")).unwrap(),
            "nil",
            "{name}"
        );
    }
    // Safe libraries stay.
    for name in [
        "string",
        "table",
        "math",
        "coroutine",
        "utf8",
        "pcall",
        "load",
    ] {
        assert_ne!(
            e.eval(&mut h, &format!("type({name})")).unwrap(),
            "nil",
            "{name}"
        );
    }
    // Binary chunks can crash the interpreter: load accepts text only.
    let r = e.eval(&mut h, "load(string.dump(function() end))").unwrap();
    assert!(r.starts_with("nil"), "{r}");
}

#[test]
fn native_call_passes_typed_values_and_returns_typed_result() {
    let mut e = engine();
    let mut h = FakeHost::default();
    h.answers.insert(
        0xABCD,
        vec![
            Value::Int(7),
            Value::Float(1.5),
            Value::Bool(true),
            Value::Str("s".into()),
            Value::Vec3(1.0, 2.0, 3.0),
            Value::Nil,
        ],
    );
    let r = e
        .eval(
            &mut h,
            "native(0xABCD, 1, 2.5, 'x', true, nil, vector3(4, 5, 6))",
        )
        .unwrap();
    assert_eq!(r, "7\t1.5\ttrue\ts\tvector3(1.0, 2.0, 3.0)\tnil");
    assert_eq!(
        h.calls[0],
        (
            0xABCD,
            vec![
                Value::Int(1),
                Value::Float(2.5),
                Value::Str("x".into()),
                Value::Bool(true),
                Value::Nil,
                Value::Vec3(4.0, 5.0, 6.0)
            ]
        )
    );
}

#[test]
fn native_refusal_is_a_lua_error_with_the_reason() {
    let mut e = engine();
    let mut h = FakeHost::default();
    h.refused.insert(5, "signature not proven".into());
    let err = e.eval(&mut h, "native(5)").unwrap_err();
    assert!(err.contains("signature not proven"), "{err}");
    let r = e.eval(&mut h, "pcall(function() native(5) end)").unwrap();
    assert!(
        r.starts_with("false\tlua:1: native 0x5 refused: signature not proven"),
        "{r}"
    );
    assert!(!r.contains("traceback"), "{r}");
    // A table is not a typed value.
    let err = e.eval(&mut h, "native(6, {})").unwrap_err();
    assert!(err.contains("table"), "{err}");
}

#[test]
fn defined_native_name_calls_its_id() {
    let mut e = engine();
    let mut h = FakeHost::default();
    h.answers.insert(0x77, vec![Value::Int(9)]);
    e.define_native("GetThing", 0x77);
    assert_eq!(e.eval(&mut h, "GetThing(3)").unwrap(), "9");
    // The name survives a script load, which builds a fresh Lua state.
    e.load_script(&mut h, "n.lua", "print(GetThing(1))")
        .unwrap();
    assert_eq!(h.log, ["9"]);
}

#[test]
fn entity_values_pass_through_lua_unchanged() {
    let mut e = engine();
    let mut h = FakeHost::default();
    // All 128 bits matter: a Lua number would lose the high bits.
    let handle = [u64::MAX, 0x8000_0000_0000_0001];
    h.answers.insert(1, vec![Value::Entity(handle)]);
    e.eval(&mut h, "car = native(1)").unwrap();
    e.eval(&mut h, "native(2, car)").unwrap();
    assert_eq!(h.calls[1], (2, vec![Value::Entity(handle)]));
    assert_eq!(e.eval(&mut h, "car == native(1)").unwrap(), "true");
    assert_eq!(e.eval(&mut h, "type(car)").unwrap(), "userdata");
    assert_eq!(
        e.eval(&mut h, "car").unwrap(),
        "entity(0xffffffffffffffff:0x8000000000000001)"
    );
    h.answers.insert(3, vec![Value::Entity([1, 2])]);
    assert_eq!(e.eval(&mut h, "car == native(3)").unwrap(), "false");
    // An entity is opaque: no arithmetic, no fields.
    assert!(e.eval(&mut h, "car + 1").is_err());
    assert!(
        e.eval(&mut h, "car.x")
            .unwrap_err()
            .contains("entity has no field")
    );
}

#[test]
fn host_panic_does_not_cross_into_the_caller() {
    let mut e = engine();
    let mut h = FakeHost {
        panic_on: Some(9),
        ..Default::default()
    };
    let err = e.eval(&mut h, "native(9)").unwrap_err();
    assert!(err.contains("panic"), "{err}");
    let err = e.eval(&mut h, "pcall(native, 9) return 'went on'");
    // Either an error or a normal result is fine. A crossing panic would end the test.
    let _ = err;
    e.load_script(
        &mut h,
        "p.lua",
        "CreateThread(function() Wait(0) native(9) end)",
    )
    .unwrap();
    h.time_ms = 16;
    let report = e.tick(&mut h);
    assert!(
        report.errors.iter().any(|m| m.contains("panic")),
        "{:?}",
        report.errors
    );
    assert_eq!(e.eval(&mut h, "1").unwrap(), "1");
}

#[test]
fn stop_removes_all_threads() {
    let mut e = engine();
    let mut h = FakeHost::default();
    e.load_script(
        &mut h,
        "s.lua",
        "CreateThread(function() while true do Wait(0) print('x') end end)",
    )
    .unwrap();
    assert_eq!(e.thread_count(), 1);
    e.stop();
    assert_eq!(e.thread_count(), 0);
    h.log.clear();
    h.time_ms = 16;
    e.tick(&mut h);
    assert!(h.log.is_empty());
}

#[test]
fn load_script_replaces_the_running_script() {
    let mut e = engine();
    let mut h = FakeHost::default();
    e.load_script(
        &mut h,
        "a.lua",
        "CreateThread(function() while true do Wait(0) print('A') end end)",
    )
    .unwrap();
    e.load_script(
        &mut h,
        "b.lua",
        "CreateThread(function() while true do Wait(0) print('B') end end)",
    )
    .unwrap();
    h.time_ms = 16;
    e.tick(&mut h);
    assert_eq!(h.log, ["B"]);
}

#[test]
fn engine_is_send_and_works_from_changing_threads() {
    fn assert_send<T: Send>() {}
    assert_send::<Engine>();
    let mut e = engine();
    let mut h = FakeHost::default();
    e.load_script(
        &mut h,
        "t.lua",
        "local n = 0 CreateThread(function() while true do n = n + 1 Wait(0) print(n) end end)",
    )
    .unwrap();
    for i in 1..=6u64 {
        h.time_ms = i * 16;
        // Each tick runs on a new OS thread, one at a time.
        let (e2, h2) = std::thread::spawn(move || {
            let mut e = e;
            let mut h = h;
            e.tick(&mut h);
            (e, h)
        })
        .join()
        .unwrap();
        e = e2;
        h = h2;
    }
    assert_eq!(h.log.last().unwrap(), "6");
}

#[test]
fn time_in_which_the_thread_does_not_run_is_not_in_the_budget() {
    struct SlowLog(FakeHost);
    impl Host for SlowLog {
        fn call_native(&mut self, id: u64, args: &[Value]) -> Result<Vec<Value>, Refusal> {
            self.0.call_native(id, args)
        }
        fn game_time_ms(&self) -> u64 {
            self.0.game_time_ms()
        }
        fn log(&mut self, line: &str) {
            std::thread::sleep(fast_limits().tick_budget * 2);
            self.0.log(line);
        }
    }
    let mut e = engine();
    let mut h = SlowLog(FakeHost::default());
    // The loop runs the hook of the limit after the sleep.
    e.eval(&mut h, "print('x') for i = 1, 20000 do end")
        .unwrap();
    assert_eq!(h.0.log, ["x"]);
}

/// Runs the script `body` for `ticks` ticks. Returns the first limit that it met.
fn limit_met(body: &str, ticks: u64) -> Option<String> {
    let mut e = engine();
    e.define_native("burn", BURN);
    let mut h = FakeHost::default();
    if let Err(limit) = e.load_script(&mut h, "w.lua", body) {
        return Some(limit);
    }
    (1..=ticks).find_map(|i| {
        h.time_ms = i * 16;
        e.tick(&mut h).limit
    })
}

#[test]
fn one_slow_tick_uses_the_saved_budget_and_an_endless_loop_still_ends() {
    // The loop runs the hook that reads the clock after the slow native.
    let slow = "burn() for i = 1, 10000 do end";
    let once = format!("CreateThread(function() for i = 1, 10 do Wait(0) end {slow} Wait(0) end)");
    assert_eq!(limit_met(&once, 20), None);
    let always = format!("CreateThread(function() while true do {slow} Wait(0) end end)");
    assert!(limit_met(&always, 20).is_some());
    let endless = "CreateThread(function() for i = 1, 10 do Wait(0) end while true do end end)";
    assert!(limit_met(endless, 20).is_some());
}

/// Prints the cost of a tick. Run with: cargo test --release -p nativ64-script cost -- --nocapture
#[test]
fn prints_the_cost_of_an_empty_and_a_busy_tick() {
    let mut e = Engine::new(Limits::default());
    let mut h = FakeHost::default();
    let n = 20_000u64;
    let t = std::time::Instant::now();
    for i in 0..n {
        h.time_ms = i * 16;
        e.tick(&mut h);
    }
    let empty = t.elapsed() / n as u32;
    h.time_ms = n * 16;
    e.load_script(
        &mut h,
        "w.lua",
        "CreateThread(function() while true do Wait(0) end end)",
    )
    .unwrap();
    let t = std::time::Instant::now();
    for i in n..2 * n {
        h.time_ms = i * 16;
        let r = e.tick(&mut h);
        assert_eq!(r.resumed, 1);
    }
    let one = t.elapsed() / n as u32;
    println!("tick cost: empty {empty:?}, one waiting thread {one:?}");
}

#[test]
fn lua_version_is_5_4() {
    let mut e = engine();
    let mut h = FakeHost::default();
    assert_eq!(e.eval(&mut h, "_VERSION").unwrap(), "Lua 5.4");
}

#[test]
fn the_world_library_loads_before_the_script_and_checks_its_numbers() {
    let mut e = engine();
    let mut h = FakeHost::default();
    assert_eq!(
        e.eval(&mut h, "type(world) .. type(player)").unwrap(),
        "tabletable"
    );
    // The functions that the title provides are not defined here: only the checks run.
    let err = e.eval(&mut h, "world.time(24, 0)").unwrap_err();
    assert!(
        err.contains("hour must be a whole number from 0 to 23, got 24"),
        "{err}"
    );
    let err = e.eval(&mut h, "player.look(0, 91)").unwrap_err();
    assert!(
        err.contains("pitch must be from -90 to 90 degrees"),
        "{err}"
    );
    let err = e.eval(&mut h, "world.traffic{}").unwrap_err();
    assert!(err.contains("people or vehicles"), "{err}");
    // The shipped list names the file.
    assert!(
        nativ64_script::LIBRARY
            .iter()
            .any(|(name, text)| *name == "world.lua" && text.contains("world.time"))
    );
}

/// A host whose context can be off the host context. The ids in `host_ids` and the own
/// functions in `host_owns` act on the host context.
#[derive(Default)]
struct SplitHost {
    time_ms: u64,
    off_host: bool,
    host_ids: Vec<u64>,
    host_owns: Vec<&'static str>,
    /// Each call with the flag "off the host context" of the moment.
    calls: Vec<(String, bool)>,
    log: Vec<String>,
}

impl Host for SplitHost {
    fn call_native(&mut self, id: u64, _args: &[Value]) -> Result<Vec<Value>, Refusal> {
        self.calls.push((format!("native {id}"), self.off_host));
        Ok(vec![Value::Int(7)])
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
        _undo: &mut Vec<nativ64_script::Undo>,
    ) -> Result<Vec<Value>, Refusal> {
        self.calls.push((name.to_string(), self.off_host));
        Ok(vec![])
    }
    fn on_host(&self) -> bool {
        !self.off_host
    }
    fn native_needs_host(&self, id: u64) -> bool {
        self.host_ids.contains(&id)
    }
    fn own_needs_host(&self, name: &str) -> bool {
        self.host_owns.contains(&name)
    }
}

#[test]
fn a_call_on_the_host_context_waits_for_it_and_other_calls_run_off_it() {
    let mut e = engine();
    e.define_native("owned", 1);
    e.define_native("free", 2);
    e.define_own("render");
    e.define_own("move");
    let mut h = SplitHost {
        host_ids: vec![1],
        host_owns: vec!["render"],
        ..Default::default()
    };
    let src = "CreateThread(function() while true do free() Wait(0) end end)
               CreateThread(function() Wait(0) got = owned() move() render() move() done = true end)";
    e.load_script(&mut h, "s.lua", src).unwrap();
    h.calls.clear();
    // Off the host context: the free calls run, the owned call waits.
    h.off_host = true;
    h.time_ms += 16;
    e.tick(&mut h);
    e.tick(&mut h);
    assert_eq!(
        h.calls,
        vec![
            ("native 2".to_string(), true),
            ("native 2".to_string(), true)
        ]
    );
    // The host context comes: only the waiting thread goes on, up to its next wait or its end.
    h.calls.clear();
    h.off_host = false;
    e.resume_host(&mut h);
    assert_eq!(
        h.calls,
        vec![
            ("native 1".to_string(), false),
            ("move".to_string(), false),
            ("render".to_string(), false),
            ("move".to_string(), false)
        ]
    );
    assert_eq!(
        e.eval(&mut h, "tostring(got) .. tostring(done)").unwrap(),
        "7true"
    );
    // A second resume runs nothing: no thread waits for the host context.
    h.calls.clear();
    e.resume_host(&mut h);
    assert!(h.calls.is_empty(), "{:?}", h.calls);
}

#[test]
fn a_thread_waits_for_the_host_context_again_after_each_call_off_it() {
    let mut e = engine();
    e.define_native("owned", 1);
    e.define_own("render");
    let mut h = SplitHost {
        host_ids: vec![1],
        host_owns: vec!["render"],
        ..Default::default()
    };
    e.load_script(&mut h, "s.lua", "CreateThread(function() while true do Wait(0) move_on = (move_on or 0) + 1 render() end end)").unwrap();
    h.calls.clear();
    h.off_host = true;
    for _ in 0..3 {
        h.time_ms += 16;
        e.tick(&mut h);
    }
    // The thread ran once, then waits for the host context: no second step off it.
    assert!(h.calls.is_empty());
    assert_eq!(e.eval(&mut h, "move_on").unwrap(), "1");
    h.off_host = false;
    h.time_ms += 16;
    e.tick(&mut h);
    assert_eq!(h.calls, vec![("render".to_string(), false)]);
}

#[test]
fn a_call_on_the_host_context_outside_a_thread_off_it_is_an_error() {
    let mut e = engine();
    e.define_native("owned", 1);
    let mut h = SplitHost {
        host_ids: vec![1],
        off_host: true,
        ..Default::default()
    };
    let err = e.eval(&mut h, "owned()").unwrap_err();
    assert!(err.contains("host"), "{err}");
    assert!(h.calls.is_empty());
    let err = e.eval(&mut h, "native(1)").unwrap_err();
    assert!(err.contains("host"), "{err}");
}

#[test]
fn a_script_gets_its_start_values_as_the_table_args() {
    let mut e = Engine::new(Limits::default());
    let mut h = ArgsHost::default();
    e.set_args(&[
        ("point".into(), "3".into()),
        ("seconds".into(), "12.5".into()),
        ("name".into(), "north".into()),
    ]);
    e.load_script(
        &mut h,
        "a.lua",
        "print(math.type(args.point), args.point, args.seconds, args.name)",
    )
    .unwrap();
    assert_eq!(h.log, ["integer\t3\t12.5\tnorth"]);
    e.set_args(&[]);
    e.load_script(&mut h, "b.lua", "print(next(args))").unwrap();
    assert_eq!(h.log[1], "nil");
}

#[derive(Default)]
struct ArgsHost {
    log: Vec<String>,
}

impl Host for ArgsHost {
    fn call_native(&mut self, _id: u64, _args: &[Value]) -> Result<Vec<Value>, Refusal> {
        Ok(vec![])
    }
    fn game_time_ms(&self) -> u64 {
        0
    }
    fn log(&mut self, line: &str) {
        self.log.push(line.to_string());
    }
}

/// `line` in a fresh engine on its own thread: the answer, or a panic after 10 s when the line
/// would run on past the time limit (a C call or a finalizer the count hook cannot stop).
fn eval_bounded(line: &'static str) -> Result<String, String> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut e = engine();
        let mut h = FakeHost::default();
        let _ = tx.send(e.eval(&mut h, line));
    });
    rx.recv_timeout(Duration::from_secs(10))
        .unwrap_or_else(|_| panic!("still running after 10 s: {line}"))
}

#[test]
fn gc_finalizer_is_refused() {
    let err = eval_bounded(
        "setmetatable({}, {__gc = function() while true do end end}) collectgarbage()",
    )
    .unwrap_err();
    assert!(err.contains("__gc"), "{err}");
    // A metatable without __gc still works, and so do collect and count.
    assert_eq!(
        eval_bounded("return getmetatable(setmetatable({}, {__index = {a = 1}})).__index.a").unwrap(),
        "1"
    );
    assert_eq!(eval_bounded("collectgarbage() return collectgarbage('count') > 0").unwrap(), "true");
    assert!(eval_bounded("collectgarbage('stop')").unwrap_err().contains("not offered"));
}

#[test]
fn endless_c_calls_are_refused_or_short() {
    assert_eq!(eval_bounded("return #string.rep('', math.maxinteger)").unwrap(), "0");
    assert_eq!(eval_bounded("return ('ab'):rep(3, ',')").unwrap(), "ab,ab,ab");
    let err = eval_bounded("table.move({}, 1, 1e15, 1)").unwrap_err();
    assert!(err.contains("table.move"), "{err}");
    // The matcher stops at the time limit, also on a short text and inside pcall.
    for line in [
        "return ('a'):rep(20000):find(('a-'):rep(8) .. 'b')",
        "return ('a'):rep(40):find(('a*'):rep(20) .. 'b')",
        "return ('a'):rep(1000000):gsub('a-b', '')",
        "return ('('):rep(200000):find('%b()')",
        "return ('a'):rep(60000):match('.-b')",
        "for x in ('a'):rep(60000):gmatch('.-b') do end",
        "local s = ('a'):rep(4000000) return (s .. s):find(s .. 'b', 1, true)",
        "while true do pcall(string.find, ('a'):rep(60000), '.-b') end",
        "while true do load(function() while true do end end) end",
        "while true do coroutine.close(coroutine.create(function() end)) end",
        "local t = {} for i = 1, 1000000 do t[i] = i end while true do table.insert(t, 1, 0) end",
        "local s = ('x'):rep(10000000) while true do s:upper() end",
    ] {
        let err = eval_bounded(line).unwrap_err();
        assert!(err.contains("time limit"), "{line}: {err}");
    }
    // Ordinary uses stay as they were.
    assert_eq!(eval_bounded("return ('key=value'):match('(%w+)=(%w+)')").unwrap(), "key\tvalue");
    assert_eq!(eval_bounded("return ('a'):rep(20000):find('b', 1, true)").unwrap(), "nil");
    assert_eq!(eval_bounded("return #table.move({1, 2, 3}, 1, 3, 2)").unwrap(), "4");
}

#[test]
fn long_print_is_cut() {
    let mut e = engine();
    let mut h = FakeHost::default();
    e.eval(&mut h, "print(('x'):rep(100000))").unwrap();
    let line = h.log.iter().find(|l| l.starts_with("xxx")).unwrap();
    assert!(line.len() < 5000 && line.ends_with("[cut]"), "{}", line.len());
}

/// A line that must end with the time limit soon after its loop starts.
fn ends_in_time(line: &'static str, within: Duration) {
    let start = std::time::Instant::now();
    let err = eval_bounded(line).unwrap_err();
    let took = start.elapsed();
    assert!(err.contains("time limit"), "{line}: {err}");
    assert!(took < within, "{line}: {took:?}");
}

#[test]
fn handlers_that_run_with_hooks_off_are_stopped() {
    // Lua calls the message handler of xpcall with the hooks off when the error comes from the
    // time limit.
    ends_in_time(
        "xpcall(function() while true do end end, function() while true do end end)",
        Duration::from_secs(2),
    );
    // Without the time limit, the handler works as in Lua.
    assert_eq!(
        eval_bounded("return select(2, xpcall(error, function(m) return 'got ' .. m end, 'x'))").unwrap(),
        "got x"
    );
    let err = eval_bounded("xpcall(print, 1)").unwrap_err();
    assert!(err.contains("bad argument #2"), "{err}");
}

#[test]
fn close_variables_are_refused() {
    // The stop of the time limit runs a __close with the hooks off.
    for line in [
        "local x <close> = setmetatable({}, {__close = function() while true do end end}) while true do end",
        "coroutine.wrap(function() local x <close> = nil while true do end end)()",
        "return load('local x <close> = nil')",
        "local s = {'local x', ' <close> = nil'} local i = 0 return load(function() i = i + 1 return s[i] end)",
    ] {
        let r = eval_bounded(line);
        let text = match &r {
            Ok(t) | Err(t) => t.clone(),
        };
        assert!(text.contains("<close> variables are not offered"), "{line}: {r:?}");
    }
    let err = eval_bounded("local x <close> = nil").unwrap_err();
    assert!(err.starts_with("lua:1: <close>"), "{err}");
    // Texts and comments may name it; <const> stays.
    assert_eq!(eval_bounded("local c <const> = '<close>' -- <close>\nreturn c").unwrap(), "<close>");
    assert_eq!(
        eval_bounded("local i, s = 0, {'return ', '1 + ', '1'} return load(function() i = i + 1 return s[i] end)()").unwrap(),
        "2"
    );
    assert!(eval_bounded("return load(function() error('r') end)").unwrap().contains("r"));
}

#[test]
fn a_range_past_the_integers_is_refused() {
    let err = eval_bounded(
        "return table.concat(setmetatable({}, {__index = rawlen}), '', math.mininteger, math.maxinteger)",
    )
    .unwrap_err();
    assert!(err.contains("more than 4194304 elements"), "{err}");
}

#[test]
fn long_patterns_texts_and_errors_count_against_the_time_limit() {
    let within = Duration::from_millis(400);
    ends_in_time(
        "local p = 'x' for i = 1, 23 do p = p .. p end while true do ('a'):find(p) end",
        within,
    );
    ends_in_time(
        "local e = 'x' for i = 1, 23 do e = e .. e end while true do pcall(table.sort, {2, 1}, function() error(e, 0) end) end",
        within,
    );
    ends_in_time(
        "local s = 'x' for i = 1, 24 do s = s .. s end while true do local u = s:sub(2) end",
        within,
    );
    assert_eq!(eval_bounded("return ('abc'):byte(1, -1)").unwrap(), "97\t98\t99");
    assert_eq!(eval_bounded("return ('abc'):sub(2), string.char(104, 105)").unwrap(), "bc\thi");
}
