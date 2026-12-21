//! Behaviour tests for the name file and for the generated definition file.

use nativ64_script::{Engine, Host, Limits, Refusal, Value, definitions, parse_names};

/// The catalogue stand-in: ids 1 to 9 are offered, the others are refused.
#[derive(Default)]
struct FakeHost {
    calls: Vec<u64>,
}

impl Host for FakeHost {
    fn call_native(&mut self, id: u64, _args: &[Value]) -> Result<Vec<Value>, Refusal> {
        self.calls.push(id);
        Ok(vec![Value::Int(42)])
    }
    fn native_known(&self, id: u64) -> Result<(), Refusal> {
        if (1..=9).contains(&id) {
            Ok(())
        } else {
            Err(Refusal {
                reason: format!("the catalogue has no offered native with the id {id:#x}"),
            })
        }
    }
    fn game_time_ms(&self) -> u64 {
        0
    }
    fn log(&mut self, _line: &str) {}
}

fn faults(text: &str) -> String {
    parse_names(text)
        .unwrap_err()
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn a_name_file_gives_entries_with_comments_blank_lines_and_both_id_forms() {
    let text = "# header\n\nfirst 0x1F   # trailing comment\n\tsecond\t00ff\nthird 0X2\n";
    let entries = parse_names(text).unwrap();
    let got: Vec<_> = entries
        .iter()
        .map(|e| (e.name.as_str(), e.id, e.line))
        .collect();
    assert_eq!(
        got,
        [("first", 0x1f, 3), ("second", 0xff, 4), ("third", 2, 5)]
    );
}

#[test]
fn a_full_width_id_reads_as_unsigned() {
    let entries = parse_names("big 0xd1f0e9882bd42914").unwrap();
    assert_eq!(entries[0].id, 0xd1f0_e988_2bd4_2914);
}

#[test]
fn faults_come_with_the_line_number() {
    assert_eq!(
        faults("ok 1\nalone\n"),
        "name file, line 2: the name alone has no id; write: alone ID"
    );
    assert!(faults("a 1 2").contains("line 1: more than two fields"));
    assert!(faults("a zz").contains("line 1: \"zz\" is not an id"));
    assert!(faults("a 11111111111111111").contains("is not an id"));
    assert!(faults("1abc 5").contains("line 1: \"1abc\" is not a name"));
    assert!(faults("end 5").contains("word of Lua"));
    assert!(faults(&format!("{} 5", "n".repeat(65))).contains("longer than 64"));
}

#[test]
fn a_double_name_names_the_first_line() {
    let text = "same 1\nother 2\nsame 3\n";
    assert_eq!(
        faults(text),
        "name file, line 3: the name same is used already on line 1"
    );
}

#[test]
fn every_fault_is_reported_not_only_the_first() {
    let text = "a\nb 1 2\nc zz\n";
    assert_eq!(faults(text).lines().count(), 3);
}

#[test]
fn loaded_names_are_functions_that_call_the_native_by_id() {
    let mut e = Engine::new(Limits::default());
    let mut h = FakeHost::default();
    assert_eq!(
        e.load_names(&h, "my_one 3\nmy_two 0x4\nmy_alias 3\n"),
        Ok(3)
    );
    assert_eq!(
        e.eval(&mut h, "my_one() + my_two() + my_alias()").unwrap(),
        "126"
    );
    assert_eq!(h.calls, [3, 4, 3]);
}

#[test]
fn an_id_that_the_host_refuses_is_reported_with_its_line_and_nothing_loads() {
    let mut e = Engine::new(Limits::default());
    let mut h = FakeHost::default();
    let err = e.load_names(&h, "good 1\nbad 0xabc\n").unwrap_err();
    assert!(
        err.starts_with("name file, line 2: bad: the catalogue has no offered native"),
        "{err}"
    );
    assert_eq!(
        e.eval(&mut h, "good").unwrap(),
        "nil",
        "no name of a faulty file is defined"
    );
}

#[test]
fn a_name_must_not_replace_a_lua_or_library_name() {
    let mut e = Engine::new(Limits::default());
    let h = FakeHost::default();
    for taken in ["print", "camera", "world", "Wait", "vector3", "native"] {
        let err = e.load_names(&h, &format!("{taken} 1")).unwrap_err();
        assert!(
            err.contains("line 1") && err.contains("already"),
            "{taken}: {err}"
        );
    }
}

#[test]
fn a_second_name_file_replaces_the_first() {
    let mut e = Engine::new(Limits::default());
    let mut h = FakeHost::default();
    e.load_names(&h, "old 1\nkeep 2\n").unwrap();
    e.load_names(&h, "keep 3\nnew 4\n").unwrap();
    assert_eq!(e.eval(&mut h, "old").unwrap(), "nil");
    e.eval(&mut h, "keep(); new()").unwrap();
    assert_eq!(h.calls, [3, 4]);
}

#[test]
fn a_name_file_survives_a_reset_of_the_lua_state() {
    let mut e = Engine::new(Limits::default());
    let mut h = FakeHost::default();
    e.load_names(&h, "my_one 3\n").unwrap();
    e.load_script(&mut h, "a.lua", "CreateThread(function() Wait(1) end)")
        .unwrap();
    e.stop();
    assert_eq!(e.eval(&mut h, "my_one()").unwrap(), "42");
}

#[test]
fn the_definition_file_lists_the_library_and_the_engine_functions() {
    let d = definitions();
    for needle in [
        "---@meta",
        "function CreateThread(fn) end",
        "function Wait(ms) end",
        "function defer(fn, need) end",
        "camera = {}",
        "function camera.create(spec) end",
        "function camera.path(points) end",
        "function Camera:move(pos) end",
        "function Path:play(o) end",
        "world = {}",
        "function world.weather(name, options) end",
        "player = {}",
        "function player.teleport(place, heading, options) end",
        "bench = {}",
        "function bench.measure(name, what) end",
    ] {
        assert!(d.contains(needle), "missing: {needle}");
    }
    // The comment above a function goes into the stub.
    assert!(d.contains("---world.weather(name) forces a weather"), "{d}");
}

#[test]
fn the_definition_file_is_current() {
    // The file is the library and then the bindings of the title host. The title crate writes it
    // and checks all of it: `cargo test -p nativ64-title --features scripting`, with
    // NATIV64_UPDATE_DEFINITIONS=1 after a change. Here the library part must match.
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("nativ64.meta.lua");
    let on_disk = std::fs::read_to_string(&path).expect("the title crate writes it");
    assert!(
        on_disk.starts_with(&definitions()),
        "the library changed: run the title test the_definition_file_is_current with \
         NATIV64_UPDATE_DEFINITIONS=1"
    );
}
