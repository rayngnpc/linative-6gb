//! Behaviour tests for the bindings: the binding tables of a host as Lua functions. A stand-in
//! host replaces the title and hands over the test tables below; the title's own tables and their
//! checks live with the title host.

use std::sync::OnceLock;

use nativ64_script::{
    Binding, Engine, Host, Limits, Others, Refusal, Scripts, Value, definitions_with, parse_tables,
};

const HEAD: &str = "name\tid\targs\tret\tconvert\tparams\tdoc\n";

/// A table with the name of a library table, and a new table.
fn tables() -> &'static [(&'static str, &'static str)] {
    static TABLES: OnceLock<Vec<(&'static str, &'static str)>> = OnceLock::new();
    TABLES.get_or_init(|| {
        let camera = format!(
            "{HEAD}relative_heading\t00000000000000a1\t-\tf\tdegrees\t-\tHeading of the camera in degrees\n"
        );
        let probe = format!(
            "{HEAD}\
             alpha\t00000000000000b1\te+\ti\t-\tentity\tAlpha of the entity\n\
             target\t00000000000000b2\te+\te+\t-\tped\tTarget of the ped, or nil\n\
             has_door\t00000000000000b3\te+i\tb\t-\tvehicle,door\tTrue when the vehicle has the door\n\
             angle\t00000000000000b4\tffff\tf\tdegrees\tx1,y1,x2,y2\tAngle between two directions\n\
             clear\t00000000000000b5\t-\t-\t-\t-\tClear the probe\n"
        );
        vec![
            ("camera", String::leak(camera) as &str),
            ("probe", String::leak(probe) as &str),
        ]
    })
}

/// The test bindings, parsed once.
fn bindings() -> &'static [Binding] {
    static ALL: OnceLock<Vec<Binding>> = OnceLock::new();
    ALL.get_or_init(|| parse_tables(tables()).unwrap())
}

/// The catalogue stand-in: it offers every id except the ids in `refused`.
#[derive(Default)]
struct FakeHost {
    refused: Vec<u64>,
    /// The host has no binding tables.
    no_tables: bool,
    calls: Vec<(u64, Vec<Value>)>,
    log: Vec<String>,
    /// The host refuses each call.
    refuse_calls: bool,
}

impl Host for FakeHost {
    fn call_native(&mut self, id: u64, args: &[Value]) -> Result<Vec<Value>, Refusal> {
        self.calls.push((id, args.to_vec()));
        if self.refuse_calls {
            return Err(Refusal {
                reason: "not now".to_string(),
            });
        }
        Ok(vec![Value::Int(42)])
    }
    fn native_known(&self, id: u64) -> Result<(), Refusal> {
        if self.refused.contains(&id) {
            Err(Refusal {
                reason: format!("the catalogue has no offered native with the id {id:#x}"),
            })
        } else {
            Ok(())
        }
    }
    fn bindings(&self) -> &'static [Binding] {
        if self.no_tables { &[] } else { bindings() }
    }
    fn game_time_ms(&self) -> u64 {
        0
    }
    fn log(&mut self, line: &str) {
        self.log.push(line.to_string());
    }
}

/// The Lua arguments 1, 2, ... for a binding with `count` arguments.
fn numbers(count: usize) -> (String, Vec<Value>) {
    let list = (1..=count)
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    (list, (1..=count).map(|i| Value::Int(i as i64)).collect())
}

#[test]
fn each_binding_calls_its_id_with_the_given_arguments() {
    let mut e = Engine::new(Limits::default());
    let mut h = FakeHost::default();
    for b in bindings() {
        let (list, values) = numbers(b.count());
        let line = format!("{}.{}({list})", b.table, b.name);
        // A `degrees` binding multiplies the result of the host by 180/pi.
        let check = if b.degrees {
            format!("math.abs({line} - 42 * 180 / math.pi) < 1e-9")
        } else {
            format!("{line} == 42")
        };
        assert_eq!(e.eval(&mut h, &check).unwrap(), "true", "{line}");
        assert_eq!(h.calls.pop(), Some((b.id, values)), "{line}");
    }
    assert!(h.log.is_empty(), "{:?}", h.log);
    // A table with the name of a library table adds its bindings to that table. The library
    // functions of that table stay.
    let d = definitions_with(bindings());
    let library = d.lines().filter_map(|l| {
        let name = l.strip_prefix("function ")?.split('(').next()?;
        let (table, _) = name.split_once('.')?;
        let binding = bindings()
            .iter()
            .any(|b| format!("{}.{}", b.table, b.name) == name);
        (tables().iter().any(|(p, _)| *p == table) && !binding).then_some(name)
    });
    let mut checked = 0;
    for name in library {
        assert_eq!(
            e.eval(&mut h, &format!("type({name})")).unwrap(),
            "function",
            "{name}"
        );
        checked += 1;
    }
    assert!(checked > 0, "no table has the name of a library table");
}

#[test]
fn a_wrong_argument_count_names_the_function() {
    let mut e = Engine::new(Limits::default());
    let mut h = FakeHost::default();
    let b = &bindings()[0];
    let (list, _) = numbers(b.count() + 1);
    let call = format!("{}.{}({list})", b.table, b.name);
    let err = e
        .load_script(&mut h, "x.lua", &format!("\n{call}"))
        .unwrap_err();
    let want = format!(
        "{}.{}: wrong count of arguments: {} needed, {} given",
        b.table,
        b.name,
        b.count(),
        b.count() + 1
    );
    assert!(err.contains(&want), "{err}");
    assert!(
        err.contains("x.lua:2:"),
        "the error points to the caller: {err}"
    );
    assert!(h.calls.is_empty(), "the native does not run");
}

#[test]
fn a_binding_that_the_host_does_not_offer_is_absent_with_one_log_line() {
    let b = &bindings()[0];
    let mut h = FakeHost {
        refused: vec![b.id],
        ..FakeHost::default()
    };
    let mut e = Engine::new(Limits::default());
    let name = format!("{}.{}", b.table, b.name);
    assert_eq!(e.eval(&mut h, &format!("{name} == nil")).unwrap(), "true");
    e.load_script(&mut h, "a.lua", &format!("assert({name} == nil)"))
        .unwrap();
    assert_eq!(
        h.log,
        [format!(
            "absent bindings, this build does not offer their natives: 1: {name}"
        )]
    );
}

#[test]
fn scripts_get_the_bindings_and_one_log_line_for_the_absent_ones() {
    let (absent, offered) = (&bindings()[0], &bindings()[1]);
    let mut h = FakeHost {
        refused: vec![absent.id],
        ..FakeHost::default()
    };
    let mut s = Scripts::new(Limits::default());
    let (gone, there) = (
        format!("{}.{}", absent.table, absent.name),
        format!("{}.{}", offered.table, offered.name),
    );
    let check = format!(
        "assert({gone} == nil and type({there}) == 'function') CreateThread(function() Wait(1000) end)"
    );
    s.start(&mut h, "a.lua", &check, &[], &Others::Keep)
        .unwrap();
    s.start(&mut h, "b.lua", &check, &[], &Others::Keep)
        .unwrap();
    assert_eq!(
        s.eval(&mut h, &format!("type({there})")).unwrap(),
        "function"
    );
    let said: Vec<_> = h
        .log
        .iter()
        .filter(|l| l.contains("absent bindings"))
        .collect();
    assert_eq!(said.len(), 1, "{:?}", h.log);
}

#[test]
fn a_host_without_tables_gets_no_binding_tables() {
    let mut h = FakeHost {
        no_tables: true,
        ..FakeHost::default()
    };
    // The engine alone, and scripts started through `Scripts` (the host behind `Tee`).
    let mut e = Engine::new(Limits::default());
    let mut s = Scripts::new(Limits::default());
    let probe = "type(probe) == 'nil' and camera.relative_heading == nil";
    assert_eq!(e.eval(&mut h, probe).unwrap(), "true");
    e.load_script(&mut h, "a.lua", &format!("assert({probe})"))
        .unwrap();
    s.start(
        &mut h,
        "b.lua",
        &format!("assert({probe})"),
        &[],
        &Others::Keep,
    )
    .unwrap();
    assert_eq!(s.eval(&mut h, probe).unwrap(), "true");
    let help = e.eval(&mut h, "help(\"probe\")").unwrap();
    assert!(help.starts_with("no help for \"probe\""), "{help}");
    assert!(h.calls.is_empty() && h.log.is_empty(), "{:?}", h.log);
}

#[test]
fn the_definition_file_and_help_list_each_binding() {
    let d = definitions_with(bindings());
    let mut e = Engine::new(Limits::default());
    let mut h = FakeHost::default();
    for (table, _) in tables() {
        let listed = e.eval(&mut h, &format!("help(\"{table}\")")).unwrap();
        for b in bindings().iter().filter(|b| b.table == *table) {
            let name = format!("{table}.{}", b.name);
            let call = format!("{name}({})", b.params.join(", "));
            assert!(d.contains(&format!("\n---{}\n", b.doc)), "{name}");
            assert!(d.contains(&format!("function {call} end")), "{name}");
            assert!(listed.contains(&call), "{name}: {listed}");
            // `help` of one binding is the call line and the doc line.
            let one = e.eval(&mut h, &format!("help(\"{name}\")")).unwrap();
            assert_eq!(one, format!("{call}\n  {}", b.doc), "{name}");
        }
    }
    // A new table gets its class line; a library table keeps its one class line.
    assert!(d.contains("\nprobe = {}\n"), "{d}");
    assert_eq!(d.matches("\ncamera = {}\n").count(), 1, "{d}");
}

#[test]
fn a_refused_call_names_the_binding_at_the_line_of_the_caller() {
    // One binding of each kind: plain, `degrees` and an entity return.
    let plain = bindings()
        .iter()
        .find(|b| !b.degrees && b.ret != "e+")
        .unwrap();
    let degrees = bindings().iter().find(|b| b.degrees).unwrap();
    let entity = bindings().iter().find(|b| b.ret == "e+").unwrap();
    for b in [plain, degrees, entity] {
        let mut e = Engine::new(Limits::default());
        let mut h = FakeHost {
            refuse_calls: true,
            ..FakeHost::default()
        };
        let (list, _) = numbers(b.count());
        let name = format!("{}.{}", b.table, b.name);
        let err = e
            .load_script(&mut h, "x.lua", &format!("\n{name}({list})"))
            .unwrap_err();
        assert!(err.contains("x.lua:2:"), "{name}: {err}");
        assert!(
            err.contains(&format!("{name}: native 0x{:X} refused: not now", b.id)),
            "{name}: {err}"
        );
    }
}
