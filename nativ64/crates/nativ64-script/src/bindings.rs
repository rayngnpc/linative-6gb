//! The bindings: one Lua function per native, in one Lua table per binding table, for example
//! `entity.alpha(entity)`. A binding checks the count of its arguments and calls its native by id.
//!
//! The host owns the binding tables of its title and hands them over parsed
//! ([`crate::Host::bindings`]); this crate holds no rows. A binding table is a name and a text: the
//! name is the Lua table, the text has one row per binding, tab-separated, with this header line:
//!
//! ```text
//! name  id  args  ret  convert  params  doc
//! ```
//!
//! `name` is lower snake case and no word of Lua. `id` has 16 hexadecimal digits. `args` and
//! `ret` are the cells of the catalogue of the host (`i`, `f`, `b`, `e+`, `v+`; `-` is none).
//! `convert` is `-` or `degrees`: `degrees` multiplies a float or each part of a vector that the
//! native returns by 180/pi, because the library gives angles in degrees. `params` has one name
//! per argument, separated by commas (`-` for none). An entity or a vector is one argument. `doc`
//! is one line of at most [`DOC_MAX`] characters. A binding with the return `e+` returns nil
//! for an entity with the handle zero. The engine defines only the bindings that the host
//! offers ([`crate::Host::native_known`]).

/// The header line of a binding table.
const HEADER: &str = "name\tid\targs\tret\tconvert\tparams\tdoc";

/// The tables of the Lua standard libraries. No binding goes into one of them: a script expects
/// only standard functions there.
const LUA_TABLES: &[&str] = &[
    "coroutine",
    "debug",
    "io",
    "math",
    "os",
    "package",
    "string",
    "table",
    "utf8",
];

/// The maximum length of `doc`, in characters.
pub const DOC_MAX: usize = 100;

/// One row of a binding table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Binding {
    pub table: &'static str,
    pub name: &'static str,
    pub id: u64,
    /// The argument cells, as in the catalogue of the host. Empty for none.
    pub args: &'static str,
    /// The return cells, as in the catalogue of the host. Empty for none.
    pub ret: &'static str,
    /// The binding multiplies the returned float or vector by 180/pi: radians become degrees.
    pub degrees: bool,
    /// The names of the Lua arguments, one per argument.
    pub params: Vec<&'static str>,
    /// One line that tells what the binding does.
    pub doc: &'static str,
}

impl Binding {
    /// The count of Lua arguments: an entity or a vector is one value in two cells.
    pub fn count(&self) -> usize {
        self.args.bytes().filter(|&b| b != b'+').count()
    }
}

/// The cells of one column: `-` is none. An entity or a vector has its second cell `+`.
fn cells(column: &'static str) -> Result<&'static str, String> {
    let text = if column == "-" { "" } else { column };
    let bytes = text.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        let ok = match b {
            b'i' | b'f' | b'b' => true,
            b'e' | b'v' => bytes.get(i + 1) == Some(&b'+'),
            b'+' => i > 0 && matches!(bytes[i - 1], b'e' | b'v'),
            _ => false,
        };
        if !ok {
            return Err(format!("the cells {column:?} are not i, f, b, e+ or v+"));
        }
    }
    Ok(text)
}

/// The fault of a name of a binding, of a table or of an argument: not lower snake case, or a
/// word of Lua.
fn bad_word(word: &str) -> Option<String> {
    if word.bytes().any(|b| b.is_ascii_uppercase()) {
        return Some(format!("{word:?} is not lower snake case"));
    }
    crate::names::bad_name(word)
}

fn row(table: &'static str, line: &'static str) -> Result<Binding, String> {
    let f: Vec<&'static str> = line.split('\t').collect();
    let [name, id, args, ret, convert, params, doc] = f[..] else {
        return Err(format!("{} columns, not 7", f.len()));
    };
    if let Some(why) = bad_word(name) {
        return Err(why);
    }
    if id.len() != 16 || !id.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("the id {id:?} does not have 16 hexadecimal digits"));
    }
    let id = u64::from_str_radix(id, 16).map_err(|e| format!("the id {id:?}: {e}"))?;
    let args = cells(args)?;
    let params: Vec<&'static str> = if params == "-" {
        Vec::new()
    } else {
        params.split(',').collect()
    };
    if let Some(why) = params.iter().find_map(|p| bad_word(p)) {
        return Err(format!("the params: {why}"));
    }
    if let Some(p) = params
        .iter()
        .enumerate()
        .find_map(|(i, p)| params[..i].contains(p).then_some(p))
    {
        return Err(format!("the params use {p:?} twice"));
    }
    let ret = cells(ret)?;
    let degrees = match convert {
        "-" => false,
        "degrees" if matches!(ret, "f" | "v+") => true,
        "degrees" => return Err(format!("degrees needs the return f or v+, not {ret:?}")),
        _ => return Err(format!("the convert {convert:?} is not - or degrees")),
    };
    let b = Binding {
        table,
        name,
        id,
        args,
        ret,
        degrees,
        params,
        doc: doc.trim(),
    };
    if b.params.len() != b.count() {
        return Err(format!(
            "{} params for {} arguments",
            b.params.len(),
            b.count()
        ));
    }
    if b.doc.is_empty() || b.doc == "-" {
        return Err("the doc is empty".to_string());
    }
    if b.doc.chars().count() > DOC_MAX {
        return Err(format!("the doc is longer than {DOC_MAX} characters"));
    }
    Ok(b)
}

/// Read the binding table `table`. Return the rows, or the first fault with its line number.
pub(crate) fn parse(table: &'static str, text: &'static str) -> Result<Vec<Binding>, String> {
    if let Some(why) = bad_word(table) {
        return Err(format!("{table}.tsv: {why}"));
    }
    if LUA_TABLES.contains(&table) {
        return Err(format!(
            "{table}.tsv: {table} is a table of the Lua standard library"
        ));
    }
    let mut lines = text.lines();
    if lines.next() != Some(HEADER) {
        return Err(format!("{table}.tsv, line 1: the header is not {HEADER:?}"));
    }
    lines
        .enumerate()
        .map(|(i, line)| {
            row(table, line).map_err(|why| format!("{table}.tsv, line {}: {why}", i + 2))
        })
        .collect()
}

/// Read the binding tables of a host: (Lua table name, text) pairs, for example from
/// `include_str!`. Return all rows in the order of the tables, or the first fault. A name
/// (`table.name`) or an id that more than one row uses is a fault.
pub fn parse_tables(tables: &[(&'static str, &'static str)]) -> Result<Vec<Binding>, String> {
    let mut all = Vec::new();
    for (table, text) in tables {
        all.extend(parse(table, text)?);
    }
    let twice = doubles(&all);
    if !twice.is_empty() {
        return Err(format!("used by more than one row: {}", twice.join(", ")));
    }
    Ok(all)
}

/// The names (`table.name`) and the ids that more than one row uses.
fn doubles(all: &[Binding]) -> Vec<String> {
    let mut keys = Vec::new();
    for b in all {
        keys.push(format!("{}.{}", b.table, b.name));
        keys.push(format!("id {:016x}", b.id));
    }
    keys.sort();
    let mut found: Vec<String> = keys
        .windows(2)
        .filter(|w| w[0] == w[1])
        .map(|w| w[0].clone())
        .collect();
    found.dedup();
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_double_name_or_id_is_found_inside_and_across_tables() {
        let head = "name\tid\targs\tret\tconvert\tparams\tdoc\n";
        let mut all = parse(
            "p",
            format!(
                "{head}a\t0000000000000001\t-\t-\t-\t-\tA.\na\t0000000000000002\t-\t-\t-\t-\tA.\n"
            )
            .leak(),
        )
        .unwrap();
        all.extend(
            parse(
                "q",
                format!("{head}b\t0000000000000001\t-\t-\t-\t-\tB.\n").leak(),
            )
            .unwrap(),
        );
        assert_eq!(doubles(&all), ["id 0000000000000001", "p.a"]);
        let one: &'static str = format!("{head}a\t0000000000000001\t-\t-\t-\t-\tA.\n").leak();
        let why = parse_tables(&[("p", one), ("q", one)]).unwrap_err();
        assert_eq!(why, "used by more than one row: id 0000000000000001");
        assert_eq!(parse_tables(&[("p", one)]).unwrap().len(), 1);
        assert!(parse_tables(&[]).unwrap().is_empty());
    }

    /// A host that answers each call and keeps the ids and the log lines.
    #[derive(Default)]
    struct Recorder {
        calls: Vec<u64>,
        log: Vec<String>,
        /// The values that each call returns.
        answer: Vec<crate::Value>,
    }

    impl crate::Host for Recorder {
        fn call_native(
            &mut self,
            id: u64,
            _: &[crate::Value],
        ) -> Result<Vec<crate::Value>, crate::Refusal> {
            self.calls.push(id);
            Ok(self.answer.clone())
        }
        fn game_time_ms(&self) -> u64 {
            0
        }
        fn log(&mut self, line: &str) {
            self.log.push(line.to_string());
        }
    }

    #[test]
    fn degrees_multiplies_a_returned_float_or_vector_by_180_over_pi() {
        use crate::Value;
        use std::f64::consts::PI;
        use std::sync::Arc;
        let make = |name, ret| Binding {
            table: "p",
            name,
            id: 7,
            args: "",
            ret,
            degrees: true,
            params: vec![],
            doc: "Test.",
        };
        let f: &'static Binding = Box::leak(Box::new(make("f", "f")));
        let v: &'static Binding = Box::leak(Box::new(make("v", "v+")));
        let shared = Arc::new(crate::shared::Shared::new(crate::Limits::default()));
        let (lua, _) = crate::sandbox::build(&shared, &[], &[], &[f, v]).unwrap();
        let mut host = Recorder::default();
        let close = |a: f64, b: f64| (a - b).abs() < 1e-9;
        host.answer = vec![Value::Float(PI / 2.0)];
        {
            let _guard = crate::shared::RunGuard::new(&shared, &mut host, shared.tick_budget());
            let got: f64 = lua.load("return p.f()").eval().unwrap();
            assert!(close(got, 90.0), "{got}");
        }
        host.answer = vec![Value::Vec3(PI, -PI / 4.0, 0.0)];
        {
            let _guard = crate::shared::RunGuard::new(&shared, &mut host, shared.tick_budget());
            let got: (f64, f64, f64) = lua
                .load("local r = p.v() return r.x, r.y, r.z")
                .eval()
                .unwrap();
            assert!(
                close(got.0, 180.0) && close(got.1, -45.0) && close(got.2, 0.0),
                "{got:?}"
            );
        }
        // A native without a result gives nil, not an error.
        host.answer = vec![];
        {
            let _guard = crate::shared::RunGuard::new(&shared, &mut host, shared.tick_budget());
            let got: bool = lua.load("return p.f() == nil").eval().unwrap();
            assert!(got);
        }
    }

    #[test]
    fn an_entity_return_with_the_handle_zero_is_nil() {
        use crate::Value;
        use std::sync::Arc;
        let b: &'static Binding = Box::leak(Box::new(Binding {
            table: "p",
            name: "e",
            id: 7,
            args: "",
            ret: "e+",
            degrees: false,
            params: vec![],
            doc: "Test.",
        }));
        let shared = Arc::new(crate::shared::Shared::new(crate::Limits::default()));
        let (lua, _) = crate::sandbox::build(&shared, &[], &[], &[b]).unwrap();
        let mut host = Recorder::default();
        let mut answers = Vec::new();
        for cells in [[0, 0], [0, 1], [5, 0]] {
            host.answer = vec![Value::Entity(cells)];
            let _guard = crate::shared::RunGuard::new(&shared, &mut host, shared.tick_budget());
            let text: String = lua.load("return tostring(p.e())").eval().unwrap();
            answers.push(text);
        }
        assert_eq!(answers, ["nil", "entity(0x0:0x1)", "entity(0x5:0x0)"]);
    }

    #[test]
    fn a_binding_never_replaces_a_library_name() {
        use std::sync::Arc;
        let b: &'static Binding = Box::leak(Box::new(Binding {
            table: "camera",
            name: "create",
            id: 7,
            args: "",
            ret: "",
            degrees: false,
            params: vec![],
            doc: "Test.",
        }));
        let shared = Arc::new(crate::shared::Shared::new(crate::Limits::default()));
        let (lua, _) = crate::sandbox::build(&shared, &[], &[], &[b]).unwrap();
        let mut host = Recorder::default();
        let mut errors = String::new();
        {
            let _guard = crate::shared::RunGuard::new(&shared, &mut host, shared.tick_budget());
            if let Err(e) = lua.load("camera.create({})").exec() {
                errors.push_str(&e.to_string());
            }
        }
        // The binding takes no argument: as `camera.create` it would refuse the table.
        assert!(!errors.contains("wrong count"), "{errors}");
        assert!(
            host.calls.is_empty() && host.log.is_empty(),
            "{:?} {:?}",
            host.calls,
            host.log
        );
    }

    #[test]
    fn a_bad_row_is_refused_with_its_line() {
        let fault = |text: &'static str| parse("p", text).unwrap_err();
        let head = "name\tid\targs\tret\tconvert\tparams\tdoc\n";
        assert!(fault("name\tid\n").contains("line 1: the header"));
        let text: &'static str =
            format!("{head}a\t0000000000000001\te+i\t-\t-\tx,y\tA.\nb\t1\t-\t-\t-\t-\tB.\n").leak();
        assert!(
            fault(text).contains("line 3: the id \"1\""),
            "{}",
            fault(text)
        );
        let text: &'static str = format!("{head}a\t0000000000000001\te\t-\t-\tx\tA.\n").leak();
        assert!(fault(text).contains("line 2: the cells"));
        let text: &'static str = format!("{head}end\t0000000000000001\t-\t-\t-\t-\tA.\n").leak();
        assert!(fault(text).contains("word of Lua"));
        let text: &'static str = format!("{head}a\t0000000000000001\t-\n").leak();
        assert!(fault(text).contains("line 2: 3 columns, not 7"));
        let text: &'static str = format!("{head}a\t+00000000000001f\t-\t-\t-\t-\tA.\n").leak();
        assert!(fault(text).contains("16 hexadecimal digits"));
        // `cells` is args, ret, convert, params and doc.
        let row = |cells: &str| -> &'static str {
            format!("{head}a\t0000000000000001\t{cells}\n").leak()
        };
        assert!(fault(row("e+i\t-\t-\tx\tA.")).contains("1 params for 2 arguments"));
        assert!(fault(row("e+i\t-\t-\tx,x\tA.")).contains("\"x\" twice"));
        assert!(fault(row("e+\t-\t-\tend\tA.")).contains("the params"));
        assert!(fault(row("-\t-\t-\t-\t-")).contains("the doc is empty"));
        let long = "x".repeat(DOC_MAX + 1);
        assert!(fault(row(&format!("-\t-\t-\t-\t{long}"))).contains("longer than 100"));
        assert!(fault(row("-\t-\t-\t-\tA.").replace("\na\t", "\nGet\t").leak()).contains("snake"));
        assert!(
            parse("Table", row("-\t-\t-\t-\tA."))
                .unwrap_err()
                .contains("snake")
        );
        assert!(fault(row("e+\ti\tdegrees\tx\tA.")).contains("degrees needs the return f or v+"));
        assert!(fault(row("e+\tf\tradians\tx\tA.")).contains("not - or degrees"));
        assert!(parse("p", row("e+\tv+\tdegrees\tx\tA.")).unwrap()[0].degrees);
        for table in LUA_TABLES {
            let why = parse(table, row("-\t-\t-\t-\tA.")).unwrap_err();
            assert!(why.contains("standard library"), "{why}");
        }
        let b = &parse(
            "p",
            format!("{head}a\t00000000000000ff\te+v+f\tb\t-\te,at,speed\tOne line.\n").leak(),
        )
        .unwrap()[0];
        assert_eq!((b.id, b.count()), (0xff, 3));
        assert_eq!(
            (b.params.as_slice(), b.doc),
            (["e", "at", "speed"].as_slice(), "One line.")
        );
    }
}
