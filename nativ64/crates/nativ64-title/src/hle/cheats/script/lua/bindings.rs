//! The binding tables of this title: one Lua function per native, with a name, in one Lua table
//! per file, for example `entity.alpha(entity)`. [`super::host::TitleHost`] hands them to the
//! script engine ([`nativ64_script::Host::bindings`]), which checks the arguments, converts the
//! results and lists the bindings in `help` and in the definition file.
//!
//! One file per table in `bindings/`, one row per binding; the format is in
//! `nativ64_script::parse_tables`. These files are the only place that gives a binding its id.

use std::sync::OnceLock;

use nativ64_script::Binding;

/// The name and the text of each binding file. The name is the file name and the name of the
/// Lua table. When the library has a table of that name, the bindings go into that table. A new
/// file needs one line here.
pub(crate) const TABLES: &[(&str, &str)] = &[
    ("camera", include_str!("bindings/camera.tsv")),
    ("clock", include_str!("bindings/clock.tsv")),
    ("easing", include_str!("bindings/easing.tsv")),
    ("entity", include_str!("bindings/entity.tsv")),
    ("geometry", include_str!("bindings/geometry.tsv")),
    ("ped", include_str!("bindings/ped.tsv")),
    ("player", include_str!("bindings/player.tsv")),
    ("vehicle", include_str!("bindings/vehicle.tsv")),
    ("weapon", include_str!("bindings/weapon.tsv")),
    ("world", include_str!("bindings/world.tsv")),
];

/// All bindings of [`TABLES`], parsed once.
pub(crate) fn all() -> &'static [Binding] {
    static ALL: OnceLock<Vec<Binding>> = OnceLock::new();
    // A test parses the same tables, so this cannot fail in a tested build.
    ALL.get_or_init(|| nativ64_script::parse_tables(TABLES).expect("the binding tables parse"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nativ64_script::{Engine, Host, Limits, Refusal, Value};

    #[test]
    fn every_table_parses_and_each_name_and_id_is_used_once() {
        let all = nativ64_script::parse_tables(TABLES).unwrap();
        assert_eq!(all.len(), 221);
    }

    #[test]
    fn every_file_in_the_folder_is_in_the_list() {
        let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src/hle/cheats/script/lua/bindings");
        let mut files: Vec<String> = std::fs::read_dir(folder)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        files.sort();
        let listed: Vec<String> = TABLES.iter().map(|(p, _)| format!("{p}.tsv")).collect();
        assert_eq!(
            files, listed,
            "add each table to TABLES, in the order of its name"
        );
    }

    /// The binding tables and the catalogue name the same natives: each binding id has a row
    /// with code evidence, the policy offered and the same cells.
    #[test]
    fn each_binding_is_an_offered_catalogue_row_with_the_same_cells() {
        use crate::tables::natives::{Evidence, Policy, catalogue, index};
        for b in all() {
            let name = format!("{}.{}", b.table, b.name);
            let Some(at) = index(b.id) else {
                panic!("{name}: the catalogue has no id {:#018x}", b.id);
            };
            let e = &catalogue()[at];
            assert_eq!(
                (e.evidence, e.policy),
                (Evidence::Code, Policy::Offered),
                "{name}"
            );
            assert_eq!((e.args, e.ret), (b.args, b.ret), "{name}: the cells differ");
        }
    }

    /// A stand-in for the title host: it offers every id, answers 42 and keeps the calls. With
    /// `tables` off it has no binding tables, so the engine shows only the library.
    struct Stand {
        tables: bool,
        calls: Vec<(u64, Vec<Value>)>,
        log: Vec<String>,
    }

    impl Stand {
        fn new(tables: bool) -> Stand {
            Stand {
                tables,
                calls: Vec::new(),
                log: Vec::new(),
            }
        }
    }

    impl Host for Stand {
        fn call_native(&mut self, id: u64, args: &[Value]) -> Result<Vec<Value>, Refusal> {
            self.calls.push((id, args.to_vec()));
            Ok(vec![Value::Int(42)])
        }
        fn bindings(&self) -> &'static [Binding] {
            if self.tables { all() } else { &[] }
        }
        fn game_time_ms(&self) -> u64 {
            0
        }
        fn log(&mut self, line: &str) {
            self.log.push(line.to_string());
        }
    }

    #[test]
    fn no_binding_name_is_a_library_name() {
        let mut h = Stand::new(false);
        let mut e = Engine::new(Limits::default());
        let mut clashes = Vec::new();
        for b in all() {
            let (table, name) = (b.table, format!("{}.{}", b.table, b.name));
            let free =
                format!("type({table}) == 'nil' or (type({table}) == 'table' and {name} == nil)");
            if e.eval(&mut h, &free).unwrap() != "true" {
                clashes.push(name);
            }
        }
        assert!(
            clashes.is_empty(),
            "names of the library or of Lua; rename these rows: {clashes:?}"
        );
        assert!(h.log.is_empty(), "{:?}", h.log);
    }

    #[test]
    fn each_binding_calls_its_id_with_the_given_arguments() {
        let mut h = Stand::new(true);
        let mut e = Engine::new(Limits::default());
        for b in all() {
            let list = (1..=b.count())
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            let values: Vec<Value> = (1..=b.count()).map(|i| Value::Int(i as i64)).collect();
            let line = format!("{}.{}({list})", b.table, b.name);
            let check = if b.degrees {
                format!("math.abs({line} - 42 * 180 / math.pi) < 1e-9")
            } else {
                format!("{line} == 42")
            };
            assert_eq!(e.eval(&mut h, &check).unwrap(), "true", "{line}");
            assert_eq!(h.calls.pop(), Some((b.id, values)), "{line}");
        }
        assert!(h.log.is_empty(), "{:?}", h.log);
    }

    #[test]
    fn help_lists_each_binding() {
        let mut h = Stand::new(true);
        let mut e = Engine::new(Limits::default());
        for (table, _) in TABLES {
            let listed = e.eval(&mut h, &format!("help(\"{table}\")")).unwrap();
            for b in all().iter().filter(|b| b.table == *table) {
                let call = format!("{table}.{}({})", b.name, b.params.join(", "));
                assert!(listed.contains(&call), "{call}: {listed}");
            }
        }
    }

    /// `crates/nativ64-script/nativ64.meta.lua`: the library and the bindings of this title.
    /// After a change, run this test with NATIV64_UPDATE_DEFINITIONS=1.
    #[test]
    fn the_definition_file_is_current() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../nativ64-script/nativ64.meta.lua");
        let want = nativ64_script::definitions_with(all());
        if std::env::var_os("NATIV64_UPDATE_DEFINITIONS").is_some() {
            std::fs::write(&path, &want).unwrap();
        }
        let on_disk = std::fs::read_to_string(&path)
            .expect("run with NATIV64_UPDATE_DEFINITIONS=1 to write it");
        assert!(
            on_disk == want,
            "the library or a binding changed: run with NATIV64_UPDATE_DEFINITIONS=1"
        );
        for (table, _) in TABLES {
            assert!(want.contains(&format!("\n{table} = {{}}\n")), "{table}");
        }
        for b in all() {
            assert!(want.contains(&format!("\n---{}\n", b.doc)), "{}", b.name);
        }
    }
}
