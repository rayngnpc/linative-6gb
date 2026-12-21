//! The functions that `bench.lua` calls (cargo feature `scripting`):
//! - `bench_now()`: seconds on CLOCK_MONOTONIC, the clock of the launcher's frame times.
//! - `bench_event(kind, text)`: queue an event for the launcher ([`events`]) and return its time.
//!   Kinds: `section_begin`, `section_end` and `shot` (text: a name), `note` (text: any).
//!   A `shot` first forgets the old pictures of its name. Its event names the picture file:
//!   [`PHOTO_PREFIX`] and the name.
//! - `bench_photo(name)`: the code of the picture `name` (0: written), or nil while it is not taken.
//!
//! They change nothing in the title, so they have no undo entry.

use nativ64_script::Value as LuaValue;

use super::own::Answer;
use crate::hle::cheats::events;

const KINDS: &[&str] = &["section_begin", "section_end", "shot", "note"];
/// The longest name of a section or picture. The same limit as `bench.lua`.
const NAME_LIMIT: usize = 40;
/// The start of the file name of a script's picture. The launcher's own pictures have other names.
const PHOTO_PREFIX: &str = "script-";

/// The file name of the script's picture `name`, without the extension.
fn photo_file(name: &str) -> String {
    format!("{PHOTO_PREFIX}{name}")
}

/// Whether `name` is a name of a section or a picture.
fn name_ok(name: &str) -> bool {
    (1..=NAME_LIMIT).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn text<'a>(args: &'a [LuaValue], i: usize, what: &str) -> Result<&'a str, String> {
    match args.get(i) {
        Some(LuaValue::Str(s)) => Ok(s),
        _ => Err(format!("argument {}: {what} must be a string", i + 1)),
    }
}

pub(super) fn now() -> Answer {
    Ok(vec![LuaValue::Float(events::now_seconds())])
}

pub(super) fn event(args: &[LuaValue]) -> Answer {
    let kind = text(args, 0, "the kind")?;
    if !KINDS.contains(&kind) {
        return Err(format!("the kind {kind:?} is not one of {}", KINDS.join(", ")));
    }
    let value = text(args, 1, "the text")?;
    let at = match kind {
        "note" => events::push(kind, &[("text", value)]),
        _ if !name_ok(value) => Err(format!(
            "{value:?} is not a name of 1 to {NAME_LIMIT} letters, digits, - or _"
        )),
        "shot" => {
            let file = photo_file(value);
            events::photo_clear(&file);
            events::push(kind, &[("name", &file)])
        }
        _ => events::push(kind, &[("name", value)]),
    }?;
    Ok(vec![LuaValue::Float(at)])
}

pub(super) fn photo(args: &[LuaValue]) -> Answer {
    let code = events::photo(&photo_file(text(args, 0, "the name")?));
    Ok(vec![code.map_or(LuaValue::Nil, |c| LuaValue::Int(i64::from(c)))])
}

#[cfg(test)]
mod tests {
    use super::*;
    use nativ64_script::{Control, EndReason, Host, Limits, Refusal};
    use std::time::Duration;

    const NAMES: [&str; 3] = ["bench_now", "bench_event", "bench_photo"];

    fn call(name: &str, args: &[LuaValue]) -> Answer {
        match name {
            "bench_now" => now(),
            "bench_event" => event(args),
            "bench_photo" => photo(args),
            other => Err(format!("the host has no function {other}")),
        }
    }

    /// A host with the bench functions only. Game time moves by 16 ms for each call of `tick`.
    struct Fake {
        ms: u64,
        ended: Vec<(String, &'static str)>,
        photo_after: Option<usize>,
        ticks: usize,
        code: i32,
    }

    impl Host for Fake {
        fn call_native(&mut self, id: u64, _: &[LuaValue]) -> Result<Vec<LuaValue>, Refusal> {
            Err(Refusal {
                reason: format!("no native {id}"),
            })
        }
        fn game_time_ms(&self) -> u64 {
            self.ms
        }
        fn log(&mut self, _: &str) {}
        fn script_ended(&mut self, file: &str, reason: EndReason) {
            self.ended.push((file.to_owned(), reason.word()));
        }
        fn call_own(
            &mut self,
            name: &str,
            args: &[LuaValue],
            _: &mut Vec<nativ64_script::Undo>,
        ) -> Result<Vec<LuaValue>, Refusal> {
            call(name, args).map_err(|reason| Refusal { reason })
        }
    }

    /// Run `source` until it ends (at most `max` ticks). Returns the events, the control and the host.
    /// The photo record answers a picture after `photo_after` ticks, as the control thread does.
    fn run(
        source: &str,
        photo_after: Option<usize>,
        code: i32,
        max: usize,
    ) -> (Vec<String>, Control, Fake) {
        let _lock = events::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        events::enable();
        events::drain();
        let mut control = Control::new(Limits::default());
        for n in NAMES {
            control.define_own(n);
        }
        let mut host = Fake {
            ms: 0,
            ended: Vec::new(),
            photo_after,
            ticks: 0,
            code,
        };
        let mut seen = Vec::new();
        let _ = control.start(&mut host, "t.lua", source);
        for _ in 0..max {
            seen.extend(events::drain());
            if control.status().state != nativ64_script::State::Running {
                break;
            }
            host.ms += 16;
            host.ticks += 1;
            if host.photo_after.is_some_and(|n| host.ticks >= n) {
                for l in seen.iter().filter(|l| l.contains("\"shot\"")) {
                    let name = l
                        .split("\"name\":\"")
                        .nth(1)
                        .unwrap()
                        .split('"')
                        .next()
                        .unwrap()
                        .to_owned();
                    if events::photo(&name).is_none() {
                        events::photo_done(&name, host.code);
                    }
                }
            }
            control.tick(&mut host);
            std::thread::sleep(Duration::from_millis(2));
        }
        seen.extend(events::drain());
        (seen, control, host)
    }

    fn kinds(lines: &[String]) -> Vec<String> {
        lines
            .iter()
            .map(|l| {
                l.split("\"kind\":\"")
                    .nth(1)
                    .unwrap()
                    .split('"')
                    .next()
                    .unwrap()
                    .to_owned()
            })
            .collect()
    }

    #[test]
    fn a_section_of_seconds_sends_begin_and_end_and_the_script_finishes() {
        let (lines, control, host) = run(
            "bench.note('hi')\nbench.measure('still', 0.05)",
            None,
            0,
            200,
        );
        assert_eq!(kinds(&lines), ["note", "section_begin", "section_end"]);
        let t = |l: &String| {
            l.split("\"t\":")
                .nth(1)
                .unwrap()
                .split(',')
                .next()
                .unwrap()
                .parse::<f64>()
                .unwrap()
        };
        assert!(t(&lines[2]) - t(&lines[1]) >= 0.05, "{lines:?}");
        assert!(lines[0].contains("\"text\":\"hi\"") && lines[1].contains("\"name\":\"still\""));
        assert_eq!(host.ended, [("t.lua".to_owned(), "finished")]);
        assert!(control.status().last_error.is_none());
    }

    #[test]
    fn a_function_section_runs_the_function_between_begin_and_end() {
        let (lines, _, host) = run(
            "bench.measure('f', function() bench.note('in'); Wait(30) end)",
            None,
            0,
            200,
        );
        assert_eq!(kinds(&lines), ["section_begin", "note", "section_end"]);
        assert_eq!(host.ended[0].1, "finished");
    }

    #[test]
    fn a_picture_waits_until_it_is_taken_and_no_section_overlaps_it() {
        let (lines, _, host) = run(
            "bench.measure('a', 0.02)\nbench.shot('p')\nbench.measure('b', 0.02)",
            Some(5),
            0,
            400,
        );
        assert_eq!(
            kinds(&lines),
            [
                "section_begin",
                "section_end",
                "shot",
                "section_begin",
                "section_end"
            ]
        );
        assert!(lines[2].contains("\"name\":\"script-p\""), "{}", lines[2]);
        assert_eq!(host.ended[0].1, "finished");
        assert!(host.ticks >= 5, "the script waited for the picture");
    }

    #[test]
    fn a_picture_inside_a_section_is_an_error_that_ends_the_script() {
        let (lines, control, host) = run(
            "bench.measure('a', function() bench.shot('p') end)",
            None,
            0,
            50,
        );
        assert_eq!(host.ended[0].1, "error");
        let error = control.status().last_error.unwrap();
        assert!(error.contains("not inside the section \"a\""), "{error}");
        assert!(
            !kinds(&lines).contains(&"shot".to_owned()),
            "no picture was asked: {lines:?}"
        );
    }

    #[test]
    fn a_failed_or_missing_picture_is_an_error() {
        let (_, control, host) = run("bench.shot('p')", Some(3), 1, 100);
        assert_eq!(host.ended[0].1, "error");
        assert!(
            control
                .status()
                .last_error
                .unwrap()
                .contains("failed with code 1")
        );
    }

    #[test]
    fn names_and_seconds_are_checked_with_the_allowed_range() {
        for (source, why) in [
            ("bench.measure('a b', 1)", "1 to 40 letters"),
            ("bench.measure('', 1)", "1 to 40 letters"),
            ("bench.measure('a', 0)", "above 0 and at most 3600"),
            ("bench.measure('a', 4000)", "above 0 and at most 3600"),
            (
                "bench.measure('a', 'x')",
                "a number of seconds or a function",
            ),
            (
                "bench.measure('a', function() bench.measure('b', 1) end)",
                "still open",
            ),
            (
                "bench.measure('a', function() end) bench.measure('a', function() end)",
                "ran already",
            ),
            ("bench.shot(5)", "1 to 40 letters"),
        ] {
            let (_, control, host) = run(source, None, 0, 50);
            assert_eq!(host.ended[0].1, "error", "{source}");
            let error = control.status().last_error.unwrap();
            assert!(error.contains(why), "{source}: {error}");
        }
    }

    #[test]
    fn a_script_without_a_section_ends_as_finished_with_no_section_event() {
        let (lines, _, host) = run("bench.note('only a note')", None, 0, 20);
        assert_eq!(kinds(&lines), ["note"]);
        assert_eq!(host.ended[0].1, "finished");
    }

    #[test]
    fn a_syntax_error_and_a_run_time_error_end_the_script() {
        let (_, _, host) = run("bench.measure(", None, 0, 5);
        assert!(host.ended.is_empty() || host.ended[0].1 == "error");
        let (_, control, host) = run("error('boom')", None, 0, 5);
        assert_eq!(host.ended[0].1, "error");
        assert!(control.status().last_error.unwrap().contains("boom"));
    }

    #[test]
    fn events_need_a_reader_and_take_only_known_kinds() {
        assert!(
            call(
                "bench_event",
                &[LuaValue::Str("x".into()), LuaValue::Str("a".into())]
            )
            .unwrap_err()
            .contains("not one of")
        );
        assert!(
            call(
                "bench_event",
                &[LuaValue::Str("shot".into()), LuaValue::Str("a/b".into())]
            )
            .unwrap_err()
            .contains("not a name")
        );
        assert!(
            call("bench_event", &[LuaValue::Str("note".into())])
                .unwrap_err()
                .contains("argument 2")
        );
        assert!(
            call("bench_photo", &[LuaValue::Int(1)])
                .unwrap_err()
                .contains("argument 1")
        );
    }
}
