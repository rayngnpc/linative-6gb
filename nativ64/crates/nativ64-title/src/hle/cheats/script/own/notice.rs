//! `notice(text [, seconds])`: lines over the game (`crate::glue::notice`), newline between them.

use nativ64_script::{Undo, Value as LuaValue};

use super::{Answer, Cx};

/// The most characters of a line, and the most lines. The renderer draws a few short lines on a
/// small panel (`vkx_notice_show` keeps 12 lines).
pub(crate) const NOTICE_CHARS: usize = 80;
pub(crate) const NOTICE_LINES: usize = 12;
/// How long a line stays without a time, and the longest time, in seconds.
const DEFAULT_SECONDS: f64 = 3.0;
const MAX_SECONDS: f64 = 30.0;
/// Milliseconds per second.
const MS_PER_SECOND: f64 = 1000.0;

/// The lines of `text`: at most [`NOTICE_LINES`] lines of at most [`NOTICE_CHARS`] characters.
/// Other control characters than the newline become spaces.
pub(crate) fn line(text: &str) -> String {
    text.split('\n')
        .take(NOTICE_LINES)
        .map(|l| l.chars().take(NOTICE_CHARS).map(|c| if c.is_control() { ' ' } else { c }).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n")
}

/// `notice(text, seconds)`: shows the line for `seconds` (nil: [`DEFAULT_SECONDS`]).
pub(super) fn notice(_: &Cx, args: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    let (text, seconds) = match args {
        [LuaValue::Str(t)] | [LuaValue::Str(t), LuaValue::Nil] => (t, DEFAULT_SECONDS),
        [LuaValue::Str(t), LuaValue::Float(s)] => (t, *s),
        [LuaValue::Str(t), LuaValue::Int(s)] => (t, *s as f64),
        _ => return Err("it takes a text and an optional time in seconds".into()),
    };
    if !(seconds > 0.0 && seconds <= MAX_SECONDS) {
        return Err(format!("the time {seconds} is not above 0 and at most {MAX_SECONDS} seconds"));
    }
    crate::glue::notice(&line(text), (seconds * MS_PER_SECOND) as u32);
    Ok(Vec::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_are_cut_after_their_limits_and_have_no_other_control_characters() {
        assert_eq!(line("Point 3\tsaved\r"), "Point 3 saved ");
        assert_eq!(line("move\nlook"), "move\nlook");
        let long = "é".repeat(NOTICE_CHARS + 5);
        assert_eq!(line(&long).chars().count(), NOTICE_CHARS);
        let many = vec!["x"; NOTICE_LINES + 3].join("\n");
        assert_eq!(line(&many).lines().count(), NOTICE_LINES);
    }
}
