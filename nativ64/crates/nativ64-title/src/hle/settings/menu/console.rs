//! Lua console subpage of the Cheats page (cargo feature `scripting`): type a line of Lua, run
//! it with Enter, and read what it printed and returned.
//!
//! The line runs as a `--lua` line does: in the script that started or reloaded last, at the
//! next script tick. The page runs on the display thread and never waits: the line goes into
//! the queue of the script tick (`cheats::script::request_lua_from_menu`), and the answer comes
//! back later through `script_done` ([`answered`]).

use std::collections::VecDeque;

use super::*;
use crate::hle::cheats::remote::LINE_LIMIT;

/// Output lines kept. Older lines are dropped.
const KEPT: usize = 200;
/// Output lines shown at once: the last ones.
const SHOWN: usize = 12;
/// Lines kept for Up and Down.
const HISTORY: usize = 50;
/// The width of an output line on the page. A longer line wraps.
const WIDTH: usize = (COLUMNS - 4) as usize;
/// The characters of the typed line shown: its end, when it is longer.
const INPUT_SHOWN: usize = (COLUMNS - 6) as usize;

/// The open subpage.
#[derive(Default)]
pub(super) struct Page {
    /// The line being typed.
    input: String,
    /// The output: the lines run, then their answers.
    out: VecDeque<String>,
    /// The lines run, the last one at the end.
    history: Vec<String>,
    /// The line of `history` that Up or Down put in `input`.
    recall: Option<usize>,
    /// Lines sent whose answer has not come.
    waiting: usize,
}

impl Page {
    fn print(&mut self, text: &str) {
        for line in text.lines() {
            let chars: Vec<char> = line.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
            if chars.is_empty() {
                self.out.push_back(String::new());
            }
            for piece in chars.chunks(WIDTH) {
                self.out.push_back(piece.iter().collect());
            }
        }
        while self.out.len() > KEPT {
            self.out.pop_front();
        }
    }
}

pub(super) fn open(s: &mut State) {
    s.menu.console_open = true;
    let page = s.menu.console.get_or_insert_with(Page::default);
    if page.out.is_empty() {
        page.print("Type a line of Lua and press Enter. It runs in the script that started last.");
        page.print("help lists the library, help(\"world\") a part, help(\"world.weather\") one function.");
    }
}

/// Whether the page takes typed text: it is open.
pub(super) fn takes_text(s: &State) -> bool {
    s.menu.console_open
}

/// A typed character or a backspace.
pub(super) fn typed(s: &mut State, key: TextKey) {
    let Some(page) = s.menu.console.as_mut() else { return };
    match key {
        TextKey::Char(c) if !c.is_control() && page.input.len() + c.len_utf8() <= LINE_LIMIT => page.input.push(c),
        TextKey::Char(_) => {}
        TextKey::Backspace => {
            page.input.pop();
        }
    }
    page.recall = None;
}

pub(super) fn act(s: &mut State, act: u32) {
    s.menu.note = None;
    if act & BACK != 0 {
        // The output and the history stay for the next visit.
        s.menu.console_open = false;
        return;
    }
    let Some(page) = s.menu.console.as_mut() else { return };
    if act & UP != 0 && !page.history.is_empty() {
        let at = page.recall.map_or(page.history.len() - 1, |i| i.saturating_sub(1));
        page.recall = Some(at);
        page.input = page.history[at].clone();
    } else if act & DOWN != 0 && let Some(i) = page.recall {
        if i + 1 < page.history.len() {
            page.recall = Some(i + 1);
            page.input = page.history[i + 1].clone();
        } else {
            page.recall = None;
            page.input.clear();
        }
    } else if act & DELETE != 0 {
        page.out.clear();
    } else if act & CONFIRM != 0 {
        let line = page.input.trim().to_owned();
        if line.is_empty() {
            return;
        }
        page.print(&format!("> {line}"));
        if page.history.last() != Some(&line) {
            page.history.push(line.clone());
            if page.history.len() > HISTORY {
                page.history.remove(0);
            }
        }
        page.recall = None;
        page.input.clear();
        // A bare `help` is the call.
        let line = if line == "help" { "help()".to_owned() } else { line };
        match cheats::script::request_lua_from_menu(line) {
            Ok(()) => page.waiting += 1,
            Err(why) => page.print(&format!("not run: {}", why.text())),
        }
    }
}

/// The answer to a line that the page sent.
pub(super) fn answered(s: &mut State, answer: Result<String, String>) {
    let page = s.menu.console.get_or_insert_with(Page::default);
    page.waiting = page.waiting.saturating_sub(1);
    match answer {
        Ok(text) if text.is_empty() => {}
        Ok(text) => page.print(&text),
        Err(text) => page.print(&format!("error: {text}")),
    }
}

/// The subpage's panel: the last output lines, the typed line, then `note`.
pub(super) fn panel(page: &Page, note: Option<&str>) -> Panel {
    let state = if page.waiting > 0 { "running" } else if cheats::script::lua_available() { "ready" } else { "not available" };
    let mut rows = vec![
        title_row(),
        row(Band::Plain, vec![span(1, "Lua console", Tone::Heading), span(WHEN_AT + 6, state, Tone::Dim)]),
        rule(),
    ];
    let first = page.out.len().saturating_sub(SHOWN);
    for _ in page.out.len() - first..SHOWN {
        rows.push(row(Band::Plain, Vec::new()));
    }
    for line in page.out.iter().skip(first) {
        let tone = if line.starts_with("> ") { Tone::Value } else if line.starts_with("error: ") { Tone::Fixed } else { Tone::Text };
        rows.push(row(Band::Plain, vec![span(1, line.clone(), tone)]));
    }
    rows.push(rule());
    let chars: Vec<char> = page.input.chars().collect();
    let shown: String = chars[chars.len().saturating_sub(INPUT_SHOWN)..].iter().collect();
    rows.push(row(Band::Selected, vec![span(1, format!("> {shown}_"), Tone::Heading)]));
    rows.push(row(Band::Plain, vec![span(1, note.unwrap_or(""), Tone::Later)]));
    rows.push(rule());
    rows.push(row(Band::Plain, vec![span(1, "Enter run  Up/Down history  Delete clear  Esc back", Tone::Dim)]));
    Panel { columns: COLUMNS, rows }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_lines_wrap_and_old_lines_go() {
        let mut page = Page::default();
        page.print(&"x".repeat(WIDTH + 3));
        assert_eq!(page.out.len(), 2);
        assert_eq!(page.out[1], "xxx");
        for i in 0..KEPT + 5 {
            page.print(&i.to_string());
        }
        assert_eq!(page.out.len(), KEPT);
        assert_eq!(page.out.back().map(String::as_str), Some((KEPT + 4).to_string().as_str()));
    }

    #[test]
    fn the_panel_shows_the_end_of_a_long_input() {
        let page = Page { input: format!("{}end", "a".repeat(200)), ..Page::default() };
        let panel = panel(&page, None);
        let input = panel.rows.iter().find(|r| r.band == Band::Selected).unwrap();
        assert!(input.spans[0].text.ends_with("end_"), "{}", input.spans[0].text);
        assert!(input.spans[0].text.chars().count() <= INPUT_SHOWN + 3);
    }
}
