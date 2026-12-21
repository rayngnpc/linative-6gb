//! `help` for the console: the parts of the library and the description of each function, from
//! the same comments as the definition file ([`crate::definitions`]), and the bindings of the Lua
//! state.

use std::sync::OnceLock;

use crate::Binding;

/// A function or a value of the library, with its comment.
#[derive(Clone)]
struct Entry {
    /// The table or class: `world`, `Camera`. Empty for a global.
    part: String,
    /// The name as a script writes it: `world.weather`, `Camera:move`, `notice`.
    name: String,
    /// The name with its arguments: `world.weather(name, options)`.
    call: String,
    doc: Vec<String>,
}

fn entries() -> &'static [Entry] {
    static ENTRIES: OnceLock<Vec<Entry>> = OnceLock::new();
    ENTRIES.get_or_init(|| parse(&crate::definitions()))
}

/// The entries of a definition file: each `function` line and each `name = {}` line with the
/// `---` comment lines above it, less the `---@` annotations.
fn parse(text: &str) -> Vec<Entry> {
    let mut found = Vec::new();
    let mut doc: Vec<String> = Vec::new();
    for line in text.lines() {
        if let Some(comment) = line.strip_prefix("---") {
            if !comment.starts_with('@') {
                doc.push(comment.trim_end().to_string());
            }
            continue;
        }
        let head = line.strip_prefix("function ").and_then(|rest| {
            let (name, tail) = rest.split_once('(')?;
            Some((name.to_string(), format!("{name}({}", tail.trim_end_matches(" end"))))
        });
        let head = head.or_else(|| {
            let name = line.strip_suffix(" = {}")?;
            // A table of the library (`world = {}`) is a part, not an entry.
            (!doc.is_empty() && !name.contains('.')).then(|| (name.to_string(), name.to_string()))
        });
        if let Some((name, call)) = head {
            let part = name.find(['.', ':']).map_or(String::new(), |at| name[..at].to_string());
            found.push(Entry { part, name, call, doc: std::mem::take(&mut doc) });
        }
        doc.clear();
    }
    found
}

/// The parts with functions, in the order of the file.
fn parts(all: &[Entry]) -> Vec<&str> {
    let mut parts: Vec<&str> = Vec::new();
    for e in all {
        if !e.part.is_empty() && !parts.contains(&e.part.as_str()) {
            parts.push(&e.part);
        }
    }
    parts
}

/// One line of a list: the comment's first sentence, after the call when the comment does not
/// start with the name.
fn listed(e: &Entry) -> String {
    let first = summary(&e.doc);
    if first.starts_with(e.name.as_str()) { first } else { format!("{}  {first}", e.call) }
}

/// The first sentence of a comment, for a list.
fn summary(doc: &[String]) -> String {
    let text = doc.iter().map(|l| l.trim()).filter(|l| !l.is_empty()).collect::<Vec<_>>().join(" ");
    let end = text.find(". ").map_or(text.len(), |at| at + 1);
    text[..end].to_string()
}

fn overview(all: &[Entry]) -> String {
    let globals: Vec<&str> = all.iter().filter(|e| e.part.is_empty()).map(|e| e.name.as_str()).collect();
    format!(
        "help(\"world\") lists a part, help(\"world.weather\") shows one function.\n\
         Parts: {}\n\
         Globals: {}\n\
         Angles are degrees, distances metres. Changes are undone when the script ends.",
        parts(all).join(", "),
        globals.join(", ")
    )
}

/// The text of `help(topic)`: the overview, a part's functions, or one function. `bindings` are
/// the bindings of the Lua state ([`crate::Host::bindings`]), listed after the library.
pub(crate) fn help(topic: Option<&str>, bindings: &[&Binding]) -> String {
    if bindings.is_empty() {
        return text(topic, entries());
    }
    let mut all = entries().to_vec();
    all.extend(parse(&crate::definitions::binding_stubs(
        bindings.iter().copied(),
        &[],
    )));
    text(topic, &all)
}

fn text(topic: Option<&str>, all: &[Entry]) -> String {
    let Some(topic) = topic.map(str::trim).filter(|t| !t.is_empty()) else {
        return overview(all);
    };
    // `Camera.move` finds `Camera:move`.
    let one = all.iter().find(|e| e.name == topic || e.name.replacen(':', ".", 1) == topic);
    if let Some(e) = one {
        let mut out = vec![e.call.clone()];
        out.extend(e.doc.iter().map(|l| format!("  {l}")));
        return out.join("\n");
    }
    let part = parts(all).into_iter().find(|p| *p == topic).or_else(|| {
        parts(all).into_iter().find(|p| p.eq_ignore_ascii_case(topic))
    });
    if let Some(part) = part {
        return all
            .iter()
            .filter(|e| e.part == part)
            .map(listed)
            .collect::<Vec<_>>()
            .join("\n");
    }
    if topic.eq_ignore_ascii_case("globals") {
        return all
            .iter()
            .filter(|e| e.part.is_empty())
            .map(listed)
            .collect::<Vec<_>>()
            .join("\n");
    }
    format!("no help for \"{topic}\". Parts: {}, globals", parts(all).join(", "))
}

#[cfg(test)]
mod tests {
    use super::help;

    #[test]
    fn the_overview_lists_the_parts_and_globals() {
        let text = help(None, &[]);
        for part in ["camera", "Camera", "world", "player", "road", "input", "bench"] {
            assert!(text.contains(part), "{part}: {text}");
        }
        for global in ["CreateThread", "Wait", "notice", "native", "vector3", "args"] {
            assert!(text.contains(global), "{global}: {text}");
        }
    }

    #[test]
    fn a_part_lists_its_functions_and_a_name_shows_one() {
        let world = help(Some("world"), &[]);
        assert!(world.lines().any(|l| l.starts_with("world.weather(name) forces a weather")), "{world}");
        assert!(!world.contains("player."), "{world}");
        let weather = help(Some("world.weather"), &[]);
        assert!(weather.starts_with("world.weather(name, options)") && weather.contains("blend"), "{weather}");
        assert!(help(Some("Camera.move"), &[]).starts_with("Camera:move("), "{}", help(Some("Camera.move"), &[]));
        assert!(help(Some("notice"), &[]).contains("seconds"));
        assert!(help(Some("globals"), &[]).contains("CreateThread(fn)  Run a function in a new thread."));
        assert!(help(Some("nothing"), &[]).starts_with("no help for \"nothing\""));
    }
}
