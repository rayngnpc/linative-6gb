//! The name file: names that a user gives to native ids.
//!
//! The host's bindings ([`crate::Host::bindings`]) name many natives in their own Lua tables. A
//! name file adds global names for any other native: a user writes it and loads it. Each line
//! of the file gives one Lua function name and the id of one native. The catalogue
//! of the host decides what a script may call: the host refuses an id that it does not offer,
//! and the loader reports that refusal with the line number.
//!
//! Format, one entry per line:
//!
//! ```text
//! # A comment runs to the end of the line.
//! NAME  ID
//! ```
//!
//! `NAME` starts with a letter or `_` and then has letters, digits or `_`. At most 64 characters.
//! `ID` is a hexadecimal number of 1 to 16 digits, with or without the prefix `0x`. A tab or
//! spaces separate the two fields. Blank lines are allowed. A name is used once per file. Two
//! names may have the same id.

use std::collections::HashMap;
use std::fmt;

/// The longest name in characters.
pub const NAME_MAX: usize = 64;

/// The words of Lua that no function can have as its name.
const LUA_KEYWORDS: &[&str] = &[
    "and", "break", "do", "else", "elseif", "end", "false", "for", "function", "goto", "if", "in",
    "local", "nil", "not", "or", "repeat", "return", "then", "true", "until", "while",
];

/// One entry of a name file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NameEntry {
    pub name: String,
    pub id: u64,
    /// The line of the entry in the file, from 1.
    pub line: usize,
}

/// A fault in one line of a name file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NameError {
    pub line: usize,
    pub text: String,
}

impl fmt::Display for NameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "name file, line {}: {}", self.line, self.text)
    }
}

/// Read a name file. Return every entry, or every fault with its line number.
pub fn parse(text: &str) -> Result<Vec<NameEntry>, Vec<NameError>> {
    let mut entries: Vec<NameEntry> = Vec::new();
    let mut errors = Vec::new();
    let mut first_line: HashMap<String, usize> = HashMap::new();
    for (index, raw) in text.lines().enumerate() {
        let line = index + 1;
        let content = raw.split('#').next().unwrap_or("").trim();
        if content.is_empty() {
            continue;
        }
        let mut fields = content.split_whitespace();
        let name = fields.next().unwrap_or("");
        let id = fields.next();
        let extra = fields.next();
        let mut fail = |text: String| errors.push(NameError { line, text });
        if let Some(why) = bad_name(name) {
            fail(why);
            continue;
        }
        let Some(id) = id else {
            fail(format!("the name {name} has no id; write: {name} ID"));
            continue;
        };
        if extra.is_some() {
            fail(format!("more than two fields; write: {name} ID"));
            continue;
        }
        let Some(id) = parse_id(id) else {
            fail(format!(
                "{id:?} is not an id: use 1 to 16 hexadecimal digits"
            ));
            continue;
        };
        if let Some(&earlier) = first_line.get(name) {
            fail(format!("the name {name} is used already on line {earlier}"));
            continue;
        }
        first_line.insert(name.to_string(), line);
        entries.push(NameEntry {
            name: name.to_string(),
            id,
            line,
        });
    }
    if errors.is_empty() {
        Ok(entries)
    } else {
        Err(errors)
    }
}

pub(crate) fn bad_name(name: &str) -> Option<String> {
    let mut chars = name.chars();
    let first_ok = chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_');
    if !first_ok || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return Some(format!(
            "{name:?} is not a name: use letters, digits and _, not starting with a digit"
        ));
    }
    if name.len() > NAME_MAX {
        return Some(format!("the name is longer than {NAME_MAX} characters"));
    }
    if LUA_KEYWORDS.contains(&name) {
        return Some(format!(
            "{name} is a word of Lua and cannot be a function name"
        ));
    }
    None
}

fn parse_id(text: &str) -> Option<u64> {
    let digits = text
        .strip_prefix("0x")
        .or_else(|| text.strip_prefix("0X"))
        .unwrap_or(text);
    if digits.is_empty() || digits.len() > 16 || !digits.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    u64::from_str_radix(digits, 16).ok()
}

/// All faults as one text, one per line.
pub(crate) fn join(errors: &[NameError]) -> String {
    errors
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n")
}
