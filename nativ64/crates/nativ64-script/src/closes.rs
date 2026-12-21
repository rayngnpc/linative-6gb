//! The search for `<close>` variables in Lua source.
//!
//! When the time limit stops a script, mlua raises the error from inside the count hook, and its
//! error path cuts the stack of the stopped function. That cut runs the `__close` of the
//! function's `<close>` variables with the hooks off: a loop there holds the frame for good.
//! Scripts therefore get no `<close>` variables.

/// The error text of a refused source, after its place.
pub(crate) const CLOSE_TEXT: &str =
    "<close> variables are not offered to scripts: the time limit cannot stop their __close";

/// The line of the first `<close>` attribute in `source`, outside strings and comments.
pub(crate) fn close_line(source: &[u8]) -> Option<usize> {
    let mut lexer = Lexer {
        s: source,
        at: 0,
        line: 1,
    };
    // A shebang line is not Lua.
    if source.starts_with(b"#") {
        lexer.skip_line();
    }
    while lexer.at < source.len() {
        match source[lexer.at] {
            b'-' if lexer.peek(1) == Some(b'-') => lexer.comment(),
            b'[' if lexer.long_open().is_some() => {
                let level = lexer.long_open().unwrap_or(0);
                lexer.long_text(level);
            }
            b'\'' | b'"' => lexer.short_text(),
            b'<' => {
                let line = lexer.line;
                lexer.at += 1;
                lexer.skip_space();
                if lexer.word() == b"close" {
                    lexer.at += b"close".len();
                    lexer.skip_space();
                    if lexer.peek(0) == Some(b'>') {
                        return Some(line);
                    }
                }
            }
            b'\n' => {
                lexer.line += 1;
                lexer.at += 1;
            }
            _ => lexer.at += 1,
        }
    }
    None
}

struct Lexer<'a> {
    s: &'a [u8],
    at: usize,
    line: usize,
}

impl Lexer<'_> {
    fn peek(&self, ahead: usize) -> Option<u8> {
        self.s.get(self.at + ahead).copied()
    }

    fn skip_line(&mut self) {
        while let Some(c) = self.peek(0) {
            if c == b'\n' {
                return;
            }
            self.at += 1;
        }
    }

    /// The level of a long bracket `[==[` at the current place.
    fn long_open(&self) -> Option<usize> {
        let mut level = 0;
        while self.peek(1 + level) == Some(b'=') {
            level += 1;
        }
        (self.peek(1 + level) == Some(b'[')).then_some(level)
    }

    /// From a long bracket of `level` to its end, or to the end of the source.
    fn long_text(&mut self, level: usize) {
        self.at += level + 2;
        while let Some(c) = self.peek(0) {
            if c == b'\n' {
                self.line += 1;
            } else if c == b']'
                && (1..=level).all(|i| self.peek(i) == Some(b'='))
                && self.peek(level + 1) == Some(b']')
            {
                self.at += level + 2;
                return;
            }
            self.at += 1;
        }
    }

    /// A quoted text, with its escapes. A line end inside is an error of the parser, which
    /// refuses the source anyway: the search stops the text there.
    fn short_text(&mut self) {
        let quote = self.s[self.at];
        self.at += 1;
        while let Some(c) = self.peek(0) {
            match c {
                b'\\' => {
                    if self.peek(1) == Some(b'\n') {
                        self.line += 1;
                    }
                    self.at += 2;
                }
                b'\n' => return,
                _ if c == quote => {
                    self.at += 1;
                    return;
                }
                _ => self.at += 1,
            }
        }
    }

    /// A comment from `--`: a long one or to the line end.
    fn comment(&mut self) {
        self.at += 2;
        if self.peek(0) == Some(b'[')
            && let Some(level) = self.long_open()
        {
            self.long_text(level);
        } else {
            self.skip_line();
        }
    }

    /// Spaces, line ends and comments between two tokens.
    fn skip_space(&mut self) {
        while let Some(c) = self.peek(0) {
            match c {
                b'\n' => {
                    self.line += 1;
                    self.at += 1;
                }
                b' ' | b'\t' | b'\r' | b'\x0b' | b'\x0c' => self.at += 1,
                b'-' if self.peek(1) == Some(b'-') => self.comment(),
                _ => return,
            }
        }
    }

    /// The name that starts at the current place.
    fn word(&self) -> &[u8] {
        let rest = &self.s[self.at.min(self.s.len())..];
        let end = rest
            .iter()
            .position(|c| !(c.is_ascii_alphanumeric() || *c == b'_'))
            .unwrap_or(rest.len());
        &rest[..end]
    }
}

#[cfg(test)]
mod tests {
    use super::close_line;

    #[test]
    fn finds_the_attribute_outside_texts_and_comments() {
        assert_eq!(close_line(b"local x <close> = y"), Some(1));
        assert_eq!(close_line(b"\n\nlocal a, b < close\n> = c"), Some(3));
        assert_eq!(close_line(b"local x <--[[ c ]] close --x\n> = y"), Some(1));
        assert_eq!(close_line(b"local x <const> = 1 local y <closed> = 2"), None);
        assert_eq!(close_line(b"print('<close>') print(\"a\\\"<close>\")"), None);
        assert_eq!(close_line(b"-- local x <close> = y\nprint(1)"), None);
        assert_eq!(close_line(b"--[==[ <close> ]] ]==] print [[<close>]]"), None);
        assert_eq!(close_line(b"#!/bin/lua <close>\nprint(1)"), None);
        assert_eq!(close_line(b"if a < closeness then end"), None);
        assert_eq!(close_line(b"print('unfinished"), None);
    }
}
