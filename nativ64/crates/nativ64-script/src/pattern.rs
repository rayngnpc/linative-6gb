//! The matcher of Lua patterns, with a step count.
//!
//! The matcher of the Lua library is one C call that the count hook cannot stop, and some
//! patterns take a time that grows with a power of the text length. This one has the same rules
//! (Lua 5.4 manual, 6.4.1) and asks every [`STEPS_PER_CHECK`] steps whether the time ended.
//! The prelude of the sandbox builds `string.find`, `match`, `gmatch` and `gsub` on [`search`].

/// Steps between two checks of the time. A step reads one byte.
const STEPS_PER_CHECK: usize = 4096;
/// The limits of the Lua library: captures of a pattern, and nested matches.
const MAX_CAPTURES: usize = 32;
const MAX_DEPTH: usize = 200;

#[derive(Debug, PartialEq)]
pub(crate) enum Fault {
    /// The pattern is wrong.
    Pattern(String),
    /// The time ended.
    Time,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Capture {
    /// The bytes from the first to before the second place.
    Text(usize, usize),
    /// `()`: the place, from 0.
    Place(usize),
}

#[derive(Debug, PartialEq)]
pub(crate) struct Found {
    pub start: usize,
    pub end: usize,
    pub captures: Vec<Capture>,
}

pub(crate) struct Options {
    /// The pattern is plain text.
    pub plain: bool,
    /// `^` at the start of the pattern holds the match at the first place.
    pub anchor: bool,
    /// A match that ends here does not count: `gmatch` and `gsub` give the end of the match before.
    pub not_at: Option<usize>,
}

/// The first match of `pattern` in `text` from the place `from`.
pub(crate) fn search(
    text: &[u8],
    pattern: &[u8],
    from: usize,
    options: &Options,
    time_ended: &mut dyn FnMut() -> bool,
) -> Result<Option<Found>, Fault> {
    let mut m = Matcher {
        text,
        pattern,
        captures: Vec::new(),
        depth: 0,
        steps: 0,
        time_ended,
    };
    if options.plain {
        return m.plain(from);
    }
    let anchored = options.anchor && pattern.first() == Some(&b'^');
    for start in from..=text.len() {
        m.captures.clear();
        m.step(1)?;
        if let Some(end) = m.run(start, usize::from(anchored))?
            && options.not_at != Some(end)
        {
            let captures = m
                .captures
                .iter()
                .map(Open::closed)
                .collect::<Result<_, _>>()?;
            return Ok(Some(Found {
                start,
                end,
                captures,
            }));
        }
        if anchored {
            break;
        }
    }
    Ok(None)
}

#[derive(Clone, Copy)]
enum Open {
    /// A capture without its `)`: its first place.
    Started(usize),
    Closed(Capture),
}

impl Open {
    fn closed(&self) -> Result<Capture, Fault> {
        match self {
            Open::Started(_) => fault("unfinished capture"),
            Open::Closed(c) => Ok(*c),
        }
    }
}

fn fault<T>(text: &str) -> Result<T, Fault> {
    Err(Fault::Pattern(text.to_owned()))
}

struct Matcher<'a> {
    text: &'a [u8],
    pattern: &'a [u8],
    captures: Vec<Open>,
    depth: usize,
    steps: usize,
    time_ended: &'a mut dyn FnMut() -> bool,
}

impl Matcher<'_> {
    fn step(&mut self, count: usize) -> Result<(), Fault> {
        self.steps += count;
        if self.steps >= STEPS_PER_CHECK {
            self.steps = 0;
            if (self.time_ended)() {
                return Err(Fault::Time);
            }
        }
        Ok(())
    }

    fn plain(&mut self, from: usize) -> Result<Option<Found>, Fault> {
        let (text, pattern) = (self.text, self.pattern);
        for start in from..=text.len() {
            let same = text[start..]
                .iter()
                .zip(pattern)
                .take_while(|(a, b)| a == b)
                .count();
            self.step(1 + same)?;
            if same == pattern.len() {
                let end = start + same;
                return Ok(Some(Found {
                    start,
                    end,
                    captures: Vec::new(),
                }));
            }
        }
        Ok(None)
    }

    /// Matches the pattern from `p` at the place `s`. Returns the end of the match.
    fn run(&mut self, s: usize, p: usize) -> Result<Option<usize>, Fault> {
        if self.depth == MAX_DEPTH {
            return fault("pattern too complex");
        }
        self.depth += 1;
        let result = self.items(s, p);
        self.depth -= 1;
        result
    }

    fn items(&mut self, mut s: usize, mut p: usize) -> Result<Option<usize>, Fault> {
        loop {
            self.step(1)?;
            let Some(&c) = self.pattern.get(p) else {
                return Ok(Some(s));
            };
            match (c, self.pattern.get(p + 1)) {
                (b'(', Some(b')')) => {
                    return self.start(s, p + 2, Open::Closed(Capture::Place(s)));
                }
                (b'(', _) => return self.start(s, p + 1, Open::Started(s)),
                (b')', _) => return self.close(s, p + 1),
                (b'$', None) => return Ok((s == self.text.len()).then_some(s)),
                (b'%', Some(b'b')) => match self.balance(s, p + 2)? {
                    Some(end) => (s, p) = (end, p + 4),
                    None => return Ok(None),
                },
                (b'%', Some(b'f')) => {
                    p += 2;
                    if self.pattern.get(p) != Some(&b'[') {
                        return fault("missing '[' after '%f' in pattern");
                    }
                    let end = self.class_end(p)?;
                    let before = if s == 0 { 0 } else { self.text[s - 1] };
                    let at = self.text.get(s).copied().unwrap_or(0);
                    if self.in_set(before, p, end) || !self.in_set(at, p, end) {
                        return Ok(None);
                    }
                    p = end;
                }
                (b'%', Some(&d)) if d.is_ascii_digit() => match self.back(s, d)? {
                    Some(end) => (s, p) = (end, p + 2),
                    None => return Ok(None),
                },
                _ => {
                    let end = self.class_end(p)?;
                    match self.pattern.get(end) {
                        Some(b'?') => {
                            if self.single(s, p, end)?
                                && let Some(found) = self.run(s + 1, end + 1)?
                            {
                                return Ok(Some(found));
                            }
                            p = end + 1;
                        }
                        Some(b'+') => {
                            if !self.single(s, p, end)? {
                                return Ok(None);
                            }
                            return self.most(s + 1, p, end);
                        }
                        Some(b'*') => return self.most(s, p, end),
                        Some(b'-') => return self.fewest(s, p, end),
                        _ => {
                            if !self.single(s, p, end)? {
                                return Ok(None);
                            }
                            (s, p) = (s + 1, end);
                        }
                    }
                }
            }
        }
    }

    /// `*`: the most repetitions of the item `p..end` that let the rest match.
    fn most(&mut self, s: usize, p: usize, end: usize) -> Result<Option<usize>, Fault> {
        let mut count = 0;
        while self.single(s + count, p, end)? {
            count += 1;
        }
        loop {
            if let Some(found) = self.run(s + count, end + 1)? {
                return Ok(Some(found));
            }
            if count == 0 {
                return Ok(None);
            }
            count -= 1;
        }
    }

    /// `-`: the fewest repetitions.
    fn fewest(&mut self, mut s: usize, p: usize, end: usize) -> Result<Option<usize>, Fault> {
        loop {
            if let Some(found) = self.run(s, end + 1)? {
                return Ok(Some(found));
            }
            if !self.single(s, p, end)? {
                return Ok(None);
            }
            s += 1;
        }
    }

    fn start(&mut self, s: usize, p: usize, capture: Open) -> Result<Option<usize>, Fault> {
        if self.captures.len() == MAX_CAPTURES {
            return fault("too many captures");
        }
        let level = self.captures.len();
        self.captures.push(capture);
        let found = self.run(s, p)?;
        if found.is_none() {
            self.captures.truncate(level);
        }
        Ok(found)
    }

    fn close(&mut self, s: usize, p: usize) -> Result<Option<usize>, Fault> {
        let open = |c: &Open| matches!(c, Open::Started(_));
        let Some(level) = self.captures.iter().rposition(open) else {
            return fault("invalid pattern capture");
        };
        let before = self.captures[level];
        if let Open::Started(first) = before {
            self.captures[level] = Open::Closed(Capture::Text(first, s));
        }
        let found = self.run(s, p)?;
        if found.is_none() {
            self.captures[level] = before;
        }
        Ok(found)
    }

    /// `%1` to `%9`: the text of a capture again.
    fn back(&mut self, s: usize, digit: u8) -> Result<Option<usize>, Fault> {
        let index = usize::from(digit - b'0');
        let capture = index.checked_sub(1).and_then(|i| self.captures.get(i));
        match capture {
            Some(Open::Closed(Capture::Text(first, end))) => {
                let (first, end) = (*first, *end);
                self.step(end - first)?;
                let same = self.text[s..].starts_with(&self.text[first..end]);
                Ok(same.then_some(s + (end - first)))
            }
            // The text of a place capture has no length that fits.
            Some(Open::Closed(Capture::Place(_))) => Ok(None),
            _ => fault(&format!("invalid capture index %{index}")),
        }
    }

    /// `%bxy`: from an `x` to its `y`.
    fn balance(&mut self, s: usize, p: usize) -> Result<Option<usize>, Fault> {
        let (Some(&open), Some(&close)) = (self.pattern.get(p), self.pattern.get(p + 1)) else {
            return fault("malformed pattern (missing arguments to '%b')");
        };
        if self.text.get(s) != Some(&open) {
            return Ok(None);
        }
        let mut depth = 1;
        for at in s + 1..self.text.len() {
            self.step(1)?;
            let c = self.text[at];
            if c == close {
                depth -= 1;
                if depth == 0 {
                    return Ok(Some(at + 1));
                }
            } else if c == open {
                depth += 1;
            }
        }
        Ok(None)
    }

    /// The end of the single character class that starts at `p`.
    fn class_end(&mut self, p: usize) -> Result<usize, Fault> {
        let mut at = p + 1;
        match self.pattern[p] {
            b'%' if at == self.pattern.len() => fault("malformed pattern (ends with '%')"),
            b'%' => Ok(at + 1),
            b'[' => {
                if self.pattern.get(at) == Some(&b'^') {
                    at += 1;
                }
                // A `]` at the first place is a character of the set.
                loop {
                    let Some(&c) = self.pattern.get(at) else {
                        return fault("malformed pattern (missing ']')");
                    };
                    at += if c == b'%' { 2 } else { 1 };
                    if self.pattern.get(at) == Some(&b']') {
                        self.step(at - p)?;
                        return Ok(at + 1);
                    }
                }
            }
            _ => Ok(at),
        }
    }

    /// Whether the character at `s` fits the class `p..end`.
    fn single(&mut self, s: usize, p: usize, end: usize) -> Result<bool, Fault> {
        self.step(end - p)?;
        let Some(&c) = self.text.get(s) else {
            return Ok(false);
        };
        Ok(match self.pattern[p] {
            b'.' => true,
            b'%' => in_class(c, self.pattern[p + 1]),
            b'[' => self.in_set(c, p, end),
            own => own == c,
        })
    }

    /// Whether `c` fits the set `p..end`, with its brackets.
    fn in_set(&self, c: u8, p: usize, end: usize) -> bool {
        let mut set = &self.pattern[p + 1..end - 1];
        let wanted = set.first() != Some(&b'^');
        if !wanted {
            set = &set[1..];
        }
        while let Some(&first) = set.first() {
            let (fits, length) = match (first, set.get(1), set.get(2)) {
                (b'%', Some(&class), _) => (in_class(c, class), 2),
                (_, Some(b'-'), Some(&last)) => ((first..=last).contains(&c), 3),
                _ => (first == c, 1),
            };
            if fits {
                return wanted;
            }
            set = &set[length..];
        }
        !wanted
    }
}

/// Whether `c` fits `%class`.
fn in_class(c: u8, class: u8) -> bool {
    let fits = match class.to_ascii_lowercase() {
        b'a' => c.is_ascii_alphabetic(),
        b'c' => c.is_ascii_control(),
        b'd' => c.is_ascii_digit(),
        b'g' => c.is_ascii_graphic(),
        b'l' => c.is_ascii_lowercase(),
        b'p' => c.is_ascii_punctuation(),
        b's' => matches!(c, b' ' | b'\t'..=b'\r'),
        b'u' => c.is_ascii_uppercase(),
        b'w' => c.is_ascii_alphanumeric(),
        b'x' => c.is_ascii_hexdigit(),
        b'z' => c == 0,
        _ => return class == c,
    };
    fits != class.is_ascii_uppercase()
}
