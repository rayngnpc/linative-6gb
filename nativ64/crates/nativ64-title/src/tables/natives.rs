//! The catalogue of the title's script native handlers: `script_natives.txt`, made from the
//! executable by `tools/script_natives.py`. A line holds the native's id, the CRC32 and length
//! of its handler body, the kind of each argument and return cell, the evidence for the cells,
//! the policy and flags. The catalogue holds no names. `hle::natives` finds each handler by its
//! id in the mapped image and proves it by length and checksum.

use std::sync::OnceLock;

/// The table text. Its header comment describes the columns and letters.
pub const TABLE: &str = include_str!("script_natives.txt");

/// The kind of one argument or return cell, as the generator read it in the handler.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Cell {
    Int,
    Float,
    Bool,
    /// The first cell of an entity (a 16-byte guid in two cells).
    Entity,
    /// The first cell of a vector (x, y, z and padding in two cells).
    Vector,
    /// The second cell of a 16-byte value.
    Second,
    /// A 16-byte value of an unknown kind.
    Unsettled,
    TwoFloats,
    Pointer,
    Output,
    /// A 64-bit value of an unknown kind.
    Wide,
    /// A pointer to a title string object.
    Text,
    Unread,
    Block,
    Constant,
}

impl Cell {
    fn of(letter: u8) -> Option<Self> {
        Some(match letter {
            b'i' => Self::Int,
            b'f' => Self::Float,
            b'b' => Self::Bool,
            b'e' => Self::Entity,
            b'v' => Self::Vector,
            b'+' => Self::Second,
            b'x' => Self::Unsettled,
            b'2' => Self::TwoFloats,
            b'p' => Self::Pointer,
            b'o' => Self::Output,
            b'q' => Self::Wide,
            b's' => Self::Text,
            b'u' => Self::Unread,
            b'k' => Self::Block,
            b'c' => Self::Constant,
            _ => return None,
        })
    }
}

/// How the generator knows the cells.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Evidence {
    /// Each cell from the handler's code, its callees or the call graph.
    Code,
    /// Some cells only from a name hint.
    Hint,
    /// Some cells not settled.
    Open,
}

/// Whether the build plan lets scripts call the native.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Policy {
    Offered,
    /// Network, social club, stats, unlocks, DLC, inventory writes, cutscenes, script and game
    /// mode starts and ends, saves.
    Excluded,
    /// The generator cannot tell the group of the handler.
    GroupUnknown,
}

/// The kind of a value that a call by id takes or gives. Entities and vectors take two cells.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Int,
    Float,
    Bool,
    Entity,
    Vector,
    /// A pointer to a zeroed buffer of this many bytes that the handler reads or writes.
    Buffer(usize),
}

impl Kind {
    /// The cells the value takes.
    pub fn cells(self) -> usize {
        match self {
            Kind::Entity | Kind::Vector => 2,
            _ => 1,
        }
    }
}

/// One line of the catalogue.
#[derive(Clone, Copy, Debug)]
pub struct Entry {
    pub id: u64,
    pub crc32: u32,
    pub len: u32,
    /// The argument cells, one letter each, as in the table.
    pub args: &'static str,
    /// The return cells, one letter each, as in the table.
    pub ret: &'static str,
    pub evidence: Evidence,
    pub policy: Policy,
    /// The handler reaches the state of the running script: it acts on the host script.
    pub host: bool,
    /// The handler addresses or writes its argument cells, or reads more of the context.
    pub unchecked: bool,
}

impl Entry {
    pub fn args(&self) -> impl Iterator<Item = Cell> + '_ {
        self.args.bytes().filter_map(Cell::of)
    }

    pub fn ret(&self) -> impl Iterator<Item = Cell> + '_ {
        self.ret.bytes().filter_map(Cell::of)
    }
}

/// The cells of one column: "-" is none. Each letter must be known.
fn cells(column: &'static str) -> Result<&'static str, String> {
    if column == "-" {
        return Ok("");
    }
    match column.bytes().find(|&b| Cell::of(b).is_none()) {
        Some(b) => Err(format!("cell letter {:?}", b as char)),
        None => Ok(column),
    }
}

fn line(text: &'static str) -> Result<Entry, String> {
    let f: Vec<&'static str> = text.split(' ').collect();
    let [id, crc, len, args, ret, evidence, policy, flags] = f[..] else {
        return Err(format!("{} columns", f.len()));
    };
    let hex = |s: &str| u64::from_str_radix(s, 16).map_err(|e| format!("{s}: {e}"));
    Ok(Entry {
        id: hex(id)?,
        crc32: u32::try_from(hex(crc)?).map_err(|e| e.to_string())?,
        len: len.parse().map_err(|e| format!("{len}: {e}"))?,
        args: cells(args)?,
        ret: cells(ret)?,
        evidence: match evidence {
            "P" => Evidence::Code,
            "H" => Evidence::Hint,
            "O" => Evidence::Open,
            _ => return Err(format!("evidence {evidence}")),
        },
        policy: match policy {
            "o" => Policy::Offered,
            "x" => Policy::Excluded,
            "g" => Policy::GroupUnknown,
            _ => return Err(format!("policy {policy}")),
        },
        host: flags.contains('t'),
        unchecked: flags.contains('w'),
    })
}

/// Parses a table. The ids must be in ascending order, each once.
pub fn parse(text: &'static str) -> Result<Vec<Entry>, String> {
    let mut out: Vec<Entry> = Vec::new();
    for (n, l) in text.lines().enumerate() {
        if l.starts_with('#') || l.is_empty() {
            continue;
        }
        let e = line(l).map_err(|why| format!("line {}: {why}", n + 1))?;
        if out.last().is_some_and(|last| last.id >= e.id) {
            return Err(format!(
                "line {}: id {:#018x} not in ascending order",
                n + 1,
                e.id
            ));
        }
        out.push(e);
    }
    Ok(out)
}

/// The catalogue, parsed once.
pub fn catalogue() -> &'static [Entry] {
    static ENTRIES: OnceLock<Vec<Entry>> = OnceLock::new();
    // A unit test parses the same text, so this cannot fail in a tested build.
    ENTRIES.get_or_init(|| parse(TABLE).expect("the script native table parses"))
}

/// The index of `id` in [`catalogue`].
pub fn index(id: u64) -> Option<usize> {
    catalogue().binary_search_by_key(&id, |e| e.id).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_parses_with_unique_ascending_ids() {
        let entries = parse(TABLE).unwrap();
        assert!(entries.len() > 6000, "{}", entries.len());
        assert!(entries.iter().all(|e| e.len > 0));
    }

    #[test]
    fn a_line_gives_its_columns() {
        let e = line("0010e854b0fa91e5 d9ed8ac1 94 e+ii v+ P g tw").unwrap();
        assert_eq!(
            (e.id, e.crc32, e.len),
            (0x0010_e854_b0fa_91e5, 0xd9ed_8ac1, 94)
        );
        assert_eq!(
            e.args().collect::<Vec<_>>(),
            [Cell::Entity, Cell::Second, Cell::Int, Cell::Int]
        );
        assert_eq!(e.ret().collect::<Vec<_>>(), [Cell::Vector, Cell::Second]);
        assert_eq!(
            (e.evidence, e.policy, e.host, e.unchecked),
            (Evidence::Code, Policy::GroupUnknown, true, true)
        );
        assert_eq!(
            line("0010e854b0fa91e5 d9ed8ac1 94 - - O x -").unwrap().args,
            ""
        );
    }

    #[test]
    fn a_bad_line_is_refused_with_the_reason() {
        assert!(line("12 34 5 i - P o").unwrap_err().contains("columns"));
        assert!(
            line("12 34 5 iZ - P o -")
                .unwrap_err()
                .contains("cell letter")
        );
        assert!(
            parse("2 0 1 - - P o -\n1 0 1 - - P o -")
                .unwrap_err()
                .contains("ascending")
        );
    }
}
