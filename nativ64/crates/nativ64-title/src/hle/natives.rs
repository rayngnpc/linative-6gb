//! The title's script native handlers, found by id in the mapped image and called with typed
//! values. This is the only layer that knows handler addresses, ids and cells.
//!
//! The title has no table from id to handler. Each handler compares the context's argument
//! count with zero and jumps on a negative count to a cold block. The cold block writes the
//! native's 64-bit id to argument cell 0 and jumps back. [`scan`] finds these handlers in the
//! image's code, as `tools/script_natives.py` does in the executable. [`Natives::of_image`]
//! proves each catalogue entry by the length and CRC32 of its handler body. A handler that
//! fails this check is disabled.
//!
//! [`Natives::call`] calls a native by id with typed values. It refuses a native that is not in
//! the catalogue, not proven in this image, excluded by the build plan, or without a proven
//! signature, and it refuses arguments of the wrong kinds.

use crate::tables::cheats::script::{Own, own};
use crate::tables::natives::{Cell, Entry, Evidence, Policy, catalogue, index};
use std::collections::{HashMap, HashSet};
use std::fmt;

pub use crate::tables::natives::Kind;

/// The context that the interpreter passes to a handler.
#[repr(C)]
pub(crate) struct Context {
    pub(crate) args: *mut u64,
    pub(crate) ret: *mut u64,
    pub(crate) argc: i32,
    pub(crate) retc: i32,
}

pub(crate) type Handler = unsafe extern "win64" fn(*mut Context);

/// Cells as the interpreter aligns them.
#[repr(align(16))]
pub(crate) struct Cells<const N: usize>(pub(crate) [u64; N]);

/// The argument cells that a call passes. The widest handler of the catalogue reads 26.
pub const ARG_CELLS: usize = 32;
/// The return cells that a call passes. The widest return of the catalogue is 10 cells.
pub const RET_CELLS: usize = 16;

/// Calls the handler at `addr` with `args`, and `retc` return cells announced.
///
/// # Safety
/// `addr` is a proven handler of the mapped image. The caller is on the title's script thread.
/// Each pointer in `args` is valid for what the handler does with it.
pub(crate) unsafe fn invoke(addr: usize, args: &[u64], retc: usize) -> [u64; RET_CELLS] {
    assert!(args.len() <= ARG_CELLS && retc <= RET_CELLS);
    let mut cells = Cells([0; ARG_CELLS]);
    cells.0[..args.len()].copy_from_slice(args);
    // Even a handler without a return gets writable result cells.
    let mut ret = Cells([0; RET_CELLS]);
    let mut ctx = Context {
        args: cells.0.as_mut_ptr(),
        ret: ret.0.as_mut_ptr(),
        argc: args.len() as i32,
        retc: retc as i32,
    };
    // SAFETY: the caller's contract.
    unsafe { std::mem::transmute::<usize, Handler>(addr)(&mut ctx) };
    ret.0
}

// ---------------------------------------------------------------- scan

/// Where the scan reads in the image: the code section and the unwind table, as RVAs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub text: u32,
    pub text_len: u32,
    pub pdata: u32,
    pub pdata_len: u32,
}

/// The data directory of the exception (unwind) table.
const EXCEPTION_DIRECTORY: usize = 3;
/// A section that holds code.
const SCN_MEM_EXECUTE: u32 = 0x2000_0000;

/// The layout of a PE32+ image from its headers: the first code section, and the exception
/// directory.
pub fn layout(headers: &[u8]) -> Option<Layout> {
    let u16_at = |o: usize| Some(u16::from_le_bytes(headers.get(o..o + 2)?.try_into().ok()?));
    let u32_at = |o: usize| Some(u32::from_le_bytes(headers.get(o..o + 4)?.try_into().ok()?));
    let nt = u32_at(0x3c)? as usize;
    if headers.get(nt..nt + 4)? != b"PE\0\0" {
        return None;
    }
    let sections = u16_at(nt + 6)? as usize;
    let optional = nt + 24;
    let directory = optional + 112 + 8 * EXCEPTION_DIRECTORY;
    let (pdata, pdata_len) = (u32_at(directory)?, u32_at(directory + 4)?);
    let table = optional + u16_at(nt + 20)? as usize;
    (0..sections).map(|i| table + 40 * i).find_map(|s| {
        (u32_at(s + 36)? & SCN_MEM_EXECUTE != 0).then_some(())?;
        Some(Layout {
            text: u32_at(s + 12)?,
            text_len: u32_at(s + 8)?,
            pdata,
            pdata_len,
        })
    })
}

/// A handler that the scan found: its entry and the end of its body, as RVAs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Found {
    pub entry: u32,
    pub end: u32,
}

/// What the scan found, by id. An id found at two places is in `duplicates` only.
#[derive(Default, Debug)]
pub struct Scan {
    pub handlers: HashMap<u64, Found>,
    pub duplicates: HashSet<u64>,
}

/// `cmp dword [rcx+0x10], 0`: the argument count against zero.
const CMP_ARGC: [u8; 4] = [0x83, 0x79, 0x10, 0x00];
/// How far into a function the comparison can be, and how many bytes the scan reads there
/// (the generator's limits).
const CMP_WITHIN: usize = 0x80;
const HEAD: usize = 0xa0;
/// The bytes that the scan reads at a cold block (the generator's limit).
const COLD_BYTES: usize = 0x20;
/// The alignment of a function start, for a leaf handler without padding before it.
const FUNCTION_ALIGN: u32 = 16;
/// An unwind table entry: begin, end, unwind information.
const PDATA_ENTRY: usize = 12;

/// The `js` after the comparison at `at`, and an optional `mov reg, rcx` between them: the
/// offset after the `js`, and the jump's target.
fn js(code: &[u8], at: usize, mov: bool) -> Option<(usize, usize)> {
    let mut k = at + CMP_ARGC.len();
    // mov r64, rcx
    if mov && matches!(code.get(k..k + 3), Some(&[0x48 | 0x49, 0x89, 0xc8..=0xcf])) {
        k += 3;
    }
    let (after, rel) = match *code.get(k..)? {
        [0x78, r, ..] => (k + 2, isize::from(r as i8)),
        [0x0f, 0x88, a, b, c, d, ..] => (k + 6, i32::from_le_bytes([a, b, c, d]) as isize),
        _ => return None,
    };
    Some((after, after.checked_add_signed(rel)?))
}

/// The id in the cold block at `cold`, if the block returns to `after`, and the end of the
/// block. The block: `mov rax, [reg(+disp8)]`, `mov r64, id`, `mov [rax], r64`, `jmp after`.
fn cold_block(text: &[u8], cold: usize, after: usize) -> Option<(u64, usize)> {
    let b = text.get(cold..)?;
    let b = &b[..b.len().min(COLD_BYTES)];
    if !matches!(b, [0x48 | 0x49, 0x8b, 0x00..=0x07 | 0x40..=0x47, ..]) {
        return None;
    }
    // An optional displacement byte: the first layout that fits is the one the block has.
    let (p, reg, id, store) = (3..=4).find_map(|p| match b.get(p..p + 13)? {
        &[
            0x48,
            r @ 0xb8..=0xbf,
            i0,
            i1,
            i2,
            i3,
            i4,
            i5,
            i6,
            i7,
            0x48,
            0x89,
            m @ 0x00..=0x3f,
        ] => Some((
            p,
            r - 0xb8,
            u64::from_le_bytes([i0, i1, i2, i3, i4, i5, i6, i7]),
            m,
        )),
        _ => None,
    })?;
    let k = p + 13;
    let (end, rel) = match *b.get(k..)? {
        [0xeb, r, ..] => (k + 2, isize::from(r as i8)),
        [0xe9, a, b, c, d, ..] => (k + 5, i32::from_le_bytes([a, b, c, d]) as isize),
        _ => return None,
    };
    // The store writes the loaded id to [rax].
    if (store >> 3) & 7 != reg || store & 7 != 0 {
        return None;
    }
    ((cold + end).checked_add_signed(rel)? == after).then_some((id, cold + end))
}

/// Finds the handlers in `text` (the code section at `text_rva`) with the unwind table
/// `pdata`: each function that holds the comparison and its cold block, then the leaf
/// handlers outside the table.
pub fn scan(text: &[u8], text_rva: u32, pdata: &[u8]) -> Scan {
    let mut functions: Vec<(u32, u32)> = pdata
        .chunks_exact(PDATA_ENTRY)
        .map(|e| {
            (
                u32::from_le_bytes(e[0..4].try_into().unwrap()),
                u32::from_le_bytes(e[4..8].try_into().unwrap()),
            )
        })
        .filter(|&(begin, _)| begin != 0)
        .collect();
    functions.sort_unstable();
    let offset = |rva: u32| {
        rva.checked_sub(text_rva)
            .map(|o| o as usize)
            .filter(|&o| o < text.len())
    };
    let finder = memchr::memmem::Finder::new(&CMP_ARGC);
    let mut found: Vec<(u64, Found)> = Vec::new();
    let mut colds = HashSet::new();
    for &(begin, end) in &functions {
        let Some(at) = offset(begin) else { continue };
        let head = &text[at..text
            .len()
            .min(at + HEAD.min(end.saturating_sub(begin) as usize))];
        let Some(i) = finder.find(head).filter(|&i| i <= CMP_WITHIN) else {
            continue;
        };
        let Some((after, cold)) = js(head, i, true) else {
            continue;
        };
        if let Some((id, _)) = cold_block(text, at + cold, at + after) {
            colds.insert(at + cold);
            found.push((id, Found { entry: begin, end }));
        }
    }
    for i in finder.find_iter(text) {
        let rva = text_rva + i as u32;
        let inside = functions
            .partition_point(|&(b, _)| b <= rva)
            .checked_sub(1)
            .is_some_and(|j| rva < functions[j].1);
        let padded = i > 0 && matches!(text[i - 1], 0xcc | 0xc3);
        if inside || !(padded || rva.is_multiple_of(FUNCTION_ALIGN)) {
            continue;
        }
        let Some((after, cold)) = js(text, i, false) else {
            continue;
        };
        if colds.contains(&cold) {
            continue;
        }
        if let Some((id, end)) = cold_block(text, cold, after) {
            found.push((
                id,
                Found {
                    entry: rva,
                    end: text_rva + end as u32,
                },
            ));
        }
    }
    let mut s = Scan::default();
    for (id, f) in found {
        if s.duplicates.contains(&id) {
            continue;
        }
        if s.handlers.insert(id, f).is_some() {
            s.handlers.remove(&id);
            s.duplicates.insert(id);
        }
    }
    s
}

// ---------------------------------------------------------------- check of the catalogue

/// Why a catalogue entry is disabled in this image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    Missing,
    Duplicate,
    Length { found: u32 },
    Checksum,
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Failure::Missing => write!(f, "no handler has its id"),
            Failure::Duplicate => write!(f, "two handlers have its id"),
            Failure::Length { found } => write!(
                f,
                "its handler is {found} bytes long, not the catalogue's length"
            ),
            Failure::Checksum => write!(f, "its handler's checksum differs from the catalogue"),
        }
    }
}

/// The CRC32 (IEEE, as zlib) of `bytes`.
pub fn crc32(bytes: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut t = [0u32; 256];
        let mut i = 0;
        while i < 256 {
            let mut c = i as u32;
            let mut k = 0;
            while k < 8 {
                c = if c & 1 != 0 {
                    0xedb8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
                k += 1;
            }
            t[i] = c;
            i += 1;
        }
        t
    };
    !bytes.iter().fold(!0u32, |c, &b| {
        TABLE[((c ^ u32::from(b)) & 0xff) as usize] ^ (c >> 8)
    })
}

/// The entry RVA of `e`'s handler, if the scan found it once and its body has the catalogue's
/// length and checksum.
pub fn prove(e: &Entry, scan: &Scan, text: &[u8], text_rva: u32) -> Result<u32, Failure> {
    if scan.duplicates.contains(&e.id) {
        return Err(Failure::Duplicate);
    }
    let f = scan.handlers.get(&e.id).ok_or(Failure::Missing)?;
    // A body that ends before its entry is not a handler of the catalogue.
    let found = f.end.checked_sub(f.entry).ok_or(Failure::Missing)?;
    if found != e.len {
        return Err(Failure::Length { found });
    }
    let at = (f.entry - text_rva) as usize;
    let body = text.get(at..at + found as usize).ok_or(Failure::Missing)?;
    if crc32(body) != e.crc32 {
        return Err(Failure::Checksum);
    }
    Ok(f.entry)
}

// ---------------------------------------------------------------- typed calls

/// A value of a call by id.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// A 32-bit cell. A hash goes in as its bits (`hash as i32`).
    Int(i32),
    Float(f32),
    Bool(bool),
    /// An entity's guid in two cells.
    Entity([u64; 2]),
    Vector([f32; 3]),
    /// The bytes of a buffer. The handler gets a pointer to an aligned copy; the call writes
    /// the copy back after the handler returns.
    Buffer(Vec<u8>),
}

impl Value {
    pub fn kind(&self) -> Kind {
        match self {
            Value::Int(_) => Kind::Int,
            Value::Float(_) => Kind::Float,
            Value::Bool(_) => Kind::Bool,
            Value::Entity(_) => Kind::Entity,
            Value::Vector(_) => Kind::Vector,
            Value::Buffer(b) => Kind::Buffer(b.len()),
        }
    }
}

/// The two cells of a vector: x and y in the first, z in the second.
pub fn pack_vector([x, y, z]: [f32; 3]) -> [u64; 2] {
    [
        u64::from(x.to_bits()) | (u64::from(y.to_bits()) << 32),
        u64::from(z.to_bits()),
    ]
}

/// The value of `kind` in the return cells `cells`.
fn unpack(kind: Kind, cells: &[u64]) -> Value {
    let low = |c: u64| c as u32;
    match kind {
        Kind::Int => Value::Int(low(cells[0]) as i32),
        Kind::Float => Value::Float(f32::from_bits(low(cells[0]))),
        Kind::Bool => Value::Bool(low(cells[0]) != 0),
        Kind::Entity => Value::Entity([cells[0], cells[1]]),
        Kind::Vector => Value::Vector(
            [low(cells[0]), (cells[0] >> 32) as u32, low(cells[1])].map(f32::from_bits),
        ),
        // A return is never a buffer: signatures come from cells, which have no buffer.
        Kind::Buffer(n) => Value::Buffer(vec![0; n]),
    }
}

/// The kinds and the mark of a native that a script can call.
#[derive(Clone, Debug, PartialEq)]
pub struct Signature {
    pub args: Vec<Kind>,
    pub ret: Vec<Kind>,
    /// The handler acts on the running script: the host script that our hook is inside.
    pub host: bool,
}

/// Why a call by id is refused.
#[derive(Clone, Debug, PartialEq)]
pub enum Refusal {
    UnknownId,
    NotProven(Failure),
    Excluded,
    GroupUnknown,
    NoSignature(&'static str),
    WrongArguments {
        expected: Vec<Kind>,
        given: Vec<Kind>,
    },
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::UnknownId => write!(f, "the id is not in the catalogue"),
            Refusal::NotProven(why) => write!(f, "not proven in this image: {why}"),
            Refusal::Excluded => write!(f, "its group is not offered to scripts"),
            Refusal::GroupUnknown => write!(f, "its group is not known, so it is not offered"),
            Refusal::NoSignature(why) => write!(f, "no proven signature: {why}"),
            Refusal::WrongArguments { expected, given } => {
                write!(f, "takes {expected:?}, given {given:?}")
            }
        }
    }
}

/// The kinds of a column of cells, or why it has no proven kinds.
fn kinds(cells: impl Iterator<Item = Cell>) -> Result<Vec<Kind>, &'static str> {
    let mut out = Vec::new();
    let mut cells = cells.peekable();
    while let Some(c) = cells.next() {
        out.push(match c {
            Cell::Int => Kind::Int,
            Cell::Float => Kind::Float,
            Cell::Bool => Kind::Bool,
            Cell::Entity | Cell::Vector => {
                if cells.next() != Some(Cell::Second) {
                    return Err("a 16-byte value without its second cell");
                }
                if c == Cell::Entity {
                    Kind::Entity
                } else {
                    Kind::Vector
                }
            }
            Cell::Text => return Err("a string needs a title string object"),
            Cell::Pointer | Cell::Output => return Err("a pointer to a buffer of unknown size"),
            _ => return Err("a cell of a kind that is not offered"),
        });
    }
    Ok(out)
}

/// The signature from the catalogue, or from the table of our own natives (`OWN`).
fn signature_of(e: &Entry) -> Result<Signature, Refusal> {
    if let Some(o) = own(e.id) {
        return Ok(Signature {
            args: o.args.to_vec(),
            ret: o.ret.to_vec(),
            host: e.host,
        });
    }
    match e.evidence {
        Evidence::Code => {}
        Evidence::Hint => {
            return Err(Refusal::NoSignature(
                "some cells come only from a name hint",
            ));
        }
        Evidence::Open => return Err(Refusal::NoSignature("some cells are not settled")),
    }
    if e.unchecked {
        return Err(Refusal::NoSignature(
            "the handler uses its cells in a way that is not checked",
        ));
    }
    let args = kinds(e.args()).map_err(Refusal::NoSignature)?;
    let ret = kinds(e.ret()).map_err(Refusal::NoSignature)?;
    Ok(Signature {
        args,
        ret,
        host: e.host,
    })
}

/// The handlers of one mapped image, by catalogue entry.
pub struct Natives {
    /// The handler's address for each catalogue entry, or why it is disabled.
    addr: Vec<Result<usize, Failure>>,
}

/// What [`Natives::of_image`] did, for the log.
#[derive(Debug)]
pub struct Report {
    pub proven: usize,
    pub failures: Vec<(u64, Failure)>,
    pub scan: std::time::Duration,
}

impl Natives {
    /// Proves the catalogue against a scan of the image mapped at `base`.
    pub fn new(base: usize, scan: &Scan, text: &[u8], text_rva: u32) -> Self {
        Natives {
            addr: catalogue()
                .iter()
                .map(|e| prove(e, scan, text, text_rva).map(|rva| base + rva as usize))
                .collect(),
        }
    }

    /// Scans the image mapped at `base` and proves the catalogue.
    ///
    /// # Safety
    /// `base` is a mapped PE image: its headers, code section and unwind table are readable.
    pub unsafe fn of_image(base: usize) -> Option<(Self, Report)> {
        /// The loader maps the headers in the image's first page.
        const HEADER_PAGE: usize = 0x1000;
        let start = std::time::Instant::now();
        // SAFETY: the caller's contract.
        let headers = unsafe { std::slice::from_raw_parts(base as *const u8, HEADER_PAGE) };
        let l = layout(headers)?;
        // SAFETY: as above.
        let text = unsafe {
            std::slice::from_raw_parts((base + l.text as usize) as *const u8, l.text_len as usize)
        };
        // SAFETY: as above.
        let pdata = unsafe {
            std::slice::from_raw_parts((base + l.pdata as usize) as *const u8, l.pdata_len as usize)
        };
        let natives = Natives::new(base, &scan(text, l.text, pdata), text, l.text);
        let failures: Vec<(u64, Failure)> = catalogue()
            .iter()
            .zip(&natives.addr)
            .filter_map(|(e, a)| a.err().map(|f| (e.id, f)))
            .collect();
        let report = Report {
            proven: natives.addr.len() - failures.len(),
            failures,
            scan: start.elapsed(),
        };
        Some((natives, report))
    }

    /// The address of `id`'s handler, if it is proven in this image.
    pub fn address(&self, id: u64) -> Result<usize, Refusal> {
        let i = index(id).ok_or(Refusal::UnknownId)?;
        self.addr[i].map_err(Refusal::NotProven)
    }

    /// Calls `id`'s handler with `args` as its argument cells and `ret.len()` result cells, which
    /// it then holds: for a mod, which knows the cells itself. False when `id` is not proven here.
    ///
    /// # Safety
    /// As [`Natives::call`]; each pointer in `args` is valid for what the handler does with it.
    pub unsafe fn call_raw(&self, id: u64, args: &[u64], ret: &mut [u64]) -> bool {
        let Ok(addr) = self.address(id) else { return false };
        if args.len() > ARG_CELLS || ret.len() > RET_CELLS {
            return false;
        }
        // SAFETY: the caller's contract, a proven handler.
        let cells = unsafe { invoke(addr, args, ret.len()) };
        ret.copy_from_slice(&cells[..ret.len()]);
        true
    }

    /// Calls of `id` go to `addr` from now on: the copy of a handler that a detour moved.
    pub(crate) fn redirect(&mut self, id: u64, addr: usize) {
        if let Some(i) = index(id)
            && self.addr[i].is_ok()
        {
            self.addr[i] = Ok(addr);
        }
    }

    /// The signature of `id`, if a script can call it in this image.
    pub fn signature(&self, id: u64) -> Result<Signature, Refusal> {
        let e = &catalogue()[index(id).ok_or(Refusal::UnknownId)?];
        match e.policy {
            Policy::Offered => {}
            Policy::Excluded => return Err(Refusal::Excluded),
            Policy::GroupUnknown => return Err(Refusal::GroupUnknown),
        }
        self.address(id)?;
        signature_of(e)
    }

    /// Calls `id` with `args`. Each buffer in `args` holds what the handler wrote to it.
    ///
    /// # Safety
    /// On the title's script thread, inside a handler (the script tick).
    pub unsafe fn call(&self, id: u64, args: &mut [Value]) -> Result<Vec<Value>, Refusal> {
        let sig = self.signature(id)?;
        // SAFETY: the caller's contract.
        unsafe { self.call_with(id, sig, args) }
    }

    /// Calls our own native `own` with `args`, with the kinds of its entry in `OWN`. The policy of
    /// the catalogue does not apply: our own functions call natives whose group the catalogue
    /// does not know (the script camera), and each of these calls has its undo.
    ///
    /// # Safety
    /// As [`Natives::call`].
    pub unsafe fn call_own(&self, own: &Own, args: &mut [Value]) -> Result<Vec<Value>, Refusal> {
        let e = &catalogue()[index(own.id).ok_or(Refusal::UnknownId)?];
        let sig = Signature {
            args: own.args.to_vec(),
            ret: own.ret.to_vec(),
            host: e.host,
        };
        // SAFETY: the caller's contract.
        unsafe { self.call_with(own.id, sig, args) }
    }

    /// # Safety
    /// As [`Natives::call`]; `sig` is a proven signature of `id`.
    unsafe fn call_with(
        &self,
        id: u64,
        sig: Signature,
        args: &mut [Value],
    ) -> Result<Vec<Value>, Refusal> {
        let given: Vec<Kind> = args.iter().map(Value::kind).collect();
        if given != sig.args {
            return Err(Refusal::WrongArguments {
                expected: sig.args,
                given,
            });
        }
        // u128 has 16-byte alignment, as the title's buffers.
        let mut buffers: Vec<Vec<u128>> = Vec::new();
        let mut cells = Vec::with_capacity(ARG_CELLS);
        for a in args.iter() {
            match a {
                Value::Int(v) => cells.push(u64::from(*v as u32)),
                Value::Float(v) => cells.push(u64::from(v.to_bits())),
                Value::Bool(v) => cells.push(u64::from(*v)),
                Value::Entity(e) => cells.extend(e),
                Value::Vector(v) => cells.extend(pack_vector(*v)),
                Value::Buffer(b) => {
                    let mut store = vec![0u128; b.len().div_ceil(size_of::<u128>())];
                    // SAFETY: `store` holds at least `b.len()` bytes.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            b.as_ptr(),
                            store.as_mut_ptr().cast::<u8>(),
                            b.len(),
                        )
                    };
                    cells.push(store.as_mut_ptr() as u64);
                    buffers.push(store);
                }
            }
        }
        let retc = sig.ret.iter().map(|k| k.cells()).sum();
        // SAFETY: a proven handler (`signature`), the caller's thread, buffers of the signature's sizes.
        let ret = unsafe { invoke(self.address(id)?, &cells, retc) };
        let mut stores = buffers.iter();
        for a in args.iter_mut() {
            if let Value::Buffer(b) = a {
                let store = stores.next().unwrap();
                // SAFETY: as above.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        store.as_ptr().cast::<u8>(),
                        b.as_mut_ptr(),
                        b.len(),
                    )
                };
            }
        }
        let mut at = 0;
        Ok(sig
            .ret
            .iter()
            .map(|&k| {
                let v = unpack(k, &ret[at..]);
                at += k.cells();
                v
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::cheats::script::{Native, OWN};

    const TEXT_RVA: u32 = 0x1000;

    /// A handler as the title has them: push rsi; push rdi; sub rsp, 0x28; the comparison;
    /// mov rsi, rcx; js cold; ret; then the cold block that jumps back after the js.
    fn handler(id: u64) -> Vec<u8> {
        let mut c = vec![0x56, 0x57, 0x48, 0x83, 0xec, 0x28];
        c.extend(CMP_ARGC);
        c.extend([0x48, 0x89, 0xce, 0x78, 0x01, 0xc3]);
        let after = c.len() - 1;
        c.extend([0x48, 0x8b, 0x06, 0x48, 0xb9]);
        c.extend(id.to_le_bytes());
        c.extend([0x48, 0x89, 0x08, 0xeb]);
        c.push((after as isize - (c.len() + 1) as isize) as u8);
        c
    }

    struct Image {
        text: Vec<u8>,
        pdata: Vec<u8>,
    }

    impl Image {
        fn new() -> Self {
            Image {
                text: vec![0xcc; 0x400],
                pdata: Vec::new(),
            }
        }
        fn put(&mut self, at: usize, code: &[u8], unwind: bool) -> Found {
            self.text[at..at + code.len()].copy_from_slice(code);
            let f = Found {
                entry: TEXT_RVA + at as u32,
                end: TEXT_RVA + (at + code.len()) as u32,
            };
            if unwind {
                self.pdata.extend(f.entry.to_le_bytes());
                self.pdata.extend(f.end.to_le_bytes());
                self.pdata.extend([0; 4]);
            }
            f
        }
        fn scan(&self) -> Scan {
            scan(&self.text, TEXT_RVA, &self.pdata)
        }
    }

    #[test]
    fn crc32_is_zlibs() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn the_scan_finds_handlers_in_the_unwind_table_and_leaves_without_it() {
        let mut img = Image::new();
        let a = img.put(0x10, &handler(0xa), true);
        // A leaf: no unwind entry, padding before it.
        let mut leaf = vec![];
        leaf.extend(CMP_ARGC);
        leaf.extend([0x78, 0x01, 0xc3, 0x48, 0x8b, 0x01, 0x48, 0xb8]);
        leaf.extend(0xbu64.to_le_bytes());
        leaf.extend([0x48, 0x89, 0x00, 0xeb]);
        leaf.push((6 - (leaf.len() as isize + 1)) as u8); // back to the ret after the js
        let b = img.put(0x81, &leaf, false);
        // The same id twice.
        img.put(0x100, &handler(0xc), true);
        img.put(0x180, &handler(0xc), true);
        // A cold block that jumps elsewhere is not a handler.
        let mut wrong = handler(0xd);
        *wrong.last_mut().unwrap() ^= 1;
        img.put(0x200, &wrong, true);
        let s = img.scan();
        assert_eq!(s.handlers.get(&0xa), Some(&a));
        assert_eq!(s.handlers.get(&0xb), Some(&b));
        assert_eq!(
            (s.handlers.get(&0xc), s.duplicates.contains(&0xc)),
            (None, true)
        );
        assert_eq!(s.handlers.get(&0xd), None);
        assert_eq!(s.handlers.len(), 2);
    }

    #[test]
    fn the_layout_comes_from_the_headers() {
        let mut h = vec![0u8; 0x400];
        h[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        h[0x80..0x84].copy_from_slice(b"PE\0\0");
        h[0x86..0x88].copy_from_slice(&2u16.to_le_bytes());
        h[0x94..0x96].copy_from_slice(&240u16.to_le_bytes());
        let opt = 0x98;
        h[opt + 112 + 24..opt + 112 + 32].copy_from_slice(&[0x00, 0x50, 0, 0, 0x0c, 0, 0, 0]);
        let sections = opt + 240;
        // .data first (not code), then .text
        h[sections + 36..sections + 40].copy_from_slice(&0xc000_0040u32.to_le_bytes());
        let s = sections + 40;
        h[s + 8..s + 12].copy_from_slice(&0x300u32.to_le_bytes());
        h[s + 12..s + 16].copy_from_slice(&0x1000u32.to_le_bytes());
        h[s + 36..s + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes());
        assert_eq!(
            layout(&h),
            Some(Layout {
                text: 0x1000,
                text_len: 0x300,
                pdata: 0x5000,
                pdata_len: 12
            })
        );
        h[0x80] = 0;
        assert_eq!(layout(&h), None);
    }

    fn entry(id: u64, body: &[u8]) -> Entry {
        Entry {
            id,
            crc32: crc32(body),
            len: body.len() as u32,
            args: "",
            ret: "",
            evidence: Evidence::Code,
            policy: Policy::Offered,
            host: false,
            unchecked: false,
        }
    }

    #[test]
    fn a_handler_passes_only_when_found_once_with_the_length_and_checksum() {
        let mut img = Image::new();
        let code = handler(0xa);
        let f = img.put(0x10, &code, true);
        img.put(0x100, &handler(0xc), true);
        img.put(0x180, &handler(0xc), true);
        let s = img.scan();
        assert_eq!(
            prove(&entry(0xa, &code), &s, &img.text, TEXT_RVA),
            Ok(f.entry)
        );
        assert_eq!(
            prove(&entry(0xb, &code), &s, &img.text, TEXT_RVA),
            Err(Failure::Missing)
        );
        assert_eq!(
            prove(&entry(0xc, &handler(0xc)), &s, &img.text, TEXT_RVA),
            Err(Failure::Duplicate)
        );
        let mut other = code.clone();
        other[0] ^= 1;
        assert_eq!(
            prove(&entry(0xa, &other), &s, &img.text, TEXT_RVA),
            Err(Failure::Checksum)
        );
        assert_eq!(
            prove(&entry(0xa, &code[1..]), &s, &img.text, TEXT_RVA),
            Err(Failure::Length {
                found: code.len() as u32
            })
        );
    }

    #[test]
    fn signatures_come_from_code_evidence_or_our_own_table() {
        let e = |args: &'static str, evidence, unchecked| Entry {
            args,
            ret: "e+",
            evidence,
            unchecked,
            ..entry(1, b"")
        };
        assert_eq!(
            signature_of(&e("ifbv+", Evidence::Code, false)),
            Ok(Signature {
                args: vec![Kind::Int, Kind::Float, Kind::Bool, Kind::Vector],
                ret: vec![Kind::Entity],
                host: false
            })
        );
        assert!(matches!(
            signature_of(&e("i", Evidence::Hint, false)),
            Err(Refusal::NoSignature(_))
        ));
        assert!(matches!(
            signature_of(&e("i", Evidence::Open, false)),
            Err(Refusal::NoSignature(_))
        ));
        assert!(matches!(
            signature_of(&e("i", Evidence::Code, true)),
            Err(Refusal::NoSignature(_))
        ));
        assert_eq!(
            signature_of(&e("s", Evidence::Code, false)),
            Err(Refusal::NoSignature("a string needs a title string object"))
        );
        assert_eq!(
            signature_of(&e("o", Evidence::Code, false)),
            Err(Refusal::NoSignature(
                "a pointer to a buffer of unknown size"
            ))
        );
        // Our coordinates read: the catalogue has the vector only from a name hint.
        let coords = &OWN[Native::Coords as usize];
        let c = &catalogue()[index(coords.id).unwrap()];
        assert_eq!(c.evidence, Evidence::Hint);
        assert_eq!(signature_of(c).unwrap().ret, [Kind::Vector]);
    }

    #[test]
    fn refusals_name_the_reason_before_the_image_is_asked() {
        let none = Natives {
            addr: catalogue().iter().map(|_| Err(Failure::Missing)).collect(),
        };
        assert_eq!(none.signature(0), Err(Refusal::UnknownId));
        let excluded = catalogue()
            .iter()
            .find(|e| e.policy == Policy::Excluded)
            .unwrap();
        assert_eq!(none.signature(excluded.id), Err(Refusal::Excluded));
        let unknown = catalogue()
            .iter()
            .find(|e| e.policy == Policy::GroupUnknown)
            .unwrap();
        assert_eq!(none.signature(unknown.id), Err(Refusal::GroupUnknown));
        let offered = catalogue()
            .iter()
            .find(|e| e.policy == Policy::Offered)
            .unwrap();
        assert_eq!(
            none.signature(offered.id),
            Err(Refusal::NotProven(Failure::Missing))
        );
        assert!(
            Refusal::NotProven(Failure::Checksum)
                .to_string()
                .contains("checksum")
        );
    }

    #[test]
    fn returns_unpack_as_the_handlers_write_them() {
        let [xy, z] = pack_vector([1.5, -2.0, 3.25]);
        assert_eq!(
            unpack(Kind::Vector, &[xy, z]),
            Value::Vector([1.5, -2.0, 3.25])
        );
        assert_eq!(unpack(Kind::Int, &[u64::MAX]), Value::Int(-1));
        assert_eq!(
            unpack(Kind::Float, &[u64::from(0.5f32.to_bits())]),
            Value::Float(0.5)
        );
        assert_eq!(unpack(Kind::Bool, &[1]), Value::Bool(true));
        assert_eq!(unpack(Kind::Entity, &[7, 9]), Value::Entity([7, 9]));
    }

    #[test]
    fn the_cell_buffers_fit_the_widest_handler() {
        assert!(
            catalogue()
                .iter()
                .all(|e| e.args.len() <= ARG_CELLS && e.ret.len() <= RET_CELLS)
        );
    }

    /// The scan and the check against the title's executable (`NATIV64_TITLE_EXE`): each
    /// catalogue entry is found once and proven, our own natives too. Skipped without the file.
    #[test]
    fn the_scan_proves_the_catalogue_in_the_titles_executable() {
        let Some(path) =
            std::env::var_os("NATIV64_TITLE_EXE").filter(|p| std::path::Path::new(p).is_file())
        else {
            eprintln!("skipped: NATIV64_TITLE_EXE does not name the title's executable");
            return;
        };
        let data = std::fs::read(path).unwrap();
        let pe = nativ64_loader::Pe::parse(&data).unwrap();
        let l = layout(&data).unwrap();
        let raw = |rva: u32, len: u32| {
            let s = pe
                .sections
                .iter()
                .find(|s| rva >= s.virtual_address && rva < s.virtual_address + s.raw_size)
                .unwrap();
            let o = (s.raw_offset + rva - s.virtual_address) as usize;
            &data[o..o + len as usize]
        };
        let (text, pdata) = (raw(l.text, l.text_len), raw(l.pdata, l.pdata_len));
        let start = std::time::Instant::now();
        let s = scan(text, l.text, pdata);
        let natives = Natives::new(0, &s, text, l.text);
        let took = start.elapsed();
        eprintln!("scan and check of {} handlers: {took:?}", s.handlers.len());
        assert!(s.duplicates.is_empty());
        assert_eq!(s.handlers.len(), catalogue().len());
        for (e, a) in catalogue().iter().zip(&natives.addr) {
            assert!(a.is_ok(), "{:#018x}: {a:?}", e.id);
        }
        for o in OWN {
            assert!(natives.address(o.id).is_ok(), "{:?}", o.native);
        }
    }
}
