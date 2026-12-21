//! Linux movie address hook, adapted from larp and the earlier Linux port. The
//! title loads its original movie unless the checked key-cap redraw succeeds.
use std::cell::OnceCell;
use std::ffi::{CString, c_char, c_void};
use std::mem::offset_of;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use super::promptfont::Fonts;
use crate::formats::gfx;
use crate::tables::prompts::{Refusal, Style};

/// The size of the buffer a string's text is read into: text of 511 bytes
/// and its NUL at most.
const TEXT_BUFFER_BYTES: usize = 512;
/// The largest movie copied: the icon movie is 28 KB (Series 1.0.2.1), and
/// a larger one costs a copy and a parse on the loading thread for nothing.
const LARGEST_MOVIE_BYTES: usize = 256 << 10;
/// The most distinct icon movies redrawn in one run; the title has one.
const MOST_DRAWN: usize = 8;
/// The most places in the store remembered at once; the oldest go first.
const MOST_STORED: usize = 64;
/// A UI runtime string is a pointer to a block, with flags in these bits
/// (seen in the strings the title passes, Series 1.0.2.1).
const STRING_FLAG_MASK: usize = 3;
/// Where the text starts in a string's block, after a size and a count
/// (seen there too).
const STRING_TEXT_OFFSET_BYTES: usize = 12;

/// A UI runtime string: a pointer to a block, with flags in its low bits.
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
struct UiString(usize);

/// The start of what the UI runtime passes to describe the movie it wants:
/// the kind of request and the movie's name. The parent's path follows, and
/// is not read.
#[repr(C)]
struct Location {
    kind: u32,
    name: UiString,
}

const _: () = assert!(offset_of!(Location, kind) == 0 && offset_of!(Location, name) == 8);

/// The requests the hook acts on, by the kind the record names (seen in the
/// title's requests while its first screen loads, Series 1.0.2.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Request {
    /// Kind 0: the streaming store has just read the movie into memory.
    HandedOver,
    /// Kind 3: a movie loads another movie by name.
    LoadedByAMovie,
}

impl TryFrom<u32> for Request {
    type Error = u32;

    fn try_from(kind: u32) -> Result<Self, u32> {
        match kind {
            0 => Ok(Self::HandedOver),
            3 => Ok(Self::LoadedByAMovie),
            other => Err(other),
        }
    }
}

type BuildAddress = unsafe extern "win64" fn(*mut c_void, *mut UiString, *const Location);
type AssignString = unsafe extern "win64" fn(*mut UiString, *const c_char);

/// The title's own functions, published at load time before guest execution.
struct Title {
    style: Style,
    build_address: BuildAddress,
    assign_string: AssignString,
}

static TITLE: OnceLock<Title> = OnceLock::new();

/// Whether a movie has been answered with a copy yet, so that the first
/// answer is logged.
static SERVED: AtomicBool = AtomicBool::new(false);

/// Warnings logged once each, however often their cause comes back.
#[derive(Clone, Copy, Debug)]
enum Warning {
    Unreadable,
    NothingDrawn,
    TooManyMovies,
}

static WARNED: AtomicU8 = AtomicU8::new(0);

fn warn_once(warning: Warning) {
    let bit = 1 << warning as u8;
    if WARNED.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
        title_log!("prompts: the icon movie keeps its gamepad pictures ({warning:?})");
    }
}

/// A movie the store handed over and our redrawn copy of it.
struct Drawn {
    original: Box<[u8]>,
    redrawn: &'static [u8],
}

/// Where the store keeps a movie we have a redrawn copy of.
struct Stored {
    tag: String,
    address: usize,
    len: usize,
    redrawn: &'static [u8],
}

/// The redrawn movies, one per distinct original; icon movies that could
/// not be redrawn; and where the store keeps each original. A redrawn movie
/// is never freed: the title may read it for as long as it runs.
struct Kept {
    drawn: Vec<Drawn>,
    refused: Vec<Box<[u8]>>,
    stored: Vec<Stored>,
}

/// Held only to look up or change an entry: never across a call into the
/// title, a redraw or a log line.
static KEPT: Mutex<Kept> = Mutex::new(Kept { drawn: Vec::new(), refused: Vec::new(), stored: Vec::new() });

fn kept() -> MutexGuard<'static, Kept> {
    KEPT.lock().unwrap_or_else(PoisonError::into_inner)
}

// The relocated value in the reviewed source's movie-address slot, not just
// any executable address in the image.
const ADDRESS_BUILDER: usize = 0x01a3_0040;

fn map_control(input: nativ64::gameinput::pad::PadControl) -> crate::tables::pad::PadControl {
    use crate::tables::pad::PadControl as Out;
    use nativ64::gameinput::pad::PadControl as In;
    macro_rules! translate { ($($control:ident),*) => { match input { $(In::$control => Out::$control),* } } }
    translate!(
        Menu,
        View,
        A,
        B,
        X,
        Y,
        Up,
        Down,
        Left,
        Right,
        LeftShoulder,
        RightShoulder,
        LeftStick,
        RightStick,
        LeftTrigger,
        RightTrigger,
        LeftStickUp,
        LeftStickDown,
        LeftStickLeft,
        LeftStickRight,
        RightStickUp,
        RightStickDown,
        RightStickLeft,
        RightStickRight
    )
}

pub(super) fn install(base: usize, hash: &str, style: Style) -> Result<&'static str, String> {
    let table = crate::tables::identify(hash).ok_or("no prompt table for build")?.key_prompts;
    let builder = base + ADDRESS_BUILDER;
    let assign = base + table.string_assign.0 as usize;
    if TITLE.get().is_some() {
        return Err("movie hook already installed".into());
    }
    crate::loader::movie_pointer(base + table.movie_address_builder.0 as usize, builder, assign, movie_address as *const () as usize)
        .map_err(|e| e.to_string())?;
    // Loader is single-threaded here; no guest can enter until the provider returns.
    if style == Style::KeyCaps {
        let keys = nativ64::gameinput::pad::prompt_keys()
            .into_iter()
            .map(|(control, keys)| (map_control(control), keys.into_iter().filter_map(nativ64::gameinput::bindings::virtual_key).collect()))
            .collect();
        crate::tables::prompts::use_bound_keys(keys);
    }
    // SAFETY: mapped image and exact function identities checked by movie_pointer.
    let title = unsafe {
        Title {
            style,
            build_address: std::mem::transmute::<usize, BuildAddress>(builder),
            assign_string: std::mem::transmute::<usize, AssignString>(assign),
        }
    };
    assert!(TITLE.set(title).is_ok());
    Ok(if style == Style::PlayStation { "PlayStation symbols" } else { "keyboard key caps" })
}

/// A movie in memory, as the title's address text names it:
/// `memory:$<address, hex>,<length>,<number>:<tag>`.
#[derive(Debug, PartialEq, Eq)]
struct InMemory<'a> {
    address: usize,
    len: usize,
    tag: &'a str,
}

impl<'a> InMemory<'a> {
    /// `None` when the text names no movie, or one shorter than a movie's
    /// header or larger than this module copies.
    fn parse(text: &'a str) -> Option<Self> {
        let (fields, tag) = text.strip_prefix("memory:$")?.split_once(':')?;
        let mut fields = fields.split(',');
        let address = usize::from_str_radix(fields.next()?, 16).ok()?;
        let len: usize = fields.next()?.parse().ok()?;
        (address != 0 && (gfx::HEADER_BYTES..=LARGEST_MOVIE_BYTES).contains(&len)).then_some(Self { address, len, tag })
    }
}

/// The address text for one of our movies, tagged with the name the movie
/// was asked for by. With the store's own tag in the text instead, the
/// title's screen stayed black (Series 1.0.2.1, measured).
fn address_text(movie: &[u8], name: &str) -> Option<CString> {
    CString::new(format!("memory:${:016X},{},0:darner:{name}", movie.as_ptr().addr(), movie.len())).ok()
}

/// The text of a UI runtime string, read into a buffer of our own.
struct UiText {
    bytes: [u8; TEXT_BUFFER_BYTES],
    len: usize,
}

impl UiText {
    fn as_str(&self) -> &str {
        self.bytes.get(..self.len).and_then(|text| std::str::from_utf8(text).ok()).unwrap_or_default()
    }

    /// The text of `string`. `None` when it is empty, does not fit the
    /// buffer with its NUL, or is not UTF-8.
    ///
    /// # Safety
    ///
    /// `string` is a live UI runtime string that no other thread changes.
    unsafe fn read(string: UiString) -> Option<Self> {
        let block = string.0 & !STRING_FLAG_MASK;
        if block == 0 {
            return None;
        }
        let from = block.checked_add(STRING_TEXT_OFFSET_BYTES)? as *const u8;
        let mut text = Self { bytes: [0; TEXT_BUFFER_BYTES], len: 0 };
        for at in 0..TEXT_BUFFER_BYTES {
            // SAFETY: the text ends in a NUL, and the read stops at it.
            let byte = unsafe { from.add(at).read() };
            if byte == 0 {
                text.len = at;
                let valid = std::str::from_utf8(text.bytes.get(..at)?).is_ok();
                return (valid && at > 0).then_some(text);
            }
            *text.bytes.get_mut(at)? = byte;
        }
        None
    }
}

/// The store's memory address is parsed from text; it is not a trusted Rust
/// pointer. A short/inaccessible range keeps the stock movie. Only copy the
/// body after validating the eight-byte header and the bounded declared size.
fn copy_of(memory: &InMemory) -> Option<Box<[u8]>> {
    fn read(addr: usize, bytes: &mut [u8]) -> bool {
        let local = libc::iovec { iov_base: bytes.as_mut_ptr().cast(), iov_len: bytes.len() };
        let remote = libc::iovec { iov_base: addr as *mut c_void, iov_len: bytes.len() };
        unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) == bytes.len() as isize }
    }
    let mut header = [0; gfx::HEADER_BYTES];
    if !read(memory.address, &mut header) || !gfx::names_movie(&header, memory.len) {
        return None;
    }
    let mut copy = vec![0; memory.len];
    copy[..header.len()].copy_from_slice(&header);
    read(memory.address.checked_add(header.len())?, &mut copy[header.len()..]).then(|| copy.into_boxed_slice())
}

/// The redrawn copy of `original`, drawn once for each distinct original.
/// `None` when it is not the icon movie or cannot be drawn; an icon movie
/// that cannot be drawn is remembered, and not tried again.
fn redrawn(style: Style, original: Box<[u8]>) -> Option<&'static [u8]> {
    let drawn_before = |kept: &Kept| kept.drawn.iter().find(|drawn| drawn.original == original).map(|drawn| drawn.redrawn);
    {
        let kept = kept();
        if let Some(redrawn) = drawn_before(&kept) {
            return Some(redrawn);
        }
        if kept.refused.contains(&original) {
            return None;
        }
        if kept.drawn.len() >= MOST_DRAWN {
            drop(kept);
            warn_once(Warning::TooManyMovies);
            return None;
        }
    }
    let fonts = OnceCell::new();
    let glyph = |character| fonts.get_or_init(Fonts::open).glyph(character);
    let warning = match style.checked_redraw(&original, &glyph) {
        Ok(drawn) => {
            let drawn = drawn.into_boxed_slice();
            let mut kept = kept();
            if let Some(redrawn) = drawn_before(&kept) {
                return Some(redrawn);
            }
            if kept.drawn.len() >= MOST_DRAWN {
                return None;
            }
            let redrawn: &'static [u8] = Box::leak(drawn);
            kept.drawn.push(Drawn { original, redrawn });
            drop(kept);
            title_log!("prompts: button labels drawn ({style:?}, {} bytes)", redrawn.len());
            return Some(redrawn);
        }
        Err(Refusal::NotIconMovie) => return None,
        Err(Refusal::Unreadable) => Warning::Unreadable,
        Err(Refusal::NothingDrawn) => Warning::NothingDrawn,
    };
    let mut kept = kept();
    if kept.refused.len() < MOST_DRAWN && !kept.refused.contains(&original) {
        kept.refused.push(original);
    }
    drop(kept);
    warn_once(warning);
    None
}

/// Keeps a redrawn copy of the movie at `memory` when it is the icon movie,
/// and forgets what the store kept under its tag before.
///
/// # Safety
///
/// `memory` names bytes the title holds readable for this call.
unsafe fn keep(memory: &InMemory, style: Style) {
    // SAFETY: forwarded from the caller.
    let redrawn = copy_of(memory).and_then(|bytes| redrawn(style, bytes));
    let mut kept = kept();
    kept.stored.retain(|stored| stored.tag != memory.tag);
    let Some(redrawn) = redrawn else {
        return;
    };
    if kept.stored.len() >= MOST_STORED {
        kept.stored.remove(0);
    }
    kept.stored.push(Stored { tag: memory.tag.to_owned(), address: memory.address, len: memory.len, redrawn });
}

/// The redrawn copy of the movie the store keeps at `memory`.
fn served(memory: &InMemory) -> Option<&'static [u8]> {
    kept()
        .stored
        .iter()
        .find(|stored| stored.tag == memory.tag && stored.address == memory.address && stored.len == memory.len)
        .map(|stored| stored.redrawn)
}

/// Answers a movie that loads the icon movie by name with our copy.
fn serve(title: &Title, out: *mut UiString, name: UiString, memory: &InMemory) {
    let Some(movie) = served(memory) else {
        return;
    };
    // SAFETY: the name in the caller's record, owned by the caller.
    let Some(text) = unsafe { UiText::read(name) }.and_then(|name| address_text(movie, name.as_str())) else {
        return;
    };
    // SAFETY: the title's own string assignment on the answer string, the
    // way the title's function has just assigned it; the text is copied.
    unsafe { (title.assign_string)(out, text.as_ptr()) };
    if !SERVED.swap(true, Ordering::Relaxed) {
        title_log!("prompts: the title loaded the redrawn icon movie ({:?})", title.style);
    }
}

/// The title's movie address function, with the icon movie's address
/// replaced by our copy's.
///
/// The UI runtime calls it from any thread that loads a movie. It takes the
/// [`KEPT`] lock to look up or change an entry, and redraws a movie the
/// store hands over outside it.
unsafe extern "win64" fn movie_address(this: *mut c_void, out: *mut UiString, location: *const Location) {
    let Some(title) = TITLE.get() else {
        return;
    };
    // SAFETY: the title's own function with the title's own arguments.
    unsafe { (title.build_address)(this, out, location) };
    if out.is_null() || location.is_null() {
        return;
    }
    // SAFETY: the caller's record and its answer string, which the caller
    // owns for this call.
    let (Location { kind, name }, answer) = unsafe { (location.read_unaligned(), out.read_unaligned()) };
    let Ok(request) = Request::try_from(kind) else {
        return;
    };
    // SAFETY: the answer the title has just assigned, owned by the caller.
    let Some(answer) = (unsafe { UiText::read(answer) }) else {
        return;
    };
    let Some(memory) = InMemory::parse(answer.as_str()) else {
        return;
    };
    match request {
        // SAFETY: the store has just read the movie into the bytes it names.
        Request::HandedOver => unsafe { keep(&memory, title.style) },
        Request::LoadedByAMovie => serve(title, out, name, &memory),
    }
}

#[cfg(test)]
mod tests {

    use super::{InMemory, LARGEST_MOVIE_BYTES, Request, TEXT_BUFFER_BYTES, UiString, UiText, address_text};

    /// A UI runtime string block: twelve bytes of header, then the text and
    /// its NUL, in words so that it is aligned like the title's.
    fn block(text: &[u8]) -> Vec<u64> {
        let mut bytes = vec![0u8; 12];
        bytes.extend(text);
        bytes.push(0);
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        let (words, _) = bytes.as_chunks::<8>();
        words.iter().map(|word| u64::from_le_bytes(*word)).collect()
    }

    fn string(block: &[u64]) -> UiString {
        UiString(block.as_ptr().addr())
    }

    #[test]
    fn an_address_in_memory_gives_its_address_length_and_tag() {
        assert_eq!(
            InMemory::parse("memory:$00000000DEADBEEF,300,0:tag-one"),
            Some(InMemory { address: 0xDEAD_BEEF, len: 300, tag: "tag-one" })
        );
    }

    #[test]
    fn other_addresses_are_not_in_memory() {
        for text in [
            "disk:/our/movie",
            "memory:$0000000000000000,10,0:tag",
            "memory:$00000000DEADBEEF,0,0:tag",
            "memory:$00000000DEADBEEF,7,0:tag",
            "memory:$00000000DEADBEEF,ten,0:tag",
            "memory:$00000000DEADBEEF,10,0",
            "memory:$XYZ,10,0:tag",
        ] {
            assert_eq!(InMemory::parse(text), None, "{text}");
        }
        let too_large = format!("memory:$00000000DEADBEEF,{},0:tag", LARGEST_MOVIE_BYTES + 1);
        assert_eq!(InMemory::parse(&too_large), None);
        assert!(InMemory::parse("memory:$00000000DEADBEEF,8,0:tag").is_some());
    }

    #[test]
    fn our_address_text_parses_back_to_our_movie() {
        let movie = [1u8; 9];

        let text = address_text(&movie, "our.movie").unwrap();

        assert_eq!(
            InMemory::parse(text.to_str().unwrap()),
            Some(InMemory { address: movie.as_ptr().addr(), len: 9, tag: "darner:our.movie" })
        );
    }

    #[test]
    fn a_string_gives_its_text_whatever_its_flag_bits() {
        let block = block(b"memory:$1,2,0:tag");

        // SAFETY: the block is ours and ends in a NUL.
        let read = unsafe { UiText::read(UiString(block.as_ptr().addr() | 2)) };

        assert_eq!(read.as_ref().map(UiText::as_str), Some("memory:$1,2,0:tag"));
    }

    #[test]
    fn a_null_an_empty_an_overlong_or_a_wrapping_string_gives_nothing() {
        let empty = block(b"");
        let longest = block(&[b'a'; TEXT_BUFFER_BYTES - 1]);
        let overlong = block(&[b'a'; TEXT_BUFFER_BYTES]);

        // SAFETY: a null string and one whose text would start past the end
        // of the address space are not read; the blocks are ours, end in a
        // NUL and are read no further than it.
        let read = unsafe {
            [
                UiText::read(UiString(1)).is_some(),
                UiText::read(UiString(usize::MAX)).is_some(),
                UiText::read(string(&empty)).is_some(),
                UiText::read(string(&longest)).is_some(),
                UiText::read(string(&overlong)).is_some(),
            ]
        };

        assert_eq!(read, [false, false, false, true, false]);
    }

    #[test]
    fn only_two_kinds_of_request_are_acted_on() {
        assert_eq!(Request::try_from(0), Ok(Request::HandedOver));
        assert_eq!(Request::try_from(3), Ok(Request::LoadedByAMovie));
        for kind in [1, 2, 4, u32::MAX] {
            assert_eq!(Request::try_from(kind), Err(kind));
        }
    }

    #[test]
    fn invalid_memory_or_non_icon_movie_cannot_be_served() {
        let mut m = InMemory::parse("memory:$1,13,0:fixture").unwrap();
        assert!(super::copy_of(&m).is_none());
        let other = [&b"GFX\x0b"[..], &13u32.to_le_bytes(), &[0; 5]].concat();
        m.address = other.as_ptr().addr();
        assert_eq!(&*super::copy_of(&m).unwrap(), &other);
        unsafe { super::keep(&m, super::Style::KeyCaps) };
        assert!(super::served(&m).is_none());
    }

    #[test]
    fn custom_keys_keep_their_control_and_mouse_identity() {
        use nativ64::gameinput::{
            bindings::{BTN_LEFT, virtual_key},
            pad::PadControl as C,
        };
        assert_eq!(super::map_control(C::RightTrigger), crate::tables::pad::PadControl::RightTrigger);
        assert_eq!(virtual_key(BTN_LEFT), Some(1));
        assert_eq!(virtual_key(34), Some(b'G'));
        assert_eq!(virtual_key(1000), None);
    }
}
