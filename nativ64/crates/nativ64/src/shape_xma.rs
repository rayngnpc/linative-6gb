//! SHAPE's XMA decoder, as the title sees it: enabled XMA contexts are decoded on a thread of
//! ours into their output rings, the way the processor does. The bitstream decoder itself is
//! not here: it is a hook ([`set_codec`]) that a build may fill. Without one, contexts are left
//! alone as before (their rings are never written: XMA voices stay silent).
//!
//! An XMA context is 16 words in the context array (`AcpHalAllocateShapeContexts`, kind 4).
//! The fields used, as VIctory documents them (facts only; see `docs/audio.md`):
//!
//! | word | bits | field |
//! |------|------|-------|
//! | 0 | 0-11 | input 0 size in 2 KiB packets |
//! | 0 | 12-19 | loops left (255: forever) |
//! | 0 | 20-21 | which inputs are valid |
//! | 0 | 22-26 | output ring size in 256-byte blocks |
//! | 0 | 27-31 | write block (ours) |
//! | 1 | 0-11 | input 1 size |
//! | 1 | 12-13 | subframes of the loop's last frame kept, minus one |
//! | 1 | 17-19 | subframes skipped at the loop's start |
//! | 1 | 24-26 | subframes skipped at the stream's start |
//! | 1 | 27-28 | sample rate: 24, 32, 44.1, 48 kHz |
//! | 1 | 29 | stereo |
//! | 1 | 31 | output writable (cleared by us when the ring is full) |
//! | 2 | 0-25 | read position in bits; 26-30 error status; 31 error |
//! | 3 | 0-25 | loop start in bits |
//! | 4 | 0-25 | loop end in bits; 31 current input |
//! | 5, 6 | | device addresses of inputs 0 and 1 |
//! | 7 | | device address of the output ring |
//! | 8 | | device address of the overlap buffer (256 bytes mono, 512 stereo) |
//! | 9 | 0-4 | read block (the title's, moved by command 18) |
//!
//! The ring holds 16-bit PCM, channels interleaved. Commands (HAL `SubmitCommand`, data words):
//! 5 enable context `w0`, 6 enable every context set in the bit mask `w0..`, 7 and 8 disable
//! likewise, 18 advance context `w0`'s read block by `w1`. With `NATIV64_XMA_UPDATES=1` also 14
//! (fields of a context, by mask, from a context image), 19 (an input's size and address), 27
//! (a table of entries) and the XMA part of 20 (tables for every unit).
//!
//! The overlap buffer (word 8) is the processor's working memory for a context: what the last
//! frame leaves to be added to the next one. Titles chain several contexts for one voice and
//! hand the buffer from each to the next, so the next context goes on where the last one
//! stopped. Ours keeps the decoder itself: when a context's inputs run out, its decoder is put
//! aside and the buffer gets a tag and a number naming it (8 bytes, well inside the console's
//! size); a context enabled with that tag in its buffer decodes on with that decoder, so the
//! seam is the one decoding all of it would give. The tag is taken once. Without a buffer, or
//! with `NATIV64_XMA_OVERLAP=0`, a context starts from a cold decoder and its inputs' end
//! writes the overlap's tail, as before.
//!
//! Shortcut: a voice that ends on a context with a buffer no context goes on from loses that
//! tail, half a frame (5 ms at 48 kHz).

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::{Mutex, MutexGuard, OnceLock, RwLock};
use std::time::Duration;

pub const PACKET_BYTES: usize = 2048;
/// Samples per channel in a subframe, the unit of skips and loop ends.
pub const SUBFRAME: usize = 128;
const BLOCK_BYTES: usize = 256;
/// 16-bit samples in one ring block (all channels).
const BLOCK_SAMPLES: usize = BLOCK_BYTES / 2;
const RATES: [u32; 4] = [24_000, 32_000, 44_100, 48_000];
/// Error status: the input ran out.
const INPUT_ENDED: u32 = 4;
/// Frames decoded per block at most before a voice yields (a voice whose frames decode to
/// nothing cannot hold the pass).
const STEPS_PER_BLOCK: usize = 8;

pub const CMD_ENABLE: u32 = 5;
pub const CMD_ENABLE_MASK: u32 = 6;
pub const CMD_DISABLE: u32 = 7;
pub const CMD_DISABLE_MASK: u32 = 8;
pub const CMD_ADVANCE_READ: u32 = 18;
/// Context updates (`NATIV64_XMA_UPDATES`): one context's fields chosen by a mask, one input's
/// size and address, every unit's contexts from tables (only the XMA part is read), and XMA
/// contexts from a table.
pub const CMD_UPDATE: u32 = 14;
pub const CMD_UPDATE_INPUT: u32 = 19;
pub const CMD_UPDATE_ALL: u32 = 20;
pub const CMD_UPDATE_TABLE: u32 = 27;

/// `NATIV64_XMA_UPDATES=1` (read once): commands 14, 19, 20 and 27 change the XMA contexts they
/// name. Unset, they are only acknowledged, as before.
fn updates_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("NATIV64_XMA_UPDATES").is_some_and(|v| v == "1"))
}

/// Fields of a context that command 14 copies, by its mask bit: (word, first bit, bits).
const UPDATE_FIELDS: [(u32, usize, u32, u32); 25] = [
    (1 << 0, 0, 0, 12),  // input 0 size
    (1 << 1, 1, 0, 12),  // input 1 size
    (1 << 2, 0, 12, 8),  // loops left
    (1 << 3, 0, 20, 2),  // both valid-input bits
    (1 << 4, 0, 20, 1),  // input 0 valid
    (1 << 5, 0, 21, 1),  // input 1 valid
    (1 << 6, 0, 22, 5),  // ring size
    (1 << 7, 1, 12, 2),  // loop's last subframe
    (1 << 8, 1, 17, 3),  // loop-start skip
    (1 << 9, 1, 20, 4),  // subframes per pass
    (1 << 10, 1, 24, 3), // start skip
    (1 << 11, 1, 27, 2), // sample rate
    (1 << 12, 1, 29, 1), // stereo
    (1 << 13, 1, 31, 1), // ring writable
    (1 << 14, 2, 0, 26), // read position
    (1 << 15, 3, 0, 26), // loop start
    (1 << 16, 4, 0, 26), // loop end
    (1 << 17, 4, 26, 5), // packet metadata
    (1 << 18, 4, 31, 1), // current input
    (1 << 19, 5, 0, 32), // input 0 address
    (1 << 20, 6, 0, 32), // input 1 address
    (1 << 21, 7, 0, 32), // ring address
    (1 << 22, 8, 0, 32), // overlap buffer address
    (1 << 23, 9, 0, 5),  // read block
    (1 << 24, 0, 27, 5), // write block
];

/// Contexts changed by the update commands, and one line the first time each command runs.
pub static XMA_UPDATED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn note_update(cmd: u32, contexts: u64) {
    static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    XMA_UPDATED.fetch_add(contexts, Ordering::Relaxed);
    let bit = 1u32 << (cmd & 31);
    if SEEN.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
        eprintln!(
            "nativ64: audio: xma: first command {cmd} carried out, {contexts} context(s) changed \
             (NATIV64_XMA_UPDATES=1)"
        );
    }
}

// ------------------------------------------------------------------ the hook

/// One frame's bits, gathered out of its packets.
pub struct Frame {
    /// From the frame's length field on, most significant bit first.
    pub data: Vec<u8>,
    pub bits: usize,
    /// Bit offset in the input where it starts, and where the next frame starts (`None` when
    /// the input has no further frame).
    pub start: usize,
    pub next: Option<usize>,
}

/// An XMA frame decoder for one context.
pub trait Decoder: Send {
    /// Appends the frame's samples (interleaved); false if the frame did not decode (whatever
    /// it appended stands).
    fn decode(&mut self, frame: &Frame, out: &mut Vec<i16>) -> bool;
    /// Appends what the overlap still holds and forgets it.
    fn flush(&mut self, out: &mut Vec<i16>);
}

/// The XMA bitstream: packet framing and frame decoding.
pub trait Codec: Sync {
    /// The bit, counted from the packet's payload (after its 32-bit header), where the first
    /// frame starting in the packet at the beginning of `input` begins.
    fn first_frame_bit(&self, input: &[u8]) -> Option<usize>;
    /// The frame starting at bit `at` of `input` (whole packets of one stream).
    fn read_frame(&self, input: &[u8], at: usize) -> Option<Frame>;
    fn decoder(&self, channels: usize, rate: u32) -> Box<dyn Decoder>;
}

static CODEC: OnceLock<&'static dyn Codec> = OnceLock::new();

/// Installs the XMA decoder; false if one was installed already.
pub fn set_codec(c: &'static dyn Codec) -> bool {
    CODEC.set(c).is_ok()
}

fn codec() -> Option<&'static dyn Codec> {
    CODEC.get().copied()
}

/// `NATIV64_XMA_CROSS=1` (read once): a frame cut by the end of one input goes on in the
/// other input when that one is valid, as the console's decoder reads it, instead of being
/// dropped with the rest of the input.
fn cross_inputs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("NATIV64_XMA_CROSS").is_some_and(|v| v == "1");
        if on {
            eprintln!(
                "nativ64: audio: xma: a frame cut by the end of an input goes on in the other \
                 input (NATIV64_XMA_CROSS=1)"
            );
        }
        on
    })
}

/// Frames read across the two inputs (`NATIV64_XMA_CROSS`), and frames that were cut by the
/// end of an input and could not be read (dropped, with the switch or without).
pub static XMA_JOINED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static XMA_CUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Packets of the other input read to finish a frame: an XMA frame is shorter than 4 KiB.
const JOIN_PACKETS: usize = 3;

/// `NATIV64_XMA_OVERLAP=0` (read once): overlap buffers are not used; each context starts from
/// a cold decoder and writes the overlap's tail at its end, as before 2026-12-06. Any other
/// value, or none, keeps a voice's decoder across its contexts (see the module's notes).
fn overlap_carried() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("NATIV64_XMA_OVERLAP").is_none_or(|v| v != "0");
        if !on {
            eprintln!(
                "nativ64: audio: xma: overlap buffers not used, every context starts from a cold \
                 decoder (NATIV64_XMA_OVERLAP=0)"
            );
        }
        on
    })
}

/// What ours writes at the start of an overlap buffer: this tag, then the number of the decoder
/// kept for it (little-endian). The console's buffer is 256 bytes or more.
const CARRY_TAG: [u8; 4] = *b"n64o";
const CARRY_BYTES: usize = 8;
/// Decoders kept at most; the oldest goes first. As many as the processor has contexts.
const CARRY_LIMIT: usize = 512;

/// Overlap buffers that got a decoder for the next context, and contexts that went on from one.
pub static XMA_CARRIED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static XMA_RESUMED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A decoder put aside when its context's inputs ran out, for the context that goes on from
/// its overlap buffer.
struct Carried {
    decoder: Box<dyn Decoder>,
    channels: usize,
    rate: u32,
    /// The device address of the buffer it was left in.
    buffer: u32,
}

struct Carries {
    /// The last number handed out (0 is never one).
    last: u32,
    kept: BTreeMap<u32, Carried>,
}

static CARRIES: Mutex<Carries> = Mutex::new(Carries {
    last: 0,
    kept: BTreeMap::new(),
});

/// `NATIV64_XMA_DUMP=<folder>` (read once): the context words (`NN-<index>.ctx`, 64 bytes)
/// and input 0 (`.xma`) of the first 32 contexts enabled are saved there, to test the decoder
/// on a title's streams outside the title (`victory-formats`' `walks_saved_streams` reads such
/// a folder). From larp's `LARP_XMA_DUMP`. Unset: nothing is written.
fn dump_input(index: u32, c: Ctx) {
    static DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let Some(dir) = DIR.get_or_init(|| std::env::var_os("NATIV64_XMA_DUMP").map(Into::into)) else {
        return;
    };
    let n = COUNT.fetch_add(1, Ordering::Relaxed);
    if n >= 32 {
        return;
    }
    let wrote = save_context(dir, n, index, c);
    if n == 0 || wrote.is_err() {
        eprintln!(
            "nativ64: audio: xma: context {index} saved to {}: {} (NATIV64_XMA_DUMP, the first \
             32 contexts)",
            dir.display(),
            match wrote {
                Ok(bytes) => format!("{bytes} bytes of input"),
                Err(e) => e.to_string(),
            }
        );
    }
}

/// Writes context `c`'s words and input 0 into `dir` as the `n`th saved; the input's bytes.
fn save_context(dir: &std::path::Path, n: u32, index: u32, c: Ctx) -> std::io::Result<usize> {
    let words: Vec<u8> = (0..16).flat_map(|w| c.word(w).to_le_bytes()).collect();
    let (address, packets) = c.input(0);
    let len = packets as usize * PACKET_BYTES;
    let input = crate::acphal::device_bytes(address, len)
        // SAFETY: `device_bytes` checked that one heap region holds all of it.
        .map(|p| unsafe { std::slice::from_raw_parts(p, len) }.to_vec())
        .unwrap_or_default();
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join(format!("{n:02}-{index}.ctx")), words)?;
    std::fs::write(dir.join(format!("{n:02}-{index}.xma")), &input)?;
    Ok(input.len())
}

/// Puts the voice's decoder aside for the context that goes on from `c`'s overlap buffer, and
/// tags the buffer; false (and the decoder stays) when there is no decoder or no buffer, or the
/// buffer is not in the APU heap.
fn save_carry(c: Ctx, v: &mut Voice) -> bool {
    let buffer = c.word(8);
    if buffer == 0 || v.decoder.is_none() {
        return false;
    }
    let Some(at) = crate::acphal::device_bytes(buffer, CARRY_BYTES) else {
        return false;
    };
    let mut k = lock(&CARRIES);
    k.last = k.last.wrapping_add(1).max(1);
    let id = k.last;
    // One decoder per buffer: a buffer tagged again names only its newest.
    k.kept.retain(|_, e| e.buffer != buffer);
    while k.kept.len() >= CARRY_LIMIT {
        k.kept.pop_first();
    }
    let decoder = v.decoder.take().expect("checked above");
    k.kept.insert(
        id,
        Carried {
            decoder,
            channels: c.channels(),
            rate: c.rate(),
            buffer,
        },
    );
    let mut tag = [0u8; CARRY_BYTES];
    tag[..4].copy_from_slice(&CARRY_TAG);
    tag[4..].copy_from_slice(&id.to_le_bytes());
    // SAFETY: `device_bytes` checked that the heap holds these 8 bytes.
    unsafe { at.cast::<[u8; CARRY_BYTES]>().write_unaligned(tag) };
    v.carried = Some(id);
    XMA_CARRIED.fetch_add(1, Ordering::Relaxed);
    true
}

/// The decoder `c`'s overlap buffer names, if one was kept for a context of the same channels
/// and rate. The tag is cleared, so a buffer is gone on from once.
fn resume_carry(c: Ctx) -> Option<Box<dyn Decoder>> {
    let buffer = c.word(8);
    if buffer == 0 {
        return None;
    }
    let at = crate::acphal::device_bytes(buffer, CARRY_BYTES)?;
    // SAFETY: `device_bytes` checked that the heap holds these 8 bytes.
    let tag = unsafe { at.cast::<[u8; CARRY_BYTES]>().read_unaligned() };
    if tag[..4] != CARRY_TAG {
        return None;
    }
    // SAFETY: as above.
    unsafe {
        at.cast::<[u8; CARRY_BYTES]>()
            .write_unaligned([0; CARRY_BYTES])
    };
    let id = u32::from_le_bytes(tag[4..].try_into().unwrap());
    let e = lock(&CARRIES).kept.remove(&id)?;
    (e.channels == c.channels() && e.rate == c.rate()).then_some(e.decoder)
}

// ------------------------------------------------------------------ contexts

/// The words of one context in title memory, read and written as the hardware does (volatile;
/// the title touches them at the same time).
#[derive(Clone, Copy)]
struct Ctx(*mut u32);

impl Ctx {
    fn word(self, w: usize) -> u32 {
        // SAFETY: one of the 16 words of a context in the live context array.
        unsafe { self.0.add(w).read_volatile() }
    }
    fn set_word(self, w: usize, v: u32) {
        // SAFETY: as above.
        unsafe { self.0.add(w).write_volatile(v) }
    }
    fn bits(self, w: usize, lo: u32, n: u32) -> u32 {
        (self.word(w) >> lo) & (u32::MAX >> (32 - n))
    }
    fn set_bits(self, w: usize, lo: u32, n: u32, v: u32) {
        let mask = (u32::MAX >> (32 - n)) << lo;
        self.set_word(w, (self.word(w) & !mask) | ((v << lo) & mask));
    }

    fn channels(self) -> usize {
        1 + self.bits(1, 29, 1) as usize
    }
    fn rate(self) -> u32 {
        RATES[self.bits(1, 27, 2) as usize]
    }
    fn ring_blocks(self) -> u32 {
        self.bits(0, 22, 5)
    }
    fn writable(self) -> bool {
        self.bits(1, 31, 1) == 1
    }
    fn set_writable(self, on: bool) {
        self.set_bits(1, 31, 1, on as u32)
    }
    fn write_block(self) -> u32 {
        self.bits(0, 27, 5)
    }
    fn set_write_block(self, b: u32) {
        self.set_bits(0, 27, 5, b)
    }
    fn read_block(self) -> u32 {
        self.bits(9, 0, 5)
    }
    fn set_read_block(self, b: u32) {
        self.set_bits(9, 0, 5, b)
    }
    fn valid_inputs(self) -> u32 {
        self.bits(0, 20, 2)
    }
    fn drop_input(self, i: u32) {
        self.set_bits(0, 20 + i, 1, 0)
    }
    fn current_input(self) -> u32 {
        self.bits(4, 31, 1)
    }
    fn set_current_input(self, i: u32) {
        self.set_bits(4, 31, 1, i)
    }
    /// Device address (packet aligned) and size in packets of input `i`.
    fn input(self, i: u32) -> (u32, u32) {
        match i {
            0 => (self.word(5) & !0x7FF, self.bits(0, 0, 12)),
            _ => (self.word(6) & !0x7FF, self.bits(1, 0, 12)),
        }
    }
    fn read_bit(self) -> usize {
        self.bits(2, 0, 26) as usize
    }
    fn set_read_bit(self, b: usize) {
        self.set_bits(2, 0, 26, b as u32)
    }
    fn error_status(self) -> u32 {
        self.bits(2, 26, 5)
    }
    fn clear_error(self) {
        self.set_bits(2, 26, 6, 0)
    }
    fn set_ended(self) {
        self.set_bits(2, 26, 5, INPUT_ENDED);
        self.set_bits(2, 31, 1, 1);
    }
    fn loops_left(self) -> u32 {
        self.bits(0, 12, 8)
    }
    fn set_loops_left(self, n: u32) {
        self.set_bits(0, 12, 8, n)
    }
    fn loop_start(self) -> usize {
        self.bits(3, 0, 26) as usize
    }
    fn loop_end(self) -> usize {
        self.bits(4, 0, 26) as usize
    }
    fn loop_end_subframes(self) -> usize {
        self.bits(1, 12, 2) as usize + 1
    }
    fn loop_skip_subframes(self) -> usize {
        self.bits(1, 17, 3) as usize
    }
    fn start_skip_subframes(self) -> usize {
        self.bits(1, 24, 3) as usize
    }
}

/// An enabled context's decoding state.
struct Voice {
    decoder: Option<Box<dyn Decoder>>,
    /// Decoded samples not yet in the ring (interleaved).
    pending: VecDeque<i16>,
    /// Samples per channel still to drop from the front of the next frames.
    skip: usize,
    /// The inputs ran out and the tail was flushed; waiting for a new input.
    ended: bool,
    /// The end of one input and the start of the other, put together to read a frame that
    /// crosses them (kept, so it is allocated once).
    join: Vec<u8>,
    /// The number of the decoder this context put aside at its end (`save_carry`), taken back
    /// if the title hands it another input instead.
    carried: Option<u32>,
}

struct Contexts {
    /// Host address of the context array, and one slot per context (each its own lock, so a
    /// command for one voice never waits for another to decode).
    array: usize,
    voices: Vec<Mutex<Option<Voice>>>,
}

static CONTEXTS: RwLock<Contexts> = RwLock::new(Contexts {
    array: 0,
    voices: Vec::new(),
});

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The XMA context array changed: `count` contexts at host address `array` (0 when released).
pub fn set_array(array: usize, count: u32) {
    let mut c = CONTEXTS.write().unwrap_or_else(|e| e.into_inner());
    c.array = array;
    c.voices = (0..count).map(|_| Mutex::new(None)).collect();
    lock(&CARRIES).kept.clear();
    crate::audio_out::XMA_VOICES.store(0, Ordering::Relaxed);
}

impl Contexts {
    fn ctx(&self, i: u32) -> Option<Ctx> {
        ((i as usize) < self.voices.len() && self.array != 0)
            .then(|| Ctx((self.array + i as usize * 64) as *mut u32))
    }

    /// `overlap`: see [`overlap_carried`].
    fn enable(&self, i: u32, overlap: bool) {
        let Some(c) = self.ctx(i) else { return };
        let mut v = lock(&self.voices[i as usize]);
        c.clear_error();
        if v.is_none() {
            crate::audio_out::XMA_VOICES.fetch_add(1, Ordering::Relaxed);
        }
        dump_input(i, c);
        // Going on from the context before it, when that one left its decoder in the buffer.
        let decoder = if overlap { resume_carry(c) } else { None };
        if decoder.is_some() {
            XMA_RESUMED.fetch_add(1, Ordering::Relaxed);
        }
        *v = Some(Voice {
            decoder,
            pending: VecDeque::new(),
            skip: c.start_skip_subframes() * SUBFRAME,
            ended: false,
            join: Vec::new(),
            carried: None,
        });
    }

    fn disable(&self, i: u32) {
        if self.ctx(i).is_some() && lock(&self.voices[i as usize]).take().is_some() {
            crate::audio_out::XMA_VOICES.fetch_sub(1, Ordering::Relaxed);
        }
    }

    fn advance_read(&self, i: u32, blocks: u32) {
        let Some(c) = self.ctx(i) else { return };
        // The decoder thread writes the same words: under the voice's lock.
        let _v = lock(&self.voices[i as usize]);
        let size = c.ring_blocks().max(1);
        c.set_read_block((c.read_block() % size + blocks % size) % size);
        if blocks > 0 {
            c.set_writable(true);
        }
    }

    /// Command 14: the fields `mask` names, copied from the 64-byte context at device address
    /// `from`.
    fn update(&self, i: u32, mask: u32, from: u32) -> u64 {
        let Some(c) = self.ctx(i) else { return 0 };
        let Some(src) = crate::acphal::device_bytes(from, 64) else {
            return 0;
        };
        let _v = lock(&self.voices[i as usize]);
        // SAFETY: 64 bytes of the APU heap; read as unaligned words.
        let word = |w: usize| unsafe { src.add(w * 4).cast::<u32>().read_unaligned() };
        for &(flag, w, lo, n) in &UPDATE_FIELDS {
            if mask & flag != 0 {
                let v = (word(w) >> lo) & (u32::MAX >> (32 - n));
                c.set_bits(w, lo, n, v);
            }
        }
        1
    }

    /// Command 19: input `input`'s size (in packets) and address, each when asked.
    fn update_input(
        &self,
        i: u32,
        input: u32,
        packets: u32,
        set_size: u32,
        set_at: u32,
        at: u32,
    ) -> u64 {
        let Some(c) = self.ctx(i) else { return 0 };
        if input > 1 {
            return 0;
        }
        let _v = lock(&self.voices[i as usize]);
        if set_size == 1 {
            c.set_bits(input as usize, 0, 12, packets);
        }
        if set_at == 1 {
            c.set_word(5 + input as usize, at);
        }
        1
    }

    /// Commands 20 and 27: `count` entries of 20 bytes at device address `entries` (context,
    /// two input addresses, two input sizes, read block, valid inputs ORed in), each in turn,
    /// or when `indices` count is not 0, the entries its 16-bit indices name.
    fn update_table(&self, count: u32, entries: u32, index_count: u32, indices: u32) -> u64 {
        const ENTRY: u32 = 20;
        let (n, indexed) = if index_count != 0 {
            (index_count.min(4096), true)
        } else {
            (count.min(4096), false)
        };
        let mut changed = 0;
        for k in 0..n {
            let e = if indexed {
                let Some(p) = crate::acphal::device_bytes(indices.wrapping_add(2 * k), 2) else {
                    break;
                };
                // SAFETY: two bytes of the APU heap.
                u32::from(unsafe { p.cast::<u16>().read_unaligned() })
            } else {
                k
            };
            let Some(p) =
                crate::acphal::device_bytes(entries.wrapping_add(e * ENTRY), ENTRY as usize)
            else {
                break;
            };
            // SAFETY: 20 bytes of the APU heap.
            let b = unsafe { std::slice::from_raw_parts(p, ENTRY as usize) };
            let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
            let u16_at = |o: usize| u32::from(u16::from_le_bytes([b[o], b[o + 1]]));
            let i = u32_at(0);
            let Some(c) = self.ctx(i) else { continue };
            let _v = lock(&self.voices[i as usize]);
            c.set_word(5, u32_at(4));
            c.set_word(6, u32_at(8));
            c.set_bits(0, 0, 12, u16_at(12));
            c.set_bits(1, 0, 12, u16_at(14));
            let read = u16_at(16) & 31;
            if read != c.read_block() {
                // The title took blocks: the ring has room again, as after command 18.
                c.set_read_block(read);
                c.set_writable(true);
            }
            c.set_bits(0, 20, 2, c.valid_inputs() | (u16_at(18) & 3));
            changed += 1;
        }
        changed
    }

    /// Fills every enabled context's ring as far as it has room. `cross`: see
    /// [`cross_inputs`]; `overlap`: see [`overlap_carried`].
    fn pump(&self, codec: &dyn Codec, cross: bool, overlap: bool) {
        for i in 0..self.voices.len() as u32 {
            let Some(c) = self.ctx(i) else { continue };
            if let Some(v) = lock(&self.voices[i as usize]).as_mut() {
                fill(codec, i, c, v, cross, overlap);
            }
        }
    }
}

/// Writes whole blocks into the ring until it is full or the input has nothing more. A short
/// last block (the stream's end) is padded with silence.
fn fill(codec: &dyn Codec, index: u32, c: Ctx, v: &mut Voice, cross: bool, overlap: bool) {
    let size = c.ring_blocks();
    if size == 0 {
        return;
    }
    while c.writable() {
        let mut steps = 0;
        while v.pending.len() < BLOCK_SAMPLES
            && steps < STEPS_PER_BLOCK
            && step(codec, c, v, cross, overlap)
        {
            steps += 1;
        }
        let have = v.pending.len();
        if have == 0 || (have < BLOCK_SAMPLES && !v.ended) {
            return;
        }
        let block = c.write_block() % size;
        let at = c.word(7).wrapping_add(block * BLOCK_BYTES as u32);
        let Some(out) = crate::acphal::device_bytes(at, BLOCK_BYTES) else {
            return;
        };
        let mut loud = false;
        for k in 0..BLOCK_SAMPLES {
            let s = v.pending.pop_front().unwrap_or(0);
            loud |= s != 0;
            // SAFETY: `out` holds BLOCK_BYTES bytes of the ring.
            unsafe {
                out.add(k * 2)
                    .cast::<[u8; 2]>()
                    .write_unaligned(s.to_le_bytes())
            };
        }
        if loud {
            crate::audio_out::first_sound(crate::audio_out::Producer::Xma, || {
                format!(
                    "XMA (context {index}, {} channel(s), {} Hz)",
                    c.channels(),
                    c.rate()
                )
            });
        }
        let next = (block + 1) % size;
        c.set_write_block(next);
        if next == c.read_block() % size {
            c.set_writable(false);
        }
    }
}

/// The frame starting at bit `at` of input `cur` (`input`) that runs past its end, read from
/// the input's last packets followed by the first packets of the other input, if that one is
/// valid. The frame's `start` stays in `cur`'s bits; its `next` is in the other input's bits
/// (`None`: from that input's first frame).
fn read_across(
    codec: &dyn Codec,
    c: Ctx,
    v: &mut Voice,
    cur: u32,
    input: &[u8],
    at: usize,
) -> Option<Frame> {
    let other = cur ^ 1;
    if c.valid_inputs() & (1 << other) == 0 || at / 8 >= input.len() {
        return None;
    }
    let (address, packets) = c.input(other);
    let take = (packets as usize).min(JOIN_PACKETS) * PACKET_BYTES;
    let head = crate::acphal::device_bytes(address, take)?;
    // SAFETY: `device_bytes` checked that one heap region holds all of it.
    let head = unsafe { std::slice::from_raw_parts(head, take) };
    let first = at / (PACKET_BYTES * 8);
    let tail = &input[first * PACKET_BYTES..];
    v.join.clear();
    v.join.extend_from_slice(tail);
    v.join.extend_from_slice(head);
    let base = first * PACKET_BYTES * 8;
    let tail_bits = tail.len() * 8;
    let mut f = codec.read_frame(&v.join, at - base)?;
    f.next = f.next.filter(|&n| n >= tail_bits).map(|n| n - tail_bits);
    f.start = at;
    Some(f)
}

/// Decodes the next frame into `v.pending`; false when there is nothing to decode. `cross`:
/// see [`cross_inputs`]; `overlap`: see [`overlap_carried`].
fn step(codec: &dyn Codec, c: Ctx, v: &mut Voice, cross: bool, overlap: bool) -> bool {
    let valid = c.valid_inputs();
    if v.ended {
        // The title may hand over another input while the context stays enabled.
        if valid == 0 {
            return false;
        }
        v.ended = false;
        if c.error_status() == INPUT_ENDED {
            c.clear_error();
        }
        // It goes on itself: its decoder back, unless another context took it.
        if let Some(id) = v.carried.take() {
            v.decoder = lock(&CARRIES).kept.remove(&id).map(|e| e.decoder);
        }
    }
    let mut cur = c.current_input();
    if valid & (1 << cur) == 0 {
        if valid & (1 << (cur ^ 1)) == 0 {
            // Both inputs used up. With an overlap buffer the decoder is kept for the context
            // that goes on from it, whose first frame the overlap belongs to; without one, the
            // overlap's tail, then nothing.
            if !(overlap && save_carry(c, v)) {
                if let Some(d) = v.decoder.as_mut() {
                    let mut tail = Vec::new();
                    d.flush(&mut tail);
                    v.pending.extend(tail);
                }
            }
            v.ended = true;
            c.set_ended();
            return !v.pending.is_empty();
        }
        cur ^= 1;
        c.set_current_input(cur);
        c.set_read_bit(0);
    }
    let (address, packets) = c.input(cur);
    let Some(input) = crate::acphal::device_bytes(address, packets as usize * PACKET_BYTES) else {
        c.drop_input(cur);
        return true;
    };
    // SAFETY: `device_bytes` checked that one heap region holds all of it.
    let input = unsafe { std::slice::from_raw_parts(input, packets as usize * PACKET_BYTES) };
    let mut at = c.read_bit();
    if at < 32 {
        at = 32 + codec.first_frame_bit(input).unwrap_or(0);
    }
    let (frame, crossed) = match codec.read_frame(input, at) {
        Some(f) => (f, false),
        None => {
            let joined = if cross {
                read_across(codec, c, v, cur, input, at)
            } else {
                None
            };
            match joined {
                Some(f) => {
                    XMA_JOINED.fetch_add(1, Ordering::Relaxed);
                    (f, true)
                }
                None => {
                    if at / 8 < input.len() && c.valid_inputs() & (1 << (cur ^ 1)) != 0 {
                        XMA_CUT.fetch_add(1, Ordering::Relaxed);
                    }
                    c.drop_input(cur);
                    return true;
                }
            }
        }
    };
    let channels = c.channels();
    let decoder = v
        .decoder
        .get_or_insert_with(|| codec.decoder(channels, c.rate()));
    let mut pcm = Vec::with_capacity(512 * channels);
    crate::audio_out::XMA_FRAMES.fetch_add(1, Ordering::Relaxed);
    if !decoder.decode(&frame, &mut pcm) {
        crate::audio_out::XMA_BAD_FRAMES.fetch_add(1, Ordering::Relaxed);
    }
    let mut next = frame.next;
    // The loop's last frame: the frame that starts at the loop end, or that contains it.
    let end = c.loop_end();
    let last_of_loop = end != 0
        && (frame.start == end || (frame.start < end && frame.next.is_none_or(|n| end < n)));
    let loops = c.loops_left();
    let looping = loops > 0 && last_of_loop;
    if looping {
        pcm.truncate(c.loop_end_subframes() * SUBFRAME * channels);
        next = Some(c.loop_start());
        if loops != 255 {
            c.set_loops_left(loops - 1);
        }
    }
    // What is left to skip belongs to this frame (the stream's first, or a loop's first).
    let drop = (v.skip * channels).min(pcm.len());
    v.skip -= drop / channels;
    v.pending.extend(&pcm[drop..]);
    if looping {
        // The loop start's skip applies to the frame decoded next.
        v.skip = c.loop_skip_subframes() * SUBFRAME;
    }
    if crossed && !looping {
        // The frame used up this input and went on in the other: read on from there.
        c.drop_input(cur);
        c.set_current_input(cur ^ 1);
        c.set_read_bit(next.unwrap_or(0));
        return true;
    }
    match next {
        Some(n) if n != 0 => c.set_read_bit(n),
        _ => {
            c.drop_input(cur);
            c.set_read_bit(0);
        }
    }
    true
}

/// Every 5 s at most, from the decoding thread, when frames were cut by the end of an input
/// since the last line: how many were dropped and how many read across the inputs.
fn note_cuts() {
    static LAST: Mutex<(Option<std::time::Instant>, u64, u64)> = Mutex::new((None, 0, 0));
    let mut l = lock(&LAST);
    let now = std::time::Instant::now();
    if l.0.is_some_and(|t| now - t < Duration::from_secs(5)) {
        return;
    }
    let (cut, joined) = (
        XMA_CUT.load(Ordering::Relaxed),
        XMA_JOINED.load(Ordering::Relaxed),
    );
    if (cut, joined) != (l.1, l.2) {
        eprintln!(
            "nativ64: audio: xma: frames cut by the end of an input since the last line: {} \
             dropped, {} read on into the other input (NATIV64_XMA_CROSS {})",
            cut - l.1,
            joined - l.2,
            if cross_inputs() { "on" } else { "off" }
        );
    }
    *l = (Some(now), cut, joined);
    drop(l);
    note_overlaps();
}

/// Every 5 s at most, from the decoding thread, when overlap buffers were used since the last
/// line: decoders kept for a next context, and contexts that went on from one. Kept without
/// going on from means voices that end there (each loses its tail), or a title that does not
/// hand the buffer on.
fn note_overlaps() {
    static LAST: Mutex<(Option<std::time::Instant>, u64, u64)> = Mutex::new((None, 0, 0));
    let mut l = lock(&LAST);
    let now = std::time::Instant::now();
    if l.0.is_some_and(|t| now - t < Duration::from_secs(5)) {
        return;
    }
    let (kept, resumed) = (
        XMA_CARRIED.load(Ordering::Relaxed),
        XMA_RESUMED.load(Ordering::Relaxed),
    );
    if (kept, resumed) != (l.1, l.2) {
        eprintln!(
            "nativ64: audio: xma: overlap buffers since the last line: {} decoder(s) kept for \
             the next context, {} context(s) went on from one (NATIV64_XMA_OVERLAP on)",
            kept - l.1,
            resumed - l.2
        );
    }
    *l = (Some(now), kept, resumed);
}

/// The Windows priority level of `NATIV64_XMA_PRIORITY`: -2 to 2, 1 when unset or not a number.
fn priority_level(value: Option<&str>) -> i32 {
    value
        .and_then(|v| v.trim().parse::<i32>().ok())
        .map_or(1, |p| p.clamp(-2, 2))
}

/// `NATIV64_XMA_PRIORITY=<-2..2>` (read once): the Windows priority level our decoding thread
/// runs at, made a nice value as `NATIV64_THREAD_PRIORITY=1` makes a title thread's (two steps
/// a level, within `RLIMIT_NICE`). Default 1, above normal: the title's busy threads, raised
/// with that switch, or its renderer's on few cores, could otherwise starve it, and a ring that
/// runs dry is a gap in the sound (larp saw that on 8 cores). 0 leaves it at the process's
/// nice, as before 2026-12-06.
fn xma_priority() -> i32 {
    static LEVEL: OnceLock<i32> = OnceLock::new();
    *LEVEL.get_or_init(|| priority_level(std::env::var("NATIV64_XMA_PRIORITY").ok().as_deref()))
}

/// Starts the decoding thread on first use and has it run a pass now.
fn wake() {
    // Unit tests run each pass themselves (`pump_now`), with the switches they test; a thread
    // of ours pumping at the same time with the defaults would race them.
    if cfg!(test) {
        return;
    }
    static THREAD: OnceLock<Option<std::thread::Thread>> = OnceLock::new();
    let t = THREAD.get_or_init(|| {
        std::thread::Builder::new()
            .name("nativ64 XMA".into())
            .spawn(|| {
                let level = xma_priority();
                if level != 0 {
                    let (nice, ok) = crate::handles::set_own_thread_level(level);
                    eprintln!(
                        "nativ64: thread priority: XMA decoding thread: level {level}, nice \
                         {nice} {} (NATIV64_XMA_PRIORITY)",
                        if ok {
                            "applied"
                        } else {
                            "refused by the system"
                        }
                    );
                }
                loop {
                    if let Some(codec) = codec() {
                        CONTEXTS.read().unwrap_or_else(|e| e.into_inner()).pump(
                            codec,
                            cross_inputs(),
                            overlap_carried(),
                        );
                    }
                    note_cuts();
                    // A block lasts 2.7 ms of 48 kHz mono.
                    std::thread::park_timeout(Duration::from_millis(2));
                }
            })
            .ok()
            .map(|h| h.thread().clone())
    });
    if let Some(t) = t {
        t.unpark();
    }
}

/// Commands 14, 19, 20 and 27 (`NATIV64_XMA_UPDATES`). The data of 20 is seven counts, seven
/// entry addresses, seven index counts and seven index addresses, one of each per unit; XMA's
/// is the seventh.
fn run_update(c: &Contexts, cmd: u32, word: &impl Fn(usize) -> Option<u32>) {
    let w = |k: usize| word(k).unwrap_or(0);
    let changed = match cmd {
        CMD_UPDATE => c.update(word(0).unwrap_or(u32::MAX), w(1), w(2)),
        CMD_UPDATE_INPUT => {
            c.update_input(word(0).unwrap_or(u32::MAX), w(1), w(2), w(3), w(4), w(5))
        }
        CMD_UPDATE_ALL => c.update_table(w(6), w(13), w(20), w(27)),
        _ => c.update_table(w(0), w(1), w(2), w(3)),
    };
    note_update(cmd, changed);
}

/// Runs an XMA command of the HAL; false for a command that is not one (or when no codec is
/// installed, so the contexts stay the title's alone). `word(k)` is the command's k-th data
/// word.
pub fn command(cmd: u32, word: impl Fn(usize) -> Option<u32>) -> bool {
    if codec().is_none() {
        return false;
    }
    let c = CONTEXTS.read().unwrap_or_else(|e| e.into_inner());
    match cmd {
        CMD_ENABLE => c.enable(word(0).unwrap_or(u32::MAX), overlap_carried()),
        CMD_DISABLE => c.disable(word(0).unwrap_or(u32::MAX)),
        CMD_ENABLE_MASK | CMD_DISABLE_MASK => {
            for i in 0..c.voices.len() as u32 {
                if word(i as usize / 32).unwrap_or(0) >> (i % 32) & 1 == 1 {
                    if cmd == CMD_ENABLE_MASK {
                        c.enable(i, overlap_carried())
                    } else {
                        c.disable(i)
                    }
                }
            }
        }
        CMD_ADVANCE_READ => c.advance_read(word(0).unwrap_or(u32::MAX), word(1).unwrap_or(0)),
        CMD_UPDATE | CMD_UPDATE_INPUT | CMD_UPDATE_ALL | CMD_UPDATE_TABLE if updates_enabled() => {
            run_update(&c, cmd, &word)
        }
        _ => return false,
    }
    drop(c);
    if cmd != CMD_DISABLE && cmd != CMD_DISABLE_MASK {
        wake();
    }
    true
}

/// One decoding pass on the caller's thread (tests).
#[cfg(test)]
pub(crate) fn pump_now() {
    pump_now_with(false);
}

/// One decoding pass with frames read across the inputs or not (tests).
#[cfg(test)]
pub(crate) fn pump_now_with(cross: bool) {
    pump_now_opts(cross, overlap_carried());
}

/// One decoding pass, both switches given (tests).
#[cfg(test)]
pub(crate) fn pump_now_opts(cross: bool, overlap: bool) {
    if let Some(codec) = codec() {
        CONTEXTS
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .pump(codec, cross, overlap);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::acphal::{
        AcpHalAllocateShapeContexts, AcpHalReleaseShapeContexts, ApuAlloc, ApuFree,
    };
    use crate::com::S_OK;
    use std::ffi::c_void;
    use std::ptr::null_mut;

    /// A stand-in bitstream: every packet holds four 64-bit frames after its header; a frame's
    /// first byte is its marker (0 ends the stream). Frame `m` decodes to 512 samples per
    /// channel valued `m * 1000 + subframe * 10 + channel`; a flush gives one subframe of minus
    /// the number of frames the decoder decoded, so a decoder that went on shows.
    /// A marker with bit 7 set is a long frame: from the last slot of its packet it runs on
    /// into the first slot of the next packet, whose header's first byte then says the first
    /// frame starting there is in slot 1.
    struct Fake;
    const FRAME_BITS: usize = 64;
    const PACKET_BITS: usize = PACKET_BYTES * 8;

    impl Fake {
        fn marker(input: &[u8], at: usize) -> u8 {
            input.get(at / 8).copied().unwrap_or(0)
        }
    }

    impl Codec for Fake {
        fn first_frame_bit(&self, input: &[u8]) -> Option<usize> {
            Some(*input.first()? as usize * FRAME_BITS)
        }
        fn read_frame(&self, input: &[u8], at: usize) -> Option<Frame> {
            let m = Fake::marker(input, at);
            if m == 0 {
                return None;
            }
            if m & 0x80 != 0 {
                // Its second half is the next packet's first slot: cut if that is not here.
                let packet = at / PACKET_BITS + 1;
                if (packet + 1) * PACKET_BYTES > input.len() {
                    return None;
                }
                let next = packet * PACKET_BITS + 32 + FRAME_BITS;
                return Some(Frame {
                    data: vec![m & 0x7F],
                    bits: 2 * FRAME_BITS,
                    start: at,
                    next: (Fake::marker(input, next) != 0).then_some(next),
                });
            }
            let j = (at % PACKET_BITS - 32) / FRAME_BITS;
            let next = if j < 3 {
                at + FRAME_BITS
            } else {
                (at / PACKET_BITS + 1) * PACKET_BITS + 32
            };
            Some(Frame {
                data: vec![m],
                bits: FRAME_BITS,
                start: at,
                next: (Fake::marker(input, next) != 0).then_some(next),
            })
        }
        fn decoder(&self, channels: usize, _rate: u32) -> Box<dyn Decoder> {
            Box::new(FakeDecoder {
                channels,
                frames: 0,
            })
        }
    }

    struct FakeDecoder {
        channels: usize,
        frames: i16,
    }

    impl Decoder for FakeDecoder {
        fn decode(&mut self, f: &Frame, out: &mut Vec<i16>) -> bool {
            for i in 0..512 {
                for c in 0..self.channels {
                    out.push(f.data[0] as i16 * 1000 + (i / SUBFRAME) as i16 * 10 + c as i16);
                }
            }
            self.frames += 1;
            true
        }
        fn flush(&mut self, out: &mut Vec<i16>) {
            let frames = std::mem::take(&mut self.frames);
            if frames > 0 {
                out.extend(std::iter::repeat_n(-frames, SUBFRAME * self.channels));
            }
        }
    }

    static FAKE: Fake = Fake;

    /// A context array of 4, input buffers and a ring, under the heap's test lock.
    struct Rig {
        _guard: MutexGuard<'static, ()>,
        ctx: Ctx,
        inputs: [(*mut c_void, u32); 2],
        ring: (*mut c_void, u32),
        blocks: u32,
    }

    impl Rig {
        /// `frames[k]`: the markers of input `k`, four to a packet.
        fn new(frames: [&[u8]; 2], blocks: u32) -> Rig {
            let guard = crate::acphal::tests::serial();
            let _ = set_codec(&FAKE);
            let mut req = [0u8; 96];
            req[16..20].copy_from_slice(&4u32.to_le_bytes());
            // SAFETY: test calls of the title-facing functions with valid arguments.
            unsafe {
                assert_eq!(AcpHalAllocateShapeContexts(req.as_mut_ptr()), S_OK);
                let array = usize::from_le_bytes(req[56..64].try_into().unwrap());
                let ctx = Ctx((array + 64) as *mut u32);
                let mut inputs = [(null_mut(), 0u32); 2];
                for (k, f) in frames.iter().enumerate() {
                    let (mut va, mut apu) = (null_mut(), 0);
                    assert_eq!(
                        ApuAlloc(&mut va, &mut apu, 4 * PACKET_BYTES as u32, 0x800, 0),
                        S_OK
                    );
                    for (i, &m) in f.iter().enumerate() {
                        let bit = (i / 4) * PACKET_BITS + 32 + (i % 4) * FRAME_BITS;
                        *va.cast::<u8>().add(bit / 8) = m;
                    }
                    inputs[k] = (va, apu);
                }
                let (mut va, mut apu) = (null_mut(), 0);
                assert_eq!(
                    ApuAlloc(&mut va, &mut apu, blocks * 256 + 256, 0x100, 0),
                    S_OK
                );
                va.cast::<u8>()
                    .write_bytes(0x55, (blocks * 256 + 256) as usize);
                let packets = |f: &[u8]| f.len().div_ceil(4) as u32;
                ctx.set_word(0, packets(frames[0]) | blocks << 22);
                ctx.set_word(1, packets(frames[1]) | 3 << 27 | 1 << 31);
                ctx.set_word(5, inputs[0].1);
                ctx.set_word(6, inputs[1].1);
                ctx.set_word(7, apu);
                Rig {
                    _guard: guard,
                    ctx,
                    inputs,
                    ring: (va, apu),
                    blocks,
                }
            }
        }

        fn submit(&self, cmd: u32, words: &[u32]) {
            assert!(command(cmd, |k| words.get(k).copied()));
        }

        /// The ring's samples, block by block.
        fn ring(&self) -> Vec<i16> {
            // SAFETY: the ring and its guard block.
            let b = unsafe {
                std::slice::from_raw_parts(
                    self.ring.0.cast::<u8>(),
                    (self.blocks * 256 + 256) as usize,
                )
            };
            b.chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]))
                .collect()
        }

        /// Plays the title: enable, then take the whole ring each time it is full, until the
        /// input has ended; everything taken, in order.
        fn drain(&self) -> Vec<i16> {
            self.drain_with(false)
        }

        /// As `drain`, with frames read across the inputs (`NATIV64_XMA_CROSS`) or not.
        fn drain_with(&self, cross: bool) -> Vec<i16> {
            self.submit(CMD_ENABLE, &[1]);
            self.take_all(1, self.ctx, cross, overlap_carried())
        }

        /// Context `index` of the rig's array (1 is `ctx`).
        fn other(&self, index: usize) -> Ctx {
            Ctx(self.ctx.0.wrapping_sub(16).wrapping_add(16 * index))
        }

        /// As `drain_with`, for the enabled context `index` (`c`), which uses the rig's ring.
        fn take_all(&self, index: u32, c: Ctx, cross: bool, overlap: bool) -> Vec<i16> {
            let mut got = Vec::new();
            let per = (self.blocks * 128) as usize;
            for _ in 0..100 {
                pump_now_opts(cross, overlap);
                let w = c.write_block();
                let r = c.read_block();
                let n = if c.writable() {
                    (w + self.blocks - r) % self.blocks
                } else {
                    self.blocks
                };
                let ring = self.ring();
                for b in 0..n {
                    let at = ((r + b) % self.blocks) as usize * 128;
                    got.extend_from_slice(&ring[at..at + 128]);
                }
                assert_eq!(ring[per], 0x5555, "nothing past the ring");
                self.submit(CMD_ADVANCE_READ, &[index, n]);
                if c.error_status() == INPUT_ENDED && n == 0 {
                    break;
                }
            }
            got
        }
    }

    impl Drop for Rig {
        fn drop(&mut self) {
            assert!(command(CMD_DISABLE, |_| Some(1)));
            // SAFETY: allocated in `new`.
            unsafe {
                for (va, _) in self.inputs {
                    ApuFree(va);
                }
                ApuFree(self.ring.0);
                AcpHalReleaseShapeContexts();
            }
        }
    }

    /// The expected samples of frame `m`, subframes `from..to`, `ch` channels.
    fn frame(m: i16, from: usize, to: usize, ch: usize) -> Vec<i16> {
        (from * SUBFRAME..to * SUBFRAME)
            .flat_map(|i| (0..ch).map(move |c| m * 1000 + (i / SUBFRAME) as i16 * 10 + c as i16))
            .collect()
    }

    /// The flush of a decoder that decoded `frames` frames.
    fn tail(frames: i16, ch: usize) -> Vec<i16> {
        vec![-frames; SUBFRAME * ch]
    }

    #[test]
    fn a_stream_fills_the_ring_in_order_then_ends() {
        let rig = Rig::new([&[1, 2, 3, 4, 5], &[]], 4);
        rig.ctx.set_word(0, rig.ctx.word(0) | 1 << 20);
        let got = rig.drain();
        let mut want: Vec<i16> = (1..=5).flat_map(|m| frame(m, 0, 4, 1)).collect();
        want.extend(tail(5, 1));
        want.resize(want.len().next_multiple_of(128), 0);
        assert_eq!(got, want);
        assert_eq!(rig.ctx.valid_inputs(), 0, "input used up");
        assert_eq!(rig.ctx.bits(2, 31, 1), 1, "error bit");
    }

    #[test]
    fn start_skip_and_a_loop_cut_their_frames() {
        let rig = Rig::new([&[1, 2, 3, 4], &[]], 4);
        let c = rig.ctx;
        // One loop from frame 2 to frame 3: frame 3 keeps two subframes, frame 2 again skips
        // one; the stream's start skips three subframes of frame 1.
        c.set_word(0, c.word(0) | 1 << 20 | 1 << 12);
        c.set_word(1, c.word(1) | 1 << 12 | 1 << 17 | 3 << 24);
        c.set_word(3, (32 + FRAME_BITS) as u32);
        c.set_word(4, (32 + 2 * FRAME_BITS) as u32);
        let got = rig.drain();
        let mut want = frame(1, 3, 4, 1);
        want.extend(frame(2, 0, 4, 1));
        want.extend(frame(3, 0, 2, 1));
        want.extend(frame(2, 1, 4, 1));
        want.extend(frame(3, 0, 4, 1));
        want.extend(frame(4, 0, 4, 1));
        want.extend(tail(6, 1));
        want.resize(want.len().next_multiple_of(128), 0);
        assert_eq!(got, want);
        assert_eq!(c.loops_left(), 0);
    }

    #[test]
    fn stereo_runs_from_input_0_into_input_1() {
        let rig = Rig::new([&[1, 2, 3, 4, 5, 6], &[7, 8]], 6);
        let c = rig.ctx;
        c.set_word(0, c.word(0) | 3 << 20);
        c.set_word(1, c.word(1) | 1 << 29 | 1 << 24);
        let got = rig.drain();
        let mut want = frame(1, 1, 4, 2);
        want.extend((2..=8).flat_map(|m| frame(m, 0, 4, 2)));
        want.extend(tail(8, 2));
        want.resize(want.len().next_multiple_of(128), 0);
        assert_eq!(got, want);
        assert_eq!(c.current_input(), 1);
    }

    #[test]
    fn read_and_write_blocks_wrap_on_the_ring() {
        let rig = Rig::new([&[1, 2, 3, 4], &[]], 4);
        let c = rig.ctx;
        // Write block 6 on a ring of 4 is block 2; read block 1: blocks 2, 3, 0 are filled.
        c.set_word(0, c.word(0) | 1 << 20 | 6 << 27);
        c.set_word(9, 1);
        rig.submit(CMD_ENABLE_MASK, &[0b10]);
        pump_now();
        assert_eq!((c.write_block(), c.writable()), (1, false));
        let ring = rig.ring();
        assert_eq!(&ring[256..384], &frame(1, 0, 1, 1)[..]);
        assert_eq!(&ring[384..512], &frame(1, 1, 2, 1)[..]);
        assert_eq!(&ring[0..128], &frame(1, 2, 3, 1)[..]);
        assert!(
            ring[128..256].iter().all(|&s| s == 0x5555),
            "block 1 is the title's"
        );
        // A count near u32::MAX wraps like any other: 1 + (2^32 - 1) on 4 blocks is 0.
        rig.submit(CMD_ADVANCE_READ, &[1, u32::MAX]);
        assert_eq!(c.read_block(), (1 + u32::MAX % 4) % 4);
        assert!(c.writable());
        rig.submit(CMD_DISABLE_MASK, &[0b10]);
        assert_eq!(crate::audio_out::XMA_VOICES.load(Ordering::Relaxed), 0);
    }

    /// Input 0 ends in the first half of long frame 4; input 1 starts with its second half,
    /// then frames 5 to 7.
    fn cut_rig() -> Rig {
        let rig = Rig::new([&[1, 2, 3, 0x84], &[0xEE, 5, 6, 7]], 6);
        let c = rig.ctx;
        c.set_word(0, c.word(0) | 3 << 20);
        // SAFETY: the first byte of input 1, which the rig allocated.
        unsafe { *rig.inputs[1].0.cast::<u8>() = 1 };
        rig
    }

    #[test]
    fn a_frame_cut_by_the_end_of_an_input_is_dropped_without_the_switch() {
        let rig = cut_rig();
        let cut = XMA_CUT.load(Ordering::Relaxed);
        let got = rig.drain_with(false);
        let mut want: Vec<i16> = [1, 2, 3, 5, 6, 7]
            .iter()
            .flat_map(|&m| frame(m, 0, 4, 1))
            .collect();
        want.extend(tail(6, 1));
        want.resize(want.len().next_multiple_of(128), 0);
        assert_eq!(got, want);
        assert!(XMA_CUT.load(Ordering::Relaxed) > cut);
    }

    #[test]
    fn a_frame_cut_by_the_end_of_an_input_goes_on_in_the_other() {
        let rig = cut_rig();
        let joined = XMA_JOINED.load(Ordering::Relaxed);
        let got = rig.drain_with(true);
        let mut want: Vec<i16> = (1..=7).flat_map(|m| frame(m, 0, 4, 1)).collect();
        want.extend(tail(7, 1));
        want.resize(want.len().next_multiple_of(128), 0);
        assert_eq!(got, want, "512 more samples, in order");
        assert!(XMA_JOINED.load(Ordering::Relaxed) > joined);
        assert_eq!(rig.ctx.current_input(), 1);
        assert_eq!(rig.ctx.valid_inputs(), 0, "both inputs used up");
    }

    #[test]
    fn a_cut_frame_with_no_valid_other_input_ends_the_input() {
        let rig = Rig::new([&[1, 0x82], &[]], 4);
        let c = rig.ctx;
        c.set_word(0, c.word(0) | 1 << 20);
        let got = rig.drain_with(true);
        let mut want = frame(1, 0, 4, 1);
        want.extend(tail(1, 1));
        want.resize(want.len().next_multiple_of(128), 0);
        assert_eq!(got, want);
    }

    /// Runs an update command on the rig's contexts, as `command` does with the switch on.
    fn update(cmd: u32, words: &[u32]) {
        let c = CONTEXTS.read().unwrap_or_else(|e| e.into_inner());
        run_update(&c, cmd, &|k| words.get(k).copied());
    }

    /// `bytes` in a fresh APU block; its device address (freed by the caller).
    fn block(bytes: &[u8]) -> (*mut c_void, u32) {
        let (mut va, mut apu) = (null_mut(), 0);
        // SAFETY: test calls with valid arguments.
        unsafe {
            assert_eq!(
                ApuAlloc(&mut va, &mut apu, bytes.len() as u32, 0x100, 0),
                S_OK
            );
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), va.cast(), bytes.len());
        }
        (va, apu)
    }

    #[test]
    fn command_14_copies_the_fields_its_mask_names() {
        let rig = Rig::new([&[1], &[]], 4);
        let c = rig.ctx;
        let before: Vec<u32> = (0..16).map(|w| c.word(w)).collect();
        let mut src = [0u32; 16];
        src[0] = 0x7FF | 9 << 12 | 3 << 20 | 7 << 22 | 0x1F << 27;
        src[1] = 0xABC | 1 << 29;
        src[2] = 0x123_4567;
        src[5] = 0x2000_0800;
        src[9] = 5;
        let bytes: Vec<u8> = src.iter().flat_map(|w| w.to_le_bytes()).collect();
        let (va, apu) = block(&bytes);
        // input 0 size, input 1 valid, read position, input 0 address, read block
        update(
            CMD_UPDATE,
            &[1, 1 | 1 << 5 | 1 << 14 | 1 << 19 | 1 << 23, apu],
        );
        assert_eq!(c.bits(0, 0, 12), 0x7FF);
        assert_eq!(
            c.bits(0, 20, 2),
            (before[0] >> 20 & 1) | 2,
            "only input 1's bit"
        );
        assert_eq!(c.bits(0, 12, 8), before[0] >> 12 & 0xFF, "loops untouched");
        assert_eq!(
            c.bits(0, 22, 5),
            before[0] >> 22 & 31,
            "ring size untouched"
        );
        assert_eq!(c.word(1), before[1], "word 1 untouched");
        assert_eq!(c.read_bit(), 0x123_4567);
        assert_eq!(c.word(5), 0x2000_0800);
        assert_eq!(c.read_block(), 5);
        assert_eq!(c.word(6), before[6]);
        assert_eq!(c.word(7), before[7]);
        // SAFETY: allocated above.
        unsafe { ApuFree(va) };
    }

    #[test]
    fn command_19_sets_an_inputs_size_and_address_when_asked() {
        let rig = Rig::new([&[1], &[2]], 4);
        let c = rig.ctx;
        let (w0, w6) = (c.word(0), c.word(6));
        update(CMD_UPDATE_INPUT, &[1, 1, 7, 1, 0, 0x3000_0000]);
        assert_eq!((c.bits(1, 0, 12), c.word(6)), (7, w6), "size only");
        update(CMD_UPDATE_INPUT, &[1, 1, 9, 0, 1, 0x3000_0000]);
        assert_eq!(
            (c.bits(1, 0, 12), c.word(6)),
            (7, 0x3000_0000),
            "address only"
        );
        update(CMD_UPDATE_INPUT, &[1, 2, 9, 1, 1, 0]);
        assert_eq!(c.word(0), w0, "no input 2");
    }

    /// One 20-byte table entry.
    fn entry(ctx: u32, a0: u32, a1: u32, s0: u16, s1: u16, read: u16, valid: u16) -> Vec<u8> {
        let mut e = Vec::new();
        for w in [ctx, a0, a1] {
            e.extend(w.to_le_bytes());
        }
        for h in [s0, s1, read, valid] {
            e.extend(h.to_le_bytes());
        }
        e
    }

    #[test]
    fn commands_27_and_20_apply_table_entries() {
        let rig = Rig::new([&[1], &[]], 4);
        let c = rig.ctx;
        c.set_word(0, c.word(0) | 1 << 20);
        c.set_writable(false);
        let mut t = entry(9, 1, 1, 1, 1, 1, 1);
        t.extend(entry(1, 0x4000_0000, 0x4000_1000, 12, 34, 3, 2));
        let (va, apu) = block(&t);
        // Direct: both entries; context 9 does not exist and is passed over.
        update(CMD_UPDATE_TABLE, &[2, apu, 0, 0]);
        assert_eq!((c.word(5), c.word(6)), (0x4000_0000, 0x4000_1000));
        assert_eq!((c.bits(0, 0, 12), c.bits(1, 0, 12)), (12, 34));
        assert_eq!(c.read_block(), 3);
        assert!(c.writable(), "a new read block frees the ring");
        assert_eq!(c.valid_inputs(), 3, "ORed in");
        // Indexed, through command 20's XMA part: entry 1 only, with other addresses.
        let mut t2 = entry(9, 1, 1, 1, 1, 1, 1);
        t2.extend(entry(1, 0x5000_0000, 0x5000_1000, 5, 6, 3, 0));
        let (va2, apu2) = block(&t2);
        let (vi, apui) = block(&1u16.to_le_bytes());
        let mut words = [0u32; 28];
        words[6] = 2;
        words[13] = apu2;
        words[20] = 1;
        words[27] = apui;
        words[0] = 1; // another unit's count: not read
        update(CMD_UPDATE_ALL, &words);
        assert_eq!((c.word(5), c.word(6)), (0x5000_0000, 0x5000_1000));
        assert_eq!((c.bits(0, 0, 12), c.bits(1, 0, 12)), (5, 6));
        assert_eq!(c.valid_inputs(), 3, "valid bits are only ever added");
        // SAFETY: allocated above.
        unsafe {
            ApuFree(va);
            ApuFree(va2);
            ApuFree(vi);
        }
    }

    /// `NATIV64_XMA_DUMP`'s files: the 16 context words and input 0, named as
    /// `walks_saved_streams` reads them.
    #[test]
    fn a_saved_context_holds_its_words_and_input() {
        let rig = Rig::new([&[1, 2, 3, 4, 5], &[]], 4);
        let dir = std::env::temp_dir().join(format!("nativ64-xma-dump-{}", std::process::id()));
        assert_eq!(save_context(&dir, 3, 1, rig.ctx).unwrap(), 2 * PACKET_BYTES);
        let words = std::fs::read(dir.join("03-1.ctx")).unwrap();
        let want: Vec<u8> = (0..16)
            .flat_map(|w| rig.ctx.word(w).to_le_bytes())
            .collect();
        assert_eq!(words, want);
        let input = std::fs::read(dir.join("03-1.xma")).unwrap();
        assert_eq!(
            (input[4], input[PACKET_BYTES + 4]),
            (1, 5),
            "frames 1 and 5"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_priority_switch_takes_levels_minus_2_to_2() {
        let cases = [
            (None, 1),
            (Some("0"), 0),
            (Some(" 2 "), 2),
            (Some("-1"), -1),
            (Some("7"), 2),
            (Some("-9"), -2),
            (Some("high"), 1),
        ];
        for (value, level) in cases {
            assert_eq!(priority_level(value), level, "{value:?}");
        }
    }

    /// An input of four-frame packets holding `frames`, in a fresh APU block (packet aligned,
    /// as input addresses are).
    fn input(frames: &[u8]) -> (*mut c_void, u32) {
        let (mut va, mut apu) = (null_mut(), 0);
        // SAFETY: test calls with valid arguments, then writes inside the block.
        unsafe {
            assert_eq!(
                ApuAlloc(&mut va, &mut apu, 4 * PACKET_BYTES as u32, 0x800, 0),
                S_OK
            );
            for (i, &m) in frames.iter().enumerate() {
                *va.cast::<u8>()
                    .add(((i / 4) * PACKET_BITS + 32 + (i % 4) * FRAME_BITS) / 8) = m;
            }
        }
        (va, apu)
    }

    /// Context 2 set up as a title sets up the context that goes on from context 1: input 0
    /// holding `frames`, the rig's ring from its first block, 48 kHz, `stereo` or not, overlap
    /// buffer `buffer`. Gives the context and its input.
    fn next_context(rig: &Rig, frames: &[u8], stereo: bool, buffer: u32) -> (Ctx, *mut c_void) {
        let c = rig.other(2);
        let (va, apu) = input(frames);
        for w in 0..16 {
            c.set_word(w, 0);
        }
        c.set_word(
            0,
            frames.len().div_ceil(4) as u32 | rig.blocks << 22 | 1 << 20,
        );
        c.set_word(1, 3 << 27 | (stereo as u32) << 29 | 1 << 31);
        c.set_word(5, apu);
        c.set_word(7, rig.ring.1);
        c.set_word(8, buffer);
        (c, va)
    }

    /// The bytes of an APU block of `len` bytes.
    fn bytes_of(va: *mut c_void, len: usize) -> Vec<u8> {
        // SAFETY: a block the test allocated with at least `len` bytes.
        unsafe { std::slice::from_raw_parts(va.cast::<u8>(), len).to_vec() }
    }

    /// Frames 1 to 8 in one context, what the split runs must give.
    fn eight_frames_in_one_context() -> Vec<i16> {
        let rig = Rig::new([&[1, 2, 3, 4, 5, 6, 7, 8], &[]], 4);
        rig.ctx.set_word(0, rig.ctx.word(0) | 1 << 20);
        let got = rig.drain();
        let mut want: Vec<i16> = (1..=8).flat_map(|m| frame(m, 0, 4, 1)).collect();
        want.extend(tail(8, 1));
        want.resize(want.len().next_multiple_of(128), 0);
        assert_eq!(got, want);
        got
    }

    /// A stream split across two contexts of one voice, the second enabled with the first's
    /// overlap buffer (the same buffer, or its bytes copied into another), decodes to what the
    /// whole stream in one context decodes to: the first context ends without the tail, the
    /// second goes on with the first's decoder (its tail counts all eight frames). Ours writes
    /// 8 bytes of the 512 and clears them when they are taken. (The real decoder's samples
    /// across such a seam are the same as in one decoder because it is the same decoder.)
    #[test]
    fn a_stream_split_across_two_contexts_decodes_as_in_one() {
        let whole = eight_frames_in_one_context();
        for copied in [false, true] {
            let rig = Rig::new([&[1, 2, 3, 4], &[]], 4);
            rig.ctx.set_word(0, rig.ctx.word(0) | 1 << 20);
            let (buf, buf_apu) = block(&[0x55; 512]);
            rig.ctx.set_word(8, buf_apu);
            let resumed = XMA_RESUMED.load(Ordering::Relaxed);
            let mut got = rig.drain();
            assert_eq!(
                got,
                (1..=4).flat_map(|m| frame(m, 0, 4, 1)).collect::<Vec<_>>()
            );
            let tagged = bytes_of(buf, 512);
            assert_eq!(&tagged[..4], b"n64o");
            assert!(
                tagged[8..].iter().all(|&b| b == 0x55),
                "8 bytes written, no more"
            );
            // The title hands the buffer on: its address, or its bytes in a buffer of its own.
            let (next_buf, next_apu) = block(&[0x55; 512]);
            let handed = if copied {
                // SAFETY: two 512-byte blocks allocated above.
                unsafe { std::ptr::copy_nonoverlapping(buf.cast::<u8>(), next_buf.cast(), 512) };
                next_apu
            } else {
                buf_apu
            };
            let (c2, input2) = next_context(&rig, &[5, 6, 7, 8], false, handed);
            rig.submit(CMD_ENABLE, &[2]);
            // Its end pumped with the switch off, so that it writes its tail as the voice's
            // last context does when it has no buffer: the tail shows which decoder it was.
            got.extend(rig.take_all(2, c2, false, false));
            rig.submit(CMD_DISABLE, &[2]);
            assert_eq!(got, whole, "copied {copied}");
            assert_eq!(XMA_RESUMED.load(Ordering::Relaxed), resumed + 1);
            let taken = bytes_of(if copied { next_buf } else { buf }, 512);
            assert!(taken[..8].iter().all(|&b| b == 0), "the tag is taken once");
            // SAFETY: allocated above.
            unsafe {
                ApuFree(buf);
                ApuFree(next_buf);
                ApuFree(input2);
            }
        }
    }

    /// `NATIV64_XMA_OVERLAP=0`: the buffer is not touched; each context starts cold and ends
    /// with its own tail, as before.
    #[test]
    fn without_overlap_each_context_starts_cold() {
        let rig = Rig::new([&[1, 2, 3, 4], &[]], 4);
        rig.ctx.set_word(0, rig.ctx.word(0) | 1 << 20);
        let (buf, buf_apu) = block(&[0x55; 512]);
        rig.ctx.set_word(8, buf_apu);
        let contexts = || CONTEXTS.read().unwrap_or_else(|e| e.into_inner());
        contexts().enable(1, false);
        let mut got = rig.take_all(1, rig.ctx, false, false);
        let (c2, input2) = next_context(&rig, &[5, 6, 7, 8], false, buf_apu);
        contexts().enable(2, false);
        got.extend(rig.take_all(2, c2, false, false));
        rig.submit(CMD_DISABLE, &[2]);
        let mut want: Vec<i16> = (1..=4).flat_map(|m| frame(m, 0, 4, 1)).collect();
        want.extend(tail(4, 1));
        want.resize(want.len().next_multiple_of(128), 0);
        want.extend((5..=8).flat_map(|m| frame(m, 0, 4, 1)));
        want.extend(tail(4, 1));
        want.resize(want.len().next_multiple_of(128), 0);
        assert_eq!(got, want);
        assert!(bytes_of(buf, 512).iter().all(|&b| b == 0x55));
        // SAFETY: allocated above.
        unsafe {
            ApuFree(buf);
            ApuFree(input2);
        }
    }

    /// A context of other channels does not go on from the buffer: it starts cold, and the
    /// kept decoder is gone (the tag too).
    #[test]
    fn a_context_of_other_channels_starts_cold() {
        let rig = Rig::new([&[1, 2, 3, 4], &[]], 4);
        rig.ctx.set_word(0, rig.ctx.word(0) | 1 << 20);
        let (buf, buf_apu) = block(&[0x55; 512]);
        rig.ctx.set_word(8, buf_apu);
        rig.drain();
        let resumed = XMA_RESUMED.load(Ordering::Relaxed);
        let (c2, input2) = next_context(&rig, &[5, 6], true, buf_apu);
        rig.submit(CMD_ENABLE, &[2]);
        let got = rig.take_all(2, c2, false, true);
        rig.submit(CMD_DISABLE, &[2]);
        // Cold: its own two frames, ended without a tail (it has the buffer), then nothing.
        let want: Vec<i16> = (5..=6).flat_map(|m| frame(m, 0, 4, 2)).collect();
        assert_eq!(got, want);
        assert_eq!(XMA_RESUMED.load(Ordering::Relaxed), resumed);
        // Its own decoder is kept now; the first one was dropped.
        assert_eq!(
            lock(&CARRIES)
                .kept
                .values()
                .filter(|e| e.buffer == buf_apu)
                .count(),
            1
        );
        // SAFETY: allocated above.
        unsafe {
            ApuFree(buf);
            ApuFree(input2);
        }
    }

    /// A context that kept its decoder for the next one and is then handed another input
    /// itself goes on with that decoder.
    #[test]
    fn a_context_given_more_input_takes_its_decoder_back() {
        let rig = Rig::new([&[1, 2, 3, 4], &[5, 6, 7, 8]], 4);
        let c = rig.ctx;
        c.set_word(0, c.word(0) | 1 << 20);
        let (buf, buf_apu) = block(&[0x55; 512]);
        c.set_word(8, buf_apu);
        let mut got = rig.drain();
        assert_eq!(c.error_status(), INPUT_ENDED);
        c.set_word(0, c.word(0) | 1 << 21);
        got.extend(rig.take_all(1, c, false, true));
        let mut want: Vec<i16> = (1..=8).flat_map(|m| frame(m, 0, 4, 1)).collect();
        // Both inputs used up again: kept again, so no tail.
        assert_eq!(got, want);
        // With the switch off at that point, the tail counts all eight frames.
        c.set_word(0, c.word(0) | 1 << 20);
        let more = rig.take_all(1, c, false, false);
        want = (1..=4).flat_map(|m| frame(m, 0, 4, 1)).collect();
        want.extend(tail(12, 1));
        want.resize(want.len().next_multiple_of(128), 0);
        assert_eq!(more, want);
        // SAFETY: allocated above.
        unsafe { ApuFree(buf) };
    }
}
