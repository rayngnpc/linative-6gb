//! `AcpHal.dll`: the console's audio processor, seen from the title (see `docs/audio.md`).
//!
//! Three parts: the APU heap (host memory with 32-bit device addresses), the SHAPE context
//! arrays allocated from it, and the HAL object whose command and message channel completes
//! every command at once and ticks one audio-frame message per 128 samples at 48 kHz, worked
//! out from elapsed time when the title polls (no thread). XMA commands go to `shape_xma`,
//! which decodes enabled XMA contexts into their rings when a codec is installed; the other
//! SHAPE units (rate conversion, filters, mixing) do not run.

use crate::com::{E_INVALIDARG, HRESULT, S_OK};
use std::alloc::Layout;
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

pub const E_OUTOFMEMORY: HRESULT = 0x8007_000Eu32 as i32;
pub const E_UNEXPECTED: HRESULT = 0x8000_FFFFu32 as i32;

/// One audio frame: 128 samples at 48 kHz.
pub const FRAME: Duration = Duration::from_micros(2667);
pub const MSG_AUDIO_FRAME: u32 = 2;
pub const MSG_COMMAND_DONE: u32 = 0x10;
pub const MSG_DISCONNECTED: u32 = 0x80;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// ------------------------------------------------------------------ the APU heap

/// Device addresses start here, so that 0 and small values never name memory.
const APU_BASE: u64 = 0x1000_0000;
const APU_LIMIT: u64 = 1 << 32;

struct Region {
    /// Host address.
    va: usize,
    size: u32,
    /// `Some` when `ApuAlloc` owns the memory, `None` for title memory mapped by address.
    layout: Option<Layout>,
}

#[derive(Default)]
struct Heap {
    /// By device address.
    regions: BTreeMap<u32, Region>,
}

static HEAP: Mutex<Heap> = Mutex::new(Heap {
    regions: BTreeMap::new(),
});

impl Heap {
    /// First fit in the 32-bit device space: a start aligned to `align`, plus `skew` bytes.
    fn find_gap(&self, size: u32, align: u64, skew: u64) -> Option<u32> {
        let need = size.max(1) as u64 + skew;
        let mut cursor = APU_BASE;
        for (&start, r) in &self.regions {
            let at = cursor.next_multiple_of(align);
            if at + need <= start as u64 {
                return Some((at + skew) as u32);
            }
            cursor = cursor.max(start as u64 + r.size.max(1) as u64);
        }
        let at = cursor.next_multiple_of(align);
        (at + need <= APU_LIMIT).then_some((at + skew) as u32)
    }

    /// The region holding a host address, with the offset in it.
    fn by_va(&self, va: usize) -> Option<(u32, &Region, u32)> {
        self.regions.iter().find_map(|(&apu, r)| {
            (va >= r.va && va - r.va < r.size.max(1) as usize).then(|| (apu, r, (va - r.va) as u32))
        })
    }

    fn by_apu(&self, apu: u32) -> Option<(&Region, u32)> {
        let (&start, r) = self.regions.range(..=apu).next_back()?;
        (apu - start < r.size.max(1)).then_some((r, apu - start))
    }
}

/// Zeroed host memory with a device address; `None` when either runs out.
fn heap_alloc(size: u32, align: u32) -> Option<(*mut u8, u32)> {
    let layout = Layout::from_size_align(size.max(1) as usize, (align as usize).max(16)).ok()?;
    let mut heap = lock(&HEAP);
    let apu = heap.find_gap(size, align as u64, 0)?;
    // SAFETY: the layout has a non-zero size.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        return None;
    }
    heap.regions.insert(
        apu,
        Region {
            va: ptr as usize,
            size,
            layout: Some(layout),
        },
    );
    Some((ptr, apu))
}

/// Removes the region that starts at `va`; false if there is none.
fn heap_free(va: usize) -> bool {
    let mut heap = lock(&HEAP);
    let Some((&apu, _)) = heap.regions.iter().find(|(_, r)| r.va == va) else {
        return false;
    };
    let region = heap.regions.remove(&apu).unwrap();
    if let Some(layout) = region.layout {
        // SAFETY: allocated by `heap_alloc` with this layout and removed from the map.
        unsafe { std::alloc::dealloc(va as *mut u8, layout) };
    }
    true
}

/// The host address of `len` bytes at device address `apu`, if one region holds them all.
pub(crate) fn device_bytes(apu: u32, len: usize) -> Option<*mut u8> {
    let heap = lock(&HEAP);
    let (r, off) = heap.by_apu(apu)?;
    (off as u64 + len as u64 <= r.size as u64).then_some((r.va + off as usize) as *mut u8)
}

/// `NATIV64_APU_MAP_ONE_ARG` (read once; on unless `0`, since 2026-12-17): `ApuMapVirtualAddress`
/// takes the console's single pointer and returns the 32-bit device address, 0 for memory
/// `ApuAlloc` did not hand out. The title's XMA voices decode nothing without it. `0` keeps the
/// older `(&apu, va, size) -> HRESULT` form.
fn map_one_arg() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("NATIV64_APU_MAP_ONE_ARG").is_none_or(|v| v != "0");
        eprintln!(
            "nativ64: audio: apu: ApuMapVirtualAddress {} (NATIV64_APU_MAP_ONE_ARG={})",
            if on { "takes one pointer and returns the device address" } else { "keeps the older (&apu, va, size) form" },
            if on { "on" } else { "0" }
        );
        on
    })
}

/// The console's form: the device address of `va` inside an `ApuAlloc` block, else 0. Writes
/// nothing and maps no new memory.
fn map_pointer(va: usize) -> u32 {
    if va == 0 {
        return 0;
    }
    lock(&HEAP)
        .by_va(va)
        .filter(|(_, r, _)| r.layout.is_some())
        .map_or(0, |(start, _, off)| start + off)
}

/// The older form: `(&apu, va, size) -> HRESULT`. Memory outside every block is given a device
/// address of its own (a mapping `ApuFree` drops).
unsafe fn map_out_pointer(apu: *mut u32, va: *mut c_void, size: u32) -> HRESULT {
    if apu.is_null() || va.is_null() || size == 0 {
        return E_INVALIDARG;
    }
    let mut heap = lock(&HEAP);
    if let Some((start, r, off)) = heap.by_va(va as usize) {
        if off as u64 + size as u64 > r.size as u64 {
            return E_INVALIDARG;
        }
        apu.write(start + off);
        return S_OK;
    }
    let skew = va as u64 & 0xFFF;
    let Some(address) = heap.find_gap(size, 0x1000, skew) else {
        return E_OUTOFMEMORY;
    };
    heap.regions.insert(
        address,
        Region {
            va: va as usize,
            size,
            layout: None,
        },
    );
    apu.write(address);
    S_OK
}

/// The first eight calls of `ApuMapVirtualAddress` with their three argument registers, and
/// whether the first one lies in an `ApuAlloc` block: a title calling with one pointer passes
/// a block address there and leftovers in the other two. Then, with the switch on, a count at
/// the 10th, 100th, ... call.
fn note_map_call(first: usize, second: usize, third: u32, answer: u32, one_arg: bool) {
    static CALLS: AtomicU64 = AtomicU64::new(0);
    static ZEROS: AtomicU64 = AtomicU64::new(0);
    let n = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    let zeros = ZEROS.fetch_add(u64::from(one_arg && answer == 0), Ordering::Relaxed)
        + u64::from(one_arg && answer == 0);
    if n <= 8 {
        let in_block = map_pointer(first) != 0;
        eprintln!(
            "nativ64: audio: apu: ApuMapVirtualAddress call {n}: first argument {first:#x} \
             ({}in an ApuAlloc block), second {second:#x}, third {third:#x}; answered {answer:#x} \
             as the {} form",
            if in_block { "" } else { "not " },
            if one_arg {
                "one-pointer"
            } else {
                "(&apu, va, size)"
            }
        );
    } else if one_arg && n.is_power_of_two() && n >= 16 {
        eprintln!(
            "nativ64: audio: apu: ApuMapVirtualAddress (NATIV64_APU_MAP_ONE_ARG): {n} calls, \
             {zeros} answered 0"
        );
    }
}

/// Writes `value` over the u32 at a device address if a region holds it.
fn write_word(apu: u32, value: u32) {
    let heap = lock(&HEAP);
    if let Some((r, off)) = heap.by_apu(apu) {
        if off as u64 + 4 <= r.size as u64 && (r.va + off as usize).is_multiple_of(4) {
            // SAFETY: four bytes inside a live region the title and the processor share.
            unsafe { ((r.va + off as usize) as *mut u32).write_volatile(value) };
        }
    }
}

// ------------------------------------------------------------------ SHAPE contexts

/// Bytes per context for rate conversion, EQ/compression, filter/volume, DMA, XMA and PCM:
/// the larger of what the two references use.
const CONTEXT_BYTES: [u32; 6] = [64, 256, 256, 64, 64, 256];

static SHAPE: Mutex<[usize; 6]> = Mutex::new([0; 6]);

fn free_arrays(arrays: [usize; 6]) {
    for a in arrays.into_iter().filter(|&a| a != 0) {
        heap_free(a);
    }
}

// ------------------------------------------------------------------ the HAL object

/// The console's audio-frame message kind (`NATIV64_ACP_MESSAGES=1`); its 2 is a flowgraph
/// completion.
pub const MSG_FRAME_START: u32 = 1;
/// Commands that register and unregister message kinds (data word 0: a mask of kinds).
pub const CMD_REGISTER: u32 = 2;
pub const CMD_UNREGISTER: u32 = 3;

/// `NATIV64_ACP_MESSAGES=1` (read once): messages as the console sends them. The frame message
/// is kind 1 and carries the frame number; a message is 28 bytes, a completion carrying the
/// frame at +24; and only the kinds the title registered (commands 2 and 3) are sent. Unset:
/// kind 2 frames, 24 bytes, every kind sent, as before.
pub fn console_messages() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("NATIV64_ACP_MESSAGES").is_some_and(|v| v == "1"))
}

/// What `PopMessage` writes: the first 24 bytes before `NATIV64_ACP_MESSAGES`, all 28 with it.
#[repr(C, packed)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Message {
    pub kind: u32,
    /// Messages lost to a full queue since the previous one.
    pub dropped: u32,
    /// Microseconds since the channel connected, truncated to 32 bits.
    pub usec: u32,
    /// The command a `MSG_COMMAND_DONE` answers; with `NATIV64_ACP_MESSAGES`, the frame number
    /// of a frame message.
    pub command: u32,
    pub id: u64,
    /// With `NATIV64_ACP_MESSAGES`: the frame in which a command completed.
    pub frame: u32,
}

/// Bytes of a message the title gets.
const MESSAGE_BYTES_BEFORE: usize = 24;
const MESSAGE_BYTES: usize = std::mem::size_of::<Message>();

/// The channel's state; `now` is passed in so tests control the clock.
#[derive(Default)]
pub struct Channel {
    messages: VecDeque<Message>,
    connected: bool,
    capacity: usize,
    dropped: u32,
    since: Option<Instant>,
    next_frame: Option<Instant>,
    /// Messages as the console sends them (`NATIV64_ACP_MESSAGES`).
    console: bool,
    /// The kinds registered (console form only).
    registered: u32,
    /// Messages sent, and messages not sent because their kind was not registered.
    sent: u64,
    unregistered: u64,
}

impl Channel {
    pub fn connect(&mut self, now: Instant, messages: u32) {
        self.connect_as(now, messages, false);
    }

    /// `console`: messages as the console sends them (see [`console_messages`]).
    pub fn connect_as(&mut self, now: Instant, messages: u32, console: bool) {
        *self = Channel {
            connected: true,
            capacity: messages as usize,
            since: Some(now),
            next_frame: Some(now + FRAME),
            console,
            ..Default::default()
        };
    }

    pub fn disconnect(&mut self, now: Instant) {
        if self.wanted(MSG_DISCONNECTED) {
            let m = self.message(MSG_DISCONNECTED, 0, 0, now);
            self.messages.push_back(m);
        }
        self.connected = false;
        self.next_frame = None;
    }

    /// Whether a message of `kind` is sent; counts the ones that are not.
    fn wanted(&mut self, kind: u32) -> bool {
        if !self.console || self.registered & kind != 0 {
            return true;
        }
        self.unregistered += 1;
        false
    }

    /// The audio frame `now` falls in, counted from the connection.
    fn frame_number(&self, now: Instant) -> u32 {
        self.since.map_or(0, |s| {
            (now.saturating_duration_since(s).as_micros() / FRAME.as_micros()) as u32
        })
    }

    fn message(&mut self, kind: u32, command: u32, id: u64, now: Instant) -> Message {
        let usec = self
            .since
            .map_or(0, |s| now.saturating_duration_since(s).as_micros());
        self.sent += 1;
        let (command, frame) = match (self.console, kind) {
            (false, _) => (command, 0),
            (true, MSG_FRAME_START) => (self.frame_number(now), 0),
            (true, MSG_COMMAND_DONE) => (command, self.frame_number(now)),
            (true, _) => (0, 0),
        };
        Message {
            kind,
            dropped: std::mem::take(&mut self.dropped),
            usec: usec as u32,
            command,
            id,
            frame,
        }
    }

    /// A command completes at once; with an id it is acknowledged. False when not connected.
    pub fn submit(&mut self, command: u32, id: u64, now: Instant) -> bool {
        self.submit_with(command, id, None, now)
    }

    /// As [`Channel::submit`], with the command's first data word: in the console form,
    /// commands 2 and 3 add and remove the kinds it names before the completion is sent.
    pub fn submit_with(&mut self, command: u32, id: u64, word0: Option<u32>, now: Instant) -> bool {
        if !self.connected {
            return false;
        }
        if self.console {
            match (command, word0) {
                (CMD_REGISTER, Some(mask)) => self.registered |= mask & 0xFF,
                (CMD_UNREGISTER, Some(mask)) => self.registered &= !mask,
                _ => {}
            }
        }
        if id != 0 && self.wanted(MSG_COMMAND_DONE) {
            if self.capacity != 0 && self.messages.len() >= self.capacity {
                self.dropped = self.dropped.saturating_add(1);
            } else {
                let m = self.message(MSG_COMMAND_DONE, command, id, now);
                self.messages.push_back(m);
            }
        }
        true
    }

    fn frame_due(&self, now: Instant) -> bool {
        let wanted = !self.console || self.registered & MSG_FRAME_START != 0;
        wanted && self.next_frame.is_some_and(|t| now >= t)
    }

    /// Queued messages first, then an audio frame if one is due. Frames more than 8 late are
    /// skipped rather than replayed.
    pub fn pop(&mut self, now: Instant) -> Option<Message> {
        if let Some(m) = self.messages.pop_front() {
            return Some(m);
        }
        if self.frame_due(now) {
            let next = self.next_frame? + FRAME;
            self.next_frame = Some(match now.checked_sub(FRAME * 8) {
                Some(floor) => next.max(floor),
                None => next,
            });
            let kind = if self.console {
                MSG_FRAME_START
            } else {
                MSG_AUDIO_FRAME
            };
            return Some(self.message(kind, 0, 0, now));
        }
        None
    }

    pub fn count(&self, now: Instant) -> u32 {
        self.messages.len() as u32 + u32::from(self.frame_due(now))
    }

    /// Bytes of each message the title gets.
    pub fn message_bytes(&self) -> usize {
        if self.console {
            MESSAGE_BYTES
        } else {
            MESSAGE_BYTES_BEFORE
        }
    }
}

#[repr(C)]
struct HalVtbl {
    connect: unsafe extern "win64" fn(*mut Hal, u32, u32) -> HRESULT,
    disconnect: unsafe extern "win64" fn(*mut Hal) -> HRESULT,
    submit: unsafe extern "win64" fn(*mut Hal, u32, u64, u32, *const c_void, u32) -> HRESULT,
    pop_message: unsafe extern "win64" fn(*mut Hal, *mut Message) -> u8,
    message_count: unsafe extern "win64" fn(*mut Hal) -> u32,
    release: unsafe extern "win64" fn(*mut Hal),
}

/// The object `AcpHalCreate` returns: not a COM object, just a vtable of the six methods
/// above and no `IUnknown`.
#[repr(C)]
pub struct Hal {
    vtbl: &'static HalVtbl,
    channel: Mutex<Channel>,
}

static HAL_VTBL: HalVtbl = HalVtbl {
    connect: hal_connect,
    disconnect: hal_disconnect,
    submit: hal_submit,
    pop_message: hal_pop,
    message_count: hal_count,
    release: hal_release,
};

unsafe extern "win64" fn hal_connect(h: *mut Hal, _commands: u32, messages: u32) -> HRESULT {
    let console = console_messages();
    if console {
        eprintln!(
            "nativ64: audio: acp: messages as the console sends them (NATIV64_ACP_MESSAGES=1): \
             frame start is kind 1 with its frame number, 28 bytes each, only registered kinds; \
             queue of {messages}"
        );
    }
    lock(&(*h).channel).connect_as(Instant::now(), messages, console);
    S_OK
}

unsafe extern "win64" fn hal_disconnect(h: *mut Hal) -> HRESULT {
    let mut ch = lock(&(*h).channel);
    ch.disconnect(Instant::now());
    if ch.console {
        eprintln!(
            "nativ64: audio: acp: disconnected (NATIV64_ACP_MESSAGES): {} messages sent, {} not \
             sent because their kind was not registered (registered 0x{:x})",
            ch.sent, ch.unregistered, ch.registered
        );
    }
    S_OK
}

// (command type, id, frame, data, notification): data is not interpreted. If the last argument
// is a device address inside a region, a one is stored there, as one reference does; the other
// reference calls it a size, which never lands in a region (device addresses start at 256 MB).
unsafe extern "win64" fn hal_submit(
    h: *mut Hal,
    command: u32,
    id: u64,
    _frame: u32,
    data: *const c_void,
    notification: u32,
) -> HRESULT {
    // The command's data starts with u32 words.
    let word = |k: usize| (!data.is_null()).then(|| data.cast::<u32>().add(k).read_unaligned());
    if !lock(&(*h).channel).submit_with(command, id, word(0), Instant::now()) {
        return E_UNEXPECTED;
    }
    note_command(command, data);
    if command == CMD_REGISTER || command == CMD_UNREGISTER {
        note_registration(command, word(0));
    }
    crate::shape_xma::command(command, word);
    if notification as u64 >= APU_BASE {
        write_word(notification, 1);
    }
    S_OK
}

/// The kinds a title registers or unregisters (commands 2 and 3), the first eight times.
fn note_registration(command: u32, mask: Option<u32>) {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    if COUNT.fetch_add(1, Ordering::Relaxed) < 8 {
        let what = if command == CMD_REGISTER {
            "registers"
        } else {
            "unregisters"
        };
        match mask {
            Some(m) => {
                eprintln!("nativ64: audio: acp: command {command} {what} message kinds 0x{m:x}")
            }
            None => eprintln!("nativ64: audio: acp: command {command} {what} nothing (no data)"),
        }
    }
}

/// One line the first time the title asks for messages (`PopMessage` or `GetNumMessages`).
fn note_poll(how: &str) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| eprintln!("nativ64: audio: acp: the title asks for messages ({how})"));
}

/// One line per command kind, the first time it is submitted: which SHAPE units the title
/// drives (only XMA's commands are carried out).
fn note_command(command: u32, data: *const c_void) {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let bit = 1u64 << command.min(63);
    if SEEN.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
        eprintln!(
            "nativ64: audio: acp: first command of kind {command}{}",
            if data.is_null() { " (no data)" } else { "" }
        );
    }
}

unsafe extern "win64" fn hal_pop(h: *mut Hal, out: *mut Message) -> u8 {
    note_poll("PopMessage");
    let mut ch = lock(&(*h).channel);
    let bytes = ch.message_bytes();
    match ch.pop(Instant::now()) {
        Some(m) => {
            if !out.is_null() {
                // 24 bytes before NATIV64_ACP_MESSAGES, 28 with it.
                std::ptr::copy_nonoverlapping(
                    (&m as *const Message).cast::<u8>(),
                    out.cast(),
                    bytes,
                );
            }
            1
        }
        None => 0,
    }
}

unsafe extern "win64" fn hal_count(h: *mut Hal) -> u32 {
    note_poll("GetNumMessages");
    lock(&(*h).channel).count(Instant::now())
}

unsafe extern "win64" fn hal_release(h: *mut Hal) {
    drop(Box::from_raw(h));
}

win32! {
    module "acphal";
    // (cached size, non-cached size): both references agree the first is non-zero. The sizes
    // are not enforced, and a second call succeeds (see docs/audio.md).
    Native fn ApuCreateHeap(cached: u32, _non_cached: u32) -> HRESULT {
        if cached == 0 { E_INVALIDARG } else { S_OK }
    }
    // (&va, &apu, size, alignment, flags): zeroed memory and its device address.
    Native fn ApuAlloc(va: *mut *mut c_void, apu: *mut u32, size: u32, align: u32,
                       _flags: u32) -> HRESULT {
        if va.is_null() || size == 0 || align < 4 || !align.is_power_of_two() {
            return E_INVALIDARG;
        }
        let Some((ptr, address)) = heap_alloc(size, align) else {
            return E_OUTOFMEMORY;
        };
        va.write(ptr.cast());
        if !apu.is_null() {
            apu.write(address);
        }
        S_OK
    }
    // (va): frees an ApuAlloc block or drops a mapping of title memory.
    Native fn ApuFree(va: *mut c_void) -> HRESULT {
        if va.is_null() || !heap_free(va as usize) { E_INVALIDARG } else { S_OK }
    }
    // The console's form is (va) -> 32-bit device address, 0 outside every ApuAlloc block
    // (NATIV64_APU_MAP_ONE_ARG, the default). `0`: the older (&apu, va, size) -> HRESULT, where the first
    // argument is an out-pointer and memory outside the blocks gets a mapping of its own. Both
    // answers come back in eax.
    Native fn ApuMapVirtualAddress(first: *mut c_void, va: *mut c_void, size: u32) -> u32 {
        let one_arg = map_one_arg();
        let answer = if one_arg {
            map_pointer(first as usize)
        } else {
            map_out_pointer(first.cast(), va, size) as u32
        };
        note_map_call(first as usize, va as usize, size, answer, one_arg);
        answer
    }
    // (apu): the host memory behind a device address, NULL outside every region.
    Native fn ApuMapApuAddress(apu: u32) -> *mut c_void {
        let heap = lock(&HEAP);
        match heap.by_apu(apu) {
            Some((r, off)) => (r.va + off as usize) as *mut c_void,
            None => std::ptr::null_mut(),
        }
    }
    // (va, size or alignment: unused): whether a device address exists for the memory.
    Native fn ApuIsVirtualAddressValid(va: *const c_void, _size: u32) -> i32 {
        i32::from(lock(&HEAP).by_va(va as usize).is_some())
    }
    // (&request): six counts (the sixth is a reserved word in one reference), then six host
    // pointers from offset 24, then six device addresses from offset 72. The sixth pointer and
    // the device addresses are written only when the sixth count is not zero, so a smaller
    // structure is never overrun. A second call replaces the first arrays.
    Native fn AcpHalAllocateShapeContexts(request: *mut u8) -> HRESULT {
        if request.is_null() {
            return E_INVALIDARG;
        }
        let counts: [u32; 6] = std::ptr::read_unaligned(request.cast());
        let mut arrays = [0usize; 6];
        let mut devices = [0u32; 6];
        for i in 0..6 {
            if counts[i] == 0 {
                continue;
            }
            let bytes = counts[i].checked_mul(CONTEXT_BYTES[i]);
            let Some((ptr, apu)) = bytes.and_then(|b| heap_alloc(b, 256)) else {
                free_arrays(arrays);
                return E_OUTOFMEMORY;
            };
            arrays[i] = ptr as usize;
            devices[i] = apu;
        }
        let old = std::mem::replace(&mut *lock(&SHAPE), arrays);
        // The XMA decoder lets go of the old array before it is freed.
        crate::shape_xma::set_array(arrays[4], counts[4]);
        free_arrays(old);
        let pointers = if counts[5] != 0 { 6 } else { 5 };
        for (i, &a) in arrays.iter().enumerate().take(pointers) {
            request.add(24 + 8 * i).cast::<usize>().write_unaligned(a);
        }
        if counts[5] != 0 {
            request.add(72).cast::<[u32; 6]>().write_unaligned(devices);
        }
        S_OK
    }
    Native fn AcpHalReleaseShapeContexts() -> HRESULT {
        let old = std::mem::take(&mut *lock(&SHAPE));
        crate::shape_xma::set_array(0, 0);
        free_arrays(old);
        S_OK
    }
    // (&hal)
    Native fn AcpHalCreate(out: *mut *mut Hal) -> HRESULT {
        if out.is_null() {
            return E_INVALIDARG;
        }
        out.write(Box::into_raw(Box::new(Hal {
            vtbl: &HAL_VTBL,
            channel: Mutex::new(Channel::default()),
        })));
        S_OK
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::lookup;
    use std::ptr::{null, null_mut};

    /// The APU heap is process-global: tests that touch it run one at a time.
    pub(crate) fn serial() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    unsafe fn alloc(size: u32, align: u32) -> (*mut c_void, u32) {
        let (mut va, mut apu) = (null_mut(), 0);
        assert_eq!(ApuAlloc(&mut va, &mut apu, size, align, 0), S_OK);
        (va, apu)
    }

    /// The older form the export takes with `NATIV64_APU_MAP_ONE_ARG=0`
    /// (tests/apu_map_older_form.rs calls it through the export).
    unsafe fn map3(apu: *mut u32, va: *mut c_void, size: u32) -> HRESULT {
        map_out_pointer(apu, va, size)
    }

    #[test]
    fn one_pointer_form_returns_the_device_address_and_writes_nothing() {
        let _guard = serial();
        unsafe {
            let (va, apu) = alloc(0x4000, 0x800);
            va.cast::<u8>().write_bytes(0x5A, 0x4000);
            assert_eq!(map_pointer(va as usize), apu);
            assert_eq!(map_pointer(va as usize + 0x1800), apu + 0x1800);
            assert_eq!(map_pointer(va as usize + 0x3FFF), apu + 0x3FFF);
            // past the block, null, and memory ApuAlloc did not hand out: 0
            assert_eq!(map_pointer(va as usize + 0x4000), 0);
            assert_eq!(map_pointer(0), 0);
            let mine = vec![0u8; 64];
            assert_eq!(map_pointer(mine.as_ptr() as usize), 0);
            // the title's buffer is left as it was (the older form wrote the address into it)
            assert!(std::slice::from_raw_parts(va.cast::<u8>(), 0x4000)
                .iter()
                .all(|&b| b == 0x5A));
            // what the decoder reads back through the address is the same memory
            assert_eq!(
                device_bytes(apu + 0x1800, 0x800),
                Some(va.byte_add(0x1800).cast())
            );
            assert_eq!(
                ApuMapApuAddress(map_pointer(va as usize + 0x20)),
                va.byte_add(0x20)
            );
            assert_eq!(ApuFree(va), S_OK);
            assert_eq!(map_pointer(va as usize), 0);
        }
    }

    #[test]
    fn one_pointer_form_ignores_mappings_of_title_memory() {
        let _guard = serial();
        unsafe {
            // A mapping made by the older form is not ApuAlloc memory: 0 in the console's form.
            let mut mine = vec![0u8; 0x2000];
            let va = mine.as_mut_ptr().cast::<c_void>();
            let mut apu = 0;
            assert_eq!(map3(&mut apu, va, 0x100), S_OK);
            assert_ne!(apu, 0);
            assert_eq!(map_pointer(va as usize), 0);
            assert_eq!(ApuFree(va), S_OK);
        }
    }

    #[test]
    fn exports_resolve_by_file_name() {
        let _guard = serial();
        for n in [
            "AcpHalAllocateShapeContexts",
            "AcpHalCreate",
            "AcpHalReleaseShapeContexts",
            "ApuAlloc",
            "ApuCreateHeap",
            "ApuFree",
            "ApuIsVirtualAddressValid",
            "ApuMapApuAddress",
            "ApuMapVirtualAddress",
        ] {
            assert!(lookup("AcpHal.dll", n).is_some(), "{n}");
        }
    }

    #[test]
    fn create_heap_needs_a_size_and_repeats() {
        let _guard = serial();
        unsafe {
            assert_eq!(ApuCreateHeap(0, 0x100), E_INVALIDARG);
            assert_eq!(ApuCreateHeap(0x1000, 0), S_OK);
            assert_eq!(ApuCreateHeap(0x1000, 0), S_OK);
        }
    }

    #[test]
    fn alloc_aligns_zeroes_and_maps_both_ways() {
        let _guard = serial();
        unsafe {
            let (va, apu) = alloc(0x5780, 0x800);
            assert_eq!(apu % 0x800, 0);
            assert!(apu as u64 >= APU_BASE);
            assert_eq!(va as usize % 0x800, 0);
            assert!(std::slice::from_raw_parts(va.cast::<u8>(), 0x5780)
                .iter()
                .all(|&b| b == 0));
            assert_eq!(ApuMapApuAddress(apu), va);
            assert_eq!(ApuMapApuAddress(apu + 0x10), va.byte_add(0x10));
            assert_eq!(ApuMapApuAddress(apu + 0x5780), null_mut());
            assert_eq!(ApuMapApuAddress(0), null_mut());
            let mut back = 0;
            assert_eq!(map3(&mut back, va.byte_add(0x20), 16), S_OK);
            assert_eq!(back, apu + 0x20);
            assert_eq!(ApuIsVirtualAddressValid(va.byte_add(0x5000), 4), 1);
            assert_eq!(ApuIsVirtualAddressValid(null(), 4), 0);
            assert_eq!(ApuFree(va), S_OK);
            assert_eq!(ApuMapApuAddress(apu), null_mut());
            assert_eq!(ApuIsVirtualAddressValid(va, 4), 0);
            assert_eq!(ApuFree(va), E_INVALIDARG);
        }
    }

    #[test]
    fn alloc_rejects_bad_arguments() {
        let _guard = serial();
        unsafe {
            let (mut va, mut apu): (*mut c_void, u32) = (null_mut(), 0);
            assert_eq!(ApuAlloc(null_mut(), &mut apu, 16, 16, 0), E_INVALIDARG);
            assert_eq!(ApuAlloc(&mut va, &mut apu, 0, 16, 0), E_INVALIDARG);
            assert_eq!(ApuAlloc(&mut va, &mut apu, 16, 0, 0), E_INVALIDARG);
            assert_eq!(ApuAlloc(&mut va, &mut apu, 16, 2, 0), E_INVALIDARG);
            assert_eq!(ApuAlloc(&mut va, &mut apu, 16, 24, 0), E_INVALIDARG);
            assert!(va.is_null());
            // the device address is optional
            assert_eq!(ApuAlloc(&mut va, null_mut(), 16, 16, 0), S_OK);
            assert_eq!(ApuFree(va), S_OK);
            // more than the 32-bit device space holds
            assert_eq!(ApuAlloc(&mut va, &mut apu, u32::MAX, 16, 0), E_OUTOFMEMORY);
            assert_eq!(ApuFree(null_mut()), E_INVALIDARG);
        }
    }

    #[test]
    fn blocks_do_not_overlap_and_addresses_are_reused() {
        let _guard = serial();
        unsafe {
            let (a, apu_a) = alloc(0x1000, 0x1000);
            let (b, apu_b) = alloc(0x1000, 0x1000);
            assert!(apu_b >= apu_a + 0x1000 || apu_a >= apu_b + 0x1000);
            assert_eq!(ApuFree(a), S_OK);
            let (c, apu_c) = alloc(0x800, 0x800);
            assert_eq!(apu_c, apu_a);
            assert_eq!(ApuFree(b), S_OK);
            assert_eq!(ApuFree(c), S_OK);
        }
    }

    #[test]
    fn title_memory_maps_to_a_device_address_and_back() {
        let _guard = serial();
        unsafe {
            let mut mine = vec![0u8; 0x3000];
            let va = mine.as_mut_ptr().add(0x123).cast::<c_void>();
            let mut apu = 0;
            assert_eq!(map3(&mut apu, va, 0x100), S_OK);
            assert_eq!(apu as usize & 0xFFF, va as usize & 0xFFF);
            assert_eq!(ApuMapApuAddress(apu), va);
            assert_eq!(ApuMapApuAddress(apu + 0x20), va.byte_add(0x20));
            assert_eq!(ApuIsVirtualAddressValid(va, 4), 1);
            // inside the mapping: the same address; past its end: refused
            let mut again = 0;
            assert_eq!(map3(&mut again, va.byte_add(8), 8), S_OK);
            assert_eq!(again, apu + 8);
            assert_eq!(map3(&mut again, va.byte_add(8), 0x1000), E_INVALIDARG);
            assert_eq!(ApuFree(va), S_OK);
            assert_eq!(ApuMapApuAddress(apu), null_mut());
            assert_eq!(map3(null_mut(), va, 16), E_INVALIDARG);
            assert_eq!(map3(&mut again, null_mut(), 16), E_INVALIDARG);
            assert_eq!(map3(&mut again, va, 0), E_INVALIDARG);
        }
    }

    #[test]
    fn shape_contexts_are_allocated_replaced_and_released() {
        let _guard = serial();
        unsafe {
            assert_eq!(AcpHalAllocateShapeContexts(null_mut()), E_INVALIDARG);
            let mut req = [0u8; 96];
            req[..20].copy_from_slice(
                &[8u32, 0, 4, 0, 16]
                    .iter()
                    .flat_map(|c| c.to_le_bytes())
                    .collect::<Vec<_>>(),
            );
            assert_eq!(AcpHalAllocateShapeContexts(req.as_mut_ptr()), S_OK);
            fn ptr(req: &[u8; 96], i: usize) -> usize {
                usize::from_le_bytes(req[24 + 8 * i..32 + 8 * i].try_into().unwrap())
            }
            assert_ne!(ptr(&req, 0), 0);
            assert_eq!(ptr(&req, 1), 0);
            assert_ne!(ptr(&req, 2), 0);
            assert_ne!(ptr(&req, 4), 0);
            // the sixth count is zero: nothing written past the fifth pointer
            assert!(req[64..].iter().all(|&b| b == 0));
            let first = ptr(&req, 4);
            // the array is zeroed host memory of 16 contexts
            assert!(std::slice::from_raw_parts(first as *const u8, 16 * 64)
                .iter()
                .all(|&b| b == 0));
            // a second request replaces the first arrays
            assert_eq!(AcpHalAllocateShapeContexts(req.as_mut_ptr()), S_OK);
            assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
            assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
            // a sixth count writes the sixth pointer and the device addresses
            req[20..24].copy_from_slice(&2u32.to_le_bytes());
            assert_eq!(AcpHalAllocateShapeContexts(req.as_mut_ptr()), S_OK);
            let apu0 = req.as_ptr().add(72).cast::<u32>().read_unaligned();
            assert_eq!(ApuMapApuAddress(apu0) as usize, ptr(&req, 0));
            // a count that cannot be allocated fails and leaves the previous arrays
            req[..4].copy_from_slice(&u32::MAX.to_le_bytes());
            assert_eq!(AcpHalAllocateShapeContexts(req.as_mut_ptr()), E_OUTOFMEMORY);
            assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
        }
    }

    unsafe fn pop(h: *mut Hal) -> Option<Message> {
        let mut m = Message::default();
        ((*h).vtbl.pop_message)(h, &mut m).ne(&0).then_some(m)
    }

    #[test]
    fn hal_acknowledges_commands_and_ticks_frames() {
        let _guard = serial();
        unsafe {
            assert_eq!(AcpHalCreate(null_mut()), E_INVALIDARG);
            let mut h = null_mut();
            assert_eq!(AcpHalCreate(&mut h), S_OK);
            let v = (*h).vtbl;
            // nothing before Connect
            assert_eq!((v.submit)(h, 2, 7, 0, null(), 0), E_UNEXPECTED);
            assert_eq!((v.message_count)(h), 0);
            assert_eq!((v.connect)(h, 64, 64), S_OK);
            assert_eq!((v.submit)(h, 2, 0xF0F0_F0F0, 0, null(), 0), S_OK);
            // an id of 0 is not acknowledged
            assert_eq!((v.submit)(h, 9, 0, 0, null(), 0), S_OK);
            assert_eq!((v.message_count)(h), 1);
            let m = pop(h).unwrap();
            assert_eq!({ m.kind }, MSG_COMMAND_DONE);
            assert_eq!({ m.id }, 0xF0F0_F0F0);
            assert_eq!({ m.command }, 2);
            assert!(pop(h).is_none());
            // a frame is not due yet, and is after a while
            std::thread::sleep(FRAME * 3);
            assert_eq!((v.message_count)(h), 1);
            assert_eq!({ pop(h).unwrap().kind }, MSG_AUDIO_FRAME);
            assert_eq!((v.disconnect)(h), S_OK);
            assert_eq!({ pop(h).unwrap().kind }, MSG_DISCONNECTED);
            assert!(pop(h).is_none());
            assert_eq!((v.submit)(h, 2, 7, 0, null(), 0), E_UNEXPECTED);
            assert_eq!((v.pop_message)(h, null_mut()), 0);
            (v.release)(h);
        }
    }

    #[test]
    fn channel_frames_follow_the_clock() {
        let _guard = serial();
        let t0 = Instant::now();
        let mut ch = Channel::default();
        ch.connect(t0, 4);
        assert_eq!(ch.count(t0), 0);
        assert!(ch.pop(t0 + FRAME / 2).is_none());
        let m = ch.pop(t0 + FRAME).unwrap();
        assert_eq!({ m.kind }, MSG_AUDIO_FRAME);
        assert_eq!({ m.usec }, FRAME.as_micros() as u32);
        assert!(ch.pop(t0 + FRAME).is_none());
        assert!(ch.pop(t0 + FRAME * 2).is_some());
        // a title that stops polling gets at most 10 frames back, not thousands
        let late = t0 + Duration::from_secs(10);
        let n = std::iter::from_fn(|| ch.pop(late)).count();
        assert!((8..=10).contains(&n), "{n}");
    }

    #[test]
    fn message_layout_is_28_bytes_and_the_older_form_writes_24() {
        let _guard = serial();
        assert_eq!(std::mem::size_of::<Message>(), 28);
        let m = Message {
            kind: 0x10,
            dropped: 1,
            usec: 2,
            command: 14,
            id: 0x1122_3344_5566_7788,
            frame: 99,
        };
        // SAFETY: a packed plain struct seen as its bytes.
        let b: [u8; 28] = unsafe { std::mem::transmute(m) };
        assert_eq!(&b[12..16], &14u32.to_le_bytes());
        assert_eq!(&b[16..24], &0x1122_3344_5566_7788u64.to_le_bytes());
        assert_eq!(&b[24..28], &99u32.to_le_bytes());
        unsafe {
            let mut h = null_mut();
            assert_eq!(AcpHalCreate(&mut h), S_OK);
            let v = (*h).vtbl;
            assert_eq!((v.connect)(h, 8, 8), S_OK);
            assert_eq!((v.submit)(h, 5, 7, 0, null(), 0), S_OK);
            let mut out = [0xEEu8; 32];
            assert_eq!((v.pop_message)(h, out.as_mut_ptr().cast()), 1);
            assert_eq!(&out[16..24], &7u64.to_le_bytes());
            assert!(
                out[24..].iter().all(|&b| b == 0xEE),
                "nothing past 24 bytes"
            );
            (v.release)(h);
        }
    }

    #[test]
    fn console_messages_only_the_registered_kinds() {
        let _guard = serial();
        let t0 = Instant::now();
        let mut ch = Channel::default();
        ch.connect_as(t0, 64, true);
        assert_eq!(ch.message_bytes(), 28);
        // What this title registers: errors and the disconnect, nothing else.
        assert!(ch.submit_with(CMD_REGISTER, 0xF0F0_F0F0, Some(0xC0), t0));
        assert!(ch.submit_with(5, 0xF6F6_F6F6, Some(3), t0));
        assert!(ch.pop(t0 + FRAME * 3).is_none(), "no frame, no completion");
        assert_eq!(ch.count(t0 + FRAME * 3), 0);
        // Frames and completions once registered.
        let t1 = t0 + FRAME * 10;
        assert!(ch.submit_with(CMD_REGISTER, 0, Some(0x11), t1));
        assert!(ch.submit_with(18, 0xF1F1_F1F1, Some(4), t1 + FRAME / 2));
        let done = ch.pop(t1 + FRAME / 2).unwrap();
        assert_eq!(
            ({ done.kind }, { done.command }, { done.id }, { done.frame }),
            (MSG_COMMAND_DONE, 18, 0xF1F1_F1F1, 10)
        );
        let frame = ch.pop(t1 + FRAME / 2).unwrap();
        assert_eq!(({ frame.kind }, { frame.command }), (MSG_FRAME_START, 10));
        // Unregistered again: no frames.
        assert!(ch.submit_with(CMD_UNREGISTER, 0, Some(0x01), t1));
        assert!(ch.pop(t1 + FRAME * 5).is_none());
        ch.disconnect(t1 + FRAME * 5);
        assert_eq!({ ch.pop(t1 + FRAME * 5).unwrap().kind }, MSG_DISCONNECTED);
        assert!(ch.unregistered >= 2);
        // Without 0x80 registered the disconnect is not sent either.
        ch.connect_as(t0, 4, true);
        ch.disconnect(t0);
        assert!(ch.pop(t0).is_none());
    }

    #[test]
    fn older_messages_send_every_kind_with_frames_as_kind_2() {
        let _guard = serial();
        let t0 = Instant::now();
        let mut ch = Channel::default();
        ch.connect(t0, 64);
        assert_eq!(ch.message_bytes(), 24);
        assert!(ch.submit_with(CMD_REGISTER, 0xF0F0_F0F0, Some(0xC0), t0));
        let m = ch.pop(t0).unwrap();
        assert_eq!(
            ({ m.kind }, { m.command }, { m.frame }),
            (MSG_COMMAND_DONE, 2, 0)
        );
        let f = ch.pop(t0 + FRAME * 3).unwrap();
        assert_eq!(({ f.kind }, { f.command }), (MSG_AUDIO_FRAME, 0));
    }

    #[test]
    fn channel_queue_is_bounded_and_counts_drops() {
        let _guard = serial();
        let t0 = Instant::now();
        let mut ch = Channel::default();
        ch.connect(t0, 2);
        for id in 1..=4 {
            assert!(ch.submit(5, id, t0));
        }
        assert_eq!({ ch.pop(t0).unwrap().id }, 1);
        assert_eq!({ ch.pop(t0).unwrap().id }, 2);
        assert!(ch.pop(t0).is_none());
        assert!(ch.submit(5, 9, t0));
        assert_eq!({ ch.pop(t0).unwrap().dropped }, 2);
        // a reconnect forgets what was queued
        ch.submit(5, 10, t0);
        ch.connect(t0, 2);
        assert!(ch.pop(t0).is_none());
    }

    #[test]
    fn notification_word_is_set_when_it_is_a_device_address() {
        let _guard = serial();
        unsafe {
            let (va, apu) = alloc(0x100, 0x100);
            let mut h = null_mut();
            assert_eq!(AcpHalCreate(&mut h), S_OK);
            let v = (*h).vtbl;
            assert_eq!((v.connect)(h, 8, 8), S_OK);
            assert_eq!((v.submit)(h, 1, 0, 0, null(), apu + 8), S_OK);
            assert_eq!(va.byte_add(8).cast::<u32>().read(), 1);
            // a small value (a size) is left alone
            assert_eq!((v.submit)(h, 1, 0, 0, null(), 0x40), S_OK);
            (v.release)(h);
            assert_eq!(ApuFree(va), S_OK);
        }
    }
}
