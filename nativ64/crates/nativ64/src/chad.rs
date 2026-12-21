//! `chad.dll`: the console's DSP module (`XDsp*`, see `docs/audio.md`).
//!
//! A title connects to the processor's DSP, activates streams on it and submits one command
//! per block of a stream: two scales, an input buffer and an output buffer of floats. The
//! title uses it for sound that passes through an impulse response (reverb, and speakers in
//! the world such as TVs, radios and phone calls), which it then mixes itself.
//!
//! What is here: the calls with their real argument lists, the status block and the stream
//! handle an activation hands back, and commands that complete inside the submit call. What a
//! stream computes is not here: it is a hook ([`set_processors`]) that a build may fill. A
//! stream without a processor answers every command with a block of zeros, so the title hears
//! silence from it and nothing else changes.
//!
//! Facts used (argument lists, layouts, the checks; no code shared), as VIctory documents them
//! in its `victory-hle` (`modules/dsp.rs`, commit `eca45ac2`, and the scales in `03183b82`):
//!
//! - `XDspConnectWithMaximumStreamLimit(memory, bytes, response seconds, maximum streams,
//!   maximum channels, &dsp)`.
//! - `XDspActivate(dsp, &description, &status, &stream)`. The description is 28 bytes with no
//!   padding: kind (+0; 1 is a convolution), options (+4), frames per block (+8), channels
//!   (+12), floats in the response (+16), the response (+20, a pointer). A convolution has 1
//!   or 2 channels, 512 or 1024 frames and not option 4; any other kind has 1 channel and
//!   512, 1024 or 2048 frames; options 2 and 8 need 2 channels. Anything else is
//!   `E_INVALIDARG`, a null out-pointer `E_POINTER`, a stream past the connection's limit
//!   `E_OUTOFMEMORY`.
//! - The status block is 16 bytes that the title only reads: commands submitted (+0), the
//!   ticket of the last completed command (+4), a reserved word (+8), that command's result
//!   (+12). The title looks at it one block after a submit and takes a command that has not
//!   completed by then for an overrun.
//! - `XDspSubmitCommand(stream, &command, &ticket)`. The command is 32 bytes: the scale at
//!   the block's first frame and at its end (+0, +4, floats), the input (+8) and the output
//!   (+16), each a block of frames times channels floats, and a reserved word (+24). The
//!   ticket (optional) is the command's number, counted from 1.
//! - `XDspDeactivate(stream)`, `XDspDisconnect(dsp)`.
//!
//! Threading: a command is run on the thread that submits it and is complete when the call
//! returns, which is what the title's check one block later needs. No thread is started here.
//! The title's buffers are touched only during the call that passes them: the input is copied
//! to host memory, the processor works on host memory, the result is copied out. A processor
//! never sees a title pointer, so a buffer the title frees or reuses after the call cannot be
//! reached.
//!
//! `NATIV64_DSP=0` brings back the calls as they were before: activate, submit and
//! deactivate accept a live connection handle, write nothing and run nothing.
//!
//! Shortcuts: the memory block given at connect is not used. Connect checks nothing but its
//! out-pointer (a refused connect stops the title). A command without an output buffer is
//! completed without being handed to the processor.

use crate::audio_out::{first_sound, Producer};
use crate::com::{E_INVALIDARG, E_POINTER, HRESULT, S_OK};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

const E_OUTOFMEMORY: HRESULT = 0x8007_000Eu32 as i32;

/// The stream kind that convolves its input with a response.
pub const KIND_CONVOLUTION: u32 = 1;
/// Options that only a stereo stream may have.
const OPTIONS_STEREO: u32 = 2 | 8;
/// An option a convolution may not have.
const OPTION_NOT_CONVOLUTION: u32 = 4;
/// Floats of a response handed to a processor at most (64 MiB). A longer one is not copied
/// and its stream gets no processor.
const RESPONSE_MAX: u32 = 16 << 20;
/// A summary line is logged this often while streams are active.
const SUMMARY_EVERY: Duration = Duration::from_secs(5);
/// Distinct stream descriptions logged at most.
const DESCRIPTIONS_LOGGED: usize = 32;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether streams are run (`NATIV64_DSP=0`: not, the calls are the stubs they were). Read
/// once.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("NATIV64_DSP").is_none_or(|v| v != "0"))
}

// ------------------------------------------------------------------ the hook

/// What kind of blocks a stream carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub kind: u32,
    pub options: u32,
    /// Frames in a block.
    pub frames: u32,
    pub channels: u32,
}

impl Shape {
    /// Floats in one block.
    pub fn samples(&self) -> usize {
        self.frames as usize * self.channels as usize
    }

    /// Whether the console takes a stream of this shape.
    fn accepted(&self) -> bool {
        let block = if self.kind == KIND_CONVOLUTION {
            matches!(self.channels, 1 | 2)
                && matches!(self.frames, 0x200 | 0x400)
                && self.options & OPTION_NOT_CONVOLUTION == 0
        } else {
            self.channels == 1 && matches!(self.frames, 0x200 | 0x400 | 0x800)
        };
        block && (self.options & OPTIONS_STEREO == 0 || self.channels == 2)
    }
}

/// Computes one stream's blocks.
pub trait Processor: Send {
    /// One command. `input` and `output` each hold one block ([`Shape::samples`] floats) of
    /// host memory, and `output` arrives zeroed. `scale` is the command's pair: the scale at
    /// the block's first frame and at its end.
    fn process(&mut self, input: &[f32], output: &mut [f32], scale: [f32; 2]);
}

/// Makes the processors of the streams it can compute.
pub trait Processors: Sync {
    /// What the log calls it.
    fn name(&self) -> &'static str;
    /// A processor for a stream of this shape, or why it has none. `response` is a copy of
    /// the floats the title gave with the activation, as the title laid them out (empty when
    /// it gave none).
    fn open(&self, shape: Shape, response: &[f32]) -> Result<Box<dyn Processor>, &'static str>;
}

static PROCESSORS: OnceLock<&'static dyn Processors> = OnceLock::new();

/// Installs what computes the streams; false if something was installed already. Streams
/// activated earlier keep answering with silence.
pub fn set_processors(p: &'static dyn Processors) -> bool {
    PROCESSORS.set(p).is_ok()
}

fn processors() -> Option<&'static dyn Processors> {
    PROCESSORS.get().copied()
}

// ------------------------------------------------------------------ what the title sees

/// The description `XDspActivate` reads.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct Description {
    pub kind: u32,
    pub options: u32,
    pub frames: u32,
    pub channels: u32,
    pub response_floats: u32,
    pub response: *const f32,
}

/// The block a stream's owner polls. Only this module writes it.
#[repr(C)]
pub struct Status {
    pub submitted: AtomicU32,
    pub completed: AtomicU32,
    pub reserved: AtomicU32,
    pub result: AtomicI32,
}

/// One block of work for `XDspSubmitCommand`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Command {
    pub scale: [f32; 2],
    pub input: *const f32,
    pub output: *mut f32,
    pub reserved: u64,
}

// ------------------------------------------------------------------ connections and streams

/// What a connection handle points at.
struct Dsp {
    /// The stream limit given at connect.
    streams: u32,
    /// Tells this connection from an earlier one at the same address.
    serial: u64,
}

/// The live connections, as addresses: a handle is valid only while it is in here.
static LIVE: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static SERIAL: AtomicU64 = AtomicU64::new(1);

fn live() -> MutexGuard<'static, Vec<usize>> {
    lock(&LIVE)
}

fn valid(handle: *mut c_void) -> bool {
    !handle.is_null() && live().contains(&(handle as usize))
}

/// The status of a command on `handle`: accepted when it is a live connection. This is all
/// that activate, submit and deactivate do with `NATIV64_DSP=0`.
fn accept(handle: *mut c_void) -> HRESULT {
    if valid(handle) {
        S_OK
    } else {
        E_INVALIDARG
    }
}

struct Stream {
    /// Its connection's serial.
    dsp: u64,
    shape: Shape,
    status: Status,
    work: Mutex<Work>,
}

/// A stream's processor and the host copies of a block. The lock also puts the stream's
/// commands in order.
struct Work {
    processor: Option<Box<dyn Processor>>,
    input: Vec<f32>,
    output: Vec<f32>,
}

/// The active streams by handle (the address of the stream). A submit holds its own
/// reference, so a deactivate on another thread cannot free a stream that is being run.
static STREAMS: Mutex<Vec<(usize, Arc<Stream>)>> = Mutex::new(Vec::new());

fn stream(handle: *mut c_void) -> Option<Arc<Stream>> {
    lock(&STREAMS)
        .iter()
        .find(|(h, _)| *h == handle as usize)
        .map(|(_, s)| s.clone())
}

// ------------------------------------------------------------------ counters and log lines

static CONNECTED: AtomicBool = AtomicBool::new(false);
static ACTIVATED: AtomicU64 = AtomicU64::new(0);
static DEACTIVATED: AtomicU64 = AtomicU64::new(0);
static COMMANDS: AtomicU64 = AtomicU64::new(0);
static COMPUTED: AtomicU64 = AtomicU64::new(0);
static SILENT: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
/// The largest input and output sample since the last summary, as float bits.
static INPUT_PEAK: AtomicU32 = AtomicU32::new(0);
static OUTPUT_PEAK: AtomicU32 = AtomicU32::new(0);

/// What the DSP did since the process started.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    pub activated: u64,
    pub deactivated: u64,
    /// Commands taken, which is `computed + silent`.
    pub commands: u64,
    /// Blocks a processor computed.
    pub computed: u64,
    /// Blocks answered with zeros or without an output.
    pub silent: u64,
    /// Calls refused with an error.
    pub refused: u64,
    /// Streams active now.
    pub active: u32,
}

pub fn counters() -> Counters {
    Counters {
        activated: ACTIVATED.load(Ordering::Relaxed),
        deactivated: DEACTIVATED.load(Ordering::Relaxed),
        commands: COMMANDS.load(Ordering::Relaxed),
        computed: COMPUTED.load(Ordering::Relaxed),
        silent: SILENT.load(Ordering::Relaxed),
        refused: REFUSED.load(Ordering::Relaxed),
        active: lock(&STREAMS).len() as u32,
    }
}

/// Kinds of line that are logged once.
#[derive(Clone, Copy)]
#[repr(u32)]
enum Said {
    Connect = 1,
    Command = 1 << 1,
    Input = 1 << 2,
    NoInput = 1 << 3,
    NoOutput = 1 << 4,
    BadSample = 1 << 5,
    Panic = 1 << 6,
    Deactivate = 1 << 7,
    Disconnect = 1 << 8,
    Orphans = 1 << 9,
    ActivatePointer = 1 << 10,
    ActivateHandle = 1 << 11,
    ActivateLimit = 1 << 12,
    SubmitRefused = 1 << 13,
    DeactivateRefused = 1 << 14,
    DisconnectRefused = 1 << 15,
    DescriptionsFull = 1 << 16,
    Off = 1 << 17,
    OffActivate = 1 << 18,
    OffSubmit = 1 << 19,
    OffDeactivate = 1 << 20,
}

static SAID: AtomicU32 = AtomicU32::new(0);

/// True the first time it is asked about `what`.
fn first(what: Said) -> bool {
    let bit = what as u32;
    SAID.load(Ordering::Relaxed) & bit == 0 && SAID.fetch_or(bit, Ordering::Relaxed) & bit == 0
}

/// Counts a refused call and logs the first of its kind.
fn refuse(what: Said, hr: HRESULT, line: impl FnOnce() -> String) -> HRESULT {
    REFUSED.fetch_add(1, Ordering::Relaxed);
    if first(what) {
        eprintln!(
            "nativ64: audio: dsp: refused ({:#010x}): {}",
            hr as u32,
            line()
        );
    }
    hr
}

fn describe(shape: Shape, response_floats: u32) -> String {
    format!(
        "{} (kind {}), options {:#x}, {} frames, {} channel{}, response of {} floats",
        if shape.kind == KIND_CONVOLUTION {
            "convolution"
        } else {
            "transform"
        },
        shape.kind,
        shape.options,
        shape.frames,
        shape.channels,
        if shape.channels == 1 { "" } else { "s" },
        response_floats,
    )
}

/// Logs a stream description and what became of it, once per distinct description.
fn log_description(shape: Shape, response_floats: u32, outcome: &str) {
    static SEEN: Mutex<Vec<(Shape, u32, String)>> = Mutex::new(Vec::new());
    let mut seen = lock(&SEEN);
    if seen
        .iter()
        .any(|(s, r, o)| (*s, *r, o.as_str()) == (shape, response_floats, outcome))
    {
        return;
    }
    if seen.len() >= DESCRIPTIONS_LOGGED {
        if first(Said::DescriptionsFull) {
            eprintln!(
                "nativ64: audio: dsp: more than {DESCRIPTIONS_LOGGED} stream descriptions, \
                 the rest are not listed"
            );
        }
        return;
    }
    seen.push((shape, response_floats, outcome.to_string()));
    drop(seen);
    eprintln!(
        "nativ64: audio: dsp: stream description: {}: {outcome}",
        describe(shape, response_floats)
    );
}

fn db(x: f32) -> String {
    if x <= 0.0 {
        "-inf".into()
    } else {
        format!("{:.1}", 20.0 * x.log10())
    }
}

/// The summary of an interval, or `None` when no stream is active and nothing happened.
fn summary_line(
    elapsed: Duration,
    before: &Counters,
    now: &Counters,
    input_peak: f32,
    output_peak: f32,
) -> Option<String> {
    let d = |a: u64, b: u64| a.saturating_sub(b);
    let (activated, deactivated, commands, computed, silent, refused) = (
        d(now.activated, before.activated),
        d(now.deactivated, before.deactivated),
        d(now.commands, before.commands),
        d(now.computed, before.computed),
        d(now.silent, before.silent),
        d(now.refused, before.refused),
    );
    if now.active == 0 && activated + deactivated + commands + refused == 0 {
        return None;
    }
    Some(format!(
        "nativ64: audio: dsp: {:.1} s: streams active {} (activated {activated}, deactivated \
         {deactivated}), commands {commands}, blocks computed {computed}, answered with silence \
         {silent}, refused {refused}, input peak {:.4} ({} dBFS), output peak {:.4} ({} dBFS)",
        elapsed.as_secs_f64(),
        now.active,
        input_peak,
        db(input_peak),
        output_peak,
        db(output_peak),
    ))
}

struct Summary {
    since: Option<Instant>,
    at: Counters,
}

static SUMMARY: Mutex<Summary> = Mutex::new(Summary {
    since: None,
    at: Counters {
        activated: 0,
        deactivated: 0,
        commands: 0,
        computed: 0,
        silent: 0,
        refused: 0,
        active: 0,
    },
});

/// Logs the summary line when one is due. Every `XDsp` call asks, and so does the output
/// thread once a period, so that the line also comes while streams are active and idle.
pub fn tick() {
    if !CONNECTED.load(Ordering::Relaxed) {
        return;
    }
    let Ok(mut s) = SUMMARY.try_lock() else {
        return;
    };
    let now = Instant::now();
    let since = *s.since.get_or_insert(now);
    if now.duration_since(since) < SUMMARY_EVERY {
        return;
    }
    let c = counters();
    let input = f32::from_bits(INPUT_PEAK.swap(0, Ordering::Relaxed));
    let output = f32::from_bits(OUTPUT_PEAK.swap(0, Ordering::Relaxed));
    let line = summary_line(now.duration_since(since), &s.at, &c, input, output);
    s.since = Some(now);
    s.at = c;
    drop(s);
    if let Some(line) = line {
        eprintln!("{line}");
    }
}

/// Peak absolute value of `block`; a sample that is not a number or not finite is made 0 and
/// counted.
fn peak_and_scrub(block: &mut [f32]) -> (f32, usize) {
    let (mut peak, mut bad) = (0f32, 0);
    for s in block {
        if s.is_finite() {
            peak = peak.max(s.abs());
        } else {
            *s = 0.0;
            bad += 1;
        }
    }
    (peak, bad)
}

/// Peak absolute value of the finite samples of `block`.
fn peak(block: &[f32]) -> f32 {
    block
        .iter()
        .filter(|s| s.is_finite())
        .fold(0f32, |m, s| m.max(s.abs()))
}

// ------------------------------------------------------------------ the calls

unsafe fn activate(
    dsp: *mut c_void,
    description: *const Description,
    status: *mut *const Status,
    out: *mut *mut c_void,
) -> HRESULT {
    if status.is_null() || out.is_null() {
        return refuse(Said::ActivatePointer, E_POINTER, || {
            "XDspActivate without a place for the status block or the stream".into()
        });
    }
    if description.is_null() {
        return refuse(Said::ActivateHandle, E_INVALIDARG, || {
            "XDspActivate without a description".into()
        });
    }
    // The connection's limit and serial, read while the handle is known to be live.
    let connection = {
        let l = live();
        l.contains(&(dsp as usize)).then(|| {
            let d = &*dsp.cast::<Dsp>();
            (d.streams, d.serial)
        })
    };
    let Some((limit, serial)) = connection else {
        return refuse(Said::ActivateHandle, E_INVALIDARG, || {
            format!("XDspActivate on {dsp:p}, which is not a connection")
        });
    };
    let d = description.read_unaligned();
    let shape = Shape {
        kind: d.kind,
        options: d.options,
        frames: d.frames,
        channels: d.channels,
    };
    let (response, response_floats) = (d.response, d.response_floats);
    if !shape.accepted() {
        REFUSED.fetch_add(1, Ordering::Relaxed);
        log_description(shape, response_floats, "refused (0x80070057)");
        return E_INVALIDARG;
    }

    // The processor is made before the stream takes a place, outside every lock: it may copy
    // and transform a long response.
    let opened = match processors() {
        None => Err("no processor installed"),
        Some(_) if response_floats > RESPONSE_MAX => Err("the response is too long"),
        Some(p) => {
            let mut copy = vec![
                0f32;
                if response.is_null() {
                    0
                } else {
                    response_floats as usize
                }
            ];
            if !copy.is_empty() {
                // The title's floats, wherever they sit (bytes: they may be unaligned).
                std::ptr::copy_nonoverlapping(
                    response.cast::<u8>(),
                    copy.as_mut_ptr().cast::<u8>(),
                    copy.len() * 4,
                );
            }
            p.open(shape, &copy)
        }
    };
    let (processor, outcome) = match opened {
        Ok(p) => (
            Some(p),
            format!(
                "computed by {}",
                processors().map_or("a processor", |p| p.name())
            ),
        ),
        Err(why) => (
            None,
            format!("not computed, its blocks are silence ({why})"),
        ),
    };
    let samples = if processor.is_some() {
        shape.samples()
    } else {
        0
    };
    let new = Arc::new(Stream {
        dsp: serial,
        shape,
        status: Status {
            submitted: AtomicU32::new(0),
            completed: AtomicU32::new(0),
            reserved: AtomicU32::new(0),
            result: AtomicI32::new(S_OK),
        },
        work: Mutex::new(Work {
            input: vec![0f32; samples],
            output: vec![0f32; samples],
            processor,
        }),
    });
    let handle = Arc::as_ptr(&new) as usize;
    {
        let mut streams = lock(&STREAMS);
        let active = streams.iter().filter(|(_, s)| s.dsp == serial).count();
        if active >= limit as usize {
            drop(streams);
            return refuse(Said::ActivateLimit, E_OUTOFMEMORY, || {
                format!("XDspActivate with {active} streams active, the connection's limit")
            });
        }
        streams.push((handle, new.clone()));
    }
    status.write_unaligned(&new.status);
    out.write_unaligned(handle as *mut c_void);
    ACTIVATED.fetch_add(1, Ordering::Relaxed);
    log_description(shape, response_floats, &outcome);
    S_OK
}

unsafe fn submit(handle: *mut c_void, command: *const Command, ticket: *mut u32) -> HRESULT {
    if command.is_null() {
        return refuse(Said::SubmitRefused, E_INVALIDARG, || {
            "XDspSubmitCommand without a command".into()
        });
    }
    let Some(s) = stream(handle) else {
        return refuse(Said::SubmitRefused, E_INVALIDARG, || {
            format!("XDspSubmitCommand on {handle:p}, which is not an active stream")
        });
    };
    let c = command.read_unaligned();
    let samples = s.shape.samples();
    let mut w = lock(&s.work);
    let mut computed = false;
    if c.output.is_null() {
        if first(Said::NoOutput) {
            eprintln!(
                "nativ64: audio: dsp: a command without an output buffer (completed, not run)"
            );
        }
    } else if w.processor.is_some() && !c.input.is_null() {
        let Work {
            processor,
            input,
            output,
        } = &mut *w;
        // In and out as bytes: the title's buffers may be unaligned, and may be one buffer.
        std::ptr::copy_nonoverlapping(
            c.input.cast::<u8>(),
            input.as_mut_ptr().cast::<u8>(),
            samples * 4,
        );
        output.fill(0.0);
        let input_peak = peak(input);
        let ran = processor.as_mut().is_some_and(|p| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                p.process(input, output, c.scale)
            }))
            .is_ok()
        });
        if !ran {
            // A processor that panicked is not asked again; the stream goes on in silence.
            *processor = None;
            output.fill(0.0);
            if first(Said::Panic) {
                eprintln!(
                    "nativ64: audio: dsp: a processor panicked; its stream answers with silence \
                     from here on"
                );
            }
        }
        let (output_peak, bad) = peak_and_scrub(output);
        std::ptr::copy_nonoverlapping(
            output.as_ptr().cast::<u8>(),
            c.output.cast::<u8>(),
            samples * 4,
        );
        computed = ran;
        INPUT_PEAK.fetch_max(input_peak.to_bits(), Ordering::Relaxed);
        OUTPUT_PEAK.fetch_max(output_peak.to_bits(), Ordering::Relaxed);
        if bad != 0 && first(Said::BadSample) {
            eprintln!(
                "nativ64: audio: dsp: a processor gave {bad} samples that are not finite in one \
                 block; such samples are made 0"
            );
        }
        if input_peak > 0.0 && first(Said::Input) {
            eprintln!(
                "nativ64: audio: dsp: first non-silent input (peak {input_peak:.4}, {})",
                describe(s.shape, 0)
            );
        }
        if output_peak > 0.0 {
            first_sound(Producer::Dsp, || {
                format!("the DSP (peak {output_peak:.4}, {})", describe(s.shape, 0))
            });
        }
    } else {
        if c.input.is_null() && first(Said::NoInput) {
            eprintln!(
                "nativ64: audio: dsp: a command without an input buffer (answered with silence)"
            );
        }
        std::ptr::write_bytes(c.output.cast::<u8>(), 0, samples * 4);
    }
    // Complete before the call returns. The result is in place before the ticket that makes
    // the title look at it.
    let number = s.status.submitted.load(Ordering::Relaxed).wrapping_add(1);
    s.status.submitted.store(number, Ordering::Release);
    s.status.result.store(S_OK, Ordering::Release);
    s.status.completed.store(number, Ordering::Release);
    drop(w);
    if !ticket.is_null() {
        ticket.write_unaligned(number);
    }
    COMMANDS.fetch_add(1, Ordering::Relaxed);
    if computed {
        COMPUTED.fetch_add(1, Ordering::Relaxed);
    } else {
        SILENT.fetch_add(1, Ordering::Relaxed);
    }
    if first(Said::Command) {
        let set = |null: bool| if null { "null" } else { "set" };
        eprintln!(
            "nativ64: audio: dsp: first command: {}, scale {} to {}, input {}, output {}, \
             reserved {:#x}, ticket {number}, {}",
            describe(s.shape, 0),
            c.scale[0],
            c.scale[1],
            set(c.input.is_null()),
            set(c.output.is_null()),
            c.reserved,
            if computed {
                "computed"
            } else {
                "answered with silence"
            },
        );
    }
    S_OK
}

unsafe fn deactivate(handle: *mut c_void) -> HRESULT {
    let removed = {
        let mut streams = lock(&STREAMS);
        streams
            .iter()
            .position(|(h, _)| *h == handle as usize)
            .map(|i| streams.swap_remove(i))
    };
    // The stream (and its status block) is freed here, or when a submit that is still
    // running on another thread ends.
    let Some((_, s)) = removed else {
        return refuse(Said::DeactivateRefused, E_INVALIDARG, || {
            format!("XDspDeactivate on {handle:p}, which is not an active stream")
        });
    };
    DEACTIVATED.fetch_add(1, Ordering::Relaxed);
    if first(Said::Deactivate) {
        eprintln!(
            "nativ64: audio: dsp: first stream deactivated after {} commands ({})",
            s.status.completed.load(Ordering::Relaxed),
            describe(s.shape, 0)
        );
    }
    S_OK
}

win32! {
    module "chad";
    // (memory, bytes, response seconds, maximum streams, maximum channels, &handle)
    Native fn XDspConnectWithMaximumStreamLimit(memory: usize, bytes: u32, seconds: u32, streams: u32,
                                                channels: u32, handle: *mut *mut c_void) -> HRESULT {
        if handle.is_null() {
            return E_INVALIDARG;
        }
        let serial = SERIAL.fetch_add(1, Ordering::Relaxed);
        let p = Box::into_raw(Box::new(Dsp { streams, serial })).cast::<c_void>();
        live().push(p as usize);
        handle.write(p);
        if !enabled() {
            if first(Said::Off) {
                eprintln!(
                    "nativ64: audio: dsp: connected with NATIV64_DSP=0: streams are not run, \
                     the calls only accept a connection handle"
                );
            }
            return S_OK;
        }
        CONNECTED.store(true, Ordering::Relaxed);
        if first(Said::Connect) {
            eprintln!(
                "nativ64: audio: dsp: connected: memory {memory:#x} of {bytes:#x} bytes, responses \
                 up to {seconds} s, {streams} streams, {channels} channel{} at most; streams are {}",
                if channels == 1 { "" } else { "s" },
                match processors() {
                    Some(p) => format!("computed by {}", p.name()),
                    None => "answered with silence (no processor installed)".into(),
                }
            );
        }
        S_OK
    }
    // (connection, &description, &status block, &stream)
    Native fn XDspActivate(dsp: *mut c_void, description: *const Description,
                           status: *mut *const Status, stream: *mut *mut c_void) -> HRESULT {
        if !enabled() {
            if first(Said::OffActivate) {
                eprintln!("nativ64: audio: dsp: XDspActivate called (NATIV64_DSP=0: nothing is written)");
            }
            return accept(dsp);
        }
        let hr = activate(dsp, description, status, stream);
        tick();
        hr
    }
    // (stream, &command, &ticket)
    Native fn XDspSubmitCommand(stream: *mut c_void, command: *const Command,
                                ticket: *mut u32) -> HRESULT {
        if !enabled() {
            if first(Said::OffSubmit) {
                eprintln!("nativ64: audio: dsp: XDspSubmitCommand called (NATIV64_DSP=0: nothing is run)");
            }
            return accept(stream);
        }
        let hr = submit(stream, command, ticket);
        tick();
        hr
    }
    // (stream)
    Native fn XDspDeactivate(stream: *mut c_void) -> HRESULT {
        if !enabled() {
            if first(Said::OffDeactivate) {
                eprintln!("nativ64: audio: dsp: XDspDeactivate called (NATIV64_DSP=0)");
            }
            return accept(stream);
        }
        let hr = deactivate(stream);
        tick();
        hr
    }
    // Frees the connection; the handle is refused afterwards. Streams it still has stay
    // active until they are deactivated.
    Native fn XDspDisconnect(handle: *mut c_void) -> HRESULT {
        let mut l = live();
        let Some(i) = l.iter().position(|&p| p == handle as usize) else {
            drop(l);
            if !enabled() {
                return E_INVALIDARG;
            }
            return refuse(Said::DisconnectRefused, E_INVALIDARG, || {
                format!("XDspDisconnect on {handle:p}, which is not a connection")
            });
        };
        l.swap_remove(i);
        drop(l);
        let dsp = Box::from_raw(handle.cast::<Dsp>());
        if enabled() {
            let left = lock(&STREAMS).iter().filter(|(_, s)| s.dsp == dsp.serial).count();
            if left != 0 && first(Said::Orphans) {
                eprintln!(
                    "nativ64: audio: dsp: disconnected with {left} streams still active; they \
                     stay until deactivated"
                );
            } else if first(Said::Disconnect) {
                eprintln!("nativ64: audio: dsp: disconnected");
            }
            tick();
        }
        S_OK
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lookup;
    use std::ptr::{null, null_mut};

    /// The tests share the stream table, the counters and the processors: one at a time.
    fn serial() -> MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        lock(&LOCK)
    }

    /// A stand-in for a build's processors. It takes mono 1024-frame convolutions with a
    /// response, and gives `input * response[0] * scale[0] + scale[1] + blocks so far`.
    struct Fake;

    struct FakeStream {
        first: f32,
        blocks: u32,
    }

    /// Inputs that make the stand-in misbehave.
    const GIVE_NAN: f32 = 1234.5;
    const PANIC: f32 = 4321.5;

    impl Processor for FakeStream {
        fn process(&mut self, input: &[f32], output: &mut [f32], scale: [f32; 2]) {
            assert_eq!(input.len(), 0x400);
            assert_eq!(output.len(), 0x400);
            assert!(output.iter().all(|&o| o == 0.0));
            if input[0] == PANIC {
                panic!("the stand-in was asked to panic");
            }
            for (o, i) in output.iter_mut().zip(input) {
                *o = i * self.first * scale[0] + scale[1] + self.blocks as f32;
            }
            if input[0] == GIVE_NAN {
                output[1] = f32::NAN;
                output[2] = f32::INFINITY;
            }
            self.blocks += 1;
        }
    }

    impl Processors for Fake {
        fn name(&self) -> &'static str {
            "a stand-in"
        }
        fn open(&self, shape: Shape, response: &[f32]) -> Result<Box<dyn Processor>, &'static str> {
            if (shape.kind, shape.channels, shape.frames) != (KIND_CONVOLUTION, 1, 0x400) {
                return Err("not a mono convolution of 1024 frames");
            }
            let first = *response.first().ok_or("no response")?;
            Ok(Box::new(FakeStream { first, blocks: 0 }))
        }
    }

    static FAKE: Fake = Fake;

    fn with_fake() -> MutexGuard<'static, ()> {
        let g = serial();
        set_processors(&FAKE);
        g
    }

    unsafe fn connect(streams: u32) -> *mut c_void {
        let mut h = null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(0x1000, 0x10_0000, 24, streams, 1, &mut h),
            S_OK
        );
        assert!(!h.is_null());
        h
    }

    fn mono(response: &[f32]) -> Description {
        Description {
            kind: KIND_CONVOLUTION,
            options: 0,
            frames: 0x400,
            channels: 1,
            response_floats: response.len() as u32,
            response: response.as_ptr(),
        }
    }

    unsafe fn open(dsp: *mut c_void, d: &Description) -> (*const Status, *mut c_void) {
        let (mut status, mut stream) = (null(), null_mut());
        assert_eq!(XDspActivate(dsp, d, &mut status, &mut stream), S_OK);
        assert!(!status.is_null() && !stream.is_null());
        (status, stream)
    }

    fn command(scale: [f32; 2], input: &[f32], output: &mut [f32]) -> Command {
        Command {
            scale,
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            reserved: 0,
        }
    }

    unsafe fn read(status: *const Status) -> (u32, u32, u32, HRESULT) {
        let s = &*status;
        (
            s.submitted.load(Ordering::Acquire),
            s.completed.load(Ordering::Acquire),
            s.reserved.load(Ordering::Acquire),
            s.result.load(Ordering::Acquire),
        )
    }

    #[test]
    fn exports_resolve_by_file_name() {
        for n in [
            "XDspActivate",
            "XDspConnectWithMaximumStreamLimit",
            "XDspDeactivate",
            "XDspDisconnect",
            "XDspSubmitCommand",
        ] {
            assert!(lookup("chad.dll", n).is_some(), "{n}");
        }
    }

    #[test]
    fn the_layouts_are_the_title_s() {
        use std::mem::{offset_of, size_of};
        assert_eq!(size_of::<Description>(), 28);
        assert_eq!(offset_of!(Description, kind), 0);
        assert_eq!(offset_of!(Description, options), 4);
        assert_eq!(offset_of!(Description, frames), 8);
        assert_eq!(offset_of!(Description, channels), 12);
        assert_eq!(offset_of!(Description, response_floats), 16);
        assert_eq!(offset_of!(Description, response), 20);
        assert_eq!(size_of::<Status>(), 16);
        assert_eq!(offset_of!(Status, submitted), 0);
        assert_eq!(offset_of!(Status, completed), 4);
        assert_eq!(offset_of!(Status, reserved), 8);
        assert_eq!(offset_of!(Status, result), 12);
        assert_eq!(size_of::<Command>(), 32);
        assert_eq!(offset_of!(Command, scale), 0);
        assert_eq!(offset_of!(Command, input), 8);
        assert_eq!(offset_of!(Command, output), 16);
        assert_eq!(offset_of!(Command, reserved), 24);
    }

    #[test]
    fn an_activation_writes_the_status_block_and_the_stream() {
        let _g = with_fake();
        unsafe {
            let dsp = connect(0x80);
            let (status, stream) = open(dsp, &mono(&[0.5, 9.0]));
            assert_ne!(stream, dsp);
            assert_eq!(read(status), (0, 0, 0, S_OK));
            assert_eq!(XDspDeactivate(stream), S_OK);
            assert_eq!(XDspDisconnect(dsp), S_OK);
        }
    }

    #[test]
    fn a_command_is_run_and_complete_when_submit_returns() {
        let _g = with_fake();
        unsafe {
            let dsp = connect(0x80);
            let before = counters();
            let (status, stream) = open(dsp, &mono(&[0.5]));
            let input: Vec<f32> = (0..0x400).map(|i| i as f32 / 1024.0).collect();
            let mut output = vec![7f32; 0x400];
            let mut ticket = 0u32;
            let c = command([2.0, 0.25], &input, &mut output);
            assert_eq!(XDspSubmitCommand(stream, &c, &mut ticket), S_OK);
            assert_eq!(ticket, 1);
            assert_eq!(read(status), (1, 1, 0, S_OK));
            for (i, o) in output.iter().enumerate() {
                assert_eq!(*o, input[i] * 0.5 * 2.0 + 0.25, "sample {i}");
            }
            // The second block comes from the same processor; the ticket is optional.
            assert_eq!(XDspSubmitCommand(stream, &c, null_mut()), S_OK);
            assert_eq!(read(status), (2, 2, 0, S_OK));
            assert_eq!(output[0x3FF], input[0x3FF] * 0.5 * 2.0 + 0.25 + 1.0);
            assert_eq!(XDspSubmitCommand(stream, &c, &mut ticket), S_OK);
            assert_eq!(ticket, 3);
            let after = counters();
            assert_eq!(after.activated - before.activated, 1);
            assert_eq!(after.commands - before.commands, 3);
            assert_eq!(after.computed - before.computed, 3);
            assert_eq!(after.silent, before.silent);
            assert_eq!(after.active, before.active + 1);
            assert_eq!(XDspDeactivate(stream), S_OK);
            assert_eq!(counters().active, before.active);
            assert_eq!(XDspDisconnect(dsp), S_OK);
        }
    }

    #[test]
    fn a_stream_without_a_processor_answers_with_silence() {
        let _g = with_fake();
        unsafe {
            let dsp = connect(0x80);
            let response = [0.5f32; 16];
            // Three streams the stand-in does not take: stereo, 512 frames, another kind.
            let stereo = Description {
                options: 2,
                channels: 2,
                ..mono(&response)
            };
            let short = Description {
                frames: 0x200,
                ..mono(&response)
            };
            let transform = Description {
                kind: 2,
                frames: 0x800,
                response_floats: 0,
                response: null(),
                ..mono(&response)
            };
            for d in [stereo, short, transform] {
                let before = counters();
                let (status, stream) = open(dsp, &d);
                let samples = (d.frames * d.channels) as usize;
                let input = vec![0.5f32; samples];
                // One float more than a block: it must stay as it is.
                let mut output = vec![1f32; samples + 1];
                let mut ticket = 0u32;
                let c = command([1.0, 1.0], &input, &mut output);
                assert_eq!(XDspSubmitCommand(stream, &c, &mut ticket), S_OK);
                assert_eq!(ticket, 1);
                assert_eq!(read(status), (1, 1, 0, S_OK));
                assert!(output[..samples].iter().all(|&o| o == 0.0));
                assert_eq!(output[samples], 1.0);
                let after = counters();
                assert_eq!(after.silent - before.silent, 1);
                assert_eq!(after.computed, before.computed);
                assert_eq!(XDspDeactivate(stream), S_OK);
            }
            assert_eq!(XDspDisconnect(dsp), S_OK);
        }
    }

    #[test]
    fn commands_without_a_buffer_are_completed() {
        let _g = with_fake();
        unsafe {
            let dsp = connect(0x80);
            let (status, stream) = open(dsp, &mono(&[1.0]));
            let input = vec![0.5f32; 0x400];
            let mut output = vec![1f32; 0x400];
            let mut ticket = 0u32;
            // No input: zeros.
            let mut c = command([1.0, 0.0], &input, &mut output);
            c.input = null();
            assert_eq!(XDspSubmitCommand(stream, &c, &mut ticket), S_OK);
            assert_eq!(ticket, 1);
            assert!(output.iter().all(|&o| o == 0.0));
            // No output: nothing to write, the command still completes.
            let mut c = command([1.0, 0.0], &input, &mut output);
            c.output = null_mut();
            assert_eq!(XDspSubmitCommand(stream, &c, &mut ticket), S_OK);
            assert_eq!(ticket, 2);
            assert_eq!(read(status), (2, 2, 0, S_OK));
            // The processor was not asked for either: its count of blocks is still 0.
            let c = command([1.0, 0.0], &input, &mut output);
            assert_eq!(XDspSubmitCommand(stream, &c, &mut ticket), S_OK);
            assert_eq!(output[0], 0.5);
            assert_eq!(XDspDeactivate(stream), S_OK);
            assert_eq!(XDspDisconnect(dsp), S_OK);
        }
    }

    #[test]
    fn descriptions_the_console_refuses() {
        let _g = with_fake();
        unsafe {
            let dsp = connect(0x80);
            let response = [0.5f32; 4];
            let m = mono(&response);
            let bad = [
                // a mono stream with a stereo option
                Description { options: 2, ..m },
                Description { options: 8, ..m },
                // a convolution of 2048 frames, of no frames, with option 4, of 3 channels
                Description { frames: 0x800, ..m },
                Description { frames: 0, ..m },
                Description { options: 4, ..m },
                Description { channels: 3, ..m },
                Description { channels: 0, ..m },
                // another kind in stereo, or of a block size it does not have
                Description {
                    kind: 2,
                    channels: 2,
                    ..m
                },
                Description {
                    kind: 0,
                    frames: 0x100,
                    ..m
                },
            ];
            let before = counters();
            for d in bad {
                let mut status = 1usize as *const Status;
                let mut stream = 2usize as *mut c_void;
                assert_eq!(
                    XDspActivate(dsp, &d, &mut status, &mut stream),
                    E_INVALIDARG
                );
                // Nothing is written for a refused activation.
                assert_eq!((status as usize, stream as usize), (1, 2));
            }
            let after = counters();
            assert_eq!(after.refused - before.refused, bad.len() as u64);
            assert_eq!(after.active, before.active);
            // Shapes it takes: stereo with its options, 512 frames, other kinds up to 2048.
            let good = [
                Description {
                    options: 2 | 8,
                    channels: 2,
                    ..m
                },
                Description { frames: 0x200, ..m },
                Description {
                    kind: 2,
                    frames: 0x800,
                    ..m
                },
                Description {
                    kind: 7,
                    options: 4,
                    frames: 0x200,
                    ..m
                },
            ];
            for d in good {
                let (_, stream) = open(dsp, &d);
                assert_eq!(XDspDeactivate(stream), S_OK);
            }
            assert_eq!(XDspDisconnect(dsp), S_OK);
        }
    }

    #[test]
    fn null_pointers_and_dead_handles_are_refused() {
        let _g = with_fake();
        unsafe {
            let dsp = connect(4);
            let d = mono(&[1.0]);
            let (mut status, mut stream) = (null(), null_mut());
            assert_eq!(XDspActivate(dsp, &d, null_mut(), &mut stream), E_POINTER);
            assert_eq!(XDspActivate(dsp, &d, &mut status, null_mut()), E_POINTER);
            assert_eq!(
                XDspActivate(dsp, null(), &mut status, &mut stream),
                E_INVALIDARG
            );
            let mut local = 0u64;
            let bogus = (&mut local as *mut u64).cast::<c_void>();
            for h in [null_mut(), bogus] {
                assert_eq!(XDspActivate(h, &d, &mut status, &mut stream), E_INVALIDARG);
                assert_eq!(
                    XDspSubmitCommand(h, &command([1.0; 2], &[], &mut []), null_mut()),
                    E_INVALIDARG
                );
                assert_eq!(XDspDeactivate(h), E_INVALIDARG);
                assert_eq!(XDspDisconnect(h), E_INVALIDARG);
            }
            assert!(status.is_null() && stream.is_null());
            // A connection is not a stream, and a stream is not a connection.
            assert_eq!(
                XDspSubmitCommand(dsp, &command([1.0; 2], &[], &mut []), null_mut()),
                E_INVALIDARG
            );
            assert_eq!(XDspDeactivate(dsp), E_INVALIDARG);
            let (_, s) = open(dsp, &d);
            assert_eq!(XDspActivate(s, &d, &mut status, &mut stream), E_INVALIDARG);
            assert_eq!(XDspDisconnect(s), E_INVALIDARG);
            assert_eq!(XDspSubmitCommand(s, null(), null_mut()), E_INVALIDARG);
            assert_eq!(XDspDeactivate(s), S_OK);
            assert_eq!(XDspDisconnect(dsp), S_OK);
        }
    }

    #[test]
    fn a_deactivated_stream_is_refused() {
        let _g = with_fake();
        unsafe {
            let dsp = connect(4);
            let (_, stream) = open(dsp, &mono(&[1.0]));
            assert_eq!(XDspDeactivate(stream), S_OK);
            let input = vec![0.5f32; 0x400];
            let mut output = vec![1f32; 0x400];
            let mut ticket = 77u32;
            let c = command([1.0; 2], &input, &mut output);
            assert_eq!(XDspSubmitCommand(stream, &c, &mut ticket), E_INVALIDARG);
            assert_eq!(ticket, 77);
            assert!(output.iter().all(|&o| o == 1.0));
            assert_eq!(XDspDeactivate(stream), E_INVALIDARG);
            assert_eq!(XDspDisconnect(dsp), S_OK);
        }
    }

    #[test]
    fn a_disconnected_handle_is_refused() {
        let _g = with_fake();
        unsafe {
            let h = connect(4);
            assert_eq!(XDspDisconnect(h), S_OK);
            let (mut status, mut stream) = (null(), null_mut());
            assert_eq!(
                XDspActivate(h, &mono(&[1.0]), &mut status, &mut stream),
                E_INVALIDARG
            );
            assert_eq!(XDspDisconnect(h), E_INVALIDARG);
        }
    }

    #[test]
    fn connect_needs_a_place_for_the_handle() {
        unsafe {
            assert_eq!(
                XDspConnectWithMaximumStreamLimit(0, 0, 0, 1, 0, null_mut()),
                E_INVALIDARG
            );
        }
    }

    #[test]
    fn the_connection_s_stream_limit_holds() {
        let _g = with_fake();
        unsafe {
            let dsp = connect(2);
            let other = connect(1);
            let d = mono(&[1.0]);
            let (_, a) = open(dsp, &d);
            let (_, b) = open(dsp, &d);
            let mut status = 1usize as *const Status;
            let mut stream = 2usize as *mut c_void;
            assert_eq!(
                XDspActivate(dsp, &d, &mut status, &mut stream),
                E_OUTOFMEMORY
            );
            assert_eq!((status as usize, stream as usize), (1, 2));
            // Each connection counts its own streams.
            let (_, c) = open(other, &d);
            assert_eq!(XDspDeactivate(a), S_OK);
            let (_, a) = open(dsp, &d);
            // A stream outlives its connection until it is deactivated.
            assert_eq!(XDspDisconnect(dsp), S_OK);
            let input = vec![0.5f32; 0x400];
            let mut output = vec![0f32; 0x400];
            let cmd = command([1.0, 0.0], &input, &mut output);
            assert_eq!(XDspSubmitCommand(b, &cmd, null_mut()), S_OK);
            assert_eq!(output[0], 0.5);
            for s in [a, b, c] {
                assert_eq!(XDspDeactivate(s), S_OK);
            }
            assert_eq!(XDspDisconnect(other), S_OK);
        }
    }

    #[test]
    fn unaligned_and_shared_buffers_are_taken() {
        let _g = with_fake();
        unsafe {
            let dsp = connect(4);
            // The response, the description, the command and the block one byte off.
            let mut response = vec![0u8; 4 * 4 + 1];
            response[1..5].copy_from_slice(&0.5f32.to_le_bytes());
            let mut d = vec![0u8; 28 + 1];
            d.as_mut_ptr()
                .add(1)
                .cast::<Description>()
                .write_unaligned(Description {
                    response_floats: 4,
                    response: response.as_ptr().add(1).cast(),
                    ..mono(&[])
                });
            let mut out = [0u8; 2 * 8 + 1];
            assert_eq!(
                XDspActivate(
                    dsp,
                    d.as_ptr().add(1).cast(),
                    out.as_mut_ptr().add(1).cast(),
                    out.as_mut_ptr().add(9).cast()
                ),
                S_OK
            );
            let status = out.as_ptr().add(1).cast::<*const Status>().read_unaligned();
            let stream = out.as_ptr().add(9).cast::<*mut c_void>().read_unaligned();
            // One buffer for input and output.
            let mut block = vec![0u8; 0x400 * 4 + 1];
            for i in 0..0x400 {
                block[1 + i * 4..5 + i * 4].copy_from_slice(&(i as f32).to_le_bytes());
            }
            let mut c = vec![0u8; 32 + 1];
            c.as_mut_ptr()
                .add(1)
                .cast::<Command>()
                .write_unaligned(Command {
                    scale: [1.0, 0.0],
                    input: block.as_ptr().add(1).cast(),
                    output: block.as_mut_ptr().add(1).cast(),
                    reserved: 0,
                });
            let mut ticket = [0u8; 5];
            assert_eq!(
                XDspSubmitCommand(
                    stream,
                    c.as_ptr().add(1).cast(),
                    ticket.as_mut_ptr().add(1).cast()
                ),
                S_OK
            );
            assert_eq!(ticket[1..5], 1u32.to_le_bytes());
            assert_eq!(read(status), (1, 1, 0, S_OK));
            for i in 0..0x400 {
                let v = f32::from_le_bytes(block[1 + i * 4..5 + i * 4].try_into().unwrap());
                assert_eq!(v, i as f32 * 0.5, "sample {i}");
            }
            assert_eq!(XDspDeactivate(stream), S_OK);
            assert_eq!(XDspDisconnect(dsp), S_OK);
        }
    }

    #[test]
    fn what_a_processor_gets_wrong_stays_out_of_the_title_s_mix() {
        let _g = with_fake();
        unsafe {
            let dsp = connect(4);
            let (status, stream) = open(dsp, &mono(&[1.0]));
            let mut input = vec![0.5f32; 0x400];
            let mut output = vec![9f32; 0x400];
            // Samples that are not finite become 0.
            input[0] = GIVE_NAN;
            let c = command([1.0, 0.0], &input, &mut output);
            assert_eq!(XDspSubmitCommand(stream, &c, null_mut()), S_OK);
            assert_eq!(output[..4], [GIVE_NAN, 0.0, 0.0, 0.5]);
            // A panic gives a silent block, and silence from then on, with tickets as before.
            input[0] = PANIC;
            let before = counters();
            let mut ticket = 0u32;
            let c = command([1.0, 0.0], &input, &mut output);
            assert_eq!(XDspSubmitCommand(stream, &c, &mut ticket), S_OK);
            assert_eq!(ticket, 2);
            assert!(output.iter().all(|&o| o == 0.0));
            input[0] = 0.5;
            output.fill(9.0);
            let c = command([1.0, 0.0], &input, &mut output);
            assert_eq!(XDspSubmitCommand(stream, &c, &mut ticket), S_OK);
            assert_eq!(ticket, 3);
            assert!(output.iter().all(|&o| o == 0.0));
            assert_eq!(read(status), (3, 3, 0, S_OK));
            let after = counters();
            assert_eq!(after.silent - before.silent, 2);
            assert_eq!(after.computed, before.computed);
            assert_eq!(XDspDeactivate(stream), S_OK);
            assert_eq!(XDspDisconnect(dsp), S_OK);
        }
    }

    #[test]
    fn submits_and_a_deactivate_from_other_threads() {
        let _g = with_fake();
        unsafe {
            let dsp = connect(4);
            let (status, stream) = open(dsp, &mono(&[1.0]));
            let (status, stream) = (status as usize, stream as usize);
            const EACH: u32 = 200;
            let threads: Vec<_> = (0..4)
                .map(|_| {
                    std::thread::spawn(move || {
                        let input = vec![0.25f32; 0x400];
                        let mut output = vec![0f32; 0x400];
                        let mut tickets = Vec::new();
                        for _ in 0..EACH {
                            let mut ticket = 0u32;
                            let c = command([1.0, 0.0], &input, &mut output);
                            let hr = XDspSubmitCommand(stream as *mut c_void, &c, &mut ticket);
                            assert_eq!(hr, S_OK);
                            // The command is complete: the status block is at this ticket or later.
                            let s = &*(status as *const Status);
                            assert!(s.completed.load(Ordering::Acquire) >= ticket);
                            tickets.push(ticket);
                        }
                        tickets
                    })
                })
                .collect();
            let mut all: Vec<u32> = threads
                .into_iter()
                .flat_map(|t| t.join().unwrap())
                .collect();
            all.sort_unstable();
            assert_eq!(all, (1..=4 * EACH).collect::<Vec<_>>());
            assert_eq!(read(status as *const Status), (4 * EACH, 4 * EACH, 0, S_OK));

            // A deactivate while another thread submits: each submit is run or refused.
            let submitter = std::thread::spawn(move || {
                let input = vec![0.25f32; 0x400];
                let mut output = vec![0f32; 0x400];
                let mut taken = 0u32;
                loop {
                    let c = command([1.0, 0.0], &input, &mut output);
                    match XDspSubmitCommand(stream as *mut c_void, &c, null_mut()) {
                        S_OK => taken += 1,
                        hr => {
                            assert_eq!(hr, E_INVALIDARG);
                            return taken;
                        }
                    }
                }
            });
            std::thread::sleep(Duration::from_millis(5));
            assert_eq!(XDspDeactivate(stream as *mut c_void), S_OK);
            submitter.join().unwrap();
            assert_eq!(XDspDisconnect(dsp), S_OK);
        }
    }

    #[test]
    fn the_summary_line() {
        let before = Counters {
            activated: 3,
            deactivated: 1,
            commands: 100,
            computed: 60,
            silent: 40,
            refused: 2,
            active: 2,
        };
        let now = Counters {
            activated: 5,
            deactivated: 2,
            commands: 568,
            computed: 294,
            silent: 274,
            refused: 3,
            active: 3,
        };
        assert_eq!(
            summary_line(Duration::from_millis(5004), &before, &now, 0.5, 0.0).unwrap(),
            "nativ64: audio: dsp: 5.0 s: streams active 3 (activated 2, deactivated 1), commands \
             468, blocks computed 234, answered with silence 234, refused 1, input peak 0.5000 \
             (-6.0 dBFS), output peak 0.0000 (-inf dBFS)"
        );
        // Streams that are active and idle still get their line; no stream and no call, none.
        let idle = Counters {
            active: 1,
            ..before
        };
        assert!(summary_line(SUMMARY_EVERY, &before, &idle, 0.0, 0.0).is_some());
        let none = Counters {
            active: 0,
            ..before
        };
        assert!(summary_line(SUMMARY_EVERY, &before, &none, 0.0, 0.0).is_none());
        let refused = Counters { refused: 3, ..none };
        assert!(summary_line(SUMMARY_EVERY, &before, &refused, 0.0, 0.0).is_some());
    }

    #[test]
    fn peaks_skip_what_is_not_a_number() {
        let mut block = [0.25, -0.75, f32::NAN, f32::NEG_INFINITY, 0.5];
        assert_eq!(peak(&block), 0.75);
        assert_eq!(peak_and_scrub(&mut block), (0.75, 2));
        assert_eq!(block, [0.25, -0.75, 0.0, 0.0, 0.5]);
    }
}
