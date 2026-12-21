//! `xapu.dll`: the console's audio decoder queue (see `docs/audio.md`).
//!
//! A title connects once, gets a block of memory for its packets and output, queues per-stream
//! commands (activate, deactivate, process, notify, reset) and dequeues one result per command.
//! Every command completes when it is queued, so its result is ready at once and results come
//! in command order. A process command decodes its Opus packet with the host's libopus
//! (`opus.rs`) into the command's output: float32, interleaved, or one channel after the other
//! when the connection asked for deinterleaved output; frames from `first_frame` on, at most
//! `frames` of them and as many as the output holds. Without libopus it writes silence of the
//! length asked for, as before (one log line says so).
//!
//! A connection asks for one kind of processing. Kind 1 decodes, as above. Kinds 2 and 3 go
//! through a sample-rate converter (after larp's): kind 2 decodes the packet first, kind 3 takes
//! float PCM from the title. The converter reads `pitch` input frames per output frame between
//! neighbouring frames (linear), the pitch moving toward each command's target by its ramp per
//! output frame (1/8 to 8), and gives out whole outputs of the connection's `frames_per_output`,
//! or what it has when the command asks to flush. This title connects for kind 1 (VI saw
//! `frames_per_output` 0, which only kind 1 takes); the connect line says which.
//!
//! With `NATIV64_XAPU_WORKER=1` the enqueue only copies the command into the connection's queue,
//! as the console's does, and a worker thread of the connection carries the commands out in
//! order, outside the lock the title's calls take, and posts their results (and sets the
//! event) in the same order. The worker owns the decoders and one scratch buffer: a packet
//! allocates nothing. It never calls title code.

use crate::com::{E_INVALIDARG, HRESULT, S_OK};
use crate::handles::{self, Handle};
use std::alloc::Layout;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

pub const E_OUTOFMEMORY: HRESULT = 0x8007_000Eu32 as i32;
pub const XAPU_QUEUE_FULL: HRESULT = 0x8AC8_1000u32 as i32;
/// `XApuDequeueResult` with nothing to return, which titles poll for.
pub const XAPU_NO_RESULTS: HRESULT = 0x8AC8_1001u32 as i32;
pub const XAPU_INVALID_COMMAND: HRESULT = 0x8AC8_1002u32 as i32;
pub const XAPU_INVALID_STREAM: HRESULT = 0x8AC8_1003u32 as i32;
/// A packet libopus refuses (VI's code).
pub const XAPU_BAD_PACKET: HRESULT = 0x8AC8_1008u32 as i32;

pub const ACTIVATE: u32 = 1;
pub const DEACTIVATE: u32 = 2;
pub const PROCESS: u32 = 3;
pub const NOTIFY: u32 = 4;
pub const RESET: u32 = 5;

/// Processing kinds of a connection: Opus decoded; Opus decoded, then rate-converted; float
/// PCM rate-converted.
pub const KIND_DECODE: u32 = 1;
pub const KIND_DECODE_CONVERT: u32 = 2;
pub const KIND_CONVERT: u32 = 3;
/// The output sizes in frames a converting connection may ask for.
const CONVERT_OUTPUTS: [u32; 5] = [256, 480, 512, 960, 1024];

/// Command options: signal the connection's event when the result is ready; (converting) give
/// out the converted frames there are without waiting for a whole output; (reset) reset the
/// decoder only, not the converter.
pub const OPT_SIGNAL: u32 = 1;
pub const OPT_FLUSH: u32 = 2;
pub const OPT_RESET_DECODER: u32 = 4;
/// Connect options: (kind 3) the title's PCM has one channel after the other, deinterleaved
/// output (VI), create the result event.
pub const CONNECT_DEINTERLEAVED_INPUT: u32 = 2;
pub const CONNECT_DEINTERLEAVED: u32 = 4;
pub const CONNECT_EVENT: u32 = 8;
/// Result state bits: output ready, more input wanted, (converting) another whole output
/// already waiting.
pub const STATE_READY: u32 = 1;
pub const STATE_WANT_INPUT: u32 = 2;
pub const STATE_MORE_OUTPUT: u32 = 4;

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ConnectInput {
    pub process: u32,
    pub streams: u32,
    pub commands_per_stream: u32,
    pub data_bytes: u32,
    pub frames_per_output: u32,
    pub options: u32,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ConnectOutput {
    pub data: *mut c_void,
    pub ready: usize,
}

/// What every command starts with and its result echoes: 24 bytes.
#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
pub struct CommandId {
    pub kind: u32,
    pub stream: u32,
    pub sequence: u32,
    pub options: u32,
    pub context: u64,
}

/// Activate: the id, then `channels` (1 or 2) at +24.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct Activate {
    pub id: CommandId,
    pub channels: u32,
}

/// Activate as a converting connection reads it: 56 bytes, the converter's starting pitch at
/// +40 (larp's layout). Kind 1 reads only `Activate`.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ActivateConvert {
    pub id: CommandId,
    pub channels: u32,
    pub init_bytes: u32,
    pub init: *const c_void,
    pub start_pitch: f32,
    pub work_bytes: u32,
    pub work: *mut c_void,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct Process {
    pub id: CommandId,
    pub ramp: f32,
    pub pitch: f32,
    pub first_frame: u32,
    pub frames: u32,
    pub input_bytes: u32,
    pub input: *mut c_void,
    pub output_bytes: u32,
    pub output: *mut c_void,
}

/// 80 bytes.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct XApuResult {
    pub id: CommandId,
    pub state: u32,
    pub state_data: u64,
    pub time: u64,
    pub error: HRESULT,
    pub frames: u32,
    pub output_bytes: u32,
    pub output: *mut c_void,
    pub pitch: f32,
    pub input_bytes: u32,
    pub input: *mut c_void,
}

/// `NATIV64_XAPU_WORKER` (read once; on unless `0`, since 2026-12-17): `XApuEnqueueCommand` only
/// queues the command, as on the console, and a worker thread of ours (one per connection, never
/// calling title code) carries the commands out in order and posts their results. `0`: every
/// command is carried out inside the enqueue call, under the connection's lock, as before.
pub fn worker_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("NATIV64_XAPU_WORKER").is_none_or(|v| v != "0"))
}

#[derive(Default)]
struct Stream {
    channels: u32,
    active: bool,
    queued: u32,
    /// Made at activation; `None` without libopus, and for kind 3.
    decoder: Option<crate::opus::Decoder>,
    /// Made at activation for kinds 2 and 3.
    converter: Option<Converter>,
}

/// The pitches the converter takes (1/8 to 8).
const PITCHES: std::ops::RangeInclusive<f32> = 0.125..=8.0;

/// A stream's sample-rate converter (kinds 2 and 3), after larp's: `pitch` input frames per
/// output frame, read between neighbouring input frames (linear), the pitch moving toward each
/// command's target by its ramp per output frame. Shortcut: linear, not the console's filter.
#[derive(Default)]
struct Converter {
    channels: usize,
    start_pitch: f32,
    pitch: f32,
    /// Input frames not used up yet (interleaved), and where in them the next output frame is
    /// read.
    input: Vec<f32>,
    pos: f64,
    /// Converted frames not given out yet (interleaved).
    output: VecDeque<f32>,
}

impl Converter {
    fn new(channels: usize, start_pitch: f32) -> Converter {
        let start_pitch = if start_pitch.is_finite() {
            start_pitch.clamp(*PITCHES.start(), *PITCHES.end())
        } else {
            1.0
        };
        Converter {
            channels,
            start_pitch,
            pitch: start_pitch,
            ..Default::default()
        }
    }

    fn reset(&mut self) {
        *self = Converter::new(self.channels, self.start_pitch);
    }

    /// Converts as far as the input reaches (an output frame needs the input frame after its
    /// position); gives the input frames used up.
    fn run(&mut self, target: f32, ramp: f32) -> usize {
        let channels = self.channels;
        let frames = self.input.len() / channels;
        let target = if target.is_finite() {
            target.clamp(*PITCHES.start(), *PITCHES.end())
        } else {
            self.pitch
        };
        let ramp = ramp.abs();
        while (self.pos as usize) + 1 < frames {
            let i = self.pos as usize;
            let t = (self.pos - i as f64) as f32;
            for c in 0..channels {
                let (a, b) = (
                    self.input[i * channels + c],
                    self.input[(i + 1) * channels + c],
                );
                self.output.push_back(a + (b - a) * t);
            }
            self.pos += f64::from(self.pitch);
            // No ramp: straight to the target.
            self.pitch = if ramp == 0.0 {
                target
            } else if self.pitch < target {
                (self.pitch + ramp).min(target)
            } else {
                (self.pitch - ramp).max(target)
            };
        }
        let used = (self.pos as usize).min(frames);
        self.input.drain(..used * channels);
        self.pos -= used as f64;
        used
    }
}

/// A command as it was enqueued: the id and the fields its kind reads, copied at once.
#[derive(Clone, Copy)]
struct Job {
    id: CommandId,
    channels: u32,
    /// The converter's starting pitch (activate on a converting connection).
    start_pitch: f32,
    process: Option<Process>,
    queued_at: Instant,
}

// SAFETY: the pointers in a process command name the connection's memory, which outlives the
// worker (Disconnect joins it before freeing anything).
unsafe impl Send for Job {}

struct State {
    /// The streams' queue counts; without the worker also their decoders.
    streams: Vec<Stream>,
    results: VecDeque<XApuResult>,
    enqueued: u32,
    dequeued: u32,
    /// Commands waiting for the worker (`NATIV64_XAPU_WORKER`).
    jobs: VecDeque<Job>,
    stop: bool,
}

pub struct Connection {
    data: *mut u8,
    layout: Option<Layout>,
    event: Handle,
    options: u32,
    per_stream: u32,
    frames_per_output: u32,
    /// The processing kind asked for at connect.
    kind: u32,
    state: Mutex<State>,
    /// Commands go to a worker (`NATIV64_XAPU_WORKER`), chosen at connect.
    has_worker: bool,
    /// Wakes the worker when a job is queued or the connection closes.
    work: Condvar,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
}

fn state(c: &Connection) -> MutexGuard<'_, State> {
    c.state.lock().unwrap_or_else(|e| e.into_inner())
}

/// Decode timing, for one line every 5 s while packets are decoded: where they are decoded,
/// how long it took, and (with the worker) how long commands waited and how deep the queue got.
struct Timing {
    since: Mutex<Option<Instant>>,
    packets: AtomicU64,
    busy_us: AtomicU64,
    longest_us: AtomicU64,
    longest_wait_us: AtomicU64,
    deepest: AtomicU64,
}

static TIMING: Timing = Timing {
    since: Mutex::new(None),
    packets: AtomicU64::new(0),
    busy_us: AtomicU64::new(0),
    longest_us: AtomicU64::new(0),
    longest_wait_us: AtomicU64::new(0),
    deepest: AtomicU64::new(0),
};

impl Timing {
    fn decoded(&self, took: Duration, waited: Option<Duration>) {
        let us = took.as_micros() as u64;
        self.packets.fetch_add(1, Ordering::Relaxed);
        self.busy_us.fetch_add(us, Ordering::Relaxed);
        self.longest_us.fetch_max(us, Ordering::Relaxed);
        if let Some(w) = waited {
            self.longest_wait_us
                .fetch_max(w.as_micros() as u64, Ordering::Relaxed);
        }
        self.report(waited.is_some());
    }

    fn report(&self, worker: bool) {
        let mut since = self.since.lock().unwrap_or_else(|e| e.into_inner());
        let start = *since.get_or_insert_with(Instant::now);
        let span = start.elapsed();
        if span < Duration::from_secs(5) {
            return;
        }
        *since = Some(Instant::now());
        drop(since);
        let packets = self.packets.swap(0, Ordering::Relaxed);
        let busy = self.busy_us.swap(0, Ordering::Relaxed);
        let longest = self.longest_us.swap(0, Ordering::Relaxed);
        let wait = self.longest_wait_us.swap(0, Ordering::Relaxed);
        let deepest = self.deepest.swap(0, Ordering::Relaxed);
        if worker {
            eprintln!(
                "nativ64: audio: opus: {:.1} s on our worker (NATIV64_XAPU_WORKER): {packets} \
                 process commands took {:.1} ms, longest {longest} us; longest wait from enqueue \
                 to result {wait} us, deepest queue {deepest}",
                span.as_secs_f64(),
                busy as f64 / 1000.0
            );
        } else {
            eprintln!(
                "nativ64: audio: opus: {:.1} s on the title's thread, inside XApuEnqueueCommand: \
                 {packets} process commands took {:.1} ms, longest {longest} us",
                span.as_secs_f64(),
                busy as f64 / 1000.0
            );
        }
    }
}

/// Silence for `frames` of `channels` float32 samples; the frame count the result reports.
/// Used when libopus is missing.
unsafe fn silence(c: &Connection, s: &Stream, p: &Process, r: &mut XApuResult) {
    let channels = s.channels.max(1);
    let asked = if p.frames != 0 {
        p.frames
    } else {
        c.frames_per_output
    };
    let asked = if asked != 0 { asked } else { 960 };
    let frames = asked.min(p.output_bytes / (channels * 4));
    let bytes = frames * channels * 4;
    if !p.output.is_null() && bytes != 0 {
        std::ptr::write_bytes(p.output.cast::<u8>(), 0, bytes as usize);
    }
    r.state = STATE_READY | STATE_WANT_INPUT;
    r.frames = frames;
    r.output_bytes = bytes;
}

/// Decodes the command's packet into its output and fills the result's counts. `pcm` is
/// scratch room for `MAX_FRAMES` frames of two channels.
unsafe fn process(
    c: &Connection,
    n: usize,
    s: &mut Stream,
    p: &Process,
    r: &mut XApuResult,
    pcm: &mut [f32],
) {
    use std::sync::atomic::Ordering::Relaxed;
    r.output = p.output;
    r.pitch = p.pitch;
    r.input_bytes = p.input_bytes;
    r.input = p.input;
    let Some(dec) = s.decoder.as_mut() else {
        silence(c, s, p, r);
        return;
    };
    if p.input.is_null() || p.input_bytes == 0 || p.output.is_null() {
        r.error = E_INVALIDARG;
        return;
    }
    let channels = dec.channels();
    let packet = std::slice::from_raw_parts(p.input.cast::<u8>(), p.input_bytes as usize);
    let pcm = &mut pcm[..crate::opus::MAX_FRAMES * channels];
    let decoded = match dec.decode(packet, pcm) {
        Ok(d) => d,
        Err(e) => {
            r.error = XAPU_BAD_PACKET;
            r.state = STATE_WANT_INPUT;
            crate::audio_out::OPUS_ERRORS.fetch_add(1, Relaxed);
            note_bad_packet(n, e, p.input_bytes);
            return;
        }
    };
    crate::audio_out::OPUS_PACKETS.fetch_add(1, Relaxed);
    let first = (p.first_frame as usize).min(decoded);
    let frames = (decoded - first)
        .min(p.frames as usize)
        .min(p.output_bytes as usize / (4 * channels));
    note_first_process(n, channels, p, decoded, frames);
    let kept = &pcm[first * channels..(first + frames) * channels];
    // The output may be unaligned: written as bytes.
    let out = std::slice::from_raw_parts_mut(p.output.cast::<u8>(), frames * channels * 4);
    if c.options & CONNECT_DEINTERLEAVED != 0 && channels == 2 {
        let (left, right) = out.split_at_mut(frames * 4);
        for (i, f) in kept.chunks_exact(2).enumerate() {
            left[i * 4..i * 4 + 4].copy_from_slice(&f[0].to_le_bytes());
            right[i * 4..i * 4 + 4].copy_from_slice(&f[1].to_le_bytes());
        }
    } else {
        for (d, v) in out.chunks_exact_mut(4).zip(kept) {
            d.copy_from_slice(&v.to_le_bytes());
        }
    }
    if crate::audio_out::peak(kept) > 0.0 {
        crate::audio_out::first_sound(crate::audio_out::Producer::Opus, || {
            format!("Opus (xapu stream {n}, {channels} channel(s), {frames} frames)")
        });
    }
    r.state = STATE_READY | STATE_WANT_INPUT;
    r.frames = frames as u32;
    r.output_bytes = (frames * channels * 4) as u32;
}

/// One command of a converting connection: its frames (the packet decoded, from `first_frame`
/// on and at most `frames`, or the title's float PCM) go into the stream's converter, and a
/// whole output of converted frames comes out once there is one (all there is, with
/// `OPT_FLUSH`). The result's `state_data` holds, as 16-bit counts, the converted frames kept,
/// the input frames this command used up, and (bits 48-63) the input frames kept unconverted.
unsafe fn convert(
    c: &Connection,
    n: usize,
    s: &mut Stream,
    p: &Process,
    r: &mut XApuResult,
    pcm: &mut [f32],
) {
    r.output = p.output;
    r.input_bytes = p.input_bytes;
    r.input = p.input;
    let Some(conv) = s.converter.as_mut() else {
        r.error = XAPU_INVALID_STREAM;
        return;
    };
    r.pitch = conv.pitch;
    if p.output.is_null() || (p.input.is_null() && p.input_bytes != 0) {
        r.error = E_INVALIDARG;
        return;
    }
    let channels = conv.channels;
    let bytes = if p.input_bytes == 0 {
        &[][..]
    } else {
        std::slice::from_raw_parts(p.input.cast::<u8>(), p.input_bytes as usize)
    };
    let before = conv.input.len() / channels;
    if c.kind == KIND_CONVERT {
        let samples: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let count = samples.len() / channels;
        if c.options & CONNECT_DEINTERLEAVED_INPUT != 0 && channels == 2 {
            conv.input
                .extend((0..count).flat_map(|i| [samples[i], samples[count + i]]));
        } else {
            conv.input.extend_from_slice(&samples[..count * channels]);
        }
    } else if !bytes.is_empty() {
        let Some(dec) = s.decoder.as_mut() else {
            silence(c, s, p, r);
            return;
        };
        let pcm = &mut pcm[..crate::opus::MAX_FRAMES * channels];
        let decoded = match dec.decode(bytes, pcm) {
            Ok(d) => d,
            Err(e) => {
                r.error = XAPU_BAD_PACKET;
                r.state = STATE_WANT_INPUT;
                crate::audio_out::OPUS_ERRORS.fetch_add(1, Ordering::Relaxed);
                note_bad_packet(n, e, p.input_bytes);
                return;
            }
        };
        crate::audio_out::OPUS_PACKETS.fetch_add(1, Ordering::Relaxed);
        let first = (p.first_frame as usize).min(decoded);
        let count = (decoded - first).min(p.frames as usize);
        conv.input
            .extend_from_slice(&pcm[first * channels..(first + count) * channels]);
    }
    let added = conv.input.len() / channels - before;
    let used = conv.run(p.pitch, p.ramp);
    let used_here = used.min(before + added);

    let chunk = c.frames_per_output as usize;
    let deinterleaved = c.options & CONNECT_DEINTERLEAVED != 0 && channels == 2;
    let ready = conv.output.len() / channels;
    let mut give = if ready >= chunk {
        chunk
    } else if p.id.options & OPT_FLUSH != 0 {
        ready
    } else {
        0
    };
    // Room: a deinterleaved output has its second channel at `chunk`.
    let room = p.output_bytes as usize / 4;
    give = give.min(if deinterleaved {
        room.saturating_sub(chunk).min(chunk)
    } else {
        room / channels
    });
    let out: Vec<f32> = conv.output.drain(..give * channels).collect();
    // Written as bytes: the output need not be aligned. Inside `output_bytes` (`room`).
    let write = |at: usize, v: f32| {
        p.output
            .cast::<u8>()
            .add(at * 4)
            .cast::<[u8; 4]>()
            .write_unaligned(v.to_le_bytes())
    };
    for i in 0..give {
        if deinterleaved {
            write(i, out[2 * i]);
            write(chunk + i, out[2 * i + 1]);
        } else {
            for ch in 0..channels {
                write(i * channels + ch, out[i * channels + ch]);
            }
        }
    }
    note_first_convert(n, c.kind, channels, conv.pitch, added, give);
    if crate::audio_out::peak(&out) > 0.0 {
        crate::audio_out::first_sound(crate::audio_out::Producer::Opus, || {
            format!(
                "xapu stream {n} converted (kind {}, {channels} channel(s))",
                c.kind
            )
        });
    }
    let left = conv.output.len() / channels;
    let kept = (conv.input.len() / channels) as u64;
    r.frames = give as u32;
    r.output_bytes = match (give, deinterleaved) {
        (0, _) => 0,
        (_, true) => ((chunk + give) * 4) as u32,
        _ => (give * channels * 4) as u32,
    };
    r.pitch = conv.pitch;
    r.state = if give > 0 { STATE_READY } else { 0 }
        | if left >= chunk {
            STATE_MORE_OUTPUT
        } else {
            STATE_WANT_INPUT
        };
    r.state_data =
        (left as u64).min(0xffff) | (used_here as u64).min(0xffff) << 16 | kept.min(0xffff) << 48;
}

/// The first command of a converting connection, once.
fn note_first_convert(
    n: usize,
    kind: u32,
    channels: usize,
    pitch: f32,
    added: usize,
    given: usize,
) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        eprintln!(
            "nativ64: audio: opus: first converting process: stream {n}, kind {kind}, \
             {channels} channel(s), {added} frames in, {given} out, pitch {pitch}"
        );
    });
}

/// The connection's arguments, once per connect: which processing kind the title asks for.
fn note_connect(i: &ConnectInput, refused: Option<HRESULT>) {
    let what = match i.process {
        KIND_DECODE => "decode",
        KIND_DECODE_CONVERT => "decode and convert",
        KIND_CONVERT => "convert PCM",
        _ => "unknown, decoded as kind 1",
    };
    eprintln!(
        "nativ64: audio: opus: XApuConnect: process kind {} ({what}), {} streams, {} commands \
         each, {} bytes, frames_per_output {}, options {:#x}{}",
        { i.process },
        { i.streams },
        { i.commands_per_stream },
        { i.data_bytes },
        { i.frames_per_output },
        { i.options },
        match refused {
            Some(e) => format!(": refused ({e:#x})"),
            None => String::new(),
        }
    );
}

/// The first process command's fields, once: what the title asks for, to check the choices in
/// `docs/audio.md` (a `frames` of 0 keeps nothing).
fn note_first_process(n: usize, channels: usize, p: &Process, decoded: usize, kept: usize) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        eprintln!(
            "nativ64: audio: opus: first process: stream {n}, {channels} channel(s), first_frame \
             {}, frames {}, input {} bytes, output {} bytes, decoded {decoded}, kept {kept}",
            { p.first_frame },
            { p.frames },
            { p.input_bytes },
            { p.output_bytes }
        );
    });
}

/// The first 16 commands whose result carries an error, with what they were (larp logs them
/// too: a stream that stays silent otherwise leaves nothing in the log). Bad packets are also
/// counted in the meter line.
unsafe fn note_refused(j: &Job, r: &XApuResult, kind: u32) {
    static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if r.error == S_OK || COUNT.fetch_add(1, Ordering::Relaxed) >= 16 {
        return;
    }
    let head: Vec<u8> = match j.process {
        Some(p) if !p.input.is_null() && p.input_bytes != 0 => {
            let len = (p.input_bytes as usize).min(8);
            std::slice::from_raw_parts(p.input.cast::<u8>(), len).to_vec()
        }
        _ => Vec::new(),
    };
    eprintln!(
        "nativ64: audio: opus: command refused (the first 16 are logged): kind {}, stream {}, \
         connection kind {kind}, error {:#x}, input {} bytes {head:02x?}",
        { j.id.kind },
        { j.id.stream },
        { r.error },
        { r.input_bytes }
    );
}

fn note_bad_packet(n: usize, e: i32, bytes: u32) {
    static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3 {
        eprintln!(
            "nativ64: audio: opus: stream {n}: packet of {bytes} bytes refused (libopus {e})"
        );
    }
}

/// The result a command starts from.
fn blank_result(id: CommandId) -> XApuResult {
    XApuResult {
        id,
        state: 0,
        state_data: 0,
        time: 0,
        error: S_OK,
        frames: 0,
        output_bytes: 0,
        output: std::ptr::null_mut(),
        pitch: 1.0,
        input_bytes: 0,
        input: std::ptr::null_mut(),
    }
}

/// Whether a connection of `kind` converts.
fn converts(kind: u32) -> bool {
    kind == KIND_DECODE_CONVERT || kind == KIND_CONVERT
}

/// Copies what the command's kind reads, at the time it is enqueued; `kind` is the
/// connection's (only a converting one reads the longer activate).
unsafe fn job(command: *const CommandId, kind: u32) -> Job {
    let id = command.read_unaligned();
    let (channels, start_pitch) = match id.kind {
        ACTIVATE if converts(kind) => {
            let a = command.cast::<ActivateConvert>().read_unaligned();
            (a.channels, a.start_pitch)
        }
        ACTIVATE => (command.cast::<Activate>().read_unaligned().channels, 1.0),
        _ => (0, 1.0),
    };
    Job {
        id,
        channels,
        start_pitch,
        process: (id.kind == PROCESS).then(|| command.cast::<Process>().read_unaligned()),
        queued_at: Instant::now(),
    }
}

/// Carries out one command on `streams` and returns its result.
unsafe fn execute(c: &Connection, streams: &mut [Stream], j: &Job, pcm: &mut [f32]) -> XApuResult {
    let mut r = blank_result(j.id);
    let n = j.id.stream as usize;
    match j.id.kind {
        ACTIVATE => {
            if (1..=2).contains(&j.channels) {
                let s = &mut streams[n];
                s.channels = j.channels;
                s.active = true;
                s.decoder = if c.kind == KIND_CONVERT {
                    None
                } else {
                    new_decoder(j.channels)
                };
                s.converter =
                    converts(c.kind).then(|| Converter::new(j.channels as usize, j.start_pitch));
            } else {
                r.error = E_INVALIDARG;
            }
        }
        DEACTIVATE => {
            streams[n].active = false;
            streams[n].decoder = None;
            streams[n].converter = None;
        }
        RESET => {
            if streams[n].decoder.is_some() {
                streams[n].decoder = new_decoder(streams[n].channels);
            }
            // Option 4 resets the decoder only.
            if j.id.options & OPT_RESET_DECODER == 0 {
                if let Some(conv) = streams[n].converter.as_mut() {
                    conv.reset();
                }
            }
        }
        PROCESS => match (streams[n].active, j.process.as_ref()) {
            (true, Some(p)) if streams[n].converter.is_some() => {
                convert(c, n, &mut streams[n], p, &mut r, pcm);
            }
            (true, Some(p)) => process(c, n, &mut streams[n], p, &mut r, pcm),
            _ => r.error = XAPU_INVALID_STREAM,
        },
        _ => {}
    }
    note_refused(j, &r, c.kind);
    r
}

/// The worker of one connection: takes the commands in order, carries them out outside the
/// connection's lock, posts the results in the same order. It owns the streams' decoders and
/// one scratch buffer, so a packet allocates nothing.
fn work(c: &Connection) {
    let streams_n = state(c).streams.len();
    let mut streams: Vec<Stream> = (0..streams_n)
        .map(|_| Stream {
            channels: 2,
            ..Default::default()
        })
        .collect();
    let mut pcm = vec![0f32; crate::opus::MAX_FRAMES * 2];
    loop {
        let j = {
            let mut st = state(c);
            loop {
                if st.stop {
                    return;
                }
                if let Some(j) = st.jobs.pop_front() {
                    break j;
                }
                st = c.work.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        };
        let t = Instant::now();
        // SAFETY: the command's pointers name memory that lives until Disconnect, which joins
        // this thread first.
        let r = unsafe { execute(c, &mut streams, &j, &mut pcm) };
        if j.id.kind == PROCESS {
            TIMING.decoded(t.elapsed(), Some(j.queued_at.elapsed()));
        }
        state(c).results.push_back(r);
        if j.id.options & OPT_SIGNAL != 0 && c.event != 0 {
            handles::set_event(c.event);
        }
    }
}

/// The connection's address, handed to its worker.
struct ConnPtr(*const Connection);
// SAFETY: the worker only reads the connection's immutable fields and its locked state, and the
// connection is freed only after the worker is joined.
unsafe impl Send for ConnPtr {}

/// A decoder for `channels`, or `None` (logged once) without libopus.
fn new_decoder(channels: u32) -> Option<crate::opus::Decoder> {
    match crate::opus::Decoder::new(channels as usize) {
        Ok(d) => Some(d),
        Err(e) => {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                eprintln!("nativ64: audio: opus: no decoder ({e}); process commands write silence")
            });
            None
        }
    }
}

/// `XApuConnect`, with the worker chosen by the caller (tests pick either).
unsafe fn connect(
    input: *const ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut *mut Connection,
    worker: bool,
) -> HRESULT {
    if input.is_null() || output.is_null() || handle.is_null() {
        return E_INVALIDARG;
    }
    let i = input.read_unaligned();
    if !(1..=500).contains(&{ i.streams }) {
        note_connect(&i, Some(E_INVALIDARG));
        return E_INVALIDARG;
    }
    // A converting connection gives out outputs of one of these sizes; kind 1 has none, and
    // whatever it says is taken as before.
    if converts(i.process) && !CONVERT_OUTPUTS.contains(&{ i.frames_per_output }) {
        note_connect(&i, Some(E_INVALIDARG));
        return E_INVALIDARG;
    }
    note_connect(&i, None);
    let (data, layout) = if i.data_bytes != 0 {
        let Ok(layout) = Layout::from_size_align(i.data_bytes as usize, 0x1_0000) else {
            return E_INVALIDARG;
        };
        let p = std::alloc::alloc_zeroed(layout);
        if p.is_null() {
            return E_OUTOFMEMORY;
        }
        (p, Some(layout))
    } else {
        (std::ptr::null_mut(), None)
    };
    let event = if i.options & CONNECT_EVENT != 0 {
        handles::create_event(None, false, false)
    } else {
        0
    };
    let streams = (0..i.streams)
        .map(|_| Stream {
            channels: 2,
            active: false,
            queued: 0,
            decoder: None,
            converter: None,
        })
        .collect();
    // With the worker, room for every command the queue limits allow, so that enqueueing
    // and posting results allocate nothing.
    let room = if worker {
        (i.streams * i.commands_per_stream.min(64)) as usize
    } else {
        0
    };
    let c = Box::new(Connection {
        data,
        layout,
        event,
        options: i.options,
        per_stream: i.commands_per_stream,
        frames_per_output: i.frames_per_output,
        kind: i.process,
        state: Mutex::new(State {
            streams,
            results: VecDeque::with_capacity(room),
            enqueued: 0,
            dequeued: 0,
            jobs: VecDeque::with_capacity(room),
            stop: false,
        }),
        has_worker: worker,
        work: Condvar::new(),
        worker: Mutex::new(None),
    });
    let raw = Box::into_raw(c);
    if worker {
        let ptr = ConnPtr(raw);
        let spawned = std::thread::Builder::new()
            .name("nativ64 xapu".into())
            .spawn(move || {
                let p = ptr;
                // SAFETY: Disconnect joins this thread before it frees the connection.
                work(unsafe { &*p.0 })
            });
        match spawned {
            Ok(t) => {
                *(*raw).worker.lock().unwrap_or_else(|e| e.into_inner()) = Some(t);
                eprintln!(
                    "nativ64: audio: opus: XApuEnqueueCommand only queues; our worker \
                     carries the commands out (NATIV64_XAPU_WORKER=1): {} streams, {} \
                     commands each",
                    { i.streams },
                    { i.commands_per_stream }
                );
            }
            Err(e) => {
                let c = Box::from_raw(raw);
                if c.event != 0 {
                    handles::close_handle(c.event);
                }
                if let Some(layout) = c.layout {
                    std::alloc::dealloc(c.data, layout);
                }
                eprintln!("nativ64: audio: opus: no worker thread ({e}); connect refused");
                return E_OUTOFMEMORY;
            }
        }
    }
    output.write_unaligned(ConnectOutput {
        data: data.cast(),
        ready: event,
    });
    handle.write(raw);
    S_OK
}

win32! {
    module "xapu";
    // (&input, &output, &handle)
    Native fn XApuConnect(input: *const ConnectInput, output: *mut ConnectOutput,
                          handle: *mut *mut Connection) -> HRESULT {
        connect(input, output, handle, worker_enabled())
    }
    Native fn XApuDisconnect(handle: *mut Connection) -> HRESULT {
        if handle.is_null() {
            return E_INVALIDARG;
        }
        let worker = (*handle).worker.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(t) = worker {
            state(&*handle).stop = true;
            (*handle).work.notify_all();
            let _ = t.join();
        }
        let c = Box::from_raw(handle);
        if c.event != 0 {
            handles::close_handle(c.event);
        }
        if let Some(layout) = c.layout {
            std::alloc::dealloc(c.data, layout);
        }
        S_OK
    }
    // (handle, &command, &total): `total` receives the number of commands queued so far.
    Native fn XApuEnqueueCommand(handle: *mut Connection, command: *const CommandId,
                                 total: *mut u32) -> HRESULT {
        if handle.is_null() || command.is_null() {
            return E_INVALIDARG;
        }
        let c = &*handle;
        let id = command.read_unaligned();
        let mut st = state(c);
        let n = id.stream as usize;
        if n >= st.streams.len() {
            return XAPU_INVALID_STREAM;
        }
        if !(ACTIVATE..=RESET).contains(&{ id.kind }) {
            return XAPU_INVALID_COMMAND;
        }
        if c.per_stream != 0 && st.streams[n].queued >= c.per_stream {
            return XAPU_QUEUE_FULL;
        }
        let j = job(command, c.kind);
        st.streams[n].queued += 1;
        st.enqueued = st.enqueued.wrapping_add(1);
        if !total.is_null() {
            total.write(st.enqueued);
        }
        if c.has_worker {
            // Queued only: the worker carries it out and posts the result.
            st.jobs.push_back(j);
            TIMING.deepest.fetch_max(st.jobs.len() as u64, Ordering::Relaxed);
            drop(st);
            c.work.notify_one();
            return S_OK;
        }
        let r = if id.kind == PROCESS {
            let mut pcm = vec![0f32; crate::opus::MAX_FRAMES * 2];
            let t = Instant::now();
            let r = execute(c, &mut st.streams, &j, &mut pcm);
            TIMING.decoded(t.elapsed(), None);
            r
        } else {
            execute(c, &mut st.streams, &j, &mut [])
        };
        st.results.push_back(r);
        if id.options & OPT_SIGNAL != 0 && c.event != 0 {
            handles::set_event(c.event);
        }
        S_OK
    }
    // (handle, &result): `XAPU_NO_RESULTS` when the queue is empty.
    Native fn XApuDequeueResult(handle: *mut Connection, out: *mut XApuResult) -> HRESULT {
        if handle.is_null() || out.is_null() {
            return E_INVALIDARG;
        }
        let mut st = state(&*handle);
        let Some(r) = st.results.pop_front() else {
            return XAPU_NO_RESULTS;
        };
        let n = r.id.stream as usize;
        st.streams[n].queued -= 1;
        st.dequeued = st.dequeued.wrapping_add(1);
        out.write_unaligned(r);
        S_OK
    }
    // (handle, &total) -> results waiting; `total` receives the results dequeued so far.
    Native fn XApuGetResultCount(handle: *mut Connection, total: *mut u32) -> u32 {
        if handle.is_null() {
            return 0;
        }
        let st = state(&*handle);
        if !total.is_null() {
            total.write(st.dequeued);
        }
        st.results.len() as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lookup;
    use std::ptr::{null, null_mut};

    /// A connection that carries its commands out inside the enqueue call
    /// (`NATIV64_XAPU_WORKER=0`), whatever the export's default.
    unsafe fn connect(
        streams: u32,
        per_stream: u32,
        options: u32,
    ) -> (*mut Connection, ConnectOutput) {
        let input = ConnectInput {
            process: 1,
            streams,
            commands_per_stream: per_stream,
            data_bytes: 0x10000,
            frames_per_output: 960,
            options,
        };
        let mut out = ConnectOutput {
            data: null_mut(),
            ready: 0,
        };
        let mut h = null_mut();
        assert_eq!(super::connect(&input, &mut out, &mut h, false), S_OK);
        (h, out)
    }

    fn id(kind: u32, stream: u32, options: u32) -> CommandId {
        CommandId {
            kind,
            stream,
            sequence: 0,
            options,
            context: 0,
        }
    }

    unsafe fn dequeue(h: *mut Connection) -> Result<XApuResult, HRESULT> {
        let mut r = std::mem::MaybeUninit::<XApuResult>::zeroed();
        match XApuDequeueResult(h, r.as_mut_ptr()) {
            S_OK => Ok(r.assume_init()),
            e => Err(e),
        }
    }

    #[test]
    fn exports_resolve_by_file_name() {
        for n in [
            "XApuConnect",
            "XApuDequeueResult",
            "XApuDisconnect",
            "XApuEnqueueCommand",
            "XApuGetResultCount",
        ] {
            assert!(lookup("xapu.dll", n).is_some(), "{n}");
        }
    }

    #[test]
    fn connect_checks_arguments_and_returns_memory() {
        unsafe {
            let input = ConnectInput {
                process: 1,
                streams: 0,
                commands_per_stream: 4,
                data_bytes: 0,
                frames_per_output: 0,
                options: 0,
            };
            let mut out = ConnectOutput {
                data: null_mut(),
                ready: 0,
            };
            let mut h = null_mut();
            assert_eq!(XApuConnect(null(), &mut out, &mut h), E_INVALIDARG);
            assert_eq!(XApuConnect(&input, null_mut(), &mut h), E_INVALIDARG);
            assert_eq!(XApuConnect(&input, &mut out, null_mut()), E_INVALIDARG);
            assert_eq!(XApuConnect(&input, &mut out, &mut h), E_INVALIDARG);
            let (h, out) = connect(2, 4, CONNECT_EVENT);
            assert!(!{ out.data }.is_null());
            assert_eq!({ out.data } as usize % 0x1_0000, 0);
            assert_ne!({ out.ready }, 0);
            assert_eq!(XApuDisconnect(h), S_OK);
            assert_eq!(XApuDisconnect(null_mut()), E_INVALIDARG);
        }
    }

    #[test]
    fn no_results_error_and_counts() {
        unsafe {
            let (h, _) = connect(1, 4, 0);
            assert_eq!(dequeue(h).err(), Some(XAPU_NO_RESULTS));
            assert_eq!(XApuGetResultCount(h, null_mut()), 0);
            assert_eq!(XApuGetResultCount(null_mut(), null_mut()), 0);
            assert_eq!(XApuDequeueResult(null_mut(), null_mut()), E_INVALIDARG);
            let mut total = 99;
            for expect in 1..=2 {
                assert_eq!(XApuEnqueueCommand(h, &id(NOTIFY, 0, 0), &mut total), S_OK);
                assert_eq!(total, expect);
            }
            let mut dequeued = 99;
            assert_eq!(XApuGetResultCount(h, &mut dequeued), 2);
            assert_eq!(dequeued, 0);
            let r = dequeue(h).unwrap();
            assert_eq!({ r.id.kind }, NOTIFY);
            assert_eq!({ r.error }, S_OK);
            assert_eq!(XApuGetResultCount(h, &mut dequeued), 1);
            assert_eq!(dequeued, 1);
            assert!(dequeue(h).is_ok());
            assert_eq!(dequeue(h).err(), Some(XAPU_NO_RESULTS));
            assert_eq!(XApuDisconnect(h), S_OK);
        }
    }

    #[test]
    fn commands_are_checked() {
        unsafe {
            let (h, _) = connect(2, 2, 0);
            assert_eq!(
                XApuEnqueueCommand(null_mut(), &id(NOTIFY, 0, 0), null_mut()),
                E_INVALIDARG
            );
            assert_eq!(XApuEnqueueCommand(h, null(), null_mut()), E_INVALIDARG);
            assert_eq!(
                XApuEnqueueCommand(h, &id(NOTIFY, 2, 0), null_mut()),
                XAPU_INVALID_STREAM
            );
            assert_eq!(
                XApuEnqueueCommand(h, &id(77, 0, 0), null_mut()),
                XAPU_INVALID_COMMAND
            );
            // the queue of a stream is full until a result is dequeued
            assert_eq!(XApuEnqueueCommand(h, &id(NOTIFY, 1, 0), null_mut()), S_OK);
            assert_eq!(XApuEnqueueCommand(h, &id(RESET, 1, 0), null_mut()), S_OK);
            assert_eq!(
                XApuEnqueueCommand(h, &id(NOTIFY, 1, 0), null_mut()),
                XAPU_QUEUE_FULL
            );
            assert_eq!(XApuEnqueueCommand(h, &id(NOTIFY, 0, 0), null_mut()), S_OK);
            assert!(dequeue(h).is_ok());
            assert_eq!(XApuEnqueueCommand(h, &id(NOTIFY, 1, 0), null_mut()), S_OK);
            // a bad channel count is reported in the result
            let bad = Activate {
                id: id(ACTIVATE, 0, 0),
                channels: 3,
            };
            assert_eq!(XApuEnqueueCommand(h, &bad.id, null_mut()), S_OK);
            while let Ok(r) = dequeue(h) {
                if { r.id.kind } == ACTIVATE {
                    assert_eq!({ r.error }, E_INVALIDARG);
                }
            }
            assert_eq!(XApuDisconnect(h), S_OK);
        }
    }

    /// The host's libopus encoder, for test packets.
    struct Encoder {
        st: *mut c_void,
        encode: unsafe extern "C" fn(*mut c_void, *const f32, i32, *mut u8, i32) -> i32,
        destroy: unsafe extern "C" fn(*mut c_void),
    }

    impl Encoder {
        fn new(channels: i32) -> Encoder {
            use crate::hostlib::Lib;
            let l = Lib::open(&["libopus.so.0"]).expect("libopus");
            let f = || -> Result<Encoder, String> {
                let create: unsafe extern "C" fn(i32, i32, i32, *mut i32) -> *mut c_void =
                    crate::hostlib::host_fn!(l, "opus_encoder_create");
                let mut err = 0;
                // SAFETY: 48 kHz, OPUS_APPLICATION_AUDIO.
                let st = unsafe { create(48_000, channels, 2049, &mut err) };
                assert!(!st.is_null() && err == 0);
                Ok(Encoder {
                    st,
                    encode: crate::hostlib::host_fn!(l, "opus_encode_float"),
                    destroy: crate::hostlib::host_fn!(l, "opus_encoder_destroy"),
                })
            };
            f().unwrap()
        }

        fn packet(&mut self, pcm: &[f32], frames: i32) -> Vec<u8> {
            let mut out = vec![0u8; 4000];
            // SAFETY: `pcm` holds `frames` frames; `out` has room for 4000 bytes.
            let n = unsafe { (self.encode)(self.st, pcm.as_ptr(), frames, out.as_mut_ptr(), 4000) };
            assert!(n > 0, "encode {n}");
            out.truncate(n as usize);
            out
        }
    }

    impl Drop for Encoder {
        fn drop(&mut self) {
            // SAFETY: made by opus_encoder_create.
            unsafe { (self.destroy)(self.st) }
        }
    }

    /// Packets of 20 ms: `hz[c]` on channel `c`, `count` of them.
    fn tone_packets(hz: &[f32], count: usize) -> Vec<Vec<u8>> {
        let ch = hz.len();
        let mut enc = Encoder::new(ch as i32);
        (0..count)
            .map(|k| {
                let pcm: Vec<f32> = (0..960 * ch)
                    .map(|i| {
                        let t = (k * 960 + i / ch) as f32 / 48_000.0;
                        0.5 * (std::f32::consts::TAU * hz[i % ch] * t).sin()
                    })
                    .collect();
                enc.packet(&pcm, 960)
            })
            .collect()
    }

    /// Frequency of `x` from its upward zero crossings.
    fn frequency(x: &[f32]) -> f32 {
        let ups: Vec<usize> = (1..x.len())
            .filter(|&i| x[i - 1] < 0.0 && x[i] >= 0.0)
            .collect();
        let span = (ups[ups.len() - 1] - ups[0]) as f32;
        (ups.len() - 1) as f32 * 48_000.0 / span
    }

    /// A process command for `packet` (copied into the connection memory at `at`).
    unsafe fn process_cmd(
        base: *mut u8,
        at: usize,
        packet: &[u8],
        stream: u32,
        first_frame: u32,
        frames: u32,
        output: *mut u8,
        output_bytes: u32,
    ) -> Process {
        std::ptr::copy_nonoverlapping(packet.as_ptr(), base.add(at), packet.len());
        Process {
            id: id(PROCESS, stream, 0),
            ramp: 0.0,
            pitch: 1.0,
            first_frame,
            frames,
            input_bytes: packet.len() as u32,
            input: base.add(at).cast(),
            output_bytes,
            output: output.cast(),
        }
    }

    unsafe fn activate(h: *mut Connection, stream: u32, channels: u32) {
        let act = Activate {
            id: id(ACTIVATE, stream, 0),
            channels,
        };
        assert_eq!(XApuEnqueueCommand(h, &act.id, null_mut()), S_OK);
        assert_eq!({ dequeue(h).unwrap().error }, S_OK);
    }

    #[test]
    fn process_decodes_opus_like_the_reference_decoder() {
        unsafe {
            let packets = tone_packets(&[440.0, 660.0], 50);
            let (h, out) = connect(1, 8, CONNECT_EVENT);
            let base = out.data.cast::<u8>();
            // not active yet
            let mut buf = vec![0u8; 960 * 8];
            let p = process_cmd(base, 0, &packets[0], 0, 0, 960, buf.as_mut_ptr(), 960 * 8);
            assert_eq!(XApuEnqueueCommand(h, &p.id, null_mut()), S_OK);
            assert_eq!({ dequeue(h).unwrap().error }, XAPU_INVALID_STREAM);
            activate(h, 0, 2);
            let mut reference = crate::opus::Decoder::new(2).unwrap();
            let mut ours = Vec::new();
            let mut theirs = Vec::new();
            for (k, pk) in packets.iter().enumerate() {
                let mut p = process_cmd(base, 0, pk, 0, 0, 960, buf.as_mut_ptr(), 960 * 8);
                p.id.options = OPT_SIGNAL;
                assert_eq!(XApuEnqueueCommand(h, &p.id, null_mut()), S_OK);
                assert_eq!(handles::wait(&[out.ready], false, 0), 0, "event signalled");
                let r = dequeue(h).unwrap();
                assert_eq!({ r.error }, S_OK, "packet {k}");
                assert_eq!({ r.state }, STATE_READY | STATE_WANT_INPUT);
                assert_eq!(({ r.frames }, { r.output_bytes }), (960, 960 * 8));
                assert_eq!({ r.output }, buf.as_mut_ptr().cast());
                assert_eq!({ r.input }, base.cast());
                assert_eq!({ r.input_bytes }, pk.len() as u32);
                ours.extend(
                    buf.chunks_exact(4)
                        .map(|b| f32::from_le_bytes(b.try_into().unwrap())),
                );
                let mut pcm = vec![0f32; crate::opus::MAX_FRAMES * 2];
                let n = reference.decode(pk, &mut pcm).unwrap();
                assert_eq!(n, 960);
                theirs.extend_from_slice(&pcm[..1920]);
            }
            assert_eq!(
                ours, theirs,
                "the same samples as libopus decoding the packets"
            );
            // And it is the tone: 440 Hz left, 660 Hz right, at about the level encoded.
            let left: Vec<f32> = ours.iter().step_by(2).copied().collect();
            let right: Vec<f32> = ours.iter().skip(1).step_by(2).copied().collect();
            assert!((frequency(&left[4800..]) - 440.0).abs() < 2.0);
            assert!((frequency(&right[4800..]) - 660.0).abs() < 2.0);
            let p = crate::audio_out::peak(&left[4800..]);
            assert!((0.4..0.6).contains(&p), "peak {p}");
            assert_eq!(XApuDisconnect(h), S_OK);
        }
    }

    #[test]
    fn process_keeps_frames_from_first_frame_within_the_output() {
        unsafe {
            let packets = tone_packets(&[440.0, 660.0], 3);
            let mut whole = Vec::new();
            let mut d = crate::opus::Decoder::new(2).unwrap();
            for pk in &packets {
                let mut pcm = vec![0f32; crate::opus::MAX_FRAMES * 2];
                let n = d.decode(pk, &mut pcm).unwrap();
                whole.push(pcm[..n * 2].to_vec());
            }
            for options in [0, CONNECT_DEINTERLEAVED] {
                let (h, out) = connect(1, 8, options);
                let base = out.data.cast::<u8>();
                activate(h, 0, 2);
                let mut buf = vec![0xAAu8; 0x4000];
                // packet 0: frames 100.. of it, at most 300, to an unaligned address
                let o = buf.as_mut_ptr().add(1);
                let p = process_cmd(base, 0, &packets[0], 0, 100, 300, o, 0x2000);
                assert_eq!(XApuEnqueueCommand(h, &p.id, null_mut()), S_OK);
                let r = dequeue(h).unwrap();
                assert_eq!(({ r.frames }, { r.output_bytes }), (300, 2400));
                let got: Vec<f32> = buf[1..2401]
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                let want = &whole[0][200..800];
                if options == 0 {
                    assert_eq!(got, want);
                } else {
                    let l: Vec<f32> = want.iter().step_by(2).copied().collect();
                    let r: Vec<f32> = want.iter().skip(1).step_by(2).copied().collect();
                    assert_eq!(&got[..300], &l[..]);
                    assert_eq!(&got[300..], &r[..]);
                }
                assert_eq!(buf[2401], 0xAA, "nothing past the frames kept");
                // packet 1: an output of 100 frames limits it; a first_frame past the end
                // keeps nothing
                let p = process_cmd(base, 0, &packets[1], 0, 0, 960, buf.as_mut_ptr(), 800);
                assert_eq!(XApuEnqueueCommand(h, &p.id, null_mut()), S_OK);
                assert_eq!({ dequeue(h).unwrap().frames }, 100);
                let p = process_cmd(base, 0, &packets[2], 0, 5000, 960, buf.as_mut_ptr(), 800);
                assert_eq!(XApuEnqueueCommand(h, &p.id, null_mut()), S_OK);
                let r = dequeue(h).unwrap();
                assert_eq!(
                    ({ r.error }, { r.frames }, { r.output_bytes }),
                    (S_OK, 0, 0)
                );
                assert_eq!(XApuDisconnect(h), S_OK);
            }
        }
    }

    #[test]
    fn reset_restarts_the_decoder_and_bad_packets_are_reported() {
        unsafe {
            let packets = tone_packets(&[300.0], 4);
            let (h, out) = connect(2, 8, 0);
            let base = out.data.cast::<u8>();
            activate(h, 1, 1);
            let mut buf = vec![0u8; 960 * 4];
            for pk in &packets[..2] {
                let p = process_cmd(base, 0, pk, 1, 0, 960, buf.as_mut_ptr(), 960 * 4);
                assert_eq!(XApuEnqueueCommand(h, &p.id, null_mut()), S_OK);
                assert_eq!({ dequeue(h).unwrap().frames }, 960);
            }
            assert_eq!(XApuEnqueueCommand(h, &id(RESET, 1, 0), null_mut()), S_OK);
            dequeue(h).unwrap();
            let p = process_cmd(base, 0, &packets[2], 1, 0, 960, buf.as_mut_ptr(), 960 * 4);
            assert_eq!(XApuEnqueueCommand(h, &p.id, null_mut()), S_OK);
            dequeue(h).unwrap();
            // a fresh decoder given packet 2 first decodes the same
            let mut fresh = crate::opus::Decoder::new(1).unwrap();
            let mut pcm = vec![0f32; crate::opus::MAX_FRAMES];
            assert_eq!(fresh.decode(&packets[2], &mut pcm).unwrap(), 960);
            let got: Vec<f32> = buf
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            assert_eq!(got, &pcm[..960]);
            // code 3 with a frame count of 0 is not a packet
            let p = process_cmd(base, 0, &[0x03, 0x00], 1, 0, 960, buf.as_mut_ptr(), 960 * 4);
            assert_eq!(XApuEnqueueCommand(h, &p.id, null_mut()), S_OK);
            let r = dequeue(h).unwrap();
            assert_eq!(({ r.error }, { r.frames }), (XAPU_BAD_PACKET, 0));
            // no input at all
            let mut p = process_cmd(base, 0, &packets[3], 1, 0, 960, buf.as_mut_ptr(), 960 * 4);
            p.input_bytes = 0;
            assert_eq!(XApuEnqueueCommand(h, &p.id, null_mut()), S_OK);
            assert_eq!({ dequeue(h).unwrap().error }, E_INVALIDARG);
            // a deactivated stream refuses process again
            assert_eq!(
                XApuEnqueueCommand(h, &id(DEACTIVATE, 1, 0), null_mut()),
                S_OK
            );
            dequeue(h).unwrap();
            let p = process_cmd(base, 0, &packets[3], 1, 0, 960, buf.as_mut_ptr(), 960 * 4);
            assert_eq!(XApuEnqueueCommand(h, &p.id, null_mut()), S_OK);
            assert_eq!({ dequeue(h).unwrap().error }, XAPU_INVALID_STREAM);
            assert_eq!(XApuDisconnect(h), S_OK);
        }
    }

    /// A connection whose commands go to the worker (`NATIV64_XAPU_WORKER`).
    unsafe fn connect_worker(
        streams: u32,
        per_stream: u32,
        options: u32,
    ) -> (*mut Connection, ConnectOutput) {
        let input = ConnectInput {
            process: 1,
            streams,
            commands_per_stream: per_stream,
            data_bytes: 0x10000,
            frames_per_output: 0,
            options,
        };
        let mut out = ConnectOutput {
            data: null_mut(),
            ready: 0,
        };
        let mut h = null_mut();
        assert_eq!(super::connect(&input, &mut out, &mut h, true), S_OK);
        assert!((*h).has_worker);
        (h, out)
    }

    /// The next result, waiting for the worker up to 5 s.
    unsafe fn dequeue_wait(h: *mut Connection) -> XApuResult {
        let t = std::time::Instant::now();
        loop {
            match dequeue(h) {
                Ok(r) => return r,
                Err(e) => assert_eq!(e, XAPU_NO_RESULTS),
            }
            assert!(t.elapsed() < std::time::Duration::from_secs(5), "no result");
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
    }

    #[test]
    fn the_worker_decodes_the_same_samples_in_command_order() {
        unsafe {
            let left = tone_packets(&[440.0, 660.0], 12);
            let mono = tone_packets(&[300.0], 12);
            // The same commands through both paths: two streams, interleaved, a reset and a
            // bad packet among them, first_frame and frames cuts, deinterleaved output.
            let run = |worker: bool| -> Vec<(u32, HRESULT, u32, Vec<u8>)> {
                let (h, out) = if worker {
                    connect_worker(2, 8, CONNECT_DEINTERLEAVED)
                } else {
                    connect(2, 8, CONNECT_DEINTERLEAVED)
                };
                let base = out.data.cast::<u8>();
                for (stream, channels) in [(0, 2), (1, 1)] {
                    let act = Activate {
                        id: id(ACTIVATE, stream, 0),
                        channels,
                    };
                    assert_eq!(XApuEnqueueCommand(h, &act.id, null_mut()), S_OK);
                }
                let mut bufs = vec![vec![0u8; 960 * 8]; 24];
                let mut got = Vec::new();
                let mut sent = 0;
                for k in 0..12 {
                    for (stream, packets) in [(0u32, &left), (1u32, &mono)] {
                        let at = 0x100 + (stream as usize * 12 + k) * 0x200;
                        let packet: &[u8] = if k == 7 && stream == 1 {
                            &[0x03, 0x00]
                        } else {
                            &packets[k]
                        };
                        let b = bufs[stream as usize * 12 + k].as_mut_ptr();
                        let p = process_cmd(
                            base,
                            at,
                            packet,
                            stream,
                            (k as u32 % 3) * 100,
                            960 - k as u32 * 10,
                            b,
                            960 * 8,
                        );
                        assert_eq!(XApuEnqueueCommand(h, &p.id, null_mut()), S_OK);
                        sent += 1;
                    }
                    if k == 5 {
                        assert_eq!(XApuEnqueueCommand(h, &id(RESET, 1, 0), null_mut()), S_OK);
                        sent += 1;
                    }
                    // Keep within four commands a stream: take what is ready, then wait.
                    while sent - got.len() > 4 {
                        let r = if worker {
                            dequeue_wait(h)
                        } else {
                            dequeue(h).unwrap()
                        };
                        got.push(r);
                    }
                }
                let total = sent + 2;
                let mut all: Vec<XApuResult> = Vec::new();
                while all.len() + got.len() < total {
                    all.push(if worker {
                        dequeue_wait(h)
                    } else {
                        dequeue(h).unwrap()
                    });
                }
                got.extend(all);
                assert_eq!(XApuDisconnect(h), S_OK);
                got.iter()
                    .map(|r| {
                        let bytes = if { r.output }.is_null() {
                            Vec::new()
                        } else {
                            std::slice::from_raw_parts(
                                { r.output }.cast::<u8>(),
                                r.output_bytes as usize,
                            )
                            .to_vec()
                        };
                        (r.id.kind | r.id.stream << 8, r.error, r.frames, bytes)
                    })
                    .collect()
            };
            let inline = run(false);
            let worker = run(true);
            assert_eq!(inline.len(), worker.len());
            assert!(inline.iter().any(|r| r.1 == XAPU_BAD_PACKET));
            assert!(inline.iter().filter(|r| r.2 > 0).count() >= 20);
            assert_eq!(inline, worker, "same results, same order, same samples");
        }
    }

    #[test]
    fn the_worker_copies_the_command_when_it_is_enqueued() {
        unsafe {
            let packets = tone_packets(&[440.0], 2);
            let (h, out) = connect_worker(1, 4, CONNECT_EVENT);
            let base = out.data.cast::<u8>();
            activate_wait(h, 0, 1);
            let mut buf = vec![0u8; 960 * 4];
            let mut p = process_cmd(
                base,
                0x100,
                &packets[0],
                0,
                0,
                960,
                buf.as_mut_ptr(),
                960 * 4,
            );
            p.id.options = OPT_SIGNAL;
            let mut total = 0;
            assert_eq!(XApuEnqueueCommand(h, &p.id, &mut total), S_OK);
            assert_eq!(total, 2);
            // The title reuses its command struct at once; the queued command is unchanged.
            let mut reused = p;
            reused.frames = 1;
            reused.output_bytes = 0;
            reused.id.stream = 99;
            std::ptr::write_volatile(&mut p, reused);
            assert_eq!(
                handles::wait(&[out.ready], false, 5000),
                0,
                "event set by the worker"
            );
            let r = dequeue_wait(h);
            assert_eq!(({ r.id.stream }, { r.error }, { r.frames }), (0, S_OK, 960));
            assert_eq!(XApuGetResultCount(h, null_mut()), 0);
            assert_eq!(dequeue(h).err(), Some(XAPU_NO_RESULTS));
            assert_eq!(XApuDisconnect(h), S_OK);
        }
    }

    #[test]
    fn the_worker_keeps_the_queue_limit_and_disconnect_joins_it() {
        unsafe {
            let packets = tone_packets(&[440.0], 3);
            let (h, out) = connect_worker(1, 2, 0);
            let base = out.data.cast::<u8>();
            activate_wait(h, 0, 1);
            let mut buf = vec![0u8; 960 * 4];
            for pk in &packets[..2] {
                let p = process_cmd(base, 0x100, pk, 0, 0, 960, buf.as_mut_ptr(), 960 * 4);
                assert_eq!(XApuEnqueueCommand(h, &p.id, null_mut()), S_OK);
            }
            // Two queued or done, none dequeued: full, whatever the worker has done.
            let p = process_cmd(
                base,
                0x100,
                &packets[2],
                0,
                0,
                960,
                buf.as_mut_ptr(),
                960 * 4,
            );
            assert_eq!(XApuEnqueueCommand(h, &p.id, null_mut()), XAPU_QUEUE_FULL);
            dequeue_wait(h);
            assert_eq!(XApuEnqueueCommand(h, &p.id, null_mut()), S_OK);
            // Disconnect with work outstanding ends the worker and returns.
            assert_eq!(XApuDisconnect(h), S_OK);
        }
    }

    unsafe fn activate_wait(h: *mut Connection, stream: u32, channels: u32) {
        let act = Activate {
            id: id(ACTIVATE, stream, 0),
            channels,
        };
        assert_eq!(XApuEnqueueCommand(h, &act.id, null_mut()), S_OK);
        assert_eq!({ dequeue_wait(h).error }, S_OK);
    }

    #[test]
    fn the_converter_follows_its_pitch() {
        // Pitch 1: the input as it is (behind by the one frame it needs).
        let mut c = Converter::new(1, 1.0);
        c.input.extend((0..100).map(|i| i as f32));
        assert_eq!(c.run(1.0, 0.0), 99);
        assert_eq!(
            c.output.iter().copied().collect::<Vec<_>>(),
            (0..99).map(|i| i as f32).collect::<Vec<_>>()
        );
        // Pitch 2: every other frame; half as many.
        let mut c = Converter::new(2, 2.0);
        c.input
            .extend((0..200).flat_map(|i| [i as f32, -(i as f32)]));
        c.run(2.0, 0.0);
        assert_eq!(c.output.len() / 2, 100);
        assert_eq!((c.output[2], c.output[3]), (2.0, -2.0));
        // Pitch 0.5: between frames, twice as many.
        let mut c = Converter::new(1, 0.5);
        c.input.extend([0.0, 1.0, 2.0]);
        c.run(0.5, 0.0);
        assert_eq!(
            c.output.iter().copied().collect::<Vec<_>>(),
            [0.0, 0.5, 1.0, 1.5]
        );
        // A ramp moves the pitch by its rate per output frame, up to the target.
        let mut c = Converter::new(1, 1.0);
        c.input.extend(std::iter::repeat_n(0.0, 50));
        c.run(1.5, 0.01);
        assert!(
            (c.pitch - 1.4).abs() < 0.02 || c.pitch == 1.5,
            "{}",
            c.pitch
        );
        c.input.extend(std::iter::repeat_n(0.0, 500));
        c.run(1.5, 0.01);
        assert_eq!(c.pitch, 1.5);
        // Pitches outside 1/8 to 8 are taken to the nearest; one not finite is 1.
        assert_eq!(Converter::new(1, 20.0).pitch, 8.0);
        assert_eq!(Converter::new(1, f32::NAN).pitch, 1.0);
    }

    /// A connection of processing `kind`, through the worker or not.
    unsafe fn connect_kind(
        kind: u32,
        chunk: u32,
        options: u32,
        worker: bool,
    ) -> (*mut Connection, *mut u8) {
        let input = ConnectInput {
            process: kind,
            streams: 2,
            commands_per_stream: 4,
            data_bytes: 0x4_0000,
            frames_per_output: chunk,
            options,
        };
        let mut out = ConnectOutput {
            data: null_mut(),
            ready: 0,
        };
        let mut h = null_mut();
        assert_eq!(super::connect(&input, &mut out, &mut h, worker), S_OK);
        (h, out.data.cast())
    }

    /// Enqueues `command` and gives its result.
    unsafe fn run_cmd(h: *mut Connection, command: *const CommandId) -> XApuResult {
        assert_eq!(XApuEnqueueCommand(h, command, null_mut()), S_OK);
        if (*h).has_worker {
            dequeue_wait(h)
        } else {
            dequeue(h).unwrap()
        }
    }

    #[test]
    fn command_layouts() {
        use std::mem::{offset_of, size_of};
        assert_eq!(size_of::<ActivateConvert>(), 56);
        assert_eq!(offset_of!(ActivateConvert, start_pitch), 40);
        assert_eq!(size_of::<Process>(), 64);
        assert_eq!(
            (offset_of!(Process, ramp), offset_of!(Process, pitch)),
            (24, 28)
        );
        assert_eq!(size_of::<XApuResult>(), 80);
        assert_eq!(offset_of!(XApuResult, state_data), 28);
    }

    fn activate_convert(stream: u32, channels: u32, pitch: f32) -> ActivateConvert {
        ActivateConvert {
            id: id(ACTIVATE, stream, 0),
            channels,
            init_bytes: 0,
            init: null(),
            start_pitch: pitch,
            work_bytes: 0,
            work: null_mut(),
        }
    }

    #[test]
    fn a_converting_connection_needs_an_output_size() {
        unsafe {
            for (kind, chunk, ok) in [
                (KIND_CONVERT, 300, false),
                (KIND_DECODE_CONVERT, 0, false),
                (KIND_CONVERT, 256, true),
                (KIND_DECODE_CONVERT, 1024, true),
                // Kind 1 takes any, as before; the title connects with 0.
                (KIND_DECODE, 0, true),
                (KIND_DECODE, 300, true),
            ] {
                let input = ConnectInput {
                    process: kind,
                    streams: 1,
                    commands_per_stream: 1,
                    data_bytes: 0x1000,
                    frames_per_output: chunk,
                    options: 0,
                };
                let mut out = ConnectOutput {
                    data: null_mut(),
                    ready: 0,
                };
                let mut h = null_mut();
                let e = XApuConnect(&input, &mut out, &mut h);
                assert_eq!(e == S_OK, ok, "kind {kind}, {chunk} frames");
                if ok {
                    assert_eq!(XApuDisconnect(h), S_OK);
                }
            }
        }
    }

    /// Float PCM converted at pitch 1 comes out in whole outputs of the connection's size, the
    /// rest kept; `OPT_FLUSH` gives out what there is. Inline and on the worker, interleaved and
    /// deinterleaved.
    #[test]
    fn pcm_converts_in_whole_outputs() {
        unsafe {
            for worker in [false, true] {
                for deinterleaved in [false, true] {
                    let options = if deinterleaved {
                        CONNECT_DEINTERLEAVED
                    } else {
                        0
                    };
                    let (h, base) = connect_kind(KIND_CONVERT, 256, options, worker);
                    let start = activate_convert(0, 2, 1.0);
                    assert_eq!({ run_cmd(h, &start.id).error }, S_OK);
                    // 200 stereo frames: left counts up, right down.
                    let frames = 200usize;
                    let samples: Vec<f32> =
                        (0..frames).flat_map(|i| [i as f32, -(i as f32)]).collect();
                    std::ptr::copy_nonoverlapping(
                        samples.as_ptr().cast::<u8>(),
                        base,
                        samples.len() * 4,
                    );
                    let mut command = Process {
                        id: id(PROCESS, 0, 0),
                        ramp: 0.0,
                        pitch: 1.0,
                        first_frame: 0,
                        frames: frames as u32,
                        input_bytes: (samples.len() * 4) as u32,
                        input: base.cast(),
                        output_bytes: 256 * 2 * 4,
                        output: base.add(0x1_0000).cast(),
                    };
                    // 199 converted: less than an output, kept.
                    let r = run_cmd(h, &command.id);
                    assert_eq!(
                        ({ r.error }, { r.frames }, { r.state }),
                        (S_OK, 0, STATE_WANT_INPUT)
                    );
                    assert_eq!({ r.state_data } & 0xffff, 199, "converted and kept");
                    assert_eq!({ r.state_data } >> 16 & 0xffff, 199, "used up");
                    assert_eq!({ r.state_data } >> 48, 1, "kept unconverted");
                    // 399 converted: one output of 256 frames, 143 kept.
                    let r = run_cmd(h, &command.id);
                    assert_eq!(
                        ({ r.frames }, { r.state }),
                        (256, STATE_READY | STATE_WANT_INPUT)
                    );
                    assert_eq!({ r.state_data } & 0xffff, 143);
                    // Deinterleaved, the right channel starts at frame 256: the same 2048 bytes.
                    assert_eq!({ r.output_bytes }, 256 * 8);
                    let pcm = std::slice::from_raw_parts(base.add(0x1_0000).cast::<f32>(), 512);
                    let frame = |i: usize| {
                        if deinterleaved {
                            (pcm[i], pcm[256 + i])
                        } else {
                            (pcm[2 * i], pcm[2 * i + 1])
                        }
                    };
                    for i in [0, 1, 199, 200, 255] {
                        let v = (i % 200) as f32;
                        assert_eq!(frame(i), (v, -v), "frame {i}");
                    }
                    // Flush: the 143 kept at once.
                    command.id.options = OPT_FLUSH;
                    command.input_bytes = 0;
                    let r = run_cmd(h, &command.id);
                    assert_eq!(({ r.error }, { r.frames }), (S_OK, 143));
                    assert_eq!(XApuDisconnect(h), S_OK);
                }
            }
        }
    }

    /// Opus decoded and converted at pitch 2: half the frames, in one output.
    #[test]
    fn decoded_opus_converts_at_its_pitch() {
        unsafe {
            let packet = tone_packets(&[440.0], 1).remove(0);
            for worker in [false, true] {
                let (h, base) = connect_kind(KIND_DECODE_CONVERT, 480, 0, worker);
                let start = activate_convert(1, 1, 2.0);
                assert_eq!({ run_cmd(h, &start.id).error }, S_OK);
                let p = process_cmd(
                    base,
                    0,
                    &packet,
                    1,
                    0,
                    u32::MAX,
                    base.add(0x1_0000),
                    480 * 4,
                );
                let mut p = p;
                p.pitch = 2.0;
                let r = run_cmd(h, &p.id);
                assert_eq!(({ r.error }, { r.frames }, { r.pitch }), (S_OK, 480, 2.0));
                let out = std::slice::from_raw_parts(base.add(0x1_0000).cast::<f32>(), 480);
                assert!(crate::audio_out::peak(out) > 0.1, "the tone");
                assert_eq!(XApuDisconnect(h), S_OK);
            }
        }
    }

    /// Reset with option 4 resets the decoder only: the converted frames kept stay. A plain
    /// reset clears them.
    #[test]
    fn a_reset_of_the_decoder_only_keeps_the_converter() {
        unsafe {
            let (h, base) = connect_kind(KIND_CONVERT, 256, 0, false);
            let start = activate_convert(0, 1, 1.0);
            assert_eq!({ run_cmd(h, &start.id).error }, S_OK);
            let samples: Vec<f32> = (0..100).map(|i| i as f32).collect();
            std::ptr::copy_nonoverlapping(samples.as_ptr().cast::<u8>(), base, 400);
            let mut p = Process {
                id: id(PROCESS, 0, 0),
                ramp: 0.0,
                pitch: 1.0,
                first_frame: 0,
                frames: 100,
                input_bytes: 400,
                input: base.cast(),
                output_bytes: 256 * 4,
                output: base.add(0x1_0000).cast(),
            };
            assert_eq!({ run_cmd(h, &p.id).state_data } & 0xffff, 99);
            run_cmd(h, &id(RESET, 0, OPT_RESET_DECODER));
            p.input_bytes = 0;
            p.id.options = OPT_FLUSH;
            assert_eq!(
                { run_cmd(h, &p.id).frames },
                99,
                "kept through the decoder reset"
            );
            p.input_bytes = 400;
            p.id.options = 0;
            run_cmd(h, &p.id);
            run_cmd(h, &id(RESET, 0, 0));
            p.input_bytes = 0;
            p.id.options = OPT_FLUSH;
            assert_eq!({ run_cmd(h, &p.id).frames }, 0, "a plain reset clears them");
            assert_eq!(XApuDisconnect(h), S_OK);
        }
    }
}
