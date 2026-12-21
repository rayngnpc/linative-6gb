//! Host sound output: the periods the title's render streams hand over ([`Source::push`], one
//! 10 ms stereo float32 period at 48 kHz each) are summed and played through the sound server
//! (`pulse.rs`), and the server's requests pace the streams: after a period is written, every
//! started stream's event is set, so the title renders the next one. The clock is the
//! device's; nothing here counts time on its own except the null endpoint.
//!
//! One output thread for the process, started by the first stream `Start`. It opens the device
//! on a helper thread and runs the null clock meanwhile, so the title never waits on the sound
//! server. Without a server (or when it refuses, fails or stalls later) the null clock stays:
//! a 10 ms period paced by absolute deadlines, written nowhere. `NATIV64_AUDIO=null` forces
//! it. Builds of the crate's own tests always use the null clock and keep what was "played"
//! (`take_recorded`), so tests never reach a real device.
//!
//! Latency: the server buffer is 30 ms by default (40 ms under vkx, sink included), plus at most
//! `QUEUE_MAX` periods waiting per stream; a stream that hands over more than it is asked for
//! loses its oldest periods ("dropped"), so latency cannot grow. A stream that has not handed
//! over its period when the device wants one gets `LATE_WAIT` of grace, then silence ("late").
//! With `NATIV64_AUDIO_LATE_POLICY=1` the grace is what the device's buffer can spare, and a
//! late period is dropped once a newer one follows it ([`late_policy`]).
//!
//! Log lines (all `nativ64: audio:`): device opened or not; stream started / stopped; at most
//! one meter line per 5 s while a stream runs (peak and RMS of what went to the device, device
//! underruns, late and dropped periods, latency, objects, decoder activity); and the first
//! non-silent output of each producer ([`first_sound`]).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

pub const RATE: u32 = 48_000;
/// Frames per period: 10 ms.
pub const PERIOD: usize = 480;
/// One extra 10 ms period under vkx for late decoder wakeups, not an unbounded queue.
fn buffer_ms(vkx: bool, value: Option<&str>) -> u32 {
    if !vkx { return 30; }
    match value {
        Some("30") => 30,
        Some("60") => 60,
        _ => 40,
    }
}

fn target_ms() -> u32 {
    static MS: OnceLock<u32> = OnceLock::new();
    *MS.get_or_init(|| buffer_ms(std::env::var("NATIV64_D3D12").as_deref() == Ok("vkx"),
                                 std::env::var("NATIV64_AUDIO_BUFFER_MS").ok().as_deref()))
}
/// Periods a stream may have waiting.
const QUEUE_MAX: usize = 3;
/// How long a slot waits for a stream's period before playing silence for it.
const LATE_WAIT: Duration = Duration::from_millis(4);
const METER_EVERY: Duration = Duration::from_secs(5);
/// A device that requests nothing for this long is given up.
const STALL: Duration = Duration::from_secs(2);

/// What a mod host adds to each period (stereo float32, `PERIOD` frames at `RATE`), on the output
/// thread after the title's streams: the mods' own sounds.
pub type MixHook = fn(&mut [f32]);
static MIX_HOOK: OnceLock<MixHook> = OnceLock::new();

/// Sets the mods' mix (once per run). False if one is set already.
pub fn set_mix_hook(hook: MixHook) -> bool {
    MIX_HOOK.set(hook).is_ok()
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// `NATIV64_AUDIO_LATE_POLICY=1` (read once): a late stream gets as much grace as the device's
/// buffer can spare ([`grace_for`]), one deadline for all streams in a pass; when the grace runs
/// out and silence goes in, the late period is dropped at the next slot if a newer one is
/// waiting, so latency does not grow. Unset: 4 ms per stream, then silence, and the late period
/// plays at the next slot (one period more latency from then on, up to `QUEUE_MAX`).
pub fn late_policy() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("NATIV64_AUDIO_LATE_POLICY").is_some_and(|v| v == "1"))
}

/// Grace for a late period: what the device holds beyond one period and 5 ms of margin, from
/// 4 to 12 ms; 4 ms when the latency is unknown (the null endpoint).
pub fn grace_for(latency: Option<Duration>) -> Duration {
    let min = LATE_WAIT;
    let max = Duration::from_millis(12);
    match latency {
        Some(l) => l
            .saturating_sub(Duration::from_millis(10 + 5))
            .clamp(min, max),
        None => min,
    }
}

/// The late policy's counters (`NATIV64_AUDIO_LATE_POLICY`): slots where a stream's period was
/// not there at once, slots that got silence after the grace, late periods dropped, and the
/// longest wait in microseconds.
static LATE_WAKES: AtomicU64 = AtomicU64::new(0);
static SILENCES: AtomicU64 = AtomicU64::new(0);
static LATE_DROPPED: AtomicU64 = AtomicU64::new(0);
static LONGEST_WAIT_US: AtomicU64 = AtomicU64::new(0);

/// Whether `NATIV64_AUDIO=null` (read once).
pub fn forced_null() -> bool {
    static NULL: OnceLock<bool> = OnceLock::new();
    *NULL.get_or_init(|| std::env::var("NATIV64_AUDIO").as_deref() == Ok("null"))
}

// ------------------------------------------------------------------ producers' counters

/// Decoder activity, shown in the meter line.
pub static OPUS_PACKETS: AtomicU64 = AtomicU64::new(0);
pub static OPUS_ERRORS: AtomicU64 = AtomicU64::new(0);
pub static XMA_FRAMES: AtomicU64 = AtomicU64::new(0);
pub static XMA_BAD_FRAMES: AtomicU64 = AtomicU64::new(0);
pub static XMA_VOICES: AtomicU32 = AtomicU32::new(0);

/// What the output did so far, for the meter and for tests that play through a real device.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    /// True while the sound server is the device (false: the null endpoint).
    pub server: bool,
    /// Periods written to the device.
    pub periods: u64,
    pub underruns: u64,
    pub late: u64,
    pub dropped: u64,
    /// The last latency the server reported.
    pub latency: Option<Duration>,
}

static SERVER: AtomicBool = AtomicBool::new(false);
static PERIODS: AtomicU64 = AtomicU64::new(0);
static UNDERRUNS: AtomicU64 = AtomicU64::new(0);
static LATE: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
/// Microseconds, `u64::MAX` for none.
static LATENCY_US: AtomicU64 = AtomicU64::new(u64::MAX);

pub fn stats() -> Stats {
    let l = LATENCY_US.load(Ordering::Relaxed);
    Stats {
        server: SERVER.load(Ordering::Relaxed),
        periods: PERIODS.load(Ordering::Relaxed),
        underruns: UNDERRUNS.load(Ordering::Relaxed),
        late: LATE.load(Ordering::Relaxed),
        dropped: DROPPED.load(Ordering::Relaxed),
        latency: (l != u64::MAX).then(|| Duration::from_micros(l)),
    }
}

/// Producers whose first non-silent output is logged once.
#[derive(Clone, Copy)]
#[repr(u32)]
pub enum Producer {
    Spatial = 1,
    Opus = 2,
    Xma = 4,
    Device = 8,
    Dsp = 16,
}

static HEARD: AtomicU32 = AtomicU32::new(0);

/// Logs `what` the first time `p` produces a non-zero sample; `what` is only built then.
pub fn first_sound(p: Producer, what: impl FnOnce() -> String) {
    let bit = p as u32;
    if HEARD.load(Ordering::Relaxed) & bit == 0 && HEARD.fetch_or(bit, Ordering::Relaxed) & bit == 0
    {
        eprintln!("nativ64: audio: first non-silent output from {}", what());
    }
}

/// Peak absolute value of `s`.
pub fn peak(s: &[f32]) -> f32 {
    s.iter().fold(0f32, |m, x| m.max(x.abs()))
}

// ------------------------------------------------------------------ sources (render streams)

struct Queue {
    periods: VecDeque<Box<[f32]>>,
    /// Set once the stream handed over a period since it started: before that, an empty queue
    /// is not late.
    delivered: bool,
    /// The last slot got silence (late policy): its period may still come.
    owed: bool,
}

/// One render stream as the output thread sees it.
pub struct Source {
    event: usize,
    started: AtomicBool,
    closed: AtomicBool,
    queue: Mutex<Queue>,
    arrived: Condvar,
    late: AtomicU64,
    dropped: AtomicU64,
    periods: AtomicU64,
    /// Objects in the last pass, set by the stream.
    pub objects: AtomicU32,
    since: Mutex<Option<Instant>>,
}

/// Start and stop lines logged so far (bounded, a title toggling its stream does not flood).
static START_LINES: AtomicU32 = AtomicU32::new(0);
const START_LINES_MAX: u32 = 40;

impl Source {
    /// A stream whose `event` (a handle-table event, or 0) is set each period.
    pub fn new(event: usize) -> Arc<Source> {
        Arc::new(Source {
            event,
            started: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            queue: Mutex::new(Queue {
                periods: VecDeque::new(),
                delivered: false,
                owed: false,
            }),
            arrived: Condvar::new(),
            late: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
            periods: AtomicU64::new(0),
            objects: AtomicU32::new(0),
            since: Mutex::new(None),
        })
    }

    pub fn is_started(&self) -> bool {
        self.started.load(Ordering::Acquire)
    }

    /// The device starts asking this stream for periods (and setting its event).
    pub fn start(self: &Arc<Source>) {
        if self.started.swap(true, Ordering::AcqRel) {
            return;
        }
        lock(&self.queue).delivered = false;
        *lock(&self.since) = Some(Instant::now());
        let e = engine();
        e.add(self);
        if START_LINES.fetch_add(1, Ordering::Relaxed) < START_LINES_MAX {
            eprintln!(
                "nativ64: audio: stream started: {RATE} Hz stereo float32, {} ms \
                 buffer asked, {PERIOD}-frame periods; output: {}",
                target_ms(), e.device_name()
            );
        }
    }

    /// No more events and periods until the next `start`.
    pub fn stop(&self) {
        if !self.started.swap(false, Ordering::AcqRel) {
            return;
        }
        let ran = lock(&self.since)
            .take()
            .map_or(0.0, |t| t.elapsed().as_secs_f64());
        if START_LINES.fetch_add(1, Ordering::Relaxed) < START_LINES_MAX {
            eprintln!(
                "nativ64: audio: stream stopped after {ran:.1} s ({} periods played, {} late, \
                 {} dropped)",
                self.periods.load(Ordering::Relaxed),
                self.late.load(Ordering::Relaxed),
                self.dropped.load(Ordering::Relaxed)
            );
        }
    }

    /// Forgets the periods waiting.
    pub fn reset(&self) {
        let mut q = lock(&self.queue);
        q.periods.clear();
        q.delivered = false;
        q.owed = false;
    }

    /// The stream is gone (its last release).
    pub fn close(&self) {
        self.stop();
        self.closed.store(true, Ordering::Release);
    }

    /// Hands over one period (`PERIOD` interleaved stereo frames).
    pub fn push(&self, period: Box<[f32]>) {
        debug_assert_eq!(period.len(), PERIOD * 2);
        let mut q = lock(&self.queue);
        q.periods.push_back(period);
        q.delivered = true;
        while q.periods.len() > QUEUE_MAX {
            q.periods.pop_front();
            self.dropped.fetch_add(1, Ordering::Relaxed);
            DROPPED.fetch_add(1, Ordering::Relaxed);
        }
        drop(q);
        self.arrived.notify_all();
    }

    /// Adds this stream's next period into `mix`; silence (counted late) if none comes within
    /// `wait`.
    fn take_into(&self, mix: &mut [f32], wait: Duration) {
        let mut q = lock(&self.queue);
        if q.periods.is_empty() && q.delivered {
            q = self
                .arrived
                .wait_timeout_while(q, wait, |q| q.periods.is_empty())
                .map_or_else(|e| e.into_inner().0, |r| r.0);
        }
        match q.periods.pop_front() {
            Some(p) => {
                for (m, s) in mix.iter_mut().zip(p.iter()) {
                    *m += s;
                }
                self.periods.fetch_add(1, Ordering::Relaxed);
            }
            None if q.delivered => {
                self.late.fetch_add(1, Ordering::Relaxed);
                LATE.fetch_add(1, Ordering::Relaxed);
            }
            None => {}
        }
    }

    /// The late policy's slot (`NATIV64_AUDIO_LATE_POLICY`): adds this stream's next period
    /// into `mix`, waiting for it until `deadline`, else silence. After a silence, when the
    /// late period came with a newer one behind it, the late one is dropped.
    fn take_into_by(&self, mix: &mut [f32], deadline: Instant) {
        let mut q = lock(&self.queue);
        if std::mem::take(&mut q.owed) && q.periods.len() > 1 {
            q.periods.pop_front();
            self.dropped.fetch_add(1, Ordering::Relaxed);
            LATE_DROPPED.fetch_add(1, Ordering::Relaxed);
        }
        if q.periods.is_empty() && q.delivered {
            LATE_WAKES.fetch_add(1, Ordering::Relaxed);
            let t = Instant::now();
            let wait = deadline.saturating_duration_since(t);
            q = self
                .arrived
                .wait_timeout_while(q, wait, |q| q.periods.is_empty())
                .map_or_else(|e| e.into_inner().0, |r| r.0);
            LONGEST_WAIT_US.fetch_max(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        match q.periods.pop_front() {
            Some(p) => {
                for (m, s) in mix.iter_mut().zip(p.iter()) {
                    *m += s;
                }
                self.periods.fetch_add(1, Ordering::Relaxed);
            }
            None if q.delivered => {
                q.owed = true;
                self.late.fetch_add(1, Ordering::Relaxed);
                LATE.fetch_add(1, Ordering::Relaxed);
                SILENCES.fetch_add(1, Ordering::Relaxed);
            }
            None => {}
        }
    }
}

/// The late policy's line, after each meter line (`NATIV64_AUDIO_LATE_POLICY`).
fn late_policy_line(grace: Duration) -> String {
    format!(
        "nativ64: audio: late policy (NATIV64_AUDIO_LATE_POLICY): late wakes {}, silences \
         inserted {}, late periods dropped {}, longest wait {:.1} ms, grace now {:.1} ms",
        LATE_WAKES.swap(0, Ordering::Relaxed),
        SILENCES.swap(0, Ordering::Relaxed),
        LATE_DROPPED.swap(0, Ordering::Relaxed),
        LONGEST_WAIT_US.swap(0, Ordering::Relaxed) as f64 / 1000.0,
        grace.as_secs_f64() * 1000.0
    )
}

// ------------------------------------------------------------------ devices

enum Device {
    Null { next: Instant },
    Pulse(Box<crate::pulse::Playback>),
}

impl Device {
    fn null() -> Device {
        Device::Null {
            next: Instant::now(),
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Device::Null { .. } => "null endpoint",
            Device::Pulse(_) => "sound server",
        }
    }

    /// Waits until the device takes a period.
    fn wait_room(&mut self) -> Result<(), String> {
        match self {
            Device::Null { next } => {
                let now = Instant::now();
                let period = Duration::from_micros(1_000_000 * PERIOD as u64 / RATE as u64);
                *next += period;
                if *next > now {
                    std::thread::sleep(*next - now);
                } else if now - *next > period * 10 {
                    // Far behind (the machine was suspended or stalled): start over.
                    *next = now;
                }
                Ok(())
            }
            Device::Pulse(p) => p.wait_room(PERIOD * 8, STALL),
        }
    }

    fn write(&mut self, mix: &[f32]) -> Result<(), String> {
        match self {
            Device::Null { .. } => {
                #[cfg(test)]
                record(mix);
                Ok(())
            }
            Device::Pulse(p) => p.write(mix),
        }
    }

    fn underflows(&self) -> u64 {
        match self {
            Device::Null { .. } => 0,
            Device::Pulse(p) => p.underflows(),
        }
    }

    fn latency(&mut self) -> Option<Duration> {
        match self {
            Device::Null { .. } => None,
            Device::Pulse(p) => p.latency(),
        }
    }
}

#[cfg(test)]
static RECORDED: Mutex<Vec<f32>> = Mutex::new(Vec::new());

#[cfg(test)]
fn record(mix: &[f32]) {
    let mut r = lock(&RECORDED);
    if r.len() < (RATE as usize) * 2 * 30 {
        r.extend_from_slice(mix);
    }
}

/// What the null clock "played" since the last call (tests only).
#[cfg(test)]
pub fn take_recorded() -> Vec<f32> {
    std::mem::take(&mut *lock(&RECORDED))
}

/// Opens the sound server, or says why not.
fn open_device() -> Result<Device, String> {
    if cfg!(test) {
        return Err("unit tests play nowhere".into());
    }
    if forced_null() {
        return Err("NATIV64_AUDIO=null".into());
    }
    let p = crate::pulse::Playback::open(target_ms(), PERIOD as u32, Duration::from_secs(3))?;
    eprintln!(
        "nativ64: audio: sound server stream open (target {} ms, minreq {} ms, prebuf {} ms)",
        p.attr.tlength / (RATE / 1000 * 8),
        p.attr.minreq / (RATE / 1000 * 8),
        p.attr.prebuf / (RATE / 1000 * 8),
    );
    Ok(Device::Pulse(Box::new(p)))
}

// ------------------------------------------------------------------ the output thread

struct Engine {
    sources: Mutex<Vec<Arc<Source>>>,
    device_name: Mutex<&'static str>,
}

fn engine() -> &'static Engine {
    static ENGINE: OnceLock<&'static Engine> = OnceLock::new();
    ENGINE.get_or_init(|| {
        let e: &'static Engine = Box::leak(Box::new(Engine {
            sources: Mutex::new(Vec::new()),
            device_name: Mutex::new(if cfg!(test) || forced_null() {
                "null endpoint"
            } else {
                "sound server (connecting)"
            }),
        }));
        let spawned = std::thread::Builder::new()
            .name("nativ64 audio out".into())
            .spawn(move || run(e));
        if let Err(err) = spawned {
            eprintln!("nativ64: audio: no output thread ({err}); streams get no events");
        }
        e
    })
}

impl Engine {
    fn add(&self, s: &Arc<Source>) {
        let mut v = lock(&self.sources);
        if !v.iter().any(|x| Arc::ptr_eq(x, s)) {
            v.push(s.clone());
        }
    }

    fn device_name(&self) -> &'static str {
        *lock(&self.device_name)
    }
}

/// Observe the final stereo mix, not individual DSP streams. One period is
/// 10 ms; count both channels but count an affected period just once.
#[derive(Default)]
struct ClipMeter {
    peak: f32,
    clipped_samples: u64,
    clipped_periods: u64,
    periods: u64,
}

impl ClipMeter {
    fn observe(&mut self, mix: &[f32]) {
        let before = self.clipped_samples;
        for &sample in mix {
            let magnitude = sample.abs();
            self.peak = self.peak.max(magnitude);
            self.clipped_samples += u64::from(magnitude > 1.0);
        }
        self.clipped_periods += u64::from(before != self.clipped_samples);
        self.periods += 1;
    }
}

struct Meter {
    clips: Option<ClipMeter>,
    since: Instant,
    peak: f32,
    sum_sq: f64,
    samples: u64,
    underflows_at: u64,
    late_at: u64,
    dropped_at: u64,
    lat_min: Option<Duration>,
    lat_max: Option<Duration>,
    opus_at: u64,
    xma_at: u64,
}

fn db(x: f64) -> String {
    if x <= 0.0 {
        "-inf".into()
    } else {
        format!("{:.1}", 20.0 * x.log10())
    }
}

impl Meter {
    fn new(underflows: u64, diagnose_clipping: bool) -> Meter {
        Meter {
            clips: diagnose_clipping.then(ClipMeter::default),
            since: Instant::now(),
            peak: 0.0,
            sum_sq: 0.0,
            samples: 0,
            underflows_at: underflows,
            late_at: 0,
            dropped_at: 0,
            lat_min: None,
            lat_max: None,
            opus_at: OPUS_PACKETS.load(Ordering::Relaxed),
            xma_at: XMA_FRAMES.load(Ordering::Relaxed),
        }
    }

    fn finish_period(&mut self, mix: &mut [f32]) {
        if let Some(clips) = &mut self.clips {
            clips.observe(mix);
        }
        for s in mix.iter_mut() {
            *s = s.clamp(-1.0, 1.0);
        }
        for &s in mix.iter() {
            self.peak = self.peak.max(s.abs());
            self.sum_sq += (s as f64) * (s as f64);
        }
        self.samples += mix.len() as u64;
    }

    fn latency(&mut self, l: Option<Duration>) {
        if let Some(l) = l {
            self.lat_min = Some(self.lat_min.map_or(l, |m| m.min(l)));
            self.lat_max = Some(self.lat_max.map_or(l, |m| m.max(l)));
        }
    }

    /// The meter line, if one is due; restarts the interval.
    fn line(&mut self, dev: &Device, sources: &[Arc<Source>]) -> Option<String> {
        if self.since.elapsed() < METER_EVERY {
            return None;
        }
        let late: u64 = sources.iter().map(|s| s.late.load(Ordering::Relaxed)).sum();
        let dropped: u64 = sources
            .iter()
            .map(|s| s.dropped.load(Ordering::Relaxed))
            .sum();
        let objects: u32 = sources
            .iter()
            .map(|s| s.objects.load(Ordering::Relaxed))
            .sum();
        let rms = if self.samples == 0 {
            0.0
        } else {
            (self.sum_sq / self.samples as f64).sqrt()
        };
        let under = dev.underflows();
        let opus = OPUS_PACKETS.load(Ordering::Relaxed);
        let xma = XMA_FRAMES.load(Ordering::Relaxed);
        let lat = match (self.lat_min, self.lat_max) {
            (Some(a), Some(b)) => format!("{}-{} ms", a.as_millis(), b.as_millis()),
            _ => "n/a".into(),
        };
        let mut line = format!(
            "nativ64: audio: {:.1} s to the {}: peak {:.4} ({} dBFS), rms {:.4} ({} dBFS), \
             underruns {}, late {}, dropped {}, latency {lat}, objects {objects}; opus packets \
             {} (errors {}), xma voices {} frames {} (bad {})",
            self.since.elapsed().as_secs_f64(),
            dev.name(),
            self.peak,
            db(self.peak as f64),
            rms,
            db(rms),
            under - self.underflows_at,
            late.saturating_sub(self.late_at),
            dropped.saturating_sub(self.dropped_at),
            opus - self.opus_at,
            OPUS_ERRORS.load(Ordering::Relaxed),
            XMA_VOICES.load(Ordering::Relaxed),
            xma - self.xma_at,
            XMA_BAD_FRAMES.load(Ordering::Relaxed),
        );
        if let Some(clips) = &self.clips {
            use std::fmt::Write;
            let _ = write!(line, "; pre_clamp_peak={:.6} clipped_samples={}/{} clipped_periods_10ms={}/{}",
                           clips.peak, clips.clipped_samples, self.samples, clips.clipped_periods, clips.periods);
        }
        *self = Meter::new(under, self.clips.is_some());
        self.late_at = late;
        self.dropped_at = dropped;
        Some(line)
    }
}

fn run(e: &'static Engine) {
    crate::handles::raise_audio_thread();
    let mut dev = Device::null();
    let (tx, rx) = std::sync::mpsc::channel();
    let _ = std::thread::Builder::new()
        .name("nativ64 audio open".into())
        .spawn(move || {
            let _ = tx.send(open_device());
        });
    let mut opening = true;
    let diagnose_clipping = std::env::var("NATIV64_AUDIO_DIAGNOSTICS").as_deref() == Ok("1");
    let mut meter = Meter::new(0, diagnose_clipping);
    let mut mix = vec![0f32; PERIOD * 2];
    let mut was_running = false;
    let mut latency_check = 0u32;
    let policy = late_policy();
    if policy {
        eprintln!(
            "nativ64: audio: late policy (NATIV64_AUDIO_LATE_POLICY=1): grace from the device's \
             spare buffer, 4 to 12 ms; a late period that a newer one follows is dropped"
        );
    }
    // The last latency the device reported, for the grace.
    let mut meter_latency: Option<Duration> = None;
    loop {
        if opening {
            match rx.try_recv() {
                Ok(Ok(d)) => {
                    dev = d;
                    opening = false;
                    *lock(&e.device_name) = dev.name();
                    meter = Meter::new(dev.underflows(), diagnose_clipping);
                }
                Ok(Err(why)) => {
                    opening = false;
                    *lock(&e.device_name) = dev.name();
                    eprintln!("nativ64: audio: no sound output ({why}); the null endpoint runs");
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
                Err(std::sync::mpsc::TryRecvError::Disconnected) => opening = false,
            }
        }
        if let Err(why) = dev.wait_room() {
            eprintln!("nativ64: audio: sound output lost ({why}); the null endpoint runs");
            dev = Device::null();
            *lock(&e.device_name) = dev.name();
            continue;
        }
        let sources: Vec<Arc<Source>> = {
            let mut v = lock(&e.sources);
            v.retain(|s| !s.closed.load(Ordering::Acquire));
            v.iter().filter(|s| s.is_started()).cloned().collect()
        };
        mix.fill(0.0);
        if policy {
            let deadline = Instant::now() + grace_for(meter_latency);
            for s in &sources {
                s.take_into_by(&mut mix, deadline);
            }
        } else {
            for s in &sources {
                s.take_into(&mut mix, LATE_WAIT);
            }
        }
        if let Some(hook) = MIX_HOOK.get() {
            hook(&mut mix);
        }
        meter.finish_period(&mut mix);
        if peak(&mix) > 0.0 {
            first_sound(Producer::Device, || {
                format!("the device mix ({})", dev.name())
            });
        }
        if let Err(why) = dev.write(&mix) {
            eprintln!("nativ64: audio: sound output lost ({why}); the null endpoint runs");
            dev = Device::null();
            *lock(&e.device_name) = dev.name();
        }
        PERIODS.fetch_add(1, Ordering::Relaxed);
        SERVER.store(matches!(dev, Device::Pulse(_)), Ordering::Relaxed);
        UNDERRUNS.store(dev.underflows(), Ordering::Relaxed);
        for s in &sources {
            if s.event != 0 {
                crate::handles::set_event(s.event);
            }
        }
        // The latency is asked for every 10th period (it takes the main loop's lock).
        latency_check += 1;
        if latency_check % 10 == 0 {
            let l = dev.latency();
            meter_latency = l;
            LATENCY_US.store(
                l.map_or(u64::MAX, |l| l.as_micros() as u64),
                Ordering::Relaxed,
            );
            meter.latency(l);
        }
        // The DSP streams get their own line (it logs nothing while none is active).
        crate::chad::tick();
        let running = !sources.is_empty();
        if running {
            if let Some(line) = meter.line(&dev, &sources) {
                eprintln!("{line}");
                if policy {
                    eprintln!("{}", late_policy_line(grace_for(meter_latency)));
                }
            }
        } else if was_running {
            meter = Meter::new(dev.underflows(), diagnose_clipping);
        }
        was_running = running;
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn vkx_adds_one_audio_period_by_default_without_changing_larp() {
        assert_eq!(buffer_ms(true, None), 40);
        assert_eq!(buffer_ms(true, Some("30")), 30);
        assert_eq!(buffer_ms(true, Some("60")), 60);
        assert_eq!(buffer_ms(true, Some("999999")), 40);
        assert_eq!(buffer_ms(false, Some("60")), 30);
    }

    /// Tests that play through the process-wide output run one at a time.
    pub(crate) fn serial() -> MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        lock(&LOCK)
    }

    #[test]
    fn periods_pushed_reach_the_device_in_order_and_events_follow() {
        let _g = serial();
        let ev = crate::handles::create_event(None, false, false);
        let s = Source::new(ev);
        s.start();
        take_recorded();
        let mut sent = 0usize;
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_millis(400) {
            if crate::handles::wait(&[ev], false, 100) == 0 {
                let p: Vec<f32> = (0..PERIOD * 2)
                    .map(|i| ((sent * PERIOD * 2 + i) % 1000) as f32 / 4096.0)
                    .collect();
                s.push(p.into_boxed_slice());
                sent += 1;
            }
        }
        s.close();
        std::thread::sleep(Duration::from_millis(50));
        let got = take_recorded();
        // 400 ms of 10 ms periods; a few at the edges are silence.
        assert!((30..=45).contains(&sent), "{sent} events");
        let first = got
            .iter()
            .position(|&x| x != 0.0)
            .expect("something played");
        // The ramp continues sample by sample across periods: nothing was lost or doubled.
        let played: Vec<f32> = got[first - first % (PERIOD * 2)..].to_vec();
        let n = played.iter().rposition(|&x| x != 0.0).unwrap() + 1;
        let step = 1.0 / 4096.0;
        let mut breaks = 0;
        for w in played[..n].windows(2) {
            let d = w[1] - w[0];
            if (d - step).abs() > 1e-6 && (w[1] - 0.0).abs() > 1e-6 {
                breaks += 1;
            }
        }
        assert_eq!(breaks, 0, "the ramp is continuous");
        assert_eq!(s.late.load(Ordering::Relaxed), 0);
        assert_eq!(s.dropped.load(Ordering::Relaxed), 0);
        crate::handles::close_handle(ev);
    }

    static TEST_MIX: AtomicBool = AtomicBool::new(false);
    fn test_mix(period: &mut [f32]) {
        if TEST_MIX.load(Ordering::Acquire) {
            assert_eq!(period.len(), PERIOD * 2);
            period.iter_mut().for_each(|x| *x += 0.125);
        }
    }

    #[test]
    fn the_mods_mix_is_added_to_what_the_device_plays() {
        let _g = serial();
        let _ = set_mix_hook(test_mix);
        let s = Source::new(0);
        s.start();
        std::thread::sleep(Duration::from_millis(50));
        take_recorded();
        TEST_MIX.store(true, Ordering::Release);
        std::thread::sleep(Duration::from_millis(100));
        TEST_MIX.store(false, Ordering::Release);
        s.close();
        std::thread::sleep(Duration::from_millis(30));
        let got = take_recorded();
        let added = got.iter().filter(|&&x| x == 0.125).count();
        assert!(added >= PERIOD * 2 * 4, "{added} samples carried the mods' sound");
    }

    #[test]
    fn a_stream_that_pushes_too_much_loses_its_oldest_periods() {
        let _g = serial();
        let s = Source::new(0);
        for k in 0..10 {
            s.push(vec![k as f32; PERIOD * 2].into_boxed_slice());
        }
        assert_eq!(s.dropped.load(Ordering::Relaxed), (10 - QUEUE_MAX) as u64);
        let mut mix = vec![0f32; PERIOD * 2];
        s.take_into(&mut mix, Duration::ZERO);
        assert_eq!(mix[0], (10 - QUEUE_MAX) as f32);
        // Empty after delivering: late, silence.
        s.reset();
        s.push(vec![1.0; PERIOD * 2].into_boxed_slice());
        let mut mix = vec![0f32; PERIOD * 2];
        s.take_into(&mut mix, Duration::ZERO);
        s.take_into(&mut mix, Duration::from_millis(1));
        assert_eq!(s.late.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn grace_is_what_the_device_can_spare() {
        let ms = Duration::from_millis;
        assert_eq!(grace_for(None), ms(4));
        assert_eq!(grace_for(Some(ms(17))), ms(4));
        assert_eq!(grace_for(Some(ms(25))), ms(10));
        assert_eq!(grace_for(Some(ms(28))), ms(12));
        assert_eq!(grace_for(Some(ms(60))), ms(12));
    }

    #[test]
    fn late_policy_waits_until_the_deadline_then_drops_the_late_period() {
        let _g = serial();
        let s = Source::new(0);
        let period = |v: f32| vec![v; PERIOD * 2].into_boxed_slice();
        let mut mix = vec![0f32; PERIOD * 2];
        s.push(period(1.0));
        s.take_into_by(&mut mix, Instant::now());
        assert_eq!(mix[0], 1.0);

        // A period 3 ms late, within a 20 ms deadline: no silence.
        let s2 = s.clone();
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(3));
            s2.push(vec![2.0; PERIOD * 2].into_boxed_slice());
        });
        mix.fill(0.0);
        s.take_into_by(&mut mix, Instant::now() + Duration::from_millis(20));
        t.join().unwrap();
        assert_eq!(mix[0], 2.0);
        assert_eq!(s.late.load(Ordering::Relaxed), 0);

        // Past the deadline: silence, then the late period and the next both arrive. The late
        // one is dropped: the stream is not one period behind from then on.
        mix.fill(0.0);
        s.take_into_by(&mut mix, Instant::now() + Duration::from_millis(1));
        assert_eq!(mix[0], 0.0);
        assert_eq!(s.late.load(Ordering::Relaxed), 1);
        s.push(period(3.0));
        s.push(period(4.0));
        s.take_into_by(&mut mix, Instant::now());
        assert_eq!(mix[0], 4.0);
        assert_eq!(s.dropped.load(Ordering::Relaxed), 1);
        assert_eq!(lock(&s.queue).periods.len(), 0);

        // Silence, then a single period (the title skipped one): nothing is dropped.
        mix.fill(0.0);
        s.take_into_by(&mut mix, Instant::now());
        assert_eq!(s.late.load(Ordering::Relaxed), 2);
        s.push(period(5.0));
        s.take_into_by(&mut mix, Instant::now());
        assert_eq!(mix[0], 5.0);
        assert_eq!(s.dropped.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn without_the_policy_the_late_period_plays_next() {
        let _g = serial();
        let s = Source::new(0);
        let mut mix = vec![0f32; PERIOD * 2];
        s.push(vec![1.0; PERIOD * 2].into_boxed_slice());
        s.take_into(&mut mix, Duration::ZERO);
        mix.fill(0.0);
        s.take_into(&mut mix, Duration::from_millis(1));
        assert_eq!((mix[0], s.late.load(Ordering::Relaxed)), (0.0, 1));
        s.push(vec![3.0; PERIOD * 2].into_boxed_slice());
        s.push(vec![4.0; PERIOD * 2].into_boxed_slice());
        s.take_into(&mut mix, Duration::ZERO);
        assert_eq!(mix[0], 3.0, "one period behind from then on");
        assert_eq!(lock(&s.queue).periods.len(), 1);
    }

    #[test]
    fn clipping_is_metered_before_clamping_without_changing_the_output() {
        let mut enabled = Meter::new(0, true);
        let mut stock = Meter::new(0, false);
        for mut mix in [[1.0, -1.0, 0.5, 0.0], [-1.25, 2.0, -4.375, 0.0], [1.01, 0.0, 0.0, 0.0]] {
            let mut reference = mix;
            enabled.finish_period(&mut mix);
            stock.finish_period(&mut reference);
            assert_eq!(mix, reference);
            assert!(mix.iter().all(|v| v.abs() <= 1.0));
        }
        enabled.since -= METER_EVERY;
        stock.since -= METER_EVERY;
        let line = enabled.line(&Device::null(), &[]).unwrap();
        assert!(line.contains("peak 1.0000"));
        assert!(line.contains("pre_clamp_peak=4.375000 clipped_samples=4/12 clipped_periods_10ms=2/3"), "{line}");
        assert!(!stock.line(&Device::null(), &[]).unwrap().contains("pre_clamp_peak"));
        enabled.finish_period(&mut [1.0, -1.0]);
        enabled.since -= METER_EVERY;
        let next = enabled.line(&Device::null(), &[]).unwrap();
        assert!(next.contains("pre_clamp_peak=1.000000 clipped_samples=0/2 clipped_periods_10ms=0/1"));
    }

    #[test]
    fn meter_line_reports_peak_and_rms() {
        let mut m = Meter::new(0, false);
        m.finish_period(&mut [0.5, -0.5, 0.5, -0.5]);
        m.since -= METER_EVERY;
        let line = m.line(&Device::null(), &[]).unwrap();
        assert!(
            line.contains("peak 0.5000 (-6.0 dBFS), rms 0.5000 (-6.0 dBFS)"),
            "{line}"
        );
        assert!(line.starts_with("nativ64: audio: "));
        assert!(m.line(&Device::null(), &[]).is_none());
    }
}
