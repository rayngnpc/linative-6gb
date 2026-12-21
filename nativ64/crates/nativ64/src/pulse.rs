//! A playback stream on the host's sound server through `libpulse` (PulseAudio's protocol,
//! which PipeWire's pulse layer serves), opened at run time. Stereo float32 at 48 kHz on the
//! default sink (`PULSE_SINK` and the server's own routing decide which one).
//!
//! The threaded main loop runs the protocol; this side waits for room with a condition variable
//! that the server's write requests notify (with a short timeout, so a server that stops asking
//! is noticed), writes one period at a time, and counts underflows. No state callbacks: states
//! are polled while opening, with a deadline, so a server that never answers cannot hold the
//! caller.

use crate::hostlib::{host_fn, Lib};
use std::ffi::{c_char, c_int, c_void, CStr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

type P = *mut c_void;

#[repr(C)]
struct SampleSpec {
    format: c_int,
    rate: u32,
    channels: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BufferAttr {
    pub maxlength: u32,
    pub tlength: u32,
    pub prebuf: u32,
    pub minreq: u32,
    pub fragsize: u32,
}

const PA_SAMPLE_FLOAT32LE: c_int = 5;
const PA_CONTEXT_NOAUTOSPAWN: u32 = 1;
const PA_CONTEXT_READY: c_int = 4;
const PA_CONTEXT_FAILED: c_int = 5;
const PA_STREAM_READY: c_int = 2;
const PA_STREAM_INTERPOLATE_TIMING: u32 = 0x2;
const PA_STREAM_AUTO_TIMING_UPDATE: u32 = 0x8;
const PA_STREAM_ADJUST_LATENCY: u32 = 0x2000;
const PA_SEEK_RELATIVE: c_int = 0;

type NotifyCb = unsafe extern "C" fn(P, P);
type RequestCb = unsafe extern "C" fn(P, usize, P);

#[derive(Clone, Copy)]
struct Api {
    ml_new: unsafe extern "C" fn() -> P,
    ml_get_api: unsafe extern "C" fn(P) -> P,
    ml_start: unsafe extern "C" fn(P) -> c_int,
    ml_stop: unsafe extern "C" fn(P),
    ml_free: unsafe extern "C" fn(P),
    ml_lock: unsafe extern "C" fn(P),
    ml_unlock: unsafe extern "C" fn(P),
    ctx_new: unsafe extern "C" fn(P, *const c_char) -> P,
    ctx_connect: unsafe extern "C" fn(P, *const c_char, u32, *const c_void) -> c_int,
    ctx_state: unsafe extern "C" fn(P) -> c_int,
    ctx_errno: unsafe extern "C" fn(P) -> c_int,
    ctx_disconnect: unsafe extern "C" fn(P),
    ctx_unref: unsafe extern "C" fn(P),
    strerror: unsafe extern "C" fn(c_int) -> *const c_char,
    st_new: unsafe extern "C" fn(P, *const c_char, *const SampleSpec, *const c_void) -> P,
    st_connect: unsafe extern "C" fn(P, *const c_char, *const BufferAttr, u32, P, P) -> c_int,
    st_state: unsafe extern "C" fn(P) -> c_int,
    st_writable: unsafe extern "C" fn(P) -> usize,
    st_write: unsafe extern "C" fn(P, *const c_void, usize, P, i64, c_int) -> c_int,
    st_set_write_cb: unsafe extern "C" fn(P, Option<RequestCb>, P),
    st_set_underflow_cb: unsafe extern "C" fn(P, Option<NotifyCb>, P),
    st_latency: unsafe extern "C" fn(P, *mut u64, *mut c_int) -> c_int,
    st_buffer_attr: unsafe extern "C" fn(P) -> *const BufferAttr,
    st_disconnect: unsafe extern "C" fn(P) -> c_int,
    st_unref: unsafe extern "C" fn(P),
}

impl Api {
    fn load() -> Result<Api, String> {
        let l = Lib::open(&["libpulse.so.0", "libpulse.so"])?;
        Ok(Api {
            ml_new: host_fn!(l, "pa_threaded_mainloop_new"),
            ml_get_api: host_fn!(l, "pa_threaded_mainloop_get_api"),
            ml_start: host_fn!(l, "pa_threaded_mainloop_start"),
            ml_stop: host_fn!(l, "pa_threaded_mainloop_stop"),
            ml_free: host_fn!(l, "pa_threaded_mainloop_free"),
            ml_lock: host_fn!(l, "pa_threaded_mainloop_lock"),
            ml_unlock: host_fn!(l, "pa_threaded_mainloop_unlock"),
            ctx_new: host_fn!(l, "pa_context_new"),
            ctx_connect: host_fn!(l, "pa_context_connect"),
            ctx_state: host_fn!(l, "pa_context_get_state"),
            ctx_errno: host_fn!(l, "pa_context_errno"),
            ctx_disconnect: host_fn!(l, "pa_context_disconnect"),
            ctx_unref: host_fn!(l, "pa_context_unref"),
            strerror: host_fn!(l, "pa_strerror"),
            st_new: host_fn!(l, "pa_stream_new"),
            st_connect: host_fn!(l, "pa_stream_connect_playback"),
            st_state: host_fn!(l, "pa_stream_get_state"),
            st_writable: host_fn!(l, "pa_stream_writable_size"),
            st_write: host_fn!(l, "pa_stream_write"),
            st_set_write_cb: host_fn!(l, "pa_stream_set_write_callback"),
            st_set_underflow_cb: host_fn!(l, "pa_stream_set_underflow_callback"),
            st_latency: host_fn!(l, "pa_stream_get_latency"),
            st_buffer_attr: host_fn!(l, "pa_stream_get_buffer_attr"),
            st_disconnect: host_fn!(l, "pa_stream_disconnect"),
            st_unref: host_fn!(l, "pa_stream_unref"),
        })
    }
}

/// What the main loop's callbacks touch; boxed so its address is stable.
struct Shared {
    /// Bumped by every write request.
    requests: Mutex<u64>,
    wake: Condvar,
    underflows: AtomicU64,
}

unsafe extern "C" fn on_request(_s: P, _n: usize, user: P) {
    // SAFETY: `user` is the stream's boxed `Shared`, alive until the stream is unref'd.
    let sh = &*(user as *const Shared);
    *sh.requests.lock().unwrap_or_else(|e| e.into_inner()) += 1;
    sh.wake.notify_all();
}

unsafe extern "C" fn on_underflow(_s: P, user: P) {
    // SAFETY: as above.
    let sh = &*(user as *const Shared);
    sh.underflows.fetch_add(1, Ordering::Relaxed);
}

/// An open playback stream.
pub struct Playback {
    api: Api,
    ml: P,
    ctx: P,
    stream: P,
    shared: Box<Shared>,
    /// The buffer the server granted.
    pub attr: BufferAttr,
}

// SAFETY: every libpulse call below holds the threaded main loop's lock; the pointers are only
// used by the thread that owns the `Playback`.
unsafe impl Send for Playback {}

const BYTES_PER_FRAME: u32 = 8;

impl Playback {
    /// Connects and opens a stream of `target_ms` total latency, `period_frames` per request.
    /// Gives up after `deadline` (the server not answering counts as absent).
    pub fn open(
        target_ms: u32,
        period_frames: u32,
        deadline: Duration,
    ) -> Result<Playback, String> {
        let api = Api::load()?;
        // SAFETY: libpulse calls with the arguments their prototypes take; the main loop lock
        // is held around every call made once the loop runs.
        unsafe {
            let ml = (api.ml_new)();
            if ml.is_null() {
                return Err("pa_threaded_mainloop_new failed".into());
            }
            let ctx = (api.ctx_new)((api.ml_get_api)(ml), c"nativ64".as_ptr());
            if ctx.is_null() {
                (api.ml_free)(ml);
                return Err("pa_context_new failed".into());
            }
            let mut p = Playback {
                api,
                ml,
                ctx,
                stream: std::ptr::null_mut(),
                shared: Box::new(Shared {
                    requests: Mutex::new(0),
                    wake: Condvar::new(),
                    underflows: AtomicU64::new(0),
                }),
                attr: BufferAttr {
                    maxlength: 0,
                    tlength: 0,
                    prebuf: 0,
                    minreq: 0,
                    fragsize: 0,
                },
            };
            if (p.api.ctx_connect)(
                ctx,
                std::ptr::null(),
                PA_CONTEXT_NOAUTOSPAWN,
                std::ptr::null(),
            ) < 0
            {
                return Err(format!("connect: {}", p.context_error()));
            }
            if (p.api.ml_start)(ml) < 0 {
                return Err("pa_threaded_mainloop_start failed".into());
            }
            let until = Instant::now() + deadline;
            loop {
                let s = p.locked(|a, p| (a.ctx_state)(p.ctx));
                if s == PA_CONTEXT_READY {
                    break;
                }
                if s >= PA_CONTEXT_FAILED {
                    return Err(format!("connect: {}", p.locked(|_, p| p.context_error())));
                }
                if Instant::now() > until {
                    return Err("the sound server did not answer".into());
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            let spec = SampleSpec {
                format: PA_SAMPLE_FLOAT32LE,
                rate: 48_000,
                channels: 2,
            };
            let want = BufferAttr {
                maxlength: u32::MAX,
                tlength: target_ms * 48 * BYTES_PER_FRAME,
                prebuf: u32::MAX,
                minreq: period_frames * BYTES_PER_FRAME,
                fragsize: u32::MAX,
            };
            let user = &*p.shared as *const Shared as P;
            let r = p.locked(|a, p| {
                let st = (a.st_new)(p.ctx, c"title".as_ptr(), &spec, std::ptr::null());
                if st.is_null() {
                    return -1;
                }
                p.stream = st;
                (a.st_set_write_cb)(st, Some(on_request), user);
                (a.st_set_underflow_cb)(st, Some(on_underflow), user);
                let flags = PA_STREAM_ADJUST_LATENCY
                    | PA_STREAM_INTERPOLATE_TIMING
                    | PA_STREAM_AUTO_TIMING_UPDATE;
                (a.st_connect)(
                    st,
                    std::ptr::null(),
                    &want,
                    flags,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            });
            if r < 0 {
                return Err(format!("stream: {}", p.locked(|_, p| p.context_error())));
            }
            loop {
                let s = p.locked(|a, p| (a.st_state)(p.stream));
                if s == PA_STREAM_READY {
                    break;
                }
                if s > PA_STREAM_READY {
                    return Err(format!("stream: {}", p.locked(|_, p| p.context_error())));
                }
                if Instant::now() > until {
                    return Err("the sound server did not open the stream".into());
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            p.attr = p.locked(|a, p| {
                let b = (a.st_buffer_attr)(p.stream);
                if b.is_null() {
                    want
                } else {
                    *b
                }
            });
            Ok(p)
        }
    }

    /// Runs `f` with the main loop locked.
    fn locked<R>(&mut self, f: impl FnOnce(&Api, &mut Playback) -> R) -> R {
        // SAFETY: a live main loop; lock and unlock pair up.
        unsafe { (self.api.ml_lock)(self.ml) };
        // The table is plain function pointers: a copy lends `self` mutably.
        let api = self.api;
        let r = f(&api, self);
        unsafe { (self.api.ml_unlock)(self.ml) };
        r
    }

    fn context_error(&self) -> String {
        // SAFETY: a live context; pa_strerror returns a static string.
        unsafe {
            let e = (self.api.strerror)((self.api.ctx_errno)(self.ctx));
            if e.is_null() {
                "unknown error".into()
            } else {
                CStr::from_ptr(e).to_string_lossy().into_owned()
            }
        }
    }

    /// Waits until `bytes` can be written. Err when the stream failed or the server asked for
    /// nothing for `stall`.
    pub fn wait_room(&mut self, bytes: usize, stall: Duration) -> Result<(), String> {
        let since = Instant::now();
        loop {
            let seen = *self
                .shared
                .requests
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let (state, room) =
                self.locked(|a, p| unsafe { ((a.st_state)(p.stream), (a.st_writable)(p.stream)) });
            if state != PA_STREAM_READY {
                return Err(format!(
                    "stream state {state}: {}",
                    self.locked(|_, p| p.context_error())
                ));
            }
            if room >= bytes {
                return Ok(());
            }
            if since.elapsed() > stall {
                return Err(format!(
                    "the sound server asked for no data for {} ms",
                    stall.as_millis()
                ));
            }
            let g = self
                .shared
                .requests
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if *g == seen {
                let _ = self.shared.wake.wait_timeout(g, Duration::from_millis(5));
            }
        }
    }

    /// Queues interleaved stereo samples (copied).
    pub fn write(&mut self, samples: &[f32]) -> Result<(), String> {
        let r = self.locked(|a, p| unsafe {
            (a.st_write)(
                p.stream,
                samples.as_ptr().cast(),
                std::mem::size_of_val(samples),
                std::ptr::null_mut(),
                0,
                PA_SEEK_RELATIVE,
            )
        });
        if r < 0 {
            Err(format!("write: {}", self.locked(|_, p| p.context_error())))
        } else {
            Ok(())
        }
    }

    pub fn underflows(&self) -> u64 {
        self.shared.underflows.load(Ordering::Relaxed)
    }

    /// Total playback latency (queued here and in the sink) as the server last reported it.
    pub fn latency(&mut self) -> Option<Duration> {
        let (mut us, mut neg) = (0u64, 0);
        let r = self.locked(|a, p| unsafe { (a.st_latency)(p.stream, &mut us, &mut neg) });
        (r >= 0).then(|| {
            if neg != 0 {
                Duration::ZERO
            } else {
                Duration::from_micros(us)
            }
        })
    }
}

impl Drop for Playback {
    fn drop(&mut self) {
        // SAFETY: tear down in the documented order: stream and context under the lock, then
        // stop the loop (never from its own thread) and free it.
        unsafe {
            (self.api.ml_lock)(self.ml);
            if !self.stream.is_null() {
                (self.api.st_set_write_cb)(self.stream, None, std::ptr::null_mut());
                (self.api.st_set_underflow_cb)(self.stream, None, std::ptr::null_mut());
                (self.api.st_disconnect)(self.stream);
                (self.api.st_unref)(self.stream);
            }
            (self.api.ctx_disconnect)(self.ctx);
            (self.api.ctx_unref)(self.ctx);
            (self.api.ml_unlock)(self.ml);
            (self.api.ml_stop)(self.ml);
            (self.api.ml_free)(self.ml);
        }
    }
}
