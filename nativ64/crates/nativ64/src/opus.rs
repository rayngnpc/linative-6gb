//! Opus decoding with the host's `libopus` (the reference decoder), opened at run time. Without
//! it `Decoder::new` fails and the caller keeps its fallback.

use crate::hostlib::{host_fn, Lib};
use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

/// The longest Opus packet: 120 ms at 48 kHz.
pub const MAX_FRAMES: usize = 5760;

struct Api {
    create: unsafe extern "C" fn(i32, c_int, *mut c_int) -> *mut c_void,
    decode_float:
        unsafe extern "C" fn(*mut c_void, *const u8, i32, *mut f32, c_int, c_int) -> c_int,
    destroy: unsafe extern "C" fn(*mut c_void),
}

fn api() -> Result<&'static Api, &'static str> {
    static API: OnceLock<Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| {
        let l = Lib::open(&["libopus.so.0", "libopus.so"])?;
        Ok(Api {
            create: host_fn!(l, "opus_decoder_create"),
            decode_float: host_fn!(l, "opus_decode_float"),
            destroy: host_fn!(l, "opus_decoder_destroy"),
        })
    })
    .as_ref()
    .map_err(|e| e.as_str())
}

/// One 48 kHz decoder of one or two channels.
pub struct Decoder {
    st: *mut c_void,
    channels: usize,
}

// SAFETY: an OpusDecoder is plain memory; it is used by one thread at a time (`&mut self`).
unsafe impl Send for Decoder {}

impl Decoder {
    pub fn new(channels: usize) -> Result<Decoder, String> {
        let a = api()?;
        let mut err = 0;
        // SAFETY: a valid rate and channel count; `err` receives the status.
        let st = unsafe { (a.create)(48_000, channels as c_int, &mut err) };
        if st.is_null() || err != 0 {
            return Err(format!("opus_decoder_create: error {err}"));
        }
        Ok(Decoder { st, channels })
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Decodes `packet` into `out` (interleaved, room for `MAX_FRAMES` frames); frames per
    /// channel, or libopus's error code.
    pub fn decode(&mut self, packet: &[u8], out: &mut [f32]) -> Result<usize, i32> {
        let frames = (out.len() / self.channels).min(MAX_FRAMES);
        let a = api().map_err(|_| -1)?;
        // SAFETY: `out` holds `frames * channels` samples; the packet is read only.
        let n = unsafe {
            (a.decode_float)(
                self.st,
                packet.as_ptr(),
                packet.len() as i32,
                out.as_mut_ptr(),
                frames as c_int,
                0,
            )
        };
        if n < 0 {
            Err(n)
        } else {
            Ok(n as usize)
        }
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        if let Ok(a) = api() {
            // SAFETY: made by opus_decoder_create, destroyed once.
            unsafe { (a.destroy)(self.st) };
        }
    }
}
