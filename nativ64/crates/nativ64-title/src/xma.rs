//! The XMA decoder behind nativ64's SHAPE XMA contexts (`nativ64::shape_xma`): larp's
//! `crate::formats::xma` (a WMA Pro frame decoder after FFmpeg's, GPL-3.0-or-later) does the
//! packet framing and the frames; nativ64 drives the contexts and their rings. Installed by
//! [`crate::install`]; a plain nativ64 build has no codec and leaves XMA voices silent.

use nativ64::shape_xma::{Codec, Decoder, Frame};
use crate::formats::xma;

struct LarpXma;

impl Codec for LarpXma {
    fn first_frame_bit(&self, input: &[u8]) -> Option<usize> {
        xma::packet(input, 0).map(|p| p.first_frame_bit as usize)
    }

    fn read_frame(&self, input: &[u8], at: usize) -> Option<Frame> {
        xma::read_frame(input, at).map(|f| Frame {
            data: f.data,
            bits: f.bits,
            start: f.start,
            next: f.next,
        })
    }

    fn decoder(&self, channels: usize, rate: u32) -> Box<dyn Decoder> {
        Box::new(FrameDecoder(xma::Decoder::new(channels, rate)))
    }
}

struct FrameDecoder(xma::Decoder);

impl Decoder for FrameDecoder {
    fn decode(&mut self, frame: &Frame, out: &mut Vec<i16>) -> bool {
        self.0.decode(&frame.data, frame.bits, out).is_ok()
    }

    fn flush(&mut self, out: &mut Vec<i16>) {
        self.0.flush(out);
    }
}

static CODEC: LarpXma = LarpXma;

/// Hands nativ64 the decoder (once; later calls do nothing).
pub fn install() {
    if nativ64::shape_xma::set_codec(&CODEC) {
        eprintln!("nativ64: audio: xma: larp's decoder installed for SHAPE XMA contexts");
    }
}
