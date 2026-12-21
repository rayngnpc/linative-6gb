//! What the console DSP's streams compute, behind nativ64's `XDsp` calls (`nativ64::chad`).
//! nativ64 keeps the calls, the status blocks and the commands; a stream's blocks are computed
//! here. Installed by [`crate::install`]; a plain nativ64 build has no processor and answers
//! every stream with silence.
//!
//! Ported from VIctory (GPL-3.0-or-later), `crates/victory-hle/src/modules/dsp.rs` and
//! `dsp/convolve.rs`:
//!
//! - VIctory-NVIDIA commit `eca45ac2` by Yve, "Audio DSP: compute mono convolutions, so TVs,
//!   phone calls and reverb are heard", read as foxhound carries it at `4349ab5`: the
//!   convolution ([`convolve`]), which streams are computed, the gain and the two switches.
//! - VIctory-NVIDIA commit `03183b82` by James, "fix(dsp): ramp convolution output from
//!   beginScale to endScale": the ramp across a block.
//!
//! Mono convolutions of 1024-frame blocks, the only kind the title has been
//! seen to use, are computed: reverb, and the speakers in the world (TVs, phone calls),
//! whose sound goes through the DSP alone. `NATIV64_VKX_DSP_CONVOLVE=0` turns that off.
// shortcut: stereo and 512-frame convolutions and the other block transforms
// are not computed; nativ64 answers them with zeros.

use nativ64::chad::{Processor, Processors, Shape, KIND_CONVOLUTION};

mod convolve;
mod fft;

const BLOCK_SIZE: usize = 1024;

pub use convolve::layout;

/// Whether mono convolutions are computed (`NATIV64_VKX_DSP_CONVOLVE=0`: not).
fn convolve_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("NATIV64_VKX_DSP_CONVOLVE").is_none_or(|v| v != "0"))
}

/// What the computed convolutions are scaled by: `NATIV64_VKX_DSP_GAIN`, else 2.
/// The hardware's own scaling is not known. With the textbook 1/2048 of the
/// inverse FFT, TVs and phone calls sounded quiet next to the rest of the
/// mix; twice that sounded right by ear.
const GAIN: f32 = 2.0;

pub fn gain() -> f32 {
    static GAIN_SET: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *GAIN_SET.get_or_init(|| {
        std::env::var("NATIV64_VKX_DSP_GAIN")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(GAIN)
    })
}

/// `XDspCommand`'s scales: frame `i` of the block is multiplied by
/// `begin + i * (end - begin) / frames` (both 1.0: unchanged).
fn ramp(output: &mut [f32], frames: u32, channels: u32, [begin, end]: [f32; 2]) {
    if (begin, end) == (1.0, 1.0) || frames == 0 {
        return;
    }
    let step = (end - begin) / frames as f32;
    let channels = channels.max(1) as usize;
    for (i, frame) in output.chunks_mut(channels).enumerate() {
        let scale = begin + i as f32 * step;
        frame.iter_mut().for_each(|s| *s *= scale);
    }
}

/// A mono convolution stream.
struct Mono {
    convolver: convolve::Convolver,
    shape: Shape,
}

impl Processor for Mono {
    fn process(&mut self, input: &[f32], output: &mut [f32], scale: [f32; 2]) {
        self.convolver.process(input, output, gain());
        ramp(output, self.shape.frames, self.shape.channels, scale);
    }
}

struct Victory;

impl Processors for Victory {
    fn name(&self) -> &'static str {
        "VIctory's convolution"
    }

    fn open(&self, shape: Shape, response: &[f32]) -> Result<Box<dyn Processor>, &'static str> {
        if shape.kind != KIND_CONVOLUTION {
            return Err("only convolutions are computed");
        }
        if shape.channels != 1 {
            return Err("stereo convolutions are not computed");
        }
        if shape.frames != BLOCK_SIZE as u32 {
            return Err("only 1024-frame blocks are computed");
        }
        if response.is_empty() {
            return Err("no response");
        }
        let convolver = convolve::Convolver::new(response)
            .ok_or("the response is not blocks of 2048 floats")?;
        Ok(Box::new(Mono { convolver, shape }))
    }
}

static VICTORY: Victory = Victory;

/// Hands nativ64 the convolution (once; later calls do nothing).
pub fn install() {
    if !nativ64::chad::enabled() {
        return;
    }
    if !convolve_on() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            eprintln!(
                "nativ64: audio: dsp: NATIV64_VKX_DSP_CONVOLVE=0: convolutions are not computed, \
                 DSP streams answer with silence"
            )
        });
        return;
    }
    if nativ64::chad::set_processors(&VICTORY) {
        eprintln!(
            "nativ64: audio: dsp: VIctory's convolution installed for mono 1024-frame streams \
             (gain {})",
            gain()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(kind: u32, options: u32, frames: u32, channels: u32) -> Shape {
        Shape {
            kind,
            options,
            frames,
            channels,
        }
    }

    #[test]
    fn only_mono_1024_frame_convolutions_are_opened() {
        let response = layout(&[0.5, 0.25]);
        assert!(VICTORY.open(shape(1, 0, 0x400, 1), &response).is_ok());
        assert!(VICTORY.open(shape(1, 2, 0x400, 2), &response).is_err());
        assert!(VICTORY.open(shape(1, 0, 0x200, 1), &response).is_err());
        assert!(VICTORY.open(shape(2, 0, 0x400, 1), &response).is_err());
        assert!(VICTORY.open(shape(1, 0, 0x400, 1), &[]).is_err());
        assert!(VICTORY
            .open(shape(1, 0, 0x400, 1), &response[..100])
            .is_err());
    }

    #[test]
    fn the_ramp_goes_from_the_first_scale_to_the_second() {
        let mut block = vec![2f32; 0x400];
        ramp(&mut block, 0x400, 1, [1.0, 1.0]);
        assert!(block.iter().all(|&v| v == 2.0));
        ramp(&mut block, 0x400, 1, [1.0, 0.0]);
        for (i, v) in block.iter().enumerate() {
            assert_eq!(*v, 2.0 * (1.0 - i as f32 / 1024.0), "frame {i}");
        }
        let mut block = vec![1f32; 0x400];
        ramp(&mut block, 0x400, 1, [0.5, 0.5]);
        assert!(block.iter().all(|&v| v == 0.5));
        // Both samples of a stereo frame get the frame's scale.
        let mut stereo = vec![1f32; 8];
        ramp(&mut stereo, 4, 2, [0.0, 1.0]);
        assert_eq!(stereo, [0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75]);
    }

    /// A stream through the processor: the convolution times the gain, ramped.
    #[test]
    fn a_stream_convolves_scales_and_ramps() {
        // a response of one sample, 0.5, two samples late
        let mut p = VICTORY
            .open(shape(1, 0, 0x400, 1), &layout(&[0.0, 0.0, 0.5]))
            .unwrap_or_else(|why| panic!("{why}"));
        let input: Vec<f32> = (0..0x400).map(|i| (i % 7) as f32 / 7.0).collect();
        let mut output = vec![0f32; 0x400];
        p.process(&input, &mut output, [1.0, 1.0]);
        for n in 2..0x400 {
            let want = input[n - 2] * 0.5 * gain();
            assert!(
                (output[n] - want).abs() < 1e-4,
                "sample {n}: {} vs {want}",
                output[n]
            );
        }
        // A scale from 1.0 down to 0.0 across the next block.
        p.process(&input, &mut output, [1.0, 0.0]);
        for n in 0..0x400 {
            let earlier = if n < 2 {
                input[0x400 - 2 + n]
            } else {
                input[n - 2]
            };
            let want = earlier * 0.5 * gain() * (1.0 - n as f32 / 0x400 as f32);
            // The FFT leaves noise of about 1e-4 across the block boundary.
            assert!(
                (output[n] - want).abs() < 1e-3,
                "sample {n}: {} vs {want}",
                output[n]
            );
        }
    }
}
