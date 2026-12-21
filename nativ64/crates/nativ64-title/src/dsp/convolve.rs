//! The DSP's convolution, computed on the CPU.
//!
//! Ported from VIctory (GPL-3.0-or-later): `crates/victory-hle/src/modules/dsp/convolve.rs`
//! of VIctory-NVIDIA commit `eca45ac2` by Yve ("Audio DSP: compute mono convolutions, so TVs,
//! phone calls and reverb are heard"), read as foxhound carries it at `4349ab5`. The reading
//! of the response layout below is that commit's.
//!
//! The title hands over each impulse response already in the coprocessor's
//! layout. Read from the responses the retail title passes to `XDspActivate`
//! (every block below checked against its neighbours): blocks of 2048 floats, each
//! the unscaled 2048-point FFT of a 2048-sample window of the response that
//! starts one block (1024 samples) before that block's own 1024 samples
//! (window k covers samples (k-1)*1024 .. (k+1)*1024, zeros before 0). The
//! bins are interleaved re/im, 0 to 1023 in natural order; bin 0's imaginary
//! slot is 0 (the Nyquist bin is not kept). A last block that starts with
//! the word 0xFFFFACE1 holds the hardware's schedule and is not response data.
//!
//! With windows like that, an input block zero-padded to 2048 samples and
//! multiplied with window k gives, in the second half of the inverse FFT,
//! that block's part of the output k blocks later: each output block is the
//! second half of IFFT(sum over k of X[t-k] * H[k]) / 2048. How the hardware
//! scales its result is not known; `dsp::GAIN` makes up for it.

use super::BLOCK_SIZE as B;
use super::fft::{self as real, Spectrum};

const N: usize = real::FFT_SIZE;
const TRAILER: u32 = 0xFFFF_ACE1;

/// The original complex FFT, used to generate response fixtures and as the test oracle.
struct Fft {
    cos: Vec<f32>,
    sin: Vec<f32>,
    rev: Vec<u16>,
}

fn fft() -> &'static Fft {
    static FFT: std::sync::OnceLock<Fft> = std::sync::OnceLock::new();
    FFT.get_or_init(|| {
        let bits = N.trailing_zeros();
        let rev = (0..N)
            .map(|i| (i.reverse_bits() >> (usize::BITS - bits)) as u16)
            .collect();
        let (cos, sin) = (0..N / 2)
            .map(|k| {
                let a = -2.0 * std::f64::consts::PI * k as f64 / N as f64;
                (a.cos() as f32, a.sin() as f32)
            })
            .unzip();
        Fft { cos, sin, rev }
    })
}

impl Fft {
    /// In place; `inverse` flips the sign of the exponent and does not scale.
    fn run(&self, re: &mut [f32; N], im: &mut [f32; N], inverse: bool) {
        for i in 0..N {
            let j = self.rev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let sign = if inverse { -1.0 } else { 1.0 };
        let mut len = 2;
        while len <= N {
            let half = len / 2;
            let step = N / len;
            for start in (0..N).step_by(len) {
                for k in 0..half {
                    let (wr, wi) = (self.cos[k * step], sign * self.sin[k * step]);
                    let (a, b) = (start + k, start + k + half);
                    let (br, bi) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                    re[b] = re[a] - br;
                    im[b] = im[a] - bi;
                    re[a] += br;
                    im[a] += bi;
                }
            }
            len *= 2;
        }
    }
}

/// One mono convolution stream's state.
pub(super) struct Convolver {
    /// The response's windows: `parts` blocks of 1024 bins, split re/im.
    windows: Vec<Spectrum>,
    parts: usize,
    /// The last `parts` input spectra, a ring; `head` is the newest.
    ring: Vec<Spectrum>,
    head: usize,
    /// Input blocks in a row that were silent: once the ring holds only
    /// silence, the output is silence without any arithmetic.
    quiet: usize,
}

impl Convolver {
    /// `None` when the response is not in the layout described above.
    pub(super) fn new(ir: &[f32]) -> Option<Self> {
        if ir.is_empty() || !ir.len().is_multiple_of(N) {
            return None;
        }
        let mut blocks = ir.len() / N;
        if ir[(blocks - 1) * N].to_bits() == TRAILER {
            blocks -= 1;
        }
        // trailing windows of zeros add nothing
        while blocks > 0 && ir[(blocks - 1) * N..blocks * N].iter().all(|&v| v == 0.0) {
            blocks -= 1;
        }
        let parts = blocks.max(1);
        let mut windows = vec![Spectrum::ZERO; parts];
        for k in 0..blocks {
            let block = &ir[k * N..(k + 1) * N];
            for bin in 0..B {
                let (r, i) = (block[2 * bin], block[2 * bin + 1]);
                // a non-finite value is not response data; leave it out
                windows[k].re[bin] = if r.is_finite() { r } else { 0.0 };
                windows[k].im[bin] = if i.is_finite() { i } else { 0.0 };
            }
        }
        Some(Self {
            windows,
            parts,
            ring: vec![Spectrum::ZERO; parts],
            head: 0,
            quiet: usize::MAX,
        })
    }

    /// The windows of the response that are kept (at least 1).
    #[cfg(test)]
    fn parts(&self) -> usize {
        self.parts
    }

    /// One block: 1024 input samples in, 1024 output samples out, times `gain`.
    pub(super) fn process(&mut self, input: &[f32], output: &mut [f32], gain: f32) {
        let silent = input.iter().all(|&v| v == 0.0 || !v.is_finite());
        self.quiet = if silent {
            self.quiet.saturating_add(1)
        } else {
            0
        };
        self.head = (self.head + 1) % self.parts;
        if silent {
            self.ring[self.head] = Spectrum::ZERO;
            if self.quiet >= self.parts {
                output.fill(0.0);
                return;
            }
        }
        let plan = real::fft_plan();
        let mut buf = Spectrum::ZERO;
        if !silent {
            let block = input.try_into().expect("one mono block");
            real::pack_zero_padded_input(block, &mut buf, plan);
            real::fft1024::<false, true>(&mut buf, plan);
            real::r2c_unpack(&buf, &mut self.ring[self.head], plan);
        }
        for (k, h) in self.windows.iter().enumerate() {
            let x = &self.ring[(self.head + self.parts - k) % self.parts];
            for bin in 0..B {
                let re = x.re[bin] * h.re[bin] - x.im[bin] * h.im[bin];
                let im = x.re[bin] * h.im[bin] + x.im[bin] * h.re[bin];
                if k == 0 {
                    buf.re[bin] = re;
                    buf.im[bin] = im;
                } else {
                    buf.re[bin] += re;
                    buf.im[bin] += im;
                }
            }
        }
        real::c2r_pack(&mut buf, plan);
        real::bit_reverse_swap(&mut buf, plan);
        real::fft1024::<true, false>(&mut buf, plan);
        let scale = gain / N as f32;
        for (j, pair) in output.chunks_exact_mut(2).enumerate() {
            pair[0] = buf.re[B / 2 + j] * scale;
            pair[1] = buf.im[B / 2 + j] * scale;
        }
    }
}

/// Builds a response in the hardware layout from time-domain samples, as
/// the title's responses were found to be laid out. For tests: the title brings its own.
pub fn layout(ir: &[f32]) -> Vec<f32> {
    // one window more than the response has blocks: its first half holds the last block
    let blocks = ir.len().div_ceil(B) + 1;
    let mut out = vec![0f32; (blocks + 1) * N];
    for k in 0..blocks {
        let mut re = [0f32; N];
        let mut im = [0f32; N];
        for (i, r) in re.iter_mut().enumerate() {
            let t = (k * B + i) as isize - B as isize;
            if t >= 0 && (t as usize) < ir.len() {
                *r = ir[t as usize];
            }
        }
        fft().run(&mut re, &mut im, false);
        for bin in 0..B {
            out[k * N + 2 * bin] = re[bin];
            out[k * N + 2 * bin + 1] = if bin == 0 { 0.0 } else { im[bin] };
        }
    }
    out[blocks * N] = f32::from_bits(TRAILER);
    out
}

#[cfg(test)]
mod reference;

#[cfg(test)]
mod tests {
    use super::*;

    /// The convolution by its definition, O(n*m): `out[n] = sum of input[m] * ir[n - m]`.
    fn direct(input: &[f32], ir: &[f32]) -> Vec<f32> {
        (0..input.len())
            .map(|n| {
                (0..=n)
                    .filter(|&m| n - m < ir.len())
                    .map(|m| input[m] as f64 * ir[n - m] as f64)
                    .sum::<f64>() as f32
            })
            .collect()
    }

    fn run(c: &mut Convolver, input: &[f32], gain: f32) -> Vec<f32> {
        let mut got = vec![0f32; input.len()];
        for (i, o) in input.chunks(B).zip(got.chunks_mut(B)) {
            c.process(i, o, gain);
        }
        got
    }

    // From the source.
    #[test]
    fn matches_a_direct_convolution_across_blocks() {
        let ir: Vec<f32> = (0..2500)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 400.0 * (-(i as f32) / 900.0).exp())
            .collect();
        let mut c = Convolver::new(&layout(&ir)).unwrap();
        let input: Vec<f32> = (0..B * 5)
            .map(|i| ((i * 13 % 29) as f32 - 14.0) / 20.0)
            .collect();
        let mut got = vec![0f32; B * 5];
        for (i, o) in input.chunks(B).zip(got.chunks_mut(B)) {
            c.process(i, o, 1.0);
        }
        for n in 0..B * 5 {
            let want: f32 = (0..=n)
                .filter(|&m| n - m < ir.len())
                .map(|m| input[m] * ir[n - m])
                .sum();
            assert!(
                (got[n] - want).abs() < 2e-3,
                "sample {n}: {} vs {want}",
                got[n]
            );
        }
    }

    // From the source.
    #[test]
    fn a_silent_ring_gives_silence() {
        let mut c = Convolver::new(&layout(&[1.0, 0.5])).unwrap();
        let mut out = vec![1f32; B];
        for _ in 0..4 {
            c.process(&[0.0; B], &mut out, 1.0);
        }
        assert!(out.iter().all(|&v| v == 0.0));
    }

    /// Responses of lengths around the block size, against the definition, over enough
    /// blocks for the ring of input spectra to wrap.
    #[test]
    fn short_responses_match_the_definition() {
        for len in [1usize, 2, 3, 17, 1023, 1024, 1025, 2047, 2048, 2049, 3000] {
            let ir: Vec<f32> = (0..len)
                .map(|i| ((i * 7 + 3) % 11) as f32 / 11.0 - 0.45)
                .map(|v| v / (len as f32).sqrt())
                .collect();
            let mut c = Convolver::new(&layout(&ir)).unwrap();
            assert_eq!(c.parts(), len.div_ceil(B) + 1, "response of {len}");
            let input: Vec<f32> = (0..B * 7)
                .map(|i| ((i * 31 % 53) as f32 - 26.0) / 30.0)
                .collect();
            let got = run(&mut c, &input, 1.0);
            let want = direct(&input, &ir);
            for n in 0..input.len() {
                assert!(
                    (got[n] - want[n]).abs() < 2e-3,
                    "response of {len}, sample {n}: {} vs {}",
                    got[n],
                    want[n]
                );
            }
        }
    }

    /// An impulse in gives the response out, and a later impulse gives it again from there.
    #[test]
    fn an_impulse_gives_the_response() {
        let ir: Vec<f32> = (0..1500).map(|i| 0.9f32.powi(i / 10) * 0.5).collect();
        let mut c = Convolver::new(&layout(&ir)).unwrap();
        let mut input = vec![0f32; B * 6];
        input[5] = 1.0;
        input[B * 3 + 700] = -2.0;
        let got = run(&mut c, &input, 1.0);
        let want = direct(&input, &ir);
        for n in 0..input.len() {
            assert!(
                (got[n] - want[n]).abs() < 1e-3,
                "sample {n}: {} vs {}",
                got[n],
                want[n]
            );
        }
        assert!((got[5] - 0.5).abs() < 1e-3);
        assert!((got[B * 3 + 700] + 1.0).abs() < 1e-3);
    }

    #[test]
    fn the_gain_scales_the_block() {
        let ir = [0.0, 0.0, 0.5];
        let input: Vec<f32> = (0..B).map(|i| (i % 7) as f32 / 7.0).collect();
        let once = run(&mut Convolver::new(&layout(&ir)).unwrap(), &input, 1.0);
        let twice = run(&mut Convolver::new(&layout(&ir)).unwrap(), &input, 2.0);
        for n in 2..B {
            assert!((once[n] - input[n - 2] * 0.5).abs() < 1e-4, "sample {n}");
            assert!((twice[n] - 2.0 * once[n]).abs() < 1e-6, "sample {n}");
        }
    }

    /// Sound, then silence: the tail of the response still comes out, then exact zeros.
    #[test]
    fn the_tail_plays_out_before_the_silence() {
        let ir: Vec<f32> = (0..1800)
            .map(|i| if i % 600 == 0 { 0.5 } else { 0.0 })
            .collect();
        let mut c = Convolver::new(&layout(&ir)).unwrap();
        let mut input = vec![0f32; B * 6];
        for (i, v) in input[..B].iter_mut().enumerate() {
            *v = ((i % 9) as f32 - 4.0) / 8.0;
        }
        let got = run(&mut c, &input, 1.0);
        let want = direct(&input, &ir);
        for n in 0..input.len() {
            assert!((got[n] - want[n]).abs() < 1e-3, "sample {n}");
        }
        // the response ends 1800 samples after the input's last sample
        assert!(got[B..B * 2].iter().any(|&v| v.abs() > 0.05));
        assert!(got[B * 4..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn responses_in_another_layout_are_not_taken() {
        assert!(Convolver::new(&[]).is_none());
        assert!(Convolver::new(&[0.5; 100]).is_none());
        assert!(Convolver::new(&[0.5; N + 1]).is_none());
        // Only the schedule block, or only zeros: one empty window, silence out.
        let mut only_trailer = vec![0f32; N];
        only_trailer[0] = f32::from_bits(TRAILER);
        for ir in [only_trailer, vec![0f32; 3 * N]] {
            let mut c = Convolver::new(&ir).unwrap();
            assert_eq!(c.parts(), 1);
            let mut out = vec![1f32; B];
            c.process(&[0.5; B], &mut out, 1.0);
            assert!(out.iter().all(|&v| v == 0.0));
        }
    }

    #[test]
    fn values_that_are_not_finite_are_left_out() {
        let mut ir = layout(&[0.5]);
        ir[6] = f32::NAN;
        ir[9] = f32::INFINITY;
        let mut c = Convolver::new(&ir).unwrap();
        let mut input = vec![0.25f32; B];
        input[3] = f32::NAN;
        input[4] = f32::NEG_INFINITY;
        let mut out = vec![0f32; B];
        c.process(&input, &mut out, 1.0);
        assert!(out.iter().all(|v| v.is_finite()));
    }
}
