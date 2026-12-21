//! The `XDsp` calls in a build that installs no processor (a plain nativ64): the title still
//! gets a status block and a stream from an activation, every command completes with its
//! ticket, and the output block is zeros, so the title hears silence from the stream and reads
//! nothing that was not written. A test binary of its own: the unit tests install a stand-in
//! processor for their process.

use std::ffi::c_void;
use std::ptr::{null, null_mut};
use std::sync::atomic::Ordering;

use nativ64::chad::{
    Command, Description, Status, XDspActivate, XDspConnectWithMaximumStreamLimit, XDspDeactivate,
    XDspDisconnect, XDspSubmitCommand,
};

const S_OK: i32 = 0;
const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;

#[test]
fn without_a_processor_every_call_is_answered_and_the_output_is_silence() {
    std::env::remove_var("NATIV64_DSP");
    assert!(nativ64::chad::enabled());
    unsafe {
        let mut memory = vec![0u8; 0x1_0000];
        let mut dsp = null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                memory.as_mut_ptr() as usize,
                memory.len() as u32,
                24,
                0x80,
                1,
                &mut dsp
            ),
            S_OK
        );
        // The stream the title is known to open: a mono convolution of 1024-frame blocks.
        let response = vec![0.25f32; 2 * 2048];
        let description = Description {
            kind: 1,
            options: 0,
            frames: 0x400,
            channels: 1,
            response_floats: response.len() as u32,
            response: response.as_ptr(),
        };
        let (mut status, mut stream): (*const Status, *mut c_void) = (null(), null_mut());
        assert_eq!(
            XDspActivate(dsp, &description, &mut status, &mut stream),
            S_OK
        );
        assert!(!status.is_null() && !stream.is_null());
        let read = || {
            let s = &*status;
            (
                s.submitted.load(Ordering::Acquire),
                s.completed.load(Ordering::Acquire),
                s.reserved.load(Ordering::Acquire),
                s.result.load(Ordering::Acquire),
            )
        };
        assert_eq!(read(), (0, 0, 0, S_OK));

        let input: Vec<f32> = (0..0x400).map(|i| (i % 5) as f32 / 5.0).collect();
        let mut output = vec![1f32; 0x400 + 1];
        let command = Command {
            scale: [1.0, 1.0],
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            reserved: 0,
        };
        for n in 1..=3u32 {
            output.fill(1.0);
            let mut ticket = 0u32;
            assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
            assert_eq!(ticket, n);
            assert_eq!(read(), (n, n, 0, S_OK));
            assert!(output[..0x400].iter().all(|&o| o == 0.0));
            assert_eq!(output[0x400], 1.0);
        }
        let c = nativ64::chad::counters();
        assert_eq!(
            (c.activated, c.commands, c.computed, c.silent, c.active),
            (1, 3, 0, 3, 1)
        );

        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(
            XDspSubmitCommand(stream, &command, null_mut()),
            E_INVALIDARG
        );
        assert_eq!(XDspDisconnect(dsp), S_OK);
        assert_eq!(nativ64::chad::counters().active, 0);
    }
}
