//! `NATIV64_DSP=0`: the `XDsp` calls are the stubs they were before streams were run. Activate,
//! submit and deactivate accept a live connection handle and nothing else, and write nothing:
//! no status block, no stream, no ticket, no output. The switch is read once per process, so
//! this is a test binary of its own with one test.

use std::ffi::c_void;
use std::ptr::null_mut;

use nativ64::chad::{
    Command, Description, Status, XDspActivate, XDspConnectWithMaximumStreamLimit, XDspDeactivate,
    XDspDisconnect, XDspSubmitCommand,
};

const S_OK: i32 = 0;
const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;

#[test]
fn the_calls_are_the_stubs_they_were() {
    // SAFETY (of `set_var`): this test binary has one test and sets it before any thread.
    std::env::set_var("NATIV64_DSP", "0");
    assert!(!nativ64::chad::enabled());
    unsafe {
        let mut h = null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(0, 0, 0, 0x80, 1, &mut h),
            S_OK
        );
        assert!(!h.is_null());
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(0, 0, 0, 1, 0, null_mut()),
            E_INVALIDARG
        );

        // What a title passes with the real argument lists. None of it is read or written.
        let response = [0.5f32; 8];
        let description = Description {
            kind: 1,
            options: 0,
            frames: 0x400,
            channels: 1,
            response_floats: 8,
            response: response.as_ptr(),
        };
        let mut status = 1usize as *const Status;
        let mut stream = 2usize as *mut c_void;
        assert_eq!(
            XDspActivate(h, &description, &mut status, &mut stream),
            S_OK
        );
        assert_eq!((status as usize, stream as usize), (1, 2));
        // Also with nothing after the handle, and with a description the console refuses.
        assert_eq!(
            XDspActivate(h, std::ptr::null(), null_mut(), null_mut()),
            S_OK
        );
        let refused = Description {
            frames: 7,
            ..description
        };
        assert_eq!(XDspActivate(h, &refused, &mut status, &mut stream), S_OK);
        assert_eq!((status as usize, stream as usize), (1, 2));

        let input = [0.5f32; 0x400];
        let mut output = [1f32; 0x400];
        let command = Command {
            scale: [1.0, 1.0],
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            reserved: 0,
        };
        let mut ticket = 77u32;
        // The connection handle is accepted, as it was; twice, as the old test did.
        assert_eq!(XDspSubmitCommand(h, &command, &mut ticket), S_OK);
        assert_eq!(XDspSubmitCommand(h, std::ptr::null(), null_mut()), S_OK);
        assert_eq!(ticket, 77);
        assert!(output.iter().all(|&o| o == 1.0));
        assert_eq!(XDspDeactivate(h), S_OK);

        // Null and unknown handles are refused by all four.
        let mut local = 0u64;
        let bogus = (&mut local as *mut u64).cast::<c_void>();
        for bad in [null_mut(), bogus, stream] {
            assert_eq!(
                XDspActivate(bad, &description, &mut status, &mut stream),
                E_INVALIDARG
            );
            assert_eq!(XDspSubmitCommand(bad, &command, &mut ticket), E_INVALIDARG);
            assert_eq!(XDspDeactivate(bad), E_INVALIDARG);
            assert_eq!(XDspDisconnect(bad), E_INVALIDARG);
        }
        assert_eq!((status as usize, ticket), (1, 77));
        assert!(output.iter().all(|&o| o == 1.0));

        // A disconnected handle is refused.
        assert_eq!(XDspDisconnect(h), S_OK);
        assert_eq!(
            XDspActivate(h, &description, &mut status, &mut stream),
            E_INVALIDARG
        );
        assert_eq!(XDspSubmitCommand(h, &command, &mut ticket), E_INVALIDARG);
        assert_eq!(XDspDeactivate(h), E_INVALIDARG);
        assert_eq!(XDspDisconnect(h), E_INVALIDARG);

        // Nothing was counted as a stream or a command.
        let c = nativ64::chad::counters();
        assert_eq!((c.activated, c.commands, c.active), (0, 0, 0));
    }
}
