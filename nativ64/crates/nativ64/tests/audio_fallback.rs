//! Without a sound server the endpoint falls back to the null clock: the title's stream still
//! gets one event per 10 ms period and nothing blocks. The server address is pointed at a
//! socket that does not exist, so this never reaches a real server (with `NATIV64_AUDIO=null`
//! the server is not tried at all; the test passes either way).

use std::ffi::c_void;
use std::ptr::null_mut;
use std::time::{Duration, Instant};

use nativ64::com::Guid;

type Out = *mut *mut c_void;

unsafe fn slot<F: Copy>(o: *mut c_void, n: usize) -> F {
    let vt = *(o as *const *const *const ());
    std::mem::transmute_copy(&*vt.add(n))
}

#[test]
fn without_a_server_events_keep_coming_from_the_null_clock() {
    // SAFETY (of `set_var`): this test binary has one test and sets it before any thread.
    std::env::set_var("PULSE_SERVER", "unix:/nonexistent/nativ64-no-server");
    std::env::remove_var("PULSE_SINK");
    unsafe {
        let iid_enum = Guid::new(
            0xA95664D2,
            0x9614,
            0x4F35,
            [0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6],
        );
        let iid_stream = Guid::new(
            0xBAB5F473,
            0xB423,
            0x477B,
            [0x85, 0xF5, 0xB5, 0xA3, 0x32, 0xA0, 0x41, 0x53],
        );
        let mut e = null_mut();
        assert_eq!(
            nativ64::mmdevapi::create_enumerator(null_mut(), &iid_enum, &mut e),
            0
        );
        let def: unsafe extern "win64" fn(*mut c_void, u32, u32, Out) -> i32 = slot(e, 4);
        let mut d = null_mut();
        assert_eq!(def(e, 0, 0, &mut d), 0);
        let act: unsafe extern "win64" fn(*mut c_void, *const Guid, u32, *mut c_void, Out) -> i32 =
            slot(d, 3);
        let mut sc = null_mut();
        assert_eq!(
            act(
                d,
                &nativ64::mmdevapi::IID_ISPATIAL_AUDIO_CLIENT,
                1,
                null_mut(),
                &mut sc
            ),
            0
        );
        let ev = nativ64::handles::create_event(None, false, false);
        let mut blob = [0u8; 40];
        blob[24..32].copy_from_slice(&ev.to_le_bytes());
        let mut pv = [0u8; 24];
        pv[0..2].copy_from_slice(&65u16.to_le_bytes());
        pv[16..24].copy_from_slice(&(blob.as_ptr() as usize).to_le_bytes());
        let act_stream: unsafe extern "win64" fn(*mut c_void, *const u8, *const Guid, Out) -> i32 =
            slot(sc, 10);
        let mut st = null_mut();
        assert_eq!(act_stream(sc, pv.as_ptr(), &iid_stream, &mut st), 0);
        let start: unsafe extern "win64" fn(*mut c_void) -> i32 = slot(st, 5);
        let begin: unsafe extern "win64" fn(*mut c_void, *mut u32, *mut u32) -> i32 = slot(st, 8);
        let end: unsafe extern "win64" fn(*mut c_void) -> i32 = slot(st, 9);
        let t = Instant::now();
        assert_eq!(start(st), 0);
        assert!(
            t.elapsed() < Duration::from_millis(50),
            "Start does not wait for the server"
        );
        let mut events = 0;
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(2) {
            if nativ64::handles::wait(&[ev], false, 200) == 0 {
                events += 1;
                let (mut a, mut f) = (0, 0);
                assert_eq!(begin(st, &mut a, &mut f), 0);
                assert_eq!(end(st), 0);
            }
        }
        let s = nativ64::audio_out::stats();
        assert!(!s.server, "no server: the null clock");
        assert!((190..=205).contains(&events), "{events} events in 2 s");
        let rel: unsafe extern "win64" fn(*mut c_void) -> u32 = slot(st, 2);
        rel(st);
    }
}
