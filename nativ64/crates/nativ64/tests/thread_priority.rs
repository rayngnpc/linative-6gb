//! `NATIV64_THREAD_PRIORITY=1`: a thread's Windows priority becomes its nice value, two steps a
//! level from the process's, within what RLIMIT_NICE allows; a new thread starts at the
//! process's nice; our audio output thread gets real-time priority when RLIMIT_RTPRIO allows,
//! else the lowest nice allowed. The switch is read once per process, so this is a test
//! binary of its own with one test. It sets no limit and needs no privilege.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use nativ64::handles::{self, limits, nice_for, priority_mode, PriorityMode, CURRENT_THREAD};

static GO: AtomicBool = AtomicBool::new(false);
static TID: AtomicU32 = AtomicU32::new(0);
static NICE_AT_START: AtomicU32 = AtomicU32::new(u32::MAX);

fn nice_of(tid: u32) -> i32 {
    // SAFETY: a plain query.
    unsafe { libc::getpriority(libc::PRIO_PROCESS, tid) }
}

unsafe extern "win64" fn body(_: *mut c_void) -> u32 {
    let me = libc::gettid() as u32;
    NICE_AT_START.store(nice_of(me) as u32, Ordering::SeqCst);
    TID.store(me, Ordering::SeqCst);
    while !GO.load(Ordering::SeqCst) {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    0
}

#[test]
fn priorities_become_nice_values_within_the_limits() {
    // SAFETY (of `set_var`): this test binary has one test and sets it before any thread.
    std::env::set_var("NATIV64_THREAD_PRIORITY", "1");
    assert_eq!(priority_mode(), PriorityMode::Nice);
    let l = limits();
    // The creating thread raises itself first: the new thread must still start at the base.
    assert_eq!(handles::set_priority(CURRENT_THREAD, 1), 1);
    let (h, id) = handles::create_thread(0, Some(body), std::ptr::null_mut(), 0).unwrap();
    while TID.load(Ordering::SeqCst) == 0 {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(TID.load(Ordering::SeqCst), id);
    assert_eq!(NICE_AT_START.load(Ordering::SeqCst) as i32, l.base);
    // Lowering is always allowed.
    assert_eq!(handles::set_priority(h, -2), 1);
    assert_eq!(nice_of(id), nice_for(-2, &l));
    assert_eq!(handles::get_priority(h), -2);
    // Raising goes as far as the limit allows (the mapping never asks for more).
    assert_eq!(handles::set_priority(h, 2), 1);
    let want = nice_for(2, &l);
    if want >= l.min_nice {
        assert_eq!(nice_of(id), want);
    }
    GO.store(true, Ordering::SeqCst);
    assert_eq!(handles::wait(&[h], false, 5000), 0);
    handles::close_handle(h);

    // Our audio output thread.
    let t = std::thread::spawn(|| {
        handles::raise_audio_thread();
        let me = unsafe { libc::gettid() };
        // SAFETY: a plain query of the calling thread.
        let policy = unsafe { libc::sched_getscheduler(me) };
        (policy, nice_of(me as u32))
    });
    let (policy, nice) = t.join().unwrap();
    if l.rtprio >= 1 {
        assert_eq!(policy, libc::SCHED_FIFO);
    } else {
        assert_eq!(policy, libc::SCHED_OTHER);
        assert_eq!(nice, l.min_nice.min(l.base));
    }
    // Back to normal for the rest of the process.
    assert_eq!(handles::set_priority(CURRENT_THREAD, 0), 1);
}
