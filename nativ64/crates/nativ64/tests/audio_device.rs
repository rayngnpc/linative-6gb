//! A real-device check of the audio endpoint, on a sound server of its own: run it with
//! `scripts/audio-device-check.sh`, which starts a private pipewire / pipewire-pulse /
//! wireplumber with no devices and a null sink. It refuses to run otherwise
//! (`NATIV64_AUDIO_TEST_PRIVATE`, `PULSE_SERVER` and `PULSE_SINK` naming the sink in
//! `NATIV64_AUDIO_TEST_SINK`): on a desktop whose router moves new streams, a null sink on the
//! user's server does not keep the tone off the speakers.
//!
//! It drives the COM endpoint as the title does for 22 s (front-left object 440 Hz, front-right
//! 660 Hz, written on each event) while `parec` records the sink's monitor, then checks the
//! recording: the frequencies per channel, that the sine is continuous sample to sample from
//! the first second to the last (no silence and no lost or doubled period), how many events
//! came (the device's rate), and that the reported latency stayed within a few milliseconds
//! with no underrun and no late or dropped period.

use std::ffi::c_void;
use std::io::Read;
use std::process::{Command, Stdio};
use std::ptr::null_mut;
use std::time::{Duration, Instant};

use nativ64::com::Guid;

type Out = *mut *mut c_void;

unsafe fn slot<F: Copy>(o: *mut c_void, n: usize) -> F {
    let vt = *(o as *const *const *const ());
    std::mem::transmute_copy(&*vt.add(n))
}

const IID_ENUMERATOR: Guid = Guid::new(
    0xA95664D2,
    0x9614,
    0x4F35,
    [0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6],
);
const IID_STREAM: Guid = Guid::new(
    0xBAB5F473,
    0xB423,
    0x477B,
    [0x85, 0xF5, 0xB5, 0xA3, 0x32, 0xA0, 0x41, 0x53],
);

const RUN: Duration = Duration::from_secs(22);
const TONES: [(f32, f32); 2] = [(440.0, 0.5), (660.0, 0.3)];

fn sine(hz: f32, amp: f32, n: usize) -> f32 {
    // NATIV64_AUDIO_TEST_SILENT=1: the same run with silence (to look at the stream's routing).
    let amp = if std::env::var_os("NATIV64_AUDIO_TEST_SILENT").is_some() {
        0.0
    } else {
        amp
    };
    let t = (n % 48_000) as f64 / 48_000.0;
    amp * (std::f64::consts::TAU * hz as f64 * t).sin() as f32
}

/// The latency reported after the first two seconds: the range, and the means of the first
/// and the last five seconds. The buffer level saws by about a period between writes, and on
/// the private server's dummy clock it wanders by a few milliseconds (22-31 ms seen); what must
/// not happen is growth.
struct Latency {
    lo: Duration,
    hi: Duration,
    early: f64,
    late: f64,
}

/// Plays the tones through the endpoint for `RUN`; returns the events seen and the latency.
unsafe fn play() -> (u64, Latency, nativ64::audio_out::Stats) {
    let mut e = null_mut();
    assert_eq!(
        nativ64::mmdevapi::create_enumerator(null_mut(), &IID_ENUMERATOR, &mut e),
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
    blob[8..12].copy_from_slice(&6u32.to_le_bytes());
    blob[16..20].copy_from_slice(&4u32.to_le_bytes());
    blob[24..32].copy_from_slice(&ev.to_le_bytes());
    let mut pv = [0u8; 24];
    pv[0..2].copy_from_slice(&65u16.to_le_bytes());
    pv[8..12].copy_from_slice(&40u32.to_le_bytes());
    pv[16..24].copy_from_slice(&(blob.as_ptr() as usize).to_le_bytes());
    let act_stream: unsafe extern "win64" fn(*mut c_void, *const u8, *const Guid, Out) -> i32 =
        slot(sc, 10);
    let mut st = null_mut();
    assert_eq!(act_stream(sc, pv.as_ptr(), &IID_STREAM, &mut st), 0);
    let mk: unsafe extern "win64" fn(*mut c_void, u32, Out) -> i32 = slot(st, 10);
    let mut objs = [null_mut(); 2];
    assert_eq!(mk(st, 2, &mut objs[0]), 0);
    assert_eq!(mk(st, 4, &mut objs[1]), 0);
    let start: unsafe extern "win64" fn(*mut c_void) -> i32 = slot(st, 5);
    let stop: unsafe extern "win64" fn(*mut c_void) -> i32 = slot(st, 6);
    let begin: unsafe extern "win64" fn(*mut c_void, *mut u32, *mut u32) -> i32 = slot(st, 8);
    let end: unsafe extern "win64" fn(*mut c_void) -> i32 = slot(st, 9);
    let getb: unsafe extern "win64" fn(*mut c_void, *mut *mut u8, *mut u32) -> i32 =
        slot(objs[0], 3);
    let rel = |o: *mut c_void| {
        let f: unsafe extern "win64" fn(*mut c_void) -> u32 = slot(o, 2);
        f(o);
    };

    assert_eq!(start(st), 0);
    let t0 = Instant::now();
    let (mut n, mut events) = (0usize, 0u64);
    let (mut lo, mut hi) = (Duration::MAX, Duration::ZERO);
    let (mut early, mut late) = (Vec::new(), Vec::new());
    let mut per_second = vec![(0f64, 0u32); RUN.as_secs() as usize + 1];
    while t0.elapsed() < RUN {
        if nativ64::handles::wait(&[ev], false, 500) != 0 {
            continue;
        }
        events += 1;
        let (mut avail, mut frames) = (0, 0);
        assert_eq!(begin(st, &mut avail, &mut frames), 0);
        for (o, &(hz, amp)) in objs.iter().zip(&TONES) {
            let (mut p, mut bytes) = (null_mut(), 0);
            assert_eq!(getb(*o, &mut p, &mut bytes), 0);
            let b = std::slice::from_raw_parts_mut(p.cast::<f32>(), frames as usize);
            for (i, x) in b.iter_mut().enumerate() {
                *x = sine(hz, amp, n + i);
            }
        }
        n += frames as usize;
        assert_eq!(end(st), 0);
        let t = t0.elapsed();
        if t > Duration::from_secs(2) {
            if let Some(l) = nativ64::audio_out::stats().latency {
                lo = lo.min(l);
                hi = hi.max(l);
                let s = &mut per_second[t.as_secs() as usize];
                s.0 += l.as_secs_f64() * 1e3;
                s.1 += 1;
                if t < Duration::from_secs(7) {
                    early.push(l.as_secs_f64() * 1e3);
                } else if t > RUN - Duration::from_secs(5) {
                    late.push(l.as_secs_f64() * 1e3);
                }
            }
        }
    }
    let stats = nativ64::audio_out::stats();
    let trace: Vec<String> = per_second
        .iter()
        .filter(|s| s.1 > 0)
        .map(|s| format!("{:.1}", s.0 / s.1 as f64))
        .collect();
    eprintln!("mean latency per second (ms): {}", trace.join(" "));
    assert_eq!(stop(st), 0);
    for o in objs {
        rel(o);
    }
    rel(st);
    rel(sc);
    rel(d);
    rel(e);
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let lat = Latency {
        lo,
        hi,
        early: mean(&early),
        late: mean(&late),
    };
    (events, lat, stats)
}

/// How many samples break the sine recurrence x[n+1] + x[n-1] = 2 cos(w) x[n].
fn breaks(x: &[f32], hz: f32) -> usize {
    let c = 2.0 * (std::f64::consts::TAU * hz as f64 / 48_000.0).cos();
    x.windows(3)
        .filter(|w| (w[2] as f64 + w[0] as f64 - c * w[1] as f64).abs() > 1e-3)
        .count()
}

fn frequency(x: &[f32]) -> f64 {
    let ups: Vec<usize> = (1..x.len())
        .filter(|&i| x[i - 1] < 0.0 && x[i] >= 0.0)
        .collect();
    (ups.len() - 1) as f64 * 48_000.0 / (ups[ups.len() - 1] - ups[0]) as f64
}

#[test]
#[ignore = "needs a private sound server: scripts/audio-device-check.sh"]
fn a_tone_reaches_a_null_sink_without_gaps_at_a_steady_latency() {
    assert!(
        std::env::var_os("NATIV64_AUDIO_TEST_PRIVATE").is_some()
            && std::env::var_os("PULSE_SERVER").is_some(),
        "run through scripts/audio-device-check.sh (a private sound server)"
    );
    let sink = std::env::var("NATIV64_AUDIO_TEST_SINK").expect("NATIV64_AUDIO_TEST_SINK");
    assert_eq!(
        std::env::var("PULSE_SINK").ok().as_deref(),
        Some(sink.as_str()),
        "PULSE_SINK must name the test sink: this test never plays on a real output"
    );
    let mut rec = Command::new("parec")
        .args([
            &format!("--device={sink}.monitor"),
            "--format=float32le",
            "--rate=48000",
            "--channels=2",
            "--raw",
            "--latency-msec=20",
        ])
        .stdout(Stdio::piped())
        .spawn()
        .expect("parec");
    let mut pipe = rec.stdout.take().unwrap();
    let reader = std::thread::spawn(move || {
        let mut b = Vec::new();
        let _ = pipe.read_to_end(&mut b);
        b
    });
    std::thread::sleep(Duration::from_millis(500));
    // SAFETY: COM calls as the title makes them.
    let (events, lat, stats) = unsafe { play() };
    std::thread::sleep(Duration::from_millis(500));
    let _ = rec.kill();
    let _ = rec.wait();
    let bytes = reader.join().unwrap();
    let samples: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let left: Vec<f32> = samples.iter().step_by(2).copied().collect();
    let right: Vec<f32> = samples.iter().skip(1).step_by(2).copied().collect();
    let first = left
        .iter()
        .position(|x| x.abs() > 1e-4)
        .expect("the tone arrived");
    let last = left.iter().rposition(|x| x.abs() > 1e-4).unwrap();
    // Silent stretches of 10 ms or more inside the tone, as (start s, length ms).
    let mut holes = Vec::new();
    let mut run = 0usize;
    for (i, x) in left[first..=last].iter().enumerate() {
        if x.abs() <= 1e-4 {
            run += 1;
        } else {
            if run >= 480 {
                holes.push(((first + i - run) as f64 / 48_000.0, run as f64 / 48.0));
            }
            run = 0;
        }
    }
    eprintln!(
        "recording: {} frames ({:.2} s), tone from {:.3} s to {:.3} s, silent holes {:?}",
        left.len(),
        left.len() as f64 / 48_000.0,
        first as f64 / 48_000.0,
        last as f64 / 48_000.0,
        &holes[..holes.len().min(10)]
    );
    let secs = (last - first) as f64 / 48_000.0;
    // From one second in to one second before the end: the steady part.
    let (a, b) = (first + 48_000, last - 48_000);
    let (bl, br) = (breaks(&left[a..b], 440.0), breaks(&right[a..b], 660.0));
    let (fl, fr) = (frequency(&left[a..b]), frequency(&right[a..b]));
    let peak = |x: &[f32]| x.iter().fold(0f32, |m, v| m.max(v.abs()));
    eprintln!(
        "recorded {:.2} s of tone ({} samples per channel), left {fl:.2} Hz peak {:.3} breaks \
         {bl}, right {fr:.2} Hz peak {:.3} breaks {br}; {events} events in {} s; latency \
         {}-{} ms after 2 s, mean {:.1} ms (seconds 2-7) and {:.1} ms (last 5); {stats:?}",
        secs,
        left.len(),
        peak(&left[a..b]),
        peak(&right[a..b]),
        RUN.as_secs(),
        lat.lo.as_millis(),
        lat.hi.as_millis(),
        lat.early,
        lat.late
    );
    assert!(stats.server, "played through the sound server");
    assert!(secs > RUN.as_secs_f64() - 1.0, "the whole run was recorded");
    assert!((fl - 440.0).abs() < 0.5 && (fr - 660.0).abs() < 0.5);
    assert!((peak(&left[a..b]) - 0.5).abs() < 0.01 && (peak(&right[a..b]) - 0.3).abs() < 0.01);
    assert_eq!(
        (bl, br),
        (0, 0),
        "the sine is continuous: no gap, no lost period"
    );
    let expect = RUN.as_secs() * 100;
    assert!(
        events.abs_diff(expect) < expect / 100,
        "{events} events, {expect} expected"
    );
    // Bounded: no growth from the first five seconds to the last (the failure mode of a clock
    // that is not the device's), never near empty, never over 50 ms.
    assert!(
        lat.late - lat.early < 3.0,
        "latency grew: {:.1} -> {:.1} ms",
        lat.early,
        lat.late
    );
    assert!(
        lat.lo > Duration::from_millis(5),
        "latency down to {:?}",
        lat.lo
    );
    assert!(
        lat.hi < Duration::from_millis(50),
        "latency up to {:?}",
        lat.hi
    );
    assert_eq!((stats.underruns, stats.late, stats.dropped), (0, 0, 0));
}
