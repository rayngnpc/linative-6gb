//! Behaviour tests for lua/camera.lua, player.turn and bench.settle. A stand-in host records
//! the own functions.

use std::time::Duration;

use nativ64_script::{Engine, Host, Limits, Refusal, Undo, Value};

const OWNS: &[&str] = &[
    "cam_create",
    "cam_destroy",
    "cam_active",
    "cam_coord",
    "cam_rot",
    "cam_fov",
    "cam_render",
    "focus_at",
    "focus_clear",
    "player_pos",
    "player_look",
    "bench_now",
];

#[derive(Default)]
struct FakeHost {
    time_ms: u64,
    calls: Vec<(String, Vec<Value>)>,
    player: (f64, f64, f64),
    /// The heading of the player in degrees.
    heading: f64,
    log: Vec<String>,
    /// When set, `cam_create` answers with this refusal.
    create_refusal: Option<String>,
}

impl Host for FakeHost {
    fn call_native(&mut self, _id: u64, _args: &[Value]) -> Result<Vec<Value>, Refusal> {
        Ok(vec![])
    }
    fn game_time_ms(&self) -> u64 {
        self.time_ms
    }
    fn log(&mut self, line: &str) {
        self.log.push(line.to_string());
    }
    fn call_own(
        &mut self,
        name: &str,
        args: &[Value],
        _undo: &mut Vec<Undo>,
    ) -> Result<Vec<Value>, Refusal> {
        self.calls.push((name.to_string(), args.to_vec()));
        match name {
            "cam_create" => match &self.create_refusal {
                Some(reason) => Err(Refusal {
                    reason: reason.clone(),
                }),
                None => Ok(vec![Value::Int(7)]),
            },
            "player_pos" => Ok(vec![
                Value::Vec3(self.player.0, self.player.1, self.player.2),
                Value::Float(self.heading),
            ]),
            "bench_now" => Ok(vec![Value::Float(self.time_ms as f64 / 1000.0)]),
            "cam_destroy" => Ok(vec![Value::Bool(true)]),
            _ => Ok(vec![]),
        }
    }
}

fn engine() -> Engine {
    let mut e = Engine::new(Limits {
        tick_budget: Duration::from_millis(200),
        ..Limits::default()
    });
    for n in OWNS {
        e.define_own(n);
    }
    e
}

fn count(h: &FakeHost, name: &str) -> usize {
    h.calls.iter().filter(|(n, _)| n == name).count()
}

fn vec3(v: &Value) -> (f64, f64, f64) {
    match v {
        Value::Vec3(x, y, z) => (*x, *y, *z),
        other => panic!("not a vector: {other:?}"),
    }
}

fn coords(h: &FakeHost) -> Vec<(f64, f64, f64)> {
    h.calls
        .iter()
        .filter(|(n, _)| n == "cam_coord")
        .map(|(_, a)| vec3(&a[1]))
        .collect()
}

fn dist(a: (f64, f64, f64), b: (f64, f64, f64)) -> f64 {
    ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2) + (a.2 - b.2).powi(2)).sqrt()
}

/// Run a script and tick every `step_ms` of game time until it ends. `plan` may change the host
/// before each tick: it gets the tick number and returns the step in ms.
fn run(
    e: &mut Engine,
    h: &mut FakeHost,
    src: &str,
    mut plan: impl FnMut(usize, &mut FakeHost) -> u64,
) {
    e.load_script(h, "t.lua", src).expect("script loads");
    for i in 0..5000 {
        if e.thread_count() == 0 {
            return;
        }
        h.time_ms += plan(i, h);
        let report = e.tick(h);
        assert!(
            report.errors.is_empty() && report.limit.is_none(),
            "{report:?}"
        );
    }
    panic!("the script did not end");
}

fn eval_number(e: &mut Engine, h: &mut FakeHost, line: &str) -> f64 {
    e.eval(h, line).unwrap().parse().unwrap()
}

#[test]
fn the_camera_type_hash_is_the_joaat_of_the_name() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    assert_eq!(
        eval_number(
            &mut e,
            &mut h,
            "camera.math.joaat('DEFAULT_SCRIPTED_CAMERA')"
        ),
        f64::from(0x019286a9u32)
    );
    // The empty name hashes to 0.
    assert_eq!(eval_number(&mut e, &mut h, "camera.math.joaat('')"), 0.0);
}

#[test]
fn look_computes_heading_and_pitch_by_the_named_convention() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    let hp = |e: &mut Engine, h: &mut FakeHost, to: &str| -> (f64, f64) {
        let t = e
            .eval(
                h,
                &format!("camera.math.heading_pitch(vector3(0,0,0), {to})"),
            )
            .unwrap();
        let mut it = t.split('\t').map(|n| n.parse::<f64>().unwrap());
        (it.next().unwrap(), it.next().unwrap())
    };
    let near = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9;
    assert!(near(hp(&mut e, &mut h, "vector3(0,10,0)"), (0.0, 0.0)));
    assert!(near(hp(&mut e, &mut h, "vector3(-10,0,0)"), (90.0, 0.0)));
    assert!(near(hp(&mut e, &mut h, "vector3(10,0,0)"), (-90.0, 0.0)));
    assert!(near(hp(&mut e, &mut h, "vector3(0,10,10)"), (0.0, 45.0)));
    assert!(near(hp(&mut e, &mut h, "vector3(0,0,-5)"), (0.0, -90.0)));
    assert_eq!(
        e.eval(
            &mut h,
            "camera.math.heading_pitch(vector3(1,1,1), vector3(1,1,1))"
        )
        .unwrap(),
        "nil"
    );
    // The sign is one constant.
    e.eval(&mut h, "camera.ROTATION.heading_sign = -1").unwrap();
    assert!(near(hp(&mut e, &mut h, "vector3(10,0,0)"), (90.0, 0.0)));
}

#[test]
fn forward_and_right_follow_heading_and_pitch_by_the_named_convention() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    let numbers = |t: String| -> Vec<f64> { t.split('\t').map(|n| n.parse().unwrap()).collect() };
    for (heading, pitch) in [(0.0, 0.0), (90.0, 0.0), (-135.0, 30.0), (45.0, -60.0)] {
        let line = format!(
            "return camera.math.heading_pitch(vector3(0,0,0), camera.math.forward({heading}, {pitch}))"
        );
        let got = numbers(e.eval(&mut h, &line).unwrap());
        assert!(
            (got[0] - heading).abs() < 1e-9 && (got[1] - pitch).abs() < 1e-9,
            "{heading} {pitch}: {got:?}"
        );
    }
    // Heading 0 looks along +y and has +x on its right. Right is level and a quarter turn
    // clockwise from forward.
    let v = |e: &mut Engine, h: &mut FakeHost, expr: &str| {
        numbers(
            e.eval(h, &format!("local v = {expr} return v.x, v.y, v.z"))
                .unwrap(),
        )
    };
    let near = |a: &[f64], b: [f64; 3]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-9);
    assert!(near(
        &v(&mut e, &mut h, "camera.math.forward(0, 0)"),
        [0.0, 1.0, 0.0]
    ));
    assert!(near(
        &v(&mut e, &mut h, "camera.math.right(0)"),
        [1.0, 0.0, 0.0]
    ));
    assert!(near(
        &v(
            &mut e,
            &mut h,
            "camera.math.right(30) - camera.math.forward(-60, 0)"
        ),
        [0.0; 3]
    ));
    assert!(near(
        &v(&mut e, &mut h, "camera.math.forward(10, 90)"),
        [0.0, 0.0, 1.0]
    ));
}

#[test]
fn create_places_turns_and_converts_degrees_to_radians_in_one_call() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    e.eval(
        &mut h,
        "c = camera.create{ at = vector3(1,2,3), rot = vector3(10, 0, 90), fov = 40 }",
    )
    .unwrap();
    let rot = h.calls.iter().find(|(n, _)| n == "cam_rot").unwrap();
    let (x, y, z) = vec3(&rot.1[1]);
    assert!(
        (x - 10f64.to_radians()).abs() < 1e-9
            && y == 0.0
            && (z - std::f64::consts::FRAC_PI_2).abs() < 1e-9
    );
    assert_eq!(
        rot.1[2],
        Value::Int(2),
        "the rotation order is the named constant"
    );
    assert_eq!(count(&h, "cam_fov"), 1);
    // Created hidden: nothing renders yet.
    assert_eq!(count(&h, "cam_render"), 0);
    // The axes follow the constant.
    e.eval(
        &mut h,
        "camera.ROTATION.heading = 'x'; camera.ROTATION.pitch = 'z'; c:turn(vector3(10, 0, 90))",
    )
    .unwrap();
    let rot = h.calls.iter().rev().find(|(n, _)| n == "cam_rot").unwrap();
    let (x, _, z) = vec3(&rot.1[1]);
    assert!(
        (x - std::f64::consts::FRAC_PI_2).abs() < 1e-9 && (z - 10f64.to_radians()).abs() < 1e-9
    );
}

#[test]
fn look_at_turns_the_camera_to_the_point() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    e.eval(
        &mut h,
        "c = camera.create{ at = vector3(0,0,0), look = vector3(0,10,10) }",
    )
    .unwrap();
    let rot = h.calls.iter().find(|(n, _)| n == "cam_rot").unwrap();
    let (pitch, roll, heading) = vec3(&rot.1[1]);
    assert!((pitch - 45f64.to_radians()).abs() < 1e-9 && roll == 0.0 && heading.abs() < 1e-9);
}

#[test]
fn show_and_hide_switch_the_active_camera_and_the_rendering() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    e.eval(
        &mut h,
        "c = camera.create{ at = vector3(0,0,0) }; c:show(500)",
    )
    .unwrap();
    let names: Vec<_> = h.calls.iter().map(|(n, _)| n.as_str()).collect();
    assert!(names.ends_with(&["cam_active", "cam_render"]), "{names:?}");
    assert_eq!(
        h.calls.last().unwrap().1,
        vec![Value::Bool(true), Value::Int(500)]
    );
    e.eval(&mut h, "c:show()").unwrap();
    assert_eq!(count(&h, "cam_render"), 1, "a second show does nothing");
    e.eval(&mut h, "c:hide(250)").unwrap();
    assert_eq!(h.calls.last().unwrap().0, "cam_active");
    let render = h
        .calls
        .iter()
        .rev()
        .find(|(n, _)| n == "cam_render")
        .unwrap();
    assert_eq!(render.1, vec![Value::Bool(false), Value::Int(250)]);
    e.eval(&mut h, "c:destroy()").unwrap();
    assert_eq!(count(&h, "cam_destroy"), 1);
    let err = e.eval(&mut h, "c:move(vector3(0,0,0))").unwrap_err();
    assert!(err.contains("destroyed"), "{err}");
}

#[test]
fn a_wrong_camera_type_gives_a_clear_error() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    h.create_refusal = Some("no camera: the title knows no camera with the name hash 0x1".into());
    let err = e
        .eval(
            &mut h,
            "x = camera.create{ at = vector3(0,0,0), type = 'NO_SUCH_CAMERA' }",
        )
        .unwrap_err();
    assert!(
        err.contains("NO_SUCH_CAMERA") && err.contains("is not valid") && err.contains("no camera"),
        "{err}"
    );
    assert!(
        err.contains(":1:"),
        "the error names the line of the script: {err}"
    );
}

#[test]
fn bad_arguments_name_the_allowed_range() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    let err = e
        .eval(&mut h, "camera.create{ at = vector3(0,0,0), fov = 200 }")
        .unwrap_err();
    assert!(err.contains("1 to 130"), "{err}");
    let err = e.eval(&mut h, "camera.create{ at = 5 }").unwrap_err();
    assert!(err.contains("vector3"), "{err}");
    let err = e
        .eval(
            &mut h,
            "camera.create{ at = vector3(0,0,0), rot = vector3(0,0,0), look = vector3(1,1,1) }",
        )
        .unwrap_err();
    assert!(err.contains("not both"), "{err}");
    let err = e
        .eval(
            &mut h,
            "camera.path{ { at = vector3(0,0,0), look = vector3(1,1,1) } }",
        )
        .unwrap_err();
    assert!(err.contains("at least 2"), "{err}");
    let err = e.eval(&mut h, "camera.path{ { at = vector3(0,0,0), look = vector3(1,1,1) }, { at = vector3(1,0,0), rot = vector3(0,0,0) } }").unwrap_err();
    assert!(err.contains("point 2") && err.contains("one kind"), "{err}");
    let err = e.eval(&mut h, "p = camera.path{ { at = vector3(0,0,0), rot = vector3(0,0,0) }, { at = vector3(1,0,0), rot = vector3(0,0,0) } }; p:play{ seconds = 0 }").unwrap_err();
    assert!(err.contains("greater than 0"), "{err}");
    let err = e
        .eval(&mut h, "p:play{ seconds = 1, easing = 'fast' }")
        .unwrap_err();
    assert!(err.contains("\"linear\" or \"smooth\""), "{err}");
}

const UNEVEN: &str = "camera.path{
    { at = vector3(0,0,0),   look = vector3(0,0,0) },
    { at = vector3(1,0,0),   look = vector3(0,0,0) },
    { at = vector3(11,0,0),  look = vector3(0,0,0) },
}";

#[test]
fn the_path_has_exact_ends_and_a_length_by_distance_not_by_point_count() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    e.eval(&mut h, &format!("p = {UNEVEN}")).unwrap();
    assert!((eval_number(&mut e, &mut h, "p:length()") - 11.0).abs() < 1e-6);
    assert_eq!(
        e.eval(&mut h, "p:sample(0).at == vector3(0,0,0)").unwrap(),
        "true"
    );
    assert_eq!(
        e.eval(&mut h, "p:sample(1).at == vector3(11,0,0)").unwrap(),
        "true"
    );
    // Half of the length is 5.5 m, not the middle point.
    assert!((eval_number(&mut e, &mut h, "p:sample(0.5).at.x") - 5.5).abs() < 1e-6);
    assert!((eval_number(&mut e, &mut h, "p:sample(0.1).at.x") - 1.1).abs() < 1e-6);
}

#[test]
fn a_curved_path_has_constant_speed_and_no_overshoot_at_the_ends() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    e.eval(
        &mut h,
        "p = camera.path{
            { at = vector3(0,0,0),   look = vector3(0,0,0) },
            { at = vector3(2,0,0),   look = vector3(0,0,0) },
            { at = vector3(30,20,0), look = vector3(0,0,0) },
            { at = vector3(31,60,5), look = vector3(0,0,0) },
        }",
    )
    .unwrap();
    let n = 400;
    let mut pts = Vec::new();
    for i in 0..=n {
        let t = e
            .eval(
                &mut h,
                &format!(
                    "local a = p:sample({}).at; return a.x, a.y, a.z",
                    i as f64 / n as f64
                ),
            )
            .unwrap();
        let v: Vec<f64> = t.split('\t').map(|s| s.parse().unwrap()).collect();
        pts.push((v[0], v[1], v[2]));
    }
    let steps: Vec<f64> = pts.windows(2).map(|w| dist(w[0], w[1])).collect();
    let mean = steps.iter().sum::<f64>() / steps.len() as f64;
    for s in &steps {
        assert!(
            (s - mean).abs() < mean * 0.02,
            "step {s} against mean {mean}"
        );
    }
    let length = eval_number(&mut e, &mut h, "p:length()");
    assert!((mean * n as f64 - length).abs() < 0.01 * length);
    // The first and last segment do not leave the box of their end points on the far side.
    assert!(pts.iter().all(|p| p.0 >= -1e-9), "behind the start");
    let dip = pts.iter().map(|p| p.1).fold(0.0, f64::min);
    assert!(dip > -0.5, "a bulge of {dip} m between the first points");
    assert!(
        pts.iter().all(|p| p.1 <= 60.0 + 1e-9 && p.2 <= 5.0 + 1e-9),
        "beyond the end"
    );
    assert_eq!(*pts.first().unwrap(), (0.0, 0.0, 0.0));
    assert_eq!(*pts.last().unwrap(), (31.0, 60.0, 5.0));
}

#[test]
fn rotations_take_the_short_way_and_the_field_of_view_stays_in_range() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    e.eval(
        &mut h,
        "p = camera.path{
            { at = vector3(0,0,0), rot = vector3(0,0,350), fov = 30 },
            { at = vector3(10,0,0), rot = vector3(0,0,10), fov = 90 },
        }",
    )
    .unwrap();
    // Heading 350 to 10 passes 360, not 180.
    let mid = eval_number(&mut e, &mut h, "p:sample(0.5).rot.z");
    assert!((mid - 360.0).abs() < 1e-6, "{mid}");
    for i in 0..=100 {
        let fov = eval_number(
            &mut e,
            &mut h,
            &format!("p:sample({}).fov", f64::from(i) / 100.0),
        );
        assert!((30.0 - 1e-9..=90.0 + 1e-9).contains(&fov), "{fov}");
    }
}

/// Script for a straight path of 100 m in 10 s.
fn straight(extra: &str) -> String {
    format!(
        "local p = camera.path{{
            {{ at = vector3(0,0,0),   look = vector3(0,100,0) }},
            {{ at = vector3(100,0,0), look = vector3(0,100,0) }},
        }}
        p:play{{ seconds = 10, {extra} }}
        done = true"
    )
}

#[test]
fn play_waits_in_the_calling_thread_and_hands_back() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    run(&mut e, &mut h, &straight(""), |_, _| 20);
    let c = coords(&h);
    assert_eq!(c.first().unwrap(), &(0.0, 0.0, 0.0), "the exact start");
    assert_eq!(c.last().unwrap(), &(100.0, 0.0, 0.0), "the exact end");
    assert_eq!(e.eval(&mut h, "done").unwrap(), "true");
    // The own camera is shown first, then hidden and destroyed.
    let names: Vec<_> = h.calls.iter().map(|(n, _)| n.as_str()).collect();
    let pos = |n: &str| names.iter().position(|x| *x == n).unwrap();
    assert!(
        pos("cam_create") < pos("cam_render")
            && names.iter().rposition(|x| *x == "cam_render")
                < names.iter().position(|x| *x == "cam_destroy")
    );
    let last_render = h
        .calls
        .iter()
        .rev()
        .find(|(n, _)| n == "cam_render")
        .unwrap();
    assert_eq!(last_render.1[0], Value::Bool(false));
    // The speed is 10 m/s by game time: 20 ms per tick, 0.2 m per tick.
    let steps: Vec<f64> = c.windows(2).map(|w| dist(w[0], w[1])).collect();
    assert!(steps.iter().all(|s| *s <= 0.2 + 1e-6), "{steps:?}");
}

#[test]
fn smooth_easing_starts_and_ends_slowly() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    run(&mut e, &mut h, &straight("easing = 'smooth'"), |_, _| 20);
    let c = coords(&h);
    let steps: Vec<f64> = c.windows(2).map(|w| dist(w[0], w[1])).collect();
    let max = steps.iter().cloned().fold(0.0, f64::max);
    assert!(
        steps[0] < 0.01 && *steps.last().unwrap() < 0.05 && max > 0.25,
        "{} {} {max}",
        steps[0],
        steps.last().unwrap()
    );
}

#[test]
fn a_missed_frame_skips_along_the_path_and_a_pause_stands_still() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    // Tick 100 takes 500 ms. Ticks 200 to 299 have no game time (pause).
    run(&mut e, &mut h, &straight(""), |i, _| match i {
        100 => 500,
        200..=299 => 0,
        _ => 20,
    });
    let c = coords(&h);
    let steps: Vec<f64> = c.windows(2).map(|w| dist(w[0], w[1])).collect();
    // 500 ms at 10 m/s are 5 m. Nothing is larger.
    let max = steps.iter().cloned().fold(0.0, f64::max);
    assert!((max - 5.0).abs() < 0.3, "{max}");
    assert_eq!(
        steps.iter().filter(|s| **s > 0.3).count(),
        1,
        "only the missed frame gives a larger step"
    );
    // The pause gives 100 equal positions, no move.
    assert!(steps.iter().filter(|s| **s == 0.0).count() >= 99);
    assert_eq!(c.last().unwrap(), &(100.0, 0.0, 0.0));
}

#[test]
fn play_without_waiting_returns_at_once_and_can_stop() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    let src = "local p = camera.path{
            { at = vector3(0,0,0),   look = vector3(0,100,0) },
            { at = vector3(100,0,0), look = vector3(0,100,0) },
        }
        run = p:play{ seconds = 10, wait = false }
        after = true
        Wait(2000)
        run:stop()
        Wait(0)
        stopped = not run:is_playing()";
    run(&mut e, &mut h, src, |_, _| 20);
    assert_eq!(e.eval(&mut h, "after").unwrap(), "true");
    assert_eq!(e.eval(&mut h, "stopped").unwrap(), "true");
    let c = coords(&h);
    let last = c.last().unwrap();
    assert!(
        last.0 > 15.0 && last.0 < 25.0,
        "stopped near 20 m: {last:?}"
    );
    assert_eq!(count(&h, "cam_destroy"), 1, "the own camera goes at a stop");
}

#[test]
fn a_given_camera_stays_shown_after_the_path() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    let src = "local c = camera.create{ at = vector3(0,0,0), rot = vector3(0,0,0) }
        local p = camera.path{
            { at = vector3(0,0,0), rot = vector3(0,0,0) },
            { at = vector3(5,0,0), rot = vector3(0,0,90) },
        }
        p:play{ seconds = 1, camera = c }
        shown = c:is_shown()";
    run(&mut e, &mut h, src, |_, _| 20);
    assert_eq!(e.eval(&mut h, "shown").unwrap(), "true");
    assert_eq!(count(&h, "cam_destroy"), 0);
}

#[test]
fn the_focus_follows_a_far_camera_not_every_frame_and_is_released_at_the_end() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    // 100 m/s along x for 6 s: 600 m. The player stays at the origin.
    let src = "local p = camera.path{
            { at = vector3(0,0,10),   look = vector3(0,0,0) },
            { at = vector3(600,0,10), look = vector3(0,0,0) },
        }
        p:play{ seconds = 6 }";
    run(&mut e, &mut h, src, |_, _| 16);
    let frames = coords(&h).len();
    let focus = count(&h, "focus_at");
    // The default limit is 100 m and the step is 25 m: about (600 - 100) / 25 refreshes.
    assert!(
        (15..=30).contains(&focus),
        "focus_at {focus} times in {frames} frames"
    );
    assert!(
        count(&h, "player_pos") < frames / 5,
        "player read {} times",
        count(&h, "player_pos")
    );
    assert_eq!(count(&h, "focus_clear"), 1, "released once, at the end");
    let names: Vec<_> = h.calls.iter().map(|(n, _)| n.as_str()).collect();
    assert!(
        names.iter().rposition(|n| *n == "focus_at")
            < names.iter().position(|n| *n == "focus_clear")
    );
    // The velocity is passed: about 100 m/s along x.
    let last = h.calls.iter().rev().find(|(n, _)| n == "focus_at").unwrap();
    assert!((vec3(&last.1[1]).0 - 100.0).abs() < 5.0, "{:?}", last.1[1]);
}

#[test]
fn a_near_camera_never_sets_the_focus_and_the_option_turns_it_off() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    let near = "local p = camera.path{
            { at = vector3(0,0,10),  look = vector3(0,0,0) },
            { at = vector3(50,0,10), look = vector3(0,0,0) },
        }
        p:play{ seconds = 2 }";
    run(&mut e, &mut h, near, |_, _| 16);
    assert_eq!(count(&h, "focus_at") + count(&h, "focus_clear"), 0);

    let (mut e, mut h) = (engine(), FakeHost::default());
    let off = "local c = camera.create{ at = vector3(500,0,10), focus = false }
        c:show(); c:move(vector3(900,0,10)); c:destroy()";
    e.eval(&mut h, off).unwrap();
    assert_eq!(count(&h, "focus_at") + count(&h, "player_pos"), 0);

    // The limit is an option per camera.
    let (mut e, mut h) = (engine(), FakeHost::default());
    e.eval(
        &mut h,
        "c = camera.create{ at = vector3(30,0,0), focus_distance = 20 }",
    )
    .unwrap();
    assert_eq!(count(&h, "focus_at"), 1);
    // Back near the player: released. A hide also releases.
    e.eval(&mut h, "c:move(vector3(5,0,0))").unwrap();
    assert_eq!(count(&h, "focus_clear"), 1);
    e.eval(&mut h, "c:move(vector3(40,0,0)); c:destroy()")
        .unwrap();
    assert_eq!(count(&h, "focus_at"), 2);
    assert_eq!(count(&h, "focus_clear"), 2);
}

#[test]
fn the_orbit_example_circles_8_m_around_the_player_and_destroys_its_camera() {
    let src = include_str!("../../../launcher/nativ64_launcher/scripts/camera_orbit.lua");
    let (mut e, mut h) = (
        engine(),
        FakeHost {
            player: (100.0, 200.0, 30.0),
            ..FakeHost::default()
        },
    );
    run(&mut e, &mut h, src, |_, _| 20);
    let c = coords(&h);
    // During the circle the camera keeps 8 m from the player axis at 10 m above the start height.
    let top: Vec<_> = c.iter().filter(|p| (p.2 - 42.0).abs() < 1e-6).collect();
    assert!(top.len() > 900, "{} frames at the top", top.len());
    for p in &top {
        let r = ((p.0 - 100.0).powi(2) + (p.1 - 200.0).powi(2)).sqrt();
        assert!((r - 8.0).abs() < 1e-6, "{r}");
    }
    assert_eq!(count(&h, "cam_destroy"), 1);
    assert_eq!(count(&h, "focus_at"), 0, "the camera stays near the player");
}

/// The headings in degrees of each `player_look` call.
fn looks(h: &FakeHost) -> Vec<f64> {
    h.calls
        .iter()
        .filter(|(n, _)| n == "player_look")
        .map(|(_, a)| match (&a[0], &a[1]) {
            (Value::Float(heading), Value::Float(pitch)) => {
                assert_eq!(*pitch, 0.0, "the turn is level");
                heading.to_degrees()
            }
            other => panic!("not two numbers: {other:?}"),
        })
        .collect()
}

#[test]
fn turn_moves_at_a_constant_rate_in_game_time_and_ends_at_the_angle() {
    let (mut e, mut h) = (
        engine(),
        FakeHost {
            heading: 10.0,
            ..FakeHost::default()
        },
    );
    // 20 ms ticks, but tick 10 comes 60 ms after tick 9: two title frames without a tick.
    run(&mut e, &mut h, "player.turn(90, 1)", |i, _| {
        if i == 10 { 60 } else { 20 }
    });
    let l = looks(&h);
    assert!(
        (l[0] - 10.0).abs() < 1e-9,
        "the turn starts at the player heading"
    );
    assert!(
        (l[l.len() - 1] + 80.0).abs() < 1e-9,
        "a positive angle turns right"
    );
    let steps: Vec<f64> = l.windows(2).map(|w| w[0] - w[1]).collect();
    // 90 degrees in 1000 ms: 1.8 degrees for each 20 ms, 5.4 for the 60 ms gap.
    assert!((steps[0] - 1.8).abs() < 1e-9, "{steps:?}");
    assert!((steps[10] - 5.4).abs() < 1e-9, "{steps:?}");
    assert_eq!(l.len(), 49, "the turn ends after 1 s of game time");
}

#[test]
fn turn_refuses_a_bad_time_and_a_console_line() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    let err = e.eval(&mut h, "player.turn(90, 1)").unwrap_err();
    assert!(err.contains("call it in a script or a thread"), "{err}");
    let err = e
        .load_script(&mut h, "t.lua", "player.turn(90, 0)")
        .unwrap_err();
    assert!(err.contains("seconds must be above 0"), "{err}");
}

/// Run `bench.settle(timeout)` with tick steps from `plan`. Return the printed wait in seconds,
/// or the error text.
fn settle(timeout: f64, plan: impl Fn(usize) -> u64) -> Result<f64, String> {
    let (mut e, mut h) = (engine(), FakeHost::default());
    let src = format!("print(bench.settle({timeout}))");
    e.load_script(&mut h, "t.lua", &src)?;
    for i in 0..20_000 {
        if e.thread_count() == 0 {
            return Ok(h.log[0].parse().unwrap());
        }
        h.time_ms += plan(i);
        let report = e.tick(&mut h);
        if !report.errors.is_empty() {
            return Err(format!("{:?}", report.errors));
        }
    }
    panic!("bench.settle did not end");
}

#[test]
fn settle_waits_for_a_steady_tick_rate() {
    let steady = settle(60.0, |_| 20).unwrap();
    assert!((4.0..4.1).contains(&steady), "{steady}");
    // Ticks that skip title frames in a repeated pattern still give a steady rate.
    let skipping = settle(60.0, |i| [20, 40, 60, 20, 80][i % 5]).unwrap();
    assert!((4.0..4.2).contains(&skipping), "{skipping}");
}

#[test]
fn settle_waits_while_the_rate_climbs_or_after_a_stall() {
    // 100 ms ticks for 3 s, then 20 ms ticks: the steady span starts after the climb.
    let climbing = settle(60.0, |i| if i < 30 { 100 } else { 20 }).unwrap();
    assert!(climbing > 5.0, "{climbing}");
    // A stall of 1.5 s after 3 s: the span of 4 s starts after it.
    let stalled = settle(60.0, |i| if i == 150 { 1500 } else { 20 }).unwrap();
    assert!(stalled > 7.0, "{stalled}");
}

#[test]
fn settle_fails_at_its_timeout_and_refuses_a_bad_one() {
    // 3 ticks a second: fewer than 10 ticks in each half of the span.
    let err = settle(5.0, |_| 300).unwrap_err();
    assert!(err.contains("did not run steadily within 5 s"), "{err}");
    let err = settle(0.0, |_| 20).unwrap_err();
    assert!(err.contains("the timeout must be above 0"), "{err}");
}
