//! Each shipped example script runs against a stand-in host. The stand-in answers the own
//! functions with plausible values. The test checks that the script ends without error and
//! that it makes the calls that its comment promises.

use std::path::PathBuf;
use std::time::Duration;

use nativ64_script::{Engine, Host, Limits, Refusal, Undo, Value, parse_names};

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
    "clock_pause",
    "clock_set",
    "clock_get",
    "weather_set",
    "weather_index",
    "entity_freeze",
    "entity_visible",
    "player_ped",
    "player_pos",
    "player_place",
    "player_ground",
    "player_return",
    "player_loaded",
    "player_look",
    "traffic_density",
    "bench_now",
    "bench_event",
    "bench_photo",
    "notice",
    "input_device",
    "input_grab",
    "input_read",
    "input_inverted",
    "input_down",
    "input_pressed",
    "camera_point_save",
    "camera_points",
    "camera_point_remove",
    "road_node",
];

#[derive(Default)]
struct FakeHost {
    time_ms: u64,
    log: Vec<String>,
    own_calls: Vec<String>,
    native_calls: Vec<(u64, Vec<Value>)>,
    events: Vec<(String, String)>,
    /// The last place of `player_place`. None: the player stands at 100, 200, 30.
    placed: Option<Value>,
    /// The headings of `player_look`, in radians.
    looks: Vec<f64>,
    /// Key or button presses: each counts once, at the first `input_pressed` at or after its
    /// game time in ms.
    presses: Vec<(u64, &'static str)>,
    /// Keys or buttons held all the time.
    held: Vec<&'static str>,
    /// The left stick's y and the mouse x counts of each `input_read`.
    stick_y: f64,
    mouse_x: f64,
    /// The look setting inverts left and right.
    inverted: bool,
    /// The saved camera points: number, position, rotation, field of view.
    points: Vec<(i64, Value, Value, Value)>,
    /// The lines of `notice`, and their seconds.
    notices: Vec<String>,
    notice_seconds: Vec<f64>,
    /// What `input_device` answers: "pad", "keys" or nil.
    device: Option<&'static str>,
    next_point: i64,
}

impl Host for FakeHost {
    fn call_native(&mut self, id: u64, args: &[Value]) -> Result<Vec<Value>, Refusal> {
        self.native_calls.push((id, args.to_vec()));
        Ok(match id {
            0x6471_f11f_f69d_8a77 => vec![Value::Entity([1, 2])],
            0xd1f0_e988_2bd4_2914 => vec![Value::Bool(true)],
            _ => vec![],
        })
    }
    fn native_known(&self, id: u64) -> Result<(), Refusal> {
        match id {
            0x6471_f11f_f69d_8a77 | 0xd1f0_e988_2bd4_2914 => Ok(()),
            _ => Err(Refusal {
                reason: format!("the catalogue has no native with the id {id:#x}"),
            }),
        }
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
        self.own_calls.push(name.to_string());
        let at = self
            .placed
            .clone()
            .unwrap_or(Value::Vec3(100.0, 200.0, 30.0));
        Ok(match name {
            "cam_create" => vec![Value::Int(7)],
            "cam_destroy" => vec![Value::Bool(true)],
            "player_pos" => vec![at, Value::Float(0.0)],
            "player_place" => {
                self.placed = Some(args[0].clone());
                vec![]
            }
            "player_ground" => vec![Value::Float(12.0)],
            "player_look" => {
                if let Value::Float(heading) = args[0] {
                    self.looks.push(heading);
                }
                vec![]
            }
            "player_ped" => vec![Value::Entity([1, 2])],
            "clock_get" => vec![Value::Int(8), Value::Int(30)],
            "player_loaded" => vec![Value::Bool(true), at],
            "bench_now" => vec![Value::Float(self.time_ms as f64 / 1000.0)],
            "bench_event" => {
                if let [Value::Str(kind), Value::Str(text)] = args {
                    self.events.push((kind.clone(), text.clone()));
                }
                vec![Value::Float(self.time_ms as f64 / 1000.0)]
            }
            "bench_photo" => vec![Value::Int(0)],
            "input_read" => {
                let mut v = vec![Value::Float(0.0), Value::Float(self.stick_y)];
                v.extend([0.0; 4].map(Value::Float));
                v.extend([Value::Float(self.mouse_x), Value::Float(0.0), Value::Int(0)]);
                v
            }
            "input_inverted" => [self.inverted, false, self.inverted, false]
                .map(Value::Bool)
                .to_vec(),
            "input_down" => {
                let Value::Str(name) = &args[0] else {
                    panic!("{args:?}")
                };
                vec![Value::Bool(self.held.contains(&name.as_str()))]
            }
            "input_pressed" => {
                let Value::Str(name) = &args[0] else {
                    panic!("{args:?}")
                };
                let now = self.time_ms;
                let hit = self
                    .presses
                    .iter()
                    .position(|&(t, n)| t <= now && n == name);
                vec![Value::Bool(hit.map(|i| self.presses.remove(i)).is_some())]
            }
            "notice" => {
                let Value::Str(text) = &args[0] else {
                    panic!("{args:?}")
                };
                self.notices.push(text.clone());
                self.notice_seconds.push(match args.get(1) {
                    Some(Value::Float(s)) => *s,
                    Some(Value::Int(s)) => *s as f64,
                    _ => 0.0,
                });
                vec![]
            }
            "input_device" => {
                vec![self.device.map_or(Value::Nil, |d| Value::Str(d.into()))]
            }
            "camera_point_save" => {
                self.next_point += 1;
                self.points.push((
                    self.next_point,
                    args[0].clone(),
                    args[1].clone(),
                    args[2].clone(),
                ));
                vec![Value::Int(self.next_point)]
            }
            "camera_points" => self
                .points
                .iter()
                .flat_map(|(id, at, rot, fov)| {
                    [Value::Int(*id), at.clone(), rot.clone(), fov.clone()]
                })
                .collect(),
            "camera_point_remove" => {
                self.points.retain(|p| Value::Int(p.0) != args[0]);
                vec![]
            }
            "road_node" => {
                let [Value::Vec3(x, y, _), Value::Int(n)] = args else {
                    panic!("{args:?}")
                };
                let Value::Vec3(px, py, _) = at else { panic!() };
                block_node((x - px, y - py), *n as usize)
                    .map(|(a, b, heading)| {
                        vec![Value::Vec3(px + a, py + b, 0.0), Value::Float(heading)]
                    })
                    .unwrap_or_else(|| vec![Value::Nil, Value::Str("no road node".into())])
            }
            _ => vec![],
        })
    }
}

/// The n-th closest road node to `to`: one lane clockwise around a block of 120 m with the
/// player in the middle, a node every 10 m. The heading is degrees, 0 along +y.
fn block_node(to: (f64, f64), n: usize) -> Option<(f64, f64, f64)> {
    let mut nodes: Vec<(f64, f64, f64)> = (-5..=5)
        .map(|i| i as f64 * 10.0)
        .flat_map(|d| {
            [
                (-60.0, d, 0.0),
                (d, 60.0, 270.0),
                (60.0, -d, 180.0),
                (-d, -60.0, 90.0),
            ]
        })
        .collect();
    let distance = |p: &(f64, f64, f64)| (p.0 - to.0).hypot(p.1 - to.1);
    nodes.sort_by(|a, b| distance(a).total_cmp(&distance(b)));
    nodes.get(n - 1).copied()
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

fn scripts_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../launcher/nativ64_launcher/scripts")
}

fn read(name: &str) -> String {
    std::fs::read_to_string(scripts_dir().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// Run an example until it ends, then run its undo list. A game frame is 20 ms.
fn run(e: &mut Engine, h: &mut FakeHost, name: &str) {
    e.load_script(h, name, &read(name))
        .unwrap_or_else(|err| panic!("{name}: {err}"));
    for _ in 0..20_000 {
        if e.thread_count() == 0 {
            e.run_undo(h);
            return;
        }
        h.time_ms += 20;
        let report = e.tick(h);
        assert!(
            report.errors.is_empty() && report.limit.is_none(),
            "{name}: {report:?}"
        );
    }
    panic!("{name} did not end");
}

fn count(h: &FakeHost, name: &str) -> usize {
    h.own_calls.iter().filter(|n| *n == name).count()
}

#[test]
fn hello_prints_a_line_every_two_seconds() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    e.load_script(&mut h, "hello.lua", &read("hello.lua"))
        .unwrap();
    for _ in 0..450 {
        h.time_ms += 20;
        e.tick(&mut h);
    }
    // 9 s of game time: the lines at 0, 2, 4, 6 and 8 s.
    assert_eq!(
        h.log,
        ["hello 1", "hello 2", "hello 3", "hello 4", "hello 5"]
    );
}

#[test]
fn camera_path_flies_and_hands_the_camera_back() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    run(&mut e, &mut h, "camera_path.lua");
    assert_eq!(count(&h, "cam_create"), 1);
    assert_eq!(
        count(&h, "cam_destroy"),
        1,
        "the path destroys its own camera"
    );
    assert!(count(&h, "cam_coord") > 100, "one move per frame for 8 s");
    assert!(
        h.log.iter().any(|l| l.starts_with("the path is ")),
        "{:?}",
        h.log
    );
    assert_eq!(h.log.last().unwrap(), "camera_path done");
}

#[test]
fn camera_orbit_ends_and_destroys_its_camera() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    run(&mut e, &mut h, "camera_orbit.lua");
    assert_eq!(count(&h, "cam_create"), 1);
    assert!(count(&h, "cam_destroy") >= 1);
    assert_eq!(h.log.last().unwrap(), "camera_orbit done");
}

#[test]
fn show_visits_each_time_of_day_and_ends_with_the_camera_shown() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    run(&mut e, &mut h, "show.lua");
    assert_eq!(count(&h, "player_look"), 4);
    assert_eq!(count(&h, "cam_create"), 1);
    assert_eq!(count(&h, "clock_set"), 4);
    assert_eq!(count(&h, "weather_set"), 2);
    assert_eq!(count(&h, "focus_clear"), 1, "the path releases the focus");
    assert_eq!(h.log.last().unwrap(), "show done");
}

#[test]
fn noon_view_sets_the_world_and_prints_the_state() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    run(&mut e, &mut h, "noon_view.lua");
    assert_eq!(count(&h, "clock_set"), 1);
    assert_eq!(count(&h, "clock_pause"), 1);
    assert_eq!(count(&h, "weather_set"), 1);
    assert_eq!(count(&h, "player_look"), 1);
    assert_eq!(h.log.last().unwrap(), "end");
}

#[test]
fn default_benchmark_measures_the_window_between_two_pictures() {
    let expected = [
        ("shot", "window-start"),
        ("section_begin", "window"),
        ("section_end", "window"),
        ("shot", "window-end"),
    ]
    .map(|(k, n)| (k.to_string(), n.to_string()));
    // The defaults of the script: 30 s warm-up, 60 s at 6 degrees per second.
    let (mut e, mut h) = (engine(), FakeHost::default());
    run(&mut e, &mut h, "default_benchmark.lua");
    assert_eq!(h.events, expected);
    assert_eq!(
        h.looks.len(),
        3001,
        "one look per 20 ms frame of 60 s, and the first"
    );
    // The launcher's values in front of the first line: no warm-up, 2 s, no turn.
    let (mut e, mut h) = (engine(), FakeHost::default());
    let text = format!(
        "bench.options = {{seconds = 2.0, warmup = 0.0, turn = 0.0}} {}",
        read("default_benchmark.lua")
    );
    e.load_script(&mut h, "default_benchmark.lua", &text)
        .unwrap();
    while e.thread_count() > 0 {
        h.time_ms += 20;
        assert!(e.tick(&mut h).errors.is_empty());
    }
    assert_eq!(h.events, expected);
    assert!(h.looks.is_empty(), "turn 0 stands still");
    assert!(h.time_ms <= 2100, "{} ms", h.time_ms);
}

#[test]
fn five_places_measures_three_sections_at_each_place_with_pictures_between_them() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    run(&mut e, &mut h, "five_places.lua");
    assert_eq!(count(&h, "weather_set"), 1);
    assert_eq!(count(&h, "clock_set"), 5);
    assert_eq!(count(&h, "player_place"), 5);
    let mut expected = Vec::new();
    for place in ["place1", "place2", "place3", "place4", "place5"] {
        expected.push(("note".to_string(), format!("{place}: steady after 4.0 s")));
        expected.push(("shot".to_string(), place.to_string()));
        for section in ["still", "turn_right", "turn_left"] {
            for kind in ["section_begin", "section_end"] {
                expected.push((kind.to_string(), format!("{place}_{section}")));
            }
        }
    }
    assert_eq!(h.events, expected);
    // Each turn is one full turn in 10 s of 20 ms frames: 500 steps of 0.72 degrees.
    assert_eq!(h.looks.len(), 5 * 2 * 501);
    let step = (h.looks[0] - h.looks[1]).to_degrees();
    assert!((step - 0.72).abs() < 1e-9, "{step}");
}

#[test]
fn free_camera_tour_measures_the_same_drive_in_five_sections() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    run(&mut e, &mut h, "free_camera_tour.lua");
    assert_eq!(count(&h, "player_place"), 1);
    assert_eq!(count(&h, "cam_create"), 1);
    assert_eq!(count(&h, "weather_set"), 4, "clear, fog, clear, rain");
    assert!(h.events[0].1.starts_with("drive: "), "{:?}", h.events[0]);
    let sections = [
        "road_clear_a",
        "road_fog",
        "road_people2",
        "road_clear_b",
        "road_rain",
    ];
    let expected: Vec<_> = sections
        .iter()
        .flat_map(|s| {
            ["section_begin", "section_end", "shot"].map(|k| (k.to_string(), s.to_string()))
        })
        .collect();
    assert_eq!(h.events[1..], expected);
    assert_eq!(h.notices.last().unwrap(), "Benchmark done");
}

#[test]
fn defer_cleanup_runs_the_deferred_functions_in_reverse_order_after_the_script() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    run(&mut e, &mut h, "defer_cleanup.lua");
    let at = |text: &str| {
        h.log
            .iter()
            .position(|l| l.contains(text))
            .unwrap_or_else(|| panic!("{text}: {:?}", h.log))
    };
    assert!(at("end of the script") < at("this runs first"));
    assert!(at("this runs first") < at("the clock was 08:30"));
}

#[test]
fn raw_native_calls_by_id_with_the_entity_of_the_first_call() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    run(&mut e, &mut h, "raw_native.lua");
    assert_eq!(h.native_calls.len(), 2);
    assert_eq!(
        h.native_calls[1],
        (0xd1f0_e988_2bd4_2914, vec![Value::Entity([1, 2])])
    );
    assert_eq!(h.log, ["the player entity exists:\ttrue"]);
}

#[test]
fn named_native_example_runs_with_the_example_name_file() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    let names = read("names.example.tsv");
    assert_eq!(e.load_names(&h, &names), Ok(2));
    run(&mut e, &mut h, "named_native.lua");
    assert_eq!(h.native_calls.len(), 2);
    assert_eq!(h.log, ["the player entity exists:\ttrue"]);
}

#[test]
fn the_example_name_file_has_only_names_of_our_own() {
    let entries = parse_names(&read("names.example.tsv")).unwrap();
    assert!(
        entries.iter().all(|n| n.name.starts_with("my_")),
        "{entries:?}"
    );
}

/// Every Lua file in the folder has a test above: a new example needs a new test.
#[test]
fn free_camera_flies_saves_removes_and_ends_with_escape() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    h.stick_y = 1.0; // full forward on the left stick
    h.mouse_x = 5.0; // turns right
    h.presses = vec![
        (1000, "F"),
        (2000, "pad.A"),
        (2500, "BACKSPACE"),
        (3000, "G"),
        (6000, "ESC"),
    ];
    run(&mut e, &mut h, "free_camera.lua");
    assert_eq!(count(&h, "input_grab"), 1);
    assert_eq!(
        count(&h, "player_place"),
        1,
        "G puts the player at the camera"
    );
    let Some(Value::Vec3(_, _, z)) = h.placed else {
        panic!()
    };
    assert_eq!(z, 13.0, "on the ground, not in the air");
    // Point 2 was removed again; point 1 stays in the file.
    assert_eq!(h.points.len(), 1);
    assert_eq!(h.points[0].0, 1);
    assert!(
        h.log
            .iter()
            .any(|l| l.starts_with("{ at = vector3(") && l.ends_with("-- point 1")),
        "{:?}",
        h.log
    );
    assert!(h.log.iter().any(|l| l == "point 2 removed"), "{:?}", h.log);
    // The camera moved forward along +y (heading 0) and turned right (the heading went down).
    let Value::Vec3(_, y, _) = h.points[0].1 else {
        panic!()
    };
    assert!(y > 200.0, "{y}");
    let Value::Vec3(_, _, heading) = h.points[0].2 else {
        panic!()
    };
    assert!(heading > 180.0 && heading < 360.0, "{heading}");
    // The screen shows the controls once for 8 s, here both blocks (no device known yet), then
    // the results.
    assert_eq!(h.notice_seconds[0], 8.0);
    assert_eq!(h.notices[0], [PAD_CONTROLS, KEYS_CONTROLS].join("\n"));
    assert_eq!(
        h.notices
            .iter()
            .filter(|n| n.starts_with("Freeroam camera"))
            .count(),
        1,
        "once per start"
    );
    for line in [
        "Point 1 saved",
        "Point 2 saved",
        "Point 2 removed",
        "Player put on the ground below the camera",
    ] {
        assert!(
            h.notices.iter().any(|n| n == line),
            "{line}: {:?}",
            h.notices
        );
    }
    // With left and right inverted, the same mouse motion turns left.
    let (mut e, mut h) = (engine(), FakeHost::default());
    (h.mouse_x, h.inverted) = (5.0, true);
    h.presses = vec![(1000, "F"), (2000, "ESC")];
    run(&mut e, &mut h, "free_camera.lua");
    let Value::Vec3(_, _, heading) = h.points[0].2 else {
        panic!()
    };
    assert!(heading > 0.0 && heading < 180.0, "{heading}");
}

/// The controls that free_camera.lua shows, as its loop reads them.
const KEYS_CONTROLS: &str = "Freeroam camera: keyboard and mouse
W / S  forward, back     A / D  left, right
Space  up     Left Ctrl  down     Mouse  look
Left Shift  faster     Q / E or mouse wheel  field of view
F  save a point     Backspace  remove the last point
G  player to the ground below     Esc or X  end";
const PAD_CONTROLS: &str = "Freeroam camera: pad
Left stick  move     Right stick  look
RT  up     LT  down     LB  slower     RB  faster
D-pad up / down  field of view
A  save a point     Y  player to the ground below     B  end";

#[test]
fn free_camera_shows_the_controls_of_the_device_used_last_within_the_notice_limits() {
    for (device, shown) in [(Some("pad"), PAD_CONTROLS), (Some("keys"), KEYS_CONTROLS)] {
        let (mut e, mut h) = (
            engine(),
            FakeHost {
                device,
                ..FakeHost::default()
            },
        );
        h.presses = vec![(100, "ESC")];
        run(&mut e, &mut h, "free_camera.lua");
        assert_eq!(h.notices[0], shown);
    }
    // Both blocks together stay within the limits of notice: 12 lines of 80 characters.
    let both = [PAD_CONTROLS, KEYS_CONTROLS].join("\n");
    assert!(both.lines().count() <= 12 && both.lines().all(|l| l.chars().count() <= 80));
}

#[test]
fn free_camera_starts_at_the_saved_point_of_its_start_value() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    h.points = vec![(
        7,
        Value::Vec3(1.0, 2.0, 3.0),
        Value::Vec3(-10.0, 0.0, 90.0),
        Value::Float(40.0),
    )];
    h.next_point = 7;
    h.presses = vec![(20, "F"), (100, "ESC")];
    e.set_args(&[("point".into(), "7".into())]);
    run(&mut e, &mut h, "free_camera.lua");
    let saved = &h.points[1];
    assert_eq!(
        (&saved.1, &saved.2, &saved.3),
        (
            &Value::Vec3(1.0, 2.0, 3.0),
            &Value::Vec3(-10.0, 0.0, 90.0),
            &Value::Float(40.0)
        )
    );
    let (mut e, mut h) = (engine(), FakeHost::default());
    e.set_args(&[("point".into(), "9".into())]);
    let err = e
        .load_script(&mut h, "free_camera.lua", &read("free_camera.lua"))
        .unwrap_err();
    assert!(err.contains("no saved point 9"), "{err}");
}

#[test]
fn play_points_plays_the_saved_points_and_needs_two() {
    let (mut e, mut h) = (engine(), FakeHost::default());
    h.points = (1..=3)
        .map(|i| {
            (
                i,
                Value::Vec3(i as f64 * 10.0, 0.0, 5.0),
                Value::Vec3(0.0, 0.0, 90.0),
                Value::Float(50.0),
            )
        })
        .collect();
    run(&mut e, &mut h, "play_points.lua");
    assert_eq!(count(&h, "cam_create"), 1);
    assert!(count(&h, "cam_coord") > 100, "{}", count(&h, "cam_coord"));
    assert!(h.log.iter().any(|l| l == "playing 3 points"));
    // The start value `seconds` makes the path shorter: fewer frames of 20 ms.
    let points = h.points.clone();
    let (mut e, mut h) = (
        engine(),
        FakeHost {
            points,
            ..FakeHost::default()
        },
    );
    e.set_args(&[("seconds".into(), "2".into())]);
    run(&mut e, &mut h, "play_points.lua");
    assert!(count(&h, "cam_coord") < 200, "{}", count(&h, "cam_coord"));
    let (mut e, mut h) = (engine(), FakeHost::default());
    let err = e
        .load_script(&mut h, "play_points.lua", &read("play_points.lua"))
        .unwrap_err();
    assert!(err.contains("at least 2"), "{err}");
}

#[test]
fn every_shipped_example_is_tested() {
    let tested = [
        "hello.lua",
        "camera_path.lua",
        "camera_orbit.lua",
        "noon_view.lua",
        "five_places.lua",
        "free_camera_tour.lua",
        "show.lua",
        "default_benchmark.lua",
        "defer_cleanup.lua",
        "raw_native.lua",
        "named_native.lua",
        "free_camera.lua",
        "play_points.lua",
    ];
    let mut found: Vec<String> = std::fs::read_dir(scripts_dir())
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| n.ends_with(".lua"))
        .collect();
    found.sort();
    let mut expected: Vec<String> = tested.iter().map(|s| s.to_string()).collect();
    expected.sort();
    assert_eq!(found, expected);
}
