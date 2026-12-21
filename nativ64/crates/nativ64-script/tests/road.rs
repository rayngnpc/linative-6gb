//! lua/road.lua against a stand-in host whose road network is a grid: straight roads every
//! [`GRID`] metres in x and in y with one lane for each way, a divided road, and a node every
//! [`NODE`] metres along each lane.

use nativ64_script::{Engine, Host, Limits, Refusal, Undo, Value};

/// Metres between two parallel roads, and between two nodes of a lane.
const GRID: f64 = 100.0;
const NODE: f64 = 10.0;
/// The loaded part of the grid: from -REACH to REACH in x and y.
const REACH: f64 = 500.0;
/// Each road has one lane for each way, LANE metres right of its centre line in the drive
/// direction, as the title's nodes. The divided road at y = DIVIDED_Y has its carriageways
/// DIVIDED_LANE metres from the centre line.
const LANE: f64 = 3.0;
const DIVIDED_Y: f64 = 200.0;
const DIVIDED_LANE: f64 = 10.0;
/// The stand-in answers from the nodes within this distance.
const NEAR: f64 = 60.0;

#[derive(Default)]
struct Grid {
    calls: usize,
}

/// Every node of the grid with the drive direction of its lane in degrees: 0 along +y, 90
/// along -x, 180 along -y, 270 along +x.
fn nodes() -> Vec<(f64, f64, f64)> {
    let steps = (2.0 * REACH / NODE) as i64;
    let lines = (2.0 * REACH / GRID) as i64;
    let mut all = Vec::new();
    for l in 0..=lines {
        let fixed = -REACH + l as f64 * GRID;
        let offset = if fixed == DIVIDED_Y {
            DIVIDED_LANE
        } else {
            LANE
        };
        for s in 0..=steps {
            let along = -REACH + s as f64 * NODE;
            all.push((fixed + LANE, along, 0.0)); // a road along y: north lane east of the line
            all.push((fixed - LANE, along, 180.0));
            all.push((along, fixed + offset, 90.0)); // a road along x: west lane north of the line
            all.push((along, fixed - offset, 270.0));
        }
    }
    all
}

/// The centre line of the road that the point (x, y) of heading h lies on, and its lane offset.
fn lane_of(x: f64, y: f64, h: f64) -> Option<f64> {
    let h = h.rem_euclid(360.0).round();
    let off = |v: f64| v - (v / GRID).round() * GRID;
    match h as i64 {
        0 => Some(off(x)),
        180 => Some(-off(x)),
        90 => Some(off(y)),
        270 => Some(-off(y)),
        _ => None,
    }
}

impl Host for Grid {
    fn call_native(&mut self, _id: u64, _args: &[Value]) -> Result<Vec<Value>, Refusal> {
        Ok(vec![])
    }
    fn game_time_ms(&self) -> u64 {
        0
    }
    fn log(&mut self, _line: &str) {}
    fn call_own(
        &mut self,
        name: &str,
        args: &[Value],
        _undo: &mut Vec<Undo>,
    ) -> Result<Vec<Value>, Refusal> {
        assert_eq!(name, "road_node");
        self.calls += 1;
        let [Value::Vec3(x, y, _), Value::Int(n)] = args else {
            panic!("{args:?}")
        };
        if x.abs() > REACH + GRID || y.abs() > REACH + GRID {
            return Ok(vec![
                Value::Nil,
                Value::Str("no road node is loaded near this place".into()),
            ]);
        }
        // The nodes within NEAR metres, closest first: the n-th closest of the whole grid when
        // n is small, and fast enough for paths of 2 km.
        static ALL: std::sync::OnceLock<Vec<(f64, f64, f64)>> = std::sync::OnceLock::new();
        let d = |&(a, b, _): &(f64, f64, f64)| (a - x).powi(2) + (b - y).powi(2);
        let mut near: Vec<_> = ALL
            .get_or_init(nodes)
            .iter()
            .copied()
            .filter(|p| d(p) <= NEAR * NEAR)
            .collect();
        near.sort_by(|p, q| {
            d(p).total_cmp(&d(q))
                .then(p.0.total_cmp(&q.0))
                .then(p.1.total_cmp(&q.1))
        });
        let Some(&(a, b, h)) = near.get((*n as usize).max(1) - 1) else {
            return Ok(vec![
                Value::Nil,
                Value::Str("no road node is loaded near this place".into()),
            ]);
        };
        Ok(vec![Value::Vec3(a, b, 0.0), Value::Float(h)])
    }
}

/// The time of one eval: the stand-in's grid is a slow search, the title's index is not.
const BUDGET: std::time::Duration = std::time::Duration::from_secs(10);

fn engine() -> Engine {
    let mut e = Engine::new(Limits {
        tick_budget: BUDGET,
        ..Limits::default()
    });
    e.define_own("road_node");
    e
}

/// The path of `options` as "x,y,z,heading" points, one per line, or the error.
fn path(e: &mut Engine, h: &mut Grid, options: &str) -> Result<String, String> {
    e.eval(
        h,
        &format!(
            "local p, why = road.path{{ {options} }} \
             if p == nil then return 'nil: ' .. why end \
             local out = {{}} \
             for _, q in ipairs(p) do out[#out + 1] = string.format('%g,%g,%g,%g', q.at.x, q.at.y, q.at.z, q.rot.z) end \
             return table.concat(out, '\\n')"
        ),
    )
}

fn points(text: &str) -> Vec<[f64; 4]> {
    text.lines()
        .map(|l| {
            let v: Vec<f64> = l.split(',').map(|n| n.parse().unwrap()).collect();
            [v[0], v[1], v[2], v[3]]
        })
        .collect()
}

/// The drive direction of the step from a to b, in degrees like the node headings.
fn step_heading(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    (-(b[0] - a[0]))
        .atan2(b[1] - a[1])
        .to_degrees()
        .rem_euclid(360.0)
}

/// Whether (x, y) is within `reach` metres of a crossing of two roads.
fn near_crossing(x: f64, y: f64, reach: f64) -> bool {
    let off = |v: f64| (v - (v / GRID).round() * GRID).abs();
    off(x) <= reach && off(y) <= reach
}

fn length_of(p: &[[f64; 4]]) -> f64 {
    p.windows(2)
        .map(|w| ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt())
        .sum()
}

#[test]
fn a_path_keeps_its_lane_turns_only_at_crossings_and_is_the_same_each_time() {
    let (mut e, mut h) = (engine(), Grid::default());
    let options = "from = vector3(3, 5, 0), heading = 0, length = 500, step = 20, height = 2";
    let first = path(&mut e, &mut h, options).unwrap();
    let p = points(&first);
    assert!(length_of(&p) >= 450.0, "{first}");
    let mut turns = 0;
    for w in p.windows(2) {
        assert_eq!(w[1][2], 2.0, "the height above the road");
        let drive = step_heading(&w[0], &w[1]);
        let on_lane = (drive.round() as i64) % 90 == 0
            && lane_of(w[1][0], w[1][1], drive.round()).is_some_and(|l| l > 0.0)
            && lane_of(w[0][0], w[0][1], drive.round()).is_some_and(|l| l > 0.0);
        if !on_lane {
            // A turn: it starts and ends near a crossing, and does not cut through a block.
            turns += 1;
            let reach = 2.0 * NODE + DIVIDED_LANE + LANE; // a step and the widest carriageway
            assert!(
                near_crossing(w[0][0], w[0][1], reach) && near_crossing(w[1][0], w[1][1], reach),
                "off the lane away from a crossing: {:?} to {:?}\n{first}",
                w[0],
                w[1]
            );
        }
    }
    assert!(turns >= 2, "turns at crossings: {turns}\n{first}");
    assert_eq!(
        path(&mut e, &mut h, options).unwrap(),
        first,
        "the same start gives the same path"
    );
}

#[test]
fn straight_keeps_one_lane_through_the_crossings() {
    let (mut e, mut h) = (engine(), Grid::default());
    let p = points(
        &path(
            &mut e,
            &mut h,
            "from = vector3(3, 0, 0), heading = 0, length = 2000, turn = 'straight'",
        )
        .unwrap(),
    );
    let along: Vec<_> = p.iter().take_while(|q| q[1] < REACH).collect();
    assert!(
        along.len() > 20 && along.iter().all(|q| q[0] == LANE && q[3] == 0.0),
        "{p:?}"
    );
}

#[test]
fn a_path_on_the_divided_road_stays_on_its_carriageway() {
    let (mut e, mut h) = (engine(), Grid::default());
    // Westbound on the north carriageway of the divided road, without turns.
    let text = path(
        &mut e,
        &mut h,
        &format!(
            "from = vector3(-50, {}, 0), heading = 90, length = 400, turn = 'straight'",
            DIVIDED_Y + DIVIDED_LANE
        ),
    )
    .unwrap();
    let p = points(&text);
    assert!(length_of(&p) >= 380.0, "{text}");
    assert!(
        p.iter().all(|q| q[1] == DIVIDED_Y + DIVIDED_LANE),
        "left the carriageway: {text}"
    );
    // The start heading picks the way: eastbound starts on the south carriageway.
    let text = path(
        &mut e,
        &mut h,
        &format!(
            "from = vector3(-50, {}, 0), heading = 270, length = 300, turn = 'straight'",
            DIVIDED_Y
        ),
    )
    .unwrap();
    assert!(
        points(&text)
            .iter()
            .all(|q| q[1] == DIVIDED_Y - DIVIDED_LANE),
        "{text}"
    );
}

#[test]
fn a_place_without_loaded_nodes_gives_nil_and_the_reason() {
    let (mut e, mut h) = (engine(), Grid::default());
    assert_eq!(
        path(&mut e, &mut h, "from = vector3(5000, 5000, 0)"),
        Ok("nil: no road node is loaded near this place".into())
    );
    assert_eq!(
        e.eval(
            &mut h,
            "local n, why = road.node(vector3(5000, 0, 0)) return tostring(n) .. ' ' .. why"
        ),
        Ok("nil no road node is loaded near this place".into())
    );
    let node = e.eval(&mut h, "local n = road.node(vector3(4, 33, 0), 2) return string.format('%g %g %g', n.at.x, n.at.y, n.heading)");
    assert_eq!(node, Ok("3 40 0".into()));
    for (line, why) in [
        ("road.node(1)", "needs a vector3"),
        (
            "road.node(vector3(0,0,0), 0)",
            "n must be an integer from 1",
        ),
        (
            "road.path{ from = vector3(0,0,0), turn = 'up' }",
            "turn must be",
        ),
        ("road.path{ from = vector3(0,0,0), step = 0 }", "above 0"),
    ] {
        let err = e.eval(&mut h, line).unwrap_err();
        assert!(err.contains(why), "{line}: {err}");
    }
}

/// The numbers of a comma list.
fn numbers(text: &str) -> Vec<f64> {
    text.split(',').map(|n| n.parse().unwrap()).collect()
}

#[test]
fn a_loop_goes_around_a_block_in_the_drive_direction_and_is_the_same_each_time() {
    let (mut e, mut h) = (engine(), Grid::default());
    let line = "local p, length = road.loop{ at = vector3(50, 50, 0), radius = 150 } \
                local out = {} \
                for _, q in ipairs(p) do out[#out + 1] = string.format('%g,%g,0,0', q.x, q.y) end \
                return length .. '\\n' .. table.concat(out, '\\n')";
    let first = e.eval(&mut h, line).unwrap();
    let (length, rest) = first.split_once('\n').unwrap();
    // The inner lanes of a block: a little shorter than its centre lines.
    let length: f64 = length.parse().unwrap();
    assert!((350.0..=4.0 * GRID).contains(&length), "{first}");
    let mut p = points(rest);
    p.push(p[0]);
    let mut turned = 0.0;
    for w in p.windows(3) {
        let (a, b) = (step_heading(&w[0], &w[1]), step_heading(&w[1], &w[2]));
        turned += (b - a + 180.0).rem_euclid(360.0) - 180.0;
        assert!(
            lane_of(w[1][0], w[1][1], a.round()).is_some_and(|l| l > 0.0),
            "off the lane: {w:?}"
        );
    }
    assert!(turned <= -270.0, "right turns only: {turned}\n{first}");
    assert_eq!(e.eval(&mut h, line).unwrap(), first);
}

#[test]
fn a_place_without_a_loop_gives_nil_and_the_reason() {
    let (mut e, mut h) = (engine(), Grid::default());
    for (at, options, why) in [
        ("5000, 5000, 0", "", "no road node is loaded"),
        (
            "50, 50, 0",
            ", min_length = 5000, max_length = 6000",
            "no loop of this length",
        ),
    ] {
        let line = format!(
            "local p, why = road.loop{{ at = vector3({at}), radius = 150{options} }} return tostring(p) .. ' ' .. why"
        );
        let got = e.eval(&mut h, &line).unwrap();
        assert!(got.starts_with("nil ") && got.contains(why), "{got}");
    }
    for (line, why) in [
        ("road.loop{}", "needs a table"),
        (
            "road.loop{ at = vector3(0,0,0), radius = 'x' }",
            "radius must be a number",
        ),
        ("road.lap({})", "3 points or more"),
        (
            "road.lap({vector3(0,0,0), vector3(9,0,0), vector3(9,9,0)}, { speed = 0 })",
            "above 0",
        ),
    ] {
        let err = e.eval(&mut h, line).unwrap_err();
        assert!(err.contains(why), "{line}: {err}");
    }
}

#[test]
fn a_lap_keeps_its_speed_limits_and_starts_again_without_a_jump() {
    let (mut e, mut h) = (engine(), Grid::default());
    // A square of 200 m with a point every 20 m, probed every 0.1 s past the end of one round.
    let text = e
        .eval(
            &mut h,
            "local square = {} \
             for i = 0, 9 do square[#square + 1] = vector3(0, i * 20, 0) end \
             for i = 0, 9 do square[#square + 1] = vector3(i * 20, 200, 0) end \
             for i = 0, 9 do square[#square + 1] = vector3(200, 200 - i * 20, 0) end \
             for i = 0, 9 do square[#square + 1] = vector3(200 - i * 20, 0, 0) end \
             local lap = road.lap(square, { speed = 12, height = 2, turn_seconds = 5 }) \
             local out = { string.format('%g,%g,0,0', lap.seconds, lap.length) } \
             for i = 0, math.ceil(lap.seconds * 10) + 20 do \
                 local at, rot = lap:pose(i / 10) \
                 out[#out + 1] = string.format('%.6f,%.6f,%.6f,%.6f', at.x, at.y, at.z, rot.z) \
             end \
             return table.concat(out, '\\n')",
        )
        .unwrap();
    let (head, rest) = text.split_once('\n').unwrap();
    let [seconds, length, ..] = numbers(head)[..] else {
        panic!("{head}")
    };
    assert!(
        length >= 780.0 && seconds > length / 12.0,
        "corners take time: {length} m in {seconds} s"
    );
    let p = points(rest);
    let mut slowest = f64::MAX;
    for w in p.windows(2) {
        let speed = length_of(w) / 0.1;
        assert!(speed <= 12.0 * 1.05, "{speed} m/s: {w:?}");
        slowest = slowest.min(speed);
        let turn = (w[1][3] - w[0][3] + 180.0).rem_euclid(360.0) - 180.0;
        assert!(turn.abs() < 20.0, "the view jumps {turn} degrees: {w:?}");
        assert!((w[0][2] - 2.0).abs() < 1e-6, "height");
    }
    assert!(
        slowest > 1.0 && slowest < 10.0,
        "it slows down in the corners: {slowest}"
    );
}
