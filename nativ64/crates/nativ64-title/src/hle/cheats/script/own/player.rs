//! The player: its position, its place and the gameplay camera's view.
//!
//! `player_place` and `player_return` run the code of the bookmark pick ([`moves::place_mover`]).
//! `player_places` reads the bookmark file of the Cheats page.

use nativ64_script::{Call, Need, Undo, Value as LuaValue};

use super::{Answer, Cx, typed};
use crate::hle::cheats::Position;
use crate::hle::cheats::script::{lua, moves};
use crate::hle::natives::Kind::Float;
use crate::hle::natives::Value;
use crate::tables::cheats::script::Native;

/// The third cell of the gameplay camera request. The title resets the cell to -1.0, which
/// means "no request". The value 1.0 as the plain blend is not confirmed.
const LOOK_BLEND: f32 = 1.0;
use moves::COORDINATE_LIMIT;
/// One full turn in degrees: a heading is in [0, 360).
const FULL_TURN_DEG: f64 = 360.0;

/// Checks the destination of `player_place`: coordinates in metres and a heading in degrees
/// from 0 up to 360.
fn destination(xyz: [f64; 3], heading_deg: f64) -> Result<Position, String> {
    in_world(xyz)?;
    if !heading_deg.is_finite() {
        return Err(format!("heading {heading_deg} is not a finite number"));
    }
    if !(0.0..FULL_TURN_DEG).contains(&heading_deg) {
        return Err(format!("heading {heading_deg} is not in 0..360 degrees"));
    }
    Ok(Position {
        xyz,
        heading: Some((heading_deg as f32).to_radians()),
    })
}

/// Checks coordinates in metres.
pub(super) fn in_world(xyz: [f64; 3]) -> Result<(), String> {
    for (value, name) in xyz.iter().zip(["x", "y", "z"]) {
        if !value.is_finite() {
            return Err(format!("{name} {value} is not a finite number"));
        }
        if value.abs() > COORDINATE_LIMIT {
            return Err(format!("{name} {value} is outside +-{COORDINATE_LIMIT}"));
        }
    }
    Ok(())
}

/// `player_ped()`: the player ped. The camera library uses it for the focus.
pub(super) fn ped(cx: &Cx, _: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    let ped = cx.native(Native::Ped, vec![])?;
    Ok(ped.into_iter().map(lua::from_native).collect())
}

/// `player_pos()`: the position of the player or of its vehicle, and the heading in degrees.
pub(super) fn pos(cx: &Cx, _: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    let b = cx.turn()?.bindings;
    let mover = b.mover().ok_or("Player not available.")?;
    let at = b.position(mover).ok_or("Position not available.")?;
    let heading = at.heading.map_or(0.0, |h| f64::from(h).to_degrees());
    Ok(vec![
        LuaValue::Vec3(at.xyz[0], at.xyz[1], at.xyz[2]),
        LuaValue::Float(heading),
    ])
}

/// `player_place(position, heading, stay)`: the heading in degrees from 0 up to 360. With `stay`
/// true the move gets no undo entry: the player stays there after the script.
pub(super) fn place(cx: &Cx, args: &[LuaValue], undo: &mut Vec<Undo>) -> Answer {
    let (x, y, z, heading, stay) = match args {
        [LuaValue::Vec3(x, y, z), heading] => (x, y, z, heading, false),
        [LuaValue::Vec3(x, y, z), heading, LuaValue::Bool(stay)] => (x, y, z, heading, *stay),
        _ => return Err("it takes a vector3, a heading in degrees and true or false".into()),
    };
    let heading = match heading {
        LuaValue::Float(f) => *f,
        LuaValue::Int(i) => *i as f64,
        _ => return Err("the heading is not a number".into()),
    };
    let dest = destination([*x, *y, *z], heading)?;
    let turn = cx.turn()?;
    let mover = turn.bindings.mover().ok_or("Player not available.")?;
    let mut origin = None;
    moves::place_mover(turn, mover, dest, |o| origin = Some(o))?;
    if let Some(o) = origin.filter(|_| !stay) {
        let back = vec![
            LuaValue::Vec3(o.xyz[0], o.xyz[1], o.xyz[2]),
            LuaValue::Float(f64::from(o.heading.unwrap_or(0.0))),
        ];
        undo.push(
            Undo::call("player position", Call::new("player_return", back))
                .needs(Need::Player)
                .of_session()
                .key("player position"),
        );
    }
    Ok(Vec::new())
}

/// `player_return(position, heading)`: the undo of `player_place`. The heading is in radians.
pub(super) fn return_to(cx: &Cx, args: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    let [LuaValue::Vec3(x, y, z), LuaValue::Float(heading)] = args else {
        return Err("it takes a vector3 and a heading in radians".into());
    };
    let turn = cx.turn()?;
    let mover = turn.bindings.mover().ok_or("Player not available.")?;
    let dest = Position {
        xyz: [*x, *y, *z],
        heading: Some(*heading as f32),
    };
    moves::place_mover(turn, mover, dest, |_| ())?;
    Ok(Vec::new())
}

/// `player_loaded()`: whether the area around the player is loaded, and the player's position.
pub(super) fn loaded(cx: &Cx, _: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    let b = cx.turn()?.bindings;
    let mover = b.mover().ok_or("Player not available.")?;
    let loaded = b.call(Native::Loaded, &mover.0)[0] != 0;
    let at = b.position(mover).ok_or("Position not available.")?.xyz;
    Ok(vec![
        LuaValue::Bool(loaded),
        LuaValue::Vec3(at[0], at[1], at[2]),
    ])
}

/// `player_ground(position)`: the height of the first ground below the position, or nil when the
/// title finds none. The title knows only the ground of loaded places.
pub(super) fn ground(cx: &Cx, args: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    let [LuaValue::Vec3(x, y, z)] = args else {
        return Err("it takes a vector3".into());
    };
    let point = destination([*x, *y, *z], 0.0)?.xyz.map(|v| v as f32);
    let b = cx.turn()?.bindings;
    if !b.has(Native::Ground) {
        return Err("the ground native is not proven in this build".into());
    }
    Ok(vec![b.ground(point).map_or(LuaValue::Nil, |h| LuaValue::Float(h.into()))])
}

/// `player_waypoint()`: the map's waypoint as a vector3, or nil when no waypoint is set.
pub(super) fn waypoint(cx: &Cx, _: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    let b = cx.turn()?.bindings;
    if ![Native::WaypointActive, Native::WaypointCoords].into_iter().all(|n| b.has(n)) {
        return Err("the waypoint natives are not proven in this build".into());
    }
    Ok(vec![match b.waypoint()? {
        Some([x, y, z]) => LuaValue::Vec3(x.into(), y.into(), z.into()),
        None => LuaValue::Nil,
    }])
}

/// `player_places()`: the bookmarks, three values each: the number, the position and the
/// heading in degrees (nil without a heading).
pub(super) fn places(_: &Cx, _: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    let mut values = Vec::new();
    for (id, at) in crate::hle::settings::saved_places()? {
        let id = i64::try_from(id).map_err(|_| format!("bookmark number {id} is too large"))?;
        values.push(LuaValue::Int(id));
        values.push(LuaValue::Vec3(at.xyz[0], at.xyz[1], at.xyz[2]));
        values.push(at.heading.map_or(LuaValue::Nil, |h| LuaValue::Float(f64::from(h).to_degrees())));
    }
    Ok(values)
}

/// `player_look(heading, pitch)`: the world heading and the pitch of the gameplay camera, in
/// radians. It is a one-time request, so the script does not call it in each frame.
///
/// CAM_SET_GAMEPLAY_HEADING_AND_PITCH (handler 0x422cd30) passes the heading to 0x1b43e50 and
/// the pitch to 0x1b43db0. The title wraps the heading into one turn. The camera update
/// (0xd54460) clamps the pitch to +-pi/2. With the last cell false, the handler runs the camera
/// update at once.
pub(super) fn look(cx: &Cx, args: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    let a = typed(args, &[Float, Float])?;
    cx.run(
        Native::LookHeadingPitch,
        vec![
            a[0].clone(),
            a[1].clone(),
            Value::Float(LOOK_BLEND),
            Value::Bool(false),
        ],
    )
}
