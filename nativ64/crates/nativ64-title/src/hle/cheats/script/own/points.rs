//! The saved camera points: `camera_point_save`, `camera_points` and `camera_point_remove`.
//!
//! They read and write `camera-points.ini` (`settings::camera_points`) on the title thread, as
//! the Cheats page saves a bookmark there. A saved point has no undo entry: the file keeps it.

use nativ64_script::{Undo, Value as LuaValue};

use super::{Answer, Cx};
use crate::hle::settings::camera_points::{self, CameraPoint};

fn number(v: &LuaValue) -> Option<f64> {
    match v {
        LuaValue::Float(f) => Some(*f),
        LuaValue::Int(i) => Some(*i as f64),
        _ => None,
    }
}

/// `camera_point_save(position, rotation, fov)`: appends a point and returns its number. The
/// rotation is (pitch, roll, heading) in degrees, the field of view in degrees or nil.
pub(super) fn save(_: &Cx, args: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    let [LuaValue::Vec3(x, y, z), LuaValue::Vec3(p, r, h), fov] = args else {
        return Err("it takes a position, a rotation in degrees and a field of view or nil".into());
    };
    let fov = match fov {
        LuaValue::Nil => None,
        other => Some(number(other).ok_or("the field of view is not a number")?),
    };
    let id = camera_points::save(CameraPoint { at: [*x, *y, *z], rot: [*p, *r, *h], fov })?;
    Ok(vec![LuaValue::Int(i64::try_from(id).map_err(|_| format!("point number {id} is too large"))?)])
}

/// `camera_points()`: four values for each point: the number, the position, the rotation in
/// degrees and the field of view (nil without one).
pub(super) fn list(_: &Cx, _: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    let mut values = Vec::new();
    for (id, p) in camera_points::points()? {
        values.push(LuaValue::Int(i64::try_from(id).map_err(|_| format!("point number {id} is too large"))?));
        values.push(LuaValue::Vec3(p.at[0], p.at[1], p.at[2]));
        values.push(LuaValue::Vec3(p.rot[0], p.rot[1], p.rot[2]));
        values.push(p.fov.map_or(LuaValue::Nil, LuaValue::Float));
    }
    Ok(values)
}

/// `camera_point_remove(id)`: removes the point with that number.
pub(super) fn remove(_: &Cx, args: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    let [LuaValue::Int(id)] = args else {
        return Err("it takes the number of a point".into());
    };
    let id = u64::try_from(*id).map_err(|_| format!("{id} is not a point number"))?;
    camera_points::remove(id)?;
    Ok(Vec::new())
}
