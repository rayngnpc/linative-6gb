//! The road network for scripts: `road_node`, the n-th closest vehicle node to a position.
//!
//! Read in the code of the run's executable:
//! - `NthNode` (handler title+0x445e500) passes the position, n, two output pointers and the
//!   flags to title+0x1810130. That function makes the title's own default node query
//!   (title+0xbbed00), runs it, and writes the node id, or -1 when no node is loaded there. It
//!   always sets flag bit 8: then title+0x1810130 writes the heading of the node's road link,
//!   atan2f(-dx, dy) in radians, to the first pointer, and a 32-bit link count to the second.
//!   n 0 is the closest node; n from 1 is the n-th closest.
//! - `NodePosition` (handler title+0x445f5c0) looks the id up (title+0x1490fd0: the region in
//!   the low 16 bits, the index in the high 16 bits) and copies the first 16 bytes of the node:
//!   x, y, z and the node's flag word. An id whose region is not loaded gives zeros.
//!
//! Both only read. When the nodes near a place are not loaded, the result is nil and the
//! reason, never a position.

use nativ64_script::{Undo, Value as LuaValue};

use super::{Answer, Cx};
use crate::hle::natives::pack_vector as pack;
use crate::tables::cheats::script::{NODE_POSITION_BYTES, NODE_VALUE_BYTES, Native};

/// The largest n taken. A script asks for a few candidates near a point; more is a typing error.
pub(super) const NTH_LIMIT: i64 = 32;
/// The node id of "no node".
const NO_NODE: i32 = -1;

/// A buffer as the title's buffers: 16-byte aligned.
#[repr(align(16))]
struct Out<const N: usize>([u8; N]);

/// `road_node(position, n)`: the position and the heading in degrees of the n-th closest road
/// node, or nil and the reason.
pub(super) fn node(cx: &Cx, args: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    let [LuaValue::Vec3(x, y, z), LuaValue::Int(n)] = args else {
        return Err("it takes a vector3 and the number of the node (0 is the closest)".into());
    };
    if !(0..=NTH_LIMIT).contains(n) {
        return Err(format!("the number {n} of the node is not 0 to {NTH_LIMIT}"));
    }
    super::player::in_world([*x, *y, *z])?;
    let b = cx.turn()?.bindings;
    if !b.has(Native::NthNode) || !b.has(Native::NodePosition) {
        return Err("the road node functions are not proven in this build".into());
    }
    let not_loaded = |why: &str| Ok(vec![LuaValue::Nil, LuaValue::Str(why.into())]);
    let mut heading = Out([0u8; NODE_VALUE_BYTES]);
    let mut links = Out([0u8; NODE_VALUE_BYTES]);
    let [xy, z] = pack([*x as f32, *y as f32, *z as f32]);
    let id = b.call(Native::NthNode, &[xy, z, *n as u64, heading.0.as_mut_ptr() as u64, links.0.as_mut_ptr() as u64, 0])[0] as i32;
    if id == NO_NODE {
        return not_loaded("no road node is loaded near this place");
    }
    let mut at = Out([0u8; NODE_POSITION_BYTES]);
    b.call(Native::NodePosition, &[u64::from(id as u32), at.0.as_mut_ptr() as u64]);
    let f = |i: usize| f32::from_le_bytes(at.0[4 * i..4 * i + 4].try_into().unwrap());
    let xyz = [f(0), f(1), f(2)];
    if xyz == [0.0; 3] || !xyz.iter().all(|v| v.is_finite()) {
        return not_loaded("the road node is not loaded");
    }
    let radians = f32::from_le_bytes(heading.0);
    let degrees = f64::from(radians).to_degrees().rem_euclid(360.0);
    Ok(vec![
        LuaValue::Vec3(f64::from(xyz[0]), f64::from(xyz[1]), f64::from(xyz[2])),
        LuaValue::Float(degrees),
    ])
}
