//! The calls from Lua to the host: natives by id and own functions by name.
//!
//! Each call answers `(true, results...)` or `(false, text)`. The prelude turns the second form
//! into a Lua error at the position of the caller.

use mlua::{Lua, MultiValue};

use crate::shared::Shared;
use crate::vector::{self, Vec3};
use crate::{Refusal, Value, entity};

/// The function of a call: an own function of the host or a native.
pub(crate) enum Key<'a> {
    Own(&'a str),
    Native(u64),
}

/// Whether a call of `key` must wait: it acts on the host context, and this call of the engine
/// runs outside of it.
pub(crate) fn waits_for_host(shared: &Shared, key: Key) -> bool {
    shared
        .with_host(|h| {
            !h.on_host()
                && match key {
                    Key::Own(name) => h.own_needs_host(name),
                    Key::Native(id) => h.native_needs_host(id),
                }
        })
        .unwrap_or(false)
}

/// The refusal of a call that acts on the host context, outside of it and outside a thread.
fn off_host(what: &str) -> String {
    format!("{what} acts on the host script thread: call it in a script thread, not in a line")
}

/// Call the own function `name` of the host and add its undo entries to the undo list.
pub(crate) fn call_own(lua: &Lua, shared: &Shared, name: &str, args: &[mlua::Value]) -> MultiValue {
    let fail = |text: String| failure(lua, &text);
    if waits_for_host(shared, Key::Own(name)) {
        return fail(off_host(name));
    }
    let typed = match typed(args) {
        Ok(t) => t,
        Err((i, what)) => return fail(format!("{name}: argument {}: cannot pass {what}", i + 1)),
    };
    // A change without room for its undo does not run.
    if shared.undo_len() >= shared.limits.undo_entries {
        return fail(format!("{name}: {}", shared.undo_full()));
    }
    let mut undo = Vec::new();
    let answer = shared
        .with_host(|h| h.call_own(name, &typed, &mut undo))
        .unwrap_or_else(|| {
            Err(Refusal {
                reason: "no host".into(),
            })
        });
    // A host may give an undo entry also with an error: a part of the change was made.
    for u in undo {
        if let Err(e) = shared.push_undo(u) {
            shared.with_host(|h| h.log(&format!("{name}: {e}")));
        }
    }
    match answer {
        Ok(values) => results(lua, values).unwrap_or_else(|e| fail(format!("{name}: {e}"))),
        Err(r) => fail(format!("{name}: {}", r.reason)),
    }
}

/// Call the native with this id through the host.
pub(crate) fn call_native(lua: &Lua, shared: &Shared, id: u64, args: &[mlua::Value]) -> MultiValue {
    let fail = |text: String| failure(lua, &text);
    if waits_for_host(shared, Key::Native(id)) {
        return fail(off_host(&format!("native 0x{id:X}")));
    }
    let typed = match typed(args) {
        Ok(t) => t,
        Err((i, what)) => {
            return fail(format!(
                "native 0x{id:X}: argument {}: cannot pass {what}",
                i + 1
            ));
        }
    };
    let answer = shared
        .with_host(|h| h.call_native(id, &typed))
        .unwrap_or_else(|| {
            Err(Refusal {
                reason: "no host".into(),
            })
        });
    match answer {
        Ok(values) => {
            results(lua, values).unwrap_or_else(|e| fail(format!("native 0x{id:X}: {e}")))
        }
        Err(r) => fail(format!("native 0x{id:X} refused: {}", r.reason)),
    }
}

/// `(false, text)` as Lua values.
fn failure(lua: &Lua, text: &str) -> MultiValue {
    let text = lua
        .create_string(text)
        .map(mlua::Value::String)
        .unwrap_or(mlua::Value::Nil);
    MultiValue::from_iter([mlua::Value::Boolean(false), text])
}

/// `(true, values...)` as Lua values.
fn results(lua: &Lua, values: Vec<Value>) -> mlua::Result<MultiValue> {
    let mut out = vec![mlua::Value::Boolean(true)];
    for v in values {
        out.push(from_value(lua, v)?);
    }
    Ok(MultiValue::from_iter(out))
}

/// The typed values of `args`, or the index and the kind of the first one that does not pass.
fn typed(args: &[mlua::Value]) -> Result<Vec<Value>, (usize, String)> {
    args.iter()
        .enumerate()
        .map(|(i, a)| to_value(a).map_err(|what| (i, what)))
        .collect()
}

fn to_value(v: &mlua::Value) -> Result<Value, String> {
    Ok(match v {
        mlua::Value::Nil => Value::Nil,
        mlua::Value::Boolean(b) => Value::Bool(*b),
        mlua::Value::Integer(i) => Value::Int(*i),
        mlua::Value::Number(n) => Value::Float(*n),
        mlua::Value::String(s) => Value::Str(s.to_string_lossy().to_string()),
        mlua::Value::UserData(ud) => match (ud.borrow::<Vec3>(), entity::of(v)) {
            (Ok(v), _) => Value::Vec3(v.x, v.y, v.z),
            (_, Some(e)) => Value::Entity(e.0),
            _ => return Err("a userdata that is not a vector3 or an entity".into()),
        },
        other => return Err(format!("a {}", other.type_name())),
    })
}

fn from_value(lua: &Lua, v: Value) -> mlua::Result<mlua::Value> {
    Ok(match v {
        Value::Nil => mlua::Value::Nil,
        Value::Bool(b) => mlua::Value::Boolean(b),
        Value::Int(i) => mlua::Value::Integer(i as _),
        Value::Float(f) => mlua::Value::Number(f),
        Value::Str(s) => mlua::Value::String(lua.create_string(&s)?),
        Value::Vec3(x, y, z) => mlua::Value::UserData(vector::new_userdata(lua, x, y, z)?),
        Value::Entity(cells) => mlua::Value::UserData(entity::new_userdata(lua, cells)?),
    })
}
