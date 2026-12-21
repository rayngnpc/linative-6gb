//! The Lua type of an entity or camera handle. It is opaque: a script can keep it, compare it
//! and give it back to a native, but it cannot read or change its bits.
//! A Lua number has 53 bits of precision. A handle has 128 bits, so a number would lose bits.

use mlua::{AnyUserData, Lua, MetaMethod, UserData, UserDataMethods, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Entity(pub [u64; 2]);

impl UserData for Entity {
    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_meta_function(MetaMethod::Eq, |_, (a, b): (Value, Value)| {
            Ok(of(&a).is_some() && of(&a) == of(&b))
        });
        methods.add_meta_method(MetaMethod::ToString, |_, e, ()| {
            Ok(format!("entity({:#x}:{:#x})", e.0[0], e.0[1]))
        });
        methods.add_meta_method(MetaMethod::Index, |_, _, key: Value| -> mlua::Result<()> {
            Err(mlua::Error::runtime(format!(
                "an entity has no field {}",
                key.to_string().unwrap_or_default()
            )))
        });
    }
}

/// The entity in `v`, if `v` is an entity.
pub(crate) fn of(v: &Value) -> Option<Entity> {
    match v {
        Value::UserData(ud) => ud.borrow::<Entity>().ok().map(|e| *e),
        _ => None,
    }
}

pub(crate) fn new_userdata(lua: &Lua, cells: [u64; 2]) -> mlua::Result<AnyUserData> {
    lua.create_userdata(Entity(cells))
}
