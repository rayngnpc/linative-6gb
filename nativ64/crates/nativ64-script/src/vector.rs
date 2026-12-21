//! The Lua type `vector3`: an immutable value with the fields `x`, `y` and `z`.

use mlua::{
    AnyUserData, FromLua, Lua, MetaMethod, UserData, UserDataFields, UserDataMethods, Value,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

fn fmt(v: &Vec3) -> String {
    let f = |n: f64| {
        if n.fract() == 0.0 && n.abs() < 1e15 {
            format!("{n:.1}")
        } else {
            format!("{n}")
        }
    };
    format!("vector3({}, {}, {})", f(v.x), f(v.y), f(v.z))
}

impl FromLua for Vec3 {
    fn from_lua(value: Value, _lua: &Lua) -> mlua::Result<Self> {
        match &value {
            Value::UserData(ud) => ud.borrow::<Vec3>().map(|v| *v),
            other => Err(mlua::Error::runtime(format!(
                "vector3 expected, got {}",
                other.type_name()
            ))),
        }
    }
}

impl UserData for Vec3 {
    fn add_fields<F: UserDataFields<Self>>(fields: &mut F) {
        fields.add_field_method_get("x", |_, v| Ok(v.x));
        fields.add_field_method_get("y", |_, v| Ok(v.y));
        fields.add_field_method_get("z", |_, v| Ok(v.z));
    }

    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_meta_method(MetaMethod::Add, |_, a, b: Vec3| {
            Ok(Vec3 {
                x: a.x + b.x,
                y: a.y + b.y,
                z: a.z + b.z,
            })
        });
        methods.add_meta_method(MetaMethod::Sub, |_, a, b: Vec3| {
            Ok(Vec3 {
                x: a.x - b.x,
                y: a.y - b.y,
                z: a.z - b.z,
            })
        });
        methods.add_meta_method(MetaMethod::Unm, |_, a, ()| {
            Ok(Vec3 {
                x: -a.x,
                y: -a.y,
                z: -a.z,
            })
        });
        methods.add_meta_function(MetaMethod::Mul, |_, (a, b): (Value, Value)| {
            scale(a, b, false)
        });
        methods.add_meta_function(MetaMethod::Div, |_, (a, b): (Value, Value)| {
            scale(a, b, true)
        });
        methods.add_meta_method(MetaMethod::Eq, |_, a, b: Vec3| Ok(*a == b));
        methods.add_meta_method(MetaMethod::Len, |_, a, ()| {
            Ok((a.x * a.x + a.y * a.y + a.z * a.z).sqrt())
        });
        methods.add_meta_method(MetaMethod::ToString, |_, a, ()| Ok(fmt(a)));
    }
}

/// Vector times number, number times vector, vector divided by number.
fn scale(a: Value, b: Value, divide: bool) -> mlua::Result<Vec3> {
    let num = |v: &Value| match v {
        Value::Integer(i) => Some(*i as f64),
        Value::Number(n) => Some(*n),
        _ => None,
    };
    let vec = |v: &Value| match v {
        Value::UserData(ud) => ud.borrow::<Vec3>().ok().map(|v| *v),
        _ => None,
    };
    let (v, k) = match (vec(&a), num(&b), num(&a), vec(&b)) {
        (Some(v), Some(k), _, _) => (v, k),
        (_, _, Some(k), Some(v)) if !divide => (v, k),
        _ => {
            return Err(mlua::Error::runtime(
                "vector3 needs a number on the other side",
            ));
        }
    };
    let k = if divide { 1.0 / k } else { k };
    Ok(Vec3 {
        x: v.x * k,
        y: v.y * k,
        z: v.z * k,
    })
}

pub(crate) fn new_userdata(lua: &Lua, x: f64, y: f64, z: f64) -> mlua::Result<AnyUserData> {
    lua.create_userdata(Vec3 { x, y, z })
}
