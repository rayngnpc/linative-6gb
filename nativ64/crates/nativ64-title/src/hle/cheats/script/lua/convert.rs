//! The conversion between the values of the script engine and the cells of a native.
//!
//! An entity stays two cells in both directions.

use nativ64_script::Value as LuaValue;

use crate::hle::natives::{Kind, Value};

/// The values for a native with the argument kinds `kinds`, or why `args` do not fit.
pub(crate) fn to_native(kinds: &[Kind], args: &[LuaValue]) -> Result<Vec<Value>, String> {
    if kinds.len() != args.len() {
        return Err(format!(
            "it takes {} arguments ({kinds:?}), given {}",
            kinds.len(),
            args.len()
        ));
    }
    kinds
        .iter()
        .zip(args)
        .enumerate()
        .map(|(i, (&k, a))| one(k, a).map_err(|why| format!("argument {}: {why}", i + 1)))
        .collect()
}

/// The engine's value of a native's result.
pub(crate) fn from_native(v: Value) -> LuaValue {
    match v {
        Value::Int(i) => LuaValue::Int(i64::from(i)),
        Value::Float(f) => LuaValue::Float(f64::from(f)),
        Value::Bool(b) => LuaValue::Bool(b),
        Value::Entity(cells) => LuaValue::Entity(cells),
        Value::Vector([x, y, z]) => LuaValue::Vec3(f64::from(x), f64::from(y), f64::from(z)),
        // A result is never a buffer (`natives::unpack`).
        Value::Buffer(_) => LuaValue::Nil,
    }
}

fn one(kind: Kind, a: &LuaValue) -> Result<Value, String> {
    Ok(match (kind, a) {
        (Kind::Int, LuaValue::Int(v)) => int(*v)?,
        (Kind::Int, LuaValue::Float(f)) if f.is_finite() && f.fract() == 0.0 => int(*f as i64)?,
        (Kind::Float, LuaValue::Float(f)) => Value::Float(finite(*f)?),
        (Kind::Float, LuaValue::Int(v)) => Value::Float(*v as f32),
        (Kind::Bool, LuaValue::Bool(b)) => Value::Bool(*b),
        (Kind::Entity, LuaValue::Entity(cells)) => Value::Entity(*cells),
        (Kind::Vector, LuaValue::Vec3(x, y, z)) => {
            Value::Vector([finite(*x)?, finite(*y)?, finite(*z)?])
        }
        (Kind::Buffer(n), _) => {
            return Err(format!("a buffer of {n} bytes is not offered to scripts"));
        }
        (k, a) => return Err(format!("needs {}, given {}", kind_name(k), value_name(a))),
    })
}

/// A float cell. NaN, an infinity or a value past the f32 range would reach the title as is,
/// for example as the position of the player, and a save would keep it.
fn finite(v: f64) -> Result<f32, String> {
    let f = v as f32;
    if f.is_finite() {
        Ok(f)
    } else {
        Err(format!("needs a finite number, given {v}"))
    }
}

/// A 32-bit cell. It takes the signed and the unsigned form, because scripts often write a
/// hash as an unsigned number.
fn int(v: i64) -> Result<Value, String> {
    if (i64::from(i32::MIN)..=i64::from(u32::MAX)).contains(&v) {
        Ok(Value::Int(v as i32))
    } else {
        Err(format!(
            "{v} is outside the 32-bit range {}..{}",
            i32::MIN,
            u32::MAX
        ))
    }
}

fn kind_name(k: Kind) -> &'static str {
    match k {
        Kind::Int => "an integer",
        Kind::Float => "a number",
        Kind::Bool => "a boolean",
        Kind::Entity => "an entity",
        Kind::Vector => "a vector3",
        Kind::Buffer(_) => "a buffer",
    }
}

fn value_name(v: &LuaValue) -> String {
    match v {
        LuaValue::Nil => "nil".into(),
        LuaValue::Bool(b) => format!("the boolean {b}"),
        LuaValue::Int(i) => format!("the integer {i}"),
        LuaValue::Float(f) => format!("the number {f}"),
        LuaValue::Str(_) => "a string".into(),
        LuaValue::Vec3(..) => "a vector3".into(),
        LuaValue::Entity(_) => "an entity".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_map_to_the_kinds_of_the_signature_and_back() {
        let args = [
            LuaValue::Int(-1),
            LuaValue::Int(3),
            LuaValue::Bool(true),
            LuaValue::Entity([u64::MAX, 1]),
            LuaValue::Vec3(1.0, 2.0, 3.0),
        ];
        let kinds = [
            Kind::Int,
            Kind::Float,
            Kind::Bool,
            Kind::Entity,
            Kind::Vector,
        ];
        assert_eq!(
            to_native(&kinds, &args),
            Ok(vec![
                Value::Int(-1),
                Value::Float(3.0),
                Value::Bool(true),
                Value::Entity([u64::MAX, 1]),
                Value::Vector([1.0, 2.0, 3.0])
            ])
        );
        assert_eq!(
            to_native(&[Kind::Int], &[LuaValue::Int(0xffff_ffff)]),
            Ok(vec![Value::Int(-1)])
        );
        assert_eq!(
            to_native(&[Kind::Int], &[LuaValue::Float(7.0)]),
            Ok(vec![Value::Int(7)])
        );
        assert_eq!(
            from_native(Value::Entity([u64::MAX, 1])),
            LuaValue::Entity([u64::MAX, 1])
        );
        assert_eq!(from_native(Value::Int(-1)), LuaValue::Int(-1));
        assert_eq!(
            from_native(Value::Vector([1.5, 2.0, 3.0])),
            LuaValue::Vec3(1.5, 2.0, 3.0)
        );
    }

    #[test]
    fn wrong_kinds_counts_and_ranges_are_refused_with_the_reason() {
        let err = |kinds: &[Kind], args: &[LuaValue]| to_native(kinds, args).unwrap_err();
        assert!(err(&[Kind::Int], &[LuaValue::Int(1 << 32)]).contains("outside"));
        assert!(err(&[Kind::Int], &[LuaValue::Int(i64::from(i32::MIN) - 1)]).contains("outside"));
        assert!(
            err(&[Kind::Int], &[LuaValue::Float(1.5)]).contains("argument 1: needs an integer")
        );
        assert!(
            err(&[Kind::Entity], &[LuaValue::Int(5)])
                .contains("needs an entity, given the integer 5")
        );
        assert!(err(&[Kind::Bool], &[LuaValue::Nil]).contains("given nil"));
        assert!(err(&[Kind::Int, Kind::Int], &[LuaValue::Int(1)]).contains("takes 2 arguments"));
        assert!(err(&[Kind::Buffer(16)], &[LuaValue::Int(0)]).contains("buffer of 16 bytes"));
    }
}
