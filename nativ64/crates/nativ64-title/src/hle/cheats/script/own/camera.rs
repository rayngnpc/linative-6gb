//! The script camera and the streaming focus.
//!
//! The camera setters change only our own camera. The undo entry of `cam_create` destroys the
//! camera, so the setters need no undo entry of their own.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use nativ64_script::{Call, Undo, Value as LuaValue};

use super::super::Bindings;
use super::{Answer, Cx, boolean, int, typed};
use crate::hle::natives::Kind::{Bool, Float, Int, Vector};
use crate::hle::natives::Value;
use crate::tables::cheats::script::Native;

/// `cam_create(name_hash, active)`: a new script camera. It returns the camera handle.
pub(super) fn create(cx: &Cx, args: &[LuaValue], undo: &mut Vec<Undo>) -> Answer {
    let a = typed(args, &[Int, Bool])?;
    let hash = int(&a[0]);
    let cam = cx
        .native(Native::CreateCam, a)?
        .first()
        .map(int)
        .unwrap_or(-1);
    if cam == -1 {
        return Err(format!(
            "no camera: the title knows no camera with the name hash {hash:#x}, or its camera system is not ready"
        ));
    }
    cameras().push((cam, session()));
    let handle = LuaValue::Int(i64::from(cam));
    // The camera belongs to the script handler of this thread. Another thread finds it only
    // with a search of every script handler: that is the fallback.
    let destroy = |every_handler| {
        Call::new(
            "cam_destroy",
            vec![handle.clone(), LuaValue::Bool(every_handler)],
        )
    };
    undo.push(
        Undo::call(&format!("script camera {cam}"), destroy(false))
            .owned_by(cx.owner())
            .or_else(destroy(true))
            .key(format!("camera {cam}")),
    );
    Ok(vec![handle])
}

/// The cameras that scripts created and did not destroy, with the session that made each one.
/// The title can give the handle of a destroyed camera to a camera of its own, and a session
/// load frees every script camera, so a handle of an older session is not ours any more.
static CAMERAS: Mutex<Vec<(i32, u64)>> = Mutex::new(Vec::new());

fn cameras() -> std::sync::MutexGuard<'static, Vec<(i32, u64)>> {
    CAMERAS.lock().unwrap_or_else(|e| e.into_inner())
}

fn session() -> u64 {
    super::super::SESSIONS.load(std::sync::atomic::Ordering::Acquire)
}

/// The camera handle in `cam` when a script made it in this session.
fn ours(cam: &Value) -> Result<(), String> {
    let cam = int(cam);
    if cameras().contains(&(cam, session())) {
        Ok(())
    } else {
        Err(format!("camera {cam} was not made by cam_create in this session"))
    }
}

/// `cam_destroy(camera, every_handler)`: true when the camera existed. It destroys only a camera
/// of `cam_create`, and each one once.
pub(super) fn destroy(cx: &Cx, args: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    let a = typed(args, &[Int, Bool])?;
    let cam = int(&a[0]);
    let Some(made) = cameras().iter().find(|c| c.0 == cam).map(|c| c.1) else {
        return Ok(vec![LuaValue::Bool(false)]);
    };
    cameras().retain(|c| c.0 != cam);
    // A session load freed it, and the handle may now name a camera of the title.
    if made != session() {
        return Ok(vec![LuaValue::Bool(false)]);
    }
    // The title frees the camera when its script thread ends. Then there is nothing to do.
    if !cx
        .native(Native::CamExists, vec![a[0].clone()])?
        .first()
        .is_some_and(boolean)
    {
        return Ok(vec![LuaValue::Bool(false)]);
    }
    cx.native(Native::DestroyCam, a)?;
    Ok(vec![LuaValue::Bool(true)])
}

/// `cam_active(camera, active)`.
pub(super) fn active(cx: &Cx, args: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    let a = typed(args, &[Int, Bool])?;
    ours(&a[0])?;
    cx.run(Native::SetCamActive, a)
}

/// `cam_coord(camera, position)`.
pub(super) fn coord(cx: &Cx, args: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    let mut a = typed(args, &[Int, Vector])?;
    ours(&a[0])?;
    a.push(Value::Bool(false));
    cx.run(Native::SetCamCoord, a)
}

/// `cam_rot(camera, rotation, order)`: the rotation in radians, the rotation order 0 to 5.
pub(super) fn rot(cx: &Cx, args: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    let mut a = typed(args, &[Int, Vector, Int])?;
    ours(&a[0])?;
    a.push(Value::Bool(false));
    cx.run(Native::SetCamRot, a)
}

/// `cam_fov(camera, degrees)`.
pub(super) fn fov(cx: &Cx, args: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    let a = typed(args, &[Int, Float])?;
    ours(&a[0])?;
    cx.run(Native::SetCamFov, a)
}

/// `cam_render(on, ease_ms)`: the title renders through the active script camera.
pub(super) fn render(cx: &Cx, args: &[LuaValue], undo: &mut Vec<Undo>) -> Answer {
    let a = typed(args, &[Bool, Int])?;
    let (on, ms) = (boolean(&a[0]), int(&a[1]).max(0));
    let cells = vec![
        Value::Bool(on),
        Value::Bool(ms > 0),
        Value::Int(ms),
        Value::Bool(false),
        Value::Bool(false),
        Value::Int(0),
    ];
    cx.native(Native::RenderCams, cells)?;
    *rendering() = on.then(|| Instant::now() + Duration::from_millis(ms as u64));
    if on {
        // Only the thread that started the rendering can stop it, so there is no fallback.
        undo.push(
            Undo::call(
                "rendering of script cameras",
                Call::new("cam_render", vec![LuaValue::Bool(false), LuaValue::Int(0)]),
            )
            .owned_by(cx.owner())
            .key("rendering"),
        );
    }
    Ok(Vec::new())
}

/// The rendering of script cameras that a script started: the time at which its blend ends.
static RENDERING: Mutex<Option<Instant>> = Mutex::new(None);

fn rendering() -> std::sync::MutexGuard<'static, Option<Instant>> {
    RENDERING.lock().unwrap_or_else(|e| e.into_inner())
}

/// Starts the rendering again on each tick of the host thread while a script renders. The
/// title's own scripts can take the view, for example some seconds after rain starts. The
/// request of a running blend stays as it is.
pub(in crate::hle::cheats::script) fn keep_rendering(bindings: &Bindings) {
    if rendering().is_some_and(|blended| Instant::now() >= blended)
        && bindings.has(Native::RenderCams)
    {
        bindings.call(Native::RenderCams, &[1, 0, 0, 0, 0, 0]);
    }
}

/// The end of a script: the rendering is not kept any more.
pub(in crate::hle::cheats::script) fn rendering_ended() {
    *rendering() = None;
}

/// `focus_at(position, velocity)`: the title streams the world around this position.
pub(super) fn focus_at(cx: &Cx, args: &[LuaValue], undo: &mut Vec<Undo>) -> Answer {
    cx.native(Native::Focus, typed(args, &[Vector, Vector])?)?;
    undo.push(Undo::call("streaming focus", Call::new("focus_clear", vec![])).key("focus"));
    Ok(Vec::new())
}

/// `focus_clear()`: the streaming focus follows the player again.
pub(super) fn focus_clear(cx: &Cx, args: &[LuaValue], _: &mut Vec<Undo>) -> Answer {
    cx.run(Native::ClearFocus, typed(args, &[])?)
}
