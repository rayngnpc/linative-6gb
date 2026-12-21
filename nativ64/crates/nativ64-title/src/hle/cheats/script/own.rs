//! The own library of the script engine ([`nativ64_script::Host::call_own`]).
//!
//! Each function makes one change in the title and gives its undo entry at the same time.
//! The camera, world and player functions of the Lua library build on them.
//!
//! An undo entry restores the value from before the script where the title lets us read it:
//! the time of day and the forced weather type. Else it restores the normal state of the title.
//! These changes have no undo:
//! - the date, because the clock setter only moves the clock forward;
//! - the rendering and the clock pause after a change of the host thread;
//! - a raw native that a script calls by id.

mod camera;
pub(super) mod input;
mod notice;
mod player;
mod points;
mod road;
mod traffic;
mod world;

use nativ64_script::{Undo, Value as LuaValue};

use super::lua::to_native;
use super::{Native, OWN, bench};
use crate::hle::natives::{Kind, Natives, Value};

pub(super) use camera::{keep_rendering, rendering_ended};
pub(super) use traffic::{HELD, SITE, frame_site, hold};

/// The return values of an own function, or the reason why it refused the call.
pub(super) type Answer = Result<Vec<LuaValue>, String>;

/// The code of an own function.
type Run = fn(&Cx, &[LuaValue], &mut Vec<Undo>) -> Answer;

/// One function of the own library.
pub(super) struct Function {
    /// The name of the Lua global.
    pub name: &'static str,
    run: Run,
    /// The script thread that the function must run on.
    pub thread: Thread,
    /// Only an undo entry calls the function. A script cannot call it by name.
    pub undo_only: bool,
    /// What the function changes, when only one script at a time can hold it.
    holds: Option<&'static str>,
}

/// The view: the script cameras, the rendering and the streaming focus.
pub(super) const CAMERA: &str = "camera";
/// The time of day and its pause.
const CLOCK: &str = "clock";
const WEATHER: &str = "weather";
/// The density factors.
pub(super) const TRAFFIC: &str = "traffic";
/// The position and the view of the player.
const PLAYER: &str = "player";
/// The frozen and the hidden entities.
const ENTITIES: &str = "frozen and hidden entities";
/// The pad, the keyboard and the mouse while they are taken from the title.
const INPUT: &str = "input";
/// The events of the benchmark report.
const BENCHMARK: &str = "benchmark";

/// The script thread that an own function must run on.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Thread {
    /// Any script thread of the tick.
    Any,
    /// The elected script thread (the host context).
    Host,
}

use Thread::{Any, Host};

const fn function(name: &'static str, run: Run, thread: Thread) -> Function {
    Function {
        name,
        run,
        thread,
        undo_only: false,
        holds: None,
    }
}

/// A [`function`] that only the undo list calls.
const fn undo_function(name: &'static str, run: Run, thread: Thread) -> Function {
    let mut f = function(name, run, thread);
    f.undo_only = true;
    f
}

impl Function {
    const fn holding(mut self, what: &'static str) -> Function {
        self.holds = Some(what);
        self
    }
}

/// Every own function. A function runs on the host thread for one of these causes:
/// - The calling script thread owns the result: the camera, the rendering, the clock pause.
/// - The native catalogue marks the handler as one that reaches the running script.
/// - The function runs the code of a Cheats page pick. These picks run on the elected thread.
///
/// The other functions set global state of the title, or only read.
pub(super) const FUNCTIONS: &[Function] = &[
    function("cam_create", camera::create, Host).holding(CAMERA),
    function("cam_destroy", camera::destroy, Host).holding(CAMERA),
    function("cam_active", camera::active, Any).holding(CAMERA),
    function("cam_coord", camera::coord, Any).holding(CAMERA),
    function("cam_rot", camera::rot, Any).holding(CAMERA),
    function("cam_fov", camera::fov, Any).holding(CAMERA),
    function("cam_render", camera::render, Host).holding(CAMERA),
    function("focus_at", camera::focus_at, Any).holding(CAMERA),
    function("focus_clear", camera::focus_clear, Any).holding(CAMERA),
    function("clock_pause", world::clock_pause, Host).holding(CLOCK),
    function("clock_set", world::clock_set, Any).holding(CLOCK),
    function("weather_set", world::weather_set, Host).holding(WEATHER),
    undo_function("weather_index", world::weather_index, Host).holding(WEATHER),
    function("entity_freeze", world::entity_freeze, Host).holding(ENTITIES),
    function("entity_visible", world::entity_visible, Host).holding(ENTITIES),
    function("player_ped", player::ped, Any),
    function("player_pos", player::pos, Any),
    function("player_place", player::place, Host).holding(PLAYER),
    undo_function("player_return", player::return_to, Host).holding(PLAYER),
    function("player_loaded", player::loaded, Host),
    function("player_look", player::look, Any).holding(PLAYER),
    function("player_ground", player::ground, Any),
    function("player_waypoint", player::waypoint, Any),
    function("player_places", player::places, Any),
    function("input_inverted", input::inverted, Any),
    function("input_grab", input::grab_input, Any).holding(INPUT),
    function("input_read", input::read, Any).holding(INPUT),
    function("input_down", input::down, Any),
    function("input_pressed", input::pressed, Any),
    function("input_device", input::device, Any),
    function("notice", notice::notice, Any),
    function("road_node", road::node, Any),
    function("camera_point_save", points::save, Any),
    function("camera_points", points::list, Any),
    function("camera_point_remove", points::remove, Any),
    function("clock_get", world::clock_get, Any),
    function("traffic_density", traffic::density, Any).holding(TRAFFIC),
    function("bench_now", |_, _, _| bench::now(), Any),
    function("bench_event", |_, args, _| bench::event(args), Any).holding(BENCHMARK),
    function("bench_photo", |_, args, _| bench::photo(args), Any).holding(BENCHMARK),
];

/// The own function with the name `name`.
fn find(name: &str) -> Option<&'static Function> {
    FUNCTIONS.iter().find(|f| f.name == name)
}

/// What only one script at a time can hold, and the own function `name` changes.
pub(super) fn holds(name: &str) -> Option<&'static str> {
    find(name).and_then(|f| f.holds)
}

/// The names that a script can call.
pub(super) fn script_names() -> impl Iterator<Item = &'static str> {
    FUNCTIONS.iter().filter(|f| !f.undo_only).map(|f| f.name)
}

/// Runs the own function `name`. Its undo entry goes into `undo`.
pub(super) fn call(cx: &Cx, name: &str, args: &[LuaValue], undo: &mut Vec<Undo>) -> Answer {
    let function = find(name).ok_or_else(|| format!("no own function {name}"))?;
    let answer = (function.run)(cx, args, undo);
    debug_assert!(undo.iter().filter_map(Undo::host_call).all(|c| find(&c.name).is_some()), "{undo:?}");
    answer
}

/// Whether the own function `name` must run on the elected script thread.
pub(super) fn needs_host(name: &str) -> bool {
    find(name).is_some_and(|f| f.thread == Host)
}

/// The context of one own function call.
pub(super) struct Cx<'a> {
    pub natives: &'a Natives,
    /// The elected script thread of this tick. It owns the camera, its rendering and the clock
    /// pause.
    pub thread: i32,
    /// The checked player of this tick. It is `None` after a world change: then no function
    /// that moves or reads the player runs.
    pub turn: Option<&'a super::Turn<'a>>,
}

impl<'a> Cx<'a> {
    /// Calls our own native `n`.
    fn native(&self, n: Native, mut args: Vec<Value>) -> Result<Vec<Value>, String> {
        // SAFETY: the script tick on the title's script thread. `call_own` checks that the
        // values have the kinds of the signature of `n`.
        unsafe { self.natives.call_own(&OWN[n as usize], &mut args) }.map_err(|r| r.to_string())
    }

    /// Calls our own native `n` and returns no value to the script.
    fn run(&self, n: Native, args: Vec<Value>) -> Answer {
        self.native(n, args).map(|_| Vec::new())
    }

    /// The owner of an undo entry that only this script thread can run.
    fn owner(&self) -> i64 {
        i64::from(self.thread)
    }

    fn turn(&self) -> Result<&super::Turn<'a>, String> {
        self.turn
            .ok_or_else(|| "the player is not known in this tick".to_owned())
    }
}

/// The script arguments `args` as values of the native kinds `kinds`, or why they do not fit.
fn typed(args: &[LuaValue], kinds: &[Kind]) -> Result<Vec<Value>, String> {
    to_native(kinds, args)
}

fn int(v: &Value) -> i32 {
    match v {
        Value::Int(i) => *i,
        _ => 0,
    }
}

fn boolean(v: &Value) -> bool {
    matches!(v, Value::Bool(true))
}

fn entity(v: &Value) -> [u64; 2] {
    match v {
        Value::Entity(e) => *e,
        _ => [0; 2],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_function_name_is_in_the_table_once() {
        for (i, f) in FUNCTIONS.iter().enumerate() {
            assert!(
                FUNCTIONS[..i].iter().all(|g| g.name != f.name),
                "{} twice",
                f.name
            );
        }
    }

    /// The names that the Lua text calls as a global with an underscore, as each own function has.
    fn own_calls(text: &str) -> Vec<&str> {
        let code = text.lines().map(|l| l.split("--").next().unwrap_or(""));
        let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
        let mut found = Vec::new();
        for line in code {
            for (at, _) in line.match_indices('(') {
                let start = line[..at].rfind(|c| !word(c)).map_or(0, |i| i + 1);
                let name = &line[start..at];
                let member = line[..start].ends_with(['.', ':']);
                let local = text.lines().any(|l| l.trim_start().starts_with("local ") && l.contains(name));
                if name.contains('_') && !member && !local {
                    found.push(name);
                }
            }
        }
        found
    }

    #[test]
    fn the_title_has_every_own_function_that_the_lua_library_calls() {
        let mut calls = 0;
        for (file, text) in nativ64_script::LIBRARY {
            for name in own_calls(text) {
                calls += 1;
                assert!(script_names().any(|n| n == name), "{file} calls {name}");
            }
        }
        assert!(calls > 20, "found only {calls} calls");
    }

    #[test]
    fn scripts_can_call_every_function_except_the_undo_functions() {
        let hidden: Vec<_> = FUNCTIONS
            .iter()
            .filter(|f| f.undo_only)
            .map(|f| f.name)
            .collect();
        assert_eq!(hidden, ["weather_index", "player_return"]);
        assert!(
            needs_host("weather_index")
                && !needs_host("cam_fov")
                && !needs_host("no_such_function")
        );
    }
}
