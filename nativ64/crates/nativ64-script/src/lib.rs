//! Lua script engine for nativ64.
//!
//! The Rust code knows nothing about the title: the host side is the small trait [`Host`]. The
//! Lua library (`lua/`) is written for the title and calls the own functions of its host.
//!
//! # Threads
//!
//! `mlua` is built with the feature `send`. With it, the Lua state is `Send`, and every access
//! takes a lock inside `mlua`. All public methods take `&mut self`. The Rust borrow rules
//! therefore allow only one caller at a time. A caller may move the [`Engine`] to another OS
//! thread between two calls. The Lua 5.4 sources use no thread-local storage, so a move is safe.
//!
//! # Errors and panics
//!
//! Every public method catches Rust panics. After a panic, the engine drops its Lua state,
//! builds a new one and returns the panic message as text. A Lua error never leaves the
//! engine as a Rust error type: it comes back as text with file, line and message.

mod bindings;
mod calls;
mod closes;
mod control;
mod definitions;
mod engine;
mod entity;
mod help;
mod library;
mod limits;
mod names;
mod pattern;
mod sandbox;
mod scripts;
mod shared;
mod undo;
mod vector;

pub use bindings::{Binding, parse_tables};
pub use control::{Control, EndReason, LOG_LINE_BYTES, LOG_LINES, Started, State, Status};
pub use definitions::{definitions, definitions_with};
pub use engine::{Engine, TickReport};
pub use library::LIBRARY;
pub use limits::Limits;
pub use names::{NAME_MAX, NameEntry, NameError, parse as parse_names};
pub use scripts::{Others, Scripts};
pub use undo::{Call, Need, Undo, UndoReport};

/// A typed value that crosses the border between a script and the host.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Nil,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Vec3(f64, f64, f64),
    /// An entity or camera handle: two cells, passed through Lua unchanged.
    Entity([u64; 2]),
}

/// The reason why the host does not run a native call.
#[derive(Debug, Clone, PartialEq)]
pub struct Refusal {
    pub reason: String,
}

/// The only way from the engine to the title.
///
/// The engine calls the host only while one of its own methods runs. The host cannot call the
/// engine back.
pub trait Host {
    /// Call the native with this id. Return its results, or a refusal with the reason.
    fn call_native(&mut self, id: u64, args: &[Value]) -> Result<Vec<Value>, Refusal>;
    /// Game time of this frame in milliseconds. It must not go back between two ticks.
    fn game_time_ms(&self) -> u64;
    /// Write one log line. The line has no trailing newline.
    fn log(&mut self, line: &str);
    /// A script ended. [`Control`] calls it once per script and run, for every reason, while
    /// the host can still call natives. The default does nothing. The undo list runs later,
    /// in a tick in the host context or before the next start.
    fn script_ended(&mut self, _file: &str, _reason: EndReason) {}
    /// The undo list of a script ran: it holds `what` ([`Host::own_holds`]) no more. The
    /// default does nothing.
    fn released(&mut self, _what: &'static str) {}
    /// What the own function `name` changes, when only one script at a time can hold it, for
    /// example the camera. The first script that calls such a function holds it until its undo
    /// list ran. A call of another script is refused. The default is `None`: nothing to hold.
    fn own_holds(&self, _name: &str) -> Option<&'static str> {
        None
    }
    /// Call the own function `name` of the host: a change with its undo. The host pushes the
    /// undo entry of the change into `undo`; the engine adds it to its undo list at once. An
    /// own function that changes nothing pushes nothing. The default knows no function.
    fn call_own(
        &mut self,
        name: &str,
        _args: &[Value],
        _undo: &mut Vec<Undo>,
    ) -> Result<Vec<Value>, Refusal> {
        Err(Refusal {
            reason: format!("the host has no function {name}"),
        })
    }
    /// Whether `need` exists now. An undo entry whose need is gone is dropped. The default
    /// says yes.
    fn has(&mut self, _need: &Need) -> bool {
        true
    }
    /// The host context of this call. The title gives its elected script thread: objects that a
    /// script thread owns can be gone when the thread changes. The default is `None`.
    fn owner(&self) -> Option<i64> {
        None
    }
    /// Whether this call of the engine runs in the host context. A tick outside of it runs only
    /// the calls that do not act on the host context. A thread that makes such a call waits
    /// until a tick or a [`Engine::resume_host`] in the host context. The default is true.
    fn on_host(&self) -> bool {
        true
    }
    /// Whether the host offers the native with this id. A name file uses it to prove each id.
    /// The default accepts every id.
    fn native_known(&self, _id: u64) -> Result<(), Refusal> {
        Ok(())
    }

    /// Whether the native with this id acts on the host context. The default is false.
    fn native_needs_host(&self, _id: u64) -> bool {
        false
    }
    /// Whether the own function `name` acts on the host context. The default is false.
    fn own_needs_host(&self, _name: &str) -> bool {
        false
    }
    /// The binding tables of this host's title, parsed with [`crate::parse_tables`]. Each
    /// binding whose native the host offers becomes a Lua function. The default is none: a host
    /// without tables gets no binding tables and no log line for them.
    fn bindings(&self) -> &'static [Binding] {
        &[]
    }
}

/// The value that a thread yields when it waits for the host context. A `Wait` yields a
/// number, so the two cannot be confused.
pub(crate) const HOST_WAIT: &str = "\0wait for the host context";
