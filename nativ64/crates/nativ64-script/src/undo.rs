//! The undo list of the engine: one entry per change that a script made.
//!
//! Two sources add an entry at the moment of the change: `defer(fn [, need])` in Lua, and an
//! own function of the host ([`crate::Host::call_own`]). The host gives the undo as a call of
//! another own function with the old value.
//!
//! After the end of a script, the entries run at the next tick in reverse order. A reload or a
//! start runs them before the new script starts. An error, refusal or panic of one entry is
//! logged, and the next entry runs. An entry whose need is gone is dropped. An entry whose host
//! context changed runs its fallback, or is reported as lost. A change that a `defer` function
//! makes is undone at once after that function.
//!
//! A raw native that a script calls by id gets no undo entry.

use std::fmt;

use mlua::Function;

use crate::Value;

/// What an undo entry needs before it can run.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum Need {
    /// Nothing: the entry acts on global state.
    #[default]
    Nothing,
    /// A player must exist.
    Player,
    /// This entity must exist.
    Entity([u64; 2]),
}

impl fmt::Display for Need {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Need::Nothing => write!(f, "nothing"),
            Need::Player => write!(f, "the player"),
            Need::Entity(e) => write!(f, "entity({:#x}:{:#x})", e[0], e[1]),
        }
    }
}

/// A call of an own function of the host: its name and its arguments.
#[derive(Debug, Clone, PartialEq)]
pub struct Call {
    pub name: String,
    pub args: Vec<Value>,
}

impl Call {
    pub fn new(name: &str, args: Vec<Value>) -> Call {
        Call {
            name: name.to_owned(),
            args,
        }
    }
}

pub(crate) enum Action {
    /// A call of an own function of the host.
    Host { call: Call, fallback: Option<Call> },
    /// A Lua function of `defer`. It needs the Lua state that made it.
    Lua(Function),
}

/// One entry of the undo list.
pub struct Undo {
    /// What the entry restores, for the log.
    pub what: String,
    pub need: Need,
    /// The host context that must run the call: see [`crate::Host::owner`]. `None`: any context.
    pub owner: Option<i64>,
    /// One entry per key: a second entry with the same key is not added. So the first entry
    /// keeps the value from before the script. `None`: every entry is added.
    pub key: Option<String>,
    /// The entry restores a state of this player and world. After a change of the player or the
    /// world it is dropped.
    pub session: bool,
    pub(crate) action: Action,
}

impl Undo {
    /// An entry that calls the own function `call` of the host.
    pub fn call(what: &str, call: Call) -> Undo {
        Undo {
            what: what.to_owned(),
            need: Need::Nothing,
            owner: None,
            key: None,
            session: false,
            action: Action::Host {
                call,
                fallback: None,
            },
        }
    }

    pub(crate) fn lua(what: &str, need: Need, f: Function) -> Undo {
        Undo {
            what: what.to_owned(),
            need,
            owner: None,
            key: None,
            session: false,
            action: Action::Lua(f),
        }
    }

    /// The entry runs only when `need` exists.
    pub fn needs(mut self, need: Need) -> Undo {
        self.need = need;
        self
    }

    /// The entry belongs to the host context `owner`.
    pub fn owned_by(mut self, owner: i64) -> Undo {
        self.owner = Some(owner);
        self
    }

    /// In another host context than the owner, the entry runs `fallback`. Without a fallback,
    /// the entry is reported as lost there.
    pub fn or_else(mut self, fallback: Call) -> Undo {
        if let Action::Host { fallback: f, .. } = &mut self.action {
            *f = Some(fallback);
        }
        self
    }

    /// The entry is dropped after a change of the player or the world.
    pub fn of_session(mut self) -> Undo {
        self.session = true;
        self
    }

    /// One entry per `key`.
    pub fn key(mut self, key: impl Into<String>) -> Undo {
        self.key = Some(key.into());
        self
    }

    pub(crate) fn is_lua(&self) -> bool {
        matches!(self.action, Action::Lua(_))
    }

    /// The call of this entry, for tests and the log.
    pub fn host_call(&self) -> Option<&Call> {
        match &self.action {
            Action::Host { call, .. } => Some(call),
            Action::Lua(_) => None,
        }
    }
}

impl fmt::Debug for Undo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Undo")
            .field("what", &self.what)
            .field("need", &self.need)
            .field("owner", &self.owner)
            .field("key", &self.key)
            .field("call", &self.host_call())
            .finish()
    }
}

/// What one run of the undo list did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UndoReport {
    /// Entries that ran without an error.
    pub ran: usize,
    /// Entries that were not run: their need was gone, or their owner changed without a fallback.
    pub dropped: usize,
    /// Entries that ran with an error.
    pub failed: usize,
}

impl UndoReport {
    pub fn total(&self) -> usize {
        self.ran + self.dropped + self.failed
    }
}
