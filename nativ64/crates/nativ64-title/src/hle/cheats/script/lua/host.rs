//! [`TitleHost`]: the host of the script engine on a script thread of the title.

use nativ64_script::{EndReason, Host, Need, Refusal as EngineRefusal, Undo, Value as LuaValue};

use super::super::{Native, OWN, Turn, own};
use super::convert::{from_native, to_native};
use crate::hle::natives::{Natives, Value};

/// The script thread that runs the natives that act on the host script.
///
/// A call on another thread than the last one is a change of the host thread. The log names
/// it, because objects that the old host script owns can be gone after it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostThread {
    /// The thread of the first such call.
    pub first: Option<i32>,
    /// The thread of the last such call.
    pub last: Option<i32>,
    /// How often the thread changed between two such calls.
    pub changes: u32,
}

impl HostThread {
    fn note(&mut self, thread: i32) {
        match self.last {
            None => self.first = Some(thread),
            Some(old) if old != thread => {
                self.changes += 1;
                eprintln!(
                    "nativ64-script: natives on the host script now run on script thread {thread}, \
                     not {old}: objects of thread {old} can be gone"
                );
            }
            Some(_) => {}
        }
        self.last = Some(thread);
    }
}

/// The engine's host on the title's script thread.
pub(super) struct TitleHost<'a> {
    pub natives: &'a Natives,
    /// The checked player of this tick. It is `None` where no player is known (after a world
    /// change).
    pub turn: Option<&'a Turn<'a>>,
    /// The elected script thread: the host context.
    pub thread: i32,
    /// The call runs on the elected script thread.
    pub on_host: bool,
    /// The game time of this tick.
    pub now_ms: u64,
    pub host: &'a mut HostThread,
    /// The printed lines of a `lua` command, for its answer.
    pub out: Option<&'a mut Vec<String>>,
}

impl Host for TitleHost<'_> {
    fn call_native(&mut self, id: u64, args: &[LuaValue]) -> Result<Vec<LuaValue>, EngineRefusal> {
        let refuse = |reason: String| EngineRefusal { reason };
        let sig = self
            .natives
            .signature(id)
            .map_err(|r| refuse(r.to_string()))?;
        let mut typed = to_native(&sig.args, args).map_err(refuse)?;
        if sig.host {
            self.host.note(self.thread);
        }
        // SAFETY: the script tick on the title's script thread. `typed` has the kinds of the
        // proven signature, and no argument is a buffer.
        let ret =
            unsafe { self.natives.call(id, &mut typed) }.map_err(|r| refuse(r.to_string()))?;
        Ok(ret.into_iter().map(from_native).collect())
    }

    /// The catalogue has the native, and its handler is proven in this executable.
    fn native_known(&self, id: u64) -> Result<(), EngineRefusal> {
        self.natives
            .signature(id)
            .and_then(|_| self.natives.address(id))
            .map(drop)
            .map_err(|r| EngineRefusal {
                reason: r.to_string(),
            })
    }

    fn game_time_ms(&self) -> u64 {
        self.now_ms
    }

    fn log(&mut self, line: &str) {
        eprintln!("nativ64-script: {line}");
        if let Some(out) = self.out.as_mut() {
            out.push(line.to_owned());
        }
    }

    /// Every end of a script file comes here: stop, reload, replace, error, limit, finish,
    /// player change and host change. The engine's undo list does the clean-up after it.
    fn script_ended(&mut self, file: &str, reason: EndReason) {
        eprintln!("nativ64-script: script {file} ended: {}", reason.word());
        // The launcher learns the end from this event. Without a reader the event is not queued.
        let _ = crate::hle::cheats::events::push(
            "script_end",
            &[("file", file), ("reason", reason.word())],
        );
    }

    fn call_own(
        &mut self,
        name: &str,
        args: &[LuaValue],
        undo: &mut Vec<Undo>,
    ) -> Result<Vec<LuaValue>, EngineRefusal> {
        let cx = own::Cx {
            natives: self.natives,
            thread: self.thread,
            turn: self.turn,
        };
        own::call(&cx, name, args, undo).map_err(|reason| EngineRefusal { reason })
    }

    /// The player exists if the player ped exists. An entity exists if the title's check says so.
    fn has(&mut self, need: &Need) -> bool {
        let exists = |e: [u64; 2]| {
            let mut args = [Value::Entity(e)];
            // SAFETY: the script tick on the title's script thread. The argument has the kind
            // of the signature.
            let r = unsafe {
                self.natives
                    .call_own(&OWN[Native::Exists as usize], &mut args)
            };
            matches!(r.as_deref(), Ok([Value::Bool(true)]))
        };
        match need {
            Need::Nothing => true,
            Need::Entity(e) => exists(*e),
            Need::Player => {
                // SAFETY: as above. The player ped native takes no argument.
                let ped = unsafe { self.natives.call_own(&OWN[Native::Ped as usize], &mut []) };
                matches!(ped.as_deref(), Ok([Value::Entity(e)]) if exists(*e))
            }
        }
    }

    /// The elected script thread of this tick.
    fn owner(&self) -> Option<i64> {
        Some(i64::from(self.thread))
    }

    fn on_host(&self) -> bool {
        self.on_host
    }

    /// Every native that a script calls by id runs on the elected script thread. The catalogue
    /// marks a handler that reaches the running script only when a direct call shows it. A
    /// handler that reaches it through a pointer has no mark, for example RENDER_SCRIPT_CAMS.
    fn native_needs_host(&self, _id: u64) -> bool {
        true
    }

    fn released(&mut self, what: &'static str) {
        match what {
            own::TRAFFIC => own::hold().end(),
            own::CAMERA => own::rendering_ended(),
            _ => {}
        }
    }

    fn own_holds(&self, name: &str) -> Option<&'static str> {
        own::holds(name)
    }

    fn own_needs_host(&self, name: &str) -> bool {
        own::needs_host(name)
    }

    /// The binding tables of this title ([`super::bindings`]).
    fn bindings(&self) -> &'static [nativ64_script::Binding] {
        super::bindings::all()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_host_thread_counts_changes() {
        let mut h = HostThread::default();
        h.note(7);
        h.note(7);
        h.note(9);
        assert_eq!(
            h,
            HostThread {
                first: Some(7),
                last: Some(9),
                changes: 1
            }
        );
    }
}
