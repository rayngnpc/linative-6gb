//! Where the runner's mod host plugs into the title's load and script tick: a loader run while
//! the title is being loaded (inside the patcher, so mods can stage their patches), and an
//! observer run on each script thread that calls the hooked native, with the title's frame count.

use std::sync::OnceLock;

static LOADER: OnceLock<fn(usize)> = OnceLock::new();
static OBSERVER: OnceLock<fn(u32)> = OnceLock::new();

/// `load(base)` runs once, while the image at `base` is loaded, after the title's own hook sets
/// and before any title code. Setting it also places the script tick. Call before loading.
pub fn set_loader(load: fn(usize)) -> bool {
    LOADER.set(load).is_ok()
}

/// `observe(frame)` runs on each script thread that calls the hooked native, inside the handler.
pub fn set_script_observer(observe: fn(u32)) -> bool {
    OBSERVER.set(observe).is_ok()
}

pub(crate) fn loader() -> Option<fn(usize)> {
    LOADER.get().copied()
}

pub(crate) fn observer() -> Option<fn(u32)> {
    OBSERVER.get().copied()
}

/// Calls a script native by id with the mod's cells (`Natives::call_raw`): on a script thread,
/// inside the script tick. False before the tick is placed or for an id not proven here.
pub fn call_native(id: u64, args: &[u64], ret: &mut [u64]) -> bool {
    // SAFETY: the mod host calls this only from its script observer, inside the hooked handler.
    crate::hle::cheats::script::natives().is_some_and(|n| unsafe { n.call_raw(id, args, ret) })
}

/// Whether the title has a proven handler for `id`.
pub fn native_exists(id: u64) -> bool {
    crate::hle::cheats::script::natives().is_some_and(|n| n.address(id).is_ok())
}
