//! A copy of larp-hle's `cheats.rs` (GPL-3.0-or-later) with rule R1 (`extern "win64"` for the
//! title's functions). The hook is this crate's `hooks::cheats`.
//!
//! The settings menu's Cheats page runs the title's own cheats
//! (`crate::tables::cheats`, where what each does and how it was found is
//! written down): the menu queues an item ([`request`]) and the title
//! thread runs it at the next call of the title's cheat input update
//! ([`tick`], from the hook `apps/larp` `hooks.rs` `cheats`), right after
//! the title's own reader, which is where the title runs a cheat whose code
//! matched. Actions require a pick. The optional speedometer samples here, never from F9.
//!
//! The page and the hook are off unless the host turns them on
//! ([`switch_on`], before the hook set runs): larp asked `LARP_CHEATS=1`,
//! nativ64 `NATIV64_CHEATS=1`. Off, the menu has no Cheats page and the
//! title's code is not touched.
//!
//! Before anything is called, [`hooked`] compares every function's first
//! instructions with the table and checks that the title's own cheat table
//! names the same function for each index; an item whose code differs is
//! not offered.

mod speed;
pub(crate) mod script;
pub use script::natives;
#[cfg(feature = "scripting")]
pub use script::lua::{HostThread, host_thread as lua_host_thread, started as lua_started};
pub mod edit;
pub mod events;
pub mod remote;

use speed::{VehicleSpeed, set_vehicle_speed};
pub use speed::vehicle_speed_text;
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use crate::tables::cheats::{Action, ClockPick, ITEMS, Money, Queue, Request, Table};

/// The build's table, the image's base and which items passed the check.
struct Hooked {
    table: &'static Table,
    base: usize,
    usable: Vec<Result<(), Refusal>>,
    verified_slot: bool,
    transitions: bool,
    speed: Option<speed::Units>,
}

/// Host-owned coordinates. Optional facing is in radians, as returned by the heading native.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Position { pub xyz: [f64; 3], pub heading: Option<f32> }

/// Identity, not a reference: publication does not pin the ped or its components.
#[derive(Copy, Clone, PartialEq, Eq)]
struct Player { ped: usize, handle: u32 }

impl Hooked {
    fn slot(&self) -> *const usize { (self.base + self.table.player) as *const usize }

    /// A clear flag is only a veto lifted. The title can still free a link between
    /// this check and the call; this does not establish component readiness.
    fn transitioning(&self) -> bool {
        if !self.transitions { return false; }
        // Both globals and all offsets are inside the digest- and instruction-checked image.
        unsafe {
            if ((self.base + 0x7453ed0) as *const u32).read_volatile() != 0 { return true; }
            let state = self.base + 0x76d4a40;
            let offset = match (state as *const u32).read_volatile() {
                3 => 0x150, 4 => 0x1c0, 5 => 0x290, _ => 0x10,
            };
            ((state + offset + 0x38) as *const u8).read_volatile() != 0
        }
    }

    fn player(&self) -> Option<Player> {
        // SAFETY: the aligned slot is in the installed, mapped image.
        if self.transitioning() { return None; }
        let ped = unsafe { self.slot().read_volatile() };
        if ped == 0 { return None; }
        // The title might already have unmapped the ped. A short/faulted copy is
        // not an identity. Don't dereference a potentially dead Rust pointer.
        let mut handle = 0u32;
        let local = libc::iovec { iov_base: (&raw mut handle).cast(), iov_len: 4 };
        let remote = libc::iovec { iov_base: ped.checked_add(self.table.player_handle_at)? as *mut _, iov_len: 4 };
        let n = unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
        (n == 4 && handle & 0x1ffff != 0x1ffff && unsafe { self.slot().read_volatile() } == ped)
            .then_some(Player { ped, handle })
    }

    fn with_player<T>(&self, expected: Player, call: impl FnOnce(u32) -> T) -> Option<T> {
        self.player().filter(|p| *p == expected).map(|p| call(p.handle))
    }

    /// On the title thread, the same pointer and full handle count as the same entity,
    /// including a clear and restore between observations. This does not pin the ped:
    /// a store or destruction after the check or during the native call can still race it.
    fn with_current<T>(&self, generation: u64, expected: Player, call: impl FnOnce(u32) -> T) -> Option<T> {
        if world().ready() != Ok(generation) { return None; }
        self.with_player(expected, call)
    }
}

static HOOKED: OnceLock<Hooked> = OnceLock::new();
// The keyboard never reads a title pointer. It can only pick in the generation
// published by the title thread; the queue and that publication change together.
struct World {
    generation: u64,
    player: Option<Player>,
    loading: bool,
    sample: bool,
    queue: Queue,
    script: std::collections::VecDeque<(u64, script::Pick)>,
    meter: speed::Meter,
    /// A script's clock set ([`request_clock_from_script`]): the world and the minute of the day.
    clock_command: Option<(u64, u16)>,
}

static WORLD: Mutex<World> = Mutex::new(World {
    generation: 0, player: None, loading: false, sample: false, queue: Queue::new(), script: script::queue(), meter: speed::Meter::new(),
    clock_command: None,
});

fn world() -> MutexGuard<'static, World> {
    WORLD.lock().unwrap_or_else(|e| e.into_inner())
}

impl World {
    fn invalidate(&mut self) -> (u64, bool) {
        let old = self.generation;
        self.generation = old.checked_add(1).expect("world generation exhausted");
        self.player = None;
        self.sample = false;
        self.meter = speed::Meter::new();
        if HOOKED.get().is_some_and(|h| h.speed.is_some()) { set_vehicle_speed(VehicleSpeed::NoReading); }
        let dropped = !self.queue.is_empty() || !self.script.is_empty();
        self.script.clear();
        self.queue = Queue::new();
        self.clock_command = None;
        #[cfg(feature = "scripting")]
        remote::expire(old);
        (old, dropped)
    }

    /// Only a player handle was published. Resolve feature targets (vehicle, transform)
    /// inside dispatch and return copied values, never pointers.
    fn ready(&self) -> Result<u64, Refusal> {
        self.player.map(|_| self.generation).ok_or(Refusal::WorldChanged)
    }

    fn enqueue(&mut self, generation: u64, item: usize, clock: Option<ClockPick>) -> Result<(), Refusal> {
        if self.ready()? != generation { return Err(Refusal::WorldChanged); }
        self.queue.push_for(generation, item, clock).map_err(|why| match why {
            crate::tables::cheats::Refused::Full => Refusal::Busy,
            _ => Refusal::PickTime,
        })
    }
}

// A session may start while a dequeued pick is waiting for the menu lock.
// Serialize the final epoch check and the synchronous title call with session
// startup, not with keyboard input. None of these calls starts a session.
static DISPATCH: Mutex<()> = Mutex::new(());

/// The existing render-phase creation hook brackets session startup. Don't
/// admit picks again until a reader *after* creation publishes a player.
pub(crate) fn session_loading(loading: bool) {
    if loading { script::session_started(); }
    if !PLACED.load(Ordering::Acquire) { return; }
    let dispatch = DISPATCH.lock().unwrap_or_else(|e| e.into_inner());
    let mut w = world();
    w.loading = loading;
    let (old, dropped) = w.invalidate();
    drop(w); // settings input takes the menu lock before WORLD
    drop(dispatch);
    super::settings::world_invalidated(old, dropped);
}

/// The host's switch: the page is shown and the hook may be placed.
static ON: AtomicBool = AtomicBool::new(false);
/// Set once the hook that calls [`tick`] is in place.
static PLACED: AtomicBool = AtomicBool::new(false);
/// Items run since the start (for the log and the tests).
static RUN: AtomicU32 = AtomicU32::new(0);

/// Why an item was not queued.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// The hook is not placed (another build, or its code differed).
    NotHooked,
    /// This item's code in the title is not what the table says.
    Unavailable,
    /// Too many requests wait already.
    Busy,
    PickTime,
    WorldChanged,
    UnverifiedPlayer,
}

impl Refusal {
    /// A line for the menu.
    pub fn text(self) -> &'static str {
        match self {
            Refusal::NotHooked => "Not available: the cheat hook is not placed for this build.",
            Refusal::Unavailable => "Not available: the title's code for it is not what was expected.",
            Refusal::WorldChanged => "Not run: no current player or the world changed. Pick again.",
            Refusal::UnverifiedPlayer => "Not available: the player identity or transition code is unverified.",
            Refusal::PickTime => "Choose a clock time first.",
            Refusal::Busy => "Wait: the cheats picked before have not run yet.",
        }
    }
}

/// Whether the title's code at `base + rva` is `entry`.
///
/// # Safety
/// `base` is the mapped title image `table` is for.
unsafe fn holds(base: usize, rva: usize, entry: &[u8]) -> bool {
    // SAFETY: code of the mapped image (the caller), read only.
    unsafe { std::slice::from_raw_parts((base + rva) as *const u8, entry.len()) == entry }
}

/// The page's items checked against the image at `base`, which `table` is
/// for; the hook is about to be placed. Returns how many items can run.
/// Call before the title runs.
///
/// # Safety
/// `base` is the mapped title image, with its relocations applied.
pub unsafe fn hooked(table: &'static Table, base: usize, reviewed: bool) -> usize {
    // The clear is an atexit callback, not a session notification. These
    // slices identify the slot and the full handle field.
    let transitions = reviewed && !table.transition_evidence.is_empty() &&
        table.transition_evidence.iter().all(|&(at, bytes)| unsafe { holds(base, at, bytes) });
    let verified_slot = (!reviewed || transitions) && table.player_evidence.iter().all(|&(at, bytes)| unsafe { holds(base, at, bytes) });
    let position = transitions && !table.position_evidence.is_empty()
        && table.position_evidence.iter().all(|&(at, bytes)| unsafe { holds(base, at, bytes) });
    let usable: Vec<_> = ITEMS
        .iter()
        .map(|item| match item.action {
            Action::Title(index) => table.cheat(index).is_some_and(|c| {
                // SAFETY: the image's code and its cheat table (the caller).
                let slot = unsafe { ((base + table.dispatch + 8 * index) as *const usize).read_unaligned() };
                // SAFETY: as above.
                slot == base + c.rva && unsafe { holds(base, c.rva, c.entry) }
            }),
            // SAFETY: as above.
            Action::HoursForward(_) | Action::ClockTo(_) | Action::ClockPicker => unsafe { holds(base, table.clock_forward, table.clock_forward_entry) },
            Action::SavePosition | Action::ReadCash | Action::RepairVehicle => transitions,
            Action::Money(_) => table.money.is_some_and(|m| {
                let calls = [m.is_player, m.inventory_of, m.list_item, m.add, m.free];
                // SAFETY: as above.
                calls.iter().all(|c| unsafe { holds(base, c.rva, c.entry) })
                    && m.evidence.iter().all(|&(rva, bytes)| unsafe { holds(base, rva, bytes) })
            }),
        })
        .zip(ITEMS)
        .map(|(matches, item)| match (matches, item.action) {
            (false, _) => Err(Refusal::Unavailable),
            (true, _) if !verified_slot => Err(Refusal::UnverifiedPlayer),
            (true, _) => Ok(()),
        })
        .collect();
    let n = usable.iter().filter(|u| u.is_ok()).count();
    for (item, ok) in ITEMS.iter().zip(&usable) {
        if let Err(why) = ok {
            title_log!("cheats: {}: {}", item.key, why.text());
        }
    }
    let units = speed::Units::setting(std::env::var("NATIV64_SPEEDOMETER").ok().as_deref());
    let motion = verified_slot && position && !table.speed_evidence.is_empty()
        && table.speed_evidence.iter().all(|&(at, bytes)| unsafe { holds(base, at, bytes) });
    let speed = units.filter(|_| on() && motion);
    if on() && units.is_some() && speed.is_none() { set_vehicle_speed(VehicleSpeed::Unverified); }
    let _ = HOOKED.set(Hooked { table, base, usable, verified_slot, transitions, speed });
    n
}

/// The host's switch is on: the menu shows the Cheats page and the hook set
/// may be placed. Call before the hook set.
pub fn switch_on() {
    ON.store(true, Ordering::Release);
}

/// Whether the host's switch is on (the menu shows the Cheats page).
pub fn on() -> bool {
    ON.load(Ordering::Acquire)
}

/// The hook that calls [`tick`] is in place (after [`hooked`]): the page's
/// items can be picked from now on.
pub fn placed() {
    PLACED.store(on() && HOOKED.get().is_some(), Ordering::Release);
    if on() && HOOKED.get().is_some_and(|h| h.speed.is_some()) { set_vehicle_speed(VehicleSpeed::NoReading); }
}

/// Ready for the vkx menu only after the checked reader was installed.
pub fn active() -> bool { PLACED.load(Ordering::Acquire) }

/// Whether item `item` of `crate::tables::cheats::ITEMS` can run in this
/// process.
pub fn available(item: usize) -> Result<(), Refusal> {
    if !PLACED.load(Ordering::Acquire) {
        return Err(Refusal::NotHooked);
    }
    let h = HOOKED.get().ok_or(Refusal::NotHooked)?;
    h.usable.get(item).copied().unwrap_or(Err(Refusal::Unavailable))?;
    if script::Pick::catalog(ITEMS[item].action).is_some_and(|p| !p.verified()) { return Err(Refusal::Unavailable); }
    Ok(())
}

pub(crate) fn generation_current(generation: u64) -> bool { world().ready() == Ok(generation) }

/// Item `item` to be run once by the title thread, at the cheat input's
/// next update.
pub fn request(item: usize) -> Result<(), Refusal> {
    available(item)?;
    if let Some(pick) = script::Pick::catalog(ITEMS[item].action) { return script::request(pick); }
    if ITEMS[item].action == Action::ClockPicker { return Err(Refusal::PickTime); }
    let mut w = world();
    let generation = w.ready()?;
    w.enqueue(generation, item, None)
}

/// Only the title thread reads the clock. Bind even the waiting editor to its world.
pub(crate) fn sample_clock() -> Result<u64, Refusal> {
    let mut w = world();
    let generation = w.ready()?;
    w.sample = true;
    Ok(generation)
}

pub(crate) fn request_time(item: usize, generation: u64, pick: ClockPick) -> Result<(), Refusal> {
    available(item)?;
    world().enqueue(generation, item, Some(pick))
}

/// The clock picker's item, the one a script's clock set runs as.
fn clock_picker() -> Option<usize> {
    ITEMS.iter().position(|i| i.action == Action::ClockPicker)
}

/// A script sets the clock to `minute` of the day at the title thread's next update, with the
/// clock picker's checks and setter. A later set replaces a set that did not run yet.
#[cfg(feature = "scripting")]
pub(crate) fn request_clock_from_script(minute: u16) -> Result<(), Refusal> {
    available(clock_picker().ok_or(Refusal::Unavailable)?)?;
    let mut w = world();
    let generation = w.ready()?;
    w.clock_command = Some((generation, minute));
    Ok(())
}

/// The title's clock now: hour, minute and second. The script thread reads the three cells
/// while the title thread can move them, so a read can see a minute that just rolled over.
#[cfg(feature = "scripting")]
pub(crate) fn clock_now() -> Option<(i32, i32, i32)> {
    available(clock_picker()?).ok()?;
    let h = HOOKED.get()?;
    let p = (h.base + h.table.clock) as *const i32;
    // SAFETY: three i32 of the checked build's clock (`hooked` compared the image).
    Some(unsafe { (p.read_volatile(), p.add(1).read_volatile(), p.add(2).read_volatile()) })
}

/// How many items have run since the start.
pub fn runs() -> u32 {
    RUN.load(Ordering::Relaxed)
}

/// The transaction the title's money reward builds on its stack (0x40
/// bytes: the vtable, then fields; the lists at +0x20 and +0x30 are the
/// title's own, filled by its calls).
#[repr(C, align(16))]
struct Transaction([u8; 0x40]);

/// An item of a transaction: the item's hash, how many, a byte (0).
#[repr(C)]
struct ItemCount {
    hash: u32,
    count: f32,
    flag: u8,
    _pad: [u8; 3],
}

/// Gives the player `dollars` as the title's money pickup does
/// (`crate::tables::cheats::Money`). False if the handle is not a player's or
/// the player has no inventory; None if the world or player changed.
///
/// # Safety
/// On the title thread under DISPATCH; `h` is the image `m` was compared against.
unsafe fn give_money(h: &Hooked, m: &Money, generation: u64, expected: Player, dollars: u32) -> Option<bool> {
    let base = h.base;
    // SAFETY (the transmutes below): the title's functions of this build, their code compared
    // at `hooked`, called with the arguments the title's money reward gives them.
    let is_player: extern "win64" fn(u32) -> u8 = unsafe { std::mem::transmute(base + m.is_player.rva) };
    if h.with_current(generation, expected, |handle| is_player(handle))? & 1 == 0 {
        return Some(false);
    }
    let inventory_of: extern "win64" fn(u32) -> usize = unsafe { std::mem::transmute(base + m.inventory_of.rva) };
    let inventory = h.with_current(generation, expected, |handle| inventory_of(handle))?;
    if inventory == 0 {
        return Some(false);
    }
    let mut t = Transaction([0; 0x40]);
    t.0[..8].copy_from_slice(&((base + m.transaction_vtable) as u64).to_le_bytes());
    t.0[0x10..0x14].copy_from_slice(&m.source.to_le_bytes());
    t.0[0x18..0x1c].copy_from_slice(&m.kind.to_le_bytes());
    let mut item = ItemCount { hash: m.item, count: dollars as f32, flag: 0, _pad: [0; 3] };
    let mut flags = 0u8;
    let list_item: extern "win64" fn(*mut Transaction, *mut ItemCount) = unsafe { std::mem::transmute(base + m.list_item.rva) };
    list_item(&mut t, &mut item);
    let add: extern "win64" fn(usize, *mut ItemCount, *mut Transaction, *mut u8) = unsafe { std::mem::transmute(base + m.add.rva) };
    let added = h.with_current(generation, expected, |_| add(inventory, &mut item, &mut t, &mut flags));
    // What the title's calls allocated for the transaction's lists, freed as the reward does.
    let free: extern "win64" fn(usize) = unsafe { std::mem::transmute(base + m.free.rva) };
    for at in m.lists_at {
        let list = u64::from_le_bytes(t.0[at..at + 8].try_into().unwrap()) as usize;
        if list != 0 {
            free(list);
        }
    }
    added.map(|()| true)
}

/// The title thread, in its cheat input update after the reader: the
/// oldest pick can run if the world that accepted it is still current.
pub fn tick() {
    let Some(h) = HOOKED.get() else { return };
    let clock = || unsafe {
        // Three i32s of the checked build, read here only on the title thread.
        let p = (h.base + h.table.clock) as *const i32;
        (p.read_volatile(), p.add(1).read_volatile(), p.add(2).read_volatile())
    };
    if !h.verified_slot { return; }
    let dispatch = DISPATCH.lock().unwrap_or_else(|e| e.into_inner());
    let mut w = world();
    if w.loading { return; }
    let player = h.player();
    let changed = (player != w.player).then(|| w.invalidate());
    w.player = player;
    let generation = w.generation;
    let sample = std::mem::take(&mut w.sample) && player.is_some();
    let req = w.queue.pop().filter(|r| r.generation == generation);
    let clock_command = w.clock_command.take().filter(|c| c.0 == generation);
    drop(w);
    drop(dispatch);
    if let Some((old, dropped)) = changed { super::settings::world_invalidated(old, dropped); }
    if let (Some(units), Some(expected)) = (h.speed, player) {
        let _guard = DISPATCH.lock().unwrap_or_else(|e| e.into_inner());
        let mut w = world();
        if w.ready() == Ok(generation) && PLACED.load(Ordering::Acquire) {
            let value = w.meter.tick(units, std::time::Instant::now(), || {
                let reading = h.with_player(expected, |_| speed::read(h.base, expected))??;
                h.with_player(expected, |_| reading)
            });
            set_vehicle_speed(value);
        }
    }
    if sample { super::settings::clock_sampled(generation, clock()); }
    if let (Some(req), Some(expected)) = (req, player) {
        run_pick(h, expected, req, clock);
    }
    if let Some((_, minute)) = clock_command {
        let now = clock();
        let ran = match (player, clock_picker(), ClockPick::preview(minute, now)) {
            (Some(expected), Some(item), Some(pick)) =>
                run_pick(h, expected, Request { generation, item, clock: Some(pick) }, || now),
            _ => false,
        };
        if !ran {
            eprintln!("nativ64-title: a script's clock set to {:02}:{:02} did not run: the title's clock or player is not ready",
                      minute / 60, minute % 60);
        }
    }
    if let Some(expected) = player && let Some(dollars) = edit::take(generation) {
        let result = match h.table.money.as_ref().filter(|_| money_usable(h)) {
            None => edit::Taken::Unavailable,
            Some(m) => {
                let _guard = DISPATCH.lock().unwrap_or_else(|e| e.into_inner());
                // SAFETY: on the title thread, the image compared at `hooked`, its player.
                match unsafe { give_money(h, m, generation, expected, dollars) } {
                    Some(true) => edit::Taken::Given,
                    Some(false) => edit::Taken::NoInventory,
                    None => edit::Taken::WorldChanged,
                }
            }
        };
        edit::taken(result);
    }
}

/// The money items passed the check at [`hooked`]: the money path is this build's.
fn money_usable(h: &Hooked) -> bool {
    ITEMS.iter().zip(&h.usable).any(|(item, ok)| matches!(item.action, Action::Money(_)) && ok.is_ok())
}

/// Whether the launcher's cash edit can raise the balance in this process.
pub(crate) fn edit_money_usable() -> bool { HOOKED.get().is_some_and(money_usable) }

/// Runs a dequeued pick on the title thread. True if it ran.
fn run_pick(h: &Hooked, expected: Player, req: Request, clock: impl FnOnce() -> (i32, i32, i32)) -> bool {
    let i = req.item;
    let item = &ITEMS[i];
    if h.usable[i].is_err() {
        return false;
    }
    // A replacement since dequeue also expires any backlog and the editor.
    let changed_after_dequeue = || {
        let mut w = world();
        if w.generation != req.generation { return false; }
        let (old, _) = w.invalidate();
        drop(w);
        super::settings::world_invalidated(old, true);
        false
    };
    // Take DISPATCH after any clock preview, not while preparing it. The session
    // hook takes the same lock, so the checked generation lasts through the call.
    let lock_dispatch = || DISPATCH.lock().unwrap_or_else(|e| e.into_inner());
    match item.action {
        Action::SavePosition | Action::ReadCash | Action::RepairVehicle => return false, // script queue only
        Action::Money(dollars) => {
            let Some(m) = h.table.money.as_ref() else { return false };
            // SAFETY: on the title thread, the image compared at `hooked`, its player.
            let _guard = lock_dispatch();
            let Some(given) = (unsafe { give_money(h, m, req.generation, expected, dollars) }) else {
                return changed_after_dequeue();
            };
            if !given {
                title_log!("cheats: {} not run: the player ped has no inventory now", item.key);
                return false;
            }
        }
        Action::Title(index) => {
            let Some(c) = h.table.cheat(index) else { return false };
            // SAFETY: the title's cheat function of this index, its code compared at
            // `hooked`; it takes nothing and returns nothing, and runs on the title thread
            // where the title's own dispatch calls it.
            let f: extern "win64" fn() = unsafe { std::mem::transmute(h.base + c.rva) };
            let _guard = lock_dispatch();
            if h.with_current(req.generation, expected, |_| f()).is_none() { return changed_after_dequeue(); }
        }
        action @ (Action::HoursForward(_) | Action::ClockTo(_) | Action::ClockPicker) => {
            let now = clock();
            let (hour, minute, second) = if let Some(pick) = req.clock {
                if !pick.still_matches(now) {
                    super::settings::clock_moved();
                    return false;
                }
                pick.time()
            } else {
                let Some(time) = crate::tables::cheats::clock_after(now, action) else { return false };
                time
            };
            // SAFETY: the title's clock setter, its code compared at `hooked`, with its
            // three arguments in range.
            let f: extern "win64" fn(i32, i32, i32) = unsafe { std::mem::transmute(h.base + h.table.clock_forward) };
            let _guard = lock_dispatch();
            if h.with_current(req.generation, expected, |_| f(hour, minute, second)).is_none() { return changed_after_dequeue(); }
        }
    }
    RUN.fetch_add(1, Ordering::Relaxed);
    title_log!("cheats: ran {} ({})", item.key, item.label);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_generation_during_clock_preview_refuses_the_setter() {
        static SETS: AtomicU32 = AtomicU32::new(0);
        extern "win64" fn setter(_: i32, _: i32, _: i32) { SETS.fetch_add(1, Ordering::Relaxed); }
        let ped = [0u32; 64];
        let slot = ped.as_ptr() as usize;
        let table = Box::leak(Box::new(Table {
            player: &slot as *const usize as usize, clock_forward: setter as *const () as usize,
            ..crate::tables::cheats::TABLES[0]
        }));
        let h = Hooked { base: 0, table, usable: vec![Ok(()); ITEMS.len()], verified_slot: true, transitions: false, speed: None };
        let expected = h.player().unwrap();
        let mut w = world();
        w.player = Some(expected);
        let now = (11, 45, 0);
        let req = Request { generation: w.generation, item: ITEMS.iter().position(|i| i.action == Action::ClockPicker).unwrap(),
            clock: ClockPick::preview(720, now) };
        drop(w);
        run_pick(&h, expected, req, || now);
        assert_eq!(SETS.load(Ordering::Relaxed), 1);
        run_pick(&h, expected, req, || {
            let mut w = world();
            w.invalidate();
            w.player = Some(expected); // the new session published the very same player
            now
        });
        assert_eq!(SETS.load(Ordering::Relaxed), 1);
        world().invalidate();
    }

    #[test]
    fn replacement_after_dequeue_cannot_use_the_published_handle() {
        let table = &crate::tables::cheats::TABLES[0];
        let mut a = [0u32; 64];
        let mut b = a;
        let mut slot = a.as_ptr() as usize;
        let h = Hooked { base: (&raw const slot as usize) - table.player, table, usable: vec![], verified_slot: true, transitions: false, speed: None };
        let picked = h.player().unwrap();
        unsafe { (&raw mut slot).write_volatile(b.as_mut_ptr() as usize) }; // same handle, other ped
        assert!(h.with_player(picked, |_| panic!("called for replacement ped")).is_none());
        unsafe { (&raw mut slot).write_volatile(a.as_mut_ptr() as usize) };
        a[table.player_handle_at / 4] = 1 << 22; // same ped, different full handle
        assert!(h.with_player(picked, |_| panic!("called for replacement handle")).is_none());
        std::hint::black_box(a);
    }
}
