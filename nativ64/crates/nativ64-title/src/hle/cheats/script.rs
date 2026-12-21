//! Runs synchronously inside a title VM handler, before forwarding. Nothing
//! here installs title TLS or retains a script pointer across calls.
mod moves;
pub(crate) mod god;
pub(crate) mod weather;
#[cfg(feature = "scripting")]
pub(crate) mod lua;
#[cfg(feature = "scripting")]
mod own;
#[cfg(feature = "scripting")]
mod bench;
use super::*;
use crate::hle::natives::{Cells, Context, Handler, Natives, RET_CELLS, invoke};
use crate::tables::cheats::script::{DISPLACED, Native, OWN};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize};
use std::time::{Duration, Instant};

/// The proven handlers of the image. Our own natives ([`OWN`]) are called through them.
struct Bindings { natives: Natives }
static BINDINGS: OnceLock<Bindings> = OnceLock::new();
/// The image's base once both weather handlers are proven ([`weather`]).
static WEATHER: OnceLock<usize> = OnceLock::new();
/// The weather to start each world with (`NATIV64_WEATHER`), read at install.
static START_WEATHER: OnceLock<Option<usize>> = OnceLock::new();
/// A weather picked on the Cheats page, for the world it was picked in.
static WEATHER_PICK: Mutex<Option<(u64, weather::Weather)>> = Mutex::new(None);
/// The rain held while the player's Rain is forced, across loads ([`weather::RainHold`]).
static RAIN: Mutex<weather::RainHold> = Mutex::new(weather::RainHold { held: None, report: None, live: 0 });
/// Script ticks of a world, with its player, before the start weather is set: the world has
/// finished loading and its first scripts have run.
const START_AFTER: u32 = 150;
/// Script ticks after the start weather when the log says whether the world kept it.
const CHECK_AFTER: u32 = 1800;
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
/// Hooked calls that found the script state or the dispatch lock taken, and so made no tick:
/// another OS thread was in the hook, the title thread held the dispatch lock, or a handler
/// called the hooked native inside a tick. `script status` shows the count of a run: it tells
/// whether a missed frame came from a lock.
pub(crate) static BUSY: AtomicU64 = AtomicU64::new(0);

impl Bindings {
    fn has(&self, n: Native) -> bool { self.natives.address(OWN[n as usize].id).is_ok() }

    /// Only typed feature wrappers in this module can construct a call. Even
    /// void handlers get fresh writable result space. Entities occupy two cells.
    fn call(&self, n: Native, input: &[u64]) -> [u64; RET_CELLS] {
        let own = &OWN[n as usize];
        assert!(input.len() == own.argc());
        let addr = self.natives.address(own.id).expect("a proven native");
        // SAFETY: the script tick, a proven handler, our cells for it.
        unsafe { invoke(addr, input, own.retc()) }
    }
}

/// DISPATCH holds the session stable for this tick, not the player or their seat.
struct Turn<'a> { bindings: &'a Bindings, hooked: &'a Hooked, expected: Player }

impl Turn<'_> {
    fn check(&self, mover: moves::Entity) -> Result<(), &'static str> {
        let current = || self.hooked.player() == Some(self.expected);
        if !current() { return Err("Pick cancelled: player changed."); }
        if self.bindings.mover() != Some(mover) { return Err("Pick cancelled: mover changed."); }
        // Resolving the occupied vehicle itself calls into the title.
        if !current() { return Err("Pick cancelled: player changed."); }
        Ok(())
    }

    fn mutate(&self, mover: moves::Entity, n: Native, args: &[u64]) -> Result<(), &'static str> {
        self.check(mover)?;
        self.bindings.call(n, args);
        Ok(())
    }

    fn repair(&self) -> Result<Outcome, &'static str> {
        let b = self.bindings;
        let Some(vehicle) = b.ped().and_then(|ped| b.vehicle(ped)) else {
            return Ok(note("Get in a vehicle first"));
        };
        let [a,b] = vehicle.0;
        self.mutate(vehicle, Native::Fixed, &[a,b])?;
        for setter in [Native::Engine, Native::Body, Native::Tank] {
            self.mutate(vehicle, setter, &[a,b,u64::from(1000f32.to_bits())])?;
        }
        self.mutate(vehicle, Native::Dirt, &[a,b,0])?;
        Ok(note("Vehicle repaired."))
    }
}

impl Bindings {
    fn cash(&self) -> Option<u32> {
        let ped = self.ped()?;
        let inv = self.call(Native::Inventory, &ped.0)[0] as u32;
        if inv == u32::MAX { return None; }
        let mut zero = Cells([0u64; 8]);
        let mut guid = Cells([0u64; 8]);
        let mut record = Cells([0u64; 16]);
        let inv = u64::from(inv);
        if self.call(Native::Guid, &[inv, zero.0.as_mut_ptr() as u64, 0x7c407083, 0xf8248dc6, guid.0.as_mut_ptr() as u64])[0] == 0 { return None; }
        // The handler reads three cells (the inventory, the guid and the record).
        if self.call(Native::Item, &[inv, guid.0.as_mut_ptr() as u64, record.0.as_mut_ptr() as u64])[0] == 0 { return None; }
        Some(record.0[0x30 / 8] as u32)
    }
}

/// Only called during loading, for the digest-checked mapped image, after
/// the session and reader hooks have succeeded. Feature subsets fail closed.
pub(crate) unsafe fn install(base: usize) {
    if !HOOKED.get().is_some_and(|h| h.verified_slot && h.transitions) { return; }
    // SAFETY: the mapped image (the caller).
    let Some((natives, report)) = (unsafe { Natives::of_image(base) }) else {
        eprintln!("nativ64-title: script natives: the image's headers have no code section");
        return;
    };
    eprintln!("nativ64-title: script natives: {} of {} proven, {} disabled, scan and proof in {} ms",
              report.proven, report.proven + report.failures.len(), report.failures.len(), report.scan.as_millis());
    for o in OWN {
        if let Err(why) = natives.address(o.id) {
            eprintln!("nativ64-title: script natives: our {:?} ({:#018x}) is disabled: {why}", o.native, o.id);
        }
    }
    let mut bindings = Bindings { natives };
    if ![Native::Ped, Native::Frame, Native::Thread].into_iter().all(|n| bindings.has(n)) { return; }
    bind_weather(base, &bindings);
    god::bind(bindings.has(Native::Invincible));
    let ped = OWN[Native::Ped as usize].id;
    let Ok(addr) = bindings.natives.address(ped) else { return };
    match unsafe { crate::loader::detour(addr, DISPLACED, &[], hook as *const () as usize, &ORIGINAL) } {
        Ok(()) => {
            // The hook site's own code runs from the detour's copy.
            bindings.natives.redirect(ped, ORIGINAL.load(Ordering::Acquire));
            let _ = BINDINGS.set(bindings);
            // SAFETY: the mapped image (the caller); no title code runs yet.
            #[cfg(feature = "scripting")]
            unsafe { install_frame_site(base) };
        }
        Err(e) => title_log!("cheats: script-context hook not placed: {e}"),
    }
}

/// The title's script update that the frame site calls first ([`script_update`]).
#[cfg(feature = "scripting")]
static SCRIPT_UPDATE: AtomicUsize = AtomicUsize::new(0);

/// In place of the script job's call of the title's script update: the update as it was, then
/// the frame site of the script engine ([`own::frame_site`]). It runs once per title frame on
/// the OS thread of the scripts, after every script thread of the frame
/// (`tables::cheats::Table::script_update`).
#[cfg(feature = "scripting")]
extern "win64" fn script_update(paused: u8) {
    // SAFETY: the update that the call named, compared when the call was replaced. It takes
    // the pause flag in cl, and the caller reads nothing that it returns.
    let update: extern "win64" fn(u8) = unsafe { std::mem::transmute(SCRIPT_UPDATE.load(Ordering::Acquire)) };
    update(paused);
    if let Some(bindings) = BINDINGS.get() {
        own::frame_site(bindings);
    }
}

/// Replaces the script job's call of the title's script update with [`script_update`], if the
/// table's call names the update and all of the table's evidence is the image's code. Else
/// nothing changes, and the log gives the reason: the traffic factors then hold only in frames
/// with a tick.
///
/// # Safety
/// `base` is the mapped image of the table's build, relocated, before the title runs.
#[cfg(feature = "scripting")]
unsafe fn install_frame_site(base: usize) {
    let Some(t) = HOOKED.get().map(|h| h.table) else { return };
    let refuse = |why: String| eprintln!("nativ64-title: script frame site not placed: {why}; \
                                          the traffic factors hold only in frames with a script tick");
    if crate::tables::cheats::call_target(t.script_update.rva, t.script_update.bytes) != Some(t.script_update_fn) {
        return refuse("the table's call does not name the script update".into());
    }
    // SAFETY: code of the mapped image (the caller), read only.
    let differs = t.script_update_evidence.iter()
        .find(|&&(at, bytes)| unsafe { std::slice::from_raw_parts((base + at) as *const u8, bytes.len()) } != bytes);
    if let Some(&(at, _)) = differs {
        return refuse(format!("the title's code at title+{at:#x} is not the table's"));
    }
    SCRIPT_UPDATE.store(base + t.script_update_fn, Ordering::Release);
    // SAFETY: a direct call of this image (`call_site` compares its bytes); the hook has the
    // update's signature; no title code runs yet.
    match unsafe { crate::loader::call_site(base + t.script_update.rva, &t.script_update.bytes, script_update as *const () as usize) } {
        Ok(()) => eprintln!("nativ64-title: script frame site at title+{:#x}", t.script_update.rva),
        Err(e) => refuse(e.to_string()),
    }
}

/// The proven script natives of the image, once the script hook is placed.
pub fn natives() -> Option<&'static Natives> {
    BINDINGS.get().map(|b| &b.natives)
}

/// Binds the weather handlers if both are proven, and reads `NATIV64_WEATHER`.
fn bind_weather(base: usize, bindings: &Bindings) {
    let start = match weather::start_setting(std::env::var("NATIV64_WEATHER").ok().as_deref()) {
        Ok(start) => start,
        Err(why) => { eprintln!("nativ64-title: weather: {why}; the game's weather is left alone"); None }
    };
    let _ = START_WEATHER.set(start);
    let missing: Vec<&str> = [(Native::SetWeather, "SET_WEATHER_TYPE"), (Native::ClearWeather, "CLEAR_WEATHER_TYPE_PERSIST")]
        .into_iter().filter(|&(n, _)| !bindings.has(n)).map(|(_, name)| name).collect();
    if missing.is_empty() {
        let _ = WEATHER.set(base);
        match start {
            Some(i) => eprintln!("nativ64-title: weather: each world starts with {} (NATIV64_WEATHER)", weather::CHOICES[i].0),
            None => eprintln!("nativ64-title: weather: the Cheats page can pick it; the game's own until then"),
        }
    } else {
        let verb = if missing.len() == 1 { "is" } else { "are" };
        eprintln!("nativ64-title: weather: not available, the title's {} {verb} not proven", missing.join(" and "));
    }
}

/// Whether a weather can be picked in this process.
pub(crate) fn weather_available() -> bool { WEATHER.get().is_some() && BINDINGS.get().is_some() }

/// Whether god mode can be switched on in this process, and vehicle god mode.
pub(crate) fn god_available() -> (bool, bool) {
    let god = god::bound() && BINDINGS.get().is_some();
    (god, god && BINDINGS.get().is_some_and(|b| b.has(Native::Vehicle)))
}

/// A weather picked on the Cheats page, set at the script tick of the same world.
pub(crate) fn request_weather(pick: weather::Weather) -> Result<(), Refusal> {
    if !weather_available() { return Err(Refusal::Unavailable); }
    let generation = world().ready()?;
    *WEATHER_PICK.lock().unwrap_or_else(|e| e.into_inner()) = Some((generation, pick));
    Ok(())
}

#[derive(Default)]
struct Election {
    last: Option<u32>, start: Option<u32>, votes: BTreeMap<i32, (u32, u32)>,
    elected: Option<(i32, u32)>, serviced: Option<u32>,
    /// The thread of the vote before this one. It stays the host thread until this vote is over.
    before: Option<i32>,
}

impl Election {
    fn discontinuity(&self, frame: u32) -> bool {
        self.last.is_some_and(|last| frame < last || frame - last > 90)
    }
    /// A new vote in the same world.
    fn again(&self) -> Self {
        Self { before: self.elected(), ..Self::default() }
    }
    /// The elected script thread. During a later vote, it is the thread of the vote before.
    fn elected(&self) -> Option<i32> {
        self.elected.map(|e| e.0).or(self.before)
    }
    fn missing(&self, frame: u32) -> bool {
        self.elected.is_some_and(|(_, seen)| frame.saturating_sub(seen) > 90)
    }
    fn admits(&mut self, frame: u32, id: i32) -> bool {
        self.last = Some(frame);
        if id <= 0 || self.serviced == Some(frame) { return false; }
        if self.elected.is_none() {
            if frame - *self.start.get_or_insert(frame) < 60 {
                let vote = self.votes.entry(id).or_insert((0, frame));
                if vote.0 == 0 || vote.1 != frame { *vote = (vote.0 + 1, frame); }
                return false;
            }
            // Iteration is ascending by ID; preserve the first maximum.
            let (&winner, &(_, last)) = self.votes.iter().max_by_key(|&(id, (count, _))| (*count, std::cmp::Reverse(*id))).unwrap();
            self.elected = Some((winner, last));
            self.votes.clear();
        }
        if self.elected.map(|e| e.0) != Some(id) { return false; }
        self.elected = Some((id, frame));
        self.serviced = Some(frame);
        true
    }
}

/// `Typed`: coordinates that the user typed, with a height. `Ground`: typed x and y without a
/// height, placed on the ground as the waypoint move does.
#[derive(Clone, Copy)]
pub(crate) enum Move { Save, Saved(Position), Undo, Waypoint, Typed(Position), Ground([f64; 2]) }
pub(crate) use moves::COORDINATE_LIMIT;
/// `Lua`: a line for the script engine, and who gets the answer: the command with its ticket
/// ([`super::remote`]) or the Lua console of the Cheats page.
/// `Script`: a start, reload or stop of the script file, and who gets the answer.
#[derive(Clone)]
pub(crate) enum Pick {
    Move(Move), Cash, Repair,
    #[cfg(feature = "scripting")]
    Lua { line: String, reply: super::remote::Reply },
    #[cfg(feature = "scripting")]
    Script { command: super::remote::ScriptCommand, reply: super::remote::Reply },
}
impl Pick {
    pub(super) fn catalog(action: Action) -> Option<Self> {
        match action { Action::SavePosition => Some(Self::Move(Move::Save)), Action::ReadCash => Some(Self::Cash), Action::RepairVehicle => Some(Self::Repair), _ => None }
    }
    pub(crate) fn verified(&self) -> bool {
        BINDINGS.get().is_some_and(|b| match *self {
            Self::Move(m) => moves::SAVED.iter().all(|&n| b.has(n)) && match m {
                Move::Undo => b.has(Native::Loaded), Move::Waypoint => moves::WAYPOINT.iter().all(|&n| b.has(n)),
                Move::Ground(_) => b.has(Native::Ground), _ => true,
            },
            Self::Repair => [Native::Vehicle, Native::Fixed, Native::Engine, Native::Body, Native::Tank, Native::Dirt].into_iter().all(|n| b.has(n)),
            Self::Cash => [Native::Inventory, Native::Guid, Native::Item].into_iter().all(|n| b.has(n)),
            #[cfg(feature = "scripting")]
            Self::Lua { .. } | Self::Script { .. } => true,
        })
    }
    /// The ticket of the command that waits for the answer of this pick.
    #[cfg(feature = "scripting")]
    fn ticket(&self) -> Option<u64> {
        match self {
            Self::Lua { reply: super::remote::Reply::Sender(ticket), .. }
            | Self::Script { reply: super::remote::Reply::Sender(ticket), .. } => Some(*ticket),
            _ => None,
        }
    }
}

/// Whether a Lua line can run in this process: the build has the script engine and the script
/// hook is placed.
pub(crate) fn lua_available() -> bool {
    cfg!(feature = "scripting") && BINDINGS.get().is_some()
}

/// A Lua line of the command with `ticket`, for the next script tick.
#[cfg(feature = "scripting")]
pub(crate) fn request_lua(line: String, ticket: u64) -> Result<(), Refusal> {
    request(Pick::Lua { line, reply: super::remote::Reply::Sender(ticket) })
}

/// A line of the Cheats page's Lua console, for the next script tick. The caller does not wait:
/// the answer comes back as an [`Outcome::Console`] through `settings::script_done`.
#[cfg(feature = "scripting")]
pub(crate) fn request_lua_from_menu(line: String) -> Result<(), Refusal> {
    request(Pick::Lua { line, reply: super::remote::Reply::Menu })
}

/// A script command of the command with `ticket`, for the next script tick.
#[cfg(feature = "scripting")]
pub(crate) fn request_script(command: super::remote::ScriptCommand, ticket: u64) -> Result<(), Refusal> {
    request(Pick::Script { command, reply: super::remote::Reply::Sender(ticket) })
}

/// A script command of the Cheats page, for the next script tick. The caller does not wait:
/// the answer comes back as an [`Outcome::Note`] through `settings::script_done`.
#[cfg(feature = "scripting")]
pub(crate) fn request_script_from_menu(command: super::remote::ScriptCommand) -> Result<(), Refusal> {
    request(Pick::Script { command, reply: super::remote::Reply::Menu })
}

/// What the Cheats page shows and the script tick refreshes, at most once per [`WATCH_EVERY`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Watch {
    Off,
    /// The position and heading of the player (the Bookmarks subpage).
    Position,
    /// The state and log of the script engine (the Scripts subpage).
    #[cfg(feature = "scripting")]
    Scripts,
}
/// The time between two refreshes: two per second.
const WATCH_EVERY: Duration = Duration::from_millis(500);
/// The [`Watch`] that the Cheats page set, as its `u8` value.
static WATCH: AtomicU8 = AtomicU8::new(Watch::Off as u8);

/// The Cheats page shows `what` from now on. `Watch::Off` stops the refreshes.
pub(crate) fn watch(what: Watch) { WATCH.store(what as u8, Ordering::Release); }

fn watching() -> Watch {
    match WATCH.load(Ordering::Acquire) {
        v if v == Watch::Position as u8 => Watch::Position,
        #[cfg(feature = "scripting")]
        v if v == Watch::Scripts as u8 => Watch::Scripts,
        _ => Watch::Off,
    }
}

/// Whether a refresh of `what` is due at `now`. `last` is the time of the last refresh. It is
/// cleared while nothing is watched, so that the next watch refreshes at once.
fn watch_due(what: Watch, last: &mut Option<Instant>, now: Instant) -> bool {
    if what == Watch::Off {
        *last = None;
        return false;
    }
    if last.is_some_and(|t| now.duration_since(t) < WATCH_EVERY) { return false; }
    *last = Some(now);
    true
}

pub(crate) fn request(pick: Pick) -> Result<(), Refusal> {
    if !PLACED.load(Ordering::Acquire) || !pick.verified() { return Err(Refusal::Unavailable); }
    let mut w = world();
    let generation = w.ready()?;
    if w.script.len() >= crate::tables::cheats::Queue::LIMIT { return Err(Refusal::Busy); }
    // The command waits for its answer before the script tick can see the pick.
    #[cfg(feature = "scripting")]
    if pick.ticket().is_some() { super::remote::bind(generation); }
    w.script.push_back((generation, pick));
    Ok(())
}

/// `Live`: the position of a [`Watch::Position`] refresh. `Refresh`: a [`Watch::Scripts`] refresh.
pub(crate) enum Outcome {
    Position(Option<Position>), Note(String), Live(Option<Position>),
    #[cfg(feature = "scripting")]
    Refresh,
    /// The answer to a line of the Lua console: the printed lines and the values, or the error.
    #[cfg(feature = "scripting")]
    Console(Result<String, String>),
}
fn note(s: &str) -> Outcome { Outcome::Note(s.into()) }
type Queue = VecDeque<(u64, Pick)>;
pub(super) const fn queue() -> Queue { VecDeque::new() }

/// `watched`: the time of the last [`Watch`] refresh.
#[derive(Default)]
struct Script { generation: Option<u64>, election: Election, moves: moves::Moves, god: god::Keeper, watched: Option<Instant> }

/// The start weather's progress in one session (a load), not one player: a new player of the
/// same session (a death, a switch) keeps whatever weather the game or the player set.
struct WeatherTicks { session: u64, ticks: u32, started: bool, checked: bool }
static WEATHER_TICKS: Mutex<WeatherTicks> =
    Mutex::new(WeatherTicks { session: 0, ticks: 0, started: false, checked: false });
/// Sessions started (the session hook's loads).
static SESSIONS: AtomicU64 = AtomicU64::new(0);

/// A session starts loading (the session hook): the next world gets the start weather again.
pub(crate) fn session_started() { SESSIONS.fetch_add(1, Ordering::AcqRel); }
static SCRIPT: Mutex<Option<Script>> = Mutex::new(None);

/// Publish after releasing both dispatch locks; the menu never sees title storage.
enum Publication { Done(u64, Outcome), PlayerChanged(u64) }
impl Publication {
    fn publish(self) {
        use super::super::settings;
        match self {
            Self::Done(generation, outcome) => settings::script_done(generation, outcome),
            Self::PlayerChanged(old) => settings::world_invalidated(old, true),
        }
    }
}

impl Script {
    /// DISPATCH excludes session changes and the input reader's publication.
    /// It does not pin the player during native calls. Expire the same world
    /// as the reader would if a replacement is observed on either side.
    fn tick(&mut self, bindings: &Bindings, h: &Hooked) -> Option<Publication> {
        let (generation, expected) = { let w = world(); (w.generation, w.player?) };
        if self.generation != Some(generation) {
            // A script ends when the player or the world changes (not at the first tick).
            #[cfg(feature = "scripting")]
            if self.generation.is_some() && lua::started() {
                lua::world_changed(&bindings.natives, bindings.call(Native::Thread, &[])[0] as i32);
            }
            *self = Self { generation: Some(generation), ..Self::default() };
        }
        let frame = bindings.call(Native::Frame, &[])[0] as u32;
        let id = bindings.call(Native::Thread, &[])[0] as i32;
        if self.election.discontinuity(frame) || self.election.missing(frame) {
            let dropped = {
                let mut w = world();
                let dropped = !w.script.is_empty();
                #[cfg(feature = "scripting")]
                if w.script.iter().any(|p| p.1.ticket().is_some()) {
                    super::remote::answer(Err("the script context changed before the command ran"));
                }
                w.script.clear();
                dropped
            };
            let cancelled = self.moves.cancel(); // completed undo points belong to the world, not the script
            self.election = self.election.again();
            self.election.admits(frame, id);
            return (dropped || cancelled).then(|| Publication::Done(generation, note("Pick cancelled: script context changed.")));
        }
        // The commands run only on the elected thread, once per frame.
        let on_host = self.election.admits(frame, id);
        let outcome = if on_host { self.commands(bindings, h, generation, expected, id) } else { None };
        // One engine tick per frame, after the commands, on the first script thread of the frame
        // (see `lua::frame`). Nothing runs before the first Lua line.
        #[cfg(feature = "scripting")]
        if let Some(elected) = self.election.elected() && id > 0 && lua::started() && h.player() == Some(expected) {
            let timer = || bindings.has(Native::GameTimer).then(|| bindings.call(Native::GameTimer, &[])[0] as u32);
            lua::frame(&Turn { bindings, hooked: h, expected }, elected, on_host, frame, timer);
        }
        outcome
    }

    /// The commands of one admitted tick: the cash edit, the weather, god mode, and one pick.
    fn commands(&mut self, bindings: &Bindings, h: &Hooked, generation: u64, expected: Player, id: i32) -> Option<Publication> {
        #[cfg(not(feature = "scripting"))]
        let _ = id;
        if h.player() == Some(expected) {
            let read = [Native::Inventory, Native::Guid, Native::Item].into_iter().all(|n| bindings.has(n));
            super::edit::script_tick(generation, super::edit_money_usable(),
                                     || if read { bindings.cash() } else { None });
        }
        if let Some(&base) = WEATHER.get() && let Some(done) = self.weather(bindings, base, generation) { return Some(done); }
        if god::bound() && h.player() == Some(expected) {
            let (on, car) = (god::GOD.load(Ordering::Acquire), god::VEHICLE_GOD.load(Ordering::Acquire));
            self.god.tick(&god::Title { bindings }, on, car);
        }
        let now = std::time::Instant::now();
        // A refresh runs only in a tick without a pick or a move, so it never delays one.
        if !self.moves.active() && world().script.is_empty() && h.player() == Some(expected)
            && watch_due(watching(), &mut self.watched, now) {
            return Some(Publication::Done(generation, self.refresh(bindings)));
        }
        let pick = if self.moves.active() { None } else {
            let (epoch, pick) = world().script.pop_front()?;
            if epoch != generation { return None; }
            Some(pick)
        };
        let changed = || Publication::PlayerChanged(world().invalidate().0);
        if h.player() != Some(expected) { return Some(changed()); }
        let turn = Turn { bindings, hooked: h, expected };
        #[cfg(feature = "scripting")]
        if let Some(Pick::Lua { line, reply }) = &pick {
            let answer = lua::line(&turn, id, line, *reply)?;
            return Some(Publication::Done(generation, Outcome::Console(answer)));
        }
        #[cfg(feature = "scripting")]
        if let Some(Pick::Script { command, reply }) = &pick {
            let answer = lua::script(&turn, id, command, *reply)?;
            return Some(Publication::Done(generation, Outcome::Note(answer.unwrap_or_else(|e| format!("Error: {e}")))));
        }
        let outcome = match pick {
            None => self.moves.step(&turn, now),
            Some(Pick::Move(m)) => self.moves.start(m, &turn, now),
            Some(Pick::Repair) => turn.repair().map(Some),
            Some(Pick::Cash) => Ok(Some(Outcome::Note(bindings.cash().map_or_else(|| "Cash: n/a".into(), |q| format!("Cash: ${q}"))))),
            #[cfg(feature = "scripting")]
            Some(Pick::Lua { .. } | Pick::Script { .. }) => unreachable!("answered above"),
        };
        if h.player() != Some(expected) { return Some(changed()); }
        outcome.unwrap_or_else(|reason| Some(note(reason))).map(|o| Publication::Done(generation, o))
    }
}

impl Script {
    /// The value of the [`Watch`] refresh that is due. A position comes from the same reads
    /// as the bookmark pick.
    fn refresh(&self, bindings: &Bindings) -> Outcome {
        match watching() {
            #[cfg(feature = "scripting")]
            Watch::Scripts => Outcome::Refresh,
            _ => Outcome::Live(bindings.mover().and_then(|m| bindings.position(m))),
        }
    }

    /// On the script tick: the Cheats page's weather pick for this world, else the start weather
    /// once the world has run [`START_AFTER`] ticks.
    fn weather(&self, bindings: &Bindings, base: usize, generation: u64) -> Option<Publication> {
        let picked = {
            let mut p = WEATHER_PICK.lock().unwrap_or_else(|e| e.into_inner());
            match p.take() { Some((g, pick)) if g == generation => Some(pick), _ => None }
        };
        let mut rain = RAIN.lock().unwrap_or_else(|e| e.into_inner());
        rain.tick(base);
        let mut ticks = WEATHER_TICKS.lock().unwrap_or_else(|e| e.into_inner());
        let session = SESSIONS.load(Ordering::Acquire);
        if ticks.session != session { *ticks = WeatherTicks { session, ticks: 0, started: false, checked: false }; }
        if let Some(pick) = picked {
            ticks.started = true; // the player's pick stands over the start weather
            // SAFETY: the script tick, both handlers proven at install.
            let done = unsafe { weather::apply(base, bindings, pick) };
            eprintln!("nativ64-title: weather: picked {}: {done:?}", pick.label());
            rain.picked(base, pick, &done);
            return Some(Publication::Done(generation, note(&done.text())));
        }
        let start = START_WEATHER.get().copied().flatten()?;
        if ticks.started {
            // Once, a while after the start weather: whether the world's scripts kept it.
            if !ticks.checked {
                ticks.ticks += 1;
                if ticks.ticks >= START_AFTER + CHECK_AFTER {
                    ticks.checked = true;
                    let now = weather::forced(base);
                    let hash = now.and_then(|i| weather::known(base).and_then(|k| k.types.get(i).copied()));
                    eprintln!("nativ64-title: weather: {CHECK_AFTER} ticks later the forced type is {}",
                              match (now, hash) {
                                  (Some(i), Some(h)) => format!("index {i} ({h:#010x})"),
                                  (Some(i), None) => format!("index {i}"),
                                  (None, _) => "none: the schedule's weather runs".into(),
                              });
                }
            }
            return None;
        }
        ticks.ticks += 1;
        if ticks.ticks < START_AFTER { return None; }
        ticks.started = true;
        match weather::known(base) {
            Some(k) => eprintln!("nativ64-title: weather: the game has {}", weather::describe(&k)),
            None => eprintln!("nativ64-title: weather: the game's weather list is not readable"),
        }
        // SAFETY: as above.
        let done = unsafe { weather::apply(base, bindings, weather::Weather::Forced(start)) };
        eprintln!("nativ64-title: weather: start of the world: {done:?}");
        rain.picked(base, weather::Weather::Forced(start), &done);
        None
    }
}

unsafe extern "win64" fn hook(ctx: *mut Context) {
    let forward = || unsafe { std::mem::transmute::<usize, Handler>(ORIGINAL.load(Ordering::Acquire))(ctx) };
    // The mods' script code, on this script thread, with the title's frame count.
    if unsafe { (*ctx).argc } >= 0 && let (Some(observe), Some(b)) = (crate::hooks::mods::observer(), BINDINGS.get()) {
        observe(b.call(Native::Frame, &[])[0] as u32);
    }
    if unsafe { (*ctx).argc } >= 0 && let Ok(mut state) = SCRIPT.try_lock() {
        let outcome = if let (Ok(_dispatch), Some(bindings), Some(h)) = (DISPATCH.try_lock(), BINDINGS.get(), HOOKED.get()) {
            state.get_or_insert_with(Script::default).tick(bindings, h)
        } else { BUSY.fetch_add(1, Ordering::Relaxed); None };
        // Keep the nonblocking reentrancy guard through the original handler.
        forward();
        drop(state);
        if let Some(result) = outcome { result.publish(); }
    } else {
        if unsafe { (*ctx).argc } >= 0 { BUSY.fetch_add(1, Ordering::Relaxed); }
        forward();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn elects_by_distinct_frame_then_smaller_id() {
        let mut e = Election::default();
        for frame in 0..60 {
            for id in [5, 5, 5, 3, 0, -1] { assert!(!e.admits(frame, id)); }
        }
        assert!(!e.admits(60, 5)); assert!(e.admits(60, 3)); assert!(!e.admits(60, 3));
        assert!(e.discontinuity(0)); assert!(e.missing(151));
    }

    #[test]
    fn a_new_vote_keeps_the_thread_of_the_vote_before() {
        let mut e = Election::default();
        assert_eq!(e.again().elected(), None);
        for frame in 0..=60 { e.admits(frame, 3); }
        assert_eq!(e.elected(), Some(3));
        let mut e = e.again().again();
        for frame in 200..260 {
            assert!(!e.admits(frame, 7));
            assert_eq!(e.elected(), Some(3), "the scripts keep their ticks");
        }
        assert!(e.admits(260, 7));
        assert_eq!(e.elected(), Some(7));
    }

    #[test]
    fn a_watch_refreshes_at_once_then_at_its_rate_and_never_while_off() {
        let start = Instant::now();
        let mut last = None;
        assert!(watch_due(Watch::Position, &mut last, start));
        assert!(!watch_due(Watch::Position, &mut last, start + WATCH_EVERY / 2));
        assert!(watch_due(Watch::Position, &mut last, start + WATCH_EVERY));
        for later in 2..5 {
            assert!(!watch_due(Watch::Off, &mut last, start + WATCH_EVERY * later));
        }
        assert_eq!(last, None);
        assert!(watch_due(Watch::Position, &mut last, start + WATCH_EVERY * 5), "a new watch refreshes at once");
    }
}
