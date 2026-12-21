use super::*;
use crate::hle::natives::pack_vector as pack;
use std::time::{Duration, Instant};

pub(super) const SAVED: &[Native] = &[Native::Vehicle, Native::Exists, Native::Coords, Native::Heading,
    Native::Collision, Native::SetCoords, Native::SetHeading];

pub(super) const WAYPOINT: &[Native] = &[Native::WaypointActive, Native::WaypointCoords, Native::Ground];

/// The largest coordinate taken, in metres from the map's origin. Below 2^17 m an f32 (the
/// title's coordinate type) keeps steps under 1 cm. A larger value is a typing error.
pub(crate) const COORDINATE_LIMIT: f64 = 100_000.0;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Entity(pub(super) [u64; 2]);
impl Entity {
    fn from(ret: [u64; RET_CELLS]) -> Option<Self> {
        (ret[0] != 0 || ret[1] != 0).then_some(Self([ret[0], ret[1]]))
    }
}

fn unpack([xy,z,..]: [u64; RET_CELLS]) -> Option<[f32; 3]> {
    let xyz = [xy as u32, (xy >> 32) as u32, z as u32].map(f32::from_bits);
    xyz.iter().all(|v| v.is_finite()).then_some(xyz)
}

impl Bindings {
    pub(super) fn ped(&self) -> Option<Entity> { Entity::from(self.call(Native::Ped, &[])) }
    pub(super) fn vehicle(&self, Entity([a,b]): Entity) -> Option<Entity> {
        Entity::from(self.call(Native::Vehicle, &[a,b,0]))
    }
    pub(super) fn mover(&self) -> Option<Entity> {
        let me = self.ped()?;
        Some(self.vehicle(me).unwrap_or(me))
    }
    pub(super) fn position(&self, mover: Entity) -> Option<Position> {
        let [a,b] = mover.0;
        if self.call(Native::Exists, &[a,b])[0] == 0 { return None; }
        let xyz = unpack(self.call(Native::Coords, &[a,b,0]))?.map(f64::from);
        let h = f32::from_bits(self.call(Native::Heading, &[a,b])[0] as u32);
        Some(Position { xyz, heading: h.is_finite().then(|| h.rem_euclid(std::f32::consts::TAU)) })
    }
    /// The height of the first ground below the point.
    pub(super) fn ground(&self, point: [f32; 3]) -> Option<f32> {
        #[repr(align(16))]
        struct Output([f32; 4]);
        let mut found = Output([0.; 4]);
        let mut normal = Output([0.; 4]);
        let [xy,z] = pack(point);
        let ok = self.call(Native::Ground, &[xy,z,found.0.as_mut_ptr() as u64,normal.0.as_mut_ptr() as u64])[0];
        (ok != 0 && found.0[0].is_finite()).then_some(found.0[0])
    }
    /// The map's waypoint: `None` when no waypoint is set. Its z is the marker's, not a
    /// ground height.
    pub(super) fn waypoint(&self) -> Result<Option<[f32; 3]>, &'static str> {
        if self.call(Native::WaypointActive, &[])[0] == 0 { return Ok(None); }
        unpack(self.call(Native::WaypointCoords, &[])).map(Some).ok_or("Invalid waypoint.")
    }
}

impl Turn<'_> {
    fn set_coords(&self, mover: Entity, xyz: [f32; 3]) -> Result<(), &'static str> {
        let [a,b] = mover.0;
        let [xy,z] = pack(xyz);
        self.mutate(mover, Native::SetCoords, &[a,b,xy,z,0,0,0,0,u64::from((-1f32).to_bits())])
    }
    fn set_heading(&self, mover: Entity, heading: Option<f32>) -> Result<(), &'static str> {
        let [a,b] = mover.0;
        if let Some(h) = heading { self.mutate(mover, Native::SetHeading, &[a,b,u64::from(h.to_bits())])?; }
        Ok(())
    }
}

/// Moves `mover` to `dest`: the collision at the target, the coordinates, then the heading.
/// `remember` gets the origin after the coordinates and before the heading, so that a move
/// whose heading is cancelled is still in the history. The one code of the bookmark pick and the
/// Lua functions `player_place` and `player_return`.
pub(super) fn place_mover(turn: &Turn<'_>, mover: Entity, dest: Position, remember: impl FnOnce(Position)) -> Result<(), &'static str> {
    let xyz = dest.xyz.map(|v| v as f32);
    if !xyz.iter().all(|v| v.is_finite()) || dest.heading.is_some_and(|h| !h.is_finite()) {
        return Err("Invalid bookmark coordinates.");
    }
    let Some(origin) = turn.bindings.position(mover) else { return Err("Origin not available.") };
    turn.mutate(mover, Native::Collision, &pack(xyz))?;
    turn.set_coords(mover, xyz)?;
    remember(origin);
    turn.set_heading(mover, dest.heading)
}

/// A probe places the mover on the ground at the waypoint or at typed coordinates. `Undo` shows
/// `done` when the mover is back.
enum Kind { Undo { done: &'static str }, Probe { origin: Option<Position>, waypoint: bool } }

struct Job {
    kind: Kind,
    mover: Entity, dest: Position, start: Instant, due: Instant, attempts: u8,
}
#[derive(Default)]
pub(super) struct Moves { undo: VecDeque<Position>, job: Option<Job> }

const INTERVAL: Duration = Duration::from_millis(50);
impl Moves {
    pub(super) fn active(&self) -> bool { self.job.is_some() }
    pub(super) fn cancel(&mut self) -> bool { self.job.take().is_some() }
    fn remember(&mut self, origin: Position) {
        if self.undo.len() == 10 { self.undo.pop_front(); }
        self.undo.push_back(origin);
    }
    pub(super) fn start(&mut self, pick: Move, turn: &Turn<'_>, now: Instant) -> Result<Option<Outcome>, &'static str> {
        let b = turn.bindings;
        let Some(mover) = b.mover() else { return Err("Player not available.") };
        match pick {
            Move::Save => Ok(Some(Outcome::Position(b.position(mover)))),
            Move::Saved(dest) => {
                place_mover(turn, mover, dest, |origin| self.remember(origin))?;
                Ok(Some(note("Moved to bookmark.")))
            }
            Move::Typed(dest) => {
                place_mover(turn, mover, dest, |origin| self.remember(origin))?;
                Ok(Some(note("Moved to the coordinates.")))
            }
            Move::Ground([x, y]) => {
                let Some(origin) = b.position(mover) else { return Err("Origin not available.") };
                // No height: the probe places the mover. After a failed probe the mover goes back.
                let dest = Position { xyz: [x, y, 0.0], heading: None };
                self.advance(Job { kind: Kind::Probe { origin: Some(origin), waypoint: false }, mover, dest, start: now, due: now, attempts: 0 }, turn, now)
            }
            Move::Undo => {
                let Some(&dest) = self.undo.back() else { return Err("No teleport to undo.") };
                self.advance(Job { kind: Kind::Undo { done: "Teleport undone." }, mover, dest, start: now, due: now, attempts: 0 }, turn, now)
            }
            Move::Waypoint => {
                let Some(xyz) = b.waypoint()? else { return Err("No active waypoint.") };
                let Some(origin) = b.position(mover) else { return Err("Origin not available.") };
                let dest = Position { xyz: xyz.map(f64::from), heading: None };
                self.advance(Job { kind: Kind::Probe { origin: Some(origin), waypoint: true }, mover, dest, start: now, due: now, attempts: 0 }, turn, now)
            }
        }
    }
    pub(super) fn step(&mut self, turn: &Turn<'_>, now: Instant) -> Result<Option<Outcome>, &'static str> {
        let Some(job) = self.job.take() else { return Ok(None) };
        turn.check(job.mover)?;
        self.advance(job, turn, now)
    }
    fn advance(&mut self, mut job: Job, turn: &Turn<'_>, now: Instant) -> Result<Option<Outcome>, &'static str> {
        let b = turn.bindings;
        let elapsed = now.duration_since(job.start);
        let [x,y,z] = job.dest.xyz.map(|v| v as f32);
        match &mut job.kind {
            Kind::Undo { done } => {
                if elapsed >= Duration::from_secs(3) { return Err("Undo timed out."); }
                if now >= job.due {
                    turn.mutate(job.mover, Native::Collision, &pack([x,y,z]))?;
                    turn.set_coords(job.mover, [x,y,z])?;
                    // While a job is active, no new pick can change the stack.
                    if job.attempts == 0 { self.undo.pop_back(); }
                    turn.set_heading(job.mover, job.dest.heading)?;
                    if elapsed >= Duration::from_millis(200) && b.call(Native::Loaded, &job.mover.0)[0] != 0 {
                        return Ok(Some(note(done)));
                    }
                    job.attempts += 1;
                    if job.attempts == 60 { return Err("Undo timed out."); }
                    job.due = now + INTERVAL;
                }
            }
            Kind::Probe { origin, waypoint } => {
                let expired = elapsed >= Duration::from_secs(4) || job.attempts == 80;
                if expired {
                    if *waypoint && z > 1.0 {
                        turn.set_coords(job.mover, [x,y,z+1.])?;
                        return Ok(Some(note("Ground not found; used waypoint height.")));
                    }
                    // Typed coordinates give no height to use: the mover goes back to its origin.
                    if !*waypoint && origin.is_none() && let Some(&dest) = self.undo.back() {
                        let done = "Ground not found; moved back. Type a z.";
                        return self.advance(Job { kind: Kind::Undo { done }, dest, start: now, due: now, attempts: 0, ..job }, turn, now);
                    }
                    return Err("Ground not found; no final placement.");
                }
                if now >= job.due {
                    turn.mutate(job.mover, Native::Collision, &pack([x,y,800.]))?;
                    let ground = b.ground([x,y,1000.]);
                    turn.set_coords(job.mover, [x,y,ground.map_or(800., |h| h+1.)])?;
                    if let Some(p) = origin.take() { self.remember(p); }
                    if ground.is_some() {
                        return Ok(Some(note(if *waypoint { "Moved to waypoint ground." } else { "Moved to the ground at the coordinates." })));
                    }
                    job.attempts += 1;
                    job.due = now + INTERVAL;
                }
            }
        }
        self.job = Some(job);
        Ok(None)
    }
}
