//! In-game edits the launcher asks for, applied once per run after a save has loaded. Today
//! only cash: `NATIV64_EDIT_CASH=<dollars>`, the balance the player should have.
//!
//! Nothing here writes a save file. The balance is read on the script tick with the inventory
//! natives the Cheats page's "Display cash" uses (`Bindings::cash`: handlers +0x3e8a2d0,
//! +0x3e8a200, +0x3e8a4b0), raised on the title thread with the money pickup's own
//! transaction (`give_money`, the path of the page's "+$10,000"), then read again. The player
//! saves in game to keep it, and the game writes that save itself.
//!
//! Only raising is supported: no removal native or negative transaction is verified. A target
//! below the balance is refused, and so is one above [`CASH_MAX`]. The transaction counts in
//! f32, exact for whole numbers up to 2^24, so the difference is given in steps of at most
//! [`CHUNK`], and each step is checked by reading the balance again before the next one. A
//! reading that does not match stops the edit. A world change mid-edit stops it too: nothing
//! is ever retried, so no step can be given twice.

use std::sync::{Mutex, Once};

/// The highest balance the launcher can ask for. The wallet's own cap is not known; this
/// stays well inside a signed 32-bit count, which is how the inventory record is read.
pub const CASH_MAX: u32 = 1_000_000_000;
/// The largest single step: a whole number the transaction's f32 count holds exactly.
pub const CHUNK: u32 = 10_000_000;
/// Script ticks of one world, with its player, before the balance is read: the save has
/// loaded and its first scripts have run (twice the start weather's wait).
pub const SETTLE: u32 = 300;
/// Script ticks after a step before the balance is read again.
pub const RECHECK: u32 = 30;
/// Script ticks to wait for the title thread to take a step.
pub const AWARD_WAIT: u32 = 600;

/// `NATIV64_EDIT_CASH`: None when unset or empty, else a whole number of dollars up to
/// [`CASH_MAX`]. Digits only, so a typo never becomes a different amount.
pub fn parse_cash(value: Option<&str>) -> Result<Option<u32>, String> {
    let Some(v) = value.map(str::trim).filter(|v| !v.is_empty()) else { return Ok(None) };
    if !v.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("NATIV64_EDIT_CASH={v:?} is not a whole number of dollars"));
    }
    match v.parse::<u64>() {
        Ok(n) if n <= u64::from(CASH_MAX) => Ok(Some(n as u32)),
        _ => Err(format!("NATIV64_EDIT_CASH={v} is above the editor's limit of {CASH_MAX}")),
    }
}

/// What became of a step the title thread took.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Taken { Given, NoInventory, WorldChanged, Unavailable }

/// A step between the script tick, which asks, and the title thread, which gives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Award { Idle, Asked(u64, u32), InFlight, Done(Taken) }

/// What one script tick asks of the title thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ask { Nothing, Give(u32) }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// Counting ticks of this world before the first reading.
    Settle(u32),
    /// A step of `asked` dollars is with the title thread.
    Giving { asked: u32, waited: u32 },
    /// The step was given; the balance should read `expect` after [`RECHECK`] ticks.
    Recheck { expect: u32, ticks: u32 },
    Done,
}

/// The cash edit's progress in this run.
#[derive(Debug)]
pub struct CashEdit {
    target: u32,
    generation: Option<u64>,
    phase: Phase,
    before: Option<u32>,
    given: u32,
}

impl CashEdit {
    pub fn new(target: u32) -> Self {
        Self { target, generation: None, phase: Phase::Settle(0), before: None, given: 0 }
    }

    pub fn done(&self) -> bool { self.phase == Phase::Done }

    fn finish(&mut self, line: String) -> (Ask, Option<String>) {
        self.phase = Phase::Done;
        (Ask::Nothing, Some(line))
    }

    fn step(&mut self, balance: u32) -> (Ask, Option<String>) {
        let ask = (self.target - balance).min(CHUNK);
        self.phase = Phase::Giving { asked: ask, waited: 0 };
        (Ask::Give(ask), None)
    }

    fn partial(&self) -> String {
        let before = self.before.unwrap_or(0);
        format!("cash raised by {} of {}", self.given, self.target - before)
    }

    /// One script tick of world `generation` with its player. `read` is the balance (None if it
    /// could not be read), called at most once; `award` is the step's state. Returns what to
    /// ask of the title thread and, once, the line for the log.
    pub fn tick(&mut self, generation: u64, money: bool, read: impl FnOnce() -> Option<u32>,
                award: Award) -> (Ask, Option<String>) {
        let same = self.generation == Some(generation);
        self.generation = Some(generation);
        match self.phase {
            Phase::Done => (Ask::Nothing, None),
            Phase::Settle(ticks) => {
                // Nothing is given before the first reading, so a new world only restarts the wait.
                let ticks = if same { ticks + 1 } else { 1 };
                if ticks < SETTLE {
                    self.phase = Phase::Settle(ticks);
                    return (Ask::Nothing, None);
                }
                let Some(balance) = read() else {
                    return self.finish("not applied: the cash balance could not be read".into());
                };
                self.before = Some(balance);
                if balance == self.target {
                    return self.finish(format!("cash already {balance}, nothing to change"));
                }
                if self.target < balance {
                    return self.finish(format!(
                        "not applied: cash {balance} is above {}, and only raising is supported", self.target));
                }
                if !money {
                    return self.finish("not applied: the money path is not the expected code in this build".into());
                }
                self.step(balance)
            }
            _ if !same => {
                let line = format!("stopped: the world changed during the edit, {}; not retried", self.partial());
                self.finish(line)
            }
            Phase::Giving { asked, waited } => match award {
                Award::Done(Taken::Given) => {
                    self.given += asked;
                    let expect = self.before.unwrap_or(0) + self.given;
                    self.phase = Phase::Recheck { expect, ticks: 0 };
                    (Ask::Nothing, None)
                }
                Award::Done(Taken::NoInventory) => {
                    let line = format!("stopped: the player had no inventory, {}", self.partial());
                    self.finish(line)
                }
                Award::Done(Taken::Unavailable) => {
                    let line = format!("stopped: the money path is not available, {}", self.partial());
                    self.finish(line)
                }
                Award::Done(Taken::WorldChanged) => {
                    let line = format!("stopped: the world changed during the edit, {}; not retried", self.partial());
                    self.finish(line)
                }
                _ if waited + 1 >= AWARD_WAIT => {
                    let line = format!("stopped: the game did not take the step in time, {}", self.partial());
                    self.finish(line)
                }
                _ => {
                    self.phase = Phase::Giving { asked, waited: waited + 1 };
                    (Ask::Nothing, None)
                }
            },
            Phase::Recheck { expect, ticks } => {
                if ticks + 1 < RECHECK {
                    self.phase = Phase::Recheck { expect, ticks: ticks + 1 };
                    return (Ask::Nothing, None);
                }
                let before = self.before.unwrap_or(0);
                match read() {
                    None => {
                        let line = format!("stopped: the balance could not be read after a step, {}", self.partial());
                        self.finish(line)
                    }
                    Some(now) if now != expect => self.finish(format!(
                        "stopped: cash {before} -> {now}, expected {expect}; the rest was not given")),
                    Some(now) if now < self.target => self.step(now),
                    Some(now) => self.finish(format!("cash {before} -> {now}")),
                }
            }
        }
    }
}

/// The run's edit (None: none asked for), armed from the environment on first use.
static EDIT: Mutex<Option<Option<CashEdit>>> = Mutex::new(None);
static AWARD: Mutex<Award> = Mutex::new(Award::Idle);

/// The run asks for a valid cash edit. A malformed value is logged once and asks for nothing.
pub fn requested() -> bool {
    match parse_cash(std::env::var("NATIV64_EDIT_CASH").ok().as_deref()) {
        Ok(target) => target.is_some(),
        Err(why) => {
            static SAID: Once = Once::new();
            SAID.call_once(|| eprintln!("nativ64-title: save edit: {why}; nothing is changed"));
            false
        }
    }
}

fn with_edit<T>(f: impl FnOnce(&mut Option<CashEdit>) -> T) -> T {
    let mut slot = EDIT.lock().unwrap_or_else(|e| e.into_inner());
    let edit = slot.get_or_insert_with(|| {
        let target = parse_cash(std::env::var("NATIV64_EDIT_CASH").ok().as_deref()).ok().flatten();
        if let Some(t) = target {
            eprintln!("nativ64-title: save edit: cash target {t}, applied once after a save has loaded");
        }
        target.map(CashEdit::new)
    });
    f(edit)
}

/// Replaces the run's edit (tests: the environment is read once per process).
#[doc(hidden)]
pub fn arm(target: Option<u32>) {
    *EDIT.lock().unwrap_or_else(|e| e.into_inner()) = Some(target.map(CashEdit::new));
    *AWARD.lock().unwrap_or_else(|e| e.into_inner()) = Award::Idle;
}

/// Whether the run's edit has ended (or none was asked for).
#[doc(hidden)]
pub fn finished() -> bool {
    with_edit(|edit| edit.as_ref().is_none_or(CashEdit::done))
}

/// The script tick, inside DISPATCH, with the expected player current.
pub(crate) fn script_tick(generation: u64, money: bool, read: impl FnOnce() -> Option<u32>) {
    with_edit(|edit| {
        let Some(edit) = edit.as_mut().filter(|e| !e.done()) else { return };
        let award = *AWARD.lock().unwrap_or_else(|e| e.into_inner());
        let (ask, line) = edit.tick(generation, money, read, award);
        let mut slot = AWARD.lock().unwrap_or_else(|e| e.into_inner());
        match ask {
            Ask::Give(dollars) => *slot = Award::Asked(generation, dollars),
            // A taken result is consumed; a step still asked is withdrawn once the edit ends.
            Ask::Nothing if matches!(*slot, Award::Done(_)) || edit.done() => *slot = Award::Idle,
            Ask::Nothing => {}
        }
        if let Some(line) = line { eprintln!("nativ64-title: save edit: {line}"); }
    });
}

/// The title thread: the step asked for this world, if any, now in flight.
pub(crate) fn take(generation: u64) -> Option<u32> {
    let mut slot = AWARD.lock().unwrap_or_else(|e| e.into_inner());
    match *slot {
        Award::Asked(g, dollars) if g == generation => { *slot = Award::InFlight; Some(dollars) }
        _ => None,
    }
}

/// The title thread: what became of the step [`take`] returned.
pub(crate) fn taken(result: Taken) {
    let mut slot = AWARD.lock().unwrap_or_else(|e| e.into_inner());
    if *slot == Award::InFlight { *slot = Award::Done(result); }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settle(e: &mut CashEdit, g: u64, balance: Option<u32>) -> (Ask, Option<String>) {
        for _ in 1..SETTLE { assert_eq!(e.tick(g, true, || panic!("read early"), Award::Idle), (Ask::Nothing, None)); }
        e.tick(g, true, || balance, Award::Idle)
    }

    fn recheck(e: &mut CashEdit, g: u64, balance: Option<u32>) -> (Ask, Option<String>) {
        assert_eq!(e.tick(g, true, || panic!("no read while giving"), Award::Done(Taken::Given)), (Ask::Nothing, None));
        for _ in 1..RECHECK { assert_eq!(e.tick(g, true, || panic!("read early"), Award::Idle), (Ask::Nothing, None)); }
        e.tick(g, true, || balance, Award::Idle)
    }

    #[test]
    fn parses_whole_dollars_up_to_the_limit() {
        assert_eq!(parse_cash(None), Ok(None));
        assert_eq!(parse_cash(Some("  ")), Ok(None));
        assert_eq!(parse_cash(Some("0")), Ok(Some(0)));
        assert_eq!(parse_cash(Some(" 250000\n")), Ok(Some(250_000)));
        assert_eq!(parse_cash(Some("1000000000")), Ok(Some(CASH_MAX)));
        for bad in ["-5", "+5", "1e6", "1,000", "12.5", "1000000001", "99999999999999999999999", "abc"] {
            assert!(parse_cash(Some(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn chunk_is_exact_in_f32() {
        assert_eq!(CHUNK as f32 as u32, CHUNK);
        assert!(CHUNK <= 1 << 24);
        for n in [1u32, 7, 9_999_999, CHUNK] { assert_eq!(n as f32 as u32, n); }
    }

    #[test]
    fn raises_in_checked_steps() {
        let mut e = CashEdit::new(25_000_100);
        assert_eq!(settle(&mut e, 1, Some(100)), (Ask::Give(CHUNK), None));
        assert_eq!(recheck(&mut e, 1, Some(10_000_100)), (Ask::Give(CHUNK), None));
        assert_eq!(recheck(&mut e, 1, Some(20_000_100)), (Ask::Give(5_000_000), None));
        let (ask, line) = recheck(&mut e, 1, Some(25_000_100));
        assert_eq!((ask, line.as_deref()), (Ask::Nothing, Some("cash 100 -> 25000100")));
        assert!(e.done());
        assert_eq!(e.tick(1, true, || panic!("read after done"), Award::Idle), (Ask::Nothing, None));
    }

    #[test]
    fn waits_for_a_world_and_restarts_the_wait_on_a_new_one() {
        let mut e = CashEdit::new(500);
        for _ in 0..SETTLE - 1 { assert_eq!(e.tick(1, true, || panic!("read early"), Award::Idle).0, Ask::Nothing); }
        // A load before the first reading: the wait starts again, nothing was given.
        assert_eq!(settle(&mut e, 2, Some(400)), (Ask::Give(100), None));
    }

    #[test]
    fn never_lowers_and_does_nothing_when_equal() {
        let mut e = CashEdit::new(50);
        let (ask, line) = settle(&mut e, 1, Some(80));
        assert_eq!(ask, Ask::Nothing);
        assert!(line.unwrap().contains("only raising"));
        let mut e = CashEdit::new(80);
        assert_eq!(settle(&mut e, 1, Some(80)).1.as_deref(), Some("cash already 80, nothing to change"));
        let mut e = CashEdit::new(80);
        assert!(settle(&mut e, 1, None).1.unwrap().contains("could not be read"));
    }

    #[test]
    fn refuses_without_the_money_path() {
        let mut e = CashEdit::new(80);
        for _ in 1..SETTLE { e.tick(1, false, || None, Award::Idle); }
        let (ask, line) = e.tick(1, false, || Some(10), Award::Idle);
        assert_eq!(ask, Ask::Nothing);
        assert!(line.unwrap().contains("money path"));
    }

    #[test]
    fn a_mismatch_stops_the_rest() {
        let mut e = CashEdit::new(30_000_000);
        assert_eq!(settle(&mut e, 1, Some(0)), (Ask::Give(CHUNK), None));
        // Read in cents, say: the units are not what we think, so stop.
        let (ask, line) = recheck(&mut e, 1, Some(1_000_000_000));
        assert_eq!(ask, Ask::Nothing);
        assert_eq!(line.as_deref(), Some("stopped: cash 0 -> 1000000000, expected 10000000; the rest was not given"));
    }

    #[test]
    fn a_world_change_mid_edit_is_never_retried() {
        let mut e = CashEdit::new(20_000_000);
        assert_eq!(settle(&mut e, 1, Some(0)), (Ask::Give(CHUNK), None));
        assert_eq!(e.tick(1, true, || None, Award::Done(Taken::Given)).0, Ask::Nothing);
        let (ask, line) = e.tick(2, true, || panic!("no read"), Award::Idle);
        assert_eq!(ask, Ask::Nothing);
        assert_eq!(line.as_deref(), Some("stopped: the world changed during the edit, cash raised by 10000000 of 20000000; not retried"));
        assert!(e.done());
    }

    #[test]
    fn failed_or_lost_steps_stop() {
        for (taken, word) in [(Taken::NoInventory, "no inventory"), (Taken::WorldChanged, "world changed"),
                              (Taken::Unavailable, "not available")] {
            let mut e = CashEdit::new(10);
            settle(&mut e, 1, Some(0));
            let line = e.tick(1, true, || None, Award::Done(taken)).1.unwrap();
            assert!(line.contains(word), "{line}");
            assert!(line.contains("raised by 0 of 10"), "{line}");
        }
        let mut e = CashEdit::new(10);
        settle(&mut e, 1, Some(0));
        let mut last = None;
        for _ in 0..AWARD_WAIT { last = e.tick(1, true, || None, Award::InFlight).1.or(last); }
        assert!(last.unwrap().contains("did not take the step"));
    }

    #[test]
    fn unreadable_after_a_step_stops() {
        let mut e = CashEdit::new(10);
        settle(&mut e, 1, Some(0));
        assert!(recheck(&mut e, 1, None).1.unwrap().contains("could not be read after a step"));
    }

    #[test]
    fn the_slot_hands_one_step_to_the_title_thread() {
        *AWARD.lock().unwrap() = Award::Asked(7, 42);
        assert_eq!(take(6), None);
        assert_eq!(take(7), Some(42));
        assert_eq!(take(7), None);
        taken(Taken::Given);
        assert_eq!(*AWARD.lock().unwrap(), Award::Done(Taken::Given));
        taken(Taken::NoInventory); // only an in-flight step takes a result
        assert_eq!(*AWARD.lock().unwrap(), Award::Done(Taken::Given));
        *AWARD.lock().unwrap() = Award::Idle;
    }
}
