//! The Cheats page over the game, as a page of vkx's F10 settings menu: driven by the keyboard's
//! arrows, Enter and Escape (`crate::glue::vkx_menu_key`). While it is open, and until
//! everything is let go after it closes, the title is given no pad or keyboard input. Its lines
//! go to vkx's menu through the function [`cheats_only`] was given.
//! From larp-hle's settings menu (GPL-3.0-or-later).

use std::time::{Duration, Instant};

mod bookmarks;
#[cfg(feature = "scripting")]
mod console;
mod coordinates;
#[cfg(feature = "scripting")]
mod free_camera;
#[cfg(feature = "scripting")]
mod scripts;
use bookmarks::{act_on_bookmarks, bookmarks_panel, load_book};

use crate::hle::cheats;
use crate::tables::cheats::{Action, ClockPick};

use super::{State, state};

/// The menu's actions, as bits of what is held.
pub const UP: u32 = 1;
pub const DOWN: u32 = 2;
pub const LEFT: u32 = 4;
pub const RIGHT: u32 = 8;
pub const CONFIRM: u32 = 0x10;
pub const BACK: u32 = 0x20;
pub const PREV_PAGE: u32 = 0x40;
pub const NEXT_PAGE: u32 = 0x80;
pub const TOGGLE: u32 = 0x100;
/// Deletes the selected entry, after a confirmation (the Camera points page's points).
pub const DELETE: u32 = 0x200;

const DIRECTIONS: u32 = UP | DOWN | LEFT | RIGHT;
/// A direction held repeats after this, then this often.
const REPEAT_AFTER: Duration = Duration::from_millis(350);
const REPEAT_EVERY: Duration = Duration::from_millis(90);

const COLUMNS: u16 = 76;
/// The most bytes of the page's text: vkx's limit (`vkx_set_menu_text`).
const MENU_BYTES: usize = 4096;
/// Rows shown at once; the list scrolls past them.
const VISIBLE: usize = 14;
const LABEL_AT: u16 = 2;
const VALUE_AT: u16 = 34;
const WHEN_AT: u16 = 60;
/// Rows of the selected row's description.
const ABOUT_ROWS: usize = 2;
/// Rows of what Enter does.
const EFFECT_ROWS: usize = 2;

/// A panel of the menu: rows of spans at columns (larp-gpu's overlay types, which drew it there).
pub(super) struct Panel {
    #[allow(dead_code)]
    pub columns: u16,
    pub rows: Vec<Row>,
}

pub(super) struct Row {
    pub band: Band,
    pub spans: Vec<Span>,
}

pub(super) struct Span {
    #[allow(dead_code)]
    pub column: u16,
    pub text: String,
    #[allow(dead_code)]
    pub tone: Tone,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Band { Title, Plain, Selected, Rule }

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Tone { Heading, Text, Value, Dim, Now, Later, Fixed }

struct ClockDraft { generation: u64, phase: ClockPhase }

#[derive(Clone, Copy)]
enum ClockPhase {
    Waiting,
    Editing { minute: u16, sampled: (i32, i32, i32) },
}

#[derive(Default)]
pub(super) struct Menu {
    /// Where the page's lines go when they change; the display thread must never enter the
    /// title or menu locks.
    send: Option<fn(&str)>,
    open: bool,
    /// The row the cursor is on and the first one shown.
    cursor: usize,
    top: usize,
    clock: Option<ClockDraft>,
    bookmark_row: Option<usize>,
    /// The weather row's pick, set with Enter (`cheats::script::weather`).
    weather: Option<cheats::script::weather::Weather>,
    delete_id: Option<u64>,
    /// What was held at the last poll.
    held: u32,
    /// The direction repeating and when it repeats next.
    repeat: Option<(u32, Instant)>,
    /// Closed, and the title gets nothing until all is let go.
    swallow: bool,
    /// A line for the next panel (a refused change).
    note: Option<String>,
    /// The text of the Bookmarks row "Go to coordinates" while the user types it.
    typing: Option<String>,
    /// The position of the player, refreshed while the Bookmarks subpage is open.
    live: Option<cheats::Position>,
    /// The Scripts subpage, while it is open.
    #[cfg(feature = "scripting")]
    scripts: Option<scripts::Page>,
    /// The Camera points subpage, while it is open.
    #[cfg(feature = "scripting")]
    free_camera: Option<free_camera::Page>,
    /// Whether the freeroam camera runs, as the script engine said last.
    camera_running: bool,
    /// The Lua console: its output and history stay while the menu is closed.
    #[cfg(feature = "scripting")]
    console: Option<console::Page>,
    /// The Lua console subpage is open.
    #[cfg(feature = "scripting")]
    console_open: bool,
    /// The window's text input is on, as this page asked last ([`TEXT_INPUT`]).
    text_on: bool,
}

/// Turns the window's text input on or off (vkx 0.53). Without it, the digits come from the key
/// positions ([`text_input`]).
static TEXT_INPUT: std::sync::OnceLock<fn(bool)> = std::sync::OnceLock::new();

/// Sets the switch of the window's text input. False if one is set already.
pub fn set_text_input(switch: fn(bool)) -> bool {
    TEXT_INPUT.set(switch).is_ok()
}

/// Whether a row or a subpage waits for typed text now.
fn wants_text(s: &State) -> bool {
    #[cfg(feature = "scripting")]
    if console::takes_text(s) {
        return s.menu.open;
    }
    s.menu.open && s.menu.typing.is_some()
}

/// Asks the window for text input while a row waits for it, and ends it after.
fn follow_text(s: &mut State) {
    let want = wants_text(s);
    if want != s.menu.text_on {
        s.menu.text_on = want;
        if let Some(switch) = TEXT_INPUT.get() {
            switch(want);
        }
    }
}

/// The line that asks to confirm the deletion of entry `id` (a bookmark or a camera point).
fn delete_prompt(id: u64) -> String {
    format!("Delete #{id}? Enter to delete, Esc to cancel.")
}

/// A key of typed text: a character, or the removal of the last character.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextKey { Char(char), Backspace }

/// A key of typed text for the row that waits for text. True if the page took it. Without a
/// row that waits for text, the page ignores the key.
pub fn text_input(key: TextKey) -> bool {
    let mut guard = state();
    let Some(s) = guard.as_mut().filter(|s| s.menu.open) else { return false };
    let took = take_text(s, key);
    if took {
        show(s);
    }
    took
}

/// Text that the window's text input made (vkx 0.53): each character as a [`TextKey`]. True if
/// the page took it.
pub fn text_typed(text: &str) -> bool {
    let mut guard = state();
    let Some(s) = guard.as_mut().filter(|s| s.menu.open) else { return false };
    let mut took = false;
    for c in text.chars() {
        took |= take_text(s, TextKey::Char(c));
    }
    if took {
        show(s);
    }
    took
}

/// One key of typed text for the row or subpage that waits for it.
fn take_text(s: &mut State, key: TextKey) -> bool {
    #[cfg(feature = "scripting")]
    if console::takes_text(s) {
        console::typed(s, key);
        return true;
    }
    let Some(text) = s.menu.typing.as_mut() else { return false };
    match key {
        TextKey::Char(c) if coordinates::accepts(c) && text.chars().count() < coordinates::INPUT_LIMIT => text.push(c),
        TextKey::Char(_) => return true,
        TextKey::Backspace => { text.pop(); }
    }
    s.menu.note = None;
    true
}

pub(super) fn cheats_only(send: fn(&str)) -> Menu {
    Menu { send: Some(send), ..Menu::default() }
}

/// Whether the menu is shown (mouse and keyboard lets the mouse go while it is).
pub fn is_open() -> bool {
    OPEN.load(std::sync::atomic::Ordering::Acquire)
}

/// A copy of `Menu::open`, so that [`is_open`] takes no lock. The title thread asks it in its
/// script tick (`nativ64::gameinput::grab`).
static OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn set_open(s: &mut State, open: bool) {
    s.menu.open = open;
    OPEN.store(open, std::sync::atomic::Ordering::Release);
}

/// A new page is closed.
pub(super) fn closed_page() {
    OPEN.store(false, std::sync::atomic::Ordering::Release);
}

/// The menu's share of a poll of the input: `held`, the actions held now,
/// and whether anything at all is pressed. True if the title is to get no
/// input from this poll.
pub fn input(held: u32, anything: bool) -> bool {
    let mut guard = state();
    let Some(s) = guard.as_mut() else {
        return false;
    };
    let pressed = held & !s.menu.held;
    s.menu.held = held;
    if pressed & TOGGLE != 0 {
        if s.menu.open {
            close(s);
        } else {
            set_open(s, true);
            s.menu.swallow = false;
            #[cfg(feature = "scripting")]
            free_camera::refresh_running(s);
            show(s);
            drop(guard);
            nativ64::gameinput::host_menu_opened();
        }
        return true;
    }
    if !s.menu.open {
        if s.menu.swallow && anything {
            return true;
        }
        s.menu.swallow = false;
        return false;
    }
    let now = Instant::now();
    let mut act = pressed;
    match s.menu.repeat {
        _ if pressed & DIRECTIONS != 0 => {
            let d = pressed & DIRECTIONS;
            s.menu.repeat = Some((d & d.wrapping_neg(), now + REPEAT_AFTER));
        }
        Some((d, _)) if held & d == 0 => s.menu.repeat = None,
        Some((d, at)) if now >= at => {
            act |= d;
            s.menu.repeat = Some((d, now + REPEAT_EVERY));
        }
        _ => {}
    }
    if act != 0 {
        act_on(s, act);
        if s.menu.open {
            show(s);
        }
    }
    true
}

fn close(s: &mut State) {
    s.menu.bookmark_row = None;
    s.menu.delete_id = None;
    s.menu.typing = None;
    #[cfg(feature = "scripting")]
    {
        s.menu.scripts = None;
        s.menu.free_camera = None;
        s.menu.console_open = false;
    }
    cheats::script::watch(cheats::script::Watch::Off);
    set_open(s, false);
    follow_text(s);
    s.menu.clock = None;
    s.menu.repeat = None;
    s.menu.note = None;
    s.menu.swallow = true;
    if let Some(send) = s.menu.send { send(""); }
}

fn act_on(s: &mut State, act: u32) {
    act_on_cheats(s, act);
}

/// The cursor's row stays in view.
fn keep_cursor_in_view(s: &mut State) {
    let at = s.menu.cursor;
    let top = &mut s.menu.top;
    if at < *top {
        *top = at;
    } else if at >= *top + VISIBLE {
        *top = at + 1 - VISIBLE;
    }
}

/// The Cheats page's weather row: after the catalog's, not one of its IDs.
const WEATHER_ROW: usize = usize::MAX;
/// The god mode rows, after the weather's (`cheats::script::god`).
const GOD_ROW: usize = usize::MAX - 1;
const VEHICLE_GOD_ROW: usize = usize::MAX - 2;
/// The row that opens the Scripts subpage, after the god mode rows in the ID range. Only a
/// build with the cargo feature `scripting` shows it.
const SCRIPTS_ROW: usize = usize::MAX - 3;
/// The row that starts or ends the freeroam camera, beside the Scripts row.
const SPAWN_ROW: usize = usize::MAX - 4;
const SPAWN_ABOUT: &str = "Fly the freeroam camera with the keyboard and mouse or a pad and save camera points. \
                           The controls show for a few seconds at the start.";
/// The row that opens the Camera points subpage, below the Spawn row.
const POINTS_ROW: usize = usize::MAX - 5;
/// The row that opens the Lua console, the first row of the page.
const CONSOLE_ROW: usize = usize::MAX - 6;
const CONSOLE_ABOUT: &str = "Type a line of Lua and run it, as the launcher's --lua does. The line runs in the \
                             script that started last; its changes end with that script.";
const POINTS_ABOUT: &str = "The saved camera points: start the freeroam camera at a point, delete a point, or play \
                            the points as one path.";
const SCRIPTS_ABOUT: &str = "Starts a Lua script file from the folder scripts beside the bookmark file, \
                             or a shipped example. The engine undoes the changes of a script when it ends.";

const GOD_ABOUT: &str = "Keeps you from taking damage, again after a death or a character switch.";
const VEHICLE_GOD_ABOUT: &str = "Keeps the vehicle you are using from taking damage. A vehicle you leave for another gets its damage back.";

/// A god mode row: its label, its switch and its description.
fn god_switch(id: usize) -> Option<(&'static str, &'static std::sync::atomic::AtomicBool, &'static str)> {
    match id {
        GOD_ROW => Some(("God mode", &cheats::script::god::GOD, GOD_ABOUT)),
        VEHICLE_GOD_ROW => Some(("Vehicle god mode", &cheats::script::god::VEHICLE_GOD, VEHICLE_GOD_ABOUT)),
        _ => None,
    }
}

fn on_off(switch: &std::sync::atomic::AtomicBool) -> &'static str {
    if switch.load(std::sync::atomic::Ordering::Acquire) { "on" } else { "off" }
}

/// Cursor positions are rows, never catalog IDs.
fn visible_cheats() -> Vec<usize> {
    let mut rows: Vec<usize> = crate::tables::cheats::ITEMS.iter().enumerate()
        .filter_map(|(id, item)| (item.action != Action::SavePosition || cheats::available(id).is_ok()).then_some(id)).collect();
    #[cfg(feature = "scripting")]
    let catalog = rows.len();
    if cheats::script::weather_available() { rows.push(WEATHER_ROW); }
    let (god, vehicle_god) = cheats::script::god_available();
    if god { rows.push(GOD_ROW); }
    if vehicle_god { rows.push(VEHICLE_GOD_ROW); }
    // The Scripts row comes just before the other subpage, the Bookmarks row, or else after
    // the catalog's rows.
    #[cfg(feature = "scripting")]
    {
        let items = crate::tables::cheats::ITEMS;
        let at = rows.iter().position(|&id| items.get(id).is_some_and(|i| i.action == Action::SavePosition));
        let at = at.unwrap_or(catalog);
        rows.insert(at, POINTS_ROW);
        rows.insert(at, SPAWN_ROW);
        rows.insert(at, SCRIPTS_ROW);
        // The Lua console is the first row.
        rows.insert(0, CONSOLE_ROW);
    }
    rows
}

/// The weather row's pick shown: the last one chosen, Live until then.
fn weather_draft(s: &State) -> cheats::script::weather::Weather {
    s.menu.weather.unwrap_or(cheats::script::weather::Weather::Live)
}

/// Left/Right choose the weather, Enter sets it at the title's next script tick.
fn act_on_weather(s: &mut State, act: u32) -> bool {
    let draft = weather_draft(s);
    if act & (LEFT | RIGHT) != 0 {
        s.menu.weather = Some(draft.step(if act & LEFT != 0 { -1 } else { 1 }));
    } else if act & CONFIRM != 0 {
        s.menu.note = Some(match cheats::script::request_weather(draft) {
            Ok(()) => {
                println!("settings       menu: weather {} picked", draft.label());
                format!("Weather {}: set at the game's next update.", draft.label())
            }
            Err(why) => why.text().to_owned(),
        });
    } else {
        return false;
    }
    true
}

fn act_on_cheats(s: &mut State, act: u32) {
    if let Some(row) = s.menu.bookmark_row { return act_on_bookmarks(s, row, act); }
    #[cfg(feature = "scripting")]
    if s.menu.console_open { return console::act(s, act); }
    #[cfg(feature = "scripting")]
    if s.menu.scripts.is_some() { return scripts::act(s, act); }
    #[cfg(feature = "scripting")]
    if s.menu.free_camera.is_some() { return free_camera::act(s, act); }
    let list = visible_cheats();
    let n = list.len();
    let at = s.menu.cursor.min(n - 1);
    let id = list[at];
    s.menu.note = None;
    if let Some(draft) = &mut s.menu.clock {
        if act & BACK != 0 {
            s.menu.clock = None;
        } else if let ClockPhase::Editing { minute, sampled } = draft.phase {
            let step = if act & LEFT != 0 { -60 } else if act & RIGHT != 0 { 60 }
                else if act & UP != 0 { 1 } else if act & DOWN != 0 { -1 } else { 0 };
            if step != 0 {
                draft.phase = ClockPhase::Editing {
                    minute: (i32::from(minute) + step).rem_euclid(1440) as u16, sampled,
                };
            } else if act & CONFIRM != 0 {
                let pick = ClockPick::preview(minute, sampled).expect("validated clock draft");
                match cheats::request_time(id, draft.generation, pick) {
                    Ok(()) => {
                        s.menu.clock = None;
                        s.menu.note = Some(format!("Queued {:02}:{:02}.", minute / 60, minute % 60));
                    }
                    Err(why) => s.menu.note = Some(why.text().into()),
                }
            }
        }
        return; // Left/Right browse tabs only outside the editor.
    }
    if id == WEATHER_ROW && act_on_weather(s, act) {
        return; // Left/Right choose the weather on its row; Up/Down still move.
    }
    if let Some((label, switch, _)) = god_switch(id) && act & CONFIRM != 0 {
        cheats::script::god::toggle(switch);
        println!("settings       menu: {label} {}", on_off(switch));
        s.menu.note = Some(format!("{label} {}.", on_off(switch)));
        return;
    }
    if act & (LEFT | RIGHT | PREV_PAGE | NEXT_PAGE) != 0 {
        return; // One page: vkx's menu owns the tabs. The clock editor above still uses the arrows.
    }
    if act & UP != 0 {
        s.menu.cursor = (at + n - 1) % n;
    } else if act & DOWN != 0 {
        s.menu.cursor = (at + 1) % n;
    } else if act & CONFIRM != 0 {
        #[cfg(feature = "scripting")]
        if id == SCRIPTS_ROW {
            return scripts::open(s);
        }
        #[cfg(feature = "scripting")]
        if id == CONSOLE_ROW {
            return console::open(s);
        }
        #[cfg(feature = "scripting")]
        if id == SPAWN_ROW {
            return free_camera::spawn_or_end(s);
        }
        #[cfg(feature = "scripting")]
        if id == POINTS_ROW {
            return free_camera::open(s);
        }
        if crate::tables::cheats::ITEMS[id].action == Action::SavePosition {
            load_book(s);
            s.menu.bookmark_row = Some(0);
            s.menu.live = None;
            cheats::script::watch(cheats::script::Watch::Position);
        } else if crate::tables::cheats::ITEMS[id].action == Action::ClockPicker && cheats::available(id).is_ok() {
            match cheats::sample_clock() {
                Ok(generation) => s.menu.clock = Some(ClockDraft { generation, phase: ClockPhase::Waiting }),
                Err(why) => s.menu.note = Some(why.text().into()),
            }
        } else {
            s.menu.note = Some(cheat_picked(id));
        }
    } else if act & BACK != 0 {
        close(s);
        return;
    }
    keep_cursor_in_view(s);
}

/// Item `at` of the Cheats page picked: queued for the title thread. The
/// line the menu shows for it.
fn cheat_picked(at: usize) -> String {
    let item = &crate::tables::cheats::ITEMS[at];
    match crate::hle::cheats::request(at) {
        Ok(()) => {
            println!("settings       menu: cheat {} picked", item.key);
            format!("{}: runs at the title's next update.", item.label)
        }
        Err(why) => why.text().to_owned(),
    }
}

/// The value column of a Cheats row: what Enter does, or why it cannot.
fn cheat_state(at: usize) -> (&'static str, Tone) {
    if crate::tables::cheats::ITEMS[at].action == Action::SavePosition { return ("open", Tone::Now); }
    match crate::hle::cheats::available(at) {
        Ok(()) if matches!(crate::tables::cheats::ITEMS[at].action, Action::ReadCash) => ("read once", Tone::Now),
        Ok(()) if crate::tables::cheats::ITEMS[at].action == Action::ClockPicker => ("choose time", Tone::Now),
        Ok(()) => ("run once", Tone::Now),
        Err(_) => ("not available", Tone::Fixed),
    }
}

/// The menu's title row.
fn title_row() -> Row {
    row(Band::Title, vec![span(1, "Cheats", Tone::Heading)])
}

/// The Cheats page's panel.
fn cheats_panel(s: &State) -> Panel {
    if let Some(at) = s.menu.bookmark_row { return bookmarks_panel(s, at); }
    #[cfg(feature = "scripting")]
    if let Some(page) = s.menu.console.as_ref().filter(|_| s.menu.console_open) { return console::panel(page, s.menu.note.as_deref()); }
    #[cfg(feature = "scripting")]
    if let Some(page) = &s.menu.scripts { return scripts::panel(page, s.menu.note.as_deref()); }
    #[cfg(feature = "scripting")]
    if let Some(page) = &s.menu.free_camera { return free_camera::panel(page, s.menu.note.as_deref(), s.menu.delete_id); }
    let items = crate::tables::cheats::ITEMS;
    let list = visible_cheats();
    let at = s.menu.cursor.min(list.len() - 1);
    let id = list[at];
    let top = s.menu.top;
    let mut rows = vec![
        title_row(),
        row(
            Band::Plain,
            vec![
                span(1, "Select a row with Enter.", Tone::Dim),
                span(WHEN_AT + 6, format!("{}/{}", at + 1, list.len()), Tone::Dim),
            ],
        ),
        rule(),
    ];
    for slot in 0..VISIBLE {
        let Some(&row_id) = list.get(top + slot) else {
            rows.push(row(Band::Plain, Vec::new()));
            continue;
        };
        let selected = top + slot == at;
        let (label, value, tone) = if [SCRIPTS_ROW, CONSOLE_ROW, SPAWN_ROW, POINTS_ROW].contains(&row_id) {
            let (label, open) = match row_id {
                SCRIPTS_ROW => ("Scripts", "open"),
                CONSOLE_ROW => ("Lua console", "open"),
                POINTS_ROW => ("Camera points", "open"),
                _ if s.menu.camera_running => ("Freeroam camera", "running"),
                _ => ("Freeroam camera", "start"),
            };
            if cheats::script::lua_available() {
                (label, open.to_owned(), Tone::Now)
            } else {
                (label, "not available".to_owned(), Tone::Fixed)
            }
        } else if row_id == WEATHER_ROW {
            ("Weather", format!("< {} >", weather_draft(s).label()), Tone::Value)
        } else if let Some((label, switch, _)) = god_switch(row_id) {
            (label, on_off(switch).to_owned(), Tone::Value)
        } else {
            let (value, tone) = cheat_state(row_id);
            (items[row_id].label, value.to_owned(), tone)
        };
        rows.push(row(
            if selected { Band::Selected } else { Band::Plain },
            vec![
                span(LABEL_AT, label, if selected { Tone::Heading } else { Tone::Text }),
                span(VALUE_AT, value, tone),
            ],
        ));
    }
    rows.push(rule());
    const WEATHER_ABOUT: &str = "Holds the chosen weather until you pick Live, which hands it back to the game's own forecast.";
    let about = if id == SCRIPTS_ROW { SCRIPTS_ABOUT }
        else if id == CONSOLE_ROW { CONSOLE_ABOUT }
        else if id == SPAWN_ROW { SPAWN_ABOUT }
        else if id == POINTS_ROW { POINTS_ABOUT }
        else if id == WEATHER_ROW { WEATHER_ABOUT }
        else if let Some((_, _, about)) = god_switch(id) { about }
        else { items[id].about };
    let mut about = wrap(about, (COLUMNS - 2) as usize);
    about.resize(ABOUT_ROWS, String::new());
    for line in about.into_iter().take(ABOUT_ROWS) {
        rows.push(row(Band::Plain, vec![span(1, line, Tone::Text)]));
    }
    let detail = if id == SCRIPTS_ROW {
        "Enter opens the list of script files.".to_owned()
    } else if id == CONSOLE_ROW {
        "Enter opens the console. Type with the keyboard; Esc comes back here.".to_owned()
    } else if id == SPAWN_ROW {
        "Enter starts the freeroam camera and closes the menu; while it runs, Enter ends it.".to_owned()
    } else if id == POINTS_ROW {
        "Enter opens the list of saved camera points.".to_owned()
    } else if id == WEATHER_ROW {
        "Left/Right choose, Enter sets it at the game's next update. Missions can still change it.".to_owned()
    } else if god_switch(id).is_some() {
        "Enter switches it on or off. It stays as set until the game closes. Single player only.".to_owned()
    } else { match (cheats::available(id), s.menu.clock.as_ref().map(|d| d.phase), items[id].action) {
        (Err(why), _, _) => why.text().to_owned(),
        (_, Some(ClockPhase::Waiting), _) => "Waiting for the title clock...".into(),
        (_, Some(ClockPhase::Editing { minute, sampled: (h, m, s), .. }), _) => {
            let pick = ClockPick::preview(minute, (h, m, s)).expect("validated clock draft");
            let day = if pick.next_day { "next day" } else { "same day" };
            format!("Draft {:02}:{:02} ({day}), from {h:02}:{m:02}:{s:02}.", minute / 60, minute % 60)
        }
        (_, None, Action::ClockPicker) => "Enter to choose a time. Earlier times advance the date.".into(),
        _ => "Runs once per press, at the title's next update. Single player only.".into(),
    } };
    let mut effect = wrap(&detail, (COLUMNS - 2) as usize);
    effect.resize(EFFECT_ROWS, String::new());
    for line in effect.into_iter().take(EFFECT_ROWS) {
        rows.push(row(Band::Plain, vec![span(1, line, Tone::Now)]));
    }
    rows.push(row(Band::Plain, vec![span(1, s.menu.note.clone().unwrap_or_default(), Tone::Later)]));
    rows.push(rule());
    let hints = if s.menu.clock.is_some() {
        "Left/Right hour  Up/Down minute  Enter set  Esc cancel"
    } else {
        "Up/Down move  Enter select  Esc close"
    };
    rows.push(row(Band::Plain, vec![span(1, hints, Tone::Dim)]));
    Panel { columns: COLUMNS, rows }
}

/// Words of `text` in lines of at most `width` characters (the page's texts are English).
fn wrap(text: &str, width: usize) -> Vec<String> {
    let mut lines = vec![String::new()];
    let mut col = 0usize;
    for word in text.split_whitespace() {
        let word_w = word.chars().count();
        if col > 0 && col + 1 + word_w <= width {
            let line = lines.last_mut().expect("one line at least");
            line.push(' ');
            line.push_str(word);
            col += 1 + word_w;
        } else if word_w <= width {
            if col > 0 {
                lines.push(String::new());
            }
            lines.last_mut().expect("one line at least").push_str(word);
            col = word_w;
        } else {
            for ch in word.chars() {
                if col > 0 && col + 1 > width {
                    lines.push(String::new());
                    col = 0;
                }
                lines.last_mut().expect("one line at least").push(ch);
                col += 1;
            }
        }
    }
    lines
}

fn span(column: u16, text: impl Into<String>, tone: Tone) -> Span {
    Span {
        column,
        text: text.into(),
        tone,
    }
}

fn row(band: Band, spans: Vec<Span>) -> Row {
    Row { band, spans }
}

fn rule() -> Row {
    row(Band::Rule, Vec::new())
}

/// The menu's panel as lines of text (its spans in order, joined by two spaces), if it is open:
/// what it shows, for the log and the tests.
pub fn menu_text() -> Option<Vec<String>> {
    let guard = state();
    let s = guard.as_ref().filter(|s| s.menu.open)?;
    Some(
        panel(s)
            .rows
            .iter()
            .map(|r| r.spans.iter().map(|sp| sp.text.as_str()).collect::<Vec<_>>().join("  "))
            .collect(),
    )
}

/// The reader supplied the one sample requested when the editor opened.
pub(crate) fn clock_sampled(generation: u64, now: (i32, i32, i32)) {
    let mut guard = state();
    let Some(s) = guard.as_mut() else { return };
    let Some(draft) = s.menu.clock.as_mut().filter(|d| d.generation == generation && matches!(d.phase, ClockPhase::Waiting)) else { return };
    if ClockPick::preview(0, now).is_some() {
        draft.phase = ClockPhase::Editing { minute: (now.0 * 60 + now.1) as u16, sampled: now };
    } else {
        s.menu.clock = None;
        s.menu.note = Some("The title clock isn't ready.".into());
    }
    show(s);
}

pub(crate) fn world_invalidated(old: u64, dropped: bool) {
    let mut guard = state();
    let Some(s) = guard.as_mut() else { return };
    if s.menu.clock.as_ref().is_some_and(|d| d.generation == old) {
        s.menu.clock = None;
    } else if !dropped || s.menu.clock.is_some() || !s.menu.open {
        return;
    }
    s.menu.note = Some("Previous pick discarded: the player or session may have changed.".into());
    show(s);
}

pub(crate) fn script_done(generation: u64, result: cheats::script::Outcome) {
    let mut guard = state();
    let Some(s) = guard.as_mut() else { return };
    if !cheats::generation_current(generation) { return; }
    match result {
        cheats::script::Outcome::Position(p) => bookmarks::position_sampled(s, p),
        cheats::script::Outcome::Note(note) if s.menu.open => {
            #[cfg(feature = "scripting")]
            {
                scripts::refresh(s);
                free_camera::refresh(s);
            }
            s.menu.note = Some(note); show(s);
        }
        cheats::script::Outcome::Live(p) if s.menu.open && s.menu.bookmark_row.is_some() => {
            s.menu.live = p; show(s);
        }
        #[cfg(feature = "scripting")]
        cheats::script::Outcome::Console(answer) => {
            console::answered(s, answer);
            if s.menu.open { show(s); }
        }
        #[cfg(feature = "scripting")]
        cheats::script::Outcome::Refresh if s.menu.open && (s.menu.scripts.is_some() || s.menu.free_camera.is_some()) => {
            scripts::refresh(s);
            free_camera::refresh(s);
            show(s);
        }
        _ => {}
    }
}

pub(crate) fn clock_moved() {
    let mut guard = state();
    if let Some(s) = guard.as_mut().filter(|s| s.menu.open) {
        s.menu.note = Some("Clock not set: the day would differ from the preview.".into());
        show(s);
    }
}

/// The page's lines, sent to vkx's menu from the next present.
fn show(s: &mut State) {
    follow_text(s);
    let output = panel(s);
    let Some(send) = s.menu.send else { return };
    let mut lines = String::from("Single-player cheats");
    for row in output.rows.iter().skip(1) {
        lines.push('\n');
        if row.band == Band::Selected { lines.push('>'); }
        for (i, span) in row.spans.iter().enumerate() {
            if i != 0 { lines.push_str("     "); }
            lines.extend(span.text.chars().take(100).map(|c| if c.is_control() { ' ' } else { c }));
        }
    }
    // vkx shows no page for a text above 4096 bytes.
    lines.truncate(lines.floor_char_boundary(MENU_BYTES));
    send(&lines);
}

/// The panel for the menu as it stands.
fn panel(s: &State) -> Panel {
    cheats_panel(s)
}
