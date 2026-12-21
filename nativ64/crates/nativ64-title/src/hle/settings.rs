//! The single-player Cheats page, shown as a page of vkx's F10 settings menu ([`init_vkx_menu`],
//! [`input`]). From larp-hle's settings menu (GPL-3.0-or-later), larp's settings pages and
//! settings file left out: under vkx the launcher and vkx's own menu own the settings.

mod bookmarks;
#[cfg_attr(not(feature = "scripting"), allow(dead_code))]
pub(crate) mod camera_points;
mod menu;

use std::path::PathBuf;
use std::sync::Mutex;

pub(crate) use menu::{clock_moved, clock_sampled, script_done, world_invalidated};
pub use menu::{BACK, CONFIRM, DELETE, DOWN, LEFT, NEXT_PAGE, PREV_PAGE, RIGHT, TOGGLE, UP, TextKey, input, is_open, menu_text, set_text_input, text_input, text_typed};

/// The bookmark file of the Cheats page, in the folder of the settings file.
const BOOKMARK_FILE: &str = "cheats-bookmarks.ini";
/// The path of the bookmark file, for the Lua function `player.places` on the title thread. A
/// lock of its own: the title thread never takes [`STATE`].
static BOOK_PATH: Mutex<Option<PathBuf>> = Mutex::new(None);

struct State {
    /// Beside the bookmarks file (`cheats-bookmarks.ini` in the same folder).
    path: PathBuf,
    book: Option<Result<bookmarks::Book, String>>,
    menu: menu::Menu,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The Cheats page, its lines published through `send` (vkx's menu text). The bookmarks file
/// is read only when its row is opened.
pub(crate) fn init_vkx_menu(send: fn(&str)) {
    init_vkx_menu_at(crate::state_dir().join("settings.ini"), send);
}

/// [`init_vkx_menu`] with the bookmarks file (`cheats-bookmarks.ini`) beside `path`: a fresh,
/// closed page (the tests' way to start over in a folder of their own).
pub fn init_vkx_menu_at(path: PathBuf, send: fn(&str)) {
    *BOOK_PATH.lock().unwrap_or_else(|e| e.into_inner()) = Some(path.with_file_name(BOOKMARK_FILE));
    super::cheats::script::watch(super::cheats::script::Watch::Off);
    *state() = Some(State { path, book: None, menu: menu::cheats_only(send) });
    menu::closed_page();
}

/// The bookmarks in the file, read now: the number and the position of each.
#[cfg_attr(not(feature = "scripting"), allow(dead_code))]
pub(crate) fn saved_places() -> Result<Vec<(u64, super::cheats::Position)>, String> {
    bookmarks::Book::load(&book_file()).map(|book| book.entries).map_err(|e| format!("bookmark file not read: {e}"))
}

/// The path of the bookmark file: the one of the Cheats page, or else the default one.
fn book_file() -> PathBuf {
    BOOK_PATH.lock().unwrap_or_else(|e| e.into_inner()).clone()
        .unwrap_or_else(|| crate::state_dir().join(BOOKMARK_FILE))
}
