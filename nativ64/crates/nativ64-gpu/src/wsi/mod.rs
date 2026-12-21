//! Host window-system integration: Wayland surfaces and input, and opt-in XCB windows.
//!
//! Wayland and X11 hide the desktop cursor over the game even when the pointer is free.
//! Wayland supplies an arrow for clickable title menus; the map draws its own reticle.
//! `NATIV64_CURSOR=show` restores the previous uncaptured cursor and Wayland UI arrow behavior.
//!
//! A host component that watches keys of its own in the title's window (a renderer's overlay
//! keys) can set a key observer ([`set_key_observer`]); the backends tell it every key event of
//! their keyboard, in raw evdev codes, and the keyboard's focus. Without one nothing changes.

use std::sync::OnceLock;

mod input;
mod layout;
mod policy;
#[cfg(test)]
use layout::aspect_fit;
pub mod external;
pub mod wayland;
pub mod x11;

/// Default title for renderer-backed runs. Keep in sync with `nativ64_launcher.WINDOW_TITLE`.
pub const DEFAULT_WINDOW_TITLE: &str = "nativ64 launcher 1.8.6";

/// What a backend's keyboard does, as the key observer is told.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyEvent {
    /// The key with the evdev code `code` went down or up (a held key's repeats are not told).
    Key { code: u32, down: bool },
    /// An already-held key in the focus-entry snapshot, not an input edge.
    Held(u32),
    /// The title's window got (`true`) or lost the keyboard. On a loss every key is up, with no
    /// `Key` event of its own; on a gain the keys already held follow as `Held` events.
    Focus(bool),
}

/// Whether the desktop cursor is hidden over the game's window: nativ64's default, unless
/// `NATIV64_CURSOR=show` (the rule the Wayland and X11 windows follow, for a window nativ64 does
/// not own).
pub fn hide_cursor_over_game() -> bool {
    policy::hide_window_cursor()
}

static KEY_OBSERVER: OnceLock<fn(KeyEvent)> = OnceLock::new();

/// Sets the process's key observer; false (and the first one stays) if one is set already. It
/// is called on the backend's event thread, so it must return quickly.
pub fn set_key_observer(observer: fn(KeyEvent)) -> bool {
    KEY_OBSERVER.set(observer).is_ok()
}

/// The tests that use the process-wide key observer run one at a time.
#[cfg(test)]
pub(crate) static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Tells the key observer, if there is one.
pub(crate) fn key_event(event: KeyEvent) {
    if let Some(f) = KEY_OBSERVER.get() {
        f(event);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn default_window_title_matches_launcher_version() {
        let launcher = include_str!("../../../../launcher/nativ64_launcher/__init__.py");
        let version = launcher
            .lines()
            .find_map(|line| line.strip_prefix("__version__ = \"")?.strip_suffix('"'))
            .expect("launcher __version__ assignment");
        assert_eq!(DEFAULT_WINDOW_TITLE, format!("nativ64 launcher {version}"));
    }

    #[test]
    fn preserves_source_aspect_on_wide_tall_and_matching_outputs() {
        assert_eq!(aspect_fit(3840, 2160, 3440, 1440), (440, 0, 2560, 1440));
        assert_eq!(aspect_fit(3840, 2160, 5120, 1440), (1280, 0, 2560, 1440));
        assert_eq!(aspect_fit(3440, 1440, 1920, 1080), (0, 138, 1920, 803));
        assert_eq!(aspect_fit(5120, 1440, 1920, 1080), (0, 270, 1920, 540));
        assert_eq!(aspect_fit(2560, 1080, 1920, 1080), (0, 135, 1920, 810));
        assert_eq!(aspect_fit(1920, 1080, 1280, 1024), (0, 152, 1280, 720));
        assert_eq!(aspect_fit(3840, 2160, 1920, 1080), (0, 0, 1920, 1080));
    }

    static TOLD: Mutex<Vec<KeyEvent>> = Mutex::new(Vec::new());

    #[test]
    fn the_key_observer_is_told_and_set_once() {
        fn record(e: KeyEvent) {
            TOLD.lock().unwrap_or_else(|e| e.into_inner()).push(e);
        }
        fn other(_: KeyEvent) {}
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert!(set_key_observer(record));
        assert!(!set_key_observer(other), "the first one stays");
        key_event(KeyEvent::Focus(true));
        key_event(KeyEvent::Key { code: 59, down: true });
        key_event(KeyEvent::Focus(false));
        assert_eq!(
            *TOLD.lock().unwrap(),
            [
                KeyEvent::Focus(true),
                KeyEvent::Key { code: 59, down: true },
                KeyEvent::Focus(false)
            ]
        );
    }
}
