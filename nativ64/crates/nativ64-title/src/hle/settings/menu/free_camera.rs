//! The freeroam camera on the Cheats page (cargo feature `scripting`): the row "Freeroam camera"
//! starts and ends it, and the Camera points subpage starts it at a saved point, deletes a point
//! and plays the points as one path.
//!
//! The page starts the shipped scripts `free_camera.lua` and `play_points.lua` through the
//! script queue of the Scripts page ([`super::scripts::request`]), with the point or the duration
//! as start values (the script's table `args`). The build holds both scripts, so the page needs
//! no script folder. A start closes the menu, so that the user can fly at once.

use super::*;
use crate::hle::cheats::remote::{Others, ScriptCommand};
use crate::hle::cheats::script::{Watch, lua, watch};
use crate::hle::settings::camera_points::{self, CameraPoint};

/// A shipped script: its file name and its text.
pub(super) type Script = (&'static str, &'static str);
pub(super) const FREE_CAMERA: Script =
    ("free_camera.lua", include_str!("../../../../../../launcher/nativ64_launcher/scripts/free_camera.lua"));
pub(super) const PLAY_POINTS: Script =
    ("play_points.lua", include_str!("../../../../../../launcher/nativ64_launcher/scripts/play_points.lua"));
/// The scripts that this page starts. The Scripts page does not list them.
pub(super) const SHIPPED: [&str; 2] = [FREE_CAMERA.0, PLAY_POINTS.0];

/// The fewest points of a path (camera.path).
const PATH_POINTS: usize = 2;
/// The duration of the path in seconds: at first, the step of Left and Right, the shortest and
/// the longest.
const SECONDS_FIRST: u32 = 20;
const SECONDS_STEP: u32 = 5;
const SECONDS_MIN: u32 = 5;
const SECONDS_MAX: u32 = 300;
/// The rows before the points.
const PLAY_ROW: usize = 0;
const SECONDS_ROW: usize = 1;
const FIRST_POINT: usize = 2;
/// Point rows shown at once. The list scrolls past them.
const POINT_ROWS: usize = 8;

/// The open subpage: the selected row, the saved points and the duration of the path.
pub(super) struct Page {
    row: usize,
    points: Result<Vec<(u64, CameraPoint)>, String>,
    seconds: u32,
}

impl Page {
    fn point_count(&self) -> usize {
        self.points.as_ref().map_or(0, Vec::len)
    }
}

/// Opens the subpage: reads the points and starts the refreshes of the engine's state.
pub(super) fn open(s: &mut State) {
    s.menu.free_camera = Some(Page { row: PLAY_ROW, points: Ok(Vec::new()), seconds: SECONDS_FIRST });
    refresh(s);
    watch(Watch::Scripts);
}

/// Whether the freeroam camera runs, if the console is free now. Else the menu keeps what it knew.
pub(super) fn refresh_running(s: &mut State) {
    if let Some(view) = lua::view(0) {
        s.menu.camera_running = view.status.iter().any(|st| {
            st.file.as_deref() == Some(FREE_CAMERA.0) && st.state == nativ64_script::State::Running
        });
    }
}

/// Reads the points again, and whether the freeroam camera runs.
pub(super) fn refresh(s: &mut State) {
    refresh_running(s);
    if let Some(page) = s.menu.free_camera.as_mut() {
        page.points = camera_points::points();
    }
}

/// The Cheats row "Freeroam camera": starts the freeroam camera and closes the menu, or ends a
/// running one.
pub(super) fn spawn_or_end(s: &mut State) {
    refresh_running(s);
    if s.menu.camera_running {
        s.menu.note = Some(match scripts::request(ScriptCommand::Stop(Some(FREE_CAMERA.0.into()))) {
            Ok(()) => "End of the freeroam camera queued.".into(),
            Err(why) => why,
        });
    } else {
        start(s, FREE_CAMERA, Vec::new());
    }
}

pub(super) fn act(s: &mut State, act: u32) {
    s.menu.note = None;
    if let Some(id) = s.menu.delete_id {
        if act & CONFIRM != 0 {
            s.menu.note = Some(match camera_points::remove(id) {
                Ok(()) => format!("Deleted point #{id}."),
                Err(e) => format!("Not deleted: {e}"),
            });
            s.menu.delete_id = None;
        } else if act & BACK != 0 {
            s.menu.delete_id = None;
        }
        return refresh(s);
    }
    if act & BACK != 0 {
        s.menu.free_camera = None;
        watch(Watch::Off);
        return;
    }
    let Some(page) = s.menu.free_camera.as_mut() else { return };
    let n = FIRST_POINT + page.point_count();
    let at = page.row.min(n - 1);
    let point = at.checked_sub(FIRST_POINT).and_then(|i| page.points.as_ref().ok()?.get(i)).map(|&(id, _)| id);
    if act & UP != 0 {
        page.row = (at + n - 1) % n;
    } else if act & DOWN != 0 {
        page.row = (at + 1) % n;
    } else if act & (LEFT | RIGHT) != 0 && at == SECONDS_ROW {
        page.seconds = if act & LEFT != 0 { page.seconds.saturating_sub(SECONDS_STEP) } else { page.seconds + SECONDS_STEP }
            .clamp(SECONDS_MIN, SECONDS_MAX);
    } else if act & DELETE != 0 && let Some(id) = point {
        s.menu.delete_id = Some(id);
    } else if act & CONFIRM != 0 {
        match (at, point) {
            (PLAY_ROW, _) if page.point_count() < PATH_POINTS => {
                s.menu.note = Some(format!("A path needs {PATH_POINTS} points. Save them in the freeroam camera."));
            }
            (PLAY_ROW, _) => {
                let seconds = page.seconds.to_string();
                start(s, PLAY_POINTS, vec![("seconds".into(), seconds)]);
            }
            (_, Some(id)) => start(s, FREE_CAMERA, vec![("point".into(), id.to_string())]),
            _ => {}
        }
        if !s.menu.open {
            return;
        }
    }
    refresh(s);
}

/// Queues `script` with the start values `args` and closes the menu, or says why not. It ends
/// the other script of this page, because both hold the camera.
fn start(s: &mut State, script: Script, args: Vec<(String, String)>) {
    let (name, source) = script;
    let others = Others::End(SHIPPED.map(str::to_owned).to_vec());
    match scripts::request(ScriptCommand::Start { name: name.into(), source: source.into(), args, others }) {
        Ok(()) => {
            println!("settings       menu: {name} started");
            close(s);
        }
        Err(why) => s.menu.note = Some(why),
    }
}

fn place(p: &CameraPoint) -> String {
    let [x, y, z] = p.at;
    format!("{x:.2}, {y:.2}, {z:.2}")
}

/// The subpage's panel.
pub(super) fn panel(page: &Page, note: Option<&str>, delete_id: Option<u64>) -> Panel {
    let n = FIRST_POINT + page.point_count();
    let at = page.row.min(n - 1);
    let mut rows = vec![
        title_row(),
        row(Band::Plain, vec![span(1, "Camera points", Tone::Heading), span(WHEN_AT + 6, format!("{}/{n}", at + 1), Tone::Dim)]),
        rule(),
    ];
    let band = |i: usize| if i == at { Band::Selected } else { Band::Plain };
    let play = if page.point_count() < PATH_POINTS {
        format!("needs {PATH_POINTS} points")
    } else {
        format!("{} points", page.point_count())
    };
    rows.push(row(band(PLAY_ROW), vec![span(LABEL_AT, "Play the points as one path", Tone::Text), span(VALUE_AT, play, Tone::Now)]));
    rows.push(row(band(SECONDS_ROW), vec![span(LABEL_AT, "Path duration", Tone::Text), span(VALUE_AT, format!("< {} s >", page.seconds), Tone::Value)]));
    match &page.points {
        Err(e) => rows.push(row(Band::Plain, vec![span(LABEL_AT, e.clone(), Tone::Fixed)])),
        Ok(points) if points.is_empty() => rows.push(row(
            Band::Plain,
            vec![span(LABEL_AT, "No saved points. In the freeroam camera, F or pad A saves one.", Tone::Dim)],
        )),
        Ok(points) => {
            let first = at.saturating_sub(FIRST_POINT).saturating_sub(POINT_ROWS - 1);
            for (i, (id, p)) in points.iter().enumerate().skip(first).take(POINT_ROWS) {
                rows.push(row(band(FIRST_POINT + i), vec![span(LABEL_AT, format!("Point #{id}"), Tone::Text), span(VALUE_AT, place(p), Tone::Value)]));
            }
        }
    }
    rows.push(rule());
    match delete_id {
        Some(id) => rows.push(row(Band::Plain, vec![span(1, delete_prompt(id), Tone::Later)])),
        None => {
            rows.push(row(Band::Plain, vec![span(1, note.unwrap_or(""), Tone::Later)]));
            rows.push(row(Band::Plain, vec![span(1, "Up/Down select  Enter start  Left/Right duration  Delete or pad X remove a point  Esc back", Tone::Dim)]));
        }
    }
    Panel { columns: COLUMNS, rows }
}
