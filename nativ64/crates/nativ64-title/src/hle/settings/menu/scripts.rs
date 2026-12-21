//! Scripts subpage of the Cheats page (cargo feature `scripting`): start and stop Lua script
//! files, and see which ones run and the last log lines of the script engine.
//!
//! The page runs on the display thread and never waits for the title thread. A start or a stop
//! goes into the queue of the script tick without a waiting sender
//! (`cheats::script::request_script_from_menu`). The answer comes back later through
//! `script_done`. The state and the log come from `lua::view`, which does not wait for the
//! console lock.

use std::io::Read;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

use super::*;
use crate::hle::cheats::remote::{NAME_LIMIT, SCRIPT_LIMIT, Others, ScriptCommand};
use crate::hle::cheats::script::{Watch, lua, request_script_from_menu, watch};

/// The folder of the user's script files, beside the bookmark file.
const USER_FOLDER: &str = "scripts";
/// The environment variable with the folder of the shipped example scripts. The launcher sets it.
const EXAMPLES_VAR: &str = "NATIV64_SCRIPTS_DIR";
/// The file name extension of a script file.
const EXTENSION: &str = ".lua";
/// The most files taken from one folder. A larger folder is cut, so that a listing on the
/// display thread stays short.
const FILE_LIMIT: usize = 200;
/// File rows shown at once. The list scrolls past them.
const FILE_ROWS: usize = 8;
/// Log lines shown below the list.
const LOG_ROWS: usize = 4;

/// A script file of the list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct File {
    pub name: String,
    pub path: PathBuf,
    /// The file is a shipped example, not a file of the user.
    pub example: bool,
}

/// The open subpage: the selected row (0 is "Stop all scripts"), the files and the last view of the
/// engine.
pub(super) struct Page {
    row: usize,
    files: Vec<File>,
    view: Option<lua::View>,
}

impl Page {
    fn running(&self) -> impl Iterator<Item = &str> {
        let all = self.view.iter().flat_map(|v| &v.status);
        all.filter(|st| st.state == nativ64_script::State::Running).filter_map(|st| st.file.as_deref())
    }

    fn runs(&self, name: &str) -> bool {
        self.running().any(|file| file == name)
    }
}

/// The folders to read, in order: the user's folder, then the examples.
fn folders(s: &State) -> Vec<(PathBuf, bool)> {
    let mut all = vec![(s.path.with_file_name(USER_FOLDER), false)];
    if let Some(dir) = std::env::var_os(EXAMPLES_VAR).filter(|d| !d.is_empty()) {
        all.push((PathBuf::from(dir), true));
    }
    all
}

/// The script files of `folders`: regular files with the extension, sorted by name in each
/// folder. A file of an earlier folder hides a file with the same name in a later folder. A
/// missing folder gives no files.
pub(super) fn list(folders: &[(PathBuf, bool)]) -> Vec<File> {
    let mut files: Vec<File> = Vec::new();
    for (folder, example) in folders {
        let Ok(entries) = std::fs::read_dir(folder) else { continue };
        let mut found: Vec<File> = entries
            .filter_map(Result::ok)
            .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|name| name.ends_with(EXTENSION) && name.len() <= NAME_LIMIT && !name.chars().any(char::is_control))
            .map(|name| File { path: folder.join(&name), name, example: *example })
            .collect();
        found.sort_by(|a, b| a.name.cmp(&b.name));
        found.truncate(FILE_LIMIT);
        found.retain(|f| !files.iter().any(|g| g.name == f.name));
        files.extend(found);
    }
    files
}

/// The text of the script file at `path`: a regular file, not a link, at most [`SCRIPT_LIMIT`]
/// bytes of UTF-8.
pub(super) fn read(path: &Path) -> Result<String, String> {
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .map_err(|e| e.to_string())?;
    if !file.metadata().map_err(|e| e.to_string())?.is_file() {
        return Err("not a regular file".into());
    }
    let mut text = String::new();
    file.take(SCRIPT_LIMIT as u64 + 1).read_to_string(&mut text).map_err(|e| e.to_string())?;
    if text.len() > SCRIPT_LIMIT {
        return Err(format!("more than {SCRIPT_LIMIT} bytes"));
    }
    Ok(text)
}

/// Opens the subpage: reads the folders and starts the refreshes of the engine's state.
pub(super) fn open(s: &mut State) {
    let files = listed(s);
    s.menu.scripts = Some(Page { row: 0, files, view: None });
    refresh(s);
    watch(Watch::Scripts);
}

/// Takes the state and the log of the engine, if the console is free now. Else the page keeps
/// the last view.
pub(super) fn refresh(s: &mut State) {
    if let Some(page) = s.menu.scripts.as_mut()
        && let Some(view) = lua::view(LOG_ROWS)
    {
        page.view = Some(view);
    }
}

pub(super) fn act(s: &mut State, act: u32) {
    s.menu.note = None;
    if act & BACK != 0 {
        s.menu.scripts = None;
        watch(Watch::Off);
        return;
    }
    let Some(page) = s.menu.scripts.as_mut() else { return };
    let n = page.files.len() + 1;
    let at = page.row.min(n - 1);
    if act & UP != 0 {
        page.row = (at + n - 1) % n;
    } else if act & DOWN != 0 {
        page.row = (at + 1) % n;
    } else if act & CONFIRM != 0 {
        let note = if at == 0 { queue(ScriptCommand::Stop(None), "Stop queued.".into()) } else { start(s, at) };
        s.menu.note = Some(note);
    }
    refresh(s);
}

/// Stops the file of row `at` when it runs, else starts it. The folders are read again first, so that the list and the
/// text are current.
fn start(s: &mut State, at: usize) -> String {
    let fresh = listed(s);
    let Some(page) = s.menu.scripts.as_mut() else { return String::new() };
    let name = page.files[at - 1].name.clone();
    if page.runs(&name) {
        return queue(ScriptCommand::Stop(Some(name.clone())), format!("Stop of {name} queued."));
    }
    page.files = fresh;
    let Some(i) = page.files.iter().position(|f| f.name == name) else {
        page.row = page.row.min(page.files.len());
        return format!("{name} is gone from the folders.");
    };
    page.row = i + 1;
    match read(&page.files[i].path) {
        Ok(source) => queue(ScriptCommand::Start { source, name: name.clone(), args: Vec::new(), others: Others::Keep }, format!("Start of {name} queued.")),
        Err(why) => format!("{name} not read: {why}"),
    }
}

/// The files of the page: those of the folders, less the scripts that the freeroam camera rows
/// starts.
fn listed(s: &State) -> Vec<File> {
    let mut files = list(&folders(s));
    files.retain(|f| !super::free_camera::SHIPPED.contains(&f.name.as_str()));
    files
}

/// Queues `command` for the script tick without waiting, or says why not.
pub(super) fn request(command: ScriptCommand) -> Result<(), String> {
    request_script_from_menu(command).map_err(|why| why.text().to_owned())
}

fn queue(command: ScriptCommand, queued: String) -> String {
    match request(command) {
        Ok(()) => queued,
        Err(why) => why,
    }
}

/// The subpage's panel: the stop row, the files, then the log, the last error and `note`.
pub(super) fn panel(page: &Page, note: Option<&str>) -> Panel {
    let running = match (page.view.is_some(), page.running().count()) {
        (false, _) => "state not read yet".into(),
        (_, 0) => "no script runs".into(),
        (_, n) => format!("{n} running"),
    };
    let n = page.files.len() + 1;
    let at = page.row.min(n - 1);
    let mut rows = vec![
        title_row(),
        row(Band::Plain, vec![span(1, "Scripts", Tone::Heading), span(WHEN_AT + 6, format!("{}/{n}", at + 1), Tone::Dim)]),
        rule(),
    ];
    let top = at.saturating_sub(FILE_ROWS - 1);
    for i in (top..n).take(FILE_ROWS) {
        let band = if i == at { Band::Selected } else { Band::Plain };
        let spans = if i == 0 {
            vec![span(LABEL_AT, "Stop all scripts", Tone::Text), span(VALUE_AT, running.clone(), Tone::Value)]
        } else {
            let f = &page.files[i - 1];
            vec![span(LABEL_AT, f.name.clone(), Tone::Text), if page.runs(&f.name) { span(VALUE_AT, "running", Tone::Now) } else { span(VALUE_AT, if f.example { "example" } else { "your file" }, Tone::Dim) }]
        };
        rows.push(row(band, spans));
    }
    if n == 1 {
        rows.push(row(Band::Plain, vec![span(LABEL_AT, format!("No {EXTENSION} files in the folder {USER_FOLDER} or the examples."), Tone::Dim)]));
    }
    rows.push(rule());
    let log = page.view.as_ref().map(|v| v.log.as_slice()).unwrap_or_default();
    for line in log {
        rows.push(row(Band::Plain, vec![span(1, line.clone(), Tone::Text)]));
    }
    if let Some(error) = page.view.iter().flat_map(|v| &v.status).find_map(|st| st.last_error.as_deref()) {
        rows.push(row(Band::Plain, vec![span(1, format!("Last error: {error}"), Tone::Fixed)]));
    }
    rows.push(row(Band::Plain, vec![span(1, note.unwrap_or(""), Tone::Later)]));
    rows.push(rule());
    rows.push(row(Band::Plain, vec![span(1, "Up/Down select  Enter start or stop  Esc back", Tone::Dim)]));
    Panel { columns: COLUMNS, rows }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(name: &str, files: &[&str]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("scripts-list-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for f in files {
            std::fs::write(dir.join(f), "print(1)").unwrap();
        }
        dir
    }

    #[test]
    fn the_list_has_lua_files_sorted_and_a_user_file_hides_an_example() {
        let user = folder("user", &["b.lua", "a.lua", "notes.txt", "show.lua"]);
        std::fs::create_dir(user.join("dir.lua")).unwrap();
        std::os::unix::fs::symlink(user.join("a.lua"), user.join("link.lua")).unwrap();
        let examples = folder("examples", &["show.lua", "hello.lua"]);
        let missing = user.join("missing");
        let files = list(&[(user.clone(), false), (missing, true), (examples.clone(), true)]);
        let got: Vec<(&str, bool)> = files.iter().map(|f| (f.name.as_str(), f.example)).collect();
        assert_eq!(got, [("a.lua", false), ("b.lua", false), ("show.lua", false), ("hello.lua", true)]);
        assert_eq!(files[2].path, user.join("show.lua"));
        std::fs::remove_dir_all(user).unwrap();
        std::fs::remove_dir_all(examples).unwrap();
    }

    #[test]
    fn a_file_is_read_only_as_a_regular_file_within_the_limit() {
        let dir = folder("read", &["ok.lua"]);
        assert_eq!(read(&dir.join("ok.lua")), Ok("print(1)".into()));
        std::os::unix::fs::symlink(dir.join("ok.lua"), dir.join("link.lua")).unwrap();
        assert!(read(&dir.join("link.lua")).is_err());
        std::fs::write(dir.join("big.lua"), vec![b'-'; SCRIPT_LIMIT + 1]).unwrap();
        assert!(read(&dir.join("big.lua")).unwrap_err().contains("more than"));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
