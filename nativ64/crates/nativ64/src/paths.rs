//! The file path rule for the file APIs (see docs/library.md, "File paths").
//!
//! A title's path is a Windows path: `\` becomes `/`, a drive prefix (`C:`) is dropped and the
//! rest is relative to the package root, the directory of the main executable. A path that
//! starts with `/` as written is a host path and is kept (our tests and tools use it). When no
//! exact match exists, each component is looked up ignoring case, as the title expects from a
//! Windows file system. The package directory is never written: writes go under
//! [`write_dir`].
//!
//! Reads search a list of directories: the package root first, then the extra directories
//! set with [`set_extra_package_dirs`] (`nativ64-run --data`), then those of the environment
//! variable `NATIV64_PACKAGE_DIRS` (colon-separated; empty entries are ignored). The first
//! directory where the path exists wins; when none has it, the package-root mapping is returned.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

static EXTRA_DIRS: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

/// Sets the extra package directories (searched after the package root, before those of
/// `NATIV64_PACKAGE_DIRS`). Replaces any earlier list.
pub fn set_extra_package_dirs(dirs: Vec<PathBuf>) {
    *EXTRA_DIRS.lock().unwrap_or_else(|e| e.into_inner()) = dirs;
}

/// Splits a colon-separated directory list, dropping empty entries.
pub fn parse_dir_list(list: &str) -> Vec<PathBuf> {
    list.split(':')
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .collect()
}

/// The extra package directories: the ones set with [`set_extra_package_dirs`], then those of
/// `NATIV64_PACKAGE_DIRS`.
pub fn extra_package_dirs() -> Vec<PathBuf> {
    let mut v = EXTRA_DIRS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some(env) = std::env::var_os("NATIV64_PACKAGE_DIRS") {
        v.extend(parse_dir_list(&env.to_string_lossy()));
    }
    v
}

/// The whole search list: the package root, then [`extra_package_dirs`].
pub fn package_dirs() -> Vec<PathBuf> {
    let mut v = vec![package_root()];
    v.extend(extra_package_dirs());
    v
}

/// The package root: the directory of the registered main module (the current directory if
/// none is registered).
pub fn package_root() -> PathBuf {
    crate::process::main_module()
        .and_then(|m| Path::new(&m.path).parent().map(Path::to_path_buf))
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| PathBuf::from("."))
}

/// The variable that moves the save folder (the launcher's Maintenance > Folders > Saves).
pub const SAVE_DIR_ENV: &str = "NATIV64_SAVE_DIR";

/// The folder that holds the title's write directory, game saves and photos: `NATIV64_SAVE_DIR`
/// when it is an absolute path, else `$XDG_DATA_HOME/nativ64` (default `~/.local/share/nativ64`).
pub fn save_base_from(get: impl Fn(&str) -> Option<std::ffi::OsString>) -> PathBuf {
    if let Some(dir) = get(SAVE_DIR_ENV).map(PathBuf::from).filter(|p| p.is_absolute()) {
        return dir;
    }
    get("XDG_DATA_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| get("HOME").map(|h| PathBuf::from(h).join(".local").join("share")))
        .unwrap_or_else(|| PathBuf::from("."))
        .join("nativ64")
}

/// `<save base>/<exe stem>` (see [`save_base_from`]), where the title may write.
pub fn write_dir() -> PathBuf {
    let base = save_base_from(|k| std::env::var_os(k));
    let stem = crate::process::main_module()
        .and_then(|m| {
            Path::new(&m.path)
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
        })
        .unwrap_or_else(|| "title".to_string());
    base.join(stem)
}

/// `$XDG_DATA_HOME/nativ64/<exe stem>.gamesave`: the title's game saves (`XGameSave`). It sits
/// beside [`write_dir`], not in it, so no path a title's file calls can name reaches it.
pub fn game_save_dir() -> PathBuf {
    let w = write_dir();
    let mut name = w.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(".gamesave");
    w.with_file_name(name)
}

/// `$XDG_DATA_HOME/nativ64/<exe stem>.photos`: the title's photo mode pictures
/// (`XAppCaptureTakeScreenshot`), beside [`write_dir`] like [`game_save_dir`].
pub fn photo_dir() -> PathBuf {
    let w = write_dir();
    let mut name = w.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(".photos");
    w.with_file_name(name)
}

/// True when `path` is `dir` or below it for any of `dirs`, comparing real paths (symbolic
/// links resolved; for a path that does not exist yet, those of its nearest existing ancestor).
pub fn is_under_any(path: &Path, dirs: &[PathBuf]) -> bool {
    fn real(p: &Path) -> PathBuf {
        let mut rest = Vec::new();
        let mut at = p.to_path_buf();
        loop {
            if let Ok(c) = at.canonicalize() {
                return rest.iter().rev().fold(c, |acc, part| acc.join(part));
            }
            match (at.file_name().map(|n| n.to_os_string()), at.parent()) {
                (Some(name), Some(parent)) => {
                    rest.push(name);
                    at = parent.to_path_buf();
                }
                _ => return p.to_path_buf(),
            }
        }
    }
    let path = real(path);
    dirs.iter().any(|d| path.starts_with(real(d)))
}

/// Maps a title path to the host path to read: `\` to `/`, searched in [`package_dirs`] (first
/// existing wins, else the package-root mapping), with a case-insensitive fallback per component.
pub fn map_read_path(win: &str) -> PathBuf {
    map_read_path_in(&package_dirs(), win)
}

/// [`map_read_path`] over an explicit list of directories (the first is the default).
pub fn map_read_path_in(dirs: &[PathBuf], win: &str) -> PathBuf {
    let unified = win.replace('\\', "/");
    if win.starts_with('/') {
        return resolve_in(Path::new("/"), &unified);
    }
    let mut first = None;
    for d in dirs {
        let p = resolve_in(d, &unified);
        if p.symlink_metadata().is_ok() {
            return p;
        }
        first.get_or_insert(p);
    }
    first.unwrap_or_else(|| resolve_in(&package_root(), &unified))
}

/// `rest` (separators already `/`, optional drive prefix) under `start`, ignoring case per
/// component when the exact name is missing.
fn resolve_in(start: &Path, rest: &str) -> PathBuf {
    let mut rest = rest;
    let bytes = rest.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        rest = &rest[2..];
    }
    let mut dir = start.to_path_buf();
    for part in rest.split('/').filter(|p| !p.is_empty() && *p != ".") {
        let exact = dir.join(part);
        if exact.symlink_metadata().is_ok() {
            dir = exact;
            continue;
        }
        let found = std::fs::read_dir(&dir).ok().and_then(|it| {
            it.flatten()
                .find(|e| e.file_name().to_string_lossy().eq_ignore_ascii_case(part))
                .map(|e| e.path())
        });
        dir = found.unwrap_or(exact);
    }
    dir
}

/// Maps a title path to the host path to write: the same relative path under [`write_dir`] (a
/// drive prefix and `..` components are dropped, so nothing escapes), each component matched
/// ignoring case against what already exists there, as on Windows. `None` for an empty path.
pub fn map_write_path(win: &str) -> Option<PathBuf> {
    let unified = win.replace('\\', "/");
    let mut rest = unified.as_str();
    let bytes = rest.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        rest = &rest[2..];
    }
    let parts: Vec<&str> = rest
        .split('/')
        .filter(|p| !p.is_empty() && *p != "." && *p != "..")
        .collect();
    (!parts.is_empty()).then(|| resolve_in(&write_dir(), &parts.join("/")))
}

/// Tests that change the main module (so the write directory) or depend on it take this.
#[cfg(test)]
pub(crate) static MAIN_MODULE_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_separators_drive_and_case() {
        let root = std::env::temp_dir().join(format!("nativ64-paths-{}", std::process::id()));
        std::fs::create_dir_all(root.join("Pack")).unwrap();
        std::fs::write(root.join("Pack/Data.RPF"), b"x").unwrap();
        let host = root.to_string_lossy().into_owned();
        assert_eq!(
            map_read_path(&format!("{host}/pack\\data.rpf")),
            root.join("Pack/Data.RPF")
        );
        // Relative paths hang off the package root (the current directory here).
        assert_eq!(
            map_read_path("C:\\a\\b.bin"),
            package_root().join("a").join("b.bin")
        );
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn search_list_first_existing_wins() {
        let root = std::env::temp_dir().join(format!("nativ64-paths-list-{}", std::process::id()));
        let (a, b) = (root.join("a"), root.join("b"));
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(b.join("Sub")).unwrap();
        std::fs::write(a.join("one.rpf"), b"a").unwrap();
        std::fs::write(b.join("one.rpf"), b"b").unwrap();
        std::fs::write(b.join("Sub/Two.rpf"), b"b").unwrap();
        let dirs = [a.clone(), b.clone()];
        assert_eq!(map_read_path_in(&dirs, "G:\\ONE.rpf"), a.join("one.rpf"));
        assert_eq!(
            map_read_path_in(&dirs, "G:\\sub\\two.RPF"),
            b.join("Sub/Two.rpf")
        );
        // Missing everywhere: the first directory's mapping, as before.
        assert_eq!(map_read_path_in(&dirs, "G:\\none.rpf"), a.join("none.rpf"));
        // No directory at all falls back to the package root.
        assert_eq!(map_read_path_in(&[], "x.bin"), package_root().join("x.bin"));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn the_save_folder_variable_moves_the_save_base() {
        use std::ffi::OsString;
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |k: &str| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| OsString::from(v))
        };
        let d = env(&[("HOME", "/home/somebody")]);
        assert_eq!(save_base_from(d), PathBuf::from("/home/somebody/.local/share/nativ64"));
        let x = env(&[("HOME", "/home/somebody"), ("XDG_DATA_HOME", "/data")]);
        assert_eq!(save_base_from(x), PathBuf::from("/data/nativ64"));
        let s = env(&[("HOME", "/home/somebody"), ("XDG_DATA_HOME", "/data"), (SAVE_DIR_ENV, "/games/saves")]);
        assert_eq!(save_base_from(s), PathBuf::from("/games/saves"));
        // A relative or empty value is ignored.
        let r = env(&[("HOME", "/home/somebody"), (SAVE_DIR_ENV, "saves")]);
        assert_eq!(save_base_from(r), PathBuf::from("/home/somebody/.local/share/nativ64"));
        let e = env(&[("HOME", "/home/somebody"), (SAVE_DIR_ENV, "")]);
        assert_eq!(save_base_from(e), PathBuf::from("/home/somebody/.local/share/nativ64"));
    }

    #[test]
    fn game_saves_sit_beside_the_write_directory() {
        let _main = MAIN_MODULE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (w, s) = (write_dir(), game_save_dir());
        assert_eq!(s.parent(), w.parent());
        let mut name = w.file_name().unwrap().to_os_string();
        name.push(".gamesave");
        assert_eq!(s.file_name().unwrap(), name);
        assert!(!s.starts_with(&w));
    }

    #[test]
    fn write_paths_match_existing_names_ignoring_case() {
        let _main = MAIN_MODULE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // The temporary write directory the file API tests use.
        let root = std::env::temp_dir().join(format!("nativ64-wr-{}", std::process::id()));
        if !std::env::var_os("XDG_DATA_HOME")
            .is_some_and(|v| PathBuf::from(v).starts_with(std::env::temp_dir()))
        {
            std::env::set_var("XDG_DATA_HOME", &root);
        }
        let w = write_dir();
        assert!(w.starts_with(std::env::temp_dir()));
        std::fs::create_dir_all(w.join("CaseDir/Sub")).unwrap();
        std::fs::write(w.join("CaseDir/Sub/File.Bin"), b"x").unwrap();
        assert_eq!(
            map_write_path("T:\\casedir\\SUB\\file.bin"),
            Some(w.join("CaseDir/Sub/File.Bin"))
        );
        // A new name keeps its case; `..` and the drive are dropped.
        assert_eq!(
            map_write_path("x:\\CASEDIR\\..\\sub\\New.bin"),
            Some(w.join("CaseDir/Sub/New.bin"))
        );
        assert_eq!(map_write_path("C:\\"), None);
        std::fs::remove_dir_all(w.join("CaseDir")).unwrap();
    }

    #[test]
    fn under_any_resolves_paths_not_yet_made() {
        let root = std::env::temp_dir().join(format!("nativ64-paths-under-{}", std::process::id()));
        let pack = root.join("pack");
        std::fs::create_dir_all(&pack).unwrap();
        let dirs = [pack.clone()];
        assert!(is_under_any(&pack.join("x/y/z"), &dirs));
        std::os::unix::fs::symlink(&pack, root.join("link")).unwrap();
        assert!(is_under_any(&root.join("link/new/dir"), &dirs));
        assert!(!is_under_any(&root.join("pack2/a"), &dirs));
        assert!(!is_under_any(&root.join("saves"), &dirs));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn dir_list_ignores_empty_entries() {
        assert_eq!(
            parse_dir_list(":/a::/b:"),
            vec![PathBuf::from("/a"), PathBuf::from("/b")]
        );
        assert!(parse_dir_list("").is_empty());
        assert!(parse_dir_list("::").is_empty());
    }

    #[test]
    fn extra_dirs_come_from_setter_then_env() {
        let root = std::env::temp_dir().join(format!("nativ64-paths-env-{}", std::process::id()));
        let (a, b) = (root.join("a"), root.join("b"));
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(&b).unwrap();
        std::fs::write(b.join("Only.Bin"), b"x").unwrap();
        set_extra_package_dirs(vec![a.clone()]);
        std::env::set_var("NATIV64_PACKAGE_DIRS", format!(":{}:", b.display()));
        assert_eq!(extra_package_dirs(), vec![a.clone(), b.clone()]);
        assert_eq!(package_dirs().len(), 3);
        assert_eq!(map_read_path("c:\\only.bin"), b.join("Only.Bin"));
        std::env::remove_var("NATIV64_PACKAGE_DIRS");
        set_extra_package_dirs(Vec::new());
        assert!(extra_package_dirs().is_empty());
        std::fs::remove_dir_all(&root).unwrap();
    }
}
