//! `nativ64-run --prepare` under vkx (`NATIV64_D3D12=vkx`): the shared port's prebuild. Every
//! compute, vertex, mesh and pixel program of the game's shipped pipeline list (read from
//! `shaders.rpf`) is built into vkx's pipeline store before the title starts, on many threads
//! ([`crate::device::prebuild_shipped`], `vkx.h` 0.20), so a run restores them instead of
//! compiling them while the game loads. A stage already in the store is not built again: a second
//! prepare only checks.
//!
//! ```text
//! nativ64-run --prepare [--threads N] [--limit N] [GAME_FOLDER]
//! ```
//!
//! The game folder: `GAME_FOLDER`, else `NATIV64_VKX_GAME_DIR`, else the current folder (the launcher
//! starts the prepare in the game folder). The store is the run's
//! ([`crate::settings::Settings::pipeline_cache`]), claimed with the run's lock, so a prepare and
//! a run never share it. Each run keeps the graphics descriptions it builds in
//! `pipelines.capture` there ([`capture_file`]); a prepare builds each pixel program with the
//! targets the game drew it to when the capture names it, with the defaults otherwise.
//!
//! Output, every line beginning `prepare: ` (the forms larp's prepare uses where they are the
//! same, so the launcher reads both):
//!
//! ```text
//! prepare: begin base=vkx threads=<n>
//! prepare: host <device name>
//! prepare: note <text>
//! prepare: step pipelines total=<stages asked>
//! prepare: pipelines <finished>/<asked> made=<built> failed=<n> refused=<n> compiled=<n> there=<n>
//! prepare: end <done|failed> base=vkx seconds=<n> pipelines_made=<n> pipelines_there=<n> pipelines_failed=<n> pipelines_refused=<n> pipelines_guessed=<n> stages=<n> captured_descriptions=<n>[ why=<text>]
//! prepare: refused <why>
//! ```
//!
//! `made`: stages built (or found built), `compiled` and `there`: the store's driver compiles and
//! hits. Exit codes as larp's prepare: [`DONE`], [`FAILED`], [`REFUSED`], [`USAGE`].
//! It writes `prepare-stamp.txt` beside the store ([`stamp_file`]) when it ends.

use std::io::Write;
use std::path::{Path, PathBuf};

use crate::device::{self, PrebuildEnd, PrebuildStatus};

pub const DONE: u8 = 0;
pub const FAILED: u8 = 3;
pub const REFUSED: u8 = 5;
pub const USAGE: u8 = 64;

/// Prepare runs before the package is mounted. Resolve its manifest in the same
/// folder as shaders.rpf, not the current directory or a build-time filename.
fn package_tag(game: &Path) -> Option<String> {
    let root = game.canonicalize().ok()?;
    let manifest = std::fs::read_dir(&root).ok()?.flatten()
        .find(|e| e.file_name().eq_ignore_ascii_case("MicrosoftGame.config"))?.path();
    let xml = std::fs::read_to_string(manifest).ok()?;
    let name = nativ64::xgame::parse_config(&xml).executable?.replace('\\', "/");
    if !Path::new(&name).components().all(|c| matches!(c, std::path::Component::Normal(_))) {
        return None;
    }
    let exe = root.join(name).canonicalize().ok()?;
    if !exe.starts_with(&root) || !exe.is_file() { return None; }
    capture_tag(&exe)
}

/// The runs' graphics descriptions, beside the store.
pub fn capture_file(cache_dir: &Path) -> PathBuf {
    cache_dir.join("pipelines.capture")
}

/// What the prepare wrote when it ended, beside the store (so a cleared cache clears it too).
pub fn stamp_file(cache_dir: &Path) -> PathBuf {
    cache_dir.join("prepare-stamp.txt")
}

/// The executable's identity for the capture's header: its PE time stamp and image size, so a
/// capture of another build of the game is started again, not used.
pub fn capture_tag(exe: &Path) -> Option<String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(exe).ok()?;
    let mut dos = [0u8; 0x40];
    f.read_exact(&mut dos).ok()?;
    if &dos[..2] != b"MZ" {
        return None;
    }
    let pe = u32::from_le_bytes(dos[0x3c..0x40].try_into().ok()?) as u64;
    let mut h = [0u8; 24 + 60];
    f.seek(SeekFrom::Start(pe)).ok()?;
    f.read_exact(&mut h).ok()?;
    if &h[..4] != b"PE\0\0" {
        return None;
    }
    let stamp = u32::from_le_bytes(h[8..12].try_into().ok()?);
    let image = u32::from_le_bytes(h[24 + 56..24 + 60].try_into().ok()?);
    Some(format!("nativ64 {stamp:08x} {image:08x}"))
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Options {
    /// 0: the processors less two.
    pub threads: u32,
    /// 0: every stage; else that many chosen across sizes (a test's sample).
    pub limit: u32,
    pub game: Option<PathBuf>,
}

pub fn parse(args: &[String]) -> Result<Options, String> {
    let mut o = Options::default();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if !a.starts_with("--") {
            if o.game.replace(a.into()).is_some() {
                return Err(format!("{a}: one game folder only"));
            }
            continue;
        }
        let (name, inline) = match a.split_once('=') {
            Some((n, v)) => (n, Some(v.to_owned())),
            None => (a.as_str(), None),
        };
        let mut number = |what: &str| -> Result<u32, String> {
            let v = inline.clone().or_else(|| it.next().cloned()).ok_or(format!("{name} needs a value"))?;
            v.parse().map_err(|_| format!("{name} {v}: {what}"))
        };
        match name {
            "--threads" => o.threads = number("a number")?,
            "--limit" => o.limit = number("a number")?,
            // larp's prepare options, which mean nothing here.
            "--jobs" => o.threads = number("a number")?,
            _ => return Err(format!("{a}: not an option of --prepare under vkx")),
        }
    }
    Ok(o)
}

/// The progress line for a status.
pub fn progress_line(s: &PrebuildStatus) -> String {
    format!(
        "prepare: pipelines {}/{} made={} failed={} refused={} compiled={} there={}",
        s.finished,
        s.asked,
        s.built.iter().sum::<u32>(),
        s.failed.iter().sum::<u32>(),
        s.refused.iter().sum::<u32>(),
        s.compiled,
        s.restored
    )
}

/// The end line's words after `prepare: end <end> ` (also the stamp's counts).
pub fn end_words(s: &PrebuildStatus) -> String {
    format!(
        "base=vkx seconds={:.0} pipelines_made={} pipelines_there={} pipelines_failed={} pipelines_refused={} \
         pipelines_guessed={} stages={} captured_descriptions={}",
        s.seconds,
        s.built.iter().sum::<u32>(),
        s.restored,
        s.failed.iter().sum::<u32>(),
        s.refused.iter().sum::<u32>(),
        s.guessed,
        s.stages,
        s.captured
    )
}

/// The stamp the launcher reads (`key=value` lines): the runner that made it (path, size, time,
/// as larp's stamp names it), the card, and the outcome.
pub fn stamp_text(binary: &Path, host: &str, end: &str, s: &PrebuildStatus) -> String {
    let meta = std::fs::metadata(binary).ok();
    let mtime = meta
        .as_ref()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    let mut t = String::from("# nativ64-run --prepare under vkx: the pipeline store's prebuild\n");
    t += "base=vkx\n";
    t += &format!("binary={}\n", binary.display());
    t += &format!("binary_size={}\n", meta.map_or(0, |m| m.len()));
    t += &format!("binary_mtime={mtime}\n");
    // What the launcher compares with the runner's own (`--check --translator-fingerprint`): a
    // rebuild with the same translator keeps this prebuild's store warm, another one empties it.
    if let Some(fp) = crate::translator_fingerprint() {
        t += &format!("translator={fp}\n");
    }
    t += &format!("host={host}\n");
    t += &format!("end={end}\n");
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    t += &format!("finished={now}\n");
    for w in end_words(s).split(' ') {
        t += w;
        t += "\n";
    }
    t += &format!("compiled={}\n", s.compiled);
    t
}

fn say(line: &str) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{line}");
    let _ = out.flush();
}

/// `--prepare` under vkx, after the memory manager is selected (`nativ64_loader::vkx::select`).
/// `settings`: the launcher's (the run's store, overrides and card). Returns the exit code.
pub fn run(args: &[String], settings: &crate::settings::Settings) -> u8 {
    let o = match parse(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("nativ64-run --prepare: {e}");
            return USAGE;
        }
    };
    let threads = if o.threads > 0 {
        o.threads
    } else {
        default_threads(std::thread::available_parallelism().map_or(4, |n| n.get() as u32))
    };
    say(&format!("prepare: begin base=vkx threads={threads}"));
    let game = o
        .game
        .clone()
        .or_else(|| std::env::var_os("NATIV64_VKX_GAME_DIR").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."));
    let rpf = game.join("shaders.rpf");
    if !rpf.is_file() {
        say(&format!("prepare: refused no shaders.rpf in {}", game.display()));
        return REFUSED;
    }
    let Some(dir) = settings.pipeline_cache.clone() else {
        say("prepare: refused the pipeline cache is off (NATIV64_VKX_PIPELINE_CACHE=off): nothing to fill");
        return REFUSED;
    };
    let cache = match device::claim_pipeline_cache(&dir) {
        Ok((file, held)) => {
            say(&format!("prepare: note pipeline cache {} ({held})", dir.display()));
            file
        }
        Err(e) => {
            say(&format!("prepare: refused {e}"));
            return REFUSED;
        }
    };
    let config = device::Config {
        window: device::Window::Headless,
        title: "nativ64 prepare".into(),
        pipeline_cache: Some(cache),
        prebuild: true,
        ..settings.device_base()
    };
    if let Err(e) = device::start(&config) {
        say(&format!("prepare: refused {e}"));
        return REFUSED;
    }
    let host = device::info().map_or_else(|| "unknown".to_string(), |i| i.name);
    say(&format!("prepare: host {host}"));
    let capture = capture_file(&dir);
    let tag = if capture.is_file() {
        let tag = package_tag(&game);
        if tag.is_none() {
            say("prepare: note ignoring pipelines.capture: cannot identify the executable in MicrosoftGame.config");
        }
        tag
    } else {
        say("prepare: note no earlier run's descriptions yet: pixel programs are built for their default targets");
        None
    };
    let mut stepped = false;
    let result = device::prebuild_shipped(
        &rpf,
        tag.as_deref().map(|t| (capture.as_path(), t)),
        threads,
        o.limit,
        |s| {
            if !stepped {
                stepped = true;
                say(&format!("prepare: step pipelines total={}", s.asked));
                if s.captured > 0 {
                    say(&format!("prepare: note {} captured descriptions read", s.captured));
                }
            }
            say(&progress_line(s));
        },
    );
    device::stop();
    let (end, s) = match result {
        Ok(r) => r,
        Err(e) => {
            say(&format!("prepare: refused {e}"));
            return REFUSED;
        }
    };
    let (word, code) = match end {
        PrebuildEnd::Done => ("done", DONE),
        PrebuildEnd::SomeFailed => ("failed", FAILED),
        PrebuildEnd::NoList | PrebuildEnd::NotStarted => {
            say(&format!("prepare: refused {}", s.why()));
            return REFUSED;
        }
    };
    for (k, kind) in device::STAGE_KINDS.iter().enumerate() {
        say(&format!(
            "prepare: note {kind}: {} built, {} without a translation, {} failed",
            s.built[k], s.refused[k], s.failed[k]
        ));
    }
    if code == FAILED {
        say(&format!("prepare: failed pipeline {}", s.why()));
    }
    let binary = nativ64::self_exe().unwrap_or_default();
    let stamp = stamp_file(&dir);
    // Record what actually survived device shutdown. A successful compile alone
    // doesn't imply that the driver or binary store kept any pipelines.
    let mut text = stamp_text(&binary, &host, word, &s);
    if o.limit != 0 { text += "partial=1\n"; }
    let size = |name| std::fs::metadata(dir.join(name)).map(|m| m.len()).unwrap_or(0);
    let index = size("pipelines.bin.idx");
    let data = size("pipelines.bin.dat");
    if index != 0 || data != 0 {
        use std::io::Read;
        let mut header = [0u8; 64];
        if std::fs::File::open(dir.join("pipelines.bin.idx")).and_then(|mut f| f.read_exact(&mut header)).is_ok() {
            text += &format!("store=binary\nindex_bytes={index}\ndata_bytes={data}\nstore_header={}\n",
                             header.iter().map(|b| format!("{b:02x}")).collect::<String>());
        } else {
            text += "store=missing\n";
        }
    } else if size("vk_pipeline_cache.bin") > 32 {
        text += "store=driver\n";
    } else {
        text += "store=missing\n";
        say("prepare: note no pipeline store retained, Prepare will be offered again");
    }
    if let Err(e) = std::fs::write(&stamp, text) {
        say(&format!("prepare: note the stamp {} was not written: {e}", stamp.display()));
    }
    let why = if code == FAILED { format!(" why={}", s.why()) } else { String::new() };
    say(&format!("prepare: end {word} {}{why}", end_words(&s)));
    code
}

/// Prepare's workers for `cpus` logical processors: all but one up to 16 (each worker is a larger share of a small
/// machine, and the launcher is all that runs beside it), all but two above. At least one.
fn default_threads(cpus: u32) -> u32 {
    cpus.saturating_sub(if cpus <= 16 { 1 } else { 2 }).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn status() -> PrebuildStatus {
        // SAFETY: an all-zero status is valid.
        let mut s: PrebuildStatus = unsafe { std::mem::zeroed() };
        s.stages = 25000;
        s.asked = 25000;
        s.finished = 1200;
        s.built = [1000, 100, 50, 40];
        s.refused = [3, 0, 0, 2];
        s.failed = [0, 0, 0, 5];
        s.guessed = 90;
        s.compiled = 1100;
        s.restored = 30;
        s.seconds = 61.4;
        s
    }

    #[test]
    fn the_options_and_the_game_folder() {
        let a = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(parse(&a(&[])).unwrap(), Options::default());
        let o = parse(&a(&["--threads", "8", "--limit=50", "/games/x"])).unwrap();
        assert_eq!((o.threads, o.limit, o.game), (8, 50, Some("/games/x".into())));
        assert_eq!(parse(&a(&["--jobs", "6"])).unwrap().threads, 6, "larp's option is taken");
        assert!(parse(&a(&["--report"])).is_err());
        assert!(parse(&a(&["--threads", "x"])).is_err());
        assert!(parse(&a(&["a", "b"])).is_err());
    }

    #[test]
    fn the_lines_the_launcher_reads() {
        let s = status();
        assert_eq!(
            progress_line(&s),
            "prepare: pipelines 1200/25000 made=1190 failed=5 refused=5 compiled=1100 there=30"
        );
        assert_eq!(
            end_words(&s),
            "base=vkx seconds=61 pipelines_made=1190 pipelines_there=30 pipelines_failed=5 pipelines_refused=5 \
             pipelines_guessed=90 stages=25000 captured_descriptions=0"
        );
    }

    #[test]
    fn the_stamp_names_the_translator() {
        let exe = std::env::current_exe().unwrap();
        let t = stamp_text(&exe, "NVIDIA GeForce RTX 5090", "done", &status());
        let fp = crate::translator_fingerprint().expect("ABI 0.46");
        assert!(t.lines().any(|l| l == format!("translator={fp}")), "translator= in\n{t}");
    }

    #[test]
    fn the_stamp_names_the_runner_and_the_card() {
        let exe = std::env::current_exe().unwrap();
        let t = stamp_text(&exe, "NVIDIA GeForce RTX 5090", "done", &status());
        let size = std::fs::metadata(&exe).unwrap().len();
        for line in [
            "base=vkx".to_string(),
            format!("binary={}", exe.display()),
            format!("binary_size={size}"),
            "host=NVIDIA GeForce RTX 5090".into(),
            "end=done".into(),
            "pipelines_failed=5".into(),
            "compiled=1100".into(),
        ] {
            assert!(t.lines().any(|l| l == line), "{line} in\n{t}");
        }
    }

    #[test]
    fn the_capture_tag_is_the_executables_stamp_and_size() {
        let dir = std::env::temp_dir().join(format!("nativ64-tag-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let exe = dir.join("x.exe");
        let mut b = vec![0u8; 0x200];
        b[..2].copy_from_slice(b"MZ");
        b[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        b[0x80..0x84].copy_from_slice(b"PE\0\0");
        b[0x88..0x8c].copy_from_slice(&0x6AF7_83D4u32.to_le_bytes());
        b[0x80 + 24 + 56..0x80 + 24 + 60].copy_from_slice(&0x0B06_D000u32.to_le_bytes());
        std::fs::write(&exe, &b).unwrap();
        assert_eq!(capture_tag(&exe).as_deref(), Some("nativ64 6af783d4 0b06d000"));
        let manifest = dir.join("mICROSOFTgame.Config");
        std::fs::write(&manifest, r#"<Game><ExecutableList><!-- <Executable Name="old.exe"/> -->
            <Executable Id="a" Name="x.exe"/><Executable Name="other.exe"/></ExecutableList></Game>"#).unwrap();
        assert_eq!(package_tag(&dir), capture_tag(&exe));
        std::fs::write(&manifest, r#"<Game><ExecutableList><Executable Name="../x.exe"/></ExecutableList></Game>"#).unwrap();
        assert_eq!(package_tag(&dir), None);
        std::fs::write(&exe, b"not a PE").unwrap();
        assert_eq!(capture_tag(&exe), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn prepare_leaves_one_thread_free_up_to_16_and_two_above() {
        assert_eq!(super::default_threads(1), 1);
        assert_eq!(super::default_threads(2), 1);
        assert_eq!(super::default_threads(8), 7);
        assert_eq!(super::default_threads(16), 15);
        assert_eq!(super::default_threads(24), 22);
        assert_eq!(super::default_threads(32), 30);
    }
}
