//! Events from a running script to the launcher, and the pictures that the control thread took.
//!
//! The script engine pushes one JSON line per event into a bounded queue ([`push`]). The control
//! thread of nativ64-run appends the queue to `events.jsonl` in the benchmark folder
//! ([`append_to`]), every 100 ms. The script tick never writes a file.
//!
//! Each line has `t`: seconds on CLOCK_MONOTONIC, the clock that `time.monotonic()` of Python
//! reads on Linux. The launcher compares `t` with the times of the frames directly.
//!
//! The control thread also records every picture that it took ([`photo_done`]). A script that
//! asked for a picture reads that record ([`photo`]) and waits until the picture exists.

use std::collections::VecDeque;
use std::io::Write;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The most lines that wait for the control thread. Without a reader, a script that writes
/// notes in a loop must not fill the memory. A line over the limit is counted, not kept.
pub const QUEUE_LIMIT: usize = 10_000;
/// The most pictures that the record keeps (the oldest go first).
const PHOTO_LIMIT: usize = 256;
/// The longest text of a note, in bytes. A longer text is cut at a character border.
pub const TEXT_LIMIT: usize = 2000;

static ENABLED: AtomicBool = AtomicBool::new(false);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static QUEUE: Mutex<VecDeque<String>> = Mutex::new(VecDeque::new());
/// File stem and code of each picture that the control thread took, oldest first.
static PHOTOS: Mutex<Vec<(String, i32)>> = Mutex::new(Vec::new());

fn queue() -> std::sync::MutexGuard<'static, VecDeque<String>> {
    QUEUE.lock().unwrap_or_else(|e| e.into_inner())
}

fn photos() -> std::sync::MutexGuard<'static, Vec<(String, i32)>> {
    PHOTOS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The control thread calls it once it writes `events.jsonl`. Before that, [`push`] refuses.
pub fn enable() {
    ENABLED.store(true, Ordering::Release);
}

/// Whether a reader of the events exists in this process.
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Acquire)
}

/// Seconds on CLOCK_MONOTONIC.
pub fn now_seconds() -> f64 {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `t` is a valid timespec and CLOCK_MONOTONIC exists on every Linux.
    let r = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) };
    if r != 0 {
        return 0.0;
    }
    t.tv_sec as f64 + f64::from(t.tv_nsec as i32) / 1e9
}

/// `text` as the inside of a JSON string.
fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// `text`, cut to [`TEXT_LIMIT`] bytes at a character border.
fn cut(text: &str) -> &str {
    &text[..text.floor_char_boundary(TEXT_LIMIT)]
}

/// One event line: `t` at `at` seconds, the `kind`, and text fields in the given order.
pub fn line(at: f64, kind: &str, fields: &[(&str, &str)]) -> String {
    let mut out = format!("{{\"t\":{at:.6},\"kind\":\"{}\"", escape(kind));
    for (key, value) in fields {
        out.push_str(&format!(",\"{}\":\"{}\"", escape(key), escape(cut(value))));
    }
    out.push('}');
    out
}

/// Queue an event of `kind` now and return its time. It fails when no control thread reads.
pub fn push(kind: &str, fields: &[(&str, &str)]) -> Result<f64, String> {
    if !enabled() {
        return Err("no benchmark folder in this run: start the script with --bench-script".into());
    }
    let at = now_seconds();
    let mut q = queue();
    if q.len() >= QUEUE_LIMIT {
        DROPPED.fetch_add(1, Ordering::Relaxed);
    } else {
        q.push_back(line(at, kind, fields));
    }
    Ok(at)
}

/// The queued lines, oldest first. A `dropped` line comes first when lines were lost.
pub fn drain() -> Vec<String> {
    let lost = DROPPED.swap(0, Ordering::Relaxed);
    let mut out = Vec::new();
    if lost > 0 {
        out.push(format!(
            "{{\"t\":{:.6},\"kind\":\"dropped\",\"count\":{lost}}}",
            now_seconds()
        ));
    }
    out.extend(queue().drain(..));
    out
}

/// Append the queued lines to the file `path` (created if it is missing).
pub fn append_to(path: &Path) -> std::io::Result<()> {
    let lines = drain();
    if lines.is_empty() {
        return Ok(());
    }
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    let mut text = lines.join("\n");
    text.push('\n');
    file.write_all(text.as_bytes())
}

/// The control thread took the picture `stem` with the result `code` (0: written).
pub fn photo_done(stem: &str, code: i32) {
    let mut p = photos();
    p.retain(|(s, _)| s != stem);
    p.push((stem.to_owned(), code));
    if p.len() > PHOTO_LIMIT {
        p.remove(0);
    }
}

/// Forget the picture `name`: a new request for it starts.
pub fn photo_clear(name: &str) {
    photos().retain(|(s, _)| s != name);
}

/// The code of the picture of `name`, or `None` while it is not taken.
pub fn photo(name: &str) -> Option<i32> {
    photos()
        .iter()
        .rev()
        .find(|(s, _)| s == name)
        .map(|(_, c)| *c)
}

/// Tests that use the global queue take this lock one after the other.
#[cfg(test)]
pub(crate) static TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_is_json_with_the_time_first_and_escaped_text() {
        assert_eq!(
            line(12.5, "note", &[("text", "a \"b\"\n\\")]),
            r#"{"t":12.500000,"kind":"note","text":"a \"b\"\n\\"}"#
        );
        assert_eq!(
            line(1.0, "x", &[("t", "\u{1}")]),
            r#"{"t":1.000000,"kind":"x","t":"\u0001"}"#
        );
    }

    #[test]
    fn a_long_text_is_cut_at_a_character_border() {
        let text = "\u{e9}".repeat(TEXT_LIMIT);
        let l = line(0.0, "note", &[("text", &text)]);
        assert!(l.len() < TEXT_LIMIT + 60);
        assert!(l.is_char_boundary(l.len()));
    }

    #[test]
    fn the_monotonic_clock_does_not_go_back() {
        let (a, b) = (now_seconds(), now_seconds());
        assert!(a > 0.0 && b >= a);
    }

    #[test]
    fn a_picture_answers_its_own_name_only() {
        photo_clear("shot-a");
        photo_clear("shot-ab");
        assert_eq!(photo("shot-a"), None);
        photo_done("shot-a-r2", 0);
        photo_done("shot-ab", 1);
        assert_eq!(photo("shot-a"), None, "no repeat suffix");
        photo_done("shot-a", 0);
        assert_eq!(photo("shot-a"), Some(0));
        assert_eq!(photo("shot-ab"), Some(1));
        photo_clear("shot-a");
        assert_eq!(photo("shot-a"), None);
        assert_eq!(photo("shot-ab"), Some(1), "another name stays");
    }

    #[test]
    fn events_queue_only_with_a_reader_and_reach_the_file_in_order() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("n64-events-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("events.jsonl");
        let _ = std::fs::remove_file(&file);
        drain();
        enable();
        let t1 = push("section_begin", &[("name", "a")]).unwrap();
        let t2 = push("section_end", &[("name", "a")]).unwrap();
        assert!(t2 >= t1);
        append_to(&file).unwrap();
        append_to(&file).unwrap();
        let text = std::fs::read_to_string(&file).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("section_begin") && lines[1].contains("section_end"));
        for _ in 0..QUEUE_LIMIT + 3 {
            push("note", &[]).unwrap();
        }
        let all = drain();
        assert_eq!(all.len(), QUEUE_LIMIT + 1);
        assert!(
            all[0].contains("\"dropped\"") && all[0].contains("\"count\":3"),
            "{}",
            all[0]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
