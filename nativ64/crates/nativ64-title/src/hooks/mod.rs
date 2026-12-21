//! larp's hook package (`apps/larp/src/{hooks,heap_events,mips,pieces,copyback}.rs`,
//! GPL-3.0-or-later), copied whole with the seam spec's rules R1 to R8 and R12, and [`install`],
//! the order `apps/larp/src/run.rs:156-210` places them in.
//!
//! Upstream these files sit at the app's crate root and name each other as
//! `crate::hooks::..`, `crate::pieces::..`, `crate::copyback::..` and `crate::mips::..`.
//! Here `hooks.rs` is re-exported from this module and the other four from the crate root
//! (`lib.rs`), so those paths work with no edit in the copies.

mod hooks;
mod titlefixes;
mod at_pool;
mod hdr_hold;
mod save_keys;
mod mousehook;
mod menuhook;
mod mapmouse;
mod checked_ui;
mod prompts;
mod promptfont;
pub mod range_allocator;
pub mod mods;

pub use self::hooks::vkx_cheats;

use crate::hle;
use crate::loader;
use nativ64::image_patch::Patcher;

/// The settings file the hooks and the renderer read: larp keeps it beside the title's
/// storage (`<data>/<title id>/settings.ini`); this base keeps it in the launcher's state.
pub fn settings_file() -> std::path::PathBuf {
    crate::state_dir().join("larp-settings.ini")
}

/// The hash larp's tables are keyed by, for the build `check` found. The tables only compare
/// this string (`crate::tables::identify`, `hooks::hooks`, `mips::mips`), so the build check by PE
/// stamp and image size stands in for larp's BLAKE3 of the file.
fn table_key() -> &'static str {
    crate::tables::KNOWN_BUILDS[0].blake3
}

fn install_mouse(base: usize, reviewed: bool, requested: bool) {
    match input_gate(requested, reviewed, std::env::var("NATIV64_KBM").as_deref() != Ok("0")) {
        Err(why) => {
            skipped("mousehook", why);
            skipped("menu_focus", why);
            skipped("map_input", why);
        }
        Ok(()) => {
            let camera = mousehook::install(base);
            let ready = camera.is_ok();
            done("mousehook", camera, QUIET);
            if ready {
                done("menu_focus", menuhook::install(base), QUIET);
                done("map_input", mapmouse::install(base), QUIET);
            } else {
                skipped("menu_focus", "camera hook refused");
                skipped("map_input", "camera hook refused");
            }
        }
    }
}

fn prompt_style() -> Option<crate::tables::prompts::Style> {
    use crate::tables::prompts::Style;
    match std::env::var("NATIV64_VKX_PROMPTS").as_deref() {
        Ok("keys") => Some(Style::KeyCaps),
        Ok("playstation") => Some(Style::PlayStation),
        // PlayStation prompts when a PlayStation pad is connected at start, stock otherwise.
        // Read once: the prompts do not follow a pad plugged in later.
        Ok("auto") => {
            static AUTO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let sony = *AUTO.get_or_init(|| {
                let sony = nativ64::gameinput::playstation::present();
                eprintln!(
                    "nativ64-title: button prompts auto: {}",
                    if sony { "a PlayStation pad is connected, PlayStation prompts" } else { "no PlayStation pad, stock prompts" }
                );
                sony
            });
            sony.then_some(Style::PlayStation)
        }
        _ => None,
    }
}

fn install_prompts(base: usize, reviewed: bool) {
    let Some(style) = prompt_style() else { return skipped("prompts", "not requested") };
    match input_gate(true, reviewed, true) {
        Err(why) => skipped("prompts", why),
        Ok(()) => done("prompts", prompts::install(base, table_key(), style), QUIET),
    }
}

// vkx never loads larp's settings file. Only an explicit request enables the camera.
fn vkx_mouse_requested() -> bool {
    std::env::var("NATIV64_VKX_MNK").as_deref() == Ok("1")
}

pub(crate) fn input_requested() -> bool {
    vkx_mouse_requested() || prompt_style().is_some() || nativ64::gameinput::pad_effects::requested()
        || nativ64::gameinput::haptics::requested() || cheats_on()
}

/// Whether the vkx provider has any of the shared sets to place: input, the game bug fixes,
/// a start weather, the grown atMemoryPool or the HDR calibration hold (both on by default), or
/// the launcher's one-run save key capture.
pub(crate) fn vkx_sets_requested() -> bool {
    input_requested() || titlefixes::requested() || weather_requested() || edit_requested() || at_pool::requested()
        || hdr_hold::requested() || save_keys::requested()
}

/// `NATIV64_EDIT_CASH` asks for a one-shot cash edit (the launcher's Saves page, Edit in game).
pub fn edit_requested() -> bool {
    hle::cheats::edit::requested()
}

/// Whether the hooks a save edit needs are in place.
fn edit_armed() -> Result<&'static str, String> {
    if hle::cheats::edit_money_usable() { Ok("cash edit armed (NATIV64_EDIT_CASH), once after a save has loaded") }
    else { Err("the money path or the script tick is unavailable".into()) }
}

/// `NATIV64_WEATHER` names a weather to start each world with (empty or `live`: none). A value
/// that is not a weather is logged once and asks for nothing.
pub fn weather_requested() -> bool {
    match hle::cheats::script::weather::start_setting(std::env::var("NATIV64_WEATHER").ok().as_deref()) {
        Ok(start) => start.is_some(),
        Err(why) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| eprintln!("nativ64-title: weather: {why}; the game's weather is left alone"));
            false
        }
    }
}

/// The renderer-independent input hooks run after vkx's own rules.
pub(crate) fn install_vkx_sets(p: &mut Patcher, check: Result<(), String>, reviewed: bool) {
    let mouse = vkx_mouse_requested();
    if let Err(why) = check {
        if cheats_on() { skipped("cheats", &why); }
        if mouse {
            for name in ["mousehook", "menu_focus", "map_input"] { skipped(name, &why); }
        }
        if nativ64::gameinput::pad_effects::requested() { skipped("pad-effects", &why); }
        if nativ64::gameinput::haptics::requested() { skipped("pad-haptics", &why); }
        if titlefixes::requested() { eprintln!("nativ64-title: title fixes not placed ({why})"); }
        if weather_requested() { skipped("weather", &why); }
        if edit_requested() { skipped("save-edit", &why); }
        if at_pool::requested() { skipped("at-pool", &why); }
        if hdr_hold::requested() { skipped("hdr-hold", &why); }
        if save_keys::requested() { skipped("save-keys", &why); eprintln!("nativ64-title: save keys: not captured: {why}"); }
        skipped("prompts", &why);
        return;
    }
    match at_pool::install(p, reviewed) {
        Ok(n) => eprintln!("nativ64-title: at-pool: the game's memory pool has {n} entries (the game's own: 20000)"),
        Err(why) => eprintln!("nativ64-title: at-pool: kept at the game's size ({why})"),
    }
    pad_effects(p, reviewed);
    match titlefixes::install(p, reviewed) {
        Ok((n, of)) => eprintln!("nativ64-title: title fixes placed: {n} of {of}"),
        Err(why) if titlefixes::requested() => eprintln!("nativ64-title: title fixes not placed ({why})"),
        Err(_) => {}
    }
    let base = p.base() as usize;
    // Gate on the bytes actually mapped, not a path or just the PE headers.
    let cheats = cheats_on();
    let weather = weather_requested();
    let edit = edit_requested();
    let mods = mods::loader();
    let digest = if (cheats || weather || edit || mods.is_some()) && reviewed { p.source().and_then(source_sha256) } else { None };
    loader::with_patcher(p, || {
        if hdr_hold::requested() {
            if reviewed { done("hdr-hold", hdr_hold::install(base), QUIET); }
            else { skipped("hdr-hold", "source PE SHA-256 does not match 1.0.2.1"); }
        }
        if save_keys::requested() {
            if reviewed {
                let outcome = save_keys::install(base);
                if let Err(why) = &outcome { eprintln!("nativ64-title: save keys: not captured: {why}"); }
                done("save-keys", outcome, QUIET);
            } else {
                skipped("save-keys", "source PE SHA-256 does not match 1.0.2.1");
                eprintln!("nativ64-title: save keys: not captured: this is not the reviewed game build");
            }
        }
        if mouse { install_mouse(base, reviewed, mouse); }
        install_prompts(base, reviewed);
        if cheats || weather || edit || mods.is_some() {
            if let Some(hash) = digest.filter(|d| *d == REVIEWED_SHA256) {
                vkx_cheats(table_key(), base, hash, cheats);
                if cheats {
                    let result = if hle::cheats::active() { Ok("single-player cheats on (the settings menu's Cheats page)") }
                                 else { Err("session or reader hook unavailable".into()) };
                    done("cheats", result, QUIET);
                }
                if weather && !cheats {
                    let result = if hle::cheats::script::weather_available() { Ok("start weather armed (NATIV64_WEATHER)") }
                                 else { Err("script tick or weather handlers unavailable".into()) };
                    done("weather", result, QUIET);
                } else if weather && !hle::cheats::script::weather_available() {
                    eprintln!("nativ64-title: start weather not armed: script tick or weather handlers unavailable");
                }
                if edit { done("save-edit", edit_armed(), QUIET); }
            } else {
                if cheats { skipped("cheats", "source SHA-256 mismatch"); }
                if weather { skipped("weather", "source SHA-256 mismatch"); }
                if edit { skipped("save-edit", "source SHA-256 mismatch"); }
                if mods.is_some() { skipped("mods", "source SHA-256 mismatch"); }
            }
        }
        // Last, so a mod's patch that meets one of ours is refused, not the other way round.
        if let Some(load) = mods && digest == Some(REVIEWED_SHA256) {
            if !hle::cheats::script::natives().is_some() {
                eprintln!("nativ64-title: mods: the script tick is not placed: mods load, but run no script code");
            }
            load(base);
        }
    });
}

/// The title's trigger effects and light bar to a DualSense ([`nativ64::gameinput::pad_effects`]).
/// And a wired DualSense's haptics and speaker ([`nativ64::gameinput::haptics`]).
fn pad_effects(p: &mut Patcher, range_source_matches: bool) {
    let effects = nativ64::gameinput::pad_effects::requested();
    let haptics = nativ64::gameinput::haptics::requested();
    if !range_source_matches {
        if effects { skipped("pad-effects", "source PE SHA-256 does not match 1.0.2.1"); }
        if haptics { skipped("pad-haptics", "source PE SHA-256 does not match 1.0.2.1"); }
        return;
    }
    if effects {
        match nativ64::gameinput::pad_effects::place(p) {
            Ok(what) => eprintln!("nativ64-title: hook set pad-effects: {what}"),
            Err(why) => skipped("pad-effects", &why),
        }
    }
    if haptics {
        match nativ64::gameinput::haptics::place(p) {
            Ok(what) => eprintln!("nativ64-title: hook set pad-haptics: {what}"),
            Err(why) => skipped("pad-haptics", &why),
        }
    }
}

// Called only after check_build accepts the mapped image. A request by itself never
// redirects input: the installer must first verify and change its own site.
fn input_gate(requested: bool, reviewed: bool, allowed: bool) -> Result<(), &'static str> {
    if !requested { return Err("not requested"); }
    if !allowed { return Err("NATIV64_KBM=0"); }
    if !reviewed { return Err("source PE SHA-256 does not match 1.0.2.1"); }
    Ok(())
}

/// SHA-256 of the file supplied to `Image::load`, not a reopened path or
/// relocated memory.
pub fn source_sha256(bytes: &[u8]) -> Option<[u8; 32]> {
    Some(nativ64::sha256::sha256(bytes))
}

pub const REVIEWED_SHA256: [u8; 32] = [
    0xe9, 0x50, 0x20, 0xb2, 0xfa, 0x4a, 0x72, 0x1d, 0xb3, 0xdf, 0x59, 0xfd, 0xec, 0xf7, 0x56, 0x21, 0x73, 0x0a, 0xc5, 0x59, 0xd8, 0x83, 0x52, 0x52, 0xf6, 0xc3, 0xb6, 0x58, 0xd5, 0xa0, 0x89, 0x93
];

/// `NATIV64_CHEATS=1`: the settings menu's Cheats page and its hook (`hle::cheats`). Off
/// otherwise.
pub fn cheats_on() -> bool {
    std::env::var("NATIV64_CHEATS").as_deref() == Ok("1")
}

/// Why a set placed nothing when the loader refused nothing: the set's own line above says.
const QUIET: &str = "nothing to place (see the set's own line above)";

/// The line of a set that was not run.
fn skipped(name: &str, why: &str) {
    loader::take_tally();
    eprintln!("nativ64-title: hook set {name}: not placed: {why}");
}

/// The line of a set that ran: what the loader placed for it since the last line. `outcome`
/// is the set's own answer (an `Ok` text is added to the line); `quiet` says why nothing was
/// placed when the loader refused nothing. A set placed in part says what was refused first.
fn done(name: &str, outcome: Result<&str, String>, quiet: &str) {
    let t = loader::take_tally();
    let placed = t.detours + t.replaced + t.patches;
    let refused = match &t.first_refusal {
        Some(e) => format!("{} refused, the first: {}", t.refused, e),
        None => String::new(),
    };
    if placed == 0 {
        let why = match (outcome, t.first_refusal) {
            (Err(why), _) => why,
            (Ok(_), Some(_)) => refused,
            (Ok(_), None) => quiet.to_owned(),
        };
        eprintln!("nativ64-title: hook set {name}: not placed: {why}");
        return;
    }
    let mut line = format!(
        "nativ64-title: hook set {name}: placed ({} detours, {} replaced, {} patches)",
        t.detours, t.replaced, t.patches
    );
    match outcome {
        Ok("") => {}
        Ok(more) => line += &format!(", {more}"),
        Err(why) => line += &format!("; {why}"),
    }
    if !refused.is_empty() {
        line += &format!("; {refused}");
    }
    eprintln!("{line}");
}
