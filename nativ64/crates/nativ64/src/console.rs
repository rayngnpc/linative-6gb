//! The console model a run tells the title, from `NATIV64_CONSOLE_MODE` alone (parsed once in
//! [`api_ms_win_core_registry`](crate::api_ms_win_core_registry)).
//!
//! The title learns the model from the registry value `ConsoleMode` (0x64 Series X, 0x60
//! Series S; missing, a PC). Everything else on this path that differs between the two models
//! asks [`current`]:
//! - XMem's title memory (`nativ64-gpu`'s `xmem`): the limits `XMemGetWorkingSetStatistics`
//!   reports and the most `XMemTransferMemory` hands back ([`Model::title_memory`]).
//! - The renderer of `NATIV64_D3D12=larp` (`nativ64-larp`), told the model before its
//!   first device; its DXGI adapter description reports that model's memory.
//!
//! Unset, the registry value stays missing and everything else is Series X, as before. A
//! number other than 0x60 is answered by the registry as given and is Series X elsewhere.
//!
//! The title memory figures are ours ([`Model::title_memory`]) unless
//! `NATIV64_CONSOLE_MEMORY=1`: then [`Model::budget`] gives the console's for the memory mode
//! the title's `MicrosoftGame.Config` asks for on that model ([`console_title_memory`]).
//!
//! Series X on both models: XG's tiling (the 32-pipe layout; the renderer reads textures with
//! the same one), the display modes, the system ids.

use crate::api_ms_win_core_registry::{self as registry, ConsoleMode, CONSOLE_MODE_VAR};

const MIB: usize = 1 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    SeriesX,
    SeriesS,
}

impl Model {
    pub const fn name(self) -> &'static str {
        match self {
            Model::SeriesX => "Series X",
            Model::SeriesS => "Series S",
        }
    }

    /// The title's memory in bytes, (GPU-optimal, standard). Series X: 13.5 GiB, 10 GiB of
    /// it GPU-optimal. Series S: one range of 7,776 MiB (the published figure for a title in
    /// console mode), counted as standard.
    pub const fn title_memory(self) -> (usize, usize) {
        match self {
            Model::SeriesX => (10_240 * MIB, 3_584 * MIB),
            Model::SeriesS => (0, 7_776 * MIB),
        }
    }
}

/// A title's memory mode on one console model, from its config.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryMode {
    Standard,
    Advanced,
}

impl MemoryMode {
    /// The mode a config value names: `Advanced` (any case), else standard (also when missing).
    pub fn from_config(value: Option<&str>) -> MemoryMode {
        if value.is_some_and(|v| v.trim().eq_ignore_ascii_case("advanced")) {
            MemoryMode::Advanced
        } else {
            MemoryMode::Standard
        }
    }
}

/// The console's title memory in bytes for `model` in `mode`, (GPU-optimal, standard):
/// Series X 10,208 MiB, all GPU-optimal, plus 3,104 MiB standard in the advanced mode
/// (13,312 MiB); Series S 7,904 + 94 MiB standard mode (7,998), 8,032 + 540 MiB advanced
/// (8,572).
pub const fn console_title_memory(model: Model, mode: MemoryMode) -> (usize, usize) {
    match (model, mode) {
        (Model::SeriesX, MemoryMode::Standard) => (10_208 * MIB, 0),
        (Model::SeriesX, MemoryMode::Advanced) => (10_208 * MIB, 3_104 * MIB),
        (Model::SeriesS, MemoryMode::Standard) => (7_904 * MIB, 94 * MIB),
        (Model::SeriesS, MemoryMode::Advanced) => (8_032 * MIB, 540 * MIB),
    }
}

/// The memory mode the title's config asks for on `model`.
pub fn config_memory_mode(model: Model, config: &crate::xgame::TitleConfig) -> MemoryMode {
    MemoryMode::from_config(match model {
        Model::SeriesX => config.series_x_memory.as_deref(),
        Model::SeriesS => config.series_s_memory.as_deref(),
    })
}

/// `NATIV64_CONSOLE_MEMORY=1`: the title memory XMem reports and hands back follows the
/// console's figures for the title's memory mode (read once).
fn console_memory_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NATIV64_CONSOLE_MEMORY").is_ok_and(|v| v.trim() == "1"))
}

impl Model {
    /// The title memory this run reports, (GPU-optimal, standard): [`Model::title_memory`], or
    /// with `NATIV64_CONSOLE_MEMORY=1` the console's for the title's memory mode. Before the
    /// title's image is known its config cannot be found (and must not be read then: it is
    /// read once), so until then the figures are ours.
    pub fn budget(self) -> (usize, usize) {
        if !console_memory_on() || crate::process::main_module().is_none() {
            return self.title_memory();
        }
        let mode = config_memory_mode(self, &crate::xgame::title_config());
        let (gpu_optimal, standard) = console_title_memory(self, mode);
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!(
                "nativ64: NATIV64_CONSOLE_MEMORY=1: XMem title memory is the console's for the \
                 title's {mode:?} memory mode on {}: {} MiB, {} MiB of it GPU-optimal",
                self.name(),
                (gpu_optimal + standard) / MIB,
                gpu_optimal / MIB
            );
        }
        (gpu_optimal, standard)
    }
}

/// The model for a `ConsoleMode` answer (`None`: unset).
pub fn model_for(console_mode: Option<u32>) -> Model {
    if console_mode == Some(registry::SERIES_S) {
        Model::SeriesS
    } else {
        Model::SeriesX
    }
}

/// This run's model.
pub fn current() -> Model {
    model_for(registry::console_mode().map(|m| m.value))
}

/// The lines for the start of a run: the model and every place that follows it, and a warning
/// for a number that is neither model's, followed by the thread affinity policy.
/// `renderer`: the D3D12 layer told the model, if any.
pub fn start_lines(mode: Option<&ConsoleMode>, renderer: Option<&str>) -> Vec<String> {
    let model = model_for(mode.map(|m| m.value));
    let switch = mode.map_or(format!("{CONSOLE_MODE_VAR} unset"), |m| {
        format!("{CONSOLE_MODE_VAR}={}", m.word)
    });
    let value = mode.map_or("missing (the title takes a PC)".to_string(), |m| {
        format!("{:#x}", m.value)
    });
    let (gpu_optimal, standard) = model.title_memory();
    let d3d12 = renderer.map_or("D3D12 layer nativ64-gpu's, which has no model".to_string(), |r| {
        format!("renderer ({r}) told {}", model.name())
    });
    let mut lines = vec![format!(
        "nativ64: console {} ({switch}): registry ConsoleMode {value}; XMem title memory {} MiB, \
         {} MiB of it GPU-optimal; {d3d12}",
        model.name(),
        (gpu_optimal + standard) / MIB,
        gpu_optimal / MIB,
    )];
    if console_memory_on() {
        lines.push(
            "nativ64: NATIV64_CONSOLE_MEMORY=1: XMem title memory follows the console's figures \
             for the memory mode the title's config names, once the title's image is loaded"
                .to_string(),
        );
    }
    if let Some(m) = mode.filter(|m| m.value != registry::SERIES_X && m.value != registry::SERIES_S) {
        lines.push(format!(
            "nativ64: warning: {CONSOLE_MODE_VAR}={} is neither {:#x} (Series X) nor {:#x} \
             (Series S): the registry answers {:#x}, everything else is told Series X",
            m.word,
            registry::SERIES_X,
            registry::SERIES_S,
            m.value
        ));
    }
    let affinity = if crate::handles::apply_title_affinity() {
        "nativ64: thread affinity: title requests applied (NATIV64_THREAD_AFFINITY=1)"
    } else {
        "nativ64: thread affinity: title requests recorded, not applied (NATIV64_THREAD_AFFINITY=1 applies them)"
    };
    lines.push(affinity.to_string());
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api_ms_win_core_registry::parse_console_mode;

    fn mode(word: &str) -> ConsoleMode {
        parse_console_mode(Some(word)).unwrap().unwrap()
    }

    #[test]
    fn only_the_series_s_value_is_series_s() {
        assert_eq!(model_for(None), Model::SeriesX);
        assert_eq!(model_for(Some(0x64)), Model::SeriesX);
        assert_eq!(model_for(Some(0x60)), Model::SeriesS);
        assert_eq!(model_for(Some(0x61)), Model::SeriesX);
        assert_eq!(model_for(Some(0)), Model::SeriesX);
        assert_eq!(model_for(Some(mode("series-s").value)), Model::SeriesS);
        assert_eq!(model_for(Some(mode("96").value)), Model::SeriesS);
        assert_eq!(model_for(Some(mode("series-x").value)), Model::SeriesX);
    }

    #[test]
    fn title_memory_per_model() {
        // the figures XMem reported before the switch existed
        assert_eq!(Model::SeriesX.title_memory(), (10 << 30, (13 << 30 | 1 << 29) - (10 << 30)));
        assert_eq!(Model::SeriesS.title_memory(), (0, 7_776 << 20));
    }

    #[test]
    fn console_figures_per_model_and_mode() {
        use MemoryMode::*;
        let total = |m, mode| {
            let (g, s) = console_title_memory(m, mode);
            (g + s) / MIB
        };
        assert_eq!(total(Model::SeriesX, Standard), 10_208);
        assert_eq!(total(Model::SeriesX, Advanced), 13_312);
        assert_eq!(total(Model::SeriesS, Standard), 7_998);
        assert_eq!(total(Model::SeriesS, Advanced), 8_572);
        assert_eq!(console_title_memory(Model::SeriesS, Advanced).0, 8_032 * MIB);
        assert_eq!(MemoryMode::from_config(Some("advanced ")), Advanced);
        assert_eq!(MemoryMode::from_config(Some("Standard")), Standard);
        assert_eq!(MemoryMode::from_config(None), Standard);
        let config = crate::xgame::TitleConfig {
            series_x_memory: Some("Advanced".into()),
            ..Default::default()
        };
        assert_eq!(config_memory_mode(Model::SeriesX, &config), Advanced);
        assert_eq!(config_memory_mode(Model::SeriesS, &config), Standard);
        // Unset (as in tests), the budget is ours.
        assert_eq!(Model::SeriesX.budget(), Model::SeriesX.title_memory());
    }

    #[test]
    fn the_start_line_names_every_place() {
        let affinity = if std::env::var("NATIV64_THREAD_AFFINITY").as_deref() == Ok("1") {
            "nativ64: thread affinity: title requests applied (NATIV64_THREAD_AFFINITY=1)"
        } else {
            "nativ64: thread affinity: title requests recorded, not applied (NATIV64_THREAD_AFFINITY=1 applies them)"
        };
        let unset = start_lines(None, Some("nativ64-larp"));
        assert_eq!(
            unset,
            ["nativ64: console Series X (NATIV64_CONSOLE_MODE unset): registry ConsoleMode \
              missing (the title takes a PC); XMem title memory 13824 MiB, 10240 MiB of it \
              GPU-optimal; renderer (nativ64-larp) told Series X", affinity]
        );
        let s = start_lines(Some(&mode("series-s")), Some("nativ64-larp"));
        assert_eq!(
            s,
            ["nativ64: console Series S (NATIV64_CONSOLE_MODE=series-s): registry ConsoleMode \
              0x60; XMem title memory 7776 MiB, 0 MiB of it GPU-optimal; renderer \
              (nativ64-larp) told Series S", affinity]
        );
        let x = start_lines(Some(&mode("series-x")), None);
        assert_eq!(x.len(), 2);
        assert!(x[0].starts_with("nativ64: console Series X (NATIV64_CONSOLE_MODE=series-x): registry ConsoleMode 0x64;"));
        assert!(x[0].ends_with("; D3D12 layer nativ64-gpu's, which has no model"));
        // another number: answered, Series X elsewhere, one warning
        let other = start_lines(Some(&mode("0x61")), Some("nativ64-larp"));
        assert_eq!(other.len(), 3);
        assert!(other[0].contains("console Series X (NATIV64_CONSOLE_MODE=0x61): registry ConsoleMode 0x61;"));
        assert!(other[1].starts_with("nativ64: warning: NATIV64_CONSOLE_MODE=0x61 is neither 0x64"));
        assert_eq!(start_lines(Some(&mode("100")), None).len(), 2);
    }
}
