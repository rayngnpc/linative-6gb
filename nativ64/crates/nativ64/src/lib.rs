//! nativ64: Windows host APIs (kernel32, api-ms-win-core-*, ...) reimplemented natively
//! on Linux, independent of the compatibility layer that loads the game.

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
compile_error!("nativ64 supports Linux x86_64 only");

#[macro_use]
mod registry;

mod desktop_messages;
pub mod acphal;
pub mod api_ms_win_core_com;
pub mod api_ms_win_core_debug;
pub mod api_ms_win_core_errorhandling;
pub mod api_ms_win_core_fibers;
pub mod api_ms_win_core_file;
pub mod api_ms_win_core_file_extra;
pub mod api_ms_win_core_handle;
pub mod api_ms_win_core_interlocked;
pub mod api_ms_win_core_libraryloader;
pub mod api_ms_win_core_localization;
pub mod api_ms_win_core_memory;
pub mod api_ms_win_core_processenvironment;
pub mod api_ms_win_core_processthreads;
pub mod api_ms_win_core_profile;
pub mod api_ms_win_core_psm_appnotify;
pub mod api_ms_win_core_registry;
pub mod api_ms_win_core_rtlsupport;
pub mod api_ms_win_core_string;
pub mod api_ms_win_core_synch;
pub mod api_ms_win_core_sysinfo;
pub mod api_ms_win_core_threadpool;
pub mod api_ms_win_core_timezone;
pub mod api_ms_win_core_util;
pub mod api_ms_win_crt_convert;
pub mod api_ms_win_crt_environment;
pub mod api_ms_win_crt_filesystem;
pub mod api_ms_win_crt_heap;
pub mod api_ms_win_crt_locale;
pub mod api_ms_win_crt_math;
pub mod api_ms_win_crt_runtime;
pub mod api_ms_win_crt_stdio;
pub mod api_ms_win_crt_string;
pub mod api_ms_win_crt_time;
pub mod api_ms_win_crt_utility;
pub mod api_ms_win_eventing_provider;
pub mod audio_out;
pub mod ext_ms_win_rtcore_ntuser_message;
pub mod ext_ms_win_rtcore_ntuser_message_ansi;
pub mod ext_ms_win_rtcore_ntuser_window;
pub mod ext_ms_win_rtcore_ntuser_window_ansi;

pub mod bcrypt;
pub mod before_exit;
pub mod chad;
pub mod com;
pub mod console;
mod filetime;
pub mod gameinput;
pub mod handles;
pub mod image_patch;
pub mod import_hook;
mod hostlib;
pub mod kernel_write;
pub mod mmdevapi;
pub mod msvcp140;
mod opus;
pub mod paths;
pub mod printf;
pub mod process;
mod pulse;
mod scanf;
pub mod seh;
pub mod sha256;
pub mod shape_xma;
mod slots;
pub mod vcruntime140;
pub mod windowing;
pub mod ws2_32;
pub mod xapu;
pub mod xasync;
pub mod xgame;
pub mod xgameruntime;
pub mod xgamesave;
pub mod xappcapture;
pub mod xdisplay;
pub mod xpls;
pub mod xstore;
pub mod xuser;

pub use api_ms_win_crt_runtime::{nativ64_set_command_line, set_command_line};
pub use registry::{lookup, lookup_ordinal, nativ64_lookup, normalize_module, Export, Status};

/// One table per Windows module file. Add a new module file here.
pub static TABLES: &[&[Export]] = &[
    desktop_messages::format::EXPORTS,
    desktop_messages::heap::EXPORTS,
    acphal::EXPORTS,
    api_ms_win_core_com::EXPORTS,
    api_ms_win_core_debug::EXPORTS,
    api_ms_win_core_errorhandling::EXPORTS,
    api_ms_win_core_errorhandling::ASM_EXPORTS,
    api_ms_win_core_fibers::EXPORTS,
    api_ms_win_core_file::EXPORTS,
    api_ms_win_core_file_extra::EXPORTS,
    api_ms_win_core_handle::EXPORTS,
    api_ms_win_core_interlocked::EXPORTS,
    api_ms_win_core_libraryloader::EXPORTS,
    api_ms_win_core_localization::EXPORTS,
    api_ms_win_core_memory::EXPORTS,
    api_ms_win_core_registry::EXPORTS,
    api_ms_win_core_rtlsupport::EXPORTS,
    api_ms_win_core_rtlsupport::ASM_EXPORTS,
    api_ms_win_core_string::EXPORTS,
    api_ms_win_core_processenvironment::EXPORTS,
    api_ms_win_core_processthreads::EXPORTS,
    api_ms_win_core_processthreads::ALIASES,
    api_ms_win_core_profile::EXPORTS,
    api_ms_win_core_psm_appnotify::EXPORTS,
    api_ms_win_core_synch::EXPORTS,
    api_ms_win_core_sysinfo::EXPORTS,
    api_ms_win_core_threadpool::EXPORTS,
    api_ms_win_core_timezone::EXPORTS,
    api_ms_win_core_util::EXPORTS,
    api_ms_win_crt_convert::EXPORTS,
    api_ms_win_crt_environment::EXPORTS,
    api_ms_win_crt_filesystem::EXPORTS,
    api_ms_win_crt_heap::EXPORTS,
    api_ms_win_crt_locale::EXPORTS,
    api_ms_win_crt_math::EXPORTS,
    api_ms_win_crt_runtime::EXPORTS,
    api_ms_win_crt_stdio::EXPORTS,
    api_ms_win_crt_string::EXPORTS,
    api_ms_win_crt_time::EXPORTS,
    api_ms_win_crt_utility::EXPORTS,
    api_ms_win_eventing_provider::EXPORTS,
    ext_ms_win_rtcore_ntuser_message::EXPORTS,
    ext_ms_win_rtcore_ntuser_message_ansi::EXPORTS,
    ext_ms_win_rtcore_ntuser_window::EXPORTS,
    ext_ms_win_rtcore_ntuser_window_ansi::EXPORTS,
    bcrypt::EXPORTS,
    chad::EXPORTS,
    gameinput::EXPORTS,
    msvcp140::EXPORTS,
    vcruntime140::EXPORTS,
    ws2_32::EXPORTS,
    xapu::EXPORTS,
    xgameruntime::EXPORTS,
];

/// Every registered export (each function appears once per module name it is known under).
pub fn exports() -> impl Iterator<Item = &'static Export> {
    TABLES.iter().flat_map(|t| t.iter())
}

/// This program's path. The AppImage starts nativ64-run through its own glibc loader, so
/// `/proc/self/exe` (`std::env::current_exe`) names the loader there; its start script sets
/// `NATIV64_SELF_EXE` to the runner's place in the release. An absolute `NATIV64_SELF_EXE` wins.
pub fn self_exe() -> Option<std::path::PathBuf> {
    self_exe_with(std::env::var_os("NATIV64_SELF_EXE"))
}

fn self_exe_with(var: Option<std::ffi::OsString>) -> Option<std::path::PathBuf> {
    match var.map(std::path::PathBuf::from) {
        Some(p) if p.is_absolute() => Some(p),
        _ => std::env::current_exe().ok(),
    }
}

#[cfg(test)]
mod self_exe_tests {
    use super::self_exe_with;
    use std::path::Path;

    #[test]
    fn an_absolute_setting_names_the_runner_and_anything_else_is_ignored() {
        let own = std::env::current_exe().ok();
        let set = self_exe_with(Some("/opt/x/nativ64-run".into()));
        assert_eq!(set.as_deref(), Some(Path::new("/opt/x/nativ64-run")));
        assert_eq!(self_exe_with(Some("relative/nativ64-run".into())), own);
        assert_eq!(self_exe_with(Some("".into())), own);
        assert_eq!(self_exe_with(None), own);
    }
}
