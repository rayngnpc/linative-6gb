use nativ64_loader::{Image, LoadOptions};
use std::process::ExitCode;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WindowChoice {
    Headless,
    Wayland,
    X11,
}

// WAYLAND_SOCKET alone has never opted a direct run into Wayland. Explicit
// Wayland still delegates to connect_to_env, including its inherited-fd support.
fn window_candidates(
    legacy_headless: bool,
    backend: Option<&str>,
    wayland_display: bool,
    x_display: bool,
    require_graphical: bool,
) -> Result<Vec<WindowChoice>, String> {
    use WindowChoice::*;
    if legacy_headless {
        return Ok(vec![Headless]);
    }
    match backend.unwrap_or("auto") {
        "headless" => Ok(vec![Headless]),
        "wayland" => Ok(vec![Wayland]),
        "x11" => Ok(vec![X11]),
        "auto" => Ok(wayland_display
            .then_some(Wayland)
            .into_iter()
            .chain(x_display.then_some(X11))
            .chain((!require_graphical).then_some(Headless))
            .collect()),
        other => Err(format!(
            "invalid NATIV64_WINDOW_BACKEND={other:?}; expected auto, wayland, x11 or headless"
        )),
    }
}

// Only the selected connection escapes this function. Installation, window
// creation and surface export are downstream; none can trigger another probe.
fn select_window<T>(
    candidates: &[WindowChoice],
    mut wayland: impl FnMut() -> Result<T, String>,
    mut x11: impl FnMut() -> Result<T, String>,
    mut failed: impl FnMut(WindowChoice, String),
) -> Result<(WindowChoice, Option<T>), String> {
    use WindowChoice::*;
    for &candidate in candidates {
        let result = match candidate {
            Headless => return Ok((Headless, None)),
            Wayland => wayland(),
            X11 => x11(),
        };
        match result {
            Ok(connection) => return Ok((candidate, Some(connection))),
            Err(reason) => failed(candidate, reason),
        }
    }
    Err("no usable graphical backend; check WAYLAND_DISPLAY or DISPLAY, or explicitly select headless".into())
}

fn install_window_backend() -> Result<(), String> {
    use nativ64::windowing::{set_backend, WindowBackend};
    let nonempty = |var| std::env::var_os(var).is_some_and(|s| !s.is_empty());
    let backend = std::env::var_os("NATIV64_WINDOW_BACKEND");
    let candidates = window_candidates(
        std::env::var("NATIV64_WINDOW").as_deref() == Ok("headless"),
        backend.as_deref().map(|s| s.to_string_lossy()).as_deref(),
        nonempty("WAYLAND_DISPLAY"),
        nonempty("DISPLAY"),
        // Play scripts set this on the actual run; title import checks skip selection.
        std::env::var("NATIV64_REQUIRE_GRAPHICAL").as_deref() == Ok("1"),
    )?;
    let (choice, backend) = select_window::<Box<dyn WindowBackend>>(
        &candidates,
        || {
            Ok(Box::new(
                nativ64_gpu::wsi::wayland::WaylandBackend::new().map_err(|e| e.to_string())?,
            ))
        },
        || {
            Ok(Box::new(
                nativ64_gpu::wsi::x11::X11Backend::new().map_err(|e| e.to_string())?,
            ))
        },
        |candidate, reason| eprintln!("nativ64-run: {candidate:?} backend failed: {reason}"),
    )?;
    if let Some(b) = backend {
        set_backend(b);
    }
    eprintln!("nativ64-run: selected window backend: {choice:?}");
    Ok(())
}

fn start_window_backend() -> ExitCode {
    match install_window_backend() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("nativ64-run: {e}");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    // The process's name, which the launcher finds the runner by (its Stop, the single-run check, the hang
    // watcher). Under the AppImage the runner starts through the bundled loader, so the kernel names it
    // `ld-linux-x86-64` unless the runner names itself.
    set_process_name();
    allow_hang_watcher();
    // Before any file is opened: the texture store, the driver and the game hold many files at once.
    // Its line waits for a run: the one-line answers below stay one line.
    let file_limit = raise_open_file_limit();
    // Before any thread: a VISE folder's library must not start itself when the runner opens it.
    nativ64_loader::mods::prepare();
    let args: Vec<String> = std::env::args().skip(1).collect();
    // The engines this runner can start (the launcher asks before offering vkx): one line.
    if args == ["--check", "--engines"] || args == ["--engines"] {
        println!("engines: vkx");
        if nativ64_vkx::has_amd_fg() { println!("vkx amd-fg: available"); }
        // Where a vkx run would take DLSS 5's nvngx_dlssnr.dll from with no file set: the
        // launcher shows it (one search, the runner's).
        {
            let exe = nativ64::self_exe();
            let get = |k: &str| std::env::var(k).ok();
            if nativ64_vkx::settings::xess_path(exe.as_deref(), &get).is_some_and(|p| nativ64_loader::sdk::intel::verified(&p)) {
                println!("vkx xess: available");
            }
            if nativ64_vkx::settings::xefg_dir(exe.as_deref(), &get).is_some_and(|p| nativ64_loader::sdk::verified_xefg(&p)) {
                println!("vkx xefg: available");
            }
            if nativ64_loader::sdk::anr::available(&get) { println!("vkx anr: available"); }
            if nativ64_vkx::abi_version().1 >= 36 && nativ64_vkx::settings::radeon_fg_path(&get).is_some() {
                println!("vkx radeon-fg: files");
            }
            if nativ64_vkx::settings::d4r_path(&get).is_some() { println!("vkx d4r: files"); }
            match nativ64_vkx::trust::dlssnr_path(None, exe.as_deref(), get) {
                Some(p) => println!("vkx dlss-nr: {}", p.display()),
                None => println!(
                    "vkx dlss-nr: none ({})",
                    nativ64_vkx::trust::dlssnr_candidates(exe.as_deref(), get)
                        .iter()
                        .map(|p| p.display().to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            }
        }
        return ExitCode::SUCCESS;
    }
    // The shader translator this runner carries (one line, "xlat-<version>-<digest>", the digest
    // followed by the code patch table's when there is one): the launcher
    // compares it with the one the last Prepare recorded. No device, no title.
    if args == ["--check", "--translator-fingerprint"] {
        if let Some(fp) = nativ64_vkx::translator_fingerprint() {
            println!("{fp}");
            return ExitCode::SUCCESS;
        }
        eprintln!("nativ64-run: this runner has no vkx translator fingerprint");
        return ExitCode::FAILURE;
    }
    // The hardware report for the card a run would use (NATIV64_GPU, else the first discrete GPU):
    // the launcher's Hardware page. A temporary Vulkan device, no window, no title.
    if args == ["--check", "--hardware"] {
        let gpu = std::env::var("NATIV64_GPU").ok().filter(|v| !v.trim().is_empty());
        return match nativ64_vkx::hardware_report(gpu.as_deref()) {
            Ok(text) => {
                print!("{text}");
                ExitCode::SUCCESS
            }
            Err(why) => {
                eprintln!("nativ64-run: {why}");
                ExitCode::FAILURE
            }
        };
    }
    // The save file's tag from the title's own signer: no title start (nativ64_loader::save_tag).
    if args.len() >= 2 && args[0] == "--check" && (args[1] == "--save-tag" || args[1] == "--save-tag-self-test") {
        // Nothing of vkx is started for it; the loader would refuse to map without its memory.
        std::env::remove_var("NATIV64_D3D12");
        return ExitCode::from(nativ64_loader::save_tag::cli(&args[1], &args[2..]));
    }
    // The card policy's rules for a GPU name (card_policy.txt): no device, no title.
    if args.len() == 3 && args[0] == "--check" && args[1] == "--card-policy" {
        for line in nativ64_vkx::card_policy::report(&args[2]) {
            println!("{line}");
        }
        return ExitCode::SUCCESS;
    }
    if args == ["--check", "--build-features"] {
        #[cfg(feature = "owner-durables")]
        println!("owner-durables");
        return ExitCode::SUCCESS;
    }
    // Standalone connection diagnostic: never load a title. Play scripts do
    // not call this; they require graphics on the real execution instead.
    if args == ["--check", "--window-backend"] {
        return start_window_backend();
    }
    // The launcher includes --check so an older binary cannot start a title.
    if args.starts_with(&["--check".into(), "--convert-larp-saves".into()])
        || args.starts_with(&["--check".into(), "--export-larp-saves".into()])
    {
        use nativ64::xgamesave::larp_import::{convert_args, export_args};
        let convert = if args[1] == "--export-larp-saves" {
            export_args
        } else {
            convert_args
        };
        return match convert(&args[2..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("save conversion: {e}");
                ExitCode::FAILURE
            }
        };
    }
    if args.iter().any(|a| a == "--list-pads") {
        println!("{}", nativ64::gameinput::list_pads(args.iter().any(|a| a == "--picker")));
        return ExitCode::SUCCESS;
    }
    // vkx is the only engine: NATIV64_D3D12 unset or `vkx`. Set from here on, so that everything
    // that asks (the loader, nativ64's audio buffer) sees vkx.
    match std::env::var_os("NATIV64_D3D12") {
        None => std::env::set_var("NATIV64_D3D12", "vkx"),
        Some(v) if v == "vkx" => {}
        Some(v) if v == "larp" => {
            eprintln!("nativ64-run: larp was removed, vkx is the only engine: unset NATIV64_D3D12");
            return ExitCode::from(64);
        }
        Some(v) => {
            eprintln!("nativ64-run: NATIV64_D3D12={v:?} is not an engine; vkx is the only one: unset it");
            return ExitCode::from(64);
        }
    }
    for line in file_limit {
        eprintln!("{line}");
    }
    // Profiles from before vkx was the only engine: their LARP_* variables are not read any more
    // (the launcher converts them). Names only: a value can be a path.
    let retired = nativ64_title::retired_larp_vars();
    if !retired.is_empty() {
        eprintln!(
            "nativ64-run: ignoring {} (LARP_* variables are no longer read; the launcher converts saved profiles to NATIV64_VKX_*)",
            retired.join(", ")
        );
    }
    // vkx's performance profile (from King Crimson): its GFX_* variables, read by vkx at start,
    // set before any thread starts; a variable the environment already has is kept.
    {
        let (vars, notes) = nativ64_vkx::settings::gfx_profile(&|k: &str| std::env::var(k).ok());
        for (k, v) in vars {
            if std::env::var_os(k).is_none() {
                std::env::set_var(k, v);
            }
        }
        for n in notes {
            eprintln!("nativ64: {n}");
        }
    }
    // The card policy rules this run applies (fixed values, Auto defaults), one line each.
    for line in &vkx_settings().card_policy {
        eprintln!("nativ64: {line}");
    }
    // First, before anything maps memory: vkx's memory manager claims its windows.
    if let Err(code) = vkx_preinit() {
        return code;
    }
    // `--prepare`: the shared port's prebuild fills vkx's pipeline store from the game's shipped
    // pipeline list (nativ64_vkx::prebuild), after the memory manager is up.
    if args.first().map(String::as_str) == Some("--prepare") {
        return ExitCode::from(nativ64_vkx::prebuild::run(&args[1..], vkx_settings()));
    }
    let check = args.iter().any(|a| a == "--check");
    let all = args.iter().any(|a| a == "--all");
    let trace_imports = args.iter().any(|a| a == "--trace-imports");
    let mut timeout = 20u32;
    let mut path = None;
    let mut data_dirs: Vec<std::path::PathBuf> = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == "--data" {
            match it.next() {
                Some(v) => data_dirs.push(v.into()),
                None => {
                    eprintln!("nativ64-run: --data needs a directory");
                    return ExitCode::from(64);
                }
            }
            continue;
        }
        if a == "--timeout" {
            match it.next().and_then(|v| v.parse().ok()) {
                Some(v) => timeout = v,
                None => {
                    eprintln!("nativ64-run: --timeout needs a number of seconds");
                    return ExitCode::from(64);
                }
            }
        } else if !a.starts_with("--") {
            path = Some(a);
        }
    }
    let Some(path) = path else {
        eprintln!(
            "usage: nativ64-run --list-pads\n       nativ64-run --check --window-backend\n       nativ64-run [--check [--all]] [--timeout SECONDS] [--trace-imports] [--data DIR]... <exe>"
        );
        return ExitCode::from(64);
    };
    // The registry's console switch is read once, here, so a mistyped value stops the run.
    if let Err(e) = nativ64::api_ms_win_core_registry::console_mode_switch() {
        eprintln!("nativ64-run: {e}");
        return ExitCode::from(64);
    }
    eprintln!(
        "nativ64: renderer vkx ({}); XMem by vkx's memory manager",
        nativ64_vkx::build_info()
    );
    let data = match std::fs::read(path) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("nativ64-run: {path}: {e}");
            return ExitCode::from(1);
        }
    };
    nativ64::paths::set_extra_package_dirs(data_dirs);
    // DLL search list: the exe's directory first, then the extra package directories.
    let mut search_dirs = vec![std::fs::canonicalize(path)
        .ok()
        .and_then(|p| p.parent().map(std::path::Path::to_path_buf))
        .unwrap_or_else(|| ".".into())];
    search_dirs.extend(nativ64::paths::extra_package_dirs());
    let native_modules = std::env::var("NATIV64_NATIVE_MODULES")
        .map(|v| {
            v.split(',')
                .map(|m| m.trim().to_string())
                .filter(|m| !m.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let _pad_session = (!check).then(nativ64::gameinput::init_host_pad);
    // Mods built for the PengVIn interface (Villain Wear): loaded while the image loads.
    if !check {
        mod_host::prepare();
    }
    let img = match Image::load(
        &data,
        &LoadOptions {
            trace_imports,
            search_dirs,
            native_modules,
            // Hash the same source PE we map, before relocation or any provider writes. vkx
            // places its own observation rules.
            patches: vkx_patches(&data),
            imports: vkx_import_hook(),
            ..LoadOptions::default()
        },
    ) {
        Ok(i) => i,
        Err(e) => {
            eprintln!("nativ64-run: {path}: {e}");
            return ExitCode::from(1);
        }
    };
    drop(data);
    if !check {
        return vkx_run(&img, path, timeout);
    }
    let unresolved: Vec<_> = img.unresolved().collect();
    println!(
        "image base:   {:#x} (preferred {:#x})",
        img.base(),
        img.preferred_base
    );
    println!("entry point:  {:#x}", img.entry_point());
    println!("sections:     {}", img.section_count);
    println!(
        "imports:      {} total, {} resolved, {} unresolved",
        img.imports.len(),
        img.imports.len() - unresolved.len(),
        unresolved.len()
    );
    for i in unresolved.iter().take(if all { usize::MAX } else { 20 }) {
        println!("  unresolved: {}", i.display());
    }
    println!("package DLLs: {}", img.dlls().len());
    for d in img.dlls() {
        println!(
            "  {} at {:#x} ({}), {} imports, {} unresolved",
            d.name(),
            d.base(),
            d.path(),
            d.imports.len(),
            d.unresolved().count()
        );
    }
    // Unresolved imports per module, for the main image and each DLL.
    for (owner, im) in
        std::iter::once(("exe", &img)).chain(img.dlls().iter().map(|d| (d.name(), d)))
    {
        let mut per: std::collections::BTreeMap<&str, usize> = Default::default();
        for i in im.unresolved() {
            *per.entry(i.module.as_str()).or_default() += 1;
        }
        for (m, n) in per {
            println!("  unresolved in {owner}: {m}: {n}");
        }
    }
    vkx_check_report(&img);
    ExitCode::SUCCESS
}

/// The groups of vkx's observation rules placed so far (vkx phase 4: stream, then memory, then
/// graphics).
const VKX_RULE_GROUPS: &str = "stream,memory,graphics,timing";

/// Apply vkx's rules before the shared camera, menu, map, DualSense and prompt hooks.
fn vkx_patches(source_pe: &[u8]) -> Option<nativ64_loader::patch::Provider> {
    let vkx = nativ64_vkx::patches::provider(VKX_RULE_GROUPS, vkx_settings().switches());
    let shared_sets = nativ64_title::vkx_provider(source_pe);
    let zoom = vkx_settings().minimap_zoom;
    let effects = vkx_settings().disabled_effects;
    let reticle = vkx_settings().hud_edges.then_some(vkx_settings().display).flatten();
    Some(nativ64_loader::patch::Provider::new(move |patcher| {
        (vkx.0)(patcher);
        if let Some(sets) = &shared_sets { (sets.0)(patcher); }
        if zoom != 5 {
            match nativ64_vkx::minimap::install(patcher, &nativ64_title::hooks::REVIEWED_SHA256, zoom) {
                Ok(()) => eprintln!("vkx minimap: level {zoom}"),
                Err(why) => eprintln!("vkx minimap: unchanged: {why}"),
            }
        }
        if let Some(display) = reticle {
            match nativ64_vkx::map_reticle::install(patcher, &nativ64_title::hooks::REVIEWED_SHA256, display) {
                Ok(margin) => eprintln!("vkx map reticle: stage margin {margin} px"),
                Err(why) => eprintln!("vkx map reticle: unchanged: {why}"),
            }
        }
        if effects != Default::default() {
            match effects.install(patcher, &nativ64_title::hooks::REVIEWED_SHA256) {
                Ok(()) => eprintln!("vkx effects: disabled vignette={} depth_of_field={} heat_haze={}",
                    effects.vignette, effects.depth_of_field, effects.heat_haze),
                Err(why) => eprintln!("vkx effects: unchanged: {why}"),
            }
        }
    }))
}

/// Frame or packet capture under vkx (`NATIV64_VKX_CAPTURE=on`): a new folder under nativ64's state
/// folder, named in the log, and the display's centre as the watched pixel.
fn vkx_capture_frames() -> Option<(std::path::PathBuf, Option<String>)> {
    let s = vkx_settings();
    if !s.capture {
        return None;
    }
    let state = std::env::var_os("XDG_STATE_HOME")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".local/state")))?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let parent = state.join("nativ64/vkx-captures");
    let dir = parent.join(format!("{stamp}-{}", std::process::id()));
    use std::os::unix::fs::DirBuilderExt;
    if let Err(e) = std::fs::create_dir_all(&parent).and_then(|_| std::fs::DirBuilder::new().mode(0o700).create(&dir)) {
        eprintln!("nativ64-vkx: no frame capture: {}: {e}", dir.display());
        return None;
    }
    let watch = s.capture_watch();
    eprintln!("nativ64-vkx: capture {} into {}", s.capture_summary(), dir.display());
    Some((dir, watch))
}

/// A vkx run's settings: the launcher's, from the environment it composed (nativ64-vkx
/// `settings`); vkx's own `GFX_*` environment is not read.
fn vkx_settings() -> &'static nativ64_vkx::settings::Settings {
    static S: std::sync::OnceLock<nativ64_vkx::settings::Settings> = std::sync::OnceLock::new();
    S.get_or_init(|| {
        let exe = nativ64::self_exe();
        nativ64_vkx::settings::from_env_at(|k| std::env::var(k).ok(), exe.as_deref())
    })
}

fn vkx_import_hook() -> Option<nativ64::import_hook::Hook> {
    Some(nativ64_vkx::patches::import_hook(vkx_settings().switches()))
}

/// `NATIV64_D3D12=vkx`, first thing in `main`: vkx's memory manager starts (claiming its
/// address windows) before the loader, nativ64-gpu or anything else maps memory. The title
/// budget is `NATIV64_VKX_TITLE_BUDGET` ("auto", "stock" or MiB; default "auto").
fn vkx_preinit() -> Result<(), ExitCode> {
    let budget = std::env::var("NATIV64_VKX_TITLE_BUDGET").unwrap_or_else(|_| "auto".into());
    let config = nativ64_vkx::memory::Config {
        title_budget: budget,
        trace_vm: false,
    };
    nativ64_loader::vkx::select(&config).map_err(|e| {
        eprintln!("nativ64-run: {e}");
        ExitCode::from(70)
    })
}

/// A title run on vkx: its own SDL3 window and device instead of nativ64-gpu's window backend.
/// larp. Refused when vkx's observation rules are not all placed (below).
fn vkx_run(img: &Image, path: &str, timeout: u32) -> ExitCode {
    // A rule refused by its host function, or a pair placed half: the title must not run (their
    // host stops with exit code 2).
    if let Some(why) = nativ64_vkx::patches::refusal() {
        eprintln!("nativ64-run: vkx observation rules: {why}");
        return ExitCode::from(2);
    }
    let full = std::fs::canonicalize(path)
        .map_or_else(|_| path.to_string(), |p| p.to_string_lossy().into_owned());
    #[cfg(feature = "owner-durables")]
    nativ64::xstore::init_durables();
    nativ64::process::set_main_module(img.base() as usize, &full);
    nativ64::api_ms_win_core_sysinfo::log_cpu_topology();
    nativ64_loader::fault::install(img.base(), img.size());
    for d in img.dlls() {
        nativ64_loader::fault::register_dll(d.name(), d.base(), d.size());
    }
    nativ64_loader::fault::set_timeout(timeout);
    let anr_worker = if vkx_settings().anr_generated != 0 {
        match nativ64_loader::sdk::anr::configure() {
            Ok(worker) => Some(worker),
            Err(why) => {
                eprintln!("vkx: cannot enable ANR FG: {why}");
                return ExitCode::from(2);
            }
        }
    } else { None };
    if let Some(dir) = &vkx_settings().xefg {
        if let Err(why) = nativ64_loader::sdk::configure_xefg(dir) {
            eprintln!("vkx: cannot enable XeFG: {why}");
            return ExitCode::from(2);
        }
    }
    if vkx_settings().fsr.version == 5 {
        let result = vkx_settings().fsr.library.as_deref().ok_or_else(|| "missing XeSS DLL".to_string())
            .and_then(|path| nativ64_loader::sdk::intel::configure_for_package(path, img));
        if let Err(why) = result {
            eprintln!("vkx: XeSS disabled: {why}. Using FSR 3.1.");
        }
    }
    // The sound for nativ64's audio: the XMA decoder (music and most effects) and the DSP's
    // convolutions (TVs, phone calls, reverb).
    nativ64_title::xma::install();
    nativ64_title::dsp::install();
    // After nativ64's fault handlers: the renderer's go on top and chain to them.
    let set_event = nativ64::lookup("kernel32.dll", "SetEvent").map(|e| {
        // SAFETY: nativ64's kernel32 SetEvent is an `extern "win64" fn(handle) -> BOOL`.
        unsafe { std::mem::transmute::<*const (), nativ64_vkx::device::SetEvent>(e.addr) }
    });
    // vkx's pipeline caches: built pipelines come back at the next start instead of being built
    // again (the shared port's own folder; NATIV64_VKX_PIPELINE_CACHE).
    let pipeline_cache = vkx_settings().pipeline_cache.as_deref().and_then(|dir| {
        match nativ64_vkx::device::claim_pipeline_cache(dir) {
            Ok((file, held)) => {
                eprintln!("nativ64-vkx: pipeline cache {} ({held})", dir.display());
                Some(file)
            }
            Err(e) => {
                eprintln!("nativ64-vkx: no pipeline cache for this run: {e}");
                None
            }
        }
    });
    if vkx_settings().pipeline_cache.is_none() {
        eprintln!("nativ64-vkx: no pipeline cache for this run (NATIV64_VKX_PIPELINE_CACHE=off)");
    }
    // The graphics descriptions the run builds, kept beside the store for the prepare's states
    // (the shared port keeps them in every run): only with the store this run claimed, under the
    // executable's identity.
    let capture = pipeline_cache.as_ref().and(vkx_settings().pipeline_cache.as_deref()).and_then(|dir| {
        let tag = nativ64_vkx::prebuild::capture_tag(std::path::Path::new(&full))?;
        Some((nativ64_vkx::prebuild::capture_file(dir), tag))
    });
    let device = nativ64_vkx::device::Config {
        window: nativ64_vkx::device::Window::Visible,
        pipeline_cache,
        title: std::env::var("NATIV64_WINDOW_TITLE").unwrap_or_else(|_| "nativ64".into()),
        set_event,
        // One owner: the launcher's settings (vkx_settings); vkx's GFX_* environment stays unread.
        read_env: false,
        fullscreen: vkx_settings().fullscreen,
        width: vkx_settings().width,
        height: vkx_settings().height,
        dlss: vkx_settings().dlss.clone(),
        fsr: vkx_settings().fsr.clone(),
        anti_lag: vkx_settings().anti_lag,
        motion_fg: vkx_settings().motion_fg,
        anr_worker,
        anr_generated: vkx_settings().anr_generated,
        amd_fg: vkx_settings().amd_fg,
        intel_fg: vkx_settings().xefg.is_some(),
        radeon_fg_dir: vkx_settings().radeon_fg_dir.clone(),
        hud: vkx_settings().hud,
        capture,
        // The launcher's themed icon as a PNG (larp's window names it to the compositor instead).
        icon: std::env::var_os("NATIV64_WINDOW_ICON_PNG")
            .filter(|p| !p.is_empty())
            .map(std::path::PathBuf::from),
        hdr: vkx_settings().hdr,
        vsync: vkx_settings().vsync,
        output: vkx_settings().output.clone(),
        capture_frames: vkx_capture_frames(),
        diagnostics: vkx_settings().diagnostics,
        reflex: vkx_settings().reflex,
        rt_pool_lookback: vkx_settings().rt_pool_lookback,
        rt_pool_isolate: vkx_settings().rt_pool_isolate,
        profile_lazy: vkx_settings().profile_lazy,
        no_batch_shader: vkx_settings().no_batch_shader,
        nvperf: vkx_settings().nvperf.clone(),
        nvperf_metrics: vkx_settings().nvperf_metrics.clone(),
        fg_pacing: vkx_settings().fg_pacing,
        // The window's keyboard, mouse, focus and close go through nativ64's own input path.
        input: true,
        ..vkx_settings().device_base()
    };
    if let Err(e) = nativ64_vkx::device::start(&device) {
        eprintln!("nativ64-run: {e}");
        return ExitCode::from(70);
    }
    // The title asks the runtime whether the screen can show HDR (XDisplayTryEnableHdrMode):
    // vkx's window answers.
    nativ64::xdisplay::set_hdr_source(Some(nativ64_vkx::device::display_hdr));
    // Its photo mode asks the runtime for a screenshot (XAppCaptureTakeScreenshot): vkx writes
    // the next shown frame under <data>/nativ64/<title>.photos.
    nativ64::xappcapture::set_capture_source(Some(nativ64_vkx::device::take_photo));
    // `nativ64-launcher --bench` asks for screenshots through files.
    start_bench_control();
    // The DLSS features asked for, started and created once at the window's size before the
    // title runs (vkx.h 0.18): one line says which work on this card, and NGX's error if not.
    let d = &vkx_settings().dlss;
    if d.sr != 0 || d.fg != 0 || d.rr || d.nr {
        let (w, h) = match (vkx_settings().width, vkx_settings().height) {
            (0, _) | (_, 0) => (1280, 720),
            size => size,
        };
        let names = |m: u32| {
            ["SR", "FG", "RR", "NR"]
                .iter()
                .enumerate()
                .filter(|(i, _)| m & (1 << i) != 0)
                .map(|(_, n)| *n)
                .collect::<Vec<_>>()
                .join(" ")
        };
        let status = nativ64_vkx::device::dlss_probe(w, h);
        match &status {
            Some(s) => eprintln!(
                "nativ64-vkx: DLSS started [{}], created at {w}x{h} [{}]{}{}",
                names(s.active),
                names(s.created),
                if s.fg_frames > 0 { format!(", {} generated frames per frame", s.fg_frames) } else { String::new() },
                if s.why.is_empty() { String::new() } else { format!("; {}", s.why) }
            ),
            None => eprintln!("nativ64-vkx: DLSS: the device gave no status"),
        }
        // DLSS super resolution asked for but not started: the DLSS patches are in place and
        // would send the game's upscaler nowhere, a black screen. Stop with the reason instead,
        // as the shared port's host does.
        if d.sr != 0 && status.as_ref().is_none_or(|s| s.active & 1 == 0) {
            eprintln!(
                "nativ64-run: DLSS super resolution did not start on this card{}. Set Upscaler to Off, \
                 or install NVIDIA's DLSS libraries, then play again",
                status.as_ref().filter(|s| !s.why.is_empty()).map_or(String::new(), |s| format!(" ({})", s.why))
            );
            nativ64_vkx::device::stop();
            return ExitCode::from(2);
        }
    }
    {
        let h = vkx_settings().hud;
        eprintln!(
            "nativ64-vkx: performance overlay {} at {}: F9 steps it ({}); building-shaders line {}; background transparency {}%",
            nativ64_vkx::device::HUD_LEVELS[h.level as usize],
            nativ64_vkx::device::HUD_CORNERS[h.corner as usize],
            nativ64_vkx::device::HUD_CYCLE,
            if h.compile_notice { "on" } else { "off" }, h.transparency
        );
    }
    // vkx's window is the title's: its messages, pumped at every peek of the title's queue.
    // The single-player cheats: the last page of vkx's F10 settings menu.
    if nativ64_title::hle::cheats::active() {
        if !nativ64_title::glue::start_vkx_menu(nativ64_vkx::window::menu_text)
            || !nativ64_vkx::window::set_menu_key(nativ64_title::glue::vkx_menu_key)
            || !nativ64_vkx::window::set_menu_page(
                "Cheats",
                nativ64_title::glue::vkx_cheats_open,
                nativ64_title::glue::vkx_cheats_key,
            )
        {
            eprintln!("vkx: single-player menu input already claimed");
            nativ64_vkx::device::stop();
            return ExitCode::from(2);
        }
        eprintln!("vkx: single-player cheats on the F10 settings menu's Cheats page");
        // Typed text in the keyboard's layout (vkx 0.53), for the Lua console and the coordinates.
        if nativ64_vkx::window::set_menu_text(nativ64_title::glue::vkx_cheats_text)
            && nativ64_title::glue::set_vkx_text(nativ64_vkx::window::menu_text_input)
        {
            eprintln!("vkx: the Cheats page takes typed text from the window");
        }
    }
    // A script's line over the game (`notice` in Lua).
    nativ64_title::glue::set_notice(nativ64_vkx::window::notice_show);
    // The gamepad's Start and View together open the same menu.
    if nativ64_vkx::window::set_pad_menu() {
        eprintln!("nativ64-vkx: the F10 settings menu opens with the pad's Start and View together");
    }
    nativ64::windowing::set_backend(nativ64_vkx::window::backend());
    mod_host::attach_window();
    // Mods built on VISE (NATIV64_VISE_DIR): every patch of the image is placed, the title has not run.
    nativ64_loader::mods::start();
    let ended = img.run_main();
    // The title's main returned: the same end-of-run work as its `exit`.
    nativ64::before_exit::run();
    match ended {
        Ok(code) => ExitCode::from(code as u8),
        Err(e) => {
            eprintln!("nativ64-run: {path}: {e}");
            ExitCode::from(1)
        }
    }
}

/// The name a benchmark screenshot request may carry: letters, digits, `-` and `_`, 1-64 long.
#[cfg(feature = "vkx")]
fn bench_shot_name(stem: &str) -> bool {
    (1..=64).contains(&stem.len()) && stem.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// The text of a request file: a regular file (not a link) of at most a script and its verb.
#[cfg(feature = "vkx")]
fn bench_request_text(req: &std::path::Path) -> Option<String> {
    use std::io::Read;
    const LIMIT: u64 = nativ64_title::hle::cheats::remote::SCRIPT_LIMIT as u64 + 4096;
    let meta = std::fs::symlink_metadata(req).ok()?;
    if !meta.file_type().is_file() || meta.len() > LIMIT {
        return None;
    }
    let mut text = String::new();
    std::fs::File::open(req).ok()?.take(LIMIT + 1).read_to_string(&mut text).ok()?;
    (text.len() as u64 <= LIMIT).then_some(text)
}

/// How long the control thread waits for the title's answer to a command. The title answers at its
/// next script tick, which runs every frame in play; this also covers a slow frame.
#[cfg(feature = "vkx")]
const BENCH_COMMAND_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

/// `nativ64-launcher --bench` (launcher `bench.py`): with NATIV64_BENCH_DIR set, a file `<name>.req`
/// in its `ctl` folder asks for the next shown frame as `shots/<name>.png`; `ctl/<name>.done` then
/// holds take_photo's code (0 written, 1 no frame in time, -2 not read back) and the milliseconds the
/// photo took. A `.req` that holds text is a command (`hle::cheats::remote`): `.done` then
/// holds `ok <text>` or `refused <reason>`. Polled every 100 ms; nothing runs without the variable.
#[cfg(feature = "vkx")]
fn start_bench_control() {
    use std::path::PathBuf;
    let Some(dir) = std::env::var_os("NATIV64_BENCH_DIR").filter(|d| !d.is_empty()).map(PathBuf::from) else {
        return;
    };
    let (ctl, shots) = (dir.join("ctl"), dir.join("shots"));
    if let Err(e) = std::fs::create_dir_all(&ctl).and_then(|_| std::fs::create_dir_all(&shots)) {
        eprintln!("nativ64-bench: no screenshot requests: {}: {e}", dir.display());
        return;
    }
    // A request can hold Lua: only this user may write the folder.
    {
        use std::os::unix::fs::PermissionsExt;
        if let Err(e) = std::fs::set_permissions(&ctl, std::fs::Permissions::from_mode(0o700)) {
            eprintln!("nativ64-bench: no screenshot requests: {}: {e}", ctl.display());
            return;
        }
    }
    eprintln!("nativ64-bench: screenshot requests from {}", ctl.display());
    // A script's events go to `events.jsonl` in the benchmark folder, in the same loop.
    let events = dir.join("events.jsonl");
    if let Err(e) = std::fs::write(&events, "") {
        eprintln!("nativ64-bench: no script events: {}: {e}", events.display());
    } else {
        nativ64_title::hle::cheats::events::enable();
    }
    let spawned = std::thread::Builder::new().name("nativ64-bench".into()).spawn(move || loop {
        let mut asked: Vec<String> = std::fs::read_dir(&ctl)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().into_string().ok()?;
                let stem = name.strip_suffix(".req")?;
                bench_shot_name(stem).then(|| stem.to_owned())
            })
            .collect();
        asked.sort();
        for stem in asked {
            let req = ctl.join(format!("{stem}.req"));
            let text = bench_request_text(&req);
            let _ = std::fs::remove_file(&req);
            let Some(text) = text else {
                eprintln!("nativ64-bench: {stem}: not a regular file or too large, ignored");
                continue;
            };
            let answer = if text.trim().is_empty() {
                let started = std::time::Instant::now();
                let code = nativ64_vkx::device::take_photo(&shots.join(format!("{stem}.png")), 5000);
                // A script that asked for this picture waits for this record.
                nativ64_title::hle::cheats::events::photo_done(&stem, code as i32);
                format!("{code} {:.1}\n", started.elapsed().as_secs_f64() * 1000.0)
            } else {
                let answer = match nativ64_title::hle::cheats::remote::command(text.trim(), BENCH_COMMAND_WAIT) {
                    Ok(said) => format!("ok {said}"),
                    Err(why) => format!("refused {why}"),
                };
                // A script file is in the text: the log shows its first line only.
                let asked = text.trim();
                let first = asked.lines().next().unwrap_or("");
                // The launcher asks `check` while the game loads: that answer is not logged.
                if asked != "check" {
                    eprintln!("nativ64-bench: {first}{}: {answer}", if first.len() < asked.len() { " (more lines)" } else { "" });
                }
                answer + "\n"
            };
            let tmp = ctl.join(format!("{stem}.tmp"));
            let wrote = std::fs::write(&tmp, answer)
                .and_then(|_| std::fs::rename(&tmp, ctl.join(format!("{stem}.done"))));
            if let Err(e) = wrote {
                eprintln!("nativ64-bench: {stem}: cannot answer: {e}");
            }
        }
        if let Err(e) = nativ64_title::hle::cheats::events::append_to(&events) {
            eprintln!("nativ64-bench: script events not written: {e}");
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    });
    if let Err(e) = spawned {
        eprintln!("nativ64-bench: no screenshot thread: {e}");
    }
}

/// `--check` with vkx: every import of the graphics modules and where it is bound, the start-up
/// order vkx recorded, and whether nativ64's own XMem stayed unused.
fn vkx_check_report(img: &Image) {
    let mut bound = 0;
    let mut unbound = 0;
    for (owner, im) in std::iter::once(("exe", img)).chain(img.dlls().iter().map(|d| (d.name(), d)))
    {
        for i in im
            .imports
            .iter()
            .filter(|i| nativ64_vkx::graphics_module(&i.module))
        {
            let vkx = nativ64_vkx::lookup(&i.module, &i.name).is_some();
            if i.resolved && vkx {
                bound += 1;
                println!("  vkx: {owner}: {} bound to vkx", i.display());
            } else {
                unbound += 1;
                println!("  vkx: {owner}: {} unresolved", i.display());
            }
        }
    }
    println!("vkx imports:  {bound} bound to vkx, {unbound} unresolved");
    let placements = nativ64_vkx::patches::report();
    for p in &placements {
        let near = p.stated_rva != 0 && p.match_rva.abs_diff(p.stated_rva) <= 0x400;
        let state = match (&p.result, p.wanted) {
            (Err(e), false) => format!("not placed, {e}"),
            (Ok(()), false) => "not placed".to_string(),
            (Ok(()), _) => format!(
                "placed at image+{:#x} ({} writes, {} jumps, {} stubs, {} targets; stated +{:#x}{})",
                p.match_rva,
                p.writes,
                p.jumps,
                p.stubs,
                p.targets,
                p.stated_rva,
                if near { ", near" } else { "" }
            ),
            (Err(e), _) => format!("NOT placed: {e}"),
        };
        println!("  vkx rule {}: {state}", p.name);
    }
    let wanted = placements.iter().filter(|p| p.wanted).count();
    let placed = placements.iter().filter(|p| p.wanted && p.result.is_ok()).count();
    let unported = placements.iter().filter(|p| !p.ported).count();
    println!(
        "vkx rules:    {placed} of {wanted} placed ({VKX_RULE_GROUPS}), {} off with these switches, {unported} not ported yet",
        placements.len() - wanted - unported
    );
    println!(
        "vkx wrapped:  {} package DLL imports",
        nativ64_vkx::patches::wrapped_imports()
    );
    println!(
        "vkx refusal:  {}",
        nativ64_vkx::patches::refusal().unwrap_or_else(|| "none".into())
    );
    for line in vkx_settings().lines() {
        println!("vkx setting:  {line}");
    }
    for note in &vkx_settings().notes {
        println!("vkx note:     {note}");
    }
    println!("vkx startup:  {}", nativ64_vkx::startup().join(", "));
    println!(
        "nativ64 xmem: {}",
        if nativ64_gpu::xmem::started() {
            "started"
        } else {
            "not started"
        }
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "vkx")]
    #[test]
    fn bench_shot_names_stay_inside_the_shots_folder() {
        assert!(bench_shot_name("shot-01_first"));
        assert!(!bench_shot_name(""));
        assert!(!bench_shot_name("../x"));
        assert!(!bench_shot_name("a/b"));
        assert!(!bench_shot_name("a.b"));
        assert!(!bench_shot_name(&"x".repeat(65)));
    }

    #[test]
    fn auto_candidates_depend_on_nonempty_display_names_not_socket_or_session_type() {
        use WindowChoice::*;
        for (w, x, order) in [
            (true, true, vec![Wayland, X11]),
            (true, false, vec![Wayland]),
            (false, true, vec![X11]),
            (false, false, vec![]),
        ] {
            for backend in [None, Some("auto")] {
                assert_eq!(
                    window_candidates(false, backend, w, x, true).unwrap(),
                    order
                );
                let mut direct = order.clone();
                direct.push(Headless);
                assert_eq!(
                    window_candidates(false, backend, w, x, false).unwrap(),
                    direct
                );
            }
        }
    }

    #[test]
    fn overrides_ignore_display_names_and_interactive_requirement() {
        use WindowChoice::*;
        for w in [false, true] {
            for x in [false, true] {
                for required in [false, true] {
                    for (name, choice) in
                        [("headless", Headless), ("wayland", Wayland), ("x11", X11)]
                    {
                        assert_eq!(
                            window_candidates(false, Some(name), w, x, required).unwrap(),
                            [choice]
                        );
                    }
                    for name in [
                        None,
                        Some("wayland"),
                        Some("x11"),
                        Some("auto"),
                        Some("bad"),
                    ] {
                        assert_eq!(
                            window_candidates(true, name, w, x, required).unwrap(),
                            [Headless]
                        );
                    }
                }
            }
        }
        for name in ["", "X11", "invalid"] {
            let err = window_candidates(false, Some(name), true, true, false).unwrap_err();
            assert!(err.contains("auto, wayland, x11 or headless"));
        }
    }

    #[test]
    fn first_success_stops_and_only_failures_are_reported() {
        use WindowChoice::*;
        let mut errors = Vec::new();
        let candidates = [Wayland, X11, Headless];
        assert_eq!(
            select_window(&candidates, || Ok(1), || panic!(), |_, _| panic!()),
            Ok((Wayland, Some(1)))
        );
        assert_eq!(
            select_window(
                &candidates,
                || Err("socket".into()),
                || Ok(2),
                |c, e| errors.push((c, e))
            ),
            Ok((X11, Some(2)))
        );
        assert_eq!(errors, [(Wayland, "socket".into())]);
        errors.clear();
        assert_eq!(
            select_window::<()>(
                &candidates,
                || Err("wl".into()),
                || Err("xcb".into()),
                |c, e| errors.push((c, e))
            ),
            Ok((Headless, None))
        );
        assert_eq!(errors, [(Wayland, "wl".into()), (X11, "xcb".into())]);
        assert_eq!(
            select_window::<()>(&[Headless], || panic!(), || panic!(), |_, _| panic!()),
            Ok((Headless, None))
        );
    }

    #[test]
    fn no_implicit_headless_when_graphics_are_required() {
        use WindowChoice::*;
        for candidates in [&[][..], &[Wayland], &[X11], &[Wayland, X11]] {
            let mut failed = Vec::new();
            assert!(select_window::<()>(
                candidates,
                || Err("wl".into()),
                || Err("xcb".into()),
                |c, _| failed.push(c)
            )
            .unwrap_err()
            .contains("no usable graphical backend"));
            assert_eq!(failed, candidates);
        }
    }
}

/// Raises the soft open-file limit to the hard one. A desktop session often starts programs with a
/// soft limit of 1024, which a long run reaches (the driver holds hundreds of files); past it,
/// opens fail with EMFILE and the driver reports device loss or out-of-memory instead.
fn raise_open_file_limit() -> Vec<String> {
    let mut lines = Vec::new();
    let mut rl = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    // SAFETY: getrlimit and setrlimit read and write one rlimit we own.
    if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut rl) } != 0 {
        lines.push(format!("nativ64: open-file limit: unknown ({})", std::io::Error::last_os_error()));
        return lines;
    }
    let before = rl.rlim_cur;
    if before < rl.rlim_max {
        rl.rlim_cur = rl.rlim_max;
        if unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &rl) } != 0 {
            let e = std::io::Error::last_os_error();
            lines.push(format!("nativ64: open-file limit {before} (hard {}): not raised ({e})", rl.rlim_max));
            return lines;
        }
        lines.push(format!("nativ64: open-file limit raised from {before} to {}", rl.rlim_max));
    } else {
        lines.push(format!("nativ64: open-file limit {before}"));
    }
    if rl.rlim_max < 8192 {
        lines.push(format!(
            "nativ64: open-file limit: the hard limit {} is low; a long run can fail to open files",
            rl.rlim_max
        ));
    }
    lines
}

/// With the launcher's hang watcher on, lets the launcher and its children (the watcher's gdb)
/// attach: under Yama's `ptrace_scope=1` only an ancestor may, and the watcher is none (issue 51).
/// `NATIV64_HANG_TRACER` names the launcher's pid; without Yama the call fails and changes nothing.
fn allow_hang_watcher() {
    let Some(pid) = std::env::var("NATIV64_HANG_TRACER").ok().and_then(|v| v.trim().parse::<libc::pid_t>().ok())
    else {
        return;
    };
    if pid <= 1 {
        return;
    }
    // SAFETY: PR_SET_PTRACER takes a pid and no pointers.
    if unsafe { libc::prctl(libc::PR_SET_PTRACER, pid as libc::c_ulong, 0, 0, 0) } == 0 {
        eprintln!("nativ64: the hang watcher may read thread stacks (launcher pid {pid})");
    }
}

/// Names this process `nativ64-run` (its main thread's name, the one `/proc/<pid>/stat` shows).
fn set_process_name() {
    const NAME: &[u8] = b"nativ64-run\0";
    // SAFETY: PR_SET_NAME reads a NUL-terminated string of at most 16 bytes.
    unsafe { libc::prctl(libc::PR_SET_NAME, NAME.as_ptr() as libc::c_ulong, 0, 0, 0) };
}

/// The runner's side of the PengVIn mod host ([`nativ64_loader::pengvin`]): what the host gets
/// from the title and vkx, and where its loader, script tick, input and picture plug in.
mod mod_host {
    use nativ64_loader::pengvin::{self, Input, Platform, Title};
    use nativ64_loader::vise_overlay;
    use nativ64_gpu::wsi::external::Event;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// The output size vkx last asked a picture for (width << 32 | height).
    static OUTPUT: AtomicU64 = AtomicU64::new(0);

    fn output_size() -> (u32, u32) {
        let v = OUTPUT.load(Ordering::Relaxed);
        ((v >> 32) as u32, v as u32)
    }

    fn tls_block() -> usize {
        let array = nativ64_title::loader::title_tls_array();
        if array == 0 {
            return 0;
        }
        // SAFETY: the TLS array of a title thread; slot 0 holds the title's block.
        unsafe { *(array as *const usize) }
    }

    fn patch(at: usize, old: &[u8], new: &[u8]) -> Result<(), String> {
        // SAFETY: the mod's patch of title code, compared with `old` by the patcher.
        unsafe { nativ64_title::loader::patch(at, old, new) }.map_err(|e| e.to_string())
    }

    fn notice(text: &str, ms: u32) {
        nativ64_vkx::window::notice_show(text, ms);
    }

    /// Before the image loads: the platform, and the loader and script tick in the title's hook sets.
    pub(super) fn prepare() {
        // The scripts of VISE read the controller too.
        if nativ64_loader::mods::requested().is_some() {
            nativ64::gameinput::set_pad_filter(pad);
            nativ64::audio_out::set_mix_hook(vise_overlay::mix_audio);
        }
        let Some((dir, names)) = pengvin::requested() else { return };
        PENGVIN.store(true, std::sync::atomic::Ordering::Release);
        pengvin::set_platform(Platform {
            invoke: Some(nativ64_title::hooks::mods::call_native),
            exists: Some(nativ64_title::hooks::mods::native_exists),
            output_size: Some(output_size),
            notice: Some(notice),
            cursor: Some(nativ64_vkx::window::set_mod_cursor),
            patch: Some(patch),
            tls_block: Some(tls_block),
        });
        nativ64_title::hooks::mods::set_loader(load);
        nativ64_title::hooks::mods::set_script_observer(pengvin::script_tick);
        nativ64::gameinput::set_pad_filter(pad);
        eprintln!("nativ64-mods: {} from {}", names.join(", "), dir.display());
    }

    /// PengVIn's mods run (prepare found them).
    static PENGVIN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    /// Each state of the gamepad to the mods before the title reads it: VISE's scripts see it as the
    /// player holds it, then PengVIn's mods may keep buttons from the title.
    fn pad(p: &mut nativ64::gameinput::ModPad) {
        vise_overlay::pad(p);
        if !PENGVIN.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        let mut m = pengvin::abi::Pad {
            buttons: p.buttons,
            left_trigger: p.left_trigger,
            right_trigger: p.right_trigger,
            left_x: p.left_x,
            left_y: p.left_y,
            right_x: p.right_x,
            right_y: p.right_y,
        };
        pengvin::pad(&mut m);
        *p = nativ64::gameinput::ModPad {
            buttons: m.buttons,
            left_trigger: m.left_trigger,
            right_trigger: m.right_trigger,
            left_x: m.left_x,
            left_y: m.left_y,
            right_x: m.right_x,
            right_y: m.right_y,
        };
    }

    /// The title's size and time stamp from the mapped headers at `base`.
    fn title_at(base: usize) -> Title {
        // SAFETY: the loader maps the image's headers in its first page.
        let header = unsafe { std::slice::from_raw_parts(base as *const u8, 0x1000) };
        let u32_at = |o: usize| header.get(o..o + 4).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        let pe = u32_at(0x3c) as usize;
        Title { base, size: u32_at(pe + 0x50), timestamp: u32_at(pe + 8) }
    }

    fn load(base: usize) {
        let Some((dir, names)) = pengvin::requested() else { return };
        let title = title_at(base);
        // A mod's guarded calls need the fault handler while it loads (the runner sets it again later).
        nativ64_loader::fault::install(base as u64, title.size as usize);
        pengvin::load(&dir, &names, title);
    }

    /// A window event to VISE's overlay first (it keeps everything while open), then to the PengVIn
    /// mods.
    fn input(e: &Event, window: (u32, u32)) -> bool {
        let size = Input::Window { width: window.0, height: window.1 };
        vise_overlay::input(&size);
        let e = match *e {
            Event::Key { usage, down, repeat } => Input::Key { usage, down, repeat },
            Event::Button { button, down, .. } => Input::Button { button, down },
            Event::Motion { at, rel } => Input::Motion { at, rel },
            Event::Wheel { notches, .. } => Input::Wheel { notches },
            Event::Focus(on) => Input::Focus(on),
            Event::Viewport { rect, .. } => Input::Viewport { rect },
            _ => return false,
        };
        if vise_overlay::input(&e) {
            return true;
        }
        if pengvin::requested().is_none() {
            return false;
        }
        pengvin::input(size);
        pengvin::input(e)
    }

    /// The pointer for VISE's overlay; a PengVIn mod's window that wants it keeps it shown.
    fn vise_cursor(shown: bool) {
        let pengvin_wants = pengvin::blocked() & pengvin::abi::BLOCK_MOUSE != 0;
        nativ64_vkx::window::set_mod_cursor(shown || pengvin_wants);
    }

    fn picture(width: u32, height: u32) -> Option<nativ64_vkx::window::HostPicture> {
        OUTPUT.store(u64::from(width) << 32 | u64::from(height), Ordering::Relaxed);
        let p = pengvin::picture(width, height)?;
        Some(nativ64_vkx::window::HostPicture {
            width: p.width,
            height: p.height,
            generation: p.generation,
            rgba: p.rgba,
            rgba_len: p.len as u64,
            placement: p.placement,
        })
    }

    /// After vkx's window is the title's: the mods see its events first and draw over the game.
    pub(super) fn attach_window() {
        let vise = nativ64_loader::mods::requested().is_some();
        if pengvin::requested().is_none() && !vise {
            return;
        }
        nativ64_vkx::window::set_mod_input(input);
        if vise {
            let ui = vise_overlay::Ui {
                bridge: nativ64_vkx::window::ui_bridge,
                set_frame: nativ64_vkx::window::set_ui_frame,
                event: nativ64_vkx::window::ui_event,
                cursor: vise_cursor,
                asset_root: nativ64_vkx::window::set_ui_asset_root,
            };
            if !vise_overlay::attach(ui) {
                eprintln!("nativ64-mods: this vkx cannot draw VISE's overlay (vkx 0.55 or newer needed)");
            }
        }
        if pengvin::requested().is_some() && !nativ64_vkx::window::set_host_picture(picture) {
            eprintln!("nativ64-mods: this vkx cannot show a mod's picture over the game (vkx 0.54 or newer needed)");
        }
    }
}
