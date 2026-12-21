//! vkx phases 2-3, checks that need the title's executable but run none of its code: they map and
//! bind it (and its package DLLs) only, with no DllMain and no entry point. Run with
//! `NATIV64_TITLE_EXE=... cargo test -p nativ64-loader --features vkx --test vkx_check -- --ignored`.
#![cfg(feature = "vkx")]

use nativ64_loader::{Image, LoadOptions, import_hook};
use std::sync::{Arc, Mutex};

fn title() -> std::path::PathBuf {
    std::path::PathBuf::from(std::env::var("NATIV64_TITLE_EXE").expect("NATIV64_TITLE_EXE"))
}

/// With vkx selected, every import of `xmem.dll`, `d3d12_xs.dll` and `xg_xs.dll` binds to vkx's
/// function, and nothing that bound without vkx is left unresolved.
#[test]
#[ignore = "needs NATIV64_TITLE_EXE"]
fn the_title_binds_its_graphics_and_xmem_imports_to_vkx() {
    let exe = title();
    let data = std::fs::read(&exe).unwrap();
    let dir = exe.parent().unwrap().to_path_buf();
    let opts = |hook| LoadOptions {
        search_dirs: vec![dir.clone()],
        imports: hook,
        ..LoadOptions::default()
    };

    // Before: the unresolved list with nativ64's own XMem (and, in this test binary, no renderer).
    let before: Vec<String> = Image::load(&data, &opts(None))
        .unwrap()
        .unresolved()
        .map(|i| i.display())
        .collect();

    // SAFETY: set before the selection, and this test binary runs this one test with vkx.
    unsafe { std::env::set_var("NATIV64_D3D12", "vkx") };
    nativ64_loader::vkx::select(&nativ64_vkx::memory::Config {
        title_budget: "stock".into(),
        trace_vm: false,
    })
    .unwrap();
    let bound: Arc<Mutex<Vec<(String, String, String, u64)>>> = Arc::default();
    let seen = bound.clone();
    // Records each import, then lets vkx wrap the package DLL imports its hooks need (the runner's hook).
    let vkx_hook = nativ64_vkx::patches::import_hook(nativ64_vkx::patches::Switches::all());
    let hook = import_hook::Hook::new(move |i| {
        seen.lock().unwrap().push((
            i.importer.to_string(),
            i.module.to_string(),
            i.name.to_string(),
            i.address,
        ));
        (vkx_hook.0)(i)
    });
    // With vkx's observation rules placed, every switch on (each rule vkx carries placed).
    let image = Image::load(
        &data,
        &LoadOptions {
            patches: Some(nativ64_vkx::patches::provider(
                "stream,memory,graphics",
                nativ64_vkx::patches::Switches::all(),
            )),
            ..opts(Some(hook))
        },
    )
    .unwrap();
    let placed = nativ64_vkx::patches::report();
    let not: Vec<_> = placed.iter().filter(|p| p.result.is_err()).collect();
    let unported = placed.iter().filter(|p| !p.ported).count();
    eprintln!(
        "vkx rules: {} placed of {} ({unported} not ported yet)",
        placed.len() - not.len(),
        placed.len()
    );
    let count = |g: &str| placed.iter().filter(|p| p.group == g).count();
    assert_eq!(count("stream"), 26, "the stream group has 26 rules");
    assert_eq!(count("memory"), 55, "the memory group has 55 rules");
    assert_eq!(count("graphics"), 80, "the graphics group has 80 rules");
    assert_eq!(unported, 0);
    assert!(not.is_empty(), "not placed: {not:?}");
    assert!(placed.iter().all(|p| p.wanted));
    assert_eq!(nativ64_vkx::patches::refusal(), None);
    assert_eq!(
        placed.iter().map(|p| p.stubs).sum::<usize>(),
        11,
        "stub writes: 2 memory, 9 graphics"
    );
    // Bink's seven imports, the ray-tracing builder's seven (served by the host) and the FidelityFX
    // loader's four (the DLSS seam is on) bound to vkx's wrappers.
    assert_eq!(nativ64_vkx::patches::wrapped_imports(), 18);
    // Where the display layout rules write (for comparing with larp's old output profile).
    for p in placed.iter().filter(|p| {
        p.name.starts_with("graphics.native-")
            || p.name.starts_with("graphics.ultrawide-")
            || p.name.starts_with("graphics.preset-")
    }) {
        eprintln!("vkx display rule {}: writes at {:x?}", p.name, p.sites);
    }
    // The native display mode table holds the display size (3440x1440 in Switches::all).
    let table = placed
        .iter()
        .find(|p| p.name == "graphics.native-display-mode-table")
        .unwrap();
    let at = image.bytes_at(table.sites[0], 8).unwrap();
    assert_eq!(
        u64::from_le_bytes(at.try_into().unwrap()),
        3440 | (1440 << 32)
    );
    // The budget assert and both UI pool sizes are placed as one rule. At 3440x1440 each size is 106 MiB.
    let budget = placed.iter().find(|p| p.name == "graphics.native-display-buffer-budget").unwrap();
    assert_eq!(budget.writes, 3);
    assert_eq!(image.bytes_at(budget.sites[0], 3).unwrap(), &[0x90; 3]);
    assert_eq!(budget.sites[1] - 1, budget.match_rva - 0x1cf);
    assert_eq!(budget.sites[2], budget.sites[1] + 5);
    for &site in &budget.sites[1..] {
        assert_eq!(image.bytes_at(site, 4).unwrap(), &(106u32 << 20).to_le_bytes());
    }
    // The slot 2 heap takes the demand-backed size (3840 MiB; Switches::all has demand_slot2 on).
    let heap = placed
        .iter()
        .find(|p| p.name == "graphics.gpu_heap")
        .unwrap();
    let at = image.bytes_at(heap.sites[0], 8).unwrap();
    assert_eq!(u64::from_le_bytes(at.try_into().unwrap()), 0xf000_0000);
    let after: Vec<String> = image.unresolved().map(|i| i.display()).collect();
    assert!(
        after.iter().all(|a| before.contains(a)),
        "newly unresolved: {:?}",
        after
            .iter()
            .filter(|a| !before.contains(a))
            .collect::<Vec<_>>()
    );
    let gained: Vec<&String> = before.iter().filter(|b| !after.contains(b)).collect();
    assert!(
        gained.iter().all(|g| {
            let m = g.split('!').next().unwrap();
            nativ64_vkx::graphics_module(m)
        }),
        "{gained:?}"
    );

    let bound = bound.lock().unwrap();
    let mut per: std::collections::BTreeMap<String, usize> = Default::default();
    for (importer, module, name, address) in bound.iter() {
        if !nativ64_vkx::graphics_module(module) {
            continue;
        }
        let vkx = nativ64_vkx::lookup(module, name).unwrap_or_else(|| panic!("{module}!{name}"));
        assert_eq!(*address, vkx.addr as u64, "{importer}: {module}!{name}");
        *per.entry(nativ64::normalize_module(module)).or_default() += 1;
    }
    let still: Vec<&String> = after
        .iter()
        .filter(|a| nativ64_vkx::graphics_module(a.split('!').next().unwrap()))
        .collect();
    eprintln!(
        "bound to vkx: {per:?}; graphics imports still unresolved: {still:?}; newly resolved: {gained:?}"
    );
    assert!(per.get("xmem").copied().unwrap_or(0) >= 12);
    assert!(per.get("d3d12_xs").copied().unwrap_or(0) >= 3);
    assert!(per.get("xg_xs").copied().unwrap_or(0) >= 1);
    assert_eq!(nativ64_vkx::startup(), ["memory", "image"]);
    assert!(
        !nativ64_gpu::xmem::started(),
        "nativ64's own XMem must not start under vkx"
    );
}

/// The runner with `NATIV64_D3D12=vkx`: its memory manager starts before the image is mapped,
/// nativ64's own XMem never starts, and every graphics and XMem import is bound to vkx.
#[test]
#[ignore = "needs NATIV64_TITLE_EXE"]
fn the_runner_starts_vkx_memory_before_the_image_and_binds_to_vkx() {
    let exe = title();
    let run_with = |backend: &str, settings: &[(&str, &str)]| {
        let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_nativ64-run"));
        cmd.args(["--check", "--all"])
            .arg(&exe)
            .env("NATIV64_D3D12", backend)
            .env("NATIV64_VKX_TITLE_BUDGET", "stock");
        // Only the settings given: none inherited from the test's environment.
        for (k, _) in std::env::vars() {
            if k.starts_with("LARP_")
                || k.starts_with("NATIV64_VKX_")
                || k.starts_with("NATIV64_DS_")
                || k == "NATIV64_PAD"
                || k == "NATIV64_GPU"
                || k == "NATIV64_WINDOW"
            {
                if k != "NATIV64_VKX_TITLE_BUDGET" {
                    cmd.env_remove(k);
                }
            }
        }
        // The shader folder's default lookup reads the home folder: off unless a test sets it
        // (nativ64-vkx's settings tests cover the lookup).
        cmd.env("NATIV64_VKX_SHADERS", "off");
        // Likewise the pipeline cache's (the settings tests cover its default folder).
        cmd.env("NATIV64_VKX_PIPELINE_CACHE", "off");
        cmd.envs(settings.iter().copied());
        let out = cmd.output().unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{backend}: {stdout}\n{stderr}");
        (stdout, stderr)
    };
    let run = |backend: &str| run_with(backend, &[]);
    let (vkx, vkx_err) = run("vkx");
    assert!(!vkx_err.contains("vkx effects:"));
    let (opts, log) = run_with("vkx", &[
        ("NATIV64_VKX_VIGNETTE", "off"), ("NATIV64_VKX_DEPTH_OF_FIELD", "off"),
        ("NATIV64_VKX_HEAT_HAZE", "off"), ("NATIV64_VKX_REFLEX", "off"),
        ("NATIV64_VKX_DLSS_FG", "2x"), ("NATIV64_VKX_FG_PACING", "on"),
        ("NATIV64_VKX_PROFILE_LAZY", "on"), ("NATIV64_VKX_RT_POOL_LOOKBACK", "2"),
        ("NATIV64_VKX_INDIRECT_GUARD", "on"), ("NATIV64_VKX_DESCRIPTOR_GUARD", "on"),
        ("NATIV64_VKX_HEAP_WATCH", "on"), ("NATIV64_VKX_NO_UPDATE_COMPACTION", "on"),
        ("NATIV64_VKX_NO_BATCH_SHADER", "1234567890abcdef"),
    ]);
    assert!(log.contains("vkx effects: disabled vignette=true depth_of_field=true heat_haze=true"), "{log}");
    assert!(opts.contains("reflex off software FG pacing true"));
    assert!(opts.contains("profiling lazy=true counters_requested=false"));
    assert!(opts.contains("indirect_guard=true descriptor_guard=true heap_watch=true no_update_compaction=true"));
    assert!(opts.contains("no_batch_shader=1234567890abcdef"));
    assert!(opts.contains("render target overlap lookback 2 phases"));
    assert!(opts.contains("vkx refusal:  none"));
    for (backend, stock) in [("vkx", &vkx_err)] {
        assert!(!stock.contains("hook set pad-effects:"), "{stock}");
        for (style, expected) in [("keys", "keyboard key caps"), ("playstation", "PlayStation symbols")] {
            let (_, log) = run_with(backend, &[("NATIV64_VKX_PROMPTS", style), ("NATIV64_DS_TRIGGERS", "1"),
                                              ("NATIV64_DS_LIGHTBAR", "title")]);
            assert!(log.lines().any(|l| l.contains("hook set prompts:") && l.contains(expected)), "{log}");
            assert!(log.contains("hook set pad-effects: DualSense triggers and light bar"), "{log}");
        }
        let (_, log) = run_with(backend, &[("NATIV64_DS_LIGHTBAR", "title")]);
        assert!(log.contains("hook set pad-effects: DualSense light bar"), "{log}");
        assert!(!log.contains("adaptive triggers on"), "{log}");
    }
    let unresolved = |text: &str| -> Vec<String> {
        text.lines()
            .filter(|l| l.trim_start().starts_with("unresolved: "))
            .map(|l| l.trim().to_string())
            .collect()
    };
    eprintln!("{vkx}");
    eprintln!("unresolved: {:?}", unresolved(&vkx));
    assert!(vkx_err.contains("renderer vkx"), "{vkx_err}");
    assert!(vkx.contains("vkx startup:  memory, image\n"), "{vkx}");
    assert!(vkx.contains("nativ64 xmem: not started\n"), "{vkx}");
    let line = vkx.lines().find(|l| l.starts_with("vkx imports:")).unwrap();
    assert!(line.ends_with(", 0 unresolved"), "{line}");
    // Every rule their host's defaults turn on is placed: stream without its checking-only rule;
    // memory without its 3 checking-only, 2 SmallBlock-trap and 7 direct-frame-arena rules;
    // graphics without its DLSS, captures, camera hook, display layout and preset rules (22);
    // timing's 12 only with a frame-rate cap above 30.
    assert!(
        vkx.contains("vkx rules:    126 of 126 placed (stream,memory,graphics,timing), 47 off with these switches, 0 not ported yet\n"),
        "{vkx}"
    );
    // Bink's video hooks wrap its seven imports; the host serves the ray-tracing builder's seven.
    assert!(
        vkx.contains("vkx wrapped:  14 package DLL imports\n"),
        "{vkx}"
    );
    assert!(vkx.contains("vkx refusal:  none\n"), "{vkx}");
    // The settings in effect: nothing set is vkx's and their host's defaults.
    for line in [
        "vkx setting:  device (the first discrete GPU)\n",
        "vkx setting:  window vkx default\n",
        "vkx setting:  shaders translator only\n",
        "vkx setting:  pipelines off\n",
        "vkx setting:  dlss sr 0 fg 0 rr 0 nr 0 preset 0\n",
        "vkx setting:  rules: display off ultrawide 0 preset medium checking 0 reflex 1 viewport 0 dlss_sr 0 rr_capture 0 hudless 0 pretransp 0\n",
        "vkx setting:  frame rate the game's (timing rules off), fov the game's scale 100%\n",
        "vkx setting:  game settings: the preset's\n",
        "vkx setting:  overlay off at top-left (F9 steps it: off, bar, fps, frame, full), building-shaders line on, background transparency 10%\n",
    ] {
        assert!(vkx.contains(line), "{line}{vkx}");
    }
    assert!(!vkx.contains("vkx note:"), "{vkx}");
    // The launcher's settings drive the rules: DLSS, an ultrawide display, a preset, frame generation.
    let (set, _) = run_with(
        "vkx",
        &[
            ("NATIV64_GPU", "GeForce RTX 5090"),
            ("NATIV64_WINDOW", "fullscreen"),
            ("NATIV64_VKX_UPSCALER", "dlss"),
            ("NATIV64_VKX_UPSCALER_SCALE", "0.5"),
            ("NATIV64_VKX_DLSS_PRESET", "K"),
            ("NATIV64_VKX_RESOLUTION", "3440x1440"),
            ("NATIV64_VKX_PRESET", "ultra"),
            ("NATIV64_VKX_DLSS_FG", "2x"),
            ("NATIV64_VKX_SHADERS", "/srv/vkx-shaders"),
            ("NATIV64_VKX_PIPELINE_CACHE", "/srv/vkx-pipelines"),
            ("NATIV64_VKX_FRAME_RATE", "60"),
            ("NATIV64_VKX_FOV_SCALE", "115"),
            ("NATIV64_VKX_MOTION_BLUR", "off"),
            ("NATIV64_VKX_LOD_SCALE", "150"),
            ("NATIV64_VKX_HUD", "frame"),
            ("NATIV64_VKX_HUD_CORNER", "top-right"),
            ("NATIV64_VKX_HUD_TRANSPARENCY", "75"),
        ],
    );
    eprintln!("{set}");
    for line in [
        "vkx setting:  device GeForce RTX 5090\n",
        "vkx setting:  window fullscreen\n",
        "vkx setting:  shaders /srv/vkx-shaders\n",
        "vkx setting:  pipelines /srv/vkx-pipelines\n",
        "vkx setting:  dlss sr 4 fg 1 rr 0 nr 0 preset 11\n",
        "vkx setting:  rules: display 3440x1440 ultrawide 1 preset ultra checking 0 reflex 1 viewport 1 dlss_sr 1 rr_capture 0 hudless 1 pretransp 0\n",
        "vkx setting:  frame rate 60 fps (timing rules on), fov the game's scale 115%\n",
        "vkx setting:  game settings: motion_blur off, lod_scale 150\n",
        "vkx setting:  overlay frame at top-right (F9 steps it: off, bar, fps, frame, full), building-shaders line on, background transparency 75%\n",
    ] {
        assert!(set.contains(line), "{line}{set}");
    }
    let placed = |t: &str| {
        t.lines()
            .find(|l| l.starts_with("vkx rules:"))
            .unwrap()
            .to_string()
    };
    assert_ne!(placed(&set), placed(&vkx), "the settings turn rules on");
    // The cap above 30 places the timing rules, the camera hook comes with the ultrawide layout.
    for rule in ["timer-dt-ms-carry", "water-step-follows-time", "gi-probes-cadence-follows-time", "graphics.viewport-perspective"] {
        assert!(!set.lines().any(|l| l.contains(&format!("vkx rule {rule}:")) && l.contains("not placed")), "{rule}\n{set}");
    }
    assert!(set.contains("vkx refusal:  none\n"), "{set}");
    assert!(!vkx.contains("NOT placed"), "{vkx}");
    for name in [
        "xmem.dll!XMemVirtualAlloc",
        "d3d12_xs.dll!D3D12XboxCreateDevice",
        "xg_xs.dll!XGCreateTextureComputer",
    ] {
        assert!(
            vkx.lines().any(
                |l| l.to_ascii_lowercase().contains(&name.to_ascii_lowercase())
                    && l.ends_with("bound to vkx")
            ),
            "{name}"
        );
    }
}
