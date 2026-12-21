//! DLSS under vkx on this machine's card, before any title runs: vkx selected as the runner
//! selects it (its memory, the thread adopter, nativ64's PE loader for DLSS-NR's DLL), a
//! headless device started with the DLSS features the launcher's settings ask for (the runner's
//! own mapping, `settings::from_env_at`), then each feature created once and released
//! (`vkx_dlss_probe`). Uses the GPU, so it runs only when asked:
//! `NATIV64_VKX_GPU_TEST=1 NATIV64_GPU="GeForce RTX 5090" NATIV64_VKX_UPSCALER=dlss ... cargo test -p
//! nativ64-loader --features vkx --test vkx_dlss -- --ignored`. One device per process: run it
//! once per combination of settings.
#![cfg(feature = "vkx")]

#[test]
#[ignore = "uses the GPU: NATIV64_VKX_GPU_TEST=1"]
fn the_dlss_features_the_settings_ask_for_start_and_create() {
    if std::env::var_os("NATIV64_VKX_GPU_TEST").is_none() {
        eprintln!("skipped: set NATIV64_VKX_GPU_TEST=1");
        return;
    }
    nativ64_loader::vkx::select(&nativ64_vkx::memory::Config {
        title_budget: "stock".into(),
        trace_vm: false,
    })
    .unwrap();
    let settings = nativ64_vkx::settings::from_env_at(|k| std::env::var(k).ok(), None);
    for line in settings.lines() {
        eprintln!("vkx setting:  {line}");
    }
    for note in &settings.notes {
        eprintln!("vkx note:     {note}");
    }
    let (w, h) = (2560, 1440);
    nativ64_vkx::device::start(&nativ64_vkx::device::Config {
        window: nativ64_vkx::device::Window::Headless,
        title: "vkx dlss test".into(),
        width: w,
        height: h,
        device_name: settings.device_name.clone(),
        dlss: settings.dlss.clone(),
        ..Default::default()
    })
    .unwrap();
    let d = &settings.dlss;
    let want = u32::from(d.sr != 0) | (u32::from(d.fg != 0) << 1) | (u32::from(d.rr) << 2) | (u32::from(d.nr) << 3);
    let status = nativ64_vkx::device::dlss_probe(w, h).unwrap();
    let names = |m: u32| {
        ["SR", "FG", "RR", "NR"]
            .iter()
            .enumerate()
            .filter(|(i, _)| m & (1 << i) != 0)
            .map(|(_, n)| *n)
            .collect::<Vec<_>>()
            .join(" ")
    };
    eprintln!(
        "vkx DLSS: asked [{}], started [{}], created at {w}x{h} [{}], FG frames {}, why: {}",
        names(want),
        names(status.active),
        names(status.created),
        status.fg_frames,
        if status.why.is_empty() { "-" } else { &status.why }
    );
    // The device stopped before the process ends: the driver's own exit teardown must not meet
    // vkx's memory thread still at work.
    nativ64_vkx::device::stop();
    assert_eq!(status.active, want, "{}", status.why);
    assert_eq!(status.created, want, "{}", status.why);
}


#[test]
#[ignore = "uses the GPU and the native FSR SDK: NATIV64_VKX_FSR_TEST=1"]
fn fidelityfx_starts_without_advertising_ngx_features() {
    if std::env::var("NATIV64_VKX_FSR_TEST").as_deref() != Ok("1") { return; }
    nativ64_loader::vkx::select(&nativ64_vkx::memory::Config {
        title_budget: "stock".into(), trace_vm: false,
    }).unwrap();
    let settings = nativ64_vkx::settings::from_env(|k| std::env::var(k).ok());
    assert!(matches!(settings.fsr.version, 3 | 4));
    eprintln!("FSR {} motion {}", settings.fsr.version, settings.motion_fg);
    nativ64_vkx::device::start(&nativ64_vkx::device::Config {
        window: if std::env::var("NATIV64_VKX_FSR_TEST_WSI").as_deref() == Ok("1") {
            nativ64_vkx::device::Window::Visible
        } else {
            nativ64_vkx::device::Window::Headless
        },
        anti_lag: settings.anti_lag,
        title: "vkx FidelityFX test".into(), width: 1280, height: 720,
        fsr: settings.fsr.clone(), motion_fg: settings.motion_fg, amd_fg: settings.amd_fg,
        ..settings.device_base()
    }).unwrap();
    if std::env::var("NATIV64_VKX_FSR_TEST_WSI").as_deref() == Ok("1") {
        unsafe extern "C" {
            fn vkx_window_test_push(kind: u32, down: i32, code: u32, x: f32, y: f32, dx: f32, dy: f32) -> i32;
        }
        // SDL test window only. Exercise the retired shortcut, plain F7, then
        // start and stop a recording. The harness checks the recorder log.
        for (kind, key) in [(101, 60), (1, 64), (101, 64), (101, 64)] {
            for down in [1, 0] {
                assert_eq!(unsafe { vkx_window_test_push(kind, down, key, 0., 0., 0., 0.) }, 1);
                nativ64_vkx::window::pump();
            }
        }
    }
    unsafe extern "C" { fn vkx_test_sr_handoff() -> i32; fn vkx_test_renderer_dispatch() -> i32; }
    let handoff = unsafe { vkx_test_sr_handoff() };
    if handoff == 0 { assert_eq!(unsafe { vkx_test_renderer_dispatch() }, 0); }
    let status = nativ64_vkx::device::dlss_probe(1280, 720);
    nativ64_vkx::device::stop();
    assert_eq!(handoff, 0, "recorded upscaler context must survive Close");
    let status = status.unwrap();
    assert_eq!((status.active, status.created, status.fg_frames), (0, 0, 0));
}

/// No title, Proton or NGX. The fixture checks the external provider on every
/// submitted frame so a working FSR fallback cannot make this test pass.
#[test]
#[ignore = "isolated Radeon test: requires native d4r, both models and vkx GPU locks"]
fn radeon_preset_m() {
    use nativ64_vkx::{device, settings};
    let settings = settings::from_env(|k| std::env::var(k).ok());
    assert_eq!(settings.fsr.version, 6);
    let mut guards = Vec::new();
    for name in ["radeon", "heavy"] {
        let file = std::fs::OpenOptions::new().read(true).write(true)
            .open(format!("local/native/{name}.lock")).unwrap();
        file.try_lock().unwrap();
        guards.push(file);
    }
    nativ64_loader::vkx::select(&nativ64_vkx::memory::Config {
        title_budget: "stock".into(), trace_vm: false,
    }).unwrap();
    device::start(&device::Config {
        window: device::Window::Headless, fsr: settings.fsr.clone(),
        motion_fg: settings.radeon_fg_dir.is_some(), radeon_fg_dir: settings.radeon_fg_dir.clone(),
        ..settings.device_base()
    }).unwrap();
    assert_eq!(device::info().unwrap().vendor_id, 0x1002);
    unsafe extern "C" { fn vkx_test_d4r_dispatch(hdr: i32) -> i32; }
    for hdr in [1, 0] {
        eprintln!("Testing native preset M hdr={hdr}");
        assert_eq!(unsafe { vkx_test_d4r_dispatch(hdr) }, 0);
    }
    if settings.radeon_fg_dir.is_some() {
        unsafe extern "C" { fn vkx_test_xefg(vendor: u32) -> i32; }
        assert_eq!(unsafe { vkx_test_xefg(0) }, 0);
    }
    device::stop();
}

/// Run once per setting in a fresh process. NATIV64_VKX_UPSCALER=fsr or dlss,
/// NATIV64_VKX_MOTION_FG=anr, anr3..anr6. The native comparison uses
/// VKX_TEST_NATIVE_DLSSG=1 and NATIV64_VKX_DLSS_FG=2x or 4x instead.
/// VKX_TEST_FG_TIMING=1 measures 12 rendered intervals after warmup;
/// VKX_TEST_FG_4K=1 selects 3840x2160 instead of 1920x1080.
/// VKX_TEST_FG_HDR=phase drives the 4K HDR present path into a padded 1794x1001
/// window, measures worker CPU time and checks motion and Reflex pacing.
#[test]
#[ignore = "synthetic headless Vulkan, requires pinned ANR FG V.B20 and idle GPU"]
fn anr_interpolation() {
    use nativ64_vkx::{device, settings};
    let settings = settings::from_env(|k| std::env::var(k).ok());
    let native = std::env::var_os("VKX_TEST_NATIVE_DLSSG").is_some();
    assert!(if native { settings.dlss.fg > 0 } else { settings.anr_generated > 0 });
    nativ64_loader::vkx::select(&nativ64_vkx::memory::Config {
        title_budget: "stock".into(), trace_vm: false,
    }).unwrap();
    device::start(&device::Config {
        window: device::Window::Headless, fsr: settings.fsr.clone(),
        dlss: settings.dlss.clone(), motion_fg: settings.motion_fg,
        anr_worker: (!native).then(|| nativ64_loader::sdk::anr::configure().unwrap()),
        anr_generated: settings.anr_generated, diagnostics: settings.diagnostics, validation: true,
        fg_pacing: settings.fg_pacing,
        ..settings.device_base()
    }).unwrap();
    eprintln!("FG GPU: {:?}", device::info().unwrap().name);
    if native || settings.dlss.sr != 0 {
        let status = device::dlss_probe(1920, 1080).unwrap();
        assert_eq!(status.fg_frames, settings.dlss.fg);
        assert_eq!(status.created & 3, 1 | (u32::from(native) << 1), "{}", status.why);
    }
    unsafe extern "C" { fn vkx_test_xefg(vendor: u32) -> i32; }
    assert_eq!(unsafe { vkx_test_xefg(0) }, 0);
    device::stop();
}
