//! The performance overlay under vkx on this machine's card, before any title runs: a headless
//! device started with the launcher's overlay settings (the runner's own mapping), then pictures
//! of vkx's own presented through the title's present path, so the overlay's feed runs as it does
//! at the title's presents. Uses the GPU, so it runs only when asked:
//! `NATIV64_VKX_GPU_TEST=1 NATIV64_GPU="GeForce RTX 5090" cargo test -p nativ64-loader --features
//! vkx --test vkx_hud -- --ignored`.
#![cfg(feature = "vkx")]

unsafe extern "C" {
    fn vkx_hud_test_present(frames: u32, width: u32, height: u32) -> i32;
}

#[test]
#[ignore = "uses the GPU: NATIV64_VKX_GPU_TEST=1"]
fn the_overlay_draws_at_each_level_on_presents() {
    if std::env::var_os("NATIV64_VKX_GPU_TEST").is_none() {
        eprintln!("skipped: set NATIV64_VKX_GPU_TEST=1");
        return;
    }
    nativ64_loader::vkx::select(&nativ64_vkx::memory::Config {
        title_budget: "stock".into(),
        trace_vm: false,
    })
    .unwrap();
    let get = |k: &str| match k {
        "NATIV64_VKX_HUD" => Some("full".to_string()),
        "NATIV64_VKX_HUD_CORNER" => Some("top-right".to_string()),
        _ => std::env::var(k).ok(),
    };
    let settings = nativ64_vkx::settings::from_env_at(get, None);
    assert_eq!(settings.hud.level, 3);
    let (w, h) = (2560, 1440);
    nativ64_vkx::device::start(&nativ64_vkx::device::Config {
        window: nativ64_vkx::device::Window::Headless,
        title: "vkx hud test".into(),
        width: w,
        height: h,
        device_name: settings.device_name.clone(),
        hud: settings.hud,
        ..Default::default()
    })
    .unwrap();
    let s = nativ64_vkx::device::hud(None);
    assert_eq!((s.level, s.corner, s.compile_notice), (3, 1, true), "the settings reach vkx");
    // SAFETY: a started device; the function makes and releases its own image.
    let present = |n: u32| unsafe { vkx_hud_test_present(n, w, h) };
    let mut drawn = s.presents_drawn;
    // Each level draws on every present; off draws nothing (and nothing compiles here, so no
    // building line either).
    for (level, name) in [(3, "full"), (2, "frame"), (4, "bar"), (1, "fps")] {
        let s = nativ64_vkx::device::hud(Some(level));
        assert_eq!(s.level, level);
        assert_eq!(present(8), 8, "{name}: presents");
        let now = nativ64_vkx::device::hud(None);
        eprintln!("{name}: drawn on {} of 8 presents", now.presents_drawn - drawn);
        assert_eq!(now.presents_drawn - drawn, 8, "{name}: drawn on each present");
        drawn = now.presents_drawn;
    }
    nativ64_vkx::device::hud(Some(0));
    assert_eq!(present(8), 8);
    let now = nativ64_vkx::device::hud(None);
    assert_eq!(now.presents_drawn, drawn, "off: nothing drawn");
    eprintln!("compiles at the last present: {}, building line on {} presents", now.compiling, now.notice_presents);
    nativ64_vkx::device::stop();
}
