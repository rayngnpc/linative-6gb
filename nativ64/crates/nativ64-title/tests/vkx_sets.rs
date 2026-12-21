//! The shared hook sets through [`nativ64_title::vkx_provider`], each load in a child process
//! of its own (the sets keep state set once per process): the direct mouse camera needs an
//! explicit request and the reviewed source PE, and no input set is placed on another build.

mod common;

use nativ64::image_patch::Provider;

const CHILD_TEST: &str = "sets_in_a_child_process";

fn said(out: &std::process::Output) -> String {
    format!(
        "status {:?}\n--- stdout\n{}\n--- stderr\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

fn title_exe() -> Option<Vec<u8>> {
    std::fs::read(std::env::var_os("NATIV64_TITLE_EXE").filter(|p| !p.is_empty())?).ok()
}

#[test]
fn vkx_mouse_requires_an_explicit_request_and_reviewed_source() {
    for (mode, reason) in [("0", ""), ("1", "SHA-256")] {
        // The grown atMemoryPool and the HDR calibration hold, on by default, are off here: they
        // ask for the vkx provider on their own.
        let out = common::in_child(CHILD_TEST, "vkx mouse fixture",
            &[("NATIV64_VKX_MNK", mode), ("NATIV64_AT_POOL", "off"), ("NATIV64_HDR_HOLD", "off")]);
        assert!(out.status.success(), "{}", said(&out));
        let lines = common::set_lines(&String::from_utf8_lossy(&out.stderr));
        if mode == "0" {
            assert!(lines.is_empty());
        } else {
            for name in ["mousehook", "menu_focus", "map_input"] {
                assert!(lines.iter().any(|l| l.name == name && l.placed.is_none() && l.line.contains(reason)), "{lines:?}");
            }
        }
    }
}

#[test]
#[ignore = "reads the title's executable (NATIV64_TITLE_EXE), no title code runs"]
fn vkx_mouse_alone_places_checked_camera_menu_and_map() {
    let path = std::env::var("NATIV64_TITLE_EXE").unwrap();
    for scenario in ["vkx mouse retail", "vkx mouse veto", "vkx mouse stale"] {
        let kbm = if scenario.ends_with("veto") { "0" } else { "1" };
        let out = common::in_child(CHILD_TEST, scenario, &[("NATIV64_TITLE_EXE", &path), ("NATIV64_KBM", kbm), ("NATIV64_VKX_MNK", "1")]);
        assert!(out.status.success(), "{}", said(&out));
        let lines = common::set_lines(&String::from_utf8_lossy(&out.stderr));
        for (name, counts) in [("mousehook", [1,0,0]), ("menu_focus", [7,0,0]), ("map_input", [6,0,0])] {
            let expected = scenario.ends_with("retail").then_some(counts);
            assert!(lines.iter().any(|l| l.name == name && l.placed == expected), "{lines:?}");
        }
    }
}

#[test]
fn input_hooks_require_the_mapped_build() {
    let out = common::in_child(CHILD_TEST, "wrong mapped build",
        &[("NATIV64_VKX_MNK", "1"), ("NATIV64_VKX_PROMPTS", "keys"), ("NATIV64_AT_POOL", "off"), ("NATIV64_HDR_HOLD", "off")]);
    assert!(out.status.success(), "{}", said(&out));
    let lines = common::set_lines(&String::from_utf8_lossy(&out.stderr));
    assert_eq!(lines.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(), ["mousehook", "menu_focus", "map_input", "prompts"]);
    assert!(lines.iter().all(|l| l.placed.is_none()));
}

/// The child's part of the tests above: nothing when this test runs alone.
#[test]
fn sets_in_a_child_process() {
    let Some(scenario) = common::scenario() else { return };
    let fixture = common::title_shaped();
    if scenario == "wrong mapped build" {
        let mut fixture = fixture;
        fixture[0x88] ^= 1;
        let provider = nativ64_title::vkx_provider(&fixture).expect("input asked for");
        let image = common::load(&fixture, provider);
        assert_eq!(image.bytes_at(common::CAMERA_RVA, 8).unwrap(), [0; 8]);
        assert_eq!(image.bytes_at(common::MOVIE_SLOT, 8).unwrap(), [0; 8]);
        assert!(!nativ64::gameinput::mnk::enabled());
        return;
    }
    assert!(scenario.starts_with("vkx mouse "), "{scenario}");
    let source = (!scenario.ends_with("fixture")).then(|| title_exe().unwrap());
    let provider = nativ64_title::vkx_provider(source.as_deref().unwrap_or(&fixture));
    if std::env::var("NATIV64_VKX_MNK").as_deref() == Ok("0") {
        assert!(provider.is_none());
        return;
    }
    let provider = provider.expect("direct camera alone must request the vkx input provider");
    let ready = scenario.ends_with("retail");
    let img = common::load(&fixture, Provider::new(move |p| {
        common::seed_input(p, scenario.ends_with("stale"), false);
        if let Some(bytes) = &source { common::seed_ui(p, bytes, ""); }
        (provider.0)(p);
    }));
    assert_eq!(nativ64::gameinput::mnk::enabled(), ready);
    assert_eq!(img.bytes_at(common::CAMERA_RVA, 1).unwrap() == [0xe9], ready);
}
