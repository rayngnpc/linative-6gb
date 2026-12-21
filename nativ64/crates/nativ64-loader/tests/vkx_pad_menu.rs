//! The F10 settings menu from the gamepad, through vkx's real window (`vkx_menu_pad_key`, vkx
//! 0.48): the chord's F10 opens and closes the menu, and a pad key with the menu closed opens
//! nothing and is no key of the game's. Needs the GPU and a display nobody watches (a private
//! headless compositor): `NATIV64_VKX_PAD_MENU_TEST=1 WAYLAND_DISPLAY=<private> cargo test -p
//! nativ64-loader --features vkx --test vkx_pad_menu -- --ignored`.
#![cfg(feature = "vkx")]

unsafe extern "C" {
    fn vkx_menu_pad_key(usage: u32, down: i32, repeat: i32) -> i32;
    fn vkx_menu_is_open() -> i32;
}

fn key(usage: u32) {
    for down in [1, 0] {
        // SAFETY: plain values.
        assert_eq!(unsafe { vkx_menu_pad_key(usage, down, 0) }, 0);
    }
    nativ64_vkx::window::pump();
}

fn open() -> bool {
    // SAFETY: no arguments.
    unsafe { vkx_menu_is_open() != 0 }
}

#[test]
#[ignore = "uses the GPU and a window: NATIV64_VKX_PAD_MENU_TEST=1 on a private compositor"]
fn the_pads_keys_open_and_close_the_settings_menu() {
    if std::env::var_os("NATIV64_VKX_PAD_MENU_TEST").is_none() {
        eprintln!("skipped: set NATIV64_VKX_PAD_MENU_TEST=1");
        return;
    }
    nativ64_loader::vkx::select(&nativ64_vkx::memory::Config { title_budget: "stock".into(), trace_vm: false })
        .unwrap();
    // Before the window's events are up, nothing is queued.
    // SAFETY: plain values.
    assert_eq!(unsafe { vkx_menu_pad_key(82, 1, 0) }, -1);
    nativ64_vkx::device::start(&nativ64_vkx::device::Config {
        window: nativ64_vkx::device::Window::Visible,
        title: "vkx pad menu test".into(),
        width: 640,
        height: 360,
        ..Default::default()
    })
    .unwrap();
    for _ in 0..20 {
        nativ64_vkx::window::pump();
    }
    assert!(!open());
    key(82); // Up with the menu closed: nothing opens
    assert!(!open());
    key(67); // the chord's F10
    assert!(open(), "the pad's F10 opens the menu");
    key(81); // Down moves inside it
    key(78); // Page Down changes the page
    assert!(open());
    key(67); // the chord again: nothing changed, so it closes at once
    assert!(!open(), "the pad's F10 closes the menu");
    key(67);
    assert!(open());
    key(41); // B: Escape closes it
    assert!(!open(), "Escape from the pad closes the menu");
    nativ64_vkx::device::stop();
}
