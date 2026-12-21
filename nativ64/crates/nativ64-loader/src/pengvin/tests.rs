use super::*;

#[test]
fn a_fault_inside_a_guarded_call_ends_it_with_the_signal() {
    // The fault tests' handlers and image, under their lock: installing others here would move
    // their image while one of them runs.
    let (_guard, _) = crate::fault::tests::code();
    unsafe extern "C" fn null_read(_: usize) {
        // SAFETY: none: the read faults on purpose.
        let _ = unsafe { std::ptr::read_volatile(std::ptr::null::<u8>()) };
    }
    unsafe extern "C" fn fine(arg: usize) {
        // SAFETY: the test's own counter.
        unsafe { *(arg as *mut u32) += 1 };
    }
    let mut n = 0u32;
    // SAFETY: the functions hold nothing a fault would leak.
    unsafe {
        assert_eq!(crate::fault::guarded(fine, &mut n as *mut u32 as usize), Ok(()));
        assert_eq!(crate::fault::guarded(null_read, 0), Err((libc::SIGSEGV as u32, 0)));
        // The thread goes on, and the next guard works too.
        assert_eq!(crate::fault::guarded(fine, &mut n as *mut u32 as usize), Ok(()));
        assert_eq!(crate::fault::guarded(null_read, 0).map_err(|e| e.0), Err(libc::SIGSEGV as u32));
    }
    assert_eq!(n, 2);
}

#[test]
fn reads_and_writes_of_unmapped_memory_fail_instead_of_faulting() {
    let mut buf = [0u8; 4];
    assert!(!host::copy_checked(16, buf.as_mut_ptr() as usize, 4, false));
    assert!(!host::readable(16, 1));
    let src = [1u8, 2, 3, 4];
    assert!(host::copy_checked(src.as_ptr() as usize, buf.as_mut_ptr() as usize, 4, false));
    assert_eq!(buf, src);
    assert!(host::readable(src.as_ptr() as usize, 4));
}

#[test]
fn a_live_patch_checks_the_expected_bytes_and_gives_the_protection_back() {
    // SAFETY: a private page of the test.
    let page = unsafe {
        libc::mmap(std::ptr::null_mut(), 4096, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0)
    } as usize;
    unsafe {
        std::ptr::copy_nonoverlapping([0x90u8, 0x90, 0xc3].as_ptr(), page as *mut u8, 3);
        libc::mprotect(page as *mut libc::c_void, 4096, libc::PROT_READ | libc::PROT_EXEC);
    }
    assert!(host::patch_now(page, Some(&[0xcc, 0x90]), &[0x31, 0xc0]).is_err());
    assert!(host::patch_now(page, Some(&[0x90, 0x90]), &[0x31, 0xc0]).is_ok());
    // SAFETY: the page, readable.
    assert_eq!(unsafe { std::slice::from_raw_parts(page as *const u8, 3) }, &[0x31, 0xc0, 0xc3]);
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
    let line = maps.lines().find(|l| l.starts_with(&format!("{page:x}-"))).unwrap().to_owned();
    assert!(line.contains(" r-xp "), "{line}");
}

#[test]
fn keys_map_to_windows_virtual_keys() {
    assert_eq!(vk_of_usage(0x04), Some(b'A'));
    assert_eq!(vk_of_usage(0x3E), Some(0x74)); // F5
    assert_eq!(vk_of_usage(0x27), Some(b'0'));
    assert_eq!(vk_of_usage(0x62), Some(0x60));
    assert_eq!(vk_of_usage(0xE0), Some(0xA2));
    assert_eq!(vk_of_usage(0x00), None);
}

#[test]
fn an_add_on_payload_is_json_with_its_folder_quoted() {
    assert_eq!(json_string("/a \"b\"\\c"), "\"/a \\\"b\\\"\\\\c\"");
}

#[test]
fn a_mod_folder_names_a_library_inside_it() {
    let dir = std::env::temp_dir().join(format!("nativ64-pengvin-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("mod.toml"), "name = \"x\"\nlibrary = \"../evil.so\"\n").unwrap();
    assert!(library_of(&dir).is_err());
    std::fs::write(dir.join("mod.toml"), "library = \"libx.so\"\n").unwrap();
    assert!(library_of(&dir).unwrap_err().contains("missing"));
    std::fs::write(dir.join("libx.so"), b"").unwrap();
    assert_eq!(library_of(&dir).unwrap(), dir.join("libx.so"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_pad_chord_runs_its_action_and_the_mods_blocks_reach_the_pad() {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    const RB: u32 = 1 << 11;
    const Y: u32 = 1 << 5;
    static RAN: AtomicU32 = AtomicU32::new(0);
    unsafe extern "C" fn ran(_: usize, _: u32) {
        RAN.fetch_add(1, Relaxed);
    }
    let id = add_action(Action {
        owner: 63,
        id: "pad-chord-test".into(),
        label: "test".into(),
        key: KeyChord::default(),
        pad: PadChord { buttons: RB | PAD_DPAD_LEFT },
        consume: true,
        callback: Some(ran),
        user: 0,
    });
    let title = |buttons: u32, left_x: f32| {
        let mut p = Pad { buttons, left_x, ..Pad::default() };
        pad(&mut p);
        p
    };
    // RB alone is the title's; with D-pad Left it runs the action, and both stay the action's
    // until let go.
    assert_eq!(title(RB, 0.0).buttons, RB);
    assert_eq!(RAN.load(Relaxed), 0);
    assert_eq!(title(RB | PAD_DPAD_LEFT, 0.0).buttons, 0);
    assert_eq!(RAN.load(Relaxed), 1);
    // SAFETY: the action just added; is_down reads the pad's chord.
    assert!(unsafe { host::is_down_for_test(id) });
    assert_eq!(title(RB | PAD_DPAD_LEFT, 0.0).buttons, 0);
    assert_eq!(RAN.load(Relaxed), 1);
    assert_eq!(title(PAD_DPAD_LEFT, 0.0).buttons, 0);
    assert_eq!(title(0, 0.0).buttons, 0);
    assert_eq!(title(PAD_DPAD_LEFT, 0.0).buttons, PAD_DPAD_LEFT);
    // A mod's blocks: the whole pad at rest, or only the menu buttons released.
    keys::block(BLOCK_ALL_PAD);
    assert_eq!(title(PAD_A | Y, 0.5), Pad::default());
    assert_eq!(keys::pad_state(0).map(|p| (p.buttons, p.left_x)), Some((PAD_A | Y, 0.5)));
    assert_eq!(keys::pad_state(1), None);
    keys::block(BLOCK_PAD_NAV);
    let p = title(PAD_A | Y, 0.5);
    assert_eq!((p.buttons, p.left_x), (Y, 0.5));
    keys::block(0);
    assert_eq!(title(PAD_A | Y, 0.5).buttons, PAD_A | Y);
}
