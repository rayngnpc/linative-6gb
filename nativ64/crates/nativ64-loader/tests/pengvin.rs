//! Villain Wear and NSFWear, as tools/mods/build-mods.sh builds them, loaded by the host without
//! a title: they start, the add-on registers, F5 opens the studio and its picture comes back.
//! Ignored unless NATIV64_TEST_PENGVIN_DIR names the built mods folder (with villain-wear/ and
//! nsfwear/); NATIV64_TEST_PENGVIN_OUT, if set, gets the studio's picture as a PAM file.

use nativ64_loader::pengvin::{self, Input, Platform, Title};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let dest = to.join(e.file_name());
        if e.file_type().unwrap().is_dir() {
            copy_tree(&e.path(), &dest);
        } else {
            std::fs::copy(e.path(), dest).unwrap();
        }
    }
}

#[test]
#[ignore = "needs the built mods (NATIV64_TEST_PENGVIN_DIR)"]
fn villain_wear_starts_takes_nsfwear_and_shows_its_studio() {
    let Some(built) = std::env::var_os("NATIV64_TEST_PENGVIN_DIR").map(PathBuf::from) else { return };
    nativ64_loader::fault::install(0, 0);
    let root = std::env::temp_dir().join(format!("nativ64-pengvin-real-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    for name in ["villain-wear", "nsfwear", "vise"] {
        if built.join(name).is_dir() {
            copy_tree(&built.join(name), &root.join(name));
        }
    }
    pengvin::set_platform(Platform {
        output_size: Some(|| (1920, 1080)),
        notice: Some(|t, _| eprintln!("test: notice {t}")),
        cursor: Some(|v| eprintln!("test: cursor {v}")),
        ..Platform::default()
    });
    pengvin::load(&root, &["villain-wear".into(), "nsfwear".into()], Title::default());
    assert_eq!(pengvin::loaded(), vec!["villain-wear".to_owned()]);

    pengvin::input(Input::Window { width: 1920, height: 1080 });
    pengvin::input(Input::Motion { at: [960.0, 540.0], rel: [0.0, 0.0] });
    let kept_down = pengvin::input(Input::Key { usage: 0x3E, down: true, repeat: false });
    pengvin::input(Input::Key { usage: 0x3E, down: false, repeat: false });
    eprintln!("test: F5 kept from the title: {kept_down}");

    let start = Instant::now();
    let mut got = None;
    while start.elapsed() < Duration::from_secs(10) {
        if let Some(p) = pengvin::picture(1920, 1080) {
            // SAFETY: valid until the next call.
            let px = unsafe { std::slice::from_raw_parts(p.rgba, p.len) }.to_vec();
            got = Some((p.width, p.height, p.placement, px));
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let (w, h, placement, px) = got.expect("the studio's picture");
    let shown = px.chunks_exact(4).filter(|p| p[3] != 0).count();
    eprintln!("test: picture {w}x{h} at {placement:?}, {shown} pixels shown");
    assert!(shown > 1000);
    if let Some(out) = std::env::var_os("NATIV64_TEST_PENGVIN_OUT") {
        let mut f = format!("P7\nWIDTH {w}\nHEIGHT {h}\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n").into_bytes();
        f.extend_from_slice(&px);
        std::fs::write(out, f).unwrap();
    }
    pengvin::shutdown();
    let _ = std::fs::remove_dir_all(&root);
}
