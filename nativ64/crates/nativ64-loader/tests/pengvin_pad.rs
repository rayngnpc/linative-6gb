//! Villain Wear, as tools/mods/build-mods.sh builds it, driven by the gamepad through the host:
//! RB then D-pad Left opens the studio, the title gets a pad at rest while it is open, and the
//! d-pad moves inside it (its picture changes). Ignored unless NATIV64_TEST_PENGVIN_DIR names the
//! built mods folder (with villain-wear/). With NATIV64_TEST_PENGVIN_PICTURES (a downloaded
//! villain-wear-captures-cutout folder), Villain Wear must also say it shows those pictures.

use nativ64_loader::pengvin::{self, Input, Platform, Title, abi::Pad};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const RB: u32 = 1 << 11;
const A: u32 = 1 << 2;
const DOWN: u32 = 1 << 7;
const LEFT: u32 = 1 << 8;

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

/// The pad as the title gets it after the mods.
fn title_gets(buttons: u32, left_x: f32) -> Pad {
    let mut p = Pad { buttons, left_x, ..Pad::default() };
    pengvin::pad(&mut p);
    p
}

/// The studio's picture once its generation is past `after` (pixels, generation).
fn picture_after(after: u64) -> Option<(Vec<u8>, u64)> {
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(10) {
        if let Some(p) = pengvin::picture(1920, 1080).filter(|p| p.generation > after) {
            // SAFETY: valid until the next call.
            return Some((unsafe { std::slice::from_raw_parts(p.rgba, p.len) }.to_vec(), p.generation));
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    None
}

#[test]
#[ignore = "needs the built mods (NATIV64_TEST_PENGVIN_DIR)"]
fn the_pad_opens_villain_wears_studio_and_moves_in_it() {
    let Some(built) = std::env::var_os("NATIV64_TEST_PENGVIN_DIR").map(PathBuf::from) else { return };
    nativ64_loader::fault::install(0, 0);
    let root = std::env::temp_dir().join(format!("nativ64-pengvin-pad-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    copy_tree(&built.join("villain-wear"), &root.join("villain-wear"));
    // The launcher's item pictures (Mods > Item pictures), where it puts them, if the test has them.
    let data = root.join(".pengvin/data/villain-wear");
    let pictures = std::env::var_os("NATIV64_TEST_PENGVIN_PICTURES").map(PathBuf::from);
    if let Some(p) = &pictures {
        copy_tree(p, &data.join("villain-wear-captures-cutout"));
    }
    pengvin::set_platform(Platform {
        output_size: Some(|| (1920, 1080)),
        cursor: Some(|v| eprintln!("test: cursor {v}")),
        ..Platform::default()
    });
    pengvin::load(&root, &["villain-wear".into()], Title::default());
    assert_eq!(pengvin::loaded(), vec!["villain-wear".to_owned()]);
    pengvin::input(Input::Window { width: 1920, height: 1080 });

    // Closed: the title gets the pad as it is.
    assert_eq!(title_gets(A, 0.5), Pad { buttons: A, left_x: 0.5, ..Pad::default() });
    title_gets(0, 0.0);
    assert!(pengvin::picture(1920, 1080).is_none(), "no studio before the chord");

    assert_eq!(title_gets(RB, 0.0).buttons, RB);
    title_gets(RB | LEFT, 0.0);
    title_gets(0, 0.0);
    let (first, generation) = picture_after(0).expect("the studio opens from the pad");
    let shown = first.chunks_exact(4).filter(|p| p[3] != 0).count();
    eprintln!("test: studio open from the pad, {shown} pixels shown");
    assert!(shown > 1000);

    // Open: the title gets a pad at rest.
    assert_eq!(title_gets(A, 0.5), Pad::default());
    title_gets(0, 0.0);

    // The d-pad moves the selection: a later picture differs.
    let mut changed = false;
    let mut last = generation;
    for _ in 0..3 {
        title_gets(DOWN, 0.0);
        std::thread::sleep(Duration::from_millis(80));
        title_gets(0, 0.0);
        if let Some((px, g)) = picture_after(last) {
            last = g;
            if px != first {
                changed = true;
                break;
            }
        }
    }
    assert!(changed, "the studio's picture did not change after D-pad Down");
    if pictures.is_some() {
        let log = std::fs::read_to_string(data.join("villain-wear.log")).unwrap_or_default();
        let line = log.lines().find(|l| l.contains("card_capture:")).unwrap_or("(no card_capture line)");
        eprintln!("test: {line}");
        assert!(line.contains("cutouts shown from"), "Villain Wear did not read the pictures: {line}");
    }
    pengvin::shutdown();
    let _ = std::fs::remove_dir_all(&root);
}
