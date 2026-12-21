use super::*;
use nativ64_title::hle::natives::{Failure, Kind, Refusal, Value, crc32};
use nativ64_title::tables::cheats::script::{DISPLACED, Native, OWN};
use nativ64_title::tables::natives::{catalogue, index};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering::SeqCst};

static FRAME: AtomicU32 = AtomicU32::new(0);
static THREAD: AtomicI32 = AtomicI32::new(7);
static REENTER: AtomicBool = AtomicBool::new(false);
static CALLS: Mutex<Vec<(Native, Vec<u64>)>> = Mutex::new(Vec::new());
static REPLACE_DURING_COORDS: AtomicBool = AtomicBool::new(false);
static REPLACE_AFTER_FIXED: AtomicBool = AtomicBool::new(false);
static EXIT_AFTER_SET_COORDS: AtomicBool = AtomicBool::new(false);
static EXIT_DURING_COLLISION: AtomicBool = AtomicBool::new(false);
static IN_CAR: AtomicBool = AtomicBool::new(false);
static CASH_STAGE: AtomicU32 = AtomicU32::new(0);
static QUANTITY: AtomicU32 = AtomicU32::new(0);
static GROUND: AtomicBool = AtomicBool::new(false);
/// The map has no waypoint.
static NO_WAYPOINT: AtomicBool = AtomicBool::new(false);
static ALTITUDE: AtomicU32 = AtomicU32::new(0);
/// The title's game timer in milliseconds. [`next_frame`] moves it by [`TIMER_STEP`].
static TIMER: AtomicU32 = AtomicU32::new(0);
/// The step of the game timer of one frame, in milliseconds. 0: a pause.
static TIMER_STEP: AtomicU32 = AtomicU32::new(17);
/// The script thread of each call of a native, in the order of the calls.
static THREADS: Mutex<Vec<(Native, i32)>> = Mutex::new(Vec::new());
/// Set: the entity check answers that no entity exists.
static GONE: AtomicBool = AtomicBool::new(false);
/// No road node is loaded near any place.
static NO_ROAD: AtomicBool = AtomicBool::new(false);
/// The one road node of the fake title: region 5, index 1.
const ROAD_NODE: u32 = 0x0001_0005;
/// Set: the camera check answers that the script camera exists.
static CAM_ALIVE: AtomicBool = AtomicBool::new(true);
/// The handle of the script camera that the create gives.
const CAM: u64 = 0x0105;
const CAR: [u64; 2] = [0, 0xabcdef0123456789];
const PED_REF: [u64; 2] = [0x1234, 0x5678];

/// The natives this image has: those of our features before the scan. The weather's and god
/// mode's are left out, so these features stay unavailable here.
const SEEDED: &[Native] = &[Native::Ped, Native::Frame, Native::Thread, Native::Vehicle, Native::Exists,
    Native::Coords, Native::Heading, Native::Collision, Native::SetCoords, Native::SetHeading,
    Native::WaypointActive, Native::WaypointCoords, Native::Ground, Native::Loaded, Native::Inventory,
    Native::Guid, Native::Item, Native::Fixed, Native::Engine, Native::Body, Native::Tank, Native::Dirt,
    Native::GameTimer, Native::CreateCam, Native::DestroyCam, Native::CamExists, Native::SetCamActive,
    Native::SetCamCoord, Native::SetCamRot, Native::SetCamFov, Native::RenderCams, Native::Focus,
    Native::ClearFocus, Native::PauseClock, Native::Freeze, Native::Visible,
    Native::LookHeadingPitch, Native::PedDensity, Native::VehicleDensity, Native::LookInverted,
    Native::NthNode, Native::NodePosition];

/// Where the handlers lie in `.text`, one slot each, and the stubs that go on to [`fake`].
const HANDLERS_AT: u32 = 0x20000;
const SLOT: u32 = 0x100;
const STUBS_AT: u32 = 0x10000;
const STUB: u32 = 64;
/// A handler's layout: the hook site's prologue, `cmp dword [rcx+0x10], 0`, `mov rsi, rcx`,
/// `js cold`; at HOT the jump to the stub; at FORGE four bytes that give the catalogue's
/// checksum; at COLD the cold block with the id at ID_AT; int3 to the catalogue's length.
const HOT: usize = 16;
const FORGE: usize = HOT + 5;
const COLD: usize = FORGE + 4;
pub(super) const ID_AT: usize = COLD + 5;

/// A handler's entry in the image.
pub(super) fn at(n: Native) -> u32 { HANDLERS_AT + SLOT * n as u32 }
/// A handler's unwind entry.
pub(super) fn pdata_at(n: Native) -> u32 { common::PDATA.0 + 12 * n as u32 }

/// The hook site: the player ped handler's entry.
pub(super) fn site() -> common::Site {
    common::Site { set: "cheats", name: "PLAYER_PED_ID".into(), rva: at(Native::Ped),
        expect: DISPLACED.to_vec(), kind: common::Kind::Detour(vec![]) }
}

#[repr(C)]
struct Context { args: *mut u64, ret: *mut u64, argc: i32, retc: i32 }

fn replace_player() {
    let slot = cell::<u32>(PED + table().player_handle_at as u32);
    unsafe { slot.write_volatile(slot.read_volatile() ^ (1 << 22)); }
}

extern "win64" fn fake(ctx: &mut Context, index: usize) {
    let own = &OWN[index];
    let n = own.native;
    if n != Native::Ped {
        assert_eq!(ctx.argc as usize, own.argc());
        assert_eq!(ctx.retc as usize, own.retc());
        assert_eq!(ctx.args as usize % 16, 0);
        assert_eq!(ctx.ret as usize % 16, 0);
    }
    let args = unsafe { std::slice::from_raw_parts(ctx.args, ctx.argc.max(0) as usize) };
    CALLS.lock().unwrap().push((n, args.to_vec()));
    THREADS.lock().unwrap().push((n, THREAD.load(SeqCst)));
    match n {
        Native::Frame => {
            if REENTER.swap(false, SeqCst) { invoke(0); }
            unsafe { ctx.ret.write(FRAME.load(SeqCst) as u64) };
        }
        Native::Thread => unsafe { ctx.ret.write(THREAD.load(SeqCst) as u64) },
        Native::Ped => unsafe { ctx.ret.cast::<[u64; 2]>().write_unaligned(PED_REF) },
        Native::Vehicle => unsafe { ctx.ret.cast::<[u64; 2]>().write(if IN_CAR.load(SeqCst) { CAR } else { [0; 2] }) },
        Native::Inventory => {
            assert_eq!(args, PED_REF);
            unsafe { ctx.ret.write(if CASH_STAGE.load(SeqCst) == 1 { u64::MAX } else { 42 }) };
        }
        Native::Guid => {
            assert_eq!((args[0],args[2],args[3]), (42,0x7c407083,0xf8248dc6));
            assert_ne!(args[1],args[4]);
            for i in [1,4] {
                assert_eq!(args[i] % 16, 0);
                assert_eq!(unsafe { *(args[i] as *const [u64;8]) }, [0;8]);
            }
            unsafe { (args[4] as *mut u64).write(87); ctx.ret.write(u64::from(CASH_STAGE.load(SeqCst) != 2)); }
        }
        Native::Item => {
            assert_eq!(args[0], 42); assert_eq!(unsafe { *(args[1] as *const u64) }, 87);
            assert_eq!(args[2] % 16, 0);
            let buf = unsafe { &mut *(args[2] as *mut [u64;16]) }; assert_eq!(*buf, [0;16]);
            buf[6] = 0xdead_beef_0000_0000 | u64::from(QUANTITY.load(SeqCst));
            unsafe { ctx.ret.write(u64::from(CASH_STAGE.load(SeqCst) != 3)); }
        }
        Native::WaypointCoords => unsafe { ctx.ret.cast::<[f32; 4]>().write([17., 25., f32::from_bits(ALTITUDE.load(SeqCst)), 0.]) },
        Native::Ground => {
            assert_eq!(args[0], u64::from(17f32.to_bits()) | (u64::from(25f32.to_bits()) << 32));
            assert_eq!(args[1], u64::from(1000f32.to_bits()));
            assert_ne!(args[2], args[3]);
            for &ptr in &args[2..] {
                assert_eq!(ptr % 16, 0); let buf = unsafe { &mut *(ptr as *mut [f32;4]) };
                assert_eq!(*buf, [0.;4]); buf[0] = 77.;
            }
            unsafe { ctx.ret.write(u64::from(GROUND.load(SeqCst))) };
        }
        Native::WaypointActive => unsafe { ctx.ret.write(u64::from(!NO_WAYPOINT.load(SeqCst))) },
        Native::Loaded => unsafe { ctx.ret.write(1) },
        Native::LookInverted => unsafe { ctx.ret.write(1) },
        // The road: one node, its link heading pi/2 (90 degrees), unless no road is loaded.
        Native::NthNode => unsafe {
            assert_eq!(args[5], 0, "no flags");
            (args[3] as *mut f32).write(std::f32::consts::FRAC_PI_2);
            (args[4] as *mut u32).write(2);
            ctx.ret.write(if NO_ROAD.load(SeqCst) { u64::from(u32::MAX) } else { u64::from(ROAD_NODE) });
        },
        Native::NodePosition => unsafe {
            let at = if args[0] as u32 == ROAD_NODE { [12.5f32, -7.0, 31.25, f32::from_bits(0x8)] } else { [0.0; 4] };
            (args[1] as *mut [f32; 4]).write(at);
        },
        Native::Exists => unsafe { ctx.ret.write(u64::from(!GONE.load(SeqCst))) },
        Native::CreateCam => unsafe { ctx.ret.write(CAM) },
        Native::CamExists => unsafe { ctx.ret.write(u64::from(CAM_ALIVE.load(SeqCst))) },
        Native::DestroyCam | Native::SetCamActive | Native::SetCamCoord | Native::SetCamRot | Native::SetCamFov
        | Native::RenderCams | Native::Focus | Native::ClearFocus | Native::PauseClock | Native::Freeze
        | Native::Visible | Native::LookHeadingPitch | Native::PedDensity
        | Native::VehicleDensity => (),
        Native::Coords => unsafe {
            if REPLACE_DURING_COORDS.swap(false, SeqCst) {
                replace_player();
            }
            ctx.ret.cast::<[f32; 4]>().write([3.5, 4.5, 5.5, 0.0]);
        },
        Native::Heading => unsafe { ctx.ret.write(1.25f32.to_bits().into()) },
        Native::GameTimer => unsafe { ctx.ret.write(TIMER.load(SeqCst).into()) },
        Native::SetCoords if EXIT_AFTER_SET_COORDS.swap(false, SeqCst) => IN_CAR.store(false, SeqCst),
        Native::Collision if EXIT_DURING_COLLISION.swap(false, SeqCst) => IN_CAR.store(false, SeqCst),
        Native::Fixed if REPLACE_AFTER_FIXED.swap(false, SeqCst) => replace_player(),
        Native::Collision | Native::SetCoords | Native::SetHeading => (),
        Native::Fixed | Native::Engine | Native::Body | Native::Tank | Native::Dirt => (),
        Native::SetWeather | Native::ClearWeather | Native::Invincible => unreachable!("not in this image"),
    }
}

/// Sets the four bytes at `at` so that the CRC32 of `b` is `want`. The CRC32 of a message of
/// fixed length is affine in its bits, so the 32 bits solve a linear system over GF(2).
fn forge(b: &mut [u8], at: usize, want: u32) {
    b[at..at + 4].fill(0);
    let zero = crc32(b);
    let column = |bit: usize| { let mut m = b.to_vec(); m[at + bit / 8] ^= 1 << (bit % 8); crc32(&m) ^ zero };
    let columns: Vec<u32> = (0..32).map(column).collect();
    let target = zero ^ want;
    // Row r: bit j is bit r of column j; bit 32 is bit r of the target.
    let mut rows: Vec<u64> = (0..32).map(|r| (0..32).fold(u64::from(target >> r & 1) << 32,
        |a, j| a | u64::from(columns[j] >> r & 1) << j)).collect();
    for c in 0..32 {
        let p = (c..32).find(|&r| rows[r] >> c & 1 == 1).expect("a solvable system");
        rows.swap(c, p);
        for r in 0..32 { if r != c && rows[r] >> c & 1 == 1 { rows[r] ^= rows[c]; } }
    }
    let x = (0..32).fold(0u32, |a, c| a | ((rows[c] >> 32 & 1) as u32) << c);
    b[at..at + 4].copy_from_slice(&x.to_le_bytes());
    assert_eq!(crc32(b), want);
}

/// Each seeded native as a handler of the catalogue's length and checksum that tail-calls the
/// fake Win64 handler after undoing its prologue, and its unwind entry. No guest code copied.
pub(super) fn seed(code: &mut Vec<(u32, Vec<u8>)>) {
    for &n in SEEDED {
        let (i, entry) = (n as usize, at(n));
        let id = OWN[i].id;
        let e = &catalogue()[index(id).unwrap()];
        let stub = STUBS_AT + STUB * i as u32;
        let mut b = vec![0xcc; e.len as usize];
        b[..DISPLACED.len()].copy_from_slice(DISPLACED);
        b[7..16].copy_from_slice(&[0x83, 0x79, 0x10, 0x00, 0x48, 0x89, 0xce, 0x78, (COLD - HOT) as u8]);
        b[HOT] = 0xe9;
        b[HOT + 1..HOT + 5].copy_from_slice(&rel32(entry + HOT as u32 + 5, stub));
        // mov rax, [rsi]; mov rcx, id; mov [rax], rcx; jmp back after the js
        b[COLD..ID_AT].copy_from_slice(&[0x48, 0x8b, 0x06, 0x48, 0xb9]);
        b[ID_AT..ID_AT + 8].copy_from_slice(&id.to_le_bytes());
        b[ID_AT + 8..ID_AT + 13].copy_from_slice(&[0x48, 0x89, 0x08, 0xeb, (HOT as isize - (ID_AT + 13) as isize) as u8]);
        forge(&mut b, FORGE, e.crc32);
        code.push((entry, b));
        // mov rcx, rsi (the cold block overwrote rcx); add rsp, 0x30; pop rbx; pop rdi; pop rsi;
        // mov edx, i; mov rax, fake; jmp rax
        let mut c = vec![0x48, 0x89, 0xf1, 0x48, 0x83, 0xc4, 0x30, 0x5b, 0x5f, 0x5e];
        c.push(0xba); c.extend((i as u32).to_le_bytes());
        c.extend([0x48, 0xb8]); c.extend((fake as *const () as usize).to_le_bytes()); c.extend([0xff, 0xe0]);
        code.push((stub, c));
        let mut unwind = entry.to_le_bytes().to_vec();
        unwind.extend((entry + e.len).to_le_bytes());
        unwind.extend([0; 4]);
        code.push((pdata_at(n), unwind));
    }
}

fn invoke(argc: i32) {
    let mut args = [0; 9]; let mut out = [0; 4];
    let mut ctx = Context { args: args.as_mut_ptr(), ret: out.as_mut_ptr(), argc, retc: 4 };
    let f: extern "win64" fn(&mut Context) = unsafe { std::mem::transmute(image() + u64::from(at(Native::Ped))) };
    f(&mut ctx);
    assert_eq!(&out[..2], &PED_REF);
    assert_eq!((ctx.args, ctx.ret, ctx.argc, ctx.retc), (args.as_mut_ptr(), out.as_mut_ptr(), argc, 4));
}

#[test]
fn forwards_negative_argc_and_reentry_without_another_tick() {
    let _l = lock();
    invoke(0); // uses up the frame that another test left open
    CALLS.lock().unwrap().clear();
    invoke(-1);
    REENTER.store(true, SeqCst); invoke(0);
    let calls = std::mem::take(&mut *CALLS.lock().unwrap());
    assert_eq!(calls.into_iter().map(|c| c.0).collect::<Vec<_>>(),
        [Native::Ped, Native::Frame, Native::Ped, Native::Thread, Native::Ped]);
}

fn next_frame() { FRAME.fetch_add(1, SeqCst); TIMER.fetch_add(TIMER_STEP.load(SeqCst), SeqCst); invoke(0); }
fn elect() {
    FRAME.store(1, SeqCst); invoke(0);
    for _ in 0..60 { next_frame(); }
    CALLS.lock().unwrap().clear();
}
fn calls(n: Native) -> Vec<Vec<u64>> {
    CALLS.lock().unwrap().iter().filter(|(native,_)| *native == n).map(|(_,args)| args.clone()).collect()
}
fn bookmarks(name: &str) -> std::path::PathBuf {
    bookmarks_with(name, "next=10\n9=1,2,-45.5\n")
}
fn bookmarks_with(name: &str, contents: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("cheats-bookmarks.ini"), contents).unwrap();
    settings::init_vkx_menu_at(dir.join("settings.ini"), |_| {});
    press(68); press(105); press(103); press(28);
    assert!(text().contains("Save current position"));
    dir
}

#[test]
fn saves_vehicle_and_teleports_once_across_workers_preserving_saved_z() {
    let _l = lock(); elect();
    IN_CAR.store(true, SeqCst);
    let dir = bookmarks("script-bookmark");
    press(28); frame(); // the legacy reader must not pop Save
    assert!(calls(Native::Coords).is_empty());
    std::thread::spawn(next_frame).join().unwrap();
    assert_eq!(calls(Native::Coords), [vec![CAR[0],CAR[1],0]]);
    assert!(std::fs::read_to_string(dir.join("cheats-bookmarks.ini")).unwrap().contains("10=3.5e0,4.5e0,5.5e0,1.25e0"));
    for _ in 0..4 { press(108); }
    press(28); std::thread::spawn(|| invoke(0)).join().unwrap();
    assert!(calls(Native::SetCoords).is_empty(), "another worker in the same frame");
    next_frame();
    let xy = u64::from(1f32.to_bits()) | (u64::from(2f32.to_bits()) << 32);
    assert_eq!(calls(Native::Collision), [vec![xy,u64::from((-45.5f32).to_bits())]]);
    assert_eq!(calls(Native::SetCoords), [vec![CAR[0],CAR[1],xy,(-45.5f32).to_bits().into(),0,0,0,0,(-1f32).to_bits().into()]]);
    assert!(calls(Native::SetHeading).is_empty()); // optional field absent
    press(103); press(28); next_frame(); // undo, includes captured heading
    assert_eq!(calls(Native::SetHeading), [vec![CAR[0],CAR[1],1.25f32.to_bits().into()]]);
    IN_CAR.store(false, SeqCst); next_frame();
    assert!(text().contains("mover changed")); assert_eq!(calls(Native::SetCoords).len(), 2);
    press(108); press(108); // delete #9; #10 is the just-sampled position
    let path = dir.join("cheats-bookmarks.ini"); let both = std::fs::read_to_string(&path).unwrap();
    press(28); press(1); assert_eq!(std::fs::read_to_string(&path).unwrap(), both);
    press(28); press(28);
    assert_eq!(std::fs::read_to_string(path).unwrap(), "next=11\n10=3.5e0,4.5e0,5.5e0,1.25e0\n");
    press(68); std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn waypoint_probes_once_per_due_frame_and_expires_before_another_probe() {
    let _l = lock(); elect();
    let dir = bookmarks("script-waypoint"); press(108);
    for (ground, z) in [(true,12f32), (false,12.), (false,0.)] {
        CALLS.lock().unwrap().clear();
        GROUND.store(ground, SeqCst); ALTITUDE.store(z.to_bits(), SeqCst);
        press(28); next_frame();
        assert_eq!(calls(Native::WaypointCoords).len(), 1);
        assert_eq!(calls(Native::Ground).len(), 1);
        let first = calls(Native::SetCoords);
        assert_eq!(first.len(), 1); assert_eq!(first[0][3], u64::from(if ground {78f32} else {800f32}.to_bits()));
        if ground { assert!(text().contains("waypoint ground")); continue; }
        invoke(0); // another invocation on the same frame cannot advance
        std::thread::sleep(std::time::Duration::from_millis(4050));
        next_frame();
        let moves = calls(Native::SetCoords);
        if z > 1. {
            assert_eq!(moves.len(), 2); assert_eq!(moves[1][3], u64::from((z+1.).to_bits()));
            assert!(text().contains("used waypoint height"));
        } else { assert_eq!(moves.len(), 1); assert!(text().contains("no final placement")); }
        assert_eq!(calls(Native::Ground).len(), 1);
        assert_eq!(calls(Native::WaypointCoords).len(), 1);
    }
    // Continuing a job after the session creation hook is forbidden, even
    // when the new world republishes the same ped and script ID.
    press(28); next_frame();
    let count = calls(Native::SetCoords).len();
    let phases = nativ64_title::tables::hooks::hooks(HASH).unwrap().render_phases_create.unwrap();
    let restart: extern "win64" fn() -> u64 = unsafe { std::mem::transmute(image()+phases.rva as u64) };
    restart(); frame(); for _ in 0..62 { next_frame(); }
    assert_eq!(calls(Native::SetCoords).len(), count);
    press(68); std::fs::remove_dir_all(dir).unwrap();
}

/// A key pressed and let go on vkx's Cheats page, the path of the typed text.
fn type_key(code: u32) {
    glue::vkx_cheats_key(KeyEvent::Key { code, down: true });
    glue::vkx_cheats_key(KeyEvent::Key { code, down: false });
}

/// Types `text` with the keys of a US layout: digits, minus, comma, point and space.
fn type_text(text: &str) {
    for c in text.chars() {
        type_key(match c {
            '1'..='9' => 2 + (c as u32 - '1' as u32),
            '0' => 11,
            '-' => 12,
            ',' => 51,
            '.' => 52,
            ' ' => 57,
            _ => panic!("no key for {c:?}"),
        });
    }
}

#[test]
fn typed_coordinates_move_the_player_with_undo_and_without_z_probe_the_ground() {
    let _l = lock(); elect();
    IN_CAR.store(false, SeqCst); GROUND.store(true, SeqCst);
    let dir = bookmarks("script-typed");
    type_text("1"); // no row waits for text: the page ignores digits
    assert!(!text().contains("Go to coordinates:"));
    press(108); press(108); press(28);
    assert!(text().contains("Go to coordinates: _") && text().contains("Type x, y"), "{}", text());
    type_text("1"); press(28);
    assert!(text().contains("2 to 4 numbers"), "{}", text());
    // The German minus (the US slash key), the keypad minus, keypad digits and Backspace.
    type_text(",2,"); type_key(53); type_text("45.5,"); type_key(74); type_key(75); type_key(82);
    type_text("7"); type_key(14);
    assert!(text().contains("Go to coordinates: 1,2,-45.5,-40_"), "{}", text());
    CALLS.lock().unwrap().clear();
    press(28); next_frame();
    let xy = u64::from(1f32.to_bits()) | (u64::from(2f32.to_bits()) << 32);
    assert_eq!(calls(Native::SetCoords), [vec![PED_REF[0], PED_REF[1], xy, (-45.5f32).to_bits().into(), 0, 0, 0, 0, (-1f32).to_bits().into()]]);
    // -40 degrees is 320 degrees, as player.teleport wraps a heading.
    assert_eq!(calls(Native::SetHeading), [vec![PED_REF[0], PED_REF[1], 320f32.to_radians().to_bits().into()]]);
    assert!(text().contains("Moved to the coordinates."), "{}", text());
    // Undo returns to the origin, as after the other moves.
    press(108); press(28); next_frame();
    let back = u64::from(3.5f32.to_bits()) | (u64::from(4.5f32.to_bits()) << 32);
    assert_eq!(&calls(Native::SetCoords)[1][..4], &[PED_REF[0], PED_REF[1], back, 5.5f32.to_bits().into()]);
    std::thread::sleep(std::time::Duration::from_millis(250)); next_frame();
    assert!(text().contains("Teleport undone."), "{}", text());
    // Without z: the waypoint's ground probe at x and y.
    CALLS.lock().unwrap().clear();
    press(103); press(28); type_text("17 25"); press(28); next_frame();
    assert_eq!(calls(Native::Ground).len(), 1);
    assert_eq!(calls(Native::SetCoords).last().unwrap()[3], u64::from(78f32.to_bits()));
    assert!(text().contains("ground at the coordinates"), "{}", text());
    // Without ground the player goes back to the origin.
    CALLS.lock().unwrap().clear(); GROUND.store(false, SeqCst);
    press(28); type_text("17 25"); press(28); next_frame();
    assert_eq!(calls(Native::SetCoords)[0][3], u64::from(800f32.to_bits()));
    std::thread::sleep(std::time::Duration::from_millis(4050)); next_frame();
    assert_eq!(&calls(Native::SetCoords)[1][2..4], &[back, 5.5f32.to_bits().into()]);
    std::thread::sleep(std::time::Duration::from_millis(250)); next_frame();
    assert!(text().contains("Ground not found; moved back."), "{}", text());
    GROUND.store(true, SeqCst);
    // Esc ends the input and stays on the subpage.
    press(28); type_text("5"); press(1);
    assert!(!text().contains("Go to coordinates:") && text().contains("Save current position"));
    press(68); std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn the_position_refreshes_while_the_bookmarks_are_open_and_stops_when_they_close() {
    let _l = lock(); elect();
    IN_CAR.store(false, SeqCst);
    next_frame();
    assert!(calls(Native::Coords).is_empty(), "no reads while the subpage is closed");
    let dir = bookmarks("script-live");
    assert!(text().contains("Position: waiting for the game"), "{}", text());
    next_frame();
    assert_eq!(calls(Native::Coords).len(), 1);
    // The heading in degrees, as player.heading() gives it: 1.25 rad.
    assert!(text().contains("Position: 3.50, 4.50, 5.50  heading 71.6 deg"), "{}", text());
    next_frame();
    assert_eq!(calls(Native::Coords).len(), 1, "at most two reads per second");
    std::thread::sleep(std::time::Duration::from_millis(510)); next_frame();
    assert_eq!(calls(Native::Coords).len(), 2);
    press(1); // back to the list
    std::thread::sleep(std::time::Duration::from_millis(510));
    for _ in 0..3 { next_frame(); }
    assert_eq!(calls(Native::Coords).len(), 2, "no reads after the subpage closed");
    press(68); std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn one_inventory_sample_per_cash_pick_distinguishes_failure_from_zero() {
    let _l = lock(); elect();
    let dir = std::env::temp_dir().join(format!("cash-display-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap(); settings::init_vkx_menu_at(dir.join("settings.ini"), |_| {});
    press(68); press(105); for _ in 0..row("pocket_cash") { press(108); }
    for (stage, quantity, expected) in [(1,0,"n/a"), (2,0,"n/a"), (3,0,"n/a"), (0,0,"$0"), (0,u32::MAX,"$4294967295")] {
        CALLS.lock().unwrap().clear(); CASH_STAGE.store(stage, SeqCst); QUANTITY.store(quantity, SeqCst);
        press(28); frame(); assert!(calls(Native::Inventory).is_empty());
        next_frame(); next_frame();
        assert_eq!(calls(Native::Inventory).len(), 1);
        assert_eq!(calls(Native::Guid).len(), usize::from(stage != 1));
        assert_eq!(calls(Native::Item).len(), usize::from(stage != 1 && stage != 2));
        assert!(text().contains(&format!("Cash: {expected}")));
    }
    press(68); std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn instant_repair_calls_five_setters_in_order_only_in_a_vehicle() {
    let _l = lock(); elect();
    let dir = std::env::temp_dir().join(format!("script-repair-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap(); settings::init_vkx_menu_at(dir.join("settings.ini"), |_| {});
    press(68); press(105); for _ in 0..row("repair_vehicle") { press(108); }
    let setters = [Native::Fixed, Native::Engine, Native::Body, Native::Tank, Native::Dirt];
    for seated in [false,true] {
        CALLS.lock().unwrap().clear(); IN_CAR.store(seated, SeqCst);
        press(28); frame(); assert!(calls(Native::Vehicle).is_empty());
        next_frame(); next_frame();
        assert_eq!(calls(Native::Vehicle), vec![vec![PED_REF[0], PED_REF[1], 0]; if seated { 6 } else { 1 }]);
        let order: Vec<_> = CALLS.lock().unwrap().iter().filter_map(|(n,_)| setters.contains(n).then_some(*n)).collect();
        if seated {
            assert_eq!(order, setters); assert_eq!(calls(Native::Fixed), [CAR.to_vec()]);
            for n in [Native::Engine, Native::Body, Native::Tank] { assert_eq!(calls(n), [vec![CAR[0],CAR[1],1000f32.to_bits().into()]]); }
            assert_eq!(calls(Native::Dirt), [vec![CAR[0],CAR[1],0]]);
            assert!(text().contains("Vehicle repaired."));
        } else { assert!(order.is_empty()); assert!(text().contains("Get in a vehicle first")); }
    }
    IN_CAR.store(false, SeqCst); press(68); std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_replaced_player_cannot_publish_a_stale_bookmark() {
    let _l = lock(); elect();
    let dir = bookmarks("script-stale"); let path = dir.join("cheats-bookmarks.ini");
    let saved = std::fs::read(&path).unwrap();
    let handle = cell::<u32>(PED + table().player_handle_at as u32); let before = unsafe { handle.read_volatile() };
    press(28); REPLACE_DURING_COORDS.store(true, SeqCst); next_frame();
    assert_eq!(std::fs::read(&path).unwrap(), saved);
    assert_eq!(hle_cheats::request(item("bookmarks")), Err(hle_cheats::Refusal::WorldChanged));
    unsafe { handle.write_volatile(before) }; frame();
    press(68); std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn script_loss_discards_pending_picks_but_not_completed_undo_points() {
    let _l = lock(); elect();
    let dir = bookmarks("script-loss");
    for _ in 0..4 { press(108); } press(28); next_frame();
    assert_eq!(calls(Native::SetCoords).len(), 1);
    press(28); THREAD.store(9, SeqCst); // pending second teleport cannot transfer to another script
    for _ in 0..155 { next_frame(); }
    assert_eq!(calls(Native::SetCoords).len(), 1); assert!(text().contains("script context changed"));
    press(103); press(28); next_frame();
    assert_eq!(calls(Native::SetCoords).len(), 2, "new script can undo an already completed move");
    THREAD.store(7, SeqCst); FRAME.store(1, SeqCst); invoke(0); // backwards frame expires undo continuation
    CALLS.lock().unwrap().clear(); for _ in 0..62 { next_frame(); }
    assert!(calls(Native::SetCoords).is_empty());
    press(68); std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn teleport_stops_before_writing_if_the_player_changed_during_coords() {
    let _l = lock(); elect();
    let dir = bookmarks("script-stale-teleport");
    for _ in 0..4 { press(108); }
    press(28); REPLACE_DURING_COORDS.store(true, SeqCst); next_frame();
    replace_player(); frame();
    assert!(text().contains("discarded"));
    assert!(calls(Native::Collision).is_empty());
    assert!(calls(Native::SetCoords).is_empty());
    press(68); std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn repair_stops_after_the_setter_that_replaced_the_player() {
    let _l = lock(); elect();
    let dir = std::env::temp_dir().join(format!("script-stale-repair-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap(); settings::init_vkx_menu_at(dir.join("settings.ini"), |_| {});
    press(68); press(105); for _ in 0..row("repair_vehicle") { press(108); }
    IN_CAR.store(true, SeqCst); REPLACE_AFTER_FIXED.store(true, SeqCst);
    press(28); next_frame(); replace_player(); frame(); IN_CAR.store(false, SeqCst);
    assert!(text().contains("discarded"));
    assert_eq!(calls(Native::Fixed), [CAR.to_vec()]);
    for n in [Native::Engine, Native::Body, Native::Tank, Native::Dirt] { assert!(calls(n).is_empty()); }
    press(68); std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn undo_skips_heading_if_the_player_exits_between_setters() {
    let _l = lock(); elect();
    let dir = bookmarks("script-stale-heading"); IN_CAR.store(true, SeqCst);
    for _ in 0..4 { press(108); } press(28); next_frame();
    press(103); press(28); EXIT_AFTER_SET_COORDS.store(true, SeqCst); next_frame();
    assert_eq!(calls(Native::SetCoords).len(), 2);
    assert!(calls(Native::SetHeading).is_empty()); assert!(text().contains("mover changed"));
    press(68); std::fs::remove_dir_all(dir).unwrap();
}

// Start with an empty undo history even when another fixture moved the same car.
fn history_fixture(name: &str) -> std::path::PathBuf {
    let phases = nativ64_title::tables::hooks::hooks(HASH).unwrap().render_phases_create.unwrap();
    let restart: extern "win64" fn() -> u64 = unsafe { std::mem::transmute(image()+phases.rva as u64) };
    restart(); frame(); elect();
    let dir = bookmarks_with(name, "next=10\n9=1,2,-45.5,0.5\n");
    IN_CAR.store(true, SeqCst);
    for _ in 0..4 { press(108); }
    dir
}

fn assert_undo_restored_origin(dir: std::path::PathBuf) {
    IN_CAR.store(true, SeqCst); press(28); next_frame();
    let writes = calls(Native::SetCoords);
    assert_eq!(writes.len(), 2, "Undo must still have the origin");
    let xy = u64::from(3.5f32.to_bits()) | (u64::from(4.5f32.to_bits()) << 32);
    assert_eq!(&writes[1][..4], &[CAR[0], CAR[1], xy, 5.5f32.to_bits().into()]);
    IN_CAR.store(false, SeqCst); next_frame(); // cancel any remaining placement retries
    press(28); next_frame(); assert!(text().contains("No teleport to undo"));
    press(68); std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn history_remembers_a_move_whose_heading_was_cancelled() {
    let _l = lock(); let dir = history_fixture("script-partial-move");
    EXIT_AFTER_SET_COORDS.store(true, SeqCst); press(28); next_frame();
    assert_eq!(calls(Native::SetCoords).len(), 1);
    assert!(calls(Native::SetHeading).is_empty()); assert!(text().contains("mover changed"));
    press(103); // Undo
    assert_undo_restored_origin(dir);
}

#[test]
fn history_keeps_an_undo_point_when_collision_preparation_aborts() {
    let _l = lock(); let dir = history_fixture("script-unstarted-undo");
    press(28); next_frame(); press(103); // forward move, then select Undo
    EXIT_DURING_COLLISION.store(true, SeqCst); press(28); next_frame();
    assert_eq!(calls(Native::Collision).len(), 2); assert!(text().contains("mover changed"));
    assert_eq!(calls(Native::SetCoords).len(), 1, "only the forward move ran");
    assert_undo_restored_origin(dir);
}

fn bookmark_conflict(delete: bool, external: &str) {
    let _l = lock(); elect();
    let dir = bookmarks("script-book-conflict");
    let path = dir.join("cheats-bookmarks.ini");
    if delete { for _ in 0..5 { press(108); } press(28); }
    std::fs::write(&path, external).unwrap();
    press(28); next_frame();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), external);
    let panel = text();
    assert!(panel.contains(if delete { "Not deleted" } else { "Not saved" }));
    assert!(panel.contains("conflict"));
    assert!(panel.contains("Delete #9")); assert!(!panel.contains("Delete #10"));
    press(68); std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn save_preserves_a_book_corrupted_after_open() { bookmark_conflict(false, "incomplete"); }
#[test]
fn delete_preserves_a_book_corrupted_after_open() { bookmark_conflict(true, "incomplete"); }
// Different bytes, identical parsed coordinates and counter.
const EDITED: &str = "next=10\n9=1,2,-45.50\n";
#[test]
fn save_preserves_a_valid_external_edit() { bookmark_conflict(false, EDITED); }
#[test]
fn delete_preserves_a_valid_external_edit() { bookmark_conflict(true, EDITED); }

#[test]
fn the_launchers_cash_edit_raises_once_through_the_money_path_and_checks_each_step() {
    use nativ64_title::hle::cheats::edit;
    let _l = lock(); elect();
    CASH_STAGE.store(0, SeqCst); QUANTITY.store(1_000, SeqCst);
    let adds = || unsafe { cell::<u32>(ADDS).read_volatile() };
    let (before, mut seen) = (adds(), adds());
    let mut counts = Vec::new();
    edit::arm(Some(12_000_500));
    for _ in 0..edit::SETTLE + 4 * (edit::RECHECK + 4) {
        next_frame(); frame();
        if adds() != seen {
            // The fake inventory keeps what the money path gave.
            let [_, count] = unsafe { cell::<[u32; 2]>(ITEM_SEEN).read_volatile() };
            counts.push(f32::from_bits(count) as u32);
            QUANTITY.fetch_add(f32::from_bits(count) as u32, SeqCst);
            seen = adds();
        }
    }
    assert!(edit::finished());
    assert_eq!(counts, [edit::CHUNK, 1_999_500]);
    assert_eq!(adds(), before + 2);
    assert_eq!(QUANTITY.load(SeqCst), 12_000_500);
    // A balance the money path did not produce stops the edit before the next step.
    edit::arm(Some(30_000_000));
    QUANTITY.store(0, SeqCst);
    let before = adds();
    for _ in 0..edit::SETTLE + 4 * (edit::RECHECK + 4) { next_frame(); frame(); }
    assert!(edit::finished());
    assert_eq!(adds(), before + 1, "one step, then the reading did not match");
    // Lower than the balance: nothing given.
    edit::arm(Some(5)); QUANTITY.store(10, SeqCst);
    let before = adds();
    for _ in 0..edit::SETTLE + 10 { next_frame(); frame(); }
    assert!(edit::finished());
    assert_eq!(adds(), before);
    edit::arm(None);
}

#[test]
fn a_call_by_id_takes_typed_values_and_refuses_with_the_reason() {
    let _l = lock(); elect();
    let natives = hle_cheats::natives().expect("the script hook is placed");
    let id = |n: Native| OWN[n as usize].id;
    // SAFETY (each call): the fake handlers of this image, which accept any thread.
    assert_eq!(unsafe { natives.call(id(Native::Exists), &mut [Value::Entity(PED_REF)]) }, Ok(vec![Value::Bool(true)]));
    assert_eq!(calls(Native::Exists), [PED_REF.to_vec()]);
    assert_eq!(unsafe { natives.call(id(Native::Coords), &mut [Value::Entity(PED_REF), Value::Bool(false)]) },
               Ok(vec![Value::Vector([3.5, 4.5, 5.5])]));
    // Buffers: aligned zeroed copies, written back after the handler.
    GROUND.store(true, SeqCst);
    let mut args = [Value::Vector([17., 25., 1000.]), Value::Buffer(vec![0; 16]), Value::Buffer(vec![0; 16])];
    assert_eq!(unsafe { natives.call(id(Native::Ground), &mut args) }, Ok(vec![Value::Bool(true)]));
    let mut found = 77f32.to_le_bytes().to_vec();
    found.resize(16, 0);
    assert_eq!((&args[1], &args[2]), (&Value::Buffer(found.clone()), &Value::Buffer(found)));
    // Refusals, each with its reason, and nothing called.
    CALLS.lock().unwrap().clear();
    assert_eq!(unsafe { natives.call(id(Native::Exists), &mut [Value::Int(1)]) },
               Err(Refusal::WrongArguments { expected: vec![Kind::Entity], given: vec![Kind::Int] }));
    assert_eq!(unsafe { natives.call(id(Native::Ground), &mut [Value::Vector([0.; 3]), Value::Buffer(vec![0; 8]), Value::Buffer(vec![0; 16])]) },
               Err(Refusal::WrongArguments { expected: vec![Kind::Vector, Kind::Buffer(16), Kind::Buffer(16)],
                                             given: vec![Kind::Vector, Kind::Buffer(8), Kind::Buffer(16)] }));
    assert_eq!(unsafe { natives.call(0, &mut []) }, Err(Refusal::UnknownId));
    assert_eq!(unsafe { natives.call(id(Native::Inventory), &mut [Value::Entity(PED_REF)]) }, Err(Refusal::Excluded));
    assert_eq!(natives.signature(id(Native::SetWeather)), Err(Refusal::NotProven(Failure::Missing)), "not in this image");
    assert!(CALLS.lock().unwrap().is_empty());
    // Marked: the thread id reaches the running script.
    assert!(natives.signature(id(Native::Thread)).unwrap().host);
    assert!(!natives.signature(id(Native::Exists)).unwrap().host);
}

/// Without the script engine the script job's call stays the title's: the update runs, and
/// nothing of ours.
#[cfg(not(feature = "scripting"))]
#[test]
fn a_build_without_scripts_leaves_the_script_jobs_call_as_it_is() {
    let _l = lock(); elect();
    let t = table();
    assert_eq!(common::read_abs(image() + t.script_update.rva as u64, 5), t.script_update.bytes);
    CALLS.lock().unwrap().clear();
    let before = updates();
    for _ in 0..3 { script_job(0); }
    assert_eq!(updates() - before, 3);
    assert!(CALLS.lock().unwrap().is_empty());
}

#[cfg(not(feature = "scripting"))]
#[test]
fn a_build_without_scripts_refuses_a_lua_line_with_the_reason() {
    let _l = lock(); elect();
    let got = hle_cheats::remote::command("lua return 1", std::time::Duration::from_secs(1)).unwrap_err();
    assert!(got.contains("no scripts"), "{got}");
    for line in ["script status", "script stop", "script start a.lua\nx = 1"] {
        let got = hle_cheats::remote::command(line, std::time::Duration::from_secs(1)).unwrap_err();
        assert!(got.contains("no scripts"), "{line}: {got}");
    }
    assert!(hle_cheats::remote::command("check", std::time::Duration::from_secs(1)).unwrap().contains("script=no"));
}

/// The Lua console: the control folder's verb `lua`, run in the elected script tick
/// (cargo feature `scripting`).
#[cfg(feature = "scripting")]
mod lua {
    use super::*;
    use hle_cheats::remote::{ANSWER_LIMIT, LINE_LIMIT};
    use std::time::Duration;

    fn id(n: Native) -> u64 { OWN[n as usize].id }

    /// A `lua` command on its own thread, as the runner's control thread sends it, while this
    /// thread runs frames until the answer is there.
    fn lua(line: &str) -> Result<String, String> {
        let text = format!("lua {line}");
        let t = std::thread::spawn(move || hle_cheats::remote::command(&text, Duration::from_secs(5)));
        while !t.is_finished() { next_frame(); std::thread::sleep(Duration::from_millis(5)); }
        t.join().unwrap()
    }

    #[test]
    fn a_line_runs_in_the_script_tick_and_its_result_or_error_comes_back() {
        let _l = lock(); elect();
        assert_eq!(lua("1 + 2"), Ok("3".into()));
        assert!(hle_cheats::remote::command("check", Duration::from_secs(1)).unwrap().contains("script=yes"));
        // Several lines of output: the printed lines first, then the result.
        assert_eq!(lua("print('a') print('b') return 'c\\nd'"), Ok("a\nb\nc\nd".into()));
        assert_eq!(lua("x = 4"), Ok(String::new()));
        assert_eq!(lua("x * 2"), Ok("8".into()), "globals stay between lines");
        let err = lua("error('boom')").unwrap_err();
        assert!(err.contains("boom") && err.contains(":1:"), "{err}");
        let err = lua("print('before') error('late')").unwrap_err();
        assert!(err.starts_with("before\n") && err.contains("late"), "{err}");
        // A line that is too long is refused at once, without a tick.
        let long = format!("lua return '{}'", "x".repeat(LINE_LIMIT));
        let err = hle_cheats::remote::command(&long, Duration::from_secs(1)).unwrap_err();
        assert!(err.contains("bytes") && err.contains(&LINE_LIMIT.to_string()), "{err}");
        // An answer that is too long is cut, with the count of the bytes left out.
        let said = lua(&format!("string.rep('y', {})", 3 * ANSWER_LIMIT)).unwrap();
        assert!(said.len() < ANSWER_LIMIT + 100 && said.ends_with("bytes cut)"), "{}", &said[said.len() - 40..]);
        assert!(lua("").unwrap_err().contains("missing"));
    }

    #[test]
    fn entities_survive_a_round_trip_and_natives_take_typed_values() {
        let _l = lock(); elect();
        // The vehicle native's group is not known: it is not offered to scripts.
        let (ped, exists, coords, fixed, set) =
            (id(Native::Ped), id(Native::Exists), id(Native::Coords), id(Native::Fixed), id(Native::SetCoords));
        CALLS.lock().unwrap().clear();
        assert_eq!(lua(&format!("ped = native({ped:#x})")), Ok(String::new()));
        assert_eq!(lua("ped"), Ok(format!("entity({:#x}:{:#x})", PED_REF[0], PED_REF[1])));
        assert_eq!(lua(&format!("native({exists:#x}, ped)")), Ok("true".into()));
        assert_eq!(calls(Native::Exists), [PED_REF.to_vec()]);
        assert_eq!(lua(&format!("native({coords:#x}, ped, false)")), Ok("vector3(3.5, 4.5, 5.5)".into()));
        assert_eq!(lua(&format!("native({fixed:#x}, ped)")), Ok(String::new()));
        assert_eq!(calls(Native::Fixed), [PED_REF.to_vec()]);
        // A 32-bit cell takes the signed and the unsigned form of the same bits.
        assert_eq!(lua(&format!("native({set:#x}, ped, vector3(1, 2, 3), 0xffffffff, -1, false, true, 2)")), Ok(String::new()));
        let xy = u64::from(1f32.to_bits()) | (u64::from(2f32.to_bits()) << 32);
        assert_eq!(calls(Native::SetCoords), [vec![PED_REF[0], PED_REF[1], xy, 3f32.to_bits().into(), 0xffff_ffff, 0xffff_ffff, 0, 1,
                                                   2f32.to_bits().into()]]);
        // Refusals, each with its reason, and nothing called.
        let (inventory, ground, vehicle) = (id(Native::Inventory), id(Native::Ground), id(Native::Vehicle));
        CALLS.lock().unwrap().clear();
        let v = "vector3(1, 2, 3)";
        for (line, why) in [
            (format!("native({exists:#x}, 1)"), "argument 1"),
            (format!("native({exists:#x}, {v})"), "entity"),
            (format!("native({set:#x}, ped, {v}, 1 << 40, 0, false, false, 0)"), "outside"),
            (format!("native({set:#x}, ped, {v}, 1.5, 0, false, false, 0)"), "argument 3"),
            (format!("native({set:#x}, ped, {v}, 0, 0, 0, false, 0)"), "argument 5: needs a boolean"),
            (format!("native({set:#x}, ped)"), "7 arguments"),
            (format!("native({inventory:#x}, ped)"), "not offered"),
            (format!("native({vehicle:#x}, ped, 0)"), "not known"),
            (format!("native({ground:#x}, {v}, 0, 0)"), "buffer"),
            ("native(0)".to_string(), "not in the catalogue"),
        ] {
            let err = lua(&line).unwrap_err();
            assert!(err.contains(why), "{line}: {err}");
        }
        assert!(CALLS.lock().unwrap().iter().all(|(n, _)| [Native::Frame, Native::Thread, Native::Ped, Native::GameTimer].contains(n)));
    }

    #[test]
    fn wait_stands_still_while_the_title_timer_stands_still() {
        let _l = lock(); elect();
        assert_eq!(lua("done = false CreateThread(function() Wait(100) done = true end)"), Ok(String::new()));
        // A pause: the title's timer and frame counter stand still.
        TIMER_STEP.store(0, SeqCst);
        for _ in 0..30 { invoke(0); }
        // Frames that move only the frame counter: no game time either.
        for _ in 0..30 { next_frame(); }
        assert_eq!(lua("done"), Ok("false".into()));
        TIMER_STEP.store(17, SeqCst);
        for _ in 0..8 { next_frame(); }
        assert_eq!(lua("done"), Ok("true".into()));
    }

    /// The counter `name` of `script status`.
    fn counter(name: &str) -> u64 {
        let status = hle_cheats::remote::command("script status", Duration::from_secs(1)).unwrap();
        status.split_whitespace().find_map(|w| w.strip_prefix(&format!("{name}="))?.parse().ok()).unwrap_or_else(|| panic!("{status}"))
    }

    #[test]
    fn a_script_runs_in_every_frame_when_the_elected_thread_misses_frames() {
        let _l = lock(); elect();
        run("world.traffic(0.5)", 2);
        let (frames0, skipped0) = (counter("frames"), counter("skipped"));
        CALLS.lock().unwrap().clear();
        THREADS.lock().unwrap().clear();
        // The elected thread 7 calls in every third frame only; threads 9 and 11 call in each.
        for i in 0..30 {
            frame_by(if i % 3 == 0 { &[9, 7, 11] } else { &[11, 9] });
        }
        // The traffic thread sets the density once per tick.
        assert_eq!(calls(Native::PedDensity).len(), 30, "one tick in each frame, not more");
        let first: Vec<i32> = (0..30).map(|i| if i % 3 == 0 { 9 } else { 11 }).collect();
        assert_eq!(threads_of(Native::PedDensity), first, "the first thread of each frame");
        assert_eq!(counter("frames") - frames0, 30);
        assert_eq!(counter("skipped"), skipped0);
        assert!(counter("off_host") >= 30, "{}", counter("off_host"));
        clean();
    }

    /// One title frame: the script threads `threads` call the hooked native, then the script job
    /// calls the title's script update (the frame site).
    fn frame_with_job(threads: &[i32]) {
        frame_by(threads);
        script_job(0);
    }

    #[test]
    fn a_shown_camera_renders_again_in_each_tick_until_the_script_hides_it() {
        let _l = lock(); elect();
        assert_eq!(lua("cam = camera.create{ at = vector3(1, 2, 3), focus = false } cam:show()"), Ok(String::new()));
        let on = || calls(Native::RenderCams).iter().filter(|a| a[0] == 1).count();
        CALLS.lock().unwrap().clear();
        for _ in 0..5 { frame_by(&[7]); }
        assert_eq!(on(), 5);
        // Only the thread that started the rendering repeats it.
        for _ in 0..5 { frame_by(&[9]); }
        assert_eq!(on(), 5);
        lua("cam:hide()").unwrap();
        CALLS.lock().unwrap().clear();
        for _ in 0..5 { frame_by(&[7]); }
        assert_eq!(on(), 0);
        clean();
    }

    #[test]
    fn the_frame_site_holds_the_traffic_factors_in_frames_without_a_tick() {
        let _l = lock(); elect();
        let call = common::read_abs(image() + table().script_update.rva as u64, 5);
        assert!(call[0] == 0xE8 && call != table().script_update.bytes, "the job's call names the frame site: {call:02x?}");
        run("world.traffic(0.5)", 2);
        let (site0, held0, updates0) = (counter("site"), counter("held"), updates());
        CALLS.lock().unwrap().clear();
        // In every third frame no script thread calls the hooked native: no tick.
        for i in 0..30 {
            frame_with_job(if i % 3 == 0 { &[] } else { &[9] });
        }
        assert_eq!(updates() - updates0, 30, "the title's update runs in each frame, before the site");
        let ped = calls(Native::PedDensity);
        let vehicle = calls(Native::VehicleDensity);
        // 20 ticks and 30 writes of the site: the factor is set in each of the 30 frames.
        assert_eq!((ped.len(), vehicle.len()), (50, 50));
        assert!(ped.iter().chain(&vehicle).all(|a| a == &vec![bits(0.5)]), "{ped:?}");
        assert_eq!((counter("site") - site0, counter("held") - held0), (30, 30));
        // The script ends the factor: the hold ends at the end of the next tick.
        assert_eq!(lua("world.traffic(nil)"), Ok(String::new()));
        frame_with_job(&[9]);
        CALLS.lock().unwrap().clear();
        for i in 0..6 {
            frame_with_job(if i % 2 == 0 { &[] } else { &[9] });
        }
        assert!(calls(Native::PedDensity).is_empty() && calls(Native::VehicleDensity).is_empty());
        // A stop ends the hold at once, before any further tick.
        run("world.traffic(0)", 2);
        assert_eq!(ctl("script stop".into()), Ok("stopped w.lua".into()));
        CALLS.lock().unwrap().clear();
        for _ in 0..3 { frame_with_job(&[]); }
        assert!(calls(Native::PedDensity).is_empty() && calls(Native::VehicleDensity).is_empty());
        // In a pause the update and the site run as well.
        let before = updates();
        script_job(1);
        assert_eq!(updates() - before, 1);
    }

    #[test]
    fn a_native_called_by_id_waits_for_the_elected_thread() {
        let _l = lock(); elect();
        // The catalogue has no host mark for RENDER_SCRIPT_CAMS.
        let render = id(Native::RenderCams);
        run(&format!("CreateThread(function() Wait(1000) native({render:#x}, true, false, 0, true, false, 0) end)"), 0);
        THREADS.lock().unwrap().clear();
        for _ in 0..70 { frame_by(&[9]); }
        assert!(threads_of(Native::RenderCams).is_empty(), "not on another thread");
        frame_by(&[9, 7]);
        assert_eq!(threads_of(Native::RenderCams), [7]);
    }

    #[test]
    fn a_call_on_the_host_script_waits_for_the_elected_thread_and_its_undo_runs_there() {
        let _l = lock(); elect();
        // The create comes after 1 s of game time: in the frames of thread 9 below.
        run("CreateThread(function() Wait(1000) cam = cam_create(1, false) while true do Wait(0) cam_coord(cam, vector3(1, 2, 3)) end end)", 0);
        THREADS.lock().unwrap().clear();
        for _ in 0..70 { frame_by(&[9]); }
        assert!(calls(Native::CreateCam).is_empty(), "not on another thread");
        frame_by(&[9, 7]);
        assert_eq!(threads_of(Native::CreateCam), [7]);
        // The setter has no owner check: it runs on the first thread of each frame.
        for _ in 0..4 { frame_by(&[9, 7]); }
        assert_eq!(threads_of(Native::SetCamCoord), [9, 9, 9, 9]);
        // The stop: the undo of the camera runs on the elected thread only.
        THREADS.lock().unwrap().clear();
        assert_eq!(ctl("script stop".into()), Ok("stopped w.lua".into()));
        for _ in 0..3 { frame_by(&[9]); }
        frame_by(&[9, 7]);
        assert_eq!(threads_of(Native::DestroyCam), [7]);
        assert!(threads_of(Native::CamExists).iter().all(|&t| t == 7));
        // A line on the console runs on the elected thread: no wait there.
        assert_eq!(lua(&format!("native({:#x})", id(Native::Thread))), Ok("7".into()));
    }

    #[test]
    fn the_game_time_follows_the_title_timer_across_missed_frames_and_its_wrap() {
        let _l = lock(); elect();
        TIMER.store(u32::MAX - 30, SeqCst);
        run("CreateThread(function() Wait(0) local a = GetGameTimer() for i = 1, 4 do Wait(0) end d = GetGameTimer() - a end)", 0);
        // Four ticks; frames without any script thread lose no game time.
        frame_by(&[7]);
        frame_by(&[9]);
        frame_by(&[]);
        frame_by(&[7]);
        frame_by(&[]);
        frame_by(&[]);
        frame_by(&[9]);
        frame_by(&[7]);
        assert_eq!(lua("d"), Ok("119".into()), "7 frames of 17 ms");
        assert!(counter("skipped") >= 3, "the frames without a script thread");
    }

    #[test]
    fn natives_on_the_host_script_run_and_a_new_host_thread_is_recorded() {
        let _l = lock(); elect();
        let thread = id(Native::Thread);
        assert_eq!(lua(&format!("native({thread:#x})")), Ok("7".into()));
        let before = hle_cheats::lua_host_thread();
        assert_eq!(before.last, Some(7));
        THREAD.store(9, SeqCst);
        for _ in 0..155 { next_frame(); }
        assert_eq!(lua(&format!("native({thread:#x})")), Ok("9".into()));
        let after = hle_cheats::lua_host_thread();
        assert_eq!((after.first, after.last, after.changes), (before.first, Some(9), before.changes + 1));
        THREAD.store(7, SeqCst);
        elect();
    }

    /// Any command with its own thread, as the runner's control thread sends it, while this thread
    /// runs frames until the answer is there.
    fn ctl(text: String) -> Result<String, String> {
        let t = std::thread::spawn(move || hle_cheats::remote::command(&text, Duration::from_secs(5)));
        while !t.is_finished() { next_frame(); std::thread::sleep(Duration::from_millis(5)); }
        t.join().unwrap()
    }
    fn start(name: &str, source: &str) -> Result<String, String> { ctl(format!("script start {name}\n{source}")) }
    /// The state word of `script status`.
    fn state() -> String {
        let status = hle_cheats::remote::command("script status", Duration::from_secs(1)).unwrap();
        status.split_whitespace().find_map(|w| w.strip_prefix("state=")).unwrap().to_owned()
    }
    fn frames(n: usize) { for _ in 0..n { next_frame(); } }
    /// Ends a script that another test left, and gives the number of the last log line.
    fn clean() -> u64 {
        ctl("script stop".into()).unwrap();
        let log = hle_cheats::remote::command("script log", Duration::from_secs(1)).unwrap();
        log.lines().last().map_or(0, |l| l.split(' ').next().unwrap().parse().unwrap())
    }

    #[test]
    fn a_script_file_starts_reloads_and_stops_without_a_restart() {
        let _l = lock(); elect();
        let base = clean();
        assert_ne!(state(), "running");
        let first = "CreateThread(function() while true do Wait(0) print('one') end end)";
        assert_eq!(start("run.lua", first), Ok("started run.lua".into()));
        frames(3);
        let status = hle_cheats::remote::command("script status", Duration::from_secs(1)).unwrap();
        assert!(status.starts_with("file=run.lua state=running threads=1 ticks="), "{status}");
        let log = hle_cheats::remote::command(&format!("script log {base}"), Duration::from_secs(1)).unwrap();
        assert!(log.lines().all(|l| l.split_once(' ').is_some_and(|(n, t)| n.parse::<u64>().is_ok() && t == "one")) && log.lines().count() >= 2, "{log}");
        let last: u64 = log.lines().last().unwrap().split(' ').next().unwrap().parse().unwrap();
        // A second start of the file replaces its script. Another file runs at the same time.
        assert_eq!(start("run.lua", first), Ok("started run.lua again".into()));
        let second = first.replace("one", "two");
        assert_eq!(start("other.lua", &second), Ok("started other.lua".into()));
        let status = hle_cheats::remote::command("script status", Duration::from_secs(1)).unwrap();
        assert!(status.starts_with("file=other.lua state=running") && status.contains("\nfile=run.lua state=running"), "{status}");
        frames(2);
        assert_eq!(ctl("script stop run.lua".into()), Ok("stopped run.lua".into()));
        assert_eq!(ctl("script stop run.lua".into()), Ok("run.lua is not running".into()));
        frames(2);
        let log = hle_cheats::remote::command(&format!("script log {last}"), Duration::from_secs(1)).unwrap();
        // Both scripts printed, with their names. The one that still runs prints after it.
        assert!(log.contains("run.lua: one") && log.contains("other.lua: two"), "{log}");
        assert!(log.lines().last().unwrap().ends_with(" two") && log.contains(" two"), "{log}");
        // A reload runs the changed text; another file name is refused.
        assert!(ctl(format!("script reload x.lua\n{first}")).unwrap_err().contains("other.lua"));
        assert_eq!(ctl(format!("script reload other.lua\n{}", second.replace("two", "three"))), Ok("reloaded other.lua".into()));
        frames(2);
        assert!(hle_cheats::remote::command(&format!("script log {base}"), Duration::from_secs(1)).unwrap().lines().last().unwrap().ends_with(" three"));
        assert_eq!(ctl("script stop".into()), Ok("stopped other.lua".into()));
        assert_eq!(state(), "stopped");
        assert_eq!(ctl("script stop".into()), Ok("no script is running".into()));
        let count = hle_cheats::remote::command("script log", Duration::from_secs(1)).unwrap().lines().count();
        frames(3);
        assert_eq!(hle_cheats::remote::command("script log", Duration::from_secs(1)).unwrap().lines().count(), count, "a stopped script prints no more");
    }

    /// A benchmark script through the real script tick: its sections, picture and end reach the
    /// event queue in order, and the picture waits for the control thread's record.
    #[test]
    fn a_benchmark_script_sends_its_sections_and_waits_for_its_picture() {
        let _l = lock(); elect();
        clean();
        hle_cheats::events::enable();
        hle_cheats::events::drain();
        let source = "bench.note('n') bench.measure('still', 0.05) bench.shot('end') bench.measure('after', 0.02)";
        assert_eq!(start("b.lua", source), Ok("started b.lua".into()));
        let mut seen: Vec<String> = Vec::new();
        let mut photo_at = None;
        for i in 0..400 {
            next_frame();
            std::thread::sleep(Duration::from_millis(3));
            seen.extend(hle_cheats::events::drain());
            if photo_at.is_none() && seen.iter().any(|l| l.contains("\"shot\"")) {
                photo_at = Some(i);
            }
            // The control thread of the runner takes the picture some frames after the request.
            if photo_at.is_some_and(|at| i == at + 10) { hle_cheats::events::photo_done("script-end", 0); }
            if seen.iter().any(|l| l.contains("script_end")) { break; }
        }
        let kinds: Vec<&str> = seen.iter().map(|l| l.split("\"kind\":\"").nth(1).unwrap().split('"').next().unwrap()).collect();
        assert_eq!(kinds, ["note", "section_begin", "section_end", "shot", "section_begin", "section_end", "script_end"], "{seen:?}");
        assert!(seen[6].contains("\"reason\":\"finished\"") && seen[6].contains("b.lua"), "{}", seen[6]);
        assert!(seen[3].contains("\"name\":\"script-end\""), "the launcher takes the picture under this name: {}", seen[3]);
        // Each time is later than the one before.
        let t = |l: &String| l.split("\"t\":").nth(1).unwrap().split(',').next().unwrap().parse::<f64>().unwrap();
        assert!(seen.windows(2).all(|w| t(&w[0]) <= t(&w[1])), "{seen:?}");
        assert!(t(&seen[2]) - t(&seen[1]) >= 0.05, "the section lasted its seconds");
        assert!(t(&seen[4]) > t(&seen[3]), "the next section began after the picture request");
        // The Lua console has the library too.
        assert_eq!(lua("type(bench.measure)"), Ok("function".into()));
    }

    #[test]
    fn an_error_stops_the_script_and_status_names_file_line_and_text() {
        let _l = lock(); elect(); clean();
        let src = "CreateThread(function() Wait(30)\n error('boom') end)\nCreateThread(function() while true do Wait(0) end end)";
        assert_eq!(start("bad.lua", src), Ok("started bad.lua".into()));
        for _ in 0..40 { next_frame(); std::thread::sleep(Duration::from_millis(2)); }
        assert_eq!(state(), "failed");
        let status = hle_cheats::remote::command("script status", Duration::from_secs(1)).unwrap();
        assert!(status.contains("threads=0") && status.contains("ended=error") && status.contains("last error: ") && status.contains("bad.lua:2:") && status.contains("boom"), "{status}");
        // A main chunk that fails is the answer of the start.
        let err = start("early.lua", "x = 1\nerror('early')").unwrap_err();
        assert!(err.contains("early.lua:2:") && err.contains("early"), "{err}");
        // An endless loop ends the script with the limit.
        assert_eq!(start("loop.lua", "CreateThread(function() Wait(0)\n while true do end end)"), Ok("started loop.lua".into()));
        frames(2);
        let status = hle_cheats::remote::command("script status", Duration::from_secs(1)).unwrap();
        assert!(status.contains("ended=limit") && status.contains("time limit") && status.contains("loop.lua:2"), "{status}");
    }

    #[test]
    fn a_new_player_ends_a_running_script() {
        let _l = lock(); elect(); clean();
        assert_eq!(start("w.lua", "CreateThread(function() while true do Wait(0) end end)"), Ok("started w.lua".into()));
        assert_eq!(state(), "running");
        let handle = cell::<u32>(PED + table().player_handle_at as u32); let before = unsafe { handle.read_volatile() };
        replace_player(); frame(); frame();
        unsafe { handle.write_volatile(before) }; frame(); elect();
        let status = hle_cheats::remote::command("script status", Duration::from_secs(1)).unwrap();
        assert!(status.contains("state=stopped") && status.contains("ended=player-change"), "{status}");
        assert!(hle_cheats::remote::command("script log", Duration::from_secs(1)).unwrap().contains("w.lua stopped: the player or the world changed"));
    }

    #[test]
    fn script_commands_are_checked_before_they_queue() {
        let _l = lock(); elect();
        for (line, why) in [("script start x.lua", "content"), ("script start ../x.lua\nx = 1", "file name"), ("script", "missing")] {
            let err = hle_cheats::remote::command(line, Duration::from_secs(1)).unwrap_err();
            assert!(err.contains(why), "{line}: {err}");
        }
    }

    /// In a child process: no engine and no native call of the console before the first line;
    /// after it, one timer read per frame.
    #[test]
    fn nothing_runs_before_the_first_line() {
        if common::scenario().as_deref() != Some("lua-off") {
            let out = common::in_child("script::lua::nothing_runs_before_the_first_line", "lua-off", &[]);
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
            assert!(String::from_utf8_lossy(&out.stdout).contains("1 passed"), "the child ran no test");
            return;
        }
        let _l = lock(); elect();
        for _ in 0..10 { next_frame(); }
        assert!(!hle_cheats::lua_started());
        assert!(calls(Native::GameTimer).is_empty());
        assert_eq!(lua("1"), Ok("1".into()));
        assert!(hle_cheats::lua_started());
        CALLS.lock().unwrap().clear();
        for _ in 0..3 { next_frame(); }
        assert_eq!(calls(Native::GameTimer).len(), 3);
    }

    /// The ways a script ends in the title.
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum End { Stop, Reload, Replace, Error, Limit, Finished, PlayerChange, HostChange }

    /// A script that makes each kind of change of the own library once, then runs `body` in a
    /// thread. The clock reads 09:10:11 before it.
    fn changes(body: &str) -> String {
        format!("cam = cam_create(0x019286a9, false)
cam_render(true, 0)
focus_at(vector3(1, 2, 3), vector3(0, 0, 0))
clock_pause(true)
ped = native({ped:#x})
entity_freeze(ped, true)
entity_visible(ped, false)
clock_set(12, 30)
defer(function() print('deferred ran') end)
CreateThread(function() {body} end)", ped = id(Native::Ped))
    }

    /// The natives that undo a change, in the order of the calls.
    fn undo_calls() -> Vec<(Native, Vec<u64>)> {
        const UNDO: [Native; 7] = [Native::DestroyCam, Native::CamExists, Native::RenderCams, Native::ClearFocus,
                                   Native::PauseClock, Native::Freeze, Native::Visible];
        // A shown camera starts the rendering again in each tick: these calls are no undo.
        CALLS.lock().unwrap().iter().filter(|(n, a)| UNDO.contains(n) && !(*n == Native::RenderCams && a[0] == 1)).cloned().collect()
    }

    fn log_since(n: u64) -> String {
        hle_cheats::remote::command(&format!("script log {n}"), Duration::from_secs(1)).unwrap()
    }

    /// The clock that the title's setter was given last.
    fn clock_seen() -> [i32; 3] { unsafe { cell::<[i32; 3]>(CLOCK_SEEN).read_volatile() } }

    /// Ends the script of [`changes`] by `end` and gives the undo calls after the end.
    fn end_by(end: End) -> (Vec<(Native, Vec<u64>)>, String) {
        let base = clean();
        frames(2);
        unsafe { cell::<[i32; 3]>(table().clock as u32).write_volatile([9, 10, 11]) };
        let body = match end {
            End::Error => "Wait(50) error('boom')",
            End::Limit => "Wait(50) while true do end",
            End::Finished => "Wait(50)",
            _ => "while true do Wait(0) end",
        };
        assert_eq!(start("u.lua", &changes(body)), Ok("started u.lua".into()), "{end:?}");
        frame();
        assert_eq!(clock_seen(), [12, 30, 0], "{end:?}: the clock set ran at the title thread's update");
        let status = hle_cheats::remote::command("script status", Duration::from_secs(1)).unwrap();
        assert!(status.contains(" undo=8"), "{end:?}: {status}");
        CALLS.lock().unwrap().clear();
        let reason = match end {
            End::Stop => { assert_eq!(ctl("script stop".into()), Ok("stopped u.lua".into())); "stop" }
            End::Reload => { assert_eq!(ctl("script reload u.lua\nprint('new')".into()), Ok("reloaded u.lua".into())); "reload" }
            End::Replace => { assert_eq!(start("u.lua", "print('new')"), Ok("started u.lua again".into())); "replace" }
            End::Error | End::Limit | End::Finished => {
                for _ in 0..30 { next_frame(); std::thread::sleep(Duration::from_millis(2)); }
                match end { End::Error => "error", End::Limit => "limit", _ => "finished" }
            }
            End::PlayerChange => {
                GONE.store(true, SeqCst);
                let handle = cell::<u32>(PED + table().player_handle_at as u32); let before = unsafe { handle.read_volatile() };
                replace_player(); frame(); frame();
                unsafe { handle.write_volatile(before) }; frame();
                // The election starts again after the new world; the undo runs at its first tick.
                frames(70);
                GONE.store(false, SeqCst);
                "player-change"
            }
            End::HostChange => {
                THREAD.store(9, SeqCst);
                frames(155);
                THREAD.store(7, SeqCst);
                "host-change"
            }
        };
        frame();
        let log = log_since(base);
        let status = hle_cheats::remote::command("script status", Duration::from_secs(1)).unwrap();
        // A reload or a replace shows the new script, which finished at once.
        if !matches!(end, End::Reload | End::Replace) {
            assert!(status.contains(&format!("ended={reason}")), "{end:?}: {status}");
        }
        assert!(log.contains("deferred ran"), "{end:?}: {log}");
        let calls = undo_calls();
        if end == End::HostChange { elect(); }
        (calls, log)
    }

    #[test]
    fn every_end_undoes_camera_focus_clock_and_player_changes() {
        let _l = lock(); elect();
        let ped = |flag: u64| vec![PED_REF[0], PED_REF[1], flag];
        let all = vec![
            (Native::Visible, ped(1)), (Native::Freeze, ped(0)),
            (Native::PauseClock, vec![0]), (Native::ClearFocus, vec![]), (Native::RenderCams, vec![0; 6]),
            (Native::CamExists, vec![CAM]), (Native::DestroyCam, vec![CAM, 0]),
        ];
        for end in [End::Stop, End::Reload, End::Replace, End::Error, End::Limit, End::Finished] {
            let (calls, log) = end_by(end);
            assert_eq!(calls, all, "{end:?}: in reverse order, each once");
            frame();
            assert_eq!(clock_seen(), [9, 10, 0], "{end:?}: the clock before the script, to the minute");
            assert!(log.contains("undo: 8 ran, 0 dropped, 0 failed"), "{end:?}: {log}");
        }
        // A new player: the entries that need the player or its ped are dropped with a log line.
        let (calls, log) = end_by(End::PlayerChange);
        assert_eq!(calls, all[2..].to_vec(), "{log}");
        assert!(log.contains("undo frozen entity: dropped") && log.contains("undo hidden entity: dropped"), "{log}");
        assert!(log.contains("undo: 5 ran, 2 dropped, 0 failed"), "{log}");
        assert_eq!(clock_seen(), [12, 30, 0], "the clock of the old world is not set in the new one");
        // A new host thread: the camera goes by the search of every script thread; the rendering
        // and the clock pause belong to the old thread and are reported.
        let (calls, log) = end_by(End::HostChange);
        assert_eq!(calls, vec![all[0].clone(), all[1].clone(), all[3].clone(),
                               (Native::CamExists, vec![CAM]), (Native::DestroyCam, vec![CAM, 1])], "{log}");
        assert!(log.contains("host context changed from 7 to 9"), "{log}");
        assert!(log.contains("undo rendering of script cameras: lost, it belongs to host context 7"), "{log}");
        assert!(log.contains("undo clock pause: lost, it belongs to host context 7"), "{log}");
        assert!(log.contains("undo: 6 ran, 2 dropped, 0 failed"), "{log}");
        let status = hle_cheats::remote::command("script status", Duration::from_secs(1)).unwrap();
        assert!(status.contains("ended=host-change") && status.contains("last error: the host context changed"), "{status}");
    }

    #[test]
    fn a_camera_that_the_title_freed_is_not_destroyed_again() {
        let _l = lock(); elect(); clean();
        assert_eq!(start("c.lua", "cam_create(1, true)\nCreateThread(function() while true do Wait(0) end end)"), Ok("started c.lua".into()));
        CAM_ALIVE.store(false, SeqCst);
        CALLS.lock().unwrap().clear();
        assert_eq!(ctl("script stop".into()), Ok("stopped c.lua".into()));
        frame();
        CAM_ALIVE.store(true, SeqCst);
        assert_eq!(undo_calls(), vec![(Native::CamExists, vec![CAM])]);
    }

    #[test]
    fn own_functions_refuse_what_they_cannot_do_and_leave_no_entry() {
        let _l = lock(); elect(); clean();
        for (line, why) in [
            ("weather_set('rain')", "weather_set: weather is not available"),
            ("weather_set('snow')", "is not one of"),
            ("clock_set(24, 0)", "hour 24"),
            ("cam_create(1)", "takes 2 arguments"),
            ("entity_freeze(1, true)", "argument 1: needs an entity"),
            // A camera of the title is not the script's to change.
            ("cam_fov(77, 50.0)", "was not made by cam_create"),
            ("cam_active(77, true)", "was not made by cam_create"),
            // NaN or an infinity never reaches the title.
            ("cam_fov(77, 0/0)", "needs a finite number"),
            ("cam_coord(77, vector3(1e39, 0, 0))", "needs a finite number"),
        ] {
            let err = lua(&format!("local x = {line}")).unwrap_err();
            assert!(err.contains(why), "{line}: {err}");
        }
        let status = hle_cheats::remote::command("script status", Duration::from_secs(1)).unwrap();
        assert!(!status.contains("undo="), "{status}");
        // A raw native by id has no undo; the camera's group is not offered by id.
        let err = lua(&format!("native({:#x}, 1, false)", id(Native::CreateCam))).unwrap_err();
        assert!(err.contains("not known"), "{err}");
    }

    /// Starts `source` as a script after the end of any other, and runs `n` frames.
    fn run(source: &str, n: usize) {
        clean();
        frames(2);
        CALLS.lock().unwrap().clear();
        assert_eq!(start("w.lua", source), Ok("started w.lua".into()));
        frames(n);
    }

    fn bits(f: f32) -> u64 { u64::from(f.to_bits()) }

    #[test]
    fn the_clock_reads_and_sets_with_the_range_in_the_error_text() {
        let _l = lock(); elect(); clean();
        unsafe { cell::<[i32; 3]>(table().clock as u32).write_volatile([9, 10, 11]) };
        assert_eq!(lua("world.time()"), Ok("9\t10".into()));
        for (line, why) in [
            ("world.time(24, 0)", "hour must be a whole number from 0 to 23, got 24"),
            ("world.time(12, 60)", "minute must be a whole number from 0 to 59"),
            ("world.time(12.5, 0)", "hour must be a whole number"),
            ("world.time('x', 0)", "hour must be a finite number"),
            ("world.weather(5)", "needs a name"),
            ("world.weather('rain')", "weather is not available"),
        ] {
            let err = lua(line).unwrap_err();
            assert!(err.contains(why), "{line}: {err}");
        }
        run("world.time(13, 5) CreateThread(function() while true do Wait(0) end end)", 2);
        frame();
        assert_eq!(clock_seen(), [13, 5, 0], "the set runs at the title thread's update");
        clean();
        frames(2);
        frame();
        assert_eq!(clock_seen(), [9, 10, 0], "the time from before the script");
    }

    #[test]
    fn a_frozen_clock_waits_for_the_set_and_is_released_at_the_end() {
        let _l = lock(); elect();
        run("CreateThread(function() world.time(12, 0, { freeze = true }) print('frozen') while true do Wait(0) end end)", 20);
        let pauses = calls(Native::PauseClock);
        assert_eq!(pauses, [vec![1]]);
        assert!(log_since(0).contains("frozen"));
        CALLS.lock().unwrap().clear();
        clean();
        frames(2);
        assert_eq!(calls(Native::PauseClock), [vec![0]], "the pause ends with the script");
    }

    #[test]
    fn the_view_takes_degrees_and_gives_radians_to_the_gameplay_camera() {
        let _l = lock(); elect();
        run("player.look(90, 10) player.look(270) player.look(-450, -90)", 2);
        let rad = |d: f64| bits(d.to_radians() as f32);
        let one = bits(1.0);
        assert_eq!(calls(Native::LookHeadingPitch), [
            vec![rad(90.), rad(10.), one, 0],
            vec![rad(-90.), 0, one, 0],
            vec![rad(-90.), rad(-90.), one, 0],
        ]);
        for (line, why) in [
            ("player.look(0, 91)", "pitch must be from -90 to 90 degrees, got 91"),
            ("player.look(0 / 0)", "heading must be a finite number"),
            ("player.look()", "heading must be a finite number"),
        ] {
            assert!(lua(line).unwrap_err().contains(why), "{line}");
        }
    }

    #[test]
    fn the_position_and_heading_come_from_the_title_in_degrees() {
        let _l = lock(); elect(); clean();
        assert_eq!(lua("player.position()"), Ok("vector3(3.5, 4.5, 5.5)".into()));
        // The title's heading native gives 1.25 rad here.
        assert_eq!(lua("string.format('%.3f', player.heading())"), Ok("71.620".into()));
    }

    #[test]
    fn a_line_places_the_player_through_the_checked_script_path_and_asks_loaded() {
        let _l = lock(); elect(); clean();
        CALLS.lock().unwrap().clear();
        assert_eq!(lua("player_place(vector3(1, 2, -45.5), 90)"), Ok(String::new()));
        let xy = u64::from(1f32.to_bits()) | (u64::from(2f32.to_bits()) << 32);
        let z = u64::from((-45.5f32).to_bits());
        assert_eq!(calls(Native::Collision), [vec![xy, z]]);
        assert_eq!(calls(Native::SetCoords), [vec![PED_REF[0], PED_REF[1], xy, z, 0, 0, 0, 0, (-1f32).to_bits().into()]]);
        assert_eq!(calls(Native::SetHeading), [vec![PED_REF[0], PED_REF[1], 90f32.to_radians().to_bits().into()]]);
        // the fake's Coords answer 3.5 4.5 5.5
        assert_eq!(lua("player_loaded()"), Ok("true\tvector3(3.5, 4.5, 5.5)".into()));
        // A value that is not finite is refused before a call.
        CALLS.lock().unwrap().clear();
        for (line, why) in [
            ("player_place(vector3(1, 2, 0 / 0), 0)", "z NaN is not a finite number"),
            ("player_place(vector3(1, 2, 1 / 0), 0)", "z inf is not a finite number"),
            ("player_place(vector3(1, 2, 3), 0 / 0)", "heading NaN is not a finite number"),
        ] {
            let err = lua(line).unwrap_err();
            assert!(err.contains(why), "{line}: {err}");
        }
        assert!(calls(Native::SetCoords).is_empty());
        clean();
    }

    #[test]
    fn the_look_settings_come_from_the_title() {
        let _l = lock(); elect(); clean();
        // The fake handler has no reader of the setting: left and right count as normal.
        assert_eq!(lua("input.inverted().stick.y"), Ok("true".into()));
        assert_eq!(lua("input.inverted().stick.x"), Ok("false".into()));
        assert_eq!(lua("input.inverted().mouse.x"), Ok("false".into()));
    }

    #[test]
    fn the_ground_is_a_height_or_nil_and_a_move_that_stays_has_no_undo() {
        let _l = lock(); elect(); clean();
        let before = GROUND.swap(true, SeqCst);
        assert_eq!(lua("player.ground(vector3(17, 25, 1000))"), Ok("77.0".into()));
        GROUND.store(false, SeqCst);
        assert_eq!(lua("player.ground(vector3(17, 25, 1000))"), Ok("nil".into()));
        GROUND.store(before, SeqCst);
        assert_eq!(lua("player_place(vector3(1, 2, 3), 90, true)"), Ok(String::new()));
        CALLS.lock().unwrap().clear();
        clean();
        assert!(calls(Native::SetCoords).is_empty(), "the player stays");
    }

    #[test]
    fn a_line_that_a_world_change_drops_is_refused_and_never_moves() {
        let _l = lock(); elect(); clean();
        CALLS.lock().unwrap().clear();
        let handle = cell::<u32>(PED + table().player_handle_at as u32); let before = unsafe { handle.read_volatile() };
        let t = std::thread::spawn(|| hle_cheats::remote::command("lua player_place(vector3(5, 6, 7), 0)", Duration::from_secs(5)));
        while !t.is_finished() { replace_player(); frame(); std::thread::sleep(Duration::from_millis(5)); }
        let got = t.join().unwrap();
        unsafe { handle.write_volatile(before) }; frame(); elect();
        assert!(calls(Native::SetCoords).is_empty());
        assert!(got == Err("the player or the world changed before the command ran".into())
            || got == Err(hle_cheats::Refusal::WorldChanged.text().into()), "{got:?}");
        // The script context changes before the pick runs.
        let t = std::thread::spawn(|| hle_cheats::remote::command("lua player_place(vector3(5, 6, 7), 0)", Duration::from_secs(5)));
        THREAD.store(9, SeqCst);
        while !t.is_finished() { next_frame(); std::thread::sleep(Duration::from_millis(2)); }
        THREAD.store(7, SeqCst);
        assert_eq!(t.join().unwrap(), Err("the script context changed before the command ran".into()));
        assert!(calls(Native::SetCoords).is_empty());
        elect();
    }

    /// One title frame in which the script threads `threads` call the hooked native, in this order.
    fn frame_by(threads: &[i32]) {
        FRAME.fetch_add(1, SeqCst);
        TIMER.fetch_add(TIMER_STEP.load(SeqCst), SeqCst);
        for &t in threads { THREAD.store(t, SeqCst); invoke(0); }
        THREAD.store(7, SeqCst);
    }

    /// The script threads of the calls of `n`.
    fn threads_of(n: Native) -> Vec<i32> {
        THREADS.lock().unwrap().iter().filter(|(native, _)| *native == n).map(|(_, t)| *t).collect()
    }

    #[test]
    fn a_line_runs_only_on_the_elected_thread_also_when_other_threads_call_each_frame() {
        let _l = lock(); elect(); clean();
        CALLS.lock().unwrap().clear();
        THREADS.lock().unwrap().clear();
        let t = std::thread::spawn(|| hle_cheats::remote::command("lua player_place(vector3(1, 2, 3), 0)", Duration::from_secs(5)));
        // Frames of other script threads only: the command waits.
        for _ in 0..20 { frame_by(&[9, 11]); std::thread::sleep(Duration::from_millis(2)); }
        assert!(calls(Native::SetCoords).is_empty());
        while !t.is_finished() { frame_by(&[9, 7]); std::thread::sleep(Duration::from_millis(2)); }
        assert_eq!(t.join().unwrap(), Ok(String::new()));
        assert_eq!(threads_of(Native::SetCoords), [7]);
        clean();
    }

    #[test]
    fn a_script_clock_set_to_an_earlier_time_is_the_next_days() {
        let _l = lock(); elect(); clean();
        frames(2);
        unsafe { cell::<[i32; 3]>(table().clock as u32).write_volatile([18, 0, 0]) };
        assert_eq!(start("c.lua", "clock_set(6, 5) CreateThread(function() while true do Wait(0) end end)"), Ok("started c.lua".into()));
        frame();
        assert_eq!(clock_seen(), [6, 5, 0], "the clock picker's setter, as on the Cheats page");
        clean();
    }

    #[test]
    fn a_script_teleport_makes_the_same_native_calls_as_player_place_and_waits_for_the_load() {
        let _l = lock(); elect(); clean();
        CALLS.lock().unwrap().clear();
        assert_eq!(lua("player_place(vector3(1, 2, -45.5), 90)"), Ok(String::new()));
        let move_calls = |c: &Vec<(Native, Vec<u64>)>| c.iter()
            .filter(|(n, _)| [Native::Collision, Native::SetCoords, Native::SetHeading].contains(n)).cloned().collect::<Vec<_>>();
        let line = move_calls(&CALLS.lock().unwrap());
        assert_eq!(line.len(), 3);
        run("CreateThread(function()
                local at = player.teleport(vector3(1, 2, -45.5), 90, { settle_ms = 200, tolerance = 100 })
                print('arrived', at.x, at.y, at.z)
                while true do Wait(0) end
            end)", 60);
        let lua_calls = move_calls(&CALLS.lock().unwrap());
        assert_eq!(lua_calls, line, "one code for the library function and the own function");
        assert!(log_since(0).contains("arrived\t3.5\t4.5\t5.5"));
        // The end of the script puts the player back where it was.
        CALLS.lock().unwrap().clear();
        clean();
        frames(2);
        let back = move_calls(&CALLS.lock().unwrap());
        let xy = bits(3.5) | (bits(4.5) << 32);
        assert_eq!(back[0], (Native::Collision, vec![xy, bits(5.5)]));
        assert_eq!(back[1], (Native::SetCoords, vec![PED_REF[0], PED_REF[1], xy, bits(5.5), 0, 0, 0, 0, bits(-1.0)]));
        assert_eq!(back[2], (Native::SetHeading, vec![PED_REF[0], PED_REF[1], bits(1.25)]));
    }

    #[test]
    fn a_teleport_refuses_a_console_line_a_bad_number_and_a_place_that_stays_unloaded() {
        let _l = lock(); elect(); clean();
        let err = lua("player.teleport(vector3(0, 0, 0), 0)").unwrap_err();
        assert!(err.contains("not in a console line"), "{err}");
        let err = lua("player_place(vector3(200000, 0, 0), 0)").unwrap_err();
        assert!(err.contains("x 200000 is outside +-100000"), "{err}");
        let err = lua("player_place(vector3(0, 0, 0), 360)").unwrap_err();
        assert!(err.contains("heading 360 is not in 0..360 degrees"), "{err}");
        // The place is too far from where the title puts the player (3.5 4.5 5.5).
        run("CreateThread(function() player.teleport({ x = 1, y = 2, z = 3 }, 0, { settle_ms = 0 }) end)", 30);
        let status = hle_cheats::remote::command("script status", Duration::from_secs(1)).unwrap();
        assert!(status.contains("m from the place after the load (at most 3 m)"), "{status}");
        clean();
    }

    #[test]
    fn a_weather_blend_refuses_wrong_seconds() {
        let _l = lock(); elect(); clean();
        let err = lua("world.weather('rain', 10)").unwrap_err();
        assert!(err.contains("seconds in a table"), "{err}");
        let err = lua("weather_set('rain', 1e9)").unwrap_err();
        assert!(err.contains("not a number from 0 to 3600"), "{err}");
        let err = lua("world.weather('rain', { seconds = -1 })").unwrap_err();
        assert!(err.contains("seconds must be from 0 to 3600"), "{err}");
    }

    #[test]
    fn traffic_is_set_each_tick_while_active_and_stops_with_the_calls() {
        let _l = lock(); elect();
        run("world.traffic(0.5)", 5);
        let (ped, veh) = (calls(Native::PedDensity), calls(Native::VehicleDensity));
        assert_eq!(ped.len(), veh.len());
        assert!(ped.len() >= 5, "one call each tick: {}", ped.len());
        assert!(ped.iter().all(|c| *c == [bits(0.5)]) && veh.iter().all(|c| *c == [bits(0.5)]));
        // Two parts, and the end of the factor stops the calls.
        run("world.traffic{ people = 2, vehicles = 0 } Wait(100) world.traffic(nil)", 12);
        let ped = calls(Native::PedDensity);
        assert!(ped.iter().all(|c| *c == [bits(2.0)]) && calls(Native::VehicleDensity).iter().all(|c| *c == [bits(0.0)]));
        let n = ped.len();
        frames(10);
        assert_eq!(calls(Native::PedDensity).len(), n, "no call after the end");
        // The script ends by itself once the factor is released.
        let status = hle_cheats::remote::command("script status", Duration::from_secs(1)).unwrap();
        assert!(status.contains("ended=finished"), "{status}");
        // A script that ends or stops while the factor is set: the calls stop with its threads.
        run("world.traffic(1)", 3);
        assert_eq!(ctl("script stop".into()), Ok("stopped w.lua".into()));
        frames(2);
        CALLS.lock().unwrap().clear();
        frames(5);
        assert!(calls(Native::PedDensity).is_empty());
        // The range is in the error text.
        let err = lua("world.traffic(3)").unwrap_err();
        assert!(err.contains("factor must be from 0 to 1, got 3"), "{err}");
        let err = lua("world.traffic(2)").unwrap_err();
        assert!(err.contains("factor must be from 0 to 1, got 2"), "{err}");
        assert_eq!(lua("world.traffic{ people = 2 } world.traffic(nil)"), Ok(String::new()));
        let err = lua("world.traffic{ vehicles = 2 }").unwrap_err();
        assert!(err.contains("vehicle factor 2 is not in 0 to 1"), "{err}");
        let err = lua("world.traffic{}").unwrap_err();
        assert!(err.contains("people or vehicles"), "{err}");
    }

    #[test]
    fn freeze_and_hide_act_on_the_player_ped_and_end_with_the_script() {
        let _l = lock(); elect();
        run("player.freeze() player.hide() CreateThread(function() while true do Wait(0) end end)", 2);
        let ped = |flag: u64| vec![PED_REF[0], PED_REF[1], flag];
        assert_eq!(calls(Native::Freeze), [ped(1)]);
        assert_eq!(calls(Native::Visible), [ped(0)]);
        CALLS.lock().unwrap().clear();
        clean();
        frames(2);
        assert_eq!((calls(Native::Freeze), calls(Native::Visible)), (vec![ped(0)], vec![ped(1)]));
    }

    #[test]
    fn the_waypoint_is_a_vector3_or_nil() {
        let _l = lock(); elect(); clean();
        ALTITUDE.store(12f32.to_bits(), SeqCst);
        assert_eq!(lua("local w = player.waypoint() return string.format('%g %g %g', w.x, w.y, w.z)"), Ok("17 25 12".into()));
        NO_WAYPOINT.store(true, SeqCst);
        assert_eq!(lua("player.waypoint() == nil"), Ok("true".into()));
        NO_WAYPOINT.store(false, SeqCst);
    }

    #[test]
    fn the_places_are_the_bookmarks_and_a_teleport_takes_one() {
        let _l = lock(); elect(); clean();
        IN_CAR.store(false, SeqCst);
        let dir = std::env::temp_dir().join(format!("script-places-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("cheats-bookmarks.ini"), "next=10\n7=1,2,3\n8=4,5,6,1.5707964\n9=7,8,9\n").unwrap();
        settings::init_vkx_menu_at(dir.join("settings.ini"), |_| {});
        let line = "local p = player.places() return string.format('%d %d %g %s %.1f %s', #p, p[1].id, p[1].at.x, \
                    tostring(p[1].heading), p[2].heading, tostring(p[3].heading))";
        assert_eq!(lua(line), Ok("3 7 1 nil 90.0 nil".into()));
        run("local p = player.places()[2] player.teleport(p.at, p.heading)", 2);
        let xy = u64::from(4f32.to_bits()) | (u64::from(5f32.to_bits()) << 32);
        assert_eq!(&calls(Native::SetCoords)[0][..4], &[PED_REF[0], PED_REF[1], xy, 6f32.to_bits().into()]);
        let heading = f32::from_bits(calls(Native::SetHeading)[0][2] as u32);
        assert!((heading - std::f32::consts::FRAC_PI_2).abs() < 1e-5, "{heading}");
        clean();
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_scripts_subpage_starts_and_stops_a_file_without_waiting_for_the_title() {
        let _l = lock(); elect(); clean();
        let dir = std::env::temp_dir().join(format!("script-menu-{}", std::process::id()));
        let (user, examples) = (dir.join("scripts"), dir.join("examples"));
        for d in [&user, &examples] { std::fs::create_dir_all(d).unwrap(); }
        std::fs::write(user.join("loop.lua"), "CreateThread(function() while true do Wait(0) print('menu line') end end)").unwrap();
        std::fs::write(examples.join("loop.lua"), "error('the example stays hidden')").unwrap();
        std::fs::write(examples.join("ex.lua"), "print(1)").unwrap();
        // SAFETY: the tests take one lock, and no other thread reads the environment now.
        unsafe { std::env::set_var("NATIV64_SCRIPTS_DIR", &examples) };
        settings::init_vkx_menu_at(dir.join("settings.ini"), |_| {});
        press(68); press(105); for _ in 0..4 { press(103); } press(28); // three rows before the Bookmarks
        let page = text();
        assert!(page.contains("Stop all scripts") && page.contains("loop.lua  your file") && page.contains("ex.lua  example"), "{page}");
        assert!(!page.contains("loop.lua  example"), "the user's file hides the example: {page}");
        // Enter queues the start and returns at once: no frame runs in between.
        press(108); press(28);
        assert!(text().contains("Start of loop.lua queued."), "{}", text());
        assert_ne!(state(), "running");
        frames(3);
        let page = text();
        assert!(page.contains("started loop.lua") && page.contains("loop.lua  running") && page.contains("Stop all scripts  1 running") && page.contains("menu line"), "{page}");
        press(103); press(28);
        assert!(text().contains("Stop queued."), "{}", text());
        frames(1);
        assert!(text().contains("stopped loop.lua") && text().contains("loop.lua  your file"), "{}", text());
        // A file written later is in the list when the subpage opens again. Its error shows.
        std::fs::write(user.join("bad.lua"), "CreateThread(function() Wait(0) error('menu boom') end)").unwrap();
        press(1); press(28); press(108); press(28);
        assert!(text().contains("Start of bad.lua queued."), "{}", text());
        frames(3);
        std::thread::sleep(Duration::from_millis(510));
        frames(2);
        assert!(text().contains("Last error: ") && text().contains("menu boom"), "{}", text());
        press(1); press(68);
        // SAFETY: as above.
        unsafe { std::env::remove_var("NATIV64_SCRIPTS_DIR") };
        clean();
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_lua_console_runs_typed_lines_and_shows_the_answers() {
        let _l = lock(); elect(); clean();
        let dir = std::env::temp_dir().join(format!("script-console-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        settings::init_vkx_menu_at(dir.join("settings.ini"), |_| {});
        press(68); press(105); press(28); // the first row
        assert!(text().contains("Lua console") && text().contains("Type a line of Lua"), "{}", text());
        // Text from the window's text input, in the keyboard's layout; Backspace from the keys.
        assert!(glue::vkx_cheats_text("print('héllo') return 1 + 2x"));
        type_key(14);
        assert!(text().contains("> print('héllo') return 1 + 2_"), "{}", text());
        // Enter queues the line and returns at once; the answer comes with the next tick.
        press(28);
        assert!(text().contains("> print('héllo') return 1 + 2") && text().contains("running"), "{}", text());
        frames(2);
        let page = text();
        assert!(page.lines().any(|l| l.trim() == "héllo") && page.lines().any(|l| l.trim() == "3"), "{page}");
        assert!(page.contains("ready"), "{page}");
        // An error shows as one; Up brings the last lines back.
        glue::vkx_cheats_text("nope(");
        press(28); frames(2);
        assert!(text().contains("error: "), "{}", text());
        press(103); press(103);
        assert!(text().contains("> print('héllo') return 1 + 2_"), "{}", text());
        press(108);
        assert!(text().contains("> nope(_"), "{}", text());
        press(108);
        assert!(text().contains("> _"), "Down past the last line empties the input: {}", text());
        // help lists the parts of the library.
        glue::vkx_cheats_text("help");
        press(28); frames(2);
        assert!(text().contains("Parts: camera") && text().contains("Globals: CreateThread"), "{}", text());
        press(103);
        assert!(text().contains("> help_"), "{}", text());
        press(103);
        // Esc goes back to the Cheats page; the console keeps its lines for the next visit.
        press(1);
        assert!(!text().contains("Enter run"), "{}", text());
        assert!(!glue::vkx_cheats_text("x"), "no row waits for text");
        press(28);
        assert!(text().contains("Globals: CreateThread"), "{}", text());
        press(111);
        assert!(!text().contains("Globals: CreateThread"), "Delete clears the output: {}", text());
        press(1); press(68);
        clean();
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Whether the title reads a pad at rest now (a script's grab).
    fn held() -> bool { nativ64::gameinput::title_input_held() }

    #[test]
    fn a_grab_is_given_back_at_every_end_of_the_script_and_when_the_ticks_stop() {
        let _l = lock(); elect(); clean();
        let looping = "input.grab(true) CreateThread(function() while true do Wait(0) end end)";
        assert!(!held());
        assert_eq!(start("g.lua", looping), Ok("started g.lua".into()));
        frames(2);
        assert!(held(), "the title reads a pad at rest");
        ctl("script stop".into()).unwrap();
        frames(2);
        assert!(!held(), "a stop gives the input back");
        assert_eq!(start("g.lua", "input.grab(true) CreateThread(function() Wait(50) end)"), Ok("started g.lua".into()));
        frames(1);
        assert!(held());
        frames(10);
        assert!(!held(), "the end of the last thread gives the input back");
        assert_eq!(start("g.lua", "input.grab(true) CreateThread(function() Wait(0) error('boom') end)"), Ok("started g.lua".into()));
        frames(5);
        assert_eq!(state(), "failed");
        assert!(!held(), "an error gives the input back");
        // The ticks stop: the lease ends. The next tick renews the grab of the running script.
        assert_eq!(start("g.lua", looping), Ok("started g.lua".into()));
        frames(2);
        std::thread::sleep(nativ64::gameinput::grab::LEASE + Duration::from_millis(50));
        assert!(!held(), "no tick for the lease: the title has its input");
        next_frame();
        assert!(held());
        // A new player ends the script, and its undo gives the input back.
        let handle = cell::<u32>(PED + table().player_handle_at as u32); let before = unsafe { handle.read_volatile() };
        replace_player(); frame(); frame();
        unsafe { handle.write_volatile(before) }; frame(); elect();
        assert!(!held(), "a world change gives the input back");
        clean();
    }

    #[test]
    fn a_grabbing_script_reads_held_keys_short_presses_and_the_mouse() {
        use nativ64::gameinput as gi;
        let _l = lock(); elect(); let base = clean();
        gi::set_keys_held(&[], &[]);
        let src = "input.grab(true) CreateThread(function() while true do \
                   local i = input.read() \
                   if input.pressed('SPACE') then print('space pressed') end \
                   if input.down('W') then print('w held') end \
                   if i.mouse.x ~= 0 then print('mouse ' .. i.mouse.x) end \
                   Wait(0) end end)";
        assert_eq!(start("keys.lua", src), Ok("started keys.lua".into()));
        frames(2);
        // Space pressed and let go between two ticks, W held, the mouse moved.
        gi::set_keys_held(&[57], &[]);
        gi::set_keys_held(&[], &[]);
        gi::set_keys_held(&[17], &[]);
        gi::add_mouse_motion(12.0, 0.0);
        frames(4);
        let log = log_since(base);
        assert_eq!(log.matches("space pressed").count(), 1, "{log}");
        assert!(log.contains("w held") && log.contains("mouse 12"), "{log}");
        assert!(held());
        gi::set_keys_held(&[], &[]);
        clean();
        assert!(!held());
        // Without a grab the script reads nothing.
        assert_eq!(lua("input.read().mouse.x, input.down('W')"), Ok("0.0\tfalse".into()));
    }

    #[test]
    fn camera_points_are_saved_listed_and_removed_in_the_file_beside_the_bookmarks() {
        let _l = lock(); elect();
        let dir = std::env::temp_dir().join(format!("script-camera-points-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        settings::init_vkx_menu_at(dir.join("settings.ini"), |_| {});
        let base = clean();
        run("local c = camera.create{ at = vector3(1, 2, 3), rot = vector3(-10, 0, 90), fov = 40 } \
             local a = camera.save_point(c) c:move(vector3(4, 5, 6)) local b = camera.save_point(c) \
             camera.remove_point(a) local p = camera.points() \
             print(string.format('points %d %d %g %g %g', #p, p[1].id, p[1].at.x, p[1].rot.z, p[1].fov))", 3);
        assert!(log_since(base).contains("points 1 2 4 90 40"), "{}", log_since(base));
        assert_eq!(std::fs::read_to_string(dir.join("camera-points.ini")).unwrap(), "next=3\n2=4e0,5e0,6e0,-1e1,0e0,9e1,4e1\n");
        clean();
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// The script file and the state of `script status`.
    fn running() -> (String, String) {
        let status = hle_cheats::remote::command("script status", Duration::from_secs(1)).unwrap();
        let word = |key: &str| status.split_whitespace().find_map(|w| w.strip_prefix(key)).unwrap_or("").to_owned();
        (word("file="), word("state="))
    }

    /// The lines last sent to vkx's menu.
    static SENT: Mutex<String> = Mutex::new(String::new());

    /// A fresh menu whose files are in `dir`, open on the Cheats list. Its lines go to [`SENT`].
    fn cheats_menu(dir: &std::path::Path) {
        settings::init_vkx_menu_at(dir.join("settings.ini"), |lines| *SENT.lock().unwrap() = lines.to_owned());
        press(68); press(105);
    }

    /// Opens the Camera points page of a fresh menu whose files are in `dir`.
    fn camera_points_page(dir: &std::path::Path) {
        cheats_menu(dir);
        press(103); press(103); press(28); // the row before the Bookmarks
        assert!(text().contains("Play the points as one path") && !text().contains("Freeroam camera  "), "{}", text());
    }

    #[test]
    fn the_freeroam_camera_row_starts_and_ends_the_camera() {
        let _l = lock(); elect(); clean();
        IN_CAR.store(false, SeqCst);
        let dir = std::env::temp_dir().join(format!("free-camera-spawn-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        cheats_menu(&dir);
        for _ in 0..3 { press(103); } // two rows before the Bookmarks
        assert!(text().contains("Freeroam camera  start"), "{}", text());
        assert!(SENT.lock().unwrap().contains("\n>Freeroam camera     start\n"), "{:?}", SENT.lock().unwrap());
        // Enter starts the freeroam camera at once and closes the menu.
        press(28);
        assert!(!settings::is_open(), "the menu closes for the flight");
        frames(3);
        assert_eq!(running(), ("free_camera.lua".into(), "running".into()));
        // Opened again, the row knows the running camera, and Enter ends it.
        press(68);
        assert!(text().contains("Freeroam camera  running"), "{}", text());
        press(28);
        assert!(settings::is_open() && text().contains("End of the freeroam camera queued."), "{}", text());
        frames(2);
        assert_eq!(running().1, "stopped");
        press(68);
        clean();
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_camera_points_page_with_no_points_explains_the_path() {
        let _l = lock(); elect(); clean();
        let dir = std::env::temp_dir().join(format!("free-camera-empty-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        camera_points_page(&dir);
        assert!(text().contains("No saved points") && text().contains("needs 2 points"), "{}", text());
        press(28); // play
        assert!(text().contains("A path needs 2 points"), "{}", text());
        assert!(settings::is_open());
        press(68); std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_camera_points_page_lists_deletes_starts_at_a_point_and_plays_the_path() {
        let _l = lock(); elect(); clean();
        IN_CAR.store(false, SeqCst);
        let dir = std::env::temp_dir().join(format!("free-camera-page-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("camera-points.ini");
        let points = "next=4\n1=1e0,2e0,3e0,0e0,0e0,9e1,5e1\n2=4e0,5e0,6e0,-1e1,0e0,1.8e2\n3=7e0,8e0,9e0,0e0,0e0,0e0,4e1\n";
        std::fs::write(&file, points).unwrap();
        camera_points_page(&dir);
        assert!(text().contains("Point #2  4.00, 5.00, 6.00") && text().contains("3 points"), "{}", text());
        // Delete asks first: Esc keeps the point. The pad's X comes as the Delete key (HID usage 76).
        for _ in 0..3 { press(108); } // point #2
        press(111);
        assert!(text().contains("Delete #2? Enter to delete, Esc to cancel."), "{}", text());
        press(1);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), points);
        let pad_x = nativ64_gpu::wsi::external::evdev_of_usage(76);
        glue::vkx_cheats_key(KeyEvent::Key { code: pad_x, down: true });
        glue::vkx_cheats_key(KeyEvent::Key { code: pad_x, down: false });
        assert!(text().contains("Delete #2?"), "{}", text());
        press(28);
        assert!(text().contains("Deleted point #2.") && !text().contains("Point #2"), "{}", text());
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "next=4\n1=1e0,2e0,3e0,0e0,0e0,9e1,5e1\n3=7e0,8e0,9e0,0e0,0e0,0e0,4e1\n");
        // Enter on a point starts the freeroam camera there and closes the menu at once.
        CALLS.lock().unwrap().clear();
        press(28);
        assert!(!settings::is_open(), "the menu closes for the flight");
        frames(3);
        assert_eq!(running(), ("free_camera.lua".into(), "running".into()));
        let xy = u64::from(7f32.to_bits()) | (u64::from(8f32.to_bits()) << 32);
        assert!(calls(Native::SetCamCoord).iter().any(|c| c[1] == xy), "the camera starts at point #3");
        clean();
        // Right makes the path longer; Enter plays it and closes the menu. The cursor stayed on
        // the Camera points row.
        press(68); press(28);
        press(108); press(106);
        assert!(text().contains("< 25 s >"), "{}", text());
        press(103); press(28);
        assert!(!settings::is_open());
        frames(3);
        assert_eq!(running(), ("play_points.lua".into(), "running".into()));
        clean();
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_scripts_page_does_not_list_the_scripts_of_the_free_camera_page() {
        let _l = lock(); elect();
        let shipped = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../launcher/nativ64_launcher/scripts");
        let dir = std::env::temp_dir().join(format!("free-camera-hidden-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // SAFETY: the tests take one lock, and no other thread reads the environment now.
        unsafe { std::env::set_var("NATIV64_SCRIPTS_DIR", &shipped) };
        settings::init_vkx_menu_at(dir.join("settings.ini"), |_| {});
        press(68); press(105); for _ in 0..4 { press(103); } press(28);
        let page = text();
        assert!(page.contains("hello.lua") && !page.contains("free_camera.lua") && !page.contains("play_points.lua"), "{page}");
        press(68);
        // SAFETY: as above.
        unsafe { std::env::remove_var("NATIV64_SCRIPTS_DIR") };
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_road_node_comes_with_position_and_heading_or_nil_and_the_reason() {
        let _l = lock(); elect(); clean();
        CALLS.lock().unwrap().clear();
        let line = "local n = road.node(vector3(10, -5, 30), 3) return string.format('%g %g %g %g', n.at.x, n.at.y, n.at.z, n.heading)";
        assert_eq!(lua(line), Ok("12.5 -7 31.25 90".into()));
        let nth = calls(Native::NthNode);
        assert_eq!(nth.len(), 1);
        assert_eq!(&nth[0][..3], &[u64::from(10f32.to_bits()) | (u64::from((-5f32).to_bits()) << 32), u64::from(30f32.to_bits()), 3]);
        assert_eq!(calls(Native::NodePosition)[0][0], u64::from(ROAD_NODE));
        NO_ROAD.store(true, SeqCst);
        assert_eq!(lua("local n, why = road.node(vector3(0, 0, 0)) return tostring(n) .. ': ' .. why"),
                   Ok("nil: no road node is loaded near this place".into()));
        NO_ROAD.store(false, SeqCst);
        assert!(lua("road_node(vector3(0, 0, 0), 99)").unwrap_err().contains("0 to 32"));
    }
}
