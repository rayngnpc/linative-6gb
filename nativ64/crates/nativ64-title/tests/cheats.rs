//! The settings menu's Cheats page end to end, on an image shaped as the title's build (the
//! pattern of `hook_calls.rs`): the cheat input update (title+0x1BAE8A0) and its reader are
//! written as the title has them, each cheat function of the table with its first instructions
//! and then code of ours that writes which one ran into a cell and returns, the clock setter
//! likewise with the time it was given, and the title's cheat table with the functions'
//! addresses. The `cheats` set is placed, the menu is driven through the glue's key observer,
//! and the update is called as the title calls it each frame.
//!
//! Two of the table's cheats are left differing from it: the weather's is missing from the
//! title's cheat table, and the jetmax's first bytes differ. Both must be refused.
//!
//! The set, the cheats' queue and the menu are state of the process, so the tests take one lock.

mod common;
#[path = "cheats/script.rs"]
mod script;

use std::sync::{Mutex, MutexGuard, OnceLock};

use common::HASH;
use nativ64_title::tables::cheats::{self, Action, ITEMS};
use nativ64_title::tables::cheats::script::Native;
use nativ64::image_patch::{Patch, PatchSet, Provider};
use nativ64_gpu::wsi::KeyEvent;
use nativ64_title::hle::{cheats as hle_cheats, settings};
use nativ64_title::{glue, hooks, loader};

/// Cells of ours in the image's last page (`.data`): the index of the cheat function that ran,
/// the hash its code had in rcx, the time the clock setter was given, the reader's calls.
const RAN: u32 = 0x0B06_C200;
const HASH_SEEN: u32 = RAN + 8;
const CLOCK_SEEN: u32 = RAN + 0x10;
const READS: u32 = RAN + 0x20;
/// The money path's cells: the item the transaction was given (hash, count), the inventory,
/// the transaction's vtable, source, other hash and the flags byte the add saw, the adds,
/// what was freed.
const ITEM_SEEN: u32 = RAN + 0x30;
const INV_SEEN: u32 = RAN + 0x38;
const VT_SEEN: u32 = RAN + 0x40;
const SRC_SEEN: u32 = RAN + 0x48;
const KIND_SEEN: u32 = RAN + 0x4C;
const FLAGS_SEEN: u32 = RAN + 0x50;
const ADDS: u32 = RAN + 0x54;
const REPLACE_HANDLE_MASK: u32 = RAN + 0x78;
const FREED: u32 = RAN + 0x58;
/// Calls of the title's script update (the fake at the table's `script_update_fn`).
const UPDATES: u32 = RAN + 0x90;
/// Where the test enters the script job's call of the script update: `sub rsp, 0x28` and a
/// jump to the call. The call is followed by `add rsp, 0x28; ret`.
const SCRIPT_JOB: u32 = 0x029E_D200;
/// The player ped (its handle at +0x9C), the inventory the title's lookup gives, the list the
/// transaction's listing allocates.
const PED: u32 = 0x0B06_C300;
const INVENTORY: u32 = 0x0B06_C400;
const LIST: u32 = 0x0B06_C410;

fn table() -> &'static cheats::Table {
    cheats::table(HASH).unwrap()
}

fn rel32(from_end: u32, to: u32) -> [u8; 4] {
    (to as i32).wrapping_sub(from_end as i32).to_le_bytes()
}

/// `mov dword [rip -> cell], value` placed at `at`.
fn store_imm(at: u32, cell: u32, value: u32) -> Vec<u8> {
    let mut c = vec![0xC7, 0x05];
    c.extend(rel32(at + 10, cell));
    c.extend(value.to_le_bytes());
    c
}

/// The code of the update, the reader, the cheat functions and the clock setter.
fn code() -> PatchSet {
    let t = table();
    let mut code: Vec<(u32, Vec<u8>)> = Vec::new();
    let phases = nativ64_title::tables::hooks::hooks(HASH).unwrap().render_phases_create.unwrap();
    let mut stub = phases.entry.to_vec();
    stub.extend([0x5f, 0x5e, 0x41, 0x5e, 0x41, 0x5f, 0xc3]); // undo pushes; ret
    code.push((phases.rva as u32, stub));
    code.extend(t.transition_evidence.iter().map(|&(at, bytes)| (at as u32, bytes.to_vec())));
    code.extend(t.player_evidence.iter().map(|&(at, bytes)| (at as u32, bytes.to_vec())));
    // the update: sub rsp, 28h; call reader; mov al, 1; add rsp, 28h; ret (the title's bytes)
    let update = t.tick.rva as u32 - 4;
    let mut u = vec![0x48, 0x83, 0xEC, 0x28];
    u.extend(t.tick.bytes);
    u.extend([0xB0, 0x01, 0x48, 0x83, 0xC4, 0x28, 0xC3]);
    code.push((update, u));
    // the reader: lock inc dword [READS]; ret
    let r = t.reader as u32;
    let mut c = vec![0xF0, 0xFF, 0x05];
    c.extend(rel32(r + 7, READS));
    c.push(0xC3);
    code.push((r, c));
    // what cheat 6's entry calls (title+0x30119A0, the frame marked as cheated): ret
    code.push((0x0301_19A0, vec![0xC3]));
    for f in t.cheats {
        let rva = f.rva as u32;
        let mut entry = f.entry.to_vec();
        if f.index == 10 {
            // jetmax: not the title's code
            *entry.last_mut().unwrap() ^= 0xFF;
        }
        match f.index {
            // a jump to the body: the body at its target writes the index and returns
            3 | 4 => {
                code.push((rva, entry));
                let target = rva + 5 + u32::from_le_bytes(f.entry[1..5].try_into().unwrap());
                let mut b = store_imm(target, RAN, f.index as u32);
                b.push(0xC3);
                code.push((target, b));
            }
            _ => {
                let mut c = entry;
                let mut at = rva + c.len() as u32;
                let s = store_imm(at, RAN, f.index as u32);
                at += s.len() as u32;
                c.extend(s);
                if c[4..6] == [0x48, 0xB9] {
                    // mov [HASH_SEEN], rcx: the model's hash the entry loaded
                    c.extend([0x48, 0x89, 0x0D]);
                    c.extend(rel32(at + 7, HASH_SEEN));
                }
                // the prologue undone
                if f.index == 2 {
                    c.extend([0x48, 0x83, 0xC4, 0x20, 0x5B, 0x5F, 0x5E, 0xC3]);
                } else {
                    c.extend([0x48, 0x83, 0xC4, 0x28, 0xC3]);
                }
                code.push((rva, c));
            }
        }
    }
    // the clock setter: its entry (five pushes, sub rsp, 30h; mov esi, r8d), then
    // mov [CLOCK_SEEN], ecx; mov [+4], edx; mov [+8], esi; add rsp, 30h; the pops; ret
    let cf = t.clock_forward as u32;
    let mut c = t.clock_forward_entry.to_vec();
    for (op, off) in [(0x0Du8, 0u32), (0x15, 4), (0x35, 8)] {
        let at = cf + c.len() as u32;
        c.extend([0x89, op]);
        c.extend(rel32(at + 6, CLOCK_SEEN + off));
    }
    c.extend([0x48, 0x83, 0xC4, 0x30, 0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5E, 0xC3]);
    code.push((cf, c));
    code.extend(money_code());
    code.extend(script_update_code());
    code.extend(t.position_evidence.iter().map(|&(at, bytes)| (at as u32, bytes.to_vec())));
    code.extend(t.speed_evidence.iter().map(|&(at, bytes)| (at as u32, bytes.to_vec())));
    script::seed(&mut code);
    PatchSet {
        name: "cheat code".into(),
        patches: code.into_iter().map(|(rva, c)| Patch::new(format!("code at +{rva:#x}"), rva, &vec![0; c.len()], &c)).collect(),
    }
}

/// The money path: each function with its first instructions and then code that records what
/// it was given; the title's money reward's code (the evidence) as the title has it.
fn money_code() -> Vec<(u32, Vec<u8>)> {
    let m = table().money.unwrap();
    let mut code: Vec<(u32, Vec<u8>)> = m.evidence.iter().map(|&(rva, b)| (rva as u32, b.to_vec())).collect();
    // `mov [rip -> cell], <reg>` (`op` the instruction's bytes before the displacement)
    let store = |c: &mut Vec<u8>, at: u32, op: &[u8], cell: u32| {
        c.extend(op);
        let end = at + c.len() as u32 + 4;
        c.extend(rel32(end, cell));
    };
    const POPS: [u8; 10] = [0x48, 0x83, 0xC4, 0x28, 0x5B, 0x5F, 0x5E, 0x41, 0x5E, 0xC3];
    // is_player: its entry (and ecx, 0x1FFFF; cmp ecx, 0x1FFFF) | setne al; ret: a player
    // unless the handle is the invalid one
    let mut c = m.is_player.entry.to_vec();
    c.extend([0x0F, 0x95, 0xC0, 0xC3]);
    code.push((m.is_player.rva as u32, c));
    // inventory_of: sub rsp, 28h; call +0x20 | add rsp, 28h; ret, and at the call's target
    // lea rax, [INVENTORY]; ret
    let r = m.inventory_of.rva as u32;
    let mut c = m.inventory_of.entry.to_vec();
    c.extend([0x48, 0x83, 0xC4, 0x28, 0xC3]);
    code.push((r, c));
    let target = r + 9 + u32::from_le_bytes(m.inventory_of.entry[5..9].try_into().unwrap());
    let mut c = vec![0x48, 0x8D, 0x05];
    c.extend(rel32(target + 7, INVENTORY));
    c.push(0xC3);
    code.push((target, c));
    // list_item: its entry | the item's hash and count kept, a list of the title's at +0x28
    let r = m.list_item.rva as u32;
    let mut c = m.list_item.entry.to_vec();
    c.extend([0x8B, 0x02]); // mov eax, [rdx]
    store(&mut c, r, &[0x89, 0x05], ITEM_SEEN);
    c.extend([0x8B, 0x42, 0x04]); // mov eax, [rdx + 4]
    store(&mut c, r, &[0x89, 0x05], ITEM_SEEN + 4);
    store(&mut c, r, &[0x48, 0x8D, 0x05], LIST); // lea rax, [LIST]
    c.extend([0x48, 0x89, 0x41, 0x28]); // mov [rcx + 0x28], rax
    // A replacement during transaction preparation, when the test asks for it.
    store(&mut c, r, &[0x8B, 0x05], REPLACE_HANDLE_MASK); // mov eax, [mask]
    store(&mut c, r, &[0x31, 0x05], PED + table().player_handle_at as u32); // xor [handle], eax
    c.extend(POPS);
    code.push((r, c));
    // add: its entry | the inventory, the transaction's vtable, source and other hash, the
    // flags byte kept, one add counted
    let r = m.add.rva as u32;
    let mut c = m.add.entry.to_vec();
    store(&mut c, r, &[0x48, 0x89, 0x0D], INV_SEEN);
    c.extend([0x49, 0x8B, 0x00]); // mov rax, [r8]
    store(&mut c, r, &[0x48, 0x89, 0x05], VT_SEEN);
    c.extend([0x41, 0x8B, 0x40, 0x10]); // mov eax, [r8 + 0x10]
    store(&mut c, r, &[0x89, 0x05], SRC_SEEN);
    c.extend([0x41, 0x8B, 0x40, 0x18]); // mov eax, [r8 + 0x18]
    store(&mut c, r, &[0x89, 0x05], KIND_SEEN);
    c.extend([0x41, 0x0F, 0xB6, 0x01]); // movzx eax, byte [r9]
    store(&mut c, r, &[0x89, 0x05], FLAGS_SEEN);
    store(&mut c, r, &[0xF0, 0xFF, 0x05], ADDS); // lock inc dword [ADDS]
    c.extend(POPS);
    code.push((r, c));
    // free: jmp +0x20 | at its target, mov [FREED], rcx; ret
    let r = m.free.rva as u32;
    code.push((r, m.free.entry.to_vec()));
    let target = r + 5 + u32::from_le_bytes(m.free.entry[1..5].try_into().unwrap());
    let mut c = Vec::new();
    store(&mut c, target, &[0x48, 0x89, 0x0D], FREED);
    c.push(0xC3);
    code.push((target, c));
    code
}

/// The title's cheat table: each function's address (not the weather's).
fn dispatch(base: u64) -> PatchSet {
    let t = table();
    PatchSet {
        name: "cheat table".into(),
        patches: t
            .cheats
            .iter()
            .filter(|f| f.index != 6)
            .map(|f| {
                let at = (t.dispatch + 8 * f.index) as u32;
                Patch::new(format!("slot {}", f.index), at, &[0; 8], &(base + f.rva as u64).to_le_bytes())
            })
            .collect(),
    }
}

/// The image, loaded once with the `cheats` set placed: its base.
fn image() -> u64 {
    static IMAGE: OnceLock<u64> = OnceLock::new();
    *IMAGE.get_or_init(|| {
        let img = common::load(
            &common::title_shaped(),
            Provider::new(|p| {
                p.apply(&code()).unwrap();
                let base = p.base();
                p.apply(&dispatch(base)).unwrap();
                loader::take_tally();
                // the host's switch (NATIV64_CHEATS=1 does this in `hooks::install_vkx_sets`)
                hle_cheats::switch_on();
                // Dispatch-only stub: inject the reviewed identity at this seam.
                // The synthetic walk is NOT evidence of read-only behaviour.
                loader::with_patcher(p, || {
                    hooks::vkx_cheats(HASH, base as usize, hooks::REVIEWED_SHA256, true);
                });
                let t = loader::take_tally();
                // The frame site of the script engine is the second patch, with `scripting` only.
                let patches = if cfg!(feature = "scripting") { 2 } else { 1 };
                assert_eq!((t.detours, t.replaced, t.patches, t.refused), (2, 0, patches, 0));
            }),
        );
        let base = img.base();
        assert!(common::check_placed(base, img.size(), &script::site()).is_some());
        // the image stays mapped for the process: its code is called after this
        std::mem::forget(img);
        // a player: a ped whose handle (+0x9C) is 5
        unsafe { ((base + table().player as u64) as *mut u64).write_volatile(base + u64::from(PED)) };
        unsafe { ((base + u64::from(PED) + 0x9C) as *mut u32).write_volatile(5) };
        base
    })
}

fn cell<T>(rva: u32) -> *mut T {
    (image() + u64::from(rva)) as *mut T
}

/// The title's frame: the update called as the title calls it.
fn frame() {
    let f: extern "win64" fn() -> u8 = unsafe { std::mem::transmute(image() + table().tick.rva as u64 - 4) };
    assert_eq!(f(), 1);
}

fn ran() -> u32 {
    unsafe { cell::<u32>(RAN).read_volatile() }
}

fn forget_ran() {
    unsafe { cell::<u32>(RAN).write_volatile(u32::MAX) };
}

fn item(key: &str) -> usize {
    ITEMS.iter().position(|i| i.key == key).unwrap()
}

/// The rows of the Cheats page above the catalog's: the Lua console with the script engine.
const TOP_ROWS: usize = if cfg!(feature = "scripting") { 1 } else { 0 };

/// The page's row of the catalog item `key`.
fn row(key: &str) -> usize {
    item(key) + TOP_ROWS
}

fn lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    image();
    let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    frame(); // publish the fixture's current player before the keyboard makes picks
    guard
}

#[test]
fn a_picked_cheat_runs_once_at_the_next_update_and_nothing_runs_unpicked() {
    let _l = lock();
    let reads = || unsafe { cell::<u32>(READS).read_volatile() };
    forget_ran();
    let before = reads();
    // no pick: the reader runs, nothing else
    frame();
    frame();
    assert_eq!(reads(), before + 2);
    assert_eq!(ran(), u32::MAX);
    // with no player (the title's menus, a load) a title cheat picked is dropped
    let player = cell::<u64>(table().player as u32);
    let runs = hle_cheats::runs();
    let ped = unsafe { player.read_volatile() };
    unsafe { player.write_volatile(0) };
    hle_cheats::request(item("comet")).unwrap();
    frame();
    assert_eq!((ran(), hle_cheats::runs()), (u32::MAX, runs));
    unsafe { player.write_volatile(ped) };
    frame();
    assert_eq!(ran(), u32::MAX, "dropped, not kept for later");
    // the health cheat, once
    hle_cheats::request(item("health")).unwrap();
    assert_eq!(ran(), u32::MAX, "not before the title's update");
    frame();
    assert_eq!((ran(), reads()), (2, before + 5));
    forget_ran();
    frame();
    assert_eq!(ran(), u32::MAX, "once");
    assert_eq!(hle_cheats::runs(), runs + 1);
    // two picks: one per update, in order
    hle_cheats::request(item("wanted_up")).unwrap();
    hle_cheats::request(item("wanted_down")).unwrap();
    frame();
    assert_eq!(ran(), 3);
    frame();
    assert_eq!(ran(), 4);
    // a vehicle: the function of its index, with the model's hash
    for (key, index, hash) in [("comet", 11, 0xC39F_87F8_ECBD_A3FBu64), ("annihilator", 12, 0x1D27_91CE_E56C_976B), ("sanchez", 15, 0x10D3_23D5_55AC_74DB), ("fbi", 9, 0x4E86_41A5_68EE_2D15)] {
        hle_cheats::request(item(key)).unwrap();
        frame();
        assert_eq!(ran(), index, "{key}");
        assert_eq!(unsafe { cell::<u64>(HASH_SEEN).read_volatile() }, hash, "{key}");
    }
}

#[test]
fn losing_the_player_discards_the_whole_backlog() {
    let _l = lock();
    let slot = cell::<usize>(table().player as u32);
    let ped = unsafe { slot.read_volatile() };
    let before = hle_cheats::runs();
    hle_cheats::request(item("wanted_up")).unwrap();
    hle_cheats::request(item("wanted_down")).unwrap();
    unsafe { slot.write_volatile(0) };
    frame();
    assert_eq!(hle_cheats::request(item("noon")), Err(hle_cheats::Refusal::WorldChanged));
    unsafe { slot.write_volatile(ped) };
    frame();
    frame();
    assert_eq!(hle_cheats::runs(), before);
    hle_cheats::request(item("wanted_down")).unwrap();
    frame();
    assert_eq!(hle_cheats::runs(), before + 1);
}

#[test]
fn replacing_the_handle_in_place_expires_a_pick() {
    let _l = lock();
    let handle = cell::<u32>(PED + table().player_handle_at as u32);
    let old = unsafe { handle.read_volatile() };
    let before = hle_cheats::runs();
    hle_cheats::request(item("wanted_up")).unwrap();
    unsafe { handle.write_volatile(old ^ (1 << 22)) }; // same slot and pool, different generation
    frame();
    unsafe { handle.write_volatile(old) };
    frame();
    assert_eq!(hle_cheats::runs(), before);
}

#[test]
fn neighbouring_stores_preserve_the_pick_and_clock_draft() {
    let _l = lock();
    let dir = std::env::temp_dir().join(format!("clock-neighbour-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    settings::init_vkx_menu_at(dir.join("settings.ini"), |_| {});
    let before = hle_cheats::runs();
    press(68);
    press(105);
    for _ in 0..row("clock_picker") { press(108); }
    unsafe { cell::<[i32; 3]>(table().clock as u32).write_volatile([11, 45, 0]) };
    press(28);
    hle_cheats::request(item("wanted_up")).unwrap();
    for _ in 0..3 {
        for value in 0..32 { unsafe { cell::<u32>(0xAB56D54).write_volatile(value) }; }
        frame();
        assert_eq!(hle_cheats::runs(), before + 1);
        assert!(text().contains("Draft 11:45 (same day)"));
    }
    press(1);
    press(68);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn only_session_restart_expires_same_entity_drafts_and_confirmed_time() {
    let _l = lock();
    let dir = std::env::temp_dir().join(format!("clock-world-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    settings::init_vkx_menu_at(dir.join("settings.ini"), |_| {});
    let slot = cell::<usize>(table().player as u32);
    let ped = unsafe { slot.read_volatile() };
    let phases = nativ64_title::tables::hooks::hooks(HASH).unwrap().render_phases_create.unwrap();
    let restart: extern "win64" fn() -> u64 = unsafe { std::mem::transmute(image() + phases.rva as u64) };
    let seen = cell::<[i32; 3]>(CLOCK_SEEN);
    unsafe {
        cell::<[i32; 3]>(table().clock as u32).write_volatile([11, 45, 0]);
        seen.write_volatile([-1; 3]);
    }
    let before = hle_cheats::runs();
    press(68);
    press(105);
    for _ in 0..row("clock_picker") { press(108); }
    for session_restart in [true, false] {
        for stage in 0..3 {
            press(28); // waiting for a sample, editing, or already queued
            if stage > 0 {
                frame();
                assert!(text().contains("Draft 11:45 (same day)"));
            }
            if stage == 2 { press(28); }
            // No cheat reader during this transition. All endpoint values,
            // including the handle and the clock's rollover bit, match.
            if session_restart {
                restart();
                assert_eq!(hle_cheats::request(item("noon")), Err(hle_cheats::Refusal::WorldChanged));
            } else {
                unsafe { slot.write_volatile(0); slot.write_volatile(ped); }
            }
            frame();
            if session_restart {
                assert!(!text().contains("Waiting for the title clock") && !text().contains("Draft "));
                assert!(text().contains("Previous pick discarded"));
                assert_eq!(unsafe { seen.read_volatile() }, [-1; 3]);
                assert_eq!(hle_cheats::runs(), before);
            } else if stage < 2 {
                assert!(text().contains("Draft 11:45 (same day)"));
                press(1); // discard this draft before opening the next one
            } else {
                frame();
                assert_eq!(unsafe { seen.read_volatile() }, [11, 45, 0]);
                assert_eq!(hle_cheats::runs(), before + 1);
            }
        }
    }
    press(68);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn the_clock_items_give_the_titles_setter_the_time_forward() {
    let _l = lock();
    let clock = cell::<[i32; 3]>(table().clock as u32);
    let seen = || unsafe { cell::<[i32; 3]>(CLOCK_SEEN).read_volatile() };
    unsafe { clock.write_volatile([23, 15, 7]) };
    hle_cheats::request(item("hour")).unwrap();
    frame();
    assert_eq!(seen(), [0, 15, 7]);
    for (key, at) in [("morning", 6), ("noon", 12), ("evening", 18), ("midnight", 0)] {
        hle_cheats::request(item(key)).unwrap();
        frame();
        assert_eq!(seen(), [at, 0, 0], "{key}");
        assert!(matches!(ITEMS[item(key)].action, Action::ClockTo(_)));
    }
}

#[test]
fn cheats_whose_code_differs_are_refused_and_picks_do_not_pile_up() {
    let _l = lock();
    for (i, it) in ITEMS.iter().enumerate() {
        let want = if ["weather", "jetmax"].contains(&it.key) { Err(hle_cheats::Refusal::Unavailable) } else { Ok(()) };
        assert_eq!(hle_cheats::available(i), want, "{}", it.key);
    }
    forget_ran();
    assert_eq!(hle_cheats::request(item("weather")), Err(hle_cheats::Refusal::Unavailable));
    frame();
    assert_eq!(ran(), u32::MAX);
    for _ in 0..cheats::Queue::LIMIT {
        hle_cheats::request(item("wanted_up")).unwrap();
    }
    assert_eq!(hle_cheats::request(item("wanted_up")), Err(hle_cheats::Refusal::Busy));
    for _ in 0..cheats::Queue::LIMIT {
        forget_ran();
        frame();
        assert_eq!(ran(), 3);
    }
    forget_ran();
    frame();
    assert_eq!(ran(), u32::MAX);
}

/// A key pressed and let go in the title's window.
fn press(code: u32) {
    glue::vkx_menu_key(KeyEvent::Key { code, down: true });
    glue::vkx_menu_key(KeyEvent::Key { code, down: false });
}

fn text() -> String {
    settings::menu_text().expect("the menu is open").join("\n")
}

#[test]
fn vkx_cheats_page_is_single_page_and_queues_one_pick_without_loading_larp_settings() {
    let _l = lock();
    static PANEL: Mutex<String> = Mutex::new(String::new());
    assert!(glue::start_vkx_menu(|lines| *PANEL.lock().unwrap() = lines.to_owned()));
    let key = |code, down| glue::vkx_menu_key(KeyEvent::Key { code, down });
    let tap = |code| { key(code, true); key(code, false); };
    glue::vkx_menu_key(KeyEvent::Focus(true));
    assert!(!key(87, true)); // F11 still releases the pointer
    key(87, false);
    assert!(!settings::is_open());
    tap(66); // F8 no longer opens anything: the page belongs to vkx's F10 menu
    assert!(!settings::is_open());
    glue::vkx_cheats_open(true);
    assert!(settings::is_open());
    glue::vkx_cheats_open(true); // shown again: stays open
    assert!(settings::is_open());
    for code in [15, 105, 106, 104, 109] { tap(code); }
    if TOP_ROWS == 1 {
        let panel = PANEL.lock().unwrap().clone();
        assert!(panel.contains(">Lua console"), "the console is the first row: {panel}");
        tap(108);
    }
    let panel = PANEL.lock().unwrap().clone();
    assert!(panel.starts_with("Single-player cheats") && panel.contains(">Restore health"), "{panel}");
    assert!(!panel.contains("F10") && !panel.contains("F8"));
    forget_ran();
    tap(108);
    assert!(key(28, true));
    assert!(key(28, true));
    key(28, false);
    assert_eq!(ran(), u32::MAX);
    frame();
    assert_eq!(ran(), 3);
    forget_ran();
    frame();
    assert_eq!(ran(), u32::MAX);
    // Escape on the first level closes the page; vkx's menu closes with it.
    assert!(!glue::vkx_cheats_key(KeyEvent::Key { code: 1, down: true }));
    key(1, false);
    assert!(!settings::is_open() && PANEL.lock().unwrap().is_empty());
    assert!(!key(28, true));
    key(28, false);
    // Shown and left again through vkx's menu.
    glue::vkx_cheats_open(true);
    assert!(settings::is_open() && !PANEL.lock().unwrap().is_empty());
    assert!(glue::vkx_cheats_key(KeyEvent::Key { code: 108, down: true }));
    glue::vkx_cheats_key(KeyEvent::Key { code: 108, down: false });
    glue::vkx_cheats_open(false);
    assert!(!settings::is_open() && PANEL.lock().unwrap().is_empty());
}

/// The script job's call of the title's script update, as the table has it, with the table's
/// evidence. The update is the table's first bytes, then code of ours that counts the call in
/// [`UPDATES`] and returns.
fn script_update_code() -> Vec<(u32, Vec<u8>)> {
    let t = table();
    let (call, update) = (t.script_update.rva as u32, t.script_update_fn as u32);
    let mut code: Vec<(u32, Vec<u8>)> = t.script_update_evidence.iter()
        .filter(|&&(at, _)| at != t.script_update_fn)
        .map(|&(at, bytes)| (at as u32, bytes.to_vec()))
        .collect();
    // the update: its first bytes (five pushes, sub rsp, 0xA0); lock inc dword [UPDATES];
    // add rsp, 0xA0; the pops; ret
    let mut u = t.script_update_evidence.iter().find(|e| e.0 == t.script_update_fn).unwrap().1.to_vec();
    let at = update + u.len() as u32;
    u.extend([0xF0, 0xFF, 0x05]);
    u.extend(rel32(at + 7, UPDATES));
    u.extend([0x48, 0x81, 0xC4, 0xA0, 0x00, 0x00, 0x00, 0x5B, 0x5F, 0x5E, 0x41, 0x5E, 0x41, 0x5F, 0xC3]);
    code.push((update, u));
    // the call, then add rsp, 0x28; ret
    let mut c = t.script_update.bytes.to_vec();
    c.extend([0x48, 0x83, 0xC4, 0x28, 0xC3]);
    code.push((call, c));
    // the entry of the tests: sub rsp, 0x28; jmp to the call
    let mut e = vec![0x48, 0x83, 0xEC, 0x28, 0xE9];
    e.extend(rel32(SCRIPT_JOB + 9, call));
    code.push((SCRIPT_JOB, e));
    code
}

/// The script job of one title frame: the title's script update with the pause flag `paused`,
/// called as the job calls it.
fn script_job(paused: u8) {
    let f: extern "win64" fn(u8) = unsafe { std::mem::transmute(image() + u64::from(SCRIPT_JOB)) };
    f(paused);
}

/// The calls of the title's script update so far.
fn updates() -> u32 {
    unsafe { cell::<u32>(UPDATES).read_volatile() }
}

/// The table against the title's executable (version 1.0.2.1): the update's call of its reader,
/// each cheat function's first bytes and its slot in the title's cheat table (an address at the
/// image's preferred base), and the clock setter's first bytes. Nothing is written, nothing of
/// the file is kept. Passes without the file.
#[test]
#[ignore = "reads the title's executable: cargo test -- --ignored"]
fn the_table_is_the_titles() {
    let path = std::env::var_os("NATIV64_TITLE_EXE").unwrap_or_else(|| "/path/to/game/title.exe".into());
    let Ok(data) = std::fs::read(path) else {
        eprintln!("no title executable: nothing compared");
        return;
    };
    assert_eq!(hooks::source_sha256(&data), Some(hooks::REVIEWED_SHA256));
    let pe = nativ64_loader::Pe::parse(&data).unwrap();
    assert_eq!(pe.size_of_image, common::BUILD.1);
    let at = |rva: usize, len: usize| -> &[u8] {
        let rva = rva as u32;
        let s = pe.sections.iter().find(|s| rva >= s.virtual_address && rva + len as u32 <= s.virtual_address + s.raw_size).unwrap();
        let o = (s.raw_offset + rva - s.virtual_address) as usize;
        &data[o..o + len]
    };
    const PREFERRED: u64 = 0x1_4000_0000;
    let t = table();
    assert_eq!(at(t.tick.rva, 5), t.tick.bytes);
    for &(rva, bytes) in t.transition_evidence {
        assert_eq!(at(rva, bytes.len()), bytes, "world predicate at +{rva:#x}");
    }
    for &(rva, bytes) in t.position_evidence {
        assert_eq!(at(rva, bytes.len()), bytes, "position at +{rva:#x}");
    }
    for &(rva, bytes) in t.speed_evidence {
        assert_eq!(at(rva, bytes.len()), bytes, "speed at +{rva:#x}");
    }
    assert_eq!(at(t.script_update.rva, 5), t.script_update.bytes);
    for &(rva, bytes) in t.script_update_evidence {
        assert_eq!(at(rva, bytes.len()), bytes, "script update at +{rva:#x}");
    }
    for &(rva, bytes) in t.player_evidence {
        assert_eq!(at(rva, bytes.len()), bytes);
    }
    for f in t.cheats {
        assert_eq!(at(f.rva, f.entry.len()), f.entry, "cheat {}", f.index);
        let slot = u64::from_le_bytes(at(t.dispatch + 8 * f.index, 8).try_into().unwrap());
        assert_eq!(slot, PREFERRED + f.rva as u64, "cheat {}'s slot", f.index);
    }
    assert_eq!(at(t.clock_forward, t.clock_forward_entry.len()), t.clock_forward_entry);
    let m = t.money.unwrap();
    for c in [m.is_player, m.inventory_of, m.list_item, m.add, m.free] {
        assert_eq!(at(c.rva, c.entry.len()), c.entry, "money call at +{:#x}", c.rva);
    }
    for &(rva, bytes) in m.evidence {
        assert_eq!(at(rva, bytes.len()), bytes, "money reward at +{rva:#x}");
    }
    // the money item's hash is in the image only in the two money rewards' code
    let item = m.item.to_le_bytes();
    assert_eq!(data.windows(4).filter(|w| *w == item).count(), 2);
}

#[test]
fn money_goes_through_the_titles_money_pickup_path_once_per_pick() {
    let _l = lock();
    let m = table().money.unwrap();
    let adds = || unsafe { cell::<u32>(ADDS).read_volatile() };
    let before = adds();
    for key in ["cash_10k", "cash_1m"] {
        assert_eq!(hle_cheats::available(item(key)), Ok(()), "{key}");
    }
    frame();
    assert_eq!(adds(), before, "nothing unpicked");
    for (key, dollars) in [("cash_10k", 10_000f32), ("cash_1m", 1_000_000f32)] {
        unsafe { cell::<u64>(FREED).write_volatile(0) };
        hle_cheats::request(item(key)).unwrap();
        assert_eq!(adds(), before + u32::from(key == "cash_1m"), "not before the title's update");
        frame();
        let base = image();
        let seen = unsafe { cell::<[u32; 2]>(ITEM_SEEN).read_volatile() };
        assert_eq!(seen, [m.item, dollars.to_bits()], "{key}");
        assert_eq!(unsafe { cell::<u64>(INV_SEEN).read_volatile() }, base + u64::from(INVENTORY));
        assert_eq!(unsafe { cell::<u64>(VT_SEEN).read_volatile() }, base + m.transaction_vtable as u64);
        assert_eq!(unsafe { cell::<u32>(SRC_SEEN).read_volatile() }, m.source);
        assert_eq!(unsafe { cell::<u32>(KIND_SEEN).read_volatile() }, m.kind);
        assert_eq!(unsafe { cell::<u32>(FLAGS_SEEN).read_volatile() }, 0);
        assert_eq!(unsafe { cell::<u64>(FREED).read_volatile() }, base + u64::from(LIST), "the list freed");
    }
    assert_eq!(adds(), before + 2);
    // a ped whose handle is not a player's: nothing added
    let handle = cell::<u32>(PED + 0x9C);
    unsafe { handle.write_volatile(0x1FFFF) };
    hle_cheats::request(item("cash_10k")).unwrap();
    frame();
    assert_eq!(adds(), before + 2);
    unsafe { handle.write_volatile(5) };
    frame();
    // no player: dropped
    let player = cell::<u64>(table().player as u32);
    let ped = unsafe { player.read_volatile() };
    unsafe { player.write_volatile(0) };
    hle_cheats::request(item("cash_1m")).unwrap();
    frame();
    unsafe { player.write_volatile(ped) };
    frame();
    assert_eq!(adds(), before + 2);
}

#[test]
fn a_handle_change_during_money_preparation_refuses_add_and_frees_the_list() {
    let _l = lock();
    let before = unsafe { cell::<u32>(ADDS).read_volatile() };
    let handle = cell::<u32>(PED + table().player_handle_at as u32);
    let old = unsafe { handle.read_volatile() };
    unsafe {
        cell::<u64>(FREED).write_volatile(0);
        cell::<u32>(REPLACE_HANDLE_MASK).write_volatile(1 << 22);
    }
    hle_cheats::request(item("cash_10k")).unwrap();
    frame();
    let after = unsafe { handle.read_volatile() };
    unsafe {
        cell::<u32>(REPLACE_HANDLE_MASK).write_volatile(0);
        handle.write_volatile(old);
    }
    assert_eq!(after, old ^ (1 << 22));
    assert_eq!(unsafe { cell::<u32>(ADDS).read_volatile() }, before);
    assert_eq!(unsafe { cell::<u64>(FREED).read_volatile() }, image() + u64::from(LIST));
}

#[test]
fn changed_image_evidence_refuses_only_the_affected_features() {
    let name = "changed_image_evidence_refuses_only_the_affected_features";
    if let Some(scenario) = common::scenario() {
        let (rva, offset) = match scenario.as_str() {
            "script guard" => (script::at(Native::Ped), 15), // last byte beyond displaced prologue
            "ped ID" => (script::at(Native::Ped), script::ID_AT),
            "frame ID" => (script::at(Native::Frame), script::ID_AT + 2),
            "inventory" | "digest" => (script::at(Native::Inventory), 0),
            "move" => (script::at(Native::SetCoords), 2),
            "waypoint" => (script::at(Native::WaypointCoords), 2),
            "position" => (0x3501D6, 4),
            "speed" => (0x4e40aa0, 7), // plain vs interpolated physics branch
            "repair" => (script::at(Native::Tank), 13), // the register the handler keeps the context in
            "guid" => (script::at(Native::Guid), script::ID_AT + 3), // embedded ID
            "record" => (script::pdata_at(Native::Item), 0), // .pdata bounds
            _ => unreachable!(),
        };
        let _image = common::load(&common::title_shaped(), Provider::new(move |patcher| {
            let mut seeds = code();
            let digest = if scenario == "digest" {
                // All mapped slices match, but the file that supplied them does not.
                patcher.source().and_then(hooks::source_sha256)
            } else {
                seeds.patches.iter_mut().find(|p| p.rva == rva).unwrap().write[offset] ^= 1;
                Some(hooks::REVIEWED_SHA256)
            };
            patcher.apply(&seeds).unwrap();
            let base = patcher.base();
            hle_cheats::switch_on();
            loader::with_patcher(patcher, || {
                match digest {
                    Some(d) => hooks::vkx_cheats(HASH, base as usize, d, true),
                    None => hooks::vkx_cheats(HASH, base as usize, [0; 32], true),
                }
            });
            if matches!(scenario.as_str(), "digest" | "script guard" | "ped ID" | "frame ID") {
                let site = script::site();
                assert_eq!(patcher.bytes(site.rva, site.expect.len()).unwrap(), site.expect.as_slice());
                for key in ["repair_vehicle", "pocket_cash", "bookmarks"] {
                    assert_eq!(hle_cheats::available(item(key)), Err(hle_cheats::Refusal::Unavailable));
                }
            }
            if matches!(scenario.as_str(), "repair" | "digest") {
                assert_eq!(hle_cheats::request(item("repair_vehicle")), Err(hle_cheats::Refusal::Unavailable));
            }
            if matches!(scenario.as_str(), "move" | "digest") {
                assert_eq!(hle_cheats::available(item("bookmarks")), Err(hle_cheats::Refusal::Unavailable));
            }
            if scenario == "move" { hidden_bookmarks_do_not_open_or_rewrite_the_file(); }
            if scenario == "waypoint" { assert!(hle_cheats::available(item("bookmarks")).is_ok()); }
            if matches!(scenario.as_str(), "position" | "speed" | "digest") {
                assert_eq!(nativ64_title::hle::cheats::vehicle_speed_text().as_deref(), Some("unverified build/path"));
            }
            if matches!(scenario.as_str(), "inventory" | "guid" | "record" | "digest") {
                assert_eq!(hle_cheats::request(item("pocket_cash")), Err(hle_cheats::Refusal::Unavailable));
            }
            assert!(hle_cheats::available(item("noon")).is_ok());
        }));
    } else {
        for scenario in ["script guard", "ped ID", "frame ID", "inventory", "guid", "record", "digest", "repair", "speed", "position", "move", "waypoint"] {
            let out = common::in_child(name, scenario, &[("NATIV64_SPEEDOMETER", "1")]);
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        }
    }
}

#[test]
fn no_dispatch_without_session_and_player_boundary_evidence() {
    let name = "no_dispatch_without_session_and_player_boundary_evidence";
    if let Some(scenario) = common::scenario() {
        let _image = common::load(&common::title_shaped(), Provider::new(move |p| {
            let mut seeds = code();
            let mut break_at = |rva| seeds.patches.iter_mut().find(|p| p.rva == rva).unwrap().write[0] ^= 1;
            let reason = match scenario.as_str() {
                "session" => {
                    break_at(nativ64_title::tables::hooks::hooks(HASH).unwrap().render_phases_create.unwrap().rva as u32);
                    hle_cheats::Refusal::NotHooked
                }
                "player" => {
                    break_at(table().player_evidence[0].0 as u32);
                    hle_cheats::Refusal::UnverifiedPlayer
                }
                "transition" => {
                    break_at(0x51ed083);
                    hle_cheats::Refusal::UnverifiedPlayer
                }
                "handle" => {
                    break_at(0x4F1535B); // constructor no longer packs the reviewed sequence
                    hle_cheats::Refusal::UnverifiedPlayer
                }
                _ => unreachable!(),
            };
            p.apply(&seeds).unwrap();
            let base = p.base();
            p.apply(&dispatch(base)).unwrap();
            hle_cheats::switch_on();
            loader::with_patcher(p, || {
                hooks::vkx_cheats(HASH, base as usize, hooks::REVIEWED_SHA256, true);
            });
            assert_eq!(hle_cheats::available(item("noon")), Err(reason));
        }));
    } else {
        for scenario in ["session", "player", "handle", "transition"] {
            let out = common::in_child(name, scenario, &[]);
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        }
    }
}

#[test]
fn clock_draft_previews_both_days_and_only_enter_queues_a_copy() {
    let _l = lock();
    let dir = std::env::temp_dir().join(format!("clock-menu-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    settings::init_vkx_menu_at(dir.join("settings.ini"), |_| {});
    let clock = cell::<[i32; 3]>(table().clock as u32);
    let seen = || unsafe { cell::<[i32; 3]>(CLOCK_SEEN).read_volatile() };
    unsafe { clock.write_volatile([23, 59, 0]); cell::<[i32; 3]>(CLOCK_SEEN).write_volatile([-1; 3]); }
    let runs = hle_cheats::runs();
    press(68);
    press(105);
    for _ in 0..row("clock_picker") { press(108); }
    assert!(text().contains("Pick a clock time  choose time"));
    press(28);
    frame(); // the requested clock snapshot, not a call to the setter
    assert!(text().contains("Draft 23:59 (same day)"));
    press(103);
    assert!(text().contains("Draft 00:00 (next day)"));
    press(106);
    assert!(text().contains("Draft 01:00 (next day)"), "not the next page");
    press(1);
    assert!(text().starts_with("Cheats") && !text().contains("Draft"));
    frame();
    assert_eq!(seen(), [-1; 3]);
    press(28);
    frame();
    press(103);
    press(28);
    press(108); // change row before the title gets the request
    assert_eq!(seen(), [-1; 3]);
    frame();
    assert_eq!(seen(), [0, 0, 0]);
    frame();
    assert_eq!(hle_cheats::runs(), runs + 1);
    press(103);
    press(28);
    frame();
    press(28); // 23:59:00, same day when shown
    unsafe { clock.write_volatile([23, 59, 1]) };
    frame();
    assert!(text().contains("Clock not set"));
    assert_eq!(seen(), [0, 0, 0], "do not silently advance the date");
    press(106);
    assert!(text().starts_with("Cheats"), "one page: the arrows browse no tabs (vkx's menu owns them)");
    press(68);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_held_confirm_is_not_replayed_after_focus_loss_or_a_full_queue() {
    let _l = lock();
    let dir = std::env::temp_dir().join(format!("confirm-menu-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    settings::init_vkx_menu_at(dir.join("settings.ini"), |_| {});
    glue::vkx_menu_key(KeyEvent::Focus(true));
    press(68);
    press(105);
    for _ in 0..TOP_ROWS { press(108); } // the first catalog row
    let enter = |down| glue::vkx_menu_key(KeyEvent::Key { code: 28, down });
    for full in [false, true] {
        let before = hle_cheats::runs();
        if full {
            for _ in 0..cheats::Queue::LIMIT { hle_cheats::request(item("wanted_up")).unwrap(); }
        }
        enter(true);
        if full { assert!(text().contains(hle_cheats::Refusal::Busy.text())); }
        frame();
        enter(true); // repeat, now with space in the queue
        glue::vkx_menu_key(KeyEvent::Focus(false));
        glue::vkx_menu_key(KeyEvent::Focus(true));
        glue::vkx_menu_key(KeyEvent::Held(28)); // held when focus returned
        enter(true); // repeated down, still not a press
        enter(false);
        for _ in 0..=cheats::Queue::LIMIT { frame(); }
        let expected = if full { cheats::Queue::LIMIT as u32 } else { 1 };
        assert_eq!(hle_cheats::runs() - before, expected);
        press(28);
        frame();
        assert_eq!(hle_cheats::runs() - before, expected + 1, "fresh press still works");
    }
    let before = hle_cheats::runs();
    glue::vkx_menu_key(KeyEvent::Focus(false)); // Enter pressed elsewhere
    glue::vkx_menu_key(KeyEvent::Focus(true));
    glue::vkx_menu_key(KeyEvent::Held(28));
    frame();
    assert_eq!(hle_cheats::runs(), before);
    glue::vkx_menu_key(KeyEvent::Focus(false)); // Enter released elsewhere
    glue::vkx_menu_key(KeyEvent::Focus(true)); // absent from this snapshot
    press(28);
    frame();
    assert_eq!(hle_cheats::runs(), before + 1);
    press(68);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn speedometer_samples_only_current_vehicle_data_on_the_title_tick() {
    let name = "speedometer_samples_only_current_vehicle_data_on_the_title_tick";
    let Some(scenario) = common::scenario() else {
        for (case, env) in [("off", None), ("invalid", Some("true")), ("metric", Some("1")), ("imperial", Some("mph"))] {
            let env: Vec<_> = env.map(|v| ("NATIV64_SPEEDOMETER", v)).into_iter().collect();
            let out = common::in_child(name, case, &env);
            assert!(out.status.success(), "{case}: {}", String::from_utf8_lossy(&out.stderr));
        }
        return;
    };
    let _l = lock();
    let text = nativ64_title::hle::cheats::vehicle_speed_text;
    if matches!(scenario.as_str(), "off" | "invalid") {
        assert_eq!(text(), None);
        return;
    }
    let stopped = Some(if scenario == "imperial" { "0 mph" } else { "0 km/h" });
    assert_eq!(text().as_deref(), Some("—"), "not in a vehicle");
    // Two live entities at index zero in different pools. The script ID is NOT a u32 handle.
    let ped_pool = 0xb060000;
    let car_pool = ped_pool + 0x100;
    let vehicle = car_pool + 0x100;
    let ped_component = vehicle + 0x200;
    let storage = ped_component + 0x1000;
    let address = |rva: u32| cell::<u8>(rva) as usize;
    let put = |at, rva| unsafe { cell::<usize>(at).write_unaligned(address(rva)) };
    let set = |at, value| unsafe { cell::<u32>(at).write_unaligned(value) };
    for (pool, which, entity) in [(ped_pool, 3, PED), (car_pool, 4, vehicle)] {
        put(0xabbe7c0 + 8 * which, pool);
        put(pool, entity);
        set(pool + 8, 0x100);
        put(pool + 0x28, pool + 0x60);
        set(pool + 0x30, 1);
        set(pool + 0x60, 1 | (7 << 17));
        set(entity + 0x9c, (7 << 22) | which << 17);
    }
    set(vehicle + 0x30, 2);
    set(0xabbeecc, 0x48);
    put(0xabbeed8, storage);
    put(0xabbeee8, storage + 0x100);
    put(storage + 0x570, ped_component);
    set(storage + 0x578, 0x900);
    put(ped_component + 8, PED + 3);
    set(ped_component + 0x10, 0x20);
    put(ped_component + 0x898, vehicle);
    let pool = 0xabbf3b0 + 4 * 0x238;
    set(pool + 0x14, 2);
    put(pool + 0x20, storage + 0x600);
    put(pool + 0x30, storage + 0x700);
    unsafe { cell::<u8>(pool + 0x77).write(1); }
    put(storage + 0x710, storage + 0x780);
    put(storage + 0x700, storage + 0x800);
    set(storage + 0x708, 0x40);
    put(storage + 0x808, vehicle + 3); // tagged owner
    put(vehicle + 0x38, storage + 0xa00);
    put(storage + 0xa28, storage + 0xb00);
    frame();
    assert_eq!(text().as_deref(), Some("—"), "first position has no independent check");
    // Real time between the two title ticks; all quantitative acceptance tests use an injected clock.
    std::thread::sleep(std::time::Duration::from_millis(5));
    frame();
    assert_eq!(text().as_deref(), stopped);
    set(car_pool + 0x60, 1 | (8 << 17)); // stale handle still in vehicle; pool slot reused
    for _ in 0..3 { assert_eq!(text().as_deref(), stopped, "drawing does not resample"); }
    frame();
    assert_eq!(text().as_deref(), Some("—"));
    set(car_pool + 0x60, 1 | (7 << 17));
    // With no primary vector the native uses the other source at +0xd0.
    put(storage + 0xa20, storage + 0xc00);
    unsafe { cell::<usize>(storage + 0xa28).write_unaligned(0); }
    frame();
    std::thread::sleep(std::time::Duration::from_millis(5));
    frame();
    assert_eq!(text().as_deref(), stopped);
    let phases = nativ64_title::tables::hooks::hooks(HASH).unwrap().render_phases_create.unwrap();
    let restart: extern "win64" fn() -> u64 = unsafe { std::mem::transmute(image() + phases.rva as u64) };
    restart();
    assert_eq!(text().as_deref(), Some("—"), "session start clears the cached number before another tick");
    frame();
    assert_eq!(text().as_deref(), Some("—"), "same vehicle but no sample in the new session yet");
    set(storage + 0xa18, 0x20 << 16); // interpolation flag at body+0x1a
    frame();
    std::thread::sleep(std::time::Duration::from_millis(5));
    frame();
    assert_eq!(text().as_deref(), Some("—"), "never interpret packed physics as direct velocity");
}

#[test]
fn a_loading_screen_or_character_switch_discards_the_pick_even_with_the_same_ped() {
    let _l = lock();
    let state = 0x76d4a40;
    for (mode, flag) in [(0, 0x7453ed0), (0, state + 0x48), (3, state + 0x188),
                         (4, state + 0x1f8), (5, state + 0x2c8)] {
        hle_cheats::request(item("health")).unwrap();
        let before = hle_cheats::runs();
        unsafe { cell::<u32>(state).write_volatile(mode); cell::<u8>(flag).write_volatile(1); }
        frame();
        assert_eq!(hle_cheats::request(item("health")), Err(hle_cheats::Refusal::WorldChanged));
        unsafe { cell::<u8>(flag).write_volatile(0); cell::<u32>(state).write_volatile(0); }
        frame();
        assert_eq!(hle_cheats::runs(), before);
    }
}

fn hidden_bookmarks_do_not_open_or_rewrite_the_file() {
    let dir = std::env::temp_dir().join(format!("hidden-bookmarks-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("cheats-bookmarks.ini");
    let saved = "next=10\n9=1,2,3\n";
    std::fs::write(&path, saved).unwrap();
    settings::init_vkx_menu_at(dir.join("settings.ini"), |_| {});
    press(68); press(105); press(103); // wrap to last visible row
    assert!(!text().contains("Bookmarks"));
    press(28);
    assert!(!text().contains("Save current position"));
    assert_eq!(std::fs::read_to_string(path).unwrap(), saved);
    press(68); std::fs::remove_dir_all(dir).unwrap();
}
