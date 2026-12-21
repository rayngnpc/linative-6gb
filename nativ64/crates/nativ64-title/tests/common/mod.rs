//! What the hook set tests share (`vkx_sets.rs`, `cheats.rs`): an image shaped as the title's
//! build, the sites the cheats compare, checks of what a placed site holds, a sparse snapshot of
//! an image to tell which bytes changed, and a child process for the tests that need a fresh
//! process (the sets keep state that is set once per process).
//!
//! `build`, `put16`/`put32`/`put64` and `read_abs` are copied from the earlier integration's
//! `tests/patches.rs` (GPL-3.0-or-later, as this crate), with the stamp of `titled` there.

#![allow(dead_code)]

use nativ64_title::tables::hooks::Function;
use nativ64::image_patch::{Patch, PatchSet, Provider};
use nativ64_loader::{Image, LoadOptions};

/// The hash the vendored tables are keyed by (`hooks::table_key`, private there).
pub const HASH: &str = nativ64_title::tables::KNOWN_BUILDS[0].blake3;

/// The build the provider checks for: PE stamp and `SizeOfImage`.
pub const BUILD: (u32, u32) = nativ64_title::glue::BUILD;

/// The title's `.rdata` and `.data` starts, as the earlier integration's tests lay its image out.
pub const RDATA: u32 = 0x05f4_1000;
pub const DATA: u32 = 0x067e_2000;
/// The title's exception (unwind) table: RVA and length. The script native scan reads it.
pub const PDATA: (u32, u32) = (0x0abc_f000, 0x0036_cbac);

/// The write-combined heap's size the capacities set writes (`hooks::WC_HEAP`, private there).
pub const WC_HEAP: u64 = 0xF000_0000;
/// The alias pool's page count the capacities set writes (`hooks::ALIAS_PAGES`).
pub const ALIAS_PAGES: u32 = 0xFFFF;

pub const CAMERA_RVA: u32 = 0xe4_e3d0;
pub const CAMERA_ENTRY: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53];
pub const MOVIE_SLOT: u32 = 0x62f_3388;
pub const MOVIE_BUILDER: u64 = 0x1a3_0040;

/// Seed the input sites with their relocated contents. Damage deliberately includes
/// another *executable* target: a slot pointing to any old function isn't enough.
pub fn seed_input(p: &mut nativ64::image_patch::Patcher, stale_camera: bool, stale_slot: bool) {
    let mut entry = CAMERA_ENTRY;
    if stale_camera { entry[7] ^= 1; }
    let ptr = p.base() + MOVIE_BUILDER + u64::from(stale_slot);
    p.apply(&PatchSet { name: "input fixture".into(), patches: vec![
        Patch::new("look_pull", CAMERA_RVA, &[0;8], &entry),
        Patch::new("movie builder pointer", MOVIE_SLOT, &[0;8], &ptr.to_le_bytes()),
    ] }).unwrap();
}

/// The output size checks of `hooks::output_size`.
pub const POOL_CHECK: u32 = 0x247_af25;
pub const POOL_OLD: [u8; 8] = [0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0x76, 0x01];
pub const POOL_NEW: [u8; 8] = [0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0xeb, 0x01];
/// `hooks::ui_pool_for_resolution`'s two sites (Series X, Series S) and their bytes.
pub const UI_POOL_X: (u32, [u8; 5]) = (0x0247_AD4A, [0xB9, 0x00, 0x00, 0x00, 0x04]);
pub const UI_POOL_S: (u32, [u8; 5]) = (0x0247_AD45, [0xB8, 0x00, 0x00, 0x20, 0x05]);

fn put16(b: &mut [u8], o: usize, v: u16) {
    b[o..o + 2].copy_from_slice(&v.to_le_bytes());
}
fn put32(b: &mut [u8], o: usize, v: u32) {
    b[o..o + 4].copy_from_slice(&v.to_le_bytes());
}
fn put64(b: &mut [u8], o: usize, v: u64) {
    b[o..o + 8].copy_from_slice(&v.to_le_bytes());
}

/// A PE32+ of `size` bytes in memory, all of it zero: `.text` (read, execute) up to `rdata`,
/// `.rdata` (read) up to `data`, `.data` (read, write) after. No raw data: the mapping is
/// anonymous and costs nothing past the pages written.
fn build(size: u32, rdata: u32, data: u32) -> Vec<u8> {
    // the headers, then .data's only raw bytes: an empty relocation block (images of tests that
    // run together cannot all sit at the preferred base)
    let mut f = vec![0u8; 0x600];
    put32(&mut f, 0x400, data);
    put32(&mut f, 0x404, 8);
    f[..2].copy_from_slice(b"MZ");
    put32(&mut f, 0x3c, 0x80);
    let nt = 0x80;
    f[nt..nt + 4].copy_from_slice(b"PE\0\0");
    let fh = nt + 4;
    put16(&mut f, fh, 0x8664);
    put16(&mut f, fh + 2, 3);
    put16(&mut f, fh + 16, 240);
    put16(&mut f, fh + 18, 0x22);
    let opt = fh + 20;
    put16(&mut f, opt, 0x20b);
    put32(&mut f, opt + 16, 0);
    put64(&mut f, opt + 24, 0x1_6000_0000);
    put32(&mut f, opt + 32, 0x1000);
    put32(&mut f, opt + 36, 0x200);
    put32(&mut f, opt + 56, size);
    put32(&mut f, opt + 60, 0x400);
    put32(&mut f, opt + 108, 16);
    put32(&mut f, opt + 112 + 5 * 8, data);
    put32(&mut f, opt + 112 + 5 * 8 + 4, 8);
    let mut sh = opt + 240;
    for (name, at, end, flags) in [
        (&b".text"[..], 0x1000, rdata, 0x6000_0020u32),
        (b".rdata", rdata, data, 0x4000_0040),
        (b".data", data, size, 0xC000_0040),
    ] {
        f[sh..sh + name.len()].copy_from_slice(name);
        put32(&mut f, sh + 8, end - at);
        put32(&mut f, sh + 12, at);
        put32(&mut f, sh + 36, flags);
        if at == data {
            put32(&mut f, sh + 16, 0x200);
            put32(&mut f, sh + 20, 0x400);
        }
        sh += 40;
    }
    f
}

/// An image of zeros with the title's PE stamp and size: the build check passes, and every
/// place of the tables lies inside it.
pub fn title_shaped() -> Vec<u8> {
    let mut f = build(BUILD.1, RDATA, DATA);
    put32(&mut f, 0x88, BUILD.0);
    // the exception directory: data directory 3 of the optional header at 0x98
    put32(&mut f, 0x98 + 112 + 3 * 8, PDATA.0);
    put32(&mut f, 0x98 + 112 + 3 * 8 + 4, PDATA.1);
    f
}

pub fn load(f: &[u8], provider: Provider) -> Image {
    Image::load(f, &LoadOptions { patches: Some(provider), ..LoadOptions::default() }).unwrap()
}

/// `len` bytes at the absolute address `addr`.
pub fn read_abs(addr: u64, len: usize) -> Vec<u8> {
    unsafe { std::slice::from_raw_parts(addr as *const u8, len) }.to_vec()
}

/// What a set puts at a site.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `loader::detour`: a jump to a relay, the displaced bytes copied after it (with these
    /// RIP-relative displacements re-aimed) and a jump back.
    Detour(Vec<usize>),
    /// `loader::replace`: a jump to a relay, for good.
    Replace,
    /// `loader::call_site`: a call of a relay.
    Call,
    /// `loader::patch` with these new bytes.
    Patch(Vec<u8>),
    /// One of the capacities set's four instructions that address the alias pool's page table:
    /// the same instruction, aimed at a data room after the image.
    Lea,
}

impl Kind {
    /// The count of the provider's line this kind adds to: 0 detours, 1 replaced, 2 patches.
    pub fn column(&self) -> usize {
        match self {
            Kind::Detour(_) => 0,
            Kind::Replace => 1,
            Kind::Call | Kind::Patch(_) | Kind::Lea => 2,
        }
    }
}

/// One place a set compares and writes: the set's name as the provider's line says it, the
/// function or site, its offset and the bytes its table expects there.
#[derive(Clone, Debug)]
pub struct Site {
    pub set: &'static str,
    pub name: String,
    pub rva: u32,
    pub expect: Vec<u8>,
    pub kind: Kind,
}

fn function(set: &'static str, name: &str, f: &Function, kind: Kind) -> Site {
    Site { set, name: name.to_owned(), rva: f.rva as u32, expect: f.entry.to_vec(), kind }
}

fn detour(set: &'static str, name: &str, f: &Function) -> Site {
    function(set, name, f, Kind::Detour(f.rip_relative.to_vec()))
}

fn call(set: &'static str, name: &str, rva: usize, bytes: [u8; 5]) -> Site {
    Site { set, name: name.to_owned(), rva: rva as u32, expect: bytes.to_vec(), kind: Kind::Call }
}

fn patch(set: &'static str, name: &str, rva: usize, old: &[u8], new: &[u8]) -> Site {
    Site { set, name: name.to_owned(), rva: rva as u32, expect: old.to_vec(), kind: Kind::Patch(new.to_vec()) }
}

pub fn range_sites() -> [Site; 2] {
    use nativ64_title::hooks::range_allocator::{FREE_NODE, SLOT_ENSURE};
    [detour("range_allocator", "slot_ensure", &SLOT_ENSURE),
     patch("range_allocator", "is_free_node", FREE_NODE.rva, FREE_NODE.old, FREE_NODE.new)]
}

pub fn cheats_site() -> Site {
    let t = nativ64_title::tables::cheats::table(HASH).unwrap();
    call("cheats", "the cheat input update's call of its reader", t.tick.rva, t.tick.bytes)
}

/// The sites of the set `set` alone.
pub fn of_set(sites: &[Site], set: &str) -> Vec<Site> {
    sites.iter().filter(|s| s.set == set).cloned().collect()
}

/// The places' expected bytes written over the zeros of the image, as one set. Two sites may
/// not overlap unless they are the same place with the same bytes.
pub fn seeds(sites: &[Site]) -> PatchSet {
    let mut seeds: Vec<Patch> = Vec::new();
    let mut placed: Vec<&Site> = Vec::new();
    for s in sites {
        let (a0, a1) = (s.rva as usize, s.rva as usize + s.expect.len());
        if let Some(o) = placed.iter().find(|o| a0 < o.rva as usize + o.expect.len() && (o.rva as usize) < a1) {
            assert!(o.rva == s.rva && o.expect == s.expect, "{} {} and {} {} overlap", s.set, s.name, o.set, o.name);
            continue;
        }
        placed.push(s);
        seeds.push(Patch::new(format!("seed {} {}", s.set, s.name), s.rva, &vec![0; s.expect.len()], &s.expect));
    }
    PatchSet { name: "seed".into(), patches: seeds }
}

/// Whether `rva` lies in one of `sites`.
pub fn in_a_site(sites: &[Site], rva: usize) -> bool {
    sites.iter().any(|s| (s.rva as usize..s.rva as usize + s.expect.len()).contains(&rva))
}

/// The pages of an image that hold a byte other than 0, kept to tell later which bytes
/// changed (an image of the title's size is mostly pages never written).
pub struct Snapshot {
    pages: std::collections::HashMap<usize, Vec<u8>>,
    len: usize,
}

const PAGE: usize = 0x1000;

fn zero(page: &[u8]) -> bool {
    // SAFETY: any byte pattern is a u64.
    let (head, words, tail) = unsafe { page.align_to::<u64>() };
    head.iter().all(|&b| b == 0) && words.iter().all(|&w| w == 0) && tail.iter().all(|&b| b == 0)
}

impl Snapshot {
    pub fn of(image: &[u8]) -> Snapshot {
        let pages = image
            .chunks(PAGE)
            .enumerate()
            .filter(|(_, p)| !zero(p))
            .map(|(i, p)| (i, p.to_vec()))
            .collect();
        Snapshot { pages, len: image.len() }
    }

    /// The offsets of the bytes of `image` that differ from the snapshot's.
    pub fn changed(&self, image: &[u8]) -> Vec<usize> {
        assert_eq!(image.len(), self.len);
        let mut changed = Vec::new();
        for (i, now) in image.chunks(PAGE).enumerate() {
            match self.pages.get(&i) {
                Some(was) if was.as_slice() != now => {
                    changed.extend((0..now.len()).filter(|&k| now[k] != was[k]).map(|k| i * PAGE + k));
                }
                Some(_) => {}
                None if !zero(now) => changed.extend((0..now.len()).filter(|&k| now[k] != 0).map(|k| i * PAGE + k)),
                None => {}
            }
        }
        changed
    }
}

/// Where the rel32 of the `jmp` or `call` at absolute `at` goes.
pub fn branch_target(at: u64) -> u64 {
    let op = read_abs(at, 5);
    (at + 5).wrapping_add_signed(i64::from(i32::from_le_bytes(op[1..5].try_into().unwrap())))
}

/// The image at `base` of `size` bytes as the patcher's rooms see it: an address after the
/// image that a 32-bit displacement from its start reaches.
pub fn in_a_room(base: u64, size: usize, at: u64) -> bool {
    at >= base + size as u64 && at - base < 1 << 31
}

/// The relay at `slot`: `jmp [rip+0]` and an absolute address, not one in the image.
fn check_relay(base: u64, size: usize, slot: u64, what: &str) -> u64 {
    let r = read_abs(slot, 14);
    assert_eq!(r[..6], [0xff, 0x25, 0, 0, 0, 0], "{what}: a relay at {slot:#x}");
    let hook = u64::from_le_bytes(r[6..].try_into().unwrap());
    assert!(hook != 0 && !(base..base + size as u64).contains(&hook), "{what}: the relay goes to {hook:#x}");
    hook
}

/// What a placed site holds, for each kind (`site` read at `base`); for a detour the address of
/// the copy that runs the function as it was.
pub fn check_placed(base: u64, size: usize, site: &Site) -> Option<u64> {
    let what = format!("{} {} at +{:#x}", site.set, site.name, site.rva);
    let at = base + u64::from(site.rva);
    let now = read_abs(at, site.expect.len());
    match &site.kind {
        Kind::Patch(new) => {
            assert_eq!(&now, new, "{what}");
            None
        }
        Kind::Lea => {
            assert_eq!(now[..3], site.expect[..3], "{what}: the same instruction");
            let to = (at + 7).wrapping_add_signed(i64::from(i32::from_le_bytes(now[3..7].try_into().unwrap())));
            assert!(in_a_room(base, size, to), "{what}: aimed at {to:#x}");
            None
        }
        Kind::Call => {
            assert_eq!(now[0], 0xe8, "{what}: a call");
            let slot = branch_target(at);
            assert!(in_a_room(base, size, slot), "{what}: calls {slot:#x}");
            check_relay(base, size, slot, &what);
            None
        }
        Kind::Replace | Kind::Detour(_) => {
            assert_eq!(now[0], 0xe9, "{what}: a jump");
            assert!(now[5..].iter().all(|&b| b == 0xcc), "{what}: int3 after the jump: {now:02x?}");
            let slot = branch_target(at);
            assert!(in_a_room(base, size, slot), "{what}: jumps to {slot:#x}");
            check_relay(base, size, slot, &what);
            let Kind::Detour(rip_relative) = &site.kind else { return None };
            // the copy: the displaced bytes, each RIP-relative operand aimed where it was, then a
            // jump back after them
            let len = site.expect.len();
            let copy = slot + 14;
            let moved = read_abs(copy, len);
            for k in 0..len {
                if !rip_relative.iter().any(|&o| (o..o + 4).contains(&k)) {
                    assert_eq!(moved[k], site.expect[k], "{what}: byte {k} of the copy");
                }
            }
            for &o in rip_relative {
                let disp = |b: &[u8]| i64::from(i32::from_le_bytes(b[o..o + 4].try_into().unwrap()));
                let was = (at + o as u64 + 4).wrapping_add_signed(disp(&site.expect));
                let now = (copy + o as u64 + 4).wrapping_add_signed(disp(&moved));
                assert_eq!(now, was, "{what}: the copy's operand at {o}");
            }
            assert_eq!(read_abs(copy + len as u64, 1), [0xe9], "{what}: the copy's jump back");
            assert_eq!(branch_target(copy + len as u64), at + len as u64, "{what}: the copy goes back after the entry");
            Some(copy)
        }
    }
}

// ---- a test in a child process ----

/// Set in a child process to the scenario it runs.
pub const CHILD: &str = "NATIV64_TITLE_HOOKTEST_CHILD";

/// The scenario this process runs, if it is a child of [`in_child`].
pub fn scenario() -> Option<String> {
    std::env::var(CHILD).ok()
}

/// Runs the test `test` of this binary alone in a child process with `scenario`: `HOME` an empty
/// folder of its own, no other `NATIV64_` or `LARP_` variable but `env`.
pub fn in_child(test: &str, scenario: &str, env: &[(&str, &str)]) -> std::process::Output {
    let home = std::env::temp_dir().join(format!("nativ64-title-hooktest-{}-{scenario}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    std::fs::create_dir_all(home.join(".local/state/nativ64-launcher")).unwrap();
    let mut command = std::process::Command::new(std::env::current_exe().unwrap());
    command.args([test, "--exact", "--nocapture", "--test-threads=1"]);
    for (name, _) in std::env::vars_os() {
        let n = name.to_string_lossy();
        if n.starts_with("NATIV64_") || n.starts_with("LARP_") || n == "RUST_LOG" {
            command.env_remove(&name);
        }
    }
    command.env(CHILD, scenario).env("HOME", &home).env_remove("XDG_STATE_HOME");
    for (name, value) in env {
        command.env(name, value);
    }
    let out = command.output().unwrap();
    let _ = std::fs::remove_dir_all(&home);
    out
}

/// A set's line of the provider: its name and, when placed, (detours, replaced, patches).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SetLine {
    pub name: String,
    pub placed: Option<[usize; 3]>,
    pub line: String,
}

/// The provider's lines of the sets, in order (`hooks::install`'s `done` and `skipped`).
pub fn set_lines(stderr: &str) -> Vec<SetLine> {
    let mut lines = Vec::new();
    for line in stderr.lines() {
        let Some(rest) = line.strip_prefix("nativ64-title: hook set ") else { continue };
        // not `... is needed: the load ends`, which follows a fatal set's line
        let Some((name, what)) = rest.split_once(": ").filter(|(name, _)| !name.contains(' ')) else { continue };
        let placed = what.strip_prefix("placed (").map(|counts| {
            let counts = &counts[..counts.find(')').unwrap()];
            let n: Vec<usize> = counts.split(", ").map(|c| c.split(' ').next().unwrap().parse().unwrap()).collect();
            [n[0], n[1], n[2]]
        });
        lines.push(SetLine { name: name.to_owned(), placed, line: line.to_owned() });
    }
    lines
}

/// Each set's (detours, replaced, patches) as its sites say, in the order of `sites`.
pub fn tallies(sites: &[Site]) -> Vec<(&'static str, [usize; 3])> {
    let mut t: Vec<(&'static str, [usize; 3])> = Vec::new();
    for s in sites {
        if t.last().is_none_or(|(set, _)| *set != s.set) {
            t.push((s.set, [0; 3]));
        }
        t.last_mut().unwrap().1[s.kind.column()] += 1;
    }
    t
}

pub const MENU_ENTRIES: &[(u32, usize)] = &[
    (0x01290700, 8),
    (0x022bf310, 7),
    (0x0583f9b0, 8),
    (0x0583f320, 5),
    (0x022bd7d0, 5),
    (0x022beda0, 7),
    (0x022bc100, 9),
];
pub const MAP_ENTRIES: &[(u32, usize)] = &[
    (0x02322ea0, 8),
    (0x02323df0, 7),
    (0x02322a20, 5),
    (0x02322dc0, 6),
    (0x02322ec3, 5),
    (0x02323392, 5),
];
/// Take callable spans directly from the separately supplied reviewed source. Only
/// these sparse bytes exist in the fixture; vtable slots get the fixture's base.
pub fn seed_ui(p: &mut nativ64::image_patch::Patcher, source: &[u8], damage: &str) {
    let pe = nativ64_loader::Pe::parse(source).unwrap();
    let extra = &[
        (0x0583fe17, 11), // entry-relative fallback arguments
        (0x0583fe37, 5),  // caller returning to +0x0583fe3c
        (0x02322a25, 5),
        (0x02324020, 6),
        (0x02a7d664, 8),
        (0x022daac0, 5),
        (0x022daf20, 12),
        (0x022da8c0, 8),
        (0x022da980, 8),
        (0x022c9be0, 8),
        (0x023246d0, 8),
        (0x02324060, 8),
        (0x023240c0, 8),
        (0x02324120, 8),
        (0x022ddfc0, 8),
        (0x0108abf0, 8),
        (0x00c80b90, 8),
        (0x02a294d0, 8),
        (0x0232e720, 8),
        (0x00591360, 8),
        (0x008e84e0, 8),
        (0x02a2bc50, 8),
        (0x0232e580, 8),
        (0x0232f300, 8),
        (0x02a28670, 8),
        (0x02a28820, 8),
        (0x01601b90, 9),
        (0x01a3f1e0, 11),
        (0x01a3f180, 9),
        (0x02a27e70, 9),
    ];
    let mut patches = Vec::new();
    for &(r, n) in MENU_ENTRIES.iter().chain(MAP_ENTRIES).chain(extra) {
        let sec = pe
            .sections
            .iter()
            .find(|s| r >= s.virtual_address && r + n as u32 <= s.virtual_address + s.raw_size)
            .unwrap();
        let at = (sec.raw_offset + r - sec.virtual_address) as usize;
        let mut b = source[at..at + n].to_vec();
        if matches!(
            (damage, r),
            ("retail stale menu entry", 0x022bc100)
                | ("retail stale menu owner", 0x0583fe17)
                | ("retail stale menu caller", 0x0583fe37)
                | ("retail stale map helper", 0x022ddfc0)
        ) {
            b[n - 1] ^= 1;
        }
        if damage == "retail stale map call" && r == 0x02323392 {
            b[1] ^= 1;
        } // still E8, wrong destination
        patches.push(Patch::new("UI fixture", r, &vec![0; n], &b));
    }
    for (r, t) in [
        (0x0619e180, 0x022bd6c0),
        (0x061b9f10, 0x0232f510),
        (0x06314eb0, 0x02a26fd0),
        (0x061bae50, 0x02322dc0),
    ] {
        patches.push(Patch::new(
            "relocated vtable",
            r,
            &[0; 8],
            &(p.base() + t).to_le_bytes(),
        ));
    }
    p.apply(&PatchSet {
        name: "UI fixture".into(),
        patches,
    })
    .unwrap();
}
