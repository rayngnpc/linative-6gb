//! The image patch hook (`nativ64_loader::patch`) on a tiny PE32+ built in memory: a code
//! section (read, execute) and a data section (read, write).

use nativ64_loader::patch::{Hold, Patch, PatchSet, Patcher, Provider, Refused, Room};
use nativ64_loader::{Image, LoadOptions};
use std::sync::{Arc, Mutex};

const IMAGE_BASE: u64 = 0x1_4200_0000;
const TEXT_RVA: u32 = 0x1000;
const DATA_RVA: u32 = 0x2000;
const RELOC_AT: usize = 0x7f0; // in .text
const HELD: u32 = DATA_RVA + 0x40;

fn put16(b: &mut [u8], o: usize, v: u16) {
    b[o..o + 2].copy_from_slice(&v.to_le_bytes());
}
fn put32(b: &mut [u8], o: usize, v: u32) {
    b[o..o + 4].copy_from_slice(&v.to_le_bytes());
}
fn put64(b: &mut [u8], o: usize, v: u64) {
    b[o..o + 8].copy_from_slice(&v.to_le_bytes());
}

/// `code` at the entry (.text+0); .data holds `0x11 0x22 ...` from its start.
fn build(code: &[u8]) -> Vec<u8> {
    let (text_raw, data_raw) = (0x400usize, 0xc00usize);
    let mut f = vec![0u8; data_raw + 0x200];
    f[..2].copy_from_slice(b"MZ");
    put32(&mut f, 0x3c, 0x80);
    let nt = 0x80;
    f[nt..nt + 4].copy_from_slice(b"PE\0\0");
    let fh = nt + 4;
    put16(&mut f, fh, 0x8664);
    put16(&mut f, fh + 2, 2);
    put16(&mut f, fh + 16, 240);
    put16(&mut f, fh + 18, 0x22);
    let opt = fh + 20;
    put16(&mut f, opt, 0x20b);
    put32(&mut f, opt + 16, TEXT_RVA);
    put64(&mut f, opt + 24, IMAGE_BASE);
    put32(&mut f, opt + 32, 0x1000);
    put32(&mut f, opt + 36, 0x200);
    put32(&mut f, opt + 56, 0x3000);
    put32(&mut f, opt + 60, 0x400);
    put32(&mut f, opt + 108, 16);
    // an empty relocation block, in case the preferred base is taken
    put32(&mut f, opt + 112 + 5 * 8, TEXT_RVA + RELOC_AT as u32);
    put32(&mut f, opt + 112 + 5 * 8 + 4, 8);
    let sh = opt + 240;
    f[sh..sh + 5].copy_from_slice(b".text");
    put32(&mut f, sh + 8, 0x1000);
    put32(&mut f, sh + 12, TEXT_RVA);
    put32(&mut f, sh + 16, 0x800);
    put32(&mut f, sh + 20, text_raw as u32);
    put32(&mut f, sh + 36, 0x6000_0020); // code, read, execute
    let sh = sh + 40;
    f[sh..sh + 5].copy_from_slice(b".data");
    put32(&mut f, sh + 8, 0x1000);
    put32(&mut f, sh + 12, DATA_RVA);
    put32(&mut f, sh + 16, 0x200);
    put32(&mut f, sh + 20, data_raw as u32);
    put32(&mut f, sh + 36, 0xC000_0040); // initialised data, read, write
    f[text_raw..text_raw + code.len()].copy_from_slice(code);
    // padding the patches below may use as their own
    for b in &mut f[text_raw + 0x100..text_raw + 0x140] {
        *b = 0xcc;
    }
    put32(&mut f, text_raw + RELOC_AT, TEXT_RVA);
    put32(&mut f, text_raw + RELOC_AT + 4, 8);
    for (k, b) in f[data_raw..data_raw + 0x40].iter_mut().enumerate() {
        *b = 0x11u8.wrapping_mul(k as u8 + 1);
    }
    f
}

const ENTRY: [u8; 6] = [0xB8, 42, 0, 0, 0, 0xC3]; // mov eax, 42 ; ret

fn load(f: &[u8], provider: Option<Provider>) -> Image {
    Image::load(
        f,
        &LoadOptions {
            patches: provider,
            ..LoadOptions::default()
        },
    )
    .unwrap()
}

fn whole(img: &Image) -> Vec<u8> {
    img.bytes_at(0, img.size()).unwrap().to_vec()
}

/// The permissions (`r-xp`...) of the mapping holding `addr`, from `/proc/self/maps`.
fn perms(addr: u64) -> String {
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
    for line in maps.lines() {
        let mut it = line.split_whitespace();
        let (range, perms) = (it.next().unwrap(), it.next().unwrap());
        let (a, b) = range.split_once('-').unwrap();
        let (a, b) = (u64::from_str_radix(a, 16).unwrap(), u64::from_str_radix(b, 16).unwrap());
        if (a..b).contains(&addr) {
            return perms.to_string();
        }
    }
    panic!("{addr:#x} is not mapped");
}

/// A provider that runs `f` and keeps what it returned.
fn provider<T: Send + 'static>(
    f: impl Fn(&mut Patcher) -> T + Send + Sync + 'static,
) -> (Provider, Arc<Mutex<Vec<T>>>) {
    let got = Arc::new(Mutex::new(Vec::new()));
    let keep = got.clone();
    (
        Provider::new(move |p| {
            let r = f(p);
            keep.lock().unwrap().push(r);
        }),
        got,
    )
}

#[test]
fn without_a_provider_or_with_one_that_asks_nothing_no_byte_changes() {
    let f = build(&ENTRY);
    let plain = load(&f, None);
    let (asked_nothing, calls) = provider(|p| p.size());
    let quiet = load(&f, Some(asked_nothing));
    assert_eq!(calls.lock().unwrap().as_slice(), &[0x3000]);
    assert_eq!(whole(&plain), whole(&quiet));
    // and the image is what the file says
    assert_eq!(quiet.bytes_at(TEXT_RVA, 6).unwrap(), &ENTRY);
    assert_eq!(perms(quiet.base() + u64::from(TEXT_RVA)), "r-xp");
    assert_eq!(perms(quiet.base() + u64::from(DATA_RVA)), "rw-p");
}

#[test]
fn a_set_is_applied_and_the_protection_comes_back() {
    let f = build(&ENTRY);
    let (p, got) = provider(|p| {
        let set = PatchSet {
            name: "test".into(),
            patches: vec![
                // mov eax, 42 -> mov eax, 7 (the check covers the ret after it)
                Patch {
                    name: "constant".into(),
                    rva: TEXT_RVA,
                    expect: ENTRY.to_vec(),
                    offset: 1,
                    write: vec![7],
                },
                Patch::new("data", DATA_RVA, &[0x11, 0x22], &[0xaa, 0xbb]),
            ],
        };
        (p.apply(&set), p.applied().to_vec())
    });
    let img = load(&f, Some(p));
    let (r, applied) = got.lock().unwrap().pop().unwrap();
    assert_eq!(r, Ok(()));
    assert_eq!(applied, ["constant", "data"]);
    assert_eq!(img.bytes_at(TEXT_RVA, 6).unwrap(), &[0xB8, 7, 0, 0, 0, 0xC3]);
    assert_eq!(img.bytes_at(DATA_RVA, 3).unwrap(), &[0xaa, 0xbb, 0x33]);
    assert_eq!(perms(img.base() + u64::from(TEXT_RVA)), "r-xp");
    assert_eq!(perms(img.base() + u64::from(DATA_RVA)), "rw-p");
    assert_eq!(perms(img.base()), "r--p");
    // the code runs as patched
    let entry: extern "win64" fn() -> u32 = unsafe { std::mem::transmute(img.entry_point() as usize) };
    assert_eq!(entry(), 7);
}

#[test]
fn a_set_with_one_patch_that_differs_writes_nothing() {
    let f = build(&ENTRY);
    let plain = whole(&load(&f, None));
    let (p, got) = provider(|p| {
        let good = Patch::new("good", TEXT_RVA, &ENTRY[..2], &[0xB8, 9]);
        let bad = Patch::new("bad", DATA_RVA, &[0x11, 0x23], &[0, 0]);
        let outside = Patch::new("outside", 0x2ffe, &[0, 0, 0, 0], &[1, 1, 1, 1]);
        let too_long = Patch {
            name: "write longer than its check".into(),
            rva: DATA_RVA,
            expect: vec![0x11],
            offset: 0,
            write: vec![1, 2],
        };
        let sets = [
            PatchSet { name: "a".into(), patches: vec![good.clone(), bad] },
            PatchSet { name: "b".into(), patches: vec![good.clone(), outside] },
            PatchSet { name: "c".into(), patches: vec![too_long, good] },
        ];
        (sets.iter().map(|s| p.apply(s)).collect::<Vec<_>>(), p.applied().len())
    });
    let img = load(&f, Some(p));
    let (results, applied) = got.lock().unwrap().pop().unwrap();
    assert_eq!(results, [Err(Refused::Differs), Err(Refused::Outside), Err(Refused::Outside)]);
    assert_eq!(applied, 0);
    assert_eq!(whole(&img), plain);
}

#[test]
fn a_patch_jumps_to_code_in_a_room_near_the_image() {
    let f = build(&ENTRY);
    let (p, got) = provider(|p| {
        let room = p.room("test", 64, Room::Code).unwrap();
        let data = p.room("test data", 8, Room::Data).unwrap();
        // mov eax, [rip+data] ; ret   in the code room; the data room holds 1234
        let disp = (data as i64 - (room as i64 + 6)) as i32;
        let mut stub = vec![0x8B, 0x05];
        stub.extend(disp.to_le_bytes());
        stub.push(0xC3);
        assert!(p.fill(room, &stub));
        assert!(p.fill(data, &1234u32.to_le_bytes()));
        assert!(!p.fill(p.base(), &[0]), "the image itself is no room");
        // the entry becomes jmp room
        let at = p.base() + u64::from(TEXT_RVA);
        let rel = (room as i64 - (at as i64 + 5)) as i32;
        let mut jmp = vec![0xE9];
        jmp.extend(rel.to_le_bytes());
        let set = PatchSet {
            name: "room".into(),
            patches: vec![Patch::new("jump", TEXT_RVA, &ENTRY[..5], &jmp)],
        };
        (p.apply(&set), room, data)
    });
    let img = load(&f, Some(p));
    let (r, room, data) = got.lock().unwrap().pop().unwrap();
    assert_eq!(r, Ok(()));
    assert!(room > img.base() && room - img.base() < 1 << 31);
    assert_eq!(perms(room), "r-xp", "code rooms are not writable once patching is done");
    assert_eq!(perms(data), "rw-p");
    let entry: extern "win64" fn() -> u32 = unsafe { std::mem::transmute(img.entry_point() as usize) };
    assert_eq!(entry(), 1234);
}

#[test]
fn a_hold_writes_the_data_while_the_title_runs() {
    // spin: mov eax, [rip+HELD] ; cmp eax, 0x5eed ; jne spin ; ret
    let disp = (HELD as i64 - (TEXT_RVA as i64 + 6)) as i32;
    let mut code = vec![0x8B, 0x05];
    code.extend(disp.to_le_bytes());
    code.extend([0x3D, 0xed, 0x5e, 0, 0, 0x75, 0xF3, 0xC3]);
    let f = build(&code);
    let (p, got) = provider(|p| {
        p.hold_every(std::time::Duration::from_millis(1));
        let taken = p.hold(Hold { name: "clock".into(), rva: HELD, value: 0x5eedu32.to_le_bytes().to_vec() });
        let in_code = p.hold(Hold { name: "code".into(), rva: TEXT_RVA, value: vec![0x90] });
        let past = p.hold(Hold { name: "past".into(), rva: 0x2ffe, value: vec![0; 4] });
        (taken, in_code, past)
    });
    let img = load(&f, Some(p));
    assert_eq!(got.lock().unwrap().pop().unwrap(), (true, false, false));
    // nothing is held before the title runs
    assert_eq!(img.bytes_at(HELD, 4).unwrap(), &[0, 0, 0, 0]);
    assert_eq!(img.run_main().unwrap(), 0x5eed);
}
