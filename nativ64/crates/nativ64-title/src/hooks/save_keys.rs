//! The save cipher's key objects, captured once for the launcher's save tools.
//!
//! A gameplay slot's `Save Game Data` is a plaintext 368-byte header, the serialized game state
//! encrypted with a fixed IV, and a 32-byte keyed tag. The cipher (algorithm 0x14) is a white-box
//! AES in counter mode: there is no plain key anywhere. What the title's runtime key map
//! (0xaad3d68) holds for it is a 4340-byte key object (a magic, 60 round words, 16 output
//! tables) that the block function combines with static tables in the executable. The save
//! codec's two cipher wrappers (load 0x28d42f0, save 0x28d4390) both pass algorithm 0x14 and key
//! id 0xc3 to the cipher setup (0x613880), which asks the key map for the entry through 0x193f90.
//! The call at 0x6138de is redirected here: the lookup runs as it was, and when the ids are the
//! save codec's the entry's key object (pointer at +0, length at +8) is written to the file the
//! launcher named. Save (direction 0) and load (direction 1) look up separate objects; each is
//! kept. The launcher's `save_crypto.py` runs the block function from them.
//!
//! The tag is HMAC-SHA256 over the header and the ciphertext. Its provider (vtable 0x66fdcb0,
//! key objects with magic 0x65f27725: the signer's at .rdata 0x66fd190, the verifier's at
//! 0x66fd310) keeps the inner hash state white-box encoded, but its update decodes that state
//! into eight plain words (context +0x1f8) and runs the message blocks through a plain SHA-256
//! compression (0x5600780, standard K table at 0x5f458b0). Only two calls reach it: the signer's
//! update (0x5612cf9) and the verifier's (0x560ab79). Both are redirected here; on the first
//! block of a pass (the context's byte count, +0, is still 64: key xor ipad absorbed) the
//! chaining value is the HMAC inner midstate, recorded as entry direction 2. The signer's and the
//! verifier's must agree (they are decoded from two different encodings). The outer midstate is
//! not captured: the finish (0x5613400 / 0x56039c0) runs the outer pass entirely in the
//! white-box (0x560f320), so it never exists in plain form. The runner makes whole tags with the
//! title's own signer instead (`nativ64-run --check --save-tag`, nativ64_loader::save_tag).
//!
//! Only when the launcher sets `NATIV64_SAVE_KEY_CAPTURE` to an absolute path, for one run.
//! The file is mode 600 and replaced atomically. Key bytes never reach a log line.

use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

/// `call 0x193f90` (the key map lookup) in the cipher setup 0x613880.
const LOOKUP_CALL: u32 = 0x61_38de;
const LOOKUP_CALL_BYTES: [u8; 5] = [0xe8, 0xad, 0x06, 0xb8, 0xff];
const LOOKUP: u32 = 0x19_3f90;
/// The save codec's cipher: algorithm and key id, as its wrappers pass them.
const ALGORITHM: u32 = 0x14;
const KEY_ID: u32 = 0xc3;
/// A key longer than this is not a block cipher key (or schedule); it is not written.
const KEY_MAX: u64 = 64 * 1024;
/// The plain SHA-256 compression (state: 8 u32 words, native order; block: 64 bytes) and the
/// tag provider's two calls to it: the signer's update and the verifier's.
const COMPRESS: u32 = 0x560_0780;
const SIGNER_COMPRESS_CALL: u32 = 0x561_2cf9;
const SIGNER_COMPRESS_CALL_BYTES: [u8; 5] = [0xe8, 0x82, 0xda, 0xfe, 0xff];
const VERIFIER_COMPRESS_CALL: u32 = 0x560_ab79;
const VERIFIER_COMPRESS_CALL_BYTES: [u8; 5] = [0xe8, 0x02, 0x5c, 0xff, 0xff];
/// The hash context around the state the calls pass: state at +0x1f8, byte count (u64) at +0,
/// "state decoded" flag at +0x1a8.
const CTX_STATE: usize = 0x1f8;
const CTX_DECODED: usize = 0x1a8;
/// The key file's tag entries: HMAC midstates, 8 SHA-256 words, each big-endian.
pub(crate) const TAG_ALGORITHM: u8 = 0x80;
pub(crate) const TAG_INNER: u8 = 2;
#[allow(dead_code)] // the contract's outer slot; never written (see the module comment)
pub(crate) const TAG_OUTER: u8 = 3;

pub(super) const ENV: &str = "NATIV64_SAVE_KEY_CAPTURE";
/// The key file: magic, the image's PE TimeDateStamp and SizeOfImage, the entry count, then
/// per entry: direction (u8: 0 save, 1 load), algorithm (u8), key id (u16), length (u32), key.
/// Integers little-endian. The launcher's `save_keys.py` reads the same layout.
pub(crate) const MAGIC: &[u8; 8] = b"N64SKEY1";

static BASE: AtomicUsize = AtomicUsize::new(0);
static DONE: AtomicBool = AtomicBool::new(false);
static TARGET: Mutex<Option<PathBuf>> = Mutex::new(None);
/// The two directions' keys, as first seen.
static KEYS: Mutex<[Option<Vec<u8>>; 2]> = Mutex::new([None, None]);
/// The tag's inner midstate as the signer (0) and the verifier (1) first passed it.
static TAG: Mutex<[Option<[u8; 32]>; 2]> = Mutex::new([None, None]);
/// Both sources seen, or they disagreed: the compression calls stop looking.
static TAG_DONE: AtomicBool = AtomicBool::new(false);

pub(super) fn requested() -> bool {
    target(std::env::var_os(ENV).as_deref().map(Path::new)).is_some()
}

/// An absolute path that names a file (not a folder).
fn target(value: Option<&Path>) -> Option<PathBuf> {
    let p = value?;
    (p.is_absolute() && p.file_name().is_some()).then(|| p.to_path_buf())
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Entry {
    pub direction: u8,
    pub algorithm: u8,
    pub key_id: u16,
    pub key: Vec<u8>,
}

impl Entry {
    fn aes(direction: u8, key: Vec<u8>) -> Self {
        Entry { direction, algorithm: ALGORITHM as u8, key_id: KEY_ID as u16, key }
    }
    fn tag_inner(state: [u8; 32]) -> Self {
        Entry { direction: TAG_INNER, algorithm: TAG_ALGORITHM, key_id: 0, key: state.to_vec() }
    }
}

/// SHA-256 state words (H0..H7, native integers) as the key file stores them: each big-endian,
/// the standard digest byte order.
pub(crate) fn state_bytes(words: &[u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, w) in words.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
    }
    out
}

/// The tag's inner midstate as far as the sources agree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum TagState {
    /// Neither source has run.
    Unseen,
    /// The first value seen; `both`: the other source gave the same.
    Seen { value: [u8; 32], both: bool },
    /// The signer and the verifier gave different values: none is kept.
    Disagree,
}

/// Records `value` from `source` (0 signer, 1 verifier) into `slots` (first seen kept) and says
/// where the pair stands. Returns whether this call changed anything.
pub(crate) fn note_tag(slots: &mut [Option<[u8; 32]>; 2], source: usize, value: [u8; 32]) -> bool {
    if slots[source].is_some() {
        return false;
    }
    slots[source] = Some(value);
    true
}

pub(crate) fn tag_state(slots: &[Option<[u8; 32]>; 2]) -> TagState {
    match (slots[0], slots[1]) {
        (None, None) => TagState::Unseen,
        (Some(a), Some(b)) if a != b => TagState::Disagree,
        (Some(a), Some(_)) => TagState::Seen { value: a, both: true },
        (Some(v), None) | (None, Some(v)) => TagState::Seen { value: v, both: false },
    }
}

/// The capture line after the sizes: what the tag gave.
pub(crate) fn tag_summary(state: TagState) -> &'static str {
    match state {
        TagState::Unseen => "tag key not capturable",
        TagState::Seen { both: true, .. } => "tag states 1 (inner, signer and verifier agree; the outer stays white-box)",
        TagState::Seen { both: false, .. } => "tag states 1 (inner; the outer stays white-box)",
        TagState::Disagree => "tag states not kept: the signer's and the verifier's inner states differ",
    }
}

/// The file's bytes. `stamp` is (TimeDateStamp, SizeOfImage) of the image the keys came from.
pub(crate) fn encode(stamp: (u32, u32), entries: &[Entry]) -> Vec<u8> {
    let mut out = Vec::with_capacity(32 + entries.iter().map(|e| e.key.len() + 8).sum::<usize>());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&stamp.0.to_le_bytes());
    out.extend_from_slice(&stamp.1.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for e in entries {
        out.push(e.direction);
        out.push(e.algorithm);
        out.extend_from_slice(&e.key_id.to_le_bytes());
        out.extend_from_slice(&(e.key.len() as u32).to_le_bytes());
        out.extend_from_slice(&e.key);
    }
    out
}

/// Writes `bytes` to `path` as a new mode-600 file: a private temporary file beside it
/// (created exclusively, synced), renamed over `path`, then the folder synced. The folder is
/// made (mode 700) when missing.
pub(crate) fn write_private(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let dir = path.parent().filter(|d| !d.as_os_str().is_empty()).ok_or(std::io::ErrorKind::InvalidInput)?;
    std::fs::DirBuilder::new().recursive(true).mode(0o700).create(dir)?;
    let name = path.file_name().ok_or(std::io::ErrorKind::InvalidInput)?;
    let mut tmp_name = std::ffi::OsString::from(".");
    tmp_name.push(name);
    tmp_name.push(format!(".{}.tmp", std::process::id()));
    let tmp = dir.join(tmp_name);
    let result = (|| {
        let mut f = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        std::fs::rename(&tmp, path)?;
        std::fs::File::open(dir)?.sync_all()
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

/// The image's PE TimeDateStamp and SizeOfImage, read from its mapped headers.
fn stamp(base: usize) -> (u32, u32) {
    // SAFETY: `base` is the mapped image; its DOS and PE headers are readable.
    unsafe {
        let pe = base + ((base + 0x3c) as *const u32).read_unaligned() as usize;
        (((pe + 8) as *const u32).read_unaligned(), ((pe + 0x18 + 0x38) as *const u32).read_unaligned())
    }
}

/// What to do with a lookup's entry: the key's slot, or nothing.
fn wanted(key_id: u32, algorithm: u32, direction: u32, entry: usize) -> Option<usize> {
    (key_id == KEY_ID && algorithm == ALGORITHM && direction <= 1 && entry > 0x10000).then_some(direction as usize)
}

fn record(direction: usize, entry: usize) {
    // SAFETY: a non-null entry of the title's key map: a key pointer, then its 64-bit length.
    let (ptr, len) = unsafe { ((entry as *const usize).read_unaligned(), ((entry + 8) as *const u64).read_unaligned()) };
    if ptr < 0x10000 || len == 0 || len > KEY_MAX {
        if !DONE.swap(true, Ordering::AcqRel) {
            eprintln!("nativ64-title: save keys: not captured: the key entry is not a key ({len} bytes)");
        }
        return;
    }
    // SAFETY: the entry's key, `len` bytes the cipher setup reads next.
    let key = unsafe { std::slice::from_raw_parts(ptr as *const u8, len as usize) }.to_vec();
    let mut keys = KEYS.lock().unwrap_or_else(|e| e.into_inner());
    match &keys[direction] {
        Some(old) if *old == key => return,
        Some(_) => {
            eprintln!("nativ64-title: save keys: the {} key changed during the run; the first is kept", name(direction));
            return;
        }
        None => keys[direction] = Some(key),
    }
    drop(keys);
    flush();
}

/// Writes every key and tag state seen so far to the launcher's file, and says so.
fn flush() {
    let aes: Vec<Entry> = {
        let keys = KEYS.lock().unwrap_or_else(|e| e.into_inner());
        keys.iter().enumerate().filter_map(|(d, k)| k.as_ref().map(|k| Entry::aes(d as u8, k.clone()))).collect()
    };
    if aes.is_empty() {
        return; // the tag states alone open nothing; they are written with the first key
    }
    let tag = tag_state(&TAG.lock().unwrap_or_else(|e| e.into_inner()));
    let both = aes.len() == 2;
    let sizes: Vec<String> = aes.iter().map(|e| format!("{} {} bytes", name(e.direction as usize), e.key.len())).collect();
    let mut entries = aes;
    if let TagState::Seen { value, .. } = tag {
        entries.push(Entry::tag_inner(value));
    }
    let Some(path) = TARGET.lock().unwrap_or_else(|e| e.into_inner()).clone() else { return };
    match write_private(&path, &encode(stamp(BASE.load(Ordering::Acquire)), &entries)) {
        Ok(()) => {
            eprintln!(
                "nativ64-title: save keys: captured (aes {}; {}){}",
                sizes.join(", "),
                tag_summary(tag),
                if both { "" } else { "; make a save in game for the other direction" }
            );
            if both {
                DONE.store(true, Ordering::Release);
            }
        }
        Err(e) => {
            DONE.store(true, Ordering::Release);
            TAG_DONE.store(true, Ordering::Release);
            eprintln!("nativ64-title: save keys: not captured: the key file could not be written ({})", e.kind());
        }
    }
}

/// The tag provider's call to the plain SHA-256 compression, from `source` (0 signer, 1
/// verifier): on a pass's first block the state is the HMAC inner midstate.
fn compress_from(source: usize, state: *mut u32, block: *const u8) {
    if !TAG_DONE.load(Ordering::Acquire) && !state.is_null() {
        let ctx = state as usize - CTX_STATE;
        // SAFETY: `state` is the hash context's +0x1f8 (both calls pass `lea rcx,[rsi+0x1f8]`);
        // its byte count at +0 and decoded flag at +0x1a8 are in the same live context.
        let (count, decoded) = unsafe { ((ctx as *const u64).read_unaligned(), ((ctx + CTX_DECODED) as *const u8).read()) };
        if count == 64 && decoded == 1 {
            // SAFETY: eight state words the compression is about to read.
            let words: [u32; 8] = unsafe { (state as *const [u32; 8]).read_unaligned() };
            let changed = {
                let mut slots = TAG.lock().unwrap_or_else(|e| e.into_inner());
                let changed = note_tag(&mut slots, source, state_bytes(&words));
                match tag_state(&slots) {
                    TagState::Disagree | TagState::Seen { both: true, .. } => TAG_DONE.store(true, Ordering::Release),
                    _ => {}
                }
                changed
            };
            if changed {
                flush();
            }
        }
    }
    // SAFETY: the compression's address in the mapped image, with the call's own arguments.
    let orig: extern "win64" fn(*mut u32, *const u8) =
        unsafe { std::mem::transmute(BASE.load(Ordering::Acquire) + COMPRESS as usize) };
    orig(state, block)
}

unsafe extern "win64" fn compress_signer(state: *mut u32, block: *const u8) {
    compress_from(0, state, block)
}

unsafe extern "win64" fn compress_verifier(state: *mut u32, block: *const u8) {
    compress_from(1, state, block)
}

fn name(direction: usize) -> &'static str {
    if direction == 0 { "save" } else { "load" }
}

/// The key map lookup, as the cipher setup calls it: (key id, algorithm, direction) → entry.
unsafe extern "win64" fn lookup(key_id: u32, algorithm: u32, direction: u32) -> usize {
    // SAFETY: the lookup's address in the mapped image, with its own arguments.
    let orig: extern "win64" fn(u32, u32, u32) -> usize =
        unsafe { std::mem::transmute(BASE.load(Ordering::Acquire) + LOOKUP as usize) };
    let entry = orig(key_id, algorithm, direction);
    if !DONE.load(Ordering::Acquire) {
        if let Some(slot) = wanted(key_id, algorithm, direction, entry) {
            record(slot, entry);
        }
    }
    entry
}

/// Redirects the cipher setup's key lookup. Must run inside `loader::with_patcher`.
pub(super) fn install(base: usize) -> Result<&'static str, String> {
    let path = target(std::env::var_os(ENV).as_deref().map(Path::new)).ok_or_else(|| format!("{ENV} is not an absolute file path"))?;
    *TARGET.lock().unwrap_or_else(|e| e.into_inner()) = Some(path);
    BASE.store(base, Ordering::Release);
    // SAFETY: the call at LOOKUP_CALL is checked against its bytes; `lookup` has the callee's
    // signature and lives as long as the process.
    unsafe { crate::loader::call_site(base + LOOKUP_CALL as usize, &LOOKUP_CALL_BYTES, lookup as *const () as usize) }
        .map_err(|e| format!("the cipher setup's key lookup was not redirected ({e})"))?;
    // The tag's inner state: optional, the AES keys are captured without it.
    for (site, bytes, hook, who) in [
        (SIGNER_COMPRESS_CALL, &SIGNER_COMPRESS_CALL_BYTES, compress_signer as *const () as usize, "signer"),
        (VERIFIER_COMPRESS_CALL, &VERIFIER_COMPRESS_CALL_BYTES, compress_verifier as *const () as usize, "verifier"),
    ] {
        // SAFETY: the call is checked against its bytes; the hook has the callee's signature and
        // lives as long as the process.
        if let Err(e) = unsafe { crate::loader::call_site(base + site as usize, bytes, hook) } {
            eprintln!("nativ64-title: save keys: the tag {who}'s state is not captured ({e})");
        }
    }
    Ok("the save cipher's key and the tag's inner state are written to the launcher's key file when the game loads or saves")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_save_codec_key_is_taken() {
        assert_eq!(wanted(0xc3, 0x14, 0, 0x7fff_0000), Some(0));
        assert_eq!(wanted(0xc3, 0x14, 1, 0x7fff_0000), Some(1));
        assert_eq!(wanted(0xc3, 0x14, 2, 0x7fff_0000), None);
        assert_eq!(wanted(0xc4, 0x14, 0, 0x7fff_0000), None);
        assert_eq!(wanted(0xc3, 0x15, 0, 0x7fff_0000), None);
        assert_eq!(wanted(0xc3, 0x14, 0, 0), None);
    }

    #[test]
    fn the_call_names_the_lookup() {
        let rel = i32::from_le_bytes(LOOKUP_CALL_BYTES[1..5].try_into().unwrap());
        assert_eq!((LOOKUP_CALL as i64 + 5 + rel as i64) as u32, LOOKUP);
    }

    #[test]
    fn only_an_absolute_file_path_asks() {
        assert!(target(Some(Path::new("/x/keys"))).is_some());
        assert!(target(Some(Path::new("keys"))).is_none());
        assert!(target(Some(Path::new("/"))).is_none());
        assert!(target(None).is_none());
    }

    #[test]
    fn encoding_is_the_documented_layout() {
        let b = encode((0x1122_3344, 0x55), &[Entry::aes(1, vec![7; 16]), Entry::aes(0, vec![9; 32])]);
        assert_eq!(&b[..8], MAGIC);
        assert_eq!(u32::from_le_bytes(b[8..12].try_into().unwrap()), 0x1122_3344);
        assert_eq!(u32::from_le_bytes(b[12..16].try_into().unwrap()), 0x55);
        assert_eq!(u32::from_le_bytes(b[16..20].try_into().unwrap()), 2);
        assert_eq!(&b[20..24], &[1, 0x14, 0xc3, 0]);
        assert_eq!(u32::from_le_bytes(b[24..28].try_into().unwrap()), 16);
        assert_eq!(&b[28..44], &[7; 16]);
        assert_eq!(&b[44..48], &[0, 0x14, 0xc3, 0]);
        assert_eq!(b.len(), 44 + 8 + 32);
    }

    #[test]
    fn a_tag_entry_is_the_contracts_layout() {
        let mut words = [0u32; 8];
        for (i, w) in words.iter_mut().enumerate() {
            *w = 0x0102_0304u32.wrapping_mul(i as u32 + 1);
        }
        let state = state_bytes(&words);
        let b = encode((1, 2), &[Entry::aes(0, vec![5; 4]), Entry::tag_inner(state)]);
        let at = 20 + 8 + 4;
        assert_eq!(&b[at..at + 4], &[TAG_INNER, TAG_ALGORITHM, 0, 0]);
        assert_eq!(u32::from_le_bytes(b[at + 4..at + 8].try_into().unwrap()), 32);
        assert_eq!(&b[at + 8..at + 40], &state);
        assert_eq!(b.len(), at + 40);
    }

    #[test]
    fn state_words_are_stored_big_endian_in_order() {
        let words = [0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a, 0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19];
        let b = state_bytes(&words);
        assert_eq!(&b[..4], &[0x6a, 0x09, 0xe6, 0x67]);
        assert_eq!(&b[28..], &[0x5b, 0xe0, 0xcd, 0x19]);
        for (i, w) in words.iter().enumerate() {
            assert_eq!(u32::from_be_bytes(b[i * 4..i * 4 + 4].try_into().unwrap()), *w);
        }
    }

    #[test]
    fn the_first_tag_state_is_kept_and_sources_are_compared() {
        let (a, b) = ([1u8; 32], [2u8; 32]);
        let mut slots = [None, None];
        assert_eq!(tag_state(&slots), TagState::Unseen);
        assert!(note_tag(&mut slots, 0, a));
        assert!(!note_tag(&mut slots, 0, b), "the first value of a source stays");
        assert_eq!(tag_state(&slots), TagState::Seen { value: a, both: false });
        assert!(note_tag(&mut slots, 1, a));
        assert_eq!(tag_state(&slots), TagState::Seen { value: a, both: true });
        let mut other = [None, None];
        note_tag(&mut other, 1, a);
        assert_eq!(tag_state(&other), TagState::Seen { value: a, both: false });
        note_tag(&mut other, 0, b);
        assert_eq!(tag_state(&other), TagState::Disagree);
    }

    #[test]
    fn the_log_says_what_the_tag_gave() {
        assert_eq!(tag_summary(TagState::Unseen), "tag key not capturable");
        assert!(tag_summary(TagState::Seen { value: [0; 32], both: true }).starts_with("tag states 1 (inner, signer and verifier agree"));
        assert!(tag_summary(TagState::Seen { value: [0; 32], both: false }).starts_with("tag states 1 (inner;"));
        assert!(tag_summary(TagState::Disagree).starts_with("tag states not kept"));
    }

    #[test]
    fn the_compression_calls_name_the_compression() {
        for (site, bytes) in [(SIGNER_COMPRESS_CALL, SIGNER_COMPRESS_CALL_BYTES), (VERIFIER_COMPRESS_CALL, VERIFIER_COMPRESS_CALL_BYTES)] {
            let rel = i32::from_le_bytes(bytes[1..5].try_into().unwrap());
            assert_eq!(bytes[0], 0xe8);
            assert_eq!((site as i64 + 5 + rel as i64) as u32, COMPRESS);
        }
    }

    #[test]
    fn the_file_is_private_and_replaced_whole() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("n64-skeys-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("sub").join("title.keys");
        write_private(&path, b"one").unwrap();
        write_private(&path, b"two").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"two");
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        assert_eq!(std::fs::metadata(path.parent().unwrap()).unwrap().permissions().mode() & 0o777, 0o700);
        let leftovers: Vec<_> = std::fs::read_dir(path.parent().unwrap()).unwrap().collect();
        assert_eq!(leftovers.len(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    #[ignore = "reads the title's executable: cargo test -- --ignored"]
    fn expected_bytes_are_the_titles() {
        let path = std::env::var_os("NATIV64_TITLE_EXE").filter(|p| !p.is_empty()).unwrap_or_else(|| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../title.exe").into()
        });
        let data = std::fs::read(path).expect("the title's executable");
        let pe = nativ64_loader::Pe::parse(&data).unwrap();
        let at = |rva: u32, len: usize| {
            let s = pe.sections.iter().find(|s| rva >= s.virtual_address && rva < s.virtual_address + s.raw_size).unwrap();
            let o = (s.raw_offset + rva - s.virtual_address) as usize;
            data[o..o + len].to_vec()
        };
        assert_eq!(at(LOOKUP_CALL, 5), LOOKUP_CALL_BYTES);
        // add edx,-0x10; cmp edx,5: the lookup takes (key id, algorithm, direction).
        assert_eq!(at(LOOKUP, 6), [0x83, 0xc2, 0xf0, 0x83, 0xfa, 0x05]);
        // Both codec wrappers: mov r8d,0xc3 (key id) and mov edx,0x14 (algorithm).
        for wrapper in [0x28d_42f0u32, 0x28d_4390] {
            assert_eq!(at(wrapper + 0x12, 6), [0x41, 0xb8, 0xc3, 0, 0, 0]);
            assert_eq!(at(wrapper + 0x2e, 5), [0xba, 0x14, 0, 0, 0]);
        }
        // The cipher setup passes (key id = its 4th argument, algorithm = 3rd, direction = 2nd)
        // to the lookup as (ecx, edx, r8d): mov ecx,ebp; mov edx,ebx; mov r8d,esi.
        assert_eq!(at(0x61_38cf, 8), [0x89, 0xe9, 0x89, 0xda, 0x41, 0x89, 0xf0, 0x89]);
        // The tag provider's two calls to the plain compression, each after
        // `lea rdx,[rsi+0x1a9]; lea rcx,[rsi+0x1f8]` (block buffer, state).
        for site in [SIGNER_COMPRESS_CALL, VERIFIER_COMPRESS_CALL] {
            assert_eq!(at(site - 14, 14), [0x48, 0x8d, 0x96, 0xa9, 0x01, 0, 0, 0x48, 0x8d, 0x8e, 0xf8, 0x01, 0, 0]);
        }
        assert_eq!(at(SIGNER_COMPRESS_CALL, 5), SIGNER_COMPRESS_CALL_BYTES);
        assert_eq!(at(VERIFIER_COMPRESS_CALL, 5), VERIFIER_COMPRESS_CALL_BYTES);
        // The compression's K table (0x5f458b0) is SHA-256's.
        assert_eq!(at(0x5f4_58b0, 8), [0x98, 0x2f, 0x8a, 0x42, 0x91, 0x44, 0x37, 0x71]);
    }
}
