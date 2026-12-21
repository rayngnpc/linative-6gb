//! The save file's tag, made by the title's own signer: no title start, no window, no device.
//!
//! A gameplay save ends with a 32-byte HMAC-SHA256 tag whose key the title only holds
//! white-box encoded, so the tag is made by mapping the image and calling the signer the save
//! codec uses (codec vtable 0x62fe5b0, slot +0x38: 0x28d4480):
//!
//! - the key comes from the codec's tag key table (0x66fd160: {id << 32, pointer, length} per
//!   key); the signer asks for id 4, the blob at .rdata 0x66fd190 (0x17a bytes), the verifier
//!   (slot +0x40: 0x28d4530) for id 5, the blob at 0x66fd310;
//! - signer: init 0x5603f60(key, &ctx), update 0x5604100(ctx, bytes, length), final
//!   0x5604180(ctx, out[32]); verifier: init 0x56037a0, update 0x5603940, final
//!   0x56039c0(ctx, tag, &ok byte), which compares and gives no digest. Each returns 0x21a4eec3
//!   on success; the context (0x538 bytes, malloc) is freed by 0x5603790.
//! - The save writer (0x28d2030) signs `file[0 .. size - 32]`, where size is the whole file
//!   (the header's u32 at 0x168 is set to the same value), and the final writes the tag right
//!   after the signed bytes.
//!
//! What the calls need, read from their code: Windows x64 calls (`extern "win64"`: shadow
//! space and alignment are the compiler's); a TEB at gs whose stack limit (+0x10) is right,
//! for `__chkstk` (0x5647140) in the white-box finish; malloc, free, memcpy and memset (bound
//! to nativ64's); and writable .data: the first call of any of them (0x5601240) unpacks the
//! provider's tables into .data once (0x67e2080, and an LZMA stream through a 0x90000-byte
//! malloc) and sets 0x6f11530. The stack cookie (0x67e2038) keeps its file value: the CRT
//! start that would change it never runs, and the checks only compare it with itself.
//! Nothing else of the title runs (no TLS callbacks, no entry point, no patches).
//!
//! The calls run in a forked child with a deadline, so a fault or a hang is a one-line error.
//! Only tags (which the save file carries in the clear) and verdicts leave the child; key
//! blobs, tables and hash states never do.

use crate::{Image, LoadOptions};

/// The build this was read from: PE TimeDateStamp and SizeOfImage.
const STAMP: (u32, u32) = (0x6af7_83d4, 0xb06_d000);

const SIGN_INIT: u32 = 0x560_3f60;
const SIGN_UPDATE: u32 = 0x560_4100;
const SIGN_FINAL: u32 = 0x560_4180;
const VERIFY_INIT: u32 = 0x560_37a0;
const VERIFY_UPDATE: u32 = 0x560_3940;
const VERIFY_FINAL: u32 = 0x560_39c0;
const CTX_FREE: u32 = 0x560_3790;
/// The tag key table: (id << 32, pointer, length) for the signer's key, then the verifier's.
const KEY_TABLE: u32 = 0x66f_d160;
const SIGN_KEY: u32 = 0x66f_d190;
const VERIFY_KEY: u32 = 0x66f_d310;
const KEY_LEN: u64 = 0x17a;
const OK: u32 = 0x21a4_eec3;
pub const TAG_LEN: usize = 32;
/// The hash context: byte count (u64) at +0, "state decoded" flag at +0x1a8, buffered bytes
/// (u64) at +0x1f0, the plain SHA-256 state (8 native u32) at +0x1f8.
const CTX_COUNT: usize = 0;
const CTX_DECODED: usize = 0x1a8;
const CTX_STATE: usize = 0x1f8;

/// Code each call site must hold: (rva, bytes).
const CODE: &[(u32, &[u8])] = &[
    // mov [rsp+0x18],rbx; push rdi; sub rsp,0x20; mov rdi,rdx; mov rbx,rcx
    (SIGN_INIT, &[0x48, 0x89, 0x5c, 0x24, 0x18, 0x57, 0x48, 0x83, 0xec, 0x20, 0x48, 0x8b, 0xfa, 0x48, 0x8b, 0xd9]),
    // init: cmp eax,0x65f27725 (the signer key's magic)
    (SIGN_INIT + 0x5f, &[0x3d, 0x25, 0x77, 0xf2, 0x65]),
    (SIGN_UPDATE, &[0x48, 0x89, 0x5c, 0x24, 0x08, 0x48, 0x89, 0x74, 0x24, 0x10, 0x57, 0x48, 0x83, 0xec, 0x20, 0x49]),
    (SIGN_FINAL, &[0x48, 0x89, 0x5c, 0x24, 0x08, 0x48, 0x89, 0x7c, 0x24, 0x10, 0x55, 0x48, 0x8b, 0xec, 0x48, 0x83]),
    (VERIFY_INIT, &[0x48, 0x89, 0x5c, 0x24, 0x18, 0x57, 0x48, 0x83, 0xec, 0x20, 0x48, 0x8b, 0xfa, 0x48, 0x8b, 0xd9]),
    // init: cmp eax,0x6280d0d3 (the verifier key's magic)
    (VERIFY_INIT + 0x5f, &[0x3d, 0xd3, 0xd0, 0x80, 0x62]),
    (VERIFY_UPDATE, &[0x48, 0x89, 0x5c, 0x24, 0x08, 0x48, 0x89, 0x74, 0x24, 0x10, 0x57, 0x48, 0x83, 0xec, 0x20, 0x49]),
    (VERIFY_FINAL, &[0x48, 0x89, 0x5c, 0x24, 0x10, 0x55, 0x56, 0x57, 0x48, 0x8d, 0xac, 0x24, 0xe0, 0xfb, 0xff, 0xff]),
    // jmp free
    (CTX_FREE, &[0xe9, 0x8b, 0x39, 0x04, 0x00]),
];

/// The longest input taken (a save is a few MiB).
const INPUT_MAX: usize = 256 << 20;
/// How long the child may take, first call's table unpacking included.
const DEADLINE_SECS: u64 = 30;

type Init = unsafe extern "win64" fn(*const u8, *mut *mut u8) -> u32;
type Update = unsafe extern "win64" fn(*mut u8, *const u8, usize) -> u32;
type SignFinal = unsafe extern "win64" fn(*mut u8, *mut u8) -> u32;
type VerifyFinal = unsafe extern "win64" fn(*mut u8, *const u8, *mut u8) -> u32;
type Free = unsafe extern "win64" fn(*mut u8);

/// The mapped title's signer and verifier. Only on a thread with a TEB ([`with_teb`]).
struct Provider {
    base: usize,
}

impl Provider {
    fn at<T>(&self, rva: u32) -> T {
        // SAFETY (callers): `T` is a fn pointer type matching the code at `rva` (checked by
        // `check_image` against CODE).
        unsafe { std::mem::transmute_copy(&(self.base + rva as usize)) }
    }

    /// A new context keyed with the signer's (`verify` false) or the verifier's key.
    fn init(&self, verify: bool) -> Result<Ctx<'_>, String> {
        let (f, key) = if verify { (VERIFY_INIT, VERIFY_KEY) } else { (SIGN_INIT, SIGN_KEY) };
        let init: Init = self.at(f);
        let mut ctx = std::ptr::null_mut();
        // SAFETY: the title's init with its own key blob and an out pointer.
        let r = unsafe { init((self.base + key as usize) as *const u8, &mut ctx) };
        if r != OK || ctx.is_null() {
            return Err(format!("the {} init failed (status {r:#x})", who(verify)));
        }
        Ok(Ctx { p: self, ctx, verify })
    }

    /// The tag of `chunks` (given to update one by one), from a fresh context.
    fn sign(&self, chunks: &[&[u8]]) -> Result<[u8; TAG_LEN], String> {
        let c = self.init(false)?;
        for ch in chunks {
            c.update(ch)?;
        }
        c.sign_final()
    }

    /// Whether the verifier accepts `tag` for `data`.
    fn verify(&self, data: &[u8], tag: &[u8; TAG_LEN]) -> Result<bool, String> {
        let c = self.init(true)?;
        c.update(data)?;
        c.verify_final(tag)
    }
}

fn who(verify: bool) -> &'static str {
    if verify { "verifier" } else { "signer" }
}

struct Ctx<'a> {
    p: &'a Provider,
    ctx: *mut u8,
    verify: bool,
}

impl Ctx<'_> {
    fn update(&self, data: &[u8]) -> Result<(), String> {
        let f: Update = self.p.at(if self.verify { VERIFY_UPDATE } else { SIGN_UPDATE });
        // SAFETY: a live context and `data.len()` readable bytes.
        let r = unsafe { f(self.ctx, data.as_ptr(), data.len()) };
        if r != OK {
            return Err(format!("the {} update failed (status {r:#x})", who(self.verify)));
        }
        Ok(())
    }

    fn sign_final(self) -> Result<[u8; TAG_LEN], String> {
        let f: SignFinal = self.p.at(SIGN_FINAL);
        let mut out = [0u8; TAG_LEN];
        // SAFETY: a live signer context and 32 writable bytes.
        let r = unsafe { f(self.ctx, out.as_mut_ptr()) };
        if r != OK {
            return Err(format!("the signer final failed (status {r:#x})"));
        }
        Ok(out)
    }

    fn verify_final(self, tag: &[u8; TAG_LEN]) -> Result<bool, String> {
        let f: VerifyFinal = self.p.at(VERIFY_FINAL);
        let mut ok = 0u8;
        // SAFETY: a live verifier context, 32 readable bytes and a result byte.
        let r = unsafe { f(self.ctx, tag.as_ptr(), &mut ok) };
        if r != OK {
            return Err(format!("the verifier final failed (status {r:#x})"));
        }
        Ok(ok != 0)
    }

    /// (byte count, decoded flag, plain state words) of the context, as the update left them.
    fn peek(&self) -> (u64, u8, [u32; 8]) {
        // SAFETY: fields inside the 0x538-byte context.
        unsafe {
            (
                (self.ctx.add(CTX_COUNT) as *const u64).read_unaligned(),
                self.ctx.add(CTX_DECODED).read(),
                (self.ctx.add(CTX_STATE) as *const [u32; 8]).read_unaligned(),
            )
        }
    }
}

impl Drop for Ctx<'_> {
    fn drop(&mut self) {
        let f: Free = self.p.at(CTX_FREE);
        // SAFETY: the context init allocated; freed once.
        unsafe { f(self.ctx) }
    }
}

/// Refuses an image the addresses above were not read from.
fn check_image(img: &Image, stamp: (u32, u32)) -> Result<(), String> {
    if stamp != STAMP {
        return Err(format!(
            "this executable is not the build the signer was read from (stamp {:#x}, size {:#x})",
            stamp.0, stamp.1
        ));
    }
    for (rva, want) in CODE {
        if img.bytes_at(*rva, want.len()) != Some(*want) {
            return Err(format!("the code at {rva:#x} is not the signer's"));
        }
    }
    let base = img.base();
    let q = |rva: u32| img.bytes_at(rva, 8).map(|b| u64::from_le_bytes(b.try_into().unwrap()));
    for (i, (id, key)) in [(4u64, SIGN_KEY), (5, VERIFY_KEY)].into_iter().enumerate() {
        let e = KEY_TABLE + 24 * i as u32;
        if q(e) != Some(id << 32) || q(e + 8) != Some(base + key as u64) || q(e + 16) != Some(KEY_LEN) {
            return Err(format!("the tag key table entry {id} is not the expected one"));
        }
    }
    Ok(())
}

/// The PE header's (TimeDateStamp, SizeOfImage).
fn pe_stamp(data: &[u8]) -> Result<(u32, u32), String> {
    let pe = crate::Pe::parse(data).map_err(|e| format!("not a PE image ({e})"))?;
    let at = u32::from_le_bytes(data.get(0x3c..0x40).ok_or("not a PE image")?.try_into().unwrap()) as usize;
    let ts = data.get(at + 8..at + 12).ok_or("not a PE image")?;
    Ok((u32::from_le_bytes(ts.try_into().unwrap()), pe.size_of_image))
}

/// Maps the title (relocations and imports only) and runs `f` with its provider on a thread
/// that has a TEB. In the child only.
fn with_provider<T: Send + 'static>(exe: &[u8], f: impl FnOnce(&Provider) -> Result<T, String> + Send + 'static) -> Result<T, String> {
    let stamp = pe_stamp(exe)?;
    let img = Image::load(exe, &LoadOptions::default()).map_err(|e| format!("the executable could not be mapped ({e})"))?;
    check_image(&img, stamp)?;
    let base = img.base() as usize;
    let t = std::thread::Builder::new()
        .name("save-tag".into())
        .stack_size(16 << 20)
        .spawn(move || -> Result<T, String> {
            let (lo, hi) = crate::image::current_stack().map_err(|e| e.to_string())?;
            crate::teb::set_image_base(base as u64).map_err(|e| e.to_string())?;
            let _teb = crate::teb::install_for_current_thread(hi, lo).map_err(|e| e.to_string())?;
            f(&Provider { base })
        })
        .map_err(|e| format!("no thread for the signer ({e})"))?;
    let r = t.join().unwrap_or_else(|_| Err("the signer thread panicked".into()));
    drop(img);
    r
}

/// Runs `f` in a forked child; its Ok bytes or its error come back through a pipe. A child
/// that faults, exits without a word, or outlives `deadline` is an error.
pub(crate) fn in_child(deadline: std::time::Duration, f: impl FnOnce() -> Result<Vec<u8>, String>) -> Result<Vec<u8>, String> {
    let mut fds = [0i32; 2];
    // SAFETY: a pipe for the child's answer.
    if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
        return Err(format!("no pipe ({})", std::io::Error::last_os_error()));
    }
    let (rd, wr) = (fds[0], fds[1]);
    // SAFETY: the child only runs `f`, writes the answer and leaves with _exit.
    let pid = unsafe { libc::fork() };
    if pid < 0 {
        return Err(format!("no child process ({})", std::io::Error::last_os_error()));
    }
    if pid == 0 {
        // SAFETY: the child's ends.
        unsafe { libc::close(rd) };
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|_| Err("the signer panicked".into()));
        let (kind, body) = match r {
            Ok(b) => (b'+', b),
            Err(e) => (b'-', e.into_bytes()),
        };
        let mut msg = Vec::with_capacity(body.len() + 1);
        msg.push(kind);
        msg.extend_from_slice(&body);
        let mut done = 0;
        while done < msg.len() {
            // SAFETY: writes from a live buffer.
            let n = unsafe { libc::write(wr, msg[done..].as_ptr().cast(), msg.len() - done) };
            if n <= 0 {
                break;
            }
            done += n as usize;
        }
        // SAFETY: leaves the child without running the parent's exit handlers.
        unsafe { libc::_exit(0) };
    }
    // SAFETY: the parent's ends.
    unsafe { libc::close(wr) };
    let end = std::time::Instant::now() + deadline;
    let mut buf = Vec::new();
    let mut timed_out = false;
    loop {
        let left = end.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            timed_out = true;
            break;
        }
        let mut p = libc::pollfd { fd: rd, events: libc::POLLIN, revents: 0 };
        // SAFETY: one pollfd.
        let n = unsafe { libc::poll(&mut p, 1, left.as_millis().min(i32::MAX as u128) as i32) };
        if n < 0 {
            if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            break;
        }
        if n == 0 {
            continue;
        }
        let mut chunk = [0u8; 4096];
        // SAFETY: reads into a live buffer.
        let got = unsafe { libc::read(rd, chunk.as_mut_ptr().cast(), chunk.len()) };
        if got <= 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..got as usize]);
    }
    // SAFETY: closes our end; the child is killed when late, then reaped.
    unsafe {
        libc::close(rd);
        if timed_out {
            libc::kill(pid, libc::SIGKILL);
        }
    }
    let mut status = 0;
    // SAFETY: reaps our child.
    while unsafe { libc::waitpid(pid, &mut status, 0) } < 0 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {}
    if timed_out {
        return Err(format!("the signer did not finish within {} s", deadline.as_secs()));
    }
    if libc::WIFSIGNALED(status) {
        return Err(format!("the signer faulted (signal {})", libc::WTERMSIG(status)));
    }
    match buf.split_first() {
        Some((b'+', rest)) => Ok(rest.to_vec()),
        Some((b'-', rest)) => Err(String::from_utf8_lossy(rest).into_owned()),
        _ => Err(format!("the signer stopped without an answer (exit status {})", libc::WEXITSTATUS(status))),
    }
}

/// The tag the title's signer makes for `data`.
pub fn sign(exe: &[u8], data: &[u8]) -> Result<[u8; TAG_LEN], String> {
    let (exe, data) = (exe.to_vec(), data.to_vec());
    let out = in_child(std::time::Duration::from_secs(DEADLINE_SECS), move || {
        with_provider(&exe, move |p| p.sign(&[&data]).map(|t| t.to_vec()))
    })?;
    out.try_into().map_err(|_| "the signer gave no 32-byte tag".into())
}

/// The self-test's checks, by name. None of them needs user data.
pub fn self_test(exe: &[u8]) -> Result<Vec<(&'static str, bool)>, String> {
    let exe = exe.to_vec();
    let out = in_child(std::time::Duration::from_secs(DEADLINE_SECS), move || {
        with_provider(&exe, |p| {
            let r = checks(p)?;
            Ok(r.iter().map(|&(name, ok)| format!("{}{name}", if ok { '+' } else { '-' })).collect::<Vec<_>>().join("\n").into_bytes())
        })
    })?;
    let text = String::from_utf8_lossy(&out).into_owned();
    Ok(text
        .lines()
        .filter_map(|l| {
            let name = NAMES.iter().find(|n| Some(**n) == l.get(1..))?;
            Some((*name, l.starts_with('+')))
        })
        .collect())
}

const NAMES: &[&str] = &[
    "same input, same tag",
    "split updates give the same tag",
    "another input gives another tag",
    "the verifier accepts the signer's tag",
    "the verifier rejects a changed tag",
    "the verifier rejects changed data",
    "a context starts with 64 bytes counted (key xor ipad)",
    "the signer's and the verifier's inner states agree",
    "the first block runs through plain SHA-256 from that state",
];

/// A known buffer: 5000 bytes (several blocks and a partial one) from a fixed generator.
fn sample(len: usize, seed: u32) -> Vec<u8> {
    let mut x = seed;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x as u8
        })
        .collect()
}

fn checks(p: &Provider) -> Result<Vec<(&'static str, bool)>, String> {
    let data = sample(5000, 0x2545_f491);
    let a = p.sign(&[&data])?;
    let b = p.sign(&[&data])?;
    let split = p.sign(&[&data[..1], &data[1..63], &data[63..64], &data[64..1000], &data[1000..]])?;
    let other = p.sign(&[&sample(5000, 0x1234_5678)])?;
    let accepts = p.verify(&data, &a)?;
    let mut bad = a;
    bad[7] ^= 0x10;
    let rejects_tag = !p.verify(&data, &bad)?;
    let mut changed = data.clone();
    changed[4321] ^= 1;
    let rejects_data = !p.verify(&changed, &a)?;
    // The inner state: one byte in, the state is decoded and nothing compressed yet; 63 more
    // and the first block has gone through the compression.
    let s = p.init(false)?;
    let (count0, _, _) = s.peek();
    s.update(&data[..1])?;
    let (count1, decoded, inner) = s.peek();
    s.update(&data[1..64])?;
    let (count2, _, after) = s.peek();
    drop(s);
    let v = p.init(true)?;
    v.update(&data[..1])?;
    let (_, vdecoded, vinner) = v.peek();
    drop(v);
    let mut expect = inner;
    sha256_compress(&mut expect, data[..64].try_into().unwrap());
    Ok(vec![
        (NAMES[0], a == b),
        (NAMES[1], a == split),
        (NAMES[2], a != other),
        (NAMES[3], accepts),
        (NAMES[4], rejects_tag),
        (NAMES[5], rejects_data),
        (NAMES[6], count0 == 64 && count1 == 64 && count2 == 128),
        (NAMES[7], decoded == 1 && vdecoded == 1 && inner == vinner),
        (NAMES[8], after == expect),
    ])
}

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
    0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
    0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// One SHA-256 compression (FIPS 180-4), for the self-test's cross-check.
pub(crate) fn sha256_compress(h: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
    for i in 0..64 {
        let t1 = hh
            .wrapping_add(e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25))
            .wrapping_add((e & f) ^ (!e & g))
            .wrapping_add(K[i])
            .wrapping_add(w[i]);
        let t2 = (a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22)).wrapping_add((a & b) ^ (a & c) ^ (b & c));
        hh = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
        *x = x.wrapping_add(y);
    }
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn read_input(path: &str) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let mut v = Vec::new();
    let r = if path == "-" {
        std::io::stdin().lock().take(INPUT_MAX as u64 + 1).read_to_end(&mut v)
    } else {
        std::fs::File::open(path).and_then(|f| f.take(INPUT_MAX as u64 + 1).read_to_end(&mut v))
    };
    r.map_err(|e| format!("{}: {}", if path == "-" { "stdin" } else { "the input" }, e.kind()))?;
    if v.len() > INPUT_MAX {
        return Err("the input is larger than 256 MiB".into());
    }
    Ok(v)
}

/// `--save-tag <exe> <file|->`: prints the tag of the input's bytes (exactly those) as hex.
/// `--save-tag-self-test <exe>`: prints one verdict per check. Exit 0, 1 on failure, 64 on usage.
pub fn cli(mode: &str, args: &[String]) -> u8 {
    let usage = || {
        eprintln!("usage: nativ64-run --check --save-tag <exe> <file|->\n       nativ64-run --check --save-tag-self-test <exe>");
        64
    };
    let exe = |p: &str| std::fs::read(p).map_err(|e| format!("the executable: {}", e.kind()));
    match (mode, args) {
        ("--save-tag", [x, input]) => {
            let r = exe(x).and_then(|x| read_input(input).and_then(|d| sign(&x, &d)));
            match r {
                Ok(tag) => {
                    println!("{}", hex(&tag));
                    0
                }
                Err(e) => {
                    eprintln!("save tag: {e}");
                    1
                }
            }
        }
        ("--save-tag-self-test", [x]) => match exe(x).and_then(|x| self_test(&x)) {
            Ok(r) if r.len() == NAMES.len() => {
                let failed = r.iter().filter(|(_, ok)| !ok).count();
                for (name, ok) in &r {
                    println!("save tag self-test: {name}: {}", if *ok { "ok" } else { "FAILED" });
                }
                println!("save tag self-test: {}", if failed == 0 { format!("passed ({} checks)", r.len()) } else { format!("{failed} of {} checks failed", r.len()) });
                u8::from(failed != 0)
            }
            Ok(_) => {
                eprintln!("save tag self-test: the child gave an incomplete answer");
                1
            }
            Err(e) => {
                eprintln!("save tag self-test: {e}");
                1
            }
        },
        _ => usage(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_compression_is_sha256() {
        // SHA-256("abc"): one padded block from the standard IV.
        let mut h = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
        let mut block = [0u8; 64];
        block[..3].copy_from_slice(b"abc");
        block[3] = 0x80;
        block[63] = 24;
        sha256_compress(&mut h, &block);
        assert_eq!(h[0], 0xba7816bf);
        assert_eq!(h[7], 0xf20015ad);
    }

    #[test]
    fn a_child_answer_comes_back() {
        let d = std::time::Duration::from_secs(10);
        assert_eq!(in_child(d, || Ok(vec![1, 2, 3])).unwrap(), vec![1, 2, 3]);
        assert_eq!(in_child(d, || Err("no".into())).unwrap_err(), "no");
    }

    #[test]
    fn a_faulting_or_late_child_is_an_error() {
        let e = in_child(std::time::Duration::from_secs(10), || {
            // SAFETY: the forked child dies as an unhandled fault would (std's handler for its
            // stack guard does the same for a real fault: back to the default, then re-faults).
            unsafe {
                libc::signal(libc::SIGSEGV, libc::SIG_DFL);
                libc::raise(libc::SIGSEGV);
            }
            Ok(vec![])
        })
        .unwrap_err();
        assert_eq!(e, "the signer faulted (signal 11)");
        let e = in_child(std::time::Duration::from_millis(1500), || {
            std::thread::sleep(std::time::Duration::from_secs(30));
            Ok(vec![])
        })
        .unwrap_err();
        assert!(e.starts_with("the signer did not finish"), "{e}");
    }

    #[test]
    fn the_cli_wants_its_arguments() {
        assert_eq!(cli("--save-tag", &["x".into()]), 64);
        assert_eq!(cli("--save-tag-self-test", &[]), 64);
        assert_eq!(hex(&[0, 0xab, 0x10]), "00ab10");
    }

    #[test]
    #[ignore = "runs the title's signer: cargo test -- --ignored"]
    fn the_titles_signer_passes_the_self_test() {
        let path = std::env::var_os("NATIV64_TITLE_EXE").filter(|p| !p.is_empty()).unwrap_or_else(|| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../title.exe").into()
        });
        let exe = std::fs::read(path).expect("the title's executable");
        let r = self_test(&exe).unwrap();
        assert_eq!(r.len(), NAMES.len());
        for (name, ok) in r {
            assert!(ok, "{name}");
        }
    }

    #[test]
    fn every_check_has_a_name() {
        assert_eq!(NAMES.len(), 9);
        let mut n = NAMES.to_vec();
        n.sort();
        n.dedup();
        assert_eq!(n.len(), NAMES.len());
    }
}
