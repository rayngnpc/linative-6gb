//! Crash and timeout reporting for guest code.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};

static IMAGE_BASE: AtomicU64 = AtomicU64::new(0);
static IMAGE_SIZE: AtomicUsize = AtomicUsize::new(0);
const MAX_DLLS: usize = 32;
const NAME_LEN: usize = 32;
static DLL_COUNT: AtomicUsize = AtomicUsize::new(0);
static DLL_BASE: [AtomicU64; MAX_DLLS] = [const { AtomicU64::new(0) }; MAX_DLLS];
static DLL_END: [AtomicU64; MAX_DLLS] = [const { AtomicU64::new(0) }; MAX_DLLS];
static DLL_NAME: [[AtomicU8; NAME_LEN]; MAX_DLLS] =
    [const { [const { AtomicU8::new(0) }; NAME_LEN] }; MAX_DLLS];
const ALT_STACK: usize = 64 * 1024;
// CPUID.01H:EDX.CLFSH, checked outside the signal handler.
static CAN_FLUSH: AtomicBool = AtomicBool::new(false);
/// `NATIV64_NO_SEH=1`: faults are reported, not turned into guest exceptions.
static NO_SEH: AtomicBool = AtomicBool::new(false);

/// `NATIV64_FAULT_DETAILS=0`: a fatal report is its first line only (no fault details,
/// thread, registers, memory or code bytes).
static DETAILS: AtomicBool = AtomicBool::new(true);
/// Set while the details print: a fault inside them must not print them again.
static REPORTING: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// The last fault this thread's signal handler turned into a guest exception: `[signal,
    /// si_code, page-fault error code, si_addr, rip]` (const-initialised: safe in the handler).
    static LAST_SIGNAL: std::cell::Cell<[u64; 5]> = const { std::cell::Cell::new([0; 5]) };
}

/// One line of a report, written to stderr with a single `write` (async-signal-safe: no heap).
struct Buf {
    b: [u8; 512],
    n: usize,
}

impl Buf {
    fn new() -> Buf {
        Buf { b: [0; 512], n: 0 }
    }
    fn flush(&self) {
        unsafe { libc::write(2, self.b.as_ptr().cast(), self.n) };
    }
    fn as_str(&self) -> &str {
        std::str::from_utf8(&self.b[..self.n]).unwrap_or("")
    }
}

impl std::fmt::Write for Buf {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let k = s.len().min(self.b.len() - self.n);
        self.b[self.n..self.n + k].copy_from_slice(&s.as_bytes()[..k]);
        self.n += k;
        Ok(())
    }
}

fn say(args: std::fmt::Arguments) {
    use std::fmt::Write;
    let mut b = Buf::new();
    let _ = b.write_fmt(args);
    b.flush();
}

/// Appends ` (image+0xOFF)` / ` (dll+0xOFF)` when `addr` is in the guest image or a registered
/// DLL.
fn put_location(b: &mut Buf, addr: u64) {
    use std::fmt::Write;
    let base = IMAGE_BASE.load(Ordering::Relaxed);
    let size = IMAGE_SIZE.load(Ordering::Relaxed) as u64;
    if base != 0 && addr >= base && addr < base + size {
        let _ = write!(b, " (image+{:#x})", addr - base);
    }
    for i in 0..DLL_COUNT.load(Ordering::Acquire).min(MAX_DLLS) {
        let d = DLL_BASE[i].load(Ordering::Relaxed);
        if addr >= d && addr < DLL_END[i].load(Ordering::Relaxed) {
            let mut n = [0u8; NAME_LEN];
            for (c, s) in n.iter_mut().zip(&DLL_NAME[i]) {
                *c = s.load(Ordering::Relaxed);
            }
            let len = n.iter().position(|&c| c == 0).unwrap_or(NAME_LEN);
            let name = std::str::from_utf8(&n[..len]).unwrap_or("dll");
            let _ = write!(b, " ({name}+{:#x})", addr - d);
        }
    }
}

/// Copies what is readable of `[addr, addr + out.len())`, from its start, into `out` and
/// returns how many bytes that was. Never faults: `process_vm_readv` on this process reports
/// an unmapped or unreadable page as an error (a bare syscall, async-signal-safe).
fn peek(addr: u64, out: &mut [u8]) -> usize {
    let local = libc::iovec {
        iov_base: out.as_mut_ptr().cast(),
        iov_len: out.len(),
    };
    let remote = libc::iovec {
        iov_base: addr as *mut libc::c_void,
        iov_len: out.len(),
    };
    let n = unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
    n.max(0) as usize
}

/// Appends ` [q0 q1 ...]`: the qwords readable at `addr`, at most `out.len()` bytes' worth, with
/// `..` when the read stopped early. Nothing when the first one is not readable.
fn put_qwords(b: &mut Buf, addr: u64, out: &mut [u8]) {
    use std::fmt::Write;
    let n = peek(addr, out) / 8;
    if n == 0 {
        return;
    }
    let _ = b.write_str(" [");
    for (i, q) in out.chunks_exact(8).take(n).enumerate() {
        let sep = if i == 0 { "" } else { " " };
        let _ = write!(b, "{sep}{:016x}", u64::from_le_bytes(q.try_into().unwrap()));
    }
    let _ = b.write_str(if n * 8 < out.len() { " ..]" } else { "]" });
}

const REG_NAMES: [&str; 16] = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13",
    "r14", "r15",
];

/// The access line of an access violation: kind, address and whether that address reads now;
/// `sig`: the `(signal, si_code, page-fault error code)` it came from, when known.
fn say_access(kind: usize, addr: u64, sig: Option<(u64, u64, u64)>) {
    use std::fmt::Write;
    let mut b = Buf::new();
    let what = match kind {
        0 => "read",
        1 => "write",
        8 => "execute",
        _ => "access",
    };
    let gp = sig.is_some_and(|(s, c, _)| s == libc::SIGSEGV as u64 && c == SI_KERNEL as u64);
    if gp {
        // #GP: no page fault, so no address and no access kind.
        let _ = b.write_str(
            "nativ64: access violation: general protection, the CPU gives no address \
             (a non-canonical address?): see the instruction and registers",
        );
    } else {
        let state = if peek(addr, &mut [0u8; 1]) == 1 {
            "readable"
        } else {
            "unreadable"
        };
        let _ = write!(
            b,
            "nativ64: access violation: {what} of {addr:#x} ({state})"
        );
        put_location(&mut b, addr);
    }
    if let Some((sig, code, err)) = sig {
        let _ = write!(b, ", signal {sig} code {code} page-fault error {err:#x}");
    }
    let _ = b.write_str("\n");
    b.flush();
}

/// The lines after a fatal report's first: thread, registers with the memory they point at,
/// the stack's top 32 slots and the code around `rip`. Bounded (about 25 lines), and only
/// reads memory through [`peek`].
fn say_details(regs: Option<&Regs>) {
    use std::fmt::Write;
    let tid = unsafe { libc::syscall(libc::SYS_gettid) };
    let mut name = [0u8; 17];
    unsafe { libc::prctl(libc::PR_GET_NAME, name.as_mut_ptr()) };
    let len = name.iter().position(|&c| c == 0).unwrap_or(16);
    let name = std::str::from_utf8(&name[..len]).unwrap_or("?");
    say(format_args!("nativ64: thread {tid} \"{name}\"\n"));
    let Some(r) = regs else {
        say(format_args!("nativ64: registers not available\n"));
        return;
    };
    let mut mem = [0u8; 64];
    for (i, &v) in r.gpr.iter().enumerate() {
        let mut b = Buf::new();
        let _ = write!(b, "nativ64: {:<3} {v:#018x}", REG_NAMES[i]);
        put_location(&mut b, v);
        match r.gpr[..i].iter().position(|&e| e == v) {
            Some(e) if peek(v, &mut [0u8; 1]) == 1 => {
                let _ = write!(b, " [as {}]", REG_NAMES[e]);
            }
            _ => put_qwords(&mut b, v, &mut mem),
        }
        let _ = b.write_str("\n");
        b.flush();
    }
    let mut b = Buf::new();
    let _ = write!(b, "nativ64: rip {:#018x}", r.rip);
    put_location(&mut b, r.rip);
    let _ = write!(b, "\nnativ64: rflags {:#x}\n", r.eflags);
    b.flush();
    // The top 32 stack slots: rsp's line has the first 8.
    let rsp = r.gpr[4];
    for k in 1..4u64 {
        let mut b = Buf::new();
        let _ = write!(b, "nativ64: stack rsp+{:#x}", 0x40 * k);
        put_qwords(&mut b, rsp.wrapping_add(0x40 * k), &mut mem);
        let _ = b.write_str("\n");
        b.flush();
    }
    // 32 bytes either side of rip; each half on its own, as either page may be unmapped.
    let mut b = Buf::new();
    let _ = b.write_str("nativ64: code rip-0x20");
    let mut before = [0u8; 32];
    let start = rip_back_start(r.rip);
    let got = peek(start, &mut before[..(r.rip - start) as usize]);
    for _ in 0..32 - (r.rip - start) as usize {
        let _ = b.write_str(" ??");
    }
    for (k, c) in before[..(r.rip - start) as usize].iter().enumerate() {
        if k < got {
            let _ = write!(b, " {c:02x}");
        } else {
            let _ = b.write_str(" ??");
        }
    }
    let _ = b.write_str(" |");
    let mut after = [0u8; 32];
    let got = peek(r.rip, &mut after);
    for c in &after[..got] {
        let _ = write!(b, " {c:02x}");
    }
    let _ = b.write_str("\n");
    b.flush();
}

/// Where the 32 bytes before `rip` start: `rip - 32`, or the start of `rip`'s page when the
/// page before it does not read.
fn rip_back_start(rip: u64) -> u64 {
    let s = rip.saturating_sub(32);
    if s & !0xfff != rip & !0xfff && peek(s, &mut [0u8; 1]) == 0 {
        rip & !0xfff
    } else {
        s
    }
}

/// Runs `f` (the details of a fatal report) unless they are disabled or already printing.
fn with_details(f: impl FnOnce()) {
    if DETAILS.load(Ordering::Relaxed) && !REPORTING.swap(true, Ordering::AcqRel) {
        f();
    }
}

/// The registers of a signal context.
unsafe fn regs_of(uc: *const libc::ucontext_t) -> Regs {
    let g = &(*uc).uc_mcontext.gregs;
    let mut regs = Regs {
        rip: g[libc::REG_RIP as usize] as u64,
        eflags: g[libc::REG_EFL as usize] as u64,
        ..Regs::default()
    };
    for (r, i) in regs.gpr.iter_mut().zip(GREG) {
        *r = g[i as usize] as u64;
    }
    regs
}

/// The registers of a Windows `CONTEXT`.
unsafe fn regs_of_context(ctx: *const u8) -> Regs {
    use nativ64::seh::*;
    let get = |off: usize| unsafe { (ctx.add(off) as *const u64).read_unaligned() };
    let mut regs = Regs {
        rip: get(CONTEXT_RIP_OFF),
        eflags: (ctx.add(CONTEXT_EFLAGS_OFF) as *const u32).read_unaligned() as u64,
        ..Regs::default()
    };
    for (i, r) in regs.gpr.iter_mut().enumerate() {
        *r = get(CONTEXT_RAX_OFF + 8 * i);
    }
    regs
}

/// The fault line of an exception record: an access violation's kind and address, otherwise
/// its code and parameters.
fn say_record(r: &nativ64::seh::ExceptionRecord, nested: bool) {
    use std::fmt::Write;
    if !nested && r.code == STATUS_ACCESS_VIOLATION && r.nparams >= 2 {
        // The signal this came from, when this thread's handler raised it.
        let s = LAST_SIGNAL.with(|c| c.get());
        let sig = (s[0] != 0 && s[4] == r.address as u64).then_some((s[0], s[1], s[2]));
        say_access(r.info[0], r.info[1] as u64, sig);
        return;
    }
    let mut b = Buf::new();
    let what = if nested {
        "nested exception"
    } else {
        "exception"
    };
    let _ = write!(
        b,
        "nativ64: {what} {:#x} flags {:#x} at {:#x}",
        r.code, r.flags, r.address
    );
    put_location(&mut b, r.address as u64);
    let n = (r.nparams as usize).min(r.info.len());
    let _ = write!(b, ", {n} params");
    for v in &r.info[..n] {
        let _ = write!(b, " {v:#x}");
    }
    let _ = b.write_str("\n");
    b.flush();
}

/// The report of an exception nobody handled (`nativ64::seh`'s fatal hook): same shape as a
/// fault in host code, then the details, then ends the process. `ctx` is the faulting
/// `CONTEXT`, or null.
fn report_unhandled(rec: *const nativ64::seh::ExceptionRecord, ctx: *const u8) {
    describe_exception(rec, ctx, "fatal exception");
    unsafe { libc::_exit(139) }
}

/// An exception no handler took, said before the title's top-level filter gets it (the title
/// reports and ends; a filter that faults leaves only its own fault otherwise). The first few.
fn note_unhandled(rec: *const nativ64::seh::ExceptionRecord, ctx: *const u8) {
    static SAID: AtomicU32 = AtomicU32::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 4 {
        describe_exception(rec, ctx, "unhandled exception (to the title's filter)");
        if !ctx.is_null() {
            say_below(unsafe { regs_of_context(ctx) }.gpr[4]);
        }
    }
}

/// Bytes of stack below a fault kept for [`say_below`].
const BELOW_BYTES: usize = 0x600;
const BELOW_WORDS: usize = BELOW_BYTES / 8;

thread_local! {
    /// The stack pointer of this thread's last fault turned into an exception, and the words
    /// below it then (const-initialised: the signal handler writes it).
    static BELOW: std::cell::UnsafeCell<(u64, [u64; BELOW_WORDS])> =
        const { std::cell::UnsafeCell::new((0, [0; BELOW_WORDS])) };
}

/// `nativ64: below rsp-0x…: …` lines: the stack below the fault as it was before the dispatch
/// wrote over it, where the frames of calls that had just returned keep their saved registers and
/// return addresses. Code addresses among them are named after (title image, DLL or library).
fn say_below(rsp: u64) {
    let Ok((at, words)) = BELOW.try_with(|b| unsafe { *b.get() }) else { return };
    if at != rsp {
        return;
    }
    let mut named = Vec::new();
    for (row, chunk) in words.chunks(8).enumerate() {
        let off = BELOW_BYTES - row * 64;
        let line: Vec<String> = chunk.iter().map(|w| format!("{w:016x}")).collect();
        say(format_args!("nativ64: below rsp-{off:#x} [{}]\n", line.join(" ")));
        for (k, &w) in chunk.iter().enumerate() {
            if let Some(name) = code_name(w) {
                named.push(format!("rsp-{:#x}={w:#x} {name}", off - k * 8));
            }
        }
    }
    for n in named {
        say(format_args!("nativ64: below {n}\n"));
    }
}

/// `image+0x…`, `dll+0x…` or `library.so+0x…` for an address in code, else None.
fn code_name(addr: u64) -> Option<String> {
    if addr < 0x10000 {
        return None;
    }
    if in_guest_code(addr) {
        let mut b = Buf::new();
        put_location(&mut b, addr);
        let s = b.as_str().trim().trim_start_matches('(').trim_end_matches(')').to_string();
        return Some(if s.is_empty() { "guest code".into() } else { s });
    }
    let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
    if unsafe { libc::dladdr(addr as *const libc::c_void, &mut info) } == 0 || info.dli_fname.is_null() {
        return None;
    }
    let file = unsafe { std::ffi::CStr::from_ptr(info.dli_fname) }.to_string_lossy();
    let file = file.rsplit('/').next().unwrap_or(&file).to_string();
    let sym = (!info.dli_sname.is_null())
        .then(|| unsafe { std::ffi::CStr::from_ptr(info.dli_sname) }.to_string_lossy().into_owned());
    Some(match sym {
        Some(sym) => format!("{file}+{:#x} ({sym}+{:#x})", addr - info.dli_fbase as u64, addr - info.dli_saddr as u64),
        None => format!("{file}+{:#x}", addr - info.dli_fbase as u64),
    })
}

fn describe_exception(rec: *const nativ64::seh::ExceptionRecord, ctx: *const u8, what: &str) {
    let r = unsafe { &*rec };
    let mut b = Buf::new();
    {
        use std::fmt::Write;
        let _ = write!(
            b,
            "nativ64: {what} {:#x} at address {:#x}, rip {:#x}",
            r.code, r.info[1], r.address
        );
        put_location(&mut b, r.address as u64);
        let _ = b.write_str("\n");
    }
    b.flush();
    with_details(|| {
        say_record(r, false);
        if r.record != 0 {
            // The exception this one is about (an escalation's), read without trusting it.
            let mut inner = std::mem::MaybeUninit::<nativ64::seh::ExceptionRecord>::zeroed();
            let size = std::mem::size_of::<nativ64::seh::ExceptionRecord>();
            let bytes =
                unsafe { std::slice::from_raw_parts_mut(inner.as_mut_ptr().cast::<u8>(), size) };
            if peek(r.record as u64, bytes) == size {
                say_record(unsafe { inner.assume_init_ref() }, true);
            }
        }
        let regs = (!ctx.is_null()).then(|| unsafe { regs_of_context(ctx) });
        say_details(regs.as_ref());
    });
}

const STATUS_ACCESS_VIOLATION: u32 = 0xc000_0005;
const STATUS_BREAKPOINT: u32 = 0x8000_0003;
const STATUS_ILLEGAL_INSTRUCTION: u32 = 0xc000_001d;
const STATUS_INTEGER_DIVIDE_BY_ZERO: u32 = 0xc000_0094;
const STATUS_INTEGER_OVERFLOW: u32 = 0xc000_0095;
const SI_KERNEL: i32 = 0x80;
const TRAP_BRKPT: i32 = 1;
const FPE_INTOVF: i32 = 2;

/// The Windows exception a signal stands for: `(code, info[0..2], nparams, back)` where `back`
/// is how many bytes `rip` moves back (an `int3` reports the instruction itself). `None` for a
/// signal that has no counterpart (single-step, ...). `err` is the page-fault error code,
/// `addr` the faulting address, `si_code` the signal's code.
fn classify(sig: i32, si_code: i32, err: u64, addr: usize) -> Option<(u32, [usize; 2], u32, u64)> {
    match sig {
        libc::SIGSEGV | libc::SIGBUS => {
            // bit 1: write, bit 4: instruction fetch.
            let kind = if err & 0x10 != 0 { 8 } else { (err >> 1) & 1 };
            Some((STATUS_ACCESS_VIOLATION, [kind as usize, addr], 2, 0))
        }
        libc::SIGILL => Some((STATUS_ILLEGAL_INSTRUCTION, [0; 2], 0, 0)),
        libc::SIGFPE if si_code == FPE_INTOVF => Some((STATUS_INTEGER_OVERFLOW, [0; 2], 0, 0)),
        libc::SIGFPE => Some((STATUS_INTEGER_DIVIDE_BY_ZERO, [0; 2], 0, 0)),
        libc::SIGTRAP if si_code == SI_KERNEL || si_code == TRAP_BRKPT => {
            Some((STATUS_BREAKPOINT, [0; 2], 0, 1))
        }
        _ => None,
    }
}

/// Whether a fault should become a guest exception: `NATIV64_NO_SEH` unset and the (exception)
/// address inside a guest image.
fn dispatchable(rip: u64) -> bool {
    !NO_SEH.load(Ordering::Relaxed) && in_guest_code(rip)
}

/// Rewrites the signal context so that returning from the handler runs
/// [`nativ64::seh::dispatch_fault`] on the guest stack, with the faulting `CONTEXT` and a record
/// copied there. False (nothing changed) when the stack below the fault is not mapped.
unsafe fn divert_to_dispatch(
    uc: *mut libc::ucontext_t,
    code: u32,
    info: [usize; 2],
    nparams: u32,
    back: u64,
) -> bool {
    use nativ64::seh::*;
    let g = &mut (*uc).uc_mcontext.gregs;
    let rsp = g[libc::REG_RSP as usize] as u64;
    let rip = g[libc::REG_RIP as usize] as u64 - back;
    // Below the red zone: context, record, home space and a fake return address.
    let top = (rsp.wrapping_sub(128)) & !15;
    let ctx = top.wrapping_sub(CONTEXT_SIZE as u64);
    let rec = ctx.wrapping_sub(std::mem::size_of::<ExceptionRecord>() as u64) & !15;
    let new_rsp = rec.wrapping_sub(0x28);
    if new_rsp > rsp || !stack_mapped(new_rsp, rsp - new_rsp) {
        return false;
    }
    // What lay below the fault (the frames of the calls that just returned), before the context
    // and record overwrite it: the note on an unhandled exception prints it.
    let _ = BELOW.try_with(|b| {
        let b = &mut *b.get();
        b.0 = rsp;
        std::ptr::copy_nonoverlapping((rsp - BELOW_BYTES as u64) as *const u64, b.1.as_mut_ptr(), BELOW_WORDS);
    });
    let c = ctx as *mut u8;
    std::ptr::write_bytes(c, 0, CONTEXT_SIZE);
    let put = |off: usize, v: u64| (c.add(off) as *mut u64).write(v);
    put(CONTEXT_FLAGS_OFF, CONTEXT_CAPTURE_FLAGS as u64);
    let fp = (*uc).uc_mcontext.fpregs;
    if !fp.is_null() {
        std::ptr::copy_nonoverlapping(fp as *const u8, c.add(0x100), 512);
        (c.add(CONTEXT_MXCSR_OFF) as *mut u32).write((*fp).mxcsr);
    }
    (c.add(CONTEXT_SEGCS_OFF) as *mut u16).write(g[libc::REG_CSGSFS as usize] as u16);
    (c.add(CONTEXT_EFLAGS_OFF) as *mut u32).write(g[libc::REG_EFL as usize] as u32);
    for (i, r) in GREG.iter().enumerate() {
        put(CONTEXT_RAX_OFF + 8 * i, g[*r as usize] as u64);
    }
    put(CONTEXT_RIP_OFF, rip);
    let r = rec as *mut ExceptionRecord;
    r.write(std::mem::zeroed());
    (*r).code = code;
    (*r).address = rip as usize;
    (*r).nparams = nparams;
    (*r).info[0] = info[0];
    (*r).info[1] = info[1];
    (new_rsp as *mut u64).write(0);
    g[libc::REG_RCX as usize] = rec as i64;
    g[libc::REG_RDX as usize] = ctx as i64;
    g[libc::REG_RSP as usize] = new_rsp as i64;
    g[libc::REG_RIP as usize] = dispatch_fault as *const () as usize as i64;
    true
}

/// Whether `[addr, addr + len)` (at most a few pages) is mapped, without faulting.
fn stack_mapped(addr: u64, len: u64) -> bool {
    let start = addr & !0xfff;
    let end = (addr + len + 0xfff) & !0xfff;
    let mut v = [0u8; 8];
    let pages = ((end - start) / 4096) as usize;
    pages <= v.len()
        && unsafe {
            libc::mincore(
                start as *mut libc::c_void,
                (end - start) as usize,
                v.as_mut_ptr(),
            )
        } == 0
}

extern "C" fn on_fault(sig: i32, info: *mut libc::siginfo_t, uc: *mut libc::c_void) {
    if sig == libc::SIGILL && unsafe { emulate_cpu_gap(uc as *mut libc::ucontext_t) } {
        return;
    }
    if unsafe { guard_takes(sig, info, uc as *mut libc::ucontext_t) } {
        return;
    }
    let uc = uc as *mut libc::ucontext_t;
    let (addr, rip, code, err) = unsafe {
        (
            (*info).si_addr() as usize,
            (*uc).uc_mcontext.gregs[libc::REG_RIP as usize] as u64,
            (*info).si_code,
            (*uc).uc_mcontext.gregs[libc::REG_ERR as usize] as u64,
        )
    };
    // A bad CLWB operand may fault inside our SIGILL handler. Recover only at
    // the CLFLUSH instruction itself, never at a guest or unrelated host PC.
    if matches!(sig, libc::SIGSEGV | libc::SIGBUS)
        && code > 0
        && rip == flush_line as *const () as u64
    {
        unsafe {
            (*uc).uc_mcontext.gregs[libc::REG_RIP as usize] = flush_failed as *const () as i64;
        }
        return;
    }
    let class = classify(sig, code, err, addr);
    if let Some((status, args, n, back)) = class {
        if dispatchable(rip - back) {
            // For the fatal report, should no guest handler take the exception.
            let last = [sig as u64, code as u64, err, addr as u64, rip - back];
            LAST_SIGNAL.with(|c| c.set(last));
            if unsafe { divert_to_dispatch(uc, status, args, n, back) } {
                return;
            }
        }
    }
    let name = match sig {
        libc::SIGSEGV => "SIGSEGV",
        libc::SIGILL => "SIGILL",
        libc::SIGBUS => "SIGBUS",
        libc::SIGFPE => "SIGFPE",
        libc::SIGTRAP => "SIGTRAP",
        _ => "signal",
    };
    let mut b = Buf::new();
    {
        use std::fmt::Write;
        let _ = write!(
            b,
            "nativ64: fatal {name} ({sig}) at address {addr:#x}, rip {rip:#x}"
        );
        put_location(&mut b, rip);
        let _ = b.write_str("\n");
    }
    b.flush();
    with_details(|| {
        match class {
            Some((STATUS_ACCESS_VIOLATION, [kind, at], _, _)) => {
                say_access(kind, at as u64, Some((sig as u64, code as u64, err)));
            }
            _ => say(format_args!(
                "nativ64: signal {sig} code {code} page-fault error {err:#x}\n"
            )),
        }
        say_details(Some(&unsafe { regs_of(uc) }));
    });
    unsafe { libc::_exit(139) }
}

// ---------------------------------------------------------------- guarded calls

thread_local! {
    /// The stack pointer of this thread's innermost [`guarded`] call, 0 outside one; then the
    /// signal and the faulting address of the fault that ended it (const-initialised: the
    /// handler reads and writes them).
    static GUARD: std::cell::Cell<[u64; 3]> = const { std::cell::Cell::new([0; 3]) };
}

// `nativ64_guarded_call(f, arg, rsp_out)`: saves the callee-saved registers, stores its stack
// pointer at `rsp_out` and calls `f(arg)`; returns 0. A fault inside it resumes at
// `nativ64_guard_landing` with that stack pointer and the signal in eax (`guard_takes`), so it
// returns the signal, the registers as they were.
std::arch::global_asm!(
    ".text",
    ".p2align 4",
    ".globl nativ64_guarded_call",
    ".hidden nativ64_guarded_call",
    ".type nativ64_guarded_call,@function",
    "nativ64_guarded_call:",
    "push rbx",
    "push rbp",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    "sub rsp, 8",
    "mov [rdx], rsp",
    "mov rax, rdi",
    "mov rdi, rsi",
    "call rax",
    "xor eax, eax",
    ".globl nativ64_guard_landing",
    ".hidden nativ64_guard_landing",
    "nativ64_guard_landing:",
    "add rsp, 8",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbp",
    "pop rbx",
    "ret",
    ".size nativ64_guarded_call, . - nativ64_guarded_call",
);

unsafe extern "C" {
    fn nativ64_guarded_call(f: unsafe extern "C" fn(usize), arg: usize, rsp_out: *mut u64) -> u32;
    fn nativ64_guard_landing();
}

/// A fault on a thread inside [`guarded`], in host code (title code faults go to the title's own
/// handlers): the call ends at its landing with the signal. True: the fault is handled.
unsafe fn guard_takes(sig: i32, info: *mut libc::siginfo_t, uc: *mut libc::ucontext_t) -> bool {
    if !matches!(sig, libc::SIGSEGV | libc::SIGBUS | libc::SIGILL | libc::SIGFPE) {
        return false;
    }
    let Ok(state) = GUARD.try_with(|g| g.get()) else { return false };
    if state[0] == 0 {
        return false;
    }
    let g = &mut (*uc).uc_mcontext.gregs;
    if dispatchable(g[libc::REG_RIP as usize] as u64) {
        return false;
    }
    let addr = (*info).si_addr() as u64;
    let _ = GUARD.try_with(|c| c.set([0, sig as u64, addr]));
    g[libc::REG_RSP as usize] = state[0] as i64;
    g[libc::REG_RIP as usize] = nativ64_guard_landing as *const () as i64;
    g[libc::REG_RAX as usize] = i64::from(sig);
    true
}

/// Calls `f(arg)`; a SIGSEGV, SIGBUS, SIGILL or SIGFPE in host code inside it ends the call:
/// `Err((signal, faulting address))`. What `f` was doing is abandoned where it faulted (no
/// unwinding, no destructors), as with `siglongjmp`. Nested calls are allowed.
///
/// # Safety
/// `f` may be abandoned at any instruction: it holds no lock and owns nothing a fault would leak
/// or leave broken. [`install`] has set the handler.
pub unsafe fn guarded(f: unsafe extern "C" fn(usize), arg: usize) -> Result<(), (u32, usize)> {
    let outer = GUARD.with(|g| g.get());
    // The slot the call writes its stack pointer to before it calls `f`, so a fault in `f` sees it.
    let slot: *mut u64 = GUARD.with(|g| g.as_ptr().cast::<u64>());
    // SAFETY: the caller's contract; `slot` is this thread's GUARD[0].
    let sig = unsafe { nativ64_guarded_call(f, arg, slot) };
    let ended = GUARD.with(|g| g.get());
    GUARD.with(|g| g.set(outer));
    if sig == 0 { Ok(()) } else { Err((sig, ended[2] as usize)) }
}

extern "C" fn on_alarm(_: i32) {
    say(format_args!("nativ64: timeout\n"));
    unsafe { libc::_exit(124) }
}

unsafe fn handle(sig: i32, f: usize, flags: i32) {
    let mut sa: libc::sigaction = std::mem::zeroed();
    sa.sa_sigaction = f;
    sa.sa_flags = flags;
    libc::sigemptyset(&mut sa.sa_mask);
    libc::sigaction(sig, &sa, std::ptr::null_mut());
}

/// Installs the SIGSEGV/SIGILL/SIGBUS/SIGFPE/SIGTRAP reporter for a process whose guest image is at
/// `[base, base+size)`. Each guest thread must also call [`setup_thread`].
pub fn install(base: u64, size: usize) {
    CAN_FLUSH.store(
        std::arch::x86_64::__cpuid(1).edx & (1 << 19) != 0,
        Ordering::Relaxed,
    );
    IMAGE_BASE.store(base, Ordering::Relaxed);
    IMAGE_SIZE.store(size, Ordering::Relaxed);
    NO_SEH.store(
        std::env::var_os("NATIV64_NO_SEH").is_some_and(|v| v != "0" && !v.is_empty()),
        Ordering::Relaxed,
    );
    DETAILS.store(
        std::env::var_os("NATIV64_FAULT_DETAILS").is_none_or(|v| v != "0"),
        Ordering::Relaxed,
    );
    nativ64::seh::set_fatal_hook(report_unhandled);
    nativ64::seh::set_unhandled_note_hook(note_unhandled);
    for sig in [
        libc::SIGSEGV,
        libc::SIGILL,
        libc::SIGBUS,
        libc::SIGFPE,
        libc::SIGTRAP,
    ] {
        unsafe {
            handle(
                sig,
                on_fault as extern "C" fn(i32, *mut libc::siginfo_t, *mut libc::c_void) as usize,
                libc::SA_SIGINFO | libc::SA_ONSTACK,
            )
        };
    }
}

/// Registers a package DLL so that a fault inside it prints `name+0xOFF` (at most 32 DLLs; names
/// are cut to 31 bytes). Call before the guest runs.
pub fn register_dll(name: &str, base: u64, size: usize) {
    let i = DLL_COUNT.load(Ordering::Relaxed);
    if i >= MAX_DLLS {
        return;
    }
    for (k, c) in name.bytes().take(NAME_LEN - 1).enumerate() {
        DLL_NAME[i][k].store(c, Ordering::Relaxed);
    }
    DLL_BASE[i].store(base, Ordering::Relaxed);
    DLL_END[i].store(base + size as u64, Ordering::Relaxed);
    DLL_COUNT.store(i + 1, Ordering::Release);
}

#[cfg(test)]
static OWNED_STACKS: AtomicUsize = AtomicUsize::new(0);

struct AltStack {
    mem: *mut libc::c_void,
}

impl Drop for AltStack {
    fn drop(&mut self) {
        // Only this thread can change its altstack. Never unmap a stack that is still
        // enabled: disabling fails if teardown somehow runs on the alternate stack.
        // Handlers never access this guard; signals after SS_DISABLE use the normal stack.
        let mut current: libc::stack_t = unsafe { std::mem::zeroed() };
        if unsafe { libc::sigaltstack(std::ptr::null(), &mut current) } != 0 {
            return;
        }
        if current.ss_sp == self.mem && current.ss_flags & libc::SS_DISABLE == 0 {
            let disabled = libc::stack_t {
                ss_sp: std::ptr::null_mut(),
                ss_flags: libc::SS_DISABLE,
                ss_size: 0,
            };
            if unsafe { libc::sigaltstack(&disabled, std::ptr::null_mut()) } != 0 {
                return;
            }
        }
        // If another stack replaced ours, leave that stack enabled and free only ours.
        let _unmapped = unsafe { libc::munmap(self.mem, ALT_STACK) };
        #[cfg(test)]
        if _unmapped == 0 {
            OWNED_STACKS.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

thread_local! {
    static THREAD_ALT_STACK: std::cell::RefCell<Option<AltStack>> = const {
        std::cell::RefCell::new(None)
    };
}

/// Gives the calling thread an alternate signal stack, freed at thread exit.
/// Repeated calls keep the existing stack, including on the guest's main thread.
pub fn setup_thread() {
    // A later TLS destructor may call us after this guard has already been destroyed.
    let _ = THREAD_ALT_STACK.try_with(|stack| {
        let mut stack = stack.borrow_mut();
        if stack.is_some() {
            return;
        }
        let mem = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                ALT_STACK,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if mem == libc::MAP_FAILED {
            return;
        }
        let ss = libc::stack_t {
            ss_sp: mem,
            ss_flags: 0,
            ss_size: ALT_STACK,
        };
        if unsafe { libc::sigaltstack(&ss, std::ptr::null_mut()) } != 0 {
            unsafe { libc::munmap(mem, ALT_STACK) };
            return;
        }
        *stack = Some(AltStack { mem });
        #[cfg(test)]
        OWNED_STACKS.fetch_add(1, Ordering::Relaxed);
    });
}

/// Exits with status 124 after `secs` seconds (0 disables).
pub fn set_timeout(secs: u32) {
    if secs == 0 {
        return;
    }
    unsafe {
        handle(libc::SIGALRM, on_alarm as extern "C" fn(i32) as usize, 0);
        libc::alarm(secs);
    }
}

/// Registers and flags of a faulted thread, in x86 encoding order (`rax`, `rcx`, `rdx`, `rbx`, `rsp`,
/// `rbp`, `rsi`, `rdi`, `r8`..`r15`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Regs {
    pub gpr: [u64; 16],
    pub rip: u64,
    pub eflags: u64,
}

/// Index of the ucontext greg holding each x86-encoded register.
const GREG: [i32; 16] = [
    libc::REG_RAX,
    libc::REG_RCX,
    libc::REG_RDX,
    libc::REG_RBX,
    libc::REG_RSP,
    libc::REG_RBP,
    libc::REG_RSI,
    libc::REG_RDI,
    libc::REG_R8,
    libc::REG_R9,
    libc::REG_R10,
    libc::REG_R11,
    libc::REG_R12,
    libc::REG_R13,
    libc::REG_R14,
    libc::REG_R15,
];

/// Flags a `cmp` writes: CF, PF, AF, ZF, SF, OF.
const CMP_FLAGS: u64 = 0x8d5;

fn cmp_flags(a: u64, b: u64) -> u64 {
    let r = a.wrapping_sub(b);
    let mut f = 0;
    if a < b {
        f |= 1;
    }
    if (r as u8).count_ones().is_multiple_of(2) {
        f |= 1 << 2;
    }
    if (a ^ b ^ r) & 0x10 != 0 {
        f |= 1 << 4;
    }
    if r == 0 {
        f |= 1 << 6;
    }
    if r >> 63 != 0 {
        f |= 1 << 7;
    }
    if ((a ^ b) & (a ^ r)) >> 63 != 0 {
        f |= 1 << 11;
    }
    f
}

/// Decodes `REX.W cmp r/m64, r64` (`39 /r`, register form) into `(rm, reg)`: the instruction
/// computes `rm - reg`.
fn decode_cmp(b: &[u8]) -> Option<(usize, usize)> {
    let [rex @ (0x48 | 0x49 | 0x4c | 0x4d), 0x39, modrm] = *b else {
        return None;
    };
    if modrm >> 6 != 3 {
        return None;
    }
    let reg = ((modrm >> 3) & 7) as usize | ((rex as usize & 4) << 1);
    let rm = (modrm & 7) as usize | ((rex as usize & 1) << 3);
    Some((rm, reg))
}

/// Shape A tail after `clzero`: `add rax,0x40; cmp rax,b; jb -12`. Returns `b`.
fn shape_a(after: &[u8]) -> Option<usize> {
    let [0x48, 0x83, 0xc0, 0x40, cmp @ .., 0x72, 0xf4] = after else {
        return None;
    };
    match decode_cmp(cmp)? {
        (0, b) if b != 0 => Some(b),
        _ => None,
    }
}

/// Shape B around `clzero`: returns `(a, b)`.
fn shape_b(before: &[u8], after: &[u8]) -> Option<(usize, usize)> {
    let [rex @ (0x48 | 0x4c), 0x89, load, add_rex @ (0x48 | 0x49), 0x83, add, 0x40] = *before
    else {
        return None;
    };
    let [cmp @ .., 0x72, 0xf1] = after else {
        return None;
    };
    let (ca, cb) = decode_cmp(cmp)?;
    if load & 0xc7 != 0xc0 || add & 0xf8 != 0xc0 {
        return None;
    }
    let a = ((load >> 3) & 7) as usize | ((rex as usize & 4) << 1);
    let add_reg = (add & 7) as usize | ((add_rex as usize & 1) << 3);
    (a != 0 && a == add_reg && a == ca && cb != 0 && cb != a).then_some((a, cb))
}

/// Emulates the AMD-only `clzero` (`0f 01 fc`) the console CPU has and this host may lack.
///
/// `code` points at the faulting instruction; `back` and `fwd` are the numbers of bytes readable
/// before it and from it on. Zeroes the 64-byte line holding `rax`. The two loops compilers build
/// around it (`a`, `b` any registers but `rax`) are run whole, leaving registers and flags as their
/// last pass would, since each exception costs about a microsecond:
///
/// ```text
/// top: clzero              top: mov rax, a
///      add rax, 0x40            add a, 0x40
///      cmp rax, b               clzero
///      jb top                   cmp a, b
///                               jb top
/// ```
///
/// Anything else is one line and the next instruction. Returns `false` when `code` is not `clzero`.
///
/// # Safety
/// `code` must be readable as described, and the lines `regs` names are the guest's to zero.
pub(crate) unsafe fn emulate_clzero(
    regs: &mut Regs,
    code: *const u8,
    back: usize,
    fwd: usize,
) -> bool {
    if fwd < 3 || unsafe { std::slice::from_raw_parts(code, 3) } != [0x0f, 0x01, 0xfc] {
        return false;
    }
    let zero = |a: u64| unsafe { ((a & !63) as *mut u8).write_bytes(0, 64) };
    // Shape A: clzero; add rax,0x40; cmp rax,b; jb top.
    if fwd >= 12 {
        let after = unsafe { std::slice::from_raw_parts(code.add(3), 9) };
        if let Some(b) = shape_a(after) {
            let limit = regs.gpr[b];
            loop {
                zero(regs.gpr[0]);
                regs.gpr[0] = regs.gpr[0].wrapping_add(0x40);
                if regs.gpr[0] >= limit {
                    break;
                }
            }
            regs.eflags = regs.eflags & !CMP_FLAGS | cmp_flags(regs.gpr[0], limit);
            regs.rip += 12;
            return true;
        }
    }
    // Shape B: mov rax,a; add a,0x40; clzero; cmp a,b; jb top.
    if back >= 7 && fwd >= 8 {
        let (before, after) = unsafe {
            (
                std::slice::from_raw_parts(code.sub(7), 7),
                std::slice::from_raw_parts(code.add(3), 5),
            )
        };
        if let Some((a, cb)) = shape_b(before, after) {
            {
                let limit = regs.gpr[cb];
                loop {
                    zero(regs.gpr[0]);
                    if regs.gpr[a] >= limit {
                        break;
                    }
                    regs.gpr[0] = regs.gpr[a];
                    regs.gpr[a] = regs.gpr[a].wrapping_add(0x40);
                }
                regs.eflags = regs.eflags & !CMP_FLAGS | cmp_flags(regs.gpr[a], limit);
                regs.rip += 8;
                return true;
            }
        }
    }
    zero(regs.gpr[0]);
    regs.rip += 3;
    true
}

/// Emulates the AMD-only SSE4a `extrq` / `insertq` (register forms: `66 0f 78 /0 ib ib`,
/// `66 0f 79`, `f2 0f 78 ib ib`, `f2 0f 79`, optional REX) on the saved XMM registers, as the
/// vendor manual defines them; returns the instruction's length, `None` for anything else.
///
/// `extrq` replaces the low half of its operand by `len` bits starting at bit `idx`, shifted
/// down; `insertq` replaces `len` bits of the destination's low half, from bit `idx`, by the
/// source's low bits. A length field of 0 means 64. The upper half is architecturally undefined
/// and left as it is. The register forms read `len` and `idx` from the source: its low half
/// (`extrq`) or its high half (`insertq`), 6 bits each, at bits 0 and 8.
///
/// # Safety
/// `code` points at the faulting instruction, readable for as many bytes as it is long.
pub(crate) unsafe fn emulate_sse4a(code: *const u8, xmm: &mut [[u64; 2]; 16]) -> Option<usize> {
    let b = |i: usize| unsafe { code.add(i).read() };
    let prefix = b(0);
    if !matches!(prefix, 0x66 | 0xf2) {
        return None;
    }
    let (rex, at) = if b(1) & 0xf0 == 0x40 {
        (b(1), 2)
    } else {
        (0, 1)
    };
    if b(at) != 0x0f || !matches!(b(at + 1), 0x78 | 0x79) {
        return None;
    }
    let modrm = b(at + 2);
    if modrm >> 6 != 3 {
        return None;
    }
    let reg = usize::from(modrm >> 3 & 7 | (rex & 4) << 1);
    let rm = usize::from(modrm & 7 | (rex & 1) << 3);
    let immediate = b(at + 1) == 0x78;
    let extrq = prefix == 0x66;
    let (fields, len) = if immediate {
        // The immediate extrq has the opcode extension /0 and works on `rm`.
        if extrq && reg & 7 != 0 {
            return None;
        }
        ((u64::from(b(at + 3)), u64::from(b(at + 4))), at + 5)
    } else {
        let f = if extrq { xmm[rm][0] } else { xmm[rm][1] };
        ((f & 0xff, f >> 8 & 0xff), at + 3)
    };
    let (n, shift) = ((fields.0 & 63) as u32, (fields.1 & 63) as u32);
    let bits = if n == 0 { 64 } else { n };
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    if extrq {
        // `extrq xmm1, xmm2`: xmm1 is `reg`, xmm2 (the fields) `rm`; immediate form: `rm`.
        let target = if immediate { rm } else { reg };
        xmm[target][0] = (xmm[target][0] >> shift) & mask;
    } else {
        // `insertq xmm1, xmm2`: xmm1 is `reg`, xmm2 `rm`.
        let value = (xmm[rm][0] & mask) << shift;
        xmm[reg][0] = xmm[reg][0] & !(mask << shift) | value;
    }
    Some(len)
}

// process_vm_readv cannot pin some CPU-accessible mappings, including ReBAR.
// Let the CPU check access as part of the flush. Keep CLFLUSH first and the
// stack untouched: on_fault can return false through the same call frame.
#[unsafe(naked)]
unsafe extern "sysv64" fn flush_line(_addr: u64) -> bool {
    core::arch::naked_asm!("clflush [rdi]", "mov eax, 1", "ret");
}

#[unsafe(naked)]
unsafe extern "sysv64" fn flush_failed() -> bool {
    core::arch::naked_asm!("xor eax, eax", "ret");
}

/// CLWB [rax/rcx/r8/r9] on a host that trapped it. CLFLUSH writes the line back
/// too, but may evict it. Only coalesce a matching `add reg,64; cmp reg,end; jbe top`
/// within one readable page. Resume at the last add so the CPU sets flags and branches.
fn emulate_clwb(regs: &mut Regs, code: &[u8]) -> bool {
    let (reg, len) = match code {
        [0x66, 0x0f, 0xae, m @ (0x30 | 0x31), ..] => ((m & 1) as usize, 4),
        [0x66, 0x41, 0x0f, 0xae, m @ (0x30 | 0x31), ..] => (8 + (m & 1) as usize, 5),
        _ => return false,
    };
    let mut addr = regs.gpr[reg];
    if !CAN_FLUSH.load(Ordering::Relaxed) {
        return false;
    }
    let last = match code.get(len..len + 9) {
        Some([rex, 0x83, add, 64, cmp @ .., 0x76, back])
            if *rex == (0x48 | (reg >> 3) as u8)
                && *add == (0xc0 | (reg & 7) as u8)
                && *back == 0u8.wrapping_sub((len + 9) as u8)
                && regs.eflags & 0x100 == 0 =>
        // not single-stepping
        {
            match decode_cmp(cmp) {
                Some((a, b)) if a == reg && b != reg => regs.gpr[b].min(addr | 0xfff),
                _ => addr,
            }
        }
        _ => addr,
    };
    loop {
        // SAFETY: CPUID checked above; install() registered the fault fixup.
        if !unsafe { flush_line(addr) } {
            return false;
        }
        if last.saturating_sub(addr) < 64 {
            break;
        }
        addr += 64;
    }
    regs.gpr[reg] = addr;
    regs.rip += len as u64;
    true
}

/// SIGILL for an instruction the console CPU has and the host lacks: emulates it and resumes.
/// Async-signal-safe: reads and writes only registers and guest memory.
unsafe fn emulate_cpu_gap(uc: *mut libc::ucontext_t) -> bool {
    let g = &mut (*uc).uc_mcontext.gregs;
    let rip = g[libc::REG_RIP as usize] as u64;
    if !in_guest_code(rip) {
        return false;
    }
    let mut regs = Regs {
        rip,
        eflags: g[libc::REG_EFL as usize] as u64,
        ..Regs::default()
    };
    for (r, i) in regs.gpr.iter_mut().zip(GREG) {
        *r = g[i as usize] as u64;
    }
    // `monitorx` / `mwaitx` (`0f 01 fa` / `0f 01 fb`): AMD wait hints. Arming nothing and
    // returning from the wait at once is valid (a wait may wake spuriously); the title re-checks.
    let code = rip as *const u8;
    if rip as usize & 0xfff <= 0xffd
        && *code == 0x0f
        && *code.add(1) == 0x01
        && matches!(*code.add(2), 0xfa | 0xfb)
    {
        if *code.add(2) == 0xfb {
            libc::sched_yield();
        }
        g[libc::REG_RIP as usize] = (rip + 3) as i64;
        return true;
    }
    // SSE4a `extrq` / `insertq` (the console CPU is AMD; Intel hosts lack them).
    let fp = (*uc).uc_mcontext.fpregs;
    if !fp.is_null() && matches!(*code, 0x66 | 0xf2) {
        // The saved XMM registers follow the 160-byte x87 and control area of the FXSAVE image.
        let xmm = &mut *((fp as *mut u8).add(160) as *mut [[u64; 2]; 16]);
        if let Some(len) = emulate_sse4a(code, xmm) {
            g[libc::REG_RIP as usize] = (rip + len as u64) as i64;
            return true;
        }
    }
    // Stay inside the page of the faulting instruction: the neighbouring one may be unmapped.
    let off = rip as usize & 0xfff;
    let handled = if *code == 0x66 {
        let mut bytes = [0; 14];
        let count = peek(rip, &mut bytes[..(0x1000 - off).min(14)]);
        // A synchronous fault in flush_line must be deliverable on this thread.
        libc::sigismember(&(*uc).uc_sigmask, libc::SIGSEGV) == 0
            && libc::sigismember(&(*uc).uc_sigmask, libc::SIGBUS) == 0
            && emulate_clwb(&mut regs, &bytes[..count])
    } else {
        emulate_clzero(&mut regs, code, off, 0x1000 - off)
    };
    if !handled {
        return false;
    }
    for (r, i) in regs.gpr.iter().zip(GREG) {
        g[i as usize] = *r as i64;
    }
    g[libc::REG_RIP as usize] = regs.rip as i64;
    g[libc::REG_EFL as usize] = regs.eflags as i64;
    true
}

fn in_guest_code(rip: u64) -> bool {
    let base = IMAGE_BASE.load(Ordering::Relaxed);
    if base != 0 && rip >= base && rip < base + IMAGE_SIZE.load(Ordering::Relaxed) as u64 {
        return true;
    }
    (0..DLL_COUNT.load(Ordering::Acquire).min(MAX_DLLS)).any(|i| {
        rip >= DLL_BASE[i].load(Ordering::Relaxed) && rip < DLL_END[i].load(Ordering::Relaxed)
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn owned_stacks_return_to_baseline_after_each_join() {
        // Other fault tests also install stacks. Isolate this mapping count.
        if std::env::var_os("NATIV64_TEST_STACK_CHILD").is_none() {
            let child = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "fault::tests::owned_stacks_return_to_baseline_after_each_join",
                ])
                .env("NATIV64_TEST_STACK_CHILD", "1")
                .output()
                .unwrap();
            assert!(child.status.success(), "{child:?}");
            return;
        }
        let baseline = OWNED_STACKS.load(Ordering::Relaxed);
        for _ in 0..32 {
            std::thread::spawn(move || {
                let active = || unsafe {
                    let mut stack: libc::stack_t = std::mem::zeroed();
                    assert_eq!(libc::sigaltstack(std::ptr::null(), &mut stack), 0);
                    assert_eq!(stack.ss_flags & libc::SS_DISABLE, 0);
                    assert_eq!(stack.ss_size, ALT_STACK);
                    stack.ss_sp
                };
                setup_thread();
                let first = active();
                setup_thread();
                assert_eq!(active(), first);
                assert_eq!(OWNED_STACKS.load(Ordering::Relaxed), baseline + 1);
            })
            .join()
            .unwrap();
            assert_eq!(OWNED_STACKS.load(Ordering::Relaxed), baseline);
        }
    }

    /// Runs the emulator on `code` placed after `back` padding bytes, with `rip` standing for
    /// `code[back..]`.
    fn run(bytes: &[u8], back: usize, regs: &mut Regs) -> bool {
        let p = bytes.as_ptr();
        regs.rip = 0x1000;
        unsafe { emulate_clzero(regs, p.add(back), back, bytes.len() - back) }
    }

    fn line_at(mem: &mut [u8; 1024], off: usize) -> u64 {
        mem.as_mut_ptr() as u64 + off as u64
    }

    fn setup() -> Box<[u8; 1024]> {
        let mut m = Box::new([0xffu8; 1024]);
        // Align the working area.
        let _ = &mut m;
        m
    }

    fn base(m: &[u8; 1024]) -> u64 {
        (m.as_ptr() as u64 + 63) & !63
    }

    fn zeroed(m: &[u8; 1024], from: u64, to: u64) -> bool {
        let o = m.as_ptr() as u64;
        (0..1024u64).all(|i| (m[i as usize] == 0) == (o + i >= from && o + i < to))
    }

    const A_LOOP: [u8; 12] = [
        0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x4c, 0x39, 0xd0, 0x72, 0xf4,
    ];

    #[test]
    fn shape_a_every_register() {
        for b in (1..16usize).filter(|&b| b != 4) {
            let mut code = A_LOOP;
            // cmp rax, b: 39 /r with rm = rax, reg = b.
            code[7] = 0x48 | if b >= 8 { 4 } else { 0 };
            code[9] = 0xc0 | ((b as u8 & 7) << 3);
            let mut m = setup();
            let s = base(&m);
            let mut regs = Regs::default();
            regs.gpr[0] = s;
            regs.gpr[b] = s + 192;
            assert!(run(&code, 0, &mut regs));
            assert_eq!(regs.gpr[0], s + 192, "b={b}");
            assert_eq!(regs.rip, 0x1000 + 12);
            assert_eq!(regs.eflags & CMP_FLAGS, cmp_flags(s + 192, s + 192));
            assert!(zeroed(&m, s, s + 192));
            let _ = line_at(&mut m, 0);
        }
    }

    #[test]
    fn shape_a_unaligned_and_odd_bound() {
        let m = setup();
        let s = base(&m);
        let mut regs = Regs::default();
        regs.gpr[0] = s + 5;
        regs.gpr[10] = s + 100;
        assert!(run(&A_LOOP, 0, &mut regs));
        // Passes at s+5 and s+69; the next rax, s+133, is past the bound.
        assert_eq!(regs.gpr[0], s + 133);
        assert!(zeroed(&m, s, s + 128));
        assert_eq!(regs.eflags & CMP_FLAGS, cmp_flags(s + 133, s + 100));
    }

    #[test]
    fn shape_b() {
        // mov rax,r10; add r10,0x40; clzero; cmp r10,r11; jb top
        let code = [
            0x4c, 0x89, 0xd0, 0x49, 0x83, 0xc2, 0x40, 0x0f, 0x01, 0xfc, 0x4d, 0x39, 0xda, 0x72,
            0xf1,
        ];
        let m = setup();
        let s = base(&m);
        let mut regs = Regs::default();
        regs.gpr[0] = s;
        regs.gpr[10] = s + 64;
        regs.gpr[11] = s + 256;
        assert!(run(&code, 7, &mut regs));
        assert_eq!(regs.gpr[10], s + 256);
        assert_eq!(regs.gpr[0], s + 192);
        assert_eq!(regs.rip, 0x1000 + 8);
        assert!(zeroed(&m, s, s + 256));
        assert_eq!(regs.eflags & CMP_FLAGS, cmp_flags(s + 256, s + 256));
    }

    #[test]
    fn sse4a_insertq_and_extrq() {
        let mut x = [[0u64; 2]; 16];
        x[0][0] = 0xaaaa_aaaa_aaaa_aaaa;
        x[1][0] = 0x1234_5678;
        // insertq xmm0, xmm1, len 16, idx 16
        assert_eq!(
            unsafe { emulate_sse4a([0xf2, 0x0f, 0x78, 0xc1, 0x10, 0x10].as_ptr(), &mut x) },
            Some(6)
        );
        assert_eq!(x[0][0], 0xaaaa_aaaa_5678_aaaa);
        // extrq xmm0, len 8, idx 20 (immediate form, /0)
        assert_eq!(
            unsafe { emulate_sse4a([0x66, 0x0f, 0x78, 0xc0, 0x08, 0x14].as_ptr(), &mut x) },
            Some(6)
        );
        assert_eq!(x[0][0], 0x67);
        // insertq xmm2, xmm3 with len 8, idx 4 in xmm3's high half
        x[2][0] = u64::MAX;
        x[3] = [0, 0x0408];
        assert_eq!(
            unsafe { emulate_sse4a([0xf2, 0x0f, 0x79, 0xd3].as_ptr(), &mut x) },
            Some(4)
        );
        assert_eq!(x[2][0], !0xff0u64);
        // extrq xmm4, xmm5 with len 4, idx 8 in xmm5's low half
        x[4][0] = 0xfedc;
        x[5] = [0x0804, 0];
        assert_eq!(
            unsafe { emulate_sse4a([0x66, 0x0f, 0x79, 0xe5].as_ptr(), &mut x) },
            Some(4)
        );
        assert_eq!(x[4][0], 0xe);
        // REX.R and REX.B reach xmm8-xmm15; length 0 means 64 bits
        x[9][0] = 0x1111;
        x[8][0] = 7;
        assert_eq!(
            unsafe { emulate_sse4a([0xf2, 0x45, 0x0f, 0x78, 0xc1, 0x00, 0x00].as_ptr(), &mut x) },
            Some(7)
        );
        assert_eq!(x[8][0], 0x1111);
        // Not SSE4a: a memory form, an extrq with another extension, other opcodes.
        assert_eq!(
            unsafe { emulate_sse4a([0xf2, 0x0f, 0x78, 0x01, 0, 0].as_ptr(), &mut x) },
            None
        );
        assert_eq!(
            unsafe { emulate_sse4a([0x66, 0x0f, 0x78, 0xc8, 0, 0].as_ptr(), &mut x) },
            None
        );
        assert_eq!(
            unsafe { emulate_sse4a([0x66, 0x0f, 0x7e, 0xc0, 0, 0].as_ptr(), &mut x) },
            None
        );
    }

    #[test]
    fn single_and_foreign_bytes() {
        let m = setup();
        let s = base(&m);
        let mut regs = Regs::default();
        regs.gpr[0] = s + 70;
        assert!(run(&[0x0f, 0x01, 0xfc, 0x90, 0x90], 0, &mut regs));
        assert_eq!(regs.rip, 0x1000 + 3);
        assert!(zeroed(&m, s + 64, s + 128));
        let mut regs = Regs::default();
        assert!(!run(&[0x0f, 0x01, 0xfd, 0x90], 0, &mut regs));
        assert!(!run(&[0x0f, 0x01], 0, &mut regs));
    }

    #[test]
    fn clwb_guest_trap_flushes_the_range_and_resumes_at_the_last_add() {
        let (_guard, base) = code();
        let ip = base + 0x1800;
        let data = base + 0x4000;
        // Force the SIGILL path even on a CPU that can execute CLWB. Four register
        // pairs cover the eight loops in the reviewed image, including [r9] at 0x4ecc84a.
        for (addr, end) in [(9, 0), (8, 9), (1, 0), (0, 1)] {
            let mut op = vec![0x66];
            if addr >= 8 {
                op.push(0x41);
            }
            op.extend([0x0f, 0xae, 0x30 | (addr & 7) as u8]);
            let len = op.len();
            op.extend([
                0x48 | (addr >> 3) as u8,
                0x83,
                0xc0 | (addr & 7) as u8,
                64,
                0x48 | (addr >> 3) as u8 | ((end >> 3) as u8) << 2,
                0x39,
                0xc0 | ((end & 7) as u8) << 3 | (addr & 7) as u8,
                0x76,
                0u8.wrapping_sub((len + 9) as u8),
            ]);
            put(base, ip - base, &op);
            for (limit, last) in [(31, 0), (64, 64), (191, 128), (4096, 4032)] {
                let mut uc: libc::ucontext_t = unsafe { std::mem::zeroed() };
                let g = &mut uc.uc_mcontext.gregs;
                g[libc::REG_RIP as usize] = ip as i64;
                g[libc::REG_EFL as usize] = 0x206;
                g[GREG[addr] as usize] = data as i64;
                g[GREG[end] as usize] = (data + limit) as i64;
                let mut expected = *g;
                expected[libc::REG_RIP as usize] += len as i64;
                expected[GREG[addr] as usize] += last;
                assert!(unsafe { emulate_cpu_gap(&mut uc) }, "CLWB [r{addr}]");
                assert_eq!(uc.uc_mcontext.gregs, expected);
            }
        }
    }

    #[test]
    fn clwb_rejects_bad_operands_and_does_not_skip_unrelated_code() {
        let (_guard, _) = code();
        let mut regs = Regs {
            rip: 0x1000,
            ..Regs::default()
        };
        let single = [0x66, 0x41, 0x0f, 0xae, 0x31];
        let before = regs.clone();
        assert!(!emulate_clwb(&mut regs, &single)); // unreadable [r9]
        assert_eq!(regs, before);
        let m = setup();
        regs.gpr[9] = base(&m);
        regs.gpr[0] = base(&m) + 128;
        let before = regs.clone();
        for bad in [
            &single[..4],
            &[0x66, 0x41, 0x0f, 0xae, 0x39], // CLFLUSHOPT
            &[0x66, 0x41, 0x0f, 0xae, 0xf1], // not a memory operand
            &[0x66, 0x41, 0x0f, 0xae, 0x34], // SIB, not [r9]
        ] {
            assert!(!emulate_clwb(&mut regs, bad));
            assert_eq!(regs, before);
        }
        let mut other = single.to_vec();
        // The jump targets the add, not CLWB: emulate only one instruction.
        other.extend([0x49, 0x83, 0xc1, 64, 0x49, 0x39, 0xc1, 0x76, 0xf7]);
        assert!(emulate_clwb(&mut regs, &other));
        assert_eq!(
            regs,
            Regs {
                rip: 0x1005,
                ..before
            }
        );
    }

    #[test]
    fn clwb_rejects_protected_or_unbacked_pages_without_advancing() {
        let (_guard, _) = code();
        // A mapping beyond EOF raises SIGBUS. PROT_NONE on it raises SIGSEGV.
        unsafe {
            let fd = libc::memfd_create(c"clwb".as_ptr(), libc::MFD_CLOEXEC);
            assert!(fd >= 0);
            let page = libc::mmap(
                std::ptr::null_mut(),
                4096,
                libc::PROT_READ,
                libc::MAP_SHARED,
                fd,
                0,
            );
            libc::close(fd);
            assert_ne!(page, libc::MAP_FAILED);
            let mut regs = Regs {
                rip: 0x1000,
                ..Regs::default()
            };
            regs.gpr[1] = page as u64;
            let before = regs.clone();
            for prot in [libc::PROT_READ, libc::PROT_NONE] {
                assert_eq!(libc::mprotect(page, 4096, prot), 0);
                assert!(!emulate_clwb(&mut regs, &[0x66, 0x0f, 0xae, 0x31]));
                assert_eq!(regs, before);
            }
            assert_eq!(libc::munmap(page, 4096), 0);
        }
    }

    #[test]
    fn clwb_accepts_cpu_accessible_pages_that_peek_cannot_read() {
        let (_guard, base) = code();
        // Like a placed GPU buffer, a secretmem page allows CPU access but cannot
        // be pinned by process_vm_readv. No GPU or actual secret is involved.
        let fd = unsafe { libc::syscall(libc::SYS_memfd_secret, 0) as i32 };
        if fd < 0 {
            eprintln!(
                "memfd_secret unavailable: {}",
                std::io::Error::last_os_error()
            );
            return;
        }
        let page = unsafe {
            assert_eq!(libc::ftruncate(fd, 4096), 0);
            let p = libc::mmap(
                std::ptr::null_mut(),
                4096,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            );
            libc::close(fd);
            p
        };
        assert_ne!(page, libc::MAP_FAILED);
        let addr = page as u64 + 0xb80;
        unsafe { (addr as *mut u8).write_volatile(42) };
        assert_eq!(peek(addr, &mut [0]), 0);
        // CLWB [rcx]; add rcx,64; cmp rcx,rax; jbe top. Stop at the page boundary.
        put(
            base,
            0x1800,
            &[
                0x66, 0x0f, 0xae, 0x31, 0x48, 0x83, 0xc1, 0x40, 0x48, 0x39, 0xc1, 0x76, 0xf3,
            ],
        );
        let mut uc: libc::ucontext_t = unsafe { std::mem::zeroed() };
        let g = &mut uc.uc_mcontext.gregs;
        g[libc::REG_RIP as usize] = (base + 0x1800) as i64;
        g[libc::REG_RCX as usize] = addr as i64;
        g[libc::REG_RAX as usize] = (addr + 0x2fcf) as i64;
        g[libc::REG_EFL as usize] = 0x210202;
        let mut expected = *g;
        expected[libc::REG_RIP as usize] += 4;
        expected[libc::REG_RCX as usize] = page as i64 + 0xfc0;
        let handled = unsafe { emulate_cpu_gap(&mut uc) };
        assert_eq!(unsafe { (addr as *const u8).read_volatile() }, 42);
        assert_eq!(unsafe { libc::munmap(page, 4096) }, 0);
        assert!(handled);
        assert_eq!(uc.uc_mcontext.gregs, expected);
    }

    #[test]
    fn clwb_loop_runs_natively_or_through_sigill() {
        let (_guard, base) = code();
        // SysV arguments: start, inclusive end. Return the first address past end.
        put(
            base,
            0x1900,
            &[
                0x49, 0x89, 0xf9, // mov r9,rdi
                0x66, 0x41, 0x0f, 0xae, 0x31, // clwb [r9]
                0x49, 0x83, 0xc1, 64, // add r9,64
                0x49, 0x39, 0xf1, // cmp r9,rsi
                0x76, 0xf2, // jbe clwb
                0x4c, 0x89, 0xc8, 0xc3, // mov rax,r9; ret
            ],
        );
        let run: extern "C" fn(usize, usize) -> usize =
            unsafe { std::mem::transmute(base + 0x1900) };
        let data = base + 0x4000;
        assert_eq!(run(data, data + 31), data + 64);
        assert_eq!(run(data, data + 4096), data + 4160);
    }

    #[test]
    fn cpu_with_clzero_runs_real_loop() {
        // cpuid 0x80000008 EBX bit 0: CLZERO. Present: the CPU never traps, nothing to test.
        let has = std::arch::x86_64::__cpuid(0x8000_0008).ebx & 1 != 0;
        if has {
            return;
        }
        let _g = GUEST.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let page = libc::mmap(
                std::ptr::null_mut(),
                8192,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            ) as *mut u8;
            assert_ne!(page as isize, -1);
            // mov rax, rdi; mov r10, rsi; top: clzero; add rax,0x40; cmp rax,r10; jb top; ret
            let code: [u8; 22] = [
                0x48, 0x89, 0xf8, 0x49, 0x89, 0xf2, 0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x4c,
                0x39, 0xd0, 0x72, 0xf4, 0x48, 0x89, 0xc0, 0xc3,
            ];
            std::ptr::copy_nonoverlapping(code.as_ptr(), page, code.len());
            let data = page.add(4096);
            std::ptr::write_bytes(data, 0xff, 4096);
            install(page as u64, 4096);
            setup_thread();
            let f: extern "C" fn(*mut u8, *mut u8) = std::mem::transmute(page);
            f(data.add(64), data.add(64 + 256));
            for i in 0..4096 {
                let inside = (64..64 + 256).contains(&i);
                assert_eq!(*data.add(i) == 0, inside, "byte {i}");
            }
        }
    }

    // ---- faults turned into guest exceptions ----

    use nativ64::api_ms_win_core_errorhandling::AddVectoredExceptionHandler;
    use nativ64::seh::{ExceptionPointers, CONTEXT_RIP_OFF};
    use std::sync::atomic::AtomicU32;
    use std::sync::OnceLock;

    const REGION: usize = 0x10000;
    /// Tests that call `install` (it sets the process-wide image range) run one at a time.
    static GUEST: std::sync::Mutex<()> = std::sync::Mutex::new(());
    static CODE: OnceLock<usize> = OnceLock::new();
    static SEEN_DIVIDE: AtomicU32 = AtomicU32::new(0);
    static SEEN_BREAK: AtomicU32 = AtomicU32::new(0);

    /// Vectored handler: skips the `int3` and the `div ecx` of the test functions (matched by
    /// address, so other tests' exceptions pass through).
    unsafe extern "win64" fn skipper(p: *mut ExceptionPointers) -> i32 {
        let rec = &*(*p).record;
        let base = *CODE.get().unwrap();
        if rec.address < base || rec.address >= base + REGION {
            return 0;
        }
        let rip = ((*p).context.add(CONTEXT_RIP_OFF)) as *mut u64;
        match rec.code {
            STATUS_BREAKPOINT => {
                assert_eq!(rec.address, base + 0x1104, "int3 address");
                SEEN_BREAK.store(1, Ordering::SeqCst);
                *rip += 1;
                -1
            }
            STATUS_INTEGER_DIVIDE_BY_ZERO => {
                SEEN_DIVIDE.store(1, Ordering::SeqCst);
                *rip += 2;
                -1
            }
            _ => 0,
        }
    }

    fn put(base: usize, off: usize, bytes: &[u8]) {
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), (base + off) as *mut u8, bytes.len())
        }
    }

    /// Maps the generated guest code once, installs the handlers like the loader does and
    /// returns its base (with the guard that serializes the tests using `install`).
    ///
    /// Functions (RVA 0x1000 + 0x100 i, unwind info at 0x2000 + 0x100 i, stub at 0x3000):
    /// 0 `__try { *NULL } __except (1) { return 7 }`, 1 `int3; return 42`,
    /// 2 `1 / 0` (returns 5 once skipped).
    pub(crate) fn code() -> (std::sync::MutexGuard<'static, ()>, usize) {
        let guard = GUEST.lock().unwrap_or_else(|e| e.into_inner());
        let base = *CODE.get_or_init(|| {
            let p = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    REGION,
                    libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            assert_ne!(p, libc::MAP_FAILED);
            let b = p as usize;
            // jmp [rip+0] to __C_specific_handler
            put(b, 0x3000, &[0xff, 0x25, 0, 0, 0, 0]);
            let h = nativ64::vcruntime140::__C_specific_handler as *const () as u64;
            put(b, 0x3006, &h.to_le_bytes());
            let info = |flags: u8, scopes: &[[u32; 4]]| {
                let mut v = vec![1 | flags << 3, 4, 1, 0, 4, 0x42, 0, 0];
                if flags != 0 {
                    v.extend_from_slice(&0x3000u32.to_le_bytes());
                    v.extend_from_slice(&(scopes.len() as u32).to_le_bytes());
                    for x in scopes.iter().flatten() {
                        v.extend_from_slice(&x.to_le_bytes());
                    }
                }
                v
            };
            let epilogue = [0x48, 0x83, 0xc4, 0x28, 0xc3];
            let funcs: [(Vec<u8>, Vec<u8>); 3] = [
                (
                    // sub rsp,0x28; xor eax,eax; mov eax,[rax]; add rsp,0x28; ret; mov eax,7; ...
                    [
                        &[0x48, 0x83, 0xec, 0x28, 0x31, 0xc0, 0x8b, 0x00][..],
                        &epilogue,
                        &[0xb8, 7, 0, 0, 0],
                        &epilogue,
                    ]
                    .concat(),
                    info(1, &[[0x1006, 0x1008, 1, 0x100d]]),
                ),
                (
                    [
                        &[0x48, 0x83, 0xec, 0x28, 0xcc, 0xb8, 42, 0, 0, 0][..],
                        &epilogue,
                    ]
                    .concat(),
                    info(0, &[]),
                ),
                (
                    // xor ecx,ecx; mov eax,1; xor edx,edx; div ecx; mov eax,5
                    [
                        &[
                            0x48, 0x83, 0xec, 0x28, 0x31, 0xc9, 0xb8, 1, 0, 0, 0, 0x31, 0xd2, 0xf7,
                            0xf1, 0xb8, 5, 0, 0, 0,
                        ][..],
                        &epilogue,
                    ]
                    .concat(),
                    info(0, &[]),
                ),
            ];
            for (i, (c, u)) in funcs.iter().enumerate() {
                let (begin, ui) = (0x1000 + 0x100 * i as u32, 0x2000 + 0x100 * i as u32);
                put(b, begin as usize, c);
                put(b, ui as usize, u);
                let rf = [begin, begin + c.len() as u32, ui];
                for (k, v) in rf.iter().enumerate() {
                    put(b, 0x800 + 12 * i + 4 * k, &v.to_le_bytes());
                }
            }
            assert!(nativ64::seh::add_function_table(b + 0x800, 3, b));
            unsafe { AddVectoredExceptionHandler(0, skipper as *const () as usize) };
            b
        });
        // The image range is process-wide: take it over for this test (see `GUEST`).
        install(base as u64, REGION);
        setup_thread();
        (guard, base)
    }

    fn call(base: usize, rva: usize) -> u32 {
        let f: extern "win64" fn() -> u32 = unsafe { std::mem::transmute(base + rva) };
        f()
    }

    #[test]
    fn null_read_in_try_resumes_at_the_except_handler() {
        let (_g, b) = code();
        assert_eq!(call(b, 0x1000), 7);
    }

    #[test]
    fn int3_under_a_vectored_handler_is_skipped() {
        let (_g, b) = code();
        assert_eq!(call(b, 0x1100), 42);
        assert_eq!(SEEN_BREAK.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn integer_divide_by_zero_raises_c0000094() {
        let (_g, b) = code();
        assert_eq!(call(b, 0x1200), 5);
        assert_eq!(SEEN_DIVIDE.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn signals_map_to_windows_codes() {
        // page-fault error code: bit 1 write, bit 4 instruction fetch
        let av = |err| classify(libc::SIGSEGV, 1, err, 0x1234);
        assert_eq!(av(0), Some((STATUS_ACCESS_VIOLATION, [0, 0x1234], 2, 0)));
        assert_eq!(av(2).unwrap().1[0], 1);
        assert_eq!(av(0x14).unwrap().1[0], 8);
        assert_eq!(
            classify(libc::SIGBUS, 2, 0, 0).unwrap().0,
            STATUS_ACCESS_VIOLATION
        );
        assert_eq!(
            classify(libc::SIGILL, 1, 0, 0).unwrap().0,
            STATUS_ILLEGAL_INSTRUCTION
        );
        assert_eq!(
            classify(libc::SIGFPE, 1, 0, 0).unwrap().0,
            STATUS_INTEGER_DIVIDE_BY_ZERO
        );
        assert_eq!(
            classify(libc::SIGFPE, FPE_INTOVF, 0, 0).unwrap().0,
            STATUS_INTEGER_OVERFLOW
        );
        assert_eq!(
            classify(libc::SIGTRAP, SI_KERNEL, 0, 0),
            Some((STATUS_BREAKPOINT, [0; 2], 0, 1))
        );
        assert_eq!(
            classify(libc::SIGTRAP, 2, 0, 0),
            None,
            "single-step is not an exception"
        );
    }

    #[test]
    fn a_diverted_fault_keeps_the_stack_below_it() {
        // A fake guest stack: the words just below rsp are what the dispatch then writes over.
        let mut stack = vec![0u64; 0x800];
        let rsp = (stack.as_mut_ptr() as u64 + 0x3000) & !15;
        for k in 1..=BELOW_WORDS as u64 {
            unsafe { ((rsp - 8 * k) as *mut u64).write(0x5a5a_0000 + k) };
        }
        let mut uc: libc::ucontext_t = unsafe { std::mem::zeroed() };
        uc.uc_mcontext.gregs[libc::REG_RSP as usize] = rsp as i64;
        uc.uc_mcontext.gregs[libc::REG_RIP as usize] = 0x1234;
        assert!(unsafe { divert_to_dispatch(&mut uc, STATUS_ACCESS_VIOLATION, [1, 0x50], 2, 0) });
        let (at, words) = BELOW.with(|b| unsafe { *b.get() });
        assert_eq!(at, rsp);
        assert_eq!(words[BELOW_WORDS - 1], 0x5a5a_0001, "the word just below rsp");
        assert_eq!(words[0], 0x5a5a_0000 + BELOW_WORDS as u64);
        // Below the red zone the dispatch writes its context and record; the copy keeps the old words.
        assert_ne!(unsafe { ((rsp - 0x200) as *const u64).read() }, 0x5a5a_0040, "the dispatch wrote over it");
        assert_eq!(words[BELOW_WORDS - 0x40], 0x5a5a_0040);
        let name = code_name(libc::getpid as *const () as u64).expect("libc is named");
        assert!(name.contains("libc"), "{name}");
        assert_eq!(code_name(0x50), None);
        drop(stack);
    }

    #[test]
    fn only_guest_code_is_dispatched() {
        let (_g, b) = code();
        let b = b as u64;
        assert!(dispatchable(b + 0x1000));
        assert!(!dispatchable(
            signals_map_to_windows_codes as *const () as u64
        ));
        assert!(!dispatchable(0));
    }
}
