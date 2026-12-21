//! The vkx memory manager (`vkx.h` 0.2/0.3): the shared port's `host::mem` whole, owning the
//! title's `xmem.dll` imports and `D3D12ConfigureVirtualMemoryX` once [`start`]ed. kernel32's
//! `VirtualFree`, `VirtualProtect` and `VirtualQuery` forward to it for its addresses (nativ64's
//! `foreign-memory` feature). Starting it is what selects the vkx backend: from then on
//! [`lookup`] answers the graphics modules too. Nothing here is used unless the runner starts it.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::HostCallbacks;

#[repr(C)]
struct MemConfig {
    struct_size: u32,
    title_budget: *const c_char,
    trace_vm: u32,
}

/// `VkxMemStats` of `vkx.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    struct_size: u32,
    pub regions: u64,
    /// 64 KiB frames, physical and committed.
    pub frames_in_use: u64,
    pub title_used_bytes: u64,
    pub title_budget_bytes: u64,
    pub mmap_calls: u64,
    pub mprotect_calls: u64,
    pub punch_calls: u64,
}

const NOT_OURS: i32 = 0;
const OK: i32 = 1;

unsafe extern "C" {
    fn vkx_mem_start(config: *const MemConfig) -> i32;
    fn vkx_mem_started() -> i32;
    fn vkx_lookup_export(dll: *const c_char, name: *const c_char) -> *mut c_void;
    fn vkx_mem_set_allocation_hooks(table: *const c_void);
    fn vkx_mem_owns(address: u64) -> i32;
    fn vkx_mem_virtual_free(address: u64, size: u64, free_type: u32) -> i32;
    fn vkx_mem_virtual_protect(address: u64, size: u64, new_protect: u32, old: *mut u32) -> i32;
    fn vkx_mem_stats(out: *mut Stats) -> i32;
    fn vkx_mem_frame_at(address: u64) -> u64;
    fn vkx_mem_virtual_query(address: u64, out: *mut Query) -> i32;
}

/// `VkxMemQuery` of `vkx.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Query {
    base_address: u64,
    allocation_base: u64,
    allocation_protect: u32,
    partition_id: u16,
    reserved0: u16,
    region_size: u64,
    state: u32,
    protect: u32,
    kind: u32,
    reserved1: u32,
    xmem_flags: u64,
}

/// How [`start`] sets the manager up.
#[derive(Clone, Debug)]
pub struct Config {
    /// "auto" (from host RAM), "stock" (13.5 GiB) or a whole number of MiB.
    pub title_budget: String,
    /// Log VM calls of 1 ms or more instead of 50 ms.
    pub trace_vm: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            title_budget: "auto".into(),
            trace_vm: false,
        }
    }
}

unsafe extern "C" fn set_last_error(code: u32) {
    nativ64::api_ms_win_core_errorhandling::set_last_error(code);
}

unsafe extern "C" fn log_line(line: *const c_char) {
    if !line.is_null() {
        // SAFETY: the library passes a NUL-terminated line.
        eprintln!("vkx: {}", unsafe { CStr::from_ptr(line) }.to_string_lossy());
    }
}

/// The callbacks nativ64 gives the library. adopt_thread comes with the device (phase 3).
static CALLBACKS: HostCallbacks = HostCallbacks {
    struct_size: size_of::<HostCallbacks>() as u32,
    set_last_error: Some(set_last_error),
    log_line: Some(log_line),
    adopt_thread: Some(adopt_thread),
    describe_address: None,
    load_module: Some(load_module),
    init_module: Some(init_module),
    module_export: Some(module_export),
};

/// nativ64's PE loader for a library vkx loads while the title runs (the loader's `module`):
/// map and bind (each import offered to the resolver first), initialise, find an export.
#[derive(Clone, Copy)]
pub struct ModuleLoader {
    /// Maps the file after the check (shown the bytes it maps) accepts them.
    pub load: fn(
        &std::path::Path,
        &dyn Fn(&[u8]) -> Result<(), String>,
        Box<dyn Fn(&str, &str) -> Option<u64> + Send + Sync>,
    ) -> Result<(u64, usize), String>,
    pub init: fn(u64) -> Result<(), String>,
    pub export: fn(u64, &str) -> Option<u64>,
}

static MODULES: std::sync::OnceLock<ModuleLoader> = std::sync::OnceLock::new();

/// Gives the library nativ64's PE loader for the DLLs it loads itself (DLSS-NR).
pub fn set_module_loader(loader: ModuleLoader) {
    let _ = MODULES.set(loader);
}

fn write_why(why: *mut c_char, len: usize, text: &str) {
    if why.is_null() || len == 0 {
        return;
    }
    let n = text.len().min(len - 1);
    // SAFETY: the library passes a buffer of `len` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(text.as_ptr(), why.cast::<u8>(), n);
        *why.add(n) = 0;
    }
}

type Resolver = unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char) -> u64;

unsafe extern "C" fn load_module(
    path: *const c_char,
    resolve: Option<Resolver>,
    ctx: *mut c_void,
    image_size: *mut u64,
    why: *mut c_char,
    why_len: usize,
) -> u64 {
    let Some(l) = MODULES.get() else {
        write_why(why, why_len, "nativ64 gave no module loader");
        return 0;
    };
    if path.is_null() {
        write_why(why, why_len, "no path");
        return 0;
    }
    // SAFETY: a NUL-terminated path.
    let p = std::path::PathBuf::from(
        unsafe { CStr::from_ptr(path) }
            .to_string_lossy()
            .into_owned(),
    );
    // The resolver and its context live across the call (the library's); used only inside it.
    let ctx = ctx as usize;
    let resolver: Box<dyn Fn(&str, &str) -> Option<u64> + Send + Sync> = Box::new(move |m, n| {
        let f = resolve?;
        let (m, n) = (
            std::ffi::CString::new(m).ok()?,
            std::ffi::CString::new(n).ok()?,
        );
        // SAFETY: the library's resolver with its context, during its load_module call.
        let a = unsafe { f(ctx as *mut c_void, m.as_ptr(), n.as_ptr()) };
        (a != 0).then_some(a)
    });
    // Only a library on nativ64's list of known builds (crate::trust) is mapped.
    let check = |bytes: &[u8]| crate::trust::check(&p, bytes);
    match (l.load)(&p, &check, resolver) {
        Ok((base, size)) => {
            if !image_size.is_null() {
                // SAFETY: an out pointer.
                unsafe { *image_size = size as u64 };
            }
            base
        }
        Err(e) => {
            write_why(why, why_len, &e);
            0
        }
    }
}

unsafe extern "C" fn init_module(base: u64, why: *mut c_char, why_len: usize) -> i32 {
    let Some(l) = MODULES.get() else {
        write_why(why, why_len, "nativ64 gave no module loader");
        return -1;
    };
    match (l.init)(base) {
        Ok(()) => 0,
        Err(e) => {
            write_why(why, why_len, &e);
            -1
        }
    }
}

unsafe extern "C" fn module_export(base: u64, name: *const c_char) -> u64 {
    let (Some(l), false) = (MODULES.get(), name.is_null()) else {
        return 0;
    };
    // SAFETY: a NUL-terminated name.
    let n = unsafe { CStr::from_ptr(name) }.to_string_lossy();
    (l.export)(base, &n).unwrap_or(0)
}

/// Runs a closure on the calling thread with a TEB, static TLS and the thread notifications,
/// and takes them back after; false when it could not (the loader's `threads` hooks).
pub type Adopter = fn(&mut dyn FnMut()) -> bool;

static ADOPTER: std::sync::OnceLock<Adopter> = std::sync::OnceLock::new();

/// Gives the library the way to run title code from a thread of its own (`adopt_thread`).
/// Without it the library stops loudly when it would need one.
pub fn set_adopter(adopter: Adopter) {
    let _ = ADOPTER.set(adopter);
}

unsafe extern "C" fn adopt_thread(f: unsafe extern "C" fn(*mut c_void), ctx: *mut c_void) -> i32 {
    let Some(adopt) = ADOPTER.get() else {
        return -1;
    };
    // SAFETY: the library passes a function and the context it reads.
    if adopt(&mut || unsafe { f(ctx) }) {
        0
    } else {
        -1
    }
}

fn forward_free(address: usize, size: usize, kind: u32) -> Option<Result<(), ()>> {
    // SAFETY: plain values; the library checks the address.
    match unsafe { vkx_mem_virtual_free(address as u64, size as u64, kind) } {
        NOT_OURS => None,
        OK => Some(Ok(())),
        _ => Some(Err(())),
    }
}

fn forward_protect(address: usize, size: usize, protect: u32) -> Option<Result<u32, ()>> {
    let mut old = 0u32;
    // SAFETY: `old` is a valid out pointer; the library checks the address.
    match unsafe { vkx_mem_virtual_protect(address as u64, size as u64, protect, &mut old) } {
        NOT_OURS => None,
        OK => Some(Ok(old)),
        _ => Some(Err(())),
    }
}

fn forward_query(address: usize) -> Option<nativ64::api_ms_win_core_memory::Info> {
    let mut q = Query::default();
    // SAFETY: `q` is a `VkxMemQuery`; the library checks the address.
    if unsafe { vkx_mem_virtual_query(address as u64, &mut q) } != OK {
        return None;
    }
    Some(nativ64::api_ms_win_core_memory::Info {
        base: q.base_address as usize,
        allocation_base: q.allocation_base as usize,
        allocation_protect: q.allocation_protect,
        size: q.region_size as usize,
        state: q.state,
        protect: q.protect,
        kind: q.kind,
    })
}

static FORWARDS: nativ64::api_ms_win_core_memory::ForeignMemory =
    nativ64::api_ms_win_core_memory::ForeignMemory {
        free: forward_free,
        protect: forward_protect,
        query: forward_query,
    };

static STARTED: AtomicBool = AtomicBool::new(false);

/// Gives the library nativ64's callbacks, reserves the manager's windows (3.5-4 GiB,
/// 64 GiB-1 TiB, 1-2 TiB) and makes kernel32 forward to it. Call before anything maps memory
/// that could land in a window. A second call changes nothing.
pub fn start(config: &Config) -> Result<(), String> {
    crate::init(&CALLBACKS)?;
    let budget = CString::new(config.title_budget.as_str()).map_err(|e| e.to_string())?;
    let c = MemConfig {
        struct_size: size_of::<MemConfig>() as u32,
        title_budget: budget.as_ptr(),
        trace_vm: config.trace_vm as u32,
    };
    // SAFETY: `c` and the string it points at live across the call.
    match unsafe { vkx_mem_start(&c) } {
        0 => {}
        -1 => {
            return Err(format!(
                "vkx memory: title budget {:?} is not auto, stock or MiB",
                config.title_budget
            ));
        }
        e => return Err(format!("vkx memory: start failed ({e})")),
    }
    // A second start finds the forwards already set: that is the same table.
    nativ64::api_ms_win_core_memory::set_foreign_memory(&FORWARDS);
    STARTED.store(true, Ordering::Release);
    crate::note("memory");
    Ok(())
}

/// Whether [`start`] succeeded in this process.
pub fn started() -> bool {
    // SAFETY: no arguments.
    STARTED.load(Ordering::Acquire) && unsafe { vkx_mem_started() } != 0
}

/// The library's function for an import, as a nativ64 export, or `None` (before [`start`], or a
/// name it does not answer): `xmem.dll`, `d3d12_xs.dll` and `xg_xs.dll`. The entries are made
/// once per name and live for the process.
pub fn lookup(module: &str, name: &str) -> Option<&'static nativ64::Export> {
    if !started() {
        return None;
    }
    let module = nativ64::normalize_module(module);
    static MADE: Mutex<Option<HashMap<(String, String), &'static nativ64::Export>>> =
        Mutex::new(None);
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    let made = made.get_or_insert_with(HashMap::new);
    let key = (module.clone(), name.to_string());
    if let Some(e) = made.get(&key) {
        return Some(e);
    }
    let (dll, func) = (
        CString::new(module.as_str()).ok()?,
        CString::new(name).ok()?,
    );
    // SAFETY: two NUL-terminated strings.
    let addr = unsafe { vkx_lookup_export(dll.as_ptr(), func.as_ptr()) };
    if addr.is_null() {
        return None;
    }
    let export: &'static nativ64::Export = Box::leak(Box::new(nativ64::Export {
        module: Box::leak(module.into_boxed_str()),
        name: Box::leak(name.to_string().into_boxed_str()),
        addr: addr as *const (),
        status: nativ64::Status::Native,
    }));
    made.insert(key, export);
    Some(export)
}

/// The executable's `__XMemAllocationHooks__` (0 for none).
pub fn set_allocation_hooks(table: usize) {
    // SAFETY: the library stores the address; it reads the table only when XMemAlloc is called.
    unsafe { vkx_mem_set_allocation_hooks(table as *const c_void) }
}

/// Whether `address` is the manager's memory.
pub fn owns(address: usize) -> bool {
    // SAFETY: a plain value.
    unsafe { vkx_mem_owns(address as u64) != 0 }
}

/// The manager's counters, or `None` before [`start`].
pub fn stats() -> Option<Stats> {
    let mut s = Stats {
        struct_size: size_of::<Stats>() as u32,
        ..Stats::default()
    };
    // SAFETY: `s` is a `VkxMemStats` with its size set.
    (unsafe { vkx_mem_stats(&mut s) } == 0).then_some(s)
}

/// The frame mapped at the 64 KiB page holding `address`, or 0.
pub fn frame_at(address: usize) -> u64 {
    // SAFETY: a plain value.
    unsafe { vkx_mem_frame_at(address as u64) }
}

#[cfg(test)]
mod tests {
    use super::*;

    type VirtualAlloc = unsafe extern "win64" fn(usize, u64, u32, u64, u32) -> *mut u8;
    type AllocPhys = unsafe extern "win64" fn(u64, *mut u64, *mut u64) -> i32;
    type MapPhys = unsafe extern "win64" fn(*mut u8, u64, *const u64) -> *mut u8;
    type FreePhys = unsafe extern "win64" fn(u64, *const u64) -> i32;
    type Alloc = unsafe extern "win64" fn(u64, u64) -> *mut u8;
    type Free = unsafe extern "win64" fn(*mut u8, u64);
    type Win32Free = unsafe extern "win64" fn(usize, usize, u32) -> i32;
    type Win32Protect = unsafe extern "win64" fn(usize, usize, u32, *mut u32) -> i32;
    type GetLastError = unsafe extern "win64" fn() -> u32;

    const PAGE: usize = 0x10000;

    /// Holds the crate's test lock (another test may shut the callbacks down) with the manager started.
    fn started_for_test() -> std::sync::MutexGuard<'static, ()> {
        let guard = crate::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        start(&Config {
            title_budget: "stock".into(),
            trace_vm: false,
        })
        .unwrap();
        guard
    }

    /// The function an import of the title binds to, as the loader would find it.
    fn import<T: Copy>(module: &str, name: &str) -> T {
        let e = lookup(module, name)
            .or_else(|| nativ64::lookup(module, name))
            .unwrap();
        assert_eq!(size_of::<T>(), size_of::<usize>());
        // SAFETY: `T` is the import's function pointer type; same size checked above.
        unsafe { std::mem::transmute_copy(&(e.addr as usize)) }
    }

    #[test]
    fn answers_xmem_and_configure_virtual_memory_after_start() {
        let _lock = started_for_test();
        for name in [
            "XMemAlloc",
            "XMemAllocDefault",
            "XMemAllocatePhysicalPages",
            "XMemFree",
            "XMemFreeDefault",
            "XMemFreePhysicalPages",
            "XMemGetWorkingSetStatistics",
            "XMemIsToolsMemAvailable",
            "XMemMapPhysicalPages",
            "XMemMapPhysicalPagesScatter",
            "XMemTransferMemory",
            "XMemVirtualAlloc",
            "XMemVirtualQuery",
        ] {
            let e = lookup("XMEM.dll", name).unwrap_or_else(|| panic!("{name}"));
            assert_eq!((e.module, e.name), ("xmem", name));
            assert!(
                std::ptr::eq(e, lookup("xmem", name).unwrap()),
                "one entry per name"
            );
            assert!(!std::ptr::eq(
                e.addr,
                nativ64::lookup("xmem.dll", name).map_or(std::ptr::null(), |n| n.addr)
            ));
        }
        assert!(lookup("d3d12_xs.dll", "D3D12ConfigureVirtualMemoryX").is_some());
        assert!(lookup("d3d12_xs.dll", "D3D12XboxCreateDevice").is_some());
        assert!(lookup("xg_xs.dll", "XGCreateTextureComputer").is_some());
        assert!(lookup("kernel32.dll", "VirtualFree").is_none());
        assert_eq!(stats().unwrap().title_budget_bytes, 0x3_6000_0000);
    }

    #[test]
    fn kernel32_forwards_free_and_protect_for_the_managers_memory() {
        let _lock = started_for_test();
        let valloc: VirtualAlloc = import("xmem.dll", "XMemVirtualAlloc");
        let vfree: Win32Free = import("kernel32.dll", "VirtualFree");
        let vprotect: Win32Protect = import("kernel32.dll", "VirtualProtect");
        let last_error: GetLastError = import("kernel32.dll", "GetLastError");
        // SAFETY: the boot heap's arguments; the block is ours until released below.
        let block = unsafe { valloc(0, 0x40_0000, 0x2040_3000, 0x181, 0x4) };
        assert!(!block.is_null() && owns(block as usize));
        assert!(
            (0x100_0000_0000..0x200_0000_0000).contains(&(block as usize)),
            "CPU window"
        );
        let mut old = 0u32;
        // SAFETY: protections of our own block, through kernel32 as the title calls them.
        unsafe {
            block.write(7);
            assert_eq!(vprotect(block as usize, PAGE, 0x02, &mut old), 1);
            assert_eq!(old, 0x4);
            assert_eq!(vprotect(block as usize, PAGE, 0x04, &mut old), 1);
            assert_eq!(old, 0x2);
            block.add(8).write(9);
            assert_eq!((block.read(), block.add(8).read()), (7, 9));
            assert_eq!(vfree(block as usize, 0, 0x8000), 1);
            assert_eq!(vfree(block as usize, 0, 0x8000), 0, "released already");
            assert_ne!(last_error(), 0);
        }
        assert!(!owns(block as usize) || frame_at(block as usize) == 0);
    }

    #[test]
    fn kernel32_virtual_query_answers_for_the_managers_memory() {
        let _lock = started_for_test();
        let valloc: VirtualAlloc = import("xmem.dll", "XMemVirtualAlloc");
        let vquery: unsafe extern "win64" fn(usize, *mut u8, usize) -> usize =
            import("kernel32.dll", "VirtualQuery");
        let vfree: Win32Free = import("kernel32.dll", "VirtualFree");
        let read = |addr: usize| {
            let mut b = [0u8; 48];
            // SAFETY: a 48-byte MEMORY_BASIC_INFORMATION buffer.
            assert_eq!(unsafe { vquery(addr, b.as_mut_ptr(), b.len()) }, 48);
            let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
            let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
            (
                u64_at(0),
                u64_at(8),
                u64_at(24),
                u32_at(32),
                u32_at(36),
                u32_at(40),
            )
        };
        // SAFETY: a CPU-only committed block (the boot heap's arguments), released below.
        let block = unsafe { valloc(0, 4 * PAGE as u64, 0x2040_3000, 0x181, 0x4) } as usize;
        assert!(owns(block));
        // (base, allocation base, size, state, protect, type)
        assert_eq!(
            read(block + PAGE + 3),
            (
                (block + PAGE) as u64,
                block as u64,
                3 * PAGE as u64,
                0x1000,
                0x4,
                0x20000
            )
        );
        // The same answer through nativ64's own query, which host code uses.
        let i = nativ64::api_ms_win_core_memory::query(block).unwrap();
        assert_eq!(
            (i.base, i.allocation_base, i.size, i.state),
            (block, block, 4 * PAGE, 0x1000)
        );
        // query_until keeps its limit.
        let i = nativ64::api_ms_win_core_memory::query_until(block, block + PAGE).unwrap();
        assert_eq!(i.size, PAGE);
        // SAFETY: our own block.
        assert_eq!(unsafe { vfree(block, 0, 0x8000) }, 1);
        assert_eq!(read(block).3, 0x10000, "free after the release");
        // Memory that is not the manager's is answered by nativ64 as before.
        let heap = Box::new([0u8; 64]);
        assert!(!owns(heap.as_ptr() as usize));
        assert_eq!(read(heap.as_ptr() as usize).3, 0x1000);
    }

    #[test]
    fn kernel32_keeps_its_own_memory() {
        let _lock = started_for_test();
        let valloc: unsafe extern "win64" fn(usize, usize, u32, u32) -> usize =
            import("kernel32.dll", "VirtualAlloc");
        let vfree: Win32Free = import("kernel32.dll", "VirtualFree");
        let vprotect: Win32Protect = import("kernel32.dll", "VirtualProtect");
        // SAFETY: a plain reserve+commit through nativ64's own VirtualAlloc.
        let mine = unsafe { valloc(0, PAGE, 0x3000, 0x4) };
        assert_ne!(mine, 0);
        assert!(!owns(mine));
        let mut old = 0;
        // SAFETY: our own page.
        unsafe {
            assert_eq!(vprotect(mine, PAGE, 0x2, &mut old), 1);
            assert_eq!(old, 0x4);
            assert_eq!(vfree(mine, 0, 0x8000), 1);
        }
    }

    #[test]
    fn physical_pages_at_two_addresses() {
        let _lock = started_for_test();
        let valloc: VirtualAlloc = import("xmem.dll", "XMemVirtualAlloc");
        let alloc_phys: AllocPhys = import("xmem.dll", "XMemAllocatePhysicalPages");
        let map: MapPhys = import("xmem.dll", "XMemMapPhysicalPages");
        let free_phys: FreePhys = import("xmem.dll", "XMemFreePhysicalPages");
        let vfree: Win32Free = import("kernel32.dll", "VirtualFree");
        let mut frames = [0u64; 2];
        let mut n = 2u64;
        // SAFETY: the shared pool's arguments; every region and frame is released below.
        unsafe {
            let a = valloc(0, 2 * PAGE as u64, 0x2040_2000, 0x21, 0x4);
            let b = valloc(0, 2 * PAGE as u64, 0x2040_2000, 0x21, 0x4);
            assert!(!a.is_null() && !b.is_null() && a != b);
            assert_ne!(alloc_phys(0x180, &mut n, frames.as_mut_ptr()), 0);
            assert_eq!(n, 2);
            assert!(frames.iter().all(|f| *f != 0 && f & 0xf == 0));
            assert_eq!(map(a, 2, frames.as_ptr()), a);
            assert_eq!(map(b, 2, frames.as_ptr()), b);
            a.add(PAGE + 5).write(0x42);
            assert_eq!(b.add(PAGE + 5).read(), 0x42);
            assert_eq!(
                (frame_at(a as usize + PAGE), frame_at(b as usize + PAGE)),
                (frames[1], frames[1])
            );
            assert_eq!(map(a, 2, std::ptr::null()), a);
            assert_eq!(map(b, 2, std::ptr::null()), b);
            assert_ne!(free_phys(2, frames.as_ptr()), 0);
            assert_eq!(vfree(a as usize, 0, 0x8000), 1);
            assert_eq!(vfree(b as usize, 0, 0x8000), 1);
        }
    }

    #[test]
    fn xmemalloc_without_title_hooks_uses_the_default_allocator() {
        let _lock = started_for_test();
        let alloc: Alloc = import("xmem.dll", "XMemAlloc");
        let free: Free = import("xmem.dll", "XMemFree");
        // SAFETY: a small default allocation, freed right after.
        unsafe {
            let p = alloc(0x100, 0);
            assert!(!p.is_null() && owns(p as usize));
            p.write_bytes(0xab, 0x100);
            free(p, 0);
        }
    }
}
