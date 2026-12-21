//! Process-wide facts the base registers: the main module (the image the base mapped).
//!
//! nativ64 does not load PE images, so the base tells it where the main image is and what its
//! path is. `GetModuleHandle(NULL)`, `GetModuleFileName(NULL, ...)` and the like read it here.

use std::sync::Mutex;

/// The main module as registered by the base.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MainModule {
    pub base: usize,
    pub path: String,
}

static MAIN_MODULE: Mutex<Option<MainModule>> = Mutex::new(None);

/// Registers the main image: its base address (the `HMODULE`) and its path (UTF-8). Call it
/// once after mapping, before running the entry point. A later call replaces the earlier one.
pub fn set_main_module(base: usize, path: &str) {
    *MAIN_MODULE.lock().unwrap_or_else(|e| e.into_inner()) = Some(MainModule {
        base,
        path: path.to_string(),
    });
}

/// The registered main module, if any.
pub fn main_module() -> Option<MainModule> {
    MAIN_MODULE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// How an export is asked for: by name or by ordinal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportRef<'a> {
    Name(&'a str),
    Ordinal(u16),
}

/// Looks an export up in a registered module; returns its address.
pub type ExportLookup = std::sync::Arc<dyn Fn(ExportRef<'_>) -> Option<usize> + Send + Sync>;

/// A guest DLL the base mapped and registered with [`register_module`].
#[derive(Clone)]
pub struct RegisteredModule {
    /// File name, lowercase (e.g. `msvcp140.dll`).
    pub name: String,
    pub path: String,
    pub base: usize,
    lookup: ExportLookup,
}

impl RegisteredModule {
    /// The address of an export of this module.
    pub fn export(&self, r: ExportRef<'_>) -> Option<usize> {
        (self.lookup)(r)
    }
}

static MODULES: Mutex<Vec<RegisteredModule>> = Mutex::new(Vec::new());

/// Registers a mapped guest DLL so that `GetModuleHandle*` returns `base` for `name` and
/// `GetProcAddress(base, ...)` resolves through `lookup`. A module registered again under the
/// same name replaces the earlier one.
pub fn register_module(name: &str, path: &str, base: usize, lookup: ExportLookup) {
    let name = name.to_ascii_lowercase();
    let mut v = MODULES.lock().unwrap_or_else(|e| e.into_inner());
    v.retain(|m| m.name != name);
    v.push(RegisteredModule {
        name,
        path: path.to_string(),
        base,
        lookup,
    });
}

/// Forgets every registered module (tests, or a base that unloads everything).
pub fn clear_modules() {
    MODULES.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

/// Only guest-visible images, never the Linux process's ELF dependencies.
pub fn guest_module_bases() -> Vec<usize> {
    let mut bases: Vec<_> = main_module().into_iter().map(|m| m.base).collect();
    let modules = MODULES.lock().unwrap_or_else(|e| e.into_inner());
    bases.extend(modules.iter().map(|m| m.base));
    bases
}

/// A registered module by file name (case-insensitive; `.dll` optional).
pub fn registered_module(name: &str) -> Option<RegisteredModule> {
    let want = name.to_ascii_lowercase();
    let strip = |s: &str| s.strip_suffix(".dll").unwrap_or(s).to_string();
    let want = strip(&want);
    MODULES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|m| strip(&m.name) == want)
        .cloned()
}

/// A registered module by base address.
pub fn registered_module_at(base: usize) -> Option<RegisteredModule> {
    MODULES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|m| m.base == base)
        .cloned()
}

static IMAGE_RANGES: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// Records that the image mapped at `base` spans `size` bytes (the main image and every guest
/// DLL), so that an address can be mapped back to its image ([`image_base_of`]). A range
/// registered again at the same base replaces the earlier one.
pub fn register_image_range(base: usize, size: usize) {
    let mut v = IMAGE_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    v.retain(|r| r.0 != base);
    v.push((base, size));
    drop(v);
    crate::seh::register_image_table(base, size);
}

/// Base of the registered image containing `addr`, if any.
pub fn image_base_of(addr: usize) -> Option<usize> {
    IMAGE_RANGES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|&&(b, s)| addr >= b && addr - b < s)
        .map(|r| r.0)
}

/// Hooks the base installs so that threads made by `CreateThread` / `_beginthreadex` get what
/// guest code needs on any thread (a TEB, static TLS, thread attach notifications).
#[derive(Clone, Copy)]
pub struct ThreadHooks {
    /// Runs on the new thread before the start routine; returns an opaque guard.
    pub attach: fn() -> *mut std::ffi::c_void,
    /// Runs on the same thread after the start routine returned or the thread ended itself
    /// (`_endthreadex`), with the guard `attach` returned.
    pub detach: fn(*mut std::ffi::c_void),
}

static THREAD_HOOKS: Mutex<Option<ThreadHooks>> = Mutex::new(None);

/// Installs the thread hooks (once, by the base, before guest threads are created). None set
/// means threads run the start routine as is. A later call replaces the earlier one.
pub fn set_thread_hooks(attach: fn() -> *mut std::ffi::c_void, detach: fn(*mut std::ffi::c_void)) {
    *THREAD_HOOKS.lock().unwrap_or_else(|e| e.into_inner()) = Some(ThreadHooks { attach, detach });
}

/// Removes the thread hooks (tests).
pub fn clear_thread_hooks() {
    *THREAD_HOOKS.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// The installed thread hooks, if any.
pub fn thread_hooks() -> Option<ThreadHooks> {
    *THREAD_HOOKS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Smallest stack a guest thread gets.
pub const MIN_THREAD_STACK: usize = 1 << 20;
/// `CreateThread` flag: the stack size is the reserve, not the initial commit.
pub const STACK_SIZE_PARAM_IS_A_RESERVATION: u32 = 0x10000;

static DEFAULT_STACK_RESERVE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Registers the main image's `SizeOfStackReserve`, the default stack of new threads.
pub fn set_default_stack_reserve(size: usize) {
    DEFAULT_STACK_RESERVE.store(size, std::sync::atomic::Ordering::Relaxed);
}

/// The stack reserve a new thread gets when `CreateThread` is given `stack` and `flags`: the
/// requested size when it is a reservation, otherwise (initial commit) the larger of the request
/// and the exe's default; never below [`MIN_THREAD_STACK`] and capped at 1 GiB.
pub fn thread_stack_size(stack: usize, flags: u32) -> usize {
    let default = DEFAULT_STACK_RESERVE.load(std::sync::atomic::Ordering::Relaxed);
    let size = if stack != 0 && flags & STACK_SIZE_PARAM_IS_A_RESERVATION != 0 {
        stack
    } else {
        stack.max(default)
    };
    size.clamp(MIN_THREAD_STACK, 1 << 30)
}

/// Starts a host thread that runs guest code: `f` gets what a `CreateThread` thread has around
/// its start routine. The stack is the exe's default reserve (`thread_stack_size(0, 0)`), the
/// thread hooks' `attach` runs before `f` (its own TEB at `gs`, static TLS, the thread attach
/// notifications), and after `f` (also when it unwinds) the thread's FLS callbacks run, then
/// `detach`. Without hooks (or when `attach` gives no guard) `f` runs as is.
///
/// Every thread nativ64 makes that may call into the title (a callback, a function pointer, a
/// COM method of a title object, a title allocator) goes through this or [`run_on_guest_pool`]:
/// a plain `std::thread::spawn` thread keeps the `gs` base of the thread that made it, so its
/// guest code would run on the creator's TEB, with the creator's stack bounds and TLS.
pub fn spawn_guest<F: FnOnce() + Send + 'static>(
    name: &str,
    f: F,
) -> std::io::Result<std::thread::JoinHandle<()>> {
    std::thread::Builder::new()
        .name(name.into())
        .stack_size(thread_stack_size(0, 0))
        .spawn(move || {
            let _attached = Attached::new();
            f();
        })
}

/// The guest view of the calling thread for as long as it lives: `detach` on drop.
struct Attached(Option<(ThreadHooks, *mut std::ffi::c_void)>);

impl Attached {
    fn new() -> Attached {
        Attached(thread_hooks().map(|h| (h, (h.attach)())))
    }
}

impl Drop for Attached {
    fn drop(&mut self) {
        // As a `CreateThread` thread ends: FLS callbacks, then the thread detach (which frees
        // the TEB the callbacks may still use).
        crate::api_ms_win_core_fibers::exit_thread();
        if let Some((h, guard)) = self.0.take() {
            (h.detach)(guard);
        }
    }
}

/// How long a worker of the guest pool waits for work before it ends.
const POOL_IDLE: std::time::Duration = std::time::Duration::from_secs(30);

type Job = Box<dyn FnOnce() + Send>;

/// Threads made by [`spawn_guest`] that run jobs, started as needed: a job never waits for
/// another to finish, since one may block until a later one has run (an async call's work
/// waiting on another call, say).
struct GuestPool {
    state: Mutex<PoolState>,
    wake: std::sync::Condvar,
    idle_timeout: std::time::Duration,
}

#[derive(Default)]
struct PoolState {
    jobs: std::collections::VecDeque<Job>,
    /// Workers waiting for a job that no submission has claimed yet.
    idle: usize,
    /// Claims of idle workers not yet taken up by one of them.
    claims: usize,
    workers: usize,
}

impl GuestPool {
    fn new(idle_timeout: std::time::Duration) -> std::sync::Arc<GuestPool> {
        std::sync::Arc::new(GuestPool {
            state: Mutex::default(),
            wake: std::sync::Condvar::new(),
            idle_timeout,
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, PoolState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Queues `job` and wakes an idle worker for it, or starts one when none is idle. Fails
    /// only when no thread could be started: the job then waits for a worker to be free (the
    /// next submission tries to start one again).
    fn submit(self: &std::sync::Arc<Self>, job: Job) -> std::io::Result<()> {
        let mut s = self.lock();
        s.jobs.push_back(job);
        if s.idle > 0 {
            s.idle -= 1;
            s.claims += 1;
            self.wake.notify_one();
            return Ok(());
        }
        s.workers += 1;
        drop(s);
        let pool = self.clone();
        match spawn_guest("nativ64 guest pool", move || pool.work()) {
            Ok(_) => Ok(()),
            Err(e) => {
                self.lock().workers -= 1;
                Err(e)
            }
        }
    }

    fn work(&self) {
        let mut s = self.lock();
        loop {
            if let Some(job) = s.jobs.pop_front() {
                drop(s);
                // A panic in host code ends the job, not the worker (the hook has printed it).
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                s = self.lock();
                continue;
            }
            s.idle += 1;
            loop {
                let (g, wait) = self
                    .wake
                    .wait_timeout(s, self.idle_timeout)
                    .unwrap_or_else(|e| e.into_inner());
                s = g;
                if s.claims > 0 {
                    // Claimed (by whichever submission: the counts are what matter).
                    s.claims -= 1;
                    break;
                }
                if wait.timed_out() {
                    s.idle -= 1;
                    if s.jobs.is_empty() {
                        s.workers -= 1;
                        return;
                    }
                    break;
                }
            }
        }
    }
}

static GUEST_POOL: Mutex<Option<std::sync::Arc<GuestPool>>> = Mutex::new(None);

fn guest_pool() -> std::sync::Arc<GuestPool> {
    GUEST_POOL.lock().unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(|| GuestPool::new(POOL_IDLE)).clone()
}

/// Start subsequent callbacks on workers attached to the new module set.
/// A worker's static TLS array and DLL notifications are fixed at attach time.
/// Already submitted jobs keep their pool alive and drain normally; its workers
/// retire on idle timeout. Never join a callback from DLL initialization.
pub fn guest_modules_changed() {
    *GUEST_POOL.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// Runs `f` on a worker thread of the process's guest pool (threads of [`spawn_guest`], kept
/// while busy and for a while after, so a burst of callbacks does not make a thread, a TEB and
/// a round of thread attach/detach notifications each). Never on the calling thread, and never
/// behind another job: a new worker starts when none is idle. An error means no worker could be
/// started; `f` then runs when one is free.
pub fn run_on_guest_pool<F: FnOnce() + Send + 'static>(f: F) -> std::io::Result<()> {
    guest_pool().submit(Box::new(f))
}

static NO_THREAD_CALLS: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// Records that the module at `base` called `DisableThreadLibraryCalls`.
pub fn disable_thread_calls(base: usize) {
    let mut v = NO_THREAD_CALLS.lock().unwrap_or_else(|e| e.into_inner());
    if !v.contains(&base) {
        v.push(base);
    }
}

/// Whether the module at `base` asked not to get `DLL_THREAD_ATTACH/DETACH` notifications.
pub fn thread_calls_disabled(base: usize) -> bool {
    NO_THREAD_CALLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&base)
}

#[cfg(test)]
mod thread_tests {
    use super::*;

    /// Taken by the tests that set the default stack reserve.
    static RESERVE: Mutex<()> = Mutex::new(());

    #[test]
    fn stack_size_rules() {
        let _reserve = RESERVE.lock().unwrap_or_else(|e| e.into_inner());
        set_default_stack_reserve(4 << 20);
        assert_eq!(thread_stack_size(0, 0), 4 << 20);
        assert_eq!(thread_stack_size(64 << 10, 0), 4 << 20);
        assert_eq!(thread_stack_size(8 << 20, 0), 8 << 20);
        assert_eq!(
            thread_stack_size(2 << 20, STACK_SIZE_PARAM_IS_A_RESERVATION),
            2 << 20
        );
        assert_eq!(
            thread_stack_size(4096, STACK_SIZE_PARAM_IS_A_RESERVATION),
            MIN_THREAD_STACK
        );
        assert_eq!(thread_stack_size(usize::MAX, 0), 1 << 30);
        set_default_stack_reserve(0);
        assert_eq!(thread_stack_size(0, 0), MIN_THREAD_STACK);
    }

    fn gettid() -> u32 {
        unsafe { libc::syscall(libc::SYS_gettid) as u32 }
    }

    /// Threads that went through the test hooks, by tid. Other tests' threads (`CreateThread`)
    /// may show up too once the hooks are set; the tests only look at their own.
    static ATTACHED: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    static DETACHED: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    fn attached(list: &Mutex<Vec<u32>>, tid: u32) -> bool {
        list.lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&tid)
    }
    fn test_attach() -> *mut std::ffi::c_void {
        let me = gettid();
        ATTACHED.lock().unwrap_or_else(|e| e.into_inner()).push(me);
        Box::into_raw(Box::new(me)).cast()
    }
    fn test_detach(guard: *mut std::ffi::c_void) {
        // SAFETY: made by `test_attach` on this thread.
        let tid = *unsafe { Box::from_raw(guard.cast::<u32>()) };
        assert_eq!(tid, gettid(), "detach runs on the attached thread");
        DETACHED.lock().unwrap_or_else(|e| e.into_inner()).push(tid);
    }

    /// The calling thread's stack size.
    fn stack_size() -> usize {
        unsafe {
            let mut attr: libc::pthread_attr_t = std::mem::zeroed();
            assert_eq!(libc::pthread_getattr_np(libc::pthread_self(), &mut attr), 0);
            let (mut addr, mut size) = (std::ptr::null_mut(), 0usize);
            libc::pthread_attr_getstack(&attr, &mut addr, &mut size);
            libc::pthread_attr_destroy(&mut attr);
            size
        }
    }

    #[test]
    fn guest_threads_attach_first_and_detach_last_with_the_exe_stack() {
        use crate::api_ms_win_core_fibers::{FlsAlloc, FlsFree, FlsSetValue};
        use std::sync::atomic::{AtomicBool, Ordering};
        static FLS_RAN_ATTACHED: AtomicBool = AtomicBool::new(false);
        unsafe extern "win64" fn fls_callback(tid: *mut std::ffi::c_void) {
            let tid = tid as usize as u32;
            FLS_RAN_ATTACHED.store(
                attached(&ATTACHED, tid) && !attached(&DETACHED, tid),
                Ordering::SeqCst,
            );
        }
        let _reserve = RESERVE.lock().unwrap_or_else(|e| e.into_inner());
        set_thread_hooks(test_attach, test_detach);
        set_default_stack_reserve(6 << 20);
        let fls = unsafe { FlsAlloc(fls_callback as *const () as usize) };
        let ran = spawn_guest("guest test", move || {
            let me = gettid();
            assert!(attached(&ATTACHED, me), "attach ran before f");
            assert!(!attached(&DETACHED, me));
            let size = stack_size();
            assert!(
                ((6 << 20) - (64 << 10)..=(6 << 20) + (64 << 10)).contains(&size),
                "stack {size:#x} is the exe's default reserve"
            );
            assert_eq!(unsafe { FlsSetValue(fls, me as usize as *mut _) }, 1);
        })
        .and_then(|h| h.join().map_err(|_| std::io::Error::other("panicked")));
        set_default_stack_reserve(0);
        ran.unwrap();
        assert!(
            FLS_RAN_ATTACHED.load(Ordering::SeqCst),
            "FLS callback ran before detach"
        );
        unsafe { FlsFree(fls) };
        // An unwinding `f` is detached too.
        let (tx, rx) = std::sync::mpsc::channel();
        let h = spawn_guest("guest test panic", move || {
            tx.send(gettid()).unwrap();
            panic!("expected by the test");
        })
        .unwrap();
        assert!(h.join().is_err());
        let tid = rx.recv().unwrap();
        assert!(attached(&ATTACHED, tid) && attached(&DETACHED, tid));
    }

    fn wait_until(what: impl Fn() -> bool) -> bool {
        let end = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while std::time::Instant::now() < end {
            if what() {
                return true;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        false
    }

    #[test]
    fn the_pool_grows_while_every_worker_is_busy() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        const N: usize = 12;
        let pool = GuestPool::new(std::time::Duration::from_secs(5));
        let arrived = Arc::new(AtomicUsize::new(0));
        let all_met = Arc::new(AtomicUsize::new(0));
        let me = gettid();
        let elsewhere = Arc::new(AtomicUsize::new(0));
        for _ in 0..N {
            let (arrived, all_met, elsewhere) =
                (arrived.clone(), all_met.clone(), elsewhere.clone());
            pool.submit(Box::new(move || {
                if gettid() != me {
                    elsewhere.fetch_add(1, Ordering::SeqCst);
                }
                // Each job waits for every other: only N threads at once get through.
                arrived.fetch_add(1, Ordering::SeqCst);
                if wait_until(|| arrived.load(Ordering::SeqCst) == N) {
                    all_met.fetch_add(1, Ordering::SeqCst);
                }
            }))
            .unwrap();
        }
        assert!(
            wait_until(|| all_met.load(Ordering::SeqCst) == N),
            "a job waited behind another"
        );
        assert_eq!(
            elsewhere.load(Ordering::SeqCst),
            N,
            "never on the submitting thread"
        );
        assert!(pool.lock().workers >= N);
    }

    #[test]
    fn pool_workers_are_reused_then_retire() {
        use std::sync::atomic::{AtomicU32, Ordering};
        use std::sync::Arc;
        let pool = GuestPool::new(std::time::Duration::from_millis(100));
        let tids: Arc<[AtomicU32; 2]> = Arc::new([AtomicU32::new(0), AtomicU32::new(0)]);
        for i in 0..2 {
            let t = tids.clone();
            pool.submit(Box::new(move || t[i].store(gettid(), Ordering::SeqCst)))
                .unwrap();
            assert!(wait_until(|| tids[i].load(Ordering::SeqCst) != 0));
            // Idle again before the next job, which it then takes.
            assert!(wait_until(|| pool.lock().idle == 1));
        }
        assert_eq!(
            tids[0].load(Ordering::SeqCst),
            tids[1].load(Ordering::SeqCst)
        );
        assert_eq!(pool.lock().workers, 1);
        assert!(
            wait_until(|| pool.lock().workers == 0),
            "the idle worker ended"
        );
        let s = pool.lock();
        assert_eq!((s.idle, s.claims, s.jobs.len()), (0, 0, 0));
    }

    #[test]
    fn disable_thread_calls_is_recorded() {
        assert!(!thread_calls_disabled(0xdead_0000));
        disable_thread_calls(0xdead_0000);
        disable_thread_calls(0xdead_0000);
        assert!(thread_calls_disabled(0xdead_0000));
    }
}
