//! The game runtime's task queues and async-call blocks (`XTaskQueue*`, `XAsync*`): the minimum
//! the user path needs, served as the task-queue provider's object from `QueryApiImpl`.
//!
//! What exists:
//! - Queues: a work port and a completion port, each in one of four modes (0 manual, dispatched by
//!   the title with `XTaskQueueDispatch`; 1 thread pool; 2 serialized; 3 immediate). Thread-pool
//!   and serialized ports run their callbacks on the process's guest pool
//!   ([`crate::process::run_on_guest_pool`]: threads with their own TEB, stack and TLS, never the
//!   submitting thread). A thread-pool task never waits behind another; a serialized port runs
//!   its tasks one at a time, in the order they were submitted. A delayed callback waits on one
//!   timer thread, which runs no guest code: once due, a pool worker puts it on its port and
//!   tells the monitors. A NULL queue handle is the process queue, a thread-pool queue made on
//!   first use. Handles are `Arc::into_raw`; duplicating and closing add and drop a reference.
//! - Async calls: `XAsyncBegin` files a call by the address of the title's block, its provider
//!   runs `Begin`, `DoWork`, `GetResult`, `Cancel` and `Cleanup`, and `XAsyncComplete` publishes
//!   the status and result size in the block's system area, wakes waiters and queues the block's
//!   completion callback on the completion port. `XAsyncGetResult` fetches the result from the
//!   provider and ends the call; a call that fails or has no result ends at completion.
//!   [`finished`] starts a call that is already over (what most host methods need); with
//!   `NATIV64_XASYNC_DEFER=1` such a call ([`begin_host`]) completes from the guest pool after
//!   the title's `...Async` call has returned, never inside it.
//!   `XAsyncRun` is a call whose provider schedules itself on the work port and completes with
//!   what the title's work callback returns (result size 0).
//! - Waiting: on the console a waiting `XAsyncGetStatus` returns only once the block's
//!   completion routine (if it has one) has returned. Ours returns as soon as the status is
//!   published, unless `NATIV64_XASYNC_WAIT_CALLBACK=1`: then each completion with a routine
//!   leaves a gate for its block until the routine has returned, and a waiter waits for the
//!   gates (except one whose routine runs on the waiting thread itself, which would never open).
//!
//! - Ports: `XTaskQueueGetPort` hands out a port (a reference we never take back) and a composite
//!   queue is made from a work port and a completion port.
//! - Monitors: `XTaskQueueRegisterMonitor` callbacks are told (context, queue, port) each time a
//!   callback lands on one of the queue's ports (a delayed one when its delay is over). They
//!   belong to the queue handle they were registered on, not to its ports.
//!
//! Not done (traps log the slot, with the function's name when known, and answer `E_NOTIMPL`):
//! termination, wait handles, thread time-sensitivity, slots 8, 28 and 30. No Wine oracle exists.
//! The slot order is that of the public GDK header as read through another loader's table.
#![allow(clippy::not_unsafe_ptr_arg_deref, non_snake_case)]

use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use crate::com::Guid;
use crate::xgame::FirstUse;
use crate::xgameruntime::{new_object, slot_trap, table, Table, AREA_QUEUE, S_OK};

pub type HRESULT = i32;
pub const E_PENDING: HRESULT = 0x8000_000Au32 as i32;
pub const E_ABORT: HRESULT = 0x8000_4004u32 as i32;
pub const E_INVALIDARG: HRESULT = 0x8007_0057u32 as i32;
pub const E_NOT_SUFFICIENT_BUFFER: HRESULT = 0x8007_007Au32 as i32;
pub const E_ILLEGAL_METHOD_CALL: HRESULT = 0x8000_000Eu32 as i32;
pub const E_UNEXPECTED: HRESULT = 0x8000_FFFFu32 as i32;

/// The task-queue provider; it is also the interface id titles ask for.
pub const PROVIDER: Guid = Guid::new(
    0x073b_7dcb,
    0x1fcf,
    0x4030,
    [0x94, 0xbe, 0xe3, 0xc9, 0xeb, 0x62, 0x34, 0x28],
);
static IIDS: [Guid; 1] = [PROVIDER];

const WORK: u32 = 0;
const COMPLETION: u32 = 1;

/// Callback of a queued task: (context, canceled).
type Callback = extern "win64" fn(*mut c_void, bool);
/// Completion routine of an async block.
type Routine = extern "win64" fn(*mut AsyncBlock);
/// An async provider: (operation, data).
pub type Provider = extern "win64" fn(u32, *const ProviderData) -> HRESULT;
/// The work of an `XAsyncRun` call; what it returns is the call's result.
pub type Work = extern "win64" fn(*mut AsyncBlock) -> HRESULT;
/// A queue monitor: (context, queue, port) after a callback was put on the port.
pub type MonitorCallback = extern "win64" fn(*mut c_void, *const Queue, u32);

pub const OP_BEGIN: u32 = 0;
pub const OP_DO_WORK: u32 = 1;
pub const OP_GET_RESULT: u32 = 2;
pub const OP_CANCEL: u32 = 3;
pub const OP_CLEANUP: u32 = 4;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether a switch value turns it on (`1`).
fn switch_on(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// `NATIV64_XASYNC_WAIT_CALLBACK=1`: a waiting `XAsyncGetStatus` also waits for the block's
/// completion routine to return (read once). Decided per call when it begins, on the thread
/// that begins it.
fn wait_callback_on() -> bool {
    #[cfg(test)]
    if let Some(on) = tests::WAIT_CALLBACK.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = switch_on(
            std::env::var("NATIV64_XASYNC_WAIT_CALLBACK")
                .ok()
                .as_deref(),
        );
        if on {
            eprintln!(
                "nativ64: NATIV64_XASYNC_WAIT_CALLBACK=1: a waiting XAsyncGetStatus returns only \
                 after the block's completion routine has returned"
            );
        }
        on
    })
}

/// `NATIV64_XASYNC_DEFER=1`: how long a host call's completion is held after the call has
/// returned (`NATIV64_XASYNC_DEFER_US`, microseconds, default 1000); None when off (read once).
fn defer_hold() -> Option<Duration> {
    #[cfg(test)]
    if let Some(hold) = tests::DEFER.get() {
        return hold;
    }
    static HOLD: OnceLock<Option<Duration>> = OnceLock::new();
    *HOLD.get_or_init(|| {
        if !switch_on(std::env::var("NATIV64_XASYNC_DEFER").ok().as_deref()) {
            return None;
        }
        let us = std::env::var("NATIV64_XASYNC_DEFER_US")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(1000);
        eprintln!(
            "nativ64: NATIV64_XASYNC_DEFER=1: a host async call completes from the guest pool \
             {us} us after the call that started it has returned, never inside it"
        );
        Some(Duration::from_micros(us))
    })
}

thread_local! {
    /// The block a host call is beginning on this thread (`NATIV64_XASYNC_DEFER=1`); 0: none.
    static BEGINNING: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// What its provider completed it with meanwhile, held for the guest pool.
    static HELD: std::cell::Cell<Option<(HRESULT, usize)>> = const { std::cell::Cell::new(None) };
}

/// The calling thread's kernel id.
fn thread_id() -> u64 {
    // SAFETY: gettid takes no arguments and cannot fail.
    unsafe { libc::syscall(libc::SYS_gettid) as u64 }
}

/// True for the 1st, 2nd, 4th, 8th, ... event of a counter: when a counted line is printed.
fn worth_a_line(n: u64) -> bool {
    n.is_power_of_two()
}

/// A completion routine queued or running for a block (`NATIV64_XASYNC_WAIT_CALLBACK=1`); it
/// opens once the routine has returned.
struct Gate {
    /// The thread running the routine; 0 until it starts.
    thread: AtomicU64,
    open: Mutex<bool>,
    opened: Condvar,
}

/// Gates by block address: more than one when a routine starts a new call on its own block.
static GATES: Mutex<Option<HashMap<usize, Vec<Arc<Gate>>>>> = Mutex::new(None);
/// A gate was ever filed: until then a waiter does not look at the table.
static ANY_GATE: AtomicBool = AtomicBool::new(false);

impl Gate {
    /// A closed gate for `block`, filed before the completion is published.
    fn file(block: usize) -> Arc<Gate> {
        let gate = Arc::new(Gate {
            thread: AtomicU64::new(0),
            open: Mutex::new(false),
            opened: Condvar::new(),
        });
        ANY_GATE.store(true, Ordering::Release);
        lock(&GATES)
            .get_or_insert_with(HashMap::new)
            .entry(block)
            .or_default()
            .push(gate.clone());
        gate
    }

    /// Takes the gate out of the table and wakes its waiters.
    fn open(self: &Arc<Self>, block: usize) {
        if let Some(gates) = lock(&GATES).as_mut() {
            if let Some(list) = gates.get_mut(&block) {
                list.retain(|g| !Arc::ptr_eq(g, self));
                if list.is_empty() {
                    gates.remove(&block);
                }
            }
        }
        *lock(&self.open) = true;
        self.opened.notify_all();
    }
}

/// Waits until the completion routines filed for `block` have returned; true if it waited for
/// one. A routine running on this very thread is not waited for (it called us).
fn wait_for_routines(block: usize) -> bool {
    let gates: Vec<Arc<Gate>> = lock(&GATES)
        .as_ref()
        .and_then(|g| g.get(&block).cloned())
        .unwrap_or_default();
    let me = thread_id();
    let mut waited = false;
    for gate in gates {
        if gate.thread.load(Ordering::Acquire) == me {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                eprintln!(
                    "nativ64: XAsyncGetStatus waited on a block from inside its own completion \
                     routine: not waiting for that routine (it would never return)"
                );
            }
            continue;
        }
        let open = lock(&gate.open);
        waited |= !*open;
        drop(gate.opened.wait_while(open, |o| !*o));
    }
    waited
}

/// A gated completion routine's task context.
struct Gated {
    block: usize,
    routine: Routine,
    gate: Arc<Gate>,
}

/// Runs a block's completion routine, then opens its gate.
extern "win64" fn complete_gated(context: *mut c_void, _canceled: bool) {
    // SAFETY: boxed in `XAsyncComplete`; a task runs once.
    let g = unsafe { Box::from_raw(context.cast::<Gated>()) };
    g.gate.thread.store(thread_id(), Ordering::Release);
    (g.routine)(g.block as *mut AsyncBlock);
    g.gate.open(g.block);
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Manual,
    ThreadPool,
    Serialized,
    Immediate,
}

impl Mode {
    fn from_raw(raw: u32) -> Option<Mode> {
        [
            Mode::Manual,
            Mode::ThreadPool,
            Mode::Serialized,
            Mode::Immediate,
        ]
        .get(raw as usize)
        .copied()
    }
}

/// A title callback and its context, as addresses so tasks cross threads.
#[derive(Clone, Copy)]
struct Task {
    context: usize,
    callback: usize,
}

impl Task {
    fn new(context: *mut c_void, callback: Callback) -> Task {
        Task {
            context: context as usize,
            callback: callback as usize,
        }
    }
    fn run(self, canceled: bool) {
        // SAFETY: built from a `Callback` in `new`.
        let callback: Callback = unsafe { std::mem::transmute(self.callback) };
        callback(self.context as *mut c_void, canceled);
    }
}

pub struct Port {
    mode: Mode,
    /// Tasks waiting: those of a manual port, or of a serialized one.
    tasks: Mutex<Pending>,
    ready: Condvar,
}

#[derive(Default)]
struct Pending {
    tasks: VecDeque<Task>,
    /// A pool worker is running this serialized port's tasks.
    draining: bool,
}

/// Hands `job` to the guest pool; a failure (no thread could be started) leaves it queued there
/// until a worker is free.
fn on_pool(job: impl FnOnce() + Send + 'static) {
    if let Err(e) = crate::process::run_on_guest_pool(job) {
        eprintln!("nativ64: task queue: no new pool thread ({e}); the callback waits for one");
    }
}

impl Port {
    fn new(mode: Mode) -> Arc<Port> {
        Arc::new(Port {
            mode,
            tasks: Mutex::default(),
            ready: Condvar::new(),
        })
    }

    fn submit(self: &Arc<Self>, task: Task) {
        match self.mode {
            Mode::Immediate => task.run(false),
            Mode::ThreadPool => on_pool(move || task.run(false)),
            Mode::Serialized => {
                let start = {
                    let mut p = lock(&self.tasks);
                    p.tasks.push_back(task);
                    !std::mem::replace(&mut p.draining, true)
                };
                if start {
                    let port = self.clone();
                    on_pool(move || port.drain());
                }
            }
            Mode::Manual => {
                lock(&self.tasks).tasks.push_back(task);
                self.ready.notify_one();
            }
        }
    }

    /// Runs a serialized port's tasks in order until none is left.
    fn drain(&self) {
        loop {
            let task = {
                let mut p = lock(&self.tasks);
                match p.tasks.pop_front() {
                    Some(t) => t,
                    None => {
                        p.draining = false;
                        return;
                    }
                }
            };
            task.run(false);
        }
    }

    /// Runs one queued task of a manual port, waiting up to `timeout_ms`; true if one ran.
    fn dispatch(&self, timeout_ms: u32) -> bool {
        if self.mode != Mode::Manual {
            return false;
        }
        let tasks = lock(&self.tasks);
        let wait = |p: &mut Pending| p.tasks.is_empty();
        let mut tasks = if timeout_ms == u32::MAX {
            self.ready
                .wait_while(tasks, wait)
                .unwrap_or_else(|e| e.into_inner())
        } else {
            self.ready
                .wait_timeout_while(tasks, Duration::from_millis(timeout_ms.into()), wait)
                .unwrap_or_else(|e| e.into_inner())
                .0
        };
        let task = tasks.tasks.pop_front();
        drop(tasks);
        match task {
            Some(task) => {
                task.run(false);
                true
            }
            None => false,
        }
    }
}

/// A task queue; a handle is `Arc::into_raw` of it.
pub struct Queue {
    ports: [Arc<Port>; 2],
    monitors: Mutex<Vec<Monitor>>,
}

/// A registered monitor; the callback as an address so the list crosses threads.
#[derive(Clone, Copy)]
struct Monitor {
    token: u64,
    context: usize,
    callback: usize,
}

impl Queue {
    fn new(work: Mode, completion: Mode) -> Arc<Queue> {
        Queue::of([Port::new(work), Port::new(completion)])
    }

    fn of(ports: [Arc<Port>; 2]) -> Arc<Queue> {
        Arc::new(Queue {
            ports,
            monitors: Mutex::default(),
        })
    }

    fn submit(self: &Arc<Self>, port: u32, delay_ms: u32, task: Task) -> HRESULT {
        if port as usize >= self.ports.len() {
            return E_INVALIDARG;
        }
        if delay_ms == 0 {
            self.deliver(port, task);
        } else {
            let queue = self.clone();
            timers().add(
                Instant::now() + Duration::from_millis(delay_ms.into()),
                Box::new(move || on_pool(move || queue.deliver(port, task))),
            );
        }
        S_OK
    }

    /// Puts `task` on `port` (checked), then tells the monitors.
    fn deliver(self: &Arc<Self>, port: u32, task: Task) {
        self.ports[port as usize].submit(task);
        // Copied out: a monitor may register or unregister one.
        let monitors = lock(&self.monitors).clone();
        for m in monitors {
            // SAFETY: stored from a `MonitorCallback` in `XTaskQueueRegisterMonitor`.
            let callback: MonitorCallback = unsafe { std::mem::transmute(m.callback) };
            callback(m.context as *mut c_void, Arc::as_ptr(self), port);
        }
    }
}

/// Delayed callbacks: one host thread that waits for the next one due and hands it on. It runs
/// no guest code itself (what it hands on goes to the guest pool), so it needs no TEB.
struct Timers {
    due: Mutex<BinaryHeap<Due>>,
    changed: Condvar,
    /// The thread could not be started: each delayed callback then waits on a pool worker.
    alone: AtomicBool,
}

struct Due {
    at: Instant,
    seq: u64,
    then: Box<dyn FnOnce() + Send>,
}

impl PartialEq for Due {
    fn eq(&self, o: &Due) -> bool {
        (self.at, self.seq) == (o.at, o.seq)
    }
}
impl Eq for Due {}
impl PartialOrd for Due {
    fn partial_cmp(&self, o: &Due) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Due {
    /// Reversed: the max-heap's top is the earliest (then the first submitted).
    fn cmp(&self, o: &Due) -> std::cmp::Ordering {
        (o.at, o.seq).cmp(&(self.at, self.seq))
    }
}

fn timers() -> &'static Timers {
    static TIMERS: OnceLock<&'static Timers> = OnceLock::new();
    TIMERS.get_or_init(|| {
        let t: &'static Timers = Box::leak(Box::new(Timers {
            due: Mutex::default(),
            changed: Condvar::new(),
            alone: AtomicBool::new(false),
        }));
        let started = std::thread::Builder::new()
            .name("nativ64 task timers".into())
            .spawn(move || t.run());
        if let Err(e) = started {
            eprintln!(
                "nativ64: task queue: no timer thread ({e}); delayed callbacks wait on the pool"
            );
            t.alone.store(true, Ordering::Release);
        }
        t
    })
}

impl Timers {
    fn add(&self, at: Instant, then: Box<dyn FnOnce() + Send>) {
        if self.alone.load(Ordering::Acquire) {
            on_pool(move || {
                std::thread::sleep(at.saturating_duration_since(Instant::now()));
                then();
            });
            return;
        }
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        lock(&self.due).push(Due { at, seq, then });
        self.changed.notify_one();
    }

    fn run(&self) {
        let mut due = lock(&self.due);
        loop {
            let now = Instant::now();
            match due.peek().map(|d| d.at) {
                Some(at) if at <= now => {
                    let d = due.pop().expect("peeked");
                    drop(due);
                    (d.then)();
                    due = lock(&self.due);
                }
                Some(at) => {
                    due = self
                        .changed
                        .wait_timeout(due, at - now)
                        .unwrap_or_else(|e| e.into_inner())
                        .0;
                }
                None => due = self.changed.wait(due).unwrap_or_else(|e| e.into_inner()),
            }
        }
    }
}

/// The process queue, made (thread pool) when first used.
static PROCESS_QUEUE: Mutex<Option<Arc<Queue>>> = Mutex::new(None);

/// A new reference to the queue behind `handle` (NULL: the process queue).
fn queue(handle: *const Queue) -> Arc<Queue> {
    if handle.is_null() {
        return lock(&PROCESS_QUEUE)
            .get_or_insert_with(|| Queue::new(Mode::ThreadPool, Mode::ThreadPool))
            .clone();
    }
    // SAFETY: a handle we returned and the title has not closed.
    unsafe {
        Arc::increment_strong_count(handle);
        Arc::from_raw(handle)
    }
}

/// An async block: what the title fills in, then the system area (ours:
/// [unused, status, result size, unused]).
#[repr(C)]
pub struct AsyncBlock {
    pub queue: *const Queue,
    pub context: *mut c_void,
    pub callback: Option<Routine>,
    pub internal: [usize; 4],
}

/// What a provider is called with.
#[repr(C)]
pub struct ProviderData {
    pub block: *mut AsyncBlock,
    pub buffer_size: usize,
    pub buffer: *mut c_void,
    pub context: *mut c_void,
}

/// One call in flight, until its result is taken or it fails.
struct Call {
    provider: Provider,
    context: usize,
    identity: usize,
    /// Set by the completion that wins; later ones are ignored.
    claimed: AtomicBool,
    /// Set once that completion has published the status, which waiters then read.
    done: Mutex<bool>,
    finished: Condvar,
    /// `NATIV64_XASYNC_WAIT_CALLBACK=1` when the call began: its completion files a gate.
    wait_routine: bool,
}

impl Call {
    fn provide(
        &self,
        op: u32,
        block: *mut AsyncBlock,
        size: usize,
        buffer: *mut c_void,
    ) -> HRESULT {
        let data = ProviderData {
            block,
            buffer_size: size,
            buffer,
            context: self.context as *mut c_void,
        };
        (self.provider)(op, &data)
    }
}

/// Calls by block address.
static CALLS: Mutex<Option<HashMap<usize, Arc<Call>>>> = Mutex::new(None);

fn call(block: *mut AsyncBlock) -> Option<Arc<Call>> {
    lock(&CALLS).as_ref()?.get(&(block as usize)).cloned()
}

/// The block's status and result-size words.
fn words(block: *mut AsyncBlock) -> (&'static AtomicUsize, &'static AtomicUsize) {
    // SAFETY: the title's block outlives the call; its system area is ours.
    unsafe {
        let internal = std::ptr::addr_of_mut!((*block).internal).cast::<AtomicUsize>();
        (&*internal.add(1), &*internal.add(2))
    }
}

fn status(block: *mut AsyncBlock) -> HRESULT {
    words(block).0.load(Ordering::Acquire) as u32 as i32
}

/// Ends the call on `block`: removed, its provider cleans up.
fn release(block: *mut AsyncBlock) {
    let removed = lock(&CALLS)
        .as_mut()
        .and_then(|c| c.remove(&(block as usize)));
    if let Some(call) = removed {
        call.provide(OP_CLEANUP, block, 0, std::ptr::null_mut());
    }
}

pub extern "win64" fn XAsyncBegin(
    block: *mut AsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    _name: *const u8,
    provider: Option<Provider>,
) -> HRESULT {
    let Some(provider) = provider else {
        return E_INVALIDARG;
    };
    if block.is_null() {
        return E_INVALIDARG;
    }
    if let Some(old) = call(block) {
        // A finished call whose result was never taken is replaced; one in flight is busy.
        if !*lock(&old.done) {
            return E_INVALIDARG;
        }
        release(block);
    }
    let (status, size) = words(block);
    status.store(E_PENDING as u32 as usize, Ordering::Release);
    size.store(0, Ordering::Release);
    let call = Arc::new(Call {
        provider,
        context: context as usize,
        identity: identity as usize,
        claimed: AtomicBool::new(false),
        done: Mutex::new(false),
        finished: Condvar::new(),
        wait_routine: wait_callback_on(),
    });
    lock(&CALLS)
        .get_or_insert_with(HashMap::new)
        .insert(block as usize, call.clone());
    let hr = call.provide(OP_BEGIN, block, 0, std::ptr::null_mut());
    if hr < 0 {
        XAsyncComplete(block, hr, 0);
    }
    S_OK
}

/// Queues the provider's `DoWork` on the block's work port.
///
/// What `DoWork` returns, as in Microsoft's libHttpClient (`AsyncLib.cpp`, `WorkerCallback`):
/// `E_PENDING` leaves the call open (more work was scheduled, or it completes later); a
/// failure completes it; a success means the provider completed it itself, and if it did not
/// the call ends as `E_UNEXPECTED` (the first completion wins, so this one is dropped
/// otherwise).
pub extern "win64" fn XAsyncSchedule(block: *mut AsyncBlock, delay_ms: u32) -> HRESULT {
    extern "win64" fn work(context: *mut c_void, canceled: bool) {
        // SAFETY: boxed in `XAsyncSchedule`; a task runs once.
        let block = unsafe { *Box::from_raw(context.cast::<usize>()) } as *mut AsyncBlock;
        let Some(call) = call(block) else { return };
        let hr = if canceled {
            E_ABORT
        } else {
            match call.provide(OP_DO_WORK, block, 0, std::ptr::null_mut()) {
                hr if hr >= 0 => E_UNEXPECTED,
                hr => hr,
            }
        };
        XAsyncComplete(block, hr, 0);
    }
    if block.is_null() || call(block).is_none() {
        return E_INVALIDARG;
    }
    // SAFETY: a block in flight is valid.
    let queue = queue(unsafe { (*block).queue });
    let context = Box::into_raw(Box::new(block as usize));
    let hr = queue.submit(WORK, delay_ms, Task::new(context.cast(), work));
    if hr < 0 {
        // SAFETY: refused, so the task never runs and the box is still ours.
        drop(unsafe { Box::from_raw(context) });
    }
    hr
}

/// Records the result (the first completion wins), wakes waiters and queues the block's
/// completion routine on its completion port.
pub extern "win64" fn XAsyncComplete(
    block: *mut AsyncBlock,
    result: HRESULT,
    required_size: usize,
) {
    if result == E_PENDING || block.is_null() {
        return;
    }
    if BEGINNING.get() == block as usize {
        // A host call being begun on this thread: held for the guest pool (the first wins).
        if HELD.get().is_none() {
            HELD.set(Some((result, required_size)));
        }
        return;
    }
    let Some(call) = call(block) else { return };
    complete_call(block, &call, result, required_size);
}

/// [`XAsyncComplete`] for `call`, the call filed on `block`: nothing if a completion already
/// claimed it.
fn complete_call(block: *mut AsyncBlock, call: &Call, result: HRESULT, required_size: usize) {
    extern "win64" fn complete(block: *mut c_void, _canceled: bool) {
        let block = block.cast::<AsyncBlock>();
        // SAFETY: read before the status was published; the title keeps the block until then.
        if let Some(routine) = unsafe { (*block).callback } {
            routine(block);
        }
    }
    if call.claimed.swap(true, Ordering::AcqRel) {
        return;
    }
    // Read before publishing: once the status is set, the title may free the block.
    // SAFETY: a block in flight is valid.
    let (handle, routine) = unsafe { ((*block).queue, (*block).callback) };
    // Filed before the status is published, so a waiter that sees the status finds the gate.
    let gated = routine.filter(|_| call.wait_routine).map(|routine| Gated {
        block: block as usize,
        routine,
        gate: Gate::file(block as usize),
    });
    let (status, size) = words(block);
    if result < 0 || required_size == 0 {
        release(block);
    }
    size.store(required_size, Ordering::Release);
    status.store(result as u32 as usize, Ordering::Release);
    // Only now: a waiter woken by `done` reads the status just stored.
    *lock(&call.done) = true;
    call.finished.notify_all();
    if let Some(gated) = gated {
        let task = Task::new(Box::into_raw(Box::new(gated)).cast(), complete_gated);
        if queue(handle).submit(COMPLETION, 0, task) != S_OK {
            task.run(true);
        }
    } else if routine.is_some() {
        let task = Task::new(block.cast(), complete);
        if queue(handle).submit(COMPLETION, 0, task) != S_OK {
            task.run(true);
        }
    }
}

pub extern "win64" fn XAsyncGetStatus(block: *mut AsyncBlock, wait: bool) -> HRESULT {
    if block.is_null() {
        return E_INVALIDARG;
    }
    while wait {
        if let Some(call) = call(block) {
            let done = lock(&call.done);
            drop(call.finished.wait_while(done, |d| !*d));
            break;
        }
        // No call: either none is pending, or one is between leaving the table (completion
        // ends a call before publishing its status) and publishing, or between `XAsyncBegin`
        // marking the block pending and filing the call. Both last a few instructions.
        if status(block) != E_PENDING {
            break;
        }
        std::thread::yield_now();
    }
    if wait && ANY_GATE.load(Ordering::Acquire) && wait_for_routines(block as usize) {
        static WAITED: AtomicU64 = AtomicU64::new(0);
        let n = WAITED.fetch_add(1, Ordering::Relaxed) + 1;
        if worth_a_line(n) {
            eprintln!(
                "nativ64: XAsyncGetStatus waited for a completion routine to return \
                 (NATIV64_XASYNC_WAIT_CALLBACK=1): {n} times"
            );
        }
    }
    status(block)
}

pub extern "win64" fn XAsyncGetResultSize(block: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    if block.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    let hr = status(block);
    if hr >= 0 {
        // SAFETY: checked non-null.
        unsafe { out.write(words(block).1.load(Ordering::Acquire)) };
    }
    hr
}

/// Asks the provider to cancel; the call fails with `E_ABORT` unless it completed first.
pub extern "win64" fn XAsyncCancel(block: *mut AsyncBlock) {
    if let Some(call) = call(block) {
        if !call.claimed.load(Ordering::Acquire) {
            call.provide(OP_CANCEL, block, 0, std::ptr::null_mut());
            XAsyncComplete(block, E_ABORT, 0);
        }
    }
}

/// Has the provider write the result into `buffer`, then ends the call.
pub extern "win64" fn XAsyncGetResult(
    block: *mut AsyncBlock,
    identity: *const c_void,
    buffer_size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> HRESULT {
    if block.is_null() {
        return E_INVALIDARG;
    }
    let hr = status(block);
    let size = words(block).1.load(Ordering::Acquire);
    if hr < 0 || size == 0 {
        if hr >= 0 && !used.is_null() {
            // SAFETY: checked non-null.
            unsafe { used.write(0) };
        }
        return hr;
    }
    let Some(call) = call(block) else {
        return E_ILLEGAL_METHOD_CALL;
    };
    if call.identity != identity as usize {
        return E_INVALIDARG;
    }
    if buffer_size < size || buffer.is_null() {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    let hr = call.provide(OP_GET_RESULT, block, buffer_size, buffer);
    if !used.is_null() {
        // SAFETY: checked non-null.
        unsafe { used.write(size) };
    }
    release(block);
    hr
}

/// Starts a call on `block` that is already over: it completes with `hr` and, when `hr` is a
/// success, a result of `result.len()` bytes that `XAsyncGetResult` for `identity` copies out.
pub fn finished(
    block: *mut AsyncBlock,
    identity: *const c_void,
    hr: HRESULT,
    result: Vec<u8>,
) -> HRESULT {
    type Data = (HRESULT, Vec<u8>);
    extern "win64" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: valid provider data; the context is the boxed result until cleanup.
        let data = unsafe { &*data };
        let state = data.context.cast::<Data>();
        match op {
            // SAFETY: boxed in `finished`; nothing runs after cleanup.
            OP_CLEANUP => drop(unsafe { Box::from_raw(state) }),
            OP_BEGIN => {
                // Copied out: completing may clean up.
                // SAFETY: as above.
                let (hr, len) = unsafe { ((*state).0, (*state).1.len()) };
                XAsyncComplete(data.block, hr, len);
            }
            // SAFETY: the runtime checked the buffer's size.
            OP_GET_RESULT => unsafe {
                let bytes = &(*state).1;
                data.buffer
                    .cast::<u8>()
                    .copy_from(bytes.as_ptr(), bytes.len());
            },
            _ => {}
        }
        S_OK
    }
    let context = Box::into_raw(Box::new((hr, result)));
    let started = begin_host(block, context.cast(), identity, provider);
    if started < 0 {
        // SAFETY: refused before the call existed, so no cleanup will come.
        drop(unsafe { Box::from_raw(context) });
    }
    started
}

/// `XAsyncBegin` for a call whose provider is ours (the host's `...Async` methods).
///
/// Ours often complete in `Begin`, inside the title's `...Async` call; on the console the work
/// comes later, so a title may set its own "pending" state after the call returns and lose a
/// completion that came first. With `NATIV64_XASYNC_DEFER=1` a completion made while the call
/// is being begun is held: the call stays pending, and a guest pool worker completes it once
/// this function has returned and the hold is over (status, waiters, then the routine on the
/// block's completion port as usual). A cancel in between wins as it would on the console.
pub fn begin_host(
    block: *mut AsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    provider: Provider,
) -> HRESULT {
    let Some(hold) = defer_hold() else {
        return XAsyncBegin(block, context, identity, std::ptr::null(), Some(provider));
    };
    let outer = (BEGINNING.replace(block as usize), HELD.take());
    let started = XAsyncBegin(block, context, identity, std::ptr::null(), Some(provider));
    let held = HELD.replace(outer.1);
    BEGINNING.set(outer.0);
    let Some((hr, size)) = held else {
        return started;
    };
    let Some(call) = call(block) else {
        return started;
    };
    let returned = Arc::new(AtomicBool::new(false));
    let seen = returned.clone();
    let at = block as usize;
    timers().add(
        Instant::now() + hold,
        Box::new(move || {
            on_pool(move || {
                // The hold is long past this in practice; the flag makes it certain.
                while !seen.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
                complete_call(at as *mut AsyncBlock, &call, hr, size);
            })
        }),
    );
    static HELD_CALLS: AtomicU64 = AtomicU64::new(0);
    let n = HELD_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    if worth_a_line(n) {
        eprintln!(
            "nativ64: a host async call's completion was held until after the call returned \
             (NATIV64_XASYNC_DEFER=1): {n} calls"
        );
    }
    returned.store(true, Ordering::Release);
    started
}

/// Runs `work(block)` on the block's work port; the call completes with what it returns and no
/// result, so the block's completion routine follows on the completion port.
pub extern "win64" fn XAsyncRun(block: *mut AsyncBlock, work: Option<Work>) -> HRESULT {
    extern "win64" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: valid provider data.
        let data = unsafe { &*data };
        match op {
            // A refusal (a bad queue) fails the call at once.
            OP_BEGIN => XAsyncSchedule(data.block, 0),
            OP_DO_WORK => {
                // SAFETY: the context is the `Work` given to `XAsyncRun`.
                let work: Work = unsafe { std::mem::transmute(data.context) };
                // Completed here with what the work returns; a work that returns `E_PENDING`
                // completes nothing, and the call then ends as `E_UNEXPECTED`.
                XAsyncComplete(data.block, work(data.block), 0);
                S_OK
            }
            _ => S_OK,
        }
    }
    let Some(work) = work else {
        return E_INVALIDARG;
    };
    XAsyncBegin(
        block,
        work as *mut c_void,
        XAsyncRun as *const c_void,
        std::ptr::null(),
        Some(provider),
    )
}

// Queue functions, as the provider object's methods.

pub extern "win64" fn XTaskQueueCreate(
    work: u32,
    completion: u32,
    out: *mut *const Queue,
) -> HRESULT {
    let (Some(work), Some(completion)) = (Mode::from_raw(work), Mode::from_raw(completion)) else {
        return E_INVALIDARG;
    };
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(Arc::into_raw(Queue::new(work, completion))) };
    S_OK
}

/// The work (0) or completion (1) port of a queue, as a handle we never reclaim.
pub extern "win64" fn XTaskQueueGetPort(
    handle: *const Queue,
    port: u32,
    out: *mut *const Port,
) -> HRESULT {
    if out.is_null() || handle.is_null() {
        return E_INVALIDARG;
    }
    let Some(port) = queue(handle).ports.get(port as usize).cloned() else {
        return E_INVALIDARG;
    };
    // SAFETY: checked non-null.
    unsafe { out.write(Arc::into_raw(port)) };
    S_OK
}

/// A queue made of the work port of one queue and the completion port of another.
pub extern "win64" fn XTaskQueueCreateComposite(
    work: *const Port,
    completion: *const Port,
    out: *mut *const Queue,
) -> HRESULT {
    if work.is_null() || completion.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: handles from `XTaskQueueGetPort`, whose references are never dropped.
    let (work, completion) = unsafe {
        Arc::increment_strong_count(work);
        Arc::increment_strong_count(completion);
        (Arc::from_raw(work), Arc::from_raw(completion))
    };
    let composite = Queue::of([work, completion]);
    // SAFETY: checked non-null.
    unsafe { out.write(Arc::into_raw(composite)) };
    S_OK
}

pub extern "win64" fn XTaskQueueDuplicateHandle(
    handle: *const Queue,
    out: *mut *const Queue,
) -> HRESULT {
    if handle.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a handle we returned; the new reference is the copy's.
    unsafe { out.write(Arc::into_raw(queue(handle))) };
    S_OK
}

pub extern "win64" fn XTaskQueueCloseHandle(handle: *const Queue) {
    if !handle.is_null() {
        // SAFETY: a handle we returned; this drops the title's reference.
        drop(unsafe { Arc::from_raw(handle) });
    }
}

/// Runs one callback of a manual port, waiting up to `timeout_ms`; true if one ran.
pub extern "win64" fn XTaskQueueDispatch(handle: *const Queue, port: u32, timeout_ms: u32) -> bool {
    let queue = queue(handle);
    queue
        .ports
        .get(port as usize)
        .is_some_and(|p| p.dispatch(timeout_ms))
}

pub extern "win64" fn XTaskQueueSubmitDelayedCallback(
    handle: *const Queue,
    port: u32,
    delay_ms: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    let Some(callback) = callback else {
        return E_INVALIDARG;
    };
    queue(handle).submit(port, delay_ms, Task::new(context, callback))
}

/// Returns the process queue handle (a new reference) through `out`; false if none was set.
pub extern "win64" fn XTaskQueueGetCurrentProcessTaskQueue(out: *mut *const Queue) -> bool {
    if out.is_null() {
        return false;
    }
    let set = lock(&PROCESS_QUEUE).clone();
    match set {
        Some(q) => {
            // SAFETY: checked non-null.
            unsafe { out.write(Arc::into_raw(q)) };
            true
        }
        None => false,
    }
}

/// Makes `handle` the process queue (NULL clears it, so the next use makes a new one).
pub extern "win64" fn XTaskQueueSetCurrentProcessTaskQueue(handle: *const Queue) {
    *lock(&PROCESS_QUEUE) = (!handle.is_null()).then(|| queue(handle));
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

/// Calls `callback(context, queue, port)` each time a callback is put on the queue; the token
/// (an `XTaskQueueRegistrationToken`, one `u64`) unregisters it.
pub extern "win64" fn XTaskQueueRegisterMonitor(
    handle: *const Queue,
    context: *mut c_void,
    callback: Option<MonitorCallback>,
    token: *mut u64,
) -> HRESULT {
    let Some(callback) = callback else {
        return E_INVALIDARG;
    };
    if token.is_null() {
        return E_INVALIDARG;
    }
    let id = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    lock(&queue(handle).monitors).push(Monitor {
        token: id,
        context: context as usize,
        callback: callback as usize,
    });
    // SAFETY: checked non-null.
    unsafe { token.write(id) };
    S_OK
}

pub extern "win64" fn XTaskQueueUnregisterMonitor(handle: *const Queue, token: u64) {
    lock(&queue(handle).monitors).retain(|m| m.token != token);
}

type This = *mut c_void;
extern "win64" fn m_get_status(_: This, b: *mut AsyncBlock, wait: u8) -> HRESULT {
    XAsyncGetStatus(b, wait != 0)
}
extern "win64" fn m_get_result_size(_: This, b: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    XAsyncGetResultSize(b, out)
}
extern "win64" fn m_cancel(_: This, b: *mut AsyncBlock) {
    XAsyncCancel(b)
}
/// Slots of this table whose first call is logged, so a run shows the title used them.
static USED: FirstUse = FirstUse::new();
extern "win64" fn m_run(_: This, b: *mut AsyncBlock, work: Option<Work>) -> HRESULT {
    USED.note(6, "XAsyncRun");
    XAsyncRun(b, work)
}
extern "win64" fn m_begin(
    _: This,
    b: *mut AsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    name: *const u8,
    provider: Option<Provider>,
) -> HRESULT {
    XAsyncBegin(b, context, identity, name, provider)
}
extern "win64" fn m_schedule(_: This, b: *mut AsyncBlock, delay: u32) -> HRESULT {
    XAsyncSchedule(b, delay)
}
extern "win64" fn m_complete(_: This, b: *mut AsyncBlock, hr: HRESULT, size: usize) {
    XAsyncComplete(b, hr, size)
}
extern "win64" fn m_get_result(
    _: This,
    b: *mut AsyncBlock,
    identity: *const c_void,
    size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> HRESULT {
    XAsyncGetResult(b, identity, size, buffer, used)
}
extern "win64" fn m_create(_: This, work: u32, completion: u32, out: *mut *const Queue) -> HRESULT {
    XTaskQueueCreate(work, completion, out)
}
extern "win64" fn m_create_composite(
    _: This,
    work: *const Port,
    completion: *const Port,
    out: *mut *const Queue,
) -> HRESULT {
    XTaskQueueCreateComposite(work, completion, out)
}
extern "win64" fn m_get_port(
    _: This,
    q: *const Queue,
    port: u32,
    out: *mut *const Port,
) -> HRESULT {
    XTaskQueueGetPort(q, port, out)
}
extern "win64" fn m_duplicate(_: This, q: *const Queue, out: *mut *const Queue) -> HRESULT {
    XTaskQueueDuplicateHandle(q, out)
}
extern "win64" fn m_dispatch(_: This, q: *const Queue, port: u32, timeout: u32) -> bool {
    XTaskQueueDispatch(q, port, timeout)
}
extern "win64" fn m_close(_: This, q: *const Queue) {
    XTaskQueueCloseHandle(q)
}
extern "win64" fn m_submit(
    _: This,
    q: *const Queue,
    port: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    XTaskQueueSubmitDelayedCallback(q, port, 0, context, callback)
}
extern "win64" fn m_submit_delayed(
    _: This,
    q: *const Queue,
    port: u32,
    delay: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    XTaskQueueSubmitDelayedCallback(q, port, delay, context, callback)
}
extern "win64" fn m_register_monitor(
    _: This,
    q: *const Queue,
    context: *mut c_void,
    callback: Option<MonitorCallback>,
    token: *mut u64,
) -> HRESULT {
    USED.note(23, "XTaskQueueRegisterMonitor");
    XTaskQueueRegisterMonitor(q, context, callback, token)
}
extern "win64" fn m_unregister_monitor(_: This, q: *const Queue, token: u64) {
    XTaskQueueUnregisterMonitor(q, token)
}
extern "win64" fn m_get_process_queue(_: This, out: *mut *const Queue) -> bool {
    XTaskQueueGetCurrentProcessTaskQueue(out)
}
extern "win64" fn m_set_process_queue(_: This, q: *const Queue) {
    XTaskQueueSetCurrentProcessTaskQueue(q)
}
/// The runtime's debug check that the caller is not a time-critical thread; every runtime call
/// of a title makes it first.
extern "win64" fn m_check_thread(_: This) {}

const SLOTS: usize = 31;
const fn t<const S: usize>() -> extern "win64" fn() -> i32 {
    slot_trap::<AREA_QUEUE, S>
}

/// The functions behind the slots that are still traps, where the slot order says which they
/// are; [`slot_trap`] logs the name.
pub(crate) const TRAP_NAMES: &[(usize, &str)] = &[
    (20, "XTaskQueueRegisterWaiter"),
    (21, "XTaskQueueUnregisterWaiter"),
    (22, "XTaskQueueTerminate"),
    (27, "thread time-sensitivity (XThread*)"),
];

static VTBL: Table<SLOTS> = table!(SLOTS;
    m_get_status,        // 3 XAsyncGetStatus
    m_get_result_size,   // 4
    m_cancel,            // 5
    m_run,               // 6 XAsyncRun
    m_begin,             // 7
    t::<8>(),            // (unknown)
    m_schedule,          // 9
    m_complete,          // 10
    m_get_result,        // 11
    m_create,            // 12
    m_create_composite,  // 13
    m_get_port,          // 14
    m_duplicate,         // 15
    m_dispatch,          // 16
    m_close,             // 17
    m_submit,            // 18
    m_submit_delayed,    // 19
    t::<20>(),           // register wait handle
    t::<21>(),           // unregister it
    t::<22>(),           // terminate
    m_register_monitor,  // 23
    m_unregister_monitor, // 24
    m_get_process_queue, // 25
    m_set_process_queue, // 26
    t::<27>(),           // thread time-sensitivity
    t::<28>(),
    m_check_thread,      // 29
    t::<30>(),
);

/// The provider's object for `QueryApiImpl`.
pub fn query(api: &Guid, iid: &Guid) -> Option<*mut c_void> {
    (*api == PROVIDER && *iid == PROVIDER).then(|| new_object(&VTBL, &IIDS))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::com::{release, ComObject};
    use crate::xgameruntime::method;
    use std::sync::atomic::AtomicU32;

    fn block(queue: *const Queue) -> AsyncBlock {
        AsyncBlock {
            queue,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        }
    }

    static RAN: AtomicU32 = AtomicU32::new(0);
    /// Taken by the tests that count on `RAN`, so their counts do not mix.
    static COUNTING: Mutex<()> = Mutex::new(());
    extern "win64" fn count(context: *mut c_void, canceled: bool) {
        RAN.fetch_add(
            if canceled { 1000 } else { context as u32 },
            Ordering::SeqCst,
        );
    }

    #[test]
    fn manual_ports_run_callbacks_when_dispatched() {
        let _counting = lock(&COUNTING);
        unsafe {
            let o = query(&PROVIDER, &PROVIDER).unwrap();
            let create: extern "win64" fn(This, u32, u32, *mut *const Queue) -> HRESULT =
                method(o, 12);
            let submit: extern "win64" fn(
                This,
                *const Queue,
                u32,
                *mut c_void,
                Option<Callback>,
            ) -> HRESULT = method(o, 18);
            let dispatch: extern "win64" fn(This, *const Queue, u32, u32) -> bool = method(o, 16);
            let dup: extern "win64" fn(This, *const Queue, *mut *const Queue) -> HRESULT =
                method(o, 15);
            let close: extern "win64" fn(This, *const Queue) = method(o, 17);
            let mut q = std::ptr::null();
            assert_eq!(create(o, 0, 0, &mut q), S_OK);
            assert_eq!(create(o, 9, 0, &mut q), E_INVALIDARG);
            let before = RAN.load(Ordering::SeqCst);
            assert_eq!(submit(o, q, 0, 7 as *mut c_void, Some(count)), S_OK);
            assert_eq!(
                submit(o, q, 5, std::ptr::null_mut(), Some(count)),
                E_INVALIDARG
            );
            assert_eq!(submit(o, q, 0, std::ptr::null_mut(), None), E_INVALIDARG);
            assert!(!dispatch(o, q, 1, 0), "other port is empty");
            let mut copy = std::ptr::null();
            assert_eq!(dup(o, q, &mut copy), S_OK);
            assert!(dispatch(o, copy, 0, 0));
            assert_eq!(RAN.load(Ordering::SeqCst) - before, 7);
            assert!(!dispatch(o, q, 0, 10), "empty after the timeout");
            close(o, copy);
            close(o, q);
            release(o as *mut ComObject<Table<SLOTS>, ()>);
        }
    }

    #[test]
    fn composite_queues_share_ports() {
        let _counting = lock(&COUNTING);
        let (mut a, mut b, mut c) = (std::ptr::null(), std::ptr::null(), std::ptr::null());
        assert_eq!(XTaskQueueCreate(0, 0, &mut a), S_OK);
        assert_eq!(XTaskQueueCreate(0, 0, &mut b), S_OK);
        let (mut work, mut done) = (std::ptr::null(), std::ptr::null());
        assert_eq!(XTaskQueueGetPort(a, WORK, &mut work), S_OK);
        assert_eq!(XTaskQueueGetPort(b, COMPLETION, &mut done), S_OK);
        assert_eq!(XTaskQueueGetPort(a, 2, &mut done), E_INVALIDARG);
        assert_eq!(XTaskQueueCreateComposite(work, done, &mut c), S_OK);
        let before = RAN.load(Ordering::SeqCst);
        // Work submitted to the composite is dispatched from a's work port.
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(c, WORK, 0, 3 as *mut c_void, Some(count)),
            S_OK
        );
        assert!(XTaskQueueDispatch(a, WORK, 0));
        assert_eq!(RAN.load(Ordering::SeqCst) - before, 3);
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(c, COMPLETION, 0, 4 as *mut c_void, Some(count)),
            S_OK
        );
        assert!(!XTaskQueueDispatch(a, COMPLETION, 0));
        assert!(XTaskQueueDispatch(b, COMPLETION, 0));
        assert_eq!(RAN.load(Ordering::SeqCst) - before, 7);
        assert_eq!(
            XTaskQueueCreateComposite(std::ptr::null(), done, &mut c),
            E_INVALIDARG
        );
        for q in [a, b, c] {
            XTaskQueueCloseHandle(q);
        }
    }

    #[test]
    fn immediate_and_thread_pool_ports_run_by_themselves() {
        let _counting = lock(&COUNTING);
        let before = RAN.load(Ordering::SeqCst);
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(3, 3, &mut q), S_OK);
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(q, 0, 0, 20 as *mut c_void, Some(count)),
            S_OK
        );
        assert_eq!(RAN.load(Ordering::SeqCst) - before, 20);
        XTaskQueueCloseHandle(q);
        let done = Arc::new(AtomicU32::new(0));
        let q = Queue::new(Mode::ThreadPool, Mode::Serialized);
        for (port, delay) in [(0, 0), (1, 5)] {
            let flag = Arc::into_raw(done.clone()) as *mut c_void;
            extern "win64" fn bump(context: *mut c_void, _: bool) {
                // SAFETY: made by `Arc::into_raw` above; each task runs once.
                unsafe { Arc::from_raw(context as *const AtomicU32) }
                    .fetch_add(1, Ordering::SeqCst);
            }
            assert_eq!(q.submit(port, delay, Task::new(flag, bump)), S_OK);
        }
        for _ in 0..200 {
            if done.load(Ordering::SeqCst) == 2 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(done.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn serialized_ports_run_one_at_a_time_in_submission_order() {
        static ORDER: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        static IN_FLIGHT: AtomicU32 = AtomicU32::new(0);
        static OVERLAPS: AtomicU32 = AtomicU32::new(0);
        extern "win64" fn record(context: *mut c_void, _: bool) {
            if IN_FLIGHT.fetch_add(1, Ordering::SeqCst) != 0 {
                OVERLAPS.fetch_add(1, Ordering::SeqCst);
            }
            if (context as usize).is_multiple_of(10) {
                std::thread::sleep(Duration::from_millis(2));
            }
            lock(&ORDER).push(context as usize);
            IN_FLIGHT.fetch_sub(1, Ordering::SeqCst);
        }
        const N: usize = 200;
        let q = Queue::new(Mode::Serialized, Mode::Serialized);
        for i in 0..N {
            assert_eq!(q.submit(WORK, 0, Task::new(i as *mut c_void, record)), S_OK);
        }
        wait_for(|| lock(&ORDER).len() == N);
        assert_eq!(*lock(&ORDER), (0..N).collect::<Vec<_>>());
        assert_eq!(OVERLAPS.load(Ordering::SeqCst), 0);
        // Not draining any more: a later task starts a new round.
        assert!(!lock(&q.ports[0].tasks).draining);
        assert_eq!(q.submit(WORK, 0, Task::new(N as *mut c_void, record)), S_OK);
        wait_for(|| lock(&ORDER).len() == N + 1);
    }

    #[test]
    fn a_thread_pool_task_may_wait_for_a_later_one() {
        static LATER_RAN: AtomicBool = AtomicBool::new(false);
        static SAW_IT: AtomicBool = AtomicBool::new(false);
        static SUBMITTER: AtomicU32 = AtomicU32::new(0);
        static ON_SUBMITTER: AtomicBool = AtomicBool::new(false);
        fn gettid() -> u32 {
            unsafe { libc::syscall(libc::SYS_gettid) as u32 }
        }
        extern "win64" fn first(_: *mut c_void, _: bool) {
            ON_SUBMITTER.fetch_or(
                gettid() == SUBMITTER.load(Ordering::SeqCst),
                Ordering::SeqCst,
            );
            for _ in 0..2000 {
                if LATER_RAN.load(Ordering::SeqCst) {
                    SAW_IT.store(true, Ordering::SeqCst);
                    return;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        extern "win64" fn later(_: *mut c_void, _: bool) {
            ON_SUBMITTER.fetch_or(
                gettid() == SUBMITTER.load(Ordering::SeqCst),
                Ordering::SeqCst,
            );
            LATER_RAN.store(true, Ordering::SeqCst);
        }
        SUBMITTER.store(gettid(), Ordering::SeqCst);
        let q = Queue::new(Mode::ThreadPool, Mode::ThreadPool);
        let np = std::ptr::null_mut();
        assert_eq!(q.submit(WORK, 0, Task::new(np, first)), S_OK);
        assert_eq!(q.submit(COMPLETION, 0, Task::new(np, later)), S_OK);
        wait_for(|| SAW_IT.load(Ordering::SeqCst));
        assert!(!ON_SUBMITTER.load(Ordering::SeqCst));
    }

    #[test]
    fn delayed_callbacks_wait_their_delay_and_come_in_due_order() {
        static ORDER: Mutex<Vec<(usize, Duration)>> = Mutex::new(Vec::new());
        static START: Mutex<Option<std::time::Instant>> = Mutex::new(None);
        extern "win64" fn record(context: *mut c_void, _: bool) {
            let since = lock(&START).expect("set").elapsed();
            lock(&ORDER).push((context as usize, since));
        }
        let q = Queue::new(Mode::Serialized, Mode::Serialized);
        *lock(&START) = Some(std::time::Instant::now());
        for delay in [80u32, 20, 50] {
            let task = Task::new(delay as usize as *mut c_void, record);
            assert_eq!(q.submit(WORK, delay, task), S_OK);
        }
        wait_for(|| lock(&ORDER).len() == 3);
        let seen = lock(&ORDER).clone();
        assert_eq!(seen.iter().map(|s| s.0).collect::<Vec<_>>(), [20, 50, 80]);
        for (delay, since) in seen {
            assert!(
                since >= Duration::from_millis(delay as u64),
                "{delay} ms: {since:?}"
            );
        }
    }

    #[test]
    fn process_queue_is_created_on_use_and_can_be_set() {
        let _process = lock(&PROCESS_QUEUE_TESTS);
        let mut out = std::ptr::null();
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        XTaskQueueSetCurrentProcessTaskQueue(q);
        assert!(XTaskQueueGetCurrentProcessTaskQueue(&mut out));
        assert_eq!(out, q);
        XTaskQueueCloseHandle(out);
        XTaskQueueSetCurrentProcessTaskQueue(std::ptr::null());
        assert!(!XTaskQueueGetCurrentProcessTaskQueue(&mut out));
        XTaskQueueCloseHandle(q);
    }

    static IDENTITY: u8 = 0;
    extern "win64" fn two_step(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: valid provider data.
        let data = unsafe { &*data };
        match op {
            OP_BEGIN => XAsyncSchedule(data.block, 0),
            OP_DO_WORK => {
                XAsyncComplete(data.block, S_OK, 4);
                S_OK
            }
            OP_GET_RESULT => {
                // SAFETY: the runtime checked the buffer's size.
                unsafe { data.buffer.cast::<u32>().write(0xfeed) };
                S_OK
            }
            _ => S_OK,
        }
    }

    extern "win64" fn lazy(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: valid provider data.
        let data = unsafe { &*data };
        match op {
            OP_BEGIN => XAsyncSchedule(data.block, 0),
            // The context says what `DoWork` returns; it completes nothing itself.
            OP_DO_WORK => data.context as usize as u32 as HRESULT,
            _ => S_OK,
        }
    }

    #[test]
    fn do_work_that_completes_nothing_ends_as_the_reference_says() {
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        let id = (&raw const IDENTITY).cast();
        // (what DoWork returns, the status after the work port ran)
        for (returned, status) in [
            (S_OK, E_UNEXPECTED),
            (E_ABORT, E_ABORT),
            (E_PENDING, E_PENDING),
        ] {
            let mut b = block(q);
            let context = returned as u32 as usize as *mut c_void;
            assert_eq!(
                XAsyncBegin(&mut b, context, id, std::ptr::null(), Some(lazy)),
                S_OK
            );
            assert!(XTaskQueueDispatch(q, WORK, 0));
            assert_eq!(XAsyncGetStatus(&mut b, false), status, "{returned:#x}");
            if status == E_PENDING {
                // Still open: the provider may complete it later.
                XAsyncComplete(&mut b, S_OK, 0);
                assert_eq!(XAsyncGetStatus(&mut b, false), S_OK);
            }
        }
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn a_run_whose_work_returns_pending_ends_as_unexpected() {
        extern "win64" fn pending(_: *mut AsyncBlock) -> HRESULT {
            E_PENDING
        }
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        let mut b = block(q);
        assert_eq!(XAsyncRun(&mut b, Some(pending)), S_OK);
        assert_eq!(XAsyncGetStatus(&mut b, false), E_PENDING);
        assert!(XTaskQueueDispatch(q, WORK, 0));
        assert_eq!(XAsyncGetStatus(&mut b, false), E_UNEXPECTED);
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn scheduled_call_runs_on_the_work_port_and_gives_its_result() {
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        let mut b = block(q);
        let id = (&raw const IDENTITY).cast();
        assert_eq!(
            XAsyncBegin(
                &mut b,
                std::ptr::null_mut(),
                id,
                std::ptr::null(),
                Some(two_step)
            ),
            S_OK
        );
        assert_eq!(XAsyncGetStatus(&mut b, false), E_PENDING);
        // Busy: a second begin on the same block is refused.
        assert_eq!(
            XAsyncBegin(
                &mut b,
                std::ptr::null_mut(),
                id,
                std::ptr::null(),
                Some(two_step)
            ),
            E_INVALIDARG
        );
        let mut size = 0;
        assert_eq!(XAsyncGetResultSize(&mut b, &mut size), E_PENDING);
        assert!(XTaskQueueDispatch(q, WORK, 0));
        assert_eq!(XAsyncGetStatus(&mut b, true), S_OK);
        assert_eq!(XAsyncGetResultSize(&mut b, &mut size), S_OK);
        assert_eq!(size, 4);
        let mut v = 0u32;
        let mut used = 0;
        let buf = (&raw mut v).cast();
        assert_eq!(
            XAsyncGetResult(&mut b, std::ptr::null(), 4, buf, &mut used),
            E_INVALIDARG
        );
        assert_eq!(
            XAsyncGetResult(&mut b, id, 2, buf, &mut used),
            E_NOT_SUFFICIENT_BUFFER
        );
        assert_eq!(XAsyncGetResult(&mut b, id, 4, buf, &mut used), S_OK);
        assert_eq!((v, used), (0xfeed, 4));
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn cancel_fails_a_pending_call_and_a_failed_begin_completes() {
        extern "win64" fn never(op: u32, _: *const ProviderData) -> HRESULT {
            if op == OP_BEGIN {
                E_NOT_SUFFICIENT_BUFFER
            } else {
                S_OK
            }
        }
        extern "win64" fn waits(_: u32, _: *const ProviderData) -> HRESULT {
            S_OK
        }
        let id = (&raw const IDENTITY).cast();
        let np = std::ptr::null_mut();
        let mut b = block(std::ptr::null());
        assert_eq!(
            XAsyncBegin(&mut b, np, id, std::ptr::null(), Some(never)),
            S_OK
        );
        assert_eq!(XAsyncGetStatus(&mut b, true), E_NOT_SUFFICIENT_BUFFER);
        let mut c = block(std::ptr::null());
        assert_eq!(
            XAsyncBegin(&mut c, np, id, std::ptr::null(), Some(waits)),
            S_OK
        );
        assert_eq!(XAsyncGetStatus(&mut c, false), E_PENDING);
        XAsyncCancel(&mut c);
        assert_eq!(XAsyncGetStatus(&mut c, true), E_ABORT);
        assert_eq!(
            XAsyncBegin(&mut c, np, id, std::ptr::null(), None),
            E_INVALIDARG
        );
        assert_eq!(XAsyncGetStatus(std::ptr::null_mut(), false), E_INVALIDARG);
    }

    /// What one `XAsyncRun` test call sees, reached through the block's context.
    #[derive(Default)]
    struct Probe {
        hr: HRESULT,
        work_calls: AtomicU32,
        work_block: AtomicUsize,
        completions: AtomicU32,
        /// Work calls seen by the completion routine when it ran.
        work_calls_at_completion: AtomicU32,
        /// Status the completion routine read.
        status_at_completion: AtomicUsize,
    }

    fn probe<'a>(block: *mut AsyncBlock) -> &'a Probe {
        // SAFETY: the tests point the context at a `Probe` that outlives the call.
        unsafe { &*(*block).context.cast::<Probe>() }
    }

    extern "win64" fn probed_work(block: *mut AsyncBlock) -> HRESULT {
        let p = probe(block);
        p.work_block.store(block as usize, Ordering::SeqCst);
        p.work_calls.fetch_add(1, Ordering::SeqCst);
        p.hr
    }

    extern "win64" fn probed_completion(block: *mut AsyncBlock) {
        let p = probe(block);
        p.work_calls_at_completion
            .store(p.work_calls.load(Ordering::SeqCst), Ordering::SeqCst);
        p.status_at_completion
            .store(status(block) as u32 as usize, Ordering::SeqCst);
        p.completions.fetch_add(1, Ordering::SeqCst);
    }

    fn wait_for(what: impl Fn() -> bool) {
        for _ in 0..400 {
            if what() {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("timed out");
    }

    /// `XAsyncRun` through slot 6 on `queue`, for a work that succeeds and one that fails.
    /// `manual` queues have their ports dispatched by the test.
    fn run_through_the_vtable(queue: *const Queue, manual: bool) {
        unsafe {
            let o = query(&PROVIDER, &PROVIDER).unwrap();
            let run: extern "win64" fn(This, *mut AsyncBlock, Option<Work>) -> HRESULT =
                method(o, 6);
            let get_status: extern "win64" fn(This, *mut AsyncBlock, u8) -> HRESULT = method(o, 3);
            let dispatch: extern "win64" fn(This, *const Queue, u32, u32) -> bool = method(o, 16);
            for hr in [S_OK, E_NOT_SUFFICIENT_BUFFER] {
                let p = Probe {
                    hr,
                    ..Probe::default()
                };
                let mut b = block(queue);
                b.context = (&raw const p).cast_mut().cast();
                b.callback = Some(probed_completion);
                let bp: *mut AsyncBlock = &mut b;
                assert_eq!(run(o, bp, Some(probed_work)), S_OK);
                if manual {
                    assert_eq!(get_status(o, bp, 0), E_PENDING);
                    assert!(!dispatch(o, queue, COMPLETION, 0), "nothing done yet");
                    assert!(dispatch(o, queue, WORK, 0));
                    assert_eq!(p.work_calls.load(Ordering::SeqCst), 1);
                    assert_eq!(get_status(o, bp, 1), hr);
                    assert_eq!(p.completions.load(Ordering::SeqCst), 0, "not dispatched");
                    assert!(dispatch(o, queue, COMPLETION, 0));
                    assert!(!dispatch(o, queue, WORK, 0), "the work ran once");
                } else {
                    assert_eq!(get_status(o, bp, 1), hr);
                }
                wait_for(|| p.completions.load(Ordering::SeqCst) == 1);
                assert_eq!(p.work_calls.load(Ordering::SeqCst), 1);
                assert_eq!(p.work_block.load(Ordering::SeqCst), bp as usize);
                assert_eq!(p.work_calls_at_completion.load(Ordering::SeqCst), 1);
                assert_eq!(
                    p.status_at_completion.load(Ordering::SeqCst),
                    hr as u32 as usize
                );
                let mut size = 7;
                assert_eq!(XAsyncGetResultSize(bp, &mut size), hr);
                if hr == S_OK {
                    assert_eq!(size, 0);
                }
                // The call is over: the block takes a new one.
                assert!(call(bp).is_none());
                std::thread::sleep(Duration::from_millis(20));
                assert_eq!(p.completions.load(Ordering::SeqCst), 1);
            }
            // No work: refused, nothing filed.
            let mut b = block(queue);
            assert_eq!(run(o, &mut b, None), E_INVALIDARG);
            assert!(call(&mut b).is_none());
            release(o as *mut ComObject<Table<SLOTS>, ()>);
        }
    }

    #[test]
    fn run_on_a_thread_pool_queue() {
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(1, 1, &mut q), S_OK);
        run_through_the_vtable(q, false);
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn run_on_a_manual_queue() {
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        run_through_the_vtable(q, true);
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn run_on_the_process_queue() {
        // Another test may set the process queue to a manual one for a moment.
        let _process = lock(&PROCESS_QUEUE_TESTS);
        run_through_the_vtable(std::ptr::null(), false);
    }

    /// Taken by the tests that set or use the process queue.
    static PROCESS_QUEUE_TESTS: Mutex<()> = Mutex::new(());

    #[test]
    fn monitors_see_each_submission_until_unregistered() {
        static SEEN: Mutex<Vec<(usize, usize, u32)>> = Mutex::new(Vec::new());
        extern "win64" fn monitor(context: *mut c_void, q: *const Queue, port: u32) {
            lock(&SEEN).push((context as usize, q as usize, port));
        }
        extern "win64" fn nothing(_: *mut c_void, _: bool) {}
        unsafe {
            let o = query(&PROVIDER, &PROVIDER).unwrap();
            let register: extern "win64" fn(
                This,
                *const Queue,
                *mut c_void,
                Option<MonitorCallback>,
                *mut u64,
            ) -> HRESULT = method(o, 23);
            let unregister: extern "win64" fn(This, *const Queue, u64) = method(o, 24);
            let mut q = std::ptr::null();
            assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
            let mut token = 0u64;
            let ctx = 0x51 as *mut c_void;
            assert_eq!(register(o, q, ctx, None, &mut token), E_INVALIDARG);
            assert_eq!(
                register(o, q, ctx, Some(monitor), std::ptr::null_mut()),
                E_INVALIDARG
            );
            assert_eq!(register(o, q, ctx, Some(monitor), &mut token), S_OK);
            assert_ne!(token, 0);
            let np = std::ptr::null_mut();
            assert_eq!(
                XTaskQueueSubmitDelayedCallback(q, WORK, 0, np, Some(nothing)),
                S_OK
            );
            assert_eq!(
                XTaskQueueSubmitDelayedCallback(q, COMPLETION, 10, np, Some(nothing)),
                S_OK
            );
            wait_for(|| lock(&SEEN).len() == 2);
            assert_eq!(
                *lock(&SEEN),
                [(0x51, q as usize, WORK), (0x51, q as usize, COMPLETION)]
            );
            // The monitor's queued callbacks are there to dispatch.
            assert!(XTaskQueueDispatch(q, WORK, 0));
            assert!(XTaskQueueDispatch(q, COMPLETION, 0));
            unregister(o, q, token);
            assert_eq!(
                XTaskQueueSubmitDelayedCallback(q, WORK, 0, np, Some(nothing)),
                S_OK
            );
            assert_eq!(lock(&SEEN).len(), 2, "unregistered");
            assert!(XTaskQueueDispatch(q, WORK, 0));
            XTaskQueueCloseHandle(q);
            release(o as *mut ComObject<Table<SLOTS>, ()>);
        }
    }

    thread_local! {
        /// `NATIV64_XASYNC_WAIT_CALLBACK` for calls begun on this test thread.
        pub(super) static WAIT_CALLBACK: std::cell::Cell<Option<bool>> =
            const { std::cell::Cell::new(None) };
    }

    /// A completion routine that takes 100 ms, then counts itself in the block's `Probe`.
    extern "win64" fn slow_completion(block: *mut AsyncBlock) {
        std::thread::sleep(Duration::from_millis(100));
        probe(block).completions.fetch_add(1, Ordering::SeqCst);
    }

    extern "win64" fn quick_work(_: *mut AsyncBlock) -> HRESULT {
        S_OK
    }

    /// Runs a call with a slow completion routine on a thread-pool queue and waits for it;
    /// the routines that had returned when the wait ended.
    fn routines_done_after_waiting(wait_callback: bool) -> u32 {
        WAIT_CALLBACK.set(Some(wait_callback));
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(1, 1, &mut q), S_OK);
        let p = Probe::default();
        let mut b = block(q);
        b.context = (&raw const p).cast_mut().cast();
        b.callback = Some(slow_completion);
        assert_eq!(XAsyncRun(&mut b, Some(quick_work)), S_OK);
        assert_eq!(XAsyncGetStatus(&mut b, true), S_OK);
        let seen = p.completions.load(Ordering::SeqCst);
        // The routine reads the probe: it must be over before the probe goes.
        wait_for(|| p.completions.load(Ordering::SeqCst) == 1);
        let key = &raw mut b as usize;
        wait_for(|| lock(&GATES).as_ref().is_none_or(|g| !g.contains_key(&key)));
        XTaskQueueCloseHandle(q);
        WAIT_CALLBACK.set(None);
        seen
    }

    #[test]
    fn a_wait_returns_after_the_completion_routine_with_the_switch() {
        assert_eq!(routines_done_after_waiting(true), 1);
    }

    #[test]
    fn a_wait_returns_at_the_status_without_the_switch() {
        // Today's behaviour: the 100 ms routine is still running when the wait ends.
        assert_eq!(routines_done_after_waiting(false), 0);
    }

    #[test]
    fn a_routine_that_waits_on_its_own_block_is_not_held() {
        extern "win64" fn waits_on_itself(block: *mut AsyncBlock) {
            let p = probe(block);
            p.status_at_completion.store(
                XAsyncGetStatus(block, true) as u32 as usize,
                Ordering::SeqCst,
            );
            p.completions.fetch_add(1, Ordering::SeqCst);
        }
        WAIT_CALLBACK.set(Some(true));
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(1, 1, &mut q), S_OK);
        let p = Probe::default();
        let mut b = block(q);
        b.context = (&raw const p).cast_mut().cast();
        b.callback = Some(waits_on_itself);
        assert_eq!(XAsyncRun(&mut b, Some(quick_work)), S_OK);
        assert_eq!(XAsyncGetStatus(&mut b, true), S_OK);
        assert_eq!(p.completions.load(Ordering::SeqCst), 1);
        assert_eq!(p.status_at_completion.load(Ordering::SeqCst), 0);
        XTaskQueueCloseHandle(q);
        WAIT_CALLBACK.set(None);
    }

    #[test]
    fn a_wait_on_a_manual_queue_ends_when_the_completion_port_is_dispatched() {
        WAIT_CALLBACK.set(Some(true));
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        let p = Arc::new(Probe::default());
        let mut b = Box::new(block(q));
        b.context = Arc::as_ptr(&p).cast_mut().cast();
        b.callback = Some(probed_completion);
        let bp: *mut AsyncBlock = &mut *b;
        assert_eq!(XAsyncRun(bp, Some(quick_work)), S_OK);
        assert!(XTaskQueueDispatch(q, WORK, 0));
        let addr = bp as usize;
        let probe = p.clone();
        let waiter = std::thread::spawn(move || {
            let hr = XAsyncGetStatus(addr as *mut AsyncBlock, true);
            (hr, probe.completions.load(Ordering::SeqCst))
        });
        std::thread::sleep(Duration::from_millis(50));
        assert!(!waiter.is_finished(), "the routine has not run yet");
        assert!(XTaskQueueDispatch(q, COMPLETION, 0));
        assert_eq!(waiter.join().unwrap(), (S_OK, 1));
        XTaskQueueCloseHandle(q);
        WAIT_CALLBACK.set(None);
    }

    thread_local! {
        /// `NATIV64_XASYNC_DEFER` (with its hold) for host calls begun on this test thread.
        pub(super) static DEFER: std::cell::Cell<Option<Option<Duration>>> =
            const { std::cell::Cell::new(None) };
    }

    #[test]
    fn a_finished_call_completes_inside_the_call_without_the_switch() {
        DEFER.set(Some(None));
        let id = (&raw const IDENTITY).cast();
        let mut b = block(std::ptr::null());
        assert_eq!(finished(&mut b, id, S_OK, vec![1, 2, 3, 4]), S_OK);
        assert_eq!(XAsyncGetStatus(&mut b, false), S_OK);
        let (mut out, mut used) = ([0u8; 4], 0);
        assert_eq!(
            XAsyncGetResult(&mut b, id, 4, out.as_mut_ptr().cast(), &mut used),
            S_OK
        );
        assert_eq!((out, used), ([1, 2, 3, 4], 4));
        DEFER.set(None);
    }

    #[test]
    fn a_held_completion_comes_after_the_call_returned() {
        DEFER.set(Some(Some(Duration::from_millis(30))));
        WAIT_CALLBACK.set(Some(true));
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(1, 1, &mut q), S_OK);
        let id = (&raw const IDENTITY).cast();
        let p = Probe::default();
        let mut b = block(q);
        b.context = (&raw const p).cast_mut().cast();
        b.callback = Some(probed_completion);
        assert_eq!(finished(&mut b, id, S_OK, vec![9, 8, 7, 6]), S_OK);
        // Returned: nothing is observed yet.
        assert_eq!(XAsyncGetStatus(&mut b, false), E_PENDING);
        assert_eq!(p.completions.load(Ordering::SeqCst), 0);
        // The wait ends once the routine (which saw the final status) has returned.
        assert_eq!(XAsyncGetStatus(&mut b, true), S_OK);
        assert_eq!(p.completions.load(Ordering::SeqCst), 1);
        assert_eq!(p.status_at_completion.load(Ordering::SeqCst), 0);
        let (mut out, mut used) = ([0u8; 4], 0);
        assert_eq!(
            XAsyncGetResult(&mut b, id, 4, out.as_mut_ptr().cast(), &mut used),
            S_OK
        );
        assert_eq!(out, [9, 8, 7, 6]);
        // A failure is held the same way.
        assert_eq!(finished(&mut b, id, E_ABORT, Vec::new()), S_OK);
        assert_eq!(XAsyncGetStatus(&mut b, false), E_PENDING);
        assert_eq!(XAsyncGetStatus(&mut b, true), E_ABORT);
        wait_for(|| p.completions.load(Ordering::SeqCst) == 2);
        XTaskQueueCloseHandle(q);
        WAIT_CALLBACK.set(None);
        DEFER.set(None);
    }

    #[test]
    fn a_cancel_beats_a_held_completion_and_a_new_call_is_left_alone() {
        extern "win64" fn waits(_: u32, _: *const ProviderData) -> HRESULT {
            S_OK
        }
        DEFER.set(Some(Some(Duration::from_millis(40))));
        let id = (&raw const IDENTITY).cast();
        let mut b = block(std::ptr::null());
        assert_eq!(finished(&mut b, id, S_OK, vec![1]), S_OK);
        assert_eq!(XAsyncGetStatus(&mut b, false), E_PENDING);
        XAsyncCancel(&mut b);
        assert_eq!(XAsyncGetStatus(&mut b, true), E_ABORT);
        // The block takes a new call before the held completion is due; it must not end it.
        let np = std::ptr::null_mut();
        assert_eq!(
            XAsyncBegin(&mut b, np, id, std::ptr::null(), Some(waits)),
            S_OK
        );
        std::thread::sleep(Duration::from_millis(120));
        assert_eq!(XAsyncGetStatus(&mut b, false), E_PENDING);
        XAsyncCancel(&mut b);
        assert_eq!(XAsyncGetStatus(&mut b, true), E_ABORT);
        DEFER.set(None);
    }

    #[test]
    fn a_held_completion_on_a_manual_queue_needs_only_the_completion_port() {
        DEFER.set(Some(Some(Duration::ZERO)));
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        let id = (&raw const IDENTITY).cast();
        let p = Probe::default();
        let mut b = block(q);
        b.context = (&raw const p).cast_mut().cast();
        b.callback = Some(probed_completion);
        assert_eq!(finished(&mut b, id, S_OK, Vec::new()), S_OK);
        // No work port dispatch: the status comes from the pool by itself.
        assert_eq!(XAsyncGetStatus(&mut b, true), S_OK);
        assert!(
            !XTaskQueueDispatch(q, WORK, 0),
            "nothing was put on the work port"
        );
        assert!(XTaskQueueDispatch(q, COMPLETION, 0));
        assert_eq!(p.completions.load(Ordering::SeqCst), 1);
        XTaskQueueCloseHandle(q);
        DEFER.set(None);
    }

    #[test]
    fn the_switch_reads_one() {
        assert!(switch_on(Some("1")));
        assert!(switch_on(Some(" 1\n")));
        assert!(!switch_on(Some("0")));
        assert!(!switch_on(Some("")));
        assert!(!switch_on(None));
    }

    #[test]
    fn the_provider_answers_only_its_own_id() {
        assert!(query(&PROVIDER, &PROVIDER).is_some());
        assert!(query(&PROVIDER, &crate::xuser::IID).is_none());
    }
}
