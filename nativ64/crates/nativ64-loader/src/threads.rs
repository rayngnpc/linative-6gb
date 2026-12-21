//! Threads created by nativ64 (`CreateThread`, `_beginthreadex`): the hooks that give them a
//! TEB, static TLS and the `DLL_THREAD_ATTACH/DETACH` notifications of the loaded images.
//!
//! `Image::run_main` calls [`install`] with the images it ran; nativ64 then calls [`attach`] on
//! each new thread before its start routine and [`detach`] after it (also after
//! `_endthreadex`). A module loaded while the title runs ([`crate::module`]) joins them
//! ([`add_late`]): threads attached after it get its TLS and its thread notifications.

use crate::teb::{self, Teb};
use crate::tls::{self, ThreadTls, TlsInfo};
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

const DLL_THREAD_ATTACH: u32 = 2;
const DLL_THREAD_DETACH: u32 = 3;

/// A loaded image that gets thread notifications: a package DLL, or the main image last.
pub(crate) struct Module {
    pub base: u64,
    /// `DllMain` of a DLL; `None` for the exe and for a DLL without entry point.
    pub dll_main: Option<u64>,
    pub tls: Option<TlsInfo>,
}

/// Every image's static TLS (index, directory) and the modules in load order.
pub(crate) struct ThreadImages {
    pub tls_images: Vec<(usize, TlsInfo)>,
    pub modules: Vec<Module>,
}

static IMAGES: Mutex<Option<Arc<ThreadImages>>> = Mutex::new(None);
/// Modules loaded after the start (their TLS, if any, and the module), in load order.
static LATE: Mutex<Vec<(Option<(usize, TlsInfo)>, Module)>> = Mutex::new(Vec::new());

/// A module loaded while the title runs, once its `DllMain(DLL_PROCESS_ATTACH)` returned: the
/// threads attached after this get its TLS and its thread notifications.
pub(crate) fn add_late(tls: Option<(usize, TlsInfo)>, module: Module) {
    let mut late = LATE.lock().unwrap_or_else(|e| e.into_inner());
    late.push((tls, module));
    // Publish the new pool before an attaching thread can observe this module
    // and submit a callback to a worker with the old static TLS array.
    nativ64::process::guest_modules_changed();
}

/// The static TLS of the modules loaded after the start, in load order.
pub(crate) fn late_tls() -> Vec<(usize, TlsInfo)> {
    let late = LATE.lock().unwrap_or_else(|e| e.into_inner());
    late.iter().filter_map(|(t, _)| t.clone()).collect()
}

/// What a thread attached now gets: the installed images (none before `run_main`), the late
/// modules, and `extra`'s TLS (a module being initialised, without its notifications).
fn current(extra: Option<&(usize, TlsInfo)>) -> Arc<ThreadImages> {
    let installed = IMAGES.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let late = LATE.lock().unwrap_or_else(|e| e.into_inner());
    if late.is_empty() && extra.is_none() {
        if let Some(i) = installed {
            return i;
        }
    }
    let (mut tls_images, mut modules) = match &installed {
        Some(i) => (
            i.tls_images.clone(),
            i.modules
                .iter()
                .map(|m| Module { base: m.base, dll_main: m.dll_main, tls: m.tls.clone() })
                .collect::<Vec<_>>(),
        ),
        None => (Vec::new(), Vec::new()),
    };
    for (t, m) in late.iter() {
        tls_images.extend(t.clone());
        modules.push(Module { base: m.base, dll_main: m.dll_main, tls: m.tls.clone() });
    }
    tls_images.extend(extra.cloned());
    Arc::new(ThreadImages { tls_images, modules })
}

/// Makes `images` the set new threads attach to, and registers the hooks with nativ64.
pub(crate) fn install(images: ThreadImages) {
    *IMAGES.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(images));
    nativ64::process::set_thread_hooks(attach, detach);
}

struct Guard {
    images: Arc<ThreadImages>,
    // Dropped in this order: the TLS blocks, then the TEB.
    _tls: Option<ThreadTls>,
    _teb: Teb,
}

fn notify(m: &Module, reason: u32) {
    if let Some(i) = &m.tls {
        // SAFETY: the TEB and TLS of this thread are installed; the callbacks are guest code.
        unsafe { tls::run_callbacks_reason(i, m.base, reason) };
    }
    if let Some(main) = m.dll_main {
        if !nativ64::process::thread_calls_disabled(m.base as usize) {
            // SAFETY: the entry point of a mapped DLL is a DllMain.
            let f: extern "win64" fn(u64, u32, usize) -> i32 =
                unsafe { std::mem::transmute(main as usize) };
            f(m.base, reason, 0);
        }
    }
}

/// Runs on a new thread: TEB, TLS, then each image's thread-attach notification in load order.
/// Returns an opaque guard for [`detach`], or null when nothing could be set up.
pub(crate) fn attach() -> *mut c_void {
    attach_with(None)
}

fn attach_with(extra: Option<&(usize, TlsInfo)>) -> *mut c_void {
    let images = current(extra);
    crate::fault::setup_thread();
    let Ok((lo, hi)) = crate::image::current_stack() else {
        return std::ptr::null_mut();
    };
    let Ok(teb) = teb::install_for_current_thread(hi, lo) else {
        return std::ptr::null_mut();
    };
    let mut block =
        (!images.tls_images.is_empty()).then(|| unsafe { ThreadTls::new(&images.tls_images) });
    if let Some(b) = block.as_mut() {
        teb.set_tls_pointer(b.array());
    }
    for m in &images.modules {
        notify(m, DLL_THREAD_ATTACH);
    }
    Box::into_raw(Box::new(Guard {
        images,
        _tls: block,
        _teb: teb,
    }))
    .cast()
}

/// Runs on the thread after its start routine: thread-detach notifications in reverse order,
/// then the TLS blocks and the TEB are freed. A null guard does nothing.
pub(crate) fn detach(guard: *mut c_void) {
    if guard.is_null() {
        return;
    }
    // SAFETY: `guard` comes from `attach` on this thread and is released once.
    let g = unsafe { Box::from_raw(guard.cast::<Guard>()) };
    for m in g.images.modules.iter().rev() {
        notify(m, DLL_THREAD_DETACH);
    }
    drop(g);
}

/// Runs `f` on the calling host thread as a title thread: a TEB, static TLS and the thread
/// notifications for its time, taken back after. Also before `run_main` (a TEB and the modules
/// loaded so far: a renderer's library loaded at its start). False, without running `f`, when the
/// thread could not be set up.
#[cfg(feature = "vkx")]
pub(crate) fn adopt(f: &mut dyn FnMut()) -> bool {
    adopt_with(None, f)
}

/// [`adopt`], with `extra`'s static TLS too (a module whose `DllMain` runs in `f`).
pub(crate) fn adopt_with(extra: Option<&(usize, TlsInfo)>, f: &mut dyn FnMut()) -> bool {
    let guard = attach_with(extra);
    if guard.is_null() {
        return false;
    }
    f();
    detach(guard);
    true
}
