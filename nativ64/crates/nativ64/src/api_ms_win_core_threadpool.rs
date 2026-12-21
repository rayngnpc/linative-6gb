//! Default Win32 work pool. Guest callbacks require their own TEB and static TLS.
//! Each submit owns a reference, so closing the handle does not cancel queued work.
use crate::api_ms_win_core_errorhandling::set_last_error;
use crate::api_ms_win_core_libraryloader::FreeLibrary;
use std::ffi::c_void;
use std::sync::Arc;

pub type Callback = unsafe extern "win64" fn(*mut Instance, *mut c_void, *const Work);
pub struct Work {
    callback: Callback,
    context: usize,
}
pub struct Instance {
    release: Vec<usize>,
}

win32! {
    module "api-ms-win-core-threadpool" => "kernel32";
    Native fn CreateThreadpoolWork(callback: Option<Callback>, context: *mut c_void, env: *const c_void) -> *const Work {
        let Some(callback) = callback else {
            set_last_error(87); // ERROR_INVALID_PARAMETER
            return std::ptr::null();
        };
        if !env.is_null() {
            set_last_error(50); // ERROR_NOT_SUPPORTED: no custom pools or cleanup groups.
            return std::ptr::null();
        }
        Arc::into_raw(Arc::new(Work { callback, context: context as usize }))
    }
    Native fn SubmitThreadpoolWork(work: *const Work) {
        if work.is_null() { return; }
        // The caller must own an open handle until Submit returns. Transfer
        // only the extra reference to the worker, not the handle's reference.
        Arc::increment_strong_count(work);
        let job = Arc::from_raw(work);
        if let Err(e) = crate::process::run_on_guest_pool(move || {
            let mut instance = Instance { release: Vec::new() };
            (job.callback)(&mut instance, job.context as *mut c_void, Arc::as_ptr(&job));
            for handle in instance.release {
                FreeLibrary(handle);
            }
        }) {
            // The pool retains the job for the next available worker.
            eprintln!("nativ64: SubmitThreadpoolWork: could not start a worker: {e}");
        }
    }
    Native fn FreeLibraryWhenCallbackReturns(instance: *mut Instance, module: usize) {
        if let Some(instance) = instance.as_mut() {
            instance.release.push(module);
        }
    }
    Native fn CloseThreadpoolWork(work: *const Work) {
        if !work.is_null() { drop(Arc::from_raw(work)); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{mpsc, Mutex};
    use std::time::Duration;

    struct Context {
        start: Mutex<()>,
        tx: mpsc::Sender<(usize, std::thread::ThreadId)>,
    }

    unsafe extern "win64" fn callback(
        instance: *mut Instance,
        ctx: *mut c_void,
        work: *const Work,
    ) {
        // One context reference per submission, independent of the test thread.
        let context = Arc::from_raw(ctx.cast::<Context>());
        drop(context.start.lock().unwrap_or_else(|e| e.into_inner()));
        let module = crate::api_ms_win_core_libraryloader::GetModuleHandleA(c"kernel32".as_ptr());
        FreeLibraryWhenCallbackReturns(instance, module);
        if (*work).context == ctx as usize
            && (*instance).release.as_slice() == [module]
            && module != 0
        {
            let _ = context
                .tx
                .send((work as usize, std::thread::current().id()));
        }
    }

    #[test]
    fn closing_does_not_cancel_submissions() {
        let (tx, rx) = mpsc::channel();
        let ctx = Arc::new(Context {
            start: Mutex::new(()),
            tx,
        });
        let hold = ctx.start.lock().unwrap();
        unsafe {
            let raw = Arc::as_ptr(&ctx);
            let work =
                CreateThreadpoolWork(Some(callback), raw.cast_mut().cast(), std::ptr::null());
            assert!(!work.is_null());
            for _ in 0..2 {
                Arc::increment_strong_count(raw);
                SubmitThreadpoolWork(work);
            }
            CloseThreadpoolWork(work);
            drop(hold);
            for _ in 0..2 {
                let (ptr, thread) = rx.recv_timeout(Duration::from_secs(5)).unwrap();
                assert_eq!(ptr, work as usize);
                assert_ne!(thread, std::thread::current().id());
            }
        }
    }
}
