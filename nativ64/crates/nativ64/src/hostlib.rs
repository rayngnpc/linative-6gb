//! Host shared libraries opened at run time (`dlopen`), so that a missing one turns a feature
//! off instead of keeping the program from starting. Used for the sound server client
//! (`libpulse`) and the Opus decoder (`libopus`).

use std::ffi::{c_void, CString};

/// An open library; it stays loaded for the life of the process (never `dlclose`d, so symbols
/// taken from it stay valid).
#[derive(Clone, Copy)]
pub struct Lib(*mut c_void);

// SAFETY: a dlopen handle may be used from any thread.
unsafe impl Send for Lib {}
unsafe impl Sync for Lib {}

impl Lib {
    /// The first of `names` that opens, or the last error text.
    pub fn open(names: &[&str]) -> Result<Lib, String> {
        let mut last = String::from("no name given");
        for name in names {
            let c = CString::new(*name).map_err(|e| e.to_string())?;
            // SAFETY: a NUL-terminated name; RTLD_NOW reports missing symbols here.
            let h = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if !h.is_null() {
                return Ok(Lib(h));
            }
            last = dl_error().unwrap_or_else(|| format!("{name}: not found"));
        }
        Err(last)
    }

    /// The address of `name`, or an error naming it.
    pub fn sym(&self, name: &str) -> Result<*mut c_void, String> {
        let c = CString::new(name).map_err(|e| e.to_string())?;
        // SAFETY: a live handle and a NUL-terminated name.
        let p = unsafe { libc::dlsym(self.0, c.as_ptr()) };
        if p.is_null() {
            Err(format!("{name}: {}", dl_error().unwrap_or_default()))
        } else {
            Ok(p)
        }
    }
}

fn dl_error() -> Option<String> {
    // SAFETY: dlerror returns NULL or a NUL-terminated string owned by libc.
    let e = unsafe { libc::dlerror() };
    (!e.is_null()).then(|| {
        unsafe { std::ffi::CStr::from_ptr(e) }
            .to_string_lossy()
            .into_owned()
    })
}

/// Takes the symbol `$name` of `$lib` as the function pointer type of the field it fills.
macro_rules! host_fn {
    ($lib:expr, $name:literal) => {{
        let p = $lib.sym($name)?;
        // SAFETY: the caller's field type is the C prototype of `$name`.
        unsafe { std::mem::transmute::<*mut std::ffi::c_void, _>(p) }
    }};
}
pub(crate) use host_fn;
