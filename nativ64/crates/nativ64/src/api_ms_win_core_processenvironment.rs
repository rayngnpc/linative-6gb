use crate::api_ms_win_core_errorhandling::set_last_error;
use crate::api_ms_win_crt_runtime::full_command_line;
use std::ffi::{c_char, CStr};
use std::sync::Mutex;

const ERROR_SUCCESS: u32 = 0;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_ENVVAR_NOT_FOUND: u32 = 203;

/// The title's environment variables, `(name, value)`. It starts empty (the host's variables
/// are not the title's); names compare ignoring ASCII case.
static VARIABLES: Mutex<Vec<(Vec<u8>, Vec<u8>)>> = Mutex::new(Vec::new());

/// The name at `p`; `None` (with the last error set) when null, empty or holding a `=`.
///
/// # Safety
/// `p` is null or a NUL-terminated string.
unsafe fn variable_name<'a>(p: *const c_char) -> Option<&'a [u8]> {
    let name = (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_bytes());
    let name = name.filter(|n| !n.is_empty() && !n.contains(&b'='));
    if name.is_none() {
        set_last_error(ERROR_INVALID_PARAMETER);
    }
    name
}

win32! {
    module "api-ms-win-core-processenvironment" => "kernel32";
    Native fn GetCurrentDirectoryW(cap: u32, out: *mut u16) -> u32 {
        crate::api_ms_win_core_file_extra::path_out(Ok("D:\\".into()), out, cap, std::ptr::null_mut())
    }
    Native fn SetCurrentDirectoryW(path: *const u16) -> i32 {
        // The guest package root is fixed. Never change cwd for concurrent host threads.
        match crate::handles::name_w(path).as_deref() {
            Some("D:\\" | "d:\\" | "." | "\\") => 1,
            Some(_) => { set_last_error(50); 0 }
            None => { set_last_error(ERROR_INVALID_PARAMETER); 0 }
        }
    }
    // The whole command line, program name included, as the CRT startup sees it.
    Native fn GetCommandLineA() -> *const c_char {
        full_command_line().0
    }
    Native fn GetCommandLineW() -> *const u16 {
        full_command_line().1
    }
    // The value's length when it fits `size` with its NUL, else the size it needs.
    Native fn GetEnvironmentVariableA(name: *const c_char, buf: *mut u8, size: u32) -> u32 {
        let Some(name) = variable_name(name) else {
            return 0;
        };
        let vars = VARIABLES.lock().unwrap_or_else(|e| e.into_inner());
        let Some((_, v)) = vars.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)) else {
            set_last_error(ERROR_ENVVAR_NOT_FOUND);
            return 0;
        };
        if buf.is_null() || v.len() >= size as usize {
            return v.len() as u32 + 1;
        }
        std::ptr::copy_nonoverlapping(v.as_ptr(), buf, v.len());
        *buf.add(v.len()) = 0;
        // So that a caller can tell an empty value from a failure.
        set_last_error(ERROR_SUCCESS);
        v.len() as u32
    }
    // A null value removes the variable.
    Native fn SetEnvironmentVariableA(name: *const c_char, value: *const c_char) -> i32 {
        let Some(name) = variable_name(name) else {
            return 0;
        };
        let mut vars = VARIABLES.lock().unwrap_or_else(|e| e.into_inner());
        let at = vars.iter().position(|(n, _)| n.eq_ignore_ascii_case(name));
        if value.is_null() {
            let Some(at) = at else {
                set_last_error(ERROR_ENVVAR_NOT_FOUND);
                return 0;
            };
            vars.remove(at);
            return 1;
        }
        let value = CStr::from_ptr(value).to_bytes().to_vec();
        match at {
            Some(at) => vars[at].1 = value,
            None => vars.push((name.to_vec(), value)),
        }
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrow_and_wide_agree() {
        unsafe {
            let a = std::ffi::CStr::from_ptr(GetCommandLineA())
                .to_str()
                .unwrap();
            let w = GetCommandLineW();
            let mut v = Vec::new();
            let mut i = 0;
            while *w.add(i) != 0 {
                v.push(*w.add(i));
                i += 1;
            }
            assert_eq!(String::from_utf16(&v).unwrap(), a);
            assert_eq!(GetCommandLineA(), GetCommandLineA());
        }
    }

    #[test]
    fn environment_variables() {
        use crate::api_ms_win_core_errorhandling::GetLastError;
        for name in ["GetEnvironmentVariableA", "SetEnvironmentVariableA"] {
            assert!(crate::lookup("kernel32.dll", name).is_some());
            assert!(crate::lookup("api-ms-win-core-processenvironment-l1-1-0.dll", name).is_some());
        }
        let name = c"Nativ64_Test_Var".as_ptr();
        let host = std::env::var_os("Nativ64_Test_Var");
        let mut buf = [0xaau8; 8];
        let p = buf.as_mut_ptr();
        unsafe {
            assert_eq!(GetEnvironmentVariableA(name, p, 8), 0);
            assert_eq!(GetLastError(), ERROR_ENVVAR_NOT_FOUND);
            assert_eq!(SetEnvironmentVariableA(name, std::ptr::null()), 0);
            assert_eq!(SetEnvironmentVariableA(name, c"value".as_ptr()), 1);
            assert_eq!(std::env::var_os("Nativ64_Test_Var"), host);
            // Too small, NUL included: the needed size, nothing written.
            assert_eq!(GetEnvironmentVariableA(name, p, 5), 6);
            assert_eq!(buf[0], 0xaa);
            let other_case = c"NATIV64_TEST_VAR".as_ptr();
            assert_eq!(GetEnvironmentVariableA(other_case, p, 6), 5);
            assert_eq!(&buf[..6], b"value\0");
            assert_eq!(SetEnvironmentVariableA(other_case, c"".as_ptr()), 1);
            assert_eq!(GetEnvironmentVariableA(name, p, 8), 0);
            assert_eq!(GetLastError(), ERROR_SUCCESS);
            assert_eq!(SetEnvironmentVariableA(name, std::ptr::null()), 1);
            assert_eq!(GetEnvironmentVariableA(name, p, 8), 0);
            assert_eq!(SetEnvironmentVariableA(c"a=b".as_ptr(), name), 0);
            assert_eq!(GetLastError(), ERROR_INVALID_PARAMETER);
        }
    }
}
