//! Win32's allocated error strings. LocalFree accepts only buffers this API
//! returned, not arbitrary guest heap addresses.
use crate::api_ms_win_core_errorhandling::set_last_error;
use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

static MESSAGES: LazyLock<Mutex<HashMap<usize, Box<[u8]>>>> = LazyLock::new(Default::default);

fn text(code: u32) -> Option<&'static str> {
    Some(match code {
        0 => "The operation completed successfully.",
        1 => "Incorrect function.",
        2 => "The system cannot find the file specified.",
        3 => "The system cannot find the path specified.",
        5 => "Access is denied.",
        6 => "The handle is invalid.",
        8 => "Not enough memory resources are available to process this command.",
        14 => "Not enough storage is available to complete this operation.",
        18 => "There are no more files.",
        32 => "The process cannot access the file because it is being used by another process.",
        50 => "The request is not supported.",
        80 => "The file exists.",
        87 => "The parameter is incorrect.",
        122 => "The data area passed to a system call is too small.",
        126 => "The specified module could not be found.",
        127 => "The specified procedure could not be found.",
        183 => "Cannot create a file when that file already exists.",
        234 => "More data is available.",
        259 => "No more data is available.",
        995 => "The I/O operation has been aborted because of either a thread exit or an application request.",
        1168 => "Element not found.",
        1460 => "This operation returned because the timeout period expired.",
        _ => return None,
    })
}

pub mod format {
    use super::*;
    win32! {
        module "api-ms-win-core-localization" => "kernel32";
        Native fn FormatMessageA(flags: u32, _source: usize, code: u32, _lang: u32,
                                  buf: *mut u8, size: u32, _args: usize) -> u32 {
            if buf.is_null() || flags & 0x1000 == 0 || flags & 0x400 != 0 {
                set_last_error(87); return 0;
            }
            let code = if code >> 16 == 0x8007 { code & 0xffff } else { code };
            let Some(t) = text(code) else { set_last_error(317); return 0; };
            let mut msg = t.as_bytes().to_vec();
            if flags & 0xff == 0 { msg.extend_from_slice(b"\r\n"); }
            let count = msg.len() as u32;
            msg.push(0);
            if flags & 0x100 != 0 {
                if size > 128 * 1024 { set_last_error(8); return 0; }
                msg.resize(msg.len().max(size as usize), 0);
                let mut owned = msg.into_boxed_slice();
                let ptr = owned.as_mut_ptr();
                MESSAGES.lock().unwrap_or_else(|e| e.into_inner()).insert(ptr as usize, owned);
                buf.cast::<*mut u8>().write_unaligned(ptr);
            } else {
                if size <= count { set_last_error(122); return 0; }
                std::ptr::copy_nonoverlapping(msg.as_ptr(),buf,msg.len());
            }
            count
        }
    }
}

pub mod heap {
    use super::*;
    win32! {
        module "api-ms-win-core-heap" => "kernel32";
        Native fn LocalFree(handle: usize) -> usize {
            if handle == 0 || MESSAGES.lock().unwrap_or_else(|e| e.into_inner()).remove(&handle).is_some() { return 0; }
            set_last_error(6);
            handle
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{format::FormatMessageA, heap::LocalFree};
    #[test]
    fn allocated_and_caller_owned_messages() {
        unsafe {
            let mut message: *mut u8 = std::ptr::null_mut();
            let n = FormatMessageA(
                0x1300,
                0,
                0x80070005,
                0,
                (&mut message as *mut *mut u8).cast(),
                0,
                0,
            );
            assert_eq!(
                std::slice::from_raw_parts(message, n as usize + 1),
                b"Access is denied.\r\n\0"
            );
            assert_eq!(LocalFree(message as usize), 0);
            assert_eq!(LocalFree(1), 1);
            let mut buf = [0xffu8; 64];
            assert_eq!(FormatMessageA(0x1000, 0, 87, 0, buf.as_mut_ptr(), 3, 0), 0);
            assert_eq!(buf[0], 0xff);
            assert!(FormatMessageA(0x1000, 0, 87, 0, buf.as_mut_ptr(), 64, 0) > 0);
            assert_eq!(
                FormatMessageA(0x1000, 0, u32::MAX, 0, buf.as_mut_ptr(), 64, 0),
                0
            );
        }
    }
}
