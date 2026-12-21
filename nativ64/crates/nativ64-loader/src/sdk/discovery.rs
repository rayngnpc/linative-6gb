//! Optional Windows device-discovery probes for the Vulkan XeSS path. This
//! host does not expose a Windows driver store, DXGI adapter or raw device IO.
//! Report that explicitly so the SDK uses Vulkan instead of guessing an adapter.
use nativ64::api_ms_win_core_errorhandling::set_last_error;
use std::ffi::c_void;

const CR_NO_SUCH_DEVNODE: u32 = 0x0d;
const CR_INVALID_POINTER: u32 = 3;
const CR_BUFFER_SMALL: u32 = 0x1a;
const CR_FAILURE: u32 = 0x13;

pub(super) fn lookup(module: &str, name: &str) -> Option<u64> {
    let address = match (module, name) {
        ("setupapi" | "api-ms-win-devices-config", "CM_Locate_DevNodeW") => locate as *const (),
        ("setupapi" | "api-ms-win-devices-config", "CM_Get_Device_ID_List_SizeW") => {
            list_size as *const ()
        }
        ("setupapi" | "api-ms-win-devices-config", "CM_Get_Device_ID_ListW") => list as *const (),
        ("setupapi", "SetupGetInfDriverStoreLocationW") => driver_store as *const (),
        ("api-ms-win-devices-config", "CM_MapCrToWin32Err") => map_result as *const (),
        ("api-ms-win-devices-config", "CM_Get_DevNode_PropertyW") => property as *const (),
        ("api-ms-win-core-io", "DeviceIoControl") => device_io as *const (),
        ("dxgi", "CreateDXGIFactory1") => no_dxgi as *const (),
        ("api-ms-win-crt-math", "_dclass" | "_ldclass") => dclass as *const (),
        ("api-ms-win-crt-math", "_fdclass") => fdclass as *const (),
        ("user32", "GetClientRect") => client_rect as *const (),
        ("user32", "MonitorFromWindow") => monitor as *const (),
        ("user32", "GetMonitorInfoA") => monitor_info as *const (),
        ("user32", "EnumDisplaySettingsA") => display_settings as *const (),
        ("ole32", "IIDFromString") => iid_from_string as *const (),
        ("kernel32", "SetThreadDescription") => thread_description as *const (),
        ("advapi32", "EventActivityIdControl") => activity as *const (),
        _ => return None,
    };
    Some(address as u64)
}

unsafe extern "win64" fn locate(node: *mut u32, _: *const u16, _: u32) -> u32 {
    if node.is_null() {
        return CR_INVALID_POINTER;
    }
    *node = 0;
    CR_NO_SUCH_DEVNODE
}
// There is no PnP configuration manager here, so a device list cannot be made: the calls fail. A successful empty
// list is worse: XeSS (libxess.dll 2023-11-14, libxess.dll+0x1f66a0) asks for the display adapter class's device IDs
// when Vulkan shows an Intel GPU (looking for the Intel driver's own XeSS in its driver store), handles a failure or a
// size of 0, and otherwise walks its parsed list as if it held a node: an empty one read 0x3a0 and stopped the game
// at XeSS's first dispatch on a machine with an Intel iGPU beside the card (bench RTX 3060 with a Core Ultra 9 285K).
unsafe extern "win64" fn list_size(n: *mut u32, _: *const u16, _: u32) -> u32 {
    if n.is_null() {
        return CR_INVALID_POINTER;
    }
    *n = 0;
    CR_FAILURE
}
unsafe extern "win64" fn list(_: *const u16, buf: *mut u16, n: u32, _: u32) -> u32 {
    if buf.is_null() {
        return CR_INVALID_POINTER;
    }
    if n >= 2 {
        std::ptr::write_bytes(buf, 0, 2); // whoever reads it anyway finds an empty MULTI_SZ
    }
    CR_FAILURE
}
extern "win64" fn property(
    _: u32,
    _: *const c_void,
    _: *mut u32,
    _: *mut u8,
    _: *mut u32,
    _: u32,
) -> u32 {
    CR_NO_SUCH_DEVNODE
}
extern "win64" fn map_result(code: u32, default: u32) -> u32 {
    match code {
        0 => 0,
        CR_INVALID_POINTER => 487,
        CR_NO_SUCH_DEVNODE => 433,
        CR_BUFFER_SMALL => 122,
        _ => default,
    }
}
extern "win64" fn driver_store(
    _: *const u16,
    _: *const c_void,
    _: *const u16,
    _: *mut u16,
    _: u32,
    _: *mut u32,
) -> i32 {
    set_last_error(2);
    0
}
unsafe extern "win64" fn device_io(
    _: usize,
    _: u32,
    _: *const c_void,
    _: u32,
    _: *mut c_void,
    _: u32,
    returned: *mut u32,
    _: *mut c_void,
) -> i32 {
    if !returned.is_null() {
        *returned = 0;
    }
    set_last_error(50);
    0
}
unsafe extern "win64" fn no_dxgi(_: *const c_void, out: *mut *mut c_void) -> i32 {
    if out.is_null() {
        return 0x80004003u32 as i32;
    }
    *out = std::ptr::null_mut();
    0x887a0004u32 as i32 // DXGI_ERROR_UNSUPPORTED
}

fn class(kind: std::num::FpCategory) -> i16 {
    use std::num::FpCategory::*;
    match kind {
        Nan => 2,
        Infinite => 1,
        Zero => 0,
        Normal => -1,
        Subnormal => -2,
    }
}
extern "win64" fn dclass(v: f64) -> i16 {
    class(v.classify())
}
extern "win64" fn fdclass(v: f32) -> i16 {
    class(v.classify())
}
unsafe extern "win64" fn thread_description(thread: usize, name: *const u16) -> i32 {
    if thread != usize::MAX - 1 {
        return 0x80070006u32 as i32;
    }
    let Some(name) = nativ64::handles::name_w(name) else {
        return 0x80070057u32 as i32;
    };
    let mut buf = [0u8; 16];
    let n = name.len().min(15);
    buf[..n].copy_from_slice(&name.as_bytes()[..n]);
    if libc::pthread_setname_np(libc::pthread_self(), buf.as_ptr().cast()) == 0 {
        0
    } else {
        0x80070057u32 as i32
    }
}
unsafe extern "win64" fn client_rect(window: usize, out: *mut [i32; 4]) -> i32 {
    if let Some((w, h)) = nativ64::windowing::window_client_size(window).filter(|_| !out.is_null())
    {
        out.write_unaligned([0, 0, w, h]);
        return 1;
    }
    set_last_error(1400);
    0
}
// There is no Win32 HMONITOR on the isolated Vulkan device.
extern "win64" fn monitor(_: usize, _: u32) -> usize {
    0
}
extern "win64" fn monitor_info(_: usize, _: *mut c_void) -> i32 {
    set_last_error(6);
    0
}
extern "win64" fn display_settings(_: usize, _: u32, _: *mut c_void) -> i32 {
    set_last_error(50);
    0
}
extern "win64" fn activity(_: u32, _: *mut c_void) -> u32 {
    50
} // No ETW activity provider.
unsafe extern "win64" fn iid_from_string(text: *const u16, out: *mut [u8; 16]) -> i32 {
    const INVALID: i32 = 0x800401f3u32 as i32;
    if out.is_null() {
        return 0x80070057u32 as i32;
    }
    if text.is_null() {
        out.write_unaligned([0; 16]);
        return 0;
    }
    let Some(s) = nativ64::handles::name_w(text) else {
        return INVALID;
    };
    if s.len() != 38
        || !s.is_ascii()
        || !s.starts_with('{')
        || !s.ends_with('}')
        || [9, 14, 19, 24].iter().any(|&i| s.as_bytes()[i] != b'-')
    {
        return INVALID;
    }
    let digits = s[1..37].replace('-', "");
    if digits.len() != 32 {
        return INVALID;
    }
    let mut bytes = [0u8; 16];
    for (i, b) in bytes.iter_mut().enumerate() {
        let Ok(value) = u8::from_str_radix(&digits[2 * i..2 * i + 2], 16) else {
            return INVALID;
        };
        *b = value;
    }
    bytes[..4].reverse();
    bytes[4..6].reverse();
    bytes[6..8].reverse();
    out.write_unaligned(bytes);
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::{null, null_mut};
    #[test]
    fn no_windows_devices_are_advertised() {
        let mut size = 0;
        let mut out = [44u16; 3];
        let mut factory = 1usize as *mut c_void;
        unsafe {
            // No PnP manager: the device ID list fails (libxess walks a successful empty list as if it held a node).
            assert_eq!(list_size(&mut size, null(), 0), CR_FAILURE);
            assert_eq!(size, 0);
            assert_eq!(list(null(), out.as_mut_ptr(), 3, 0), CR_FAILURE);
            assert_eq!(out, [0, 0, 44]);
            assert_eq!(list(null(), out.as_mut_ptr(), 0, 0), CR_FAILURE);
            assert!(no_dxgi(null(), &mut factory) < 0);
            assert!(factory.is_null());
            assert_eq!(
                device_io(0, 0, null(), 0, null_mut(), 0, &mut size, null_mut()),
                0
            );
            assert_eq!(size, 0);
        }
        assert_eq!(lookup("unrelated", "DeviceIoControl"), None);
    }
}
