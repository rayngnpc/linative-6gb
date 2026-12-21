//! Locale queries. The host reports a fixed `en-US` user, system and UI locale (LCID 0x0409,
//! geographic region `US`); nothing is read from the Linux environment yet. The values live in
//! the constants below so a later configuration layer has one place to override.

use crate::api_ms_win_core_errorhandling::set_last_error;

const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;

/// The user/system default locale name and its LCID.
pub(crate) const DEFAULT_LOCALE_NAME: &str = "en-US";
pub(crate) const DEFAULT_LCID: u32 = 0x0409;
/// The invariant locale (empty name).
const INVARIANT_LCID: u32 = 0x007f;
/// ISO 3166-1 alpha-2 code of the default geographic region.
const DEFAULT_GEO_NAME: &str = "US";
/// `LOCALE_NAME_SYSTEM_DEFAULT`.
const SYSTEM_DEFAULT_NAME: &str = "!x-sys-default-locale";

/// Copies `s` plus a NUL into `buf` (`len` UTF-16 units) the way the locale getters do:
/// `len == 0` only reports the size, a short buffer fails with `ERROR_INSUFFICIENT_BUFFER`.
/// Returns the size in characters, NUL included, or 0.
unsafe fn copy_name(s: &str, buf: *mut u16, len: i32) -> i32 {
    let need = s.encode_utf16().count() + 1;
    if len < 0 || (len > 0 && buf.is_null()) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if len == 0 {
        return need as i32;
    }
    if (len as usize) < need {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    for (i, u) in s.encode_utf16().enumerate() {
        buf.add(i).write_unaligned(u);
    }
    buf.add(need - 1).write_unaligned(0);
    need as i32
}

/// Reads a NUL-terminated UTF-16 string (bounded, so a missing terminator cannot run away).
unsafe fn read_wstr(p: *const u16) -> Option<String> {
    let mut v = Vec::new();
    for i in 0..256 {
        let u = p.add(i).read_unaligned();
        if u == 0 {
            return String::from_utf16(&v).ok();
        }
        v.push(u);
    }
    None
}

win32! {
    module "api-ms-win-core-localization" => "kernel32";
    Native fn GetCPInfo(cp: u32, out: *mut u8) -> i32 {
        let size = match cp { 0 | 1 | 3 | 1252 => 1u32, 65001 => 4, _ => 0 };
        if out.is_null() || size == 0 { set_last_error(ERROR_INVALID_PARAMETER); return 0; }
        // CPINFO: DWORD MaxCharSize, BYTE DefaultChar[2], LeadByte[12], padding.
        std::ptr::write_bytes(out, 0, 20);
        out.cast::<u32>().write_unaligned(size);
        *out.add(4) = b'?';
        1
    }
    Native fn GetLocaleInfoEx(locale: *const u16, field: u32, out: *mut u16, len: i32) -> i32 {
        let id = LocaleNameToLCID(locale, 0);
        if id == 0 { return 0; }
        let invariant = id == INVARIANT_LCID;
        let value = match field & !0xe000_0000 {
            1 => if invariant { "007f" } else { "0409" },
            2 => if invariant { "Invariant Language (Invariant Country)" } else { "English (United States)" },
            3 => if invariant { "IVL" } else { "ENU" },
            5 => "1", 6 => "United States", 7 => "USA", 0x0b => "437",
            0x0c => ",", 0x0e => ".", 0x0f => ",", 0x10 => "3;0", 0x11 => "2", 0x12 => "1",
            0x13 => "0123456789", 0x14 => "$", 0x15 => "USD", 0x16 => ".", 0x17 => ",",
            0x18 => "3;0", 0x19 | 0x1a => "2", 0x1b | 0x1c => "0", 0x1d => "/", 0x1e => ":",
            0x1f => "M/d/yyyy", 0x20 => "dddd, MMMM d, yyyy", 0x28 => "AM", 0x29 => "PM",
            0x50 => "", 0x51 => "-", 0x59 => "en", 0x5a => "US",
            0x5c => if invariant { "" } else { DEFAULT_LOCALE_NAME },
            0x1001 => "English", 0x1002 => "United States", 0x1004 => "1252", 0x1003 => "h:mm:ss tt",
            _ => { set_last_error(1004); return 0; }
        };
        if field & 0x2000_0000 == 0 { return copy_name(value, out, len); }
        let number = if field & 0xffff == 1 { id } else if let Ok(n) = value.parse::<u32>() { n } else {
            set_last_error(1004); return 0;
        };
        if len == 0 { return 2; }
        if len < 2 || out.is_null() { set_last_error(ERROR_INSUFFICIENT_BUFFER); return 0; }
        out.cast::<u32>().write_unaligned(number);
        2
    }
    Native fn LCMapStringEx(locale: *const u16, flags: u32, src: *const u16, n: i32, out: *mut u16,
                             len: i32, version: usize, reserved: usize, param: isize) -> i32 {
        if src.is_null() || n == 0 || n < -1 || len < 0 || (len != 0 && out.is_null())
            || version != 0 || reserved != 0 || param != 0 || LocaleNameToLCID(locale, 0) == 0 {
            set_last_error(ERROR_INVALID_PARAMETER); return 0;
        }
        let text = if n == -1 {
            let Some(s) = crate::handles::name_w(src) else { set_last_error(ERROR_INVALID_PARAMETER); return 0; };
            s
        } else { String::from_utf16_lossy(std::slice::from_raw_parts(src, n as usize)) };
        let mapped = match flags & !0x01000000 {
            0x100 => text.to_lowercase(), 0x200 => text.to_uppercase(),
            _ => { set_last_error(1004); return 0; }
        };
        let mut units: Vec<u16> = mapped.encode_utf16().collect();
        if n == -1 { units.push(0); }
        if len == 0 { return units.len() as i32; }
        if (len as usize) < units.len() { set_last_error(ERROR_INSUFFICIENT_BUFFER); return 0; }
        std::ptr::copy_nonoverlapping(units.as_ptr(), out, units.len());
        units.len() as i32
    }
    // The user's locale name, e.g. `en-US`.
    Native fn GetUserDefaultLocaleName(name: *mut u16, len: i32) -> i32 {
        copy_name(DEFAULT_LOCALE_NAME, name, len)
    }
    // The user's geographic region as a two-letter code, e.g. `US`.
    Native fn GetUserDefaultGeoName(geo_name: *mut u16, count: i32) -> i32 {
        if count != 0 && geo_name.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        copy_name(DEFAULT_GEO_NAME, geo_name, count)
    }
    // NULL is the user default, `!x-sys-default-locale` the system default, "" the invariant.
    // Only en-US (and its neutral `en`) are known; anything else is an invalid parameter.
    Native fn LocaleNameToLCID(name: *const u16, _flags: u32) -> u32 {
        if name.is_null() {
            return DEFAULT_LCID;
        }
        let Some(n) = read_wstr(name) else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        if n.is_empty() {
            INVARIANT_LCID
        } else if n.eq_ignore_ascii_case(DEFAULT_LOCALE_NAME)
            || n.eq_ignore_ascii_case(SYSTEM_DEFAULT_NAME)
            || n.eq_ignore_ascii_case("en")
        {
            DEFAULT_LCID
        } else {
            set_last_error(ERROR_INVALID_PARAMETER);
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api_ms_win_core_errorhandling::GetLastError;

    fn w(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    #[test]
    fn sdk_locale_and_ctypes() {
        use crate::api_ms_win_core_string::{CompareStringEx, GetStringTypeW};
        unsafe {
            let a = w("aF9 "); let b = w("AF9 "); let mut words = [0u16; 5];
            let lang = std::ptr::null();
            assert_eq!(CompareStringEx(lang, 1, a.as_ptr(), -1, b.as_ptr(), 4, 0, 0, 0), 2);
            assert_eq!(GetStringTypeW(1, a.as_ptr(), -1, words.as_mut_ptr()), 1);
            assert_eq!(words, [0x382,0x381,0x284,0x248,0x220]);
            assert_eq!(LCMapStringEx(lang,0x200,a.as_ptr(),-1,words.as_mut_ptr(),4,0,0,0),0);
            assert_eq!(LCMapStringEx(lang,0x200,a.as_ptr(),-1,words.as_mut_ptr(),5,0,0,0),5);
            assert_eq!(words.as_slice(), b.as_slice());
            assert_eq!(GetLocaleInfoEx(lang, 0x20001004, words.as_mut_ptr(), 2), 2);
            assert_eq!(&words[..2], &[1252,0]);
            let mut cp = [0xffu8; 21];
            assert_eq!(GetCPInfo(65001, cp.as_mut_ptr()),1);
            assert_eq!((&cp[..5],cp[20]), (&[4,0,0,0,63][..],0xff));
            assert_eq!(GetCPInfo(12345,cp.as_mut_ptr()),0);
        }
    }

    #[test]
    fn locale_name() {
        unsafe {
            let mut b = [0xffffu16; 16];
            assert_eq!(GetUserDefaultLocaleName(b.as_mut_ptr(), 16), 6);
            assert_eq!(&b[..6], &w("en-US")[..]);
            assert_eq!(GetUserDefaultLocaleName(std::ptr::null_mut(), 0), 6);
            assert_eq!(GetUserDefaultLocaleName(b.as_mut_ptr(), 5), 0);
            assert_eq!(GetLastError(), 122);
            assert_eq!(GetUserDefaultLocaleName(std::ptr::null_mut(), 5), 0);
            assert_eq!(GetLastError(), 87);
        }
    }

    #[test]
    fn geo_name() {
        unsafe {
            let mut b = [0xffffu16; 4];
            assert_eq!(GetUserDefaultGeoName(b.as_mut_ptr(), 4), 3);
            assert_eq!(&b[..3], &w("US")[..]);
            assert_eq!(GetUserDefaultGeoName(std::ptr::null_mut(), 0), 3);
            assert_eq!(GetUserDefaultGeoName(b.as_mut_ptr(), 2), 0);
            assert_eq!(GetLastError(), 122);
            assert_eq!(GetUserDefaultGeoName(std::ptr::null_mut(), 3), 0);
            assert_eq!(GetLastError(), 87);
        }
    }

    #[test]
    fn name_to_lcid() {
        unsafe {
            assert_eq!(LocaleNameToLCID(std::ptr::null(), 0), 0x0409);
            assert_eq!(LocaleNameToLCID(w("EN-us").as_ptr(), 0), 0x0409);
            assert_eq!(
                LocaleNameToLCID(w("!x-sys-default-locale").as_ptr(), 0),
                0x0409
            );
            assert_eq!(LocaleNameToLCID(w("").as_ptr(), 0), 0x7f);
            assert_eq!(LocaleNameToLCID(w("xx-YY").as_ptr(), 0), 0);
            assert_eq!(GetLastError(), 87);
        }
    }
}
