//! Desktop file queries and copies used by the C++ runtime. The guest sees
//! a package root and a private writable overlay. Never change the host cwd.
use crate::api_ms_win_core_errorhandling::set_last_error;
use crate::{handles, paths};
use std::ffi::c_void;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::PathBuf;

const INVALID: u32 = 87;
const DENIED: u32 = 5;
const UNSUPPORTED: u32 = 50;
const MISSING: u32 = 2;

fn fail(error: u32) -> i32 {
    set_last_error(error);
    0
}

fn error(e: std::io::Error) -> u32 {
    match e.kind() {
        std::io::ErrorKind::AlreadyExists => 80,
        std::io::ErrorKind::NotFound => MISSING,
        std::io::ErrorKind::PermissionDenied => DENIED,
        _ => 31,
    }
}

fn overlay(path: &str) -> Result<PathBuf, u32> {
    if path.starts_with('/') || path.split(['/', '\\']).any(|s| s == "..") {
        return Err(DENIED);
    }
    let target = paths::map_write_path(path).ok_or(INVALID)?;
    if !target.starts_with(paths::write_dir()) {
        return Err(DENIED);
    }
    let mut at = paths::write_dir();
    for component in target.strip_prefix(&at).unwrap().components() {
        at.push(component);
        if at.is_symlink() {
            return Err(DENIED);
        }
    }
    Ok(target)
}

fn copy(from: &str, to: &str, exclusive: bool) -> Result<(), u32> {
    let src = overlay(from)
        .ok()
        .filter(|p| p.exists())
        .unwrap_or_else(|| paths::map_read_path(from));
    let dst = overlay(to)?;
    if !paths::is_under_any(&src, &[paths::write_dir()])
        && !paths::is_under_any(&src, &paths::package_dirs())
    {
        return Err(DENIED);
    }
    let mut input = std::fs::File::open(src).map_err(error)?;
    let meta = input.metadata().map_err(error)?;
    if !meta.is_file() {
        return Err(DENIED);
    }
    let mut output = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .create_new(exclusive)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .mode(0o600)
        .open(dst)
        .map_err(error)?;
    let other = output.metadata().map_err(error)?;
    if !other.is_file()
        || other.nlink() != 1
        || (other.dev(), other.ino()) == (meta.dev(), meta.ino())
    {
        return Err(DENIED);
    }
    output.set_len(0).map_err(error)?;
    std::io::copy(&mut input, &mut output).map_err(error)?;
    Ok(())
}

fn guest_name(fd: i32) -> Result<String, u32> {
    let path = std::fs::read_link(format!("/proc/self/fd/{fd}")).map_err(error)?;
    for (drive, root) in std::iter::once(('T', paths::write_dir()))
        .chain(paths::package_dirs().into_iter().map(|p| ('D', p)))
    {
        let Ok(real) = root.canonicalize() else {
            continue;
        };
        if let Ok(rel) = path.strip_prefix(real) {
            return Ok(format!(
                "{drive}:\\{}",
                rel.to_string_lossy().replace('/', "\\")
            ));
        }
    }
    Err(DENIED)
}

fn absolute(path: &str) -> Result<String, u32> {
    let bytes = path.as_bytes();
    if path.is_empty() || path.starts_with("\\\\") {
        return Err(INVALID);
    }
    let (drive, tail) = if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        (bytes[0].to_ascii_uppercase() as char, &path[2..])
    } else {
        ('D', path)
    };
    let mut parts = Vec::new();
    for part in tail.split(['/', '\\']) {
        match part {
            "" | "." => (),
            ".." => {
                parts.pop();
            }
            name => parts.push(name),
        }
    }
    let mut name = format!("{drive}:\\{}", parts.join("\\"));
    if !parts.is_empty() && path.ends_with(['/', '\\']) {
        name.push('\\');
    }
    Ok(name)
}

pub(crate) unsafe fn path_out(
    value: Result<String, u32>,
    out: *mut u16,
    cap: u32,
    file: *mut *mut u16,
) -> u32 {
    let text = match value {
        Ok(s) => s,
        Err(e) => return fail(e) as u32,
    };
    let units: Vec<_> = text.encode_utf16().collect();
    if units.len() >= cap as usize {
        return units.len() as u32 + 1;
    }
    if out.is_null() {
        return fail(INVALID) as u32;
    }
    std::ptr::copy_nonoverlapping(units.as_ptr(), out, units.len());
    *out.add(units.len()) = 0;
    if !file.is_null() {
        let pos = units.iter().rposition(|&x| x == 92).map_or(0, |i| i + 1);
        *file = if pos == units.len() {
            std::ptr::null_mut()
        } else {
            out.add(pos)
        };
    }
    units.len() as u32
}

unsafe fn file_time(p: *const u64) -> libc::timespec {
    let value = if p.is_null() { 0 } else { p.read_unaligned() };
    if value == 0 || value == u64::MAX {
        return libc::timespec {
            tv_sec: 0,
            tv_nsec: libc::UTIME_OMIT,
        };
    }
    libc::timespec {
        tv_sec: (value / 10_000_000) as i64 - 11_644_473_600,
        tv_nsec: ((value % 10_000_000) * 100) as i64,
    }
}

win32! {
    module "api-ms-win-core-file" => "kernel32";
    Native fn GetFullPathNameW(path: *const u16, cap: u32, buf: *mut u16, part: *mut *mut u16) -> u32 {
        path_out(handles::name_w(path).ok_or(INVALID).and_then(|p| absolute(&p)),buf,cap,part)
    }
    Native fn GetFinalPathNameByHandleW(h: usize, buf: *mut u16, cap: u32, flags: u32) -> u32 {
        if flags & !8 != 0 { return fail(UNSUPPORTED) as u32; }
        let name = handles::with_file(h, |f| guest_name(f.fd.as_raw_fd())).unwrap_or(Err(6));
        path_out(name.map(|n| format!("\\\\?\\{n}")),buf,cap,std::ptr::null_mut())
    }
    Native fn CreateDirectoryExW(template: *const u16, dest: *const u16, security: *const c_void) -> i32 {
        if !template.is_null() && crate::api_ms_win_core_file::GetFileAttributesW(template) == u32::MAX { return 0; }
        crate::api_ms_win_core_file::CreateDirectoryW(dest, security)
    }
    Native fn CopyFileW(from: *const u16, to: *const u16, exclusive: i32) -> i32 {
        let (Some(a), Some(b)) = (handles::name_w(from), handles::name_w(to)) else { return fail(INVALID); };
        copy(&a,&b,exclusive != 0).map_or_else(fail, |_| 1)
    }
    Native fn CopyFile2(from: *const u16, to: *const u16, params: *const u32) -> i32 {
        let flags = if params.is_null() { 0 } else {
            if *params < 32 || *params.add(1) & !1 != 0 || params.add(2).cast::<usize>().read_unaligned() != 0
                || params.add(4).cast::<usize>().read_unaligned() != 0 { return 0x80070032u32 as i32; }
            *params.add(1)
        };
        if CopyFileW(from,to,flags as i32) != 0 { return 0; }
        (0x80070000 | crate::api_ms_win_core_errorhandling::GetLastError()) as i32
    }
    // Links would alias the immutable package or escape the write overlay.
    Native fn CreateHardLinkW(_new: *const u16, _old: *const u16, _attrs: *const c_void) -> i32 { fail(UNSUPPORTED) }
    Native fn CreateSymbolicLinkW(_new: *const u16, _target: *const u16, _flags: u32) -> u8 { fail(UNSUPPORTED) as u8 }
    Native fn SetFileAttributesW(path: *const u16, attrs: u32) -> i32 {
        use std::os::unix::fs::PermissionsExt;
        if attrs & !(1|0x80|0x20) != 0 { return fail(UNSUPPORTED); }
        let Some(p) = handles::name_w(path) else { return fail(INVALID); };
        let Ok(target) = overlay(&p) else { return fail(DENIED); };
        let file = match std::fs::OpenOptions::new().read(true).custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK).open(target) {
            Ok(f) => f, Err(e) => return fail(error(e)),
        };
        let Ok(meta) = file.metadata() else { return fail(DENIED); };
        if !meta.is_file() || meta.nlink() != 1 { return fail(DENIED); }
        let mut perm = meta.permissions();
        perm.set_mode(if attrs & 1 != 0 { perm.mode() & !0o222 } else { perm.mode() | 0o200 });
        file.set_permissions(perm).map_or_else(|e| fail(error(e)), |_| 1)
    }
    Native fn SetFileTime(h: usize, created: *const u64, accessed: *const u64, written: *const u64) -> i32 {
        if !created.is_null() && created.read_unaligned() != 0 { return fail(UNSUPPORTED); }
        let times = [file_time(accessed), file_time(written)];
        handles::with_file(h, |file| {
            let fd = file.fd.as_raw_fd();
            if !guest_name(fd).is_ok_and(|s| s.starts_with("T:")) { return fail(DENIED); }
            let mut st: libc::stat = std::mem::zeroed();
            if libc::fstat(fd, &mut st) != 0 || st.st_nlink != 1 || libc::fcntl(fd,libc::F_GETFL) & libc::O_ACCMODE == libc::O_RDONLY {
                return fail(DENIED);
            }
            if libc::futimens(fd,times.as_ptr()) == 0 { 1 } else { fail(error(std::io::Error::last_os_error())) }
        }).unwrap_or(0)
    }
    Native fn GetFileInformationByHandleEx(h: usize, kind: u32, out: *mut u8, size: u32) -> i32 {
        let need = match kind { 0 => 40, 1 => 24, 9 => 8, _ => return fail(UNSUPPORTED) };
        if out.is_null() || size < need { return fail(122); }
        let mut info = [0u8;52];
        if crate::api_ms_win_core_file::GetFileInformationByHandle(h,info.as_mut_ptr()) == 0 { return 0; }
        std::ptr::write_bytes(out,0,need as usize);
        match kind {
            0 => {
                std::ptr::copy_nonoverlapping(info.as_ptr().add(4),out,24);
                std::ptr::copy_nonoverlapping(info.as_ptr().add(4),out.add(24),8);
                std::ptr::copy_nonoverlapping(info.as_ptr(),out.add(32),4);
            }
            1 => {
                let mut length = 0i64;
                if crate::api_ms_win_core_file::GetFileSizeEx(h, &mut length) == 0 { return 0; }
                let allocated = handles::with_file(h, |f| {
                    let mut st: libc::stat = std::mem::zeroed();
                    if libc::fstat(f.fd.as_raw_fd(), &mut st) == 0 { st.st_blocks * 512 } else { length }
                }).unwrap_or(length);
                out.cast::<i64>().write_unaligned(allocated);
                out.add(8).cast::<i64>().write_unaligned(length);
                std::ptr::copy_nonoverlapping(info.as_ptr().add(40),out.add(16),4);
                *out.add(21) = u8::from(info[0] & 16 != 0);
            }
            _ => std::ptr::copy_nonoverlapping(info.as_ptr(),out,4),
        }
        1
    }
    Native fn SetFileInformationByHandle(h: usize, kind: u32, data: *const u8, size: u32) -> i32 {
        if kind != 6 { return fail(UNSUPPORTED); } // FileEndOfFileInfo
        if data.is_null() || size < 8 { return fail(INVALID); }
        let end = data.cast::<i64>().read_unaligned();
        if end < 0 { return fail(INVALID); }
        handles::with_file(h, |f| {
            if libc::ftruncate(f.fd.as_raw_fd(), end) == 0 { 1 } else { fail(error(std::io::Error::last_os_error())) }
        }).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::{null, null_mut};
    fn w(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }
    #[test]
    fn paths_have_guest_drive_and_filename_bounds() {
        let mut buf = [0u16; 64];
        let mut part = null_mut();
        let p = w("t:/one/../two/file.txt");
        unsafe {
            let n = GetFullPathNameW(p.as_ptr(), 0, null_mut(), &mut part);
            assert_eq!(n as usize, w("T:\\two\\file.txt").len());
            assert_eq!(
                GetFullPathNameW(p.as_ptr(), n, buf.as_mut_ptr(), &mut part),
                n - 1
            );
            assert_eq!(handles::name_w(part).as_deref(), Some("file.txt"));
            assert_eq!(CreateHardLinkW(null(), null(), null()), 0);
            assert_eq!(CreateSymbolicLinkW(null(), null(), 0), 0);
        }
    }
    #[test]
    fn file_info_and_copy_use_private_data() {
        let _lock = paths::MAIN_MODULE_LOCK.lock().unwrap();
        let dir = format!("sdk-copy-{}", std::process::id());
        let home = overlay(&dir).unwrap();
        std::fs::create_dir_all(home.parent().unwrap()).unwrap();
        std::fs::create_dir(&home).unwrap();
        let a = w(&format!("{dir}/first"));
        let b = w(&format!("{dir}/second"));
        std::fs::write(home.join("first"), b"abcd").unwrap();
        unsafe {
            assert_eq!(CopyFileW(a.as_ptr(), a.as_ptr(), 0), 0);
            assert_eq!(CopyFile2(a.as_ptr(), b.as_ptr(), null()), 0);
            assert_eq!(CopyFileW(a.as_ptr(), b.as_ptr(), 1), 0);
            assert_eq!(std::fs::read(home.join("second")).unwrap(), b"abcd");
            let f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(home.join("second"))
                .unwrap();
            let h = handles::create_file_handle(f.into());
            let mut info = [0u8; 40];
            assert_eq!(GetFileInformationByHandleEx(h, 1, info.as_mut_ptr(), 23), 0);
            assert_eq!(GetFileInformationByHandleEx(h, 1, info.as_mut_ptr(), 24), 1);
            assert_eq!(i64::from_ne_bytes(info[8..16].try_into().unwrap()), 4);
            let end = 2i64;
            assert_eq!(
                SetFileInformationByHandle(h, 6, (&end as *const i64).cast(), 8),
                1
            );
            let stamp = 132000000000000000u64;
            assert_eq!(SetFileTime(h, null(), null(), &stamp), 1);
            assert_eq!(GetFileInformationByHandleEx(h, 0, info.as_mut_ptr(), 40), 1);
            assert_eq!(u64::from_ne_bytes(info[16..24].try_into().unwrap()), stamp);
            let mut buf = [0u16; 256];
            assert_ne!(GetFinalPathNameByHandleW(h, buf.as_mut_ptr(), 256, 0), 0);
            assert!(handles::name_w(buf.as_ptr()).unwrap().ends_with("\\second"));
            crate::api_ms_win_core_handle::CloseHandle(h);
            assert_eq!(SetFileAttributesW(b.as_ptr(), 1), 1);
            assert_eq!(SetFileAttributesW(b.as_ptr(), 128), 1);
        }
        std::fs::remove_file(home.join("first")).unwrap();
        std::fs::remove_file(home.join("second")).unwrap();
        std::fs::remove_dir(home).unwrap();
    }
}
