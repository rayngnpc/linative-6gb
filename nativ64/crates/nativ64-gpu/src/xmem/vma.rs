//! Check an external mapping at first use. VirtualFree can retire an XMem
//! reservation without removing its old entry from the pool's reverse table.
//! Field positions follow Linux UAPI linux/fs.h, PROCMAP_QUERY on x86-64.
//! No file names or build IDs are requested from the kernel.
use std::{
    fs::File,
    io,
    os::{fd::AsRawFd, unix::fs::MetadataExt},
};

struct Vma {
    start: usize,
    end: usize,
    offset: u64,
    dev: u64,
    ino: u64,
    shared: bool,
}
fn query(maps: &File, at: usize) -> io::Result<Option<Vma>> {
    let mut q = [0u64; 13];
    q[0] = 104;
    q[2] = at as u64;
    if unsafe {
        libc::ioctl(
            maps.as_raw_fd(),
            0xc0686611u64 as libc::c_ulong,
            q.as_mut_ptr(),
        )
    } == 0
    {
        return Ok(Some(Vma {
            start: q[3] as usize,
            end: q[4] as usize,
            offset: q[7],
            dev: libc::makedev(q[9] as u32, (q[9] >> 32) as u32),
            ino: q[8],
            shared: q[5] & 8 != 0,
        }));
    }
    let e = io::Error::last_os_error();
    if e.raw_os_error() == Some(libc::ENOENT) {
        return Ok(None);
    }
    if !matches!(
        e.raw_os_error(),
        Some(libc::ENOTTY | libc::EINVAL | libc::EPERM)
    ) {
        return Err(e);
    }
    // Older kernels expose the same fields as text.
    for line in std::fs::read_to_string("/proc/self/maps")?.lines() {
        let mut fields = line.split_ascii_whitespace();
        let Some((start, end)) = fields.next().and_then(|f| f.split_once('-')) else {
            continue;
        };
        let (Ok(start), Ok(end)) = (
            usize::from_str_radix(start, 16),
            usize::from_str_radix(end, 16),
        ) else {
            continue;
        };
        if at < start || at >= end {
            continue;
        }
        let shared = fields
            .next()
            .is_some_and(|s| s.as_bytes().get(3) == Some(&b's'));
        let offset = fields.next().and_then(|s| u64::from_str_radix(s, 16).ok());
        let dev = fields
            .next()
            .and_then(|s| s.split_once(':'))
            .and_then(|(a, b)| {
                Some(libc::makedev(
                    u32::from_str_radix(a, 16).ok()?,
                    u32::from_str_radix(b, 16).ok()?,
                ))
            });
        let ino = fields.next().and_then(|s| s.parse().ok());
        if let (Some(offset), Some(dev), Some(ino)) = (offset, dev, ino) {
            return Ok(Some(Vma {
                start,
                end,
                offset,
                dev,
                ino,
                shared,
            }));
        }
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(None)
}

pub(super) fn matches(start: usize, len: usize, file: Option<(&File, u64)>) -> io::Result<bool> {
    let maps = File::open("/proc/self/maps")?;
    let expect = file
        .map(|(f, offset)| f.metadata().map(|m| (m.dev(), m.ino(), offset)))
        .transpose()?;
    let end = start.checked_add(len).ok_or(io::ErrorKind::InvalidInput)?;
    let mut at = start;
    while at < end {
        let Some(m) = query(&maps, at)? else {
            return Ok(false);
        };
        let ok = match expect {
            Some((dev, ino, offset)) => {
                m.shared
                    && m.dev == dev
                    && m.ino == ino
                    && m.offset + (at - m.start) as u64 == offset + (at - start) as u64
            }
            None => !m.shared && m.ino == 0,
        };
        if !ok || m.end <= at {
            return Ok(false);
        }
        at = m.end.min(end);
    }
    Ok(true)
}
