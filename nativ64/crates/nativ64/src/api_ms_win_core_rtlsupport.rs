//! `api-ms-win-core-rtlsupport`: `RtlPcToFileHeader`, the image containing an address, and the
//! unwinding support (`RtlLookupFunctionEntry`, `RtlVirtualUnwind`, `RtlCaptureContext`,
//! `RtlRestoreContext`, `RtlUnwindEx`, `RtlUnwind`, `RtlAddFunctionTable`, `RtlDeleteFunctionTable`); the logic is in
//! [`crate::seh`].
//!
//! Images are the ranges registered with [`crate::process::register_image_range`] (the main
//! image and the guest DLLs). An address outside every registered image gives `NULL`, as on
//! Windows.

use crate::process::image_base_of;
use crate::seh;
use crate::{Export, Status};

/// The assembly functions, which cannot go through `win32!` (a Rust wrapper would change
/// the frame they capture). Also known under `kernel32`.
pub static ASM_EXPORTS: &[Export] = &[
    Export {
        module: "api-ms-win-core-rtlsupport",
        name: "RtlCaptureContext",
        addr: seh::nativ64_rtl_capture_context as *const (),
        status: Status::Native,
    },
    Export {
        module: "kernel32",
        name: "RtlCaptureContext",
        addr: seh::nativ64_rtl_capture_context as *const (),
        status: Status::Native,
    },
    Export {
        module: "api-ms-win-core-rtlsupport",
        name: "RtlRestoreContext",
        addr: seh::nativ64_rtl_restore_context as *const (),
        status: Status::Native,
    },
    Export {
        module: "kernel32",
        name: "RtlRestoreContext",
        addr: seh::nativ64_rtl_restore_context as *const (),
        status: Status::Native,
    },
    Export {
        module: "api-ms-win-core-rtlsupport",
        name: "RtlUnwindEx",
        addr: seh::nativ64_rtl_unwind_ex as *const (),
        status: Status::Native,
    },
    Export {
        module: "kernel32",
        name: "RtlUnwindEx",
        addr: seh::nativ64_rtl_unwind_ex as *const (),
        status: Status::Native,
    },
    Export {
        module: "api-ms-win-core-rtlsupport",
        name: "RtlUnwind",
        addr: seh::nativ64_rtl_unwind as *const (),
        status: Status::Native,
    },
    Export {
        module: "kernel32",
        name: "RtlUnwind",
        addr: seh::nativ64_rtl_unwind as *const (),
        status: Status::Native,
    },
];

win32! {
    module "api-ms-win-core-rtlsupport" => "kernel32";
    // glibc stops at a frame it cannot unwind. Omit host frames, and report
    // only the guest return addresses we could resolve, up to 62 like Win32.
    Native fn RtlCaptureStackBackTrace(skip: u32, count: u32, out: *mut usize, hash: *mut u32) -> u16 {
        if out.is_null() || count == 0 { return 0; }
        let mut pcs = [std::ptr::null_mut(); 128];
        let n = libc::backtrace(pcs.as_mut_ptr(), pcs.len() as i32).max(0) as usize;
        let mut sum = 0u32;
        let mut copied = 0;
        for addr in pcs[..n].iter().map(|p| *p as usize).filter(|pc| image_base_of(*pc).is_some())
            .skip(skip as usize).take(count.min(62) as usize) {
            out.add(copied).write_unaligned(addr);
            sum = sum.wrapping_add(addr as u32);
            copied += 1;
        }
        if !hash.is_null() { hash.write_unaligned(sum); }
        copied as u16
    }
    // Returns the base of the image holding `pc` (and stores it in `*base` when `base` is not
    // NULL), or NULL (also stored) when `pc` is in no image.
    Native fn RtlPcToFileHeader(pc: usize, base: *mut usize) -> usize {
        let b = image_base_of(pc).unwrap_or(0);
        if !base.is_null() {
            *base = b;
        }
        b
    }
    // The function table entry covering `pc` (NULL for a leaf function or an unknown address);
    // `*base` receives the image base. The history table is ignored.
    Native fn RtlLookupFunctionEntry(pc: usize, base: *mut usize, _history: usize) -> usize {
        let (b, entry) = seh::lookup_function_entry(pc);
        if !base.is_null() {
            *base = b;
        }
        entry
    }
    // Moves `ctx` to the caller's frame; returns the language handler of the frame when it has
    // one of `handler_type` (1 = exception, 2 = unwind). A malformed unwind info returns NULL
    // and leaves `ctx` unchanged.
    Native fn RtlVirtualUnwind(
        handler_type: u32,
        base: usize,
        pc: usize,
        entry: *const seh::RuntimeFunction,
        ctx: *mut u8,
        handler_data: *mut usize,
        establisher: *mut usize,
        ptrs: *mut usize
    ) -> usize {
        match seh::virtual_unwind(handler_type, base, pc, entry, ctx, ptrs) {
            Ok(u) => {
                if !handler_data.is_null() && u.handler != 0 {
                    *handler_data = u.handler_data;
                }
                if !establisher.is_null() {
                    *establisher = u.establisher;
                }
                u.handler
            }
            Err(_) => 0,
        }
    }
    Native fn RtlAddFunctionTable(table: usize, count: u32, base: usize) -> u8 {
        seh::add_function_table(table, count, base) as u8
    }
    Native fn RtlDeleteFunctionTable(table: usize) -> u8 {
        seh::delete_function_table(table) as u8
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::process::register_image_range;

    #[test]
    fn registered() {
        assert!(
            crate::lookup("api-ms-win-core-rtlsupport-l1-1-0.dll", "RtlPcToFileHeader").is_some()
        );
    }

    /// A 64 KiB-aligned address in a zeroed, readable range of our own that stays mapped for the
    /// life of the test binary. Registering a range reads its header, and image ranges are never
    /// unregistered: a freed range would let another thread's mapping (a test's, or a thread's
    /// signal stack guard page) land inside it, so the header read faults or another test's
    /// address falls inside our fake image. A fixed fake address can fall inside what a
    /// sanitizer reserves for itself (ThreadSanitizer's shadow) and fault the same way.
    fn image_base() -> usize {
        // SAFETY: maps an anonymous range of our own, deliberately never unmapped.
        unsafe {
            let p = libc::mmap(
                std::ptr::null_mut(),
                0x4_0000,
                libc::PROT_READ,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            );
            assert_ne!(p, libc::MAP_FAILED);
            (p as usize + 0xffff) & !0xffff
        }
    }

    #[test]
    fn finds_the_image_of_an_address() {
        let b0 = image_base();
        register_image_range(b0, 0x1000);
        register_image_range(b0 + 0x1_0000, 0x2000);
        unsafe {
            let mut b = 1usize;
            assert_eq!(RtlPcToFileHeader(b0, &mut b), b0);
            assert_eq!(b, b0);
            assert_eq!(RtlPcToFileHeader(b0 + 0x1_1fff, &mut b), b0 + 0x1_0000);
            assert_eq!(b, b0 + 0x1_0000);
        }
    }

    #[test]
    fn address_outside_every_image() {
        let b0 = image_base();
        register_image_range(b0, 0x1000);
        unsafe {
            let mut b = 1usize;
            assert_eq!(RtlPcToFileHeader(b0 + 0x1000, &mut b), 0);
            assert_eq!(b, 0);
            assert_eq!(RtlPcToFileHeader(0x10, &mut b), 0);
            // NULL out pointer is allowed
            assert_eq!(RtlPcToFileHeader(b0 + 0x800, std::ptr::null_mut()), b0);
        }
    }
}
