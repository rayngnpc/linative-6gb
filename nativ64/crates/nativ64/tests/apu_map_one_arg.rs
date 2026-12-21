//! `NATIV64_APU_MAP_ONE_ARG` unset (the default since 2026-12-17; `1` reads the same):
//! `ApuMapVirtualAddress` is called with one pointer, as the title
//! calls it, and answers the 32-bit device address in eax (0 when the memory did not come from
//! `ApuAlloc`). The leftovers in the second and third argument registers are not read, and the
//! title's buffer is not written. The switch is read once per process, so this is a test binary
//! of its own with one test.

use std::ffi::c_void;
use std::ptr::null_mut;

use nativ64::acphal::{ApuAlloc, ApuFree, ApuMapApuAddress, ApuMapVirtualAddress};

#[test]
fn one_pointer_in_device_address_out() {
    // SAFETY (of `remove_var`): this test binary has one test and clears it before any thread.
    std::env::remove_var("NATIV64_APU_MAP_ONE_ARG");
    unsafe {
        let (mut va, mut apu) = (null_mut::<c_void>(), 0u32);
        assert_eq!(ApuAlloc(&mut va, &mut apu, 0x8000, 0x800, 1), 0);
        va.cast::<u8>().write_bytes(0xA5, 0x8000);
        // What a one-argument caller leaves in rdx and r8 is anything; here: values that the
        // older form would have taken as a mappable address and size.
        let mut other = vec![0u8; 0x100];
        let leftover = other.as_mut_ptr().cast::<c_void>();
        for off in [0usize, 0x800, 0x7800] {
            let got = ApuMapVirtualAddress(va.byte_add(off), leftover, 0x40);
            assert_eq!(got, apu + off as u32);
            assert_eq!(ApuMapApuAddress(got), va.byte_add(off));
        }
        assert!(std::slice::from_raw_parts(va.cast::<u8>(), 0x8000)
            .iter()
            .all(|&b| b == 0xA5));
        // Not ApuAlloc memory, and null: 0, and no mapping is made for it.
        assert_eq!(ApuMapVirtualAddress(leftover, va, 0x100), 0);
        assert_eq!(ApuMapVirtualAddress(null_mut(), va, 0x100), 0);
        assert!(other.iter().all(|&b| b == 0));
        assert_eq!(
            ApuFree(leftover),
            0x8007_0057u32 as i32,
            "no mapping was made"
        );
        assert_eq!(ApuFree(va), 0);
        assert_eq!(ApuMapVirtualAddress(va, null_mut(), 0), 0);
    }
}
