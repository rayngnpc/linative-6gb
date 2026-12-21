//! `NATIV64_APU_MAP_ONE_ARG=0`: `ApuMapVirtualAddress` keeps the older `(&apu, va, size) ->
//! HRESULT` form, writing the device address through its first argument. The switch is read
//! once per process, so this is a test binary of its own with one test.

use std::ffi::c_void;
use std::ptr::null_mut;

use nativ64::acphal::{ApuAlloc, ApuFree, ApuMapVirtualAddress};

#[test]
fn zero_keeps_the_out_pointer_form() {
    // SAFETY (of `set_var`): this test binary has one test and sets it before any thread.
    std::env::set_var("NATIV64_APU_MAP_ONE_ARG", "0");
    unsafe {
        let (mut va, mut apu) = (null_mut::<c_void>(), 0u32);
        assert_eq!(ApuAlloc(&mut va, &mut apu, 0x4000, 0x800, 1), 0);
        let mut out = 0u32;
        let hr = ApuMapVirtualAddress((&raw mut out).cast(), va.byte_add(0x800), 0x100) as i32;
        assert_eq!(hr, 0, "S_OK");
        assert_eq!(out, apu + 0x800);
        assert_eq!(ApuFree(va), 0);
    }
}
