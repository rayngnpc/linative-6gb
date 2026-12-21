//! Links `libvkx.a` from the vkx-native companion tree, built beforehand with its own CMake
//! (`cmake -S vkx-native -B vkx-native/build -G Ninja -DCMAKE_C_COMPILER=clang
//! -DCMAKE_CXX_COMPILER=clang++ && ninja -C vkx-native/build vkx`). `VKX_NATIVE_LIB_DIR`
//! overrides the folder holding the archive. Without it, the tree is looked for inside this
//! repository (`vkx-native/`, the collaborators' single repository) and then beside it
//! (`../vkx-native`, the separate checkouts). Nothing is built or fetched from here.

use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=VKX_NATIVE_LIB_DIR");
    let dir = std::env::var_os("VKX_NATIVE_LIB_DIR").map(PathBuf::from).unwrap_or_else(|| {
        let crate_dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
        let in_tree = crate_dir.join("../../vkx-native/build");
        if in_tree.join("libvkx.a").exists() { in_tree } else { crate_dir.join("../../../vkx-native/build") }
    });
    let archive = dir.join("libvkx.a");
    if !archive.exists() {
        panic!(
            "nativ64-vkx: {} is missing; build vkx-native first (see build.rs) or set VKX_NATIVE_LIB_DIR",
            archive.display()
        );
    }
    println!("cargo:rerun-if-changed={}", archive.display());
    // The translator digest the archive was built with, for the fingerprint test.
    println!("cargo:rustc-env=VKX_BUILD_STAMP_H={}", dir.join("gen/build_stamp.h").display());
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=static=vkx");
    // What vkx-native's configuration adds (vkx_link.txt beside the archive: the NGX SDK's
    // static library when built with VKX_DLSS_SDK_DIR).
    let extra = dir.join("vkx_link.txt");
    println!("cargo:rerun-if-changed={}", extra.display());
    if let Ok(text) = std::fs::read_to_string(&extra) {
        for line in text.lines() {
            match line.split_once('=') {
                Some(("search", d)) => println!("cargo:rustc-link-search=native={d}"),
                Some(("static", l)) => println!("cargo:rustc-link-lib=static={l}"),
                _ => {}
            }
        }
    }
    // What the archive's objects link against (CMake's `vkx` target, PUBLIC).
    for lib in ["stdc++", "vulkan", "SDL3", "zstd", "uring", "z", "dl", "pthread"] {
        println!("cargo:rustc-link-lib=dylib={lib}");
    }
}
