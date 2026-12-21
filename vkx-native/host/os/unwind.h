#pragma once

// OS-independent registration of manually mapped guest PE unwind tables (.pdata) and image spans.
//
// Linux: PeLoader publishes lock-free AddrSpan snapshots queried directly by platform_linux/seh, so these are
//   no-ops (register_unwind_table returns nullptr).
// Windows: registers each image's .pdata RUNTIME_FUNCTION array with ntdll via RtlAddGrowableFunctionTable (explicit
//   [base, base + image_size) range, O(log N) dynamic function table tree, explicit opaque handle for removal on
//   unload/rollback) and maintains a lock-free image-span snapshot so host-owned RtlPcToFileHeader and boundary
//   diagnostics resolve manually mapped guest images that ntdll's PEB->Ldr does not know about.

#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>

namespace host::os {

using UnwindTable = void*;

// Registers a manually mapped PE image's [image_base, image_base + image_size) span and optional .pdata array
// (`pdata_count` entries of 12-byte x64 RUNTIME_FUNCTION).
// `module_name` must outlive the registration (PeImage::name or a static string).
// On Windows, if RtlAddGrowableFunctionTable fails, returns nullptr and writes the NTSTATUS to *ntstatus_out (if
// non-null). On Linux, always succeeds (sets *ntstatus_out = 0 if non-null) and returns nullptr.
UnwindTable register_unwind_table(const void* image_base, uint32_t image_size, const void* pdata, uint32_t pdata_count,
                                  const char* module_name, uint32_t* ntstatus_out = nullptr);

// Unregisters a handle previously returned by register_unwind_table (safe on nullptr).
void unregister_unwind_table(UnwindTable handle) noexcept;

// Resolves `pc` to the base address of a registered guest PE image containing it, or nullptr if outside all
// registered guest images. Lock-free snapshot read (safe during exception dispatch / fault handlers).
void* find_guest_image_base(const void* pc) noexcept;

// Resolves `pc` to a registered guest image's module name and RVA. Lock-free snapshot read.
bool locate_guest_pc(uint64_t pc, const char** module_name, uint32_t* rva) noexcept;

// Guest-callable RtlPcToFileHeader backing: checks registered manually mapped guest images first, then falls back
// to the OS (ntdll!RtlPcToFileHeader on Windows; nullptr on Linux where platform_linux/seh owns RtlPcToFileHeader).
void* pc_to_file_header(const void* pc, void** base_of_image) noexcept;

#if defined(_WIN32)
// Implemented by platform_windows/seh_native (linked through host_threads): wraps guest calls in __try/__except so
// any exception reaching a host frame stops loudly in Phase 1 before unwinding host frames.
void call_guest_boundary(void (*fn)(void* ctx), void* ctx);

template <typename F> inline auto with_guest_boundary(F&& fn) -> decltype(fn()) {
    using R = decltype(fn());
    if constexpr (std::is_void_v<R>) {
        call_guest_boundary([](void* p) { (*static_cast<std::remove_reference_t<F>*>(p))(); }, &fn);
    } else {
        std::optional<R> result;
        auto call = [&]() { result.emplace(fn()); };
        call_guest_boundary([](void* p) { (*static_cast<decltype(call)*>(p))(); }, &call);
        return std::move(*result);
    }
}
#else
// On Linux, platform_linux/seh stops at any host return address during frame walks: zero per-call overhead.
template <typename F> inline auto with_guest_boundary(F&& fn) -> decltype(fn()) {
    return fn();
}
#endif

} // namespace host::os
