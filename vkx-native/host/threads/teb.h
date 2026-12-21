#pragma once

#include <cstddef>
#include <cstdint>

namespace host {

// Static TLS slots the gate tracks: Linux's own slot table; on Windows a bound on the ntdll TLS indices it uses.
inline constexpr size_t kMaxStaticTlsSlots = 64;
inline constexpr uint32_t kInvalidTlsSlot = 0xFFFFFFFFu;

struct Peb {
    uint8_t reserved[64];
};

// The part of the x86-64 Windows Thread Environment Block the game reads, addressed via %gs. Field offsets are
// verified against native/areas/host/README.md Part A §1 & §3:
//   gs:[0x08] StackBase (read via [teb+0x08] after gs:[0x30])
//   gs:[0x10] StackLimit (read by __chkstk)
//   gs:[0x30] Self pointer
//   gs:[0x58] ThreadLocalStoragePointer (array of per-module TLS blocks; slot 0 = main image)
//   gs:[0x60] ProcessEnvironmentBlock, gs:[0x68] LastErrorValue
// On Linux the gate allocates a whole TEB of its own (threads/teb_linux.h); on Windows a guest thread's TEB is the
// thread's real one, whose fields sit at these same offsets, so nothing past +0x70 here is the host's there.
struct Teb {
    uint64_t exception_list;     // +0x00
    uint64_t stack_base;         // +0x08
    uint64_t stack_limit;        // +0x10
    uint64_t subsystem_tib;      // +0x18
    uint64_t fiber_data;         // +0x20
    uint64_t arbitrary_user_ptr; // +0x28
    Teb* self;                   // +0x30
    uint64_t environment_ptr;    // +0x38
    uint64_t process_id;         // +0x40
    uint64_t thread_id;          // +0x48
    uint64_t active_rpc_handle;  // +0x50
    void** tls_array;            // +0x58
    Peb* peb;                    // +0x60
    uint32_t last_error;         // +0x68
    uint32_t reserved_6c;        // +0x6C
};

// Bytes of every guest stack kept back for the dispatch of its stack overflow (Linux: a no-access reserve below the
// stack limit; Windows: SetThreadStackGuarantee).
inline constexpr uint64_t kStackOverflowReserve = 64 * 1024;

static_assert(offsetof(Teb, exception_list) == 0x00);
static_assert(offsetof(Teb, stack_base) == 0x08);
static_assert(offsetof(Teb, stack_limit) == 0x10);
static_assert(offsetof(Teb, self) == 0x30);
static_assert(offsetof(Teb, process_id) == 0x40);
static_assert(offsetof(Teb, thread_id) == 0x48);
static_assert(offsetof(Teb, tls_array) == 0x58);
static_assert(offsetof(Teb, peb) == 0x60);
static_assert(offsetof(Teb, last_error) == 0x68);
static_assert(sizeof(Teb) == 0x70);

// The %gs base. Linux: the gate moves it to each guest thread's TEB (wrgsbase or arch_prctl). Windows: it is always
// the thread's TEB, which the OS owns; read_gs_base returns it, and moving it stops loudly.
bool has_fsgsbase() noexcept;
uint64_t read_gs_base() noexcept;
void write_gs_base(uint64_t base) noexcept;
inline void clear_gs_base() noexcept {
    write_gs_base(0);
}

} // namespace host
