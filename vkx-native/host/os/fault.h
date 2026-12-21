// The host's first look at faults, in one fixed order. Memory owners (write tracking, the write guard) claim access
// faults on pages they protect first; then fault observers (code that owns guard pages names the instruction that
// reached them); then, on Windows, the unclaimed-exception hook (seh_native's watched-call return restorer) sees every
// exception nobody above resumed, before frame-based handling starts.
//
// The order is a correctness rule: a tracked first write resumes transparently, so it must never reach the restorer,
// which abandons the thread's watched calls. Windows: one vectored handler, added first (First=1) at the first
// registration, dispatches all three; ntdll orders separate vectored handlers by the time they were added, which no
// component could rely on. Linux: one SIGSEGV handler (and one SIGTRAP handler for steps) chained to the handlers
// installed before it.
#pragma once

#include <cstdint>

namespace host::os {

// ---------------------------------------------------------------- memory owners
// Handlers run in the faulting thread, in signal (Linux) or vectored-exception (Windows) context: on Linux
// async-signal-safe work only; on Windows they may take locks the faulting thread cannot hold and block.
struct AccessFault {
    uint64_t addr = 0;  // the address the access reached
    uint64_t rip = 0;   // the instruction that made it
    bool write = false; // a write (else a read or an instruction fetch)
    // Set by a handler that claims the fault: the retried instruction runs once more and then the handler's step
    // handler runs (single step), so the handler can act once the access has completed.
    bool step = false;
};
// Returns true when the fault was the handler's and the access may be retried; false passes it on.
using AccessFaultHandler = bool (*)(AccessFault& fault);
// After an instruction a handler asked to step has executed. Returns whether the step was the handler's.
using StepHandler = bool (*)();
// Adds a memory owner behind those added so far, ahead of every fault observer. Call once per handler (they stay for
// the process: a handler whose owner has gone declines everything).
void add_access_fault_handler(AccessFaultHandler on_fault, StepHandler on_step = nullptr);

// ---------------------------------------------------------------- observers
// `addr` is the address the access reached and `rip` the instruction that made it. Returns whether the fault is the
// observer's and was handled, and the access is retried; it may also not return (a loud stop). A fault no owner or
// observer takes goes on as before they were added: Linux to the previous SIGSEGV handler, or, with none, it names the
// access and the instruction with a backtrace on stderr and ends the process with the signal; Windows to the
// unclaimed-exception hook and then the next handler (structured exception handling, then the host's top-level filter).
using FaultObserver = bool (*)(uint64_t addr, uint64_t rip);
// Adds `fn` ahead of the observers added so far. Call once per observer.
void add_fault_observer(FaultObserver fn);

// ---------------------------------------------------------------- unclaimed exceptions
// Windows: called for every first-chance exception (any code) that no memory owner or observer resumed, before
// ntdll's frame-based dispatch; it cannot resume the exception. Linux: never called (signals that reach no owner go to
// the previous handlers; platform_linux/seh dispatches guest exceptions itself). Null removes it.
using UnclaimedExceptionHook = void (*)(uint32_t code, uint64_t addr);
void set_unclaimed_exception_hook(UnclaimedExceptionHook fn);

// ---------------------------------------------------------------- code-patch stub SEH boundary (Windows)
// Windows: called by `host_stub_seh_handler` (referenced by ASM_STUB_BEGIN / ASM_STUB_END in os/asm.h) when an
// unhandled exception or hardware fault reaches a jump-entered .S code-patch stub. Runs in Phase 1 before ntdll tries
// to unwind past the stub (which has no caller return address) and aborts silently. `exception_pointers` is a
// `EXCEPTION_POINTERS*`. Linux: no-op.
using StubFaultHandler = void (*)(void* exception_pointers);
void set_stub_fault_handler(StubFaultHandler fn);

} // namespace host::os
