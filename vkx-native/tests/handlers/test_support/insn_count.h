// Instructions retired in user mode by the calling thread: a speed measure that machine load cannot change.
//
// Twenty agents share this machine, so a time measured in a test says as much about the neighbours as about the
// code. The number of instructions a piece of code executes does not move with load. Budget that, in one run,
// and print time only as information:
//
//     host::test::InsnCounter c;
//     if (!c.ok()) { /* report SKIP: counters unavailable */ }
//     c.start();  for (int i = 0; i < n; i++) op();  uint64_t per_op = c.stop() / n;
//
// Counts the calling thread only (start and stop on the thread doing the work). Kernel time is excluded, so a
// path that is mostly system calls needs its own count (calls made), or a ratio to a reference in the same run.
// Where the OS gives no counter (Windows), ok() is false.
#pragma once

#include "os/insn_counter.h"
#include "check.h"

namespace host::test {

using InsnCounter = host::os::InsnCounter;

// A check whose budget is in instructions `c` counted: SKIP where the OS gives no counter, else PASS or FAIL.
inline void report_counted(const InsnCounter& c, const char* name, bool ok, const std::string& detail = "") {
    if (c.ok())
        report(name, ok, detail);
    else
        skip(name, "no retired-instruction counter on this OS");
}

} // namespace host::test
