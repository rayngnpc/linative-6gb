#pragma once

// A long frame, named: gfx.hitch says how long the gap between two presents was against the cadence the game asked
// for, and the chain behind it from diag's slow spans: the presenting thread's longest wait (with the game's frames
// above it), the thread whose signal ended that wait and its own longest wait, and so on until a thread that was
// running rather than waiting. Every span that overlapped the gap goes to gpu/hitches.tsv, so a stutter can be traced
// to the game code behind it (native/x inspect <frame>) without a rerun.

#include <cstdint>

namespace host::gfx {

// Called on the presenting thread for a frame whose gap was a hitch (FramePacingPolicy::PresentPlan::hitch).
// Enqueues a minimal snapshot to a background worker thread so diag::profile() / symbolization / file I/O never
// stalls the presenting thread. end_us is the run time (diag::now_us) the frame was authorised.
void report_hitch(uint64_t seq, uint64_t gap_ns, uint64_t cadence_ns, uint64_t end_us);

// Waits for all queued and in-flight hitch reports to be emitted (used by shutdown and tests).
void flush_hitch_reports();

// Bounded wait for queued and in-flight hitch reports to finish before process exit or a stop report.
// Returns true if the queue drained within timeout_ms.
bool flush_hitch_reports_for(uint32_t timeout_ms);

// Drains pending hitch reports and joins the background worker thread (safe to call multiple times or before reuse).
void shutdown_hitch_reporter();

} // namespace host::gfx
