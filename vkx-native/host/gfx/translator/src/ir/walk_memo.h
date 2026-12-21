// The solvers that remember a walk's answer (pass_origins.cpp same_cond, spv_image_need.cpp need_implies) must give
// the answer the walk itself would. A test holds them to that (tests/ir_unit/walk_memo.cpp): it has every answer
// given from memory walked again on the spot and compared, with the remembering on from a question's first step.
// Nothing else changes these.
#pragma once

#include <atomic>
#include <cstdint>

namespace xlat::ir {

inline std::atomic<bool> g_remember_walks{true};
// A question that takes fewer steps than this is asked the long way: remembering costs more than it saves there.
inline std::atomic<uint32_t> g_walk_memo_warm_steps{256};
// Walk again whatever is given from memory, and count.
inline std::atomic<bool> g_check_walks{false};
struct WalkChecks {
    std::atomic<uint64_t> need{0}, origins{0}; // answers given from memory and walked again, by solver
    std::atomic<uint64_t> wrong{0};            // those the walk answered otherwise
};
inline WalkChecks g_walk_checks;

inline bool remember_walks() {
    return g_remember_walks.load(std::memory_order_relaxed);
}
inline uint32_t walk_memo_warm_steps() {
    return g_walk_memo_warm_steps.load(std::memory_order_relaxed);
}
inline bool check_walks() {
    return g_check_walks.load(std::memory_order_relaxed);
}

} // namespace xlat::ir
