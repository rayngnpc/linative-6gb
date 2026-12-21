#pragma once
// Shared mismatch recorder for observe-only host GPU registries (host/gfx/rt_registry.h and
// host/gfx/textures/texture_registry.h).
//
// Single owner of:
// - Per-kind mismatch counts and explicit check denominators (so zero mismatches can never pass vacuously),
// - First-offender capture (both structured address/caller/detail_a/detail_b and optional text detail),
// - Lock-free unlock-then-emit PendingEvent handoff to registered DIAG(...) events,
// - Uniform stop-report first-offender formatting.

#include <array>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace host::gfx {

struct RegistryFirstOffender {
    uint64_t address = 0;
    uint64_t caller = 0;
    uint64_t detail_a = 0;
    uint64_t detail_b = 0;
    std::string detail;
    bool recorded = false;
};

template <typename KindEnum, size_t Count> struct RegistryMismatchTable {
    std::array<uint64_t, Count> counts{};
    std::array<uint64_t, Count> checks{};
    std::array<RegistryFirstOffender, Count> first_offenders{};

    struct PendingEvent {
        KindEnum kind{};
        uint64_t address = 0;
        uint64_t caller = 0;
        uint64_t detail_a = 0;
        uint64_t detail_b = 0;
        std::string detail;
        bool emit = false;
    };

    void reset() {
        counts.fill(0);
        checks.fill(0);
        for (auto& fo : first_offenders)
            fo = {};
    }

    void note_check(KindEnum kind, uint64_t n = 1) noexcept { checks[static_cast<size_t>(kind)] += n; }
    void set_checked(KindEnum kind, uint64_t n) noexcept { checks[static_cast<size_t>(kind)] = n; }

    PendingEvent record(KindEnum kind, uint64_t addr, uint64_t caller, uint64_t detail_a, uint64_t detail_b,
                        uint64_t emit_limit = 4) noexcept {
        const size_t idx = static_cast<size_t>(kind);
        const uint64_t n = ++counts[idx];
        RegistryFirstOffender& fo = first_offenders[idx];
        if (!fo.recorded) {
            fo.address = addr;
            fo.caller = caller;
            fo.detail_a = detail_a;
            fo.detail_b = detail_b;
            fo.recorded = true;
        }
        return PendingEvent{kind, addr, caller, detail_a, detail_b, {}, n <= emit_limit};
    }

    PendingEvent record_text(KindEnum kind, std::string detail, uint64_t emit_limit = 1) {
        const size_t idx = static_cast<size_t>(kind);
        const uint64_t n = ++counts[idx];
        RegistryFirstOffender& fo = first_offenders[idx];
        if (!fo.recorded) {
            fo.detail = detail;
            fo.recorded = true;
        }
        PendingEvent ev{};
        ev.kind = kind;
        ev.emit = (n <= emit_limit);
        if (ev.emit)
            ev.detail = std::move(detail);
        return ev;
    }

    uint64_t count(KindEnum kind) const noexcept { return counts[static_cast<size_t>(kind)]; }
    uint64_t checked(KindEnum kind) const noexcept { return checks[static_cast<size_t>(kind)]; }
    const RegistryFirstOffender& offender(KindEnum kind) const noexcept {
        return first_offenders[static_cast<size_t>(kind)];
    }

    uint64_t total() const noexcept {
        uint64_t sum = 0;
        for (uint64_t c : counts)
            sum += c;
        return sum;
    }

    // Formats one indented stop-report line per non-zero mismatch kind (with count/checked when checked > 0).
    template <typename NameFn> std::string format_offender_lines(NameFn&& kind_name) const {
        std::string out;
        for (size_t i = 0; i < Count; ++i) {
            if (counts[i] == 0)
                continue;
            const auto kind = static_cast<KindEnum>(i);
            const RegistryFirstOffender& fo = first_offenders[i];
            char head[128];
            if (checks[i] > 0) {
                std::snprintf(head, sizeof head, "\n    mismatch %s=%" PRIu64 "/%" PRIu64 " first=", kind_name(kind),
                              counts[i], checks[i]);
            } else {
                std::snprintf(head, sizeof head, "\n    mismatch %s=%" PRIu64 " first=", kind_name(kind), counts[i]);
            }
            out += head;
            if (!fo.detail.empty()) {
                out += fo.detail;
            } else {
                char num[160];
                std::snprintf(num, sizeof num,
                              "(addr=0x%" PRIx64 " caller=0x%" PRIx64 " a=0x%" PRIx64 " b=0x%" PRIx64 ")", fo.address,
                              fo.caller, fo.detail_a, fo.detail_b);
                out += num;
            }
        }
        return out;
    }
};

} // namespace host::gfx
