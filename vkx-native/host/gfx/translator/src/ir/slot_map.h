// The stages link by the console's own parameter numbering (parts.h ParamSlot): a vertex or mesh program's `exp
// param<N>` and a pixel program's `v_interp attr<N>` both name the N-th slot of the FSSM's table, the register (or,
// packed, the two 16-bit registers) it holds; without a table, the N-th register in order. Both sides map a slot the
// same way, here; what differs is which signature they read and which of its elements a slot carries.
#pragma once

#include "ir.h"

#include <array>
#include <cstdint>
#include <span>
#include <string>

namespace xlat::ir {

// Which side of the link: the signature read and the elements a slot carries.
enum class SlotSide {
    vertex_outputs, // OSG1: plain elements and the clip and cull distances (system values 2 and 3)
    pixel_inputs,   // ISG1: plain elements only
};

// Slot N: `elem` the register's first element (lowest component), `comp` the element holding each component (-1:
// none). A packed slot carries two 16-bit registers, the first in channels x and y (two halves a word) and the second
// in z and w (`hi_elem`, `hi_comp`; -1 none). The stages carry a packed register as four floats at its element's
// location (shell_vertex.h widen_packed), so a packed slot is read register by register.
struct SlotMap {
    std::array<int32_t, 32> elem{};
    std::array<std::array<int16_t, 4>, 32> comp{};
    std::array<bool, 32> packed{};
    std::array<int32_t, 32> hi_elem{};
    std::array<std::array<int16_t, 4>, 32> hi_comp{};

    // The element slot `s`'s channel is read from: the one holding that component, else the register's first (a
    // channel outside every element's mask still carries the exported word).
    int32_t element(uint32_t s, uint32_t ch) const {
        return s >= 32 ? -1 : comp[s][ch & 3] >= 0 ? comp[s][ch & 3] : elem[s];
    }
    // A packed slot's half: channel `ch`'s low or high half is component 2 * (ch & 1) + high of the first register
    // (x, y) or the second (z, w); the element holding it, else that register's first.
    int32_t packed_element(uint32_t s, uint32_t ch, bool high, uint32_t& c) const {
        c = 2 * (ch & 1) + (high ? 1 : 0);
        const auto& c4 = (ch & 3) < 2 ? comp[s] : hi_comp[s];
        const int32_t first = (ch & 3) < 2 ? elem[s] : hi_elem[s];
        return c4[c] >= 0 ? c4[c] : first;
    }
};

bool slot_map(const IrModule& ir, SlotSide side, SlotMap& m, std::string& why);
// The same map from the container's own parts (the FSSM's slot table and the side's signature: OSG1 for
// vertex_outputs, ISG1 for pixel_inputs), for a reader that has no lifted program (override_inspect.cpp).
bool slot_map(std::span<const ParamSlot> slots, const std::vector<SigElement>& sig, SlotSide side, SlotMap& m,
              std::string& why);

// Maximal contiguous component runs of a 4-bit stage-interface mask (1..15): at most two runs (e.g. 0xb -> (0,2),
// (3,1)). Under Vulkan maintenance4, any superset mask L >= W decomposes into runs where each run of W lies inside a
// single run of L, so producer(runs(L)) -> consumer(runs(W)) satisfies VUID-RuntimeSpirv-OpEntryPoint-08743 for every
// W <= L (including generic vec4 L = 0xf).
struct InterfaceRun {
    uint8_t comp = 0;  // starting component (0..3)
    uint8_t count = 0; // vector width (1..4; 1 = scalar)
};

struct InterfaceRuns {
    InterfaceRun runs[2]{};
    uint8_t n = 0;

    const InterfaceRun& find(uint32_t c) const {
        for (uint8_t i = 0; i < n; i++)
            if (c >= runs[i].comp && c < uint32_t(runs[i].comp) + runs[i].count)
                return runs[i];
        return runs[0];
    }
};

inline InterfaceRuns interface_runs(uint32_t mask) {
    InterfaceRuns r;
    mask &= 0xfu;
    for (uint32_t c = 0; c < 4;) {
        if ((mask >> c) & 1u) {
            const uint32_t s = c;
            while (c < 4 && ((mask >> c) & 1u))
                c++;
            r.runs[r.n++] = {uint8_t(s), uint8_t(c - s)};
        } else {
            c++;
        }
    }
    return r;
}

} // namespace xlat::ir
