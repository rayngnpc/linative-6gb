#include "slot_map.h"

#include "../emit.h" // location_of: the fixed location table both stages derive from

#include <algorithm>
#include <vector>

namespace xlat::ir {

bool slot_map(const IrModule& ir, SlotSide side, SlotMap& m, std::string& why) {
    return slot_map(ir.slots, side == SlotSide::vertex_outputs ? ir.osg : ir.isg, side, m, why);
}

bool slot_map(std::span<const ParamSlot> slots, const std::vector<SigElement>& sig, SlotSide side, SlotMap& m,
              std::string& why) {
    for (auto& c4 : m.comp)
        c4.fill(-1);
    for (auto& c4 : m.hi_comp)
        c4.fill(-1);
    m.elem.fill(-1);
    m.hi_elem.fill(-1);
    m.packed.fill(false);
    const bool vertex = side == SlotSide::vertex_outputs;
    const char* name = vertex ? "OSG1" : "ISG1";
    auto carried = [vertex](const SigElement& e) {
        return e.system_value == 0 || (vertex && (e.system_value == 2 || e.system_value == 3));
    };
    std::vector<std::pair<int32_t, int32_t>> regs; // (first, second packed; -1 none)
    if (!slots.empty()) {
        if (slots.size() > m.packed.size())
            return why = "the FSSM has more than 32 slots", false;
        for (size_t k = 0; k < slots.size(); k++) {
            regs.push_back({slots[k].reg_lo, slots[k].reg_hi});
            m.packed[k] = slots[k].packed;
        }
    } else {
        std::vector<uint32_t> order;
        for (const SigElement& e : sig)
            if (carried(e) && std::find(order.begin(), order.end(), e.reg) == order.end())
                order.push_back(e.reg);
        std::sort(order.begin(), order.end());
        for (uint32_t r : order)
            regs.push_back({int32_t(r), -1});
    }
    if (regs.size() > 32)
        return why = std::string(name) + " has more than 32 registers", false;
    auto fill = [&](int32_t reg, int32_t& elem, std::array<int16_t, 4>& comp) {
        int first = -1;
        for (size_t j = 0; j < sig.size(); j++) {
            const SigElement& e = sig[j];
            if (!carried(e) || int32_t(e.reg) != reg)
                continue;
            if (j >= 64)
                return why = std::string(name) + " has more than 64 elements", false;
            if (first < 0 || (e.mask & -e.mask) < (sig[first].mask & -sig[first].mask))
                first = int(j);
            for (int c = 0; c < 4; c++)
                if (e.mask >> c & 1)
                    comp[c] = int16_t(j);
            if (e.system_value == 0 && location_of(e.semantic, e.index) < 0)
                return why =
                           std::string(name) + " element " + e.semantic + std::to_string(e.index) + " has no location",
                       false;
        }
        elem = first;
        return true;
    };
    for (size_t k = 0; k < regs.size(); k++) {
        if (!fill(regs[k].first, m.elem[k], m.comp[k]))
            return false;
        if (regs[k].second >= 0 && !fill(regs[k].second, m.hi_elem[k], m.hi_comp[k]))
            return false;
    }
    return true;
}

} // namespace xlat::ir
