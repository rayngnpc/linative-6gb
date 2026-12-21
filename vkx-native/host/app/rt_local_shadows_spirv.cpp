#include "rt_local_shadows_resolve.h"

#include "diag/diag.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace host::app {

bool patch_rt_local_shadow_denoise_div9_spirv(uint64_t stage_hash, std::vector<uint32_t>& words) noexcept {
    constexpr uint64_t kHashPoissonDisc = 0xdd786c3205aaefafull;       // #23577 CS_DenoiseShadowMaskPoissonDisc
    constexpr uint64_t kHashPoissonDiscPacked = 0x1fc87dde046a5a3bull; // #23580 CS_DenoiseShadowMaskPoissonDiscPacked
    if (stage_hash != kHashPoissonDisc && stage_hash != kHashPoissonDiscPacked)
        return false;
    if (words.size() < 5 || words[0] != 0x07230203u)
        return false;

    constexpr uint16_t kOpExtInst = 12;
    constexpr uint16_t kOpConstant = 43;
    constexpr uint16_t kOpFAdd = 129;
    constexpr uint16_t kOpFMul = 133;
    constexpr uint16_t kOpSelect = 169;
    constexpr uint16_t kOpPhi = 245;
    constexpr uint16_t kOpFmaKHR = 4427;
    constexpr uint32_t kGlslSqrt = 31;
    constexpr uint32_t kGlslFma = 50;
    constexpr uint32_t kFloat63Bits = 0x427c0000u;       // 63.0f
    constexpr uint32_t kFloatHalfBits = 0x3f000000u;     // 0.5f
    constexpr uint32_t kFloatOneNinthBits = 0x3de38e39u; // 1.0f / 9.0f

    struct SelectInfo {
        size_t word_offset = 0;
        uint32_t type_id = 0;
        uint32_t true_val = 0;
        uint32_t false_val = 0;
    };

    uint32_t float_type_id = 0;
    uint32_t const_63_id = 0;
    size_t const_insert_pos = 0;
    std::unordered_set<uint32_t> const_half_ids;
    std::unordered_map<uint32_t, uint32_t> sqrt_operand;
    std::unordered_map<uint32_t, std::vector<uint32_t>> phi_incoming;
    std::unordered_map<uint32_t, SelectInfo> selects;
    std::unordered_set<uint32_t> fadd_ids;
    std::vector<uint32_t> candidate_roots;

    size_t i = 5;
    while (i < words.size()) {
        const uint32_t hdr = words[i];
        const uint32_t wc = hdr >> 16;
        const uint16_t op = static_cast<uint16_t>(hdr & 0xffffu);
        if (wc == 0 || i + wc > words.size())
            return false;

        if (op == kOpConstant && wc == 4) {
            const uint32_t ty = words[i + 1];
            const uint32_t id = words[i + 2];
            const uint32_t lit = words[i + 3];
            if (lit == kFloat63Bits && const_63_id == 0) {
                float_type_id = ty;
                const_63_id = id;
                const_insert_pos = i + wc;
            } else if (lit == kFloatHalfBits) {
                const_half_ids.insert(id);
            }
        } else if (op == kOpFAdd && wc == 5) {
            fadd_ids.insert(words[i + 2]);
        } else if (op == kOpSelect && wc == 6) {
            selects.emplace(words[i + 2], SelectInfo{i, words[i + 1], words[i + 4], words[i + 5]});
        } else if (op == kOpPhi && wc >= 5 && ((wc - 3) & 1u) == 0) {
            std::vector<uint32_t> vals;
            vals.reserve((wc - 3) / 2);
            for (size_t k = 3; k + 1 < wc; k += 2)
                vals.push_back(words[i + k]);
            phi_incoming.emplace(words[i + 2], std::move(vals));
        } else if (op == kOpExtInst && wc == 6 && words[i + 4] == kGlslSqrt) {
            sqrt_operand.emplace(words[i + 2], words[i + 5]);
        } else if (op == kOpFmaKHR && wc == 6) {
            const uint32_t a = words[i + 3];
            const uint32_t b = words[i + 4];
            const uint32_t c = words[i + 5];
            if (const_63_id != 0 && const_half_ids.count(c)) {
                if (a == const_63_id && sqrt_operand.count(b))
                    candidate_roots.push_back(b);
                else if (b == const_63_id && sqrt_operand.count(a))
                    candidate_roots.push_back(a);
            }
        } else if (op == kOpExtInst && wc == 8 && words[i + 4] == kGlslFma) {
            const uint32_t a = words[i + 5];
            const uint32_t b = words[i + 6];
            const uint32_t c = words[i + 7];
            if (const_63_id != 0 && const_half_ids.count(c)) {
                if (a == const_63_id && sqrt_operand.count(b))
                    candidate_roots.push_back(b);
                else if (b == const_63_id && sqrt_operand.count(a))
                    candidate_roots.push_back(a);
            }
        }
        i += wc;
    }

    if (const_63_id == 0 || const_insert_pos == 0)
        return false;

    const SelectInfo* target_sel = nullptr;
    for (uint32_t root_id : candidate_roots) {
        const auto sq_it = sqrt_operand.find(root_id);
        if (sq_it == sqrt_operand.end())
            continue;
        const auto phi_it = phi_incoming.find(sq_it->second);
        if (phi_it == phi_incoming.end())
            continue;
        const auto& incoming = phi_it->second;
        for (uint32_t v : incoming) {
            const auto sel_it = selects.find(v);
            if (sel_it == selects.end())
                continue;
            const SelectInfo& s = sel_it->second;
            if (s.type_id != float_type_id || !fadd_ids.count(s.true_val))
                continue;
            bool false_in_phi = false;
            for (uint32_t other : incoming) {
                if (other == s.false_val) {
                    false_in_phi = true;
                    break;
                }
            }
            if (!false_in_phi)
                continue;
            if (target_sel != nullptr && target_sel->word_offset != s.word_offset)
                return false; // ambiguous: refuse to guess
            target_sel = &s;
        }
    }

    if (!target_sel || const_insert_pos >= target_sel->word_offset) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true, std::memory_order_relaxed)) {
            DIAG(gpu_rt_local_shadow_unpack_failed, "reason=div9_pattern_miss hash=0x%016llx",
                 static_cast<unsigned long long>(stage_hash));
        }
        return false;
    }

    const uint32_t c_id = words[3];
    const uint32_t m_id = c_id + 1u;
    words[3] = c_id + 2u;

    // Rewrite OpSelect's true operand (%sum9 -> %m_id) before inserting OpFMul immediately before OpSelect,
    // then insert OpConstant (1/9) at const_insert_pos (strictly earlier, so its offset stays valid).
    const size_t sel_off = target_sel->word_offset;
    const uint32_t sum9_id = target_sel->true_val;
    words[sel_off + 4] = m_id;

    const uint32_t fmul_insn[5] = {(5u << 16) | kOpFMul, float_type_id, m_id, sum9_id, c_id};
    words.insert(words.begin() + static_cast<std::ptrdiff_t>(sel_off), std::begin(fmul_insn), std::end(fmul_insn));

    const uint32_t const_insn[4] = {(4u << 16) | kOpConstant, float_type_id, c_id, kFloatOneNinthBits};
    words.insert(words.begin() + static_cast<std::ptrdiff_t>(const_insert_pos), std::begin(const_insn),
                 std::end(const_insn));
    return true;
}

} // namespace host::app
