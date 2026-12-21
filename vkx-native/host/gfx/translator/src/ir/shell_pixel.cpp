// The pixel stage (design sections 3, 5, 5.6, 5.7), carried over from src/emit/stage_pixel.cpp, launch.cpp,
// locations.cpp, lane_model.cpp (exec at entry), lower/interp.cpp and lower/exports.cpp (the pixel exports). One
// invocation a pixel lane, the console's wave of one quad (quad.cpp): its lanes 0..3 the quad's corners, helpers
// included; exec at entry "not a helper". The parameter block of 5.1: res_base, smp_base, the root arguments, and at
// bytes 120-127 the always-readable word of 5.2 when a load may be guarded. Every interpolation reads its attribute
// per vertex (today's pairs, read as plain inputs, come with the fused Op::InterpAttr). What a cross-lane operation
// means depends on the quad's screen (pass_quad.h): what it has not established is refused by name.
#include "shell_pixel.h"
#include "slot_map.h"

#include "../emit.h" // location_of: the fixed location table both stages derive from
#include "pass_quad.h"

#include <algorithm>
#include <array>
#include <functional>
#include <set>
#include <string>
#include <unordered_map>

namespace xlat {
Element sig_element(const SigElement& e, uint32_t loc); // emit/locations.cpp
} // namespace xlat

namespace xlat::ir {

namespace {

constexpr uint32_t kPushResBase = 0, kPushSmpBase = 1, kPushArgs = 2;
constexpr uint32_t kArgDwords = 12; // as launch.cpp declares them
constexpr uint32_t kSvTarget = 64;  // OSG1: SV_Target
constexpr uint32_t kOpBeginInterlock = 5364, kOpEndInterlock = 5365, kModePixelInterlockOrdered = 5366;
constexpr uint32_t kCapPixelInterlock = 5378, kCapQuadControl = 5087, kCapFragmentBarycentric = 5284;
constexpr uint32_t kModeRequireFullQuads = 5089, kModeMaximallyReconverges = 6023;
constexpr uint32_t kBuiltInSampleMask = 20, kBuiltInHelperInvocation = 23, kDecVolatile = 21;
constexpr uint32_t kOpConvertFToU = 109;
constexpr uint32_t kCapDemoteToHelper = 5379, kOpDemoteToHelper = 5380;

bool is_depth(const SigElement& e) { // SV_Depth, SV_DepthGreaterEqual, SV_DepthLessEqual
    return e.system_value == 65 || e.system_value == 67 || e.system_value == 68;
}

// Exact 4-bit live-component mask read from each ISG1 element across the program (cached once per module under
// "ps.elem_live"). Matches the channels emitted by pixel_interp_params / pixel_interp_input so Vulkan Input variables
// narrow to the exact contiguous component runs the fragment shader reads (compatible with generic vec4 and pruned
// narrowed mesh/vertex outputs under Vulkan maintenance4 + VUID-RuntimeSpirv-OpEntryPoint-08743).
const std::vector<uint32_t>& pixel_elem_live_masks(SpvEmitCtx& ctx) {
    std::vector<uint32_t>& masks = ctx.writer_vec_cache["ps.elem_live"];
    if (!masks.empty())
        return masks;
    const IrModule& ir = *ctx.program;
    masks.assign(ir.isg.size() + 1, 0u);
    masks.back() = 1u; // non-empty sentinel even when ir.isg is empty
    SlotMap am;
    std::string why;
    if (!slot_map(ir, SlotSide::pixel_inputs, am, why))
        return masks;
    for (BlockId b : ir.rpo) {
        if (b >= ir.blocks.size() || ir.blocks[b].dead)
            continue;
        for (ValueId v : ir.blocks[b].body) {
            const IrInst& d = ir.insts[v];
            if (d.flags & IF_Dead)
                continue;
            if (d.op != Op::InterpP1 && d.op != Op::InterpP2 && d.op != Op::InterpP1llF16 && d.op != Op::InterpP2F16 &&
                d.op != Op::InterpMov && d.op != Op::InterpAttr)
                continue;
            const uint32_t attr = interp_attr(d.imm), ch = interp_chan(d.imm);
            const bool f16 = d.op == Op::InterpP1llF16 || d.op == Op::InterpP2F16;
            const bool packed = attr < 32 && am.packed[attr];
            uint32_t pc = 0;
            const int32_t e =
                packed ? (f16 ? am.packed_element(attr, ch, interp_high(d.imm), pc) : -1) : am.element(attr, ch);
            if (e >= 0 && size_t(e) < ir.isg.size())
                masks[size_t(e)] |= 1u << ((packed ? pc : ch) & 3u);
        }
    }
    return masks;
}

uint32_t pixel_elem_live_mask(SpvEmitCtx& ctx, int32_t e, uint32_t comp) {
    const auto& masks = pixel_elem_live_masks(ctx);
    uint32_t m = (e >= 0 && size_t(e) + 1 < masks.size()) ? (masks[size_t(e)] & 0xfu) : 0xfu;
    if (!((m >> (comp & 3u)) & 1u))
        m = 0xfu; // defensive fallback if an unforeseen path reaches a component outside the pre-scan
    return m;
}

// The numeric type an element travels as between stages (locations.cpp's elem_type): 32-bit float for float32 and
// float16, else the integer class.
uint32_t elem_type(SpvEmitCtx& ctx, const SigElement& e) {
    return e.component_type == 1 ? ctx.t_u32 : e.component_type == 2 ? ctx.t_i32 : ctx.t_f32;
}

// Interface variables made on demand, by key in ctx.writer_cache (the description reads them back).
const std::string kVertexIn = "ps.vin.", kPlainIn = "ps.in.", kTarget = "ps.mrt.", kDepth = "ps.depth";

uint32_t interface_var(SpvEmitCtx& ctx, const std::string& key, uint32_t sc, uint32_t type,
                       const std::function<void(uint32_t)>& deco) {
    if (const auto it = ctx.writer_cache.find(key); it != ctx.writer_cache.end())
        return it->second;
    const uint32_t v = ctx.m.variable(ctx.m.t_ptr(sc, type), sc);
    deco(v);
    ctx.interface.push_back(v);
    ctx.writer_cache[key] = v;
    return v;
}

// Whether the program may make a guarded load (memory.cpp's needs_safe_address): the parameter block then declares
// bytes 120-127.
bool needs_safe_address(const IrModule& ir) {
    for (size_t v = 1; v < ir.insts.size(); v++)
        switch (ir.insts[v].op) {
        case Op::SLoad:
            if (!(ir.insts[v].flags & IF_Dead) && ir.insts[v].args[3])
                return true;
            break;
        case Op::SBufferLoad:
        case Op::BufLoad:
        case Op::BufLoadFmt:
        case Op::GlobalLoad:
            return true;
        default:
            break;
        }
    return false;
}

// Whether the module took quad operations (the quad model's ballots, any-lanes and reads).
bool has_capability(const spv::Module& m, uint32_t cap) {
    for (size_t k = 0; k + 1 < m.caps.size(); k += 2)
        if (m.caps[k + 1] == cap)
            return true;
    return false;
}

// Today's interpolation pairs (emit/interp_pairs.cpp, design 5.6): `v_interp_p1_f32 vD, v0, a.c` ... `v_interp_p2_f32
// vD, v1, a.c` in one block, I and J the launch values, nothing reading vD in between, is the attribute interpolated at
// the pixel centre. Where every access to an attribute is such a pair, the attribute is a plain perspective input
// (per-vertex attributes with barycentrics measured 1.25x and more on the RTX 5080, README "GPU time"); where it is
// read only by `v_interp_mov_f32 vD, p0, a.c`, it is a flat input (vertex 0 is the provoking vertex); otherwise it
// stays per-vertex. In the form: p1's value reaches p2's accumulator through the register's bitcasts and the lane
// select of its write under exec, and nothing else reads it but p2's own write (the lanes off keep the register as it
// was).
struct Pairs {
    std::vector<ValueId> p1, p2;         // the pairs of plain 32-bit attributes, in step
    std::vector<ValueId> p1_f16, p2_f16; // the pairs of plain packed 16-bit attributes, in step
    uint32_t plain = 0, flat = 0;        // attributes read as plain or flat inputs, a bit each
    bool ij_other = false;               // I or J read other than by such a pair: the barycentrics are needed
};

Pairs find_pairs(const IrModule& ir, bool allow_f16_plain) {
    const size_t n = ir.insts.size();
    std::vector<std::vector<ValueId>> users(n);
    for (size_t v = 1; v < n; v++) {
        const IrInst& d = ir.insts[v];
        if (d.flags & IF_Dead)
            continue;
        for (ValueId a : d.args)
            if (a)
                users[a].push_back(ValueId(v));
        for (size_t k = 0; k < d.extra.size(); k += (d.op == Op::Phi ? 2 : 1))
            if (d.extra[k])
                users[d.extra[k]].push_back(ValueId(v));
    }
    auto strip = [&](ValueId v) {
        while (ir.insts[v].op == Op::Bitcast || ir.insts[v].op == Op::Copy)
            v = ir.insts[v].args[0];
        return v;
    };
    auto is_entry = [&](ValueId v, EntryKind k) {
        v = strip(v);
        return ir.insts[v].op == Op::Entry && entry_kind(ir.insts[v].imm) == k;
    };
    auto exec_mask = [&](ValueId b) { // a lane select's condition: the mask its lane bit is of
        const IrInst& d = ir.insts[b];
        return d.op == Op::MaskLaneBit ? d.args[0] : b;
    };
    // the p2 a p1's value reaches as its accumulator alone, or 0
    auto partner = [&](ValueId p1) -> ValueId {
        ValueId v = p1, sel = 0;
        for (int guard = 0; guard < 8; guard++) {
            const std::vector<ValueId>& u = users[v];
            ValueId next = 0, p2 = 0, other = 0;
            for (ValueId w : u) {
                const IrInst& d = ir.insts[w];
                if (d.op == Op::InterpP2 && d.args[0] == v)
                    p2 = w;
                else if (d.op == Op::Bitcast || (d.op == Op::LaneSelect && d.args[1] == v && !sel))
                    next = next ? ValueId(~0u) : w;
                else if (sel && v == sel && d.op == Op::LaneSelect && d.args[2] == v)
                    other = w; // p2's write under exec keeps sel in the lanes off
                else
                    return 0;
            }
            if (p2) {
                if (u.size() != 1 + (other ? 1 : 0) + (next && next != ValueId(~0u) ? 1 : 0) || next)
                    return 0;
                if (sel) { // p1 ran under narrowed exec: p2 must write under the same exec (B-S7)
                    if (!other)
                        return 0;
                    const IrInst& ow = ir.insts[other];
                    if (strip(ow.args[1]) != p2 || exec_mask(ow.args[0]) != exec_mask(ir.insts[sel].args[0]))
                        return 0;
                }
                return p2;
            }
            if (!next || next == ValueId(~0u))
                return 0;
            if (ir.insts[next].op == Op::LaneSelect)
                sel = next;
            v = next;
        }
        return 0;
    };
    // Whether every observable use of a 32-bit value `start` reads only its low 16 bits (used when an
    // InterpP1llF16 temporary VGPR is reused as the paired InterpP2F16's destination register).
    auto low16_only = [&](ValueId start) -> bool {
        std::vector<uint8_t> seen(n, 0);
        std::vector<ValueId> work{start};
        seen[start] = 1;
        while (!work.empty()) {
            const ValueId v = work.back();
            work.pop_back();
            for (ValueId u : users[v]) {
                const IrInst& d = ir.insts[u];
                switch (d.op) {
                case Op::Copy:
                case Op::Bitcast:
                    if (!seen[u]) {
                        seen[u] = 1;
                        work.push_back(u);
                    }
                    break;
                case Op::LaneSelect:
                    if (d.args[0] == v)
                        return false;
                    if (!seen[u]) {
                        seen[u] = 1;
                        work.push_back(u);
                    }
                    break;
                case Op::CvtF32F16:
                    if ((f16_opsel(d.imm) & 1u) != 0u)
                        return false;
                    break;
                case Op::PackF16:
                    if ((d.args[0] == v && (f16_opsel(d.imm) & 1u) != 0u) ||
                        (d.args[1] == v && (f16_opsel(d.imm) & 2u) != 0u))
                        return false;
                    break;
                case Op::FFmaMixF32:
                case Op::FFmaMixLoF16:
                case Op::FFmaMixHiF16:
                    if (d.op != Op::FFmaMixF32 && d.args[3] == v && d.op != Op::FFmaMixHiF16)
                        return false;
                    for (int k = 0; k < 3; k++)
                        if (d.args[k] == v &&
                            (((pkf16_opsel_hi(d.imm) >> k) & 1u) == 0u || ((pkf16_opsel(d.imm) >> k) & 1u) != 0u))
                            return false;
                    break;
                case Op::F16Add:
                case Op::F16Sub:
                case Op::F16Mul:
                case Op::F16Min:
                case Op::F16Max:
                case Op::F16Cmp:
                    if ((d.args[0] == v && (f16_opsel(d.imm) & 1u) != 0u) ||
                        (d.args[1] == v && (f16_opsel(d.imm) & 2u) != 0u))
                        return false;
                    if (d.op != Op::F16Cmp && d.args[2] == v && f16_keep_hi(d.imm))
                        return false;
                    break;
                case Op::F16Fma:
                case Op::F16Min3:
                case Op::F16Max3:
                case Op::F16Med3:
                    for (int k = 0; k < 3; k++)
                        if (d.args[k] == v && ((f16_opsel(d.imm) >> k) & 1u) != 0u)
                            return false;
                    if (d.args[3] == v && f16_keep_hi(d.imm))
                        return false;
                    break;
                case Op::F16Trunc:
                case Op::F16Rcp:
                case Op::F16Rsq:
                case Op::F16Sqrt:
                case Op::F16Exp2:
                case Op::F16Sin:
                case Op::F16Cos:
                    if (d.args[0] == v && (f16_opsel(d.imm) & 1u) != 0u)
                        return false;
                    if (d.args[1] == v && f16_keep_hi(d.imm))
                        return false;
                    break;
                case Op::IAnd: {
                    uint32_t c = 0;
                    const ValueId oth = d.args[0] == v ? d.args[1] : d.args[0];
                    if (!ir.is_const32(oth, c) || (c & 0xffff0000u) != 0u)
                        return false;
                    break;
                }
                case Op::IShl: {
                    uint32_t c = 0;
                    if (d.args[0] != v || d.args[1] == v || !ir.is_const32(d.args[1], c) || (c & 31u) < 16u)
                        return false;
                    break;
                }
                default:
                    return false;
                }
            }
        }
        return true;
    };
    // The InterpP2F16 an InterpP1llF16 reaches as its accumulator (and optionally as dead old_dst of itself or another
    // InterpP2F16 when the shader compiler reused the p1 VGPR and every such destination reads only the low 16 bits).
    auto partner_f16 = [&](ValueId p1) -> ValueId {
        ValueId p2 = 0, sel = 0, other = 0;
        std::vector<ValueId> old_dst_users;
        std::vector<ValueId> work{p1};
        std::vector<ValueId> visited{p1};
        auto mark_vis = [&](ValueId w) {
            if (std::find(visited.begin(), visited.end(), w) != visited.end())
                return false;
            visited.push_back(w);
            return visited.size() <= 16;
        };
        while (!work.empty()) {
            const ValueId v = work.back();
            work.pop_back();
            for (ValueId w : users[v]) {
                const IrInst& d = ir.insts[w];
                if (d.op == Op::InterpP2F16) {
                    if (d.args[1] == v)
                        return 0;
                    if (d.args[0] == v) {
                        if (p2 && p2 != w)
                            return 0;
                        p2 = w;
                    }
                    if (d.args[2] == v)
                        old_dst_users.push_back(w);
                } else if (d.op == Op::Bitcast || d.op == Op::Copy) {
                    if (!mark_vis(w))
                        return 0;
                    work.push_back(w);
                } else if (d.op == Op::LaneSelect && d.args[1] == v && !sel) {
                    sel = w;
                    if (!mark_vis(w))
                        return 0;
                    work.push_back(w);
                } else if (sel && v == sel && d.op == Op::LaneSelect && d.args[2] == v && !other) {
                    other = w;
                } else {
                    return 0;
                }
            }
        }
        if (!p2)
            return 0;
        if (sel) {
            if (!other)
                return 0;
            const IrInst& ow = ir.insts[other];
            if (strip(ow.args[1]) != p2 || exec_mask(ow.args[0]) != exec_mask(ir.insts[sel].args[0]))
                return 0;
        }
        for (ValueId w : old_dst_users)
            if (!low16_only(w))
                return 0;
        return p2;
    };
    SlotMap am;
    std::string why;
    const bool mapped = slot_map(ir, SlotSide::pixel_inputs, am, why);
    Pairs r;
    std::array<uint8_t, 32> other{}, movp0{}, nonmov{};
    std::vector<uint8_t> paired(n, 0);
    for (size_t v = 1; v < n; v++) {
        const IrInst& d = ir.insts[v];
        if (d.flags & IF_Dead)
            continue;
        const uint32_t a = interp_attr(d.imm) & 31;
        switch (d.op) {
        case Op::InterpMov: // not a pair: an attribute it reads is not plain (today's find_pairs; P-4)
            (interp_param(d.imm) == 2 ? movp0 : nonmov)[a] = 1;
            other[a] = 1;
            break;
        case Op::InterpP1llF16: {
            nonmov[a] = 1;
            other[a] = 1; // packed 16-bit attributes never use 32-bit plain/flat; matched pairs go in p1_f16/p2_f16
            if (allow_f16_plain && mapped && am.packed[a] && is_entry(d.args[0], EntryKind::InterpI)) {
                const ValueId p2 = partner_f16(ValueId(v));
                const IrInst* q = p2 ? &ir.insts[p2] : nullptr;
                uint32_t pc = 0;
                const int32_t e = am.packed_element(a, interp_chan(d.imm), interp_high(d.imm), pc);
                if (q && q->block == d.block && q->imm == d.imm && is_entry(q->args[1], EntryKind::InterpJ) &&
                    (q->fp_mode == 0 || q->fp_mode == 3) && e >= 0 && ir.isg[e].component_type != 1 &&
                    ir.isg[e].component_type != 2) {
                    paired[v] = paired[p2] = 1;
                    r.p1_f16.push_back(ValueId(v));
                    r.p2_f16.push_back(p2);
                }
            }
            break;
        }
        case Op::InterpP2F16:
            nonmov[a] = other[a] = 1;
            break;
        case Op::InterpP1: {
            nonmov[a] = 1;
            const ValueId p2 = is_entry(d.args[0], EntryKind::InterpI) ? partner(ValueId(v)) : 0;
            const IrInst* q = p2 ? &ir.insts[p2] : nullptr;
            if (q && q->block == d.block && q->imm == d.imm && is_entry(q->args[1], EntryKind::InterpJ)) {
                paired[v] = paired[p2] = 1;
                r.p1.push_back(ValueId(v));
                r.p2.push_back(p2);
            } else {
                other[a] = 1;
            }
            break;
        }
        case Op::InterpP2:
            nonmov[a] = 1;
            break;
        default:
            break;
        }
    }
    for (size_t v = 1; v < n; v++) // a p2 without its p1
        if (ir.insts[v].op == Op::InterpP2 && !(ir.insts[v].flags & IF_Dead) && !paired[v])
            other[interp_attr(ir.insts[v].imm) & 31] = 1;
    // an integer element's channel cannot be interpolated by the device: its pairs stay per-vertex
    // a packed attribute is read register by register from the vertices' floats: never a 32-bit plain or flat input
    if (mapped)
        for (uint32_t a = 0; a < 32; a++)
            if (am.packed[a])
                other[a] = nonmov[a] = 1;
    for (size_t k = 0; k < r.p1.size(); k++) {
        const IrInst& d = ir.insts[r.p1[k]];
        const int32_t e = mapped ? am.element(interp_attr(d.imm), interp_chan(d.imm)) : -1;
        if (e < 0 || ir.isg[e].component_type == 1 || ir.isg[e].component_type == 2)
            other[interp_attr(d.imm) & 31] = 1;
    }
    for (uint32_t a = 0; a < 32; a++) {
        if (!other[a] && nonmov[a])
            r.plain |= 1u << a;
        if (movp0[a] && !nonmov[a])
            r.flat |= 1u << a;
    }
    // keep only the pairs of plain attributes; I and J are needed where anything else reads them
    std::vector<ValueId> p1, p2;
    for (size_t k = 0; k < r.p1.size(); k++)
        if (r.plain >> (interp_attr(ir.insts[r.p1[k]].imm) & 31) & 1) {
            p1.push_back(r.p1[k]);
            p2.push_back(r.p2[k]);
        }
    r.p1 = p1, r.p2 = p2;
    // Never mix PerVertexKHR / Flat with plain float Input on the same ISG1 element (Vulkan Location): drop any
    // packed 16-bit pair whose ISG1 element is also read per-vertex or flat anywhere in the shader.
    if (!r.p1_f16.empty() && mapped) {
        std::vector<uint8_t> elem_conflict(ir.isg.size(), 0);
        auto elem_of = [&](const IrInst& d) -> int32_t {
            const uint32_t a = interp_attr(d.imm), ch = interp_chan(d.imm);
            const bool f16 = d.op == Op::InterpP1llF16 || d.op == Op::InterpP2F16;
            if (a < 32 && am.packed[a]) {
                uint32_t pc = 0;
                return f16 ? am.packed_element(a, ch, interp_high(d.imm), pc) : -1;
            }
            return am.element(a, ch);
        };
        for (size_t v = 1; v < n; v++) {
            const IrInst& d = ir.insts[v];
            if (d.flags & IF_Dead)
                continue;
            const uint32_t a = interp_attr(d.imm) & 31;
            bool conflict = false;
            if (d.op == Op::InterpMov)
                conflict = true; // either PerVertexKHR or Flat
            else if (d.op == Op::InterpP1 || d.op == Op::InterpP2)
                conflict = (r.plain >> a & 1) == 0;
            else if (d.op == Op::InterpP1llF16 || d.op == Op::InterpP2F16)
                conflict = !paired[v];
            if (conflict) {
                const int32_t e = elem_of(d);
                if (e >= 0 && size_t(e) < elem_conflict.size())
                    elem_conflict[e] = 1;
            }
        }
        std::vector<ValueId> f1, f2;
        for (size_t k = 0; k < r.p1_f16.size(); k++) {
            const IrInst& d = ir.insts[r.p1_f16[k]];
            uint32_t pc = 0;
            const int32_t e = am.packed_element(interp_attr(d.imm), interp_chan(d.imm), interp_high(d.imm), pc);
            if (e >= 0 && size_t(e) < elem_conflict.size() && !elem_conflict[e]) {
                f1.push_back(r.p1_f16[k]);
                f2.push_back(r.p2_f16[k]);
            }
        }
        r.p1_f16 = std::move(f1);
        r.p2_f16 = std::move(f2);
    }
    // Exec never widens past the launch mask and no lane reads another's: a lane off at launch is a helper from
    // start to end, and what it keeps in a register (a lane select's old value under the launch mask) reaches no
    // export and no other lane. Within the launch mask: the launch mask, and what and, and-not, a select and a join
    // make of it (a compare's mask anded in narrows it; s_wqm, -1 and a mask made of data widen it).
    std::vector<int8_t> within(n, -1); // -1 not yet known
    std::function<bool(ValueId)> narrow = [&](ValueId m) -> bool {
        if (within[m] >= 0)
            return within[m] != 0;
        within[m] = 1; // a join's cycle: assumed, and confirmed by its other operands
        const IrInst& d = ir.insts[m];
        bool all = true, r = false;
        switch (d.op) {
        case Op::MaskEntry:
            r = true;
            break;
        case Op::MaskConst:
            r = ir.is_const_mask(m, all) && !all;
            break;
        case Op::MaskAnd:
            r = narrow(d.args[0]) || narrow(d.args[1]);
            break;
        case Op::MaskAndN2:
            r = narrow(d.args[0]);
            break;
        case Op::MaskSelect:
            r = narrow(d.args[1]) && narrow(d.args[2]);
            break;
        case Op::Phi:
            r = true;
            for (size_t k = 0; k < d.extra.size(); k += 2)
                r = r && narrow(d.extra[k]);
            break;
        default:
            r = false;
            break;
        }
        within[m] = r ? 1 : 0;
        return r;
    };
    // Exec never widens past the launch mask and no lane reads another's: a helper never runs at all.
    bool launch_exec_only = true;
    for (size_t v = 1; v < n && launch_exec_only; v++) {
        const IrInst& d = ir.insts[v];
        if ((d.flags & IF_Dead) || users[v].empty())
            continue;
        if (d.op == Op::LaneSelect && ir.insts[d.args[0]].op == Op::MaskLaneBit && !narrow(ir.insts[d.args[0]].args[0]))
            launch_exec_only = false; // a write under an exec past the launch mask
        else if (d.op > Op::LaneSelect && d.op <= Op::WorkgroupAny)
            launch_exec_only = false; // a cross-lane operation
        else if (d.op == Op::ImgSample &&
                 (d.sub == uint8_t(ImgSampleKind::Sample) || d.sub == uint8_t(ImgSampleKind::SampleB) ||
                  d.sub == uint8_t(ImgSampleKind::SampleO) || d.sub == uint8_t(ImgSampleKind::GetLod)))
            launch_exec_only = false; // implicit derivatives: the quad's other lanes' coordinates
    }
    // Whether what a helper holds in `v` can be seen: followed forward through every value made from it, it reaches
    // no write under a mask that may hold a helper, no side effect not within the launch mask, no cross-lane read or
    // implicit derivative, no ballot or branch. (A lane off under the launch mask is a helper; what it computes is
    // seen only so.)
    auto helper_unseen = [&](ValueId start) {
        std::vector<uint8_t> seen(n, 0);
        std::vector<ValueId> work{start};
        seen[start] = 1;
        auto exec_narrow = [&](ValueId b) { // a side effect's or write's exec lane bit
            bool c = false;
            if (ir.is_const_bool(b, c))
                return !c;
            return ir.insts[b].op == Op::MaskLaneBit && narrow(ir.insts[b].args[0]);
        };
        while (!work.empty()) {
            const ValueId v = work.back();
            work.pop_back();
            for (ValueId u : users[v]) {
                const IrInst& d = ir.insts[u];
                switch (d.op) {
                case Op::LaneSelect: // the helper's lane takes the new value only where the mask may hold it
                    if (d.args[1] == v && !exec_narrow(d.args[0]))
                        return false;
                    break;
                case Op::Export:
                    if (!exec_narrow(d.extra.empty() ? 0 : d.extra[0]))
                        return false;
                    continue; // nothing made
                case Op::ImgStore:
                case Op::ImgAtomic:
                    if (!exec_narrow(d.args[0]))
                        return false;
                    if (d.ty == Ty::Void)
                        continue;
                    break;
                case Op::ImgSample:
                    if (d.sub == uint8_t(ImgSampleKind::Sample) || d.sub == uint8_t(ImgSampleKind::SampleB) ||
                        d.sub == uint8_t(ImgSampleKind::SampleO) || d.sub == uint8_t(ImgSampleKind::GetLod))
                        return false; // implicit derivatives: the quad's other lanes read it
                    break;
                case Op::BufStore:
                case Op::BufStoreFmt:
                case Op::BufAtomic:
                case Op::GlobalStore:
                case Op::GlobalAtomic:
                case Op::LdsWrite:
                case Op::LdsAtomic:
                case Op::LdsRead:
                case Op::SendMsg:
                case Op::CondBranch:
                case Op::Return:
                    return false; // a side effect or a decision whose exec this check does not follow
                default:
                    if ((d.op >= Op::MaskFromLane && d.op <= Op::WorkgroupAny) || d.ty == Ty::Mask)
                        return false; // a ballot, a mask or a cross-lane read: other lanes see it
                    break;
                }
                if (!seen[u]) {
                    seen[u] = 1;
                    work.push_back(u);
                }
            }
        }
        return true;
    };
    // A mask on in every invocation the pixel stage runs: all ones, or the launch mask's whole quads (s_wqm of it;
    // every quad has a covered pixel, and the stage runs full quads).
    auto every_invocation = [&](ValueId m) {
        bool all = false;
        if (ir.is_const_mask(m, all))
            return all;
        const IrInst& d = ir.insts[m];
        return d.op == Op::MaskWqm && ir.insts[d.args[0]].op == Op::MaskEntry;
    };
    // a lane select that keeps e only in lanes that never exist or never show: under a mask on in every invocation,
    // or under the launch mask itself where the helpers it leaves off never run or never show what they hold
    // Whether lane bit a implies c: the same value; c a conjunction both of whose sides a implies, or a disjunction one
    // of whose sides it does; a a conjunction one of whose sides implies c (a write under a narrower exec than c's), a
    // disjunction both of whose sides do, or a join all of whose values do (a loop's around its back edge: the
    // greatest fixpoint, the pair being decided taken to hold).
    std::set<std::pair<ValueId, ValueId>> implying, mask_implying;
    std::function<bool(ValueId, ValueId)> implies, mask_implies;
    // two joins of one block: on each edge, a's value implies c's (keyed by the pair, taken to hold while decided)
    auto edgewise = [&](ValueId a, ValueId c, std::set<std::pair<ValueId, ValueId>>& deciding,
                        const std::function<bool(ValueId, ValueId)>& rel) {
        const IrInst &d = ir.insts[a], &t = ir.insts[c];
        if (d.op != Op::Phi || t.op != Op::Phi || d.block != t.block)
            return false;
        if (!deciding.insert({a, c}).second)
            return true;
        bool r = true;
        for (size_t k = 0; k + 1 < d.extra.size() && r; k += 2) {
            ValueId tc = 0;
            for (size_t q = 0; q + 1 < t.extra.size(); q += 2)
                if (t.extra[q + 1] == d.extra[k + 1])
                    tc = t.extra[q];
            r = tc && rel(d.extra[k], tc);
        }
        deciding.erase({a, c});
        return r;
    };
    implies = [&](ValueId a, ValueId c) {
        if (a == c)
            return true;
        const IrInst& tc = ir.insts[c];
        if (tc.op == Op::Extract && tc.sub == 1 && ir.insts[tc.args[0]].op == Op::Dpp16) {
            // a DPP16's write bit, true in every lane when no row or bank is masked, an out-of-row source writes 0
            // (bound_ctrl) and an inactive one is fetched (fi): ir.h's write_ok
            const uint64_t im = ir.insts[tc.args[0]].imm;
            if (dpp16_row_mask(im) == 0xf && dpp16_bank_mask(im) == 0xf && dpp16_bound_ctrl(im) && dpp16_fi(im))
                return true;
        }
        if (edgewise(a, c, implying, implies))
            return true;
        const IrInst& t = ir.insts[c];
        if (t.op == Op::LAnd && implies(a, t.args[0]) && implies(a, t.args[1]))
            return true;
        if (t.op == Op::LOr && (implies(a, t.args[0]) || implies(a, t.args[1])))
            return true;
        const IrInst& d = ir.insts[a];
        switch (d.op) {
        case Op::MaskLaneBit: // the lifter's form: each write under exec has its own lane bit of the mask
            return mask_implies(d.args[0], c);
        case Op::LAnd:
            return implies(d.args[0], c) || implies(d.args[1], c);
        case Op::LOr:
            return implies(d.args[0], c) && implies(d.args[1], c);
        case Op::Phi: {
            if (!implying.insert({a, c}).second)
                return true;
            bool r = true;
            for (size_t k = 0; k < d.extra.size() && r; k += 2)
                r = implies(d.extra[k], c);
            implying.erase({a, c});
            return r;
        }
        default:
            return false;
        }
    };
    // Whether the lanes of mask m lie within those of lane bit c: c a lane bit of m or of a mask containing it, or a
    // conjunction both of whose sides m lies within (a disjunction: either), m a
    // ballot of a bit implying c (in the pixel stage a lane past the quad is never on: the quad screen's), a
    // conjunction one of whose sides does, an and-not whose first does, or a join all of whose values do.
    std::function<bool(ValueId, ValueId)> mask_within = [&](ValueId m, ValueId mc) { // lanes(m) within lanes(mc)
        if (m == mc)
            return true;
        const IrInst& d = ir.insts[m];
        switch (d.op) {
        case Op::MaskAnd:
            return mask_within(d.args[0], mc) || mask_within(d.args[1], mc);
        case Op::MaskAndN2:
            return mask_within(d.args[0], mc);
        default:
            return false;
        }
    };
    mask_implies = [&](ValueId m, ValueId c) {
        if (edgewise(m, c, mask_implying, mask_implies))
            return true;
        const IrInst& t = ir.insts[c];
        if (t.op == Op::MaskLaneBit && mask_within(m, t.args[0]))
            return true;
        if (t.op == Op::LAnd && mask_implies(m, t.args[0]) && mask_implies(m, t.args[1]))
            return true;
        if (t.op == Op::LOr && (mask_implies(m, t.args[0]) || mask_implies(m, t.args[1])))
            return true;
        const IrInst& d = ir.insts[m];
        switch (d.op) {
        case Op::MaskFromLane:
            return implies(d.args[0], c);
        case Op::MaskAnd:
            return mask_implies(d.args[0], c) || mask_implies(d.args[1], c);
        case Op::MaskAndN2:
            return mask_implies(d.args[0], c);
        case Op::Phi: {
            if (!mask_implying.insert({m, c}).second)
                return true;
            bool r = true;
            for (size_t k = 0; k < d.extra.size() && r; k += 2)
                r = mask_implies(d.extra[k], c);
            mask_implying.erase({m, c});
            return r;
        }
        default:
            return false;
        }
    };
    auto implicit = [&](const IrInst& d) {
        return d.op == Op::ImgSample &&
               (d.sub == uint8_t(ImgSampleKind::Sample) || d.sub == uint8_t(ImgSampleKind::SampleB) ||
                d.sub == uint8_t(ImgSampleKind::SampleO) || d.sub == uint8_t(ImgSampleKind::GetLod));
    };
    // A select that keeps the launch value e only in lanes that never exist or never show: under a mask on in every
    // invocation, or under the launch mask itself where the helpers it leaves off never run or never show what they
    // hold (the launch mask: a lane off under a narrower mask is launched, and comes back on when exec is restored; the
    // second reading's P-2).
    auto kept_unseen = [&](ValueId w) {
        const IrInst& d = ir.insts[w];
        if (ir.insts[d.args[0]].op != Op::MaskLaneBit)
            return false;
        const ValueId m = ir.insts[d.args[0]].args[0];
        return every_invocation(m) || (ir.insts[m].op == Op::MaskEntry && (launch_exec_only || helper_unseen(w)));
    };
    // Whether the launch value e (I or J) is read other than by a pair, which takes its attribute as a plain input.
    // Followed forward, each value carries a lane bit c: only the lanes where c is off may hold what e held (0: any
    // lane). A select under a bit c2 keeping such a value leaves it in the lanes where both are off; a use predicated
    // on a bit implying c (a load, store or export under exec, a select's new value, a compare under exec) does not
    // read those lanes; lane-local arithmetic carries them. Anything else that meets such a lane is a read: a
    // cross-lane operation, an implicit derivative (the quad's other lanes), a ballot, a branch, or a use predicated
    // more widely.
    auto read_by_pair = [&](ValueId e) {
        std::unordered_map<ValueId, ValueId> cof;
        std::vector<ValueId> work;
        // which half of a value may hold e's bits: 0 either, 1 only the high (a 16-bit write of the low half kept the
        // rest), 2 only the low
        std::unordered_map<ValueId, uint8_t> half;
        auto merge = [&](ValueId u, ValueId c, uint8_t h = 0) { // u may hold e's value where c is off
            auto hit = half.find(u);
            if (hit == half.end())
                half[u] = h;
            else if (hit->second != h && hit->second != 0) {
                hit->second = 0;
                work.push_back(u); // its users again, with every bit
            }
            auto it = cof.find(u);
            if (it == cof.end()) {
                cof[u] = c;
                work.push_back(u);
                return;
            }
            const ValueId old = it->second;
            if (old == c || old == 0 || (c && implies(old, c)))
                return; // the lanes already followed cover these
            it->second = c && implies(c, old) ? c : 0;
            work.push_back(u);
        };
        merge(e, 0);
        auto launch = [&](ValueId v) { return v == e || (ir.insts[v].op == Op::Bitcast && ir.insts[v].args[0] == e); };
        while (!work.empty()) {
            const ValueId v = work.back();
            work.pop_back();
            const ValueId c = cof[v];
            auto under = [&](ValueId x) { return c && x && implies(x, c); };
            for (ValueId u : users[v]) {
                const IrInst& d = ir.insts[u];
                if (launch(v) && (std::find(r.p1.begin(), r.p1.end(), u) != r.p1.end() ||
                                  std::find(r.p2.begin(), r.p2.end(), u) != r.p2.end() ||
                                  std::find(r.p1_f16.begin(), r.p1_f16.end(), u) != r.p1_f16.end() ||
                                  (std::find(r.p2_f16.begin(), r.p2_f16.end(), u) != r.p2_f16.end() && d.args[2] != v)))
                    continue; // a pair: the plain input
                bool absorbed = false;
                switch (d.op) {
                case Op::LaneSelect:
                    if (d.args[2] == v && d.args[1] != v) {
                        if (launch(v) && kept_unseen(u))
                            continue;
                        // where both are off: c's lanes, or the select's (either covers them); none where the
                        // select's bit is on in every invocation
                        const ValueId c2 = d.args[0];
                        bool all = false;
                        if ((ir.is_const_bool(c2, all) && all) ||
                            (ir.insts[c2].op == Op::MaskLaneBit && every_invocation(ir.insts[c2].args[0])))
                            continue;
                        merge(u, c == 0 ? c2 : implies(c2, c) ? c : c2);
                        continue;
                    }
                    absorbed = d.args[1] == v && d.args[2] != v && under(d.args[0]);
                    break;
                case Op::DsSwizzle: // the quad's lanes on under its exec, or 0 for one off (spv_wave.cpp's quad form)
                    absorbed = c && d.args[1] && mask_implies(d.args[1], c);
                    break;
                case Op::PermLaneX16: { // the old value, kept only where the source lane is off: under all-on exec,
                                        // none
                    bool all = false;
                    absorbed = d.args[0] == v && d.args[1] != v && !d.extra.empty() &&
                               ir.is_const_mask(d.extra[0], all) && all;
                    break;
                }
                case Op::InterpP2F16: // writes low 16 bits, keeping old_dst's high 16 bits
                    if (d.args[2] == v && d.args[0] != v &&
                        (d.args[1] != v || std::find(r.p2_f16.begin(), r.p2_f16.end(), u) != r.p2_f16.end())) {
                        const uint8_t hv = half.count(v) ? half[v] : 0;
                        if (hv == 2)
                            continue; // only the low half held e's bits, now overwritten
                        merge(u, c, 1);
                        continue;
                    }
                    break;
                case Op::FFmaMixLoF16: // a 16-bit write: the old value's other half kept
                case Op::FFmaMixHiF16:
                    if (d.args[3] == v && d.args[0] != v && d.args[1] != v && d.args[2] != v) {
                        const uint8_t keep = d.op == Op::FFmaMixLoF16 ? 1 : 2; // the half of v it keeps
                        const uint8_t hv = half.count(v) ? half[v] : 0;
                        if (hv && hv != keep)
                            continue; // the half that held e's bits overwritten
                        merge(u, c, keep);
                        continue;
                    }
                    break;
                case Op::IShl:    // a shift by 16 or more drops the high half
                case Op::ILShr: { // and this the low
                    uint32_t k = 0;
                    const uint8_t hv = half.count(v) ? half[v] : 0;
                    absorbed = d.args[0] == v && d.args[1] != v && ir.is_const32(d.args[1], k) && (k & 31) >= 16 &&
                               hv == (d.op == Op::IShl ? 1 : 2);
                    break;
                }
                case Op::LAnd: // false where the other side is: a compare made under exec
                    absorbed = (d.args[0] == v && under(d.args[1])) || (d.args[1] == v && under(d.args[0]));
                    break;
                case Op::ImgSample:
                case Op::ImgLoad:
                    if (implicit(d) || (!d.extra.empty() && d.extra.back() == v))
                        return false; // the neighbours' coordinates, or the value kept where exec is off
                    absorbed = under(d.args[0]);
                    break;
                case Op::ImgStore:
                case Op::ImgAtomic:
                case Op::BvhIntersect:
                    absorbed = under(d.args[0]);
                    break;
                case Op::BufLoad:
                case Op::BufStore:
                case Op::BufStoreFmt:
                case Op::BufAtomic:
                    absorbed = d.extra.size() > 3 && under(d.extra[3]);
                    break;
                case Op::BufLoadFmt:
                    if (d.extra.size() > 4 && d.extra[4] == v)
                        return false;
                    absorbed = d.extra.size() > 3 && under(d.extra[3]);
                    break;
                case Op::GlobalLoad:
                case Op::GlobalStore:
                case Op::GlobalAtomic:
                case Op::Export:
                    absorbed = !d.extra.empty() && under(d.extra[0]);
                    break;
                case Op::LdsRead:
                    if (d.args[2] == v)
                        return false;
                    absorbed = under(d.args[1]);
                    break;
                case Op::LdsWrite:
                case Op::LdsAtomic:
                    absorbed = under(d.args[3]);
                    break;
                default:
                    break;
                }
                if (absorbed)
                    continue;
                const bool lane_local =
                    d.ty != Ty::Mask &&
                    ((d.op >= Op::Phi && d.op <= Op::Hi32) || (d.op >= Op::LNot && d.op <= Op::CvtPkU8F32) ||
                     (d.op >= Op::InterpP1 && d.op <= Op::InterpAttr) || d.op == Op::LaneSelect);
                if (!lane_local)
                    return false;
                // a copy, bitcast, join or select moves the value whole: the half that may hold e's bits stays
                const bool whole = d.op == Op::Copy || d.op == Op::Bitcast || d.op == Op::Phi ||
                                   d.op == Op::LaneSelect || d.op == Op::Select;
                merge(u, c, whole && half.count(v) ? half[v] : 0);
            }
        }
        return true;
    };
    for (ValueId e : ir.entry_values)
        if (ir.insts[e].op == Op::Entry &&
            (entry_kind(ir.insts[e].imm) == EntryKind::InterpI || entry_kind(ir.insts[e].imm) == EntryKind::InterpJ) &&
            !read_by_pair(e))
            r.ij_other = true;
    return r;
}

// The pairs, found once a module (ctx.writer_vec_cache "ps.pairs": count32, p1, p2, count16, p1_f16, p2_f16, plain,
// flat, ij_other).
Pairs pairs(SpvEmitCtx& ctx) {
    std::vector<uint32_t>& w = ctx.writer_vec_cache["ps.pairs"];
    if (w.empty()) {
        const bool allow_f16_plain = !ctx.ir.compute_shell && !ctx.opts.debug.exact_mul_legacy;
        const Pairs p = find_pairs(*ctx.program, allow_f16_plain);
        w.push_back(uint32_t(p.p1.size()));
        w.insert(w.end(), p.p1.begin(), p.p1.end());
        w.insert(w.end(), p.p2.begin(), p.p2.end());
        w.push_back(uint32_t(p.p1_f16.size()));
        w.insert(w.end(), p.p1_f16.begin(), p.p1_f16.end());
        w.insert(w.end(), p.p2_f16.begin(), p.p2_f16.end());
        w.push_back(p.plain);
        w.push_back(p.flat);
        w.push_back(p.ij_other);
    }
    Pairs r;
    const size_t k = w[0];
    r.p1.assign(w.begin() + 1, w.begin() + ptrdiff_t(1 + k));
    r.p2.assign(w.begin() + ptrdiff_t(1 + k), w.begin() + ptrdiff_t(1 + 2 * k));
    const size_t off16 = 1 + 2 * k;
    const size_t k16 = w[off16];
    r.p1_f16.assign(w.begin() + ptrdiff_t(off16 + 1), w.begin() + ptrdiff_t(off16 + 1 + k16));
    r.p2_f16.assign(w.begin() + ptrdiff_t(off16 + 1 + k16), w.begin() + ptrdiff_t(off16 + 1 + 2 * k16));
    const size_t tail = off16 + 1 + 2 * k16;
    r.plain = w[tail], r.flat = w[tail + 1], r.ij_other = w[tail + 2] != 0;
    return r;
}

// Whether mask `m` (or lane bit `b`) is provably set on every covered (non-helper) launch pixel (B-hot H3).
struct EntryVis {
    ValueId id;
    bool* hit;
};
bool b1_implies_launch_exec(const IrModule& ir, ValueId b, std::vector<EntryVis>& vis, int depth = 0);

bool mask_implies_launch_exec(const IrModule& ir, ValueId m, std::vector<EntryVis>& vis, int depth = 0) {
    if (!m || depth > 24)
        return false;
    const IrInst& d = ir.insts[m];
    switch (d.op) {
    case Op::MaskEntry:
        return true;
    case Op::MaskConst:
        return d.imm != 0;
    case Op::Copy:
    case Op::MaskWqm: // WQM widens a mask: superset of its argument
        return mask_implies_launch_exec(ir, d.args[0], vis, depth + 1);
    case Op::MaskOr:
        return mask_implies_launch_exec(ir, d.args[0], vis, depth + 1) ||
               mask_implies_launch_exec(ir, d.args[1], vis, depth + 1);
    case Op::MaskAnd:
        return mask_implies_launch_exec(ir, d.args[0], vis, depth + 1) &&
               mask_implies_launch_exec(ir, d.args[1], vis, depth + 1);
    case Op::MaskSelect:
        return mask_implies_launch_exec(ir, d.args[1], vis, depth + 1) &&
               mask_implies_launch_exec(ir, d.args[2], vis, depth + 1);
    case Op::MaskFromLane:
        return b1_implies_launch_exec(ir, d.args[0], vis, depth + 1);
    case Op::Phi: {
        if (d.extra.empty())
            return false;
        for (const EntryVis& e : vis)
            if (e.id == m) {
                *e.hit = true;
                return true;
            }
        bool hit_self = false;
        vis.push_back({m, &hit_self});
        bool all = true, has_base = false;
        for (size_t k = 0; all && k < d.extra.size(); k += 2) {
            const bool prev = hit_self;
            hit_self = false;
            all = mask_implies_launch_exec(ir, d.extra[k], vis, depth + 1);
            if (all && !hit_self)
                has_base = true;
            hit_self = prev || hit_self;
        }
        vis.pop_back();
        return all && has_base;
    }
    default:
        return false;
    }
}

bool b1_implies_launch_exec(const IrModule& ir, ValueId b, std::vector<EntryVis>& vis, int depth) {
    if (!b)
        return true;
    if (depth > 24)
        return false;
    const IrInst& d = ir.insts[b];
    switch (d.op) {
    case Op::ConstBool:
        return d.imm != 0;
    case Op::Copy:
        return b1_implies_launch_exec(ir, d.args[0], vis, depth + 1);
    case Op::MaskLaneBit:
        return mask_implies_launch_exec(ir, d.args[0], vis, depth + 1);
    case Op::LOr:
        return b1_implies_launch_exec(ir, d.args[0], vis, depth + 1) ||
               b1_implies_launch_exec(ir, d.args[1], vis, depth + 1);
    case Op::LAnd:
        return b1_implies_launch_exec(ir, d.args[0], vis, depth + 1) &&
               b1_implies_launch_exec(ir, d.args[1], vis, depth + 1);
    case Op::Select:
    case Op::LaneSelect:
        return b1_implies_launch_exec(ir, d.args[1], vis, depth + 1) &&
               b1_implies_launch_exec(ir, d.args[2], vis, depth + 1);
    case Op::Phi: {
        if (d.extra.empty())
            return false;
        for (const EntryVis& e : vis)
            if (e.id == b) {
                *e.hit = true;
                return true;
            }
        bool hit_self = false;
        vis.push_back({b, &hit_self});
        bool all = true, has_base = false;
        for (size_t k = 0; all && k < d.extra.size(); k += 2) {
            const bool prev = hit_self;
            hit_self = false;
            all = b1_implies_launch_exec(ir, d.extra[k], vis, depth + 1);
            if (all && !hit_self)
                has_base = true;
            hit_self = prev || hit_self;
        }
        vis.pop_back();
        return all && has_base;
    }
    default:
        return false;
    }
}

bool implies_launch_exec(const IrModule& ir, ValueId b) {
    std::vector<EntryVis> vis;
    return b1_implies_launch_exec(ir, b, vis);
}

// Whether every path from entry to return executes an `exp ... done` whose exec covers every non-helper launch pixel.
// When true, no non-helper pixel can ever be killed by the shader, so v_valid and OpDemoteToHelperInvocation are
// unnecessary (preserving early depth testing on the GPU; B-hot H3).
bool pixel_always_valid_impl(const IrModule& ir) {
    bool has_done = false;
    std::vector<uint8_t> blk_done(ir.blocks.size(), 0);
    for (BlockId b : ir.rpo) {
        const IrBlock& B = ir.blocks[b];
        if (B.dead)
            continue;
        for (ValueId v : B.body) {
            const IrInst& ins = ir.insts[v];
            if ((ins.flags & IF_Dead) || ins.op != Op::Export || !exp_done(ins.imm))
                continue;
            has_done = true;
            if (!implies_launch_exec(ir, ins.extra.empty() ? 0 : ins.extra[0]))
                return false;
            blk_done[b] = 1;
        }
    }
    if (!has_done || ir.blocks.empty())
        return false;
    std::vector<uint8_t> vis(ir.blocks.size(), 0);
    std::vector<BlockId> stk{0};
    vis[0] = 1;
    while (!stk.empty()) {
        const BlockId b = stk.back();
        stk.pop_back();
        if (blk_done[b])
            continue;
        const IrBlock& B = ir.blocks[b];
        if (B.term && ir.insts[B.term].op == Op::Return)
            return false;
        for (BlockId s : B.succs)
            if (s < ir.blocks.size() && !ir.blocks[s].dead && !vis[s]) {
                vis[s] = 1;
                stk.push_back(s);
            }
    }
    return true;
}

struct PixelShell final : StageShell {
    uint32_t v_frag_coord = 0, v_bary = 0, v_face = 0, v_helper = 0, v_sg_lane = 0;
    uint32_t v_valid = 0;            // the pixel's bit of exec at the last export (`done`): false kills the pixel
    uint32_t quad_mask_member = ~0u; // push-constant struct member for quad_sample_mask (offset 144)
    bool always_valid = false;

    uint32_t input(SpvEmitCtx& ctx, uint32_t& var, uint32_t type, uint32_t builtin, bool is_volatile = false) {
        if (!var) {
            var = ctx.m.variable(ctx.m.t_ptr(spv::Input, type), spv::Input);
            ctx.m.decorate(var, spv::DecBuiltIn, {builtin});
            if (is_volatile && !ctx.vulkan_memory_model)
                ctx.m.decorate(var, kDecVolatile);
            if (type == ctx.t_u32) // a fragment's integer input
                ctx.m.decorate(var, spv::DecFlat);
            ctx.interface.push_back(var);
        }
        if (is_volatile && ctx.vulkan_memory_model)
            return ctx.m.op(spv::OpLoad, type, {var, spv::MemVolatile});
        return ctx.m.op(spv::OpLoad, type, {var});
    }

    void declare_vars(SpvEmitCtx& ctx) override {
        const IrModule& ir = ctx.ir;
        ctx.is_quad_model = true;
        const uint32_t arr = ctx.m.t_array(ctx.t_u32, kArgDwords);
        ctx.m.decorate(arr, spv::DecArrayStride, {4});
        const uint32_t st = ctx.m.id();
        const bool safe = needs_safe_address(*ctx.program);
        const bool nb_push = ctx.opts.native_buffer_caps.supports_zero_span();
        const bool qsm = ctx.opts.quad_sample_mask;
        std::vector<uint32_t> fields = {st, ctx.t_u64, ctx.t_u64, arr};
        if (safe)
            fields.push_back(ctx.t_u64);
        if (nb_push) {
            fields.push_back(ctx.t_u64);
            fields.push_back(ctx.t_u64);
        }
        if (qsm)
            fields.push_back(ctx.t_u64);
        spv::Module::put(ctx.m.globals, spv::OpTypeStruct, fields.data(), fields.size());
        ctx.m.decorate(st, spv::DecBlock);
        ctx.m.member_decorate(st, 0, spv::DecOffset, {0});
        ctx.m.member_decorate(st, 1, spv::DecOffset, {8});
        ctx.m.member_decorate(st, 2, spv::DecOffset, {16});
        uint32_t next_member = 3;
        if (safe) {
            ctx.m.member_decorate(st, next_member, spv::DecOffset, {120});
            ctx.writer_cache[kShellPushSafeKey] = next_member++;
        }
        if (nb_push) {
            ctx.m.member_decorate(st, next_member, spv::DecOffset, {native_buf::kZeroSpanPushOffset});
            ctx.writer_cache[kShellPushZeroSpanKey] = next_member++;
            ctx.m.member_decorate(st, next_member, spv::DecOffset, {native_buf::kNativeBufferWitnessPushOffset});
            ctx.writer_cache[kShellPushWitnessKey] = next_member++;
        }
        if (qsm) {
            ctx.m.member_decorate(st, next_member, spv::DecOffset, {native_buf::kQuadSampleMaskPushOffset});
            quad_mask_member = next_member++;
        }
        // A pixel whose lane is off at the program's last export (`exp ... done vm`: exec is then the valid mask) is
        // killed on the console: no colour and no depth (design 5.7). Its bit is kept here, false until that export,
        // and a pixel left false is demoted once at the end, after the body, so derivatives before keep their helpers.
        // Omitted when every path reaches `exp ... done` under launch exec (Vulkan already drops helper outputs, and
        // omitting OpDemoteToHelperInvocation preserves early depth testing; B-hot H3).
        always_valid = pixel_always_valid_impl(ir);
        if (!always_valid) {
            for (size_t v = 1; v < ir.insts.size() && !v_valid; v++)
                if (ir.insts[v].op == Op::Export && exp_done(ir.insts[v].imm) && !(ir.insts[v].flags & IF_Dead)) {
                    v_valid = ctx.m.id();
                    spv::Module::put(ctx.m.globals, spv::OpVariable,
                                     {ctx.m.t_ptr(spv::Private, ctx.t_bool), v_valid, spv::Private, ctx.cbool(false)});
                    ctx.interface.push_back(v_valid);
                }
        }
        ctx.v_push = ctx.m.variable(ctx.m.t_ptr(spv::PushConstant, st), spv::PushConstant);
        ctx.interface.push_back(ctx.v_push);
        if (ir.uses_psb) // the program's loads are through 64-bit addresses: the capability and the model
            ctx.t_pu32_psb();
        // ctx.wave_mode is the pixel rule's (wave_mode_pixel.cpp), taken whole by the core.
        // The lane, the quad corner (SubgroupLocalInvocationId & 3, Flat): every quad-model operation reads it
        // (spv_wave.cpp's quad_corner); a driver drops it where nothing does. That this is the console's corner
        // (x & 1) + 2 (y & 1) rests on draws, not on a guarantee read in the specification: tests/quad_draw.py (a
        // QUAD_PERM 1,0,3,2 swizzle from corner 3 reads the pixel one to the left) and the reads by corner in
        // tests/ir_draw/ps_quad_windows.py, on llvmpipe, the Radeon and the RTX 5080.
        ctx.v_lane = ctx.add_private_var(ctx.t_u32);
    }

    bool materialize_entry(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) override {
        if (ins.op == Op::MaskEntry) {
            // a pixel's exec at entry is "not a helper" (design section 3; the console launches the covered pixels
            // only), read through a volatile HelperInvocation (SPIR-V 1.6)
            const uint32_t on = ctx.m.op(spv::OpLogicalNot, ctx.t_bool,
                                         {input(ctx, v_helper, ctx.t_bool, kBuiltInHelperInvocation, true)});
            // the integer form: the quad's four bits (a quad ballot), 0 past the quad (lanes never launched)
            ctx.block_val[id] = ctx.wave_mode == WaveMode::Independent ? on : ctx.mask_from_lane(on);
            return true;
        }
        const uint32_t idx = entry_index(ins.imm);
        switch (entry_kind(ins.imm)) {
        case EntryKind::ResBase:
            ctx.block_val[id] = ctx.push_member(kPushResBase, ctx.t_u64);
            return true;
        case EntryKind::SmpBase:
            ctx.block_val[id] = ctx.push_member(kPushSmpBase, ctx.t_u64);
            return true;
        case EntryKind::SafeAddr:
            ctx.block_val[id] = ctx.safe_addr();
            return true;
        case EntryKind::DriverZero:
            ctx.block_val[id] = ctx.c32(0);
            return true;
        case EntryKind::LaneId:
            ctx.block_val[id] = ctx.lane_id();
            return true;
        case EntryKind::RootArg: {
            if (idx >= kArgDwords)
                return ctx.fail(Reason::unsupported_form, ins, "a root argument past the parameter block's dwords");
            const uint32_t p = ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::PushConstant, ctx.t_u32),
                                        {ctx.v_push, ctx.c32(kPushArgs), ctx.c32(idx)});
            ctx.block_val[id] = ctx.m.op(spv::OpLoad, ctx.t_u32, {p});
            return true;
        }
        case EntryKind::PrimMask: // m0: the interpolations read their attribute directly (5.6)
            ctx.block_val[id] = ctx.c32(0);
            return true;
        case EntryKind::PopsOverlap: // the section is the whole body (emit_main): the console's wait passes at once
            ctx.block_val[id] = ctx.c32(kPopsOverlap);
            return true;
        case EntryKind::InterpI:
        case EntryKind::InterpJ: {      // the perspective barycentrics at the pixel centre (q48)
            if (!pairs(ctx).ij_other) { // read only by pairs, which take their attribute plain
                ctx.block_val[id] = ctx.c32(0);
                return true;
            }
            ctx.m.capability(kCapFragmentBarycentric);
            ctx.m.extension("SPV_KHR_fragment_shader_barycentric");
            ctx.require_extension(ext_barycentric);
            const uint32_t b = input(ctx, v_bary, ctx.m.t_vec(ctx.t_f32, 3), spv::BuiltInBaryCoordKHR);
            const uint32_t k = entry_kind(ins.imm) == EntryKind::InterpI ? 1 : 2;
            ctx.block_val[id] = ctx.bitcast(ctx.t_u32, ctx.m.op(spv::OpCompositeExtract, ctx.t_f32, {b, k}));
            return true;
        }
        case EntryKind::FragCoord: {
            // Vulkan's FragCoord: pixel centre with top-left origin (the layer's negative viewport height keeps the
            // console's y), depth, and 1/w. RDNA2's POS_W VGPR holds clip-space w (measured on gfx1036 and matching
            // RADV, which takes 1/POS_W for Vulkan FragCoord.w), so component 3 inverts FragCoord.w back to clip w.
            if (idx > 3)
                return ctx.fail(Reason::unsupported_form, ins, "a position component past w");
            const uint32_t fc = input(ctx, v_frag_coord, ctx.m.t_vec(ctx.t_f32, 4), spv::BuiltInFragCoord);
            uint32_t comp = ctx.m.op(spv::OpCompositeExtract, ctx.t_f32, {fc, idx});
            if (idx == 3)
                comp = ctx.no_contraction(ctx.bin_op(spv::OpFDiv, ctx.t_f32, ctx.cf32(0x3f800000u), comp));
            ctx.block_val[id] = ctx.bitcast(ctx.t_u32, comp);
            return true;
        }
        case EntryKind::FrontFacing: // all ones for a front face, 0 for a back face (D3D's SV_IsFrontFace)
            ctx.block_val[id] =
                ctx.sel(ctx.t_u32, input(ctx, v_face, ctx.t_bool, spv::BuiltInFrontFacing), ctx.c32(~0u), ctx.c32(0));
            return true;
        default:
            return ctx.fail(Reason::unsupported_stage, ins, "a launch value the pixel stage has not");
        }
    }

    bool emit_stage_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) override {
        (void)id;
        if (ins.op == Op::Return)
            return true; // the exports were made where they stand
        if (ins.op == Op::SendMsg && (ins.imm & 0xf) == 7 && ctx.ir.pops)
            return true; // MSG_ORDERED_PS_DONE: the section ends with the body (emit_main)
        return ctx.unimplemented(ins);
    }

    // `exp`: the channel values (16-bit halves unpacked as raw bits when compressed), made in the lanes on.
    //
    // Every colour export in the shipped pixel programs is one template: the channels' 32-bit values packed to
    // halves (v_cvt_pkrtz_f16_f32) and exported compressed, whatever the output's type (30,221 exports in 12,112
    // programs, 969 of them to integer targets; none in another form). The console rewrites that export at pipeline
    // link time for the bound RTV format (verified against v2.d3d12PipelineCache and Radeon 610M): 8-bit, 10-bit,
    // 11-11-10 and 16-bit float targets stay on FP16_ABGR (keeping RTZ clamp on > 65504), while integer, 32-bit
    // float (R32*_SFLOAT) and 16-bit UNORM/SNORM targets are rewritten to full-precision exports. For those targets
    // (`int_tgt` or `full_f32_tgt`), each packed channel unwraps to the 32-bit word that fed v_cvt_pkrtz_f16_f32
    // (`whole_mask`), which the attachment's format then narrows as the card would.
    bool emit_export(SpvEmitCtx& ctx, const IrInst& ins) override {
        const uint32_t en = exp_en(ins.imm), tgt = exp_tgt(ins.imm);
        uint32_t vals[4] = {};
        uint8_t whole_mask = 0;
        const bool int_tgt = tgt < 8 && target_type(ctx.ir, tgt) != 3;
        const bool full_f32_tgt = tgt < 8 && !int_tgt && ((ctx.opts.full_precision_rt_mask >> tgt) & 1u) != 0;
        auto unwrap_copy = [&](ValueId v) {
            while (v < ctx.ir.insts.size() && ctx.ir.insts[v].op == Op::Copy && ctx.ir.insts[v].args[0])
                v = ctx.ir.insts[v].args[0];
            return v;
        };
        const bool compr_f32_pair = exp_compr(ins.imm) && tgt < 8 && !int_tgt && !full_f32_tgt;
        uint32_t unpacked_pair[2] = {0, 0};
        for (uint32_t k = 0; k < 4; k++) {
            if (!(en >> k & 1) || tgt == 9)
                continue;
            if (exp_compr(ins.imm)) {
                if (int_tgt || full_f32_tgt) {
                    const IrInst& pack = ctx.ir.insts[unwrap_copy(ins.args[k & ~1u])];
                    if (pack.op == Op::CvtPkRtzF16F32) {
                        vals[k] = ctx.bitcast(ctx.t_u32, ctx.val(pack.args[k & 1]));
                        whole_mask |= uint8_t(1u << k);
                        continue;
                    }
                    if (int_tgt)
                        return ctx.fail(Reason::unsupported_form, ins,
                                        "an integer colour export that is not the pack-to-halves template");
                }
                if (compr_f32_pair) {
                    // Single UnpackHalf2x16 per packed pair avoids IAnd/IShr and redundant unpacks on float RTs.
                    const uint32_t p = k >> 1;
                    if (!unpacked_pair[p])
                        unpacked_pair[p] =
                            ctx.glsl(62 /* UnpackHalf2x16 */, ctx.m.t_vec(ctx.t_f32, 2), {ctx.val(ins.args[k & ~1u])});
                    const uint32_t f = ctx.m.op(spv::OpCompositeExtract, ctx.t_f32, {unpacked_pair[p], k & 1u});
                    vals[k] = ctx.bitcast(ctx.t_u32, f);
                    whole_mask |= uint8_t(1u << k);
                    continue;
                }
                // channel k: a half of the word args[k & ~1] carries
                const uint32_t w = ctx.val(ins.args[k & ~1u]);
                vals[k] = (k & 1) ? ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u32, w, ctx.c32(16))
                                  : ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, w, ctx.c32(0xffff));
            } else {
                vals[k] = ctx.val(ins.args[k]);
            }
        }
        if (exp_done(ins.imm) && v_valid) // the valid mask: this pixel's exec bit at the last export
            ctx.m.op0(spv::OpStore, {v_valid, ins.extra.empty() ? ctx.cbool(true) : ctx.val(ins.extra[0])});
        // pixel_export writes only fragment Output variables, which Vulkan already suppresses for helper invocations:
        // skip the exec branch when exec is provably on for every covered launch pixel (B-hot H3).
        const ValueId eb = ins.extra.empty() ? 0 : ins.extra[0];
        const bool direct_out = implies_launch_exec(ctx.ir, eb);
        const ExecGuard g = ctx.exec_guard_begin(direct_out ? 0 : eb);
        const bool ok = pixel_export(ctx, ins, vals, whole_mask);
        ctx.exec_guard_end(g);
        return ok;
    }

    void emit_main(SpvEmitCtx& ctx, uint32_t body_fn) override {
        const IrModule& ir = ctx.ir;
        const uint32_t fn = ctx.m.id();
        ctx.m.op0(spv::OpFunction, {ctx.t_void, fn, 0, ctx.t_fn_void});
        ctx.m.label(ctx.m.id());
        if (ctx.v_lane) {
            ctx.m.capability(spv::CapGroupNonUniform);
            const uint32_t sl = input(ctx, v_sg_lane, ctx.t_u32, spv::BuiltInSubgroupLocalInvocationId);
            ctx.m.op0(spv::OpStore, {ctx.v_lane, ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, sl, ctx.c32(3))});
        }
        // GDK-GFX-01: opt-in 2x2 quad sample mask from OMSetSampleMaskX (push offset 144). Emitted ONLY on
        // quad_sample_mask variants so normal shaders stay byte-for-byte unchanged and keep hardware Early-Z.
        // Proven AMD GFX10.3 PA_SC_AA_MASK_X0Y0_X1Y0 (lo32) / PA_SC_AA_MASK_X0Y1_X1Y1 (hi32) lane order:
        //   lane = (px & 1) | ((py & 1) << 1), pixel_mask = (quad_sample_mask >> (lane * 16)) & 0xFFFF.
        // Demoting BEFORE body_fn suppresses UAV/SSBO/image stores and atomics, color, depth, and stencil writes
        // (EarlyFragmentTests is omitted) while preserving 2x2 quad derivatives and AlphaToCoverage/SampleMask.
        if (ctx.opts.quad_sample_mask) {
            ctx.m.capability(kCapDemoteToHelper);
            const uint32_t fc = input(ctx, v_frag_coord, ctx.m.t_vec(ctx.t_f32, 4), spv::BuiltInFragCoord);
            const uint32_t fx = ctx.m.op(spv::OpCompositeExtract, ctx.t_f32, {fc, 0});
            const uint32_t fy = ctx.m.op(spv::OpCompositeExtract, ctx.t_f32, {fc, 1});
            const uint32_t ux = ctx.m.op(kOpConvertFToU, ctx.t_u32, {fx});
            const uint32_t uy = ctx.m.op(kOpConvertFToU, ctx.t_u32, {fy});
            const uint32_t px = ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, ux, ctx.c32(1));
            const uint32_t py = ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, uy, ctx.c32(1));
            const uint32_t lane = ctx.bin_op(spv::OpBitwiseOr, ctx.t_u32, px,
                                             ctx.bin_op(spv::OpShiftLeftLogical, ctx.t_u32, py, ctx.c32(1)));
            const uint32_t shift = ctx.bin_op(spv::OpShiftLeftLogical, ctx.t_u32, lane, ctx.c32(4));
            const uint32_t qmask = ctx.push_member(quad_mask_member, ctx.t_u64);
            const uint32_t shifted = ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u64, qmask, shift);
            const uint32_t pixel_mask = ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32,
                                                   ctx.m.op(spv::OpUConvert, ctx.t_u32, {shifted}), ctx.c32(0xFFFFu));
            const uint32_t sm_arr_ty = ctx.m.t_array(ctx.t_u32, 1);
            const uint32_t v_sm_in = ctx.m.variable(ctx.m.t_ptr(spv::Input, sm_arr_ty), spv::Input);
            ctx.m.decorate(v_sm_in, spv::DecBuiltIn, {kBuiltInSampleMask});
            ctx.m.decorate(v_sm_in, spv::DecFlat);
            ctx.interface.push_back(v_sm_in);
            const uint32_t sm_in =
                ctx.m.op(spv::OpLoad, ctx.t_u32,
                         {ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Input, ctx.t_u32), {v_sm_in, ctx.c32(0)})});
            const uint32_t live = ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, pixel_mask, sm_in);
            const uint32_t keep = ctx.bin_op(spv::OpINotEqual, ctx.t_bool, live, ctx.c32(0));
            const uint32_t kill = ctx.m.id(), merge = ctx.m.id();
            ctx.m.op0(spv::OpSelectionMerge, {merge, 0});
            ctx.m.op0(spv::OpBranchConditional, {keep, merge, kill});
            ctx.m.label(kill);
            ctx.m.op0(kOpDemoteToHelper, {});
            ctx.m.op0(spv::OpBranch, {merge});
            ctx.m.label(merge);
            const uint32_t v_sm_out = ctx.m.variable(ctx.m.t_ptr(spv::Output, sm_arr_ty), spv::Output);
            ctx.m.decorate(v_sm_out, spv::DecBuiltIn, {kBuiltInSampleMask});
            ctx.interface.push_back(v_sm_out);
            const uint32_t p_sm_out =
                ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Output, ctx.t_u32), {v_sm_out, ctx.c32(0)});
            ctx.m.op0(spv::OpStore, {p_sm_out, pixel_mask});
        }
        // The rasteriser-ordered section (design section 3's table): SPIR-V wants the begin and the end executed once
        // each by every invocation, in the entry point, and the programs reach their section on some paths only, so
        // the section is the whole body: more ordering than the console's, never less.
        if (ir.pops)
            ctx.m.op0(kOpBeginInterlock, {});
        ctx.m.op(spv::OpFunctionCall, ctx.t_void, {body_fn});
        if (ir.pops)
            ctx.m.op0(kOpEndInterlock, {});
        if (v_valid || ctx.v_guard_tripped) { // a pixel its last export left off, or whose loop guard tripped: killed
            ctx.m.capability(kCapDemoteToHelper);
            uint32_t valid = v_valid ? ctx.m.op(spv::OpLoad, ctx.t_bool, {v_valid}) : 0;
            if (ctx.v_guard_tripped) {
                const uint32_t ok =
                    ctx.un_op(spv::OpLogicalNot, ctx.t_bool, ctx.m.op(spv::OpLoad, ctx.t_bool, {ctx.v_guard_tripped}));
                valid = valid ? ctx.bin_op(spv::OpLogicalAnd, ctx.t_bool, valid, ok) : ok;
            }
            const uint32_t kill = ctx.m.id(), merge = ctx.m.id();
            ctx.m.op0(spv::OpSelectionMerge, {merge, 0});
            ctx.m.op0(spv::OpBranchConditional, {valid, merge, kill});
            ctx.m.label(kill);
            ctx.m.op0(kOpDemoteToHelper, {});
            ctx.m.op0(spv::OpBranch, {merge});
            ctx.m.label(merge);
        }
        ctx.m.op0(spv::OpReturn, {});
        ctx.m.op0(spv::OpFunctionEnd, {});

        auto mode = [&](std::initializer_list<uint32_t> ops) {
            std::vector<uint32_t> w = {fn};
            w.insert(w.end(), ops.begin(), ops.end());
            spv::Module::put(ctx.m.modes, spv::OpExecutionMode, w.data(), w.size());
        };
        mode({spv::ModeOriginUpperLeft});
        // EarlyFragmentTests is intentionally NOT declared: hardware pipeline-statistics counts on both RADV and
        // RTX 5080 confirm that omitting OpDemoteToHelperInvocation on opaque shaders (B-hot H3) already yields 0
        // occluded fragment invocations behind a depth occluder, while declaring EarlyFragmentTests would commit depth
        // before a tripped loop-guard demote (R2-2) or pipeline alpha-to-coverage.
        if (ir.pops) {
            ctx.m.capability(kCapPixelInterlock);
            ctx.m.extension("SPV_EXT_fragment_shader_interlock");
            mode({kModePixelInterlockOrdered});
            ctx.require_extension(ext_interlock);
        }
        // the wave of one quad (quad.cpp): every quad full, helpers included; the quad together after every construct
        // (its branches are quad-joined); a writer that takes derivatives within the quad adds QuadDerivativesKHR
        if (has_capability(ctx.m, spv::CapGroupNonUniformQuad)) {
            ctx.m.capability(kCapQuadControl);
            ctx.m.extension("SPV_KHR_quad_control");
            ctx.m.extension("SPV_KHR_maximal_reconvergence");
            ctx.add_exec_mode(kModeRequireFullQuads);
            ctx.add_exec_mode(kModeMaximallyReconverges);
            ctx.require_extension(ext_quad_control);
            ctx.require_extension(ext_maximal_reconvergence);
        }
        ctx.float_rules(fn);
        if (ctx.writer_cache.count(kDepth)) { // exp mrtz; SV_DepthGreaterEqual and SV_DepthLessEqual keep their promise
            mode({spv::ModeDepthReplacing});
            for (const SigElement& e : ir.osg) {
                if (e.system_value == 67)
                    mode({spv::ModeDepthGreater});
                if (e.system_value == 68)
                    mode({spv::ModeDepthLess});
            }
        }
        for (const std::vector<uint32_t>& m : ctx.extra_exec_modes) {
            std::vector<uint32_t> ops = {fn};
            ops.insert(ops.end(), m.begin(), m.end());
            spv::Module::put(ctx.m.modes, spv::OpExecutionMode, ops.data(), ops.size());
        }

        // The description (stage_pixel.cpp's describe_pixel, launch.cpp's describe_root): the attributes read, by
        // location, in attribute and channel order; the colour targets written.
        Description& D = ctx.desc;
        D.stage = Stage::pixel;
        D.root_signature_key = ir.rs.key;
        D.param_dwords = uint32_t(ir.rs.dwords.size());
        D.push_constant_bytes = 16 + 4 * D.param_dwords;
        D.launch = Launch::registers;
        D.vgprs = ir.vgprs; // an upper bound (the lifter's count); nothing in the layer reads it
        SlotMap am;
        std::string why;
        if (slot_map(ir, SlotSide::pixel_inputs, am, why))
            for (uint32_t a = 0; a < 32; a++)
                for (uint32_t h = 0; h < 2; h++) {
                    const int32_t first_e = h ? am.hi_elem[a] : am.elem[a];
                    const auto& c4 = h ? am.hi_comp[a] : am.comp[a];
                    for (uint32_t k = 0; k < 4; k++) {
                        const int32_t e = k == 0 ? first_e : c4[k];
                        bool first = e >= 0 &&
                                     (ctx.writer_cache.count(kVertexIn + std::to_string(e)) ||
                                      ctx.writer_cache.count(kPlainIn + std::to_string(e))) &&
                                     (k == 0 || e != first_e);
                        for (uint32_t j = 1; j < k; j++)
                            first &= c4[j] != e;
                        if (first)
                            D.inputs.push_back(
                                sig_element(ir.isg[e], uint32_t(location_of(ir.isg[e].semantic, ir.isg[e].index))));
                    }
                }
        for (uint32_t t = 0; t < 8; t++)
            if (ctx.writer_cache.count(kTarget + std::to_string(t)))
                for (const SigElement& e : ir.osg)
                    if (e.system_value == kSvTarget && e.index == t)
                        D.outputs.push_back(sig_element(e, t));

        std::sort(ctx.interface.begin(), ctx.interface.end());
        ctx.interface.erase(std::unique(ctx.interface.begin(), ctx.interface.end()), ctx.interface.end());
        std::vector<uint32_t> ep = {spv::ModelFragment, fn};
        spv::Module::put_string(ep, "main");
        ep.insert(ep.end(), ctx.interface.begin(), ctx.interface.end());
        spv::Module::put(ctx.m.entries, spv::OpEntryPoint, ep.data(), ep.size());
    }
};

} // namespace

bool pixel_implies_launch_exec(const IrModule& ir, ValueId v) {
    return implies_launch_exec(ir, v);
}

bool pixel_always_valid(const IrModule& ir) {
    return pixel_always_valid_impl(ir);
}

std::unique_ptr<StageShell> make_pixel_shell() {
    return std::make_unique<PixelShell>();
}

bool pixel_interp_params(SpvEmitCtx& ctx, const IrInst& ins, uint32_t p[3]) {
    const IrModule& ir = ctx.ir;
    SlotMap am;
    std::string why;
    if (!slot_map(ir, SlotSide::pixel_inputs, am, why))
        return ctx.fail(Reason::unsupported_form, ins, why);
    const uint32_t attr = interp_attr(ins.imm), ch = interp_chan(ins.imm);
    const bool f16 = ins.op == Op::InterpP1llF16 || ins.op == Op::InterpP2F16, high = f16 && interp_high(ins.imm);
    const bool packed = attr < 32 && am.packed[attr];
    uint32_t pc = 0; // a packed attribute: the register's component the channel's half is
    const int32_t e = packed ? am.packed_element(attr, ch, high, pc) : am.element(attr, ch);
    if (e < 0)
        return ctx.fail(Reason::unsupported_form, ins, "attribute without a signature element");
    if (packed && !f16)
        return ctx.fail(Reason::unsupported_form, ins, "a 32-bit read of a packed 16-bit attribute");
    const SigElement& el = ir.isg[e];
    const uint32_t ty = elem_type(ctx, el);
    ctx.m.capability(kCapFragmentBarycentric);
    ctx.m.extension("SPV_KHR_fragment_shader_barycentric");
    ctx.require_extension(ext_barycentric);
    // the three vertices' words of the element, narrowed to the exact contiguous component runs the pixel shader reads
    const uint32_t comp = packed ? pc : ch;
    const uint32_t elem_live = pixel_elem_live_mask(ctx, e, comp);
    const InterfaceRun run = interface_runs(elem_live).find(comp);
    const uint32_t run_elem_ty = packed ? ctx.t_f32 : ty;
    const uint32_t run_ty = run.count == 1 ? run_elem_ty : ctx.m.t_vec(run_elem_ty, run.count);
    const uint32_t loc = uint32_t(location_of(el.semantic, el.index));
    const uint32_t var = interface_var(ctx, kVertexIn + std::to_string(e) + "." + std::to_string(run.comp), spv::Input,
                                       ctx.m.t_array(run_ty, 3), [&](uint32_t v) {
                                           ctx.m.decorate(v, spv::DecLocation, {loc});
                                           if (run.comp > 0)
                                               ctx.m.decorate(v, spv::DecComponent, {run.comp});
                                           ctx.m.decorate(v, spv::DecPerVertexKHR);
                                       });
    ctx.writer_cache.emplace(kVertexIn + std::to_string(e), var);
    ctx.desc.input_words.add(loc, comp);
    const uint32_t local_c = comp - run.comp;
    uint32_t a[3];
    for (uint32_t k = 0; k < 3; k++) {
        const uint32_t ptr = run.count == 1
                                 ? ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Input, run_elem_ty), {var, ctx.c32(k)})
                                 : ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Input, run_elem_ty),
                                            {var, ctx.c32(k), ctx.c32(local_c)});
        if (packed) { // the register's component, a float as the vertex stage widened it
            a[k] = ctx.m.op(spv::OpLoad, ctx.t_f32, {ptr});
            continue;
        }
        const uint32_t x = ctx.m.op(spv::OpLoad, ty, {ptr});
        const uint32_t w = ty == ctx.t_u32 ? x : ctx.bitcast(ctx.t_u32, x);
        if (f16) // a 16-bit attribute's words hold halves the programs pack
            a[k] = ctx.bitcast(ctx.t_f32,
                               ctx.f16_to_f32(high ? ctx.bin_op(spv::OpShiftRightLogical, ctx.t_u32, w, ctx.c32(16))
                                                   : ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, w, ctx.c32(0xffff))));
        else
            a[k] = ty == ctx.t_f32 ? x : ctx.bitcast(ctx.t_f32, x);
    }
    p[0] = a[0];
    p[1] = ctx.no_contraction(ctx.bin_op(spv::OpFSub, ctx.t_f32, a[1], a[0]));
    p[2] = ctx.no_contraction(ctx.bin_op(spv::OpFSub, ctx.t_f32, a[2], a[0]));
    return true;
}

bool pixel_interp_input(SpvEmitCtx& ctx, ValueId id, const IrInst& ins, bool& handled) {
    handled = false;
    const IrModule& ir = ctx.ir;
    const Pairs pr = pairs(ctx);
    const uint32_t attr = interp_attr(ins.imm), ch = interp_chan(ins.imm);
    const bool p1 = std::find(pr.p1.begin(), pr.p1.end(), id) != pr.p1.end();
    const bool p2 = std::find(pr.p2.begin(), pr.p2.end(), id) != pr.p2.end();
    const bool p1_f16 = std::find(pr.p1_f16.begin(), pr.p1_f16.end(), id) != pr.p1_f16.end();
    const bool p2_f16 = std::find(pr.p2_f16.begin(), pr.p2_f16.end(), id) != pr.p2_f16.end();
    const bool flat = ins.op == Op::InterpMov && interp_param(ins.imm) == 2 && attr < 32 && (pr.flat >> attr & 1);
    if (!p1 && !p2 && !p1_f16 && !p2_f16 && !flat && ins.op != Op::InterpAttr)
        return true;
    handled = true;
    if (p1 || p1_f16) { // the pair's value is its p2's: p1's reaches nothing else
        ctx.set_val(id, ctx.cf32(0));
        return true;
    }
    SlotMap am;
    std::string why;
    if (!slot_map(ir, SlotSide::pixel_inputs, am, why))
        return ctx.fail(Reason::unsupported_form, ins, why);
    if (p2_f16) {
        // Packed 16-bit attribute: the vertex/mesh stage already widened each half to a plain f32 component; let the
        // rasterizer interpolate it natively (IPA) and round once to binary16 in the low half of dst.
        uint32_t pc = 0;
        const int32_t e = am.packed_element(attr, ch, interp_high(ins.imm), pc);
        if (e < 0)
            return ctx.fail(Reason::unsupported_form, ins, "packed 16-bit attribute without a signature element");
        const SigElement& el = ir.isg[e];
        const uint32_t loc = uint32_t(location_of(el.semantic, el.index));
        const uint32_t elem_live = pixel_elem_live_mask(ctx, e, pc);
        const InterfaceRun run = interface_runs(elem_live).find(pc);
        const uint32_t run_ty = run.count == 1 ? ctx.t_f32 : ctx.m.t_vec(ctx.t_f32, run.count);
        const uint32_t var = interface_var(ctx, kPlainIn + std::to_string(e) + "." + std::to_string(run.comp),
                                           spv::Input, run_ty, [&](uint32_t v) {
                                               ctx.m.decorate(v, spv::DecLocation, {loc});
                                               if (run.comp > 0)
                                                   ctx.m.decorate(v, spv::DecComponent, {run.comp});
                                           });
        ctx.writer_cache.emplace(kPlainIn + std::to_string(e), var);
        ctx.desc.input_words.add(loc, pc);
        const uint32_t x = run.count == 1 ? ctx.m.op(spv::OpLoad, ctx.t_f32, {var})
                                          : ctx.m.op(spv::OpLoad, ctx.t_f32,
                                                     {ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Input, ctx.t_f32),
                                                               {var, ctx.c32(pc - run.comp)})});
        const uint32_t h = ctx.f32_to_f16_rne(ctx.bitcast(ctx.t_u32, x));
        ctx.set_val(id, ctx.bin_op(spv::OpBitwiseOr, ctx.t_u32,
                                   ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, ctx.val(ins.args[2]), ctx.c32(0xffff0000u)),
                                   ctx.bin_op(spv::OpBitwiseAnd, ctx.t_u32, h, ctx.c32(0xffffu))));
        return true;
    }
    const int32_t e = am.element(attr, ch);
    if (e < 0)
        return ctx.fail(Reason::unsupported_form, ins, "attribute without a signature element");
    if (attr < 32 && am.packed[attr])
        return ctx.fail(Reason::unsupported_form, ins, "a 32-bit read of a packed 16-bit attribute");
    const SigElement& el = ir.isg[e];
    // a plain input: the pair's interpolation by the device, or (flat) vertex 0's word
    const uint32_t ty = flat ? elem_type(ctx, el) : ctx.t_f32;
    if (!flat && (el.component_type == 1 || el.component_type == 2)) // the device interpolates no integer channel
        return ctx.fail(Reason::unsupported_form, ins, "a plain interpolation of an integer element");
    const uint32_t loc = uint32_t(location_of(el.semantic, el.index));
    const uint32_t elem_live = pixel_elem_live_mask(ctx, e, ch);
    const InterfaceRun run = interface_runs(elem_live).find(ch);
    const uint32_t run_ty = run.count == 1 ? ty : ctx.m.t_vec(ty, run.count);
    const uint32_t var = interface_var(ctx, kPlainIn + std::to_string(e) + "." + std::to_string(run.comp), spv::Input,
                                       run_ty, [&](uint32_t v) {
                                           ctx.m.decorate(v, spv::DecLocation, {loc});
                                           if (run.comp > 0)
                                               ctx.m.decorate(v, spv::DecComponent, {run.comp});
                                           if (flat)
                                               ctx.m.decorate(v, spv::DecFlat);
                                       });
    ctx.writer_cache.emplace(kPlainIn + std::to_string(e), var);
    ctx.desc.input_words.add(loc, ch);
    const uint32_t x =
        run.count == 1
            ? ctx.m.op(spv::OpLoad, ty, {var})
            : ctx.m.op(spv::OpLoad, ty,
                       {ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Input, ty), {var, ctx.c32(ch - run.comp)})});
    ctx.set_val(id, ty == ctx.t_f32 ? x : ctx.bitcast(ctx.t_f32, x));
    return true;
}

// The numeric type OSG1 gives colour target `tgt` (3 float, 2 signed, 1 unsigned; float when it names none).
uint32_t target_type(const IrModule& ir, uint32_t tgt) {
    for (const SigElement& e : ir.osg)
        if (e.system_value == kSvTarget && e.index == tgt)
            return e.component_type;
    return 3;
}

bool pixel_export(SpvEmitCtx& ctx, const IrInst& ins, const uint32_t vals[4], uint8_t whole_mask) {
    const IrModule& ir = ctx.ir;
    const uint32_t tgt = exp_tgt(ins.imm), en = exp_en(ins.imm);
    const bool compr = exp_compr(ins.imm);
    if (tgt == 9)
        return true; // null: the last export of a program that writes no colour after it; it carries no data
    if (tgt == 8) {  // mrtz: the depth only (no program exports stencil, coverage or alpha there)
        bool depth = false;
        for (const SigElement& e : ir.osg)
            depth |= is_depth(e);
        if (!depth)
            return ctx.fail(Reason::unsupported_form, ins, "mrtz export without an OSG1 depth element");
        if (en != 1 || compr)
            return ctx.fail(Reason::unsupported_form, ins, "mrtz export of stencil, coverage or a packed form");
        const uint32_t var = interface_var(ctx, kDepth, spv::Output, ctx.t_f32, [&](uint32_t v) {
            ctx.m.decorate(v, spv::DecBuiltIn, {spv::BuiltInFragDepth});
        });
        ctx.m.op0(spv::OpStore, {var, ctx.bitcast(ctx.t_f32, vals[0])});
        return true;
    }
    if (tgt >= 8)
        return ctx.fail(Reason::unsupported_form, ins, "pixel export to target " + std::to_string(tgt));
    // A colour target, typed by the signature: the output's numeric type is the target's class (Vulkan leaves a
    // colour undefined whose signedness differs from its attachment's format).
    uint32_t ctype = 3, mask = 0xf;
    for (const SigElement& e : ir.osg)
        if (e.system_value == kSvTarget && e.index == tgt) {
            ctype = e.component_type;
            mask = e.mask;
        }
    const uint32_t ct = ctype == 3 ? ctx.t_f32 : ctype == 2 ? ctx.t_i32 : ctx.t_u32;
    // Dual-source blending (the pipeline's target 0 blends with SRC1_*): mrt0 and mrt1 are the two sources of target 0,
    // Location 0 Index 0 and Index 1; a target past 1 has no meaning there.
    const bool dual = ctx.opts.dual_src_blend;
    if (dual && tgt > 1)
        return ctx.fail(Reason::unsupported_form, ins,
                        "export to target " + std::to_string(tgt) + " in a dual-source pipeline");
    const uint32_t var =
        interface_var(ctx, kTarget + std::to_string(tgt), spv::Output, ctx.m.t_vec(ct, 4), [&](uint32_t v) {
            ctx.m.decorate(v, spv::DecLocation, {dual ? 0u : tgt});
            if (dual)
                ctx.m.decorate(v, spv::DecIndex, {tgt});
        });
    for (uint32_t k = 0; k < 4; k++) {
        if (!(en >> k & 1) || !(mask >> k & 1))
            continue;
        uint32_t x = vals[k];
        const bool ch_whole = ((whole_mask >> k) & 1u) != 0;
        if (compr && ctype == 3 && !ch_whole) { // 16-bit export formats: float halves widen
            x = ctx.m.op(spv::OpCompositeExtract, ctx.t_f32,
                         {ctx.glsl(62 /* UnpackHalf2x16 */, ctx.m.t_vec(ctx.t_f32, 2), {x}), 0});
        } else {
            if (compr && ctype == 2 && !ch_whole) // integer halves extend by the target's class
                x = ctx.bin_op(spv::OpShiftRightArithmetic, ctx.t_u32,
                               ctx.bin_op(spv::OpShiftLeftLogical, ctx.t_u32, x, ctx.c32(16)), ctx.c32(16));
            if (ct != ctx.t_u32)
                x = ctx.bitcast(ct, x);
        }
        ctx.m.op0(spv::OpStore, {ctx.m.op(spv::OpAccessChain, ctx.m.t_ptr(spv::Output, ct), {var, ctx.c32(k)}), x});
    }
    return true;
}

} // namespace xlat::ir
