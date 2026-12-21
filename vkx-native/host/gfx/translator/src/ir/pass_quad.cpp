// The pixel quad's screen (pass_quad.h), today's quad screen (src/emit/quad.cpp) on the form.
//
// A pixel program is the console's wave of one quad: lanes 0..3 its corners, the others never launched. A lane mask
// needs nothing more: the pixel stage holds a mask that reaches a scalar as an integer, whose bits past the quad are
// the console's by construction (wave_mode_pixel.cpp). What does need the screen is a lane's data read from another
// lane, which past the quad is a lane never launched: the quad model's lowerings (spv_wave.cpp) read such a lane as
// inactive (0, or the destination not written), which is the console's value exactly while the lanes past the quad
// are inactive, that is while exec's bits past the quad are 0. So the screen follows, for every lane mask, what its
// bits past the quad hold (quad.cpp's QZ, QO, QU), and admits a lane read only where today's does:
//   - a DPP move, a ds_swizzle, a v_permlanex16 or a v_readfirstlane under an exec whose bits past the quad are 0
//     (quad.cpp: "a lane read while lanes past the quad may be active, outside a recognised reduction");
//   - a v_readlane at a constant corner (0..3), at a constant lane past the quad of a register a v_writelane wrote
//     there (a spill: spv_wave.cpp keeps that lane as the invocation's own variable), or at the first set lane of a
//     mask whose bits past the quad are known (quad.cpp: "a lane read at an index that is not the first set lane of a
//     mask");
//   - a v_writelane at a constant lane.
// and, under an exec whose bits past the quad are 1 (today's whole-wave reduction windows: s_or_saveexec -1 ...
// s_mov exec, sE), a read past the quad where today's proves the lane holds the operation's identity K. Today's matches
// the window's instruction sequence and argues by its lanes ("every lane past the quad holds K at each read: the
// select gives it K, lanes 4..7 take the quad's values only at the third dpp8, and no read of a corner reaches them
// after it"); this follows that argument on the form, value by value: for each vector value, which lanes past the
// quad may not hold K (the select under a mask 0 past the quad gives them all K; an or, a minimum or a maximum of two
// such values keeps K; each lane move maps the lanes as the hardware does), and a corner's read of a lane past the
// quad is admitted, with K, only where that lane holds K. The identity reaches the lowering only through the pass's
// flags (IF_QuadWwmIdentity, IrModule::quad_outside_identity): a program that needs one needs the pass to have run.
#include "pass_quad.h"

#include <vector>

namespace xlat::ir {

namespace {

// The bits of a lane mask past the quad: not yet known (fixpoint start), all 0, all 1, or not known.
enum : uint8_t { QN = 0, QZ = 1, QO = 2, QU = 3 };

uint8_t qjoin(uint8_t a, uint8_t b) {
    return a == QN ? b : b == QN ? a : a == b ? a : QU;
}

// A bitwise operation on the outside bits (quad.cpp's qbin): 0 and, 1 or, 2 xor, 3 andn2.
uint8_t qbin(int op, uint8_t a, uint8_t b) {
    if (a == QN || b == QN)
        return QN;
    if (a != QU && b != QU) {
        const bool x = a == QO, y = b == QO;
        const bool r = op == 0 ? (x && y) : op == 1 ? (x || y) : op == 2 ? (x != y) : (x && !y);
        return r ? QO : QZ;
    }
    switch (op) {
    case 0:
        return a == QZ || b == QZ ? QZ : QU;
    case 1:
        return a == QO || b == QO ? QO : QU;
    case 3:
        return a == QZ || b == QO ? QZ : QU;
    default:
        return QU;
    }
}

// The outside bits of a word made of constants: bits 4..wave-1 all 0, all 1, or neither.
uint8_t outside_of_bits(uint64_t bits, int wave) {
    const uint64_t outside = (wave == 64 ? ~0ull : 0xffffffffull) & ~0xfull;
    return (bits & outside) == 0 ? QZ : (bits & outside) == outside ? QO : QU;
}

struct Screen {
    const IrModule& ir;
    std::vector<uint8_t> out; // per value: the mask's outside bits (masks only)

    explicit Screen(const IrModule& m) : ir(m), out(m.insts.size(), QN) {}

    bool live(ValueId v) const { return v && !(ir.insts[v].flags & IF_Dead) && !ir.blocks[ir.insts[v].block].dead; }

    uint8_t of(ValueId v) const { return v < out.size() ? out[v] : QU; }

    // A lane bit's value in the lanes past the quad, in the same lattice (a per-lane boolean the fixpoint follows as it
    // does the masks: after the masks pass a mask's algebra is carried out on its lane bits): QZ where those lanes'
    // bits are all 0 (a compare's ballot made under it is 0 past the quad, the lanes there inactive).
    uint8_t lane_exec(ValueId b) const { return of(b); }

    uint8_t eval(ValueId v) const {
        const IrInst& d = ir.insts[v];
        uint32_t lo = 0, hi = 0;
        switch (d.op) {
        case Op::MaskEntry: // the console launches the quad's covered pixels only
            return QZ;
        case Op::MaskLaneBit:
            return of(d.args[0]);
        case Op::ConstBool:
            return d.imm ? QO : QZ;
        case Op::LAnd:
            return qbin(0, of(d.args[0]), of(d.args[1]));
        case Op::LOr:
            return qbin(1, of(d.args[0]), of(d.args[1]));
        case Op::LXor:
            return qbin(2, of(d.args[0]), of(d.args[1]));
        case Op::LNot:
            return qbin(2, of(d.args[0]), QO);
        case Op::LaneSelect: { // a predicated write of a lane bit: past the quad the new bit where exec is on there
            if (d.ty != Ty::B1)
                return QU;
            const uint8_t e = of(d.args[0]);
            if (e == QN)
                return QN;
            return e == QZ ? of(d.args[2]) : e == QO ? of(d.args[1]) : qjoin(of(d.args[1]), of(d.args[2]));
        }
        case Op::MaskConst:
            return d.imm ? QO : QZ;
        case Op::Undef: // one fixed value, 0 (ir.h)
            return QZ;
        case Op::Copy:
        case Op::MaskWqm: // the lanes past the quad are whole quads all 0 or all 1: whole-quad mode keeps them
            return of(d.args[0]);
        case Op::MaskFromLane: { // a ballot: 0 past the quad where those lanes are inactive
            const IrInst& b = ir.insts[d.args[0]];
            if (b.op == Op::MaskLaneBit) // the mask itself
                return of(b.args[0]);
            return lane_exec(d.args[0]);
        }
        case Op::MaskAnd:
            return qbin(0, of(d.args[0]), of(d.args[1]));
        case Op::MaskOr:
            return qbin(1, of(d.args[0]), of(d.args[1]));
        case Op::MaskXor:
            return qbin(2, of(d.args[0]), of(d.args[1]));
        case Op::MaskAndN2:
            return qbin(3, of(d.args[0]), of(d.args[1]));
        case Op::MaskNot:
            return qbin(2, of(d.args[0]), QO);
        case Op::MaskSelect:
            return qjoin(of(d.args[1]), of(d.args[2]));
        case Op::MaskFromBits:
            if (ir.is_const32(d.args[0], lo) && (ir.wave == 32 || ir.is_const32(d.args[1], hi)))
                return outside_of_bits(uint64_t(hi) << 32 | lo, ir.wave);
            return QU;
        case Op::MaskBfm:
            if (ir.is_const32(d.args[0], lo) && ir.is_const32(d.args[1], hi)) {
                const uint32_t w = lo & 63, o = hi & 63;
                const uint64_t ones = w >= 64 ? ~0ull : (1ull << w) - 1;
                return outside_of_bits(o >= 64 ? 0 : ones << o, ir.wave);
            }
            return QU;
        case Op::Phi: {
            uint8_t r = QN;
            for (size_t k = 0; k < d.extra.size(); k += 2)
                r = qjoin(r, of(d.extra[k]));
            return r;
        }
        default:
            return QU;
        }
    }

    // Greatest-fixed-point quad-uniformity over live pixel SSA values (Astra A-R6 / Vulkan 1.3 §16.6):
    //   - For scalar/vector values: all 4 lanes of every 2x2 quad (covered and helpers alike) hold the same value.
    //   - For Ty::Mask values: all 4 bits within every 2x2 quad are equal (all-0 or all-1 per quad).
    // Note: MaskEntry is NOT quad-uniform (edge quads mix covered and helper lanes); MaskWqm IS quad-uniform by
    // construction, and InterpMov is per-primitive (identical across all 4 lanes of the quad).
    static bool is_implicit_sample(const IrInst& d) {
        if (d.op != Op::ImgSample)
            return false;
        const ImgSampleKind k = ImgSampleKind(d.sub);
        return k == ImgSampleKind::Sample || k == ImgSampleKind::SampleB || k == ImgSampleKind::SampleO ||
               k == ImgSampleKind::GetLod;
    }

    static bool is_qu_entry(EntryKind k) {
        switch (k) {
        case EntryKind::RootArg:
        case EntryKind::DriverZero:
        case EntryKind::ResBase:
        case EntryKind::SmpBase:
        case EntryKind::SafeAddr:
        case EntryKind::RootTableAddrLo:
        case EntryKind::RootTableAddrHi:
        case EntryKind::GroupId:
        case EntryKind::WaveId:
        case EntryKind::PrimMask:
        case EntryKind::PopsOverlap:
        case EntryKind::FrontFacing:
            return true;
        default:
            return false;
        }
    }

    static bool is_qu_pure_alu(Op op) {
        if (op >= Op::LNot && op <= Op::CvtPkU8F32)
            return true;
        switch (op) {
        case Op::Copy:
        case Op::Bitcast:
        case Op::Extract:
        case Op::Addr48SignExt:
        case Op::Pack64:
        case Op::Lo32:
        case Op::Hi32:
        case Op::MaskFromLane:
        case Op::MaskAnd:
        case Op::MaskOr:
        case Op::MaskXor:
        case Op::MaskAndN2:
        case Op::MaskNot:
        case Op::MaskSelect:
        case Op::MaskLaneBit:
            return true;
        default:
            return false;
        }
    }

    std::vector<uint8_t> compute_quad_uniform() const {
        const size_t n = ir.insts.size();
        bool has_mem_store = false, has_img_store = false;
        for (size_t i = 1; i < n; i++) {
            const IrInst& d = ir.insts[i];
            if (d.flags & IF_Dead)
                continue;
            switch (d.op) {
            case Op::BufStore:
            case Op::BufStoreFmt:
            case Op::BufAtomic:
            case Op::GlobalStore:
            case Op::GlobalAtomic:
                has_mem_store = true;
                break;
            case Op::ImgStore:
            case Op::ImgAtomic:
                has_mem_store = true;
                has_img_store = true;
                break;
            default:
                break;
            }
        }
        std::vector<uint8_t> qu(n, 0);
        auto is_leaf = [&](const IrInst& d) -> bool {
            switch (d.op) {
            case Op::Const32:
            case Op::Const64:
            case Op::ConstBool:
            case Op::Undef:
            case Op::GetPc64:
            case Op::MaskConst:
            case Op::MaskWqm:
            case Op::MaskAny:
            case Op::MaskEq:
            case Op::MaskNe:
            case Op::MaskPopCount:
            case Op::MaskFirstOne:
            case Op::MaskLo:
            case Op::MaskHi:
            case Op::ReadFirstLane:
            case Op::ReadLane:
            case Op::WorkgroupAny:
            case Op::InterpMov:
                return true;
            case Op::Entry:
                return is_qu_entry(entry_kind(d.imm));
            default:
                return false;
            }
        };
        auto is_capable = [&](const IrInst& d) -> bool {
            if (is_leaf(d) || is_qu_pure_alu(d.op) || d.op == Op::Phi || d.op == Op::LaneSelect)
                return true;
            switch (d.op) {
            case Op::SLoad:
            case Op::SBufferLoad:
            case Op::UboLoad:
                return !(d.flags & (IF_Glc | IF_Dlc));
            case Op::BufLoad:
            case Op::BufLoadFmt:
            case Op::GlobalLoad:
            case Op::ImgLoad:
            case Op::ImgGetResinfo:
                return !has_mem_store && !(d.flags & (IF_Glc | IF_Dlc));
            case Op::ImgSample:
                return !has_img_store && !(d.flags & (IF_Glc | IF_Dlc)) && !is_implicit_sample(d);
            default:
                return false;
            }
        };
        for (size_t i = 1; i < n; i++) {
            const IrInst& d = ir.insts[i];
            if (!(d.flags & IF_Dead) && is_capable(d))
                qu[i] = 1;
        }
        auto all_operands_qu = [&](const IrInst& d) -> bool {
            for (ValueId a : d.args)
                if (a && !qu[a])
                    return false;
            for (ValueId a : d.extra)
                if (a && !qu[a])
                    return false;
            return true;
        };
        auto eval_qu = [&](ValueId id) -> bool {
            const IrInst& d = ir.insts[id];
            if (is_leaf(d))
                return true;
            if (d.op == Op::Phi) {
                if (d.extra.empty())
                    return false;
                for (size_t k = 0; k + 1 < d.extra.size(); k += 2)
                    if (!d.extra[k] || !qu[d.extra[k]])
                        return false;
                return true;
            }
            if (d.op == Op::LaneSelect)
                return d.args[1] && d.args[2] && qu[d.args[1]] && qu[d.args[2]] &&
                       ((d.args[0] && qu[d.args[0]]) || d.args[1] == d.args[2]);
            return all_operands_qu(d);
        };
        for (bool changed = true; changed;) {
            changed = false;
            for (size_t i = 1; i < n; i++) {
                if (qu[i] && !eval_qu(ValueId(i))) {
                    qu[i] = 0;
                    changed = true;
                }
            }
        }
        return qu;
    }

    void run() {
        for (bool changed = true; changed;) {
            changed = false;
            for (BlockId b : ir.rpo) {
                const IrBlock& B = ir.blocks[b];
                if (B.dead)
                    continue;
                auto step = [&](ValueId v) {
                    const Ty t = ir.insts[v].ty;
                    if ((t != Ty::Mask && t != Ty::B1) || (ir.insts[v].flags & IF_Dead))
                        return;
                    const uint8_t r = qjoin(out[v], eval(v));
                    if (r != out[v]) {
                        out[v] = r;
                        changed = true;
                    }
                };
                for (ValueId v : B.phis)
                    step(v);
                for (ValueId v : B.body)
                    step(v);
            }
            for (ValueId v : ir.entry_values)
                if ((ir.insts[v].ty == Ty::Mask || ir.insts[v].ty == Ty::B1) && out[v] == QN) {
                    out[v] = eval(v);
                    changed = true;
                }
        }
    }

    // Whether the integer form's mask has the console's bits past the quad. A ballot gives 0 there (spv_wave.cpp), the
    // console's value while the lanes there are off; a compare made while they may be on sets bits the integer form
    // does not have (quad.cpp: "a compare writes 0 for an inactive lane: past the quad its bits are 0 while those lanes
    // are inactive"; the second reading's P-3). Knowing the console's outside bits (QZ/QO) is NOT enough on its own:
    // MaskFromLane(true) has console outside bits QO while quad_ballot emits 0 there. Computed as a greatest fixed
    // point (no provisional cycle memoization; B-S6).
    mutable std::vector<uint8_t> exact_val;
    void compute_exact() const {
        const size_t n = ir.insts.size();
        exact_val.assign(n, 0);
        for (size_t i = 1; i < n; i++) {
            const IrInst& d = ir.insts[i];
            if (d.flags & IF_Dead)
                continue;
            switch (d.op) {
            case Op::MaskEntry:
            case Op::MaskConst:
            case Op::Undef:
            case Op::MaskFromBits: // data: its bits as they are
            case Op::MaskBfm:
                exact_val[i] = 1;
                break;
            case Op::MaskFromLane: {
                const IrInst& b = ir.insts[d.args[0]];
                exact_val[i] = ((b.op == Op::MaskLaneBit ? of(b.args[0]) : lane_exec(d.args[0])) == QZ) ? 1 : 0;
                break;
            }
            case Op::Copy:
            case Op::MaskWqm:
            case Op::MaskNot:
            case Op::MaskAnd:
            case Op::MaskOr:
            case Op::MaskAndN2:
            case Op::MaskXor:
            case Op::MaskSelect:
            case Op::Phi:
                if (d.ty == Ty::Mask)
                    exact_val[i] = 1;
                break;
            default:
                break;
            }
        }
        auto eval_exact = [&](ValueId m) -> bool {
            const IrInst& d = ir.insts[m];
            switch (d.op) {
            case Op::MaskEntry:
            case Op::MaskConst:
            case Op::Undef:
            case Op::MaskFromBits:
            case Op::MaskBfm:
                return true;
            case Op::MaskFromLane: {
                const IrInst& b = ir.insts[d.args[0]];
                return (b.op == Op::MaskLaneBit ? of(b.args[0]) : lane_exec(d.args[0])) == QZ;
            }
            case Op::Copy:
            case Op::MaskWqm:
            case Op::MaskNot:
                return exact_val[d.args[0]] != 0;
            case Op::MaskAnd:
                return (exact_val[d.args[0]] && exact_val[d.args[1]]) ||
                       (exact_val[d.args[0]] && of(d.args[0]) == QZ) || (exact_val[d.args[1]] && of(d.args[1]) == QZ);
            case Op::MaskOr:
                return (exact_val[d.args[0]] && exact_val[d.args[1]]) ||
                       (exact_val[d.args[0]] && of(d.args[0]) == QO) || (exact_val[d.args[1]] && of(d.args[1]) == QO);
            case Op::MaskAndN2:
                return (exact_val[d.args[0]] && exact_val[d.args[1]]) ||
                       (exact_val[d.args[0]] && of(d.args[0]) == QZ) || (exact_val[d.args[1]] && of(d.args[1]) == QO);
            case Op::MaskXor:
                return exact_val[d.args[0]] && exact_val[d.args[1]];
            case Op::MaskSelect:
                return exact_val[d.args[1]] && exact_val[d.args[2]];
            case Op::Phi:
                for (size_t k = 0; k < d.extra.size(); k += 2)
                    if (!exact_val[d.extra[k]])
                        return false;
                return true;
            default:
                return false;
            }
        };
        for (bool changed = true; changed;) {
            changed = false;
            for (size_t i = 1; i < n; i++) {
                if (exact_val[i] && !eval_exact(ValueId(i))) {
                    exact_val[i] = 0;
                    changed = true;
                }
            }
        }
    }
    bool exact(ValueId m) const {
        if (exact_val.empty())
            compute_exact();
        return m < exact_val.size() && exact_val[m] != 0;
    }

    // --- the lanes past the quad of a vector value: which may not hold a constant K ------------------------------
    struct Tag {
        bool known = false; // false: no lane past the quad is known to hold anything
        uint32_t k = 0;
        uint64_t bad = ~0ull; // lanes (4..wave-1) that may not hold k
    };
    mutable std::vector<Tag> tags;
    mutable std::vector<uint8_t> tag_state; // 0 not yet, 1 in progress (a loop: not known), 2 done

    uint64_t outside_lanes() const { return (ir.wave == 64 ? ~0ull : 0xffffffffull) & ~0xfull; }
    static Tag unknown() { return Tag{}; }
    Tag known(uint32_t k, uint64_t bad) const { return Tag{true, k, bad & outside_lanes()}; }
    static Tag join(const Tag& a, const Tag& b) {
        if (!a.known || !b.known || a.k != b.k)
            return unknown();
        return Tag{true, a.k, a.bad | b.bad};
    }
    bool holds(const Tag& t, uint32_t lane) const { return t.known && lane >= 4 && !(t.bad >> lane & 1); }

    // The source lane of lane l for a DPP16 control within its row of 16 (quad.cpp's dpp16_sources, for every lane),
    // or -1 out of the row; -2 for a control this chip has not.
    static int dpp16_source(uint32_t ctrl, uint32_t l) {
        const int c = int(l & 15), base = int(l & ~15u);
        int s;
        if (ctrl <= 0xff)
            s = (c & ~3) | int(ctrl >> (2 * (c & 3)) & 3);
        else if (ctrl >= 0x101 && ctrl <= 0x10f)
            s = c + int(ctrl & 15) < 16 ? c + int(ctrl & 15) : -1;
        else if (ctrl >= 0x111 && ctrl <= 0x11f)
            s = c - int(ctrl & 15) >= 0 ? c - int(ctrl & 15) : -1;
        else if (ctrl >= 0x121 && ctrl <= 0x12f)
            s = (c - int(ctrl & 15)) & 15;
        else if (ctrl == 0x140)
            s = 15 - c;
        else if (ctrl == 0x141)
            s = (c & 8) | (7 - (c & 7));
        else if (ctrl >= 0x150 && ctrl <= 0x15f)
            s = int(ctrl & 15);
        else if (ctrl >= 0x160 && ctrl <= 0x16f)
            s = c ^ int(ctrl & 15);
        else
            return -2;
        return s < 0 ? -1 : base + s;
    }
    static uint32_t dpp8_source(uint64_t imm, uint32_t l) { return (l & ~7u) | dpp8_sel(imm, int(l & 7)); }
    static uint32_t permlanex16_source(uint32_t sel_lo, uint32_t sel_hi, uint32_t l) {
        const uint32_t p = l & 15, sel = p < 8 ? sel_lo : sel_hi;
        return (l & ~31u) | ((l & 16) ^ 16) | (sel >> (4 * (p & 7)) & 15);
    }
    static uint32_t swizzle_source(uint32_t off, uint32_t l) {
        if (off & 0x8000)
            return (l & ~3u) | (off >> (2 * (l & 3)) & 3);
        const uint32_t c = l & 31;
        return (l & ~31u) | ((((c & (off & 31)) | (off >> 5 & 31)) ^ (off >> 10 & 31)) & 31);
    }

    // A move's tag: lane l past the quad takes source lane src(l) of x.
    template <class F> Tag moved(const Tag& x, F&& src) const {
        if (!x.known)
            return unknown();
        uint64_t bad = 0;
        for (uint32_t l = 4; l < uint32_t(ir.wave); l++) {
            const int sl = src(l);
            if (sl < 4 || !holds(x, uint32_t(sl)))
                bad |= 1ull << l;
        }
        return known(x.k, bad);
    }

    Tag tag(ValueId v) const {
        if (tags.empty()) {
            tags.assign(ir.insts.size(), Tag{});
            tag_state.assign(ir.insts.size(), 0);
        }
        if (tag_state[v] == 2)
            return tags[v];
        if (tag_state[v] == 1)
            return unknown();
        tag_state[v] = 1;
        const Tag t = tag_of(v);
        tags[v] = t;
        tag_state[v] = 2;
        return t;
    }

    // The lanes past the quad of a lane-select-like choice under lane bit `c`: those its mask has on take `on`.
    Tag chosen(ValueId c, ValueId on, ValueId off) const {
        bool cb = false;
        if (ir.is_const_bool(c, cb))
            return tag(cb ? on : off);
        const uint8_t o = lane_exec(c); // the lane bit past the quad (the lattice's, its algebra followed)
        return o == QO ? tag(on) : o == QZ ? tag(off) : join(tag(on), tag(off));
    }

    Tag tag_of(ValueId v) const {
        const IrInst& d = ir.insts[v];
        uint32_t c = 0, lo = 0, hi = 0;
        switch (d.op) {
        case Op::Const32:
            return known(uint32_t(d.imm), 0);
        case Op::Undef: // a register the program never wrote: past the quad, what the last wave left there (q78:
                        // leftovers, never zero), so nothing is known
            return unknown();
        case Op::Copy:
        case Op::Bitcast:
            return tag(d.args[0]);
        case Op::Select: // v_cndmask: the lanes past the quad take the false value where the mask is 0 there
            return chosen(d.args[0], d.args[1], d.args[2]);
        case Op::LaneSelect: // a write under exec, or a DPP16 under its write bit (exec and the row's, not known)
            return chosen(d.args[0], d.args[1], d.args[2]);
        case Op::IOr:
        case Op::IMinU:
        case Op::IMaxU: { // idempotent: K op K is K
            if (d.ty != Ty::U32)
                return unknown();
            const Tag a = tag(d.args[0]), b = tag(d.args[1]);
            if (!a.known || !b.known || a.k != b.k)
                return unknown();
            return known(a.k, a.bad | b.bad);
        }
        case Op::Dpp8:
            return moved(tag(d.args[0]), [&](uint32_t l) { return int(dpp8_source(d.imm, l)); });
        case Op::Extract: { // a DPP16's value: a lane out of its row reads 0 (bound_ctrl) or is not written
            const IrInst& t = ir.insts[d.args[0]];
            if (t.op != Op::Dpp16 || d.sub != 0)
                return unknown();
            const uint32_t ctrl = dpp16_ctrl(t.imm);
            const Tag x = tag(t.args[0]);
            if (!x.known || dpp16_row_mask(t.imm) != 0xf || dpp16_bank_mask(t.imm) != 0xf)
                return unknown();
            return moved(x, [&](uint32_t l) { return dpp16_source(ctrl, l) < 0 ? -1 : dpp16_source(ctrl, l); });
        }
        case Op::PermLaneX16:
            if (d.sub != 0 || !ir.is_const32(d.args[2], lo) || !ir.is_const32(d.args[3], hi))
                return unknown();
            return moved(tag(d.args[1]), [&](uint32_t l) { return int(permlanex16_source(lo, hi, l)); });
        case Op::DsSwizzle:
            return moved(tag(d.args[0]), [&](uint32_t l) { return int(swizzle_source(uint32_t(d.imm & 0xffff), l)); });
        case Op::ReadLane: { // a read of a lane holding K is K in every lane
            if (!ir.is_const32(d.args[1], c))
                return unknown();
            c &= uint32_t(ir.wave - 1);
            const Tag x = tag(d.args[0]);
            return holds(x, c) ? known(x.k, 0) : unknown();
        }
        case Op::Phi: {
            Tag r;
            bool first = true;
            for (size_t k = 0; k < d.extra.size(); k += 2) {
                const Tag t = tag(d.extra[k]);
                r = first ? t : join(r, t);
                first = false;
            }
            return r;
        }
        default:
            return unknown();
        }
    }

    // Whether a v_writelane wrote lane n of the register x is, on a path to it (quad.cpp's is_spill: a constant lane
    // past the quad that a v_writelane writes): back through the register's values, as spv_wave.cpp's quad_spill_var
    // keys the lane's variable (a write to another lane, a copy, a write under exec keeping the old value, a join).
    bool written_at(ValueId x, uint32_t n) const {
        std::vector<uint8_t> seen(ir.insts.size(), 0);
        std::vector<ValueId> work{x};
        while (!work.empty()) {
            const ValueId v = work.back();
            work.pop_back();
            if (!v || seen[v])
                continue;
            seen[v] = 1;
            const IrInst& d = ir.insts[v];
            uint32_t wn = 0;
            switch (d.op) {
            case Op::WriteLane:
                if (ir.is_const32(d.args[2], wn) && (wn & uint32_t(ir.wave - 1)) == n)
                    return true;
                work.push_back(d.args[0]);
                break;
            case Op::Copy:
                work.push_back(d.args[0]);
                break;
            case Op::LaneSelect:
                work.push_back(d.args[2]);
                break;
            case Op::Phi:
                for (size_t k = 0; k < d.extra.size(); k += 2)
                    work.push_back(d.extra[k]);
                break;
            default:
                break;
            }
        }
        return false;
    }

    // --- the verdict on each operation -----------------------------------------------------------------------------
    struct Verdict {
        const char* refusal = nullptr; // refused, by name
        bool identity = false;         // admitted with a read past the quad that gives `k`
        uint32_t k = 0;
    };

    // Corners' reads past the quad of x (sources from src(corner)): all of lanes holding K, or refused.
    template <class F> Verdict corners(const Tag& x, F&& src) const {
        Verdict r;
        for (uint32_t c = 0; c < 4; c++) {
            const int sl = src(c);
            if (sl < 4)
                continue; // a corner, or out of the row (0)
            if (!holds(x, uint32_t(sl))) {
                r.refusal = "a lane read while lanes past the quad may be active, outside a recognised reduction "
                            "(a wave of one quad)";
                return r;
            }
            r.identity = true;
            r.k = x.k;
        }
        return r;
    }

    Verdict verdict(ValueId v) const {
        const IrInst& d = ir.insts[v];
        uint32_t n = 0, lo = 0, hi = 0;
        Verdict r;
        static const char* const kActive =
            "a lane read while lanes past the quad may be active, outside a recognised reduction (a wave of one quad)";
        static const char* const kOutsideOn = "a lane mask read as a scalar whose bits past the quad a compare made "
                                              "while those lanes were on may set (a wave of one quad)";
        auto exec_out = [&](ValueId e) { return e ? of(e) : QU; };
        switch (d.op) {
        case Op::ReadFirstLane:
            if (exec_out(d.args[1]) != QZ)
                r.refusal = kActive;
            return r;
        case Op::Dpp16: {
            // Past the quad only row_mirror is shown (the windows, tests/ir_draw/ps_quad_windows.py); no pixel
            // program of the corpus reads past it with another control, so one is refused rather than believed.
            const uint32_t ctl = dpp16_ctrl(d.imm);
            bool reads_outside = false;
            for (uint32_t c = 0; c < 4; c++) {
                if (dpp16_source(ctl, c) >= 4) {
                    reads_outside = true;
                    if (ctl != 0x140) {
                        r.refusal =
                            "a DPP16 read past the quad with a control other than row_mirror (none in the corpus)";
                        return r;
                    }
                }
            }
            const uint8_t e = exec_out(d.args[1]);
            if (e == QZ && (!reads_outside || !dpp16_fi(d.imm)))
                return r;
            if (e == QZ) { // fi:1 reads inactive lanes past the quad: only valid if every outside source holds K (B-S5)
                if (dpp16_row_mask(d.imm) != 0xf || dpp16_bank_mask(d.imm) != 0xf) {
                    r.refusal = kActive;
                    return r;
                }
                return corners(tag(d.args[0]), [&](uint32_t c) { return dpp16_source(ctl, c); });
            }
            if (e != QO || dpp16_row_mask(d.imm) != 0xf || dpp16_bank_mask(d.imm) != 0xf) {
                r.refusal = kActive;
                return r;
            }
            return corners(tag(d.args[0]), [&](uint32_t c) { return dpp16_source(ctl, c); });
        }
        case Op::Dpp8: {
            // only the reduction window's three patterns are shown (tests/ir_draw/ps_quad_windows.py); no pixel
            // program of the corpus has another, so one is refused rather than believed
            const uint32_t sel = uint32_t(d.imm & 0xffffff);
            if (sel != 0xde54c1u && sel != 0x936012u && sel != 0x924u) {
                r.refusal =
                    "a DPP8 pattern other than a whole-wave reduction's in a pixel program (none in the corpus)";
                return r;
            }
            bool reads_outside = false;
            for (uint32_t c = 0; c < 4; c++)
                if (dpp8_source(d.imm, c) >= 4)
                    reads_outside = true;
            const uint8_t e = exec_out(d.args[1]);
            if (e == QZ && (!reads_outside || !dpp8_fi(d.imm)))
                return r;
            if (e == QZ) // fi:1 reads inactive lanes past the quad (B-S5)
                return corners(tag(d.args[0]), [&](uint32_t c) { return int(dpp8_source(d.imm, c)); });
            if (e != QO) {
                r.refusal = kActive;
                return r;
            }
            return corners(tag(d.args[0]), [&](uint32_t c) { return int(dpp8_source(d.imm, c)); });
        }
        case Op::DsSwizzle: {
            const uint8_t e = exec_out(d.args[1]);
            if (e == QZ)
                return r;
            if (e != QO) {
                r.refusal = kActive;
                return r;
            }
            // a swizzle past the quad inside a reduction is not shown, and no pixel program of the corpus has one
            const uint32_t off = uint32_t(d.imm & 0xffff);
            for (uint32_t c = 0; c < 4; c++)
                if (swizzle_source(off, c) >= 4) {
                    r.refusal = "a ds_swizzle read past the quad inside a reduction (none in the corpus)";
                    return r;
                }
            return r;
        }
        case Op::PermLaneX16: {
            if (d.sub != 0) {
                r.refusal = "v_permlane16 in a pixel program (the quad model has v_permlanex16 only)";
                return r;
            }
            // selectors other than 0 are not shown, and no pixel program of the corpus has them
            if (!ir.is_const32(d.args[2], lo) || !ir.is_const32(d.args[3], hi) || lo || hi) {
                r.refusal = "v_permlanex16 with selectors other than 0 in a pixel program (none in the corpus)";
                return r;
            }
            const uint8_t e = exec_out(d.extra.empty() ? 0 : d.extra[0]);
            if (e == QZ && !(d.imm & 1u))
                return r;
            if (e == QZ) // fi:1 reads inactive lanes past the quad (B-S5)
                return corners(tag(d.args[1]), [&](uint32_t c) { return int(permlanex16_source(lo, hi, c)); });
            if (e != QO) {
                r.refusal = kActive;
                return r;
            }
            return corners(tag(d.args[1]), [&](uint32_t c) { return int(permlanex16_source(lo, hi, c)); });
        }
        case Op::DsBpermute:
            r.refusal = "ds_bpermute in a pixel program (the quad model has no lowering for it)";
            return r;
        case Op::ReadLane: {
            if (ir.is_const32(d.args[1], n)) {
                n &= uint32_t(ir.wave - 1);
                if (n < 4)
                    return r;
                if (written_at(d.args[0], n))
                    return r; // a spilled lane: the invocation's own variable (spv_wave.cpp's quad_spill_var)
                const Tag x = tag(d.args[0]);
                if (holds(x, n)) {
                    r.identity = true;
                    r.k = x.k;
                    return r;
                }
                r.refusal = "a lane read past the quad of a register never written there (a wave of one quad)";
                return r;
            }
            const IrInst& at = ir.insts[d.args[1]];
            // A-S2 / B-S3: reject QO masks (where empty quad yields lane 4, which quad_read_dyn would wrap to 0).
            if (!(at.op == Op::MaskFirstOne && of(at.args[0]) == QZ))
                r.refusal = "a lane read at an index that is not the first set lane of a mask (a wave of one quad)";
            return r;
        }
        case Op::WriteLane:
            if (!ir.is_const32(d.args[2], n))
                r.refusal = "a lane write at an index the program computed";
            return r;
        case Op::WorkgroupAny:
            r.refusal = "a workgroup-wide condition in a pixel program";
            return r;
        case Op::MaskAny:
        case Op::MaskPopCount:
        case Op::MaskFirstOne:
        case Op::MaskLo:
        case Op::MaskHi:
            if (!exact(d.args[0]))
                r.refusal = kOutsideOn;
            return r;
        case Op::MaskEq:
        case Op::MaskNe:
            if (!exact(d.args[0]) || !exact(d.args[1]))
                r.refusal = kOutsideOn;
            return r;
        default:
            return r;
        }
    }
};

} // namespace

bool quad_screen(const IrModule& ir, ValueId& at, std::string& why, bool* needs_identity) {
    Screen s(ir);
    s.run();
    if (needs_identity)
        *needs_identity = false;
    for (BlockId b : ir.rpo) {
        const IrBlock& B = ir.blocks[b];
        if (B.dead)
            continue;
        for (ValueId v : B.body) {
            if (!s.live(v))
                continue;
            const Screen::Verdict r = s.verdict(v);
            if (r.refusal) {
                at = v;
                why = r.refusal;
                return false;
            }
            if (r.identity && needs_identity)
                *needs_identity = true;
        }
    }
    return true;
}

void pass_quad(IrModule& m, const Cfg& g, const PassOptions& opts, PassStats* st) {
    (void)g, (void)opts, (void)st;
    if (m.stage == Stage::pixel) { // in the compute test shell too: the facts are the program's
        Screen s(m);
        s.run();
        // the lane-to-scalar operations whose mask's bits past the quad are known: the independent form may take
        // them over the quad's four lanes (IF_QuadOutsideZero) or as set (IF_QuadOutsideOne)
        bool sound = true;
        std::vector<std::pair<ValueId, uint32_t>> identities;
        for (size_t v = 1; v < m.insts.size(); v++) {
            const IrInst& d = m.insts[v];
            if (d.op == Op::MaskAny || d.op == Op::MaskPopCount || d.op == Op::MaskFirstOne) {
                const uint8_t o = s.of(d.args[0]);
                if (o == QZ)
                    m.insts[v].flags |= IF_QuadOutsideZero;
                else if (o == QO)
                    m.insts[v].flags |= IF_QuadOutsideOne;
            }
            if (!s.live(ValueId(v)))
                continue;
            const Screen::Verdict r = s.verdict(ValueId(v));
            if (r.refusal)
                sound = false;
            else if (r.identity)
                identities.push_back({ValueId(v), r.k});
        }
        // a read past the quad inside a reduction: the identity, for spv_wave.cpp's quad model
        for (const auto& [v, k] : identities) {
            m.insts[v].flags |= IF_QuadWwmIdentity;
            m.quad_outside_identity[v] = k;
        }
        // Tag NonUniform pixel implicit-LOD samples whose image & sampler descriptors are proven quad-uniform
        // (Vulkan 1.3 §16.6; Astra A-R6): these keep native OpImageSampleImplicitLod on every driver.
        const std::vector<uint8_t> qu = s.compute_quad_uniform();
        for (size_t v = 1; v < m.insts.size(); v++) {
            IrInst& d = m.insts[v];
            if ((d.flags & IF_Dead) || d.op != Op::ImgSample || !(d.flags & IF_NonUniform) ||
                !Screen::is_implicit_sample(d))
                continue;
            const uint32_t dim = img_meta_dim(d.imm), na = img_meta_naddr(d.imm), nr = img_meta_nrsrc(d.imm);
            if (d.extra.size() < na + nr + 4 || nr < 1)
                continue;
            const bool img_qu = qu[d.extra[na]] && (dim != 3 || (nr >= 5 && qu[d.extra[na + 4]]));
            const bool smp_qu = qu[d.extra[na + nr]] && qu[d.extra[na + nr + 1]] && qu[d.extra[na + nr + 2]] &&
                                qu[d.extra[na + nr + 3]];
            if (img_qu && smp_qu)
                d.flags |= IF_QuadUniformDesc;
        }
        m.quad_sound = sound;
    }
    m.passes_run |= Pass_Quad;
}

} // namespace xlat::ir
