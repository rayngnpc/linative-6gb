// Low_Img: 100% lowering of the image accesses (ImgSample, ImgLoad, ImgStore, ImgAtomic, ImgGetResinfo) through the
// Low dialect (ir.h, lower.h).
//
// Every image access is lowered in place (keeping its ValueId, type, and block; no new CFG blocks):
//   - Format numeric class decodes: root descriptors read twice or in a loop at the entry head (LowImgClass, packed
//     two bits each if >4 and unpacked once per block ahead of the first reader); shared/unbranched non-root decodes
//     ahead of the first access in the block (LowImgClass / LowImgClassIs, shared across dominated blocks in body
//     proper); single in-branch decodes inside the access's LowIf(exec) arm.
//   - Short-region load and store fusion: consecutive non-coherent loads or stores sharing word 1, class mask, and
//     exec with no intervening hazard share one exec LowIf and one class LowIf/switch3.
//   - Exec guards, QuadAny guards, cube-array splits, and 2-/3-way class dispatches become explicit LowIf / LowElse /
//     LowEndIf / LowMerge selections, with typed LowImg* ops inside each arm.
//   - All refusals (unsupported dims, modifiers, non-constant sample_o offsets, unresolvable samplers, S4
//   non-convergent
//     implicit LOD) happen here with the exact same Reason as the legacy image writer.
#include "desc_plan.h"
#include "image_kinds.h"
#include "ir_dom.h"
#include "ir_eval.h"
#include "lower.h"
#include "mem_base.h"
#include "spv_image.h"
#include "spv_image_class.h"

#include <algorithm>
#include <bit>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xlat::ir {

namespace {

using namespace image;

bool is_img_access(const IrInst& ins) {
    switch (ins.op) {
    case Op::ImgLoad:
    case Op::ImgStore:
    case Op::ImgAtomic:
    case Op::ImgSample:
    case Op::ImgGetResinfo:
        return true;
    default:
        return false;
    }
}

bool reads_class(const IrInst& ins) {
    return picks_type_by_class(ins);
}

bool stops_img_load_fusion(const IrInst& u) {
    if (u.flags & (IF_Glc | IF_Dlc))
        return true;
    switch (u.op) {
    case Op::ImgStore:
    case Op::ImgAtomic:
    case Op::LowImgStore:
    case Op::LowImgAtomic:
    case Op::BufStore:
    case Op::BufStoreFmt:
    case Op::BufAtomic:
    case Op::GlobalStore:
    case Op::GlobalAtomic:
    case Op::LdsWrite:
    case Op::LdsAtomic:
    case Op::LowLdsStore:
    case Op::LowLdsAtomic:
    case Op::LowMemStore:
    case Op::LowMemAtomic:
    case Op::LowBufStore:
    case Op::LowBufAtomic:
    case Op::LowSsboStore:
    case Op::LowSlotStore:
    case Op::LowFmtStoreFn:
    case Op::LowFmtStoreConst:
    case Op::LowTexelStore:
    case Op::LowIf:
    case Op::LowElse:
    case Op::LowEndIf:
    case Op::Barrier:
    case Op::WorkgroupAny:
    case Op::Export:
    case Op::SendMsg:
    case Op::Call:
    case Op::Return:
    case Op::Branch:
    case Op::CondBranch:
    case Op::RayQuery:
    case Op::RayQueryInit:
    case Op::RayQueryProceed:
    case Op::RayQueryConfirm:
    case Op::RayQueryInfo:
    case Op::SetRegMode:
        return true;
    default:
        return false;
    }
}

bool stops_img_store_fusion(const IrInst& u) {
    if (stops_img_load_fusion(u))
        return true;
    switch (u.op) {
    case Op::ImgLoad:
    case Op::ImgSample:
    case Op::ImgGetResinfo:
    case Op::LowImgLoad:
    case Op::LowImgSample:
    case Op::LowImgGather:
    case Op::LowImgResinfo:
    case Op::BvhIntersect:
    case Op::SLoad:
    case Op::SBufferLoad:
    case Op::BufLoad:
    case Op::BufLoadFmt:
    case Op::GlobalLoad:
    case Op::LdsRead:
    case Op::LowLdsLoad:
    case Op::LowMemLoad:
    case Op::LowCodeLoad:
    case Op::LowGuardedLoad:
    case Op::LowLimitLoad:
    case Op::LowBufLoad:
    case Op::LowBufLoadFmt:
    case Op::LowCbvLoad:
    case Op::LowSsboLoad:
    case Op::LowSlotLoad:
    case Op::LowFmtLoadFn:
    case Op::LowFmtLoadConst:
    case Op::LowTexelLoad:
    case Op::LowMerge:
        return true;
    default:
        return false;
    }
}

bool inst_uses_any(const IrInst& u, const std::vector<ValueId>& defined) {
    auto has = [&](ValueId v) { return v && std::find(defined.begin(), defined.end(), v) != defined.end(); };
    for (ValueId a : u.args)
        if (has(a))
            return true;
    for (ValueId a : u.extra)
        if (has(a))
            return true;
    return false;
}

struct ImgPlan {
    IrModule& m;
    const LowerOptions& o;
    Refusal& ref;
    std::optional<WordScope> scope;
    LowBuilder b{m};
    IrDom dom;

    struct SlotClass {
        ValueId value = 0;
        bool packed = false;
        uint32_t shift = 0;
    };
    std::unordered_map<std::string, SlotClass> classes;
    std::vector<ValueId> at_head;
    std::unordered_map<uint64_t, ValueId> unpacked;

    struct Made {
        BlockId blk = 0;
        ValueId value = 0;
    };
    std::unordered_map<std::string, std::vector<Made>> made;

    struct ClassPlan {
        Word1Fact fact;
        uint8_t cm = kClassAll;
        ValueId given = 0;          // pre-decoded LowImgClass or LowImgClassIs (outside branch)
        std::vector<ValueId> ahead; // instructions placed ahead of this access's branch
    };

    struct SampleMeta {
        uint32_t sampler_plan_idx = 0;
        int32_t const_off[3] = {};
        int static_cube_arr = -1;
        bool native_imp = false;
        bool qd_imp = false;
        bool need_branch = false;
        bool use_quad_any = false;
    };

    struct ResinfoMeta {
        int null_fmt_st = -1;
        uint16_t tmask = 0xffffu;
    };

    std::unordered_map<ValueId, ClassPlan> class_plans;
    std::unordered_map<ValueId, std::vector<ValueId>> fused_group; // leader -> secondary ids
    std::unordered_set<ValueId> fused_secondary;
    std::unordered_set<ValueId> load_is_storage;
    std::unordered_set<ValueId> load_elide_exec;
    std::unordered_map<ValueId, SampleMeta> sample_meta;
    std::unordered_map<ValueId, ResinfoMeta> resinfo_meta;
    std::vector<ValueId> writers;

    bool fail(Reason r, const IrInst& ins, std::string detail) {
        ref.reason = r;
        ref.offset = ins.orig_pc;
        ref.text = op_name(ins.op);
        ref.detail = std::move(detail);
        return false;
    }

    bool storage_slot_for(const IrInst& target) const {
        if (target.flags & (IF_Glc | IF_Dlc | IF_StorageSlot))
            return true;
        for (ValueId w : writers)
            if (same_descriptor(m, target, m.insts[w]))
                return true;
        return false;
    }

    void plan_classes() {
        if (!m.low_desc_plan)
            return;
        const std::vector<mem::SlotWord>& slots = m.low_desc_plan->image_classes;
        const BlockId entry = m.rpo[0];
        const auto make = [&](Op op, std::initializer_list<ValueId> args) {
            at_head.push_back(b.make(entry, IrInst{}, op, Ty::U32, args));
            return at_head.back();
        };
        const bool packed = slots.size() > 4;
        ValueId word = 0;
        std::vector<std::pair<const mem::SlotWord*, uint32_t>> in_word;
        for (size_t k = 0; k < slots.size(); k++) {
            const ValueId cls = make(Op::LowImgClass, {low_root_word(b, m, slots[k].rw, at_head)});
            if (!packed) {
                classes[slots[k].key] = {cls, false, 0};
                continue;
            }
            const uint32_t shift = uint32_t((k & 15u) * 2u);
            const ValueId part = shift ? make(Op::IShl, {cls, m.c32(shift)}) : cls;
            word = shift ? make(Op::IOr, {word, part}) : part;
            in_word.push_back({&slots[k], shift});
            if ((k & 15u) == 15u || k + 1 == slots.size()) {
                for (const auto& [slot, at] : in_word)
                    classes[slot->key] = {word, true, at};
                in_word.clear();
            }
        }
    }

    const SlotClass* of_root_word(ValueId word) const {
        const mem::RootWord rw = mem::extract_root_word(m, word);
        if (rw.kind != mem::RootWord::Ubo && rw.kind != mem::RootWord::RootArg)
            return nullptr;
        const auto c = classes.find(mem::root_word_key(rw));
        return c == classes.end() ? nullptr : &c->second;
    }

    ValueId find_made(const std::string& key, BlockId blk, bool across_blocks) const {
        const auto it = made.find(key);
        if (it == made.end())
            return 0;
        for (const Made& x : it->second)
            if (x.blk == blk || (across_blocks && dom.dominates(x.blk, blk)))
                return x.value;
        return 0;
    }

    bool no_branch(const IrInst& ins) const {
        const bool every_lane = runs_in_every_lane(m, ins);
        if (ins.op == Op::ImgStore || ins.op == Op::ImgAtomic)
            return every_lane && !o.loop_guard_var;
        if (every_lane)
            return true;
        if (ins.op == Op::ImgLoad && ins.sub != 1 && storage_slot_for(ins))
            return false;
        return scope && uniform_read_elides_exec(*scope, ins);
    }

    // Whether any later class-reading access in `blk` (outside `skip_ids`) uses the same word-1 key.
    bool has_later_unfused_word(const IrInst& access, const std::string& w1_key,
                                const std::vector<ValueId>& skip_ids) const {
        if (w1_key.empty() || access.block >= m.blocks.size())
            return false;
        const auto& body = m.blocks[access.block].body;
        bool after = false;
        for (ValueId cid : body) {
            const IrInst& u = m.insts[cid];
            if (&u == &access) {
                after = true;
                continue;
            }
            if (!after || (u.flags & IF_Dead) || !reads_class(u))
                continue;
            if (std::find(skip_ids.begin(), skip_ids.end(), cid) != skip_ids.end())
                continue;
            const uint32_t na = img_meta_naddr(u.imm), nr = img_meta_nrsrc(u.imm);
            if (nr < 2 || u.extra.size() < na + 2)
                continue;
            const ValueId w1 = u.extra[na + 1];
            if (canonical_word1_key(m, w1, Word1Fact::top()) == w1_key)
                return true;
        }
        return false;
    }

    void plan_class_for(BlockId blk, ValueId id, bool across_blocks, const std::vector<ValueId>& fused_members) {
        const IrInst ins = m.insts[id];
        const uint32_t na = img_meta_naddr(ins.imm), nr = img_meta_nrsrc(ins.imm);
        ClassPlan cp;
        if (nr < 2 || ins.extra.size() < na + 2) {
            class_plans[id] = std::move(cp);
            return;
        }
        const ValueId word1 = ins.extra[na + 1];
        if (scope)
            cp.fact = word1_fact(*scope, m.insts[id], word1);
        cp.cm = (cp.fact.empty || !cp.fact.cls_mask) ? kClassAll : cp.fact.cls_mask;
        if (std::popcount(cp.cm) <= 1) {
            class_plans[id] = std::move(cp);
            return;
        }
        const auto give_slot = [&](const SlotClass* cls) {
            if (!cls)
                return false;
            cp.given = cls->value;
            if (cls->packed) {
                ValueId& at = unpacked[uint64_t(blk) << 40 | uint64_t(cls->value) << 8 | cls->shift];
                if (!at) {
                    ValueId v = cls->value;
                    if (cls->shift)
                        cp.ahead.push_back(v = b.make(blk, ins, Op::ILShr, Ty::U32, {v, m.c32(cls->shift)}));
                    cp.ahead.push_back(at = b.make(blk, ins, Op::IAnd, Ty::U32, {v, m.c32(3)}));
                }
                cp.given = at;
            }
            return true;
        };
        if (give_slot(of_root_word(word1))) {
            class_plans[id] = std::move(cp);
            return;
        }
        if (cp.fact.fmt_source && cp.fact.fmt_source != word1 && give_slot(of_root_word(cp.fact.fmt_source))) {
            class_plans[id] = std::move(cp);
            return;
        }
        if (!scope) {
            class_plans[id] = std::move(cp);
            return;
        }
        const std::string key = canonical_word1_key(m, word1, cp.fact);
        if (key.empty()) {
            class_plans[id] = std::move(cp);
            return;
        }
        const auto make_class = [&] {
            const ValueId v = b.make(blk, ins, Op::LowImgClass, Ty::U32, {word1});
            cp.ahead.push_back(v);
            made[key].push_back({blk, v});
            return v;
        };
        const auto make_test = [&](uint32_t t) {
            const ClassIsForm form = class_is_form(cp.fact, t);
            if (form.kind == ClassIsForm::FullClass)
                return make_class();
            const ValueId v = b.make(blk, ins, Op::LowImgClassIs, Ty::B1, {word1}, 0, form.imm());
            cp.ahead.push_back(v);
            made[key + ":" + std::to_string(t)].push_back({blk, v});
            return v;
        };
        const auto test_key = [&](uint32_t t) { return key + ":" + std::to_string(t); };

        const bool two = std::popcount(cp.cm) == 2;
        const uint32_t two_test = (cp.cm & kClassSint) ? 1u : 2u;
        bool reads = true, reads_test = two;
        uint32_t test = two_test;
        if (ins.op == Op::ImgAtomic) {
            reads = (cp.cm & kClassSint) != 0;
            reads_test = true, test = 1u;
        }
        const bool in_block = no_branch(ins);
        const bool shares =
            !in_block && !find_made(key, blk, across_blocks) && has_later_unfused_word(m.insts[id], key, fused_members);
        if (shares) {
            if (!two)
                make_class();
            else if (!find_made(test_key(two_test), blk, across_blocks))
                make_test(two_test);
        }
        if (reads) {
            if (const ValueId cls = find_made(key, blk, across_blocks))
                cp.given = cls;
            else if (const ValueId is = reads_test ? find_made(test_key(test), blk, across_blocks) : 0)
                cp.given = is;
            else if (in_block)
                cp.given = reads_test ? make_test(test) : make_class();
        }
        class_plans[id] = std::move(cp);
    }

    bool validate_load(const IrInst& ins) {
        const bool mip = ins.sub == 1;
        const uint32_t dim = img_meta_dim(ins.imm), dmask = img_meta_dmask(ins.imm), na = img_meta_naddr(ins.imm);
        const uint32_t nr = img_meta_nrsrc(ins.imm);
        const bool d16 = (ins.flags & IF_D16) != 0, a16 = (ins.flags & IF_A16) != 0;
        if (!(ins.flags & IF_Unorm) || dmask == 0)
            return fail(Reason::unsupported_form, ins, "image_load form with non-unorm or empty dmask");
        if (dim == 3 || (mip && is_msaa_dim(dim)))
            return fail(Reason::unsupported_form, ins, "image_load unsupported dim (Cube or MSAA with mip)");
        const bool storage = !mip && storage_slot_for(ins);
        if (storage && nr != 8)
            return fail(Reason::unsupported_form, ins, "a storage read through a 128-bit T# (no word 7, design 5.3)");
        const int ncoords = dim_coord_count(dim);
        const int ncomps = ncoords + (mip ? 1 : 0);
        const int ncomp = std::popcount(dmask);
        const bool keep_odd = d16 && (ncomp & 1);
        if (int(na) != (a16 ? (ncomps + 1) / 2 : ncomps) || ins.extra.size() != na + nr + keep_odd)
            return fail(Reason::unsupported_form, ins, "image load operands not as ir.h lays them out");
        return true;
    }

    bool validate_store(const IrInst& ins) {
        const uint32_t dim = img_meta_dim(ins.imm), dmask = img_meta_dmask(ins.imm), na = img_meta_naddr(ins.imm);
        const uint32_t nr = img_meta_nrsrc(ins.imm), nd = img_meta_ndata(ins.imm);
        if ((ins.flags & IF_D16) || !(ins.flags & IF_Unorm) || dmask == 0 || dim == 3 || nr != 8)
            return fail(Reason::unsupported_form, ins,
                        "image_store form with d16, non-unorm, empty dmask, Cube dim, or a 128-bit T#");
        const int ncoords = dim_coord_count(dim);
        if (int(nd) != std::popcount(dmask) || int(na) != ((ins.flags & IF_A16) ? (ncoords + 1) / 2 : ncoords) ||
            ins.extra.size() != na + nr + nd)
            return fail(Reason::unsupported_form, ins, "image store operands not as ir.h lays them out");
        return true;
    }

    bool validate_atomic(const IrInst& ins) {
        const uint32_t dim = img_meta_dim(ins.imm), dmask = img_meta_dmask(ins.imm), na = img_meta_naddr(ins.imm);
        const uint32_t nr = img_meta_nrsrc(ins.imm), nd = img_meta_ndata(ins.imm);
        const AtomicOp aop = AtomicOp(ins.sub);
        if ((ins.flags & IF_D16) || !(ins.flags & IF_Unorm) || dim == 3 || nr != 8)
            return fail(Reason::unsupported_form, ins,
                        "image_atomic form with d16, non-unorm, Cube dim, or a 128-bit T#");
        const bool is_cmp = aop == AtomicOp::CmpSwap;
        const bool wide = !is_cmp && dmask == 0x3;
        if (aop != AtomicOp::Add && aop != AtomicOp::Or && aop != AtomicOp::UMin && aop != AtomicOp::UMax && !is_cmp)
            return fail(Reason::unsupported_operation, ins,
                        std::string("IR SPIR-V emitter: unimplemented op ") + op_name(ins.op));
        if (is_cmp) {
            if (dmask != 0x3)
                return fail(Reason::unsupported_form, ins, "image_atomic_cmpswap form other than 32-bit (dmask:0x3)");
        } else if (wide) {
            if (aop != AtomicOp::UMax)
                return fail(Reason::unsupported_form, ins, "64-bit image atomic other than umax (none in the corpus)");
        } else if (dmask != 0x1) {
            return fail(Reason::unsupported_form, ins,
                        "image_atomic form other than 32-bit (dmask:0x1) or 64-bit (0x3)");
        }
        const int ncoords = dim_coord_count(dim);
        if (nd != (is_cmp || wide ? 2u : 1u) || int(na) != ((ins.flags & IF_A16) ? (ncoords + 1) / 2 : ncoords) ||
            ins.extra.size() != na + nr + nd)
            return fail(Reason::unsupported_form, ins, "image atomic operands not as ir.h lays them out");
        return true;
    }

    bool validate_resinfo(const IrInst& ins) {
        const uint32_t dim = img_meta_dim(ins.imm), dmask = img_meta_dmask(ins.imm), nr = img_meta_nrsrc(ins.imm);
        if ((ins.flags & (IF_D16 | IF_A16)) || !(ins.flags & IF_Unorm) || dmask == 0)
            return fail(Reason::unsupported_form, ins,
                        "image_get_resinfo form with d16, a16, non-unorm, or empty dmask");
        if (dim == 3 || dim == 6 || dim == 7)
            return fail(Reason::unsupported_form, ins, "image_get_resinfo unsupported dim (Cube or MSAA)");
        if (nr != 8)
            return fail(Reason::unsupported_form, ins, "image_get_resinfo through a 128-bit T#");
        const int ncomp = std::popcount(dmask);
        if (ins.extra.size() != nr + size_t(ncomp))
            return fail(Reason::unsupported_form, ins, "image_get_resinfo operands not as ir.h lays them out");
        return true;
    }

    bool plan_sample(ValueId id) {
        const IrInst& ins = m.insts[id];
        const SampleSpec sp = sample_spec(ImgSampleKind(ins.sub));
        const uint32_t dim = img_meta_dim(ins.imm), dmask = img_meta_dmask(ins.imm), na = img_meta_naddr(ins.imm);
        const uint32_t nr = img_meta_nrsrc(ins.imm);
        const bool a16 = (ins.flags & IF_A16) != 0, d16 = (ins.flags & IF_D16) != 0;
        if ((ins.flags & (IF_Unorm | IF_R128)) || nr != 8)
            return fail(Reason::unsupported_form, ins, "image sampling modifier unorm/r128 unsupported");
        if (dim > 5)
            return fail(Reason::unsupported_form, ins, "multisample image dimension cannot be sampled");
        SampleMeta sm;
        if (sp.imp && sp.o) {
            std::string err;
            if (!resolve_sample_const_offset(m, ins, sm.const_off, err))
                return fail(Reason::unsupported_form, ins, err);
        }
        if (int(na) != sample_addr_dwords(dim, a16, sp))
            return fail(Reason::unsupported_form, ins,
                        "the lifter gives " + std::to_string(na) + " address dwords, the instruction takes " +
                            std::to_string(sample_addr_dwords(dim, a16, sp)));
        const bool quad_uniform_desc = !(ins.flags & IF_NonUniform) || (ins.flags & IF_QuadUniformDesc);
        const bool allow_native_stage =
            m.stage == Stage::pixel || image::use_native_compute_derivatives(m, o.independent_lanes, o.caps);
        sm.native_imp = sp.imp && allow_native_stage && (quad_uniform_desc || o.device_quad_divergent_implicit_lod);
        sm.qd_imp = sp.imp && !sm.native_imp;
        if (sm.qd_imp && m.stage != Stage::pixel) {
            uint32_t live = 0;
            for (const IrBlock& blk : m.blocks)
                live += !blk.dead;
            if (o.independent_lanes && live != 1)
                return fail(Reason::unsupported_construct, ins,
                            "implicit derivatives outside a convergent or single-block program (S4)");
        }
        if (sp.c && dim == 2)
            return fail(Reason::unsupported_form, ins, "depth-compare sampling on 3D image unsupported in Vulkan");
        if (sp.gather) {
            if (sp.l && dim != 1 && dim != 5)
                return fail(Reason::unsupported_form, ins, "image_gather4_l only supports 2D and 2D_ARRAY");
            if (!sp.l && dim != 1 && dim != 3 && dim != 5)
                return fail(Reason::unsupported_form, ins, "image_gather4 only supports 2D, CUBE, and 2D_ARRAY");
            if (std::popcount(dmask) != 1)
                return fail(Reason::unsupported_form, ins, "image_gather4 requires single-bit dmask");
        } else if (dmask == 0) {
            return fail(Reason::unsupported_form, ins, "image sampling with empty dmask");
        }
        const int nchan = sp.gather ? 4 : std::popcount(dmask);
        const bool keep_odd = d16 && (nchan & 1);
        if (ins.extra.size() != na + nr + 4 + keep_odd)
            return fail(Reason::unsupported_form, ins, "image sample operands not as ir.h lays them out");

        IrModule::LowSamplerPlan splan;
        if (scope) {
            std::string err;
            if (!resolve_sampler_plan(*scope, ins, &ins.extra[na + nr], splan, err))
                return fail(Reason::unsupported_construct, ins, err);
        } else {
            uint32_t w[4];
            bool all_const = true;
            for (int k = 0; k < 4; k++)
                all_const &= m.is_const32(ins.extra[na + nr + k], w[k]);
            if (all_const)
                splan.literals.push_back({{w[0], w[1], w[2], w[3]}});
            else
                splan.loaded = true;
        }
        sm.sampler_plan_idx = uint32_t(m.low_samplers.size());
        m.low_samplers.push_back(std::move(splan));

        if (dim == 3 && scope)
            sm.static_cube_arr = infer_cube_array(*scope, ins, ins.extra[na + 4], o.image_meta_facts);

        const bool exec_all = runs_in_every_lane(m, ins);
        if (sm.native_imp) {
            const bool launch_always_any = !m.compute_shell && pixel_implies_launch_exec(m, ins.args[0]);
            const bool guarded = scope && already_quad_any_guarded(*scope, ins.block, ins.args[0]);
            if (!exec_all && !launch_always_any && !guarded) {
                sm.need_branch = true;
                sm.use_quad_any = true;
            }
        } else if (scope && uniform_read_elides_exec(*scope, ins)) {
            sm.need_branch = false;
        } else if (!exec_all) {
            sm.need_branch = true;
        }
        sample_meta[id] = sm;
        return true;
    }

    void scan_load_fusion(BlockId blk, size_t pos0, ValueId id) {
        const IrInst& ins = m.insts[id];
        if ((ins.flags & (IF_Glc | IF_Dlc)) || !scope)
            return;
        const uint32_t na = img_meta_naddr(ins.imm), dmask = img_meta_dmask(ins.imm);
        const bool d16 = (ins.flags & IF_D16) != 0;
        const int ncomp = std::popcount(dmask);
        const int ndst = d16 ? (ncomp + 1) / 2 : ncomp;
        const ValueId word1_ir = ins.extra[na + 1];
        const Word1Fact fact0 = word1_fact(*scope, ins, word1_ir);
        const uint8_t cm0 = (fact0.empty || !fact0.cls_mask) ? kClassAll : fact0.cls_mask;
        if (std::popcount(cm0) < 2)
            return;
        const std::string w1_key0 = canonical_word1_key(m, word1_ir, fact0);
        if (w1_key0.empty())
            return;

        const bool storage0 = ins.sub != 1 && storage_slot_for(ins);
        const bool elide0 = runs_in_every_lane(m, ins) || (!storage0 && uniform_read_elides_exec(*scope, ins));
        const ValueId exec0_canon = strip_word_wrappers(m, ins.args[0]);
        const auto& body = m.blocks[blk].body;
        constexpr size_t kMaxScanWindow = 48;
        constexpr size_t kMaxFusedOps = 8;
        constexpr int kMaxFusedOutWords = 20;
        std::vector<ValueId> defined_in_window;
        defined_in_window.reserve(kMaxScanWindow);
        defined_in_window.push_back(id);
        std::vector<ValueId> fused;
        int total_out = ndst;
        const size_t scan_end = std::min(body.size(), pos0 + kMaxScanWindow);
        for (size_t pos = pos0 + 1; pos < scan_end && 1 + fused.size() < kMaxFusedOps; pos++) {
            const ValueId cid = body[pos];
            const IrInst& c = m.insts[cid];
            if (c.flags & IF_Dead)
                continue;
            if (stops_img_load_fusion(c))
                break;
            if (c.op == Op::ImgLoad && !fused_secondary.count(cid)) {
                const bool c_mip = c.sub == 1;
                const uint32_t c_dim = img_meta_dim(c.imm), c_dmask = img_meta_dmask(c.imm);
                const uint32_t c_na = img_meta_naddr(c.imm), c_nr = img_meta_nrsrc(c.imm);
                const bool c_d16 = (c.flags & IF_D16) != 0, c_a16 = (c.flags & IF_A16) != 0;
                const bool c_stor = !c_mip && storage_slot_for(c);
                const int c_ncoords = dim_coord_count(c_dim);
                const int c_ncomps = c_ncoords + (c_mip ? 1 : 0);
                const int c_ncomp = std::popcount(c_dmask);
                const int c_ndst = c_d16 ? (c_ncomp + 1) / 2 : c_ncomp;
                const bool c_keep_odd = c_d16 && (c_ncomp & 1);
                const bool form_ok = (c.flags & IF_Unorm) && c_dmask != 0 && c_dim != 3 &&
                                     !(c_mip && is_msaa_dim(c_dim)) && !(c_stor && c_nr != 8) &&
                                     int(c_na) == (c_a16 ? (c_ncomps + 1) / 2 : c_ncomps) &&
                                     c.extra.size() == c_na + c_nr + c_keep_odd;
                if (form_ok && total_out + c_ndst <= kMaxFusedOutWords && !inst_uses_any(c, defined_in_window)) {
                    const bool c_elide = runs_in_every_lane(m, c) || (!c_stor && uniform_read_elides_exec(*scope, c));
                    const bool exec_match =
                        (c_elide == elide0) && (elide0 || strip_word_wrappers(m, c.args[0]) == exec0_canon);
                    if (exec_match) {
                        const ValueId c_w1_ir = c.extra[c_na + 1];
                        const std::string c_key_fast = canonical_word1_key(m, c_w1_ir, Word1Fact::top());
                        bool w1_match = (c_key_fast == w1_key0);
                        Word1Fact c_fact;
                        if (!w1_match && fact0.fmt_source) {
                            c_fact = word1_fact(*scope, c, c_w1_ir);
                            w1_match = canonical_word1_key(m, c_w1_ir, c_fact) == w1_key0;
                        }
                        if (w1_match) {
                            if (c_key_fast == w1_key0)
                                c_fact = word1_fact(*scope, c, c_w1_ir);
                            const uint8_t c_cm = (c_fact.empty || !c_fact.cls_mask) ? kClassAll : c_fact.cls_mask;
                            if (c_cm == cm0) {
                                fused.push_back(cid);
                                total_out += c_ndst;
                            }
                        }
                    }
                }
            }
            defined_in_window.push_back(cid);
        }
        if (!fused.empty()) {
            for (ValueId cid : fused)
                fused_secondary.insert(cid);
            fused_group[id] = std::move(fused);
        }
    }

    void scan_store_fusion(BlockId blk, size_t pos0, ValueId id) {
        const IrInst& ins = m.insts[id];
        if ((ins.flags & (IF_Glc | IF_Dlc)) || !scope)
            return;
        const uint32_t na = img_meta_naddr(ins.imm);
        const ValueId word1_ir = ins.extra[na + 1];
        const Word1Fact fact0 = word1_fact(*scope, ins, word1_ir);
        const uint8_t cm0 = (fact0.empty || !fact0.cls_mask) ? kClassAll : fact0.cls_mask;
        if (std::popcount(cm0) < 2)
            return;
        const std::string w1_key0 = canonical_word1_key(m, word1_ir, fact0);
        if (w1_key0.empty())
            return;

        const bool exec_all0 = runs_in_every_lane(m, ins);
        const ValueId exec0_canon = strip_word_wrappers(m, ins.args[0]);
        const auto& body = m.blocks[blk].body;
        constexpr size_t kMaxScanWindow = 48;
        constexpr size_t kMaxFusedOps = 8;
        std::vector<ValueId> defined_in_window;
        defined_in_window.reserve(kMaxScanWindow);
        defined_in_window.push_back(id);
        std::vector<ValueId> fused;
        const size_t scan_end = std::min(body.size(), pos0 + kMaxScanWindow);
        for (size_t pos = pos0 + 1; pos < scan_end && 1 + fused.size() < kMaxFusedOps; pos++) {
            const ValueId cid = body[pos];
            const IrInst& c = m.insts[cid];
            if (c.flags & IF_Dead)
                continue;
            if (c.op == Op::ImgStore && !(c.flags & (IF_Glc | IF_Dlc)) && !fused_secondary.count(cid)) {
                const uint32_t c_dim = img_meta_dim(c.imm), c_dmask = img_meta_dmask(c.imm);
                const uint32_t c_na = img_meta_naddr(c.imm), c_nr = img_meta_nrsrc(c.imm);
                const uint32_t c_nd = img_meta_ndata(c.imm);
                const int c_ncoords = dim_coord_count(c_dim);
                const bool form_ok = !(c.flags & IF_D16) && (c.flags & IF_Unorm) && c_dmask != 0 && c_dim != 3 &&
                                     c_nr == 8 && int(c_nd) == std::popcount(c_dmask) &&
                                     int(c_na) == ((c.flags & IF_A16) ? (c_ncoords + 1) / 2 : c_ncoords) &&
                                     c.extra.size() == c_na + c_nr + c_nd;
                const bool c_exec_all = runs_in_every_lane(m, c);
                const bool exec_match =
                    (c_exec_all == exec_all0) && (exec_all0 || strip_word_wrappers(m, c.args[0]) == exec0_canon);
                bool fused_this = false;
                if (form_ok && exec_match && !inst_uses_any(c, defined_in_window)) {
                    const ValueId c_w1_ir = c.extra[c_na + 1];
                    const std::string c_key_fast = canonical_word1_key(m, c_w1_ir, Word1Fact::top());
                    bool w1_match = (c_key_fast == w1_key0);
                    Word1Fact c_fact;
                    if (!w1_match && fact0.fmt_source) {
                        c_fact = word1_fact(*scope, c, c_w1_ir);
                        w1_match = canonical_word1_key(m, c_w1_ir, c_fact) == w1_key0;
                    }
                    if (w1_match) {
                        if (c_key_fast == w1_key0)
                            c_fact = word1_fact(*scope, c, c_w1_ir);
                        const uint8_t c_cm = (c_fact.empty || !c_fact.cls_mask) ? kClassAll : c_fact.cls_mask;
                        if (c_cm == cm0) {
                            fused.push_back(cid);
                            fused_this = true;
                        }
                    }
                }
                if (!fused_this)
                    break;
                defined_in_window.push_back(cid);
                continue;
            }
            if (stops_img_store_fusion(c))
                break;
            defined_in_window.push_back(cid);
        }
        if (!fused.empty()) {
            for (ValueId cid : fused)
                fused_secondary.insert(cid);
            fused_group[id] = std::move(fused);
        }
    }

    bool plan_body() {
        if (scope)
            IrDom::build(m, dom.d);
        for (const IrInst& ins : m.insts)
            if ((ins.op == Op::ImgStore || ins.op == Op::ImgAtomic) && !(ins.flags & IF_Dead))
                writers.push_back(ValueId(&ins - m.insts.data()));

        const auto plan_block = [&](BlockId blk, bool across_blocks) -> bool {
            const std::vector<ValueId> body = m.blocks[blk].body;
            for (size_t pos = 0; pos < body.size(); pos++) {
                const ValueId id = body[pos];
                const IrInst& ins = m.insts[id];
                if ((ins.flags & IF_Dead) || !is_img_access(ins) || fused_secondary.count(id))
                    continue;
                switch (ins.op) {
                case Op::ImgLoad: {
                    if (!validate_load(ins))
                        return false;
                    const bool stor0 = ins.sub != 1 && storage_slot_for(ins);
                    if (stor0)
                        load_is_storage.insert(id);
                    if (runs_in_every_lane(m, ins) || (!stor0 && scope && uniform_read_elides_exec(*scope, ins)))
                        load_elide_exec.insert(id);
                    scan_load_fusion(blk, pos, id);
                    if (auto it = fused_group.find(id); it != fused_group.end()) {
                        for (ValueId cid : it->second)
                            if (m.insts[cid].sub != 1 && storage_slot_for(m.insts[cid]))
                                load_is_storage.insert(cid);
                    }
                    plan_class_for(blk, id, across_blocks, fused_group[id]);
                    break;
                }
                case Op::ImgStore:
                    if (!validate_store(ins))
                        return false;
                    scan_store_fusion(blk, pos, id);
                    plan_class_for(blk, id, across_blocks, fused_group[id]);
                    break;
                case Op::ImgAtomic:
                    if (!validate_atomic(ins))
                        return false;
                    if (reads_class(ins))
                        plan_class_for(blk, id, across_blocks, {});
                    break;
                case Op::ImgGetResinfo: {
                    if (!validate_resinfo(ins))
                        return false;
                    ResinfoMeta rm;
                    if (scope) {
                        rm.null_fmt_st = infer_resinfo_null_fmt(*scope, ins, ins.extra[1]);
                        rm.tmask = infer_resinfo_typ_mask(*scope, ins, ins.extra[3], o.image_meta_facts);
                    }
                    resinfo_meta[id] = rm;
                    break;
                }
                case Op::ImgSample:
                    if (!plan_sample(id))
                        return false;
                    if (reads_class(ins))
                        plan_class_for(blk, id, across_blocks, {});
                    break;
                default:
                    break;
                }
            }
            return true;
        };

        for (BlockId blk : m.rpo)
            if (!m.blocks[blk].dead && !plan_block(blk, true))
                return false;
        for (const OutlinedFn& fn : m.outlined)
            for (BlockId blk : fn.blocks)
                if (!plan_block(blk, false))
                    return false;
        return true;
    }

    // --- Emission helpers during block rewrite ---

    ValueId emit_inst(std::vector<ValueId>& out, BlockId blk, const IrInst& like, Op op, Ty ty,
                      std::initializer_list<ValueId> args, uint8_t sub = 0, uint64_t imm = 0, uint8_t nresults = 1,
                      uint32_t flags = 0, std::vector<ValueId> extra = {}) {
        const ValueId id = b.make(blk, like, op, ty, args, sub, imm, nresults);
        IrInst& n = m.insts[id];
        n.flags = flags;
        n.extra = std::move(extra);
        for (ValueId a : n.extra)
            if (a && ty != Ty::Void)
                n.scope = std::min(n.scope, m.insts[a].scope);
        out.push_back(id);
        return id;
    }

    void rewrite_inplace(std::vector<ValueId>& out, ValueId id, Op op, std::initializer_list<ValueId> args,
                         uint8_t sub = 0, uint64_t imm = 0, uint32_t flags = 0, std::vector<ValueId> extra = {}) {
        IrInst& n = m.insts[id];
        n.op = op;
        n.sub = sub;
        n.imm = imm;
        n.flags = flags;
        n.extra = std::move(extra);
        std::fill(std::begin(n.args), std::end(n.args), 0);
        size_t k = 0;
        for (ValueId a : args)
            n.args[k++] = a;
        out.push_back(id);
    }

    ValueId emit_coord(std::vector<ValueId>& out, BlockId blk, const IrInst& src, uint32_t dim, bool mip, bool a16,
                       bool zero_sample) {
        const uint32_t na = img_meta_naddr(src.imm);
        const uint64_t imm = uint64_t(dim & 7u) | (mip ? kLowImgCoordMip : 0ull) | (a16 ? kLowImgCoordA16 : 0ull) |
                             (zero_sample ? kLowImgCoordZeroSample : 0ull);
        const ValueId id = b.make(blk, src, Op::LowImgCoord, Ty::Tuple, {}, uint8_t(na), imm, 3);
        IrInst& n = m.insts[id];
        for (uint32_t k = 0; k < na && k < 4; k++) {
            n.args[k] = src.extra[k];
            n.scope = std::min(n.scope, m.insts[n.args[k]].scope);
        }
        out.push_back(id);
        return id;
    }

    // Ensures a class-is B1 predicate for `target_cls` inside the current arm (using pre-decoded `cp.given`, or
    // decoding `word1` right here).
    ValueId ensure_class_is(std::vector<ValueId>& out, BlockId blk, const IrInst& src, ValueId word1,
                            const ClassPlan& cp, uint32_t target_cls) {
        if (cp.given) {
            const IrInst& g = m.insts[cp.given];
            if (g.op == Op::LowImgClassIs && (g.imm & 3u) == target_cls)
                return cp.given;
            return emit_inst(out, blk, src, Op::ICmp, Ty::B1, {cp.given, m.c32(target_cls)}, uint8_t(CmpPred::EQ));
        }
        const ClassIsForm form = class_is_form(cp.fact, target_cls);
        if (form.kind == ClassIsForm::FullClass) {
            const ValueId cls = emit_inst(out, blk, src, Op::LowImgClass, Ty::U32, {word1});
            return emit_inst(out, blk, src, Op::ICmp, Ty::B1, {cls, m.c32(target_cls)}, uint8_t(CmpPred::EQ));
        }
        return emit_inst(out, blk, src, Op::LowImgClassIs, Ty::B1, {word1}, 0, form.imm());
    }

    // Ensures a U32 class value (0/1/2) for a 3-way switch.
    ValueId ensure_class_u32(std::vector<ValueId>& out, BlockId blk, const IrInst& src, ValueId word1,
                             const ClassPlan& cp) {
        if (cp.given && m.insts[cp.given].ty == Ty::U32)
            return cp.given;
        return emit_inst(out, blk, src, Op::LowImgClass, Ty::U32, {word1});
    }

    void lower_load_group(std::vector<ValueId>& out, BlockId blk, ValueId leader) {
        const IrInst src0 = m.insts[leader];
        const ClassPlan& cp = class_plans[leader];
        struct LoadInfo {
            ValueId id;
            IrInst src;
            uint32_t dim, dmask, na, nr, keep_flags;
            bool mip, storage, d16, a16, keep_odd, v4;
            int ndst;
            ValueId prep, index, old_last;
        };
        std::vector<LoadInfo> ops;
        auto add_op = [&](ValueId vid) {
            const IrInst s = m.insts[vid];
            LoadInfo li;
            li.id = vid;
            li.src = s;
            li.mip = s.sub == 1;
            li.dim = img_meta_dim(s.imm);
            li.dmask = img_meta_dmask(s.imm);
            li.na = img_meta_naddr(s.imm);
            li.nr = img_meta_nrsrc(s.imm);
            li.storage = load_is_storage.count(vid) != 0;
            li.d16 = (s.flags & IF_D16) != 0;
            li.a16 = (s.flags & IF_A16) != 0;
            li.keep_flags = s.flags & (IF_NonUniform | IF_Glc | IF_Dlc);
            const int ncomp = std::popcount(li.dmask);
            li.ndst = li.d16 ? (ncomp + 1) / 2 : ncomp;
            li.keep_odd = li.d16 && (ncomp & 1);
            li.v4 = !li.d16 && ncomp == 4;
            li.index = s.extra[li.na + (li.storage ? kStorageIndexWord : 0u)];
            li.old_last = li.keep_odd ? s.extra[li.na + li.nr] : 0u;
            li.prep = emit_coord(out, blk, s, li.dim, li.mip, li.a16, false);
            ops.push_back(std::move(li));
        };
        add_op(leader);
        if (auto it = fused_group.find(leader); it != fused_group.end())
            for (ValueId cid : it->second)
                add_op(cid);

        for (ValueId v : cp.ahead)
            out.push_back(v);

        const bool elide_exec = load_elide_exec.count(leader) != 0;
        const uint8_t cm = cp.cm;
        const int ncls = std::popcount(cm);
        const ValueId word1 = src0.extra[ops[0].na + 1];

        if (!elide_exec)
            emit_inst(out, blk, src0, Op::LowIf, Ty::Void, {src0.args[0]}, 1, kLowIfOneArm | kLowIfFlat);

        auto emit_typed_loads = [&](uint32_t cls, bool direct_inplace) -> std::vector<ValueId> {
            std::vector<ValueId> res(ops.size(), 0);
            for (size_t i = 0; i < ops.size(); i++) {
                const LoadInfo& li = ops[i];
                const uint64_t imm = uint64_t(li.dim & 7u) | (uint64_t(li.dmask) << kLowImgDmaskShift) |
                                     (uint64_t(cls) << kLowImgClsShift) | (li.storage ? kLowImgLoadStorage : 0ull) |
                                     (li.d16 ? kLowImgLoadD16 : 0ull) | (li.mip ? kLowImgLoadMip : 0ull);
                if (direct_inplace && !li.v4) {
                    rewrite_inplace(out, li.id, Op::LowImgLoad, {li.prep, li.index, li.old_last}, uint8_t(li.ndst), imm,
                                    li.keep_flags);
                    res[i] = li.id;
                } else {
                    const Ty ty = li.v4 ? Ty::U32x4 : Ty::Tuple;
                    const uint8_t nr = li.v4 ? 1 : li.src.nresults;
                    res[i] = emit_inst(out, blk, li.src, Op::LowImgLoad, ty, {li.prep, li.index, li.old_last},
                                       uint8_t(li.ndst), imm, nr, li.keep_flags);
                }
            }
            return res;
        };

        std::vector<ValueId> inner;
        if (ncls == 1) {
            inner = emit_typed_loads(uint32_t(std::countr_zero(cm)), elide_exec);
        } else if (ncls == 2) {
            const uint32_t lo = uint32_t(std::countr_zero(cm));
            const uint32_t hi = uint32_t(std::countr_zero(uint8_t(cm & ~(1u << lo))));
            const uint32_t test_cls = (cm & kClassSint) ? 1u : 2u;
            const uint32_t other_cls = (test_cls == lo) ? hi : lo;
            const ValueId cond = ensure_class_is(out, blk, src0, word1, cp, test_cls);
            emit_inst(out, blk, src0, Op::LowIf, Ty::Void, {cond}, 1, kLowIfFlat);
            const std::vector<ValueId> vt = emit_typed_loads(test_cls, false);
            emit_inst(out, blk, src0, Op::LowElse, Ty::Void, {});
            const std::vector<ValueId> ve = emit_typed_loads(other_cls, false);
            emit_inst(out, blk, src0, Op::LowEndIf, Ty::Void, {});
            inner.resize(ops.size());
            for (size_t i = 0; i < ops.size(); i++) {
                const LoadInfo& li = ops[i];
                if (elide_exec && !li.v4) {
                    rewrite_inplace(out, li.id, Op::LowMerge, {vt[i], ve[i]}, li.src.nresults, 0);
                    inner[i] = li.id;
                } else {
                    const Ty ty = li.v4 ? Ty::U32x4 : Ty::Tuple;
                    const uint8_t nr = li.v4 ? 1 : li.src.nresults;
                    inner[i] = emit_inst(out, blk, li.src, Op::LowMerge, ty, {vt[i], ve[i]}, li.v4 ? 0 : nr, 0, nr);
                }
            }
        } else {
            const ValueId cls = ensure_class_u32(out, blk, src0, word1, cp);
            const uint64_t sw_imm =
                kLowIfSwitch3 | (0ull << kLowIfCase0Shift) | (1ull << kLowIfCase1Shift) | (2ull << kLowIfCase2Shift);
            emit_inst(out, blk, src0, Op::LowIf, Ty::Void, {cls}, 1, sw_imm);
            const std::vector<ValueId> v0 = emit_typed_loads(0, false);
            emit_inst(out, blk, src0, Op::LowElse, Ty::Void, {});
            const std::vector<ValueId> v1 = emit_typed_loads(1, false);
            emit_inst(out, blk, src0, Op::LowElse, Ty::Void, {});
            const std::vector<ValueId> v2 = emit_typed_loads(2, false);
            emit_inst(out, blk, src0, Op::LowEndIf, Ty::Void, {});
            inner.resize(ops.size());
            for (size_t i = 0; i < ops.size(); i++) {
                const LoadInfo& li = ops[i];
                if (elide_exec && !li.v4) {
                    rewrite_inplace(out, li.id, Op::LowMerge, {v0[i], v1[i], v2[i]}, li.src.nresults, 0);
                    inner[i] = li.id;
                } else {
                    const Ty ty = li.v4 ? Ty::U32x4 : Ty::Tuple;
                    const uint8_t nr = li.v4 ? 1 : li.src.nresults;
                    inner[i] =
                        emit_inst(out, blk, li.src, Op::LowMerge, ty, {v0[i], v1[i], v2[i]}, li.v4 ? 0 : nr, 0, nr);
                }
            }
        }

        std::vector<ValueId> final_vals = inner;
        if (!elide_exec) {
            emit_inst(out, blk, src0, Op::LowEndIf, Ty::Void, {});
            for (size_t i = 0; i < ops.size(); i++) {
                const LoadInfo& li = ops[i];
                if (!li.v4) {
                    rewrite_inplace(out, li.id, Op::LowMerge, {inner[i], 0}, li.src.nresults, 0);
                    final_vals[i] = li.id;
                } else {
                    final_vals[i] = emit_inst(out, blk, li.src, Op::LowMerge, Ty::U32x4, {inner[i], 0});
                }
            }
        }
        // Unpack all U32x4 results after every LowMerge has been placed.
        for (size_t i = 0; i < ops.size(); i++) {
            if (ops[i].v4)
                rewrite_inplace(out, ops[i].id, Op::LowImgUnpack4, {final_vals[i]}, ops[i].src.nresults, 0);
        }
    }

    void lower_store_group(std::vector<ValueId>& out, BlockId blk, ValueId leader) {
        const IrInst src0 = m.insts[leader];
        const ClassPlan& cp = class_plans[leader];
        struct StoreInfo {
            ValueId id;
            IrInst src;
            uint32_t dim, dmask, na, nr, nd, keep_flags;
            ValueId prep, index;
            std::vector<ValueId> data;
        };
        std::vector<StoreInfo> ops;
        auto add_op = [&](ValueId vid) {
            const IrInst s = m.insts[vid];
            StoreInfo si;
            si.id = vid;
            si.src = s;
            si.dim = img_meta_dim(s.imm);
            si.dmask = img_meta_dmask(s.imm);
            si.na = img_meta_naddr(s.imm);
            si.nr = img_meta_nrsrc(s.imm);
            si.nd = img_meta_ndata(s.imm);
            si.keep_flags = s.flags & (IF_NonUniform | IF_Glc | IF_Dlc);
            si.index = s.extra[si.na + kStorageIndexWord];
            si.data.assign(s.extra.begin() + ptrdiff_t(si.na + si.nr),
                           s.extra.begin() + ptrdiff_t(si.na + si.nr + si.nd));
            si.prep = emit_coord(out, blk, s, si.dim, false, (s.flags & IF_A16) != 0, false);
            ops.push_back(std::move(si));
        };
        add_op(leader);
        if (auto it = fused_group.find(leader); it != fused_group.end()) {
            for (ValueId cid : it->second) {
                add_op(cid);
                m.insts[cid].flags |= IF_Dead;
            }
        }

        for (ValueId v : cp.ahead)
            out.push_back(v);

        const bool exec_all = runs_in_every_lane(m, src0);
        const bool need_exec = !exec_all || o.loop_guard_var;
        const uint8_t cm = cp.cm;
        const int ncls = std::popcount(cm);
        const ValueId word1 = src0.extra[ops[0].na + 1];

        if (need_exec)
            emit_inst(out, blk, src0, Op::LowIf, Ty::Void, {exec_all ? ValueId(0) : src0.args[0]}, 0, kLowIfExec);

        auto emit_typed_stores = [&](uint32_t cls) {
            for (const StoreInfo& si : ops) {
                const uint64_t imm = uint64_t(si.dim & 7u) | (uint64_t(si.dmask) << kLowImgDmaskShift) |
                                     (uint64_t(cls) << kLowImgClsShift);
                emit_inst(out, blk, si.src, Op::LowImgStore, Ty::Void, {si.prep, si.index}, 0, imm, 1, si.keep_flags,
                          si.data);
            }
        };

        if (ncls == 1) {
            if (!need_exec && ops.size() == 1) {
                const StoreInfo& si = ops[0];
                const uint32_t cls = uint32_t(std::countr_zero(cm));
                const uint64_t imm = uint64_t(si.dim & 7u) | (uint64_t(si.dmask) << kLowImgDmaskShift) |
                                     (uint64_t(cls) << kLowImgClsShift);
                rewrite_inplace(out, leader, Op::LowImgStore, {si.prep, si.index}, 0, imm, si.keep_flags, si.data);
                return;
            }
            emit_typed_stores(uint32_t(std::countr_zero(cm)));
        } else if (ncls == 2) {
            const uint32_t lo = uint32_t(std::countr_zero(cm));
            const uint32_t hi = uint32_t(std::countr_zero(uint8_t(cm & ~(1u << lo))));
            const uint32_t test_cls = (cm & kClassSint) ? 1u : 2u;
            const uint32_t other_cls = (test_cls == lo) ? hi : lo;
            const ValueId cond = ensure_class_is(out, blk, src0, word1, cp, test_cls);
            emit_inst(out, blk, src0, Op::LowIf, Ty::Void, {cond}, 0, kLowIfFlat);
            emit_typed_stores(test_cls);
            emit_inst(out, blk, src0, Op::LowElse, Ty::Void, {});
            emit_typed_stores(other_cls);
            if (!need_exec) {
                rewrite_inplace(out, leader, Op::LowEndIf, {});
                return;
            }
            emit_inst(out, blk, src0, Op::LowEndIf, Ty::Void, {});
        } else {
            const ValueId cls = ensure_class_u32(out, blk, src0, word1, cp);
            const uint64_t sw_imm =
                kLowIfSwitch3 | (0ull << kLowIfCase0Shift) | (1ull << kLowIfCase1Shift) | (2ull << kLowIfCase2Shift);
            emit_inst(out, blk, src0, Op::LowIf, Ty::Void, {cls}, 0, sw_imm);
            emit_typed_stores(0);
            emit_inst(out, blk, src0, Op::LowElse, Ty::Void, {});
            emit_typed_stores(1);
            emit_inst(out, blk, src0, Op::LowElse, Ty::Void, {});
            emit_typed_stores(2);
            if (!need_exec) {
                rewrite_inplace(out, leader, Op::LowEndIf, {});
                return;
            }
            emit_inst(out, blk, src0, Op::LowEndIf, Ty::Void, {});
        }
        if (need_exec) {
            rewrite_inplace(out, leader, Op::LowEndIf, {});
        } else {
            m.insts[leader].flags |= IF_Dead;
        }
    }

    void lower_atomic_op(std::vector<ValueId>& out, BlockId blk, ValueId id) {
        const IrInst src = m.insts[id];
        const uint32_t dim = img_meta_dim(src.imm), dmask = img_meta_dmask(src.imm), na = img_meta_naddr(src.imm);
        const uint32_t nr = img_meta_nrsrc(src.imm), nd = img_meta_ndata(src.imm);
        const AtomicOp aop = AtomicOp(src.sub);
        const bool is_cmp = aop == AtomicOp::CmpSwap;
        const bool wide = !is_cmp && dmask == 0x3;
        const bool rtn = src.ty == Ty::Tuple;
        const uint32_t keep_flags = src.flags & (IF_NonUniform | IF_Glc | IF_Dlc);

        const ValueId prep = emit_coord(out, blk, src, dim, false, (src.flags & IF_A16) != 0, true);
        const ValueId index = src.extra[na + (wide ? kWideIndexWord : kStorageIndexWord)];
        const ValueId val0 = src.extra[na + nr];
        const ValueId val1 = nd > 1 ? src.extra[na + nr + 1] : 0u;

        const bool need_sint = !wide && (aop == AtomicOp::Add || aop == AtomicOp::Or || is_cmp);
        const ClassPlan cp = need_sint ? class_plans[id] : ClassPlan{};
        for (ValueId v : cp.ahead)
            out.push_back(v);

        const bool exec_all = runs_in_every_lane(m, src);
        const bool need_exec = !exec_all || o.loop_guard_var;
        if (need_exec) {
            const uint64_t fl = kLowIfExec | (rtn ? (kLowIfOneArm | kLowIfFlat) : 0ull);
            emit_inst(out, blk, src, Op::LowIf, Ty::Void, {exec_all ? ValueId(0) : src.args[0]}, rtn ? 1 : 0, fl);
        }

        auto emit_one = [&](bool is_sint, bool inplace) -> ValueId {
            const uint64_t imm =
                uint64_t(dim & 7u) | (is_sint ? kLowImgAtomicSint : 0ull) | (wide ? kLowImgAtomicWide : 0ull);
            if (inplace) {
                rewrite_inplace(out, id, Op::LowImgAtomic, {prep, index, val0, val1}, src.sub, imm, keep_flags);
                return id;
            }
            return emit_inst(out, blk, src, Op::LowImgAtomic, src.ty, {prep, index, val0, val1}, src.sub, imm,
                             src.nresults, keep_flags);
        };

        ValueId inner = 0;
        const bool branch_sint = need_sint && (cp.cm & kClassSint) != 0 && cp.cm != kClassSint;
        if (!branch_sint) {
            const bool is_sint = need_sint && cp.cm == kClassSint;
            inner = emit_one(is_sint, !need_exec);
        } else {
            const ValueId word1 = src.extra[na + 1];
            const ValueId cond = ensure_class_is(out, blk, src, word1, cp, 1u);
            emit_inst(out, blk, src, Op::LowIf, Ty::Void, {cond}, rtn ? 1 : 0, kLowIfFlat);
            const ValueId vs = emit_one(true, false);
            emit_inst(out, blk, src, Op::LowElse, Ty::Void, {});
            const ValueId vu = emit_one(false, false);
            if (!need_exec && !rtn) {
                rewrite_inplace(out, id, Op::LowEndIf, {});
                return;
            }
            emit_inst(out, blk, src, Op::LowEndIf, Ty::Void, {});
            if (rtn) {
                if (!need_exec) {
                    rewrite_inplace(out, id, Op::LowMerge, {vs, vu}, src.nresults, 0);
                    return;
                }
                inner = emit_inst(out, blk, src, Op::LowMerge, Ty::Tuple, {vs, vu}, src.nresults, 0, src.nresults);
            }
        }

        if (need_exec) {
            if (rtn) {
                emit_inst(out, blk, src, Op::LowEndIf, Ty::Void, {});
                rewrite_inplace(out, id, Op::LowMerge, {inner, 0}, src.nresults, 0);
            } else {
                rewrite_inplace(out, id, Op::LowEndIf, {});
            }
        }
    }

    void lower_resinfo_op(std::vector<ValueId>& out, ValueId id) {
        const IrInst src = m.insts[id];
        const ResinfoMeta rm = resinfo_meta[id];
        const uint32_t dim = img_meta_dim(src.imm), dmask = img_meta_dmask(src.imm), nr = img_meta_nrsrc(src.imm);
        const uint32_t nf_enc = rm.null_fmt_st == 0 ? 1u : rm.null_fmt_st == 1 ? 2u : 0u;
        const uint64_t imm = uint64_t(dim & 7u) | (uint64_t(dmask) << kLowImgDmaskShift) |
                             (uint64_t(nf_enc) << kLowImgResNullShift) | (uint64_t(rm.tmask) << kLowImgResTmaskShift);
        std::vector<ValueId> ex;
        ex.reserve(2 + src.extra.size() - nr);
        ex.push_back(src.extra[4]);
        ex.push_back(src.extra[5]);
        for (size_t k = nr; k < src.extra.size(); k++)
            ex.push_back(src.extra[k]);
        rewrite_inplace(out, id, Op::LowImgResinfo, {src.args[1], src.extra[1], src.extra[2], src.extra[3]}, 0, imm, 0,
                        std::move(ex));
    }

    ValueId emit_cube_is_array(std::vector<ValueId>& out, BlockId blk, const IrInst& src, ValueId w4) {
        const ValueId last = emit_inst(out, blk, src, Op::IAnd, Ty::U32, {w4, m.c32(0x1fff)});
        const ValueId shr = emit_inst(out, blk, src, Op::ILShr, Ty::U32, {w4, m.c32(16)});
        const ValueId base = emit_inst(out, blk, src, Op::IAnd, Ty::U32, {shr, m.c32(0x1fff)});
        const ValueId base5 = emit_inst(out, blk, src, Op::IAdd, Ty::U32, {base, m.c32(5)});
        return emit_inst(out, blk, src, Op::ICmp, Ty::B1, {last, base5}, uint8_t(CmpPred::GT));
    }

    void lower_sample_op(std::vector<ValueId>& out, BlockId blk, ValueId id) {
        const IrInst src = m.insts[id];
        const SampleSpec sp = sample_spec(ImgSampleKind(src.sub));
        const SampleMeta sm = sample_meta[id];
        const uint32_t dim = img_meta_dim(src.imm), dmask = img_meta_dmask(src.imm), na = img_meta_naddr(src.imm);
        const uint32_t nr = img_meta_nrsrc(src.imm);
        const bool a16 = (src.flags & IF_A16) != 0, d16 = (src.flags & IF_D16) != 0;
        const uint32_t keep_flags = src.flags & IF_NonUniform;
        const int nchan = sp.gather ? 4 : std::popcount(dmask);
        const bool keep_odd = d16 && (nchan & 1);
        const ValueId index = src.extra[na];
        const ValueId word1 = src.extra[na + 1];
        const ValueId word4 = src.extra[na + 4];
        const ValueId old_last = keep_odd ? src.extra[na + nr + 4] : 0u;

        // 1. Sampler index (before exec branch, matching W::lower_sample).
        const auto& splan = m.low_samplers[sm.sampler_plan_idx];
        const bool pure_lit = !splan.loaded && splan.literals.size() == 1;
        std::vector<ValueId> s_ex;
        if (splan.loaded && !runs_in_every_lane(m, src))
            s_ex.push_back(src.args[0]);
        const ValueId sidx = pure_lit ? emit_inst(out, blk, src, Op::LowImgSampler, Ty::U32, {}, 0, sm.sampler_plan_idx)
                                      : emit_inst(out, blk, src, Op::LowImgSampler, Ty::U32,
                                                  {src.extra[na + nr], src.extra[na + nr + 1], src.extra[na + nr + 2],
                                                   src.extra[na + nr + 3]},
                                                  0, sm.sampler_plan_idx, 1, 0, std::move(s_ex));

        // 2. Sample operand & quad_grads preparation (before exec branch).
        std::vector<ValueId> addr_ex(src.extra.begin(), src.extra.begin() + ptrdiff_t(na));
        const uint64_t prep_imm =
            uint64_t(dim & 7u) | (a16 ? kLowImgPrepA16 : 0ull) | (sm.qd_imp ? kLowImgPrepQdImp : 0ull);
        const ValueId prep =
            emit_inst(out, blk, src, Op::LowImgSamplePrep, Ty::Tuple, {}, src.sub, prep_imm, 1, 0, std::move(addr_ex));

        // 3. Shared/pre-branch class decode for gathers.
        const ClassPlan cp = sp.gather ? class_plans[id] : ClassPlan{};
        for (ValueId v : cp.ahead)
            out.push_back(v);

        // 4. Optional QuadAny / exec branch.
        if (sm.need_branch) {
            const ValueId cond =
                sm.use_quad_any ? emit_inst(out, blk, src, Op::LowImgQuadAny, Ty::B1, {src.args[0]}) : src.args[0];
            emit_inst(out, blk, src, Op::LowIf, Ty::Void, {cond}, 1, kLowIfOneArm | kLowIfFlat);
        }

        const bool is_cube = dim == 3;
        if (!sp.gather) {
            // Native implicit-LOD samples execute all 4 quad lanes together (under QuadAny / launch exec) so hardware
            // quad derivatives see helper-lane UVs. When the descriptor is not proven quad-uniform and exec is not
            // all-lanes-active, inactive helper lanes (exec == false) can hold uninitialized/reused VGPR bits (e.g.
            // floats from prior math) in `index` / `sidx` / cube `word4`, indexing out of bounds into the descriptor
            // heap (including the driver reserved range). Propagate an active lane's value across the 2x2 quad (0 if no
            // lane is active) inside the quad-uniform region so every helper lane reads a valid live descriptor.
            ValueId eff_index = index;
            ValueId eff_sidx = sidx;
            ValueId eff_word4 = word4;
            if (sm.native_imp && !runs_in_every_lane(m, src) && (src.flags & IF_NonUniform) &&
                !(src.flags & IF_QuadUniformDesc)) {
                eff_index = emit_inst(out, blk, src, Op::LowImgQuadActive, Ty::U32, {src.args[0], index});
                if (!pure_lit)
                    eff_sidx = emit_inst(out, blk, src, Op::LowImgQuadActive, Ty::U32, {src.args[0], sidx});
                if (is_cube && sm.static_cube_arr == -1)
                    eff_word4 = emit_inst(out, blk, src, Op::LowImgQuadActive, Ty::U32, {src.args[0], word4});
            }
            std::vector<ValueId> lod_ex;
            if (sm.qd_imp && sp.get_lod)
                lod_ex = {src.extra[na + nr + 1], src.extra[na + nr + 2]};
            auto emit_samp = [&](bool arrayed, bool inplace) -> ValueId {
                const uint64_t imm = uint64_t(dim & 7u) | (uint64_t(dmask) << kLowImgDmaskShift) |
                                     (arrayed ? kLowImgSampleArrayed : 0ull) | (d16 ? kLowImgSampleD16 : 0ull) |
                                     (sm.native_imp ? kLowImgSampleNativeImp : 0ull) |
                                     (sm.qd_imp ? kLowImgSampleQdImp : 0ull) |
                                     (uint64_t(uint8_t(int8_t(sm.const_off[0]))) << kLowImgSampleOffXShift) |
                                     (uint64_t(uint8_t(int8_t(sm.const_off[1]))) << kLowImgSampleOffYShift) |
                                     (uint64_t(uint8_t(int8_t(sm.const_off[2]))) << kLowImgSampleOffZShift);
                if (inplace) {
                    rewrite_inplace(out, id, Op::LowImgSample, {prep, eff_index, eff_sidx, old_last}, src.sub, imm,
                                    keep_flags, lod_ex);
                    return id;
                }
                return emit_inst(out, blk, src, Op::LowImgSample, Ty::Tuple, {prep, eff_index, eff_sidx, old_last},
                                 src.sub, imm, src.nresults, keep_flags, lod_ex);
            };
            ValueId inner = 0;
            if (is_cube && sm.static_cube_arr == -1) {
                const ValueId carr = emit_cube_is_array(out, blk, src, eff_word4);
                emit_inst(out, blk, src, Op::LowIf, Ty::Void, {carr}, 1, kLowIfFlat);
                const ValueId va = emit_samp(true, false);
                emit_inst(out, blk, src, Op::LowElse, Ty::Void, {});
                const ValueId vp = emit_samp(false, false);
                emit_inst(out, blk, src, Op::LowEndIf, Ty::Void, {});
                if (!sm.need_branch) {
                    rewrite_inplace(out, id, Op::LowMerge, {va, vp}, src.nresults, 0);
                    return;
                }
                inner = emit_inst(out, blk, src, Op::LowMerge, Ty::Tuple, {va, vp}, src.nresults, 0, src.nresults);
            } else {
                inner = emit_samp(is_cube && sm.static_cube_arr == 1, !sm.need_branch);
            }
            if (sm.need_branch) {
                emit_inst(out, blk, src, Op::LowEndIf, Ty::Void, {});
                rewrite_inplace(out, id, Op::LowMerge, {inner, 0}, src.nresults, 0);
            }
            return;
        }

        // Gather path (class-dispatched).
        const bool v4 = !sp.l && !d16;
        const Ty rty = v4 ? Ty::U32x4 : Ty::Tuple;
        const uint8_t rnr = v4 ? 1 : src.nresults;
        const ValueId samp_w0 = sp.l ? src.extra[na + nr] : 0u;
        const uint8_t cm = cp.cm;
        const int ncls = std::popcount(cm);

        // Precompute in-branch class decode once before any cube-array split so both arms share it.
        ValueId cls_u32 = 0, cls_cond = 0;
        uint32_t two_true_cls = 0, two_false_cls = 0;
        if (ncls == 2) {
            const uint32_t lo = uint32_t(std::countr_zero(cm));
            const uint32_t hi = uint32_t(std::countr_zero(uint8_t(cm & ~(1u << lo))));
            two_true_cls = (cm & kClassSint) ? 1u : 2u;
            two_false_cls = (two_true_cls == lo) ? hi : lo;
            cls_cond = ensure_class_is(out, blk, src, word1, cp, two_true_cls);
        } else if (ncls == 3) {
            cls_u32 = ensure_class_u32(out, blk, src, word1, cp);
        }

        auto emit_gather_typed = [&](uint32_t cls, bool arrayed, bool inplace) -> ValueId {
            const uint64_t imm = uint64_t(dim & 7u) | (uint64_t(dmask) << kLowImgDmaskShift) |
                                 (uint64_t(cls) << kLowImgClsShift) | (arrayed ? kLowImgGatherArrayed : 0ull) |
                                 (d16 ? kLowImgGatherD16 : 0ull);
            if (inplace && !v4) {
                rewrite_inplace(out, id, Op::LowImgGather, {prep, index, sidx, samp_w0}, src.sub, imm, keep_flags);
                return id;
            }
            return emit_inst(out, blk, src, Op::LowImgGather, rty, {prep, index, sidx, samp_w0}, src.sub, imm, rnr,
                             keep_flags);
        };

        auto emit_gather_cls = [&](bool arrayed, bool inplace) -> ValueId {
            if (ncls == 1)
                return emit_gather_typed(uint32_t(std::countr_zero(cm)), arrayed, inplace);
            if (ncls == 2) {
                emit_inst(out, blk, src, Op::LowIf, Ty::Void, {cls_cond}, 1, kLowIfFlat);
                const ValueId vt = emit_gather_typed(two_true_cls, arrayed, false);
                emit_inst(out, blk, src, Op::LowElse, Ty::Void, {});
                const ValueId ve = emit_gather_typed(two_false_cls, arrayed, false);
                emit_inst(out, blk, src, Op::LowEndIf, Ty::Void, {});
                if (inplace && !v4) {
                    rewrite_inplace(out, id, Op::LowMerge, {vt, ve}, src.nresults, 0);
                    return id;
                }
                return emit_inst(out, blk, src, Op::LowMerge, rty, {vt, ve}, v4 ? 0 : rnr, 0, rnr);
            }
            const uint64_t sw_imm =
                kLowIfSwitch3 | (0ull << kLowIfCase0Shift) | (1ull << kLowIfCase1Shift) | (2ull << kLowIfCase2Shift);
            emit_inst(out, blk, src, Op::LowIf, Ty::Void, {cls_u32}, 1, sw_imm);
            const ValueId v0 = emit_gather_typed(0, arrayed, false);
            emit_inst(out, blk, src, Op::LowElse, Ty::Void, {});
            const ValueId v1 = emit_gather_typed(1, arrayed, false);
            emit_inst(out, blk, src, Op::LowElse, Ty::Void, {});
            const ValueId v2 = emit_gather_typed(2, arrayed, false);
            emit_inst(out, blk, src, Op::LowEndIf, Ty::Void, {});
            if (inplace && !v4) {
                rewrite_inplace(out, id, Op::LowMerge, {v0, v1, v2}, src.nresults, 0);
                return id;
            }
            return emit_inst(out, blk, src, Op::LowMerge, rty, {v0, v1, v2}, v4 ? 0 : rnr, 0, rnr);
        };

        ValueId inner = 0;
        if (is_cube && sm.static_cube_arr == -1) {
            const ValueId carr = emit_cube_is_array(out, blk, src, word4);
            emit_inst(out, blk, src, Op::LowIf, Ty::Void, {carr}, 1, kLowIfFlat);
            const ValueId va = emit_gather_cls(true, false);
            emit_inst(out, blk, src, Op::LowElse, Ty::Void, {});
            const ValueId vp = emit_gather_cls(false, false);
            emit_inst(out, blk, src, Op::LowEndIf, Ty::Void, {});
            if (!sm.need_branch && !v4) {
                rewrite_inplace(out, id, Op::LowMerge, {va, vp}, src.nresults, 0);
                return;
            }
            inner = emit_inst(out, blk, src, Op::LowMerge, rty, {va, vp}, v4 ? 0 : rnr, 0, rnr);
        } else {
            inner = emit_gather_cls(is_cube && sm.static_cube_arr == 1, !sm.need_branch);
        }

        ValueId final_val = inner;
        if (sm.need_branch) {
            emit_inst(out, blk, src, Op::LowEndIf, Ty::Void, {});
            if (!v4) {
                rewrite_inplace(out, id, Op::LowMerge, {inner, 0}, src.nresults, 0);
                return;
            }
            final_val = emit_inst(out, blk, src, Op::LowMerge, Ty::U32x4, {inner, 0});
        }
        if (v4)
            rewrite_inplace(out, id, Op::LowImgUnpack4, {final_val}, src.nresults, 0);
    }

    bool rewrite() {
        for (BlockId blk = 0; blk < m.blocks.size(); blk++) {
            auto& body = m.blocks[blk].body;
            const bool any = std::any_of(body.begin(), body.end(), [&](ValueId id) {
                return !(m.insts[id].flags & IF_Dead) && is_img_access(m.insts[id]);
            });
            if (!any)
                continue;
            const std::vector<ValueId> old = std::move(body);
            body.clear();
            body.reserve(old.size() + 32);
            for (ValueId id : old) {
                if (fused_secondary.count(id))
                    continue;
                if ((m.insts[id].flags & IF_Dead) || !is_img_access(m.insts[id])) {
                    body.push_back(id);
                    continue;
                }
                switch (m.insts[id].op) {
                case Op::ImgLoad:
                    lower_load_group(body, blk, id);
                    break;
                case Op::ImgStore:
                    lower_store_group(body, blk, id);
                    break;
                case Op::ImgAtomic:
                    lower_atomic_op(body, blk, id);
                    break;
                case Op::ImgGetResinfo:
                    lower_resinfo_op(body, id);
                    break;
                case Op::ImgSample:
                    lower_sample_op(body, blk, id);
                    break;
                default:
                    body.push_back(id);
                    break;
                }
            }
        }
        if (!at_head.empty())
            b.prepend(m.rpo[0], at_head);
        return true;
    }
};

} // namespace

bool lower_img_wanted(const IrModule& m) {
    for (const IrBlock& blk : m.blocks)
        for (ValueId id : blk.body)
            if (!(m.insts[id].flags & IF_Dead) && is_img_access(m.insts[id]))
                return true;
    return false;
}

bool lower_img(IrModule& m, const LowerOptions& opts, Refusal& ref) {
    ImgPlan p{m, opts, ref, {}};
    if (opts.cfg)
        p.scope.emplace(m, *opts.cfg, opts.independent_lanes, m.stage == Stage::pixel, opts.lockstep_lanes,
                        opts.image_class_facts);
    p.plan_classes();
    {
        const ImageQueryScope image_queries; // m and its graphs stand still while plan_body() reads them
        if (!p.plan_body())
            return false;
    }
    if (!p.rewrite())
        return false;
    m.low_families |= Low_Img;
    return true;
}

} // namespace xlat::ir
