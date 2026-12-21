// Shared image descriptor identity, direct-root image slot recipes, LowImgClassIs helper, and SW BVH dispatch.
// All High image ops (ImgSample, ImgLoad, ImgStore, ImgGetResinfo, ImgAtomic) are lowered through Low_Img
// (lower_img.cpp + spv_serialize_img.cpp) and loudly refused if they reach emit_image_op.
#include "spv_image_internal.h"

namespace xlat::ir {

namespace image {

// --- U9: loads, stores, size queries, atomics ----------------------------------------------------------------------

// Which descriptor a T# word is: a word of a scalar load at a constant offset is its slot's (the address registers
// and the byte offset of the word), any other word only itself.
struct WordKey {
    ValueId lo = 0, hi = 0;
    uint32_t off = 0;
    bool operator==(const WordKey& o) const { return lo == o.lo && hi == o.hi && off == o.off; }
};

WordKey word_key(const IrModule& ir, ValueId v) {
    while (ir.insts[v].op == Op::Copy)
        v = ir.insts[v].args[0];
    const IrInst& d = ir.insts[v];
    uint32_t off = 0;
    // the scalar load the word came from, as it was lifted
    if (const IrInst& l = ir.as_lifted(d.args[0]);
        d.op == Op::Extract && l.op == Op::SLoad && const_u32(ir, l.args[2], off))
        return {l.args[0], l.args[1], off + 4u * d.sub};
    return {v, 0, ~0u};
}

bool runs_in_every_lane(const IrModule& ir, const IrInst& access) {
    bool all = false;
    return !access.args[0] || (ir.is_const_bool(access.args[0], all) && all) ||
           is_native_pixel_wqm_entry_b1(ir, access.args[0]);
}

bool same_descriptor(const IrModule& ir, const IrInst& a, const IrInst& b) {
    const uint32_t ra = img_meta_naddr(a.imm), rb = img_meta_naddr(b.imm);
    const uint32_t n = std::min(img_meta_nrsrc(a.imm), img_meta_nrsrc(b.imm));
    if (n == 0)
        return false;
    for (uint32_t k = 0; k < n; k++)
        if (!(word_key(ir, a.extra[ra + k]) == word_key(ir, b.extra[rb + k])))
            return false;
    return true;
}

std::vector<DirectRootImageSlot> discover_direct_root_image_slots(const IrModule& ir) {
    std::vector<DirectRootImageSlot> slots;
    std::unordered_map<uint32_t, size_t> slot_index;
    const bool origins_ran = (ir.passes_run & Pass_Origins) != 0;

    auto scan_block = [&](BlockId b) {
        if (b >= ir.blocks.size())
            return;
        for (ValueId id : ir.blocks[b].body) {
            if (!id || id >= ir.insts.size())
                continue;
            const IrInst& ins = ir.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            const bool uses_cls = picks_type_by_class(ins);
            bool storage = false;
            if (ins.op == Op::ImgLoad) {
                if (ins.sub != 1) {
                    storage = (ins.flags & (IF_Glc | IF_Dlc | IF_StorageSlot)) != 0;
                    if (!storage && !origins_ran) {
                        for (const IrInst& o : ir.insts) {
                            if ((o.op == Op::ImgStore || o.op == Op::ImgAtomic) && !(o.flags & IF_Dead) &&
                                same_descriptor(ir, ins, o)) {
                                storage = true;
                                break;
                            }
                        }
                    }
                }
            } else if (ins.op == Op::ImgStore || ins.op == Op::ImgAtomic) {
                storage = true;
            }
            if (!uses_cls)
                continue;
            const uint32_t na = img_meta_naddr(ins.imm);
            const uint32_t nr = img_meta_nrsrc(ins.imm);
            if (nr < 2 || ins.extra.size() < na + 2)
                continue;
            const ValueId w1 = strip_word_wrappers(ir, ins.extra[na + 1]);
            const mem::RootWord rw = mem::extract_root_word(ir, w1);
            if (rw.kind != mem::RootWord::Ubo || rw.blk >= 3u || !rw.root_arg || rw.val > 0xffffu)
                continue;
            uint16_t dw = RootImageClassFact::kAnyRootDword;
            const bool valid_origin = extract_unique_root_dword(ir, rw, dw) &&
                                      slot_has_unique_root_dword_origin(ir, uint8_t(rw.blk), uint16_t(rw.val), dw);
            const uint32_t key = (rw.blk << 16) | rw.val;
            auto [it, inserted] = slot_index.emplace(key, slots.size());
            if (inserted) {
                DirectRootImageSlot entry;
                entry.root_table = uint8_t(rw.blk);
                entry.byte_offset = uint16_t(rw.val);
                entry.root_dword = valid_origin ? dw : RootImageClassFact::kAnyRootDword;
                entry.unique_origin = valid_origin;
                slots.push_back(entry);
            } else if (!valid_origin || !slots[it->second].unique_origin || slots[it->second].root_dword != dw) {
                slots[it->second].unique_origin = false;
            }
            DirectRootImageSlot& slot = slots[it->second];
            slot.flags |= storage ? kDirectSlotStorage : kDirectSlotSampled;
            if (slot.use_count < 0xffffu)
                slot.use_count++;
        }
    };

    for (BlockId b : ir.rpo)
        if (b < ir.blocks.size() && !ir.blocks[b].dead)
            scan_block(b);
    for (const OutlinedFn& fn : ir.outlined)
        for (BlockId b : fn.blocks)
            scan_block(b);

    std::sort(slots.begin(), slots.end(), [](const DirectRootImageSlot& a, const DirectRootImageSlot& b) {
        if (a.root_table != b.root_table)
            return a.root_table < b.root_table;
        return a.byte_offset < b.byte_offset;
    });
    return slots;
}

std::vector<ImageClassSlotRecipe> build_image_class_slot_recipes(const IrModule& ir,
                                                                 std::span<const RootImageClassFact> active_facts) {
    std::vector<ImageClassSlotRecipe> recipes;
    if (ir.compute_shell)
        return recipes;
    std::unordered_map<uint32_t, size_t> slot_index;
    const bool origins_ran = (ir.passes_run & Pass_Origins) != 0;

    auto record_leaf = [&](ValueId leaf, bool storage) {
        const mem::RootWord rw = mem::extract_root_word(ir, leaf);
        if (rw.kind != mem::RootWord::Ubo || rw.blk >= 3u || rw.val > 0xffffu)
            return;
        uint16_t dw = RootImageClassFact::kAnyRootDword;
        const bool valid_origin = extract_unique_root_dword(ir, rw, dw) &&
                                  slot_has_unique_root_dword_origin(ir, uint8_t(rw.blk), uint16_t(rw.val), dw);
        const uint32_t key = (rw.blk << 16) | rw.val;
        auto [it, inserted] = slot_index.emplace(key, recipes.size());
        if (inserted) {
            ImageClassSlotRecipe r;
            r.stage = ir.stage;
            r.root_table = uint8_t(rw.blk);
            r.word1_byte_offset = uint16_t(rw.val);
            r.root_dword_origin = valid_origin ? dw : RootImageClassFact::kAnyRootDword;
            r.unique_origin = valid_origin;
            r.rule_version = uint16_t(kImageClassSpecRuleVersion);
            recipes.push_back(r);
        } else if (!valid_origin || !recipes[it->second].unique_origin || recipes[it->second].root_dword_origin != dw) {
            recipes[it->second].unique_origin = false;
            recipes[it->second].root_dword_origin = RootImageClassFact::kAnyRootDword;
        }
        ImageClassSlotRecipe& r = recipes[it->second];
        r.access_flags |= storage ? kDirectSlotStorage : kDirectSlotSampled;
        if (r.use_count < 0xffffu)
            r.use_count++;
    };

    auto collect_word1_leaves = [&](ValueId root_v, bool storage) {
        std::vector<ValueId> work{root_v};
        std::vector<ValueId> seen;
        while (!work.empty() && seen.size() < 64u) {
            const ValueId v = strip_word_wrappers(ir, work.back());
            work.pop_back();
            if (!v || v >= ir.insts.size() || std::find(seen.begin(), seen.end(), v) != seen.end())
                continue;
            seen.push_back(v);
            const IrInst& d = ir.insts[v];
            if (d.op == Op::Extract) {
                record_leaf(v, storage);
            } else if (d.op == Op::Select || d.op == Op::LaneSelect) {
                work.push_back(d.args[1]);
                work.push_back(d.args[2]);
            } else if (d.op == Op::Phi) {
                for (size_t k = 0; k + 1 < d.extra.size(); k += 2)
                    work.push_back(d.extra[k]);
            } else if (d.op == Op::IAnd || d.op == Op::IOr || d.op == Op::IXor || d.op == Op::IAdd ||
                       d.op == Op::ISub || d.op == Op::IBitset0 || d.op == Op::IBitset1) {
                work.push_back(d.args[0]);
                work.push_back(d.args[1]);
            } else if (d.op == Op::IBfi) {
                work.push_back(d.args[1]);
                work.push_back(d.args[2]);
            } else if (d.op == Op::Param) {
                int fn_idx = -1;
                for (size_t i = 0; i < ir.outlined.size(); ++i) {
                    const auto& bs = ir.outlined[i].blocks;
                    if (std::find(bs.begin(), bs.end(), d.block) != bs.end()) {
                        fn_idx = int(i);
                        break;
                    }
                }
                if (fn_idx >= 0) {
                    const uint32_t pidx = uint32_t(d.imm);
                    auto scan_calls = [&](BlockId cb) {
                        if (cb >= ir.blocks.size())
                            return;
                        for (ValueId cid : ir.blocks[cb].body) {
                            const IrInst& c = ir.insts[cid];
                            if (!(c.flags & IF_Dead) && c.op == Op::Call && int(c.imm) == fn_idx &&
                                pidx < c.extra.size())
                                work.push_back(c.extra[pidx]);
                        }
                    };
                    for (BlockId cb : ir.rpo)
                        if (cb < ir.blocks.size() && !ir.blocks[cb].dead)
                            scan_calls(cb);
                    for (const OutlinedFn& fn : ir.outlined)
                        for (BlockId cb : fn.blocks)
                            scan_calls(cb);
                }
            }
        }
    };

    auto scan_block = [&](BlockId b) {
        if (b >= ir.blocks.size())
            return;
        for (ValueId id : ir.blocks[b].body) {
            if (!id || id >= ir.insts.size())
                continue;
            const IrInst& ins = ir.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            const bool uses_cls = picks_type_by_class(ins);
            bool storage = false;
            if (ins.op == Op::ImgLoad) {
                if (ins.sub != 1) {
                    storage = (ins.flags & (IF_Glc | IF_Dlc | IF_StorageSlot)) != 0;
                    if (!storage && !origins_ran) {
                        for (const IrInst& o : ir.insts) {
                            if ((o.op == Op::ImgStore || o.op == Op::ImgAtomic) && !(o.flags & IF_Dead) &&
                                same_descriptor(ir, ins, o)) {
                                storage = true;
                                break;
                            }
                        }
                    }
                }
            } else if (ins.op == Op::ImgStore || ins.op == Op::ImgAtomic) {
                storage = true;
            }
            if (!uses_cls)
                continue;
            const uint32_t na = img_meta_naddr(ins.imm);
            const uint32_t nr = img_meta_nrsrc(ins.imm);
            if (nr < 2 || ins.extra.size() < na + 2)
                continue;
            collect_word1_leaves(ins.extra[na + 1], storage);
        }
    };

    for (BlockId b : ir.rpo)
        if (b < ir.blocks.size() && !ir.blocks[b].dead)
            scan_block(b);
    for (const OutlinedFn& fn : ir.outlined)
        for (BlockId b : fn.blocks)
            scan_block(b);

    for (ImageClassSlotRecipe& r : recipes) {
        if (r.unique_origin)
            r.applied_class_mask =
                lookup_root_image_class_mask(active_facts, r.root_table, r.word1_byte_offset, r.root_dword_origin);
        else
            r.applied_class_mask = kClassAll;
    }

    std::sort(recipes.begin(), recipes.end(), [](const ImageClassSlotRecipe& a, const ImageClassSlotRecipe& b) {
        if (a.root_table != b.root_table)
            return a.root_table < b.root_table;
        return a.word1_byte_offset < b.word1_byte_offset;
    });
    return recipes;
}

void publish_image_class_slot_recipes(SpvEmitCtx& ctx) {
    std::vector<RootImageClassFact> scratch;
    const std::span<const RootImageClassFact> active = active_root_image_classes(ctx, scratch);
    ctx.desc.image_class_slots = build_image_class_slot_recipes(*ctx.program, active);
}

std::vector<ImageMetaSlotRecipe> build_image_meta_slot_recipes(const IrModule& ir,
                                                               std::span<const RootImageMetaFact> active_facts) {
    std::vector<ImageMetaSlotRecipe> recipes;
    if (ir.compute_shell)
        return recipes;

    auto record_leaf = [&](ValueId leaf, uint32_t word_delta, uint8_t field_bit) {
        const mem::RootWord rw = mem::extract_root_word(ir, leaf);
        if (rw.kind != mem::RootWord::Ubo || rw.blk >= 3u || rw.val > 0xffffu || rw.val < word_delta)
            return;
        const uint32_t slot_off = rw.val - word_delta;
        if ((slot_off & 3u) != 0u || slot_off + 32u > 0x10000u)
            return;
        uint16_t dw = RootImageMetaFact::kAnyRootDword;
        const bool valid_origin = extract_unique_root_dword(ir, rw, dw) &&
                                  slot_has_unique_root_dword_origin(ir, uint8_t(rw.blk), uint16_t(rw.val), dw);
        size_t idx = recipes.size();
        for (size_t i = 0; i < recipes.size(); i++) {
            if (recipes[i].root_table == uint8_t(rw.blk) && recipes[i].byte_offset == uint16_t(slot_off)) {
                idx = i;
                break;
            }
        }
        if (idx == recipes.size()) {
            ImageMetaSlotRecipe r;
            r.stage = ir.stage;
            r.root_table = uint8_t(rw.blk);
            r.byte_offset = uint16_t(slot_off);
            r.root_dword_origin = valid_origin ? dw : RootImageMetaFact::kAnyRootDword;
            r.unique_origin = valid_origin;
            r.rule_version = uint16_t(kImageMetaSpecRuleVersion);
            recipes.push_back(r);
        } else if (!valid_origin || !recipes[idx].unique_origin || recipes[idx].root_dword_origin != dw) {
            recipes[idx].unique_origin = false;
            recipes[idx].root_dword_origin = RootImageMetaFact::kAnyRootDword;
        }
        ImageMetaSlotRecipe& r = recipes[idx];
        r.used_fields_mask |= field_bit;
        if (r.use_count < 0xffffu)
            r.use_count++;
    };

    auto collect_word_leaves = [&](ValueId root_v, uint32_t word_delta, uint8_t field_bit) {
        std::vector<ValueId> work{root_v}, seen;
        while (!work.empty() && seen.size() < 64u) {
            const ValueId v = strip_word_wrappers(ir, work.back());
            work.pop_back();
            if (!v || v >= ir.insts.size() || std::find(seen.begin(), seen.end(), v) != seen.end())
                continue;
            seen.push_back(v);
            const IrInst& d = ir.insts[v];
            if (d.op == Op::Extract) {
                record_leaf(v, word_delta, field_bit);
            } else if (d.op == Op::Select || d.op == Op::LaneSelect) {
                work.push_back(d.args[1]);
                work.push_back(d.args[2]);
            } else if (d.op == Op::Phi) {
                for (size_t k = 0; k + 1 < d.extra.size(); k += 2)
                    work.push_back(d.extra[k]);
            } else if (d.op == Op::Param) {
                int fn_idx = -1;
                for (size_t i = 0; i < ir.outlined.size(); ++i) {
                    const auto& bs = ir.outlined[i].blocks;
                    if (std::find(bs.begin(), bs.end(), d.block) != bs.end()) {
                        fn_idx = int(i);
                        break;
                    }
                }
                if (fn_idx >= 0) {
                    const uint32_t pidx = uint32_t(d.imm);
                    auto scan_calls = [&](BlockId cb) {
                        if (cb >= ir.blocks.size())
                            return;
                        for (ValueId cid : ir.blocks[cb].body) {
                            const IrInst& c = ir.insts[cid];
                            if (!(c.flags & IF_Dead) && c.op == Op::Call && int(c.imm) == fn_idx &&
                                pidx < c.extra.size())
                                work.push_back(c.extra[pidx]);
                        }
                    };
                    for (BlockId cb : ir.rpo)
                        if (cb < ir.blocks.size() && !ir.blocks[cb].dead)
                            scan_calls(cb);
                    for (const OutlinedFn& fn : ir.outlined)
                        for (BlockId cb : fn.blocks)
                            scan_calls(cb);
                }
            }
        }
    };

    auto scan_block = [&](BlockId b) {
        if (b >= ir.blocks.size())
            return;
        for (ValueId id : ir.blocks[b].body) {
            if (!id || id >= ir.insts.size())
                continue;
            const IrInst& ins = ir.insts[id];
            if (ins.flags & IF_Dead)
                continue;
            if (ins.op == Op::ImgSample && img_meta_dim(ins.imm) == 3u) {
                const uint32_t na = img_meta_naddr(ins.imm), nr = img_meta_nrsrc(ins.imm);
                if (nr >= 5u && ins.extra.size() >= na + 5u)
                    collect_word_leaves(ins.extra[na + 4u], 16u, kImgMetaCubeArray);
            } else if (ins.op == Op::ImgGetResinfo) {
                const uint32_t nr = img_meta_nrsrc(ins.imm);
                if (nr >= 4u && ins.extra.size() >= 4u)
                    collect_word_leaves(ins.extra[3u], 12u, kImgMetaDescType);
            }
        }
    };

    for (BlockId b : ir.rpo)
        if (b < ir.blocks.size() && !ir.blocks[b].dead)
            scan_block(b);
    for (const OutlinedFn& fn : ir.outlined)
        for (BlockId b : fn.blocks)
            scan_block(b);

    for (ImageMetaSlotRecipe& r : recipes) {
        if (r.unique_origin && !active_facts.empty()) {
            const RootImageMetaFact f =
                lookup_root_image_meta(active_facts, r.root_table, r.byte_offset, r.root_dword_origin);
            r.applied_fields_mask = uint8_t(f.field_mask & r.used_fields_mask);
            r.applied_is_cube_array = (r.applied_fields_mask & kImgMetaCubeArray) ? f.is_cube_array : false;
            r.applied_desc_type = (r.applied_fields_mask & kImgMetaDescType) ? f.desc_type : 0u;
        } else {
            r.applied_fields_mask = 0u;
            r.applied_is_cube_array = false;
            r.applied_desc_type = 0u;
        }
    }

    std::sort(recipes.begin(), recipes.end(), [](const ImageMetaSlotRecipe& a, const ImageMetaSlotRecipe& b) {
        if (a.root_table != b.root_table)
            return a.root_table < b.root_table;
        return a.byte_offset < b.byte_offset;
    });
    return recipes;
}

void publish_image_meta_slot_recipes(SpvEmitCtx& ctx) {
    std::vector<RootImageMetaFact> scratch;
    const std::span<const RootImageMetaFact> active = active_root_image_meta(ctx, scratch);
    ctx.desc.image_meta_slots = build_image_meta_slot_recipes(*ctx.program, active);
}

} // namespace image

uint32_t emit_img_class_is(SpvEmitCtx& ctx, const IrInst& ins) {
    const IrInst none; // no access: the encoder alone
    image::W w(ctx, none, false);
    return w.emit_class_is(ctx.val(ins.args[0]), image::ClassIsForm::of_imm(ins.imm));
}

bool emit_image_op(SpvEmitCtx& ctx, ValueId id, const IrInst& ins) {
    switch (ins.op) {
    case Op::BvhIntersect: {
        image::W w(ctx, ins);
        return w.lower_bvh(id);
    }
    case Op::ImgSample:
    case Op::ImgLoad:
    case Op::ImgStore:
    case Op::ImgGetResinfo:
    case Op::ImgAtomic:
        return ctx.fail(Reason::unsupported_construct, ins,
                        "High image op reached emitter (legacy spv_image writer deleted; must lower via Low_Img)");
    default:
        return ctx.unimplemented(ins);
    }
}

} // namespace xlat::ir
