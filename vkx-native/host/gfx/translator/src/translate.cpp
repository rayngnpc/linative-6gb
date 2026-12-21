// The library's entry: container, decode, graph, structure, refusals; emission follows in build step 1.
#include "cfg.h"
#include "container.h"
#include "emit.h"
#include "emit/loop_bound.h"
#include "ir/ir_lift.h"
#include "ir/override_inspect.h"
#include "ir/pass.h"
#include "ir/spv_emit.h"
#include "ir/spv_image.h"
#include "parts.h"
#include "print.h"
#include "program.h"
#include "spirv.h"

#include <xlat/translator.h>

#include <cstring>
#include <initializer_list>

namespace xlat {

namespace ir {
std::span<const RootBufferMetaFact> swap_fold_root_buffer_meta(std::span<const RootBufferMetaFact> facts);
} // namespace ir

namespace {

struct ScopedFoldBufMeta {
    bool active = false;
    std::span<const RootBufferMetaFact> prev{};
    explicit ScopedFoldBufMeta(std::span<const RootBufferMetaFact> facts) {
        if (!facts.empty()) {
            prev = ir::swap_fold_root_buffer_meta(facts);
            active = true;
        }
    }
    ~ScopedFoldBufMeta() {
        if (active)
            (void)ir::swap_fold_root_buffer_meta(prev);
    }
    ScopedFoldBufMeta(const ScopedFoldBufMeta&) = delete;
    ScopedFoldBufMeta& operator=(const ScopedFoldBufMeta&) = delete;
};

// 64-bit content hash (a multiply-xorshift over 8-byte lanes; not cryptographic, collisions are not a threat here:
// the inputs are the game's own containers).
// The seed of a content key: the kind of translation, kVersion and every fact of the input besides its bytes, each
// mixed in as a value of its own (no two share bits), so that any one of them changing changes the key.
uint64_t facts_seed(uint64_t kind, std::initializer_list<uint64_t> facts) {
    uint64_t h = (kind << 32 | kVersion) * 0x9e3779b97f4a7c15ull;
    for (uint64_t f : facts) {
        h = (h ^ f) * 0xbf58476d1ce4e5b9ull;
        h ^= h >> 31;
    }
    return h;
}

uint64_t hash64(std::span<const uint8_t> b, uint64_t seed) {
    uint64_t h = seed ^ (b.size() * 0x9e3779b97f4a7c15ull);
    size_t k = 0;
    for (; k + 8 <= b.size(); k += 8) {
        uint64_t v;
        memcpy(&v, b.data() + k, 8);
        h = (h ^ (v * 0xbf58476d1ce4e5b9ull)) * 0x94d049bb133111ebull;
        h ^= h >> 31;
    }
    uint64_t t = 0;
    for (size_t j = 0; k + j < b.size(); j++)
        t |= uint64_t(b[k + j]) << (8 * j);
    h = (h ^ (t * 0xbf58476d1ce4e5b9ull)) * 0x94d049bb133111ebull;
    return h ^ (h >> 29);
}

// The target capabilities in a content key: one round per capability that is on (each its own
// constant, so a key says which), none when all are off (the portable module's key is the plain one).
uint64_t mix_caps(uint64_t key, std::span<const uint8_t> bytes, const TargetCaps& c) {
    const std::pair<bool, uint64_t> on[] = {
        {c.raw_access_chains, 0x5241574143434831ull},
        {c.float_controls2, 0x464c544354524c32ull},
        {c.expect_assume, 0x4558504153535531ull},
        {c.subgroup_partitioned, 0x5347504152544e31ull},
        {c.untyped_pointers, 0x554e545950545231ull},
        {c.subgroup_rotate, 0x5347524f54415431ull},
        {c.integer_dot_product, 0x49444f5450524f31ull},
        {c.zero_init_workgroup_mem, 0x5a4957474d454d31ull},
        {c.compute_shader_derivatives, 0x4353444552495631ull},
        {c.vulkan_memory_model, 0x564b4d454d4d4431ull},

        {c.minmax_orders_zero, 0x4d4d5a45524f3332ull},
        {c.no_flat_break_scopes, 0x4e4f464c41544231ull},
        {c.no_state_kill_fences, 0x4e4f534b494c4c31ull}, // "NOSKILL1"
    };
    for (const auto& [is_on, salt] : on)
        if (is_on)
            key = hash64(bytes, key ^ salt);
    return key;
}

// Mix all Input switches shared by translate() and translate_code() into the content key.
uint64_t mix_input_switches(uint64_t key, std::span<const uint8_t> bytes, const Input& in) {
    const std::pair<bool, uint64_t> on[] = {
        {in.fast_f16_cvt, 0x4641535446313631ull},
        {in.fast_fp_ftz, 0x4641535446504631ull},
        {in.aligned_wide_loads, 0x414c4e5749444531ull},
        {in.device_f2i_saturates, 0x4445564632495331ull},
        {in.device_log2_edges_exact, 0x4445564c4f473231ull},
        {in.device_pack_half_rtz, 0x504b48414c465a31ull}, // "PKHALFZ1"
        {in.device_shift_add_carry_wrong, 0x53484c4341525931ull}, // "SHLCARY1"
        {in.fast_math != 0, 0x464153544d415400ull | uint64_t(in.fast_math)},
    };
    for (const auto& [is_on, salt] : on)
        if (is_on)
            key = hash64(bytes, key ^ salt);
    return mix_caps(key, bytes, in.caps);
}

// Copy all Input switches shared by translate() and translate_code() onto EmitInput.
void copy_input_switches(EmitInput& parts, const Input& in) {
    parts.fast_f16_cvt = in.fast_f16_cvt;
    parts.fast_fp_ftz = in.fast_fp_ftz;
    parts.aligned_wide_loads = in.aligned_wide_loads;
    parts.device_f2i_saturates = in.device_f2i_saturates;
    parts.device_log2_edges_exact = in.device_log2_edges_exact;
    parts.device_pack_half_rtz = in.device_pack_half_rtz;
    parts.device_shift_add_carry_wrong = in.device_shift_add_carry_wrong;
    parts.caps = in.caps;
    parts.fast_math = in.fast_math;
    parts.debug = &in.debug;
}

Stage stage_of(uint8_t fssm_stage) {
    switch (fssm_stage) {
    case 2:
        return Stage::export_vertex;
    case 3:
        return Stage::geometry;
    case 4:
        return Stage::vertex;
    case 5:
        return Stage::pixel;
    case 7:
        return Stage::mesh;
    default:
        return Stage::compute;
    }
}

// A mesh program's shape from its PSV0 runtime info (q66): the group, the output limits, the topology, no payload and
// no per-primitive outputs. All 9,282 have 128 x 1 x 1 threads, at most 128 vertices and primitives, triangles; the
// translation is written for that shape and refuses another.
bool mesh_shape(std::span<const uint8_t> psv, const Fssm& f, EmitInput& parts, Output& out) {
    auto refuse = [&](const std::string& why) {
        out.spirv.clear();
        out.refusal = {Reason::unsupported_stage, 0, {}, "mesh: " + why};
        return false;
    };
    uint32_t size = 0;
    if (psv.size() >= 4)
        memcpy(&size, psv.data(), 4);
    if (size < 48 || psv.size() < 4 + size)
        return refuse("no PSV0 runtime info with the group's shape");
    const uint8_t* ri = psv.data() + 4;
    uint32_t payload, threads[3];
    uint16_t maxv, maxp;
    memcpy(&payload, ri + 8, 4);
    memcpy(&maxv, ri + 12, 2);
    memcpy(&maxp, ri + 14, 2);
    memcpy(threads, ri + 36, 12);
    if (threads[0] != 128 || threads[1] != 1 || threads[2] != 1 || f.wave != 64)
        return refuse("a group other than 128 x 1 x 1 threads in 64-lane waves");
    if (maxv == 0 || maxv > 128 || maxp == 0 || maxp > 128)
        return refuse("more than 128 vertices or primitives");
    if (ri[27] != 2 || ri[26] != 0 || payload != 0)
        return refuse("an output topology other than triangles, per-primitive outputs or a payload");
    for (int k = 0; k < 3; k++)
        parts.group[k] = threads[k];
    parts.mesh_max_vertices = maxv;
    parts.mesh_max_primitives = maxp;
    parts.lds_bytes = f.lds_bytes;
    return true;
}

// A geometry program's shape from its PSV0 runtime info: triangles in (D3D_PRIMITIVE 3), one triangle strip out
// (topology 5) on stream 0, and PSVRuntimeInfo1's maximum vertex count. All 195 of the corpus are this shape (three
// vertices); the shell is written for it and refuses another.
bool gs_shape(std::span<const uint8_t> psv, EmitInput& parts, Output& out) {
    auto refuse = [&](const std::string& why) {
        out.spirv.clear();
        out.refusal = {Reason::unsupported_stage, 0, {}, "geometry: " + why};
        return false;
    };
    uint32_t size = 0;
    if (psv.size() >= 4)
        memcpy(&size, psv.data(), 4);
    if (size < 36 || psv.size() < 4 + size)
        return refuse("no PSV0 runtime info with the output shape");
    const uint8_t* ri = psv.data() + 4;
    uint32_t input, topology, streams;
    uint16_t maxv;
    memcpy(&input, ri, 4);
    memcpy(&topology, ri + 4, 4);
    memcpy(&streams, ri + 8, 4);
    memcpy(&maxv, ri + 26, 2);
    if (input != 3 || topology != 5 || streams != 1 || ri[24] != 2)
        return refuse("an input other than triangles or an output other than one triangle strip on stream 0");
    if (maxv == 0 || maxv > 256)
        return refuse("an output of " + std::to_string(maxv) + " vertices");
    parts.gs_max_vertices = maxv;
    return true;
}

} // namespace

uint64_t DebugOptions::output_hash() const noexcept {
    // Diagnostic-only fields (outline_log, rayquery_log, reroll_log, fold_stats, lane_pair_census, mesh_form,
    // vertex_own_lane, vertex_dump_dir, trace) never alter emitted SPIR-V or Output::key.
    if (ir_passes.empty() && !stage_rule && outline_shared && !outline_min_insts && !outline_min_savings &&
        outline_split_min_blocks == 0 && !outline_exact_only && !spirv_as_written && !verify_lowered &&
        !exact_mul_legacy && outline_cold == 0 && !outline_cold_min_insts && !outline_cold_min_region &&
        !outline_cold_max_boundary && !outline_cold_max_regions && !outline_cold_max_loop_depth &&
        !outline_cold_any_arm)
        return 0;
    uint64_t h = 0;
    auto mix = [&](uint64_t f) {
        h = (h ^ f) * 0xbf58476d1ce4e5b9ull;
        h ^= h >> 31;
    };
    auto opt = [&](const std::optional<uint32_t>& v) { mix(v ? (uint64_t(1) << 32 | *v) : 0); };
    for (char c : ir_passes)
        mix(uint8_t(c));
    mix(ir_passes.size());
    mix(uint64_t(stage_rule) | uint64_t(!outline_shared) << 1 | uint64_t(outline_exact_only) << 2 |
        uint64_t(outline_cold_any_arm) << 3 | uint64_t(spirv_as_written) << 4 | uint64_t(verify_lowered) << 5 |
        uint64_t(exact_mul_legacy) << 6 | uint64_t(outline_cold) << 8);
    opt(outline_min_insts);
    opt(outline_min_savings);
    mix(outline_split_min_blocks);
    opt(outline_cold_min_insts);
    opt(outline_cold_min_region);
    opt(outline_cold_max_boundary);
    opt(outline_cold_max_regions);
    opt(outline_cold_max_loop_depth);
    return h;
}

// Per-call state is constructed fresh inside each translate*() call so no field can ever leak between programs on a
// reused Translator.
// Default IR pass list for each native stage.
const char* default_passes_for(Stage stage) {
    switch (stage) {
    case Stage::export_vertex:
    case Stage::geometry:
        return "masks,exec,fold";
    case Stage::vertex:
        return "waterfall,masks,exec,uniformity,fold";
    case Stage::pixel:
        return "waterfall,masks,exec,uniformity,fold,quad,lockstep,exec";
    case Stage::mesh:
        return "waterfall,masks,exec,uniformity,lds,fold,regions";
    case Stage::compute:
        return "waterfall,masks,exec,uniformity,fold,shortcircuit,tailmerge,reroll,lds,regions,outline";
    }
    return nullptr;
}

struct Translator::Impl {
    struct PreparedFrontend {
        Decoded decoded;
        Cfg cfg;
        Structure structured;
        ir::IrModule mod;
        ir::PassStats pst;
        ir::EmitOptions eo;
    };

    bool refuse(Output& out, Reason r, uint32_t off = 0, std::string text = {}, std::string detail = {}) const {
        out.spirv.clear();
        out.refusal = {r, off, std::move(text), std::move(detail)};
        return false;
    }

    bool prepare(std::span<const uint8_t> code, Stage stage, int wave, Output& out, const EmitInput* parts,
                 PreparedFrontend& pf) const {
        if (code.size() % 4)
            return refuse(out, Reason::bad_container, 0, {}, "code size is not a whole number of words");
        Refusal ref;
        if (!decode_program(reinterpret_cast<const uint32_t*>(code.data()), uint32_t(code.size() / 4), wave, pf.decoded,
                            ref)) {
            out.refusal = std::move(ref);
            return false;
        }
        out.instructions = uint32_t(pf.decoded.insts.size());
        build_cfg(pf.decoded, pf.cfg);
        if (pf.cfg.irreducible_edges)
            return refuse(out, Reason::irreducible, 0, {},
                          std::to_string(pf.cfg.irreducible_edges) + " retreating edges into a loop with two entries");
        ir::LiftInput li;
        li.d = &pf.decoded;
        li.g = &pf.cfg;
        li.stage = stage;
        li.wave = wave;
        li.compute_shell = !parts || parts->shell == Shell::compute;
        if (parts) {
            li.builder = parts->builder;
            li.pops = parts->pops;
            li.rsrc2 = parts->rsrc2;
            for (int k = 0; k < 3; k++)
                li.group[k] = parts->group[k];
            li.lds_bytes = parts->lds_bytes;
            li.vgprs = parts->vgprs;
            li.gs_max_vertices = parts->gs_max_vertices;
            li.mesh_max_vertices = parts->mesh_max_vertices;
            li.mesh_max_primitives = parts->mesh_max_primitives;
            li.init_fp_mode = parts->mode;
            li.rs = parts->rs;
            li.isg = parts->isg;
            li.osg = parts->osg;
            li.slots = parts->slots;
            li.code = parts->code;
            li.code_words = parts->code_words;
            li.code_end_words = parts->code_end_words;
        } else {
            li.code = reinterpret_cast<const uint32_t*>(code.data());
            li.code_words = uint32_t(code.size() / 4);
        }
        if (!ir::lift_to_ir(li, pf.mod, out.refusal))
            return false;
        if (parts && !pf.mod.compute_shell) {
            pf.mod.static_meta.has_no_uav = parts->static_no_uav;
            if (parts->fssm_res)
                pf.mod.static_meta.desc_loads = parts->fssm_res->desc_loads;
        }
        std::string verr;
        if (!ir::verify_ir(pf.mod, pf.cfg, verr)) {
            out.refusal = {Reason::unsupported_construct, 0, {}, "IR verify failed: " + verr};
            return false;
        }
        // DebugOptions::stage_rule (below): the test is of the stage's own claim, what the program writes out (its
        // exports and stores, all gfx_whole compares), so the compute test shell's write-back of the registers is
        // dropped before the passes: a value only it reads stays dead, as in the stage itself (the shell keeps
        // the launch exec as its exec word)
        static const DebugOptions kNoDebug;
        const DebugOptions& dbg = parts && parts->debug ? *parts->debug : kNoDebug;
        const bool stage_rule = dbg.stage_rule;
        if (stage_rule && pf.mod.compute_shell)
            for (ir::ShellReturnState& sr : pf.mod.shell_returns) {
                sr.exec = pf.mod.v_exec_init;
                sr.scc = 0;
                sr.regs.clear();
            }
        const char* passes = !dbg.ir_passes.empty()
                                 ? dbg.ir_passes.c_str()
                                 : ((!li.compute_shell || stage_rule) ? default_passes_for(stage) : nullptr);
        if (passes && passes[0]) {
            ir::PassOptions po;
            po.pass_filter = passes;
            po.debug = dbg;
            if (parts) {
                po.device_flushes_denormals = parts->device_flushes_denormals;
                po.device_fma = parts->device_fma;
                po.device_float16 = parts->device_float16;
                po.table_blocks = parts->table_blocks;
                po.direct_addresses = parts->direct_addresses;
                po.exact_intersection = parts->exact_intersection;
                po.native_ray_query = parts->native_ray_query;
                po.device_ray_tracing_position_fetch = parts->device_ray_tracing_position_fetch;
                po.native_ray_query_canonical_leak_plug = parts->native_ray_query_canonical_leak_plug;
                po.reuse_ray_query = parts->reuse_ray_query;
                po.subgroup_partitioned = parts->caps.subgroup_partitioned;
                if (parts->subgroup_size)
                    po.target_subgroup_size = parts->subgroup_size;
                po.cbv_words = parts->cbv_words;
                po.user_data_consts = parts->user_data_consts;
                po.cbuffer_consts = parts->cbuffer_consts;
            }
            if (!ir::run_ir_passes(pf.mod, pf.cfg, po, &pf.pst)) {
                out.refusal = {Reason::unsupported_construct,
                               0,
                               {},
                               "IR passes (" + std::string(passes) + "): " + pf.pst.refusal_detail};
                return false;
            }
            if (!ir::verify_ir(pf.mod, pf.cfg, verr)) {
                out.refusal = {Reason::unsupported_construct, 0, {}, "IR verify failed after the passes: " + verr};
                return false;
            }
        }
        pf.eo.debug = dbg;
        if (parts) {
            pf.eo.target_subgroup_size = parts->subgroup_size;
            pf.eo.mesh_preferred_workgroup = parts->mesh_preferred_workgroup;
            pf.eo.device_flushes_denormals = parts->device_flushes_denormals;
            pf.eo.device_fma = parts->device_fma;
            pf.eo.device_float16 = parts->device_float16;
            pf.eo.device_float16_szinp = parts->device_float16_szinp;
            pf.eo.device_contracts_const_mul = parts->device_contracts_const_mul;
            pf.eo.device_f2i_saturates = parts->device_f2i_saturates;
            pf.eo.device_log2_edges_exact = parts->device_log2_edges_exact;
            pf.eo.device_pack_half_rtz = parts->device_pack_half_rtz;
            pf.eo.device_shift_add_carry_wrong = parts->device_shift_add_carry_wrong;
            pf.eo.device_quad_divergent_implicit_lod = parts->device_quad_divergent_implicit_lod;
            pf.eo.device_storage_8_16bit = parts->device_storage_8_16bit;
            pf.eo.dual_src_blend = parts->dual_src_blend;
            pf.eo.quad_sample_mask = parts->quad_sample_mask;
            pf.eo.full_precision_rt_mask = parts->full_precision_rt_mask;
            pf.eo.prune_outputs = parts->prune_outputs;
            pf.eo.live_outputs = parts->live_outputs;
            pf.eo.table_blocks = parts->table_blocks;
            pf.eo.direct_addresses = parts->direct_addresses;
            pf.eo.exact_intersection = parts->exact_intersection;
            pf.eo.loop_guard = parts->loop_guard;
            pf.eo.loop_guard_faults = parts->loop_guard_faults;
            pf.eo.unwritten_sampler_faults = parts->unwritten_sampler_faults;
            pf.eo.mesh_capture = parts->mesh_capture;
            pf.eo.mesh_split = parts->mesh_split;
            pf.eo.reuse_ray_query = parts->reuse_ray_query;
            pf.eo.auto_cbv_ubo = parts->auto_cbv_ubo;
            pf.eo.cbv_ubo_slots = parts->cbv_ubo_slots;
            pf.eo.auto_buf_ssbo = parts->auto_buf_ssbo;
            pf.eo.buf_ssbo_slots = parts->buf_ssbo_slots;
            pf.eo.fast_f16_cvt = parts->fast_f16_cvt;
            pf.eo.count_lookups = parts->count_lookups;
            pf.eo.program_id = parts->program_id;
            pf.eo.native_buffer_caps = parts->native_buffer_caps;
            pf.eo.fast_fp_ftz = parts->fast_fp_ftz;
            pf.eo.batched_compute_dispatch = parts->batched_compute_dispatch;
            pf.eo.has_buffer_profile = parts->has_buffer_profile;
            pf.eo.aligned_wide_loads = parts->aligned_wide_loads;
            pf.eo.caps = parts->caps;
            pf.eo.fast_math = parts->fast_math;
            if (parts->fast_math >= 1) {
                pf.eo.fast_f16_cvt = true;
                pf.eo.fast_fp_ftz = true;
            }
        }
        if (!structure(pf.cfg, pf.structured))
            return refuse(out, Reason::irreducible, 0, {},
                          std::to_string(pf.cfg.irreducible_edges) + " retreating edges into a loop with two entries");
        pf.eo.block_pc.resize(std::max(pf.cfg.blocks.size(), pf.mod.blocks.size()), 0);
        for (size_t b = 0; b < pf.cfg.blocks.size(); b++)
            if (pf.cfg.blocks[b].first < pf.decoded.insts.size())
                pf.eo.block_pc[b] = pf.decoded.insts[pf.cfg.blocks[b].first].off;
        for (const ir::OutlinedFn& fn : pf.mod.outlined)
            for (size_t b = 0; b < fn.cfg.blocks.size() && b < pf.eo.block_pc.size(); b++)
                if (!pf.eo.block_pc[b] && fn.cfg.blocks[b].first <= fn.cfg.blocks[b].last &&
                    fn.cfg.blocks[b].first < pf.decoded.insts.size())
                    pf.eo.block_pc[b] = pf.decoded.insts[fn.cfg.blocks[b].first].off;
        if (pf.eo.loop_guard_faults && !pf.eo.loop_guard) {
            pf.eo.guarded_loops = loops_needing_guard(pf.decoded, pf.cfg, wave);
            for (const ir::OutlinedFn& fn : pf.mod.outlined) {
                const std::vector<uint8_t> og = loops_needing_guard(pf.decoded, fn.cfg, wave);
                if (pf.eo.guarded_loops.size() < og.size())
                    pf.eo.guarded_loops.resize(og.size(), 0);
                for (size_t b = 0; b < og.size(); b++)
                    pf.eo.guarded_loops[b] |= og[b];
            }
        }
        // DebugOptions::stage_rule: in the compute test shell, the body takes the form its own stage's rule chooses
        // (the stage rules proven by the test shell's states across the corpus)
        if (stage_rule)
            pf.eo.test_stage_rule = true;
        pf.eo.spirv_as_written = dbg.spirv_as_written;
        pf.eo.verify_lowered = dbg.verify_lowered;
        return true;
    }

    static void finalize_output_desc(const ir::IrModule& mod, const std::vector<CbvWordSlot>& cbv_word_slots,
                                     Output& out) {
        out.desc.cbv_word_slots = cbv_word_slots;
        out.desc.all_addresses_from_descriptors = out.desc.all_addresses_from_descriptors &&
                                                  mod.all_addresses_from_descriptors && !mod.builder &&
                                                  !mod.compute_shell;
    }

    bool run(std::span<const uint8_t> code, Stage stage, int wave, Output& out, const EmitInput* parts = nullptr,
             bool structure_only = false, std::span<const RootImageClassFact> root_image_classes = {},
             std::span<const RootBufferMetaFact> root_buffer_meta = {},
             std::span<const RootImageMetaFact> root_image_meta = {}) const {
        out.spirv.clear();
        out.refusal = {};
        out.desc = {};
        out.desc.stage = stage;
        out.instructions = 0;
        if (structure_only) {
            if (code.size() % 4)
                return refuse(out, Reason::bad_container, 0, {}, "code size is not a whole number of words");
            Decoded decoded;
            Refusal ref;
            if (!decode_program(reinterpret_cast<const uint32_t*>(code.data()), uint32_t(code.size() / 4), wave,
                                decoded, ref)) {
                out.refusal = std::move(ref);
                return false;
            }
            out.instructions = uint32_t(decoded.insts.size());
            Cfg cfg;
            build_cfg(decoded, cfg);
            if (cfg.irreducible_edges)
                return refuse(out, Reason::irreducible, 0, {},
                              std::to_string(cfg.irreducible_edges) + " retreating edges into a loop with two entries");
            Structure structured;
            if (!structure(cfg, structured))
                return refuse(out, Reason::irreducible, 0, {},
                              std::to_string(cfg.irreducible_edges) + " retreating edges into a loop with two entries");
            return emit_structure_only(cfg, structured, out);
        }
        const bool compute_shell = !parts || parts->shell == Shell::compute;
        const ScopedFoldBufMeta fold_buf_meta_guard(compute_shell ? std::span<const RootBufferMetaFact>{}
                                                                  : root_buffer_meta);
        PreparedFrontend pf;
        if (!prepare(code, stage, wave, out, parts, pf))
            return false;
        if (!ir::emit_ir_to_spirv_with_descriptor_meta(pf.mod, pf.cfg, pf.structured, pf.eo, root_image_classes,
                                                       root_buffer_meta, root_image_meta, out))
            return false;
        out.desc.cbv_word_slots = std::move(pf.pst.cbv_word_slots);
        out.desc.all_addresses_from_descriptors = out.desc.all_addresses_from_descriptors &&
                                                  pf.mod.all_addresses_from_descriptors && !pf.mod.builder &&
                                                  !pf.mod.compute_shell;
        return true;
    }

    // translate_qsm_pair: the plain translation and its quad-sample-mask sibling from one front end. The sibling's
    // input differs only in quad_sample_mask, which reaches nothing before emission (prepare copies it into the emit
    // options alone), so each output is what run() makes of its own input; only `qout.key` comes from the caller.
    bool run_qsm_pair(std::span<const uint8_t> code, Stage stage, int wave, Output& out, Output& qout, bool& qok,
                      const EmitInput* parts, std::span<const RootImageClassFact> root_image_classes = {},
                      std::span<const RootBufferMetaFact> root_buffer_meta = {},
                      std::span<const RootImageMetaFact> root_image_meta = {}) const {
        for (Output* o : {&out, &qout}) {
            o->spirv.clear();
            o->refusal = {};
            o->desc = {};
            o->desc.stage = stage;
            o->instructions = 0;
        }
        const bool compute_shell = !parts || parts->shell == Shell::compute;
        const ScopedFoldBufMeta fold_buf_meta_guard(compute_shell ? std::span<const RootBufferMetaFact>{}
                                                                  : root_buffer_meta);
        qok = false;
        PreparedFrontend pf;
        if (!prepare(code, stage, wave, out, parts, pf)) {
            qout.spirv.clear();
            qout.refusal = out.refusal;
            qout.instructions = out.instructions;
            return false;
        }
        qout.instructions = out.instructions;
        const bool ok = ir::emit_ir_to_spirv_with_descriptor_meta(pf.mod, pf.cfg, pf.structured, pf.eo,
                                                                  root_image_classes, root_buffer_meta,
                                                                  root_image_meta, out);
        if (ok)
            finalize_output_desc(pf.mod, pf.pst.cbv_word_slots, out);
        ir::EmitOptions qeo = pf.eo;
        qeo.quad_sample_mask = true;
        qok = ir::emit_ir_to_spirv_with_descriptor_meta(pf.mod, pf.cfg, pf.structured, qeo, root_image_classes,
                                                        root_buffer_meta, root_image_meta, qout);
        if (qok)
            finalize_output_desc(pf.mod, pf.pst.cbv_word_slots, qout);
        return ok;
    }

    bool run_dual(std::span<const uint8_t> code, Stage stage, int wave, Output& generic_out, Output& direct_out,
                  bool& direct_same_as_generic, const EmitInput* parts, bool direct_auto_cbv_ubo,
                  bool direct_auto_buf_ssbo, std::span<const RootImageClassFact> root_image_classes = {},
                  std::span<const RootBufferMetaFact> root_buffer_meta = {},
                  std::span<const RootImageMetaFact> root_image_meta = {}) const {
        direct_same_as_generic = false;
        generic_out.spirv.clear();
        generic_out.refusal = {};
        generic_out.desc = {};
        generic_out.desc.stage = stage;
        generic_out.instructions = 0;
        direct_out.spirv.clear();
        direct_out.refusal = {};
        direct_out.desc = {};
        direct_out.desc.stage = stage;
        direct_out.instructions = 0;

        const bool compute_shell = !parts || parts->shell == Shell::compute;
        const ScopedFoldBufMeta fold_buf_meta_guard(compute_shell ? std::span<const RootBufferMetaFact>{}
                                                                  : root_buffer_meta);
        PreparedFrontend pf;
        if (!prepare(code, stage, wave, generic_out, parts, pf))
            return false;
        direct_out.instructions = generic_out.instructions;
        if (!ir::emit_ir_dual_to_spirv_with_descriptor_meta(
                pf.mod, pf.cfg, pf.structured, pf.eo, direct_auto_cbv_ubo, direct_auto_buf_ssbo, root_image_classes,
                root_buffer_meta, root_image_meta, generic_out, direct_out, direct_same_as_generic))
            return false;
        finalize_output_desc(pf.mod, pf.pst.cbv_word_slots, generic_out);
        if (!direct_same_as_generic)
            finalize_output_desc(pf.mod, pf.pst.cbv_word_slots, direct_out);
        return true;
    }
    // qsm_out (with direct_out null): also the quad-sample-mask sibling of `in`, from the same front end; its key must
    // already be set (a keys_only call on the sibling's input). keys_only: stop where the translation would start, with
    // the keys set (true) or a refusal made before it (false).
    bool translate_container(const Input& in, Output& out, Output* direct_out, bool* direct_same_as_generic,
                             bool dual_auto_cbv_ubo, bool dual_auto_buf_ssbo, Output* qsm_out = nullptr,
                             bool* qsm_ok = nullptr, bool keys_only = false) const {
        if (direct_same_as_generic)
            *direct_same_as_generic = false;
        if (direct_out) {
            direct_out->spirv.clear();
            direct_out->refusal = {};
            direct_out->desc = {};
            direct_out->instructions = 0;
        }
        out.key[0] = hash64(in.container, facts_seed(0x7861746c, {in.payload,
                                                                  in.table_blocks,
                                                                  in.device_flushes_denormals,
                                                                  // mesh_split 0 keeps every existing key
                                                                  uint32_t(in.mesh_capture) | uint32_t(in.mesh_split) << 1,
                                                                  in.loop_guard,
                                                                  in.loop_guard_faults,
                                                                  in.program_id,
                                                                  in.subgroup_size,
                                                                  in.device_fma,
                                                                  in.device_contracts_const_mul,
                                                                  in.count_lookups,
                                                                  in.direct_addresses,
                                                                  in.exact_intersection,
                                                                  in.device_float16,
                                                                  in.device_float16_szinp,
                                                                  in.device_quad_divergent_implicit_lod,
                                                                  in.device_storage_8_16bit,
                                                                  in.mesh_preferred_workgroup,
                                                                  in.full_precision_rt_mask,
                                                                  in.unwritten_sampler_faults,
                                                                  in.compute_shell,
                                                                  in.dual_src_blend,
                                                                  in.debug.output_hash()}));
        out.key[1] = hash64(in.container, 0x6b6579ull + in.payload);
        if (in.prune_outputs && !in.compute_shell) // a pruned translation is another module per live-output set
            out.key[0] = hash64(in.container,
                                facts_seed(0x5052554e, {out.key[0], in.live_outputs.bits[0], in.live_outputs.bits[1]}));
        const bool native_rq = in.native_ray_query;
        const bool native_rq_leak_plug = native_rq && in.native_ray_query_canonical_leak_plug;
        const bool native_rq_reuse = native_rq && in.reuse_ray_query;
        if (native_rq) {
            uint64_t seed = out.key[0] ^ 0x52514b4559ull;
            if (!in.device_ray_tracing_position_fetch)
                seed ^= 0x504f534645544348ull;
            if (native_rq_leak_plug)
                seed ^= 0x4c45414b504c5547ull;
            if (native_rq_reuse)
                seed ^= 0x5251524555534531ull;
            out.key[0] = hash64(in.container, seed);
        }
        if (in.quad_sample_mask)
            out.key[0] = hash64(in.container, out.key[0] ^ 0x51534d41534b3634ull);
        out.key[0] = mix_input_switches(out.key[0], in.container, in);
        const uint32_t nb_caps_mask = (in.native_buffer_caps.supports_zero_span() ? 1u : 0u) |
                                      (in.native_buffer_caps.supports_native_ssbo() ? 2u : 0u) |
                                      (in.native_buffer_caps.supports_native_uniform_texel() ? 4u : 0u) |
                                      (in.native_buffer_caps.supports_native_storage_texel() ? 8u : 0u);
        if (nb_caps_mask && !in.compute_shell)
            out.key[0] = hash64(in.container, out.key[0] ^ (0x4e42554600000000ull | uint64_t(nb_caps_mask)));
        const std::vector<RootImageClassFact> canonical_img_facts =
            !in.compute_shell ? ir::image::canonicalize_root_image_classes(in.root_image_classes)
                              : std::vector<RootImageClassFact>{};
        if (!canonical_img_facts.empty()) {
            uint64_t f0 = out.key[0] ^ (0x50474f494d470000ull | uint64_t(kImageClassSpecRuleVersion));
            uint64_t f1 = out.key[1] ^ (0x494d47434c530000ull | uint64_t(kImageClassSpecRuleVersion));
            for (const RootImageClassFact& f : canonical_img_facts) {
                const uint64_t w = uint64_t(f.root_table) | (uint64_t(f.class_mask) << 8) |
                                   (uint64_t(f.byte_offset) << 16) | (uint64_t(f.root_dword) << 32);
                f0 = (f0 ^ w) * 0xbf58476d1ce4e5b9ull;
                f0 ^= f0 >> 31;
                f1 = (f1 ^ (w * 0x9e3779b97f4a7c15ull)) * 0x94d049bb133111ebull;
                f1 ^= f1 >> 29;
            }
            out.key[0] = hash64(in.container, f0);
            out.key[1] = hash64(in.container, f1);
        }
        const std::vector<RootBufferMetaFact> canonical_buf_facts =
            !in.compute_shell ? ir::mem::canonicalize_root_buffer_meta(in.root_buffer_meta)
                              : std::vector<RootBufferMetaFact>{};
        if (!canonical_buf_facts.empty()) {
            uint64_t b0 = out.key[0] ^ (0x50474f4255460000ull | uint64_t(kBufferMetaSpecRuleVersion));
            uint64_t b1 = out.key[1] ^ (0x4255464d45540000ull | uint64_t(kBufferMetaSpecRuleVersion));
            for (const RootBufferMetaFact& f : canonical_buf_facts) {
                const uint64_t w0 = uint64_t(f.root_table) | (uint64_t(f.field_mask) << 8) |
                                    (uint64_t(f.byte_offset) << 16) | (uint64_t(f.root_dword) << 32) |
                                    (uint64_t(f.stride) << 48);
                const uint64_t w1 = uint64_t(f.oob_mode) | (uint64_t(f.format) << 8) | (uint64_t(f.base_align) << 16);
                b0 = (b0 ^ w0) * 0xbf58476d1ce4e5b9ull;
                b0 ^= b0 >> 31;
                b0 = (b0 ^ (w1 ^ f.scalar_extent_min)) * 0x94d049bb133111ebull;
                b0 ^= b0 >> 29;
                b1 = (b1 ^ (w0 * 0x9e3779b97f4a7c15ull)) * 0x94d049bb133111ebull;
                b1 ^= b1 >> 29;
                b1 = (b1 ^ (w1 * 0xbf58476d1ce4e5b9ull) ^ (f.scalar_extent_min * 0x9e3779b97f4a7c15ull)) *
                     0xbf58476d1ce4e5b9ull;
                b1 ^= b1 >> 31;
            }
            out.key[0] = hash64(in.container, b0);
            out.key[1] = hash64(in.container, b1);
        }
        const std::vector<RootImageMetaFact> canonical_img_meta_facts =
            !in.compute_shell ? ir::image::canonicalize_root_image_meta(in.root_image_meta)
                              : std::vector<RootImageMetaFact>{};
        if (!canonical_img_meta_facts.empty()) {
            uint64_t m0 = out.key[0] ^ (0x50474f494d4d0000ull | uint64_t(kImageMetaSpecRuleVersion));
            uint64_t m1 = out.key[1] ^ (0x494d474d45540000ull | uint64_t(kImageMetaSpecRuleVersion));
            for (const RootImageMetaFact& f : canonical_img_meta_facts) {
                const uint64_t w = uint64_t(f.root_table) | (uint64_t(f.field_mask) << 8) |
                                   (uint64_t(f.byte_offset) << 16) | (uint64_t(f.root_dword) << 32) |
                                   (uint64_t(f.is_cube_array ? 1u : 0u) << 48) | (uint64_t(f.desc_type) << 56);
                m0 = (m0 ^ w) * 0xbf58476d1ce4e5b9ull;
                m0 ^= m0 >> 31;
                m1 = (m1 ^ (w * 0x9e3779b97f4a7c15ull)) * 0x94d049bb133111ebull;
                m1 ^= m1 >> 29;
            }
            out.key[0] = hash64(in.container, m0);
            out.key[1] = hash64(in.container, m1);
        }
        const std::vector<UserDataConstFact> canonical_user_consts =
            !in.compute_shell ? ir::canonicalize_user_data_consts(in.user_data_consts)
                              : std::vector<UserDataConstFact>{};
        if (!canonical_user_consts.empty()) {
            uint64_t u0 = out.key[0] ^ (0x50474f5544430000ull | uint64_t(kConstSpecRuleVersion));
            uint64_t u1 = out.key[1] ^ (0x555352434f4e0000ull | uint64_t(kConstSpecRuleVersion));
            for (const UserDataConstFact& f : canonical_user_consts) {
                const uint64_t w0 = uint64_t(f.root_dword) | (uint64_t(f.known_mask) << 32);
                const uint64_t w1 = uint64_t(f.known_value);
                u0 = (u0 ^ w0) * 0xbf58476d1ce4e5b9ull;
                u0 ^= u0 >> 31;
                u0 = (u0 ^ w1) * 0x94d049bb133111ebull;
                u0 ^= u0 >> 29;
                u1 = (u1 ^ (w0 * 0x9e3779b97f4a7c15ull)) * 0x94d049bb133111ebull;
                u1 ^= u1 >> 29;
                u1 = (u1 ^ (w1 * 0xbf58476d1ce4e5b9ull)) * 0xbf58476d1ce4e5b9ull;
                u1 ^= u1 >> 31;
            }
            out.key[0] = hash64(in.container, u0);
            out.key[1] = hash64(in.container, u1);
        }
        const std::vector<CBufferConstFact> canonical_cbuf_consts =
            !in.compute_shell ? ir::canonicalize_cbuffer_consts(in.cbuffer_consts) : std::vector<CBufferConstFact>{};
        if (!canonical_cbuf_consts.empty()) {
            uint64_t c0 = out.key[0] ^ (0x50474f4342430000ull | uint64_t(kConstSpecRuleVersion));
            uint64_t c1 = out.key[1] ^ (0x434256434f4e0000ull | uint64_t(kConstSpecRuleVersion));
            for (const CBufferConstFact& f : canonical_cbuf_consts) {
                const uint64_t w0 =
                    uint64_t(f.root_table) | (uint64_t(f.desc_byte_offset) << 16) | (uint64_t(f.root_dword) << 32);
                const uint64_t w1 = uint64_t(f.word_byte_offset) | (uint64_t(f.known_mask) << 32);
                const uint64_t w2 = uint64_t(f.known_value);
                c0 = (c0 ^ w0) * 0xbf58476d1ce4e5b9ull;
                c0 ^= c0 >> 31;
                c0 = (c0 ^ w1) * 0x94d049bb133111ebull;
                c0 ^= c0 >> 29;
                c0 = (c0 ^ w2) * 0xbf58476d1ce4e5b9ull;
                c0 ^= c0 >> 31;
                c1 = (c1 ^ (w0 * 0x9e3779b97f4a7c15ull)) * 0x94d049bb133111ebull;
                c1 ^= c1 >> 29;
                c1 = (c1 ^ (w1 * 0xbf58476d1ce4e5b9ull) ^ (w2 * 0x9e3779b97f4a7c15ull)) * 0xbf58476d1ce4e5b9ull;
                c1 ^= c1 >> 31;
            }
            out.key[0] = hash64(in.container, c0);
            out.key[1] = hash64(in.container, c1);
        }
        Container container;
        std::string why;
        if (!parse_container(in.container, container, why)) {
            out.spirv.clear();
            out.refusal = {Reason::bad_container, 0, {}, why};
            return false;
        }
        if (in.payload >= container.fssm.size()) {
            out.spirv.clear();
            out.refusal = {Reason::bad_container, 0, {}, "no FSSM payload " + std::to_string(in.payload)};
            return false;
        }
        const Fssm& f = container.fssm[in.payload];
        // Guarded constant-buffer word facts: canonical (sorted by slot, one per slot, the first given kept), each a
        // fact of the key (a specialized translation is another module per fact set).
        std::vector<CbvWordFact> canonical_cbv_words;
        if (!in.compute_shell) {
            auto slot = [](const CbvWordFact& f) {
                return std::tie(f.root_table, f.desc_byte_offset, f.word_byte_offset);
            };
            canonical_cbv_words.assign(in.cbv_words.begin(), in.cbv_words.end());
            std::stable_sort(canonical_cbv_words.begin(), canonical_cbv_words.end(),
                             [&](const CbvWordFact& a, const CbvWordFact& b) { return slot(a) < slot(b); });
            canonical_cbv_words.erase(
                std::unique(canonical_cbv_words.begin(), canonical_cbv_words.end(),
                            [&](const CbvWordFact& a, const CbvWordFact& b) { return slot(a) == slot(b); }),
                canonical_cbv_words.end());
            for (const CbvWordFact& f : canonical_cbv_words)
                out.key[0] = hash64(
                    in.container,
                    facts_seed(0x43425657, {out.key[0], uint64_t(f.root_table) | uint64_t(f.desc_byte_offset) << 8,
                                            f.word_byte_offset, f.value}));
        }
        const bool auto_cbv_ubo = !direct_out && !in.compute_shell && in.auto_cbv_ubo;
        std::vector<CbvUboFact> canonical_cbv_ubo;
        if (!direct_out && !in.compute_shell && !in.cbv_ubo_slots.empty()) {
            for (const CbvUboFact& f : in.cbv_ubo_slots) {
                if (f.root_table < 3 && f.binding_slot < native_buf::kMaxCbvUboSlots && (f.byte_offset & 15u) == 0 &&
                    uint32_t(f.byte_offset) + 16u <= 0x10000u && f.max_bytes >= 4u &&
                    f.max_bytes <= native_buf::kCbvUboMaxBytes) {
                    canonical_cbv_ubo.push_back(f);
                }
            }
            auto slot_key = [](const CbvUboFact& f) { return std::tie(f.root_table, f.byte_offset, f.root_dword); };
            std::stable_sort(canonical_cbv_ubo.begin(), canonical_cbv_ubo.end(),
                             [&](const CbvUboFact& a, const CbvUboFact& b) { return slot_key(a) < slot_key(b); });
            canonical_cbv_ubo.erase(
                std::unique(canonical_cbv_ubo.begin(), canonical_cbv_ubo.end(),
                            [&](const CbvUboFact& a, const CbvUboFact& b) { return slot_key(a) == slot_key(b); }),
                canonical_cbv_ubo.end());
            uint32_t used_bindings = 0u;
            canonical_cbv_ubo.erase(std::remove_if(canonical_cbv_ubo.begin(), canonical_cbv_ubo.end(),
                                                   [&](const CbvUboFact& f) {
                                                       const uint32_t bit = 1u << f.binding_slot;
                                                       if (used_bindings & bit)
                                                           return true;
                                                       used_bindings |= bit;
                                                       return false;
                                                   }),
                                    canonical_cbv_ubo.end());
            for (const CbvUboFact& f : canonical_cbv_ubo) {
                out.key[0] =
                    hash64(in.container,
                           facts_seed(0x43425655, {out.key[0],
                                                   uint64_t(f.root_table) | (uint64_t(f.binding_slot) << 8) |
                                                       (uint64_t(f.byte_offset) << 16) | (uint64_t(f.root_dword) << 32),
                                                   f.max_bytes}));
            }
        }
        if (auto_cbv_ubo && canonical_cbv_ubo.empty())
            out.key[0] = hash64(in.container, out.key[0] ^ 0x43425655424f3232ull);
        const bool auto_buf_ssbo = !direct_out && !in.compute_shell && in.auto_buf_ssbo;
        std::vector<BufSsboFact> canonical_buf_ssbo;
        if (!direct_out && !in.compute_shell && !in.buf_ssbo_slots.empty()) {
            for (const BufSsboFact& f : in.buf_ssbo_slots) {
                if (f.root_table < 3 && f.binding_slot < native_buf::kMaxBufSsboSlots && (f.byte_offset & 15u) == 0 &&
                    uint32_t(f.byte_offset) + 16u <= 0x10000u) {
                    canonical_buf_ssbo.push_back(f);
                }
            }
            auto slot_key = [](const BufSsboFact& f) { return std::tie(f.root_table, f.byte_offset, f.root_dword); };
            // Sort by (table, byte_offset, root_dword, !writable, !stride_align4) so duplicate slot entries
            // deterministically keep writable=true before deduplicating on slot_key.
            std::stable_sort(
                canonical_buf_ssbo.begin(), canonical_buf_ssbo.end(), [](const BufSsboFact& a, const BufSsboFact& b) {
                    return std::make_tuple(a.root_table, a.byte_offset, a.root_dword, !a.writable, !a.stride_align4) <
                           std::make_tuple(b.root_table, b.byte_offset, b.root_dword, !b.writable, !b.stride_align4);
                });
            canonical_buf_ssbo.erase(
                std::unique(canonical_buf_ssbo.begin(), canonical_buf_ssbo.end(),
                            [&](const BufSsboFact& a, const BufSsboFact& b) { return slot_key(a) == slot_key(b); }),
                canonical_buf_ssbo.end());
            uint32_t used_bindings = 0u;
            canonical_buf_ssbo.erase(std::remove_if(canonical_buf_ssbo.begin(), canonical_buf_ssbo.end(),
                                                    [&](const BufSsboFact& f) {
                                                        const uint32_t bit = 1u << f.binding_slot;
                                                        if (used_bindings & bit)
                                                            return true;
                                                        used_bindings |= bit;
                                                        return false;
                                                    }),
                                     canonical_buf_ssbo.end());
            for (const BufSsboFact& f : canonical_buf_ssbo) {
                out.key[0] =
                    hash64(in.container,
                           facts_seed(0x42534632,
                                      {out.key[0],
                                       uint64_t(f.root_table) | (uint64_t(f.binding_slot) << 8) |
                                           (uint64_t(f.byte_offset) << 16) | (uint64_t(f.root_dword) << 32),
                                       uint64_t(f.writable ? 1u : 0u) | (uint64_t(f.stride_align4 ? 1u : 0u) << 1)}));
            }
        }
        if (auto_buf_ssbo && canonical_buf_ssbo.empty())
            out.key[0] = hash64(in.container, out.key[0] ^ 0x4255465353424f33ull);
        if (direct_out) {
            direct_out->key[0] = out.key[0];
            direct_out->key[1] = out.key[1];
            if (!in.compute_shell && dual_auto_cbv_ubo)
                direct_out->key[0] = hash64(in.container, direct_out->key[0] ^ 0x43425655424f3232ull);
            if (!in.compute_shell && dual_auto_buf_ssbo)
                direct_out->key[0] = hash64(in.container, direct_out->key[0] ^ 0x4255465353424f33ull);
            if (in.batched_compute_dispatch) {
                direct_out->key[0] = hash64(in.container, direct_out->key[0] ^ 0x4241544348435331ull);
                direct_out->key[1] = hash64(in.container, direct_out->key[1] ^ 0x57474d4150435331ull);
            }
        }
        if (in.batched_compute_dispatch) {
            out.key[0] = hash64(in.container, out.key[0] ^ 0x4241544348435331ull);
            out.key[1] = hash64(in.container, out.key[1] ^ 0x57474d4150435331ull);
        }
        const bool eff_dual_cbv_ubo = !in.compute_shell && !in.batched_compute_dispatch && dual_auto_cbv_ubo;
        const bool eff_dual_buf_ssbo = !in.compute_shell && !in.batched_compute_dispatch && dual_auto_buf_ssbo;
        EmitInput parts;
        parts.shell = in.compute_shell ? Shell::compute : Shell::graphics;
        // Split phase 1 is batched like batched_compute_dispatch: the table blocks (push 80..119) are one draw's, so its
        // uniform blocks load through each draw's own root arguments (perf-frametime).
        parts.table_blocks = in.table_blocks && !in.compute_shell && !in.batched_compute_dispatch && in.mesh_split != 1 &&
                             in.mesh_split != 4; // gate 67 (5B): the native pairing's copy-mesh reads no tables
        parts.mesh_capture = in.mesh_capture && !in.compute_shell;
        parts.mesh_split = in.compute_shell ? 0 : in.mesh_split;
        parts.device_flushes_denormals = in.device_flushes_denormals;
        parts.device_fma = in.device_fma;
        parts.device_float16 = in.device_float16;
        parts.device_float16_szinp = in.device_float16_szinp;
        parts.device_contracts_const_mul = in.device_contracts_const_mul;
        parts.device_quad_divergent_implicit_lod = in.device_quad_divergent_implicit_lod;
        parts.device_storage_8_16bit = in.device_storage_8_16bit;
        parts.loop_guard = in.loop_guard;
        parts.loop_guard_faults = in.loop_guard_faults && !in.loop_guard;
        parts.unwritten_sampler_faults = in.unwritten_sampler_faults;
        parts.program_id = in.program_id;
        parts.count_lookups = in.count_lookups;
        parts.direct_addresses = in.direct_addresses;
        parts.exact_intersection = in.exact_intersection;
        parts.native_ray_query = native_rq && !in.compute_shell;
        parts.device_ray_tracing_position_fetch = in.device_ray_tracing_position_fetch;
        parts.native_ray_query_canonical_leak_plug = native_rq_leak_plug && !in.compute_shell;
        parts.reuse_ray_query = native_rq && !in.compute_shell;
        parts.dual_src_blend = in.dual_src_blend;
        parts.quad_sample_mask = in.quad_sample_mask && !in.compute_shell;
        parts.full_precision_rt_mask = in.full_precision_rt_mask;
        parts.prune_outputs = in.prune_outputs && !in.compute_shell;
        parts.live_outputs = parts.prune_outputs ? in.live_outputs : InterfaceWords{};
        parts.has_buffer_profile = !canonical_buf_facts.empty();
        parts.cbv_words = canonical_cbv_words;
        parts.user_data_consts = canonical_user_consts;
        parts.cbuffer_consts = canonical_cbuf_consts;
        parts.auto_cbv_ubo = !in.batched_compute_dispatch && auto_cbv_ubo && canonical_cbv_ubo.empty();
        parts.cbv_ubo_slots = in.batched_compute_dispatch ? std::span<const CbvUboFact>{} : canonical_cbv_ubo;
        parts.auto_buf_ssbo = !in.batched_compute_dispatch && auto_buf_ssbo && canonical_buf_ssbo.empty();
        parts.buf_ssbo_slots = in.batched_compute_dispatch ? std::span<const BufSsboFact>{} : canonical_buf_ssbo;
        parts.batched_compute_dispatch = in.batched_compute_dispatch;
        copy_input_switches(parts, in);
        parts.subgroup_size = in.subgroup_size;
        parts.mesh_preferred_workgroup = in.mesh_preferred_workgroup;
        if (!in.compute_shell) {
            parts.native_buffer_caps = in.native_buffer_caps;
            if (in.batched_compute_dispatch) {
                // Batched runs share one push block across K instances with distinct descriptor tables: keep zero_span
                // (immutable global read sink at push 128) but disable per-dispatch NativeBufferWitnessTable staging.
                parts.native_buffer_caps.storage_buffer_capacity = 0;
                parts.native_buffer_caps.uniform_texel_capacity = 0;
                parts.native_buffer_caps.storage_texel_capacity = 0;
            }
        }
        parts.mode = f.mode & 0xff;
        parts.code = reinterpret_cast<const uint32_t*>(f.code.data()); // the program's own words, for s_getpc loads
        parts.code_words = uint32_t(f.code.size() / 4);
        parts.code_end_words = f.code_end_words;
        if (f.blob.size() >= 0x114) {
            uint32_t w = 0;
            memcpy(&w, f.blob.data() + 0x110, 4);
            parts.vgprs = w & 0xffff;
        }
        if (stage_of(f.stage_byte) == Stage::pixel && f.blob.size() >= 0x240) { // RSRC2_PS (FSSM +0x23c)
            uint32_t rsrc2 = 0;
            memcpy(&rsrc2, f.blob.data() + 0x23c, 4);
            parts.pops = (rsrc2 >> 25 & 1) != 0; // LOAD_COLLISION_WAVEID
        }
        const auto priv = container.part(fourcc("PRIV"));
        if (in.batched_compute_dispatch &&
            (in.compute_shell || stage_of(f.stage_byte) != Stage::compute || priv.empty())) {
            out.spirv.clear();
            out.refusal = {Reason::unsupported_stage,
                           0,
                           {},
                           "batched_compute_dispatch requires a PRIV Launch::registers compute program"};
            return false;
        }
        if (stage_of(f.stage_byte) == Stage::compute && !in.compute_shell) {
            // RSRC2 (FSSM +0x138) and the group (+0x13c): the builder's programs (no PRIV; design 5.11) have four user
            // registers, the group id in x only, no thread id beyond v0 and one-dimensional groups; an ordinary
            // program (a PRIV root signature; 5.11a) takes the root-signature path below with its own launch words.
            auto u32at = [&](size_t o) {
                uint32_t v = 0;
                if (o + 4 <= f.blob.size())
                    memcpy(&v, f.blob.data() + o, 4);
                return v;
            };
            const uint32_t rsrc2 = u32at(0x138);
            parts.group[0] = u32at(0x13c), parts.group[1] = u32at(0x140), parts.group[2] = u32at(0x144);
            parts.lds_bytes = f.lds_bytes;
            auto refuse_cs = [&](const std::string& reason) {
                out.spirv.clear();
                out.refusal = {Reason::unsupported_stage, 0, {}, reason};
                return false;
            };
            const uint32_t threads = parts.group[0] * parts.group[1] * parts.group[2];
            if (!priv.empty()) {
                if (threads == 0 || threads > 1024 || parts.group[2] > 64)
                    return refuse_cs("a compute group of " + std::to_string(parts.group[0]) + "x" +
                                     std::to_string(parts.group[1]) + "x" + std::to_string(parts.group[2]));
                parts.rsrc2 = rsrc2;
            } else {
                if (((rsrc2 >> 1) & 31) != 4 || ((rsrc2 >> 7) & 7) != 1 || ((rsrc2 >> 11) & 3) != 0)
                    return refuse_cs("a compute launch other than the builder's (RSRC2 " + std::to_string(rsrc2) + ")");
                if (parts.group[0] == 0 || parts.group[1] != 1 || parts.group[2] != 1 || parts.group[0] > 1024)
                    return refuse_cs("a compute group that is not one-dimensional");
                parts.builder = true;
                if (keys_only)
                    return true;
                if (direct_out)
                    return run_dual(f.code, Stage::compute, f.wave, out, *direct_out, *direct_same_as_generic, &parts,
                                    eff_dual_cbv_ubo, eff_dual_buf_ssbo);
                if (qsm_out)
                    return run_qsm_pair(f.code, Stage::compute, f.wave, out, *qsm_out, *qsm_ok, &parts);
                return run(f.code, Stage::compute, f.wave, out, &parts);
            }
        }
        RootSig rs;
        std::vector<SigElement> isg, osg;
        if (priv.empty() || !parse_root_signature(priv, rs, why) ||
            !parse_signature(container.part(fourcc("ISG1")), isg, why) ||
            !parse_signature(container.part(fourcc("OSG1")), osg, why)) {
            out.spirv.clear();
            out.refusal = {Reason::bad_container, 0, {}, priv.empty() ? "no PRIV part" : why};
            return false;
        }
        parts.rs = &rs;
        parts.isg = &isg;
        parts.osg = &osg;
        // the console's parameter numbering (vertex and mesh exports, pixel inputs): what links the stages
        std::vector<ParamSlot> slots;
        if (const Stage st = stage_of(f.stage_byte); st == Stage::vertex || st == Stage::mesh || st == Stage::pixel) {
            if (!param_slots(f.blob, st == Stage::pixel, st == Stage::pixel ? isg : osg, slots, why)) {
                out.spirv.clear();
                out.refusal = {Reason::bad_container, 0, {}, why};
                return false;
            }
            parts.slots = &slots;
        }
        if (stage_of(f.stage_byte) == Stage::mesh && !mesh_shape(container.part(fourcc("PSV0")), f, parts, out))
            return false;
        if (stage_of(f.stage_byte) == Stage::geometry && !gs_shape(container.part(fourcc("PSV0")), parts, out))
            return false;

        // Front-end static container metadata (FSSM + PSV0 + PRIV): synthesize only 100% D3D12/host-guaranteed,
        // null-descriptor-safe facts (verified against live captures: 0 mismatches on CBV, TypedBuffer, SRV textures;
        // StructuredBuffer/RawBuffer stride/OOB and UAV image dims are intentionally NOT assumed because the game binds
        // raw views to structured slots and 2D views to 2DArray UAV slots).
        FssmResources fssm_res;
        std::vector<RootBufferMetaFact> merged_buf_facts;
        std::vector<RootImageMetaFact> merged_img_meta_facts;
        std::span<const RootBufferMetaFact> buf_facts_span = canonical_buf_facts;
        std::span<const RootImageMetaFact> img_meta_span = canonical_img_meta_facts;
        if (!in.compute_shell) {
            parse_fssm_resources(f.blob, fssm_res);
            parts.fssm_res = &fssm_res;

            bool priv_no_uav = true;
            for (const RootSig::Table& t : rs.tables)
                if (t.uav > 0)
                    priv_no_uav = false;
            for (const RootSig::View& v : rs.views)
                if (v.uav)
                    priv_no_uav = false;
            // When the shader can directly index the resource heap (flags & 0x400), require FSSM UsedResourceInfo to
            // also confirm zero UAVs before marking the whole shader UAV-free.
            parts.static_no_uav =
                priv_no_uav && ((rs.flags & 0x400u) == 0u || (fssm_res.has_used_resources && !fssm_res.has_any_uav));

            std::vector<PsvResource> psv_res;
            if (parse_psv0_resources(container.part(fourcc("PSV0")), psv_res)) {
                merged_buf_facts = canonical_buf_facts;
                merged_img_meta_facts = canonical_img_meta_facts;

                auto add_buf_fact = [&](const RootBufferMetaFact& nf) {
                    for (RootBufferMetaFact& ef : merged_buf_facts) {
                        if (ef.root_table == nf.root_table && ef.byte_offset == nf.byte_offset &&
                            (ef.root_dword == RootBufferMetaFact::kAnyRootDword || ef.root_dword == nf.root_dword)) {
                            // Caller-supplied explicit fields always win; fill only missing static fields.
                            const uint8_t add = uint8_t(nf.field_mask & ~ef.field_mask);
                            if (add & kBufMetaStride)
                                ef.stride = nf.stride;
                            if (add & kBufMetaOobMode)
                                ef.oob_mode = nf.oob_mode;
                            if (add & kBufMetaBaseAlign)
                                ef.base_align = nf.base_align;
                            ef.field_mask |= add;
                            return;
                        }
                    }
                    merged_buf_facts.push_back(nf);
                };
                auto add_img_meta_fact = [&](const RootImageMetaFact& nf) {
                    for (RootImageMetaFact& ef : merged_img_meta_facts) {
                        if (ef.root_table == nf.root_table && ef.byte_offset == nf.byte_offset &&
                            (ef.root_dword == RootImageMetaFact::kAnyRootDword || ef.root_dword == nf.root_dword)) {
                            const uint8_t add = uint8_t(nf.field_mask & ~ef.field_mask);
                            if (add & kImgMetaCubeArray)
                                ef.is_cube_array = nf.is_cube_array;
                            if (add & kImgMetaDescType)
                                ef.desc_type = nf.desc_type;
                            ef.field_mask |= add;
                            return;
                        }
                    }
                    merged_img_meta_facts.push_back(nf);
                };

                const size_t ntables = std::min<size_t>(rs.tables.size(), 3u);
                for (size_t ti = 0; ti < ntables; ti++) {
                    const RootSig::Table& tbl = rs.tables[ti];
                    if (tbl.dword > 0xfffeu)
                        continue;
                    for (size_t si = 0; si < tbl.regs.size(); si++) {
                        const uint32_t byte_off = uint32_t(si) * 32u;
                        if (byte_off + 32u > 0x10000u)
                            break;
                        const SlotKind sk = tbl.kind(uint32_t(si));
                        const uint32_t reg = tbl.regs[si];
                        const PsvResource* matched = nullptr;
                        for (const PsvResource& pr : psv_res) {
                            if (pr.slot_kind == sk && pr.space == tbl.space && reg >= pr.lower && reg <= pr.upper) {
                                matched = &pr;
                                break;
                            }
                        }
                        if (!matched)
                            continue;
                        if (sk == SlotKind::cbv && matched->kind == PsvResourceKind::cbuffer) {
                            // D3D12 CreateConstantBufferView (hw_descriptors.h encode_cbv_descriptor):
                            // STRIDE = 16, OOB_SELECT = 0 (structured with offset), 256B GPU VA alignment (>= 16B).
                            // Null descriptor {0,0,0,0} has NUM_RECORDS = 0, which gives identical OOB/0-limit results.
                            RootBufferMetaFact bf{};
                            bf.root_table = uint8_t(ti);
                            bf.field_mask = kBufMetaStride | kBufMetaOobMode | kBufMetaBaseAlign;
                            bf.byte_offset = uint16_t(byte_off);
                            bf.root_dword = uint16_t(tbl.dword);
                            bf.stride = 16u;
                            bf.oob_mode = 0u;
                            bf.base_align = 16u;
                            add_buf_fact(bf);
                        } else if (matched->kind == PsvResourceKind::typed_buffer) {
                            // D3D12 typed buffer view (hw_descriptors.cpp encode_buffer_view_common):
                            // OOB_SELECT = 1 (kSqOobStructured); null descriptor has NUM_RECORDS = 0 (OOB exact).
                            RootBufferMetaFact bf{};
                            bf.root_table = uint8_t(ti);
                            bf.field_mask = kBufMetaOobMode;
                            bf.byte_offset = uint16_t(byte_off);
                            bf.root_dword = uint16_t(tbl.dword);
                            bf.oob_mode = 1u;
                            add_buf_fact(bf);
                        } else if (sk == SlotKind::srv) {
                            // D3D12 SRV image descriptors (hw_descriptors.cpp encode_image_srv_descriptor):
                            // sq_type is exact for all SRV Texture* kinds (0 mismatches across live gameplay captures;
                            // UAV Texture2DArray is intentionally excluded because 2D UAV views can bind there), and
                            // ImgGetResinfo handles null descriptors {0..0} via w1 format==0 independently of
                            // desc_type. Non-array TextureCube additionally guarantees is_cube_array == false
                            // (including null {0..0}).
                            uint8_t sq_type = 0;
                            bool known_non_array_cube = false;
                            switch (matched->kind) {
                            case PsvResourceKind::texture_1d:
                                sq_type = 8u;
                                break;
                            case PsvResourceKind::texture_2d:
                                sq_type = 9u;
                                break;
                            case PsvResourceKind::texture_3d:
                                sq_type = 10u;
                                break;
                            case PsvResourceKind::texture_cube:
                                sq_type = 11u;
                                known_non_array_cube = true;
                                break;
                            case PsvResourceKind::texture_1d_array:
                                sq_type = 12u;
                                break;
                            case PsvResourceKind::texture_2d_array:
                                sq_type = 13u;
                                break;
                            case PsvResourceKind::texture_2d_ms:
                                sq_type = 14u;
                                break;
                            case PsvResourceKind::texture_2d_ms_array:
                                sq_type = 15u;
                                break;
                            case PsvResourceKind::texture_cube_array:
                                sq_type = 11u;
                                break;
                            default:
                                break;
                            }
                            if (sq_type) {
                                RootImageMetaFact imf{};
                                imf.root_table = uint8_t(ti);
                                imf.field_mask = kImgMetaDescType | (known_non_array_cube ? kImgMetaCubeArray : 0u);
                                imf.byte_offset = uint16_t(byte_off);
                                imf.root_dword = uint16_t(tbl.dword);
                                imf.is_cube_array = false;
                                imf.desc_type = sq_type;
                                add_img_meta_fact(imf);
                            }
                        }
                    }
                }
                if (!merged_buf_facts.empty()) {
                    merged_buf_facts = ir::mem::canonicalize_root_buffer_meta(merged_buf_facts);
                    buf_facts_span = merged_buf_facts;
                }
                if (!merged_img_meta_facts.empty()) {
                    merged_img_meta_facts = ir::image::canonicalize_root_image_meta(merged_img_meta_facts);
                    img_meta_span = merged_img_meta_facts;
                }
            }
        }
        if (keys_only)
            return true;
        if (direct_out)
            return run_dual(f.code, stage_of(f.stage_byte), f.wave, out, *direct_out, *direct_same_as_generic, &parts,
                            eff_dual_cbv_ubo, eff_dual_buf_ssbo, canonical_img_facts, buf_facts_span, img_meta_span);
        if (qsm_out)
            return run_qsm_pair(f.code, stage_of(f.stage_byte), f.wave, out, *qsm_out, *qsm_ok, &parts, canonical_img_facts,
                                buf_facts_span, img_meta_span);
        return run(f.code, stage_of(f.stage_byte), f.wave, out, &parts, false, canonical_img_facts, buf_facts_span,
                   img_meta_span);
    }
};

Translator::Translator() : impl_(std::make_unique<Impl>()) {}
Translator::~Translator() = default;

bool Translator::translate(const Input& in, Output& out) {
    return impl_->translate_container(in, out, nullptr, nullptr, false, false);
}

bool Translator::translate_qsm_pair(const Input& in, Output& out, Output& qsm_out, bool& qsm_ok) {
    Input q = in;
    q.quad_sample_mask = true;
    qsm_out = {};
    qsm_ok = false;
    if (in.quad_sample_mask) { // not a pair: both translations as translate() makes them
        const bool ok = impl_->translate_container(in, out, nullptr, nullptr, false, false);
        qsm_ok = impl_->translate_container(q, qsm_out, nullptr, nullptr, false, false);
        return ok;
    }
    // The sibling's keys (and any refusal made before translation, which does not depend on quad_sample_mask).
    if (!impl_->translate_container(q, qsm_out, nullptr, nullptr, false, false, nullptr, nullptr, /*keys_only=*/true)) {
        qsm_out = {};
        qsm_ok = impl_->translate_container(q, qsm_out, nullptr, nullptr, false, false);
        return impl_->translate_container(in, out, nullptr, nullptr, false, false);
    }
    const bool ok = impl_->translate_container(in, out, nullptr, nullptr, false, false, &qsm_out, &qsm_ok);
    if (!ok && !qsm_ok && qsm_out.refusal.reason == Reason::none) {
        // refused before the shared front end ran (not expected: nothing before it reads quad_sample_mask): the
        // sibling on its own
        qsm_out = {};
        qsm_ok = impl_->translate_container(q, qsm_out, nullptr, nullptr, false, false);
    }
    return ok;
}

bool Translator::translate_dual(const Input& generic_in, bool auto_cbv_ubo, bool auto_buf_ssbo, Output& generic_out,
                                Output& direct_out, bool& direct_same_as_generic) const {
    return impl_->translate_container(generic_in, generic_out, &direct_out, &direct_same_as_generic, auto_cbv_ubo,
                                      auto_buf_ssbo);
}

bool Translator::translate_code(std::span<const uint8_t> code, Stage stage, int wave, Output& out,
                                bool device_flushes_denormals, bool loop_guard, uint32_t subgroup_size, bool device_fma,
                                bool device_contracts_const_mul, bool exact_intersection, bool device_float16,
                                bool device_float16_szinp, const Input& switches) {
    out.key[0] = hash64(code, facts_seed(0x636f6465, {device_flushes_denormals, loop_guard, subgroup_size, device_fma,
                                                      device_contracts_const_mul, exact_intersection, device_float16,
                                                      device_float16_szinp, switches.debug.output_hash()}));
    out.key[1] = hash64(code, uint64_t(stage) << 8 | uint64_t(wave));
    out.key[0] = mix_input_switches(out.key[0], code, switches);
    EmitInput parts;
    parts.shell = Shell::compute;
    parts.device_flushes_denormals = device_flushes_denormals;
    parts.device_fma = device_fma;
    parts.device_float16 = device_float16;
    parts.device_float16_szinp = device_float16_szinp;
    parts.device_contracts_const_mul = device_contracts_const_mul;
    parts.loop_guard = loop_guard;
    parts.subgroup_size = subgroup_size;
    parts.exact_intersection = exact_intersection;
    copy_input_switches(parts, switches);
    return impl_->run(code, stage, wave, out, &parts);
}

bool Translator::translate_structure(std::span<const uint8_t> code, int wave, Output& out) {
    out.key[0] = out.key[1] = 0;
    return impl_->run(code, Stage::compute, wave, out, nullptr, true);
}

bool Translator::rect_list_stage(const std::vector<Element>& vs_outputs, Output& out) {
    return emit_rect_stage(vs_outputs, out);
}

bool inspect_override_container(std::span<const uint8_t> container_bytes, uint32_t payload,
                                uint32_t device_subgroup_size, std::span<const uint32_t> override_spirv,
                                const Description& exp_desc, Description& out_desc, Refusal& out_refusal) {
    out_desc = {};
    out_refusal = {};
    auto refuse = [&](Reason r, std::string detail) {
        out_desc = {};
        out_refusal = {r, 0, {}, std::move(detail)};
        return false;
    };
    Container container;
    std::string why;
    if (!parse_container(container_bytes, container, why))
        return refuse(Reason::bad_container, why);
    // translate_container's payload rule, with the provider's fallback to payload 0 (host translation.cpp)
    if (payload != 0 && payload >= container.fssm.size())
        payload = 0;
    if (payload >= container.fssm.size())
        return refuse(Reason::bad_container, "no FSSM payload " + std::to_string(payload));
    const Fssm& f = container.fssm[payload];
    const Stage stage = stage_of(f.stage_byte);

    ir::OverrideSpirvFacts sf;
    if (!ir::scan_override_spirv(override_spirv, sf, why))
        return refuse(Reason::unsupported_form, "override SPIR-V: " + why);
    uint32_t model = 0;
    switch (stage) {
    case Stage::vertex:
    case Stage::export_vertex:
        model = spv::ModelVertex;
        break;
    case Stage::pixel:
        model = spv::ModelFragment;
        break;
    case Stage::geometry:
        model = spv::ModelGeometry;
        break;
    case Stage::mesh:
        model = 5365; // MeshEXT
        break;
    case Stage::compute:
        model = spv::ModelGLCompute;
        break;
    }
    if (sf.entry_points != 1 || sf.model != model)
        return refuse(Reason::unsupported_stage, "override entry point (model " + std::to_string(sf.model) + ", " +
                                                     std::to_string(sf.entry_points) +
                                                     " entry points) is not the container's stage (model " +
                                                     std::to_string(model) + ")");

    Description& D = out_desc;
    D.stage = stage;
    const auto priv = container.part(fourcc("PRIV"));
    const bool builder = stage == Stage::compute && priv.empty();
    if (stage == Stage::compute) {
        // translate_container's compute launch checks: RSRC2 (FSSM +0x138) and the group (+0x13c).
        auto u32at = [&](size_t o) {
            uint32_t v = 0;
            if (o + 4 <= f.blob.size())
                memcpy(&v, f.blob.data() + o, 4);
            return v;
        };
        const uint32_t rsrc2 = u32at(0x138);
        const uint32_t group[3] = {u32at(0x13c), u32at(0x140), u32at(0x144)};
        const uint32_t threads = group[0] * group[1] * group[2];
        if (!builder) {
            if (threads == 0 || threads > 1024 || group[2] > 64)
                return refuse(Reason::unsupported_stage, "a compute group of " + std::to_string(group[0]) + "x" +
                                                             std::to_string(group[1]) + "x" + std::to_string(group[2]));
        } else {
            if (((rsrc2 >> 1) & 31) != 4 || ((rsrc2 >> 7) & 7) != 1 || ((rsrc2 >> 11) & 3) != 0)
                return refuse(Reason::unsupported_stage,
                              "a compute launch other than the builder's (RSRC2 " + std::to_string(rsrc2) + ")");
            if (group[0] == 0 || group[1] != 1 || group[2] != 1 || group[0] > 1024)
                return refuse(Reason::unsupported_stage, "a compute group that is not one-dimensional");
            // the builder shell's launch (shell_builder.cpp): the root table's address and the dispatch block
            D.launch = Launch::root_table;
            D.reads_thread_counts = true;
            D.param_dwords = 2;
            D.push_constant_bytes = 80;
        }
        for (int k = 0; k < 3; k++)
            D.console_group[k] = group[k];
    }
    if (!builder) {
        RootSig rs;
        std::vector<SigElement> isg, osg;
        if (priv.empty() || !parse_root_signature(priv, rs, why) ||
            !parse_signature(container.part(fourcc("ISG1")), isg, why) ||
            !parse_signature(container.part(fourcc("OSG1")), osg, why))
            return refuse(Reason::bad_container, priv.empty() ? "no PRIV part" : why);
        // describe_root (shell_vertex.cpp) and the compute and pixel shells' own lines
        D.root_signature_key = rs.key;
        D.param_dwords = uint32_t(rs.dwords.size());
        D.push_constant_bytes = 16 + 4 * D.param_dwords;
        D.launch = Launch::registers;
        D.reads_thread_counts = false;
        std::vector<ParamSlot> slots;
        if (stage == Stage::vertex || stage == Stage::mesh || stage == Stage::pixel)
            if (!param_slots(f.blob, stage == Stage::pixel, stage == Stage::pixel ? isg : osg, slots, why))
                return refuse(Reason::bad_container, why);
        EmitInput parts;
        Output shape;
        if (stage == Stage::mesh) {
            if (!mesh_shape(container.part(fourcc("PSV0")), f, parts, shape))
                return refuse(shape.refusal.reason, shape.refusal.detail);
            for (int k = 0; k < 3; k++)
                D.console_group[k] = parts.group[k];
            D.mesh_topology = 2; // triangles, as PSV0 states
            D.mesh_max_vertices = sf.output_vertices ? sf.output_vertices : parts.mesh_max_vertices;
            D.mesh_max_primitives = sf.output_primitives ? sf.output_primitives : parts.mesh_max_primitives;
        }
        if (stage == Stage::geometry && !gs_shape(container.part(fourcc("PSV0")), parts, shape))
            return refuse(shape.refusal.reason, shape.refusal.detail);
        ir::describe_override_interface(stage, slots, isg, osg, sf, D);
    }

    D.extensions = sf.extensions;
    D.features = sf.features;
    D.shared_bytes = sf.workgroup_bytes;
    if (exp_desc.wave_groups < 1 || exp_desc.wave_groups > 64 ||
        (exp_desc.wave_groups > 1 && (stage != Stage::compute || builder)))
        return refuse(Reason::unsupported_form, "override .desc wave_groups " + std::to_string(exp_desc.wave_groups) +
                                                    " for a program that is not an ordinary compute program");
    D.wave_groups = exp_desc.wave_groups;
    if (stage == Stage::compute || stage == Stage::mesh) {
        if (!sf.local_size)
            return refuse(Reason::unsupported_form, "override SPIR-V declares no LocalSize");
        for (int k = 0; k < 3; k++)
            D.workgroup[k] = sf.local[k];
        // The shells' convergent form (shell_compute.cpp, shell_builder.cpp, shell_mesh.cpp; wave_mode.cpp): a wave64
        // program asks for 64-lane subgroups only where the device's are 64 lanes, else for 32.
        // VUID-VkPipelineShaderStageCreateInfo-flags-02757: REQUIRE_FULL_SUBGROUPS_BIT requires LocalSize.x to be a
        // multiple of requiredSubgroupSize (not merely LocalSize.x * y * z).
        uint32_t required = sf.subgroup_size_mode;
        const uint32_t sg = device_subgroup_size ? device_subgroup_size : 32u;
        if (!required && sg >= 32 && (sf.uniform_control_flow || sf.group_non_uniform))
            required = sg >= 64 && f.wave == 64 ? 64u : 32u;
        if (required) {
            D.required_subgroup_size = required;
            D.full_subgroups = sf.local[0] > 0 && sf.local[0] % required == 0;
        }
    }
    D.has_global_store = sf.psb_store;
    D.all_addresses_from_descriptors = false; // no provenance analysis of the override: barriers stay conservative
    D.has_sw_bvh_intersect = false;
    D.has_sw_tlas_header_load = false;
    return true;
}

} // namespace xlat
