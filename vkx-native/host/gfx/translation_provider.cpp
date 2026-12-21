#include "gfx/translation_provider.h"
#include "gfx/prepare_stats.h"
#include "gfx/d3d12_xs.h"
#include "gfx/memory/compile_activity.h"
#include "gfx/rtx_compat.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "gfx/gfx_abi.h"

namespace host::gfx {

namespace {
std::mutex g_provider_mutex;
TranslationProvider g_provider;
std::atomic<bool> g_has_pass_over_query{false};
std::mutex g_pass_over_mutex;
PassOverQuery g_pass_over_query;
std::mutex g_ids_mutex;
std::unordered_map<uint32_t, std::vector<uint64_t>> g_ids; // a translation's program_id -> the programs' hashes
[[noreturn]] void stop_seam(const char* what, uint64_t a, uint64_t b) {
    char buf[240];
    std::snprintf(buf, sizeof buf, "%s (0x%llx, 0x%llx)", what, static_cast<unsigned long long>(a),
                  static_cast<unsigned long long>(b));
    stop_loudly(buf, 0);
}
} // namespace

void set_translation_provider(TranslationProvider provider) {
    std::lock_guard<std::mutex> lock(g_provider_mutex);
    g_provider = std::move(provider);
}

void set_pass_over_query(PassOverQuery query) {
    std::lock_guard<std::mutex> lock(g_pass_over_mutex);
    g_pass_over_query = std::move(query);
    g_has_pass_over_query.store(static_cast<bool>(g_pass_over_query), std::memory_order_release);
}

bool pass_over_query_active() noexcept {
    return g_has_pass_over_query.load(std::memory_order_acquire);
}

bool is_program_passed_over(uint64_t program_hash) noexcept {
    if (__builtin_expect(!g_has_pass_over_query.load(std::memory_order_acquire), 1))
        return false;
    PassOverQuery q;
    {
        std::lock_guard<std::mutex> lock(g_pass_over_mutex);
        q = g_pass_over_query;
    }
    return q && q(program_hash);
}

void remember_program_id(uint32_t id, uint64_t program_hash) {
    if (!id)
        return;
    std::lock_guard<std::mutex> lock(g_ids_mutex);
    std::vector<uint64_t>& v = g_ids[id];
    if (std::find(v.begin(), v.end(), program_hash) == v.end())
        v.push_back(program_hash);
}

bool find_translation(uint64_t program_hash, const void* bytes, uint64_t size, const TranslationContext& context,
                      ProgramTranslation& out) {
    if (__builtin_expect(is_program_passed_over(program_hash), 0)) {
        out.refusal = kPassOverRefusalMessage;
        return false;
    }
    TranslationProvider p;
    {
        std::lock_guard<std::mutex> lock(g_provider_mutex);
        p = g_provider;
    }
    if (!p)
        return false;
    {
        const prepare_stats::Scope timed(prepare_stats::Bucket::translate);
        // A CPU translation counts as shader work, like a driver compile: the title's hang detector is fed while it
        // runs. When the binaries restore from the store after a translator change, translation is the only work left
        // on the title's thread (from a player's RTX 3080 patch).
        const memory::ScopedCompileActivity activity;
        if (!p(program_hash, bytes, size, context, out))
            return false;
    }
    // Apply after the provider cache returns a private copy and before any
    // pipeline content hash is calculated. Never mutate the shared translation.
    if (out.stage == ProgramStage::Compute && !out.native_abi &&
        rtx_compat::has_vote_fix(program_hash) &&
        runtime_config().vk.rtx_compat && !runtime_config().vk.diag.shader_is_overridden(program_hash)) {
        const bool changed = rtx_compat::simplify_vote(program_hash, out.spirv);
        std::fprintf(stderr, "vkx: RTX compute vote program=%016llx matched=%d\n",
                     static_cast<unsigned long long>(program_hash), int(changed));
    }
    remember_program_id(out.program_id, program_hash);
    return true;
}

std::string program_for_id(uint32_t id) {
    char buf[64];
    std::lock_guard<std::mutex> lock(g_ids_mutex);
    auto it = g_ids.find(id);
    if (it == g_ids.end()) {
        std::snprintf(buf, sizeof buf, "program id 0x%08x, given to no program", id);
        return buf;
    }
    std::string s = "program";
    for (size_t k = 0; k < it->second.size(); ++k) {
        std::snprintf(buf, sizeof buf, "%s 0x%016llx", k ? " or" : "", static_cast<unsigned long long>(it->second[k]));
        s += buf;
    }
    std::snprintf(buf, sizeof buf, " (id 0x%08x)", id);
    return s + buf;
}

void require_thread_counts_read(bool by_threads, bool reads_thread_counts, uint32_t list_slot) {
    if (by_threads && !reads_thread_counts)
        stop_seam("dispatch by thread count of a program whose translation does not read the thread counts: its "
                  "lanes past the count would run (list slot, 0)",
                  list_slot, 0);
}

std::string compute_limits_refusal(const ProgramTranslation& t, uint32_t max_shared_bytes, uint32_t min_subgroup,
                                   uint32_t max_subgroup) {
    char buf[200];
    if (t.shared_bytes > max_shared_bytes) {
        std::snprintf(buf, sizeof buf,
                      "compute translation: group-shared bytes over the card's limit (bytes, limit) (0x%x, 0x%x)",
                      t.shared_bytes, max_shared_bytes);
        return buf;
    }
    if (t.required_subgroup_size &&
        (t.required_subgroup_size < min_subgroup || t.required_subgroup_size > max_subgroup ||
         (t.required_subgroup_size & (t.required_subgroup_size - 1)))) {
        std::snprintf(buf, sizeof buf,
                      "compute translation: a required subgroup size the card cannot give (size, max) (0x%x, 0x%x)",
                      t.required_subgroup_size, max_subgroup);
        return buf;
    }
    return {};
}

std::string mesh_limits_refusal(const ProgramTranslation& t, const MeshLimits& m) {
    char buf[200];
    const uint64_t invocations = uint64_t(t.workgroup[0]) * t.workgroup[1] * t.workgroup[2];
    if (invocations == 0 || invocations > m.max_invocations) {
        std::snprintf(buf, sizeof buf, "mesh translation: a workgroup of %llu invocations (the device's limit is %u)",
                      static_cast<unsigned long long>(invocations), m.max_invocations);
        return buf;
    }
    if (t.mesh_max_vertices == 0 || t.mesh_max_vertices > m.max_vertices || t.mesh_max_primitives == 0 ||
        t.mesh_max_primitives > m.max_primitives) {
        std::snprintf(buf, sizeof buf,
                      "mesh translation: outputs of %u vertices and %u primitives (the device's limits are %u, %u)",
                      t.mesh_max_vertices, t.mesh_max_primitives, m.max_vertices, m.max_primitives);
        return buf;
    }
    if (t.shared_bytes > m.max_shared_bytes) {
        std::snprintf(buf, sizeof buf, "mesh translation: %u group-shared bytes (the device's limit is %u)",
                      t.shared_bytes, m.max_shared_bytes);
        return buf;
    }
    if (t.required_subgroup_size &&
        (!m.subgroup_size_control || t.required_subgroup_size < m.min_subgroup ||
         t.required_subgroup_size > m.max_subgroup || (t.required_subgroup_size & (t.required_subgroup_size - 1)))) {
        std::snprintf(buf, sizeof buf, "mesh translation: a required subgroup size of %u, which the device cannot give",
                      t.required_subgroup_size);
        return buf;
    }
    return {};
}

void require_compute_limits(const ProgramTranslation& t, uint32_t max_shared_bytes, uint32_t min_subgroup,
                            uint32_t max_subgroup) {
    if (const std::string why = compute_limits_refusal(t, max_shared_bytes, min_subgroup, max_subgroup); !why.empty())
        stop_loudly(why.c_str(), 0);
}

void require_same_pipeline(bool stored_compute, const std::string& stored, bool compute, const std::string& canonical,
                           uint64_t hash) {
    if (stored_compute != compute || stored != canonical) {
        char buf[400];
        std::snprintf(buf, sizeof buf, "pipeline store: description hash 0x%llx collides: \"%s\" and \"%s\"",
                      static_cast<unsigned long long>(hash), stored.c_str(), canonical.c_str());
        stop_loudly(buf, 0);
    }
}

} // namespace host::gfx
