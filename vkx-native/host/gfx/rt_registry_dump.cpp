// Lazy Vulkan memory-requirement resolution, atomic JSON dump, and stop-report summary for host::gfx::RtRegistry.

#include "gfx/rt_registry.h"
#include "os/file.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <fstream>

namespace host::gfx {

namespace {

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (unsigned char c : s) {
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (c < 0x20 || c >= 0x7f) {
                char buf[8];
                std::snprintf(buf, sizeof buf, "\\u%04x", unsigned(c));
                out += buf;
            } else {
                out.push_back(char(c));
            }
            break;
        }
    }
    return out;
}

const char* pool_kind_name(RtPoolKind k) noexcept {
    return k == RtPoolKind::RtPool ? "rt_pool" : "placed_alias";
}

const char* res_kind_name(RtResourceKind k) noexcept {
    return k == RtResourceKind::Texture ? "texture" : "buffer";
}

} // namespace

void RtRegistry::populate_planned_memory_reqs(const RtPlannedReqsResolver* resolver_override) {
    struct WorkItem {
        uint64_t guest_obj = 0;
        RtResourceKind res_kind = RtResourceKind::Texture;
        D3D12ResourceDesc desc{};
        uint64_t bytes = 0;
    };
    RtPlannedReqsResolver res{};
    std::vector<WorkItem> work;
    {
        os::CheckedLockGuard lock(mu_);
        res = resolver_override ? *resolver_override : planned_resolver_;
        if (!res.query_image && !res.query_buffer)
            return;
        for (const auto& [obj, rec] : targets_) {
            if (rec.planned_reqs_valid || !rec.has_d3d_desc)
                continue;
            if (rec.res_kind == RtResourceKind::Texture && res.query_image) {
                work.push_back({obj, rec.res_kind, rec.d3d_desc, rec.guest_bytes});
            } else if (rec.res_kind == RtResourceKind::Buffer && res.query_buffer && rec.guest_bytes > 0) {
                work.push_back({obj, rec.res_kind, rec.d3d_desc, rec.guest_bytes});
            }
        }
    }
    if (work.empty())
        return;

    std::vector<std::pair<uint64_t, RtPlannedMemoryReqs>> resolved;
    resolved.reserve(work.size());
    for (const WorkItem& w : work) {
        RtPlannedMemoryReqs reqs{};
        if (w.res_kind == RtResourceKind::Texture)
            res.query_image(res.user_ctx, w.desc, reqs);
        else
            res.query_buffer(res.user_ctx, w.bytes, reqs);
        resolved.emplace_back(w.guest_obj, reqs);
    }

    os::CheckedLockGuard lock(mu_);
    for (const auto& [obj, reqs] : resolved) {
        auto it = targets_.find(obj);
        if (it != targets_.end() && !it->second.planned_reqs_valid) {
            it->second.planned = reqs;
            it->second.planned_reqs_valid = true;
        }
    }
}

bool RtRegistry::try_populate_planned_memory_reqs(const RtPlannedReqsResolver* resolver_override) {
    struct WorkItem {
        uint64_t guest_obj = 0;
        RtResourceKind res_kind = RtResourceKind::Texture;
        D3D12ResourceDesc desc{};
        uint64_t bytes = 0;
    };
    RtPlannedReqsResolver res{};
    std::vector<WorkItem> work;
    {
        if (!mu_.try_lock())
            return false;
        os::CheckedUniqueLock lock(mu_, std::adopt_lock);
        res = resolver_override ? *resolver_override : planned_resolver_;
        if (!res.query_image && !res.query_buffer)
            return true;
        for (const auto& [obj, rec] : targets_) {
            if (rec.planned_reqs_valid || !rec.has_d3d_desc)
                continue;
            if (rec.res_kind == RtResourceKind::Texture && res.query_image) {
                work.push_back({obj, rec.res_kind, rec.d3d_desc, rec.guest_bytes});
            } else if (rec.res_kind == RtResourceKind::Buffer && res.query_buffer && rec.guest_bytes > 0) {
                work.push_back({obj, rec.res_kind, rec.d3d_desc, rec.guest_bytes});
            }
        }
    }
    if (work.empty())
        return true;

    std::vector<std::pair<uint64_t, RtPlannedMemoryReqs>> resolved;
    resolved.reserve(work.size());
    for (const WorkItem& w : work) {
        RtPlannedMemoryReqs reqs{};
        if (w.res_kind == RtResourceKind::Texture)
            res.query_image(res.user_ctx, w.desc, reqs);
        else
            res.query_buffer(res.user_ctx, w.bytes, reqs);
        resolved.emplace_back(w.guest_obj, reqs);
    }

    if (!mu_.try_lock())
        return false;
    os::CheckedUniqueLock lock(mu_, std::adopt_lock);
    for (const auto& [obj, reqs] : resolved) {
        auto it = targets_.find(obj);
        if (it != targets_.end() && !it->second.planned_reqs_valid) {
            it->second.planned = reqs;
            it->second.planned_reqs_valid = true;
        }
    }
    return true;
}

bool RtRegistry::write_dump(const std::string& path, const RtDumpContext* ctx_override,
                            const RtPlannedReqsResolver* resolver_override) {
    populate_planned_memory_reqs(resolver_override);
    os::CheckedLockGuard lock(mu_);
    if (ctx_override)
        dump_ctx_ = *ctx_override;
    const std::string target_path = path.empty() ? dump_path_ : path;
    if (target_path.empty())
        return false;
    return write_dump_locked(target_path, dump_ctx_);
}

bool RtRegistry::try_write_dump(const std::string& path, const RtDumpContext* ctx_override,
                                const RtPlannedReqsResolver* resolver_override) {
    if (!try_populate_planned_memory_reqs(resolver_override))
        return false;
    if (!mu_.try_lock())
        return false;
    os::CheckedUniqueLock lock(mu_, std::adopt_lock);
    if (ctx_override)
        dump_ctx_ = *ctx_override;
    const std::string target_path = path.empty() ? dump_path_ : path;
    if (target_path.empty())
        return false;
    return write_dump_locked(target_path, dump_ctx_);
}

bool RtRegistry::write_dump_locked(const std::string& path, const RtDumpContext& ctx) const {
    const std::string tmp_path = path + ".tmp";
    std::ofstream out(tmp_path, std::ios::out | std::ios::trunc);
    if (!out)
        return false;

    std::vector<const RtTargetRecord*> ordered;
    ordered.reserve(targets_.size());
    for (const auto& [_, rec] : targets_)
        ordered.push_back(&rec);
    std::sort(ordered.begin(), ordered.end(),
              [](const RtTargetRecord* a, const RtTargetRecord* b) { return a->id < b->id; });

    uint64_t console_peak_sum = 0;
    uint64_t console_va_sum = 0;
    for (const PoolRange& pr : pool_ranges_) {
        console_peak_sum += pr.console_peak_bytes;
        console_va_sum += pr.size;
    }

    out << "{\n";
    out << "  \"schema_version\": 2,\n";
    out << "  \"device_name\": \"" << json_escape(ctx.device_name) << "\",\n";
    out << "  \"display_width\": " << ctx.display_width << ",\n";
    out << "  \"display_height\": " << ctx.display_height << ",\n";
    out << "  \"commit_count\": " << commit_count_ << ",\n";
    out << "  \"decommit_count\": " << decommit_count_ << ",\n";
    out << "  \"console_peak_bytes\": " << console_peak_sum << ",\n";
    out << "  \"console_va_total_bytes\": " << console_va_sum << ",\n";
    out << "  \"host_current_backing_bytes\": " << ctx.host_current_backing_bytes << ",\n";
    out << "  \"host_current_logical_bytes\": " << ctx.host_current_logical_bytes << ",\n";

    out << "  \"pools\": [\n";
    for (size_t i = 0; i < pool_ranges_.size(); ++i) {
        const PoolRange& pr = pool_ranges_[i];
        char base_hex[32];
        std::snprintf(base_hex, sizeof base_hex, "0x%" PRIx64, pr.base);
        out << "    {\"pool_index\": " << pr.pool_index << ", \"base\": \"" << base_hex
            << "\", \"size_bytes\": " << pr.size << ", \"console_peak_bytes\": " << pr.console_peak_bytes << "}"
            << (i + 1 < pool_ranges_.size() ? "," : "") << "\n";
    }
    out << "  ],\n";

    out << "  \"targets\": [\n";
    for (size_t i = 0; i < ordered.size(); ++i) {
        const RtTargetRecord& t = *ordered[i];
        char obj_hex[32], va_hex[32], key_hex[32];
        std::snprintf(obj_hex, sizeof obj_hex, "0x%" PRIx64, t.guest_obj);
        std::snprintf(va_hex, sizeof va_hex, "0x%" PRIx64, t.guest_va);
        std::snprintf(key_hex, sizeof key_hex, "0x%" PRIx64, t.metadata_key);

        out << "    {\n";
        out << "      \"id\": " << t.id << ",\n";
        out << "      \"guest_obj\": \"" << obj_hex << "\",\n";
        out << "      \"name\": \"" << json_escape(t.name) << "\",\n";
        out << "      \"metadata_key\": \"" << key_hex << "\",\n";
        out << "      \"pool_kind\": \"" << pool_kind_name(t.pool_kind) << "\",\n";
        out << "      \"resource_kind\": \"" << res_kind_name(t.res_kind) << "\",\n";
        out << "      \"pool_index\": " << t.pool_index << ",\n";
        out << "      \"node_index\": " << t.node_index << ",\n";
        out << "      \"committed\": " << (t.committed ? "true" : "false") << ",\n";
        out << "      \"guest_va\": \"" << va_hex << "\",\n";
        out << "      \"image_id\": " << t.image_id << ",\n";
        out << "      \"dims\": {\"width\": " << t.width << ", \"height\": " << t.height
            << ", \"depth_or_array\": " << t.depth_or_array << ", \"mips\": " << t.mips
            << ", \"samples\": " << t.samples << ", \"dimension\": " << unsigned(t.dimension)
            << ", \"element_count\": " << t.element_count << ", \"element_stride\": " << t.element_stride << "},\n";
        out << "      \"dxgi_format\": " << t.dxgi_format << ",\n";
        out << "      \"vk_format\": " << t.planned.vk_format << ",\n";
        out << "      \"usage\": {\"bind_flags\": " << t.bind_flags << ", \"resource_flags\": " << t.resource_flags
            << ", \"usage_flags\": " << t.usage_flags << ", \"d3d_flags\": " << t.d3d_flags
            << ", \"vk_usage\": " << t.planned.vk_usage << ", \"vk_create_flags\": " << t.planned.vk_create_flags
            << "},\n";
        out << "      \"bytes\": {\"console_aligned\": " << t.console_bytes << ", \"guest\": " << t.guest_bytes
            << ", \"card_alias_bytes\": " << t.planned.alias_size
            << ", \"card_alias_alignment\": " << t.planned.alias_alignment
            << ", \"card_memory_type_bits\": " << t.planned.memory_type_bits
            << ", \"card_requires_dedicated\": " << (t.planned.requires_dedicated ? "true" : "false")
            << ", \"card_prefers_dedicated\": " << (t.planned.prefers_dedicated ? "true" : "false")
            << ", \"planned_offset\": " << t.planned_offset
            << ", \"planned_group\": " << (t.planned_dedicated ? -1 : int64_t(t.planned_group_index))
            << ", \"planned_shares_memory\": " << (t.planned_shares_memory ? "true" : "false") << "},\n";
        out << "      \"has_lifetime\": " << (t.has_lifetime ? "true" : "false") << ",\n";
        out << "      \"first\": " << t.first_phase << ",\n";
        out << "      \"last\": " << t.last_phase << ",\n";
        const uint32_t obs_min =
            t.slot ? t.slot->observed_min_phase.load(std::memory_order_relaxed) : t.observed_min_phase;
        const uint32_t obs_max =
            t.slot ? t.slot->observed_max_phase.load(std::memory_order_relaxed) : t.observed_max_phase;
        const uint64_t acc_cnt = t.slot ? t.slot->access_count.load(std::memory_order_relaxed) : t.access_count;
        out << "      \"observed_first\": " << (obs_min == UINT32_MAX ? -1 : int64_t(obs_min)) << ",\n";
        out << "      \"observed_last\": " << (obs_min == UINT32_MAX ? -1 : int64_t(obs_max)) << ",\n";
        out << "      \"access_count\": " << acc_cnt << ",\n";
        out << "      \"alias_set\": [";
        for (size_t k = 0; k < t.declared_aliases.size(); ++k) {
            char ahex[32];
            std::snprintf(ahex, sizeof ahex, "0x%" PRIx64, t.declared_aliases[k]);
            out << "\"" << ahex << "\"" << (k + 1 < t.declared_aliases.size() ? ", " : "");
        }
        out << "]\n";
        out << "    }" << (i + 1 < ordered.size() ? "," : "") << "\n";
    }
    out << "  ]\n";
    out << "}\n";
    out.flush();
    if (!out.good()) {
        std::remove(tmp_path.c_str());
        return false;
    }
    out.close();
    if (host::os::rename_path(tmp_path, path, /*replace=*/true) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }
    return true;
}

std::string RtRegistry::format_stop_summary_from_stats(const RtRegistryStats& rs, uint64_t host_current_backing_bytes) {
    if (rs.hooks_bound == 0 && rs.hooks_failed == 0 && rs.total_targets == 0 && rs.total_mismatches() == 0)
        return {};
    std::string hook_status;
    if (rs.partially_bound) {
        hook_status = " (PARTIAL failed=" + std::to_string(rs.hooks_failed);
        if (!rs.failed_hook_names.empty()) {
            hook_status += ":";
            for (size_t i = 0; i < rs.failed_hook_names.size(); ++i) {
                hook_status += (i ? "," : " ");
                hook_status += rs.failed_hook_names[i];
            }
        }
        hook_status += ")";
    }
    char buf[1792];
    std::snprintf(
        buf, sizeof buf,
        "rt_registry: hooks=%u/%u%s commits=%" PRIu64 " decommits=%" PRIu64 " targets=%" PRIu64 " (tex=%" PRIu64
        " buf=%" PRIu64 " placed_alias=%" PRIu64 " committed=%" PRIu64
        ") plan(groups=%u ded=%u alias_img=%u non_alias_img=%u bufs=%u shared_pairs=%" PRIu64
        " logical=%.1f MiB lb=%.1f MiB planned=%.1f MiB console_peak=%.1f MiB "
        "total_backing=%.1f MiB) slot70_hits=%" PRIu64 " accesses=%" PRIu64 "(checked=%" PRIu64 " no_pass=%" PRIu64
        "[ctx_unset=%" PRIu64 " no_owner=%" PRIu64 "]) raw_va_pool=%" PRIu64 "(buf=%" PRIu64 " tex=%" PRIu64
        " unattr=%" PRIu64 ") pool_check(reads=%" PRIu64 " writes=%" PRIu64 " discards=%" PRIu64 " desc_scans=%" PRIu64
        " srv=%" PRIu64 " uav=%" PRIu64 " buf_uav=%" PRIu64 " ool_reads=%" PRIu64 " no_pass_reads=%" PRIu64
        " hazards=%" PRIu64 "[decl=%" PRIu64 " undecl=%" PRIu64 " in_lt=%" PRIu64 " ool=%" PRIu64
        " distinct=%zu]) mismatches(untracked_rt=%" PRIu64 "/%" PRIu64 " untracked_placed=%" PRIu64 "/%" PRIu64
        " asym=%" PRIu64 "/%" PRIu64 " live_overlap=%" PRIu64 "/%" PRIu64 " lifetime=%" PRIu64 "/%" PRIu64
        " raw_va=%" PRIu64 "/%" PRIu64 " dim_split=%" PRIu64 "/%" PRIu64 ") dump=%s",
        rs.hooks_bound, rs.hooks_expected, hook_status.c_str(), rs.commit_count, rs.decommit_count, rs.total_targets,
        rs.rt_pool_textures, rs.rt_pool_buffers, rs.placed_alias_textures, rs.committed_targets, rs.planned_group_count,
        rs.planned_dedicated_count, rs.planned_aliased_images, rs.planned_unaliased_images, rs.planned_buffers,
        rs.planned_total_shared_pairs, rs.planned_logical_sum_bytes / 1048576.0,
        rs.planned_chromatic_lb_bytes / 1048576.0, rs.planned_total_bytes / 1048576.0,
        rs.console_peak_bytes / 1048576.0, host_current_backing_bytes / 1048576.0, rs.slot70_registry_hits,
        rs.target_accesses, rs.lifetime_checks, rs.accesses_without_pass_id, rs.accesses_no_pass_ctx_unset,
        rs.accesses_no_pass_no_owner_ctx, rs.raw_va_pool_refs, rs.raw_va_attributed_buffers,
        rs.raw_va_attributed_textures, rs.mismatch(RtMismatchKind::UnattributedRawVa), rs.pool_alias_reads,
        rs.pool_alias_writes, rs.pool_alias_discards, rs.pool_alias_desc_scans, rs.pool_alias_desc_srv_reads,
        rs.pool_alias_desc_uav_writes, rs.pool_alias_buf_uav_writes, rs.pool_alias_out_of_lifetime_reads,
        rs.pool_alias_reads_no_pass, rs.pool_alias_hazards, rs.pool_alias_hazards_declared,
        rs.pool_alias_hazards_undeclared, rs.pool_alias_hazards_in_lifetime, rs.pool_alias_hazards_out_of_lifetime,
        rs.hazard_sites.size(), rs.mismatch(RtMismatchKind::UntrackedRtPoolImage), rs.rt_pool_images_created,
        rs.mismatch(RtMismatchKind::UntrackedPlacedAliasImage), rs.placed_alias_images_created,
        rs.mismatch(RtMismatchKind::AliasAsymmetric), rs.checked(RtMismatchKind::AliasAsymmetric),
        rs.mismatch(RtMismatchKind::AliasLiveOverlap), rs.checked(RtMismatchKind::AliasLiveOverlap),
        rs.mismatch(RtMismatchKind::LifetimeViolation), rs.lifetime_checks,
        rs.mismatch(RtMismatchKind::UnattributedRawVa), rs.raw_va_pool_refs,
        rs.mismatch(RtMismatchKind::RenderDimFloorCeilSplit), rs.checked(RtMismatchKind::RenderDimFloorCeilSplit),
        rs.dump_path.empty() ? "-" : rs.dump_path.c_str());
    std::string out(buf);
    if (!rs.hazard_sites.empty()) {
        out += "\n  pool_alias_hazard_sites:";
        for (const auto& [key, cnt] : rs.hazard_sites) {
            out += "\n    ";
            out += key;
            out += " count=";
            out += std::to_string(cnt);
        }
        if (rs.hazard_sites_overflow > 0) {
            out += "\n    (+";
            out += std::to_string(rs.hazard_sites_overflow);
            out += " additional distinct hazard occurrences beyond cap)";
        }
    }
    if (!rs.no_pass_ctx_unset_sites.empty()) {
        out += "\n  no_pass_ctx_unset_sites:";
        const size_t lim = std::min<size_t>(rs.no_pass_ctx_unset_sites.size(), 8);
        for (size_t i = 0; i < lim; ++i) {
            out += " ";
            out += rs.no_pass_ctx_unset_sites[i].first;
            out += "=";
            out += std::to_string(rs.no_pass_ctx_unset_sites[i].second);
        }
    }
    if (!rs.first_no_pass_ctx_unset.empty()) {
        out += "\n  first_no_pass_ctx_unset: ";
        out += rs.first_no_pass_ctx_unset;
    }
    if (!rs.first_raw_va_texture.empty()) {
        out += "\n  first_raw_va_texture: ";
        out += rs.first_raw_va_texture;
    }
    if (!rs.out_of_lifetime_read_sites.empty()) {
        out += "\n  out_of_lifetime_read_sites:";
        const size_t lim = std::min<size_t>(rs.out_of_lifetime_read_sites.size(), 16);
        for (size_t i = 0; i < lim; ++i) {
            out += "\n    ";
            out += rs.out_of_lifetime_read_sites[i].first;
            out += " count=";
            out += std::to_string(rs.out_of_lifetime_read_sites[i].second);
        }
    }
    if (!rs.first_out_of_lifetime_read.empty()) {
        out += "\n  first_out_of_lifetime_read: ";
        out += rs.first_out_of_lifetime_read;
    }
    if (rs.total_mismatches() > 0)
        out += rs.mismatches.format_offender_lines(&rt_mismatch_kind_name);
    return out;
}

std::string RtRegistry::format_stop_summary(uint64_t host_current_backing_bytes) const {
    return format_stop_summary_from_stats(stats(), host_current_backing_bytes);
}

bool RtRegistry::try_format_stop_summary(uint64_t host_current_backing_bytes, std::string& out) const {
    RtRegistryStats rs{};
    if (!try_stats(rs))
        return false;
    out = format_stop_summary_from_stats(rs, host_current_backing_bytes);
    return true;
}

} // namespace host::gfx
