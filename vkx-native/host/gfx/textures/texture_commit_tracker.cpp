#include "gfx/textures/texture_commit_tracker.h"

#include "os/vm.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>

namespace host::gfx::textures {

namespace {

constexpr uint64_t kFnvOffset = 14695981039346656037ull;
constexpr uint64_t kFnvPrime = 1099511628211ull;
constexpr uint64_t kMaxFullHashBytes = 4ull * 1024ull * 1024ull;
constexpr uint64_t kSplitHashHalfBytes = 2ull * 1024ull * 1024ull;
constexpr size_t kChunkBytes = 64u * 1024u;

inline void fnv1a_update(uint64_t& h, const uint8_t* p, size_t n) noexcept {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, 8);
        h ^= w;
        h *= kFnvPrime;
    }
    for (; i < n; ++i) {
        h ^= p[i];
        h *= kFnvPrime;
    }
}

bool hash_span_safe(uint64_t va, uint64_t bytes, uint64_t& h) noexcept {
    uint8_t buf[kChunkBytes];
    uint64_t off = 0;
    while (off < bytes) {
        const size_t step = static_cast<size_t>(std::min<uint64_t>(bytes - off, kChunkBytes));
        if (!host::os::read_memory(va + off, buf, step))
            return false;
        fnv1a_update(h, buf, step);
        off += step;
    }
    return true;
}

} // namespace

TextureCommitTracker& TextureCommitTracker::instance() noexcept {
    static TextureCommitTracker g_instance;
    return g_instance;
}

void TextureCommitTracker::reset() {
    std::lock_guard<std::mutex> lk(mu_);
    live_by_tex_.clear();
    live_by_gpu_va_.clear();
    host_images_.clear();
    host_images_by_va_.clear();
    h1_places_ = 0;
    h2_creates_ = 0;
    h2_creates_with_pixels_ = 0;
    h4_releases_ = 0;
    h4_matched_releases_ = 0;
    h4_unmatched_releases_ = 0;
    commit_stale_marked_ = 0;
    peak_live_registered_ = 0;
    host_images_slot70_ = 0;
    host_images_slot133_ = 0;
    host_images_matched_h1_ = 0;
    host_images_matched_h2_ = 0;
    host_images_backfilled_slot133_ = 0;
    host_images_unmatched_retired_slot70_ = 0;
    host_images_unmatched_retired_slot133_ = 0;
    unmatched_samples_.clear();
    commit_hashed_ = 0;
    commit_hash_unreadable_ = 0;
    first_use_checked_ = 0;
    first_use_match_ = 0;
    first_use_mismatch_h1_ = 0;
    first_use_mismatch_h2_ = 0;
    first_use_unreadable_ = 0;
    first_use_skipped_unmap_written_ = 0;
    first_use_skipped_no_hash_ = 0;
    hash_mismatch_samples_.clear();
    unmap_redetiles_ = 0;
    unmap_redetile_callers_.clear();
}

bool TextureCommitTracker::hash_guest_bytes(uint64_t cpu_va, uint64_t bytes, uint64_t& out_hash,
                                            uint64_t& out_hashed_bytes) noexcept {
    out_hash = 0;
    out_hashed_bytes = 0;
    if (!cpu_va || !bytes)
        return false;
    uint64_t h = kFnvOffset;
    if (bytes <= kMaxFullHashBytes) {
        if (!hash_span_safe(cpu_va, bytes, h))
            return false;
    } else {
        if (!hash_span_safe(cpu_va, kSplitHashHalfBytes, h))
            return false;
        if (!hash_span_safe(cpu_va + (bytes - kSplitHashHalfBytes), kSplitHashHalfBytes, h))
            return false;
    }
    out_hash = h;
    out_hashed_bytes = bytes;
    return true;
}

void TextureCommitTracker::erase_va_link_locked(uint64_t gpu_va, uint64_t tex_ptr) {
    if (!gpu_va)
        return;
    auto [lo, hi] = live_by_gpu_va_.equal_range(gpu_va);
    for (auto it = lo; it != hi; ++it) {
        if (it->second == tex_ptr) {
            live_by_gpu_va_.erase(it);
            return;
        }
    }
}

void TextureCommitTracker::erase_host_va_link_locked(uint64_t gpu_va, uint64_t image_id) {
    if (!gpu_va)
        return;
    auto [lo, hi] = host_images_by_va_.equal_range(gpu_va);
    for (auto it = lo; it != hi; ++it) {
        if (it->second == image_id) {
            host_images_by_va_.erase(it);
            return;
        }
    }
}

void TextureCommitTracker::record_caller_locked(std::vector<CallerCountEntry>& table, size_t max_entries,
                                                uint64_t rip) {
    for (auto& e : table) {
        if (e.caller_rip == rip) {
            ++e.count;
            return;
        }
    }
    if (table.size() < max_entries)
        table.push_back({rip, 1});
}

void TextureCommitTracker::on_texture_commit(const TextureCommitInput& in) {
    if (!in.tex_ptr)
        return;

    bool hashed = false;
    bool hash_failed = false;
    uint64_t commit_hash = 0;
    uint64_t hash_bytes = 0;
    if (checking() && in.has_guest_pixels && in.cpu_va && in.bytes) {
        if (hash_guest_bytes(in.cpu_va, in.bytes, commit_hash, hash_bytes))
            hashed = true;
        else
            hash_failed = true;
    }

    std::lock_guard<std::mutex> lk(mu_);
    if (in.origin == CommitOrigin::Place) {
        ++h1_places_;
    } else if (in.origin == CommitOrigin::Create) {
        ++h2_creates_;
        if (in.has_guest_pixels)
            ++h2_creates_with_pixels_;
    }
    if (hashed)
        ++commit_hashed_;
    else if (hash_failed)
        ++commit_hash_unreadable_;

    // If the same grcTexture* was previously live without an observed H4, clean up its old VA index.
    if (auto prev = live_by_tex_.find(in.tex_ptr); prev != live_by_tex_.end()) {
        erase_va_link_locked(prev->second.gpu_va, in.tex_ptr);
        live_by_tex_.erase(prev);
    }

    CommitRecord rec{};
    rec.tex_ptr = in.tex_ptr;
    rec.memory_va = in.memory_va;
    rec.gpu_va = in.gpu_va;
    rec.cpu_va = in.cpu_va;
    rec.d3d_resource = in.d3d_resource;
    rec.bytes = in.bytes;
    rec.resource_flags = in.resource_flags;
    rec.bind_flags = in.bind_flags;
    rec.desc = in.desc;
    rec.origin = in.origin;
    rec.has_guest_pixels = in.has_guest_pixels;
    rec.has_commit_hash = hashed;
    rec.commit_hash = commit_hash;
    rec.hash_bytes = hash_bytes;

    live_by_tex_.emplace(in.tex_ptr, rec);
    if (in.gpu_va) {
        live_by_gpu_va_.emplace(in.gpu_va, in.tex_ptr);

        // Backfill any host Image created inside grcTexture_CreateWithMemory (Slot 133) right before H1/H2 fired.
        auto [lo, hi] = host_images_by_va_.equal_range(in.gpu_va);
        for (auto it = lo; it != hi; ++it) {
            auto hit = host_images_.find(it->second);
            if (hit == host_images_.end() || hit->second.matched)
                continue;
            hit->second.matched = true;
            hit->second.matched_tex_ptr = in.tex_ptr;
            hit->second.matched_origin = in.origin;
            if (in.origin == CommitOrigin::Place)
                ++host_images_matched_h1_;
            else if (in.origin == CommitOrigin::Create)
                ++host_images_matched_h2_;
            if (!hit->second.is_slot70)
                ++host_images_backfilled_slot133_;
        }
    }
    if (live_by_tex_.size() > peak_live_registered_)
        peak_live_registered_ = live_by_tex_.size();
}

void TextureCommitTracker::on_texture_release(uint64_t tex_ptr) {
    if (!tex_ptr)
        return;
    std::lock_guard<std::mutex> lk(mu_);
    ++h4_releases_;
    auto it = live_by_tex_.find(tex_ptr);
    if (it == live_by_tex_.end()) {
        ++h4_unmatched_releases_;
        return;
    }
    ++h4_matched_releases_;
    const uint64_t gpu_va = it->second.gpu_va;
    erase_va_link_locked(gpu_va, tex_ptr);
    live_by_tex_.erase(it);
}

void TextureCommitTracker::note_commit_stale_marked(uint64_t count) noexcept {
    if (!count)
        return;
    std::lock_guard<std::mutex> lk(mu_);
    commit_stale_marked_ += count;
}

void TextureCommitTracker::on_host_image_created(uint64_t image_id, uint64_t gpu_va, uint64_t bytes, bool is_slot70,
                                                 bool is_arena, uint16_t width, uint16_t height, uint32_t dxgi_format,
                                                 uint64_t caller_rip) {
    if (!active() || !image_id)
        return;
    std::lock_guard<std::mutex> lk(mu_);
    if (host_images_.find(image_id) != host_images_.end())
        return;

    if (is_slot70)
        ++host_images_slot70_;
    else
        ++host_images_slot133_;

    HostImageRecord rec{};
    rec.image_id = image_id;
    rec.gpu_va = gpu_va;
    rec.bytes = bytes;
    rec.caller_rip = caller_rip;
    rec.dxgi_format = dxgi_format;
    rec.width = width;
    rec.height = height;
    rec.is_slot70 = is_slot70;
    rec.is_arena = is_arena;

    if (gpu_va) {
        auto [lo, hi] = live_by_gpu_va_.equal_range(gpu_va);
        for (auto it = lo; it != hi; ++it) {
            auto tex_it = live_by_tex_.find(it->second);
            if (tex_it != live_by_tex_.end()) {
                rec.matched = true;
                rec.matched_tex_ptr = tex_it->second.tex_ptr;
                rec.matched_origin = tex_it->second.origin;
                if (rec.matched_origin == CommitOrigin::Place)
                    ++host_images_matched_h1_;
                else if (rec.matched_origin == CommitOrigin::Create)
                    ++host_images_matched_h2_;
                break;
            }
        }
        host_images_by_va_.emplace(gpu_va, image_id);
    }
    host_images_.emplace(image_id, rec);
}

void TextureCommitTracker::on_host_image_retired(uint64_t image_id) {
    if (!image_id)
        return;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = host_images_.find(image_id);
    if (it == host_images_.end())
        return;
    const HostImageRecord rec = it->second;
    erase_host_va_link_locked(rec.gpu_va, image_id);
    host_images_.erase(it);
    if (!rec.matched) {
        if (rec.is_slot70)
            ++host_images_unmatched_retired_slot70_;
        else
            ++host_images_unmatched_retired_slot133_;
        if (unmatched_samples_.size() < kMaxUnmatchedSamples) {
            unmatched_samples_.push_back({rec.gpu_va, rec.bytes, rec.caller_rip, rec.dxgi_format, rec.width, rec.height,
                                          rec.is_slot70, rec.is_arena});
        }
    }
}

void TextureCommitTracker::on_image_unmap_write(uint64_t image_id, uint64_t gpu_va) {
    if (!active())
        return;
    std::lock_guard<std::mutex> lk(mu_);
    if (image_id) {
        if (auto it = host_images_.find(image_id); it != host_images_.end()) {
            it->second.unmap_written = true;
            if (it->second.matched_tex_ptr) {
                if (auto tit = live_by_tex_.find(it->second.matched_tex_ptr); tit != live_by_tex_.end())
                    tit->second.unmap_written = true;
            }
        }
    }
    if (gpu_va) {
        auto [lo, hi] = live_by_gpu_va_.equal_range(gpu_va);
        for (auto it = lo; it != hi; ++it) {
            if (auto tit = live_by_tex_.find(it->second); tit != live_by_tex_.end())
                tit->second.unmap_written = true;
        }
    }
}

void TextureCommitTracker::on_first_gpu_use(uint64_t image_id, uint64_t gpu_va, uint64_t /*bytes*/) {
    if (!active() || !checking())
        return;

    uint64_t cpu_va = 0;
    uint64_t hash_bytes = 0;
    uint64_t expected_hash = 0;
    uint64_t tex_ptr = 0;
    CommitOrigin origin = CommitOrigin::None;
    uint16_t width = 0, height = 0;
    uint32_t dxgi_format = 0;
    bool has_hash = false;
    bool unmap_written = false;

    {
        std::lock_guard<std::mutex> lk(mu_);
        const CommitRecord* rec = nullptr;
        if (image_id) {
            if (auto it = host_images_.find(image_id); it != host_images_.end()) {
                width = it->second.width;
                height = it->second.height;
                dxgi_format = it->second.dxgi_format;
                unmap_written = it->second.unmap_written;
                if (it->second.matched && it->second.matched_tex_ptr) {
                    if (auto tit = live_by_tex_.find(it->second.matched_tex_ptr); tit != live_by_tex_.end())
                        rec = &tit->second;
                }
            }
        }
        if (!rec && gpu_va) {
            auto [lo, hi] = live_by_gpu_va_.equal_range(gpu_va);
            for (auto it = lo; it != hi; ++it) {
                if (auto tit = live_by_tex_.find(it->second); tit != live_by_tex_.end()) {
                    rec = &tit->second;
                    break;
                }
            }
        }
        if (!rec) {
            ++first_use_skipped_no_hash_;
            return;
        }
        if (unmap_written || rec->unmap_written) {
            ++first_use_skipped_unmap_written_;
            return;
        }
        if (!rec->has_commit_hash || !rec->cpu_va || !rec->hash_bytes) {
            ++first_use_skipped_no_hash_;
            return;
        }
        has_hash = true;
        cpu_va = rec->cpu_va;
        hash_bytes = rec->hash_bytes;
        expected_hash = rec->commit_hash;
        tex_ptr = rec->tex_ptr;
        origin = rec->origin;
        if (!width)
            width = rec->desc.width;
        if (!height)
            height = rec->desc.height;
        if (!dxgi_format)
            dxgi_format = rec->desc.format;
    }

    if (!has_hash)
        return;

    uint64_t now_hash = 0;
    uint64_t now_bytes = 0;
    const bool ok = hash_guest_bytes(cpu_va, hash_bytes, now_hash, now_bytes);

    std::lock_guard<std::mutex> lk(mu_);
    // Re-check whether an Unmap write or H4 release occurred while hashing off-lock.
    if (auto tit = live_by_tex_.find(tex_ptr); tit == live_by_tex_.end()) {
        ++first_use_skipped_no_hash_;
        return;
    } else if (tit->second.unmap_written) {
        ++first_use_skipped_unmap_written_;
        return;
    }
    ++first_use_checked_;
    if (!ok) {
        ++first_use_unreadable_;
        return;
    }
    if (now_hash == expected_hash) {
        ++first_use_match_;
        return;
    }
    if (origin == CommitOrigin::Place)
        ++first_use_mismatch_h1_;
    else
        ++first_use_mismatch_h2_;
    if (hash_mismatch_samples_.size() < kMaxHashMismatchSamples) {
        hash_mismatch_samples_.push_back(
            {gpu_va, hash_bytes, expected_hash, now_hash, dxgi_format, width, height, origin});
    }
}

void TextureCommitTracker::on_unmap_redetile(uint64_t caller_rip) {
    std::lock_guard<std::mutex> lk(mu_);
    ++unmap_redetiles_;
    record_caller_locked(unmap_redetile_callers_, kMaxUnmapCallers, caller_rip);
}

void TextureCommitTracker::fill_stats_locked(TextureCommitStats& out) const {
    out = {};
    out.h1_places = h1_places_;
    out.h2_creates = h2_creates_;
    out.h2_creates_with_pixels = h2_creates_with_pixels_;
    out.h4_releases = h4_releases_;
    out.h4_matched_releases = h4_matched_releases_;
    out.h4_unmatched_releases = h4_unmatched_releases_;
    out.commit_stale_marked = commit_stale_marked_;
    out.live_registered = live_by_tex_.size();
    out.peak_live_registered = peak_live_registered_;

    out.host_images_slot70 = host_images_slot70_;
    out.host_images_slot133 = host_images_slot133_;
    out.host_images_matched_h1 = host_images_matched_h1_;
    out.host_images_matched_h2 = host_images_matched_h2_;
    out.host_images_backfilled_slot133 = host_images_backfilled_slot133_;
    out.host_images_unmatched_slot70 = host_images_unmatched_retired_slot70_;
    out.host_images_unmatched_slot133 = host_images_unmatched_retired_slot133_;
    out.unmatched_samples = unmatched_samples_;

    for (const auto& [id, rec] : host_images_) {
        if (!rec.matched) {
            if (rec.is_slot70)
                ++out.host_images_unmatched_slot70;
            else
                ++out.host_images_unmatched_slot133;
            if (out.unmatched_samples.size() < kMaxUnmatchedSamples) {
                out.unmatched_samples.push_back({rec.gpu_va, rec.bytes, rec.caller_rip, rec.dxgi_format, rec.width,
                                                 rec.height, rec.is_slot70, rec.is_arena});
            }
        }
    }

    out.commit_hashed = commit_hashed_;
    out.commit_hash_unreadable = commit_hash_unreadable_;
    out.first_use_checked = first_use_checked_;
    out.first_use_match = first_use_match_;
    out.first_use_mismatch_h1 = first_use_mismatch_h1_;
    out.first_use_mismatch_h2 = first_use_mismatch_h2_;
    out.first_use_unreadable = first_use_unreadable_;
    out.first_use_skipped_unmap_written = first_use_skipped_unmap_written_;
    out.first_use_skipped_no_hash = first_use_skipped_no_hash_;
    out.hash_mismatch_samples = hash_mismatch_samples_;

    out.unmap_redetiles = unmap_redetiles_;
    out.unmap_redetile_callers = unmap_redetile_callers_;
}

bool TextureCommitTracker::try_stats(TextureCommitStats& out) const {
    std::unique_lock<std::mutex> lk(mu_, std::try_to_lock);
    if (!lk.owns_lock())
        return false;
    fill_stats_locked(out);
    return true;
}

TextureCommitStats TextureCommitTracker::stats() const {
    TextureCommitStats out{};
    std::lock_guard<std::mutex> lk(mu_);
    fill_stats_locked(out);
    return out;
}

std::string TextureCommitTracker::format_stop_summary(const TextureCommitStats& st) {
    if (!st.h1_places && !st.h2_creates && !st.h4_releases && !st.host_images_slot70 && !st.host_images_slot133 &&
        !st.unmap_redetiles)
        return {};

    char buf[1024];
    std::string out;

    // Line 1: H1/H2/H4 hooks + host image matching
    std::snprintf(buf, sizeof buf,
                  "texture commit: hooks h1_place=%" PRIu64 " h2_create=%" PRIu64 "(pixels=%" PRIu64
                  ") h4_release=%" PRIu64 "(matched=%" PRIu64 " unmatched=%" PRIu64 ") commit_stale=%" PRIu64
                  " live=%" PRIu64 "(peak=%" PRIu64 ") | host_images slot70=%" PRIu64 " slot133=%" PRIu64
                  " matched(h1=%" PRIu64 " h2=%" PRIu64 " backfill133=%" PRIu64 ") unmatched(slot70=%" PRIu64
                  " slot133=%" PRIu64 ")",
                  st.h1_places, st.h2_creates, st.h2_creates_with_pixels, st.h4_releases, st.h4_matched_releases,
                  st.h4_unmatched_releases, st.commit_stale_marked, st.live_registered, st.peak_live_registered,
                  st.host_images_slot70, st.host_images_slot133, st.host_images_matched_h1, st.host_images_matched_h2,
                  st.host_images_backfilled_slot133, st.host_images_unmatched_slot70, st.host_images_unmatched_slot133);
    out += buf;

    if (!st.unmatched_samples.empty()) {
        out += "\n  texture commit: unmatched_samples:";
        for (const auto& s : st.unmatched_samples) {
            std::snprintf(buf, sizeof buf, " [%s%s va=0x%" PRIx64 " bytes=%" PRIu64 " %ux%u fmt=%u rip=0x%" PRIx64 "]",
                          s.is_slot70 ? "s70" : "s133", s.is_arena ? ":arena" : "", s.gpu_va, s.bytes, s.width,
                          s.height, s.dxgi_format, s.caller_rip);
            out += buf;
        }
    }

    // Line 2: --checking hash comparison (when --checking hashed anything)
    if (st.commit_hashed || st.commit_hash_unreadable || st.first_use_checked) {
        std::snprintf(buf, sizeof buf,
                      "\n  texture commit (checking): commit_hashed=%" PRIu64 " unreadable=%" PRIu64
                      " | first_use checked=%" PRIu64 " match=%" PRIu64 " mismatch(h1=%" PRIu64 " h2=%" PRIu64
                      ") unreadable=%" PRIu64 " skipped(unmap=%" PRIu64 " no_hash=%" PRIu64 ")",
                      st.commit_hashed, st.commit_hash_unreadable, st.first_use_checked, st.first_use_match,
                      st.first_use_mismatch_h1, st.first_use_mismatch_h2, st.first_use_unreadable,
                      st.first_use_skipped_unmap_written, st.first_use_skipped_no_hash);
        out += buf;
        if (!st.hash_mismatch_samples.empty()) {
            out += "\n  texture commit (checking): mismatch_samples:";
            for (const auto& m : st.hash_mismatch_samples) {
                std::snprintf(buf, sizeof buf, " [%s va=0x%" PRIx64 " bytes=%" PRIu64 " %ux%u fmt=%u]",
                              m.origin == CommitOrigin::Place ? "H1" : "H2", m.gpu_va, m.bytes, m.width, m.height,
                              m.dxgi_format);
                out += buf;
            }
        }
    }

    // Line 3: unmap redetile callers
    if (st.unmap_redetiles) {
        std::snprintf(buf, sizeof buf, "\n  texture commit: unmap_redetiles=%" PRIu64, st.unmap_redetiles);
        out += buf;
        if (!st.unmap_redetile_callers.empty()) {
            auto callers = st.unmap_redetile_callers;
            std::sort(callers.begin(), callers.end(),
                      [](const CallerCountEntry& a, const CallerCountEntry& b) { return a.count > b.count; });
            out += " unmap_rips=[";
            const size_t limit = std::min<size_t>(callers.size(), 8);
            for (size_t i = 0; i < limit; ++i) {
                std::snprintf(buf, sizeof buf, "%s0x%" PRIx64 "=%" PRIu64, i ? " " : "", callers[i].caller_rip,
                              callers[i].count);
                out += buf;
            }
            out += "]";
        }
    }

    return out;
}

} // namespace host::gfx::textures
