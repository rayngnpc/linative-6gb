#pragma once

// Indexed on-disk store for VK_KHR_pipeline_binary blobs and their small per-stage sidecar metadata
// (areas/design/pipeline-miss.md, Phase C).
//
// Files in the cache directory:
//   - pipelines.bin.idx: 64-byte StoreHeader followed by 48-byte fixed IndexRecord entries.
//   - pipelines.bin.dat: 64-byte StoreHeader followed by self-describing [sidecar + VkPipelineBinaryDataInfoKHR] blobs.
//
// Never stores SPIR-V. Entries are keyed by a 128-bit content key over everything that determines the pipeline binary
// (translated SPIR-V words, specialisation constants, subgroup flags, description state consumed by the layer, and
// sidecar metadata), plus lightweight 48-byte alias records mapping (console key, translator version) -> content key.
// On a same-version warm start, lookup_alias() does one lock-free pread() with zero shader translation. After a
// translator version bump, unchanged modules hit lookup(content_key) without calling vkCreate*Pipelines and record a
// new alias for subsequent warm starts.
// A store whose StoreHeader differs (vendor, device, driverVersion, pipelineCacheUUID, layer_format_version,
// device_enable_hash) is set aside whole, not emptied, and comes back when its fingerprint does; the start then has
// an empty store, or the one this fingerprint set aside earlier. Torn trailing records from a crash are ignored on
// open.

#include "os/file.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace host::gfx {

struct StoreKey {
    uint64_t lo = 0;
    uint64_t hi = 0;
    bool operator==(const StoreKey&) const = default;
};

struct StoreKeyHash {
    size_t operator()(const StoreKey& k) const noexcept { return size_t(k.lo ^ (k.hi * 0x9e3779b97f4a7c15ull)); }
};

struct StoreFingerprint {
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    uint32_t driver_version = 0;
    uint8_t pipeline_cache_uuid[16]{};
    // Moves only when how the host layer consumes pipeline descriptions or sidecars changes (not translator_version).
    uint64_t layer_format_version = 1;
    uint64_t device_enable_hash = 0;
};

struct PipelineBinaryBlob {
    uint32_t key_size = 0;
    uint8_t key[32]{}; // VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR == 32
    std::vector<uint8_t> data;
};

// Lightweight checked binary serializer for per-stage sidecar metadata.
class SidecarWriter {
  public:
    void put_u8(uint8_t v) { buf_.push_back(v); }
    void put_u32(uint32_t v) { put_bytes(&v, sizeof v); }
    void put_u64(uint64_t v) { put_bytes(&v, sizeof v); }
    void put_str(const std::string& s) {
        put_u32(uint32_t(s.size()));
        if (!s.empty())
            put_bytes(s.data(), s.size());
    }
    void put_bytes(const void* p, size_t n) {
        const size_t at = buf_.size();
        buf_.resize(at + n);
        std::memcpy(buf_.data() + at, p, n);
    }
    const uint8_t* data() const noexcept { return buf_.data(); }
    size_t size() const noexcept { return buf_.size(); }

  private:
    std::vector<uint8_t> buf_;
};

class SidecarReader {
  public:
    SidecarReader(const uint8_t* data, size_t size) : data_(data), size_(size) {}
    bool get_u8(uint8_t& out) { return get_bytes(&out, sizeof out); }
    bool get_u32(uint32_t& out) { return get_bytes(&out, sizeof out); }
    bool get_u64(uint64_t& out) { return get_bytes(&out, sizeof out); }
    bool get_str(std::string& out, uint32_t max_len = 4096) {
        uint32_t n = 0;
        if (!get_u32(n) || n > max_len || n > remaining())
            return false;
        out.assign(reinterpret_cast<const char*>(data_ + pos_), n);
        pos_ += n;
        return true;
    }
    bool get_bytes(void* dst, size_t n) {
        if (n > remaining())
            return false;
        if (n)
            std::memcpy(dst, data_ + pos_, n);
        pos_ += n;
        return true;
    }
    bool skip(size_t n) noexcept {
        if (n > remaining())
            return false;
        pos_ += n;
        return true;
    }
    size_t remaining() const noexcept { return size_ - pos_; }
    bool eof() const noexcept { return pos_ == size_; }

  private:
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
    size_t pos_ = 0;
};

struct PipelineStoreCompactOptions {
    // Explicit allow-list of alias keys to retain. When non-null, only aliases present in `*keep_aliases` are kept.
    const std::unordered_set<StoreKey, StoreKeyHash>* keep_aliases = nullptr;
    // When `keep_aliases` is null and `keep_recent_epochs > 0`, retain aliases belonging to the most recent
    // `keep_recent_epochs` non-zero provider epochs (always including `active_epoch` if non-zero). When 0, keep
    // all live aliases while still reclaiming superseded/unreferenced content records and dead shared blobs.
    uint32_t keep_recent_epochs = 2;
    uint64_t active_epoch = 0;
    // Threshold gating: compact only when `dead_dat_bytes >= min_dead_bytes` AND (when `min_dead_to_live_ratio >
    // 0`) `dead_dat_bytes > min_dead_to_live_ratio * live_dat_bytes`.
    uint64_t min_dead_bytes = 0;
    uint32_t min_dead_to_live_ratio = 0;
    // Safety guard: refuse to drop every alias in a non-empty store when epoch filtering matches zero aliases.
    bool allow_empty_result = false;
};

struct PipelineStoreCompactStats {
    bool compacted = false;
    bool skipped_below_threshold = false;
    uint64_t before_idx_bytes = 0;
    uint64_t before_dat_bytes = 0;
    uint64_t after_idx_bytes = 0;
    uint64_t after_dat_bytes = 0;
    uint64_t live_dat_bytes = 0;
    uint64_t dead_dat_bytes = 0;
    size_t aliases_before = 0;
    size_t aliases_after = 0;
    size_t entries_before = 0;
    size_t entries_after = 0;
    size_t shared_blobs_before = 0;
    size_t shared_blobs_after = 0;
};

class PipelineBinaryStore {
  public:
    static constexpr uint32_t kFormatVersion = 3;
    static constexpr uint64_t kLayerFormatVersion = 2;

    PipelineBinaryStore() = default;
    ~PipelineBinaryStore();
    PipelineBinaryStore(const PipelineBinaryStore&) = delete;
    PipelineBinaryStore& operator=(const PipelineBinaryStore&) = delete;

    // Opens pipelines.bin.idx and pipelines.bin.dat inside `dir`: this fingerprint's, creating them or putting them
    // back from where another fingerprint's start set them aside.
    bool open(const std::string& dir, const StoreFingerprint& fp);
    void close();

    bool is_open() const noexcept { return idx_fd_ >= 0 && dat_fd_ >= 0; }
    bool was_invalidated() const noexcept { return invalidated_; }
    const std::string& dir() const noexcept { return dir_; }
    size_t entry_count() const;
    size_t alias_count() const;
    size_t shared_blob_count() const;
    bool contains(const StoreKey& key) const;
    bool contains_alias(const StoreKey& alias_key) const;

    // Thread-safe lookup by content key: lock-free pread() of payload and checksum verification.
    bool lookup(const StoreKey& key, std::vector<uint8_t>& out_sidecar,
                std::vector<PipelineBinaryBlob>& out_blobs) const;

    // Thread-safe lookup via (console key, translator version) alias -> content key -> pread().
    // If `alias_present` is non-null, it is set to true whenever `alias_key` exists in the index even if its target
    // content record is missing or fails checksum verification.
    bool lookup_alias(const StoreKey& alias_key, std::vector<uint8_t>& out_sidecar,
                      std::vector<PipelineBinaryBlob>& out_blobs, bool* alias_present = nullptr) const;

    // Fast metadata-only lookup by content key: reads only the small per-stage sidecar prefix without loading binary
    // blobs.
    bool lookup_sidecar(const StoreKey& key, std::vector<uint8_t>& out_sidecar) const;

    // Fast metadata-only alias lookup: reads only the small per-stage sidecar prefix without loading binary blobs.
    // Used at PSO creation time to defer driver VkPipeline restoration until first draw.
    bool lookup_alias_sidecar(const StoreKey& alias_key, std::vector<uint8_t>& out_sidecar,
                              bool* alias_present = nullptr) const;

    // Ensures `active` (and `reusable` when distinct) point to a valid content record in one lock on the warm path.
    // Promotes `reusable -> active` or backfills `active -> reusable` only when missing/stale, avoiding `write_mu_`
    // when both aliases already agree. Sets `*out_promoted_active` to true iff `active` was promoted from `reusable`.
    bool ensure_alias(const StoreKey& active, const StoreKey& reusable, StoreKey* out_content = nullptr,
                      bool* out_promoted_active = nullptr);

    // Thread-safe append: writes payload to .dat first, then appends its IndexRecord to .idx.
    // Large blobs (>= 64 KiB) are deduplicated by content + key hash in .dat so shared driver dictionaries are
    // written once even when stored verbatim. When `replace` is true (after a verified restore failure), appends a
    // fresh content record (and fresh shared blobs) and repoints the index entry.
    bool put(const StoreKey& key, const uint8_t* sidecar, size_t sidecar_bytes,
             const std::vector<PipelineBinaryBlob>& blobs, bool replace = false);

    // Thread-safe alias append: appends one 48-byte IndexRecord to .idx mapping `alias_key` -> `content_key`.
    bool put_alias(const StoreKey& alias_key, const StoreKey& content_key);

    // The content key `alias_key` names (false: no such alias). When `out_target_present` is non-null, sets it to true
    // iff the resolved content record also exists in the store index under the same shared lock.
    bool alias_target(const StoreKey& alias_key, StoreKey& out_content_key, bool* out_target_present = nullptr) const;

    // Thread-safe sidecar upgrade: appends a payload record holding `sidecar` and the existing record's blob section
    // byte for byte (shared blobs stay referenced, not copied) and repoints `key` to it. False when the record is
    // missing or fails its checksum (the caller keeps the old one).
    bool rewrite_sidecar(const StoreKey& key, const uint8_t* sidecar, size_t sidecar_bytes);

    // Provider generation epoch for subsequent alias writes/touches (persisted via backwards-compatible epoch marker
    // records in .idx so compaction can retain the active and recent provider generations without bumping the format
    // version).
    void set_active_epoch(uint64_t epoch) noexcept;
    uint64_t active_epoch() const noexcept { return active_epoch_.load(std::memory_order_acquire); }

    using CompactOptions = PipelineStoreCompactOptions;
    using CompactStats = PipelineStoreCompactStats;

    // Compacts the open store in place while holding `pipelines.bin.lock`. Retains only aliases selected by `opts`,
    // content records reachable from them, and shared blobs referenced by those content records; rewrites shared-blob
    // offsets and CRCs; streams into .idx.tmp/.dat.tmp, flushes, and atomically replaces .idx/.dat. Must be called
    // with no concurrent in-flight lookup() calls.
    bool compact(const CompactOptions& opts = {}, CompactStats* out_stats = nullptr);

    // Opens an existing store in `dir` matching its on-disk StoreHeader (no Vulkan device required), runs `compact()`,
    // and closes it. Returns true if compaction succeeded, was skipped below threshold, or no store exists in `dir`.
    static bool compact_dir(const std::string& dir, const CompactOptions& opts, CompactStats* out_stats = nullptr);

    // Test hook: make put()/put_alias() fail without mutating files on disk.
    void set_fail_writes_for_test(bool fail) noexcept { fail_writes_for_test_ = fail; }

    // Alias shadow check (VKX_ALIAS_SHADOW=1 when the store opens; a developer check on a copy of a store, never a
    // player setting). The aliases on disk are held aside instead of served, so every alias lookup misses and every
    // pipeline is translated afresh (its binary still restores by content key, no driver compile). Each alias the fresh
    // build puts is compared with the one held aside: `differ` counts aliases that would have served something other
    // than what this translator makes now, which must be 0 for alias reuse to be exact. `fresh`: aliases the store did
    // not have; `unchecked`: held-aside aliases nothing put again (pipelines this run did not build).
    struct ShadowStats {
        bool on = false;
        uint64_t held = 0, checked = 0, same = 0, differ = 0, fresh = 0, unchecked = 0;
        std::vector<StoreKey> first_differ; // up to 8 alias keys
    };
    void set_shadow_for_test(bool on) noexcept { shadow_requested_ = on; }
    ShadowStats shadow_stats() const;

  private:
    bool ensure_disk_epoch_locked(uint64_t epoch);
    void record_epoch_order_locked(uint64_t epoch);
    struct Entry {
        uint64_t dat_offset = 0;
        uint32_t dat_bytes = 0;
        uint32_t payload_crc = 0;
    };
    struct SharedBlobKey {
        uint64_t data_hash = 0;
        uint64_t key_hash = 0;
        uint32_t data_bytes = 0;
        bool operator==(const SharedBlobKey&) const = default;
    };
    struct SharedBlobKeyHash {
        size_t operator()(const SharedBlobKey& k) const noexcept {
            return size_t(k.data_hash ^ (k.key_hash * 0x9e3779b97f4a7c15ull) ^ (uint64_t(k.data_bytes) << 32));
        }
    };
    struct SharedBlobLoc {
        uint64_t dat_offset = 0;
        uint32_t dat_bytes = 0;
        uint32_t data_crc = 0;
    };

    std::string dir_;
    StoreFingerprint fp_{};
    os::Fd lock_fd_ = os::kNoFd;
    os::Fd idx_fd_ = os::kNoFd;
    os::Fd dat_fd_ = os::kNoFd;
    uint64_t idx_end_ = 0;
    uint64_t dat_end_ = 0;
    std::atomic<uint64_t> active_epoch_{0};
    uint64_t disk_epoch_ = 0;
    bool invalidated_ = false;
    bool fail_writes_for_test_ = false;
    mutable std::shared_mutex map_mu_;
    std::mutex write_mu_;
    std::unordered_map<StoreKey, Entry, StoreKeyHash> index_;
    std::unordered_map<StoreKey, StoreKey, StoreKeyHash> aliases_;
    std::unordered_map<StoreKey, uint64_t, StoreKeyHash> alias_epochs_;
    std::vector<uint64_t> epoch_order_;
    std::unordered_map<SharedBlobKey, SharedBlobLoc, SharedBlobKeyHash> shared_blobs_;
    void shadow_note_put(const StoreKey& alias_key, const StoreKey& content_key);
    bool shadow_requested_ = false;
    bool shadow_ = false;
    mutable std::mutex shadow_mu_;
    std::unordered_map<StoreKey, StoreKey, StoreKeyHash> shadow_aliases_; // held aside, never served
    std::unordered_map<StoreKey, bool, StoreKeyHash> shadow_seen_;        // put this run: same target as held aside
    uint64_t shadow_differ_ = 0, shadow_fresh_ = 0;
    std::vector<StoreKey> shadow_first_differ_;
};

} // namespace host::gfx
