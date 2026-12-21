#include "gfx/pipeline_binary_store.h"
#include "gfx/prepare_stats.h"
#include "os/file.h"
#include "os/lock.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace host::gfx {

namespace {

constexpr char kStoreMagic[8] = {'V', 'K', 'X', '6', 'P', 'B', 'N', '1'};
constexpr uint64_t kRecordKindPipeline = 0;
constexpr uint64_t kRecordKindSharedBlob = 1;
constexpr uint64_t kRecordKindAlias = 2;
constexpr uint64_t kRecordKindEpoch = 3;
constexpr uint8_t kBlobEncodingInline = 0;
constexpr uint8_t kBlobEncodingSharedRef = 1;
constexpr size_t kSharedBlobMinBytes = 64 * 1024;

struct StoreHeader {
    char magic[8];
    uint32_t format_version;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t driver_version;
    uint8_t pipeline_cache_uuid[16];
    uint64_t layer_format_version;
    uint64_t device_enable_hash;
    uint64_t reserved;
};
static_assert(sizeof(StoreHeader) == 64);

struct IndexRecord {
    uint64_t key_lo;
    uint64_t key_hi;
    uint64_t dat_offset;  // kRecordKindAlias: target content_key.lo
    uint32_t dat_bytes;   // kRecordKindAlias: low 32 bits of target content_key.hi
    uint32_t payload_crc; // kRecordKindAlias: high 32 bits of target content_key.hi
    uint64_t record_hash;
    uint64_t kind; // kRecordKindPipeline (0), kRecordKindSharedBlob (1), or kRecordKindAlias (2)
};
static_assert(sizeof(IndexRecord) == 48);

uint32_t fnv1a_32(const void* data, size_t bytes) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 16777619u;
    }
    return h;
}

uint64_t fnv1a_64(const void* data, size_t bytes) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

bool pread_all(os::Fd fd, void* dst, size_t bytes, uint64_t offset) noexcept {
    auto* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < bytes) {
        const os::IoResult r = os::pread_unpositioned_fd(fd, p + done, bytes - done, offset + done);
        if (r.value <= 0)
            return false;
        done += size_t(r.value);
    }
    return true;
}

bool pwrite_all(os::Fd fd, const void* src, size_t bytes, uint64_t offset) noexcept {
    const auto* p = static_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < bytes) {
        const os::IoResult r = os::pwrite_unpositioned_fd(fd, p + done, bytes - done, offset + done);
        if (r.value <= 0)
            return false;
        done += size_t(r.value);
    }
    return true;
}

// Opened for reading and writing, created when missing.
os::Fd open_rw(const std::string& path) {
    bool existed = false;
    int err = 0;
    return os::open_file(path, os::OpenMode::read_write, os::OpenDisp::open_always, existed, err);
}

os::Fd open_rw_truncate(const std::string& path) {
    bool existed = false;
    int err = 0;
    return os::open_file(path, os::OpenMode::read_write, os::OpenDisp::create_always, existed, err);
}

StoreFingerprint fingerprint_from_header(const StoreHeader& h) noexcept {
    StoreFingerprint fp{};
    fp.vendor_id = h.vendor_id;
    fp.device_id = h.device_id;
    fp.driver_version = h.driver_version;
    std::memcpy(fp.pipeline_cache_uuid, h.pipeline_cache_uuid, sizeof fp.pipeline_cache_uuid);
    fp.layer_format_version = h.layer_format_version;
    fp.device_enable_hash = h.device_enable_hash;
    return fp;
}

StoreHeader make_header(const StoreFingerprint& fp) noexcept {
    StoreHeader h{};
    std::memcpy(h.magic, kStoreMagic, sizeof h.magic);
    h.format_version = PipelineBinaryStore::kFormatVersion;
    h.vendor_id = fp.vendor_id;
    h.device_id = fp.device_id;
    h.driver_version = fp.driver_version;
    std::memcpy(h.pipeline_cache_uuid, fp.pipeline_cache_uuid, sizeof h.pipeline_cache_uuid);
    h.layer_format_version = fp.layer_format_version;
    h.device_enable_hash = fp.device_enable_hash;
    h.reserved = 0;
    return h;
}

// A store made for another fingerprint is never emptied (2.8 GiB and twenty minutes of driver compiles in a game
// state folder): its two files are set aside under a suffix naming their header, and the files a start with this
// fingerprint set aside earlier are put back. So a device change that comes and goes (a window's swapchain, a new
// extension, a driver tried and reverted) costs its own store once, not the other's each time. The three most
// recently set aside are kept. Returns whether another fingerprint's store was set aside and none of this one's
// was found. Called under the store's file lock.
std::string header_suffix(const StoreHeader& h) {
    uint64_t x = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < sizeof h; ++i)
        x = (x ^ reinterpret_cast<const uint8_t*>(&h)[i]) * 0x100000001b3ull;
    char buf[20];
    std::snprintf(buf, sizeof buf, ".%016llx", static_cast<unsigned long long>(x));
    return buf;
}

bool swap_in_store_for(const std::string& dir, const StoreHeader& want) {
    namespace fs = std::filesystem;
    const std::string idx = dir + "/pipelines.bin.idx", dat = dir + "/pipelines.bin.dat";
    std::error_code ec;
    StoreHeader have{};
    bool set_aside = false;
    if (const os::Fd fd = os::open_read(idx); fd != os::kNoFd) {
        const bool whole = pread_all(fd, &have, sizeof have, 0);
        os::close(fd);
        if (whole && std::memcmp(have.magic, kStoreMagic, sizeof have.magic) == 0 &&
            std::memcmp(&have, &want, sizeof want) != 0) {
            if (fs::file_size(idx, ec) > sizeof(StoreHeader)) {
                const std::string suffix = header_suffix(have);
                fs::rename(idx, idx + suffix, ec);
                if (!ec)
                    fs::rename(dat, dat + suffix, ec);
                set_aside = !ec;
            } else { // another fingerprint's, and empty: nothing to keep
                fs::remove(idx, ec);
                fs::remove(dat, ec);
            }
        }
    }
    if (!fs::exists(idx, ec)) {
        const std::string suffix = header_suffix(want);
        if (fs::exists(idx + suffix, ec) && fs::exists(dat + suffix, ec)) {
            fs::rename(idx + suffix, idx, ec);
            if (!ec)
                fs::rename(dat + suffix, dat, ec);
            if (!ec)
                return false;
        }
    }
    if (set_aside) {
        std::vector<std::pair<fs::file_time_type, std::string>> aside;
        for (const fs::directory_entry& e : fs::directory_iterator(dir, ec)) {
            const std::string name = e.path().filename().string();
            if (name.rfind("pipelines.bin.idx.", 0) == 0)
                aside.push_back({fs::last_write_time(e.path(), ec), name.substr(17)});
        }
        std::sort(aside.begin(), aside.end(), std::greater<>());
        for (size_t i = 3; i < aside.size(); ++i) {
            fs::remove(idx + aside[i].second, ec);
            fs::remove(dat + aside[i].second, ec);
        }
    }
    return set_aside;
}

uint64_t hash_index_record(const IndexRecord& r) noexcept {
    // Cover key_lo, key_hi, dat_offset, dat_bytes, payload_crc (32 bytes) and kind (8 bytes).
    uint64_t h = fnv1a_64(&r, 32);
    h ^= r.kind * 0x9e3779b97f4a7c15ull;
    return h;
}

} // namespace

PipelineBinaryStore::~PipelineBinaryStore() {
    close();
}

void PipelineBinaryStore::close() {
    std::lock_guard<std::mutex> wlk(write_mu_);
    std::unique_lock<std::shared_mutex> mlk(map_mu_);
    if (idx_fd_ != os::kNoFd) {
        os::close(idx_fd_);
        idx_fd_ = os::kNoFd;
    }
    if (dat_fd_ != os::kNoFd) {
        os::close(dat_fd_);
        dat_fd_ = os::kNoFd;
    }
    if (lock_fd_ != os::kNoFd) {
        os::close(lock_fd_);
        lock_fd_ = os::kNoFd;
    }
    dir_.clear();
    fp_ = {};
    idx_end_ = 0;
    dat_end_ = 0;
    active_epoch_.store(0, std::memory_order_release);
    disk_epoch_ = 0;
    invalidated_ = false;
    index_.clear();
    aliases_.clear();
    alias_epochs_.clear();
    epoch_order_.clear();
    shared_blobs_.clear();
}

bool PipelineBinaryStore::open(const std::string& dir, const StoreFingerprint& fp) {
    close();
    if (dir.empty())
        return false;
    std::lock_guard<std::mutex> wlk(write_mu_);
    std::unique_lock<std::shared_mutex> mlk(map_mu_);

    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const std::string lock_path = dir + "/pipelines.bin.lock";
    lock_fd_ = open_rw(lock_path);
    if (lock_fd_ == os::kNoFd)
        return false;
    if (os::lock_file(lock_fd_, os::LockKind::exclusive, true) != os::LockResult::held) {
        os::close(lock_fd_);
        lock_fd_ = os::kNoFd;
        return false;
    }

    auto fail_open = [&]() {
        if (idx_fd_ != os::kNoFd) {
            os::close(idx_fd_);
            idx_fd_ = os::kNoFd;
        }
        if (dat_fd_ != os::kNoFd) {
            os::close(dat_fd_);
            dat_fd_ = os::kNoFd;
        }
        if (lock_fd_ != os::kNoFd) {
            os::close(lock_fd_);
            lock_fd_ = os::kNoFd;
        }
        return false;
    };

    const std::string idx_path = dir + "/pipelines.bin.idx";
    const std::string dat_path = dir + "/pipelines.bin.dat";
    const bool another_set_aside = swap_in_store_for(dir, make_header(fp));
    idx_fd_ = open_rw(idx_path);
    dat_fd_ = open_rw(dat_path);
    if (idx_fd_ == os::kNoFd || dat_fd_ == os::kNoFd)
        return fail_open();

    const StoreHeader want = make_header(fp);
    os::FileMeta idx_st{}, dat_st{};
    if (os::stat_fd(idx_fd_, idx_st) != 0 || os::stat_fd(dat_fd_, dat_st) != 0)
        return fail_open();

    StoreHeader idx_hdr{}, dat_hdr{};
    const bool existing = idx_st.size > 0 || dat_st.size > 0;
    const bool hdr_match =
        idx_st.size >= sizeof(StoreHeader) && dat_st.size >= sizeof(StoreHeader) &&
        pread_all(idx_fd_, &idx_hdr, sizeof idx_hdr, 0) && pread_all(dat_fd_, &dat_hdr, sizeof dat_hdr, 0) &&
        std::memcmp(&idx_hdr, &want, sizeof want) == 0 && std::memcmp(&dat_hdr, &want, sizeof want) == 0;

    if (!hdr_match) {
        invalidated_ = existing || another_set_aside;
        if (os::truncate_fd(idx_fd_, 0) != 0 || os::truncate_fd(dat_fd_, 0) != 0 ||
            !pwrite_all(idx_fd_, &want, sizeof want, 0) || !pwrite_all(dat_fd_, &want, sizeof want, 0))
            return fail_open();
        dir_ = dir;
        fp_ = fp;
        idx_end_ = sizeof(StoreHeader);
        dat_end_ = sizeof(StoreHeader);
        return true;
    }

    // Valid header on both files: scan complete index records and ignore/trim any truncated tail.
    const uint64_t idx_size = uint64_t(idx_st.size);
    const uint64_t dat_size = uint64_t(dat_st.size);
    const uint64_t rec_bytes = idx_size - sizeof(StoreHeader);
    const uint64_t rec_count = rec_bytes / sizeof(IndexRecord);
    if (rec_count > 0) {
        std::vector<IndexRecord> recs(static_cast<size_t>(rec_count));
        if (pread_all(idx_fd_, recs.data(), size_t(rec_count * sizeof(IndexRecord)), sizeof(StoreHeader))) {
            index_.reserve(size_t(rec_count / 2 + 1));
            aliases_.reserve(size_t(rec_count));
            alias_epochs_.reserve(size_t(rec_count));
            uint64_t cur_epoch = 0;
            for (const IndexRecord& r : recs) {
                if (r.record_hash != hash_index_record(r))
                    continue;
                if (r.kind == kRecordKindEpoch) {
                    cur_epoch = r.key_lo;
                    disk_epoch_ = cur_epoch;
                    record_epoch_order_locked(cur_epoch);
                    continue;
                }
                if (r.kind == kRecordKindAlias) {
                    const StoreKey akey{r.key_lo, r.key_hi};
                    const StoreKey target{r.dat_offset, uint64_t(r.dat_bytes) | (uint64_t(r.payload_crc) << 32)};
                    aliases_[akey] = target;
                    alias_epochs_[akey] = cur_epoch;
                    continue;
                }
                if (r.dat_offset < sizeof(StoreHeader) || r.dat_bytes == 0 || r.dat_offset > dat_size ||
                    r.dat_bytes > dat_size - r.dat_offset)
                    continue;
                if (r.kind == kRecordKindSharedBlob)
                    shared_blobs_[{r.key_lo, r.key_hi, r.dat_bytes}] = {r.dat_offset, r.dat_bytes, r.payload_crc};
                else if (r.kind == kRecordKindPipeline)
                    index_[{r.key_lo, r.key_hi}] = {r.dat_offset, r.dat_bytes, r.payload_crc};
            }
        }
    }
    const uint64_t aligned_idx = sizeof(StoreHeader) + rec_count * sizeof(IndexRecord);
    if (aligned_idx < idx_size)
        (void)os::truncate_fd(idx_fd_, int64_t(aligned_idx));
    dir_ = dir;
    fp_ = fp;
    idx_end_ = aligned_idx;
    dat_end_ = dat_size;
    {
        const char* e = std::getenv("VKX_ALIAS_SHADOW");
        shadow_ = shadow_requested_ || (e && e[0] == '1' && !e[1]);
    }
    if (shadow_) {
        std::lock_guard<std::mutex> slk(shadow_mu_);
        shadow_aliases_.swap(aliases_);
        alias_epochs_.clear();
        std::fprintf(stderr, "[gfx] pipeline store: alias shadow check: %zu aliases held aside\n",
                     shadow_aliases_.size());
    }
    return true;
}

void PipelineBinaryStore::shadow_note_put(const StoreKey& alias_key, const StoreKey& content_key) {
    std::lock_guard<std::mutex> slk(shadow_mu_);
    if (shadow_seen_.count(alias_key))
        return; // the first put of an alias decides
    const auto it = shadow_aliases_.find(alias_key);
    if (it == shadow_aliases_.end()) {
        shadow_seen_.emplace(alias_key, true);
        ++shadow_fresh_;
        return;
    }
    const bool same = it->second == content_key;
    shadow_seen_.emplace(alias_key, same);
    if (!same) {
        ++shadow_differ_;
        if (shadow_first_differ_.size() < 8)
            shadow_first_differ_.push_back(alias_key);
    }
}

PipelineBinaryStore::ShadowStats PipelineBinaryStore::shadow_stats() const {
    ShadowStats st;
    std::lock_guard<std::mutex> slk(shadow_mu_);
    st.on = shadow_;
    st.held = shadow_aliases_.size();
    st.differ = shadow_differ_;
    st.fresh = shadow_fresh_;
    for (const auto& [key, same] : shadow_seen_) {
        if (!shadow_aliases_.count(key))
            continue;
        ++st.checked;
        st.same += same;
    }
    st.unchecked = st.held - st.checked;
    st.first_differ = shadow_first_differ_;
    return st;
}

size_t PipelineBinaryStore::entry_count() const {
    std::shared_lock<std::shared_mutex> mlk(map_mu_);
    return index_.size();
}

size_t PipelineBinaryStore::alias_count() const {
    std::shared_lock<std::shared_mutex> mlk(map_mu_);
    return aliases_.size();
}

size_t PipelineBinaryStore::shared_blob_count() const {
    std::shared_lock<std::shared_mutex> mlk(map_mu_);
    return shared_blobs_.size();
}

bool PipelineBinaryStore::contains(const StoreKey& key) const {
    std::shared_lock<std::shared_mutex> mlk(map_mu_);
    return dat_fd_ != os::kNoFd && index_.find(key) != index_.end();
}

bool PipelineBinaryStore::contains_alias(const StoreKey& alias_key) const {
    std::shared_lock<std::shared_mutex> mlk(map_mu_);
    if (dat_fd_ == os::kNoFd)
        return false;
    auto ait = aliases_.find(alias_key);
    return ait != aliases_.end() && index_.find(ait->second) != index_.end();
}

namespace {

bool read_entry_from_dat(os::Fd dfd, uint64_t dat_offset, uint32_t dat_bytes, uint32_t payload_crc,
                         std::vector<uint8_t>& out_sidecar, std::vector<PipelineBinaryBlob>& out_blobs) {
    std::vector<uint8_t> raw(dat_bytes);
    if (!pread_all(dfd, raw.data(), raw.size(), dat_offset))
        return false;
    if (fnv1a_32(raw.data(), raw.size()) != payload_crc)
        return false;

    SidecarReader r(raw.data(), raw.size());
    uint32_t sidecar_bytes = 0;
    if (!r.get_u32(sidecar_bytes) || sidecar_bytes > r.remaining())
        return false;
    out_sidecar.resize(sidecar_bytes);
    if (sidecar_bytes && !r.get_bytes(out_sidecar.data(), sidecar_bytes))
        return false;

    uint32_t blob_count = 0;
    if (!r.get_u32(blob_count) || blob_count == 0 || blob_count > 64)
        return false;
    out_blobs.clear();
    out_blobs.resize(blob_count);
    for (uint32_t i = 0; i < blob_count; ++i) {
        uint32_t key_size = 0;
        if (!r.get_u32(key_size) || key_size == 0 || key_size > 32)
            return false;
        out_blobs[i].key_size = key_size;
        if (!r.get_bytes(out_blobs[i].key, key_size))
            return false;
        uint8_t encoding = 0;
        if (!r.get_u8(encoding))
            return false;
        if (encoding == kBlobEncodingInline) {
            uint32_t data_size = 0;
            if (!r.get_u32(data_size) || data_size == 0 || data_size > r.remaining())
                return false;
            out_blobs[i].data.resize(data_size);
            if (!r.get_bytes(out_blobs[i].data.data(), data_size))
                return false;
        } else if (encoding == kBlobEncodingSharedRef) {
            uint64_t ref_offset = 0;
            uint32_t ref_size = 0;
            uint32_t ref_crc = 0;
            if (!r.get_u64(ref_offset) || !r.get_u32(ref_size) || !r.get_u32(ref_crc) ||
                ref_offset < sizeof(StoreHeader) || ref_size == 0)
                return false;
            out_blobs[i].data.resize(ref_size);
            if (!pread_all(dfd, out_blobs[i].data.data(), ref_size, ref_offset))
                return false;
            if (fnv1a_32(out_blobs[i].data.data(), ref_size) != ref_crc)
                return false;
        } else {
            return false;
        }
    }
    return r.eof();
}

} // namespace

bool PipelineBinaryStore::lookup_alias(const StoreKey& alias_key, std::vector<uint8_t>& out_sidecar,
                                       std::vector<PipelineBinaryBlob>& out_blobs, bool* alias_present) const {
    const prepare_stats::Scope timed(prepare_stats::Bucket::store_lookup);
    if (alias_present)
        *alias_present = false;
    Entry e{};
    os::Fd dfd = os::kNoFd;
    {
        std::shared_lock<std::shared_mutex> mlk(map_mu_);
        if (dat_fd_ == os::kNoFd)
            return false;
        auto ait = aliases_.find(alias_key);
        if (ait == aliases_.end())
            return false;
        if (alias_present)
            *alias_present = true;
        auto it = index_.find(ait->second);
        if (it == index_.end())
            return false;
        e = it->second;
        dfd = dat_fd_;
    }
    return read_entry_from_dat(dfd, e.dat_offset, e.dat_bytes, e.payload_crc, out_sidecar, out_blobs);
}

namespace {

bool read_sidecar_from_dat(os::Fd dfd, uint64_t dat_offset, uint32_t dat_bytes, std::vector<uint8_t>& out_sidecar) {
    if (dat_bytes < sizeof(uint32_t))
        return false;
    uint8_t head[512];
    const size_t head_n = std::min<size_t>(sizeof head, dat_bytes);
    if (!pread_all(dfd, head, head_n, dat_offset))
        return false;
    uint32_t sidecar_bytes = 0;
    std::memcpy(&sidecar_bytes, head, sizeof sidecar_bytes);
    if (uint64_t(sizeof(uint32_t)) + sidecar_bytes > dat_bytes)
        return false;
    out_sidecar.resize(sidecar_bytes);
    if (sidecar_bytes == 0)
        return true;
    if (sizeof(uint32_t) + sidecar_bytes <= head_n) {
        std::memcpy(out_sidecar.data(), head + sizeof(uint32_t), sidecar_bytes);
        return true;
    }
    return pread_all(dfd, out_sidecar.data(), sidecar_bytes, dat_offset + sizeof(uint32_t));
}

} // namespace

bool PipelineBinaryStore::lookup_sidecar(const StoreKey& key, std::vector<uint8_t>& out_sidecar) const {
    const prepare_stats::Scope timed(prepare_stats::Bucket::store_lookup);
    Entry e{};
    os::Fd dfd = -1;
    {
        std::shared_lock<std::shared_mutex> mlk(map_mu_);
        if (dat_fd_ == os::kNoFd)
            return false;
        auto it = index_.find(key);
        if (it == index_.end())
            return false;
        e = it->second;
        dfd = dat_fd_;
    }
    return read_sidecar_from_dat(dfd, e.dat_offset, e.dat_bytes, out_sidecar);
}

bool PipelineBinaryStore::lookup_alias_sidecar(const StoreKey& alias_key, std::vector<uint8_t>& out_sidecar,
                                               bool* alias_present) const {
    const prepare_stats::Scope timed(prepare_stats::Bucket::store_lookup);
    if (alias_present)
        *alias_present = false;
    Entry e{};
    os::Fd dfd = -1;
    {
        std::shared_lock<std::shared_mutex> mlk(map_mu_);
        if (dat_fd_ == os::kNoFd)
            return false;
        auto ait = aliases_.find(alias_key);
        if (ait == aliases_.end())
            return false;
        if (alias_present)
            *alias_present = true;
        auto it = index_.find(ait->second);
        if (it == index_.end())
            return false;
        e = it->second;
        dfd = dat_fd_;
    }
    return read_sidecar_from_dat(dfd, e.dat_offset, e.dat_bytes, out_sidecar);
}

bool PipelineBinaryStore::ensure_alias(const StoreKey& active, const StoreKey& reusable, StoreKey* out_content,
                                       bool* out_promoted_active) {
    const prepare_stats::Scope timed(prepare_stats::Bucket::store_put);
    if (out_promoted_active)
        *out_promoted_active = false;
    StoreKey content{};
    bool write_active = false;
    bool write_reusable = false;
    bool promoted_active = false;
    const uint64_t want_epoch = active_epoch_.load(std::memory_order_acquire);
    {
        std::shared_lock<std::shared_mutex> mlk(map_mu_);
        if (dat_fd_ == os::kNoFd)
            return false;
        const auto valid_target = [&](const StoreKey& alias, StoreKey& dst) -> bool {
            const auto ait = aliases_.find(alias);
            if (ait == aliases_.end() || index_.find(ait->second) == index_.end())
                return false;
            dst = ait->second;
            return true;
        };
        const auto needs_epoch_stamp = [&](const StoreKey& alias) -> bool {
            if (want_epoch == 0)
                return false;
            const auto eit = alias_epochs_.find(alias);
            return eit == alias_epochs_.end() || eit->second != want_epoch;
        };
        if (valid_target(active, content)) {
            if (needs_epoch_stamp(active))
                write_active = true;
            if (active != reusable) {
                StoreKey reusable_target{};
                if (!valid_target(reusable, reusable_target) || reusable_target != content ||
                    needs_epoch_stamp(reusable))
                    write_reusable = true;
            }
        } else if (active != reusable && valid_target(reusable, content)) {
            write_active = true;
            promoted_active = true;
            if (needs_epoch_stamp(reusable))
                write_reusable = true;
        } else {
            return false;
        }
    }
    if (write_reusable)
        (void)put_alias(reusable, content);
    if (write_active) {
        if (!put_alias(active, content))
            return !promoted_active;
        if (promoted_active && out_promoted_active)
            *out_promoted_active = true;
    }
    if (out_content)
        *out_content = content;
    return true;
}

bool PipelineBinaryStore::lookup(const StoreKey& key, std::vector<uint8_t>& out_sidecar,
                                 std::vector<PipelineBinaryBlob>& out_blobs) const {
    const prepare_stats::Scope timed(prepare_stats::Bucket::store_lookup);
    Entry e{};
    os::Fd dfd = os::kNoFd;
    {
        std::shared_lock<std::shared_mutex> mlk(map_mu_);
        if (dat_fd_ == os::kNoFd)
            return false;
        auto it = index_.find(key);
        if (it == index_.end())
            return false;
        e = it->second;
        dfd = dat_fd_;
    }
    return read_entry_from_dat(dfd, e.dat_offset, e.dat_bytes, e.payload_crc, out_sidecar, out_blobs);
}

bool PipelineBinaryStore::put(const StoreKey& key, const uint8_t* sidecar, size_t sidecar_bytes,
                              const std::vector<PipelineBinaryBlob>& blobs, bool replace) {
    const prepare_stats::Scope timed(prepare_stats::Bucket::store_put);
    if (blobs.empty() || blobs.size() > 64)
        return false;
    bool any_shared = false;
    for (const PipelineBinaryBlob& b : blobs) {
        if (b.key_size == 0 || b.key_size > 32 || b.data.empty())
            return false;
        if (b.data.size() >= kSharedBlobMinBytes)
            any_shared = true;
    }

    if (!replace) {
        std::shared_lock<std::shared_mutex> mlk(map_mu_);
        if (idx_fd_ == os::kNoFd || dat_fd_ == os::kNoFd || fail_writes_for_test_)
            return false;
        if (index_.find(key) != index_.end())
            return true;
    }

    // Compute expensive FNV1a-64/32 blob hashes (and inline-only payload serialization/CRC) outside `write_mu_` so
    // concurrent prebuild workers do not serialize on byte-by-byte hashing under the write lock.
    struct PrehashedBlob {
        SharedBlobKey sk{};
        uint32_t data_crc = 0;
        bool has_crc = false;
    };
    std::vector<PrehashedBlob> prehashed;
    SidecarWriter prebuilt_inline;
    uint32_t prebuilt_inline_crc = 0;
    if (any_shared) {
        prehashed.resize(blobs.size());
        for (size_t i = 0; i < blobs.size(); ++i) {
            const PipelineBinaryBlob& b = blobs[i];
            if (b.data.size() < kSharedBlobMinBytes)
                continue;
            prehashed[i].sk = {fnv1a_64(b.data.data(), b.data.size()), fnv1a_64(b.key, b.key_size),
                               uint32_t(b.data.size())};
            bool already_shared = false;
            if (!replace) {
                std::shared_lock<std::shared_mutex> mlk(map_mu_);
                already_shared = shared_blobs_.find(prehashed[i].sk) != shared_blobs_.end();
            }
            if (!already_shared) {
                prehashed[i].data_crc = fnv1a_32(b.data.data(), b.data.size());
                prehashed[i].has_crc = true;
            }
        }
    } else {
        prebuilt_inline.put_u32(uint32_t(sidecar_bytes));
        if (sidecar_bytes)
            prebuilt_inline.put_bytes(sidecar, sidecar_bytes);
        prebuilt_inline.put_u32(uint32_t(blobs.size()));
        for (const PipelineBinaryBlob& b : blobs) {
            prebuilt_inline.put_u32(b.key_size);
            prebuilt_inline.put_bytes(b.key, b.key_size);
            prebuilt_inline.put_u8(kBlobEncodingInline);
            prebuilt_inline.put_u32(uint32_t(b.data.size()));
            prebuilt_inline.put_bytes(b.data.data(), b.data.size());
        }
        prebuilt_inline_crc = fnv1a_32(prebuilt_inline.data(), prebuilt_inline.size());
    }

    std::lock_guard<std::mutex> wlk(write_mu_);
    if (idx_fd_ == os::kNoFd || dat_fd_ == os::kNoFd || fail_writes_for_test_)
        return false;
    if (!replace) {
        std::shared_lock<std::shared_mutex> mlk(map_mu_);
        if (index_.find(key) != index_.end())
            return true;
    }

    SidecarWriter w_shared;
    const SidecarWriter* w_ptr = &prebuilt_inline;
    uint32_t crc = prebuilt_inline_crc;
    if (any_shared) {
        w_shared.put_u32(uint32_t(sidecar_bytes));
        if (sidecar_bytes)
            w_shared.put_bytes(sidecar, sidecar_bytes);
        w_shared.put_u32(uint32_t(blobs.size()));
        for (size_t i = 0; i < blobs.size(); ++i) {
            const PipelineBinaryBlob& b = blobs[i];
            w_shared.put_u32(b.key_size);
            w_shared.put_bytes(b.key, b.key_size);
            if (b.data.size() >= kSharedBlobMinBytes) {
                const SharedBlobKey& sk = prehashed[i].sk;
                SharedBlobLoc loc{};
                bool found = false;
                if (!replace) {
                    std::shared_lock<std::shared_mutex> mlk(map_mu_);
                    if (auto it = shared_blobs_.find(sk); it != shared_blobs_.end()) {
                        loc = it->second;
                        found = true;
                    }
                }
                if (!found) {
                    const uint32_t bcrc =
                        prehashed[i].has_crc ? prehashed[i].data_crc : fnv1a_32(b.data.data(), b.data.size());
                    const uint64_t boff = dat_end_;
                    if (!pwrite_all(dat_fd_, b.data.data(), b.data.size(), boff))
                        return false;
                    IndexRecord srec{};
                    srec.key_lo = sk.data_hash;
                    srec.key_hi = sk.key_hash;
                    srec.dat_offset = boff;
                    srec.dat_bytes = uint32_t(b.data.size());
                    srec.payload_crc = bcrc;
                    srec.kind = kRecordKindSharedBlob;
                    srec.record_hash = hash_index_record(srec);
                    if (!pwrite_all(idx_fd_, &srec, sizeof srec, idx_end_))
                        return false;
                    dat_end_ += b.data.size();
                    idx_end_ += sizeof srec;
                    loc = {boff, uint32_t(b.data.size()), bcrc};
                    std::unique_lock<std::shared_mutex> mlk(map_mu_);
                    shared_blobs_[sk] = loc;
                }
                w_shared.put_u8(kBlobEncodingSharedRef);
                w_shared.put_u64(loc.dat_offset);
                w_shared.put_u32(loc.dat_bytes);
                w_shared.put_u32(loc.data_crc);
            } else {
                w_shared.put_u8(kBlobEncodingInline);
                w_shared.put_u32(uint32_t(b.data.size()));
                w_shared.put_bytes(b.data.data(), b.data.size());
            }
        }
        crc = fnv1a_32(w_shared.data(), w_shared.size());
        w_ptr = &w_shared;
    }
    const uint64_t dat_off = dat_end_;
    if (!pwrite_all(dat_fd_, w_ptr->data(), w_ptr->size(), dat_off))
        return false;

    IndexRecord rec{};
    rec.key_lo = key.lo;
    rec.key_hi = key.hi;
    rec.dat_offset = dat_off;
    rec.dat_bytes = uint32_t(w_ptr->size());
    rec.payload_crc = crc;
    rec.kind = kRecordKindPipeline;
    rec.record_hash = hash_index_record(rec);
    if (!pwrite_all(idx_fd_, &rec, sizeof rec, idx_end_))
        return false;

    dat_end_ += w_ptr->size();
    idx_end_ += sizeof rec;
    std::unique_lock<std::shared_mutex> mlk(map_mu_);
    index_[key] = {dat_off, uint32_t(w_ptr->size()), crc};
    return true;
}

bool PipelineBinaryStore::alias_target(const StoreKey& alias_key, StoreKey& out_content_key,
                                       bool* out_target_present) const {
    if (out_target_present)
        *out_target_present = false;
    std::shared_lock<std::shared_mutex> mlk(map_mu_);
    if (dat_fd_ == os::kNoFd)
        return false;
    const auto it = aliases_.find(alias_key);
    if (it == aliases_.end())
        return false;
    out_content_key = it->second;
    if (out_target_present)
        *out_target_present = index_.find(it->second) != index_.end();
    return true;
}

bool PipelineBinaryStore::rewrite_sidecar(const StoreKey& key, const uint8_t* sidecar, size_t sidecar_bytes) {
    const prepare_stats::Scope timed(prepare_stats::Bucket::store_put);
    std::lock_guard<std::mutex> wlk(write_mu_);
    if (idx_fd_ == os::kNoFd || dat_fd_ == os::kNoFd || fail_writes_for_test_)
        return false;
    Entry e{};
    {
        std::shared_lock<std::shared_mutex> mlk(map_mu_);
        const auto it = index_.find(key);
        if (it == index_.end())
            return false;
        e = it->second;
    }
    std::vector<uint8_t> raw(e.dat_bytes);
    if (!pread_all(dat_fd_, raw.data(), raw.size(), e.dat_offset) || fnv1a_32(raw.data(), raw.size()) != e.payload_crc)
        return false;
    uint32_t old_sidecar_bytes = 0;
    if (raw.size() < sizeof old_sidecar_bytes)
        return false;
    std::memcpy(&old_sidecar_bytes, raw.data(), sizeof old_sidecar_bytes);
    const size_t blobs_at = sizeof old_sidecar_bytes + size_t(old_sidecar_bytes);
    if (blobs_at > raw.size())
        return false;
    SidecarWriter w;
    w.put_u32(uint32_t(sidecar_bytes));
    if (sidecar_bytes)
        w.put_bytes(sidecar, sidecar_bytes);
    w.put_bytes(raw.data() + blobs_at, raw.size() - blobs_at);
    const uint32_t crc = fnv1a_32(w.data(), w.size());
    const uint64_t dat_off = dat_end_;
    if (!pwrite_all(dat_fd_, w.data(), w.size(), dat_off))
        return false;
    IndexRecord rec{};
    rec.key_lo = key.lo;
    rec.key_hi = key.hi;
    rec.dat_offset = dat_off;
    rec.dat_bytes = uint32_t(w.size());
    rec.payload_crc = crc;
    rec.kind = kRecordKindPipeline;
    rec.record_hash = hash_index_record(rec);
    if (!pwrite_all(idx_fd_, &rec, sizeof rec, idx_end_))
        return false;
    dat_end_ += w.size();
    idx_end_ += sizeof rec;
    std::unique_lock<std::shared_mutex> mlk(map_mu_);
    index_[key] = {dat_off, uint32_t(w.size()), crc};
    return true;
}

void PipelineBinaryStore::set_active_epoch(uint64_t epoch) noexcept {
    active_epoch_.store(epoch, std::memory_order_release);
}

void PipelineBinaryStore::record_epoch_order_locked(uint64_t epoch) {
    if (epoch == 0)
        return;
    if (!epoch_order_.empty() && epoch_order_.back() == epoch)
        return;
    epoch_order_.erase(std::remove(epoch_order_.begin(), epoch_order_.end(), epoch), epoch_order_.end());
    epoch_order_.push_back(epoch);
}

bool PipelineBinaryStore::ensure_disk_epoch_locked(uint64_t epoch) {
    if (epoch == 0 || disk_epoch_ == epoch)
        return true;
    IndexRecord erec{};
    erec.key_lo = epoch;
    erec.key_hi = 0;
    erec.dat_offset = 0;
    erec.dat_bytes = 0;
    erec.payload_crc = 0;
    erec.kind = kRecordKindEpoch;
    erec.record_hash = hash_index_record(erec);
    if (!pwrite_all(idx_fd_, &erec, sizeof erec, idx_end_))
        return false;
    idx_end_ += sizeof erec;
    disk_epoch_ = epoch;
    return true;
}

bool PipelineBinaryStore::put_alias(const StoreKey& alias_key, const StoreKey& content_key) {
    const prepare_stats::Scope timed(prepare_stats::Bucket::store_put);
    if (shadow_)
        shadow_note_put(alias_key, content_key);
    const uint64_t epoch = active_epoch_.load(std::memory_order_acquire);
    {
        std::shared_lock<std::shared_mutex> mlk(map_mu_);
        if (idx_fd_ == os::kNoFd || dat_fd_ == os::kNoFd || fail_writes_for_test_)
            return false;
        if (auto it = aliases_.find(alias_key); it != aliases_.end() && it->second == content_key) {
            if (epoch == 0)
                return true;
            if (auto eit = alias_epochs_.find(alias_key); eit != alias_epochs_.end() && eit->second == epoch)
                return true;
        }
    }
    std::lock_guard<std::mutex> wlk(write_mu_);
    if (idx_fd_ == os::kNoFd || dat_fd_ == os::kNoFd || fail_writes_for_test_)
        return false;
    {
        std::shared_lock<std::shared_mutex> mlk(map_mu_);
        if (auto it = aliases_.find(alias_key); it != aliases_.end() && it->second == content_key) {
            if (epoch == 0)
                return true;
            if (auto eit = alias_epochs_.find(alias_key); eit != alias_epochs_.end() && eit->second == epoch)
                return true;
        }
    }
    if (!ensure_disk_epoch_locked(epoch))
        return false;
    IndexRecord rec{};
    rec.key_lo = alias_key.lo;
    rec.key_hi = alias_key.hi;
    rec.dat_offset = content_key.lo;
    rec.dat_bytes = uint32_t(content_key.hi);
    rec.payload_crc = uint32_t(content_key.hi >> 32);
    rec.kind = kRecordKindAlias;
    rec.record_hash = hash_index_record(rec);
    if (!pwrite_all(idx_fd_, &rec, sizeof rec, idx_end_))
        return false;
    idx_end_ += sizeof rec;
    std::unique_lock<std::shared_mutex> mlk(map_mu_);
    aliases_[alias_key] = content_key;
    alias_epochs_[alias_key] = epoch;
    record_epoch_order_locked(epoch);
    return true;
}

bool PipelineBinaryStore::compact(const CompactOptions& opts, CompactStats* out_stats) {
    CompactStats stats{};
    std::lock_guard<std::mutex> wlk(write_mu_);
    std::unique_lock<std::shared_mutex> mlk(map_mu_);
    if (idx_fd_ == os::kNoFd || dat_fd_ == os::kNoFd || fail_writes_for_test_)
        return false;

    stats.before_idx_bytes = idx_end_;
    stats.before_dat_bytes = dat_end_;
    stats.after_idx_bytes = idx_end_;
    stats.after_dat_bytes = dat_end_;
    stats.aliases_before = aliases_.size();
    stats.aliases_after = aliases_.size();
    stats.entries_before = index_.size();
    stats.entries_after = index_.size();
    stats.shared_blobs_before = shared_blobs_.size();
    stats.shared_blobs_after = shared_blobs_.size();

    // 1. Choose the set of aliases to retain.
    std::vector<std::pair<StoreKey, StoreKey>> kept_aliases;
    kept_aliases.reserve(aliases_.size());
    std::unordered_set<uint64_t> kept_epochs;
    if (opts.keep_aliases != nullptr) {
        for (const auto& [akey, ckey] : aliases_) {
            if (opts.keep_aliases->count(akey) != 0 && index_.find(ckey) != index_.end())
                kept_aliases.emplace_back(akey, ckey);
        }
    } else if (opts.keep_recent_epochs > 0) {
        auto has_recorded_epoch = [&](uint64_t ep) {
            return ep != 0 && std::find(epoch_order_.begin(), epoch_order_.end(), ep) != epoch_order_.end();
        };
        // Only count an explicit active_epoch against keep_recent_epochs if aliases for that epoch actually exist in
        // the store, so an unseen/unmixed version tag cannot consume a retention slot and evict a real recent epoch.
        if (has_recorded_epoch(opts.active_epoch))
            kept_epochs.insert(opts.active_epoch);
        for (auto it = epoch_order_.rbegin(); it != epoch_order_.rend() && kept_epochs.size() < opts.keep_recent_epochs;
             ++it) {
            if (*it != 0)
                kept_epochs.insert(*it);
        }
        const uint64_t cur_active = active_epoch_.load(std::memory_order_acquire);
        if (has_recorded_epoch(cur_active) && kept_epochs.size() < opts.keep_recent_epochs)
            kept_epochs.insert(cur_active);
        if (!kept_epochs.empty()) {
            for (const auto& [akey, ckey] : aliases_) {
                if (index_.find(ckey) == index_.end())
                    continue;
                const auto eit = alias_epochs_.find(akey);
                const uint64_t ep = eit != alias_epochs_.end() ? eit->second : 0;
                if (kept_epochs.count(ep) != 0)
                    kept_aliases.emplace_back(akey, ckey);
            }
        }
        // Safety guard: never drop every alias in a non-empty store when epoch filtering matched nothing (e.g., a
        // legacy store before any epoch-tagged prebuild ran). Fall back to keeping all valid aliases so superseded
        // content records can still be reclaimed safely.
        if (kept_aliases.empty() && !aliases_.empty() && !opts.allow_empty_result) {
            for (const auto& [akey, ckey] : aliases_)
                if (index_.find(ckey) != index_.end())
                    kept_aliases.emplace_back(akey, ckey);
        }
    } else {
        for (const auto& [akey, ckey] : aliases_)
            if (index_.find(ckey) != index_.end())
                kept_aliases.emplace_back(akey, ckey);
    }

    // 2. Collect unique content keys reachable from kept aliases (or all entries if the store has no aliases and
    //    no explicit alias/epoch filter was supplied).
    std::vector<StoreKey> kept_content_keys;
    {
        std::unordered_set<StoreKey, StoreKeyHash> seen_ckeys;
        if (aliases_.empty() && opts.keep_aliases == nullptr && opts.keep_recent_epochs == 0) {
            kept_content_keys.reserve(index_.size());
            for (const auto& [ckey, _] : index_)
                kept_content_keys.push_back(ckey);
        } else {
            kept_content_keys.reserve(kept_aliases.size());
            for (const auto& [_, ckey] : kept_aliases) {
                if (seen_ckeys.insert(ckey).second)
                    kept_content_keys.push_back(ckey);
            }
        }
    }

    // 3. Pass 1: Scan kept content payloads (headers only; does not read shared blobs) to measure exact live vs dead
    //    bytes in pipelines.bin.dat and skip compaction cleanly if below threshold.
    struct SharedRefId {
        uint64_t offset = 0;
        uint32_t size = 0;
        uint32_t crc = 0;
        bool operator==(const SharedRefId&) const = default;
    };
    struct SharedRefIdHash {
        size_t operator()(const SharedRefId& k) const noexcept {
            return size_t(k.offset ^ (uint64_t(k.size) * 0x9e3779b97f4a7c15ull) ^ (uint64_t(k.crc) << 32));
        }
    };

    std::vector<StoreKey> valid_content_keys;
    valid_content_keys.reserve(kept_content_keys.size());
    std::unordered_set<SharedRefId, SharedRefIdHash> seen_shared_refs;
    uint64_t live_dat_bytes = 0;
    std::vector<uint8_t> raw_buf;
    for (const StoreKey& ckey : kept_content_keys) {
        const auto it = index_.find(ckey);
        if (it == index_.end())
            continue;
        const Entry& e = it->second;
        raw_buf.resize(e.dat_bytes);
        if (!pread_all(dat_fd_, raw_buf.data(), raw_buf.size(), e.dat_offset) ||
            fnv1a_32(raw_buf.data(), raw_buf.size()) != e.payload_crc)
            continue;
        SidecarReader r(raw_buf.data(), raw_buf.size());
        uint32_t sidecar_bytes = 0;
        if (!r.get_u32(sidecar_bytes) || sidecar_bytes > r.remaining())
            continue;
        if (sidecar_bytes && !r.skip(sidecar_bytes))
            continue;
        uint32_t blob_count = 0;
        if (!r.get_u32(blob_count) || blob_count == 0 || blob_count > 64)
            continue;
        bool ok = true;
        std::vector<SharedRefId> entry_refs;
        for (uint32_t bi = 0; bi < blob_count; ++bi) {
            uint32_t key_size = 0;
            uint8_t key_buf[32];
            uint8_t encoding = 0;
            if (!r.get_u32(key_size) || key_size == 0 || key_size > 32 || !r.get_bytes(key_buf, key_size) ||
                !r.get_u8(encoding)) {
                ok = false;
                break;
            }
            if (encoding == kBlobEncodingInline) {
                uint32_t data_size = 0;
                if (!r.get_u32(data_size) || data_size == 0 || !r.skip(data_size)) {
                    ok = false;
                    break;
                }
            } else if (encoding == kBlobEncodingSharedRef) {
                uint64_t ref_offset = 0;
                uint32_t ref_size = 0;
                uint32_t ref_crc = 0;
                if (!r.get_u64(ref_offset) || !r.get_u32(ref_size) || !r.get_u32(ref_crc) ||
                    ref_offset < sizeof(StoreHeader) || ref_size == 0 || ref_offset > dat_end_ ||
                    ref_size > dat_end_ - ref_offset) {
                    ok = false;
                    break;
                }
                entry_refs.push_back({ref_offset, ref_size, ref_crc});
            } else {
                ok = false;
                break;
            }
        }
        if (!ok || !r.eof())
            continue;
        valid_content_keys.push_back(ckey);
        live_dat_bytes += e.dat_bytes;
        for (const SharedRefId& ref : entry_refs) {
            if (seen_shared_refs.insert(ref).second)
                live_dat_bytes += ref.size;
        }
    }

    const uint64_t live_total = sizeof(StoreHeader) + live_dat_bytes;
    const uint64_t dead_dat_bytes = dat_end_ > live_total ? (dat_end_ - live_total) : 0;
    stats.live_dat_bytes = live_dat_bytes;
    stats.dead_dat_bytes = dead_dat_bytes;

    const bool below_bytes = opts.min_dead_bytes > 0 && dead_dat_bytes < opts.min_dead_bytes;
    const bool below_ratio =
        opts.min_dead_to_live_ratio > 0 && dead_dat_bytes <= uint64_t(opts.min_dead_to_live_ratio) * live_dat_bytes;
    if (below_bytes || below_ratio) {
        stats.skipped_below_threshold = true;
        if (out_stats)
            *out_stats = stats;
        return true;
    }

    // 4. Pass 2: Stream kept shared blobs and kept pipeline payloads (with relocated shared-blob offsets & recomputed
    //    CRCs) to .dat.tmp and fresh IndexRecords to .idx.tmp.
    const std::string idx_path = dir_ + "/pipelines.bin.idx";
    const std::string dat_path = dir_ + "/pipelines.bin.dat";
    const std::string idx_tmp_path = idx_path + ".tmp";
    const std::string dat_tmp_path = dat_path + ".tmp";

    os::Fd idx_tmp = open_rw_truncate(idx_tmp_path);
    os::Fd dat_tmp = open_rw_truncate(dat_tmp_path);
    auto cleanup_tmps = [&]() {
        if (idx_tmp != os::kNoFd) {
            os::close(idx_tmp);
            idx_tmp = os::kNoFd;
        }
        if (dat_tmp != os::kNoFd) {
            os::close(dat_tmp);
            dat_tmp = os::kNoFd;
        }
        (void)os::unlink_path(idx_tmp_path);
        (void)os::unlink_path(dat_tmp_path);
    };
    if (idx_tmp == os::kNoFd || dat_tmp == os::kNoFd) {
        cleanup_tmps();
        return false;
    }

    const StoreHeader hdr = make_header(fp_);
    if (!pwrite_all(idx_tmp, &hdr, sizeof hdr, 0) || !pwrite_all(dat_tmp, &hdr, sizeof hdr, 0)) {
        cleanup_tmps();
        return false;
    }
    uint64_t new_dat_end = sizeof(StoreHeader);
    std::vector<IndexRecord> new_idx_recs;
    new_idx_recs.reserve(valid_content_keys.size() + seen_shared_refs.size() + kept_aliases.size() + 8);

    std::unordered_map<StoreKey, Entry, StoreKeyHash> new_index;
    std::unordered_map<StoreKey, StoreKey, StoreKeyHash> new_aliases;
    std::unordered_map<StoreKey, uint64_t, StoreKeyHash> new_alias_epochs;
    std::unordered_map<SharedBlobKey, SharedBlobLoc, SharedBlobKeyHash> new_shared_blobs;
    std::unordered_map<SharedRefId, SharedBlobLoc, SharedRefIdHash> relocated_shared;
    new_index.reserve(valid_content_keys.size());
    new_shared_blobs.reserve(seen_shared_refs.size());
    relocated_shared.reserve(seen_shared_refs.size());

    std::vector<uint8_t> sc_buf;
    std::vector<uint8_t> blob_buf;
    for (const StoreKey& ckey : valid_content_keys) {
        const Entry& e = index_.at(ckey);
        raw_buf.resize(e.dat_bytes);
        if (!pread_all(dat_fd_, raw_buf.data(), raw_buf.size(), e.dat_offset) ||
            fnv1a_32(raw_buf.data(), raw_buf.size()) != e.payload_crc)
            continue;

        SidecarReader r(raw_buf.data(), raw_buf.size());
        uint32_t sidecar_bytes = 0;
        if (!r.get_u32(sidecar_bytes) || sidecar_bytes > r.remaining())
            continue;
        SidecarWriter w;
        w.put_u32(sidecar_bytes);
        if (sidecar_bytes) {
            sc_buf.resize(sidecar_bytes);
            if (!r.get_bytes(sc_buf.data(), sidecar_bytes))
                continue;
            w.put_bytes(sc_buf.data(), sidecar_bytes);
        }
        uint32_t blob_count = 0;
        if (!r.get_u32(blob_count) || blob_count == 0 || blob_count > 64)
            continue;
        w.put_u32(blob_count);

        bool entry_ok = true;
        for (uint32_t bi = 0; bi < blob_count; ++bi) {
            uint32_t key_size = 0;
            uint8_t key_buf[32]{};
            uint8_t encoding = 0;
            if (!r.get_u32(key_size) || key_size == 0 || key_size > 32 || !r.get_bytes(key_buf, key_size) ||
                !r.get_u8(encoding)) {
                entry_ok = false;
                break;
            }
            w.put_u32(key_size);
            w.put_bytes(key_buf, key_size);
            if (encoding == kBlobEncodingInline) {
                uint32_t data_size = 0;
                if (!r.get_u32(data_size) || data_size == 0 || data_size > r.remaining()) {
                    entry_ok = false;
                    break;
                }
                blob_buf.resize(data_size);
                if (!r.get_bytes(blob_buf.data(), data_size)) {
                    entry_ok = false;
                    break;
                }
                w.put_u8(kBlobEncodingInline);
                w.put_u32(data_size);
                w.put_bytes(blob_buf.data(), data_size);
            } else if (encoding == kBlobEncodingSharedRef) {
                uint64_t ref_offset = 0;
                uint32_t ref_size = 0;
                uint32_t ref_crc = 0;
                if (!r.get_u64(ref_offset) || !r.get_u32(ref_size) || !r.get_u32(ref_crc)) {
                    entry_ok = false;
                    break;
                }
                const SharedRefId rid{ref_offset, ref_size, ref_crc};
                SharedBlobLoc new_loc{};
                if (auto rit = relocated_shared.find(rid); rit != relocated_shared.end()) {
                    new_loc = rit->second;
                } else {
                    blob_buf.resize(ref_size);
                    if (!pread_all(dat_fd_, blob_buf.data(), ref_size, ref_offset) ||
                        fnv1a_32(blob_buf.data(), ref_size) != ref_crc) {
                        entry_ok = false;
                        break;
                    }
                    const SharedBlobKey sk{fnv1a_64(blob_buf.data(), ref_size), fnv1a_64(key_buf, key_size), ref_size};
                    if (auto sit = new_shared_blobs.find(sk); sit != new_shared_blobs.end()) {
                        new_loc = sit->second;
                    } else {
                        const uint64_t boff = new_dat_end;
                        if (!pwrite_all(dat_tmp, blob_buf.data(), ref_size, boff)) {
                            cleanup_tmps();
                            return false;
                        }
                        IndexRecord srec{};
                        srec.key_lo = sk.data_hash;
                        srec.key_hi = sk.key_hash;
                        srec.dat_offset = boff;
                        srec.dat_bytes = ref_size;
                        srec.payload_crc = ref_crc;
                        srec.kind = kRecordKindSharedBlob;
                        srec.record_hash = hash_index_record(srec);
                        new_idx_recs.push_back(srec);
                        new_dat_end += ref_size;
                        new_loc = {boff, ref_size, ref_crc};
                        new_shared_blobs[sk] = new_loc;
                    }
                    relocated_shared[rid] = new_loc;
                }
                w.put_u8(kBlobEncodingSharedRef);
                w.put_u64(new_loc.dat_offset);
                w.put_u32(new_loc.dat_bytes);
                w.put_u32(new_loc.data_crc);
            } else {
                entry_ok = false;
                break;
            }
        }
        if (!entry_ok || !r.eof())
            continue;

        const uint32_t new_crc = fnv1a_32(w.data(), w.size());
        const uint64_t new_off = new_dat_end;
        if (!pwrite_all(dat_tmp, w.data(), w.size(), new_off)) {
            cleanup_tmps();
            return false;
        }
        IndexRecord prec{};
        prec.key_lo = ckey.lo;
        prec.key_hi = ckey.hi;
        prec.dat_offset = new_off;
        prec.dat_bytes = uint32_t(w.size());
        prec.payload_crc = new_crc;
        prec.kind = kRecordKindPipeline;
        prec.record_hash = hash_index_record(prec);
        new_idx_recs.push_back(prec);
        new_index[ckey] = {new_off, uint32_t(w.size()), new_crc};
        new_dat_end += w.size();
    }

    // Group kept aliases by epoch in chronological order so re-opening preserves epoch_order_ and alias_epochs_.
    std::unordered_map<uint64_t, std::vector<std::pair<StoreKey, StoreKey>>> aliases_by_epoch;
    for (const auto& [akey, ckey] : kept_aliases) {
        if (new_index.find(ckey) == new_index.end())
            continue;
        const auto eit = alias_epochs_.find(akey);
        const uint64_t ep = eit != alias_epochs_.end() ? eit->second : 0;
        aliases_by_epoch[ep].emplace_back(akey, ckey);
    }
    std::vector<uint64_t> emit_epochs;
    if (aliases_by_epoch.count(0) != 0)
        emit_epochs.push_back(0);
    for (uint64_t ep : epoch_order_) {
        if (ep != 0 && aliases_by_epoch.count(ep) != 0)
            emit_epochs.push_back(ep);
    }
    for (const auto& [ep, _] : aliases_by_epoch) {
        if (ep != 0 && std::find(emit_epochs.begin(), emit_epochs.end(), ep) == emit_epochs.end())
            emit_epochs.push_back(ep);
    }

    std::vector<uint64_t> new_epoch_order;
    uint64_t new_disk_epoch = 0;
    for (uint64_t ep : emit_epochs) {
        if (ep != 0) {
            IndexRecord erec{};
            erec.key_lo = ep;
            erec.key_hi = 0;
            erec.dat_offset = 0;
            erec.dat_bytes = 0;
            erec.payload_crc = 0;
            erec.kind = kRecordKindEpoch;
            erec.record_hash = hash_index_record(erec);
            new_idx_recs.push_back(erec);
            new_epoch_order.push_back(ep);
            new_disk_epoch = ep;
        }
        for (const auto& [akey, ckey] : aliases_by_epoch[ep]) {
            IndexRecord arec{};
            arec.key_lo = akey.lo;
            arec.key_hi = akey.hi;
            arec.dat_offset = ckey.lo;
            arec.dat_bytes = uint32_t(ckey.hi);
            arec.payload_crc = uint32_t(ckey.hi >> 32);
            arec.kind = kRecordKindAlias;
            arec.record_hash = hash_index_record(arec);
            new_idx_recs.push_back(arec);
            new_aliases[akey] = ckey;
            new_alias_epochs[akey] = ep;
        }
    }

    if (!new_idx_recs.empty() &&
        !pwrite_all(idx_tmp, new_idx_recs.data(), new_idx_recs.size() * sizeof(IndexRecord), sizeof(StoreHeader))) {
        cleanup_tmps();
        return false;
    }
    const uint64_t new_idx_end = sizeof(StoreHeader) + new_idx_recs.size() * sizeof(IndexRecord);

    if (os::flush_fd(dat_tmp) != 0 || os::flush_fd(idx_tmp) != 0) {
        cleanup_tmps();
        return false;
    }
    os::close(idx_tmp);
    idx_tmp = os::kNoFd;
    os::close(dat_tmp);
    dat_tmp = os::kNoFd;

    // 5. Close live handles while still holding pipelines.bin.lock so Windows MoveFileExW can replace atomically.
    os::close(idx_fd_);
    idx_fd_ = os::kNoFd;
    os::close(dat_fd_);
    dat_fd_ = os::kNoFd;

    if (os::rename_path(dat_tmp_path, dat_path, /*replace=*/true) != 0) {
        (void)os::unlink_path(idx_tmp_path);
        (void)os::unlink_path(dat_tmp_path);
        idx_fd_ = open_rw(idx_path);
        dat_fd_ = open_rw(dat_path);
        return false;
    }
    if (os::rename_path(idx_tmp_path, idx_path, /*replace=*/true) != 0) {
        (void)os::unlink_path(idx_tmp_path);
        return false;
    }
    (void)os::sync_path(dir_);

    idx_fd_ = open_rw(idx_path);
    dat_fd_ = open_rw(dat_path);
    if (idx_fd_ == os::kNoFd || dat_fd_ == os::kNoFd) {
        if (idx_fd_ != os::kNoFd) {
            os::close(idx_fd_);
            idx_fd_ = os::kNoFd;
        }
        if (dat_fd_ != os::kNoFd) {
            os::close(dat_fd_);
            dat_fd_ = os::kNoFd;
        }
        return false;
    }

    index_ = std::move(new_index);
    aliases_ = std::move(new_aliases);
    alias_epochs_ = std::move(new_alias_epochs);
    epoch_order_ = std::move(new_epoch_order);
    shared_blobs_ = std::move(new_shared_blobs);
    disk_epoch_ = new_disk_epoch;
    idx_end_ = new_idx_end;
    dat_end_ = new_dat_end;

    stats.compacted = true;
    stats.after_idx_bytes = idx_end_;
    stats.after_dat_bytes = dat_end_;
    stats.aliases_after = aliases_.size();
    stats.entries_after = index_.size();
    stats.shared_blobs_after = shared_blobs_.size();
    if (out_stats)
        *out_stats = stats;
    return true;
}

bool PipelineBinaryStore::compact_dir(const std::string& dir, const CompactOptions& opts, CompactStats* out_stats) {
    if (dir.empty())
        return true;
    const std::string idx_path = dir + "/pipelines.bin.idx";
    StoreHeader hdr{};
    const os::Fd fd = os::open_read(idx_path);
    if (fd == os::kNoFd)
        return true;
    const bool whole = pread_all(fd, &hdr, sizeof hdr, 0);
    os::close(fd);
    if (!whole || std::memcmp(hdr.magic, kStoreMagic, sizeof hdr.magic) != 0 || hdr.format_version != kFormatVersion)
        return true;
    PipelineBinaryStore store;
    if (!store.open(dir, fingerprint_from_header(hdr)))
        return false;
    const bool ok = store.compact(opts, out_stats);
    store.close();
    return ok;
}

} // namespace host::gfx
