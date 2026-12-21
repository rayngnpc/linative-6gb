#include "entity_batch_commit.h"

#include "game_events.h"

#include <atomic>
#include <mutex>

extern "C" {
void entity_batch_update_transform_stub();
void entity_batch_adjust_z_stub();
void entity_batch_copy_dist_stub();

uint64_t entity_batch_update_transform_site = 0;
uint64_t entity_batch_mark_dirty_target = 0;
uint64_t entity_batch_adjust_z_site = 0;
uint64_t entity_batch_copy_dist_site = 0;
} // extern "C"

namespace {

std::atomic<uint64_t> g_eb_commit_calls{0};
std::atomic<uint64_t> g_eb_commit_bytes{0};

std::mutex g_eb_test_mu;
std::atomic<bool> g_eb_has_test_handler{false};
host::app::EntityBatchCommitHandler g_eb_test_handler;

void commit_record_span(uint64_t va, uint64_t bytes, uint64_t site) noexcept {
    if (!va || !bytes)
        return;
    g_eb_commit_calls.fetch_add(1, std::memory_order_relaxed);
    g_eb_commit_bytes.fetch_add(bytes, std::memory_order_relaxed);
    if (__builtin_expect(g_eb_has_test_handler.load(std::memory_order_acquire), 0)) {
        host::app::EntityBatchCommitHandler fn;
        {
            std::lock_guard lk(g_eb_test_mu);
            fn = g_eb_test_handler;
        }
        if (fn) {
            fn(va, bytes, site);
            return;
        }
    }
    host::app::game_events_publish_arena_write(va, bytes, site);
}

} // namespace

extern "C" __attribute__((ms_abi)) void entity_batch_commit_host(uint64_t va, uint64_t bytes, uint64_t site) noexcept {
    commit_record_span(va, bytes, site);
}

namespace host::app {

void* entity_batch_update_transform_entry() {
    return reinterpret_cast<void*>(&entity_batch_update_transform_stub);
}
void* entity_batch_adjust_z_entry() {
    return reinterpret_cast<void*>(&entity_batch_adjust_z_stub);
}
void* entity_batch_copy_dist_entry() {
    return reinterpret_cast<void*>(&entity_batch_copy_dist_stub);
}

bool entity_batch_update_transform_on_applied(const PatchSite& p, std::string& err) {
    uint64_t mark_dirty = 0;
    if (!p.target("mark_dirty", mark_dirty, err))
        return false;
    entity_batch_mark_dirty_target = mark_dirty;
    entity_batch_update_transform_site = p.site;
    return true;
}

bool entity_batch_adjust_z_on_applied(const PatchSite& p, std::string&) {
    entity_batch_adjust_z_site = p.site;
    return true;
}

bool entity_batch_copy_dist_on_applied(const PatchSite& p, std::string&) {
    entity_batch_copy_dist_site = p.site;
    return true;
}

void entity_batch_set_commit_handler_for_test(EntityBatchCommitHandler fn) {
    std::lock_guard lk(g_eb_test_mu);
    g_eb_test_handler = std::move(fn);
    g_eb_has_test_handler.store(static_cast<bool>(g_eb_test_handler), std::memory_order_release);
}

void entity_batch_bind_for_test(uint64_t mark_dirty_target) {
    entity_batch_update_transform_site = 0x144fbbef9ull;
    entity_batch_mark_dirty_target = mark_dirty_target;
    entity_batch_adjust_z_site = 0x140a12557ull;
    entity_batch_copy_dist_site = 0x1455c772eull;
}

uint64_t entity_batch_commit_calls() {
    return g_eb_commit_calls.load(std::memory_order_relaxed);
}

uint64_t entity_batch_commit_bytes() {
    return g_eb_commit_bytes.load(std::memory_order_relaxed);
}

} // namespace host::app
