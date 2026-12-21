#include "vehicle_2lyr_lock.h"

#include <atomic>
#include <cstdint>

extern "C" {
uint64_t vehicle_2lyr_slot_ensure_resume = 0;
uint64_t __attribute__((ms_abi)) vehicle_2lyr_slot_ensure_invoke_stock(void* self, uint32_t size, void* slot);
}

namespace host::app {
namespace {

using LockFn = void __attribute__((ms_abi)) (*)(void* lock_obj);

std::atomic<bool> g_applied{false};
void* g_lock_object = nullptr;
LockFn g_lock_fn = nullptr;
LockFn g_unlock_fn = nullptr;

extern "C" uint64_t __attribute__((ms_abi)) vehicle_2lyr_slot_ensure_wrapper(void* self, uint32_t size, void* slot) {
    g_lock_fn(g_lock_object);
    const uint64_t result = vehicle_2lyr_slot_ensure_invoke_stock(self, size, slot);
    g_unlock_fn(g_lock_object);
    return result;
}

} // namespace

void* vehicle_2lyr_slot_ensure_entry() noexcept {
    return reinterpret_cast<void*>(&vehicle_2lyr_slot_ensure_wrapper);
}

bool vehicle_2lyr_slot_ensure_on_applied(const PatchSite& site, std::string& err) {
    uint64_t lock_obj = 0;
    uint64_t lock_fn = 0;
    uint64_t unlock_fn = 0;
    if (!site.target("lock_object", lock_obj, err) || !site.target("lock_fn", lock_fn, err) ||
        !site.target("unlock_fn", unlock_fn, err))
        return false;
    vehicle_2lyr_slot_ensure_resume = site.resume;
    g_lock_object = reinterpret_cast<void*>(lock_obj);
    g_lock_fn = reinterpret_cast<LockFn>(lock_fn);
    g_unlock_fn = reinterpret_cast<LockFn>(unlock_fn);
    g_applied.store(true, std::memory_order_release);
    return true;
}

bool vehicle_2lyr_slot_ensure_hook_applied() noexcept {
    return g_applied.load(std::memory_order_acquire);
}

void vehicle_2lyr_slot_ensure_set_targets_for_test(uint64_t resume_va, uint64_t lock_object, uint64_t lock_fn,
                                                   uint64_t unlock_fn) noexcept {
    vehicle_2lyr_slot_ensure_resume = resume_va;
    g_lock_object = reinterpret_cast<void*>(lock_object);
    g_lock_fn = reinterpret_cast<LockFn>(lock_fn);
    g_unlock_fn = reinterpret_cast<LockFn>(unlock_fn);
}

} // namespace host::app
