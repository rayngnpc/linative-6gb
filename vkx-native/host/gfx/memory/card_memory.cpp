#include "gfx/memory/card_memory.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstring>

#include "diag/diag.h"
#include "os/clock.h"
#include "os/process.h"
#include "os/vm.h"

namespace host::gfx::memory {

namespace {

host::os::CheckedMutex g_atfork_mu;
std::vector<CardMemory*> g_atfork_cards HOST_GUARDED_BY(g_atfork_mu);
std::once_flag g_atfork_once;

// POSIX pthread_atfork acquires g_atfork_mu in prepare and releases it in separate parent/child callbacks.
void card_atfork_prepare() HOST_NO_THREAD_SAFETY_ANALYSIS {
    g_atfork_mu.lock();
    for (CardMemory* c : g_atfork_cards)
        c->atfork_prepare();
}

void card_atfork_parent() HOST_NO_THREAD_SAFETY_ANALYSIS {
    for (auto it = g_atfork_cards.rbegin(); it != g_atfork_cards.rend(); ++it)
        (*it)->atfork_parent();
    g_atfork_mu.unlock();
}

void card_atfork_child() HOST_NO_THREAD_SAFETY_ANALYSIS {
    for (auto it = g_atfork_cards.rbegin(); it != g_atfork_cards.rend(); ++it)
        (*it)->atfork_child();
    g_atfork_cards.clear();
    g_atfork_mu.unlock();
}

void ensure_atfork_registered() {
    std::call_once(g_atfork_once, [] { os::at_fork(card_atfork_prepare, card_atfork_parent, card_atfork_child); });
}

bool chained(const void* next, VkStructureType type) {
    for (auto* s = static_cast<const VkBaseInStructure*>(next); s; s = s->pNext)
        if (s->sType == type)
            return true;
    return false;
}

} // namespace

const char* mem_class_name(MemClass c) {
    switch (c) {
    case MemClass::Pages:
        return "pages";
    case MemClass::Texture:
        return "textures";
    case MemClass::Streamed:
        return "streamed";
    case MemClass::Target:
        return "targets";
    case MemClass::Shared:
        return "shared";
    case MemClass::Internal:
        return "internal";
    case MemClass::SysMem:
        return "sysmem";
    }
    return "?";
}

float mem_class_priority(MemClass c) {
    switch (c) {
    case MemClass::Target:
    case MemClass::Shared:
    case MemClass::Internal:
        return 1.0f;
    case MemClass::Pages:
        return 0.8f;
    case MemClass::Texture:
        return 0.6f;
    case MemClass::Streamed:
        return 0.4f;
    case MemClass::SysMem:
        return 0.5f; // not device-local: never chained
    }
    return 0.5f;
}

void CardMemory::OptionalReservation::release() noexcept {
    if (card_) {
        if (bytes_)
            card_->release_reservation(bytes_);
        card_ = nullptr;
        bytes_ = 0;
    }
}

void CardMemory::release_reservation(uint64_t bytes) noexcept {
    host::os::CheckedLockGuard lk(mu_);
    reserved_bytes_ = reserved_bytes_ >= bytes ? reserved_bytes_ - bytes : 0;
}

void CardMemory::note_slab_occupancy(uint64_t used_bytes, uint64_t alloc_bytes, uint64_t dedicated_bytes,
                                     uint64_t streamed_used_bytes, uint64_t streamed_alloc_bytes) noexcept {
    slab_used_bytes_.store(used_bytes, std::memory_order_relaxed);
    slab_alloc_bytes_.store(alloc_bytes, std::memory_order_relaxed);
    slab_dedicated_bytes_.store(dedicated_bytes, std::memory_order_relaxed);
    streamed_slab_used_bytes_.store(streamed_used_bytes, std::memory_order_relaxed);
    streamed_slab_alloc_bytes_.store(streamed_alloc_bytes, std::memory_order_relaxed);
}

void CardMemory::push_pressure_sample_locked(const PressureSample& s) const {
    pressure_ring_[pressure_ring_head_] = s;
    pressure_ring_head_ = (pressure_ring_head_ + 1) % kPressureRingCapacity;
    if (pressure_ring_count_ < kPressureRingCapacity)
        ++pressure_ring_count_;
    ++pressure_event_count_;
}

void CardMemory::observe_sample_locked(const HeapSample& sample, uint64_t now, uint64_t sample_age_ns,
                                       bool usage_covers_allocs) const {
    const uint64_t cb = effective_card_bytes_locked();
    const uint64_t pf = pending_free_bytes_;
    const uint64_t res = reserved_bytes_;

    const bool new_peak_card = cb > peak_card_bytes_;
    if (new_peak_card)
        peak_card_bytes_ = cb;

    if (!sample.valid) {
        pressure_level_.store(0, std::memory_order_release);
        under_pressure_hint_.store(false, std::memory_order_release);
        return;
    }

    const uint64_t effective = std::max(sample.usage, cb);
    const uint64_t over_budget = effective > sample.budget ? effective - sample.budget : 0;
    const uint64_t not_res =
        not_resident_of(sample, cb, pf, usage_is_logical_.load(std::memory_order_acquire), usage_covers_allocs,
                        steer_evicted_locked());

    const bool new_peak_nr = not_res > peak_not_resident_bytes_;
    if (new_peak_nr)
        peak_not_resident_bytes_ = not_res;
    const bool new_peak_ob = over_budget > peak_over_budget_bytes_;
    if (new_peak_ob)
        peak_over_budget_bytes_ = over_budget;

    const uint64_t trig = std::min<uint64_t>(256ull << 20, sample.budget / 8);
    const uint64_t targ = std::min<uint64_t>(512ull << 20, sample.budget / 4);
    const uint64_t eff_with_res = effective <= UINT64_MAX - res ? effective + res : UINT64_MAX;
    const uint64_t avail = sample.budget > eff_with_res ? sample.budget - eff_with_res : 0;

    bool enter = false;
    bool exit = false;
    if (!in_pressure_) {
        if (effective > sample.budget || sample.budget - effective < trig || not_res > 0) {
            in_pressure_ = true;
            enter = true;
        }
    } else if (effective <= sample.budget && sample.budget - effective >= targ && not_res == 0) {
        in_pressure_ = false;
        exit = true;
    }

    const uint64_t crit_margin = std::min<uint64_t>(512ull << 20, sample.budget / 8);
    const uint64_t tight_margin = std::min<uint64_t>(3ull << 30, sample.budget / 4);
    const uint8_t level = (in_pressure_ || not_res > 0 || avail <= crit_margin) ? 2 : (avail <= tight_margin ? 1 : 0);
    pressure_level_.store(level, std::memory_order_release);
    under_pressure_hint_.store(in_pressure_ || not_res > 0 || avail < trig, std::memory_order_release);

    const bool budget_drop = last_budget_ > 0 && sample.budget + (32ull << 20) <= last_budget_;
    last_budget_ = sample.budget;

    if (!enter && !exit && !new_peak_nr && !new_peak_ob && !budget_drop && !(new_peak_card && in_pressure_))
        return;

    PressureSample ps{};
    ps.t_ns = now;
    ps.census_seq = census_seq_.load(std::memory_order_acquire);
    ps.heap_sample_age_ns = sample_age_ns;
    ps.heap_usage = sample.usage;
    ps.heap_budget = sample.budget;
    ps.card_bytes = cb;
    ps.pending_free_bytes = pf;
    ps.reserved_bytes = res;
    ps.not_resident_bytes = not_res;
    ps.over_budget_bytes = over_budget;
    ps.device_bytes = device_bytes_;
    ps.all_bytes = bytes_;
    ps.slab_used_bytes = slab_used_bytes_.load(std::memory_order_relaxed);
    ps.slab_alloc_bytes = slab_alloc_bytes_.load(std::memory_order_relaxed);
    ps.slab_dedicated_bytes = slab_dedicated_bytes_.load(std::memory_order_relaxed);
    ps.streamed_slab_used_bytes = streamed_slab_used_bytes_.load(std::memory_order_relaxed);
    ps.streamed_slab_alloc_bytes = streamed_slab_alloc_bytes_.load(std::memory_order_relaxed);
    if (new_peak_nr) {
        peak_not_resident_snapshot_ = ps;
        peak_not_resident_snapshot_.event = PressureEvent::NewPeakNotResident;
        has_peak_not_resident_snapshot_ = true;
        peak_not_resident_gen_.fetch_add(1, std::memory_order_release);
    }
    if (new_peak_ob) {
        peak_over_budget_snapshot_ = ps;
        peak_over_budget_snapshot_.event = PressureEvent::NewPeakOverBudget;
        has_peak_over_budget_snapshot_ = true;
        peak_over_budget_gen_.fetch_add(1, std::memory_order_release);
    }
    if (new_peak_nr)
        ps.event = PressureEvent::NewPeakNotResident;
    else if (new_peak_ob)
        ps.event = PressureEvent::NewPeakOverBudget;
    else if (enter)
        ps.event = PressureEvent::EnterPressure;
    else if (exit)
        ps.event = PressureEvent::ExitPressure;
    else if (budget_drop)
        ps.event = PressureEvent::BudgetDrop;
    else
        ps.event = PressureEvent::NewPeakCardBytes;
    push_pressure_sample_locked(ps);
}

CardMemory::~CardMemory() {
    stop_async_free();
}

void CardMemory::init(VkPhysicalDevice physical_device, VkDevice device, bool priority, bool budget) {
    phys_ = physical_device;
    device_ = device;
    owner_pid_ = os::process_id();
    priority_ = priority;
    budget_ = budget;
    init_ns_ = now_ns();
    vkGetPhysicalDeviceMemoryProperties(phys_, &props_);
    VkPhysicalDeviceProperties dev_props{};
    vkGetPhysicalDeviceProperties(phys_, &dev_props);
    nvidia_ = (dev_props.vendorID == 0x10DEu);
    VkPhysicalDeviceIDProperties id_props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id_props};
    vkGetPhysicalDeviceProperties2(phys_, &props2);
    device_usage_is_logical_ = id_props.deviceLUIDValid == VK_TRUE;
    usage_is_logical_.store(device_usage_is_logical_, std::memory_order_release);
    uint64_t largest = 0;
    for (uint32_t i = 0; i < props_.memoryHeapCount; ++i)
        if ((props_.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && props_.memoryHeaps[i].size > largest) {
            largest = props_.memoryHeaps[i].size;
            device_heap_ = i;
        }
    device_heap_size_ = largest;
    init_amdgpu_sampler(dev_props.vendorID);
    get_host_ptr_props_ = device_ != VK_NULL_HANDLE
                              ? reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
                                    vkGetDeviceProcAddr(device_, "vkGetMemoryHostPointerPropertiesEXT"))
                              : nullptr;
    set_memory_priority_ = (priority_ && device_ != VK_NULL_HANDLE)
                               ? reinterpret_cast<PFN_vkSetDeviceMemoryPriorityEXT>(
                                     vkGetDeviceProcAddr(device_, "vkSetDeviceMemoryPriorityEXT"))
                               : nullptr;
    if (budget_ && device_heap_ != UINT32_MAX) {
        uint64_t seq_before = 0;
        uint64_t free_done_before = 0;
        {
            host::os::CheckedLockGuard lk(mu_);
            seq_before = alloc_seq_;
            free_done_before = contiguous_free_completed_locked();
        }
        (void)refresh_driver_heap_unlocked(seq_before, free_done_before, /*from_worker=*/false, /*count_query=*/false);
    }
}

void CardMemory::init_amdgpu_sampler(uint32_t vendor_id) {
#if defined(__linux__)
    if (vendor_id != 0x1002u || amd_)
        return;
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(phys_, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> exts(n);
    vkEnumerateDeviceExtensionProperties(phys_, nullptr, &n, exts.data());
    const bool has_pci = std::any_of(exts.begin(), exts.begin() + n, [](const VkExtensionProperties& e) {
        return std::strcmp(e.extensionName, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME) == 0;
    });
    if (!has_pci) {
        std::fprintf(stderr, "[gfx] amdgpu sampler: off (no VK_EXT_pci_bus_info to find the card)\n");
        return;
    }
    VkPhysicalDevicePCIBusInfoPropertiesEXT pci{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &pci};
    vkGetPhysicalDeviceProperties2(phys_, &p2);
    const std::string pdev = amdgpu::pci_address(pci.pciDomain, pci.pciBus, pci.pciDevice, pci.pciFunction);
    auto s = std::make_unique<amdgpu::Sampler>();
    if (!s->open(pdev)) {
        std::fprintf(stderr, "[gfx] amdgpu sampler: off (no amdgpu card at %s in /sys/class/drm)\n", pdev.c_str());
        return;
    }
    std::fprintf(stderr, "[gfx] amdgpu sampler: card %s (%s), eviction from DRM fdinfo, VRAM and GTT from sysfs\n",
                 pdev.c_str(), s->device_dir().c_str());
    amd_ = std::move(s);
#else
    (void)vendor_id;
#endif
}

void CardMemory::sample_amdgpu_unlocked() const {
    if (!amd_)
        return;
    const amdgpu::Sample s = amd_->sample(now_ns());
    host::os::CheckedLockGuard lk(mu_);
    cached_amd_ = s;
}

void CardMemory::start_async_free() {
    // Seed cached_ before starting the worker if it is currently empty (e.g. after test probe teardown) so the very
    // first caller-thread pressure_state() / try_reserve_optional() never sees an uninitialized cache.
    if (budget_ && device_heap_ != UINT32_MAX && phys_ != VK_NULL_HANDLE &&
        !has_heap_probe_.load(std::memory_order_acquire)) {
        bool need_seed = false;
        uint64_t seq_before = 0;
        uint64_t free_done_before = 0;
        {
            host::os::CheckedLockGuard mlk(mu_);
            need_seed = !probe_ && !cached_ns_;
            seq_before = alloc_seq_;
            free_done_before = contiguous_free_completed_locked();
        }
        if (need_seed)
            (void)refresh_driver_heap_unlocked(seq_before, free_done_before, /*from_worker=*/false,
                                               /*count_query=*/false);
    }
    ensure_atfork_registered();
    host::os::CheckedLockGuard afk(g_atfork_mu);
    host::os::CheckedLockGuard lk(free_mu_);
    const uint32_t me = os::process_id();
    if (free_running_ && free_pid_.load(std::memory_order_relaxed) == me)
        return;
    free_stop_ = false;
    free_thread_ = {};
    auto entry = +[](void* arg) { static_cast<CardMemory*>(arg)->free_worker_loop(); };
    if (os::start_joinable_thread(free_thread_, entry, this) != 0) {
        free_running_ = false;
        free_pid_.store(0, std::memory_order_release);
        return;
    }
    free_running_ = true;
    free_pid_.store(me, std::memory_order_release);
    if (std::find(g_atfork_cards.begin(), g_atfork_cards.end(), this) == g_atfork_cards.end())
        g_atfork_cards.push_back(this);
}

void CardMemory::stop_async_free() {
    if (free_pid_.load(std::memory_order_acquire) != os::process_id())
        return; // forked child: parent owns the worker thread and free_mu_ state
    os::JoinableThread worker;
    {
        host::os::CheckedLockGuard lk(free_mu_);
        free_stop_ = true;
        if (free_running_)
            worker = free_thread_;
        free_running_ = false;
        free_thread_ = {};
        free_pid_.store(0, std::memory_order_release);
        free_cv_.notify_all();
    }
    os::join_thread(worker);
    {
        host::os::CheckedLockGuard afk(g_atfork_mu);
        g_atfork_cards.erase(std::remove(g_atfork_cards.begin(), g_atfork_cards.end(), this), g_atfork_cards.end());
    }
    std::vector<PendingFree> leftover;
    {
        host::os::CheckedLockGuard lk(free_mu_);
        leftover.swap(free_queue_);
        free_inflight_ = false;
        free_done_cv_.notify_all();
    }
    for (PendingFree& p : leftover) {
        if (p.buffer)
            vkDestroyBuffer(device_, p.buffer, nullptr);
        if (p.memory)
            free_driver_memory(p.memory, p.device_local);
        if (p.card && p.bytes) {
            const uint64_t now = now_ns();
            host::os::CheckedLockGuard mlk(mu_);
            complete_device_free_locked(p.free_id, p.cls, p.bytes, /*was_async_pending=*/true, now);
        }
        if (p.on_freed)
            p.on_freed();
    }
}

void CardMemory::atfork_prepare() {
    host::os::CheckedUniqueLock lk(free_mu_);
    if (free_running_) {
        lk.wait(free_done_cv_, [&]() HOST_REQUIRES(free_mu_) {
            return (free_queue_.empty() && !free_inflight_) || (!free_running_ && !free_inflight_);
        });
    }
    driver_alloc_mu_.lock();
    mu_.lock();
    lk.native().release(); // keep free_mu_ locked across fork()
}

void CardMemory::atfork_parent() {
    mu_.unlock();
    driver_alloc_mu_.unlock();
    free_mu_.unlock();
}

void CardMemory::atfork_child() {
    // VM-09: managed via a plain os::JoinableThread (never a joinable std::thread) so destruction in a forked child
    // never calls std::terminate().
    free_running_ = false;
    free_inflight_ = false;
    free_thread_ = {};
    free_pid_.store(0, std::memory_order_relaxed);
    mu_.unlock();
    driver_alloc_mu_.unlock();
    free_mu_.unlock();
}

void CardMemory::flush_async_frees() {
    if (free_pid_.load(std::memory_order_acquire) != os::process_id())
        return;
    host::os::CheckedUniqueLock lk(free_mu_);
    if (!free_running_)
        return;
    lk.wait(free_done_cv_,
            [&]() HOST_REQUIRES(free_mu_) { return (free_queue_.empty() && !free_inflight_) || free_stop_; });
}

void CardMemory::free_driver_memory(VkDeviceMemory memory, bool device_local) {
    if (memory == VK_NULL_HANDLE)
        return;
    std::function<void(bool, bool)> hook;
    if (__builtin_expect(has_driver_alloc_hook_.load(std::memory_order_acquire), 0)) {
        host::os::CheckedLockGuard lk(mu_);
        hook = driver_alloc_hook_for_test_;
    }
    if (device_local) {
        host::os::CheckedLockGuard dlk(driver_alloc_mu_);
        if (hook)
            hook(true, true);
        vkFreeMemory(device_, memory, nullptr);
    } else {
        if (hook)
            hook(true, false);
        vkFreeMemory(device_, memory, nullptr);
    }
}

namespace {
thread_local const CardMemory* tl_free_worker_card = nullptr;
} // namespace

bool CardMemory::on_free_worker() const noexcept {
    return tl_free_worker_card == this;
}

uint64_t CardMemory::now_ns() const noexcept {
    const uint64_t t = clock_for_test_.load(std::memory_order_acquire);
    return t ? t : os::mono_ns();
}

void CardMemory::free_worker_loop() {
    tl_free_worker_card = this;
    struct WorkerGuard {
        ~WorkerGuard() { tl_free_worker_card = nullptr; }
    } worker_guard;
    host::os::CheckedUniqueLock lk(free_mu_);
    free_tid_ = os::thread_id();
    std::vector<PendingFree> batch;
    for (;;) {
        lk.wait_for(free_cv_, std::chrono::milliseconds(50),
                    [&]() HOST_REQUIRES(free_mu_) { return free_stop_ || !free_queue_.empty(); });
        const bool has_work = !free_queue_.empty();
        if (has_work) {
            batch.swap(free_queue_);
            free_inflight_ = true;
        }
        if (!has_work && free_stop_)
            break;
        std::function<void()> hook = has_work ? async_free_hook_for_test_ : std::function<void()>{};
        lk.unlock();
        if (has_work) {
            if (hook)
                hook();
            for (PendingFree& p : batch) {
                if (p.buffer)
                    vkDestroyBuffer(device_, p.buffer, nullptr);
                if (p.memory)
                    free_driver_memory(p.memory, p.device_local);
                if (p.card && p.bytes) {
                    const uint64_t now = now_ns();
                    host::os::CheckedLockGuard mlk(mu_);
                    complete_device_free_locked(p.free_id, p.cls, p.bytes, /*was_async_pending=*/true, now);
                }
                if (p.on_freed)
                    p.on_freed();
                async_frees_.fetch_add(1, std::memory_order_relaxed);
            }
            batch.clear();
            heap_dirty_.store(true, std::memory_order_release);
            // VM-07: Mark the free batch complete and wake flush_async_frees() immediately, BEFORE running any
            // background budget probe so a slow vkGetPhysicalDeviceMemoryProperties2 never delays callers.
            lk.lock();
            free_inflight_ = false;
            if (free_queue_.empty())
                free_done_cv_.notify_all();
            if (free_stop_)
                continue;
            if (!free_queue_.empty()) {
                // Avoid starving the background budget probe under continuous free traffic: force a refresh once the
                // sample exceeds 250 ms age.
                bool sample_expired = false;
                if (budget_ && device_heap_ != UINT32_MAX) {
                    host::os::CheckedLockGuard mlk(mu_);
                    const uint64_t now = now_ns();
                    sample_expired = !probe_ && (!cached_ns_ || now < cached_ns_ || now - cached_ns_ >= 250'000'000ull);
                }
                if (!sample_expired)
                    continue;
            }
            lk.unlock();
        }
        // Keep the live device-heap budget sample fresh off the submit thread (never stall under GpuMemory::mu).
        if (budget_ && device_heap_ != UINT32_MAX) {
            bool do_probe = false;
            uint64_t seq_before = 0;
            uint64_t free_done_before = 0;
            {
                host::os::CheckedLockGuard mlk(mu_);
                const uint64_t now = now_ns();
                seq_before = alloc_seq_;
                free_done_before = contiguous_free_completed_locked();
                do_probe = !probe_ && (heap_dirty_.exchange(false, std::memory_order_acq_rel) || !cached_ns_ ||
                                       now < cached_ns_ || now - cached_ns_ >= 100'000'000ull);
            }
            if (do_probe)
                (void)refresh_driver_heap_unlocked(seq_before, free_done_before, /*from_worker=*/true);
        }
        lk.lock();
    }
}

double CardMemory::free_worker_cpu_ms() const {
    if (free_pid_.load(std::memory_order_acquire) != os::process_id())
        return 0.0;
    host::os::CheckedLockGuard lk(free_mu_);
    if (!free_running_ || free_tid_ == 0)
        return 0.0;
    bool ok = false;
    const uint64_t ns = os::thread_cpu_ns_of(free_tid_, &ok);
    return ok ? static_cast<double>(ns) / 1e6 : 0.0;
}

void CardMemory::set_async_free_hook_for_test(std::function<void()> hook) {
    host::os::CheckedLockGuard lk(free_mu_);
    async_free_hook_for_test_ = std::move(hook);
}

void CardMemory::set_driver_alloc_hook_for_test(std::function<void(bool is_free, bool device_local)> hook) {
    host::os::CheckedLockGuard lk(mu_);
    driver_alloc_hook_for_test_ = std::move(hook);
    has_driver_alloc_hook_.store(static_cast<bool>(driver_alloc_hook_for_test_), std::memory_order_release);
}

void CardMemory::set_alloc_fail_hook_for_test(std::function<bool(MemClass, uint64_t)> hook) {
    host::os::CheckedLockGuard lk(mu_);
    alloc_fail_hook_for_test_ = std::move(hook);
    has_alloc_fail_hook_.store(static_cast<bool>(alloc_fail_hook_for_test_), std::memory_order_release);
}

void CardMemory::set_card_bytes_offset_for_test(uint64_t extra_card_bytes) {
    host::os::CheckedLockGuard lk(mu_);
    synthetic_card_offset_ = extra_card_bytes;
}

void CardMemory::reset_pressure_telemetry_for_test() {
    host::os::CheckedLockGuard lk(mu_);
    peak_card_bytes_ = effective_card_bytes_locked();
    peak_not_resident_bytes_ = 0;
    peak_over_budget_bytes_ = 0;
    peak_reserved_bytes_ = reserved_bytes_;
    in_pressure_ = false;
    last_budget_ = 0;
    pressure_ring_head_ = 0;
    pressure_ring_count_ = 0;
    pressure_event_count_ = 0;
    has_peak_not_resident_snapshot_ = false;
    peak_not_resident_snapshot_ = {};
    has_peak_over_budget_snapshot_ = false;
    peak_over_budget_snapshot_ = {};
    peak_not_resident_gen_.store(0, std::memory_order_release);
    peak_over_budget_gen_.store(0, std::memory_order_release);
    pressure_level_.store(0, std::memory_order_release);
    under_pressure_hint_.store(false, std::memory_order_release);
}

CardMemory::Untracked CardMemory::untrack_locked(VkDeviceMemory memory) {
    auto it = live_.find(memory);
    if (it != live_.end()) {
        const Entry e = it->second;
        live_.erase(it);
        bytes_[size_t(e.cls)] -= e.bytes;
        --count_[size_t(e.cls)];
        if (e.card) {
            device_bytes_[size_t(e.cls)] -= e.bytes;
            card_bytes_ -= e.bytes;
        }
        heap_dirty_.store(true, std::memory_order_release);
        return {e.device_local, e.card, e.bytes, e.cls};
    } else {
        DIAG(mem_invariant_violation, "inv=card_ledger_unknown_free va=0x0 f=0 detail=untracked_device_memory");
        return {true, false, 0, MemClass::Internal}; // fail safe: serialize unknown handle frees
    }
}

bool CardMemory::free_worker_active() const noexcept {
    const uint32_t p = free_pid_.load(std::memory_order_acquire);
    return p != 0 && p == os::process_id();
}

uint64_t CardMemory::begin_device_free_locked(MemClass cls, uint64_t bytes, bool async_pending) {
    if (async_pending) {
        pending_free_bytes_ += bytes;
        pending_free_device_bytes_[size_t(cls)] += bytes;
    }
    const uint64_t id = ++free_enqueued_seq_;
    inflight_free_ids_.push_back(id); // monotonic enqueue order keeps inflight_free_ids_ strictly sorted
    return id;
}

void CardMemory::complete_device_free_locked(uint64_t free_id, MemClass cls, uint64_t bytes, bool was_async_pending,
                                             uint64_t now) {
    if (was_async_pending) {
        pending_free_bytes_ -= bytes;
        pending_free_device_bytes_[size_t(cls)] -= bytes;
    }
    if (free_id) {
        auto it = std::lower_bound(inflight_free_ids_.begin(), inflight_free_ids_.end(), free_id);
        if (it != inflight_free_ids_.end() && *it == free_id)
            inflight_free_ids_.erase(it);
        if (budget_ && free_id > cached_free_completed_seq_) {
            if (unprobed_frees_.size() >= 4096u) {
                const uint64_t done_seq = cached_free_completed_seq_;
                std::erase_if(unprobed_frees_,
                              [done_seq](const UnprobedFree& u) noexcept { return u.free_id <= done_seq; });
            }
            unprobed_frees_.push_back({free_id, cls, bytes});
        }
    }
    if (!probe_ && cached_.valid)
        observe_sample_locked(cached_, now, now >= cached_ns_ ? now - cached_ns_ : 0, cached_alloc_seq_ == alloc_seq_);
}

uint64_t CardMemory::contiguous_free_completed_locked() const noexcept {
    return inflight_free_ids_.empty() ? free_enqueued_seq_ : (inflight_free_ids_.front() - 1ull);
}

bool CardMemory::try_get_cached_heap_locked(HeapSample& out, uint64_t& seq_before, uint64_t& free_done_before,
                                            bool& need_probe) const {
    if (__builtin_expect(static_cast<bool>(probe_), 0)) {
        free_done_before = contiguous_free_completed_locked();
        need_probe = true;
        return false;
    }
    need_probe = false;
    if (!budget_ || device_heap_ == UINT32_MAX) {
        out = {};
        return true;
    }
    // When the async free worker is active, it refreshes cached_ in the background every <= 50-100 ms: caller
    // threads (renderThread_Entry, submit worker) NEVER issue synchronous vkGetPhysicalDeviceMemoryProperties2.
    if (free_worker_active()) {
        if (!cached_ns_) {
            heap_dirty_.store(true, std::memory_order_release);
            free_cv_.notify_one();
        }
        out = cached_;
        return true;
    }
    const uint64_t now = now_ns();
    if (cached_ns_ && now >= cached_ns_ && now - cached_ns_ < 100'000'000ull) {
        out = cached_;
        return true;
    }
    seq_before = alloc_seq_;
    free_done_before = contiguous_free_completed_locked();
    return false;
}

CardMemory::HeapSample CardMemory::refresh_driver_heap_unlocked(uint64_t seq_before, uint64_t free_done_before,
                                                                bool from_worker, bool count_query) const {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT bud{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &bud};
    vkGetPhysicalDeviceMemoryProperties2(phys_, &mp2);
    if (count_query) {
        if (from_worker)
            bg_budget_queries_.fetch_add(1, std::memory_order_release);
        else
            sync_budget_queries_.fetch_add(1, std::memory_order_release);
    }
    sample_amdgpu_unlocked();
    const uint64_t now = now_ns();
    const HeapSample sample =
        driver_sample(bud.heapUsage[device_heap_], bud.heapBudget[device_heap_], driver_reserve_cap());
    // the card's memory every 30 s (the driver's view of every user of the heap beside our own count),
    // so a long session that ends with the card full shows what grew.
    {
        static std::atomic<uint64_t> last_log_ns{0};
        uint64_t prev = last_log_ns.load(std::memory_order_relaxed);
        if (now - prev >= 30'000'000'000ull && last_log_ns.compare_exchange_strong(prev, now, std::memory_order_relaxed)) {
            uint64_t ours = 0;
            {
                host::os::CheckedLockGuard lk(mu_);
                ours = card_bytes_;
            }
            std::fprintf(stderr,
                         "[gfx] card memory: driver usage %.0f MiB of budget %.0f MiB (heap %.0f MiB); vkx's own %.0f MiB; "
                         "kept free for the driver %.0f MiB\n",
                         double(sample.usage) / 1048576.0, double(sample.raw_budget()) / 1048576.0,
                         double(device_heap_size_) / 1048576.0, double(ours) / 1048576.0,
                         double(sample.raw_budget() - sample.budget) / 1048576.0);
        }
    }
    host::os::CheckedLockGuard lk(mu_);
    if (!probe_) {
        cached_ = sample;
        cached_ns_ = now;
        cached_alloc_seq_ = seq_before;
        cached_free_completed_seq_ = std::max(cached_free_completed_seq_, free_done_before);
        if (!unprobed_frees_.empty()) {
            const uint64_t done_seq = cached_free_completed_seq_;
            std::erase_if(unprobed_frees_,
                          [done_seq](const UnprobedFree& u) noexcept { return u.free_id <= done_seq; });
        }
        observe_sample_locked(cached_, now, 0, cached_alloc_seq_ == alloc_seq_);
    }
    return sample;
}

CardMemory::PressureState CardMemory::compute_pressure_state_locked(const HeapSample& h,
                                                                    bool usage_covers) const noexcept {
    PressureState ps{};
    if (!h.valid)
        return ps;
    const uint64_t cb = effective_card_bytes_locked();
    const uint64_t pf = pending_free_bytes_;
    const uint64_t res = reserved_bytes_;
    const uint64_t effective = std::max(h.usage, cb);
    const uint64_t eff_with_res = effective <= UINT64_MAX - res ? effective + res : UINT64_MAX;
    const uint64_t not_res =
        not_resident_of(h, cb, pf, usage_is_logical_.load(std::memory_order_acquire), usage_covers,
                        steer_evicted_locked());
    const uint64_t trig = std::min<uint64_t>(256ull << 20, h.budget / 8);
    const uint64_t targ = std::min<uint64_t>(512ull << 20, h.budget / 4);
    ps.valid = true;
    ps.budget = h.budget;
    ps.effective_usage = eff_with_res;
    ps.available_bytes = h.budget > eff_with_res ? h.budget - eff_with_res : 0;
    ps.under_pressure = in_pressure_ || not_res > 0 || eff_with_res > h.budget || h.budget - eff_with_res < trig;
    ps.near_pressure = ps.under_pressure || h.budget - eff_with_res < targ;
    return ps;
}

bool CardMemory::crosses_driver_reserve(uint32_t memory_type, uint64_t bytes) const {
    if (!is_device_heap_type(memory_type))
        return false;
    const HeapSample h = device_heap();
    if (!h.valid || h.raw_budget() == h.budget)
        return false;
    host::os::CheckedLockGuard lk(mu_);
    return driver_reserve_crossed(h, std::max(h.usage, effective_card_bytes_locked()), reserved_bytes_, bytes);
}

CardMemory::OptionalReservation CardMemory::try_reserve_optional(uint32_t memory_type, uint64_t proposed_bytes,
                                                                 uint64_t headroom_bytes) {
    // Host-only allocations never draw from the device-local heap or its budget.
    if (!is_device_heap_type(memory_type))
        return OptionalReservation(this, 0);

    auto reserve_locked = [&](const HeapSample& h) HOST_REQUIRES(mu_) -> OptionalReservation {
        if (!h.valid) {
            reserved_bytes_ += proposed_bytes;
            peak_reserved_bytes_ = std::max(peak_reserved_bytes_, reserved_bytes_);
            return OptionalReservation(this, proposed_bytes);
        }

        const uint64_t eff_headroom = headroom_bytes == kDefaultOptionalHeadroom
                                          ? std::min<uint64_t>(256ull << 20, h.budget / 8)
                                          : headroom_bytes;
        // max(heapUsage, card_bytes) accounts pending_free_bytes at most once (heapUsage already includes unfreed
        // resident pending frees while card_bytes excludes them).
        const uint64_t base = std::max(h.usage, effective_card_bytes_locked());
        if (base > h.budget)
            return {};
        uint64_t rem = h.budget - base;
        if (reserved_bytes_ > rem)
            return {};
        rem -= reserved_bytes_;
        if (proposed_bytes > rem)
            return {};
        rem -= proposed_bytes;
        if (eff_headroom > rem)
            return {};

        reserved_bytes_ += proposed_bytes;
        peak_reserved_bytes_ = std::max(peak_reserved_bytes_, reserved_bytes_);
        return OptionalReservation(this, proposed_bytes);
    };

    {
        host::os::CheckedLockGuard lk(mu_);
        HeapSample h{};
        uint64_t seq_before = 0;
        uint64_t free_done_before = 0;
        bool need_probe = false;
        if (try_get_cached_heap_locked(h, seq_before, free_done_before, need_probe))
            return reserve_locked(h);
    }
    const HeapSample h = device_heap();
    host::os::CheckedLockGuard lk(mu_);
    return reserve_locked(h);
}

void CardMemory::report_alloc_failed(MemClass cls, const VkMemoryAllocateInfo& info, VkResult r,
                                     const char* why) const {
    uint64_t card_bytes = 0;
    {
        host::os::CheckedLockGuard lk(mu_);
        card_bytes = card_bytes_;
    }
    VkPhysicalDeviceMemoryBudgetPropertiesEXT bud{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &bud};
    vkGetPhysicalDeviceMemoryProperties2(phys_, &mp2);
    DIAG(gfx_vk_alloc_failed,
         "class=%s type=%u bytes=%" PRIu64 " vk_result=%d why=%s card_bytes=%" PRIu64 " heap_bytes=%" PRIu64
         " driver_usage=%" PRIu64 " driver_budget=%" PRIu64,
         mem_class_name(cls), info.memoryTypeIndex, uint64_t(info.allocationSize), int(r), why, card_bytes,
         device_heap_size_, uint64_t(bud.heapUsage[device_heap_]), uint64_t(bud.heapBudget[device_heap_]));
}

void CardMemory::assert_same_process(const char* op, MemClass cls, uint64_t bytes) const {
    if (__builtin_expect(owner_pid_ == 0, 0))
        return;
    const uint32_t cur = os::process_id();
    if (__builtin_expect(cur != owner_pid_, 0)) {
        DIAG_ALWAYS(gfx_forked_child_vk,
                    "op=%s child_pid=%u owner_pid=%u class=%s bytes=%" PRIu64
                    " text=\"allocate/close in the parent before fork()/run_child()\"",
                    op ? op : "unknown", cur, owner_pid_, mem_class_name(cls), bytes);
        std::fflush(stdout);
        std::fflush(stderr);
        std::abort();
    }
}

VkResult CardMemory::allocate_impl(MemClass cls, const VkMemoryAllocateInfo& info, OptionalReservation* res,
                                   VkDeviceMemory* out, bool zero_init, bool (*cancel_before_alloc)(void*),
                                   void* cancel_ctx) {
    assert_same_process("CardMemory::allocate", cls, uint64_t(info.allocationSize));
    const bool card = is_device_heap_type(info.memoryTypeIndex);
    const bool device_local =
        info.memoryTypeIndex < props_.memoryTypeCount &&
        (props_.memoryTypes[info.memoryTypeIndex].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    // NVIDIA silently falls back to sysmem when a single device-local allocation approaches/exceeds heap size.
    // Enforce the 7/8 single-allocation ceiling before calling vkAllocateMemory so callers fail cleanly.
    if (nvidia_ && card && device_heap_size_ > 0 && info.allocationSize > (device_heap_size_ * 7ull) / 8ull) {
        if (res)
            res->release();
        report_alloc_failed(cls, info, VK_ERROR_OUT_OF_DEVICE_MEMORY, "single_alloc_ceiling");
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    VkMemoryAllocateInfo ai = info;
    VkMemoryPriorityAllocateInfoEXT prio{VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT};
    if (priority_ && device_local && cls != MemClass::SysMem &&
        !chained(info.pNext, VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT)) {
        prio.priority = mem_class_priority(cls);
        prio.pNext = ai.pNext;
        ai.pNext = &prio;
    }
    VkMemoryAllocateFlagsInfo zero_flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    if (zero_init && zero_init_memory_ && cls != MemClass::SysMem &&
        !chained(ai.pNext, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO)) {
        zero_flags.flags = VK_MEMORY_ALLOCATE_ZERO_INITIALIZE_BIT_EXT;
        zero_flags.pNext = ai.pNext;
        ai.pNext = &zero_flags;
    }
    std::function<void(bool, bool)> hook;
    std::function<bool(MemClass, uint64_t)> fail_hook;
    if (__builtin_expect(has_driver_alloc_hook_.load(std::memory_order_acquire) ||
                             has_alloc_fail_hook_.load(std::memory_order_acquire),
                         0)) {
        host::os::CheckedLockGuard lk(mu_);
        hook = driver_alloc_hook_for_test_;
        fail_hook = alloc_fail_hook_for_test_;
    }
    VkResult r = VK_SUCCESS;
    bool cancelled = false;
    if (device_local) {
        host::os::CheckedLockGuard dlk(driver_alloc_mu_);
        if (cancel_before_alloc && cancel_before_alloc(cancel_ctx)) {
            cancelled = true;
            r = VK_NOT_READY;
        } else {
            if (hook)
                hook(false, true);
            if (cancel_before_alloc && cancel_before_alloc(cancel_ctx)) {
                cancelled = true;
                r = VK_NOT_READY;
            } else if (fail_hook && fail_hook(cls, ai.allocationSize)) {
                r = VK_ERROR_OUT_OF_DEVICE_MEMORY;
            } else {
                r = vkAllocateMemory(device_, &ai, nullptr, out);
            }
        }
    } else {
        if (cancel_before_alloc && cancel_before_alloc(cancel_ctx)) {
            cancelled = true;
            r = VK_NOT_READY;
        } else {
            if (hook)
                hook(false, false);
            if (cancel_before_alloc && cancel_before_alloc(cancel_ctx)) {
                cancelled = true;
                r = VK_NOT_READY;
            } else if (fail_hook && fail_hook(cls, ai.allocationSize)) {
                r = VK_ERROR_OUT_OF_DEVICE_MEMORY;
            } else {
                r = vkAllocateMemory(device_, &ai, nullptr, out);
            }
        }
    }
    if (r != VK_SUCCESS) {
        if (res)
            res->release();
        // import_host reports refused host-pointer imports itself, with the committed state of the range.
        if (!cancelled && !chained(info.pNext, VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT))
            report_alloc_failed(cls, info, r, "driver");
        return r;
    }
    const uint64_t now = now_ns();
    host::os::CheckedLockGuard lk(mu_);
    live_.emplace(*out, Entry{cls, ai.allocationSize, card, device_local});
    bytes_[size_t(cls)] += ai.allocationSize;
    ++count_[size_t(cls)];
    if (card) {
        device_bytes_[size_t(cls)] += ai.allocationSize;
        card_bytes_ += ai.allocationSize;
        ++alloc_seq_;
    }
    if (res && res->card_ == this) {
        if (res->bytes_)
            reserved_bytes_ = reserved_bytes_ >= res->bytes_ ? reserved_bytes_ - res->bytes_ : 0;
        res->card_ = nullptr;
        res->bytes_ = 0;
    }
    heap_dirty_.store(true, std::memory_order_release);
    if (card) {
        if (!probe_ && cached_.valid) {
            observe_sample_locked(cached_, now, now >= cached_ns_ ? now - cached_ns_ : 0, false);
        } else {
            const uint64_t cb = effective_card_bytes_locked();
            if (cb > peak_card_bytes_)
                peak_card_bytes_ = cb;
        }
    }
    return r;
}

namespace {

// Whether every page of [va, va + bytes) is committed (or a mapped view) and read-write now. Failure path only: on
// Linux each region is a read of /proc/self/maps.
bool committed_read_write(uint64_t va, uint64_t bytes) {
    for (uint64_t a = va, end = va + bytes; a < end;) {
        const os::VmRegion r = os::query(a);
        if ((r.state != os::VmState::committed && r.state != os::VmState::mapped) ||
            (r.access != os::Access::read_write && r.access != os::Access::read_write_execute) || !r.size ||
            r.base + r.size <= a)
            return false;
        a = r.base + r.size;
    }
    return true;
}

} // namespace

VkResult CardMemory::import_host(const HostImport& in, VkDeviceMemory* out, uint32_t* out_type) {
    assert_same_process("CardMemory::import_host", MemClass::SysMem, in.bytes);
    *out = VK_NULL_HANDLE;
    const uint64_t va = reinterpret_cast<uint64_t>(in.host);
    auto refused = [&](const char* step, VkResult r, uint32_t type) {
        if (in.trial)
            return r;
        DIAG(gfx_host_import_refused,
             "site=%s step=%s vk_result=%d type=%u va=%#" PRIx64 " bytes=%" PRIu64
             " committed_rw=%d imported_types=%#x",
             in.site, step, int(r), type, va, in.bytes, int(committed_read_write(va, in.bytes)),
             imported_types_.load(std::memory_order_relaxed));
        if (type < 32 && (imported_types_.load(std::memory_order_relaxed) & (1u << type)) &&
            !import_poison_reported_.exchange(true, std::memory_order_relaxed))
            DIAG(gfx_host_import_poisoned, "site=%s type=%u vk_result=%d va=%#" PRIx64 " bytes=%" PRIu64, in.site, type,
                 int(r), va, in.bytes);
        return r;
    };
    if (!get_host_ptr_props_)
        return refused("no_extension", VK_ERROR_EXTENSION_NOT_PRESENT, UINT32_MAX);
    VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    if (const VkResult r =
            get_host_ptr_props_(device_, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, in.host, &hp);
        r != VK_SUCCESS)
        return refused("pointer_properties", r, UINT32_MAX);
    const uint32_t allowed = hp.memoryTypeBits & in.type_bits;
    auto pick = [&](VkMemoryPropertyFlags want) -> uint32_t {
        for (uint32_t i = 0; i < props_.memoryTypeCount; ++i)
            if ((allowed & (1u << i)) && (props_.memoryTypes[i].propertyFlags & want) == want)
                return i;
        return UINT32_MAX;
    };
    constexpr VkMemoryPropertyFlags kCoherent =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t type = in.preferred_type < 32 && (allowed & (1u << in.preferred_type)) ? in.preferred_type : UINT32_MAX;
    if (type == UINT32_MAX)
        type = pick(kCoherent | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (type == UINT32_MAX)
        type = pick(kCoherent);
    if (type == UINT32_MAX)
        return refused("no_memory_type", VK_ERROR_FEATURE_NOT_PRESENT, UINT32_MAX);
    VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    imp.pHostPointer = in.host;
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, &imp};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
    ai.allocationSize = in.bytes;
    ai.memoryTypeIndex = type;
    if (const VkResult r = allocate(MemClass::SysMem, ai, out); r != VK_SUCCESS) {
        *out = VK_NULL_HANDLE;
        return refused("import", r, type);
    }
    imported_types_.fetch_or(1u << type, std::memory_order_relaxed);
    if (out_type)
        *out_type = type;
    return VK_SUCCESS;
}

VkResult CardMemory::allocate(MemClass cls, const VkMemoryAllocateInfo& info, VkDeviceMemory* out) {
    return allocate_impl(cls, info, nullptr, out, false);
}

VkResult CardMemory::allocate_zeroed(MemClass cls, const VkMemoryAllocateInfo& info, VkDeviceMemory* out) {
    return allocate_impl(cls, info, nullptr, out, true);
}

VkResult CardMemory::allocate_with_reservation(MemClass cls, const VkMemoryAllocateInfo& info, OptionalReservation& res,
                                               VkDeviceMemory* out, bool (*cancel_before_alloc)(void*),
                                               void* cancel_ctx) {
    return allocate_impl(cls, info, &res, out, false, cancel_before_alloc, cancel_ctx);
}

VkResult CardMemory::allocate_optional(MemClass cls, const VkMemoryAllocateInfo& info, VkDeviceMemory* out,
                                       uint64_t headroom_bytes) {
    OptionalReservation res = try_reserve_optional(info.memoryTypeIndex, info.allocationSize, headroom_bytes);
    if (!res)
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    return allocate_impl(cls, info, &res, out);
}

bool CardMemory::set_memory_priority(VkDeviceMemory memory, float priority) {
    if (!set_memory_priority_ || memory == VK_NULL_HANDLE)
        return false;
    const float clamped = std::clamp(priority, 0.0f, 1.0f);
    {
        // Lock order matches atfork_prepare() (driver_alloc_mu_ -> mu_). Validating `live_` while holding
        // driver_alloc_mu_ guarantees race-free safety against concurrent free()/free_async(): untrack_locked()
        // erases `memory` from `live_` before vkFreeMemory is queued/called, and vkFreeMemory for device-local
        // non-import handles serializes on driver_alloc_mu_. Rejecting non-device-local / Import entries prevents a
        // Vulkan UAF if a freed handle value is immediately reused by a host-visible allocation freed off
        // driver_alloc_mu_.
        host::os::CheckedLockGuard dlk(driver_alloc_mu_);
        {
            host::os::CheckedLockGuard lk(mu_);
            const auto it = live_.find(memory);
            if (it == live_.end() || !it->second.device_local || it->second.cls == MemClass::SysMem)
                return false;
        }
        set_memory_priority_(device_, memory, clamped);
    }
    priority_updates_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void CardMemory::free(VkDeviceMemory memory) {
    if (memory == VK_NULL_HANDLE)
        return;
    assert_same_process("CardMemory::free");
    Untracked u{};
    uint64_t free_id = 0;
    {
        const uint64_t now = now_ns();
        host::os::CheckedLockGuard lk(mu_);
        u = untrack_locked(memory);
        if (u.card && u.bytes)
            free_id = begin_device_free_locked(u.cls, u.bytes, /*async_pending=*/false);
        if (u.card && !probe_ && cached_.valid)
            observe_sample_locked(cached_, now, now >= cached_ns_ ? now - cached_ns_ : 0,
                                  cached_alloc_seq_ == alloc_seq_);
    }
    free_driver_memory(memory, u.device_local);
    if (u.card && u.bytes) {
        const uint64_t now = now_ns();
        host::os::CheckedLockGuard lk(mu_);
        complete_device_free_locked(free_id, u.cls, u.bytes, /*was_async_pending=*/false, now);
    }
}

void CardMemory::free_async(VkDeviceMemory memory, VkBuffer buffer, std::function<void()> on_freed) {
    if (memory == VK_NULL_HANDLE && buffer == VK_NULL_HANDLE && !on_freed)
        return;
    assert_same_process("CardMemory::free_async");
    Untracked u{false, false, 0, MemClass::Internal};
    uint64_t free_id = 0;
    if (memory != VK_NULL_HANDLE) {
        const uint64_t now = now_ns();
        host::os::CheckedLockGuard lk(mu_);
        u = untrack_locked(memory);
        if (u.card && u.bytes)
            free_id = begin_device_free_locked(u.cls, u.bytes, /*async_pending=*/true);
        if (u.card && !probe_ && cached_.valid)
            observe_sample_locked(cached_, now, now >= cached_ns_ ? now - cached_ns_ : 0,
                                  cached_alloc_seq_ == alloc_seq_);
    }
    if (free_pid_.load(std::memory_order_acquire) == os::process_id()) {
        host::os::CheckedLockGuard lk(free_mu_);
        if (free_running_ && !free_stop_) {
            free_queue_.push_back(
                {buffer, memory, u.device_local, u.card, u.bytes, std::move(on_freed), u.cls, free_id});
            free_cv_.notify_one();
            return;
        }
    }
    if (buffer)
        vkDestroyBuffer(device_, buffer, nullptr);
    if (memory)
        free_driver_memory(memory, u.device_local);
    if (u.card && u.bytes) {
        const uint64_t now = now_ns();
        host::os::CheckedLockGuard lk(mu_);
        complete_device_free_locked(free_id, u.cls, u.bytes, /*was_async_pending=*/true, now);
    }
    if (on_freed)
        on_freed();
}

CardMemory::HeapSample CardMemory::device_heap() const {
    std::function<std::pair<uint64_t, uint64_t>()> probe;
    uint64_t seq_before = 0;
    uint64_t free_done_before = 0;
    {
        host::os::CheckedLockGuard lk(mu_);
        HeapSample h{};
        bool need_probe = false;
        if (try_get_cached_heap_locked(h, seq_before, free_done_before, need_probe))
            return h;
        if (need_probe)
            probe = probe_;
    }
    if (probe) {
        sample_amdgpu_unlocked();
        const auto [usage, budget] = probe();
        const HeapSample s = driver_sample(usage, budget, driver_reserve_cap());
        const uint64_t now = now_ns();
        host::os::CheckedLockGuard lk(mu_);
        observe_sample_locked(s, now, 0, true);
        return s;
    }
    return refresh_driver_heap_unlocked(seq_before, free_done_before, /*from_worker=*/false);
}

CardMemory::PressureState CardMemory::pressure_state() const {
    {
        host::os::CheckedLockGuard lk(mu_);
        HeapSample h{};
        uint64_t seq_before = 0;
        uint64_t free_done_before = 0;
        bool need_probe = false;
        if (try_get_cached_heap_locked(h, seq_before, free_done_before, need_probe))
            return compute_pressure_state_locked(h, cached_alloc_seq_ == alloc_seq_);
    }
    const HeapSample h = device_heap();
    if (!h.valid)
        return {};
    host::os::CheckedLockGuard lk(mu_);
    return compute_pressure_state_locked(h, static_cast<bool>(probe_) || cached_alloc_seq_ == alloc_seq_);
}

uint64_t CardMemory::card_bytes() const {
    host::os::CheckedLockGuard lk(mu_);
    return effective_card_bytes_locked();
}

uint64_t CardMemory::pending_free_bytes() const {
    host::os::CheckedLockGuard lk(mu_);
    return pending_free_bytes_;
}

uint64_t CardMemory::free_enqueued_seq() const {
    host::os::CheckedLockGuard lk(mu_);
    return free_enqueued_seq_;
}

uint64_t CardMemory::reserved_bytes() const {
    host::os::CheckedLockGuard lk(mu_);
    return reserved_bytes_;
}

CardMemory::Ledger CardMemory::ledger() const {
    auto fill_locked = [&](const HeapSample& h, uint64_t now, bool from_probe, uint64_t probe_free_done)
                           HOST_REQUIRES(mu_) -> Ledger {
        const uint64_t age = (probe_ || !cached_ns_ || now < cached_ns_) ? 0 : (now - cached_ns_);
        const bool usage_covers = static_cast<bool>(probe_) || cached_alloc_seq_ == alloc_seq_;
        observe_sample_locked(h, now, age, usage_covers);
        Ledger l;
        l.bytes = bytes_;
        l.device_bytes = device_bytes_;
        l.pending_free_device_bytes = pending_free_device_bytes_;
        l.count = count_;
        l.card_bytes = effective_card_bytes_locked();
        l.pending_free_bytes = pending_free_bytes_;
        l.free_enqueued_seq = free_enqueued_seq_;
        const uint64_t covers = from_probe ? probe_free_done : cached_free_completed_seq_;
        l.heap_covers_free_seq = covers;
        if (from_probe && !unprobed_frees_.empty()) {
            std::erase_if(unprobed_frees_, [&](const UnprobedFree& u) noexcept { return u.free_id <= covers; });
        }
        for (const UnprobedFree& u : unprobed_frees_) {
            if (u.free_id > covers)
                l.freed_after_probe_device_bytes[size_t(u.cls)] += u.bytes;
        }
        l.reserved_bytes = reserved_bytes_;
        l.peak_card_bytes = peak_card_bytes_;
        l.peak_not_resident_bytes = peak_not_resident_bytes_;
        l.peak_over_budget_bytes = peak_over_budget_bytes_;
        l.peak_reserved_bytes = peak_reserved_bytes_;
        l.heap = h;
        l.usage_is_logical = usage_is_logical_.load(std::memory_order_acquire);
        l.amd = cached_amd_;
        l.amd_steer = amd_steer_.load(std::memory_order_acquire);
        return l;
    };
    bool need_probe = false;
    uint64_t free_done_before = 0;
    {
        host::os::CheckedLockGuard lk(mu_);
        HeapSample h{};
        uint64_t seq_before = 0;
        if (try_get_cached_heap_locked(h, seq_before, free_done_before, need_probe))
            return fill_locked(h, now_ns(), /*from_probe=*/false, 0);
    }
    const HeapSample h = device_heap();
    const uint64_t now = now_ns();
    host::os::CheckedLockGuard lk(mu_);
    return fill_locked(h, now, need_probe, free_done_before);
}

std::vector<CardMemory::PressureSample> CardMemory::pressure_history() const {
    host::os::CheckedLockGuard lk(mu_);
    std::vector<PressureSample> out;
    out.reserve(pressure_ring_count_);
    const size_t start = pressure_ring_count_ < kPressureRingCapacity ? 0 : pressure_ring_head_;
    for (size_t i = 0; i < pressure_ring_count_; ++i)
        out.push_back(pressure_ring_[(start + i) % kPressureRingCapacity]);
    return out;
}

uint64_t CardMemory::pressure_event_count() const {
    host::os::CheckedLockGuard lk(mu_);
    return pressure_event_count_;
}

std::optional<CardMemory::PressureSample> CardMemory::peak_not_resident_snapshot() const {
    host::os::CheckedLockGuard lk(mu_);
    if (!has_peak_not_resident_snapshot_)
        return std::nullopt;
    return peak_not_resident_snapshot_;
}

std::optional<CardMemory::PressureSample> CardMemory::peak_over_budget_snapshot() const {
    host::os::CheckedLockGuard lk(mu_);
    if (!has_peak_over_budget_snapshot_)
        return std::nullopt;
    return peak_over_budget_snapshot_;
}

void CardMemory::set_heap_probe_for_test(std::function<std::pair<uint64_t, uint64_t>()> probe, bool usage_is_logical) {
    bool reseed = false;
    uint64_t seq_before = 0;
    uint64_t free_done_before = 0;
    {
        host::os::CheckedLockGuard lk(mu_);
        probe_ = std::move(probe);
        usage_is_logical_.store(probe_ ? usage_is_logical : device_usage_is_logical_, std::memory_order_release);
        has_heap_probe_.store(static_cast<bool>(probe_), std::memory_order_release);
        cached_ = {};
        cached_ns_ = 0;
        in_pressure_ = false;
        pressure_level_.store(0, std::memory_order_release);
        heap_dirty_.store(true, std::memory_order_release);
        reseed = !probe_ && budget_ && device_heap_ != UINT32_MAX && phys_ != VK_NULL_HANDLE;
        seq_before = alloc_seq_;
        free_done_before = contiguous_free_completed_locked();
        unprobed_frees_.clear();
        cached_free_completed_seq_ = free_done_before;
    }
    if (reseed)
        (void)refresh_driver_heap_unlocked(seq_before, free_done_before, /*from_worker=*/false, /*count_query=*/false);
}

std::string format_ledger(const CardMemory::Ledger& l) {
    auto mib = [](uint64_t b) { return static_cast<unsigned long long>(b >> 20); };
    auto mib_f = [](uint64_t b) {
        if (b == 0)
            return 0.0;
        const double v = static_cast<double>(b) / static_cast<double>(1ull << 20);
        return v < 0.1 ? 0.1 : v;
    };
    std::string s = "card memory:";
    char buf[160];
    for (size_t c = 0; c < kMemClasses; ++c) {
        std::snprintf(buf, sizeof buf, " %s=%llu MiB (%llu)", mem_class_name(MemClass(c)), mib(l.bytes[c]),
                      static_cast<unsigned long long>(l.count[c]));
        s += buf;
    }
    std::snprintf(buf, sizeof buf, "; ours on the card %llu MiB", mib(l.card_bytes));
    s += buf;
    if (l.pending_free_bytes) {
        std::snprintf(buf, sizeof buf, " (pending free %llu MiB)", mib(l.pending_free_bytes));
        s += buf;
    }
    if (l.heap.valid) {
        std::snprintf(buf, sizeof buf,
                      ", driver usage %llu of budget %llu MiB, not resident at least %llu MiB, peak(card %.1f MiB, "
                      "over %.1f MiB, not_resident %.1f MiB)",
                      mib(l.heap.usage), mib(l.heap.budget), mib(l.not_resident()), mib_f(l.peak_card_bytes),
                      mib_f(l.peak_over_budget_bytes), mib_f(l.peak_not_resident_bytes));
        s += buf;
    }
    return s;
}

std::string format_pressure_snapshot(const char* label, const CardMemory::PressureSample& ps, uint64_t init_ns) {
    auto mib_u = [](uint64_t b) { return static_cast<unsigned long long>(b >> 20); };
    auto mib_f = [](uint64_t b) {
        if (b == 0)
            return 0.0;
        const double v = static_cast<double>(b) / static_cast<double>(1ull << 20);
        return v < 0.1 ? 0.1 : v;
    };
    const double t_s = (init_ns && ps.t_ns >= init_ns) ? static_cast<double>(ps.t_ns - init_ns) / 1e9
                                                       : static_cast<double>(ps.t_ns) / 1e9;
    const double age_ms = static_cast<double>(ps.heap_sample_age_ns) / 1e6;
    const uint64_t slab_slack = ps.slab_alloc_bytes > ps.slab_used_bytes ? ps.slab_alloc_bytes - ps.slab_used_bytes : 0;
    const uint64_t str_slack = ps.streamed_slab_alloc_bytes > ps.streamed_slab_used_bytes
                                   ? ps.streamed_slab_alloc_bytes - ps.streamed_slab_used_bytes
                                   : 0;
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "card memory %s: t=%s%.2fs age=%.1fms card=%.1f MiB usage=%.1f/%.1f MiB not_res=%.1f MiB "
                  "over=%.1f MiB pend=%.1f MiB | classes(dev): pages=%llu textures=%llu streamed=%llu targets=%llu "
                  "shared=%llu internal=%llu sysmem=%llu MiB | slabs: %.1f/%.1f MiB (slack=%.1f ded=%.1f, "
                  "streamed=%.1f/%.1f slack=%.1f MiB)",
                  label ? label : "peak", (init_ns && ps.t_ns >= init_ns) ? "+" : "", t_s, age_ms, mib_f(ps.card_bytes),
                  mib_f(ps.heap_usage), mib_f(ps.heap_budget), mib_f(ps.not_resident_bytes),
                  mib_f(ps.over_budget_bytes), mib_f(ps.pending_free_bytes),
                  mib_u(ps.device_bytes[size_t(MemClass::Pages)]), mib_u(ps.device_bytes[size_t(MemClass::Texture)]),
                  mib_u(ps.device_bytes[size_t(MemClass::Streamed)]), mib_u(ps.device_bytes[size_t(MemClass::Target)]),
                  mib_u(ps.device_bytes[size_t(MemClass::Shared)]), mib_u(ps.device_bytes[size_t(MemClass::Internal)]),
                  mib_u(ps.all_bytes[size_t(MemClass::SysMem)]), mib_f(ps.slab_used_bytes), mib_f(ps.slab_alloc_bytes),
                  mib_f(slab_slack), mib_f(ps.slab_dedicated_bytes), mib_f(ps.streamed_slab_used_bytes),
                  mib_f(ps.streamed_slab_alloc_bytes), mib_f(str_slack));
    return buf;
}

} // namespace host::gfx::memory
