#include "gfx/anr_fg.h"
#include "gfx/sdk_vulkan.h"
#include "../../sdk/radeon_fg/parameters.h"
#include <condition_variable>
#include <functional>
#include <cstring>
#include <thread>
#include <unordered_map>

namespace host::gfx {
namespace {
using radeon::Params;
#define MS __attribute__((ms_abi))
// MSVC reverses each overloaded virtual group (unlike the native NGX ABI).
// The map and all pointed-to image descriptors belong to the FG bundle.
struct Map {
    Params* values;
    template <class T> void set(const char* key, T v) { values->Set(key, v); }
    template <class T> uint32_t get(const char* key, T* v) { return values->Get(key, v); }
#define SET(T)                                                                                                         \
    virtual void MS put(const char* k, T v) { set(k, v); }
#define GET(T)                                                                                                         \
    virtual uint32_t MS read(const char* k, T* v) { return get(k, v); }
#define SLOTS(F)                                                                                                       \
    F(void*) F(ID3D12Resource*) F(ID3D11Resource*) F(int) F(unsigned) F(double) F(float) F(unsigned long long)
    SLOTS(SET)
    SLOTS(GET)
    virtual void MS reset() { values->Reset(); }
#undef SLOTS
#undef GET
#undef SET
};
struct Api {
    uint32_t(MS* init)(uint64_t, const char16_t*, VkInstance, VkPhysicalDevice, VkDevice, void*, void*, uint32_t, Map*);
    uint32_t(MS* populate)(Map*);
    uint32_t(MS* create)(VkDevice, VkCommandBuffer, unsigned, Map*, void**);
    uint32_t(MS* eval)(VkCommandBuffer, void*, Map*, void*);
    uint32_t(MS* release)(void*);
    uint32_t(MS* shutdown)(VkDevice);
};
#undef MS

// One synchronous mailbox: the renderer owns cmd until a call completes.
// Calls (including release after retirement) are serialized by the runtime.
class Worker final : public AnrFg {
    VkDevice device_;
    Params init_;
    Map init_map_;
    // Each bundle keeps its own map until retirement, including during resize.
    std::unordered_map<void*, std::unique_ptr<Map>> maps_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::thread thread_;
    std::function<uint32_t(const Api&)> job_;
    uint32_t result_{};
    bool quit_ = false, failed_ = false, initialized_ = false;

    void serve(const uintptr_t* exports) {
        Api api;
        static_assert(sizeof(api) == 6 * sizeof(uintptr_t));
        std::memcpy(&api, exports, sizeof api);
        std::unique_lock lock(mutex_);
        for (;;) {
            cv_.wait(lock, [&] { return quit_ || job_; });
            if (quit_) break;
            result_ = job_(api);
            job_ = {};
            cv_.notify_one();
        }
        if (initialized_) api.shutdown(device_);
    }
    uint32_t run(std::function<uint32_t(const Api&)> job) {
        std::unique_lock lock(mutex_);
        job_ = std::move(job);
        cv_.notify_one();
        cv_.wait(lock, [&] { return failed_ || !job_; });
        return failed_ ? 0xbad00002u : result_;
    }

  public:
    ~Worker() override {
        {
            std::lock_guard lock(mutex_);
            quit_ = true;
        }
        cv_.notify_one();
        if (thread_.joinable()) thread_.join();
        clear_anr_objects(device_);
    }
    bool start(RunAnr attach, VkInstance inst, VkPhysicalDevice phys, VkDevice dev, std::string& why) {
        device_ = dev;
        thread_ = std::thread([this, attach] {
            attach([](void* self, const uintptr_t* f) { static_cast<Worker*>(self)->serve(f); }, this, anr_proc);
            std::lock_guard lock(mutex_);
            failed_ = true;
            cv_.notify_one();
        });
        auto rc = run([&](const Api& api) {
            init_map_.values = &init_;
            auto code = api.init(0x564b5846, u".", inst, phys, dev, anr_proc("vkGetInstanceProcAddr"),
                                 anr_proc("vkGetDeviceProcAddr"), 0x15, &init_map_);
            if (code != 1) return code;
            initialized_ = true;
            return api.populate(&init_map_);
        });
        if (rc != 1) {
            why = "NGX Vulkan initialization failed: " + std::to_string(rc);
            return false;
        }
        if (init_.Get("DLSSG.MultiFrameCountMax", &maximum) != 1 || !maximum || maximum > 5) {
            why = "invalid MultiFrameCountMax";
            return false;
        }
        return true;
    }
    uint32_t create(VkCommandBuffer cmd, Params& p, void** handle) override {
        return run([&](const Api& api) {
            auto map = std::make_unique<Map>();
            map->values = &p;
            const auto code = api.create(device_, cmd, 11, map.get(), handle);
            if (code == 1 && *handle) maps_[*handle] = std::move(map);
            return code;
        });
    }
    uint32_t evaluate(VkCommandBuffer cmd, void* handle, Params& p) override {
        return run([&](const Api& api) {
            auto it = maps_.find(handle);
            if (it == maps_.end() || it->second->values != &p) return 0xbad00004u;
            return api.eval(cmd, handle, it->second.get(), nullptr);
        });
    }
    void release(void* handle) override {
        run([&](const Api& api) {
            auto code = api.release(handle);
            maps_.erase(handle);
            return code;
        });
    }
};
} // namespace
std::unique_ptr<AnrFg> start_anr(RunAnr attach, VkInstance inst, VkPhysicalDevice phys, VkDevice dev,
                                 std::string& why) {
    auto worker = std::make_unique<Worker>();
    if (!worker->start(attach, inst, phys, dev, why)) return {};
    return worker;
}
} // namespace host::gfx
