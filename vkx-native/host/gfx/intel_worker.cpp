#include "gfx/intel_worker.h"
#include <condition_variable>
#include <cstring>
#include <thread>

namespace host::gfx::vendor_sr {
namespace {
std::atomic<RunIntel> attach{nullptr};
using InstanceRequirements = int (__attribute__((ms_abi)) *)(uint32_t*, const char***, uint32_t*);
using Extensions = int (__attribute__((ms_abi)) *)(VkInstance, VkPhysicalDevice, uint32_t*, const char***);
using Features = int (__attribute__((ms_abi)) *)(VkInstance, VkPhysicalDevice, void**);

class Worker final : public Session {
    enum class State { Loading, Ready, Recording, Failed, Quit };
    std::mutex mutex_;
    std::condition_variable cv_;
    State state_ = State::Loading;
    std::thread thread_;
    std::string error_;
    VkCommandBuffer cmd_{};
    const DlssSrEvalParams* input_ = nullptr;
    bool result_ = false;
    VkInstance instance_;
    VkPhysicalDevice physical_;
    VkDevice device_;
    VkQueue queue_;
    std::mutex& submit_;
    Config config_;
    uint32_t quality_;

    void serve(const uintptr_t* functions) {
        uint32_t count = 0, minimum = 0;
        const char** names = nullptr;
        void* features = nullptr;
        // The pinned SDK's requirements are enabled at device creation. Reject
        // another requirement set rather than using a partially enabled device.
        if (reinterpret_cast<InstanceRequirements>(functions[7])(&count, &names, &minimum) < 0 || count ||
            minimum > VK_API_VERSION_1_4 ||
            reinterpret_cast<Extensions>(functions[5])(instance_, physical_, &count, &names) < 0 ||
            count != 1 || !names || !*names || std::strcmp(*names, VK_EXT_MUTABLE_DESCRIPTOR_TYPE_EXTENSION_NAME) ||
            reinterpret_cast<Features>(functions[6])(instance_, physical_, &features) < 0 || !features) {
            error_ = "unsupported Intel Vulkan requirements";
            return;
        }
        XeApi api{};
        static_assert(sizeof(api) == 5 * sizeof(uintptr_t));
        std::memcpy(&api, functions, sizeof(api));
        auto session = create_xe(api, instance_, physical_, device_, config_, quality_, error_, queue_, &submit_);
        if (!session) return;
        std::unique_lock lock(mutex_);
        for (;;) {
            state_ = State::Ready;
            cv_.notify_one();
            cv_.wait(lock, [&] { return state_ == State::Recording || state_ == State::Quit; });
            if (state_ == State::Quit) return;
            result_ = session->record(cmd_, *input_, error_);
        }
    }
  public:
    Worker(VkInstance instance, VkPhysicalDevice physical, VkDevice device, VkQueue queue,
           std::mutex& submit, Config config, uint32_t quality)
        : instance_(instance), physical_(physical), device_(device), queue_(queue), submit_(submit),
          config_(config), quality_(quality) {}
    ~Worker() override {
        if (!thread_.joinable()) return;
        {
            std::lock_guard lock(mutex_);
            state_ = State::Quit;
        }
        cv_.notify_one();
        thread_.join();
    }
    bool start(RunIntel run, std::string& why) {
        thread_ = std::thread([this, run] {
            int rc = run([](void* self, const uintptr_t* f) { static_cast<Worker*>(self)->serve(f); }, this);
            std::lock_guard lock(mutex_);
            if (state_ != State::Quit) {
                if (rc || error_.empty()) error_ = "Intel SDK thread attachment failed";
                state_ = State::Failed;
                cv_.notify_one();
            }
        });
        std::unique_lock lock(mutex_);
        cv_.wait(lock, [&] { return state_ != State::Loading; });
        if (state_ == State::Ready) return true;
        why = error_;
        return false;
    }
    bool record(VkCommandBuffer cmd, const DlssSrEvalParams& p, std::string& why) override {
        std::unique_lock lock(mutex_);
        if (state_ != State::Ready) { why = "XeSS context is not ready"; return false; }
        cmd_ = cmd;
        input_ = &p;
        state_ = State::Recording;
        cv_.notify_one();
        cv_.wait(lock, [&] { return state_ != State::Recording; });
        input_ = nullptr;
        if (!result_) why = error_;
        return result_;
    }
};
} // namespace

std::shared_ptr<Session> intel_session(VkInstance instance, VkPhysicalDevice physical, VkDevice device, VkQueue queue,
                                       std::mutex& submit, Config config, uint32_t quality, std::string& why) {
    const auto run = attach.load(std::memory_order_acquire);
    if (!run) { why = "Intel SDK is not configured"; return {}; }
    auto session = std::make_shared<Worker>(instance, physical, device, queue, submit, config, quality);
    return session->start(run, why) ? session : nullptr;
}
} // namespace host::gfx::vendor_sr

extern "C" void vkx_set_intel_worker(host::gfx::vendor_sr::RunIntel worker) {
    host::gfx::vendor_sr::attach.store(worker, std::memory_order_release);
}
