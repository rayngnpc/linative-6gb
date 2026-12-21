#pragma once

// Vulkan-only NGX 0x15 parameter ABI. The standalone feature library calls this
// object through the Itanium vtable in nvsdk_ngx_params.h declaration order.
// In particular, there is no virtual destructor and the D3D slots cannot be omitted.
#include <vulkan/vulkan.h>

#include <cmath>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <type_traits>
#include <variant>

struct ID3D11Resource;
struct ID3D12Resource;

namespace host::gfx::radeon {

struct Resource {
    VkImageView view;
    VkImage image;
    VkImageSubresourceRange range;
    VkFormat format;
    uint32_t width, height;
    uint32_t type; // NVSDK_NGX_RESOURCE_VK_TYPE_VK_IMAGEVIEW = 0
    bool writable;
};
static_assert(sizeof(Resource) == 56 && offsetof(Resource, type) == 48 && offsetof(Resource, writable) == 52);

class Params {
    using U64 = unsigned long long;
    using Value = std::variant<U64, int, double, void*>;
    mutable std::mutex mutex_;
    std::map<std::string, Value, std::less<>> values_;

    void put(const char* key, Value value) {
        if (!key) return;
        std::lock_guard lock(mutex_);
        auto it = values_.lower_bound(key);
        if (it != values_.end() && it->first == key)
            it->second = value;
        else
            values_.emplace_hint(it, key, value);
    }

    template <class T> uint32_t get(const char* key, T* out) const {
        constexpr uint32_t failure = 0xbad00000;
        if (!key || !out) return failure;
        std::lock_guard lock(mutex_);
        auto it = values_.find(key);
        if (it == values_.end()) return failure;
        const Value& value = it->second;
        if (auto* ptr = std::get_if<void*>(&value)) {
            if constexpr (std::is_pointer_v<T>)
                *out = static_cast<T>(*ptr);
            else
                return failure;
        } else if (auto* d = std::get_if<double>(&value)) {
            if constexpr (std::is_floating_point_v<T>) {
                *out = static_cast<T>(*d);
            } else {
                // Match the reference's saturating f64 -> u64 conversion, including NaN.
                const U64 n = !(*d > 0) ? 0 : *d >= 0x1p64 ? ~0ULL : static_cast<U64>(*d);
                if constexpr (std::is_pointer_v<T>)
                    *out = reinterpret_cast<T>(n);
                else
                    *out = static_cast<T>(n);
            }
        } else if (auto* i = std::get_if<int>(&value)) {
            if constexpr (std::is_pointer_v<T>)
                *out = reinterpret_cast<T>(U64(*i));
            else
                *out = static_cast<T>(*i);
        } else {
            const auto n = std::get<U64>(value);
            if constexpr (std::is_pointer_v<T>)
                *out = reinterpret_cast<T>(n);
            else
                *out = static_cast<T>(n);
        }
        return 1;
    }

  public:
    void erase(const char* key) {
        std::lock_guard lock(mutex_);
        if (auto it = values_.find(key); it != values_.end()) values_.erase(it);
    }

    virtual void Set(const char* k, U64 v) { put(k, v); }
    virtual void Set(const char* k, float v) { put(k, double(v)); }
    virtual void Set(const char* k, double v) { put(k, v); }
    virtual void Set(const char* k, unsigned v) { put(k, U64(v)); }
    virtual void Set(const char* k, int v) { put(k, v); }
    virtual void Set(const char* k, ID3D11Resource* v) { put(k, static_cast<void*>(v)); }
    virtual void Set(const char* k, ID3D12Resource* v) { put(k, static_cast<void*>(v)); }
    virtual void Set(const char* k, void* v) { put(k, v); }
    virtual uint32_t Get(const char* k, U64* v) const { return get(k, v); }
    virtual uint32_t Get(const char* k, float* v) const { return get(k, v); }
    virtual uint32_t Get(const char* k, double* v) const { return get(k, v); }
    virtual uint32_t Get(const char* k, unsigned* v) const { return get(k, v); }
    virtual uint32_t Get(const char* k, int* v) const { return get(k, v); }
    virtual uint32_t Get(const char* k, ID3D11Resource** v) const { return get(k, v); }
    virtual uint32_t Get(const char* k, ID3D12Resource** v) const { return get(k, v); }
    virtual uint32_t Get(const char* k, void** v) const { return get(k, v); }
    virtual void Reset() {
        std::lock_guard lock(mutex_);
        values_.clear();
    }
};

} // namespace host::gfx::radeon
