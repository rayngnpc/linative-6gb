#include "gfx/root_table.h"

#include <cstdio>

#include "gfx/gfx_abi.h"

namespace host::gfx {

bool RootTableArena::init(VkDevice device, memory::CardMemory& card, std::string& why) {
    card_ = &card;
    const VkPhysicalDeviceMemoryProperties& mem = card.properties();
    device_ = device;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = alloc_bytes();
    bi.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
               VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
               VK_BUFFER_USAGE_TRANSFER_SRC_BIT; // the slot-31 stand-in constant (vk_translate.cpp)
    card.share_between_queues(bi);
    if (vkCreateBuffer(device_, &bi, nullptr, &buffer_) != VK_SUCCESS) {
        why = "vkCreateBuffer for the root-table arena failed";
        return false;
    }
    VkMemoryRequirements r;
    vkGetBufferMemoryRequirements(device_, buffer_, &r);
    uint32_t type = UINT32_MAX;
    for (VkMemoryPropertyFlags want :
         {VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
          VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)}) {
        for (uint32_t i = 0; i < mem.memoryTypeCount && type == UINT32_MAX; ++i)
            if ((r.memoryTypeBits & (1u << i)) && (mem.memoryTypes[i].propertyFlags & want) == want)
                type = i;
        if (type != UINT32_MAX)
            break;
    }
    if (type == UINT32_MAX) {
        why = "no host-visible memory type for the root-table arena";
        return false;
    }
    VkMemoryAllocateFlagsInfo fi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &fi};
    ai.allocationSize = r.size;
    ai.memoryTypeIndex = type;
    void* map = nullptr;
    if (card_->allocate(memory::MemClass::Internal, ai, &memory_) != VK_SUCCESS ||
        vkBindBufferMemory(device_, buffer_, memory_, 0) != VK_SUCCESS ||
        vkMapMemory(device_, memory_, 0, VK_WHOLE_SIZE, 0, &map) != VK_SUCCESS) {
        why = "root-table arena memory could not be allocated, bound or mapped";
        return false;
    }
    map_ = static_cast<uint8_t*>(map);
    VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    da.buffer = buffer_;
    address_ = vkGetBufferDeviceAddress(device_, &da);
    for (uint32_t i = kChunks; i-- > 0;)
        free_.push_back(i);
    return true;
}

void RootTableArena::shutdown() {
    address_ = 0;
    if (buffer_)
        vkDestroyBuffer(device_, buffer_, nullptr);
    if (memory_)
        card_->free(memory_);
    buffer_ = VK_NULL_HANDLE;
    memory_ = VK_NULL_HANDLE;
    map_ = nullptr;
    free_.clear();
}

uint32_t RootTableArena::take() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (free_.empty())
        stop_loudly("root tables: every 128 KiB chunk of the 48 MiB arena is held by a recording", 0);
    const uint32_t c = free_.back();
    free_.pop_back();
    return c;
}

void RootTableArena::give_back(uint32_t chunk) {
    std::lock_guard<std::mutex> lock(mutex_);
    free_.push_back(chunk);
}

uint32_t RootTableArena::free_chunks() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return uint32_t(free_.size());
}

} // namespace host::gfx
