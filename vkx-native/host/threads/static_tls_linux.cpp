// Static TLS on Linux: the gate owns every slot of the TEB's array. Slot 0 is the main executable's, DLLs take the
// first free one from 1, and each thread's block for a slot is a fresh heap copy of the module's template.
#include "threads/gate_state.h"
#include "threads/guest_thread.h"
#include "threads/teb_linux.h"

#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace host {

using detail::mstate;

void* detail::alloc_zeroed_aligned(size_t align, size_t bytes) {
    if (align < 16)
        align = 16;
    if (bytes == 0)
        bytes = align;
    const size_t rounded = (bytes + align - 1) & ~(align - 1);
    void* mem = nullptr;
    if (posix_memalign(&mem, align, rounded) != 0 || !mem) {
        throw std::runtime_error("posix_memalign failed for TEB/TLS block");
    }
    std::memset(mem, 0, rounded);
    return mem;
}

namespace {

void* make_tls_block(const ModuleDesc& d) {
    const size_t total = static_cast<size_t>(d.raw_size) + static_cast<size_t>(d.zero_fill);
    if (total == 0)
        return nullptr;
    void* blk = detail::alloc_zeroed_aligned(d.alignment, total);
    if (d.raw_template && d.raw_size > 0)
        std::memcpy(blk, d.raw_template, d.raw_size);
    return blk;
}

void** slots_of(GuestThread& g) {
    return static_cast<LinuxTeb*>(g.teb())->tls_slots;
}

} // namespace

uint32_t GuestThread::tls_pick_slot(const ModuleDesc& desc) {
    auto& s = mstate();
    if (desc.reserve_slot_zero) {
        if (s.slot_used[0])
            throw std::runtime_error("static TLS slot 0 is already occupied by the main executable");
        return 0;
    }
    for (uint32_t i = 1; i < kMaxStaticTlsSlots; ++i)
        if (!s.slot_used[i])
            return i;
    throw std::runtime_error("no secondary static TLS slots remaining");
}

void GuestThread::tls_install_live(uint32_t slot, const ModuleDesc& desc) {
    auto& live = mstate().live;
    std::vector<void*> blocks;
    blocks.reserve(live.size());
    try {
        for (size_t i = 0; i < live.size(); ++i)
            blocks.push_back(make_tls_block(desc));
    } catch (...) {
        for (void* b : blocks)
            std::free(b);
        throw;
    }
    for (size_t i = 0; i < live.size(); ++i)
        slots_of(*live[i])[slot] = blocks[i];
}

void GuestThread::tls_install_all() {
    auto& s = mstate();
    for (uint32_t slot = 0; slot < kMaxStaticTlsSlots; ++slot)
        if (s.slot_used[slot])
            slots_of(*this)[slot] = make_tls_block(s.mods[s.slot_owner[slot]].desc);
}

void GuestThread::tls_release_live(uint32_t slot) {
    for (GuestThread* g : mstate().live) {
        std::free(slots_of(*g)[slot]);
        slots_of(*g)[slot] = nullptr;
    }
}

void GuestThread::tls_release_all() {
    for (uint32_t slot = 0; slot < kMaxStaticTlsSlots; ++slot) {
        std::free(slots_of(*this)[slot]);
        slots_of(*this)[slot] = nullptr;
    }
}

} // namespace host
