// The classification table: every mapping the game makes, by the pool and flags it came from, into one policy row.
// The words matched are those the game passes at the cited sites (q20, q3, q18). Pure: no state, no Vulkan.

#include "gfx/memory/gpu_memory.h"

namespace host::gfx::memory {

using host::mem::Backing;
using host::mem::GpuAccess;
using host::mem::Region;
using host::mem::Window;

const char* row_name(Row r) {
    switch (r) {
    case Row::NotGpu:
        return "not GPU-visible";
    case Row::Shared:
        return "shared, no copy";
    case Row::VideoOnly:
        return "video memory only";
    case Row::CpuHeap:
        return "CPU heap (resources over it shared)";
    case Row::FrameSource:
        return "page pool (frames for the arena alias)";
    }
    return "?";
}

namespace {

struct Rule {
    Backing backing;
    uint32_t attributes;
    uint32_t protect;
    Row row;
    const char* pool;
    const char* source;
};

// XMemVirtualAlloc mappings, matched on (backing, attributes, protection) exactly as the game passes them.
constexpr Rule kRules[] = {
    // q20 #2: slot 2 resource heap, 0x141e1d4d6. Demand-backed per-allocation where VK_EXT_map_memory_placed exists
    // (Linux), or one ReBAR W-pool allocation (Backing::External) where it does not (Windows).
    {Backing::Committed, 0x283, 0x2404, Row::Shared, "slot 2 resource heap", "q20 #2"},
    {Backing::External, 0x283, 0x2404, Row::Shared, "slot 2 resource heap (W-pool)", "q20 #2"},
    // q20 #1, #3, #4: slots 0, 4, 5 (0x141e1d181, 0x141e1d369, 0x141e1d288), identical flags. CPU objects; the GPU
    // uses pool-0 readback buffers, resources created over it, and the timestamp queries' results, which have no
    // resource (hard case 6): imported at their first GPU use (resolve).
    {Backing::Committed, 0x183, 0x22004, Row::CpuHeap, "slot 0/4/5 heap", "q20 #1, #3, #4"},
    // q20 #12: dedicated depth blocks, 0x14193e220, one per depth resource. GPU only.
    {Backing::Committed, 0x283, 0x2004, Row::VideoOnly, "dedicated depth block", "q20 #12"},
    // q20 #13: the 64 KiB uncached block, 0x1424786b9 (commit with a null base). CPU and GPU both write markers.
    {Backing::Committed, 0x283, 0x42404, Row::Shared, "uncached block", "q20 #13"},
    // q20 #5: the streaming arena's GPU alias, 0x141e1d039 (and the fallback 0x141e6c1cb). Backed per placed chunk
    // in ArenaHeap and addressed through AddressDirectory.
    {Backing::Reserved, 0x3, 0x801, Row::Shared, "streaming arena (GPU alias)", "q20 #5"},
    // q20 #5: the page pool, 0x141e6c273, frames mapped once at 0x141e6c295. The GPU reads them through the alias.
    {Backing::Reserved, 0x23, 0x2004, Row::FrameSource, "page pool", "q20 #5"},
    // q20 #11: render-target page pool groups, 0x145eb1fbd, one 64 KiB page mapped at a time (0x142474671).
    {Backing::Reserved, 0x23, 0x2404, Row::VideoOnly, "render-target page pool", "q20 #11"},
    // q20 #6..#10: ranges A..E, placeholder replacements below 4 GiB (0x141e8659e .. 0x141e8666c).
    {Backing::Reserved, 0x27, 0x1004, Row::Shared, "range A (descriptor heap)", "q20 #6, q18"},
    {Backing::Reserved, 0x27, 0x1404, Row::Shared, "range B (descriptor heap)", "q20 #7, q18"},
    {Backing::Reserved, 0x27, 0x8404, Row::Shared, "range C (transient constants ring)", "q20 #8"},
    {Backing::Reserved, 0x27, 0x2404, Row::Shared, "range D", "q20 #9"},
    {Backing::Reserved, 0x27, 0x2004, Row::Shared, "range E", "q20 #10"},
    // q20 #5: the arena's CPU view, 0x141e1d00a (also the Series S shared pool 0x1422163ad, same flags). CPU only;
    // not mirrored into the alias (op-1 CPU-only pages take no video memory).
    {Backing::Reserved, 0x21, 0x4, Row::NotGpu, "streaming arena (CPU view)", "q20 #5"},
    // the A..E placeholder 0x141e8649a before it is split and replaced
    {Backing::Placeholder, 0x7, 0x1, Row::NotGpu, "graphics ranges placeholder", "q20 #6..#10"},
};

} // namespace

Classification classify(const Region& r) {
    Classification c;
    if (r.backing == Backing::Heap) {
        // XMemAllocDefault blocks. CreateDescriptorHeap routes unhooked shader-visible allocator-0x80 type-4 fallback
        // directly to HostHeap via ScopedDefaultAllocOverride; direct XMemAllocDefault(0x800004) stays Row::NotGpu.
        uint64_t allocator = (r.heap_attributes >> 16) & 0xff, type = r.heap_attributes & 0x3fff;
        if (allocator == 0x80 && type == 4) {
            c.row = Row::NotGpu;
            c.pool = "unhooked descriptor heap probe (allocator 0x80)";
            c.source = "q18";
        } else if (allocator == 0x80 && type == 0) {
            c.row = Row::Shared;
            c.pool = "runtime buffer heap (allocator 0x80)";
            c.source = "host";
        } else if (allocator == 0x80 && type == (kAttrCpuDescriptorHeap & 0x3fff)) {
            c.row = Row::NotGpu;
            c.pool = "CPU-only descriptor heap (allocator 0x80)";
            c.source = "q18";
        } else {
            c.row = Row::CpuHeap;
            c.pool = "default heap block";
            c.source = "q20 #1";
        }
        return c;
    }
    for (const Rule& rule : kRules) {
        if (rule.backing == r.backing && rule.attributes == r.attributes && rule.protect == r.protect) {
            c.row = rule.row;
            c.pool = rule.pool;
            c.source = rule.source;
            c.arena_alias = rule.attributes == 0x3 && rule.protect == 0x801;
            c.resource_heap = rule.attributes == 0x283 && rule.protect == 0x2404 &&
                              (rule.backing == Backing::Committed || rule.backing == Backing::External);
            c.arena_cpu_view = rule.attributes == 0x21 && rule.protect == 0x4 && r.window == Window::Cpu;
            c.uncached_fence_block =
                rule.backing == Backing::Committed && rule.attributes == 0x283 && rule.protect == 0x42404;
            return c;
        }
    }
    // Not in the table. CPU-only memory needs no decision; anything the GPU may address is a decision not made.
    c.pool = "unclassified";
    c.source = "-";
    if (r.vis.gpu == GpuAccess::None && r.window != Window::Gpu && !(r.attributes & 0x2))
        return c;
    if (r.vis.gpu == GpuAccess::None && r.window == Window::Low4G)
        return c;
    c.known = false;
    return c;
}

} // namespace host::gfx::memory
