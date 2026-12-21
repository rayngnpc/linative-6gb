#pragma once

namespace host {
class ImportRegistry;
} // namespace host

namespace host::app {

// XboxBvhBuilder.dll is not loaded: every export title.exe imports from it is a host function.
// Acceleration-structure recording is native Vulkan AS recording (every multi-megabyte BVH destination, scratch,
// source, and geometry/instance buffer, allocated raw in Slot 2 / VideoAtEvent or CpuHeap without CreatePlacedResource,
// is announced to host::gfx::memory::GpuMemory with its exact prebuild byte size); GetRaytracingAccelerationStructure-
// PrebuildInfo answers with the native acceleration structure's sizes (RtManager::prebuild_sizes); the constructor and
// destructor manage an empty builder that creates none of the DLL's compute pipelines; Set64BitMortonCodes is a no-op.
// Diagnostics, off by default: a line per range announced, and TOP_LEVEL instance checks at build time. Before the
// imports are bound.
void configure_bvh_announce(bool log_ranges, bool check_instances);
// Binds the seven exports the game imports from XboxBvhBuilder.dll (and its single-descriptor build) in `registry`.
void install_bvh_builder_imports(host::ImportRegistry& registry);

// Patch entry point for graphics.bvh_streamed_is_packed (grcBvhHeader_IsPacked 0x140308f00).
void* bvh_streamed_is_packed_entry() noexcept;

} // namespace host::app
