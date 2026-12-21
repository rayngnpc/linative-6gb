#pragma once
// vkx: the calls of the shared port's DirectStorage (platform/storage/dstorage.h) the streaming hooks make. The
// storage itself is nativ64's (nativ64-gpu xcrdapi): the calling thread's tag is vkx's thread tag (vkx.h
// vkx_storage_set_thread_tag), which the host reads at EnqueueRequest and carries with the request.
#include "platform/storage/memory_interface.h"

namespace host::storage {
// The calling thread's current streamed-texture tag (a default tag: none).
StreamedTextureRequestTag current_thread_texture_request_tag() noexcept;
// Sets it; an invalid (default) tag clears it.
void set_thread_texture_request_tag(const StreamedTextureRequestTag& tag) noexcept;
// Clears it.
void clear_thread_texture_request_tag() noexcept;
} // namespace host::storage
