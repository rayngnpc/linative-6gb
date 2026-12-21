# Window, graphics memory and storage

`nativ64-gpu` supplies the Wayland window, keyboard events and title, the XMem page pool,
and DirectStorage queues. The window code fits the source picture into the
compositor window without changing its aspect ratio. Under vkx the window, XMem and the page
writes are vkx's: `nativ64-vkx` gives DirectStorage its page writer and the BCPack decoder
(`crates/nativ64-vkx/src/bcpack.rs`, from larp) for compressed reads.

D3D12, XG and XMem imports go to vkx (`nativ64-vkx`, linking vkx-native), which translates the
title's Direct3D 12 calls and shaders to Vulkan.
