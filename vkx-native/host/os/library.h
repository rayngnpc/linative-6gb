// Shared libraries of the OS the host itself uses (a system DLL, a driver's library), not the guest's DLLs, which
// loader/ maps.
#pragma once

namespace host::os {

// The address `library` exports as `symbol`, loading the library if it is not yet; null when either is missing.
// A library is named as the OS's loader names it ("ucrtbase.dll", an api-ms-win-* API set, "libvulkan.so.1").
void* library_symbol(const char* library, const char* symbol);

} // namespace host::os
