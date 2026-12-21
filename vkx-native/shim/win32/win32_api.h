#pragma once
// vkx-native shim: the one function of the shared tree's Win32 layer that host/mem uses. nativ64 supplies it
// (the title thread's last-error value) through the C ABI's host callbacks.
#include <cstdint>

namespace host::win32 {
void set_last_error(uint32_t code);
}
