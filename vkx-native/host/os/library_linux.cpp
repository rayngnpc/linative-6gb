#include "os/library.h"

#include <dlfcn.h>

namespace host::os {

void* library_symbol(const char* library, const char* symbol) {
    void* handle = dlopen(library, RTLD_NOW | RTLD_LOCAL); // a library already loaded is only counted again
    return handle ? dlsym(handle, symbol) : nullptr;
}

} // namespace host::os
