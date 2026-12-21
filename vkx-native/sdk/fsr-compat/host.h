#pragma once
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cwchar>
#include <iterator>
#include <locale>
#include <string>
#define __declspec(x)
#define _countof(a) std::size(a)
#define UNREFERENCED_PARAMETER(x) (void)(x)
inline int wcscpy_s(wchar_t* d, size_t n, const wchar_t* s) {
    size_t len = wcslen(s);
    if (len >= n) {
        if (n)
            *d = 0;
        return ERANGE;
    }
    std::copy_n(s, len + 1, d);
    return 0;
}
template <size_t N> inline int wcscpy_s(wchar_t (&d)[N], const wchar_t* s) { return wcscpy_s(d, N, s); }
inline int strcpy_s(char* d, size_t n, const char* s) {
    size_t len = strlen(s);
    if (len >= n) {
        if (n)
            *d = 0;
        return ERANGE;
    }
    memcpy(d, s, len + 1);
    return 0;
}
// Only referenced by inline discovery code, not by the statically selected SR core.
class ffxProvider;
class ffxProviderExternal {
  public:
    bool Valid() const;
    bool CanProvide(uint64_t) const;
    bool IsSupported(void*) const;
    uint64_t GetId() const;
    const char* GetVersionName() const;
    ffxProvider* operator&();
};
// The only ABI crossing the C shim is ffx_api.h (no embedded wchar_t).
// Keep glibc's native wide-string ABI; enlarge the opaque internal buffer instead.
#include "api/internal/ffx_internal_types.h"
#undef FFX_SDK_DEFAULT_CONTEXT_SIZE
#define FFX_SDK_DEFAULT_CONTEXT_SIZE (1024 * 256)
#define _TRUNCATE size_t(-1)
int strncpy_s(char*, size_t, const char*, size_t);
#include "api/internal/ffx_util.h"
