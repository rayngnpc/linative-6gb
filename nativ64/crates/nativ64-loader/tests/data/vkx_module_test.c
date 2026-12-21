/* A tiny PE DLL for the late-module test (tests/vkx_module.rs): built with mingw, no C runtime.
 * DllMain records that it ran, on a thread with a TEB (gs:[0x30]), and calls two kernel32 imports: GetCurrentThreadId
 * (which vkx's DLSS-NR Win32 thunks provide) and GetTickCount64 (which only nativ64 provides). */
#include <windows.h>
#include <intrin.h>

static volatile unsigned long long state;

BOOL WINAPI DllMain(HINSTANCE module, DWORD reason, LPVOID reserved) {
    (void)module;
    (void)reserved;
    if (reason == DLL_PROCESS_ATTACH) {
        unsigned long long s = 1;               /* DllMain ran with DLL_PROCESS_ATTACH */
        if (__readgsqword(0x30) != 0)
            s |= 2;                             /* a TEB: a nativ64 thread */
        if (GetCurrentThreadId() != 0)
            s |= 4;                             /* an import bound to vkx's thunks */
        if (GetTickCount64() != 0)
            s |= 8;                             /* an import bound to nativ64's own */
        state = s;
    }
    return TRUE;
}

__declspec(dllexport) unsigned long long vkx_test_state(void) {
    return state;
}

__declspec(dllexport) int vkx_test_add(int a, int b) {
    return a + b;
}
