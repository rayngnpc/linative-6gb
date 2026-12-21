// Local DLSS-G compatibility library, matching pengvin-nvml's single-device ABI.
// Build separately with -shared -fPIC -Wl,-soname,libnvidia-ml.so.1. Never install
// in a system library directory or add its directory to LD_LIBRARY_PATH.
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace {
constexpr int success = 0, invalid = 2, insufficient = 7;
std::mutex mutex;
std::array<uint8_t, 16> uuid{};
const uint8_t device = 0;

int write_text(char* dst, unsigned len, const char* text) {
    if (!dst || !len) return invalid;
    return std::snprintf(dst, len, "%s", text) >= int64_t(len) ? insufficient : success;
}
} // namespace

extern "C" {
void pengvin_nvml_stub_set_uuid(const uint8_t* src) {
    if (!src) return;
    std::lock_guard lock(mutex);
    std::memcpy(uuid.data(), src, uuid.size());
}
int nvmlInit() {
    return success;
}
int nvmlInit_v2() {
    return success;
}
int nvmlShutdown() {
    return success;
}
int nvmlDeviceGetCount(unsigned* out) {
    if (!out) return invalid;
    *out = 1;
    return success;
}
int nvmlDeviceGetCount_v2(unsigned* out) {
    return nvmlDeviceGetCount(out);
}
int nvmlDeviceGetHandleByIndex(unsigned index, const void** out) {
    if (index || !out) return invalid;
    *out = &device;
    return success;
}
int nvmlDeviceGetHandleByIndex_v2(unsigned index, const void** out) {
    return nvmlDeviceGetHandleByIndex(index, out);
}
int nvmlDeviceGetUUID(const void* which, char* out, unsigned len) {
    if (which != &device) return invalid;
    std::lock_guard lock(mutex);
    constexpr char hex[] = "0123456789abcdef";
    char text[41] = "GPU-";
    unsigned n = 4;
    for (unsigned i = 0; i < uuid.size(); ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) text[n++] = '-';
        text[n++] = hex[uuid[i] >> 4];
        text[n++] = hex[uuid[i] & 15];
    }
    return write_text(out, len, text);
}
int nvmlDeviceGetArchitecture(const void* which, unsigned* out) {
    if (which != &device || !out) return invalid;
    *out = 10; // Blackwell: feature uses PTX and exposes Lite.
    return success;
}
int nvmlSystemGetDriverVersion(char* out, unsigned len) {
    return write_text(out, len, "596.36");
}
const char* nvmlErrorString(int) {
    return "DLSS-G compatibility NVML";
}
}
