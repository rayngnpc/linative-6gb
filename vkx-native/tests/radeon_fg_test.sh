#!/bin/sh
# TMPDIR must point to a private scratch directory. Pass the NGX SDK include
# directory; no SDK libraries, Vulkan loader, driver, or installed layers are used.
set -eu
: "${TMPDIR:?set a private scratch directory}"
: "${1:?pass DLSS SDK include directory}"
root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
work=$(mktemp -d "$TMPDIR/radeon-fg-test.XXXXXXXX")
printf 'CPU test log: %s/test.log\n' "$work"
exec >"$work/test.log" 2>&1
run() {
    if pgrep -x nativ64-run || pgrep -af '^([^ ]*/)?ld-linux[^ ]* .*nativ64-run'; then
        printf 'Skipping while the game is running\n'
        exit 77
    fi
    nice -n19 "$@"
}
compile() {
    run "${CXX:-clang++}" -std=c++20 -O1 -Wall -Wextra -Werror -Wno-missing-field-initializers -pthread "$@"
}
compile -fPIC -shared -Wl,-soname,libnvidia-ml.so.1 "$root/sdk/radeon_fg/nvml.cpp" -o "$work/libnvidia-ml.so.1"
mock="$work/libnvidia-ngx-dlssg.so"
compile -fPIC -shared -isystem "$1" "$root/tests/radeon_fg_mock.cpp" -ldl -o "$mock"
hash=$(sha256sum "$mock")
compile -DVKX_RADEON_FG_TEST_SHA256=\"${hash%% *}\" -I"$root/host" "$root/host/gfx/radeon_fg.cpp" \
    "$root/tests/radeon_fg_test.cpp" -ldl -o "$work/test"
run env -u NVXRT_EXEC -u NVXRT_SKIP NVXRT_CACHE="$work/cache" "$work/test" "$work"
