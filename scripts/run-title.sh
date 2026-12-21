#!/usr/bin/env bash
# Starts nativ64-run on the title in the game folder. The launcher calls it with the game folder
# as the current folder and the run's environment set (NATIV64_RUN names the binary).
#
#   run-title.sh            a play run (needs Wayland or X11 unless explicitly headless)
#   run-title.sh --check    the windowless import check: loads the executable, runs none of it
#
# Environment:
#   NATIV64_GAME_DIR     the game folder (default: the current folder)
#   NATIV64_TITLE_EXE    the executable, relative to the game folder (default: the first
#                        <Executable Name="..."> of the folder's MicrosoftGame.config)
#   NATIV64_RUN          the nativ64-run to start (default: the one in nativ64/target/larp/release)
#   NATIV64_MEMORY_MAX   the memory bound of a play run (default 48G; systemd-run --user)
#   NATIV64_TIMEOUT      nativ64-run's timeout in seconds (default 0: none)
#   NATIV64_SYSTEM_LIBS  1: never use the release's lib/deps; 0: always (default: when needed)
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
game=$(cd -- "${NATIV64_GAME_DIR:-$PWD}" && pwd -P)
host=${NATIV64_RUN:-$here/nativ64/target/larp/release/nativ64-run}
[[ -x $host ]] || { printf 'run-title.sh: no nativ64-run at %s (build it with ./build.sh)\n' "$host" >&2; exit 1; }

exe=${NATIV64_TITLE_EXE:-}
if [[ -z $exe ]]; then
    config=$(find "$game" -maxdepth 1 -iname 'MicrosoftGame.config' -print -quit)
    [[ -n $config ]] || { printf 'run-title.sh: %s has no MicrosoftGame.config: is it the game folder?\n' "$game" >&2; exit 1; }
    exe=$("${NATIV64_PYTHON:-python3}" -I -c '
import re, sys
text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
m = re.search(r"<Executable\b[^>]*\bName\s*=\s*\"([^\"]+)\"", text)
print(m.group(1) if m else "")' "$config")
    [[ -n $exe ]] || { printf 'run-title.sh: no <Executable Name="..."> in %s\n' "$config" >&2; exit 1; }
fi
title="$game/$exe"
[[ -r $title ]] || { printf 'run-title.sh: the executable is not there: %s\n' "$title" >&2; exit 1; }

# The release's own copies of the C++ runtime and other non-system libraries (lib/deps), used
# only when the system's do not satisfy the binary, so that a newer system runtime (which the
# graphics driver may need too) wins. NATIV64_SYSTEM_LIBS=1: never; =0: always.
if [[ -d $here/lib/deps ]]; then
    case ${NATIV64_SYSTEM_LIBS:-auto} in
        1) ;;
        0) export LD_LIBRARY_PATH="$here/lib/deps${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
        *) if ldd "$host" 2>&1 | grep 'not found' >/dev/null; then
               export LD_LIBRARY_PATH="$here/lib/deps${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
           fi ;;
    esac
fi

# Only Radeon DLSS-G loads libcrypto.so.3. Keep the provider dependency
# outside lib/deps so selecting it does not replace the system C++ runtime.
if [[ ${NATIV64_VKX_MOTION_FG:-} == radeon && -f $here/lib/provider-deps/libcrypto.so.3 && ${NATIV64_SYSTEM_LIBS:-auto} != 1 ]]; then
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$here/lib/provider-deps"
fi

if [[ ${1:-} == --check ]]; then
    exec "$host" --check --data "$game" "$title"
fi
[[ $# == 0 ]] || { printf 'usage: %s [--check]\n' "$0" >&2; exit 2; }
# Let the runner try its actual connections once. Only explicit headless may skip graphics.
export NATIV64_REQUIRE_GRAPHICAL=1
if command -v systemd-run >/dev/null && systemd-run --user --scope --quiet true 2>/dev/null; then
    exec systemd-run --user --scope --quiet -p "MemoryMax=${NATIV64_MEMORY_MAX:-48G}" -p MemorySwapMax=0 \
        "$host" --timeout "${NATIV64_TIMEOUT:-0}" --data "$game" "$title"
fi
echo "run-title.sh: no systemd-run --user scope: the run's memory is not bounded" >&2
exec "$host" --timeout "${NATIV64_TIMEOUT:-0}" --data "$game" "$title"
