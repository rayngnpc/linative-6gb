#!/usr/bin/env bash
# Runs the port from this folder (the release, or build/stage of a source build).
#
#   ./run.sh                        open the launcher's window
#   ./run.sh --self-check           check the files, libraries and tools; needs no game files
#   ./run.sh --check --game-dir DIR the windowless import check: loads the game's executable,
#                                   runs none of it, opens no window
#   ./run.sh [launcher options]     anything else goes to the launcher, for example
#                                   --game-dir DIR, --load-preset "1440p DLSS", --play,
#                                   --prepare, --print-env (./run.sh --help lists them)
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
launcher="$here/nativ64/launcher/nativ64-launcher"
# The AppImage sets both: its own Python, and its glibc and libraries (appimage.sh).
py=${NATIV64_PYTHON:-python3}
rt=${NATIV64_APPIMAGE_RUNTIME:-}

# What the launcher and the run script find here (each only when not set already).
export NATIV64_RUN_TITLE=${NATIV64_RUN_TITLE:-$here/scripts/run-title.sh}
export NATIV64_VKX_FSR4_LIBRARY=${NATIV64_VKX_FSR4_LIBRARY:-$here/lib/fsr4/liblarp_fsr4.so}
if [[ -d $here/lib/fsr4/assets ]]; then
    export NATIV64_VKX_FSR4_ASSETS=${NATIV64_VKX_FSR4_ASSETS:-$here/lib/fsr4/assets}
fi

ok=0 bad=0
pass() { printf '  ok    %s\n' "$*"; ok=$((ok + 1)); }
fail() { printf '  FAIL  %s\n' "$*"; bad=$((bad + 1)); }
note() { printf '  note  %s\n' "$*"; }

# ldd_clean <file>: every library the file needs is found (with the release's own copies).
ldd_clean() {
    local out
    if [[ -n $rt ]]; then
        # In the AppImage each nativ64-run is a script that starts nativ64-run.bin with the
        # AppImage's loader; ask that loader, the one the files run with.
        local f=$1
        [[ -f $f.bin ]] && f=$f.bin
        out=$("$rt/lib/ld-linux-x86-64.so.2" --library-path "$rt/lib:$here/lib/deps" --list "$f" 2>&1) || {
            fail "$(basename -- "$1"): cannot inspect ELF dependencies: $out"
            return
        }
    else
        out=$(LD_LIBRARY_PATH="$here/lib/deps${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ldd "$1" 2>&1) || {
            fail "$(basename -- "$1"): cannot inspect ELF dependencies: $out"
            return
        }
    fi
    # ldd includes transitive dependencies. The runner may not require X libraries
    # at process startup; the X11 backend loads libxcb only when selected.
    if [[ ${1##*/} == nativ64-run ]] && grep -Eq '^[[:space:]]*([^[:space:]]*/)?lib(X11|xcb|Xi)[.-]' <<<"$out"; then
        fail "$(basename -- "$1"): X11 libraries in startup dependency closure"
        return
    fi
    if grep -q 'not found' <<<"$out"; then
        fail "$(basename -- "$1"): $(grep 'not found' <<<"$out" | awk '{print $1}' | tr '\n' ' ')not found"
        return
    fi
    pass "$(realpath --relative-to="$here" "$1"): its libraries are found"
}

self_check() {
    echo "Checking $here (no game files are read)"
    local bin=nativ64/target/larp/release/nativ64-run
    if [[ -e $here/$bin ]]; then
        ldd_clean "$here/$bin"
        # With no executable named it prints its usage and exits 64: it starts, nothing more.
        local out code=0
        out=$(env -u WAYLAND_DISPLAY -u DISPLAY "$here/$bin" 2>&1) || code=$?
        if [[ $code == 64 && $out == *usage:* ]]; then pass "$bin starts"; else fail "$bin did not start (exit $code): $out"; fi
    else
        fail "$bin is missing"
    fi
    ldd_clean "$NATIV64_VKX_FSR4_LIBRARY"
    if [[ -d $here/lib/fsr4/assets ]]; then
        (cd "$here/lib/fsr4/assets" && sha256sum --quiet -c ../assets.sha256) \
            && pass "bundled model and shader checksums" || fail "damaged model assets"
    else
        note "no bundled model assets; native FSR 3.1 remains available"
    fi
    # glibc: the newest version the binaries ask for, against this system's.
    if [[ -n $rt ]]; then
        pass "glibc $("$rt/lib/ld-linux-x86-64.so.2" --version 2>/dev/null | awk 'NR == 1 { sub(/\.$/, "", $NF); print $NF }'), from the AppImage"
    elif [[ -f $here/BUILD-INFO ]]; then
        local need have
        need=$(sed -n 's/^glibc needed: \([0-9.]*\).*/\1/p' "$here/BUILD-INFO")
        have=$(ldd --version 2>/dev/null | head -n 1 | grep -o '[0-9]\+\.[0-9]\+$' || true)
        if [[ -n $need && -n $have ]]; then
            printf '%s\n%s\n' "$need" "$have" | sort -V -C && pass "glibc $have (needs $need)" || fail "glibc $have is older than the $need the binaries need: build from source"
        fi
    fi
    # The system's side: the Vulkan loader and a driver, display libraries, systemd's user scopes.
    local cache
    cache=$(ldconfig -p 2>/dev/null || /sbin/ldconfig -p 2>/dev/null || true)
    if grep -q 'libvulkan\.so\.1 ' <<<"$cache"; then pass "Vulkan loader (libvulkan.so.1)"; else fail "no Vulkan loader (libvulkan.so.1): install vulkan-icd-loader / libvulkan1"; fi
    if compgen -G '/usr/share/vulkan/icd.d/*.json' >/dev/null || compgen -G '/etc/vulkan/icd.d/*.json' >/dev/null; then
        pass "Vulkan drivers: $(ls /usr/share/vulkan/icd.d/ /etc/vulkan/icd.d/ 2>/dev/null | grep '\.json$' | tr '\n' ' ')"
    else
        fail "no Vulkan driver manifest in /usr/share/vulkan/icd.d or /etc/vulkan/icd.d"
    fi
    if grep -q 'libwayland-client\.so\.0 ' <<<"$cache"; then pass "Wayland client library"; else note "no libwayland-client.so.0 for Wayland"; fi
    if grep -q 'libxcb\.so\.1 ' <<<"$cache"; then pass "X11 client library"; else note "no libxcb.so.1 for X11"; fi
    if [[ -n ${WAYLAND_DISPLAY:-} || -n ${DISPLAY:-} ]]; then
        pass "graphical display configured (Wayland or X11)"
    else
        note "no graphical display configured: play needs Wayland or X11 unless explicitly headless"
    fi
    # Use the launcher's actual detection, without reading user settings or overriding its selection.
    local detected_nvidia= detected_amd= card name
    while read -r card name; do
        case $card in
            nvidia) detected_nvidia=$name ;;
            amd) detected_amd=$name ;;
        esac
    done < <("$py" -I - "$here/nativ64/launcher" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from nativ64_launcher.paths import system_cards
cards = system_cards()
names = cards.names()
for vendor in sorted({d.vendor for d in cards.devices}):
    print(vendor, names[vendor])
PY
    )
    [[ -z $detected_nvidia ]] || pass "Detected NVIDIA card: $detected_nvidia"
    [[ -z $detected_amd ]] || pass "Detected AMD card: $detected_amd"
    if [[ -z $detected_nvidia && -z $detected_amd ]]; then
        note "No NVIDIA or AMD render node detected. Check your graphics driver."
    else
        note "One vendor is enough. Select your card under Settings > Graphics card."
    fi
    command -v systemd-run >/dev/null && pass "systemd-run (memory bound of a run)" || note "no systemd-run: runs are not memory bounded"
    # The launcher, in a throwaway configuration so that nothing of the user's is touched.
    if command -v "$py" >/dev/null && "$py" -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
        pass "$("$py" --version)${rt:+, from the AppImage}"
        local tmp
        tmp=$(mktemp -d)
        if XDG_CONFIG_HOME="$tmp/config" XDG_STATE_HOME="$tmp/state" XDG_DATA_HOME="$tmp/data" \
                "$py" "$launcher" --presets >"$tmp/presets.txt" 2>&1; then
            pass "launcher: $(grep -c . "$tmp/presets.txt") presets and profiles"
        else
            fail "the launcher does not start: $(tail -n 3 "$tmp/presets.txt")"
        fi
        rm -rf "$tmp"
        "$py" -c 'import PySide6' 2>/dev/null && pass "PySide6 (the launcher's window)" ||
            note "no PySide6: the launcher's window needs it; its command line works without it." \
                 "Arch/CachyOS: sudo pacman -S pyside6; Fedora: sudo dnf install python3-pyside6;" \
                 "Debian/Ubuntu: sudo apt install python3-pyside6.qtwidgets; other distributions: python3 -m pip install --user PySide6"
    else
        fail "python3 3.11 or later is needed for the launcher"
    fi
    echo "$ok passed, $bad failed"
    [[ $bad == 0 ]]
}

case ${1:-} in
    --self-check) self_check; exit ;;
    -h|--help) sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; echo; exec "$py" "$launcher" --help ;;
esac
exec "$py" "$launcher" "$@"
