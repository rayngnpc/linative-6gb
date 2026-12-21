#!/usr/bin/env bash
# Builds the mods the launcher ships from their pinned upstream sources, into OUT (default: the runner's
# folder, target/larp/release/mods). Sources are fetched once into the cache and checked against the pins
# below; the builds run in bwrap with no network. To move to a new upstream release, change its pin here
# (tag, commit, hashes), run this, and test before releasing.
#
#   tools/mods/build-mods.sh [OUT]
#
# OUT/<mod>/ gets the mod's files, and OUT/bundled.json lists the mods (name, title, version, upstream, commit).
# Mods: VISE (letilav0/VISE, MIT): libvise_core.so, the Luau plugin, the 1.0.2.1 profiles.
#       Villain Wear (Villain-GH/Villain-Wear, GPL-3.0-or-later): libvillain_wear.so, its render defaults and fur meshes.
#       NSFWear (Villain-GH/NSFWear, GPL-3.0-or-later): libnsfwear.so, an add-on of Villain Wear.
# The Rust mods build with the system cargo (their pinned toolchain, 1.100.1 or newer), crates fetched once with
# `cargo fetch --locked` into the cache and the build itself offline. Their own build.sh is never used.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OUT=${1:-$ROOT/target/larp/release/mods}
CACHE=${NATIV64_MOD_SOURCES:-${XDG_CACHE_HOME:-$HOME/.cache}/nativ64/mod-sources}
JOBS=${JOBS:-8}

# --- Pins -------------------------------------------------------------------------------------------
VISE_URL=https://github.com/letilav0/VISE.git
VISE_TAG=v0.9.0
VISE_COMMIT=67ddc83d2fb10d6a43e71c4c5e5bd8ace34ad308
# Our build of a pinned VISE: a new value makes the launcher copy it again over a player's copy of the same version.
VISE_BUILD=linux-port-10
# Luau, as VISE's plugins/luau/CMakeLists.txt pins it (FetchContent URL and URL_HASH).
LUAU_URL=https://codeload.github.com/luau-lang/luau/tar.gz/3d91c9d5c280c95bfc4be63aac46012cf861d394
LUAU_SHA256=4d88a27f5811761fced8ac81b5191dbeef2803b07127fc866272fb53f1c2ec90
# vise-menu's Dear ImGui: the release VISE pins (its plugins/vise-menu/CMakeLists.txt), same archive and checksum.
IMGUI_URL=https://github.com/ocornut/imgui/archive/refs/tags/v1.91.6.zip
IMGUI_SHA256=549963a124817c03514ceb9d3f49d4a5a4c10bdc747fdc62d3797b9b2030135f
# Villain Wear: its Linux source archive, and the fur meshes from its PengVIn package (data the source lacks).
WEAR_VERSION=0.2.1
WEAR_UPSTREAM=https://github.com/Villain-GH/Villain-Wear
WEAR_SOURCE_URL=$WEAR_UPSTREAM/releases/download/v$WEAR_VERSION/villain-wear-$WEAR_VERSION-linux-source.tar.gz
WEAR_SOURCE_SHA256=02f0e09b8d6d69efe4c189222ad038e33e6fb0224814542a527d0684d09e887a
WEAR_PACKAGE_URL=$WEAR_UPSTREAM/releases/download/v$WEAR_VERSION/Villain-Wear-v$WEAR_VERSION-PengVIn.tar.gz
WEAR_PACKAGE_SHA256=e79a53f40d2a69f9300ccfeab5c439a9c83b9ab4908000d42f42c5ddd0c08a55
NSFWEAR_URL=https://github.com/Villain-GH/NSFWear.git
NSFWEAR_TAG=v0.2.0
NSFWEAR_COMMIT=49e73448b72106e6d276e5f3f4d8af45da643127
# ------------------------------------------------------------------------------------------------------

say() { printf '==> %s\n' "$*"; }
die() { printf 'build-mods.sh: %s\n' "$*" >&2; exit 1; }
for t in git curl sha256sum bwrap cmake c++ cargo python3; do command -v "$t" >/dev/null || die "$t is missing"; done

# Runs a build step without network, with the sources read-only and only `writable` writable.
# With HIDE_HOME=1 the home folder is an empty one, apart from the folders named.
sandboxed() {  # sandboxed <writable> <read-only...> -- [bwrap options...] <command...>
    local writable=$1; shift
    local binds=() hide=()
    while [[ $1 != -- ]]; do binds+=(--ro-bind "$1" "$1"); shift; done
    shift
    [[ ${HIDE_HOME:-} == 1 ]] && hide=(--tmpfs "$HOME")
    nice -n 19 bwrap --ro-bind / / --tmpfs /tmp "${hide[@]}" "${binds[@]}" --bind "$writable" "$writable" \
        --dev /dev --proc /proc --unshare-net --die-with-parent "$@"
}

# Builds a Rust cdylib with no network and without the home folder: crates come from CARGO_HOME in the cache.
cargo_build() {  # cargo_build <source> <target-dir> <cargo build args...>
    local src=$1 target=$2; shift 2
    local home="$CACHE/cargo-home"
    mkdir -p "$home" "$target"
    CARGO_HOME=$home cargo fetch --locked --manifest-path "$src/Cargo.toml" -q \
        || die "cannot fetch the crates of $src"
    HIDE_HOME=1 sandboxed "$target" "$src" "$home" -- --setenv CARGO_HOME "$home" \
        --setenv RUSTFLAGS "-C target-cpu=x86-64-v2" --setenv CARGO_TARGET_DIR "$target" \
        cargo build -q --release --locked --offline -j "$JOBS" --manifest-path "$src/Cargo.toml" "$@"
}

unpack() {  # unpack <archive> <dir> [members...]: once, into dir
    local archive=$1 dir=$2; shift 2
    [[ -d $dir ]] && return
    rm -rf "$dir.tmp" && mkdir -p "$dir.tmp"
    tar -xzf "$archive" -C "$dir.tmp" --strip-components=1 --no-same-owner "$@"
    mv "$dir.tmp" "$dir"
}

entry() {  # entry <name> <title> <version> <upstream> <commit-or-sha256> [build]: one bundled.json entry
    MANIFEST+=("$(python3 -I -c 'import json,sys; print(json.dumps(dict(zip(
        ("name", "title", "version", "upstream", "commit", "build"), sys.argv[1:]))))' "$@")")
}

fetch_git() {  # fetch_git <url> <tag> <commit> <dir>: a clone of tag that must be commit
    local url=$1 tag=$2 commit=$3 dir=$4
    if [[ ! -d $dir/.git ]]; then
        rm -rf "$dir"
        git -c advice.detachedHead=false -c advice.objectNameWarning=false clone -q --depth 1 --branch "$tag" "$url" "$dir"
    fi
    local have
    have=$(git -C "$dir" rev-parse HEAD)
    [[ $have == "$commit" ]] || die "$url $tag is $have, not the pinned $commit"
}

fetch_file() {  # fetch_file <url> <sha256> <file>
    local url=$1 sum=$2 file=$3
    if [[ ! -f $file ]]; then
        curl -sSfL -o "$file.part" "$url" || die "cannot fetch $url"
        mv "$file.part" "$file"
    fi
    echo "$sum  $file" | sha256sum --quiet -c - || { rm -f "$file"; die "$url does not match its pin"; }
}

vise() {
    local src="$CACHE/vise-$VISE_TAG" luau_tgz="$CACHE/luau-${LUAU_URL##*/}.tar.gz"
    local luau="$CACHE/luau-${LUAU_URL##*/}" build="$CACHE/build/vise-$VISE_TAG" dest="$OUT/vise"
    local imgui_zip="$CACHE/imgui-1.91.6.zip" imgui="$CACHE/imgui-1.91.6"
    say "VISE $VISE_TAG"
    fetch_git "$VISE_URL" "$VISE_TAG" "$VISE_COMMIT" "$src"
    grep -q "${LUAU_URL##*/}" "$src/plugins/luau/CMakeLists.txt" || die "VISE pins another Luau: update LUAU_URL"
    fetch_file "$LUAU_URL" "$LUAU_SHA256" "$luau_tgz"
    if [[ ! -d $luau ]]; then
        mkdir -p "$luau.tmp" && tar -xzf "$luau_tgz" -C "$luau.tmp" --strip-components=1 --no-same-owner
        mv "$luau.tmp" "$luau"
    fi
    grep -q "${IMGUI_SHA256}" "$src/plugins/vise-menu/CMakeLists.txt" || die "VISE pins another Dear ImGui: update IMGUI_URL"
    fetch_file "$IMGUI_URL" "$IMGUI_SHA256" "$imgui_zip"
    if [[ ! -d $imgui ]]; then
        # Its core files only, from the archive's top folder.
        rm -rf "$imgui.tmp" && mkdir -p "$imgui.tmp"
        python3 -I - "$imgui_zip" "$imgui.tmp" <<'PY' || die "could not unpack $imgui_zip"
import sys, zipfile, pathlib
names = {"imgui.cpp", "imgui.h", "imgui_draw.cpp", "imgui_internal.h", "imgui_tables.cpp", "imgui_widgets.cpp",
         "imconfig.h", "imstb_rectpack.h", "imstb_textedit.h", "imstb_truetype.h", "LICENSE.txt"}
with zipfile.ZipFile(sys.argv[1]) as z:
    for info in z.infolist():
        parts = pathlib.PurePosixPath(info.filename).parts
        if len(parts) == 2 and parts[1] in names:
            (pathlib.Path(sys.argv[2]) / parts[1]).write_bytes(z.read(info))
PY
        [[ -f $imgui.tmp/imgui.cpp ]] || die "$imgui_zip has no imgui.cpp"
        mv "$imgui.tmp" "$imgui"
    fi
    # Our Linux port of what VISE builds for Windows only (tools/mods/vise/*.patch, MIT like VISE): plugins'
    # function hooks in the Linux core, and vise-vfs. Applied to a copy, so the cached clone stays the pin.
    local work="$CACHE/build/vise-$VISE_TAG-src"
    rm -rf "$work" && cp -a "$src" "$work"
    local patch
    for patch in "$ROOT"/tools/mods/vise/*.patch; do
        git -C "$work" apply --whitespace=nowarn "$patch" || die "$patch does not apply to VISE $VISE_TAG"
    done
    src=$work
    rm -rf "$build" && mkdir -p "$build"
    # -mtls-dialect=gnu2: VISE's script-thread detour is an ms_abi function that reads a thread_local. With the
    # default dialect GCC calls __tls_get_addr there without saving rsi and rdi, which the Windows caller keeps
    # (callee-saved in its ABI, not in SysV); glibc's slow path (a thread's first access, a new TLS module) then
    # hands the game back rsi = 0 and it faults. TLS descriptors keep every register.
    local flags="-march=x86-64-v2 -mtune=generic -mtls-dialect=gnu2"
    sandboxed "$build" "$src" "$luau" "$imgui" -- cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_FLAGS="$flags" -DCMAKE_CXX_FLAGS="$flags" \
        -DVISE_BUILD_ADAPTERS=ON -DVISE_BUILD_CORE=ON -DVISE_BUILD_HOSTS=OFF -DVISE_BUILD_LUAU_PLUGIN=ON \
        -DVISE_BUILD_LUAU_TESTS=OFF -DVISE_BUILD_MENU_PLUGIN=ON -DVISE_IMGUI_DIR="$imgui" -DVISE_BUILD_PLUGINS=ON \
        -DVISE_BUILD_VFS_PLUGIN=ON -DVISE_BUILD_MNK_PLUGIN=OFF -DVISE_BUILD_TEXTURES_PLUGIN=OFF \
        -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DFETCHCONTENT_SOURCE_DIR_VISE_LUAU="$luau" >"$build.configure.log" 2>&1 \
        || die "VISE configure failed: $build.configure.log"
    sandboxed "$build" "$src" "$luau" "$imgui" -- cmake --build "$build" --target vise_linux_core_preload vise_luau_plugin vise_vfs_asi vise_console_asi vise_menu_linux \
        -j "$JOBS" >"$build.log" 2>&1 || die "VISE build failed: $build.log"
    local lib
    for lib in "$build/adapters/linux_preload/libvise_core.so" "$build/plugins/luau/libvise-luau.so" \
        "$build/plugins/vise-vfs/libvise-vfs.so" "$build/plugins/vise-console/libvise-console.so" \
        "$build/plugins/vise-menu/libvise-menu.so"; do
        if readelf --dyn-syms -W "$lib" | grep -q '__tls_get_addr'; then
            die "$lib still calls __tls_get_addr (the TLS dialect did not apply): it would clobber the game's rsi"
        fi
    done
    rm -rf "$dest" && mkdir -p "$dest/plugins" "$dest/profiles" "$dest/scripts"
    install -m 755 "$build/adapters/linux_preload/libvise_core.so" "$dest/libvise_core.so"
    install -m 755 "$build/plugins/luau/libvise-luau.so" "$dest/plugins/libvise-luau.so"
    install -m 755 "$build/plugins/vise-vfs/libvise-vfs.so" "$dest/plugins/libvise-vfs.so"
    # vise-console: ` opens VISE's native console (natives, memory reads, the log) on the overlay.
    install -m 755 "$build/plugins/vise-console/libvise-console.so" "$dest/plugins/libvise-console.so"
    # vise-menu: Insert opens VISE's menu (its own Dear ImGui, drawn through the host's interface).
    install -m 755 "$build/plugins/vise-menu/libvise-menu.so" "$dest/plugins/libvise-menu.so"
    install -m 644 "$imgui/LICENSE.txt" "$dest/LICENSE.imgui"
    # vise-vfs reads loose replacement files from mods/ and streamed assets from mods/stream/.
    mkdir -p "$dest/mods/stream"
    install -m 644 "$src/profiles/1.0.2.1.json" "$src/profiles/natives.1.0.2.1.json" "$dest/profiles/"
    install -m 644 "$src/LICENSE" "$dest/LICENSE"
    # Luau (MIT) and the Lua parts it carries (MIT), built into the Luau plugin.
    install -m 644 "$luau/LICENSE.txt" "$dest/LICENSE.luau"
    install -m 644 "$luau/lua_LICENSE.txt" "$dest/LICENSE.lua"
    printf '[vise]\ntick_hz = 60\nlog_level = info\nenable_luau_watch = true\n' >"$dest/vise.ini"
    local version=${VISE_TAG#v}
    python3 -I -c 'import json,sys; print(json.dumps({"schema": "vise.bundle_manifest.v1", "version": sys.argv[1],
        "platform": "linux-x64", "target_build": "1.0.2.1", "entry_proxy": "libvise_core.so",
        "core_library": "libvise_core.so", "bundled_plugins": ["plugins/libvise-luau.so", "plugins/libvise-vfs.so",
        "plugins/libvise-console.so", "plugins/libvise-menu.so"],
        "preserved_user_files": ["vise.ini"]}))' "$version" >"$dest/vise-bundle.json"
    entry vise VISE "$version" "$VISE_URL" "$VISE_COMMIT" "$VISE_BUILD"
}

wear() {
    local tgz="$CACHE/villain-wear-$WEAR_VERSION-linux-source.tar.gz" pkg="$CACHE/Villain-Wear-v$WEAR_VERSION-PengVIn.tar.gz"
    local src="$CACHE/villain-wear-$WEAR_VERSION" fur="$CACHE/villain-wear-$WEAR_VERSION-package"
    local target="$CACHE/build/villain-wear-$WEAR_VERSION" dest="$OUT/villain-wear"
    say "Villain Wear $WEAR_VERSION"
    fetch_file "$WEAR_SOURCE_URL" "$WEAR_SOURCE_SHA256" "$tgz"
    fetch_file "$WEAR_PACKAGE_URL" "$WEAR_PACKAGE_SHA256" "$pkg"
    unpack "$tgz" "$src"
    # The archive's Cargo.lock is the other port's whole workspace, which --locked refuses. Ours keeps only what
    # Villain Wear builds, each package at the version and checksum the archive's lock has.
    [[ -f $src/Cargo.lock.upstream ]] || mv "$src/Cargo.lock" "$src/Cargo.lock.upstream"
    python3 -I -c 'import sys, tomllib
up = {(p["name"], p["version"]): p.get("checksum") for p in tomllib.load(open(sys.argv[1], "rb"))["package"]}
for p in tomllib.load(open(sys.argv[2], "rb"))["package"]:
    if up.get((p["name"], p["version"]), "-") != p.get("checksum"):
        sys.exit("%s %s is not in the archive lock" % (p["name"], p["version"]))' \
        "$src/Cargo.lock.upstream" "$ROOT/tools/mods/villain-wear.Cargo.lock" || die "villain-wear.Cargo.lock: update it"
    install -m 644 "$ROOT/tools/mods/villain-wear.Cargo.lock" "$src/Cargo.lock"
    unpack "$pkg" "$fur" "Villain-Wear-v$WEAR_VERSION-PengVIn/villain-wear/villain-wear-meshpatch-fur"
    cargo_build "$src" "$target" -p villain-wear >"$target.log" 2>&1 || die "Villain Wear build failed: $target.log"
    rm -rf "$dest" && mkdir -p "$dest"
    install -m 755 "$target/release/libvillain_wear.so" "$dest/"
    local m="$src/mods/villain-wear"
    install -m 644 "$m/mod.toml" "$m/release-render.txt" "$m/README.md" "$m/NOTICE.md" "$m/NOTICE-Z-ROX.md" "$dest/"
    install -m 644 "$src/LICENSE" "$dest/LICENSE"
    install -m 644 "$src/THIRD-PARTY-LICENSES.txt" "$dest/THIRD-PARTY-LICENSES.txt"
    cp -r "$fur/villain-wear/villain-wear-meshpatch-fur" "$dest/"
    entry villain-wear "Villain Wear" "$WEAR_VERSION" "$WEAR_UPSTREAM" "$WEAR_SOURCE_SHA256"
}

nsfwear() {
    local src="$CACHE/nsfwear-$NSFWEAR_TAG" target="$CACHE/build/nsfwear-$NSFWEAR_TAG" dest="$OUT/nsfwear"
    say "NSFWear $NSFWEAR_TAG"
    fetch_git "$NSFWEAR_URL" "$NSFWEAR_TAG" "$NSFWEAR_COMMIT" "$src"
    cargo_build "$src" "$target" >"$target.log" 2>&1 || die "NSFWear build failed: $target.log"
    rm -rf "$dest" && mkdir -p "$dest"
    install -m 755 "$target/release/libnsfwear.so" "$dest/"
    install -m 644 "$src/dist/NSFWear/mod.toml" "$src/README.md" "$dest/"
    # NSFWear is GPL-3.0-or-later; its own licence file since 0.2.0.
    install -m 644 "$src/LICENSE" "$dest/LICENSE"
    entry nsfwear NSFWear "${NSFWEAR_TAG#v}" "${NSFWEAR_URL%.git}" "$NSFWEAR_COMMIT"
}

MANIFEST=()
mkdir -p "$CACHE/build" "$OUT"
vise
wear
nsfwear
python3 -I -c 'import json,sys; print(json.dumps([json.loads(m) for m in sys.argv[1:]], indent=1))' \
    "${MANIFEST[@]}" >"$OUT/bundled.json"
chmod -R go-w "$OUT"
say "mods in $OUT"
