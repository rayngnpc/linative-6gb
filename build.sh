#!/usr/bin/env bash
# Builds the port from a fresh clone. Everything goes into build/; the result is build/stage,
# laid out as the release tarball, and ./run.sh runs it from there.
#
# Usage:
#   ./build.sh                 build and stage
#   ./build.sh check           only check the tools and say what is missing
#
# Environment:
#   JOBS=N                     parallel jobs for cargo, ninja and cmake (default: nproc)
#   CARGO_TARGET_DIR=DIR       cargo's output (default: build/cargo)
#   DXC=FILE                   a dxc program to use instead of downloading the pinned release
#                              (only the build uses it: vkx compiles its frame generation with it)
#   DLSS_SDK, FSR_SDK          existing SDK checkouts holding the pinned commits
#                              (FSR_SDK may end in Kits/FidelityFX)
#   FSR4_ASSETS=DIR            prepared model assets (e.g. from the release tarball)
#   CARGO_NET_OFFLINE=true     cargo uses only its cache
#   The older names LARP_DLSS_SDK, LARP_FSR_SDK and LARP_FSR4_ASSETS still work.
#
# It downloads crates from crates.io, the DLSS and FidelityFX SDKs and DXC.
# It never downloads or reads game files. Running it again redoes only what changed.
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
BUILD="$ROOT/build"
STAGE="$BUILD/stage"
JOBS=${JOBS:-$(nproc 2>/dev/null || echo 4)}
TARGET=${CARGO_TARGET_DIR:-$BUILD/cargo}
unset CARGO_TARGET_DIR  # each build below names its own folder under $TARGET
DLSS_SDK=${DLSS_SDK:-${LARP_DLSS_SDK:-}}
FSR_SDK=${FSR_SDK:-${LARP_FSR_SDK:-}}
FSR4_ASSETS=${FSR4_ASSETS:-${LARP_FSR4_ASSETS:-}}

RUST_TOOLCHAIN=$(sed -n 's/^channel *= *"\(.*\)"/\1/p' "$ROOT/rust-toolchain.toml")
RUST_MIN=1.88

# Public SDK tags and their immutable commit IDs.
DLSS_REV=9981c6350dc58c0ce21f024fd65e31e851c31689
FSR_REV=7539ae8b6568ad29ed78a753404351daf3b5cca7

DXC_VERSION=v1.9.2609
DXC_URL=https://github.com/microsoft/DirectXShaderCompiler/releases/download/v1.9.2609/linux_dxc_2026_09_28.x86_x64.tar.gz
DXC_SHA256=96faadc7f5c282d2ffda49804beb4c3ee38127bc252b723234e3c5cdf7aa39a1

say() { printf '==> %s\n' "$*"; }
die() { printf 'build.sh: %s\n' "$*" >&2; exit 1; }

# 1. Tools

# need <what> <arch> <fedora> <debian>: one missing tool with its package names.
MISSING=()
need() { MISSING+=("$(printf '%-34s Arch: %-22s Fedora: %-22s Debian/Ubuntu: %s' "$1" "$2" "$3" "$4")"); }

check_tools() {
    local warn=()
    MISSING=()
    command -v git >/dev/null || need git git git git
    command -v curl >/dev/null || need curl curl curl curl
    command -v tar >/dev/null || need tar tar tar tar
    command -v patch >/dev/null || need "patch (vkx frame generation)" patch patch patch
    command -v sha256sum >/dev/null || need "sha256sum" coreutils coreutils coreutils
    command -v cc >/dev/null || command -v gcc >/dev/null || need "C compiler (cc)" base-devel gcc build-essential
    command -v c++ >/dev/null || command -v g++ >/dev/null || need "C++ compiler (c++)" base-devel gcc-c++ build-essential
    command -v nm >/dev/null || need "nm" binutils binutils binutils
    command -v pkg-config >/dev/null || command -v pkgconf >/dev/null || need pkg-config pkgconf pkgconf-pkg-config pkg-config
    if command -v pkg-config >/dev/null; then
        pkg-config --exists vulkan || need "Vulkan headers and loader" vulkan-devel vulkan-loader-devel libvulkan-dev
        pkg-config --exists zlib || need "zlib headers" zlib zlib-devel zlib1g-dev
    fi
    command -v ninja >/dev/null || need ninja ninja ninja-build ninja-build
    command -v cmake >/dev/null || need cmake cmake cmake cmake
    command -v bwrap >/dev/null || need "bwrap (builds the included mods without network)" bubblewrap bubblewrap bubblewrap
    command -v glslang >/dev/null || command -v glslangValidator >/dev/null || need "glslang (the FSR 4 sidecar)" glslang glslang glslang-tools
    command -v clang >/dev/null || need "clang (the vkx renderer)" clang clang clang
    command -v spirv-val >/dev/null || need "spirv-val (frame generation)" spirv-tools spirv-tools spirv-tools
    command -v glslc >/dev/null || need "glslc (vkx's GLSL)" shaderc glslc glslc
    if command -v pkg-config >/dev/null; then
        pkg-config --exists sdl3 || need "SDL3 (vkx's window)" sdl3 sdl3-devel libsdl3-dev
        pkg-config --exists libzstd || need "libzstd (vkx)" libzstd libzstd-devel libzstd-dev
        pkg-config --exists liburing || need "liburing (vkx)" liburing liburing-devel liburing-dev
    fi
    if command -v python3 >/dev/null; then
        python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' \
            || need "python3 3.11 or later" python python3 python3
        python3 -c 'import PySide6' 2>/dev/null \
            || warn+=("PySide6 (the launcher's window; its command line works without it): Arch: pyside6, Fedora: python3-pyside6, Debian/Ubuntu: python3-pyside6.qtwidgets")
    else
        need "python3 3.11 or later" python python3 python3
    fi
    if command -v rustup >/dev/null; then
        :
    elif command -v cargo >/dev/null && command -v rustc >/dev/null; then
        local v
        v=$(rustc --version | awk '{print $2}')
        if ! printf '%s\n%s\n' "$RUST_MIN" "$v" | sort -V -C; then
            need "Rust $RUST_MIN or later (rustc is $v)" rustup rustup rustup
        elif [[ $v != "$RUST_TOOLCHAIN" ]]; then
            warn+=("Rust $v, not the pinned $RUST_TOOLCHAIN (rust-toolchain.toml): it should work; with rustup the pinned one is used")
        fi
    else
        need "Rust (rustup, or cargo and rustc)" rustup rustup rustup
    fi
    command -v systemd-run >/dev/null || warn+=("systemd-run: runs bound the title's memory with it; without it they run unbounded")
    local w
    for w in "${warn[@]}"; do printf 'build.sh: note: %s\n' "$w" >&2; done
    if [[ ${#MISSING[@]} -gt 0 ]]; then
        printf 'build.sh: missing tools (with their package names):\n' >&2
        printf '  - %s\n' "${MISSING[@]}" >&2
        exit 1
    fi
}

# 2. Rust

rust() {
    if command -v rustup >/dev/null; then
        if ! rustup run "$RUST_TOOLCHAIN" rustc --version >/dev/null 2>&1; then
            say "rust: installing the pinned toolchain $RUST_TOOLCHAIN (rustup)"
            rustup toolchain install "$RUST_TOOLCHAIN" --profile minimal
        fi
        export RUSTUP_TOOLCHAIN=$RUST_TOOLCHAIN
    fi
    say "rust: $(rustc --version)"
}

# 3. The DirectX Shader Compiler: a build tool only. vkx compiles the GPUOpen frame generation's
# shaders with it; nothing of it goes into the stage.

dxc() {
    local dir="$BUILD/dxc"
    if [[ -n ${DXC:-} ]]; then
        [[ -x $DXC ]] || die "DXC=$DXC is not a program"
        local lib
        lib=$(cd -- "$(dirname -- "$DXC")/../lib" && pwd -P) || die "DXC=$DXC: no ../lib beside it"
        [[ -f $lib/libdxcompiler.so ]] || die "DXC=$DXC: no libdxcompiler.so in $lib"
        DXC_PROGRAM=$(realpath -- "$DXC") DXC_LIB=$lib
    else
        if [[ ! -f $dir/.complete ]]; then
            local tgz="$BUILD/dxc-$DXC_VERSION.tar.gz"
            if ! { [[ -f $tgz ]] && echo "$DXC_SHA256  $tgz" | sha256sum -c --status; }; then
                say "dxc: downloading the DirectX Shader Compiler $DXC_VERSION"
                curl -fsSL -o "$tgz.part" "$DXC_URL"
                echo "$DXC_SHA256  $tgz.part" | sha256sum -c --status || die "dxc $DXC_VERSION: checksum mismatch"
                mv "$tgz.part" "$tgz"
            fi
            rm -rf "$dir"
            mkdir -p "$dir"
            tar -xzf "$tgz" -C "$dir"
            touch "$dir/.complete"
        fi
        DXC_PROGRAM="$dir/bin/dxc" DXC_LIB="$dir/lib"
    fi
    rm -rf "$STAGE/lib/dxc"  # a stage from before 1.7.1 shipped its library
    say "dxc: $("$DXC_PROGRAM" --version 2>/dev/null | head -n 1 || echo "$DXC_PROGRAM")"
}

# Read the pinned objects, never the caller's working files. An SDK override
# can point inside a checkout (FSR_SDK normally ends in Kits/FidelityFX).
sdk_files() {
    local dest=$1 local_src=$2 url=$3 tag=$4 rev=$5; shift 5
    if [[ -f $dest/.revision && $(<"$dest/.revision") == "$rev" ]]; then
        if [[ $dest == "$BUILD/dlss" && -d $dest/lib/Linux_x86_64/rel ]] ||
           [[ $dest == "$BUILD/fsr" && -d $dest/Kits/FidelityFX/framegeneration/fsr3/internal ]]; then return 0; fi
    fi
    local work repo
    work=$(mktemp -d "$BUILD/sdk.XXXXXX")
    if [[ -n $local_src ]]; then
        repo=$(git -C "$local_src" rev-parse --show-toplevel) || die "not an SDK checkout: $local_src"
    else
        repo="$work/repo"
        git init -q "$repo"
        git -C "$repo" fetch -q --depth 1 "$url" "refs/tags/$tag"
        [[ $(git -C "$repo" rev-parse 'FETCH_HEAD^{commit}') == "$rev" ]] || die "unexpected commit for $tag"
    fi
    mkdir "$work/tree"
    git -C "$repo" archive "$rev" -- "$@" | tar -x -C "$work/tree"
    printf '%s\n' "$rev" >"$work/tree/.revision"
    rm -rf "$dest"
    mv "$work/tree" "$dest"
    rm -rf "$work"
}

upscaler_sdks() {
    say "DLSS v310.9.16 and FidelityFX SDK 2.4.0"
    sdk_files "$BUILD/dlss" "$DLSS_SDK" https://github.com/NVIDIA/DLSS.git \
        v310.9.16 "$DLSS_REV" include lib/Linux_x86_64/libnvsdk_ngx.a lib/Linux_x86_64/rel LICENSE.txt
    sdk_files "$BUILD/fsr" "$FSR_SDK" https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK.git \
        v2.4.0 "$FSR_REV" Kits/FidelityFX/{api,backend/vk,upscalers,framegeneration/fsr3/include,framegeneration/fsr3/internal,docs/license.md} 3rdpartynotice.md
    DLSS_SDK="$BUILD/dlss" FSR_SDK="$BUILD/fsr/Kits/FidelityFX"
    export DXC="$DXC_PROGRAM"
    "$DXC" --version >/dev/null || die "the frame generation shader compiler (dxc) failed to start"
    mkdir -p "$BUILD/licenses"
    cp "$DLSS_SDK/LICENSE.txt" "$BUILD/licenses/NVIDIA-RTX-SDK.txt"
    # The DLSS feature libraries (SR/FG/RR) the runner loads at runtime. Bundled so DLSS works
    # without a system model folder (the Linux driver installs none). The launcher points
    # NATIV64_VKX_DLSS_PATH at lib/dlss. DLSS 5's nvngx_dlssnr.dll is NOT here: a user drop-in.
    mkdir -p "$STAGE/lib/dlss"
    cp "$DLSS_SDK"/lib/Linux_x86_64/rel/libnvidia-ngx-dlss*.so.* "$STAGE/lib/dlss/"
    cp "$FSR_SDK/docs/license.md" "$BUILD/licenses/FidelityFX-SDK.md"
    cp "$BUILD/fsr/3rdpartynotice.md" "$BUILD/licenses/FidelityFX-third-party.md"
    cp "$ROOT/vkx-native/sdk/fsr-compat/LICENSE-AMD" "$BUILD/licenses/FSR3-MIT.txt"
}

fsr4() {
    local dest="$STAGE/lib/fsr4" assets=$FSR4_ASSETS list="$BUILD/fsr4-assets.sha256"
    cmake -G Ninja -S "$ROOT/fsr4-sidecar" -B "$BUILD/fsr4-sidecar" -DCMAKE_BUILD_TYPE=Release
    cmake --build "$BUILD/fsr4-sidecar" --parallel "$JOBS"
    ctest --test-dir "$BUILD/fsr4-sidecar" --output-on-failure
    mkdir -p "$dest"
    install -m755 "$BUILD/fsr4-sidecar/liblarp_fsr4.so" "$dest/"
    python3 -I "$ROOT/scripts/fsr4-assets.py" >"$list"
    install -m644 "$list" "$dest/assets.sha256"
    rm -rf "$dest/assets"
    if [[ -n $assets ]]; then
        local sum path
        while read -r sum path; do
            install -Dm644 "$assets/$path" "$dest/assets/$path"
        done <"$list"
        (cd "$dest/assets" && sha256sum --quiet -c ../assets.sha256)
    else
        say "No prepared model assets: FSR 4 (experimental) needs assets from the release."
    fi
    cp "$ROOT/fsr4-sidecar/LICENSE" "$BUILD/licenses/fsr4-sidecar-GPL-3.0.txt"
    cp "$ROOT"/licenses/AMD-FidelityFX-SDK-*.md "$BUILD/licenses/"
}

# 4. The vkx renderer (direct Vulkan), a static archive nativ64-vkx links.

vkx() {
    local bld="$BUILD/vkx-native"
    say "vkx: libvkx.a (clang, NGX and GPUOpen frame generation)"
    local revision
    revision=$(git -C "$ROOT" rev-parse --short=12 HEAD 2>/dev/null || tr -d '[:space:]' <"$ROOT/VERSION")
    cmake -S "$ROOT/vkx-native" -B "$bld" -G Ninja \
        -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release \
        -DVKX_SOURCE_REVISION="$revision" -DVKX_DLSS_SDK_DIR="$BUILD/dlss" -DVKX_AMD_FG_SDK="$FSR_SDK" -DVKX_FG_DXC="$DXC_PROGRAM"
    cmake --build "$bld" --target vkx --parallel "$JOBS"
}

# 5. nativ64-run

cargo_config() {  # cargo_config <file>: rustflags and build variables
    local file=$1
    local cargo_home=${CARGO_HOME:-$HOME/.cargo}
    # No path of this machine in the binary: source paths are written relative to the tree.
    cat >"$file" <<EOF
# Written by build.sh.
[target.x86_64-unknown-linux-gnu]
rustflags = ["--remap-path-prefix=$ROOT=.", "--remap-path-prefix=$cargo_home=cargo-home"]

[env]
# The vkx renderer's static archive, built by vkx() from the vkx-native component.
VKX_NATIVE_LIB_DIR = "$BUILD/vkx-native"
EOF
}

# The runner sits in the stage as in a checkout's target folder, where the launcher looks:
# nativ64/target/larp/release/nativ64-run (the folder keeps its old name).
RUNNER_TREE=larp

# The launcher run from the checkout (nativ64/launcher) and its tests look for the binary in
# nativ64/target/larp/release: a link to the staged one.
checkout_link() {
    mkdir -p "$ROOT/nativ64/target/$RUNNER_TREE/release"
    ln -sfn "$STAGE/nativ64/target/$RUNNER_TREE/release/nativ64-run" "$ROOT/nativ64/target/$RUNNER_TREE/release/nativ64-run"
}

runner() {
    local config="$BUILD/cargo-vkx.toml" features=vkx,owner-durables
    cargo_config "$config"
    say "nativ64-run ($features): cargo build -j $JOBS"
    (cd "$ROOT/nativ64" && cargo --config "$config" build --locked --release -j "$JOBS" \
        -p nativ64-loader --bin nativ64-run --features "$features" --target-dir "$TARGET/$RUNNER_TREE")
    mkdir -p "$STAGE/nativ64/target/$RUNNER_TREE/release"
    install -m 755 "$TARGET/$RUNNER_TREE/release/nativ64-run" "$STAGE/nativ64/target/$RUNNER_TREE/release/nativ64-run"
    checkout_link
}

# 5b. The mods the launcher includes (VISE, Villain Wear, NSFWear), built from the pins in nativ64/tools/mods/build-mods.sh with no
# network once their sources are fetched (the first run downloads them). Moving to a newer upstream release is a change to those pins.

mods() {
    say "mods: nativ64/tools/mods/build-mods.sh"
    JOBS=$JOBS "$ROOT/nativ64/tools/mods/build-mods.sh" "$STAGE/nativ64/target/$RUNNER_TREE/release/mods"
    mkdir -p "$STAGE/licenses"
    local m="$STAGE/nativ64/target/$RUNNER_TREE/release/mods"
    cp "$m/vise/LICENSE" "$STAGE/licenses/VISE-MIT.txt"
    cp "$m/vise/LICENSE.luau" "$STAGE/licenses/Luau-MIT.txt"
    cp "$m/vise/LICENSE.lua" "$STAGE/licenses/Luau-Lua-MIT.txt"
    cp "$m/vise/LICENSE.imgui" "$STAGE/licenses/DearImGui-MIT.txt"
    cp "$m/villain-wear/LICENSE" "$STAGE/licenses/VillainWear-GPL-3.0.txt"
    cp "$m/villain-wear/THIRD-PARTY-LICENSES.txt" "$STAGE/licenses/VillainWear-THIRD-PARTY-LICENSES.txt"
    cp "$m/nsfwear/LICENSE" "$STAGE/licenses/NSFWear-GPL-3.0.txt"
}

# 6. The launcher, the run scripts and the licences

stage_rest() {
    local n="$STAGE/nativ64"
    # Do not carry retired binaries or loose crate data into a new package.
    local t
    for t in "$n"/target/*; do
        [[ ${t##*/} == "$RUNNER_TREE" ]] || rm -rf "$t"
    done
    # Libraries of the engine 1.7.1 dropped, from an older stage.
    rm -rf "$STAGE/lib/vkd3d" "$STAGE/lib/dxc" "$STAGE/lib/dxil-spirv"
    rm -rf "$n/crates" "$n/launcher.new"
    mkdir -p "$STAGE/scripts" "$STAGE/licenses"
    cp -R "$ROOT/nativ64/launcher" "$n/launcher.new"
    rm -rf "$n/launcher.new/tests"
    find "$n/launcher.new" -name __pycache__ -type d -prune -exec rm -rf {} +
    rm -rf "$n/launcher"
    mv "$n/launcher.new" "$n/launcher"
    # Release builds supply the canonical HTTPS project for user-initiated support and update links.
    if [[ -n ${NATIV64_RELEASE_PROJECT:-} ]]; then
        [[ $NATIV64_RELEASE_PROJECT =~ ^https://[a-zA-Z0-9.-]+/[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+$ ]] || die "invalid release project URL"
        printf '%s\n' "$NATIV64_RELEASE_PROJECT" >"$n/launcher/nativ64_launcher/release-site.txt"
    fi
    # Optional pre-staged provider installation. Keep every provider beside the
    # actual runner so --check, Play and AppImage discovery use the same path.
    # Do not keep providers from a previous build when making a source-only installation.
    rm -rf -- "${n:?}/target/larp/release/lib/"{xess,xefg,d4r,radeon-fg,anr-fg}
    if [[ -n ${NATIV64_PROVIDER_STAGE:-} ]]; then
        local provider folder
        for provider in xess xefg d4r radeon-fg anr-fg; do
            folder="$NATIV64_PROVIDER_STAGE/$provider"
            [[ -f $folder/SHA256SUMS && ! -L $folder ]] || die "missing $provider manifest"
            [[ -z $(find "$folder" ! -type f ! -type d -print -quit) ]] || die "invalid $provider files"
            (cd "$folder" && sha256sum --quiet -c SHA256SUMS) || die "$provider checksum failure"
            mkdir -p "$n/target/larp/release/lib"
            cp -a "$folder" "$n/target/larp/release/lib/"
        done
        [[ -d ${NATIV64_PROVIDER_NOTICES:-} ]] || die "provider license folder missing"
        cp -a "$NATIV64_PROVIDER_NOTICES/." "$STAGE/licenses/"
    fi
    install -m 755 "$ROOT/packaging/run.sh" "$STAGE/run.sh"
    rm -f "${STAGE:?}/owned-addons.txt"
    install -m 755 "$ROOT/scripts/run-title.sh" "$STAGE/scripts/run-title.sh"
    # DualSense effects and touchpad access (docs/launcher.md, PlayStation pads).
    mkdir -p "$STAGE/udev"
    install -m 644 "$ROOT/nativ64/udev/70-nativ64-dualsense.rules" "$STAGE/udev/70-nativ64-dualsense.rules"
    cp "$ROOT/packaging/README.md" "$STAGE/README.md"
    cp "$ROOT/README.md" "$STAGE/GUIDE.md"
    cp "$ROOT/LICENSE" "$STAGE/LICENSE"
    cp "$ROOT/LICENSES.md" "$STAGE/LICENSES.md"
    cp "$ROOT/VERSION" "$STAGE/VERSION"
    cp "$ROOT/RELEASE-NOTES.md" "$STAGE/RELEASE-NOTES.md"
    cp "$ROOT/nativ64/LICENSE-MIT" "$STAGE/licenses/nativ64-MIT.txt"
    cp "$ROOT/nativ64/LICENSE-APACHE" "$STAGE/licenses/nativ64-Apache-2.0.txt"
    cp "$ROOT/nativ64/THIRD_PARTY.md" "$STAGE/licenses/nativ64-THIRD_PARTY.md"
    cp "$ROOT/nativ64/crates/nativ64-title/assets/fonts/DejaVu-LICENSE" "$STAGE/licenses/DejaVu-LICENSE.txt"
    cp "$BUILD"/licenses/* "$STAGE/licenses/" 2>/dev/null || true
}

main() {
    local cmd=build
    while [[ $# -gt 0 ]]; do
        case $1 in
            check) cmd=check; shift ;;
            -h|--help) sed -n '2,21p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
            *) die "unknown argument: $1 (see ./build.sh --help)" ;;
        esac
    done
    check_tools
    if [[ $cmd == check ]]; then
        echo "build.sh: every tool is there"
        exit 0
    fi
    mkdir -p "$BUILD" "$STAGE"
    rust
    dxc
    upscaler_sdks
    fsr4
    vkx
    runner
    mods
    stage_rest
    say "staged in build/stage; start it with ./run.sh (./run.sh --self-check checks it without game files)"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then main "$@"; fi
