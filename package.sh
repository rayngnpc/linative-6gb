#!/usr/bin/env bash
# Makes the release tarball from build/stage (run ./build.sh first):
#
#   dist/nativ64-linux-<version>-x86_64.tar.zst
#
# It holds what build/stage holds (nativ64-run with vkx, the DLSS libraries, the FSR 4 sidecar,
# the frame generation providers, the launcher, run.sh, the licences) plus, in lib/deps, every
# library the binaries need that is not part of glibc, the graphics driver or the Vulkan loader.
# BUILD-INFO records the version, the commit and the glibc the binaries need.
#
# Build paths can end up in the binaries (assert messages, panic locations). So a release is
# built from a clone in a folder without a personal name in it, for example:
#   git clone <repository> /var/tmp/nativ64-release && cd /var/tmp/nativ64-release
#   CARGO_TARGET_DIR=/var/tmp/nativ64-target ./build.sh && ./package.sh
# package.sh stops if a file holds the home folder's path or the user name as a folder name.
# PACKAGE_FORBID="..." adds strings no file may hold; PACKAGE_ALLOW_PATHS=1 makes a tarball
# anyway (for a local test).
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
STAGE="$ROOT/build/stage"
VERSION=$(tr -d '[:space:]' <"$ROOT/VERSION")
NAME="nativ64-linux-$VERSION-x86_64"
DIST="$ROOT/dist"

die() { printf 'package.sh: %s\n' "$*" >&2; exit 1; }

# NVIDIA's DLSS 5 neural rendering library is a user drop-in, never bundled: it is NVIDIA's
# binary with no redistribution license. Refuse the file anywhere in the stage.
[[ -z $(find "$STAGE" -iname 'owned-addons.txt' -print -quit) ]] || die "stale local settings in stage: rebuild first"
if find "$STAGE" -name 'nvngx_dlssnr.dll' 2>/dev/null | grep -q .; then
    die "nvngx_dlssnr.dll is staged; the DLSS 5 library is a user drop-in, never bundled"
fi

for f in run.sh nativ64/target/larp/release/nativ64-run nativ64/launcher/nativ64-launcher scripts/run-title.sh; do
    [[ -e $STAGE/$f ]] || die "build/stage/$f is missing: run ./build.sh first"
done
for f in lib/vkd3d lib/dxc lib/dxil-spirv nativ64/target/shader-replace nativ64/target/larp-diag; do
    [[ ! -e $STAGE/$f ]] || die "build/stage/$f is from the engine 1.7.1 dropped: rebuild with ./build.sh"
done
# Do not release a source-only build or a partial model catalog.
[[ -f $STAGE/lib/fsr4/liblarp_fsr4.so ]] || die "missing upscaler sidecar"
(cd "$STAGE/lib/fsr4/assets" && python3 -I "$ROOT/scripts/fsr4-assets.py" | sha256sum --quiet -c -) || die "rebuild with FSR4_ASSETS pointing to the release assets"
for t in zstd objdump ldd file; do command -v $t >/dev/null || die "$t is missing"; done

work="$ROOT/build/package"
rm -rf "$work"
dir="$work/$NAME"
mkdir -p "$dir"
cp -a "$STAGE/." "$dir/"
find "$dir" -name __pycache__ -type d -prune -exec rm -rf {} +

# The ELF files of the tree.
mapfile -t elves < <(find "$dir" -type f -exec file {} + | grep -E ':.*ELF' | cut -d: -f1 | sort)

# Libraries the system provides: glibc's, the graphics driver's, the Vulkan loader, Wayland's.
system_lib() {
    case $1 in
        linux-vdso.so*|ld-linux*|libc.so*|libm.so*|libpthread.so*|libdl.so*|librt.so*|libresolv.so*|\
        libutil.so*|libanl.so*|libnss_*|libBrokenLocale.so*|libmvec.so*|\
        libvulkan.so*|libGL*|libEGL*|libnvidia*|libdrm*|libwayland-*|libxkbcommon*|libX11*|libxcb*) return 0 ;;
    esac
    return 1
}

# Every library the ELF files need that the tree does not hold and the system does not provide.
# Only take generic x86-64 builds. The packager's own libraries may require AVX-512.
sys="$ROOT/build/tar-deps"
mkdir -p "$dir/lib/deps"
python3 -I "$ROOT/scripts/arch-packages.py" --cache "$ROOT/build/appimage/packages" --dest "$sys" \
    libgcc libstdc++ libgomp brotli zlib zstd sdl3 liburing libdecor openssl openssl-3 >"$ROOT/build/tar-deps.txt"
# The Radeon interpolation provider verifies its files via dlopen, not DT_NEEDED.
if [[ -d $dir/nativ64/target/larp/release/lib/radeon-fg ]]; then
    install -Dm755 "$sys/usr/lib/libcrypto.so.3" "$dir/lib/provider-deps/libcrypto.so.3"
    cp -a "$sys/usr/share/licenses/openssl-3" "$dir/licenses/openssl-3"
fi
declare -A own=()
while IFS= read -r f; do own[$(basename -- "$f")]=1; done < <(find "$dir" \( -type f -o -type l \) -name '*.so*')
for e in "${elves[@]}"; do
    while read -r soname arrow path _; do
        [[ $arrow == "=>" && -n $path && -f $path ]] || continue
        soname=$(basename -- "$soname")
        system_lib "$soname" && continue
        [[ -n ${own[$soname]:-} ]] && continue
        if [[ ! -e $dir/lib/deps/$soname ]]; then
            path="$sys/usr/lib/$soname"
            [[ -f $path ]] || die "missing generic package for $soname"
            cp -L "$path" "$dir/lib/deps/$soname"
            echo "bundled: $soname (from $path)"
        fi
    done < <(ldd "$e" 2>/dev/null)
done
rmdir "$dir/lib/deps" 2>/dev/null || true

# The newest GLIBC_x.y any ELF file asks for.
glibc=$(objdump -T "${elves[@]}" 2>/dev/null | grep -o 'GLIBC_[0-9.]*' | sed 's/GLIBC_//' | sort -V -u | tail -n 1)
commit=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)
dirty=$(git -C "$ROOT" status --porcelain --untracked-files=no 2>/dev/null | head -n 1)
{
    echo "nativ64-linux $VERSION"
    echo "commit: $commit${dirty:+ (with uncommitted changes)}"
    echo "architecture: x86_64 Linux"
    echo "glibc needed: $glibc or later"
    echo "rust: $(rustc --version 2>/dev/null || echo unknown)"
    echo "nativ64-run: vkx"
    echo "licences: GPL-3.0-or-later and component terms including NVIDIA RTX SDKs (see LICENSES.md)"
} >"$dir/BUILD-INFO"

# No path of the build machine in any file.
leaks=()
# PACKAGE_FORBID: more strings no file may hold, separated by spaces.
for p in "$HOME" "/$(id -un)/" ${PACKAGE_FORBID:-}; do
    [[ -n $p && $p != / ]] || continue
    while IFS= read -r f; do leaks+=("$(realpath --relative-to="$dir" "$f"): holds $p"); done \
        < <(grep -rlaF -- "$p" "$dir" || true)
done
if [[ ${#leaks[@]} -gt 0 ]]; then
    printf 'package.sh: build-machine paths in the tarball:\n' >&2
    printf '  %s\n' "${leaks[@]}" >&2
    if [[ ${PACKAGE_ALLOW_PATHS:-0} != 1 ]]; then
        die "build in folders without a personal name (see the top of package.sh), or set PACKAGE_ALLOW_PATHS=1 for a local test"
    fi
    echo "package.sh: PACKAGE_ALLOW_PATHS=1: made anyway" >&2
fi

mkdir -p "$DIST"
out="$DIST/$NAME.tar.zst"
mtime=$(git -C "$ROOT" log -1 --format=%ct 2>/dev/null || date +%s)
tar --sort=name --owner=0 --group=0 --numeric-owner --mtime="@$mtime" -C "$work" -cf - "$NAME" \
    | zstd -q -19 -T"${JOBS:-8}" -f -o "$out"
(cd "$DIST" && sha256sum "$NAME.tar.zst" >"$NAME.tar.zst.sha256")
echo "$out"
echo "size: $(du -h "$out" | cut -f1) ($(du -sh "$dir" | cut -f1) unpacked); glibc $glibc or later"
