#!/usr/bin/env bash
# Makes the AppImage from the tree package.sh unpacked (./build.sh, ./package.sh, then this):
#
#   dist/nativ64-linux-<version>-x86_64.AppImage
#
# The tarball leaves glibc, Python and PySide6 to the system. The AppImage carries them too: glibc
# with its loader, Python with its standard library, PySide6 with the Qt libraries and plugins the
# launcher's window uses, the Vulkan loader, and every library those and nativ64-run need. They
# come from Arch Linux's packages, built for any x86-64 CPU (scripts/arch-packages.py downloads
# and checks them), never from the build machine, whose distribution may build for newer CPUs only.
# The graphics driver and libGL/libEGL stay the system's. nativ64-run and Python start through the
# AppImage's own loader (a small script stands in place of each), so the system's glibc may be
# older than the AppImage's.
#
#   ./appimage.sh [PACKAGE_DIR]    default: build/package/<name>, which package.sh leaves
#
# APPIMAGE_RUNTIME=FILE takes the AppImage runtime from FILE instead of downloading the pinned one;
# ARCH_MIRROR picks the Arch mirror. Needs mksquashfs (squashfs-tools), python3 3.11 or later,
# tar with zstd, file and curl.
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
VERSION=$(tr -d '[:space:]' <"$ROOT/VERSION")
NAME="nativ64-linux-$VERSION-x86_64"
PKG=${1:-$ROOT/build/package/$NAME}
DIST="$ROOT/dist"
# The AppImage project's runtime (github.com/AppImage/type2-runtime), release 20251108. It mounts
# the image with FUSE and needs no libfuse on the system, only fusermount3 or fusermount.
RUNTIME_URL=https://github.com/AppImage/type2-runtime/releases/download/20251108/runtime-x86_64
RUNTIME_SHA256=2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d

die() { printf 'appimage.sh: %s\n' "$*" >&2; exit 1; }

[[ -x $PKG/run.sh && -f $PKG/BUILD-INFO ]] || die "no package at $PKG: run ./package.sh first"
for t in mksquashfs file python3 zstd; do command -v $t >/dev/null || die "$t is missing"; done
python3 -I -c 'import sys; sys.exit(sys.version_info < (3, 11))' || die "python3 3.11 or later is needed"

# The Arch packages that hold every file the AppImage takes. Only these are unpacked, not their
# dependencies; a library missing here stops the build by name.
ARCH_PACKAGES=(
    glibc libgcc libstdc++ libgomp
    python bzip2 expat gdbm libffi mpdecimal ncurses openssl openssl-3 readline sqlite xz zlib zstd
    pyside6 shiboken6 qt6-base qt6-svg
    brotli dbus double-conversion fontconfig freetype2 glib2 graphite harfbuzz icu libb2
    libjpeg-turbo libpng md4c pcre2 systemd-libs liburing util-linux-libs libdecor
    wayland libxkbcommon libxkbcommon-x11 libx11 libxau libxcb libxdmcp libice libsm libxcursor
    libxext libxfixes libxi libxrandr libxrender libxss xcb-util xcb-util-cursor xcb-util-image
    xcb-util-keysyms xcb-util-renderutil xcb-util-wm
    sdl3 vulkan-icd-loader
)

work="$ROOT/build/appimage"
app_dir="$work/AppDir"
sys="$work/sysroot"
rm -rf "$app_dir" "$sys"
mkdir -p "$app_dir"
python3 -I "$ROOT/scripts/arch-packages.py" --cache "$work/packages" --dest "$sys" "${ARCH_PACKAGES[@]}" \
    >"$work/packages.txt" || die "could not unpack the Arch packages"
sysld="$sys/usr/lib/ld-linux-x86-64.so.2"
rt="$app_dir/runtime"
mkdir -p "$rt/lib" "$rt/bin"

# The release's tree, as hard links where the file system allows (nothing below writes into a
# linked file: changed files are replaced).
cp -al "$PKG/." "$app_dir/app/" 2>/dev/null || cp -a "$PKG/." "$app_dir/app/"
app="$app_dir/app"
# lib/deps holds the tarball's generic libraries; here runtime/lib has them.
rm -rf -- "${app:?}/lib/deps"

# Libraries the AppImage leaves to the system: the graphics driver's, the GL dispatch libraries,
# and glibc's own (copied whole below). The Vulkan loader is bundled: nativ64-run calls Vulkan 1.4
# functions that older loaders (Ubuntu 24.04's 1.3.275) do not export, and the loader reads the
# system's driver manifests (/usr/share/vulkan/icd.d, /etc/vulkan/icd.d, $XDG_DATA_DIRS) like the
# system's own loader would.
system_lib() {
    case $1 in
        linux-vdso.so*|ld-linux*|libc.so*|libm.so*|libmvec.so*|libpthread.so*|libdl.so*|librt.so*|\
        libresolv.so*|libutil.so*|libanl.so*|libnss_*|libBrokenLocale.so*|libc_malloc_debug.so*|\
        libthread_db.so*|libmemusage.so*|libpcprofile.so*) return 0 ;;
        libGL.so*|libGLX*|libEGL*|libGLdispatch*|libOpenGL*|libGLES*|libnvidia*|\
        libcuda*|libdrm*|libgbm*) return 0 ;;
    esac
    return 1
}

# The release's own libraries (the upscalers and frame generation providers): never a copy
# in runtime/lib, which comes first in the library path.
declare -A own=()
own_dirs=""
while IFS= read -r f; do
    own[$(basename -- "$f")]=1
    own_dirs+=":$(dirname -- "$f")"
done < <(find "$app" \( -type f -o -type l \) -name '*.so*')

# bundle_libs <elf>...: every library the files need, from the Arch packages into runtime/lib.
# A library found anywhere else (on the build machine) or not at all stops the build.
bundle_libs() {
    local e soname arrow path
    for e in "$@"; do
        while read -r soname arrow path _; do
            [[ $arrow == "=>" ]] || continue
            soname=$(basename -- "$soname")
            system_lib "$soname" && continue
            [[ -n ${own[$soname]:-} ]] && continue
            [[ $path == "$sys"/* && -f $path ]] \
                || die "$(basename -- "$e") needs $soname, which no package of ARCH_PACKAGES holds (found: $path)"
            [[ -e $rt/lib/$soname ]] || cp -L "$path" "$rt/lib/$soname"
        done < <("$sysld" --library-path "$sys/usr/lib$own_dirs" --list "$e" 2>&1)
    done
}

# glibc: its loader and libraries.
cp -L "$sysld" "$rt/lib/ld-linux-x86-64.so.2"
for l in libc.so.6 libm.so.6 libmvec.so.1 libpthread.so.0 libdl.so.2 librt.so.1 libresolv.so.2 \
         libutil.so.1 libanl.so.1; do
    [[ -e $sys/usr/lib/$l ]] && cp -L "$sys/usr/lib/$l" "$rt/lib/$l"
done
glibc=$("$sysld" --version | awk 'NR == 1 { sub(/\.$/, "", $NF); print $NF }')

# Python: the interpreter, its standard library without the parts the launcher never uses, and
# PySide6's QtCore, QtGui, QtWidgets and QtSvg (the launcher's icons) with shiboken6.
stdlib=$(find "$sys/usr/lib" -maxdepth 1 -type d -name 'python3.*' | sort -V | tail -n 1)
pyver=${stdlib##*/python}
dynload="$stdlib/lib-dynload"
site="$stdlib/site-packages"
py_bin="$sys/usr/bin/python$pyver"
[[ -x $py_bin && -d $site/PySide6 ]] || die "no Python with PySide6 in the Arch packages"
pylib="$rt/lib/python$pyver"
mkdir -p "$pylib"
tar -C "$stdlib" --exclude=./site-packages --exclude=./test --exclude=./idlelib --exclude=./tkinter \
    --exclude=./turtledemo --exclude=./ensurepip --exclude='./config-*' --exclude=./lib-dynload \
    -cf - . | tar -C "$pylib" -xf -
mkdir -p "$pylib/lib-dynload" "$pylib/site-packages"
for m in "$dynload"/*.so; do
    case ${m##*/} in _tkinter*|_test*|xxlimited*|_xxtestfuzz*|_ctypes_test*) continue ;; esac
    cp -a "$m" "$pylib/lib-dynload/"
done
cp -a "$site/PySide6" "$site/shiboken6" "$pylib/site-packages/"
(
    cd "$pylib/site-packages/PySide6"
    for m in Qt*.so; do
        case $m in QtCore.*|QtGui.*|QtWidgets.*|QtSvg.*) ;; *) rm -f -- "$m" ;; esac
    done
    rm -rf -- include typesystems glue scripts *.pyi lupdate* *designer* Qt*.pyi
)
cp -L "$py_bin" "$rt/bin/python$pyver"

# Qt's plugins, at the same place relative to libQt6Core as in the package: Qt finds its plugins
# from its own library's folder.
qt_plugins="$sys/usr/lib/qt6/plugins"
plugin_rel=qt6/plugins
[[ -d $qt_plugins && -f $sys/usr/lib/libQt6Core.so.6 ]] || die "no Qt in the Arch packages"
plugins=(
    platforms/libqwayland.so platforms/libqxcb.so platforms/libqoffscreen.so platforms/libqminimal.so
    platformthemes/libqxdgdesktopportal.so
    platforminputcontexts/libcomposeplatforminputcontextplugin.so
    platforminputcontexts/libibusplatforminputcontextplugin.so
    imageformats/libqgif.so imageformats/libqico.so imageformats/libqjpeg.so imageformats/libqsvg.so
    iconengines/libqsvgicon.so
    wayland-decoration-client/libbradient.so
    wayland-graphics-integration-client/libqt-plugin-wayland-egl.so
    wayland-shell-integration/libxdg-shell.so wayland-shell-integration/libwl-shell-plugin.so
    wayland-shell-integration/libfullscreen-shell-v1.so
    xcbglintegrations/libqxcb-egl-integration.so xcbglintegrations/libqxcb-glx-integration.so
)
for p in "${plugins[@]}"; do
    [[ -f $qt_plugins/$p ]] || { [[ $p == platforms/libqwayland.so || $p == platforms/libqxcb.so ]] && die "no Qt plugin $p"; continue; }
    mkdir -p "$rt/lib/$plugin_rel/${p%/*}"
    cp -L "$qt_plugins/$p" "$rt/lib/$plugin_rel/$p"
done

# The libraries all of that needs, and those nativ64-run and the other release
# libraries need.
mapfile -t rt_elves < <(find "$rt" -type f -exec file {} + | grep -E ':.*ELF' | cut -d: -f1 | sort)
mapfile -t app_elves < <(find "$app" -type f -exec file {} + | grep -E ':.*ELF' | cut -d: -f1 | sort)
bundle_libs "${rt_elves[@]}" "${app_elves[@]}"
# What the runner opens by name at run time: the Wayland and X11 client libraries, xkbcommon.
for l in libwayland-client.so.0 libwayland-cursor.so.0 libwayland-egl.so.1 libxkbcommon.so.0 \
         libxcb.so.1 libX11.so.6 libX11-xcb.so.1 libXi.so.6 libXext.so.6 libXcursor.so.1 \
         libXrandr.so.2 libXfixes.so.3 libXrender.so.1 libXss.so.1 libdecor-0.so.0; do
    [[ -f $sys/usr/lib/$l ]] || die "no $l in the Arch packages"
    [[ -e $rt/lib/$l ]] || { cp -L "$sys/usr/lib/$l" "$rt/lib/$l"; bundle_libs "$rt/lib/$l"; }
done
# The licences of what came from the packages.
mkdir -p "$app_dir/licenses"
cp -a "$sys/usr/share/licenses/." "$app_dir/licenses/"

# Arch's Qt and xz packages install absolute license symlinks. Resolve them
# inside this sysroot, not against the host that builds or mounts the image.
while IFS= read -r -d '' link; do
    target=$(readlink -- "$link")
    [[ $target == /* ]] || continue
    case $target in
        /usr/share/licenses/*|/usr/share/doc/*) ;;
        *) die "unexpected license link: $target" ;;
    esac
    resolved=$(realpath -e -- "$sys$target") || die "missing license: $target"
    [[ $resolved == "$sys/usr/share/"* ]] || die "license outside sysroot: $target"
    unlink -- "$link"
    cp -a -- "$resolved" "$link"
done < <(find "$app_dir/licenses" -type l -print0)

# Python and each nativ64-run start through the bundled loader.
cat >"$rt/bin/python3" <<EOF
#!/bin/sh
# Python with the AppImage's own glibc and libraries (appimage.sh).
bin=\$(cd -- "\$(dirname -- "\$0")" && pwd -P)
exec "\$bin/../lib/ld-linux-x86-64.so.2" --library-path "\$bin/../lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}" \\
    --argv0 "\$bin/python3" "\$bin/python$pyver" "\$@"
EOF
chmod 755 "$rt/bin/python3"
for run in "$app"/nativ64/target/*/release/nativ64-run; do
    [[ -f $run ]] || continue
    dir=$(dirname -- "$run")
    mv -- "$run" "$dir/nativ64-run.bin"
    to_rt=$(realpath --relative-to="$dir" "$rt")
    {
        echo '#!/bin/sh'
        echo "# nativ64-run with the AppImage's own glibc (appimage.sh); nativ64-run.bin is the program,"
        echo "# sha256 $(sha256sum "$dir/nativ64-run.bin" | cut -c1-64). /proc/self/exe names the loader,"
        echo "# so NATIV64_SELF_EXE names this file, the runner's place in the release."
        echo 'here=$(cd -- "$(dirname -- "$0")" && pwd -P)'
        echo "NATIV64_SELF_EXE=\$here/nativ64-run exec \"\$here/$to_rt/lib/ld-linux-x86-64.so.2\" \\"
        echo "    --library-path \"\$here/$to_rt/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}\" \\"
        echo '    --argv0 "$here/nativ64-run" "$here/nativ64-run.bin" "$@"'
    } >"$run"
    chmod 755 "$run"
    touch -r "$dir/nativ64-run.bin" "$run"
done

# The launcher's compiled modules: the image is read-only, so Python could not write them.
"$rt/bin/python3" -I -m compileall -q --invalidation-mode unchecked-hash -s "$app" "$app/nativ64/launcher" >/dev/null

cat >"$app_dir/AppRun" <<'EOF'
#!/usr/bin/env bash
# The AppImage's entry: the release's run.sh with the AppImage's Python and glibc.
set -euo pipefail
appdir=$(cd -- "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")" && pwd -P)
export NATIV64_APPIMAGE_RUNTIME=$appdir/runtime
export NATIV64_PYTHON=$appdir/runtime/bin/python3
# The launcher's menu entry starts the AppImage file, not a path inside its mount.
if [[ -n ${APPIMAGE:-} ]]; then
    export NATIV64_LAUNCHER_SCRIPT=${NATIV64_LAUNCHER_SCRIPT:-$APPIMAGE}
fi
exec "$appdir/app/run.sh" "$@"
EOF
chmod 755 "$app_dir/AppRun"

cat >"$app_dir/nativ64-launcher.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=nativ64 launcher
Comment=Pick settings and start the native Linux port
Exec=AppRun
Icon=nativ64-launcher
Terminal=false
Categories=Game;
X-AppImage-Version=$VERSION
EOF
cat >"$app_dir/nativ64-launcher.svg" <<'EOF'
<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">
  <rect x="8" y="8" width="240" height="240" rx="48" fill="#1d2330"/>
  <path d="M100 72 L188 128 L100 184 Z" fill="#4fb3ff"/>
</svg>
EOF
ln -s nativ64-launcher.svg "$app_dir/.DirIcon"

# BUILD-INFO says what the AppImage adds (a new file: the old one may be a link into the package).
{
    grep -v '^glibc needed:' "$app/BUILD-INFO"
    echo "glibc: $glibc, inside the AppImage"
    echo "appimage: runtime $RUNTIME_SHA256; Arch packages: $(awk '{ printf "%s%s %s", sep, $1, $2; sep = ", " }' "$work/packages.txt")"
} >"$app/BUILD-INFO.new"
mv -f "$app/BUILD-INFO.new" "$app/BUILD-INFO"

# The image: the runtime, then the squashfs of the AppDir.
runtime="$work/runtime-x86_64"
if [[ -n ${APPIMAGE_RUNTIME:-} ]]; then
    cp "$APPIMAGE_RUNTIME" "$runtime"
elif [[ ! -f $runtime ]]; then
    command -v curl >/dev/null || die "curl is missing (or set APPIMAGE_RUNTIME)"
    curl -sSfL -o "$runtime.part" "$RUNTIME_URL" && mv "$runtime.part" "$runtime"
fi
echo "$RUNTIME_SHA256  $runtime" | sha256sum --quiet -c - || die "the AppImage runtime's checksum does not match"

mkdir -p "$DIST"
out="$DIST/$NAME.AppImage"
mtime=$(git -C "$ROOT" log -1 --format=%ct 2>/dev/null || date +%s)
rm -f "$work/image.squashfs"
mksquashfs "$app_dir" "$work/image.squashfs" -root-owned -noappend -quiet -comp zstd \
    -Xcompression-level 19 -b 1M -mkfs-time "$mtime" -processors "${JOBS:-8}" >/dev/null
cat "$runtime" "$work/image.squashfs" >"$out.part"
chmod 755 "$out.part"
mv "$out.part" "$out"
rm -f "$work/image.squashfs"
(cd "$DIST" && sha256sum "$NAME.AppImage" >"$NAME.AppImage.sha256")
echo "$out"
echo "size: $(du -h "$out" | cut -f1); glibc $glibc and Python $pyver inside"
