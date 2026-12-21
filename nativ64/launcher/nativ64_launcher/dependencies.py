"""Translate missing runtime libraries into advice, never installation actions."""

from __future__ import annotations

import platform
import re
from dataclasses import dataclass

# libvkx's link dependencies and common Qt/window system imports. Only literal
# package names from this table can reach the clipboard, never log contents.
_PACKAGES = {
    # soname                   Arch                  Fedora                  Debian/Ubuntu
    "libvulkan.so.1":         ("vulkan-icd-loader",  "vulkan-loader",         "libvulkan1"),
    "libSDL3.so.0":           ("sdl3",               "SDL3",                  "libsdl3-0"),
    "liburing.so.2":          ("liburing",           "liburing",              "liburing2"),
    "libzstd.so.1":           ("zstd",               "libzstd",               "libzstd1"),
    "libz.so.1":              ("zlib",               "zlib-ng-compat",        "zlib1g"),
    "libstdc++.so.6":         ("gcc-libs",           "libstdc++",             "libstdc++6"),
    "libgcc_s.so.1":          ("gcc-libs",           "libgcc",                "libgcc-s1"),
    "libwayland-client.so.0": ("wayland",            "libwayland-client",     "libwayland-client0"),
    "libxcb.so.1":            ("libxcb",             "libxcb",                "libxcb1"),
    "libxcb-cursor.so.0":     ("xcb-util-cursor",    "xcb-util-cursor",       "libxcb-cursor0"),
    "libxkbcommon.so.0":      ("libxkbcommon",       "libxkbcommon",          "libxkbcommon0"),
    "libGL.so.1":             ("libglvnd",           "libglvnd-glx",          "libgl1"),
}
_DISTROS = (
    ("Arch", {"arch", "cachyos", "manjaro", "endeavouros"}, "sudo pacman -S --needed"),
    ("Fedora", {"fedora"}, "sudo dnf install"),
    ("Debian/Ubuntu", {"debian", "ubuntu"}, "sudo apt install"),
)
_MISSING = re.compile(r"(?:^|error while loading shared libraries: )"
                      r"(lib[\w.+-]+): cannot open shared object file: No such file or directory\s*$", re.M)


@dataclass(frozen=True)
class Missing:
    message: str
    command: str = ""


def detect(output: str) -> Missing | None:
    """Use actual loader failures, not the launcher's view of the system library cache.

    Packaged runners can use a separate loader and bundled dependencies. A version
    mismatch, a permission failure or an absent game file is not a missing package.
    """
    names = dict.fromkeys(_MISSING.findall(output))
    if not names:
        return None
    message = "Missing runtime libraries: " + ", ".join(names)
    if not names.keys() <= _PACKAGES.keys():
        return Missing(message)
    try:
        os_info = platform.freedesktop_os_release()
    except OSError:
        os_info = {}
    ids = [os_info.get("ID", ""), *os_info.get("ID_LIKE", "").split()]

    def packages(i: int) -> str:
        return " ".join(dict.fromkeys(_PACKAGES[name][i] for name in names))

    for distro in ids:
        for i, (_, aliases, install) in enumerate(_DISTROS):
            if distro in aliases:
                command = f"{install} {packages(i)}"
                return Missing(f"{message}\n{command}", command)
    return Missing(message + "\n" + " · ".join(f"{label}: {packages(i)}" for i, (label, _, _) in enumerate(_DISTROS)))
