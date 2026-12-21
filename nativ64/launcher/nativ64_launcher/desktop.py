"""The desktop entry (menu item) for the launcher."""

from __future__ import annotations

import os
import re
from pathlib import Path

from . import DISPLAY_NAME
from .paths import LAUNCHER_DIR, Paths

NAME = "nativ64-launcher.desktop"


def _exec_arg(s: str) -> str:
    """Quotes an Exec argument as the Desktop Entry specification asks."""
    if re.fullmatch(r"[A-Za-z0-9_./+,:=@-]+", s):
        return s
    return '"' + re.sub(r'(["`$\\])', r"\\\1", s).replace("%", "%%") + '"'


def text(script: Path) -> str:
    return "\n".join([
        "[Desktop Entry]",
        "Type=Application",
        "Version=1.5",
        f"Name={DISPLAY_NAME}",
        "Comment=Pick settings and start the native Linux port",
        f"Exec={_exec_arg(str(script))}",
        f"Path={script.parent}",
        "Icon=applications-games",
        "Terminal=false",
        "Categories=Game;",
        "StartupNotify=true",
        "",
    ])


def has_entry(paths: Paths) -> bool:
    """Whether `nativ64-launcher.desktop` exists in user or system XDG application folders."""
    dirs = [paths.applications]
    dirs += [Path(d) / "applications"
             for d in os.environ.get("XDG_DATA_DIRS", "/usr/local/share:/usr/share").split(":") if d]
    return any((d / NAME).is_file() for d in dirs)


def install(paths: Paths, script: Path | None = None) -> Path:
    wrapper = os.environ.get("NATIV64_LAUNCHER_SCRIPT")
    script = (script or (Path(wrapper) if wrapper else LAUNCHER_DIR / "nativ64-launcher")).resolve()
    paths.applications.mkdir(parents=True, exist_ok=True)
    target = paths.applications / NAME
    tmp = target.with_name(f".{NAME}.tmp")
    tmp.write_text(text(script), encoding="utf-8")
    os.replace(tmp, target)
    return target
