"""The places saved in the game: `--places [lua|json]`, and the camera points of scripts:
`--camera-points [lua|json]`.

The game writes `cheats-bookmarks.ini` into its state folder (crates/nativ64-title, `state_dir`:
`$HOME/.local/state/nativ64-launcher`, no XDG variable). The first line is `next=N`. Each other
line is `id=x,y,z[,heading]`. The numbers are in exponent form, and the heading is in radians.
`camera-points.ini` beside it has the same form, with `id=x,y,z,pitch,roll,heading[,fov]`
lines in metres and degrees. This module only reads the files. It never writes or repairs them."""

from __future__ import annotations

import json
import math
from pathlib import Path

from .paths import APP, Paths

FILE_NAME = "cheats-bookmarks.ini"
POINTS_FILE_NAME = "camera-points.ini"
# The game rejects a file with more entries or more bytes (hle/settings/bookmarks.rs).
LIMIT = 64
BYTES = 16 * 1024
FORMATS = ("lua", "json")
# The field of view in degrees that the game's camera takes (hle/settings/camera_points.rs).
FOV_MIN, FOV_MAX = 1.0, 130.0


class PlacesError(Exception):
    """A missing or broken file."""


def places_file(paths: Paths) -> Path:
    """The file of the game. The game builds the folder from HOME only, so this does the same."""
    return paths.home / ".local/state" / APP / FILE_NAME


def points_file(paths: Paths) -> Path:
    """The camera points of scripts, beside the places file."""
    return places_file(paths).with_name(POINTS_FILE_NAME)


def _entries(text: str, form: str, counts: tuple[int, ...]) -> list[tuple[int, int, list[float]]]:
    """The (line number, id, values) of the file text, in file order. `form` names the line form in
    the errors, `counts` the numbers of values that a line can have. A line that the game would
    reject raises PlacesError."""
    def bad(number: int, why: str) -> PlacesError:
        return PlacesError(f"line {number}: {why}")

    lines = text.splitlines()
    head = lines[0].strip().removeprefix("next=") if lines and lines[0].startswith("next=") else ""
    if not head.isdigit() or int(head) == 0:
        raise bad(1, "expected next=N with N above 0")
    following = int(head)
    entries: list[tuple[int, int, list[float]]] = []
    for number, line in enumerate(lines[1:], start=2):
        ident, sep, fields = line.partition("=")
        if not sep or not ident.isdigit():
            raise bad(number, f"expected {form}")
        ident = int(ident)
        if len(entries) == LIMIT:
            raise bad(number, f"more than {LIMIT} entries")
        if ident == 0 or ident >= following or (entries and ident <= entries[-1][1]):
            raise bad(number, f"id {ident} is not in ascending order below next={following}")
        try:
            values = [float(v) for v in fields.split(",")]
        except ValueError:
            raise bad(number, "a number is not valid") from None
        if len(values) not in counts or not all(math.isfinite(v) for v in values):
            raise bad(number, f"expected {form} with finite numbers")
        entries.append((number, ident, values))
    return entries


def parse(text: str) -> list[dict]:
    """The places of the file text, in file order. A line that the game would reject raises PlacesError."""
    places: list[dict] = []
    for number, ident, values in _entries(text, "id=x,y,z[,heading]", (3, 4)):
        if len(values) == 4 and not 0 <= values[3] <= math.tau:
            raise PlacesError(f"line {number}: the heading is not in 0 to 2*pi radians")
        place = {"id": ident, "x": values[0], "y": values[1], "z": values[2], "heading": None}
        if len(values) == 4:
            # The same value as player.heading() in Lua: radians to degrees, in 0 up to 360.
            place["heading"] = math.degrees(values[3]) % 360
        places.append(place)
    return places


def parse_points(text: str) -> list[dict]:
    """The camera points of the file text, in file order: position, rotation (pitch, roll, heading)
    and field of view in degrees. A line that the game would reject raises PlacesError."""
    points: list[dict] = []
    for number, ident, values in _entries(text, "id=x,y,z,pitch,roll,heading[,fov]", (6, 7)):
        if len(values) == 7 and not FOV_MIN <= values[6] <= FOV_MAX:
            raise PlacesError(f"line {number}: the field of view is not in {FOV_MIN:g} to {FOV_MAX:g} degrees")
        points.append({"id": ident, "at": values[0:3], "rot": values[3:6], "fov": values[6] if len(values) == 7 else None})
    return points


def _text(path: Path, missing: str) -> str:
    """The text of the file `path`. `missing` says how the game writes a missing file."""
    try:
        with open(path, "rb") as f:
            data = f.read(BYTES + 1)
    except FileNotFoundError:
        raise PlacesError(f"no {missing}") from None
    except OSError as e:
        raise PlacesError(f"cannot read {path}: {e}") from None
    if len(data) > BYTES:
        raise PlacesError(f"{path} is larger than {BYTES} bytes: the file is broken and was not changed")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise PlacesError(f"{path} is not UTF-8 text: the file is broken and was not changed") from None


def _parsed(path: Path, missing: str, parser) -> list[dict]:
    text = _text(path, missing)
    try:
        return parser(text)
    except PlacesError as e:
        raise PlacesError(f"{path}: {e}: the file is broken and was not changed") from None


def read(path: Path) -> list[dict]:
    """The places of the file `path`."""
    return _parsed(path, f"places file: {path} (the game writes it when you save a place in its menu)", parse)


def read_points(path: Path) -> list[dict]:
    """The camera points of the file `path`."""
    return _parsed(path, f"camera points file: {path} (camera.save_point writes it, for example in free_camera.lua)",
                   parse_points)


def _number(value: float) -> str:
    """Two decimals at most, no trailing zeros, as in scripts/five_places.lua."""
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _rounded(value: float | None) -> float | None:
    return None if value is None else float(_number(value))


def render(places: list[dict], fmt: str = "lua") -> str:
    """The places as Lua table lines, or as a JSON list. The heading is in degrees."""
    if fmt == "json":
        return json.dumps([{**p, **{k: _rounded(p[k]) for k in ("x", "y", "z", "heading")}} for p in places], indent=2)
    lines = []
    for p in places:
        heading = "" if p["heading"] is None else f", heading = {_number(p['heading'])}"
        lines.append(f'{{ name = "place{p["id"]}", x = {_number(p["x"])}, y = {_number(p["y"])}, '
                     f'z = {_number(p["z"])}{heading} }},')
    return "\n".join(lines)


def _vector(values: list[float]) -> str:
    return "vector3(" + ", ".join(_number(v) for v in values) + ")"


def render_points(points: list[dict], fmt: str = "lua") -> str:
    """The camera points as the Lua list lines of camera.path, or as a JSON list."""
    if fmt == "json":
        return json.dumps([{"id": p["id"], "at": [_rounded(v) for v in p["at"]], "rot": [_rounded(v) for v in p["rot"]],
                            "fov": _rounded(p["fov"])} for p in points], indent=2)
    lines = []
    for p in points:
        fov = "" if p["fov"] is None else f", fov = {_number(p['fov'])}"
        lines.append(f"{{ at = {_vector(p['at'])}, rot = {_vector(p['rot'])}{fov} }}, -- point {p['id']}")
    return "\n".join(lines)
