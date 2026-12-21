"""How a graphics card reaches the CPU, read from sysfs: the window the CPU has onto the
card's memory (Resizable BAR) and the PCIe lanes on the way. Neither stops a run; both
cost frame rate.

The link speed is not judged: cards lower it while idle, so a slow reading at the launcher
says nothing about the speed in game."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

# A window of at least this much counts as Resizable BAR on, whatever the card's memory.
REBAR_MIN = 4 << 30
# Without Resizable BAR the window is 256 MiB on every card the game can run on.
SMALL_WINDOW = 256 << 20
# IORESOURCE_MEM in a `resource` line's flags.
MEM = 0x200
MIB = 1 << 20


def _function(name: str) -> bool:
    """A PCI function's folder name, `0000:03:00.0`; the host bridge (`pci0000:00`) is not one."""
    return re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", name) is not None


def _number(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def _window(device: Path) -> int:
    """The largest memory BAR among a device's six; the lines after them are its ROM and
    its virtual functions."""
    try:
        lines = (device / "resource").read_text().splitlines()[:6]
    except OSError:
        return 0
    best = 0
    for line in lines:
        try:
            start, end, flags = (int(word, 16) for word in line.split()[:3])
        except ValueError:
            continue
        if flags & MEM and end > start:
            best = max(best, end - start + 1)
    return best


def _memory(device: Path) -> int | None:
    """amdgpu's count of the card's memory, else the largest size any BAR can be resized to
    (in `resourceN_resize`, bit n stands for 2^n MiB)."""
    vram = _number(device / "mem_info_vram_total")
    if vram:
        return vram
    sizes = []
    for bar in range(6):
        try:
            bits = int((device / f"resource{bar}_resize").read_text().strip(), 16)
        except (OSError, ValueError):
            continue
        if bits:
            sizes.append(MIB << (bits.bit_length() - 1))
    return max(sizes, default=None)


@dataclass(frozen=True)
class Bus:
    window: int  # the CPU's largest window onto the card's memory, in bytes
    memory: int | None  # the card's memory, when sysfs tells
    lanes: int | None  # lanes on the narrowest link between the card and the CPU
    narrowed: tuple[int, int] | None  # (lanes, lanes it could use) of the narrowest link running short

    def rebar(self) -> bool | None:
        """Whether Resizable BAR is on: the CPU reaches 4 GiB or all of a smaller card.
        None when the window is between 256 MiB and 4 GiB and the card's memory is unknown."""
        if self.window >= REBAR_MIN:
            return True
        if self.memory:
            return self.window >= self.memory
        return False if 0 < self.window <= SMALL_WINDOW else None

    def notes(self) -> list[str]:
        """Plain warnings for the Play page; none when the card is reached in full."""
        out = []
        if self.rebar() is False:
            memory = f" of the card's {self.memory / (1 << 30):.0f} GiB" if self.memory else ""
            out.append(f"Resizable BAR looks off: the processor reaches {self.window // MIB} MiB{memory}. "
                       "Turn on Resizable BAR (and Above 4G Decoding) in the firmware settings for a better frame rate.")
        if self.narrowed:
            lanes, could = self.narrowed
            out.append(f"The graphics card runs on {lanes} PCIe lanes of the {could} it can use. "
                       "Check that it sits in the main x16 slot.")
        return out

    def describe(self) -> str:
        """One line for the diagnostic report."""
        state = {True: "on", False: "off", None: "unknown"}[self.rebar()]
        parts = [f"Resizable BAR {state} ({self.window // MIB} MiB window"
                 + (f", {self.memory // MIB} MiB memory)" if self.memory else ")")]
        if self.lanes:
            parts.append(f"PCIe x{self.lanes}")
        if self.narrowed:
            parts.append(f"narrowed to x{self.narrowed[0]} of x{self.narrowed[1]}")
        return ", ".join(parts)


def read(device: Path) -> Bus | None:
    """`device` is the card's folder under /sys/devices, so its parents are the bridges to
    the CPU. None for graphics inside the processor, which has no link of its own."""
    try:
        device = device.resolve()
    except OSError:
        return None
    if _number(device / "current_link_width") is None:
        return None
    # From the card up to the root port.
    chain = []
    for folder in (device, *device.parents):
        if not _function(folder.name):
            break
        chain.append(folder)
    # Below the root port, ports alternate: the root port and a switch's downstream ports
    # face the card, the card and a switch's upstream port face the CPU. Each end of a link
    # shows that link, so only the ends facing the CPU are read: the device's own lanes,
    # not a wider slot's.
    links = []
    for folder in list(reversed(chain))[1::2]:
        lanes = _number(folder / "current_link_width")
        if lanes:
            links.append((lanes, _number(folder / "max_link_width") or lanes))
    # A card with a switch on board has a link inside it that can read narrower than the
    # slot; the lanes shown are those above it unless the card hangs off the root port alone.
    shown = links[:-1] if len(links) > 1 else links
    short = [link for link in links if link[0] < link[1]]
    return Bus(window=_window(device), memory=_memory(device),
               lanes=min((lanes for lanes, _ in shown), default=None),
               narrowed=min(short, default=None))
