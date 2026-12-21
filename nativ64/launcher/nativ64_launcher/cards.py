"""Identify DRM devices for the launcher, and find Mesa's radv manifest."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

VENDORS = {0x1002: "amd", 0x10DE: "nvidia"}
LABELS = {"amd": "AMD", "nvidia": "NVIDIA"}
# Mesa's radv manifests, the 64-bit one first.
RADEON_ICDS = ("radeon_icd.x86_64.json", "radeon_icd.json")


def _pci_names(ids: str, vendor: int, device: int | None) -> tuple[str, str]:
    """Vendor and device fields separately: the AMD vendor field also contains brackets."""
    v = f"{vendor:04x}  "
    d = f"\t{device:04x}  " if device is not None else None
    lines = iter(ids.splitlines())
    for line in lines:
        if line.startswith(v):
            vendor_name = line[len(v):]
            break
    else:
        return "", ""
    device_name = ""
    for line in lines:
        if not (line.startswith("\t") or line.startswith("#")):
            break
        if d and line.startswith(d):
            device_name = line[len(d):]
            break
    return vendor_name, device_name


def _number(path: Path, base: int = 16) -> int | None:
    try:
        return int(path.read_text().strip(), base)
    except (OSError, ValueError):
        return None


def _amd_models(path: Path | None) -> dict[tuple[int, int], str]:
    """libdrm distinguishes cards which share the same pci.ids device entry."""
    if path is None:
        return {}
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return {}
    models = {}
    for line in lines:
        match = re.fullmatch(r"\s*([0-9a-fA-F]{4}),\s*([0-9a-fA-F]{1,2}),\s*(?:AMD )?(Radeon RX [^,]+)", line)
        if match:
            models[int(match[1], 16), int(match[2], 16)] = match[3].strip()
    return models


@dataclass(frozen=True)
class Device:
    vendor: str
    address: str
    render: bool
    pci_name: str
    model: str
    integrated: bool
    vram: int
    sysfs: Path | None = None  # the PCI function's folder under /sys/devices


def _preferred(devices: list[Device]) -> list[Device]:
    """Keep tied matches ambiguous; match an explicit name before applying this preference."""
    if not devices:
        return []

    def rank(d: Device) -> tuple[bool, int]:
        return not d.integrated, d.vram

    best = max(map(rank, devices))
    return [d for d in devices if rank(d) == best]


@dataclass
class DetectedCards:
    devices: list[Device]

    def sole_vendor(self) -> str | None:
        vendors = {d.vendor for d in self.devices if not d.integrated}
        if not vendors:  # an APU can itself be the only supported GPU
            vendors = {d.vendor for d in self.devices}
        return next(iter(vendors)) if len(vendors) == 1 else None

    def names(self) -> dict[str, str]:
        names = LABELS.copy()
        for vendor in names:
            candidates = [d for d in self.devices if d.vendor == vendor]
            render = [d for d in candidates if d.render]
            best = _preferred(render or candidates)
            if best and best[0].model:
                names[vendor] = best[0].model
        return names

    def amd_addresses(self, name: str) -> list[str]:
        matches = [d for d in self.devices if d.vendor == "amd" and d.render
                   and (name == LABELS["amd"] or name in d.model or name in d.pci_name)]
        return [d.address for d in _preferred(matches)]

    def chosen(self, vendor: str, address: str | None = None, name: str | None = None) -> Device | None:
        """The card a run on `vendor` uses: the configured PCI address, else the cards `name` (the run's NATIV64_GPU)
        matches, else the preferred one. Two cards of one vendor (a 2060 for the screens, a 3090 to render) tie
        on everything else: NVIDIA's sysfs has no VRAM size."""
        candidates = [d for d in self.devices if d.vendor == vendor]
        if address:
            picked = [d for d in candidates if address.replace("pci-", "").rstrip("!") in
                      (d.address, re.sub(r"[:.]", "_", d.address))]
            if picked:
                return picked[0]
        if name and name.strip() and name.strip() != LABELS.get(vendor):
            want = name.strip().lower().removeprefix(f"{LABELS.get(vendor, '').lower()} ")
            exact = [d for d in candidates if d.model.lower().removeprefix("nvidia ") == want]
            named = exact or [d for d in candidates if want in d.model.lower() or want in d.pci_name.lower()]
            if named:
                candidates = named
        render = [d for d in candidates if d.render]
        best = _preferred(render or candidates)
        return best[0] if best else None


def detect_cards(drm: Path, ids_file: Path, *, nvidia_gpus: Path | None = None,
                 amd_ids: Path | None = None) -> DetectedCards:
    """One snapshot for the vendor default, Vulkan name filters and AMD PCI selection."""
    try:
        nodes = sorted(drm.iterdir(), key=lambda p: (not p.name.startswith("renderD"), p.name))
    except OSError:
        return DetectedCards([])
    try:
        ids = ids_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        ids = ""
    models = _amd_models(amd_ids)
    devices = {}
    for node in nodes:
        if not re.fullmatch(r"(?:card|renderD)[0-9]+", node.name):
            continue
        dev = (node / "device").resolve()
        if dev in devices:  # card and render nodes can point to the same PCI function
            continue
        vid = _number(dev / "vendor")
        if vid not in VENDORS:
            continue
        vendor = VENDORS[vid]
        device_id = _number(dev / "device")
        brand, description = _pci_names(ids, vid, device_id)
        match = re.search(r"\[([^]]+)\]", description)
        model = match[1].partition("/")[0].strip() if match else ""
        # A distribution's pci.ids may predate the card. Match the driver's name by PCI address.
        if vendor == "nvidia" and nvidia_gpus is not None:
            try:
                info = (nvidia_gpus / dev.name / "information").read_text(errors="replace")
            except OSError:
                info = ""
            for line in info.splitlines():
                if line.startswith("Model:"):
                    model = line.partition(":")[2].strip().removeprefix("NVIDIA ") or model
                    break
        # Use the PCI device's APU designation, not boot_vga (the firmware's display
        # choice) or a VRAM cutoff (APUs can reserve several GiB of system memory).
        integrated = False
        if vendor == "amd":
            revision = _number(dev / "revision")
            if device_id is not None and revision is not None:
                model = models.get((device_id, revision), model)
            try:
                label = (dev / "label").read_text().strip()  # optional firmware PCI label
            except (OSError, UnicodeError):
                label = ""
            integrated = bool(re.search(r"\b(?:APU|iGPU|IGP|integrated|Radeon (?:\d{3}M|Graphics|Vega Mobile Series))\b",
                                        f"{description} {label}", re.IGNORECASE))
        vram = _number(dev / "mem_info_vram_total", 10) if vendor == "amd" else None
        devices[dev] = Device(vendor, dev.name, node.name.startswith("renderD"),
                              f"{brand} {description}".strip(), model, integrated, vram or 0, dev)
    return DetectedCards(list(devices.values()))


def dri_prime(address: str) -> str:
    """Mesa's DRI_PRIME value for a PCI address: `pci-0000_05_00_0!` (the `!` makes it the only
    card Mesa's device selection offers). A value already in that form is kept."""
    if address.startswith("pci-"):
        return address
    return "pci-" + re.sub(r"[:.]", "_", address) + "!"


def radeon_icd(folder: Path) -> Path | None:
    """Mesa's radv manifest in the loader's ICD folder, if there is one."""
    for name in RADEON_ICDS:
        if (folder / name).is_file():
            return folder / name
    others = sorted(folder.glob("radeon_icd*.json")) if folder.is_dir() else []
    return others[0] if others else None
