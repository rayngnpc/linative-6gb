"""Resizable BAR and PCIe lanes, read from a fake /sys/devices tree of the test's."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nativ64_launcher import bus  # noqa: E402

GIB = 1 << 30
MIB = 1 << 20


def write_function(folder: Path, link: tuple[int, int] | None, bar: int = 0, vram: int | None = None,
                   resize: str | None = None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    if link:
        (folder / "current_link_width").write_text(f"{link[0]}\n")
        (folder / "max_link_width").write_text(f"{link[1]}\n")
    lines = ["0x0000000000000000 0x0000000000000000 0x0000000000000000"] * 6
    if bar:
        start = 0x7000000000
        lines[0] = f"0x{start:016x} 0x{start + bar - 1:016x} 0x000000000014220c"
        lines[1] = "0x00000000fe000000 0x00000000fe0fffff 0x0000000000040200"  # registers: 1 MiB
    (folder / "resource").write_text("\n".join(lines + ["0x0 0x0 0x0"]) + "\n")
    if vram is not None:
        (folder / "mem_info_vram_total").write_text(f"{vram}\n")
    if resize is not None:
        (folder / "resource0_resize").write_text(resize + "\n")


class Tree(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "devices" / "pci0000:00"

    def chain(self, hops: list[tuple[str, tuple[int, int] | None]], **card) -> Path:
        """Root port first, the card last; the card gets `card`'s BAR and memory."""
        folder = self.root
        for i, (address, link) in enumerate(hops):
            folder = folder / address
            write_function(folder, link, **(card if i == len(hops) - 1 else {}))
        return folder


class Lanes(Tree):
    def test_card_on_the_root_port_in_full(self):
        card = self.chain([("0000:00:01.1", (16, 16)), ("0000:01:00.0", (16, 16))], bar=32 * GIB, vram=None)
        found = bus.read(card)
        self.assertEqual((found.lanes, found.narrowed), (16, None))
        self.assertEqual(found.notes(), [])

    def test_card_in_a_x4_slot_is_narrowed(self):
        card = self.chain([("0000:00:01.1", (4, 4)), ("0000:01:00.0", (4, 16))], bar=32 * GIB)
        found = bus.read(card)
        self.assertEqual((found.lanes, found.narrowed), (4, (4, 16)))
        self.assertIn("4 PCIe lanes of the 16", found.notes()[0])

    def test_radeon_switch_reads_the_upstream_port_not_the_internal_link(self):
        # Root port, the card's upstream switch port, its downstream port, the GPU.
        hops = [("0000:00:01.1", (16, 16)), ("0000:01:00.0", (16, 16)), ("0000:02:00.0", (16, 16)),
                ("0000:03:00.0", (16, 16))]
        found = bus.read(self.chain(hops, bar=16 * GIB, vram=16 * GIB))
        self.assertEqual((found.lanes, found.narrowed), (16, None))

    def test_a_slot_wider_than_the_card_is_not_narrowing(self):
        # The root port shows x16 of x16; the card x8 of x8: the card's own lanes count.
        card = self.chain([("0000:00:01.1", (8, 16)), ("0000:01:00.0", (8, 8))], bar=8 * GIB, vram=8 * GIB)
        found = bus.read(card)
        self.assertEqual((found.lanes, found.narrowed), (8, None))

    def test_graphics_inside_the_processor_have_no_bus(self):
        card = self.chain([("0000:00:08.1", None), ("0000:7f:00.0", None)], bar=256 * MIB)
        self.assertIsNone(bus.read(card))


class ResizableBar(Tree):
    def card(self, **kw) -> bus.Bus:
        return bus.read(self.chain([("0000:00:01.1", (16, 16)), ("0000:01:00.0", (16, 16))], **kw))

    def test_four_gib_or_more_is_on(self):
        self.assertIs(self.card(bar=32 * GIB).rebar(), True)

    def test_a_window_over_all_of_a_small_card_is_on(self):
        self.assertIs(self.card(bar=2 * GIB, vram=2 * GIB).rebar(), True)

    def test_256_mib_on_a_16_gib_radeon_is_off(self):
        found = self.card(bar=256 * MIB, vram=16 * GIB)
        self.assertIs(found.rebar(), False)
        self.assertIn("reaches 256 MiB of the card's 16 GiB", found.notes()[0])

    def test_256_mib_with_unknown_memory_is_off(self):
        self.assertIs(self.card(bar=256 * MIB).rebar(), False)

    def test_nvidia_memory_comes_from_the_resize_sizes(self):
        # Bits 8..15: 256 MiB up to 32 GiB.
        found = self.card(bar=256 * MIB, resize="ff00")
        self.assertEqual(found.memory, 32 * GIB)
        self.assertIn("of the card's 32 GiB", found.notes()[0])

    def test_between_256_mib_and_4_gib_with_unknown_memory_is_unknown(self):
        found = self.card(bar=1 * GIB)
        self.assertIsNone(found.rebar())
        self.assertEqual(found.notes(), [])
        self.assertIn("Resizable BAR unknown", found.describe())

    def test_describe(self):
        self.assertEqual(self.card(bar=32 * GIB, vram=32 * GIB).describe(),
                         "Resizable BAR on (32768 MiB window, 32768 MiB memory), PCIe x16")


if __name__ == "__main__":
    unittest.main()
