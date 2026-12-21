"""The hardware report (Maintenance > Hardware): parsing, the kept copy, the page and the issue report.
A fake runner answers; nothing opens a real card."""

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from helpers import TempHome, close_window, wait_for
from PySide6 import QtWidgets
from nativ64_launcher import hardware, issue_report
from nativ64_launcher.hardware_page import HardwarePage

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

REPORT = """card.name=NVIDIA GeForce RTX 3060
card.vendor=0x10de
card.device=0x2504
card.type=discrete
card.driver=NVIDIA
card.driver_version=620.85.02
card.vulkan=1.4.357
card.pci=0000:02:00.0
heap.0=size_mib=12288 device_local=1 budget_mib=11264
heap.1=size_mib=32768 device_local=0 budget_mib=32768
card.video_memory_mib=12288
type.0=heap=1 flags=none buffers=1
type.1=heap=0 flags=device_local buffers=1
type.2=heap=1 flags=host_visible,host_coherent,host_cached buffers=1
type.3=heap=0 flags=device_local,host_visible,host_coherent buffers=1
memory.unified=0
memory.rebar=yes
memory.rebar_type=3
memory.bar_mib=12288
memory.full_bar=1
memory.buffer_types=0xf
memory.export_types=0x7
memory.twin_types=-1,2
memory.frame_arena=sysmem_twin
memory.frame_arena_reason=rebar_not_exportable
memory.frame_arena_type=2
memory.requirements=ok
family.0=flags=graphics,compute,transfer,sparse count=16 timestamp_bits=64
family.1=flags=transfer,sparse count=2 timestamp_bits=64
family.2=flags=compute,transfer,sparse count=8 timestamp_bits=64
queues.universal_family=0
queues.compute_family=2
queues.transfer_family=none
queues.count=3
feature.mesh_shader=yes
feature.descriptor_buffer=no
feature.subgroup_min=32
feature.subgroup_max=32
vkx.rtx_compat=1
vkx.anr=1
vkx.future_key=7
"""


def runner_script(report: str, log: str) -> str:
    return ('#!/bin/sh\n'
            '[ "$*" = "--check --engines" ] && echo "engines: vkx" && exit 0\n'
            f'[ "$*" = "--check --hardware" ] && echo "$NATIV64_GPU" >> "{log}" && cat <<\'EOF\'\n{report}EOF\n'
            'exit 0\n')


class Parse(TempHome):
    def test_sections(self):
        r = hardware.parse(REPORT)
        self.assertEqual(r.card["name"], "NVIDIA GeForce RTX 3060")
        self.assertEqual([h["size_mib"] for h in r.heaps], ["12288", "32768"])
        self.assertEqual(r.types[3]["flags"], "device_local,host_visible,host_coherent")
        self.assertEqual(r.memory["frame_arena"], "sysmem_twin")
        self.assertEqual([f["count"] for f in r.families], ["16", "2", "8"])
        self.assertEqual(r.queues["count"], "3")
        self.assertIn(("mesh_shader", "yes"), r.features)
        self.assertEqual(r.vkx["future_key"], "7")  # unknown keys still parse

    def test_plain_sentences(self):
        r = hardware.parse(REPORT)
        self.assertIn("system memory", hardware.arena_sentence(r))
        self.assertIn("can't share Resizable BAR", hardware.arena_sentence(r))
        r.memory.update(frame_arena="rebar", frame_arena_reason="-")
        self.assertIn("video memory the CPU can write directly", hardware.arena_sentence(r))
        r.memory.update(frame_arena="unified")
        self.assertIn("shares the computer's memory", hardware.arena_sentence(r))
        self.assertEqual(hardware.queue_sentence(hardware.parse(REPORT)),
                         "vkx uses family 0: one queue for graphics and 2 on compute family 2.")
        self.assertEqual(hardware.mib_text("12288"), "12.0 GB")

    def test_kept_per_card_and_runner(self):
        state = self.root / "state"
        hardware.save(state, "gpu=RTX 3060 runner=1", REPORT)
        self.assertEqual(hardware.load(state, "gpu=RTX 3060 runner=1"), REPORT)
        self.assertEqual(hardware.load(state, "gpu=RTX 3060 runner=2"), "")
        self.assertEqual(hardware.load(state), REPORT)


class FromTheRunner(TempHome):
    def setUp(self):
        super().setUp()
        self.with_xdg()
        self.core_, _ = self.core()
        self.log = self.root / "asked.txt"
        self.fake_runner(runner_script(REPORT, self.log))

    def asked(self) -> list[str]:
        return self.log.read_text().splitlines() if self.log.exists() else []

    def test_asks_once_per_card_and_runner_build(self):
        text, why = self.core_.hardware_report()
        self.assertEqual(why, "")
        self.assertIn("card.name=NVIDIA GeForce RTX 3060", text)
        self.assertEqual(self.asked(), [self.core_.hardware_gpu()])
        self.core_.hardware_report()
        self.assertEqual(len(self.asked()), 1, "kept: not asked again")
        self.core_.hardware_report(refresh=True)
        self.assertEqual(len(self.asked()), 2, "Refresh asks again")
        time.sleep(0.01)
        os.utime(self.paths.runner_binary)
        self.core_.hardware_report()
        self.assertEqual(len(self.asked()), 3, "a new runner build asks again")

    def test_an_older_runner_says_so(self):
        self.fake_runner('#!/bin/sh\necho "nativ64-run: the hardware report needs vkx ABI 0.49 or newer" >&2\nexit 1\n')
        text, why = self.core_.hardware_report(refresh=True)
        self.assertEqual(text, "")
        self.assertIn("ABI 0.49", why)

    def test_issue_report_carries_the_last_report(self):
        self.assertNotIn("Hardware report", issue_report.diagnostics(self.paths))
        self.core_.hardware_report()
        details = issue_report.diagnostics(self.paths)
        self.assertIn("Hardware report (Maintenance > Hardware, last asked):", details)
        self.assertIn("memory.frame_arena_reason=rebar_not_exportable", details)

    def test_page_shows_the_sections(self):
        page = HardwarePage(self.core_)
        self.addCleanup(close_window, page)
        page.resize(900, 1400)
        page.show()
        page.reload()
        self.assertTrue(wait_for(lambda: (APP.processEvents(), bool(page.text))[1]))
        texts = [w.text() for w in page.findChildren(QtWidgets.QLabel)]
        for want in ("Card", "Memory", "Queues", "Features", "NVIDIA GeForce RTX 3060", "NVIDIA 620.85.02",
                     "12.0 GB", "Resizable BAR: Yes, 12.0 GB window", "✓ Mesh shader", "✗ Descriptor buffer",
                     "Wave size: 32 to 32 lanes",
                     "vkx uses family 0: one queue for graphics and 2 on compute family 2."):
            self.assertIn(want, texts)
        self.assertTrue(any("system memory" in t for t in texts))
        # Defaults for this card: the card policy's rules for a 12 GB RTX 3060, with their reasons.
        self.assertIn("Defaults for this card", texts)
        self.assertIn("Always", texts)
        self.assertTrue(any(t.startswith("Always on for GeForce RTX 30 and 40 series") for t in texts))
        self.assertIn("Auto gives GeForce RTX 30 cards with 12 GB or more at least the Medium preset.", texts)
        tables = page.findChildren(QtWidgets.QTableWidget)
        self.assertEqual([t.rowCount() for t in tables], [2, 4, 3])
        self.assertTrue(page.copy_btn.isEnabled())
        before = len(self.asked())
        page.reload()
        APP.processEvents()
        self.assertEqual(len(self.asked()), before, "showing the page again does not ask again")
        page.grab().save(str(self.root / "hardware-page.png"))
        if os.environ.get("HARDWARE_PAGE_PNG"):
            page.grab().save(os.environ["HARDWARE_PAGE_PNG"])

    def test_no_runner_answer_shows_why(self):
        self.fake_runner('#!/bin/sh\nexit 3\n')
        page = HardwarePage(self.core_)
        self.addCleanup(close_window, page)
        page.load(refresh=True)
        self.assertTrue(wait_for(lambda: (APP.processEvents(), not page.busy)[1]))
        self.assertIn("No hardware report", page.status.text())
        self.assertFalse(page.copy_btn.isEnabled())


TWO_CARDS = REPORT + ("gpu.0=NVIDIA GeForce RTX 3060\ngpu.0.type=discrete\ngpu.0.pci=0000:02:00.0\n"
                      "gpu.1=Intel(R) Graphics (ARL)\ngpu.1.type=integrated\ngpu.1.pci=0000:00:02.0\n")


class CardList(TempHome):
    """More than one Vulkan device: the page offers them in a list and asks the runner for the one picked."""

    def setUp(self):
        super().setUp()
        self.with_xdg()
        self.core_, _ = self.core()
        self.log = self.root / "asked.txt"
        self.fake_runner(runner_script(TWO_CARDS, self.log))

    def asked(self) -> list[str]:
        return self.log.read_text().splitlines() if self.log.exists() else []

    def test_parse_and_picks(self):
        gpus = hardware.parse(TWO_CARDS).gpus
        self.assertEqual([(g["name"], g["type"], g["pci"]) for g in gpus],
                         [("NVIDIA GeForce RTX 3060", "discrete", "0000:02:00.0"),
                          ("Intel(R) Graphics (ARL)", "integrated", "0000:00:02.0")])
        self.assertEqual(hardware.gpu_pick(gpus[1], gpus), "Intel(R) Graphics (ARL)")
        twins = [dict(gpus[0]), dict(gpus[0], pci="0000:03:00.0")]
        self.assertEqual(hardware.gpu_pick(twins[1], twins), "pci:0000:03:00.0", "same name: by PCI address")
        self.assertEqual(hardware.gpu_label(gpus[0]), "NVIDIA GeForce RTX 3060 (discrete, 0000:02:00.0)")

    def test_the_page_offers_the_cards(self):
        page = HardwarePage(self.core_)
        self.addCleanup(close_window, page)
        page.show()
        page.reload()
        self.assertTrue(wait_for(lambda: (APP.processEvents(), bool(page.text))[1]))
        self.assertFalse(page.card_box.isHidden())
        self.assertEqual(page.card_box.count(), 2)
        self.assertIn("Play uses this card", page.card_box.itemText(0))
        self.assertNotIn("Play uses this card", page.card_box.itemText(1))
        before = len(self.asked())
        page.card_box.activated.emit(1)
        self.assertTrue(wait_for(lambda: (APP.processEvents(), len(self.asked()) > before and not page.busy)[1]))
        self.assertEqual(self.asked()[-1], "Intel(R) Graphics (ARL)")
        page.reload()
        APP.processEvents()
        self.assertEqual(self.asked()[-1], "Intel(R) Graphics (ARL)", "a picked card stays shown")

    def test_one_card_no_list(self):
        self.fake_runner(runner_script(REPORT, self.log))
        page = HardwarePage(self.core_)
        self.addCleanup(close_window, page)
        page.show()
        page.reload()
        self.assertTrue(wait_for(lambda: (APP.processEvents(), bool(page.text))[1]))
        self.assertTrue(page.card_box.isHidden())
