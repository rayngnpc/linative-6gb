import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from nativ64_launcher.performance import HEADER, MANUAL, MAX_BYTES, MAX_ROWS, analyze, export_json, read


def sample(*rows):
    return (','.join(HEADER) + '\n' + '\n'.join(f'{t},{i},1920,1080,{g}' for i, (t, g) in enumerate(rows))).encode()


class PresentCapture(unittest.TestCase):
    def test_native_fps_does_not_count_generated_frames(self):
        r = analyze(sample((0, 0), (10000, 1), (20000, 0), (30000, 1), (40000, 0)))
        self.assertEqual((r.native, r.generated), (3, 2))
        self.assertEqual((r.native_fps, r.present_fps, r.median_ms), (50, 100, 20))
        self.assertIsNone(r.p99_ms)
        self.assertEqual(analyze(sample((0, 1))).native_fps, None)

    def test_hitch_and_nearest_rank(self):
        times = [(0, 0)]
        for dt in [16000] * 98 + [50000, 75000]:
            times.append((times[-1][0] + dt, 0))
        report = analyze(sample(*times))
        self.assertEqual((report.p99_ms, report.hitches), (50, 2))
        self.assertIn('1920x1080', report.text())

    def test_manual_host_times_and_sparse_process_counters(self):
        data = (','.join(MANUAL) + '\n'
                '0,1,1280,720,0,1000000,200000,4,50,1000,65536,3,200000\n'
                '500000,2,1280,720,1,0,0,4,,,,,\n'
                '1000000,2,1280,720,0,3000000,400000,5,1000050,1501000,131072,7,102400\n').encode()
        report = analyze(data)
        self.assertEqual((report.acquire_median_ms, report.present_median_ms), (2, 0.3))
        self.assertEqual((report.peak_rss_mib, report.min_available_mib), (128, 100))
        self.assertEqual((report.process_cpu_percent, report.major_faults), (150, 4))
        self.assertIn('Missed 1', report.text())
        export = json.loads(export_json(data))
        self.assertEqual(len(export['system']), 2)
        self.assertEqual(export['summary']['native_fps'], 1)
        self.assertEqual(export['frames'][2]['rendered_interval_us'], 1000000)
        self.assertEqual(export['frames'][2]['present_interval_us'], 500000)
        self.assertNotIn('rendered_interval_us', export['frames'][1])
        self.assertIsNone(export['frames'][0]['present_interval_us'])
        for bad in (data.replace(b',1501000,', b',1,'), data.replace(b',65536,', b',,'),
                    data.replace(b',65536,', b',=1+1,'), data.replace(b',5,1000050', b',3,1000050')):
            with self.assertRaises(ValueError):
                analyze(bad)

    def test_read_wrapped_history_cutoff_and_empty_slots(self):
        def slot(at, frame, gen):
            return struct.pack('<QQIIII', at, frame, 1920, 1080, gen, 0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'vkx-test.ring'
            raw = (b'VKXRING1' + slot(65_000_000, 10, 0) + bytes(32) + slot(4_999_999, 1, 0)
                   + slot(5_000_000, 2, 0) + slot(25_000_000, 3, 1))
            path.write_bytes(raw)
            report, csv = read(path)
            self.assertTrue(report.history)
            self.assertEqual((report.native, report.generated, report.seconds), (2, 1, 60))
            self.assertEqual(analyze(csv), report)
            self.assertEqual([f['frame'] for f in json.loads(export_json(csv))['frames']], [2, 3, 10])
            for broken in (raw[:-1], raw[1:], b'VKXRING1' + bytes(32), b'VKXRING1' + slot(1, 1, 2),
                           b'VKXRING1' + bytes(32 * (MAX_ROWS + 1))):
                path.write_bytes(broken)
                with self.assertRaises(ValueError):
                    read(path)

    def test_no_symlinks_or_pipes(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'real.csv'
            target.write_bytes(sample((0, 0)))
            link = Path(folder) / 'vkx-link.csv'
            link.symlink_to(target)
            fifo = Path(folder) / 'vkx-pipe.csv'
            os.mkfifo(fifo)
            for path in (link, fifo):
                with self.assertRaises((ValueError, OSError)):
                    read(path)

    def test_dialog_history_export_does_not_replace_files(self):
        os.environ['QT_QPA_PLATFORM'] = 'offscreen'
        from nativ64_launcher import gui
        app = gui.QtWidgets.QApplication.instance() or gui.QtWidgets.QApplication([])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for i in range(16):
                (root / f'vkx-{i}.ring').write_bytes(b'VKXRING1' + struct.pack('<QQIIII', 30, 2, 1920, 1080, 0, 0))
            dialog = gui.PerformanceDialog(root, None)
            self.addCleanup(dialog.close)
            self.assertEqual(dialog.files.count(), 16)
            self.assertIn('full', dialog.retention.text())
            self.assertTrue(dialog.json.isEnabled())
            out = root / 'report.json'
            with patch.object(gui.QtWidgets.QFileDialog, 'getSaveFileName', return_value=(str(out), '')):
                dialog.json.click()
                self.assertTrue(json.loads(out.read_bytes())['summary']['history'])
                out.write_bytes(b'keep')
                with patch.object(gui.QtWidgets.QMessageBox, 'warning') as warning:
                    dialog.export.click()
                warning.assert_called_once()
                self.assertEqual(out.read_bytes(), b'keep')
            dialog.close()
            app.processEvents()

    def test_bad_rows_do_not_produce_results(self):
        for data in (b'', sample(), sample((100, 0), (50, 1)), sample((0, 2)),
                     sample(('=1+1', 0)), b'x' * (MAX_BYTES + 1)):
            with self.assertRaises(ValueError):
                analyze(data)
