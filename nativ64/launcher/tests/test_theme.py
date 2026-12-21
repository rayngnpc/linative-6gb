"""The stylesheet's drawn arrows (a styled ::drop-down hides Qt's own, so these must be there), and its
pill buttons, which must stay round whatever height the font gives them."""

import os
import tempfile
import unittest
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402

from nativ64_launcher import theme  # noqa: E402

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class Arrows(unittest.TestCase):
    def test_each_arrow_is_drawn_at_1x_and_2x_and_named_in_the_stylesheet(self):
        with tempfile.TemporaryDirectory() as d:
            img = theme.arrow_images(Path(d))
            self.assertEqual(set(img), set(theme.ARROWS))
            for name, path in img.items():
                one, two = QtGui.QImage(path), QtGui.QImage(path.replace(".png", "@2x.png"))
                self.assertEqual((one.width(), one.height()), (12, 8), name)
                self.assertEqual((two.width(), two.height()), (24, 16), name)
                self.assertTrue(any(one.pixelColor(x, y).alpha() for x in range(12) for y in range(8)), name)
            style = theme.arrow_style(img)
            self.assertIn(f'QComboBox::down-arrow {{ image: url("{img["down"]}")', style)
            self.assertIn("QToolButton::menu-arrow", style)

    def test_the_applied_stylesheet_carries_the_arrows(self):
        theme.apply(APP)
        self.assertIn("QComboBox::down-arrow", APP.styleSheet())
        path = APP.styleSheet().split('QComboBox::down-arrow { image: url("')[1].split('")')[0]
        self.assertTrue(Path(path).is_file())


def button_radius(b: QtWidgets.QAbstractButton) -> int:
    """The border-radius the stylesheet gives this button."""
    return {"primary": theme.PRIMARY_RADIUS, "stop": theme.PRIMARY_RADIUS,
            "dangerButton": theme.DANGER_RADIUS}.get(b.objectName(), theme.BUTTON_RADIUS)


class Pills(unittest.TestCase):
    """Qt drops all rounding when a radius is more than half the height: a font that renders a
    pixel shorter made Play, Stop and Zip logs square. Every button style must stay round."""

    def setUp(self):
        theme.apply(APP)
        self.addCleanup(theme.apply, APP)

    def test_every_button_style_is_round_with_a_small_font(self):
        APP.setStyleSheet(APP.styleSheet() + " QWidget { font-size: 6pt; }")
        host = QtWidgets.QWidget()
        host.setAttribute(QtCore.Qt.WA_StyledBackground, True)
        host.setStyleSheet("background: #00ff00;")
        lay = QtWidgets.QHBoxLayout(host)
        buttons = []
        for name in ("primary", "stop", "dangerButton", ""):
            b = QtWidgets.QPushButton(name or "plain")
            b.setObjectName(name)
            buttons.append(b)
        disabled_stop = QtWidgets.QPushButton("Stop")
        disabled_stop.setObjectName("stop")
        disabled_stop.setEnabled(False)
        checked = QtWidgets.QPushButton("checked")
        checked.setCheckable(True)
        checked.setChecked(True)
        tool = QtWidgets.QToolButton()
        tool.setText("tool")
        buttons += [disabled_stop, checked, tool]
        for b in buttons:
            lay.addWidget(b)
        host.resize(1000, 90)
        host.show()
        APP.processEvents()
        img = host.grab().toImage()
        for b in buttons:
            label = b.objectName() or b.text()
            radius = button_radius(b)
            self.assertGreaterEqual(b.height(), 2 * radius, label)
            if radius > 0:
                corner = b.mapTo(host, b.rect().topLeft()) + QtCore.QPoint(1, 1)
                self.assertEqual(img.pixelColor(corner).name(), "#00ff00", f"{label}: square corner")
            else:
                corner = b.mapTo(host, b.rect().topLeft())
                self.assertNotEqual(img.pixelColor(corner).name(), "#00ff00", f"{label}: missing sharp corner")
        host.close()

    def test_pill_min_height_covers_padding_and_border(self):
        self.assertEqual(theme.pill_min_height(16, 7, 1), 16)
        self.assertEqual(theme.pill_min_height(22, 11, 0), 22)
        self.assertEqual(theme.pill_min_height(5, 7, 1), 0)

    def test_theme_toggle_switches_between_telemetry_and_vice_city(self):
        self.addCleanup(theme.set_theme, APP, "default")
        self.assertEqual(theme.set_theme(APP, "vice"), "vice")
        self.assertEqual(theme.CURRENT, "vice")
        self.assertEqual(theme.SIG_ACCENT, "#FF4D94")
        self.assertIn("#FF4D94", APP.styleSheet())
        self.assertEqual(theme.set_theme(APP, "amber"), "amber")
        self.assertEqual(theme.CURRENT, "amber")
        self.assertEqual(theme.SIG_ACCENT, "#F5A623")
        self.assertEqual(theme.set_theme(APP, "default"), "default")
        self.assertEqual(theme.SIG_ACCENT, "#60BEFF")


if __name__ == "__main__":
    unittest.main()


class WithoutQtSvg(unittest.TestCase):
    def test_icons_and_arrows_stay_blank_when_pyside6_has_no_qtsvg(self):
        from unittest import mock
        with mock.patch.object(theme, "QtSvg", None), tempfile.TemporaryDirectory() as d:
            icon = theme.icon("play", theme.SIG_ACCENT)
            self.assertIsInstance(icon, QtGui.QIcon)
            paths = theme.arrow_images(Path(d))
            self.assertTrue(paths and all(Path(p).is_file() for p in paths.values()))
