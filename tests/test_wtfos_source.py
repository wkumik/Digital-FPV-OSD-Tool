# SPDX-License-Identifier: MIT
# Copyright (c) 2024-2025 VueOSD — https://github.com/wkumik/Digital-FPV-OSD-Tool
"""Files-panel source selection against the real WTFOS parser and settings store."""

import json
import os
import struct
import unittest
from contextlib import ExitStack
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

# V1 SD viewport, one full-size record, and a glyph visible only in HD.
_SD_HEADER = b"MSPOSD\0" + struct.pack("<H4B2HB", 1, 30, 15, 36, 54, 180, 0, 2)
_CELLS = 60 * 22
_FLIGHT = (_SD_HEADER + struct.pack("<II", 7, _CELLS)
           + bytes(2 * (_CELLS - 1)) + struct.pack("<H", 0x141))


class _FileRow:
    path = ""

    def set_path(self, path):
        self.path = path


class WtfosSourceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ))  # PyQt can extend PATH on Windows.
        if find_spec("numpy") is None:
            raise unittest.SkipTest("Source integration requires NumPy")
        try:
            from PyQt6.QtWidgets import QApplication
        except ImportError as exc:
            raise unittest.SkipTest(f"Source integration requires Qt and NumPy: {exc}") from exc
        if os.name == "nt":
            stack.enter_context(patch("ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID"))
        import ui_style
        stack.enter_context(patch.object(ui_style, "set_ui_scale"))  # Also used at main import.
        import main
        cls.gui = main
        app = QApplication.instance()
        if app is not None and not isinstance(app, QApplication):
            raise unittest.SkipTest("A non-widget Qt application is already active")
        cls.app = app or QApplication(["wtfos-source-test", "-platform", "offscreen"])
        cls.addClassCleanup(delattr, cls, "app")

        # Only these handlers and controls run; no MainWindow, timers, player or updater.
        class FilesView(main.QWidget):
            def __init__(self):
                super().__init__()
                self.osd_data: main.OsdFile | None = None
                self._manual_hd_tiles = False
                self.osd_row, self.video_row = _FileRow(), _FileRow()
                self.osd_card = Mock()
                self._st = Mock()
                self._on_fw_changed = Mock()
                self._reload_font = Mock()
                self._refresh_preview = Mock()
                self._refresh_map_box = Mock()

                self.wtfos_status = main.QLabel(self)
                self.hd_check = main.QCheckBox(self)
                self.wtfos_hd_folder = main.QCheckBox(self)
                self.wtfos_recover = main.QCheckBox(self)
                self.wtfos_recover.toggled.connect(self._on_wtfos_recovery_toggled)
                self.hd_check.toggled.connect(self._on_hd_tiles_toggled)
                self.wtfos_hd_folder.toggled.connect(self._on_wtfos_folder_toggled)
                self.wtfos_hd_folder.hide()
                self.wtfos_status.hide()


            _load_osd = main.MainWindow._load_osd
            _clear_osd = main.MainWindow._clear_osd
            _show_wtfos_result = main.MainWindow._show_wtfos_result
            _on_wtfos_folder_toggled = main.MainWindow._on_wtfos_folder_toggled
            _on_wtfos_recovery_toggled = main.MainWindow._on_wtfos_recovery_toggled
            _set_detected_tiles = main.MainWindow._set_detected_tiles
            _on_hd_tiles_toggled = main.MainWindow._on_hd_tiles_toggled

        cls.View = FilesView

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        self.settings = self.root / "settings.json"
        stack.enter_context(patch.multiple(self.gui, _SETTINGS_FILE=str(self.settings),
                                          _WTFOS_HD_FOLDERS=set(), _OSD_OFFSET_MS=0,
                                          _COLORTRANS_SETTINGS={}, _WIDGET_SETTINGS=[],
                                          invalidate_track_caches=Mock()))
        self.view = self.View()

    def load(self, relative_path, raw=_FLIGHT):
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        self.view._load_osd(str(path))
        return path

    def assert_result(self, status, grid):
        osd = self.view.osd_data
        if osd is None or osd.header_validation is None:
            self.fail("No WTFOS validation result")
        self.assertEqual(osd.header_validation.status, status)
        self.assertEqual((osd.grid_cols, osd.grid_rows), grid)
        self.assertEqual(self.view.wtfos_hd_folder.isChecked(), status == "repaired")
        self.assertFalse(self.view.wtfos_hd_folder.isHidden())
        self.assertTrue(self.view.wtfos_recover.isHidden())
        self.assertFalse(self.view.wtfos_status.isHidden())
        self.assertEqual(self.view.wtfos_status.text(), "\n".join(osd.header_validation.messages))
        return osd

    def test_source_toggle_immediately_reparses_in_both_directions(self):
        path = self.load("goggles/flight.osd")
        self.assert_result("review", (30, 15))
        self.view.wtfos_hd_folder.setChecked(True)
        osd = self.assert_result("repaired", (60, 22))
        self.assertEqual(osd.frames[0].char_at(21, 59), 0x141)
        self.assertEqual(path.read_bytes(), _FLIGHT)
        self.view.wtfos_hd_folder.setChecked(False)
        self.assert_result("review", (30, 15))
        self.assertEqual(path.read_bytes(), _FLIGHT)
        self.assertEqual(json.loads(self.settings.read_text())["wtfos_hd_folders"], [])

    def test_only_exact_sidecar_folder_is_remembered(self):
        self.view.video_row.set_path(str(self.root / "flight.mp4"))
        first = self.load("known/flight.osd")
        self.view.wtfos_hd_folder.setChecked(True)
        self.assertEqual(json.loads(self.settings.read_text())["wtfos_hd_folders"],
                         [os.path.normcase(str(first.parent.resolve()))])
        self.view._clear_osd()
        self.gui._WTFOS_HD_FOLDERS.clear()
        self.gui._load_settings()
        self.load("known/next.osd")
        self.assert_result("repaired", (60, 22))

        self.view.video_row.set_path(str(first.with_suffix(".mp4")))
        for other in ("known/sub/flight.osd", "elsewhere/flight.osd"):
            with self.subTest(sidecar=other):
                self.load(other)
                self.assert_result("review", (30, 15))

    def test_hd_tiles_alone_do_not_authorize_repair(self):
        path = self.load("flight.osd")
        self.view.hd_check.setChecked(True)
        self.assert_result("review", (30, 15))
        self.view._load_osd(str(path))
        self.assertTrue(self.view.hd_check.isChecked())
        self.assert_result("review", (30, 15))

    def test_unreadable_settings_do_not_authorize_repair_or_get_overwritten(self):
        self.gui._WTFOS_HD_FOLDERS.add(os.path.normcase(str(self.root.resolve())))
        self.settings.write_text("[]", encoding="utf-8")
        with self.assertLogs("main", level="WARNING"):
            self.gui._load_settings()
            self.assertFalse(self.gui._save_settings())
        self.assertEqual(self.settings.read_text(encoding="utf-8"), "[]")
        self.load("flight.osd")
        self.assert_result("review", (30, 15))


    def test_confirm_hd_recovery_is_reversible_and_does_not_grant_folder_trust(self):
        incomplete = _FLIGHT + struct.pack('<II', 9, _CELLS) + bytes(2 * _CELLS - 114)
        with self.assertLogs('osd_parser', level='ERROR'):
            path = self.load('mixed/bad.osd', incomplete)
        self.assertIsNone(self.view.osd_data)
        self.assertIn('114 bytes missing', self.view.wtfos_status.text())
        self.assertFalse(self.view.wtfos_recover.isHidden())
        self.assertFalse(self.view.wtfos_recover.isChecked())
        self.assertIn('Confirm HD', self.view.wtfos_recover.text())
        with self.assertLogs('osd_parser', level='WARNING'):
            self.view.wtfos_recover.setChecked(True)
        osd = self.view.osd_data
        if osd is None or osd.header_validation is None:
            self.fail('Expected recovered OSD')
        self.assertEqual(osd.header_validation.status, 'recovered')
        self.assertEqual(osd.frame_count, 1)
        self.assertEqual(osd.frames[0].char_at(21, 59), 0x141)
        self.assertTrue(self.view.hd_check.isChecked())
        self.assertTrue(self.view.wtfos_recover.isChecked())
        self.assertTrue(self.view.wtfos_hd_folder.isHidden())
        self.assertIn('excluded', self.view.wtfos_status.text())
        with self.assertLogs('osd_parser', level='ERROR'):
            self.view.wtfos_recover.setChecked(False)
        self.assertIsNone(self.view.osd_data)
        self.assertFalse(self.view.hd_check.isChecked())
        self.assertEqual(path.read_bytes(), incomplete)
        self.load('mixed/next.osd')
        self.assert_result('review', (30, 15))
        self.assertFalse(self.settings.exists())

    def test_timestamp_recovery_is_not_reused_even_in_a_known_hd_folder(self):
        self.load('known/flight.osd')
        self.view.wtfos_hd_folder.setChecked(True)
        settings = self.settings.read_bytes()
        raw = (_FLIGHT[:9] + bytes.fromhex('3c 16 18 24 00 00') + _FLIGHT[15:]
               + struct.pack('<II', 5, _CELLS) + bytes(2 * _CELLS)
               + struct.pack('<II', 10, _CELLS) + bytes(2 * _CELLS))
        with self.assertLogs('osd_parser', level='ERROR'):
            path = self.load('known/out-of-order.osd', raw)
        self.assertIsNone(self.view.osd_data)
        self.assertIn('timestamp order', self.view.wtfos_recover.text())
        with self.assertLogs('osd_parser', level='WARNING'):
            self.view.wtfos_recover.setChecked(True)
        osd = self.view.osd_data
        if osd is None:
            self.fail('Expected timestamp-order recovery')
        self.assertEqual(osd.timestamps, [83, 116, 166])
        self.assertEqual(osd.frames[1].char_at(21, 59), 0x141)
        self.assertEqual(path.read_bytes(), raw)
        with self.assertLogs('osd_parser', level='ERROR'):
            self.load('known/next.osd', raw)
        self.assertIsNone(self.view.osd_data)
        self.assertFalse(self.view.wtfos_recover.isChecked())
        self.view._clear_osd()
        self.assertTrue(self.view.wtfos_recover.isHidden())
        self.assertEqual(self.settings.read_bytes(), settings)

    def test_invalid_selection_clears_last_flight(self):
        self.load("known/good.osd")
        self.view.wtfos_hd_folder.setChecked(True)
        self.assert_result("repaired", (60, 22))
        self.view.osd_card.clear.reset_mock()
        with self.assertLogs("osd_parser", level="ERROR"):
            failed = self.load("known/bad.osd", _FLIGHT[:-1])
        self.assertIsNone(self.view.osd_data)
        self.assertEqual(self.view.osd_row.path, str(failed))
        self.view.osd_card.clear.assert_called_once_with()
        self.assertTrue(self.view.wtfos_hd_folder.isHidden())
        self.assertFalse(self.view.wtfos_hd_folder.isChecked())
        self.assertFalse(self.view.wtfos_status.isHidden())
        self.assertTrue(self.view.wtfos_recover.isHidden())
        self.assertIn(failed.name, self.view.wtfos_status.text())
        self.assertIn("truncated", self.view.wtfos_status.text().lower())


if __name__ == "__main__":
    unittest.main()
