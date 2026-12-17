# SPDX-License-Identifier: MIT
# Copyright (c) 2024-2025 VueOSD — https://github.com/wkumik/Digital-FPV-OSD-Tool
"""Export synthetic WTFOS sidecars through the real parser, stopping at renderer setup."""

import struct
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import ANY, patch, sentinel

from _wtfos_header import WtfosRecovery
from osd_parser import WtfosValidationError, parse_osd

try:
    import video_processor as vp
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "PIL"}:
        raise
    raise unittest.SkipTest(f"Missing export dependency: {exc.name}") from exc


class _RendererReached(Exception):
    """Stop the real overlay/chroma pipeline before it starts any workers."""


# V1 bytes 9:15: columns, rows, tile width/height, little-endian x offset.
_SD = bytes.fromhex("1e 0f 24 36 b4 00")
_HD = bytes.fromhex("3c 16 18 24 00 00")


def _v1(canvas, *records):
    return (b"MSPOSD\0" + struct.pack("<H", 1) + canvas + struct.pack("<HB", 0, 2)
            + b"".join(records))


def _record(index, cells, *markers):
    payload = bytearray(2 * cells)
    for row, col, glyph in markers:
        struct.pack_into("<H", payload, 2 * (22 * col + row), glyph)
    return struct.pack("<II", index, cells) + payload


_FULL_RECORD = _record(7, 60 * 22, (3, 7, 0x141), (18, 41, 0x2AB))
_SD_RECORD = _record(7, 30 * 15, (3, 7, 0x141))


class ExportFrameCountTest(unittest.TestCase):
    def test_microsecond_probe_durations_keep_the_last_frame(self):
        for duration, count in ((244.333333, 14660), (140.100000, 8406), (253.083333, 15185),
                                (215.983333, 12959), (262.083333, 15725)):
            with self.subTest(duration=duration):
                self.assertEqual(vp._output_frame_count(duration, 60.0), count)

    def test_partial_trim_still_rounds_down_and_short_clips_keep_one_frame(self):
        self.assertEqual(vp._output_frame_count(1.999, 60.0), 119)
        self.assertEqual(vp._output_frame_count(1.0, 25.0), 25)
        self.assertEqual(vp._output_frame_count(0.001, 60.0), 1)


@unittest.skipUnless(vp.PIL_OK, "Pillow is not installed")
class WtfosExportTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        folder = Path(stack.enter_context(TemporaryDirectory()))
        self.path = folder / "flight-HD.osd"
        self.folder = folder
        self.cfg = vp.ProcessingConfig("source-4k.mp4", str(folder / "out.mp4"),
                                       osd_file=str(self.path), font_folder=str(folder))
        self.messages = []

        def stub(name, **kwargs):
            return stack.enter_context(patch.object(vp, name, **kwargs))

        stub("find_ffmpeg", return_value="ffmpeg")
        self.info = stub("get_video_info", return_value={
            "width": 3840, "height": 2160, "fps": 60.0, "duration": 1.0,
        })
        fonts = {True: sentinel.hd_font, False: sentinel.sd_font}
        self.font = stub("load_font", side_effect=lambda folder, prefer_hd: fonts[prefer_hd])
        self.renderer = stub("OsdRenderer", side_effect=_RendererReached)
        self.popen = stack.enter_context(patch("subprocess.Popen", side_effect=AssertionError(
            "export setup must not start a subprocess")))

    def progress(self, percent, message):
        self.messages.append((percent, message))

    def export(self, raw, progress=None):
        self.path.write_bytes(raw)
        try:
            return vp.process_video(self.cfg, progress)
        finally:
            self.assertEqual(self.path.read_bytes(), raw, "export changed the source OSD")

    def assert_renderer(self, raw, cols, rows, hd, progress=None):
        with self.assertRaises(_RendererReached):
            self.export(raw, progress)
        font = sentinel.hd_font if hd else sentinel.sd_font
        self.renderer.assert_called_with(3840, 2160, font, ANY, grid_cols=cols, grid_rows=rows)
        self.popen.assert_not_called()

    def test_known_hd_passes_repaired_grid_glyph_and_log_to_export(self):
        self.cfg.expected_hd = True
        with patch.object(vp, "_overlay_pipeline", wraps=vp._overlay_pipeline) as overlay:
            self.assert_renderer(_v1(_SD, _FULL_RECORD), 60, 22, True, self.progress)
        osd = overlay.call_args.args[2]  # Actual frames handed to the overlay pipeline.
        self.assertEqual(osd.header_validation.status, "repaired")
        self.assertEqual(osd.frames[0].char_at(18, 41), 0x2AB)  # Outside the SD viewport.
        self.assertEqual(self.messages, [(0, f"[OSD] {self.path.name}: {m}")
                                         for m in osd.header_validation.messages])

    def test_native_hd_needs_no_source_hint(self):
        self.assert_renderer(_v1(_HD, _FULL_RECORD), 60, 22, True)

    def test_genuine_sd_selects_sd_font_for_chroma_export(self):
        self.cfg.transparent_export = True
        self.assert_renderer(_v1(_SD, _SD_RECORD), 30, 15, False)

    def test_review_keeps_grid_and_font_choice_does_not_authorize_repair(self):
        raw = _v1(_SD, _FULL_RECORD)
        for override, font_hd in ((None, True), (False, False), (True, True)):
            with self.subTest(override=override):
                self.cfg.prefer_hd = override
                with self.assertLogs("osd_parser", level="WARNING") as logs:
                    self.assert_renderer(raw, 30, 15, font_hd)
                self.assertIn("ambiguous", "\n".join(logs.output).lower())

    def test_preparsed_data_respects_manual_override_without_reparse_or_log(self):
        original = _v1(_SD, _SD_RECORD)
        loaded = self.path.with_name("loaded.osd")
        loaded.write_bytes(original)
        self.cfg.osd_data = parse_osd(str(loaded))
        self.cfg.prefer_hd = True
        # An existing but truncated sidecar would fail the export if reparsed.
        self.assert_renderer(_v1(_HD, _FULL_RECORD)[:-1], 30, 15, True, self.progress)
        self.assertEqual(self.messages, [])
        self.assertEqual(loaded.read_bytes(), original)

    def test_explicit_recovery_exports_the_same_frames_as_preview_and_warns(self):
        for mode, raw, count in (
            (WtfosRecovery.COMPLETE_HD_FRAMES, _v1(_SD, _FULL_RECORD, _record(9, 1320)[:-114]), 1),
            (WtfosRecovery.TIMESTAMP_ORDER, _v1(_HD, _FULL_RECORD, _record(5, 1320), _record(9, 1320)), 3),
        ):
            with self.subTest(mode=mode):
                self.path.write_bytes(raw)
                with self.assertLogs('osd_parser', level='WARNING'):
                    preview = parse_osd(str(self.path), expected_hd=True, recovery=mode)
                self.cfg.osd_data = preview
                self.messages.clear()
                with patch.object(vp, '_overlay_pipeline', wraps=vp._overlay_pipeline) as overlay:
                    self.assert_renderer(raw, 60, 22, True, self.progress)
                self.assertIs(overlay.call_args.args[2], preview)
                self.assertEqual(preview.frame_count, count)
                self.assertIn('[OSD] Recovery:', self.messages[0][1])

    def test_invalid_v1_stops_before_font_probe_renderer_or_clean_fallback(self):
        self.cfg.expected_hd = True
        raw = _v1(_SD, _FULL_RECORD, _record(8, 60 * 22)[:-1])
        with self.assertLogs("osd_parser", level="ERROR"), self.assertRaises(WtfosValidationError) as raised:
            self.export(raw, self.progress)
        message = str(raised.exception)
        self.assertIn(self.path.name, message)
        self.assertIn("truncated", message.lower())
        self.assertEqual(self.messages, [(0, message)])
        self.font.assert_not_called()
        self.info.assert_not_called()
        self.renderer.assert_not_called()
        self.popen.assert_not_called()

    def test_unrelated_load_error_preserves_legacy_fallback(self):
        with patch.object(vp, "_reencode_only", return_value=True) as clean:
            self.assertTrue(self.export(b"BTFL", self.progress))  # Incomplete Ruby header.
        clean.assert_called_once_with("ffmpeg", self.cfg, self.progress)
        self.font.assert_called_once_with(self.folder, prefer_hd=True)
        self.assertEqual(len(self.messages), 1)
        self.assertTrue(self.messages[0][1].startswith("⚠ OSD: "))
        self.popen.assert_not_called()


@unittest.skipUnless(vp.PIL_OK, "Pillow is not installed")
class WtfosPixelTest(unittest.TestCase):
    def test_repair_renders_like_native_hd_in_preview_and_export(self):
        from PIL import Image

        from font_loader import OsdFont
        from osd_renderer import OsdRenderConfig, OsdRenderer, render_osd_frame

        # One opaque glyph in a small synthetic atlas. At unit scale each
        # HD cell is 2x3, so its expected pixel rectangle is unambiguous.
        atlas = Image.new('RGBA', (2, 256 * 3))
        atlas.paste('white', (0, 65 * 3, 2, 66 * 3))
        font = OsdFont(atlas, 2, 3)
        cfg = OsdRenderConfig(show_srt_bar=False)
        background = Image.new('RGBA', (120, 66))
        record = _record(7, 1320, (18, 41, 65))
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'grid.osd'
            for canvas, known in ((_HD, False), (_SD, True), (_SD, False)):
                with self.subTest(canvas=canvas, known=known):
                    path.write_bytes(_v1(canvas, record))
                    osd = parse_osd(str(path), expected_hd=known)
                    frame = osd.frames[0]
                    preview = render_osd_frame(background, frame, font, cfg)
                    renderer = OsdRenderer(120, 66, font, cfg, osd.grid_cols, osd.grid_rows)
                    export = Image.fromarray(renderer.composite(frame))
                    bbox = (82, 54, 84, 57) if canvas == _HD or known else None
                    self.assertEqual(preview.getchannel('A').getbbox(), bbox)
                    self.assertEqual(export.tobytes(), preview.tobytes())


if __name__ == "__main__":
    unittest.main()
