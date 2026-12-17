# SPDX-License-Identifier: MIT
# Copyright (c) 2024-2025 VueOSD — https://github.com/wkumik/Digital-FPV-OSD-Tool
"""WTFOS header regressions. All fixtures are synthetic unless WTFOS_SAMPLE_DIR
is explicitly set to a directory containing original .osd recordings.
"""

import os
import struct
import unittest
from dataclasses import FrozenInstanceError, fields
from pathlib import Path
from tempfile import TemporaryDirectory

from _wtfos_header import WtfosRecovery, recover_wtfos_osd, validate_wtfos_osd
from osd_parser import WtfosValidationError, parse_osd

_MAGIC = b'MSPOSD\0'
# Bytes 9:15: active cols/rows, tile width/height, little-endian x offset.
_SD = bytes.fromhex('1e 0f 24 36 b4 00')
_HD = bytes.fromhex('3c 16 18 24 00 00')
_RECORD = struct.Struct('<II')

# The labels identify size/count regressions, not the contents of our fixtures.
_CASES = (
    ('DJIG0239', 6_024_218, 2275, 'repaired'),
    ('DJIG0244', 2_083_994, 787, 'hd'),
    ('DJIG0245', 6_156_618, 2325, 'repaired'),
    ('DJIG0246', 5_211_282, 1968, 'repaired'),
    ('DJIG0252', 1_480_250, 559, 'repaired'),
    ('DJIG0255', 7_215_818, 2725, 'repaired'),
    ('DJIG0256', 5_918_298, 2235, 'repaired'),
)
_RECOVERY_CASES = (
    ('DJIG0240', 3_145_728, 1187, WtfosRecovery.COMPLETE_HD_FRAMES),
    ('DJIG0254', 6_792_138, 2565, WtfosRecovery.TIMESTAMP_ORDER),
)


def _v1(canvas):
    # Both y-offset bytes and the variant (INAV) are deliberately nonzero.
    return _MAGIC + struct.pack('<H', 1) + canvas + struct.pack('<HB', 0x0123, 2)


def _v2(canvas):
    return _MAGIC + struct.pack('<H', 2) + canvas + struct.pack('<H', 9) + b'INAV\0'


def _glyphs(cells, *markers):
    payload = bytearray(2 * cells)
    for cell, glyph in markers:
        struct.pack_into('<H', payload, 2 * cell, glyph)
    return bytes(payload)


# The last cell alone can't distinguish column-major from row-major indexing.
_HD_A = _glyphs(1320, (7 * 22 + 3, 0x141), (59 * 22 + 21, 0x2FE))
_HD_B = _glyphs(1320, (7 * 22 + 3, 0x185), (59 * 22 + 21, 0x32A))
_SD_PAYLOAD = _glyphs(450, (7 * 22 + 3, 0x141))


def _record(video_index, payload):
    return _RECORD.pack(video_index, len(payload) // 2) + payload


def _synthetic(canvas, frame_count):
    return _v1(canvas) + b''.join(
        _record(7 + 3 * i, (_HD_A, _HD_B)[i % 2]) for i in range(frame_count))


class _ValidationCase(unittest.TestCase):
    def assert_report(self, report, status, count):
        self.assertEqual(report.status, status)
        self.assertEqual(report.frame_count, count)
        self.assertIs(report.prefer_hd, {'hd': True, 'repaired': True, 'recovered': True, 'sd': False}.get(status))
        self.assertIsInstance(report.messages, tuple)
        self.assertTrue(report.messages)
        for message in report.messages:
            self.assertIsInstance(message, str)
            self.assertTrue(message.strip())


class WtfosHeaderTest(_ValidationCase):
    def assert_preserved(self, raw, status, count, **options):
        output, report = validate_wtfos_osd(raw, **options)
        self.assert_report(report, status, count)
        self.assertIsInstance(output, bytes)
        self.assertTrue(output == raw, f'{status} must preserve every byte')

    def assert_regression(self, raw, size, count, status):
        self.assertEqual(len(raw), size)
        self.assertEqual(raw[9:15], _HD if status == 'hd' else _SD)
        output, report = validate_wtfos_osd(raw, expected_hd=True)
        self.assert_report(report, status, count)
        self.assertIsInstance(output, bytes)
        self.assertEqual(len(output), size)
        self.assertEqual(output[:18], raw[:9] + _HD + raw[15:18])
        # Compare all records without copying or printing multi-megabyte blobs.
        self.assertTrue(memoryview(output)[18:] == memoryview(raw)[18:],
                        'frame indices, counts or glyph bytes changed')
        self.assert_preserved(output, 'hd', count, expected_hd=True)

    def test_synthetic_size_and_record_count_regressions(self):
        for reference, size, count, status in _CASES:
            with self.subTest(reference=reference):
                raw = _synthetic(_HD if status == 'hd' else _SD, count)
                self.assert_regression(raw, size, count, status)

    def assert_recovery_regression(self, raw, size, count, mode):
        self.assertEqual(len(raw), size)
        truncated = mode is WtfosRecovery.COMPLETE_HD_FRAMES
        self.assertEqual(raw[9:15], _SD if truncated else _HD)
        for known in (False, True):
            original, strict = validate_wtfos_osd(raw, expected_hd=known)
            self.assertIs(original, raw)
            self.assert_report(strict, 'invalid', count if truncated else 1)
            self.assertIs(strict.recovery, mode)
        output, report = recover_wtfos_osd(raw, mode, expected_hd=truncated)
        self.assert_report(report, 'recovered', count)
        self.assertIs(report.recovery, mode)
        if truncated:
            self.assertIn('114 bytes missing', report.messages[0])
            self.assertEqual(report.excluded_index, 8177)
            self.assertEqual(len(output), 18 + count * 2648)
            self.assertEqual(output[:15], raw[:9] + _HD)
            self.assertTrue(memoryview(output)[15:] == memoryview(raw)[15:len(output)])
            self.assert_preserved(output, 'hd', count)
        else:
            self.assertIn('70 to 5 at record 2', report.messages[0])
            self.assertIs(output, raw, 'timestamp recovery must not rewrite any bytes')

    def test_synthetic_recovery_regressions(self):
        for stem, size, count, mode in _RECOVERY_CASES:
            with self.subTest(stem=stem):
                if mode is WtfosRecovery.COMPLETE_HD_FRAMES:
                    raw = _synthetic(_SD, count) + _record(8177, _HD_B)[:-114]
                else:
                    raw = _v1(_HD) + _record(70, _HD_A) + b''.join(
                        _record(5 + i * 3, _HD_B) for i in range(count - 1))
                self.assert_recovery_regression(raw, size, count, mode)

    @unittest.skipUnless(os.environ.get('WTFOS_SAMPLE_DIR'), 'WTFOS_SAMPLE_DIR not set')
    def test_opt_in_recordings_read_only(self):
        directory = Path(os.environ['WTFOS_SAMPLE_DIR'])
        checked = 0
        for stem, size, count, status in (*_CASES, *_RECOVERY_CASES):
            with self.subTest(stem=stem):
                path = directory / f'{stem}.osd'
                if not path.is_file():
                    self.skipTest(f'{path.name} not provided')
                checked += 1
                if isinstance(status, WtfosRecovery):
                    self.assert_recovery_regression(path.read_bytes(), size, count, status)
                else:
                    self.assert_regression(path.read_bytes(), size, count, status)
        self.assertGreater(checked, 0, 'WTFOS_SAMPLE_DIR has no recognized recording fixtures')

    def test_recovery_refuses_other_damage_wrong_mode_and_unconfirmed_sd(self):
        head = _record(70, _HD_A)
        early = _record(5, _HD_B)
        end = _record(80, _HD_A)
        for label, raw in (
                ('no complete frames', _v1(_SD) + head[:-114]),
                ('unknown grid', _v1(bytes(6)) + head + end[:-114]),
                ('partial frame header', _v1(_SD) + head + end[:7]),
                ('overclaimed size', _v1(_SD) + head + _RECORD.pack(80, 0xFFFFFFFF)),
                ('mixed prefix', _v1(_SD) + _record(2, _SD_PAYLOAD) + head + end[:-114]),
                ('reversal with SD header', _v1(_SD) + head + early + end),
                ('truncated and reversed', _v1(_HD) + head + early + end[:-1]),
                ('another reversal', _v1(_HD) + head + early + end + head),
                ('late mixed counts', _v1(_HD) + head + early + _record(77, _SD_PAYLOAD) + end),
                ('duplicate timestamp', _v1(_HD) + head + early + head + end),
                ('first timestamp outside flight', _v1(_HD) + head + early + _record(6, _HD_A))):
            with self.subTest(label=label):
                _, failure = validate_wtfos_osd(raw, expected_hd=True)
                self.assertEqual(failure.status, 'invalid')
                self.assertIsNone(failure.recovery)
                for mode in WtfosRecovery:
                    output, report = recover_wtfos_osd(raw, mode, expected_hd=True)
                    self.assertIs(output, raw)
                    self.assertEqual(report.status, 'invalid')
        truncated = _v1(_SD) + head + end[:-114]
        for mode, known in ((WtfosRecovery.COMPLETE_HD_FRAMES, False), (WtfosRecovery.TIMESTAMP_ORDER, True)):
            output, report = recover_wtfos_osd(truncated, mode, expected_hd=known)
            self.assertIs(output, truncated)
            self.assertEqual(report.status, 'invalid')

    def test_report_is_frozen(self):
        _, report = validate_wtfos_osd(_synthetic(_HD, 1))
        self.assert_report(report, 'hd', 1)
        for field in fields(report):
            with self.subTest(field=field.name), self.assertRaises(FrozenInstanceError):
                setattr(report, field.name, getattr(report, field.name))

    def test_full_buffer_does_not_authorize_repair_by_default(self):
        # A recorder can store all 1320 cells while using only the SD viewport.
        padded_sd = _glyphs(1320, (29 * 22 + 14, 0x173))
        for label, payload in (('padded SD', padded_sd), ('glyph outside SD', _HD_A)):
            with self.subTest(label=label):
                self.assert_preserved(_v1(_SD) + _record(7, payload), 'review', 1)

    def test_genuine_sd_even_with_hd_hint(self):
        raw = _v1(_SD) + _record(7, _SD_PAYLOAD) + _record(12, _SD_PAYLOAD)
        for hint in (False, True):
            with self.subTest(expected_hd=hint):
                self.assert_preserved(raw, 'sd', 2, expected_hd=hint)

    def test_mixed_counts_and_hd_header_with_non_hd_payload_need_review(self):
        for canvas, payloads in ((_SD, (_HD_A, _SD_PAYLOAD, _HD_B)),
                                 (_SD, (_HD_A, b'')),  # A complete zero-count record still isn't HD.
                                 (_HD, (_SD_PAYLOAD, _SD_PAYLOAD))):
            with self.subTest(canvas=canvas):
                raw = _v1(canvas) + b''.join(_record(i, p) for i, p in enumerate(payloads))
                self.assert_preserved(raw, 'review', len(payloads), expected_hd=True)

    def test_unsupported_signature_and_versions(self):
        v1 = _v1(_SD)
        for label, header in (('wrong signature', b'MSPOSD!' + v1[7:]),
                              ('v2', _v2(_SD)),
                              ('unknown version', _MAGIC + struct.pack('<H', 257) + v1[9:])):
            with self.subTest(label=label):
                self.assert_preserved(header + _record(7, _HD_A), 'unsupported', 0, expected_hd=True)

    def test_near_match_is_not_a_known_canvas(self):
        for canvas in (_SD, _HD):
            for i in range(len(canvas)):
                with self.subTest(canvas=canvas, header_offset=9 + i):
                    changed = bytearray(canvas)
                    changed[i] ^= 1
                    raw = _v1(bytes(changed)) + _record(7, _HD_A)
                    self.assert_preserved(raw, 'review', 1, expected_hd=True)

    def test_late_equal_index_allowed_but_decrease_invalidates_stream(self):
        prefix = _v1(_HD) + b''.join(_record(i, _HD_A) for i in range(120, 160))
        for index, status, count in ((159, 'hd', 42), (158, 'invalid', 40)):
            with self.subTest(index=index):
                raw = prefix + _record(index, _HD_B) + _record(161, _HD_A)
                self.assert_preserved(raw, status, count, expected_hd=True)

    def test_structural_errors_never_repair_or_silently_drop_a_tail(self):
        header = _v1(_SD)
        good = header + _record(7, _HD_A)
        for label, raw, valid_count in (
                ('empty file', b'', 0),
                ('partial magic', _MAGIC[:4], 0),
                ('missing version', _MAGIC, 0),
                ('incomplete v1 header', header[:-1], 0),
                ('no frames', header, 0),
                ('incomplete record header', header + _RECORD.pack(7, 1320)[:7], 0),
                ('unrecognized canvas and broken tail', _v1(bytes(6)) + _record(10, _HD_B)[:-1], 0),
                ('size out of bounds', good + _RECORD.pack(10, 0xFFFFFFFF) + b'\x01\x00', 1),
                ('incomplete glyph payload', good + _record(10, _HD_B)[:-1], 1),
                ('trailing byte', good + b'\x00', 1)):
            with self.subTest(label=label):
                self.assert_preserved(raw, 'invalid', valid_count, expected_hd=True)

    def test_matching_regression_size_cannot_hide_bad_record_count(self):
        # Same byte length as the 559-frame case; the last record overclaims one glyph.
        raw = _synthetic(_SD, 558) + _RECORD.pack(3000, 1321) + _HD_B
        self.assertEqual(len(raw), 1_480_250)
        self.assert_preserved(raw, 'invalid', 558, expected_hd=True)


class ParseOsdHeaderTest(_ValidationCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'telemetry.osd'

    def test_known_hd_repairs_in_memory_and_decodes_both_axes(self):
        raw = _synthetic(_SD, 2)
        self.path.write_bytes(raw)
        messages = []
        osd = parse_osd(str(self.path), video_fps=25, expected_hd=True, log=messages.append)
        report = osd.header_validation
        if report is None:
            self.fail('WTFOS v1 must include a validation report')
        self.assert_report(report, 'repaired', 2)
        self.assertEqual((osd.grid_cols, osd.grid_rows), (60, 22))
        self.assertEqual([(f.time_ms, f.char_at(3, 7), f.char_at(21, 59)) for f in osd.frames],
                         [(280, 0x141, 0x2FE), (400, 0x185, 0x32A)])
        self.assertEqual(messages, [f'[OSD] {self.path.name}: {m}'
                                    for m in report.messages])
        self.assertTrue(self.path.read_bytes() == raw, 'parse_osd must not rewrite the input')

    def test_unknown_source_keeps_sd_viewport_with_22_row_storage_stride(self):
        raw = _synthetic(_SD, 2)
        self.path.write_bytes(raw)
        osd = parse_osd(str(self.path), video_fps=25)
        self.assert_report(osd.header_validation, 'review', 2)
        self.assertEqual((osd.grid_cols, osd.grid_rows), (30, 15))
        self.assertEqual([f.char_at(3, 7) for f in osd.frames], [0x141, 0x185])
        self.assertTrue(self.path.read_bytes() == raw)

    def test_invalid_v1_raises_even_after_a_complete_frame(self):
        raw = _synthetic(_SD, 1) + _record(10, _HD_B)[:-1]
        self.path.write_bytes(raw)
        with self.assertRaises(ValueError):
            parse_osd(str(self.path), video_fps=25, expected_hd=True)
        self.assertTrue(self.path.read_bytes() == raw)

    def test_complete_prefix_does_not_freeze_telemetry_outside_its_interval(self):
        raw = _v1(_SD) + _record(766, _HD_A) + _record(8170, _HD_B) + _record(8177, _HD_A)[:-114]
        self.path.write_bytes(raw)
        with self.assertLogs('osd_parser', level='WARNING'):
            osd = parse_osd(str(self.path), video_fps=60, expected_hd=True,
                            recovery=WtfosRecovery.COMPLETE_HD_FRAMES)
        self.assert_report(osd.header_validation, 'recovered', 2)
        self.assertEqual(osd.timestamps, [12766, 136166])
        self.assertIsNone(osd.frame_at_time(12765))
        self.assertIs(osd.frame_at_time(12766), osd.frames[0])
        self.assertIs(osd.frame_at_time(136282), osd.frames[1])
        self.assertIsNone(osd.frame_at_time(136283))
        self.assertIsNone(osd.frame_at_time(140000))
        self.assertEqual(self.path.read_bytes(), raw)

    def test_explicit_timestamp_recovery_keeps_the_glyphs_with_their_indices(self):
        raw = _v1(_HD) + _record(70, _HD_A) + _record(5, _HD_B) + _record(80, _HD_B)
        self.path.write_bytes(raw)
        with self.assertLogs('osd_parser', level='ERROR'), self.assertRaises(WtfosValidationError) as error:
            parse_osd(str(self.path), expected_hd=True)
        self.assertIs(error.exception.recovery, WtfosRecovery.TIMESTAMP_ORDER)
        with self.assertLogs('osd_parser', level='WARNING'):
            osd = parse_osd(str(self.path), video_fps=25, recovery=error.exception.recovery)
        self.assert_report(osd.header_validation, 'recovered', 3)
        self.assertEqual(osd.timestamps, [200, 2800, 3200])
        self.assertEqual([(f.time_ms, f.char_at(21, 59)) for f in osd.frames],
                         [(200, 0x32A), (2800, 0x2FE), (3200, 0x32A)])
        self.assertEqual(self.path.read_bytes(), raw)

    def test_v2_is_still_decoded_without_v1_repair(self):
        self.path.write_bytes(_v2(_SD) + _record(10, _HD_A))
        osd = parse_osd(str(self.path), video_fps=25, expected_hd=True)
        self.assertEqual((osd.grid_cols, osd.grid_rows), (30, 15))
        self.assertEqual([(f.time_ms, f.char_at(3, 7)) for f in osd.frames], [(400, 0x141)])

    def test_legacy_ruby_file_still_reads(self):
        raw = b'BTFL' + bytes(36) + struct.pack('<I', 1234) + _glyphs(53 * 20, (53 + 2, 0x142))
        self.path.write_bytes(raw)
        osd = parse_osd(str(self.path), video_fps=25, expected_hd=True)
        self.assertEqual((osd.grid_cols, osd.grid_rows), (53, 20))
        self.assertEqual([(f.time_ms, f.char_at(1, 2)) for f in osd.frames], [(1234, 0x142)])


if __name__ == '__main__':
    unittest.main()
