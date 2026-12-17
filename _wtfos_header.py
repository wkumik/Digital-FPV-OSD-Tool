# SPDX-License-Identifier: MIT
# Copyright (c) 2024-2025 VueOSD — https://github.com/wkumik/Digital-FPV-OSD-Tool
"""Validate WTFOS v1 canvas headers without decoding the frame payloads."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import Enum

MSPOSD_MAGIC = b'MSPOSD\x00'
MSPOSD_CELLS = 60 * 22
_SD_CELLS = 30 * 15

_HEADER_SIZE = 18
_CANVAS = slice(9, 15)  # cols, rows, tile width, tile height, u16 x offset
_HD_CANVAS = bytes.fromhex('3C 16 18 24 00 00')
_SD_CANVAS = bytes.fromhex('1E 0F 24 36 B4 00')
_RECORD = struct.Struct('<II')  # video frame index, number of u16 characters
_HD_RECORD_SIZE = _RECORD.size + 2 * MSPOSD_CELLS


class WtfosRecovery(Enum):
    """Per-recording choices, never implied by the known-HD folder setting."""

    COMPLETE_HD_FRAMES = 'complete_hd_frames'
    TIMESTAMP_ORDER = 'timestamp_order'


@dataclass(frozen=True)
class WtfosValidation:
    """Outcome and number of complete, valid frame records before EOF or error."""

    status: str
    frame_count: int
    messages: tuple[str, ...]
    recovery: WtfosRecovery | None = None  # offered on failure, applied on recovery
    excluded_index: int | None = None  # first unavailable video frame in a recovered prefix

    @property
    def prefer_hd(self) -> bool | None:
        if self.status in ('hd', 'repaired', 'recovered'):
            return True
        if self.status == 'sd':
            return False
        return None


def _preserved(status: str, frame_count: int, reason: str,
               recovery: WtfosRecovery | None = None) -> WtfosValidation:
    return WtfosValidation(status, frame_count, (reason + ' Original file preserved.',), recovery)


def _can_sort_first(data: bytes, first_index: int) -> bool:
    """After a first-index reversal, verify every later HD record, including EOF."""
    if data[_CANVAS] != _HD_CANVAS or (len(data) - _HEADER_SIZE) % _HD_RECORD_SIZE:
        return False
    previous = -1
    for offset in range(_HEADER_SIZE + _HD_RECORD_SIZE, len(data), _HD_RECORD_SIZE):
        index, cells = _RECORD.unpack_from(data, offset)
        if cells != MSPOSD_CELLS or index <= previous or index == first_index:
            return False
        previous = index
    # The first timestamp must fit within the subsequent, strictly ordered flight.
    return previous > first_index


def _scan_records(data: bytes) -> tuple[int, int | None] | WtfosValidation:
    """Return frame count and common cell count (None if mixed), or a strict failure."""
    offset = _HEADER_SIZE
    end = len(data)
    frame_count = 0
    common_cells = None
    previous_index = -1
    while offset < end:
        if end - offset < _RECORD.size:
            return _preserved('invalid', frame_count, f'Truncated frame header at byte {offset}.')
        index, cells = _RECORD.unpack_from(data, offset)
        if index < previous_index:
            option = None
            if frame_count == 1 and common_cells == MSPOSD_CELLS and _can_sort_first(data, previous_index):
                option = WtfosRecovery.TIMESTAMP_ORDER
            reason = f'Frame index decreased from {previous_index} to {index} at record {frame_count + 1}.'
            return _preserved('invalid', frame_count, reason, option)
        offset += _RECORD.size + 2 * cells
        if offset > end:
            option = None
            if common_cells == cells == MSPOSD_CELLS and data[_CANVAS] in (_SD_CANVAS, _HD_CANVAS):
                option = WtfosRecovery.COMPLETE_HD_FRAMES
            missing = offset - end
            unit = 'byte' if missing == 1 else 'bytes'
            reason = (f'Truncated character payload for frame {index}: '
                      f'{missing} {unit} missing. Complete records: {frame_count}.')
            return _preserved('invalid', frame_count, reason, option)

        if frame_count == 0:
            common_cells = cells
        elif cells != common_cells:
            common_cells = None
        previous_index = index
        frame_count += 1

    if frame_count == 0:
        return _preserved('invalid', 0, 'WTFOS v1 header has no frame records.')
    return frame_count, common_cells


def _repair_hd_header(data: bytes, frame_count: int) -> bytes | None:
    # Join and compare views so the only full-size allocation is the result.
    view = memoryview(data)
    prefix, suffix = view[:_CANVAS.start], view[_CANVAS.stop:]
    repaired = b''.join((prefix, _HD_CANVAS, suffix))
    if (len(repaired) == len(data)
            and repaired.startswith(prefix) and repaired.endswith(suffix)
            and repaired[_CANVAS] == _HD_CANVAS
            and _scan_records(repaired) == (frame_count, MSPOSD_CELLS)):
        return repaired
    return None



def validate_wtfos_osd(data: bytes, *, expected_hd: bool = False) -> tuple[bytes, WtfosValidation]:
    """Return the original bytes unless a verified SD-to-HD repair is requested.

    A full 1320-character payload alone cannot distinguish HD from padded SD.
    Only an explicit HD expectation resolves that ambiguity.
    """
    if len(data) < _HEADER_SIZE:
        return data, _preserved('invalid', 0, 'Incomplete WTFOS v1 header (expected 18 bytes).')
    if not data.startswith(MSPOSD_MAGIC):
        return data, _preserved('unsupported', 0, 'Unrecognized MSPOSD signature.')
    version = struct.unpack_from('<H', data, 7)[0]
    if version != 1:
        return data, _preserved('unsupported', 0, f'MSPOSD version {version}: v1 header repair not applicable.')

    scan = _scan_records(data)
    if isinstance(scan, WtfosValidation):
        return data, scan
    frame_count, cells = scan

    canvas = data[_CANVAS]
    if canvas == _HD_CANVAS:
        mode, expected_cells = 'hd', MSPOSD_CELLS
    elif canvas == _SD_CANVAS:
        mode, expected_cells = 'sd', _SD_CELLS
    else:
        reason = f"Unrecognized WTFOS v1 canvas header ({canvas.hex(' ')})."
        return data, _preserved('review', frame_count, reason)

    frames = f'{frame_count} frame' if frame_count == 1 else f'{frame_count} frames'
    if cells == expected_cells:
        message = (f'Verified WTFOS v1 {mode.upper()} header: {frames}, '
                   f'{cells} characters per frame. No repair needed.')
        return data, WtfosValidation(mode, frame_count, (message,))
    if cells is None:
        return data, _preserved('review', frame_count, 'Frames have mixed character counts; automatic repair skipped.')
    if canvas != _SD_CANVAS or cells != MSPOSD_CELLS:
        reason = f'The {mode.upper()} header expects {expected_cells} characters per frame; found {cells}.'
        return data, _preserved('review', frame_count, reason)

    detected = f'Detected {frames} with {cells} characters per frame under an SD (30x15) header.'
    if expected_hd is not True:
        reason = detected + ' Ambiguous source (possibly padded SD); automatic repair skipped.'
        return data, _preserved('review', frame_count, reason)

    repaired = _repair_hd_header(data, frame_count)
    if repaired is None:
        return data, _preserved('invalid', frame_count, 'The repaired HD header failed verification.')
    return repaired, WtfosValidation('repaired', frame_count, (
        detected, 'Repaired the WTFOS v1 canvas header from SD (30x15) to HD (60x22). Payload unchanged.',
    ))


def recover_wtfos_osd(data: bytes, mode: WtfosRecovery, *, expected_hd: bool = False) -> tuple[bytes, WtfosValidation]:
    """Prepare a decoder input only for the exact failure the user accepted."""
    _, failure = validate_wtfos_osd(data)
    if failure.recovery is None or failure.recovery is not mode:
        return data, _preserved('invalid', 0, 'Requested recovery does not match this recording. Reopen the file.')

    if mode is WtfosRecovery.TIMESTAMP_ORDER:
        # The decoder already sorts decoded frames. Do not rewrite any indices or move bytes.
        count = (len(data) - _HEADER_SIZE) // _HD_RECORD_SIZE
        message = f'Recovery: using all {count} HD frames in timestamp order. No timestamps changed.'
        return data, WtfosValidation('recovered', count, (*failure.messages, message), mode)

    # Revalidate just the complete prefix. An SD header still requires explicit HD confirmation.
    count = failure.frame_count
    end = _HEADER_SIZE + count * _HD_RECORD_SIZE
    excluded_index, _ = _RECORD.unpack_from(data, end)
    decoded, report = validate_wtfos_osd(data[:end], expected_hd=expected_hd)
    if report.status not in ('hd', 'repaired') or report.frame_count != count:
        return data, _preserved('invalid', count, 'Cannot confirm an HD canvas for the complete frames.', mode)
    canvas = ' Corrected the SD header in memory.' if report.status == 'repaired' else ''
    message = (f'Recovery: excluded the incomplete final record. Complete HD frames: {count}.'
               f'{canvas} OSD stops at video frame {excluded_index}.')
    return decoded, WtfosValidation('recovered', count, (*failure.messages, message), mode, excluded_index)
