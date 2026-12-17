# VueOSD — Digital FPV OSD Tool

Overlay MSP-OSD data onto FPV DVR video footage. Supports Betaflight, INAV, ArduPilot, and BetaFPV P1. Compatible with [Ruby FPV](https://rubyfpv.com/) and [Onyx FPV](https://onyxfpv.com/) via standard MSP-OSD format.

Reads `.osd` and `.srt` files recorded alongside your DVR video and renders the
HUD elements directly onto the footage — frame-accurate, GPU-accelerated.
![VueOSD](https://github.com/user-attachments/assets/eab2d3aa-94e0-401b-9568-39ad38457fd3)


---

## Features

- Frame-accurate OSD overlay
- Betaflight, INAV & ArduPilot font support (SneakyFPV HD fonts included)
- Firmware auto-detected from OSD file header
- WTFOS / DJI O3 support (auto-detected 60×22 grid)
- BetaFPV P1 embedded OSD support
- Compatible with [Ruby FPV](https://rubyfpv.com/) and [Onyx FPV](https://onyxfpv.com/) (standard MSP-OSD format)
- SRT telemetry bar (speed, altitude, satellites, signal)
- GPU-accelerated encoding (NVIDIA NVENC, AMD AMF, Intel QSV, VAAPI, VideoToolbox) with automatic CPU fallback
- ColorTrans color correction with LUT preview
- Transparent overlay export (VP9 alpha)
- Trim, scale, offset, opacity controls
- Built-in video player with scrubbing, frame stepping and shuttle playback
- Two-layer preview compositing (instant OSD/SRT slider response)
- Keyboard shortcuts (play, scrub, trim, shuttle, step)
- Custom font import (add your own OSD fonts)
- Upscale to 1440p, 2.7K or 4K
- Target bitrate encoding (auto-matched to source, 1–100 Mbit/s)
- Light and dark theme with custom colour editor
- UI scaling (100% – 175%)

---

## Quick Start — Windows

Double-click **`VueOSD.bat`**

On first run it will:
1. Install Python dependencies automatically
2. Install FFmpeg automatically (via winget)
3. Launch the app

No manual setup required.

---

## Quick Start — Linux / macOS

```bash
chmod +x run.sh
./run.sh
```

Install FFmpeg separately:
```bash
sudo apt install ffmpeg        # Ubuntu/Debian
sudo dnf install ffmpeg        # Fedora
sudo pacman -S ffmpeg          # Arch
brew install ffmpeg            # macOS
```

---

## DJI / WTFOS v1 canvas detection

Open or drop a video and its `.osd` as usual. VueOSD validates the frame records before choosing a font or drawing the preview and export. The **Files** panel shows the result. Correct HD and genuine SD headers are left alone.

Some HD goggles write a 30×15 SD header but store 60×22 HD frames. **If you know a folder contains only HD WTFOS recordings**, open one of its `.osd` files and enable **Files → Known HD WTFOS folder** once. VueOSD rechecks the open file immediately and remembers that exact folder for future sessions (not its subfolders). Uncheck it to revoke the setting. Leave mixed or unknown folders unchecked: some SD recorders also store 1,320 characters per frame. Neither the filename, video resolution nor **HD tiles** authorizes repair.

Only the known six-byte canvas field is replaced, in memory. The original `.osd`, video and SRT are not rewritten. Ambiguous files keep their declared grid and display a review notice. Malformed v1 recordings block normal export, even in a known HD folder. Ruby, MSPOSD v2 and embedded P1 recordings do not use the v1 repair.

For unattended processing, set `expected_hd=True` in `ProcessingConfig` **only for a known HD source**; the default is `False`. For parser-only use:

```python
from osd_parser import parse_osd

osd = parse_osd(osd_path, expected_hd=True, log=print)  # known HD source
```

### Optional recovery for a single recording

If validation fails, **Files** may offer one of two unchecked options. Both apply only to the current preview and export. Uncheck to return to strict validation. Opening another file or reopening the recording resets recovery; neither option changes folder settings or writes to the source.

- **Confirm HD: use complete frames** — only select this if the recording used HD OSD. When the final 1,320-cell payload is incomplete but the preceding HD-sized records are intact and ordered, VueOSD excludes that last record in memory. It validates the complete frames again and corrects the known SD header if needed. The recovered OSD starts at the first complete timestamp and stops at the incomplete record rather than freezing the last reading over the rest of the video. Missing characters are not reconstructed.
- **Use all frames in timestamp order** — for a correct HD header and complete HD records where only the first index is out of order. The remaining indices must increase strictly, and the first must fall within their range without a duplicate. VueOSD plays all frames with their original timestamps and glyphs.

The header regression tests generate synthetic recordings. To also check available originals read-only, set `WTFOS_SAMPLE_DIR` to their folder and run `python -m unittest discover -s tests -p test_wtfos_header.py -v`. Missing reference files are reported as skipped; at least one named sample must be present. Only `.osd` files are needed. Keep private recordings outside the checkout.

---

## Keyboard Shortcuts

| Key | Action |
|-----|--------|
| Space | Play / Pause |
| Left / Right | Step back / forward one frame |
| Shift + Left / Right | Step back / forward 10 frames |
| J | Step backward one frame |
| K | Pause |
| L | Play forward / increase speed |
| I / O | Set trim in / out at current position |
| Home / End | Jump to start / end |

---

## Build Standalone Executable

**Windows** — run `build.bat` after first launch (produces `dist\VueOSD.exe`)
**Linux/macOS** — run `./build.sh` (produces `dist/VueOSD`)

The resulting binary needs no Python installation on the target machine.
Bundle it with `ffmpeg.exe` (Windows) or ensure `ffmpeg` is on PATH.

---

## Manual Setup

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

---

## File Structure

```
main.py              Main application (PyQt6 GUI)
player.py            Video player widgets (canvas, timeline, transport)
video_processor.py   FFmpeg pipeline, GPU detection, encoding
osd_renderer.py      Numpy-based OSD compositor (~1 ms/frame)
osd_parser.py        .osd binary format parser
p1_osd_parser.py     BetaFPV P1 embedded OSD extractor
srt_parser.py        .srt telemetry parser
font_loader.py       OSD font loader (multi-column HD fonts)
fonts/               OSD font packs (Betaflight, INAV, ArduPilot)
```

---

## Credits

See [CREDITS.md](docs/CREDITS.md) for full attribution — including SneakyFPV (fonts)
and Walksnal (original OSD tool concept).

## Licence

MIT — see [docs/LICENSE.md](docs/LICENSE.md)
