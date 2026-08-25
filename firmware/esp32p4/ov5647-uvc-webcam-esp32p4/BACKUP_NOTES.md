# ov5647-uvc-webcam-esp32p4 — backup UVC bridge firmware

Cloned as a backup/alternate implementation of the primary bridge firmware at
`../esp32p4-uvc-video/` (see [ADR-0011](../../../docs/adr/0011-uvc-interface-contract.md)).
Untracked here (`firmware/esp32p4/` is `.gitignore`d — same pattern as the primary bridge and
`esp-video-components`); clone fresh if this directory is missing:

```bash
cd firmware/esp32p4
git clone https://github.com/efloresaraya/ov5647-uvc-webcam-esp32p4.git
```

## Why a backup

Both firmwares drive the **same hardware combo** (ESP32-P4 + OV5647 MIPI CSI-2) to the **same
UVC contract** the pipeline needs (per ADR-0011): MJPEG 640×480. If the primary bridge
(`esp32p4-uvc-video`, Olimex ESP32-P4-DevKit + Ethernet/RTSP, stripped to USB-UVC-only for this
project) hits a hardware/firmware blocker close to the Aug 20 demo, this is a second,
independently-built path to the identical UVC output — not a fallback in *design* (both are
UVC, both are swappable per ADR-0011), but a fallback in *implementation risk*.

## How it differs from the primary bridge

| | `esp32p4-uvc-video` (primary) | `ov5647-uvc-webcam-esp32p4` (backup) |
|---|---|---|
| Board | Olimex ESP32-P4-DevKit | ESP32-P4 Nano |
| ESP-IDF | (see its own README) | v6.1-dev |
| USB transfer | High-Speed **bulk** | **Isochronous** (ISOC) |
| Sensor capture mode | 1920×1080 RAW10 @30fps | 1280×960 RAW10 @45fps, 2:1 binned (~99% of full sensor array — max FOV) |
| UVC formats offered | UYVY / MJPEG / H.264, multiple resolutions | MJPEG only, single mode |
| **UVC mode this project pins (ADR-0011)** | **MJPEG 640×480** (center-cropped from 1080p) | **MJPEG 640×480 @15fps** (native 2× downscale from the binned 1280×960 — no crop) |
| Extra features | Simultaneous Ethernet/RTSP (stripped for this project) | None — USB-UVC-only by design |
| Debug/JTAG | via board's USB-C | via board's USB-C |
| USB-HS pins | dedicated DP/DN, not USB-C | dedicated DP/DN, not USB-C (same gotcha) |

Both land on the exact UVC mode `vision/coach_app.py` requires, so either is a drop-in source
per ADR-0011's "camera is a swappable detail" design — no pipeline code change either way.

Notably the backup's README documents fixes for six specific TinyUSB/UVC reliability issues
(macOS probe/commit compatibility, ISP demosaic activation, DMA buffer sizing, ISOC vs. bulk
transfer choice, dual frame buffers to avoid tearing, resolution limits for AVFoundation) — worth
reading if the primary bridge hits similar USB-side issues, even without switching firmwares.

## License

Apache 2.0 (upstream repo).
