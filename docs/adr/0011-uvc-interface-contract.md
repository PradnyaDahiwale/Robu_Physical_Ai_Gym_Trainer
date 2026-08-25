# ADR-0011 — UVC as the camera interface contract; source is swappable

- **Status:** Accepted (2026-08-06)
- **Context tag:** Hackathon / demo phase; **extends ADR-0009** (USB webcam, mono 2D pose)
- **Related:** ADR-0007 (pose model), ADR-0009 (USB webcam mono), SPRINT.md (12-day deadline),
  `firmware/esp32p4/esp32p4-uvc-video` (bridge firmware), `firmware/esp32p4/ov5647-uvc-webcam-esp32p4`
  (backup bridge firmware, see its `BACKUP_NOTES.md`)

## Context

ADR-0009 committed to a USB webcam over the missing CSI carrier. Since then we built a second,
higher-quality UVC source: an **ESP32-P4 + OV5647** running the `esp32p4-uvc-video` firmware,
stripped to **USB UVC only** (Ethernet/RTSP removed). Both a plain off-the-shelf webcam and the
ESP32-P4 bridge present to Linux as the **same thing**: a USB Video Class device on `/dev/video0`.

We want the reliability of the plain webcam *and* the image quality / "custom edge hardware"
story of the OV5647 bridge — without betting the demo on either one being ready on a given day.

## Decision

Treat **UVC (USB Video Class) as the stable interface contract** between the camera and the
vision pipeline. The pipeline (`vision/coach_app.py` → `cv2.VideoCapture`) targets a UVC device
at a **pinned negotiated format: MJPEG 640×480 @30fps**. Any UVC-compliant source that offers
that mode is valid and interchangeable:

1. **Plain USB webcam** — the always-green source. Zero firmware, plug-and-play.
2. **ESP32-P4 + OV5647 bridge** — the upgrade source. Same interface, better optics + ISP.
   Two independently-built firmwares target this same hardware combo and both already land on
   MJPEG 640×480: the primary `esp32p4-uvc-video` (Olimex ESP32-P4-DevKit, USB bulk transfer,
   stripped from a UVC+Ethernet/RTSP project) and a backup, `ov5647-uvc-webcam-esp32p4`
   (ESP32-P4 Nano, USB isochronous transfer, USB-UVC-only by design). If the primary hits a
   firmware/USB blocker, the backup is a second implementation path to the identical UVC
   contract — see `firmware/esp32p4/ov5647-uvc-webcam-esp32p4/BACKUP_NOTES.md` for the diff.

## Rationale

- **Reliability comes from the standard, not the device.** `uvcvideo` is a mainline Linux
  driver; UVC negotiation is class-standard. No custom drivers, no device tree, no CSI carrier.
- **The camera becomes a swappable detail.** Because both sources are UVC at an identical
  pinned mode, `coach_app.py` **cannot tell them apart** — swapping is a zero-code-change,
  unplug-replug operation.
- **De-risks the deadline.** A bridge problem on Aug 19 cannot sink the demo: plug in the plain
  webcam and continue. The bridge is upside, not a single point of failure (SPRINT.md
  "always-green" principle).
- **Pinning the mode removes negotiation ambiguity.** Explicitly requesting MJPEG 640×480 means
  every source resolves to the same resolution/pixel format the metrics pipeline expects, and
  gets the low-latency fast path (per the 640×480 default baked into the bridge firmware).

## Consequences

- `vision/coach_app.py` must explicitly set FOURCC=MJPG, width=640, height=480, and verify the
  device actually granted them (UVC can silently fall back to another mode).
- **MJPEG means a decode step** on the UNO Q (CPU JPEG decode per frame). At 640×480 this is
  cheap and well worth the ~10× USB-bandwidth saving vs. raw UYVY; keep it.
- The ESP32-P4 bridge's other advertised modes (720p/1080p, H.264, UYVY) remain available but
  are **not** used by the demo pipeline — pinning keeps behavior identical across sources.
- ESP32-P4 gotcha to document for bring-up: **USB-HS is on the dedicated DP/DN pins, not the
  USB-C port** (USB-C is JTAG/serial only). Wrong port → no enumeration.

## Verify

- `v4l2-ctl -d /dev/video0 --list-formats-ext` lists **MJPG 640×480** on both sources.
- `coach_app.py` opens the device, logs the *granted* format, and confirms it is MJPG 640×480.
- Unplug the webcam, plug in the ESP32-P4 bridge (USB-HS pins) → pipeline runs with **no code
  or config change**. This equivalence *is* the deliverable of this ADR.

## Fallback

Unchanged from ADR-0009: if no UVC source behaves on the UNO Q image, run the vision pipeline
on a laptop and stream cue events to the UNO Q.
