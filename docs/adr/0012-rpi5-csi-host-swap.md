# ADR-0012 — Compute host swap to Raspberry Pi 5; CSI capture path for OV5647

- **Status:** Accepted (2026-08-15)
- **Context tag:** Hackathon / demo phase; **amends ADR-0001** (compute host) and
  **extends ADR-0011** (UVC contract) with a second, CSI capture backend
- **Related:** ADR-0009 (USB webcam, mono 2D pose), ADR-0011 (UVC interface contract),
  `vision/csi_capture.py`, `vision/coach_app.py`

## Context

ADR-0001 pinned the Arduino UNO Q as the compute host for camera + pose + fusion. The UNO Q
board is on order and not available before the deadline. A **Raspberry Pi 5 + OV5647 camera
module** is on hand now and ready to use as the compute host instead.

`runtime/sensor_manager` (BLE central for the gloves, via `bleak`) has no UNO-Q-specific code —
it's plain Linux/BlueZ and runs unchanged on the RPi 5. The blocker is the camera: the OV5647
here attaches over the RPi 5's **CSI-2 ribbon connector**, not USB. ADR-0011 pinned **UVC** as
the camera contract specifically so `vision/coach_app.py` (`cv2.VideoCapture`) never has to
know or care which physical source it's reading — but a CSI module isn't a UVC device and
can't be opened that way; it requires `libcamera`/`picamera2`.

## Decision

1. **Swap the compute host from Arduino UNO Q to Raspberry Pi 5.** No changes needed in
   `runtime/sensor_manager` — BLE central stays `bleak`-based, host-agnostic.
2. **Add a second capture backend for CSI, alongside UVC — not instead of it.** UVC
   (ADR-0011: plain webcam or ESP32-P4 bridge) remains the default, zero-code-change path for
   any future UVC source. `vision/csi_capture.py` adds `Picamera2Capture`, a thin wrapper that
   exposes the same `isOpened()` / `read()` / `release()` shape as `cv2.VideoCapture`, backed
   by `picamera2`. `coach_app.py` gets a `--source {uvc,csi}` flag that selects which capture
   object to construct; everything downstream (pose backend, metrics, rep counter, cue engine)
   is unchanged either way.

## Rationale

- **Host swap is free.** The only UNO-Q-coupling anywhere in the runtime was conceptual
  (docstrings calling it "the UNO Q reference clock"), not code. `time.monotonic()` and `bleak`
  don't care what SBC they're on.
- **CSI is a capture-layer concern only.** Everything past `cap.read()` in `coach_app.py`
  already treats frames as opaque BGR arrays — it doesn't matter whether they came from V4L2
  or libcamera, as long as the array shape/channel order matches. A wrapper class is enough;
  no changes to pose/metrics/cue code.
- **Doesn't regress the UVC contract.** ADR-0011's guarantee (UVC source A ↔ UVC source B is a
  zero-code-change swap) still holds for `--source uvc`. CSI is additive, not a replacement of
  that contract — it's for hardware, like a CSI ribbon module, that physically cannot be UVC.
- **picamera2's `"RGB888"` format quirk matters here.** picamera2 names its formats from the
  memory-layout perspective, which is inverted from what's intuitive: requesting `"RGB888"`
  actually yields BGR-ordered pixel data (matching OpenCV's convention), while `"BGR888"` would
  yield RGB order. `csi_capture.py` requests `"RGB888"` deliberately so frames match what
  `vision/pose_backend.py`'s `cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)` expects. Getting this
  backwards silently swaps red/blue in the debug overlay and (more importantly) could confuse a
  pose model expecting true RGB after the conversion.

## Consequences

- **Two capture backends to maintain**, not one. `_configure_capture`'s FOURCC/size/fps
  negotiate-and-verify logic is UVC/V4L2-specific and doesn't apply to `Picamera2Capture` —
  format/size/fps are fixed at construction time instead, with no "did the device actually
  grant this" check (libcamera doesn't silently downgrade the way some UVC devices do, so this
  is an accepted gap, not an oversight).
- `vision/csi_capture.py` imports `picamera2` lazily, so importing `vision.coach_app` on a
  non-Pi dev machine (e.g. this repo's remote build host) stays safe as long as `--source csi`
  is never selected there.
- If the UNO Q arrives later and this project reactivates it, `--source uvc` needs no changes;
  only `--source csi` and `vision/csi_capture.py` become dead code for that path (kept, not
  deleted, in case a future CSI-attached host shows up again).

## Fallback

Unchanged from ADR-0009/ADR-0011: if the CSI path misbehaves on the RPi 5, fall back to `--source
uvc` with a plain USB webcam (still the always-green path) — the OV5647-on-CSI upgrade is
upside, not a single point of failure.
