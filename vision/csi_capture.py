"""GymMind AI — CSI camera capture backend (RPi 5 + OV5647, ADR-0012).

Wraps picamera2/libcamera behind the minimal cv2.VideoCapture-shaped
interface (isOpened/read/release) that coach_app.py already drives, so the
rest of the pipeline (pose backend, metrics, rep counter, cue engine) is
unaffected by which camera source is in use. UVC (ADR-0011) stays the
default, zero-code-change path; this is the CSI alternate for Raspberry Pi 5
+ OV5647, which is a MIPI CSI-2 module and not a UVC/USB device.

Import is lazy (picamera2 only exists on Raspberry Pi OS with libcamera), so
importing this module on a non-Pi dev laptop is safe as long as
Picamera2Capture is never instantiated there.
"""

from __future__ import annotations


class Picamera2Capture:
    """cv2.VideoCapture-shaped wrapper around picamera2, for CSI cameras."""

    def __init__(self, width: int, height: int, fps: int, camera_num: int = 0):
        from picamera2 import Picamera2  # lazy; only available on Raspberry Pi OS

        self._picam2 = Picamera2(camera_num=camera_num)
        config = self._picam2.create_video_configuration(
            # picamera2 naming is inverted from what it looks like: "RGB888"
            # is the format that actually yields BGR-ordered pixels, which is
            # what downstream cv2 code (pose_backend's BGR2RGB conversion)
            # expects. Using "BGR888" here would silently swap R and B.
            main={"size": (width, height), "format": "RGB888"},
            controls={"FrameRate": fps},
        )
        self._picam2.configure(config)
        self._picam2.start()
        self._opened = True
        self.granted_size = (width, height)
        self.granted_fps = fps

    def isOpened(self) -> bool:
        return self._opened

    def read(self):
        if not self._opened:
            return False, None
        try:
            frame = self._picam2.capture_array()
        except Exception:
            return False, None
        return True, frame

    def release(self) -> None:
        if self._opened:
            self._picam2.stop()
            self._opened = False
