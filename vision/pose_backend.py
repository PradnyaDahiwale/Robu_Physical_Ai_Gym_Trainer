"""GymMind AI — pose estimation backend (WS-3).

Produces a normalized Pose (vision/keypoints.py) from a BGR image frame. Backend
is pluggable; the rest of the pipeline is backend-agnostic.

- **mediapipe** (default): MediaPipe Pose / BlazePose -- the field default
  (PRIOR_ART.md), 33 landmarks, has a CPU-friendly Lite variant. To be
  benchmarked head-to-head with MoveNet on the UNO Q in SP-1 (ADR-0007).
- **movenet**: TFLite MoveNet Lightning (stub hook; wire the .tflite in SP-1).

Import is lazy so the pure-logic tests never require these heavy deps.
"""

from __future__ import annotations

from vision.keypoints import KP, Keypoint


# MediaPipe Pose landmark indices -> our canonical names.
#
# UPPER BODY ONLY (ADR-0015). 15 of the 33 landmarks are mapped: nose, shoulders,
# elbows, wrists, the hand triplets, and hips. Knees (25-26), ankles (27-28), heels
# (29-30) and foot indices (31-32) are deliberately absent -- the squat workout and
# every lower-body metric were removed, so mapping them would only invite something
# to start depending on them again.
#
# Hips are kept: they anchor the torso frame that shoulder flexion is measured
# against (vision/metrics.sagittal_flexion).
#
# Face landmarks 1-10 stay unmapped: eyes/ears/mouth add nothing the nose doesn't
# already give for facing detection, and every extra keypoint is per-frame work.
_MP_MAP = {
    0: KP.NOSE,
    11: KP.L_SHOULDER, 12: KP.R_SHOULDER,
    13: KP.L_ELBOW, 14: KP.R_ELBOW,
    15: KP.L_WRIST, 16: KP.R_WRIST,
    17: KP.L_PINKY, 18: KP.R_PINKY,
    19: KP.L_INDEX, 20: KP.R_INDEX,
    21: KP.L_THUMB, 22: KP.R_THUMB,
    23: KP.L_HIP, 24: KP.R_HIP,
}


class PoseBackend:
    """Base interface."""
    name = "base"

    def estimate(self, frame_bgr) -> dict:
        raise NotImplementedError

    def close(self) -> None:
        pass


class MediaPipeBackend(PoseBackend):
    name = "mediapipe"

    # Cap the frame width handed to MediaPipe. Capture resolution and pose input
    # are separate concerns: raising capture makes the DISPLAYED image sharper,
    # but feeding those extra pixels to the model costs real time for no accuracy
    # gain, because BlazePose resizes to ~256px internally anyway.
    #
    # Measured on a 1280x720 capture: passing the full frame took 83.5ms per
    # estimate versus 65.5ms at 640x480 -- an 18ms penalty that pushes past
    # ADR-0004's 80ms pose budget. Almost all of it is the full-frame BGR->RGB
    # convert below, which is O(pixels).
    #
    # Downscaling here is lossless for everything downstream: estimate() returns
    # NORMALIZED [0,1] coordinates, so keypoints still land correctly on a
    # full-resolution frame.
    POSE_MAX_WIDTH = 640

    def __init__(self, model_complexity: int = 1, min_conf: float = 0.5,
                 max_input_width: int | None = POSE_MAX_WIDTH):
        import mediapipe as mp  # lazy
        self._mp = mp
        self._max_w = max_input_width
        self._pose = mp.solutions.pose.Pose(
            model_complexity=model_complexity,   # 0=Lite (fast), 1=Full, 2=Heavy
            min_detection_confidence=min_conf,
            min_tracking_confidence=min_conf,
            enable_segmentation=False,
        )

    def estimate(self, frame_bgr) -> dict:
        import cv2
        # Downscale BEFORE the colour convert -- doing it after would pay the
        # full-resolution cost this is meant to avoid.
        if self._max_w:
            h, w = frame_bgr.shape[:2]
            if w > self._max_w:
                scale = self._max_w / float(w)
                frame_bgr = cv2.resize(
                    frame_bgr, (self._max_w, max(1, int(round(h * scale)))),
                    interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self._pose.process(rgb)
        pose: dict = {}
        if not res.pose_landmarks:
            return pose
        lms = res.pose_landmarks.landmark
        # `res.pose_world_landmarks` (metric 3D, hip-centred) is deliberately NOT
        # read: see ADR-0013. It is strictly better geometry, but every threshold
        # downstream is calibrated against the 2D projection, so consuming it
        # silently changed what those thresholds mean.
        for idx, name in _MP_MAP.items():
            lm = lms[idx]
            # MediaPipe gives normalized x,y already; visibility ~ confidence.
            pose[name] = Keypoint(float(lm.x), float(lm.y), float(lm.visibility))
        return pose

    def close(self) -> None:
        self._pose.close()


class MoveNetBackend(PoseBackend):
    """TFLite MoveNet Lightning. Wire the model path from SP-1 (ADR-0007)."""
    name = "movenet"

    _MN_ORDER = [  # MoveNet 17-kpt COCO order (indices 0-16)
        KP.NOSE, None, None, None, None,
        KP.L_SHOULDER, KP.R_SHOULDER,
        KP.L_ELBOW, KP.R_ELBOW, KP.L_WRIST, KP.R_WRIST,
        # Hips are index 11-12; knees and ankles (13-16) are deliberately dropped,
        # matching the upper-body-only schema in vision/keypoints.py.
        KP.L_HIP, KP.R_HIP, None, None, None, None,
    ]

    def __init__(self, model_path: str, input_size: int = 192):
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite.python.interpreter import Interpreter
        self._interp = Interpreter(model_path=model_path)
        self._interp.allocate_tensors()
        self._in = self._interp.get_input_details()[0]
        self._out = self._interp.get_output_details()[0]
        self._sz = input_size

    def estimate(self, frame_bgr) -> dict:
        import cv2
        import numpy as np
        img = cv2.resize(frame_bgr, (self._sz, self._sz))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        inp = img.astype(self._in["dtype"]).reshape(self._in["shape"])
        self._interp.set_tensor(self._in["index"], inp)
        self._interp.invoke()
        kpts = self._interp.get_tensor(self._out["index"]).reshape(-1, 3)
        pose: dict = {}
        for i, name in enumerate(self._MN_ORDER):
            if name is None:
                continue
            ky, kx, conf = kpts[i]  # MoveNet order: y, x, score
            pose[name] = Keypoint(float(kx), float(ky), float(conf))
        return pose


def make_backend(name: str = "mediapipe", **kwargs) -> PoseBackend:
    if name == "mediapipe":
        return MediaPipeBackend(**kwargs)
    if name == "movenet":
        return MoveNetBackend(**kwargs)
    raise ValueError(f"unknown pose backend: {name}")
