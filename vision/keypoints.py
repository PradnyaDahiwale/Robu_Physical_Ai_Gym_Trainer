"""GymMind AI — shared keypoint schema.

Backend-agnostic pose representation so the metrics/rep/cue logic never depends
on which pose model produced the keypoints (MoveNet, MediaPipe, ...).

A pose is a dict {KP.NAME: Keypoint(x, y, confidence)} in NORMALIZED image
coords: x,y in [0,1], origin top-left, +y downward (standard image convention).
Keeping everything normalized means metrics are resolution-independent.

2D ONLY, deliberately. MediaPipe also offers metric 3D landmarks, and angles
computed from them are independent of camera placement -- but every threshold in
runtime/decision_engine was tuned against the 2D projection, so switching the
measurement basis moved the numbers out from under the rules and flagged correct
reps as faults. See ADR-0013 for what was tried, what it cost, and what would have
to change to adopt it.

UPPER BODY ONLY. Knees, ankles, heels and foot landmarks are deliberately not
part of this schema and are not mapped by the pose backends. The squat workout and
every lower-body metric were removed (ADR-0015): the project's whole accuracy
effort -- azimuth estimation, foreshortening recovery, torso-frame flexion -- is
built around the arms, and a half-maintained squat path was contributing bad data
rather than coverage. The hips stay, because they anchor the torso frame that
shoulder flexion is measured against.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Keypoint:
    """One body landmark in normalized image coordinates."""
    x: float          # [0,1], left->right
    y: float          # [0,1], top->bottom
    confidence: float # [0,1]

    @property
    def ok(self) -> bool:
        """True if this keypoint is confident enough to use."""
        return self.confidence >= 0.3


# Canonical landmark names we rely on.
#
# The CORE set below is the common denominator: both MoveNet (17 COCO kpts) and
# MediaPipe (33) expose all of it, so anything built on these names works on
# either backend.
class KP:
    NOSE = "nose"
    L_SHOULDER = "left_shoulder"
    R_SHOULDER = "right_shoulder"
    L_ELBOW = "left_elbow"
    R_ELBOW = "right_elbow"
    L_WRIST = "left_wrist"
    R_WRIST = "right_wrist"
    # Hips are the lowest landmarks kept: they define the torso axis that
    # vision/metrics.sagittal_flexion measures the upper arm against.
    L_HIP = "left_hip"
    R_HIP = "right_hip"

    # --- Extended set: MediaPipe only (indices 17-22) -------------------------
    # MoveNet's 17 COCO keypoints stop at the wrist, so these are simply absent
    # under `--backend movenet`. Every consumer must therefore treat them as
    # optional -- check `name in pose` before use, exactly as with a
    # low-confidence keypoint. What they buy:
    #
    #   hand (pinky/index/thumb)  -> forearm rotation, i.e. a supination proxy.
    #                                Matters because the biceps is strongest
    #                                supinated, so it sharpens the activation
    #                                model rather than just adding a readout.
    L_PINKY = "left_pinky"
    R_PINKY = "right_pinky"
    L_INDEX = "left_index"
    R_INDEX = "right_index"
    L_THUMB = "left_thumb"
    R_THUMB = "right_thumb"


# Landmarks available on every backend. Anything outside this set is optional.
CORE_KEYPOINTS = (
    KP.NOSE,
    KP.L_SHOULDER, KP.R_SHOULDER,
    KP.L_ELBOW, KP.R_ELBOW,
    KP.L_WRIST, KP.R_WRIST,
    KP.L_HIP, KP.R_HIP,
)

# MediaPipe-only extras. Absent under MoveNet; never assume presence.
EXTENDED_KEYPOINTS = (
    KP.L_PINKY, KP.R_PINKY,
    KP.L_INDEX, KP.R_INDEX,
    KP.L_THUMB, KP.R_THUMB,
)


def has_hand(pose: dict, side: str) -> bool:
    """True if the hand landmarks for `side` are present and confident."""
    keys = ((KP.L_INDEX, KP.L_PINKY) if side == "left"
            else (KP.R_INDEX, KP.R_PINKY))
    return all(k in pose and pose[k].ok for k in keys)


# The landmarks the arm pipeline uses. Per-side validity is checked at compute
# time (one visible arm is enough), and per-side tracking quality is judged in
# vision/metrics.py -- side-on, the far shoulder and hip are legitimately occluded.
REQUIRED_FOR_ARM = (
    KP.L_SHOULDER, KP.R_SHOULDER,
    KP.L_ELBOW, KP.R_ELBOW,
    KP.L_WRIST, KP.R_WRIST,
    KP.L_HIP, KP.R_HIP,
)

Pose = dict  # alias: dict[str, Keypoint]
