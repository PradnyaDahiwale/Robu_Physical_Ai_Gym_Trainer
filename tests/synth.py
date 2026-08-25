"""Synthetic pose generators for testing — no camera needed.

Upper body only (ADR-0015). Builds normalized front-facing poses with both arms at
given elbow/shoulder angles, so the metrics, rep counter, form rules and renderers
can all be driven deterministically without a camera.

For poses with a KNOWN camera position and perspective projection, see the `_scene`
and `_render` helpers in tests/test_sets.py and tests/test_placement.py -- those
exist because foreshortening is the thing under test there.
"""

from __future__ import annotations

import math

from vision.keypoints import KP, Keypoint


# ------------------------------------------------------------- arm workouts --

def make_arm_pose(l_elbow_deg: float, r_elbow_deg: float,
                  shoulder_flexion_deg: float = 0.0,
                  conf: float = 0.9) -> dict:
    """Front-facing pose with a torso reference and both arms at given angles.

    Constructed so that, for each side:
      angle_at(elbow, shoulder, wrist)  == elbow_deg
      angle_at(shoulder, hip,  elbow)   == shoulder_flexion_deg  (both sides)

    Coordinates are normalized [0,1], +y downward. The two shoulders sit at
    y=0.30 (x=0.40 left, x=0.60 right), hips directly below at y=0.55, elbow
    swings out to that side (+x for right, -x for left) as shoulder_flexion
    grows, and the wrist is placed by rotating the (elbow->shoulder) vector by
    `elbow_deg` around the elbow.
    """
    LA = 0.15   # upper arm length (normalized)
    LF = 0.15   # forearm length
    TORSO = 0.25

    def _side(sx: float, sy: float, x_sign: int, elbow_deg: float):
        hx, hy = sx, sy + TORSO
        th = math.radians(shoulder_flexion_deg)
        ex = sx + x_sign * LA * math.sin(th)
        ey = sy + LA * math.cos(th)
        # Forearm direction: rotate the (elbow->shoulder) vector by elbow_deg CCW
        # so that the interior angle at the elbow between (elbow->shoulder) and
        # (elbow->wrist) equals elbow_deg exactly.
        eshx, eshy = sx - ex, sy - ey
        er = math.radians(elbow_deg)
        fx = eshx * math.cos(er) - eshy * math.sin(er)
        fy = eshx * math.sin(er) + eshy * math.cos(er)
        norm = math.hypot(fx, fy) or 1.0
        wx = ex + LF * fx / norm
        wy = ey + LF * fy / norm
        return (sx, sy), (hx, hy), (ex, ey), (wx, wy)

    l_sh, l_hip, l_elb, l_wr = _side(0.40, 0.30, x_sign=-1, elbow_deg=l_elbow_deg)
    r_sh, r_hip, r_elb, r_wr = _side(0.60, 0.30, x_sign=+1, elbow_deg=r_elbow_deg)

    def kp(pt):
        return Keypoint(pt[0], pt[1], conf)

    return {
        KP.NOSE: Keypoint(0.50, 0.20, conf),
        KP.L_SHOULDER: kp(l_sh), KP.R_SHOULDER: kp(r_sh),
        KP.L_ELBOW: kp(l_elb),   KP.R_ELBOW: kp(r_elb),
        KP.L_WRIST: kp(l_wr),    KP.R_WRIST: kp(r_wr),
        KP.L_HIP: kp(l_hip),     KP.R_HIP: kp(r_hip),
    }


def arm_elbow_sequence(bottom_deg: float, top_deg: float = 170.0,
                       n_down: int = 10, n_up: int = 10,
                       side: str = "right",
                       shoulder_flexion_deg: float = 0.0):
    """Yield poses for one bicep-curl rep on the given side.

    The other side stays fully extended (top_deg) so per-side tests can isolate
    behavior. `bottom_deg` is the elbow angle at peak curl (low value = more
    curled).
    """
    other_deg = top_deg
    for i in range(n_down + 1):
        t = i / n_down
        elbow = top_deg + (bottom_deg - top_deg) * t
        l = elbow if side == "left" else other_deg
        r = elbow if side == "right" else other_deg
        yield make_arm_pose(l, r, shoulder_flexion_deg=shoulder_flexion_deg)
    for i in range(n_up + 1):
        t = i / n_up
        elbow = bottom_deg + (top_deg - bottom_deg) * t
        l = elbow if side == "left" else other_deg
        r = elbow if side == "right" else other_deg
        yield make_arm_pose(l, r, shoulder_flexion_deg=shoulder_flexion_deg)
