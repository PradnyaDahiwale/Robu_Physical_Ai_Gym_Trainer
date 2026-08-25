"""GymMind AI — upper-body biomechanics metrics (angle-rule based; ADR-0010).

Pure functions over a normalized Pose (see vision/keypoints.py). No camera, no
model, no state -> fully unit-testable. All angles in degrees.

UPPER BODY ONLY (ADR-0015). The squat metrics -- depth ratio, knee angle, knee
valgus, ankle angle -- and their landmarks were removed. What remains measures the
arms against a torso reference, which is where every accuracy improvement in this
project (azimuth estimation, foreshortening recovery, torso-frame flexion) actually
applies.

Camera assumption: single mono webcam, subject viewed from the SIDE (sagittal),
per ADR-0009. Every angle here is computed from the 2D image projection, so this
is a real constraint and not a preference: a projected angle is only faithful when
the joint's plane of motion faces the camera squarely. A front-facing camera
collapses a sagittal-plane curl into a near-degenerate projection, which is what
produced the impossible elbow angles in this project's history log.

Metric 3D landmarks (MediaPipe `pose_world_landmarks`) would remove the placement
constraint for joint angles, and were implemented -- then reverted, because every
threshold in runtime/decision_engine is calibrated against these projected values
and switching the basis reclassified correct reps as faults. ADR-0013 records the
measurements and what re-tuning adoption would require.

Anything measured against VERTICAL takes an `up` vector, so a tilted or
floor-standing camera doesn't read an upright athlete as leaning
(vision/camera_pose.py).

"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .keypoints import KP, Keypoint, Pose, has_hand

# --- Measurement confidence grades (ADR-0014) -------------------------------
CONF_OK = "ok"              # viewpoint and tracking both support this number
CONF_LOW = "low"            # usable, but expect several degrees of error
CONF_UNUSABLE = "unusable"  # the viewpoint or tracking cannot support it
CONF_UNKNOWN = "unknown"    # not calibrated, so quality can't be judged

# Minimum landmark confidence for a joint chain we intend to MEASURE, as opposed
# to merely draw. Deliberately higher than Keypoint.ok's 0.3:
#
# MediaPipe reports `visibility`, and it stays optimistic for landmarks it is
# inferring rather than seeing -- notably the far shoulder and far hip on a
# side-on view. Accepting those at 0.3 is how `shoulder_flexion_deg` came to be
# computed against an invented torso axis, producing values of 50-177 deg where a
# curl should read under 25. Measuring demands a stricter bar than drawing.
TRACK_MIN_CONF = 0.6

# A side is also rejected when it is much less confident than the other one, which
# is the signature of occlusion rather than of a generally poor frame. Set at 0.75
# so the test has real work to do between TRACK_MIN_CONF and here: on a genuine
# side-on view the far chain typically reports 0.3-0.5 of the near chain, so this
# is a generous bar that still catches the asymmetry the absolute floor misses.
RELATIVE_TRACK_FLOOR = 0.75


def signed_angle_between(v1: tuple[float, float],
                         v2: tuple[float, float]) -> float:
    """Signed angle in degrees from v1 to v2, in [-180, 180].

    Uses atan2 of the 2D cross and dot products, so unlike `angle_at` this keeps
    the direction of rotation -- needed wherever the sense of a rotation matters
    (forearm supination vs pronation) and not just its magnitude.
    """
    cross = v1[0] * v2[1] - v1[1] * v2[0]
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    if cross == 0.0 and dot == 0.0:
        return 0.0
    return math.degrees(math.atan2(cross, dot))


def forearm_rotation_proxy(elbow: Keypoint, wrist: Keypoint,
                           index: Keypoint, pinky: Keypoint,
                           side: str) -> float:
    """Forearm rotation (supination/pronation) PROXY in degrees, or 0 if flat.

    Positive => supinated (palm toward the body's front), negative => pronated.

    How: the hand's transverse axis (pinky->index) is compared against the
    perpendicular of the forearm axis (elbow->wrist). As the radius rotates about
    the ulna, the hand's axis sweeps with it, so the signed angle between the two
    tracks rotation. The sign is mirrored for the left side so "positive =
    supinated" means the same thing on both arms.

    HONESTY: this is a 2D projection of a 3D rotation, in exactly the same class
    as `knee_valgus_norm` -- it degrades badly when the forearm points at or away
    from the camera, and it cannot distinguish a rotation from a wrist deviation.
    Treat it as a coarse three-way hint (supinated / neutral / pronated), not a
    goniometer. Callers should widen it into buckets rather than trust degrees.
    """
    forearm = (wrist.x - elbow.x, wrist.y - elbow.y)
    if math.hypot(*forearm) < 1e-6:
        return 0.0
    # Perpendicular to the forearm axis, used as the zero reference.
    perp = (-forearm[1], forearm[0])
    hand_axis = (index.x - pinky.x, index.y - pinky.y)
    if math.hypot(*hand_axis) < 1e-6:
        return 0.0
    angle = signed_angle_between(perp, hand_axis)
    return -angle if side == "left" else angle


def _mid(a: Keypoint, b: Keypoint) -> tuple[float, float]:
    return ((a.x + b.x) / 2.0, (a.y + b.y) / 2.0)


def _dist(p: tuple[float, float], q: tuple[float, float]) -> float:
    return math.hypot(p[0] - q[0], p[1] - q[1])


def angle_at(b: Keypoint, a: Keypoint, c: Keypoint) -> float:
    """Interior angle in degrees at vertex b, formed by rays b->a and b->c.

    2D image projection. This measures the angle of the limb's SHADOW, so it is
    only faithful when the joint's plane of motion faces the camera -- which is
    why ADR-0009 asks for a side (sagittal) view and why the muscle view gates on
    anatomically impossible results instead of rendering them.

    A metric-3D version was implemented and reverted; ADR-0013 records why, and
    what would have to be re-tuned to bring it back.
    """
    v1 = (a.x - b.x, a.y - b.y)
    v2 = (c.x - b.x, c.y - b.y)
    n1 = math.hypot(*v1)
    n2 = math.hypot(*v2)
    if n1 == 0 or n2 == 0:
        return 0.0
    cos = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
    cos = max(-1.0, min(1.0, cos))  # guard fp drift
    return math.degrees(math.acos(cos))


def angle_from_vertical(top: tuple[float, float], bottom: tuple[float, float],
                        up: tuple[float, float] = (0.0, -1.0)) -> float:
    """Angle (deg) of the segment bottom->top away from vertical.

    `up` is the direction treated as vertical, defaulting to image-up (-y, since
    image y grows downward), which is correct only for a level camera. Pass
    `GravityReference.up` (vision/camera_pose.py) to measure against calibrated
    gravity instead: standing the camera on the floor and angling it up rotates the
    scene in the image, which otherwise reads as a lean the athlete doesn't have.
    """
    dx = top[0] - bottom[0]
    dy = top[1] - bottom[1]
    seg_len = math.hypot(dx, dy)
    if seg_len == 0:
        return 0.0
    up_len = math.hypot(*up)
    if up_len < 1e-9:
        return 0.0
    cos = (dx * up[0] + dy * up[1]) / (seg_len * up_len)
    cos = max(-1.0, min(1.0, cos))
    return math.degrees(math.acos(cos))


def forearm_angle_from_vertical(pose: Pose, side: str,
                                up: tuple[float, float] = (0.0, -1.0)
                                ) -> float | None:
    """Absolute orientation of the forearm, in degrees from straight up.

    0 = wrist directly above the elbow, 180 = arm hanging with the wrist below
    the elbow. A curl therefore sweeps this from ~180 down to ~40, monotonically
    and without wrapping, which is what makes it safe to differentiate.

    Distinct from `ArmMetrics.l_elbow_angle_deg`, which is the INTERIOR angle at
    the elbow and says nothing about where the limb points in space. This is an
    absolute orientation, so it is what a wrist-mounted accelerometer's gravity
    reading actually depends on -- hence its use by the virtual IMU
    (runtime/sensor_manager/virtual_imu.py).

    Returns None when the side's elbow or wrist isn't tracked confidently.
    Measured in the image plane against `up`, which defaults to image-up; pass
    `GravityReference.up` so a tilted camera doesn't bias the gravity direction the
    virtual accelerometer derives from this.
    """
    elbow_kp = KP.L_ELBOW if side == "left" else KP.R_ELBOW
    wrist_kp = KP.L_WRIST if side == "left" else KP.R_WRIST
    if not all(k in pose and pose[k].ok for k in (elbow_kp, wrist_kp)):
        return None
    elbow, wrist = pose[elbow_kp], pose[wrist_kp]
    return angle_from_vertical(top=(wrist.x, wrist.y),
                               bottom=(elbow.x, elbow.y), up=up)


def torso_down_axis(pose: Pose) -> tuple[float, float] | None:
    """Unit vector from the shoulder midpoint toward the hip midpoint, in image space.

    The body's own "down". Using this as the reference for shoulder flexion, instead
    of the same-side shoulder->hip line, is what removes the torso-taper error: your
    shoulders are wider than your hips, so a per-side shoulder->hip vector points
    down AND inward, and the angle to a hanging arm reads ~10 deg before the arm has
    moved at all. The midline axis has no such lateral component.
    """
    needed = (KP.L_SHOULDER, KP.R_SHOULDER, KP.L_HIP, KP.R_HIP)
    if not all(k in pose and pose[k].ok for k in needed):
        return None
    sx, sy = _mid(pose[KP.L_SHOULDER], pose[KP.R_SHOULDER])
    hx, hy = _mid(pose[KP.L_HIP], pose[KP.R_HIP])
    dx, dy = hx - sx, hy - sy
    n = math.hypot(dx, dy)
    if n < 1e-6:
        return None
    return (dx / n, dy / n)


def sagittal_flexion(pose: Pose, side: str,
                     azimuth_deg: float | None = None,
                     arm_depth: float | None = None) -> float | None:
    """Shoulder flexion in the SAGITTAL plane -- forward swing, and nothing else.

    This replaces `angle_at(shoulder, hip, elbow)`, which measured the total angle
    between the upper arm and the same-side shoulder->hip line and therefore summed
    three unrelated quantities:

        torso taper       ~10 deg   shoulders are wider than hips
        arm abduction     ~7 deg    the arm hangs a little away from the body
        forward swing      the only one "swinging" is supposed to mean

    A resting arm read 16.9 deg against a 25 deg threshold, leaving only ~8 deg of
    headroom -- so the limb turned red after 8 deg of real movement, not 25.

    How this one works. Decompose the upper arm against the torso's own axes:

        along   projection onto the body's down axis (torso_down_axis)
        p       the remaining IN-IMAGE component, perpendicular to that axis
        d       the OUT-OF-IMAGE component, from foreshortening recovery

    Taper is gone because the reference is the midline. Abduction is separated using
    the view azimuth, since which of `p` and `d` corresponds to "forward" depends
    entirely on where the camera is:

        camera side-on (azimuth 90)   forward = p,  abduction = d
        camera in front (azimuth 0)   forward = d,  abduction = p

    In general, with image-right mapping to body (cos az, 0, -sin az):

        abduction = p*cos(az) + d*sin(az)
        forward   = -p*sin(az) + d*cos(az)

    `d`'s sign is ambiguous (foreshortening gives magnitude), so the sign that
    minimises the abduction term is chosen -- a curl is a sagittal movement, so
    assuming the athlete is not also abducting hard is the right prior.

    Returns None rather than a number when the geometry cannot support one:
      * the torso or the arm isn't tracked;
      * the camera is front-on AND there is no depth estimate, in which case the
        forward swing is simply not present in the image. Reporting abduction as
        "swing" is exactly the bug this function exists to remove.
    """
    down = torso_down_axis(pose)
    if down is None:
        return None
    shoulder_kp = KP.L_SHOULDER if side == "left" else KP.R_SHOULDER
    elbow_kp = KP.L_ELBOW if side == "left" else KP.R_ELBOW
    if not all(k in pose and pose[k].ok for k in (shoulder_kp, elbow_kp)):
        return None

    ax = pose[elbow_kp].x - pose[shoulder_kp].x
    ay = pose[elbow_kp].y - pose[shoulder_kp].y
    if math.hypot(ax, ay) < 1e-9:
        return None

    along = ax * down[0] + ay * down[1]              # down the torso
    # In-image perpendicular component, signed via the 2D cross product.
    p = ax * (-down[1]) + ay * down[0]
    d = abs(arm_depth) if arm_depth is not None else None

    if azimuth_deg is None:
        # No view estimate. The in-image perpendicular is the only thing available;
        # treat it as the swing, which is correct side-on and over-reports otherwise.
        forward = p
    else:
        az = math.radians(max(0.0, min(90.0, azimuth_deg)))
        sin_az, cos_az = math.sin(az), math.cos(az)
        if d is None:
            if cos_az > 0.6:
                # Front-on and no depth: the forward component is not in the image.
                return None
            forward = -p * sin_az
        else:
            # Pick the depth sign that implies the least abduction.
            best = None
            for signed_d in (d, -d):
                abduction = p * cos_az + signed_d * sin_az
                fwd = -p * sin_az + signed_d * cos_az
                if best is None or abs(abduction) < abs(best[0]):
                    best = (abduction, fwd)
            forward = best[1]

    return round(math.degrees(math.atan2(abs(forward), abs(along))), 2)


def side_tracking_confidence(pose: Pose, *names: str) -> float:
    """Weakest landmark confidence across a joint chain. 0.0 if any is missing."""
    worst = 1.0
    for name in names:
        kp = pose.get(name)
        if kp is None:
            return 0.0
        worst = min(worst, kp.confidence)
    return worst


def _side_is_tracked(pose: Pose, chain: tuple[str, ...]) -> bool:
    """Is this side's own chain measured rather than inferred?

    Two tests, because occlusion shows up both ways:
      absolute -- every landmark must clear TRACK_MIN_CONF.
      relative -- a side far less confident than its mirror is occluded, even if
                  it clears the absolute bar. That is the near/far asymmetry a
                  side-on view always produces.
    """
    conf = side_tracking_confidence(pose, *chain)
    if conf < TRACK_MIN_CONF:
        return False
    mirror = tuple(_mirror_landmark(n) for n in chain)
    other = side_tracking_confidence(pose, *mirror)
    if other > 0.0 and conf < other * RELATIVE_TRACK_FLOOR:
        return False
    return True


_MIRROR = {
    KP.L_SHOULDER: KP.R_SHOULDER, KP.R_SHOULDER: KP.L_SHOULDER,
    KP.L_ELBOW: KP.R_ELBOW, KP.R_ELBOW: KP.L_ELBOW,
    KP.L_WRIST: KP.R_WRIST, KP.R_WRIST: KP.L_WRIST,
    KP.L_HIP: KP.R_HIP, KP.R_HIP: KP.L_HIP,
}


def _mirror_landmark(name: str) -> str:
    return _MIRROR.get(name, name)


@dataclass
class ArmMetrics:
    """One frame's worth of derived arm geometry. Per-side independent so one
    visible arm suffices; the other side stays None on occlusion.

    Angle conventions (both magnitudes, unsigned):
      - elbow_angle_deg:      interior angle at elbow (shoulder-elbow-wrist).
                              ~180 with arm straight, small (~40) at full curl.
      - shoulder_flexion_deg: interior angle at shoulder between torso axis
                              (shoulder->hip) and upper arm (shoulder->elbow).
                              ~0 with arm hanging beside torso, ~90 arm
                              horizontal, ~180 arm overhead.
    """
    l_elbow_angle_deg: float | None = None
    r_elbow_angle_deg: float | None = None
    l_shoulder_flexion_deg: float | None = None
    r_shoulder_flexion_deg: float | None = None
    # Forearm rotation proxy, MediaPipe-only (needs hand landmarks). Positive =
    # supinated, negative = pronated, None = hand not visible or MoveNet backend.
    # A coarse hint, not a measurement -- see forearm_rotation_proxy().
    l_forearm_rotation_deg: float | None = None
    r_forearm_rotation_deg: float | None = None
    valid: bool = False               # at least one side has confident shoulder+elbow+wrist+hip
    reason: str = ""

    # --- Measurement quality (ADR-0014) ------------------------------------
    # Per-side trustworthiness, so a consumer can tell a measured angle from one
    # the viewpoint couldn't support. Previously every angle was reported as
    # though equally good, which is how anatomically impossible values reached the
    # rep counter and the history log.
    l_confidence: str = CONF_UNKNOWN
    r_confidence: str = CONF_UNKNOWN
    # True when foreshortening recovery materially changed the elbow angle.
    l_corrected: bool = False
    r_corrected: bool = False
    # How side-on the camera is, and what that means for these numbers.
    view_azimuth_deg: float | None = None
    view_quality: str = "unknown"

    def confidence(self, side: str) -> str:
        return self.l_confidence if side == "left" else self.r_confidence

    def usable(self, side: str) -> bool:
        """Should the decision engine act on this side at all?

        Only CONF_UNUSABLE blocks. CONF_UNKNOWN must NOT: it means "there is no
        calibration, so quality can't be judged", and treating that as a failure
        made the app count zero reps in an entire session -- strictly worse than
        before the grading existed. Unknown falls back to the previous permissive
        behaviour, which is the correct default for an uncalibrated level camera.
        """
        return self.confidence(side) != CONF_UNUSABLE


def compute_arm_metrics(pose: Pose,
                        body: Any = None,
                        view: Any = None,
                        tracker: Any = None,
                        strict: bool = True) -> ArmMetrics:
    """Derive per-side arm metrics from a single normalized pose.

    A side is usable iff its OWN shoulder, elbow, wrist and hip are tracked well
    enough (see `side_tracking_confidence`). Sides are evaluated independently --
    from a sagittal view the far arm is often occluded, so partial data is
    expected, and the occluded side must be reported as absent rather than
    guessed at.

    Optional arguments, all of which degrade to the plain 2D behaviour when absent:
      body    -- calibrated BodyReference (vision/camera_pose.py). Enables the
                 foreshortening recovery, which is what makes a camera that isn't
                 side-on usable at all.
      view    -- ViewEstimate (vision/view_angle.py). Sets how strongly the
                 correction is applied and drives the reported confidence.
      tracker -- SegmentTracker carrying the depth SIGN across frames; keep one
                 per session.
      strict  -- reject a side whose own landmarks are poorly tracked. Set False
                 to recover the old permissive behaviour.
    """
    view_weight = _view_weight(view)

    def _side(side: str, shoulder_kp: str, elbow_kp: str, wrist_kp: str,
              hip_kp: str):
        chain = (shoulder_kp, elbow_kp, wrist_kp, hip_kp)
        if not all(k in pose and pose[k].ok for k in chain):
            return None, None, CONF_UNUSABLE, False
        if strict and not _side_is_tracked(pose, chain):
            # The landmarks exist but at least one is a guess -- typically the
            # occluded far shoulder or hip on a side-on view. Building a torso
            # reference on it produced the 50-177 deg "swinging" values in the
            # session history, so the side is dropped instead.
            return None, None, CONF_UNUSABLE, False
        s, e, w, h = (pose[k] for k in chain)
        elbow_deg = angle_at(e, s, w)          # vertex=elbow
        corrected = False
        arm_depth = None
        if body is not None:
            fixed = _corrected_elbow(pose, side, body, tracker, view_weight)
            if fixed is not None:
                elbow_deg = fixed.value
                corrected = fixed.corrected
            # The upper arm's out-of-plane component, which is what lets sagittal
            # flexion be separated from abduction on a camera that isn't side-on.
            arm_depth = _upper_arm_depth(pose, side, body, tracker)
        azimuth = getattr(view, "azimuth_deg", None)
        flexion_deg = sagittal_flexion(pose, side, azimuth_deg=azimuth,
                                       arm_depth=arm_depth)
        conf = _confidence_for(view, corrected)
        return round(elbow_deg, 2), flexion_deg, conf, corrected

    def _rotation(side: str, elbow_kp: str, wrist_kp: str):
        """Forearm rotation, or None when the hand isn't tracked (MoveNet, occlusion)."""
        if not has_hand(pose, side):
            return None
        if not all(k in pose and pose[k].ok for k in (elbow_kp, wrist_kp)):
            return None
        index_kp = KP.L_INDEX if side == "left" else KP.R_INDEX
        pinky_kp = KP.L_PINKY if side == "left" else KP.R_PINKY
        return round(forearm_rotation_proxy(pose[elbow_kp], pose[wrist_kp],
                                            pose[index_kp], pose[pinky_kp],
                                            side), 2)

    l_elb, l_flex, l_conf, l_corr = _side("left", KP.L_SHOULDER, KP.L_ELBOW,
                                          KP.L_WRIST, KP.L_HIP)
    r_elb, r_flex, r_conf, r_corr = _side("right", KP.R_SHOULDER, KP.R_ELBOW,
                                          KP.R_WRIST, KP.R_HIP)
    l_rot = _rotation("left", KP.L_ELBOW, KP.L_WRIST)
    r_rot = _rotation("right", KP.R_ELBOW, KP.R_WRIST)

    any_side_ok = (l_elb is not None) or (r_elb is not None)
    if any_side_ok:
        reason = "ok"
    elif strict:
        reason = "no side is tracked well enough (occluded or out of frame)"
    else:
        reason = "no side has confident shoulder+elbow+wrist+hip"
    return ArmMetrics(
        l_elbow_angle_deg=l_elb,
        r_elbow_angle_deg=r_elb,
        l_shoulder_flexion_deg=l_flex,
        r_shoulder_flexion_deg=r_flex,
        l_forearm_rotation_deg=l_rot,
        r_forearm_rotation_deg=r_rot,
        valid=any_side_ok,
        reason=reason,
        l_confidence=l_conf,
        r_confidence=r_conf,
        l_corrected=l_corr,
        r_corrected=r_corr,
        view_azimuth_deg=getattr(view, "azimuth_deg", None),
        view_quality=getattr(getattr(view, "quality", None), "value", "unknown"),
    )


def _view_weight(view: Any) -> float:
    """How strongly to apply the foreshortening correction, from the view.

    Ramps from 0 at a fully side-on camera (where the projection is already right
    and the correction would only add noise) to 1 well before the camera reaches
    the front. Unknown view -> 1.0: if we can't tell, prefer the correction, since
    the uncorrected failure mode is a 60-70 deg error.
    """
    azimuth = getattr(view, "azimuth_deg", None)
    if azimuth is None:
        return 1.0
    return max(0.0, min(1.0, (85.0 - azimuth) / 45.0))


def _confidence_for(view: Any, corrected: bool) -> str:
    """Grade one side's angles given the view and whether recovery kicked in."""
    quality = getattr(getattr(view, "quality", None), "value", None)
    # No view object at all, or a view that couldn't determine the azimuth (not
    # calibrated). Both mean "quality is unknown", which must stay distinct from
    # "unusable" -- conflating them stopped every rep in a session from counting.
    if quality is None or quality == "unknown":
        return CONF_LOW if corrected else CONF_UNKNOWN
    if quality == "good":
        return CONF_OK
    if quality == "marginal":
        return CONF_LOW
    # Poor view: only trustworthy at all if the correction could be applied.
    return CONF_LOW if corrected else CONF_UNUSABLE


def _corrected_elbow(pose: Pose, side: str, body: Any, tracker: Any,
                     view_weight: float):
    """Foreshortening-corrected elbow angle, or None. Imported lazily to keep
    vision/metrics.py free of a hard dependency on the calibration modules."""
    from .foreshorten import correct_elbow
    return correct_elbow(pose, side, body, tracker, view_weight)


def _upper_arm_depth(pose: Pose, side: str, body: Any, tracker: Any):
    """The upper arm's recovered out-of-plane component, or None.

    Needed by `sagittal_flexion` to tell forward swing from abduction when the
    camera isn't side-on. Same lazy import rationale as above.
    """
    from .foreshorten import segment_pair
    name_u, name_f = f"upper_arm_{side}", f"forearm_{side}"
    signs = ((tracker.sign_for(name_u), tracker.sign_for(name_f))
             if tracker is not None else (1.0, 1.0))
    pair = segment_pair(pose, name_u, name_f, body, signs=signs)
    if pair is None:
        return None
    upper, _distal = pair
    # Only offer it when the recovery is actually trustworthy for that segment;
    # otherwise flexion should fall back to the in-image estimate.
    return upper.dz if upper.confidence > 0.0 else None
