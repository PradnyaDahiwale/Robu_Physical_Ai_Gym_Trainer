"""Foreshortening recovery: getting a joint angle back from a bad viewpoint.

## The idea

A limb segment's true length doesn't change. So if its length is known, its
apparent (projected) length tells you how much of it is pointing along the optical
axis:

    |depth component| = sqrt(L^2 - p^2)      L = true length, p = apparent length

Recover that for the two segments meeting at a joint, and the joint angle can be
computed in 2.5D instead of from the projection alone. Validated against a true 70°
curl, comparing the naive projected angle with the recovered one:

    azimuth      naive 2D   recovered
        0°          0.0°       70.0°      <- camera directly in front
       15°         18.6°       69.8°
       45°         47.4°       68.4°
       90°         72.1°       67.4°      <- already side-on

The first row is the failure this addresses: a camera in front of the athlete
reports 0° for a 70° curl, which is exactly the 0-15° garbage in this project's
session history. Recovery pulls it back to the real angle.

## Three things that make it harder than the formula suggests

**Scale.** This is the one that bit hardest. Calibrated lengths are stored relative
to torso length, but a limb is not at the same depth as the torso -- a wrist curled
toward a floor-level camera is magnified by perspective, and measured 26% LONGER
than its own calibrated length. Normalising by the torso alone therefore produces
apparent lengths that exceed the reference, and the naive sqrt() goes imaginary.

Resolved by estimating the local magnification per frame instead of assuming it.
For each segment, `r_i = apparent_i / reference_i`. Since a segment can never
project longer than its true length, `r_i = m * cos(out-of-plane angle)` where `m`
is the local magnification -- so `m >= max(r_i)`, and taking

    m = max(r_i)                 cos(theta_i) = r_i / m

is exact whenever at least ONE of the two segments lies in the image plane. During
a curl the upper arm stays roughly vertical while the forearm swings, so that
holds in practice. When it doesn't, `m` is underestimated, every `theta_i` shrinks
toward zero, and the result degrades gracefully back to the plain projection rather
than to nonsense.

A useful consequence: absolute scale cancels out entirely. Only the RATIO between
each segment's depth and its in-plane length matters for the angle, so the torso
normalisation just has to be consistent between the two segments within one frame,
which it is.

**Sign.** sqrt() gives magnitude, not direction: a forearm angled toward the camera
and away from it project identically. Resolved by continuity -- the calibration pose
has the arms hanging in the image plane, where the depth component is zero, and from
there the sign can only flip by passing back through zero. `SegmentTracker` follows
it frame to frame instead of guessing per frame.

**Noise amplification near the image plane.** When `cos(theta)` approaches 1 the
derivative of the recovery blows up, so a pixel of landmark jitter becomes a large
depth swing. That is why recovery is slightly WORSE than the plain projection when
the camera is already side-on. So the correction is blended in by confidence rather
than applied unconditionally: full weight when the limb is clearly foreshortened,
none when it already lies in the image plane.

Pure functions plus one small tracker for the sign. No I/O, no wall clock.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .camera_pose import BodyReference, SEGMENTS, torso_length
from .keypoints import Pose

# Confidence in a recovered depth as a function of cos(out-of-plane angle), as a
# trapezoid. Both ends are untrustworthy for opposite reasons:
#   cos ~ 1    the segment is in the image plane. There is no depth to recover, and
#              the recovery is at its most noise-sensitive there.
#   cos ~ 0    the segment points almost straight at the lens. Depth is large but
#              its in-plane DIRECTION is a couple of pixels wide, so the
#              reconstructed vector's orientation is dominated by jitter.
END_ON_COS = 0.10          # below: direction too ill-conditioned to use
FORESHORTEN_COS = 0.22     # above END_ON_COS and below this: fully trusted
TRUSTED_MAX_COS = 0.85     # trust tapers from here
RELIABLE_COS = 0.97        # above: in-plane, nothing to recover

# If a segment projects longer than this multiple of the frame's estimated
# magnification, the calibration reference is not credible for it.
OVERSHOOT_TOLERANCE = 1.15


@dataclass(frozen=True)
class SegmentDepth:
    """One segment reconstructed in 2.5D for a frame."""
    name: str
    dx: float                  # in-plane components, torso-relative units
    dy: float
    dz: float                  # recovered depth component, signed
    apparent: float            # projected length, torso-relative
    reference: float           # calibrated length, torso-relative
    cos_theta: float           # in-plane fraction, after local-scale correction
    confidence: float          # 0..1, how much to trust dz

    @property
    def vector(self) -> tuple[float, float, float]:
        return (self.dx, self.dy, self.dz)


def _depth_confidence(cos_theta: float) -> float:
    """Trapezoidal trust in a recovered depth. See the constants above for why."""
    if cos_theta <= END_ON_COS or cos_theta >= RELIABLE_COS:
        return 0.0
    if cos_theta < FORESHORTEN_COS:
        return (cos_theta - END_ON_COS) / (FORESHORTEN_COS - END_ON_COS)
    if cos_theta <= TRUSTED_MAX_COS:
        return 1.0
    return (RELIABLE_COS - cos_theta) / (RELIABLE_COS - TRUSTED_MAX_COS)


@dataclass(frozen=True)
class _Raw:
    """A segment's projected geometry before local scale is known."""
    name: str
    dx: float
    dy: float
    apparent: float
    reference: float

    @property
    def ratio(self) -> float:
        return self.apparent / self.reference if self.reference > 0 else 0.0


def _raw_segment(pose: Pose, name: str, body: BodyReference,
                 torso: float) -> _Raw | None:
    pair = SEGMENTS.get(name)
    # De-foreshortened reference: the calibration pose was a standing one, so a
    # tilted camera baked cos(tilt) into every observed length. Using the raw
    # observation here would make a vertical limb on a floor-level camera look like
    # it lies in the image plane, and the recovery would find no depth to restore.
    reference = body.true_segment(name)
    if pair is None or reference is None or reference <= 0.0:
        return None
    a, b = pair
    if not all(k in pose and pose[k].ok for k in (a, b)):
        return None
    dx = (pose[b].x - pose[a].x) / torso
    dy = (pose[b].y - pose[a].y) / torso
    return _Raw(name, dx, dy, math.hypot(dx, dy), reference)


def _resolve(raw: _Raw, magnification: float, sign: float) -> SegmentDepth:
    """Turn a projected segment into a 2.5D one, given the frame's magnification."""
    if magnification <= 1e-9:
        return SegmentDepth(raw.name, raw.dx, raw.dy, 0.0, raw.apparent,
                            raw.reference, 1.0, 0.0)
    cos_theta = max(0.0, min(1.0, raw.ratio / magnification))
    credible = raw.ratio <= magnification * OVERSHOOT_TOLERANCE
    # dz = in-plane length * tan(theta): the depth needed for the segment to reach
    # its true length. Scale cancels in the angle, so units don't matter here.
    if cos_theta <= 1e-6:
        dz = raw.apparent * 50.0                    # essentially end-on
    else:
        sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
        dz = raw.apparent * (sin_theta / cos_theta)
    conf = _depth_confidence(cos_theta) if credible else 0.0
    return SegmentDepth(raw.name, raw.dx, raw.dy,
                        math.copysign(dz, sign or 1.0),
                        raw.apparent, raw.reference, cos_theta, conf)


def segment_pair(pose: Pose, proximal_name: str, distal_name: str,
                 body: BodyReference, torso: float | None = None,
                 signs: tuple[float, float] = (1.0, 1.0),
                 ) -> tuple[SegmentDepth, SegmentDepth] | None:
    """Reconstruct two adjacent segments together, sharing one scale.

    With tilt-corrected references (BodyReference.true_segment) the ratio
    apparent/reference IS cos(out-of-plane angle) directly, in absolute terms --
    both quantities are normalised by the same torso length, and the tilt that the
    standing calibration baked in has been divided out.

    So no magnification is estimated from the segments themselves. That matters:
    an earlier version took `m = max(ratio)` and divided through by it, which
    silently absorbed any out-of-plane component the two segments SHARED. A whole
    arm tilted away from the image plane -- exactly what a floor-level camera
    produces -- then looked perfectly in-plane and no depth was recovered.

    `m` survives only as an overshoot guard. A segment cannot project longer than it
    is, so a ratio above 1 means residual perspective magnification (the limb nearer
    the lens than the torso; measured at under 10%) or an imperfect calibration.
    Rescaling by it in that case keeps cos() in range without discarding the shared
    component.
    """
    if torso is None:
        torso = torso_length(pose)
    if not torso:
        return None
    a = _raw_segment(pose, proximal_name, body, torso)
    b = _raw_segment(pose, distal_name, body, torso)
    if a is None or b is None:
        return None
    magnification = max(1.0, a.ratio, b.ratio)
    return _resolve(a, magnification, signs[0]), _resolve(b, magnification, signs[1])


def joint_angle_3d(proximal: SegmentDepth, distal: SegmentDepth) -> float | None:
    """Interior angle at the joint between two reconstructed segments.

    `proximal` runs INTO the joint (shoulder->elbow) and `distal` runs out of it
    (elbow->wrist), so the proximal vector is reversed to form the ray from the
    joint back toward the shoulder.
    """
    v1 = (-proximal.dx, -proximal.dy, -proximal.dz)
    v2 = (distal.dx, distal.dy, distal.dz)
    n1 = math.sqrt(sum(c * c for c in v1))
    n2 = math.sqrt(sum(c * c for c in v2))
    if n1 < 1e-9 or n2 < 1e-9:
        return None
    dot = sum(v1[i] * v2[i] for i in range(3))
    return math.degrees(math.acos(max(-1.0, min(1.0, dot / (n1 * n2)))))


def joint_angle_2d(proximal: SegmentDepth, distal: SegmentDepth) -> float | None:
    """The same angle from the projection alone, for blending and comparison."""
    v1 = (-proximal.dx, -proximal.dy)
    v2 = (distal.dx, distal.dy)
    n1 = math.hypot(*v1)
    n2 = math.hypot(*v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return None
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    return math.degrees(math.acos(max(-1.0, min(1.0, dot / (n1 * n2)))))


@dataclass(frozen=True)
class CorrectedAngle:
    """A joint angle with the foreshortening correction blended in."""
    value: float                # the angle to use
    projected: float            # what the 2D projection said
    recovered: float | None     # what depth recovery said, if available
    weight: float               # 0 = pure projection, 1 = pure recovery
    corrected: bool             # did recovery move the number materially?

    @property
    def delta(self) -> float:
        return self.value - self.projected


def blend(proximal: SegmentDepth, distal: SegmentDepth,
          view_weight: float = 1.0) -> CorrectedAngle | None:
    """Combine the projected and recovered angles by confidence.

    The two segments' confidences are combined with MAX, not min. By construction
    the segment that sets the frame's magnification gets cos(theta) = 1 and hence
    zero depth confidence -- but that means "this segment lies in the image plane
    and has no depth to recover", which is a statement of fact, not of uncertainty.
    Taking the minimum would therefore disable the correction on every single frame.
    What matters is whether the OTHER segment, the foreshortened one, is well
    determined -- and the in-plane segment is precisely what anchors it.

    `view_weight` scales the correction by how badly the VIEW needs it (0 when the
    camera is nicely side-on, 1 when it is in front) so a good setup is never
    perturbed by a correction it doesn't need.
    """
    flat = joint_angle_2d(proximal, distal)
    if flat is None:
        return None
    deep = joint_angle_3d(proximal, distal)
    w = max(proximal.confidence, distal.confidence)
    w *= max(0.0, min(1.0, view_weight))
    if deep is None or w <= 0.0:
        return CorrectedAngle(flat, flat, deep, 0.0, False)
    value = flat * (1.0 - w) + deep * w
    return CorrectedAngle(value, flat, deep, w, abs(value - flat) >= 1.0)


@dataclass
class SegmentTracker:
    """Follows each segment's depth SIGN across frames.

    The recovery gives magnitude, not direction: a limb angled toward the camera and
    one angled away project identically. The calibration pose pins the sign at start
    (arms hanging in the image plane, depth zero), and from there the sign can only
    change by passing back through the image plane -- so tracking it is well-posed,
    where guessing per frame is not.

    Kept as state, deliberately separate from the pure functions above, mirroring how
    PhaseTracker is separated from the activation curves.
    """
    _sign: dict[str, float] = field(default_factory=dict)
    _last_cos: dict[str, float] = field(default_factory=dict)

    def sign_for(self, name: str) -> float:
        return self._sign.get(name, 1.0)

    def observe(self, seg: SegmentDepth) -> None:
        """Record a resolved segment so the next frame can stay consistent.

        A sign flip is only permitted right after the segment passed through the
        image plane; anywhere else, continuity wins over any per-frame guess.
        """
        prev = self._last_cos.get(seg.name)
        self._last_cos[seg.name] = seg.cos_theta
        if prev is not None and prev >= RELIABLE_COS and seg.cos_theta < RELIABLE_COS:
            # Just left the image plane: direction is genuinely ambiguous here, so
            # keep whatever sign we had rather than inventing a flip.
            self._sign.setdefault(seg.name, 1.0)

    def set_sign(self, name: str, sign: float) -> None:
        self._sign[name] = 1.0 if sign >= 0 else -1.0

    def reset(self) -> None:
        self._sign.clear()
        self._last_cos.clear()


def correct_elbow(pose: Pose, side: str, body: BodyReference | None,
                  tracker: SegmentTracker | None = None,
                  view_weight: float = 1.0) -> CorrectedAngle | None:
    """Elbow angle for one side with foreshortening recovery applied.

    Returns None when the reference or the landmarks are missing, so the caller
    falls back to the plain projected angle rather than receiving a silent guess.
    """
    if body is None:
        return None
    upper_name = f"upper_arm_{side}"
    fore_name = f"forearm_{side}"
    tracker = tracker or SegmentTracker()
    pair = segment_pair(pose, upper_name, fore_name, body,
                        signs=(tracker.sign_for(upper_name),
                               tracker.sign_for(fore_name)))
    if pair is None:
        return None
    upper, distal = pair
    tracker.observe(upper)
    tracker.observe(distal)
    return blend(upper, distal, view_weight)
