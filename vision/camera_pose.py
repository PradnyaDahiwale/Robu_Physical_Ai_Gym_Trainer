"""Camera placement, gravity, and a per-subject body reference.

## Why this module exists

Two facts drove everything here, both measured (see ADR-0014):

**Camera HEIGHT barely matters. Camera AZIMUTH is everything.** For a true 70°
curl, 2 m from the subject, the projected elbow angle errs by:

    azimuth:      0°     15°    30°    45°    60°    75°    90°
    on the floor  70.0°  51.4°  35.4°  22.6°  12.6°  4.6°   2.1°
    chest height  70.0°  19.9°   4.8°   0.2°   1.7°  1.6°   0.2°

Read down a column: height is nearly free. Read across a row: azimuth dominates,
and a camera placed in FRONT of the athlete is hopeless at any height. A phone on
the floor beside your foot is a perfectly good rig; the same phone in front of
your feet is not.

That matters because a phone on the floor is what people will actually do, and the
project previously told them "stand side-on" while silently accepting garbage when
they didn't.

## What is calibrated, and why it's one pose

`SetupCalibration` captures three things from a single deliberate pose -- upright,
FACING the camera, arms hanging at your sides, held still for about a second:

  up-vector      which image direction is gravity, so a tilted or floor-standing
                 camera doesn't read an upright athlete as leaning. Needs the
                 subject upright.
  shoulder ref   the apparent shoulder width when square to the camera. This is
                 the zero point for estimating view azimuth later, because
                 apparent shoulder width shrinks as the subject turns away.
                 Needs the subject facing the camera.
  limb lengths   each segment's length, in units normalised by torso length so
                 they're independent of distance. Feeds the foreshortening
                 recovery in vision/foreshorten.py. Needs each limb roughly
                 parallel to the image plane -- which is exactly what "standing
                 upright with arms hanging" gives for every limb at once.

Those three requirements are satisfied by the same pose, which is why it is one
step and not three. The pose also gives the foreshortening recovery a known
starting point: with the arms hanging in the image plane, every segment's
out-of-plane component is zero, which resolves the sign ambiguity that method
otherwise has.

Pure and deterministic: time arrives as a parameter, no wall clock, no I/O.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

from .keypoints import KP, Pose

# Image-space "up" when nothing better is known: -y, since image y grows downward.
UP_IMAGE = (0.0, -1.0)


class CameraHeight(str, Enum):
    """Where the camera sits, as the user declares it.

    Named for how a person would describe it rather than in metres, since nobody
    measures their tripod. The values drive expected-tilt cross-checks and the
    keystone severity used when correcting squat depth -- NOT the joint angles,
    which don't care (see the table in the module docstring).
    """
    BELOW = "below"   # on the floor / at the foot, tilted up, frames foot->head
    MID = "mid"       # between torso and chest, roughly level
    UP = "up"         # chest to head height, tilted slightly down


@dataclass(frozen=True)
class PlacementProfile:
    """What to expect from a declared camera height."""
    height: CameraHeight
    height_m: tuple[float, float]        # plausible range, for the tilt check
    expect_tilt_deg: tuple[float, float]  # |roll| range once calibrated
    # Nominal ELEVATION: the angle from the camera up to the subject's mid-torso.
    # Positive = looking up. This is the number the declared height actually buys,
    # and it is not observable from the pose:
    #
    #   Pitching a camera up does NOT rotate the image. A vertical torso still
    #   projects to a vertical line, so the gravity calibration -- which reads the
    #   torso's apparent direction -- measures camera ROLL and is blind to pitch.
    #   What pitch does is foreshorten VERTICAL things by cos(elevation), and that
    #   is what corrupts a standing calibration's limb lengths.
    #
    # Hence the user declaring "the camera is on the floor" is genuinely
    # informative rather than a convenience: nothing in the image reveals it.
    elevation_deg: float
    # How badly perspective distorts a VERTICAL ratio like squat depth. A floor
    # camera sees the hips much closer than the shoulders, so the same body
    # produces different apparent proportions at different points in a squat.
    keystone: str                        # "strong" | "mild" | "none"
    hint: str

    def tilt_is_consistent(self, tilt_deg: float) -> bool:
        lo, hi = self.expect_tilt_deg
        return lo - 8.0 <= tilt_deg <= hi + 12.0


PLACEMENTS: dict[CameraHeight, PlacementProfile] = {
    # Elevations assume the subject's mid-torso around 1.2 m and a working distance
    # of roughly 2 m -- atan(1.1/2.2) ~ 27 deg for a camera on the floor.
    CameraHeight.BELOW: PlacementProfile(
        CameraHeight.BELOW, (0.0, 0.35), (0.0, 20.0), 27.0, "strong",
        "camera on the floor: keep it BESIDE your foot, not in front of it"),
    CameraHeight.MID: PlacementProfile(
        CameraHeight.MID, (0.8, 1.35), (0.0, 15.0), 0.0, "mild",
        "camera at torso/chest height: aim it level, subject side-on"),
    CameraHeight.UP: PlacementProfile(
        CameraHeight.UP, (1.35, 1.8), (0.0, 20.0), -10.0, "mild",
        "camera at chest/head height: tilt down slightly, subject side-on"),
}


def profile_for(height: CameraHeight | str) -> PlacementProfile:
    return PLACEMENTS[CameraHeight(height)]


# --- Geometry helpers -------------------------------------------------------

def torso_axis(pose: Pose) -> tuple[float, float] | None:
    """Unit vector from hip midpoint toward shoulder midpoint, in image space.

    Vertical when the subject stands upright, so it is what the gravity reference
    calibrates from. None when the four landmarks it needs aren't confident.
    """
    needed = (KP.L_SHOULDER, KP.R_SHOULDER, KP.L_HIP, KP.R_HIP)
    if not all(k in pose and pose[k].ok for k in needed):
        return None
    sx = (pose[KP.L_SHOULDER].x + pose[KP.R_SHOULDER].x) / 2.0
    sy = (pose[KP.L_SHOULDER].y + pose[KP.R_SHOULDER].y) / 2.0
    hx = (pose[KP.L_HIP].x + pose[KP.R_HIP].x) / 2.0
    hy = (pose[KP.L_HIP].y + pose[KP.R_HIP].y) / 2.0
    dx, dy = sx - hx, sy - hy
    n = math.hypot(dx, dy)
    if n < 1e-6:
        return None
    return (dx / n, dy / n)


def torso_length(pose: Pose) -> float | None:
    """Hip-midpoint to shoulder-midpoint distance, in normalized image units.

    The project's unit of scale. Dividing any other image length by this makes it
    independent of how far the subject stands from the camera, which is what lets
    limb lengths calibrated once be compared against later frames.
    """
    needed = (KP.L_SHOULDER, KP.R_SHOULDER, KP.L_HIP, KP.R_HIP)
    if not all(k in pose and pose[k].ok for k in needed):
        return None
    sx = (pose[KP.L_SHOULDER].x + pose[KP.R_SHOULDER].x) / 2.0
    sy = (pose[KP.L_SHOULDER].y + pose[KP.R_SHOULDER].y) / 2.0
    hx = (pose[KP.L_HIP].x + pose[KP.R_HIP].x) / 2.0
    hy = (pose[KP.L_HIP].y + pose[KP.R_HIP].y) / 2.0
    d = math.hypot(sx - hx, sy - hy)
    return d if d > 1e-6 else None


def shoulder_width(pose: Pose) -> float | None:
    """Apparent distance between the shoulders, in normalized image units."""
    if not all(k in pose and pose[k].ok for k in (KP.L_SHOULDER, KP.R_SHOULDER)):
        return None
    d = math.dist((pose[KP.L_SHOULDER].x, pose[KP.L_SHOULDER].y),
                  (pose[KP.R_SHOULDER].x, pose[KP.R_SHOULDER].y))
    return d if d > 1e-9 else None


def angle_between_units(a: tuple[float, float],
                        b: tuple[float, float]) -> float:
    """Unsigned angle in degrees between two unit vectors."""
    dot = max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1]))
    return math.degrees(math.acos(dot))


# Segments whose length is calibrated, keyed by name, as (proximal, distal).
SEGMENTS: dict[str, tuple[str, str]] = {
    "upper_arm_left": (KP.L_SHOULDER, KP.L_ELBOW),
    "upper_arm_right": (KP.R_SHOULDER, KP.R_ELBOW),
    "forearm_left": (KP.L_ELBOW, KP.L_WRIST),
    "forearm_right": (KP.R_ELBOW, KP.R_WRIST),
}


def segment_length(pose: Pose, name: str) -> float | None:
    """One segment's apparent length in normalized image units, or None."""
    pair = SEGMENTS.get(name)
    if pair is None:
        return None
    a, b = pair
    if not all(k in pose and pose[k].ok for k in (a, b)):
        return None
    d = math.dist((pose[a].x, pose[a].y), (pose[b].x, pose[b].y))
    return d if d > 1e-9 else None


# --- Calibration ------------------------------------------------------------

@dataclass
class CalibrationConfig:
    # Agreeing samples required before the calibration is accepted. ~1 s at 20 fps.
    min_samples: int = 20
    # Allowed spread of the torso axis across those samples, in degrees, measured at
    # the PERCENTILE below rather than as a maximum.
    #
    # Originally 2.5 deg with a max(): tuned against synthetic poses that carry no
    # landmark noise at all, and it made calibration effectively impossible on a
    # real camera -- a whole 67-second session completed without ever calibrating.
    # Real MediaPipe torso-axis jitter on a still subject is a few degrees, and a
    # max() over 20 frames is decided by the single worst one.
    max_spread_deg: float = 7.0
    # Fraction of samples that must fall within max_spread_deg. Tolerates a few
    # bad frames without tolerating actual movement.
    spread_percentile: float = 0.8
    # Reject the calibration pose if the subject isn't reasonably square to the
    # camera -- the shoulder reference is meaningless otherwise, and so is every
    # azimuth derived from it. Expressed as apparent shoulder width / torso length;
    # a square-on adult sits near 0.8, a side-on one near 0.2. Set low enough to
    # accept a real body that isn't perfectly square.
    min_facing_ratio: float = 0.45
    # An arm that isn't hanging reasonably straight down can't calibrate a limb
    # length, because the segment wouldn't be parallel to the image plane.
    max_arm_lift_deg: float = 35.0
    # Frames without success after which the caller should stop waiting and run
    # uncalibrated. Prevents a silent stall from blocking a whole session.
    stall_frames: int = 150


@dataclass(frozen=True)
class BodyReference:
    """Per-subject scale references, all normalized by torso length.

    `segments` holds lengths exactly AS OBSERVED during the calibration pose. That
    matters: the pose is a standing one, so every segment was roughly vertical, and
    a tilted camera foreshortens vertical things. An as-observed length therefore
    already contains a factor of cos(tilt), which would make a vertical limb look
    like it lies in the image plane when it does not.

    `true_segment()` divides that factor back out, giving the length the segment
    would project at if it were parallel to the image plane -- the quantity the
    foreshortening recovery in vision/foreshorten.py actually needs.

    The angle used is the camera's ELEVATION, taken from the declared camera height
    (PlacementProfile.elevation_deg), NOT the measured roll. Pitch is what
    foreshortens vertical things, and pitch is invisible in the pose: tilting a
    camera up leaves a vertical torso projecting vertically. That is precisely why
    the camera height has to be declared rather than inferred.
    """
    shoulder_ratio: float                       # shoulder width / torso, square-on
    segments: dict[str, float] = field(default_factory=dict)  # name -> len/torso
    elevation_deg: float = 0.0                  # camera elevation, from placement

    def segment(self, name: str) -> float | None:
        """Length as observed at calibration, torso-relative."""
        return self.segments.get(name)

    def true_segment(self, name: str) -> float | None:
        """Length de-foreshortened for the camera tilt, torso-relative.

        Capped at 60 deg of tilt: beyond that cos() approaches zero and the
        correction would amplify noise without bound, so the raw observation is
        returned instead and the recovery degrades to the untilted assumption.
        """
        observed = self.segments.get(name)
        if observed is None:
            return None
        tilt = min(abs(self.elevation_deg), 60.0)
        c = math.cos(math.radians(tilt))
        if c <= 1e-3:
            return observed
        return observed / c


@dataclass
class SetupCalibration:
    """Gravity + body reference from one setup pose. Keep one per session.

    Feed every frame to `observe()`. Until it completes, `up` falls back to
    image-up and `body` is None, so the pipeline runs uncalibrated exactly as it
    did before -- which is correct for a level, square-on camera.
    """
    cfg: CalibrationConfig = field(default_factory=CalibrationConfig)
    placement: PlacementProfile = field(
        default_factory=lambda: PLACEMENTS[CameraHeight.MID])
    _axis_samples: list[tuple[float, float]] = field(default_factory=list)
    _ratio_samples: list[float] = field(default_factory=list)
    _segment_samples: dict[str, list[float]] = field(default_factory=dict)
    _up: tuple[float, float] | None = None
    _body: BodyReference | None = None
    _reject_reason: str = ""
    _frames: int = 0                 # frames observed since the last reset
    _last_spread: float = 0.0        # for diagnosing a stall

    # -- state -------------------------------------------------------------
    @property
    def calibrated(self) -> bool:
        return self._up is not None and self._body is not None

    @property
    def up(self) -> tuple[float, float]:
        return self._up if self._up is not None else UP_IMAGE

    @property
    def body(self) -> BodyReference | None:
        return self._body

    @property
    def tilt_deg(self) -> float:
        """How far the calibrated up-vector is from image-up. 0 = level camera."""
        return angle_between_units(self.up, UP_IMAGE)

    @property
    def steep(self) -> bool:
        return self.calibrated and self.tilt_deg >= 25.0

    @property
    def reject_reason(self) -> str:
        """Why the last frame couldn't contribute, for on-screen coaching."""
        return self._reject_reason

    def tilt_matches_placement(self) -> bool:
        """Does the measured tilt agree with the declared camera height?

        A mismatch means either the camera isn't where the user said, or the
        calibration caught them mid-movement. Either way the operator should know,
        because every vertical metric depends on this reference.
        """
        if not self.calibrated:
            return True
        return self.placement.tilt_is_consistent(self.tilt_deg)

    @property
    def stalled(self) -> bool:
        """Has calibration been failing long enough that we should give up?

        The caller then runs uncalibrated rather than blocking the session -- which
        is what happened once already: a 67-second session logged zero reps because
        nothing ever calibrated and the metric gate treated "unknown" as "unusable".
        """
        return not self.calibrated and self._frames >= self.cfg.stall_frames

    def diagnosis(self) -> str:
        """Why calibration isn't completing, for an operator-facing message."""
        if self.calibrated:
            return "calibrated"
        if self._reject_reason:
            return self._reject_reason
        return (f"torso still moving ({self._last_spread:.1f} deg spread, need "
                f"under {self.cfg.max_spread_deg:.0f})")

    def reset(self) -> None:
        self._axis_samples.clear()
        self._ratio_samples.clear()
        self._segment_samples.clear()
        self._up = None
        self._body = None
        self._reject_reason = ""
        self._frames = 0
        self._last_spread = 0.0

    # -- ingest ------------------------------------------------------------
    def observe(self, pose: Pose) -> bool:
        """Feed one frame. True on the frame calibration completes.

        Ignored once calibrated: the reference describes the CAMERA and the
        SUBJECT'S BUILD, neither of which changes during a set, and continuing to
        average in workout frames would drag both toward whatever the athlete
        happens to do most.
        """
        if self.calibrated:
            return False
        self._frames += 1

        axis = torso_axis(pose)
        torso = torso_length(pose)
        sw = shoulder_width(pose)
        if axis is None or torso is None or sw is None:
            self._clear_run("step into frame -- head, shoulders and hips needed")
            return False

        ratio = sw / torso
        if ratio < self.cfg.min_facing_ratio:
            self._clear_run("turn to FACE the camera to calibrate")
            return False

        lift = self._arm_lift_deg(pose, axis)
        if lift is not None and lift > self.cfg.max_arm_lift_deg:
            self._clear_run("let your arms hang straight down")
            return False

        self._axis_samples.append(axis)
        self._ratio_samples.append(ratio)
        for name in SEGMENTS:
            length = segment_length(pose, name)
            if length is not None:
                self._segment_samples.setdefault(name, []).append(length / torso)

        if len(self._axis_samples) < self.cfg.min_samples:
            self._reject_reason = "hold still…"
            return False

        window = self._axis_samples[-self.cfg.min_samples:]
        mean_axis = _mean_unit(window)
        if mean_axis is None:
            self._clear_run("")
            return False
        # Percentile, not max: one jittery frame in twenty must not veto a pose the
        # athlete is genuinely holding. See CalibrationConfig.max_spread_deg.
        deviations = sorted(angle_between_units(s, mean_axis) for s in window)
        idx = min(len(deviations) - 1,
                  int(self.cfg.spread_percentile * (len(deviations) - 1)))
        spread = deviations[idx]
        self._last_spread = spread
        if spread > self.cfg.max_spread_deg:
            # Still moving. Keep the recent window rather than dropping everything;
            # the athlete may simply be settling into position.
            self._axis_samples = window
            self._ratio_samples = self._ratio_samples[-self.cfg.min_samples:]
            for name, vals in self._segment_samples.items():
                self._segment_samples[name] = vals[-self.cfg.min_samples:]
            self._reject_reason = "hold still…"
            return False

        self._up = mean_axis
        n = self.cfg.min_samples
        self._body = BodyReference(
            shoulder_ratio=_median(self._ratio_samples[-n:]),
            segments={name: _median(vals[-n:])
                      for name, vals in self._segment_samples.items()
                      if len(vals) >= n // 2},
            # From the DECLARED placement, so the recovery can divide out the
            # vertical foreshortening baked into this standing pose. Not measurable
            # from the image -- see PlacementProfile.elevation_deg.
            elevation_deg=self.placement.elevation_deg,
        )
        self._axis_samples.clear()
        self._ratio_samples.clear()
        self._segment_samples.clear()
        self._reject_reason = ""
        return True

    def _clear_run(self, reason: str) -> None:
        """Calibration needs a contiguous run of good frames."""
        self._axis_samples.clear()
        self._ratio_samples.clear()
        self._segment_samples.clear()
        self._reject_reason = reason

    def _arm_lift_deg(self, pose: Pose,
                      axis: tuple[float, float]) -> float | None:
        """How far the upper arms are from hanging along the torso axis.

        A raised arm would calibrate a foreshortened upper-arm length, which would
        then make every later foreshortening estimate wrong in the same direction.
        """
        down = (-axis[0], -axis[1])
        lifts = []
        for sh, el in ((KP.L_SHOULDER, KP.L_ELBOW), (KP.R_SHOULDER, KP.R_ELBOW)):
            if not all(k in pose and pose[k].ok for k in (sh, el)):
                continue
            dx = pose[el].x - pose[sh].x
            dy = pose[el].y - pose[sh].y
            n = math.hypot(dx, dy)
            if n < 1e-9:
                continue
            lifts.append(angle_between_units((dx / n, dy / n), down))
        return max(lifts) if lifts else None


def _mean_unit(vectors: list[tuple[float, float]]) -> tuple[float, float] | None:
    if not vectors:
        return None
    sx = sum(v[0] for v in vectors) / len(vectors)
    sy = sum(v[1] for v in vectors) / len(vectors)
    n = math.hypot(sx, sy)
    if n < 1e-6:
        return None
    return (sx / n, sy / n)


def _median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2.0


# --- Backwards-compatible alias --------------------------------------------
# The gravity reference was previously its own class. SetupCalibration is a strict
# superset, so the old name stays as an alias rather than duplicating the logic.
GravityReference = SetupCalibration
GravityConfig = CalibrationConfig
