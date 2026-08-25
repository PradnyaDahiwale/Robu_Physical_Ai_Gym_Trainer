"""View azimuth: is the camera in a position that can measure this movement?

## The problem

Every angle this project reports is measured in the image plane, so it is only
faithful when the joint's plane of motion faces the camera. For a bicep curl that
plane is the SAGITTAL plane, which means the camera must be roughly to the
athlete's side. Measured error on a true 70° curl:

    azimuth      0°     15°    30°    45°    60°    75°    90°
    error      70.0°  51.4°  35.4°  22.6°  12.6°   4.6°   2.1°   (floor-level)

Until now nothing detected this. The app accepted whatever the projection gave it,
which is why the session history is full of anatomically impossible elbow angles
(0–15°, where a real full curl bottoms out at 30–40°) and shoulder-swing values of
50–177° that would put the upper arm overhead.

## How azimuth is estimated

Apparent shoulder width shrinks as the subject turns away from the camera, while
torso length barely changes. So `shoulder_width / torso_length` is a scale-free
proxy for facing angle, and comparing it against the same ratio measured when the
subject was square to the camera (captured by the setup pose,
vision/camera_pose.py) inverts to an azimuth:

    cos(azimuth) ~= (ratio - ratio_side) / (ratio_front - ratio_side)

`ratio_front` comes from calibration. `ratio_side` is not zero -- side-on, the two
shoulder landmarks are still separated by the chest's depth -- so it is taken from
a population constant rather than assumed away.

This is a coarse estimate, deliberately. It is used to decide whether a metric is
trustworthy and to coach the athlete into position, not to correct anything. The
correction lives in vision/foreshorten.py.

## Honest limits

  * It cannot tell FRONT from BACK: both give a wide shoulder line. That's fine
    here, because both are equally bad for a sagittal movement.
  * A hunched or shrugged posture narrows the shoulder line and reads as more
    side-on than reality.
  * It needs the calibration pose. Uncalibrated, `estimate()` returns None and
    every consumer treats the view as unknown rather than assuming it is good.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

from .camera_pose import BodyReference, shoulder_width, torso_length
from .keypoints import Pose

# Apparent shoulder-width-to-torso ratio when the subject is fully side-on. Not
# zero: the shoulder landmarks stay separated by chest depth. Measured ~0.2-0.25 on
# an adult; the exact value only shifts the low end of the azimuth scale, where
# everything is already "good enough to measure".
SIDE_ON_RATIO = 0.22

# Azimuth bands. The thresholds come from the error table above: below 60° the
# projected elbow angle is wrong by more than 12°, which is larger than the
# tolerance any of the rep or form thresholds were tuned with.
GOOD_AZIMUTH_DEG = 70.0     # measure freely
USABLE_AZIMUTH_DEG = 55.0   # measure, but flag the numbers as approximate


class ViewQuality(str, Enum):
    GOOD = "good"           # side-on enough to trust sagittal angles
    MARGINAL = "marginal"   # measurable, but errors of ~10-20° are expected
    POOR = "poor"           # the movement is happening along the optical axis
    UNKNOWN = "unknown"     # not calibrated, or the torso isn't tracked


@dataclass(frozen=True)
class ViewEstimate:
    """One frame's assessment of whether the camera can see this movement."""
    azimuth_deg: float | None       # 0 = camera in front, 90 = fully side-on
    quality: ViewQuality
    ratio: float | None = None      # the raw shoulder/torso measurement
    hint: str = ""                  # coaching text, empty when the view is fine

    @property
    def usable(self) -> bool:
        """True if sagittal angles are worth reporting at all."""
        return self.quality in (ViewQuality.GOOD, ViewQuality.MARGINAL)

    @property
    def known(self) -> bool:
        return self.azimuth_deg is not None


def estimate(pose: Pose, body: BodyReference | None) -> ViewEstimate:
    """Estimate how side-on the subject is, from the pose alone.

    `body` is the calibrated reference from vision/camera_pose.SetupCalibration.
    Without it the azimuth is unknown -- reported as such rather than guessed,
    because a wrong "good view" verdict is worse than an honest "don't know".
    """
    torso = torso_length(pose)
    sw = shoulder_width(pose)
    if torso is None or sw is None:
        return ViewEstimate(None, ViewQuality.UNKNOWN,
                            hint="step into frame")
    ratio = sw / torso
    if body is None or body.shoulder_ratio <= SIDE_ON_RATIO:
        return ViewEstimate(None, ViewQuality.UNKNOWN, ratio=ratio,
                            hint="stand upright facing the camera to calibrate")

    span = body.shoulder_ratio - SIDE_ON_RATIO
    cos_az = (ratio - SIDE_ON_RATIO) / span
    cos_az = max(0.0, min(1.0, cos_az))
    azimuth = math.degrees(math.acos(cos_az))

    if azimuth >= GOOD_AZIMUTH_DEG:
        return ViewEstimate(azimuth, ViewQuality.GOOD, ratio=ratio)
    if azimuth >= USABLE_AZIMUTH_DEG:
        return ViewEstimate(azimuth, ViewQuality.MARGINAL, ratio=ratio,
                            hint="turn a little more side-on for exact angles")
    return ViewEstimate(
        azimuth, ViewQuality.POOR, ratio=ratio,
        hint=f"turn {int(GOOD_AZIMUTH_DEG - azimuth)}° more side-on "
             f"-- the camera can't see this movement")
