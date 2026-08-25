"""Is that actually a person, or is the pose model hallucinating?

MediaPipe always returns *something* once its detector fires. Pointed at an empty
room, a chair, a coat on a door or a poster it will happily emit 33 landmarks with
respectable `visibility` scores, and every consumer downstream will treat them as an
athlete. That is how a session can accumulate reps with nobody in front of the camera.

`Keypoint.ok` cannot catch this: it only asks whether the MODEL is confident, and the
model is confident about its nonsense. So this module asks a different question --
whether the landmark set is geometrically consistent with a human body:

  proportions   apparent shoulder width, torso length and limb lengths must sit in
                ranges a real body can produce, relative to each other. Ratios, not
                absolute sizes, so distance from the camera doesn't matter.
  arrangement   the head is above the shoulders, the shoulders above the hips, along
                whatever direction gravity actually points.
  stability     a real person's torso length barely changes between consecutive
                frames. A hallucinated skeleton flickers, because there is no
                underlying structure holding it still.

None of those tests is individually decisive, which is why presence also has
HYSTERESIS: several consecutive plausible frames are needed to declare a person
present, and several consecutive bad ones to declare them gone. That stops a single
noisy frame from letting gravity calibrate against a hallucinated skeleton, and
equally stops a brief occlusion from throwing away a calibration already in
progress.

Pure and deterministic: no wall clock, no I/O, frames arrive one at a time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .camera_pose import UP_IMAGE
from .keypoints import KP, Pose

# Landmarks a human must have for us to claim we can see one. ONE shoulder and ONE
# hip is enough, and that is the whole point:
#
# Requiring both sides is a mistake this project has now made three times. Side-on --
# the placement it recommends -- occludes the far shoulder and far hip, MediaPipe
# reports low visibility for them, and any check demanding all four can never pass. It
# left the app stuck on "GET IN POSITION" indefinitely with a person standing right
# there.
SHOULDER_PAIRS = ((KP.L_SHOULDER, KP.L_HIP), (KP.R_SHOULDER, KP.R_HIP))

# Confidence required on the side being used. MediaPipe's `visibility` is noisy and
# pessimistic on a turned torso, so this is a floor for "seen at all", not a quality
# bar -- the quality judgement lives in vision/metrics.py (TRACK_MIN_CONF).
MIN_CORE_CONF = 0.4

# Plausible ranges, all as ratios so camera distance is irrelevant.
#
# Torso length as a fraction of the frame: a subject smaller than 4% of frame height
# is too far away to measure anything useful, and one over 95% cannot be a whole
# torso in view.
TORSO_MIN = 0.04
TORSO_MAX = 0.95
# Apparent shoulder width / torso length. There is deliberately NO LOWER BOUND.
#
# A first version used 0.10 and rejected the very placement this project recommends:
# side-on, the two shoulder landmarks separate almost entirely along the optical
# axis, so their apparent separation collapses to nearly zero (measured 0.098 at
# azimuth 90, against 0.825 square-on). Shoulder width is a fine AZIMUTH signal --
# that is exactly what vision/view_angle.py uses it for -- but it carries no
# information about whether a body is present.
#
# The upper bound is still useful: no human is three torso-lengths wide, and a
# hallucinated skeleton spread across the frame trips it immediately.
SHOULDER_RATIO_MAX = 1.70
# Upper arm / torso length. Anatomically ~0.55-0.75; widened for foreshortening,
# which can shorten the apparent segment a long way but can never lengthen it much.
LIMB_RATIO_MIN = 0.12
LIMB_RATIO_MAX = 1.30
# Frame-to-frame change in torso length, as a fraction. A real torso is rigid.
MAX_TORSO_JUMP = 0.45


@dataclass(frozen=True)
class PresenceCheck:
    """Why one frame did or didn't look like a person."""
    plausible: bool
    reason: str = ""


def _mid(pose: Pose, a: str, b: str) -> tuple[float, float]:
    return ((pose[a].x + pose[b].x) / 2.0, (pose[a].y + pose[b].y) / 2.0)


def _visible_torso(pose: Pose) -> tuple[tuple[float, float],
                                        tuple[float, float], float] | None:
    """(shoulder, hip, length) from whichever side is best tracked, or None.

    Prefers the midpoints when both sides are available -- that is the more stable
    axis -- but falls back to a single side so a side-on subject is still seen.
    """
    good = [(sh, hip) for sh, hip in SHOULDER_PAIRS
            if sh in pose and hip in pose
            and pose[sh].confidence >= MIN_CORE_CONF
            and pose[hip].confidence >= MIN_CORE_CONF]
    if not good:
        return None
    if len(good) == 2:
        s = _mid(pose, KP.L_SHOULDER, KP.R_SHOULDER)
        h = _mid(pose, KP.L_HIP, KP.R_HIP)
    else:
        sh, hip = good[0]
        s = (pose[sh].x, pose[sh].y)
        h = (pose[hip].x, pose[hip].y)
    length = math.dist(s, h)
    if length < 1e-6:
        return None
    return s, h, length


def looks_human(pose: Pose, up: tuple[float, float] = UP_IMAGE) -> PresenceCheck:
    """Single-frame plausibility. `up` is the gravity reference, when known."""
    if not pose:
        return PresenceCheck(False, "no landmarks")

    torso = _visible_torso(pose)
    if torso is None:
        return PresenceCheck(False, "shoulder and hip not both visible")
    sh, hip, length = torso
    if not (TORSO_MIN <= length <= TORSO_MAX):
        return PresenceCheck(False, "torso size implausible")

    # Shoulder width is checked only for an ABSURD upper bound, and only when both
    # shoulders are actually visible. It carries no lower-bound information: side-on
    # the two landmarks separate along the optical axis and the apparent width
    # collapses to near zero (0.098 of torso length at azimuth 90 vs 0.825 square-on).
    if all(k in pose and pose[k].ok for k in (KP.L_SHOULDER, KP.R_SHOULDER)):
        sw = math.dist((pose[KP.L_SHOULDER].x, pose[KP.L_SHOULDER].y),
                       (pose[KP.R_SHOULDER].x, pose[KP.R_SHOULDER].y))
        if sw / length > SHOULDER_RATIO_MAX:
            return PresenceCheck(False, "body proportions implausible")

    # Shoulders must sit above the hips along gravity. Uses the calibrated up-vector
    # so a rolled camera doesn't reject a perfectly good subject.
    along_up = (sh[0] - hip[0]) * up[0] + (sh[1] - hip[1]) * up[1]
    if along_up <= 0.0:
        return PresenceCheck(False, "body is upside down")

    # Head above the shoulders, when the nose is available.
    if KP.NOSE in pose and pose[KP.NOSE].ok:
        nose = (pose[KP.NOSE].x, pose[KP.NOSE].y)
        head_up = (nose[0] - sh[0]) * up[0] + (nose[1] - sh[1]) * up[1]
        if head_up <= -0.5 * length:
            return PresenceCheck(False, "head is not above the shoulders")

    # Any limb we can see must be a plausible length relative to the torso.
    for a, b in ((KP.L_SHOULDER, KP.L_ELBOW), (KP.R_SHOULDER, KP.R_ELBOW)):
        if a in pose and b in pose and pose[a].ok and pose[b].ok:
            seg = math.dist((pose[a].x, pose[a].y), (pose[b].x, pose[b].y)) / length
            if seg > LIMB_RATIO_MAX or seg < LIMB_RATIO_MIN:
                return PresenceCheck(False, "limb proportions implausible")

    return PresenceCheck(True)


@dataclass
class PresenceConfig:
    # Consecutive plausible frames before a person is declared present. At ~15-20
    # fps this is a fraction of a second -- long enough that a flicker can't start a
    # set, short enough not to feel laggy.
    enter_frames: int = 6
    # Consecutive implausible frames before they are declared gone. Longer than
    # enter_frames on purpose: losing a subject mid-set is far more costly than
    # taking an extra moment to notice them arriving.
    exit_frames: int = 12


@dataclass
class HumanPresence:
    """Tracks whether a person is in frame, with hysteresis. One per session."""
    cfg: PresenceConfig = field(default_factory=PresenceConfig)
    _present: bool = False
    _good_run: int = 0
    _bad_run: int = 0
    _last_torso: float | None = None
    _reason: str = "waiting for a person"

    @property
    def present(self) -> bool:
        return self._present

    @property
    def reason(self) -> str:
        """Why nobody is considered present, for display. Empty when present."""
        return "" if self._present else self._reason

    def reset(self) -> None:
        self._present = False
        self._good_run = 0
        self._bad_run = 0
        self._last_torso = None
        self._reason = "waiting for a person"

    def update(self, pose: Pose,
               up: tuple[float, float] = UP_IMAGE) -> bool:
        """Feed one frame. Returns whether a person is present after it."""
        check = looks_human(pose, up)

        # Rigidity: a real torso doesn't change length abruptly between frames.
        if check.plausible:
            span = _visible_torso(pose)
            torso = span[2] if span else None
            if torso is not None:
                if self._last_torso is not None:
                    jump = abs(torso - self._last_torso) / max(self._last_torso, 1e-6)
                    if jump > MAX_TORSO_JUMP:
                        check = PresenceCheck(False, "skeleton is not holding still")
                self._last_torso = torso
        else:
            self._last_torso = None

        if check.plausible:
            self._good_run += 1
            self._bad_run = 0
            if not self._present and self._good_run >= self.cfg.enter_frames:
                self._present = True
        else:
            self._bad_run += 1
            self._good_run = 0
            self._reason = check.reason
            if self._present and self._bad_run >= self.cfg.exit_frames:
                self._present = False
        return self._present
