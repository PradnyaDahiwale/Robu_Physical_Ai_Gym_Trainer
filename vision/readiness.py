"""Can this frame's geometry actually be measured?

One place that answers that question, so the app doesn't re-derive it in three
different ways. The answer gates rep counting and logging: while it is False the
current frame is skipped -- not the athlete's posture, but whether the numbers this
frame would produce are trustworthy (camera calibrated, view usable, an arm actually
tracked).

The reason this exists as a hard gate rather than a warning is the session history.
Every session ever recorded contained reps built on geometry that cannot exist --
elbow minima near 0 deg where a real full curl bottoms out at 30-40, and shoulder
"swing" of 50-177 deg that would put the upper arm overhead. Those reps were scored,
flagged, spoken aloud and written to disk. A rep that is never recorded is
recoverable; a rep recorded from nonsense silently corrupts the history and every
report built on it.

The checks run cheapest-first, and the first failure is what the athlete is told --
one instruction at a time, not a list.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Readiness:
    """Whether this frame can be measured, and if not, what to say about it."""
    ok: bool
    reason: str = ""            # operator/athlete-facing, imperative
    detail: str = ""            # secondary line, may be empty

    def __bool__(self) -> bool:
        return self.ok


READY = Readiness(True)


def assess_arms(calibration, view, metrics) -> Readiness:
    """Readiness for the arms workout.

    calibration -- vision.camera_pose.SetupCalibration
    view        -- vision.view_angle.ViewEstimate
    metrics     -- vision.metrics.ArmMetrics for this frame

    Deliberately does NOT gate on presence or posture -- vision.presence.HumanPresence
    exists solely to protect gravity calibration from a hallucinated skeleton now, not
    to decide whether the athlete may start a set. Whether there is really anyone
    there measurable enough to track falls out of the arm-trackability check below:
    an empty or absent pose yields CONF_UNUSABLE on both sides in
    vision.metrics.compute_arm_metrics, which "ARM NOT TRACKED" catches.
    """
    if not calibration.calibrated and not calibration.stalled:
        # Calibration is its own instruction, and its diagnosis is more specific
        # than anything this function could say. Once it has stalled
        # (SetupCalibration.stall_frames), stop waiting and fall through to the
        # uncalibrated/permissive path below instead of blocking forever -- a
        # session that never manages to calibrate previously logged zero reps for
        # its entire length, which is worse than running on raw 2D angles.
        return Readiness(False, "CALIBRATE FIRST",
                         calibration.diagnosis())

    # Only a KNOWN-bad view blocks. `view.known` is False both before calibration
    # and whenever the torso isn't tracked -- and treating "don't know" the same
    # as "measured and it's poor" is exactly the bug that made ArmMetrics.usable()
    # distinguish CONF_UNKNOWN from CONF_UNUSABLE (vision/metrics.py): conflating
    # them once made an entire session log zero reps despite a perfectly
    # reasonable, if uncalibrated, camera.
    if view is not None and view.known and not view.usable:
        return Readiness(False, "FIX THE CAMERA VIEW",
                         view.hint or "the camera cannot see this movement")

    # At least one arm has to be measurable. Per-side, because a side-on view
    # legitimately occludes the far arm -- one good arm is a usable session.
    if metrics is not None:
        if not (metrics.usable("left") or metrics.usable("right")):
            return Readiness(False, "ARM NOT TRACKED",
                             metrics.reason or "no side is measurable")
        if (metrics.l_elbow_angle_deg is None
                and metrics.r_elbow_angle_deg is None):
            return Readiness(False, "ARM NOT TRACKED",
                             "elbow angle unavailable on both sides")

    return READY


def assess(calibration, view, metrics) -> Readiness:
    """Kept as the public entry point even though there is only one workout now."""
    return assess_arms(calibration, view, metrics)
