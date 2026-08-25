"""Camera placement: view azimuth, occlusion rejection, foreshortening recovery.

These cover A-E from the placement work (ADR-0014). The premise the whole file
rests on, measured before any of it was built:

    camera AZIMUTH dominates, camera HEIGHT is nearly free

For a true 70 deg curl the projected elbow angle errs by 70 deg with the camera in
FRONT of the athlete at any height, and by ~2 deg side-on at floor level. So the
job is not to correct for height -- it is to (a) detect a bad azimuth and say so,
(b) refuse to report what the viewpoint can't support, and (c) recover the angle
from limb foreshortening when the view is poor.

The synthetic poses here come from a full perspective projection with known ground
truth (`_render`), not from the orthographic helpers in tests/synth.py -- perspective
is the whole point, since foreshortening is what's being recovered.
"""

from __future__ import annotations

import math
import statistics

import pytest

from tests.synth import make_arm_pose
from vision.camera_pose import (CalibrationConfig, CameraHeight, SetupCalibration,
                                profile_for, shoulder_width, torso_length)
from vision.foreshorten import SegmentTracker, correct_elbow
from vision.keypoints import KP, Keypoint
from vision.metrics import (CONF_LOW, CONF_OK, CONF_UNKNOWN, CONF_UNUSABLE,
                            compute_arm_metrics)
from vision.view_angle import ViewQuality, estimate

SH_W, HIP_W, TORSO, UPPER, FORE = 0.38, 0.24, 0.46, 0.30, 0.27


def _render(elbow_deg: float, azim_deg: float, cam_h: float,
            dist: float = 2.2, arms_down: bool = False,
            hip_h: float = 1.0) -> dict:
    """Perspective-project a subject to a normalized Pose. Ground truth known.

    Body frame: +y up, +z the direction the subject faces, +x their right. The curl
    happens in the sagittal (y-z) plane, so `azim_deg` = 0 puts the camera in front
    (motion along the optical axis, worst case) and 90 puts it to the side (motion
    in the image plane, best case).
    """
    az = math.radians(azim_deg)
    th = math.radians(elbow_deg)
    body: dict[str, tuple[float, float, float]] = {}
    for sgn, (S, H, E, W) in ((-1, (KP.L_SHOULDER, KP.L_HIP, KP.L_ELBOW, KP.L_WRIST)),
                              (+1, (KP.R_SHOULDER, KP.R_HIP, KP.R_ELBOW, KP.R_WRIST))):
        sh = (sgn * SH_W / 2, hip_h + TORSO, 0.0)
        hip = (sgn * HIP_W / 2, hip_h, 0.0)
        el = (sh[0], sh[1] - UPPER, 0.0)
        # Interior angle at the elbow between (elbow->shoulder) = +y and the forearm.
        d = (0.0, -1.0, 0.0) if arms_down else (0.0, math.cos(th), math.sin(th))
        wr = (el[0] + FORE * d[0], el[1] + FORE * d[1], el[2] + FORE * d[2])
        body[S], body[H], body[E], body[W] = sh, hip, el, wr
    body[KP.NOSE] = (0.0, hip_h + TORSO + 0.25, 0.0)

    cam = (dist * math.sin(az), cam_h, dist * math.cos(az))
    target = (0.0, hip_h + TORSO * 0.5, 0.0)
    fwd = [target[i] - cam[i] for i in range(3)]
    n = math.dist(cam, target)
    fwd = [v / n for v in fwd]
    up = [0.0, 1.0, 0.0]
    right = [up[1] * fwd[2] - up[2] * fwd[1], up[2] * fwd[0] - up[0] * fwd[2],
             up[0] * fwd[1] - up[1] * fwd[0]]
    n = math.hypot(*right) or 1e-9
    right = [v / n for v in right]
    upv = [fwd[1] * right[2] - fwd[2] * right[1],
           fwd[2] * right[0] - fwd[0] * right[2],
           fwd[0] * right[1] - fwd[1] * right[0]]
    pose = {}
    for key, p in body.items():
        v = [p[i] - cam[i] for i in range(3)]
        z = sum(v[i] * fwd[i] for i in range(3)) or 1e-6
        ix = sum(v[i] * right[i] for i in range(3)) / z
        iy = sum(v[i] * upv[i] for i in range(3)) / z
        pose[key] = Keypoint(0.5 + ix * 0.9, 0.5 - iy * 0.9, 0.95)
    return pose


def _calibrate(cam_h: float, place: str) -> SetupCalibration:
    """Run the setup pose: upright, facing the camera, arms hanging."""
    cal = SetupCalibration(placement=profile_for(place))
    for _ in range(cal.cfg.min_samples + 5):
        cal.observe(_render(180.0, 0.0, cam_h, arms_down=True))
    assert cal.calibrated, f"calibration refused: {cal.reject_reason}"
    return cal


# ------------------------------------------------------- the core premise --

def test_azimuth_matters_far_more_than_height():
    """The measurement the whole design rests on. If this inverts, revisit ADR-0014."""
    def err(azim, cam_h):
        m = compute_arm_metrics(_render(70.0, azim, cam_h), strict=False)
        return abs(m.r_elbow_angle_deg - 70.0)

    # Across heights at a fixed good azimuth: small spread.
    side_on = [err(90.0, h) for h in (0.1, 0.6, 1.2, 1.6)]
    assert max(side_on) < 8.0, f"height should be nearly free side-on: {side_on}"
    # Across azimuths at a fixed height: enormous spread.
    assert err(0.0, 1.2) > 30.0, "a camera in front must be badly wrong"
    assert err(0.0, 0.1) > 30.0, "...at floor level too -- height doesn't rescue it"


# --------------------------------------------------------- A: view azimuth --

def test_azimuth_is_unknown_without_calibration():
    """A wrong 'good view' verdict is worse than an honest 'don't know'."""
    v = estimate(_render(70.0, 90.0, 1.2), None)
    assert v.quality is ViewQuality.UNKNOWN
    assert v.azimuth_deg is None
    assert not v.known
    assert "calibrate" in v.hint


def test_azimuth_tracks_the_real_camera_position():
    cal = _calibrate(1.2, "mid")
    seen = []
    for truth in (0.0, 30.0, 60.0, 90.0):
        v = estimate(_render(180.0, truth, 1.2, arms_down=True), cal.body)
        assert v.known
        seen.append(v.azimuth_deg)
        assert abs(v.azimuth_deg - truth) < 20.0, (
            f"azimuth {v.azimuth_deg:.0f} vs truth {truth}")
    assert seen == sorted(seen), "must be monotonic in true azimuth"


def test_view_quality_bands_and_hints():
    cal = _calibrate(1.2, "mid")
    front = estimate(_render(180.0, 0.0, 1.2, arms_down=True), cal.body)
    side = estimate(_render(180.0, 90.0, 1.2, arms_down=True), cal.body)
    assert front.quality is ViewQuality.POOR
    assert not front.usable
    assert "more side-on" in front.hint
    assert side.quality is ViewQuality.GOOD
    assert side.usable
    assert side.hint == "", "a good view needs no coaching"


def test_azimuth_estimate_is_height_insensitive():
    """It keys on shoulder width vs torso, both of which survive a height change."""
    for place, h in (("below", 0.1), ("mid", 1.2), ("up", 1.6)):
        cal = _calibrate(h, place)
        v = estimate(_render(180.0, 90.0, h, arms_down=True), cal.body)
        assert v.azimuth_deg is not None and v.azimuth_deg > 55.0, (
            f"{place}: side-on should read side-on, got {v.azimuth_deg}")


# ------------------------------------------------ calibration requirements --

def test_calibration_needs_a_facing_pose():
    cal = SetupCalibration()
    for _ in range(30):
        cal.observe(_render(170.0, 90.0, 1.2, arms_down=True))   # side view
    assert not cal.calibrated
    assert "FACE" in cal.reject_reason


def test_calibration_needs_arms_hanging():
    """A raised arm calibrates a foreshortened length, poisoning every recovery."""
    cal = SetupCalibration()
    for _ in range(30):
        cal.observe(make_arm_pose(180.0, 180.0, shoulder_flexion_deg=70.0))
    assert not cal.calibrated
    assert "hang" in cal.reject_reason


def test_calibration_captures_limb_lengths_and_shoulder_reference():
    cal = _calibrate(1.2, "mid")
    body = cal.body
    assert body is not None
    assert body.shoulder_ratio == pytest.approx(SH_W / TORSO, rel=0.25)
    for name in ("upper_arm_left", "upper_arm_right", "forearm_left",
                 "forearm_right"):
        assert body.segment(name) is not None, f"missing {name}"
    assert body.segment("upper_arm_right") == pytest.approx(UPPER / TORSO, rel=0.25)


def test_declared_height_supplies_the_elevation_the_image_cannot():
    """Pitch leaves a vertical torso vertical, so it must be declared, not inferred."""
    below = _calibrate(0.1, "below")
    mid = _calibrate(1.2, "mid")
    # Both see an unrolled camera, so measured roll is ~0 either way...
    assert below.tilt_deg == pytest.approx(0.0, abs=2.0)
    assert mid.tilt_deg == pytest.approx(0.0, abs=2.0)
    # ...but the declared elevation differs, and that is what the recovery uses.
    assert below.body.elevation_deg > 20.0
    assert mid.body.elevation_deg == pytest.approx(0.0, abs=1.0)
    assert below.body.true_segment("forearm_right") > below.body.segment("forearm_right")


def test_placement_profiles_are_distinct():
    heights = [profile_for(h) for h in CameraHeight]
    assert len({p.elevation_deg for p in heights}) == len(heights)
    assert profile_for("below").keystone == "strong"
    assert "BESIDE" in profile_for("below").hint


# ----------------------------------------- C: occlusion / tracking rejection --

def _occlude(pose: dict, *names: str, conf: float = 0.35) -> dict:
    out = dict(pose)
    for n in names:
        out[n] = Keypoint(pose[n].x, pose[n].y, conf)
    return out


def test_poorly_tracked_side_is_rejected_not_guessed():
    """The far shoulder/hip on a side view is inferred; building a torso axis on it
    is what produced 50-177 deg 'swinging' values in the session history."""
    pose = _occlude(_render(70.0, 90.0, 1.2), KP.L_SHOULDER, KP.L_HIP)
    strict = compute_arm_metrics(pose, strict=True)
    assert strict.l_elbow_angle_deg is None
    assert strict.l_shoulder_flexion_deg is None
    assert strict.l_confidence == CONF_UNUSABLE
    # The well-tracked side is unaffected.
    assert strict.r_elbow_angle_deg is not None


def test_permissive_mode_still_available_for_comparison():
    pose = _occlude(_render(70.0, 90.0, 1.2), KP.L_SHOULDER, KP.L_HIP)
    loose = compute_arm_metrics(pose, strict=False)
    assert loose.l_elbow_angle_deg is not None, (
        "strict=False must reproduce the old permissive behaviour")


def test_relative_confidence_catches_asymmetric_occlusion():
    """A side much less confident than its mirror is occluded, even above the floor.

    0.65 clears TRACK_MIN_CONF outright, so only the relative test can catch it --
    which is the case that matters, because MediaPipe stays optimistic about
    landmarks it is inferring rather than seeing.
    """
    pose = dict(_render(70.0, 90.0, 1.2))
    for n in (KP.L_SHOULDER, KP.L_ELBOW, KP.L_WRIST, KP.L_HIP):
        pose[n] = Keypoint(pose[n].x, pose[n].y, 0.65)
    m = compute_arm_metrics(pose, strict=True)
    assert m.l_confidence == CONF_UNUSABLE
    assert m.r_elbow_angle_deg is not None


def test_both_sides_rejected_reports_why():
    pose = _occlude(_render(70.0, 90.0, 1.2), KP.L_SHOULDER, KP.L_HIP,
                    KP.R_SHOULDER, KP.R_HIP)
    m = compute_arm_metrics(pose, strict=True)
    assert not m.valid
    assert "tracked" in m.reason


# --------------------------------------------- B: per-metric confidence --

def test_confidence_is_unknown_without_a_view_estimate():
    m = compute_arm_metrics(_render(70.0, 90.0, 1.2))
    assert m.l_confidence == CONF_UNKNOWN
    assert m.view_quality == "unknown"


def test_uncalibrated_session_still_counts_reps():
    """The regression that produced a 67-second session with ZERO reps.

    An uncalibrated view reports quality "unknown". That must NOT be treated as
    "unusable": the rep counter is gated on `usable()`, so conflating the two handed
    it None for both sides on every frame and nothing could ever be counted --
    strictly worse than before any grading existed.
    """
    pose = _render(70.0, 90.0, 1.2)
    v = estimate(pose, None)                      # no calibration
    assert v.quality is ViewQuality.UNKNOWN
    m = compute_arm_metrics(pose, view=v)
    assert m.r_confidence == CONF_UNKNOWN
    assert m.usable("right"), "uncalibrated must fall back to permissive, not block"
    assert m.usable("left")
    assert m.r_elbow_angle_deg is not None


def test_only_unusable_blocks_the_decision_engine():
    from vision.view_angle import ViewEstimate
    grades = {
        ViewQuality.GOOD: True,
        ViewQuality.MARGINAL: True,
        ViewQuality.UNKNOWN: True,       # can't judge != can't measure
        ViewQuality.POOR: False,         # genuinely unmeasurable without correction
    }
    for quality, expect in grades.items():
        m = compute_arm_metrics(_render(70.0, 90.0, 1.2),
                                view=ViewEstimate(80.0, quality))
        assert m.usable("right") is expect, f"{quality} should be usable={expect}"


def test_calibration_tolerates_realistic_landmark_jitter():
    """Tuned against noiseless synthetic poses, the spread limit was unachievable.

    A real still subject jitters a few degrees on the torso axis, and the original
    max()-over-20-frames rule was decided by the single worst frame. This asserts a
    pose held with plausible noise, including one bad frame, still calibrates.
    """
    import random
    random.seed(4)
    cal = SetupCalibration()
    for i in range(cal.cfg.min_samples + 10):
        roll = random.gauss(0.0, 2.0)
        if i == 5:
            roll = 14.0                  # one bad frame: a landmark pop
        cal.observe(_roll(_render(180.0, 0.0, 1.2, arms_down=True), roll))
    assert cal.calibrated, f"refused a realistically-held pose: {cal.diagnosis()}"


def test_calibration_still_rejects_real_movement():
    """Loosening the tolerance must not let a moving subject calibrate."""
    cal = SetupCalibration()
    for i in range(60):
        cal.observe(_roll(_render(180.0, 0.0, 1.2, arms_down=True), i * 1.5))
    assert not cal.calibrated


def test_stalled_calibration_is_detectable_and_explained():
    """So the app can run uncalibrated rather than silently logging nothing."""
    cal = SetupCalibration()
    assert not cal.stalled
    for _ in range(cal.cfg.stall_frames + 1):
        cal.observe(_render(170.0, 90.0, 1.2, arms_down=True))   # side-on
    assert cal.stalled
    assert cal.diagnosis()
    assert "FACE" in cal.diagnosis()


def _roll(pose: dict, deg: float) -> dict:
    """Rotate a pose about the image centre -- camera roll."""
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return {k: Keypoint(0.5 + (v.x - 0.5) * c - (v.y - 0.5) * s,
                        0.5 + (v.x - 0.5) * s + (v.y - 0.5) * c,
                        v.confidence)
            for k, v in pose.items()}


def test_good_view_reports_ok_confidence():
    cal = _calibrate(1.2, "mid")
    pose = _render(70.0, 90.0, 1.2)
    m = compute_arm_metrics(pose, body=cal.body,
                            view=estimate(pose, cal.body),
                            tracker=SegmentTracker())
    assert m.r_confidence == CONF_OK
    assert m.view_quality == "good"


def test_poor_view_is_never_reported_as_ok():
    cal = _calibrate(1.2, "mid")
    pose = _render(70.0, 0.0, 1.2)
    m = compute_arm_metrics(pose, body=cal.body,
                            view=estimate(pose, cal.body),
                            tracker=SegmentTracker())
    assert m.view_quality == "poor"
    assert m.r_confidence != CONF_OK, "a front-on camera must never read as ok"


def test_poor_view_without_calibration_is_unusable():
    """No reference means no correction, so nothing is salvageable."""
    from vision.view_angle import ViewEstimate
    poor = ViewEstimate(10.0, ViewQuality.POOR)
    m = compute_arm_metrics(_render(70.0, 0.0, 1.2), view=poor)
    assert m.r_confidence == CONF_UNUSABLE
    assert not m.usable("right")


def test_usable_helper_matches_the_grades():
    from vision.view_angle import ViewEstimate
    for quality, expect in ((ViewQuality.GOOD, True), (ViewQuality.MARGINAL, True),
                            (ViewQuality.POOR, False)):
        m = compute_arm_metrics(_render(70.0, 90.0, 1.2),
                                view=ViewEstimate(80.0, quality))
        assert m.usable("right") is expect


# ------------------------------------------- D: foreshortening recovery --

@pytest.mark.parametrize("place,cam_h", [("below", 0.1), ("mid", 1.2)])
def test_recovery_rescues_a_front_on_camera(place, cam_h):
    """The headline: a camera in front of the athlete becomes usable."""
    cal = _calibrate(cam_h, place)
    tracker = SegmentTracker()
    errs_2d, errs_d = [], []
    for truth in range(40, 175, 10):
        pose = _render(float(truth), 0.0, cam_h)
        raw = compute_arm_metrics(pose, strict=False)
        fixed = compute_arm_metrics(pose, body=cal.body,
                                    view=estimate(pose, cal.body),
                                    tracker=tracker)
        errs_2d.append(abs(raw.r_elbow_angle_deg - truth))
        errs_d.append(abs(fixed.r_elbow_angle_deg - truth))
    mean_2d, mean_d = statistics.mean(errs_2d), statistics.mean(errs_d)
    assert mean_2d > 25.0, f"precondition: 2D should be badly wrong ({mean_2d:.0f})"
    assert mean_d < 12.0, f"recovery should bring it under 12 deg, got {mean_d:.0f}"
    assert mean_d < mean_2d / 2.0


def test_recovery_does_not_disturb_a_good_side_on_view():
    """When the projection is already right, the correction must stand down."""
    cal = _calibrate(1.2, "mid")
    tracker = SegmentTracker()
    for truth in (60.0, 90.0, 140.0):
        pose = _render(truth, 90.0, 1.2)
        fixed = compute_arm_metrics(pose, body=cal.body,
                                    view=estimate(pose, cal.body),
                                    tracker=tracker)
        assert abs(fixed.r_elbow_angle_deg - truth) < 6.0
        assert not fixed.r_corrected, "should be a no-op on a good view"


def test_recovery_needs_a_calibrated_reference():
    assert correct_elbow(_render(70.0, 0.0, 1.2), "right", None) is None


def test_recovery_flags_when_it_changed_the_number():
    cal = _calibrate(1.2, "mid")
    pose = _render(70.0, 0.0, 1.2)
    m = compute_arm_metrics(pose, body=cal.body, view=estimate(pose, cal.body),
                            tracker=SegmentTracker())
    assert m.r_corrected, "a rescued angle must say so"


def test_correction_reports_both_inputs_for_auditing():
    cal = _calibrate(1.2, "mid")
    pose = _render(70.0, 0.0, 1.2)
    c = correct_elbow(pose, "right", cal.body, SegmentTracker(), view_weight=1.0)
    assert c is not None
    assert c.projected != pytest.approx(c.value, abs=1.0)
    assert c.recovered is not None
    assert 0.0 < c.weight <= 1.0
    assert abs(c.delta) > 1.0


def test_impossible_angles_stop_being_produced():
    """The concrete regression: session history is full of 0-15 deg elbow minima
    where a real full curl bottoms out near 35-40."""
    cal = _calibrate(0.1, "below")
    tracker = SegmentTracker()
    worst = 999.0
    for truth in range(40, 175, 10):
        pose = _render(float(truth), 0.0, 0.1)
        m = compute_arm_metrics(pose, body=cal.body,
                                view=estimate(pose, cal.body), tracker=tracker)
        worst = min(worst, m.r_elbow_angle_deg)
    assert worst > 25.0, (
        f"minimum reported elbow angle {worst:.1f} deg is anatomically impossible")

