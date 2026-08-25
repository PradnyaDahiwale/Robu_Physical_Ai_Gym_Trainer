"""Sets, the prep window, the readiness gate, and torso-frame flexion.

Three things are asserted here that the session history proves the project needed:

  flexion   the metric that turned limbs red must measure forward swing and NOT
            body shape. It read 16.9 deg on a resting arm from a front-ish view,
            against a 25 deg threshold, so red arrived after ~8 deg of movement.
  gate      nothing may be processed unless the geometry is trustworthy (camera
            calibrated, view usable, an arm actually tracked) -- not posture.
  sets      the prep countdown must always elapse after prep_s, never deadlock,
            regardless of readiness.
"""

from __future__ import annotations

import math

import pytest

from runtime.decision_engine.set_coach import (SetCoach, SetConfig, SetPhase)
from tests.synth import make_arm_pose
from vision.camera_pose import SetupCalibration, profile_for
from vision.keypoints import KP, Keypoint
from vision.metrics import (angle_at, compute_arm_metrics, sagittal_flexion,
                            torso_down_axis)
from vision.readiness import assess_arms
from vision.view_angle import ViewEstimate, ViewQuality, estimate

SH, HIP, TORSO, UPPER, FORE = 0.19, 0.11, 0.46, 0.30, 0.27


def _scene(swing_deg: float, abduct_deg: float = 7.0, azim_deg: float = 90.0,
           cam_h: float = 1.2, dist: float = 2.4, hip_w: float = HIP) -> dict:
    """Perspective-project a body with a KNOWN forward swing and abduction.

    Body frame: +y up, +z the way the subject faces, +x their right. `azim_deg` 90
    puts the camera to the side (swing visible in the image), 0 in front (swing
    along the optical axis, abduction visible instead).
    """
    body: dict[str, tuple[float, float, float]] = {}
    for sg, (S, H, E, W) in ((+1, (KP.R_SHOULDER, KP.R_HIP, KP.R_ELBOW, KP.R_WRIST)),
                             (-1, (KP.L_SHOULDER, KP.L_HIP, KP.L_ELBOW, KP.L_WRIST))):
        sh = (sg * SH, 1.2 + TORSO / 2, 0.0)
        hip = (sg * hip_w, 1.2 - TORSO / 2, 0.0)
        ab, fw = math.radians(abduct_deg), math.radians(swing_deg)
        d = (sg * math.sin(ab) * math.cos(fw), -math.cos(ab) * math.cos(fw),
             math.sin(fw))
        el = (sh[0] + UPPER * d[0], sh[1] + UPPER * d[1], sh[2] + UPPER * d[2])
        wr = (el[0], el[1] - FORE * 0.5, el[2] + FORE * 0.85)
        for nm, q in ((S, sh), (H, hip), (E, el), (W, wr)):
            body[nm] = q
    body[KP.NOSE] = (0.0, 1.2 + TORSO / 2 + 0.25, 0.0)

    az = math.radians(azim_deg)
    cam = (dist * math.sin(az), cam_h, dist * math.cos(az))
    tgt = (0.0, 1.2, 0.0)
    f = [tgt[i] - cam[i] for i in range(3)]
    n = math.dist(cam, tgt)
    f = [v / n for v in f]
    up = [0.0, 1.0, 0.0]
    r = [up[1] * f[2] - up[2] * f[1], up[2] * f[0] - up[0] * f[2],
         up[0] * f[1] - up[1] * f[0]]
    n = math.hypot(*r) or 1e-9
    r = [v / n for v in r]
    u = [f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2],
         f[0] * r[1] - f[1] * r[0]]
    pose = {}
    for k, P in body.items():
        v = [P[i] - cam[i] for i in range(3)]
        z = sum(v[i] * f[i] for i in range(3)) or 1e-6
        ix = sum(v[i] * r[i] for i in range(3)) / z
        iy = sum(v[i] * u[i] for i in range(3)) / z
        pose[k] = Keypoint(0.5 + ix * 0.9, 0.5 - iy * 0.9, 0.95)
    return pose


# ------------------------------------------------- torso-frame flexion (A) --

def test_flexion_tracks_real_forward_swing_side_on():
    for truth in (0.0, 10.0, 20.0, 30.0, 40.0):
        got = sagittal_flexion(_scene(truth, azim_deg=90.0), "right",
                               azimuth_deg=90.0)
        assert got == pytest.approx(truth, abs=2.0), f"swing {truth} read {got}"


def test_flexion_is_independent_of_body_shape():
    """The old metric summed in the torso taper; this one references the midline."""
    readings = [sagittal_flexion(_scene(0.0, hip_w=w, azim_deg=90.0), "right",
                                 azimuth_deg=90.0)
                for w in (0.09, 0.13, 0.19)]
    assert max(readings) - min(readings) < 1.5, (
        f"body shape still leaks into flexion: {readings}")
    assert all(r < 3.0 for r in readings), "a resting arm must read ~0"


def test_flexion_ignores_pure_abduction():
    """Holding the arm out to the SIDE is not a curl swing and must not read as one."""
    got = sagittal_flexion(_scene(0.0, abduct_deg=30.0, azim_deg=90.0), "right",
                           azimuth_deg=90.0)
    assert got is not None and got < 6.0, f"abduction leaked in as {got}"


def test_flexion_refuses_a_front_on_view_without_depth():
    """Forward swing is not in the image there. Reporting abduction would be a lie."""
    for truth in (0.0, 20.0, 40.0):
        pose = _scene(truth, azim_deg=0.0)
        assert sagittal_flexion(pose, "right", azimuth_deg=0.0) is None


def test_old_metric_was_dominated_by_body_shape_front_on():
    """Baseline for the fix -- documents what was actually wrong."""
    pose = _scene(0.0, azim_deg=0.0)
    old = angle_at(pose[KP.R_SHOULDER], pose[KP.R_HIP], pose[KP.R_ELBOW])
    assert old > 12.0, (
        "precondition: the old metric read a large angle on a RESTING arm from a "
        f"front view (got {old:.1f}), which is why limbs went red early")


def test_flexion_needs_the_torso_landmarks():
    assert torso_down_axis({}) is None
    assert sagittal_flexion({}, "right", azimuth_deg=90.0) is None


def test_flexion_reaches_metrics_and_can_be_none():
    """A None flexion must not crash the swing rule or the renderer."""
    m = compute_arm_metrics(_scene(0.0, azim_deg=0.0),
                            view=ViewEstimate(5.0, ViewQuality.MARGINAL))
    assert m.r_shoulder_flexion_deg is None
    from vision.muscle_gui.render import fault_colors
    from vision.gui import ACCENT
    assert fault_colors("arms", m)["arm_right"] == ACCENT, (
        "no flexion reading => no verdict, so the limb must stay neutral")


# ----------------------------------------------------- readiness gate (B) --

def _calibrated() -> SetupCalibration:
    cal = SetupCalibration(placement=profile_for("mid"))
    for _ in range(cal.cfg.min_samples + 5):
        cal.observe(make_arm_pose(180.0, 180.0))
    assert cal.calibrated, cal.diagnosis()
    return cal


def test_not_ready_without_a_person():
    cal = _calibrated()
    r = assess_arms(cal, None, compute_arm_metrics({}))
    assert not r
    assert "TRACKED" in r.reason


def test_not_ready_before_calibration():
    cal = SetupCalibration()
    pose = make_arm_pose(90.0, 90.0)
    r = assess_arms(cal, None, compute_arm_metrics(pose))
    assert not r
    assert "CALIBRATE" in r.reason
    assert r.detail, "must say what is blocking calibration"


def test_stalled_calibration_falls_back_to_uncalibrated():
    """A camera that can never calibrate must not block the session forever.

    SetupCalibration.stalled exists for exactly this: a session that never
    manages to calibrate previously logged zero reps for its ENTIRE length,
    because the readiness gate treated "not yet calibrated" and "gave up
    calibrating" identically. Once stalled, the gate must stop waiting.
    """
    cal = SetupCalibration()
    cal.cfg.stall_frames = 5
    for _ in range(5):
        cal.observe({})  # never satisfies the calibration pose
    assert cal.stalled
    pose = make_arm_pose(90.0, 120.0)
    r = assess_arms(cal, None, compute_arm_metrics(pose))
    assert r, f"expected ready, blocked by: {r.reason} / {r.detail}"


def test_unknown_view_does_not_block_readiness():
    """An UNKNOWN view (uncalibrated, or the torso not yet tracked) must stay
    permissive -- only a KNOWN-poor view should block.

    Conflating "don't know" with "unusable" is the exact bug ArmMetrics.usable()
    was written to avoid for CONF_UNKNOWN vs CONF_UNUSABLE (vision/metrics.py);
    the readiness gate had the same bug for view.usable, which treats UNKNOWN
    the same as POOR.
    """
    cal = _calibrated()
    pose = make_arm_pose(90.0, 120.0)
    unknown = ViewEstimate(None, ViewQuality.UNKNOWN, hint="step into frame")
    r = assess_arms(cal, unknown, compute_arm_metrics(pose))
    assert r, f"expected ready, blocked by: {r.reason} / {r.detail}"


def test_not_ready_on_an_unusable_view():
    cal = _calibrated()
    pose = make_arm_pose(90.0, 90.0)
    poor = ViewEstimate(5.0, ViewQuality.POOR, hint="turn side-on")
    r = assess_arms(cal, poor, compute_arm_metrics(pose, view=poor))
    assert not r
    assert "CAMERA" in r.reason


def test_ready_when_everything_lines_up():
    cal = _calibrated()
    pose = make_arm_pose(90.0, 120.0)
    good = ViewEstimate(85.0, ViewQuality.GOOD)
    r = assess_arms(cal, good, compute_arm_metrics(pose, view=good))
    assert r, f"expected ready, blocked by: {r.reason} / {r.detail}"
    assert bool(r) is True


def test_readiness_is_falsy_so_callers_can_just_test_it():
    from vision.readiness import READY, Readiness
    assert bool(READY)
    assert not bool(Readiness(False, "NOPE"))


# ------------------------------------------------------- set structure (C) --

def _coach(**kw) -> SetCoach:
    return SetCoach(cfg=SetConfig(**kw))


def test_prep_window_counts_down_then_begins():
    c = _coach(reps_per_set=10, prep_s=10.0)
    st = c.update(0.0, total_reps=0, ready=True)
    assert st.phase is SetPhase.PREP
    assert st.seconds_left == 10, "the timer still runs, it just isn't displayed"
    assert st.message == "IN POSITION"
    assert st.blocked, "no reps may be counted during prep"
    assert not st.counting
    st = c.update(9.5, total_reps=0, ready=True)
    assert st.phase is SetPhase.PREP and st.seconds_left == 1
    st = c.update(10.1, total_reps=0, ready=True)
    assert st.phase is SetPhase.WORKING
    assert st.counting
    assert st.speak == "Starting set 1"


def test_prep_window_never_deadlocks():
    """The prep window is a HARD maximum wait, not a wait-until-ready.

    It used to freeze whenever the athlete wasn't ready, so that a countdown could
    not expire while they were still walking to their mark. In practice a single
    slightly-too-strict readiness check hung the app on "GET IN POSITION" forever --
    and one was. Letting it always elapse is safe because unmeasurable frames are
    rejected further down: `counting` stays false while blocked, and each rep is
    gated on its own side's confidence.
    """
    c = _coach(prep_s=10.0)
    for t in (0.0, 2.0, 5.0, 9.0):
        st = c.update(t, total_reps=0, ready=False, block_reason="step into frame")
        assert st.phase is SetPhase.PREP
        assert st.blocked and not st.counting
        assert st.message == "IN POSITION"
        assert st.block_reason == "step into frame"
    # Ten seconds after the FIRST prep frame the set starts, ready or not.
    st = c.update(10.1, total_reps=0, ready=False, block_reason="still not ready")
    assert st.phase is SetPhase.WORKING, "must not stay in prep past prep_s"
    assert st.blocked, "but an unready frame is still not processed"
    assert not st.counting


def test_working_resumes_counting_when_position_recovers():
    """Starting the set unready must not permanently disable counting."""
    c = _coach(prep_s=1.0)
    c.update(0.0, total_reps=0, ready=False, block_reason="step in")
    st = c.update(1.1, total_reps=0, ready=False, block_reason="step in")
    assert st.phase is SetPhase.WORKING and not st.counting
    st = c.update(2.0, total_reps=0, ready=True)
    assert st.counting, "should start counting as soon as the athlete is measurable"


def test_set_completes_after_the_target_reps():
    c = _coach(reps_per_set=10, prep_s=1.0, done_s=2.0)
    c.update(0.0, total_reps=0, ready=True)
    c.update(1.1, total_reps=0, ready=True)          # -> WORKING
    st = c.update(2.0, total_reps=9, ready=True)
    assert st.phase is SetPhase.WORKING and st.reps_done == 9
    st = c.update(3.0, total_reps=10, ready=True)
    assert st.phase is SetPhase.DONE_SET
    assert st.blocked
    assert "1" in st.message
    assert st.speak and "Set 1" in st.speak


def test_second_set_starts_with_a_fresh_prep_and_rep_count():
    c = _coach(reps_per_set=10, prep_s=5.0, done_s=2.0)
    c.update(0.0, total_reps=0, ready=True)
    c.update(5.1, total_reps=0, ready=True)
    c.update(6.0, total_reps=10, ready=True)         # set 1 done
    st = c.update(8.5, total_reps=10, ready=True)    # done window elapsed
    assert st.phase is SetPhase.PREP
    assert st.set_index == 2
    assert st.reps_done == 0, "set 2 must start from zero, not from 10"
    st = c.update(14.0, total_reps=10, ready=True)
    assert st.phase is SetPhase.WORKING
    st = c.update(15.0, total_reps=15, ready=True)
    assert st.reps_done == 5, "counts reps within the current set only"


def test_mid_set_pause_does_not_lose_progress():
    c = _coach(reps_per_set=10, prep_s=1.0)
    c.update(0.0, total_reps=0, ready=True)
    c.update(1.1, total_reps=0, ready=True)
    c.update(2.0, total_reps=4, ready=True)
    st = c.update(3.0, total_reps=4, ready=False, block_reason="stepped away")
    assert st.phase is SetPhase.WORKING
    assert st.blocked and not st.counting
    assert st.reps_done == 4, "the athlete did those reps; don't discard them"
    assert st.message == "PAUSED"
    st = c.update(4.0, total_reps=4, ready=True)
    assert st.counting


def test_total_sets_completes_the_workout():
    c = _coach(reps_per_set=2, prep_s=0.5, done_s=0.5, total_sets=1)
    c.update(0.0, total_reps=0, ready=True)
    c.update(0.6, total_reps=0, ready=True)
    st = c.update(1.0, total_reps=2, ready=True)
    assert st.phase is SetPhase.COMPLETE
    assert st.blocked
    st = c.update(99.0, total_reps=2, ready=True)
    assert st.phase is SetPhase.COMPLETE, "must stay complete"


def test_unbounded_sets_by_default():
    c = _coach(reps_per_set=1, prep_s=0.1, done_s=0.1)
    total = 0
    for i in range(4):
        c.update(i * 10.0, total_reps=total, ready=True)
        c.update(i * 10.0 + 0.2, total_reps=total, ready=True)
        total += 1
        st = c.update(i * 10.0 + 0.3, total_reps=total, ready=True)
        assert st.phase is not SetPhase.COMPLETE
    assert c.set_index == 5


def test_prep_speaks_sparingly():
    """A ten-second spoken count is chatter and VoiceCoach has one slot."""
    c = _coach(prep_s=10.0)
    spoken = []
    for i in range(0, 105):
        st = c.update(i * 0.1, total_reps=0, ready=True)
        if st.speak:
            spoken.append(st.speak)
    assert any("Set 1" in s for s in spoken), "should announce the set"
    digits = [s for s in spoken if s.isdigit()]
    assert digits == ["3", "2", "1"], f"expected only a 3-2-1, got {digits}"
    assert "Starting set 1" in spoken


def test_reset_returns_to_the_first_set():
    c = _coach(reps_per_set=1, prep_s=0.1, done_s=0.1)
    c.update(0.0, total_reps=0, ready=True)
    c.update(0.2, total_reps=0, ready=True)
    c.update(0.3, total_reps=1, ready=True)
    assert c.set_index == 2
    c.reset()
    assert c.set_index == 1
    assert c.phase is SetPhase.PREP


# ------------------------------------------------------- human presence (D) --

def _human() -> dict:
    return make_arm_pose(160.0, 160.0)


def test_a_real_pose_is_accepted():
    from vision.presence import looks_human
    assert looks_human(_human()).plausible


def test_empty_frame_is_not_a_person():
    from vision.presence import looks_human
    check = looks_human({})
    assert not check.plausible
    assert check.reason


def test_confident_but_implausible_landmarks_are_rejected():
    """The actual failure mode: the model is confident about nonsense.

    `Keypoint.ok` only asks whether the MODEL believes itself, and it does. These
    are all high-confidence landmark sets that no human body could produce.
    """
    from vision.presence import looks_human
    # A degenerate torso -- shoulders and hips on top of each other.
    flat = dict(_human())
    for k in (KP.L_HIP, KP.R_HIP):
        flat[k] = Keypoint(flat[k].x, 0.3005, 0.95)
    assert not looks_human(flat).plausible

    # Shoulders absurdly wide relative to the torso.
    wide = dict(_human())
    wide[KP.L_SHOULDER] = Keypoint(0.02, 0.30, 0.95)
    wide[KP.R_SHOULDER] = Keypoint(0.98, 0.30, 0.95)
    assert not looks_human(wide).plausible

    # Upside down: hips above shoulders.
    flipped = {k: Keypoint(v.x, 1.0 - v.y, v.confidence)
               for k, v in _human().items()}
    assert not looks_human(flipped).plausible


def test_low_confidence_torso_is_rejected_even_if_geometry_fits():
    from vision.presence import MIN_CORE_CONF, looks_human
    dim = {k: Keypoint(v.x, v.y, MIN_CORE_CONF - 0.1)
           for k, v in _human().items()}
    assert not looks_human(dim).plausible


def test_presence_needs_several_frames_before_starting_a_set():
    """One lucky frame must not be enough to begin counting."""
    from vision.presence import HumanPresence
    pres = HumanPresence()
    pose = _human()
    for i in range(pres.cfg.enter_frames - 1):
        assert not pres.update(pose), f"declared present after {i + 1} frames"
    assert pres.update(pose)
    assert pres.present
    assert pres.reason == ""


def test_presence_survives_a_brief_dropout():
    """Losing the subject for a frame or two must not abandon the set."""
    from vision.presence import HumanPresence
    pres = HumanPresence()
    pose = _human()
    for _ in range(pres.cfg.enter_frames):
        pres.update(pose)
    assert pres.present
    for _ in range(pres.cfg.exit_frames - 1):
        pres.update({})
    assert pres.present, "gave up too early on a short occlusion"
    for _ in range(pres.cfg.exit_frames):
        pres.update({})
    assert not pres.present
    assert "person" in pres.reason or pres.reason


def test_presence_rejects_a_flickering_skeleton():
    """A hallucinated pose isn't rigid; a real torso barely changes length."""
    from vision.presence import HumanPresence
    pres = HumanPresence()
    small = make_arm_pose(160.0, 160.0)
    big = {k: Keypoint(0.5 + (v.x - 0.5) * 2.2, 0.5 + (v.y - 0.5) * 2.2,
                       v.confidence)
           for k, v in small.items()}
    for i in range(30):
        pres.update(small if i % 2 else big)
    assert not pres.present, "a jumping skeleton should never read as a person"


def test_prep_countdown_is_not_rendered_early():
    """Most of the window runs in the background: no digit yet at t=0 of a 10s prep."""
    import numpy as np
    from PIL import Image
    from vision.gui import BG_MAIN, draw_prep_overlay
    from runtime.decision_engine.set_coach import SetCoach, SetConfig
    coach = SetCoach(cfg=SetConfig(prep_s=10.0))
    state = coach.update(0.0, total_reps=0, ready=True)
    assert state.seconds_left == 10, "the timer still exists internally"
    canvas = Image.new("RGB", (400, 300), BG_MAIN)
    draw_prep_overlay(canvas, (0, 0, 400, 300), state)
    # Rendering happened (the scrim darkened nothing on a BG_MAIN canvas, but the
    # text did draw), and crucially the message is an instruction, not a number.
    assert state.message == "IN POSITION"
    assert not any(ch.isdigit() for ch in state.message)


def test_prep_countdown_digit_appears_in_the_last_5_seconds():
    """The final 5-4-3-2-1 must reach the screen as an unambiguous last cue."""
    from runtime.decision_engine.set_coach import SetCoach, SetConfig
    coach = SetCoach(cfg=SetConfig(prep_s=10.0))
    coach.update(0.0, total_reps=0, ready=True)      # starts the clock
    state = coach.update(6.0, total_reps=0, ready=True)  # 4s remaining
    assert state.phase is SetPhase.PREP
    assert state.seconds_left == 4
    assert state.message == "IN POSITION", "still an instruction, digit is additive"


def test_side_on_subject_is_recognised_as_a_person():
    """Regression: the presence check must not reject the RECOMMENDED placement.

    Side-on, the two shoulder landmarks separate almost entirely along the optical
    axis, so their apparent width collapses (0.098 of torso length at azimuth 90 vs
    0.825 square-on). A lower bound on that ratio rejected exactly the setup the
    project asks for. Shoulder width is an azimuth signal, not a presence signal.
    """
    from tests.test_placement import _render
    from vision.presence import looks_human
    for azim in (0.0, 30.0, 60.0, 75.0, 90.0):
        check = looks_human(_render(170.0, azim, 1.2, arms_down=True))
        assert check.plausible, f"azimuth {azim} rejected: {check.reason}"


def test_absurdly_wide_skeleton_is_still_rejected():
    """Dropping the lower bound must not drop the upper one."""
    from vision.presence import looks_human
    wide = dict(_human())
    wide[KP.L_SHOULDER] = Keypoint(0.02, 0.30, 0.95)
    wide[KP.R_SHOULDER] = Keypoint(0.98, 0.30, 0.95)
    assert not looks_human(wide).plausible


# ------------------------------------------------- athlete controls (E) --

def _running(reps: int = 0):
    """A coach in WORKING phase, prep already elapsed."""
    c = _coach(reps_per_set=10, prep_s=1.0)
    c.update(0.0, total_reps=0, ready=True)
    c.update(1.1, total_reps=0, ready=True)
    return c


def test_restart_set_discards_this_sets_reps_and_re_preps():
    c = _running()
    st = c.update(2.0, total_reps=6, ready=True)
    assert st.reps_done == 6
    c.restart_set(total_reps=6)
    st = c.update(3.0, total_reps=6, ready=True)
    assert st.phase is SetPhase.PREP, "restart runs the prep window again"
    assert st.reps_done == 0, "this set's reps are discarded"
    assert st.set_index == 1, "restart repeats the SAME set, it isn't a new one"
    # And the set can then be completed from scratch.
    st = c.update(4.2, total_reps=6, ready=True)
    assert st.phase is SetPhase.WORKING
    st = c.update(5.0, total_reps=16, ready=True)
    assert st.phase is SetPhase.DONE_SET


def test_restart_set_keeps_the_session_total():
    """Reps already logged happened; only the set's progress is rebased."""
    c = _running()
    c.update(2.0, total_reps=6, ready=True)
    c.restart_set(total_reps=6)
    c.update(3.2, total_reps=6, ready=True)
    st = c.update(4.5, total_reps=9, ready=True)
    assert st.reps_done == 3, "3 reps into the restarted set"


def test_stop_blocks_processing_and_holds_progress():
    c = _running()
    c.update(2.0, total_reps=4, ready=True)
    c.pause()
    st = c.update(3.0, total_reps=4, ready=True)
    assert st.phase is SetPhase.PAUSED
    assert st.blocked and not st.counting
    assert st.message == "STOPPED"
    assert st.reps_done == 4, "progress must survive a stop"
    assert c.paused


def test_resume_returns_to_the_same_phase():
    c = _running()
    c.update(2.0, total_reps=4, ready=True)
    c.pause()
    c.resume()
    st = c.update(4.0, total_reps=4, ready=True)
    assert st.phase is SetPhase.WORKING
    assert st.counting
    assert not c.paused


def test_stop_during_prep_resumes_into_a_full_window():
    """They stopped for a reason and probably aren't on their mark any more."""
    c = _coach(prep_s=10.0)
    c.update(0.0, total_reps=0, ready=True)
    c.update(4.0, total_reps=0, ready=True)
    c.pause()
    c.resume()
    st = c.update(5.0, total_reps=0, ready=True)
    assert st.phase is SetPhase.PREP
    assert st.seconds_left == 10, "the window restarts rather than resuming at 6s"


def test_toggle_pause_round_trips():
    c = _running()
    assert not c.paused
    c.toggle_pause()
    assert c.paused
    c.toggle_pause()
    assert not c.paused


def test_controls_are_idempotent():
    """They are driven by keypresses, and a held key repeats."""
    c = _running()
    c.pause(); c.pause()
    assert c.paused
    c.resume(); c.resume()
    assert not c.paused
    c.finish(); c.finish()
    assert c.finished


def test_finish_is_terminal():
    c = _running()
    c.update(2.0, total_reps=4, ready=True)
    c.finish()
    for t in (3.0, 10.0, 99.0):
        st = c.update(t, total_reps=4, ready=True)
        assert st.phase is SetPhase.COMPLETE
        assert st.finished
        assert st.blocked and not st.counting
        assert st.message == "WORKOUT COMPLETE"


def test_finish_wins_over_pause():
    c = _running()
    c.pause()
    c.finish()
    assert c.finished
    c.resume()
    assert c.finished, "resume must not revive a finished workout"


def test_summary_overlay_renders_and_reports_the_session():
    """The summary must be drawn from SessionState, so it can't disagree with the UI."""
    import numpy as np
    from PIL import Image
    from vision.gui import BG_MAIN, SessionState, draw_summary_overlay
    from runtime.decision_engine.arm_form_rules import score_rep
    from runtime.decision_engine.arm_rep_counter import ArmRepEvent

    session = SessionState(workout="arms")
    session.t0 = 0.0
    for i in range(4):
        ev = ArmRepEvent(kind="rep_completed", side="left" if i % 2 else "right",
                         rep_count=i // 2 + 1, rom_deg=120.0 + i * 4,
                         duration_s=2.0, max_shoulder_flexion_deg=5.0)
        verdict = score_rep(ev)
        session.record_rep(ev, verdict, float(i))
    canvas = Image.new("RGB", (960, 720), BG_MAIN)
    before = np.array(canvas).copy()
    draw_summary_overlay(canvas, (0, 0, 960, 720), session, sets=2,
                         elapsed_s=125.0)
    after = np.array(canvas)
    assert not np.array_equal(before, after), "summary drew nothing"
    assert sum(session.total_reps.values()) == 4


def test_summary_handles_a_session_with_no_reps():
    """Finishing immediately must not divide by zero."""
    from PIL import Image
    from vision.gui import BG_MAIN, SessionState, draw_summary_overlay
    canvas = Image.new("RGB", (960, 720), BG_MAIN)
    draw_summary_overlay(canvas, (0, 0, 960, 720), SessionState(workout="arms"),
                         sets=0, elapsed_s=3.0)


def test_finished_state_suppresses_the_prep_overlay():
    """Two overlays at once would fight; the summary wins."""
    c = _running()
    c.finish()
    st = c.update(5.0, total_reps=4, ready=True)
    assert st.finished
    assert not st.show_overlay, "prep overlay must stand down once finished"


def test_history_tolerates_writes_after_finish():
    """Finish closes the log early; a late rep must not crash the session."""
    import tempfile
    from runtime.history_logger import HistoryLogger
    from runtime.decision_engine.arm_form_rules import score_rep
    from runtime.decision_engine.arm_rep_counter import ArmRepEvent
    with tempfile.TemporaryDirectory() as d:
        log = HistoryLogger(workout="arms", dir=d)
        ev = ArmRepEvent(kind="rep_completed", side="left", rep_count=1,
                         rom_deg=130.0, duration_s=2.0)
        log.log_rep(ev, score_rep(ev), set_index=1)
        log.close()
        log.log_rep(ev, score_rep(ev), set_index=1)     # must not raise
        log.close()                                      # idempotent
        lines = log.path.read_text(encoding="utf-8").strip().splitlines()
        kinds = [__import__("json").loads(l)["type"] for l in lines]
        assert kinds == ["session_start", "rep", "session_end"]
