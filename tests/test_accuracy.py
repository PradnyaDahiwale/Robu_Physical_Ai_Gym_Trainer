"""Accuracy: temporal filtering, the gravity reference, and the virtual IMU.

Covers the changes that improved measurement quality WITHOUT changing what the
angles mean, and is written to FAIL if any of them silently regresses:

  filtering   landmark jitter must not reach the rep counter or the UI raw.
  gravity     a tilted or floor-standing camera must not fake a trunk lean.
  virtual IMU derived samples must be usable but must never masquerade as an
              independent measurement.

Angles themselves are 2D projections, deliberately (ADR-0013): a metric-3D version
was built and reverted because the decision-engine thresholds are calibrated
against the projected values.
"""

from __future__ import annotations

import math
import random
import statistics

import pytest

from runtime.fusion import Fuser
from runtime.fusion.angle_filter import (AngleFilterConfig, AngleTracker,
                                         MetricsFilter)
from runtime.sensor_manager import VirtualImuManager
from runtime.sensor_manager.glove_packet import GlovePacket
from runtime.sensor_manager.virtual_imu import derive_accel_g, derive_gyro_dps
from tests.synth import make_arm_pose
from vision.keypoints import KP, Keypoint
from vision.metrics import (ArmMetrics, compute_arm_metrics,
                            forearm_angle_from_vertical)

DT = 1.0 / 30.0


# ------------------------------------------------------------- 2D geometry --

def test_2d_metrics_are_computed_from_the_projection():
    m = compute_arm_metrics(make_arm_pose(95.0, 120.0))
    assert m.valid
    assert m.l_elbow_angle_deg == pytest.approx(95.0, abs=0.5)
    assert m.r_elbow_angle_deg == pytest.approx(120.0, abs=0.5)


def test_keypoints_carry_no_depth():
    """2D only, on purpose -- ADR-0013. Guards against depth creeping back in
    without the decision-engine thresholds being re-tuned for it."""
    kp = Keypoint(0.5, 0.5, 0.9)
    assert not hasattr(kp, "wx")
    pose = make_arm_pose(90.0, 90.0)
    assert all(not hasattr(v, "wz") for v in pose.values())


def test_forearm_angle_from_vertical_spans_a_curl_monotonically():
    """The virtual IMU differentiates this, so it must not wrap or fold."""
    angles = [forearm_angle_from_vertical(make_arm_pose(deg, deg), "right")
              for deg in range(170, 40, -10)]
    assert all(a is not None for a in angles)
    assert angles == sorted(angles, reverse=True) or angles == sorted(angles), (
        "must be monotonic through a curl -- a fold would make the derived "
        "angular rate reverse sign mid-rep")


def test_forearm_angle_is_none_when_untracked():
    assert forearm_angle_from_vertical({}, "left") is None


# ---------------------------------------------------------------- filtering --

def _noisy(tracker, truth_fn, n, sigma=3.0, seed=0):
    random.seed(seed)
    out = []
    for i in range(n):
        t = i * DT
        truth = truth_fn(t)
        r = tracker.update(t, truth + random.gauss(0.0, sigma))
        out.append((t, truth, r))
    return out


def test_filter_reduces_jitter_on_a_still_joint():
    rows = _noisy(AngleTracker(), lambda t: 90.0, 400, seed=1)
    raw_sigma = 3.0
    filtered = [r.value for _t, _tr, r in rows[80:]]
    assert statistics.pstdev(filtered) < raw_sigma * 0.75, (
        "filtering must visibly cut jitter, not just pass it through")


def test_filter_tracks_a_moving_joint_without_lagging():
    """The reason for two states: an EMA this smooth would trail badly."""
    def curl(t):
        return max(40.0, 170.0 - 162.5 * min(1.0, t / 0.8))
    rows = _noisy(AngleTracker(), curl, 60, seed=2)
    mid = [abs(r.value - truth) for t, truth, r in rows if 0.3 < t < 0.75]
    assert statistics.mean(mid) < 4.0, "mid-rep tracking error too large"


def test_filter_beats_an_ema_at_matched_smoothing():
    """Documents WHY this isn't a one-line exponential average."""
    def curl(t):
        return max(40.0, 170.0 - 162.5 * min(1.0, t / 0.8))
    rows = _noisy(AngleTracker(), curl, 60, seed=3)
    kalman = statistics.mean(abs(r.value - truth)
                             for t, truth, r in rows if 0.3 < t < 0.75)
    random.seed(3)
    ema, errs = None, []
    for i in range(60):
        t = i * DT
        z = curl(t) + random.gauss(0.0, 3.0)
        ema = z if ema is None else 0.35 * z + 0.65 * ema
        if 0.3 < t < 0.75:
            errs.append(abs(ema - curl(t)))
    assert kalman < statistics.mean(errs) / 2.0


def test_filter_coasts_briefly_then_gives_up():
    tr = AngleTracker(cfg=AngleFilterConfig(max_coast_s=0.30))
    for i in range(40):
        tr.update(i * DT, 90.0)
    coasted = tr.update(40 * DT, None)
    assert coasted.ok and coasted.stale, "a brief dropout must hold the value"
    assert coasted.value == pytest.approx(90.0, abs=2.0)
    last = None
    for k in range(1, 20):
        last = tr.update((40 + k) * DT, None)
    assert last is not None and not last.ok, (
        "coasting past the limit must return None, not an ever-drifting guess")


def test_filter_reseeds_after_a_long_gap():
    """A pause must not integrate velocity across it."""
    tr = AngleTracker()
    for i in range(30):
        tr.update(i * DT, 40.0)
    resumed = tr.update(30 * DT + 5.0, 150.0)
    assert resumed.value == pytest.approx(150.0, abs=0.1)
    assert resumed.velocity == pytest.approx(0.0, abs=1e-6)


def test_rate_observation_is_accepted_from_an_independent_sensor():
    """The channel exists for a real gyro; it must actually influence the state."""
    a = AngleTracker()
    b = AngleTracker()
    for i in range(20):
        a.update(i * DT, 90.0)
        b.update(i * DT, 90.0, rate=120.0)
    assert b.update(20 * DT, 90.0, rate=120.0).velocity > \
        a.update(20 * DT, 90.0).velocity


def test_metrics_filter_returns_a_copy_and_keeps_rounding():
    mf = MetricsFilter()
    raw = ArmMetrics(l_elbow_angle_deg=90.0, r_elbow_angle_deg=120.0,
                     valid=True, reason="ok")
    out = mf.update(0.0, raw, "arms")
    assert out.metrics is not raw, "must not mutate the caller's metrics"
    assert raw.l_elbow_angle_deg == 90.0
    assert out.metrics.l_elbow_angle_deg == round(
        out.metrics.l_elbow_angle_deg, 2)


def test_metrics_filter_marks_coasted_frames_valid_with_a_reason():
    """Bridging a dropout is pointless if consumers then discard the frame."""
    mf = MetricsFilter()
    good = ArmMetrics(l_elbow_angle_deg=90.0, valid=True, reason="ok")
    for i in range(20):
        mf.update(i * DT, good, "arms")
    gone = ArmMetrics(valid=False, reason="no side has confident shoulder")
    out = mf.update(20 * DT, gone, "arms")
    assert out.metrics.l_elbow_angle_deg is not None
    assert out.metrics.valid, "a coasted value must be usable downstream"
    assert "coasted" in out.metrics.reason, "and must say that it was coasted"
    assert "l_elbow_angle_deg" in out.stale_channels()


def test_metrics_filter_leaves_wrapping_and_advisory_channels_alone():
    """Rotation wraps at +/-180 and valgus is advisory: neither may be smoothed."""
    mf = MetricsFilter()
    raw = ArmMetrics(l_elbow_angle_deg=90.0, l_forearm_rotation_deg=179.0,
                     valid=True)
    out = mf.update(0.0, raw, "arms")
    assert out.metrics.l_forearm_rotation_deg == 179.0
    assert "l_forearm_rotation_deg" not in out.channels


def test_filter_de_biases_reported_rom():
    """min/max of a noisy signal are biased outward, inflating ROM."""
    def curl(t):
        return 170.0 - 130.0 * min(1.0, t / 0.9)
    random.seed(11)
    tr = AngleTracker()
    raw_min, filt_min = 1e9, 1e9
    for i in range(40):
        t = i * DT
        z = curl(t) + random.gauss(0.0, 3.0)
        r = tr.update(t, z)
        raw_min = min(raw_min, z)
        filt_min = min(filt_min, r.value)
    true_min = curl(39 * DT)
    assert abs(filt_min - true_min) < abs(raw_min - true_min)


# -------------------------------------------------------------- virtual IMU --

def test_virtual_gyro_tracks_the_real_limb_rate():
    """Unlike the fake sensor, motion must correspond to the actual movement."""
    mgr = VirtualImuManager()
    mgr.start()
    f = Fuser(mgr)
    # 130 deg of forearm travel in 1.3 s => ~100 deg/s.
    moving = None
    for i in range(40):
        t = i * DT
        mgr.observe(t, {"left": 175.0 - 100.0 * t, "right": None})
        moving = f.update(t, None)
    assert 70.0 < moving.left.gyro_dps_mag < 140.0, (
        f"expected ~100 dps, got {moving.left.gyro_dps_mag}")

    for k in range(40, 80):                       # now hold still
        t = k * DT
        mgr.observe(t, {"left": 45.0, "right": None})
        still = f.update(t, None)
    assert still.left.gyro_dps_mag < 20.0, "a held position must read near zero"


def test_virtual_accel_is_about_1g_at_rest_and_varies_under_motion():
    at_rest = math.sqrt(sum(v * v for v in derive_accel_g(120.0, 0.0, 0.0)))
    assert at_rest == pytest.approx(1.0, abs=0.1), "gravity only, at rest"
    fast = math.sqrt(sum(v * v for v in derive_accel_g(120.0, 300.0, 800.0)))
    assert fast > 1.15, "centripetal + tangential terms must show up"


def test_virtual_gyro_is_dominated_by_the_rotation_axis():
    gx, gy, gz = derive_gyro_dps(200.0)
    assert abs(gy) > 100.0
    assert abs(gx) < 20.0 and abs(gz) < 20.0


def test_virtual_samples_round_trip_the_real_wire_format():
    """Synthesized data must exercise the codec, not bypass it."""
    packet = GlovePacket(timestamp_us=1234, accel=(100, -200, 16384),
                         gyro=(10, -20, 30), pressure=0, glove_id=1, seq=7)
    again = GlovePacket.decode(packet.encode())
    assert again == packet


def test_encode_saturates_like_the_hardware_instead_of_wrapping():
    """A pegged sensor returns the rail; silently wrapping would invert the sign."""
    packet = GlovePacket(timestamp_us=0, accel=(999999, -999999, 0),
                         gyro=(0, 0, 0), pressure=0, glove_id=0, seq=0)
    out = GlovePacket.decode(packet.encode())
    assert out.accel[0] == 32767 and out.accel[1] == -32768


def test_virtual_source_declares_itself_and_is_not_independent():
    mgr = VirtualImuManager()
    f = Fuser(mgr)
    assert f.source == "virtual"
    assert not f.is_independent, (
        "a sensor derived from vision angles cannot corroborate those angles")


def test_real_and_bare_queue_sources_stay_independent():
    """Defaults must not change for hardware or for tests feeding a raw queue."""
    import queue
    assert Fuser(queue.Queue()).is_independent
    assert Fuser(queue.Queue()).source == "real"


def test_virtual_glove_reports_no_grip_rather_than_zero_grip():
    """0 would read as a MEASURED open hand and override the vision estimate."""
    from vision.muscle_gui.load_points import grip_norms, load_points_for
    mgr = VirtualImuManager()
    mgr.start()
    f = Fuser(mgr)
    for i in range(10):
        mgr.observe(i * DT, {"left": 150.0, "right": 150.0})
    fused = f.update(10 * DT, None)
    assert fused.left.connected and not fused.left.has_pressure
    assert grip_norms(fused) == {"left": None, "right": None}
    points = load_points_for("arms", ArmMetrics(l_elbow_angle_deg=90.0), fused)
    assert not [p for p in points if p.is_measured], (
        "a virtual glove must contribute nothing under MEASURED")


def test_untracked_arm_is_disconnected_not_frozen():
    mgr = VirtualImuManager()
    mgr.start()
    f = Fuser(mgr)
    for i in range(10):
        mgr.observe(i * DT, {"left": 150.0, "right": None})
    fused = f.update(10 * DT, None)
    assert fused.left.connected
    assert not fused.right.connected
    assert "right" not in mgr.connected_roles
    assert f.imu_rep_confirmed("right", 0.0, 0.3) is None


def test_virtual_manager_emits_at_the_declared_sample_rate():
    """100 Hz regardless of video fps, so buffers see realistic traffic."""
    mgr = VirtualImuManager(sample_rate_hz=100)
    mgr.start()
    n = 0
    for i in range(21):                      # 1.0 s of 20 fps video
        n += mgr.observe(i * (1 / 20), {"left": 150.0, "right": None})
    assert 90 <= n <= 110, f"expected ~100 samples in 1 s, got {n}"


def test_virtual_manager_caps_catch_up_after_a_stall():
    """A slow frame must not dump a backlog of backdated samples."""
    mgr = VirtualImuManager()
    mgr.start()
    mgr.observe(0.0, {"left": 150.0, "right": None})
    burst = mgr.observe(30.0, {"left": 150.0, "right": None})
    assert burst <= 30, f"unbounded catch-up burst: {burst} samples"


def test_stopped_manager_emits_nothing():
    mgr = VirtualImuManager()
    assert mgr.observe(0.0, {"left": 150.0, "right": 150.0}) == 0
    assert mgr.connected_roles == set()


# ------------------------------------------------------- gravity reference --

def _tilt(pose: dict, deg: float) -> dict:
    """Rotate a pose about the image centre -- what tilting the camera does."""
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    out = {}
    for k, v in pose.items():
        dx, dy = v.x - 0.5, v.y - 0.5
        out[k] = Keypoint(0.5 + dx * c - dy * s, 0.5 + dx * s + dy * c,
                          v.confidence)
    return out


def _narrow_shoulders() -> dict:
    """An upright pose whose shoulder line has collapsed, as a side-on view does.

    Used where a test needs calibration to REFUSE the pose: the square-on shoulder
    reference is what calibration exists to capture, so a collapsed shoulder line
    must be rejected rather than recorded.
    """
    pose = dict(make_arm_pose(180.0, 180.0))
    pose[KP.L_SHOULDER] = Keypoint(0.499, 0.30, 0.95)
    pose[KP.R_SHOULDER] = Keypoint(0.501, 0.30, 0.95)
    return pose


def _setup_pose(roll_deg: float = 0.0) -> dict:
    """The calibration pose: upright, FACING the camera, arms hanging.

    Must be front-facing now -- calibration also captures the shoulder-width
    reference that view azimuth is measured against, which a side view cannot
    provide. `roll_deg` rotates the whole pose, i.e. camera roll.
    """
    return _tilt(make_arm_pose(180.0, 180.0), roll_deg)


def _calibrated(pose: dict | None = None, roll_deg: float = 0.0):
    from vision.camera_pose import SetupCalibration
    g = SetupCalibration()
    target = pose if pose is not None else _setup_pose(roll_deg)
    for _ in range(g.cfg.min_samples + 5):
        g.observe(target)
    assert g.calibrated, f"calibration refused: {g.reject_reason}"
    return g


def test_uncalibrated_reference_behaves_exactly_as_before():
    """Every existing level-camera setup must be unaffected."""
    from vision.camera_pose import UP_IMAGE, GravityReference
    g = GravityReference()
    assert not g.calibrated
    assert g.up == UP_IMAGE
    assert g.tilt_deg == pytest.approx(0.0)


def test_gravity_reference_measures_camera_roll():
    """What the pose reveals is ROLL. Pitch leaves a vertical torso vertical."""
    for roll in (0.0, 10.0, 25.0):
        assert _calibrated(roll_deg=roll).tilt_deg == pytest.approx(roll, abs=1.0)


def test_calibration_refuses_a_side_on_pose():
    """It must capture the square-on shoulder width, so it has to see the front."""
    from vision.camera_pose import SetupCalibration
    g = SetupCalibration()
    for _ in range(g.cfg.min_samples + 5):
        g.observe(_narrow_shoulders())                     # reads as side-on
    assert not g.calibrated
    assert "FACE" in g.reject_reason


def test_calibration_refuses_raised_arms():
    """A lifted arm would calibrate a foreshortened limb length."""
    from vision.camera_pose import SetupCalibration
    g = SetupCalibration()
    for _ in range(g.cfg.min_samples + 5):
        g.observe(make_arm_pose(180.0, 180.0, shoulder_flexion_deg=70.0))
    assert not g.calibrated
    assert "hang" in g.reject_reason


def test_calibration_requires_the_subject_to_hold_still():
    """A reference captured mid-movement would bias the session permanently."""
    from vision.camera_pose import GravityReference
    g = GravityReference()
    # A rotating torso axis = moving. Must refuse to calibrate.
    for roll in range(0, 40, 2):
        g.observe(_setup_pose(float(roll)))
    assert not g.calibrated, "calibrated while the subject was still moving"
    # Now hold a pose: it should settle.
    for _ in range(g.cfg.min_samples + 2):
        g.observe(_setup_pose(0.0))
    assert g.calibrated


def test_calibration_needs_a_contiguous_run_of_tracked_frames():
    from vision.camera_pose import GravityReference
    g = GravityReference()
    pose = _setup_pose()
    for _ in range(g.cfg.min_samples - 1):
        g.observe(pose)
    g.observe({})                       # subject leaves frame
    assert not g.calibrated
    for _ in range(g.cfg.min_samples - 1):
        g.observe(pose)
    assert not g.calibrated, "a broken run must not count toward calibration"


def test_reference_stops_updating_once_calibrated():
    """It describes the camera, which doesn't move; squat frames must not drag it."""
    g = _calibrated()
    before = g.up
    for _ in range(60):
        g.observe(_setup_pose(30.0))                       # rolled and moving
    assert g.up == before


def test_reset_allows_recalibration():
    g = _calibrated(roll_deg=15.0)
    g.reset()
    assert not g.calibrated
    assert _calibrated(roll_deg=30.0).tilt_deg == pytest.approx(30.0, abs=1.0)


def test_steep_tilt_is_flagged():
    assert not _calibrated(roll_deg=10.0).steep
    assert _calibrated(roll_deg=40.0).steep


def test_torso_axis_needs_the_trunk_landmarks():
    from vision.camera_pose import torso_axis
    assert torso_axis(make_arm_pose(180.0, 180.0)) is not None
    assert torso_axis({}) is None


