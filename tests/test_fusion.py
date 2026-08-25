"""Tests for runtime.fusion -- pure logic, no real BLE."""

from __future__ import annotations

import os
import queue
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from runtime.fusion import Fuser, motion_peak_in_window
from runtime.fusion.glove_features import (accel_g_mag, gyro_dps_mag,
                                            pressure_norm)
from runtime.sensor_manager.ble_central import GloveSample
from runtime.sensor_manager.glove_packet import GlovePacket


def _packet(gyro=(0, 0, 0), accel=(0, 0, 16384), pressure=0, glove_id=1, seq=0,
            ts_us=0):
    return GlovePacket(
        timestamp_us=ts_us, accel=accel, gyro=gyro,
        pressure=pressure, glove_id=glove_id, seq=seq,
    )


def _sample(role="right", host_t=0.0, gyro=(0, 0, 0), accel=(0, 0, 16384),
            pressure=0):
    glove_id = 0 if role == "left" else 1
    return GloveSample(
        role=role, address=f"AA:BB:CC:DD:EE:F{glove_id}",
        packet=_packet(gyro=gyro, accel=accel, pressure=pressure,
                       glove_id=glove_id, ts_us=int(host_t * 1e6)),
        host_recv_time=host_t,
        host_timestamp_us=int(host_t * 1e6),
    )


# ----------------------------------------------------- glove_features -----

def test_accel_g_mag_at_rest():
    """A resting glove reads ~1 g on the axis aligned with gravity."""
    s = _sample(accel=(0, 0, 16384))            # 16384 LSB = 1g
    assert abs(accel_g_mag(s) - 1.0) < 0.01


def test_gyro_dps_mag_scaling():
    """131 LSB = 1 dps for MPU6050 default range."""
    s = _sample(gyro=(0, 131, 0))
    assert abs(gyro_dps_mag(s) - 1.0) < 0.01


def test_pressure_norm_range():
    assert pressure_norm(_sample(pressure=0)) == 0.0
    assert abs(pressure_norm(_sample(pressure=4095)) - 1.0) < 1e-6


def test_motion_peak_in_window_yes():
    samples = [
        _sample(host_t=0.10, gyro=(0, 0, 0)),
        _sample(host_t=0.20, gyro=(0, 131 * 200, 0)),   # 200 dps -- clearly a rep
        _sample(host_t=0.30, gyro=(0, 0, 0)),
    ]
    assert motion_peak_in_window(samples, 0.0, 0.5, gyro_threshold_dps=60)


def test_motion_peak_in_window_below_threshold():
    samples = [_sample(host_t=t, gyro=(0, 131 * 20, 0))    # only 20 dps
               for t in (0.1, 0.2, 0.3)]
    assert not motion_peak_in_window(samples, 0.0, 0.5,
                                     gyro_threshold_dps=60)


def test_motion_peak_in_window_outside_window():
    samples = [_sample(host_t=0.05, gyro=(0, 131 * 200, 0)),
               _sample(host_t=2.00, gyro=(0, 131 * 200, 0))]
    # window [0.5, 1.5] excludes both peaks
    assert not motion_peak_in_window(samples, 0.5, 1.5,
                                     gyro_threshold_dps=60)


# ----------------------------------------------------------- Fuser --------

def test_fuser_disconnected_when_no_samples():
    q: "queue.Queue" = queue.Queue()
    f = Fuser(q)
    fused = f.update(t_now=1.0, arm_metrics=None)
    assert not fused.left.connected
    assert not fused.right.connected
    assert fused.left.role == "left"
    assert fused.right.role == "right"


def test_fuser_fresh_sample_is_connected():
    q: "queue.Queue" = queue.Queue()
    q.put(_sample(role="right", host_t=1.0,
                  gyro=(0, 131 * 50, 0), accel=(0, 0, 16384),
                  pressure=2048))
    f = Fuser(q)
    fused = f.update(t_now=1.1, arm_metrics=None)
    assert fused.right.connected
    assert not fused.left.connected
    assert abs(fused.right.gyro_dps_mag - 50.0) < 0.1
    assert fused.right.pressure_raw == 2048


def test_fuser_stale_sample_disconnected():
    q: "queue.Queue" = queue.Queue()
    q.put(_sample(role="right", host_t=0.0))
    f = Fuser(q)
    fused = f.update(t_now=5.0, arm_metrics=None)     # 5s later -- stale
    assert not fused.right.connected
    assert fused.right.seconds_since_seen >= 4.9


def test_imu_rep_confirmed_true():
    q: "queue.Queue" = queue.Queue()
    for t in (0.5, 0.6, 0.7):
        q.put(_sample(role="right", host_t=t,
                      gyro=(0, 131 * 200, 0)))       # 200 dps peak
    f = Fuser(q)
    f.update(t_now=1.0, arm_metrics=None)
    assert f.imu_rep_confirmed("right", t_start=0.4, t_end=0.9) is True


def test_imu_rep_confirmed_false_when_still():
    q: "queue.Queue" = queue.Queue()
    for t in (0.5, 0.6, 0.7):
        q.put(_sample(role="right", host_t=t, gyro=(0, 0, 0)))
    f = Fuser(q)
    f.update(t_now=1.0, arm_metrics=None)
    assert f.imu_rep_confirmed("right", t_start=0.4, t_end=0.9) is False


def test_imu_rep_confirmed_none_when_no_data():
    q: "queue.Queue" = queue.Queue()
    f = Fuser(q)
    f.update(t_now=1.0, arm_metrics=None)
    assert f.imu_rep_confirmed("right", t_start=0.4, t_end=0.9) is None


def test_per_side_isolation():
    """A rep on the left arm shouldn't be IMU-confirmed by right-arm motion."""
    q: "queue.Queue" = queue.Queue()
    # Only right-side motion.
    for t in (0.5, 0.6, 0.7):
        q.put(_sample(role="right", host_t=t, gyro=(0, 131 * 200, 0)))
    # Left-side reports data but no motion.
    for t in (0.5, 0.6, 0.7):
        q.put(_sample(role="left", host_t=t, gyro=(0, 0, 0)))
    f = Fuser(q)
    f.update(t_now=1.0, arm_metrics=None)
    assert f.imu_rep_confirmed("right", 0.4, 0.9) is True
    assert f.imu_rep_confirmed("left",  0.4, 0.9) is False


# ------------------------------------------------------------- standalone --
if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {fn.__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            print(f"  ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(fns)} passed")
    sys.exit(0 if passed == len(fns) else 1)
