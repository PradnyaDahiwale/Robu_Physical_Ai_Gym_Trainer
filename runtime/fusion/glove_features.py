"""Pure feature helpers over GlovePackets. No I/O, no state -- unit-testable.

MPU6050 raw LSB scaling (default ranges as set by firmware):
    accel LSB/g   = 16384   (+/-2g range -> full scale +/-32768)
    gyro  LSB/dps = 131     (+/-250 dps range)
"""

from __future__ import annotations

import math
from typing import Iterable

ACCEL_LSB_PER_G = 16384.0
GYRO_LSB_PER_DPS = 131.0


def _has_ts(sample) -> float | None:
    """Return the host-clock timestamp of a GloveSample, or None."""
    if sample is None:
        return None
    return getattr(sample, "host_recv_time", None)


def accel_g(sample) -> tuple[float, float, float]:
    """Convert raw MPU6050 accel LSB to g-units."""
    ax, ay, az = sample.packet.accel
    return (ax / ACCEL_LSB_PER_G,
            ay / ACCEL_LSB_PER_G,
            az / ACCEL_LSB_PER_G)


def gyro_dps(sample) -> tuple[float, float, float]:
    """Convert raw MPU6050 gyro LSB to deg/s."""
    gx, gy, gz = sample.packet.gyro
    return (gx / GYRO_LSB_PER_DPS,
            gy / GYRO_LSB_PER_DPS,
            gz / GYRO_LSB_PER_DPS)


def accel_g_mag(sample) -> float:
    """||accel|| in g. ~1.0 at rest (gravity)."""
    ax, ay, az = accel_g(sample)
    return math.sqrt(ax * ax + ay * ay + az * az)


def gyro_dps_mag(sample) -> float:
    """||gyro|| in deg/s. ~0 at rest, spikes during a rep."""
    gx, gy, gz = gyro_dps(sample)
    return math.sqrt(gx * gx + gy * gy + gz * gz)


def pressure_norm(sample) -> float:
    """FSR406 palm-pressure normalized to 0..1 (raw 12-bit ADC / 4095)."""
    return sample.packet.pressure / 4095.0


def motion_peak_in_window(samples: Iterable, t0: float, t1: float,
                          gyro_threshold_dps: float = 60.0) -> bool:
    """True iff any GloveSample in [t0, t1] has gyro magnitude >= threshold.

    Used by the fusion layer to cross-check a completed rep event: if the
    glove on that side saw a real angular motion during the rep window, the
    rep is IMU-confirmed. Default threshold 60 dps is well above ambient
    hand jitter (~5-10 dps) but well below the peak of an intentional curl
    (typically 200-400 dps at the wrist).
    """
    for s in samples:
        t = _has_ts(s)
        if t is None or t < t0 or t > t1:
            continue
        if gyro_dps_mag(s) >= gyro_threshold_dps:
            return True
    return False
