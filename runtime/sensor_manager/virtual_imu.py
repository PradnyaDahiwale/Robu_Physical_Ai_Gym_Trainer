"""Virtual MPU6050 -- glove samples DERIVED from vision-measured limb geometry.

Interface-compatible with `SensorManager` and `FakeSensorManager` (`.samples`
queue, `.start()`, `.stop()`, `.connected_roles`), so `Fuser` and the GUI consume
it without knowing the difference. Selected with `--gloves virtual`.

## How it differs from FakeSensorManager

`fake_sensor.py` fabricates plausible-looking noise on a fixed cadence: its
"reps" are a timer, unrelated to what the athlete is doing. This module instead
computes what a wrist-mounted MPU6050 *would* read given the forearm orientation
the camera is actually seeing, so the GLOVES card tracks the real arm, the gyro
peaks line up with real reps, and the whole glove code path -- codec, LSB scaling,
queue, freshness, rolling buffers -- runs against realistic traffic with no
hardware attached.

## The physics it models

Given the forearm's angle from vertical (theta), its angular rate (omega) and
angular acceleration (alpha), for a sensor at the wrist a distance FOREARM_M from
the elbow:

  gyro    the forearm's angular rate. During a curl the rotation is essentially
          about the elbow's flexion axis, so it lands almost entirely on one
          sensor axis (Y here, matching fake_sensor's convention) with small
          off-axis leakage.

  accel   gravity resolved into the forearm frame -- the dominant term at curl
          tempo -- PLUS the wrist's own acceleration: tangential (alpha * r,
          perpendicular to the forearm) and centripetal (omega^2 * r, along it,
          always toward the elbow). Those are not negligible: at 200 deg/s the
          centripetal term alone is ~0.3 g, which is why a real curl trace
          swings either side of 1 g instead of sitting on it.

## What it deliberately does NOT do

**Pressure stays zero.** There is no vision proxy for grip force, and inventing
one would be worse than leaving it blank: `activation.forearm_flexor_level()`
treats a grip reading as MEASURED data and prefers it over its own estimate, and
the muscle panel's footer prints a "MEASURED" line for it. A fabricated number
would launder itself into the one part of the UI reserved for real sensor data.

**It never feeds the angle filter.** Its gyro is a differentiated vision angle,
so handing it back to `runtime/fusion/angle_filter.py` as a rate observation would
be the same measurement arriving twice, making the filter falsely confident. Data
flows one way: pose -> filter -> metrics -> here.

**It does not claim independent confirmation.** `Fuser.source` reports "virtual",
which the UI renders as SIM and the history log records as `imu_source`. A rep
"confirmed" by a sensor derived from the very angles that detected the rep is not
corroboration, and downstream analysis must be able to tell the difference.
"""

from __future__ import annotations

import math
import queue
import random
import threading

from runtime.fusion.angle_filter import AngleFilterConfig, AngleTracker
from runtime.fusion.glove_features import ACCEL_LSB_PER_G, GYRO_LSB_PER_DPS

from .ble_central import GloveSample
from .glove_packet import GLOVE_ID_BY_ROLE, GlovePacket

# Emit at the same rate the firmware streams, so buffer sizes, freshness windows
# and queue behaviour all see realistic traffic.
SAMPLE_RATE_HZ = 100

# Forearm length, elbow to wrist, in metres. Population mean for an adult; the
# virtual sensor sits at the far end of it. Only scales the motion terms.
FOREARM_M = 0.26

G_MS2 = 9.80665

# Sensor noise floor. A real MPU6050 at rest shows a few LSB of accel noise and a
# couple of dps of gyro bias wander; without it the virtual trace is suspiciously
# clean and any consumer tuned on it would be tuned on a lie.
ACCEL_NOISE_G = 0.012
GYRO_NOISE_DPS = 1.5

# Rate estimation for the forearm orientation. Slightly more permissive than the
# metrics filter's default because this channel is differentiated, and an
# over-damped rate estimate would flatten the gyro peaks that reps are detected by.
_RATE_CFG = AngleFilterConfig(meas_noise=3.0, accel_noise=400.0, max_coast_s=0.20)


def derive_accel_g(theta_deg: float, omega_dps: float,
                   alpha_dps2: float) -> tuple[float, float, float]:
    """Accelerometer reading in g for a wrist sensor on a forearm.

    theta_deg  -- forearm angle from vertical (0 = wrist above elbow, 180 = below)
    omega_dps  -- angular rate of that angle
    alpha_dps2 -- angular acceleration

    Axes are the sensor's own: X across the forearm (tangential direction), Y the
    rotation axis, Z along the forearm (pointing from wrist toward elbow). An
    accelerometer measures PROPER acceleration, i.e. it reads +1 g along whichever
    axis points up when at rest, so gravity enters with the opposite sign to the
    free-fall convention.
    """
    th = math.radians(theta_deg)
    omega = math.radians(omega_dps)
    alpha = math.radians(alpha_dps2)

    # Gravity resolved into the forearm frame. At theta=0 the forearm points
    # straight up, so its long axis (Z, wrist->elbow) points down: -1 g on Z.
    g_along = -math.cos(th)      # Z: along the forearm
    g_across = math.sin(th)      # X: perpendicular, in the plane of motion

    # The wrist's own acceleration, converted to g and applied with the sign an
    # accelerometer sees (opposite the acceleration vector).
    centripetal = (omega * omega) * FOREARM_M / G_MS2   # toward the elbow, +Z
    tangential = alpha * FOREARM_M / G_MS2              # perpendicular, +X

    ax = g_across - tangential + random.gauss(0.0, ACCEL_NOISE_G)
    ay = random.gauss(0.0, ACCEL_NOISE_G)
    az = g_along + centripetal + random.gauss(0.0, ACCEL_NOISE_G)
    return (ax, ay, az)


def derive_gyro_dps(omega_dps: float) -> tuple[float, float, float]:
    """Gyroscope reading in deg/s. Rotation is about Y; X/Z carry leakage only."""
    return (
        random.gauss(0.0, GYRO_NOISE_DPS),
        omega_dps + random.gauss(0.0, GYRO_NOISE_DPS),
        random.gauss(0.0, GYRO_NOISE_DPS),
    )


def derive_packet(role: str, t: float, theta_deg: float, omega_dps: float,
                  alpha_dps2: float, seq: int) -> GlovePacket:
    """One MPU6050 packet for one side at one instant, in raw LSB.

    Round-trips through `GlovePacket.encode`/`decode` at the call site so the
    int16 saturation the real sensor exhibits is applied rather than assumed.
    """
    ax, ay, az = derive_accel_g(theta_deg, omega_dps, alpha_dps2)
    gx, gy, gz = derive_gyro_dps(omega_dps)
    return GlovePacket(
        timestamp_us=int(t * 1e6),
        accel=(ax * ACCEL_LSB_PER_G, ay * ACCEL_LSB_PER_G, az * ACCEL_LSB_PER_G),
        gyro=(gx * GYRO_LSB_PER_DPS, gy * GYRO_LSB_PER_DPS, gz * GYRO_LSB_PER_DPS),
        # No vision proxy for grip force exists -- see the module docstring.
        pressure=0,
        glove_id=GLOVE_ID_BY_ROLE[role],
        seq=seq,
    )


class _SideDeriver:
    """Per-side orientation -> rate -> acceleration chain."""

    def __init__(self) -> None:
        self._tracker = AngleTracker(cfg=_RATE_CFG)
        self._prev_omega: float | None = None
        self._prev_t: float | None = None
        self.theta: float | None = None
        self.omega: float = 0.0
        self.alpha: float = 0.0

    def observe(self, t: float, theta_deg: float | None) -> bool:
        """Feed one video frame's forearm angle. True if a state is available.

        The tracker supplies the rate: differencing two noisy angles directly
        would produce a rate dominated by noise (the derivative of noise is
        louder than the noise), which would swamp the gyro channel.
        """
        state = self._tracker.update(t, theta_deg)
        if not state.ok:
            self.theta = None
            return False
        self.theta = state.value
        omega = state.velocity or 0.0
        if self._prev_omega is not None and self._prev_t is not None:
            dt = t - self._prev_t
            if dt > 1e-6:
                self.alpha = (omega - self._prev_omega) / dt
        self.omega = omega
        self._prev_omega = omega
        self._prev_t = t
        return True


class VirtualImuManager:
    """Vision-derived glove source. Interface-compatible with SensorManager.

    Unlike the other two managers this one cannot run standalone: it has no
    signal of its own, so the video loop must call `observe()` once per frame with
    the current forearm orientation per side. Between those calls it interpolates
    forward at SAMPLE_RATE_HZ, which is how ~20 fps of vision becomes 100 Hz of
    plausible IMU traffic.
    """

    # Read by Fuser so provenance travels with the data rather than being
    # reconstructed by the UI.
    source = "virtual"

    # No palm pressure sensor exists on a virtual glove, and 0 would be read as a
    # measured open hand rather than as absence -- see the module docstring and
    # runtime/fusion/state.GloveState.has_pressure.
    has_pressure = False

    def __init__(self, sample_rate_hz: int = SAMPLE_RATE_HZ) -> None:
        self.samples: "queue.Queue[GloveSample]" = queue.Queue()
        self._period = 1.0 / sample_rate_hz
        self._sides = {"left": _SideDeriver(), "right": _SideDeriver()}
        self._next_emit: dict[str, float] = {}
        self._seq = 0
        self._started = False
        self._lock = threading.Lock()

    # -- lifecycle (matches SensorManager) ----------------------------------
    def start(self) -> None:
        self._started = True

    def stop(self) -> None:
        self._started = False

    @property
    def connected_roles(self) -> set[str]:
        """Sides currently tracked by vision -- an occluded arm reads as unworn.

        Deliberately dynamic rather than "both, always": a virtual glove whose
        arm has left the frame has no data, and reporting it connected would show
        a live status dot over a frozen reading.
        """
        if not self._started:
            return set()
        return {role for role, d in self._sides.items() if d.theta is not None}

    # -- vision input -------------------------------------------------------
    def observe(self, t: float, forearm_angles: dict[str, float | None]) -> int:
        """Feed one video frame. Returns how many samples were enqueued.

        `forearm_angles` maps "left"/"right" to the forearm's angle from vertical
        (vision.metrics.forearm_angle_from_vertical), or None when that arm isn't
        tracked.
        """
        if not self._started:
            return 0
        emitted = 0
        with self._lock:
            for role, deriver in self._sides.items():
                if not deriver.observe(t, forearm_angles.get(role)):
                    # Arm not tracked: emit nothing. The freshness window in
                    # Fuser then marks the glove disconnected on its own, exactly
                    # as it would for a real glove that stopped transmitting.
                    self._next_emit.pop(role, None)
                    continue
                emitted += self._emit_through(role, deriver, t)
            self._seq = (self._seq + 1) & 0xFF
        return emitted

    def _emit_through(self, role: str, deriver: _SideDeriver, t: float) -> int:
        """Enqueue samples up to time t at the fixed sample period."""
        next_t = self._next_emit.get(role)
        if next_t is None:
            # First frame for this side: emit one sample now and schedule from it.
            next_t = t
        count = 0
        # Cap the catch-up burst. A long stall (a slow frame, a debugger pause)
        # must not dump a thousand backdated samples into the queue.
        max_burst = max(1, int(0.25 / self._period))
        while next_t <= t and count < max_burst:
            packet = derive_packet(role, next_t, deriver.theta, deriver.omega,
                                   deriver.alpha, self._seq)
            # Through the real wire format, so LSB scaling and int16 saturation
            # apply here exactly as they do to a hardware packet.
            packet = GlovePacket.decode(packet.encode())
            self.samples.put(GloveSample(
                role=role,
                address=f"VIRTUAL:{role.upper()}",
                packet=packet,
                host_recv_time=next_t,
                host_timestamp_us=int(next_t * 1e6),
            ))
            next_t += self._period
            count += 1
        if count >= max_burst:
            next_t = t + self._period      # resynchronise after a stall
        self._next_emit[role] = next_t
        return count
