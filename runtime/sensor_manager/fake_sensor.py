"""Fake glove sensor -- interface-compatible with SensorManager, no hardware.

For demos and dev without a physical ESP32-C3 glove. Runs a background
thread that fabricates 100 Hz GloveSamples for both left and right sides:

  - Accel: ~1 g on Z axis (gravity), small noise on X/Y
  - Gyro:  ~5-15 dps at rest, spikes to 150-250 dps during synthetic "rep
    windows" that fire every REP_CADENCE_S for REP_DURATION_S. Coincidental
    with vision-detected reps -> `imu_rep_confirmed` returns True. Off-cadence
    -> returns False. Mixed outcomes make for a realistic demo.
  - Pressure: raw ~1800-2200 (fake mid-grip).

Public surface matches SensorManager: `.samples` queue, `.start()`,
`.stop()`, `.connected_roles`. Fuser doesn't care where samples come from.
"""

from __future__ import annotations

import queue
import random
import threading
import time

from .ble_central import GloveSample
from .glove_packet import GlovePacket


SAMPLE_RATE_HZ = 100
REP_CADENCE_S = 2.6            # one "curl" every ~2.6 s (fake rep tempo)
REP_DURATION_S = 1.4           # motion window inside each cadence


class FakeSensorManager:
    """Mimics SensorManager but generates synthetic packets."""

    def __init__(self,
                 rep_cadence_s: float = REP_CADENCE_S,
                 rep_duration_s: float = REP_DURATION_S) -> None:
        self.samples: "queue.Queue[GloveSample]" = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = 0.0
        self._cadence = rep_cadence_s
        self._duration = rep_duration_s

    # -- lifecycle (matches SensorManager) ----------------------------------
    def start(self) -> None:
        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    @property
    def connected_roles(self) -> set[str]:
        # Report both as connected once the thread has started.
        return {"left", "right"} if self._thread and self._thread.is_alive() else set()

    # -- worker ------------------------------------------------------------
    def _run(self) -> None:
        period = 1.0 / SAMPLE_RATE_HZ
        seq = 0
        while not self._stop.is_set():
            now = time.monotonic()
            phase = (now - self._t0) % self._cadence
            in_rep_window = phase < self._duration
            for role in ("left", "right"):
                sample = self._synth(role, now, in_rep_window, seq)
                self.samples.put(sample)
            seq = (seq + 1) & 0xFF
            time.sleep(period)

    @staticmethod
    def _synth(role: str, now: float, in_rep_window: bool,
               seq: int) -> GloveSample:
        # Random gyro on the primary axis, mostly Y (wrist rotation).
        if in_rep_window:
            gy_dps = random.uniform(140.0, 240.0)
        else:
            gy_dps = random.uniform(3.0, 15.0)
        # Small off-axis noise.
        gx_dps = random.uniform(-20.0, 20.0)
        gz_dps = random.uniform(-20.0, 20.0)
        # Convert deg/s -> raw LSB (131 LSB / dps for MPU6050 default range).
        gyro = (int(gx_dps * 131), int(gy_dps * 131), int(gz_dps * 131))

        # Accel: gravity on Z (~1 g = 16384 LSB) + small noise.
        accel = (
            int(random.uniform(-1000, 1000)),
            int(random.uniform(-1000, 1000)),
            int(16384 + random.uniform(-300, 300)),
        )

        # Pressure: mid-range grip, drift slightly.
        pressure = int(random.uniform(1800, 2300))

        glove_id = 0 if role == "left" else 1
        packet = GlovePacket(
            timestamp_us=int(now * 1e6),
            accel=accel,
            gyro=gyro,
            pressure=pressure,
            glove_id=glove_id,
            seq=seq,
        )
        return GloveSample(
            role=role,
            address=f"FAKE:{role.upper()}:00:00:00:0{glove_id}",
            packet=packet,
            host_recv_time=now,
            host_timestamp_us=int(now * 1e6),
        )
