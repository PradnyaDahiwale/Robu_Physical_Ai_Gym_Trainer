"""Vision + glove fusion driver.

Per video frame, `Fuser.update(t_now, arm_metrics)`:
  1. Drains all pending GloveSamples from the SensorManager queue.
  2. Appends each sample onto the per-side rolling buffer (fixed time window).
  3. Snapshots each side's most-recent state into a GloveState.
  4. Returns a FusedFrame(t, arm_metrics, gloves).

`Fuser.imu_rep_confirmed(side, t_start, t_end)` scans the per-side buffer
for a motion peak inside the rep window -- used by coach_app to annotate
each rep_completed event with whether the glove on that side actually saw
the rep.

Threading: SensorManager runs its own asyncio thread and pushes onto a
`queue.Queue`. Fuser only reads from that queue (thread-safe) and only ever
runs from the main video loop, so there are no locks needed inside Fuser.
"""

from __future__ import annotations

import queue
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from .glove_features import (
    accel_g,
    accel_g_mag,
    gyro_dps,
    gyro_dps_mag,
    motion_peak_in_window,
)
from .state import FusedFrame, GloveState


# How long a sample "counts as fresh" for the connected-flag / GUI status dot.
FRESHNESS_S = 0.6

# How long we keep samples in the rolling per-side buffer.
BUFFER_S = 12.0


@dataclass
class _SideBuffer:
    samples: deque = field(default_factory=lambda: deque(maxlen=1500))  # ~12 s @ 100 Hz
    latest: Any = None                                                    # most recent GloveSample

    def push(self, sample: Any) -> None:
        self.samples.append(sample)
        self.latest = sample


class Fuser:
    """Drains the SensorManager queue and emits FusedFrames.

    Pass either an already-running SensorManager (recommended) or a bare
    `queue.Queue[GloveSample]` if you want to feed samples in from tests.
    """

    def __init__(self, sample_source: Any,
                 gyro_confirm_threshold_dps: float = 60.0):
        # sample_source may be a SensorManager (has `.samples` queue) or a queue.
        self._queue = getattr(sample_source, "samples", sample_source)
        # Where these samples come from: "real" (BLE hardware), "fake"
        # (unrelated synthetic noise) or "virtual" (derived from vision geometry).
        #
        # This travels with the data because `imu_rep_confirmed` means something
        # different for each. For real gloves it is independent corroboration of a
        # vision-detected rep. For a VIRTUAL glove the samples were computed from
        # the same joint angles that detected the rep, so a True there is an echo,
        # not a second opinion -- the UI labels it SIM and the history log records
        # `imu_source` so later analysis can tell them apart. Defaults to "real"
        # so a bare queue (as tests pass in) behaves as before.
        self.source = getattr(sample_source, "source", "real")
        # Whether this source has a palm pressure sensor at all. See
        # GloveState.has_pressure for why 0 can't stand in for "absent".
        self._has_pressure = bool(getattr(sample_source, "has_pressure", True))
        self._sides: dict[str, _SideBuffer] = {
            "left": _SideBuffer(),
            "right": _SideBuffer(),
        }
        self._gyro_confirm_threshold = gyro_confirm_threshold_dps

    @property
    def is_independent(self) -> bool:
        """True if this source can corroborate vision rather than restate it."""
        return self.source != "virtual"

    # -- ingest -----------------------------------------------------------
    def _drain_queue(self, now: float) -> None:
        while True:
            try:
                sample = self._queue.get_nowait()
            except queue.Empty:
                return
            role = getattr(sample, "role", None)
            if role not in self._sides:
                continue
            self._sides[role].push(sample)
            # Trim by time as well as by maxlen (samples arriving in bursts
            # might otherwise keep old ones beyond BUFFER_S).
            buf = self._sides[role].samples
            while buf and (now - buf[0].host_recv_time) > BUFFER_S:
                buf.popleft()

    # -- per-frame snapshot ------------------------------------------------
    def update(self, t_now: float, arm_metrics: Any) -> FusedFrame:
        self._drain_queue(t_now)
        gloves = {
            role: self._snapshot(role, t_now)
            for role in self._sides
        }
        return FusedFrame(t=t_now, arm_metrics=arm_metrics, gloves=gloves,
                          source=self.source)

    def _snapshot(self, role: str, t_now: float) -> GloveState:
        latest = self._sides[role].latest
        if latest is None:
            return GloveState(role=role)
        last_t = latest.host_recv_time
        age = t_now - last_t
        return GloveState(
            role=role,
            connected=(age <= FRESHNESS_S),
            last_seen_t=last_t,
            seconds_since_seen=max(0.0, age),
            seq=latest.packet.seq,
            accel_g_mag=accel_g_mag(latest),
            gyro_dps_mag=gyro_dps_mag(latest),
            pressure_raw=latest.packet.pressure,
            has_pressure=self._has_pressure,
            accel_g=accel_g(latest),
            gyro_dps=gyro_dps(latest),
        )

    # -- rep cross-check --------------------------------------------------
    def imu_rep_confirmed(self, side: str, t_start: float | None,
                          t_end: float | None) -> bool | None:
        """Was there rep-scale angular motion on `side` during [t_start, t_end]?

        Returns None if that side is disconnected (no data at all in the
        buffer) so the caller can distinguish "not confirmed" (glove was on
        but didn't move) from "not confirmed" (no glove wearing).
        """
        if side not in self._sides:
            return None
        buf = self._sides[side]
        if not buf.samples:
            return None
        if t_start is None or t_end is None:
            return False
        return motion_peak_in_window(
            buf.samples, t_start, t_end,
            gyro_threshold_dps=self._gyro_confirm_threshold,
        )
