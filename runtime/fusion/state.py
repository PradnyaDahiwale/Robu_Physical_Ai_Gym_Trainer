"""Fusion state types -- immutable per-frame snapshots.

A `GloveState` is a light per-side summary of the most recent glove packet
plus derived motion magnitudes. A `FusedFrame` bundles a video frame's
timestamp, the arm-metric snapshot, and both glove states, so downstream
decision logic (cue engine, GUI) only ever sees one thing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class GloveState:
    """One glove's most-recent snapshot -- per-side, host-clock aligned.

    Fields default to a "disconnected" state so the GUI can render even
    before any packets have arrived.
    """
    role: str                        # "left" | "right"
    connected: bool = False          # True iff a fresh sample is within FRESHNESS_S
    last_seen_t: float = 0.0         # host-clock t of latest sample (0 = never)
    seconds_since_seen: float = 1e9  # t_now - last_seen_t; huge when never seen
    seq: int | None = None
    # Derived from the most recent sample:
    accel_g_mag: float = 0.0         # ||accel|| in g (~1.0 at rest under gravity)
    gyro_dps_mag: float = 0.0        # ||gyro|| in deg/s
    pressure_raw: int = 0            # 0..4095 (12-bit ADC)
    # Does this glove actually HAVE a palm pressure sensor? False for the virtual
    # source, which derives motion from vision but has no grip signal at all.
    #
    # Needed because 0 is a legitimate pressure reading -- an open hand -- so
    # `pressure_raw == 0` cannot distinguish "not gripping" from "no sensor".
    # Without this flag a virtual glove would publish a measured grip of 0%, which
    # activation.forearm_flexor_level() prefers over its own estimate and the
    # muscle panel's footer prints under "MEASURED".
    has_pressure: bool = True
    # Raw axes for anyone who wants direction (optional):
    accel_g: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gyro_dps: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class FusedFrame:
    """One video-frame's worth of fused state."""
    t: float                                     # host-clock t of the video frame
    arm_metrics: Any                             # vision.metrics.ArmMetrics
    gloves: dict[str, GloveState] = field(default_factory=dict)
    # Provenance of the glove data: "real" | "fake" | "virtual". Carried on the
    # frame so the renderer can label the source without reaching back into the
    # Fuser, and so the same bars are never shown as though they all meant the
    # same thing. See runtime/fusion/fuser.py for why the distinction matters.
    source: str = "real"

    @property
    def left(self) -> GloveState:
        return self.gloves.get("left", GloveState(role="left"))

    @property
    def right(self) -> GloveState:
        return self.gloves.get("right", GloveState(role="right"))
