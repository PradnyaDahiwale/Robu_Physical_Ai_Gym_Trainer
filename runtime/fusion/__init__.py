"""GymMind AI -- vision + glove fusion (WS-4).

Public surface: `Fuser` (drives per-frame fusion), `FusedFrame` (unified
per-frame state), `GloveState` (per-side glove snapshot), the angle-filtering
types (`MetricsFilter`, `AngleTracker`) that de-noise vision angles before the
decision engine sees them, and the pure feature helpers in `glove_features`.
"""

from __future__ import annotations

from .state import FusedFrame, GloveState
from .fuser import Fuser
from .angle_filter import (
    AngleFilterConfig,
    AngleTracker,
    FilteredAngle,
    FilteredMetrics,
    MetricsFilter,
)
from .glove_features import (
    accel_g_mag,
    gyro_dps_mag,
    motion_peak_in_window,
    pressure_norm,
)

__all__ = [
    "Fuser",
    "FusedFrame",
    "GloveState",
    "AngleFilterConfig",
    "AngleTracker",
    "FilteredAngle",
    "FilteredMetrics",
    "MetricsFilter",
    "accel_g_mag",
    "gyro_dps_mag",
    "motion_peak_in_window",
    "pressure_norm",
]
