"""GymMind AI -- load markers for the muscle view.

"Pressure points" in the everyday sense splits into three different things, and
only some of them are obtainable from this hardware. This module is explicit
about which is which, because conflating them would be the whole feature's
credibility problem:

  measured   The glove's FSR406 palm sensor. A real 12-bit ADC reading of grip
             pressure. Only present when a glove is connected.
  estimated  A physics proxy computed from geometry -- e.g. the lumbar moment
             implied by trunk lean. Defensible, but a calculation, not a reading.
  (absent)   Intramuscular pressure. NOT obtainable from any sensor in this
             project. Nothing here claims it, and the word "pressure" is reserved
             for the palm sensor alone. Everything else is "load".

The GUI renders `measured` as a solid filled ring and `estimated` as a hollow
dashed ring tagged "est." so the two can never be mistaken for each other at a
glance.

Pure functions over metrics + fused glove state. No I/O, no state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from vision.keypoints import KP

# 12-bit ADC full scale. Canonical definition lives in
# runtime/fusion/glove_features.py:pressure_norm(), which normalizes a raw
# GloveSample; here we have an already-summarized GloveState.pressure_raw, so the
# divisor is repeated rather than the function reused.
PRESSURE_FULL_SCALE = 4095.0

KIND_MEASURED = "measured"
KIND_ESTIMATED = "estimated"

# Reference angles, matching activation.py so the two views agree.
_ELBOW_ROM_REF = 150.0
_LEAN_REF_DEG = 45.0


@dataclass(frozen=True)
class LoadPoint:
    """One load marker to draw at a joint."""
    id: str
    label: str
    kind: str                 # KIND_MEASURED | KIND_ESTIMATED
    magnitude: float          # 0..1, drives ring radius and colour
    anchor_kp: str            # canonical KP name to centre the marker on
    side: str | None = None
    detail: str = ""          # short value text, e.g. "62%" or "18deg lean"

    @property
    def is_measured(self) -> bool:
        return self.kind == KIND_MEASURED


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def grip_norm_from_state(state: Any) -> float | None:
    """0..1 palm pressure from a GloveState, or None when no grip data.

    Returns None rather than 0.0 in two distinct cases, because zero is a
    legitimate reading (an open hand) and must stay distinguishable from the
    absence of a reading:

      - the glove is disconnected, so nothing is being reported;
      - the source has no pressure sensor at all (`has_pressure` False, i.e. the
        virtual IMU). Treating its constant 0 as measured grip would override the
        vision-based forearm-flexor estimate with a fabricated number and print it
        under the muscle panel's "MEASURED" heading.
    """
    if state is None or not getattr(state, "connected", False):
        return None
    if not getattr(state, "has_pressure", True):
        return None
    raw = getattr(state, "pressure_raw", 0)
    return _clamp01(raw / PRESSURE_FULL_SCALE)


def grip_norms(fused: Any) -> dict[str, float | None]:
    """Per-side grip pressure, for feeding activation.compute_activations()."""
    if fused is None:
        return {"left": None, "right": None}
    gloves = getattr(fused, "gloves", {}) or {}
    return {side: grip_norm_from_state(gloves.get(side))
            for side in ("left", "right")}


def elbow_load_estimate(elbow_deg: float | None) -> float:
    """Normalized elbow joint load from the load's moment arm.

    Same sin(pi * f) moment term as activation.elbow_flexor_level -- the torque
    the joint carries peaks near mid-range where the forearm is horizontal.
    Deliberately shares that shape so the marker and the muscle shading tell a
    consistent story.
    """
    if elbow_deg is None:
        return 0.0
    f = _clamp01((180.0 - elbow_deg) / _ELBOW_ROM_REF)
    return _clamp01(math.sin(math.pi * f))


def lumbar_load_estimate(trunk_lean_deg: float | None) -> float:
    """Normalized lumbar load from trunk lean.

    The spinal extensors resist a moment proportional to the horizontal offset of
    the upper-body mass from the hips, which for a rigid torso scales with
    sin(lean). Normalized against LEAN_REF_DEG so a heavy forward lean saturates.
    """
    if trunk_lean_deg is None:
        return 0.0
    lean = abs(trunk_lean_deg)
    return _clamp01(math.sin(math.radians(min(lean, 90.0)))
                    / math.sin(math.radians(_LEAN_REF_DEG)))


# --- Per-workout assembly ---------------------------------------------------

def arm_load_points(metrics: Any, fused: Any = None) -> list[LoadPoint]:
    """Grip pressure (measured, when gloved) + elbow load (estimated)."""
    out: list[LoadPoint] = []
    grips = grip_norms(fused)
    for side, wrist_kp, elbow_kp, elbow_attr in (
        ("left", KP.L_WRIST, KP.L_ELBOW, "l_elbow_angle_deg"),
        ("right", KP.R_WRIST, KP.R_ELBOW, "r_elbow_angle_deg"),
    ):
        grip = grips.get(side)
        if grip is not None:
            out.append(LoadPoint(
                id=f"grip_{side}", label="Grip", kind=KIND_MEASURED,
                magnitude=grip, anchor_kp=wrist_kp, side=side,
                detail=f"{int(grip * 100)}%",
            ))
        elbow = getattr(metrics, elbow_attr, None)
        if elbow is not None:
            mag = elbow_load_estimate(elbow)
            out.append(LoadPoint(
                id=f"elbow_load_{side}", label="Elbow load",
                kind=KIND_ESTIMATED, magnitude=mag, anchor_kp=elbow_kp,
                side=side, detail=f"{int(mag * 100)}%",
            ))
    return out


def load_points_for(workout: str, metrics: Any, fused: Any = None,
                    trunk_lean_deg: float | None = None) -> list[LoadPoint]:
    """Load markers for the arms workout. `workout`/`trunk_lean_deg` are retained
    for call-site compatibility now that the squat path is gone (ADR-0015)."""
    return arm_load_points(metrics, fused)
