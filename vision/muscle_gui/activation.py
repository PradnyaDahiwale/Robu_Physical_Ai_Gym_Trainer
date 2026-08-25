"""GymMind AI -- inferred muscle activation from joint geometry.

READ THIS FIRST: nothing here measures muscle activation. Real activation is
EMG, which needs electrodes. What this module does is *infer* a plausible
activation level from joint angles, rep phase, and load-moment reasoning. Every
value it returns is a heuristic, and the GUI labels it as such. Treat the numbers
as "which muscles this movement emphasises", never as physiology.

Pure and deterministic in the same sense as runtime/decision_engine/
arm_form_rules.py -- no I/O, no wall clock, no camera -- so the curves are
unit-testable against synthetic angles. The one piece of state (which direction a
joint is moving, needed to tell concentric from eccentric) is isolated in
`PhaseTracker`, kept separate so `compute_activations` itself stays pure.

Why the curves have the shapes they do:

  - Load moment, not just joint angle, drives demand. In a dumbbell curl the
    torque the elbow flexors must resist is (load x horizontal distance from
    elbow to hand), which is largest near 90 deg of elbow flexion and smaller at
    both full extension and full flexion. So the biceps curve PEAKS MID-RANGE
    rather than at peak curl -- that is biomechanics, not a bug.
  - Eccentric contractions produce force at lower activation than concentric
    ones, so the lowering phase carries a coefficient below 1.
  - Isometric stabilizers (erector spinae, abdominals) have no meaningful joint
    excursion to key off, so they track trunk lean magnitude instead.

The plausibility gate exists because this project's own history log contains
elbow angles of 0.9 deg and ROM of 173.7 deg -- geometrically impossible values
produced by a front-facing camera collapsing the forearm's projection
(vision/metrics.py assumes a sagittal view). A skeleton overlay makes such data
merely look odd; a muscle heatmap would render it as 100% activation and look
authoritative. So impossible geometry yields level=None with a reason, and the
GUI shows grey "no data" plus a camera hint.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .anatomy import (CONF_HIGH, ROLE_PRIMARY, ROLE_STABILIZER, ROLE_SYNERGIST,
                      muscles_for)

# --- Plausibility bounds ----------------------------------------------------
# Anatomical limits, deliberately generous: the goal is to reject projection
# artifacts, not to police unusual-but-real mobility.
ELBOW_MIN_PLAUSIBLE = 25.0    # a real full curl bottoms out ~30-40 deg
ELBOW_MAX_PLAUSIBLE = 185.0   # slight hyperextension is real; 200 deg is not

# Phase labels.
CONCENTRIC = "concentric"     # muscle shortening under load (lifting)
ECCENTRIC = "eccentric"       # muscle lengthening under load (lowering)
HOLD = "hold"                 # static / between reps

# Eccentric contractions generate force at lower activation than concentric.
ECCENTRIC_COEFF = 0.78

# Reference angles for normalising.
ELBOW_ROM_REF = 150.0         # 180 -> 30 deg spans a full curl
SWING_REF_DEG = 50.0          # normalises swing-driven stabilizer demand;
                              # independent of arm_form_rules.swing_threshold_deg
LEAN_REF_DEG = 45.0           # trunk lean at which erectors read maximal

# Biceps demand when the forearm is fully pronated, relative to supinated. The
# shortfall is carried by brachialis/brachioradialis, which this model folds into
# the forearm flexor group.
PRONATED_FACTOR = 0.72


@dataclass(frozen=True)
class Activation:
    """One muscle's inferred activation for one frame.

    level is None when the inputs failed the plausibility gate or the required
    metric was missing; `reason` then says why, mirroring how ArmMetrics.reason
    explains invalidity (vision/metrics.py:39).
    """
    muscle_id: str
    name: str
    role: str
    side: str | None
    level: float | None
    phase: str = HOLD
    confidence: str = CONF_HIGH
    reason: str = ""

    @property
    def ok(self) -> bool:
        return self.level is not None


@dataclass
class PhaseTracker:
    """Remembers each joint's last angle so direction of travel is known.

    Squat gets phase for free from RepCounter.phase, but ArmRepCounter exposes no
    public per-side phase -- only private _sides[side].in_rep. Rather than widen a
    class already covered by passing tests, the muscle view derives direction
    itself from consecutive frames. `min_delta_deg` suppresses jitter so landmark
    noise doesn't flip the label every frame.
    """
    min_delta_deg: float = 1.5
    _prev: dict[str, float] = field(default_factory=dict)
    _phase: dict[str, str] = field(default_factory=dict)

    def update(self, key: str, angle: float | None) -> str:
        """Feed one joint angle; return the current phase for that joint."""
        if angle is None:
            return self._phase.get(key, HOLD)
        prev = self._prev.get(key)
        self._prev[key] = angle
        if prev is None:
            return self._phase.setdefault(key, HOLD)
        delta = angle - prev
        if abs(delta) < self.min_delta_deg:
            return self._phase.get(key, HOLD)
        # A shrinking joint angle means the flexor is shortening -> concentric.
        phase = CONCENTRIC if delta < 0 else ECCENTRIC
        self._phase[key] = phase
        return phase


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def _apply_phase(level: float, phase: str) -> float:
    return level * ECCENTRIC_COEFF if phase == ECCENTRIC else level


# --- Activation curves ------------------------------------------------------

def elbow_flexor_level(elbow_deg: float, shoulder_flexion_deg: float | None,
                       forearm_rotation_deg: float | None = None) -> float:
    """Inferred elbow-flexor activation from elbow angle.

    Three terms:
      moment    -- sin(pi * f) peaks at mid-range, modelling the load's moment arm
                   about the elbow being longest when the forearm is horizontal.
      tension   -- f rises monotonically, so a fully curled arm never reads as idle.
      supination-- the biceps is strongest with the forearm supinated (the anatomy
                   source lists supination as one of its actions), so a pronated
                   forearm shifts demand to brachialis/brachioradialis and the
                   biceps term is scaled down. Needs hand landmarks; when absent
                   the factor is 1.0, i.e. the pre-hand-landmark behaviour.
    A small bonus from shoulder flexion reflects the long head crossing the
    shoulder joint, so raising the upper arm adds to its demand.
    """
    f = _clamp01((180.0 - elbow_deg) / ELBOW_ROM_REF)
    moment = math.sin(math.pi * f)
    level = 0.30 * f + 0.70 * moment
    if shoulder_flexion_deg is not None:
        level += 0.15 * _clamp01(shoulder_flexion_deg / SWING_REF_DEG)
    return _clamp01(level * supination_factor(forearm_rotation_deg))


def supination_factor(forearm_rotation_deg: float | None) -> float:
    """Scale on biceps demand from forearm rotation, in [PRONATED_FACTOR, 1.0].

    The biceps is strongest with the forearm supinated (the anatomy source lists
    supination among its actions), so a pronated forearm shifts demand to
    brachialis and brachioradialis -- which this model folds into the forearm
    flexor group.

    Returns 1.0 when rotation is unknown (MoveNet backend, or hand occluded), so
    the curve degrades to its hand-landmark-free form rather than guessing.

    Mapped through a COSINE rather than a clamped linear ramp, for two reasons the
    linear version got wrong: the proxy's output spans the full [-180, 180], so a
    ramp over [-90, 90] clamped 90/135/180 to an identical "maximally supinated"
    value; and it was discontinuous at the wraparound, reporting 1.00 at +180 and
    0.72 at -180 for the same physical hand orientation. Cosine is naturally
    periodic, so both problems disappear.

    Rotation near 0 (hand's transverse axis aligned with the forearm's
    perpendicular, in the per-side mirrored frame) is treated as the supinated
    reference. Because this is a 2D projection of a 3D rotation, that sense is
    approximate -- see vision/metrics.forearm_rotation_proxy.
    """
    if forearm_rotation_deg is None:
        return 1.0
    c = math.cos(math.radians(forearm_rotation_deg))     # +1 aligned, -1 opposed
    t = (c + 1.0) / 2.0                                   # 0..1, no clamping
    return PRONATED_FACTOR + (1.0 - PRONATED_FACTOR) * t


def forearm_flexor_level(elbow_deg: float, grip_norm: float | None) -> float:
    """Wrist/finger flexors: grip-dominated, so real grip data wins when present.

    Without a glove there is no grip signal at all, so this falls back to a
    modest baseline that scales with elbow flexion (the wrist stabilises harder
    as the load's moment grows).
    """
    f = _clamp01((180.0 - elbow_deg) / ELBOW_ROM_REF)
    if grip_norm is not None:
        return _clamp01(0.20 + 0.80 * _clamp01(grip_norm))
    return _clamp01(0.25 + 0.35 * f)


def deltoid_level(shoulder_flexion_deg: float | None) -> float:
    """Anterior deltoid: raising the upper arm. Also the 'swinging' fault.

    Normalised against 2x the swing threshold from
    runtime/decision_engine/arm_form_rules.py, so a rep flagged 'swinging' reads
    around half-scale and a hard heave saturates.
    """
    if shoulder_flexion_deg is None:
        return 0.15
    return _clamp01(0.12 + 0.88 * _clamp01(shoulder_flexion_deg / SWING_REF_DEG))


def _ramp(value: float | None, ref: float, gain: float, base: float) -> float:
    """base + gain * (|value| / ref), clamped. Shared shape for ramp-style curves."""
    if value is None:
        return base
    return _clamp01(base + gain * _clamp01(abs(value) / ref))


def isometric_trunk_level(trunk_lean_deg: float | None, gain: float,
                          base: float) -> float:
    """Erector spinae / abdominals: isometric, so lean magnitude is the driver.

    These muscles brace rather than move, so there is no joint excursion to key
    off. Trunk lean from vertical is the available proxy for the spinal moment
    they resist.
    """
    return _ramp(trunk_lean_deg, LEAN_REF_DEG, gain, base)


def scapular_elevator_level(shoulder_flexion_deg: float | None) -> float:
    """Upper trapezius: elevates/stabilises the scapula as the arm rises.

    Keyed to shoulder flexion like the deltoid, but with a higher floor -- the
    trapezius carries the shoulder girdle even with the arm hanging.
    """
    return _ramp(shoulder_flexion_deg, SWING_REF_DEG, 0.55, 0.18)


# --- Gates ------------------------------------------------------------------

def elbow_gate(elbow_deg: float | None) -> str | None:
    """Return a rejection reason for an implausible elbow angle, else None."""
    if elbow_deg is None:
        return "arm not visible"
    if elbow_deg < ELBOW_MIN_PLAUSIBLE:
        return f"elbow {elbow_deg:.0f}deg impossible - face the camera sideways"
    if elbow_deg > ELBOW_MAX_PLAUSIBLE:
        return f"elbow {elbow_deg:.0f}deg out of range"
    return None


# --- Public entry point -----------------------------------------------------

def compute_activations(workout: str, metrics, phase_by_key: dict[str, str],
                        trunk_lean_deg: float | None = None,
                        grip_norm: dict[str, float | None] | None = None,
                        hold_active: bool = False,
                        ) -> list[Activation]:
    """Infer per-muscle activation for one frame.

    workout        -- "arms" (the only workout)
    metrics        -- vision.metrics.ArmMetrics
    phase_by_key   -- joint key -> CONCENTRIC/ECCENTRIC/HOLD, from PhaseTracker
                      ("elbow_left"/"elbow_right")
    trunk_lean_deg -- torso lean from vertical, for the isometric stabilizers
    grip_norm      -- per-side 0..1 palm pressure when a glove is connected
    hold_active    -- True while an isometric hold is COUNTING/RELEASE
                      (runtime.decision_engine.hold_coach.HoldState.active).
                      Both arms are compulsory viewing during a hold, so a
                      gated side borrows its tracked mirror's level instead of
                      sitting grey -- see _mirror_for_hold.

    Returns one Activation per (muscle, side) in the workout's set, always the
    same length for a given workout so the GUI's row layout never jumps.
    """
    grip_norm = grip_norm or {}
    if workout == "arms":
        out = _arms(metrics, phase_by_key, trunk_lean_deg, grip_norm)
        if hold_active:
            out = _mirror_for_hold(out)
        return out
    return []


def _mirror_for_hold(activations: list[Activation]) -> list[Activation]:
    """During a hold, a gated side borrows its tracked mirror's level.

    A hold is a two-arm exercise by construction (hold_coach.in_hold_zone
    already treats it as whichever arm is working, "so single-arm curls
    behave"), and the athlete is meant to see both sides lit up, not one side
    grey because the far arm's elbow wasn't confidently tracked in a side-on
    view. Mirroring reuses the SAME already-inferred number from the tracked
    side rather than fabricating an independent measurement, which keeps this
    within the module's "inferred, not measured" framing.

    `reason` is left empty on the mirrored copy: render.py's gate banner scans
    every activation for a non-empty `reason` and shows "ACTIVATION
    UNAVAILABLE" if it finds one, regardless of that activation's level. A
    mirrored activation has a real level to show, so flagging it there would
    incorrectly raise the banner for data that IS now displayed.
    """
    by_key: dict[tuple[str, str | None], Activation] = {
        (a.muscle_id, a.side): a for a in activations
    }
    out: list[Activation] = []
    mirror_of = {"left": "right", "right": "left"}
    for a in activations:
        if a.ok or a.side not in mirror_of:
            out.append(a)
            continue
        source = by_key.get((a.muscle_id, mirror_of[a.side]))
        if source is None or not source.ok:
            out.append(a)
            continue
        out.append(Activation(
            muscle_id=a.muscle_id, name=a.name, role=a.role, side=a.side,
            level=source.level, phase=source.phase,
            confidence=source.confidence, reason="",
        ))
    return out


def _arms(m, phase_by_key, trunk_lean_deg, grip_norm) -> list[Activation]:
    defs = {d.id: d for d in muscles_for("arms")}
    out: list[Activation] = []

    per_side = {
        "left": (getattr(m, "l_elbow_angle_deg", None),
                 getattr(m, "l_shoulder_flexion_deg", None),
                 getattr(m, "l_forearm_rotation_deg", None)),
        "right": (getattr(m, "r_elbow_angle_deg", None),
                  getattr(m, "r_shoulder_flexion_deg", None),
                  getattr(m, "r_forearm_rotation_deg", None)),
    }

    for side, (elbow, flexion, rotation) in per_side.items():
        phase = phase_by_key.get(f"elbow_{side}", HOLD)
        reason = elbow_gate(elbow)
        for mid, fn in (
            ("biceps_brachii", lambda: elbow_flexor_level(elbow, flexion, rotation)),
            ("forearm_flexors", lambda: forearm_flexor_level(elbow, grip_norm.get(side))),
            ("anterior_deltoid", lambda: deltoid_level(flexion)),
            ("upper_trapezius", lambda: scapular_elevator_level(flexion)),
        ):
            d = defs[mid]
            level = None if reason else _apply_phase(fn(), phase)
            out.append(Activation(
                muscle_id=mid, name=d.name, role=d.role, side=side,
                level=level, phase=phase, confidence=d.confidence,
                reason=reason or "",
            ))

    d = defs["abdominals"]
    out.append(Activation(
        muscle_id="abdominals", name=d.name, role=d.role, side=None,
        level=isometric_trunk_level(trunk_lean_deg, 0.45, 0.20),
        phase=HOLD, confidence=d.confidence,
        reason="" if trunk_lean_deg is not None else "trunk lean unavailable",
    ))
    return out


def summarize(activations: list[Activation]) -> list[Activation]:
    """Collapse per-side entries to one row per muscle, keeping the higher level.

    The right-hand panel has room for a handful of rows, and a lifter mostly
    wants "how hard is the biceps working", not two near-identical numbers. The
    video overlay still draws both sides individually.
    """
    best: dict[str, Activation] = {}
    for a in activations:
        cur = best.get(a.muscle_id)
        if cur is None:
            best[a.muscle_id] = a
            continue
        if (a.level or -1.0) > (cur.level or -1.0):
            best[a.muscle_id] = a
    order = {ROLE_PRIMARY: 0, ROLE_SYNERGIST: 1, ROLE_STABILIZER: 2}
    return sorted(best.values(),
                  key=lambda a: (order.get(a.role, 3), -(a.level or 0.0)))
